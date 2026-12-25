"""#1578 B3: one reviewer failure is one durable, canonical ``review_model_error`` and one live frame.

Driven through the real coordinator, the manual collector, a replay or recovery of
a keyed cycle, the parser path and the system (deep) review's direct executor. The
owner (``triad_review._append_review_model_error``) writes the CANONICAL owner
root's ``logs/events.jsonl``; only a successful append is acknowledged on the
actor (``error_event_logged``). One refused before writing is written by a later
collection; one that reached the write without confirmation
(``error_event_unconfirmed``, #5691), like a logged one, is never written twice.
Both facts belong to one operation, and what an open custody gap recorded does not
cover a terminal failure read later.
"""
from __future__ import annotations

import errno
import json
import os
import queue
from types import SimpleNamespace

import pytest

from ouroboros import triad_review, utils
from ouroboros.review_records import ReviewActorRecord, ReviewRequest, ReviewSlot



def _ctx(root, **extra):
    return SimpleNamespace(
        drive_root=root, task_id="child", task_metadata={"root_task_id": "root", **extra},
        drive_logs=lambda: root / "logs", event_queue=queue.Queue(), pending_events=[],
    )


def _failed_actor():
    return ReviewActorRecord(
        slot_id="slot-stable", model="requested-model", status="error",
        error="Delegated run failed: provider unavailable", reported_cause="upstream socket closed",
        failure_code="provider_unavailable", http_status=503,
        operation_id="operation-7", transport_status="provider_transport_error",
        usage={"provider": "claudexor", "delegated_run_id": "run-real"},
        prompt_ref={"call_id": "prompt-1"}, response_ref={"call_id": "response-1"},
    )


def _rows(root):
    path = root / "logs" / "events.jsonl"
    return [row for line in path.read_text().splitlines()
            if (row := json.loads(line)).get("type") == "review_model_error"] if path.exists() else []


def _fail_error_append_once(monkeypatch, stage):
    """Fail the first ``review_model_error`` append for real: ``open`` refuses before any
    byte; ``close`` raises EIO after the whole row is in the file."""
    armed, written = [True], set()
    if stage == "open":
        real_open = utils._open_jsonl_append

        def refuse(path):
            if path.name == "events.jsonl" and armed:
                armed.clear()
                raise OSError(errno.EIO, "injected open refusal")
            return real_open(path)

        monkeypatch.setattr(utils, "_open_jsonl_append", refuse)
        return
    real_write, real_close = utils._write_fd_fully, os.close

    def write(fd, data, path):
        real_write(fd, data, path)
        if armed and b"review_model_error" in data:
            armed.clear()
            written.add(fd)

    def close(fd):
        real_close(fd)
        if fd in written:
            written.discard(fd)
            raise OSError(errno.EIO, "injected close failure")

    monkeypatch.setattr(utils, "_write_fd_fully", write)
    monkeypatch.setattr(utils.os, "close", close)


def _receipt(actor):
    read = actor.get if isinstance(actor, dict) else lambda key, default: getattr(actor, key)
    return read("error_event_logged", False), read("error_event_unconfirmed", False)


def _run(root, monkeypatch, actor, *, surface="multi_model_review", ctx=None):
    from ouroboros.review_substrate import ReviewCoordinator

    monkeypatch.setattr("ouroboros.review_custody.run_custodied_review_slots", lambda **kw: [actor])
    monkeypatch.setattr("ouroboros.reviewer_slot_config.record_reviewer_slot_executions", lambda *a, **kw: None)
    request = ReviewRequest(surface=surface, goal="review test", task_id="child", retry_key="wave-known")
    coordinator = ReviewCoordinator(llm=object(), drive_root=root, usage_ctx=ctx)
    return coordinator.run(request, [ReviewSlot(slot_id=actor.slot_id, model="requested-model")])


@pytest.mark.parametrize("surface", [
    "multi_model_review", "skill_review", "advisory_review",
])
def test_a_run_failure_has_cause_identity_and_one_live_frame(tmp_path, monkeypatch, surface):
    from supervisor.events_worker_reports import _handle_log_event

    ctx = _ctx(tmp_path)
    # The production worker sink is this log_event envelope; its supervisor handler
    # forwards it live without appending a second event row.
    monkeypatch.setattr(utils, "_log_sink", lambda row: utils.emit_log_event(ctx.event_queue, row))
    run = _run(tmp_path, monkeypatch, _failed_actor(), surface=surface, ctx=ctx)
    [row] = _rows(tmp_path)
    assert row["type"] == "review_model_error" and row["source"] == surface
    assert row["error"] == "Delegated run failed: provider unavailable"
    assert row["reported_cause"] == "upstream socket closed"
    assert {key: row[key] for key in ("task_id", "root_task_id", "review_wave_id", "slot_id")} == {
        "task_id": "child", "root_task_id": "root", "review_wave_id": "wave-known", "slot_id": "slot-stable"}
    assert row["provider"] == "claudexor" and row["delegated_run_id"] == "run-real"
    assert row["failure_code"] == "provider_unavailable" and row["http_status"] == 503
    assert row["prompt_ref"] == {"call_id": "prompt-1"} and row["response_ref"] == {"call_id": "response-1"}
    frames = []
    supervisor = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={}, bridge=SimpleNamespace(push_log=frames.append))
    envelopes = []
    while not ctx.event_queue.empty():
        envelopes.append(ctx.event_queue.get_nowait())
    [envelope] = [row for row in envelopes if row.get("data", {}).get("type") == "review_model_error"]
    assert envelope["type"] == "log_event"
    _handle_log_event(envelope, supervisor)
    assert len(frames) == 1 and frames[0]["error"] == row["error"]
    assert ctx.event_queue.empty() and len(_rows(tmp_path)) == 1
    assert run.actors[0]["error_event_logged"] is True


def test_preflight_control_timeout_survives_the_existing_review_error_record(tmp_path, monkeypatch):
    import httpx

    from ouroboros import claudexor_daemon
    from ouroboros.gateways import claudexor as cx
    from ouroboros.observability import read_call_payload
    from ouroboros.review_substrate import ReviewCoordinator
    from tests._review_session_route_shared import _agent_request, _agent_slot

    calls = []

    def fail(request):
        calls.append((request.method, request.url.path))
        raise httpx.ReadTimeout("private provider details", request=request)

    gateway = cx.ClaudexorGateway(cx.DaemonEndpoint("127.0.0.1", 1, "fixture"))
    gateway.close()
    gateway._client = httpx.Client(base_url="http://127.0.0.1:1", transport=httpx.MockTransport(fail))
    clock = iter((10.0, 70.125))
    monkeypatch.setattr(cx, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda: gateway)
    monkeypatch.setattr(utils, "_log_sink", None)
    request = _agent_request(task_id="child", session_root=str(tmp_path))
    slot = _agent_slot(session_target="codex=gpt-6-astra", session_access="full")
    actor = ReviewCoordinator(llm=object(), drive_root=tmp_path)._run_slot(request, slot)
    expected = "Claudexor control GET /v2/agent-capabilities failed after 60.125s: ReadTimeout"
    assert calls == [("GET", "/v2/agent-capabilities")], "no reviewer POST follows failed preparation"
    assert actor.error == expected and actor.failure_code == "daemon_unreachable"
    assert actor.operation_state == "not_dispatched" and actor.http_status is None
    assert actor.reported_cause == "" and actor.usage["delegated_start_unrequested"] is True
    manifest, payload, _ = read_call_payload(tmp_path, task_id="child", call_id=actor.operation_id + "_error")
    assert manifest["producer_complete"] is True
    assert payload["error"] == payload["producer_outcome"]["error"] == expected
    assert payload["producer_outcome"]["operation_state"] == "not_dispatched"
    projected = _run(tmp_path, monkeypatch, actor, ctx=_ctx(tmp_path))
    assert projected.actors[0]["error"] == _rows(tmp_path)[0]["error"] == expected


def test_a_child_drive_failure_lands_in_the_canonical_owner_root(tmp_path, monkeypatch):
    """A delegated child's task drive is not the log the owner reads: the canonical root is."""
    canonical = tmp_path / "data"
    child = canonical / "task_drives" / "child"
    child.mkdir(parents=True)
    monkeypatch.setattr(utils, "_log_sink", None)
    ctx = _ctx(child)
    _run(child, monkeypatch, _failed_actor(), ctx=ctx)
    assert _rows(child) == []
    [row] = _rows(canonical)
    assert row["task_id"] == "child" and row["root_task_id"] == "root"
    budget_root = tmp_path / "budget"
    budget_root.mkdir()
    _run(child, monkeypatch, _failed_actor(), ctx=_ctx(child, budget_drive_root=str(budget_root)))
    assert len(_rows(budget_root)) == 1 and len(_rows(canonical)) == 1  # the task's budget root wins


def test_the_manual_collector_reuses_the_logged_run_failure(tmp_path, monkeypatch):
    from ouroboros.tools.review import _collect_review_findings
    from ouroboros.tools.review_response import parse_model_response, review_operation_fields
    from supervisor.log_addressing import make_server_log_sink

    frames = []
    monkeypatch.setattr(utils, "_log_sink", make_server_log_sink(SimpleNamespace(push_log=frames.append),
                                                                 tmp_path, running={}))
    ctx = _ctx(tmp_path)
    actor = _run(tmp_path, monkeypatch, _failed_actor(), ctx=ctx).actors[0]
    envelope = parse_model_response("requested-model", {**actor, **review_operation_fields(actor)}, None)
    _critical, _advisory, errored, raw = _collect_review_findings(ctx, [envelope])
    assert errored and raw[0]["error_event_logged"] is True
    assert len(_rows(tmp_path)) == len([row for row in frames if row.get("type") == "review_model_error"]) == 1
    assert ctx.pending_events == [] and ctx.event_queue.empty()


def test_a_failed_append_is_not_acknowledged_and_a_later_collection_writes_it_once(tmp_path, monkeypatch):
    ctx, frames = _ctx(tmp_path), []
    actor = _failed_actor()
    request = ReviewRequest(surface="multi_model_review", goal="review test", task_id="child", resolved_wave_id="wave")
    monkeypatch.setattr(utils, "_log_sink", frames.append)
    append = triad_review.append_jsonl
    monkeypatch.setattr(triad_review, "append_jsonl", lambda *a, **kw: False)
    triad_review.emit_review_run_errors(ctx, request, [actor], drive_root=tmp_path)
    assert actor.error_event_logged is False
    assert frames == _rows(tmp_path) == ctx.pending_events == [] and ctx.event_queue.empty()
    monkeypatch.setattr(triad_review, "append_jsonl", append)
    triad_review.emit_review_run_errors(ctx, request, [actor], drive_root=tmp_path)
    triad_review.emit_review_run_errors(ctx, request, [actor], drive_root=tmp_path)
    assert actor.error_event_logged is True
    assert len(frames) == len(_rows(tmp_path)) == 1


@pytest.mark.parametrize("stage,receipt", [("open", (True, False)), ("close", (False, True))])
def test_only_an_append_refused_before_writing_is_retried(tmp_path, monkeypatch, stage, receipt):
    ctx, frames, actor = _ctx(tmp_path), [], _failed_actor()
    request = ReviewRequest(surface="multi_model_review", goal="review test", task_id="child", resolved_wave_id="wave")
    monkeypatch.setattr(utils, "_log_sink", frames.append)
    _fail_error_append_once(monkeypatch, stage)
    for _ in range(3):
        triad_review.emit_review_run_errors(ctx, request, [actor], drive_root=tmp_path)
    assert _receipt(actor) == receipt and len(_rows(tmp_path)) == 1
    assert len(frames) == (1 if stage == "open" else 0)  # an unconfirmed row is never streamed either


def test_an_unconfirmed_append_survives_the_collector_and_the_recorded_rows(tmp_path, monkeypatch):
    from dataclasses import asdict

    from ouroboros.review_custody import _frozen_actor
    from ouroboros.review_seat_outcome import row_gap_actor
    from ouroboros.tools.plan_review_runtime import _plan_row_from_actor
    from ouroboros.tools.review import _collect_review_findings
    from ouroboros.tools.review_response import parse_model_response, review_operation_fields

    monkeypatch.setattr(utils, "_log_sink", None)
    _fail_error_append_once(monkeypatch, "close")
    ctx = _ctx(tmp_path)
    actor = _run(tmp_path, monkeypatch, _failed_actor(), ctx=ctx).actors[0]
    assert _receipt(actor) == (False, True)
    envelope = parse_model_response("requested-model", {**actor, **review_operation_fields(actor)}, None)
    _critical, _advisory, errored, [raw] = _collect_review_findings(ctx, [envelope])
    assert errored and _receipt(raw) == (False, True)
    slot = ReviewSlot(slot_id="slot-stable", model="requested-model")
    request = ReviewRequest(surface="multi_model_review", goal="review test", task_id="child")
    for row in (raw, _plan_row_from_actor(actor, slot), asdict(_frozen_actor(raw, slot))):
        rebuilt = [_frozen_actor(row, slot),
                   row_gap_actor(slot, "operation-7", row, state="custody_lost", reason="evidence unavailable")]
        assert [_receipt(item) for item in rebuilt] == [(False, True)] * 2
        triad_review.emit_review_run_errors(_ctx(tmp_path), request, rebuilt, drive_root=tmp_path)
    assert len(_rows(tmp_path)) == 1


def test_the_parsers_unconfirmed_append_marks_only_its_own_operation(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "_log_sink", None)
    older, same = (ReviewActorRecord(slot_id="slot-stable", model="m", status="ok", operation_id=op)
                   for op in ("operation-6", "operation-7"))
    ctx = _ctx(tmp_path)
    ctx._review_settled_attempts = {"older-cycle": older, "this-cycle": same}
    parsed = triad_review.parse_seat_answers({"results": [{
        "model": "m", "text": "unparseable", "slot_id": "slot-stable", "operation_id": "operation-7"}]}, {})
    _fail_error_append_once(monkeypatch, "close")
    for _ in range(2):
        triad_review.emit_review_model_error_events(ctx, parsed, source="multi_model_review")
    [record] = parsed.actor_records
    assert _receipt(record) == (False, True) and record.to_dict()["error_event_unconfirmed"] is True
    assert [_receipt(older), _receipt(same)] == [(False, False), (False, True)]
    assert len(_rows(tmp_path)) == 1
    older.status = "error"
    request = ReviewRequest(surface="plan_review", goal="review test", task_id="child")
    triad_review.emit_review_run_errors(ctx, request, [older], drive_root=tmp_path)
    assert _receipt(older) == (True, False) and len(_rows(tmp_path)) == 2  # another operation writes its own


class _TerminalProviderFailure:
    """The real coordinator's executor seam answered by a typed terminal provider HTTP 503."""

    def __init__(self, assignment, release=None):
        self.slot_id, self.release = assignment.slot.slot_id, release

    def restore_custody(self, _state):
        return None

    def set_pending_invocation_checkpoint(self, _checkpoint):
        return None

    def prompt_payload(self):
        return {"messages": []}

    def prompt_chars(self):
        return 0

    def failure_custody(self):
        return {}

    def execute(self):
        if self.release is not None and self.slot_id == "late":
            self.release.wait(5)
        error = RuntimeError(f"{self.slot_id}: provider HTTP 503")
        error.physical_attempt_capture = SimpleNamespace(state="unresolved", provider_status_code=503)
        raise error


def _model_errors(root):
    return [row for row in _rows(root) if row["type"] == "review_model_error"]


@pytest.mark.parametrize("first_append", ["confirmed", "refused", "unconfirmed"])
def test_same_cycle_replay_keeps_the_settled_operations_append_receipt(tmp_path, monkeypatch, first_append):
    """A keyed plan cycle replays a fast slot's settled API failure from exact-operation
    custody while its sibling is still in flight. The coordinator's successful append
    must reach that settled copy, so the replay never appends it again; a refused append
    stays unacknowledged, and the next replay writes it exactly once. A row whose close
    failed after the write is neither acknowledged nor written again."""
    import threading
    import time

    from ouroboros.review_custody import _ACTIVE
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_substrate import run_review_request

    monkeypatch.setattr(utils, "_log_sink", None)
    release = threading.Event()
    monkeypatch.setattr("ouroboros.review_substrate._review_route_executor",
                        lambda assignment, **_kw: _TerminalProviderFailure(assignment, release))
    request = ReviewRequest(surface="plan_review", goal="review", task_id="child", retry_key="plan_review:child:1")
    slots = [ReviewSlot(slot_id="fast", model="test/model", route=ReviewRouteKind.API_CHAT, timeout_sec=2.0),
             ReviewSlot(slot_id="late", model="test/model", route=ReviewRouteKind.API_CHAT, timeout_sec=0.05)]
    ctx, append = SimpleNamespace(), triad_review.append_jsonl
    try:
        if first_append == "refused":
            monkeypatch.setattr(triad_review, "append_jsonl", lambda *a, **kw: False)
        elif first_append == "unconfirmed":
            _fail_error_append_once(monkeypatch, "close")
        runs = [run_review_request(request, slots=slots, drive_root=tmp_path, usage_ctx=ctx)]
        monkeypatch.setattr(triad_review, "append_jsonl", append)
        runs += [run_review_request(request, slots=slots, drive_root=tmp_path, usage_ctx=ctx) for _ in range(2)]
    finally:
        release.set()
    late = runs[0].actors[1]["operation_id"]
    deadline = time.monotonic() + 5
    while any(entry.operation_id == late for entry in list(_ACTIVE.values())) and time.monotonic() < deadline:
        time.sleep(0.01)
    fast = [run.actors[0] for run in runs]
    assert len({actor["operation_id"] for actor in fast}) == 1  # one paid operation, replayed
    assert all(run.actors[1]["late_result_pending"] for run in runs)  # its sibling never settled meanwhile
    assert sorted(row["slot_id"] for row in _model_errors(tmp_path)) == ["fast", "late"]
    assert [_receipt(actor) for actor in fast] == {
        "confirmed": [(True, False)] * 3, "refused": [(False, False), (True, False), (True, False)],
        "unconfirmed": [(False, True)] * 3}[first_append]


def _keyed_plan_request(subject):
    key = f"plan_review:{subject}:1"
    return ReviewRequest(
        surface="plan_review", goal="review", task_id="child", retry_key=key,
        reconciliation_identity={"subject_hash": subject, "epoch": key, "roster_hash": "roster",
                                 "health_epoch": [], "root_task_id": "root", "task_attempt": 1,
                                 "review_contract": "frozen-contract"})


def _freeze_plan_row(ctx, actor, slot):
    """``ctx`` holding the recorded wave row of one plan actor, as a reconcile call reads it."""
    from ouroboros.review_custody import _freeze_roster_rows
    from ouroboros.tools.plan_review_runtime import _plan_row_from_actor

    ctx._review_frozen_rows = {"plan_review": _freeze_roster_rows(
        ctx, "plan_review", [_plan_row_from_actor(actor, slot)])}
    return ctx


@pytest.mark.parametrize("unconfirmed", [False, True])
def test_cold_recovery_of_a_logged_operation_keeps_the_recorded_receipt(tmp_path, monkeypatch, unconfirmed):
    """After a restart the settled copy is gone: the recorded plan wave row and the
    operation's complete producer CAS are its custody, and the receipt for that SAME
    operation must survive recovery."""
    from dataclasses import replace

    from ouroboros.observability import read_call_payload
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_substrate import run_review_request

    monkeypatch.setattr(utils, "_log_sink", None)
    monkeypatch.setattr("ouroboros.review_substrate._review_route_executor",
                        lambda assignment, **_kw: _TerminalProviderFailure(assignment))
    if unconfirmed:
        _fail_error_append_once(monkeypatch, "close")
    receipt = (not unconfirmed, unconfirmed)
    request = _keyed_plan_request("a" * 64)
    slot = ReviewSlot(slot_id="fast", model="test/model", route=ReviewRouteKind.API_CHAT)
    [actor] = run_review_request(request, slots=[slot], drive_root=tmp_path,
                                 usage_ctx=SimpleNamespace(drive_root=tmp_path)).actors
    assert _receipt(actor) == receipt and len(_model_errors(tmp_path)) == 1
    payload = read_call_payload(tmp_path, **actor["outcome"]["source_ref"])[1]
    assert "error_event_unconfirmed" not in payload["producer_outcome"]  # the keywords an older build reads
    assert payload.get("error_event_unconfirmed") is (True if unconfirmed else None)
    restarted = _freeze_plan_row(SimpleNamespace(drive_root=tmp_path), actor, slot)  # no settled copy
    [recovered] = run_review_request(replace(request, reconcile_only=True), slots=[slot],
                                     drive_root=tmp_path, usage_ctx=restarted).actors
    assert recovered["operation_id"] == actor["operation_id"]
    assert recovered["operation_state"] == "late_settled"  # rebuilt from the producer CAS
    assert _receipt(recovered) == receipt
    assert len(_model_errors(tmp_path)) == 1


class _LostProviderOutcome(_TerminalProviderFailure):
    """The same seam, answered by a send whose provider outcome stayed unknown."""

    def execute(self):
        error = RuntimeError("connection lost after dispatch")
        error.physical_attempt_capture = SimpleNamespace(state="unresolved", provider_status_code=None)
        raise error


@pytest.mark.parametrize("unconfirmed", [False, True])
def test_the_no_resend_view_keeps_its_operations_append_receipt(tmp_path, monkeypatch, unconfirmed):
    """A send with an unknown outcome is never repeated: a reconcile in the same process answers with a
    synthetic view of that operation, which keeps what its row and producer receipt recorded."""
    from dataclasses import replace

    from ouroboros import review_custody
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_substrate import run_review_request

    monkeypatch.setattr(review_custody, "_ACTIVE", {})
    monkeypatch.setattr(review_custody, "_NO_RESEND", {})
    monkeypatch.setattr(utils, "_log_sink", None)
    monkeypatch.setattr("ouroboros.review_substrate._review_route_executor",
                        lambda assignment, **_kw: _LostProviderOutcome(assignment))
    if unconfirmed:
        _fail_error_append_once(monkeypatch, "close")
    request = _keyed_plan_request("b" * 64)
    slot = ReviewSlot(slot_id="fast", model="test/model", route=ReviewRouteKind.API_CHAT)
    ctx = SimpleNamespace(drive_root=tmp_path)
    [actor] = run_review_request(request, slots=[slot], drive_root=tmp_path, usage_ctx=ctx).actors
    assert actor["operation_state"] == "custody_lost" and _receipt(actor) == (not unconfirmed, unconfirmed)
    [view] = run_review_request(replace(request, reconcile_only=True), slots=[slot], drive_root=tmp_path,
                                usage_ctx=_freeze_plan_row(ctx, actor, slot)).actors
    assert view["error"].startswith("Provider outcome remains unknown")  # the fenced view, not the receipt
    assert view["operation_id"] == actor["operation_id"] and _receipt(view) == _receipt(actor)
    assert len(_model_errors(tmp_path)) == 1


@pytest.mark.parametrize("stage", ["open", "close"])
def test_a_terminal_failure_after_a_custody_gap_is_written_once(tmp_path, monkeypatch, stage):
    """The gap's row says the outcome is unknown, so it does not cover the failure collected later. That
    settlement's own receipt decides its replay: an unconfirmed row stays, a refused one is retried."""
    from dataclasses import asdict

    from ouroboros.observability import read_call_payload
    from ouroboros.review_dispatch import review_operation_binding
    from ouroboros.review_operation import recover_review_producer
    from ouroboros.review_seat_outcome import retain_collected_outcome, row_gap_actor

    monkeypatch.setattr(utils, "_log_sink", None)
    request = ReviewRequest(surface="multi_model_review", goal="review test", task_id="child")
    slot = ReviewSlot(slot_id="slot-stable", model="requested-model")
    gap = row_gap_actor(slot, "operation-7", None, state="custody_lost", reason="outcome unknown")
    triad_review.emit_review_run_errors(None, request, [gap], drive_root=tmp_path)
    actor = _failed_actor()
    actor.recovery_binding = review_operation_binding(request, slot, "operation-7")
    _fail_error_append_once(monkeypatch, stage)
    assert retain_collected_outcome(tmp_path, request, slot, actor) is actor  # the attach-only save
    payload = read_call_payload(tmp_path, task_id="child", call_id="operation-7_error")[1]
    assert "error_event_unconfirmed" not in payload["producer_outcome"]
    assert payload.get("error_event_unconfirmed") is (True if stage == "close" else None)
    open_row = {**asdict(gap), "recovery_binding": actor.recovery_binding}  # holds the gap's receipt only
    replayed = recover_review_producer(tmp_path, request, slot, open_row)
    assert replayed.operation_state == "late_settled" and _receipt(replayed) == (False, stage == "close")
    triad_review.emit_review_run_errors(None, request, [replayed], drive_root=tmp_path)
    assert [row["failure_code"] for row in _rows(tmp_path)] == ["review_custody_lost", "provider_unavailable"]


@pytest.mark.parametrize("stage", ["open", "close", "confirmed"])
def test_an_unsaved_collected_outcome_keeps_its_append_fact_for_the_next_collection(tmp_path, monkeypatch, stage):
    """The finished run's failure reached the events log, but its result receipt did not save: collection stays
    deferred and the next read collects the SAME operation again. What became of that append outlives the
    unsaved receipt, so a logged or unconfirmed row is never written twice; one refused before writing is retried."""
    from ouroboros import observability
    from ouroboros.observability import read_call_payload
    from ouroboros.review_dispatch import review_operation_binding
    from ouroboros.review_seat_outcome import retain_collected_outcome

    monkeypatch.setattr(utils, "_log_sink", None)
    request = ReviewRequest(surface="multi_model_review", goal="review test", task_id="child")
    slot = ReviewSlot(slot_id="slot-stable", model="requested-model")
    real_persist, armed = observability.persist_call, [True]

    def persist(root, **kw):
        if kw["call_id"] == "operation-7_error" and armed:
            armed.clear()
            raise OSError(errno.EIO, "injected result receipt failure")
        return real_persist(root, **kw)

    monkeypatch.setattr(observability, "persist_call", persist)
    if stage != "confirmed":
        _fail_error_append_once(monkeypatch, stage)

    def collect():
        actor = _failed_actor()  # each read rebuilds the actor from the run, without the earlier attempt's facts
        actor.recovery_binding = review_operation_binding(request, slot, "operation-7")
        return retain_collected_outcome(tmp_path, request, slot, actor)

    assert collect() is None  # deferred: the receipt is not saved
    assert len(_rows(tmp_path)) == (0 if stage == "open" else 1)
    again = collect()
    receipt = {"open": (True, False), "close": (False, True), "confirmed": (True, False)}[stage]
    assert again is not None and _receipt(again) == receipt
    assert len(_rows(tmp_path)) == 1
    payload = read_call_payload(tmp_path, task_id="child", call_id="operation-7_error")[1]
    assert (payload["producer_outcome"]["error_event_logged"], payload.get("error_event_unconfirmed") is True) == receipt


@pytest.mark.parametrize("stage", ["close", "confirmed"])
def test_a_store_that_refuses_every_manifest_never_lets_a_collection_write_the_row(tmp_path, monkeypatch, stage):
    """One persistent fault (every call manifest refused) fails the receipt and any record of the append alike.
    The append therefore waits for durable proof that it may have begun: faulted collections write nothing,
    and the first collection the store accepts writes the row once and keeps what became of it."""
    from ouroboros import observability
    from ouroboros.review_dispatch import review_operation_binding
    from ouroboros.review_seat_outcome import retain_collected_outcome

    monkeypatch.setattr(utils, "_log_sink", None)
    request = ReviewRequest(surface="multi_model_review", goal="review test", task_id="child")
    slot = ReviewSlot(slot_id="slot-stable", model="requested-model")
    real_manifest, faulted = observability.write_call_manifest, [True]

    def manifest(*args, **kw):
        if faulted:
            raise OSError(errno.EIO, "injected manifest publication failure")
        return real_manifest(*args, **kw)

    monkeypatch.setattr(observability, "write_call_manifest", manifest)
    if stage == "close":
        _fail_error_append_once(monkeypatch, stage)

    def collect():
        actor = _failed_actor()
        actor.recovery_binding = review_operation_binding(request, slot, "operation-7")
        return retain_collected_outcome(tmp_path, request, slot, actor)

    assert collect() is None and collect() is None
    assert _rows(tmp_path) == []
    faulted.clear()
    settled = collect()
    assert settled is not None and _receipt(settled) == ((False, True) if stage == "close" else (True, False))
    assert collect() is not None and len(_rows(tmp_path)) == 1


def _collector(tmp_path, actor_factory=None):
    from ouroboros.review_dispatch import review_operation_binding
    from ouroboros.review_seat_outcome import retain_collected_outcome

    request = ReviewRequest(surface="multi_model_review", goal="review test", task_id="child")
    slot = ReviewSlot(slot_id="slot-stable", model="requested-model")

    def collect():
        actor = (actor_factory or _failed_actor)()
        actor.recovery_binding = review_operation_binding(request, slot, actor.operation_id)
        return retain_collected_outcome(tmp_path, request, slot, actor)
    return collect


def test_two_cold_readers_of_one_operation_write_its_row_once(tmp_path, monkeypatch):
    """Two collectors of the same dead-controller operation (a late reply and a pending read) both find no
    record of its append; the second records its own only after the first has claimed and written the row.
    The record is claimed by an exclusive create, so the second reads the first's fact instead of appending."""
    from ouroboros import observability

    monkeypatch.setattr(utils, "_log_sink", None)
    collect, real_manifest, armed = _collector(tmp_path), observability.write_call_manifest, [True]

    def manifest(*args, **kw):
        if kw["call_id"].endswith("_error_append") and armed:
            armed.clear()
            assert collect() is not None  # the other reader runs whole inside this reader's check-to-write gap
        return real_manifest(*args, **kw)

    monkeypatch.setattr(observability, "write_call_manifest", manifest)
    late = collect()
    assert not armed and late is not None and _receipt(late) == (True, False)
    assert len(_rows(tmp_path)) == 1


def test_a_claim_that_vanished_after_refusing_this_reader_defers_without_writing(tmp_path, monkeypatch):
    """The exclusive create refused (another reader held the claim) but the claim is gone on reread (its holder
    released it after a refusal before writing): only a claimant ever writes the row, so this reader waits."""
    from ouroboros import observability

    monkeypatch.setattr(utils, "_log_sink", None)
    collect, real_manifest, armed = _collector(tmp_path), observability.write_call_manifest, [True]

    def manifest(*args, **kw):
        if kw["call_id"].endswith("_error_append") and armed:
            armed.clear()
            raise FileExistsError(errno.EEXIST, "claimed by another reader, released before this reread")
        return real_manifest(*args, **kw)

    monkeypatch.setattr(observability, "write_call_manifest", manifest)
    assert collect() is None and _rows(tmp_path) == []
    settled = collect()
    assert settled is not None and _receipt(settled) == (True, False) and len(_rows(tmp_path)) == 1


def test_a_failed_claim_lookup_is_no_claim_and_an_unreadable_existing_one_is_never_appended_twice(tmp_path, monkeypatch):
    """EIO reading the claim path proves nothing (N3): with no claim yet, the exclusive create decides, so the
    first collection writes the row once and settles it instead of recording an unconfirmed append that
    suppresses the row forever. Once a claim exists, an unreadable one refuses the create and reads as unconfirmed."""
    import pathlib

    monkeypatch.setattr(utils, "_log_sink", None)
    collect, real_read, armed = _collector(tmp_path), pathlib.Path.read_bytes, [True]

    def read_bytes(path):
        if path.name.endswith("_error_append.json") and armed:
            if armed[0] is True:
                armed.clear()
            raise OSError(errno.EIO, "injected claim lookup failure")
        return real_read(path)

    monkeypatch.setattr(pathlib.Path, "read_bytes", read_bytes)
    first = collect()
    assert first is not None and _receipt(first) == (True, False) and len(_rows(tmp_path)) == 1
    armed.append("always")
    later = collect()
    assert later is not None and _receipt(later) == (False, True) and len(_rows(tmp_path)) == 1
    armed.clear()
    assert _receipt(collect()) == (True, False) and len(_rows(tmp_path)) == 1


@pytest.mark.parametrize("refusal", ["unsupported", "eio"])
def test_an_interrupted_seat_settles_without_waiting_on_an_append_record(tmp_path, monkeypatch, refusal):
    """A cancelled run is no model loss (the one emitter writes nothing for it), so it needs no record of an
    append: a store that cannot make that record never holds its outcome back. A failure that does owe a row
    is retained without it when the store cannot create records exclusively at all, and otherwise waits."""
    from ouroboros import observability

    monkeypatch.setattr(utils, "_log_sink", None)
    real_manifest = observability.write_call_manifest

    def manifest(*args, **kw):
        if kw["call_id"].endswith("_error_append"):
            if refusal == "eio":
                raise OSError(errno.EIO, "injected record failure")
            raise observability.CallManifestPublicationUnsupported("no exclusive create here")
        return real_manifest(*args, **kw)

    monkeypatch.setattr(observability, "write_call_manifest", manifest)

    def cancelled():
        actor = _failed_actor()
        actor.failure_code = "review_run_cancelled"
        return actor

    settled = _collector(tmp_path, cancelled)()
    assert settled is not None and _receipt(settled) == (False, False)
    failed = _collector(tmp_path)()
    assert (failed is None) if refusal == "eio" else (failed is not None and _receipt(failed) == (False, False))
    assert _rows(tmp_path) == []


def test_an_append_record_covers_only_its_own_owed_operation(tmp_path, monkeypatch):
    """Another operation's record lends nothing, and an answer that owes no row gets no record and no flag."""
    from ouroboros.observability import read_call_payload
    from ouroboros.review_dispatch import review_operation_binding
    from ouroboros.review_seat_outcome import retain_collected_outcome

    monkeypatch.setattr(utils, "_log_sink", None)
    request = ReviewRequest(surface="deep_self_review", goal="review test", task_id="child")
    slot = ReviewSlot(slot_id="slot-stable", model="requested-model")
    answered = ReviewActorRecord(slot_id="slot-stable", model="m", status="ok", raw_text="# Review\nAll checks passed.",
                                 operation_id="operation-9")
    collected = []
    for actor in (_failed_actor(), _failed_actor(), answered):
        actor.operation_id = "operation-8" if len(collected) == 1 else actor.operation_id
        actor.recovery_binding = review_operation_binding(request, slot, actor.operation_id)
        collected.append(retain_collected_outcome(tmp_path, request, slot, actor))
    assert [_receipt(actor) for actor in collected] == [(True, False), (True, False), (False, False)]
    assert [row["operation_id"] for row in _rows(tmp_path)] == ["operation-7", "operation-8"]
    with pytest.raises(FileNotFoundError):
        read_call_payload(tmp_path, task_id="child", call_id="operation-9_error_append")


def test_a_successor_or_another_operation_inherits_no_append_fact():
    from ouroboros.review_continuation import START_UNSENT, continued_row, unsent_row
    from ouroboros.review_seat_outcome import row_gap_actor

    row = {"slot_id": "slot-stable", "operation_id": "operation-7", "operation_state": "custody_lost",
           "error_event_logged": True, "error_event_unconfirmed": True}
    decision = {"operation_id": "operation-8", "invocation_id": "token", "supersedes": "operation-7"}
    for successor in (continued_row(row, decision, {}), unsent_row(row, decision, {}, START_UNSENT)):
        assert not {"error_event_logged", "error_event_unconfirmed"} & successor.keys()
    slot = ReviewSlot(slot_id="slot-stable", model="m")
    for operation, state, receipt in (("operation-7", "custody_lost", (True, True)),
                                      ("operation-8", "custody_lost", (False, False)),
                                      ("operation-7", "not_dispatched", (False, False))):
        assert _receipt(row_gap_actor(slot, operation, row, state=state, reason="gap")) == receipt


def test_a_receipt_marks_only_its_own_settled_operation(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "_log_sink", None)
    older, same = (ReviewActorRecord(slot_id="slot-stable", model="m", status="error", operation_id=op)
                   for op in ("operation-6", "operation-7"))
    ctx = _ctx(tmp_path)
    ctx._review_settled_attempts = {"older-cycle": older, "this-cycle": same}
    request = ReviewRequest(surface="plan_review", goal="review test", task_id="child")
    triad_review.emit_review_run_errors(ctx, request, [_failed_actor()], drive_root=tmp_path)
    assert (older.error_event_logged, same.error_event_logged) == (False, True)


def test_awaited_valid_and_report_answers_write_no_error(tmp_path, monkeypatch):
    from ouroboros.tools.scope_review_contract import SCOPE_REQUIRED_ITEMS

    monkeypatch.setattr(utils, "_log_sink", None)
    for actor, surface in (
        (ReviewActorRecord(slot_id="slot-stable", model="m", status="error", operation_state="pending_dispatch"),
         "multi_model_review"),
        (ReviewActorRecord(slot_id="slot-stable", model="m", status="ok", raw_text=json.dumps([
            {"item": item, "verdict": "PASS", "severity": "advisory", "reason": "checked"}
            for item in sorted(SCOPE_REQUIRED_ITEMS)])),
         "scope_review"),
        (ReviewActorRecord(slot_id="slot-stable", model="m", status="ok", raw_text="# Review\nAll checks passed."),
         "deep_self_review"),
    ):
        _run(tmp_path, monkeypatch, actor, surface=surface)
    assert _rows(tmp_path) == []


@pytest.mark.parametrize("text,status", [("unparseable", "parse_failure"), ("I cannot review this. []", "parse_failure")])
def test_the_skill_parser_records_its_specific_failure_without_invented_ids(tmp_path, monkeypatch, text, status):
    monkeypatch.setattr(utils, "_log_sink", None)
    parsed = triad_review.parse_seat_answers({"results": [{"model": "m", "text": text}]}, {"": ("skill",)})
    ctx = SimpleNamespace(drive_logs=lambda: tmp_path / "logs")  # a context exposing only its log dir
    triad_review.emit_review_model_error_events(ctx, parsed, source="skill_review", skill_name="demo")
    [row] = _rows(tmp_path)
    assert row["status"] == status and row["error"] and row["skill"] == "demo"
    assert not any(row.get(key) for key in ("task_id", "root_task_id", "slot_id", "review_wave_id"))


def test_the_recorded_operation_binding_outranks_the_collecting_context(tmp_path, monkeypatch):
    """A result collected under another context keeps its producer's lineage (``review_operation_binding``)."""
    monkeypatch.setattr(utils, "_log_sink", None)
    binding = {"task_id": "producer-child", "root_task_id": "producer-root", "parent_task_id": "producer-parent"}
    parsed = triad_review.parse_seat_answers({"results": [{
        "model": "m", "text": "provider refused", "verdict": "ERROR", "recovery_binding": binding}]}, {})
    triad_review.emit_review_model_error_events(_ctx(tmp_path), parsed, source="multi_model_review")
    [row] = _rows(tmp_path)
    assert all(row[key] == value for key, value in binding.items())


class _DirectExecutor:
    def __init__(self, assignment, **kwargs):
        self.assignment = assignment

    def prompt_payload(self):
        return {"prompt": "review evidence"}

    def failure_custody(self):
        return {"provider": "claudexor", "delegated_run_id": "run-direct", "delegated_run_started": True}

    def execute(self):
        from ouroboros.review_execution import ReviewRouteUnavailable

        error = ReviewRouteUnavailable("direct provider failure", code="provider_unavailable")
        error.reported_cause = "upstream service stopped"
        raise error


@pytest.fixture
def direct_review_boundaries(monkeypatch):
    """A session availability probe must never prepare an owned engine or use a socket."""
    import socket
    from ouroboros import claudexor_daemon

    def forbidden(*_args, **_kwargs):
        pytest.fail("system review test crossed an unmocked daemon/network boundary")

    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)


@pytest.mark.parametrize("empty", [False, True])
def test_the_system_reviews_direct_failure_reaches_the_canonical_log(
    tmp_path, monkeypatch, direct_review_boundaries, empty,
):
    """``/review`` (surface=system) runs deep_self_review's direct executor, outside the
    coordinator: its failure (exception or empty product) still writes the one error."""
    from ouroboros import deep_self_review
    from ouroboros import claudexor_daemon, subagents
    from ouroboros.review_execution import ReviewAttemptResult
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.review_change import run_review_change
    from tests.review_pool_rosters import mixed_pool_rows, pool_roster, pool_seat, set_review_pool

    repo, canonical = tmp_path / "repo", tmp_path / "data"
    drive = canonical / "task_drives" / "child"
    repo.mkdir()
    (drive / "memory").mkdir(parents=True)
    (repo / "BIBLE.md").write_text("# BIBLE\n", encoding="utf-8")
    ctx = ToolContext(repo_dir=repo, drive_root=drive)
    ctx.task_id = "child"
    ctx.task_metadata = {"root_task_id": "root"}
    set_review_pool(monkeypatch, pool_roster(*mixed_pool_rows(), pool_seat(
        "deep-session", "codex=gpt-5.6-sol", kind="agent_session", effort="xhigh", marked=False)))
    availability, executed = [], []
    gateway = SimpleNamespace(close=lambda: availability.append("closed"))

    def ensure_gateway(**kwargs):
        assert kwargs == {"admission_wait_sec": 0}
        availability.append("gateway")
        return gateway

    def healthy_route(actual_gateway, route, shape, **kwargs):
        assert actual_gateway is gateway and route == "codex"
        assert kwargs["route_model"] == "gpt-5.6-sol"
        availability.append("healthy")
        return "", ""

    class DirectFailure(_DirectExecutor):
        def execute(self):
            executed.append(self.assignment)
            if empty:
                return ReviewAttemptResult(message={"content": ""}, raw_text="", usage=self.failure_custody())
            return super().execute()

    # Availability precedes the executor: declare that route healthy without
    # starting the daemon. Keep real route selection and deep error handling.
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", ensure_gateway)
    monkeypatch.setattr(subagents, "route_health", healthy_route)
    frames = []
    monkeypatch.setattr(utils, "_log_sink", frames.append)
    monkeypatch.setattr("ouroboros.review_execution._review_route_executor", DirectFailure)
    monkeypatch.setattr("ouroboros.review_native_episode.review_native_transcript_bound", lambda *a, **kw: 400_000)
    monkeypatch.setattr(deep_self_review, "_record_execution", lambda *a, **kw: None)
    monkeypatch.setattr(deep_self_review, "_retrieving_task", lambda *a, **kw: ("review", {
        "memory": {"inlined": 0, "total": 0, "dispositions": {}}, "bible_chars": 0,
        "required_sources": [], "governance_manifest": []}))
    result = run_review_change(ctx, subject="system", surface="system", reviewers=["deep-session"])
    assert availability == ["gateway", "healthy", "closed"]
    [assignment] = executed
    assert assignment.slot.slot_id == "deep-session" and assignment.slot.route.value == "agent_session"
    assert result["usage"]["reason_code"] == "deep_self_review_error"
    assert result["usage"]["execution_status"] == "infra_failed"
    assert result["report_delivered"] is False
    [seat] = result["rows"]  # the failed seat keeps its reason on the record row itself
    assert seat["status"] == "error" and seat["failure_code"] == "deep_self_review_error"
    assert seat["reported_cause"].strip(), seat
    assert _rows(drive) == []  # a child's task drive is not the owner's canonical log
    [row] = _rows(canonical)
    assert row["type"] == "review_model_error" and row["source"] == "deep_self_review"
    assert row["error"] == ("empty response" if empty else "direct provider failure")
    if not empty:
        assert row["reported_cause"] == "upstream service stopped" and row["failure_code"] == "provider_unavailable"
    assert row["slot_id"] == "deep-session" and row["task_id"] == "child" and row["root_task_id"] == "root"
    assert row["delegated_run_id"] == "run-direct" and row["provider"] == "claudexor"
    assert row["review_wave_id"].startswith("wave-")  # the system review's own round
    assert row["prompt_ref"].get("call_id", "").endswith("_prompt")
    assert len(frames) == 1
    assert frames[0]["type"] == row["type"] and frames[0]["error"] == row["error"]
    assert not (drive / "memory" / "deep_review.md").exists()
