"""A stopped Plan participant continues only by ``plan_task(continue_seats=...)``, inside its own ask.

The participant's first ask stops (no answered row exists, so no earlier thread is known to the
next-ask continuation); its original START body holds the engine thread it ran on. The explicit
choice records one decision in the ask's ledger record, reopens the same participant of the same
ask and revision, and sends ONE new turn of that thread (never ``continueFrom``, which the engine
refuses on a thread turn); no new ask is prepared. Only the engine is scripted: the plan record,
substrate, custody, ledger and the released-reply hook are real. That START is also what names the
stopped seat's thread as the task's material for retention and Keep, never as an answer.
"""
from __future__ import annotations

import errno
import json
import threading
import time
from contextlib import nullcontext
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace

import pytest

from ouroboros import owner_keep, plan_record
from ouroboros import review_thread_retention as rt
from ouroboros.review_ledger import load_record
from ouroboros.task_store import read_document
from tests._review_session_route_shared import FakeGateway, _owned_gateway_uses_each_test_transport  # noqa: F401
from tests._review_session_route_shared import _terminal_detail, fake_route as _fake_route
from tests._review_session_route_shared import engine as engine, sealed as sealed
# Import before fake_route can replace the gateway class captured by ClaimEngine's transport.
from tests._claim_engine_shared import ClaimEngine
from tests._plan_harness import CLEAN, harness as _harness
from tests._plan_tool_calls import _call, _write
from tests._owner_keep_answer import outside_store
from tests.test_review_thread_retention import KEEP, Engine, _keep, _publish_queue, _route_keep, _row, _tool_keep

harness, fake_route = _harness, _fake_route
RESUMABLE = {"cause": "vendor_limit", "carriers": ["native"], "resetsAt": None, "session": None,
             "workspace": {"kind": "none", "root": None}}
OFFER = "Continuable stopped participants (plan_task(continue_seats=[{seat_id, operation_id}])): "
UNAVAILABLE = "Reviewer continuation unavailable: "


@pytest.fixture
def plan_session(harness, fake_route, monkeypatch):
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_substrate import ReviewSlot
    from ouroboros.tools.plan_review_runtime import PLAN_REVIEW_MAX_TOKENS

    harness.state["slots"] = [ReviewSlot(
        slot_id="s2", model="fake-review=fake-small", effort="high", role_hint="plan reviewer", subagent_id="s2",
        route=ReviewRouteKind.AGENT_SESSION, session_target="fake-review=fake-small",
        max_tokens=PLAN_REVIEW_MAX_TOKENS, default_temperature=0.2)]
    engine = SimpleNamespace(threads=[], turns=[], keys={}, fates={"run-1": "stop"}, runs=[], observed_models={})

    def create_thread(self, request, *, idempotency_key):
        engine.threads.append(dict(request))
        return {"id": "thread-1"}

    def start_thread_turn(self, thread_id, request, *, idempotency_key):
        engine.turns.append((thread_id, dict(request), str(idempotency_key)))
        run_id = engine.keys.setdefault(str(idempotency_key), f"run-{len(engine.keys) + 1}")
        return {"runId": run_id, "turnId": f"turn-{run_id}"}

    def get_run(self, run_id, **_kw):
        engine.runs.append(run_id)
        if engine.fates.get(run_id) == "stop":
            detail = _terminal_detail("PARTIAL PLAN NOTES", state="failed")
            detail["summary"].update(failure={"code": "vendor_limit", "safeMessage": "Vendor window reached"},
                                     resumable=dict(RESUMABLE))
        else:
            detail = _terminal_detail(CLEAN)
        if run_id in engine.observed_models:  # the same final-attempt file used in an actual session
            final = self.run_dir / "final"
            final.mkdir(parents=True, exist_ok=True)
            (final / "telemetry.yaml").write_text(json.dumps({"run_id": run_id, "final_attempt_id": "a01", "attempts": [{
                "attempt_id": "a01", "harness_id": "fake-review", "observed_model": engine.observed_models[run_id],
            }]}), encoding="utf-8")
            detail["summary"]["runDir"] = str(self.run_dir)
        return detail

    monkeypatch.setattr(FakeGateway, "create_thread", create_thread, raising=False)
    monkeypatch.setattr(FakeGateway, "start_thread_turn", start_thread_turn, raising=False)
    monkeypatch.setattr(FakeGateway, "get_thread", lambda self, thread_id: {"id": thread_id, "turns": [
        {"id": f"turn-{run}", "runId": run} for run in engine.keys.values()]}, raising=False)
    monkeypatch.setattr(FakeGateway, "get_run", get_run)
    harness.engine = engine
    return harness


def _participant(h, task_id="task-1"):
    ask = plan_record.load_plan_record(h.drive, task_id)["asks"][-1]
    return ask, ask["participants"][0]


def test_a_hot_plan_refusal_keeps_the_prompt_page_after_clearing_its_pending_token(plan_session, monkeypatch):
    from ouroboros import delegate_custody, delegate_pending, dialogue_store
    from ouroboros.review_session_custody import review_claim_failure
    from ouroboros.tools import plan_ask, plan_dialogue

    h = plan_session
    ctx = h.make_ctx()
    ctx.current_chat_id = 1
    marker = "ROOM_DECISION " * 1_200
    dialogue_store.append(h.drive, "chat", {"chat_id": 1, "direction": "in", "text": marker})
    # The engine first advertises a tighter text limit at dispatch, after layout.
    monkeypatch.setattr(plan_dialogue, "session_input_limits", lambda slots: {})
    monkeypatch.setattr(FakeGateway, "ask_input_limits", lambda _self, *, capabilities=None: {"fake-review": {"prompt_budget": 8_000}}, raising=False)
    sends = []
    checkpoint = plan_ask.checkpoint_participant

    def unexpected_body(*_args):
        pytest.fail("the Plan checkpoint read the full saved POST body")

    def checkpoint_without_body(*args, **kwargs):
        with monkeypatch.context() as patch:
            patch.setattr(delegate_pending, "request_body", unexpected_body)
            return checkpoint(*args, **kwargs)

    monkeypatch.setattr(plan_ask, "checkpoint_participant", checkpoint_without_body)

    def refuse(_self, _thread, request, *, idempotency_key):
        _, seat = _participant(h)
        recorded = delegate_custody.invocation_record(h.drive, idempotency_key)
        sends.append((seat["room_delivery"], recorded["work_order_source_request"], request["prompt"]))
        raise review_claim_failure("engine_claim_refused", "The claim closed before binding a run", {
            "status": "refused", "cost_kind": "unknown"})

    monkeypatch.setattr(FakeGateway, "start_thread_turn", refuse)
    _write(ctx, ask=["s2"])
    seat = _settled(h, "failed")
    assert len(sends) == 1 and not h.engine.runs, seat
    [(layout, recorded, prompt)] = sends
    assert layout["conversation_inline_rows"] == 0 and layout["prepared_inline_rows"] == 1  # already at POST
    assert recorded["turn_sources"]["prompt"] and "ROOM_DECISION" not in prompt
    assert seat["status"] == "failed" and seat["failure_code"] == "engine_claim_refused"
    assert seat["prompt_paged"] is True and not seat.get("delegated_run_id")
    assert seat["room_delivery"]["conversation_inline_rows"] == 0
    assert seat["room_delivery"]["prepared_inline_rows"] == 1
    assert "0 of 1 conversation rows inline" in _call(ctx)[0]


def _eventually(read, ok, what):
    """The released-reply hook settles and publishes on its own thread."""
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        value = read()
        if ok(value):
            return value
        time.sleep(0.05)
    raise AssertionError(f"{what} never happened: {read()}")


def _settled(h, status):
    return _eventually(lambda: _participant(h)[1], lambda participant: participant.get("status") == status,
                       f"participant reaching {status}")


def _offered(h, ctx):
    """A stopped seat is offered once both its participant and ledger carry the stop."""
    stopped = _settled(h, "failed")
    text = _eventually(lambda: _call(ctx)[0], lambda read: OFFER in read, "the read offering the stopped participant")
    return stopped, json.loads(text.split(OFFER)[1].splitlines()[0])


def _hold_the_stopped_worker(monkeypatch):
    """The stopped seat's worker parks right after its reply hook (participant failed, ledger seat settled, first
    frame written), while custody still holds its live entry; ``release`` lets it finish its publication."""
    from ouroboros.review_continuation import PREFIX
    from ouroboros.tools import plan_ask

    held, release, publish = threading.Event(), threading.Event(), plan_ask.settle_released_reply

    def settle(usage_ctx, *, actor, **kw):
        publish(usage_ctx, actor=actor, **kw)
        if not str(getattr(actor, "operation_id", "") or "").startswith(PREFIX):
            held.set()
            release.wait(120)

    monkeypatch.setattr(plan_ask, "settle_released_reply", settle)
    return held, release


def _live_operations():
    from ouroboros.review_custody import _ACTIVE, _ACTIVE_LOCK

    with _ACTIVE_LOCK:
        return {entry.operation_id for entry in _ACTIVE.values()}


@pytest.mark.parametrize("busy_checkpoint", [False, True], ids=["before-terminal-read", "checkpoint-read-busy"])
def test_plan_collects_its_addressed_seat_after_worker_loss_before_barrier(plan_session, monkeypatch, busy_checkpoint):
    from ouroboros import delegate_invocation, review_custody, review_execution, store, task_store
    from ouroboros.tools.plan_review_runtime import checkpoint_participant
    from tests.test_plan_organ_03_port import _persist_prompt
    from tests.test_review_operation_collection import ObservingGateway, _observe

    h = plan_session
    ctx = h.make_ctx()
    _write(ctx)  # the real plan_task record, without a paid ask yet
    if not busy_checkpoint:  # a legacy neighbor is only needed for the first case
        from ouroboros import dialogue_store
        from ouroboros.tools import plan_dialogue

        ctx.current_chat_id = 1
        dialogue_store.append(h.drive, "chat", {"chat_id": 1, "direction": "in", "text": "ROOM_DECISION " * 1_200})
        monkeypatch.setattr(plan_dialogue, "session_input_limits", lambda slots: {})
        monkeypatch.setattr(FakeGateway, "ask_input_limits", lambda _self, *, capabilities=None: {"fake-review": {"prompt_budget": 8_000}}, raising=False)
        h.state["slots"].append(replace(h.state["slots"][0], slot_id="s3", subagent_id="s3"))

    class WorkerLost(BaseException):
        pass

    observed = {}
    start = FakeGateway.start_thread_turn

    def observe_send(self, *args, idempotency_key, **kwargs):
        ask, seat = _participant(h)
        if not busy_checkpoint:
            assert not ask["participants"][1].get("pending_invocation_id")
            assert seat["room_delivery"]["conversation_inline_rows"] == 0
            assert seat["room_delivery"]["prepared_inline_rows"] == 1
        assert seat.get("pending_invocation_id") == idempotency_key
        observed.update(seat)
        return start(self, *args, idempotency_key=idempotency_key, **kwargs)

    def lose_reader(*_, **_kwargs):
        raise WorkerLost

    def lose_before_barrier(*, request, slots, run_slot, **kwargs):
        # Inline the physical worker; the real executor writes START_REQUESTED and binds the run.
        # Death before observing its answer leaves neither an actor row nor an in-process join.
        if not busy_checkpoint:
            _persist_prompt(h.drive, replace(request), slots[1], "unbound-old-operation")
        run_slot(slots[0], "first-plan-operation", {}, None, None)
        pytest.fail("the worker did not stop")

    with monkeypatch.context() as patch:
        patch.setattr(FakeGateway, "start_thread_turn", observe_send)
        patch.setattr(review_custody, "run_custodied_review_slots", lose_before_barrier)
        patch.setattr(review_execution, "_poll_session_terminal", lose_reader)
        with pytest.raises(WorkerLost):
            _call(ctx, ask=["s2"] if busy_checkpoint else ["s2", "s3"])

    ask, seat = _participant(h)
    token = observed["pending_invocation_id"]
    assert seat["checkpoint_required"] is True
    assert seat["status"] == "pending" and seat["operation_id"] == observed["operation_id"] == "first-plan-operation"
    recorded = delegate_invocation.invocation_record(h.drive, token)
    assert (recorded["run_id"], recorded["request"]["_thread_id"]) == ("run-1", "thread-1")

    class PlanObserver(ObservingGateway):
        def get_thread(self, thread_id):
            if thread_id != "thread-1":
                pytest.fail(f"Plan collection read unexpected thread {thread_id}")
            self.calls.append(("get_thread", thread_id))
            return {"thread": {"id": thread_id, "headRunId": "run-1"},
                    "turns": [{"id": "turn-run-1", "runId": "run-1"}]}

        def get_run_artifact(self, run_id, path):
            if (run_id, path) != ("run-1", "events.jsonl"):
                pytest.fail(f"Plan collection read unexpected artifact {run_id}/{path}")
            return super().get_run_artifact(run_id, path)

    def assert_retained_thread(answered):
        assert (answered["review_thread_id"], answered["review_turn_id"]) == ("thread-1", "turn-run-1")
        assert answered["review_thread_receipt"]["run_id"] == "run-1"

    reads = []

    def observe_terminal(**_kwargs):
        reads.append(("handshake",))
        return PlanObserver({**_terminal_detail(CLEAN), "runId": "run-1"}, reads)

    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", observe_terminal)
    run_reads = [("handshake",), ("get_run", "run-1")]
    pending_pass = [*run_reads, ("close",)]
    settled_pass = [*run_reads, ("get_thread", "thread-1"), ("artifact", "events.jsonl"), ("close",)]
    if busy_checkpoint:
        from ouroboros import maintenance, observability, plan_collection_job
        from ouroboros.evidence_packs import EvidenceUnavailable
        from ouroboros.review_session_custody import full_session_answer
        from tests.test_late_review_marks import _end, _plan_marks

        # Plan does not write a session-answer checkpoint. Attach-only collection still probes
        # that address: a retained-source lookup can be busy before it establishes absence.
        checkpoint = f"{seat['operation_id']}_review_session_answer"
        response = f"{seat['operation_id']}_response"
        for call_id in (checkpoint, response):
            with pytest.raises(FileNotFoundError):
                observability.read_call_payload(h.drive, task_id="task-1", call_id=call_id)
        read_call = observability.read_call_payload
        probes, collected = [], []

        def read_with_contention(root, *, task_id, call_id):
            if call_id == checkpoint:
                assert task_id == "task-1"
                probes.append(call_id)
                if len(probes) == 1:
                    raise EvidenceUnavailable("checkpoint lookup temporarily busy", reason="busy")
            return read_call(root, task_id=task_id, call_id=call_id)

        def read_engine_answer(gateway, run_id, detail, **kwargs):
            collected.append(run_id)
            return full_session_answer(gateway, run_id, detail, **kwargs)

        job = plan_collection_job.JOB
        _end(h)
        monkeypatch.setattr(observability, "read_call_payload", read_with_contention)
        monkeypatch.setattr("ouroboros.review_session_custody.full_session_answer", read_engine_answer)
        assert maintenance.run_job(h.drive, job) == {"state": "pending", "items": 0}
        assert probes == [checkpoint] and collected == [] and _participant(h)[1] == seat and _plan_marks(h.drive) == []
        assert reads == pending_pass
        assert job in maintenance.due(h.drive, lane="ordinary")  # no task write or new producer woke it
        assert maintenance.run_job(h.drive, job) == {"state": "done", "items": 1}
        assert probes == [checkpoint, checkpoint] and collected == ["run-1"]
        _, answered = _participant(h)
        assert (answered["status"], answered["operation_id"], answered["reply"]["prose"]) == (
            "answered", seat["operation_id"], json.loads(CLEAN)["prose"])
        assert_retained_thread(answered)
        manifest, payload, _ = read_call(h.drive, task_id="task-1", call_id=response)
        assert manifest["producer_complete"] and payload["message"]["content"] == CLEAN
        assert [m["review"]["subject"]["seat_id"] for m in _plan_marks(h.drive)] == ["s2"]
        assert len(h.engine.turns) == 1 and reads == pending_pass + settled_pass
        return
    with store.open_store(h.drive, write=True) as txn:
        txn.set_meta(delegate_invocation.COMPLETE, False)
    assert delegate_invocation.operation_record(h.drive, seat["operation_id"], "s2")["state"] == "legacy_gap"
    with pytest.raises(plan_record.PlanRecordInvalid, match="invocation conflicts"):
        checkpoint_participant(h.drive, "task-1", ask["ask_id"], "s2", "different-operation", "not-this-token")
    plan_record.update_participant(h.drive, "task-1", ask_id=ask["ask_id"], seat_id="s2",
                                   facts={"status": "pending", "operation_id": "", "pending_invocation_id": ""})
    assert (_participant(h)[1]["operation_id"], _participant(h)[1]["pending_invocation_id"]) == (seat["operation_id"], token)

    # Simulate two old writers: s2 kept the token but not the pre-POST layout correction; s3 never bound a token.
    def legacy_neighbor(row):
        record = json.loads(json.dumps(row["plan_record"]))
        saved_ask = next(a for a in record["asks"] if a["ask_id"] == ask["ask_id"])
        first = saved_ask["participants"][0]
        first.pop("prompt_paged")
        first["room_delivery"]["conversation_inline_rows"] = first["room_delivery"].pop("prepared_inline_rows")
        first.update(http_status=413, transport_status="http_error", settlement_deferred=True)
        legacy = next(p for p in saved_ask["participants"] if p["seat_id"] == "s3")
        legacy.pop("checkpoint_required")
        legacy["operation_id"] = "unbound-old-operation"
        return {**row, "plan_record": record}

    task_store.patch_document(h.drive, "task-1", legacy_neighbor)
    from ouroboros import review_operation

    with monkeypatch.context() as patch:
        patch.setattr(review_operation, "controller_state", lambda _identity: "dead")
        pending_reads = _observe(patch, {"runId": "run-1", "summary": {"state": "running"}})
        text, result = _call(h.make_ctx())
    _, pending = _participant(h)
    assert result.status == "ok" and "0 of 1 conversation rows inline" in text
    assert pending["status"] == "pending" and pending["settlement_deferred"] is True
    assert pending["room_delivery"]["prepared_inline_rows"] == 1
    assert (pending["http_status"], pending["transport_status"]) == (413, "http_error")
    assert pending_reads == pending_pass
    text, result = _call(h.make_ctx())
    assert result.status == "ok", text
    final, answered = _participant(h)
    assert final["ask_id"] == ask["ask_id"] and final["record_id"] == ask["record_id"]
    assert len(plan_record.load_plan_record(h.drive, "task-1")["asks"]) == 1
    assert answered["status"] == "answered", (answered.get("failure_code"), answered.get("error"), reads)
    assert answered["reply"]["prose"] == json.loads(CLEAN)["prose"]
    assert_retained_thread(answered)
    legacy = final["participants"][1]
    assert legacy["status"] == "pending" and legacy["failure_code"] == "review_custody_legacy_gap"
    assert legacy["operation_id"] == "unbound-old-operation" and legacy["unresolved"] is True
    assert not legacy.get("pending_invocation_id")
    assert reads == settled_pass
    assert len(h.engine.turns) == 1


@pytest.mark.parametrize("door", ["read", "repeat"])
def test_an_explicit_continuations_kept_final_reaches_the_plan_after_loss_before_the_barrier(
        plan_session, monkeypatch, door):
    """The sender kept its run's whole final and died before the Plan row learned of that run; the engine is silent. The
    resumed author collects it under that sender's name, whether it reads or repeats the very choice: a repeat putting
    its own name on the row first would hide the final for as long as its process lives."""
    from ouroboros import claudexor_daemon, delegate_custody_current, review_custody, review_execution, review_operation
    from ouroboros.delegate_collection import observe_run
    from tests._kept_session_final import STORE, _engine

    h, ctx = plan_session, plan_session.make_ctx()
    start = FakeGateway.start_thread_turn
    monkeypatch.setattr(FakeGateway, "store_identity", STORE, raising=False)
    monkeypatch.setattr(FakeGateway, "start_thread_turn", lambda self, thread, request, *, idempotency_key: {
        **start(self, thread, request, idempotency_key=idempotency_key), "storeId": STORE})
    _write(ctx, ask=["s2"])
    stopped, _ = _offered(h, ctx)
    _eventually(_live_operations, lambda ops: not ops, "the stopped worker to return")

    class WorkerLost(BaseException):
        pass

    def lose_after_observation(_gateway, _custody, root, entry, run_id, _window):
        assert run_id == "run-2"
        detail = _terminal_detail(CLEAN, reported_bytes=len(CLEAN.encode()))
        detail["summary"].update(runId=run_id, effectiveAccess="readonly")
        assert observe_run(root, entry, detail)
        raise WorkerLost

    def stop_at_barrier(*, request, slots, run_slot, usage_ctx, **_kw):
        [slot] = slots
        # Let the real sender use the exact successor invocation the plan already armed.
        attempt = dict(usage_ctx._review_pending_invocations[review_custody._attempt_key(request, slot)])
        run_slot(slot, attempt["operation_id"], attempt, None, None)
        pytest.fail("the continued worker did not stop")

    given = {"continue_seats": [{"seat_id": "s2", "operation_id": stopped["operation_id"]}]}
    with monkeypatch.context() as crash:
        crash.setattr(review_custody, "run_custodied_review_slots", stop_at_barrier)
        crash.setattr(review_execution, "_poll_session_terminal", lose_after_observation)
        with pytest.raises(WorkerLost):
            _call(ctx, **given)

    ask, pending = _participant(h)
    run = delegate_custody_current.run(h.drive, "run-2")
    assert run.terminal_source and (run.invocation_id, run.daemon_store_id) == (h.engine.turns[-1][-1], STORE)
    assert (pending["status"], pending["pending_invocation_id"]) == ("pending", run.invocation_id)
    assert pending["operation_id"] != stopped["operation_id"] and len(h.engine.turns) == 2
    _engine(monkeypatch)  # even opening the original engine now fails
    cold = h.make_ctx()
    cold.task_attempt = 2
    sender = review_operation.controller_identity()

    def state(identity, **_kw):
        if identity and (identity.get("pid"), identity.get("session")) == (sender["pid"], sender["session"]):
            return sender_state
        return "unknown"

    with monkeypatch.context() as restarted:
        restarted.setattr(review_operation, "controller_state", state)
        # A read under an unknown sender already links the run, so the repeat starts without one.
        for sender_state in ("alive", "unknown") if door == "read" else ():
            text, result = _call(cold)
            assert result.status == "ok" and json.loads(CLEAN)["prose"] not in text, text
            assert _participant(h)[1]["status"] == "pending" and len(h.engine.turns) == 2
        sender_state = "dead"
        if door == "repeat":  # another author, whose own worker would meet the same silence
            restarted.setattr(claudexor_daemon, "ensure_owned_gateway", claudexor_daemon.read_owned_gateway)
            restarted.setattr(review_operation, "controller_identity", lambda: {**sender, "session": "resumed-author"})
            assert not pending.get("delegated_run_id") and pending["review_controller"] == sender
        text, result = _call(cold, **(given if door == "repeat" else {}))
    assert result.status == "ok" and json.loads(CLEAN)["prose"] in text, text
    original, answered = _participant(h)
    assert (original["ask_id"], original["record_id"]) == (ask["ask_id"], ask["record_id"])
    assert (answered["status"], answered["operation_id"], answered["delegated_run_id"]) == (
        "answered", pending["operation_id"], "run-2")
    assert load_record(h.drive, ask["record_id"])["rows"][0]["operation_id"] == answered["operation_id"]
    assert answered["review_controller"] == sender and len(h.engine.turns) == 2


@pytest.mark.parametrize(("path", "case"), [
    ("read", "dead"), ("maintenance", "dead"), ("read", "alive"), ("read", "unknown"),
    ("read", "legacy"), ("read", "checkpoint_during_probe"),
    ("read", "checkpoint_during_probe_unread"), ("read", "reserved_checkpoint_during_probe_unread"),
    ("read", "reserved_dead"), ("maintenance", "reserved_dead"), ("read", "reserved_alive"),
    ("read", "reserved_unknown"), ("read", "reserved_legacy"), ("read", "reserved_checkpoint_during_probe"),
])
def test_collect_plan_session_seat_after_dispatcher_loss(plan_session, monkeypatch, path, case):
    from dataclasses import asdict

    from ouroboros import late_review_marks, review_operation, task_store
    from ouroboros.review_seat_outcome import UNREAD_OUTCOME, unread_outcome_actor
    from ouroboros.task_results import write_task_result
    from ouroboros.tools import plan_ask
    from ouroboros.tools.plan_review_runtime import checkpoint_participant

    class DispatcherLost(BaseException):
        pass

    h, task_id = plan_session, "task-1"
    ctx = h.make_ctx()
    _write(ctx)
    h.state["slots"].append(replace(h.state["slots"][0], slot_id="s3", subagent_id="s3"))
    controller = {"pid": 123, "kernel_birth": "fixture", "birth": "fixture", "session": "test-dispatch"}
    dispatches, collected, probed, barrier_rows = [], [], [], []
    reserved = "reserved-operation" if case.startswith("reserved_") else ""
    case = case.removeprefix("reserved_")
    requested = h.state["slots"][0].model

    async def dispatch(_ctx, slots, *, bind_pending_invocation, **_kw):
        from ouroboros.review_records import ReviewRequest
        from ouroboros.review_substrate import ReviewCoordinator

        dispatches.append([slot.slot_id for slot in slots])
        bind_pending_invocation("s2", "bound-operation", "invocation-token")
        if reserved:
            # The released-barrier row as the producer writes it: a synthetic error
            # response_ref and recovery_binding exist before any invocation checkpoint.
            barrier_request = ReviewRequest(surface="plan_review", task_id=task_id, call_type="plan_review",
                                            goal="Weigh the plan.")
            barrier_slot = next(slot for slot in slots if slot.slot_id == "s3")
            actor = ReviewCoordinator(llm=object(), drive_root=h.drive)._error_actor(
                barrier_request, barrier_slot, "Pending dispatch; the physical review operation is in flight",
                operation_id=reserved, operation_state="pending_dispatch")
            actor.late_result_pending = True
            barrier_rows.append(asdict(actor))
            return barrier_rows
        raise DispatcherLost  # process stopped before the second seat's checkpoint or the barrier

    monkeypatch.setattr(review_operation, "controller_identity", lambda: dict(controller))
    monkeypatch.setattr(plan_ask, "run_plan_review_slots", dispatch)
    if reserved:
        text, result = _call(ctx, ask=["s2", "s3"])
        assert result.status == "ok", text
    else:
        with pytest.raises(DispatcherLost):
            _call(ctx, ask=["s2", "s3"])
    ask, first = _participant(h)
    assert ask["dispatch_controller"] == controller
    assert first["operation_id"] == "bound-operation"
    [second] = [p for p in ask["participants"] if p["seat_id"] == "s3"]
    assert second["checkpoint_required"] is True and str(second.get("operation_id") or "") == reserved
    assert not second.get("pending_invocation_id")
    if reserved:
        # This is the barrier's real shape, not a simplified row: the synthetic error
        # receipt and operation binding exist without an invocation token.
        assert second["response_ref"] and second["recovery_binding"]
        assert not second["recovery_binding"].get("pending_invocation_id")

    if case == "legacy":
        def without_dispatch_facts(row):
            prior = json.loads(json.dumps(row["plan_record"]))
            prior["asks"][-1].pop("dispatch_controller")
            for seat in prior["asks"][-1]["participants"]:
                seat.pop("checkpoint_required")
            return {**row, "plan_record": prior}

        task_store.patch_document(h.drive, task_id, without_dispatch_facts)

    unread = case == "checkpoint_during_probe_unread"
    last_operation = reserved or "last-operation"
    gaps = []

    def observe_controller(identity):
        assert identity == controller
        probed.append(identity)
        if (case == "checkpoint_during_probe" or unread) and len(probed) == 1:
            checkpoint_participant(h.drive, task_id, ask["ask_id"], "s3", last_operation, "last-token")
            if unread:
                plan_record.update_participant(
                    h.drive, task_id, ask_id=ask["ask_id"], seat_id="s3", retry_key=ask["retry_key"],
                    facts={"status": "pending", "operation_id": last_operation, "operation_state": "in_flight",
                           "delegated_run_id": "last-run", "late_result_pending": True, "unresolved": False})
        return case if case in {"alive", "unknown"} else "dead"

    def collect(_root, *, row, **_kw):
        collected.append(row["operation_id"])
        if unread and row["slot_id"] == "s3":
            assert row["operation_id"] == last_operation
            assert row["usage"] == {"review_controller": controller, "pending_invocation_id": "last-token",
                                    "delegated_run_id": "last-run"}
            if not gaps:
                gaps.append(last_operation)
                return asdict(unread_outcome_actor(
                    h.state["slots"][1], last_operation, row, OSError(errno.EIO, "the saved response cannot be read yet")))
        if row["operation_id"] == reserved and case == "legacy":
            return {"slot_id": row["slot_id"], "operation_id": reserved, "operation_state": "custody_lost",
                    "failure_code": "review_custody_legacy_gap", "error": "no invocation evidence"}
        return {"slot_id": row["slot_id"], "operation_id": row["operation_id"],
                "status": "ok", "operation_state": "settled", "raw_text": CLEAN,
                **({"usage": row["usage"]} if unread and row["slot_id"] == "s3" else {})}

    monkeypatch.setattr(review_operation, "controller_state", observe_controller)
    monkeypatch.setattr(review_operation, "collect_recorded_review_actor", collect)
    if unread:
        text, result = _call(h.make_ctx())
        assert result.status == "ok", text
        assert "the saved response cannot be read yet" in text and "may pay twice" in text, text
        final, first = _participant(h)
        [second] = [p for p in final["participants"] if p["seat_id"] == "s3"]
        assert first["status"] == "answered" and second["status"] == "pending"
        assert (second["failure_code"], second["unresolved"]) == (UNREAD_OUTCOME, True)
        assert (second["operation_id"], second["pending_invocation_id"], second["delegated_run_id"]) == (
            last_operation, "last-token", "last-run")
        assert not (second.get("reply") or second.get("reply_ref"))

        text, result = _call(h.make_ctx())
        assert result.status == "ok", text
        final, _ = _participant(h)
        [second] = [p for p in final["participants"] if p["seat_id"] == "s3"]
        assert (final["ask_id"], final["record_id"]) == (ask["ask_id"], ask["record_id"])
        assert second["status"] == "answered" and second["reply"]["prose"] == json.loads(CLEAN)["prose"]
        assert (second["operation_id"], second["pending_invocation_id"], second["delegated_run_id"]) == (
            last_operation, "last-token", "last-run")
        assert gaps == [last_operation] and probed == [controller, controller]
        assert collected == ["bound-operation", last_operation, last_operation]
        assert dispatches == [["s2", "s3"]] and not h.engine.turns
        return
    if path == "maintenance":
        write_task_result(h.drive, task_id, "completed", chat_id=1, result="Author ended.")
        assert late_review_marks._collect_ended_plan_asks(h.drive, None, candidates=[task_id]) == 2
        assert late_review_marks._collect_ended_plan_asks(h.drive, None, candidates=[task_id]) == 0
    else:
        text, result = _call(h.make_ctx())
        assert result.status == "ok", text

    final, first = _participant(h)
    assert first["status"] == "answered" and first["operation_id"] == "bound-operation"
    [second] = [p for p in final["participants"] if p["seat_id"] == "s3"]
    expected = "not_dispatched" if case == "dead" else "answered" if case == "checkpoint_during_probe" else "pending"
    ledger_seats = {p["seat_id"]: p for p in load_record(h.drive, ask["record_id"])["rows"]}
    assert second["status"] == expected
    assert ledger_seats["s3"]["status"] == ("responded" if expected == "answered" else expected)
    assert len(probed) == (0 if case == "legacy" else 1)
    if case == "dead":
        assert second["operation_state"] == "not_dispatched" and second["dispatched"] is False
        assert second["cost"] == ledger_seats["s3"]["usd"] == 0.0
        assert str(second.get("operation_id") or "") == reserved
        assert second["model"] == requested and not second.get("resolved_model")
        assert second["failure_code"] == "plan_dispatch_controller_lost_before_checkpoint"
        if reserved:
            # Barrier receipts stay evidence, but they must not be mistaken for a start.
            assert second["response_ref"] == barrier_rows[0]["response_ref"]
            assert second["recovery_binding"] == barrier_rows[0]["recovery_binding"]
    expected_ops = ["bound-operation"]
    if case == "checkpoint_during_probe" or (case == "legacy" and reserved):
        expected_ops.append(reserved or "last-operation")
    assert collected == expected_ops
    assert dispatches == [["s2", "s3"]] and not h.engine.turns


def test_collect_plan_participant_names_the_assignment_apart_from_its_label_and_billing(tmp_path, monkeypatch):
    from ouroboros import review_operation
    from ouroboros.tools.plan_review_runtime import collect_plan_participant

    participant = {"seat_id": "s2", "route": "api_chat", "status": "pending", "operation_id": "op-1",
                   "request_model": "requested-opus", "model": "old-label", "slot": {"model": "slot-model"}}
    actor = {"slot_id": "s2", "operation_id": "op-1", "status": "ok", "operation_state": "settled", "raw_text": CLEAN,
             "usage": {"resolved_model": "billing-target", "reported_model": "reply-opus"}}
    monkeypatch.setattr(review_operation, "collect_recorded_review_actor", lambda *_a, **_kw: dict(actor))
    row, _ = collect_plan_participant(tmp_path, "task-1", {"ask_id": "a1"}, participant, usage_ctx=None)
    assert row["request_model"] == "requested-opus"
    assert (row["resolved_model"], row["reported_model"]) == ("billing-target", "reply-opus")
    assert "old-label" not in {row["request_model"], row["model"], row["resolved_model"], row["reported_model"]}


@pytest.mark.parametrize(("control", "accepted", "read_fault"), [
    pytest.param("open", False, "", id="open"),
    pytest.param("pause", False, "", id="pause"),
    pytest.param("stop", False, "", id="stop"),
    pytest.param("open", True, "", id="open-accepted"),
    pytest.param("open", True, "credit-withdrawn", id="open-accepted-credit-withdrawn"),
    pytest.param("open", True, "claim-read-busy", id="ended-accepted-claim-read-busy"),
    pytest.param("open", True, "request-busy", id="ended-accepted-request-busy"),
    pytest.param("open", True, "request-damaged", id="ended-accepted-request-damaged"),
    pytest.param("open", True, "decision-lock-busy", id="ended-accepted-decision-lock-busy"),
    pytest.param("open", True, "binding-read-busy", id="ended-accepted-binding-read-busy"),
    pytest.param("open", True, "started-write-busy", id="ended-accepted-started-write-busy"),
    pytest.param("open", True, "checkpoint-busy", id="open-accepted-checkpoint-busy"),
    pytest.param("open", True, "another-store", id="open-accepted-another-store"),
])
def test_an_addressed_plan_read_can_resolve_its_returned_original_start(
        plan_session, monkeypatch, control, accepted, read_fault):
    from dataclasses import asdict

    from ouroboros import cancel_intents, claudexor_daemon, delegate_custody as custody, delegate_engine_claims as claims
    from ouroboros import owner_pause, review_operation, review_substrate, usage_store
    from ouroboros.delegate_custody_usage import session_attempt_id
    from ouroboros.delegate_invocation import CLAIM_FAILURE, CLAIM_RETURNED, INVOCATIONS
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.observability import persist_call, read_call_payload
    from ouroboros.review_dispatch import review_operation_binding, review_reconciliation_identity
    from ouroboros.task_results import write_task_result
    from ouroboros.tools import plan_ask
    from tests.test_credit_session_flow import CreditClaimEngine

    h = plan_session
    task_id, operation, token = "task-1", "first-plan-op", "first-plan-request"
    sender, collector = {"pid": 10101, "session": "sender"}, {"pid": 10102, "session": "collector"}
    who = sender
    monkeypatch.setattr(review_operation, "controller_identity", lambda: who)
    monkeypatch.setattr(review_operation, "controller_state", lambda _identity: "alive")
    credit_withdrawn = read_fault == "credit-withdrawn"
    engine = CreditClaimEngine(h.drive) if credit_withdrawn else ClaimEngine(h.drive)
    engine.create_result, engine.settle_result = ("lost" if accepted else "not_received"), (503, {})
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_kw: engine.gateway())
    write_task_result(h.drive, task_id, "running", root_task_id=task_id, task_attempt=1)
    dispatches = []

    def lose_two_replies(request, *, slots, drive_root, llm, usage_ctx, bind_pending_invocation, reserved_operations):
        [slot] = slots
        # Only API seats reserve their id at ask admission. A session gets it at the invocation checkpoint.
        assert reserved_operations == {}
        dispatches.append(slot.slot_id)
        request.reconciliation_identity = review_reconciliation_identity(request, slots, root_task_id=task_id)
        binding = {**review_operation_binding(request, slot, operation), "pending_invocation_id": token}
        bind_pending_invocation(slot.slot_id, operation, token)
        persist_call(h.drive, task_id=task_id, call_id=f"{operation}_prompt", call_type="plan_review_prompt",
                     payload={"request": asdict(request), "slot": asdict(slot)}, manifest={"review_operation_binding": binding})
        body = {"prompt": "Weigh the original plan.", "access": "readonly", "mode": "ask", "primaryHarness": "some-route"}
        if credit_withdrawn:
            body.update(primaryHarness="codex", harnesses=["codex"], authPreference="subscription",
                        creditApproval={"client": "ouroboros-" + "a" * 32, "revisions": [engine.accounts[0]["revision"]]})
        with engine.gateway() as gateway:
            assert custody.record_start_requested(h.drive, task_id=task_id, root_task_id=task_id, invocation_id=token,
                idempotency_key=token, operation_id=operation, slot_id=slot.slot_id, surface=request.surface,
                request={**body, "_thread_id": "thread-1"}, route=body["primaryHarness"], handshake_store_id=engine.store,
                source=f"review_substrate:{request.surface}", review_slot_id=slot.slot_id,
                review_wave_id=operation, **claims.opt_in(gateway))
            send = claims.armed(h.drive, token, task_id,
                lambda: gateway.start_thread_turn("thread-1", body, idempotency_key=token), first=True, required=True)
            with pytest.raises(ClaudexorUnavailable) as lost:
                owner_pause.run_operation(usage_ctx, send)
            assert lost.value.code == "engine_claim_unsettled"
        return SimpleNamespace(actors=[])

    monkeypatch.setattr(review_substrate, "run_review_request", lose_two_replies)
    text, result = _call(h.make_ctx(), ask=["s2"])
    assert result.status == "ok", text
    ask, seat = _participant(h)
    saved = custody.invocation_record(h.drive, token)
    prompt = read_call_payload(h.drive, task_id=task_id, call_id=f"{operation}_prompt")
    assert saved["state"] == "pending" and saved[CLAIM_RETURNED] is True
    assert seat["status"] == "pending" and seat["operation_id"] == operation
    [(sent_token, sent_store, sent_body)] = engine.creates
    assert (sent_token, sent_store) == (token, engine.store)
    assert saved["request"] == {**sent_body, "_thread_id": "thread-1"}
    first_settle = [(token, None)]  # the original sender looked for its lost create reply and got 503
    assert engine.settle_requests == first_settle
    who, engine.settle_result = collector, None  # the sender returned but its process still lives
    if accepted:
        [job] = engine.commands.values()
        job.update(text=CLEAN)
    if credit_withdrawn:
        admission = {key: engine.accounts[0][key] for key in ("harnessId", "profileId", "payerId")}
        admission["client"] = sent_body["creditApproval"]["client"]
        paid_attempts = [{"attemptId": "a01", "creditAdmissions": [admission],
                          "usageCost": {"cashKnowledge": "exact", "cashUsd": 0.25}}]
        describe = engine._detail

        def paid_detail(job):
            detail = describe(job)
            return {**detail, "summary": {**detail["summary"], "spendUsd": 0.0}, "attemptExecution": paid_attempts}

        monkeypatch.setattr(engine, "_detail", paid_detail)
        engine.accounts.clear()
    record = plan_record.load_plan_record(h.drive, task_id)
    for reader, wants_decision, unattended in [(None, False, False), (h.make_ctx(task_id="another-task"), True, False),
                                             (h.make_ctx(), True, True)]:
        plan_ask.collect_pending(reader, record, state_root=h.drive, task_id=task_id,
                                 decide_claim=wants_decision, unattended=unattended)
        # Even an attempted foreign decision defers to the live recorded controller, before reaching the engine.
        assert engine.settle_requests == first_settle and not engine.pending[token]["sealed"]
        assert custody.invocation_record(h.drive, token) == saved and _participant(h)[1] == seat
    if control == "pause":
        owner_pause.install_fence(h.drive, task_id, request_id="pause-plan")
    elif control == "stop":
        cancel_intents.request_cancel(h.drive, task_id, reason="test Stop")

    before_usage = usage_store.read_usage_records(h.drive)
    after_end = read_fault in {"claim-read-busy", "request-busy", "request-damaged", "decision-lock-busy",
                               "binding-read-busy", "started-write-busy"}
    background_reads = [(token, True)]
    if after_end:
        from ouroboros import delegate_custody_current, maintenance, observability, plan_collection_job, store
        from ouroboros.evidence_packs import EvidenceUnavailable
        from tests.test_late_review_marks import _end, _plan_marks

        _end(h)
        monkeypatch.setattr(review_operation, "controller_state", lambda _identity: "dead")

        def wake():
            with store.open_store(h.drive, write=False) as txn:
                return txn.get_row(plan_collection_job.CHANGED, task_id)

        def busy(root, key, *, positive_only=False):
            assert (root, key, positive_only) == (h.drive, token, False)
            raise store.StoreBusy("saved claim temporarily busy", reason="contention")

        queued = wake()
        assert queued is not None
        previous_memo = custody._CUSTODY.get(job["run"])
        read_blob, read_start = observability.read_blob_ref, custody.invocation_record
        lock, reduce_event = custody.actor_decision_lock, delegate_custody_current._reduce
        with store.open_store(h.drive, write=False) as txn:
            request_sha = txn.get_row(INVOCATIONS, token)["request"]["request_ref"]["sha256"]
        failures = []

        def own_request(root, ref, **kwargs):
            if ref.get("sha256") == request_sha and engine.settle_requests != first_settle:
                failures.append(read_fault)
                raise EvidenceUnavailable("original request is unreadable", reason=read_fault.removeprefix("request-"))
            return read_blob(root, ref, **kwargs)

        def actor_lock(root, actor, **kwargs):
            if actor == task_id and engine.settle_requests != first_settle:
                failures.append(read_fault)
                raise custody.ActorDecisionLockUnavailable({"reason": "contention"}, 20.0)
            return lock(root, actor, **kwargs)

        def read_binding(root, invocation, **kwargs):
            if invocation == token and engine.settle_requests != first_settle:
                failures.append(read_fault)
                raise store.StoreBusy("binding read is busy", reason="contention")
            return read_start(root, invocation, **kwargs)

        def write_started(txn, event, *args, **kwargs):
            result = reduce_event(txn, event, *args, **kwargs)
            if event["type"] == custody.STARTED and event.get("invocation_id") == token:
                assert engine.settle_requests != first_settle
                failures.append(read_fault)
                raise store.StoreBusy("STARTED transaction rolls back", reason="contention")
            return result

        with monkeypatch.context() as fault:
            target, method, substitute = {
                "claim-read-busy": (claims, "_read", busy),
                "request-busy": (observability, "read_blob_ref", own_request),
                "request-damaged": (observability, "read_blob_ref", own_request),
                "decision-lock-busy": (custody, "actor_decision_lock", actor_lock),
                "binding-read-busy": (custody, "invocation_record", read_binding),
                "started-write-busy": (delegate_custody_current, "_reduce", write_started),
            }[read_fault]
            fault.setattr(target, method, substitute)
            assert maintenance.run_job(h.drive, plan_collection_job.JOB) == {
                "state": "done" if read_fault == "request-damaged" else "pending", "items": 0}
        if read_fault != "claim-read-busy":
            assert failures == [read_fault]
            assert engine.settle_requests == first_settle + background_reads
        else:
            assert engine.settle_requests == first_settle
        assert _participant(h)[1] == seat and not _plan_marks(h.drive)
        assert custody.invocation_record(h.drive, token) == saved
        assert delegate_custody_current.run(h.drive, job["run"]) is None
        assert custody._CUSTODY.get(job["run"]) is previous_memo
        if read_fault == "request-damaged":
            assert wake() is None and maintenance.run_job(h.drive, plan_collection_job.JOB) is None
            assert usage_store.read_usage_records(h.drive) == before_usage
            assert len(engine.creates) == 1 and not engine.pending[token]["sealed"]
            return
        # No author call, new input or republished wake: retry still finds the original response.
        assert wake() == queued
        assert maintenance.run_job(h.drive, plan_collection_job.JOB) == {"state": "done", "items": 1}
        assert wake() is None and len(_plan_marks(h.drive)) == 1
        if read_fault != "claim-read-busy":
            background_reads.append((token, True))
    elif read_fault == "checkpoint-busy":
        from ouroboros import observability, store
        from ouroboros.evidence_packs import EvidenceUnavailable

        def busy(root, *, task_id, call_id):
            if call_id == f"{operation}_review_session_answer":
                raise EvidenceUnavailable("checkpoint lookup temporarily busy", reason="busy")
            return read_call_payload(root, task_id=task_id, call_id=call_id)

        unavailable = []
        with monkeypatch.context() as fault:
            fault.setattr(observability, "read_call_payload", busy)
            plan_ask.collect_pending(h.make_ctx(), record, state_root=h.drive, task_id=task_id,
                                     decide_claim=True, on_unavailable=unavailable.append)
        assert len(unavailable) == 1 and isinstance(unavailable[0], store.StoreBusy)
        assert unavailable[0].reason == "contention" and _participant(h)[1] == seat
        assert custody.invocation_record(h.drive, token)["run_id"] == job["run"]
    elif read_fault == "another-store":
        from ouroboros.delegate_custody_current import run as current_run

        other_home = h.drive / "other-store"
        other_home.mkdir()
        other = ClaimEngine(other_home, store="store-b")
        foreign = other.commands[other.accept("unrelated", {}, state="succeeded", spend=9.0)]
        foreign["text"] = json.dumps({**json.loads(CLEAN), "prose": "A different plan in another store."})
        assert foreign["run"] == job["run"]
        foreign_clients = []

        def reconnect(**_kw):
            # A answers the settlement; all attachments until recovery discover B instead.
            if engine.settle_requests == first_settle:
                return engine.gateway()
            client = other.gateway()
            foreign_clients.append(client)
            return client

        with monkeypatch.context() as moved:
            moved.setattr(claudexor_daemon, "read_owned_gateway", reconnect)
            for _ in range(2):  # both the just-bound and the already-bound entry points
                opened = len(foreign_clients)
                text, pending = _call(h.make_ctx())
                assert pending.status == "ok", text
                row = _participant(h)[1]
                assert (row["operation_id"], row["status"]) == (operation, "pending")
                assert current_run(h.drive, job["run"]).daemon_store_id == engine.store
                assert len(foreign_clients) > opened
        assert other.paths == [("POST", "/v2/handshake")] * len(foreign_clients)
        assert all(client._client.is_closed for client in foreign_clients)
        assert not other.claim_requests and not other.creates
        assert usage_store.read_usage_records(h.drive) == before_usage
    if not after_end:
        text, result = _call(h.make_ctx())
        assert result.status == "ok", text
    final_ask, final = _participant(h)
    assert (final_ask["ask_id"], final_ask["record_id"], final["seat_id"], final["operation_id"]) == (
        ask["ask_id"], ask["record_id"], seat["seat_id"], operation)
    assert len(plan_record.load_plan_record(h.drive, task_id)["asks"]) == 1 and dispatches == ["s2"]
    assert len(engine.creates) == 1 and not engine.cancels and not engine.lookups
    final_reads = background_reads if after_end else [(token, None if control == "open" else True)]
    assert engine.settle_requests == first_settle + final_reads
    assert read_call_payload(h.drive, task_id=task_id, call_id=f"{operation}_prompt") == prompt
    final_start = custody.invocation_record(h.drive, token)
    assert final_start["request"] == saved["request"]
    if accepted:
        assert (final_start["state"], final_start["run_id"], final["status"]) == ("started", job["run"], "answered")
        assert final["reply"]["prose"] == json.loads(CLEAN)["prose"]
        assert (final["cost"], final["cost_kind"]) == (0.25, "measured")
        ledger = load_record(h.drive, ask["record_id"])
        [ledger_seat] = ledger["rows"]
        assert (ledger_seat["status"], ledger_seat["operation_id"]) == ("responded", operation)
        assert final["prompt_ref"] == prompt[2]  # #5455: the collected reply carries the validated original prompt
        assert plan_record.read_reply_source(h.drive, task_id, ask["ask_id"], seat["seat_id"], role="response",
            part="", sha256=final["reply_ref"]["ref"]["sha256"]) == CLEAN.encode()
        # Book the original bill during the first attachment, before any second collection can repair it.
        first_usage = usage_store.read_usage_records(h.drive)
        [charge] = [item for item in first_usage if item.get("run_id") == job["run"]]
        assert (charge["attempt_id"], charge["cost_usd"], charge["cost_final"]) == (session_attempt_id(job["run"]), 0.25, True)
        assert (charge["task_id"], charge["root_task_id"]) == (task_id, task_id)
        assert (charge["review_wave_id"], charge["review_slot_id"]) == (operation, seat["seat_id"])
        assert [item for item in first_usage if item is not charge] == before_usage
        if credit_withdrawn:
            assert charge["attempt_execution"] == paid_attempts
        receipts = list(engine.settle_requests)
        if after_end:
            assert maintenance.run_job(h.drive, plan_collection_job.JOB) is None
        else:
            _, reread = _call(h.make_ctx())
            assert reread.status == "ok"
        assert _participant(h)[1] == final
        assert load_record(h.drive, ask["record_id"]) == ledger
        assert engine.settle_requests == receipts and len(engine.commands) == len(engine.creates) == 1
        assert usage_store.read_usage_records(h.drive) == first_usage
        if credit_withdrawn:
            assert not engine.credit_reads  # revocation only matters for a new purchase
    elif control == "open":
        assert final_start["state"] == "failed_definite"
        assert (final["status"], final["operation_state"], final["failure_code"]) == (
            "failed", "settled", (saved.get(CLAIM_FAILURE) or {}).get("code", "engine_claim_refused"))
        assert final["cost"] is None and final["failure_details"]["claim_resolution"]["status"] == "refused"
        assert engine.pending[token]["sealed"] and not engine.commands
    else:
        assert final_start == saved and final["status"] == "pending"
        assert not engine.pending[token]["sealed"] and not engine.commands
    if not accepted:
        assert usage_store.read_usage_records(h.drive) == before_usage


@pytest.mark.parametrize("state", ["dead", "alive", "unknown"])
def test_the_same_no_start_facts_stay_unknown_on_a_legacy_seat_and_settle_free_only_on_a_new_one(tmp_path, monkeypatch, state):
    from ouroboros import review_operation
    from ouroboros.tools.plan_ask import reply_facts_from_row
    from ouroboros.tools.plan_review_runtime import collect_plan_participant

    # A real legacy row's no-start facts: a reserved operation, its recovery binding, a synthetic
    # error receipt and a controller stamp, but neither invocation nor run nor checkpoint_required.
    controller = {"pid": 7, "kernel_birth": "fixture", "birth": "fixture", "session": "old-dispatch"}
    no_start = {"seat_id": "s3", "route": "agent_session", "status": "pending", "operation_id": "op-reserved",
                "request_model": "requested-opus", "model": "old-label",
                "recovery_binding": {"operation_id": "op-reserved", "slot_id": "s3"},
                "response_ref": {"kind": "review_dispatch_error", "sha256": "0" * 64},
                "review_controller": dict(controller)}
    legacy_ask = {"ask_id": "a1", "participants": [no_start]}
    new_seat = {**no_start, "checkpoint_required": True}
    new_ask = {"ask_id": "a2", "dispatch_controller": dict(controller), "participants": [new_seat]}
    probes, reloads, collected = [], [], []

    def collect(_root, *, row, **_kw):
        collected.append(row["operation_id"])
        return {"slot_id": row["slot_id"], "operation_id": row["operation_id"], "operation_state": "custody_lost",
                "failure_code": "review_custody_legacy_gap", "error": "no invocation evidence"}

    monkeypatch.setattr(review_operation, "controller_state", lambda identity: probes.append(identity) or state)
    monkeypatch.setattr(plan_record, "load_plan_record",
                        lambda *_a, **_kw: reloads.append(1) or {"asks": [legacy_ask, new_ask]})
    monkeypatch.setattr(review_operation, "collect_recorded_review_actor", collect)

    row, _ = collect_plan_participant(tmp_path, "task-1", legacy_ask, no_start, usage_ctx=None)
    legacy = reply_facts_from_row(row)
    assert (probes, reloads, collected) == ([], [], ["op-reserved"])  # never probed, never settled as unsent
    assert legacy["status"] == "pending" and legacy["unresolved"] is True and legacy.get("dispatched") is not False

    row, _ = collect_plan_participant(tmp_path, "task-1", new_ask, new_seat, usage_ctx=None)
    assert probes == [controller] and collected == ["op-reserved"]
    if state != "dead":
        assert row is None and reloads == []  # an alive or unknown dispatcher may still bind and send
        return
    assert reloads == [1]  # positive death is read again before the free settlement
    facts = reply_facts_from_row(row)
    assert facts["status"] == "not_dispatched" and facts["dispatched"] is False and facts["cost"] == 0.0
    assert facts["model"] == "requested-opus" and facts["failure_code"] == "plan_dispatch_controller_lost_before_checkpoint"
    assert facts["response_ref"] == no_start["response_ref"] and facts["recovery_binding"] == no_start["recovery_binding"]


@pytest.mark.parametrize("open_error", [8, 87], ids=["unreadable", "absent"])
def test_collect_plan_seat_requires_positive_windows_process_absence(tmp_path, monkeypatch, open_error):
    from ouroboros import platform_layer
    from ouroboros.tools.plan_ask import reply_facts_from_row
    from ouroboros.tools.plan_review_runtime import collect_plan_participant

    controller = {"pid": 2_000_000_001, "birth": "win-filetime:134058912345678901", "session": "test-dispatch"}
    seat = {"seat_id": "s3", "route": "agent_session", "status": "pending", "checkpoint_required": True,
            "operation_state": "pending_dispatch", "late_result_pending": True, "request_model": "requested-opus"}
    ask = {"ask_id": "a1", "dispatch_controller": controller, "participants": [seat]}
    reloads = []

    def load(root, task_id):
        reloads.append((root, task_id))
        return {"asks": [{**ask, "participants": [dict(seat)]}]}

    def query(pid, _read):
        assert pid == controller["pid"]
        return open_error, None

    # Exercise the real Win32 classifiers without changing the OS used for test store I/O.
    monkeypatch.setattr(plan_record, "load_plan_record", load)
    with monkeypatch.context() as win:
        win.setattr(platform_layer, "IS_WINDOWS", True)
        win.setattr(platform_layer, "_windows_query", query)
        row, _ = collect_plan_participant(tmp_path, "task-1", ask, seat, usage_ctx=None)

    if open_error == 8:
        assert row is None and reloads == []  # no settlement (including no cost) while the controller may exist
    else:
        assert reloads == [(tmp_path, "task-1")]
        facts = reply_facts_from_row(row)
        assert (facts["status"], facts["dispatched"], facts["cost"]) == ("not_dispatched", False, 0.0)


def test_next_council_ask_uses_its_own_row_on_the_existing_thread(plan_session, monkeypatch):
    from ouroboros.plan_intention_ledger import recorded_answer
    from ouroboros.reviewer_slot_config import review_pool_slots, reviewer_slot_last_executions
    from tests.review_pool_rosters import pool_roster, pool_seat

    h = plan_session
    monkeypatch.setattr("ouroboros.reviewer_slot_config._last_execution_path", lambda: h.drive / "last.json")
    ctx = h.make_ctx()
    h.engine.fates.clear()
    FakeGateway.catalog_entry["processingPreferences"] = ["standard", "economy"]
    for tier in ("standard", "economy", ""):
        row = pool_seat("s2", "fake-review=fake-small", kind="agent_session", effort="high", access="readonly",
                        **({"processing_preference": tier} if tier else {}))
        h.state["slots"] = review_pool_slots({"OUROBOROS_SUBAGENTS": pool_roster(row),
                                              "OUROBOROS_PROCESSING_PREFERENCE": "economy"})
        assert h.state["slots"][0].processing_preference == (tier or "economy")
        if tier == "standard":
            _write(ctx, ask=["s2"])
        else:
            _call(ctx, ask=["s2"], message="Check the revision.")
        _settled(h, "answered")
        ask, participant = _participant(h)
        [seat] = load_record(h.drive, ask["record_id"])["rows"]
        assert participant["slot"]["processing_preference"] == seat["requested"]["processing_preference"] == tier
        last = reviewer_slot_last_executions()["s2"]
        assert (last["review_record_id"], last["requested"]["processing_preference"]) == (ask["record_id"], tier)
        assert recorded_answer(h.drive, ctx.task_id, participant, seat)
        if not tier:
            other = {**participant, "slot": {**participant["slot"], "processing_preference": "economy"}}
            with pytest.raises(ValueError, match="different assignment"):
                recorded_answer(h.drive, ctx.task_id, other, seat)
            # The two old writers stored the same identity. Their matching pair remains readable.
            legacy = {**seat, "requested": {**seat["requested"], "processing_preference": "economy"}}
            assert recorded_answer(h.drive, ctx.task_id, other, legacy)
    assert len(h.engine.threads) == 1
    assert [(thread, body.get("processingPreference")) for thread, body, _ in h.engine.turns] == [
        ("thread-1", "standard"), ("thread-1", "economy"), ("thread-1", None)]


@pytest.mark.parametrize("supported_first", [False, True], ids=["newly-supported", "withdrawn"])
def test_plan_continuation_negotiates_the_same_choice_again_on_its_own_turn(plan_session, supported_first, monkeypatch):
    from ouroboros import delegate_custody
    from ouroboros.review_session_preparation import _post_body
    from ouroboros.reviewer_slot_config import reviewer_slot_last_executions

    h = plan_session
    monkeypatch.setattr("ouroboros.reviewer_slot_config._last_execution_path", lambda: h.drive / "last.json")
    ctx = h.make_ctx()
    original = replace(h.state["slots"][0], row_processing={"processing_preference": "standard"})
    h.state["slots"] = [original]
    FakeGateway.catalog_entry["processingPreferences"] = ["standard"] if supported_first else []
    _write(ctx, ask=["s2"])
    stopped, _ = _offered(h, ctx)
    h.state["slots"] = [replace(original, row_processing={"processing_preference": "economy"})]
    FakeGateway.catalog_entry["processingPreferences"] = ["economy"] if supported_first else ["standard", "economy"]
    selection = [{"seat_id": "s2", "operation_id": stopped["operation_id"]}]
    _call(ctx, continue_seats=selection)
    _settled(h, "answered")
    ask, participant = _participant(h)
    [seat] = load_record(h.drive, ask["record_id"])["rows"]
    assert participant["slot"]["processing_preference"] == seat["requested"]["processing_preference"] == "standard"
    assert reviewer_slot_last_executions()["s2"]["requested"]["processing_preference"] == "standard"
    assert len(h.engine.threads) == 1 and "processingPreference" not in h.engine.threads[0]
    assert len(h.engine.turns) == 2
    for (thread, body, token), supported in zip(h.engine.turns, (supported_first, not supported_first)):
        assert thread == "thread-1"
        assert body.get("processingPreference") == ("standard" if supported else None)
        invocation = delegate_custody.invocation_record(h.drive, token)
        assert invocation["row_processing"] == invocation["processing"]["requested"] == "standard"
        assert invocation["processing"]["reason"] == ("submitted" if supported else "processing_not_submitted")
        assert invocation["work_order_source_request"]["first_send_bytes"] == len(_post_body(body))
    _call(ctx, continue_seats=selection)
    assert len(h.engine.turns) == 2


@pytest.mark.usefixtures("sealed")
@pytest.mark.parametrize("tier", ["standard", ""], ids=["standard", "blank"])
def test_continue_retries_the_recorded_plan_choice_after_a_catalog_failure(plan_session, engine, monkeypatch, tier):
    from ouroboros import delegate_custody as custody, reviewer_slot_config as pool
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    h, ctx = plan_session, plan_session.make_ctx()
    monkeypatch.setattr(pool, "_last_execution_path", lambda: h.drive / "last.json")
    original = replace(h.state["slots"][0], row_processing={"processing_preference": tier})
    h.state["slots"] = [original]
    _write(ctx, ask=["s2"])
    stopped, _ = _offered(h, ctx)
    ask, _ = _participant(h)
    engine.catalog_reads.clear()  # Count only the continuation, independent of the first ask's preflight.
    selection = [{"seat_id": "s2", "operation_id": stopped["operation_id"]}]
    h.state["slots"] = [replace(original, row_processing={"processing_preference": "economy"})]
    [rule] = engine.catalog_entry["inputLimits"]
    failures = [ClaudexorUnavailable("daemon_unreachable", "catalog timed out"), {}, {"harnesses": []}]
    failures.extend({"harnesses": [{"id": "fake-review", "inputLimits": values}]} for values in (
        None, [None], [rule, {**rule, "limit": True}], [{**rule, "source": ""}],
        [{**rule, "verified_against": None}], [{**rule, "askPromptBudget": {}}],
        [{**rule, "askPromptBudget": {**rule["askPromptBudget"], "engineOverheadMax": -1}}],
    ))
    reads = []

    def unread():
        error = failures[len(reads)]
        reads.append(error)
        if isinstance(error, Exception):
            raise error
        return error

    keys = set()
    with monkeypatch.context() as bad:
        bad.setattr(engine, "agent_capabilities", unread)
        bad.setattr(custody, "record_start_requested", lambda *a, **kw: pytest.fail("unexpected START"))
        for index, failure in enumerate(failures):
            text, result = _call(ctx, continue_seats=selection)
            assert result.code == "TOOL_ERROR" and "PLAN_CONTINUATION_UNSENT" in text, text
            assert getattr(failure, "code", "review_capability_unread") in text
            [seat] = load_record(h.drive, ask["record_id"])["rows"]
            [decision] = seat["continuations"]
            keys.add(decision["invocation_id"])
            assert custody.invocation_record(h.drive, decision["invocation_id"]) is None
            assert len(reads) == index + 1 and len(h.engine.turns) == 1

    _call(ctx, continue_seats=selection)
    answered = _settled(h, "answered")
    assert answered["operation_id"] == decision["operation_id"]
    (_, _, first), (thread, turn, key) = h.engine.turns
    assert keys == {key} and first != key and thread == "thread-1"
    assert custody.invocation_record(h.drive, key)["row_processing"] == tier
    assert turn.get("processingPreference") == (tier or None)
    _call(ctx, continue_seats=selection)
    assert len(h.engine.turns) == 2 and engine.catalog_reads == [True]


@pytest.mark.usefixtures("sealed")
@pytest.mark.parametrize("tier", ["standard", "", None], ids=["standard", "blank", "legacy"])
def test_plan_successor_checks_the_new_ask_budget_before_start(plan_session, engine, monkeypatch, tier):
    from ouroboros import delegate_custody as custody, reviewer_slot_config as pool

    h, ctx = plan_session, plan_session.make_ctx()
    monkeypatch.setattr(pool, "_last_execution_path", lambda: h.drive / "last.json")
    h.state["slots"] = [replace(h.state["slots"][0], session_access="readonly",
                                row_processing={"processing_preference": tier} if tier is not None else None)]
    [rule] = engine.catalog_entry["inputLimits"]
    if tier is None:
        monkeypatch.delitem(engine.catalog_entry, "inputLimits")
    _write(ctx, ask=["s2"])
    stopped, _ = _offered(h, ctx)
    ask, _ = _participant(h)
    selection = [{"seat_id": "s2", "operation_id": stopped["operation_id"]}]
    [(thread, first, key)] = h.engine.turns
    before = custody.invocation_record(h.drive, key)["work_order_source_request"]
    prompt = "Continue 📌"
    monkeypatch.setattr("ouroboros.review_continuation.continuation_prompt", lambda *_: prompt)
    chars = len(prompt) + len(first["instructions"])
    if tier is None:
        assert "input_limit" not in before
        monkeypatch.setitem(engine.catalog_entry, "inputLimits", [rule])
    engine.catalog_reads.clear()
    monkeypatch.setitem(rule, "limit", chars + rule["askPromptBudget"]["engineOverheadMax"] - 1)
    with monkeypatch.context() as oversized:
        oversized.setattr(custody, "record_start_requested", lambda *a, **kw: pytest.fail("unexpected START"))
        text, result = _call(ctx, continue_seats=selection)
    assert result.code == "TOOL_ERROR" and "PLAN_CONTINUATION_UNSENT" in text and "input_too_large" in text, text
    [decision] = load_record(h.drive, ask["record_id"])["rows"][0]["continuations"]
    token = decision["invocation_id"]
    assert custody.invocation_record(h.drive, token) is None
    assert len(h.engine.turns) == 1 and engine.catalog_reads == [True]

    rule["limit"] += 1  # The same decision now fits exactly, including instructions.
    _call(ctx, continue_seats=selection)
    _settled(h, "answered")
    _, (continued, turn, sent) = h.engine.turns
    assert (continued, sent, turn["prompt"], turn["instructions"]) == (thread, token, prompt, first["instructions"])
    assert ("processingPreference" in turn) == bool(tier) and turn.get("processingPreference") == (tier or None)
    limit = custody.invocation_record(h.drive, token)["work_order_source_request"]["input_limit"]
    assert limit["prompt_budget"] == limit["prompt_chars"] == chars and limit["fits"]
    assert custody.invocation_record(h.drive, key)["work_order_source_request"] == before
    rule["limit"] = 1
    _call(ctx, continue_seats=selection)
    assert len(h.engine.turns) == 2 and engine.catalog_reads == [True, True]


def test_a_first_interrupted_ask_continues_as_a_new_turn_of_its_own_thread_in_the_same_ask(plan_session):
    h = plan_session
    ctx = h.make_ctx()
    h.engine.observed_models = {"run-1": "old-physical-model", "run-2": ""}
    _write(ctx, ask=["s2"])
    stopped, offers = _offered(h, ctx)
    ask, _ = _participant(h)
    assert len(h.engine.turns) == 1 and h.engine.turns[0][0] == "thread-1"
    assert stopped["failure_details"]["resumable"]["cause"] == "vendor_limit"
    assert stopped["resolved_model"] == "old-physical-model"
    assert stopped["executions"] == [
        {"kind": "harness", "harness_id": "fake-review", "model": "old-physical-model"},
    ]
    assert not stopped.get("review_thread_id")  # a first ask that stopped records no answered thread
    assert [(o["seat_id"], o["operation_id"], o["ask_id"]) for o in offers] == [("s2", stopped["operation_id"], ask["ask_id"])]
    stopped_sources = [ref for ref in load_record(h.drive, ask["record_id"])["rows"][0]["source_refs"] if ref["role"] != "prompt"]
    assert stopped_sources

    # The author has since used the same reviewer for a commit. Only the Plan notice crosses back.
    ctx._last_review_slot_executions = {"s2": {"surface": "commit"}}
    ctx._pending_review_context = {"commit": ""}
    text, result = _call(ctx, continue_seats=[{"seat_id": "s2", "operation_id": stopped["operation_id"]}])
    assert result.status == "ok", text
    answered = _settled(h, "answered")
    (thread0, first, _key0), (thread1, successor, key1) = h.engine.turns
    assert thread1 == thread0 == "thread-1" and "continueFrom" not in successor  # a new turn of that very thread
    changed = {name for name in set(first) | set(successor) if first.get(name) != successor.get(name)}
    assert changed <= {"prompt", "maxSeconds"}, changed
    assert "stopped before it finished" in successor["prompt"]
    record = plan_record.load_plan_record(h.drive, "task-1")
    assert len(record["asks"]) == 1 and record["asks"][0]["ask_id"] == ask["ask_id"]  # no new ask
    assert answered["operation_id"] != stopped["operation_id"] and answered["superseded_operation_ids"] == [stopped["operation_id"]]
    prior = answered["prior_operations"][0]
    assert prior["failure_code"] == "vendor_limit" and prior["resolved_model"] == "old-physical-model"
    assert prior["cost"] == stopped["cost"] and prior.get("response_ref") == stopped.get("response_ref")
    assert prior["cost_incomplete"] is stopped["cost_incomplete"]
    assert prior["executions"] == stopped["executions"]
    if reply_ref := prior.get("reply_ref"):
        assert plan_record.read_reply_source(h.drive, "task-1", ask["ask_id"], "s2", role="response", part="",
                                             sha256=reply_ref["ref"]["sha256"])
    assert not answered.get("resolved_model") and answered["request_model"] == "fake-review=fake-small"
    shown, _ = _call(ctx)
    assert "s2 (model not reported; requested fake-review=fake-small): answered" in shown
    assert "old-physical-model" not in shown
    seat = _eventually(lambda: load_record(h.drive, ask["record_id"])["rows"][0],
                       lambda row: row["status"] == "responded", "the ledger seat settling")
    assert seat["observed_model"] == "unknown" and seat["continuations"][0]["invocation_id"] == key1
    assert seat["continuations"][0]["thread_id"] == "thread-1" and seat["continuations"][0]["continues_run"] == "run-1"
    assert all(seat["historical_source_refs"].count(ref) == 1 for ref in stopped_sources)
    assert not any(ref in seat["source_refs"] for ref in stopped_sources)
    assert len([ref for ref in seat["source_refs"] if ref["role"] == "response"]) == 1
    from ouroboros.owner_mailbox import drain_owner_entries

    first = f"plan-complete:task-1:{ask['ask_id']}:{ask['record_id']}"  # the ask's dispatch, captured at its send
    own = f"{first}:{answered['operation_id']}"  # its own frame, never the first
    frames = _eventually(lambda: [str(entry.get("msg_id") or "") for entry in drain_owner_entries(
        h.drive, "task-1", set(), 1, include_acknowledged=True) if str(entry.get("msg_id") or "").startswith("plan-complete:")],
        lambda found: own in found, "the continued completion frame")
    assert frames == [first, own]
    assert ctx._pending_review_context == {"commit": "", "plan": ""}
    assert ctx._last_review_slot_executions == {"s2": {"surface": "commit"}}

    _call(ctx, continue_seats=[{"seat_id": "s2", "operation_id": stopped["operation_id"]}])  # rejoin: nothing sent
    assert len(h.engine.turns) == 2


@pytest.mark.parametrize(("door", "write", "displaced", "bind_during_read"), [
    pytest.param("ask", "source", False, False, id="same-ask-ask"),
    pytest.param("continue", "source", False, False, id="same-ask-continue"),
    pytest.param("ask", "source", True, False, id="replaced-ask-ask"),
    pytest.param("continue", "source", True, False, id="replaced-ask-continue"),
    pytest.param("ask", "plan", False, False, id="plan-write-ask"),
    pytest.param("continue", "plan", False, False, id="plan-write-continue"),
    pytest.param("continue", "source", False, True, id="same-ask-continue-bind-during-read"),
])
def test_reply_write_contention_at_the_dispatch_return_keeps_the_original_operation(plan_session, monkeypatch,
                                                                                     door, write, displaced, bind_during_read):
    from ouroboros import maintenance, plan_collection_job, review_substrate, store, task_source_store
    from ouroboros.observability import read_call_payload
    from ouroboros.review_ledger import read_source
    from tests.test_late_review_marks import _end, _plan_marks
    from tests.test_reviewer_panel_r3 import _replace_lost_a1

    h = plan_session
    ctx = h.make_ctx()
    stopped_operation = None
    if door == "continue":
        _write(ctx, ask=["s2"])
        stopped, _ = _offered(h, ctx)
        stopped_operation = stopped["operation_id"]
        given = {"continue_seats": [{"seat_id": "s2", "operation_id": stopped_operation}]}
    else:
        _write(ctx)
        h.engine.fates.clear()
        given = {"ask": ["s2"]}

    run, start = review_substrate.run_review_request, FakeGateway.start_thread_turn
    returned, bound_at_send, refused = [], [], []
    replacement = None

    def drain(request, **kwargs):
        # Exercise the real dispatch-return path, rather than letting the released-seat hook settle first.
        result = run(replace(request, drain_deadline=None), **kwargs)
        returned.extend(result.actors)
        return result

    def observe_send(self, thread_id, request, *, idempotency_key):
        ask, seat = _participant(h)
        bound_at_send.append((ask, seat, thread_id, idempotency_key))
        return start(self, thread_id, request, idempotency_key=idempotency_key)

    put = task_source_store.put_source
    patch = plan_record.patch_document

    def put_source(root, task_id, rel_path, data, **kwargs):
        nonlocal replacement
        source_id = str(kwargs.get("source_id") or "")
        if not source_id.endswith("-s2-response-intention"):
            return put(root, task_id, rel_path, data, **kwargs)
        ask, seat = _participant(h)
        refused.append((task_id, source_id, data, seat, load_record(h.drive, ask["record_id"])["rows"]))
        if displaced:
            replacement = _replace_lost_a1(h.drive, seat_id="s2")
        raise task_source_store.ContainerLockBusy(errno.EAGAIN, "reply source temporarily busy")

    def patch_document(root, task_id, mutator, *, last_word=None):
        if last_word is None:  # other Plan writes, including dispatch's pending echo, still work
            return patch(root, task_id, mutator)
        ask, seat = _participant(h)
        rows = load_record(h.drive, ask["record_id"])["rows"]
        [source] = [ref for ref in rows[0]["source_refs"] if ref["role"] == "response"]
        refused.append((task_id, None, read_source(h.drive, task_id, source), seat, rows))
        raise store.StoreBusy("reply link temporarily busy", reason="contention")

    with monkeypatch.context() as fault:
        fault.setattr(FakeGateway, "start_thread_turn", observe_send)
        fault.setattr(review_substrate, "run_review_request", drain)
        if write == "source":
            fault.setattr(task_source_store, "put_source", put_source)
        else:
            fault.setattr(plan_record, "patch_document", patch_document)
        text, result = _call(ctx, **given)
    assert result.status == "ok", text
    [actor] = returned
    assert (actor["slot_id"], actor["status"], actor["raw_text"]) == ("s2", "ok", CLEAN)
    operation = actor["operation_id"]
    if not displaced:
        assert "Returned; Plan settlement deferred: s2" in text and "collect the saved outcome at $0" in text
        assert "Started, reply not collected yet: s2" not in text and "reply arrives in your mailbox" not in text
        assert "Awaiting dispatch confirmation: s2" not in text and result.meta["operation_outcome"] == "completed"
        assert result.meta["plan_settlement_deferred"] == 1
    [notice] = [line for line in h.progress if "busy store" in line]
    assert all(fact in notice for fact in ("s2", "plan_task()", "$0", "Do not send"))
    [(ask, bound, thread_id, token)] = bound_at_send
    record_id = ask["record_id"]
    assert operation and (bound["operation_id"], bound["pending_invocation_id"]) == (operation, token)
    assert token and (thread_id, token) == (h.engine.turns[-1][0], h.engine.turns[-1][2])
    [(task_id, source_id, data, pending_at_fault, ledger_at_fault)] = refused
    assert (task_id, data) == ("task-1", CLEAN.encode())
    if write == "source":
        assert source_id == f"review-ledger-{record_id}-s2-response-intention"
    assert (pending_at_fault["operation_id"], pending_at_fault["status"]) == (operation, "pending")
    assert (result.meta["plan_ask_id"], result.meta["plan_ask_record"]) == (ask["ask_id"], record_id)
    manifest, payload, _ = read_call_payload(h.drive, task_id="task-1", call_id=f"{operation}_response")
    assert manifest["producer_complete"] and payload["message"]["content"] == CLEAN
    [owed] = load_record(h.drive, record_id)["rows"]
    assert [owed] == ledger_at_fault
    response_refs = [ref for ref in owed["source_refs"] if ref["role"] == "response"]
    if write == "source":
        assert owed["status"] == "pending" and not response_refs
    else:
        assert (owed["status"], owed["operation_id"]) == ("responded", operation) and len(response_refs) == 1
        assert _plan_marks(h.drive) == []
    if door == "continue":
        [choice] = owed["continuations"]
        assert (choice["operation_id"], choice["invocation_id"]) == (operation, token)
        assert operation != stopped_operation and thread_id == h.engine.turns[0][0]

    def no_dispatch(*_args, **_kwargs):
        pytest.fail("ordinary collection may not start another review")

    monkeypatch.setattr(FakeGateway, "start_thread_turn", no_dispatch)
    monkeypatch.setattr(review_substrate, "run_review_request", no_dispatch)
    seen, pending = _participant(h)
    assert pending["status"] == "pending" and not (pending.get("reply") or pending.get("reply_ref"))
    if write == "source" and not displaced:
        from ouroboros import delegate_invocation, observability, review_operation
        from ouroboros.review_custody import RELEASED_UNRESOLVED
        from ouroboros.review_seat_outcome import UNREAD_OUTCOME
        from ouroboros.tools import plan_ask

        def bind_run():
            start = delegate_invocation.invocation_record(h.drive, token)
            assert (start["state"], start["operation_id"], start["run_id"]) == ("started", operation, "run-2")
            plan_record.update_participant(h.drive, "task-1", ask_id=seen["ask_id"], seat_id="s2", expected=pending,
                                           retry_key=seen["retry_key"], facts={
                                               "status": "pending", "operation_id": operation, "operation_state": "in_flight",
                                               "delegated_run_id": start["run_id"], "late_result_pending": True, "unresolved": False})
            linked = _participant(h)[1]
            assert linked["delegated_run_id"] == start["run_id"]
            return linked

        if door == "ask":
            # The return reached Plan; a read gap cannot retract the settlement receipt.
            assert pending["review_controller"] and pending["response_ref"]
            assert (pending["settlement_deferred"], pending["operation_state"], pending["late_result_pending"]) == (
                True, actor["operation_state"], False)
        elif bind_during_read:
            assert not pending.get("delegated_run_id")
        else:
            pending = bind_run()
        _eventually(_live_operations, lambda live: operation not in live, "the original worker's exit")
        read = observability.read_call_payload
        missed = []

        def unread(root, *, task_id, call_id, **kwargs):
            if call_id == f"{operation}_response":
                missed.append(call_id)
                raise OSError(errno.EIO, "the saved response cannot be read yet")
            return read(root, task_id=task_id, call_id=call_id, **kwargs)

        with monkeypatch.context() as observation:
            observation.setattr(observability, "read_call_payload", unread)
            observation.setattr(review_operation, "controller_state", lambda _identity: "alive" if door == "ask" else "dead")
            observation.setattr(plan_ask, "recorded_intention_seats",
                                lambda *_: pytest.fail("a bound session cannot use the initial refusal lookup"))
            if bind_during_read:
                collect = plan_ask.collect_plan_participant
                rebound = []

                def bind_after_gap(*args, **kwargs):
                    row, observed = collect(*args, **kwargs)
                    assert (row["operation_state"], row["failure_code"], row["operation_id"]) == (
                        "custody_lost", UNREAD_OUTCOME, operation)
                    rebound.append(bind_run())
                    return row, observed

                observation.setattr(plan_ask, "collect_plan_participant", bind_after_gap)
            passive, read_result = _call(h.make_ctx())
        assert read_result.status == "ok" and missed == [f"{operation}_response"], passive
        current, seat = _participant(h)
        if door == "ask":
            assert "returned — settlement deferred; plan_task() collects at $0" in passive, passive
            assert read_result.meta["plan_settlement_deferred"] == 1, (read_result.meta, passive)
            assert seat == pending
        elif bind_during_read:
            [linked] = rebound
            assert (seat["delegated_run_id"], seat["operation_state"], seat["unresolved"]) == (
                "run-2", "in_flight", False)
            assert seat == linked and not current.get("completion_announced")
            assert "the saved response cannot be read yet" not in passive
        else:
            assert "the saved response cannot be read yet" in passive and "may pay twice" in passive, passive
            assert (seat["status"], seat["failure_code"], seat["unresolved"]) == ("pending", UNREAD_OUTCOME, True)
            assert not (seat.get("reply") or seat.get("reply_ref") or current.get("completion_announced"))
            for key in ("operation_id", "delegated_run_id", "pending_invocation_id", "prompt_ref", "response_ref", "cost"):
                assert seat.get(key) == pending.get(key), key
            assert plan_record.claim_ask_completion(h.drive, "task-1", seen["ask_id"], {"s2": RELEASED_UNRESOLVED},
                                                   retry_key=seen["retry_key"], operations={"s2": operation}) is None
    if displaced:
        assert plan_record.load_plan_record(h.drive, "task-1") == replacement
    _end(h)
    collected = maintenance.run_job(h.drive, plan_collection_job.JOB)
    if displaced:
        assert result.meta["operation_outcome"] == "unknown"
        assert collected == {"state": "done", "items": 0} and _plan_marks(h.drive) == []
        current, other = _participant(h)  # collection can observe the later ask's own unresolved operation
        assert (current["ask_id"], current["record_id"], other["operation_id"], other["status"]) == (
            ask["ask_id"], "rl-replacement", "op-replacement", "pending")
        assert not (other.get("reply") or other.get("reply_ref"))
        assert load_record(h.drive, record_id)["rows"] == [owed]
    else:
        assert (seen["record_id"], pending["operation_id"]) == (record_id, operation)
        assert collected == {"state": "done", "items": 1}
        _, answered = _participant(h)
        assert (answered["status"], answered["operation_id"]) == ("answered", operation)
        if door == "continue" and write == "source":
            assert answered["delegated_run_id"] == "run-2" and not answered["failure_code"] and not answered["unresolved"]
        assert answered["reply"]["prose"] == json.loads(CLEAN)["prose"]
        assert read_source(h.drive, "task-1", answered["reply_ref"]) == CLEAN.encode()
        [final] = load_record(h.drive, record_id)["rows"]
        assert (final["status"], final["operation_id"], final["usd"]) == ("responded", operation, answered["cost"])
        assert [ref for ref in final["source_refs"] if ref["role"] == "response"] == [answered["reply_ref"]]
        if write == "plan":
            assert response_refs == [answered["reply_ref"]]  # exactly the already-settled ledger reply
        [mark] = _plan_marks(h.drive)
        assert mark["review"]["subject"]["record_id"] == record_id
        assert maintenance.run_job(h.drive, plan_collection_job.JOB) is None and _plan_marks(h.drive) == [mark]
    assert len(h.engine.turns) == (2 if door == "continue" else 1)


@pytest.mark.parametrize("b_finishes_before_release", [False, True])
def test_stopped_fast_seats_successor_and_unknown_sibling_share_one_completion(plan_session, monkeypatch,
                                                                              b_finishes_before_release):
    from ouroboros import review_custody, review_substrate, review_wave
    from ouroboros.observability import read_call_payload
    from ouroboros.plan_intention_ledger import producer_answer
    from ouroboros.review_ledger import read_source
    from ouroboros.usage_accounting import PhysicalAttemptCapture
    from tests._plan_council import _Council
    from ouroboros.owner_mailbox import drain_owner_entries

    h = plan_session
    ctx = h.make_ctx()
    h.state["slots"].append(review_substrate.ReviewSlot(slot_id="s1", model="m/a", subagent_id="s1"))
    entered, answer = threading.Event(), threading.Event()
    url = "https://example.test/login?token=successor-only"
    successor_words = json.dumps({"prose": "Keep the backup", "objections": [{"id": "current", "text": url}], "withdrawn": []})
    monkeypatch.delenv("OUROBOROS_OBSERVABILITY_KEEP_RAW", raising=False)

    class Transport(_Council):
        def chat(self, **kwargs):
            super().chat(**kwargs)
            error = RuntimeError("socket reset after dispatch")
            error.physical_attempt_capture = PhysicalAttemptCapture(attempt_id="mixed-one", model="m/a", provider="test",
                                                                    state="dispatched", candidate_measurement_kind="opaque")
            raise error

    transport = Transport({"m/a": CLEAN})
    monkeypatch.setattr("ouroboros.tools.plan_review_runtime.LLMClient", transport)
    get_run, release_roster = FakeGateway.get_run, review_wave.ReviewWave.release_roster

    def held_get_run(self, run_id, **kwargs):
        if run_id == "run-2":
            entered.set()
            assert answer.wait(20)
            h.engine.runs.append(run_id)
            return _terminal_detail(successor_words)
        return get_run(self, run_id, **kwargs)

    def await_unknown_sibling():
        transport.release()
        _eventually(lambda: bool(transport.workers and not transport.workers[0].is_alive()), bool, "the unknown sibling's worker ending")

    def release(request, slots, entries, returned, deadlines, clock):
        if len(slots) == 2:
            assert entries["s2"].event.wait(20)
        elif b_finishes_before_release:
            await_unknown_sibling()
        released = release_roster(request, slots, entries, returned, deadlines, clock)
        if not answer.is_set():
            assert released == ({"s1"} if len(slots) == 2 else {"s2"})
        return released

    def frames():
        return [entry for entry in drain_owner_entries(h.drive, "task-1", set()) if str(entry.get("msg_id") or "").startswith("plan-complete:")]

    monkeypatch.setattr(review_wave.ReviewWave, "release_roster", staticmethod(release))
    monkeypatch.setattr(FakeGateway, "get_run", held_get_run)
    try:
        _write(ctx, ask=["s2", "s1"])
        stopped, _ = _offered(h, ctx)
        given = {"continue_seats": [{"seat_id": "s2", "operation_id": stopped["operation_id"]}]}
        continued, result = _call(ctx, **given)
        assert result.status == "ok", continued
        ask, successor_seat = _participant(h)
        successor = successor_seat["operation_id"]
        assert successor != stopped["operation_id"] and entered.wait(20)
        await_unknown_sibling()
        assert not frames()
        if not b_finishes_before_release:
            with review_custody._ACTIVE_LOCK:
                [roster] = [r for key, r in review_custody._RELEASED_WAVES.items() if key.endswith(ask["retry_key"])]
                assert roster["operations"]["s2"] == successor and not roster["slots"]["s2"] and "s2" not in roster["actors"]
        answer.set()
        [frame] = _eventually(frames, bool, "the successor completion frame")
        ask, accepted = _participant(h)
        assert frame["msg_id"] == f"plan-complete:task-1:{ask['ask_id']}:{ask['record_id']}:{successor}"
        assert "1 answered, 1 unresolved (s1: outcome unknown" in frame["text"] and "a new ask may pay twice" in frame["text"]
        assert "still owed" not in frame["text"] and accepted["superseded_operation_ids"] == [stopped["operation_id"]]
        assert accepted["reply"]["objections"] == [{"id": "current", "text": url}]
        manifest, payload, _ = read_call_payload(h.drive, task_id="task-1", call_id=f"{successor}_response")
        assert url not in json.dumps((manifest, payload)) and "token=***REDACTED***" in payload["message"]["content"]
        seat = next(r for r in load_record(h.drive, ask["record_id"])["rows"] if r["seat_id"] == "s2")
        assert [ref for ref in seat["source_refs"] if ref["role"] == "response"] == [accepted["reply_ref"]]
        assert json.loads(read_source(h.drive, "task-1", accepted["reply_ref"])) == json.loads(successor_words)
        # A stamp from the same ask and same seat still cannot resolve under its stopped operation.
        with pytest.raises(OSError):
            producer_answer(h.drive, "task-1", ask["record_id"], "s2", stopped["operation_id"],
                            {"response_ref": {"plan_original": manifest["plan_original"], "producer_projection": True}})
        _call(ctx, **given)  # same choice re-joins; it may neither send nor publish a second frame
        assert len(h.engine.turns) == 2 and transport.calls == ["m/a"] and len(frames()) == 1
    finally:
        answer.set()
        transport.release()


@pytest.mark.parametrize("missing", ["expired", "unreadable"])
def test_a_refused_plan_choice_keeps_the_unselected_participants_offer(plan_session, monkeypatch, missing):
    from dataclasses import replace

    from ouroboros import delegate_custody_current, delegate_invocation, review_continuation, store
    from ouroboros.tools.plan_ask import continue_participants

    h = plan_session
    ctx = h.make_ctx()
    h.state["slots"].append(replace(h.state["slots"][0], slot_id="s3", subagent_id="s3"))
    h.engine.fates["run-2"] = "stop"
    _write(ctx, ask=["s2", "s3"])

    def read():
        return plan_record.load_plan_record(h.drive, "task-1")

    def offered():
        text, _ = _call(ctx)
        return json.loads(text.split(OFFER)[1].splitlines()[0]) if OFFER in text else []

    offers = _eventually(offered, lambda rows: len(rows) == 2, "both stopped plan seats offered")
    selected = next(row for row in offers if row["seat_id"] == "s2")
    unselected = next(row for row in offers if row["seat_id"] == "s3")
    # Both offers can precede the last reply hook's completion claim (``completion_announced``) in this same record. A
    # worker leaves custody only after its hook returned: with both gone, only this test's own calls can write it.
    _eventually(_live_operations, {selected["operation_id"], unselected["operation_id"]}.isdisjoint,
                "both stopped seats' workers finishing")
    before, posts = read(), list(h.engine.turns)
    assert len(posts) == 2
    if missing == "expired":
        window = review_continuation._window_end
        monkeypatch.setattr(review_continuation, "_window_end", lambda custody, invocation: (
            "2000-01-01T00:00:00+00:00" if invocation.get("run_id") == selected["run_id"] else window(custody, invocation)))
    else:
        token = delegate_custody_current.run(h.drive, selected["run_id"]).invocation_id
        lookup = delegate_invocation.invocation_record

        def read_start(root, invocation, **kw):
            if invocation == token:
                raise store.StoreBusy("/private/start-fixture")
            return lookup(root, invocation, **kw)

        monkeypatch.setattr(delegate_invocation, "invocation_record", read_start)

    text, result = _call(ctx)
    assert result.status == "ok" and "operation_outcome" not in result.meta
    assert json.loads(text.split(OFFER)[1].splitlines()[0]) == [unselected]
    [gap] = json.loads(text.split(UNAVAILABLE)[1])
    reason = "window_spent" if missing == "expired" else "start_unreadable"
    assert (gap["ask_id"], gap["seat_id"], gap["operation_id"], gap["reason"]) == (
        selected["ask_id"], "s2", selected["operation_id"], reason)
    assert "/private/start-fixture" not in text
    with pytest.raises(review_continuation.ContinuationRefused) as raised:
        continue_participants(ctx, before, [{k: selected[k] for k in ("seat_id", "operation_id")}],
                              state_root=h.drive, task_id="task-1")
    assert raised.value.reason == reason
    assert raised.value.offers == [{k: v for k, v in unselected.items() if k != "ask_id"}]
    assert read() == before and h.engine.turns == posts


@pytest.mark.parametrize("fate", ["unknown", "terminal_wins", "definitely_refused", "start_confirmed",
                                   "queued_without_run_id", "typed_definite_refusal", "control_interrupt"])
def test_a_lost_plan_continuation_return_names_its_operation_without_a_second_send(plan_session, monkeypatch, fate):
    from ouroboros import delegate_custody, review_substrate
    from ouroboros.loop_tool_execution import _typed_result_metadata
    from ouroboros.task_finalization import _prior_tool_allows_quota_continue
    from ouroboros.tools import plan_ask

    h = plan_session
    ctx = h.make_ctx()
    _write(ctx, ask=["s2"])
    stopped, _ = _offered(h, ctx)
    ask, _ = _participant(h)
    chosen = [{"seat_id": "s2", "operation_id": stopped["operation_id"]}]

    def lost_after_send(request, *, slots, **_kw):
        # The exact recorded turn reaches the fake engine, without its acknowledgement reaching the host.
        [slot] = slots
        assert request.reconciliation_identity["plan_ask_id"] == ask["ask_id"]
        pending = _participant(h)[1]
        [decision] = load_record(h.drive, ask["record_id"])["rows"][0]["continuations"]
        assert pending["operation_id"] == decision["operation_id"] and slot.slot_id == "s2"
        start = delegate_custody.invocation_record(h.drive, decision["invocation_id"])
        assert start["state"] == "pending"
        if fate == "control_interrupt":
            from ouroboros.llm_attempt import PhysicalDispatchInterrupted

            raise PhysicalDispatchInterrupted("owner control")
        if fate in {"definitely_refused", "typed_definite_refusal"}:
            assert delegate_custody.emit(h.drive, delegate_custody.START_FAILED, {
                "run_id": "", "invocation_id": decision["invocation_id"], "task_id": "task-1", "reason": "fixture_refused",
                "definite": True, "surface": "plan_review", "slot_id": "s2"})
        else:
            response = FakeGateway.start_thread_turn(None, decision["thread_id"], start["request"], idempotency_key=decision["invocation_id"])
            if fate == "start_confirmed":
                assert delegate_custody.emit(h.drive, delegate_custody.STARTED, {
                    "run_id": response["runId"], "invocation_id": decision["invocation_id"], "task_id": "task-1",
                    "root_task_id": "task-1", "surface": "plan_review", "slot_id": "s2", "operation_id": decision["operation_id"]})
        if fate in {"queued_without_run_id", "typed_definite_refusal"}:
            from ouroboros.review_execution import ReviewRouteUnavailable

            raise ReviewRouteUnavailable("lost return /private/review-fixture", code=fate)
        raise OSError("lost return /private/review-fixture")

    run_review_request = review_substrate.run_review_request
    monkeypatch.setattr(review_substrate, "run_review_request", lost_after_send)
    if fate == "control_interrupt":
        from ouroboros.llm_attempt import PhysicalDispatchInterrupted

        with pytest.raises(PhysicalDispatchInterrupted):
            _call(ctx, continue_seats=chosen)
        participant = _participant(h)[1]
        assert participant["status"] == "pending" and not participant.get("continuation_return_lost")
        assert len(h.engine.turns) == 1
        return
    if fate == "terminal_wins":
        settle = plan_ask.settle_ledger_seat

        def reply_first(root, task_id, record_id, seat_id, facts, **kw):
            if facts.get("continuation_return_lost"):
                # Same operation finishes after the unknown plan row, before the ledger's pending echo takes its lock.
                plan_ask.record_reply(ctx, state_root=root, task_id=task_id, ask_id=ask["ask_id"], seat_id=seat_id, row={
                    "slot_id": seat_id, "operation_id": facts["operation_id"], "operation_state": "settled",
                    "model": "fake-review=fake-small", "text": CLEAN, "delegated_run_id": "run-2"})
            return settle(root, task_id, record_id, seat_id, facts, **kw)

        monkeypatch.setattr(plan_ask, "settle_ledger_seat", reply_first)

    unknown = fate in {"unknown", "queued_without_run_id"}
    refused = fate in {"definitely_refused", "typed_definite_refusal"}
    posts = 1 if refused else 2
    for _ in range(2):  # exact repeated choice; never another POST even if its caller lost the response
        text, result = _call(ctx, continue_seats=chosen)
        assert result.status == "ok" and result.meta["plan_ask_id"] == ask["ask_id"], text
        outcome = "unknown" if unknown else "completed"
        assert result.meta["operation_outcome"] == outcome
        trace = _typed_result_metadata("plan_task", text, False, result)
        assert _prior_tool_allows_quota_continue({"tool": "plan_task", **trace}) is not unknown
        assert "/private/review-fixture" not in text and len(h.engine.turns) == posts
        assert (("Continuation outcome unknown in ask " + ask["ask_id"]) in text) is unknown
        assert ("Continued in ask" in text) is (fate in {"terminal_wins", "start_confirmed"})
        assert ("No reviewer started in ask" in text) is refused
        if unknown:
            assert OFFER not in _call(ctx)[0]
            assert len(h.engine.turns) == posts
        assert len(plan_record.load_plan_record(h.drive, "task-1")["asks"]) == 1

    participant, seat = _participant(h)[1], load_record(h.drive, ask["record_id"])["rows"][0]
    (decision,) = seat["continuations"]
    assert participant["operation_id"] == seat["operation_id"] == decision["operation_id"] != stopped["operation_id"]
    if posts == 2:
        assert h.engine.turns[1][2] == decision["invocation_id"]
    assert (participant["status"], seat["status"], seat["operation_state"]) == {
        "unknown": ("pending", "pending", "custody_lost"), "terminal_wins": ("answered", "responded", "settled"),
        "definitely_refused": ("not_dispatched", "not_dispatched", "not_dispatched"),
        "start_confirmed": ("pending", "pending", "in_flight"),
        "queued_without_run_id": ("pending", "pending", "custody_lost"),
        "typed_definite_refusal": ("not_dispatched", "not_dispatched", "not_dispatched"),
    }[fate]

    if refused:
        # A definite refusal made no run, so a new choice (not the old replay) can continue the original stop.
        read, _ = _call(ctx)
        [offered] = json.loads(read.split(OFFER)[1].splitlines()[0])
        assert (offered["seat_id"], offered["operation_id"], offered["ask_id"]) == ("s2", decision["operation_id"], ask["ask_id"])
        assert (offered["run_id"], offered["continues_run"], offered["engine_stop"]["cause"]) == ("", "run-1", "vendor_limit")
        assert len(h.engine.turns) == 1  # the passive offer did not send the refused turn

        monkeypatch.setattr(review_substrate, "run_review_request", run_review_request)
        new_choice = [{k: offered[k] for k in ("seat_id", "operation_id")}]
        text, result = _call(ctx, continue_seats=new_choice)
        assert result.status == "ok" and result.meta["plan_ask_id"] == ask["ask_id"], text
        answered = _settled(h, "answered")
        current = _eventually(lambda: load_record(h.drive, ask["record_id"])["rows"][0],
                              lambda row: row["status"] == "responded", "the new choice's ledger reply")
        refused_decision, new_decision = current["continuations"]
        assert refused_decision == decision and new_decision["supersedes"] == decision["operation_id"]
        assert new_decision["operation_id"] == answered["operation_id"] != decision["operation_id"]
        assert new_decision["continues_run"] == "run-1" and new_decision["origin_invocation_id"] == decision["origin_invocation_id"]
        (first_thread, _first, first_key), (thread, body, key) = h.engine.turns
        assert thread == first_thread == "thread-1" and "continueFrom" not in body
        assert key == new_decision["invocation_id"] and key not in {decision["invocation_id"], first_key}
        assert len(plan_record.load_plan_record(h.drive, "task-1")["asks"]) == 1
        _call(ctx, continue_seats=new_choice)
        assert len(h.engine.turns) == 2  # even the new choice is exact-replay only once recorded


def _trace_row(text, result):
    """The saved trace row of a plan_task call, as the loop types it."""
    from ouroboros.loop_tool_execution import _typed_result_metadata

    return {"tool": "plan_task", "result": text,
            **_typed_result_metadata("plan_task", text, result.status == "error", result)}


def _quota_continues(rows, at=None):
    """Manual Continue over this saved trace when the last request was provably unstarted for quota."""
    from ouroboros.task_finalization import _terminal_resource_observation

    usage = {"terminal_origin": "host_notice", "_quota_round": {"attempt": 1, "round": 4, "attempt_ids": ["send-4"]},
             "resource_refusal": {"reason": "subscription_window_exhausted", "transport_reason": "quota",
                                  "temporary": True, "physical_attempt_id": "send-4", "round": 4}}
    return "unstarted_request" in _terminal_resource_observation(
        usage, "resource_refusal_no_resend", {"tool_calls": rows}, 1, at)


def test_released_plan_continuation_does_not_claim_a_start_until_receipted(plan_session, monkeypatch):
    from ouroboros.loop_tool_execution import _typed_result_metadata
    from ouroboros.reviewer_slot_config import reviewer_slot_last_executions
    from ouroboros.task_finalization import _prior_tool_allows_quota_continue

    h = plan_session
    monkeypatch.setattr("ouroboros.reviewer_slot_config._last_execution_path", lambda: h.drive / "last.json")
    ctx = h.make_ctx()
    rows = [_trace_row(*_write(ctx, ask=["s2"]))]
    stopped, _ = _offered(h, ctx)
    choice = [{"seat_id": "s2", "operation_id": stopped["operation_id"]}]
    record = (h.drive, "task-1")
    entered, release = threading.Event(), threading.Event()
    start = FakeGateway.start_thread_turn

    def wait_for_reply(self, thread, request, *, idempotency_key):
        entered.set()
        assert release.wait(30)
        return start(self, thread, request, idempotency_key=idempotency_key)

    monkeypatch.setattr(FakeGateway, "start_thread_turn", wait_for_reply)
    try:
        for _ in range(2):  # the second call joins the first physical dispatch
            text, result = _call(ctx, continue_seats=choice)
            assert entered.wait(30)
            assert result.meta["operation_outcome"] == "unknown", text
            assert "Awaiting dispatch confirmation" in text and "Continued in ask" not in text, text
            trace = _typed_result_metadata("plan_task", text, False, result)
            assert not _prior_tool_allows_quota_continue({"tool": "plan_task", **trace})
            rows.append(_trace_row(text, result))
            read, read_result = _call(ctx)
            assert "dispatch not confirmed" in read and OFFER not in read and len(h.engine.turns) == 1, read
            rows.append(_trace_row(read, read_result))
        # the stopped operation settled; its successor awaits receipt
        assert _quota_continues([]) and not _quota_continues(rows, record)
    finally:
        release.set()
    _settled(h, "answered")
    # The reply arrived on its own: no repeated continue_seats, nothing posted again, and that ask's record proves it.
    assert len(h.engine.turns) == 2 and _quota_continues(rows, record) and not _quota_continues(rows)
    ask = plan_record.load_plan_record(h.drive, "task-1")["asks"][0]
    last = reviewer_slot_last_executions()["s2"]
    assert (last["status"], last["review_record_id"]) == ("ok", ask["record_id"])
    assert {(r["tool_result_meta"]["plan_ask_id"], r["tool_result_meta"]["plan_ask_record"]) for r in [rows[0], *rows[1::2]]} == {
        (ask["ask_id"], ask["record_id"])}  # the ask and each continuation name that ask; a read names none
    assert all("plan_ask_id" not in r["tool_result_meta"] for r in rows[2::2])
    reused = [{**r, "tool_result_meta": {**r["tool_result_meta"], "plan_ask_record": "rl-other"}}
              if "plan_ask_record" in r["tool_result_meta"] else r for r in rows]
    assert not _quota_continues(reused, record)  # the same ask number under another record id proves nothing
    text, result = _call(ctx, continue_seats=choice)
    assert result.meta["operation_outcome"] == "completed" and "Continued in ask" in text, text
    assert len(h.engine.turns) == 2


def test_a_continuations_receipt_names_its_own_ask_when_a_later_ask_holds_its_number(plan_session, monkeypatch):
    """#4928 at an explicit continuation's receipt: once the chosen turn is posted the plan record is lost and a later
    council recorded as ``a1`` runs under its own receipt, before the call composes its receipt from the record it read
    last. The receipt keeps the continued ask's number AND ledger record id with its outcome unknown, its notes name
    none of the later council's seats, and the finish's plan-record proof gives that council no quota Continue (the
    same-origin receipt: the test above)."""
    from ouroboros.loop_tool_execution import _typed_result_metadata
    from ouroboros.task_finalization import _prior_tools_allow_quota_continue
    from ouroboros.tools import plan_ask
    from tests.test_reviewer_panel_r3 import _replace_lost_a1

    h = plan_session
    ctx = h.make_ctx()
    _write(ctx, ask=["s2"])
    stopped, _ = _offered(h, ctx)
    own, start, posted = _participant(h)[0]["record_id"], FakeGateway.start_thread_turn, threading.Event()
    continue_participants = plan_ask.continue_participants

    def post(self, thread, request, *, idempotency_key):  # the custody worker posts the chosen turn
        started = start(self, thread, request, idempotency_key=idempotency_key)
        posted.set()
        return started

    def replaced_after_the_post(*args, **kwargs):
        outcome = continue_participants(*args, **kwargs)
        assert posted.wait(30)
        _replace_lost_a1(h.drive)
        return {**outcome, "record": plan_record.load_plan_record(h.drive, "task-1")}

    monkeypatch.setattr(FakeGateway, "start_thread_turn", post)
    monkeypatch.setattr(plan_ask, "continue_participants", replaced_after_the_post)
    text, result = _call(ctx, continue_seats=[{"seat_id": "s2", "operation_id": stopped["operation_id"]}])
    _eventually(lambda: not _live_operations(), bool, "the continued seat's custody draining")
    notes = text.split("\n\n", 1)[0]
    assert len(h.engine.turns) == 2 and [a["record_id"] for a in plan_record.load_plan_record(h.drive, "task-1")["asks"]] == [
        "rl-replacement"]
    assert (result.meta["plan_ask_id"], result.meta["plan_ask_record"], result.meta["operation_outcome"]) == ("a1", own, "unknown"), text
    assert "s9" not in notes and "m/replacement" not in notes, notes
    row = {"tool": "plan_task", **_typed_result_metadata("plan_task", text, False, result)}
    assert not _prior_tools_allow_quota_continue([row], (h.drive, "task-1"))


@pytest.mark.parametrize("collect", ["miss", "cold-read", "repeat-choice", "repeat-choice-live"])
def test_queued_plan_continuation_without_a_run_id_is_lookup_only(plan_session, monkeypatch, collect):
    from ouroboros import claudexor_daemon, delegate_custody, review_operation, usage_store
    from ouroboros.delegate_accepted import TURN_LOOKUP
    from ouroboros.delegate_custody_usage import session_attempt_id
    from ouroboros.delegate_invocation import HANDOFF_ENTERED
    from tests._delegated_transport_shared import _rows

    h = plan_session
    ctx = h.make_ctx()
    first_turn, get_run = FakeGateway.start_thread_turn, FakeGateway.get_run
    monkeypatch.setattr(FakeGateway, "store_identity", "plan-store", raising=False)
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_kw: FakeGateway())

    def first_with_store(self, thread, request, *, idempotency_key):
        return {**first_turn(self, thread, request, idempotency_key=idempotency_key), "storeId": "plan-store"}

    monkeypatch.setattr(FakeGateway, "start_thread_turn", first_with_store)
    _write(ctx, ask=["s2"])
    stopped, _ = _offered(h, ctx)
    choice = [{"seat_id": "s2", "operation_id": stopped["operation_id"]}]
    lookups, visible = [], False
    live, finish = collect == "repeat-choice-live", threading.Event()

    def queued(self, thread, request, *, idempotency_key):
        h.engine.turns.append((thread, dict(request), idempotency_key))
        return {"state": "queued", "storeId": "plan-store"}

    monkeypatch.setattr(FakeGateway, "start_thread_turn", queued)
    text, result = _call(ctx, continue_seats=choice)
    assert result.meta["operation_outcome"] == "unknown", text
    lost = _eventually(lambda: _participant(h)[1], lambda p: p.get("unresolved"), "loss of the queued turn receipt")
    assert lost["operation_id"] != stopped["operation_id"]
    assert len(h.engine.turns) == 2
    _eventually(_live_operations, lambda ops: lost["operation_id"] not in ops, "queued sender returning")
    wire = h.engine.turns[-1]
    token = wire[-1]
    pending = delegate_custody.invocation_record(h.drive, token)
    assert (pending["handoff"], pending["state"], pending["daemon_store_id"]) == (HANDOFF_ENTERED, "pending", "plan-store")
    assert lost["failure_code"] == "queued_without_run_id"
    for _ in range(2):
        assert OFFER not in _call(ctx)[0]  # passive collection never makes a new offer or POST
        text, result = _call(ctx, continue_seats=choice)
        assert result.meta["operation_outcome"] == "unknown" and len(h.engine.turns) == 2, text

    def lookup(self, thread, request, *, idempotency_key):
        lookups.append((thread, dict(request), idempotency_key))
        if not visible:
            return {"status": "not_found", "storeId": "plan-store"}
        h.engine.keys[idempotency_key] = "run-2"
        return {"status": "found", "storeId": "plan-store", "handle": {
            "jobId": "run-2", "runId": "run-2", "threadId": thread, "state": "running" if live else "succeeded"}}

    def detail(self, run_id, **kw):
        answer = (_terminal_detail("", state="running") if live and run_id == "run-2" and not finish.is_set()
                  else get_run(self, run_id, **kw))
        if run_id == "run-2":
            answer["summary"].update(runId=run_id, spendUsd=.27)
        return answer

    method, path = TURN_LOOKUP
    monkeypatch.setattr(FakeGateway, "operations", lambda self, **_kw: [{"method": method, "path": path}], raising=False)
    monkeypatch.setattr(FakeGateway, "lookup_thread_turn", lookup, raising=False)
    monkeypatch.setattr(FakeGateway, "get_run", detail)
    monkeypatch.setattr(review_operation, "controller_state", lambda *_a, **_kw: "dead")
    delegate_custody._CUSTODY.clear()
    cold = h.make_ctx()

    def charges():
        return [row for row in usage_store.read_usage_records(h.drive) if row.get("run_id") == "run-2"]

    assert OFFER not in _call(cold)[0]
    assert lookups and all(call == wire for call in lookups) and not charges()
    assert delegate_custody.invocation_record(h.drive, token) == pending and len(h.engine.turns) == 2
    if collect == "miss":
        assert _participant(h)[1]["unresolved"] and not _rows(h.drive, delegate_custody.STARTED, token)
        return
    visible = True
    try:
        text, result = _call(cold, **({"continue_seats": choice} if collect.startswith("repeat-choice") else {}))
        assert result.status == "ok", text
        if live:
            bound = _participant(h)[1]
            assert (bound["status"], bound["delegated_run_id"]) == ("pending", "run-2") and not charges()
            assert bound["operation_id"] in _live_operations(), "the bound run has no worker to collect its reply"
            assert len(h.engine.turns) == 2
    finally:
        finish.set()
    # No follow-up command may collect the live answer for the observer.
    answered = _settled(h, "answered")
    assert (answered["operation_id"], answered["delegated_run_id"], answered["reply"]["prose"]) == (
        lost["operation_id"], "run-2", json.loads(CLEAN)["prose"])
    assert delegate_custody.invocation_record(h.drive, token)["run_id"] == "run-2"
    assert len(_rows(h.drive, delegate_custody.STARTED, token)) == 1
    [charge] = charges()
    assert (charge["attempt_id"], charge["cost_usd"], charge["cost_final"]) == (session_attempt_id("run-2"), .27, True)
    _call(h.make_ctx())
    _call(h.make_ctx(), continue_seats=choice)
    assert charges() == [charge] and len(h.engine.turns) == 2 and all(call == wire for call in lookups)


def test_a_participant_failed_before_its_ledger_seat_settled_is_not_offered_and_a_choice_decides_nothing(plan_session, monkeypatch):
    """A refused ledger revision can leave the participant stopped. That stop alone grants neither offer nor choice,
    while the ledger refuses it again. The free read that finds the ledger ready records the stop and offers it."""
    from ouroboros import delegate_custody, review_ledger
    from ouroboros.review_continuation import successor_operation_id
    from ouroboros.store import StoreBusy
    from ouroboros.tools import plan_ask

    h = plan_session
    ctx = h.make_ctx()
    delayed = []
    release, get_run = threading.Event(), FakeGateway.get_run

    def held_run(self, run_id, **kwargs):
        assert release.wait(20), "the test did not release the stopped outcome"
        return get_run(self, run_id, **kwargs)

    def write_refused(*args):
        delayed.append(args)
        raise StoreBusy("the ledger stop could not be written")

    with monkeypatch.context() as fault:
        fault.setattr(review_ledger, "revise_record", write_refused)
        fault.setattr(FakeGateway, "get_run", held_run)
        try:
            _write(ctx, ask=["s2"])
        finally:
            release.set()  # only the released-reply hook can now see the stop
        stopped = _settled(h, "failed")
        _eventually(_live_operations, lambda ops: not ops, "the worker with the refused ledger write to exit")
        assert len(delayed) == 1 and stopped["ledger_owed"] is True
        original = plan_record.load_plan_record(h.drive, "task-1")
        rid = original["asks"][0]["record_id"]
        before = load_record(h.drive, rid)
        assert before["rows"][0]["status"] == "pending"
        chosen = [{"seat_id": "s2", "operation_id": stopped["operation_id"]}]
        assert plan_ask.continuation_offers(ctx, h.drive, "task-1", original)["continuable_seats"] == []
        read, _ = _call(ctx)
        assert OFFER not in read and UNAVAILABLE not in read and len(delayed) == 2, read
        text, result = _call(ctx, continue_seats=chosen)
        assert result.code == "TOOL_ARG_ERROR" and "PLAN_CONTINUATION_REFUSED" in text and len(h.engine.turns) == 1, text
        successor = successor_operation_id(rid, "s2", stopped["operation_id"])
        token = delegate_custody.idempotency_key("review_continue_decision", rid, "s2", successor)
        assert delegate_custody.invocation_record(h.drive, token) is None and load_record(h.drive, rid) == before
        assert plan_record.load_plan_record(h.drive, "task-1") == original

    read, _ = _call(ctx)  # the free read repeats the original ledger write, not a request
    assert OFFER in read and _participant(h)[1] == {**stopped, "ledger_owed": False} and len(h.engine.turns) == 1, read
    text, result = _call(ctx, continue_seats=chosen)
    assert result.status == "ok", text
    assert _settled(h, "answered")["superseded_operation_ids"] == [stopped["operation_id"]] and len(h.engine.turns) == 2


def test_a_refused_start_its_ledger_could_not_take_is_recorded_by_the_next_read(plan_session, monkeypatch):
    """The engine definitely refuses the chosen turn while the ask's ledger record holds torn bytes. The seat reads as
    not sent and owes the ledger that fact; once the record reads again a free read records it and offers the stop."""
    from ouroboros import delegate_custody, review_ledger, review_substrate

    h = plan_session
    ctx = h.make_ctx()
    _write(ctx, ask=["s2"])
    stopped, _ = _offered(h, ctx)
    rid, whole = _participant(h)[0]["record_id"], []
    path = review_ledger.record_path(h.drive, rid)
    visible_refusal = []
    save = plan_record.patch_document

    def observe_plan_write(root, task_id, *args, **kwargs):
        saved = save(root, task_id, *args, **kwargs)
        [seat] = saved["plan_record"]["asks"][-1]["participants"]
        if seat["status"] == "not_dispatched":
            visible_refusal.append(seat.get("ledger_owed"))
        return saved

    def refused(*_args, **_kw):
        [decision] = load_record(h.drive, rid)["rows"][0]["continuations"]
        assert delegate_custody.emit(h.drive, delegate_custody.START_FAILED, {
            "run_id": "", "invocation_id": decision["invocation_id"], "task_id": "task-1", "reason": "fixture_refused",
            "definite": True, "surface": "plan_review", "slot_id": "s2"})
        whole.append(path.read_bytes())
        path.write_bytes(whole[0][:len(whole[0]) // 2])
        raise OSError("lost return")

    with monkeypatch.context() as fault:
        fault.setattr(review_substrate, "run_review_request", refused)
        fault.setattr(plan_record, "patch_document", observe_plan_write)
        text, result = _call(ctx, continue_seats=[{"seat_id": "s2", "operation_id": stopped["operation_id"]}])
    seat = _participant(h)[1]
    assert visible_refusal and all(visible_refusal)  # a crash after the first terminal write must leave the debt visible
    assert result.status == "ok" and "No reviewer started in ask" in text and OFFER not in text, text
    assert (seat["status"], seat["ledger_owed"]) == ("not_dispatched", True) and seat["operation_id"] != stopped["operation_id"]

    path.write_bytes(whole[0])
    assert load_record(h.drive, rid)["rows"][0]["status"] == "pending"
    text, _ = _call(ctx)
    row = load_record(h.drive, rid)["rows"][0]
    assert (row["status"], row["operation_id"]) == ("not_dispatched", seat["operation_id"]) and OFFER in text, text
    assert _participant(h)[1] == {**seat, "ledger_owed": False} and len(h.engine.turns) == 1


def test_a_stop_only_in_the_ledger_cannot_be_selected_even_with_a_stopped_neighbor(plan_session, monkeypatch):
    """With the worker gone after StoreBusy, only the fully stopped neighbor is offered. Neither a direct nor
    a mixed choice records a decision or START until the Plan participant's stop is actually collected."""
    from ouroboros import delegate_custody
    from ouroboros.review_continuation import successor_operation_id
    from ouroboros.store import StoreBusy
    from ouroboros.tools import plan_ask

    h = plan_session
    ctx = h.make_ctx()
    _write(ctx)
    h.state["slots"].append(replace(h.state["slots"][0], slot_id="s3", subagent_id="s3"))
    h.engine.fates["run-2"] = "stop"
    reached, release = threading.Event(), threading.Event()
    get_run, update = FakeGateway.get_run, plan_record.update_participant

    def held_run(self, run_id, **kwargs):
        assert release.wait(20), "the test did not release the two stopped outcomes"
        return get_run(self, run_id, **kwargs)

    def refused(root, task_id, **kwargs):
        if kwargs["seat_id"] == "s3" and kwargs["facts"].get("status") == "failed":
            reached.set()
            raise StoreBusy("the s3 participant's stop could not be written")
        return update(root, task_id, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(FakeGateway, "get_run", held_run)
        fault.setattr(plan_record, "update_participant", refused)
        try:
            _, first = _call(ctx, ask=["s2", "s3"])
        finally:
            release.set()
        assert reached.wait(20)
        _eventually(_live_operations, lambda ops: not ops, "both stopped review workers to exit")

    rid = first.meta["plan_ask_record"]
    original = plan_record.load_plan_record(h.drive, "task-1")
    before = load_record(h.drive, rid)
    s2, s3 = original["asks"][0]["participants"]
    assert (s2["status"], s3["status"]) == ("failed", "pending")
    assert [(row["status"], row["operation_id"]) for row in before["rows"]] == [
        ("error", s2["operation_id"]), ("error", s3["operation_id"])]
    assert len(h.engine.turns) == 2
    offers = plan_ask.continuation_offers(ctx, h.drive, "task-1", original)
    assert [row["seat_id"] for row in offers["continuable_seats"]] == ["s2"] and not offers["continuation_unavailable"]
    neighbor, lagging = [{"seat_id": p["seat_id"], "operation_id": p["operation_id"]} for p in (s2, s3)]
    tokens = [delegate_custody.idempotency_key("review_continue_decision", rid, p["seat_id"],
                                              successor_operation_id(rid, p["seat_id"], p["operation_id"]))
              for p in (s2, s3)]
    for choices in ([lagging], [neighbor, lagging]):
        text, result = _call(ctx, continue_seats=choices)  # first choices, before the free collecting read
        assert result.code == "TOOL_ARG_ERROR" and text.startswith("ERROR: PLAN_CONTINUATION_REFUSED: "), text
        payload, _ = json.JSONDecoder().raw_decode(text.removeprefix("ERROR: PLAN_CONTINUATION_REFUSED: "))
        assert payload["reason"] == "not_continuable" and not payload.get("recorded")
        assert [offer["seat_id"] for offer in payload["continuable_seats"]] == ["s2"] and not payload.get("continuation_unavailable")
        assert plan_record.load_plan_record(h.drive, "task-1") == original and load_record(h.drive, rid) == before
        assert all(delegate_custody.invocation_record(h.drive, token) is None for token in tokens) and len(h.engine.turns) == 2

    text, _ = _call(ctx)
    assert {row["seat_id"] for row in json.loads(text.split(OFFER)[1].splitlines()[0])} == {"s2", "s3"}
    assert len(h.engine.turns) == 2
    text, result = _call(ctx, continue_seats=[lagging])
    assert result.status == "ok", text
    _eventually(_live_operations, lambda ops: not ops, "the one continued worker to exit")
    after = load_record(h.drive, rid)
    assert len(h.engine.turns) == 3 and after["rows"][0] == before["rows"][0]
    assert after["rows"][1]["status"] == "responded" and len(after["rows"][1]["continuations"]) == 1
    assert delegate_custody.invocation_record(h.drive, tokens[1])["state"] == "started"
    text, result = _call(ctx, continue_seats=[lagging])
    assert result.status == "ok" and len(h.engine.turns) == 3, text


def test_plan_read_names_a_roster_gap_when_the_stops_are_for_different_operations(plan_session):
    from ouroboros import review_ledger

    h, ctx = plan_session, plan_session.make_ctx()
    _write(ctx, ask=["s2"])
    stopped, [offered] = _offered(h, ctx)
    _eventually(_live_operations, lambda ops: not ops, "the worker with the recorded stop to exit")
    ask, _ = _participant(h)
    assert offered["operation_id"] == stopped["operation_id"]

    def different_stop(record):
        record["rows"][0]["operation_id"] = "op-other-stop"
        return record

    rid = ask["record_id"]
    review_ledger.revise_record(h.drive, rid, different_stop)
    before = load_record(h.drive, rid)
    text, result = _call(ctx)
    assert result.status == "ok" and OFFER not in text and UNAVAILABLE in text, text
    [gap] = json.loads(text.split(UNAVAILABLE, 1)[1].splitlines()[0])
    assert (gap["ask_id"], gap["seat_id"], gap["operation_id"], gap["reason"]) == (
        ask["ask_id"], "s2", "op-other-stop", "roster_unavailable")
    assert len(h.engine.turns) == 1 and load_record(h.drive, rid) == before and _participant(h)[0] == ask


def test_a_choice_made_while_the_stopped_worker_still_publishes_waits_for_it_then_sends_one_turn(plan_session, monkeypatch):
    """The stopped seat's reply has landed while its worker still holds custody's live entry, under the attempt key its
    successor shares. The choice waits for that publication to end, then decides and sends one turn; custody never
    meets it as a second operation to refuse as lost (``Exact review custody is unavailable``)."""
    from ouroboros import review_continuation

    h = plan_session
    ctx = h.make_ctx()
    held, release = _hold_the_stopped_worker(monkeypatch)
    waiting, wait = threading.Event(), review_continuation._await_publication
    monkeypatch.setattr(review_continuation, "_await_publication", lambda *args: (waiting.set(), wait(*args))[1])
    outcome = {}
    choice = threading.Thread(target=lambda: outcome.update(zip(("text", "result"), _call(ctx, continue_seats=[
        {"seat_id": "s2", "operation_id": stopped["operation_id"]}]))), daemon=True)
    try:
        _write(ctx, ask=["s2"])
        assert held.wait(60), "the stopped worker never published its reply"
        ask, stopped = _participant(h)
        assert stopped["status"] == "failed" and stopped["operation_id"] in _live_operations()
        choice.start()
        _eventually(lambda: waiting.is_set() or not choice.is_alive(), bool, "the choice meeting the publishing worker")
        now = _participant(h)[1]  # nothing decided while that worker publishes
        assert now == stopped, {key: now.get(key) for key in ("operation_id", "status", "operation_state", "error")}
        assert waiting.is_set() and choice.is_alive() and len(h.engine.turns) == 1  # it waits; nothing was sent
    finally:
        release.set()
        if choice.ident is not None:
            choice.join(60)
    assert outcome["result"].status == "ok", outcome["text"]
    answered = _settled(h, "answered")
    assert answered["superseded_operation_ids"] == [stopped["operation_id"]] and not answered.get("unresolved")
    assert [turn[0] for turn in h.engine.turns] == ["thread-1", "thread-1"]  # one successor turn of that thread
    seat = _eventually(lambda: load_record(h.drive, ask["record_id"])["rows"][0],
                       lambda row: row["status"] == "responded", "the ledger seat settling")
    assert seat["operation_id"] == answered["operation_id"] and seat["continuations"][0]["invocation_id"] == h.engine.turns[1][2]


def test_the_owners_pause_ends_a_choice_waiting_on_a_publishing_worker_at_zero_and_after_resume_it_continues(
        plan_session, monkeypatch):
    """The wait has no bound of its own: Pause (like Stop or the end of the original window) ends it, nothing
    decided or sent, and the publishing worker keeps its entry; after Resume the same choice sends one turn."""
    from ouroboros import owner_pause, review_continuation, review_pause

    h = plan_session
    ctx = h.make_ctx()
    monkeypatch.setattr(review_pause, "DETACH_POLL_SEC", 0.05)  # the drain slice the wait rereads its fences in
    held, release = _hold_the_stopped_worker(monkeypatch)
    waiting, wait = threading.Event(), review_continuation._await_publication
    monkeypatch.setattr(review_continuation, "_await_publication", lambda *args: (waiting.set(), wait(*args))[1])
    outcome = {}
    choice = threading.Thread(target=lambda: outcome.update(zip(("text", "result"), _call(ctx, continue_seats=[
        {"seat_id": "s2", "operation_id": stopped["operation_id"]}]))), daemon=True)
    try:
        _write(ctx, ask=["s2"])
        assert held.wait(60), "the stopped worker never published its reply"
        ask, stopped = _participant(h)
        choice.start()
        _eventually(waiting.is_set, bool, "the choice waiting on the publishing worker")
        owner_pause.install_fence(h.drive, "task-1", request_id="pause-while-it-publishes")
        choice.join(30)
        assert not choice.is_alive() and outcome["result"].code == "TOOL_ARG_ERROR", outcome.get("text")
        assert "stopped_or_paused" in outcome["text"], outcome["text"]
        assert _participant(h)[1] == stopped and len(h.engine.turns) == 1  # nothing decided, nothing sent
        assert stopped["operation_id"] in _live_operations()  # the publishing worker keeps its own entry
    finally:
        release.set()
        owner_pause.release_fence(h.drive, "task-1", reason="owner_resume")
    _eventually(lambda: stopped["operation_id"] not in _live_operations(), bool, "the stopped worker finishing")
    text, result = _call(ctx, continue_seats=[{"seat_id": "s2", "operation_id": stopped["operation_id"]}])
    assert result.status == "ok", text
    assert _settled(h, "answered")["superseded_operation_ids"] == [stopped["operation_id"]] and len(h.engine.turns) == 2


def test_a_plan_choice_whose_reopen_failed_after_its_start_is_not_first_sent_after_its_window(plan_session, monkeypatch):
    """START recorded, participant never reopened, so nothing went out. Past the original window the repeat sends no
    turn, settles the seat unsent and says so; the reply it would promise can never arrive. The unsent refusal names
    its ask, so a quota Continue reads that ask's record at the finish: neither the refusal nor its repeat holds it."""
    from ouroboros import deadline_utils, delegate_custody
    from ouroboros.deadline_utils import parse_deadline_ts
    from ouroboros.review_continuation import WINDOW_SPENT

    monkeypatch.setenv("OUROBOROS_REVIEW_MODEL_TIMEOUT_SEC", "600")
    h = plan_session
    ctx = h.make_ctx()
    _write(ctx, ask=["s2"])
    stopped, _offers = _offered(h, ctx)
    chosen = [{"seat_id": "s2", "operation_id": stopped["operation_id"]}]
    reopen = plan_record.reopen_participant
    monkeypatch.setattr(plan_record, "reopen_participant", lambda *_a, **_k: (_ for _ in ()).throw(
        OSError("process ended before the reopen")))
    text, result = _call(ctx, continue_seats=chosen)
    rows, record = [_trace_row(text, result)], (h.drive, "task-1")
    monkeypatch.setattr(plan_record, "reopen_participant", reopen)
    ask, participant = _participant(h)
    decision = load_record(h.drive, ask["record_id"])["rows"][0]["continuations"][0]
    assert result.code == "TOOL_ERROR" and "PLAN_CONTINUATION_UNSENT" in text, text
    assert delegate_custody.invocation_record(h.drive, decision["invocation_id"]) and len(h.engine.turns) == 1
    assert participant["operation_id"] == stopped["operation_id"] and decision["window_end"]
    assert {key: result.meta.get(key) for key in ("plan_ask_id", "plan_ask_record", "operation_outcome")} == {
        "plan_ask_id": ask["ask_id"], "plan_ask_record": ask["record_id"], "operation_outcome": "unknown"}
    assert _quota_continues(rows, record) and not _quota_continues(rows)  # only that ask's record proves it

    later = parse_deadline_ts(decision["window_end"]) + timedelta(seconds=5)
    monkeypatch.setattr(deadline_utils, "utc_now", lambda: later)
    text, result = _call(ctx, continue_seats=chosen)
    rows.append(_trace_row(text, result))
    assert _quota_continues(rows[1:], record) and _quota_continues(rows, record), rows
    seat = load_record(h.drive, ask["record_id"])["rows"][0]
    assert len(h.engine.turns) == 1, h.engine.turns[1:]
    assert (seat["status"], seat["failure_code"]) == ("not_dispatched", WINDOW_SPENT), seat
    assert result.status == "ok" and "Continued in ask" not in text and "original review window" in text, text
    now = _participant(h)[1]  # the participant names what the ledger seat names; its stopped facts are history
    assert (now["operation_id"], now["status"], now["failure_code"]) == (decision["operation_id"], "not_dispatched", WINDOW_SPENT)
    assert now["cost"] == seat["usd"] == 0.0 and now["cost_kind"] == "measured"
    assert now["prior_operations"][-1]["operation_id"] == stopped["operation_id"] and not now.get("pending_invocation_id")
    assert delegate_custody.invocation_record(h.drive, decision["invocation_id"])["state"] == "failed_definite"


def test_a_plan_choice_whose_reopen_landed_before_the_call_failed_keeps_quota_continue_closed(plan_session, monkeypatch):
    """The reopen lands, then the call fails: the refusal is the same unsent one, but its participant now carries the
    successor toward a send. That ask's record shows it awaiting dispatch, so the refusal opens no quota Continue (a
    choice of several seats can fail after carrying any of them)."""
    h = plan_session
    ctx = h.make_ctx()
    _write(ctx, ask=["s2"])
    stopped, _offers = _offered(h, ctx)
    reopen = plan_record.reopen_participant

    def landed_then_failed(*args, **kwargs):
        reopen(*args, **kwargs)
        raise OSError("process ended after the reopen")

    monkeypatch.setattr(plan_record, "reopen_participant", landed_then_failed)
    text, result = _call(ctx, continue_seats=[{"seat_id": "s2", "operation_id": stopped["operation_id"]}])
    monkeypatch.setattr(plan_record, "reopen_participant", reopen)
    carried = _participant(h)[1]
    assert result.code == "TOOL_ERROR" and "PLAN_CONTINUATION_UNSENT" in text and len(h.engine.turns) == 1, text
    assert carried["operation_id"] != stopped["operation_id"] and plan_record.awaits_dispatch(carried), carried
    assert result.meta["operation_outcome"] == "unknown"
    assert not _quota_continues([_trace_row(text, result)], (h.drive, "task-1"))


def test_a_plan_choice_at_a_reached_budget_fence_sends_no_turn_and_with_room_it_continues(plan_session, monkeypatch):
    """The ordinary ask rides ``review_wave_budget_gate`` before dispatch; a continued participant's turn is new
    generation too. Known spend at the task's fence (no Pause anywhere): refused at $0, no turn, nothing decided."""
    from ouroboros import usage_accounting as ua

    h = plan_session
    ctx = h.make_ctx()
    _write(ctx, ask=["s2"])
    stopped, _offers = _offered(h, ctx)
    chosen = [{"seat_id": "s2", "operation_id": stopped["operation_id"]}]
    monkeypatch.setattr(ua, "_reservation_cost", lambda request: 0.5)  # the price catalog only

    def scope(fence):
        return ua.UsageScope(drive_root=h.drive, task_id="task-1", root_task_id="task-1", root_limit_usd=fence)
    with ua.usage_scope(scope(2.0)):
        row = ua.reserve_attempt(ua.AttemptRequest(model="fake-small", provider="test", source="main"))
        ua.mark_dispatched(row)
        ua.settle_attempt(row, {"prompt_tokens": 1, "completion_tokens": 1}, cost_usd=2.0, cost_final=True)
    ask, _ = _participant(h)
    before = load_record(h.drive, ask["record_id"])
    with ua.usage_scope(scope(2.0)):
        text, result = _call(ctx, continue_seats=chosen)
    assert result.code == "TOOL_ARG_ERROR" and "budget_insufficient" in text and len(h.engine.turns) == 1, text
    assert load_record(h.drive, ask["record_id"]) == before and _participant(h)[1]["operation_id"] == stopped["operation_id"]
    with ua.usage_scope(scope(20.0)):
        text, result = _call(ctx, continue_seats=chosen)
    assert result.status == "ok", text
    assert _settled(h, "answered")["superseded_operation_ids"] == [stopped["operation_id"]] and len(h.engine.turns) == 2


@pytest.mark.parametrize("after_issue", [
    "deny-before-create", "deny-empty-before-create", "expire-during-trust", "budget-during-trust",
    "accept-with-lost-replies", "create-not-received", "accept-live",
])
def test_a_full_plan_choice_checks_scope_at_claim_create_and_rejoins_without_reading_trust(plan_session, monkeypatch, after_issue):
    import httpx

    from ouroboros import claudexor_daemon, delegate_custody, delegate_invocation as inv, execution_domain
    from ouroboros import review_session_custody, usage_accounting, usage_store
    from ouroboros.delegate_custody_usage import session_attempt_id
    from ouroboros.review_thread_continuity import thread_turn_request
    from ouroboros.reviewer_slot_config import reviewer_slot_last_executions
    from tests._delegated_transport_shared import _rows

    h = plan_session
    denied_tier = {"deny-before-create": "standard", "deny-empty-before-create": ""}.get(after_issue)
    slot = replace(h.state["slots"][0], session_access="full")
    if denied_tier is not None:
        monkeypatch.setattr("ouroboros.reviewer_slot_config._last_execution_path", lambda: h.drive / "last.json")
        slot = replace(slot, processing_preference="economy",
                       row_processing={"processing_preference": denied_tier} if denied_tier else {})
    h.state["slots"] = [slot]

    class ScopedPlanEngine(ClaimEngine):
        denied = False
        thread = None

        def __call__(self, request):
            path, method = request.url.path, request.method
            if path == "/v2/handshake":
                answer = super().__call__(request).json()
                return httpx.Response(200, json={**answer, "engine": {"version": "6.8.0"}})
            if path == "/v2/agent-capabilities":
                return httpx.Response(200, json={"harnesses": [{"id": "fake-review", "enabled": True, "status": "ok",
                    "processingPreferences": ["standard"],
                    "accessProfilesSupported": ["readonly", "workspace_write", "full"]}]})
            if path == "/v2/harnesses":
                return httpx.Response(200, json={"harnesses": [{"id": "fake-review", "manifest": {
                    "capabilities": {"json_schema_output": True}}}]})
            if path == "/v2/threads":
                assert method == "POST" and self.thread is None
                made = json.loads(request.content)
                self.thread = {"id": "thread-1", "repoRoot": made["scope"]["root"],
                               "workspaceMode": made["workspace"], "workspaceRoot": made["workspaceRoot"]}
                return httpx.Response(200, json=self.thread)
            if path == "/v2/threads/thread-1":
                assert method == "GET"
                turns = [{"id": "turn-1", "runId": row["run"]} for row in self.commands.values()]
                return httpx.Response(200, json={"id": "thread-1", "thread": self.thread, "turns": turns})
            if path == "/v2/trust":
                assert method == "GET"
                trust.append((request.url.params["repoRoot"], self.denied))
                if token:
                    pending = delegate_custody.invocation_record(h.drive, token)
                    if self.denied or after_issue in {"expire-during-trust", "budget-during-trust"}:
                        assert pending[inv.CLAIM] is not None
                    if after_issue == "expire-during-trust":
                        assert pending["generation_end_at"] and "creditApproval" not in pending["request"]
                        clock_crossed.set()  # the end crosses during this successful, creating-egress scope read
                    if after_issue == "budget-during-trust":
                        assert "creditApproval" not in pending["request"]
                        usage_accounting.record_subscription_session(
                            "sibling-settled-during-trust", drive_root=h.drive, route="claudexor:some-route",
                            task_id="sibling", root_task_id="task-1", spend_usd=2.0)
                return httpx.Response(200, json={"entries": [{"repoRoot": request.url.params["repoRoot"],
                    "path": "fixture.yaml", "source": "file" if self.denied else "default",
                    "allowFullAccess": False, "accessDefault": "workspace_write"}]})
            return super().__call__(request)

        def _detail(self, job):
            detail = super()._detail(job)
            if job == "job-1":
                detail["summary"]["resumable"] = RESUMABLE
            return detail

    trust = []
    token = ""
    clock_crossed = threading.Event()
    window = review_session_custody._refuse_past

    def check_window(end):
        # Keep the production comparison; simulate the window reaching this clock without pausing a real thread.
        window(time.monotonic() if end is not None and clock_crossed.is_set() else end)

    monkeypatch.setattr(review_session_custody, "_refuse_past", check_window)
    engine = ScopedPlanEngine(h.drive)
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda **_kw: engine.gateway())
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_kw: engine.gateway())
    monkeypatch.setattr(execution_domain, "seat_gateway", lambda *_a, **_kw: ({}, engine.gateway()))

    def stopped_turn(key, body):
        job = engine.accept(key, body, state="failed", failure={"code": "vendor_limit", "safeMessage": "Window spent"})
        engine.pending[key]["job"] = job
        return httpx.Response(200, json={**engine._handle(job, threadId="thread-1", turnId="turn-1"), "storeId": engine.store})

    engine.before_create_reply = stopped_turn
    ctx = h.make_ctx(active_workspace=False)
    ctx.task_metadata["resource_intent"] = {"kind": "explicit_none"}
    if after_issue == "expire-during-trust":
        monkeypatch.setenv("OUROBOROS_REVIEW_MODEL_TIMEOUT_SEC", "600")
    _write(ctx, ask=["s2"])
    stopped, _ = _offered(h, ctx)
    ask, _ = _participant(h)
    root = engine.thread["repoRoot"]
    assert engine.thread["workspaceMode"] == "delegated" and trust == [(root, False)] * 2
    choice = [{"seat_id": "s2", "operation_id": stopped["operation_id"]}]

    def issue(key):
        nonlocal token
        token = key
        assert delegate_custody.invocation_record(h.drive, key)["handoff"] == inv.HANDOFF_ENTERED
        engine.denied = denied_tier is not None

    def lose_reply(key, body):
        if after_issue != "create-not-received":
            job = engine.accept(key, body, state="running" if after_issue == "accept-live" else "succeeded")
            engine.commands[job]["text"] = CLEAN
            engine.pending[key]["job"] = job
        engine.denied = True  # settlement is independent of the scope for a new create
        raise httpx.ReadTimeout("the claimed create reply was lost")

    engine.after_issue, engine.before_create_reply = issue, lose_reply
    if denied_tier is None:
        engine.settle_result = (503, {})
    scope = usage_accounting.UsageScope(drive_root=h.drive, task_id="task-1", root_task_id="task-1", root_limit_usd=1.0)
    with usage_accounting.usage_scope(scope) if after_issue == "budget-during-trust" else nullcontext():
        text, result = _call(ctx, continue_seats=choice)
        assert result.status == "ok", text
        [decision] = load_record(h.drive, ask["record_id"])["rows"][0]["continuations"]
        _eventually(_live_operations, lambda ops: decision["operation_id"] not in ops, "Plan's claimed sender returning")
    assert token == decision["invocation_id"]
    start = delegate_custody.invocation_record(h.drive, token)
    assert start["handoff"] == inv.HANDOFF_ENTERED and start[inv.CLAIM]["thread_id"] == "thread-1"
    assert not _participant(h)[1].get("held_before_send")

    if after_issue == "expire-during-trust":
        assert clock_crossed.is_set() and trust == [(root, False)] * 4
        assert start["state"] == "pending" and start[inv.CLAIM_RETURNED] is True
        assert _participant(h)[1]["failure_code"] == "provider_outcome_unknown"
        assert "original review window ended" in _participant(h)[1]["error"]
        assert len(engine.creates) == len(engine.commands) == 1 and not engine.settle_requests
        assert not _rows(h.drive, delegate_custody.STARTED, token)
        assert not [row for row in usage_store.read_usage_records(h.drive) if row.get("run_id") == "run-2"]
        return

    if after_issue == "budget-during-trust":
        assert trust == [(root, False)] * 4
        assert start["state"] == "pending" and start[inv.CLAIM_RETURNED] is True
        assert "known spend has reached" in _participant(h)[1]["error"]
        assert len(engine.creates) == len(engine.commands) == 1 and not engine.settle_requests
        assert not _rows(h.drive, delegate_custody.STARTED, token)
        return

    assert engine.settle_requests == [(token, None)]
    if denied_tier is not None:
        assert start["state"] == "failed_definite" and start[inv.RECEIPT]["status"] == "refused"
        assert start[inv.CLAIM_FAILURE] == {"code": "trust_full_access_required"}
        assert start["request"].get("processingPreference") == (denied_tier or None)
        last = reviewer_slot_last_executions()["s2"]
        assert last["failure_code"] == "trust_full_access_required"  # the successor, not the stopped run
        assert last["requested"]["processing_preference"] == start["processing"]["requested"] == denied_tier
        assert last["effective"] == {"route": "", "model": ""}
        assert (last["cost_kind"], last["cost_usd"]) == ("unknown", None)
        assert len(engine.creates) == len(engine.commands) == 1
        assert trust == [(root, False)] * 3 + [(root, True)]
    else:
        operation = decision["operation_id"]
        unknown = _participant(h)[1]
        assert start["state"] == "pending" and start[inv.CLAIM_RETURNED] is True
        assert (unknown["operation_id"], unknown["pending_invocation_id"], unknown["status"]) == (
            operation, token, "pending")
        assert unknown["unresolved"] and not unknown.get("delegated_run_id")
        assert engine.creates[1:] == [(token, engine.store, thread_turn_request(start["request"]))]

        def charges():
            return [row for row in usage_store.read_usage_records(h.drive) if row.get("run_id") == "run-2"]

        assert not charges()
        before_reads = len(engine.settle_requests)
        if after_issue != "accept-with-lost-replies":
            engine.settle_result = None
        text, result = _call(ctx)
        assert result.status == "ok", text
        passive = engine.settle_requests[before_reads:]
        assert passive and all(read == (token, True) for read in passive)

        if after_issue == "accept-live":
            bound = _participant(h)[1]
            assert (bound["operation_id"], bound["status"], bound["operation_state"], bound["delegated_run_id"]) == (
                operation, "pending", "in_flight", "run-2")
            assert not bound.get("unresolved") and not bound.get("failure_code") and not charges()
            assert delegate_custody.invocation_record(h.drive, token)["run_id"] == "run-2"
            assert len(_rows(h.drive, delegate_custody.STARTED, token)) == 1
            engine.bind_run("job-2", "succeeded")
            text, result = _call(ctx)
        else:
            assert not engine.pending[token]["sealed"]
            assert delegate_custody.invocation_record(h.drive, token) == start
            assert _participant(h)[1]["unresolved"] and not charges()
            engine.settle_result = None
            before_reads = len(engine.settle_requests)
            text, result = _call(ctx, continue_seats=choice)
            assert (token, None) in engine.settle_requests[before_reads:]
        assert result.status == "ok", text

        if after_issue == "create-not-received":
            closed = _settled(h, "failed")
            assert closed["operation_id"] == operation and not closed.get("unresolved")
            assert closed["failure_details"]["claim_resolution"]["status"] == "refused" and closed["cost"] is None
            settled_start = delegate_custody.invocation_record(h.drive, token)
            assert settled_start["state"] == "failed_definite" and settled_start[inv.RECEIPT]["status"] == "refused"
            assert engine.pending[token]["sealed"] and len(engine.commands) == 1
            assert not charges() and not _rows(h.drive, delegate_custody.STARTED, token)
            assert "No reviewer started" in text and "Continued in ask" not in text
        else:
            answered = _settled(h, "answered")
            assert (answered["operation_id"], answered["delegated_run_id"]) == (operation, "run-2")
            assert answered["reply"]["prose"] == json.loads(CLEAN)["prose"]
            assert delegate_custody.invocation_record(h.drive, token)["run_id"] == "run-2"
            assert len(_rows(h.drive, delegate_custody.STARTED, token)) == 1
            [charge] = charges()
            assert (charge["attempt_id"], charge["cost_usd"], charge["cost_final"]) == (
                session_attempt_id("run-2"), 0.25, True)
            _, reread = _call(ctx)
            assert reread.status == "ok" and _participant(h)[1] == answered and charges() == [charge]
            assert len(engine.commands) == 2

        assert len(engine.creates) == 2 and trust == [(root, False)] * 4
        [kept] = load_record(h.drive, ask["record_id"])["rows"][0]["continuations"]
        assert kept["invocation_id"] == token
    assert not engine.lookups and not engine.cancels


@pytest.mark.parametrize("last", ["refusal", "barrier", "unknown", "lost-response", "lookup", "outcome-read-eio",
                                 "outcome-read-eio-before-publication", "credit-lookup"])
def test_a_full_plan_choice_held_by_a_trust_denial_stays_pending_through_a_read_and_is_sent_once_when_allowed(
        plan_session, monkeypatch, last):
    """claudexor#772: a full seat on the task's own drive, a folder this installation made, so its trust is only read.
    A denial written since holds its successor's first turn unsent under its key. Its worker reads only after the
    dispatch barrier took its row: its typed refusal lands after that row (``refusal``), or the stale row lands after
    the whole refusal (``barrier``). A plain read after that worker exited, by a process that did not make the choice,
    rewrites neither the participant, its ledger nor its START even if a second START read would be busy. The worker
    itself also faces contention on its next START read immediately after the denial. Neither order announces
    completion. A cold reader's I/O error leaves the saved refusal intact, even when Plan did not take it. Once allowed,
    the same choice sends the same turn once and announces the real
    outcome: an answer, an entered handoff without a run ID (queued response or socket loss), or a run found later by
    the exact invocation's lookup. A live run found that way still owes its reply, without another completion frame.
    The credit variant uses two grant revisions, loses the creating response, and books the first accepted read once."""
    from ouroboros import claudexor_daemon, delegate_custody, delegate_invocation, observability, review_custody, review_operation, review_substrate
    from ouroboros.delegate_accepted import TURN_LOOKUP
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.owner_mailbox import drain_owner_entries
    from ouroboros.review_thread_continuity import thread_turn_request
    from ouroboros.store import StoreBusy

    h = plan_session
    monkeypatch.setitem(FakeGateway.catalog_entry, "accessProfilesSupported", ["readonly", "workspace_write", "full"])
    h.state["slots"] = [replace(h.state["slots"][0], session_access="full")]
    trust, denied, original = [], [], FakeGateway.__init__
    released, waited, refused, dispatch = threading.Event(), [], [], review_substrate.run_review_request
    finish_turn = threading.Event()
    polling_accepted = threading.Event()
    get_run = FakeGateway.get_run
    lookups, visible, running = [], False, True
    denial_read = threading.local()
    read_start = delegate_custody.invocation_record
    credit_case = last == "credit-lookup"
    grant = {"client": "ouroboros-credit-fixture", "revisions": ["initial-grant"]}
    grant_reads, first_plan_published, paid_allowed = [], threading.Event(), True
    first_turn = FakeGateway.start_thread_turn

    if credit_case:
        from copy import deepcopy
        from ouroboros import claudexor_credit_dispatch, usage_store
        from ouroboros.delegate_custody_usage import session_attempt_id

        h.state["slots"] = [replace(h.state["slots"][0], model="codex=fake-small", session_target="codex=fake-small")]
        monkeypatch.setitem(FakeGateway.catalog_entry, "id", "codex")
        monkeypatch.setattr(FakeGateway, "engine_ref", None, raising=False)
        monkeypatch.setattr(FakeGateway, "store_identity", "plan-store", raising=False)
        monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda **_kw: FakeGateway())
        monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_kw: FakeGateway())

        def approval(_gateway, harness_id, *_args, **_kwargs):
            assert harness_id == "codex"
            if threading.current_thread().name == "ouroboros-review-plan_review-s2":
                assert first_plan_published.wait(30), "the first Plan barrier did not publish"
            grant_reads.append(deepcopy(grant))
            return deepcopy(grant)

        monkeypatch.setattr(claudexor_credit_dispatch, "approval_for_send", approval)
        monkeypatch.setattr(claudexor_credit_dispatch, "paid_dispatch_allowed", lambda *_a, **_kw: paid_allowed)

        def first_with_store(self, thread, request, *, idempotency_key):
            return {**first_turn(self, thread, request, idempotency_key=idempotency_key), "storeId": "plan-store"}

        monkeypatch.setattr(FakeGateway, "start_thread_turn", first_with_store)

    def source_naming(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self.engine_version, self.trust_source_named = "5.1.0", True  # its trust answer names its source

    def read_trust(self, root, temporary=False):
        trust.append((str(root), temporary))
        if denied:
            waited.append(released.wait(30))  # the held worker reads once the test has fixed which row lands last
            denial_read.busy = True  # contended only on this worker, only after it had the verified START
            raise ClaudexorUnavailable("trust_full_access_required", "denied since the seat began", status_code=403)
        return {"repoRoot": str(root), "allowFullAccess": False, "source": "default"}

    def contend_after_denial(root, invocation_id, **kwargs):
        if getattr(denial_read, "busy", False):
            denial_read.busy = False
            raise StoreBusy("the START store became busy at the trust refusal", reason="contention")
        return read_start(root, invocation_id, **kwargs)

    def stale_barrier(*args, **kwargs):  # the row taken at the barrier, returned only after its refusing worker ended
        result = dispatch(*args, **kwargs)
        if denied and last == "barrier" and not refused:
            released.set()
            operation = _participant(h)[1]["operation_id"]
            refused.append(_eventually(lambda: (operation in _live_operations(), _participant(h)[1]),
                                       lambda seen: not seen[0] and seen[1].get("failure_code"), "the refusal landing")[1])
        return result

    def records():  # the held turn's participant, its ask's ledger record and its START
        return _participant(h)[1], load_record(h.drive, ask["record_id"]), delegate_custody.invocation_record(h.drive, token)

    def successor_frames():
        return [row for row in drain_owner_entries(h.drive, "task-1", set(), 1, include_acknowledged=True)
                if str(row.get("msg_id") or "").startswith(f"plan-complete:task-1:{ask['ask_id']}:{ask['record_id']}:")]

    def hold_answer(self, run_id, **kwargs):
        if run_id == "run-2":
            assert finish_turn.wait(30), "the retry was not released"
            if last == "lookup" and running:
                polling_accepted.set()
                return _terminal_detail("", state="running")
        return get_run(self, run_id, **kwargs)

    def post_without_run_id(self, thread, request, *, idempotency_key):
        assert finish_turn.wait(30), "the retry was not released"
        if credit_case:
            assert first_turn(self, thread, request, idempotency_key=idempotency_key)["runId"] == "run-2"
        else:
            h.engine.turns.append((thread, dict(request), idempotency_key))
        if last != "unknown":
            raise ClaudexorUnavailable("daemon_unreachable", "lost response after entering the POST")
        return {"state": "queued"}

    def lookup_turn(self, thread, request, *, idempotency_key):
        lookups.append((thread, dict(request), idempotency_key))
        if not visible:
            return {"status": "not_found", "storeId": "plan-store"}
        h.engine.keys[idempotency_key] = "run-2"
        return {"status": "found", "storeId": "plan-store",
                "handle": {"jobId": "run-2", "runId": "run-2", "threadId": thread, "state": "running"}}

    def thread_record(self, thread_id):  # the engine's record keeps what the thread was made with
        made = h.engine.threads[0]
        return {"id": thread_id, "turns": [{"id": f"turn-{run}", "runId": run} for run in h.engine.keys.values()],
                "thread": {"id": thread_id, "repoRoot": made["scope"]["root"], "workspaceMode": made["workspace"],
                           "workspaceRoot": made.get("workspaceRoot")}}

    def own_drive():  # no workspace or room folder: the plan's folder is the task's own drive
        made = h.make_ctx(active_workspace=False)
        made.task_metadata["resource_intent"] = {"kind": "explicit_none"}
        return made

    def kept():
        seat = _participant(h)[1]
        return (seat["status"], seat["operation_id"], seat.get("pending_invocation_id"), bool(seat.get("unresolved")),
                seat.get("operation_state") in {"in_flight", "pending_dispatch"})

    monkeypatch.setattr(FakeGateway, "__init__", source_naming)
    monkeypatch.setattr(FakeGateway, "ensure_full_access", read_trust, raising=False)
    monkeypatch.setattr(FakeGateway, "get_thread", thread_record, raising=False)
    ctx = own_drive()
    try:
        _write(ctx, ask=["s2"])
    finally:
        first_plan_published.set()
    stopped, _offers = _offered(h, ctx)
    ask, _ = _participant(h)
    root = h.engine.threads[0]["scope"]["root"]
    assert h.engine.threads[0]["workspace"] == "delegated" and trust == [(root, True)]  # read, never granted
    chosen = [{"seat_id": "s2", "operation_id": stopped["operation_id"]}]
    if credit_case:
        assert h.engine.turns[0][1]["creditApproval"] == grant
        grant = {**grant, "revisions": ["successor-grant"]}
        method, path = TURN_LOOKUP
        monkeypatch.setattr(FakeGateway, "operations", lambda self, **_kw: [{"method": method, "path": path}], raising=False)
        monkeypatch.setattr(FakeGateway, "lookup_thread_turn", lookup_turn, raising=False)
    monkeypatch.setattr(review_substrate, "run_review_request", stale_barrier)
    unlinked = last in {"outcome-read-eio-before-publication", "credit-lookup"}
    update = plan_record.update_participant
    missed = []

    def refuse_publication(*args, seat_id, facts, **kwargs):
        if seat_id == "s2" and facts.get("held_before_send"):
            missed.append(facts["operation_id"])
            raise StoreBusy("Plan write unavailable after retaining the refusal", reason="contention")
        return update(*args, seat_id=seat_id, facts=facts, **kwargs)

    with monkeypatch.context() as worker:
        if unlinked:
            worker.setattr(plan_record, "update_participant", refuse_publication)
        worker.setattr(delegate_custody, "invocation_record", contend_after_denial)
        denied.append(True)
        continued_text, continued_result = _call(ctx, continue_seats=chosen)
        released.set()  # ``refusal``: the barrier's row is recorded before the held worker reads its denial
        [decision] = load_record(h.drive, ask["record_id"])["rows"][0]["continuations"]
        token = decision["invocation_id"]
        _eventually(lambda: (decision["operation_id"] in _live_operations(), len(trust)), lambda seen: seen == (False, 2),
                    "the held turn's worker reading the denial and exiting")
    start = delegate_custody.invocation_record(h.drive, token)
    assert (start["state"], start["handoff"]) == ("pending", "unsent") and len(h.engine.turns) == 1
    assert kept() == ("pending", decision["operation_id"], token, False, True)
    assert waited == [True] and len(refused) == (1 if last == "barrier" else 0), (waited, refused)
    if refused:
        assert refused[0]["failure_code"] == "trust_full_access_required", refused[0]
        assert continued_result.status == "ok" and "Recorded hold before sending in ask" in continued_text
        assert f"repeat plan_task(continue_seats={json.dumps(chosen)})" in continued_text
        assert "Awaiting dispatch confirmation" not in continued_text and "may pay twice" not in continued_text
    ask_after_hold, seat = _participant(h)
    before_frames = successor_frames()
    with review_custody._ACTIVE_LOCK:
        assert not any(key.endswith(ask["retry_key"]) for key in review_custody._RELEASED_WAVES)
    before = records()
    chooser, state = before[0].get("review_controller"), review_operation.controller_state
    observed, rereads = [], []
    observe_start = review_operation._invocation_for_operation
    read_current = delegate_invocation.invocation_record

    def observe(*args):
        found = observe_start(*args)
        if found and found.get("invocation_id") == token:
            observed.append((found["state"], found["handoff"]))
        return found

    def contend(reader):
        def read(root, invocation_id, **kwargs):
            if invocation_id == token and observed:
                rereads.append(invocation_id)
                raise StoreBusy("the START store became busy after the first read", reason="contention")
            return reader(root, invocation_id, **kwargs)
        return read

    if last.startswith("outcome-read-eio"):
        read_call = observability.read_call_payload
        fail_call = f"{decision['operation_id']}_error"
        manifest, _, _ = read_call(h.drive, task_id="task-1", call_id=fail_call)
        assert manifest["producer_complete"]
        faults = []

        def unread_once(root, *, task_id, call_id):
            if (task_id, call_id) == ("task-1", fail_call) and not faults:
                faults.append(call_id)
                raise OSError(errno.EIO, "saved refusal temporarily unreadable")
            return read_call(root, task_id=task_id, call_id=call_id)

        with monkeypatch.context() as cold:
            cold.setattr(review_operation, "controller_state",
                         lambda identity, **kw: "dead" if identity == chooser else state(identity, **kw))
            cold.setattr(observability, "read_call_payload", unread_once)
            _, result = _call(own_drive())
        assert result.status == "ok" and faults == [fail_call]
        assert len(h.engine.turns) == 1 and successor_frames() == []
        if unlinked:
            assert set(missed) == {decision["operation_id"]} and not seat.get("held_before_send")
            gap, ledger, durable = records()
            assert gap.get("failure_code") == "review_outcome_unread" and gap.get("unresolved")
            assert (ledger, durable) == before[1:]
        else:
            assert records() == before

    before_lookup, before_grant_reads = len(lookups), len(grant_reads)
    with monkeypatch.context() as restarted:  # a later process reads: the one that made the choice is gone
        restarted.setattr(review_operation, "controller_state",
                          lambda identity, **kw: "dead" if identity == chooser else state(identity, **kw))
        restarted.setattr(review_operation, "_invocation_for_operation", observe)
        restarted.setattr(delegate_custody, "invocation_record", contend(read_start))
        restarted.setattr(delegate_invocation, "invocation_record", contend(read_current))
        text, result = _call(own_drive())
    assert result.status == "ok", text
    assert observed == [("pending", "unsent")], observed
    if unlinked:
        ask_after_hold, seat = _participant(h)
        assert seat.get("held_before_send") and not seat.get("unresolved")
        assert records()[1:] == before[1:]
        before = records()
    assert ((seat["operation_state"], seat["failure_code"]), "this start is still unsent" in seat["error"],
            bool(ask_after_hold.get("completion_announced")), before_frames, rereads, records() == before) == (
               ("in_flight", "trust_full_access_required"), True, False, [], [], True)
    assert "earlier attempt held before sending (trust_full_access_required)" in text
    assert f"repeat plan_task(continue_seats={json.dumps(chosen)})" in text
    assert "dispatch not confirmed" not in text and "may pay twice" not in text and "arrives in your mailbox" not in text
    assert len(h.engine.turns) == 1 and trust == [(root, True)] * 2  # nothing sent, no trust read
    denied.clear()
    if credit_case:
        assert start["request"]["creditApproval"] == grant and start["daemon_store_id"] == "plan-store"
        assert set(missed) == {decision["operation_id"]}
        assert (len(lookups), len(grant_reads)) == (before_lookup, before_grant_reads)
        frozen_grant, grant = grant, {**grant, "revisions": ["replacement-grant"]}  # budget still open
        text, result = _call(ctx, continue_seats=chosen)
        assert result.status == "ok", text
        blocked = _eventually(lambda: _participant(h)[1], lambda seat: seat.get("failure_code") == "credit_dispatch_not_admitted",
                              "the independent payment refusal")
        _eventually(_live_operations, lambda ops: decision["operation_id"] not in ops, "the refused worker returning")
        assert blocked.get("held_before_send") and len(h.engine.turns) == 1
        assert read_start(h.drive, token) == start
        grant = frozen_grant
        monkeypatch.setattr(FakeGateway, "start_thread_turn", post_without_run_id)
        try:
            text, result = _call(ctx, continue_seats=chosen)
            assert result.status == "ok", text
        finally:
            finish_turn.set()
        _eventually(_live_operations, lambda ops: decision["operation_id"] not in ops, "the paid worker returning")
        wire = ("thread-1", thread_turn_request(start["request"]), token)
        assert h.engine.turns[1:] == [wire] and trust == [(root, True)] * 3
        entered = read_start(h.drive, token)
        assert (entered["state"], entered["handoff"]) == ("pending", delegate_invocation.HANDOFF_ENTERED)

        denied.append(True)
        grant, paid_allowed = None, False
        before_lookup, before_grant_reads = len(lookups), len(grant_reads)
        with monkeypatch.context() as foreign:
            foreign.setattr(FakeGateway, "store_identity", "foreign-store")
            _, read = _call(own_drive())
            assert read.status == "ok"
        assert len(lookups) == before_lookup and read_start(h.drive, token) == entered
        _, read = _call(own_drive())
        assert read.status == "ok" and lookups[before_lookup:] == [wire]
        assert read_start(h.drive, token) == entered
        with usage_store.read(h.drive) as txn:
            assert txn.attempt(session_attempt_id("run-2")) is None

        attempts = [{"attemptId": "a01", "creditAdmissions": [{"client": "ouroboros-credit-fixture", "harnessId": "codex",
                     "profileId": "profile-a", "payerId": "payer-a"}], "usageCost": {"cashKnowledge": "exact", "cashUsd": .37}}]

        def credit_detail(self, run_id, **kwargs):
            detail = get_run(self, run_id, **kwargs)
            assert run_id == "run-2"
            return {**detail, "summary": {**detail["summary"], "runId": run_id, "spendUsd": 0}, "attemptExecution": attempts}

        monkeypatch.setattr(FakeGateway, "get_run", credit_detail)
        visible = True
        text, read = _call(own_drive())  # first positive attach: terminal result and cost, without a new grant
        assert read.status == "ok", text
        answered = _settled(h, "answered")
        assert answered["operation_id"] == decision["operation_id"] and answered["delegated_run_id"] == "run-2"
        assert answered["reply"]["prose"] == json.loads(CLEAN)["prose"] and not answered.get("held_before_send")
        assert (answered["cost"], answered["cost_kind"]) == (.37, "measured")
        assert read_start(h.drive, token)["run_id"] == "run-2"
        [billed] = [item for item in usage_store.read_usage_records(h.drive) if item.get("run_id") == "run-2"]
        assert billed["attempt_id"] == session_attempt_id("run-2") and billed["attempt_execution"] == attempts
        assert (billed["cost_usd"], billed["cost_final"], billed["review_slot_id"]) == (.37, True, "s2")
        _, reread = _call(own_drive())
        assert reread.status == "ok" and _participant(h)[1] == answered
        assert [item for item in usage_store.read_usage_records(h.drive) if item.get("run_id") == "run-2"] == [billed]
        assert h.engine.turns[1:] == [wire] and lookups[before_lookup:] == [wire, wire]
        assert len(grant_reads) == before_grant_reads and trust == [(root, True)] * 3
        assert [row["invocation_id"] for row in load_record(h.drive, ask["record_id"])["rows"][0]["continuations"]] == [token]
        return
    monkeypatch.setattr(FakeGateway, "get_run", hold_answer)
    ambiguous = last in {"unknown", "lost-response", "lookup"}
    if ambiguous:
        monkeypatch.setattr(FakeGateway, "start_thread_turn", post_without_run_id)
    if last == "lookup":
        monkeypatch.setattr(FakeGateway, "store_identity", "plan-store", raising=False)
        monkeypatch.setattr(FakeGateway, "lookup_thread_turn", lookup_turn, raising=False)
        method, path = TURN_LOOKUP
        monkeypatch.setattr(FakeGateway, "operations", lambda self: [{"method": method, "path": path}], raising=False)
        monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **kwargs: FakeGateway())
    try:
        text, result = _call(ctx, continue_seats=chosen)
        assert result.status == "ok" and not successor_frames(), text
    finally:
        finish_turn.set()
    [frame] = _eventually(successor_frames, bool, "the completion after the admitted turn")
    assert frame["msg_id"].endswith(f":{decision['operation_id']}")
    actual = _participant(h)[1]
    assert (actual["operation_id"], actual["superseded_operation_ids"]) == (decision["operation_id"], [stopped["operation_id"]])
    assert not actual.get("held_before_send")
    if ambiguous:
        assert actual["status"] == "pending" and actual["unresolved"], actual
        assert "s2: outcome unknown" in frame["text"] and "may pay twice" in frame["text"], frame
        assert delegate_custody.invocation_record(h.drive, token)["handoff"] == delegate_invocation.HANDOFF_ENTERED
    else:
        assert actual["status"] == "answered" and "1 answered" in frame["text"], (actual, frame)
        assert "may pay twice" not in frame["text"] and "held before sending" not in frame["text"], frame
    _eventually(_live_operations, lambda ops: decision["operation_id"] not in ops, "the released worker to exit")
    if last == "lost-response":
        text, result = _call(ctx)
        assert result.status == "ok" and "pending — outcome unknown" in text and "may pay twice" in text
        assert "held before sending" not in text and len(h.engine.turns) == 2
    _call(ctx, continue_seats=chosen)  # already resolved or unknown; neither is another send
    if last == "lookup":
        assert lookups and all(query == ("thread-1", thread_turn_request(start["request"]), token) for query in lookups)
        visible = True
        text, result = _call(ctx, continue_seats=chosen)
        try:
            assert result.status == "ok" and polling_accepted.wait(30), text
            assert "Read plan_task() for the reply" in text and "arrives in your mailbox" not in text
            assert (delegate_custody.invocation_record(h.drive, token)["run_id"], len(h.engine.turns)) == ("run-2", 2)
            assert _participant(h)[1]["status"] == "pending" and decision["operation_id"] in _live_operations()
        finally:
            running = False
        answered = _settled(h, "answered")  # the rejoined live worker, not another POST, collects the reply
        assert answered["status"] == "answered" and answered["reply"]["prose"] == json.loads(CLEAN)["prose"], answered
    assert successor_frames() == [frame]
    assert h.engine.turns[1:] == [("thread-1", thread_turn_request(start["request"]), token)]
    assert trust == [(root, True)] * 3
    assert [entry["invocation_id"] for entry in load_record(h.drive, ask["record_id"])["rows"][0]["continuations"]] == [token]


@pytest.mark.parametrize(("order", "lost_response", "adviser"), [
    pytest.param("sibling-first", False, "", id="sibling-first"),
    pytest.param("retry-first", False, "", id="retry-first"),
    pytest.param("older-sibling-snapshot", False, "", id="older-sibling-snapshot"),
    pytest.param("sibling-first", True, "", id="lost-response-sibling-first"),
    pytest.param("older-sibling-snapshot", True, "", id="lost-response-older-sibling-snapshot"),
    pytest.param("sibling-first", True, "live", id="adviser-in-flight"),
    pytest.param("older-sibling-snapshot", True, "live", id="adviser-older-snapshot"),
    pytest.param("sibling-first", True, "busy", id="adviser-handoff-read-busy"),
    pytest.param("lookup-first", True, "", id="lookup-before-sibling"),
    pytest.param("lookup-publishing", True, "", id="lookup-before-prior-publisher-exits"),
    pytest.param("lookup-expired-wait", True, "", id="lookup-keeps-bound-run-after-publication-wait-expires"),
    pytest.param("lookup-old-snapshot", True, "", id="lookup-after-sibling-snapshot"),
    pytest.param("lookup-started", True, "", id="lookup-started-before-plan-link"),
    pytest.param("lookup-plan-gap", True, "", id="lookup-with-plan-read-gap"),
    pytest.param("lookup-final-gap", True, "", id="lookup-with-last-reply-secondary-read-gap"),
    pytest.param("lookup-bound-failure", True, "", id="lookup-then-bound-failure"),
])
def test_counted_plan_choice_released_again_after_an_unsent_hold_reports_unknown_once(
        plan_session, monkeypatch, order, lost_response, adviser):
    from ouroboros import claudexor_daemon, config, delegate_invocation, review_continuation, review_custody
    from ouroboros import review_substrate, review_wave, reviewer_slot_config
    from ouroboros.delegate_accepted import TURN_LOOKUP
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.owner_mailbox import drain_owner_entries
    from ouroboros.review_operation import START_UNBOUND
    from ouroboros.review_thread_continuity import thread_turn_request
    from ouroboros.store import StoreBusy
    from ouroboros.tools import plan_ask
    from tests._plan_council import _Council

    h = plan_session
    h.state["slots"][0] = replace(h.state["slots"][0], session_access="full")
    h.state["slots"].append(review_substrate.ReviewSlot(slot_id="s1", model="m/a", subagent_id="s1"))
    if adviser:  # compose s2 as an enabled catalogue addition, not a counted reviewer
        added = h.state["slots"].pop(0)
        monkeypatch.setattr(reviewer_slot_config, "catalog_review_row", lambda _snapshot, name: SimpleNamespace(subagent_id=name))
        monkeypatch.setattr(reviewer_slot_config, "_delivery_slot", lambda _row, **_kw: added)
    transport = _Council({"m/a": CLEAN})
    monkeypatch.setattr("ouroboros.tools.plan_review_runtime.LLMClient", transport)
    monkeypatch.setitem(FakeGateway.catalog_entry, "accessProfilesSupported", ["readonly", "workspace_write", "full"])
    held, deny, entered, respond, copied, publish_sibling = (threading.Event() for _ in range(6))
    original_init, release = FakeGateway.__init__, review_wave.ReviewWave.release_roster
    settle = plan_ask.settle_released_reply
    lookup = order.startswith("lookup-")
    overlap = order in {"lookup-publishing", "lookup-expired-wait"}
    published_unbound, leave_registry = threading.Event(), threading.Event()
    polling, finish = threading.Event(), threading.Event()
    get_run = FakeGateway.get_run
    lookup_calls = []

    def gateway(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.engine_version, self.trust_source_named = "5.1.0", True

    def trust(self, root, temporary=False):
        assert temporary
        if deny.is_set():
            assert held.wait(30), "the first continuation was not released"
            raise ClaudexorUnavailable("trust_full_access_required", "denied since the seat began", status_code=403)
        return {"repoRoot": str(root), "allowFullAccess": False, "source": "default"}

    def thread(self, thread_id):
        made = h.engine.threads[0]
        return {"id": thread_id, "turns": [{"id": f"turn-{run}", "runId": run} for run in h.engine.keys.values()],
                "thread": {"id": thread_id, "repoRoot": made["scope"]["root"], "workspaceMode": made["workspace"],
                           "workspaceRoot": made.get("workspaceRoot")}}

    def post_without_run_id(self, thread_id, request, *, idempotency_key):
        h.engine.turns.append((thread_id, dict(request), idempotency_key))
        entered.set()
        assert respond.wait(30), "the fake POST never got its transport outcome"
        if lost_response:
            raise ClaudexorUnavailable("daemon_unreachable", "lost response after entering the POST")
        return {"state": "queued"}

    publication_thread = threading.local()

    def publication(ctx, *, actor, **kwargs):
        if actor.slot_id == "s1" and order in {"older-sibling-snapshot", "lookup-old-snapshot", "lookup-started", "lookup-plan-gap"}:
            if lookup:
                stale = kwargs["settled_actors"]["s2"]["actor"]
                assert stale.usage["custody_state"] == START_UNBOUND and not stale.usage.get("delegated_run_id")
            copied.set()  # _publish_settlement has already copied the wave under its lock
            assert publish_sibling.wait(30), "the old sibling callback never got to write Plan"
        publication_thread.seat_id = actor.slot_id
        settle(ctx, actor=actor, **kwargs)
        if overlap and actor.slot_id == "s2" and actor.usage.get("custody_state") == START_UNBOUND:
            published_unbound.set()  # the Plan row is written, but _publish_settlement still owns this _ACTIVE entry
            assert leave_registry.wait(30), "the old publisher was not allowed to return"

    def find_run(self, thread_id, request, *, idempotency_key):
        lookup_calls.append((thread_id, dict(request), idempotency_key))
        h.engine.keys[idempotency_key] = "run-2"
        return {"status": "found", "storeId": "plan-store",
                "handle": {"jobId": "run-2", "runId": "run-2", "threadId": thread_id, "state": "running"}}

    def live_run(self, run_id, **kwargs):
        if run_id == "run-2" and not finish.is_set():
            polling.set()
            return _terminal_detail("", state="running")
        return get_run(self, run_id, **kwargs)

    def release_rejoined(request, slots, entries, returned, deadlines, clock):
        if not returned:  # a real observer reaches the fake engine; a stale actor would be returned immediately
            assert polling.wait(20), "the worker did not reach its bound-run read before release"
        return release(request, slots, entries, returned, deadlines, clock)

    def barrier(request, slots, entries, returned, deadlines, clock):
        if len(slots) == 2:
            assert entries["s2"].event.wait(20)  # the original stopped s2 is already available
        elif not deny.is_set():
            assert entered.wait(20), "the resumed worker never reached the same-key POST"
            if order == "older-sibling-snapshot":
                transport.release()
                assert copied.wait(20), "the sibling never took the old roster snapshot"
        released = release(request, slots, entries, returned, deadlines, clock)
        assert released == ({"s1"} if len(slots) == 2 else {"s2"})
        return released

    def frames():
        return [row for row in drain_owner_entries(h.drive, "task-1", set()) if str(row.get("msg_id") or "").startswith("plan-complete:")]

    def seats():
        ask = _participant(h)[0]
        return ask, {seat["seat_id"]: seat for seat in ask["participants"]}

    def wait_for_exit(operation):
        _eventually(_live_operations, lambda live: operation not in live, f"publication of {operation} finishing")

    monkeypatch.setattr(FakeGateway, "__init__", gateway)
    monkeypatch.setattr(FakeGateway, "ensure_full_access", trust, raising=False)
    monkeypatch.setattr(FakeGateway, "get_thread", thread, raising=False)
    monkeypatch.setattr(plan_ask, "settle_released_reply", publication)
    monkeypatch.setattr(review_wave.ReviewWave, "release_roster", staticmethod(barrier))
    ctx = h.make_ctx(active_workspace=False)
    ctx.task_metadata["resource_intent"] = {"kind": "explicit_none"}
    try:
        _write(ctx, ask=["s2", "s1"])
        _eventually(lambda: _call(ctx)[0], lambda read: OFFER in read, "the read offering the stopped s2")
        ask, roster = seats()
        s1, stopped = roster["s1"], roster["s2"]
        assert stopped["status"] == "failed"  # the initial barrier waits for this seat's stopped result
        assert s1["owner_marked"] and stopped["owner_marked"] is (not adviser) and s1["operation_id"] in _live_operations()
        chosen = [{"seat_id": "s2", "operation_id": stopped["operation_id"]}]
        deny.set()
        text, result = _call(ctx, continue_seats=chosen)
        assert result.status == "ok", text
        [decision] = next(row for row in load_record(h.drive, ask["record_id"])["rows"] if row["seat_id"] == "s2")["continuations"]
        operation, token = decision["operation_id"], decision["invocation_id"]
        held.set()
        wait_for_exit(operation)
        start = delegate_invocation.invocation_record(h.drive, token)
        assert start["handoff"] == delegate_invocation.HANDOFF_UNSENT and len(h.engine.turns) == 1
        assert seats()[1]["s2"]["held_before_send"] and not frames()

        deny.clear()
        monkeypatch.setattr(FakeGateway, "start_thread_turn", post_without_run_id)
        text, result = _call(ctx, continue_seats=chosen)
        assert result.status == "ok" and entered.is_set(), text
        while_post_pending = None
        during_retry = None
        if adviser:
            read_start = delegate_invocation.read

            def busy_start(root, invocation_id, request_facts):
                if invocation_id == token:
                    raise StoreBusy("the addressed handoff is temporarily unreadable", reason="contention")
                return read_start(root, invocation_id, request_facts)

            with monkeypatch.context() as snapshot:
                if adviser == "busy":
                    snapshot.setattr(delegate_invocation, "read", busy_start)
                publish_sibling.set()
                transport.release()
                wait_for_exit(s1["operation_id"])
            [during_retry] = frames()
            assert operation in _live_operations() and not respond.is_set()
            line = during_retry["text"]
            assert "counted participants settled — 1 answered" in line and "may pay twice" not in line
            if adviser == "busy":
                assert "prior attempt held before sending (s2 [trust_full_access_required]: current handoff not confirmed" in line
                assert "advisers still working" not in line and "start was still unsent" not in line
            else:
                assert "retry handoff recorded (s2:" in line and "held before sending" not in line, line
        elif order == "sibling-first":
            transport.release()
            wait_for_exit(s1["operation_id"])
            with review_custody._ACTIVE_LOCK:
                wave = review_custody._RELEASED_WAVES.get(f"plan_review|task-1|{ask['retry_key']}")
                while_post_pending = dict(wave["slots"]) if wave is not None else None
        if not adviser:
            assert not frames(), "an unsent hold or a still-working counted seat cannot complete the ask"

        respond.set()
        if overlap:
            assert published_unbound.wait(20) and operation in _live_operations()
        else:
            wait_for_exit(operation)
        if lookup:
            assert not frames() and seats()[1]["s2"]["unresolved"]
            if order in {"lookup-old-snapshot", "lookup-started", "lookup-plan-gap"}:
                transport.release()
                assert copied.wait(20), "the sibling did not capture the unbound result"
            bound_failure = order == "lookup-bound-failure"
            if bound_failure:
                h.engine.fates["run-2"] = "stop"
            final_reply_written = threading.Event()
            with monkeypatch.context() as rejoin:
                rejoin.setattr(FakeGateway, "lookup_thread_turn", find_run, raising=False)
                method, path = TURN_LOOKUP
                rejoin.setattr(FakeGateway, "operations", lambda self: [{"method": method, "path": path}], raising=False)
                rejoin.setattr(FakeGateway, "get_run", live_run)
                rejoin.setattr(FakeGateway, "store_identity", "plan-store", raising=False)
                rejoin.setattr(claudexor_daemon, "read_owned_gateway", lambda **kwargs: FakeGateway())
                rejoin.setattr(review_wave.ReviewWave, "release_roster", staticmethod(release_rejoined))
                if order in {"lookup-started", "lookup-plan-gap"}:
                    update, read = plan_record.update_participant, delegate_invocation.read
                    faults = []

                    def read_for_claim(root, invocation_id, request_facts, *, txn=None):
                        if (txn is not None and invocation_id == token
                                and getattr(publication_thread, "seat_id", None) == "s1" and not faults):
                            faults.append(invocation_id)
                            raise StoreBusy("Cannot confirm the START inside the completion claim", reason="contention")
                        return read(root, invocation_id, request_facts, txn=txn)

                    def after_start(*args, seat_id, facts, **kwargs):
                        if seat_id == "s2" and kwargs.get("expected") and facts.get("delegated_run_id") == "run-2":
                            assert delegate_invocation.invocation_record(h.drive, token)["run_id"] == "run-2"
                            assert not seats()[1]["s2"].get("delegated_run_id") and seats()[1]["s2"]["unresolved"]
                            publish_sibling.set()
                            wait_for_exit(s1["operation_id"])
                            assert seats()[1]["s1"]["status"] == "answered"
                            assert faults == ([token] if order == "lookup-plan-gap" else [])
                            assert not frames(), "an old unbound outcome cannot finish a STARTED seat before its Plan link"
                        return update(*args, seat_id=seat_id, facts=facts, **kwargs)

                    rejoin.setattr(plan_record, "update_participant", after_start)
                    if order == "lookup-plan-gap":
                        rejoin.setattr(delegate_invocation, "read", read_for_claim)
                if order == "lookup-final-gap":
                    record_reply, load = plan_ask.record_reply, plan_record.load_plan_record

                    def finish_last_reply(*args, **kwargs):
                        result = record_reply(*args, **kwargs)
                        if result is not None and getattr(publication_thread, "seat_id", None) == kwargs["seat_id"] == "s2":
                            ask_done = next(a for a in result["asks"] if a["ask_id"] == ask["ask_id"])
                            last = next(p for p in ask_done["participants"] if p["seat_id"] == "s2")
                            if last["status"] == "answered":
                                publication_thread.wrote_answer = True
                                final_reply_written.set()
                        return result

                    def busy_secondary_read(*args, **kwargs):
                        if getattr(publication_thread, "wrote_answer", False):
                            publication_thread.wrote_answer = False
                            raise StoreBusy("One redundant Plan read failed after recording the final reply", reason="contention")
                        return load(*args, **kwargs)

                    rejoin.setattr(plan_ask, "record_reply", finish_last_reply)
                    rejoin.setattr(plan_record, "load_plan_record", busy_secondary_read)
                try:
                    if order == "lookup-expired-wait":
                        with monkeypatch.context() as expired:
                            expired.setattr(config, "NESTED_SETTLEMENT_MARGIN_SEC", 0)
                            text, result = _call(ctx, continue_seats=chosen)
                            row = seats()[1]["s2"]
                            assert result.status == "ok" and (row["status"], row["delegated_run_id"]) == ("pending", "run-2"), text
                            assert not polling.is_set() and not frames() and len(h.engine.turns) == 2
                        leave_registry.set()
                        wait_for_exit(operation)
                    if order == "lookup-publishing":
                        waiting, replay = threading.Event(), []
                        wait = review_continuation._await_publication

                        def wait_on_publication(*args, **kwargs):
                            waiting.set()
                            return wait(*args, **kwargs)

                        rejoin.setattr(review_continuation, "_await_publication", wait_on_publication)
                        observer = threading.Thread(target=lambda: replay.append(_call(ctx, continue_seats=chosen)), daemon=True)
                        observer.start()
                        try:
                            _eventually(lambda: waiting.is_set() or not observer.is_alive(), bool, "the rejoin meeting the old publisher")
                            assert operation in _live_operations() and len(h.engine.turns) == 2 and not frames()
                        finally:
                            leave_registry.set()
                            observer.join(30)
                        assert not observer.is_alive() and len(replay) == 1
                        text, result = replay[0]
                    else:
                        text, result = _call(ctx, continue_seats=chosen)
                    assert result.status == "ok" and polling.is_set(), text
                    _eventually(lambda: seats()[1]["s2"].get("delegated_run_id"), lambda run: run == "run-2",
                                "the recovered run's Plan link")
                    transport.release()
                    publish_sibling.set()
                    wait_for_exit(s1["operation_id"])
                    assert not frames(), "an old unbound outcome cannot finish its now-bound running seat"
                    assert not seats()[1]["s2"].get("unresolved")
                finally:
                    leave_registry.set()
                    finish.set()
                    wait_for_exit(operation)
            if order == "lookup-final-gap":
                assert final_reply_written.is_set(), "the callback never successfully recorded the final reply"
            [frame] = frames()
            outcome = "1 answered, 1 failed" if bound_failure else "2 answered"
            assert outcome in frame["text"] and "unresolved" not in frame["text"], frame
            assert frame["msg_id"] == f"plan-complete:task-1:{ask['ask_id']}:{ask['record_id']}:{operation}"
            actual = seats()[1]["s2"]
            assert (actual["status"], actual["delegated_run_id"]) == ("failed" if bound_failure else "answered", "run-2")
            assert not bound_failure or actual["failure_code"] == "vendor_limit", actual
            assert lookup_calls == [("thread-1", thread_turn_request(start["request"]), token)]
            assert h.engine.turns[1:] == lookup_calls and transport.calls == ["m/a"]
            assert delegate_invocation.invocation_record(h.drive, token)["run_id"] == "run-2"
            return
        if not adviser and order != "sibling-first":
            assert not frames(), "the counted sibling has not linked its answer"
            transport.release()
            publish_sibling.set()
            wait_for_exit(s1["operation_id"])
        assert len(completion := frames()) == 1, (completion, while_post_pending)
        if not adviser and order == "sibling-first":
            assert while_post_pending == {"s1": "ok", "s2": ""}, "the sibling retired a wave with a released worker"
        [frame] = completion
        assert frame["msg_id"] == f"plan-complete:task-1:{ask['ask_id']}:{ask['record_id']}:{operation}"
        if adviser:
            assert frame == during_retry  # a late adviser must not repeat the counted completion
        else:
            assert "1 answered, 1 unresolved (s2: outcome unknown" in frame["text"] and "may pay twice" in frame["text"]
            assert "held before sending" not in frame["text"] and "still owed" not in frame["text"]
        _, latest = seats()
        sibling, s2 = latest["s1"], latest["s2"]
        assert sibling["status"] == "answered" and sibling["reply"]["prose"] == json.loads(CLEAN)["prose"]
        assert (s2["operation_id"], s2["status"], s2["operation_state"], s2["failure_code"]) == (
            operation, "pending", "custody_lost", "provider_outcome_unknown" if lost_response else "queued_without_run_id")
        assert s2["unresolved"] and not s2.get("held_before_send")
        assert delegate_invocation.invocation_record(h.drive, token)["handoff"] == delegate_invocation.HANDOFF_ENTERED
        assert h.engine.turns[1:] == [("thread-1", thread_turn_request(start["request"]), token)]
        with monkeypatch.context() as repeat:
            repeat.setattr(review_wave.ReviewWave, "release_roster", staticmethod(release))
            _call(ctx, continue_seats=chosen)
        assert frames() == [frame] and len(h.engine.turns) == 2 and transport.calls == ["m/a"]
    finally:
        held.set()
        respond.set()
        leave_registry.set()
        finish.set()
        publish_sibling.set()
        transport.release()


@pytest.mark.parametrize("counted", [True, False], ids=["counted", "adviser"])
def test_a_siblings_completion_observes_the_released_unsent_choice(harness, counted):
    """The held worker ended, but its Plan link has not landed. Only a held counted seat defers completion."""
    from ouroboros.delegate_custody import START_REQUESTED, emit
    from ouroboros.delegate_invocation import HANDOFF_UNSENT
    from ouroboros.owner_mailbox import drain_owner_entries
    from ouroboros.review_custody import RELEASED_UNRESOLVED
    from ouroboros.review_records import ReviewActorRecord
    from ouroboros.tools.plan_ask import settle_released_reply

    ctx = harness.make_ctx()
    request = SimpleNamespace(surface="plan_review", reconciliation_identity={"plan_ask_id": "a1"}, retry_key="wave")
    assert emit(harness.drive, START_REQUESTED, {"task_id": "task-1", "surface": "plan_review", "slot_id": "held",
                "operation_id": "successor", "invocation_id": "token", "handoff": HANDOFF_UNSENT})
    plan_record.append_ask(harness.drive, "task-1", {"ask_id": "a1", "revision": None, "retry_key": "wave", "participants": [
        {"seat_id": "held", "status": "pending", "owner_marked": counted, "operation_id": "successor",
         "pending_invocation_id": "token", "superseded_operation_ids": ["stopped"], "route": "agent_session"},
        {"seat_id": "sibling", "status": "pending", "owner_marked": True, "operation_id": "late"},
    ]})
    held = ReviewActorRecord(slot_id="held", model="fake-review", status="error", error="denied before sending",
                             failure_code="trust_full_access_required", operation_id="successor", operation_state="in_flight",
                             usage={"pending_invocation_id": "token", "held_before_send": True})
    sibling = ReviewActorRecord(slot_id="sibling", model="fake-review", status="ok", raw_text=CLEAN,
                                operation_id="late", operation_state="late_settled")
    settle_released_reply(ctx, request=request, task_id="task-1", actor=sibling,
                          settled_wave={"held": RELEASED_UNRESOLVED, "sibling": "ok"}, settled_actors={"held": {"actor": held}})
    ask, seat = _participant(harness)
    assert (seat["status"], seat["failure_code"], seat.get("unresolved")) == ("pending", "trust_full_access_required", False)
    frames = [row["text"] for row in drain_owner_entries(harness.drive, "task-1", set(), 1)
              if row.get("msg_id", "").startswith("plan-complete:")]
    assert bool(ask.get("completion_announced")) is not counted
    if counted:
        assert not frames
    else:
        [frame] = frames
        assert "counted participants settled" in frame and "held before sending (held [trust_full_access_required]:" in frame
        assert "start was still unsent when checked" in frame and "repeat the same choice" in frame
        assert "may pay twice" not in frame and "advisers still working" not in frame


def test_a_plan_turn_whose_launch_crosses_its_window_end_is_never_sent(plan_session, monkeypatch):
    """The send callback is shared by runs and thread turns: a launch delay after the window check that carries the
    successor's first turn past the window its START recorded refuses before ``start_thread_turn``. No turn is
    sent; the participant's outcome stays unknown."""
    from ouroboros import deadline_utils, delegate_custody
    from ouroboros.deadline_utils import parse_deadline_ts
    from tests.test_review_continuation_unsent import _launch_delayed_past, _shifted_clock

    monkeypatch.setenv("OUROBOROS_REVIEW_MODEL_TIMEOUT_SEC", "600")
    h = plan_session
    ctx = h.make_ctx()
    _write(ctx, ask=["s2"])
    stopped, _offers = _offered(h, ctx)
    started, cap = delegate_custody.run_timing(h.drive, "run-1")  # the stopped turn's own window
    end = parse_deadline_ts(started) + timedelta(seconds=cap)
    _shifted_clock(monkeypatch, (end - deadline_utils.utc_now()).total_seconds() - 3)  # three seconds of it left
    launched = _launch_delayed_past(monkeypatch, end)
    text, result = _call(ctx, continue_seats=[{"seat_id": "s2", "operation_id": stopped["operation_id"]}])
    assert result.status == "ok", text
    now = _eventually(lambda: _participant(h)[1], lambda p: p.get("operation_state") == "custody_lost",
                      "the successor's outcome settling as unknown")
    assert launched and launched[0] < end and len(h.engine.turns) == 1, (launched, h.engine.turns[1:])
    assert now.get("unresolved") and now["operation_id"] != stopped["operation_id"]


@pytest.mark.parametrize("delay", ["crosses_before_the_start", "crosses_after_the_start"])
def test_a_plan_preparation_delay_before_its_start_never_moves_the_original_window_end(plan_session, monkeypatch, delay):
    """The stopped turn's window has 10 s left when the projection reads it and its steps before the START take 15: the
    turn would begin after the window, so none is sent and the seat and participant settle as never sent, offered no
    more. Or 13 s are left, 5 s go before the cap is read and 5 more before the START is stamped, and the launch then
    crosses the end the START carries: no turn is sent, its outcome stays unknown."""
    from ouroboros import deadline_utils, delegate_custody
    from ouroboros.deadline_utils import parse_deadline_ts
    from ouroboros.review_continuation import WINDOW_SPENT
    from tests import test_review_continuation_unsent as unsent

    monkeypatch.setenv("OUROBOROS_REVIEW_MODEL_TIMEOUT_SEC", "600")
    h = plan_session
    ctx = h.make_ctx()
    _write(ctx, ask=["s2"])
    stopped, _offers = _offered(h, ctx)
    started, cap = delegate_custody.run_timing(h.drive, "run-1")
    end = parse_deadline_ts(started) + timedelta(seconds=cap)
    left, takes, stamped_after = (10, 15, 0) if delay == "crosses_before_the_start" else (13, 5, 5)
    clock = unsent._shifted_clock(monkeypatch, (end - deadline_utils.utc_now()).total_seconds() - left)
    unsent._preparation_takes(monkeypatch, clock, takes)
    unsent._start_persisted_late(monkeypatch, clock, stamped_after)
    launched = unsent._launch_delayed_past(monkeypatch, end)
    text, result = _call(ctx, continue_seats=[{"seat_id": "s2", "operation_id": stopped["operation_id"]}])
    ask, _ = _participant(h)
    if delay == "crosses_after_the_start":
        assert result.status == "ok", text
        now = _eventually(lambda: _participant(h)[1], lambda p: p.get("operation_state") == "custody_lost",
                          "the successor's outcome settling as unknown")
        token = load_record(h.drive, ask["record_id"])["rows"][0]["continuations"][-1]["invocation_id"]
        assert launched and launched[0] < end and len(h.engine.turns) == 1, (launched, h.engine.turns[1:])
        assert delegate_custody.invocation_record(h.drive, token)["state"] == "pending" and now.get("unresolved")
        return
    seat = load_record(h.drive, ask["record_id"])["rows"][0]
    assert len(h.engine.turns) == 1 and not launched, h.engine.turns[1:]
    assert (seat["status"], seat["failure_code"]) == ("not_dispatched", WINDOW_SPENT), seat
    assert delegate_custody.invocation_record(h.drive, seat["continuations"][-1]["invocation_id"]) is None
    assert result.status == "ok" and "original review window" in text, text
    now = _participant(h)[1]
    assert (now["status"], now["failure_code"]) == ("not_dispatched", WINDOW_SPENT) and not now.get("pending_invocation_id")


def test_a_plan_turn_whose_known_spend_reaches_its_fence_during_the_launch_is_never_sent(plan_session, monkeypatch):
    """The send callback is shared by runs and thread turns: known spend another call settles at the task's fence while
    the successor turn's launch steps run stops its POST. No turn is sent; its outcome stays unknown."""
    from ouroboros import delegate_custody, review_execution
    from ouroboros import usage_accounting as ua

    h = plan_session
    ctx = h.make_ctx()
    _write(ctx, ask=["s2"])
    stopped, _offers = _offered(h, ctx)
    monkeypatch.setattr(ua, "_reservation_cost", lambda request: 0.5)  # the price catalog only

    def scope(fence):
        return ua.UsageScope(drive_root=h.drive, task_id="task-1", root_task_id="task-1", root_limit_usd=fence)
    launch, launched = review_execution.run_operation, []

    def other_work():  # the task's other work, on its own thread, reaches the fence
        with ua.usage_scope(scope(2.0)):
            row = ua.reserve_attempt(ua.AttemptRequest(model="fake-small", provider="test", source="main"))
            ua.mark_dispatched(row)
            ua.settle_attempt(row, {"prompt_tokens": 1, "completion_tokens": 1}, cost_usd=2.0, cost_final=True)

    def settled_meanwhile(source, function, *args, **kwargs):
        if not launched:
            other = threading.Thread(target=other_work)
            other.start()
            other.join(30)
        launched.append(True)  # the substrate's one retry of a refused send meets the same fence
        return launch(source, function, *args, **kwargs)
    monkeypatch.setattr(review_execution, "run_operation", settled_meanwhile)
    with ua.usage_scope(scope(2.0)):  # room when the choice is made and its START written
        text, result = _call(ctx, continue_seats=[{"seat_id": "s2", "operation_id": stopped["operation_id"]}])
    assert result.status == "ok", text
    now = _eventually(lambda: _participant(h)[1], lambda p: p.get("operation_state") == "custody_lost",
                      "the successor's outcome settling as unknown")
    assert launched and len(h.engine.turns) == 1, h.engine.turns[1:]
    ask, _ = _participant(h)
    token = load_record(h.drive, ask["record_id"])["rows"][0]["continuations"][-1]["invocation_id"]
    assert delegate_custody.invocation_record(h.drive, token)["state"] == "pending"  # key and exact bytes kept
    assert now.get("unresolved") and now["operation_id"] != stopped["operation_id"]


def test_a_stale_reply_of_the_stopped_operation_never_overwrites_the_continued_participant(plan_session, monkeypatch):
    from ouroboros.tools import plan_ask

    h = plan_session
    ctx = h.make_ctx()
    _write(ctx, ask=["s2"])
    stopped, _offers = _offered(h, ctx)
    _call(ctx, continue_seats=[{"seat_id": "s2", "operation_id": stopped["operation_id"]}])
    answered = _settled(h, "answered")
    ask, _ = _participant(h)
    _eventually(lambda: load_record(h.drive, ask["record_id"])["rows"][0], lambda row: row["status"] == "responded",
                "the ledger seat settling")  # the stale writes below meet a settled successor
    _eventually(lambda: answered["operation_id"] not in _live_operations(), bool,
                "the successor's worker finishing")  # its own "answered" line is not what is listened for below
    said = []
    monkeypatch.setattr(plan_ask, "_progress", lambda _ctx, text: said.append(text))
    for identity in ({"operation_id": stopped["operation_id"]}, {"operation_id": ""}, {}):  # stale, empty, missing
        stale = {"slot_id": "s2", "operation_state": "settled", "text": "", "error": "a late callback of the stopped run",
                 "model": "fake-review=fake-small", **identity}
        plan_ask.record_reply(ctx, state_root=h.drive, task_id="task-1", ask_id=ask["ask_id"], seat_id="s2", row=stale)
        plan_record.update_participant(h.drive, "task-1", ask_id=ask["ask_id"], seat_id="s2",
                                       facts={**identity, "status": "failed", "error": "late", "reply": None})
    _ask, after = _participant(h)
    assert (after["status"], after["operation_id"], after.get("reply")) == ("answered", answered["operation_id"], answered.get("reply"))
    assert not said, said  # nothing about the stopped operation reaches its author as news
    seat = load_record(h.drive, ask["record_id"])["rows"][0]
    assert seat["status"] == "responded" and seat["operation_id"] == answered["operation_id"]


# ---- a stopped seat's thread is the task's material: its START names it, never an answer --------------------------
# A stopped reply names no answered thread, and only an answered row continues into a next ask (``last_answer_row``);
# the thread the seat ran on is still this task's and still in the engine. Each test ends the task through the real
# writers and runs the step with its real live probe and queue census; the retention engine is the scripted mock.

PLACE = "review_thread:thread-1"


def _retention(h, engine):
    _publish_queue(h.drive)
    return rt.retire_finished_review_threads(h.drive, engine=engine)


def _stop(h, ctx, times=1):
    """The first ask stops; each further stop is an explicit continuation that stopped again. Nothing else continues."""
    _write(ctx, ask=["s2"])
    stopped, offers = _offered(h, ctx)
    for number in range(2, times + 1):
        h.engine.fates[f"run-{number}"] = "stop"
        text, result = _call(ctx, continue_seats=[{"seat_id": "s2", "operation_id": stopped["operation_id"]}])
        assert result.status == "ok", text
        before = stopped["operation_id"]
        _eventually(lambda: _participant(h)[1], lambda p: p["status"] == "failed" and p["operation_id"] != before,
                    "the continuation stopping again")
        stopped, offers = _offered(h, ctx)
    _eventually(_live_operations, lambda live: not live, "every review worker finishing")
    assert len(h.engine.turns) == times and {turn[0] for turn in h.engine.turns} == {"thread-1"}
    return stopped, offers


def _release(h, task_id="task-1"):
    return (read_document(h.drive, task_id).get(rt.RELEASES) or {}).get("thread-1", {})


@pytest.mark.parametrize("stops", [1, 2], ids=["first_stop", "stopped_again"])
def test_a_stopped_seat_thread_reaches_the_archive_and_keep_and_stays_a_failed_seat(plan_session, stops):
    h = plan_session
    engine = Engine(runs=[f"run-{number}" for number in range(1, stops + 1)])
    assert _retention(h, engine) == {"activated": True}
    ctx = h.make_ctx()
    stopped, offers = _stop(h, ctx, stops)
    assert stopped["status"] == "failed" and not stopped.get("review_thread_id")  # no answered thread
    assert [offer["operation_id"] for offer in offers] == [stopped["operation_id"]]  # still only an offer
    ask, _ = _participant(h)
    _row(h.drive, "task-1", "completed", tree="task-1")
    row = read_document(h.drive, "task-1")
    assert rt.review_threads(row) == {} and rt.seat_threads(h.drive, row) == (
        {"thread-1": [(ask["record_id"], "s2")]}, True)
    report = _retention(h, engine)
    assert (report["accepted"], report["waiting"], report["holds"]) == (1, 0, {}), report
    assert engine.calls[0] == ("export", "thread-1") and engine.purged
    release = _release(h)
    assert release["state"] == "accepted" and rt.read_thread_export(h.drive, "task-1", release["receipt"])["verified"]
    now = _participant(h)[1]
    assert (now["status"], now["review_thread_id"], now["operation_id"]) == ("failed", "", stopped["operation_id"])
    seat = load_record(h.drive, ask["record_id"])["rows"][0]
    assert seat["status"] != "responded" and "thread_export" in [ref["role"] for ref in seat["historical_source_refs"]]
    answer = _keep(h.drive, "task-1", keep=False, source=KEEP)
    assert PLACE in answer["retired"] and answer["releases"] == {PLACE: "accepted_pending_removal"}


@pytest.mark.parametrize("gap", ["incomplete_evidence", "closure_misses_a_run"])
def test_a_stopped_seat_thread_whose_export_is_not_whole_keeps_its_originals(plan_session, gap):
    """Discovery widens what is looked at, never what may go: an unqualified native format, or a closure that does not
    name the turn that stopped again, is retained as a named hold and nothing is asked of the engine's retire route."""
    h = plan_session
    engine = Engine(runs=("run-1", "run-2") if gap == "incomplete_evidence" else ("run-1",))
    if gap == "incomplete_evidence":
        engine.coverage, engine.gaps = "partial", [{"code": "native_format_unqualified", "subject": "s", "message": "m"}]
    assert _retention(h, engine) == {"activated": True}
    _stop(h, h.make_ctx(), 2)
    _row(h.drive, "task-1", "completed", tree="task-1")
    report = _retention(h, engine)
    code = "export_partial" if gap == "incomplete_evidence" else "closure_identity_mismatch"
    assert report["holds"] == {code: 1} and report["accepted"] == 0, report
    assert not [kind for kind, _ in engine.calls if kind in ("item", "retire")] and not engine.purged
    assert _release(h)["state"] == "held" and _release(h)["holds"] == [code]
    answer = _keep(h.drive, "task-1", keep=False, source=KEEP)
    assert PLACE in answer["retained"] and answer["releases"] == {PLACE: "held"}


def test_a_keep_before_any_pass_names_a_stopped_seat_thread_and_wins(plan_session, monkeypatch):
    h = plan_session
    engine = Engine()
    assert _retention(h, engine) == {"activated": True}
    _stop(h, h.make_ctx())
    _row(h.drive, "task-1", "completed", tree="task-1")
    told = outside_store(json.loads(_tool_keep(h.drive, task="task-1")), h.drive, "task-1")
    assert told["keep"] is True and PLACE in told["retained"] and told["releases"] == {PLACE: "unrecorded"}, told
    report = _retention(h, engine)
    assert report["holds"] == {"owner_keep": 1} and engine.calls == [] and not _release(h), report
    route = outside_store(_route_keep(h.drive, monkeypatch, keep=False, task="task-1"), h.drive, "task-1")
    assert route["status"] == "released" and PLACE in route["retained"], route
    assert _retention(h, engine)["accepted"] == 1 and _release(h)["state"] == "accepted"


def test_a_stopped_seat_thread_from_before_activation_stays_in_the_engine_and_keep_names_it(plan_session):
    h = plan_session
    _stop(h, h.make_ctx())
    engine = Engine()
    report = _retention(h, engine)  # the code arrives after that run started; custody holds it, so the pass walks
    assert report["activated"] and report["tasks"] == 0 and report["waiting"] == 0, report
    assert not (report["holds"] or report["errors"] or report["observed"]), report  # the walk waits for ``taken``
    from ouroboros import maintenance_jobs
    from ouroboros.maintenance_retirement import JOB

    # The ordinary pass alone: the one historical walk, which releases such a thread once, is recorded over here
    # (its own tests: tests/test_historical_retirement.py).
    maintenance_jobs.record(h.drive, JOB, historical_walk={"done_at": "2026-11-09T00:00:00+00:00", "waiting": []})
    _row(h.drive, "task-1", "completed", tree="task-1")
    report = _retention(h, engine)
    assert report["holds"] == {"predates_activation": 1} and report["waiting"] == 0, report
    assert engine.calls == [] and not _release(h) and not engine.purged
    answer = _keep(h.drive, "task-1", keep=False, source=KEEP)
    assert PLACE in answer["retained"] and answer["releases"] == {PLACE: "unrecorded"}


def test_a_recorded_continuation_never_carried_holds_the_stopped_seat_thread(plan_session, monkeypatch):
    """Its START is written and pending, its participant never reopened: the ended task's thread stays until that
    start resolves, as for any other pending start of the tree."""
    h = plan_session
    engine = Engine(runs=("run-1", "run-2"))
    assert _retention(h, engine) == {"activated": True}
    ctx = h.make_ctx()
    stopped, _offers = _stop(h, ctx)
    reopen = plan_record.reopen_participant
    monkeypatch.setattr(plan_record, "reopen_participant", lambda *_a, **_k: (_ for _ in ()).throw(
        OSError("process ended before the reopen")))
    text, result = _call(ctx, continue_seats=[{"seat_id": "s2", "operation_id": stopped["operation_id"]}])
    monkeypatch.setattr(plan_record, "reopen_participant", reopen)
    assert result.code == "TOOL_ERROR" and "PLAN_CONTINUATION_UNSENT" in text, text
    _row(h.drive, "task-1", "completed", tree="task-1")
    report = _retention(h, engine)
    assert report["holds"] == {"custody_open": 1} and report["waiting"] == 1, report
    assert engine.calls == [] and not _release(h) and not engine.purged


def test_a_seat_still_pending_keeps_nobody_waiting_until_its_settlement_names_the_task_again(plan_session):
    """A continuation carried and then lost: the seat is pending and unresolved, for as long as nothing settles it.
    Keep names its thread, no pass reads the engine or holds the task for it, and the settlement's write takes it up."""
    h = plan_session
    engine = Engine()
    assert _retention(h, engine) == {"activated": True}
    stopped, _offers = _stop(h, h.make_ctx())
    ask, _ = _participant(h)
    lost = {"operation_id": "review_continue_lost", "status": "pending", "unresolved": True,
            "superseded_operation_ids": [stopped["operation_id"]]}  # as ``continued_row`` carries it
    plan_record.reopen_participant(h.drive, "task-1", ask_id=ask["ask_id"], seat_id="s2",
                                   supersedes=stopped["operation_id"], facts=lost)
    _row(h.drive, "task-1", "completed", tree="task-1")
    report = _retention(h, engine)
    assert (report["waiting"], report["holds"], report["errors"], engine.calls) == (0, {}, [], []), report
    answer = _keep(h.drive, "task-1", keep=False, source=KEEP)
    assert PLACE in answer["retained"] and answer["releases"] == {PLACE: "unrecorded"}
    assert rt.seat_threads(h.drive, read_document(h.drive, "task-1"), settled_only=True) == ({}, True)
    plan_record.update_participant(h.drive, "task-1", ask_id=ask["ask_id"], seat_id="s2", facts={
        "operation_id": "review_continue_lost", "status": "failed", "unresolved": False, "error": "never came back"})
    assert _retention(h, engine)["accepted"] == 1 and _release(h)["state"] == "accepted"
    assert _participant(h)[1]["status"] == "failed"


def test_a_stopped_seat_thread_waits_for_the_original_and_the_continued_tree(plan_session):
    from ouroboros.owner_continue import claim_on_predecessor, mark_claim_admitted

    h = plan_session
    engine = Engine()
    assert _retention(h, engine) == {"activated": True}
    _stop(h, h.make_ctx())
    _row(h.drive, "child-1", "scheduled", parent="task-1", tree="task-1")  # a native child: no queue row of its own
    _row(h.drive, "task-1", "cancelled", tree="task-1", cancel_origin={"source": "", "reason": "server_shutdown"})
    report = _retention(h, engine)
    assert report["holds"] == {"tree_unsettled": 1} and report["waiting"] == 1 and engine.calls == [], report
    _row(h.drive, "child-1", "running", parent="task-1", tree="task-1")
    _row(h.drive, "child-1", "completed", parent="task-1", tree="task-1")
    assert _retention(h, engine)["holds"] == {"continuable": 1} and engine.calls == []  # the owner can still Continue
    claim_on_predecessor(h.drive, "task-1", "nonce-1", {"successor_task_id": "task-2"})
    mark_claim_admitted(h.drive, "task-1", "nonce-1")
    _row(h.drive, "task-2", "running", tree="task-2")
    _row(h.drive, "child-2", "scheduled", parent="task-2", tree="task-2")
    _row(h.drive, "task-2", "completed", tree="task-2")
    report = _retention(h, engine)
    assert report["holds"] == {"continued_tree_unsettled": 1} and engine.calls == [] and not _release(h), report
    _row(h.drive, "child-2", "running", parent="task-2", tree="task-2")
    _row(h.drive, "child-2", "completed", parent="task-2", tree="task-2")
    assert _retention(h, engine)["accepted"] == 1 and _release(h)["state"] == "accepted"


def test_a_continued_seat_that_answers_names_its_own_thread_and_reads_no_start(plan_session, monkeypatch):
    from ouroboros import delegate_invocation

    h = plan_session
    engine = Engine(runs=("run-1", "run-2"))
    assert _retention(h, engine) == {"activated": True}
    ctx = h.make_ctx()
    stopped, _offers = _stop(h, ctx)
    text, result = _call(ctx, continue_seats=[{"seat_id": "s2", "operation_id": stopped["operation_id"]}])
    assert result.status == "ok", text
    answered = _settled(h, "answered")
    assert answered["review_thread_id"] == "thread-1"
    ask, _ = _participant(h)
    _eventually(lambda: load_record(h.drive, ask["record_id"])["rows"][0], lambda row: row["status"] == "responded",
                "the ledger seat settling")
    _eventually(_live_operations, lambda live: not live, "every review worker finishing")
    _row(h.drive, "task-1", "completed", tree="task-1")
    reads = []
    monkeypatch.setattr(delegate_invocation, "operation_record", lambda *args: reads.append(args))
    row = read_document(h.drive, "task-1")
    assert rt.seat_threads(h.drive, row) == ({"thread-1": [(ask["record_id"], "s2")]}, True) and reads == []
    assert _retention(h, engine)["accepted"] == 1 and _release(h)["state"] == "accepted"


def test_a_start_that_cannot_be_read_is_unknown_never_gone_or_retained(plan_session, monkeypatch):
    from ouroboros import delegate_invocation, delegate_pending, store

    h = plan_session
    engine = Engine()
    assert _retention(h, engine) == {"activated": True}
    _stop(h, h.make_ctx())
    _row(h.drive, "task-1", "completed", tree="task-1")
    monkeypatch.setattr(delegate_pending, "request_body", lambda *_a, **_k: None)  # its stored body is unreadable
    report = _retention(h, engine)
    assert report["holds"] == {"thread_start_unreadable": 1} and report["waiting"] == 0, report
    assert engine.calls == [] and not _release(h)
    answer = _keep(h.drive, "task-1", keep=True, source=KEEP)
    assert answer["unknown"] == ["review_threads"] and answer["keep"] is True and answer["releases"] == {}, answer
    owner_keep.set_owner_keep(h.drive, "task-1", keep=False, source=KEEP)

    def busy(*_a, **_k):
        raise store.StoreBusy("the store is held")

    monkeypatch.setattr(delegate_invocation, "operation_record", busy)
    assert owner_keep.set_owner_keep(h.drive, "task-1", keep=False, source=KEEP)["unknown"] == ["review_threads"]
    report = _retention(h, engine)  # the one failed read keeps the task asked, and is reported
    assert report["waiting"] == 1 and len(report["errors"]) == 1 and "StoreBusy" in report["errors"][0], report
