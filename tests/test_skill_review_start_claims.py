"""One Skills choice owns one first send. A hold preserves it for its author;
a refusal can release it only if another controller has not entered the handoff."""
from __future__ import annotations

import time
from contextlib import ExitStack, contextmanager
from datetime import timedelta
from functools import partial
from threading import Event
from unittest.mock import patch

import httpx
import pytest

from ouroboros import claudexor_daemon, deadline_utils, delegate_custody, delegate_invocation as inv
from ouroboros import delegate_engine_claims as claims, owner_pause, review_custody, review_ledger
from ouroboros import review_session_custody, review_state, review_substrate, usage_accounting as usage
from ouroboros import skill_lifecycle_queue, skill_review, skill_review_runner as runner
from ouroboros.review_continuation import continuable_seats
from ouroboros.review_execution import ReviewRouteUnavailable
from ouroboros.review_operation import bind_review_operation, controller_identity
from ouroboros.review_projection import ledger_record_panel
from ouroboros.review_records import ReviewSlot, reported_review_cost
from ouroboros.review_seat_outcome import read_review_producer_receipt
from ouroboros.review_session_custody import REVIEW_START_LOOKUP_ONLY
from ouroboros.skill_loader import load_review_state
from ouroboros.task_results import write_task_result
from ouroboros.tools import review_helpers, review_subject
from ouroboros.tools.registry import ToolContext
from ouroboros.tools.skill_exec import _handle_review_skill
from tests._claim_engine_shared import BASE, ClaimEngine, RegistrationClaimEngine, _continued_review
from tests._private_scratch import use_synthetic_temp_parent
from tests._review_session_route_shared import _deciding_operation, _successor
from tests._skill_review_shared import _until, server_bus as _server_bus, skill_door as _skill_door
from tests._usage_store_testing import ledger_rows
from tests.review_pool_rosters import pool_seat

server_bus, skill_door = _server_bus, _skill_door
URL = "/api/skills/weather/review"


def _card_row(door, record_id):
    skills = door.client.get("/api/extensions").json()["skills"]
    history = next(skill for skill in skills if skill["name"] == "weather")["skill_review"]["history"]
    return next(row for row in history if row.get("record_id") == record_id)


class _ReviewEngine(RegistrationClaimEngine):
    """One HTTP store for both the original stopped run and the selected successor."""

    on_poll = None

    def __call__(self, request):
        if request.url.path == "/v2/handshake":
            reply = super().__call__(request).json()
            return httpx.Response(200, json={**reply, "engine": {"version": "6.8.0"}})
        if request.url.path == "/v2/harnesses":
            return httpx.Response(200, json={"harnesses": [
                {"id": "fake-review", "manifest": {"capabilities": {"json_schema_output": True}}}]})
        if request.url.path == "/v2/agent-capabilities":
            return httpx.Response(200, json={"harnesses": [{
                "id": "fake-review", "enabled": True, "status": "ok",
                "accessProfilesSupported": ["readonly", "workspace_write"]}]})
        return super().__call__(request)

    def create(self, key, body):
        job = self.pending[key]["job"] = self.accept(key, body, state="succeeded" if self.commands else "failed")
        return httpx.Response(200, json={**self._handle(job), "storeId": self.store})

    def _detail(self, job):
        detail = super()._detail(job)
        summary = detail["summary"]
        summary.update(effectiveAccess=self.commands[job]["body"]["access"], model="fake-small")
        if job == "job-1":
            summary.update(failure={"code": "credential_pool_exhausted", "safeMessage": "Account limit reached"},
                           resumable={"cause": "pool_exhausted", "carriers": ["native"]})
            detail["primaryOutput"] = {"text": "Partial review", "truncated": False}
        else:
            if self.on_poll:
                observe, self.on_poll = self.on_poll, None
                observe()  # the run is bound but the page has not received its answer
            summary["outputConformance"] = "passed"
            detail["primaryOutput"] = {"text": '{"findings": []}', "truncated": False}
        return detail


@pytest.fixture
def engine(skill_door, tmp_path, monkeypatch):
    use_synthetic_temp_parent(tmp_path, monkeypatch)
    engine = _ReviewEngine(tmp_path)
    engine.before_create_reply = engine.create
    monkeypatch.setattr(delegate_custody, "_CUSTODY", {})
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", engine.gateway)
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **kw: engine.gateway())
    monkeypatch.setenv("OUROBOROS_REVIEW_MODEL_TIMEOUT_SEC", "600")
    yield engine
    # A regression can leave the real background waiter running after HTTP returned.
    job = runner.read_review_job(skill_door.drive, "weather")
    if job.get("status") == "running":
        runner._mark_review_job_timeout(skill_door.drive, "weather", job["content_hash"],
                                        job_id=job["job_id"], reason="test teardown")
    _until(skill_lifecycle_queue.local_skill_reviews_settled, timeout=25)


def _finished_job(door, reply):
    # Only the flag means the waiter still owns the job. A stopped review's final
    # status is also "pending", and another plain Review could buy a new round.
    if reply.get("pending"):
        _until(skill_lifecycle_queue.local_skill_reviews_settled, what="skill review delivery")
    job = runner.read_review_job(door.drive, "weather")
    assert (job["job_id"], job["record_id"]) == (reply["job_id"], reply["record_id"])
    assert job["finished_at"] and not job["wave_pending"]
    assert not skill_lifecycle_queue.lifecycle_job_reserved(job["job_id"])
    if not reply.get("pending"):
        assert reply["status"] == job["review_status"]
    return job


def _stopped(door, engine, access):
    door.pool(pool_seat("review-s", "fake-review=fake-small", kind="agent_session", access=access), api=False)
    first = door.client.post(URL, json={}).json()
    _finished_job(door, first)
    record_id = first["record_id"]
    saved = _card_row(door, record_id)
    [offer] = saved["continuable_seats"]
    [(original, _, body)] = engine.creates
    assert offer["run_id"] == "run-1" and body["access"] == access and engine.pending[original]["job"] == "job-1"
    wave = review_ledger.load_record(door.drive, record_id)["review_wave_id"]
    choice = {"review_reference": {k: saved[k] for k in ("record_id", "content_hash")},
              "continue_seats": [{k: offer[k] for k in ("seat_id", "operation_id")}]}
    return first, offer, wave, choice


def _check_bill(door, engine, record_id, wave):
    [attempt] = review_state.load_state(door.drive).filter_attempts(tool_name="review_skill")
    assert attempt.paid and attempt.review_record_id == record_id
    assert [(row["run_id"], row["review_wave_id"], row["cost_usd"]) for row in ledger_rows(door.drive)] == [
        (run["run"], wave, run["spend"]) for run in engine.commands.values()]


@pytest.mark.parametrize("fault, retry", [
    ("handoff-write", "Continue"), ("handoff-write", "Try again"),
    ("start-write", "Try again"), ("pause-store-busy", "Continue"),
    ("gateway", "Continue"), ("capabilities", "Try again"),
    ("billing-unread", "Continue"), ("store-busy", "Try again"),
    ("admission-busy", "Continue"), ("lease-held", "Try again"), ("ledger-busy", "Continue"),
])
def test_skills_retry_before_first_handoff(skill_door, engine, monkeypatch, fault, retry):
    """Keep the process and its waiter alive. Only another press can send the saved choice."""
    from ouroboros import delegate_resume, execution_domain, review_execution, store
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.tools import review_change_custody as collection

    door = skill_door
    first, offer, wave, choice = _stopped(door, engine, "readonly")
    record_id = first["record_id"]
    [(original, _, _)] = engine.creates
    emit, failed = delegate_custody.emit, []
    write = delegate_custody.record_start_requested
    never_handed_off = review_session_custody.never_handed_off

    def interrupt_start(root, **kwargs):
        if "handoff" in kwargs:
            return write(root, **kwargs)
        failed.append(kwargs["invocation_id"])
        if fault == "pause-store-busy":
            raise owner_pause.OwnerPauseRefused("owner_pause_before_review_launch", held=True)
        if fault == "billing-unread":
            raise usage.BillingAuthorityUnavailable("busy")
        raise store.StoreBusy("busy")

    def unread_handoff(root, invocation):
        # Only Pause's recheck fails. The executor already verified the empty reservation.
        with patch.object(delegate_custody, "invocation_record", side_effect=store.StoreBusy("busy")):
            return never_handed_off(root, invocation)

    def interrupt_write(root, kind, payload, **kwargs):
        # The choice writes START with handoff=unsent. Fail only the executor's admission of that same key.
        if ((fault == "handoff-write" and kind == delegate_custody.START_HANDOFF and not failed)
                or (fault == "start-write" and kind == delegate_custody.START_REQUESTED and "handoff" not in payload)):
            failed.append(payload["invocation_id"])
            return False
        return emit(root, kind, payload, **kwargs)

    admit, own = delegate_resume._admit_start, collection._own_pending_continuation

    @contextmanager
    def interrupt_admission(root, task, key, **kwargs):
        failed.append(key)
        if fault == "admission-busy":
            with patch.object(inv, "_read", side_effect=store.StoreBusy("busy")), admit(root, task, key, **kwargs):
                yield
        else:
            assert not hold.enter_context(claims._send_lease(root, key))
            with admit(root, task, key, **kwargs):
                yield

    def interrupt_recheck(ctx, attempt, identity, slot, token, invocation):
        failed.append(token)
        with patch.object(review_ledger, "load_record", side_effect=store.StoreBusy("busy")):
            return own(ctx, attempt, identity, slot, token, invocation)

    with monkeypatch.context() as gap, ExitStack() as hold:
        if fault == "gateway":
            hold.enter_context(patch.object(execution_domain, "seat_gateway",
                                            side_effect=ClaudexorUnavailable("daemon_unreachable", "offline")))
        elif fault == "capabilities":
            hold.enter_context(patch.object(review_execution, "review_route_capabilities",
                                            side_effect=ReviewRouteUnavailable("busy", code="route_unavailable")))
        elif fault in {"billing-unread", "store-busy", "pause-store-busy"}:
            gap.setattr(delegate_custody, "record_start_requested", interrupt_start)
            if fault == "pause-store-busy":
                gap.setattr(review_session_custody, "never_handed_off", unread_handoff)
        elif fault in {"handoff-write", "start-write"}:
            gap.setattr(delegate_custody, "emit", interrupt_write)
        elif fault == "ledger-busy":
            gap.setattr(collection, "_own_pending_continuation", interrupt_recheck)
        else:
            gap.setattr(delegate_resume, "_admit_start", interrupt_admission)
        pending = door.client.post(URL, json=choice).json()
    record = review_ledger.load_record(door.drive, record_id)
    [decision] = record["rows"][0]["continuations"]
    key = decision["invocation_id"]
    receipt = read_review_producer_receipt(door.drive, record["task_id"], decision["operation_id"])
    if fault == "ledger-busy":
        assert receipt is None
    else:
        _, (_, payload, _) = receipt
        actor = payload["producer_outcome"]
        assert actor["failure_code"] == {"admission-busy": delegate_resume.BUSY, "lease-held": "engine_claim_sender_active",
                                         "gateway": "daemon_unreachable", "capabilities": "route_unavailable",
                                         "billing-unread": "billing_authority_unavailable", "store-busy": "",
                                         "start-write": "start_request_row_unwritable",
                                         "pause-store-busy": REVIEW_START_LOOKUP_ONLY,
                                         "handoff-write": "review_continuation_handoff_unrecorded"}[fault]
        assert actor["recovery_binding"]["pending_invocation_id"] == payload["usage"]["pending_invocation_id"] == key
        assert (actor["operation_state"], payload["usage"].get("engine_claim")) == ("in_flight", "unknown")
    assert pending["pending"] and pending["total_usd"] is None
    _until(skill_lifecycle_queue.local_skill_reviews_settled, timeout=25, what="release of the unsent job")
    assert failed == ([] if fault in {"gateway", "capabilities"} else [key]) and record["state"] == "pending"
    start = delegate_custody.invocation_record(door.drive, key)
    assert inv.start_is_unsent(start) and start[inv.CLAIM] is None
    assert decision["operation_id"] not in review_custody._NO_RESEND.values()
    assert not skill_lifecycle_queue.lifecycle_job_reserved(pending["job_id"])
    # The card offers Try again for a failed job. Its history must not offer a new
    # continuation of the same stopped run while the previous choice is still open.
    skills = door.client.get("/api/extensions").json()["skills"]
    card = next(skill["skill_review"] for skill in skills if skill["name"] == "weather")
    current = card["current"]
    assert (current["job_id"], current["lifecycle_status"], current["review_status"]) == (
        pending["job_id"], "failed", "pending")
    from ouroboros.skill_review_history import review_history_detail
    history = card["history"][-1]
    detail = review_history_detail(door.drive, "weather", record_id)
    assert not history.get("continuable_seats")
    assert history["job_status"] == detail["job_status"] == "failed"
    assert history["terminal_reason"] == current["terminal_reason"] == skill_review.CONTINUATION_RETRY
    assert current["terminal_reason"] in detail["markdown"]
    assert record["cost"] == {"usd": engine.commands["job-1"]["spend"], "unknown": True}
    assert len(engine.creates) == len(engine.pending) == engine.claim_requests.count(BASE + "/runs") == 1

    repaired = door.client.post(URL, json=choice if retry == "Continue" else {}).json()
    assert repaired["job_id"] != pending["job_id"]
    job = _finished_job(door, repaired)
    assert (job["record_id"], job["wave_id"], job["review_status"]) == (record_id, wave, "clean")
    assert review_history_detail(door.drive, "weather", record_id)["job_status"] == "completed"
    record = review_ledger.load_record(door.drive, record_id)
    [seat] = record["rows"]
    assert record["state"] == "settled" and seat["operation_id"] == decision["operation_id"]
    assert seat["continuations"] == [decision] and seat["status"] == "responded"
    assert [k for k, _, _ in engine.creates] == [original, key]
    assert engine.creates[1][2] == start["request"] and start["request"]["continueFrom"] == offer["run_id"]
    assert door.client.post(URL, json=choice).json()["status"] == "clean"
    assert len(engine.creates) == len(engine.pending) == engine.claim_requests.count(BASE + "/runs") == 2
    assert not engine.settle_requests
    _check_bill(door, engine, record_id, wave)


def test_lost_claim_issue_returns_the_choice_without_reissuing_it(skill_door, engine):
    door = skill_door
    first, offer, wave, choice = _stopped(door, engine, "readonly")
    record_id = first["record_id"]

    def lost(key):
        raise httpx.ReadTimeout("claim issuance reply lost")

    engine.after_issue = lost
    pending = door.client.post(URL, json=choice).json()
    assert pending["pending"]
    [decision] = review_ledger.load_record(door.drive, record_id)["rows"][0]["continuations"]
    key = decision["invocation_id"]
    start = delegate_custody.invocation_record(door.drive, key)
    assert start["handoff"] == inv.HANDOFF_ENTERED and start[inv.CLAIM_RETURNED] is True and start[inv.CLAIM] is None
    _until(skill_lifecycle_queue.local_skill_reviews_settled, timeout=25, what="release after lost issue")
    _card_row(door, record_id)
    assert delegate_custody.invocation_record(door.drive, key) == start and start["state"] == "pending"
    assert not skill_lifecycle_queue.lifecycle_job_reserved(pending["job_id"])
    engine.after_issue = None
    # Only an active request can close the empty claim. The old key is never sent again.
    job = _finished_job(door, door.client.post(URL, json=choice).json())
    assert job["record_id"] == record_id and job["wave_id"] == wave
    assert delegate_custody.invocation_record(door.drive, key)["state"] == "failed_definite"
    assert not engine.settle_requests and len(engine.pending) == 2 and len(engine.creates) == 1
    [again] = _card_row(door, record_id)["continuable_seats"]
    assert again["operation_id"] == decision["operation_id"] and again["continues_run"] == offer["run_id"]
    choice["continue_seats"] = [{k: again[k] for k in ("seat_id", "operation_id")}]
    assert _finished_job(door, door.client.post(URL, json=choice).json())["review_status"] == "clean"
    assert len(engine.creates) == 2 and engine.creates[-1][0] != key
    _check_bill(door, engine, record_id, wave)


def test_join_of_retry_waits_for_its_live_answer_over_an_earlier_hold(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from ouroboros import review_live_join, review_wave
    from ouroboros.review_dispatch import review_operation_binding
    from ouroboros.review_records import ReviewActorRecord, ReviewRequest, ReviewRouteKind, ReviewSlot

    request = ReviewRequest(surface="multi_model_review", goal="review", task_id="api_skill_review",
                            retry_key="retry", reconcile_only=True)
    slot = ReviewSlot("s", "fake-small", route=ReviewRouteKind.AGENT_SESSION)
    row = dict(operation_id="review_continue_seat", operation_state="in_flight", pending_invocation_id="key")
    op = row["operation_id"]
    binding = review_operation_binding(request, slot, op)
    hold = ReviewActorRecord("s", slot.model, "error", operation_id=op, operation_state="in_flight",
                             recovery_binding=binding, usage={"engine_claim": "unknown", "pending_invocation_id": "key"})
    monkeypatch.setattr(review_custody, "recover_review_producer", lambda *_: hold)
    live = review_custody.ActiveReviewAttempt(binding["request_key"], op, recovery_binding=binding)
    monkeypatch.setitem(review_custody._ACTIVE, live.key, live)
    ctx = SimpleNamespace(drive_root=tmp_path, _review_frozen_rows={request.surface: {"s": row}},
                          _review_live_join_only=review_live_join.recorded_live_review_attempt(request, slot, row))
    assert ctx._review_live_join_only is live

    def answer(wave, entry):
        live.actor = ReviewActorRecord("s", slot.model, "ok", raw_text="fresh", operation_id=op)
        live.event.set()
        live.returned.set()

    monkeypatch.setattr(review_wave.ReviewWave, "register", answer)
    [actor] = review_custody.run_custodied_review_slots(request=request, slots=[slot], usage_ctx=ctx,
        task_id=request.task_id, usage_meta={}, review_usage_scope=None, run_slot=pytest.fail, error_actor=pytest.fail)
    assert actor.raw_text == "fresh"


def test_a_reserved_start_cannot_release_the_waiter_for_another_open_seat(tmp_path, monkeypatch):
    record = dict(task_id="api_skill_review", review_wave_id="wave", state="pending", rows=[])
    starts = {}
    for seat in ("a", "b"):
        choice = dict(operation_id=f"op-{seat}", surface="multi_model_review", invocation_id=f"key-{seat}")
        record["rows"].append(dict(seat_id=seat, status="pending", operation_id=choice["operation_id"],
                                   continuations=[choice]))
        request = dict(choice, task_id=record["task_id"], slot_id=seat, idempotency_key=choice["invocation_id"],
                       review_wave_id="wave", **{inv.MODE: True})
        starts[choice["invocation_id"]] = (dict(state="pending", request=request, handoff=inv.HANDOFF_UNSENT,
                                                **{inv.CLAIM: None}), {})
    monkeypatch.setattr(inv, "snapshot", lambda root, keys: {key: starts[key] for key in keys})
    assert skill_review._waiting_for_first_send(tmp_path, record)
    other, _ = starts["key-b"]
    returned = {**other, "handoff": inv.HANDOFF_ENTERED, inv.CLAIM_RETURNED: True}
    starts["key-b"] = returned, {}
    assert skill_review._waiting_for_first_send(tmp_path, record)
    for start, bound in (
        (None, {}), (other, {"run": {}}), ({**other, "handoff": inv.HANDOFF_ENTERED}, {}),
        ({**other, inv.CLAIM: {"claim_id": "claimed"}}, {}), ({k: v for k, v in other.items() if k != inv.CLAIM}, {}),
        ({**other, "request": {**other["request"], "operation_id": "another"}}, {}),
        (returned, {"run": {}}), ({**returned, "run_id": "run"}, {}), ({**returned, inv.RECEIPT: {}}, {}),
        ({**returned, inv.CLAIM: {"claim_id": "issued"}}, {}), ({**returned, inv.CLAIM_RETURNED: 1}, {}),
        ({**returned, "resume_decisions": {"task": "accepted"}}, {}),
    ):
        starts["key-b"] = start, bound
        assert not skill_review._waiting_for_first_send(tmp_path, record)
    starts["key-b"] = other, {}
    record["rows"][1].pop("continuations")
    assert not skill_review._waiting_for_first_send(tmp_path, record)


@pytest.mark.parametrize("interruption, repair", [
    (fault, retry) for fault in ("old-collector", "handoff-write")
    for retry in ("Continue", "Review", "Review-after-expiry", "Review-after-unread")
] + [("pause", "Review-after-unread")])
def test_reserved_successor_survives_lookup_only_receipt_after_restart(
        skill_door, engine, monkeypatch, repair, interruption):
    door = skill_door
    first, _, wave, choice = _stopped(door, engine, "readonly")
    [(original, _, _)] = engine.creates
    record_id = first["record_id"]
    send = review_substrate.run_review_request

    def old_collector(request, **kwargs):
        # Before #6789 the Skills-page author passed no first-send right. Let the real
        # executor write its lookup-only receipt over the newly reserved START.
        kwargs["usage_ctx"]._review_continuation_first_send_only = False
        return send(request, **kwargs)

    emit, failed, release = delegate_custody.emit, [], Event()

    def fail_handoff(root, kind, payload, **kwargs):
        if interruption == "pause" and kind == delegate_custody.START_REQUESTED and "handoff" not in payload:
            failed.append(payload["invocation_id"])
            raise owner_pause.OwnerPauseRefused("owner_pause_before_review_launch", held=True)
        if kind == delegate_custody.START_HANDOFF:
            failed.append(payload["invocation_id"])
            return False
        return emit(root, kind, payload, **kwargs)

    def interrupted(*args):
        release.wait(25)
        raise RuntimeError("test: waiter stopped after publishing its pending job")

    with monkeypatch.context() as old:
        old.setattr(review_custody, "_NO_RESEND", {})
        if interruption in {"handoff-write", "pause"}:
            old.setattr(delegate_custody, "emit", fail_handoff)
        else:
            old.setattr(review_substrate, "run_review_request", old_collector)
        old.setattr(skill_review, "await_skill_review_record", interrupted)
        try:
            pending = door.client.post(URL, json=choice).json()
            assert pending["pending"]
            joined = door.client.post(URL, json=choice).json()
            assert joined["pending"] and joined["job_id"] == pending["job_id"]
        finally:
            release.set()
        _until(skill_lifecycle_queue.local_skill_reviews_settled, timeout=25)
        record = review_ledger.load_record(door.drive, record_id)
        [decision] = record["rows"][0]["continuations"]
        op, key = decision["operation_id"], decision["invocation_id"]
        _, (_, payload, _) = _until(lambda: read_review_producer_receipt(door.drive, record["task_id"], op),
                                    what="pending start receipt")
        actor = payload["producer_outcome"]
        assert (actor["operation_state"], actor["recovery_binding"]["pending_invocation_id"]) == ("in_flight", key)
        if interruption == "pause":
            assert failed == [key] and actor["failure_code"] == "owner_pause_before_review_launch"
            assert not payload["usage"].get("engine_claim")
        elif interruption == "handoff-write":
            assert failed == [key] and actor["failure_code"] == "review_continuation_handoff_unrecorded"
            assert payload["usage"]["engine_claim"] == "unknown"
        else:
            assert actor["failure_code"] == REVIEW_START_LOOKUP_ONLY
            _until(lambda: op in review_custody._NO_RESEND.values(), what="lookup-only receipt")

        def worker_gone():
            with review_custody._ACTIVE_LOCK:
                return all(entry.operation_id != op for entry in review_custody._ACTIVE.values())

        _until(worker_gone, what="the original review worker to leave")

    monkeypatch.setattr(delegate_custody, "_CUSTODY", {})
    start = delegate_custody.invocation_record(door.drive, key)
    assert inv.start_is_unsent(start) and start[inv.CLAIM] is None
    expired = repair == "Review-after-expiry"
    if expired:
        end = deadline_utils.parse_deadline_ts(start["generation_end_at"])
        assert end and end > deadline_utils.utc_now()
        later = end + timedelta(seconds=1)
        monkeypatch.setattr(deadline_utils, "utc_now", lambda: later)
        monkeypatch.setattr(review_custody, "utc_now", lambda: later)
    _card_row(door, record_id)
    assert len(engine.creates) == len(engine.pending) == engine.claim_requests.count(BASE + "/runs") == 1
    if repair == "Review-after-unread":
        from ouroboros import review_operation

        rechecks = []

        def unread_on_recheck(request, **kwargs):
            # The collector saw the exact receipt. Only the worker's recheck cannot open it.
            reservation = getattr(kwargs["usage_ctx"], "_review_reserved_lookup", None)
            assert kwargs["usage_ctx"]._review_continuation_first_send_only
            with patch.object(review_operation, "read_review_producer_receipt", side_effect=OSError("busy")):
                result = send(request, **kwargs)
            [gap] = result.actors
            rechecks.append((reservation and reservation[:2], gap["failure_code"], gap["operation_state"]))
            return result

        with patch.object(review_substrate, "run_review_request", unread_on_recheck):
            unread = door.client.post(URL, json=choice).json()
        assert rechecks == [(None if interruption == "pause" else (op, key), review_operation.UNREAD_OUTCOME, "in_flight")]
        assert unread["pending"] and _settled_job(door)["review_status"] == "pending"
        assert review_ledger.load_record(door.drive, record_id)["state"] == "pending"
        assert delegate_custody.invocation_record(door.drive, key) == start
        assert len(engine.creates) == len(engine.pending) == engine.claim_requests.count(BASE + "/runs") == 1
        pending = unread
    repaired = door.client.post(URL, json=choice if repair == "Continue" else {}).json()
    assert repaired["job_id"] != pending["job_id"]
    job = _finished_job(door, repaired)
    assert (job["record_id"], job["wave_id"]) == (record_id, wave)
    record = review_ledger.load_record(door.drive, record_id)
    [seat] = record["rows"]
    assert record["state"] == "settled" and seat["operation_id"] == op
    expected = [original] if expired else [original, key]
    assert [k for k, _, _ in engine.creates] == expected
    if expired:
        assert job["review_status"] == "pending"
        closed = delegate_custody.invocation_record(door.drive, key)
        assert (closed["state"], closed[inv.CLAIM], closed["run_id"], seat["operation_state"], seat["failure_code"]) == (
            "failed_definite", None, "", "not_dispatched", "continuation_window_ended")
        assert inv.never_entered(closed) and closed["generation_end_at"] == start["generation_end_at"]
        assert closed["request"] == start["request"]
        # An open attempt traps the next plain Review on this same lost seat.
        assert not review_state.load_state(door.drive).get_active_attempts()
    else:
        assert job["review_status"] == "clean" and seat["status"] == "responded"
        assert door.client.post(URL, json=choice).json()["status"] == "clean"
    assert len(engine.creates) == len(engine.pending) == engine.claim_requests.count(BASE + "/runs") == len(expected)
    assert not engine.settle_requests
    _check_bill(door, engine, record_id, wave)
    if expired:
        # This is a separate choice after the old job finished. Never POST to poll a pending job.
        fresh = _finished_job(door, door.client.post(URL, json={}).json())
        assert fresh["review_status"] == "clean" and fresh["record_id"] != record_id and fresh["wave_id"] != wave
        [(prior, _, _), (new, _, body)] = engine.creates
        assert prior == original and new not in {original, key} and "continueFrom" not in body
        assert [row["review_wave_id"] for row in ledger_rows(door.drive)] == [wave, fresh["wave_id"]]


def test_only_the_selected_commit_successor_can_use_a_foreign_reservation(tmp_path, monkeypatch):
    """Exercise the shared collector's send boundary with a real owner Continue chain."""
    from types import SimpleNamespace

    from ouroboros import review_live_join, review_operation
    from ouroboros.tools import review_change_custody as collection

    ctx = SimpleNamespace(budget_drive_root=tmp_path)
    _successor(SimpleNamespace(ctx=ctx), tmp_path, "origin", tmp_path)
    ctx._pending_review_attempt = SimpleNamespace(task_id="origin", review_record_id="record")
    op, key, surface = "review_continue_seat", "reserved", "multi_model_review"
    row = {"operation_id": op, "operation_state": "in_flight", "pending_invocation_id": key}
    ctx._review_frozen_rows = {surface: {"seat": row}}
    decision = dict(operation_id=op, invocation_id=key, surface=surface, holder_task_id=ctx.task_id)
    record = dict(task_id="origin", surface="commit_gate", rows=[dict(row, seat_id="seat", continuations=[decision])])
    start = dict(task_id="origin", state="pending", surface=surface, slot_id="seat", operation_id=op,
                 idempotency_key=key, handoff=inv.HANDOFF_UNSENT, **{inv.CLAIM: None, inv.MODE: True})
    actor = SimpleNamespace(operation_id=op, operation_state="in_flight", usage={"engine_claim": "unknown"},
                            response_ref={"digest": "original"})
    monkeypatch.setattr(review_ledger, "load_record", lambda *_: record)
    monkeypatch.setattr(delegate_custody, "invocation_record", lambda *_: start)
    monkeypatch.setattr(collection, "recorded_commit_assignment", lambda *_: (SimpleNamespace(), SimpleNamespace()))
    monkeypatch.setattr(review_live_join, "recorded_live_review_attempt", lambda *_: None)
    monkeypatch.setattr(review_operation, "recover_review_producer", lambda *a, **kw: actor)
    monkeypatch.setattr(review_operation, "collect_recorded_review_actor", lambda *a, **kw: {})
    monkeypatch.setattr(review_substrate, "run_review_request", lambda *a, usage_ctx, **kw: SimpleNamespace(
        actors=[{"late_result_pending": True, "proof": usage_ctx._review_reserved_lookup}]))

    def collect(*chosen):
        ctx._review_continuation_seats = chosen
        return collection.collect_recorded_commit_actor(ctx, surface, "seat", "wave").get("proof")

    assert collect() is None and collect("different") is None
    assert collect(op) == (op, key, actor.response_ref)
    start.pop(inv.CLAIM)
    assert collect(op) is None
    start[inv.CLAIM] = None
    ctx._review_read_only = True
    assert collect(op) is None
    ctx._review_read_only = False
    decision["invocation_id"] = "other"
    assert collect(op) is None
    decision["invocation_id"] = key
    record["surface"] = "skill"
    assert collect(op) is None
    record["surface"], decision["holder_task_id"] = "commit_gate", "origin"
    assert collect(op) is None
    ctx.task_id = decision["holder_task_id"] = "unrelated"
    assert collect(op) is None


@pytest.mark.parametrize("access, outcome", [
    ("workspace_write", "created"), ("readonly", "lost"), ("readonly", "refused"), ("readonly", "expired"),
])
def test_skills_continue_claims_its_successor_once(skill_door, engine, monkeypatch, access, outcome):
    door = skill_door
    first, offer, wave, choice = _stopped(door, engine, access)
    [(original, _, body)] = engine.creates
    saved = choice["review_reference"]
    record_id = first["record_id"]

    during = []
    if outcome == "created":
        engine.on_poll = lambda: during.append((_card_row(door, record_id), door.client.post(URL, json=choice).json()))
    elif outcome == "lost":
        engine.before_create_reply = None  # ClaimEngine accepts, then loses the create reply
    elif outcome == "refused":
        engine.before_create_reply = lambda *_: httpx.Response(
            429, json={"code": "subscription_window_exhausted", "message": "Window spent"})
    else:  # The original window closes during the successor's connection, before its START.
        later = deadline_utils.utc_now() + timedelta(hours=1)

        def slow_connection():
            client = engine.gateway()
            monkeypatch.setattr(deadline_utils, "utc_now", lambda: later)
            return client

        monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", slow_connection)

    reply = door.client.post(URL, json=choice).json()
    job = _finished_job(door, reply)
    record = review_ledger.load_record(door.drive, record_id)
    [seat] = record["rows"]
    [decision] = seat["continuations"]
    key = decision["invocation_id"]
    start = delegate_custody.invocation_record(door.drive, key)
    expected = [original] if outcome == "expired" else [original, key]
    assert [k for k, _, _ in engine.creates] == expected, (
        job["status"], job["wave_pending"], record["state"], seat["operation_state"], (start or {}).get("handoff"))
    assert job["record_id"] == record_id and job["wave_id"] == wave == record["review_wave_id"]
    assert job["job_id"] != first["job_id"] and record["state"] == "settled"
    assert (seat["seat_id"], decision["supersedes"], decision["origin_invocation_id"]) == (
        offer["seat_id"], offer["operation_id"], original)
    if outcome != "expired":
        assert (start["review_wave_id"], start["slot_id"], start["operation_id"]) == (
            wave, offer["seat_id"], decision["operation_id"])
        assert engine.creates[1][2] == start["request"] and start["request"]["continueFrom"] == offer["run_id"]
        assert start[inv.CLAIM]["claim_id"] == engine.pending[key]["echo"]["claimId"]
    if outcome == "expired":
        assert start is None and seat["operation_state"] == "not_dispatched"
        assert seat["failure_code"] == "continuation_window_spent"
    elif outcome == "refused":
        assert start["state"] == "failed_definite" and not start["run_id"] and engine.pending[key]["sealed"]
        assert start[inv.RECEIPT]["status"] == "refused" and start[inv.CLAIM_FAILURE]["status_code"] == 429
        assert seat["usd"] is None and seat["failure_details"]["claim_resolution"]["cost_kind"] == "unknown"
    else:
        assert (start["state"], start["run_id"], seat["status"]) == ("started", "run-2", "responded")
        state = load_review_state(door.drive, "weather")
        assert (state.status, state.record_id, state.content_hash) == ("clean", record_id, saved["content_hash"])
        if outcome == "created":
            [(reading, joined)] = during
            assert reading["job_status"] == "running" and joined["pending"] and joined["job_id"] == job["job_id"]
            assert start["request"]["execution"]["workspaceRoot"] == body["execution"]["workspaceRoot"]

    again = door.client.post(URL, json=choice).json()
    read = _card_row(door, record_id)
    status = "clean" if outcome in ("created", "lost") else "pending"
    assert again["record_id"] == record_id and read["status"] == again["status"] == job["review_status"] == status
    assert not again.get("pending") and read["job_status"] == "completed"
    assert [k for k, _, _ in engine.creates] == expected and engine.claim_requests.count(BASE + "/runs") == len(expected)
    assert engine.settle_requests == ([(key, None)] if outcome in ("lost", "refused") else [])
    assert len(engine.commands) == (2 if status == "clean" else 1)
    _check_bill(door, engine, record_id, wave)


def _settled_job(door):
    """A review may answer pending while its waiter still writes: read the job only after that waiter left."""
    _until(skill_lifecycle_queue.local_skill_reviews_settled, timeout=25, what="the end of the skill review's job")
    return runner.read_review_job(door.drive, "weather")


def _released(door, record_id, code):
    """The refused start closed as never sent, and with it the seat, the record, the job and the skill's lane."""
    job, record = _settled_job(door), review_ledger.load_record(door.drive, record_id)
    [seat] = record["rows"]
    decision = seat["continuations"][-1]
    start = delegate_custody.invocation_record(door.drive, decision["invocation_id"])
    assert (start["state"], start[inv.CLAIM], start["run_id"]) == ("failed_definite", None, "")
    assert (seat["operation_state"], seat["failure_code"]) == ("not_dispatched", code)
    _, (_, receipt, _) = read_review_producer_receipt(door.drive, record["task_id"], decision["operation_id"])
    actor = receipt["producer_outcome"]
    assert (actor["operation_state"], actor["failure_code"], receipt["usage"]["engine_claim"]) == (
        "not_dispatched", code, "unsent")
    assert not receipt["usage"].get("pending_invocation_id") and not actor["late_result_pending"]
    assert reported_review_cost(receipt["usage"]) == seat["usd"] == 0.0
    assert decision["operation_id"] not in review_custody._NO_RESEND.values()
    assert record["state"] == "settled" and not job["wave_pending"] and job["finished_at"]
    assert not skill_lifecycle_queue.lifecycle_job_reserved(job["job_id"])
    assert _card_row(door, record_id)["job_status"] == "completed"
    return record, decision


@pytest.mark.parametrize("after_mark", [False, True], ids=["before-handoff", "before-issue"])
def test_budget_refusal_releases_the_unsent_skill_review(skill_door, engine, monkeypatch, after_mark):
    import server

    door, task = skill_door, "skill-author"
    door.pool(pool_seat("review-s", "fake-review=fake-small", kind="agent_session", access="readonly"), api=False)
    system = server.app.app.state.repo_dir
    ctx = ToolContext(repo_dir=system, system_repo_dir=system, drive_root=door.drive, task_id=task)
    ctx.task_lifecycle_bound, ctx.task_attempt = True, 1
    write_task_result(door.drive, task, "running", root_task_id=task, task_attempt=1)

    def payer(limit):
        return usage.usage_scope(usage.UsageScope(drive_root=door.drive, task_id=task, root_task_id=task, root_limit_usd=limit))

    with payer(3):
        _handle_review_skill(ctx, skill="weather")
        # A concurrent call on the original payer settles while this continuation is preparing.
        other = usage.reserve_attempt(usage.AttemptRequest(model="test/m1", provider="test", reservation_usd=0.5))
        usage.mark_dispatched(other)
    first = _settled_job(door)
    record_id = first["record_id"]
    reference = {k: first[k] for k in ("record_id", "content_hash")}
    [original] = continuable_seats(review_ledger.load_record(door.drive, record_id))

    def choose(offer):
        _handle_review_skill(ctx, skill="weather", review_reference=reference,
                             continue_seats=[{k: offer[k] for k in ("seat_id", "operation_id")}])

    check, seen = review_session_custody._check_review_send, []

    def spend(invocation, *args, claim_egress=False):
        if not seen and claim_egress == after_mark:
            key = invocation.retry_state["pending_invocation_id"]
            seen.append(delegate_custody.invocation_record(door.drive, key)["handoff"])
            usage.settle_attempt(other, {"prompt_tokens": 1, "completion_tokens": 1}, cost_usd=3, cost_final=True)
        return check(invocation, *args, claim_egress=claim_egress)

    monkeypatch.setattr(review_session_custody, "_check_review_send", spend)
    with payer(3):
        choose(original)
    record, decision = _released(door, record_id, "continuation_budget_insufficient")
    assert seen == [inv.HANDOFF_ENTERED if after_mark else inv.HANDOFF_UNSENT]

    with payer(30):
        choose(original)  # the old press buys nothing
        assert len(engine.creates) == engine.claim_requests.count(BASE + "/runs") == 1 and not engine.settle_requests
        [offer] = continuable_seats(record)
        assert offer["operation_id"] == decision["operation_id"] and offer["continues_run"] == original["run_id"]
        assert offer["cost_so_far"] == original["cost_so_far"] == {"usd": engine.commands["job-1"]["spend"], "unknown": False}
        choose(offer)
    assert len(engine.creates) == engine.claim_requests.count(BASE + "/runs") == 2
    assert engine.creates[-1][2]["continueFrom"] == original["run_id"]
    assert _card_row(door, record_id)["status"] == "clean"


@pytest.mark.parametrize("prior", ["priced", "engine-refusal", "subscription"])
def test_unread_budget_before_issue_keeps_the_bill_of_the_previous_operations(skill_door, engine, monkeypatch, prior):
    door = skill_door
    if prior == "subscription":
        monkeypatch.setattr(engine, "accept", partial(engine.accept, spend=None))
    first, original, _, choice = _stopped(door, engine, "readonly")
    record_id = first["record_id"]
    if prior == "engine-refusal":
        engine.before_create_reply = lambda *_: httpx.Response(
            429, json={"code": "subscription_window_exhausted", "message": "Window spent"})
        door.client.post(URL, json=choice)
        _settled_job(door)
        [offer] = _card_row(door, record_id)["continuable_seats"]
        choice["continue_seats"] = [{key: offer[key] for key in ("seat_id", "operation_id")}]
    before = review_ledger.load_record(door.drive, record_id)
    wave = ledger_record_panel(before)["cost"]
    if prior == "subscription":
        assert wave == {"usd": None, "seats": {"usd": 0, "subscription": 1, "unknown": 0}}
    check = review_session_custody._check_review_send

    def lose_budget(*args, claim_egress=False):
        if claim_egress:
            monkeypatch.setattr(review_helpers, "review_wave_budget_gate", lambda *_a, **_k: {
                "reason": "billing_authority_unavailable"})
        return check(*args, claim_egress=claim_egress)

    monkeypatch.setattr(review_session_custody, "_check_review_send", lose_budget)
    door.client.post(URL, json=choice)
    record, decision = _released(door, record_id, "continuation_billing_authority_unavailable")
    assert decision["invocation_id"] not in engine.pending
    [seat] = record["rows"]
    assert seat["prior_operations"][0]["usd"] == engine.commands["job-1"]["spend"]
    if prior == "engine-refusal":
        refused = seat["prior_operations"][1]
        assert refused["usd"] is None and refused["failure_details"]["claim_resolution"]["cost_kind"] == "unknown"
    [again] = _card_row(door, record_id)["continuable_seats"]
    assert again["continues_run"] == original["run_id"]
    assert record["cost"] == before["cost"]
    if prior == "subscription":
        assert again["cost_so_far"] == original["cost_so_far"]
    else:
        assert again["cost_so_far"] == record["cost"] == {
            "usd": engine.commands["job-1"]["spend"], "unknown": prior == "engine-refusal"}
    panel = ledger_record_panel(record)
    [actor] = panel["actors"]
    assert actor["cost"] == {"kind": "usd", "usd": 0.0}
    assert panel["cost"] == wave


@pytest.mark.parametrize("fault, code", [("pause", "owner_pause_before_review_launch"),
                                         ("reader", "review_subject_unavailable")])
def test_own_handoff_closed_before_claim_issue_needs_no_lookup(tmp_path, monkeypatch, fault, code):
    engine = ClaimEngine(tmp_path)
    task, key, _, run, _ = _continued_review(tmp_path, engine, monkeypatch)
    state = {"pending_invocation_id": key}
    check = review_session_custody._check_review_send

    def changed(*args):
        raise ValueError("live index moved")

    def interrupt(*args, claim_egress=False):
        if claim_egress:
            if fault == "pause":
                owner_pause.install_fence(tmp_path, task, request_id="before-issue")
            else:
                monkeypatch.setattr(review_subject, "require_live_index_reader", changed)
        return check(*args, claim_egress=claim_egress)

    monkeypatch.setattr(review_session_custody, "_check_review_send", interrupt)
    with owner_pause.review_episode(task), pytest.raises(ReviewRouteUnavailable) as refused:
        run(state)
    start = delegate_custody.invocation_record(tmp_path, key)
    assert (start["state"], start["handoff"], start[inv.CLAIM]) == ("failed_definite", inv.HANDOFF_ENTERED, None)
    assert not engine.claim_requests and not state.get("pending_invocation_id")
    assert refused.value.engine_claim == "unsent" and not refused.value.held_before_send
    assert refused.value.code == code
    # After restart only the closed invocation may remain, without the sender's receipt.
    slot = ReviewSlot(slot_id=start["slot_id"], model="test")
    actor, _ = review_session_custody.pending_claim_observation(
        tmp_path, None, slot, state, start["operation_id"], start, decide=False, usage_ctx=None)
    assert actor.operation_state == "not_dispatched" and reported_review_cost(actor.usage) == 0.0


def test_closed_window_releases_the_unsent_choice_of_the_skills_page(skill_door, engine, monkeypatch):
    """The page's press has no task budget: what ends it is the original window, closed while its send was prepared."""
    door = skill_door
    first, _, _, choice = _stopped(door, engine, "readonly")
    later = deadline_utils.utc_now() + timedelta(hours=1)
    check, seen = review_session_custody._check_review_send, []

    def expire(invocation, end, root, *args, **kwargs):
        if not seen:
            key = invocation.retry_state["pending_invocation_id"]
            seen.append(delegate_custody.invocation_record(door.drive, key)["handoff"])
            monkeypatch.setattr(deadline_utils, "utc_now", lambda: later)
            end = time.monotonic()
        return check(invocation, end, root, *args, **kwargs)

    monkeypatch.setattr(review_session_custody, "_check_review_send", expire)
    door.client.post(URL, json=choice)
    _released(door, first["record_id"], "continuation_window_ended")
    row = _card_row(door, first["record_id"])
    assert seen == [inv.HANDOFF_UNSENT] and not row.get("continuable_seats")
    assert [gap["reason"] for gap in row["continuation_unavailable"]] == ["window_spent"]
    again = door.client.post(URL, json=choice).json()  # the old press buys nothing
    assert again["record_id"] == first["record_id"] and again["status"] == "pending" and not again.get("pending")
    assert len(engine.creates) == engine.claim_requests.count(BASE + "/runs") == 1 and not engine.settle_requests


@pytest.mark.parametrize("paused, admission", [(True, None), (False, {"reason": "billing_authority_unavailable"})],
                         ids=["author-paused", "budget-unread"])
def test_a_hold_before_the_handoff_keeps_the_start_for_its_author(tmp_path, monkeypatch, paused, admission):
    """Neither a Pause nor an unread budget ends the choice: the same start is still sent once afterwards."""
    claim_engine = ClaimEngine(tmp_path)
    _, key, _, run, _ = _continued_review(tmp_path, claim_engine, monkeypatch)
    state = {"pending_invocation_id": key}
    with monkeypatch.context() as held, bind_review_operation(_deciding_operation(root=tmp_path, paused=paused)):
        held.setattr(review_helpers, "review_wave_budget_gate", lambda *_a, **_k: admission)
        with pytest.raises(ReviewRouteUnavailable) as refused:
            run(state)
    assert refused.value.code == ("review_continuation_author_paused" if paused
                                  else "continuation_billing_authority_unavailable")
    assert refused.value.engine_claim == "unknown" and state["pending_invocation_id"] == key
    assert inv.start_is_unsent(delegate_custody.invocation_record(tmp_path, key)) and not claim_engine.claim_requests
    assert run(state)["run_id"] == "run-1" and [sent for sent, _, _ in claim_engine.creates] == [key]


@pytest.mark.parametrize("entered", ["before-admission", "before-closing"])
def test_a_refused_sender_never_closes_the_handoff_another_controller_entered(tmp_path, monkeypatch, entered):
    """The send lease is local to a process. Another one can enter the handoff while this one prepares, or after this
    one's final refusal released the lock. That start is no longer this sender's to close."""
    claim_engine = ClaimEngine(tmp_path)
    task, key, _, run, _ = _continued_review(tmp_path, claim_engine, monkeypatch)
    state, other = {"pending_invocation_id": key}, {**controller_identity(), "session": "another controller"}

    def overtaken(step):
        def call(*args, **kwargs):
            assert delegate_custody.emit(tmp_path, delegate_custody.START_HANDOFF, {
                "invocation_id": key, "task_id": task, inv.CLAIM_SENDER: other})
            return step(*args, **kwargs)
        return call

    if entered == "before-admission":
        monkeypatch.setattr(review_session_custody, "prepare_continuation_send",
                            overtaken(review_session_custody.prepare_continuation_send))
    else:
        monkeypatch.setattr(review_helpers, "review_wave_budget_gate", lambda *_a, **_k: {
            "binding_axis": "root", "limit_usd": 1.0, "known_usd": 1.0})
        monkeypatch.setattr(claims, "_close_local_unsent", overtaken(claims._close_local_unsent))
    with pytest.raises(ReviewRouteUnavailable) as refused:
        run(state)
    assert refused.value.code == ("review_continuation_handoff_unknown" if entered == "before-admission"
                                  else "continuation_budget_insufficient")
    start = delegate_custody.invocation_record(tmp_path, key)
    assert (start["state"], start["handoff"], start[inv.CLAIM]) == ("pending", inv.HANDOFF_ENTERED, None)
    assert refused.value.engine_claim == "unknown" and state["pending_invocation_id"] == key and not claim_engine.claim_requests


@pytest.mark.parametrize("blocked", ["sender-active", "closure-unconfirmed"])
def test_expiry_alone_cannot_close_a_reserved_start(tmp_path, monkeypatch, blocked):
    engine = ClaimEngine(tmp_path)
    _, key, _, run, reads = _continued_review(tmp_path, engine, monkeypatch, window_sec=-1)
    state = {"pending_invocation_id": key}
    start = delegate_custody.invocation_record(tmp_path, key)
    engine.paths.clear()
    if blocked == "sender-active":
        with claims._send_lease(tmp_path, key) as held, pytest.raises(ReviewRouteUnavailable) as refused:
            assert not held
            run(state)
        assert refused.value.code == "engine_claim_sender_active"
    else:
        emit = delegate_custody.emit

        def refuse_write(root, kind, facts):
            return False if kind == delegate_custody.START_UNSENT else emit(root, kind, facts)

        monkeypatch.setattr(delegate_custody, "emit", refuse_write)
        with pytest.raises(ReviewRouteUnavailable) as refused:
            run(state)
        assert refused.value.code == "continuation_window_ended"
    assert refused.value.engine_claim == "unknown" and state["pending_invocation_id"] == key
    assert delegate_custody.invocation_record(tmp_path, key) == start
    assert engine.paths == [("POST", "/v2/handshake")] and not engine.claim_requests and not reads


@pytest.mark.parametrize("fault", ["expired-before-create", "lost-replies"])
def test_idle_skill_job_after_saved_claim(skill_door, engine, monkeypatch, fault):
    """Only the next active request can settle the saved claim, even after its sender returned."""
    from ouroboros.skill_review_history import review_history_detail

    door = skill_door
    first, _, wave, choice = _stopped(door, engine, "readonly")
    record_id = first["record_id"]
    expired = fault == "expired-before-create"
    if expired:
        check = review_session_custody._check_review_send

        def expire(invocation, end, *args, claim_egress=False):
            if claim_egress and len(engine.pending) == 2:
                end = time.monotonic()  # the engine issued the claim during the original window
            return check(invocation, end, *args, claim_egress=claim_egress)

        monkeypatch.setattr(review_session_custody, "_check_review_send", expire)
    else:
        def lost(observe):
            raise httpx.ReadTimeout("claim settlement unavailable")

        engine.before_create_reply = None  # accepted, but the create reply was lost too
        engine.before_settle_reply = lost

    pending = door.client.post(URL, json=choice).json()
    record = review_ledger.load_record(door.drive, record_id)
    [decision] = record["rows"][0]["continuations"]
    key = decision["invocation_id"]
    start = delegate_custody.invocation_record(door.drive, key)
    assert pending["pending"] and start[inv.CLAIM]["claim_id"] == engine.pending[key]["echo"]["claimId"]
    assert start[inv.CLAIM_RETURNED] is True and start["state"] == "pending" and not start["run_id"]
    job = _settled_job(door)
    assert job["status"] == "failed" and not job["wave_pending"] and job["review_status"] == "pending"
    assert not skill_lifecycle_queue.lifecycle_job_reserved(pending["job_id"])
    history = _card_row(door, record_id)
    detail = review_history_detail(door.drive, "weather", record_id)
    assert history["job_status"] == detail["job_status"] == "failed"
    reason = history["terminal_reason"]
    assert reason == job["terminal_reason"] and reason in detail["markdown"]
    assert reason and reason != skill_review.CONTINUATION_RETRY and not history.get("continuable_seats")
    assert delegate_custody.invocation_record(door.drive, key) == start and not engine.pending[key]["sealed"]
    assert review_ledger.load_record(door.drive, record_id)["state"] == "pending" and record["cost"]["unknown"]
    decisions = [k for k, observe in engine.settle_requests if not observe]
    assert decisions == ([] if expired else [key])
    assert len(engine.creates) == (1 if expired else 2)

    engine.before_settle_reply = None
    repaired = _finished_job(door, door.client.post(URL, json={} if expired else choice).json())
    assert repaired["record_id"] == record_id and repaired["wave_id"] == wave
    assert repaired["review_status"] == ("pending" if expired else "clean")
    assert engine.pending[key]["sealed"] is expired
    assert [k for k, observe in engine.settle_requests if not observe] == [*decisions, key]
    assert len(engine.creates) == (1 if expired else 2) and engine.claim_requests.count(BASE + "/runs") == 2
    assert _card_row(door, record_id)["job_status"] == "completed"
    _check_bill(door, engine, record_id, wave)


@pytest.mark.parametrize("retry", ["author", "page"])
def test_idle_skill_job_retry_belongs_to_the_task(skill_door, engine, monkeypatch, retry):
    import json
    import server
    from ouroboros.skill_review_history import review_history_detail

    door, task = skill_door, "skill-author"
    door.pool(pool_seat("review-s", "fake-review=fake-small", kind="agent_session", access="readonly"), api=False)
    system = server.app.app.state.repo_dir
    ctx = ToolContext(repo_dir=system, system_repo_dir=system, drive_root=door.drive, task_id=task)
    ctx.task_lifecycle_bound, ctx.task_attempt = True, 1
    write_task_result(door.drive, task, "running", root_task_id=task, task_attempt=1)
    emit = delegate_custody.emit

    def hold(root, kind, payload, **kwargs):
        return False if kind == delegate_custody.START_HANDOFF else emit(root, kind, payload, **kwargs)

    with usage.usage_scope(usage.UsageScope(drive_root=door.drive, task_id=task, root_task_id=task)):
        _handle_review_skill(ctx, skill="weather")
        original = _settled_job(door)
        record_id = original["record_id"]
        [offer] = continuable_seats(review_ledger.load_record(door.drive, record_id))
        choice = dict(review_reference={k: original[k] for k in ("record_id", "content_hash")},
                      continue_seats=[{k: offer[k] for k in ("seat_id", "operation_id")}])
        with monkeypatch.context() as held:
            held.setattr(delegate_custody, "emit", hold)
            text = _handle_review_skill(ctx, skill="weather", **choice)
        job = _settled_job(door)
        assert job["status"] == "failed" and len(engine.creates) == 1
        reason = job["terminal_reason"]
        assert reason and reason != skill_review.CONTINUATION_RETRY
        with patch.object(inv, "snapshot", side_effect=AssertionError("history reopened start custody")):
            assert _card_row(door, record_id)["terminal_reason"] == reason
        replacement = {"skill": "weather", "job_id": "replacement", "status": "completed"}
        with patch.object(runner, "read_review_job", return_value=replacement):
            assert review_history_detail(door.drive, "weather", record_id)["job_status"] == "pending"
        if retry == "author":
            reference = json.loads(text.rsplit("Review reference: ", 1)[1].splitlines()[0])
            _handle_review_skill(ctx, skill="weather", review_reference=reference, continue_seats=choice["continue_seats"])
            resumed = _settled_job(door)
            assert (resumed["record_id"], resumed["review_status"]) == (record_id, "clean")
            assert len(engine.creates) == 2 and engine.creates[-1][2]["continueFrom"] == offer["run_id"]
            return
        fresh = _finished_job(door, door.client.post(URL, json={}).json())
        assert fresh["record_id"] != record_id and len(engine.creates) == 2
        assert _card_row(door, record_id)["job_status"] != "running"
