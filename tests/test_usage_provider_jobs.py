"""One sender, one usage row: a remote queue receipt says nothing final about answer or price."""

import asyncio
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import model_wait, owner_pause, route_health, usage_accounting as ua, usage_store
from ouroboros._usage_response import BYOK_COST_BASIS
from ouroboros._usage_wait import receiver_abandonable
from ouroboros.gateways.video_api import VideoAPIError, _attach_receipt
from ouroboros.observability import read_call_payload
from ouroboros.route_inspection import _empirical_route_stats
from ouroboros.task_results import write_task_result
from ouroboros.task_store import put_handoffs
from ouroboros.tool_custody import owner_proof
from supervisor.tree_census import conflicting_writers, model_handoffs


@pytest.fixture
def request_job(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    return ua.AttemptRequest(model="openrouter@work::vendor/model", provider="openrouter", connection="work",
                             connection_revision="api:work#rev", drive_root=tmp_path, task_id="job-owner", root_task_id="job-owner",
                             reservation_usd=1.5, global_limit_usd=100, allow_live_fetch=False,
                             category="video_generation", prompt_count_basis="", provider_reported_cost_only=True,
                             provider_receipt_binding={"api_surface": "video_generation", "recipient": "synthetic-bound"})


def _stats(req):
    return _empirical_route_stats(req.drive_root, provider=req.provider, model_candidates=(req.model,),
                                  connection=req.connection, period="24h")


def _row(attempt):
    with usage_store.read(attempt.drive_root) as txn:
        return txn.attempt(attempt.attempt_id)


@pytest.mark.parametrize("status,price", [("completed", 0.53), ("failed", 0.13), ("cancelled", 0), ("expired", None)])
def test_pending_then_revision_checked_terminal_receipt(request_job, monkeypatch, status, price):
    req = request_job
    observations, reservations = [], []
    monkeypatch.setattr(route_health, "observe_attempt_outcome",
                        lambda attempt, **facts: observations.append((attempt.attempt_id, facts["accepted"])))
    submission = {"id": "one", "status": "pending", "usage": {"cost": 0}}
    with ua.physical_attempt_limit(1), ua.capture_attempt_ids() as sent:
        job = ua.execute_physical_attempt(req, lambda: ua.ProviderJob(submission, status="pending"),
                                          before_dispatch=reservations.append,
                                          extractor=lambda value: pytest.fail("a queue receipt is not a bill"))
        attempt, = reservations
        assert job is submission and ua.last_physical_attempt_capture().state == "unresolved"
        row = _row(attempt)
        assert row["provider_job_status"] == "pending" and row["state"] == "unresolved"
        assert row["local_response_ended"] is True
        assert not observations and "physical_failure" not in row and row.get("cost_usd") is None
        assert ua.usage_projection(req.drive_root)["unresolved_upper_bound_usd"] == 1.5
        stats = _stats(req)
        assert stats["unresolved_calls"] == 1 and not (stats["accepted_calls"] or stats["failed_calls"])
        terminal = {"id": "one", "status": status}
        settled = ua.settle_attempt(attempt, {"prompt_tokens": 9, "response_provider": "upstream"},
                                    cost_usd=price, cost_final=price is not None, job_status=status,
                                    token_source=terminal, expected_revision=row["revision"])
        assert settled["state"] == "settled" and settled["provider_job_status"] == status
        assert settled["cost_usd"] == price and settled["cost_final"] is (price is not None)
        assert settled["settle_reason"] == "late_receipt" and settled["task_id"] == req.task_id
        accepted = status == "completed"
        if accepted:
            assert "physical_failure" not in settled
        else:
            assert settled["physical_failure"]["stage"] == "response_body_error"
            assert settled["physical_failure"]["evidence_ref"]
        # A stale observer cannot write failure metadata, clear a refusal or replace the first bill.
        late = "failed" if accepted else "completed"
        assert ua.settle_attempt(attempt, cost_usd=8, cost_final=True, job_status=late,
                                 token_source={"id": "one", "status": late}, expected_revision=row["revision"]) == settled
        assert not observations  # Video job completion does not clear or poison Chat connection health.
        assert sent == [attempt.attempt_id] and _row(attempt) == settled
    stats = _stats(req)
    assert stats["cost"] == price and stats["settled_calls"] == stats["calls"] == 1
    for view in (stats, stats["by_upstream"][0]):
        assert (view["accepted_calls"], view["failed_calls"], view["unresolved_calls"]) == (int(accepted), int(not accepted), 0)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("status", ["completed", "failed", "in_progress"])
def test_job_response_is_explicit_and_unwrapped_for_async_senders(request_job, status, asynchronous):
    job = {"id": "two", "status": status}
    received, reservations = [], []

    def send():
        return ua.ProviderJob(job, status=status)

    async def send_async():
        return send()

    def extract(value):
        received.append(value)
        return {}, None, False

    options = dict(before_dispatch=reservations.append, extractor=extract)
    reply = (asyncio.run(ua.execute_physical_attempt_async(request_job, send_async, **options)) if asynchronous
             else ua.execute_physical_attempt(request_job, send, **options))
    assert reply is job and received == ([] if status == "in_progress" else [job])
    row = _row(reservations[0])
    assert row["provider_job_status"] == status
    assert ("physical_failure" in row) is (status == "failed")
    stats = _stats(request_job)
    assert (stats["accepted_calls"], stats["failed_calls"], stats["unresolved_calls"]) == (
        int(status == "completed"), int(status == "failed"), int(status == "in_progress"))
    # The same JSON alone is not authoritative. It leaves ordinary request accounting unchanged.
    ua.execute_physical_attempt(request_job, lambda: job, before_dispatch=reservations.append, extractor=extract)
    ordinary = _row(reservations[1])
    assert ordinary["state"] == "settled" and "provider_job_status" not in ordinary and "local_response_ended" not in ordinary


@pytest.mark.parametrize("status,body", [
    pytest.param("pending", {"status": "pending"}, id="pending-without-id"),
    pytest.param("completed", {"status": "completed"}, id="terminal-without-id"),
    pytest.param("completed", {"id": "job-123", "status": "pending"}, id="terminal-status-mismatch"),
    pytest.param(None, {"id": "job-123", "status": "completed"}, id="untyped-response"),
])
def test_only_a_matching_typed_job_receipt_is_response_end_evidence(request_job, status, body):
    attempts = []

    def fail_accounting(_):
        raise OSError("synthetic post-response accounting failure")

    reply = ua.ProviderJob(body, status) if status else body
    assert ua.execute_physical_attempt(request_job, lambda: reply, before_dispatch=attempts.append,
                                       extractor=fail_accounting) is body
    row = _row(attempts[0])
    assert row["state"] == "unresolved" and row.get("cost_usd") is None
    assert "local_response_ended" not in row and "provider_job_status" not in row


@pytest.mark.parametrize("basis", [None, BYOK_COST_BASIS], ids=["retail", "byok"])
def test_unpriced_terminal_after_abandonment_accepts_a_later_bill_not_another_answer(request_job, basis):
    req = request_job
    attempts = []
    ua.execute_physical_attempt(req, lambda: ua.ProviderJob({"id": "one", "status": "pending"}, "pending"),
                                before_dispatch=attempts.append)
    attempt, = attempts
    price = {"attempt_id": attempt.attempt_id, "provider": req.provider, "binding": req.provider_receipt_binding,
             "cost_usd": 0.97, "evidence_ref": "fixture:bill"}
    if basis is not None:
        price["cost_basis"] = basis
    pending = _row(attempt)
    assert ua.apply_provider_price_receipt(req.drive_root, attempt.attempt_id, price,
                                           expected_revision=pending["revision"])["status"] == "ineligible"
    assert _row(attempt) == pending
    ua.terminalize_abandoned_attempt(attempt, reason="owner_task_terminal")
    row = _row(attempt)
    assert _stats(req)["unresolved_calls"] == 1
    with pytest.raises(ValueError, match="matching terminal"):
        ua.settle_attempt(attempt, token_source={"status": "pending"}, job_status="completed",
                          expected_revision=row["revision"])
    assert _row(attempt) == row
    settled = ua.settle_attempt(attempt, token_source={"status": "completed"}, job_status="completed",
                                expected_revision=row["revision"])
    assert settled["cost_usd"] is None and _stats(req)["accepted_calls"] == 1
    assert ua.apply_provider_price_receipt(req.drive_root, attempt.attempt_id, price,
                                           expected_revision=row["revision"])["status"] == "stale"
    assert ua.apply_provider_price_receipt(req.drive_root, attempt.attempt_id,
            {**price, "binding": dict(price["binding"], recipient="changed")},
            expected_revision=settled["revision"])["status"] == "ineligible"
    assert _row(attempt) == settled
    assert ua.apply_provider_price_receipt(req.drive_root, attempt.attempt_id, price,
                                           expected_revision=settled["revision"])["status"] == "applied"
    paid = _row(attempt)
    assert paid["provider_price_receipt"] == {**price, "prior": {"state": "settled", "settle_reason": "late_receipt"}}
    assert paid["provider_job_status"] == settled["provider_job_status"] == "completed"
    assert paid["local_response_ended"] is settled["local_response_ended"] is True
    assert ua.apply_provider_price_receipt(req.drive_root, attempt.attempt_id, price)["status"] == "duplicate"
    assert ua.apply_provider_price_receipt(req.drive_root, attempt.attempt_id,
                                           {**price, "cost_usd": 0.31})["status"] == "conflict"
    stats = _stats(req)
    assert stats["cost"] == 0.97 and stats["accepted_calls"] == stats["calls"] == 1


def test_create_settlement_keeps_the_basis_of_a_complete_byok_bill(request_job):
    attempts = []
    reply = {"id": "one", "status": "completed"}
    counters = {"completion_tokens": 6, "cost_basis": BYOK_COST_BASIS}
    received = ua.execute_physical_attempt(request_job, lambda: ua.ProviderJob(reply, "completed"),
                                           before_dispatch=attempts.append, extractor=lambda _: (counters, 0.45, True))
    row = _row(attempts[0])
    assert received is reply and row["provider_job_status"] == "completed"
    assert (row["state"], row["cost_usd"], row["cost_final"], row["cost_basis"]) == (
        "settled", 0.45, True, BYOK_COST_BASIS)


@pytest.mark.parametrize("status,write_fails", [
    pytest.param("pending", False, id="pending-write"),
    pytest.param("pending", True, id="pending-fallback"),
    pytest.param("completed", True, id="completed-fallback"),
    pytest.param("failed", True, id="failed-fallback"),
])
@pytest.mark.parametrize("task_receiver", [True, False], ids=["bound", "tool-owned"])
def test_warm_census_releases_only_the_accepted_job_answer(request_job, task_receiver, status, write_fails, monkeypatch):
    req = request_job
    write_task_result(req.drive_root, req.task_id, "running", root_task_id=req.root_task_id)
    task = {"id": req.task_id, "root_task_id": req.root_task_id, "_attempt": 1}
    owner = model_wait.TaskModelWait(task=task, drive_root=req.drive_root, event_queue=None, worker_slot_held=True)
    attempts, failed_writes = [], []
    if write_fails:
        transition = ua._transition
        initial_state = "unresolved" if status == "pending" else "settled"

        def fail_first_write(reservation, state, **fields):
            if state == initial_state and fields.get("provider_job_status") == status and not failed_writes:
                failed_writes.append(reservation.attempt_id)
                raise OSError("synthetic job accounting write failure")
            return transition(reservation, state, **fields)

        monkeypatch.setattr(ua, "_transition", fail_first_write)

    def handoffs():
        return [row["attempt_id"] for row in model_handoffs(req.drive_root, req.root_task_id, member_results={req.task_id: {}})]

    try:
        with model_wait.operation_wait_scope(owner):
            peer = ua.reserve_attempt(replace(req, category="chat", provider_receipt_binding=None))
            ua.mark_dispatched(peer, local_answer_owner_pid=os.getpid())
            ua.mark_unresolved(peer, "awaiting Main response")

            def submit():
                assert set(handoffs()) == {peer.attempt_id, attempts[0].attempt_id}
                return ua.ProviderJob({"id": "job-123", "status": status}, status)

            ua.execute_physical_attempt(req, submit, before_dispatch=attempts.append, task_receiver=task_receiver,
                                        extractor=lambda _: ({}, 0.42, True))
            row = _row(attempts[0])
            assert failed_writes == ([row["attempt_id"]] if write_fails else [])
            assert row["reason"] == ("post_response_accounting_failed:OSError" if write_fails else "provider_job_pending")
            assert row.get("provider_job_status") == ("pending" if status == "pending" else None)
            assert row["local_response_ended"] is True
            assert row.get("local_answer_consumer_id") == (owner.answer_consumer_id if task_receiver else None)
            assert not owner.closed and handoffs() == [peer.attempt_id]
            assert row["state"] == "unresolved" and row.get("cost_usd") is None and not row.get("cost_final")

            put_handoffs(req.drive_root, req.task_id, "launch_handoffs", {"live-recovery": {
                "state": "claimed", "tool": "recover_video", "owner_proof": owner_proof()}})
            queue = SimpleNamespace(_queue_lock=threading.Lock(), RUNNING={}, PENDING=[], BUDGET_ROOT_FENCES={})
            writers = conflicting_writers(queue, req.root_task_id, drive_root=req.drive_root, owner_pause_fence_id="pause")
            assert any(b["kind"] == "tool_handoff" and b["operation_id"] == "live-recovery" for b in writers)
            assert [b["attempt_id"] for b in writers if b["kind"] == "model_handoff"] == [peer.attempt_id]
    finally:
        owner.close()


def test_abandoned_tool_owned_video_response_keeps_receipt_without_inline_media(request_job):
    req = replace(request_job, provider="openai-compatible", model="openai-compatible@work::gemini-omni-1.2-flash")
    write_task_result(req.drive_root, req.task_id, "running", root_task_id=req.root_task_id)
    entered, finish = threading.Event(), threading.Event()
    receipt = {"id": "inline-job", "status": "completed", "usage": {"total_output_tokens": 100}}
    inline = "AAAA" * 8192
    original = {**receipt, "steps": [{"type": "model_output", "content": [{"type": "video", "data": inline}]}]}
    job = ua.ProviderJob.Projection(original, **receipt, mp4=inline)
    paid_response = ua.ProviderJob(job, "completed")
    attempts, received = [], []

    def send():
        entered.set()
        assert finish.wait(30)
        return paid_response

    def extract(observed):
        received.append(observed)
        return {"completion_tokens": 100}, None, False

    def caller():
        with receiver_abandonable():  # the accounting seam can inherit the opt-in even with task_receiver=False
            return ua.execute_physical_attempt(req, send, before_dispatch=attempts.append,
                                               extractor=extract, task_receiver=False)

    with ThreadPoolExecutor(max_workers=1) as executor:
        waiting = executor.submit(caller)
        try:
            assert entered.wait(10)
            owner_pause.install_fence(req.drive_root, req.root_task_id, request_id="pause")
            with pytest.raises(model_wait.ModelWaitInterrupted) as caught:
                waiting.result(timeout=10)
            error = caught.value
            assert error.receiver_abandoned is True
            attempt, = attempts
            assert not _row(attempt).get("local_answer_consumer_id")
        finally:
            finish.set()
        assert error.model_sender_future.result(timeout=10) is paid_response

    assert len(received) == 1 and received[0] is job
    assert job["mp4"] == inline and job.source is original
    settled = _row(attempt)
    assert (settled["state"], settled["provider_job_status"], settled["completion_tokens"], settled["cost_final"]) == (
        "settled", "completed", 100, False)
    manifest, payload, _ref = read_call_payload(req.drive_root, task_id=req.task_id,
                                                call_id=f"physical_{attempt.attempt_id}_response")
    assert manifest["control_reason"] == "owner_pause_abandoned"
    assert payload["response"] == receipt


@pytest.mark.parametrize("task_receiver", [True, False], ids=["main-keeps-writer", "tool-returned"])
@pytest.mark.parametrize("evidence_fails", [False, True], ids=["retained-failure", "unresolved-fallback"])
def test_unknown_create_without_id_does_not_retire_a_bound_receiver(request_job, task_receiver, evidence_fails, monkeypatch):
    from supervisor.tree_census import _model_handoff

    req = request_job
    write_task_result(req.drive_root, req.task_id, "running", root_task_id=req.root_task_id)
    attempts, refused = [], []
    if evidence_fails:
        def refuse_failure(_txn, attempt_id, fields, *, expected_revision):
            assert fields["physical_failure"]["stage"] == "raised_exception"
            refused.append(attempt_id)
            raise OSError("synthetic evidence store failure")

        monkeypatch.setattr(usage_store.Txn, "record_evidence", refuse_failure)

    def send():
        row = _row(attempts[0])
        assert row["state"] == "dispatched" and _model_handoff(row, {}, for_continue=False)
        raise VideoAPIError("VIDEO_OUTCOME_UNKNOWN", "response could not be read")

    with model_wait.task_model_wait_scope(task={"id": req.task_id, "root_task_id": req.root_task_id, "_attempt": 1},
            drive_root=req.drive_root, event_queue=None, worker_slot_held=True):
        with pytest.raises(VideoAPIError):
            ua.execute_physical_attempt(req, send, before_dispatch=attempts.append, task_receiver=task_receiver)
        row = _row(attempts[0])
        assert row["state"] == "unresolved" and row.get("cost_usd") is None and not row.get("cost_final")
        assert ua.usage_projection(req.drive_root)["unresolved_upper_bound_usd"] == 1.5
        assert refused == ([row["attempt_id"]] if evidence_fails else [])
        assert row.get("physical_failure", {}).get("stage") == (None if evidence_fails else "raised_exception")
        assert bool(row.get("local_response_ended")) == (evidence_fails and not task_receiver)
        assert bool(row.get("local_answer_consumer_id")) == task_receiver
        assert bool(_model_handoff(row, {}, for_continue=False)) == task_receiver
        blockers = model_handoffs(req.drive_root, req.root_task_id, member_results={req.task_id: {}})
        assert [b["attempt_id"] for b in blockers] == ([row["attempt_id"]] if task_receiver else [])


@pytest.mark.parametrize("status,method,path,provider,usage,price", [
    pytest.param(400, "POST", "https://openrouter.ai/api/v1/videos", "openrouter", {}, 0.0, id="documented-create-refusal"),
    pytest.param(402, "POST", "https://eu.openrouter.ai/api/v1/videos", "openrouter", {}, 0.0, id="regional-credit-refusal"),
    pytest.param(429, "POST", "https://openrouter.ai/api/v1/videos", "openrouter", {}, 0.0, id="rate-refusal"),
    pytest.param(499, "POST", "https://openrouter.ai/api/v1/videos", "openrouter", {}, None, id="cancelled-unknown"),
    pytest.param(502, "POST", "https://openrouter.ai/api/v1/videos", "openrouter", {}, None, id="server-error-unknown"),
    pytest.param(502, "POST", "https://openrouter.ai/api/v1/videos", "openrouter", {"cost": .21}, None, id="bare-amount-may-be-fee"),
    pytest.param(400, "POST", "https://openrouter.ai/api/v1/videos", "openrouter", {"cost": .21}, None, id="bare-amount-is-no-refusal"),
    pytest.param(502, "POST", "https://openrouter.ai/api/v1/videos", "openrouter", {"cost": .21, "is_byok": False}, .21,
                 id="server-error-retail-bill"),
    pytest.param(400, "POST", "https://openrouter.ai/api/v1/videos", "openrouter", {"cost": .21, "is_byok": False}, .21,
                 id="contrary-retail-bill-wins"),
    pytest.param(400, "POST", "https://openrouter.ai/api/v1/videos", "openrouter", {"cost": -.21}, None, id="negative-is-not-free"),
    pytest.param(403, "POST", "https://openrouter.ai/api/v1/videos", "openrouter", {"cost": 0, "is_byok": True}, None, id="byok-partial"),
    pytest.param(403, "POST", "https://openrouter.ai/api/v1/videos", "openrouter", {"cost": 0, "is_byok": "true"}, None, id="byok-malformed"),
    pytest.param(403, "POST", "https://openrouter.ai/api/v1/videos", "openrouter", {"cost": .05, "is_byok": True,
                 "cost_details": {"upstream_inference_cost": .40}}, .45, id="byok-complete"),
    pytest.param(400, "POST", "", "openrouter", {}, None, id="no-wire-receipt"),
    pytest.param(404, "GET", "https://openrouter.ai/api/v1/videos/job", "openrouter", {}, None, id="poll-is-not-create"),
    pytest.param(400, "POST", "https://openrouter.ai/api/v1/chat/completions", "openrouter", {}, None, id="chat-is-not-video"),
    pytest.param(400, "POST", "https://generativelanguage.googleapis.com/v1beta/interactions", "openai-compatible", {}, None, id="gemini-unknown"),
])
def test_create_failure_bills_only_exact_cash_evidence_or_documented_rejection(request_job, monkeypatch,
        status, method, path, provider, usage, price):
    req = replace(request_job, provider=provider, reservation_usd=None, force_unknown_reservation=True)
    monkeypatch.setattr(ua, "estimate_cost_optional", lambda *a, **k: pytest.fail("video errors must not use text prices"))
    payload = {"error": {"code": status, "message": "Synthetic error"}}
    if usage:
        payload["error"]["usage"] = usage
    error = VideoAPIError("VIDEO_PROVIDER_REJECTED", "Synthetic response", status_code=status)
    if path:
        _attach_receipt(error, httpx.Response(status, json=payload), method, path, time.monotonic() + 30)
    attempts = []

    def send():
        raise error

    with pytest.raises(VideoAPIError):
        ua.execute_physical_attempt(req, send, before_dispatch=attempts.append, task_receiver=False)
    row = _row(attempts[0])
    assert row["physical_failure"]["provider_status_code"] == status
    assert row.get("cost_usd") == price and (row.get("cost_final") is True) == (price is not None)
    assert row["state"] == ("settled" if price is not None else "unresolved")
    assert row.get("cost_basis") == (BYOK_COST_BASIS if usage.get("is_byok") is True and price is not None else None)
    if price == 0:
        assert row["settle_reason"] == "video_create_rejected" and row["physical_failure"]["video_create_rejected"] is True
    if usage.get("cost", 0) < 0 or usage.get("is_byok") == "true" or usage.get("cost") and "is_byok" not in usage:
        assert row.get("cost_invalid") is True


@pytest.mark.parametrize("status,body,refused", [
    pytest.param(400, {}, True, id="no-job-refusal"),
    pytest.param(400, {"total_cost_usd": 0}, True, id="no-job-refusal-with-confirmed-zero"),
    pytest.param(400, {"id": "job-123", "status": "pending"}, False, id="pending-job-in-error"),
    pytest.param(502, {}, False, id="unknown-create-without-id"),
])
def test_bare_create_error_zero_needs_independent_refusal_proof(request_job, status, body, refused):
    payload = {**body, "usage": {"cost": 0}, "error": {"code": status, "message": "Synthetic error"}}
    error = VideoAPIError("VIDEO_PROVIDER_REJECTED" if refused else "VIDEO_OUTCOME_UNKNOWN",
                          "Synthetic response", status_code=status)
    _attach_receipt(error, httpx.Response(status, json=payload), "POST", "https://openrouter.ai/api/v1/videos",
                    time.monotonic() + 30)
    attempts = []

    def send():
        raise error

    with pytest.raises(VideoAPIError):
        ua.execute_physical_attempt(request_job, send, before_dispatch=attempts.append, task_receiver=False)
    row = _row(attempts[0])
    assert row["physical_failure"]["provider_status_code"] == status
    assert row["state"] == ("settled" if refused else "unresolved")
    assert row.get("cost_usd") == (0.0 if refused else None)
    assert bool(row.get("cost_final")) is refused
    assert row.get("settle_reason") == ("video_create_rejected" if refused else None)


def _raise_create(req, monkeypatch, payload, status, attempts, *, publish_request=True, payer="openrouter"):
    from ouroboros import video_order_receipts as receipts

    error = VideoAPIError("VIDEO_PROVIDER_REJECTED", "Synthetic response", status_code=status)
    _attach_receipt(error, httpx.Response(status, json=payload), "POST", "https://openrouter.ai/api/v1/videos",
                    time.monotonic() + 30)

    def before(reservation):
        attempts.append(reservation)
        if publish_request:
            receipts.publish(req.drive_root, req.task_id, reservation.attempt_id, req.model, "request", {
                "identity": [payer, "work", "synthetic-endpoint", req.connection_revision], "recipient": "synthetic-bound",
                "backend": "openrouter"}, None)

    def send():
        raise error

    with pytest.raises(VideoAPIError):
        ua.execute_physical_attempt(req, send, before_dispatch=before, task_receiver=False)
    return _row(attempts[0])


@pytest.mark.parametrize("usage,metadata,price", [
    pytest.param({"cost": .21}, {"is_byok": False}, .21, id="metadata-retail"),
    pytest.param({"cost": .21}, {"is_byok": True}, None, id="metadata-byok-fee-only"),
    pytest.param({"cost": .21, "is_byok": False}, {"is_byok": True}, None, id="contradicting-carriers"),
    pytest.param({"cost": .05, "cost_details": {"upstream_inference_cost": .40}}, {"usage": {"is_byok": True}}, .45,
                 id="metadata-usage-byok-split"),
])
def test_create_failure_reads_nested_billing_mode(request_job, monkeypatch, usage, metadata, price):
    payload = {"error": {"code": 502, "message": "Synthetic error", "usage": usage, "metadata": metadata}}
    row = _raise_create(request_job, monkeypatch, payload, 502, [])
    assert row["state"] == ("settled" if price is not None else "unresolved")
    assert row.get("cost_usd") == price and (row.get("cost_final") is True) == (price is not None)
    assert row.get("cost_basis") == (BYOK_COST_BASIS if price == .45 else None)
    assert (row.get("cost_invalid") is True) == (price is None)


@pytest.mark.parametrize("fallback_fails", [False, True], ids=["fallback-ends-send", "fallback-fails-stays-dispatched"])
@pytest.mark.parametrize("task_receiver", [True, False], ids=["bound", "unbound"])
def test_failed_terminal_write_falls_back_to_one_bounded_unresolved_write(request_job, monkeypatch, task_receiver,
                                                                          fallback_fails):
    req = request_job
    write_task_result(req.drive_root, req.task_id, "running", root_task_id=req.root_task_id)
    monkeypatch.setattr(usage_store.Txn, "record_evidence",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("synthetic evidence store failure")))
    transition, writes = ua._transition, []

    def contended(reservation, state, **fields):
        writes.append((state, "_from_states" in fields))
        if state == "unresolved" and ("_from_states" not in fields or fallback_fails):
            raise usage_store.UsageLockUnavailable("synthetic row contention")
        return transition(reservation, state, **fields)

    monkeypatch.setattr(ua, "_transition", contended)
    attempts = []
    error = VideoAPIError("VIDEO_OUTCOME_UNKNOWN", "response could not be read", status_code=502)
    with model_wait.task_model_wait_scope(task={"id": req.task_id, "root_task_id": req.root_task_id, "_attempt": 1},
            drive_root=req.drive_root, event_queue=None, worker_slot_held=True):
        with pytest.raises(VideoAPIError) as caught:
            ua.execute_physical_attempt(req, lambda: (_ for _ in ()).throw(error), before_dispatch=attempts.append,
                                        task_receiver=task_receiver)
        assert caught.value is error  # the sender's own failure reaches the caller either way
        row = _row(attempts[0])
    assert writes[-2:] == [("unresolved", False), ("unresolved", True)]
    assert "physical_failure" not in row and row.get("cost_usd") is None and not row.get("cost_final")
    if fallback_fails:
        assert row["state"] == "dispatched" and not row.get("local_response_ended")
        return
    assert row["state"] == "unresolved" and row["reason"].startswith("failure_accounting_failed:")
    assert bool(row.get("local_response_ended")) is not task_receiver  # a bound receiver is never retired here
    assert bool(row.get("local_answer_consumer_id")) is task_receiver


def test_failed_terminal_write_fallback_never_reopens_a_closed_row(request_job, monkeypatch):
    attempts, transition = [], ua._transition

    def settle_then_fail(reservation, state, **fields):
        stored = transition(reservation, state, **fields)
        if state == "settled":
            raise OSError("synthetic failure after the settlement committed")
        return stored

    monkeypatch.setattr(ua, "_transition", settle_then_fail)
    row = _raise_create(request_job, monkeypatch, {"error": {"code": 400, "message": "Synthetic error"}}, 400, attempts,
                        publish_request=False)
    assert (row["state"], row["cost_usd"], row["settle_reason"]) == ("settled", 0.0, "video_create_rejected")


def _orphan(req, monkeypatch, payload, status, *, payer="openrouter"):
    """The failure was retained and addressed, but neither its row evidence nor its settlement was written."""
    transition = ua._transition

    def no_settle(reservation, state, **fields):
        if state == "settled":
            raise OSError("synthetic settlement contention")
        return transition(reservation, state, **fields)

    with monkeypatch.context() as patched:
        patched.setattr(usage_store.Txn, "record_evidence",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("synthetic evidence store failure")))
        patched.setattr(ua, "_transition", no_settle)
        row = _raise_create(req, patched, payload, status, [], payer=payer)
    assert row["state"] == "unresolved" and "physical_failure" not in row and not row.get("cost_final")
    assert row["local_response_ended"] is True  # the unbound sender's raise is known
    return row


@pytest.fixture
def bound_job(request_job):
    return replace(request_job, provider_receipt_binding={"api_surface": "video_generation", "recipient": "synthetic-bound",
                                                          "model": request_job.model,
                                                          "dispatch_account": request_job.connection_revision})


@pytest.mark.parametrize("status,usage,price,basis", [
    pytest.param(400, {}, 0.0, None, id="refusal-proven-live"),
    pytest.param(502, {"cost": .21, "is_byok": False}, .21, None, id="retail-bill"),
    pytest.param(502, {"cost": .05, "is_byok": True, "cost_details": {"upstream_inference_cost": .40}}, .45,
                 BYOK_COST_BASIS, id="byok-split"),
])
def test_replay_settles_an_orphaned_create_failure_once_offline(bound_job, monkeypatch, status, usage, price, basis):
    from ouroboros.gateways import video_api

    payload = {"error": {"code": status, "message": "Synthetic error", **({"usage": usage} if usage else {})}}
    row = _orphan(bound_job, monkeypatch, payload, status)
    monkeypatch.setattr(video_api, "openrouter_video_create_rejected", lambda *a: pytest.fail("no wire re-reading"))
    monkeypatch.setattr(httpx.Client, "send", lambda *a, **k: pytest.fail("no network"))
    from ouroboros import video_order_receipts as receipts

    stored = receipts.reconcile(bound_job.drive_root, row)
    assert _row(SimpleNamespace(drive_root=bound_job.drive_root, attempt_id=row["attempt_id"]))["revision"] == stored["revision"]
    assert (stored["state"], stored["cost_usd"], stored["cost_final"]) == ("settled", price, True)
    assert stored.get("cost_basis") == basis and stored["revision"] == row["revision"] + 1  # one write
    witness, _ref = receipts.read(bound_job.drive_root, bound_job.task_id, row["attempt_id"], "create_failure", bound_job.model)
    assert stored["physical_failure"] == witness["physical_failure"]  # the lost failure facts return with the bill
    assert stored["physical_failure"]["stage"] == "raised_exception" and stored["physical_failure"]["provider_status_code"] == status
    assert stored["physical_failure"]["video_create_rejected"] is (price == 0.0)  # the proof outlives late_receipt
    assert stored["settle_reason"] == "late_receipt"
    assert receipts.reconcile(bound_job.drive_root, row) == stored  # a stale revision returns the newer row
    assert receipts.reconcile(bound_job.drive_root, stored) == stored  # a final bill is never rewritten


def test_replay_needs_the_proof_of_this_attempt_and_payer(bound_job, monkeypatch):
    from ouroboros import video_order_receipts as receipts
    from ouroboros.observability import write_blob

    refusal = {"error": {"code": 400, "message": "Synthetic error"}}
    unproven = _orphan(bound_job, monkeypatch, {"error": {"code": 502, "message": "Synthetic error"}}, 502)
    assert receipts.read(bound_job.drive_root, bound_job.task_id, unproven["attempt_id"], "create_failure", bound_job.model) is None
    assert receipts.reconcile(bound_job.drive_root, unproven) == unproven  # no bill, no refusal: untouched

    other_payer = _orphan(bound_job, monkeypatch, refusal, 400, payer="aimlapi")
    assert receipts.reconcile(bound_job.drive_root, other_payer) == other_payer

    foreign = _orphan(bound_job, monkeypatch, refusal, 400)
    _manifest, kept, _ref = read_call_payload(bound_job.drive_root, task_id=bound_job.task_id,
                                              call_id=receipts.call_id(foreign["attempt_id"], "create_failure"))
    assert kept["physical_failure"]["video_create_rejected"] is True
    with ua._locked(bound_job.drive_root) as txn:  # the row names another retained failure than the record
        txn.record_evidence(foreign["attempt_id"], {"physical_failure": {"stage": "raised_exception", "evidence_ref":
            write_blob(bound_job.drive_root, {"attempt_id": "another-attempt", "body": refusal})}},
            expected_revision=foreign["revision"])
    current = _row(SimpleNamespace(drive_root=bound_job.drive_root, attempt_id=foreign["attempt_id"]))
    assert receipts.reconcile(bound_job.drive_root, current) == current
    assert current["state"] == "unresolved" and not current.get("cost_final")


def test_fixed_raised_create_requires_the_original_request_bytes(bound_job, monkeypatch):
    from ouroboros import video_order_receipts as receipts
    from ouroboros.observability import persist_call

    refusal = {"error": {"code": 400, "message": "Synthetic error"}}
    row = _orphan(bound_job, monkeypatch, refusal, 400)
    root, task, model, attempt = bound_job.drive_root, bound_job.task_id, bound_job.model, row["attempt_id"]
    request, ref = receipts.read(root, task, attempt, "request", model)
    witness, _ = receipts.read(root, task, attempt, "create_failure", model)
    assert witness["request_sha256"] == ref["sha256"]
    # Same task, provider, connection, recipient token, invocation ID and model; different retained request.
    replacement = {**request, "identity": [*request["identity"][:2], "other-endpoint", request["identity"][3]]}
    persist_call(root, task_id=task, call_id=receipts.call_id(attempt, "request"), call_type="video_api_request",
                 payload=replacement, keep_raw=True, manifest={"invocation_id": attempt, "model": model})
    assert receipts.reconcile(root, row) == row
    assert _row(SimpleNamespace(drive_root=root, attempt_id=attempt)) == row
