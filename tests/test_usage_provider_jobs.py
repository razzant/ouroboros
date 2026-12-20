"""One sender, one usage row: a remote queue receipt says nothing final about answer or price."""

import asyncio

import pytest

from ouroboros import route_health, usage_accounting as ua, usage_store
from ouroboros.route_inspection import _empirical_route_stats


@pytest.fixture
def request_job(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    return ua.AttemptRequest(model="openrouter@work::vendor/model", provider="openrouter", connection="work",
                             connection_revision="api:work#rev", drive_root=tmp_path, task_id="job-owner",
                             reservation_usd=1.5, global_limit_usd=100, allow_live_fetch=False,
                             provider_reported_cost_only=True, provider_receipt_binding={"api_surface": "job"})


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
        assert observations == [(attempt.attempt_id, accepted)]
        assert sent == [attempt.attempt_id] and _row(attempt) == settled
    stats = _stats(req)
    assert stats["cost"] == price and stats["settled_calls"] == stats["calls"] == 1
    for view in (stats, stats["by_upstream"][0]):
        assert (view["accepted_calls"], view["failed_calls"], view["unresolved_calls"]) == (int(accepted), int(not accepted), 0)


@pytest.mark.parametrize("status", ["completed", "failed", "in_progress"])
def test_job_response_is_explicit_and_unwrapped_for_async_senders(request_job, status):
    job = {"id": "two", "status": status}
    received, reservations = [], []

    async def send():
        return ua.ProviderJob(job, status=status)

    def extract(value):
        received.append(value)
        return {}, None, False

    reply = asyncio.run(ua.execute_physical_attempt_async(request_job, send, before_dispatch=reservations.append, extractor=extract))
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
    assert ordinary["state"] == "settled" and "provider_job_status" not in ordinary


def test_unpriced_terminal_after_abandonment_accepts_a_later_bill_not_another_answer(request_job):
    req = request_job
    attempts = []
    ua.execute_physical_attempt(req, lambda: ua.ProviderJob({"status": "pending"}, "pending"),
                                before_dispatch=attempts.append)
    attempt, = attempts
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
    price = {"attempt_id": attempt.attempt_id, "provider": req.provider, "binding": req.provider_receipt_binding,
             "cost_usd": 0.97, "evidence_ref": "fixture:bill"}
    assert ua.apply_provider_price_receipt(req.drive_root, attempt.attempt_id, price,
                                           expected_revision=settled["revision"])["status"] == "applied"
    stats = _stats(req)
    assert stats["cost"] == 0.97 and stats["accepted_calls"] == stats["calls"] == 1
