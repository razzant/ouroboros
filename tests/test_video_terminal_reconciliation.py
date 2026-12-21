"""Terminal maintenance consumes only a finished owner's exact retained video reply."""

import httpx
import pytest

from ouroboros import (
    obligations, task_results, terminal_cost_reconciliation as duty, usage_accounting as usage,
    video_order_receipts as receipts,
)
from ouroboros._usage_response import BYOK_COST_BASIS
from ouroboros.gateways import video_api
from ouroboros.observability import read_call_payload
from ouroboros.tools import video_tools
from supervisor import queue
from tests._video_fixture import (
    ARGS as _ARGS, context as _context, done as _done, facts as _facts,
    job as _job, offline as offline, openrouter as _openrouter, row as _row,
)


@pytest.mark.parametrize("late", [False, True], ids=["open-after-first-reply", "late-bill-after-unpriced-settlement"])
def test_terminal_video_recovery_uses_only_its_own_retained_bill(tmp_path, monkeypatch, late):
    registry, ctx = _context(tmp_path)
    root, owner = ctx.drive_root, ctx.task_id
    p = _openrouter(monkeypatch, *([_done(cost=None), _done(cost=0.41)] if late else [_done(cost=0.41)]))
    billed = _facts(registry.execute_result("generate_video", _ARGS))["request_id"]
    # Both requests have the same model, original account and provider job ID on this fixture.
    # The second request has no retained terminal reply, so it must not get the first's bill.
    sibling = _facts(registry.execute_result("generate_video", _ARGS))["request_id"]
    assert sibling != billed
    pending = _row(root, sibling)
    assert pending["state"] == "unresolved" and not pending.get("cost_final")
    if late:
        response = registry.execute_result("recover_video", {"request_id": billed, "wait_sec": 0})
        assert response.code == "OK" and _facts(response)["actual_cost_usd"] is None, response.text

    class ReaderStopped(BaseException):
        pass

    def interrupt_reader(*_args, **_kwargs):
        raise ReaderStopped("fixture: stopped after retaining the reply")

    with monkeypatch.context() as patch:
        patch.setattr(usage, "apply_provider_price_receipt" if late else "settle_attempt", interrupt_reader)
        with pytest.raises(ReaderStopped, match="stopped after retaining"):
            video_tools._recover_video(ctx, request_id=billed, refresh_price=late, wait_sec=0)

    stage = "bill" if late else "terminal"
    manifest, retained, _ = read_call_payload(root, task_id=owner, call_id=f"{billed}_video_{stage}")
    assert manifest["invocation_id"] == billed and retained["job"]["id"] == "job_1"
    before = _row(root, billed)
    assert before["state"] == ("settled" if late else "unresolved")
    assert not before.get("cost_final")
    assert obligations.members(root, duty.VIDEO_PRICE_RECOVERY_SET) == {billed: {"task_id": owner}}
    sent = p.requests[:]
    monkeypatch.setattr(video_api, "_client", lambda *_: pytest.fail("maintenance must not open a provider client"))
    monkeypatch.setattr(queue, "DRIVE_ROOT", root)
    task_results.write_task_result(root, owner, "cancelled", result="kept task result")

    # A terminal document can be published while its controller still owns the task.
    live = {owner}
    monkeypatch.setattr(queue, "task_has_live_ownership", lambda task_id, **_kwargs: task_id in live)
    duty.reconcile_abandoned_usage(root)
    assert _row(root, billed) == before
    assert _row(root, sibling) == pending
    live.clear()

    reconcile = duty._reconcile_video

    def unreadable_receipt(root, row):
        if row["attempt_id"] == billed:
            raise OSError("fixture: retained reply is temporarily unreadable")
        return reconcile(root, row)

    with monkeypatch.context() as patch:
        patch.setattr(duty, "_reconcile_video", unreadable_receipt)
        duty.reconcile_abandoned_usage(root)
    assert _row(root, billed) == before
    if late:
        assert obligations.members(root, duty.VIDEO_PRICE_RECOVERY_SET) == {billed: {"task_id": owner}}

    duty.reconcile_abandoned_usage(root)
    settled = _row(root, billed)
    assert (settled["state"], settled["provider_job_status"], settled["cost_usd"], settled["cost_final"]) == (
        "settled", "completed", 0.41, True)
    assert settled["task_id"] == before["task_id"] and settled["root_task_id"] == before["root_task_id"]
    assert settled["provider_receipt_binding"] == before["provider_receipt_binding"]
    unpriced = _row(root, sibling)
    assert (unpriced["state"], unpriced["settle_reason"], unpriced["cost_usd"], unpriced["cost_final"]) == (
        "settled", "abandoned", None, False)
    for field in ("provider_receipt_binding", "provider_job_status", "local_response_ended", "task_id", "root_task_id"):
        assert unpriced.get(field) == pending.get(field)
    duty.reconcile_abandoned_usage(root)  # the addressed key can also be acknowledged after its open row settled
    assert p.requests == sent and not obligations.members(root, duty.VIDEO_PRICE_RECOVERY_SET)

    def unexpected_selection(*_args):
        pytest.fail("maintenance reread video receipts or looked up spent recovery addresses")

    monkeypatch.setattr(duty, "_reconcile_video", unexpected_selection)
    monkeypatch.setattr(duty, "_addressed_attempts", unexpected_selection)
    duty.reconcile_abandoned_usage(root)
    usage.record_received_attempt(usage.AttemptRequest(
        model="other", provider="openai", drive_root=root, task_id=owner), {"prompt_tokens": 1}, cost_usd=0.01)
    duty.reconcile_abandoned_usage(root)
    assert _row(root, billed) == settled and _row(root, sibling) == unpriced and p.requests == sent


class _ReaderStopped(BaseException):
    """The owner cannot publish anything after this fixture's failpoint."""


def _end_owner(ctx, monkeypatch):
    monkeypatch.setattr(video_api, "_client", lambda *_: pytest.fail("replay opened a provider client"))
    monkeypatch.setattr(queue, "DRIVE_ROOT", ctx.drive_root)
    monkeypatch.setattr(queue, "task_has_live_ownership", lambda *_args, **_kwargs: False)
    task_results.write_task_result(ctx.drive_root, ctx.task_id, "cancelled", result="kept task result")


def test_terminal_duty_prices_a_kept_reply_after_a_billing_marker_crash(tmp_path, monkeypatch):
    registry, ctx = _context(tmp_path)
    root, owner = ctx.drive_root, ctx.task_id
    split = {"cost": 0.05, "cost_details": {"upstream_inference_cost": 0.40}}
    provider = _openrouter(monkeypatch, _done(cost=None, usage=split), _job(status="completed", usage={"is_byok": True}))
    attempt = _facts(registry.execute_result("generate_video", _ARGS))["request_id"]
    first = registry.execute_result("recover_video", {"request_id": attempt, "wait_sec": 0})
    assert first.code == "OK" and _facts(first)["cost_final"] is False, first.text
    publish = receipts.publish

    def crash_after_publish(*args, **kwargs):
        result = publish(*args, **kwargs)
        if args[4] == "byok":
            assert result and obligations.members(root, duty.VIDEO_PRICE_RECOVERY_SET) == {attempt: {"task_id": owner}}
            raise _ReaderStopped("after billing mode was kept")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(receipts, "publish", crash_after_publish)
        with pytest.raises(_ReaderStopped, match="after billing mode was kept"):
            video_tools._recover_video(ctx, request_id=attempt, refresh_price=True, wait_sec=0)
    assert _row(root, attempt)["cost_final"] is False
    assert video_tools._pointed(ctx, attempt, _ARGS["model"], "bill") is None
    _end_owner(ctx, monkeypatch)
    duty.reconcile_abandoned_usage(root)
    settled = _row(root, attempt)
    assert (settled["cost_usd"], settled["cost_final"]) == (0.45, True)
    assert settled["provider_price_receipt"]["cost_basis"] == BYOK_COST_BASIS
    assert not obligations.members(root, duty.VIDEO_PRICE_RECOVERY_SET)
    assert provider.requests == [("POST", "/api/v1/videos"), ("GET", "/api/v1/videos/job_1"),
                                 ("GET", "/api/v1/videos/job_1/content?index=0"), ("GET", "/api/v1/videos/job_1")]


@pytest.mark.parametrize("reader", ["same task", "terminal duty"])
def test_late_marker_can_price_the_first_split_received_after_an_unpriced_clip(tmp_path, monkeypatch, reader):
    registry, ctx = _context(tmp_path)
    root, owner, model = ctx.drive_root, ctx.task_id, _ARGS["model"]
    split = {"cost": 0.05, "cost_details": {"upstream_inference_cost": 0.40}}
    first_split = _job(status="completed", usage=split, total_cost_usd=0.45)
    next_split = _job(status="completed", usage={**split, "cost_details": {"upstream_inference_cost": 0.50}})
    marker = _job(status="completed", usage={"is_byok": True, **(next_split["usage"] if reader == "same task" else {})})
    provider = _openrouter(monkeypatch, _done(cost=None), first_split, next_split, marker)
    attempt = _facts(registry.execute_result("generate_video", _ARGS))["request_id"]
    recover = {"request_id": attempt, "wait_sec": 0}
    clip = registry.execute_result("recover_video", recover)
    assert clip.code == "OK" and not _facts(clip)["cost_final"], clip.text
    publish = receipts.publish

    def publish_after_debt(*args, **kwargs):
        if args[4] in {"byok_split", "byok"}:
            assert obligations.members(root, duty.VIDEO_PRICE_RECOVERY_SET) == {attempt: {"task_id": owner}}
        return publish(*args, **kwargs)

    monkeypatch.setattr(receipts, "publish", publish_after_debt)
    for _ in range(2):
        provisional = registry.execute_result("recover_video", {**recover, "refresh_price": True})
        assert provisional.code == "OK" and not _facts(provisional)["cost_final"], provisional.text
        assert _facts(provisional)["video"] == _facts(clip)["video"]
    kept = receipts.read(root, owner, attempt, "byok_split", model)
    assert kept[0]["reply"] == first_split and "price" not in kept[0]
    assert video_tools._pointed(ctx, attempt, model, "bill") is None

    if reader == "terminal duty":
        def stop_after_marker(*args, **kwargs):
            ref = publish_after_debt(*args, **kwargs)
            if args[4] == "byok":
                assert ref
                raise _ReaderStopped("after later marker was kept")
            return ref

        with monkeypatch.context() as patch:
            patch.setattr(receipts, "publish", stop_after_marker)
            with pytest.raises(_ReaderStopped, match="after later marker was kept"):
                video_tools._recover_video(ctx, **recover, refresh_price=True)
        assert _row(root, attempt)["cost_final"] is False
        assert video_tools._pointed(ctx, attempt, model, "bill") is None
        _end_owner(ctx, monkeypatch)
        duty.reconcile_abandoned_usage(root)
        assert not obligations.members(root, duty.VIDEO_PRICE_RECOVERY_SET)
        assert _row(root, attempt)["provider_price_receipt"]["evidence_ref"] == kept[1]
    else:
        result = registry.execute_result("recover_video", {**recover, "refresh_price": True})
        assert result.code == "OK" and _facts(result)["video"] == _facts(clip)["video"], result.text
        assert _facts(result)["actual_cost_usd"] == 0.45
        bill = receipts.read(root, owner, attempt, "bill", model)
        assert bill[0]["reply"] == first_split
        assert _row(root, attempt)["provider_price_receipt"]["evidence_ref"] == bill[1]
        assert _facts(registry.execute_result("recover_video", {**recover, "refresh_price": True}))["actual_cost_usd"] == 0.45
    settled = _row(root, attempt)
    assert (settled["cost_usd"], settled["cost_final"]) == (0.45, True)
    assert settled["provider_price_receipt"]["cost_basis"] == BYOK_COST_BASIS
    status = ("GET", "/api/v1/videos/job_1")
    assert provider.requests == [("POST", "/api/v1/videos"), status,
                                 ("GET", "/api/v1/videos/job_1/content?index=0"), status, status, status]


def test_terminal_duty_tracks_bill_when_an_open_reader_races_an_unpriced_settlement(tmp_path, monkeypatch):
    registry, ctx = _context(tmp_path)
    root, owner = ctx.drive_root, ctx.task_id
    provider = _openrouter(monkeypatch, _done(cost=None), _done(cost=0.5))
    attempt = _facts(registry.execute_result("generate_video", _ARGS))["request_id"]
    with monkeypatch.context() as patch:
        def crash_before_settlement(*_args, **_kwargs):
            raise _ReaderStopped("first unpriced reply was kept")

        patch.setattr(usage, "settle_attempt", crash_before_settlement)
        with pytest.raises(_ReaderStopped, match="first unpriced reply was kept"):
            video_tools._recover_video(ctx, request_id=attempt, wait_sec=0)
    assert _row(root, attempt)["state"] == "unresolved"
    real_settle, real_add = usage.settle_attempt, obligations.add

    def wait_for_the_other_reader(*_args, **_kwargs):
        raise OSError("fixture: this reader cannot settle the unpriced reply")

    def race_after_add(root_arg, name, identity, facts):
        assert (name, identity, facts) == (duty.VIDEO_PRICE_RECOVERY_SET, attempt, {"task_id": owner})
        real_add(root_arg, name, identity, facts)
        before = _row(root, attempt)
        assert before["state"] == "unresolved"
        assert video_tools._pointed(ctx, attempt, _ARGS["model"], "bill") is None
        kept = video_tools._pointed(ctx, attempt, _ARGS["model"], "terminal")[0]
        raced = real_settle(receipts._reservation(root, before), {}, cost_usd=None, cost_final=False,
                            expected_revision=before["revision"], token_source=kept, job_status="completed")
        assert (raced["state"], raced["cost_final"]) == ("settled", False)

    def crash_before_price(*_args, **_kwargs):
        raise _ReaderStopped("late bill was kept")

    with monkeypatch.context() as patch:
        patch.setattr(usage, "settle_attempt", wait_for_the_other_reader)
        patch.setattr(obligations, "add", race_after_add)
        patch.setattr(usage, "apply_provider_price_receipt", crash_before_price)
        with pytest.raises(_ReaderStopped, match="late bill was kept"):
            video_tools._recover_video(ctx, request_id=attempt, refresh_price=True, wait_sec=0)
    assert _row(root, attempt)["cost_final"] is False
    assert obligations.members(root, duty.VIDEO_PRICE_RECOVERY_SET) == {attempt: {"task_id": owner}}
    _end_owner(ctx, monkeypatch)
    sent = provider.requests[:]
    duty.reconcile_abandoned_usage(root)
    settled = _row(root, attempt)
    assert (settled["state"], settled["provider_job_status"], settled["cost_usd"], settled["cost_final"]) == (
        "settled", "completed", 0.5, True)
    assert not obligations.members(root, duty.VIDEO_PRICE_RECOVERY_SET)
    assert provider.requests == sent == [("POST", "/api/v1/videos"), ("GET", "/api/v1/videos/job_1"),
                                          ("GET", "/api/v1/videos/job_1")]


@pytest.mark.parametrize("reader", ["same task", "terminal duty"])
@pytest.mark.parametrize("status,body,cost,code", [
    pytest.param(502, {"error": {"code": 502, "usage": {"cost": 0.05, "is_byok": True,
                 "cost_details": {"upstream_inference_cost": 0.40}}}}, 0.45, "VIDEO_OUTCOME_UNKNOWN", id="byok-bill"),
    pytest.param(400, {"error": {"code": 400, "message": "Synthetic refusal"}},
                 0.0, "VIDEO_PROVIDER_REJECTED", id="proved-refusal"),
    pytest.param(502, {"error": {"code": 502, "total_cost_usd": 0.0, "is_byok": False}},
                 0.0, "VIDEO_OUTCOME_UNKNOWN", id="explicit-zero-without-refusal"),
])
def test_raised_create_bill_replays_from_the_original_row_without_a_job_id(tmp_path, monkeypatch, reader,
                                                                         status, body, cost, code):
    registry, ctx = _context(tmp_path)
    root = ctx.drive_root
    provider = _openrouter(monkeypatch, create=httpx.Response(status, json=body))
    transition = usage._transition

    def lose_settlement(reservation, state, **fields):
        if state == "settled":
            raise OSError("fixture: the raised send's price write was interrupted")
        return transition(reservation, state, **fields)

    with monkeypatch.context() as patch:
        patch.setattr(usage, "_transition", lose_settlement)
        unknown = registry.execute_result("generate_video", _ARGS)
    attempt = _facts(unknown)["request_id"]
    retained = _row(root, attempt)
    assert unknown.code == code and retained["state"] == "unresolved" and not retained.get("cost_final"), unknown.text
    assert not (unknown.meta or {}).get("video_create_rejected")
    assert retained["physical_failure"]["evidence_ref"] and not retained.get("provider_job_status")
    monkeypatch.setattr(video_api, "_client", lambda *_: pytest.fail("replay opened a provider client"))
    if reader == "same task":
        stranger, _ = _context(tmp_path, "other-video-task")
        foreign = stranger.execute_result("recover_video", {"request_id": attempt})
        assert foreign.code == "TOOL_ARG_ERROR" and _row(root, attempt) == retained, foreign.text
        result = registry.execute_result("recover_video", {"request_id": attempt})
        assert result.code == code and _facts(result)["actual_cost_usd"] == cost, result.text
        assert bool((result.meta or {}).get("video_create_rejected")) is (status == 400)
    else:
        _end_owner(ctx, monkeypatch)
        duty.reconcile_abandoned_usage(root)
    settled = _row(root, attempt)
    assert (settled["state"], settled["cost_usd"], settled["cost_final"], settled["settle_reason"]) == (
        "settled", cost, True, "late_receipt")
    assert settled["physical_failure"]["video_create_rejected"] is (status == 400)
    assert settled["task_id"] == ctx.task_id and settled["provider_receipt_binding"] == retained["provider_receipt_binding"]
    assert not settled.get("provider_job_status") and provider.requests == [("POST", "/api/v1/videos")]
