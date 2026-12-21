"""Terminal maintenance consumes only a finished owner's exact retained video reply."""

import pytest

from ouroboros import obligations, task_results, terminal_cost_reconciliation as duty, usage_accounting as usage
from ouroboros.gateways import video_api
from ouroboros.observability import read_call_payload
from ouroboros.tools import video_tools
from supervisor import queue
from tests.test_video_generation import _ARGS, _context, _done, _facts, _openrouter, _row
from tests.test_video_generation import offline as offline  # noqa: F401 - no real provider access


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
    if late:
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
