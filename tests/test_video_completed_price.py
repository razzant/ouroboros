"""The original completed video reply may establish a price independently of its playable MP4."""

from pathlib import Path

import pytest

from ouroboros import video_order_receipts as receipts
from ouroboros._usage_response import BYOK_COST_BASIS
from ouroboros.tools import video_tools
from tests._video_fixture import ARGS, MP4, OR, context, done, facts, job, offline as offline, openrouter, row


@pytest.mark.parametrize("extra,changes,expected", [
    pytest.param({"total_cost_usd": 0.45}, {}, 0.45, id="matching-total"),
    pytest.param({"total_cost_usd": 0.46}, {}, None, id="conflicting-total"),
    pytest.param({"metadata": {"usage": {"cost_details": {"upstream_inference_cost": 0.41}}}}, {}, None,
                 id="conflicting-upstream-bound"),
    pytest.param({"total_cost_usd": 0.45}, {"cost": "0.05"}, None, id="nonwire-fee"),
    pytest.param({"total_cost_usd": 0.45}, {"cost_details": {"upstream_inference_cost": "0.40"}}, None,
                 id="nonwire-share"),
])
def test_completed_video_prices_the_original_totals_and_bounds_without_losing_the_file(tmp_path, monkeypatch,
                                                                                       extra, changes, expected):
    registry, ctx = context(tmp_path)
    complete = done(cost=None, usage={"cost": 0.05, "is_byok": True,
                                    "cost_details": {"upstream_inference_cost": 0.40}, **changes}, **extra)
    provider = openrouter(monkeypatch, complete)
    attempt = facts(registry.execute_result("generate_video", ARGS))["request_id"]
    result = registry.execute_result("recover_video", {"request_id": attempt, "wait_sec": 0})
    assert result.code == "OK", result.text
    observed = facts(result)
    assert Path(observed["video"]["absolute_path"]).read_bytes() == MP4
    assert (observed["actual_cost_usd"], observed["cost_final"]) == (expected, expected is not None)
    recorded = row(ctx.drive_root, attempt)
    assert (recorded["provider_job_status"], recorded["cost_usd"], recorded["cost_final"]) == (
        "completed", expected, expected is not None)
    first, _ = receipts.read(ctx.drive_root, ctx.task_id, attempt, "terminal", ARGS["model"])
    assert first["reply"] == complete
    if expected is None:
        assert "price" not in first and receipts.reconcile(ctx.drive_root, recorded) == recorded
    else:
        assert first["price"] == {"cost_usd": expected, "basis": BYOK_COST_BASIS}
    assert provider.requests == [("POST", "/api/v1/videos"), ("GET", "/api/v1/videos/job_1"),
                                 ("GET", "/api/v1/videos/job_1/content?index=0")]


def _lose_marker_files(monkeypatch):
    write = receipts.write_call_manifest

    def drop(*args, **kwargs):
        if kwargs["call_id"].endswith(("_video_byok", "_video_byok_reply")):
            raise OSError("fixture: billing marker record unavailable")
        return write(*args, **kwargs)

    monkeypatch.setattr(receipts, "write_call_manifest", drop)


@pytest.mark.parametrize("mode_readable", [True, False], ids=["recheck-binding", "unreadable-binding"])
def test_failing_ledger_lookup_does_not_pin_retail_over_byok(tmp_path, monkeypatch, mode_readable):
    registry, ctx = context(tmp_path)
    _lose_marker_files(monkeypatch)
    rest = iter([True, False])
    monkeypatch.setattr(video_tools, "_rest", lambda *_: next(rest))
    lookup = video_tools._row

    def unavailable(*_args):
        raise OSError("fixture: ledger is unreadable")

    provider = openrouter(monkeypatch, job(usage={"is_byok": True}))
    pending = registry.execute_result("generate_video", {**ARGS, "wait_sec": 60})
    assert pending.code == "VIDEO_GENERATION_PENDING", pending.text
    attempt = facts(pending)["request_id"]
    assert row(ctx.drive_root, attempt)["provider_receipt_binding"]["is_byok"] is True
    for kind in ("byok", "byok_reply"):
        assert receipts.read(ctx.drive_root, ctx.task_id, attempt, kind, ARGS["model"]) is None
    monkeypatch.setattr(video_tools, "_HELD", type(video_tools._HELD)())

    with monkeypatch.context() as patch:
        # Only this poll's read is affected; the recovery starts by proving the addressed row as usual.
        def fail_on_reply(_request):
            patch.setattr(video_tools, "_row", unavailable)
            if not mode_readable:
                patch.setattr(receipts, "_row", unavailable)
            return done(cost=0.05)

        patch.setitem(provider.script, ("GET", "/api/v1/videos/job_1"), [fail_on_reply])
        reply = registry.execute_result("recover_video", {"request_id": attempt, "wait_sec": 0})
    assert video_tools._row is lookup and reply.code == "OK" and facts(reply)["actual_cost_usd"] is None, reply.text
    first, _ = receipts.read(ctx.drive_root, ctx.task_id, attempt, "terminal", ARGS["model"])
    assert "price" not in first
    again = registry.execute_result("recover_video", {"request_id": attempt})
    assert facts(again)["cost_final"] is False and facts(again)["video"] == facts(reply)["video"]
    assert provider.requests == [("POST", "/api/v1/videos"), ("GET", "/api/v1/videos/job_1"),
                                 ("GET", "/api/v1/videos/job_1"), ("GET", "/api/v1/videos/job_1/content?index=0")]


def test_media_receipt_preserves_mode_after_worker_exit(tmp_path, monkeypatch):
    registry, ctx = context(tmp_path)
    _lose_marker_files(monkeypatch)
    monkeypatch.setattr(receipts, "mark_mode", lambda *_: False)
    provider = openrouter(monkeypatch, job(status="completed"),
                          done(cost=None, usage={"cost": 0.05, "is_byok": True}), done(cost=0.05))
    attempt = facts(registry.execute_result("generate_video", ARGS))["request_id"]
    first = registry.execute_result("recover_video", {"request_id": attempt, "wait_sec": 0})
    assert first.code == "OK" and facts(first)["cost_final"] is False, first.text
    kept = receipts.read(ctx.drive_root, ctx.task_id, attempt, "media", ARGS["model"])
    assert kept[0]["is_byok"] is True and "price" not in kept[0]
    monkeypatch.setattr(video_tools, "_HELD", type(video_tools._HELD)())
    assert receipts.mode(ctx.drive_root, ctx.task_id, attempt, ARGS["model"], "openrouter") is True
    after_exit = registry.execute_result("recover_video", {"request_id": attempt, "refresh_price": True, "wait_sec": 0})
    assert after_exit.code == "OK" and facts(after_exit)["actual_cost_usd"] is None, after_exit.text
    assert facts(after_exit)["video"] == facts(first)["video"]
    assert provider.requests.count(("POST", "/api/v1/videos")) == 1
