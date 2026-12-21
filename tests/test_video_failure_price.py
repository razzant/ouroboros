"""One explicit USD reconciliation rule for OpenRouter video failures."""

import copy
import time

import httpx
import pytest

from ouroboros import usage_accounting as ua, usage_store
from ouroboros._usage_response import BYOK_COST_BASIS
from ouroboros.gateways.video_api import VideoAPIError, _attach_receipt
from ouroboros.video_order_receipts import video_billing_mode, video_job_price


@pytest.mark.parametrize("outer_total,upstream,expected", [
    pytest.param(0.45, 0.40, 0.45, id="agreeing-wallet-split-finalizes-bill"),
    pytest.param(0.46, 0.40, None, id="conflicting-total-stays-open"),
    pytest.param(0.45, None, None, id="missing-wallet-share-stays-open"),
])
def test_failed_create_settles_agreeing_http_wallet_split(tmp_path, monkeypatch, outer_total, upstream, expected):
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    req = ua.AttemptRequest(model="openrouter@work::vendor/model", provider="openrouter", connection="work",
                            connection_revision="api:work#rev", drive_root=tmp_path, task_id="job-owner",
                            root_task_id="job-owner", force_unknown_reservation=True, global_limit_usd=100,
                            category="video_generation", allow_live_fetch=False, provider_reported_cost_only=True,
                            provider_receipt_binding={"api_surface": "video_generation", "recipient": "synthetic-bound"})
    usage = {"cost": 0.05, "is_byok": True, "cost_details": {"upstream_inference_cost": upstream}}
    body = {"total_cost_usd": outer_total, "error": {"code": 403, "message": "Synthetic error", "usage": usage}}
    error = VideoAPIError("VIDEO_PROVIDER_REJECTED", "Synthetic response", status_code=403)
    _attach_receipt(error, httpx.Response(403, json=body), "POST", "https://openrouter.ai/api/v1/videos",
                    time.monotonic() + 30)
    attempts = []

    def send():
        raise error

    with pytest.raises(VideoAPIError):
        ua.execute_physical_attempt(req, send, before_dispatch=attempts.append, task_receiver=False)
    with usage_store.read(tmp_path) as txn:
        row = txn.attempt(attempts[0].attempt_id)
    assert row["state"] == ("unresolved" if expected is None else "settled")
    assert row.get("cost_usd") == expected and (row.get("cost_final") is True) == (expected is not None)
    assert row.get("cost_basis") == (BYOK_COST_BASIS if expected is not None else None)
    assert row["physical_failure"]["provider_status_code"] == 403


_SPLIT = {"cost": 0.05, "cost_details": {"upstream_inference_cost": 0.40}}


@pytest.mark.parametrize("fields,byok,expected", [
    pytest.param({"usage": {"cost": 0.02}, "error": {"usage": {"cost": 0.41}}}, False,
                 (None, True, ""), id="terminal-disagreement"),
    pytest.param({"usage": {"cost": 0.41}, "error": {"usage": {"cost": 0.41}}}, False,
                 (0.41, False, ""), id="terminal-agreement"),
    pytest.param({"total_cost_usd": 0.45, "error": {"usage": {**_SPLIT, "is_byok": True}}}, False,
                 (0.45, False, BYOK_COST_BASIS), id="nested-wallet-basis"),
    pytest.param({"usage": _SPLIT}, True, (0.45, False, BYOK_COST_BASIS), id="known-byok-marker-omitted"),
    pytest.param({"usage": {**_SPLIT, "is_byok": False}}, True, (None, True, ""), id="known-byok-denied"),
    pytest.param({"usage": {**_SPLIT, "is_byok": None}}, True, (None, True, ""), id="malformed-wallet-marker"),
    pytest.param({"usage": {"cost": 0.05}}, True, (None, True, ""), id="known-byok-incomplete"),
    pytest.param({"usage": {"cost": 0.05}}, None, (None, True, ""), id="uncertain-wallet-fee-only"),
    pytest.param({"usage": {**_SPLIT, "is_byok": True}}, None,
                 (0.45, False, BYOK_COST_BASIS), id="uncertain-wallet-resolved"),
    pytest.param({"usage": {"cost": 0}}, False, (None, False, ""), id="unqualified-zero-is-no-price"),
    pytest.param({"usage": {"cost": 0.21}}, None, (None, True, ""), id="bare-amount-may-be-fee"),
    pytest.param({"usage": {"cost": 0.21}, "metadata": {"is_byok": False}}, None, (0.21, False, ""), id="metadata-retail"),
    pytest.param({"error": {"usage": {"cost": 0.21}, "openrouter_metadata": {"usage": {"is_byok": False}}}}, None,
                 (0.21, False, ""), id="nested-error-metadata-retail"),
    pytest.param({"usage": {"cost": 0.21, "is_byok": False}, "error": {"metadata": {"is_byok": True}}}, None,
                 (None, True, ""), id="contradicting-carriers"),
    pytest.param({"total_cost_usd": 0}, False, (0.0, False, ""), id="explicit-zero"),
    pytest.param({}, False, (None, False, ""), id="absent-as-unknown"),
])
def test_failed_job_reconciles_original_reports_without_mutation(fields, byok, expected):
    body = copy.deepcopy({"id": "job-one", "status": "failed", **fields})
    original = copy.deepcopy(body)
    assert video_job_price(body, byok) == expected
    assert body == original


@pytest.mark.parametrize("body,expected", [
    pytest.param({}, (None, False), id="absent"),
    pytest.param("not a reply", (None, False), id="not-a-body"),
    pytest.param({"usage": {"is_byok": False}}, (False, False), id="usage-retail"),
    pytest.param({"error": {"metadata": {"usage": {"is_byok": True}}}}, (True, False), id="nested-error-metadata"),
    pytest.param({"is_byok": True, "openrouter_metadata": {"is_byok": True}}, (True, False), id="agreeing-carriers"),
    pytest.param({"usage": {"is_byok": False}, "error": {"usage": {"is_byok": True}}}, (None, True), id="contradiction"),
    pytest.param({"usage": {"is_byok": "true"}}, (None, True), id="malformed"),
])
def test_video_billing_mode_reads_every_carrier_of_one_reply(body, expected):
    assert video_billing_mode(body) == expected
