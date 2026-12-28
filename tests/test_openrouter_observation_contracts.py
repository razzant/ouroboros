"""Costs, the wake and route inspection read one day of the same ledger the same way (#4951).

An absent cache-write count is unknown, never zero; a known zero is counted. A paid provider failure settles its bill
but is no accepted answer; an unresolved send is neither. ``base_served_by`` is where a call's cached prefix came
from, counted only for answered calls, and the public money field is ``cost``.
"""

from __future__ import annotations

from ouroboros import usage_accounting as ua
from ouroboros import usage_store
from ouroboros.physical_attempt_context import PhysicalAttemptContext
from tests._openrouter_wire import isolated as isolated
from tests._openrouter_wire import observe_route

MODEL = "z-ai/glm-5.3"


def _request(root, prefix=None, **binding):
    physical = PhysicalAttemptContext(
        profile="owner_max", rendered_mode="max", measurement_basis="fresh_route_usage", route_fp="fp",
        round_id="exec:round:1", target_total_tokens=None, capacity_total_tokens=1_000_000,
        context_target_miss=False, automatic_pass_used=False, prefix=prefix)
    return ua.AttemptRequest(
        model=MODEL, provider="openrouter", reservation_usd=5.0, global_limit_usd=1000.0, drive_root=root,
        task_id="t1", root_task_id="t1", category="subagent", source="test.or", candidate_measurement_kind="canonical_json_v1",
        candidate_raw_sha256="0" * 64, candidate_context_sha256="1" * 64, candidate_raw_size_bytes=2,
        candidate_context_size_bytes=1, physical_context=physical, **binding)


def _attempt(root, prefix, **binding):
    attempt = ua.reserve_attempt(_request(root, prefix, **binding))
    ua.mark_dispatched(attempt)
    return attempt


def _seed_day(root):
    (root / "state").mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(parents=True, exist_ok=True)
    usage_store.migrate_from_journal(root)
    known_zero = _attempt(root, {"departs": "append"})
    ua.settle_attempt(known_zero, {"prompt_tokens": 1_000_000, "completion_tokens": 10, "cached_tokens": 900_000,
                                   "cache_write_tokens": 0, "response_provider": "Wafer"}, cost_usd=0.12, cost_final=True)
    absent_write = _attempt(root, {"departs": "append", "base_served_by": "Wafer"})
    ua.settle_attempt(absent_write, {"prompt_tokens": 1_000_000, "completion_tokens": 10, "cached_tokens": 0,
                                     "response_provider": "Baidu"}, cost_usd=0.90, cost_final=True)
    paid_failure = _attempt(root, {"departs": "append", "base_served_by": "Baidu"})
    ua.settle_attempt(paid_failure, {"prompt_tokens": 400_000, "completion_tokens": 5, "cached_tokens": 0,
                                     "cache_write_tokens": 0, "response_provider": "Relace"}, cost_usd=0.40, cost_final=True)
    from ouroboros._usage_response import physical_failure_evidence

    refused = physical_failure_evidence(root, paid_failure.attempt_id, payload=None, exc=_ProviderAnswered())
    with ua._locked(root) as view:  # the failure facts the writer leaves for a refused answer beside its settled bill
        row = view.attempt(paid_failure.attempt_id)
        view.record_evidence(paid_failure.attempt_id, {"physical_failure": refused}, expected_revision=row["revision"])
    ua.mark_unresolved(_attempt(root, {"departs": "append"}), "TimeoutError: no answer")
    return known_zero, absent_write, paid_failure


def test_costs_wake_and_inspection_read_the_same_day(tmp_path, monkeypatch):
    from ouroboros.consciousness_view import _cache_writes_line, _uncached_input_line, cache_writes_text
    from ouroboros.gateway.cost_period import cost_period
    from ouroboros.route_inspection import _empirical_route_stats

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    _seed_day(tmp_path)

    costs = cost_period(tmp_path, "24h")
    uncached = costs["uncached_input"]
    # The known zero counts: 1,000,000 - 900,000 read - 0 written; the absent write count is no zero and adds nothing.
    assert sum(row["uncached_tokens"] for row in uncached) == 100_000 + 400_000
    assert not any(row["class"] == "moved_upstream" and row["detail"] == "Wafer -> Baidu" for row in uncached)
    wake = cache_writes_text(tmp_path)  # the wake reads the same 24 h view, with the same split
    assert wake == (f"{_cache_writes_line(costs['cache_writes'])}\n- install uncached input (24 h): "
                    f"{_uncached_input_line(uncached)}")

    seen = _empirical_route_stats(tmp_path, provider="openrouter", model_candidates=(MODEL,), period="24h")
    assert (seen["settled_calls"], seen["accepted_calls"], seen["failed_calls"], seen["unresolved_calls"]) == (3, 2, 1, 1)
    assert seen["cost"] == 1.42 and "cost_usd" not in seen  # a paid failure's bill is spend, not an answer
    assert {up["provider"]: (up["accepted_calls"], up["failed_calls"], up["unresolved_calls"])
            for up in seen["by_upstream"]} == {"Wafer": (1, 0, 0), "Baidu": (1, 0, 0), "Relace": (0, 1, 0),
                                               "(unlabelled)": (0, 0, 1)}  # no answer named an upstream
    # Cache-base provenance describes answered calls only: Baidu extended Wafer's prefix; the failure is not counted.
    assert (seen["cache_base_known_calls"], seen["cache_base_other_upstream_calls"]) == (1, 1)
    assert not any(key.startswith(("adjacent_upstream", "upstream_switch")) for key in seen)

    # The client's GET reads the same day through the same backend (cached catalog only, nothing fetched).
    observed = observe_route(tmp_path, monkeypatch, MODEL)
    counted = ("settled_calls", "accepted_calls", "failed_calls", "unresolved_calls", "cost", "by_upstream",
               "cache_base_known_calls", "cache_base_other_upstream_calls")
    assert {key: observed[key] for key in counted} == {key: seen[key] for key in counted}


_BINDING = {"endpoint": "https://openrouter.invalid/api/v1", "credential_sha256": "0" * 64}


class _ProviderAnswered(RuntimeError):
    status_code = 502  # the provider's own HTTP answer, with its error body

    def __init__(self):
        super().__init__("upstream refused")
        self.body = {"error": {"code": 502, "message": "upstream refused"}}


def test_an_answer_and_its_bill_are_counted_apart(tmp_path, monkeypatch):
    """A price applied after the send settles money, never an answer; a provider-stated failure is failed, billed or
    not; a reply's failure is the adapter's own reading of it (a Chat ``error`` finish fails, a usable completion beside
    a nonfatal error does not)."""
    from ouroboros.route_inspection import _empirical_route_stats

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    (tmp_path / "state").mkdir(parents=True, exist_ok=True)
    usage_store.migrate_from_journal(tmp_path)

    def price(attempt, cost):
        fact = {"attempt_id": attempt.attempt_id, "provider": "openrouter", "cost_usd": cost,
                "evidence_ref": "synthetic:generation", "binding": dict(_BINDING)}
        assert ua.apply_provider_price_receipt(tmp_path, attempt.attempt_id, fact)["status"] == "applied"

    abandoned = _attempt(tmp_path, None, provider_receipt_binding=dict(_BINDING))
    ua.terminalize_abandoned_attempt(abandoned, reason="owner_task_terminal")
    price(abandoned, 0.07)
    timed_out = _attempt(tmp_path, None, provider_receipt_binding=dict(_BINDING))
    ua.mark_unresolved(timed_out, "TimeoutError: no answer")
    price(timed_out, 0.05)
    answered = _attempt(tmp_path, None, provider_receipt_binding=dict(_BINDING))
    ua.settle_attempt(answered, {"prompt_tokens": 10, "completion_tokens": 2, "response_provider": "Wafer"})
    price(answered, 0.03)
    with ua.capture_attempt_ids() as sends:
        try:
            ua.execute_physical_attempt(_request(tmp_path), lambda: (_ for _ in ()).throw(_ProviderAnswered()))
        except _ProviderAnswered:
            pass
        ua.execute_physical_attempt(_request(tmp_path), lambda: {  # no top-level error: the finish says it
            "choices": [{"finish_reason": "error", "message": {"content": "partial"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1, "cost": 0.01}})
        ua.execute_physical_attempt(_request(tmp_path), lambda: {  # a nonfatal error beside a usable completion
            "error": {"code": 500, "message": "late warning"},
            "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1, "cost": 0.02}})
    ua.mark_unresolved(_attempt(tmp_path, None), "TimeoutError: no answer")

    with usage_store.hold(tmp_path) as txn:
        rows = {name: txn.attempt(attempt_id) for name, attempt_id in (
            ("abandoned", abandoned.attempt_id), ("timed_out", timed_out.attempt_id),
            ("answered", answered.attempt_id), *zip(("refused", "error_finish", "nonfatal"), sends))}
    assert rows["abandoned"]["provider_price_receipt"]["prior"] == {"state": "settled", "settle_reason": "abandoned"}
    assert rows["timed_out"]["provider_price_receipt"]["prior"] == {"state": "unresolved", "settle_reason": None}
    assert rows["answered"]["provider_price_receipt"]["prior"] == {"state": "settled", "settle_reason": None}
    assert rows["refused"]["state"] == "unresolved" and rows["refused"]["physical_failure"]["provider_status_code"] == 502
    assert rows["error_finish"]["physical_failure"]["stage"] == "response_body_error"
    assert "physical_failure" not in rows["nonfatal"]

    seen = _empirical_route_stats(tmp_path, provider="openrouter", model_candidates=(MODEL,), period="24h")
    assert (seen["calls"], seen["accepted_calls"], seen["failed_calls"], seen["unresolved_calls"]) == (7, 2, 2, 3)
    assert seen["settled_calls"] == 5 and seen["cost"] == 0.18  # every settled bill, the late prices included


def test_a_cut_stream_stays_unresolved_however_it_was_priced(isolated, monkeypatch):
    """A stream the wire cut after partial output carries no provider verdict: it is ``unresolved`` whether its price
    came in the stream, later or not at all. A terminal body the parser rejects, and a provider's own error status in
    the stream, stay ``failed``. Every settled bill is still spend, and the ledger settles as it did before."""
    import httpx
    import pytest

    from ouroboros import pricing
    from tests._openrouter_wire import WireResponse, chunk, completion, payload, rows, run_driver, sse, target

    monkeypatch.setattr(pricing, "get_pricing", lambda **_: {})
    monkeypatch.setattr(pricing, "read_openrouter_endpoint_catalog", lambda *_a, **_k: ({}, ""))
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(isolated))
    paid = completion()["usage"]  # $0.25 reported by the provider
    wires = {
        "paid_cut": (sse(chunk({"content": "partial"}, usage=paid), done=False), httpx.ReadError("lost stream")),
        "late_paid_cut": (sse(chunk({"content": "partial"}), done=False), httpx.RemoteProtocolError("peer closed")),
        "rejected_body": (sse(chunk({"tool_calls": 1}, "stop", usage=paid)), None),
        "provider_error": (sse(chunk({"content": "partial"}, usage=paid), {"error": {"code": 503}}, done=False), None),
    }
    sent = {}
    for name, (wire, failure) in wires.items():
        with ua.capture_attempt_ids() as attempt, pytest.raises(Exception):
            run_driver(lambda _w=wire, _f=failure, **_kw: WireResponse(_w, failure=_f), payload(stream=True), target())
        sent[name], = attempt
    ledger = {name: next(row for row in rows(isolated) if row["attempt_id"] == attempt_id)
              for name, attempt_id in sent.items()}
    assert {name: row["state"] for name, row in ledger.items()} == {
        "paid_cut": "settled", "late_paid_cut": "unresolved", "rejected_body": "settled", "provider_error": "settled"}
    late = ledger["late_paid_cut"]
    fact = {"attempt_id": late["attempt_id"], "provider": "openrouter", "cost_usd": 0.05,
            "evidence_ref": "synthetic:generation", "binding": late["provider_receipt_binding"]}
    assert ua.apply_provider_price_receipt(isolated, late["attempt_id"], fact)["status"] == "applied"

    seen = observe_route(isolated, monkeypatch, "openrouter::vendor/test-stream")
    assert (seen["calls"], seen["accepted_calls"], seen["failed_calls"], seen["unresolved_calls"]) == (4, 0, 2, 2)
    assert (seen["unresolved_causes"]["connection_lost"], seen["unresolved_causes"]["unknown"]) == (1, 1)
    assert seen["settled_calls"] == 4 and seen["cost"] == pytest.approx(0.8)  # 3 x $0.25 in the stream, $0.05 later
    # the ledger fact behind it: only the rejected body ended whole; the provider's error carries its own status
    assert [ledger[name]["physical_failure"]["stream_rejected"] for name in wires] == [False, False, True, False]
