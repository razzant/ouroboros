from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import httpx

from ouroboros import usage_accounting as ua
from ouroboros import usage_journal, usage_store
from tests._usage_store_testing import ledger_rows


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    root = tmp_path / "data"
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(root / "settings.json"))
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    (root / "state").mkdir(parents=True)
    # The reservation prices the task's own observed cache split; keep that
    # process-local memory out of the next test.
    ua._reset_task_cache_splits()
    return root


def _request(data_root, **overrides):
    values = {
        "model": "openai/gpt-5.2",
        "provider": "openai",
        "reservation_usd": 1.0,
        "drive_root": data_root,
        "task_id": "child",
        "root_task_id": "root",
        "source": "test",
    }
    values.update(overrides)
    return ua.AttemptRequest(**values)


def _ledger(data_root):
    """Every attempt's CURRENT row in write order (the store keeps no superseded
    transition rows, so an attempt reads as its latest state)."""
    return ledger_rows(data_root)


def test_attempt_lifecycle_and_root_projection(data_root):
    reservation = ua.reserve_attempt(_request(data_root, root_limit_usd=2.0))
    ua.mark_dispatched(reservation)
    ua.settle_attempt(
        reservation,
        {"prompt_tokens": 10, "completion_tokens": 5},
        cost_usd=0.25,
        cost_final=True,
    )

    projection = ua.usage_projection(data_root, include_roots=True)
    assert projection["settled_usd"] == 0.25
    assert projection["confirmed_usd"] == 0.25
    assert projection["cost_final"] is True
    assert projection["by_root"]["root"]["settled_usd"] == 0.25
    assert projection["by_root"]["root"]["limit_usd"] == 2.0
    assert "by_root" not in ua.usage_projection(data_root)  # the per-root map is an explicit request
    rows = _ledger(data_root)
    assert [row["state"] for row in rows] == ["settled"]  # one row per attempt, updated in place
    assert [(row["seq"], row["revision"]) for row in rows] == [(3, 3)]


def test_unresolved_reason_is_redacted_before_truncation_and_fails_closed(
    data_root, monkeypatch,
):
    secret = "dXNlcjpiYXNpYy1zZWNyZXQtdmFsdWU="
    reservation = ua.reserve_attempt(_request(data_root))
    ua.mark_dispatched(reservation)
    ua.mark_unresolved(reservation, f"{'x' * 485} Basic {secret}")

    reason = _ledger(data_root)[-1]["reason"]
    assert secret not in reason
    assert reason.endswith(" ***REDACTED***")

    from ouroboros import observability

    monkeypatch.setattr(
        observability,
        "redact_projection",
        lambda _value: (_ for _ in ()).throw(RuntimeError("redactor failed")),
    )
    fallback = ua.reserve_attempt(_request(data_root, task_id="fallback"))
    ua.mark_dispatched(fallback)
    raw = f"must-not-persist:{secret}"
    facts = ua._provider_exception_facts(RuntimeError(raw))
    assert facts == (
        None,
        "",
        "RuntimeError",
        "RuntimeError: provider error details unavailable",
    )
    assert raw not in json.dumps(facts)
    ua.mark_unresolved(fallback, raw)
    assert _ledger(data_root)[-1]["reason"] == "provider_outcome_unknown:redaction_failed"


def test_projection_uses_explicit_runtime_limit_over_environment(data_root):
    assert ua.usage_projection(data_root, global_limit_usd=7.5)["limit_usd"] == 7.5


def test_projection_fallback_uses_the_shipped_total_budget(data_root, monkeypatch):
    from ouroboros.config import SETTINGS_DEFAULTS

    monkeypatch.delenv("TOTAL_BUDGET", raising=False)

    assert ua.usage_projection(data_root)["limit_usd"] == SETTINGS_DEFAULTS["TOTAL_BUDGET"]


def test_a_bucket_whose_rows_disclosed_no_token_counts_reports_absence_not_zero(data_root):
    """`disclosed_tokens` keeps null as null at the ROW level, on the control schema's
    own instruction ("null until a harness reported it — never render null as 0"), and
    then `_breakdown_bucket` summed `int(row.get(field) or 0)` and handed back a
    confident 0. So a page of delegated sessions that reported no token counts at all
    displayed "0 tokens used" — the same render-unknown-as-zero claim this module
    refuses one axis over for cost.

    A bucket is absent only when NOT ONE contributing row has the count; a bucket where
    some rows reported still sums the ones that did, rather than being erased by the
    ones that did not."""
    ua.record_subscription_session(
        "sess-silent", drive_root=data_root, route="codex", task_id="t1",
        prompt_tokens=None, completion_tokens=None, cached_tokens=None,
        spend_usd=0.0, spend_estimated=False,
    )
    silent = ua.usage_breakdown(data_root)
    assert silent["prompt_tokens"] is None
    assert silent["completion_tokens"] is None
    assert silent["total_tokens"] is None
    assert silent["cached_tokens"] is None
    # The row itself is still counted — absence of TOKENS is not absence of the row.
    assert silent["subscription_sessions"] == 1

    ua.record_subscription_session(  # a session's input axes are its normalized split
        "sess-reporting", drive_root=data_root, route="codex", task_id="t1",
        prompt_tokens=120, completion_tokens=None, cached_tokens=None, spend_usd=0.0, spend_estimated=False,
        input_token_usage={"total_tokens": 120, "cache_read_tokens": None, "cache_write_tokens": None},
    )
    mixed = ua.usage_breakdown(data_root)
    assert mixed["prompt_tokens"] == 120           # the one that reported
    assert mixed["completion_tokens"] is None      # still nobody
    assert mixed["total_tokens"] == 120            # a real total of what was measured

    # And a MEASURED zero stays a zero: the fix must not turn every 0 into absence.
    ua.record_subscription_session(
        "sess-real-zero", drive_root=data_root, route="codex", task_id="t1",
        prompt_tokens=0, completion_tokens=0, cached_tokens=0, spend_usd=0.0, spend_estimated=False,
        input_token_usage={"total_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0},
    )
    measured = ua.usage_breakdown(data_root)
    assert measured["completion_tokens"] == 0
    assert measured["cached_tokens"] == 0


def test_status_prints_a_token_sum_no_row_reported_as_unknown_never_zero(tmp_path, monkeypatch):
    """A model reached only through sessions without an input split has no known input sum; /status and
    its per-model line say so instead of printing 0, and a known sum still prints as a number."""
    from supervisor import state

    prior = state.DRIVE_ROOT
    state.init(tmp_path)
    monkeypatch.setenv("TOTAL_BUDGET", "0")  # no global limit
    try:
        state.save_state({})
        bucket = {"physical_calls": 3, "accounted_usd": 0.0, "settled_usd": 0.0, "prompt_tokens": None,
                  "completion_tokens": 45, "cached_tokens": None}
        ledger = {**bucket, "by_model": {"agy-model": dict(bucket), "api-model": {**bucket, "prompt_tokens": 7}}}
        monkeypatch.setattr(ua, "usage_breakdown", lambda *_a, **_k: dict(ledger))
        text = state.status_text({}, [], {})
    finally:
        state.init(prior)
    assert "prompt_tokens: unknown, completion_tokens: 45, cached_tokens: unknown" in text
    assert "agy-model: $0.00 (3 calls, ?p/45c tok)" in text and "api-model: $0.00 (3 calls, 7p/45c tok)" in text


@pytest.mark.parametrize(("budget", "line", "remaining"), [
    ("0", "budget_total: no limit", "budget_remaining: no limit"), ("7", "budget_total: $7", "budget_remaining: $7")])
def test_status_names_the_live_limit_and_says_when_there_is_none(tmp_path, monkeypatch, budget, line, remaining):
    """/status reads the one resolver: the owner's non-positive budget is no limit, on both lines, never "$0" or
    "$inf"."""
    from supervisor import state

    prior = state.DRIVE_ROOT
    state.init(tmp_path)
    monkeypatch.setenv("TOTAL_BUDGET", budget)
    try:
        state.save_state({})
        usage_store.migrate_from_journal(tmp_path)
        text = state.status_text({}, [], {})
    finally:
        state.init(prior)
    assert line in text.splitlines() and remaining in text.splitlines()
    assert "budget_total: $0" not in text and "$inf" not in text


def test_breakdown_uses_final_rows_and_keeps_unattributed_explicit(data_root):
    reservation = ua.reserve_attempt(_request(
        data_root, category="review", prompt_tokens_estimate=10,
    ))
    ua.mark_dispatched(reservation)
    ua.settle_attempt(
        reservation,
        {"prompt_tokens": 10, "completion_tokens": 3, "cached_tokens": 2},
        cost_usd=0.2,
        cost_final=True,
    )
    external_id = ua.record_unmetered_external_dispatch(
        "skill-call-1",
        drive_root=data_root,
        provider="external-skill",
        category="skill",
        prompt_tokens=4,
        completion_tokens=1,
    )

    breakdown = ua.usage_breakdown(data_root)
    assert breakdown["physical_calls"] == 2
    assert breakdown["prompt_tokens"] == 14
    assert breakdown["completion_tokens"] == 4
    assert breakdown["confirmed_usd"] == 0.2
    assert breakdown["unknown_unmetered"] == 1
    assert breakdown["by_model"]["openai/gpt-5.2"]["physical_calls"] == 1
    assert breakdown["by_provider"]["external-skill"]["unknown_unmetered"] == 1
    assert breakdown["by_category"]["skill"]["physical_calls"] == 1
    assert breakdown["unattributed"]["model"]["physical_calls"] == 1
    assert external_id.startswith("external-")


def test_external_unmetered_dispatch_is_idempotent_and_conflict_checked(data_root):
    first = ua.record_unmetered_external_dispatch(
        "stable-id", drive_root=data_root, provider="skill", task_id="t",
    )
    second = ua.record_unmetered_external_dispatch(
        "stable-id", drive_root=data_root, provider="skill", task_id="t",
    )
    assert first == second
    assert len(_ledger(data_root)) == 1
    with pytest.raises(ua.UsageAccountingError, match="conflicting"):
        ua.record_unmetered_external_dispatch(
            "stable-id", drive_root=data_root, provider="different", task_id="t",
        )


@pytest.mark.parametrize("failure", [TimeoutError, httpx.WriteTimeout])
def test_provider_failure_remains_unresolved(data_root, failure):
    """A request cut while it was being sent keeps its reservation too: only our own engine is known to drop one."""
    sends = 0

    def fail():
        nonlocal sends
        sends += 1
        raise failure("transport timeout")

    with pytest.raises(failure):
        ua.execute_physical_attempt(_request(data_root), fail)
    assert sends == 1
    projection = ua.usage_projection(data_root)
    assert projection["unresolved_upper_bound_usd"] == 1.0
    assert _ledger(data_root)[-1]["state"] == "unresolved"


@pytest.mark.parametrize("failure", [httpx.ConnectError, httpx.ConnectTimeout])
def test_generic_physical_attempt_releases_typed_connect_failure(data_root, failure):
    with pytest.raises(failure):
        ua.execute_physical_attempt(
            _request(data_root),
            lambda: (_ for _ in ()).throw(failure("no connection")),
        )
    assert (_ledger(data_root)[-1]["state"], _ledger(data_root)[-1]["reason"]) == (
        "released", f"before_dispatch_failed:{failure.__name__}")
    assert ua.usage_projection(data_root)["unresolved_upper_bound_usd"] == 0.0


def test_abandoned_attempt_closes_with_its_price_honestly_unknown(data_root):
    reservation = ua.reserve_attempt(_request(data_root))
    ua.mark_dispatched(reservation)

    assert ua.terminalize_abandoned_attempt(reservation, reason="child aborted") == "settled"
    projection = ua.usage_projection(data_root)
    assert projection["unresolved_upper_bound_usd"] == projection["accounted_usd"] == 1.0
    assert projection["confirmed_usd"] == 0.0 and projection["cost_final"] is False
    assert _ledger(data_root)[-1]["settle_reason"] == "abandoned"
    # Idempotent: a terminal attempt is never transitioned again.
    assert ua.terminalize_abandoned_attempt(reservation, reason="again") == "settled"
    assert [(row["state"], row["revision"]) for row in _ledger(data_root)] == [("settled", 3)]


def test_abandoned_attempt_before_dispatch_is_released(data_root):
    reservation = ua.reserve_attempt(_request(data_root))

    assert ua.terminalize_abandoned_attempt(reservation, reason="never started") == "released"
    projection = ua.usage_projection(data_root)
    assert projection["reserved_usd"] == 0.0
    assert projection["unresolved_upper_bound_usd"] == 0.0


def test_lock_failure_is_fail_closed_before_send(data_root, monkeypatch):
    import ouroboros.platform_layer as platform

    monkeypatch.setattr(platform, "acquire_exclusive_file_lock", lambda *args, **kwargs: None)
    sends = 0

    def send():
        nonlocal sends
        sends += 1

    with pytest.raises(ua.UsageAccountingError):
        ua.execute_physical_attempt(_request(data_root), send)
    assert sends == 0


def test_relative_or_mock_like_drive_root_never_writes_cwd(data_root):
    with pytest.raises(ua.UsageAccountingError, match="must be absolute"):
        ua.reserve_attempt(_request(data_root, drive_root="."))


def test_paid_response_survives_settlement_storage_failure(data_root, monkeypatch):
    def broken_settle(*args, **kwargs):
        raise OSError("disk full after response")

    monkeypatch.setattr(ua, "settle_attempt", broken_settle)
    response = {"usage": {"prompt_tokens": 3, "completion_tokens": 2}}
    assert ua.execute_physical_attempt(_request(data_root), lambda: response) is response
    assert _ledger(data_root)[-1]["state"] == "unresolved"
    assert ua.usage_projection(data_root)["unresolved_upper_bound_usd"] == 1.0


def _store_fails(monkeypatch, times):
    """The money store refuses ``times`` settled writes and works again."""
    write, left = usage_store.Txn.write, [times]

    def flaky(txn, row, previous=None):
        if row.get("state") == "settled" and left[0]:
            left[0] -= 1
            raise sqlite3.OperationalError("disk I/O error")
        return write(txn, row, previous)

    monkeypatch.setattr(usage_store.Txn, "write", flaky)
    return left


def _reply(cost):
    return {"id": "r", "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "cost": cost}}


class _Failed(RuntimeError):
    status_code = 502

    def __init__(self, cost):
        super().__init__("failed after work")
        self.body = {"error": {"code": 502, "message": "bad"}, "usage": _reply(cost)["usage"]}


def _send(data_root, door):
    ask = _request(data_root, provider="openrouter", model="openai/gpt-x")
    if door == "reply":
        return ua.execute_physical_attempt(ask, lambda: _reply(2.0))
    with pytest.raises(_Failed):
        ua.execute_physical_attempt(ask, lambda: (_ for _ in ()).throw(_Failed(2.0)))


@pytest.mark.parametrize("door", ["reply", "failed call with its bill"])
def test_a_known_bill_counts_for_the_next_admission_when_its_first_write_fails(data_root, monkeypatch, door):
    monkeypatch.setenv("TOTAL_BUDGET", "2")
    left = _store_fails(monkeypatch, 1)
    _send(data_root, door)
    [row] = _ledger(data_root)
    assert left == [0] and (row["state"], row["cost_usd"], row["cost_final"]) == ("settled", 2.0, True)
    assert ua.last_physical_attempt_capture().state == "settled"
    with pytest.raises(ua.BudgetExceeded):
        ua.reserve_attempt(_request(data_root, provider="openrouter", task_id="next", root_task_id="next"))


def test_a_bill_refused_twice_keeps_the_answer_and_leaves_its_bound_open(data_root, monkeypatch):
    left = _store_fails(monkeypatch, 5)
    assert _send(data_root, "reply")["id"] == "r"
    [row] = _ledger(data_root)
    assert left == [3], "one repeat, then the caller's own fallback"
    assert (row["state"], row["reason"]) == ("unresolved", "post_response_accounting_failed:UsageAccountingError")


def test_a_bill_that_landed_before_the_call_raised_is_returned_as_stored(data_root, monkeypatch):
    from ouroboros import swarm_receipt

    raised = []

    def after_commit(*_args, **_kwargs):
        if len(raised) < 1 and _ledger(data_root)[0]["state"] == "settled":
            raised.append(1)
            raise OSError("the lock's release failed after COMMIT")

    monkeypatch.setattr(swarm_receipt, "usage_changed", after_commit)
    _send(data_root, "reply")
    [row] = _ledger(data_root)
    assert raised and (row["state"], row["cost_usd"], row["revision"]) == ("settled", 2.0, 3)
    assert ua.last_physical_attempt_capture().state == "settled" and ua.usage_projection(data_root)["settled_usd"] == 2.0


@pytest.mark.parametrize("pending", [False, True])
def test_a_whole_receipt_that_landed_before_the_call_raised_is_written_once(data_root, monkeypatch, pending):
    """Voice records a receipt with no send of ours before it: its caller gets the reservation, not an accounting error."""
    from ouroboros import swarm_receipt

    raised = []
    monkeypatch.setattr(swarm_receipt, "usage_changed", lambda *_a, **_k: raised or (_ for _ in ()).throw(
        raised.append(1) or OSError("the lock's release failed after COMMIT")))
    usage = {"prompt_tokens": 10, "completion_tokens": 5}
    reservation = ua.record_received_attempt(_request(data_root), usage, cost_usd=0.5, pending=pending)
    [row] = _ledger(data_root)
    assert raised and row["attempt_id"] == reservation.attempt_id
    assert (row["state"], row.get("cost_usd"), row["revision"]) == (("dispatched", None, 2) if pending else ("settled", 0.5, 3))


def test_a_completed_search_counts_its_bill_when_the_first_write_fails(data_root, monkeypatch):
    from ouroboros import net_transport
    from ouroboros.tools import search

    monkeypatch.setattr(search, "_responses_search_candidate", lambda *a: (
        {"provider": "openai"}, {}, _request(data_root, provider="openai"), lambda r: None))
    body = {"id": "s", "output": [], "usage": {"input_tokens": 10, "output_tokens": 5, "cost": 0.14}}
    done = SimpleNamespace(model_dump=lambda: json.loads(json.dumps(body)), **body)
    monkeypatch.setattr(net_transport, "web_search_openai_client", lambda **k: SimpleNamespace(
        responses=SimpleNamespace(create=lambda **k: iter([
            SimpleNamespace(type="response.output_text.delta", delta="found"),
            SimpleNamespace(type="response.completed", response=done)]))))
    ctx = SimpleNamespace(task_id="child", task_metadata={"root_task_id": "dominant"}, pending_events=[], drive_root=data_root)
    _store_fails(monkeypatch, 1)
    out = json.loads(search._web_search_openai(ctx, "q", model="gpt", _resolved_target={
        "provider": "openai", "api_key": "k", "base_url": "https://api.openai.com/v1"}))
    [row] = _ledger(data_root)
    assert out["answer"] == "found" and (row["state"], row["cost_usd"]) == ("settled", 0.14)
    assert ctx.pending_events[-1]["cost"] == 0.14


def test_a_receipt_recorded_whole_is_written_again_when_its_first_write_fails(data_root, monkeypatch):
    """A voice call's receipt has no reservation to fall back to: unwritten, its money is in no row at all."""
    left = _store_fails(monkeypatch, 1)
    ua.record_received_attempt(_request(data_root), {"prompt_tokens": 10, "completion_tokens": 5}, cost_usd=0.5)
    [row] = _ledger(data_root)
    assert left == [0] and (row["state"], row["cost_usd"]) == ("settled", 0.5)


def test_paid_response_survives_usage_extractor_failure(data_root):
    response = object()

    def broken_extractor(_response):
        raise ValueError("malformed provider usage")

    assert ua.execute_physical_attempt(
        _request(data_root), lambda: response, extractor=broken_extractor,
    ) is response
    assert _ledger(data_root)[-1]["state"] == "unresolved"


def test_provider_reported_zero_cost_is_final_not_missing(data_root):
    response = {
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "cost": 0},
    }
    ua.execute_physical_attempt(_request(data_root), lambda: response)
    projection = ua.usage_projection(data_root)
    assert projection["confirmed_usd"] == 0
    assert projection["unknown_unmetered"] == 0
    assert projection["cost_final"] is True
    assert _ledger(data_root)[-1]["cost_usd"] == 0


@pytest.mark.parametrize("raised", [False, True], ids=["returned", "raised"])
@pytest.mark.parametrize("usage,outer,expected", [
    ({"cost_usd": "0.04"}, {}, 0.04),
    ({"cost_usd": 0}, {}, None),
    ({"cost_usd": 0}, {"total_cost_usd": 0}, 0.0),
    ({"cost_usd": 0.02, "cost": 0.03}, {}, None),
    ({"cost_usd": 0.02}, {"total_cost_usd": 0.03}, None),
    ({"cost_usd": 0.02}, {"error": {"code": 502, "usage": {"cost": 0.03}}}, None),
    ({"cost_usd": 0.02, "is_byok": True, "cost": 0}, {}, None),
    pytest.param({"cost_usd": 0, "completion_tokens": 0},
                 {"error": {"code": 502, "metadata": {"usage": {"cost_usd": 0.04}}}}, None,
                 id="metadata-rules-out-zero"),
    pytest.param({"cost_usd": 0.04}, {"metadata": {"usage": {"cost_usd": 0.02}}}, 0.04,
                 id="metadata-is-only-a-lower-bound"),
    pytest.param({"cost": 0.02}, {"metadata": {"usage": {"cost_usd": 0.04}}}, None,
                 id="standard-below-metadata"),
    pytest.param({"cost_usd": 0.02, "cost_details": {"upstream_inference_cost": 0.25}}, {}, None,
                 id="failure-below-upstream-share"),
    pytest.param({}, {"metadata": {"usage": {"cost_usd": 0.04}}}, None, id="metadata-alone-cannot-bill"),
])
def test_a_failed_gateway_request_needs_an_undisputed_bill(data_root, raised, usage, outer, expected):
    error = _Failed(None)
    # An SDK can raise with just the decoded inner object. A returned error keeps the outer envelope.
    error.body = {"usage": {"completion_tokens": 3, **usage}, **outer}
    ask = _request(data_root, provider="openai-compatible", model="gateway/model", provider_reported_cost_only=True)
    if raised:
        with pytest.raises(_Failed):
            ua.execute_physical_attempt(ask, lambda: (_ for _ in ()).throw(error))
    else:
        ua.execute_physical_attempt(ask, lambda: {"error": {"code": 502}, **error.body})
    row, = _ledger(data_root)
    assert row["state"] == ("unresolved" if expected is None else "settled")
    assert (row.get("cost_usd"), bool(row.get("cost_final"))) == (expected, expected is not None)


def _released_journal_rows():
    return [
        {"seq": 1, "kind": "attempt", "attempt_id": "a1", "state": "reserved", "root_task_id": "root",
         "reservation_upper_bound_usd": 1.0, "ts": "2026-01-01T00:00:00Z"},
        {"seq": 2, "kind": "attempt", "attempt_id": "a1", "state": "released", "root_task_id": "root",
         "reservation_upper_bound_usd": 1.0, "reason": "not_dispatched", "ts": "2026-01-01T00:00:01Z"},
    ]


def _journal_text(rows):
    return "".join(json.dumps(row) + "\n" for row in rows)


def test_torn_final_journal_row_is_quarantined_at_import_but_midstream_corruption_fails(data_root):
    """The retired journal is read ONCE, by the store's import, with the
    validated reader: a torn final row is quarantined (integrity disclosed
    from then on), corruption before it refuses the import."""
    ledger = data_root / "state" / "usage_attempts.jsonl"
    ledger.write_text(_journal_text(_released_journal_rows()) + '{"seq":')

    projection = ua.usage_projection(data_root)
    assert projection["attempt_counts"]["released"] == 1
    assert projection["integrity_degraded"] is True
    assert projection["cost_final"] is False
    breakdown = ua.usage_breakdown(data_root)
    assert breakdown["integrity_degraded"] is True
    assert breakdown["cost_final"] is False
    assert (data_root / ua.QUARANTINE_REL).is_file()
    imported = (data_root / "state" / "usage_attempts.jsonl").read_text()  # kept in place, truncated
    assert imported == _journal_text(_released_journal_rows())  # the torn tail left for quarantine


@pytest.mark.parametrize(
    "field,value",
    (("seq", "not-a-number"), ("prompt_tokens", "not-a-number")),
)
def test_structurally_invalid_numeric_journal_tail_is_quarantined(data_root, field, value):
    row = {"seq": 3, "ts": "2026-01-01T00:00:00Z", "attempt_id": "tail-attempt", "kind": "attempt",
           "state": "reserved", "reservation_upper_bound_usd": 1.0, field: value}
    (data_root / "state" / "usage_attempts.jsonl").write_text(_journal_text([*_released_journal_rows(), row]))

    projection = ua.usage_projection(data_root)
    assert projection["integrity_degraded"] is True
    assert projection["cost_final"] is False
    assert projection["attempt_counts"]["released"] == 1


def test_quarantined_dispatch_journal_tail_makes_replay_evidence_degraded(data_root):
    reserved = {"seq": 1, "kind": "attempt", "attempt_id": "r1", "state": "reserved", "task_id": "replay-risk",
                "root_task_id": "replay-risk", "reservation_upper_bound_usd": 1.0, "ts": "2026-01-01T00:00:00Z"}
    corrupt_dispatch = {**reserved, "seq": 2, "state": "dispatched", "prompt_tokens": "torn"}
    (data_root / "state" / "usage_attempts.jsonl").write_text(_journal_text([reserved, corrupt_dispatch]))

    evidence = ua.usage_breakdown(data_root, task_id="replay-risk")
    assert evidence["physical_calls"] == 0
    assert evidence["integrity_degraded"] is True


def test_journal_corruption_before_the_final_row_refuses_the_import(data_root):
    rows = _released_journal_rows()
    (data_root / "state" / "usage_attempts.jsonl").write_text(
        json.dumps(rows[0]) + "\nnot-json\n" + json.dumps(rows[1]) + "\n")
    with pytest.raises(ua.UsageLedgerCorrupt):
        ua.usage_projection(data_root)
    assert not (data_root / usage_store.STORE_REL).exists()  # nothing half-imported


def test_structurally_invalid_final_journal_row_is_quarantined_but_midstream_is_fatal(data_root):
    bad = {"seq": 999, "kind": "attempt", "attempt_id": "bad-tail", "state": "dispatched"}
    (data_root / "state" / "usage_attempts.jsonl").write_text(_journal_text([*_released_journal_rows(), bad]))

    assert ua.usage_projection(data_root)["attempt_counts"] == {"released": 1}
    assert all(row.get("attempt_id") != "bad-tail" for row in _ledger(data_root))
    assert (data_root / ua.QUARANTINE_REL).is_file()

    other = data_root / "other"
    (other / "state").mkdir(parents=True)
    rows = _released_journal_rows()
    (other / "state" / "usage_attempts.jsonl").write_text(_journal_text([rows[0], {**bad, "seq": 2},
                                                                         {**rows[1], "seq": 3}]))
    with pytest.raises(ua.UsageLedgerCorrupt):
        ua.usage_projection(other)


def test_concurrent_writers_keep_monotonic_sequence(data_root):
    def one(index):
        reservation = ua.reserve_attempt(_request(data_root, task_id=f"t{index}"))
        ua.mark_dispatched(reservation)
        ua.settle_attempt(reservation, cost_usd=0.01, cost_final=True)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(one, range(16)))
    rows = _ledger(data_root)
    # One row per attempt; every transition took the next store write sequence.
    assert len(rows) == 16 and all(row["revision"] == 3 for row in rows)
    assert sorted(row["seq"] for row in rows) == [row["seq"] for row in rows]
    assert len({row["seq"] for row in rows}) == 16 and max(row["seq"] for row in rows) == 48
    assert ua.usage_projection(data_root)["settled_usd"] == 0.16


def test_known_spend_not_open_holds_is_checked_before_dispatch(data_root):
    """#1487: a $0.60 hold is exposure, so a second $0.50 call is admitted under $1;
    once a price is KNOWN at the limit, the next reservation is refused before dispatch."""
    first = ua.reserve_attempt(_request(data_root, reservation_usd=0.6, global_limit_usd=1.0))
    second = ua.reserve_attempt(_request(data_root, reservation_usd=0.5, global_limit_usd=1.0))
    assert [row["state"] for row in _ledger(data_root)] == ["reserved", "reserved"]
    ua.release_attempt(second)
    ua.mark_dispatched(first)
    ua.settle_attempt(first, {}, cost_usd=1.0, cost_final=False)  # a disclosed estimate is known
    with pytest.raises(ua.BudgetExceeded, match=r"known=\$1\.000000"):
        ua.reserve_attempt(_request(data_root, reservation_usd=0.01, global_limit_usd=1.0))
    assert sorted(row["state"] for row in _ledger(data_root)) == ["released", "settled"]


def test_live_openrouter_catalog_produces_known_reservation(data_root, monkeypatch):
    from ouroboros import pricing

    # Isolate every process-local catalog state carrier.  A prior failed fetch
    # may leave a short retry cooldown (or an in-progress marker), which must
    # not suppress this test's deterministic synthetic provider response.
    monkeypatch.setattr(pricing, "_cached_pricing", {})
    monkeypatch.setattr(pricing, "_pricing_fetched_at", {})
    monkeypatch.setattr(pricing, "_pricing_retry_after", {})
    monkeypatch.setattr(pricing, "_pricing_fetch_in_progress", set())
    monkeypatch.setattr(
        "ouroboros.llm.fetch_openrouter_pricing",
        lambda **kwargs: {"openai/gpt-new": (2.0, None, None, 8.0)},
    )
    reservation = ua.reserve_attempt(_request(
        data_root,
        model="openai/gpt-new",
        provider="openrouter",
        reservation_usd=None,
        prompt_tokens_estimate=1_000,
        max_completion_tokens=500,
    ))
    row = _ledger(data_root)[-1]
    # OpenAI-family reservations retain the tokenizer envelope: 1,100 input.
    assert row["reservation_upper_bound_usd"] == pytest.approx(0.0062, rel=1e-12, abs=0)
    assert row["reservation_basis"] == "linear_pricing"
    ua.release_attempt(reservation)


def test_explicit_reservation_is_not_inflated_by_tokenizer_margin(data_root):
    reservation = ua.reserve_attempt(_request(
        data_root,
        model="openai/gpt-5.5-pro",
        provider="openrouter",
        reservation_usd=2.5,
        prompt_tokens_estimate=460_332,
        max_completion_tokens=65_536,
    ))
    assert _ledger(data_root)[-1]["reservation_upper_bound_usd"] == 2.5
    ua.release_attempt(reservation)

    opaque = ua.reserve_attempt(_request(
        data_root,
        model="openai/gpt-5.5-pro",
        provider="openrouter",
        reservation_usd=None,
        max_budget_usd=3.25,
        prompt_tokens_estimate=460_332,
        max_completion_tokens=65_536,
    ))
    assert _ledger(data_root)[-1]["reservation_upper_bound_usd"] == 3.25
    ua.release_attempt(opaque)


def _isolated_anthropic_catalog(monkeypatch, *, hourly_price=9.0):
    from ouroboros import pricing

    monkeypatch.setattr(pricing, "_cached_pricing", {})
    monkeypatch.setattr(pricing, "_pricing_fetched_at", {})
    monkeypatch.setattr(pricing, "_pricing_retry_after", {})
    monkeypatch.setattr(pricing, "_pricing_fetch_in_progress", set())
    schedule = pricing.PricingSchedule((3.0, 0.3, 3.75, 15.0), cache_write_1h=hourly_price)
    monkeypatch.setattr("ouroboros.llm.fetch_openrouter_pricing", lambda **kwargs: {"anthropic/claude-test": schedule})


def test_reservation_prices_the_owner_cache_ttl_not_a_hardcoded_1h(data_root, monkeypatch):
    """G3-5: `_reservation_cost` must bill the cache-write tier the owner's
    global `OUROBOROS_PROMPT_CACHE_TTL` actually ships, not an unconditional
    worst-case "1h". This catalog prices the same thousand write tokens at
    $0.009 for one hour and $0.00375 for five minutes."""
    _isolated_anthropic_catalog(monkeypatch)
    request = _request(
        data_root,
        model="anthropic/claude-test",
        provider="openrouter",
        reservation_usd=None,
        prompt_tokens_estimate=1_000,
        max_completion_tokens=1_000,
    )
    monkeypatch.setenv("OUROBOROS_PROMPT_CACHE_TTL", "1h")
    assert ua._reservation_cost(request) == 0.024
    # 1000 write-tokens * $3.75/M + 1000 out * $15/M = 0.01875
    monkeypatch.setenv("OUROBOROS_PROMPT_CACHE_TTL", "5m")
    assert ua._reservation_cost(request) == 0.01875
    monkeypatch.setenv("OUROBOROS_PROMPT_CACHE_TTL", "default")
    assert ua._reservation_cost(request) == 0.01875


def test_request_carried_applied_ttl_wins_over_the_global_setting(data_root, monkeypatch):
    """The dispatch path knows the finalizer's APPLIED wire TTL per payload;
    that recorded fact outranks the global predictor. Junk values fall back to
    the owner authority instead of becoming a third tier."""
    _isolated_anthropic_catalog(monkeypatch)
    monkeypatch.setenv("OUROBOROS_PROMPT_CACHE_TTL", "1h")

    def _priced(ttl):
        return ua._reservation_cost(_request(
            data_root,
            model="anthropic/claude-test",
            provider="openrouter",
            reservation_usd=None,
            prompt_tokens_estimate=1_000,
            max_completion_tokens=1_000,
            prompt_cache_ttl=ttl,
        ))

    marker_free_candidate = _request(
        data_root,
        model="anthropic/claude-test",
        provider="openrouter",
        reservation_usd=None,
        prompt_tokens_estimate=1_000,
        max_completion_tokens=1_000,
        prompt_cache_ttl="",
        candidate_measurement_kind="canonical_json_v1",
    )
    assert ua._reservation_cost(marker_free_candidate) == 0.01875

    assert _priced("5m") == 0.01875
    assert _priced("default") == 0.01875
    assert _priced("1h") == 0.024
    assert _priced("24h") == 0.024  # unknown value -> owner global ("1h")


@pytest.mark.parametrize("reported_cost", [None, 0.0, 0.031])
def test_missing_hourly_price_leaves_wrapup_unknown_and_honors_the_provider_amount(data_root, monkeypatch, reported_cost):
    from dataclasses import replace
    from ouroboros.task_pacing import wrapup_reservation_fits

    _isolated_anthropic_catalog(monkeypatch, hourly_price=None)
    request = _request(data_root, task_id="root", model="anthropic/claude-test", provider="openrouter", prompt_cache_ttl="1h",
                       reservation_usd=None, prompt_tokens_estimate=1000, max_completion_tokens=1000)
    with ua.usage_scope(ua.UsageScope(drive_root=data_root, task_id="root", root_task_id="root")):
        # Unknown on a paid route still observes the global limit, and it buys no priced wrap-up.
        with pytest.raises(ua.BudgetExceeded):
            ua.reserve_attempt(replace(request, global_limit_usd=0.0))
        assert wrapup_reservation_fits(request=request, root_cap_usd=1.0, deciding_usd=0.0) is None
        attempt = ua.reserve_attempt(request)
        assert attempt.reservation_upper_bound_usd is None
        ua.mark_dispatched(attempt)
        ua.settle_attempt(attempt, {"prompt_tokens": 1000, "completion_tokens": 10, "cached_tokens": 0,
                                    "cache_write_tokens": 1000, "prompt_cache_ttl": "1h"},
                          cost_usd=reported_cost, cost_final=True)
    with usage_store.read(data_root) as txn:
        row = txn.attempt(attempt.attempt_id)
    assert row["reservation_basis"] == "unknown_pricing"
    assert row["cost_usd"] == reported_cost and row["cost_final"] is (reported_cost is not None)
    assert not row["cost_estimated"]
    assert ua.usage_projection(data_root)["settled_usd"] == (0.0 if reported_cost is None else reported_cost)


@pytest.mark.parametrize("malformed,fallback,cash,expected_writes,expected_cost", [
    pytest.param(-1, None, None, None, None, id="malformed-only"),
    pytest.param(-1, None, 0, None, 0, id="reported-zero"),
    pytest.param(-1, None, 0.021, None, 0.021, id="reported-charge"),
    pytest.param(2.5, None, 0.021, None, 0.021, id="fractional-is-unknown-not-truncated"),
    pytest.param(-1, 0, None, 0, 20e-6, id="valid-zero-fallback"),
    pytest.param(-1, 12, None, 12, 44e-6, id="positive-fallback"),
])
def test_a_malformed_write_count_is_unknown_on_the_row_and_reads_no_tariff(
    data_root, monkeypatch, malformed, fallback, cash, expected_writes, expected_cost,
):
    from queue import Queue

    from ouroboros import pricing
    from ouroboros.gateway.cost_period import cost_period
    from ouroboros.llm import LLMClient
    from ouroboros.openrouter_attribution import OPENROUTER_BASE_URL

    model = "vendor/model"
    tariff = pricing.PricingSchedule((1, 0, 3, 0))
    monkeypatch.setattr(pricing, "get_pricing", lambda **_: {model: tariff})
    usage = {"prompt_tokens": 20, "completion_tokens": 0, "cached_tokens": 0,
             "prompt_tokens_details": {"cache_write_tokens": malformed}, "prompt_cache_ttl": "5m"}
    if fallback is not None:
        usage["cache_write_tokens"] = fallback
    if cash is not None:
        usage["cost"] = cash
    body = {"usage": usage, "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
    request = _request(data_root, provider="openrouter", model=model)
    ua.execute_physical_attempt(request, lambda: body)
    row, = _ledger(data_root)
    target = {"provider": "openrouter", "resolved_model": model, "base_url": OPENROUTER_BASE_URL}
    _, reply = LLMClient(api_key="unused")._normalize_remote_response(body, target, skip_cost_fetch=True)
    loop_cost, *_ = pricing.normalize_usage_cost(reply, model=model, use_local=False)
    assert row["cache_write_tokens"] == reply["cache_write_tokens"] == expected_writes
    events = Queue()
    pricing.emit_llm_usage_event(events, "child", model, reply, loop_cost)
    event = events.get_nowait()
    assert (event["cache_write_tokens"], event["cached_tokens"], event["prompt_tokens"]) == (fallback, 0, 20)
    view = cost_period(data_root, "24h")
    period, = view["models"]
    if fallback is None:
        assert (period["tokens"]["cache_write"], period["tokens"]["uncached_input"]) == (0, 0)
        assert (period["uncounted_calls"], period["uncounted_input_tokens"]) == (1, 20)
        assert period["by_class"] is None and view["cache_writes"] == []
    else:
        assert (period["uncounted_calls"], period["tokens"]["uncached_input"]) == (0, 20 - fallback)
        assert period["tokens"]["cache_write"] == fallback
    for amount in (row["cost_usd"], loop_cost):
        assert amount == (None if expected_cost is None else pytest.approx(expected_cost, rel=1e-12, abs=0))
    assert row["cost_final"] is (cash is not None)
    if cash is not None:
        with usage_store.read(data_root) as txn:
            call, = txn.period_settled_calls(*txn.period_bounds(0), "1970-01-01")
        assert pricing.cost_class_weights(tariff, call) is None


def test_admission_honors_the_cheaper_owner_tier(data_root, monkeypatch):
    """G3-5 end-to-end: the owner's cache tier prices the recorded reservation bound.
    Under a finite root limit sized between the 5m and 1h bounds both are ADMITTED
    (#1487: a call's own bound is exposure, known spend decides), each recording its
    own tier's worst case."""
    _isolated_anthropic_catalog(monkeypatch)

    def _admit(root_id):
        return ua.reserve_attempt(_request(
            data_root,
            model="anthropic/claude-test",
            provider="openrouter",
            reservation_usd=None,
            prompt_tokens_estimate=1_000,
            max_completion_tokens=1_000,
            task_id=root_id,
            root_task_id=root_id,
            root_limit_usd=0.02,
        ))

    monkeypatch.setenv("OUROBOROS_PROMPT_CACHE_TTL", "1h")
    hour = _admit("ttl-root-1h")
    assert _ledger(data_root)[-1]["reservation_upper_bound_usd"] > 0.02
    ua.release_attempt(hour)
    monkeypatch.setenv("OUROBOROS_PROMPT_CACHE_TTL", "5m")
    reservation = _admit("ttl-root-5m")
    assert _ledger(data_root)[-1]["reservation_upper_bound_usd"] == 0.01875
    ua.release_attempt(reservation)


def test_known_hold_does_not_override_provider_reported_settlement(data_root):
    reservation = ua.reserve_attempt(_request(
        data_root,
        model="openai/gpt-new",
        provider="openrouter",
        reservation_usd=8.01278,
    ))
    ua.mark_dispatched(reservation)
    ua.settle_attempt(
        reservation,
        {"prompt_tokens": 477_909, "completion_tokens": 7_585},
        cost_usd=5.120415,
        cost_final=True,
    )
    row = _ledger(data_root)[-1]
    assert row["cost_usd"] == 5.120415
    assert row["reservation_upper_bound_usd"] == 8.01278


def test_scope_runtime_limit_is_enforced_without_provider_retry(data_root):
    sends = 0

    def send():
        nonlocal sends
        sends += 1

    scope = ua.UsageScope(drive_root=data_root, global_limit_usd=0.5)
    with ua.usage_scope(scope):
        spent = ua.reserve_attempt(_request(data_root, reservation_usd=0.1))
        ua.mark_dispatched(spent)
        ua.settle_attempt(spent, {}, cost_usd=0.5, cost_final=True)  # known spend reaches the limit
        with pytest.raises(ua.BudgetExceeded):
            ua.execute_physical_attempt(_request(data_root, reservation_usd=0.01), send)
    assert sends == 0


def test_llm_retry_machine_does_not_classify_budget_rail_as_provider_failure(data_root, monkeypatch):
    from ouroboros.llm import LLMClient

    client = LLMClient(api_key="unused")
    sends = 0

    def create(**kwargs):
        nonlocal sends
        sends += 1

    def forbidden(*args, **kwargs):
        raise AssertionError("local accounting rail reached provider retry logic")

    monkeypatch.setattr(client, "_openrouter_signature_retry_kwargs", forbidden)
    monkeypatch.setattr(client, "_reroute_kwargs_for_body_error", forbidden)
    target = {
        "provider": "openai",
        "usage_model": "openai/gpt-5.2",
        "resolved_model": "gpt-5.2",
    }
    with ua.usage_scope(ua.UsageScope(drive_root=data_root, global_limit_usd=0)):
        with pytest.raises(ua.BudgetExceeded):
            client._create_chat_completion_with_retries(
                create,
                {"model": "gpt-5.2", "messages": [{"role": "user", "content": "x"}], "max_tokens": 10},
                target,
            )
    assert sends == 0


def test_web_search_does_not_cascade_on_accounting_rail(data_root, monkeypatch):
    from ouroboros.tools import search

    class Ctx:
        task_id = "t"
        task_metadata = {"budget_drive_root": str(data_root)}

    monkeypatch.setenv("OUROBOROS_WEBSEARCH_BACKEND", "openrouter")
    monkeypatch.setattr(
        search,
        "_web_search_openrouter",
        lambda *args, **kwargs: (_ for _ in ()).throw(ua.BudgetExceeded("rail")),
    )
    with pytest.raises(ua.BudgetExceeded):
        search._web_search(Ctx(), "query")


def test_unknown_pricing_is_not_reported_as_zero(data_root, monkeypatch):
    monkeypatch.setenv("TOTAL_BUDGET", "0")
    reservation = ua.reserve_attempt(
        _request(
            data_root,
            model="unknown/vendor-model",
            reservation_usd=None,
            max_completion_tokens=100,
        )
    )
    ua.mark_dispatched(reservation)
    ua.settle_attempt(reservation, {})
    projection = ua.usage_projection(data_root)
    assert projection["settled_usd"] == 0
    assert projection["unresolved_upper_bound_usd"] == 0
    assert projection["unknown_unmetered"] == 1
    assert projection["cost_final"] is False
    assert _ledger(data_root)[-1]["cost_usd"] is None
    assert _ledger(data_root)[-1]["cost_final"] is False


def test_typed_pre_dispatch_release_closes_dispatched_attempt(data_root, monkeypatch):
    from ouroboros.transport_custody import release_pre_dispatch_attempt

    monkeypatch.setenv("TOTAL_BUDGET", "10")
    reservation = ua.reserve_attempt(_request(data_root, reservation_usd=1.0))
    ua.mark_dispatched(reservation)
    assert release_pre_dispatch_attempt(reservation, ConnectionError("refused")) == ""
    import httpx
    assert release_pre_dispatch_attempt(reservation, httpx.ConnectError("refused")) == "released"

    row = _ledger(data_root)[-1]
    assert row["state"] == "released"
    assert row["reason"] == "before_dispatch_failed:ConnectError"
    assert ua.usage_projection(data_root)["non_final_rows"] == 0


def test_legacy_metadata_gap_is_count_only_not_monetary_unknown():
    summary = ua._summary([{
        "kind": "legacy_metadata",
        "attempt_id": "legacy-gap",
        "state": "settled",
        "ambiguous_call_count": 7,
    }])
    assert summary["attempt_counts"]["metadata_only"] == 7
    assert summary["unknown_unmetered"] == 0
    assert summary["cost_final"] is True


def test_opaque_operation_without_max_budget_reserves_unknown(data_root, monkeypatch):
    monkeypatch.setenv("TOTAL_BUDGET", "0")
    reservation = ua.reserve_attempt(
        _request(
            data_root,
            model="anthropic/claude-opus-4.8",
            reservation_usd=None,
            prompt_tokens_estimate=1000,
            force_unknown_reservation=True,
        )
    )
    row = _ledger(data_root)[-1]
    assert row["reservation_upper_bound_usd"] is None
    assert row["pricing_known"] is False
    assert row["reservation_basis"] == "opaque_unknown"
    projection = ua.usage_projection(data_root)
    assert projection["reserved_usd"] == 0
    assert projection["unknown_unmetered"] == 1
    ua.release_attempt(reservation)


def test_unknown_pricing_is_fail_open_under_finite_global_and_root_limits(data_root, monkeypatch):
    monkeypatch.setattr("ouroboros.llm.fetch_openrouter_pricing", lambda **kwargs: {})
    first = ua.reserve_attempt(_request(
        data_root, model="unknown/vendor-model", reservation_usd=None,
    ))
    first_row = _ledger(data_root)[-1]
    assert first_row["reservation_upper_bound_usd"] is None
    assert first_row["pricing_known"] is False
    ua.release_attempt(first)

    second = ua.reserve_attempt(_request(
        data_root,
        model="unknown/vendor-model",
        reservation_usd=None,
        global_limit_usd=float("inf"),
        root_limit_usd=2.0,
    ))
    assert _ledger(data_root)[-1]["reservation_upper_bound_usd"] is None
    ua.release_attempt(second)


def test_live_pricing_lookup_finishes_before_ledger_lock(data_root, monkeypatch):
    lock_active = False
    lookup_called = False
    original_locked = ua._locked

    @contextlib.contextmanager
    def tracked_lock(root, **kwargs):
        nonlocal lock_active
        with original_locked(root, **kwargs) as txn:  # the money hold yields its store transaction
            lock_active = True
            try:
                yield txn
            finally:
                lock_active = False

    def pricing_lookup(*args, **kwargs):
        nonlocal lookup_called
        lookup_called = True
        assert lock_active is False
        return None

    monkeypatch.setattr(ua, "_locked", tracked_lock)
    monkeypatch.setattr(ua, "estimate_cost_optional", pricing_lookup)

    reservation = ua.reserve_attempt(_request(
        data_root,
        model="openai/gpt-future",
        provider="openrouter",
        reservation_usd=None,
    ))
    assert lookup_called is True
    assert reservation.reservation_upper_bound_usd is None
    ua.release_attempt(reservation)


@pytest.mark.parametrize(
    "provider,model",
    [
        ("openrouter", "openai/gpt-brand-new"),
        ("openai", "openai::gpt-brand-new"),
        ("openai-compatible", "openai-compatible::vendor-model"),
    ],
)
def test_unknown_new_model_dispatches_when_catalog_is_unavailable(
    data_root, monkeypatch, provider, model,
):
    monkeypatch.setattr("ouroboros.llm.fetch_openrouter_pricing", lambda **kwargs: {})
    sends = 0

    def send():
        nonlocal sends
        sends += 1
        return {"usage": {"prompt_tokens": 3, "completion_tokens": 2}}

    response = ua.execute_physical_attempt(
        _request(
            data_root,
            model=model,
            provider=provider,
            reservation_usd=None,
            global_limit_usd=10.0,
        ),
        send,
    )
    assert response["usage"]["prompt_tokens"] == 3
    assert sends == 1
    final = _ledger(data_root)[-1]
    assert final["state"] == "settled"
    assert final["cost_usd"] is None
    assert ua.usage_breakdown(data_root)["physical_calls"] == 1


def test_direct_chat_budget_exhaustion_requires_budget_change_before_retry():
    from ouroboros.agent import (
        _budget_exhausted_message,
        _budget_resume_policy,
        _queued_budget_exhausted_message,
    )

    text = _budget_exhausted_message().lower()
    assert "increase or reset" in text
    assert "starting a new run before changing" in text
    assert _budget_resume_policy(replay_safe=False, direct_chat=True) == (
        "increase_or_reset_budget_then_retry"
    )
    assert _budget_resume_policy(replay_safe=True, direct_chat=True) == (
        "increase_or_reset_budget_then_retry"
    )
    assert "cancel it or start a new run" in _queued_budget_exhausted_message().lower()
    assert _budget_resume_policy(replay_safe=False, direct_chat=False) == "cancel_or_new_run"


def test_direct_chat_loop_budget_exhaustion_never_suggests_new_run(data_root, monkeypatch):
    from types import SimpleNamespace

    from ouroboros.loop import _handle_budget_exceeded, _LoopExitContext

    monkeypatch.setattr(
        ua,
        "usage_breakdown",
        lambda *args, **kwargs: {"physical_calls": 1, "integrity_degraded": False},
    )
    exit_ctx = _LoopExitContext(
        tools=SimpleNamespace(_ctx=SimpleNamespace(
            budget_drive_root=data_root,
            drive_root=data_root,
            is_direct_chat=True,
        )),
        drive_root=data_root,
        task_id="direct-chat",
        event_queue=None,
        drive_logs=data_root / "logs",
        accumulated_usage={},
        llm_trace={},
    )

    text, usage, trace = _handle_budget_exceeded(
        ua.BudgetExceeded("known budget exhausted"),
        exit_ctx,
    )

    assert "increase or reset" in text.lower()
    assert "starting a new run before changing" in text.lower()
    assert usage["resource_limit"]["resume_policy"] == "increase_or_reset_budget_then_retry"
    assert trace["resource_limit"]["replay_safe"] is False


def test_known_zero_bound_is_admitted_after_finite_limit_is_reached(data_root):
    """Owner 2A (04.11, BIBLE P8): a reached global limit refuses paid admission only; a known
    $0 bound is not paid, a known positive one is (tests/test_budget_paid_admission.py). A known $0 on
    the model whose own receipts carried the cash pays (#5062, R3): refused from its next call."""
    first = ua.reserve_attempt(_request(data_root, reservation_usd=1.0, global_limit_usd=1.0))
    ua.mark_dispatched(first)
    ua.settle_attempt(first, {}, cost_usd=1.0, cost_final=True)

    free = ua.reserve_attempt(_request(
        data_root, task_id="next", model="vendor/free-model", reservation_usd=None,
        max_budget_usd=0.0, global_limit_usd=1.0,
    ))
    ua.mark_dispatched(free)
    with pytest.raises(ua.BudgetExceeded):
        ua.reserve_attempt(_request(data_root, task_id="charged", reservation_usd=None,
                                    max_budget_usd=0.0, global_limit_usd=1.0))
    with pytest.raises(ua.BudgetExceeded):
        ua.reserve_attempt(_request(data_root, task_id="paid", reservation_usd=None,
                                    max_budget_usd=0.01, global_limit_usd=1.0))


def test_legacy_state_projection_cannot_regress_under_reordered_writers(
    data_root, monkeypatch,
):
    from supervisor import state

    state.init(data_root)
    monkeypatch.setenv("TOTAL_BUDGET", "0")  # no global limit
    state.save_state({})  # an initialized install: only explicit init creates state (#1307)
    first_started = threading.Event()
    second_started = threading.Event()
    release_first = threading.Event()
    calls = []

    def breakdown(_root, **_display_read):
        calls.append(len(calls) + 1)
        if len(calls) == 1:
            first_started.set()
            assert release_first.wait(2.0)
            value = 1.0
        else:
            second_started.set()
            value = 2.0
        return {
            "accounted_usd": value, "physical_calls": int(value),
            "prompt_tokens": int(value), "completion_tokens": 0, "cached_tokens": 0,
            "settled_usd": value, "confirmed_usd": value, "estimated_usd": 0.0,
            "reserved_usd": 0.0, "unresolved_upper_bound_usd": 0.0,
            "unknown_unmetered": 0, "cost_final": True, "attempt_counts": {},
            "_ledger_high_water_seq": [0, int(value)],
        }

    monkeypatch.setattr(ua, "usage_writer_snapshot", breakdown)
    older = threading.Thread(target=state.update_budget_from_usage, args=({},))
    newer = threading.Thread(target=state.update_budget_from_usage, args=({},))
    older.start()
    assert first_started.wait(2.0)
    newer.start()
    # Ledger snapshots are intentionally taken before STATE_LOCK, so the
    # newer writer can read while the older one is paused; the sequence marker
    # below prevents the paused snapshot from regressing state afterward.
    assert second_started.wait(2.0)
    assert calls == [1, 2]
    release_first.set()
    older.join(2.0)
    newer.join(2.0)

    assert calls == [1, 2]
    assert state.load_state()["spent_usd"] == 2.0


def test_legacy_budget_projection_accepts_nullable_usage_cost(data_root, monkeypatch):
    from supervisor import state

    state.init(data_root)
    monkeypatch.setenv("TOTAL_BUDGET", "0")  # no global limit
    state.save_state({})  # an initialized install: only explicit init creates state (#1307)
    reservation = ua.reserve_attempt(_request(
        data_root,
        provider="openai",
        model="openai::future-model",
        reservation_usd=None,
    ))
    ua.mark_dispatched(reservation)
    ua.settle_attempt(
        reservation,
        {"prompt_tokens": 1, "completion_tokens": 1},
        cost_usd=None,
        cost_final=False,
    )
    state.update_budget_from_usage({"cost": None, "prompt_tokens": 1})

    stored = state.load_state()
    assert stored["spent_usd"] == 0.0
    assert stored["usage_accounting"]["unknown_unmetered"] == 1
    assert stored["usage_accounting"]["cost_final"] is False


def test_legacy_import_is_resumable_and_preserves_delta(data_root):
    events = data_root / "logs" / "events.jsonl"
    events.parent.mkdir(parents=True)
    usage = {
        "type": "llm_usage",
        "ts": "2026-01-01T00:00:00Z",
        "task_id": "t",
        "model": "openai/gpt-5.2",
        "provider": "openai",
        "prompt_tokens": 10,
        "completion_tokens": 2,
        "cost": 0.1,
    }
    events.write_text(
        "\n".join(
            (
                json.dumps(usage),
                json.dumps(usage),
                json.dumps({"type": "llm_round", "ts": "2026-01-01T00:00:01Z", "task_id": "ambiguous"}),
            )
        )
        + "\n"
    )
    (data_root / "state" / "state.json").write_text(
        json.dumps(
            {
                "spent_usd": 0.4,
                "spent_calls": 3,
            }
        )
    )
    settings = data_root / "settings.json"
    settings.write_text('{"secret":"unchanged"}\n')
    before = settings.read_bytes()

    report = usage_store.migrate_from_journal(data_root)
    first = json.loads((data_root / usage_journal.IMPORT_REL).read_text())
    row_count = len(_ledger(data_root))
    again = usage_store.migrate_from_journal(data_root)

    assert report["status"] == "completed" and again["status"] == "already_completed"
    assert first["legacy_usage_count"] == 1
    assert first["legacy_metadata_count"] == 2
    assert first["legacy_delta_usd"] == 0.3
    assert first["legacy_baseline_source"] == "state.json"
    assert json.loads((data_root / usage_journal.IMPORT_REL).read_text()) == first
    assert len(_ledger(data_root)) == row_count
    projection = ua.usage_projection(data_root)
    assert projection["settled_usd"] == 0.4
    assert projection["unknown_unmetered"] == 0
    assert projection["attempt_counts"]["metadata_only"] == 2
    assert settings.read_bytes() == before
    manifests = list((data_root / "archive" / "usage_import").glob("*/sha256.json"))
    assert len(manifests) == 1
    archive = manifests[0].parent
    archived_hashes = json.loads(manifests[0].read_text())
    for name, expected in first["source_sha256"].items():
        assert archived_hashes[name] == expected
        if expected and name != "settings.json":
            assert hashlib.sha256((archive / name).read_bytes()).hexdigest() == expected
    assert not (archive / "settings.json").exists()
    assert first["quarantined_test_operator_rows"] == 0
    assert first["test_operator_quarantine_policy"] == "typed_evidence_only_no_inference"


def test_completed_import_is_immutable_without_a_second_repair_api(data_root):
    events = data_root / "logs" / "events.jsonl"
    events.parent.mkdir(parents=True)
    usage_rows = [
        {
            "type": "llm_usage",
            "task_id": f"t{index}",
            "model": "openai/gpt-5.2",
            "provider": "openai",
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "cost": 0.1,
        }
        for index in range(2)
    ]
    events.write_text("\n".join(json.dumps(row) for row in usage_rows) + "\n")
    (data_root / "state" / "state.json").write_text(
        json.dumps({"spent_usd": 0, "spent_calls": 1})
    )
    (data_root / "settings.json").write_text('{"secret":"unchanged"}\n')

    usage_store.migrate_from_journal(data_root)
    incomplete = json.loads((data_root / usage_journal.IMPORT_REL).read_text())
    original_rows = _ledger(data_root)
    original_watermark = (data_root / usage_journal.IMPORT_REL).read_bytes()
    assert incomplete["legacy_baseline_source"] == "state.json"
    assert incomplete["legacy_usage_count"] == 2
    assert incomplete["legacy_metadata_count"] == 0

    # A completed import is never re-imported, whatever the sources say later.
    (data_root / "state" / "state.json").write_text(json.dumps({"spent_usd": 9, "spent_calls": 9}))
    assert usage_store.migrate_from_journal(data_root)["status"] == "already_completed"
    assert _ledger(data_root) == original_rows
    assert (data_root / usage_journal.IMPORT_REL).read_bytes() == original_watermark


def test_concurrent_legacy_importers_share_one_exact_snapshot(data_root, monkeypatch):
    events = data_root / "logs" / "events.jsonl"
    events.parent.mkdir(parents=True)
    events.write_text(
        json.dumps(
            {
                "type": "llm_usage",
                "task_id": "t",
                "model": "openai/gpt-5.2",
                "provider": "openai",
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "cost": 0.1,
            }
        )
        + "\n"
    )
    (data_root / "state" / "state.json").write_text(json.dumps({"spent_usd": 0.1, "spent_calls": 1}))
    (data_root / "settings.json").write_text('{"secret":"unchanged"}\n')

    original = usage_journal.legacy_snapshot
    calls = 0
    calls_lock = threading.Lock()
    barrier = threading.Barrier(4)

    def snapshot(root):
        nonlocal calls
        assert not (root / "state" / "usage_attempts.lock").exists()
        with calls_lock:
            calls += 1
        time.sleep(0.05)
        return original(root)

    def import_once(_index):
        barrier.wait()
        return usage_store.migrate_from_journal(data_root)["status"]

    monkeypatch.setattr(usage_journal, "legacy_snapshot", snapshot)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(import_once, range(4)))

    assert calls == 1
    assert sorted(results) == ["already_completed"] * 3 + ["completed"]
    assert json.loads((data_root / usage_journal.IMPORT_REL).read_text())["legacy_usage_count"] == 1
    assert len(_ledger(data_root)) == 1


def test_actor_limit_blocks_third_retry_before_provider_send(data_root, monkeypatch):
    from ouroboros.llm import LLMClient

    client = LLMClient(api_key="unused")
    sends = 0

    class ParameterRejection(RuntimeError):
        status_code = 400

        def __init__(self, message):
            super().__init__(message)
            self.body = {"error": {"message": message}}

    def create(**kwargs):
        nonlocal sends
        sends += 1
        message = (
            "reasoning_effort value 'high' is not supported"
            if sends == 1 else "temperature unsupported"
        )
        raise ParameterRejection(message)
    target = {
        "provider": "openai",
        "usage_model": "openai/gpt-5.2",
        "resolved_model": "gpt-5.2",
        "base_url": "https://api.openai.example/v1",
    }
    with ua.physical_attempt_limit(2), pytest.raises(ua.PhysicalAttemptLimitExceeded):
        client._create_chat_completion_with_retries(
            create,
            {
                "model": "gpt-5.2",
                "messages": [{"role": "user", "content": "x"}],
                "reasoning_effort": "high",
                "temperature": 0.2,
            },
            target,
        )

    assert sends == 2
    assert ua.usage_projection(data_root)["attempt_counts"] == {
        "unresolved": 2,
        "released": 1,
    }


def test_env_zero_is_unbounded_but_explicit_zero_is_a_hard_rail_for_paid_admission(data_root, monkeypatch):
    monkeypatch.setenv("TOTAL_BUDGET", "0")
    request = ua.AttemptRequest(
        model="local/test",
        provider="local",
        drive_root=data_root,
    )
    reservation = ua.reserve_attempt(request)
    ua.release_attempt(reservation)
    assert "limit_usd" not in ua.usage_projection(data_root)

    with pytest.raises(ua.BudgetExceeded) as exc_info:
        ua.reserve_attempt(_request(data_root, reservation_usd=0.01, global_limit_usd=0))
    assert exc_info.value.limit_scope == "global"
    # Owner 2A: the local lane is a known $0, never paid admission, so the zero limit admits it.
    local = ua.reserve_attempt(ua.AttemptRequest(model="local/test", provider="local", drive_root=data_root,
                                                 global_limit_usd=0))
    ua.release_attempt(local)


def test_explicit_zero_root_limit_blocks_only_that_root(data_root, monkeypatch):
    monkeypatch.setenv("TOTAL_BUDGET", "0")
    with pytest.raises(ua.BudgetExceeded) as exc_info:
        ua.reserve_attempt(
            ua.AttemptRequest(
                model="local/test",
                provider="local",
                drive_root=data_root,
                task_id="task-a",
                root_task_id="root-a",
                root_limit_usd=0,
            )
        )
    assert exc_info.value.limit_scope == "root"
    assert exc_info.value.root_task_id == "root-a"


def test_body_error_zero_usage_settles_confirmed_zero():
    # A top-level provider body-error (OpenRouter passes 429/5xx through the body
    # of an HTTP-200) that billed zero tokens is a request rejected before
    # generation — settle a confirmed $0, not an unknown cost that holds the bound.
    normalized, cost, final = ua.usage_from_response(
        {"error": {"code": 429, "message": "rate limited"}, "choices": None,
         "usage": {"prompt_tokens": 0, "completion_tokens": 0}}
    )
    assert cost == 0.0
    assert final is True
    assert normalized["prompt_tokens"] == 0
    assert normalized["completion_tokens"] == 0


@pytest.mark.parametrize("reported,cost,final", [
    pytest.param({}, 0.0, True, id="strict-zero-rejection"),
    pytest.param({"cost": 0}, 0.0, True, id="reported-zero"),
    pytest.param({"cost": 0, "is_byok": True, "cost_details": {"upstream_inference_cost": 0}}, 0.0, True,
                 id="byok-both-shares-zero"),
    pytest.param({"prompt_tokens_details": {"audio_tokens": 0}}, 0.0, True, id="reported-zero-audio"),
    pytest.param({"cost": 0, "is_byok": True}, None, False, id="byok-gateway-fee-alone"),
    pytest.param({"is_byok": True, "cost_details": {"upstream_inference_cost": 0.031}}, None, False,
                 id="byok-upstream-share-alone"),
    pytest.param({"prompt_tokens_details": {"audio_tokens": 5}}, None, False, id="reported-audio-usage"),
])
def test_a_zero_text_rejection_is_free_only_without_a_contradicting_report(data_root, reported, cost, final):
    """A body error with explicit zero text counts and no price settles a confirmed $0. Half a BYOK price (the
    gateway fee without the provider's share, or that share alone) or reported non-text usage contradicts it: the
    attempt stays unknown, never free. A reported zero and a complete BYOK zero stay final."""
    body = {"error": {"code": 429, "message": "rate limited"},
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, **reported}}
    ua.execute_physical_attempt(_request(data_root, provider="openrouter", model="vendor/model"), lambda: body)
    row, = _ledger(data_root)
    if reported.get("is_byok") and not final:
        from ouroboros.observability import read_blob_ref

        # A single wallet leaves the hold open. Its actual share and the zero counts stay in the original reply.
        assert (row["state"], row.get("cost_usd"), bool(row.get("cost_final"))) == ("unresolved", cost, final)
        assert ua.usage_projection(data_root)["unresolved_upper_bound_usd"] == 1.0
        evidence = read_blob_ref(data_root, row["physical_failure"]["evidence_ref"])
        assert (evidence["attempt_id"], evidence["body"]) == (row["attempt_id"], body)

        # A complete receipt can still settle this very attempt once, without replacing the earlier evidence.
        full = {**body["usage"], "cost": 0, "cost_details": {"upstream_inference_cost": 0.031}}
        usage, amount, confirmed = ua.usage_from_response({**body, "usage": full}, provider="openrouter")
        assert (amount, confirmed) == (0.031, True)
        held = ua.AttemptReservation(row["attempt_id"], data_root, row["model"], row["provider"], 1.0)
        ua.settle_attempt(held, usage, cost_usd=amount, cost_final=confirmed, expected_revision=row["revision"])
        refined, = _ledger(data_root)
        assert refined["attempt_id"] == row["attempt_id"] and refined["physical_failure"] == row["physical_failure"]
        assert (refined["state"], refined["settle_reason"], refined["cost_usd"], refined["cost_final"]) == (
            "settled", "late_receipt", 0.031, True)
        assert ua.usage_projection(data_root)["unresolved_upper_bound_usd"] == 0
        row = refined
    else:
        assert (row["state"], row["cost_usd"], row["cost_final"]) == ("settled", cost, final)
    assert (row["prompt_tokens"], row["completion_tokens"]) == (0, 0)


_NATIVE_ZERO = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
_ONE_SEARCH = {"server_tool_use": {"web_search_requests": 1}}


@pytest.mark.parametrize("reported,envelope,cost,final", [
    pytest.param(_ONE_SEARCH, {}, None, False, id="one-search-no-bill"),
    pytest.param(_ONE_SEARCH, {"total_cost_usd": 0}, 0.0, True, id="one-search-reported-zero-bill"),
    pytest.param(_ONE_SEARCH, {"total_cost_usd": 0.031}, 0.031, True, id="one-search-reported-charge"),
    pytest.param({"server_tool_use": {"web_search_requests": 0, "web_fetch_requests": 0}}, {}, 0.0, True,
                 id="server-tools-reported-zero"),
    pytest.param({"server_tool_use": None}, {}, 0.0, True, id="server-tools-unreported"),
    pytest.param({}, {}, 0.0, True, id="strict-zero-rejection"),
])
def test_a_native_zero_text_rejection_is_never_free_after_server_tool_work(data_root, reported, envelope, cost, final):
    """A native Messages body error with zero input, output and cache counts settles a confirmed $0 only when the
    provider ran no server tool. One reported web search without a bill is work those counts do not show: the
    attempt stays unknown, never free. A bill the reply states in full beside that search, $0 or $0.031, stays
    exact and final, and the four counts stay the measured zeros either way."""
    body = {"type": "message", "error": {"type": "overloaded_error", "message": "overloaded"},
            "usage": {**_NATIVE_ZERO, **reported}, **envelope}
    ua.execute_physical_attempt(_request(data_root, provider="anthropic", model="claude-opus-5-5"), lambda: body)
    row, = _ledger(data_root)
    assert (row["state"], row["cost_usd"], row["cost_final"]) == ("settled", cost, final)
    assert bool(row["cost_estimated"]) is False and not row.get("cost_invalid")
    counts = ("prompt_tokens", "completion_tokens", "cached_tokens", "cache_write_tokens")
    assert [row[key] for key in counts] == [0] * 4


def test_billed_tokens_with_error_field_keep_the_bound():
    # A partial stream / real completion that ALSO carries an error field but billed
    # tokens must NOT be zeroed — it keeps the normal cost path (and its bound).
    normalized, cost, final = ua.usage_from_response(
        {"error": {"code": 500}, "usage": {"prompt_tokens": 40, "completion_tokens": 8}}
    )
    assert cost is None  # no cost field -> unknown, falls through (not forced to 0)
    assert final is False
    assert normalized["prompt_tokens"] == 40


def test_body_error_storm_does_not_phantom_exhaust_budget(data_root):
    # Full-path regression on a PRICED model: seven body-error attempts (the shape
    # that killed SWE-Pro tasks) must release their reservation bounds instead of
    # accumulating a phantom unresolved sum that exhausts the finite budget.
    class _BodyErrResp:
        def model_dump(self):
            return {"error": {"code": 429, "message": "rate limited"},
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0}}

    for i in range(7):
        ua.execute_physical_attempt(
            _request(
                data_root,
                task_id=f"storm{i}",
                model="openai/gpt-5.5",
                prompt_tokens_estimate=200000,
                max_completion_tokens=4000,
                global_limit_usd=25.0,
                root_limit_usd=25.0,
            ),
            lambda: _BodyErrResp(),
        )

    projection = ua.usage_projection(data_root, global_limit_usd=25.0)
    assert projection["unresolved_upper_bound_usd"] == 0.0
    assert projection["settled_usd"] == 0.0
    # a subsequent real reservation still fits the untouched budget
    reservation = ua.reserve_attempt(
        _request(data_root, task_id="after", model="openai/gpt-5.5", global_limit_usd=25.0)
    )
    assert reservation is not None


def test_cache_bearing_sends_are_measured_on_every_cache_inclusive_route(tmp_path):
    """A cached send must still teach density on routes whose prompt_tokens is a TOTAL.

    The skip exists for routes that report cache tokens OUTSIDE prompt_tokens, where a
    partially cached call would look falsely cheap and LOOSEN the review-pack cap. It must
    not fire on routes that already fold cache reads and writes in — every review surface
    marks a stable prefix, so skipping those would make the measurement path vacuous and
    freeze every pack at the cold-start density forever.

    Pinned as a CONTRACT, not as the current membership list: direct-Anthropic became
    cache-inclusive in v6.77.0 (`llm.py` folds cache_read/cache_creation into
    prompt_tokens) but was left out of the set until v6.81.0, which silently killed
    measurement on the main and heavy slots. Nothing failed, because nothing tested it."""
    from ouroboros.capability_evidence import _DENSITY_MEMO, get_token_density, observe_token_density
    from ouroboros.provider_models import normalize_model_identity

    cached_usage = {
        "prompt_tokens": 1_500_000,   # already INCLUDES the cache reads below
        "cached_tokens": 900_000,
        "cache_write_tokens": 100_000,
    }

    try:
        for provider, model in (
            ("anthropic", "anthropic/claude-sonnet-5"),
            ("openrouter", "openrouter/some-model"),
            ("openai", "openai/gpt-5.5"),
            ("openai-compatible", "compat/some-model"),
            ("cloudru", "cloudru/some-model"),
            ("local", "local/some-model"),
        ):
            _DENSITY_MEMO.clear()
            root = tmp_path / provider
            observe_token_density(
                ua.AttemptRequest(
                    model=model,
                    provider=provider,
                    prompt_tokens_estimate=1_000_000,
                    drive_root=root,
                ),
                dict(cached_usage),
                drive_root_resolver=ua._drive_root,
            )
            measured = get_token_density(root, normalize_model_identity(model))
            assert abs(measured - 1.5) < 1e-6, f"{provider} must be measured, got {measured}"

        # The other direction: a route whose cache-token semantics are undocumented is still
        # skipped, because there an under-measured density loosens the cap.
        _DENSITY_MEMO.clear()
        root = tmp_path / "gigachat"
        observe_token_density(
            ua.AttemptRequest(
                model="gigachat/some-model",
                provider="gigachat",
                prompt_tokens_estimate=1_000_000,
                drive_root=root,
            ),
            dict(cached_usage),
            drive_root_resolver=ua._drive_root,
        )
        assert get_token_density(root, normalize_model_identity("gigachat/some-model")) == 0.0

        # And an UNCACHED send on that same route is measured normally — the skip is about
        # cache accounting, not about distrusting the provider.
        _DENSITY_MEMO.clear()
        root = tmp_path / "gigachat_uncached"
        observe_token_density(
            ua.AttemptRequest(
                model="gigachat/some-model",
                provider="gigachat",
                prompt_tokens_estimate=1_000_000,
                drive_root=root,
            ),
            {"prompt_tokens": 1_500_000},
            drive_root_resolver=ua._drive_root,
        )
        measured = get_token_density(root, normalize_model_identity("gigachat/some-model"))
        assert abs(measured - 1.5) < 1e-6
    finally:
        # Process-global and keyed WITHOUT drive_root: the last measurement left
        # here would throttle a co-located test's witness for the same model id.
        _DENSITY_MEMO.clear()


def test_an_open_row_is_not_final_however_little_it_costs(data_root):
    """`cost_final` asked a STATE question of a dollar sum on three of its four terms.

    `_reservation_cost` returns exactly `0.0` for `provider="local"` — a first-class
    supported configuration, not a fixture — so a DISPATCHED row, a physical send still in
    flight, held a $0.00 bound, added nothing to `unresolved`, and left the projection
    reporting `cost_final: True`. `not reserved` and `not unresolved` were the two terms
    the estimated-spend fix did not reach.
    """
    reservation = ua.reserve_attempt(_request(
        data_root, model="local/test", provider="local", reservation_usd=None))
    assert reservation.reservation_upper_bound_usd == 0.0, \
        "a local send really does reserve exactly zero — this is the trap, not a mock"
    ua.mark_dispatched(reservation)

    projection = ua.usage_projection(data_root)
    assert projection["unresolved_upper_bound_usd"] == 0.0
    assert projection["unknown_unmetered"] == 0
    assert projection["cost_final"] is False, \
        "a send in flight is open however little it is expected to cost"

    # Settling it closes the row — `_final_rows` keys by attempt_id, so the dispatched row
    # is REPLACED, not accumulated. Without that the count would never reach zero.
    ua.settle_attempt(reservation, {"prompt_tokens": 1}, cost_usd=0.0, cost_final=True)
    assert ua.usage_projection(data_root)["cost_final"] is True

    # And a RESERVED row at the same zero bound is open for the same reason.
    ua.reserve_attempt(_request(
        data_root, model="local/test", provider="local", reservation_usd=None))
    assert ua.usage_projection(data_root)["reserved_usd"] == 0.0
    assert ua.usage_projection(data_root)["cost_final"] is False


def test_a_non_final_projection_names_its_cause(data_root):
    """A flag without its cause is not reconstructible (docs/DEVELOPMENT.md).

    An estimated $0.00 makes every dollar bucket zero and `unknown_unmetered` zero, so
    `cost_final: false` arrived with nothing anywhere on the projection — or in the
    dashboard it feeds — that could explain it. The count that DECIDES finality is the
    same number that discloses it, so the two cannot disagree.
    """
    from ouroboros.task_results import write_task_result
    write_task_result(data_root, "root", "running", root_task_id="root")  # the child's real root
    ua.record_subscription_session(
        "s-est", drive_root=data_root, route="r", task_id="t", root_task_id="root",
        spend_usd=0.0, spend_estimated=True)
    projection = ua.usage_projection(data_root)
    assert projection["cost_final"] is False
    assert [projection[key] for key in (
        "settled_usd", "confirmed_usd", "estimated_usd", "reserved_usd",
        "unresolved_upper_bound_usd", "accounted_usd")] == [0.0] * 6
    assert projection["unknown_unmetered"] == 0
    assert projection["non_final_rows"] == 1, \
        "the ONLY field on the projection that explains the flag"

    # A second open row of a different kind is counted too, so the number is a real cause
    # and not a boolean wearing an integer's clothes.
    ua.mark_dispatched(ua.reserve_attempt(_request(data_root, reservation_usd=2.0)))
    second = ua.usage_projection(data_root)
    assert second["non_final_rows"] == 2 and second["cost_final"] is False

    # A fully settled ledger says so with the same field.
    write_task_result(data_root / "free", "root", "running", root_task_id="root")
    ua.record_subscription_session(
        "s-free", drive_root=data_root / "free", route="r", task_id="t",
        root_task_id="root", spend_usd=0.0)
    free = ua.usage_projection(data_root / "free")
    assert free["non_final_rows"] == 0 and free["cost_final"] is True


def test_review_wave_admission_override_compares_against_the_given_remaining(monkeypatch):
    """The managed-update admission gate runs OUTSIDE any task usage scope: the
    override branch estimates with the normal reservation math and decides on the
    caller's known remaining USD, never a task projection. The estimate larger than
    the remainder is disclosed, not a refusal (#1487); no known room refuses."""
    import ouroboros.usage_accounting as ua

    monkeypatch.setattr(ua, "_reservation_cost", lambda _request: 1.25)
    monkeypatch.setattr(
        ua, "usage_projection",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("override must not read a projection")),
    )

    tight = ua.review_wave_admission(
        root_task_id="managed-update-admission",
        models=["prov/a", "prov/b"],
        prompt_chars=400_000,
        remaining_usd_override=2.0,
    )
    assert tight["fits"] is True
    assert tight["estimated_wave_usd"] == 2.5
    assert tight["remaining_usd"] == 2.0
    assert tight["limit_usd"] is None
    spent = ua.review_wave_admission(
        root_task_id="managed-update-admission", models=["prov/a"], prompt_chars=400_000,
        remaining_usd_override=0.0,
    )
    assert spent["fits"] is False and spent["estimated_wave_usd"] == 1.25

    roomy = ua.review_wave_admission(
        root_task_id="managed-update-admission",
        models=["prov/a", "prov/b"],
        prompt_chars=400_000,
        remaining_usd_override=3.0,
    )
    assert roomy["fits"] is True and roomy["estimated_wave_usd"] == 2.5


def test_unresolved_reason_cause_suffix_leads_and_survives_truncation(data_root):
    """Nanny-leaf S3 + fable F4: the transport-cause suffix rides BEFORE the raw
    provider text, so a verbose body cannot truncate away the one datum the
    enrichment adds."""
    import httpx

    reservation = ua.reserve_attempt(_request(data_root, task_id="cause"))
    ua.mark_dispatched(reservation)
    cause = httpx.RemoteProtocolError("peer closed connection without response")
    try:
        raise RuntimeError("Connection error. " + "x" * 600) from cause
    except RuntimeError as exc:
        assert ua._terminalize_failed_attempt(reservation, exc) == "unresolved"
    reason = _ledger(data_root)[-1]["reason"]
    assert reason.startswith("RuntimeError [cause: RemoteProtocolError]:")


_AUDIO_REPLY = {"prompt_tokens": 1000, "completion_tokens": 100, "prompt_tokens_details": {"audio_tokens": 5}}


@pytest.mark.parametrize("usage,expected,estimated", [
    pytest.param(None, None, False, id="absent-usage"),
    pytest.param({"prompt_tokens": None, "completion_tokens": None}, None, False, id="null-counts"),
    pytest.param({"prompt_tokens": 0, "completion_tokens": 0}, None, False, id="zero-counts-without-cash"),
    pytest.param({"prompt_tokens": 0, "completion_tokens": 0, "cost": 0}, 0.0, False, id="reported-zero-cash"),
    pytest.param({"prompt_tokens": 1000, "completion_tokens": 100}, 0.0012, True, id="reported-counts"),
    pytest.param({**_AUDIO_REPLY}, None, False, id="audio-usage-without-cash"),
    pytest.param({**_AUDIO_REPLY, "cost": 0}, 0.0, False, id="audio-usage-reported-zero"),
    pytest.param({**_AUDIO_REPLY, "cost": 0.031}, 0.031, False, id="audio-usage-reported-charge"),
])
def test_a_paid_reply_means_the_same_amount_in_the_ledger_and_the_loop(data_root, monkeypatch, usage, expected, estimated):
    """A tariff prices only counts the reply reported: without them the paid call stays unknown in the ledger and
    in the loop's normalizer alike, never an estimated $0; a reported $0 stays a final zero in both. Five reported
    audio tokens are not text: no text estimate in either lane, and the reply's own bill, zero included, stays."""
    from ouroboros import pricing
    from ouroboros.llm import LLMClient
    from ouroboros.openrouter_attribution import OPENROUTER_BASE_URL

    model = "vendor/model"
    monkeypatch.setattr(pricing, "get_pricing", lambda **_: {model: pricing.PricingSchedule((1, 0, 3, 2))})
    body = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            **({"usage": usage} if usage is not None else {})}
    ua.execute_physical_attempt(_request(data_root, provider="openrouter", model=model), lambda: body)
    row, = _ledger(data_root)
    _, reply = LLMClient(api_key="unused")._normalize_remote_response(
        body, {"provider": "openrouter", "resolved_model": model, "base_url": OPENROUTER_BASE_URL},
        skip_cost_fetch=True)
    loop_cost, _, _, loop_estimated = pricing.normalize_usage_cost(reply, model=model, use_local=False)
    for amount in (row["cost_usd"], loop_cost, reply["cost"]):
        assert amount == (None if expected is None else pytest.approx(expected, rel=1e-12, abs=0))
    assert bool(row["cost_estimated"]) is loop_estimated is estimated
    assert row["cost_final"] is reply["cost_final"] is (expected is not None and not estimated)


_HOURLY_WRITES = {"prompt_tokens": 100, "cache_creation_input_tokens": 100,
                  "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 100}}
_WRITES_ALONE = {key: value for key, value in _HOURLY_WRITES.items() if key != "prompt_tokens"}


@pytest.mark.parametrize("usage,rates,expected", [
    pytest.param(_HOURLY_WRITES, (4.0, 0.2, 5.0, None), None, id="absent-output-unknown-output-rate"),
    pytest.param({**_HOURLY_WRITES, "completion_tokens": 0}, (4.0, 0.2, 5.0, None), 0.0011, id="explicit-zero-output"),
    pytest.param(_HOURLY_WRITES, (4.0, 0.2, 5.0, 8.0), 0.0011, id="absent-output-known-output-rate"),
    pytest.param(_HOURLY_WRITES, (None, 0.2, 5.0, 8.0), None, id="absent-output-unknown-input-rate"),
    pytest.param({"completion_tokens": 5}, (None, 0.2, 5.0, 8.0), None, id="absent-prompt-unknown-input-rate"),
    pytest.param({"completion_tokens": 5}, (4.0, 0.2, 5.0, 8.0), 4e-5, id="absent-prompt-known-input-rate"),
    # 100 hourly writes and 5 output tokens with no prompt count: the writes are no inclusive prompt, so the
    # unknown input rate stays relevant; the same reply with its prompt reported measures zero uncached input.
    pytest.param({**_WRITES_ALONE, "completion_tokens": 5}, (None, 0.2, 5.0, 8.0), None,
                 id="absent-prompt-reported-writes-unknown-input-rate"),
    pytest.param({**_HOURLY_WRITES, "completion_tokens": 5}, (None, 0.2, 5.0, 8.0), 0.00114,
                 id="reported-prompt-all-written-unknown-input-rate"),
])
def test_an_absent_text_count_keeps_its_class_rate_required_for_a_received_reply(data_root, monkeypatch, usage, rates,
                                                                               expected):
    """100 hourly writes at $11/M: a text count the reply did not report (absent, never zero) leaves its class's
    unknown rate relevant, so the ledger and the loop stay unknown as Costs does; an explicit zero needs no rate, and a
    known rate keeps the existing estimate."""
    from ouroboros import pricing
    from ouroboros.llm import LLMClient
    from ouroboros.openrouter_attribution import OPENROUTER_BASE_URL

    model = "vendor/model"
    tariff = pricing.PricingSchedule(rates, cache_write_1h=11.0)
    monkeypatch.setattr(pricing, "get_pricing", lambda **_: {model: tariff})
    body = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": dict(usage)}
    ua.execute_physical_attempt(_request(data_root, provider="openrouter", model=model), lambda: body)
    row, = _ledger(data_root)
    _, reply = LLMClient(api_key="unused")._normalize_remote_response(
        body, {"provider": "openrouter", "resolved_model": model, "base_url": OPENROUTER_BASE_URL},
        skip_cost_fetch=True)
    loop_cost, *_ = pricing.normalize_usage_cost(reply, model=model, use_local=False)
    for amount in (row["cost_usd"], reply["cost"], loop_cost):
        assert amount == (None if expected is None else pytest.approx(expected, rel=1e-12, abs=0))
    assert row["prompt_tokens"] == usage.get("prompt_tokens")  # reported writes never stand in for the prompt
    if None in (row["prompt_tokens"], row["completion_tokens"]):
        assert pricing.cost_class_weights(tariff, row) is None  # Costs shares nothing over an absent count


_MALFORMED_PLACES = {
    "output": ("completion_tokens", lambda value: {"cached_tokens": 0, "completion_tokens": value}),
    "read": ("cached_tokens", lambda value: {"completion_tokens": 0, "cached_tokens": value}),
    "nested-read": ("cached_tokens", lambda value: {"completion_tokens": 0, "prompt_tokens_details": {"cached_tokens": value}}),
}


@pytest.mark.parametrize("cash", [None, 0, 0.031], ids=["no-bill", "reported-zero", "reported-charge"])
@pytest.mark.parametrize("value", [-1, 0.5, "abc"], ids=["negative", "fractional", "non-numeric"])
@pytest.mark.parametrize("place", sorted(_MALFORMED_PLACES))
def test_a_malformed_count_is_no_observed_zero_for_a_tariff(data_root, monkeypatch, place, value, cash):
    """100 hourly writes at $11/M beside an output or cache-read count that is not a nonnegative integer. The reply
    stays usable and its usage folds; the count is unknown on the attempt row and in the loop, never -1, a clamped 0
    or a truncated number, and no tariff reads it. A reported bill, zero included, stays final, and Costs keeps it
    in the model's total unshared while a healthy neighbour keeps its split and its hourly price."""
    from ouroboros import pricing
    from ouroboros.event_usage import REPORTED_TOKENS_KEY
    from ouroboros.gateway.cost_period import cost_period
    from ouroboros.llm import LLMClient, add_usage

    model = "vendor/model"
    monkeypatch.setattr(pricing, "get_pricing",
                        lambda **_: {model: pricing.PricingSchedule((4.0, 0.2, 5.0, 8.0), cache_write_1h=11.0)})
    field, reported = _MALFORMED_PLACES[place]

    def body(usage):
        return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": usage}

    healthy = body({**_HOURLY_WRITES, "cached_tokens": 0, "completion_tokens": 0, "cost": 0.0011})
    ua.execute_physical_attempt(_request(data_root, provider="openrouter", model=model), lambda: healthy)
    broken = body({**_HOURLY_WRITES, **reported(value), **({} if cash is None else {"cost": cash})})
    ua.execute_physical_attempt(_request(data_root, provider="openrouter", model=model), lambda: broken)
    row = _ledger(data_root)[-1]
    _, reply = LLMClient(api_key="unused")._normalize_remote_response(
        broken, {"provider": "openrouter", "resolved_model": model}, skip_cost_fetch=True)
    loop_cost, _, _, loop_estimated = pricing.normalize_usage_cost(reply, model=model, use_local=False)
    for amount in (row["cost_usd"], reply["cost"], loop_cost):
        assert amount == cash
    assert row["cost_final"] is reply["cost_final"] is (cash is not None)
    assert not row["cost_estimated"] and not loop_estimated
    assert row[field] is None and reply.get(field) is None
    assert row["prompt_tokens"] == reply["prompt_tokens"] == 100 and row["cache_write_tokens"] == 100
    assert row.get("cost_coverage") == reply.get("cost_coverage") == (None if cash is not None else "partial")
    total = {}
    add_usage(total, reply)  # the loop's own fold of this reply
    assert total[field] == 0 and total[REPORTED_TOKENS_KEY][field] is None
    period, = cost_period(data_root, "24h")["models"]
    assert period["cost"] == pytest.approx(0.0011 + (cash or 0), rel=1e-12, abs=0)
    assert period["by_class"]["cache_write"] == pytest.approx(0.0011, rel=1e-12, abs=0)
    assert (period["unshared_calls"], period["unshared_cost"]) == (int(cash is not None), cash or 0)
    assert (period["write_price_lifetime"], period["write_price_in_reads"]) == ("1h", 55.0)
