"""The duty follows outstanding custody and projection debt, independent of history."""
import json
import sys
from types import SimpleNamespace

import pytest

from ouroboros import usage_accounting as usage, usage_store
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from tests.test_usage_abandoned_reconciliation import (
    env as env, _attempt, _terminal, _final, _remote_request, _remote_receipt,
)
from ouroboros.terminal_cost_reconciliation import reconcile_abandoned_usage


@pytest.mark.parametrize("state", ["reserved", "dispatched", "abandoned"])
def test_candidates_come_only_from_open_set(env, monkeypatch, state):
    _terminal(env)
    reservation = _attempt(env, state="dispatched" if state == "abandoned" else state, provider="claudexor")
    if state == "abandoned":
        usage.terminalize_abandoned_attempt(reservation, reason="fixture")
    _remote_receipt(env, reservation, "operation")
    monkeypatch.setattr(usage, "read_usage_records", lambda *a, **k: pytest.fail("history read"))
    monkeypatch.setattr(usage_store, "read_usage_records", lambda *a, **k: pytest.fail("history read"))
    reconcile_abandoned_usage(env.root)
    with usage_store.read(env.root) as txn:
        row = txn.attempt(reservation.attempt_id)
    assert row["state"] == ("released" if state == "reserved" else "settled")
    if state != "reserved":
        assert row["cost_usd"] == 0.4


def _reads(monkeypatch):
    """Record every attempt the duty hands to the real offline/HTTP recovery."""
    from ouroboros import llm_claudexor

    reads, recover = [], llm_claudexor.recover_model_attempt
    monkeypatch.setattr(llm_claudexor, "recover_model_attempt",
                        lambda root, row, **kw: reads.append(row["attempt_id"]) or recover(root, row, **kw))
    return reads


@pytest.mark.parametrize("failure", ["miss", "busy", "timeout"])
def test_old_keys_share_one_bounded_lookup_pass(env, monkeypatch, failure):
    from ouroboros.gateways.claudexor import MODEL_OPERATION_LOOKUP_PATH
    from ouroboros.observability import persist_call

    _terminal(env)
    attempts = [_attempt(env, provider="claudexor", state="unresolved") for _ in range(10)]
    for call in attempts:
        key = call.attempt_id
        persist_call(env.root, task_id="child", call_id=f"{key}_model_request",
                     call_type="llm_claudexor_request", payload={}, keep_raw=True,
                     manifest={"invocation_id": key, "request_ref": {"resourceId": key},
                               "capture_failure_evidence": False, "capture_effort_evidence": False})
    ready = _attempt(env, provider="claudexor")
    _remote_receipt(env, ready, "offline")
    reads = []

    def lookup(ref, *, idempotency_key, **kwargs):
        assert not env.lock_depth[0] and ref["resourceId"] == idempotency_key
        reads.append(idempotency_key)
        if failure == "busy":
            raise ClaudexorUnavailable("daemon_busy", "busy", status_code=503)
        if failure == "timeout":
            raise ClaudexorUnavailable("daemon_unreachable", "timeout", observation_timeout=True)
        if failure == "miss":
            raise ClaudexorUnavailable("model_operation_not_found", "not yet", status_code=404)
        return {"id": idempotency_key, "state": "failed", "dispatch": {"state": "not_started"}}

    gateway = SimpleNamespace(lookup_model_operation=lookup, close=lambda: None,
                              operations=lambda **_: [{"method": "POST", "path": MODEL_OPERATION_LOOKUP_PATH}])
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda: gateway)
    reconcile_abandoned_usage(env.root)
    assert len(reads) == (8 if failure == "miss" else 1)
    assert _final(env, ready)["cost_usd"] == 0.4  # local receipts never wait for the engine
    if failure == "miss":
        missed, failure = set(reads), None
        reads.clear()
        reconcile_abandoned_usage(env.root)
        assert set(reads) == {call.attempt_id for call in attempts} - missed
        assert len(reads) == 2
        reconcile_abandoned_usage(env.root)
        assert len(reads) == 2  # the final answers are never looked up again


@pytest.mark.parametrize("offline,lookup", [
    *((engine, lookup) for engine in ("local", "remote", "disconnected") for lookup in (False, True)),
    ("remote_ssh_timeout", False), ("remote_ssh_failed", False), ("remote_engine_busy", False),
    ("remote_engine_not_running", False),
])
def test_busy_engine_leaves_other_engines_reachable(env, monkeypatch, offline, lookup):
    from ouroboros.observability import persist_call

    _terminal(env)
    other = "remote" if offline == "local" else "local"
    calls, attachments, disconnected_keys = [], [], []
    for engine in [offline] * (12 if offline == "disconnected" else 2) + [other, "second"]:
        key = _attempt(env, provider="claudexor").attempt_id
        if engine == "disconnected":
            disconnected_keys.append(key)
        binding = {} if engine == "local" else {"engine_ref": {"kind": "remote", "connection": engine}}
        identity = ({"request_ref": {"resourceId": key}, "capture_failure_evidence": False,
                     "capture_effort_evidence": False} if lookup else {"operation_id": key})
        persist_call(env.root, task_id="child", call_id=f"{key}_model_request", keep_raw=True, payload={},
                     call_type="llm_claudexor_request", manifest={"invocation_id": key, **binding, **identity})

    def gateway(name):
        def read(*args, **kwargs):
            calls.append(name)
            if name == offline:
                raise ClaudexorUnavailable("daemon_busy", "busy", status_code=503)
            return {"id": kwargs.get("idempotency_key") or args[0], "state": "running"}

        return SimpleNamespace(get_model_operation=read, lookup_model_operation=read, close=lambda: None,
            operations=lambda **_: [{"method": "POST", "path": "/v2/model-operations/lookup"}])

    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda: gateway("local"))
    def remote_gateway(record, _, *, attach=True):
        attachments.append(attach)
        name = record["engine_ref"]["connection"]
        if name == "disconnected" or name.startswith("remote_"):
            calls.append(name)
            raise ClaudexorUnavailable("remote_engine_offline" if name == "disconnected" else name, "no tunnel")
        return gateway(name)

    monkeypatch.setattr("ouroboros.execution_domain.run_gateway", remote_gateway)
    reconcile_abandoned_usage(env.root)
    assert calls == [offline, other, "second"]
    assert attachments == [not lookup] * 2  # only a key search may not reopen a disconnected server
    if offline == "disconnected" and lookup:
        with usage_store.read(env.root) as txn:
            assert all("recovery" not in txn.attempt(key) for key in disconnected_keys)


@pytest.mark.parametrize("code", ["model_operation_not_found", "daemon_busy", "daemon_unreachable"])
def test_persistent_lookup_failure_slows_down_and_still_finds_a_late_receipt(env, monkeypatch, code):
    from datetime import datetime, timezone, timedelta
    from ouroboros import terminal_cost_reconciliation as duty
    from ouroboros.observability import persist_call
    from tests._native_model_testing import Gateway, result

    _terminal(env)
    attempt = _attempt(env, provider="claudexor")
    key = attempt.attempt_id
    persist_call(env.root, task_id="child", call_id=f"{key}_model_request", keep_raw=True, payload={},
                 call_type="llm_claudexor_request", manifest={"invocation_id": key, "request_ref": {"resourceId": key},
                 "capture_failure_evidence": False, "capture_effort_evidence": False})
    now = datetime.now(timezone.utc)
    monkeypatch.setattr(duty, "datetime", SimpleNamespace(now=lambda tz: now))
    monkeypatch.setattr("ouroboros.utils.utc_now_iso", lambda: now.isoformat())
    gateway = Gateway(results=[result(knowledge="exact", cash=0.4)])
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda: gateway)
    polls = []

    def lookup(*args, **kwargs):
        polls.append(now)
        if len(polls) < 5:
            raise ClaudexorUnavailable(code, "no receipt", status_code=404 if code == "model_operation_not_found" else 503)
        return gateway.detail(0)

    monkeypatch.setattr(gateway, "lookup_model_operation", lookup)
    for _ in range(16):
        reconcile_abandoned_usage(env.root)
        now += timedelta(minutes=1)
    assert [(at - polls[0]).total_seconds() for at in polls] == [0, 60, 180, 420, 900]
    assert _final(env, attempt)["cost_usd"] == 0.4 and not gateway.creates


@pytest.mark.parametrize("retry", [None, "120"])
def test_lookup_backoff_ends_when_the_id_is_saved_even_if_download_is_busy(env, monkeypatch, retry):
    from tests._native_model_testing import Gateway, REF, result
    from ouroboros.observability import persist_call

    _terminal(env)
    attempt = _attempt(env, provider="claudexor")
    key = attempt.attempt_id
    persist_call(env.root, task_id="child", call_id=f"{key}_model_request", keep_raw=True, payload={},
                 call_type="llm_claudexor_request", manifest={"invocation_id": key, "request_ref": REF,
                 "capture_failure_evidence": False, "capture_effort_evidence": False})
    gateway = Gateway(results=[result(knowledge="exact", cash=0.4)])
    gateway.accepted_operations[key] = 0
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda: gateway)
    download = gateway.get_model_result

    def busy(*args, **kwargs):
        gateway.get_model_result = download
        error = ClaudexorUnavailable("daemon_busy", "busy", status_code=503)
        error.retry_after = retry
        raise error

    gateway.get_model_result = busy
    reconcile_abandoned_usage(env.root)
    reconcile_abandoned_usage(env.root)
    assert gateway.lookups == [key] and gateway.reads == ([] if retry else ["op-0"])
    if retry:
        assert _final(env, attempt)["recovery"]["basis"]["value"] == retry
    else:
        assert _final(env, attempt)["cost_usd"] == 0.4


@pytest.mark.parametrize("review,ready", [(False, False), (True, True)])
def test_expired_system_or_review_send_rejoins_by_key_without_a_task_result(env, monkeypatch, review, ready):
    from ouroboros import llm_claudexor as transport
    from ouroboros.llm import LLMClient
    from tests._native_model_testing import Gateway, MODEL, result

    gateway = Gateway(results=[result(knowledge="exact", cash=0.4)])
    gateway.pending = gateway.lose_create = True
    gateway.store_identity = "original"
    monkeypatch.setattr(transport, "model_gateway", lambda factory: gateway)
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda: gateway)
    scope = usage.UsageScope(drive_root=env.root, task_id="child" if review else "system:ui_translation",
                             non_task_operation=not review, review_slot_id="seat" if review else "")
    with usage.usage_scope(scope), pytest.raises(transport.ClaudexorModelError):
        LLMClient().chat([], MODEL, model_poll_control=lambda: "deadline" if gateway.creates else None)
    assert len(gateway.creates) == 1 and not (gateway.lookups or gateway.cancels)
    with usage_store.read(env.root) as txn:
        assert txn.expired_model_ids() == set(gateway.creates)
    gateway.pending = not ready
    reconcile_abandoned_usage(env.root)
    assert gateway.lookups == gateway.creates and gateway.cancels == ([] if ready else [("op-0", "host_cancelled")])
    gateway.pending = False
    reconcile_abandoned_usage(env.root)
    assert len(gateway.creates) == 1 and len(gateway.acks) == int(not review)
    with usage_store.read(env.root) as txn:
        assert not txn.expired_model_ids() and txn.attempt(gateway.creates[0])["cost_usd"] == 0.4


def test_unread_operation_catalog_stops_key_probes_for_this_engine(env, monkeypatch):
    from ouroboros.observability import persist_call

    _terminal(env)
    for _ in range(10):
        key = _attempt(env, provider="claudexor").attempt_id
        persist_call(env.root, task_id="child", call_id=f"{key}_model_request", keep_raw=True, payload={},
                     call_type="llm_claudexor_request", manifest={"invocation_id": key, "request_ref": {"resourceId": key},
                     "capture_failure_evidence": False, "capture_effort_evidence": False})
    calls = []
    gateway = SimpleNamespace(operations=lambda **_: calls.append(1) or [], close=lambda: None)
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda: gateway)
    reconcile_abandoned_usage(env.root)
    assert len(calls) == 1


def test_malformed_recovery_does_not_mask_an_addressed_operation(env, monkeypatch):
    _terminal(env)
    call = _attempt(env, provider="claudexor")
    _remote_request(env, call, "op")
    with usage_store.hold(env.root) as txn:
        txn.conn.execute("UPDATE attempts SET extra=json_set(extra, '$.recovery', 'damaged') WHERE attempt_id=?",
                         (call.attempt_id,))
    reads = []
    gateway = SimpleNamespace(get_model_operation=lambda op, **_: reads.append(op) or {"id": op, "state": "running"},
                              close=lambda: None)
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda: gateway)
    reconcile_abandoned_usage(env.root)
    assert reads == ["op"]


def test_temporary_get_miss_preserves_deferred_cancellation(env, monkeypatch):
    from ouroboros import llm_claudexor as transport
    from ouroboros.llm import LLMClient
    from tests._native_model_testing import Gateway, MODEL

    gateway = Gateway()
    gateway.pending, gateway.store_identity = True, "original"
    monkeypatch.setattr(transport, "model_gateway", lambda factory: gateway)
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda: gateway)
    scope = usage.UsageScope(drive_root=env.root, task_id="system:vision", non_task_operation=True)
    with usage.usage_scope(scope), pytest.raises(transport.ClaudexorModelError):
        LLMClient().chat([], MODEL, model_poll_control=lambda: "deadline" if gateway.creates else None)

    def missing(*args, **kwargs):
        raise ClaudexorUnavailable("not_found", "temporarily missing", status_code=404)

    with monkeypatch.context() as patch:
        patch.setattr(gateway, "get_model_operation", missing)
        reconcile_abandoned_usage(env.root)
    with usage_store.read(env.root) as txn:
        assert txn.expired_model_ids() == set(gateway.creates)
    reconcile_abandoned_usage(env.root)
    assert gateway.cancels == [("op-0", "host_cancelled")] and len(gateway.creates) == 1


@pytest.mark.parametrize("status,code", [(410, "not_found"), (404, "model_operation_not_found")])
def test_operation_gone_ends_the_search_but_keeps_the_late_receipt_right(env, monkeypatch, status, code):
    _terminal(env)
    reservation = _attempt(env, provider="claudexor")
    _remote_request(env, reservation, "gone")
    calls, reads = [], _reads(monkeypatch)

    def gone(*a, **kw):
        assert env.lock_depth[0] == 0
        calls.append(kw)
        raise ClaudexorUnavailable(code, "gone", status_code=status)

    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway",
                        lambda: SimpleNamespace(get_model_operation=gone, close=lambda: None))
    reconcile_abandoned_usage(env.root)
    first = _final(env, reservation)
    assert first["recovery"]["outcome"] == "operation_gone"
    assert first["recovery"]["basis"] == {"operation_get_status": status, "code": code}
    assert first["cost_usd"] is None and first["cost_final"] is False
    # The engine said the call is over: no payload read and no HTTP, even with a retained receipt.
    _remote_receipt(env, reservation, "gone")
    reconcile_abandoned_usage(env.root)
    assert len(calls) == 1 and calls[0]["timeout_sec"] > 0 and reads == [reservation.attempt_id]
    assert _final(env, reservation) == first
    # The ONE late receipt stays an accounting right for an explicit writer.
    usage.settle_attempt(reservation, cost_usd=0.4, cost_final=True)
    row = _final(env, reservation)
    assert row["settle_reason"] == "late_receipt" and row["cost_usd"] == 0.4


def _record(env, reservation, fact):
    with usage_store.hold(env.root) as txn:
        assert txn.record_recovery(reservation.attempt_id, fact,
                                   expected_revision=txn.attempt(reservation.attempt_id)["revision"])


@pytest.mark.parametrize("cause", ["limit", "busy", "silent", "not_due"])
def test_deferred_keys_skip_their_task_but_a_local_receipt_still_settles(env, monkeypatch, cause):
    from ouroboros import store
    from ouroboros.gateways.claudexor import MODEL_OPERATION_LOOKUP_PATH
    from ouroboros.observability import persist_call
    from ouroboros.terminal_cost_reconciliation import _refresh_costs
    from supervisor.task_ownership import TaskOwnershipRead

    calls, owners = [], {}
    for index in range(10):
        task = f"ended-{index}"
        _terminal(env, task)
        attempt = _attempt(env, task, provider="claudexor", state="unresolved")
        owners[attempt.attempt_id] = task
        persist_call(env.root, task_id=task, call_id=f"{attempt.attempt_id}_model_request", keep_raw=True,
                     call_type="llm_claudexor_request", payload={}, manifest={"invocation_id": attempt.attempt_id,
                     "request_ref": {"resourceId": task}, "capture_failure_evidence": False, "capture_effort_evidence": False})
        if cause == "not_due":
            _record(env, attempt, {"outcome": "unresolved", "basis": {"code": "model_lookup_missing"},
                                   "due_at": "2099-01-01T00:00:00Z"})
    _refresh_costs(env.root, TaskOwnershipRead(env.root))  # project the initial spend before counting recovery reads

    def lookup(ref, *, idempotency_key, **kw):
        calls.append(idempotency_key)
        if cause == "busy":
            raise ClaudexorUnavailable("daemon_busy", "busy", status_code=503)
        if cause == "silent":
            raise ClaudexorUnavailable("daemon_unreachable", "silent", observation_timeout=True)
        raise ClaudexorUnavailable("model_operation_not_found", "not yet", status_code=404)

    gateway = SimpleNamespace(lookup_model_operation=lookup, close=lambda: None,
                              operations=lambda **_: [{"method": "POST", "path": MODEL_OPERATION_LOOKUP_PATH}])
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda: gateway)
    bodies, body = [], store.Txn.body_text
    monkeypatch.setattr(store.Txn, "body_text", lambda txn, tid: bodies.append(tid) or body(txn, tid))
    reads = _reads(monkeypatch)
    reconcile_abandoned_usage(env.root)
    assert len(calls) == {"limit": 8, "busy": 1, "silent": 1, "not_due": 0}[cause]
    assert set(bodies) == {owners[key] for key in calls}
    assert reads == calls
    key = next(key for key in owners if key not in calls)
    persist_call(env.root, task_id=owners[key], call_id=f"{key}_model_response", keep_raw=True,
                 call_type="llm_claudexor_response", payload={"result_json_utf8": json.dumps({
                     "outcome": "completed", "usage": {}, "cost": {"knowledge": "exact", "cashUsd": 0.4}})},
                 manifest={"invocation_id": key, "operation_id": "local", "operation_state": "succeeded",
                           "dispatch_state": "response_received"})
    reconcile_abandoned_usage(env.root)
    assert key not in calls and len(set(calls)) == len(calls)
    with usage_store.read(env.root) as txn:
        assert txn.attempt(key)["cost_usd"] == 0.4


_ABSENT = object()


@pytest.mark.parametrize("outcome", [_ABSENT, None, "unresolved", "other"])
def test_a_recorded_ended_custody_alone_takes_an_abandoned_row_out(env, monkeypatch, outcome):
    """Absent, null and every other outcome keep the row selected; its retained receipt settles offline."""
    _terminal(env)
    reservation = _attempt(env, provider="claudexor")
    usage.terminalize_abandoned_attempt(reservation, reason="fixture")
    if outcome is not _ABSENT:
        _record(env, reservation, {"outcome": outcome})
    _remote_request(env, reservation, "operation")
    _remote_receipt(env, reservation, "operation")
    before, reads = _final(env, reservation), _reads(monkeypatch)
    reconcile_abandoned_usage(env.root)
    row = _final(env, reservation)
    if outcome in {"terminal", "operation_gone"}:
        assert reads == [] and row == before  # Cost unknown; nothing searched or rewritten.
    else:
        assert reads == [reservation.attempt_id]
        assert row["settle_reason"] == "late_receipt" and row["cost_usd"] == 0.4


def _old_filter(row):
    """The duty's per-row filter before the selector (954ef8aff), applied to the full open set."""
    from ouroboros._usage_rows import REVIEW_CUSTODY_KEYS
    from ouroboros.usage_ledger import is_abandoned_settlement

    kind = row.get("kind", "attempt")
    if kind not in {"attempt", "usage_baseline_group"} or any(row.get(key) for key in REVIEW_CUSTODY_KEYS):
        return False
    remote, abandoned = row.get("provider") == "claudexor", is_abandoned_settlement(row)
    return not (kind != "attempt" or (row.get("state") not in {"reserved", "dispatched", "unresolved"}
                                      and not (remote and abandoned)))


def _clone(env, source, variants, tag="copy"):
    """Fixture rows written straight into ``attempts``: copies of one real row with changed columns/extra."""
    with usage_store.hold(env.root) as txn:
        record = dict(txn.conn.execute("SELECT * FROM attempts WHERE attempt_id=?", (source,)).fetchone())
        top = txn.conn.execute("SELECT MAX(seq) FROM attempts").fetchone()[0]
        for index, (columns, edit) in enumerate(variants, 1):
            extra = json.loads(record["extra"])
            edit(extra)
            row = {**record, **columns, "attempt_id": f"{source}-{tag}-{index}", "seq": top + index,
                   "seq_first": top + index, "extra": json.dumps(extra)}
            txn.conn.execute(f"INSERT INTO attempts ({','.join(row)}) VALUES ({','.join('?' * len(row))})",
                             tuple(row.values()))


def _outcome(value):
    def edit(extra):
        if value is not _ABSENT:
            extra["recovery"] = {"outcome": value, "at": "2026-10-10T00:00:00+00:00", "basis": "fixture"}
    return edit


def test_selection_is_the_old_full_scan_minus_ended_custody(env):
    import itertools

    from ouroboros import terminal_cost_reconciliation as duty
    from ouroboros._usage_rows import REVIEW_CUSTODY_KEYS
    from ouroboros.usage_ledger import is_abandoned_settlement

    _terminal(env)
    bases = [_attempt(env, state=state, provider="claudexor") for state in ("reserved", "dispatched", "unresolved")]
    usage.terminalize_abandoned_attempt(abandoned := _attempt(env, provider="claudexor"), reason="fixture")
    usage.settle_attempt(receipt := _attempt(env, provider="claudexor"), cost_usd=0.4, cost_final=True)
    sources = [(row.attempt_id, {}) for row in (*bases, abandoned, receipt)] + [(abandoned.attempt_id, {"cost_usd": "0.4"})]
    kinds = [({"kind": "attempt"}, lambda extra: None), ({"kind": None}, lambda extra: extra.pop("kind", None)),
             ({"kind": None}, lambda extra: extra.setdefault("__none__", []).append("kind")),
             ({"kind": "usage_baseline_group"}, lambda extra: None)]
    reviews = [{}, {"review_skill": "skill"}, {"review_slot_id": "slot"}, {"review_wave_id": "wave"}]
    providers = ["claudexor", "openrouter", None]
    outcomes = [_ABSENT, None, "terminal", "operation_gone", "unresolved", "other"]
    for index, (source, override) in enumerate(sources):
        variants = []
        for (kind, kind_edit), review, provider, outcome in itertools.product(kinds, reviews, providers, outcomes):
            def edit(extra, kind_edit=kind_edit, outcome=outcome, override=override):
                kind_edit(extra)
                if "cost_usd" in override:
                    extra["__none__"] = [key for key in extra.get("__none__", []) if key != "cost_usd"]
                _outcome(outcome)(extra)
            variants.append(({**kind, **review, "provider": provider, **override}, edit))
        _clone(env, source, variants, tag=str(index))
    with usage_store.read(env.root) as txn:
        full = txn.open_attempts()
        captured = txn.recoverable_attempt_rows()
    selected = usage_store.decode_attempts(captured)
    old = {row["attempt_id"] for row in full if _old_filter(row)}
    ended = {row["attempt_id"] for row in full if _old_filter(row) and is_abandoned_settlement(row)
             and (row.get("recovery") or {}).get("outcome") in {"terminal", "operation_gone"}}
    assert len(full) > 1000 and ended and old - ended
    assert {row["attempt_id"] for row in selected if duty._candidate(row)} == old - ended
    # Mechanically out: imported aggregates, review custody, abandoned rows outside the engine.
    assert not [row for row in selected if row.get("kind") == "usage_baseline_group"
                or any(row.get(key) for key in REVIEW_CUSTODY_KEYS)
                or row.get("state") == "settled" and row.get("provider") != "claudexor"]


@pytest.mark.parametrize("history", [10, 2000])
def test_ended_custody_adds_no_decode_or_payload_read(env, monkeypatch, history):
    _terminal(env)
    usage.terminalize_abandoned_attempt(ended := _attempt(env, provider="claudexor"), reason="fixture")
    _record(env, ended, {"outcome": "terminal"})
    _clone(env, ended.attempt_id, [({}, lambda extra: None)] * history)
    _remote_request(env, live := _attempt(env, provider="claudexor"), "running")
    gateway = SimpleNamespace(get_model_operation=lambda *a, **kw: {"id": "running", "state": "running"},
                              close=lambda: None)
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda: gateway)
    decoded, decode, reads = [], usage_store._decode, _reads(monkeypatch)
    monkeypatch.setattr(usage_store, "_decode", lambda record: decoded.append(record["attempt_id"]) or decode(record))
    reconcile_abandoned_usage(env.root)
    assert reads == [live.attempt_id] and decoded == [live.attempt_id]


def test_ended_custody_selection_is_recomputed_from_rows_after_a_restart(env, monkeypatch):
    from ouroboros import terminal_cost_reconciliation as duty
    from ouroboros.usage_ledger import is_abandoned_settlement

    _terminal(env)
    ended, running = _attempt(env, provider="claudexor"), _attempt(env, provider="claudexor")
    _remote_request(env, ended, "ended")
    _remote_request(env, running, "running")
    calls, reads = [], _reads(monkeypatch)

    def operation(operation_id, **_kw):
        calls.append(operation_id)
        if operation_id == "ended":
            return {"id": "ended", "state": "cancelled", "dispatch": {"state": "unknown"}}
        return {"id": "running", "state": "running"}

    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway",
                        lambda: SimpleNamespace(get_model_operation=operation, close=lambda: None))
    reconcile_abandoned_usage(env.root)
    row = _final(env, ended)
    assert is_abandoned_settlement(row) and row["recovery"]["outcome"] == "terminal"
    assert calls == ["ended", "running"] and reads == [ended.attempt_id, running.attempt_id]
    # A new process remembers nothing: the recorded rows alone decide the selection.
    usage_store.forget(env.root)
    monkeypatch.setattr(duty, "_LAST_UNRESOLVED", {})
    reconcile_abandoned_usage(env.root)
    assert calls == ["ended", "running", "running"] and _final(env, ended) == row
    assert reads == [ended.attempt_id, running.attempt_id, running.attempt_id]


def test_downgrade_recovery_update_invalidates_the_old_hint(env, monkeypatch):
    _terminal(env)
    reservation = _attempt(env, provider="claudexor")
    usage.terminalize_abandoned_attempt(reservation, reason="fixture")
    _record(env, reservation, {"outcome": "terminal"})
    with usage_store.hold(env.root) as txn:
        txn.conn.execute("PRAGMA trusted_schema=OFF")
        # Previous body's metadata-only update does not know the hint column.
        assert txn.conn.execute("UPDATE attempts SET extra=json_set(extra, '$.recovery', json(?)), revision=revision+1 "
                                "WHERE attempt_id=? AND revision=?",
                                ('{"outcome":"unresolved"}', reservation.attempt_id,
                                 txn.attempt(reservation.attempt_id)["revision"])).rowcount == 1
    usage_store.forget(env.root)
    _remote_receipt(env, reservation, "late")
    reads = _reads(monkeypatch)
    reconcile_abandoned_usage(env.root)
    row = _final(env, reservation)
    assert reads == [reservation.attempt_id]
    assert row["settle_reason"] == "late_receipt" and row["cost_usd"] == 0.4


def test_a_receipt_racing_the_terminal_mark_stays_authoritative(env, monkeypatch):
    _terminal(env)
    reservation = _attempt(env, provider="claudexor")
    usage.terminalize_abandoned_attempt(reservation, reason="fixture")

    def recover(root, row, **_kw):
        usage.settle_attempt(reservation, cost_usd=0.6, cost_final=True)  # A late receipt lands mid-pass.
        return "abandoned", {}, None, False

    monkeypatch.setattr("ouroboros.llm_claudexor.recover_model_attempt", recover)
    reconcile_abandoned_usage(env.root)
    row = _final(env, reservation)
    assert row["settle_reason"] == "late_receipt" and row["cost_usd"] == 0.6 and "recovery" not in row


@pytest.mark.parametrize("taken", [True, False])
@pytest.mark.parametrize("operation", ["cancelled", "not_started", "gone"])
def test_ownership_taken_during_a_blocked_probe_refuses_the_settlement(env, monkeypatch, operation, taken):
    """Discovery eligibility is cached; the post-I/O fences re-read ownership before any write."""
    import threading

    _terminal(env)
    reservation = _attempt(env, provider="claudexor")
    _remote_request(env, reservation, "operation")
    entered, release = threading.Event(), threading.Event()

    def blocked(*_a, **_kw):
        entered.set()
        assert release.wait(10), "test did not release the probe"
        if operation == "gone":
            raise ClaudexorUnavailable("model_operation_not_found", "gone", status_code=404)
        if operation == "not_started":
            return {"id": "operation", "state": "failed", "dispatch": {"state": "not_started"}}
        return {"id": "operation", "state": "cancelled", "dispatch": {"state": "unknown"}}

    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway",
                        lambda: SimpleNamespace(get_model_operation=blocked, close=lambda: None))
    worker = threading.Thread(target=reconcile_abandoned_usage, args=(env.root,))
    worker.start()
    try:
        assert entered.wait(10), "probe did not start"
        if taken:
            env.live.add("child")  # An owner Continue re-admits the task while the probe waits.
    finally:
        release.set()
        worker.join(10)
    assert not worker.is_alive()
    row = _final(env, reservation)
    if taken:
        assert row["state"] == "dispatched" and "recovery" not in row
    elif operation == "not_started":
        assert row["state"] == "released"
    else:
        assert row["state"] == "settled" and row["recovery"]["outcome"] == (
            "operation_gone" if operation == "gone" else "terminal")


def test_retry_after_is_a_provider_fact_and_unresolved_without_it_is_retried(env, monkeypatch):
    _terminal(env)
    reservation = _attempt(env, provider="claudexor")
    _remote_request(env, reservation, "limited")
    calls = []

    def limited(*a, **kw):
        calls.append(kw)
        error = ClaudexorUnavailable("limited", "retry", status_code=429)
        error.retry_after = "120"
        raise error

    gateway = SimpleNamespace(get_model_operation=limited, close=lambda: None)
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda: gateway)
    reconcile_abandoned_usage(env.root)
    row = _final(env, reservation)
    assert row["recovery"]["basis"] == {"header": "Retry-After", "value": "120", "code": "limited"}
    assert row["recovery"]["due_at"] > row["recovery"]["at"]
    reconcile_abandoned_usage(env.root)
    assert len(calls) == 1
    with usage_store.hold(env.root) as txn:
        txn.record_recovery(reservation.attempt_id, {**row["recovery"], "due_at": "2000-01-01T00:00:00+00:00"},
                            expected_revision=row["revision"])
    gateway.get_model_operation = lambda *a, **kw: {"id": "limited", "state": "running"}
    for _ in range(2):
        reconcile_abandoned_usage(env.root)
    events = [json.loads(line) for line in (env.root / "logs/supervisor.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row['by_basis'] for row in events if row.get('type') == 'duty_unresolved'
            and row['subject'] == 'attempt'] == [{'limited': 1}, {'receipt_or_terminal_custody_unavailable': 1}]


def test_metadata_update_preserves_money_and_receipt_race(env):
    _terminal(env)
    reservation = _attempt(env)
    before = usage.usage_projection(env.root)
    row = _final(env, reservation)
    with usage_store.hold(env.root) as txn:
        assert txn.record_recovery(reservation.attempt_id, {"outcome": "unresolved"}, expected_revision=row["revision"])
    assert usage.usage_projection(env.root) == before
    usage.settle_attempt(reservation, cost_usd=0.6, cost_final=True)
    with usage_store.hold(env.root) as txn:
        assert not txn.record_recovery(reservation.attempt_id, {"outcome": "terminal"}, expected_revision=row["revision"])
    usage.settle_attempt(reservation, cost_usd=0.1, cost_final=True, expected_revision=row["revision"])
    assert _final(env, reservation)["cost_usd"] == 0.6


def test_unresolved_rows_publish_once_without_an_interprocess_lock(tmp_path, monkeypatch):
    from ouroboros.terminal_cost_reconciliation import _publish_unresolved, _unresolved

    events, delivered = {}, []
    for attempt_id in ('first', 'second'):
        _unresolved(events, {'task_id': 'task', 'attempt_id': attempt_id}, 'custody_unknown')
    monkeypatch.setattr('ouroboros.platform_layer.acquire_exclusive_file_lock',
                        lambda *a, **kw: pytest.fail('duty observation acquired a lockfile'))
    monkeypatch.setattr('supervisor.message_bus.try_get_bridge',
                        lambda: SimpleNamespace(push_log=delivered.append))
    _publish_unresolved(tmp_path, events)
    stored = [json.loads(line) for line in
              (tmp_path / 'logs/supervisor.jsonl').read_text(encoding='utf-8').splitlines()]
    assert stored == delivered and len(stored) == 1
    assert stored[0]['count'] == 2 and stored[0]['attempt_ids'] == ['first', 'second']
    assert stored[0]['by_basis'] == {'custody_unknown': 2} and stored[0]['subject'] == 'attempt'
    assert stored[0]['reasons'] == {'first': 'custody_unknown', 'second': 'custody_unknown'}


def test_unresolved_summary_changes_once_and_caps_one_row_for_300_candidates(env, monkeypatch):
    from ouroboros import terminal_cost_reconciliation as duty

    _terminal(env)
    row = _final(env, _attempt(env, provider='claudexor'))
    rows = [{**row, 'attempt_id': f'row-{index:03}'} for index in range(2)]
    monkeypatch.setattr(usage_store, 'decode_attempts', lambda captured, **_: list(rows))  # the open set the read captured
    monkeypatch.setattr('ouroboros.llm_claudexor.recover_model_attempt', lambda *a, **kw: None)
    monkeypatch.setattr(duty, '_LAST_UNRESOLVED', {})
    def observed():
        events = (json.loads(line) for line in
                  (env.root / 'logs/supervisor.jsonl').read_text(encoding='utf-8').splitlines())
        return [event for event in events if event.get('type') == 'duty_unresolved' and event['subject'] == 'attempt']
    for _ in range(2):
        reconcile_abandoned_usage(env.root)
    assert [event['count'] for event in observed()] == [2]
    rows.append({**row, 'attempt_id': 'row-002'})
    reconcile_abandoned_usage(env.root)
    assert [event['count'] for event in observed()] == [2, 3]
    rows.extend({**row, 'attempt_id': f'row-{index:03}'} for index in range(3, 300))
    for _ in range(2):
        reconcile_abandoned_usage(env.root)
    events = observed()
    assert [event['count'] for event in events] == [2, 3, 300]
    assert events[-1]['by_basis'] == {'receipt_or_terminal_custody_unavailable': 300}
    assert events[-1]['attempt_ids'] == [f'row-{index:03}' for index in range(50)]
    rows[-1] = {**row, 'attempt_id': 'row-999'}  # Beyond the visible 50, same count and reasons.
    reconcile_abandoned_usage(env.root)
    assert len(observed()) == 4
    duty._LAST_UNRESOLVED.clear()  # A new process reports the current set once again.
    reconcile_abandoned_usage(env.root)
    assert len(observed()) == 5
    rows.clear()
    for _ in range(2):
        reconcile_abandoned_usage(env.root)
    assert [event['count'] for event in observed()] == [2, 3, 300, 300, 300, 0]
    assert observed()[-1]['by_basis'] == {} and observed()[-1]['attempt_ids'] == []


@pytest.mark.parametrize('history', [10, 2000])
def test_completed_history_does_not_add_duty_reads(env, monkeypatch, history):
    from collections import Counter
    from ouroboros import store, task_results
    from supervisor import queue, queue_transitions, workers

    exemplar = task_results.write_task_result(env.root, 'history', 'completed', result='Stored')
    with store.open_store(env.root, write=True) as txn:
        for index in range(history):
            txn.store_task({**exemplar, 'task_id': f'history-{index}'})
    for index in range(5):
        tid = f'open-{index}'
        task_results.write_task_result(env.root, tid, 'completed', result='Stored')
        reservation = usage.reserve_attempt(usage.AttemptRequest(
            model='test', provider='claudexor', drive_root=env.root, task_id=tid,
            root_task_id=tid, reservation_usd=1, global_limit_usd=100))
        usage.mark_dispatched(reservation)
    monkeypatch.setattr(queue, 'task_has_live_ownership', queue_transitions.task_has_live_ownership)
    monkeypatch.setattr(queue, 'RUNNING', {})
    monkeypatch.setattr(queue, 'PENDING', [])
    monkeypatch.setattr(workers, 'WORKERS', {})
    monkeypatch.setattr(workers, 'direct_chat_turn', lambda _: None)
    monkeypatch.setattr('ouroboros.llm_claudexor.recover_model_attempt', lambda *a, **k: None)
    counts = Counter()
    load, decode = task_results.load_task_result, usage_store._decode
    body, bucket, owners = store.Txn.body_text, usage_store._bucket_of, usage_store.Txn.dirty_owners
    def read(root, tid, **kw):
        assert not queue._queue_lock._is_owned()
        counts['ownership_loads'] += 1
        return load(root, tid, **kw)
    def read_body(txn, tid):
        assert not queue._queue_lock._is_owned()
        counts['result_parses'] += 1
        return body(txn, tid)
    def decoded(row):
        counts['attempt_rows'] += 1
        return decode(row)
    def summary(row):
        counts['summary_rows'] += 1
        return bucket(row)
    def dirty(txn):
        rows = owners(txn)
        counts['dirty_rows'] += len(rows)
        return rows
    monkeypatch.setattr(store.Txn, 'body_text', read_body)
    monkeypatch.setattr(task_results, 'load_task_result', read)
    monkeypatch.setattr(usage_store, '_decode', decoded)
    monkeypatch.setattr(usage_store, '_bucket_of', summary)
    monkeypatch.setattr(usage_store.Txn, 'dirty_owners', dirty)
    monkeypatch.setattr(usage, 'read_usage_records', lambda *a, **kw: pytest.fail('history fold'))
    reconcile_abandoned_usage(env.root)
    # Five ownership parses plus the existing atomic result writer's five
    # merge reads. No completed-history result or attempt is opened.
    assert counts == {'ownership_loads': 5, 'result_parses': 10, 'attempt_rows': 5,
                      'summary_rows': 10, 'dirty_rows': 5}


@pytest.mark.parametrize("appears", ["a kept answer", "an operation", "a host refusal", "nothing"])
def test_a_call_nobody_can_answer_costs_its_task_one_read(env, monkeypatch, appears):
    """The process died before the engine named the operation. The pass is due every 20 seconds and read the task's whole
    result, twice, to say again that there is no answer. It says it once; what can answer is still found by the next."""
    from ouroboros import claudexor_daemon, store
    from ouroboros.observability import persist_call, update_call_manifest_metadata
    from ouroboros.terminal_cost_reconciliation import _LAST_UNRESOLVED

    monkeypatch.setitem(_LAST_UNRESOLVED, (str(env.root.resolve()), "attempt"),
                        {"observed": {}, "published": None, "fault": None, "close": None})
    _terminal(env)
    reservation = _attempt(env, provider="claudexor")
    persist_call(env.root, task_id="child", call_id=f"{reservation.attempt_id}_model_request", keep_raw=True,
                 call_type="llm_claudexor_request", payload={}, manifest={"invocation_id": reservation.attempt_id})
    bodies, asked = [], []
    body = store.Txn.body_text
    monkeypatch.setattr(store.Txn, "body_text", lambda txn, tid: bodies.append(tid) or body(txn, tid))
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda: SimpleNamespace(
        get_model_operation=lambda operation_id, **_kw: asked.append(operation_id) or {
            "id": operation_id, "state": "cancelled", "dispatch": {"state": "unknown"}}, close=lambda: None))
    reconcile_abandoned_usage(env.root)
    assert "child" in bodies and _final(env, reservation)["state"] == "dispatched"
    reconcile_abandoned_usage(env.root)  # the first pass also projected the task's cost
    bodies.clear()
    for _pass in range(3):
        reconcile_abandoned_usage(env.root)
    assert bodies == [] and asked == []
    published = [row for line in (env.root / "logs/supervisor.jsonl").read_text(encoding="utf-8").splitlines()
                 if (row := json.loads(line)).get("type") == "duty_unresolved" and row["subject"] == "attempt"]
    assert [row["reasons"] for row in published] == [
        {reservation.attempt_id: "receipt_or_terminal_custody_unavailable"}], "said once, and it stands"

    if appears == "a kept answer":
        _remote_receipt(env, reservation, "operation")
    elif appears == "an operation":
        update_call_manifest_metadata(env.root, task_id="child", call_id=f"{reservation.attempt_id}_model_request",
                                      metadata={"operation_id": "operation"})
    elif appears == "a host refusal":
        monkeypatch.setattr("ouroboros.claudexor_model_recovery.host_refused_create", lambda *_a: True)
    reconcile_abandoned_usage(env.root)
    row = _final(env, reservation)
    assert asked == (["operation"] if appears == "an operation" else [])
    assert (row["state"], row.get("cost_usd")) == {
        "a kept answer": ("settled", 0.4), "an operation": ("settled", None),
        "a host refusal": ("released", None), "nothing": ("dispatched", None)}[appears]


def test_a_failed_look_at_one_call_stops_neither_the_others_nor_the_costs(env, monkeypatch):
    """The short look stands before the part of the pass that keeps one attempt's fault to that attempt."""
    from ouroboros import claudexor_model_recovery as recovery
    from ouroboros.terminal_cost_reconciliation import _LAST_UNRESOLVED

    state = {"observed": {}, "published": None, "fault": None, "close": None}
    monkeypatch.setitem(_LAST_UNRESOLVED, (str(env.root.resolve()), "attempt"), state)
    _terminal(env)
    broken, later = _attempt(env, provider="claudexor"), _attempt(env, provider="claudexor")
    reconcile_abandoned_usage(env.root)
    assert state["observed"] == dict.fromkeys((broken.attempt_id, later.attempt_id), "receipt_or_terminal_custody_unavailable")
    read = recovery.read_json_dict

    def denied(path):
        if broken.attempt_id in str(path):
            raise PermissionError(13, "denied", str(path))
        return read(path)

    monkeypatch.setattr(recovery, "read_json_dict", denied)
    _remote_receipt(env, later, "operation")
    reconcile_abandoned_usage(env.root)
    assert (_final(env, later)["state"], _final(env, later)["cost_usd"]) == ("settled", 0.4)
    assert state["observed"] == {broken.attempt_id: "recovery_failed:PermissionError:EACCES"}
    with usage_store.read(env.root) as txn:
        assert "child" not in dict(txn.dirty_owners()), "the task's cost is projected in the same pass"


def test_one_inflight_probe_per_attempt(env, monkeypatch):
    import threading

    _terminal(env)
    _attempt(env, provider='claudexor')
    entered, release = threading.Event(), threading.Event()
    calls = []
    def recover(*a, **kw):
        calls.append(True)
        entered.set()
        assert release.wait(10), 'test did not release the probe'
        return None
    monkeypatch.setattr('ouroboros.llm_claudexor.recover_model_attempt', recover)
    worker = threading.Thread(target=reconcile_abandoned_usage, args=(env.root,))
    worker.start()
    try:
        assert entered.wait(10), 'probe did not start'
        reconcile_abandoned_usage(env.root)
        assert len(calls) == 1
    finally:
        release.set()
        worker.join(10)
    assert not worker.is_alive()


@pytest.mark.parametrize("ready", [False, True])
def test_vision_parent_interrupt_owns_only_its_child_and_reads_before_ack(env, monkeypatch, ready):
    import os
    from ouroboros.observability import persist_call, read_call_payload
    from ouroboros.tool_custody import vision_sender
    from ouroboros.tools.vision_process import _record_interruption
    from tests._native_model_testing import Gateway, result

    env.live.add("child")
    scope = usage.UsageScope(drive_root=env.root, task_id="child")
    gateway = Gateway(results=[result(knowledge="exact", cash=.4)])
    gateway.pending, gateway.store_identity = True, "wrong"
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda: gateway)

    def start(op):
        send = _attempt(env, provider="claudexor", state="reserved")
        usage.mark_dispatched(send, local_answer_owner_pid=os.getpid())
        aid = send.attempt_id
        persist_call(env.root, task_id="child", call_id=f"{aid}_model_request",
                     call_type="llm_claudexor_request", payload={}, keep_raw=True,
                     manifest={"invocation_id": aid, "operation_id": op, "store_identity": "original"})
        return send

    with vision_sender():
        child, active = start("op-0"), start("op-1")
    aid = child.attempt_id
    _record_interruption(scope, {"capture": {"attempt_id": aid, "state": "dispatched"},
                                 "custody": {"operation_id": "op-0", "invocation_id": aid}}, "host_timeout")
    row = _final(env, child)
    assert row["state"] == "dispatched" and row["interruption_cause"] == "host_timeout"
    reconcile_abandoned_usage(env.root)
    assert not gateway.reads and not gateway.cancels
    gateway.pending, gateway.store_identity = not ready, "original"
    ack = gateway.acknowledge_model_result

    def retained(op, digest):
        manifest, payload, _ = read_call_payload(env.root, task_id="child", call_id=f"{aid}_model_response")
        assert manifest["operation_id"] == op and json.loads(payload["result_json_utf8"]) == gateway.results[0]
        return ack(op, digest)

    gateway.acknowledge_model_result = retained
    reconcile_abandoned_usage(env.root)
    reconcile_abandoned_usage(env.root)
    assert gateway.cancels == ([] if ready else [("op-0", "host_cancelled")])
    gateway.pending = False
    reconcile_abandoned_usage(env.root)
    assert set(gateway.reads) == {"op-0"} and len(gateway.acks) == 1 and not gateway.creates
    assert _final(env, child)["cost_usd"] == .4 and _final(env, active)["state"] == "dispatched"


def test_detached_lookup_never_blocks_a_known_id_on_that_engine(env, monkeypatch):
    from ouroboros.observability import persist_call
    from tests._native_model_testing import Gateway, REF, result

    _terminal(env)
    attach = []
    for bound in (False, False, True):
        send = _attempt(env, provider="claudexor")
        key = send.attempt_id
        persist_call(env.root, task_id="child", call_id=f"{key}_model_request",
                     call_type="llm_claudexor_request", payload={}, keep_raw=True, manifest={
                         "invocation_id": key, "request_ref": REF, "capture_failure_evidence": False,
                         "capture_effort_evidence": False, "engine_ref": {"kind": "remote", "connection": "one"},
                         **({"operation_id": "op-0"} if bound else {})})

    def open_remote(request, owned, **options):
        attach.append(options["attach"])
        if not options["attach"]:
            raise ClaudexorUnavailable("remote_engine_offline", "disconnected")
        return Gateway(results=[result(knowledge="exact", cash=.4)])

    monkeypatch.setattr("ouroboros.execution_domain.run_gateway", open_remote)
    reconcile_abandoned_usage(env.root)
    assert attach == [False, True] and _final(env, send)["cost_usd"] == .4


def _expired_calls(env):
    expected = set()
    for task, slot in (("system:vision", ""), ("review", "seat"), ("ordinary", "")):
        scope = usage.UsageScope(drive_root=env.root, task_id=task, non_task_operation=task.startswith("system:"),
                                 review_slot_id=slot)
        with usage.usage_scope(scope):
            attempt = usage.reserve_attempt(usage.AttemptRequest(model="test", provider="claudexor", reservation_usd=1))
            usage.mark_dispatched(attempt)
            usage.mark_unresolved(attempt, "timeout", _response_end={"interruption_cause": "host_timeout"})
        if task != "ordinary":
            expected.add(attempt.attempt_id)
    return expected


@pytest.mark.parametrize("path", ["import", "upgrade"])
def test_expired_model_index_survives_store_migration(env, path):
    expected = _expired_calls(env)
    with usage_store.hold(env.root) as txn:
        assert txn.expired_model_ids() == expected
        if path == "upgrade":
            txn.conn.execute("DELETE FROM meta WHERE key GLOB 'expired_model:*'")
            txn.set_meta("expired_models_indexed", None)
    if path == "import":
        assert usage_store.export_journal(env.root)["attempts"] == 3
    usage_store.migrate_from_journal(env.root, initialize_journal=True)
    with usage_store.read(env.root) as txn:
        assert txn.expired_model_ids() == expected


@pytest.mark.parametrize("extra", [
    '{"private":', "null", "[]", '"private"',
    "nesting", "integer",
])
def test_upgrade_indexes_good_calls_and_reports_bad_json_without_losing_the_row(env, caplog, extra, monkeypatch):
    if extra == "nesting":
        # JSON's native decoder can have a stack limit independent of Python's
        # recursion limit. Exercise the error path at the decoder boundary.
        extra = '{"private": []}'
        real_loads = json.loads

        def loads(raw, *args, **kwargs):
            if raw == extra:
                raise RecursionError("simulated JSON decoder recursion limit")
            return real_loads(raw, *args, **kwargs)

        monkeypatch.setattr(usage_store, "json", SimpleNamespace(**{**vars(json), "loads": loads}))
    elif extra == "integer":
        limit = getattr(sys, "get_int_max_str_digits", lambda: 0)()
        if not limit:
            pytest.skip("No integer conversion limit")
        extra = '{"private":' + "9" * (limit + 1) + "}"
        with pytest.raises(ValueError):
            json.loads(extra)
    expected = _expired_calls(env)
    with usage_store.hold(env.root) as txn:
        txn.conn.execute("DELETE FROM meta WHERE key GLOB 'expired_model:*'")
        txn.set_meta("expired_models_indexed", None)
        key = sorted(expected)[0]
        original, = txn.conn.execute("SELECT extra FROM attempts WHERE attempt_id=?", (key,)).fetchone()
        txn.conn.execute("UPDATE attempts SET extra=? WHERE attempt_id=?", (extra, key))

    report = usage_store.migrate_from_journal(env.root, initialize_journal=True)
    assert report["status"] == "already_completed" and report["expired_models"] == "partial"
    assert key in caplog.text and "private" not in caplog.text
    with usage_store.hold(env.root) as txn:
        assert txn.expired_model_ids() == expected - {key}
        assert not txn.meta("expired_models_indexed")
        assert txn.conn.execute("SELECT extra FROM attempts WHERE attempt_id=?", (key,)).fetchone()[0] == extra
        txn.conn.execute("UPDATE attempts SET extra=? WHERE attempt_id=?", (original, key))

    assert usage_store.migrate_from_journal(env.root, initialize_journal=True)["expired_models"] == "created"
    with usage_store.read(env.root) as txn:
        assert txn.expired_model_ids() == expected and txn.meta("expired_models_indexed")


@pytest.mark.parametrize("damaged_task", ["system:vision", "review"])
def test_partial_upgrade_keeps_unreadable_indexed_call_without_blocking_others(env, caplog, damaged_task):
    from hashlib import sha256

    from ouroboros import obligations, store
    from ouroboros.claudexor_model_recovery import REVIEW_RECOVERY_SET
    from ouroboros.observability import persist_call

    expected = _expired_calls(env)
    with usage_store.hold(env.root) as txn:
        assert txn.expired_model_ids() == expected
        calls = {txn.attempt(key)["task_id"]: key for key in expected}
    damaged = calls[damaged_task]
    healthy = next(iter(expected - {damaged}))
    for task, key in calls.items():
        persist_call(env.root, task_id=task, call_id=f"{key}_model_request",
                     call_type="llm_claudexor_request", payload={}, keep_raw=True,
                     manifest={"invocation_id": key, "operation_id": key})
        raw = json.dumps({"outcome": "completed", "usage": {}, "cost": {"knowledge": "exact", "cashUsd": 0.4}})
        persist_call(env.root, task_id=task, call_id=f"{key}_model_response",
                     call_type="llm_claudexor_response", keep_raw=True, payload={"result_json_utf8": raw},
                     manifest={"invocation_id": key, "operation_id": key, "operation_state": "succeeded",
                               "dispatch_state": "response_received",
                               "response_ref": {"sha256": "sha256:" + sha256(raw.encode()).hexdigest(),
                                                "sizeBytes": len(raw.encode())}})
    obligations.add(env.root, REVIEW_RECOVERY_SET, calls["review"], {"task_id": "review"})
    with usage_store.hold(env.root) as txn:
        txn.set_meta("expired_models_indexed", None)  # Keep the pre-existing per-attempt entries.
        original, = txn.conn.execute("SELECT extra FROM attempts WHERE attempt_id=?", (damaged,)).fetchone()
        extra = '{"private-custody-marker":'
        txn.conn.execute("UPDATE attempts SET extra=? WHERE attempt_id=?", (extra, damaged))
        before = dict(txn.conn.execute("SELECT * FROM attempts WHERE attempt_id=?", (damaged,)).fetchone())
    assert usage_store.migrate_from_journal(env.root, initialize_journal=True)["expired_models"] == "partial"
    with usage_store.read(env.root) as txn:
        assert txn.expired_model_ids() == expected
        captured = txn.attempt_rows("attempt_id = ?", (damaged,))
    with pytest.raises(json.JSONDecodeError):
        usage_store.decode_attempts(captured)  # Ordinary readers must still refuse unreadable rows.

    reconcile_abandoned_usage(env.root)
    with usage_store.hold(env.root) as txn:
        assert txn.expired_model_ids() == {damaged} and not txn.meta("expired_models_indexed")
        assert txn.attempt(healthy)["cost_usd"] == 0.4
        assert dict(txn.conn.execute("SELECT * FROM attempts WHERE attempt_id=?", (damaged,)).fetchone()) == before
    with store.open_store(env.root, write=False) as txn:
        assert (calls["review"] in obligations.members_in(txn, REVIEW_RECOVERY_SET)) == (damaged_task == "review")
    diagnostic = (env.root / "logs/supervisor.jsonl").read_text(encoding="utf-8")
    assert "private-custody-marker" not in diagnostic + caplog.text
    assert any(event.get("reasons", {}).get(damaged) == "usage_attempt_unreadable"
               for line in diagnostic.splitlines() if (event := json.loads(line)).get("type") == "duty_unresolved"), diagnostic

    with usage_store.hold(env.root) as txn:
        txn.conn.execute("UPDATE attempts SET extra=? WHERE attempt_id=?", (original, damaged))
    reconcile_abandoned_usage(env.root)
    with usage_store.read(env.root) as txn:
        assert not txn.expired_model_ids()
        assert txn.attempt(damaged)["cost_usd"] == 0.4
    with store.open_store(env.root, write=False) as txn:
        assert calls["review"] not in obligations.members_in(txn, REVIEW_RECOVERY_SET)


def test_unreadable_working_index_row_does_not_stop_other_terminal_attempts(env, caplog):
    from ouroboros import terminal_cost_reconciliation as duty

    _terminal(env)
    damaged = usage.reserve_attempt(usage.AttemptRequest(model="test", provider="claudexor",
        drive_root=env.root, task_id="other", root_task_id="other", reservation_usd=1))
    usage.mark_dispatched(damaged)
    healthy = _attempt(env, provider="claudexor")
    _remote_receipt(env, healthy, "healthy")
    with usage_store.hold(env.root) as txn:
        extra = '{"private-custody-marker":'
        txn.conn.execute("UPDATE attempts SET extra=? WHERE attempt_id=?", (extra, damaged.attempt_id))
        before = dict(txn.conn.execute("SELECT * FROM attempts WHERE attempt_id=?", (damaged.attempt_id,)).fetchone())
    # The last lookup can refer to a row that has since become unreadable.
    with duty._UNRESOLVED_LOCK:
        duty._subject_state(env.root.resolve(), duty.ATTEMPTS)["after_lookup"] = damaged.attempt_id
    reconcile_abandoned_usage(env.root)
    with usage_store.read(env.root) as txn:
        assert txn.attempt(healthy.attempt_id)["cost_usd"] == 0.4
        assert dict(txn.conn.execute("SELECT * FROM attempts WHERE attempt_id=?", (damaged.attempt_id,)).fetchone()) == before
    diagnostic = (env.root / "logs/supervisor.jsonl").read_text(encoding="utf-8")
    assert "private-custody-marker" not in diagnostic + caplog.text
    assert damaged.attempt_id in diagnostic and "usage_attempt_unreadable" in diagnostic


def test_index_does_not_hide_column_errors(env, monkeypatch):
    from ouroboros._usage_open_sets import seed_interruptions

    _expired_calls(env)
    with usage_store.hold(env.root) as txn:
        txn.set_meta("expired_models_indexed", None)

        def broken_columns(*args):
            raise ValueError("column conversion")

        monkeypatch.setattr(usage_store, "_apply_columns", broken_columns)
        with pytest.raises(ValueError, match="column conversion"):
            seed_interruptions(txn, None)
        with pytest.raises(ValueError, match="column conversion"):
            usage_store.decode_attempts(txn.attempt_rows(), unreadable=set())


def test_vision_interruption_evidence_updates_the_expired_index(env):
    from ouroboros import tool_custody
    import os

    scope = usage.UsageScope(drive_root=env.root, task_id="system:vision", non_task_operation=True)
    with usage.usage_scope(scope):
        attempt = usage.reserve_attempt(usage.AttemptRequest(model="vision", provider="claudexor", reservation_usd=1))
    with tool_custody.vision_sender():
        usage.mark_dispatched(attempt, local_answer_owner_pid=os.getpid(), task_receiver=False)
    key = attempt.attempt_id
    with usage_store.hold(env.root) as txn:
        assert not txn.expired_model_ids()
        rev = txn.attempt(key)["revision"]
        assert txn.record_evidence(key, {"interruption_cause": "host_timeout"}, expected_revision=rev)
        assert txn.expired_model_ids() == {key}
        assert txn.record_evidence(key, {"physical_failure": {"code": "cancelled"}}, expected_revision=rev + 1)
    with usage_store.read(env.root) as txn:
        assert not txn.expired_model_ids()


@pytest.mark.parametrize("fault", ["evidence", "unresolved"])
@pytest.mark.parametrize("reason", ["deadline", "owner_restart"])
def test_interruption_survives_one_busy_write(env, monkeypatch, fault, reason):
    from ouroboros import llm_claudexor as transport
    from ouroboros.llm import LLMClient
    from tests._native_model_testing import Gateway, MODEL, result

    gateway = Gateway(results=[result(knowledge="exact", cash=0.4)])
    gateway.pending, gateway.store_identity = True, "original"
    gateway.lose_create = reason == "owner_restart"
    monkeypatch.setattr(transport, "model_gateway", lambda factory: gateway)
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda: gateway)
    evidence, write, refused = usage_store.Txn.record_evidence, usage_store.Txn.write, []

    def contend(stage):
        if stage == fault and not refused:
            refused.append(stage)
            error = usage.UsageLockUnavailable("busy", reason="contention")
            error.rollback_confirmed = True
            raise error

    def record(txn, aid, fields, **kwargs):
        if fields.get("interruption_cause"):
            contend("evidence")
        return evidence(txn, aid, fields, **kwargs)

    def transition(txn, row, *args, **kwargs):
        contend(row["state"])
        return write(txn, row, *args, **kwargs)

    monkeypatch.setattr(usage_store.Txn, "record_evidence", record)
    monkeypatch.setattr(usage_store.Txn, "write", transition)
    scope = usage.UsageScope(drive_root=env.root, task_id="system:ui_translation", non_task_operation=True)
    with usage.usage_scope(scope), pytest.raises(transport.ClaudexorModelError):
        LLMClient().chat([], MODEL, model_poll_control=lambda: reason if gateway.creates else None)
    key, = gateway.creates
    assert refused == [fault]
    with usage_store.read(env.root) as txn:
        row = txn.attempt(key)
        assert row["state"] == "unresolved"
        assert row.get("interruption_cause") == ("host_timeout" if reason == "deadline" else "app_restart")
        assert row["physical_failure"]["cancel_pending"] and txn.expired_model_ids() == {key}
    reconcile_abandoned_usage(env.root)
    assert gateway.cancels == [("op-0", "host_cancelled")]
    gateway.pending = False
    reconcile_abandoned_usage(env.root)
    with usage_store.read(env.root) as txn:
        assert not txn.expired_model_ids() and txn.attempt(key)["cost_usd"] == 0.4


def test_late_acceptance_after_hourly_key_misses_is_still_collected(env, monkeypatch):
    from datetime import datetime, timezone, timedelta
    from ouroboros import terminal_cost_reconciliation as duty
    from ouroboros.observability import persist_call
    from tests._native_model_testing import Gateway, REF, result

    _terminal(env)
    attempt = _attempt(env, provider="claudexor")
    key = attempt.attempt_id
    persist_call(env.root, task_id="child", call_id=f"{key}_model_request", keep_raw=True, payload={},
                 call_type="llm_claudexor_request", manifest={"store_identity": "original", "invocation_id": key,
                 "request_ref": REF, "creditApproval": {"request": key},
                 "capture_failure_evidence": False, "capture_effort_evidence": False})
    now = datetime.now(timezone.utc)
    monkeypatch.setattr(duty, "datetime", SimpleNamespace(now=lambda tz: now))
    monkeypatch.setattr("ouroboros.utils.utc_now_iso", lambda: now.isoformat())
    gateway = Gateway(results=[result(knowledge="exact", cash=0.4)])
    gateway.store_identity = "original"
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda: gateway)
    for minutes in (1, 2, 4, 8, 16, 32, 60, 60, 60):
        reconcile_abandoned_usage(env.root)
        row = _final(env, attempt)
        assert row["state"] == "dispatched" and row["recovery"]["outcome"] == "unresolved"
        now += timedelta(minutes=minutes)
        assert datetime.fromisoformat(row["recovery"]["due_at"]) == now
    gateway.accepted_operations[key] = 0
    reconcile_abandoned_usage(env.root)
    assert gateway.lookups == [key] * 10 and not gateway.creates
    assert _final(env, attempt)["cost_usd"] == 0.4


def test_timeout_with_no_cancel_owed_is_not_a_legacy_timeout():
    from ouroboros._usage_open_sets import expired_model_call

    row = {"provider": "claudexor", "state": "unresolved", "interruption_cause": "host_timeout"}
    assert expired_model_call(row)
    assert expired_model_call({**row, "physical_failure": {}})
    assert not expired_model_call({**row, "physical_failure": {"cancel_pending": False}})
