"""Real publication seams feed metrics and late tree receipts."""
from types import SimpleNamespace

import pytest

from ouroboros import maintenance, subagent_metrics as metrics
from ouroboros.review_records import ReviewActorRecord, ReviewRequest, ReviewSlot
from ouroboros.review_seat_outcome import finalize_seat_outcome, publish_seat_execution
from ouroboros.subagent_history import record_session_execution, record_task_execution
from ouroboros.task_results import load_task_result, write_task_result
from tests import test_stream_timeout_repeat as stream

wire_env, sleeps = stream.wire_env, stream.sleeps


def test_api_history_selects_original_identity_and_observed_call_accounts(tmp_path):
    from ouroboros import store
    from ouroboros.swarm_receipt_sources import _measurements, _usage
    from ouroboros.usage_store import hold

    task = {"id": "root", "configured_subagent": {"selected_subagent_id": "worker",
        "route": {"kind": "api_model", "target_id": "test/model", "credential_profile_id": "chosen"}}}
    call = {"llm_call_id": "call-one", "model": "test/model", "requested_profile": "chosen",
            "usable_solve_response": True, "response_ref": {"call_id": "response"}, "ts": "2026-10-22T00:01:00Z",
            "observed_route": {"credentialProfileId": "served", "model": "served/model"},
            "ledger_attempt_ids": ["attempt"], "physical_attempt_id": "attempt"}
    with hold(tmp_path) as txn:
        txn.write({"attempt_id": "attempt", "kind": "external_unmetered", "state": "settled",
                   "task_id": "root", "root_task_id": "root", "cost_usd": None, "provider": "test"})
    record_task_execution(task, {"llm_call_refs": [call, {**call, "llm_call_id": "other", "model": "fallback"}]}, drive_root=tmp_path)
    maintenance.run_job(tmp_path, "subagent_metrics")
    row = metrics.read(tmp_path, "worker")["rows"][0]
    assert row["dispatched"] == row["answer_received"] == 1
    assert row["usable_verdict"] == 0  # execution text does not claim a review verdict
    with store.open_store(tmp_path, write=False) as txn:
        observed = _measurements(txn, ["root"])
    assert [event["producer_id"] for event in observed] == ["call:call-one"]  # the fallback model's call is not this row's
    usage, _ = _usage(tmp_path, "root", observed)
    assert usage[0]["actor_id"] == "task:root"
    assert usage[0]["requested_profile"] == "chosen"
    assert usage[0]["observed_route"]["credentialProfileId"] == "served"


def _ledger(root, attempt, steps, previous=None):
    from ouroboros.usage_store import hold

    for state, seconds, extra in steps:
        with hold(root) as txn:
            previous = txn.write({"attempt_id": attempt, "kind": "attempt", "state": state,
                "task_id": "task", "root_task_id": "task", "ts": f"2026-10-22T00:00:{seconds}Z", **extra}, previous)
    return previous


@pytest.mark.parametrize("case", ["settled", "late", "retried", "unnamed"])
def test_api_duration_samples_use_the_calls_own_ledger_stamps(tmp_path, case):
    """The call reference names its attempts, so a child whose rounds are journaled only on its own drive is
    measured at the budget root: a retried call sums its attempts, a late receipt and a call that names none
    stay unknown, never a partial sum. No journal row joins them."""
    from ouroboros import store

    late = case == "late"
    steps = [("reserved", "00", {}), ("dispatched", "02", {})]
    if late:
        steps.append(("unresolved", "05", {}))
    _ledger(tmp_path, "physical", [*steps, ("settled", "30" if late else "07",
                                            {"settle_reason": "late_receipt"} if late else {})])
    attempts = ["physical"]
    if case == "retried":
        _ledger(tmp_path, "retry", [("reserved", "08", {}), ("dispatched", "09", {}), ("settled", "12", {})])
        attempts.append("retry")
    task = {"id": "task", "configured_subagent": {"selected_subagent_id": "worker",
        "route": {"kind": "api_model", "target_id": "test/model"}}}
    call = {"llm_call_id": "call", "model": "test/model", "usable_solve_response": True,
            "response_ref": {"call_id": "response"}}
    if case != "unnamed":
        call.update(ledger_attempt_ids=attempts, physical_attempt_id=attempts[-1])
    record_task_execution(task, {"llm_call_refs": [call]}, drive_root=tmp_path)
    maintenance.run_job(tmp_path, "subagent_metrics")
    row = metrics.read(tmp_path, "worker")["rows"][0]
    assert row["duration_samples"] == {"settled": {"count": 1, "sum_sec": 5}, "retried": {"count": 1, "sum_sec": 8}}.get(
        case, {"count": 0, "sum_sec": 0})
    assert (row["queue"].get("fact") or {}).get("sum_sec") == {"unnamed": None, "retried": 3}.get(case, 2)
    with store.open_store(tmp_path, write=False) as txn:
        producer = txn.get_row(metrics.PRODUCERS, "call:call")
    assert producer["actor"].get("usage_ref") == (None if case == "unnamed" else
                                                  {"ledger_attempt_ids": attempts, "observed_attempt_id": attempts[-1]})
    if case != "unnamed":
        assert row["duration_basis"] == "sum_of_physical_dispatch_to_settlement_seconds"


def test_a_measured_call_keeps_its_duration_through_a_late_price_receipt_replay_and_reoffer(tmp_path):
    """A call answered on time keeps what was measured when a later provider price receipt marks its attempt late:
    a replay after a lost cursor and a re-offer fill from the stored producer, and a re-offer appends nothing,
    also without its attempt list and over a producer enriched without them."""
    import json
    from ouroboros import store, usage_accounting
    from ouroboros.usage_store import hold

    binding, previous = {"receipt_namespace": "test-provider", "opaque_request": "one"}, None
    for state, seconds in (("reserved", 0), ("dispatched", 2), ("settled", 7)):
        with hold(tmp_path) as txn:
            previous = txn.write({"attempt_id": "a", "kind": "attempt", "provider": "test-provider", "model": "test/model",
                                  "task_id": "task", "root_task_id": "task", "provider_receipt_binding": binding,
                                  "state": state, "ts": f"2026-10-22T00:00:0{seconds}Z", "cost_final": False,
                                  "cost_usd": 0.6 if state == "settled" else None}, previous)
    task = {"id": "task", "configured_subagent": {"selected_subagent_id": "worker",
        "route": {"kind": "api_model", "target_id": "test/model"}}}
    call = {"llm_call_id": "call", "model": "test/model", "usable_solve_response": True,
            "response_ref": {"call_id": "response"}, "ledger_attempt_ids": ["a"], "physical_attempt_id": "a"}
    listless = {key: value for key, value in call.items() if key not in {"ledger_attempt_ids", "physical_attempt_id"}}
    record_task_execution(task, {"llm_call_refs": [call]}, drive_root=tmp_path)
    maintenance.run_job(tmp_path, "subagent_metrics")

    def facts():
        with store.open_store(tmp_path, write=False) as txn:
            producer = txn.get_row(metrics.PRODUCERS, "call:call")
        lines = (tmp_path / "logs/events.jsonl").read_text(encoding="utf-8").splitlines()
        row = metrics.read(tmp_path, "worker")["rows"][0]
        return (producer["duration_sec"], producer["dispatched"], row["duration_samples"], row["dispatched"],
                sum(json.loads(line).get("type") == metrics.EVENT for line in lines))

    measured = facts()
    assert measured == (5, True, {"count": 1, "sum_sec": 5}, 1, 1)
    assert usage_accounting.apply_provider_price_receipt(tmp_path, "a", {
        "attempt_id": "a", "provider": "test-provider", "binding": binding, "cost_usd": 0.25,
        "evidence_ref": {"sha256": "test-price"}})["status"] == "applied"
    with store.open_store(tmp_path, write=True) as txn:
        txn.conn.execute("DELETE FROM meta WHERE key=?", (metrics.CURSOR,))
    assert metrics.catch_up(tmp_path) and facts() == measured, "a replay after a lost cursor"
    for reference in (call, listless):
        record_task_execution(task, {"llm_call_refs": [reference]}, drive_root=tmp_path)
        assert facts() == measured, "a re-offer appends nothing and changes no total"
    with store.open_store(tmp_path, write=True) as txn:  # a producer an earlier body enriched without the list
        producer = txn.get_row(metrics.PRODUCERS, "call:call")
        txn.put_row(metrics.PRODUCERS, "call:call", {**producer, "actor": {
            key: value for key, value in producer["actor"].items() if key != "usage_ref"}})
    record_task_execution(task, {"llm_call_refs": [listless]}, drive_root=tmp_path)
    assert facts() == measured


def _cursor_lost(root):
    from ouroboros import store

    with store.open_store(root, write=True) as txn:
        txn.conn.execute("DELETE FROM meta WHERE key=?", (metrics.CURSOR,))
    return metrics.catch_up(root)


def test_an_administrative_close_is_no_duration_before_or_after_the_never_started_proof(tmp_path, monkeypatch):
    """An attempt the abandonment writer closed has no physical duration: the call counts its dispatch and no
    sample, and after the never-started release a re-offer and a replay after a lost cursor still hold none. A
    genuine settle keeps its sample: ``test_a_measured_call_keeps_its_duration_through_a_late_price_receipt_...``."""
    from ouroboros import usage_accounting as ua
    from ouroboros.transport_custody import ProviderNotDispatched, release_pre_dispatch_attempt

    for name, value in (("OUROBOROS_DATA_DIR", tmp_path), ("OUROBOROS_SETTINGS_PATH", tmp_path / "settings.json"),
                        ("TOTAL_BUDGET", 100)):
        monkeypatch.setenv(name, str(value))
    attempt = ua.reserve_attempt(ua.AttemptRequest(model="test/model", provider="openai", reservation_usd=1.25,
                                                   drive_root=tmp_path, task_id="task", root_task_id="task"))
    ua.mark_dispatched(attempt)
    assert ua.terminalize_abandoned_attempt(attempt, reason="owner ended") == "settled"
    task = {"id": "task", "configured_subagent": {"selected_subagent_id": "worker",
        "route": {"kind": "api_model", "target_id": "test/model"}}}
    call = {"llm_call_id": "call", "model": "test/model", "failure_code": "provider_outcome_unknown",
            "ledger_attempt_ids": [attempt.attempt_id], "physical_attempt_id": attempt.attempt_id}
    record_task_execution(task, {"llm_call_refs": [call]}, drive_root=tmp_path)
    maintenance.run_job(tmp_path, "subagent_metrics")
    row = metrics.read(tmp_path, "worker")["rows"][0]
    assert row["dispatched"] == 1 and row["duration_samples"]["count"] == 0
    assert release_pre_dispatch_attempt(attempt, ProviderNotDispatched("engine proves not_started")) == "released"
    record_task_execution(task, {"llm_call_refs": [call]}, drive_root=tmp_path)
    maintenance.run_job(tmp_path, "subagent_metrics")
    assert metrics.read(tmp_path, "worker")["rows"][0]["duration_samples"]["count"] == 0, "a re-offer"
    assert _cursor_lost(tmp_path)
    assert metrics.read(tmp_path, "worker")["rows"][0]["duration_samples"]["count"] == 0, "a replay"


def _producer_facts(root, *names):
    import json
    from ouroboros import store

    with store.open_store(root, write=False) as txn:
        producers = [txn.get_row(metrics.PRODUCERS, "call:" + name) for name in names]
    lines = (root / "logs/events.jsonl").read_text(encoding="utf-8").splitlines()
    row = metrics.read(root, "worker")["rows"][0]
    return ([(producer["terminal"], producer["dispatched"], producer.get("duration_sec")) for producer in producers],
            {key: row[key] for key in ("terminal", "pending", "dispatched", "duration_samples")},
            sum(json.loads(line).get("type") == metrics.EVENT for line in lines))


def test_a_known_later_value_of_a_call_replaces_the_stored_one(tmp_path):
    """A call first seen dispatched, unsettled and not usable is later settled and usable: it moves from pending
    to terminal with its 5 s sample. A sent call the ledger later proves never dispatched learns False over True."""
    task = {"id": "task", "configured_subagent": {"selected_subagent_id": "worker",
        "route": {"kind": "api_model", "target_id": "test/model"}}}
    answered = {"llm_call_id": "answered", "model": "test/model", "response_ref": {"call_id": "response"},
                "usable_solve_response": False, "ledger_attempt_ids": ["a"], "physical_attempt_id": "a"}
    sent = {"llm_call_id": "sent", "model": "test/model", "dispatched": True, "failure_code": "provider_error",
            "ledger_attempt_ids": ["s"], "physical_attempt_id": "s"}
    answered_row = _ledger(tmp_path, "a", [("reserved", "00", {}), ("dispatched", "02", {})])
    sent_row = _ledger(tmp_path, "s", [("reserved", "00", {})])
    record_task_execution(task, {"llm_call_refs": [answered, sent]}, drive_root=tmp_path)
    maintenance.run_job(tmp_path, "subagent_metrics")
    assert _producer_facts(tmp_path, "answered", "sent") == ([(False, True, None), (True, True, None)], {
        "terminal": 1, "pending": 1, "dispatched": 2, "duration_samples": {"count": 0, "sum_sec": 0}}, 2)
    _ledger(tmp_path, "a", [("settled", "07", {})], answered_row)
    _ledger(tmp_path, "s", [("released", "01", {})], sent_row)
    record_task_execution(task, {"llm_call_refs": [{**answered, "usable_solve_response": True}, sent]},
                          drive_root=tmp_path)
    maintenance.run_job(tmp_path, "subagent_metrics")
    assert _producer_facts(tmp_path, "answered", "sent") == ([(True, True, 5), (True, False, None)], {
        "terminal": 2, "pending": 0, "dispatched": 1, "duration_samples": {"count": 1, "sum_sec": 5}}, 4)


def test_a_duration_only_the_fold_measured_survives_a_late_price_receipt_and_a_lost_cursor(tmp_path):
    """The line is published while another writer holds the store, so it carries no duration; the attempt settles
    before the fold, which alone learns the 5 s; a late price receipt and a replay after a lost cursor keep it."""
    import sqlite3
    from ouroboros import store, usage_accounting
    from ouroboros.store_import import ensure_current_store
    from ouroboros.subagent_metric_events import task_execution

    ensure_current_store(tmp_path, with_children=False)
    binding = {"receipt_namespace": "test-provider", "opaque_request": "one"}
    attempt = {"provider": "test-provider", "model": "test/model", "provider_receipt_binding": binding,
               "cost_final": False}
    dispatched = _ledger(tmp_path, "a", [("reserved", "00", attempt), ("dispatched", "02", attempt)])
    task = {"id": "task", "configured_subagent": {"selected_subagent_id": "worker",
        "route": {"kind": "api_model", "target_id": "test/model"}}}
    call = {"llm_call_id": "call", "model": "test/model", "usable_solve_response": True,
            "response_ref": {"call_id": "response"}, "ledger_attempt_ids": ["a"], "physical_attempt_id": "a"}
    holder = sqlite3.connect(store.store_path(tmp_path), isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    try:
        with store.acquisition_budget(0):
            task_execution(tmp_path, task, {"llm_call_refs": [call]})
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    with store.open_store(tmp_path, write=False) as txn:
        assert txn.get_row(metrics.PRODUCERS, "call:call") is None, "the held store took no fold"
    _ledger(tmp_path, "a", [("settled", "07", {**attempt, "cost_usd": 0.6})], dispatched)
    maintenance.run_job(tmp_path, "subagent_metrics")
    measured = _producer_facts(tmp_path, "call")
    assert measured == ([(True, True, 5)], {"terminal": 1, "pending": 0, "dispatched": 1,
                                            "duration_samples": {"count": 1, "sum_sec": 5}}, 1)
    assert usage_accounting.apply_provider_price_receipt(tmp_path, "a", {
        "attempt_id": "a", "provider": "test-provider", "binding": binding, "cost_usd": 0.25,
        "evidence_ref": {"sha256": "test-price"}})["status"] == "applied"
    assert _cursor_lost(tmp_path) and _producer_facts(tmp_path, "call") == measured


@pytest.mark.parametrize("received", [True, False])
def test_real_api_error_producer_separates_received_output_from_usability(wire_env, received):
    from ouroboros import store

    prefix = stream.OUTPUT["content"] if received else []
    client = stream.WireLLM(stream.Wire(*prefix, stream.error_frame(400, "invalid_request")))
    usage = {}
    reply, _ = stream.round_call(client, wire_env, usage, child=False)
    assert reply is None and len(client.sent) == 1
    call = usage["llm_call_refs"][0]
    # The error producer retains positive output evidence, but currently omits
    # the decoder's False. An omitted receipt must remain unknown downstream.
    expected = True if received else None
    assert call.get("model_output_received") is expected and not call.get("usable_solve_response")
    task = {"id": stream.CHILD, "configured_subagent": {"selected_subagent_id": "worker",
        "route": {"kind": "api_model", "target_id": stream.MODEL}}}
    record_task_execution(task, usage, drive_root=wire_env)
    maintenance.run_job(wire_env, "subagent_metrics")
    with store.open_store(wire_env, write=False) as txn:
        producer = txn.get_row(metrics.PRODUCERS, "call:" + call["llm_call_id"])
    assert producer["answer_received"] is expected and producer["usable_solve_response"] is False
    row = metrics.read(wire_env, "worker")["rows"][0]
    assert row["answer_received"] == int(received) and row["no_answer"] == 0


def test_real_call_references_carry_their_own_ledger_attempts(wire_env, sleeps):
    """Both writers of a call reference (the error and the answer) name the attempts their measurement reads."""
    from ouroboros import store

    usage = {}
    stream.round_call(stream.WireLLM(stream.timeout_wire(), stream.ok_wire()), wire_env, usage)
    failed, answered = usage["llm_call_refs"]
    first, second = dict.fromkeys(row["attempt_id"] for row in stream.attempts(wire_env))
    assert (failed["ledger_attempt_ids"], failed["physical_attempt_id"]) == ([first], first)
    assert (answered["ledger_attempt_ids"], answered["physical_attempt_id"]) == ([second], second)
    task = {"id": stream.CHILD, "configured_subagent": {"selected_subagent_id": "worker",
        "route": {"kind": "api_model", "target_id": stream.MODEL}}}
    record_task_execution(task, usage, drive_root=wire_env)
    maintenance.run_job(wire_env, "subagent_metrics")
    with store.open_store(wire_env, write=False) as txn:
        refs = [txn.get_row(metrics.PRODUCERS, "call:" + call["llm_call_id"])["actor"]["usage_ref"] for call in usage["llm_call_refs"]]
    assert refs == [{"ledger_attempt_ids": [attempt], "observed_attempt_id": attempt} for attempt in (first, second)]


@pytest.mark.parametrize("received", [False, None])
def test_api_history_distinguishes_proven_silence_from_absent_receipt(tmp_path, received):
    from ouroboros import store

    task = {"id": "task", "configured_subagent": {"selected_subagent_id": "worker",
        "route": {"kind": "api_model", "target_id": "test/model"}}}
    call = {"llm_call_id": "call", "model": "test/model", "dispatched": True, "failure_code": "provider_error"}
    if received is not None:
        call["model_output_received"] = received
    record_task_execution(task, {"llm_call_refs": [call]}, drive_root=tmp_path)
    with store.open_store(tmp_path, write=False) as txn:
        producer = txn.get_row(metrics.PRODUCERS, "call:call")
    assert producer["answer_received"] is received and producer["usable_solve_response"] is False
    maintenance.run_job(tmp_path, "subagent_metrics")
    row = metrics.read(tmp_path, "worker")["rows"][0]
    assert row["answer_received"] == 0 and row["no_answer"] == int(received is False)


@pytest.mark.parametrize("failure,terminal,interrupted", [
    ("provider_error", True, False), ("provider_outcome_unknown", False, False), ("interrupted", True, True),
])
def test_absent_api_receipt_fact_stays_unknown_through_pending_and_interruption(tmp_path, failure, terminal, interrupted):
    from ouroboros import store

    task = {"id": "task", "configured_subagent": {"selected_subagent_id": "worker",
        "route": {"kind": "api_model", "target_id": "test/model"}}}
    record_task_execution(task, {"llm_call_refs": [{"llm_call_id": "call", "model": "test/model",
        "dispatched": True, "failure_code": failure}]}, drive_root=tmp_path)
    with store.open_store(tmp_path, write=False) as txn:
        producer = txn.get_row(metrics.PRODUCERS, "call:call")
    assert producer["answer_received"] is None and producer["terminal"] is terminal
    maintenance.run_job(tmp_path, "subagent_metrics")
    row = metrics.read(tmp_path, "worker")["rows"][0]
    assert row["answer_received"] == row["no_answer"] == 0
    assert row["pending"] == int(not terminal) and row["interrupted"] == int(interrupted)


@pytest.mark.parametrize("text,usable", [('[]', True), ('malformed answer', False)])
def test_canonical_review_publication_separates_received_and_usable(tmp_path, monkeypatch, text, usable):
    from ouroboros.swarm_receipt import publish

    monkeypatch.setattr("ouroboros.config.DATA_DIR", tmp_path)
    write_task_result(tmp_path, "root", "completed")
    publish(tmp_path, "root")
    before = load_task_result(tmp_path, "root")["swarm_receipt"]
    request = ReviewRequest(surface="result_review", goal="review", task_id="root", policy={"parts": ["result"]})
    slot = ReviewSlot(slot_id="worker", model="test/model", subagent_id="worker")
    actor = ReviewActorRecord(slot_id="worker", model="test/model", status="ok", raw_text=text,
                              operation_id="operation", duration_sec=1)
    finalize_seat_outcome(request, slot, actor)
    ctx = SimpleNamespace(drive_root=tmp_path, budget_drive_root=tmp_path)
    publish_seat_execution(request, slot, actor, ctx)
    maintenance.run_job(tmp_path, "subagent_metrics")
    row = metrics.read(tmp_path, "worker")["rows"][0]
    assert row["answer_received"] == 1
    assert row["usable_verdict"] == int(usable)
    assert load_task_result(tmp_path, "root")["swarm_receipt"]["revision"] > before["revision"]
    publish_seat_execution(request, slot, actor, ctx)
    assert metrics.read(tmp_path, "worker")["rows"][0]["observations"] == 1


@pytest.mark.parametrize("operation", ["", "immutable-operation"])
def test_review_without_a_producer_identity_does_not_invent_one(tmp_path, monkeypatch, operation):
    monkeypatch.setattr("ouroboros.config.DATA_DIR", tmp_path)
    request = ReviewRequest(surface="result_review", goal="review", task_id="task", policy={"parts": ["result"]})
    slot = ReviewSlot(slot_id="worker", model="test/model")
    actor = ReviewActorRecord(slot_id="worker", model="test/model", status="ok", raw_text="[]", operation_id=operation)
    finalize_seat_outcome(request, slot, actor)
    publish_seat_execution(request, slot, actor, SimpleNamespace(drive_root=tmp_path, budget_drive_root=tmp_path))
    assert len(metrics.read(tmp_path, "worker")["rows"]) == int(bool(operation))


def test_session_plan_and_execution_collection_keep_identity_and_nanny_separate(tmp_path):
    from ouroboros.delegate_custody import RunCustody
    from ouroboros.swarm_receipt import publish

    write_task_result(tmp_path, "root", "completed", supervisor_route={"model": "paid/api", "cost_kind": "unknown"})
    publish(tmp_path, "root")
    for mode in ("plan", "execution"):
        custody = RunCustody(task_id="root", run_id=mode, route_id="codex", model="leaf", selected_subagent_id="worker",
                             mode=mode, started_ts="2026-10-22T00:00:00Z")
        record_session_execution(tmp_path, custody, {"summary": {"state": "succeeded", "answer_received": True,
            "startedAt": "2026-10-22T00:00:00Z", "finishedAt": "2026-10-22T00:00:05Z", "durationSec": 5}},
                                 {"model": "served", "profile_id": "subscription-account"})
    maintenance.run_job(tmp_path, "subagent_metrics")
    rows = metrics.read(tmp_path, "worker")["rows"]
    assert {row["purpose"] for row in rows} == {"plan", "execution"}
    assert all(row["nanny_billing"]["fact"]["model"] == "paid/api" for row in rows)
    result = load_task_result(tmp_path, "root")["swarm_receipt"]
    assert {actor["id"] for actor in result["actor_intervals"]} >= {"run:plan", "run:execution"}


def test_review_wait_records_return_but_not_a_false_selected_terminal(tmp_path):
    from ouroboros import store
    from ouroboros.review_pause import receptive_author

    for interrupted in (False, True):
        binding = {"drive_root": tmp_path, "task_id": "root", "selection": {"tasks": ["child"]}}
        try:
            with receptive_author(binding):
                if interrupted:
                    raise ValueError("interrupted fixture")
        except ValueError:
            pass
    with store.open_store(tmp_path, write=False) as txn:
        waits = txn.set_rows(metrics.set_name("swarm_waits", "root"))
    assert {row["woke_by"] for row in waits.values()} == {"whole_panel_returned", "unwound"}
    assert all(row["selection"]["tasks"] == ["child"] for row in waits.values())
