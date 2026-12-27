"""#2136: native run totals reach events, not another charge or a physical request."""

import copy
import json
from types import SimpleNamespace

import pytest

from ouroboros import delegate_custody as custody
from ouroboros.review_session_usage import session_usage_facts
from tests._usage_store_testing import ledger_rows
from tests.test_session_cost_coverage import unknown_cash_reply
from tests._review_session_route_shared import (
    FakeLLM, _agent_request, _agent_slot, _terminal_detail,
    fake_route as fake_route,
    _owned_gateway_uses_each_test_transport as _transport_fixture,
)

_owned_gateway_uses_each_test_transport = _transport_fixture
SPLIT = {"total_tokens": 20488, "cache_read_tokens": 12738, "cache_write_tokens": 7746}


@pytest.fixture(autouse=True)
def _synthetic_root_lineage(tmp_path):
    from ouroboros.task_results import write_task_result
    write_task_result(tmp_path, "root", "running", root_task_id="root")


def events(root):
    path = root / "logs/events.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def terminal(split=SPLIT, state="succeeded"):
    # Legacy axes deliberately disagree with the normalized inclusive total.
    return {"summary": {"state": state, "inputTokens": 4, "cachedInputTokens": 20484,
                        "outputTokens": 142, "inputTokenUsage": copy.deepcopy(split),
                        "spendUsd": 0.0}, "lastSeq": 3}


def entry(root, run_id="run-input", source="delegated_subagent"):
    return custody.RunCustody(run_id=run_id, task_id="task", root_task_id="root",
                              parent_task_id="parent", route_id="claude", source=source,
                              ledger_root=str(root))


def collect(root, run=None, detail=None):
    from ouroboros.delegate_collection import record_terminal_money
    run = run or entry(root)
    return run, record_terminal_money(root, run, detail or terminal())


def persist_review(root, usage, model="last-observed-model"):
    from ouroboros.tools.review_helpers import emit_review_usage
    from supervisor.events_budget import _handle_llm_usage
    ctx = SimpleNamespace(task_id="review", pending_events=[])
    emit_review_usage(ctx, model=model, usage=usage, source="scope_review")
    host = SimpleNamespace(DRIVE_ROOT=root)
    for row in ctx.pending_events:
        _handle_llm_usage(row, host)
    return events(root)[-1]


def test_ordinary_collection_emits_run_split_once_without_repricing(tmp_path, monkeypatch):
    from ouroboros.gateways import claudexor
    observed = {"attempt_id": "a2", "harness_id": "claude", "model": "final-model", "profile_id": "last-account"}
    monkeypatch.setattr(claudexor, "final_attempt_facts", lambda *_: observed)
    run, settled = collect(tmp_path)
    assert settled["ledger_recorded"] and settled["settled"]
    usage = [row for row in events(tmp_path) if row["type"] == "llm_usage"]
    assert len(usage) == 1
    row = usage[0]
    assert row["input_token_usage"] == SPLIT
    assert row["claudexor"]["run_id"] == run.run_id
    assert row["claudexor"]["usage_scope"] == "run"
    assert row["claudexor"]["observed_attempt"] == observed
    assert row["model"] == ""  # run totals are not the final account/model's own request
    assert row["task_id"] == "task" and row["root_task_id"] == "root"
    assert row["parent_task_id"] == "parent"
    assert row["accounting_authority"] == "physical_attempt_ledger"
    before = ledger_rows(tmp_path)
    collect(tmp_path, run)
    # A fresh collector after a crash can repeat telemetry; it cannot rewrite money.
    collect(tmp_path, entry(tmp_path))
    assert ledger_rows(tmp_path) == before and len(before) == 1
    assert before[0]["input_token_usage"] == SPLIT
    # The ledger's input axes are the split (a direct call's meaning); the event keeps the harness's own.
    assert (before[0]["prompt_tokens"], before[0]["cached_tokens"], before[0]["cache_write_tokens"]) == (20488, 12738, 7746)
    assert before[0]["harness_tokens"] == {"prompt_tokens": 4, "cached_tokens": 20484}
    assert (row["prompt_tokens"], row["cached_tokens"]) == (4, 20484)
    assert before[0]["cost_usd"] == 0.0
    assert {row["ledger_attempt_ids"][0] for row in events(tmp_path) if row["type"] == "llm_usage"} == {before[0]["attempt_id"]}


@pytest.mark.parametrize("split", [SPLIT, dict.fromkeys(SPLIT), {**SPLIT, "cache_write_tokens": None}])
def test_review_split_survives_both_emit_and_persistence_filters(tmp_path, split):
    facts = session_usage_facts("run-review", requested_route="claude", summary=terminal(split)["summary"])
    assert facts["input_token_usage"] == split
    row = persist_review(tmp_path, facts)
    assert row["input_token_usage"] == split
    assert row["model"] == "" and row["claudexor"]["usage_scope"] == "run"
    assert row["prompt_tokens"] == 4 and row["cached_tokens"] == 20484
    assert row["record_contract_version"] == 2


@pytest.mark.parametrize("split", [None, {**SPLIT, "cache_read_tokens": True}, {**SPLIT, "total_tokens": "20488"}])
def test_invalid_split_is_not_repaired_or_derived_from_legacy(tmp_path, split):
    facts = session_usage_facts("run-review", summary=terminal(split)["summary"])
    assert "input_token_usage" not in facts
    row = persist_review(tmp_path, {**facts, "input_token_usage": split})
    assert "input_token_usage" not in row
    collect(tmp_path, detail=terminal(split))
    ordinary = [row for row in events(tmp_path) if row["type"] == "llm_usage" and row["category"] != "review"]
    assert not ordinary  # the existing custody event already discloses the unknown session
    assert "input_token_usage" not in ledger_rows(tmp_path)[0]


def test_supervisor_validates_its_direct_usage_input(tmp_path):
    from supervisor.events_budget import _handle_llm_usage
    host = SimpleNamespace(DRIVE_ROOT=tmp_path)
    _handle_llm_usage({"type": "llm_usage", "usage": {"input_token_usage": {"total_tokens": 3}}}, host)
    assert "input_token_usage" not in events(tmp_path)[0]


def test_no_new_ordinary_event_for_review_owned_or_unstarted_or_live_run(tmp_path):
    collect(tmp_path, entry(tmp_path, source="review_substrate"))
    assert not [row for row in events(tmp_path) if row["type"] == "llm_usage"]
    with pytest.raises(ValueError, match="live execution"):
        collect(tmp_path, entry(tmp_path, "run-live"), terminal(state="running"))
    assert len(ledger_rows(tmp_path)) == 1


def test_failed_but_started_run_still_emits_disclosed_split(tmp_path):
    run, result = collect(tmp_path, detail=terminal(state="failed"))
    assert result["settled"]
    assert next(row for row in events(tmp_path) if row["type"] == "llm_usage")["input_token_usage"] == SPLIT


def test_event_failure_never_repeats_money_or_blocks_settlement(tmp_path, monkeypatch, caplog):
    import ouroboros.utils as utils
    original = utils.append_jsonl
    def fail_usage(path, row, *args, **kwargs):
        if row.get("type") == "llm_usage":
            raise OSError("event write unavailable")
        return original(path, row, *args, **kwargs)
    monkeypatch.setattr(utils, "append_jsonl", fail_usage)
    run, result = collect(tmp_path)
    assert result["settled"] and result["ledger_recorded"]
    before = ledger_rows(tmp_path)
    collect(tmp_path, run)
    assert ledger_rows(tmp_path) == before
    assert "usage event" in caplog.text


def test_ledger_failure_never_emits_usage_or_claims_settled(tmp_path, monkeypatch):
    from ouroboros import usage_accounting
    def fail(*args, **kwargs):
        raise OSError("ledger unavailable")
    monkeypatch.setattr(usage_accounting, "record_subscription_session", fail)
    _, result = collect(tmp_path)
    assert not result["ledger_recorded"] and not result["settled"]
    assert not [row for row in events(tmp_path) if row["type"] == "llm_usage"]


def test_real_review_route_keeps_session_extraction_and_collection_separate(tmp_path, monkeypatch, fake_route):
    from ouroboros import delegate_custody_usage
    from ouroboros.review_substrate import run_review_request
    from supervisor.events_budget import _handle_llm_usage
    monkeypatch.setattr(delegate_custody_usage, "_EMITTED_SESSION_USAGE", {})
    fake_route.detail = _terminal_detail("The review is complete; I found no problems.")
    fake_route.detail["summary"].update(terminal()["summary"])
    ctx = SimpleNamespace(task_id="t-agent", pending_events=[])
    llm = FakeLLM()
    result = run_review_request(_agent_request(), slots=[_agent_slot()], drive_root=tmp_path,
                                llm=llm, usage_ctx=ctx)
    rows = [row for row in ctx.pending_events if row["type"] == "llm_usage"]
    assert len(rows) == 1 and len(llm.calls) == 1
    for row in rows:
        _handle_llm_usage(row, SimpleNamespace(DRIVE_ROOT=tmp_path))
    session_rows = [row for row in events(tmp_path) if row["type"] == "llm_usage"]
    assert len(session_rows) == 1  # custody must NOT emit the same reviewer again
    assert session_rows[0]["input_token_usage"] == SPLIT
    assert session_rows[0]["model"] == ""
    assert session_rows[0]["claudexor"]["observed_attempt"]["model"] == "fake-small"
    assert result.actors[0]["usage"]["extraction"]["prompt_tokens"] == 5
    assert result.actors[0]["usage"]["input_token_usage"] == SPLIT


def test_review_chain_observation_is_per_run_not_final_chain_sum(tmp_path, monkeypatch):
    from ouroboros import delegate_custody_usage as dcu
    from ouroboros.review_session_usage import session_usage_chain
    monkeypatch.setattr(dcu, "_EMITTED_SESSION_USAGE", {})
    first_detail, final_detail = terminal(), terminal({**SPLIT, "total_tokens": None})
    first, final = first_detail["summary"], final_detail["summary"]
    route = {"requested_route": "claude", "observed_attempt": None, "attempt_execution": None}
    first_usage = session_usage_chain("run-first", **route, summary=first, previous=[])
    chain = session_usage_chain("run-final", **route, summary=final, previous=[first_usage])
    assert chain["prompt_tokens"] == 8
    assert "input_token_usage" not in chain and "usage_scope" not in chain["claudexor"]
    rows = []
    dcu.observe_session_usage(rows.append, chain)
    assert [row["claudexor"]["run_id"] for row in rows] == ["run-first", "run-final"]
    assert [row["input_token_usage"] for row in rows] == [SPLIT, final["inputTokenUsage"]]
    for row in rows:
        persist_review(tmp_path, row)
    assert [row["input_token_usage"] for row in events(tmp_path)] == [SPLIT, final["inputTokenUsage"]]
    dcu.observe_session_usage(rows.append, chain)
    assert len(rows) == 2  # repeated extraction/collection never re-emits a native run


@pytest.mark.parametrize(("final_failed", "price", "subtotal", "final", "partial", "estimated"), [
    (False, "exact", 3.0, True, False, False),
    (True, "exact", 3.0, True, False, False),
    (True, "unknown", 1.0, False, True, False),
    (True, "credit-unknown", 1.0, False, True, False),
    (True, "partial", 3.0, False, True, False),
    (True, "estimated", 3.0, False, False, True),
    (True, "interrupted", 1.0, False, True, False),
])
def test_actual_review_continuations_emit_each_run_once(tmp_path, monkeypatch, fake_route, final_failed,
                                                       price, subtotal, final, partial, estimated):
    """The successor an older host recorded for a stopped seat, rejoined by the seat's slot executor with its
    retained pending token: each run of that chain reaches events once, with its own split."""
    from ouroboros import delegate_custody_usage as dcu
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.review_execution import AgentSessionReviewExecutor, ReviewAssignment
    from ouroboros.review_records import reported_review_cost
    from ouroboros.usage_accounting import UsageScope, usage_scope
    from tests.test_review_session_continuation import _engine, accept_legacy_successor, record_legacy_successor
    from tests._review_session_route_shared import FakeGateway
    monkeypatch.setattr(dcu, "_EMITTED_SESSION_USAGE", {})
    posts = _engine(monkeypatch, stops=2 if final_failed else 1)
    get_run = FakeGateway.get_run
    unknown_prices = {"unknown", "credit-unknown", "interrupted"}
    admission = {"client": "ouroboros-" + "a" * 32, "harnessId": "codex", "profileId": "account-a", "payerId": "payer-a"}
    splits = {"run-1": SPLIT, "run-2": {**SPLIT, "cache_write_tokens": None}}
    def detail(self, run_id, **kwargs):
        result = get_run(self, run_id, **kwargs)
        result["summary"].update(inputTokenUsage=splits[run_id], inputTokens=4,
                                  outputTokens=142, cachedInputTokens=20484)
        if run_id == "run-2":
            if final_failed:
                result["primaryOutput"]["text"] = "SUCCESSOR PARTIAL REVIEW NOTES"
            if price == "unknown":
                result["summary"].pop("spendUsd")
                result["attemptExecution"] = [{"processingCostBasis": {"kind": "cash"}}]
            elif price == "credit-unknown":
                # The engine selected a credit payer but has not got a bill; accumulator zero is not measured cash.
                result["summary"].update(spendUsd=0)
                result["attemptExecution"] = [{"creditAdmissions": [admission],
                                               "usageCost": {"cashUsd": 0, "cashKnowledge": "unknown"}}]
            elif price == "partial":
                result["attemptExecution"] = [{"usageCost": {"cashUsd": 2.0, "cashKnowledge": "exact"}}, {}]
            elif price == "estimated":
                result["summary"]["spendEstimated"] = True
            elif price == "interrupted":  # the engine stopped before settling: cash unknown, no attempts
                stopped = unknown_cash_reply()
                result["summary"].update(stopped["summary"])
                result["budget"] = stopped["budget"]
        return result
    monkeypatch.setattr(FakeGateway, "get_run", detail)

    def seat():
        return AgentSessionReviewExecutor(ReviewAssignment(
            _agent_request(session_root=str(tmp_path), task_id="t-review", retry_key="split-chain"), _agent_slot(),
            custody_root=tmp_path, call_id="split-chain"), llm=FakeLLM())
    checkpoints, usage = [], []
    with usage_scope(UsageScope(task_id="t-review", root_task_id="root", category="review",
                                source="review_substrate", review_slot_id="scope_slot_1")):
        first = seat()
        first.set_pending_invocation_checkpoint(checkpoints.append)
        with pytest.raises(ClaudexorUnavailable):
            first.execute()  # run-1 stopped; its successor is the older host's record below
        token = record_legacy_successor(tmp_path, checkpoints[0])
        accept_legacy_successor(monkeypatch, tmp_path, token)
        monkeypatch.setattr(dcu, "_EMITTED_SESSION_USAGE", {})  # process-local, like custody's cache
        executor = seat()
        executor.restore_custody({"pending_invocation_id": checkpoints[0]})
        executor.usage_observer = usage.append
        if final_failed:
            with pytest.raises(ClaudexorUnavailable) as failure:
                executor.execute()
            facts = executor.failure_custody()
            assert failure.value.review_partial_output == "SUCCESSOR PARTIAL REVIEW NOTES"
            chain = failure.value.delegated_usage
        else:
            result = executor.execute()
            chain = facts = result.usage
            assert result.message["delegated_run_id"] == "run-2" and result.message["session_transcript"] == "[]"
    assert facts["delegated_run_id"] == "run-2"  # the stopped predecessor is not the current execution
    assert (facts["cost_disclosed_usd"], facts["cost_final"], facts["cost_partial"], facts["cost_estimated"]) == (
        subtotal, final, partial, estimated)
    assert facts["claudexor"]["run_id"] == "run-2"
    assert bool(facts.get("credit_selection_observed")) is (price == "credit-unknown")
    assert reported_review_cost(facts) == (subtotal if final else None)
    assert [(request, key) for request, key in posts if "continueFrom" in request] == [({"continueFrom": "run-1"}, token)]
    assert FakeGateway.lookup_requests == [({"continueFrom": "run-1"}, token)]
    assert [row["claudexor"]["run_id"] for row in usage] == ["run-1", "run-2"]
    assert [row["input_token_usage"] for row in usage] == list(splits.values())
    successor_cash = None if price in unknown_prices else 2.0
    assert [row["cost_disclosed_usd"] for row in usage] == [1.0, successor_cash]
    for row in usage:
        persist_review(tmp_path, row)
    assert len([row for row in events(tmp_path) if row["type"] == "llm_usage"]) == 2
    booked = {row["run_id"]: row for row in ledger_rows(tmp_path) if row["kind"] == "subscription_session"}
    assert booked.keys() == {"run-1", "run-2"}
    assert (booked["run-1"]["cost_usd"], booked["run-1"]["cost_final"]) == (1.0, True)
    assert (booked["run-2"]["cost_usd"], booked["run-2"]["cost_final"]) == (successor_cash, price == "exact")
    if price == "credit-unknown":
        assert booked["run-2"]["attempt_execution"][0]["creditAdmissions"] == [admission]
    assert (chain["prompt_tokens"], chain["cached_tokens"], chain["completion_tokens"]) == (8, 40968, 284)
    assert "input_token_usage" not in chain and "usage_scope" not in chain["claudexor"]
    assert chain["claudexor"]["run_id"] == "run-2"
    assert chain["cost_disclosed_usd"] == subtotal
    assert chain["cost"] == (subtotal if final else None)
    assert [row["cost"] for row in usage] == [1, 2 if price == "exact" else None]
