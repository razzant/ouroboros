"""Native context facts describe observations without granting size-veto authority."""

import copy
import dataclasses
import hashlib
import json

import pytest

from ouroboros import review_native_episode as native
from ouroboros.artifacts import read_actor_source_bytes
from ouroboros.context_compaction import context_reclaim_transcript_sha256
from ouroboros.reviewer_window import ReviewerWindow
from tests.test_native_multiwindow_review import _source
from tests.test_native_tool_round_executor import _assignment, _ScriptedLLM, _tool_call, _VERDICT


def _text(content):
    return content if isinstance(content, str) else "".join(
        block.get("text", "") for block in content if isinstance(block, dict))


def _tool_result(call, call_id):
    return next(message["content"] for message in call["messages"]
                if message.get("tool_call_id") == call_id)


def _executor(tmp_path, llm, *, task="Review the exact source.", sources=True, model=""):
    repo = tmp_path / "subject"
    repo.mkdir(exist_ok=True)
    source = repo / "source.txt"
    if not source.exists():
        source.write_text("first source fact\nlast source fact\n", encoding="utf-8")
    assignment = dataclasses.replace(_assignment(repo, llm, session_task=task), custody_root=tmp_path / "custody")
    if model:
        assignment = dataclasses.replace(assignment, slot=dataclasses.replace(assignment.slot, model=model))
    assignment.request.policy["native_required_sources"] = [_source(source)] if sources else []
    return native.NativeToolRoundReviewExecutor(assignment, llm=llm)


class UsageReviewer(_ScriptedLLM):
    def __init__(self, script, usage):
        super().__init__(script)
        self.usage = iter(usage)

    def chat(self, **kwargs):
        self.calls.append({**kwargs, "messages": copy.deepcopy(kwargs["messages"])})
        entry = self.script.pop(0)
        return (entry(kwargs) if callable(entry) else entry), next(self.usage)


@pytest.mark.parametrize(("terminal", "credit_at", "kind"), [
    ("answer", "earlier", "unknown"), ("error", "last", "unknown"),
    ("answer", "neither", "subscription"),
], ids=["earlier-credit", "failed-credit", "included-only"])
def test_native_episode_does_not_lose_unpriced_credit_selections(tmp_path, monkeypatch, terminal, credit_at, kind):
    from types import SimpleNamespace

    from ouroboros import capability_evidence as ce, delegate_custody_usage, reviewer_slot_config
    from ouroboros.review_records import ReviewActorRecord

    model = "claudexor::codex=raw-reviewer"
    # Building the episode imports tool modules. Stub the late-bound evidence read, not
    # the resolver that the retrieving-brief module can capture at import time.
    monkeypatch.setattr(ce, "probe", lambda _root, **route: ce.CapabilityEvidence(
        872_000, ce.STATUS_CONFIRMED, ce.SOURCE_PROVIDER_METADATA, ce.route_fingerprint(**{
            key: route[key] for key in ("provider", "base_url", "model", "options")}),
        model=route["model"], provider=route["provider"], ts=ce.utc_now_iso()))
    credit = {"credit_admissions": [{"client": "ouroboros", "harnessId": "codex", "profileId": "fixture", "payerId": "credits"}],
              "credit_operation_id": "model-operation"}
    rows = {key: {"state": "settled", "model": model, "provider": "claudexor", "cost_final": False,
                  **(credit if key == credit_at else {})} for key in ("earlier", "last")}
    monkeypatch.setattr(delegate_custody_usage, "_review_attempt_rows", lambda ids: {key: rows[key] for key in ids})

    def fail(_kwargs):
        err = RuntimeError("Failed after physical dispatch")
        err.physical_attempt_capture = SimpleNamespace(attempt_id="last", state="settled", model=model, provider="claudexor")
        raise err

    llm = UsageReviewer([
        {"tool_calls": [_tool_call("read_file", {"path": "source.txt"}, "read")]},
        {"content": _VERDICT} if terminal == "answer" else fail,
    ], [{"provider": "claudexor", "ledger_attempt_ids": [key]} for key in ("earlier", "last")])
    executor = _executor(tmp_path, llm, model=model)
    slot = executor.assignment.slot
    if terminal == "error":
        with pytest.raises(RuntimeError, match="Failed after physical dispatch"):
            executor.execute()
        facts = executor.failure_custody()
    else:
        facts = executor.execute().usage

    assert facts["cost"] is None and facts["cost_partial"] is (credit_at != "neither") and len(llm.calls) == 2
    actor = ReviewActorRecord(slot.slot_id, model, "ok" if terminal == "answer" else "error", usage=facts)
    recorded = reviewer_slot_config.reviewer_slot_execution_rows("commit_gate", [actor], {slot.slot_id: slot})
    assert (recorded[slot.slot_id]["cost_kind"], recorded[slot.slot_id]["cost_usd"]) == (kind, None)


@pytest.mark.parametrize(("earlier", "last", "expected"), [
    ("included", "charged", "measured"), ("charged", "included", "measured"),
    ("unpriced-credit", "charged", "unknown"), ("open", "charged", "unknown"),
    ("abandoned", "charged", "unknown"), ("unread", "charged", "unknown"),
], ids=["included-then-credit", "credit-then-included", "unpriced-credit", "open", "abandoned", "unread"])
def test_native_episode_cash_fold_agrees_with_addressed_ledger(tmp_path, monkeypatch, earlier, last, expected):
    from ouroboros import review_ledger, reviewer_slot_config, usage_accounting as ua, usage_store
    from ouroboros.review_records import ReviewActorRecord, reported_review_cost
    from ouroboros.review_session_usage import review_wave_cost, seat_operation_cost

    model = "claudexor::codex=raw-reviewer"
    monkeypatch.setattr("ouroboros.reviewer_window.resolve_reviewer_window", lambda *a, **k: ReviewerWindow(model=model))
    admissions = [{"client": "ouroboros", "harnessId": "codex", "profileId": "fixture", "payerId": "credits"}]
    ledger_root = tmp_path / "ledger"
    round_usage = [{"provider": "claudexor"}, {"provider": "claudexor"}]
    llm = UsageReviewer([
        {"tool_calls": [_tool_call("read_file", {"path": "source.txt"}, "read")]}, {"content": _VERDICT},
    ], round_usage)
    executor = _executor(tmp_path, llm, model=model)
    slot = executor.assignment.slot
    request = ua.AttemptRequest(model=model, provider="claudexor", force_unknown_reservation=True,
                                provider_reported_cost_only=True, allow_live_fetch=False)
    scope = ua.UsageScope(drive_root=ledger_root, non_task_operation=True, global_limit_usd=10,
                          category="review", review_wave_id="wave", review_slot_id=slot.slot_id)
    # The display reader consumes current attempt rows, not a legacy journal of terminal-only records.
    with ua.usage_scope(scope):
        for usage, mode in zip(round_usage, (earlier, last)):
            if mode == "unread":
                usage["ledger_attempt_ids"] = ["missing-attempt"]
                continue
            attempt = ua.reserve_attempt(request)
            usage["ledger_attempt_ids"] = [attempt.attempt_id]
            ua.mark_dispatched(attempt)
            if mode == "open":
                ua.mark_unresolved(attempt, "fixture_missing_reply")
            elif mode == "abandoned":
                ua.terminalize_abandoned_attempt(attempt, reason="fixture_owner_ended")
            else:
                credit = ({"credit_admissions": admissions, "credit_operation_id": f"op-{attempt.attempt_id}"}
                          if mode in {"charged", "unpriced-credit"} else {})
                ua.settle_attempt(attempt, credit, cost_usd=.37 if mode == "charged" else None,
                                  cost_final=mode == "charged")
        facts = executor.execute().usage
    with usage_store.read(ledger_root) as txn:
        priced, = txn.review_seat_costs("category=?", ("review",), limit=1)
        if earlier == "unread":
            assert txn.attempt("missing-attempt") is None
    assert (priced["wave_id"], priced["row_id"]) == ("wave", slot.slot_id)
    assert priced["usd"] == .37
    # A store aggregate cannot see the referenced id missing from that store. The actor can.
    assert bool(priced["priced"]) is (expected == "measured" or earlier == "unread")
    assert facts["ledger_attempt_ids"] == [usage["ledger_attempt_ids"][0] for usage in round_usage]
    assert facts["credit_selection_observed"] is True and facts["cost"] == .37
    assert facts["cost_final"] is (expected == "measured")
    assert facts["cost_partial"] is (expected == "unknown")
    actor = ReviewActorRecord(slot.slot_id, model, "ok", usage=facts)
    price = .37 if expected == "measured" else None
    execution = reviewer_slot_config.reviewer_slot_execution_rows("commit_gate", [actor], {slot.slot_id: slot})[slot.slot_id]
    assert (execution["cost_kind"], execution["cost_usd"]) == (expected, price)
    seat, = review_ledger.build_rows({"triad_raw": [{"slot_id": slot.slot_id, "model_id": model, "status": "responded",
                                                    "cost_usd": reported_review_cost(actor.usage), "usage": facts}], "structured": {"rows": [{
        "slot_id": slot.slot_id, "model": model, "route": "api_chat"}]}, "slot_executions": {slot.slot_id: execution}})
    assert (seat["cost_kind"], seat["cost_usd"]) == (expected, price)
    assert review_wave_cost([seat], [seat_operation_cost(seat)])["usd"] == price


@pytest.mark.parametrize("prior", [False, True], ids=["refused-first-round", "refused-after-paid-round"])
def test_native_raw_review_create_veto_does_not_emit_or_stamp_an_unsent_round(tmp_path, monkeypatch, prior):
    from ouroboros import credit_admission_evidence as credit, usage_accounting as ua
    from ouroboros.physical_attempt_context import defer_api_review_paid_stamp
    from ouroboros.review_custody import _ReviewAttemptHistory, _review_exception_projection, finalize_review_actor, retryable_review_exception
    from ouroboros.review_dispatch import ReviewPaidStamp
    from ouroboros.review_execution_projection import api_review_dispatch_evidence
    from ouroboros.review_records import ReviewActorRecord
    from ouroboros.store import StoreBusy
    from ouroboros.transport_custody import ProviderNotDispatched
    from tests._usage_store_testing import ledger_rows, request

    model = "claudexor::codex=raw-reviewer"
    monkeypatch.setattr("ouroboros.reviewer_window.resolve_reviewer_window", lambda *a, **k: ReviewerWindow(model=model))
    ledger_root = tmp_path / "ledger"
    refusal = ProviderNotDispatched("Host veto before create")
    refusal.code = "credit_dispatch_not_admitted"
    physical = request(ledger_root, model=model, provider="claudexor", reservation_usd=None,
                       force_unknown_reservation=True, provider_reported_cost_only=True, allow_live_fetch=False)
    transition = ua._transition
    blocked, observed, stamps = [], [], []

    def busy_release(reservation, state, **fields):
        if state == "released" and reservation.attempt_id in blocked:
            raise StoreBusy("synthetic contention releasing the vetoed reservation", reason="contention")
        return transition(reservation, state, **fields)

    monkeypatch.setattr(ua, "_transition", busy_release)

    def refuse(_kwargs):
        def prepare(reservation):
            blocked.append(reservation.attempt_id)
            setattr(refusal, credit.HOST_REFUSAL, reservation.attempt_id)

        def before_create():
            raise refusal

        with defer_api_review_paid_stamp(True):
            return ua.execute_physical_attempt(physical, before_create, before_dispatch=prepare)

    first = ua.reserve_attempt(physical) if prior else None
    if first:
        ua.mark_dispatched(first)
        ua.settle_attempt(first, cost_usd=.37, cost_final=True)
    llm = UsageReviewer([
        *([{"tool_calls": [_tool_call("read_file", {"path": "source.txt"}, "read")]}] if first else []), refuse,
    ], [{"provider": "claudexor", "ledger_attempt_ids": [first.attempt_id]}] if first else [])
    executor = _executor(tmp_path, llm, model=model)
    executor.assignment = dataclasses.replace(executor.assignment, dispatch_stamp=ReviewPaidStamp(
        lambda: stamps.append("stamped"), fail_closed=True))
    executor.usage_observer = observed.append
    with ua.usage_scope(ua.UsageScope(drive_root=ledger_root, non_task_operation=True)):
        with pytest.raises(ProviderNotDispatched) as caught:
            executor.execute()
    assert caught.value is refusal
    aid, = blocked
    row = next(row for row in ledger_rows(ledger_root) if row["attempt_id"] == aid)
    assert row["state"] == "unresolved" and credit.host_refused_create(row, aid)
    assert not stamps and len(llm.calls) == 1 + prior
    assert [e["ledger_attempt_ids"] for e in observed] == ([[first.attempt_id]] if first else [])
    facts = executor.failure_custody()
    assert facts["native_rounds"] == int(prior)
    assert facts["ledger_attempt_ids"] == ([first.attempt_id] if first else []) + [aid]
    assert facts["cost"] == (.37 if first else None) and facts["cost_final"] is prior
    history = _ReviewAttemptHistory()
    history.observe(refusal)
    assert not retryable_review_exception(refusal, None, history)
    usage, _, status, state, code = _review_exception_projection(refusal, facts, history, {})
    actor = ReviewActorRecord(executor.assignment.slot.slot_id, model, "error", usage=usage, http_status=status,
                              operation_state=state, failure_code=code)
    finalize_review_actor(actor, operation_id="review-fixture")
    assert actor.operation_state == "settled" and actor.failure_code == "credit_dispatch_not_admitted"
    assert api_review_dispatch_evidence(actor.usage, operation_state=actor.operation_state) is prior
    if first:
        assert actor.usage["physical_attempt_state"] == "settled"


@pytest.mark.parametrize("surface", ["multi_model_review", "deep_self_review"])
def test_large_initial_assignment_and_continuation_reach_transport(tmp_path, monkeypatch, surface):
    """Initial layout hints and every historical cap value leave dispatch intact."""
    monkeypatch.setenv("OUROBOROS_REVIEW_NATIVE_MAX_TRANSCRIPT_CHARS", "50000")
    task = 'Review all of these exact premises: "quoted" \\ line\n' * 20_000
    assert len(task) > 900_000
    answer = _VERDICT
    llm = _ScriptedLLM([
        {"tool_calls": [_tool_call("read_file", {"path": "source.txt"}, "read")]},
        {"content": answer},
    ])
    executor = _executor(tmp_path, llm, task=task)
    executor.assignment.request.surface = surface
    result = executor.execute()
    assert result.raw_text == answer and len(llm.calls) == 2
    assert all(native._wire_size(call["messages"], call["tools"]) > 900_000 for call in llm.calls)
    initial = llm.calls[0]["messages"][:2]
    assert task in _text(initial[1]["content"])
    assert all(call["messages"][:2] == initial for call in llm.calls)
    assert result.usage["native_read_coverage"]["status"] == "complete"
    assert "last source fact" in _tool_result(llm.calls[1], "read")
    assert [m["role"] for m in llm.calls[1]["messages"]].count("user") == 1
    assert "[EPISODE_BUDGET]" not in str(llm.calls)
    assert "native_transcript_bound" not in result.usage
    assert "native_transcript_refused_chars" not in result.usage
    assert not any(key.startswith("native_landing_") for key in result.usage)


def test_large_batch_delivers_every_read_past_the_old_transcript_limit(tmp_path, monkeypatch):
    """The shared transcript has no result-room quota; each bounded page is delivered."""
    monkeypatch.setenv("OUROBOROS_REVIEW_NATIVE_MAX_TRANSCRIPT_CHARS", "50000")
    llm = _ScriptedLLM([
        {"tool_calls": [_tool_call("read_file", {"path": "source.txt"}, f"read-{i}") for i in range(12)]},
        {"content": _VERDICT},
    ])
    executor = _executor(tmp_path, llm)
    source = tmp_path / "subject" / "source.txt"
    body = 'source "quote" \\ payload ' * 3_000 + "EXACT_TAIL\n"
    source.write_text(body, encoding="utf-8")
    executor.assignment.request.policy["native_required_sources"] = [_source(source)]
    result = executor.execute()
    assert result.raw_text == _VERDICT and len(llm.calls) == 2
    assert native._wire_size(llm.calls[1]["messages"], llm.calls[1]["tools"]) > 900_000
    results = [m for m in llm.calls[1]["messages"] if m.get("role") == "tool"]
    assert len(results) == 12
    assert all(body in result["content"] for result in results)
    assert all("RESULT WITHHELD" not in result["content"] for result in results)
    receipts = result.usage["native_tool_receipts"]
    assert len(receipts) == 12 and all(r["outcome"] == "executed" and r["delivered"] for r in receipts)
    assert result.usage["native_read_coverage"]["status"] == "complete"


def test_large_read_stays_a_source_preserving_page_with_explicit_continuation(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_REVIEW_NATIVE_MAX_TRANSCRIPT_CHARS", "50000")
    llm = _ScriptedLLM([
        {"tool_calls": [_tool_call("read_file", {"path": "source.txt"}, "read")]},
        {"content": _VERDICT},
    ])
    executor = _executor(tmp_path, llm)
    source = tmp_path / "subject" / "source.txt"
    body = "prefix " * 40_000 + "EXACT_UNREAD_TAIL\n"
    source.write_text(body, encoding="utf-8")
    executor.assignment.request.policy["native_required_sources"] = [_source(source)]
    result = executor.execute()
    visible = _tool_result(llm.calls[1], "read")
    assert 50_000 < len(visible) <= native._EPISODE_TOOL_RESULT_CHAR_CAP
    assert "RESULT TRUNCATED" in visible and "start_char" in visible
    assert "EXACT_UNREAD_TAIL" not in visible
    receipt = result.usage["native_tool_receipts"][0]
    assert receipt["outcome"] == "executed" and receipt["delivered"]
    assert result.usage["native_read_coverage"]["status"] == "incomplete"
    assert source.read_text(encoding="utf-8") == body


def test_initial_cache_marker_covers_complete_assignment_and_stays_fixed(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_PROMPT_CACHE_TTL", "5m")
    llm = _ScriptedLLM([
        {"tool_calls": [_tool_call("read_file", {"path": "source.txt"}, "read")]},
        {"tool_calls": [_tool_call("compact_context", {"inspect": True}, "inspect")]},
        {"content": _VERDICT},
    ])
    executor = _executor(tmp_path, llm)
    executor.execute()
    prefix = llm.calls[0]["messages"][:2]
    assignment = prefix[1]["content"]
    assert isinstance(assignment, list)
    marked = [block for block in assignment if block.get("cache_control")]
    assert len(marked) == 1 and marked[0]["cache_control"] == {"type": "ephemeral", "ttl": "5m"}
    manifest, _ = json.JSONDecoder().raw_decode(_text(assignment).split("Required source manifest: ", 1)[1])
    raw = read_actor_source_bytes(executor.assignment.custody_root, "t-native", manifest)
    assert hashlib.sha256(raw).hexdigest() == manifest["sha256"]
    assert json.loads(raw) == executor.assignment.request.policy["native_required_sources"]
    assert executor.episode_prompt in _text(assignment)
    for call in llm.calls:
        assert call["messages"][:2] == prefix
        markers = [block for message in call["messages"] if isinstance(message.get("content"), list)
                   for block in message["content"] if isinstance(block, dict) and block.get("cache_control")]
        assert markers == marked
        assert all(not any(key.startswith("_") for key in block) for block in assignment)


def test_inspect_reports_previous_request_not_accumulated_or_cache_added_input(tmp_path, monkeypatch):
    from ouroboros import reviewer_window

    window = ReviewerWindow(200_000, "asserted", True, "2026-10-01T00:00:00Z",
                            "openai/fake-reviewer", asserted_window_tokens=210_000)
    monkeypatch.setattr(reviewer_window, "resolve_reviewer_window", lambda *a, **k: window)
    usage = [
        {"prompt_tokens": 300, "cached_tokens": 250, "resolved_model": "observed-first", "provider": "openrouter", "ledger_attempt_ids": ["first"]},
        {"prompt_tokens": 800, "cached_tokens": 700, "resolved_model": "observed-second", "provider": "openrouter", "ledger_attempt_ids": ["second"]},
        {"cost": 0.0},
    ]
    llm = UsageReviewer([
        {"tool_calls": [_tool_call("read_file", {"path": "source.txt"}, "read")]},
        {"tool_calls": [_tool_call("compact_context", {"inspect": True}, "inspect")]},
        {"content": _VERDICT},
    ], usage)
    executor = _executor(tmp_path, llm)
    result = executor.execute()
    inspected = json.loads(_tool_result(llm.calls[-1], "inspect"))
    facts = inspected["context"]
    assert inspected["selected_memory_mode"] is None
    assert inspected["ordinary_memory"]["reason"] == "retained_snapshot_missing"
    assert facts["window"] == {
        "window_tokens": 200_000, "status": "asserted", "stale": True,
        "observed_at": "2026-10-01T00:00:00Z", "model": "openai/fake-reviewer",
        "asserted_window_tokens": 210_000, "model_route": {}, "window_record": None,
    }
    assert facts["measurement_basis"] == "canonical_serialized_characters"
    assert facts["serialized_chars"] == native._wire_size(llm.calls[1]["messages"], llm.calls[1]["tools"])
    previous = facts["previous_request"]
    assert previous["prompt_tokens"] == 800 and previous["round"] == 2
    assert previous["ledger_attempt_ids"] == ["second"]
    assert previous["model"] == "observed-second" and previous["provider"] == "openrouter"
    assert previous["view_revision"] == inspected["view_revision"] == facts["view_revision"]
    assert previous["requested_model"] == executor.assignment.slot.model
    assert facts["output_allowance_tokens"] == llm.calls[1]["max_tokens"]
    assert result.usage["prompt_tokens"] == 1_100
    assert result.usage["native_context"]["previous_request"]["prompt_tokens"] is None
    assert "free_tokens" not in facts and "current_input_tokens" not in facts


def test_inspect_reports_the_asking_answers_own_cache_read_and_no_other_answers(tmp_path):
    """``cached_prefix`` of a native inspect holds the provider's counts of the very answer that asked, read as Main
    reads its own: never an earlier answer's, never the episode's sum. A reported zero stays a zero and a count the
    provider left out is "unknown". Where the cached count is not known to lie inside the input (a route that reports
    the two apart, a gateway row with the read added on top) both stand as given and no place is derived."""
    route = {"provider": "openrouter"}
    asked = [  # the asking answer's usage; the cached count it reported (None: neither known); the units that read missed
        ({**route, "prompt_tokens": 30_000, "cached_tokens": 29_999}, 29_999, "newest"),
        ({**route, "prompt_tokens": 40_000, "cached_tokens": 0}, 0, "all"),
        ({**route, "prompt_tokens": 50_000}, None, None),
        ({**route, "prompt_tokens": 60_000, "cached_tokens": 0, "reported_tokens": {"prompt_tokens": 60_000}}, None, None),
        (None, None, None),
        ({**route, "prompt_tokens": 70_000, "cached_tokens": 69_999}, 69_999, "newest"),
        ({"provider": "gigachat", "prompt_tokens": 80_000, "cached_tokens": 10_000}, 10_000, "unknown"),
        ({"provider": "claudexor", "prompt_tokens": 40_000, "cached_tokens": 30_000,  # a launch: its requests' sum
          "_density_input_tokens": 9_000}, 30_000, "launch"),
        ({**route, "prompt_tokens": 90_001, "cached_tokens": 45_000}, 45_000, "unknown"),
    ]
    llm = UsageReviewer([
        {"tool_calls": [_tool_call("read_file", {"path": "source.txt"}, "read")]},
        *({"tool_calls": [_tool_call("compact_context", {"inspect": True}, f"inspect-{n}")]} for n in range(len(asked))),
        {"content": _VERDICT},
    ], [{**route, "prompt_tokens": 20_000, "cached_tokens": 19_000}, *(usage for usage, *_ in asked), {}])
    executor = _executor(tmp_path, llm)
    executor.execute()
    for n, (usage, cached, missed) in enumerate(asked):
        page = json.loads(_tool_result(llm.calls[-1], f"inspect-{n}"))
        read, units = page["cached_prefix"], [row["unit_id"] for row in page["units"]]
        assert len(units) == page["total"] == n + 1  # every completed tool turn of the send that answer read
        if cached is None:
            assert read == "unknown", usage
            continue
        previous = page["context"]["previous_request"]
        assert (read["round"], read["input_tokens"], read["cached_tokens"]) == (n + 2, usage["prompt_tokens"], cached)
        assert (previous["round"], previous["prompt_tokens"]) == (read["round"], read["input_tokens"])
        assert (read["first_uncached_unit"], read["uncached_units"]) == {
            "newest": (units[-1], 1), "all": (units[0], len(units))}.get(missed, ("unknown", "unknown"))
        assert read["part_of_input"] is (missed != "unknown")
    # Counts only: what a physical capture proves (exposure, its source) is never claimed for this observation.
    observed = executor._inspection_ctx._last_context_observation
    assert not {"cache_read", "exposed_units", "exposure_version", "physical_source_status"} & set(observed)


@pytest.mark.parametrize("usage", [{}, {"prompt_tokens": 12, "reported_tokens": {"prompt_tokens": None}}, {"prompt_tokens": True}])
def test_missing_usage_and_unknown_window_are_unknown_not_zero(tmp_path, monkeypatch, usage):
    from ouroboros import reviewer_window

    monkeypatch.setattr(reviewer_window, "resolve_reviewer_window", lambda *a, **k: ReviewerWindow(model="openai/fake-reviewer"))
    llm = UsageReviewer([
        {"tool_calls": [_tool_call("compact_context", {"inspect": True}, "inspect")]},
        {"content": _VERDICT},
    ], [usage, {}])
    executor = _executor(tmp_path, llm, sources=False)
    assert executor._context_facts()["previous_request"] is None
    result = executor.execute()
    facts = json.loads(_tool_result(llm.calls[1], "inspect"))["context"]
    assert facts["window"]["status"] == "unknown"
    assert facts["window"]["window_tokens"] is None and facts["window"]["asserted_window_tokens"] is None
    assert facts["previous_request"]["prompt_tokens"] is None
    assert result.usage["native_context"]["previous_request"]["prompt_tokens"] is None


@pytest.mark.parametrize("raw_usage, expected", [
    (None, None),
    ({"input_tokens": 77, "output_tokens": 1}, None),
    ({"input_tokens": 0, "cache_read_input_tokens": 0,
      "cache_creation_input_tokens": 0, "output_tokens": 1}, 0),
    ({"input_tokens": 7, "cache_read_input_tokens": 100,
      "cache_creation_input_tokens": 20, "output_tokens": 1}, 127),
])
def test_native_inspection_respects_reported_anthropic_input(tmp_path, monkeypatch, raw_usage, expected):
    """Billing zero/partial totals cannot replace missing diagnostic evidence."""
    from ouroboros import pricing, reviewer_window
    from ouroboros.llm import LLMClient

    monkeypatch.setattr(pricing, "estimate_cost_optional", lambda *a, **k: None)
    monkeypatch.setattr(reviewer_window, "resolve_reviewer_window", lambda *a, **k: ReviewerWindow())
    response = {"content": [{"type": "tool_use", "id": "inspect", "name": "compact_context",
                             "input": {"inspect": True}}]}
    if raw_usage is not None:
        response["usage"] = raw_usage
    model = "anthropic::claude-fixture"
    message, usage = LLMClient(api_key="fixture-not-live")._normalize_anthropic_response(
        response, {"provider": "anthropic", "resolved_model": "claude-fixture", "usage_model": model})
    before = copy.deepcopy(usage)
    llm = UsageReviewer([message, {"content": _VERDICT}], [usage, {}])
    executor = _executor(tmp_path, llm, sources=False)
    executor.assignment = dataclasses.replace(executor.assignment,
        slot=dataclasses.replace(executor.assignment.slot, model=model))
    executor.execute()
    fact = json.loads(_tool_result(llm.calls[1], "inspect"))["context"]["previous_request"]
    assert fact["prompt_tokens"] == expected
    assert fact["provider"] == "anthropic" and fact["model"] == model
    assert usage == before  # diagnostics never rewrite the billing counters
    if expected is None:  # the billing shape holds the fresh input alone when reported, and nothing without it
        assert usage["prompt_tokens"] == (raw_usage or {}).get("input_tokens")


def test_authored_note_without_inspect_applies_even_when_view_still_exceeds_old_limit(tmp_path, monkeypatch):
    from ouroboros.tools.compact_context import get_tools

    note = "I read the exact source and retain its first and last facts."
    llm = _ScriptedLLM([
        {"tool_calls": [_tool_call("read_file", {"path": "source.txt"}, "read")]},
        {"tool_calls": [_tool_call("compact_context", {"working_note": note, "keep_unit_ids": []}, "compact")]},
        {"content": _VERDICT},
    ])
    executor = _executor(tmp_path, llm, task="immutable assignment " * 48_000)
    result = executor.execute()
    delivered = next(tool["function"] for tool in llm.calls[0]["tools"]
                     if tool["function"]["name"] == "compact_context")
    assert delivered == get_tools()[0].schema
    guidance = delivered["parameters"]["properties"]["working_note"]["description"]
    assert "future reader" in guidance and "within those sources" in guidance
    assert "unaffected branches" in guidance and "invent no detail" in guidance
    receipt = executor._view_receipt
    assert receipt["status"] == "applied" and result.usage["native_view_changes"] == 1
    after = llm.calls[-1]
    assert native._wire_size(after["messages"], after["tools"]) > 900_000
    assert note in str(after["messages"])
    assert not any(m.get("tool_call_id") == "read" for m in after["messages"])
    assert any(m.get("tool_call_id") == "compact" for m in after["messages"])
    assert after["messages"][:2] == llm.calls[0]["messages"][:2]
    assert result.usage["native_read_coverage"]["status"] == "complete"
    checkpoint_bytes = read_actor_source_bytes(executor.assignment.custody_root, "t-native", receipt["checkpoint_ref"])
    assert hashlib.sha256(checkpoint_bytes).hexdigest() == receipt["checkpoint_ref"]["sha256"]
    checkpoint = json.loads(checkpoint_bytes)
    assert "last source fact" in str(checkpoint["messages"])
    assert len(llm.calls) == 3 and not llm.script


def test_authored_keep_last_n_keeps_the_exact_requested_tail_without_helper(tmp_path, monkeypatch):
    llm = _ScriptedLLM([
        *({"tool_calls": [_tool_call("read_file", {"path": "source.txt"}, f"read-{i}")]} for i in range(4)),
        {"tool_calls": [_tool_call("compact_context", {"working_note": "All four reads agree.", "keep_last_n": 2}, "compact")]},
        {"content": _VERDICT},
    ])
    executor = _executor(tmp_path, llm)
    executor.execute()
    assert executor._view_receipt["status"] == "applied"
    assert [m["tool_call_id"] for m in llm.calls[-1]["messages"] if m.get("role") == "tool"] == ["read-2", "read-3", "compact"]


@pytest.mark.parametrize("beside", [{"working_note": ""}, {}], ids=["with_a_note", "alone"])
def test_a_restore_retains_original_source_and_checkpoint_identity(tmp_path, beside):
    restored = {}

    def compact(kwargs):
        inspected = json.loads(_tool_result(kwargs, "inspect"))
        unit = next(unit for unit in inspected["units"] if unit["kind"] == "tool")
        restored.update({"checkpoint_ref": inspected["restore_checkpoint"], "unit_id": unit["unit_id"],
                         "raw_sha256": unit["raw_sha256"]})
        return {"tool_calls": [_tool_call("compact_context", {
            "working_note": "Retain the verified source in its checkpoint.", "keep_unit_ids": [],
            "expected_view_revision": inspected["view_revision"],
        }, "compact")]}

    def restore(kwargs):
        assert not any(m.get("tool_call_id") == "read" for m in kwargs["messages"])
        return {"tool_calls": [_tool_call("compact_context", {**beside, "restore_unit_refs": [restored]}, "restore")]}

    llm = UsageReviewer([
        {"tool_calls": [_tool_call("read_file", {"path": "source.txt"}, "read")]},
        {"tool_calls": [_tool_call("compact_context", {"inspect": True}, "inspect")]},
        compact, restore, {"content": _VERDICT},
    ], [{"cost": 0.0}] * 5)
    executor = _executor(tmp_path, llm)
    result = executor.execute()
    assert result.raw_text == _VERDICT and result.usage["native_view_changes"] == 2
    assert "last source fact" in str(llm.calls[-1]["messages"])
    raw = read_actor_source_bytes(executor.assignment.custody_root, "t-native", restored["checkpoint_ref"])
    assert hashlib.sha256(raw).hexdigest() == restored["checkpoint_ref"]["sha256"]
    assert "last source fact" in str(json.loads(raw)["messages"])


def test_native_discloses_unsupported_options_and_applies_the_valid_note(tmp_path):
    args = {"working_note": "The exact source remains recoverable.", "keep_unit_ids": [],
            "schema_names": ["read_file"], "review_notes": [{"note": "unsupported"}],
            "review_transfers": [{"source": "unsupported"}], "view_address": ["memory:unsupported"]}
    llm = _ScriptedLLM([
        {"tool_calls": [_tool_call("read_file", {"path": "source.txt"}, "read")]},
        {"tool_calls": [_tool_call("compact_context", args, "compact")]},
        {"content": _VERDICT},
    ])
    executor = _executor(tmp_path, llm)
    result = executor.execute()
    visible = _tool_result(llm.calls[-1], "compact")
    assert "Not applied by native review" in visible
    assert all(key in visible for key in ("schema_names", "review_notes", "review_transfers", "view_address"))
    assert executor._view_receipt["status"] == "applied" and result.usage["native_view_changes"] == 1
    assert args["working_note"] in str(llm.calls[-1]["messages"])
    assert llm.calls[-1]["tools"] == llm.calls[0]["tools"]


def test_previous_input_observation_keeps_its_old_view_after_authored_compaction(tmp_path):
    observed = {}
    executor = None

    def next_send(kwargs):
        observed.update(executor._context_facts(kwargs["messages"], kwargs["tools"]))
        return {"content": _VERDICT}

    llm = UsageReviewer([
        {"tool_calls": [_tool_call("read_file", {"path": "source.txt"}, "read")]},
        {"tool_calls": [_tool_call("compact_context", {"working_note": "The source is checked.", "keep_unit_ids": []}, "compact")]},
        next_send,
    ], [{"prompt_tokens": 100}, {"prompt_tokens": 400, "resolved_model": "old-model", "provider": "old-provider"}, {}])
    executor = _executor(tmp_path, llm)
    executor.execute()
    previous = observed["previous_request"]
    assert previous["prompt_tokens"] == 400 and previous["round"] == 2
    assert previous["model"] == "old-model" and previous["provider"] == "old-provider"
    assert previous["view_revision"] == context_reclaim_transcript_sha256(llm.calls[1]["messages"])
    assert observed["view_revision"] == context_reclaim_transcript_sha256(llm.calls[2]["messages"])
    assert previous["view_revision"] != observed["view_revision"]
    assert "free_tokens" not in observed


def test_provider_context_refusal_keeps_its_original_failure_without_new_recovery(tmp_path, monkeypatch):
    import httpx
    import openai

    error = openai.BadRequestError(
        "maximum context length exceeded",
        response=httpx.Response(400, request=httpx.Request("POST", "https://provider.invalid/chat/completions")),
        body={"error": {"code": "context_length_exceeded"}},
    )

    class RefusingProvider(_ScriptedLLM):
        def chat(self, **kwargs):
            self.calls.append(kwargs)
            raise error

    llm = RefusingProvider([])
    executor = _executor(tmp_path, llm, sources=False)
    with pytest.raises(openai.BadRequestError) as raised:
        executor.execute()
    assert raised.value is error and len(llm.calls) == 1
    assert executor.failure_custody()["native_end_reason"] == "transport_error"
    with pytest.raises(openai.BadRequestError):
        executor.execute()
    assert len(llm.calls) == 1


@pytest.mark.parametrize("request_form", ["naming_a_note", "saved_without_the_field"])
def test_main_and_native_review_apply_one_request_to_the_same_notes(tmp_path, monkeypatch, request_form):
    """Both executors of a queued compact_context request keep and replace the same notes and name the
    same replaced notes in their receipts; a request saved before replace_note_ids names none in either."""
    from types import SimpleNamespace

    from ouroboros.context_compaction import _capsule_metadata, context_units
    from ouroboros.loop_round_limits import _run_authored_context_view
    from ouroboros.tools.compact_context import _compact_context, record_context_view
    from tests.test_compaction import _large_unit, _note
    from tests.test_context_view_tool import _context

    goal, second = _note(tmp_path, "Goal: a few generalizable fixes.", "goal"), _note(tmp_path, "Second note.", "second")
    view = [goal, *_large_unit("read", "r"), second]
    first = context_units(view, scope="dialogue")[0]
    ctx = SimpleNamespace(active_context_mode="low")
    record_context_view(ctx, view, [])
    named = {"replace_note_ids": [first.unit_id]} if request_form == "naming_a_note" else {}
    assert "requested" in _compact_context(ctx, working_note="Merged account.", keep_unit_ids=[], **named)
    pending = copy.deepcopy(ctx._pending_compaction)
    if request_form == "saved_without_the_field":
        del pending["replace_note_ids"]

    main = _run_authored_context_view(copy.deepcopy(view), _context(tmp_path / "main", ctx, [], monkeypatch),
                                      copy.deepcopy(pending), None)
    (tmp_path / "native").mkdir()
    executor = _executor(tmp_path / "native", _ScriptedLLM([]))
    executor._inspection_ctx = SimpleNamespace(_pending_compaction=copy.deepcopy(pending))
    reviewed = copy.deepcopy(view)
    assert executor._apply_working_view(reviewed, [], 1)

    main_receipt, native_receipt = ctx._context_view_receipt, executor._view_receipt
    assert main_receipt["status"] == native_receipt["status"] == "applied"
    for key in ("selected_unit_ids", "retained_unit_ids"):
        assert list(main_receipt[key]) == list(native_receipt[key])
    main_notice = json.loads(main[-1]["content"].split("\n", 1)[1])
    native_notice = json.loads(reviewed[-1]["content"])
    from ouroboros.tools.compact_context import residue_by_kind
    for rows, notice in ((main, main_notice), (reviewed, native_notice)):
        assert notice.get("residue") == residue_by_kind(rows[:-1])
        assert notice["residue"]["capsule"]["units"] == (2 if named else 3)
        assert "tool" not in notice["residue"]
        assert notice["basis"] == "host estimates"
    named_notes = [(source.get("replaced_notes") or {}).get("notes")
                   for source in (main_receipt, native_receipt, main_notice, native_notice)]
    expected = ([{"unit_id": first.unit_id, "raw_sha256": first.raw_sha256,
                  "first_line": "Goal: a few generalizable fixes."}] if named else None)
    assert named_notes == [expected] * 4
    # One compact form in both receipt rows: what left counted beside the stored receipt's address, a bounded sample of
    # its turns, and none of the lists the stored receipt keeps.
    assert main_notice["at_source"] == native_notice["at_source"] and main_notice["sample"] == native_notice["sample"]
    assert native_notice["at_source"]["tool_turns"] == native_notice["at_source"]["tool_calls"] == 1
    assert not {"bodies_removed", "notes_kept", "restore_checkpoint"} & (set(main_notice) | set(native_notice))

    def accounts(rows):
        return [row["content"][0]["text"].partition("\n")[2] for row in rows if _capsule_metadata(row)[1]]

    assert accounts(main) == accounts(reviewed) == (["Merged account.", "Second note."] if named
                                                    else ["Goal: a few generalizable fixes.", "Merged account.", "Second note."])
    assert all(second in rows and (goal in rows) is not bool(named) for rows in (main, reviewed))


@pytest.mark.parametrize("rows, went", [
    ({"a": {"state": "settled"}, "b": {"state": "released"}}, True),
    ({"a": {"state": "unresolved"}, "b": None}, True),
    ({"a": None, "b": {"state": "released"}}, False),
    ({"a": {"state": "reserved"}}, False),
    ({"a": {"state": "dispatched", "provider": "claudexor", "physical_failure": {
        "stage": "raised_exception", "credit_create_refused_attempt_id": "a"}}}, False),
    ({}, False),
], ids=["an earlier one", "its outcome unknown", "unread", "reserved", "refused before the create", "none"])
def test_a_failed_call_went_out_only_by_an_attempt_the_ledger_says_was_sent(rows, went):
    from ouroboros.delegate_custody_usage import any_send_went

    assert any_send_went(rows) is went
