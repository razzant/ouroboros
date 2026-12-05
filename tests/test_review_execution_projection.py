"""Direct regressions for the compact review execution presentation wire."""

from __future__ import annotations

from types import SimpleNamespace

from ouroboros.review_execution_projection import (
    normalize_review_executions,
    review_executions_from_actor_usage,
)
from ouroboros.review_substrate import compact_review_projection


def test_execution_wire_uses_returned_usage_only_and_allowlists_fields():
    actors = [
        {
            "model": "requested/ignored",
            "usage": {
                "delegated_route": "codex",
                "resolved_model": "gpt-5.6-sol",
                "applied_profile": "private-profile",
                "cost": 12.5,
                "raw": "private",
            },
        },
        {
            "model": "requested/ignored",
            "usage": {
                "provider": "openai", "resolved_model": "gpt-5.6-sol",
                "prompt_tokens": 0, "cost": 1.25,
            },
        },
        {"model": "requested-only", "usage": {}},
    ]

    assert review_executions_from_actor_usage(actors) == [
        {"kind": "harness", "harness_id": "codex", "model": "gpt-5.6-sol"},
        {"kind": "api", "model": "gpt-5.6-sol"},
    ]
    assert normalize_review_executions([
        {"kind": "api", "model": "m", "cost": 99, "profile": "secret"},
        {"kind": "api", "model": "m"},
        {"kind": "requested", "harness_id": "cursor"},
    ]) == [{"kind": "api", "model": "m"}]


def test_native_tool_round_delivery_is_its_own_execution_kind():
    """A native episode is an API execution with a different DELIVERY; the
    public wire says so (kind ``native``), and the identity keeps it distinct
    from a packet execution on the same model."""
    actors = [
        {"usage": {"provider": "openai", "resolved_model": "gpt-5.6-sol", "cost": 0.4,
                   "delivery": "native_tool_rounds", "native_rounds": 7}},
        {"usage": {"provider": "openai", "resolved_model": "gpt-5.6-sol", "cost": 0.2}},
        {"usage": {"delivery": "native_tool_rounds"}},  # no receipt: no execution
    ]
    assert review_executions_from_actor_usage(actors) == [
        {"kind": "native", "model": "gpt-5.6-sol"},
        {"kind": "api", "model": "gpt-5.6-sol"},
    ]
    assert normalize_review_executions([
        {"kind": "native", "model": "m", "native_rounds": 7},
    ]) == [{"kind": "native", "model": "m"}]


def test_empty_receipt_placeholders_do_not_mint_api_execution_badges():
    assert review_executions_from_actor_usage([
        {"usage": {"ledger_attempt_ids": []}},
        {"usage": {"provider": "", "resolved_model": None}},
        {"usage": {"ledger_attempt_ids": [""]}},
    ]) == []


def test_typed_review_facts_keep_projected_dispatch_separate_from_retained_ids():
    legacy = {"ledger_attempt_ids": ["recorded-before-typed-dispatch"]}
    held = {"ledger_attempt_ids": ["hold"], "physical_attempt_state": "released"}
    prior_native = {**held, "delivery": "native_tool_rounds", "native_rounds": 1, "physical_dispatch_observed": False}
    assert review_executions_from_actor_usage([
        {"usage": held}, {"usage": {"physical_attempt_state": "unresolved"}},
    ]) == []
    assert review_executions_from_actor_usage([{"usage": prior_native}, {"usage": legacy}]) == [
        {"kind": "native"}, {"kind": "api"},
    ]


def test_task_acceptance_public_actors_carry_only_actual_executions():
    projection = compact_review_projection([{
        "request": {
            "surface": "task_acceptance",
            "policy": {"min_successful_slots": 1},
        },
        "aggregate_signal": "PASS",
        "actors": [
            {
                "slot_id": "session", "model": "requested-session", "status": "ok",
                "parsed": {"verdict": "PASS"}, "signal": "PASS",
                "quorum_contribution": True,
                "usage": {
                    "delegated_route": "claude", "resolved_model": "claude-fable-5",
                    "applied_profile": "private", "cost": 3.0,
                },
            },
            {
                "slot_id": "api", "model": "requested-api", "status": "ok",
                "parsed": {"verdict": "PASS"}, "signal": "PASS",
                "quorum_contribution": True,
                "usage": {"provider": "openai", "resolved_model": "gpt-5.6-sol"},
            },
            {
                "slot_id": "never-started", "model": "requested-only", "status": "error",
                "error": "not started", "usage": {},
            },
            {
                # A finalized session row: the engine's report stands in the label the request had.
                "slot_id": "finalized", "model": "claude-fable-5", "status": "ok",
                "parsed": {"verdict": "PASS"}, "signal": "PASS",
                "usage": {
                    "resolved_model": "claude-fable-5",
                    "observed_attempt": {"harness_id": "claude", "model": "claude-fable-5"},
                },
            },
            {
                "slot_id": "dead-session", "model": "requested-dead", "status": "error", "error": "run failed",
                "usage": {"provider": "claudexor", "delegated_route": "codex", "delegated_run_id": "run-one"},
            },
        ],
    }])

    actors = projection["panels"][0]["actors"]
    assert actors[0]["executions"] == [
        {"kind": "harness", "harness_id": "claude", "model": "claude-fable-5"},
    ]
    assert actors[1]["executions"] == [{"kind": "api", "model": "gpt-5.6-sol"}]
    assert actors[2]["executions"] == []
    assert actors[4]["executions"] == [{"kind": "harness", "harness_id": "codex"}]
    assert not ({"cost", "profile", "raw"} & set(actors[0]["executions"][0]))
    # A request is never the model: a session shows what its engine reported, an API row what its reply names.
    assert [(actor["model"], actor["requested_model"]) for actor in actors] == [
        ("claude-fable-5", "requested-session"), ("", "requested-api"), ("", "requested-only"),
        ("claude-fable-5", ""), ("", "requested-dead"),
    ]


def test_skill_execution_projection_uses_the_records_own_seat_rows(tmp_path, monkeypatch):
    from ouroboros import review_ledger, skill_review_runner
    from ouroboros.skill_review import _outcome_from_result, render_skill_review_block
    from ouroboros.tools.review_change import review_result
    from ouroboros.tools import review_skill

    def seat(seat_id, route, model, effective, **facts):
        return {"seat_id": seat_id, "requested": {"model": model, "route": route},
                **{"status": "responded", "observed_model": model}, **facts,
                "effective": {"route": effective, "model": model, "source": "reviewer_slot_last_execution"}}

    record = {"record_id": "r-skill", "brief": {"skill": {"job_id": "job-1"}}, "state": "settled", "surface": "skill",
              "verdict": {"aggregate": "PASS", "advisory_findings": [
                  {"slot_id": "unnamed", "model": "unnamed-pricing-target", "reason": "Known concern."},
              ]}, "subject": {"tree_sha": "same"}, "rows": [
        seat("session", "agent_session", "cursor-grok-4.6-high", "agent_session:cursor"),
        seat("named", "api_chat", "pricing-target", "api_chat", reported_model="gpt-5.6-sol"),
        seat("unnamed", "api_chat", "unnamed-pricing-target", "api_chat"),
        seat("never-started", "agent_session", "unstarted-target", "", status="error"),
    ]}
    outcome = _outcome_from_result(SimpleNamespace(name="alpha"), SimpleNamespace(tree_sha="same", delivery={}),
                                   review_result(record, reused=False), rebuttal_sha="")
    assert outcome.seats[2]["model"] == outcome.raw_actor_records[2]["model_id"] == ""
    assert outcome.raw_actor_records[2]["requested_model"] == "unnamed-pricing-target"
    rendered = render_skill_review_block(outcome)
    assert "model not reported (requested unnamed-pricing-target) [unnamed]" in rendered
    assert "### Reviewer: unnamed\n" in rendered and "### Reviewer: unnamed-pricing-target" not in rendered
    expected = [
        {"kind": "harness", "harness_id": "cursor", "model": "cursor-grok-4.6-high"},
        {"kind": "api", "model": "gpt-5.6-sol"}, {"kind": "api"},
    ]
    assert skill_review_runner._skill_review_executions(tmp_path, "alpha", outcome) == expected
    monkeypatch.setattr(review_skill, "skill_record_rows", lambda *_a, **_kw: [{"record_id": "r-skill"}])
    monkeypatch.setattr(review_ledger, "load_record", lambda *_: record)
    job_path = skill_review_runner.review_job_state_path(tmp_path, "alpha")
    job = {"job_id": "job-1", "record_id": "r-skill", "status": "completed",
           "executions": [{"kind": "api", "model": "unnamed-pricing-target"}]}
    skill_review_runner._write_review_job(job_path, job)
    shown = skill_review_runner.skill_review_ui_projection(tmp_path, "alpha")
    assert shown["current"]["executions"] == shown["history"][-1]["executions"] == expected
    assert skill_review_runner._read_review_job(job_path)["executions"] == job["executions"]  # old bytes are not rewritten

    skill_review_runner._write_review_job(job_path, {**job, "record_id": "outside-history-window"})
    assert skill_review_runner.skill_review_ui_projection(tmp_path, "alpha")["current"]["executions"] == [{"kind": "api"}]

    skill_review_runner._write_review_job(job_path, {**job, "job_id": "reuse-job", "reused": True, "executions": []})
    assert skill_review_runner.skill_review_ui_projection(tmp_path, "alpha")["current"]["executions"] == []


def test_skill_reuse_never_claims_a_new_physical_execution(tmp_path):
    from ouroboros import skill_review_runner

    reused = SimpleNamespace(paid=False, reused=True, replayed_from_ts="", raw_actor_records=[
        {"model_id": "gpt-5.6-sol", "executions": [{"kind": "api", "model": "gpt-5.6-sol"}]}])
    assert skill_review_runner._skill_review_executions(tmp_path, "alpha", reused) == []
    assert skill_review_runner._skill_review_executions(tmp_path, "alpha", None) == []


def test_old_reopened_seat_is_not_a_send_on_any_record_reader(tmp_path):
    from ouroboros import review_ledger
    from ouroboros.review_projection import current_ledger_panels, task_review_history
    from ouroboros.review_state import review_participation
    from ouroboros.tools.review_change import review_result

    requested = {"route": "agent_session", "model": "chosen-target", "delivery": "retrieving",
                 "effort": "high", "profile": "chosen-account"}
    # Pre-upgrade _reopen's prior_operations kept the old operation, not its effective execution.
    predecessor = {"operation_id": "stopped-op", "status": "error", "operation_state": "settled",
                   "run_id": "stopped-run", "usd": 0.5}
    seat = {"seat_id": "a", "operation_id": "successor-op", "status": "pending", "operation_state": "in_flight",
            "requested": requested, "parts": ["change"], "parts_answered": [],
            "answers": {"change": {"status": "pending", "verdict": ""}}, "usd": None,
            "physical_dispatch_observed": True, "observed_model": "stopped-engine-model",
            "effective": {"route": "agent_session:old-engine", "model": "stopped-engine-model", "provider": "old-engine",
                          "source": "reviewer_slot_last_execution"},
            "source_refs": [], "historical_source_refs": [], "prior_operations": [predecessor],
            "superseded_operation_ids": ["stopped-op"],
            "continuations": [{"operation_id": "successor-op", "supersedes": "stopped-op", "predecessor_run": "stopped-run"}]}
    record_id, task_id = "old-review-reopened", "old-task"
    record = review_ledger.write_record(tmp_path, {
        "record_id": record_id, "task_id": task_id, "state": "pending", "surface": "change",
        "subject": {"tree_sha": "frozen-target"}, "verdict": {"aggregate": "NOT_PERFORMED", "per_row": {"a": "pending"}},
        "rows": [seat], "cost": {"usd": 0.5, "unknown": True},
    })
    path = review_ledger.record_path(tmp_path, record_id)
    old_bytes = path.read_bytes()
    old_panel = {"authority": "review_ledger", "record_id": record_id, "revision": record["revision"], "actors": []}
    public = current_ledger_panels({"panels": [old_panel]}, tmp_path, task_id)["panels"][0]["actors"][0]
    historical = task_review_history(tmp_path, task_id, offset=0, limit=10)["review_projection"]["panels"][0]["actors"][0]
    assert public == historical
    assert public["requested_model"] == "chosen-target" and public["executions"] == []
    assert (public["observed_model"], public["provider"], public["operation_state"]) == ("", "unknown", "in_flight")
    handback = review_result(record, reused=False)
    shown = handback["rows"][0]
    assert shown["operation_id"] == "successor-op" and shown["prior_operations"] == [predecessor]
    assert "physical_dispatch_observed" not in shown and shown["effective"]["source"] == "requested"
    assert shown["observed_model"] == "unknown" and shown["requested"] == requested
    assert handback["subject"] == record["subject"] and handback["cost"] == record["cost"]
    assert handback["per_row"] == {"a": "pending"} and review_participation(record) == "unknown"
    assert path.read_bytes() == old_bytes
    assert review_ledger.load_record(tmp_path, record_id)["rows"][0] == seat

    # Collect an independently witnessed response for the successor id through the actual collector.
    updated = review_ledger.settle_from_collected(tmp_path, record_id, [{
        "operation_id": "successor-op", "slot_id": "a", "operation_state": "settled", "status": "responded",
        "answers": {"change": {"status": "responded", "verdict": "PASS"}}, "raw_text": "new reply",
        "usage": {"delegated_run_id": "new-run", "delegated_route": "new-engine", "resolved_model": "new-engine-model"},
    }])
    assert review_participation(updated) == "answered"
    successor = review_result(updated, reused=False)["rows"][0]
    assert successor["observed_model"] == "new-engine-model" and successor["prior_operations"] == [predecessor]
    actor = task_review_history(tmp_path, task_id, offset=0, limit=10)["review_projection"]["panels"][0]["actors"][0]
    assert actor["executions"] == [{"kind": "harness", "harness_id": "new-engine", "model": "new-engine-model"}]


def test_an_old_compact_waiting_seat_keeps_its_recorded_execution_apart_from_this_attempt(tmp_path):
    """Only the compact card survives (its record is not on this root) and keeps no operation link: a seat still
    waiting for its own answer shows what ran for this attempt as unknown, its request as a request, and the execution
    it recorded apart. Answered and failed seats, the verdict, quorum and cost, a receipts-era card and a host_root
    acceptance card read exactly as saved, on every repeated read of the task page."""
    from copy import deepcopy
    from ouroboros.gateway.completion_gist import short_gist
    from ouroboros.outcomes import public_task_result
    from ouroboros.review_projection import current_ledger_panels

    carried = {"kind": "harness", "harness_id": "old-engine", "model": "stopped-engine-model"}
    waiting = {"slot_id": "a", "model": "stopped-engine-model", "observed_model": "stopped-engine-model",
               "requested_model": "chosen-target", "provider": "old-engine", "actor_role": "change reviewer",
               "transport_status": "pending", "parse_status": "none", "semantic_verdict": "", "quorum_contribution": False,
               "enforcement_impact": "abstains", "operation_state": "in_flight", "executions": [{**carried, "raw": "private"}]}
    answered = {**waiting, "slot_id": "b", "model": "answer-model", "observed_model": "answer-model", "provider": "new-engine",
                "transport_status": "success", "parse_status": "valid", "semantic_verdict": "PASS", "quorum_contribution": True,
                "enforcement_impact": "advisory", "operation_state": "settled",
                "executions": [{"kind": "harness", "harness_id": "new-engine", "model": "answer-model"}]}
    failed = {**waiting, "slot_id": "c", "transport_status": "error", "operation_state": "settled", "reason": "engine stopped"}
    quorum, cost = {"required": 1, "contributed": 1, "configured": 3}, {"usd": 0.5, "unknown": True}
    panel = {"authority": "review_ledger", "surface": "change", "record_id": "old-record", "revision": 3,
             "aggregate_signal": "PASS", "enforcement_impact": "advisory", "quorum": quorum, "cost": cost,
             "panel_facts": {"seats": 3}, "panel_answers": {"counted_answers": 1, "adviser_answers": 0},
             "actors": [waiting, answered, failed]}
    data = {"task_id": "old-task", "review_projection": {"panels": [panel]}}
    before = deepcopy(data)
    first = public_task_result(data)["review_projection"]
    second = short_gist({"review_projection": first})["review_projection"]
    for shown in (first, second, current_ledger_panels(second, tmp_path / "offline", "old-task")):
        (card,) = shown["panels"]
        unknown, kept, stopped = card["actors"]
        assert (unknown["model"], unknown["observed_model"], unknown["provider"], unknown["executions"]) == ("", "", "unknown", [])
        assert unknown["requested_model"] == "chosen-target" and unknown["recorded_executions"] == [carried]  # the allowlisted wire only
        assert {key: unknown[key] for key in ("transport_status", "parse_status", "operation_state", "semantic_verdict")} == {
            key: waiting[key] for key in ("transport_status", "parse_status", "operation_state", "semantic_verdict")}
        assert kept == answered and stopped == failed, "an answer's model and a failed run's execution stay proven"
        assert (card["aggregate_signal"], card["quorum"], card["cost"]) == ("PASS", quorum, cost)
        assert card["panel_answers"]["known_answer_models"] == 1 and card["panel_answers"]["unknown_answer_models"] == 0
        assert (card["panel_facts"]["distinct_models"], card["panel_facts"]["observed_unknown_seats"]) == (2, 1)
    assert data == before, "the saved card is read, never rewritten"

    # A receipts-era card already says what this attempt ran; a host_root acceptance card is not a ledger seat.
    for other in ({**panel, "models_from_receipts": True},
                  {**panel, "authority": "host_root", "surface": "task_acceptance"}):
        (card,) = short_gist({"review_projection": public_task_result({"review_projection": {"panels": [other]}})[
            "review_projection"]})["review_projection"]["panels"]
        assert card["actors"][0]["executions"] == waiting["executions"] and "recorded_executions" not in card["actors"][0]
        assert card["actors"][0]["observed_model"] == "stopped-engine-model"


def test_skill_ui_projection_revalidates_the_public_execution_wire():
    from ouroboros import skill_review_runner

    row = skill_review_runner._review_ui_row({
        "status": "completed",
        "executions": [{
            "kind": "harness", "harness_id": "codex", "model": "gpt-5.6-sol",
            "cost": 99, "credential_profile_id": "private", "raw": "private",
        }],
    })
    assert row["executions"] == [
        {"kind": "harness", "harness_id": "codex", "model": "gpt-5.6-sol"},
    ]
