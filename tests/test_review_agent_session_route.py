"""Phase 5 review lanes: the agent_session route's typed verdict and routed slots.

Split by theme out of the original giant of the same name. This module owns the
typed verdict contract (schema conformance as the gate, light extraction, strict
whole-answer parsing) and the routes on slots: typed refusals, quorum shape, the
configured route parsing and the durable canonicalized transcript.
"""

import json
import threading
from types import SimpleNamespace

import pytest

from ouroboros import delegate_custody as custody

from ouroboros.review_execution import (
    REVIEW_SESSION_ROUTE_ENV,
    ReviewRouteKind,
    canonicalize_session_verdict,
)
from ouroboros.review_substrate import (
    ReviewSlot,
    run_review_request,
)
from ouroboros.triad_review import empty_array_is_verified_clean

from tests._review_session_route_shared import _owned_gateway_uses_each_test_transport as __owned_gateway_uses_each_test_transport
from tests._review_session_route_shared import fake_route as __fake_route

# Fixtures are requested by name as test parameters, so they are re-bound through a
# module attribute: a direct import of a name that reappears as a parameter is an F811
# redefinition under the CI ruff gate.
_owned_gateway_uses_each_test_transport = __owned_gateway_uses_each_test_transport
fake_route = __fake_route

from tests._review_session_route_shared import (
    FakeGateway,
    FakeLLM,
    _agent_request,
    _agent_slot,
    _record_pending_review_invocation,
    _run_session_directly,
    _terminal_detail,
    elapse_during_review_preparation,
)

# ---------------------------------------------------------------------------
# 5.4 — the typed verdict
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("elapsed_before_dispatch", [0, 2])
def test_schema_conformant_clean_verdict_survives(tmp_path, fake_route, monkeypatch, elapsed_before_dispatch):
    """The full clean path: schema asked, conformance passed, empty findings —
    the actor's raw text is the bare `[]` the constitutional predicate accepts."""
    # Account for time before dispatch deterministically; runner load is not a route failure.
    elapse_during_review_preparation(monkeypatch, elapsed_before_dispatch)
    llm = FakeLLM()
    result = run_review_request(_agent_request(), slots=[_agent_slot()],
                                drive_root=tmp_path, llm=llm)
    actor = result.actors[0]
    assert actor["status"] == "ok"
    assert actor["raw_text"] == "[]"
    assert empty_array_is_verified_clean(actor["raw_text"])
    assert actor["usage"]["verdict_method"] == "schema"
    assert llm.calls == []  # no extraction spent, no api pack sent

    gateway = fake_route.instances[0]
    start = gateway.start_requests[0]
    assert start["authPreference"] == "subscription"
    assert start["access"] == "readonly" and start["mode"] == "ask"
    assert start["primaryHarness"] == "fake-review"
    assert start["model"] == "fake-small" and start["effort"] == "low"
    assert start["maxSeconds"] == 30 - elapsed_before_dispatch
    assert "unwrapped substantive deliverable" in start["prompt"]
    assert "The starting folder is a location, not a read boundary" in start["instructions"]
    assert "within the parent's existing read authority" in start["instructions"]
    assert "supplemental sources cannot substitute a live tree" in start["instructions"]
    assert "Reading the tree directly is a complete substitute" in start["instructions"]
    assert "final answer must follow the output contract" in start["instructions"]
    # The manifest declared a non-interactive structured-output transport, so
    # the schema was asked on the EFFECTIVE route (D19).
    assert "outputSchema" in start
    assert gateway.start_keys[0]  # the invocation id rode the wire


def test_structured_session_compares_the_parsed_model_not_the_harness_spec(
    tmp_path, fake_route,
):
    fake_route.detail = _terminal_detail('{"findings": []}', conformance="passed", model="anthropic::claude-fable-5")
    result = run_review_request(
        _agent_request(),
        slots=[_agent_slot(
            model="fake-review=anthropic/claude-fable-5",
            session_target="fake-review=anthropic/claude-fable-5",
        )],
        drive_root=tmp_path,
        llm=FakeLLM(),
    )

    reasons = {
        item.get("reason")
        for item in result.actors[0]["usage"].get("capability_delta", [])
    }
    assert "session_route_resolves_its_own_model" not in reasons


def test_schema_is_not_asked_when_the_manifest_does_not_declare_it(tmp_path, fake_route):
    fake_route.manifest_capabilities = {}
    fake_route.detail = _terminal_detail("[]")
    result = run_review_request(_agent_request(), slots=[_agent_slot()],
                                drive_root=tmp_path, llm=FakeLLM())
    assert "outputSchema" not in fake_route.instances[0].start_requests[0]
    actor = result.actors[0]
    assert actor["raw_text"] == "[]"
    assert actor["usage"]["verdict_method"] == "strict"
    # Landing below the requested structured verdict is disclosed (D4).
    deltas = actor["usage"]["capability_delta"]
    assert any(d["reason"] == "schema_unavailable_on_effective_route" for d in deltas)


def test_report_session_asks_no_schema_and_records_no_schema_landing(tmp_path, fake_route):
    """A report-shaped surface (deep self-review) asks for NO output schema, so
    neither its absence nor a missing outputConformance is a capability delta
    — the host never requested one — and the prose passes through verbatim."""
    fake_route.manifest_capabilities = {}
    report = "# Deep self-review\n\nCRITICAL: loop.py finalization race.\n"
    fake_route.detail = _terminal_detail(report)
    result = run_review_request(
        _agent_request(surface="deep_self_review", call_type="deep_self_review"),
        slots=[_agent_slot()], drive_root=tmp_path, llm=FakeLLM(),
    )
    assert "outputSchema" not in fake_route.instances[0].start_requests[0]
    actor = result.actors[0]
    assert actor["raw_text"] == report
    assert actor["usage"]["verdict_method"] == "report"
    reasons = [d.get("reason", "") for d in actor["usage"].get("capability_delta", [])]
    assert not [r for r in reasons if str(r).startswith("schema_")], reasons


def test_the_run_request_pins_the_route_as_the_explicit_pool(tmp_path, fake_route):
    """CLAIM-1 regression: `primaryHarness` alone only fronts the engine's
    auto-pool (orchestrator orderPool) — other doctor-OK harnesses stay
    eligible and a plain ask run fails over across them. The honest pinning
    contract is the explicit one-element `harnesses` pool; `n` must stay off
    the wire because the engine refuses it on plain ask-mode runs."""
    run_review_request(_agent_request(), slots=[_agent_slot()],
                       drive_root=tmp_path, llm=FakeLLM())
    start = fake_route.instances[0].start_requests[0]
    assert start["harnesses"] == ["fake-review"]
    assert start["primaryHarness"] == "fake-review"
    assert "n" not in start  # refused by mode/strategy coherence on ask runs


def test_schema_is_not_asked_on_an_interactive_transport_route(tmp_path, fake_route):
    """D19: the manifest's `json_schema_output` describes the ADAPTER, not the
    transport. An interactive-capable lane is refused `outputSchema` outright
    by the engine under a daemon (it always arms an interaction channel), so
    asking would kill the whole run typed. The effective-route decision must
    therefore look at BOTH flags — and the landing below the ask is loud."""
    fake_route.manifest_capabilities = {"json_schema_output": True, "interactive": True}
    fake_route.detail = _terminal_detail("[]")
    result = run_review_request(_agent_request(), slots=[_agent_slot()],
                                drive_root=tmp_path, llm=FakeLLM())
    assert "outputSchema" not in fake_route.instances[0].start_requests[0]
    actor = result.actors[0]
    assert actor["raw_text"] == "[]"  # the verdict still lands, via strict parse
    deltas = actor["usage"]["capability_delta"]
    assert any(d["reason"] == "schema_unavailable_on_effective_route" for d in deltas)


def test_a_run_reported_off_the_pinned_route_is_disclosed(tmp_path, fake_route):
    """The final attempt, not the requested pool, witnesses route drift."""
    fake_route.detail = _terminal_detail('{"findings": []}', conformance="passed")
    fake_route.detail["summary"]["harnesses"] = ["fake-review"]
    fake_route.telemetry = {"run_id": "run-1", "final_attempt_id": "a01", "attempts": [{
        "attempt_id": "a01", "harness_id": "other-route", "observed_model": "fake-small",
    }]}
    result = run_review_request(_agent_request(), slots=[_agent_slot()],
                                drive_root=tmp_path, llm=FakeLLM())
    deltas = result.actors[0]["usage"]["capability_delta"]
    assert any(d["reason"] == "session_ran_off_pinned_route" for d in deltas)


@pytest.mark.parametrize("final_model", ["observed-model", None])
def test_final_attempt_identity_reaches_review_projection_without_request_or_prior_fallback(
    tmp_path, monkeypatch, fake_route, final_model,
):
    from ouroboros.reviewer_slot_config import record_reviewer_slot_executions, reviewer_slot_last_executions
    from ouroboros.review_execution_projection import review_executions_from_actor_usage

    monkeypatch.setattr("ouroboros.config.DATA_DIR", tmp_path / "canonical-data")
    fake_route.detail = _terminal_detail('[]', model="request-model")
    fake_route.detail["summary"].update(
        harnesses=["fake-review"], authRoute={"profileId": "prior-profile"}, effectiveAccess="readonly",
        route={"observedModel": "prior-model", "harnessId": "prior-route", "verified": True},
    )
    fake_route.telemetry = {"run_id": "run-1", "final_attempt_id": "a02", "attempts": [
        {"attempt_id": "a01", "harness_id": "prior-route", "observed_model": "prior-model",
         "profile_id": "prior-profile"},
        {"attempt_id": "a02", "harness_id": "actual-route", "observed_model": final_model,
         "profile_id": "actual-profile"},
    ]}
    slot = _agent_slot()
    result = run_review_request(_agent_request(), slots=[slot], drive_root=tmp_path, llm=FakeLLM())
    actor = result.actors[0]
    usage = actor["usage"]
    assert usage["resolved_model"] == (final_model or "")
    assert usage["delegated_route"] == "actual-route"
    assert usage["requested_route"] == "fake-review"
    assert usage["applied_profile"] == "actual-profile"
    assert usage["observed_attempt"]["attempt_id"] == "a02"
    assert len(fake_route.instances[0].start_requests) == 1
    assert review_executions_from_actor_usage([actor]) == [{
        "kind": "harness", "harness_id": "actual-route",
        **({"model": final_model} if final_model else {}),
    }]
    record_reviewer_slot_executions("scope_review", [SimpleNamespace(**actor)], {slot.slot_id: slot})
    row = reviewer_slot_last_executions()[slot.slot_id]
    assert row["effective"]["route"] == "agent_session:actual-route"
    assert row["effective"]["model"] == (final_model or "")
    assert row["effective"]["profile_id"] == "actual-profile"
    assert row["requested"]["model"] == slot.model


def test_session_without_final_attempt_receipt_never_masquerades_as_api(tmp_path, fake_route):
    from ouroboros.review_execution_projection import review_executions_from_actor_usage

    fake_route.telemetry = {"run_id": "run-1", "final_attempt_id": "missing", "attempts": []}
    result = run_review_request(_agent_request(), slots=[_agent_slot()], drive_root=tmp_path, llm=FakeLLM())
    actor = result.actors[0]
    assert actor["usage"]["resolved_model"] == ""
    assert actor["usage"]["delegated_route"] == ""
    assert actor["usage"]["observed_attempt"] == {}
    assert review_executions_from_actor_usage([actor]) == [{"kind": "harness"}]


def test_conformance_gate_is_the_gate_not_run_success(tmp_path, fake_route):
    """A successful run WITHOUT outputConformance == passed is narrative: the
    strict parser judges it, never the run's success."""
    fake_route.detail = _terminal_detail('{"findings": []}')  # no conformance
    llm = FakeLLM(reply="UNEXTRACTABLE")
    result = run_review_request(_agent_request(), slots=[_agent_slot()],
                                drive_root=tmp_path, llm=llm)
    actor = result.actors[0]
    # '{"findings": []}' is not the contract's array shape: strict refuses, the
    # extractor was consulted and refused too, so the raw narrative survives
    # for forensics instead of being blessed as clean.
    assert actor["raw_text"] == '{"findings": []}'
    assert not empty_array_is_verified_clean(actor["raw_text"])
    assert actor["usage"]["verdict_method"] == "unparsed"
    # The schema was asked and not conformed: the delta is disclosed.
    deltas = actor["usage"]["capability_delta"]
    assert any(d["reason"] == "schema_not_conformed_on_effective_route" for d in deltas)


def test_narrative_clean_verdict_survives_via_light_extraction(tmp_path, fake_route):
    """D19's whole point: a session that says 'no issues found' in prose now
    yields a recognised CLEAN verdict — via the light model, not via loosening
    the constitutional predicate. What anybody opens as its answer is its own
    story with Light's reading after it, on the live read and when the saved
    receipt is collected again."""
    story = ("I read the staged diff and the touched files. Everything is consistent; "
             "I found no issues worth reporting.")
    fake_route.manifest_capabilities = {}
    fake_route.detail = _terminal_detail(story)
    llm = FakeLLM(reply="[]")
    request = _agent_request(policy={"parts": ["result"], "output_shape": "array"})
    result = run_review_request(request, slots=[_agent_slot()], drive_root=tmp_path, llm=llm)
    actor = result.actors[0]
    shown = f"{story}\n\nThe Light model read it as:\n\n```json\n[]\n```"
    assert (actor["raw_text"], actor["outcome"]["verdict"], actor["quorum_contribution"]) == (shown, "PASS", True)
    assert actor["usage"]["verdict_method"] == "light_model_extraction"
    # Exactly one session launch and exactly one extraction call.
    assert len(fake_route.instances[0].start_requests) == 1
    assert len(llm.calls) == 1
    from ouroboros.llm_openai_compatible import SERVICE_EFFORT

    assert llm.calls[0]["reasoning_effort"] == SERVICE_EFFORT  # the client resolves it on the route it sends on
    # The delta is disclosed on the actor record AND durably.
    deltas = actor["usage"]["capability_delta"]
    assert any(d["reason"] == "extraction_instead_of_schema" for d in deltas)
    rows = [json.loads(line) for line in
            (tmp_path / "logs" / "events.jsonl").read_text().splitlines()]
    assert any(r.get("type") == "review_slot_capability_delta"
               and r.get("verdict_method") == "light_model_extraction" for r in rows)
    from ouroboros.review_operation import recover_review_producer

    again = recover_review_producer(tmp_path, request, _agent_slot(), actor)
    assert (again.raw_text, again.outcome) == (shown, actor["outcome"])


def test_narrative_findings_pass_through_strict_untouched(tmp_path, fake_route):
    findings = '[{"item": "x", "verdict": "FAIL", "severity": "critical", "reason": "r"}]'
    fake_route.manifest_capabilities = {}
    fake_route.detail = _terminal_detail(findings)
    llm = FakeLLM()
    result = run_review_request(_agent_request(), slots=[_agent_slot()],
                                drive_root=tmp_path, llm=llm)
    actor = result.actors[0]
    assert actor["raw_text"] == findings
    assert actor["usage"]["verdict_method"] == "strict"
    assert llm.calls == []


def test_strict_requires_the_whole_answer_never_an_embedded_array(tmp_path, fake_route):
    """A transcript that merely CONTAINS a JSON array is not a verdict, neither here nor at the gate's reader after
    it: a refusal that quoted the contract's own example became a clean quorum vote from a session that reviewed
    nothing, even where the light model had just answered UNEXTRACTABLE."""
    refusal = (
        'I reviewed NOTHING: the sandbox denied every read. The contract asked '
        'for entries like [{"item": "P1 honesty", "verdict": "PASS", '
        '"severity": "advisory", "reason": "example only"}]. Please re-run.'
    )
    # The bare payload — the shape the contract actually asks for — is strict, and so is the same payload in one
    # fence: neither spends a light call, on a live read or on a free collection.
    for whole in ('[{"item": "x", "verdict": "FAIL"}]', "[]", '```json\n[{"item": "x", "verdict": "FAIL"}]\n```'):
        for live in (True, False):
            llm = FakeLLM(reply="UNEXTRACTABLE")
            assert canonicalize_session_verdict(whole, conformance_passed=False, llm=llm, allow_extraction=live) == (
                whole, "strict", {})
            assert llm.calls == []
    assert canonicalize_session_verdict(refusal, conformance_passed=False, allow_extraction=False)[1] == "parse_unavailable"

    # End to end: the refusal reaches extraction instead of being trusted, UNEXTRACTABLE keeps the raw narrative
    # rather than inventing a verdict, and the seat's stored answer is its words, no vote.
    fake_route.manifest_capabilities = {}
    fake_route.detail = _terminal_detail(refusal)
    llm = FakeLLM(reply="UNEXTRACTABLE")
    result = run_review_request(_agent_request(policy={"parts": ["result"], "output_shape": "array"}), slots=[_agent_slot()],
                                drive_root=tmp_path, llm=llm)
    actor = result.actors[0]
    assert actor["usage"]["verdict_method"] == "unparsed"
    assert len(llm.calls) == 1  # extraction was consulted, not short-circuited
    assert (actor["outcome"]["status"], actor["outcome"]["verdict"], actor["raw_text"]) == ("parse_failure", "", refusal)
    assert actor["quorum_contribution"] is False and result.aggregate_signal != "PASS"


def test_extraction_never_fabricates_a_clean_verdict():
    """A refusal canonicalizes to UNEXTRACTABLE, never to []: the light model's
    contract forbids blessing a non-review as clean, and an UNEXTRACTABLE reply
    leaves the raw narrative in place (upstream marks it a parse failure)."""
    llm = FakeLLM(reply="UNEXTRACTABLE")
    text, method, _usage = canonicalize_session_verdict(
        "I cannot review this diff.", conformance_passed=False, llm=llm)
    assert text == "I cannot review this diff."
    assert method == "unparsed"


@pytest.mark.parametrize("reply", ["Cannot return [] for an incomplete review.", "Here it is: []", "I return [] here.",
                                   '[{"item": "x", "verdict": "FAIL", "reason": "a race"}]', '[{"item": "x"}]'])
def test_the_light_models_own_words_are_no_reading(reply):
    """Its reply is a verdict only as a whole answer whose every row the gate reads: words that mention ``[]`` were a
    clean verdict, and a FAIL that lost its weight was a passing note. A refusal word inside a finding is a finding."""
    words = "The lock is dropped on the error path; I would not ship this."
    assert canonicalize_session_verdict(words, conformance_passed=False, llm=FakeLLM(reply=reply))[:2] == (words, "unparsed")
    kept = {"item": "UNEXTRACTABLE path", "verdict": "FAIL", "severity": "critical", "reason": "a race"}
    for rows in ([kept], [kept, {"item": "docs", "verdict": "FAIL", "reason": "its weight is lost"}]):  # as in its own list
        reply = json.dumps(rows)
        assert canonicalize_session_verdict(words, conformance_passed=False, llm=FakeLLM(reply=reply))[:2] == (
            reply, "light_model_extraction")
    for reply in ('{"change": []}', '{"change": [], "coupling": []}'):  # contract B's form with no question answered in it
        assert canonicalize_session_verdict(words, shape="two_part", conformance_passed=False,
                                            llm=FakeLLM(reply=reply))[:2] == (words, "unparsed")


def test_words_around_a_fenced_list_go_to_the_light_model_and_stay_words_without_it():
    """A story with a fenced list inside is words: one extraction is asked, and its refusal leaves the story as it is."""
    llm = FakeLLM(reply="UNEXTRACTABLE")
    fenced = (
        "Review complete. My findings:\n```json\n"
        '[{"item": "x", "verdict": "FAIL", "severity": "critical", "reason": "r"}]\n'
        "```\nEnd of review."
    )
    text, method, _usage = canonicalize_session_verdict(
        fenced, conformance_passed=False, llm=llm)
    assert method == "unparsed"
    assert text == fenced
    assert len(llm.calls) == 1  # extraction was still consulted first (D19 order)

    quoted = ('I reviewed NOTHING. The contract asked for entries like '
              '[{"item": "a", "verdict": "PASS", "severity": "advisory", "reason": "e"}].')
    _text2, method2, _u2 = canonicalize_session_verdict(
        quoted, conformance_passed=False, llm=FakeLLM(reply="UNEXTRACTABLE"))
    assert method2 == "unparsed"

def test_extraction_runs_under_its_own_physical_rail():
    """The extraction is NOT a review call: it claims no send from the reviewing
    actor's two-physical-send rail (D19)."""
    from ouroboros.usage_accounting import physical_attempt_limit

    class RailProbeLLM(FakeLLM):
        def chat(self, **kwargs):
            from ouroboros.usage_accounting import _claim_physical_dispatch

            _claim_physical_dispatch()  # what a real provider send does
            return super().chat(**kwargs)

    llm = RailProbeLLM(reply="[]")
    with physical_attempt_limit(0):  # the actor rail is EXHAUSTED
        text, method, _usage = canonicalize_session_verdict(
            "narrative: clean.", conformance_passed=False, llm=llm)
    assert method == "light_model_extraction" and text == "[]"


@pytest.mark.parametrize("main_local", [True, False])
def test_extraction_runs_on_the_lane_the_light_slot_has(monkeypatch, main_local):
    """An empty Light is Main's route, lane included (route_choice): under a local Main the verdict is read on the
    local runtime, and the evidence names that route, instead of sending the local model's name to the cloud."""
    monkeypatch.setenv("OUROBOROS_MODEL", "main-model")
    monkeypatch.delenv("OUROBOROS_MODEL_LIGHT", raising=False)
    monkeypatch.setenv("USE_LOCAL_MAIN", str(main_local))
    monkeypatch.delenv("USE_LOCAL_LIGHT", raising=False)
    sent = []

    class LaneProbeLLM(FakeLLM):
        def chat(self, **kwargs):
            sent.append((kwargs["model"], kwargs["use_local"], kwargs["model_role"]))
            return super().chat(**kwargs)

    text, method, usage = canonicalize_session_verdict("narrative: clean.", conformance_passed=False, llm=LaneProbeLLM(reply="[]"))
    assert (text, method, sent) == ("[]", "light_model_extraction", [("main-model", main_local, "light")])
    assert usage["model"] == ("main-model (local)" if main_local else "main-model")


def test_extraction_reads_the_whole_transcript_no_window():
    """CLAIM-2 regression: the extraction rail must see the artifact WHOLE. A
    head+tail window silently dropped everything mid-transcript, so a finding
    reported there never reached the light model — and a faithful "[]" over
    the visible cut fabricated a verified-clean verdict."""
    finding = ("CRITICAL FINDING: the retry path drops the durable ledger row "
               "(reported verbatim, mid-transcript).")
    raw = ("transcript begins\n" + "context line\n" * 500      # > old 4k head
           + finding + "\n"
           + "trailing tool output\n" * 6_000)                 # > old 60k tail
    canonical = ('[{"item": "retry path", "verdict": "FAIL", '
                 '"severity": "critical", "reason": "drops the ledger row"}]')
    llm = FakeLLM(reply=canonical)
    text, method, _usage = canonicalize_session_verdict(
        raw, conformance_passed=False, llm=llm)
    assert method == "light_model_extraction"
    assert text == canonical
    prompt = llm.calls[0]["messages"][0]["content"]
    assert finding in prompt  # the mid-transcript finding reached extraction


def test_oversized_transcript_is_typed_extraction_incomplete_never_clean(tmp_path, fake_route):
    """The single-send rail has one hard bound; past it extraction REFUSES with
    the typed disposition — no send at all, so no windowed read a light model
    could faithfully canonicalize into a clean verdict."""
    from ouroboros.review_execution import _EXTRACT_MAX_CHARS

    big = "narrative that never parses\n" * (_EXTRACT_MAX_CHARS // 20)
    assert len(big) > _EXTRACT_MAX_CHARS
    llm = FakeLLM(reply="[]")  # would fabricate clean IF it were consulted
    text, method, _usage = canonicalize_session_verdict(
        big, conformance_passed=False, llm=llm)
    assert method == "extraction_incomplete"
    assert text == big                       # forensics keep the raw transcript
    assert not empty_array_is_verified_clean(text)
    assert llm.calls == []                   # the light model was never shown a cut

    # End to end: the slot discloses the refusal as a capability_delta and the
    # verdict method rides the actor record — never a silent clean.
    fake_route.manifest_capabilities = {}
    fake_route.detail = _terminal_detail(big)
    result = run_review_request(_agent_request(), slots=[_agent_slot()],
                                drive_root=tmp_path, llm=llm)
    actor = result.actors[0]
    assert actor["usage"]["verdict_method"] == "extraction_incomplete"
    assert not empty_array_is_verified_clean(actor["raw_text"])
    deltas = actor["usage"]["capability_delta"]
    assert any(d["reason"] == "extraction_incomplete_transcript_exceeds_bound"
               for d in deltas)
    assert llm.calls == []

# ---------------------------------------------------------------------------
# 5.1/5.3 — routes on slots, typed refusals, quorum shape
# ---------------------------------------------------------------------------


def test_unconfigured_session_route_is_a_typed_refusal(tmp_path, fake_route, monkeypatch):
    monkeypatch.delenv(REVIEW_SESSION_ROUTE_ENV, raising=False)
    monkeypatch.delenv("OUROBOROS_SUBAGENT_HARNESS", raising=False)
    llm = FakeLLM()
    stamps = []
    usage_ctx = SimpleNamespace(_review_paid_stamp=lambda: stamps.append("paid"))
    result = run_review_request(_agent_request(), slots=[_agent_slot()],
                                drive_root=tmp_path, llm=llm, usage_ctx=usage_ctx)
    actor = result.actors[0]
    assert actor["status"] == "error"
    assert "no configured session route" in actor["error"]
    assert llm.calls == []  # never a silent fallback onto the api route
    assert stamps == []  # a typed pre-start refusal is a $0 unpaid wave


def test_positive_custody_session_failure_emits_one_unknown_cost_usage_row(tmp_path):
    from ouroboros.review_execution import AgentSessionReviewExecutor, ReviewAssignment

    error = RuntimeError("session failed after start")
    error.delegated_run_started = True
    error.delegated_run_id = "run-paid-failure"
    executor = AgentSessionReviewExecutor(ReviewAssignment(
        request=_agent_request(), slot=_agent_slot(), call_id="c-paid-failure",
        call_type="scope_review", custody_root=tmp_path,
    ), llm=FakeLLM())
    executor._run_session = lambda: (_ for _ in ()).throw(error)
    rows = []
    executor.usage_observer = rows.append

    with pytest.raises(RuntimeError, match="session failed after start"):
        executor.execute()
    with pytest.raises(RuntimeError, match="session failed after start"):
        executor.execute()

    assert len(rows) == 1
    assert rows[0]["provider"] == "claudexor"
    assert rows[0]["resolved_model"] == ""  # the requested model is not an execution receipt
    assert rows[0]["delegated_run_started"] is True
    assert rows[0]["delegated_run_id"] == "run-paid-failure"
    assert rows[0]["cost"] is None


def test_pinned_profile_passes_row_status_through_to_the_engine(tmp_path, fake_route):
    """Phase D1 (owner batch-2 1A/2): a slot carrying a manual credential pin must
    not be refused on the harness-row catalog status — a row with no default
    credential store reads "unavailable" FOREVER by design (agy, engine INV-135)
    while its named profiles work. The request REACHES the engine with the pinned
    credentialProfileId on the wire, and the ENGINE's typed refusal propagates
    typed on this slot: never a silent degrade, never a fallback onto the api route."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    fake_route.catalog_entry["status"] = "unavailable"
    fake_route.catalog_entry["enabled"] = False
    fake_route.start_error = ClaudexorUnavailable(
        "engine_refuses_profile", "engine typed refusal for this profile", status_code=422)
    llm = FakeLLM()
    result = run_review_request(
        _agent_request(),
        slots=[_agent_slot(session_target="fake-review=fake-small",
                           session_profile="acct-pinned")],
        drive_root=tmp_path, llm=llm)
    starts = [r for inst in fake_route.instances for r in inst.start_requests]
    assert len(starts) == 1  # the start attempt was actually posted
    assert starts[0]["credentialProfileId"] == "acct-pinned"
    actor = result.actors[0]
    assert actor["status"] == "error"
    assert "engine typed refusal for this profile" in actor["error"]
    assert llm.calls == []  # never a silent fallback onto the api route


def test_absent_catalog_row_refuses_typed_even_with_a_pinned_profile(tmp_path, fake_route):
    """Phase D1 keeps `route_not_in_capability_catalog`: a pin skips only the row
    STATUS refusal — a route the catalog does not carry at all has no engine row
    to be authoritative about, so it still refuses typed before any POST."""
    import dataclasses

    from ouroboros.review_execution import ReviewRouteUnavailable
    from ouroboros.subagents import parse_subagent_harness

    fake_route.catalog_entry = {"id": "some-other-route", "enabled": True, "status": "ok",
                                "accessProfilesSupported": ["readonly"]}
    route = dataclasses.replace(parse_subagent_harness("fake-review=fake-small"),
                                profile_id="acct-pinned")
    with pytest.raises(ReviewRouteUnavailable) as excinfo:
        _run_session_directly(tmp_path, session_route=route)
    assert excinfo.value.code == "route_not_in_capability_catalog"
    assert not any(inst.start_requests for inst in fake_route.instances)


def test_mixed_panel_failed_agent_slot_does_not_shrink_n(tmp_path, fake_route, monkeypatch):
    """5.3: one panel, two deliveries. The agent slot failing typed leaves the
    panel at its configured size — the failed slot is an error actor on its own
    row, never a smaller N."""
    monkeypatch.delenv(REVIEW_SESSION_ROUTE_ENV, raising=False)
    monkeypatch.delenv("OUROBOROS_SUBAGENT_HARNESS", raising=False)

    class ApiFindingsLLM(FakeLLM):
        def chat(self, **kwargs):
            self.calls.append(kwargs)
            return ({"content": '{"verdict": "PASS", "findings": [], "summary": "ok"}'},
                    {"prompt_tokens": 3, "completion_tokens": 2})

    llm = ApiFindingsLLM()
    slots = [
        ReviewSlot(slot_id="scope_slot_1", model="api/model-a", timeout_sec=10),
        _agent_slot(slot_id="scope_slot_2"),
    ]
    result = run_review_request(_agent_request(), slots=slots,
                                drive_root=tmp_path, llm=llm)
    assert len(result.actors) == 2
    by_id = {a["slot_id"]: a for a in result.actors}
    assert by_id["scope_slot_1"]["status"] == "ok"
    assert by_id["scope_slot_2"]["status"] == "error"
    assert len(llm.calls) == 1  # the api row; the agent row never touched chat


def test_retired_route_envs_are_ignored(monkeypatch):
    """ABI-10: the phase-5 per-row route envs are RETIRED and IGNORED.

    A pool of api rows stays api_chat even when a stale environment still
    exports the retired spellings; delegated delivery is a catalog-row fact
    (``route.kind == agent_session``) only.
    """
    from ouroboros.reviewer_slot_config import review_pool_slots
    from tests.review_pool_rosters import set_review_pool

    monkeypatch.setenv("OUROBOROS_REVIEW_ROUTES", "agent_session,agent_session")
    set_review_pool(monkeypatch, ["m1", "m2"], prefix="slot")
    rows = review_pool_slots(role_hint="commit review")
    assert all(row.route is ReviewRouteKind.API_CHAT for row in rows)
    assert rows[0].slot_id == "slot-1" and rows[1].slot_id == "slot-2"


def _persisted_response_payloads(drive_root):
    """Every persisted review response payload under ``drive_root``: each recorded call's body, read back through
    the product reader (a task's call bodies live in its private call container)."""
    from ouroboros.observability import read_blob_ref

    payloads = []
    for path in sorted((drive_root / "observability" / "calls").glob("*/*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or not isinstance(manifest.get("full_payload_ref"), dict):
            continue
        payload = read_blob_ref(drive_root, manifest["full_payload_ref"])
        if isinstance(payload, dict) and "message" in payload:
            payloads.append(payload)
    return payloads


@pytest.mark.parametrize(
    "transcript, conformance, shown",
    [
        # Schema-conformant: canonicalization legitimately reduces this to "[]".
        ('{"findings": []}', "passed", "[]"),
        # Narrative: the Light model reads its verdict; the story stays the answer, the reading after it.
        ("I reviewed the diff at length and found nothing that blocks.\nNO_FINDINGS", "",
         "I reviewed the diff at length and found nothing that blocks.\nNO_FINDINGS\n\n"
         "The Light model read it as:\n\n```json\n[]\n```"),
    ],
)
def test_delegated_transcript_survives_canonicalization_durably(
    tmp_path, fake_route, transcript, conformance, shown
):
    """P1: the session's own output is the cognitive artifact, and what the gate counts is
    a form made from it — `{"findings": []}` becomes `[]`, and the Light model reads a
    narrative into the same `[]`. Keeping it only in the executor made the decision unreconstructible
    once the process ended; it must reach the DURABLE record with its provenance."""
    fake_route.detail = _terminal_detail(transcript, conformance=conformance)
    result = run_review_request(_agent_request(), slots=[_agent_slot()],
                               drive_root=tmp_path, llm=FakeLLM())
    actor = result.actors[0]

    # The answer shows the canonical form, or a story with the form Light read from it...
    assert actor["raw_text"] == shown
    # ...and the RAW transcript is recoverable from the durable response payload.
    carriers = [p for p in _persisted_response_payloads(tmp_path)
                if str((p.get("message") or {}).get("session_transcript") or "")]
    assert carriers, "no persisted payload carried the session transcript"
    assert any((p["message"]["session_transcript"] == transcript) for p in carriers), carriers

    prov = actor["usage"]["verdict_provenance"]
    assert prov["raw_transcript_chars"] == len(transcript)
    assert prov["canonical_chars"] == len("[]")  # the form the gate read, whatever text the answer shows
    assert prov["raw_transcript_sha256"] != prov["canonical_sha256"]
    assert prov["verdict_method"] == actor["usage"]["verdict_method"]
    assert prov["conformance_trusted"] is (conformance == "passed")

def test_acceptance_rows_follow_the_configured_triad_delivery(monkeypatch):
    """Owner R2 (2026-09-01): task acceptance reads the SAME triad rows every other
    triad surface reads — a delegated row included — instead of an api-pinned
    projection of them. Upstream wrote this against the legacy comma-list plus its
    per-row route env; ABI-10 retired BOTH reads, so the configured rows come from
    the catalog (the review pool), which is the only configuration surface that
    can carry a session row at all; a stale retired route env still leaks into
    nothing."""
    from ouroboros.reviewer_slot_config import triad_delivery_slots
    from tests.review_pool_rosters import pool_roster, pool_seat

    monkeypatch.setenv("OUROBOROS_REVIEW_ROUTES", "agent_session,agent_session")
    monkeypatch.setenv("OUROBOROS_SUBAGENTS", pool_roster(
        pool_seat("slot_1", "codex", kind="agent_session"), pool_seat("slot_2", "m2")))
    rows = triad_delivery_slots(role_hint="task acceptance")
    assert [row.route for row in rows] == [ReviewRouteKind.AGENT_SESSION, ReviewRouteKind.API_CHAT]
    assert [row.slot_id for row in rows] == ["slot_1", "slot_2"]
    assert all(row.role_hint == "task acceptance" for row in rows)


def test_agent_slot_without_session_task_refuses_the_api_pack(tmp_path, fake_route):
    """5.2: the giant assembled pack is not sendable to a session. A surface
    that supplied no route-owned session task gets a typed refusal, not a
    silently forwarded api pack."""
    request = _agent_request(session_task="",
                             messages=[{"role": "system", "content": "GIANT PACK"}])
    llm = FakeLLM()
    result = run_review_request(request, slots=[_agent_slot()],
                                drive_root=tmp_path, llm=llm)
    actor = result.actors[0]
    assert actor["status"] == "not_dispatched"
    assert "no session task" in actor["error"]
    assert llm.calls == []
    assert not any(inst.start_requests for inst in fake_route.instances)


def test_pre_dispatch_admission_requires_current_window_evidence(tmp_path, fake_route, monkeypatch):
    """Admission health (route_health, before any POST) knew the window was spent but
    said so in PROSE — the reset instant and the code did not survive to the actor
    record. B1: the EXISTING exhausted class is raised there, carrying reset_at, and
    no session is ever started."""
    from ouroboros import claudexor_daemon, config
    from ouroboros import subscription_census as census
    from ouroboros.gateways.claudexor import ClaudexorSubscriptionWindowExhausted
    from ouroboros.review_execution import AgentSessionReviewExecutor, ReviewAssignment

    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")  # the subscription census's request lands here
    monkeypatch.setattr(claudexor_daemon, "owned_daemon_provisioned", lambda: True)
    spent = {"subject": {"harness": "fake-review", "subject_id": "acct"},
             "freshness": "fresh",
             "constraints": [{"used_ratio": 1.0, "resets_at": "2030-02-02T00:00:00Z"}]}
    spent["availability"] = {"state": "exhausted", "resets_at": "2030-02-02T00:00:00Z"}
    scopes = []
    def projection(self, *, model=None, request_kind="text", **_kwargs):
        scopes.append((model, request_kind))
        return {"snapshots": [dict(spent)], "absences": [], "availability_scope": {
            "model": model, "requestKind": request_kind, "basis": "quota_block"}}
    monkeypatch.setattr(FakeGateway, "quota_state", projection, raising=False)
    executor = AgentSessionReviewExecutor(
        ReviewAssignment(request=_agent_request(), slot=_agent_slot(),
                         call_id="c-admission", call_type="scope_review",
                         custody_root=tmp_path),
        llm=FakeLLM(),
    )
    with pytest.raises(ClaudexorSubscriptionWindowExhausted) as excinfo:
        executor.execute()
    assert excinfo.value.reset_at == "2030-02-02T00:00:00Z"
    assert sum(len(inst.start_requests) for inst in fake_route.instances) == 0
    assert scopes == [("fake-small", "text")]
    assert census.request_mtime() is not None  # the refused seat asks the census for a read
    (tmp_path / "data" / census.REQUEST_FILE).unlink()

    # An incomplete ratio is not an admission verdict. A fresh executor asks
    # the selected subscription engine, without another model or API fallback.
    spent["constraints"] = [{"used_ratio": 1.0}]
    spent["availability"] = {}  # engine could not project a dated block
    custody._CUSTODY.clear()
    executor = AgentSessionReviewExecutor(
        ReviewAssignment(request=_agent_request(), slot=_agent_slot(),
                         call_id="c-admission-undated", call_type="scope_review",
                         custody_root=tmp_path / "b"),
        llm=FakeLLM(),
    )
    assert executor.execute().raw_text == "[]"
    starts = [request for instance in fake_route.instances for request in instance.start_requests]
    assert len(starts) == 1
    assert starts[0]["authPreference"] == "subscription"
    assert starts[0]["model"] == "fake-small"
    assert census.request_mtime() is None  # a seat that starts asks nothing


def test_pre_dispatch_admission_preserves_the_pool_code(tmp_path, fake_route, monkeypatch):
    """Review fix 2 (cross-PR contract): an UNDATED `credential_pool_exhausted`
    reason from route_health raises the SAME exhausted class with the POOL code
    preserved — never flattened to the subscription code; the dated reason-empty
    shape keeps the subscription default and its reset exactly as before."""
    from ouroboros import subagents
    from ouroboros.gateways.claudexor import ClaudexorSubscriptionWindowExhausted
    from ouroboros.review_execution import AgentSessionReviewExecutor, ReviewAssignment

    def health_reply(reply):
        def route_health(gateway, route_id, shape, *, route_model="", pinned_profile="", request=None, capabilities=None, for_dispatch):
            assert for_dispatch is True
            return reply
        return route_health

    monkeypatch.setattr(subagents, "route_health", health_reply(("credential_pool_exhausted", "")))
    executor = AgentSessionReviewExecutor(
        ReviewAssignment(request=_agent_request(), slot=_agent_slot(),
                         call_id="c-pool", call_type="scope_review",
                         custody_root=tmp_path),
        llm=FakeLLM(),
    )
    with pytest.raises(ClaudexorSubscriptionWindowExhausted) as pool:
        executor.execute()
    assert pool.value.code == "credential_pool_exhausted"
    assert pool.value.reset_at == ""

    # Dated, reason-empty shape (the ordinary spent window): unchanged path.
    monkeypatch.setattr(subagents, "route_health", health_reply(("", "2030-03-03T00:00:00Z")))
    custody._CUSTODY.clear()
    executor = AgentSessionReviewExecutor(
        ReviewAssignment(request=_agent_request(), slot=_agent_slot(),
                         call_id="c-dated", call_type="scope_review",
                         custody_root=tmp_path / "b"),
        llm=FakeLLM(),
    )
    with pytest.raises(ClaudexorSubscriptionWindowExhausted) as dated:
        executor.execute()
    assert dated.value.code == "subscription_window_exhausted"
    assert dated.value.reset_at == "2030-03-03T00:00:00Z"
    assert sum(len(inst.start_requests) for inst in fake_route.instances) == 0


def test_an_expired_cooldown_is_history_not_exhaustion():
    """Project the current engine verdict, not the raw historical cooldown date."""
    from ouroboros.subagents import _exhausted_window

    def _quota(cooldown, availability):
        class _Q:
            def quota_state(self, **_scope):
                return {"snapshots": [{"subject": {"harness": "some-route", "subject_id": "a"},
                         "freshness": "fresh",
                         "availability": availability,
                         "constraints": [{"used_ratio": 0.4,
                                          "cooldown_until": cooldown}]}], "absences": [],
                        "availability_scope": {"model": None, "requestKind": "text", "basis": "quota_block"}}
        return _Q()

    assert _exhausted_window(_quota("2020-01-01T00:00:00Z", {"state": "available"}), "some-route") == (False, "")
    reset = "2099-01-01T00:00:00Z"
    assert _exhausted_window(_quota(reset, {"state": "cooldown", "resets_at": reset}), "some-route") == (True, reset)
    assert _exhausted_window(_quota("soon-ish", {}), "some-route") == (False, "")


class AccountedFakeLLM(FakeLLM):
    """API-review fake that crosses the real durable physical-attempt seam."""

    def __init__(self, drive_root, reply="[]"):
        super().__init__(reply=reply)
        self.drive_root = drive_root

    def chat(self, **kwargs):
        from ouroboros import usage_accounting as ua

        request = ua.AttemptRequest(
            model="local-review-test", provider="local", reservation_usd=0.0,
            drive_root=self.drive_root, task_id="review", root_task_id="review",
        )
        return ua.execute_physical_attempt(request, lambda: FakeLLM.chat(self, **kwargs))

@pytest.mark.parametrize("elapsed_before_dispatch", [0, 2])
def test_unset_session_window_uses_task_absolute_ceiling(tmp_path, fake_route, monkeypatch, elapsed_before_dispatch):
    monkeypatch.setattr("ouroboros.config.get_task_abs_ceiling_sec", lambda: 21_600)
    elapse_during_review_preparation(monkeypatch, elapsed_before_dispatch)

    run_review_request(
        _agent_request(), slots=[_agent_slot(timeout_sec=None)],
        drive_root=tmp_path, llm=FakeLLM(),
    )

    assert fake_route.instances[0].start_requests[0]["maxSeconds"] == 21_600 - elapsed_before_dispatch

def test_task_metadata_deadline_narrows_session_engine_horizon(
    tmp_path, fake_route, monkeypatch,
):
    from datetime import datetime, timedelta, timezone

    monkeypatch.setattr("ouroboros.config.get_finalization_grace_sec", lambda: 0)
    ctx = SimpleNamespace(
        task_id="t-agent", event_queue=None, pending_events=[],
        task_metadata={
            "deadline_at": (datetime.now(timezone.utc) + timedelta(seconds=300)).isoformat(),
        },
    )
    run_review_request(
        _agent_request(), slots=[_agent_slot(timeout_sec=None)],
        drive_root=tmp_path, llm=FakeLLM(), usage_ctx=ctx,
    )

    # The horizon is the ceiling of the seconds left; a coarse clock (Windows CI)
    # can leave a sub-second remainder after the 300 s the test just added, so
    # the ceiling may read 301 — one second, never a wider horizon.
    assert 1 <= fake_route.instances[0].start_requests[0]["maxSeconds"] <= 301

def test_light_extraction_transport_is_narrowed_by_the_request_deadline(monkeypatch):
    from datetime import datetime, timedelta, timezone

    monkeypatch.setenv("OUROBOROS_FINALIZATION_GRACE_SEC", "1")
    llm = FakeLLM(reply="[]")
    deadline = (datetime.now(timezone.utc) + timedelta(seconds=5)).isoformat()
    text, method, _usage = canonicalize_session_verdict(
        "narrative: clean",
        conformance_passed=False,
        llm=llm,
        deadline_at=deadline,
    )
    assert method == "light_model_extraction" and text == "[]"
    assert 0 < llm.calls[0]["timeout"] <= 4.1

def test_spent_owner_deadline_skips_light_model_extraction():
    from ouroboros.review_execution import _extract_verdict_via_light_model

    class NeverCalled:
        def chat(self, **_kwargs):
            raise AssertionError("spent deadline must not dispatch extraction")

    canonical, usage = _extract_verdict_via_light_model(
        "narrative", llm=NeverCalled(), deadline_at="2000-01-01T00:00:00Z",
    )

    assert canonical is None
    assert usage["reason_code"] == "deadline_exhausted"
    assert usage["dispatch"] == "not_dispatched"

def test_reserve_only_owner_window_skips_light_model_extraction(monkeypatch):
    from datetime import datetime, timedelta, timezone
    from ouroboros.review_execution import _extract_verdict_via_light_model

    monkeypatch.setenv("OUROBOROS_FINALIZATION_GRACE_SEC", "120")

    class NeverCalled:
        def chat(self, **_kwargs):
            raise AssertionError("reserve-only owner window must not dispatch extraction")

    deadline = (datetime.now(timezone.utc) + timedelta(seconds=5)).isoformat()
    canonical, usage = _extract_verdict_via_light_model(
        "narrative", llm=NeverCalled(), deadline_at=deadline,
    )

    assert canonical is None
    assert usage["reason_code"] == "deadline_exhausted"
    assert usage["dispatch"] == "not_dispatched"

def test_multi_model_wrapper_preserves_typed_refusal_into_skill_actor_record():
    from ouroboros.tools.review import _parse_model_response
    from ouroboros.triad_review import parse_seat_answers

    envelope = _parse_model_response("claude-fable-5", {
        "error": "Error: route unavailable",
        "slot_id": "skill-slot-1",
        "failure_code": "agent_session_route_unavailable",
        "reset_at": "2030-01-01T00:00:00Z",
        "http_status": 429,
        "transport_status": "unavailable",
    }, None)
    parsed = parse_seat_answers({"results": [envelope]}, {})

    assert envelope["failure_code"] == "agent_session_route_unavailable"
    actor = parsed.actor_records[0].to_dict()
    assert actor["slot_id"] == "skill-slot-1"
    assert actor["failure_code"] == "agent_session_route_unavailable"
    assert actor["reset_at"] == "2030-01-01T00:00:00Z"
    assert actor["http_status"] == 429
    assert actor["transport_status"] == "unavailable"

def test_terminal_read_transport_failure_reuses_started_run(tmp_path, fake_route):
    """A run accepted by Claudexor must not be posted a second time when its
    first terminal read is temporarily unavailable."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    fake_route.poll_error = ClaudexorUnavailable("daemon_unreachable", "boom", status_code=0)
    result = run_review_request(_agent_request(), slots=[_agent_slot()],
                                drive_root=tmp_path, llm=FakeLLM())
    assert result.actors[0]["status"] == "ok"
    assert sum(len(inst.start_requests) for inst in fake_route.instances) == 1
    assert sum(len(inst.run_gets) for inst in fake_route.instances) == 2

def test_stale_retry_token_cannot_be_reinterpreted_as_fresh_review(
    tmp_path, fake_route,
):
    """A missing durable invocation is custody loss, even with time left."""
    from ouroboros.review_execution import ReviewRouteUnavailable

    state = {"pending_invocation_id": "stale-token"}
    with pytest.raises(ReviewRouteUnavailable) as raised:
        _run_session_directly(
            tmp_path, retry_state=state, operation_id="op-stale",
        )

    assert raised.value.code == "review_custody_lost"
    gateway = fake_route.instances[-1] if fake_route.instances else None
    if gateway is not None:
        assert gateway.start_requests == []
        assert gateway.registrations == []

def test_failed_pending_invocation_checkpoint_refuses_provider_post(
    tmp_path, fake_route,
):
    from ouroboros.review_execution import ReviewRouteUnavailable

    state = {}

    def _fail(_invocation_id):
        raise OSError("ledger unavailable")

    with pytest.raises(ReviewRouteUnavailable) as raised:
        _run_session_directly(
            tmp_path,
            retry_state=state,
            pending_invocation_checkpoint=_fail,
        )

    assert raised.value.code == "review_custody_checkpoint_unwritable"
    gateway = fake_route.instances[-1]
    assert gateway.start_requests == []
    assert gateway.removals == []
    assert state == {}


@pytest.mark.parametrize("serving", ["store-a", "store-b"])
def test_pending_recovery_replays_its_key_only_into_the_recording_store(tmp_path, fake_route, monkeypatch, serving):
    """Engine keys live per store: a replaced store never receives the recorded key before any paid
    stamp; the recording store answers it, and STARTED binds the store the replay's receipt names."""
    from ouroboros.review_execution import ReviewRouteUnavailable

    invocation_id = "inv-store-bound"
    _record_pending_review_invocation(tmp_path, invocation_id=invocation_id, daemon_store_id="store-a")
    start = fake_route.start_run
    monkeypatch.setattr(fake_route, "store_identity", serving, raising=False)
    monkeypatch.setattr(fake_route, "start_run", lambda self, request, **kw: {**start(self, request, **kw), "storeId": serving})
    state = {"pending_invocation_id": invocation_id}
    if serving == "store-b":
        with pytest.raises(ReviewRouteUnavailable) as raised:
            _run_session_directly(tmp_path, retry_state=state)
        assert raised.value.code == "invocation_store_unproven"
        assert not [key for gateway in fake_route.instances for key in gateway.start_keys]
        assert state == {"pending_invocation_id": invocation_id}
        return
    result = _run_session_directly(tmp_path, retry_state=state)
    assert result["idempotent_recovery"] is True
    assert [key for gateway in fake_route.instances for key in gateway.start_keys] == [invocation_id]
    custody._CUSTODY.clear()
    assert custody.replay(tmp_path)[result["run_id"]].daemon_store_id == "store-a"

def test_a_lost_review_start_is_never_replayed_into_a_replacement_that_names_no_store(tmp_path, fake_route, monkeypatch):
    """The first POST's reply is lost in a named store: the request row keeps the handshake's
    identity, so a replacement naming none is not shown to hold the key and nothing is re-sent."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.review_execution import ReviewRouteUnavailable

    monkeypatch.setattr(fake_route, "store_identity", "store-a", raising=False)
    fake_route.start_error = ClaudexorUnavailable("daemon_unreachable", "the reply was lost", status_code=0)
    state = {}
    with pytest.raises(ClaudexorUnavailable):
        _run_session_directly(tmp_path, retry_state=state)
    token = state["pending_invocation_id"]
    assert custody.invocation_record(tmp_path, token)["handshake_store_id"] == "store-a"
    monkeypatch.setattr(fake_route, "store_identity", "", raising=False)
    with pytest.raises(ReviewRouteUnavailable) as raised:
        _run_session_directly(tmp_path, retry_state=state)
    assert raised.value.code == "invocation_store_unproven"
    assert [key for gateway in fake_route.instances for key in gateway.start_keys] == [token]


def test_pending_recovery_refuses_foreign_owner_before_gateway(tmp_path, fake_route):
    from ouroboros.review_execution import ReviewRouteUnavailable

    invocation_id = "inv-foreign-pending"
    _record_pending_review_invocation(
        tmp_path, invocation_id=invocation_id, task_id="another-task",
    )
    state = {"pending_invocation_id": invocation_id}
    before = len(fake_route.instances)

    with pytest.raises(ReviewRouteUnavailable) as excinfo:
        _run_session_directly(tmp_path, task_id="t-b", retry_state=state)

    assert excinfo.value.code == "review_recovery_ownership_unverified"
    assert len(fake_route.instances) == before
    assert state == {"pending_invocation_id": invocation_id}

@pytest.mark.parametrize("invalid_field", ["route_pool", "access"])
def test_pending_recovery_refuses_malformed_stored_request_before_gateway(
    tmp_path, fake_route, invalid_field,
):
    from ouroboros.review_execution import ReviewRouteUnavailable

    invocation_id = f"inv-malformed-{invalid_field}"
    route_id = "fake-review"
    request = {
        "prompt": "review this",
        "instructions": "stored review instructions",
        "authPreference": "subscription",
        "mode": "ask",
        "access": "readonly",
        "scope": {"kind": "project", "root": "/tmp/fake-repo"},
        "harnesses": [route_id],
        "primaryHarness": route_id,
        "maxSeconds": 30,
    }
    if invalid_field == "route_pool":
        request["harnesses"] = ["different-route"]
    else:
        request["access"] = "workspace_write"
    _record_pending_review_invocation(
        tmp_path, invocation_id=invocation_id, request=request,
    )
    state = {"pending_invocation_id": invocation_id}
    before = len(fake_route.instances)

    with pytest.raises(ReviewRouteUnavailable) as excinfo:
        _run_session_directly(tmp_path, retry_state=state)

    assert excinfo.value.code == "review_recovery_request_invalid"
    assert len(fake_route.instances) == before
    assert state == {"pending_invocation_id": invocation_id}

def test_real_api_and_session_dispatch_each_fire_the_captured_stamp_once(
    tmp_path, fake_route,
):
    session_stamps = []
    session_ctx = SimpleNamespace(_review_paid_stamp=lambda: session_stamps.append("session"))
    run_review_request(_agent_request(), slots=[_agent_slot()], drive_root=tmp_path,
                       llm=FakeLLM(), usage_ctx=session_ctx)
    assert session_stamps == ["session"]

    api_stamps = []
    api_ctx = SimpleNamespace(_review_paid_stamp=lambda: api_stamps.append("api"))
    llm = AccountedFakeLLM(tmp_path / "api")
    run_review_request(_agent_request(), slots=[_agent_slot(route=ReviewRouteKind.API_CHAT)],
                       drive_root=tmp_path / "api", llm=llm, usage_ctx=api_ctx)
    assert api_stamps == ["api"] and len(llm.calls) == 1

def test_mixed_panel_shares_one_idempotent_wave_stamp(tmp_path, fake_route):
    from ouroboros.review_dispatch import ReviewPaidStamp

    writes = []
    ctx = SimpleNamespace(_review_paid_stamp=ReviewPaidStamp(lambda: writes.append("paid")))
    llm = AccountedFakeLLM(tmp_path)
    run_review_request(
        _agent_request(),
        slots=[
            _agent_slot(slot_id="session-slot"),
            _agent_slot(slot_id="api-slot", route=ReviewRouteKind.API_CHAT),
        ],
        drive_root=tmp_path, llm=llm, usage_ctx=ctx,
    )
    assert writes == ["paid"]
    assert len(llm.calls) == 1 and len(fake_route.instances[0].start_requests) == 1

def test_missing_api_transport_refuses_before_paid_stamp(tmp_path, fake_route):
    stamps = []
    ctx = SimpleNamespace(_review_paid_stamp=lambda: stamps.append("paid"))
    result = run_review_request(
        _agent_request(), slots=[_agent_slot(route=ReviewRouteKind.API_CHAT)],
        drive_root=tmp_path, llm=SimpleNamespace(), usage_ctx=ctx,
    )
    assert result.actors[0]["status"] == "error"
    assert "api_chat client exposes no callable transport" in result.actors[0]["error"]
    assert stamps == []

def test_callable_api_refusal_before_physical_attempt_stays_unpaid(tmp_path, fake_route):
    stamps = []

    class RefusingLLM:
        def chat(self, **_kwargs):
            raise RuntimeError("route resolution failed before provider send")

    ctx = SimpleNamespace(_review_paid_stamp=lambda: stamps.append("paid"))
    result = run_review_request(
        _agent_request(), slots=[_agent_slot(route=ReviewRouteKind.API_CHAT)],
        drive_root=tmp_path, llm=RefusingLLM(), usage_ctx=ctx,
    )
    assert result.actors[0]["status"] == "error"
    assert "route resolution failed" in result.actors[0]["error"]
    assert stamps == []

def test_api_review_rechecks_owner_deadline_at_physical_boundary(tmp_path, fake_route, monkeypatch):
    from ouroboros.review_execution import (
        ApiChatReviewExecutor, ReviewAssignment, ReviewRouteUnavailable,
    )

    llm = FakeLLM()
    executor = ApiChatReviewExecutor(
        ReviewAssignment(
            request=_agent_request(deadline_at="2000-01-01T00:00:00Z"),
            slot=_agent_slot(route=ReviewRouteKind.API_CHAT),
            custody_root=tmp_path,
        ),
        llm=llm,
    )
    # Stand in for a long prompt/render/persistence phase. The final check is
    # deliberately after `_kwargs()` and immediately before `chat`.
    monkeypatch.setattr(executor, "_kwargs", lambda: {"messages": [], "model": "fake"})

    with pytest.raises(ReviewRouteUnavailable) as caught:
        executor.execute()
    assert caught.value.code == "deadline_exhausted"
    assert llm.calls == []

def test_api_review_does_not_stamp_pre_dispatch_released_capture(
    tmp_path, fake_route,
):
    from ouroboros.usage_accounting import PhysicalAttemptCapture
    from ouroboros.review_execution import (
        ApiChatReviewExecutor, ReviewAssignment,
    )

    stamps = []

    class ReleasedBeforeSend:
        def chat(self, **_kwargs):
            error = RuntimeError("request preparation failed")
            error.physical_attempt_capture = PhysicalAttemptCapture(
                attempt_id="attempt-released", model="fake", provider="test",
                state="released", candidate_measurement_kind="opaque",
            )
            raise error

    executor = ApiChatReviewExecutor(
        ReviewAssignment(
            request=_agent_request(),
            slot=_agent_slot(route=ReviewRouteKind.API_CHAT),
            custody_root=tmp_path,
            dispatch_stamp=lambda: stamps.append("paid"),
        ),
        llm=ReleasedBeforeSend(),
    )

    with pytest.raises(RuntimeError, match="request preparation failed"):
        executor.execute()
    assert stamps == []

def test_api_review_does_not_dispatch_inside_finalization_reserve(
    tmp_path, fake_route, monkeypatch,
):
    from datetime import datetime, timedelta, timezone
    from ouroboros.review_execution import (
        ApiChatReviewExecutor, ReviewAssignment, ReviewRouteUnavailable,
    )

    monkeypatch.setenv("OUROBOROS_FINALIZATION_GRACE_SEC", "120")
    deadline = (datetime.now(timezone.utc) + timedelta(seconds=5)).isoformat()
    llm = FakeLLM()
    executor = ApiChatReviewExecutor(
        ReviewAssignment(
            request=_agent_request(deadline_at=deadline),
            slot=_agent_slot(route=ReviewRouteKind.API_CHAT),
            custody_root=tmp_path,
        ),
        llm=llm,
    )
    monkeypatch.setattr(executor, "_kwargs", lambda: {"messages": [], "model": "fake"})

    with pytest.raises(ReviewRouteUnavailable) as caught:
        executor.execute()
    assert caught.value.code == "deadline_exhausted"
    assert llm.calls == []

def test_api_transport_fires_at_the_same_physical_boundary(tmp_path, fake_route):
    """The panel is stamped as paid once, where the call's send crosses."""
    from ouroboros import usage_accounting as ua

    stamps, calls = [], []
    request = ua.AttemptRequest(model="local-review-test", provider="local", reservation_usd=0.0,
                                drive_root=tmp_path, task_id="review", root_task_id="review")

    def send():
        return {"content": "[]"}, {"prompt_tokens": 0, "completion_tokens": 0}

    def chat(**kwargs):
        calls.append(kwargs)
        return ua.execute_physical_attempt(request, send)

    ctx = SimpleNamespace(_review_paid_stamp=lambda: stamps.append("paid"))
    result = run_review_request(
        _agent_request(), slots=[_agent_slot(route=ReviewRouteKind.API_CHAT)], drive_root=tmp_path,
        llm=SimpleNamespace(chat=chat), usage_ctx=ctx,
    )
    assert result.actors[0]["status"] == "ok"
    assert stamps == ["paid"] and len(calls) == 1

@pytest.mark.parametrize("client", [SimpleNamespace(), SimpleNamespace(chat="not a call")], ids=["none", "not-callable"])
def test_a_client_that_cannot_chat_is_refused_before_anything_is_prepared_or_paid(
    tmp_path, fake_route, monkeypatch, client,
):
    from ouroboros.review_execution import ApiChatReviewExecutor

    stamps = []
    monkeypatch.setattr(ApiChatReviewExecutor, "_kwargs", lambda self: pytest.fail("prepared for a client that cannot send"))
    result = run_review_request(
        _agent_request(), slots=[_agent_slot(route=ReviewRouteKind.API_CHAT)], drive_root=tmp_path,
        llm=client, usage_ctx=SimpleNamespace(_review_paid_stamp=lambda: stamps.append("paid")),
    )
    [actor] = result.actors
    assert actor["status"] == "error" and "api_chat client exposes no callable transport" in actor["error"]
    assert stamps == []

def test_session_stamp_precedes_durable_start_request(
    tmp_path, fake_route, monkeypatch,
):
    stamped = threading.Event()
    original = custody.record_start_requested

    def checked_record(*args, **kwargs):
        assert stamped.is_set(), "orphan recovery may POST as soon as this row exists"
        return original(*args, **kwargs)

    monkeypatch.setattr(custody, "record_start_requested", checked_record)
    ctx = SimpleNamespace(_review_paid_stamp=stamped.set)
    run_review_request(_agent_request(), slots=[_agent_slot()], drive_root=tmp_path,
                       llm=FakeLLM(), usage_ctx=ctx)
    assert stamped.is_set()

def test_session_strict_wallet_refusal_blocks_start_request(tmp_path, fake_route):
    from ouroboros.review_dispatch import ReviewPaidStamp

    def refuse():
        raise RuntimeError("acceptance wallet unavailable")

    ctx = SimpleNamespace(
        _review_paid_stamp=ReviewPaidStamp(refuse, fail_closed=True),
    )
    result = run_review_request(
        _agent_request(), slots=[_agent_slot()], drive_root=tmp_path,
        llm=FakeLLM(), usage_ctx=ctx,
    )

    assert result.actors[0]["status"] == "error"
    assert "acceptance wallet unavailable" in result.actors[0]["error"]
    assert fake_route.instances[0].start_requests == []

def _review_start_after_caller_returns(tmp_path, fake_route, monkeypatch, *, expired):
    import time
    from ouroboros import model_wait, review_custody, review_execution, review_substrate, review_wave

    entered, release = threading.Event(), threading.Event()
    closed = threading.Event()
    find_project = FakeGateway.find_project_id
    start_run = FakeGateway.start_run
    original_close = FakeGateway.close
    start_observed = review_wave.start_observed
    clock_start = time.monotonic()
    stamps, posts, workers = [], [], []
    ctx = SimpleNamespace(_review_paid_stamp=lambda: stamps.append("captured"))

    def logical_now(*_args):
        return clock_start + (1.0 if expired and entered.is_set() else 0.0)

    for module in (model_wait, review_custody, review_execution, review_substrate):
        monkeypatch.setattr(module, "monotonic_now", logical_now)

    def delayed_find(self, root):
        if expired:
            entered.set()
            assert release.wait(10)
        return find_project(self, root)

    def observed_start(self, request, **kwargs):
        posts.append((ctx._review_paid_stamp is None, tuple(stamps)))
        return start_run(self, request, **kwargs)

    def observed_close(self):
        original_close(self)
        closed.set()

    # Join the real worker's future: gateway close can precede actor publication.
    def observed_worker(fn, *args, **kwargs):
        if kwargs.get("name") != "ouroboros-review-scope_review-scope_slot_1":
            return start_observed(fn, *args, **kwargs)

        def run_after_restore(*args):
            # In the positive case even construction of the worker's assignment
            # must read the captured stamp, after the caller's context is cleared.
            entered.set()
            assert release.wait(10)
            return fn(*args)

        worker = start_observed(fn if expired else run_after_restore, *args, **kwargs)
        workers.append(worker)
        return worker

    monkeypatch.setattr(FakeGateway, "find_project_id", delayed_find)
    monkeypatch.setattr(FakeGateway, "start_run", observed_start)
    monkeypatch.setattr(FakeGateway, "close", observed_close)
    monkeypatch.setattr(review_wave, "start_observed", observed_worker)
    # A spent caller drain leaves the live slot alone. In the expired case,
    # keep the old stimulus: logical expiry once the worker reaches preparation.
    request = _agent_request(
        task_id="t-expired-stamp" if expired else "t-late-stamp",
        drain_deadline=None if expired else time.monotonic(),
    )
    slot = _agent_slot(timeout_sec=0.02 if expired else 10.0)
    key = review_custody._attempt_key(request, slot)
    try:
        result = run_review_request(
            request, slots=[slot], drive_root=tmp_path, llm=FakeLLM(), usage_ctx=ctx,
        )
        assert entered.wait(10), "the review worker never reached the held launch path"
        with review_custody._ACTIVE_LOCK:
            entry = review_custody._ACTIVE[key]
        observer = result.actors[0]
        assert observer["operation_id"] == entry.operation_id
        assert observer["operation_state"] == ("in_flight" if expired else "pending_dispatch")
        assert stamps == posts == []
    finally:
        ctx._review_paid_stamp = None  # mirrors review_skill's finally restoration
        release.set()
        for worker in workers:
            worker.result(timeout=10)

    assert len(workers) == 1 and closed.is_set()
    with review_custody._ACTIVE_LOCK:
        assert key not in review_custody._ACTIVE
    assert entry.actor.operation_id == observer["operation_id"]
    starts = [start for gateway in fake_route.instances for start in gateway.start_requests]
    return entry.actor, stamps, posts, starts


def test_late_worker_uses_its_captured_stamp_after_caller_restores_context(
    tmp_path, fake_route, monkeypatch,
):
    actor, stamps, posts, starts = _review_start_after_caller_returns(
        tmp_path, fake_route, monkeypatch, expired=False,
    )
    assert len(starts) == 1 and actor.status == "ok"
    assert stamps == ["captured"]
    assert posts == [(True, ("captured",))], "one late POST must see the restored caller and its own stamp"


def test_expired_worker_does_not_stamp_or_start_after_caller_restores_context(
    tmp_path, fake_route, monkeypatch,
):
    actor, stamps, posts, starts = _review_start_after_caller_returns(
        tmp_path, fake_route, monkeypatch, expired=True,
    )
    assert stamps == posts == starts == []
    assert (actor.failure_code, actor.operation_state) == ("deadline_exhausted", "not_dispatched")

def test_degraded_row_status_reaches_the_engine_whose_refusal_stays_typed(tmp_path, fake_route):
    """cx-delegation sprint (owner 7=A, «статус обманывает»): the doctor's
    aggregate row status is no longer a pre-POST refusal — for review slots
    too, since route_health is deliberately ONE reader. The request reaches
    the engine; the ENGINE's typed refusal rides the slot, and there is still
    never a silent fallback onto the api route."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    fake_route.catalog_entry["status"] = "degraded"
    fake_route.start_error = ClaudexorUnavailable(
        "credential_pool_exhausted", "engine typed refusal: pool exhausted",
        status_code=422)
    llm = FakeLLM()
    result = run_review_request(_agent_request(), slots=[_agent_slot()],
                                drive_root=tmp_path, llm=llm)
    starts = [r for inst in fake_route.instances for r in inst.start_requests]
    assert len(starts) == 1  # the start attempt was actually posted
    actor = result.actors[0]
    assert actor["status"] == "error"
    assert "engine typed refusal: pool exhausted" in actor["error"]
    assert llm.calls == []  # never a silent fallback onto the api route

def test_owner_disabled_route_refusal_carries_its_typed_code(tmp_path, fake_route):
    """The remaining pre-POST row refusal is the OWNER's settings toggle
    (`enabled=false` — routing excludes it regardless of doctor status), and it
    still rides ReviewRouteUnavailable with a machine-readable `.code` (the
    rotation sprint's quorum classification keys on failure codes; a bare
    RuntimeError is invisible to it). The aggregate doctor status alone no
    longer refuses (owner 7=A)."""
    from ouroboros.review_execution import ReviewRouteUnavailable

    fake_route.catalog_entry["status"] = "unavailable"
    fake_route.catalog_entry["enabled"] = False
    with pytest.raises(ReviewRouteUnavailable) as excinfo:
        _run_session_directly(tmp_path)
    assert excinfo.value.code == "route_disabled"
    assert not any(inst.start_requests for inst in fake_route.instances)


@pytest.mark.parametrize("telemetry_case", [
    "missing_file", "malformed_yaml", "known_exact",
])
def test_final_route_observation_absence_is_disclosed_without_discarding_the_verdict(
    tmp_path, monkeypatch, fake_route, telemetry_case,
):
    from ouroboros.reviewer_slot_config import record_reviewer_slot_executions, reviewer_slot_last_executions

    monkeypatch.setattr("ouroboros.config.DATA_DIR", tmp_path / "canonical-data")
    run_dir = tmp_path / "engine-run"
    final = run_dir / "final"
    final.mkdir(parents=True)
    observed_route = "other-route" if telemetry_case == "known_off_pin" else "fake-review"
    telemetry = {"run_id": "run-1", "final_attempt_id": "a02", "attempts": [
        {"attempt_id": "a01", "harness_id": "earlier-route", "observed_model": "earlier-model"},
        {"attempt_id": "a02", "harness_id": observed_route,
         "observed_model": "fake-small", "profile_id": "observed-profile"},
    ]}
    if telemetry_case == "old_without_final_id":
        telemetry.pop("final_attempt_id")
    if telemetry_case != "missing_file":
        raw = "bad: [" if telemetry_case == "malformed_yaml" else json.dumps(telemetry)
        (final / "telemetry.yaml").write_text(raw, encoding="utf-8")
    # The transport supplies only the summary; the real reader sees the file above.
    fake_route.run_dir = None
    from tests._contributor_packet_shared import _coupling_matrix
    fake_route.detail = _terminal_detail(json.dumps({"findings": _coupling_matrix("route reviewed")}),
                                         conformance="passed")
    fake_route.detail["summary"].update(
        runDir=str(run_dir), harnesses=["fake-review"], effectiveAccess="readonly",
        route={"harnessId": "earlier-route", "observedModel": "earlier-model", "verified": True},
        authRoute={"profileId": "earlier-profile"},
    )
    slot = _agent_slot(model="fake-review=fake-small", session_target="fake-review=fake-small")
    llm = FakeLLM()
    result = run_review_request(_agent_request(), slots=[slot], drive_root=tmp_path, llm=llm)
    actor = result.actors[0]
    usage = actor["usage"]
    deltas = usage.get("capability_delta", [])
    unknown = telemetry_case in {"missing_file", "old_without_final_id", "malformed_yaml"}
    expected = (["session_route_observation_unavailable"] if unknown else
                ["session_ran_off_pinned_route"] if telemetry_case == "known_off_pin" else [])
    assert [row["reason"] for row in deltas] == expected
    assert actor["status"] == "ok" and result.aggregate_signal == "PASS"
    assert usage["delegated_route"] == ("" if unknown else observed_route)
    assert usage["resolved_model"] == ("" if unknown else "fake-small")
    assert usage["applied_profile"] == ("" if unknown else "observed-profile")
    assert not llm.calls
    assert sum(len(g.start_requests) for g in fake_route.instances) == 1
    assert not any(g.cancels for g in fake_route.instances)
    events = [json.loads(line) for line in (tmp_path / "logs" / "events.jsonl").read_text().splitlines()]
    disclosures = [row for row in events if row.get("type") == "review_slot_capability_delta"]
    assert len(disclosures) == bool(expected)
    if expected:
        assert disclosures[0]["deltas"] == deltas
    record_reviewer_slot_executions("scope_review", [SimpleNamespace(**actor)], {slot.slot_id: slot})
    projection = reviewer_slot_last_executions()[slot.slot_id]
    assert projection["capability_delta"] == deltas
    assert projection["effective"]["model"] == usage["resolved_model"]


def _seat(target):
    return SimpleNamespace(model=target, session_target=target)


def test_review_seat_identity_for_family_and_native_rows():
    """A family seat compares the member its attempt recorded sending (``observed_attempt``), never the selector;
    a native seat compares itself exactly as before."""
    from ouroboros.review_execution import session_identity_deltas

    facts = {"effective_route_ids": ["agy"], "route_id": "agy", "model": "gemini-4-neon-high"}
    asked = {"harness_id": "agy", "requested_model": "family/gemini-4-neon"}
    sent = {**asked, "submitted_model": "gemini-4-neon-high"}
    assert session_identity_deltas(_seat("agy=family/gemini-4-neon"), {**facts, "observed_attempt": sent}) == []
    [unrecorded] = session_identity_deltas(_seat("agy=family/gemini-4-neon"), {**facts, "observed_attempt": asked})
    assert unrecorded["reason"] == "family_member_not_recorded"
    [unasked] = session_identity_deltas(_seat("agy=family/gemini-4-neon"), facts)
    assert unasked["reason"] == "family_request_not_recorded", "no attempt facts: nothing credits the family"
    [differs] = session_identity_deltas(_seat("agy=family/gemini-4-neon"),
                                        {**facts, "model": "gemini-4-flash", "observed_attempt": sent})
    assert (differs["reason"], differs["requested"], differs["submitted"], differs["effective"]) == (
        "family_member_differs", "model family/gemini-4-neon", "model gemini-4-neon-high", "model gemini-4-flash")
    assert session_identity_deltas(_seat("agy=gemini-4-neon-high"), facts) == [], "a native exact pin is unchanged"
    [native] = session_identity_deltas(_seat("agy=gemini-4-neon-low"), facts)
    assert native["reason"] == "session_route_resolves_its_own_model"
