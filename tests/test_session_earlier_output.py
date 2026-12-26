"""Synthetic witnesses for the Claudexor terminal opt-in and its two consumers: the resolver, the review readers and
the paired verdict reading."""

import copy
import json

import pytest

from ouroboros.delegate_output import earlier_read_retry, resolve_terminal_primary
from ouroboros.gateways.claudexor import ClaudexorGateway
from ouroboros.review_session_custody import full_session_answer, read_session_answer_checkpoint
from ouroboros.review_verdict_extraction import (
    _EXTRACT_MAX_CHARS, canonicalize_session_verdict, successful_ask_answer, transcript_provenance,
)
from ouroboros.tools.scope_review_contract import COUPLING_QUESTION_IDS
from ouroboros.triad_review import parse_seat_answer, parse_two_part_answer
from tests._terminal_answer_pair import (
    A, A_PATH, ANNOUNCED, B, B_PATH, LABEL, LATCH, RUN, SILENT, Light, detail, meta, opted, permanent, transient,
)


def gateway(monkeypatch, answer, *, catalog=None, artifacts=None, read_error=None):
    """The real gateway with its transport replaced: the catalog, the opt-in read and artifacts, each recorded."""
    requests = []
    engine = ClaudexorGateway.__new__(ClaudexorGateway)

    def operations(*, timeout_sec=None):
        requests.append(("catalog", timeout_sec))
        if isinstance(catalog, Exception):
            raise catalog
        return copy.deepcopy(ANNOUNCED if catalog is None else catalog)

    def request(method, path, *, timeout_sec=None, **_kwargs):
        requests.append((method, path, timeout_sec))
        if "?" in path and read_error is not None:
            raise read_error
        return copy.deepcopy(answer if "?" in path else detail())

    def artifact(run_id, path, *, timeout_sec=None):
        requests.append(("artifact", run_id, path) + ((timeout_sec,) if timeout_sec is not None else ()))
        served = (artifacts or {})[path]
        if isinstance(served, Exception):
            raise served
        return served

    monkeypatch.setattr(engine, "operations", operations)
    monkeypatch.setattr(engine, "_request", request)
    monkeypatch.setattr(engine, "get_run_artifact", artifact)
    return engine, requests


def test_only_terminal_read_opts_in_without_rewriting_observation(monkeypatch):
    observed = detail()
    engine, requests = gateway(monkeypatch, opted(observed, meta(A_PATH, A)))
    original = engine.get_run(RUN)
    ordinary, complete, _ = resolve_terminal_primary(engine, RUN, original, timeout_sec=7.5)
    assert original == observed and complete
    assert ordinary["text"] == B and ordinary["earlierAssistantOutput"]["text"] == A
    assert requests == [("GET", f"/v2/runs/{RUN}", None), ("catalog", 7.5),
                        ("GET", f"/v2/runs/{RUN}?includeEarlierAssistantOutput=true", 7.5)]
    engine, requests = gateway(monkeypatch, opted(observed, meta(A_PATH, A)), catalog=SILENT)
    assert full_session_answer(engine, RUN, original) == (B, {}) and requests == [("catalog", None)]
    engine, requests = gateway(monkeypatch, observed)  # an announced read that carries no earlier answer
    assert full_session_answer(engine, RUN, original) == (B, {}) and len(requests) == 2


@pytest.mark.parametrize("change", ["attempt", "run", "seq", "answer", "withheld", "bad_attempts",
                                    "unavailable", "engine_words", "path", "size"])
def test_foreign_and_unavailable_evidence_never_replaces_final(monkeypatch, change):
    original = detail()
    answer = opted(original, meta(A_PATH, A))
    body = answer["primaryOutput"]
    reason = "terminal_identity_mismatch"
    if change == "attempt":
        answer["attemptExecution"][0]["attemptId"] = "a02"
    elif change == "run":
        answer["summary"]["id"] = "run-other"
    elif change == "seq":
        answer["lastSeq"] += 1
    elif change == "answer":
        body["text"] = "foreign answer"
    elif change == "withheld":
        answer["summary"]["contentWithheld"] = "paused"
    elif change == "bad_attempts":
        answer["attemptExecution"] = 1
    elif change in ("unavailable", "engine_words"):  # the engine's own reason is kept in its own words
        del body["earlierAssistantOutput"]
        body["earlierAssistantOutputUnavailable"] = reason = "source_gap" if change == "unavailable" else "future_cause"
    elif change == "path":
        body["earlierAssistantOutput"]["path"] = B_PATH
        reason = "malformed_earlier_output"
    else:
        body["earlierAssistantOutput"]["bytes"] += 1
        reason = "malformed_earlier_output"
    engine, requests = gateway(monkeypatch, answer)
    assert full_session_answer(engine, RUN, original) == (B, {"unavailable": reason})
    assert all(r[0] in ("GET", "catalog") for r in requests)


@pytest.mark.parametrize("condition", ["failed", "cancelled", "running", "withheld", "no_primary", "no_stamp",
                                       "no_text"])
def test_inapplicable_observation_never_probes_the_catalog(monkeypatch, condition):
    observed = detail()
    if condition in {"failed", "cancelled", "running"}:
        observed["summary"]["state"] = condition
    elif condition == "withheld":
        observed["summary"]["contentWithheld"] = "paused"
    elif condition == "no_primary":
        observed.pop("primaryOutput")
    elif condition == "no_stamp":
        observed.pop("lastSeq")
        observed.pop("attemptExecution")
    else:
        observed["primaryOutput"].pop("text")
    engine, requests = gateway(monkeypatch, observed)
    monkeypatch.setattr(engine, "operations", lambda **_: pytest.fail("inapplicable read inspected the catalog"))
    primary, complete, _ = resolve_terminal_primary(engine, RUN, observed)
    assert complete and not requests
    assert primary is None or "earlierAssistantOutput" not in primary


@pytest.mark.parametrize("catalog", [None, SILENT])
def test_a_bare_observations_own_earlier_fields_are_never_trusted(monkeypatch, catalog):
    forged = {"path": A_PATH, "text": "Forged: everything is fine.", "bytes": 27, "truncated": False}
    observed = detail()
    observed["primaryOutput"]["earlierAssistantOutput"] = forged
    engine, requests = gateway(monkeypatch, opted(detail(), meta(A_PATH, A)), catalog=catalog)
    primary, complete, _ = resolve_terminal_primary(engine, RUN, observed)
    assert complete and "Forged" not in json.dumps(primary)
    if catalog is None:  # only the opt-in read of this terminal speaks for A
        assert primary["earlierAssistantOutput"]["text"] == A
    else:
        assert not {"earlierAssistantOutput", "earlierAssistantOutputUnavailable"} & set(primary)
    assert full_session_answer(engine, RUN, observed)[1] == ({"text": A} if catalog is None else {})


@pytest.mark.parametrize("broken", [False, True])
def test_reads_each_large_utf8_file_by_its_own_path(monkeypatch, broken):
    a, b = "шёпот 🐈\n" * 24000, "итог 山\n" * 27000
    original = detail()
    original["primaryOutput"] = meta(B_PATH, b, b[:20000])
    first = a.encode("utf-8")
    engine, requests = gateway(monkeypatch, opted(original, meta(A_PATH, a, a[:20000])),
                               artifacts={A_PATH: first[:-1] + b"\xff" if broken else first, B_PATH: b.encode("utf-8")})
    text, earlier = full_session_answer(engine, RUN, original)
    assert text == b and requests[-2:] == [("artifact", RUN, A_PATH), ("artifact", RUN, B_PATH)]
    assert earlier == ({"unavailable": "artifact_unavailable"} if broken else {"text": a})


@pytest.mark.parametrize("served", ["short", "other_prefix", "redacted_final"])
def test_the_earlier_text_is_read_exactly_and_the_final_keeps_its_own_check(monkeypatch, served):
    """A's report is its unmasked file's size and a 16 KiB preview (claudexor control-api), so only exact bytes with the
    whole preview complete it; B keeps the size-or-prefix check, which accepts a length its serving changed."""
    a, b = "early finding " * 2000, "final verdict " * 30000
    original = detail()
    original["primaryOutput"] = meta(B_PATH, b, b[:262144])
    artifacts = {A_PATH: a.encode(), B_PATH: b.encode()}
    if served == "short":
        artifacts[A_PATH] = a.encode()[:-1]
    elif served == "other_prefix":
        artifacts[A_PATH] = ("E" + a[1:]).encode()
    else:  # the final served with a secret rewritten: another length, the same preview
        artifacts[B_PATH] = (b[:300000] + "[REDACTED]" + b[300030:]).encode()
    engine, _ = gateway(monkeypatch, opted(original, meta(A_PATH, a, a[:16384])), artifacts=artifacts)
    primary, complete, disclosure = resolve_terminal_primary(engine, RUN, original)
    assert complete
    if served == "redacted_final":
        assert disclosure["verified"] == "preview_prefix" and primary["earlierAssistantOutput"]["text"] == a
    else:
        assert primary["earlierAssistantOutputUnavailable"] == "artifact_unavailable"
        assert primary["earlierAssistantOutputRead"]["reason"] == "verification_failed_size_or_prefix"
        assert earlier_read_retry(primary) == "changed_input" and disclosure["verified"] == "size"


@pytest.mark.parametrize("failure", ["catalog", "read", "artifact"])
def test_a_pair_read_that_failed_for_now_keeps_the_final_and_names_the_gap(monkeypatch, failure):
    """A retryable A gap must not hide B, or turn partial B into an answer."""
    original = detail()
    original["primaryOutput"] = meta(B_PATH, B)
    answer = opted(original, meta(A_PATH, A * 400, A[:40]))
    for error in (transient(), permanent()):
        if error.status_code == 404 and failure == "read":
            error.problem = {"context": {"storeId": "own-store"}}
        engine, _ = gateway(monkeypatch, answer, catalog=error if failure == "catalog" else None,
                            read_error=error if failure == "read" else None,
                            artifacts={A_PATH: error if failure == "artifact" else (A * 400).encode()})
        monkeypatch.setattr(ClaudexorGateway, "store_identity", property(lambda _self: "own-store"))
        primary = resolve_terminal_primary(engine, RUN, original)[0]
        if error.code == "daemon_unreachable":
            assert earlier_read_retry(primary) == "transient"
            text, earlier = full_session_answer(engine, RUN, original)
            assert text == B and earlier["retry"] == "transient"
            assert earlier.get("unknown") == {"catalog": "catalog_unreadable"}.get(failure)
            assert earlier.get("unavailable") == {"read": "terminal_read_unavailable", "artifact": "artifact_unavailable"}.get(failure)
            llm = Light("[]")
            assert canonicalize_session_verdict(text, earlier_assistant_output=earlier,
                                                conformance_passed=False, llm=llm)[:2] == ("", "paired_verdict_unavailable")
            assert not llm.calls
        elif failure == "catalog":  # an unreadable catalog proves neither an earlier answer nor its absence
            assert "earlierAssistantOutputUnavailable" not in primary
            assert full_session_answer(engine, RUN, original) == (B, {"unknown": "catalog_unreadable"})
        else:
            gap = "terminal_read_unavailable" if failure == "read" else "artifact_unavailable"
            assert full_session_answer(engine, RUN, original) == (B, {"unavailable": gap})


@pytest.mark.parametrize(("stage", "store", "retry"), [
    ("detail", None, "transient"), ("detail", "other", "transient"), ("detail", "admitting", "changed_input"),
    ("artifact", None, "changed_input"), ("artifact", "other", "transient"), ("artifact", "admitting", "changed_input"),
    ("detail", "timeout", "transient"), ("artifact", "timeout", "transient"),
])
def test_earlier_read_uses_admitting_store_only_for_an_attributed_404(stage, store, retry):
    from ouroboros.delegate_output import earlier_output_read
    from tests._terminal_answer_pair import PairEngine

    observed = detail()
    error = transient() if store == "timeout" else permanent()
    if store and store != "timeout":
        error.problem = {"context": {"storeId": store}}

    class Engine(PairEngine):
        @property
        def store_identity(self):
            pytest.fail("Known admitting store or non-404: do not read cached transport identity")

        def get_run_artifact(self, *_args, **_kwargs):
            raise error

    engine = Engine(opted(observed, meta(A_PATH, A, A[:5])), read_error=error if stage == "detail" else None)
    assert earlier_read_retry(earlier_output_read(engine, RUN, observed, expected_store="admitting", owed=True)) == retry


def test_light_gets_whole_role_pair_and_downstream_gets_only_valid_contract():
    tests_passed = {"item": "completeness", "verdict": "PASS", "severity": "advisory", "reason": B}
    table = {**LATCH, "item": "completeness", "reason": "The requested table is missing."}
    cases = [(json.dumps([tests_passed]), json.dumps([table]), [table]),
             ("I withdraw the label issue only.", json.dumps([LATCH]), [LATCH]),
             ("I withdraw one of the two issues.", "UNEXTRACTABLE", None),
             (json.dumps([LABEL]), json.dumps({"findings": [LATCH, LABEL]}), [LATCH, LABEL]),
             ("Full review restated: I withdraw the latch finding; the label still fails.\n" + json.dumps([LABEL]),
              json.dumps([LABEL]), [LABEL]),
             ('{"tests": [14]}', '[{"item":"label","verdict":"MAYBE"}]', None)]
    for later, reply, expected in cases:
        earlier = "The requested table is missing." if later == json.dumps([tests_passed]) else A
        llm = Light(reply)
        canonical, method, _ = canonicalize_session_verdict(later, conformance_passed=True,
                                                             earlier_assistant_output={"text": earlier}, llm=llm)
        [send] = llm.calls
        pair = json.loads(send["messages"][0]["content"].split("Ordered answer pair (JSON):\n", 1)[1])
        assert pair == {"earlier_assistant_output": earlier, "official_final_answer": later}
        assert send["model_role"] == "light"
        seat = parse_seat_answer({"text": canonical}, ["change"])
        if expected is None:
            assert method == "paired_verdict_unavailable" and canonical == "" and seat.status != "responded"
        else:
            assert method == "light_model_extraction" and json.loads(canonical) == expected
            assert seat.status == "responded"


def test_clean_final_and_plan_and_report_do_not_run_light():
    llm = Light("[]")
    kwargs = dict(conformance_passed=True, earlier_assistant_output={"text": A}, llm=llm)
    assert canonicalize_session_verdict("[]", **kwargs)[:2] == ("[]", "strict")
    assert canonicalize_session_verdict(B, shape="plan_reply", **kwargs)[:2] == (B, "plan_reply")
    assert canonicalize_session_verdict(B, shape="report", **kwargs)[:2] == (B, "report")
    assert canonicalize_session_verdict(B, allow_extraction=False, **kwargs)[:2] == ("", "paired_verdict_unavailable")
    assert canonicalize_session_verdict(B, **{**kwargs, "earlier_assistant_output": {"unavailable": "source_gap"}})[:2] == (
        "", "paired_verdict_unavailable")
    assert canonicalize_session_verdict("[]", conformance_passed=False, llm=llm)[:2] == ("[]", "strict")
    assert not llm.calls


@pytest.mark.parametrize("earlier", [{"text": A}, {"unavailable": "source_gap"}])
@pytest.mark.parametrize("live", [True, False])
def test_only_the_admitted_empty_findings_envelope_is_a_whole_clear(earlier, live):
    from ouroboros.review_execution import review_session_output_schema

    llm = Light(json.dumps([LATCH, LABEL]))
    kwargs = dict(earlier_assistant_output=earlier, llm=llm, allow_extraction=live,
                  output_schema=review_session_output_schema("multi_model_review", "array"))
    for conformed in (False, True):
        for part in ("result", "change"):
            assert canonicalize_session_verdict('{"findings": []}', parts=(part,), conformance_passed=conformed,
                                                **kwargs) == ("[]", "schema" if conformed else "strict", {})
    assert canonicalize_session_verdict("[]", parts=("skill",), conformance_passed=False, **kwargs) == ("[]", "strict", {})
    assert not llm.calls
    send = live and bool(earlier.get("text"))
    for later in ('{"findings": [], "note": "tests passed"}', '{"findings":[{}],"findings": []}'):
        canonical, method, _ = canonicalize_session_verdict(later, conformance_passed=True, **kwargs)
        assert method == ("light_model_extraction" if send else "paired_verdict_unavailable")
        if send:
            assert json.loads(canonical) == [LATCH, LABEL]
        else:
            assert not canonical
    for surface, clear in (("skill_review", False), ("multi_model_review", True)):  # dedicated vs unified skill wave
        skill = canonicalize_session_verdict('{"findings": []}', parts=("skill",), conformance_passed=True,
                                              earlier_assistant_output=earlier, allow_extraction=False,
                                              output_schema=review_session_output_schema(surface, "array"))
        assert skill == (("[]", "schema", {}) if clear else ("", "paired_verdict_unavailable", {}))


@pytest.mark.parametrize(("part", "rows", "blocker"), [
    ("skill", [{"item": "tests", "verdict": "PASS", "severity": "advisory", "reason": "14 tests passed"}], False),
    ("skill", [{"item": "manifest_schema", "verdict": "FAIL", "severity": "critical", "reason": "SKILL.md:3 uses the wrong type"}], True),
    ("skill", [{"item": "test_count", "verdict": "FAIL", "severity": "advisory", "reason": "14 tests passed"}], False),
    ("change", [{"item": "tests", "verdict": "PASS", "severity": "advisory"}], False),
    ("change", [{"item": "tests", "verdict": "PASS", "severity": "advisory", "reason": "checked the suite"}], False),
    ("result", [{"item": "goal", "verdict": "FAIL", "reason": "result misses the table"}], False),
    ("result", [{"item": "goal", "verdict": "FAIL", "severity": "critical", "evidence": "result misses the table"}], True),
    ("result", [{"item": "completeness", "verdict": "PASS", "reason": "14 tests passed"}], False),
    ("result", [{"item": "completeness", "verdict": "PASS", "severity": "advisory", "reason": "14 tests passed"}], False),
    ("result", [LABEL], False),
])
def test_nonempty_later_rows_do_not_supersede_the_earlier_report_by_form_alone(part, rows, blocker):
    initial = {**LATCH, "item": "manifest_schema"} if part == "skill" else LATCH
    for envelope, conformed in ((False, False), (True, True), (True, False)):
        later = json.dumps({"findings": rows} if envelope else rows)
        cold = canonicalize_session_verdict(later, conformance_passed=conformed, parts=(part,), allow_extraction=False,
                                            earlier_assistant_output={"text": json.dumps([initial])})
        assert cold[1] == ("paired_final_blocker" if blocker else "paired_verdict_unavailable")
        if blocker:
            assert json.loads(cold[0]) == rows
        else:
            assert not cold[0]
        llm = Light(json.dumps([initial]))
        live = canonicalize_session_verdict(later, conformance_passed=conformed, parts=(part,), llm=llm,
                                            earlier_assistant_output={"text": json.dumps([initial])})
        assert len(llm.calls) == 1
        if blocker:  # the reading dropped the finding B itself states: B's own blocker stays, findings incomplete
            assert live[1] == "paired_final_blocker" and json.loads(live[0]) == rows
        else:
            assert live[1] == "light_model_extraction" and json.loads(live[0]) == [initial]


def test_the_pair_is_measured_as_the_one_send_it_would_be():
    earlier = {"text": "a" * (_EXTRACT_MAX_CHARS - 10)}
    canonical, method, usage = canonicalize_session_verdict(B, conformance_passed=False, earlier_assistant_output=earlier,
                                                            llm=Light("[]"))
    pair = json.dumps({"earlier_assistant_output": earlier["text"], "official_final_answer": B}, ensure_ascii=False)
    assert (canonical, method, usage) == ("", "extraction_incomplete", {"input_chars": len(pair)}) and len(B) < 100
    facts = transcript_provenance(B, {"text": A, "official_final_unavailable": "http_413"})
    assert facts["earlier_transcript_chars"] == len(A) and len(facts["earlier_transcript_sha256"]) == 64
    assert facts["raw_transcript_gap"] == "http_413" and facts["raw_transcript_chars"] == len(B)
    assert transcript_provenance(B, {"unavailable": "source_gap"})["earlier_transcript_gap"] == "source_gap"


@pytest.mark.parametrize(("truncated", "served", "reason"), [
    (True, b"[]", "verification_failed_size_or_prefix"),
    (True, permanent("the final's artifact"), "http_404: the final's artifact answered 404"),
    ("true", b"", "malformed_primary_output"),
])
def test_a_final_that_can_never_be_read_whole_keeps_the_pair_as_evidence_without_verdict(
        tmp_path, monkeypatch, truncated, served, reason):
    from types import SimpleNamespace

    original = detail()
    original["primaryOutput"] = meta(B_PATH, "[] then the rest", "[]")
    original["primaryOutput"]["truncated"] = truncated
    engine, _ = gateway(monkeypatch, opted(original, meta(A_PATH, A)), artifacts={B_PATH: served})
    binding = {"task_id": "t", "operation_id": "op-pair", "slot_id": "s"}
    entry = SimpleNamespace(task_id="t", run_id=RUN, invocation_id="inv-pair")
    text, earlier = full_session_answer(engine, RUN, original, checkpoint=(tmp_path, entry, binding))
    assert not text and earlier == {"text": A, "official_final_unavailable": reason, "official_final_retry": "changed_input"}
    llm = Light("[]")
    assert canonicalize_session_verdict(text, conformance_passed=False, earlier_assistant_output=earlier, llm=llm)[:2] == (
        "", "paired_verdict_unavailable")
    assert not llm.calls
    kept = read_session_answer_checkpoint(tmp_path, binding)  # the seat abstains; its evidence stays readable
    assert kept["text"] == "" and kept["words"]["provenance"] == "unavailable" and reason in kept["words"]["reason"]
    assert kept["earlier_assistant_output"]["text"] == A
    assert kept["earlier_assistant_output"]["provenance"] == "redacted_copy"


def test_a_final_that_may_still_be_read_whole_defers_even_beside_an_earlier_answer(monkeypatch):
    original = detail()
    original["primaryOutput"] = meta(B_PATH, "[] then the rest", "[]")
    engine, _ = gateway(monkeypatch, opted(original, meta(A_PATH, A)), artifacts={B_PATH: transient("the artifact")})
    with pytest.raises(RuntimeError, match="a verdict is never read from a preview"):
        full_session_answer(engine, RUN, original)


def test_missing_or_malformed_question_is_not_full_clean_review():
    coupling = [{"item": item, "verdict": "PASS", "reason": "Checked consumer"} for item in COUPLING_QUESTION_IDS]
    complete = {"change": [], "change_clean": True, "coupling": coupling}
    kwargs = dict(shape="two_part", parts=("change", "coupling"), conformance_passed=True,
                  earlier_assistant_output={"text": A}, allow_extraction=False)
    valid, method, _ = canonicalize_session_verdict(json.dumps(complete), **kwargs)
    assert method == "strict" and all(row["status"] == "responded" for row in parse_two_part_answer(valid, kwargs["parts"]).values())
    unexplained = [{"item": item, "verdict": "PASS"} for item in COUPLING_QUESTION_IDS]
    for partial in [[], {"change": [], "change_clean": True},
                    {**complete, "coupling": coupling[:-1]}, {**complete, "coupling": unexplained}]:
        assert canonicalize_session_verdict(json.dumps(partial), **kwargs)[:2] == ("", "paired_verdict_unavailable")
    for change in ([LATCH], [LATCH, {"item": "not a verdict"}]):
        kept, method, _ = canonicalize_session_verdict(json.dumps({**complete, "change": change}), **kwargs)
        assert method == "paired_final_blocker" and json.loads(kept) == {"change": [LATCH]}
    assert canonicalize_session_verdict(json.dumps({"coupling": coupling}), **{**kwargs, "parts": ("coupling",)})[1] == "strict"


def test_a_mixed_matrix_cannot_replace_the_earlier_fault_under_the_same_key():
    first, rest = COUPLING_QUESTION_IDS[0], COUPLING_QUESTION_IDS[1:]
    a1 = {**LATCH, "item": first}
    a2 = {**LABEL, "item": first}
    other = [{"item": item, "verdict": "PASS", "reason": "Checked consumer"} for item in rest]
    earlier = {"change": [LATCH], "coupling": [a1, a2, *other]}
    later = {"change": [], "change_clean": True, "coupling": [a2, *other]}
    latest = {**earlier}  # updating the label under one checklist key neither withdraws the latch nor reassesses other parts
    llm = Light(json.dumps(latest))
    args = dict(shape="two_part", parts=("change", "coupling"), conformance_passed=True)
    canonical, method, _ = canonicalize_session_verdict(json.dumps(later), **args, llm=llm,
                                                        earlier_assistant_output={"text": json.dumps(earlier)})
    assert method == "light_model_extraction" and len(llm.calls) == 1
    assert json.loads(canonical) == latest
    seat = parse_seat_answer({"text": canonical}, args["parts"])
    assert seat.answers["coupling"]["verdict"] == "FAIL"
    assert [row["reason"] for row in seat.answers["coupling"]["findings"]] == [a1["reason"], a2["reason"]]


@pytest.mark.parametrize("part", ["change", "coupling"])
def test_a_blocking_part_proven_by_b_does_not_award_an_adjacent_pass(part):
    all_pass = [{"item": item, "verdict": "PASS", "reason": "Checked consumer"} for item in COUPLING_QUESTION_IDS]
    with_blocker = [{**LATCH, "item": COUPLING_QUESTION_IDS[0]}, *all_pass[1:]]
    later = ({"change": [LATCH], "coupling": "not answered"} if part == "change"
             else {"change": [], "change_clean": True, "coupling": with_blocker})
    llm = Light("[]")
    parts = ("change", "coupling")
    canonical, method, _ = canonicalize_session_verdict(json.dumps(later), shape="two_part", parts=parts,
                                                        conformance_passed=True, llm=llm,
                                                        earlier_assistant_output={"unavailable": "artifact_unavailable"})
    assert method == "paired_final_blocker" and not llm.calls
    assert list(json.loads(canonical)) == [part]
    seat = parse_seat_answer({"text": canonical}, parts)
    assert seat.answers[part]["verdict"] == "FAIL"
    assert seat.answers[next(p for p in parts if p != part)]["status"] == "unanswered"


@pytest.mark.parametrize("explanation", ["reason", "evidence", None], ids=["reason", "evidence", "missing"])
def test_cold_change_blocker_uses_native_explanation_before_panel_reduction(explanation):
    from ouroboros.review_ledger import reduce_verdict
    from ouroboros.review_records import ReviewActorRecord, ReviewRequest, ReviewSlot
    from ouroboros.review_seat_outcome import finalize_seat_outcome

    parts = ("change", "coupling")
    coupling = [{"item": item, "verdict": "PASS", "reason": "Checked consumer"} for item in COUPLING_QUESTION_IDS]
    clean = {"change": [], "change_clean": True, "coupling": coupling}
    finding = {**LATCH}
    reason = finding.pop("reason")
    if explanation:
        finding[explanation] = f" {reason} "
    final = json.dumps({**clean, "change": [finding]})  # the clean flag contradicts this finding
    stored_earlier = json.dumps({"change": [{**LATCH, "item": "earlier-only"}]})
    native = parse_seat_answer({"text": final}, parts).answers["change"]
    assert native["verdict"] == "FAIL" and native["findings"][0]["reason"] == (reason if explanation else "")

    llm = Light("UNEXTRACTABLE")
    paired, method, _ = canonicalize_session_verdict(
        final, shape="two_part", parts=parts, conformance_passed=False, allow_extraction=False,
        earlier_assistant_output={"text": stored_earlier}, llm=llm)
    assert not llm.calls
    request = ReviewRequest(surface="multi_model_review", task_id="synthetic", goal="Check a latch", subject="Fixture",
                            policy={"parts": list(parts), "output_shape": "two_part"})
    rows = []
    for seat_id, text, reading in (("one", json.dumps(clean), "strict"), ("two", json.dumps(clean), "strict"),
                                   ("paired", paired, method)):
        actor = ReviewActorRecord(slot_id=seat_id, model=seat_id, status="ok", raw_text=text, operation_id=seat_id,
                                  usage={"verdict_method": reading})
        outcome = finalize_seat_outcome(request, ReviewSlot(slot_id=seat_id, model=seat_id), actor)
        rows.append(dict(outcome, seat_id=seat_id))
    wave = reduce_verdict(rows)

    if explanation:
        assert method == "paired_final_blocker" and json.loads(paired) == {"change": [finding]}
        assert rows[-1]["answers"]["change"]["findings_incomplete"] is True
        assert rows[-1]["answers"]["coupling"]["status"] == "unanswered"
        assert wave["aggregate"] == wave["per_row"]["paired"] == "FAIL"
        assert wave["quorum"]["responded"] == 3 and wave["per_question"] == {"change": "FAIL", "coupling": "PASS"}
    else:
        assert (paired, method) == ("", "paired_verdict_unavailable")
        assert wave["per_row"]["paired"] == "unanswered" and wave["quorum"]["responded"] == 2
        assert wave["aggregate"] == "PASS"  # the two clean seats suffice; A is not a vote


@pytest.mark.parametrize(("spelled", "rule", "expected"), [
    ({"severity": "critical"}, "advisory", "paired_verdict_unavailable"),
    ({"severity": "advisory"}, "critical", "paired_final_blocker"),
    ({"severity": ""}, "critical", "paired_final_blocker"),
    ({"item": "manifest_schema "}, "critical", "paired_final_blocker"),
    ({"item": "of my own", "severity": "critical"}, "critical", "paired_verdict_unavailable"),
    ({"reason": "", "evidence": "SKILL.md:3"}, "critical", "paired_final_blocker"),
    ({"reason": ""}, "critical", "paired_verdict_unavailable"),
], ids=["ruled-advisory", "ruled-critical", "no-weight", "a-blank-in-the-item", "foreign-item", "evidence", "unexplained"])
def test_a_skill_blocker_is_what_the_gate_reads_under_the_checklists_severity(spelled, rule, expected):
    """Also when Light answers ``[]`` over the pair: a final that blocks alone, and says why, is never read as clean."""
    final = json.dumps([{**LATCH, "item": "manifest_schema", **spelled}])
    ask = dict(conformance_passed=False, parts=("skill",), severity_policy={"manifest_schema": rule, "*": "advisory"})
    cold = canonicalize_session_verdict(final, **ask, allow_extraction=False,
                                        earlier_assistant_output={"unavailable": "artifact_unavailable"})
    live = canonicalize_session_verdict(final, **ask, llm=Light("[]"), earlier_assistant_output={"text": A})
    blocks = expected == "paired_final_blocker"
    assert cold[:2] == (json.dumps(json.loads(final), ensure_ascii=False) if blocks else "", expected)
    assert live[:2] == (cold[:2] if blocks else ("[]", "light_model_extraction"))
    alone = parse_seat_answer({"text": final}, ("skill",), severity_policy=ask["severity_policy"]).answers["skill"]
    assert alone["verdict"] == ("FAIL" if blocks or spelled == {"reason": ""} else "PASS")


def _ask_wire(text, **summary):
    """A successful Ask terminal as the producer reports it: its answer's role in the output and the run facts."""
    wire = detail(text)
    wire["summary"].update(runId=RUN, mode="ask", **summary)
    role = {"kind": "answer", "path": B_PATH}
    wire["primaryOutput"].update(role)
    wire["runFacts"] = {"schema_version": 2, "run_id": RUN, "mode": "ask", "outcome": {"lifecycle": "succeeded"},
                        "deliverable": {**role, "present": True, "producer_attempt_id": "a01"},
                        "presentation": {"state": "ready", "primary": role}, "participants": {"attempts": [
                            {"attempt_id": "a01", "status": "success", "deliverable_present": True}]}}
    return wire


@pytest.mark.parametrize("earlier", [{}, {"text": A}])
def test_only_the_verified_ask_producer_frames_the_exact_same_final(earlier):
    text = "# Answer\n\n[]\n"
    wire = _ask_wire(text)
    args = dict(conformance_passed=False, earlier_assistant_output=earlier, allow_extraction=False)
    assert successful_ask_answer(wire, RUN)
    assert canonicalize_session_verdict(text, ask_answer_framed=True, **args)[:2] == ("[]\n" if not earlier else "[]", "strict")
    assert canonicalize_session_verdict(text, ask_answer_framed=True, **{**args, "shape": "report"})[0] == text
    assert canonicalize_session_verdict("# Answer\n\n" + text, ask_answer_framed=True, **args)[1] != "strict"
    wire["runFacts"]["deliverable"]["producer_attempt_id"] = "another"
    assert not successful_ask_answer(wire, RUN)  # same path and bytes, but no matching successful attempt
    no_proof = canonicalize_session_verdict(text, **args)
    assert no_proof[1] == ("paired_verdict_unavailable" if earlier else "parse_unavailable")


@pytest.mark.parametrize("later", ["[]", "[]\nNO_FINDINGS", "```json\n[]\n```\nNO_FINDINGS"])
def test_two_part_surface_honors_lone_change_clean_answer(later):
    llm = Light(json.dumps([LATCH]))
    answer, method, usage = canonicalize_session_verdict(
        later, shape="two_part", parts=("change",), conformance_passed=False,
        earlier_assistant_output={"text": json.dumps([LATCH])}, llm=llm)
    assert (answer, method, usage) == ("[]", "strict", {}) and not llm.calls
    seat = parse_seat_answer({"text": answer}, ["change"])
    assert list(seat.answers) == ["change"] and seat.answers["change"]["verdict"] == "PASS"


def test_two_part_surface_delivers_lone_change_position_to_the_seat():
    llm = Light(json.dumps([LATCH, LABEL]))
    answer, method, usage = canonicalize_session_verdict(
        json.dumps([LABEL]), shape="two_part", parts=("change",), conformance_passed=False,
        earlier_assistant_output={"text": json.dumps([LATCH])}, llm=llm)
    assert json.loads(answer) == [LATCH, LABEL] and method == "light_model_extraction"
    assert usage["prompt_tokens"] == 100 and len(llm.calls) == 1
    seat = parse_seat_answer({"text": answer}, ["change"])
    assert [finding["item"] for finding in seat.answers["change"]["findings"]] == ["latch", "label"]


@pytest.mark.parametrize("bare", [False, True])
def test_lone_coupling_matrix_is_authoritative_and_cannot_award_change(bare):
    later = [{"item": item, "verdict": "PASS", "reason": "Checked consumer"} for item in COUPLING_QUESTION_IDS]
    wire = later if bare else {"coupling": later}
    canonical, method, usage = canonicalize_session_verdict(
        json.dumps(wire), shape="two_part", parts=("coupling",), conformance_passed=False,
        earlier_assistant_output={"text": json.dumps([LATCH])}, allow_extraction=False)
    assert (json.loads(canonical), method, usage) == ({"coupling": later}, "strict", {})
    seat = parse_seat_answer({"text": canonical}, ["coupling", "change"])
    assert seat.answers["coupling"]["verdict"] == "PASS"
    assert seat.answers["change"]["status"] == "unanswered"
    invalid = {"coupling": later, "change": [], "change_clean": True}
    assert canonicalize_session_verdict(json.dumps(invalid), shape="two_part", parts=("coupling",),
                                        conformance_passed=True, earlier_assistant_output={"text": A},
                                        allow_extraction=False) == ("", "paired_verdict_unavailable", {})


@pytest.mark.parametrize("later", ["I can't complete the review.\n[]\nNO_FINDINGS",
                                  '{"change":[],"change_clean":false}',
                                  '{"change":[],"change_clean":true}',
                                  "```json\n[]\n``` and here's more", "```json\n[] NO_FINDINGS",
                                  '[{"item":"latch","verdict":"FAIL","severity":"critical"}]',
                                  '[{"item":"latch","verdict":"PASS","reason":["ambiguous"]}]'])
def test_partial_change_never_goes_to_the_fallback_scanner_as_a_verdict(later):
    assert canonicalize_session_verdict(
        later, shape="two_part", parts=("change",), conformance_passed=True,
        earlier_assistant_output={"text": json.dumps([LATCH])}, allow_extraction=False)[:2] == (
            "", "paired_verdict_unavailable")


def test_a_report_or_plan_reply_reads_its_final_alone_with_the_earlier_answer_as_material(monkeypatch):
    """Plan and report use the final: a read of the earlier answer that failed for now neither defers nor decides. A
    final that can never be read whole leaves no reply, with the earlier answer kept beside its gap as evidence (never
    as the reply); a final that may still be read later, or one with no earlier answer, keeps the typed refusal."""
    reply = '{"prose":"Use the simple design.","objections":[],"withdrawn":[]}'
    original = detail(reply)
    engine, _ = gateway(monkeypatch, opted(original, meta(A_PATH, A)), read_error=transient())
    assert full_session_answer(engine, RUN, original) == (reply, {"unavailable": "terminal_read_unavailable", "retry": "transient"})
    assert canonicalize_session_verdict(reply, shape="plan_reply", conformance_passed=False,
                                        earlier_assistant_output={"text": A})[:2] == (reply, "plan_reply")
    engine, _ = gateway(monkeypatch, opted(original, meta(A_PATH, A)))
    assert full_session_answer(engine, RUN, original) == (reply, {"text": A})
    cut = detail()
    cut["primaryOutput"] = meta(B_PATH, reply + " and more", reply[:10])
    engine, _ = gateway(monkeypatch, opted(cut, meta(A_PATH, A)), artifacts={B_PATH: permanent("the final's artifact")})
    assert full_session_answer(engine, RUN, cut) == ("", {
        "text": A, "official_final_unavailable": "http_404: the final's artifact answered 404",
        "official_final_retry": "changed_input"})
    for served, catalog in ((transient("the final's artifact"), None), (permanent("the final's artifact"), SILENT)):
        engine, _ = gateway(monkeypatch, opted(cut, meta(A_PATH, A)), artifacts={B_PATH: served}, catalog=catalog)
        with pytest.raises(RuntimeError, match="a verdict is never read from a preview"):
            full_session_answer(engine, RUN, cut)


@pytest.mark.parametrize("cut", [False, True])
def test_without_a_transport_the_earlier_answer_is_owed_and_never_read_as_absent(monkeypatch, cut):
    """A first collection with no gateway knows nothing of the earlier answer: it owes that read, and the next reading
    with a transport takes it beside the final (made whole where it was a preview); an inapplicable run owes none."""
    from ouroboros.delegate_output import refresh_terminal_primary
    from ouroboros.review_session_custody import session_earlier_evidence
    from tests._terminal_answer_pair import PairEngine

    final = "whole final " * 30000 if cut else B
    observed = detail(final)
    if cut:
        observed["primaryOutput"] = meta(B_PATH, final, final[:262144])
    first, whole, _ = resolve_terminal_primary(None, RUN, observed)
    assert whole is not cut and earlier_read_retry(first) == "transient"
    assert session_earlier_evidence(first) == {"unknown": "no_transport", "retry": "transient"}
    engine = PairEngine(opted(observed, meta(A_PATH, A)))
    engine.get_run_artifact = lambda run_id, path: final.encode()
    again, whole, _ = refresh_terminal_primary(engine, RUN, observed, first)
    assert whole and again["text"] == final and again["earlierAssistantOutput"]["text"] == A
    assert [call[0] for call in engine.calls] == ["catalog", "get_earlier"] and earlier_read_retry(again) == ""
    failed = copy.deepcopy(observed)
    failed["summary"]["state"] = "failed"
    assert earlier_read_retry(resolve_terminal_primary(None, RUN, failed)[0]) == ""


@pytest.mark.parametrize("later", ['[]', json.dumps({"findings": [LATCH]}), json.dumps([LATCH])])
def test_an_earlier_gap_allows_only_the_full_clear_or_a_proven_blocker(monkeypatch, later):
    for error in (transient(), transient("the catalog")):
        original = detail(later)
        catalog = error if "catalog" in str(error) else None
        engine, _ = gateway(monkeypatch, opted(original, meta(A_PATH, A)), catalog=catalog,
                            read_error=None if catalog else error)
        text, earlier = full_session_answer(engine, RUN, original)
        assert text == later and earlier["retry"] == "transient"
        assert earlier == ({"unknown": "catalog_unreadable", "retry": "transient"} if catalog
                           else {"unavailable": "terminal_read_unavailable", "retry": "transient"})
        canonical, method, _ = canonicalize_session_verdict(text, conformance_passed=False, earlier_assistant_output=earlier,
                                                            parts=("result",), allow_extraction=False)
        clean = later == '[]'
        assert method == ("strict" if clean else "paired_final_blocker")
        assert json.loads(canonical) == ([] if clean else [LATCH])
    partial = detail("Tests: 14 passed.")
    engine, _ = gateway(monkeypatch, opted(partial, meta(A_PATH, A)), read_error=transient())
    text, earlier = full_session_answer(engine, RUN, partial)
    assert text == "Tests: 14 passed." and earlier["retry"] == "transient"
    assert canonicalize_session_verdict(text, conformance_passed=False, earlier_assistant_output=earlier,
                                        parts=("result",), allow_extraction=False) == ("", "paired_verdict_unavailable", {})


def test_an_earlier_answer_read_before_its_final_is_kept_with_a_gap_a_later_final_may_fill(tmp_path, monkeypatch):
    from types import SimpleNamespace

    original = detail()
    original["primaryOutput"] = meta(B_PATH, "the whole final " * 20000, "the whole final " * 100)
    engine, _ = gateway(monkeypatch, opted(original, meta(A_PATH, A)), artifacts={B_PATH: transient("the final")})
    binding = {"task_id": "t", "operation_id": "op-pair", "slot_id": "s"}
    entry = SimpleNamespace(task_id="t", run_id=RUN, invocation_id="inv-pair")
    with pytest.raises(RuntimeError, match="a verdict is never read from a preview"):
        full_session_answer(engine, RUN, original, checkpoint=(tmp_path, entry, binding))
    kept = read_session_answer_checkpoint(tmp_path, binding)
    assert kept["text"] == "" and kept["words"]["provenance"] == "unavailable"
    assert kept["earlier_assistant_output"]["text"] == A and kept["earlier_assistant_output"]["official_final_retry"] == "transient"


@pytest.mark.parametrize("served", ["garbage", "other_prefix", "preview_repeat", "masked", "whole"])
@pytest.mark.parametrize("engine_kind", ["announced", "older"])
def test_a_paired_final_is_read_strictly_and_an_older_engine_keeps_its_reading(monkeypatch, served, engine_kind):
    """Beside an engine that announces the opt-in, the final decodes strict UTF-8, begins with its preview and is longer
    than it; an engine without the opt-in keeps the size-or-prefix reading it always had (the same length, or the
    preview served again, passes there as it did)."""
    final = "verdict line " * 30000
    preview = final[:262144]
    original = detail()
    original["primaryOutput"] = meta(B_PATH, final, preview)
    size = len(final.encode())
    body = {"garbage": b"\xff" * size, "other_prefix": ("V" + final[1:]).encode(), "preview_repeat": preview.encode(),
            "masked": (final[:300000] + "[REDACTED]" + final[300040:]).encode(), "whole": final.encode()}[served]
    engine, _ = gateway(monkeypatch, opted(original, meta(A_PATH, A)), artifacts={B_PATH: body},
                        catalog=None if engine_kind == "announced" else SILENT)
    primary, whole, disclosure = resolve_terminal_primary(engine, RUN, original)
    accepted = served in ("masked", "whole") or engine_kind == "older"
    assert whole is accepted, disclosure
    if engine_kind == "announced" and not accepted:
        assert disclosure["retry"] == "changed_input" and "earlierAssistantOutput" in primary
    if served == "masked":
        assert disclosure["verified"] == "preview_prefix"


def test_an_unknown_earlier_answer_changes_no_reading_and_one_owed_pairs():
    llm = Light("[]")
    narrative = "Looks fine overall, no blocking issues."
    assert canonicalize_session_verdict(narrative, conformance_passed=False, allow_extraction=False,
                                        earlier_assistant_output={"unknown": "catalog_unreadable"})[1] == "parse_unavailable"
    assert canonicalize_session_verdict(narrative, conformance_passed=False, allow_extraction=False,
                                        earlier_assistant_output={"unknown": "no_transport", "retry": "transient"})[1] == (
        "paired_verdict_unavailable")
    assert not llm.calls
    facts = transcript_provenance(B, {"unknown": "not_read"})
    assert facts["earlier_transcript_unknown"] == "not_read" and "earlier_transcript_gap" not in facts


def test_an_ask_run_held_by_its_job_id_is_framed_by_its_physical_run():
    """A start answered before its run bound holds the job id; the detail names both, and the run facts the run."""
    wire = _ask_wire("# Answer\n\n[]\n", jobId="job-held")
    assert successful_ask_answer(wire, "job-held") and successful_ask_answer(wire, RUN)
    assert canonicalize_session_verdict("# Answer\n\n[]\n", conformance_passed=False, allow_extraction=False,
                                        ask_answer_framed=successful_ask_answer(wire, "job-held"),
                                        earlier_assistant_output={"text": A})[:2] == ("[]", "strict")
    assert not successful_ask_answer(wire, "job-other")  # another run's held name
    wire["runFacts"]["run_id"] = "run-other"
    assert not successful_ask_answer(wire, "job-held")  # facts of another physical run


_ALL_PASS = [{"item": item, "verdict": "PASS", "reason": "Checked consumer"} for item in COUPLING_QUESTION_IDS]
_LATCH2 = {**LATCH, "reason": "lock.py:9 the second latch path also fails"}  # another finding under the same item
_MATRIX2 = [{**LATCH, "item": COUPLING_QUESTION_IDS[0]}, {**_LATCH2, "item": COUPLING_QUESTION_IDS[0]}, *_ALL_PASS[1:]]


@pytest.mark.parametrize(("parts", "final", "reply", "kept"), [
    (("result",), [LATCH], [], [LATCH]),
    (("result",), [LATCH], [{**LATCH, "severity": "advisory"}], [LATCH]),
    (("change", "coupling"), {"change": [LATCH], "change_clean": False, "coupling": _ALL_PASS},
     {"change": [], "change_clean": True, "coupling": _ALL_PASS}, {"change": [LATCH]}),
    (("result",), [LATCH, _LATCH2], [LATCH], [LATCH, _LATCH2]),  # one of two same-item findings dropped
    (("result",), [LATCH, _LATCH2], [LATCH, LABEL], [LATCH, _LATCH2]),  # another FAIL does not stand in for it
    (("result",), [LATCH], [{**LATCH, "reason": "lock.py:2 has no latch"}], [LATCH]),  # reworded: no shown match
    (("change", "coupling"), {"change": [], "change_clean": True, "coupling": _MATRIX2},
     {"change": [], "change_clean": True, "coupling": [_MATRIX2[0], *_ALL_PASS[1:]]}, {"coupling": _MATRIX2}),
    (("result",), [LATCH], [LATCH, {**LABEL, "item": "latch"}], None),  # it keeps the blocker: its reading stands
    (("result",), [LATCH, _LATCH2], [_LATCH2, LABEL, LATCH], None),  # both kept, in any order, with A's own
])
def test_an_extraction_never_clears_a_blocker_the_final_itself_proves(parts, final, reply, kept):
    llm = Light(json.dumps(reply))
    canonical, method, usage = canonicalize_session_verdict(
        json.dumps(final), shape="two_part" if len(parts) > 1 else "array", parts=parts, conformance_passed=False,
        earlier_assistant_output={"text": A}, llm=llm)
    assert len(llm.calls) == 1
    seat = parse_seat_answer({"text": canonical}, list(parts))
    if kept is None:  # independent findings under one checklist item all stay
        assert method == "light_model_extraction" and json.loads(canonical) == reply
        assert len(seat.answers["result"]["findings"]) == len(reply)
        return
    assert (method, json.loads(canonical)) == ("paired_final_blocker", kept)
    assert usage["paired_extraction_outcome"] == "extraction_contradicts_final"
    blocking = list(kept) if isinstance(kept, dict) else list(parts)
    assert all(seat.answers[part]["verdict"] == "FAIL" for part in blocking)
    assert all(seat.answers[part]["status"] == "unanswered" for part in parts if part not in blocking)


@pytest.mark.parametrize("other", ['{"change": [], "change_clean": false}', '{"change": []}',
                                   '{"change": [], "change_clean": true}', "```json\n[]"])
def test_a_single_question_answers_only_in_its_own_array_form(other):
    """Contract B's object, or an array whose fence was never closed, is no whole answer for a seat asked one question:
    neither from the extraction (where a clean reading would drop the earlier report) nor as the final."""
    llm = Light(other)
    assert canonicalize_session_verdict("Tests: 14 passed.", parts=("change",), conformance_passed=False, llm=llm,
                                        earlier_assistant_output={"text": json.dumps([LATCH])})[:2] == (
        "", "paired_verdict_unavailable")
    assert len(llm.calls) == 1
    assert canonicalize_session_verdict(other, parts=("change",), conformance_passed=False, allow_extraction=False,
                                        earlier_assistant_output={"text": A})[:2] == ("", "paired_verdict_unavailable")


@pytest.mark.parametrize("sibling", [{"item": "tests", "verdict": "PASS"}, {**LABEL, "verdict": "fail", "file": "x.py"},
                                     {"verdict": "FAIL", "severity": "critical"}, "not a row"])
def test_a_malformed_sibling_cancels_no_blocker_the_final_proves(sibling):
    """The gate's own reader counts this FAIL; a row beside it that the element schema would refuse changes nothing."""
    cold = dict(conformance_passed=False, allow_extraction=False, earlier_assistant_output={"unavailable": "source_gap"})
    canonical, method, _ = canonicalize_session_verdict(json.dumps([LATCH, sibling]), parts=("result",), **cold)
    assert method == "paired_final_blocker"
    assert [row["reason"] for row in json.loads(canonical) if row.get("severity") == "critical"] == [LATCH["reason"]]
    later = {"change": [{**LATCH, "file": "lock.py"}, sibling], "change_clean": False, "coupling": _ALL_PASS,
             "summary": "a key beyond the contract"}
    canonical, method, _ = canonicalize_session_verdict(json.dumps(later), shape="two_part", parts=("change", "coupling"),
                                                        **cold)
    seat = parse_seat_answer({"text": canonical}, ["change", "coupling"])
    assert method == "paired_final_blocker" and seat.answers["change"]["verdict"] == "FAIL"
    assert seat.answers["coupling"]["status"] == "unanswered"  # its PASS matrix is no award beside a partial reading


def test_a_retry_keeps_the_final_check_the_first_read_negotiated(monkeypatch):
    """An engine that announces the opt-in but had no earlier turn still read its final strictly; the retry does too,
    and an older engine's retained output keeps its size-or-prefix reading."""
    from ouroboros.delegate_output import refresh_terminal_primary

    final = "verdict line " * 30000
    original = detail()
    original["primaryOutput"] = meta(B_PATH, final, final[:262144])
    engine, _ = gateway(monkeypatch, original, artifacts={B_PATH: final[:262144].encode()})  # the preview served again
    primary, whole, disclosure = resolve_terminal_primary(engine, RUN, original)
    assert not whole and disclosure["check"] == "prefix" and "earlierAssistantOutput" not in primary
    assert refresh_terminal_primary(engine, RUN, original, primary, disclosure=disclosure)[1] is False
    assert refresh_terminal_primary(engine, RUN, original, primary)[1] is True


def test_the_earlier_report_is_fetched_within_the_callers_bound(monkeypatch):
    a = "early finding " * 2000
    original = detail()
    engine, requests = gateway(monkeypatch, opted(original, meta(A_PATH, a, a[:16384])), artifacts={A_PATH: a.encode()})
    primary, complete, _ = resolve_terminal_primary(engine, RUN, original, timeout_sec=7.5)
    assert complete and primary["earlierAssistantOutput"]["text"] == a
    assert requests[-1] == ("artifact", RUN, A_PATH, 7.5)


_FINISHED_EMPTY = ["[]", "[]\nNO_FINDINGS", "[] NO_FINDINGS", "```json\n[]\n```", "```json\n[]\n```\nNO_FINDINGS",
                   "```\n[]\nNO_FINDINGS\n```"]
_TOLERATED_ALONE = ["[]NO_FINDINGS", "```[]```", "```json\n[]```", "```\n[]\n```NO_FINDINGS", "```json\n[]"]


@pytest.mark.parametrize("form", _FINISHED_EMPTY + _TOLERATED_ALONE)
def test_the_pair_takes_only_the_finished_empty_answer_while_a_single_read_keeps_its_tolerance(form):
    """A clean answer supplants the earlier report only in the array contract's exact grammar, for the final itself
    and for an extraction's reply alike; the same text read alone keeps the shared, more tolerant predicate."""
    from ouroboros.triad_review import empty_array_is_verified_clean

    finished = form in _FINISHED_EMPTY
    assert empty_array_is_verified_clean(form)
    assert canonicalize_session_verdict(form, parts=("result",), conformance_passed=False, allow_extraction=False)[1] == (
        "strict")
    final = canonicalize_session_verdict(form, parts=("result",), conformance_passed=False, allow_extraction=False,
                                         earlier_assistant_output={"text": A})
    assert final == (("[]", "strict", {}) if finished else ("", "paired_verdict_unavailable", {}))
    llm = Light(form)
    reply = canonicalize_session_verdict("Tests: 14 passed.", parts=("result",), conformance_passed=False, llm=llm,
                                         earlier_assistant_output={"text": A})
    assert len(llm.calls) == 1
    assert reply[:2] == (("[]", "light_model_extraction") if finished else ("", "paired_verdict_unavailable"))


@pytest.mark.parametrize(("surface", "admitted"), [("skill_review", False), ("multi_model_review", True)])
def test_an_extractions_empty_findings_envelope_follows_the_requests_own_schema(surface, admitted):
    """The dedicated skill surface's schema needs one finding, the shared one (a unified wave's) admits none: an
    extraction may answer in the envelope only as that schema allows; a non-empty envelope is the array either way."""
    from ouroboros.review_execution import review_session_output_schema

    schema = review_session_output_schema(surface, "array")
    found = {"item": "manifest_schema", "verdict": "FAIL", "severity": "critical", "reason": "SKILL.md:3 uses the wrong type"}
    for reply, clean in (('{"findings": []}', True), (json.dumps({"findings": [found]}), False)):
        llm = Light(reply)
        canonical, method, _ = canonicalize_session_verdict(
            "Tests: 14 passed.", parts=("skill",), conformance_passed=False, llm=llm, output_schema=schema,
            earlier_assistant_output={"text": json.dumps([found])})
        assert len(llm.calls) == 1
        if clean and not admitted:
            assert (canonical, method) == ("", "paired_verdict_unavailable")
        else:
            assert method == "light_model_extraction" and json.loads(canonical) == ([] if clean else [found])


def test_a_skill_extraction_lists_problems_only():
    """CHECKLISTS Skill Review "Output contract": problems only, verdict FAIL, no PASS entries. The shared array
    element of the other single questions may carry PASS, so the same reply stands for a result seat."""
    found = {"item": "manifest_schema", "verdict": "FAIL", "severity": "critical", "reason": "SKILL.md:3 uses the wrong type"}
    passed = {"item": "manifest_schema", "verdict": "PASS", "severity": "advisory", "reason": "the manifest parses"}
    for part, standing in (("skill", False), ("result", True)):
        llm = Light(json.dumps([found, passed]))
        canonical, method, _ = canonicalize_session_verdict("Tests: 14 passed.", parts=(part,), conformance_passed=False,
                                                            llm=llm, earlier_assistant_output={"text": A})
        assert (method, json.loads(canonical) if canonical else None) == (
            ("light_model_extraction", [found, passed]) if standing else ("paired_verdict_unavailable", None))
