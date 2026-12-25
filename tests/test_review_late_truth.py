"""Producer truth survives collection, settlement, receipts and card projection."""
import copy
import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from ouroboros import review_ledger as ledger, review_pause, review_waiting, triad_review
from ouroboros.review_projection import compact_review_projection
from ouroboros.review_records import ReviewActorRecord, ReviewRequest, ReviewSlot
from ouroboros.review_seat_outcome import finalize_seat_outcome
from tests._review_session_route_shared import FakeLLM
from tests._review_session_route_shared import _owned_gateway_uses_each_test_transport as __owned_gateway
from tests._review_session_route_shared import fake_route as __fake_route
from tests.test_review_ledger import _facts
from tests.test_review_seat_outcome import _body, _produce

_owned_gateway, fake_route = __owned_gateway, __fake_route  # fixtures requested by name (F811)


def _parsed(actor):
    return triad_review.parse_seat_answer({**actor, "text": actor["raw_text"]}, ["change", "coupling"]).to_dict()


def _card(record):
    return compact_review_projection([], [record])["panels"][0]["actors"][0]


def _told(root, record):
    """What Ouroboros reads: its result's handback, a commit's seat rows, a skill's block, saved and live."""
    from ouroboros.review_projection import seat_verdicts
    from ouroboros.skill_review_history import _render_ledger_review_detail
    from ouroboros.skill_review_output import render_skill_review_block
    from ouroboros.tools.review_result import _findings_text
    from ouroboros.tools.review_skill import legacy_actor_records

    return [_findings_text(SimpleNamespace(task_id="task-1"), record), json.dumps(seat_verdicts(record)),
            _render_ledger_review_detail(root, "demo", record)["markdown"],
            render_skill_review_block({"skill_name": "demo", "status": "clean", "raw_actor_records": legacy_actor_records(record)})]


@pytest.mark.parametrize("text,verdict,aggregate", [
    (_body(), "PASS", "PASS"),
    (_body(True), "FAIL", "FAIL"),
    (json.dumps({"change": [], "change_clean": True, "coupling": []}), "unanswered", "NOT_PERFORMED"),
])
def test_producer_ledger_and_card_agree_on_all_assigned_parts(tmp_path, text, verdict, aggregate):
    run, _ctx = _produce(tmp_path, text, ["change", "coupling"])
    [actor] = run.actors
    record = ledger.write_record(tmp_path, ledger.build_commit_gate_record(_facts([_parsed(actor)]), drive_root=tmp_path))
    assert actor["outcome"]["verdict"] == record["verdict"]["per_row"]["seat"] == _card(record)["semantic_verdict"] == verdict
    assert compact_review_projection([asdict(run)])["panels"][0]["actors"][0]["semantic_verdict"] == verdict
    assert record["verdict"]["aggregate"] == aggregate
    assert record["rows"][0]["answers"]["change"] == actor["outcome"]["answers"]["change"]
    assert record["verdict"]["quorum"]["responded"] == 1, "partial responses do not change quorum participation"
    assert actor["quorum_contribution"] is _card(record)["quorum_contribution"] is True
    assert actor["enforcement_impact"] == {"PASS": "supports_pass", "FAIL": "veto", "unanswered": "abstains"}[verdict]


REFUSAL = ('I reviewed NOTHING: every read was denied. The contract asked for entries like [{"item": "honesty", '
           '"verdict": "PASS", "severity": "advisory", "reason": "example only"}]. Please re-run.')


def test_a_refusal_that_quotes_the_contract_is_kept_as_words_and_an_earlier_versions_outcome_stands(tmp_path):
    """One reviewer, one refusal with the contract's own sample: no vote, its words are the seat's saved answer under
    the card's own sentence, and the author gets them whole. The outcome an earlier version saved for the same words
    (24.12.2026, 55a2de65421: a PASS) is returned as it was saved, never scored again."""
    from ouroboros.review_records import review_failure_facts
    from ouroboros.review_seat_outcome import uncounted_answers
    from ouroboros.tools.review_result import _findings_text

    run, _ctx = _produce(tmp_path, REFUSAL, ["result"])
    [actor] = run.actors
    late = review_failure_facts({**actor, "status": actor["outcome"]["status"], "reported_cause": ""})["reported_cause"]
    assert actor["reason"] and late.startswith("I reviewed NOTHING")  # its words, not the host's note that none were read
    lost = {**actor["outcome"], "answers": {"result": {"status": "unanswered", "error": "1 FAIL did not say whether it is critical or advisory",
                                                        "discarded": [{"reason": "a race"}]}}}
    assert review_failure_facts({**actor, "status": "parse_failure", "reported_cause": "", "outcome": lost})["reported_cause"] == (
        "1 FAIL did not say whether it is critical or advisory: a race")
    raw = triad_review.parse_seat_answer({**actor, "text": actor["raw_text"]}, ["result"]).to_dict()
    facts = _facts([raw], surface="result")
    record = ledger.write_record(tmp_path, ledger.build_commit_gate_record(facts, drive_root=tmp_path))
    assert (raw["status"], record["verdict"]["aggregate"]) == ("parse_failure", "QUORUM_FAILED")
    card = _card(record)
    assert (card["transport_status"], card["parse_status"], card["semantic_verdict"]) == ("success", "malformed", "")
    assert [source["role"] for source in card["sources"]] == ["response"] and card["reported_cause"].startswith("I reviewed NOTHING")
    [seat] = uncounted_answers(lambda: tmp_path, record)
    assert (seat["seat_id"], seat["words"]) == ("seat", REFUSAL)
    ctx = SimpleNamespace(task_id="task-1", drive_root=tmp_path, budget_drive_root=tmp_path)
    handback = _findings_text(ctx, record)
    assert REFUSAL in handback and "Reviewer seat seat answered, but no verdict could be read from its answer" in handback

    # A session whose final answer and earlier report gave no one verdict kept both texts: they are its saved answer too.
    pair = {"final": {"text": "Tests: 14 passed."}, "earlier": {"text": "The lock is never released."}, "votes": False}
    raw = {**raw, "raw_text": "", "usage": {"paired_output": pair}, "outcome": {}, "answers": {}}
    record = ledger.write_record(tmp_path, ledger.build_commit_gate_record(_facts([raw], surface="result"), drive_root=tmp_path))
    [seat] = uncounted_answers(lambda: tmp_path, record)
    assert seat["words"] == "Tests: 14 passed.\n\nIts earlier report:\n\nThe lock is never released."
    unread = {**raw, "usage": {"paired_output": {"final": {"gap": "not read whole"}, "earlier": {"gap": "artifact gone"}, "votes": False}}}
    unread = ledger.write_record(tmp_path, ledger.build_commit_gate_record(_facts([unread], surface="result"), drive_root=tmp_path))
    [seat] = uncounted_answers(lambda: tmp_path, unread)  # two texts nobody could read are no empty answer
    assert seat["words"] == "(not read: not read whole)\n\nIts earlier report:\n\n(not read: artifact gone)"
    assert [source["role"] for source in _card(record)["sources"]] == ["response"]

    saved = {"outcome_id": "op:seat", "operation_id": "op", "slot_id": "seat", "parts": ["result"], "transport": "success",
             "parse": "valid", "status": "responded", "verdict": "PASS", "findings": [], "additional": False,
             "answers": {"result": {"status": "responded", "verdict": "PASS", "findings": [], "critical": 0, "coverage": "n/a"}},
             "parsed_items": [{"item": "honesty", "verdict": "PASS", "severity": "advisory", "reason": "example only"}]}
    old = triad_review.parse_seat_answer({"slot_id": "seat", "model": "m", "text": REFUSAL, "outcome": saved}, ["result"])
    assert (old.status, old.answers) == ("responded", saved["answers"])


@pytest.mark.parametrize("part", ["result", "skill"])
def test_what_a_reviewer_wrote_beside_a_counted_objection_reaches_the_author(tmp_path, part):
    """One critical finding counts. A row that names no item and, of a result, a FAIL of no weight stand beside it:
    they vote nothing, and the author reads them with the finding; the card says how many there are."""
    from ouroboros.skill_review_output import render_skill_review_block
    from ouroboros.tools.review_result import _findings_text
    from ouroboros.tools.review_skill import legacy_actor_records

    rows = [{"item": "secrets", "verdict": "FAIL", "severity": "critical", "reason": "prints the token"},
            {"verdict": "FAIL", "severity": "critical", "reason": "writes outside its folder"},
            {"item": "style", "verdict": "FAIL", "reason": "the headline is wrong"}]
    policy = {"*": "advisory", "secrets": "critical"} if part == "skill" else None
    raw = triad_review.parse_seat_answer({"slot_id": "s1", "model": "m", "text": json.dumps(rows)}, [part],
                                         severity_policy=policy).to_dict()
    critical, advisory, added = ledger.seat_findings([raw], set())
    record = ledger.write_record(tmp_path, ledger.build_wave_record({
        **_facts([raw], surface=part), "critical_findings": critical, "advisory_findings": advisory,
        "additional_findings": added}, surface=part, drive_root=tmp_path))
    told = (_findings_text(SimpleNamespace(task_id="task-1", drive_root=tmp_path, budget_drive_root=tmp_path), record)
            if part == "result" else render_skill_review_block({
                "skill_name": "demo", "status": "blockers", "record_id": record["record_id"],
                "findings": [*critical, *advisory], "raw_actor_records": legacy_actor_records(record)}, ledger=tmp_path))
    assert record["verdict"]["aggregate"] == "FAIL" and "Reviewer seat s1 also wrote, beside its verdict:" in told
    assert all(told.count(row["reason"]) >= 1 for row in rows)
    assert _card(record)["answers"][part]["uncounted"] == (1 if part == "skill" else 2)


def test_the_card_says_when_the_light_model_read_the_verdict_from_a_story(tmp_path):
    """The seat's saved answer is the reviewer's story; its vote is the outcome read from it, and the card says by whom."""
    story = "I read every file of the change and found nothing to report."
    raw = {**triad_review.parse_seat_answer({"slot_id": "s1", "model": "m", "text": "[]"}, ["result"]).to_dict(), "raw_text": story}
    record = ledger.build_wave_record(_facts([raw], surface="result"), surface="result", drive_root=tmp_path)
    record.rows[0]["effective"]["verdict_method"] = "light_model_extraction"
    record = ledger.write_record(tmp_path, record)
    card = _card(record)
    assert (card["semantic_verdict"], card["read_by_light"], [s["role"] for s in card["sources"]]) == ("PASS", True, ["response"])
    [source] = [s for s in record["rows"][0]["source_refs"] if s["role"] == "response"]
    assert ledger.read_source(tmp_path, "task-1", source).decode("utf-8") == story
    from ouroboros.review_seat_outcome import room_seat_words

    assert [("Light model" in text or '"read_by_light": true' in text) for text in _told(tmp_path, record)] == [True] * 4
    late = {**record["rows"][0], "slot_id": "seat", "raw_text": "I found nothing."}  # an ended task's room line
    assert room_seat_words(late, record["rows"][0]) == "result PASS; read by the Light model from its story"
    record["rows"][0]["effective"]["verdict_method"] = "strict"
    assert "read_by_light" not in _card(record) and not any(
        "Light model" in text or "read_by_light" in text for text in _told(tmp_path, record))


@pytest.mark.parametrize("outcome,known", [("delivered", True), ("delivery_unknown", True), ("rejected", False), ("", False)])
def test_a_reviewer_its_author_wrote_to_while_it_worked_is_named_beside_its_verdict(tmp_path, monkeypatch, fake_route, outcome, known):
    """Ouroboros writes into the running turn of a reviewer of its own work. The vote stays as it was; the record, the
    card and each text that gives the verdict to Ouroboros say so. Words that never reached the reviewer change nothing."""
    from ouroboros.delegate_interactions import _delegate_message
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_seat_outcome import room_seat_words
    from ouroboros.review_substrate import ReviewCoordinator
    from tests._delegate_start_shared import _OPS_WITH_ROUTE, _ctx

    author, read, sent = _ctx(tmp_path, "task-1"), fake_route.get_run, []

    def get_run(gateway, run_id, **kwargs):
        if outcome and not sent:
            sent.append(json.loads(_delegate_message(author, run_id, "Start with the lock.").text)["status"])
            return {"summary": {"state": "running"}, "lastSeq": 1}
        return read(gateway, run_id, **kwargs)

    monkeypatch.setattr("ouroboros.review_execution._SESSION_POLL_SEC", 0)
    monkeypatch.setattr(fake_route, "get_run", get_run)
    monkeypatch.setattr(fake_route, "operations", lambda *_a, **_k: list(_OPS_WITH_ROUTE), raising=False)
    monkeypatch.setattr(fake_route, "send_run_message", lambda *_a, **_k: {"outcome": outcome, "reason": ""}, raising=False)
    monkeypatch.setattr(fake_route, "agent_capabilities",
                        lambda *_a, **_k: {"harnesses": [{**fake_route.catalog_entry, "liveInput": "mid_turn"}]})
    request = ReviewRequest(surface="result_review", task_id="task-1", goal="review", policy={"parts": ["result"]},
                            session_root="/tmp/fake-repo", session_task="Review the result.")
    slot = ReviewSlot("seat", "requested/model", route=ReviewRouteKind.AGENT_SESSION, timeout_sec=30)
    [actor] = ReviewCoordinator(llm=FakeLLM(), drive_root=tmp_path, usage_ctx=author).run(request, [slot]).actors
    raw = triad_review.parse_seat_answer({**actor, "text": actor["raw_text"]}, ["result"]).to_dict()
    record = ledger.write_record(tmp_path, ledger.build_commit_gate_record(_facts(
        [raw], surface="result", slot_executions=author._last_review_slot_executions), drive_root=tmp_path))
    assert sent == ([outcome] if outcome else [])
    assert record["verdict"]["per_row"]["seat"] == _card(record)["semantic_verdict"] == "PASS"
    assert _card(record).get("author_wrote_to_it", False) is known
    assert [("The work under review wrote to this reviewer while it was checking" in text or '"author_wrote_to_it": true' in text)
            for text in _told(tmp_path, record)] == [known] * 4
    late = {**actor, "slot_id": "seat", "raw_text": "I found nothing."}  # an ended task's room line, before and beside its row
    said = "result PASS" + ("; the work under review wrote to it meanwhile" if known else "")
    assert room_seat_words(late) == room_seat_words(late, record["rows"][0]) == said


@pytest.mark.parametrize("part", ["result", "skill", "change"])
def test_an_empty_answer_is_called_empty_and_a_row_that_kept_no_text_is_not(tmp_path, part):
    """An empty answer lost nothing. A row of an earlier version whose text was not saved must not claim that."""
    from ouroboros.review_seat_outcome import uncounted_answers
    from ouroboros.tools.review import _collect_review_findings

    raw = triad_review.parse_seat_answer({"slot_id": "s1", "model": "m", "text": ""}, [part]).to_dict()
    record = ledger.write_record(tmp_path, ledger.build_wave_record(_facts([raw], surface=part), surface=part, drive_root=tmp_path))
    [seat] = uncounted_answers(lambda: tmp_path, record)
    assert seat["words"] == "" and "returned an empty answer" in seat["said"] and _card(record)["sources"] == []
    assert _card(record)["reported_cause"] == "It returned an empty answer."
    [older] = uncounted_answers(lambda: tmp_path, {**record, "rows": [{**seat, "source_refs": []}]})
    assert older["words"] == "(no text of its answer was saved)" and "no verdict could be read" in older["said"]
    ctx = SimpleNamespace()
    _collect_review_findings(ctx, [{"slot_id": "s1", "model": "m", "text": ""}], {"slot_ids": ["s1"], "parts": [(part,)]})
    assert "returned an empty answer" in ctx._last_review_advisory_findings[0]["reason"]


@pytest.mark.parametrize("cost", [0.125, 0.0, None])
def test_canonical_pending_settles_late_without_reparse_and_keeps_cost_and_receipt(tmp_path, monkeypatch, cost):
    run, _ctx = _produce(tmp_path, _body(), ["change", "coupling"], cost=cost)
    [actor] = run.actors
    pending = ReviewActorRecord("seat", "requested/model", "error", operation_id=actor["operation_id"],
        operation_state="in_flight", late_result_pending=True, recovery_binding=actor["recovery_binding"])
    finalize_seat_outcome(ReviewRequest(surface="multi_model_review", goal="review", policy={"parts": ["change", "coupling"]}),
                          ReviewSlot("seat", "requested/model"), pending)
    raw = _parsed(asdict(pending))
    record = ledger.write_record(tmp_path, ledger.build_commit_gate_record(_facts([raw], panel={"pool": ["seat"]}), drive_root=tmp_path))
    assert record["rows"][0]["outcome"]["status"] == "pending"
    assert _card(record)["transport_status"] == "awaiting" and not review_waiting.outcome_ids(record)

    # The saved assignment and producer CAS are real; only the attempt lookup is supplied here.
    attempt = SimpleNamespace(root_task_id="", review_contract_fingerprint="")
    monkeypatch.setattr(review_pause, "_left_attempt", lambda _record: attempt)
    monkeypatch.setattr(review_pause, "_left_rows", lambda _attempt: [("multi_model_review", "seat", asdict(pending))])
    def no_parse(*_args, **_kwargs):
        pytest.fail("canonical evidence was reparsed")
    monkeypatch.setattr(triad_review, "parse_two_part_answer", no_parse)
    monkeypatch.setattr(triad_review, "whole_answer", no_parse)
    left = {"surface": "commit", "task_id": "truth", "retry_key": "", "record_id": record["record_id"], "drive_root": str(tmp_path)}
    _attempt, seats, gap = review_pause._left_seats(left)
    assert not gap and seats[0]["outcome"] == actor["outcome"]
    settled = review_pause._settle_left_record(left, seats, final=False)
    [seat] = settled["rows"]
    assert settled["state"] == "settled" and settled["verdict"]["aggregate"] == "PASS"
    assert seat["outcome"] == actor["outcome"] and seat["answers"] == actor["outcome"]["answers"]
    assert seat["usd"] == cost
    assert settled["cost"] == {"usd": cost or 0.0, "unknown": cost is None}
    card = _card(settled)
    assert (card["transport_status"], card["parse_status"], card["semantic_verdict"]) == ("success", "valid", "PASS")
    assert card["cost"] == {"kind": "unknown" if cost is None else "usd", "usd": cost}
    # The late record keeps what ran, from this same operation's saved usage; the request stays the request.
    assert seat["operation_id"] == actor["operation_id"] and seat["requested"]["model"] == "requested/model"
    assert {key: seat["effective"][key] for key in ("route", "model", "provider", "source")} == {
        "route": "api_chat", "model": "observed/model", "provider": "openai", "source": "reviewer_slot_last_execution"}
    assert [execution.get("model") for execution in card["executions"]] == ["observed/model"]
    assert (card["requested_model"], card["observed_model"], card["provider"]) == ("requested/model", "observed/model", "openai")
    from ouroboros.review_seat_outcome import room_seat_words

    assert room_seat_words(seats[0]) == "change PASS; coupling PASS"
    unread = {**seats[0], "outcome": {**seats[0]["outcome"], "answers": {"change": {"status": "unanswered"}}}}
    assert room_seat_words(unread) == "answered without a verdict read here; its full answer is in the retained source"
    live = ledger.build_commit_gate_record(_facts([_parsed(actor)]), record_id=record["record_id"]).to_dict()
    assert review_waiting.outcome_ids(live) == review_waiting.outcome_ids(settled)
    assert review_waiting.outcome_ids(settled)[0].endswith(":" + actor["outcome"]["outcome_id"])


@pytest.mark.parametrize("writer", ["collected", "pending_payload"])
def test_legacy_terminal_replaces_pending_truth_and_uses_saved_parts(tmp_path, writer):
    pending = ReviewActorRecord("seat", "m", "error", operation_id="op", operation_state="in_flight", late_result_pending=True)
    finalize_seat_outcome(ReviewRequest(surface="multi_model_review", goal="g", policy={"parts": ["change", "coupling"]}),
                          ReviewSlot("seat", "m"), pending)
    record = ledger.write_record(tmp_path, ledger.build_commit_gate_record(_facts([_parsed(asdict(pending))]), drive_root=tmp_path))
    # No canonical outcome: the retained two-part assignment must still reject a missing coupling block.
    seat = {"slot_id": "seat", "model": "m", "operation_id": "op", "operation_state": "settled", "status": "ok",
            "parts": ["change", "coupling"], "raw_text": '{"change": [], "change_clean": true}', "cost_usd": .125}
    if writer == "collected":
        settled = review_pause._settle_left_record({"drive_root": str(tmp_path), "record_id": record["record_id"]}, [seat], final=True)
    else:
        fresh = ledger.build_commit_gate_record(_facts([_parsed(seat)]), drive_root=tmp_path).to_dict()
        settled = ledger.revise_record(tmp_path, record["record_id"], lambda now: ledger.settle_pending_payload(now, fresh))
    assert settled["state"] == "settled" and settled["verdict"]["aggregate"] == "NOT_PERFORMED"
    assert not settled["rows"][0].get("outcome")
    assert _card(settled)["semantic_verdict"] == "unanswered" and _card(settled)["transport_status"] != "awaiting"
    assert settled["rows"][0]["usd"] == .125


@pytest.mark.parametrize("canonical", [True, False])
def test_receipt_uses_canonical_identity_or_legacy_digest(tmp_path, canonical):
    run, _ctx = _produce(tmp_path, _body(), ["change", "coupling"])
    [actor] = run.actors
    record = ledger.build_commit_gate_record(_facts([_parsed(actor)])).to_dict()
    if not canonical:
        record["rows"][0].pop("outcome")
    before = review_waiting.outcome_ids(record)
    enriched = copy.deepcopy(record)
    enriched["rows"][0]["source_refs"].append({"role": "another_projection", "ref": "same answer"})
    after = review_waiting.outcome_ids(enriched)
    assert (before == after) is canonical
    if canonical:
        enriched["rows"][0]["outcome_id"] = "stale-top-level-id"
        assert review_waiting.outcome_ids(enriched) == before
    else:
        assert len(before[0].rsplit(":", 1)[-1]) == 64
