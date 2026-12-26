import json
from types import SimpleNamespace

import pytest

from ouroboros.triad_review import emit_review_model_error_events, parse_seat_answers, whole_answer

CRITICAL = {"item": "code_quality", "verdict": "FAIL", "severity": "critical", "reason": "loses the row"}
PASSED = {"item": "code_quality", "verdict": "PASS", "severity": "advisory", "reason": "ok"}


def _answer(text, part="result", **kwargs):
    record = parse_seat_answers({"results": [{"model": "m", "slot_id": "s", "text": text}]}, {"s": (part,)},
                                **kwargs).actor_records[0]
    return record.status, record.answers.get(part, {})


@pytest.mark.parametrize("text", [
    "I reviewed NOTHING: every read was denied. The contract asked for entries like " + json.dumps([PASSED]) + ". Please re-run.",
    "Here is my review.\n" + json.dumps([{**CRITICAL, "severity": "advisory"}]),
    "Here is my review.\n" + json.dumps([{k: v for k, v in CRITICAL.items() if k != "severity"}]),
    "I cannot review this diff.\n[]\nNO_FINDINGS",
    "CRITICAL: the {migration} drops the table",
    '[{"item": "code_quality", "verdict": "FAIL", "severity": "critical", "reason": "x", "verdict": "PASS"}]',
    json.dumps({"findings": []}),
], ids=["refusal quoting a pass", "a phrase before advice", "a phrase before a finding without a weight", "refusal quoting the all-clear",
        "words alone", "a key said twice", "an empty envelope"])
def test_words_around_a_list_are_no_vote(text):
    """Only an answer that is, whole, the asked form votes: a quoted example is no approval."""
    assert whole_answer(text, ("result",)) is None
    assert _answer(text) == ("parse_failure", {})


@pytest.mark.parametrize("text", [
    "Here is my review:\n" + json.dumps([PASSED, CRITICAL]),
    "Here is my review.\n```json\n" + json.dumps([CRITICAL]) + "\n```",
    json.dumps([CRITICAL]) + "\n\nSee [1].",
    json.dumps([CRITICAL]) + "\nOn reflection:\n" + json.dumps([PASSED]),
    "I could not open the files. A finding would look like " + json.dumps([CRITICAL]),
    json.dumps({"verdict": "FAIL", "findings": [CRITICAL]}),
    '[' + json.dumps(CRITICAL) + ', {"item": "tests", "verdict": "FAIL", "severity": "advisory", "reason": "the name "x" is reused"}]',
    json.dumps([CRITICAL, PASSED])[:-30],
], ids=["a phrase before", "a phrase before a fence", "a citation after", "a draft before", "refusal quoting a finding",
        "another object", "a list one bare quote broke", "a list cut short"])
@pytest.mark.parametrize("parts", [("result",), ("change", "coupling")], ids=["one question", "both parts"])
def test_a_critical_finding_that_reads_in_an_uncountable_answer_is_no_vote_and_is_kept(text, parts):
    """The host cannot tell an objection from a quoted one, so nothing is counted; but it is not lost either. Seven of
    185 answers of eight small models (24.12.2026) were lists one row had broken, each with a critical row that reads."""
    assert whole_answer(text, ("result",)) is None
    record = parse_seat_answers({"results": [{"model": "m", "slot_id": "s", "text": text}]}, {"s": parts}).actor_records[0]
    assert record.status == "parse_failure" and record.parsed_items == [] and list(record.answers) == [parts[0]]
    kept = record.answers[parts[0]]
    assert (kept["status"], kept["verdict"], kept["critical"], kept["findings"]) == ("unanswered", "", 0, [])
    assert [(row["severity"], row["reason"]) for row in kept["discarded"]] == [("critical", "loses the row")]
    assert kept["error"].endswith("it states 1 critical finding")


@pytest.mark.parametrize("wrap", ["{}", "```json\n{}\n```", "{}\nNO_FINDINGS", "```json\n{}\n```\nNO_FINDINGS",
                                  "```\n{}\nNO_FINDINGS\n```", "{}\\nNO_FINDINGS", '{{"findings": {}}}'])
def test_a_whole_list_keeps_its_vote_in_every_form_the_contract_gives_it(wrap):
    """One outer fence, the session schema's object, and the contract's own closing line after a list with findings
    (17 % of 185 answers of eight small models, 24.12.2026), also with its line break spelled out."""
    status, answer = _answer(wrap.format(json.dumps([PASSED, CRITICAL])))
    assert (status, answer["verdict"], [row["reason"] for row in answer["findings"]]) == ("responded", "FAIL", ["loses the row"])
    if "NO_FINDINGS" in wrap:
        assert _answer(wrap.format("[]"))[1]["verdict"] == "PASS"


@pytest.mark.parametrize("broken, said", [
    ({**CRITICAL, "item": ""}, "1 of its 2 entries have no item or no PASS/FAIL verdict"),
    ({**CRITICAL, "verdict": "BLOCK"}, "1 of its 2 entries have no item or no PASS/FAIL verdict"),
    ("not a row", "1 of its 2 entries have no item or no PASS/FAIL verdict"),
    ({**CRITICAL, "severity": "high"}, "1 FAIL did not say whether it is critical or advisory"),
    ({k: v for k, v in CRITICAL.items() if k != "severity"}, "1 FAIL did not say whether it is critical or advisory"),
])
def test_a_list_approves_only_when_every_row_and_every_weight_was_read(broken, said):
    status, answer = _answer(json.dumps([PASSED, broken]))
    assert (status, answer["status"], answer["error"], answer["findings"]) == ("parse_failure", "unanswered", said, [])
    assert [row["reason"] for row in answer["discarded"]] == [
        broken["reason"] if isinstance(broken, dict) and broken.get("severity") != "critical" else json.dumps(broken)]
    # Beside a finding that says it is critical nothing is lost: the vote is FAIL and the unread row is named beside it.
    status, answer = _answer(json.dumps([broken, {**CRITICAL, "verdict": "fail ", "severity": " Critical"}]))
    assert (status, answer["verdict"], answer["critical"], answer["error"]) == ("responded", "FAIL", 1, said)
    assert answer["findings_incomplete"] is True and len(answer["discarded"]) == 1
    assert [row["reason"] for row in answer["findings"]] == ["loses the row"]


def test_a_skills_rule_weighs_a_finding_that_states_no_weight():
    """The written rule sees the reviewer's own word: a missing one reads critical under "the seat's word" and follows
    the checklist where it names the item; the same answer without a rule is no vote."""
    text = json.dumps([PASSED, {k: v for k, v in CRITICAL.items() if k != "severity"}])
    assert _answer(text, "skill", severity_policy={"code_quality": "seat", "*": "advisory"})[1]["verdict"] == "FAIL"
    assert _answer(text, "skill", severity_policy={"*": "advisory"})[1]["verdict"] == "PASS"
    assert _answer(text, "skill")[0] == "parse_failure"
    chatty = "Here is my review:\n" + text  # the rule weighs what reads among words too
    assert _answer(chatty, "skill", severity_policy={"code_quality": "seat"})[1]["discarded"][0]["severity"] == "critical"
    assert _answer(chatty, "skill", severity_policy={"*": "advisory"}) == ("parse_failure", {})


def test_an_obligation_named_in_the_item_rides_as_its_own_field():
    [row] = _answer(json.dumps([{**CRITICAL, "item": "code_quality (obligation obl-0001)"}]))[1]["findings"]
    assert (row["item"], row["obligation_id"]) == ("code_quality", "obl-0001")


def test_a_single_question_seat_answers_the_findings_array_and_may_omit_items():
    """Contract A for a result or skill seat (owner 21.10, 2A): problems only; a seat that said nothing about an
    item still counts for what it said, and ``[]`` + NO_FINDINGS is a clean answer."""
    one = json.dumps([{"item": "a", "verdict": "FAIL", "severity": "critical", "reason": "bad"}])
    parsed = parse_seat_answers({"results": [
        {"model": "m1", "slot_id": "s1", "text": one},
        {"model": "m2", "slot_id": "s2", "text": "[]\nNO_FINDINGS"},
        {"model": "m3", "slot_id": "s3", "text": "I cannot review this."},
    ]}, {"s1": ("skill",), "s2": ("skill",), "s3": ("skill",)})

    assert parsed.responsive_models == ["m1 [s1]", "m2 [s2]"]
    assert [r.status for r in parsed.actor_records] == ["responded", "responded", "parse_failure"]
    assert parsed.actor_records[0].answers["skill"]["verdict"] == "FAIL"
    assert parsed.actor_records[1].answers["skill"] == {"status": "responded", "verdict": "PASS", "findings": [],
                                                       "critical": 0, "coverage": "n/a"}
    assert [f["item"] for f in parsed.findings] == ["a"]


@pytest.mark.parametrize("part", ["skill", "result", "change"])
def test_a_non_empty_array_with_no_readable_entry_is_no_answer_not_a_clean_one(part):
    """Contract A, every single-question part alike (the rule contract B already applies to its change block):
    an array whose entries carry no ``item`` or no PASS/FAIL ``verdict`` is a parse failure, never a PASS; a readable
    critical beside junk still fails; ``[]`` + NO_FINDINGS stays clean."""
    unreadable = json.dumps([{"item": "host_token_handling", "severity": "critical", "reason": "prints the token"},
                             {"note": "looks fine"}])
    mixed = json.dumps([{"unexpected": "not a finding"},
                        {"item": "bug_hunting", "verdict": "FAIL", "severity": "critical", "reason": "raises"}])
    parsed = parse_seat_answers({"results": [
        {"model": "m1", "slot_id": "s1", "text": unreadable},
        {"model": "m2", "slot_id": "s2", "text": mixed},
        {"model": "m3", "slot_id": "s3", "text": "[]\nNO_FINDINGS"},
    ]}, {"s1": (part,), "s2": (part,), "s3": (part,)}, severity_policy={"host_token_handling": "critical"})
    assert [r.status for r in parsed.actor_records] == ["parse_failure", "responded", "responded"]
    assert parsed.responsive_models == ["m2 [s2]", "m3 [s3]"]
    refused = parsed.actor_records[0].answers[part]
    assert refused["status"] == "unanswered" and refused["verdict"] == "" and refused["findings"] == []
    assert refused["error"] == "2 of its 2 entries have no item or no PASS/FAIL verdict"
    assert parsed.actor_records[1].answers[part]["verdict"] == "FAIL"
    assert [f["item"] for f in parsed.findings] == ["bug_hunting"]
    assert parsed.actor_records[2].answers[part]["verdict"] == "PASS"


def test_a_declared_severity_policy_decides_the_seats_verdict_before_it_is_read():
    """The skill rule (hard-critical items block whatever the seat says; advisory-only items never block;
    an item the policy does not name follows its default) is applied while parsing, so the seat verdict the
    quorum counts already carries it."""
    text = json.dumps([
        {"item": "hard", "verdict": "FAIL", "severity": "advisory", "reason": "seat said advisory"},
        {"item": "soft", "verdict": "FAIL", "severity": "critical", "reason": "seat said critical"},
        {"item": "own", "verdict": "FAIL", "severity": "warning", "reason": "seat keeps its word"},
        {"item": "invented", "verdict": "FAIL", "severity": "critical", "reason": "not a checklist item"},
    ])
    policy = {"hard": "critical", "soft": "advisory", "own": "seat", "*": "advisory"}
    parsed = parse_seat_answers({"results": [{"model": "m1", "slot_id": "s1", "text": text}]},
                                {"s1": ("skill",)}, severity_policy=policy)
    answer = parsed.actor_records[0].answers["skill"]
    assert {f["item"]: f["severity"] for f in answer["findings"]} == {
        "hard": "critical", "soft": "advisory", "own": "advisory", "invented": "advisory"}
    assert (answer["verdict"], answer["critical"]) == ("FAIL", 1)
    # Without a policy the seat's own severities stand (a change seat today).
    plain = parse_seat_answers({"results": [{"model": "m1", "slot_id": "s1", "text": text}]}, {"s1": ("skill",)})
    assert plain.actor_records[0].answers["skill"]["critical"] == 2


def test_quorum_and_degraded_reasons_follow_the_responsive_seats():
    good = json.dumps([{"item": "a", "verdict": "PASS", "severity": "critical", "reason": "ok"}])
    parsed = parse_seat_answers({"results": [
        {"model": "m1", "slot_id": "s1", "verdict": "REVIEW", "text": good},
        {"model": "m2", "slot_id": "s2", "verdict": "REVIEW", "text": good},
        {"model": "m3", "slot_id": "s3", "verdict": "ERROR", "text": "boom"},
    ]}, {})

    assert parsed.quorum_met is True
    assert parsed.degraded_reasons == ["DEGRADED: m3=error (quorum still met)"]
    parsed.actor_records[2].additional = True  # an added adviser is no seat of the panel: its failure weakens nothing
    assert parsed.quorum_met is True and parsed.degraded_reasons == []


def test_responsive_identity_is_the_stable_slot_when_model_label_drifts():
    good = json.dumps([{"item": "a", "verdict": "PASS", "severity": "critical", "reason": "ok"}])
    parsed = parse_seat_answers({"results": [
        {"model": "model-before", "slot_id": "slot-1", "text": good},
    ]}, {"slot-1": ("change",)})

    assert parsed.responsive_models == ["model-before [slot-1]"]
    assert parsed.actor_records[0].slot_id == "slot-1"


def test_emit_review_model_error_events(tmp_path):
    good = json.dumps([{"item": "a", "verdict": "PASS", "severity": "critical", "reason": "ok"}])
    parsed = parse_seat_answers({
        "results": [
            {"model": "m1", "slot_id": "s1", "verdict": "REVIEW", "text": good},
            {"model": "m2", "slot_id": "s2", "verdict": "ERROR", "text": "boom"},
        ]
    }, {})
    logs = tmp_path / "logs"
    logs.mkdir()
    ctx = SimpleNamespace(drive_logs=lambda: logs)

    emit_review_model_error_events(ctx, parsed, source="skill_review", skill_name="demo")

    data = [json.loads(line) for line in (logs / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(row["type"] == "review_model_error" and row.get("skill") == "demo" for row in data)
