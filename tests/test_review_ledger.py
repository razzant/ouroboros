"""Review ledger record: one durable, honest record per authoritative review wave.

One brief, two parts (PR-3 B): every seat row carries the ``parts`` it was asked
and an ``answers`` block per part; the record's verdict is ``reduce_verdict`` over
the assigned seats — the ONE aggregate the gate decides by.
"""
import json
import pathlib
import shutil
from types import SimpleNamespace

import pytest

from ouroboros import review_ledger as rl
from ouroboros.contracts.schema_versions import read_schema_version
from ouroboros.review_ledger import CouplingOutcome
from ouroboros.review_state import load_state
from ouroboros.tools import git
from tests.test_git_review_preflight_gate import candidate  # noqa: F401

TREE, PARENT, DIFF = "t" * 40, "p" * 40, "d" * 64
BOTH, CHANGE = ("change", "coupling"), ("change",)
BRIEFS = {"sha-change": "CHANGE BRIEF", "sha-both": "TWO-PART BRIEF"}
CRITICAL = {"item": "bug", "verdict": "FAIL", "severity": "critical"}


def _answer(part, verdict="PASS", findings=(), status="responded", **extra):
    findings = [dict(f) for f in findings]
    return {"status": status, "verdict": verdict if status == "responded" else "", "findings": findings,
            "critical": sum(1 for f in findings if str(f.get("severity") or "").lower() == "critical"),
            "coverage": "n/a" if part == "change" else "complete", **extra}


def _raw(slot_id, model, status="responded", *, parts=CHANGE, answers="auto", **extra):
    """A parsed actor record. ``answers="auto"`` answers every asked part PASS; ``None``
    omits the block (a legacy packet record that speaks through ``parsed_items``)."""
    row = {"slot_id": slot_id, "model_id": model, "status": status, "raw_text": "[]", "parsed_items": [],
           "cost_usd": 0.01, "parts": list(parts)}
    if answers == "auto" and status == "responded":
        row["answers"] = {part: _answer(part) for part in parts}
    elif isinstance(answers, dict):
        row["answers"] = answers
    row.update(extra)
    return row


def _plan(slot_id, model, route="api_chat", parts=CHANGE, **extra):
    return {"slot_id": slot_id, "model": model, "route": route, "effort": "high", "parts": list(parts),
            "retrieves": "coupling" in parts, "brief_sha": "sha-both" if "coupling" in parts else "sha-change", **extra}


def _facts(raws, *, rows=None, task_id="task-1", **over):
    facts = {
        "task_id": task_id, "root_task_id": task_id, "repo_dir": "/nowhere", "goal": "goal", "scope": "scope",
        "enforcement": "advisory", "blocked": False, "block_reason": "",
        "triad_raw": raws,
        "structured": {
            "started_ts": "2026-10-07T00:00:00+00:00", "brief_texts": dict(BRIEFS),
            "rows": rows if rows is not None else [_plan(r["slot_id"], r["model_id"], parts=r.get("parts") or CHANGE) for r in raws],
        },
        "binding": {"tree_sha": TREE, "parents": [PARENT], "diff_sha256": DIFF}, "binding_fingerprint": "fp",
        "review_contract_fingerprint": "cf", "review_wave_id": "wave-1",
    }
    facts.update(over)
    return facts


def _panel(models=("openai/gpt-5", "anthropic/claude-x", "google/gemini"), status="responded"):
    """The one wave: s1 retrieves (asked both parts), s2 and s3 are packet seats."""
    return [_raw("s1", models[0], status, parts=BOTH, raw_text="two-part answer"),
            _raw("s2", models[1], status), _raw("s3", models[2], status)]


def _three(models=("openai/gpt-5", "anthropic/claude-x", "google/gemini"), status="responded"):
    return [_raw(f"s{i}", m, status) for i, m in enumerate(models, 1)]


def _structured(raws):
    return {"rows": [_plan(r["slot_id"], r["model_id"], parts=r.get("parts") or CHANGE) for r in raws],
            "brief_texts": dict(BRIEFS), "started_ts": "2026-10-07T00:00:00+00:00"}


def _responded():
    return CouplingOutcome(verdict="PASS", status="responded")


def _ran(raws, ts="2026-10-07T00:00:01+00:00"):
    """The wave's own execution rows, each naming the model its seat ran on (what a real
    wave records); without one, a seat's request label is what was asked, never observed."""
    return {r["slot_id"]: {"ts": ts, "surface": "commit_gate", "reported_model": r["model_id"], "effective": {"model": r["model_id"]}} for r in raws}


# --- record shape, schema version, read by id -------------------------------


def test_record_round_trip_schema_version_and_read_by_id(tmp_path):
    # The author's test request travels inside the frozen exhibit the record keeps (``with_author_request``).
    exhibit = {"status": "not_run", "reason": "skipped by the author (skip_tests)", "author_request": {
        "skip_tests": True, "extra_tests": ["tests/test_widened.py"], "full_tests": False, "test_reason": "a consumer"}}
    record = rl.build_commit_gate_record(_facts(_panel(), preflight_execution=exhibit), drive_root=tmp_path)
    written = rl.write_record(tmp_path, record)
    assert read_schema_version(written) == 1 and written["_schema_version"] == 1
    loaded = rl.load_record(tmp_path, record.record_id)
    assert loaded == written
    again = rl.ReviewLedgerRecord.from_dict(loaded)
    assert again.record_id == record.record_id and again.surface == "commit_gate"
    assert loaded["subject"]["tree_sha"] == TREE and loaded["subject"]["base"] == PARENT and loaded["subject"]["diff_sha"] == DIFF
    assert loaded["brief"]["parts"] == ["change", "coupling"] and loaded["brief"]["checklist"]["body_fact"] == "unknown"
    assert loaded["brief"]["checklist"]["how"] == "unknown"
    assert loaded["panel"]["composition"] == "full_pool" and loaded["panel"]["chosen_by"] == "owner"
    assert loaded["panel"]["reason_missing"] is False, "a full pool owes no reason"
    assert [row["parts"] for row in loaded["rows"]] == [["change", "coupling"], ["change"], ["change"]]
    assert loaded["rows"][0]["answers"]["coupling"]["status"] == "responded"
    assert loaded["rows"][1]["answers"]["coupling"]["status"] == "not_asked"
    fingerprints = loaded["fingerprints"]
    assert fingerprints["review_contract"] == "cf" and fingerprints["binding"] == "fp"
    # The reuse key is derived from the record's own fields when the gate hook gives none;
    # the gate's retry key rides the structured facts into the record.
    assert len(fingerprints["reuse_key"]) == 64 and fingerprints["retry_key"] == ""
    assert set(fingerprints) == {"review_contract", "binding", "reuse_key", "retry_key"}
    assert rl.recent_records(tmp_path, "task-1", 5)[0]["reuse_key"] == fingerprints["reuse_key"]
    assert loaded["review_wave_id"] == "wave-1" and loaded["state"] == "settled"
    assert loaded["preflight_execution"] == exhibit, "the author's test request is kept as the author gave it"
    assert json.loads(rl.record_path(tmp_path, record.record_id).read_text(encoding="utf-8")) == loaded
    assert rl.load_record(tmp_path, "rl-missing") is None and rl.load_record(tmp_path, "../evil") is None
    rows = rl.recent_records(tmp_path, "task-1", 5)
    assert [r["record_id"] for r in rows] == [record.record_id]
    assert rows[0]["source_ref"]["path"] == f"state/review_ledger/{record.record_id}.json"
    assert rl.recent_records(tmp_path, "other-task", 5) == []


@pytest.mark.parametrize("raw", [b"{not a record", b'["not a mapping"]', b"\xff"])
def test_corrupt_record_file_is_unreadable_never_absent(tmp_path, raw):
    record = rl.build_commit_gate_record(_facts(_panel()), drive_root=tmp_path)
    assert rl.revise_record(tmp_path, record.record_id, pytest.fail) is None
    rl.write_record(tmp_path, record)
    path = rl.record_path(tmp_path, record.record_id)
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="could not be read"):
        rl.load_record(tmp_path, record.record_id)
    with pytest.raises(ValueError, match="could not be read"):
        rl.write_record(tmp_path, record)
    with pytest.raises(ValueError, match="could not be read"):  # never a revision over history it could not read
        rl.revise_record(tmp_path, record.record_id, pytest.fail)
    assert path.read_bytes() == raw
    path.unlink()
    assert rl.load_record(tmp_path, record.record_id) is None


def test_hot_only_reads_never_open_an_archived_segment(tmp_path):
    record = rl.build_commit_gate_record(_facts(_panel()), drive_root=tmp_path)
    rl.write_record(tmp_path, record)
    assert rl.archived_segments_exist(tmp_path) is False
    archived = rl.ledger_dir(tmp_path) / "index.20261001T000000.jsonl"
    older = dict(rl.index_row(tmp_path, rl.load_record(tmp_path, record.record_id)), record_id="rl-older-0001")
    archived.write_text(json.dumps(older) + "\n", encoding="utf-8")
    assert rl.archived_segments_exist(tmp_path) is True
    assert [r["record_id"] for r in rl.recent_records(tmp_path, "task-1", 5)] == [record.record_id, "rl-older-0001"]
    assert [r["record_id"] for r in rl.recent_records(tmp_path, "task-1", 5, hot_only=True)] == [record.record_id]


def test_the_hot_index_keeps_a_reviews_custody_key_beside_its_purchase_id(tmp_path):
    """A reader that owes a settled review's mark by its retry key finds it in the row, though the wave id names the purchase."""
    record = rl.build_wave_record(_facts(_three(), review_wave_id="rl-purchase", retry_key="review:repo:change:abc:index"),
                                  surface="change", drive_root=tmp_path)
    rl.write_record(tmp_path, record)
    row = rl.recent_records(tmp_path, "task-1", 5)[0]
    assert (row["review_wave_id"], row["retry_key"]) == ("rl-purchase", "review:repo:change:abc:index")


@pytest.mark.parametrize("method, prior, unknown", [
    ("schema", "", False), ("strict", "strict", False), ("light_model_extraction", "", True),
    ("unparsed", "", True), ("", "", True), ("schema", "light_model_extraction", True)])
def test_a_reading_seats_light_verdict_call_leaves_the_bill_a_subtotal(method, prior, unknown):
    """A reading seat keeps only its answer's price; a Light model call that may have read its verdict, now or in the
    operation a continuation superseded, is billed beside it (``review_seat_costs`` sums both). Its purchase's bill is
    then an open subtotal, never complete, and a replay still costs $0; a packet seat, one never sent and a skill's
    ledger bill stay as recorded."""
    from ouroboros.tools.review_change import review_result

    record = rl.build_commit_gate_record(_facts(_panel())).to_dict()
    assert record["cost"] == {"usd": 0.03, "unknown": False}
    [reader] = [row for row in record["rows"] if row["requested"]["delivery"] == "retrieving"]
    reader["effective"]["verdict_method"] = method
    if prior:
        reader["prior_operations"] = [{"operation_id": "op-before", "usd": 0.0, "operation_state": "settled",
                                       "effective": {"verdict_method": prior}}]
    bill = {"usd": 0.03, "unknown": unknown}
    fresh, free = review_result(record, reused=False), review_result(record, reused=True)
    assert fresh["cost"] == fresh["wave_cost"] == free["wave_cost"] == bill and record["cost"]["unknown"] is False
    assert free["cost"] == {"usd": 0.0, "unknown": False}
    assert review_result({**record, "surface": "skill"}, reused=True)["wave_cost"] == record["cost"]
    for operation in (reader, *reader.get("prior_operations", ())):
        operation["operation_state"] = "not_dispatched"
    assert review_result(record, reused=True)["wave_cost"] == record["cost"]


def test_a_join_or_a_continuation_prices_only_the_starts_it_handed_off_first():
    """#3418: a call's own price is what it handed to the engine first (its own ledger, ``note_send``), beside its
    purchase's cumulative bill, whether or not the call reused a record. A join, a choice or repair that sent nothing
    and a run another call sent cost it $0; a first handoff pays its successor, never the operation one superseded, a
    sibling seat's, nor a later head of the same seat, and stays first whatever its worker did around it. A re-post of
    a recorded start, a send or reading its worker may still make after the call returned, a successor with no amount
    yet or no longer held, and a Light request this call actually dispatched leave that share unknown, its known part
    kept as a subtotal. A verdict method alone only informs the whole wave's bill."""
    from ouroboros.review_continuation import PREFIX
    from ouroboros.review_price import note_send, retained_bill
    from ouroboros.tools.review_change import review_result
    from ouroboros.tools.review_collection import continued_bill

    record = rl.build_commit_gate_record(_facts(_panel())).to_dict()
    reader, packet, _ = record["rows"]
    successor, sibling = f"{PREFIX}p2", f"{PREFIX}r"
    reader["effective"]["verdict_method"], reader["operation_id"], packet["operation_id"] = "schema", sibling, successor
    packet["prior_operations"] = [{"operation_id": "op-p1", "usd": 0.5, "operation_state": "settled"}]
    record["cost"] = rl.record_cost(record["rows"])
    assert record["cost"] == {"usd": 0.53, "unknown": False} and retained_bill(record, ()) == {"usd": 0.0, "unknown": False}
    own, free = {"usd": packet["usd"], "unknown": False}, {"usd": 0.0, "unknown": False}
    unpriced = {"usd": 0.0, "unknown": True}
    for marks, share in [
            ([(successor, True)], own), ([], free),  # its first handoff; nothing it handed off (a join, a held send)
            ([(successor, True), (successor, False)], own),  # still running or read after its first handoff
            ([(successor, False), (successor, True)], own),  # left at its handoff, then handed off first after all
            ([(successor, False)], unpriced),  # a re-post, or a worker still able to send or read as the call returned
            ([(successor, True), (sibling, False)], {**own, "unknown": True})]:  # mixed seats: the known part, unknown
        sends = {}
        for operation, first in marks:
            note_send(sends, operation, first)
        cost = continued_bill(record, sends)
        results = [review_result(record, reused=reused, cost=cost) for reused in (False, True)]
        assert [(cost, r["cost"], r["wave_cost"]) for r in results] == [(share, share, record["cost"])] * 2, marks
    open_successor = {**record, "rows": [reader, {**packet, "usd": None, "operation_state": "in_flight"}, record["rows"][2]]}
    assert continued_bill(open_successor, {successor: True}) == {"usd": 0.0, "unknown": True}
    later = {**record, "rows": [reader, {**packet, "operation_id": f"{PREFIX}p3", "usd": 0.2, "prior_operations": [
        {"operation_id": successor, "usd": packet["usd"], "operation_state": "settled"}, *packet["prior_operations"]]},
        record["rows"][2]]}  # the seat has since advanced to a later head, at another price
    assert continued_bill(later, {successor: True}) == own
    assert continued_bill(later, {f"{PREFIX}gone": True}) == {"usd": 0.0, "unknown": True}  # no longer held
    reader["effective"]["verdict_method"] = "light_model_extraction"
    assert retained_bill(record)["unknown"] and retained_bill(record, ()) == {"usd": 0.0, "unknown": False}
    first = {"usd": reader["usd"], "unknown": False}
    assert continued_bill(record, {sibling: True}) == retained_bill(record, {sibling}) == first
    sends = {("light", "light-attempt"): False}
    assert continued_bill(record, sends) == unpriced  # it joined the run, but bought its own Light reading
    note_send(sends, sibling, True)
    assert continued_bill(record, sends) == {**first, "unknown": True}  # both sends, one known subtotal
    skill = {**record, "surface": "skill"}  # its whole bill is the ledger's; a share of it holds seat amounts only
    assert retained_bill(skill) == record["cost"] and continued_bill(skill, sends) == {**first, "unknown": True}


def test_record_vocabulary_is_enforced(tmp_path):
    record = rl.build_commit_gate_record(_facts(_panel()))
    bad = record.to_dict()
    bad["verdict"]["aggregate"] = "MAYBE"
    with pytest.raises(ValueError):
        rl.write_record(tmp_path, bad)
    with pytest.raises(ValueError):
        rl.write_record(tmp_path, {**record.to_dict(), "record_id": "../escape"})
    with pytest.raises(ValueError):
        rl.write_record(tmp_path, {**record.to_dict(), "state": "done"})
    with pytest.raises(ValueError):
        rl.ReviewLedgerRecord.from_dict({**record.to_dict(), "_schema_version": 2})


# --- panels and observed-model distinctness ---------------------------------


@pytest.mark.parametrize("models,distinct,single", [
    (("openai/gpt-5", "anthropic/claude-x", "google/gemini"), 3, False),
    (("openai/gpt-5",), 1, True),
    # three route selectors that SERVED one model: namespace, tag and case do not make three models
    (("openrouter/openai/gpt-5", "openai/GPT-5", "gpt-5:free"), 1, True),
])
def test_panel_distinct_models_follow_observed_models(models, distinct, single):
    record = rl.build_commit_gate_record(_facts(_three(models), slot_executions=_ran(_three(models))))
    panel = record.to_dict()["panel"]
    assert panel["seats"] == len(models) and panel["distinct_models"] == distinct
    assert panel["single_model_panel"] is single and panel["observed_unknown_seats"] == 0
    assert panel["distinct_engines"] >= 1 and panel["assigned"] == [f"s{i}" for i in range(1, len(models) + 1)]
    assert all(row["requested"]["model"] == row["observed_model"] for row in record.to_dict()["rows"])
    # An API request's model label is what was asked: with no execution naming what served, every seat is unknown.
    asked = rl.build_commit_gate_record(_facts(_three(models))).to_dict()
    assert {row["observed_model"] for row in asked["rows"]} == {"unknown"}
    assert (asked["panel"]["distinct_models"], asked["panel"]["observed_unknown_seats"]) == (0, len(models))
    assert asked["panel"]["single_model_panel"] == "unknown"


@pytest.mark.parametrize("usage, expected", [
    ({"provider": "claudexor", "claudexor": {"route": {"model": "terminal-model"}}}, "terminal-model"),
    ({"resolved_model": "pricing-target"}, "unknown"),
    ({"reported_model": "api-answer"}, "api-answer"),
])
def test_api_seat_retains_only_the_returned_answer_identity(usage, expected):
    raw = _raw("s1", "requested-model", usage=usage)
    seat, = rl.build_rows(_facts([raw]))
    assert seat["observed_model"] == expected
    assert seat["requested"]["model"] == "requested-model"


def test_panel_composition_facts_follow_the_author_not_the_seat_count():
    rows = rl.build_rows(_facts(_panel()))
    full = rl.panel_facts(rows)
    assert full["composition"] == "full_pool" and full["reason_missing"] is False and full["reason"] == ""
    assert rl.panel_facts(rows, composition="configured")["composition"] == "full_pool", "the old spelling reads as the pool"
    composed = rl.panel_facts(rows, composition="composed", reason="", chosen_by="author")
    assert composed["composition"] == "composed" and composed["reason_missing"] is True and composed["chosen_by"] == "author"
    assert rl.panel_facts(rows, composition="composed", reason="two seats suffice")["reason_missing"] is False
    # three copies of one model are one distinct model, however many seats sat
    copies = rl.build_rows(_facts(_three(("openai/gpt-5",) * 3), slot_executions=_ran(_three(("openai/gpt-5",) * 3))))
    assert rl.panel_facts(copies)["distinct_models"] == 1 and rl.panel_facts(copies)["single_model_panel"] is True
    assert (full["seats"], full["additional_seats"], full["additional"]) == (3, 0, []), "a plain pool has no added seat"


def test_w3_panel_seats_count_the_assigned_seats_and_an_added_critic_apart(tmp_path):
    """A critic the author added beside the pool is heard, not counted: ``panel.seats``
    is the assigned count the quorum divides by, the added seat is ``additional_seats``,
    and the quorum facts are the same as for the pool alone."""
    raws = [*_three(), _raw("critic", "openai/gpt-5", parts=("coupling",), raw_text="matrix")]
    plans = [_plan(r["slot_id"], r["model_id"], parts=r.get("parts") or CHANGE) for r in raws]
    plans[3]["additional"] = True
    with_critic = rl.build_commit_gate_record(_facts(raws, rows=plans, slot_executions=_ran(raws))).to_dict()
    alone = rl.build_commit_gate_record(_facts(_three(), slot_executions=_ran(_three()))).to_dict()
    panel = with_critic["panel"]
    assert panel["seats"] == 3, "the added critic is not among the seats the quorum divides by"
    assert panel["additional_seats"] == 1
    assert panel["assigned"] == ["s1", "s2", "s3"] and panel["additional"] == ["critic"]
    assert panel["distinct_models"] == 3 and panel["distinct_engines"] == alone["panel"]["distinct_engines"]
    assert with_critic["verdict"]["quorum"] == alone["verdict"]["quorum"], "the denominator is the assigned seats'"
    assert with_critic["verdict"]["quorum"]["required"] == 2 and with_critic["verdict"]["quorum"]["assigned"] == 3
    assert with_critic["verdict"]["per_row"]["critic"] == "PASS", "the added seat's own answer is still recorded"
    indexed = rl.index_row(tmp_path, with_critic)["panel"]
    assert (indexed["seats"], indexed["additional_seats"]) == (3, 1)


def test_unobserved_seat_is_unknown_never_a_distinct_model():
    # a seat whose execution named no model is unknown on any route, counted nowhere
    plans = [_plan("s1", "openai/gpt-5"), _plan("s2", "claude", route="agent_session", session_target="claude=opus"),
             _plan("s3", "openai/gpt-5")]
    raws = _three(("openai/gpt-5", "claude", "openai/gpt-5"))
    record = rl.build_commit_gate_record(_facts(raws, rows=plans, slot_executions=_ran([raws[0], raws[2]])))
    panel, rows = record.to_dict()["panel"], record.to_dict()["rows"]
    assert rows[1]["observed_model"] == "unknown" and rows[1]["requested"]["model"] == "claude"
    assert panel["distinct_models"] == 1 and panel["observed_unknown_seats"] == 1
    assert panel["single_model_panel"] == "unknown"  # the unknown seat could be a second model
    assert rl.distinct_model_facts(["", None, "unknown"]) == {
        "distinct_models": 0, "observed_unknown_seats": 3, "single_model_panel": "unknown"}
    assert rl.distinct_model_facts([]) == {"distinct_models": 0, "observed_unknown_seats": 0, "single_model_panel": "unknown"}


def test_claudexor_rows_running_different_models_are_different_models():
    """The transport is not the model: ``claudexor::codex=gpt-6-astra`` and
    ``claudexor::codex=gpt-5.6-sol`` are two models, while one model through a
    direct provider, OpenRouter or Claudexor is one name."""
    assert rl.normalize_model_name("claudexor::codex=gpt-6-astra") == "gpt-6-astra"
    assert rl.normalize_model_name("claudexor::codex=gpt-5.6-sol") == "gpt-5.6-sol"
    assert rl.normalize_model_name("openai::gpt-5") == rl.normalize_model_name("openai/gpt-5") == "gpt-5"
    assert rl.normalize_model_name("Anthropic::Claude-Opus-5") == rl.normalize_model_name("claudexor::claude=claude-opus-5")
    facts = rl.distinct_model_facts(["claudexor::codex=gpt-6-astra", "claudexor::codex=gpt-5.6-sol",
                                     "claudexor::claude=claude-opus-5"])
    assert facts == {"distinct_models": 3, "observed_unknown_seats": 0, "single_model_panel": False}
    models = ("claudexor::codex=gpt-6-astra", "claudexor::codex=gpt-5.6-sol", "claudexor::codex=gpt-6-astra")
    panel = rl.build_commit_gate_record(_facts(_three(models), slot_executions=_ran(_three(models)))).to_dict()["panel"]
    assert panel["distinct_models"] == 2 and panel["single_model_panel"] is False
    copies = _three(("claudexor::codex=gpt-6-astra",) * 3)
    same = rl.build_commit_gate_record(_facts(copies, slot_executions=_ran(copies))).to_dict()["panel"]
    assert same["distinct_models"] == 1 and same["single_model_panel"] is True


def test_session_seat_observed_model_comes_from_its_execution_record():
    plans = [_plan("s1", "claude", route="agent_session", session_target="claude=opus")]
    executions = {"s1": {"ts": "2026-10-07T00:00:01+00:00", "effective": {"route": "agent_session:claude", "model": "claude-opus-5",
                                                                           "verdict_method": "structured"}}}
    facts = _facts([_raw("s1", "claude")], rows=plans, slot_executions=executions)
    row = rl.build_commit_gate_record(facts).to_dict()["rows"][0]
    assert row["observed_model"] == "claude-opus-5" and row["effective"]["model"] == "claude-opus-5"
    assert row["effective"]["source"] == "reviewer_slot_last_execution" and row["requested"]["model"] == "claude"
    stale = {"s1": {**executions["s1"], "ts": "2026-10-06T00:00:00+00:00"}}  # an earlier wave's execution
    row = rl.build_commit_gate_record(_facts([_raw("s1", "claude")], rows=plans, slot_executions=stale)).to_dict()["rows"][0]
    assert row["observed_model"] == "unknown" and row["effective"]["source"] == "requested"


def test_a_send_never_left_records_absence_not_the_requested_route():
    """A slot-execution row that witnessed no send carries ``effective={route:'', model:''}``
    (reviewer_slot_config's released-reservation record): the ledger row keeps that absence —
    never the requested route dressed up as the executed one — and the card's actor mints no
    execution for it, while a projection row written before that fact (no route key) keeps the
    legacy requested-route reading."""
    from ouroboros.review_projection import ledger_record_panel

    plans = [_plan("s1", "claude"), _plan("s2", "claude=opus", route="agent_session", session_target="claude=opus")]
    released = {"s1": {"ts": "2026-10-07T00:00:01+00:00", "effective": {"route": "", "model": ""}}}
    settled = {"s2": {"ts": "2026-10-07T00:00:01+00:00",
                      "effective": {"route": "agent_session:claude", "model": "claude-opus-5", "verdict_method": "structured"}}}
    record = rl.build_commit_gate_record(
        _facts([_raw("s1", "claude", status="error"), _raw("s2", "claude=opus")],
               rows=plans, slot_executions={**released, **settled}))
    rows = {row["seat_id"]: row for row in record.to_dict()["rows"]}
    assert rows["s1"]["effective"]["route"] == "" and rows["s1"]["effective"]["model"] == ""
    assert rows["s1"]["effective"]["source"] == "reviewer_slot_last_execution"
    assert rows["s1"]["requested"]["route"] == "api_chat" and rows["s1"]["requested"]["model"] == "claude"
    actors = {actor["slot_id"]: actor for actor in ledger_record_panel(record.to_dict())["actors"]}
    assert actors["s1"]["executions"] == [], "a send that never left ran nothing"
    assert actors["s2"]["executions"] == [{"kind": "harness", "harness_id": "claude", "model": "claude-opus-5"}]
    legacy = {"s1": {"ts": "2026-10-07T00:00:01+00:00", "effective": {"model": "gpt-5.6-sol"}}}
    old = rl.build_commit_gate_record(
        _facts([_raw("s1", "claude")], rows=plans[:1], slot_executions=legacy)).to_dict()["rows"][0]
    assert old["effective"]["route"] == "api_chat" and old["effective"]["model"] == "gpt-5.6-sol"


# --- verdict reduction -----------------------------------------------------


def test_verdict_pass_fail_quorum_failed_not_dispatched_and_pending():
    passed = rl.build_commit_gate_record(_facts(_panel())).to_dict()["verdict"]
    assert passed["aggregate"] == "PASS" and passed["per_question"] == {"change": "PASS", "coupling": "PASS"}
    assert passed["reason"] == "pass"
    assert passed["quorum"] == {"required": 2, "responded": 3, "assigned": 3, "parts": {
        "change": {"required": 2, "assigned": 3, "responded": 3}, "coupling": {"required": 1, "assigned": 1, "responded": 1}}}

    rows = _panel()
    rows[1]["answers"] = {"change": _answer("change", "FAIL", [CRITICAL])}
    failed = rl.build_commit_gate_record(_facts(rows, blocked=True, block_reason="critical_findings",
                                                critical_findings=[CRITICAL])).to_dict()["verdict"]
    assert failed["aggregate"] == "FAIL" and failed["per_question"] == {"change": "FAIL", "coupling": "PASS"}
    assert failed["per_row"]["s2"] == "FAIL" and failed["critical_findings"] == [CRITICAL]

    rows = _panel()
    rows[0]["answers"]["coupling"] = _answer("coupling", "FAIL", [{"item": "forgotten_touchpoints", "severity": "critical"}])
    coupling_fail = rl.build_commit_gate_record(_facts(rows, blocked=True, block_reason="critical_findings")).to_dict()["verdict"]
    assert coupling_fail["per_question"] == {"change": "PASS", "coupling": "FAIL"} and coupling_fail["aggregate"] == "FAIL"
    assert coupling_fail["per_row"]["s1"] == "FAIL"

    short = _panel(status="error")
    short[1] = _raw("s2", "anthropic/claude-x")
    quorum = rl.build_commit_gate_record(_facts(short, blocked=True, block_reason="review_quorum")).to_dict()["verdict"]
    assert quorum["aggregate"] == "QUORUM_FAILED" and quorum["per_question"]["change"] == "unanswered"
    assert quorum["quorum"]["parts"]["change"] == {"required": 2, "assigned": 3, "responded": 1}

    refused = rl.build_commit_gate_record(_facts([], dispatch_refusal={"kind": "identical_diff_refused", "message": "same bytes"},
                                                 blocked=True, block_reason="identical_diff_refused")).to_dict()
    assert refused["verdict"]["aggregate"] == "NOT_DISPATCHED" and refused["dispatch_refusal"]["kind"] == "identical_diff_refused"
    assert refused["verdict"]["per_question"] == {"change": "not_performed", "coupling": "not_performed"}
    assert refused["state"] == "settled" and refused["cost"] == {"usd": 0.0, "unknown": False}

    withheld = _panel(status="not_dispatched")
    for row in withheld:
        row["operation_state"] = "not_dispatched"
    budget = rl.build_commit_gate_record(_facts(withheld, blocked=True, block_reason="review_wave_budget_insufficient")).to_dict()
    assert budget["verdict"]["aggregate"] == "NOT_DISPATCHED" and set(budget["verdict"]["per_row"].values()) == {"NOT_DISPATCHED"}

    pending_rows = _panel()
    pending_rows[2] = _raw("s3", "google/gemini", "pending", cost_usd=None,
                           operation_state="in_flight", late_result_pending=True)
    pending = rl.build_commit_gate_record(_facts(pending_rows)).to_dict()
    assert pending["state"] == "pending" and pending["verdict"]["aggregate"] == "NOT_PERFORMED"
    assert pending["verdict"]["reason"] == "review_late_result_pending"
    assert pending["cost"]["unknown"] is True  # this seat has not reported an amount

    # a gate that blocked never reads as PASS even with clean answers
    blocked = rl.build_commit_gate_record(_facts(_panel(), blocked=True, block_reason="owner_stopped")).to_dict()["verdict"]
    assert blocked["aggregate"] == "NOT_PERFORMED" and "gate_block:owner_stopped" in blocked["degraded_reasons"]


def test_quorum_failed_is_decided_before_fail_as_the_gate_does():
    """One responded seat carrying a critical FAIL among two silent seats is a wave
    WITHOUT quorum, not a FAIL: the record follows the gate's order (§1.7)."""
    rows = _panel(status="error")
    rows[1] = _raw("s2", "anthropic/claude-x", answers={"change": _answer("change", "FAIL", [CRITICAL])})
    verdict = rl.build_commit_gate_record(_facts(rows, blocked=True, block_reason="review_quorum")).to_dict()["verdict"]
    assert verdict["aggregate"] == "QUORUM_FAILED" and verdict["reason"] == "review_quorum"
    assert verdict["per_question"]["change"] == "FAIL", "the finding is still recorded against its part"


def test_coupling_not_performed_blocks_a_wave_of_packet_seats_only():
    """Nobody asked the coupling question (an all-packet panel) or every asked seat left
    it unanswered: the wave is NOT_PERFORMED even when every change answer is clean."""
    packets = rl.build_commit_gate_record(_facts(_three())).to_dict()["verdict"]
    assert packets["aggregate"] == "NOT_PERFORMED" and packets["reason"] == "coupling_not_performed"
    assert packets["per_question"] == {"change": "PASS", "coupling": "not_performed"}
    assert packets["quorum"]["parts"]["coupling"] == {"required": 0, "assigned": 0, "responded": 0}

    rows = _panel()
    rows[0]["answers"]["coupling"] = _answer("coupling", "", status="unanswered", error="coupling_block_missing")
    missing = rl.build_commit_gate_record(_facts(rows)).to_dict()["verdict"]
    assert missing["aggregate"] == "NOT_PERFORMED" and missing["reason"] == "coupling_not_performed"
    assert missing["per_question"] == {"change": "PASS", "coupling": "unanswered"}
    assert missing["quorum"]["responded"] == 3, "the seat that spoke still counts toward the wave's quorum"
    assert missing["per_row"]["s1"] == "unanswered"


@pytest.mark.parametrize("part", ["change", "coupling"])
def test_no_pass_forms_over_a_critical_finding_no_verdict_counts(part):
    """Two clean seats passed the wave over a third whose critical finding stood in an answer the gate could not count.
    It is no FAIL, since it may be a quote; the round has no verdict, so the same call asks again instead of replaying."""
    held = _answer(part, status="unanswered", error="the answer is not the asked form alone", discarded=[CRITICAL])
    clean = [_raw("s1", "openai/gpt-5", parts=BOTH), _raw("s2", "anthropic/claude-x", parts=BOTH)]
    seat = _raw("s3", "google/gemini", "parse_failure" if part == "change" else "responded", parts=BOTH,
                answers={"change": _answer("change"), "coupling": _answer("coupling"), part: held})

    def settled(*raws):
        return rl.build_commit_gate_record(_facts(list(raws))).to_dict()

    record = settled(*clean, seat)
    assert (record["verdict"]["aggregate"], record["verdict"]["reason"]) == ("NOT_PERFORMED", "critical_not_counted")
    assert record["verdict"]["per_row"]["s3"] == "unanswered" and record["rows"][2]["critical_count"] == 0
    assert not rl.reusable_outcome(record) and rl.reusable_outcome(settled(*clean))
    # Advice holds nothing, nor does a row that is no FAIL though it echoes the checklist's weight; a counted FAIL says
    # more, and an adviser is heard, never counted.
    for row in ({"severity": "advisory"}, {"verdict": "N/A"}):
        other = {**seat["answers"], part: {**held, "discarded": [{**CRITICAL, **row}]}}
        assert settled(*clean, {**seat, "answers": other})["verdict"]["aggregate"] == "PASS", row
    objects = _raw("s2", "anthropic/claude-x", parts=BOTH, answers={"change": _answer("change", "FAIL", [CRITICAL]), "coupling": _answer("coupling")})
    assert settled(clean[0], objects, seat)["verdict"]["reason"] == "critical_findings"
    assert rl.reduce_verdict([{**row, "additional": row["seat_id"] == "s3"} for row in record["rows"]])["aggregate"] == "PASS"


def test_a_coupling_only_seat_answers_the_coupling_alone():
    rows = [*_three(), _raw("critic", "openai/gpt-5", parts=("coupling",), raw_text="matrix")]
    verdict = rl.build_commit_gate_record(_facts(rows)).to_dict()["verdict"]
    assert verdict["aggregate"] == "PASS" and verdict["quorum"]["parts"]["coupling"] == {"required": 1, "assigned": 1, "responded": 1}
    assert verdict["quorum"]["parts"]["change"]["assigned"] == 3


def test_w1_the_gate_plan_vectors_keep_an_added_seat_out_of_the_decision():
    """``rows_from_plan`` (the gate's rows) and the wave description the ledger record is
    built from both carry the plan's ``additional`` bit, so a seat the author added beside
    the pool is heard but never counted: the gate decides over the assigned seats exactly
    as ``build_wave_record`` does, and the described quorum is the assigned seats'."""
    from ouroboros.tools.parallel_review import _describe_review_wave

    plan = {"slot_ids": ["s1", "s2", "critic"], "models": ["m/one", "m/two", "m/critic"],
            "routes": ["api_chat"] * 3, "efforts": ["high"] * 3, "session_targets": [""] * 3,
            "session_profiles": [""] * 3, "subagent_ids": ["s1", "s2", "critic"], "retrieves": [True, False, True],
            "parts": [BOTH, CHANGE, ("coupling",)], "additional": [False, False, True], "brief_shas": ["sha-both", "", "sha-both"]}
    raws = [_raw("s1", "m/one", parts=BOTH), _raw("s2", "m/two"),
            _raw("critic", "m/critic", parts=("coupling",), answers={"coupling": _answer("coupling", "FAIL", [CRITICAL])})]
    rows = rl.rows_from_plan(plan, plan["routes"], raws)
    assert [row["additional"] for row in rows] == [False, False, True]
    # The decision (``reduce_verdict``, which the gate and the record share) is the assigned seats':
    # the added critic's FAIL is its own row, never the wave's.
    verdict = rl.reduce_verdict(rows)
    assert verdict["aggregate"] == "PASS" and verdict["per_row"]["critic"] == "FAIL"
    assert verdict == {**rl.reduce_verdict([row for row in rows if not row["additional"]]), "per_row": verdict["per_row"]}
    described = _describe_review_wave({"row_plan": plan, "prompt": "packet"}, started_ts="t", retry_key="",
                                      wave_refusal="", exited=False, early="")
    assert [row["additional"] for row in described["rows"]] == [False, False, True]
    assert [row["parts"] for row in described["rows"]] == [["change", "coupling"], ["change"], ["coupling"]]
    assert described["quorum"] == 2, "two assigned seats: the added one is outside the quorum"
    record = rl.build_commit_gate_record(_facts(raws, rows=described["rows"])).to_dict()
    assert record["panel"]["assigned"] == ["s1", "s2"] and record["panel"]["additional"] == ["critic"]
    assert record["verdict"]["aggregate"] == "PASS" and record["rows"][2]["additional"] is True


def test_gate_and_ledger_project_the_same_session_choice_without_the_payer():
    from dataclasses import replace

    from ouroboros.review_records import ReviewActorRecord
    from ouroboros.review_wave import observe_review_execution
    from ouroboros.reviewer_slot_config import commit_triad_delivery, compose_review_panel, composed_review_pool
    from ouroboros.tools.parallel_review import _describe_review_wave
    from tests.review_pool_rosters import pool_roster, pool_seat

    document = {"OUROBOROS_PROCESSING_PREFERENCE": "economy", "OUROBOROS_SUBAGENTS": pool_roster(
        pool_seat("packet", "openrouter::openai/test", processing_preference="standard"),
        pool_seat("implicit", "codex=m", kind="agent_session"),
        pool_seat("bare", "codex=m", kind="agent_session", processing_preference="fast"))}
    panel = compose_review_panel(surface="change", snapshot=document)
    with composed_review_pool(panel.seats):
        plan = commit_triad_delivery()
    assert plan["processing_preferences"] == ["standard", "economy", ""]
    gate = rl.rows_from_plan(plan, plan["routes"], [])
    wave = _describe_review_wave({"row_plan": plan}, started_ts="t", retry_key="",
                                 wave_refusal="", exited=False, early="")
    assert [r["requested"]["processing_preference"] for r in gate] == ["", "", "fast"]
    assert [r.get("processing_preference") for r in wave["rows"]] == [None, "", "fast"]
    assert "row_processing" not in json.dumps(wave)
    [reserved] = rl.build_rows({"triad_raw": [{"slot_id": "bare", "route": "agent_session",
                                              "review_plan": {"processing_preference": "fast"}}]})
    assert reserved["requested"]["processing_preference"] == "fast"

    # The drain can have just a live slot and a send witness, before the usage receipt arrives.
    slots = [seat.slot for seat in panel.seats]
    legacy = replace(slots[1], slot_id="legacy", row_processing=None)
    call = SimpleNamespace()
    for slot in [*slots, legacy]:
        actor = ReviewActorRecord(slot.slot_id, slot.model, "ok", operation_id=f"op-{slot.slot_id}",
                                  usage={"physical_dispatch_observed": True})
        observe_review_execution(call, "multi_model_review", slot, actor, "wave")
    rows = call._last_review_slot_executions
    assert {sid: data["requested"]["processing_preference"] for sid, data in rows.items()} == {
        "packet": "standard", "implicit": "", "bare": "fast", "legacy": "economy"}


def test_row_verdict_and_question_verdict_follow_the_answers():
    rows = rl.build_rows(_facts(_panel()))
    assert [rl.row_verdict(row) for row in rows] == ["PASS", "PASS", "PASS"]
    assert rl.question_verdict(rows, "coupling", required=1) == "PASS" and rl.question_verdict(rows, "change", required=2) == "PASS"
    assert rl.question_verdict(rows, "change", required=4) == "unanswered"
    assert rl.question_verdict([rows[1]], "coupling", required=1) == "not_performed"
    assert rl.seat_parts({"retrieves": True}) == ("change", "coupling") and rl.seat_parts({"retrieves": False}) == ("change",)
    assert rl.seat_parts({"retrieves": True}, coupling_only=True) == ("coupling",)


# --- retention, index, rotation, GC -----------------------------------------


def _ctx_on_child(root, child):
    return SimpleNamespace(drive_root=child, budget_drive_root=root, task_metadata={})


def test_an_index_line_cut_short_costs_only_itself(tmp_path):
    """A disk that filled up inside one append leaves a line with no end; the record written next keeps its own row."""
    def written():
        return rl.write_record(tmp_path, rl.ReviewLedgerRecord(
            record_id=rl.new_record_id(), state="settled", task_id="task-1", surface="result",
            verdict={"aggregate": "PASS"}))["record_id"]

    first = written()
    with rl.index_path(tmp_path).open("a", encoding="utf-8") as index:
        index.write('{"record_id": "rl-cut", "task_')
    second = written()
    assert [row["record_id"] for row in rl.recent_records(tmp_path, "task-1")] == [second, first]


def test_sources_are_retained_before_the_index_row_and_survive_rotation_and_child_gc(tmp_path, monkeypatch):
    root, child = tmp_path / "canonical", tmp_path / "child"
    root.mkdir()
    child.mkdir()
    ctx = _ctx_on_child(root, child)
    assert rl.ledger_root(ctx) == root.resolve()
    monkeypatch.setattr(rl, "INDEX_MAX_BYTES", 1)  # every write after the first rotates the hot index
    ids = []
    for n in range(3):
        record = rl.build_commit_gate_record(_facts(_panel(), task_id="task-1"), drive_root=rl.ledger_root(ctx))
        rl.write_record(rl.ledger_root(ctx), record)
        ids.append(record.record_id)
    assert not (child / "state").exists(), "the child execution drive holds no ledger"
    segments = sorted(p.name for p in rl.ledger_dir(root).iterdir() if p.name.startswith("index.") and p.name != "index.jsonl")
    assert len(segments) == 2 and all(name.endswith(".jsonl") for name in segments)
    shutil.rmtree(child)  # child-drive GC
    rows = rl.recent_records(root, "task-1", 10)
    assert [r["record_id"] for r in rows] == list(reversed(ids))
    assert all(r["heavy_stripped"] is True and "rows" not in r for r in rows)
    for record_id in ids:
        payload = rl.load_record(root, record_id)
        refs = [ref for row in payload["rows"] for ref in row["source_refs"]]
        prompts = {ref["part"]: ref for ref in refs if ref["role"] == "prompt"}
        assert rl.read_source(root, "task-1", prompts["change"]) == b"CHANGE BRIEF"
        assert rl.read_source(root, "task-1", prompts["change,coupling"]) == b"TWO-PART BRIEF"
        answers = [ref for ref in refs if ref["role"] == "response"]
        assert len(answers) == 3 and {rl.read_source(root, "task-1", ref) for ref in answers} == {b"[]", b"two-part answer"}
        assert all(ref["ref"]["path"].startswith("source_handles/context_checkpoints/review-ledger-") for ref in refs)
        assert all(rl.source_ref_resolvable(root, "task-1", ref) for ref in refs)


def test_one_tasks_rows_are_found_in_the_archive_without_parsing_it_whole_again(tmp_path, monkeypatch):
    """A segment is written once: its tasks are read once per process, and afterwards only the hot index and the
    segments that name the task are opened. A rotation while the index is read hides nothing."""
    from ouroboros import review_history, utils

    def write(task):
        return rl.write_record(tmp_path, rl.build_commit_gate_record(_facts(_panel(), task_id=task), drive_root=tmp_path))["record_id"]

    monkeypatch.setattr(rl, "INDEX_MAX_BYTES", 1)  # every write after the first rotates the hot index
    old = write("task-1")
    for _ in range(3):
        write("task-2")
    opened, read = [], utils.iter_jsonl_objects
    for owner in (utils, rl):
        monkeypatch.setattr(owner, "iter_jsonl_objects", lambda path, **kwargs: (opened.append(pathlib.Path(path).name), read(path, **kwargs))[1])
    rows, gaps = review_history.task_rows(tmp_path, "task-1")
    assert ([row["record_id"] for row in rows], gaps) == ([old], set()) and len(opened) == 5
    opened.clear()
    assert review_history.task_rows(tmp_path, "task-1", surface="commit_gate")[0] == rows
    assert len(opened) == 2 and opened[0] == "index.jsonl"
    assert review_history.task_rows(tmp_path, "task-1", surface="result") == ([], set())

    new = write("task-1")
    hot, segments = rl.index_path(tmp_path), rl._index_segments

    def rotated_meanwhile(root, gaps=None):  # after the hot index was read, before the archive is listed
        monkeypatch.setattr(rl, "_index_segments", segments)
        write("task-2")
        return segments(root, gaps)
    monkeypatch.setattr(rl, "_index_segments", rotated_meanwhile)
    assert [row["record_id"] for row in review_history.task_rows(tmp_path, "task-1")[0]] == [new, old]
    assert new not in hot.read_text(encoding="utf-8")


def test_reuse_lookup_reads_the_hot_index_first_and_opens_the_archive_only_on_a_miss(tmp_path, monkeypatch):
    """A6: the reuse lookup is staged — the bounded hot index, then (only after a
    hot miss) the archived segments newest-first until the first match — and it
    discloses what it read."""
    monkeypatch.setattr(rl, "INDEX_MAX_BYTES", 1)  # every write after the first rotates the hot index
    keys = [f"reuse-key-{n}" for n in range(3)]
    for key in keys:  # three records → the two oldest keys live in archived segments, the newest in the hot index
        rl.write_record(tmp_path, rl.build_commit_gate_record(_facts(_panel(), reuse_key=key), drive_root=tmp_path))
    assert len(rl._index_segments(tmp_path)) == 2
    opened = []
    real_iter = rl.iter_jsonl_objects
    monkeypatch.setattr(rl, "iter_jsonl_objects", lambda path: (opened.append(pathlib.Path(path).name), real_iter(path))[1])

    lookup = {}
    hit = rl.find_reusable(tmp_path, keys[2], lookup=lookup)
    assert hit is not None and hit["fingerprints"]["reuse_key"] == keys[2]
    assert lookup == {"rows_read": 1, "archive_segments": 0} and opened == ["index.jsonl"]

    opened.clear()
    lookup = {}
    hit = rl.find_reusable(tmp_path, keys[1], lookup=lookup)  # the newest archived segment: one is opened, not both
    assert hit is not None and hit["fingerprints"]["reuse_key"] == keys[1]
    assert lookup == {"rows_read": 2, "archive_segments": 1}
    assert opened[0] == "index.jsonl" and len(opened) == 2 and opened[1] != "index.jsonl"

    opened.clear()
    lookup = {}
    assert rl.find_reusable(tmp_path, "reuse-key-of-a-new-subject", lookup=lookup) is None  # a miss reads everything, disclosed
    assert lookup == {"rows_read": 3, "archive_segments": 2} and len(opened) == 3
    assert rl.find_reusable(tmp_path, "", lookup=(lookup := {})) is None and lookup["rows_read"] == 0


def test_an_exact_unreadable_purchase_blocks_only_its_buyers_miss_not_a_readable_answer(tmp_path):
    key, refused_key = "same-exact-change", "prior-predispatch-refusal"
    older = rl.write_record(tmp_path, rl.build_wave_record(
        _facts(_panel(), reuse_key=key), surface="change", drive_root=tmp_path))
    hot = rl.index_path(tmp_path)
    hot.replace(hot.with_name("index.20261215T000000.jsonl"))
    newer = rl.write_record(tmp_path, rl.build_wave_record(
        _facts(_panel(), reuse_key=key), surface="change", drive_root=tmp_path))
    refused = rl.write_record(tmp_path, rl.build_wave_record(
        _facts([], reuse_key=refused_key, dispatch_refusal={"kind": "review_cycles_exhausted"}),
        surface="change", drive_root=tmp_path))
    rl.record_path(tmp_path, newer["record_id"]).unlink()
    rl.record_path(tmp_path, refused["record_id"]).unlink()
    lookup = {}
    assert rl.find_reusable(tmp_path, key, lookup=lookup, owner_task=older["task_id"])["record_id"] == older["record_id"]
    assert lookup == {"rows_read": 3, "archive_segments": 1}
    rl.record_path(tmp_path, older["record_id"]).unlink()
    with pytest.raises(ValueError, match=f"indexed prior review {newer['record_id']}"):
        rl.find_reusable(tmp_path, key, owner_task=older["task_id"])
    assert rl.find_reusable(tmp_path, key, owner_task="another-task") is None
    assert rl.find_reusable(tmp_path, refused_key, owner_task=older["task_id"]) is None


def test_index_keeps_heavy_fields_for_a_row_whose_source_does_not_resolve(tmp_path, monkeypatch):
    rows = _panel()
    rows[1]["answers"] = {"change": _answer("change", "FAIL", [CRITICAL])}
    record = rl.build_commit_gate_record(_facts(rows, critical_findings=[CRITICAL]), drive_root=tmp_path)
    payload = rl.write_record(tmp_path, record)
    hot = rl.index_path(tmp_path).read_text(encoding="utf-8").splitlines()
    assert json.loads(hot[-1])["heavy_stripped"] is True and "critical_findings" not in json.loads(hot[-1])["verdict"]
    from tests._source_store_helpers import delete_retained_source

    lost = [ref for row in payload["rows"] for ref in row["source_refs"] if ref["role"] == "response"][0]
    delete_retained_source(tmp_path, "task-1", lost["ref"])
    assert not rl.record_sources_resolvable(tmp_path, payload)
    row = rl.index_row(tmp_path, payload)
    assert row["heavy_stripped"] is False and row["verdict"]["critical_findings"] == [CRITICAL]
    assert row["rows"] == payload["rows"]
    # rotation never archives it: the row is carried into the fresh hot index
    monkeypatch.setattr(rl, "INDEX_MAX_BYTES", 1)
    rl.write_record(tmp_path, rl.build_commit_gate_record(_facts(_panel()), drive_root=tmp_path))
    kept = [json.loads(line) for line in rl.index_path(tmp_path).read_text(encoding="utf-8").splitlines()]
    assert [r["record_id"] for r in kept][0] == record.record_id
    unresolvable_record = {**payload, "record_id": "rl-never-written"}
    assert rl.index_row(tmp_path, unresolvable_record)["heavy_stripped"] is False


def test_late_settle_raises_revision_and_a_stale_snapshot_never_overwrites(tmp_path):
    rows = _panel()
    rows[2] = _raw("s3", "google/gemini", "pending", operation_state="in_flight", late_result_pending=True)
    record = rl.build_commit_gate_record(_facts(rows), drive_root=tmp_path)
    first = rl.write_record(tmp_path, record)
    assert first["revision"] == 1 and first["state"] == "pending"
    stale = {**first, "state": "settled", "verdict": {**first["verdict"], "aggregate": "PASS"}}
    assert rl.write_record(tmp_path, stale) == first, "same revision: the existing record wins unchanged"
    assert rl.load_record(tmp_path, record.record_id)["state"] == "pending"
    settled = rl.build_commit_gate_record(_facts(_panel()), record_id=record.record_id, drive_root=tmp_path).to_dict()
    revised = rl.revise_record(tmp_path, record.record_id, lambda payload: {**settled, "revision": payload["revision"], "ts": payload["ts"]})
    assert revised["revision"] == 2 and revised["state"] == "settled" and revised["verdict"]["aggregate"] == "PASS"
    assert rl.write_record(tmp_path, {**first, "revision": 1}) == revised, "a lower revision never overwrites"
    assert rl.write_record(tmp_path, {**first, "revision": 2}) == revised
    recent = rl.recent_records(tmp_path, "task-1", 5)
    assert len(recent) == 1 and recent[0]["revision"] == 2 and recent[0]["state"] == "settled"
    lines = rl.index_path(tmp_path).read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["revision"] for line in lines] == [1, 2]
    assert rl.revise_record(tmp_path, "rl-absent", lambda p: p) is None
    noted = rl.note_author_decision(tmp_path, record.record_id, {"disposition": "accepted", "rationale": "ok"})
    decision = dict(noted["author_decision"])
    source = decision.pop("source_ref")
    assert noted["revision"] == 3 and decision == {
        "disposition": "accepted", "rationale": "ok", "reused_record_id": record.record_id}
    assert json.loads(rl.read_source(tmp_path, "task-1", source))["decision"] == decision


def test_tests_evidence_lands_only_on_the_record_of_the_tested_tree(tmp_path):
    """A hermetic test run proves ONE tree. Its fact is written on the record whose
    subject is that tree and refused (record untouched, ``None``) for any other, so
    an external runner cannot stamp a passed suite onto a different candidate."""
    record = rl.build_commit_gate_record(_facts(_panel()), drive_root=tmp_path)
    written = rl.write_record(tmp_path, record)
    assert written["subject"]["tree_sha"] == TREE and written["tests"]["policy"] != "run"
    tested = {"head": "a" * 40, "tree": TREE, "index_tree": "b" * 40, "file_surface": "worktree",
              "worktree_vs_index": "different_git_tree", "worktree_vs_subject": "same_git_inputs"}
    tests = {"policy": "run", "result": "passed", "proof": "candidate_bound", "tested": tested}

    assert rl.attach_tests_evidence(tmp_path, record.record_id, tests=tests, tree_sha="x" * 40) is None
    assert rl.attach_tests_evidence(tmp_path, record.record_id, tests=tests, tree_sha="") is None
    assert rl.attach_tests_evidence(tmp_path, "rl-absent", tests=tests, tree_sha=TREE) is None
    assert rl.load_record(tmp_path, record.record_id) == written, "a refused attachment changes nothing"

    revised = rl.attach_tests_evidence(tmp_path, record.record_id, tests=tests, tree_sha=TREE)
    assert revised["revision"] == 2 and revised["tests"] == {**tests, "tree_sha": TREE}
    assert rl.load_record(tmp_path, record.record_id)["tests"] == {**tests, "tree_sha": TREE}


# --- commit gate hook ---------------------------------------------------------


def _wire(ctx, monkeypatch, reviewer):
    git._reset_commit_review_state(ctx)
    monkeypatch.setattr(git, "_run_review_preflight_tests", lambda *a, **kw: None)
    monkeypatch.setattr(git, "_run_parallel_review", reviewer)


def _cycle(ctx, message="Review changed candidate"):
    return git._run_reviewed_stage_cycle(ctx, message, 0, skip_advisory_pre_review=True, require_release_tag=False)


def _record_id(result):
    """The record a gate outcome names: on its own when Git ran, inside the returned review_reference otherwise."""
    return str(result.get("review_record_id") or (result.get("review_reference") or {}).get("review_record_id") or "")


def _attempt_rows(ctx):
    return [row for row in load_state(ctx.drive_root).attempts if row.tool_name == "commit_reviewed"]


def _commit_reviewed(ctx, *args, **kwargs):
    """The registered public handler (what the model calls), not the internal commit routine."""
    handler = next(entry.handler for entry in git.get_tools() if entry.name == "commit_reviewed")
    return handler(ctx, *args, **kwargs)


def test_gate_pass_writes_a_settled_record_bound_to_the_attempt(candidate, monkeypatch):  # noqa: F811
    ctx = candidate

    def reviewer(_ctx, message, **kw):
        ctx._last_triad_raw_results = _panel()
        ctx._last_review_structured = _structured(_panel())
        ctx._last_review_slot_executions = _ran(_panel())  # the substrate stashes the wave's own rows
        return None, _responded(), "", []

    _wire(ctx, monkeypatch, reviewer)
    result = _cycle(ctx)
    assert result["status"] == "reviewed" and _record_id(result)  # even a PASS returns to the author before Git
    record = rl.load_record(rl.ledger_root(ctx), _record_id(result))
    assert record["verdict"]["aggregate"] == "PASS" and record["state"] == "settled" and record["surface"] == "commit_gate"
    assert record["subject"]["tree_sha"] == result["pre_fingerprint"]["binding"]["tree_sha"]
    assert record["subject"]["diff_sha"] == result["pre_fingerprint"]["binding"]["diff_sha256"]
    assert record["fingerprints"]["binding"] == result["pre_fingerprint"]["fingerprint"]
    assert record["enforcement"] == "advisory" and not record.get("enforcement_blocks")
    assert record["panel"]["seats"] == 3 and record["panel"]["distinct_models"] == 3
    assert record["review_wave_id"] and record["task_id"] == ctx.task_id
    refs = [ref for row in record["rows"] for ref in row["source_refs"] if ref["role"] == "prompt"]
    assert {rl.read_source(rl.ledger_root(ctx), ctx.task_id, ref) for ref in refs} == {b"CHANGE BRIEF", b"TWO-PART BRIEF"}
    assert _attempt_rows(ctx)[-1].review_record_id == _record_id(result)
    assert rl.recent_records(rl.ledger_root(ctx), ctx.task_id, 5)[0]["record_id"] == _record_id(result)


def test_gate_fail_and_quorum_failed_records_follow_the_gate(candidate, monkeypatch):  # noqa: F811
    ctx = candidate
    outcomes = iter(["fail", "quorum"])

    def reviewer(_ctx, message, **kw):
        kind = next(outcomes)
        if kind == "fail":
            rows = _panel()
            finding = {"item": "amount", "verdict": "FAIL", "severity": "critical"}
            rows[1]["answers"] = {"change": _answer("change", "FAIL", [finding])}
            ctx._last_triad_raw_results = rows
            ctx._last_review_critical_findings = [finding]
            ctx._last_review_structured = _structured(rows)
            return "Critical feedback", _responded(), "critical_findings", []
        rows = _panel(status="error")
        rows[1] = _raw("s2", "anthropic/claude-x")
        ctx._last_triad_raw_results = rows
        ctx._last_review_block_reason = "review_quorum"
        ctx._last_review_structured = _structured(rows)
        return "⚠️ REVIEW_BLOCKED: quorum", CouplingOutcome(), "review_quorum", []

    _wire(ctx, monkeypatch, reviewer)
    failed = _cycle(ctx)
    assert failed["status"] == "reviewed" and _record_id(failed)
    record = rl.load_record(rl.ledger_root(ctx), _record_id(failed))
    assert record["verdict"]["aggregate"] == "FAIL" and record["verdict"]["per_question"]["change"] == "FAIL"
    assert record["verdict"]["critical_findings"] == [{"item": "amount", "verdict": "FAIL", "severity": "critical"}]
    assert record["verdict"]["per_row"]["s2"] == "FAIL" and record["verdict"]["per_question"]["coupling"] == "PASS"
    assert _attempt_rows(ctx)[-1].review_record_id == _record_id(failed)

    (ctx.repo_dir / "change.py").write_text("value = 3\n", encoding="utf-8")
    git.run_cmd(["git", "add", "change.py"], cwd=ctx.repo_dir)
    quorum = _cycle(ctx, "Second candidate")
    assert quorum["status"] == "reviewed" and _record_id(quorum) not in ("", _record_id(failed))
    record = rl.load_record(rl.ledger_root(ctx), _record_id(quorum))
    assert record["verdict"]["aggregate"] == "QUORUM_FAILED" and record["verdict"]["quorum"]["parts"]["change"]["responded"] == 1
    assert len(rl.recent_records(rl.ledger_root(ctx), ctx.task_id, 5)) == 2


def test_free_refusal_before_dispatch_is_a_not_dispatched_record(candidate, monkeypatch):  # noqa: F811
    ctx = candidate
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "1")
    calls = []

    def reviewer(_ctx, message, **kw):
        from ouroboros.review_dispatch import invoke_review_paid_stamp
        invoke_review_paid_stamp(ctx._review_paid_stamp)
        calls.append(message)
        rows = _panel()
        finding = {"item": "amount", "verdict": "FAIL", "severity": "critical"}
        rows[1]["answers"] = {"change": _answer("change", "FAIL", [finding])}
        ctx._last_triad_raw_results = rows
        ctx._last_review_critical_findings = [finding]
        ctx._last_review_structured = _structured(rows)
        return "Critical feedback", _responded(), "critical_findings", []

    _wire(ctx, monkeypatch, reviewer)
    first = _cycle(ctx)
    assert first["status"] == "reviewed"
    assert rl.load_record(rl.ledger_root(ctx), _record_id(first))["verdict"]["aggregate"] == "FAIL"
    # the exhausted paid-cycle ceiling replays the next candidate for free
    (ctx.repo_dir / "change.py").write_text("value = 3\n", encoding="utf-8")
    git.run_cmd(["git", "add", "change.py"], cwd=ctx.repo_dir)
    git._reset_commit_review_state(ctx)
    second = _cycle(ctx, "Another candidate")
    assert second["status"] == "reviewed" and len(calls) == 1
    assert _record_id(second) and _record_id(second) != _record_id(first)
    record = rl.load_record(rl.ledger_root(ctx), _record_id(second))
    assert record["verdict"]["aggregate"] == "NOT_DISPATCHED" and record["dispatch_refusal"]["kind"] == "review_cycles_exhausted"
    assert record["rows"] == [] and record["cost"] == {"usd": 0.0, "unknown": False}
    assert _attempt_rows(ctx)[-1].review_record_id == _record_id(second)
    assert _attempt_rows(ctx)[-1].status == "reviewed"  # the replay returned to the author, nothing refused


def test_a_failed_ledger_write_says_the_record_update_is_not_confirmed(candidate, monkeypatch):  # noqa: F811
    """#6668 defect 9: the ledger cannot be written while the answers can — the finished review's answer
    must say the update of the record is not confirmed, so no stale record stands beside it as this call's."""
    ctx = candidate
    _advisory_push_setup(ctx, monkeypatch)

    def reviewer(_ctx, message, **kw):
        ctx._last_triad_raw_results = _panel()
        ctx._last_review_structured = _structured(_panel())
        return None, _responded(), "", []

    _wire(ctx, monkeypatch, reviewer)

    def broken_write(*_args, **_kwargs):
        raise OSError("the ledger folder is read-only")

    monkeypatch.setattr(rl, "write_record", broken_write)
    result = _commit_reviewed(ctx, "Fix amount", skip_advisory_review=True)
    assert "TOOL_ARG_ERROR" not in result, result  # the ledger failure never changes the gate's decision
    assert "the update of the record is not confirmed" in result, result  # the answer says so, never only the log


def test_w2_the_real_cycle_on_an_unmarked_catalog_reviews_on_the_main_seat_alone(candidate, monkeypatch):  # noqa: F811
    """V17, owner decision B: one real ``_run_reviewed_stage_cycle``
    over a catalog with no row marked Reviewer — only the paid fan-out is answered here and the
    tests preflight skipped — reviews on ONE seat, the Main model alone: the fan-out is asked
    for Main's model only, the ledger record's one row is seat ``main`` asked both parts, it is
    a dispatched wave (no dispatch refusal, never the retired ``pool_empty``), and the gate
    records the single reviewer's lost diversity."""
    from ouroboros.tools import review as review_mod
    from ouroboros.tools.scope_review_contract import SCOPE_REQUIRED_ITEMS
    from tests.review_pool_rosters import FACTORY_MODELS, pool_roster, pool_seat, set_review_pool

    ctx = candidate
    monkeypatch.setenv("OUROBOROS_MODEL", "openai/main-model")
    set_review_pool(monkeypatch, pool_roster(pool_seat("helper", FACTORY_MODELS[0], marked=False)))
    git._reset_commit_review_state(ctx)
    monkeypatch.setattr(git, "_run_review_preflight_tests", lambda *a, **kw: None)
    coupling = [{"item": item, "verdict": "PASS", "severity": "advisory", "reason": "checked the consumers; clean"}
                for item in sorted(SCOPE_REQUIRED_ITEMS)]
    seated = []

    def fan_out(*_args, **kwargs):
        seated.append(list(kwargs.get("models") or []))
        return json.dumps({"results": [{
            "model": "openai/main-model", "slot_id": "main", "verdict": "PASS",
            "text": json.dumps({"change": [], "change_clean": True, "coupling": coupling}),
            "tokens_in": 0, "tokens_out": 0, "cost_estimate": 0.0}]})

    monkeypatch.setattr(review_mod, "_handle_multi_model_review", fan_out)
    result = _cycle(ctx)

    assert seated == [["openai/main-model"]], "the Main seat is the one reviewer"
    assert getattr(ctx, "_last_review_block_reason", "") != "pool_empty"
    assert "single_reviewer_no_diversity" in ctx._review_degraded_reasons
    row = _attempt_rows(ctx)[-1]
    record = rl.load_record(rl.ledger_root(ctx), row.review_record_id)
    assert [(seat["seat_id"], list(seat["parts"])) for seat in record["rows"]] == [("main", list(BOTH))]
    assert record["panel"]["seats"] == 1 and not record.get("dispatch_refusal")
    assert record["verdict"]["aggregate"] != "NOT_DISPATCHED", (result, record["verdict"])


def _advisory_push_setup(ctx, monkeypatch):
    """The pro commit surface of ``test_commit_finish_requires_received_outcome``."""
    from ouroboros.mutation_attribution import capture_mutation_baseline
    from ouroboros.task_results import write_task_result
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "pro")
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "unlimited")
    ctx.branch_dev = git.run_cmd(["git", "branch", "--show-current"], cwd=ctx.repo_dir).strip()
    git.run_cmd(["git", "reset", "--hard", "HEAD"], cwd=ctx.repo_dir)
    (ctx.repo_dir / "VERSION").write_text("1.0.0\n", encoding="utf-8")
    git.run_cmd(["git", "add", "VERSION"], cwd=ctx.repo_dir)
    git.run_cmd(["git", "commit", "-m", "fixture version"], cwd=ctx.repo_dir)
    write_task_result(ctx.drive_root, ctx.task_id, "running")
    capture_mutation_baseline(ctx.drive_root, ctx.task_id, [{"surface_type": "system_repo", "host_root": str(ctx.repo_dir)}])
    (ctx.repo_dir / "change.py").write_text("value = 2\n", encoding="utf-8")
    monkeypatch.setattr(git, "_post_commit_result", lambda *_a, **_kw: None)
    monkeypatch.setattr(git, "_auto_push", lambda *_a, **_kw: "")


def test_pending_custody_record_settles_in_place_on_the_exact_retry(candidate, monkeypatch):  # noqa: F811
    ctx = candidate
    _advisory_push_setup(ctx, monkeypatch)
    calls = []

    def reviewer(_ctx, message, **kw):
        from ouroboros.review_custody import prepare_frozen_review_reconciliation
        from ouroboros.review_dispatch import invoke_review_paid_stamp
        if ctx._review_reconcile_only:  # what the real dispatcher does first on an exact retry
            prepare_frozen_review_reconciliation(ctx, ctx._pending_review_attempt)
        invoke_review_paid_stamp(ctx._review_paid_stamp)
        calls.append(message)
        if len(calls) == 1:
            rows = [_raw("critic", "openai/gpt-5", "pending", parts=BOTH, operation_state="in_flight",
                         operation_id="pending-critic", late_result_pending=True)]
            ctx._last_triad_raw_results = rows
            ctx._last_review_structured = _structured(rows)
            return "All reviewers still running.", CouplingOutcome(status="pending"), "infra_failure", []
        rows = [_raw("critic", "openai/gpt-5", parts=BOTH, operation_id="pending-critic")]
        ctx._last_triad_raw_results = rows
        ctx._last_review_structured = _structured(rows)
        return None, _responded(), "", []

    _wire(ctx, monkeypatch, reviewer)
    first = _commit_reviewed(ctx, "Fix amount", skip_advisory_review=True)
    reference = json.loads(first.split("\n", 1)[1])["review_reference"]
    record_id = reference["review_record_id"]
    assert record_id and _attempt_rows(ctx)[-1].late_result_pending
    pending = rl.load_record(rl.ledger_root(ctx), record_id)
    assert pending["state"] == "pending" and pending["revision"] == 1 and pending["verdict"]["aggregate"] == "NOT_PERFORMED"
    second = _commit_reviewed(ctx, "Fix amount", skip_advisory_review=True)  # exact retry reconciles the same attempt
    assert len(calls) == 2, second
    settled = rl.load_record(rl.ledger_root(ctx), record_id)
    assert settled["state"] == "settled" and settled["revision"] == 2 and settled["verdict"]["aggregate"] == "PASS", second
    assert record_id in second, "the returned outcome names the record it settled"
    assert [r["record_id"] for r in rl.recent_records(rl.ledger_root(ctx), ctx.task_id, 5)] == [record_id]
    assert rl.recent_records(rl.ledger_root(ctx), ctx.task_id, 5)[0]["revision"] == 2


def _rules(version):
    return {"checklist_hash": f"rules-{version}", "rules_source": {"path": "docs/CHECKLISTS.md", "sha": f"blob-{version}"}}


def _pending_then_settled_reviewer(ctx, calls, *, brief_texts_on_settle):
    """A one-seat wave whose first attempt leaves custody open and whose exact retry
    settles it — with the rules and the assembled brief changed in between."""
    from ouroboros.tools import review_checklist

    def reviewer(_ctx, message, **kw):
        from ouroboros.review_custody import prepare_frozen_review_reconciliation
        from ouroboros.review_dispatch import invoke_review_paid_stamp
        if ctx._review_reconcile_only:
            prepare_frozen_review_reconciliation(ctx, ctx._pending_review_attempt)
        invoke_review_paid_stamp(ctx._review_paid_stamp)
        calls.append(message)
        if len(calls) == 1:
            review_checklist.checklist_fingerprint = lambda layer, checklist_path=None: _rules("v1")
            rows = [_raw("critic", "openai/gpt-5", "pending", parts=BOTH, operation_state="in_flight",
                         operation_id="pending-critic", late_result_pending=True, raw_text="")]
            ctx._last_triad_raw_results = rows
            ctx._last_review_structured = _structured(rows)
            return "All reviewers still running.", CouplingOutcome(status="pending"), "infra_failure", []
        # The install moved on between dispatch and settle: new rules, a re-assembled brief.
        review_checklist.checklist_fingerprint = lambda layer, checklist_path=None: _rules("v2")
        rows = [_raw("critic", "openai/gpt-5", parts=BOTH, operation_id="pending-critic", raw_text="late two-part answer")]
        ctx._last_triad_raw_results = rows
        ctx._last_review_structured = {**_structured(rows), "brief_texts": dict(brief_texts_on_settle)}
        return None, _responded(), "", []

    return reviewer


def test_settling_a_pending_record_keeps_the_dispatching_attempts_provenance(candidate, monkeypatch):  # noqa: F811
    """V6-03: the rules and brief recorded on a pending record are the ones the seats
    were given at dispatch. When the exact retry settles the record after the install
    changed its checklist and re-assembled the brief, the record keeps the dispatched
    subject/brief/checklist/rules_source/prompt refs/fingerprints and takes from the
    settling attempt only the answers, verdict, cost and state."""
    from ouroboros.tools import review_checklist

    ctx = candidate
    _advisory_push_setup(ctx, monkeypatch)
    monkeypatch.setattr(review_checklist, "checklist_fingerprint", review_checklist.checklist_fingerprint)
    calls = []
    _wire(ctx, monkeypatch, _pending_then_settled_reviewer(ctx, calls, brief_texts_on_settle={"sha-both": "RE-ASSEMBLED BRIEF"}))
    first = _commit_reviewed(ctx, "Fix amount", skip_advisory_review=True)
    record_id = json.loads(first.split("\n", 1)[1])["review_reference"]["review_record_id"]
    pending = rl.load_record(rl.ledger_root(ctx), record_id)
    assert pending["state"] == "pending" and pending["brief"]["checklist"]["checklist_hash"] == "rules-v1"
    assert pending["rows"][0]["answers"]["coupling"]["status"] == "pending"
    second = _commit_reviewed(ctx, "Fix amount", skip_advisory_review=True)
    assert len(calls) == 2, second
    settled = rl.load_record(rl.ledger_root(ctx), record_id)
    assert settled["state"] == "settled" and settled["revision"] == 2 and settled["verdict"]["aggregate"] == "PASS"
    # Provenance: the dispatching attempt's.
    assert settled["brief"] == pending["brief"] and settled["brief"]["checklist"]["checklist_hash"] == "rules-v1"
    assert settled["brief"]["checklist"]["rules_source"]["sha"] == "blob-v1"
    assert settled["subject"] == pending["subject"] and settled["fingerprints"] == pending["fingerprints"]
    assert settled["panel"] == pending["panel"] and settled["review_wave_id"] == pending["review_wave_id"]
    row, was = settled["rows"][0], pending["rows"][0]
    assert row["requested"] == was["requested"] and row["brief_sha"] == was["brief_sha"] and row["parts"] == was["parts"]
    prompts = [ref for ref in row["source_refs"] if ref["role"] == "prompt"]
    assert prompts == [ref for ref in was["source_refs"] if ref["role"] == "prompt"]
    assert {rl.read_source(rl.ledger_root(ctx), ctx.task_id, ref) for ref in prompts} == {b"TWO-PART BRIEF"}
    # The late answers: this attempt's.
    assert row["status"] == "responded" and row["answers"]["coupling"]["status"] == "responded"
    assert row["usd"] == 0.01 and settled["cost"] == {"usd": 0.01, "unknown": False}
    responses = [ref for ref in row["source_refs"] if ref["role"] == "response"]
    assert {rl.read_source(rl.ledger_root(ctx), ctx.task_id, ref) for ref in responses} == {b"late two-part answer"}


def test_a_rejoined_wave_without_a_prior_record_has_unknown_provenance(candidate, monkeypatch):  # noqa: F811
    """V6-03: an attempt that rejoins open custody whose dispatching attempt left no
    ledger record (a wave started before the ledger) cannot claim the current rules or
    this attempt's re-assembled brief for answers given under others: the new record
    says ``unknown`` in the checklist's own vocabulary, names no prompt and offers no
    reuse key."""
    from ouroboros.review_state import make_repo_key, update_state
    from ouroboros.tools import review_checklist

    ctx = candidate
    _advisory_push_setup(ctx, monkeypatch)
    monkeypatch.setattr(review_checklist, "checklist_fingerprint", review_checklist.checklist_fingerprint)
    calls = []
    _wire(ctx, monkeypatch, _pending_then_settled_reviewer(ctx, calls, brief_texts_on_settle=dict(BRIEFS)))
    first = _commit_reviewed(ctx, "Fix amount", skip_advisory_review=True)
    record_id = json.loads(first.split("\n", 1)[1])["review_reference"]["review_record_id"]
    # The dispatching attempt predates the ledger: no record is bound to it.
    rl.record_path(rl.ledger_root(ctx), record_id).unlink()

    def _unbind(state):
        for row in state.attempts:
            if row.repo_key == make_repo_key(pathlib.Path(ctx.repo_dir)) and row.tool_name == "commit_reviewed":
                row.review_record_id = ""
    update_state(pathlib.Path(ctx.drive_root), _unbind)
    second = _commit_reviewed(ctx, "Fix amount", skip_advisory_review=True)
    assert len(calls) == 2, second
    settled_id = _attempt_rows(ctx)[-1].review_record_id
    assert settled_id and settled_id != record_id
    record = rl.load_record(rl.ledger_root(ctx), settled_id)
    assert record["state"] == "settled" and record["verdict"]["aggregate"] == "PASS" and record["revision"] == 1
    assert record["brief"]["checklist"] == {"layer": "core", "body_fact": "unknown", "how": "unknown", "checklist_hash": "",
                                            "rules_source": {"path": "", "sha": ""}}
    assert record["fingerprints"]["reuse_key"] == "" and record["rows"][0]["brief_sha"] == ""
    assert [ref["role"] for ref in record["rows"][0]["source_refs"]] == ["response"]
    assert record["rows"][0]["answers"]["coupling"]["status"] == "responded"


def test_settle_pending_payload_takes_only_the_answers_from_the_settling_attempt(tmp_path):
    pending_rows = [_raw("s1", "openai/gpt-5", "pending", parts=BOTH, operation_state="in_flight", late_result_pending=True)]
    prior = rl.build_commit_gate_record(_facts(pending_rows, rows=[_plan("s1", "openai/gpt-5", parts=BOTH)], goal="dispatched goal"),
                                        drive_root=tmp_path).to_dict()
    assert prior["state"] == "pending" and prior["rows"][0]["observed_model"] == "unknown"
    late = [_raw("s1", "openai/gpt-5", parts=BOTH, cost_usd=0.5)]
    fresh = rl.build_commit_gate_record(_facts(late, rows=[_plan("s1", "openai/gpt-5", parts=BOTH, brief_sha="sha-new")],
                                               goal="re-assembled goal", slot_executions=_ran(late)),
                                        record_id=prior["record_id"], drive_root=tmp_path).to_dict()
    settled = rl.settle_pending_payload(prior, fresh)
    assert settled["brief"] == prior["brief"] and settled["brief"]["goal"] == "dispatched goal"
    assert settled["fingerprints"] == prior["fingerprints"] and settled["subject"] == prior["subject"]
    assert settled["state"] == "settled" and settled["verdict"]["aggregate"] == "PASS" and settled["cost"]["usd"] == 0.5
    row = settled["rows"][0]
    assert row["brief_sha"] == "sha-both" and row["requested"] == prior["rows"][0]["requested"]
    assert row["status"] == "responded" and row["usd"] == 0.5 and row["observed_model"] == "openai/gpt-5"
    assert [ref["role"] for ref in row["source_refs"]] == ["prompt", "response"]
    assert rl.read_source(tmp_path, "task-1", row["source_refs"][0]) == b"TWO-PART BRIEF"


def test_author_continuation_notes_its_decision_on_the_answered_record(candidate, monkeypatch):  # noqa: F811
    ctx = candidate
    _advisory_push_setup(ctx, monkeypatch)
    calls = []

    def reviewer(_ctx, message, **kw):
        from ouroboros.review_dispatch import invoke_review_paid_stamp
        invoke_review_paid_stamp(ctx._review_paid_stamp)
        calls.append(message)
        rows = _panel()
        finding = {"item": "amount", "verdict": "FAIL", "severity": "critical"}
        rows[1]["answers"] = {"change": _answer("change", "FAIL", [finding])}
        ctx._last_triad_raw_results = rows
        ctx._last_review_critical_findings = [finding]
        ctx._last_review_structured = _structured(rows)
        return "Critical feedback", _responded(), "critical_findings", []

    _wire(ctx, monkeypatch, reviewer)
    first = _commit_reviewed(ctx, "Fix amount", skip_advisory_review=True)
    reference = json.loads(first.split("\n", 1)[1])["review_reference"]
    assert reference["review_record_id"]
    second = _commit_reviewed(ctx, "Fix amount", review_reference=reference,
                                   author_disposition={"disposition": "accepted", "rationale": "Known tradeoff."})
    assert len(calls) == 1 and f"review_record_id: {reference['review_record_id']}" in second
    record = rl.load_record(rl.ledger_root(ctx), reference["review_record_id"])
    assert record["revision"] == 3 and record["verdict"]["aggregate"] == "FAIL"
    assert record["author_decision"]["disposition"] == "accepted" and record["author_decision"]["rationale"] == "Known tradeoff."
    assert record["author_decision"]["landing"]["landed"] is True
    assert "evidence_at_decision" not in record["author_decision"]
    assert "review_replaced_by_subagents" not in record["author_decision"]
    assert len(rl.recent_records(rl.ledger_root(ctx), ctx.task_id, 5)) == 1, "author continuation buys no record"
    assert _attempt_rows(ctx)[-1].status == "succeeded" and _attempt_rows(ctx)[-1].review_record_id == reference["review_record_id"]


# --- reviewer slot execution rows carry the record id ------------------------


def test_slot_executions_carry_and_bind_the_record_id(tmp_path, monkeypatch):
    from ouroboros import reviewer_slot_config as cfg
    monkeypatch.setattr(cfg, "_last_execution_path", lambda: tmp_path / "last.json")
    slot = SimpleNamespace(slot_id="s1", model="openai/gpt-5", route=SimpleNamespace(value="api_chat"), effort="high",
                           session_target="", session_profile="", subagent_id="", processing_preference="", declared_effort="")
    actor = SimpleNamespace(slot_id="s1", status="responded", usage={}, operation_state="settled")
    import ouroboros.utils as utils_mod
    stamps = iter(f"2026-10-07T00:00:0{i}+00:00" for i in range(1, 9))
    monkeypatch.setattr(utils_mod, "utc_now_iso", lambda: next(stamps))
    rows = cfg.record_reviewer_slot_executions("commit_gate", [actor], {"s1": slot})
    assert set(rows) == {"s1"} and rows["s1"]["surface"] == "commit_gate" and "review_record_id" not in rows["s1"]
    assert "review_record_id" not in cfg.reviewer_slot_last_executions()["s1"], "three positional args stay the old shape"
    cfg.record_reviewer_slot_executions("commit_gate", [actor], {"s1": slot}, record_id="rl-1")
    assert cfg.reviewer_slot_last_executions()["s1"]["review_record_id"] == "rl-1"
    mine = cfg.record_reviewer_slot_executions("commit_gate", [actor], {"s1": slot})
    cfg.bind_reviewer_slot_record_id({**mine, "missing": {"ts": mine["s1"]["ts"]}}, "rl-2")
    assert cfg.reviewer_slot_last_executions()["s1"]["review_record_id"] == "rl-2", "the wave's own row takes its id"
    # Another surface finished the SAME seat after this wave: the projection row is no longer
    # the wave's, so binding with the wave's own rows never labels the foreign run.
    theirs = cfg.record_reviewer_slot_executions("plan_review", [actor], {"s1": slot})
    assert theirs["s1"]["ts"] != mine["s1"]["ts"]
    cfg.bind_reviewer_slot_record_id(mine, "rl-3")
    assert "review_record_id" not in cfg.reviewer_slot_last_executions()["s1"], "a later run of the seat keeps its own identity"
    cfg.bind_reviewer_slot_record_id(theirs, "rl-4")
    assert cfg.reviewer_slot_last_executions()["s1"]["review_record_id"] == "rl-4"
    cfg.bind_reviewer_slot_record_id(theirs, "")
    assert cfg.reviewer_slot_last_executions()["s1"]["review_record_id"] == "rl-4"


def test_explicitly_unsent_api_seat_is_requested_only_in_dated_row_and_card(tmp_path, monkeypatch):
    from ouroboros import reviewer_slot_config as cfg
    from ouroboros.review_execution_projection import review_executions_from_actor_usage
    from ouroboros.review_projection import ledger_record_panel
    from ouroboros.review_substrate import ReviewActorRecord, ReviewSlot

    monkeypatch.setattr(cfg, "_last_execution_path", lambda: tmp_path / "last.json")
    model = "example/requested"
    slot = ReviewSlot("seat", model, effort="high")
    actor = ReviewActorRecord("seat", model, "not_dispatched", operation_state="not_dispatched")
    own = cfg.record_reviewer_slot_executions("commit_gate", [actor], {"seat": slot}, record_id="rl-fixture")
    entry = cfg.public_slot_executions(cfg.reviewer_slot_last_executions())["seat"]
    assert entry["effective"] == {"route": "", "model": ""}
    assert entry["requested"]["model"] == model and entry["review_record_id"] == "rl-fixture"
    raw = _raw("seat", model, "not_dispatched", operation_state=actor.operation_state, cost_usd=None)
    record = rl.build_commit_gate_record(_facts([raw], slot_executions=own)).to_dict()
    [seat] = record["rows"]
    assert seat["requested"]["route"] == "api_chat"
    assert seat["requested"]["model"] == model
    assert (seat["effective"]["route"], seat["effective"]["model"]) == ("", "")
    [card] = ledger_record_panel(record)["actors"]
    assert (card["requested_model"], card["observed_model"], card["executions"]) == (model, "", [])
    legacy = {"usage": {"resolved_model": model}}
    assert review_executions_from_actor_usage([legacy]) == [{"kind": "api", "model": model}]
    assert review_executions_from_actor_usage([{**legacy, "operation_state": actor.operation_state}]) == []


def test_an_api_answer_is_observed_only_as_the_model_its_reply_names(tmp_path, monkeypatch):
    """The normalized reply keeps the request target it is priced under (``resolved_model``) and names what answered
    only in its own outer ``model``: a reply naming none leaves the seat unknown on the record and the card, one
    naming another model is observed as that model, and the request stays the request."""
    from ouroboros import reviewer_slot_config as cfg
    from ouroboros.llm import LLMClient
    from ouroboros.review_execution_projection import api_reply_model
    from ouroboros.review_projection import ledger_record_panel

    monkeypatch.setattr(cfg, "_last_execution_path", lambda: tmp_path / "last.json")
    label = "openai/gpt-6.1-terra"
    slot = SimpleNamespace(slot_id="s1", model=label, route=SimpleNamespace(value="api_chat"), effort="high",
                           session_target="", session_profile="", subagent_id="", processing_preference="", declared_effort="")

    def seat(outer_model):
        reply = {"id": "reply", "model": outer_model, "choices": [{"message": {"content": "[]"}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0}}
        _message, usage = object.__new__(LLMClient)._normalize_remote_response(
            reply, {"provider": "openai", "usage_model": label, "resolved_model": "gpt-6.1-terra"}, skip_cost_fetch=True)
        assert usage["resolved_model"] == label, "the accounting target is the request's, whatever the reply names"
        actor = SimpleNamespace(slot_id="s1", status="responded", usage=usage, operation_state="settled")
        own = cfg.record_reviewer_slot_executions("commit_gate", [actor], {"s1": slot})
        assert own["s1"]["requested"]["model"] == label
        record = rl.build_commit_gate_record(_facts([_raw("s1", label, usage=usage)], slot_executions=own)).to_dict()
        return own["s1"]["effective"], record

    effective, record = seat(None)
    [row] = record["rows"]
    assert effective["model"] == "" and row["observed_model"] == "unknown" and row["requested"]["model"] == label
    assert (record["panel"]["distinct_models"], record["panel"]["observed_unknown_seats"]) == (0, 1)
    panel = ledger_record_panel(record)
    assert panel["panel_answers"] == {"counted_answers": 1, "adviser_answers": 0, "known_answer_models": 0,
                                      "unknown_answer_models": 1}
    [card] = panel["actors"]
    assert (card["observed_model"], card["requested_model"], card["provider"]) == ("", label, "openai")

    effective, record = seat("gpt-6.1-terra-2026-11-20")
    [row] = record["rows"]
    assert effective["model"] == row["observed_model"] == "gpt-6.1-terra-2026-11-20" and row["requested"]["model"] == label
    assert ledger_record_panel(record)["panel_answers"]["known_answer_models"] == 1

    # A Claudexor model operation names what served it in its terminal record, or nothing. A provider usage
    # extension shaped like that record never counts, a stated name (even none) is the whole fact, and a native
    # episode saved before episodes stated their answer's name names none: its last round need not have answered.
    operation = {"provider": "claudexor", "resolved_model": "claudexor::codex=gpt-6.2-sol"}
    assert api_reply_model({**operation, "claudexor": {"route": {"source": "codex", "model": "gpt-6.2-sol"}}}) == "gpt-6.2-sol"
    assert api_reply_model({**operation, "claudexor": {"route": {"source": "codex", "model": None}}}) == ""
    assert api_reply_model({"provider": "openai", "resolved_model": label, "claudexor": {"route": {"model": "spoof"}}}) == ""
    assert api_reply_model({**operation, "reported_model": "", "claudexor": {"route": {"model": "another-round"}}}) == ""
    assert api_reply_model({**operation, "delivery": "native_tool_rounds", "claudexor": {"route": {"model": "last-round"}}}) == ""


def test_a_passed_critical_item_is_a_clean_answer_and_only_a_failed_one_is_a_finding():
    """A record WITHOUT an ``answers`` block (an older packet record) speaks through its
    ``parsed_items``: the legacy join reads them the way the gate does."""
    clean = [_raw(f"s{i}", m, answers=None, parsed_items=[{"item": "bible_compliance", "verdict": "PASS", "severity": "critical"}])
             for i, m in enumerate(("openai/gpt-5", "anthropic/claude-x", "google/gemini"), 1)]
    critic = _raw("critic", "openai/gpt-5", parts=BOTH)
    record = rl.build_commit_gate_record(_facts([*clean, critic]))
    change_rows = [row for row in record.rows if row["parts"] == ["change"]]
    assert [row["critical_count"] for row in change_rows] == [0, 0, 0]
    assert [rl.row_verdict(row) for row in change_rows] == ["PASS"] * 3 and record.verdict["aggregate"] == "PASS"
    failing = [_raw("s1", "openai/gpt-5", answers=None,
                    parsed_items=[{"item": "secrets_check", "verdict": "FAIL", "severity": "critical"}]), *clean[1:], critic]
    record = rl.build_commit_gate_record(_facts(failing))
    assert record.rows[0]["critical_count"] == 1 and rl.row_verdict(record.rows[0]) == "FAIL"
    assert record.verdict["aggregate"] == "FAIL"


def test_ledger_facts_take_this_waves_own_execution_rows_never_the_shared_projection(candidate, monkeypatch):  # noqa: F811
    from ouroboros import reviewer_slot_config as cfg
    from ouroboros.tools import commit_gate

    ctx = candidate
    git._reset_commit_review_state(ctx)
    assert ctx._last_review_slot_executions == {}
    monkeypatch.setattr(cfg, "_last_execution_path", lambda: ctx.drive_root / "last.json")
    slot = SimpleNamespace(slot_id="s1", model="openai/gpt-5", route=SimpleNamespace(value="api_chat"), effort="high",
                           session_target="", session_profile="", subagent_id="", processing_preference="", declared_effort="")
    cfg.record_reviewer_slot_executions("plan_review", [SimpleNamespace(slot_id="s1", status="responded", usage={},
                                                                         operation_state="settled")], {"s1": slot})
    mine = {"s1": {"ts": "2026-10-07T00:00:01+00:00", "surface": "commit_gate", "effective": {"model": "openai/gpt-5"}}}
    ctx._last_review_slot_executions = dict(mine)
    facts = commit_gate._review_ledger_facts(ctx, "msg", goal="", scope="", pre_fingerprint={},
                                             blocked=False, block_reason="", combined_findings=None,
                                             dispatch_refusal=None, pending=False)
    assert facts["slot_executions"] == mine, "another surface's row for the same seat is not this wave's fact"


def test_a_framed_commit_wave_is_recorded_as_its_own_round_and_a_frameless_record_is_unchanged(candidate, tmp_path):  # noqa: F811
    """The commit surface's own facts through the record builder: the author's frames enter the recorded reuse
    identity and the brief names them; a record without frames is, byte for byte, the record of facts that never
    carried the key."""
    from ouroboros.review_frames import frames_digest, freeze_frames_manifest
    from ouroboros.tools import commit_gate
    from tests.test_commit_review_task_evidence import _frames_manifest

    ctx = candidate
    git._reset_commit_review_state(ctx)
    exhibit = freeze_frames_manifest(_frames_manifest(tmp_path / "shots"), data_root=ctx.drive_root, task_id="t-frames")

    def facts_of(frames):
        ctx._commit_review_frames = frames
        return commit_gate._review_ledger_facts(ctx, "msg", goal="g", scope="s", pre_fingerprint={}, blocked=False,
                                                block_reason="", combined_findings=None, dispatch_refusal=None, pending=False)

    def emitted(facts):
        return json.dumps({**rl.build_commit_gate_record(facts, record_id="one").to_dict(), "ts": ""})
    plain_facts = facts_of({})
    plain, framed = json.loads(emitted(plain_facts)), json.loads(emitted(facts_of(exhibit)))
    assert framed["brief"]["frames"] == frames_digest(exhibit) and "frames" not in plain["brief"]
    assert framed["fingerprints"]["reuse_key"] != plain["fingerprints"]["reuse_key"]
    same = {"brief": plain["brief"], "fingerprints": plain["fingerprints"], "review_wave_id": plain["review_wave_id"]}
    assert {**framed, **same} == plain  # nothing else of the record differs (each call names its own wave id)
    assert emitted(plain_facts) == emitted({key: value for key, value in plain_facts.items() if key != "frames"})


def test_tests_fact_is_passed_only_for_a_candidate_bound_proof(candidate, monkeypatch):  # noqa: F711,F811
    from ouroboros import commit_admission
    from ouroboros.tools import commit_gate

    ctx = candidate
    git._reset_commit_review_state(ctx)
    facts = lambda: commit_gate._review_ledger_facts(  # noqa: E731
        ctx, "msg", goal="", scope="", pre_fingerprint={}, blocked=False, block_reason="",
        combined_findings=None, dispatch_refusal=None, pending=False)["tests"]
    assert facts() == {"policy": "NOT_RUN", "result": "unknown"}
    ctx._preflight_tests_passed = True  # the runner's flag from an EARLIER candidate survives in the process
    ctx._preflight_test_proof = None
    assert facts() == {"policy": "NOT_RUN", "result": "unknown", "reason": "tests_proof_not_for_this_candidate"}
    monkeypatch.setattr(commit_admission, "preflight_test_proof_matches", lambda ctx, repo, **_: True)
    assert facts() == {"policy": "run", "result": "passed", "proof": "candidate_bound"}
    ctx._preflight_tests_passed = False
    assert facts() == {"policy": "NOT_RUN", "result": "unknown"}


def test_the_public_commit_outcome_names_the_record_when_the_review_finds_a_problem(candidate, monkeypatch):  # noqa: F811
    ctx = candidate

    def reviewer(_ctx, message, **kw):
        rows = _panel()
        finding = {"item": "amount", "verdict": "FAIL", "severity": "critical"}
        rows[1]["answers"] = {"change": _answer("change", "FAIL", [finding])}
        ctx._last_triad_raw_results = rows
        ctx._last_review_critical_findings = [finding]
        ctx._last_review_structured = _structured(rows)
        return "Critical feedback", _responded(), "critical_findings", []

    _wire(ctx, monkeypatch, reviewer)
    import subprocess
    subprocess.run(["git", "checkout", "-q", "-b", ctx.branch_dev], cwd=ctx.repo_dir, check=True, capture_output=True)
    result = _commit_reviewed(ctx, "Review changed candidate", skip_tests=True, skip_advisory_pre_review=True)
    record_id = _attempt_rows(ctx)[-1].review_record_id
    assert record_id and rl.load_record(rl.ledger_root(ctx), record_id)["verdict"]["aggregate"] == "FAIL"
    assert result.startswith("Review outcome returned before commit")
    assert f'"review_record_id": "{record_id}"' in result, "the actor-facing outcome names the record the canon promises"


def test_concurrent_halves_of_one_wave_both_keep_their_execution_rows(tmp_path, monkeypatch):
    """Two seats of one wave record concurrently: both reads may see the same empty stash, so the
    merge must happen under the shared lock. The ctx below holds every reader at a barrier,
    which lets two unsynchronized writers read the same snapshot (one row would be lost)."""
    import threading

    from ouroboros import reviewer_slot_config as cfg
    monkeypatch.setattr(cfg, "_last_execution_path", lambda: tmp_path / "last.json")

    class RacingCtx:
        def __init__(self):
            self._kept, self.barrier = {}, threading.Barrier(2, timeout=1.0)

        @property
        def _last_review_slot_executions(self):
            snapshot = self._kept  # read first, then pause: two unsynchronized readers hold the same snapshot
            try:
                self.barrier.wait()
            except threading.BrokenBarrierError:
                pass
            return snapshot

        @_last_review_slot_executions.setter
        def _last_review_slot_executions(self, value):
            self._kept = value

    def slot(slot_id):
        return SimpleNamespace(slot_id=slot_id, model="openai/gpt-5", route=SimpleNamespace(value="api_chat"), effort="high",
                               session_target="", session_profile="", subagent_id="", processing_preference="",
                               declared_effort="")

    cfg.reviewer_slot_execution_rows("commit_gate", [], {})  # warm the lazy imports so both halves reach the read together
    ctx = RacingCtx()
    halves = [("commit_gate", "seat_1"), ("commit_gate", "seat_2")]
    threads = [threading.Thread(target=cfg.record_reviewer_slot_executions, args=(
        surface, [SimpleNamespace(slot_id=seat, status="responded", usage={}, operation_state="settled")],
        {seat: slot(seat)}), kwargs={"keep_on": ctx}) for surface, seat in halves]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    assert set(ctx._kept) == {"seat_1", "seat_2"}, "both seats of the wave keep their execution rows"


def test_a_post_wave_refusal_still_names_the_record_of_the_completed_wave(candidate, monkeypatch):  # noqa: F811
    from ouroboros.tools import git_review_cycle

    ctx = candidate

    def reviewer(_ctx, message, **kw):
        ctx._last_triad_raw_results = _panel()
        ctx._last_review_structured = _structured(_panel())
        return None, _responded(), "", []

    _wire(ctx, monkeypatch, reviewer)
    # The staged candidate "changes" only once the wave has answered (the reviewer above set its raw
    # results): every earlier revalidation passes, the one after the wave refuses.
    monkeypatch.setattr(git_review_cycle, "_revalidation_outcome", lambda *a, **kw: {
        "status": "blocked", "block_reason": "revalidation_failed", "message": "REVALIDATION FAILED",
    } if ctx._last_triad_raw_results else None)
    import subprocess
    subprocess.run(["git", "checkout", "-q", "-b", ctx.branch_dev], cwd=ctx.repo_dir, check=True, capture_output=True)
    result = _commit_reviewed(ctx, "Review changed candidate", skip_tests=True, skip_advisory_pre_review=True)
    assert result.startswith("REVALIDATION FAILED")
    record_id = result.rsplit("review_record_id: ", 1)[1].strip()
    assert rl.load_record(rl.ledger_root(ctx), record_id)["verdict"]["aggregate"] == "PASS", "the completed wave's record"


def test_a_commit_that_fails_after_a_clean_wave_still_names_its_record(candidate, monkeypatch):  # noqa: F811
    import subprocess

    ctx = candidate

    def reviewer(_ctx, message, **kw):
        ctx._last_triad_raw_results = _panel()
        ctx._last_review_structured = _structured(_panel())
        return None, _responded(), "", []

    _wire(ctx, monkeypatch, reviewer)
    subprocess.run(["git", "checkout", "-q", "-b", ctx.branch_dev], cwd=ctx.repo_dir, check=True, capture_output=True)
    hook = ctx.repo_dir / ".git" / "hooks" / "pre-commit"
    hook.write_text("#!/bin/sh\necho 'rejected by hook' >&2\nexit 1\n", encoding="utf-8")
    hook.chmod(0o755)
    from tests._review_change_fixtures import land_after_review

    result = land_after_review(ctx, "Review changed candidate", commit=_commit_reviewed, skip_tests=True,
                               skip_advisory_pre_review=True)
    assert result.startswith("⚠️ GIT_ERROR (commit)"), result
    record_id = result.rsplit("review_record_id: ", 1)[1].strip()
    assert rl.load_record(rl.ledger_root(ctx), record_id)["verdict"]["aggregate"] == "PASS"
    assert _attempt_rows(ctx)[-1].review_record_id == record_id


def test_naming_the_record_keeps_a_typed_result_paired_with_its_text(tmp_path):
    from ouroboros.tools import commit_gate
    from ouroboros.tools.tool_result import (
        ToolResult, _install_tool_result_sidecar, _publish_tool_result, _published_tool_result,
        _restore_tool_result_sidecar,
    )

    ctx = SimpleNamespace(_current_review_record_id="rl-typed-1", drive_root=tmp_path)  # its record offers no seat
    sentinel = object()
    token = _install_tool_result_sidecar(ctx, sentinel)
    try:
        text = _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text="⚠️ REFUSED"))
        named = commit_gate.name_review_record(ctx, text)
        published = _published_tool_result(ctx, sentinel)
    finally:
        _restore_tool_result_sidecar(token)
    assert named == "⚠️ REFUSED\nreview_record_id: rl-typed-1"
    assert isinstance(published, ToolResult) and published.text == named and published.code == "TOOL_ARG_ERROR", \
        "the registry still pairs the returned text with its typed result"
    assert commit_gate.name_review_record(SimpleNamespace(_current_review_record_id=""), "plain") == "plain"
    assert commit_gate.name_review_record(ctx, named) == named, "a text that already names the record is unchanged"


def test_the_public_handler_accepts_a_reference_without_a_commit_message():
    """A paid reference supplies its original message; a new call still requires one."""
    import inspect

    handler = next(entry.handler for entry in git.get_tools() if entry.name == "commit_reviewed")
    inspect.signature(handler).bind(object(), review_reference={"record_id": "original"})
    inspect.signature(handler).bind(object(), commit_message="m", skip_tests=True)


def _pending_panel_record(tmp_path):
    """A written change record left pending: s1 (retrieving, both parts) answered PASS, the packet seats
    s2 and s3 still in flight."""
    raws = [_raw("s1", "openai/gpt-5", parts=BOTH, raw_text="two-part answer"),
            _raw("s2", "anthropic/claude-x", "pending", operation_state="in_flight", late_result_pending=True),
            _raw("s3", "google/gemini", "pending", operation_state="in_flight", late_result_pending=True)]
    record = rl.build_wave_record(_facts(raws, pending=True), surface="change", drive_root=tmp_path)
    rl.write_record(tmp_path, record)
    return record.to_dict()


def test_a_pending_record_settles_from_its_collected_seats_without_a_reissue(tmp_path):
    """The seats an author stopped waiting for settle the record themselves (owner 17.10, Q3-2): the answers
    land on the seats that were open, the verdict is reduced over the assigned seats, the provenance and the
    already answered seat stay, and the revision rises once."""
    prior = _pending_panel_record(tmp_path)
    assert prior["state"] == "pending" and prior["verdict"]["aggregate"] == "NOT_PERFORMED"
    failing = _raw("s3", "google/gemini", answers={"change": _answer("change", "FAIL", findings=[CRITICAL])})
    settled = rl.settle_from_collected(tmp_path, prior["record_id"], [_raw("s2", "anthropic/claude-x"), failing])
    assert settled["state"] == "settled" and settled["revision"] == prior["revision"] + 1
    assert settled["verdict"]["aggregate"] == "FAIL" and settled["verdict"]["reason"] == "critical_findings"
    assert [f["seat_id"] for f in settled["verdict"]["critical_findings"]] == ["s3"]
    assert settled["brief"] == prior["brief"] and settled["fingerprints"] == prior["fingerprints"]
    assert {row["seat_id"]: row["status"] for row in settled["rows"]} == {"s1": "responded", "s2": "responded",
                                                                        "s3": "responded"}
    assert all("raw_text" not in row for row in settled["rows"]), "an answer is a retained source, never inline"
    assert rl.settle_from_collected(tmp_path, prior["record_id"], [_raw("s2", "x", "error")]) == settled, \
        "a settled record is never re-settled"


def test_a_seat_still_running_keeps_the_record_pending_and_a_lost_one_does_not(tmp_path):
    """Two-sided: a seat whose answer may still come keeps the record pending; a seat whose custody is lost
    (outcome unknown, never re-sent) is a failed seat of a settled record."""
    prior = _pending_panel_record(tmp_path)
    partial = rl.settle_from_collected(tmp_path, prior["record_id"], [_raw("s2", "anthropic/claude-x")])
    assert partial["state"] == "pending" and partial["verdict"]["aggregate"] == "NOT_PERFORMED"
    lost = _raw("s3", "google/gemini", "error", answers=None, raw_text="", operation_state="custody_lost",
                late_result_pending=True, failure_code="review_custody_lost")
    settled = rl.settle_from_collected(tmp_path, prior["record_id"], [lost])
    assert settled["state"] == "settled" and settled["verdict"]["aggregate"] == "PASS", "2 of 3 answered: quorum met"
    seat = {row["seat_id"]: row for row in settled["rows"]}["s3"]
    assert seat["operation_state"] == "custody_lost" and seat["failure_code"] == "review_custody_lost"
    assert not rl.seat_open(seat) and rl.seat_open({"operation_state": "in_flight"})
    # The settled record names its lost seat as never reached; the pending one awaited it, unlisted.
    assert partial["panel"].get("not_reached", []) == []
    assert settled["panel"]["not_reached"] == [{"seat_id": "s3", "cause": "review_custody_lost"}]


# --- single-question waves (a result, a skill) and the declared severity policy ---------------


def test_a_skill_wave_reduces_on_its_one_question_like_a_result_wave():
    """A skill seat answers the ``skill`` part alone: NOT_DISPATCHED → pending → QUORUM_FAILED → FAIL → PASS,
    no coupling step, and its FAIL items are attributed to the ``skill`` part (owner 21.10 1A)."""
    models = ("openai/gpt-5", "anthropic/claude-x", "google/gemini")
    rows = [_raw(f"s{i}", m, parts=("skill",), answers={"skill": _answer("skill")}) for i, m in enumerate(models, 1)]
    passed = rl.build_wave_record(_facts(rows), surface="skill").to_dict()["verdict"]
    assert passed["aggregate"] == "PASS" and passed["per_question"] == {"skill": "PASS"} and passed["reason"] == "pass"
    assert passed["quorum"]["parts"] == {"skill": {"required": 2, "assigned": 3, "responded": 3}}
    assert rl.answer_keys(("skill",)) == ("skill",) and rl.single_question_part(rows) == "skill"

    finding = {"item": "no_repo_mutation", "verdict": "FAIL", "severity": "critical", "reason": "writes the repo"}
    rows[1]["answers"] = {"skill": _answer("skill", "FAIL", [finding])}
    critical_found, advisory_found, extra_found = rl.seat_findings(rows, set())
    assert (len(critical_found), advisory_found, extra_found) == (1, [], [])
    failed = rl.build_wave_record(_facts(rows, blocked=True, block_reason="critical_findings",
                                         critical_findings=critical_found), surface="skill").to_dict()
    assert failed["verdict"]["aggregate"] == "FAIL" and failed["verdict"]["per_row"]["s2"] == "FAIL"
    [critical] = failed["verdict"]["critical_findings"]
    assert (critical["seat_id"], critical["part"], critical["item"]) == ("s2", "skill", "no_repo_mutation")
    assert failed["brief"]["parts"] == ["skill"]

    silent = [_raw(f"s{i}", m, "error", parts=("skill",)) for i, m in enumerate(models, 1)]
    silent[0] = rows[0]
    quorum = rl.build_wave_record(_facts(silent, blocked=True, block_reason="review_quorum"), surface="skill").to_dict()["verdict"]
    assert quorum["aggregate"] == "QUORUM_FAILED" and quorum["per_question"] == {"skill": "unanswered"}, "parity with a change wave: fewer than quorum PASSed is unanswered"

    unanswered = [_raw("s1", "openai/gpt-5", parts=("skill",), answers={"skill": _answer("skill", "", status="unanswered")})]
    none = rl.reduce_verdict(unanswered)
    assert (none["aggregate"], none["reason"]) == ("NOT_PERFORMED", "skill_unanswered")
    assert rl.NOT_PERFORMED_PHRASES["skill_unanswered"]


def test_the_severity_policy_decides_critical_findings_and_the_verdict_follows():
    """``apply_severity_policy``: a named item's rule outranks the seat's word, ``seat`` keeps it, the ``*``
    default covers the rest, and the answer's verdict and count follow the rewritten findings."""
    policy = {"hard": "critical", "soft": "advisory", "own": "seat", "*": "advisory"}
    answer = _answer("skill", "PASS", [
        {"item": "hard", "severity": "advisory"}, {"item": "soft", "severity": "critical"},
        {"item": "own", "severity": ""}, {"item": "invented", "severity": "critical"}])
    applied = rl.apply_severity_policy(answer, policy)
    assert [f["severity"] for f in applied["findings"]] == ["critical", "advisory", "critical", "advisory"]
    assert (applied["verdict"], applied["critical"]) == ("FAIL", 2)
    clean = rl.apply_severity_policy(_answer("skill", "FAIL", [{"item": "soft", "severity": "critical"}]), policy)
    assert (clean["verdict"], clean["critical"]) == ("PASS", 0)
    untouched = _answer("skill", "FAIL", [{"item": "hard", "severity": "advisory"}])
    assert rl.apply_severity_policy(untouched, None) is untouched and rl.apply_severity_policy(untouched, {}) is untouched


def test_a_late_settlement_re_applies_the_records_own_severity_policy(tmp_path):
    """A seat collected after its author left answers under the rule the record was dispatched with (a skill
    wave's checklist), never under the reviewer's own severity word."""
    rows = [_raw("s1", "openai/gpt-5", parts=("skill",), answers={"skill": _answer("skill")}),
            _raw("s2", "anthropic/claude-x", "pending", parts=("skill",), operation_state="in_flight", late_result_pending=True)]
    record = rl.build_wave_record(_facts(rows), surface="skill", drive_root=tmp_path)
    record.brief["checklist"]["severity_policy"] = {"no_repo_mutation": "critical", "*": "advisory"}
    rl.write_record(tmp_path, record)
    late = {"slot_id": "s2", "status": "responded", "model_id": "anthropic/claude-x", "parts": ["skill"],
            "answers": {"skill": {"status": "responded", "verdict": "PASS", "critical": 0, "coverage": "n/a",
                                  "findings": [{"item": "no_repo_mutation", "verdict": "FAIL", "severity": "advisory",
                                                "reason": "commits to the repo"}]}}}
    settled = rl.settle_from_collected(tmp_path, record.record_id, [late])
    assert settled["state"] == "settled" and settled["verdict"]["aggregate"] == "FAIL"
    [critical] = settled["verdict"]["critical_findings"]
    assert (critical["seat_id"], critical["severity"]) == ("s2", "critical")


def test_the_hot_index_names_a_skill_records_skill(tmp_path):
    rows = [_raw("s1", "openai/gpt-5", parts=("skill",), answers={"skill": _answer("skill")})]
    facts = _facts(rows, subject={"root_kind": "skill_payload", "root": "/skills/external/weather", "kind": "skill",
                                  "base": "", "head": "", "tree_sha": "h" * 64, "diff_sha": "d" * 64, "checkout": ""})
    record = rl.build_wave_record(facts, surface="skill", drive_root=tmp_path)
    record.subject["skill"] = "weather"
    rl.write_record(tmp_path, record)
    [row] = rl.recent_records(tmp_path, surface="skill")
    assert row["subject"]["skill"] == "weather" and row["subject"]["kind"] == "skill"
    assert rl.recent_records(tmp_path, surface="commit_gate") == []
