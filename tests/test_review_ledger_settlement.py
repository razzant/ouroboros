"""Every settlement writer merges against the locked current per-seat record."""
import concurrent.futures
import copy
import json
import threading

import pytest

from ouroboros import review_ledger as ledger
from tests.test_review_ledger import _facts, _raw, BOTH


def _record(root):
    raws = [_raw(seat, seat, "in_flight", parts=BOTH, operation_id=seat,
                 operation_state="in_flight", late_result_pending=True) for seat in ("a", "b")]
    return ledger.write_record(root, ledger.build_commit_gate_record(_facts(raws), drive_root=root))


def test_concurrent_collectors_keep_both_answers_cost_and_author_decision(tmp_path, monkeypatch):
    record = _record(tmp_path)
    ledger.note_author_decision(tmp_path, record["record_id"], {"disposition": "deferred", "rationale": "wait"})
    original = ledger.revise_record
    barrier = threading.Barrier(2)

    def after_snapshot(*args, **kwargs):
        barrier.wait(timeout=10)  # both callers read the old pending revision
        return original(*args, **kwargs)
    monkeypatch.setattr(ledger, "revise_record", after_snapshot)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(ledger.settle_from_collected, tmp_path, record["record_id"],
                    [_raw(seat, seat, parts=BOTH, operation_id=seat)]) for seat in ("a", "b")]
        for future in futures:
            future.result()
    settled = ledger.load_record(tmp_path, record["record_id"])
    assert settled["state"] == "settled" and settled["verdict"]["aggregate"] == "PASS"
    assert settled["cost"]["usd"] == .02
    assert settled["author_decision"]["disposition"] == "deferred"
    assert {row["seat_id"] for row in settled["rows"] if row["status"] == "responded"} == {"a", "b"}


def test_stale_writer_cannot_replace_answer_or_provenance(tmp_path):
    original = _record(tmp_path)
    fresh = ledger.settle_from_collected(tmp_path, original["record_id"], [_raw("a", "a", parts=BOTH, operation_id="a")])
    stale = copy.deepcopy(original)
    stale["subject"]["tree_sha"] = "different"
    merged = ledger.revise_record(tmp_path, original["record_id"], lambda now: ledger.settle_pending_payload(now, stale))
    assert merged["rows"][0]["status"] == "responded"
    assert merged["subject"] == fresh["subject"]
    assert merged["rows"][1]["status"] == "in_flight"
    # A genuinely new answer to the still-open seat is accepted.
    settled = ledger.settle_from_collected(tmp_path, original["record_id"], [_raw("b", "b", parts=BOTH, operation_id="b")])
    assert settled["verdict"]["aggregate"] == "PASS"


def test_pending_rejoin_keeps_a_receipt_only_for_the_same_operation(tmp_path):
    raw = _raw("seat", "asked", "pending", parts=BOTH, operation_id="op", operation_state="in_flight", cost_usd=None)
    facts = _facts([raw])
    facts["structured"]["rows"][0]["route"] = "agent_session"
    opened = ledger.write_record(tmp_path, ledger.build_commit_gate_record(facts))
    observed = ledger.settle_from_collected(tmp_path, opened["record_id"], [{**raw, "usage": {
        "delegated_run_id": "run", "delegated_route": "engine", "resolved_model": "served",
        "applied_profile": "observed", "cost": .37, "cost_final": True}}])
    [paid] = observed["rows"]
    assert (paid["cost_kind"], paid["usd"]) == ("measured", .37)

    def rejoin(*, wave=opened["review_wave_id"], **changes):
        [row] = opened["rows"]
        fresh = {**opened, "review_wave_id": wave, "rows": [{**row, "failure_code": "read_deferred", **changes}]}
        return ledger.settle_pending_payload(observed, fresh)["rows"][0]

    updated = rejoin()
    assert (updated["usd"], updated["failure_code"]) == (.37, "read_deferred")
    assert rejoin(operation_id="another") == paid  # another producer cannot take over the operation
    for mismatch in ({"operation_id": ""}, {"wave": "other"}, {"outcome": {"operation_id": "other"}},
                     {"usage_ref": {"delegated_run_id": "other"}}):
        assert rejoin(**mismatch)["usd"] is None
    # A real receipt can establish subscription coverage, or replace the price with an exact zero.
    assert rejoin(effective=paid["effective"])["usd"] is None
    assert rejoin(effective=paid["effective"], usd=0.0, cost_usd=0.0, cost_kind="measured")["usd"] == 0.0
    final = {"status": "responded", "operation_state": "settled", "usage_ref": paid["usage_ref"]}
    assert rejoin(**final)["usd"] is None  # a final price never comes from the pending row
    missing = {"source": "reviewer_slot_last_execution", "route": "agent_session", "profile": "", "model": ""}
    for mismatch in ({"usage_ref": {"delegated_run_id": "other"}}, {"wave": "other"}, {"operation_id": ""}):
        assert rejoin(**{**final, **mismatch}, effective=missing)["effective"] == missing

    # Free collection has the actor's usage and a new price, but no second telemetry receipt.
    late = _raw("seat", "asked", parts=BOTH, operation_id="op", cost_usd=.42, usage={
        "provider": "claudexor", "delegated_run_id": "run", "cost": .42, "cost_final": True})
    [closed] = ledger.settle_from_collected(tmp_path, opened["record_id"], [late])["rows"]
    assert (closed["effective"]["profile"], closed["observed_model"]) == ("observed", "served")
    assert (closed["cost_kind"], closed["usd"], closed["cost_usd"]) == ("measured", .42, .42)


@pytest.mark.parametrize("late_status", ["not_dispatched", "responded"])
def test_collection_keeps_a_pending_seats_preparation_gap_unless_nothing_was_sent(tmp_path, late_status):
    pending = _raw("a", "a", "timeout", parts=BOTH, operation_id="a", operation_state="in_flight",
                   usage={"review_source_delivery": {"service_gap": "scratch_unavailable"}})
    record = ledger.write_record(tmp_path, ledger.build_commit_gate_record(_facts([pending]), drive_root=tmp_path))
    assert record["rows"][0]["service_gap"] == "scratch_unavailable"
    late = _raw("a", "a", late_status, parts=BOTH, operation_id="a",
                operation_state="settled" if late_status == "responded" else "not_dispatched")
    settled = ledger.settle_from_collected(tmp_path, record["record_id"], [late])
    [seat] = settled["rows"]
    assert not ledger.seat_open(seat)
    assert seat.get("service_gap") == ("scratch_unavailable" if late_status == "responded" else None)


@pytest.mark.parametrize(("status", "role", "writer"), [
    ("responded", "response", "collected"),
    ("error", "failure", "pending_payload"),
])
def test_settlement_replaces_current_sources_and_keeps_historical_originals(tmp_path, writer, status, role):
    from ouroboros.review_projection import ledger_record_panel
    from tests.test_task_review_sources import client_for, source_url

    note = "Timeout at dispatch; physical review operation remains in flight."
    raw = _raw("sol", "m", "pending", parts=BOTH, operation_id="op", operation_state="in_flight",
               raw_text=note, failure_code="logical_timeout", reported_cause=note)
    record = ledger.write_record(tmp_path, ledger.build_commit_gate_record(_facts([raw]), drive_root=tmp_path))
    assert not ledger_record_panel(record)["actors"][0]["sources"], "pending note is not a failure or an answer"
    # Also repair a record produced by the old implementation, preserving its immutable URL.
    old = ledger.retain_text_source(tmp_path, "task-1", record_id=record["record_id"], seat_id="sol",
                                    role="failure", part="change,coupling", text=note)
    record = ledger.revise_record(tmp_path, record["record_id"], lambda r: {
        **r, "rows": [{**r["rows"][0], "source_refs": [*r["rows"][0]["source_refs"], old]}]})
    body = "Whole late answer\nEND" if status == "responded" else "Actual terminal refusal\nEND"
    late = _raw("sol", "m", status, parts=BOTH, operation_id="op", operation_state="settled", raw_text=body)
    if writer == "collected":
        settled = ledger.settle_from_collected(tmp_path, record["record_id"], [late])
    else:
        fresh = ledger.build_commit_gate_record(_facts([late]), record_id=record["record_id"], drive_root=tmp_path).to_dict()
        settled = ledger.revise_record(tmp_path, record["record_id"], lambda r: ledger.settle_pending_payload(r, fresh))
    actor = ledger_record_panel(settled)["actors"][0]
    assert len(actor["sources"]) == 1 and actor["sources"][0]["role"] == role
    assert note not in actor["reason"] and actor.get("failure_code") != "logical_timeout"
    assert (settled["verdict"]["aggregate"] == "PASS") == (status == "responded")
    current = next(s for s in settled["rows"][0]["source_refs"] if s["role"] == role)
    assert old in settled["rows"][0]["historical_source_refs"]
    assert ledger.record_sources_resolvable(tmp_path, settled)
    with client_for(tmp_path) as client:
        assert client.get(source_url("task-1", settled, current, role=role)).content == body.encode()
        assert client.get(source_url("task-1", settled, old, role="failure")).content == note.encode()


def test_late_owner_settlement_keeps_the_collected_reply_call_refs(tmp_path):
    """A left wave keeps the reply's call refs but cannot present its partial subtotal as a bill."""
    from ouroboros import review_pause
    from ouroboros.review_projection import ledger_record_panel
    from tests.test_review_seat_outcome import _body

    note = "Timeout at dispatch; physical review operation remains in flight."
    dispatch_call = {"call_id": "dispatch-error", "manifest_ref": {"path": "calls/dispatch-error.json", "sha256": "1" * 64}}
    pending = _raw("sol", "m", "timeout", parts=BOTH, operation_id="op", operation_state="in_flight",
                   raw_text=note, response_ref=dispatch_call)
    record = ledger.write_record(tmp_path, ledger.build_commit_gate_record(_facts([pending]), drive_root=tmp_path))
    [prompt] = [s for s in record["rows"][0]["source_refs"] if s["role"] == "prompt"]
    late_call = {"call_id": "late-reply", "manifest_ref": {"path": "calls/late-reply.json", "sha256": "2" * 64}}
    seat = {"slot_id": "sol", "model": "m", "parts": list(BOTH), "operation_id": "op", "operation_state": "settled",
            "status": "responded", "raw_text": _body(), "prompt_ref": {"call_id": "late-prompt"}, "response_ref": late_call,
            "usage": {"cost": 0.25, "cost_final": False, "cost_partial": True}, "cost_usd": 0.25}
    settled = review_pause._settle_left_record({"drive_root": str(tmp_path), "record_id": record["record_id"]},
                                               [seat], final=True)
    assert settled["state"] == "settled" and settled["verdict"]["aggregate"] == "PASS"
    row = settled["rows"][0]
    assert (row["usd"], row["cost_kind"]) == (None, "unknown") and settled["cost"]["unknown"]
    current = {s["role"]: s for s in row["source_refs"]}
    assert current["prompt"] == prompt and current["response"]["status"] == "retained"
    assert current["observability_response"]["ref"] == late_call
    assert ledger_record_panel(settled)["actors"][0]["response_ref"] == {"call_id": "late-reply", "manifest_sha256": "2" * 64}
    historical = row["historical_source_refs"]
    assert [s["role"] for s in historical if s.get("ref", {}) == dispatch_call] == ["observability_response"]
    assert [s for s in historical if s["role"] == "pending" and s["chars"] == len(note)]


@pytest.mark.parametrize(("surface", "held"), [("change", "settled"), ("commit_gate", "pending")])
def test_additional_pending_does_not_hold_counted_pass(tmp_path, surface, held):
    """#3418 (L): an adviser still open never holds a counted verdict. A change wave's record settles with it and the
    adviser closes later on the settled record; a commit gate's record stays open until its adviser's answer is in."""
    record = _record(tmp_path)
    ledger.revise_record(tmp_path, record["record_id"], lambda row: {
        **row, "surface": surface, "rows": [row["rows"][0], {**row["rows"][1], "additional": True}]})
    settled = ledger.settle_from_collected(tmp_path, record["record_id"], [_raw("a", "a", parts=BOTH, operation_id="a")])
    assert settled["state"] == held and settled["verdict"]["aggregate"] == "PASS", (settled["state"], settled["verdict"])
    assert ledger.seat_open(settled["rows"][1]) and bool(ledger.open_additional_seats(settled)) is (held == "settled")
    closed = ledger.settle_from_collected(tmp_path, record["record_id"], [_raw("b", "b", parts=BOTH, operation_id="b")])
    assert closed["revision"] == settled["revision"] + 1 and not ledger.open_additional_seats(closed)
    assert closed["state"] == "settled" and closed["verdict"]["aggregate"] == "PASS"
    # The same open seat counted in a fresh record keeps the record pending, never PASS.
    other = _record(tmp_path)
    pending = ledger.settle_from_collected(tmp_path, other["record_id"], [_raw("a", "a", parts=BOTH, operation_id="a")])
    assert pending["state"] == "pending" and pending["verdict"]["aggregate"] != "PASS"


@pytest.mark.parametrize("counted", [True, False])
def test_a_settled_commit_gate_record_keeps_its_status_across_the_ordinary_repeat(tmp_path, counted):
    """#5020: a commit gate's record that was written settled — its counted seats closed, an additional reviewer
    still working — keeps that status. The gate's ordinary repeat of the same attempt, empty or carrying the
    reviewer's late answer, leaves the state, the verdict, the quorum and the counted seats as they were: the late
    words arrive there, and no verdict waits for the reviewer."""
    from tests.test_review_ledger import _plan

    adviser = _raw("b", "b", "in_flight", parts=BOTH, operation_id="op-b", operation_state="in_flight",
                    late_result_pending=True)
    raws = [_raw("a", "a", parts=BOTH, operation_id="op-a", operation_state="settled")] * counted + [adviser]
    plans = [_plan("a", "a", parts=BOTH)] * counted + [_plan("b", "b", parts=BOTH, additional=True)]
    facts = _facts(raws, rows=plans)
    expected = ("PASS", "pass") if counted else ("NOT_PERFORMED", "no_counted_reviewers")
    record = ledger.write_record(tmp_path, ledger.build_commit_gate_record(facts, drive_root=tmp_path))
    assert record["state"] == "settled", record["state"]
    assert (record["verdict"]["aggregate"], record["verdict"]["reason"]) == expected
    assert record["verdict"]["quorum"]["assigned"] == int(counted) and ledger.seat_open(record["rows"][-1])

    # The gate's ordinary repeat of the same attempt, with nothing new, does not reopen the record.
    fresh = ledger.build_commit_gate_record(facts, record_id=record["record_id"], drive_root=tmp_path).to_dict()
    again = ledger.revise_record(tmp_path, record["record_id"], lambda r: ledger.settle_pending_payload(r, fresh))
    assert again["state"] == "settled" and (again["verdict"]["aggregate"], again["verdict"]["reason"]) == expected
    assert again["verdict"]["quorum"]["assigned"] == int(counted) and ledger.seat_open(again["rows"][-1])

    # The same repeat carrying the reviewer's late answer fills its words; the status and the verdict stay.
    late = _raw("b", "b", parts=BOTH, operation_id="op-b", operation_state="late_settled")
    late_facts = _facts([*raws[:-1], late], rows=plans)
    payload = ledger.build_commit_gate_record(late_facts, record_id=record["record_id"], drive_root=tmp_path).to_dict()
    closed = ledger.revise_record(tmp_path, record["record_id"], lambda r: ledger.settle_pending_payload(r, payload))
    assert closed["state"] == "settled" and (closed["verdict"]["aggregate"], closed["verdict"]["reason"]) == expected
    assert closed["rows"][-1]["status"] == "responded" and closed["rows"][-1]["answers"]
    assert closed["verdict"]["quorum"]["assigned"] == int(counted)


@pytest.mark.parametrize("operation", ["a", "other-producer"])
def test_collected_answer_must_belong_to_the_recorded_operation(tmp_path, operation):
    record = _record(tmp_path)
    settled = ledger.settle_from_collected(tmp_path, record["record_id"],
                                           [_raw("a", "a", parts=BOTH, operation_id=operation)])
    assert settled["rows"][0]["operation_id"] == "a"
    assert (settled["rows"][0]["status"] == "responded") == (operation == "a")


_RAN = {"resolved_model": "served/model", "provider": "served", "physical_dispatch_observed": True, "ledger_attempt_ids": ["sent"]}


@pytest.mark.parametrize(("usage", "ran"), [
    (_RAN, [{"kind": "native", "model": "served/model"}]),  # it ran and gave no answer: the executor is kept
    ({"physical_attempt_state": "released", "ledger_attempt_ids": ["hold"]}, []),  # a released hold never left the host
    ({"cost": 0.25, "ledger_attempt_ids": ["reserved"]}, []),  # a price or a reservation id alone is not a send
    ({}, []),  # nothing saved about a send: an unconfirmed request, never an executor
    (None, []),
], ids=["ran-without-answer", "released-hold", "priced-reservation", "no-evidence", "no-usage"])
def test_a_late_failure_keeps_the_execution_its_own_operation_proved(tmp_path, usage, ran):
    """Late settlement reads what ran from the collected operation's own usage, and only what that
    usage proves: the verdict, the money and the other seat stay exactly what they were."""
    from ouroboros.review_projection import ledger_record_panel

    record = _record(tmp_path)
    failed = _raw("a", "a", "error", parts=BOTH, operation_id="a", operation_state="settled", cost_usd=0.0,
                  raw_text="", reported_cause="the route answered nothing", **({} if usage is None else {"usage": usage}))
    settled = ledger.settle_from_collected(tmp_path, record["record_id"], [failed])
    seat, other = settled["rows"]
    assert (seat["status"], seat["usd"], seat["reported_cause"]) == ("error", 0.0, "the route answered nothing")
    assert seat["requested"] == record["rows"][0]["requested"] and other == record["rows"][1]
    assert settled["state"] == "pending" and settled["verdict"]["per_row"] == record["verdict"]["per_row"]
    card = ledger_record_panel(settled)["actors"][0]
    assert card["executions"] == ran and card["requested_model"] == "a" and card["model"] == ""
    assert card["reported_cause"] == "the route answered nothing"
    if ran:
        assert (seat["effective"]["model"], seat["effective"]["provider"]) == ("served/model", "served")
        assert (seat["cost_kind"], seat["cost_usd"]) == ("measured", 0.0)
    else:
        assert seat["effective"] == record["rows"][0]["effective"]


def test_a_late_execution_never_borrows_another_waves_projection(tmp_path, monkeypatch):
    """The shared last-execution file may hold a later wave of the same seat: a late settlement never reads it."""
    from ouroboros import reviewer_slot_config as cfg
    from ouroboros.review_projection import ledger_record_panel

    monkeypatch.setattr(cfg, "reviewer_slot_last_executions", lambda: pytest.fail("the shared projection was read"))
    record = _record(tmp_path)
    settled = ledger.settle_from_collected(tmp_path, record["record_id"], [_raw("a", "a", parts=BOTH, operation_id="a", cost_usd=None, usage={
        "delegated_route": "codex", "resolved_model": "gpt-served", "delegated_run_id": "run-a"})])
    seat = settled["rows"][0]
    assert seat["status"] == "responded" and seat["effective"]["route"] == "agent_session:codex"
    assert ledger_record_panel(settled)["actors"][0]["executions"] == [{"kind": "harness", "harness_id": "codex", "model": "gpt-served"}]
    assert seat["cost_kind"] == "subscription" and seat["requested"]["route"] == "api_chat"


def test_findings_merge_by_key_and_a_fresh_gate_block_is_kept(tmp_path):
    original = _record(tmp_path)
    complete = ledger.settle_from_collected(tmp_path, original["record_id"],
                                             [_raw(seat, seat, parts=BOTH) for seat in ("a", "b")])
    original["verdict"]["advisory_findings"] = [{"seat_id": "a", "part": "change", "item": "issue", "obligation_id": "same", "reason": "old"}]
    complete["verdict"].update(reason="gate_block:binding_mismatch", aggregate="NOT_PERFORMED",
        advisory_findings=[{"seat_id": "a", "part": "change", "item": "issue", "obligation_id": "same", "reason": "new"}])
    merged = ledger.settle_pending_payload(original, complete)
    assert len(merged["verdict"]["advisory_findings"]) == 1
    assert merged["verdict"]["reason"] == "gate_block:binding_mismatch"
    complete["verdict"]["reason"] = "pass"
    assert ledger.settle_pending_payload(original, complete)["verdict"]["aggregate"] == "PASS"


@pytest.mark.parametrize("writer", ["collected", "pending_payload"])
def test_distinct_findings_on_one_item_survive_and_identical_replay_deduplicates(tmp_path, writer):
    from tests.test_review_ledger import _answer

    original = _record(tmp_path)
    findings = [{"item": "rollback", "verdict": "FAIL", "severity": "critical", "reason": reason}
                for reason in ("a.py:1 loses state", "b.py:2 loses a different state")]
    raw = _raw("a", "a", parts=BOTH, operation_id="a",
               answers={"change": _answer("change", "FAIL", findings + findings[:1]), "coupling": _answer("coupling")})
    fresh = ledger.build_commit_gate_record(_facts([raw], critical_findings=ledger.seat_findings([raw], set())[0]),
                                             drive_root=tmp_path).to_dict()
    if writer == "collected":
        merge = lambda: ledger.settle_from_collected(tmp_path, original["record_id"], [raw])
    else:
        merge = lambda: ledger.revise_record(tmp_path, original["record_id"],
                                             lambda now: ledger.settle_pending_payload(now, fresh))
    first, replay = merge(), merge()
    assert first["verdict"]["critical_findings"] == replay["verdict"]["critical_findings"]
    assert {f["reason"] for f in replay["verdict"]["critical_findings"]} == {f["reason"] for f in findings}
    assert len(replay["verdict"]["critical_findings"]) == 2


@pytest.mark.parametrize(("lock_failure", "operation"), [
    ("unavailable", "write"),
    ("raises", "revise"),
    ("raises", "collect"),
])
def test_unavailable_lock_writes_nothing_and_normal_lock_recovers(tmp_path, monkeypatch, operation, lock_failure):
    from ouroboros import platform_layer

    original = _record(tmp_path)
    before = {p: p.read_bytes() for p in ledger.ledger_dir(tmp_path).iterdir() if p.is_file()}
    raw = _raw("a", "a", parts=BOTH, operation_id="a")
    if operation == "write":
        mutate = lambda: ledger.write_record(tmp_path, {**original, "revision": 2})
    elif operation == "revise":
        mutate = lambda: ledger.revise_record(tmp_path, original["record_id"], lambda row: {**row, "test_mark": True})
    else:
        mutate = lambda: ledger.settle_from_collected(tmp_path, original["record_id"], [raw])
    def unavailable(*_args, **_kwargs):
        if lock_failure == "raises":
            raise OSError("lock storage unavailable")
        return None
    with monkeypatch.context() as patch:
        patch.setattr(platform_layer, "acquire_exclusive_file_lock", unavailable)
        patch.setattr(ledger, "_write_and_index", lambda *_a: pytest.fail("wrote without acquiring the lock"))
        with pytest.raises(OSError, match="ledger lock unavailable"):
            mutate()
    assert before == {p: p.read_bytes() for p in ledger.ledger_dir(tmp_path).iterdir() if p.is_file()}
    recovered = mutate()
    assert recovered["revision"] == 2
    if operation == "collect":
        assert recovered["rows"][0]["status"] == "responded"


def test_settled_mixed_record_updates_only_matching_open_additional_adviser(tmp_path):
    """On an already-settled mixed record (counted verdict closed, additional adviser still open),
    settle_from_collected updates only that open additional adviser with matching nonempty operation/wave identity,
    leaving counted answers, verdict/both questions, author decision and settled state untouched; adviser-only
    settled records remain unchanged."""
    from tests.test_review_ledger import CRITICAL, _answer, _plan

    raws = [
        _raw("s1", "m1", "responded", parts=BOTH, operation_id="op-s1", operation_state="settled"),
        _raw("s2", "m2", "responded", parts=("change",), operation_id="op-s2", operation_state="settled"),
        _raw("a1", "m3", "pending", parts=BOTH, operation_id="op-a1", operation_state="in_flight", late_result_pending=True),
        _raw("a2", "m4", "pending", parts=("change",), operation_id="op-a2", operation_state="in_flight", late_result_pending=True),
    ]
    plans = [
        _plan("s1", "m1", parts=BOTH), _plan("s2", "m2", parts=("change",)),
        _plan("a1", "m3", parts=BOTH, additional=True), _plan("a2", "m4", parts=("change",), additional=True),
    ]
    built = ledger.build_commit_gate_record(
        _facts(raws, rows=plans, blocked=True, block_reason="binding_mismatch", review_wave_id="wave-1"),
        drive_root=tmp_path,
    )
    record = ledger.write_record(tmp_path, built)
    record = ledger.note_author_decision(tmp_path, record["record_id"], {"disposition": "deferred", "rationale": "keep gate block"})
    assert record["state"] == "settled" and record["verdict"]["reason"] == "gate_block:binding_mismatch"
    assert record["verdict"]["per_question"] == {"change": "PASS", "coupling": "PASS"}
    assert ledger.open_additional_seats(record)

    # No-op cases: empty raws, pending raw, empty/mismatched operation_id, wrong wave, counted/unknown seat.
    fail_ans = {"change": _answer("change", "FAIL", [{**CRITICAL, "reason": "late-change"}]),
                "coupling": _answer("coupling", "FAIL", [{**CRITICAL, "reason": "late-coupling"}])}
    for bad in (
        [],
        [_raw("a1", "m3", "pending", parts=BOTH, operation_id="op-a1", operation_state="in_flight", late_result_pending=True)],
        [_raw("a1", "m3", "responded", parts=BOTH, operation_id="", answers=fail_ans)],
        [_raw("a1", "m3", "responded", parts=BOTH, operation_id="op-other", answers=fail_ans)],
        [_raw("a1", "m3", "responded", parts=BOTH, operation_id="op-a1", review_wave_id="other-wave", answers=fail_ans)],
        [_raw("s1", "m1", "responded", parts=BOTH, operation_id="op-s1", answers=fail_ans)],
        [_raw("stranger", "mx", "responded", parts=BOTH, operation_id="op-x", answers=fail_ans)],
    ):
        same = ledger.settle_from_collected(tmp_path, record["record_id"], bad)
        assert same["revision"] == record["revision"] and same["rows"] == record["rows"]

    # Matching terminal answer for a1 closes only a1; state stays settled (not reopened despite a2 still open),
    # counted answers, gate_block verdict/both questions, and author_decision remain intact.
    a1_late = _raw("a1", "m3", "responded", parts=BOTH, operation_id="op-a1", operation_state="late_settled",
                   review_wave_id="wave-1", answers=fail_ans, raw_text="adviser late fail")
    after_a1 = ledger.settle_from_collected(tmp_path, record["record_id"], [a1_late])
    assert after_a1["revision"] == record["revision"] + 1 and after_a1["state"] == "settled"
    assert after_a1["rows"][:2] == record["rows"][:2] and after_a1["rows"][3] == record["rows"][3]
    assert after_a1["rows"][2]["status"] == "responded" and after_a1["author_decision"] == record["author_decision"]
    assert after_a1["verdict"]["aggregate"] == "NOT_PERFORMED" and after_a1["verdict"]["reason"] == "gate_block:binding_mismatch"
    assert after_a1["verdict"]["per_question"] == {"change": "PASS", "coupling": "PASS"}
    assert after_a1["verdict"]["critical_findings"] == [] and after_a1["verdict"]["advisory_findings"] == []
    assert after_a1["verdict"]["per_row"] == {"s1": "PASS", "s2": "PASS", "a1": "FAIL", "a2": "pending"}
    assert {f["reason"] for f in after_a1["verdict"]["additional_findings"]} == {"late-change", "late-coupling"}
    assert ledger.open_additional_seats(after_a1)
    assert ledger.settle_from_collected(tmp_path, record["record_id"], [a1_late])["revision"] == after_a1["revision"]

    # Closing a2 finishes the last open adviser; state stays settled and open_additional_seats becomes False.
    after_a2 = ledger.settle_from_collected(
        tmp_path, record["record_id"],
        [_raw("a2", "m4", "responded", parts=("change",), operation_id="op-a2", operation_state="late_settled")],
    )
    assert after_a2["revision"] == after_a1["revision"] + 1 and after_a2["state"] == "settled"
    assert after_a2["verdict"]["per_row"]["a2"] == "PASS" and not ledger.open_additional_seats(after_a2)

    # Adviser-only settled commit_gate record (Cyber Pro) must remain untouched.
    alone_raw = [_raw("a1", "m3", "pending", parts=BOTH, operation_id="op-alone", operation_state="in_flight", late_result_pending=True)]
    alone = ledger.write_record(tmp_path, ledger.build_commit_gate_record(
        _facts(alone_raw, rows=[_plan("a1", "m3", parts=BOTH, additional=True)], pending=True), drive_root=tmp_path))
    assert alone["state"] == "settled" and ledger.advisers_only(alone) and not ledger.open_additional_seats(alone)
    untouched = ledger.settle_from_collected(
        tmp_path, alone["record_id"], [_raw("a1", "m3", "responded", parts=BOTH, operation_id="op-alone")])
    assert untouched["revision"] == alone["revision"] and untouched["rows"][0]["status"] == "pending"


@pytest.mark.parametrize("roster", ["counted", "mixed", "advisers-only"])
def test_a_waves_settlement_merges_a_collector_that_revised_its_reservation_first(tmp_path, monkeypatch, roster):
    """#3418 step 6: a change, result or skill wave writes its record at the reservation (revision 0). A collector (a
    departed author's maintenance pass) may revise it just before the wave's own settlement takes the ledger lock; the
    settlement chooses between replacing its untouched reservation and merging under that same lock, so both answers
    stay (``review_change._write``). The merge keeps ``build_wave_record``'s counted-seat rule: an adviser still open
    never holds counted answers (mixed settles PASS, the adviser closes later), while advisers alone hold a change record
    pending and their aggregate is never PASS."""
    import contextlib

    from ouroboros.tools.review_change import _write
    from tests.test_review_ledger import _plan

    seats = {"counted": ("a", "b"), "mixed": ("a", "b", "x"), "advisers-only": ("x", "y")}[roster]
    plan = {} if roster == "counted" else {"rows": [_plan(s, s, parts=BOTH, additional=s in ("x", "y")) for s in seats]}

    def facts(*answered):
        return _facts([_raw(seat, seat, parts=BOTH, operation_id=seat) if seat in answered else
                       _raw(seat, seat, "in_flight", parts=BOTH, operation_id=seat, operation_state="in_flight",
                            late_result_pending=True) for seat in seats], task_id="author-task", **plan)

    opened = ledger.build_wave_record(facts(), surface="change", drive_root=tmp_path)
    opened.revision = 0
    ledger.write_record(tmp_path, opened)
    first, second = ("x", ()) if roster == "advisers-only" else ("a", ("b",))
    wave = ledger.build_wave_record(facts(*second), surface="change", record_id=opened.record_id, drive_root=tmp_path)
    real, collected = ledger._ledger_lock, []

    @contextlib.contextmanager
    def collector_first(drive_root):
        if not collected:  # another reader revises the same record just before this writer's turn at the lock
            collected.append(None)
            collected[0] = ledger.settle_from_collected(
                tmp_path, opened.record_id, [_raw(first, first, parts=BOTH, operation_id=first)])
        with real(drive_root):
            yield

    monkeypatch.setattr(ledger, "_ledger_lock", collector_first)
    written, stored = _write(tmp_path, wave)
    monkeypatch.setattr(ledger, "_ledger_lock", real)
    record = ledger.load_record(tmp_path, opened.record_id)
    statuses = {row["seat_id"]: row["status"] for row in record["rows"]}
    assert stored and collected[0]["revision"] == 1 and written["revision"] == record["revision"] == 2, record
    assert collected[0]["state"] == "pending", "a seat that holds the record was still open at that collection"
    if roster == "advisers-only":
        assert record["state"] == "pending" and record["verdict"]["aggregate"] != "PASS", (record["state"], record["verdict"])
        assert statuses["x"] == "responded" and ledger.seat_open(next(r for r in record["rows"] if r["seat_id"] == "y"))
        closed = ledger.settle_from_collected(tmp_path, opened.record_id, [_raw("y", "y", parts=BOTH, operation_id="y")])
        assert closed["state"] == "settled" and closed["verdict"]["aggregate"] == "NOT_PERFORMED"
        assert closed["verdict"]["reason"] == "no_counted_reviewers", closed["verdict"]
        return
    assert (statuses["a"], statuses["b"]) == ("responded", "responded"), statuses
    assert record["state"] == "settled" and record["verdict"]["aggregate"] == "PASS", (record["state"], record["verdict"])
    assert ledger.open_additional_seats(record) == (roster == "mixed")
    if roster == "mixed":
        late = ledger.settle_from_collected(tmp_path, opened.record_id, [_raw("x", "x", parts=BOTH, operation_id="x")])
        assert late["revision"] == 3 and late["state"] == "settled" and late["verdict"]["aggregate"] == "PASS"
        assert late["verdict"]["per_row"]["x"] == "PASS" and not ledger.open_additional_seats(late)


def test_a_roster_an_older_body_wrote_without_per_question_answers_settles_and_keeps_its_recorded_critical(tmp_path):
    """#3813, after-end collection of a wave an older body recorded: its rows keep no ``answers`` and no operation id,
    the seat ``old`` already answered with a critical defect the verdict names — ``per_row`` FAIL and ``per_question``
    FAIL, the decisions a pre-``answers`` body wrote — and three seats were still out; their late answers all pass.
    Settling them must not read answers the rows never had (base: ``_apply_raw`` raises KeyError), and must keep both
    recorded FAILs (base: ``reduce_verdict`` re-derives ``unanswered`` for the answerless row and drops them both —
    Astra) without the missing answers voting or reaching a PASS. An older verdict that kept no decisions at all
    settles with no invented voice: no FAIL, no PASS, and the recorded critical still rides the verdict."""
    from tests.test_review_ledger import CRITICAL, _answer

    defect = {**CRITICAL, "reason": "an older body kept this critical defect"}
    old = _raw("old", "m-old", answers={"change": _answer("change", "FAIL", [defect])})
    waiting = [_raw(seat, f"m-{seat}", "pending", parts=parts, operation_state="in_flight", late_result_pending=True)
               for seat, parts in (("s1", ("change",)), ("s2", ("change",)), ("cpl", ("coupling",)))]
    late = [_raw("s1", "m-s1"), _raw("s2", "m-s2"), _raw("cpl", "m-cpl", parts=("coupling",))]

    def strip_the_modern_blocks(payload, verdict):
        rows = [{key: value for key, value in row.items() if key not in {"answers", "operation_id"}} for row in payload["rows"]]
        return {**payload, "rows": rows, "verdict": verdict}

    record = ledger.write_record(tmp_path, ledger.build_wave_record(
        _facts([old, *waiting], pending=True), surface="change", drive_root=tmp_path))
    legacy = ledger.revise_record(tmp_path, record["record_id"], lambda payload: strip_the_modern_blocks(
        payload, {**payload["verdict"], "aggregate": "NOT_PERFORMED",
                  "critical_findings": [{**defect, "seat_id": "old", "part": "change"}]}))
    assert legacy["state"] == "pending" and not any("answers" in row for row in legacy["rows"])
    settled = ledger.settle_from_collected(tmp_path, legacy["record_id"], late)
    rows = {row["seat_id"]: row for row in settled["rows"]}
    assert settled["state"] == "settled"
    assert [ledger.row_verdict(rows[seat]) for seat in ("s1", "s2", "cpl")] == ["PASS"] * 3
    assert settled["verdict"]["per_row"]["old"] == "FAIL", settled["verdict"]["per_row"]
    assert settled["verdict"]["per_question"]["change"] == "FAIL", settled["verdict"]["per_question"]
    assert settled["verdict"]["per_question"]["coupling"] == "PASS"  # the late answers still count normally
    assert settled["verdict"]["aggregate"] == "FAIL" and settled["verdict"]["reason"] == "critical_findings"
    assert ledger.row_verdict(rows["old"]) != "PASS"
    assert defect["reason"] in json.dumps(settled["verdict"]), "the recorded critical stays in the settled verdict"
    assert ledger.settle_from_collected(tmp_path, legacy["record_id"], late)["revision"] == settled["revision"]

    bare = ledger.revise_record(tmp_path, ledger.write_record(tmp_path, ledger.build_wave_record(
        _facts([old, *waiting], pending=True, review_wave_id="wave-2"), surface="change", drive_root=tmp_path))["record_id"],
        lambda payload: strip_the_modern_blocks(payload, {"aggregate": "NOT_PERFORMED",
                                                           "critical_findings": [{**defect, "seat_id": "old", "part": "change"}]}))
    settled_bare = ledger.settle_from_collected(tmp_path, bare["record_id"], late)
    assert settled_bare["state"] == "settled"
    assert settled_bare["verdict"]["aggregate"] == "NOT_PERFORMED", settled_bare["verdict"]
    assert settled_bare["verdict"]["per_row"].get("old") not in ("PASS", "FAIL")  # no verdict from a missing answer
    assert settled_bare["verdict"]["per_question"]["change"] == "unanswered"
    assert defect["reason"] in json.dumps(settled_bare["verdict"]), "findings survive without decisions too"


def test_prior_offered_continuation_keeps_another_seats_recorded_legacy_decisions(tmp_path):
    """#3813 A5: an explicit Continue reopens a stopped seat of a record an older body wrote. Another closed seat
    answered FAIL there before the rows carried ``answers``; its recorded ``per_row`` FAIL and the change question's
    FAIL it fed survive the reopen (base: both re-derive as unanswered), while the successor's own fresh blanks and a
    modern seat's ordinary answer are reduced as usual."""
    from ouroboros import review_pause
    from ouroboros.review_continuation import _Choice, _record_choice, successor_operation_id
    from tests.test_review_ledger import CRITICAL, _answer

    old = _raw("old", "m-old", answers={"change": _answer("change", "FAIL", [CRITICAL])})
    stopped = _raw("s1", "m-s1", "error", operation_id="op-s1", operation_state="settled")
    fine = _raw("s2", "m-s2", operation_id="op-s2")
    record = ledger.write_record(tmp_path, ledger.build_wave_record(
        _facts([old, stopped, fine]), surface="change", drive_root=tmp_path))
    assert record["verdict"]["per_row"]["old"] == "FAIL" and record["verdict"]["per_question"]["change"] == "FAIL"
    legacy = ledger.revise_record(tmp_path, record["record_id"], lambda payload: {**payload, "rows": [
        {k: v for k, v in row.items() if not (row["seat_id"] == "old" and k in {"answers", "operation_id"})}
        for row in payload["rows"]]})
    successor = successor_operation_id(legacy["record_id"], "s1", "op-s1")
    reopened = _record_choice(tmp_path, legacy, [_Choice(seat_id="s1", named="op-s1", entry={
        "operation_id": successor, "supersedes": "op-s1", "surface": "change"})])
    rows = {row["seat_id"]: row for row in reopened["rows"]}
    assert rows["s1"]["operation_id"] == successor and ledger.seat_open(rows["s1"]) and reopened["state"] == "pending"
    verdict = reopened["verdict"]
    assert verdict["per_row"]["old"] == "FAIL", verdict["per_row"]
    assert verdict["per_question"]["change"] == "FAIL", verdict["per_question"]
    assert verdict["per_row"]["s2"] == "PASS" and verdict["per_row"]["s1"] == ledger.row_verdict(rows["s1"])
    assert ledger.row_verdict(rows["s1"]) not in ("PASS", "FAIL")
    stale = {"slot_id": "s1", "operation_id": "op-s1", "operation_state": "settled", "status": "responded",
             "raw_text": "[]", "critical_findings": [{**CRITICAL, "reason": "from the superseded operation"}]}
    hold = review_pause._settle_left_record({"drive_root": str(tmp_path), "record_id": legacy["record_id"]},
                                           [review_pause._left_seat("change", "s1", stale, stale)], final=False)
    assert hold["revision"] == reopened["revision"] and hold["verdict"] == reopened["verdict"]
    answered = ledger.settle_from_collected(tmp_path, reopened["record_id"], [  # the successor answers as usual
        _raw("s1", "m-s1", operation_id=successor)])
    assert answered["state"] == "settled" and answered["verdict"]["per_row"]["s1"] == "PASS", answered["verdict"]
    assert answered["verdict"]["per_row"]["old"] == "FAIL" and answered["verdict"]["per_question"]["change"] == "FAIL"


def test_an_advisers_recorded_decision_never_stands_in_for_a_counted_seat():
    """#3813: an older body's recorded adviser FAIL stays in ``per_row``; a counted seat nothing was sent for still
    reduces as NOT_DISPATCHED, never as a quorum that failed."""
    rows = [{"seat_id": "s1", "parts": ["change"], "status": "not_dispatched"},
            {"seat_id": "x", "parts": ["change"], "status": "responded", "additional": True}]
    verdict = ledger.reduce_verdict(rows, recorded=ledger._recorded_decisions({"per_row": {"x": "FAIL"}}, rows))
    assert (verdict["aggregate"], verdict["reason"]) == ("NOT_DISPATCHED", "nothing_dispatched"), verdict
    assert verdict["per_row"] == {"s1": "NOT_DISPATCHED", "x": "FAIL"}


def test_a_rejoin_projection_never_turns_a_recorded_legacy_fail_into_a_pass(tmp_path):
    """#3813 C1 (Astra, round 4): a rejoin rebuilds the frozen roster from raw actor records. The closed seat ``old``
    an older body recorded FAIL carries no ``answers``, no operation id and no ``parsed_items`` — only its typed
    critical list. Base: the rebuilt row acquires blank modern answers, ``settle_pending_payload`` merges them over the
    recorded row before ``_recorded_decisions`` looks for legacy seats, and the wave settles PASS while
    ``critical_findings`` still holds the blocker. The recorded decision survives, and the typed list alone answers FAIL."""
    from tests.test_review_ledger import CRITICAL, _answer

    defect = {**CRITICAL, "reason": "the recorded blocker"}
    old = _raw("old", "m-old", answers={"change": _answer("change", "FAIL", [defect])})
    waiting = [_raw(seat, f"m-{seat}", "pending", parts=parts, operation_state="in_flight", late_result_pending=True)
               for seat, parts in (("s1", ("change",)), ("s2", ("change",)), ("cpl", ("coupling",)))]
    record = ledger.write_record(tmp_path, ledger.build_wave_record(
        _facts([old, *waiting], pending=True), surface="change", drive_root=tmp_path))
    prior = {**record, "rows": [{k: v for k, v in row.items() if k not in {"answers", "operation_id"}}
                                for row in record["rows"]]}
    typed_only = {k: v for k, v in old.items() if k not in {"answers", "parsed_items"}}
    typed_only["critical_findings"] = [defect]
    late = [typed_only, _raw("s1", "m-s1"), _raw("s2", "m-s2"), _raw("cpl", "m-cpl", parts=("coupling",))]
    fresh = ledger.build_wave_record(_facts(late, critical_findings=[{**defect, "seat_id": "old", "part": "change"}]),
                                     surface="change", drive_root=tmp_path).to_dict()
    assert ledger.row_verdict(next(r for r in fresh["rows"] if r["seat_id"] == "old")) == "FAIL"  # the typed list answers
    settled = ledger.settle_pending_payload(prior, fresh)
    assert settled["state"] == "settled"
    assert settled["verdict"]["aggregate"] == "FAIL", settled["verdict"]
    assert settled["verdict"]["per_row"]["old"] == "FAIL" and settled["verdict"]["per_question"]["change"] == "FAIL"
    assert not any("answers" in row for row in settled["rows"] if row["seat_id"] == "old"), "the recorded row is kept"
    blank = {**fresh, "rows": [{**r, "answers": {p: ledger._blank_answer(p, "unanswered") for p in ("change", "coupling")}}
                               if r["seat_id"] == "old" else r for r in fresh["rows"]]}
    again = ledger.settle_pending_payload(prior, blank)  # a projection that still lost the list cannot PASS it
    assert again["verdict"]["aggregate"] == "FAIL" and again["verdict"]["per_row"]["old"] == "FAIL", again["verdict"]


def _legacy_wave(tmp_path):
    """A change wave whose seats all wait: ``old``, ``s1`` and ``s2`` on ``change``, ``cpl`` on ``coupling`` — the
    other three alone reach quorum and coupling — and the raw ``old`` sends with neither ``answers`` nor ``parsed_items``."""
    waiting = [_raw(seat, f"m-{seat}", "pending", parts=parts, operation_state="in_flight", late_result_pending=True)
               for seat, parts in (("old", ("change",)), ("s1", ("change",)), ("s2", ("change",)), ("cpl", ("coupling",)))]
    record = ledger.write_record(tmp_path, ledger.build_wave_record(_facts(waiting, pending=True), surface="change",
                                                                    drive_root=tmp_path))
    others = [_raw("s1", "m-s1"), _raw("s2", "m-s2"), _raw("cpl", "m-cpl", parts=("coupling",))]
    bare = {"slot_id": "old", "model_id": "m-old", "status": "responded", "raw_text": "", "cost_usd": 0.01,
            "parts": ["change"]}
    return record, others, bare


def _collect_onto_pre_answers_rows(tmp_path, record, raws):
    """Collect ``raws`` after the pending record's rows lost their ``answers`` (an older body's stored roster)."""
    pre_answers = {**record, "rows": [{k: v for k, v in row.items() if k != "answers"} for row in record["rows"]]}
    ledger.revise_record(tmp_path, record["record_id"], lambda now: copy.deepcopy(pre_answers))
    return ledger.settle_from_collected(tmp_path, record["record_id"], raws)


def test_a_typed_critical_item_fails_its_open_pre_answers_row_and_the_wave(tmp_path):
    """#3813 C1, round 5 (Astra): an actual typed critical item without ``parsed_items`` is the record's answer on any
    seat. Base and round 4: collected onto an open row an older body stored without ``answers`` it was recorded
    unanswered, and the wave PASSed through the other seats' quorum and coupling while the blocker stood."""
    from tests.test_review_ledger import CRITICAL

    record, others, bare = _legacy_wave(tmp_path)
    typed = {**bare, "critical_findings": [CRITICAL]}
    collected = _collect_onto_pre_answers_rows(tmp_path, record, [typed, *others])
    verdict = collected["verdict"]
    assert collected["state"] == "settled"
    assert (verdict["per_row"]["old"], verdict["per_question"]["change"], verdict["aggregate"]) == ("FAIL", "FAIL", "FAIL"), verdict
    old = next(row for row in collected["rows"] if row["seat_id"] == "old")
    assert old["answers"]["change"]["findings"] == [CRITICAL] and old["critical_count"] == 1
    fresh = ledger.build_wave_record(_facts([typed, *others]), surface="change", drive_root=tmp_path).to_dict()
    projected = ledger.settle_pending_payload(record, fresh)  # the same answer through a rejoin's projection
    assert (projected["verdict"]["per_row"]["old"], projected["verdict"]["aggregate"]) == ("FAIL", "FAIL"), projected["verdict"]


@pytest.mark.parametrize("listed", [[], None, "the blocker", {"reason": "the blocker"}, ["the blocker"]],
                         ids=["empty", "none", "text", "mapping", "untyped-items"])
def test_a_record_naming_no_typed_critical_item_never_casts_a_pass_vote(tmp_path, listed):
    """#3813 C1, round 4 (Astra): with neither ``answers`` nor ``parsed_items`` an empty, absent or malformed list is
    no answer. Base: the key alone made it a legacy answer that PASSed, on a fresh projection and when collected onto
    a pre-``answers`` open row. The seat is recorded unanswered and never counts among the PASS votes."""
    record, others, bare = _legacy_wave(tmp_path)
    malformed = {**bare, "critical_findings": listed}
    fresh = ledger.build_wave_record(_facts([malformed, *others]), surface="change", drive_root=tmp_path).to_dict()
    assert ledger.row_verdict(next(r for r in fresh["rows"] if r["seat_id"] == "old")) == "unanswered"
    projected = ledger.settle_pending_payload(record, fresh)
    collected = _collect_onto_pre_answers_rows(tmp_path, record, [malformed, *others])
    for verdict in (projected["verdict"], collected["verdict"]):
        assert verdict["per_row"]["old"] == "unanswered", verdict
        assert verdict["quorum"]["parts"]["change"]["responded"] == 2, verdict  # s1 and s2 alone voted


@pytest.mark.parametrize("listed", ["typed", "other-seat", [], None, ["the blocker"]],
                         ids=["typed", "other-seat", "empty", "none", "untyped-items"])
def test_after_end_replay_carries_only_a_seats_own_typed_critical_items(tmp_path, listed):
    """#3813 C1 (Astra reread): ``_left_seat`` dropped an older body's typed ``critical_findings`` and
    ``_settle_left_record`` read its empty words as a failed run, so the wave PASSed through the other three seats while
    the blocker stood. Now the seat's own typed items FAIL its change answer; a blank, malformed or another seat's list
    still casts no vote (the change part keeps s1 and s2 alone)."""
    from ouroboros import review_pause
    from tests.test_review_ledger import CRITICAL
    from tests.test_review_seat_outcome import _body

    record, others, bare = _legacy_wave(tmp_path)
    coupling = json.dumps({"coupling": json.loads(_body())["coupling"]})
    others = [{**raw, "raw_text": coupling if raw["slot_id"] == "cpl" else "[]\nNO_FINDINGS"} for raw in others]
    items = {"typed": [CRITICAL], "other-seat": [{**CRITICAL, "seat_id": "s1"}]}.get(listed) if isinstance(
        listed, str) else listed
    seats = [review_pause._left_seat("change", raw["slot_id"], raw, raw)
             for raw in ({**bare, "critical_findings": items}, *others)]
    settled = review_pause._settle_left_record({"drive_root": str(tmp_path), "record_id": record["record_id"]}, seats,
                                               final=False)
    verdict, failed = settled["verdict"], listed == "typed"
    assert settled["state"] == "settled"
    assert (verdict["aggregate"], verdict["per_row"]["old"]) == (("FAIL", "FAIL") if failed else ("PASS", "unanswered"))
    assert verdict["quorum"]["parts"]["change"]["responded"] == (3 if failed else 2), verdict
    if failed:
        from ouroboros.review_seat_outcome import room_seat_words

        projected = next(row for row in seats if row["slot_id"] == "old")
        frozen = next(row for row in settled["rows"] if row["seat_id"] == "old")
        assert "change FAIL" in room_seat_words(projected, frozen)
    modern = {**bare, "answers": {}, "critical_findings": [CRITICAL]}  # typed transport: the list is never re-read
    assert "critical_findings" not in review_pause._left_seat("change", "old", modern, modern)


def test_a_complete_paired_reply_keeps_its_real_answers_despite_a_legacy_list(tmp_path):
    from ouroboros import review_pause
    from tests.test_review_ledger import CRITICAL
    from tests.test_review_seat_outcome import _body

    record = _record(tmp_path)
    raw = {"slot_id": "a", "model_id": "a", "parts": list(BOTH), "operation_id": "a",
           "operation_state": "settled", "status": "responded", "raw_text": _body(), "critical_findings": [CRITICAL]}
    seat = review_pause._left_seat("commit", "a", raw, raw)
    settled = review_pause._settle_left_record({"drive_root": str(tmp_path), "record_id": record["record_id"]},
                                               [seat], final=False)
    assert settled["verdict"]["per_row"]["a"] == "PASS"
    assert settled["rows"][0]["parts_answered"] == list(BOTH)
    assert (settled["verdict"]["critical_findings"], settled["verdict"]["advisory_findings"]) == ([], [])
