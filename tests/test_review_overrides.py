"""The owner-visible trace of a review that returned FAIL or no verdict (``ouroboros/review_overrides.py``).

One writer keeps the event, the install counter and the work's card fact (count, latest reason) on its root task; the
author's explicit continuation over such an outcome adds ``continued`` and a commit Git records over it adds
``landed``, each only from the call that met the outcome or the reviewed attempt its author continuation names. The
card shows each part only when recorded, in Python and in the app alike; the agent's restart notice, a settled
adoption and an evolution cycle's notice name the landed commits with their outcome, "running" only on the adoption
record's word, and never PASS.
"""
from __future__ import annotations

import copy
import json
import subprocess
import time
import uuid
from types import SimpleNamespace

import pytest

from ouroboros.review_overrides import (
    COUNTER_REL, card_line, landed_line, landed_outcome, note_author_continuation, note_override_landing,
    note_skill_over_review, record_override,
)
from ouroboros.utils import read_json_dict
from tests._git_review_pipeline_shared import _make_ctx
from tests._store_shared import read_result, seed_result

GATE = "over a FAIL or no verdict"
WHY = "I read the finding and choose to continue."


def _events(ctx):
    path = ctx.drive_root / "logs" / "events.jsonl"
    return [row for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())
            if row.get("type") == "review_advisory_override"] if path.exists() else []


def _decide(ctx, reason, message="finding"):
    ctx._last_review_block_reason = reason
    record_override(ctx, message)


def _commit(repo, name):
    (repo / name).write_text(name, encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-qm", name], cwd=repo, check=True, capture_output=True)
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def _landed(ctx, *rows):
    """Counter rows ``(sha, reason[, disposition, rationale])``, as ``note_override_landing`` writes them."""
    (ctx.drive_root / COUNTER_REL).parent.mkdir(parents=True, exist_ok=True)
    (ctx.drive_root / COUNTER_REL).write_text(json.dumps({"count": len(rows), "landed": [
        {"sha": sha, "reason": reason, "task_id": "t", "at": "2026-11-11T10:00:00+00:00",
         **dict(zip(("disposition", "rationale"), author))} for sha, reason, *author in rows]}), encoding="utf-8")


def _fact(root, task_id):
    return (read_result(root, task_id) or {}).get("review_overrides") or {}


def _evolution_notice(monkeypatch, data_dir, sha):
    """The owner's notice of an absorbed evolution cycle, as ``notify_owner_cycle_outcome`` sends it."""
    from supervisor import evolution_lifecycle

    sent: list = []
    monkeypatch.setattr("supervisor.queue.DRIVE_ROOT", data_dir)
    monkeypatch.setattr("supervisor.state.load_state", lambda: {"owner_chat_id": 7})
    monkeypatch.setattr("supervisor.message_bus.send_with_budget", lambda chat, text, **kw: sent.append((text, kw)))
    evolution_lifecycle.notify_owner_cycle_outcome({"objective": "Sharpen"}, {"cycle_outcome": "absorbed",
                                                                              "commit_sha": sha})
    assert len(sent) == 1, sent
    (text, kwargs), = sent
    assert "reviewed" not in text and "PASS" not in text, text  # how the review ended, never a PASS
    return text, kwargs["progress_meta"]["notice"]


def test_each_decision_counts_on_its_work_card_beside_the_event_and_the_counter(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_REVIEW_ENFORCEMENT", "advisory")
    ctx = _make_ctx(tmp_path)
    ctx.task_id = "root-1"
    seed_result(ctx.drive_root, "root-1", {"status": "running", "chat_id": 1})
    child = copy.copy(ctx)
    child.task_id, child.task_metadata = "child-1", {"root_task_id": "root-1"}
    _decide(ctx, "critical_findings", "[CRITICAL] tests_affected: broken")
    _decide(child, "review_quorum", "Too few reviewers answered")
    fact = _fact(ctx.drive_root, "root-1")
    assert fact["count"] == 2 and fact["latest"]["reason"] == "review_quorum" and fact["latest"]["task_id"] == "child-1"
    assert fact["latest"]["text"] == "Too few reviewers answered"
    first, second = _events(ctx)
    assert second["task_id"] == "child-1" and second["work_task_id"] == "root-1" and second["review_overrides"] == fact
    assert second["decision_authority"] == "advisory" and second["block_reason"] == "review_quorum"
    assert first["review_overrides"]["count"] == 1, "the live copy is the fact this decision left"
    counter = read_json_dict(ctx.drive_root / COUNTER_REL)
    assert counter["count"] == 2 and [row["block_reason"] for row in counter["recent"]] == ["critical_findings", "review_quorum"]
    assert card_line(fact) == "Review: FAIL or no verdict 2× (latest: review quorum)"
    assert card_line({"count": 0}) == card_line(None) == "", "no decision, no field"
    # A work with no record to hold it: no partial row is minted; the event and the counter keep the decision.
    ghost = copy.copy(ctx)
    ghost.task_id = "ghost"
    _decide(ghost, "infra_failure")
    assert read_result(ctx.drive_root, "ghost") is None and "review_overrides" not in _events(ctx)[-1]
    assert read_json_dict(ctx.drive_root / COUNTER_REL)["count"] == 3
    _decide(ctx, "critical_findings", "word " * 100)  # a long reason keeps a head that says it is cut
    latest = _fact(ctx.drive_root, "root-1")["latest"]["text"]
    assert len(latest) <= 300 and latest.endswith("word…") and latest.startswith("word word")


def test_the_author_continuation_and_the_landing_add_their_parts_and_keep_the_others(tmp_path):
    """The card's three parts live on one field: a later outcome keeps the author's continuation and the landing, an
    old ``{count, latest}`` field shows its one part with no zeros, and an author continuation counts only over an
    attempt that met a FAIL or no verdict."""
    ctx = _make_ctx(tmp_path)
    ctx.task_id = "root-1"
    seed_result(ctx.drive_root, "root-1", {"status": "running", "review_overrides": {"count": 3, "latest": {
        "at": "2026-11-11T10:00:00+00:00", "reason": "critical_findings", "task_id": "root-1", "text": "finding"}}})
    old = _fact(ctx.drive_root, "root-1")
    assert card_line(old) == "Review: FAIL or no verdict 3× (latest: critical findings)", "an old field: one part"
    ctx._author_commit_source = SimpleNamespace(review_override_reason="", review_record_id="rec-0")
    note_author_continuation(ctx, {"disposition": "accepted", "rationale": "clean"})
    assert _fact(ctx.drive_root, "root-1") == old, "a continuation over a clean review is no part of the trace"
    ctx._author_commit_source = SimpleNamespace(review_override_reason="critical_findings", review_record_id="rec-1")
    note_author_continuation(ctx, {"disposition": "rejected", "rationale": "x" * 400})
    continued = _fact(ctx.drive_root, "root-1")["continued"]
    assert continued["count"] == 1 and continued["latest"]["record_id"] == "rec-1"
    assert continued["latest"]["reason"] == "critical_findings" and continued["latest"]["disposition"] == "rejected"
    assert len(continued["latest"]["rationale"]) == 300 and continued["latest"]["rationale"].endswith("x…")
    ctx._author_commit_record = {"disposition": "rejected", "rationale": WHY}
    note_override_landing(ctx, "a" * 40)
    _decide(ctx, "review_quorum")  # a later outcome keeps both parts
    fact = _fact(ctx.drive_root, "root-1")
    assert fact["count"] == 4 and fact["continued"] == continued and fact["landed"]["count"] == 1
    assert fact["landed"]["latest"]["sha"] == "a" * 40
    assert _events(ctx)[-1]["review_overrides"] == fact, "the live copy carries every part"
    assert card_line(fact) == ('Review: FAIL or no verdict 4× (latest: review quorum) · author continued 1× (latest: '
                               f'rejected — "{"x" * 79}…") · landed over it: 1 commit')
    [row] = read_json_dict(ctx.drive_root / COUNTER_REL)["landed"]
    assert (row["disposition"], row["rationale"], row["reason"]) == ("rejected", WHY, "critical_findings")


@pytest.mark.parametrize("split", [False, True])
def test_a_commit_lands_over_a_decision_only_from_its_call_or_the_attempt_it_continues(tmp_path, split):
    from ouroboros.review_state import load_state, make_repo_key
    from ouroboros.tools.commit_gate import _record_commit_attempt
    from ouroboros.tools.git_review_cycle import _reset_commit_review_state

    ctx = _make_ctx(tmp_path)
    ctx.task_id, install = "t1", ctx.drive_root
    if split:  # a task drive apart from the install's data root, which restart and adoption read
        install = tmp_path / "install"
        ctx.budget_drive_root = str(install)

    def reviewed(decision=""):  # one call whose review hands its outcome back before Git (Advisory, Cyber Pro)
        _reset_commit_review_state(ctx)
        _record_commit_attempt(ctx, "change", "reviewing", phase="review")
        if decision:
            _decide(ctx, decision)
        _record_commit_attempt(ctx, "change", "reviewed", phase="review_only", block_reason=decision or "author_decision_required")
        return ctx._current_review_attempt_number

    def continues(attempt=None):  # a later call; its validated reference resolved to that durable attempt
        _reset_commit_review_state(ctx)
        if attempt is not None:
            ctx._author_commit_source = load_state(ctx.drive_root).latest_attempt_for(
                repo_key=make_repo_key(ctx.repo_dir), task_id="t1", tool_name="commit_reviewed", attempt=attempt)

    def landed():
        return [row["sha"][:1] for row in (read_json_dict(install / COUNTER_REL) or {}).get("landed") or []]

    over, clean = reviewed("critical_findings"), reviewed()
    assert load_state(ctx.drive_root).latest_attempt_for(attempt=over).review_override_reason == "critical_findings"
    continues(clean)
    note_override_landing(ctx, "a" * 40)
    assert landed() == [], "a commit over a review that met no decision is not over the earlier one"
    continues(over)
    note_override_landing(ctx, "b" * 40)
    assert landed() == ["b"]
    continues()  # a later call that continues nothing keeps no stale reference alive
    note_override_landing(ctx, "c" * 40)
    assert landed() == ["b"]
    continues(clean)
    _decide(ctx, "preflight")  # the continuation's own preflight, waved through in this very call
    note_override_landing(ctx, "d" * 40)
    assert landed() == ["b", "d"]
    for index in range(70):
        note_override_landing(ctx, f"{index:040d}")
    assert len(landed()) == 64, "the newest 64 landings are kept"
    if split:
        base, sha = _commit(ctx.repo_dir, "base"), _commit(ctx.repo_dir, "over")
        continues(over)
        note_override_landing(ctx, sha)
        assert sha[:12] in landed_line(ctx.repo_dir, install, base=base, target=sha, running=False)
        assert "landed" not in read_json_dict(ctx.drive_root / COUNTER_REL), "the task drive keeps no landing"
        assert "count" not in (read_json_dict(install / COUNTER_REL) or {}), "the count stays on the drive that decided"


def test_an_open_wave_counts_nothing_yet_and_a_collected_outcome_counts_once(tmp_path, monkeypatch):
    """One outcome, one count (REV6 C2): the gate hands back a wave still open twice in one call and counts neither,
    yet a commit this call lands still goes over it; the call that collects that wave counts how it ended, and a call
    collecting an attempt whose outcome was already counted adds nothing."""
    monkeypatch.setenv("OUROBOROS_REVIEW_ENFORCEMENT", "advisory")
    ctx = _make_ctx(tmp_path)
    ctx.task_id = "root-1"
    seed_result(ctx.drive_root, "root-1", {"status": "running"})
    _decide(ctx, "review_late_result_pending", "REVIEW_PENDING")
    _decide(ctx, "review_late_result_pending", "REVIEW_BLOCKED: review NOT_PERFORMED")
    assert _fact(ctx.drive_root, "root-1") == {} and _events(ctx) == [] and read_json_dict(ctx.drive_root / COUNTER_REL) is None
    note_override_landing(ctx, "a" * 40)  # Cyber Pro: the same call commits over the open wave
    assert [row["reason"] for row in read_json_dict(ctx.drive_root / COUNTER_REL)["landed"]] == ["review_late_result_pending"]
    text, notice = _evolution_notice(monkeypatch, ctx.drive_root, "a" * 40)
    assert text.endswith("it landed despite a failed review or check, or without a review verdict.")
    assert notice["details"] == (f"commit {'a' * 12}; review: no review verdict when it landed: "
                                 "review late result pending; objective: Sharpen")
    ctx._review_override_this_call, ctx._review_reconcile_only = "", True  # later calls collect that wave
    ctx._pending_review_attempt = SimpleNamespace(review_override_reason="review_late_result_pending")
    _decide(ctx, "critical_findings")  # it ended in FAIL
    ctx._pending_review_attempt = SimpleNamespace(review_override_reason="critical_findings")
    _decide(ctx, "critical_findings")  # the same call made again collects the counted FAIL
    fact = _fact(ctx.drive_root, "root-1")
    assert fact["count"] == 1 and fact["latest"]["reason"] == "critical_findings" and len(_events(ctx)) == 1
    assert read_json_dict(ctx.drive_root / COUNTER_REL)["count"] == 1
    _decide(ctx, "review_quorum")  # a collected attempt's new outcome is another one
    assert _fact(ctx.drive_root, "root-1")["count"] == 2 and len(_events(ctx)) == 2
    ctx._review_reconcile_only = False  # a new wave of the task; the collected attempt is only left on the context
    _decide(ctx, "critical_findings")  # the same reason the left-over attempt keeps
    assert _fact(ctx.drive_root, "root-1")["count"] == 3 and len(_events(ctx)) == 3, "a left-over attempt silences nothing"


def test_replayed_collection_of_one_review_record_does_not_count_twice(tmp_path):
    """A late collection identifies its one outcome by the durable review record."""
    ctx = _make_ctx(tmp_path)
    ctx.task_id = "root-1"
    seed_result(ctx.drive_root, "root-1", {"status": "running"})
    ctx._review_reconcile_only = True
    ctx._pending_review_attempt = SimpleNamespace(
        review_override_reason="review_late_result_pending", review_record_id="record-1")

    _decide(ctx, "no_counted_reviewers", "the adviser wave settled")
    _decide(ctx, "no_counted_reviewers", "the adviser wave settled again")

    assert read_json_dict(ctx.drive_root / COUNTER_REL)["count"] == 1
    assert len(_events(ctx)) == 1


def test_a_continuation_over_a_wave_handed_back_open_goes_over_what_its_record_says_now(tmp_path, monkeypatch):
    """B and C go over the reason the gate kept on the continued attempt, but a wave it handed back still open stands
    at what its review record holds now (REV6 C1): passed since, it is gone over by nothing; failed since, by its FAIL;
    still open, by no verdict; with no readable record, as open as the gate saw it. A landing names the continued
    attempt's outcome before this call's own check (REV6 A9). An attempt the gate kept no reason on is gone over only
    when its record dispatched no review (a free replay at the spent paid ceiling, a wave that failed before its send):
    by that refusal or reason, as no verdict. An outcome the call that met it counted keeps its reason on a row rebuilt
    from the record too, so going on over it adds the continuation and the landing, never a second outcome."""
    from ouroboros.review_overrides import _went_on_over
    from ouroboros.tools.review_change_custody import recorded_commit_source

    ctx = _make_ctx(tmp_path)
    ctx.task_id = "root-1"
    seed_result(ctx.drive_root, "root-1", {"status": "running"})
    records = {name: {"verdict": {"aggregate": aggregate, "reason": reason}} for name, aggregate, reason in (
        ("pass", "PASS", "pass"), ("fail", "FAIL", "critical_findings"),
        ("open", "NOT_PERFORMED", "review_late_result_pending"),
        ("gate", "NOT_PERFORMED", "gate_block:tests_preflight_blocked"),
        ("undispatched", "NOT_DISPATCHED", "nothing_dispatched"))} | {"bare": {}}
    records["refused"] = {"verdict": {"aggregate": "NOT_DISPATCHED", "reason": "dispatch_refusal"},
                          "dispatch_refusal": {"kind": "review_cycles_exhausted", "message": "2 of 2 paid rounds spent"}}
    records["open_fail"] = {"rows": [{"seat_id": "s1"}, {"seat_id": "s2"}, {"seat_id": "adv", "additional": True}],
                            "verdict": {"aggregate": "NOT_PERFORMED", "reason": "review_late_result_pending",
                                        "per_row": {"s1": "FAIL", "s2": "pending", "adv": "PASS"}}}
    records["open_adviser_fail"] = {**records["open_fail"], "verdict": {**records["open_fail"]["verdict"],
                                                                        "per_row": {"s1": "PASS", "adv": "FAIL"}}}

    def load(_root, record_id):
        if record_id == "corrupt":
            raise ValueError("review ledger record corrupt exists but is not readable as a record")
        return records.get(record_id)

    monkeypatch.setattr("ouroboros.review_ledger.load_record", load)

    def source(kept, record_id):
        return SimpleNamespace(review_override_reason=kept, review_record_id=record_id)

    open_wave = "review_late_result_pending"
    for kept, record_id, over in (
            (open_wave, "pass", ""), (open_wave, "fail", "critical_findings"), (open_wave, "open", open_wave),
            (open_wave, "gate", "tests_preflight_blocked"), (open_wave, "missing", open_wave),
            (open_wave, "corrupt", open_wave), (open_wave, "bare", open_wave), (open_wave, "", open_wave),
            ("critical_findings", "pass", "critical_findings"), ("preflight", "pass", "preflight"),
            ("review_quorum", "", "review_quorum"), ("", "fail", ""), ("", "", ""),
            ("", "refused", "review_cycles_exhausted"), ("", "undispatched", "nothing_dispatched"),
            ("", "pass", ""), ("", "open", ""), ("", "corrupt", ""), ("", "missing", ""),
            (open_wave, "open_fail", "critical_findings"), (open_wave, "open_adviser_fail", open_wave),
            ("preflight", "fail", "critical_findings"), ("preflight", "open_fail", "critical_findings"),
            ("tests_preflight_blocked", "open", "tests_preflight_blocked"), ("preflight", "corrupt", "preflight")):
        assert _went_on_over(ctx, source(kept, record_id)) == over, (kept, record_id)
    assert _went_on_over(ctx, None) == ""
    ctx._author_commit_source = source("review_late_result_pending", "pass")
    note_author_continuation(ctx, {"disposition": "accepted", "rationale": "Read the settled PASS."})
    note_override_landing(ctx, "a" * 40)
    assert _fact(ctx.drive_root, "root-1") == {} and read_json_dict(ctx.drive_root / COUNTER_REL) is None
    ctx._author_commit_source = source("review_late_result_pending", "fail")
    ctx._review_override_this_call = "preflight"  # this continuation's own check failed too (Cyber Pro)
    note_author_continuation(ctx, {"disposition": "accepted", "rationale": WHY})
    note_override_landing(ctx, "b" * 40)
    fact = _fact(ctx.drive_root, "root-1")
    assert fact["continued"]["latest"]["reason"] == "critical_findings" and fact["landed"]["count"] == 1
    assert [row["reason"] for row in read_json_dict(ctx.drive_root / COUNTER_REL)["landed"]] == ["critical_findings"]
    # Handed back open, that outcome was never counted: the author's decision counts it, once per review record.
    assert (fact["count"], fact["latest"]["reason"], fact["latest"]["record_id"]) == (1, "critical_findings", "fail")
    assert len(_events(ctx)) == 1 and read_json_dict(ctx.drive_root / COUNTER_REL)["count"] == 1
    note_author_continuation(ctx, {"disposition": "accepted", "rationale": WHY})  # the same attempt continued again
    fact = _fact(ctx.drive_root, "root-1")
    assert fact["count"] == 1 and fact["continued"]["count"] == 2 and len(_events(ctx)) == 1
    ctx._author_commit_source = source("critical_findings", "fail")  # counted when it was handed back
    note_author_continuation(ctx, {"disposition": "accepted", "rationale": WHY})
    assert _fact(ctx.drive_root, "root-1")["count"] == 1 and len(_events(ctx)) == 1
    records["fail2"] = records["fail"]
    ctx._author_commit_source = source("preflight", "fail2")  # a panel FAIL behind a failed check, never counted
    note_author_continuation(ctx, {"disposition": "accepted", "rationale": WHY})
    fact = _fact(ctx.drive_root, "root-1")
    assert (fact["count"], fact["latest"]["reason"], fact["latest"]["record_id"]) == (2, "critical_findings", "fail2")
    ctx._author_commit_source = source("preflight", "pass")  # the panel passed: the counted check stands alone
    note_author_continuation(ctx, {"disposition": "accepted", "rationale": WHY})
    fact = _fact(ctx.drive_root, "root-1")
    assert fact["count"] == 2 and fact["continued"]["latest"]["reason"] == "preflight"
    # The paid rounds were spent: the gate kept no reason and no call counted it, the author's decision does.
    ctx._author_commit_source, ctx._review_override_this_call = source("", "refused"), ""
    note_author_continuation(ctx, {"disposition": "accepted", "rationale": WHY})
    note_override_landing(ctx, "c" * 40)
    fact = _fact(ctx.drive_root, "root-1")
    assert (fact["count"], fact["latest"]["reason"], fact["latest"]["record_id"]) == (3, "review_cycles_exhausted", "refused")
    assert fact["continued"]["latest"]["reason"] == "review_cycles_exhausted" and fact["landed"]["count"] == 2
    assert landed_outcome(ctx.drive_root, "c" * 40) == "no review verdict: review cycles exhausted"
    ctx._author_commit_source = source("", "pass")  # a passed record with no kept reason is gone over by nothing
    note_author_continuation(ctx, {"disposition": "accepted", "rationale": WHY})
    note_override_landing(ctx, "d" * 40)
    assert _fact(ctx.drive_root, "root-1") == fact and landed_outcome(ctx.drive_root, "d" * 40) == ""
    # Free rows the attempt window dropped are rebuilt from their records: the ceiling's replay with no kept reason,
    # an outcome its own call counted (the budget fence, a wave that failed before its send or sent nothing) with it.
    fence = "review_wave_budget_insufficient"
    bound = {"task_id": "root-1", "surface": "commit_gate", "state": "settled", "fingerprints": {"binding": "bytes"}}
    for name, kind in (("refused", "review_cycles_exhausted"), ("fenced", fence)):
        records[name] = {**records["refused"], "dispatch_refusal": {"kind": kind, "message": ""}, **bound}
    records["sent_nothing"] = {**records["undispatched"], **bound}
    records["crashed"] = {"verdict": {**records["undispatched"]["verdict"], "degraded_reasons": ["gate_block:infra_failure"]}, **bound}

    def rebuilt(record_id):
        reference = {"review_record_id": record_id, "task_id": "root-1", "tool_name": "commit_reviewed", "attempt": 0,
                     "repo_key": "repo", "pre_review_fingerprint": "bytes"}
        return recorded_commit_source(ctx, reference, SimpleNamespace(attempts=[]))

    assert [rebuilt(name).review_override_reason for name in ("refused", "fenced", "sent_nothing", "crashed")] == [
        "", fence, "review_quorum", "infra_failure"]
    _decide(ctx, fence, "the wave's budget fence sent no seat")  # counted when met, with no record yet
    ctx._author_commit_source, ctx._review_override_this_call = rebuilt("fenced"), ""
    note_author_continuation(ctx, {"disposition": "accepted", "rationale": WHY})
    note_override_landing(ctx, "e" * 40)
    after = _fact(ctx.drive_root, "root-1")
    assert (after["count"], after["latest"]["reason"]) == (fact["count"] + 1, fence), "counted once, by the call that met it"
    assert after["continued"]["latest"]["reason"] == fence and after["continued"]["count"] == fact["continued"]["count"] + 1
    assert after["landed"]["count"] == fact["landed"]["count"] + 1
    assert landed_outcome(ctx.drive_root, "e" * 40) == "no review verdict: review wave budget insufficient"
    # A free replay is counted by the first continuation over it, which also leaves its decision on the record (the
    # gate notes it there first). Retried after Git refused and after another outcome took the card's latest place,
    # the rebuilt row finds it counted: one more continuation, no second outcome.
    ctx._author_commit_source = rebuilt("refused")
    records["refused"]["author_decision"] = {"disposition": "accepted", "rationale": WHY}
    note_author_continuation(ctx, {"disposition": "accepted", "rationale": WHY})
    first = _fact(ctx.drive_root, "root-1")
    assert (first["count"], first["latest"]["reason"]) == (after["count"] + 1, "review_cycles_exhausted")
    _decide(ctx, "critical_findings", "another task of this work met a FAIL")
    assert rebuilt("refused").review_override_reason == "review_cycles_exhausted"
    ctx._author_commit_source = rebuilt("refused")
    note_author_continuation(ctx, {"disposition": "accepted", "rationale": WHY})
    retried = _fact(ctx.drive_root, "root-1")
    assert retried["count"] == first["count"] + 1 and retried["latest"]["reason"] == "critical_findings"
    assert retried["continued"]["count"] == first["continued"]["count"] + 1


def test_an_open_wave_never_overwrites_a_reason_its_attempt_keeps(tmp_path, monkeypatch):
    """A failed free check stays named on its attempt when the panel's wave then waits open; a settled outcome
    replaces it (REV6C A2)."""
    from ouroboros.review_state import load_state
    from ouroboros.tools.commit_gate import _record_commit_attempt
    from ouroboros.tools.git_review_cycle import _reset_commit_review_state

    monkeypatch.setenv("OUROBOROS_REVIEW_ENFORCEMENT", "advisory")
    ctx = _make_ctx(tmp_path)
    ctx.task_id = "t1"
    _reset_commit_review_state(ctx)
    _record_commit_attempt(ctx, "change", "reviewing", phase="review")

    def kept():
        return load_state(ctx.drive_root).latest_attempt_for(attempt=ctx._current_review_attempt_number).review_override_reason

    _decide(ctx, "review_late_result_pending")
    assert kept() == "review_late_result_pending", "an attempt with no reason keeps the open wave's"
    _decide(ctx, "preflight")
    _decide(ctx, "review_late_result_pending")
    assert kept() == "preflight"
    _decide(ctx, "critical_findings")
    assert kept() == "critical_findings", "a settled outcome replaces it"
    # A source rebuilt from an evicted outcome's record may carry a number that names another wave now: only the
    # attempt of that same record takes its reason.
    from ouroboros.review_overrides import _keep_on_attempt
    from ouroboros.review_state import update_state

    number = ctx._current_review_attempt_number
    update_state(ctx.drive_root, lambda state: setattr(state.latest_attempt_for(attempt=number), "review_record_id", "its-own"))
    row = load_state(ctx.drive_root).latest_attempt_for(attempt=number)
    _keep_on_attempt(ctx, "review_cycles_exhausted", row=SimpleNamespace(
        **{name: getattr(row, name) for name in ("repo_key", "task_id", "tool_name", "attempt")}, review_record_id="evicted"))
    assert kept() == "critical_findings"
    _keep_on_attempt(ctx, "review_quorum", row=row)
    assert kept() == "review_quorum"


@pytest.mark.parametrize("case", ["warm", "restarted", "successor", "clean", "fixed", "refused"])
def test_the_author_continuation_lands_over_its_attempts_decision_in_any_context(tmp_path, monkeypatch, case):
    """Through the real gate: Advisory hands the reviewed outcome back before Git and the author's continuation commits
    it. Its validated reference names the durable attempt that keeps the decision, so the same context, a fresh one (a
    restarted worker) and a Continue successor land the commit alike, and the continuing work's card counts the
    author's continuation and the landing beside the outcome. A review that met no decision, a FAIL the author fixed
    before a passing wave, lands nothing over it; a continuation Git refused counts the decision, never a landing."""
    from ouroboros import commit_admission, owner_continue
    from ouroboros.mutation_attribution import capture_mutation_baseline
    from ouroboros.review_dispatch import invoke_review_paid_stamp
    from ouroboros.review_ledger import CouplingOutcome
    from ouroboros.review_state import load_state
    from ouroboros.task_results import write_task_result
    from ouroboros.tools import git, review, review_helpers
    from ouroboros.tools.registry import ToolContext

    monkeypatch.setenv("OUROBOROS_REVIEW_ENFORCEMENT", "advisory")
    monkeypatch.setattr(review_helpers, "check_worktree_readiness", lambda *a, **k: [])
    monkeypatch.setattr(commit_admission, "release_metadata_diagnostics", lambda *a, **k: {
        "status": "not_applicable", "findings": [], "unavailable": []})
    for name, stub in (("_managed_candidate_needs_proof", lambda *a: False), ("_run_review_preflight_tests", lambda *a, **k: None),
                       ("_post_commit_result", lambda *a, **k: None), ("_auto_push", lambda *a, **k: "")):
        monkeypatch.setattr(git, name, stub)
    ctx = _make_ctx(tmp_path)
    ctx.task_id, ctx.branch_dev = "author", "ouroboros"
    (ctx.repo_dir / "VERSION").write_text("1.0.0\n", encoding="utf-8")
    subprocess.run(["git", "add", "VERSION"], cwd=ctx.repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-qm", "version"], cwd=ctx.repo_dir, check=True, capture_output=True)
    for task_id in ("author", "successor"):
        write_task_result(ctx.drive_root, task_id, "running")
        capture_mutation_baseline(ctx.drive_root, task_id, [{"surface_type": "system_repo", "host_root": str(ctx.repo_dir)}])
    (ctx.repo_dir / "change.py").write_text("value = 2\n", encoding="utf-8")
    waves: list = []

    def reviewer(actual, message, **kw):  # the paid model alone is scripted; the gate's decision seam is real
        invoke_review_paid_stamp(actual._review_paid_stamp)
        fails = case != "clean" and not (case == "fixed" and waves)  # the fixed code's second wave passes
        waves.append(fails)
        finding = {"item": "code_quality", "severity": "critical", "verdict": "FAIL" if fails else "PASS",
                   "reason": "wrong value"}
        actual._last_triad_raw_results = [{"slot_id": "critic", "status": "responded", "parsed": [finding], "raw_text": "x"}]
        if fails:
            actual._last_review_critical_findings, actual._last_review_block_reason = [finding], "critical_findings"
            assert review._handle_review_block_or_warning(actual, "critical feedback", "") is None
        return None, CouplingOutcome(verdict="PASS", status="responded"), "", []

    def head():
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ctx.repo_dir, check=True, capture_output=True,
                              encoding="utf-8").stdout.strip()

    base = head()
    monkeypatch.setattr(git, "_run_parallel_review", reviewer)
    first = git._repo_commit_push(ctx, "Change value", skip_advisory_review=True)
    assert first.startswith("Review outcome returned before commit"), first
    if case == "fixed":  # the author fixes the code and a new paid wave passes it
        (ctx.repo_dir / "change.py").write_text("value = 3\n", encoding="utf-8")
        first = git._repo_commit_push(ctx, "Change value", skip_advisory_review=True)
        assert first.startswith("Review outcome returned before commit") and waves == [True, False], first
    reference = json.loads(first.split("\n", 1)[1])["review_reference"]
    author = ctx
    if case in {"restarted", "successor"}:  # a context built afresh, as a restarted worker or the successor builds it
        author = ToolContext(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root,
                             task_id="successor" if case == "successor" else "author")
        author.branch_dev = "ouroboros"
    monkeypatch.setattr(owner_continue, "recorded_continuation", lambda _root, before, after: (before, after) == (
        "author", "successor"))  # the owner's recorded Continue from the author to its successor
    monkeypatch.setattr(git, "_run_parallel_review", lambda *a, **k: pytest.fail("the continuation buys no review"))
    if case == "refused":  # Git refuses the commit after the gate settled the author's continuation
        monkeypatch.setattr(git, "_commit_reviewed_candidate", lambda *a: ("", "⚠️ GIT_ERROR (commit): hook refused"))
    said = git._repo_commit_push(author, "Change value", review_reference=reference, author_disposition={
        "disposition": "rejected", "rationale": WHY})
    sha = head()
    landed = (read_json_dict(ctx.drive_root / COUNTER_REL) or {}).get("landed") or []
    outcome = (read_json_dict(ctx.drive_root / COUNTER_REL) or {}).get("count")
    work = _fact(ctx.drive_root, "successor" if case == "successor" else "author")
    assert card_line(_fact(ctx.drive_root, "author")).startswith(
        "" if case == "clean" else "Review: FAIL or no verdict 1× (latest: critical findings)"), case
    if case in {"clean", "fixed"}:
        assert load_state(ctx.drive_root).attempts[-1].status == "succeeded", said
        assert landed == [] and outcome == (None if case == "clean" else 1), (case, said)
        assert "continued" not in work and "landed" not in work and card_line(work) == (
            "" if case == "clean" else "Review: FAIL or no verdict 1× (latest: critical findings)")
        assert landed_line(ctx.repo_dir, ctx.drive_root, base=base, target=sha, running=False) == ""
        text, notice = _evolution_notice(monkeypatch, ctx.drive_root, sha)
        assert text == ("After restart, the running version's history included the evolution commit; "
                        "it is not on the recent list of commits that landed despite a failed review or check, "
                        "or without a review verdict.")
        assert notice == {"code": "evolution_cycle_absorbed", "step": "reply_to_revert",
                          "details": f"commit {sha[:12]}; objective: Sharpen"}
        return
    said_by = f'rejected — "{WHY}"'
    assert work["continued"]["count"] == 1 and work["continued"]["latest"]["reason"] == "critical_findings", said
    assert work["continued"]["latest"]["rationale"] == WHY and work["continued"]["latest"]["record_id"]
    if case == "refused":
        assert "GIT_ERROR" in said and sha == base and landed == [] and "landed" not in work, said
        assert card_line(work) == f"Review: FAIL or no verdict 1× (latest: critical findings) · author continued 1× (latest: {said_by})"
        return
    assert load_state(ctx.drive_root).attempts[-1].status == "succeeded", said
    assert [row["sha"] for row in landed] == [sha] and landed[0]["disposition"] == "rejected", (case, said)
    assert work["landed"]["count"] == 1 and work["landed"]["latest"]["sha"] == sha
    parts = f"(latest: {said_by}) · landed over it: 1 commit"
    assert card_line(work) == (f"Review: author continued 1× over critical findings {parts}" if case == "successor" else
                               f"Review: FAIL or no verdict 1× (latest: critical findings) · author continued 1× {parts}"), case
    named = f"{sha[:12]} (review FAIL: critical findings; author continued: {said_by})"
    assert landed_line(ctx.repo_dir, ctx.drive_root, base=base, target=sha, running=False) == (
        f"Committed {GATE}: {named}; deployment unconfirmed, as no record yet binds a running process to them.")
    text, notice = _evolution_notice(monkeypatch, ctx.drive_root, sha)
    assert text == ("After restart, the running version's history included the evolution commit; "
                    "it landed despite a failed review or check, or without a review verdict.")
    assert notice == {"code": "evolution_cycle_absorbed", "step": "reply_to_revert",
                      "details": f"commit {sha[:12]}; review: review FAIL: critical findings; "
                                 f"author continued: {said_by}; objective: Sharpen"}


def test_the_restart_line_names_only_landed_commits_of_its_range_and_says_running_only_when_adopted(tmp_path):
    ctx = _make_ctx(tmp_path)
    repo = ctx.repo_dir
    old = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()
    base = _commit(repo, "base")
    first, plain, middle, last = _commit(repo, "one"), _commit(repo, "two"), _commit(repo, "check"), _commit(repo, "three")
    _landed(ctx, (old, "critical_findings"), (first, "critical_findings", "accepted", "x" * 100),
            (middle, "tests_preflight_blocked"), (last, "review_quorum"))
    line = landed_line(repo, ctx.drive_root, base=base, target="HEAD", running=False)
    assert line == (f"Committed {GATE}: {last[:12]} (no review verdict: review quorum), {middle[:12]} (check FAIL: "
                    f'tests preflight blocked), {first[:12]} (review FAIL: critical findings; author continued: accepted '
                    f'— "{"x" * 79}…"); deployment unconfirmed, as no record yet binds a running process to them.')
    assert old[:12] not in line and plain[:12] not in line
    running = landed_line(repo, ctx.drive_root, base=base, target=last, running=True)
    assert running.startswith(f"Now running {GATE}: {last[:12]} (no review verdict: review quorum), ") and running.endswith(").")
    for said in (line, running):
        assert "merged" not in said and "Blocking" not in said and "PASS" not in said
    assert landed_line(repo, ctx.drive_root, base=last, target="HEAD", running=False) == ""
    assert landed_line(repo, ctx.drive_root, base="", target="HEAD", running=False) == "", "an unknown base names nothing"
    assert landed_outcome(ctx.drive_root, last) == "no review verdict: review quorum"
    assert landed_outcome(ctx.drive_root, plain) == landed_outcome(ctx.drive_root, "") == "", "no row, no outcome"


def test_the_agent_restart_notice_carries_the_line_from_the_running_baseline(tmp_path, monkeypatch):
    from ouroboros import server_process, server_restart

    ctx = _make_ctx(tmp_path)
    base = _commit(ctx.repo_dir, "base")
    landed = _commit(ctx.repo_dir, "change")
    _landed(ctx, (landed, "critical_findings"))
    monkeypatch.setattr(server_process, "server_source_baseline", lambda: base)
    monkeypatch.setattr(server_restart, "_AGENT_RESTART", {})
    monkeypatch.setattr(server_restart, "_started_restart_work", lambda: {})
    sent: list = []
    host = SimpleNamespace(REPO_DIR=ctx.repo_dir, DRIVE_ROOT=ctx.drive_root, load_state=lambda: {"owner_chat_id": 7},
                           send_with_budget=lambda chat, text, **kw: sent.append((text, kw.get("system_type"))))
    server = SimpleNamespace(uuid=uuid, time=time, _pending_restart={}, _live_running_task_ids=lambda _ctx: ["busy"],
                             _perform_supervisor_restart=lambda *a, **k: pytest.fail("the drain waits for live work"))
    server_restart._handle_restart_in_supervisor(server, {"type": "restart_request", "reason": "body change"}, host)
    assert sent[0] == (f"♻️ Restart requested by agent: body change\nCommitted {GATE}: {landed[:12]} (review FAIL: "
                       "critical findings); deployment unconfirmed, as no record yet binds a running process to them.",
                       "restart_notice")
    sent.clear()
    _landed(ctx)  # nothing landed over a decision: the notice says only what it always said
    server_restart._AGENT_RESTART.clear()
    server_restart._handle_restart_in_supervisor(server, {"type": "restart_request", "reason": "body change"}, host)
    assert sent[0] == ("♻️ Restart requested by agent: body change", "restart_notice")


@pytest.mark.parametrize("outcome,said", [("adopted", "Now running"), ("unconfirmed", "Committed"), ("not_applied", None)])
def test_a_settled_adoption_names_its_landed_commits_running_only_when_adopted(tmp_path, monkeypatch, outcome, said):
    from ouroboros import body_adoption
    from tests.body_candidate_support import bind_boot_checkout

    ctx = _make_ctx(tmp_path)
    bind_boot_checkout(monkeypatch, ctx.repo_dir, ctx.drive_root)
    previous = _commit(ctx.repo_dir, "previous")
    candidate = _commit(ctx.repo_dir, "candidate")
    _landed(ctx, (candidate, "critical_findings", "rejected", WHY))
    adoption_note = f"Adoption note ({outcome})."
    monkeypatch.setattr(body_adoption, "finalize_on_boot", lambda *a, **k: {
        "outcome": outcome, "note": adoption_note, "adoption_id": "a1", "task_id": "", "sha": candidate,
        "candidate": candidate, "previous": previous, "branch": "ouroboros", "tests": {"tier": "smoke"}})
    checkout_facts = []
    monkeypatch.setattr("supervisor.git_ops_reset._record_checkout_facts", checkout_facts.append)
    monkeypatch.setattr("supervisor.git_ops.push_to_remote",
                        lambda *a, **k: pytest.fail("smoke evidence must not publish"))
    sent: list = []
    monkeypatch.setattr("supervisor.state.load_state", lambda: {"owner_chat_id": 7})
    monkeypatch.setattr("supervisor.message_bus.send_with_budget", lambda chat, text, **kw: sent.append((chat, text, kw)))
    result = body_adoption.settle_on_boot(ctx.drive_root, ctx.repo_dir, supervisor_ready=True)
    [(chat, text, kw)] = sent
    # Every settlement has one System row; its Details keep the full outcome, not a green result by implication.
    assert (chat, kw) == (7, {"role": "system", "system_type": "restart_notice", "progress_meta": {"notice": {
        "code": f"body_adoption_{outcome}", "details": result["note"]}}})
    named = f'{candidate[:12]} (review FAIL: critical findings; author continued: rejected — "{WHY}")'
    if said is None:
        assert text == ("A change Ouroboros prepared for its own code was not applied; "
                        "the running code is unchanged.")
        assert result["note"] == adoption_note  # no claim that the candidate or its commits are running
    else:
        assert f"{said} {GATE}: {named}" in result["note"]
        assert text == ("A change Ouroboros prepared for its own code is now running." if outcome == "adopted"
                        else "A change Ouroboros prepared for its own code is not confirmed yet.")
    if outcome == "adopted":
        assert checkout_facts == [{"current_branch": "ouroboros", "current_sha": candidate}]
        assert result["publication"] == {"status": "withheld", "branch": "ouroboros", "sha": candidate, "tier": "smoke"}
        assert "so nothing was pushed." in result["note"]
    else:
        assert checkout_facts == [] and "publication" not in result


def test_a_failing_join_or_store_never_fails_the_gate_the_commit_or_the_notice(tmp_path, monkeypatch):
    ctx = _make_ctx(tmp_path)
    ctx.task_id, ctx._current_review_attempt_number = "t1", 2
    seed_result(ctx.drive_root, "t1", {"status": "running"})

    def unreadable(*_args):
        raise OSError("repository identity unreadable")

    monkeypatch.setattr("ouroboros.review_state.make_repo_key", unreadable)
    _decide(ctx, "critical_findings")  # the decision still reaches its event and the counter
    assert _events(ctx)[-1]["block_reason"] == "critical_findings"
    assert read_json_dict(ctx.drive_root / COUNTER_REL)["count"] == 1
    ctx._review_override_this_call = ""
    ctx._author_commit_source = SimpleNamespace(review_override_reason="critical_findings", review_record_id="r")

    def unwritable(*_args):
        raise OSError("counter unwritable")

    monkeypatch.setattr("ouroboros.review_overrides.update_json_locked", unwritable)
    note_override_landing(ctx, "a" * 40)  # Git already succeeded: the landing's failure is logged, never raised
    assert "landed" not in read_json_dict(ctx.drive_root / COUNTER_REL)
    assert _fact(ctx.drive_root, "t1")["landed"]["count"] == 1, "the card counts the landing the counter lost"
    text, notice = _evolution_notice(monkeypatch, ctx.drive_root, "a" * 40)
    assert text == ("After restart, the running version's history included the evolution commit; "
                    "it is not on the recent list of commits that landed despite a failed review or check, "
                    "or without a review verdict.")
    assert notice["details"] == f"commit {'a' * 12}; objective: Sharpen"

    def no_store(*_args, **_kwargs):
        raise OSError("task store unwritable")

    monkeypatch.setattr("ouroboros.task_store.patch_document", no_store)
    note_author_continuation(ctx, {"disposition": "accepted", "rationale": WHY})  # never raised into the gate
    note_override_landing(ctx, "b" * 40)
    assert "continued" not in _fact(ctx.drive_root, "t1")
    assert landed_line(ctx.repo_dir, None, base="a", target="b", running=False) == "", "an unreadable counter names nothing"
    (ctx.drive_root / COUNTER_REL).write_text("{not json", encoding="utf-8")
    assert landed_outcome(ctx.drive_root, "a" * 40) is landed_outcome(None, "a" * 40) is None, "unread is not absent"
    text, notice = _evolution_notice(monkeypatch, ctx.drive_root, "a" * 40)
    assert text == ("After restart, the running version's history included the evolution commit; "
                    "the recent landing records could not be read to check its review outcome.")
    assert notice == {"code": "evolution_cycle_absorbed", "step": "reply_to_revert",
                      "details": f"commit {'a' * 12}; objective: Sharpen"}
    (ctx.drive_root / COUNTER_REL).unlink()
    assert landed_outcome(ctx.drive_root, "a" * 40) == "", "no counter: no matching row available, never PASS"
    text, notice = _evolution_notice(monkeypatch, ctx.drive_root, "a" * 40)
    assert text == ("After restart, the running version's history included the evolution commit; "
                    "it is not on the recent list of commits that landed despite a failed review or check, "
                    "or without a review verdict.")
    assert notice == {"code": "evolution_cycle_absorbed", "step": "reply_to_revert",
                      "details": f"commit {'a' * 12}; objective: Sharpen"}


_TWIN = """
import { reviewGateLine } from '%(card)s';
let input = ''; for await (const chunk of process.stdin) input += chunk;
process.stdout.write(JSON.stringify(JSON.parse(input).map(reviewGateLine)));
"""


def _app_lines(facts, script=_TWIN):
    import shutil
    from pathlib import Path

    node = shutil.which("node")
    assert node, "Node is required for the Python-to-web twin witness"
    card = Path(__file__).resolve().parents[1] / "web" / "modules" / "review_gate_card.js"
    probe = subprocess.run([node, "--input-type=module", "-e", script % {"card": card.as_uri()}], input=json.dumps(facts),
                           encoding="utf-8", capture_output=True, timeout=60, check=True)
    return json.loads(probe.stdout)


# Skill review gates ``skill_review_status.runs_over`` reads as left on over its review's problems, or with no verdict.
_PROBLEMS = {"executable_review": True, "blocking_reason": "blockers_allowed_by_advisory_enforcement",
             "status": "blockers"}
_UNREVIEWED = {"executable_review": True, "blocking_reason": "cyber_authority", "status": "pending"}

# One open card takes the reads in turn: whether each changed it, then its line and its Details.
_READS = """
import { syncReviewGateItem } from '%(card)s';
let input = ''; for await (const chunk of process.stdin) input += chunk;
const record = { groupId: 'root-1', items: [] };
const changed = JSON.parse(input).map((fact) => syncReviewGateItem(record, { review_overrides: fact }));
process.stdout.write(JSON.stringify({ changed, line: record.reviewGateLine, body: record.items[0]?.body || '' }));
"""


def test_a_skill_left_on_again_reaches_the_open_card_whatever_its_clock_read(tmp_path, monkeypatch):
    """#5228: two writes can read one tick of a coarse clock (Windows), and a clock can step back. The writer keeps
    each time as its clock read it and counts a seen skill's repeat in ``again`` in the same write; the real card
    takes each newer read, the outcome of another call in between, and refuses a repeated or older one, such as the
    live copy the outcome's event carried, arriving late."""
    import ouroboros.review_overrides as overrides
    from ouroboros.tools.registry import ToolContext

    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="root-1")  # the writer reads no repository
    seed_result(ctx.drive_root, "root-1", {"status": "running"})
    tick, back = "2026-12-01T10:00:00.000001+00:00", "2026-12-01T09:59:00+00:00"
    clock = [tick]
    monkeypatch.setattr(overrides, "utc_now_iso", lambda: clock[0])
    reads = []
    for step in ("first", "outcome", "door", "reason"):
        if step == "outcome":
            _decide(ctx, "critical_findings")
        else:
            if step == "reason":
                clock[0] = back  # the clock stepped back
            overrides.note_skill_over_review(ctx, "weather", _UNREVIEWED if step == "reason" else _PROBLEMS,
                                             "after_review" if step == "first" else "turned_on")
        reads.append(copy.deepcopy(_fact(ctx.drive_root, "root-1")))
    skills = reads[-1]["skills"]
    assert (skills["count"], skills["again"], skills["seen"]) == (1, 2, ["weather"])
    assert [read["skills"]["latest"]["at"] for read in reads] == [tick, tick, tick, back], "each time as its clock read"
    assert reads[-1]["latest"]["at"] == tick, "the outcome read the same tick"
    late = _events(ctx)[-1]["review_overrides"]  # the outcome's live copy, the second read
    assert late == reads[1]
    seen = _app_lines([*reads, reads[-1], late], _READS)
    assert seen["changed"] == [True, True, True, True, False, False]
    assert seen["line"] == card_line(reads[-1]) == (
        'Review: FAIL or no verdict 1× (latest: critical findings) · skill "weather" left on with no review verdict')
    assert seen["body"].endswith('\nOuroboros turned on skill "weather" although no review passed its current files.')


def test_the_app_line_is_the_python_line_for_every_recorded_part_and_for_none():
    """``card_line`` and ``reviewGateLine`` say the same line for one fact: each part only when recorded (an old field
    with no ``continued`` or ``landed`` shows no zero), the author's reason cut at the same character, a non-ASCII
    one too, a skill left on over its review named alone and counted when several, and nothing for an absent or
    malformed fact."""
    latest = {"at": "2026-11-12T10:00:00+00:00", "reason": "critical_findings", "task_id": "w", "text": "finding"}
    author = {"at": "2026-11-12T10:01:00+00:00", "disposition": "accepted", "rationale": "the lock order is intended",
              "reason": "review_quorum", "record_id": "rec-1"}
    landed = {"count": 2, "latest": {"sha": "f" * 40, "at": "2026-11-12T10:02:00+00:00"}}
    facts = [
        {"count": 3, "latest": {**latest, "reason": "review_quorum"}}, {"count": 12}, {"count": 2, "continued": {}},
        {"count": 3, "latest": latest, "continued": {"count": 1, "latest": author}, "landed": landed},
        {"continued": {"count": 2, "latest": {**author, "rationale": "y" * 300}}, "landed": {"count": 1}},
        {"continued": {"count": 1, "latest": {**author, "rationale": "\U0001f642" * 100}}},
        {"continued": {"count": 1, "latest": {"disposition": "deferred"}}}, {"continued": {"count": 1, "latest": {
            "rationale": "why"}}}, {"continued": {"count": 1}}, {"landed": landed},
        None, {}, {"count": 0}, {"count": "3"}, {"count": True}, {"continued": {"count": 0}, "landed": {}}, "fact",
    ]
    skill = {"skill": "weather", "reason": "review_problems", "door": "turned_on", "at": "2026-11-15T10:00:00+00:00"}
    facts += [{"skills": {"count": 1, "latest": skill, "seen": ["weather"]}},
              {"skills": {"count": 1, "latest": {**skill, "reason": "no_review_verdict"}}},
              {"count": 1, "latest": latest, "skills": {"count": 3, "latest": {**skill, "skill": "calendar"}}},
              {"skills": {"count": 1}}, {"skills": {"count": 0, "latest": skill}}]
    edges = "\x1c\x85﻿\xa0 \t"  # the cut drops only ASCII space and control space, in both twins (REV6 A3)
    facts += [{"continued": {"count": 1, "latest": {"rationale": "a" * 78 + edge + "b" * 10}}} for edge in edges]
    expected = [
        "Review: FAIL or no verdict 3× (latest: review quorum)", "Review: FAIL or no verdict 12× (latest: unknown)",
        "Review: FAIL or no verdict 2× (latest: unknown)",
        'Review: FAIL or no verdict 3× (latest: critical findings) · author continued 1× (latest: accepted — "the lock '
        'order is intended") · landed over it: 2 commits',
        f'Review: author continued 2× over review quorum (latest: accepted — "{"y" * 79}…") · landed over it: 1 commit',
        f'Review: author continued 1× over review quorum (latest: accepted — "{chr(0x1f642) * 79}…")',
        "Review: author continued 1× (latest: deferred)", 'Review: author continued 1× (latest: "why")',
        "Review: author continued 1×", "Review: landed over a FAIL or no verdict: 2 commits", *[""] * 7,
        'Review: skill "weather" left on over review problems', 'Review: skill "weather" left on with no review verdict',
        'Review: FAIL or no verdict 1× (latest: critical findings) · 3 skills left on over review problems or no verdict '
        '(latest: "calendar")', 'Review: skill "unknown" left on over review problems or no verdict', "",
        *[f'Review: author continued 1× (latest: "{"a" * 78}{edge}…")' for edge in edges[:4]],
        *['Review: author continued 1× (latest: "' + "a" * 78 + '…")'] * 2,
    ]
    lines = [card_line(fact) for fact in facts]
    assert lines == expected
    assert _app_lines(facts) == lines, "the app's line is the Python line"
    assert all("Blocking" not in line for line in lines)


_CARD_ON_LOAD = """
import { installDom, PREVIEW_SCOPE, restoreDom, walkCard } from '%(fixture)s';
import { createChatInstance } from '%(chat)s';
let input = ''; for await (const chunk of process.stdin) input += chunk;
const pages = JSON.parse(input);  // the rows of each history read, in turn
let messages = pages[0];
const reads = [];
const { prior, mount } = installDom(async (url) => ({ ok: true, json: async () => {
    if (String(url).startsWith('/api/tasks/')) reads.push(String(url));
    return String(url).startsWith('/api/chat/history') ? { messages, profile_scope: PREVIEW_SCOPE } : { active_direct_turns: [] };
} }));
const instance = createChatInstance({ ws: { on() { return () => {}; }, isConnected: () => true, send() {} },
    state: { activePage: 'chat', projectChatIds: new Set(), unreadCount: 0 }, updateUnreadBadge() {},
    stateSnapshots: { begin: () => ({ generation: 1, requestedAt: Date.now() }),
        gate() { return Promise.resolve(this.begin()); }, isCurrent: () => true, apply() {} },
    chatId: 1, idPrefix: 'chat', mountEl: mount });
const card = (id) => walkCard(globalThis.document.byId.get('chat-messages'), id);
const meta = (id) => card(id)?.querySelector('[data-live-meta]')?.innerHTML ?? null;
const gate = [];
let first = null;
for (const [index, page] of pages.entries()) {
    messages = page;
    await instance.refreshHistory({ revision: index + 1 });
    first ??= card('gate-work');
    gate.push(meta('gate-work'));
}
const painted = { gate, sameCard: Boolean(first) && card('gate-work') === first, plain: meta('plain-work'), reads,
    finished: ['gate-work', 'plain-work'].map((id) => card(id)?.dataset.finished === '1') };
instance.destroy(); restoreDom(prior);
process.stdout.write(JSON.stringify(painted));
"""


@pytest.mark.parametrize("finished", [True, False], ids=["finished", "running"])
def test_a_page_load_shows_a_works_field_from_the_history_endpoint(tmp_path, monkeypatch, finished):
    """The real history endpoint carries the work's fact on its row and the real card paints the Python line before
    Details, every recorded part of it, with no detail read, for a finished and a running work; a work without
    decisions shows nothing. Without it the line is absent. #5228: a skill left on twice counts once, with its repeat
    in ``again``, timed by the writer's own UTC clock; while the work runs, the next history read brings a further
    repeat that keeps the count, and the same card redraws its line."""
    import asyncio
    import shutil
    from pathlib import Path

    from ouroboros import dialogue_store, review_overrides
    from ouroboros.agent_task_pipeline import _store_task_result
    from ouroboros.gateway.history import make_chat_history_endpoint
    from ouroboros.post_task_checkpoint import set_root_post_task_checkpoint
    from ouroboros.post_task_synthesis import _record_task_facts
    from ouroboros.task_results import STATUS_SCHEDULED, write_task_result
    from ouroboros.utils import utc_now_iso

    ctx = _make_ctx(tmp_path)
    root = ctx.drive_root
    env = SimpleNamespace(drive_root=root, repo_dir=ctx.repo_dir)
    tick, back = "2026-12-01T10:00:00.000001+00:00", "2026-12-01T09:59:00+00:00"

    def leave_on(gate, door, at):
        with monkeypatch.context() as clock:
            clock.setattr(review_overrides, "utc_now_iso", lambda: at)
            note_skill_over_review(ctx, "weather", gate, door)

    for task_id in ("gate-work", "plain-work"):
        task = {"id": task_id, "type": "task", "chat_id": 1}
        write_task_result(root, task_id, STATUS_SCHEDULED, chat_id=1, root_task_id=task_id,
                          result="Task accepted and scheduled.")
        # The work's progress row, as the message bus stores it: the card the page load draws.
        dialogue_store.append(root, "progress", {"ts": utc_now_iso(), "type": "send_message", "task_id": task_id,
                                                 "is_progress": True, "direction": "out", "chat_id": 1,
                                                 "text": "Changing my body", "content": "Changing my body",
                                                 "role": "assistant", "system_type": ""})
        if task_id == "gate-work":
            ctx.task_id = task_id
            _decide(ctx, "critical_findings", "[CRITICAL] tests_affected: the new refusal path has no test")
            ctx._author_commit_source = SimpleNamespace(review_override_reason="critical_findings", review_record_id="r")
            ctx._author_commit_record = {"disposition": "accepted", "rationale": "The lock order is intended."}
            note_author_continuation(ctx, ctx._author_commit_record)
            note_override_landing(ctx, "f" * 40)
            for door in ("after_review", "turned_on"):  # the same skill left on twice
                leave_on(_PROBLEMS, door, tick)
        if not finished:
            continue
        _store_task_result(env, task, "Done.", {"rounds": 1, "cost": 0}, {"tool_calls": []})
        _record_task_facts(env, task, {"rounds": 1}, {"tool_calls": []}, root / "logs")
        set_root_post_task_checkpoint(env, task, "completed")  # post-task synthesis settled: the work is finished
    endpoint = make_chat_history_endpoint(root)

    def history() -> list:
        response = asyncio.run(endpoint(SimpleNamespace(query_params={"chat_id": "1"})))
        return json.loads(response.body)["messages"]

    pages, facts = [history()], [_fact(root, "gate-work")]
    if not finished:  # left on again while the work runs: the next read of the page brings it
        leave_on(_UNREVIEWED, "turned_on", back)
        pages.append(history())
        facts.append(_fact(root, "gate-work"))
    node = shutil.which("node")
    assert node, "Node is required for the Python-to-web page-load witness"
    web = Path(__file__).resolve().parents[1] / "web"
    script = _CARD_ON_LOAD % {"fixture": (web / "tests" / "chat_dom_fixture.js").as_uri(),
                              "chat": (web / "modules" / "chat.js").as_uri()}
    probe = subprocess.run([node, "--input-type=module", "-e", script], input=json.dumps(pages), encoding="utf-8",
                           capture_output=True, timeout=60, check=True)
    painted = json.loads(probe.stdout)
    skills = facts[0]["skills"]
    assert (skills["count"], skills["again"], skills["seen"]) == (1, 1, ["weather"]), "one skill, its repeat counted"
    assert skills["latest"]["at"] == tick, "the stored UTC reading is unchanged on a shared tick"
    line = card_line(facts[0])
    assert line == ('Review: FAIL or no verdict 1× (latest: critical findings) · author continued 1× (latest: accepted '
                    '— "The lock order is intended.") · landed over it: 1 commit · skill "weather" left on over review '
                    'problems')
    assert line in painted["gate"][0], painted
    assert painted["plain"] is not None and "Review:" not in painted["plain"], painted
    assert painted["reads"] == [], "the page load needs no per-card detail read"
    assert painted["finished"] == [finished, finished], "the works' cards are in their real phase"
    for page, fact in zip(pages, facts):
        carried = [(m["task_id"], m["review_overrides"]) for m in page if "review_overrides" in m]
        assert carried and all(row == ("gate-work", fact) for row in carried), (
            "only the work with a decision carries its fact, as stored, on its history row")
    if not finished:
        again = facts[1]["skills"]
        assert (again["count"], again["again"], again["latest"]["reason"]) == (1, 2, "no_review_verdict")
        assert again["latest"]["at"] == back, "the later write keeps its earlier UTC reading"
        assert card_line(facts[1]) == line.replace("over review problems", "with no review verdict")
        assert card_line(facts[1]) in painted["gate"][1] and line not in painted["gate"][1], painted
        assert painted["sameCard"], "the next read redraws the same card"


@pytest.mark.parametrize("drive_state", ["retired", "custody_locked", "present"])
def test_foreign_attempt_stamp_honors_custody_lock_and_never_recreates_retired_drive(tmp_path, monkeypatch, drive_state):
    """Trigger 3 (#2901): stamping a Continue predecessor's attempt row honors ``task_custody_lock`` + existence check
    (never under a nested successor review-state lock), never recreates a retired predecessor drive, and never loses
    the deciding successor's own count, event, counter or ``continued`` decision."""
    import contextlib
    import shutil

    from ouroboros import review_ledger as rl, task_custody
    from ouroboros.review_state import CommitAttemptRecord, load_state, make_repo_key, update_state

    ctx = _make_ctx(tmp_path)
    canonical = tmp_path / "canonical"
    pred, succ = "synthetic-pred-p", "synthetic-succ-s"
    pred_root = canonical / "state" / "headless_tasks" / pred / "data"
    succ_root = canonical / "state" / "headless_tasks" / succ / "data"
    for path in (canonical, pred_root, succ_root):
        path.mkdir(parents=True, exist_ok=True)
    seed_result(canonical, pred, {"status": "completed", "root_task_id": pred})
    seed_result(canonical, succ, {"status": "running", "root_task_id": pred})
    ctx.task_id, ctx.drive_root, ctx.budget_drive_root = succ, succ_root, canonical
    ctx.task_metadata = {"root_task_id": pred}
    repo_key = make_repo_key(ctx.repo_dir)
    record_id = "rl-pred-fail"
    rl.write_record(canonical, {
        "record_id": record_id, "surface": "commit_gate", "state": "settled", "task_id": pred, "root_task_id": pred,
        "ts": "2026-11-20T10:00:00+00:00", "subject": {"root": str(ctx.repo_dir)},
        "verdict": {"aggregate": "FAIL", "reason": "critical_findings", "per_row": {"s1": "FAIL"}},
        "rows": [{"seat_id": "s1", "operation_id": "op-1", "status": "responded"}],
    })
    source = CommitAttemptRecord(
        ts="2026-11-20T10:00:00+00:00", commit_message="pred attempt", status="reviewed", phase="review_only",
        repo_key=repo_key, tool_name="commit_reviewed", task_id=pred, root_task_id=pred, attempt=1, paid=True,
        review_record_id=record_id, review_override_reason="review_late_result_pending",
    )
    update_state(pred_root, lambda state: state.record_attempt(source))
    ctx._author_commit_source = source
    ctx._author_commit_source_root = pred_root

    lock_calls = []
    real_lock = task_custody.task_custody_lock

    @contextlib.contextmanager
    def observed_lock(root, task_id, *, timeout_sec=5.0):
        lock_calls.append((root.resolve(strict=False), task_id))
        assert not (succ_root / "locks" / "advisory_review.lock").exists(), "never under S's review-state lock"
        if drive_state == "custody_locked":
            yield False
            return
        with real_lock(root, task_id, timeout_sec=timeout_sec) as locked:
            yield locked

    monkeypatch.setattr(task_custody, "task_custody_lock", observed_lock)
    if drive_state == "retired":
        shutil.rmtree(pred_root)

    decision = {"disposition": "accepted", "rationale": WHY}
    note_author_continuation(ctx, decision)

    assert lock_calls == [(canonical.resolve(strict=False), pred)]
    fact = _fact(canonical, pred)
    assert fact["count"] == 1 and fact["latest"]["reason"] == "critical_findings"
    assert fact["continued"]["count"] == 1 and fact["continued"]["latest"]["disposition"] == "accepted"
    assert len(_events(ctx)) == 1 and _events(ctx)[0]["block_reason"] == "critical_findings"
    assert read_json_dict(succ_root / COUNTER_REL)["count"] == 1
    if drive_state == "retired":
        assert not pred_root.exists(), "retired predecessor directory must never be recreated"
    elif drive_state == "custody_locked":
        kept = load_state(pred_root).attempts[-1]
        assert kept.review_override_reason == "review_late_result_pending", "skipped while custody lock held"
    else:
        kept = load_state(pred_root).attempts[-1]
        assert kept.review_override_reason == "critical_findings", "stamped when predecessor drive is live and unlocked"
