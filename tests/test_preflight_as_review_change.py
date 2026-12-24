"""A preflight is ``review_change(subject=worktree, surface=preflight, reviewers=[one row])``.

Decision 3A: the author's early look is the same action as any review, over the live
worktree of the system repository, with ONE enabled catalog row the author names (a
review-pool member or not) as the whole panel. The surface is part of every identity,
so a settled preflight record answers only a later preflight of the same subject,
never a ``surface=change`` wave over it (nor the commit panel); an unknown or disabled
row is refused before any wave. The ``preflight_review`` tool is a thin wrapper over
the same call, ``advisory_review`` stays its alias, and the old pipelines are gone.
"""
from __future__ import annotations

import contextlib
import importlib.util
import json
from types import SimpleNamespace

import pytest

from ouroboros import review_ledger as rl
from ouroboros.tools import commit_gate
from ouroboros.tools import preflight_review as pr
from ouroboros.tools import review_change as rc
from tests.test_git_review_preflight_gate import _roster
from tests.test_review_change_tool import Harness, _pool, h  # noqa: F401
from tests.test_review_change_end_to_end import staged_body  # noqa: F401


def _edit(harness: Harness, text: str = "preflight edit\n") -> None:
    (harness.system / "system.txt").write_text(text, encoding="utf-8")


def _look(harness: Harness, reviewer: str, **args):
    return harness.run(root="system_repo", subject="worktree", surface="preflight", reviewers=[reviewer], **args)


@pytest.mark.parametrize("member", [False, True], ids=["catalog-row", "pool-seat"])
def test_one_named_row_is_the_whole_panel(h: Harness, monkeypatch, member) -> None:  # noqa: F811
    _roster(monkeypatch)
    reviewer = _pool()[0] if member else "api-scout"
    _edit(h)
    result = _look(h, reviewer, goal="An early look")

    [call] = h.wave.calls
    assert (call.triad, call.coupling) == ([reviewer], [])
    assert (call.subject.spec.kind, call.subject.spec.surface) == ("worktree", "preflight")
    record = rl.load_record(h.drive, result["record_id"])
    assert record["surface"] == "preflight"
    assert [seat["seat_id"] for seat in record["rows"]] == [reviewer]
    assert (result["panel"]["composition"], result["panel"]["chosen_by"]) == ("composed", "ouroboros")
    assert not {"pool", "strictness", "reason_missing"} & result["panel"].keys()
    assert not {"pool", "strictness", "reason_missing"} & record["panel"].keys()


def test_first_preflight_keeps_the_input_time_through_an_edit_before_recording(h: Harness, monkeypatch):  # noqa: F811
    _roster(monkeypatch)
    _edit(h)
    read_subject = rc._read_subject
    before, after = "2026-01-01T10:00:00+00:00", "2026-01-01T10:01:00+00:00"
    clock = [before]
    monkeypatch.setattr(rc, "utc_now_iso", lambda: clock[0])

    @contextlib.contextmanager
    def edit_after_freeze(*args, **kwargs):
        with read_subject(*args, **kwargs) as frozen:
            assert not h.written
            clock[0] = after
            _edit(h, "later edit\n")
            yield frozen

    monkeypatch.setattr(rc, "_read_subject", edit_after_freeze)
    result = _look(h, "api-scout")
    subject = rl.load_record(h.drive, result["record_id"])["subject"]
    assert subject["capture_started_at"] == before
    assert "later edit" not in h.wave.calls[0].subject.diff_text


@pytest.mark.parametrize("reviewer, aggregate", [("t1", "NOT_PERFORMED"), ("t2", "PASS"), ("s1", "PASS")])
def test_preflight_delivers_one_countercheck_through_the_real_review_wave(
        staged_body, tmp_path, monkeypatch, reviewer, aggregate):  # noqa: F811
    from ouroboros.tools.review_helpers import REPO_ANTI_PATTERN_LOCK_GUARD
    from ouroboros.tools.registry import ToolContext
    from tests.test_review_change_end_to_end import GOAL, SCOPE, _brief_text, shared, substrate

    sent: list[dict] = []
    monkeypatch.setattr(substrate, "run_review_request", shared.golden_substrate(sent))
    ctx = ToolContext(repo_dir=staged_body["repo"], drive_root=tmp_path / "preflight-drive")
    result = rc.run_review_change(ctx, root="system_repo", surface="preflight", subject="worktree",
                               reviewers=[reviewer], goal=GOAL, scope=SCOPE)

    # A packet-only row receives the countercheck but cannot answer coupling.
    assert result["aggregate"] == aggregate and result["state"] == "settled", result
    assert result["per_question"]["change"] == "PASS"
    [given] = sent
    assert given["slot_id"] == reviewer
    text = _brief_text(given)
    assert text.count(REPO_ANTI_PATTERN_LOCK_GUARD.strip()) == 1
    assert "deliberate SECOND pass" not in text
    assert "Coupling affects only unchanged code outside the diff" not in " ".join(text.split())


def test_the_preflight_record_never_answers_a_change_wave_over_the_same_subject(h: Harness, monkeypatch) -> None:  # noqa: F811
    _roster(monkeypatch)
    _edit(h)
    first = _look(h, "api-scout")
    again = _look(h, "api-scout")
    assert len(h.wave.calls) == 1 and again["reused"] and again["record_id"] == first["record_id"]

    change = h.run(root="system_repo", subject="worktree", reviewers=[_pool()[0], "api-scout"], reason="Focused change check")
    assert len(h.wave.calls) == 2, "a surface=change wave over the same worktree is new paid work"
    assert change["record_id"] != first["record_id"] and not change["reused"]
    keys = {rl.load_record(h.drive, rid)["fingerprints"]["reuse_key"] for rid in (first["record_id"], change["record_id"])}
    assert len(keys) == 2

    last = _look(h, "api-scout")
    assert len(h.wave.calls) == 2 and last["record_id"] == first["record_id"], "nor the other way round"


def test_a_commit_that_reuses_an_earlier_look_names_it_and_claims_no_send(h: Harness, monkeypatch) -> None:  # noqa: F811
    from ouroboros.review_execution_projection import commit_preflight_words

    _roster(monkeypatch)
    _edit(h)
    sent, reused = (commit_gate.run_commit_preflight(h.ctx, "api-scout", commit_message="m", goal="", scope="",
                                                     review_rebuttal="") for _ in range(2))
    assert len(h.wave.calls) == 1 and "reused" not in sent and reused == {**sent, "reused": True}
    assert commit_preflight_words({"preflight": sent}) == "sent, answered"
    assert commit_preflight_words({"preflight": reused}) == "earlier look reused, answered"


@pytest.mark.parametrize("replay", ["reference", "same_subject", "row_gone"])
def test_a_free_replay_places_the_head_a_settlement_stop_cut_off(h: Harness, monkeypatch, replay) -> None:  # noqa: F811
    """A late settlement replaces the answered record, then its checkout head: a stop between them leaves the older
    look as the head. Collecting the reference again (its dispute input already saved), the same after its attempt row
    was evicted (the record alone answers, #3418), or a same-subject look returns the answer free without writing the
    record; the replay places the head, and a clean replay writes nothing."""
    from ouroboros.review_cycles import UNKNOWN_CHECKOUT
    from ouroboros.review_state import ReviewStateMutation, load_state, preflight_head_keys, update_state

    def evict(state):
        state.attempts = [row for row in state.attempts if row.review_record_id != newer["record_id"]]
        return ReviewStateMutation(None, changed=True)

    _roster(monkeypatch)
    _edit(h)
    older = _look(h, "api-scout")
    heads = rl.ledger_dir(h.drive) / rl.PREFLIGHT_HEADS_NAME
    stale = heads.read_bytes()
    _edit(h, "second edit\n")
    newer = _look(h, "api-scout")

    def collect():
        text = h.tool(review_reference=newer["review_reference"])
        return json.JSONDecoder().raw_decode(text[text.index("{"):])[0]

    def again():
        if replay == "row_gone":
            update_state(h.drive, evict)
        return _look(h, "api-scout") if replay == "same_subject" else collect()

    def head_ids():
        return {rl.latest_preflight_record(h.drive, repo_key=key)["record_id"] for key in keys}

    with_row = collect()  # saves the dispute input, which the record a late settlement replaces already holds
    heads.write_bytes(stale)  # that settlement's head write was cut off after its record was replaced
    keys = preflight_head_keys(rl.load_record(h.drive, newer["record_id"])["subject"]["root"])
    assert head_ids() == {older["record_id"]}
    index, calls = rl.index_path(h.drive).read_bytes(), len(h.wave.calls)
    revision = rl.load_record(h.drive, newer["record_id"])["revision"]
    gone = [row for row in load_state(h.drive).attempts if row.review_record_id == newer["record_id"]]
    replayed = again()
    assert (replayed["record_id"], replayed["reused"], replayed["aggregate"]) == (newer["record_id"], True,
                                                                                  newer["aggregate"])
    assert len(h.wave.calls) == calls and rl.index_path(h.drive).read_bytes() == index, "free, no new history"
    assert rl.load_record(h.drive, newer["record_id"])["revision"] == revision, "the answer is not rewritten"
    assert head_ids() == {newer["record_id"]}
    if replay == "row_gone":  # the record-only read, with the allowance a collection over the row states
        assert not [row for row in load_state(h.drive).attempts if row.review_record_id == newer["record_id"]]
        # The allowance itself, not its presence: the same work, cap and checkout (the look's saved root, never "unknown
        # checkout") and an honest lineage. ``note_paid_code_wave`` keeps no copy of a canonical row, so the evicted row
        # took its own paid trace with it; the older look's row is the work's other real paid trace and still counts.
        fact, prior = replayed.get("code_review_allowance"), with_row.get("code_review_allowance")
        assert fact and prior, (replayed.keys(), with_row.keys())
        assert fact["checkout"] == prior["checkout"] != UNKNOWN_CHECKOUT, (fact["checkout"], prior["checkout"])
        assert {key: fact.get(key) for key in ("scope", "root_task_id", "continues", "cap", "cap_source", "lineage")} == {
            key: prior.get(key) for key in ("scope", "root_task_id", "continues", "cap", "cap_source", "lineage")}
        assert "lineage" not in fact and not fact.get("floor"), fact
        [row] = gone
        assert fact["paid"] == prior["paid"] - int(row.paid) >= 1, (fact, prior, row.paid)
        assert fact["checkout_paid"] == prior["checkout_paid"] - int(row.paid), (fact, prior)
    placed = heads.stat().st_ino, heads.read_bytes()
    again()
    assert (heads.stat().st_ino, heads.read_bytes()) == placed, "a clean replay writes nothing"


@pytest.mark.parametrize("enabled", [False, None], ids=["disabled", "unknown"])
def test_an_unknown_or_disabled_row_is_refused_before_any_wave(h: Harness, monkeypatch, enabled) -> None:  # noqa: F811
    if enabled is not None:
        _roster(monkeypatch, enabled=enabled)
    _edit(h)
    text = h.tool(root="system_repo", subject="worktree", surface="preflight", reviewers=["api-scout"])
    assert text.startswith("⚠️ TOOL_ARG_ERROR (review_change): ") and "is not an enabled catalog row" in text
    assert h.wave.calls == [] and h.written == {}


def test_an_unparseable_answer_is_performed_never_a_pass(h: Harness, monkeypatch) -> None:  # noqa: F811
    _roster(monkeypatch)
    _edit(h)
    h.wave.status = "parse_failure"
    fact = commit_gate.run_commit_preflight(h.ctx, "api-scout", commit_message="m", goal="", scope="", review_rebuttal="")
    assert fact["status"] == "performed" and fact["record_id"] and fact["aggregate"] != rl.VERDICT_PASS
    assert fact["answered"] is False, "a look sent without a readable answer is no answered look"
    [seat] = rl.load_record(h.drive, fact["record_id"])["rows"]
    assert seat["seat_id"] == "api-scout" and seat["status"] == "parse_failure"


@pytest.mark.parametrize(("row", "status", "words", "answered"), [
    ({"operation_state": "pending_dispatch", "owner_pause_preparing": True},
     "not_performed", "review paused before sending", False),
    ({"status": "skipped"}, "not_performed", "review prepared but not sent", False),
    ({"operation_state": "pending_dispatch"}, "dispatch_unknown", "review dispatch unconfirmed", False),
    ({"operation_state": "in_flight"}, "dispatch_unknown", "review dispatch unconfirmed", False),
    ({"operation_state": "in_flight", "physical_dispatch_observed": True},
     "performed", "review sent, no readable answer recorded", False),
    ({"operation_state": "error", "status": "error", "physical_dispatch_observed": True},
     "performed", "review sent, no readable answer recorded", False),
    ({"operation_state": "settled", "status": "responded"}, "performed", "Reviewed diff digest", True),
])
def test_inline_and_public_preflight_read_the_same_seat(monkeypatch, row, status, words, answered):
    from ouroboros import merge_receipts as receipts

    record = {"state": "settled" if answered else "pending", "record_id": "rl-example",
              "rows": [row], "verdict": {"aggregate": "PASS" if answered else "NOT_PERFORMED"},
              "subject": {"kind": "worktree", "diff_sha": "1" * 64}}
    monkeypatch.setattr(rc, "run_review_change", lambda *a, **kw: {**record, "aggregate": record["verdict"]["aggregate"]})
    ctx = SimpleNamespace(emit_progress_fn=lambda *a: None)
    fact = commit_gate.run_commit_preflight(ctx, "reader", commit_message="m", goal="", scope="", review_rebuttal="")
    assert (fact["status"], fact["record_id"], fact.get("answered", False)) == (status, record["record_id"], answered)
    if row.get("owner_pause_preparing"):
        assert fact["reason"] == "paused_before_send"
    assert commit_gate._review_preflight_facts(SimpleNamespace(_commit_preflight=fact)) == fact
    monkeypatch.setattr(rl, "load_record", lambda *a: record)
    portable = receipts.load_review_record(None, record["record_id"])
    body = receipts.public_block({"receipt_id": "example", "requested": {"method": "merge", "expected_head_sha": ""},
                                  "review": {"record": portable}})
    assert words in body and ("Reviewed diff digest" in body) == answered
    assert ("Prepared diff digest" in body) != answered


@pytest.mark.parametrize(("fact", "expected"), [
    ({"status": "skipped"}, "skipped"),
    ({"status": "performed", "answered": True}, "sent, answered"),
    ({"status": "performed", "answered": False}, "sent, no readable answer"),
    ({"status": "performed", "answered": True, "reused": True}, "earlier look reused, answered"),
    ({"status": "performed", "answered": True, "reused": 1}, "sent, answered"),  # only the typed fact is read
    ({"status": "not_performed", "reason": "paused_before_send"}, "not performed (paused before send)"),
    # Before ``answered`` was kept, ``performed`` also named a refusal and a failed call.
    ({"status": "performed", "aggregate": "PASS"}, "sent or an earlier look reused, answered"),
    ({"status": "performed", "aggregate": "FAIL"}, "sent or an earlier look reused, answered"),
    ({"status": "performed", "aggregate": "NOT_DISPATCHED"}, "not performed"),
    ({"status": "performed", "aggregate": "NOT_PERFORMED"}, "dispatch unconfirmed"),
    ({"status": "performed", "aggregate": "", "error": "RuntimeError: wave crashed"}, "dispatch unconfirmed"),
    (None, "not recorded"),
])
def test_commit_preflight_tracks_a_separate_public_fact(monkeypatch, fact, expected):
    from ouroboros import merge_receipts as receipts, review_projection

    record = {"surface": "commit_gate", "record_id": "rl-test", "state": "settled", "rows": [],
              "subject": {"kind": "index"}, "verdict": {"aggregate": "PASS"}}
    if fact is not None:
        record["preflight"] = {**fact, "reviewer": "sensitive-reviewer", "record_id": "private-look"}
    monkeypatch.setattr(rl, "load_record", lambda *a: record)
    portable = receipts.load_review_record(None, record["record_id"])
    assert review_projection.ledger_record_panel(record)["preflight_detail"] == expected
    body = receipts.public_block({"receipt_id": "example", "requested": {"method": "merge", "expected_head_sha": ""},
                                 "review": {"record": portable}})
    assert f"Commit preflight: {expected}." in body
    assert "sensitive-reviewer" not in body and "private-look" not in body


def test_a_crashed_look_keeps_its_unknown_dispatch_and_cause_and_budget_stops_propagate(monkeypatch) -> None:
    from ouroboros.usage_accounting import BudgetExceeded

    ctx = SimpleNamespace(emit_progress_fn=lambda *a: None)
    monkeypatch.setattr(rc, "run_review_change", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("wave crashed")))
    fact = commit_gate.run_commit_preflight(ctx, "api-scout", commit_message="m", goal="", scope="", review_rebuttal="")
    assert fact == {"status": "dispatch_unknown", "record_id": "", "reviewer": "api-scout", "reason": "failed",
                    "error": "RuntimeError: wave crashed"}
    monkeypatch.setattr(rc, "run_review_change", lambda *a, **kw: (_ for _ in ()).throw(BudgetExceeded("no funds")))
    with pytest.raises(BudgetExceeded):
        commit_gate.run_commit_preflight(ctx, "api-scout", commit_message="m", goal="", scope="", review_rebuttal="")


@pytest.mark.parametrize(("raised", "reason"), [
    ("REVIEWER_UNKNOWN: reviewer 'api-scout' is not an enabled catalog row (disabled)", "reviewer_unknown"),
    ("root=system_repo does not resolve here: gone", "tool_arg_error"),
], ids=["coded", "uncoded"])
def test_a_typed_argument_refusal_is_not_performed_never_an_unconfirmed_dispatch(monkeypatch, raised, reason) -> None:
    """The row can be disabled while the commit's tests run: the panel is then refused with a typed argument error
    before any reviewer is paid, so nothing may have been sent. Any other failure keeps its unknown dispatch (above)."""
    from ouroboros.review_execution_projection import commit_preflight_words

    ctx = SimpleNamespace(emit_progress_fn=lambda *a: None, _review_advisory=[])
    monkeypatch.setattr(rc, "run_review_change",
                        lambda *a, **kw: (_ for _ in ()).throw(rc.ReviewChangeArgumentError(raised)))
    fact = commit_gate.run_commit_preflight(ctx, "api-scout", commit_message="m", goal="", scope="", review_rebuttal="")
    assert fact == {"status": "not_performed", "record_id": "", "reviewer": "api-scout", "reason": reason}
    assert ctx._review_advisory == [f"Preflight by api-scout was not performed: {raised}"]
    assert commit_preflight_words({"preflight": fact}) == f"not performed ({reason.replace('_', ' ')})"


@pytest.mark.parametrize("returned, reason", [
    ({"record_id": "rl-refused", "aggregate": rl.VERDICT_NOT_DISPATCHED,
      "dispatch_refusal": {"kind": "review_wave_budget_insufficient", "message": "no wave fits the budget"}},
     "review_wave_budget_insufficient"),
    ({"record_id": "rl-unsent", "aggregate": rl.VERDICT_NOT_DISPATCHED}, "not_dispatched"),
], ids=["refused_for_budget", "never_sent"])
def test_a_look_refused_before_sending_is_not_performed_with_its_reason(monkeypatch, returned, reason) -> None:
    ctx = SimpleNamespace(emit_progress_fn=lambda *a: None, _review_advisory=[])
    monkeypatch.setattr(rc, "run_review_change", lambda *a, **kw: dict(returned))
    fact = commit_gate.run_commit_preflight(ctx, "api-scout", commit_message="m", goal="", scope="", review_rebuttal="")
    assert fact == {"status": "not_performed", "record_id": returned["record_id"], "reviewer": "api-scout",
                    "reason": reason}
    [note] = ctx._review_advisory
    assert note.startswith("Preflight by api-scout was not performed: ")


@pytest.mark.parametrize(("row", "status"), [
    ({"operation_state": "settled", "status": "responded"}, "performed"),
    ({"status": "skipped"}, "not_performed"),
    ({"operation_state": "pending_dispatch"}, "dispatch_unknown"),
])
def test_a_looks_failed_host_preparation_rides_its_fact_as_the_bare_code(monkeypatch, row, status) -> None:
    """#5353: the named row's start could not prepare its scratch (DELEGATED_ADMISSION §2). Whatever the look came to,
    this call's fact keeps its seat's bare code, never the detail; the advisory notes, committed as findings, never."""
    answered = status == "performed"
    seat = {**row, "seat_id": "reader", "service_gap": "scratch_unavailable: /private/held-scratch"}
    monkeypatch.setattr(rc, "run_review_change", lambda *a, **kw: {
        "record_id": "rl-look", "state": "settled" if answered else "pending", "rows": [seat],
        "aggregate": "PASS" if answered else "NOT_PERFORMED"})
    ctx = SimpleNamespace(emit_progress_fn=lambda *a: None, _review_advisory=[])
    fact = commit_gate.run_commit_preflight(ctx, "reader", commit_message="m", goal="", scope="", review_rebuttal="")
    assert (fact["status"], fact["service_gap"]) == (status, "scratch_unavailable")
    assert commit_gate._review_preflight_facts(SimpleNamespace(_commit_preflight=fact)) == fact
    assert "held-scratch" not in json.dumps(fact) and not any("scratch" in note for note in ctx._review_advisory)


# --- the ``preflight_review`` tool -----------------------------------------------------

def _ctx(tmp_path):
    return SimpleNamespace(repo_dir=tmp_path, drive_root=tmp_path, task_id="t", emit_progress_fn=lambda *a: None)


def test_the_tool_is_review_change_with_the_one_named_row(tmp_path, monkeypatch) -> None:
    _roster(monkeypatch)
    calls = []
    monkeypatch.setattr(rc, "_handle_review_change", lambda ctx, **kw: calls.append(kw) or "the record")
    ctx = _ctx(tmp_path)
    assert pr._handle_preflight_review(ctx, reviewer="api-scout", commit_message="fix: x", scope="s",
                                       review_rebuttal="r") == "the record"
    pr._handle_preflight_review(ctx, reviewer=" api-scout ", commit_message="fix: x", goal="the goal")
    base = dict(root="system_repo", subject="worktree", surface="preflight", reviewers=["api-scout"])
    assert calls == [{**base, "goal": "fix: x", "scope": "s", "review_rebuttal": "r"},
                     {**base, "goal": "the goal", "scope": "", "review_rebuttal": ""}]


@pytest.mark.parametrize("reviewer, needle", [("", "reviewer is required"), ("nobody", "is not an enabled catalog row")])
def test_the_tool_refuses_without_an_enabled_row(tmp_path, monkeypatch, reviewer, needle) -> None:
    monkeypatch.setattr(rc, "_handle_review_change", lambda *a, **kw: pytest.fail("no wave without an enabled row"))
    text = pr._handle_preflight_review(_ctx(tmp_path), reviewer=reviewer, commit_message="m")
    assert text.startswith("⚠️ TOOL_ARG_ERROR (preflight_review): ") and needle in text
    assert text.endswith("No reviewer was dispatched.")


def test_deterministic_only_is_the_free_diagnostics_and_never_a_wave(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(rc, "_handle_review_change", lambda *a, **kw: pytest.fail("deterministic_only pays no reviewer"))
    monkeypatch.setattr(commit_gate, "release_diagnostics", lambda ctx, paths, source: {"source": source, "paths": paths})
    out = json.loads(pr._handle_preflight_review(_ctx(tmp_path), deterministic_only=True, source="index", paths=["VERSION"]))
    assert out == {"source": "index", "paths": ["VERSION"]}


def test_advisory_review_is_an_alias_of_the_same_wrapper() -> None:
    entries = {entry.name: entry for entry in pr.get_tools()}
    assert set(entries) == {"preflight_review", "advisory_review", "review_status"}
    alias, tool = entries["advisory_review"], entries["preflight_review"]
    assert alias.alias_for == "preflight_review" and alias.handler is tool.handler is pr._handle_preflight_review
    assert alias.schema["parameters"] == tool.schema["parameters"]
    assert tool.timeout_sec == alias.timeout_sec == rc._review_change_tool_timeout_sec()
    assert "skip_tests" not in tool.schema["parameters"]["properties"], "the wrapper runs no tests"


def test_the_pipelines_are_gone_and_the_wrapper_is_registered_once() -> None:
    from ouroboros.tools.registry_core import ToolRegistry

    for name in ("claude_advisory_review", "preflight_review_run", "preflight_review_prompt"):
        assert importlib.util.find_spec(f"ouroboros.tools.{name}") is None, name
    modules = ToolRegistry._FROZEN_TOOL_MODULES
    assert modules.count("preflight_review") == 1
    assert not {"claude_advisory_review", "preflight_review_run"} & set(modules)
