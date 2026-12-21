"""Both parts of the existing review brief preserve supplied dispute facts."""
import hashlib
import json
from copy import deepcopy
from pathlib import Path

import pytest

from tests.test_review_change_end_to_end import staged_body as _staged_body
from tests._source_store_helpers import delete_source

staged_body = _staged_body


def _rounds():
    return [
        {"attempt": 1, "subject": {"diff_sha": "old-diff"}, "verdict": "FAIL",
         "critical": [{"item": "parser", "reason": "Original objection", "recommendation": "Use a database"}],
         "author_disposition": {"decision": "reject", "rationale": "The bounded file is the accepted scope."},
         "reviewer_outputs": [{"slot_id": "old-seat", "raw_text": "I disagree because atomic writes need a proof."}]},
        {"attempt": 2, "subject": {"diff_sha": "middle-diff"}, "verdict": "PASS",
         "advisory": [{"item": "naming", "reason": "Check the spelling"}]},
        {"attempt": 3, "subject": {"diff_sha": "new-diff"}, "verdict": "FAIL",
         "critical": [{"item": "parser", "reason": "Consider a database again"}],
         "review_rebuttal": "Now multiple writers are required; reconsider the earlier scope."},
    ]


@pytest.mark.parametrize("route,retrieves,structured", [
    pytest.param("api_chat", False, False, id="api_chat-False"),
    pytest.param("api_chat", True, False, id="api_chat-True"),
    pytest.param("agent_session", True, False, id="agent_session-True"),
    pytest.param("api_chat", False, True, id="api_chat-False-structured"),
    pytest.param("agent_session", True, True, id="agent_session-True-structured"),
])
def test_public_packet_and_two_part_brief_keep_all_supplied_arguments(staged_body, tmp_path, monkeypatch, route, retrieves, structured):
    from ouroboros import reviewer_window, capability_evidence
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.review_admission import build_two_part_brief
    from ouroboros.tools.review_subject import ReviewSubjectSpec, freeze_subject

    # Every capability answer is local; this test assembles inputs and dispatches nothing.
    monkeypatch.setattr(reviewer_window, "reviewer_context_window", lambda *a, **k: 1_000_000)
    monkeypatch.setattr(capability_evidence, "probe", lambda *a, **k: None)
    root = Path(staged_body["repo"])
    ctx = ToolContext(repo_dir=root, drive_root=tmp_path / "data")
    frozen = freeze_subject(ctx, ReviewSubjectSpec(root_kind="system_repo", root=str(root), kind="index",
                                                 governance_root=str(root), surface="change", layer="body"))
    history = _rounds()
    if structured:
        for wave in history:
            wave["verdict"] = {"aggregate": wave["verdict"], "advisory_findings": [
                {"item": "diagnostic", "reason": "Structured verdict evidence stays visible."}]}
    original_history = deepcopy(history)
    coupling = [{"verdict": "FAIL", "blocked": True, "summary": "The coupling rationale stays visible.",
                 "critical_findings": [{"item": "contract", "reason": "Reader mismatch"}],
                 "author_disposition": {"decision": "reject", "rationale": "The reader is migrated together."}}]
    brief = build_two_part_brief(
        frozen, {"slot_id": "fresh", "model": "fake/reviewer", "route": route, "retrieves": retrieves},
        drive_root=ctx.drive_root, task_id="test-task", review_history=history, coupling_history=coupling,
        owner_words="Owner chose file storage for this scope; that approval excludes a database service.")
    text = brief["system"]
    for value in ("The bounded file is the accepted scope.", "I disagree because atomic writes need a proof.",
                  "Use a database", "Check the spelling", "Now multiple writers are required", "old-diff", "new-diff",
                  "approval excludes a database service"):
        assert value in text
    assert history == original_history
    if structured:
        assert "Structured verdict evidence stays visible." in text
    assert brief["parts"] == (["change", "coupling"] if retrieves else ["change"])
    if retrieves:
        assert "The reader is migrated together." in text
        assert "The coupling rationale stays visible." in text
    assert "An author's rejection is not reviewer agreement" in text


def test_failed_and_open_seat_notes_reach_the_next_round(tmp_path):
    """The ledger keeps a refusal as `failure` and an open seat's note as historical `pending`; history reads both."""
    from ouroboros import review_ledger as ledger
    from ouroboros.review_history import review_dispute_history
    from tests.test_review_ledger import BOTH, _facts, _raw

    refusal = "Engine refusal: measured 940000 characters; limit 900000 characters"
    note = "Timeout at dispatch; the physical review operation is still in flight."
    raws = [_raw("ok", "m1", parts=BOTH, raw_text="Received answer\nEND"),
            _raw("refused", "m2", "error", parts=BOTH, raw_text="", error=refusal),
            _raw("open", "m3", "timeout", parts=BOTH, raw_text=note, operation_id="op", operation_state="in_flight")]
    rid = ledger.write_record(tmp_path, ledger.build_commit_gate_record(_facts(raws), drive_root=tmp_path))["record_id"]

    def seats(labels=None):
        history = review_dispute_history(drive_root=tmp_path, repo_root="/nowhere", task_id="task-1", previous_records=[rid])
        assert not [gap for gap in history["gaps"] if "binding is absent" in gap["reason"]], history["gaps"]
        if labels is not None:
            from ouroboros.review_history_view import review_index_view
            labels.extend(sorted(entry["what"].split(" in record ")[0]
                                 for entry in review_index_view(history, "commit")["addresses"].values() if " of seat " in entry["what"]))
        return {seat["seat_id"]: (seat["response"]["source"]["role"], seat["response"]["text"])
                for seat in history["rounds"][0]["reviewers"]}

    labels = []
    assert seats(labels) == {"ok": ("response", "Received answer\nEND"), "refused": ("failure", refusal), "open": ("pending", note)}
    assert labels == ["answer of seat ok (m1)", "failure note of seat refused (m2)", "pending note of seat open (m3)"]
    ledger.settle_from_collected(tmp_path, rid, [_raw("open", "m3", parts=BOTH, raw_text="Late answer\nEND", operation_id="op")])
    assert seats()["open"] == ("response", "Late answer\nEND"), "a received answer outranks its stale note"
    # Records of the earlier writer named every text `response`, in write order: the newest is the answer.
    stale = ledger.retain_text_source(tmp_path, "task-1", record_id=rid, seat_id="ok", role="response",
                                      part="change,coupling", text=note)
    ledger.revise_record(tmp_path, rid, lambda r: {**r, "rows": [
        {**row, "source_refs": [stale, *row["source_refs"]]} if row["seat_id"] == "ok" else row for row in r["rows"]]})
    assert seats()["ok"] == ("response", "Received answer\nEND")


@pytest.mark.parametrize(("structured", "route", "retrieves"), [
    pytest.param(False, "agent_session", True, id='scalar-agent_session-True'),
    pytest.param(True, "api_chat", False, id='structured-api_chat-False'),
])
def test_supplied_source_bound_answers_keep_scalar_or_structured_verdict(staged_body, tmp_path, monkeypatch, route, retrieves, structured):
    import json
    from ouroboros import capability_evidence, reviewer_window, review_ledger, review_history_view
    from ouroboros.review_history import review_dispute_history
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.review_admission import build_two_part_brief
    from ouroboros.tools.review_subject import ReviewSubjectSpec, freeze_subject

    monkeypatch.setattr(reviewer_window, "reviewer_context_window", lambda *a, **k: 1_000_000)
    monkeypatch.setattr(capability_evidence, "probe", lambda *a, **k: None)
    root = Path(staged_body["repo"])
    ctx = ToolContext(repo_dir=root, drive_root=tmp_path / "data", task_id="test-task")
    frozen = freeze_subject(ctx, ReviewSubjectSpec(root_kind="system_repo", root=str(root), kind="index",
                                                 governance_root=str(root), surface="change", layer="body"))
    finding = {"item": "parser", "reason": "Exact retained critic argument.", "severity": "critical", "verdict": "FAIL"}
    answer = {"status": "responded", "verdict": "FAIL", "findings": [finding], "critical": 1, "coverage": "n/a"}
    raw = json.dumps(answer)
    source = review_ledger.retain_text_source(ctx.drive_root, ctx.task_id, record_id="prior-record",
        seat_id="old-seat", role="response", part="change", text=raw)
    assert source["status"] == "retained"
    history = [{"review_record_id": "prior-record", "verdict":
        {"aggregate": "FAIL", "critical_findings": [finding]} if structured else "FAIL",
        "reviewers": [{"seat_id": "old-seat", "answers": {"change": answer},
                       "response": {"text": raw, "source": source}}]}]
    original = deepcopy(history)
    brief = build_two_part_brief(frozen,
        {"slot_id": "fresh", "model": "fake/reviewer", "route": route, "retrieves": retrieves},
        drive_root=ctx.drive_root, task_id=ctx.task_id, review_history=history)
    assert "Exact retained critic argument." in brief["system"] and "old-seat" in brief["system"]
    assert brief["parts"] == (["change", "coupling"] if retrieves else ["change"])
    assert history == original and review_ledger.read_source(ctx.drive_root, ctx.task_id, source).decode("utf-8") == raw
    # The reader itself makes this supplied answer a source-bound decision.
    dispute = review_dispute_history(history, drive_root=ctx.drive_root, repo_root=root, task_id=ctx.task_id)
    binding = review_history_view.decision_entries(dispute)[0]["bound_decision"]
    assert binding is not None
    projected, notes, gaps = review_history_view.project_decision_notes(dispute, [
        {"bound_decision": binding, "remark": "Parser concern.", "reason": "Keep its exact retained argument."}])
    assert notes and not gaps
    if structured:
        assert projected["rounds"][0]["verdict"]["aggregate"] == "FAIL"
        assert "authored_view" in projected["rounds"][0]["verdict"]["critical_findings"][0]
    else:
        assert projected["rounds"][0]["verdict"] == "FAIL"
    assert projected["rounds"][0]["reviewers"][0]["answers"]["change"]["critical"] == 1
    assert "authored_view" in projected["rounds"][0]["reviewers"][0]["answers"]["change"]["findings"][0]


# ------------------------------------------------- change since earlier reviews


def _recording_seam(monkeypatch, briefs: list, sends: list, answer=None):
    """The golden physical send under the real custody layer, keeping what each seat was given."""
    import ouroboros.review_substrate as substrate
    from tests import _contributor_packet_shared as shared

    seam = shared.golden_physical_seam(sends, answer=answer)

    def run_slot(self, request, slot, **kwargs):
        briefs.append({"slot_id": slot.slot_id, "messages": [dict(m) for m in request.messages],
                       "session_task": request.session_task})
        return seam(self, request, slot, **kwargs)

    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", run_slot)


def _comparison(ctx, result) -> dict:
    from ouroboros import review_ledger

    return review_ledger.load_record(ctx.drive_root, result["record_id"])["brief"]["dispute_input"].get("comparison")


def _shown_to_every_seat(briefs: list, comparison: dict) -> None:
    from ouroboros.review_history_brief import render_comparison
    from tests.test_review_change_end_to_end import _brief_text

    text = render_comparison(comparison)
    assert text and sorted(brief["slot_id"] for brief in briefs) == ["s1", "t1", "t2"]
    assert all(_brief_text(brief).count(text) == 1 for brief in briefs)  # packet, native and session alike


def test_a_later_review_is_shown_what_changed_since_the_reviews_this_task_bound_on_this_checkout(tmp_path, monkeypatch):
    """Nothing earlier: no comparison at all. The same bytes asked again: the earlier review
    is named as the same subject, not skipped. Then a real change: its paths and an excerpt.
    Each earlier verdict is a label about its own bytes; the whole subject stays reviewed."""
    from ouroboros.tools.review_change import run_review_change
    from tests import _contributor_packet_shared as shared
    from tests.test_review_change_end_to_end import _brief_text, _foreign_project

    ctx, project = _foreign_project(tmp_path, monkeypatch)
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "10")
    briefs, sends = [], []
    _recording_seam(monkeypatch, briefs, sends)
    (project / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
    shared.git(project, "add", "app.py")

    first = run_review_change(ctx, subject="index", goal="Bump", scope="app.py")
    assert _comparison(ctx, first) is None
    assert briefs and not any("Change since earlier reviews" in _brief_text(brief) for brief in briefs)

    briefs.clear()
    second = run_review_change(ctx, subject="index", goal="Bump", scope="app.py", author_questions=["Is two right?"])
    comparison = _comparison(ctx, second)
    [anchor] = comparison["anchors"]
    assert (anchor["review_record_id"], anchor["relation"], anchor["named"], anchor["verdict"]) == (
        first["record_id"], "same_subject", False, "PASS")
    _shown_to_every_seat(briefs, comparison)

    briefs.clear()
    (project / "lib.py").write_text("LIB = 'changed'\n", encoding="utf-8")
    shared.git(project, "add", "lib.py")
    third = run_review_change(ctx, subject="index", goal="Bump", scope="app.py and lib.py")
    comparison = _comparison(ctx, third)
    [anchor] = comparison["anchors"]
    assert (anchor["review_record_id"], anchor["relation"], anchor["changed"]) == (
        second["record_id"], "changed", ["M\tlib.py"])
    assert "+LIB = 'changed'" in anchor["excerpt"] and "base_moved" not in anchor
    assert comparison["current"]["tree"] == third["subject"]["tree_sha"]
    _shown_to_every_seat(briefs, comparison)
    assert third["aggregate"] == "PASS"


def test_a_named_review_of_another_copy_is_compared_and_a_foreign_or_unknown_one_is_a_stated_gap(tmp_path, monkeypatch):
    """since_review names a review another task made in a linked copy of this repository:
    the seats see what changed since its subject, never its findings. A review of another
    repository and an id this ledger never wrote are stated gaps, never a comparison."""
    from ouroboros import review_ledger
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.review_change import run_review_change
    from tests import _contributor_packet_shared as shared
    from tests.test_review_change_end_to_end import _foreign_project

    ctx, project = _foreign_project(tmp_path, monkeypatch)
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "10")
    briefs, sends = [], []
    _recording_seam(monkeypatch, briefs, sends)

    def other_task(root, task):
        return ToolContext(repo_dir=ctx.repo_dir, system_repo_dir=ctx.system_repo_dir, drive_root=ctx.drive_root,
                           workspace_root=root, workspace_mode="external", task_id=task)

    copy = (tmp_path / "work" / "copy").resolve()
    shared.git(project, "worktree", "add", "-q", "--detach", str(copy))
    (copy / "app.py").write_text("VALUE = 3\n", encoding="utf-8")
    shared.git(copy, "add", "app.py")
    in_copy = run_review_change(other_task(copy, "task-copy"), subject="index", goal="Bump in a copy", scope="app.py")
    foreign = (tmp_path / "work" / "foreign").resolve()
    foreign.mkdir()
    shared.git(foreign, "init", "-q")
    (foreign / "x.py").write_text("X = 1\n", encoding="utf-8")
    shared.git(foreign, "add", "-A")
    shared.git(foreign, "commit", "-q", "-m", "base")
    shared.git(foreign, "remote", "add", "origin", "https://example.com/third-party/foreign.git")
    (foreign / "x.py").write_text("X = 2\n", encoding="utf-8")
    shared.git(foreign, "add", "x.py")
    elsewhere = run_review_change(other_task(foreign, "task-foreign"), subject="index", goal="Bump x", scope="x.py")

    (project / "app.py").write_text("VALUE = 3\nEXTRA = 1\n", encoding="utf-8")
    shared.git(project, "add", "app.py")
    briefs.clear()
    named = run_review_change(ctx, subject="index", goal="Bump", scope="app.py", since_review=in_copy["record_id"])
    comparison = _comparison(ctx, named)
    [anchor] = comparison["anchors"]
    assert (anchor["review_record_id"], anchor["named"], anchor["relation"]) == (in_copy["record_id"], True, "changed")
    assert anchor["subject"]["root"] == str(copy) and anchor["changed"] == ["M\tapp.py"]
    assert "+EXTRA = 1" in anchor["excerpt"] and "findings" not in anchor
    assert review_ledger.load_record(ctx.drive_root, named["record_id"])["brief"]["since_review"] == in_copy["record_id"]
    _shown_to_every_seat(briefs, comparison)

    for since, reason in ((elsewhere["record_id"], "another repository"), ("rr-never-written", "no such review record")):
        briefs.clear()
        result = run_review_change(ctx, subject="index", goal="Bump", scope="app.py", since_review=since)
        comparison = _comparison(ctx, result)
        [gap] = [anchor for anchor in comparison["anchors"] if anchor["named"]]
        assert (gap["review_record_id"], gap["relation"]) == (since, "unavailable") and reason in gap["reason"]
        assert result["aggregate"] == "PASS" and result["reused"] is False  # a new question, the whole subject
        _shown_to_every_seat(briefs, comparison)


def test_a_rejoined_pending_wave_keeps_the_comparison_it_was_dispatched_with(tmp_path, monkeypatch):
    """A paid wave is still open when this task's review history moves on (another round
    settles). Rejoining it collects the original operation and keeps the comparison its
    seats were sent, never one rebuilt from today's history heads."""
    from ouroboros.tools.review_change import run_review_change
    from tests import _contributor_packet_shared as shared
    from tests.test_review_change_end_to_end import _foreign_project, _pending_then_answering_seat

    ctx, project = _foreign_project(tmp_path, monkeypatch)
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "10")
    briefs, sends = [], []
    _recording_seam(monkeypatch, briefs, sends)
    (project / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
    shared.git(project, "add", "app.py")
    earliest = run_review_change(ctx, subject="index", goal="Bump", scope="app.py")

    answer, _starts = _pending_then_answering_seat("t2", "invocation-comparison")
    _recording_seam(monkeypatch, briefs, sends, answer=answer)
    ask = dict(subject="index", goal="Bump", scope="app.py", author_questions=["The pending round"])
    pending = run_review_change(ctx, **ask)
    assert pending["state"] == "pending", pending
    dispatched = _comparison(ctx, pending)
    assert [anchor["review_record_id"] for anchor in dispatched["anchors"]] == [earliest["record_id"]]

    _recording_seam(monkeypatch, briefs, sends)
    later = run_review_change(ctx, subject="index", goal="Bump", scope="app.py", author_questions=["Another round"])
    assert later["state"] == "settled"
    assert [anchor["review_record_id"] for anchor in _comparison(ctx, later)["anchors"]] == [pending["record_id"]]

    _recording_seam(monkeypatch, briefs, sends, answer=answer)
    paid = len(sends)
    rejoined = run_review_change(ctx, **ask)
    assert (rejoined["record_id"], rejoined["state"]) == (pending["record_id"], "settled"), rejoined
    assert len(sends) == paid + 1 and sends[-1]["reconcile_only"] is True
    assert _comparison(ctx, rejoined) == dispatched


def test_commit_reviewed_compares_with_a_named_review_and_refuses_the_name_where_no_critic_runs(
        staged_body, tmp_path, monkeypatch):
    """The commit gate's own surface: a review another task made of these staged bytes,
    then one more line integrated. The panel is shown the change since that review; an
    author continuation and a paid collection, which send no new brief, refuse the name."""
    import json

    import ouroboros.review_substrate as substrate
    from ouroboros import review_ledger
    from ouroboros.tools import git
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.review_change import run_review_change
    from tests import _contributor_packet_shared as shared
    from tests.test_review_change_end_to_end import _brief_text

    repo = Path(staged_body["repo"])
    shared.git(repo, "config", "user.name", "Comparison fixture")
    shared.git(repo, "config", "user.email", "comparison@example.invalid")
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    briefs: list = []
    monkeypatch.setattr(substrate, "run_review_request", shared.golden_substrate(briefs))
    drive = tmp_path / "data"
    earlier = run_review_change(ToolContext(repo_dir=repo, drive_root=drive, task_id="earlier-task"),
                                root="system_repo", subject="index", goal="Ship the proposal", scope="the proposal")
    with (repo / "README.md").open("a", encoding="utf-8") as stream:
        stream.write("Integrated line.\n")
    shared.git(repo, "add", "README.md")
    ctx = ToolContext(repo_dir=repo, drive_root=drive, task_id="commit-task")
    briefs.clear()
    head = shared.git(repo, "rev-parse", "HEAD")

    text = git._commit_reviewed(ctx, "fix: proposal", skip_tests=True, skip_advisory_review=True,
                                goal="Ship the proposal", scope="the proposal", since_review=earlier["record_id"])

    reference = json.JSONDecoder().raw_decode(text[text.index('{"review_reference"'):])[0]["review_reference"]
    record = review_ledger.load_record(drive, reference["review_record_id"])
    assert record["brief"]["since_review"] == earlier["record_id"]
    comparison = record["brief"]["dispute_input"]["comparison"]
    [anchor] = comparison["anchors"]
    assert (anchor["review_record_id"], anchor["named"], anchor["relation"], anchor["changed"]) == (
        earlier["record_id"], True, "changed", ["M\tREADME.md"])
    from ouroboros.review_history_brief import render_comparison
    assert briefs and all(_brief_text(brief).count(render_comparison(comparison)) == 1 for brief in briefs)
    collected = git._commit_reviewed(ctx, "fix: proposal", review_reference=reference, since_review=earlier["record_id"])
    # a paid reference may change neither the immutable fields nor which bytes the wave staged; the refusal names what changed
    assert "cannot change its commit message, brief, panel, author disposition" in collected
    assert "(changed: since_review)" in collected
    assert shared.git(repo, "rev-parse", "HEAD") == head  # no commit: Cyber Pro hands every outcome back first
    # 06.11: a continuation sets a field of another step aside with a note instead of refusing the decision.
    continued = git._commit_reviewed(ctx, "fix: proposal", skip_tests=True, skip_advisory_review=True,
                                     goal="Ship the proposal", scope="the proposal", review_reference=reference,
                                     author_disposition={"disposition": "accepted", "rationale": "Read the panel."},
                                     since_review=earlier["record_id"])
    assert "since_review was set aside" in continued and "since_review shapes a new wave's brief; an author" not in continued


def test_equal_bytes_judged_as_another_subject_are_never_called_the_same_subject(tmp_path, monkeypatch):
    """The subject's identity is more than its tree: the same staged bytes reviewed against
    another base, through another surface or as another kind are named as such, with what
    differs, and never as the same subject (only a new question on that identity is)."""
    from ouroboros.review_history_brief import render_comparison
    from ouroboros.tools.review_change import run_review_change
    from tests import _contributor_packet_shared as shared
    from tests.test_review_change_end_to_end import _foreign_project

    ctx, project = _foreign_project(tmp_path, monkeypatch)
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "10")
    briefs, sends = [], []
    _recording_seam(monkeypatch, briefs, sends)
    first_base = shared.git(project, "rev-parse", "HEAD")
    (project / "notes.txt").write_text("an unrelated committed file\n", encoding="utf-8")
    shared.git(project, "add", "notes.txt")
    shared.git(project, "commit", "-q", "-m", "notes")
    (project / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
    shared.git(project, "add", "app.py")
    ask = dict(goal="Bump", scope="app.py")

    at_head = run_review_change(ctx, subject="index", **ask)
    other_base = run_review_change(ctx, subject="index", base=first_base, **ask)
    looked = run_review_change(ctx, subject="index", surface="preflight", reviewers=["t1"], **ask)
    as_worktree = run_review_change(ctx, subject="worktree", **ask)

    expected = [(other_base, at_head, ["base"]), (looked, other_base, ["surface", "base"]),
                (as_worktree, looked, ["kind", "surface"])]
    trees = {result["subject"]["tree_sha"] for result, _earlier, _differs in expected}
    trees.add(at_head["subject"]["tree_sha"])
    assert len(trees) == 1  # one set of bytes throughout
    for result, earlier, differs in expected:
        [anchor] = _comparison(ctx, result)["anchors"]
        assert (anchor["review_record_id"], anchor["relation"], anchor["differs"]) == (
            earlier["record_id"], "same_tree_other_subject", differs)
        text = render_comparison(_comparison(ctx, result))
        assert f"SAME TREE, ANOTHER SUBJECT (differs: {', '.join(differs)})" in text and "SAME SUBJECT" not in text


def test_commit_reviewed_keeps_since_review_in_its_round_and_rejoins_with_the_frozen_comparison(
        staged_body, tmp_path, monkeypatch):
    """Through the real commit tool: a wave dispatched naming review X is still open. The same
    call naming another review Y is another intent and dispatches nothing; repeating the X
    call collects the open wave, and its record keeps the comparison its seats were sent."""
    import json

    from ouroboros import review_ledger
    from ouroboros.tools import git
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.review_change import run_review_change
    from tests import _contributor_packet_shared as shared
    from tests.test_review_change_end_to_end import _pending_then_answering_seat

    repo = Path(staged_body["repo"])
    shared.git(repo, "config", "user.name", "Comparison fixture")
    shared.git(repo, "config", "user.email", "comparison@example.invalid")
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "10")
    briefs, sends = [], []
    _recording_seam(monkeypatch, briefs, sends)
    drive = tmp_path / "data"
    named = [run_review_change(ToolContext(repo_dir=repo, drive_root=drive, task_id=f"earlier-{label}"),
                               root="system_repo", subject="index", goal=f"Ship {label}", scope="the proposal")["record_id"]
             for label in ("x", "y")]
    with (repo / "README.md").open("a", encoding="utf-8") as stream:
        stream.write("Integrated line.\n")
    shared.git(repo, "add", "README.md")
    answer, _starts = _pending_then_answering_seat("t2", "invocation-commit-since")
    _recording_seam(monkeypatch, briefs, sends, answer=answer)
    ctx = ToolContext(repo_dir=repo, drive_root=drive, task_id="commit-task")

    def commit(since):
        return git._commit_reviewed(ctx, "fix: proposal", skip_tests=True, skip_advisory_review=True,
                                    goal="Ship the proposal", scope="the proposal", since_review=since)

    first = commit(named[0])
    reference = json.JSONDecoder().raw_decode(first[first.index('{"review_reference"'):])[0]["review_reference"]
    record = review_ledger.load_record(drive, reference["review_record_id"])
    assert record["state"] == "pending" and record["brief"]["since_review"] == named[0], first
    dispatched = record["brief"]["dispute_input"]["comparison"]
    assert [anchor["review_record_id"] for anchor in dispatched["anchors"]] == [named[0]]
    paid = len(sends)

    other = commit(named[1])
    assert "this other intent waits; nothing was dispatched" in other and len(sends) == paid

    again = commit(named[0])
    assert len(sends) == paid + 1 and sends[-1]["reconcile_only"] is True, again
    settled = review_ledger.load_record(drive, reference["review_record_id"])
    assert settled["state"] == "settled" and settled["brief"]["since_review"] == named[0]
    assert settled["brief"]["dispute_input"]["comparison"] == dispatched


def test_an_unreadable_review_state_is_a_named_gap_beside_the_supplied_history(tmp_path):
    """The prior-rounds section names an unreadable source as a gap in its index and still carries the history it
    was given; a readable state names no gap."""
    from ouroboros.review_history_brief import render_review_history as review_history_brief

    repo = tmp_path / "repo"
    (tmp_path / "state").mkdir()
    readable = review_history_brief(_rounds(), drive_root=tmp_path, repo_root=repo, task_id="task-1")
    (tmp_path / "state" / "advisory_review.json").write_text("{broken", encoding="utf-8")
    unreadable = review_history_brief(_rounds(), drive_root=tmp_path, repo_root=repo, task_id="task-1")
    assert "REVIEW_HISTORY_SOURCE_UNAVAILABLE" in unreadable and "attempt bindings could not be read" in unreadable
    assert "REVIEW_HISTORY_SOURCE_UNAVAILABLE" not in readable
    for said in ("The bounded file is the accepted scope.", "I disagree because atomic writes need a proof."):
        assert said in unreadable and said in readable


def test_a_record_with_one_decision_is_one_full_part_whose_reference_binds_from_the_row(tmp_path):
    """A review record with no seat and one author decision repeats nothing (its subject appears once), so its part
    of the change dispute is written in full (no display flag) beside the task accounts, and its reference binds from
    the row alone. A reader from before parts recognizes neither row: after a rollback it retires none of them and
    resolves references from its own capture (the disclosed downgrade limit)."""
    import json

    from ouroboros import review_ledger as ledger
    from ouroboros.review_history import review_dispute_history
    from ouroboros.review_history_view import REVIEW_CONTEXT_INDEX_KEY, _index_bindings, capture_review_history_messages
    from ouroboros.review_resident_rows import _resident_view, _review_index_identity
    from tests.test_review_index_row import _old_review_index_identity
    from tests.test_review_ledger import _facts

    facts = _facts([], blocked=True, block_reason="review_not_performed", dispatch_refusal={"reason": "No reviewer reached"})
    stored = ledger.write_record(tmp_path, ledger.build_commit_gate_record(facts, drive_root=tmp_path))
    ledger.note_author_decision(tmp_path, stored["record_id"], {"disposition": "deferred",
                                                                "rationale": "Keep the candidate for the next staffed review."})
    history = review_dispute_history(drive_root=tmp_path, repo_root="/nowhere", task_id="task-1",
                                     previous_records=[stored["record_id"]])
    assert stored["rows"] == [] and [row["decision_kind"] for row in history["decision_rows"]] == ["author_decision"]
    _, captured = capture_review_history_messages(
        {"commit_review_authority": [{"repo_root": "", "dispute_history": history}]}, task_id="task-1")
    rows = [message for message in captured if REVIEW_CONTEXT_INDEX_KEY in message]
    assert [_review_index_identity(row) for row in rows] == [("commit", "record:" + stored["record_id"]),
                                                             ("commit", "accounts")]
    row = rows[0]
    current = json.loads(row["content"].partition("\n")[2])["current"]
    assert "display" not in row[REVIEW_CONTEXT_INDEX_KEY] and "subject" in current["decision_rows"][0]
    assert set(_index_bindings(_resident_view(row))) == {current["decision_rows"][0]["decision_ref"]}
    assert all(_old_review_index_identity(r) is None for r in rows)


def test_an_authors_group_on_a_record_unreadable_now_stays_a_stated_gap(tmp_path):
    """The author grouped two historical decisions of this checkout's earlier record. While that record cannot be read
    the history names it as a gap and the account no longer applies: it stays a stated gap, this family's account as
    the reader before the display states it, never taken for another family's. Readable again, it applies again."""
    from types import SimpleNamespace

    from ouroboros import review_ledger as ledger
    from ouroboros import review_history_view as view
    from ouroboros.review_history import review_dispute_history
    from tests.test_review_history_view import capsule
    from tests.test_review_ledger import _facts, _panel

    task, repo = "task-missing", "/nowhere"

    def wave(parents):
        facts = _facts(_panel(), task_id=task, dispute_input={"previous_records": parents, "gaps": []})
        return ledger.write_record(tmp_path, ledger.build_commit_gate_record(facts, drive_root=tmp_path))["record_id"]

    first = wave([])
    second = wave([first])

    def groups():
        history = review_dispute_history(drive_root=tmp_path, task_id=task, repo_root=repo, previous_records=[second])
        shown = view.selected_review_history(history, drive_root=tmp_path, task_id=task)
        named = any((gap.get("source") or {}).get("record_id") == first for gap in history["gaps"])
        return named, len(shown["review_groups"]), [gap["selection"] for gap in shown["unapplied_review_groups"]]

    history = review_dispute_history(drive_root=tmp_path, task_id=task, repo_root=repo, previous_records=[second])
    members = [entry["bound_decision"] for entry in view.decision_entries(history)
               if entry["bound_decision"] and entry["row"].get("history_role") == "historical"][:2]
    note = {"bound_decisions": members, "remark": "The earlier review of this checkout.",
            "reason": "I retained these two decisions from the earlier wave."}
    receipt = {"status": "applied", "view_revision": "b" * 64}
    pointer = view.retain_review_history_view(tmp_path, task, capsule=capsule([]), covered=[], review_notes=[note],
                                              applied_receipt=receipt)
    ctx = SimpleNamespace(task_id=task, drive_root=tmp_path)
    assert len(members) == 2 and view.publish_review_history_view(ctx, capsule([]), receipt, pointer=pointer) == pointer
    assert groups() == (False, 1, [])
    path = ledger.record_path(tmp_path, first)
    offline = path.with_name(path.name + ".offline")
    path.rename(offline)
    try:
        assert groups() == (True, 0, [note])
    finally:
        offline.rename(path)
    assert groups() == (False, 1, [])


# ------------------------------------------------- one dispute per task, every checkout


def _marked(marker):
    """The golden seat's answer with ``marker`` as its first finding's reason."""
    import json

    def answer(request, slot, actor, **_kwargs):
        value = json.loads(actor.raw_text)
        change = value if isinstance(value, list) else value["change"]
        (change or value["coupling"])[0]["reason"] = f"{marker} from {slot.slot_id}"
        actor.raw_text = json.dumps(value)
        return actor
    return answer


def test_one_task_on_two_checkouts_and_another_repository_is_one_dispute_and_a_sibling_stays_out(tmp_path, monkeypatch):
    """Owner 6A (09.10): one dispute for every round of this task, the same for author and reviewers. A review of a
    second copy of the repository and one of another repository, both by this task, show their seats the earlier
    copy's findings, rebuttal and the author's decision (an answer given on the second copy reaches the third panel:
    the tool says so, Fable D10); each new record succeeds only its own checkout's series,
    so the core record stays current beside them, and the automatic comparison names only that series. A sibling
    task's review of the same repository never joins: named by ``since_review`` it is compared, never imported.
    The author's note options and a cold capture reach every checkout's record, also one whose attempt row is gone."""
    import json
    from types import SimpleNamespace

    from ouroboros import review_ledger
    from ouroboros.context import _task_authority_projection
    from ouroboros.review_history import review_dispute_history
    from ouroboros.review_history_view import decision_entries, review_note_options
    from ouroboros.review_state import load_state, save_state
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.review_change import run_review_change
    from tests import _contributor_packet_shared as shared
    from tests.test_review_change_end_to_end import _brief_text, _foreign_project

    ctx, project = _foreign_project(tmp_path, monkeypatch)
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "10")
    # Every seat here is sized with an ample window (measured, A2_REWORK 12): each reads every round whole; a seat
    # whose window cannot hold them gets them shortened (its own test pins both directions).

    def on(root, task=ctx.task_id):
        return ToolContext(repo_dir=ctx.repo_dir, system_repo_dir=ctx.system_repo_dir, drive_root=ctx.drive_root,
                           workspace_root=root, workspace_mode="external", task_id=task)

    def review(context, marker, briefs=None, **ask):
        _recording_seam(monkeypatch, briefs if briefs is not None else [], [], answer=_marked(marker))
        return run_review_change(context, subject="index", goal="Bump", scope="the change", **ask)

    (project / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
    shared.git(project, "add", "app.py")
    core = review(ctx, "CORE_FINDING", review_rebuttal="CORE_REBUTTAL_WORDS")["record_id"]
    review_ledger.note_author_decision(ctx.drive_root, core, {"disposition": "rejected",
                                                              "rationale": "CORE_AUTHOR_RATIONALE"})
    sibling = review(on(project, "task-sibling"), "SIBLING_FINDING")["record_id"]

    copy = (tmp_path / "work" / "copy").resolve()
    shared.git(project, "worktree", "add", "-q", "--detach", str(copy))
    (copy / "app.py").write_text("VALUE = 3\n", encoding="utf-8")
    shared.git(copy, "add", "app.py")
    copy_briefs: list = []
    second = review(on(copy), "COPY_FINDING", copy_briefs, review_rebuttal="COPY_REBUTTAL_WORDS")["record_id"]

    hub = (tmp_path / "work" / "hub").resolve()
    hub.mkdir()
    shared.git(hub, "init", "-q")
    (hub / "x.py").write_text("X = 1\n", encoding="utf-8")
    shared.git(hub, "add", "-A")
    shared.git(hub, "commit", "-q", "-m", "base")
    shared.git(hub, "remote", "add", "origin", "https://example.com/third-party/hub.git")
    (hub / "x.py").write_text("X = 2\n", encoding="utf-8")
    shared.git(hub, "add", "x.py")
    hub_briefs: list = []
    third = review(on(hub), "HUB_FINDING", hub_briefs, since_review=sibling)["record_id"]

    for briefs, earlier in ((copy_briefs, (core,)), (hub_briefs, (core, second, "COPY_REBUTTAL_WORDS"))):
        assert briefs
        for brief in briefs:
            text = _brief_text(brief)
            for said in (*earlier, "CORE_REBUTTAL_WORDS", "CORE_AUTHOR_RATIONALE"):
                assert said in text, (brief["slot_id"], said)
            # Another checkout's round is its record, standing and the author's answer, its decisions in the index:
            # the golden seats' PASS explanations live only in their raw letters, named there by their sources.
            assert "another checkout's round" not in text and "CORE_FINDING" in text  # whole: the letter inline
            assert "SIBLING_FINDING" not in text, "another task's rounds never join"
    inputs = {rid: review_ledger.load_record(ctx.drive_root, rid)["brief"]["dispute_input"] for rid in (second, third)}
    assert inputs[second]["previous_records"] == [] and inputs[second]["presented_records"] == [core]
    assert inputs[third]["previous_records"] == [] and inputs[third]["presented_records"] == [core, second]
    assert inputs[second].get("comparison") is None  # no automatic diff against another checkout's record
    from ouroboros.tools.review_change import get_tools
    [tool] = [entry for entry in get_tools() if entry.name == "review_change"]
    promise = tool.schema["parameters"]["properties"]["review_rebuttal"]["description"]
    assert "Every later code review" in promise and "a result review takes its own" in promise  # Astra RA2: a
    # result panel reads its own rebuttal, never this one, and the tool no longer promises it every panel
    [named] = inputs[third]["comparison"]["anchors"]
    assert (named["review_record_id"], named["named"]) == (sibling, True) and "findings" not in named

    history = review_dispute_history(drive_root=ctx.drive_root, repo_root=None, task_id=ctx.task_id)
    assert [r["review_record_id"] for r in history["rounds"]] == [core, second, third]
    from ouroboros.review_history_brief import render_review_history
    assert "CORE_FINDING" in render_review_history(history, drive_root=None, repo_root=project)  # its own: whole
    assert history["record_heads"] == [core, second, third]
    assert {row["history_role"] for row in history["decision_rows"] if row.get("review_record_id") == core} <= {
        "current", "open"}, "seeing a record demotes nothing"
    assert review_dispute_history(drive_root=ctx.drive_root, repo_root=copy, task_id=ctx.task_id)["record_heads"] == [second]

    options = review_note_options(ctx)["entries"]  # ctx.repo_dir is the body, not any reviewed checkout
    reached = {json.dumps(entry["bound_decision"], sort_keys=True) for entry in options if entry["bound_decision"]}
    for rid in (core, second, third):
        rows = [row for row in history["decision_rows"] if row.get("review_record_id") == rid]
        bound = [entry["bound_decision"] for entry in decision_entries({"decision_rows": rows}) if entry["bound_decision"]]
        assert bound and all(json.dumps(binding, sort_keys=True) in reached for binding in bound), rid

    # Cold: the copies' attempt rows are gone; the ledger index still names this task's three records.
    state = load_state(ctx.drive_root)
    state.attempts = [a for a in state.attempts if a.review_record_id not in (second, third)]
    save_state(ctx.drive_root, state)
    env = SimpleNamespace(drive_root=ctx.drive_root, budget_drive_root=None, repo_dir=ctx.repo_dir)
    [shown] = _task_authority_projection(env, {"id": ctx.task_id})["commit_review_authority"]
    assert [r["review_record_id"] for r in shown["dispute_history"]["rounds"]] == [core, second, third]
    ordinary = review_dispute_history(drive_root=ctx.drive_root, repo_root=None, task_id=ctx.task_id)
    assert [r["review_record_id"] for r in ordinary["rounds"]] == [core]  # an ordinary update reads attempts only
    named = review_dispute_history(drive_root=ctx.drive_root, repo_root=None, task_id=ctx.task_id, include_records=[third])
    assert [r["review_record_id"] for r in named["rounds"]] == [core, third]  # ... and the records it names


def test_a_rejoin_reports_what_its_paid_seats_were_given_and_a_wave_without_retained_briefs_its_pinned_reading(tmp_path):
    """Astra R3 / Carbon F4.1. A paid wave's rejoin reports the earlier rounds as its seats were given them: their
    retained briefs, read by their sources, never today's records, so an author decision written after dispatch, a
    record appended later and a selection published later stay out of it. A wave whose briefs are not retained is read
    again as it was prepared, beside the gap that says so: the records it presented, or before that field its own
    checkout's series (a pre-Update wave). A new wave's ``presented_records`` lists the rounds shown, in order; a
    record that failed to read is its gap, never listed."""
    import json
    from types import SimpleNamespace

    from ouroboros import review_ledger as ledger
    from ouroboros.review_history import prepare_history, review_dispute_history
    from ouroboros.review_history_brief import render_review_history
    from ouroboros.review_history_view import decision_entries, publish_review_history_view, retain_review_history_view
    from tests.test_review_history_view import capsule
    from tests.test_review_ledger import BOTH, _facts, _raw

    def record(root, task="task-1"):
        rid = ledger.write_record(tmp_path, ledger.build_commit_gate_record(
            _facts([_raw("ok", "m1", parts=BOTH, raw_text="Answer\nEND")]), drive_root=tmp_path))["record_id"]
        ledger.revise_record(tmp_path, rid, lambda r: {**r, "task_id": task, "surface": "change",
                                                         "subject": {**r["subject"], "root": str(root)}})
        return rid

    here, there = tmp_path / "here", tmp_path / "there"
    here.mkdir()
    there.mkdir()
    older, other = record(here), record(there)
    wave = record(here)
    prompts = [s for row in ledger.load_record(tmp_path, wave)["rows"] for s in row["source_refs"] if s["role"] == "prompt"]
    assert prompts and all(p["status"] == "retained" for p in prompts)

    def rejoin(inputs):
        ledger.revise_record(tmp_path, wave, lambda r: {**r, "brief": {**r["brief"], "dispute_input": inputs}})
        ctx = SimpleNamespace(drive_root=tmp_path, task_id="task-1", repo_dir=here, _current_review_record_id=wave,
                              _review_reconcile_only=True, _current_review_attempt_number=0)
        history = prepare_history(ctx, None, "")
        assert ctx._review_dispute_input == inputs  # the saved input, its comparison included, stays as saved
        return history

    pinned = {"previous_records": [older], "presented_records": [older, other], "gaps": [],
              "comparison": {"anchors": [], "gap": "frozen at dispatch"}}
    ledger.note_author_decision(tmp_path, older, {"disposition": "rejected", "rationale": "WORDS WRITTEN AFTER DISPATCH"})
    later = record(there)
    note = {"bound_decision": next(e["bound_decision"] for e in decision_entries(review_dispute_history(
        drive_root=tmp_path, repo_root=None, task_id="task-1", previous_records=[older])) if e["bound_decision"]),
        "remark": "LATER SELECTION", "reason": "published after dispatch"}
    pointer = retain_review_history_view(tmp_path, "task-1", capsule=capsule([]), covered=[], review_notes=[note],
                                         applied_receipt={"status": "applied", "view_revision": "c" * 64})
    publish_review_history_view(SimpleNamespace(task_id="task-1", drive_root=tmp_path), capsule([]),
                                {"status": "applied"}, pointer=pointer)
    live = render_review_history(review_dispute_history(drive_root=tmp_path, repo_root=None, task_id="task-1",
                                                        previous_records=[older]), drive_root=tmp_path, repo_root=here,
                                 task_id="task-1")
    assert "LATER SELECTION" in live and "WORDS WRITTEN AFTER DISPATCH" in live  # today's view has both
    paid = rejoin(pinned)
    assert paid["rounds"] == [] and paid["decision_rows"] == [] and paid["status"] == "complete"
    assert [b["source"] for b in paid["paid_briefs"]] == [{k: v for k, v in p.items()} for p in prompts]
    assert paid["comparison"] == pinned["comparison"]
    text = render_review_history(paid, drive_root=tmp_path, repo_root=here, task_id="task-1")
    assert "Earlier rounds as this paid wave's seats were given them" in text
    for later_words in ("WORDS WRITTEN AFTER DISPATCH", later, "LATER SELECTION"):
        assert later_words not in text and later_words not in json.dumps(paid)

    ledger.revise_record(tmp_path, wave, lambda r: {**r, "rows": [{**row, "source_refs": [
        s for s in row["source_refs"] if s["role"] != "prompt"]} for row in r["rows"]]})  # no brief retained
    unretained = rejoin(pinned)
    assert [r["review_record_id"] for r in unretained["rounds"]] == [older, other]
    assert any("briefs are not retained" in g["reason"] for g in unretained["gaps"])
    legacy = rejoin({"previous_records": [older], "gaps": []})  # pre-Update: its own checkout's series
    assert [r["review_record_id"] for r in legacy["rounds"]] == [older]

    gone = ledger.record_path(tmp_path, other)
    gone.rename(gone.with_name(gone.name + ".offline"))
    shown = review_dispute_history(drive_root=tmp_path, repo_root=None, task_id="task-1", discover=True,
                                   series_root=here, exclude_record_id=wave)
    assert shown["presented_records"] == [older, later] and any(g["source"].get("record_id") == other
                                                                for g in shown["gaps"])


def test_a_code_wave_succeeds_only_the_code_records_of_its_own_checkout_whichever_entrance_found_them(tmp_path):
    """Astra R6 and Carbon F2, both directions. The task's result, skill and system records, on this checkout and on
    another, are shown as attributed background (``presented_records``), never succeeded: a code wave's
    ``series_heads`` are the code records of its own checkout alone, found here only by the ledger index (no attempt
    row). A link an older wave wrote from a code record to a result record demotes nothing; the code record it names
    beside it becomes historical. A result wave's series is the result records of its checkout, and no wave but a
    code wave spends an automatic Git comparison."""
    from types import SimpleNamespace

    from ouroboros import review_ledger as ledger
    from ouroboros.review_history import prepare_history, review_dispute_history
    from tests.test_review_ledger import BOTH, _facts, _raw

    here, there = tmp_path / "here", tmp_path / "there"
    for root in (here, there):
        (root / ".git").mkdir(parents=True)

    def record(root, surface, previous=()):
        rid = ledger.write_record(tmp_path, ledger.build_commit_gate_record(
            _facts([_raw("s1", "m1", parts=BOTH, raw_text="Answer")]), drive_root=tmp_path))["record_id"]
        ledger.revise_record(tmp_path, rid, lambda r: {**r, "surface": surface, "subject": {**r["subject"], "root": str(root)},
            "brief": {**r["brief"], "dispute_input": {"previous_records": list(previous), "gaps": []}}})
        return rid

    code = record(here, "change")
    background = {surface: record(here, surface) for surface in ("result", "skill", "system")}
    elsewhere = [record(there, "change"), record(there, "result")]

    def dispute(surface="change"):
        return review_dispute_history(drive_root=tmp_path, repo_root=None, task_id="task-1", discover=True,
                                      series_root=here, series_surface=surface)
    first = dispute()
    assert first["series_heads"] == [code]  # the index found it; no attempt row exists
    assert set(first["presented_records"]) == {code, *background.values(), *elsewhere}
    later = record(here, "change", previous=[code, background["result"]])  # as an older binary linked them
    second = dispute()
    roles = {r["review_record_id"]: r["history_role"] for r in second["decision_rows"] if r["decision_kind"] == "review_part"}
    assert roles[code] == "historical" and roles[background["result"]] == "current" and roles[later] == "current"
    assert second["series_heads"] == [later] and dispute("result")["series_heads"] == [background["result"]]
    assert dispute("commit_gate")["series_heads"] == [later]  # the gate and a change review are one code series

    def prepared(tool):
        ctx = SimpleNamespace(drive_root=tmp_path, task_id="task-1", repo_dir=here, _current_review_tool_name=tool,
                              _current_review_record_id="", _current_review_attempt_number=0)
        prepare_history(ctx, None, "")
        return ctx._review_dispute_input
    result_wave = prepared("review_result")
    assert result_wave["previous_records"] == [background["result"]] and "comparison" not in result_wave
    gate = prepared("commit_reviewed")
    assert gate["previous_records"] == [later] and gate["comparison"]  # compared (here: a stated gap without Git)


def test_a_damaged_index_row_is_a_stated_gap_of_cold_discovery_and_a_task_without_an_index_is_plain_emptiness(tmp_path):
    """Astra R4, both directions. A record named only in the index (no attempt row), whose index rows sit in a rotated
    segment beside a damaged row, is found and the damaged row is a stated gap of the cold read (never memoized as a
    complete read: asked again, the gap stays); the same index whole gives no gap. A task with no index at all, and
    a task without reviews in a whole index, are plain emptiness."""
    from ouroboros import review_ledger as ledger
    from ouroboros.review_history import review_dispute_history
    from tests.test_review_ledger import BOTH, _facts, _raw

    assert review_dispute_history(drive_root=tmp_path, repo_root=None, task_id="task-1", discover=True)["gaps"] == []
    rid = ledger.write_record(tmp_path, ledger.build_commit_gate_record(
        _facts([_raw("s1", "m1", parts=BOTH, raw_text="Answer")]), drive_root=tmp_path))["record_id"]
    hot = ledger.index_path(tmp_path)
    segment = hot.with_name("index.20261101T000000.jsonl")
    segment.write_text(hot.read_text(encoding="utf-8"), encoding="utf-8")  # rotated: the hot index is empty now
    hot.write_text("", encoding="utf-8")

    def cold(task="task-1"):
        return review_dispute_history(drive_root=tmp_path, repo_root=None, task_id=task, discover=True)
    whole = cold()
    assert [r["review_record_id"] for r in whole["rounds"]] == [rid]
    assert not [g for g in whole["gaps"] if "index" in g["reason"]]
    segment.write_text(segment.read_text(encoding="utf-8") + "{not json\n", encoding="utf-8")
    for _ in range(2):  # asked again, the partial read is not taken for a complete one
        damaged = cold()
        assert [r["review_record_id"] for r in damaged["rounds"]] == [rid] and damaged["status"] == "source_unavailable"
        assert [g["reason"] for g in damaged["gaps"] if "index" in g["reason"]] == [
            "the review ledger index was read in part (malformed_jsonl): a record named only in a damaged row is "
            "missing here"]
    segment.write_text(segment.read_text(encoding="utf-8").replace("{not json\n", ""), encoding="utf-8")
    assert not [g for g in cold()["gaps"] if "index" in g["reason"]] and cold("task-without-reviews")["gaps"] == []

    # Astra RA2: an unreadable segment, an unlistable archive and a row naming no record exactly are each a stated
    # gap beside every readable row; and the next ordinary notification reads as the cold reading does.
    import os
    from types import SimpleNamespace
    from unittest.mock import patch

    from ouroboros import review_history_view as view, review_resident_rows as resident
    hot_rid = ledger.write_record(tmp_path, ledger.build_commit_gate_record(
        _facts([_raw("s1", "m1", parts=BOTH, raw_text="Hot answer")]), drive_root=tmp_path))["record_id"]
    opened, listed = Path.open, os.scandir

    def denied(self, *args, **kwargs):
        if self == segment:
            raise PermissionError("segment unreadable")
        return opened(self, *args, **kwargs)

    def unlisted(path="."):
        if Path(path) == ledger.ledger_dir(tmp_path):
            raise PermissionError("listing not permitted")
        return listed(path)

    def reasons(history):
        return [g["reason"] for g in history["gaps"] if "index" in g["reason"]]
    for patched, reason, kept in ((patch.object(Path, "open", denied), "unreadable_segment", [hot_rid]),
                                  (patch.object(os, "scandir", unlisted), "unlistable_archive", [hot_rid])):
        with patched:
            partial = cold()
        assert [r["review_record_id"] for r in partial["rounds"]] == kept and reason in reasons(partial)[0], reason
    with hot.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"task_id": "task-1", "surface": "change", "record_id": hot_rid,
                                 "revision": "torn"}) + "\n")
    torn = cold()
    assert [r["review_record_id"] for r in torn["rounds"]] == [rid, hot_rid] and "invalid_index_row" in reasons(torn)[0]
    ctx = SimpleNamespace(task_id="task-1", drive_root=tmp_path, _pending_review_context={})
    updates = view.review_context_updates(ctx, families={"record:" + hot_rid: hot_rid}, messages=[])
    accounts = next(r for r in updates if resident._review_index_identity(r) == ("commit", "accounts"))
    assert resident._resident_view(accounts)["status"] == "source_unavailable"  # the cold gap is not withdrawn


def test_a_cold_reading_that_could_not_list_or_open_a_segment_is_read_again_and_keeps_what_it_read(tmp_path):
    """Fable RA3 F4 and Astra RA3, both directions. A reading memoized on a healthy hot index is not the answer while
    the archive cannot be listed (a restored archive is a stated gap, never "complete" without it); a segment that
    failed to open once is read again at the next reading, nothing written in between; a segment that fails after
    its first rows were read keeps those rows beside the gap. Healthy readings stay memoized and whole."""
    import os
    from unittest.mock import patch

    from ouroboros import review_ledger as ledger
    from ouroboros.review_history import review_dispute_history
    from tests.test_review_ledger import BOTH, _facts, _raw

    hot = ledger.index_path(tmp_path)

    def written(text, task="task-1"):  # a record bound to what its wave was shown, so a whole reading is complete
        rid = ledger.write_record(tmp_path, ledger.build_commit_gate_record(
            _facts([_raw("s1", "m1", parts=BOTH, raw_text=text)], task_id=task), drive_root=tmp_path))["record_id"]
        ledger.revise_record(tmp_path, rid, lambda r: {**r, "brief": {**(r.get("brief") or {}), "dispute_input": {
            "previous_records": [], "presented_records": [], "gaps": []}}})
        return rid

    def archived(text):
        rid, rows = written(text), hot.read_text(encoding="utf-8")
        hot.write_text("", encoding="utf-8")
        return rid, rows
    (first, first_rows), (second, second_rows) = archived("First archived answer"), archived("Second archived answer")
    hot_rid = written("Hot answer")
    segment = hot.with_name("index.20261101T000000.jsonl")

    def cold():
        history = review_dispute_history(drive_root=tmp_path, repo_root=None, task_id="task-1", discover=True)
        return ({r["review_record_id"] for r in history["rounds"]}, history["status"],
                [g["reason"] for g in history["gaps"] if "index" in g["reason"]])
    assert cold() == ({hot_rid}, "complete", [])  # warm: no archive yet
    segment.write_text(first_rows + second_rows, encoding="utf-8")  # restored beside an unchanged hot index
    listed, opened = os.scandir, Path.open

    def unlisted(path="."):
        if Path(path) == ledger.ledger_dir(tmp_path):
            raise PermissionError("listing not permitted")
        return listed(path)
    with patch.object(os, "scandir", unlisted):
        found, status, reasons = cold()
    assert (found, status) == ({hot_rid}, "source_unavailable") and "unlistable_archive" in reasons[0]
    whole = ({first, second, hot_rid}, "complete", [])
    assert cold() == whole and cold() == whole  # listed again: whole, and memoized
    failures = iter([PermissionError("segment unreadable for a moment")])

    def once(self, *args, **kwargs):
        if self == segment and (failure := next(failures, None)) is not None:
            raise failure
        return opened(self, *args, **kwargs)
    with patch.object(Path, "open", once):
        written("Another task's answer", task="other")  # a new stamp: the segment is read again
        found, status, reasons = cold()
        assert (found, status) == ({hot_rid}, "source_unavailable") and "unreadable_segment" in reasons[0]
        assert cold() == whole  # nothing written since: the file opens now and is read again

    class Torn:  # the segment's first row reads, then the read fails
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def __iter__(self):
            yield first_rows.encode("utf-8").splitlines(keepends=True)[0]
            raise OSError("read failed inside the segment")
    written("A third task's answer", task="other")  # a new stamp again
    with patch.object(Path, "open", lambda self, *a, **k: Torn() if self == segment else opened(self, *a, **k)):
        found, status, reasons = cold()
    assert (found, status) == ({first, hot_rid}, "source_unavailable") and "unreadable_segment" in reasons[0]
    assert cold() == whole


def test_a_continue_successor_reviews_with_the_rounds_of_the_roots_it_continues(tmp_path, monkeypatch):
    """Fable D2, both directions: a root dies of context overflow and its Continue successor reviews the same
    checkout. The dispute follows the chain the paid pool follows (``continuation_ancestry``): the successor's cold
    read and its first wave show the predecessor's rounds, the wave succeeds the predecessor's head on that checkout,
    and its capture holds the predecessor's record; a sibling task outside the chain stays out."""
    from types import SimpleNamespace

    from ouroboros import review_ledger as ledger
    from ouroboros.context import _task_authority_projection
    from ouroboros.review_history import prepare_history, review_dispute_history
    from tests.test_review_ledger import BOTH, _facts, _raw

    here = tmp_path / "here"
    (here / ".git").mkdir(parents=True)
    chains = {"successor": ("successor", "first")}
    monkeypatch.setattr("supervisor.continuation_admission.continuation_ancestry",
                        lambda drive, task, gaps=None: chains.get(task, (task,)))  # the real signature

    def record(task):
        rid = ledger.write_record(tmp_path, ledger.build_commit_gate_record(
            _facts([_raw("s1", "m1", parts=BOTH, raw_text="Answer")], task_id=task), drive_root=tmp_path))["record_id"]
        ledger.revise_record(tmp_path, rid, lambda r: {**r, "surface": "change", "subject": {**r["subject"], "root": str(here)}})
        return rid

    first, sibling = record("first"), record("sibling")
    cold = review_dispute_history(drive_root=tmp_path, repo_root=None, task_id="successor", discover=True)
    assert [r["review_record_id"] for r in cold["rounds"]] == [first]
    assert review_dispute_history(drive_root=tmp_path, repo_root=None, task_id="sibling", discover=True)[
        "rounds"][0]["review_record_id"] == sibling  # a sibling's own dispute is its own
    ctx = SimpleNamespace(drive_root=tmp_path, task_id="successor", repo_dir=here, _current_review_record_id="",
                          _current_review_attempt_number=0, _current_review_tool_name="review_change")
    prepare_history(ctx, None, "")
    assert ctx._review_dispute_input["previous_records"] == [first]
    assert ctx._review_dispute_input["presented_records"] == [first]
    env = SimpleNamespace(drive_root=tmp_path, budget_drive_root=None, repo_dir=here)
    [shown] = _task_authority_projection(env, {"id": "successor"})["commit_review_authority"]
    assert [r["review_record_id"] for r in shown["dispute_history"]["rounds"]] == [first]
    alone = review_dispute_history(drive_root=tmp_path, repo_root=None, task_id="first", discover=True)
    assert [r["review_record_id"] for r in alone["rounds"]] == [first]  # the predecessor reads no successor


def test_a_removed_checkout_keeps_its_own_identity_and_a_link_across_checkouts_demotes_nothing(tmp_path):
    """Carbon C3 / Astra RA2 repair 4, both directions: a record keeps the checkout it was recorded on after that
    directory is removed (a worktree inside another repository, sibling copies on one task drive), so it never
    becomes a series head of the directory its path walks up to, and a brief for that directory gives its round as
    another checkout's; a code record that names a record of another checkout in its links does not make that answer
    historical, while the same link on one checkout still does."""
    import shutil

    from ouroboros import review_ledger as ledger
    from ouroboros.review_history import review_dispute_history
    from ouroboros.review_history_brief import render_review_history
    from tests.test_review_ledger import BOTH, _facts, _raw

    outer, task = tmp_path / "outer", "task-1"
    inner, copies = outer / "copy", [tmp_path / "drive" / name for name in ("first-copy", "second-copy")]
    for root in (outer, inner, *copies):
        (root / ".git").mkdir(parents=True)

    def record(root, previous=()):
        rid = ledger.write_record(tmp_path, ledger.build_commit_gate_record(
            _facts([_raw("s1", "m1", parts=BOTH, raw_text="Answer")], task_id=task), drive_root=tmp_path))["record_id"]
        ledger.revise_record(tmp_path, rid, lambda r: {**r, "surface": "change", "subject": {**r["subject"], "root": str(root)},
            "brief": {**r["brief"], "dispute_input": {"previous_records": list(previous), "gaps": []}}})
        return rid

    def read(root=outer):
        return review_dispute_history(drive_root=tmp_path, repo_root=None, task_id=task, discover=True, series_root=root)

    nested, copied = record(inner), [record(root) for root in copies]
    assert nested not in read()["series_heads"] and copied[0] in read(copies[0])["series_heads"]
    shutil.rmtree(inner)
    for root in copies:
        shutil.rmtree(root)
    assert nested not in read()["series_heads"] and read(tmp_path / "drive")["series_heads"] == []
    inner.mkdir()  # the path reused as an ordinary directory inside the outer repository (Astra RA3)
    assert nested not in read()["series_heads"]
    brief = render_review_history(read(tmp_path / "drive"), drive_root=None, repo_root=tmp_path / "drive", task_id=task)
    assert brief.count("another checkout's round") == 3  # each removed copy is its own checkout, none the drive's
    across = record(outer, previous=[nested])
    roles = {row["history_role"] for row in read()["decision_rows"] if row.get("review_record_id") == nested}
    assert roles == {"current"} and across in read()["series_heads"]
    later = record(outer, previous=[across])
    assert across not in read()["series_heads"] and later in read()["series_heads"]  # one checkout: succeeded


def test_a_continue_successor_opens_its_roots_sources_and_attempts_through_their_owner(tmp_path):
    """Carbon C1 / Astra R11, the three lifetimes on a real admitted continuation: a predecessor's letter is read by
    the reader the successor's resident part advertises (its owner named in it; the predecessor's own relative reader
    resolves under the reading task), the predecessor's paid commit gate attempt on its own data folder joins the
    successor's dispute as the pool reads it, and a hop that failed to read once is read again, never remembered
    short. The predecessor's own part keeps its own task-relative reader."""
    from unittest.mock import patch

    from ouroboros import review_history_view as view, review_ledger as ledger, review_resident_rows as resident
    from ouroboros.owner_continue import binding_sha
    from ouroboros.review_history import review_dispute_history
    from ouroboros.review_state import AdvisoryReviewState, CommitAttemptRecord, make_repo_key, save_state
    from ouroboros.task_results import write_task_result
    from ouroboros.task_store import patch_document
    from ouroboros.tools.chronicle import _memory_read
    from ouroboros.tools.registry import ToolContext
    from supervisor.continuation_admission import continuation_ancestry
    from tests.test_review_ledger import BOTH, _facts, _raw

    here, pred, child = tmp_path / "here", "root-predecessor", "root-successor"
    (here / ".git").mkdir(parents=True)
    write_task_result(tmp_path, pred, "completed", chat_id=7)
    write_task_result(tmp_path, child, "running", chat_id=7)
    binding = {"successor_task_id": child}
    patch_document(tmp_path, child, lambda row: {**row, "metadata": {"continuation": {"predecessor_task_id": pred}}})
    patch_document(tmp_path, pred, lambda row: {**row, "continued_by": {
        "successor_task_id": child, "binding": binding, "binding_sha256": binding_sha(binding), "state": "admitted"}})
    assert continuation_ancestry(tmp_path, child) == (child, pred)
    own = tmp_path / "state" / "headless_tasks" / pred / "data"
    own.mkdir(parents=True)
    state = AdvisoryReviewState()
    state.attempts = [CommitAttemptRecord(ts="2026-10-09T01:00:00Z", commit_message="legacy", status="reviewed",
                                          repo_key=make_repo_key(here), task_id=pred, root_task_id=pred, attempt=1,
                                          paid=True, critical_findings=[{"item": "c", "reason": "UNBOUND ROOT FINDING"}])]
    save_state(own, state)
    rid = ledger.write_record(tmp_path, ledger.build_commit_gate_record(_facts(
        [_raw("s1", "m1", parts=BOTH, raw_text="VERBATIM ROOT LETTER")], task_id=pred), drive_root=tmp_path))["record_id"]
    ledger.revise_record(tmp_path, rid, lambda r: {**r, "surface": "change", "subject": {**r["subject"], "root": str(here)}})

    def answer_reader(task):
        dispute = review_dispute_history(drive_root=tmp_path, repo_root=None, task_id=task, discover=True)
        part = next(row for row in view._change_rows(view.split_review_history(dispute)["mandatory"], task)
                    if row[resident.REVIEW_CONTEXT_INDEX_KEY].get("record") == rid)
        entries = resident._resident_view(part)["addresses"].values()
        return dispute, next(e["read"] for e in entries if "answer of seat" in e["what"])

    successor, read = answer_reader(child)
    assert read["tool"] == "memory_read" and read["arguments"]["source_ref"]["task_id"] == pred
    assert "VERBATIM ROOT LETTER" in _memory_read(ToolContext(task_id=child, drive_root=tmp_path, repo_dir=here),
                                                   **read["arguments"])
    assert "UNBOUND ROOT FINDING" in str(successor["rounds"])  # the root's own-folder paid attempt joins
    [legacy] = [r for r in successor["rounds"] if "UNBOUND ROOT FINDING" in str(r)]
    assert legacy.get("task_id") == pred  # attributed to the root that paid it (Astra RA3), in its gap too
    assert any(g["source"].get("task_id") == pred and g["source"].get("attempt") == 1 for g in successor["gaps"])
    assert answer_reader(pred)[1]["tool"] == "read_file"  # the owner reads its own source as before
    with patch("supervisor.continuation_admission._root_result", side_effect=OSError("temporarily unavailable")):
        short = review_dispute_history(drive_root=tmp_path, repo_root=None, task_id=child, discover=True)
    again = review_dispute_history(drive_root=tmp_path, repo_root=None, task_id=child, discover=True)
    assert rid not in str(short["rounds"]) and rid in str(again["rounds"])  # read again once the hop reads
    lineage = [g for g in short["gaps"] if "Continue lineage" in g["reason"]]  # stated, as the allowance states it
    assert lineage and short["status"] == "source_unavailable" and not [
        g for g in again["gaps"] if "Continue lineage" in g["reason"]]


def test_the_dispute_counts_sends_as_the_paid_pool_does_and_names_a_kept_paid_wave_it_cannot_show(tmp_path):
    """Astra RA4D (#4511 interplay), both directions: two credible sends of one local attempt number (different retry
    keys and starts, in two attempt stores) are two rounds, a send replicated in both stores is one; a paid wave
    the canonical accounting keeps whose attempt row and record cannot be read is a named gap, never an empty
    "complete" dispute, while a work without such a receipt stays plainly empty."""
    from ouroboros.review_history import review_dispute_history
    from ouroboros.review_state import AdvisoryReviewState, CommitAttemptRecord, make_repo_key, save_state

    repo, canonical, own = tmp_path / "repo", tmp_path / "data", tmp_path / "own"
    (repo / ".git").mkdir(parents=True)

    def attempt(words, retry, started):
        return CommitAttemptRecord(ts=started, commit_message="legacy", status="reviewed", repo_key=make_repo_key(repo),
                                   task_id="t", root_task_id="t", attempt=1, paid=True, tool_name="commit_reviewed",
                                   review_retry_key=retry, started_ts=started,
                                   critical_findings=[{"item": "c", "reason": words}])
    first, second = attempt("FIRST SEND", "k1", "2026-11-01T00:00:00Z"), attempt("SECOND SEND", "k2", "2026-11-02T00:00:00Z")
    for folder, rows in ((canonical, [first]), (own, [second, attempt("FIRST SEND", "k1", "2026-11-01T00:00:00Z")])):
        state = AdvisoryReviewState()
        state.attempts = rows
        save_state(folder, state)
    rounds = str(review_dispute_history(drive_root=canonical, repo_root=None, task_id="t", attempts_root=own)["rounds"])
    assert rounds.count("FIRST SEND") == 1 and rounds.count("SECOND SEND") == 1
    assert review_dispute_history(drive_root=tmp_path / "empty", repo_root=None, task_id="t")["gaps"] == []
    kept = AdvisoryReviewState()  # its own drive retired, its index row lost: only the canonical receipt is left
    kept.paid_code_waves = [{"root_task_id": "t", "review_budget_repo_key": "", "repo_key": make_repo_key(repo),
                             "tool_name": "commit_reviewed", "task_id": "t", "attempt": 2, "review_retry_key": "k3",
                             "started_ts": "2026-11-03T00:00:00Z"}]
    save_state(tmp_path / "kept", kept)
    shown = review_dispute_history(drive_root=tmp_path / "kept", repo_root=None, task_id="t")
    assert shown["status"] == "source_unavailable" and [(g["source"].get("attempt"), g["source"].get("started"))
                                                         for g in shown["gaps"]] == [(2, "2026-11-03T00:00:00Z")]
    from ouroboros import review_ledger as ledger  # an unpaid record with the same retry key stands in for nothing
    from tests.test_review_ledger import _facts, _raw

    free = ledger.write_record(tmp_path / "kept", ledger.build_wave_record(_facts(
        [_raw("s", "m", status="error", operation_state="not_dispatched")], task_id="t", retry_key="k3"),
        surface="change", drive_root=tmp_path / "kept"))["record_id"]
    again = review_dispute_history(drive_root=tmp_path / "kept", repo_root=None, task_id="t", include_records=[free])
    assert [g["source"].get("attempt") for g in again["gaps"] if "accounting keeps" in g["reason"]] == [2]
    preview = review_dispute_history([], drive_root=None, repo_root=None, task_id="")  # no store: nothing to reconcile
    assert preview["status"] == "complete" and preview["gaps"] == []

    # Carbon RA6D-F1, Astra RA6D D9: a receipt is shown by its paid send, by the dispatched record it names, or (from
    # before receipts named records) by one surviving dispatched record of its checkout, task and retry key.
    def paid_record(retry):
        rid = ledger.write_record(tmp_path / "kept", ledger.build_commit_gate_record(_facts(
            [_raw("s1", "m1")], task_id="t", retry_key=retry), drive_root=tmp_path / "kept"))["record_id"]
        ledger.revise_record(tmp_path / "kept", rid, lambda r: {**r, "subject": {**r["subject"], "root": str(repo)}})
        return rid
    survived = paid_record("k3")  # the own drive retired, the record kept on the canonical root
    gaps = lambda shown: [g["source"].get("attempt") for g in shown["gaps"] if "accounting keeps" in g["reason"]]  # noqa: E731
    assert gaps(review_dispute_history(drive_root=tmp_path / "kept", repo_root=None, task_id="t",
                                       include_records=[survived])) == []  # a pre-record receipt, its record shown
    named = paid_record("k4")
    kept.paid_code_waves.append({**kept.paid_code_waves[0], "attempt": 3, "review_retry_key": "k4",
                                 "started_ts": "2026-11-04T00:00:00Z", "review_record_id": named})
    kept.paid_code_waves.append({**kept.paid_code_waves[0], "attempt": 3, "review_retry_key": "k5",  # same send, other key
                                 "started_ts": "2026-11-04T00:00:00Z"})
    kept.attempts = [CommitAttemptRecord(ts="2026-11-04T00:00:00Z", commit_message="snapshot", status="reviewed",
                                         repo_key=make_repo_key(repo), task_id="t", root_task_id="t", attempt=3,
                                         paid=False, tool_name="commit_reviewed", review_retry_key="k5",
                                         started_ts="2026-11-04T00:00:00Z")]  # an unpaid worker snapshot of that send
    save_state(tmp_path / "kept", kept)
    mixed = review_dispute_history(drive_root=tmp_path / "kept", repo_root=None, task_id="t",
                                   include_records=[survived, named])
    assert gaps(mixed) == [3]  # the k5 send: neither the unpaid snapshot nor the k4 send's record shows it


@pytest.mark.parametrize("case,gap", [("removed checkout", False), ("enclosing checkout", True),
                                      ("one record for two sends", True), ("old pending preparation", True)])
def test_a_receipt_from_before_records_meets_only_its_own_proven_record(tmp_path, case, gap):
    """Carbon RA7F-F2 / Astra RA7F R4, R3, R5, both directions: a receipt that names no record is met by a surviving
    dispatched record of its RECORDED checkout (a removed worktree keeps its own identity, and the enclosing checkout's
    receipt never takes the nested record), by no record a surviving paid row already names (two sends, one record:
    the second send stays a gap), and never by a seat whose launch is unproven (an older pending preparation)."""
    import shutil

    from ouroboros import review_ledger as ledger
    from ouroboros.review_history import review_dispute_history
    from ouroboros.review_state import AdvisoryReviewState, CommitAttemptRecord, make_repo_key, save_state
    from tests.test_review_ledger import _facts, _raw

    drive, outer = tmp_path / "data", tmp_path / "outer"
    nested = outer / "worktrees" / "wt-1"
    (outer / ".git").mkdir(parents=True)
    nested.mkdir(parents=True)
    (nested / ".git").write_text("gitdir: elsewhere\n", encoding="utf-8")
    keys = {"outer": make_repo_key(outer), "nested": make_repo_key(nested)}

    def record(root, **raw):
        rid = ledger.write_record(drive, ledger.build_commit_gate_record(_facts(
            [_raw("s1", "m1", **raw)], task_id="t", retry_key="k"), drive_root=drive))["record_id"]
        ledger.revise_record(drive, rid, lambda r: {**r, "subject": {**r["subject"], "root": str(root)}})
        return rid

    def receipt(key, started):
        return {"root_task_id": "t", "review_budget_repo_key": "", "repo_key": keys[key], "tool_name": "commit_reviewed",
                "task_id": "t", "attempt": 1, "review_retry_key": "k", "started_ts": started}
    state = AdvisoryReviewState()
    if case in ("removed checkout", "enclosing checkout"):
        rid = record(nested)
        state.paid_code_waves = [receipt("nested" if case == "removed checkout" else "outer", "2026-11-01T00:00:00Z")]
        shutil.rmtree(nested)  # an ordinary retirement of the temporary checkout
    elif case == "one record for two sends":
        rid = record(outer)
        state.paid_code_waves = [receipt("outer", "2026-11-01T00:00:00Z"), receipt("outer", "2026-11-02T00:00:00Z")]
        state.attempts = [CommitAttemptRecord(ts="2026-11-01T00:00:00Z", commit_message="first", status="reviewed",
                                              repo_key=keys["outer"], task_id="t", root_task_id="t", attempt=1, paid=True,
                                              tool_name="commit_reviewed", review_retry_key="k",
                                              started_ts="2026-11-01T00:00:00Z", review_record_id=rid)]
    else:
        rid = record(outer, status="pending", operation_state="pending_dispatch")
        state.paid_code_waves = [receipt("outer", "2026-11-01T00:00:00Z")]
    save_state(drive, state)
    shown = review_dispute_history(drive_root=drive, repo_root=None, task_id="t", include_records=[rid])
    missing = [g["source"].get("started") for g in shown["gaps"] if "accounting keeps" in g["reason"]]
    assert missing == ((["2026-11-02T00:00:00Z"] if case == "one record for two sends" else ["2026-11-01T00:00:00Z"])
                       if gap else []), shown["gaps"]


def test_a_rejoin_names_only_what_its_dispatched_seats_were_given_and_keeps_its_presented_list(tmp_path):
    """Astra RA2 repair 6, both directions. A retained paid brief belongs to the rejoin only once its exact bytes
    open: a removed source is a gap naming its seat, never "complete". A seat prepared but never dispatched is no paid
    seat, whatever brief was prepared for it, and names no gap. A wave whose briefs are not retained reads again only
    the records it presented, never one a later link reaches."""
    from types import SimpleNamespace

    from ouroboros import review_ledger as ledger
    from ouroboros.review_history import prepare_history
    from tests.test_review_ledger import _facts, _plan, _raw

    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)

    def wave(task, raws, rows=None, presented=()):
        rid = ledger.write_record(tmp_path, ledger.build_wave_record(_facts(raws, task_id=task, **(
            {"rows": rows} if rows else {})), surface="change", drive_root=tmp_path))["record_id"]
        ledger.revise_record(tmp_path, rid, lambda r: {**r, "subject": {**r["subject"], "root": str(repo)}, "brief": {
            **r["brief"], "dispute_input": {"previous_records": list(presented), "presented_records": list(presented),
                                            "gaps": []}}})
        return rid

    def rejoin(task, rid):
        return prepare_history(SimpleNamespace(task_id=task, drive_root=tmp_path, repo_dir=repo,
                                               _current_review_record_id=rid, _review_reconcile_only=True), None, "")

    mixed = wave("mixed", [_raw("ran", "m")], rows=[_plan("ran", "m"), _plan("never-sent", "n", parts=("change", "coupling"))])
    paid = rejoin("mixed", mixed)
    assert [b["seat_id"] for b in paid["paid_briefs"]] == ["ran"] and paid["status"] == "complete"
    prompt = next(s for s in ledger.load_record(tmp_path, mixed)["rows"][0]["source_refs"] if s["role"] == "prompt")
    delete_source(tmp_path, "mixed", prompt["ref"]["path"])
    gone = rejoin("mixed", mixed)
    assert gone["status"] == "source_unavailable" and not gone.get("paid_briefs")
    assert any(g["source"].get("seat_id") == "ran" for g in gone["gaps"])
    earlier = wave("pinned", [_raw("s", "m", raw_text="PAID FRONTIER HAD THIS RECORD")])
    late = wave("pinned", [_raw("s", "m", raw_text="NOT IN THE PAID FRONTIER")])
    unretained = wave("pinned", [_raw("s", "m")], presented=[earlier])
    ledger.revise_record(tmp_path, unretained, lambda r: {**r, "rows": [{**seat, "source_refs": [
        s for s in seat["source_refs"] if s.get("role") != "prompt"]} for seat in r["rows"]]})
    ledger.revise_record(tmp_path, earlier, lambda r: {**r, "brief": {**r["brief"], "dispute_input": {
        "previous_records": [late], "gaps": []}}})  # a link written after the paid wave was dispatched
    again = rejoin("pinned", unretained)
    assert [r.get("review_record_id") for r in again["rounds"]] == [earlier] and again["status"] == "source_unavailable"


@pytest.mark.parametrize("delegated", [False, True], ids=["native", "delegated"])
def test_a_rejoin_counts_the_ledgers_dispatch_fact_and_the_whole_brief_a_paged_landing_names(tmp_path, delegated):
    """Astra RA3, both directions. A seat whose row is error-shaped but whose physical operation never started
    (``operation_state=not_dispatched``) is no paid seat, as the ledger's own verdict says; the seat that ran is. A
    paged landing is a pointer: the paid seat was given the complete brief it names, so the rejoin is complete only
    while those exact bytes open (named beside the landing), and a removed page is a gap naming its seat, never
    "complete" on the landing's digest alone. Either transport's landing resolves to the same stored brief."""
    from types import SimpleNamespace

    from ouroboros import review_ledger as ledger, task_source_store as tss
    from ouroboros.artifacts import store_actor_source_bytes
    from ouroboros.review_history import prepare_history
    from ouroboros.tools.review_brief_coupling import COMPLETE_BRIEF_SOURCE, paged_review_text
    from tests.test_review_ledger import _facts, _plan, _raw

    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    whole = "THE WHOLE BRIEF, ITS EARLIER ROUNDS IN IT — " * 400
    page = store_actor_source_bytes(tmp_path, "paged", category="context_checkpoints", source_id=COMPLETE_BRIEF_SOURCE,
                                    data=whole.encode("utf-8"), extension="txt")
    view = {**page, "session_relative_path": f".review-drive/paged/{page['sha256']}.txt"}
    landing = paged_review_text(whole, view, label="review brief", delegated=delegated) + "ANSWER FORMAT"
    facts = _facts([_raw("ran", "m"), _raw("deadline", "n", status="error", operation_state="not_dispatched"),
                    _raw("paused", "p", status="error", operation_state="pending_dispatch",
                         usage={"owner_pause_preparing": True}),  # paused before its first launch: no reviewer sent
                    _raw("running", "r", status="error", operation_state="in_flight"),  # sent, its answer pending
                    _raw("older", "o", status="error", operation_state="pending_dispatch")],  # an older row: unknown
                   task_id="paged", rows=[_plan("ran", "m", brief_sha="sha-paged"), _plan("deadline", "n"),
                                          _plan("paused", "p"), _plan("running", "r"), _plan("older", "o")])
    facts["structured"]["brief_texts"] = {**facts["structured"]["brief_texts"], "sha-paged": landing}
    rid = ledger.write_record(tmp_path, ledger.build_wave_record(facts, surface="change", drive_root=tmp_path))["record_id"]
    ledger.revise_record(tmp_path, rid, lambda r: {**r, "subject": {**r["subject"], "root": str(repo)}, "brief": {
        **r["brief"], "dispute_input": {"previous_records": [], "presented_records": [], "gaps": []}}})
    assert ledger.row_verdict(ledger.load_record(tmp_path, rid)["rows"][1]) == ledger.VERDICT_NOT_DISPATCHED

    def rejoin():
        return prepare_history(SimpleNamespace(task_id="paged", drive_root=tmp_path, repo_dir=repo,
                                               _current_review_record_id=rid, _review_reconcile_only=True), None, "")

    paid = rejoin()
    assert [b["seat_id"] for b in paid["paid_briefs"]] == ["ran", "running"], paid
    assert [g["source"].get("seat_id") for g in paid["gaps"]] == ["older"]  # unknown: neither paid nor unsent (RA5F F4)
    paid = {**paid, "status": "complete", "gaps": []}  # the checks below concern the paid seats
    brief = paid["paid_briefs"][0]
    assert brief["complete_brief"]["sha256"] == page["sha256"] != hashlib.sha256(landing.encode("utf-8")).hexdigest()
    assert brief["complete_brief"]["path"] == page["path"] and brief["complete_brief"]["size"] == len(whole.encode())
    retained = tmp_path / "state" / "headless_tasks" / "paged" / "data"  # the task's own drive keeps the page
    raw_page = tss.get_source_bytes(tmp_path, "paged", page["path"])
    assert isinstance(raw_page, bytes)
    tss.put_source(retained, "paged", page["path"], raw_page, category="context_checkpoints", source_id=COMPLETE_BRIEF_SOURCE)
    delete_source(tmp_path, "paged", page["path"])
    moved = rejoin()
    assert moved["paid_briefs"][0]["complete_brief"]["sha256"] == page["sha256"]
    assert [g["source"].get("seat_id") for g in moved["gaps"]] == ["older"]
    delete_source(retained, "paged", page["path"])  # gone everywhere now; the landing stays byte-exact
    gone = rejoin()
    assert gone["status"] == "source_unavailable" and [b["seat_id"] for b in gone.get("paid_briefs") or []] == ["running"]
    assert sorted(g["source"].get("seat_id") for g in gone["gaps"] if g["source"].get("seat_id")) == ["older", "ran"]
    unsent = ledger.write_record(tmp_path, ledger.build_wave_record(_facts(  # the whole panel paused before launch
        [_raw("paused", "p", status="error", operation_state="pending_dispatch", usage={"owner_pause_preparing": True})],
        task_id="paged", rows=[_plan("paused", "p")]), surface="change", drive_root=tmp_path))["record_id"]
    ledger.revise_record(tmp_path, unsent, lambda r: {**r, "brief": {**r["brief"], "dispute_input": {
        "previous_records": [], "presented_records": [], "gaps": []}}})
    none = prepare_history(SimpleNamespace(task_id="paged", drive_root=tmp_path, repo_dir=repo,
                                           _current_review_record_id=unsent, _review_reconcile_only=True), None, "")
    assert none["status"] == "complete" and none["paid_briefs"] == [] and not none["gaps"]  # no lost-source diagnosis
    from ouroboros.tools.review_brief_coupling import paged_brief_page
    assert paged_brief_page("A BRIEF DELIVERED WHOLE") is None
    with pytest.raises(ValueError):  # a landing whose page is no stored brief is never read, nor taken for whole
        paged_brief_page(paged_review_text(whole, {**view, "path": "../../outside.txt"}, label="review brief",
                                           delegated=False))


@pytest.mark.parametrize("retrieves", [False, True], ids=["packet", "retrieving"])
def test_the_public_brief_finds_a_ledger_only_record_cold_and_passes_a_prepared_history_intact(
        staged_body, tmp_path, monkeypatch, retrieves):
    """Astra R7, both directions, for a packet and a retrieving seat. Built cold (no prepared history), the public
    two-part brief reads the task's dispute as the gate prepares a new wave: a record whose attempt row is gone, found
    only in the ledger index, reaches the seat, with the paid commit attempt on the task's own data folder
    (``attempts_root``) and the comparison against the checkout's series (Astra RA2: one cold preparer). Given a
    prepared history (a paid frontier), it passes intact: a record written after that preparation stays out."""
    from types import SimpleNamespace

    from ouroboros import capability_evidence, reviewer_window
    from ouroboros import review_ledger as ledger
    from ouroboros.review_history import prepare_history
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.review_admission import build_two_part_brief
    from ouroboros.tools.review_subject import ReviewSubjectSpec, freeze_subject
    from tests.test_review_ledger import BOTH, _answer, _facts, _raw

    monkeypatch.setattr(reviewer_window, "reviewer_context_window", lambda *a, **k: 1_000_000)
    monkeypatch.setattr(capability_evidence, "probe", lambda *a, **k: None)
    root = Path(staged_body["repo"])
    drive = tmp_path / "data"
    frozen = freeze_subject(ToolContext(repo_dir=root, drive_root=drive), ReviewSubjectSpec(
        root_kind="system_repo", root=str(root), kind="index", governance_root=str(root), surface="change", layer="body"))

    def record(words):
        answers = {"change": _answer("change", "FAIL", [{"item": "parser", "verdict": "FAIL", "severity": "critical",
                                                          "reason": words}]), "coupling": _answer("coupling")}
        rid = ledger.write_record(drive, ledger.build_commit_gate_record(_facts(
            [_raw("s1", "m1", parts=BOTH, raw_text=words, answers=answers)], task_id="public-task"), drive_root=drive))[
            "record_id"]
        ledger.revise_record(drive, rid, lambda r: {**r, "surface": "change", "subject": {**r["subject"], "root": str(root)}})
        return rid

    def brief(history, **folder):
        return build_two_part_brief(frozen, {"slot_id": "fresh", "model": "fake/reviewer", "route": "api_chat",
                                             "retrieves": retrieves}, drive_root=drive, task_id="public-task",
                                    review_history=history, **(folder or {"attempts_root": own}))["system"]
    from ouroboros.review_state import AdvisoryReviewState, CommitAttemptRecord, make_repo_key, save_state
    own, state = tmp_path / "own", AdvisoryReviewState()
    state.attempts = [CommitAttemptRecord(ts="2026-10-09T01:00:00Z", commit_message="legacy", status="reviewed",
                                          repo_key=make_repo_key(root), task_id="public-task", root_task_id="public-task",
                                          attempt=1, paid=True, critical_findings=[{"item": "c", "reason": "OWN FOLDER FINDING"}])]
    save_state(own, state)
    record("LEDGER ONLY FINDING")  # no attempt row anywhere: only the index names it
    cold = brief([])
    assert "LEDGER ONLY FINDING" in cold and "OWN FOLDER FINDING" in cold and "Change since earlier reviews" in cold
    # Astra RA3 / Fable N3: by default (no ``attempts_root``) the public builder reads the task's own retained data
    # folder at its standard placement, as the gate does; a folder at no retained placement is never guessed.
    assert "OWN FOLDER FINDING" not in brief([], attempts_root=None) and "LEDGER ONLY FINDING" in cold
    save_state(drive / "state" / "headless_tasks" / "public-task" / "data", state)
    default = brief([], attempts_root=None)
    assert "OWN FOLDER FINDING" in default and "LEDGER ONLY FINDING" in default and "Change since earlier" in default
    ctx = SimpleNamespace(drive_root=drive, task_id="public-task", repo_dir=root, _current_review_record_id="",
                          _current_review_attempt_number=0, _current_review_tool_name="review_change")
    prepared = prepare_history(ctx, None, "")
    record("WRITTEN AFTER THE FRONTIER")
    frontier = brief(prepared)
    assert "LEDGER ONLY FINDING" in frontier and "WRITTEN AFTER THE FRONTIER" not in frontier
    assert "WRITTEN AFTER THE FRONTIER" in brief([])


def test_a_seats_parsed_answer_is_said_once_and_raw_only_commentary_stays_whole(tmp_path):
    """Astra R10 / RA2, Carbon C4, both directions, through the real parser. An entry of a seat's raw answer that its
    parsed answer holds verbatim (every key, equal value) is the same words twice: the round names it in the index
    (``{"in_index": item}``) with the exact reader, and the index keeps the operative words, which a seat without
    tools reads in its own brief. A PASS row the record does not keep, an entry with a field the parser drops (a
    boolean, a value already said elsewhere) and prose around the JSON stay whole. Rounds are named by their record,
    not "Round ?"."""
    import json

    from ouroboros import review_ledger as ledger
    from ouroboros.review_history import review_dispute_history
    from ouroboros.review_history_brief import render_review_history
    from ouroboros.triad_review import parse_two_part_answer
    from tests.test_review_ledger import _facts, _raw

    def seat(slot, raw):
        answers = parse_two_part_answer(raw, ["change"], model_label="m-" + slot, slot_id=slot) or {}
        for answer in answers.values():
            answer.pop("items", None)  # as the seat parser records it
        return _raw(slot, "m-" + slot, "responded" if answers else "parse_failure", parts=("change",), raw_text=raw,
                    **({"answers": answers} if answers else {"answers": None}))

    finding = {"item": "parser", "verdict": "FAIL", "severity": "critical", "reason": "THE PARSED REASON STANDS"}
    passed = {"item": "naming", "verdict": "PASS", "severity": "advisory", "reason": "A PASS ROW ONLY THE LETTER KEEPS"}
    raws = [seat("s1", json.dumps({"change": [finding, passed]})),
            seat("s2", json.dumps({"change": [{**finding, "reason": "SECOND REASON", "file": "ouroboros/dropped.py",
                                               "independently_verified": False, "alternate_evidence": "critical"}]})),
            seat("s3", "COMMENTARY AROUND THE JSON\n```json\n" + json.dumps({"change": [finding]}) + "\n```"),
            seat("s4", '{"change": [{"item": "parser", "verdict": "FAIL", "severity": "critical", '
                       '"reason": "A FIRST INDEPENDENT REASON", "reason": "A SECOND REASON"}]}')]  # duplicate keys
    rid = ledger.write_record(tmp_path, ledger.build_commit_gate_record(_facts(raws, task_id="words-task"),
                                                                        drive_root=tmp_path))["record_id"]
    history = review_dispute_history(drive_root=tmp_path, repo_root=None, task_id="words-task", previous_records=[rid])
    assert {(r["seat_id"], r["part"]) for r in history["decision_rows"] if r["decision_kind"] == "review_part"
            and r["status"]["response_status"] == "responded"} >= {("s1", "change"), ("s2", "change")}
    text = render_review_history(history, drive_root=None, repo_root=None)
    assert text.count("THE PARSED REASON STANDS") == 2  # s1's words once, in the index; s3's raw stays whole
    assert "COMMENTARY AROUND THE JSON" in text and "ouroboros/dropped.py" in text and "A PASS ROW ONLY THE LETTER" in text
    assert "independently_verified" in text and "alternate_evidence" in text  # a dropped field stays with its key
    assert "A FIRST INDEPENDENT REASON" in text  # not strictly decodable: the raw text stays (Astra RA3)
    assert text.count('\\"in_index\\": \\"parser\\"') == 1 and f"### Round {rid}" in text and "### Round ?" not in text
    index = json.loads(text.split("### Recorded review dispute index", 1)[1].split("```json\n", 1)[1].split("\n```", 1)[0])
    [s1] = [r for r in index["decision_rows"] if r.get("seat_id") == "s1" and r.get("part") == "change"]
    assert s1["status"]["recorded_verdict"] == "FAIL" and s1["reason"]["findings"][0]["reason"] == finding["reason"]


def test_a_brief_gives_whole_rounds_for_its_checkout_and_the_named_review_and_a_note_keeps_verdict_and_address(tmp_path):
    """Fable D5 / item 12, both directions. A brief for one checkout carries that checkout's rounds and the review the
    author named whole; another checkout's round is its record, standing and the author's answer, its decisions
    verbatim in the index (C11's letters exceed a counted seat's window; the decision list is what every seat reads
    whole). An author's single note on a CURRENT decision replaces the critic's words in what the next panel reads,
    and keeps the typed verdict and the source address there."""
    import json
    from types import SimpleNamespace

    from ouroboros import review_ledger as ledger
    from ouroboros.review_history import review_dispute_history
    from ouroboros.review_history_brief import render_review_history
    from ouroboros.review_history_view import decision_entries, publish_review_history_view, retain_review_history_view
    from tests.test_review_history_view import capsule
    from tests.test_review_ledger import BOTH, _answer, _facts, _raw

    here, there, named = tmp_path / "here", tmp_path / "there", tmp_path / "named"
    for root in (here, there, named):
        (root / ".git").mkdir(parents=True)

    def record(root, words):
        answers = {"change": _answer("change", "FAIL", [{"item": "parser", "verdict": "FAIL", "severity": "critical",
                                                          "reason": words}]), "coupling": _answer("coupling")}
        rid = ledger.write_record(tmp_path, ledger.build_commit_gate_record(_facts(
            [_raw("s1", "m1", parts=BOTH, raw_text="LETTER OF " + words, answers=answers)]), drive_root=tmp_path))["record_id"]
        ledger.revise_record(tmp_path, rid, lambda r: {**r, "surface": "change", "subject": {**r["subject"], "root": str(root)},
            "brief": {**r["brief"], "dispute_input": {"previous_records": [], "gaps": [], "rebuttal": None}}})
        return rid
    ids = [record(here, "HERE FINDING"), record(there, "THERE FINDING"), record(named, "NAMED FINDING")]
    history = review_dispute_history(drive_root=tmp_path, repo_root=None, task_id="task-1", previous_records=ids)
    history["comparison"] = {"anchors": [{"review_record_id": ids[2], "named": True, "relation": "unavailable",
                                          "reason": "test"}]}
    text = render_review_history(history, drive_root=None, repo_root=here)
    for words in ("HERE FINDING", "THERE FINDING", "NAMED FINDING"):
        assert words in text  # every decision verbatim in the index
    assert "LETTER OF HERE FINDING" in text and "LETTER OF NAMED FINDING" in text
    assert "LETTER OF THERE FINDING" not in text and "another checkout's round" in text
    assert "LETTER OF THERE FINDING" in render_review_history(history, drive_root=None, repo_root=None)

    current = next(e for e in decision_entries(history) if e["bound_decision"] and e["row"]["review_record_id"] == ids[0]
                   and e["row"]["decision_kind"] == "review_part" and e["row"]["history_role"] == "current")
    note = {"bound_decision": current["bound_decision"], "remark": "AUTHOR NOTE: refresh nit, fixed in the next commit",
            "reason": "AUTHOR REASON: the parser path was rewritten"}
    pointer = retain_review_history_view(tmp_path, "task-1", capsule=capsule([]), covered=[], review_notes=[note],
                                         applied_receipt={"status": "applied", "view_revision": "d" * 64})
    publish_review_history_view(SimpleNamespace(task_id="task-1", drive_root=tmp_path), capsule([]),
                                {"status": "applied"}, pointer=pointer)
    shown = render_review_history(review_dispute_history(drive_root=tmp_path, repo_root=None, task_id="task-1",
                                                         previous_records=ids), drive_root=tmp_path, repo_root=here,
                                  task_id="task-1")
    index = json.loads(shown.split("### Recorded review dispute index", 1)[1].split("```json\n", 1)[1].split("\n```", 1)[0])
    [row] = [r for r in index["decision_rows"] if r.get("decision_ref") == current["row"]["decision_ref"]]
    assert row["remark"] == note["remark"] and row["reason"] == note["reason"]  # the note replaces the critic's words
    assert row["status"]["recorded_verdict"] == "FAIL" and row["history_role"] == "current"
    assert row["source"] == current["row"]["source"] and row["authored_view"]["authorship"] == "actor"


def test_every_seat_reads_its_own_checkouts_rounds_whole_on_an_isolated_subject(tmp_path, monkeypatch):
    """Astra RA2, through a real review_change on an isolated worktree subject (the seats read a disposable checking
    directory): the prior-rounds section's own checkout is the subject's recorded root for every transport, so the
    packet, the native and the delegated retrieving seat each read a previous letter of that checkout whole, never
    as another checkout's round, and each reads the author's new rebuttal."""
    from ouroboros import review_ledger as ledger
    from ouroboros.tools.review_change import run_review_change
    from tests.test_review_change_end_to_end import _brief_text, _foreign_project
    from tests.test_review_ledger import _facts, _raw

    ctx, project = _foreign_project(tmp_path, monkeypatch)
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "15")
    marker, rebuttal = "PREVIOUS UNPARSED LETTER FROM THIS SAME CHECKOUT", "THE AUTHOR'S NEW REBUTTAL WORDS"
    facts = _facts([_raw("old-reviewer", "m", parts=("change",), raw_text=marker)], task_id=ctx.task_id)
    rid = ledger.write_record(ctx.drive_root, ledger.build_wave_record(facts, surface="change", drive_root=ctx.drive_root))["record_id"]
    ledger.revise_record(ctx.drive_root, rid, lambda r: {**r, "subject": {**r["subject"], "root": str(project)}, "brief": {
        **r["brief"], "dispute_input": {"previous_records": [], "gaps": []}}})
    (project / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
    briefs, sends = [], []
    _recording_seam(monkeypatch, briefs, sends)
    code = run_review_change(ctx, subject="worktree", goal="Review the change", scope="app.py", review_rebuttal=rebuttal)
    assert code.get("aggregate") == "PASS" and code["subject"].get("checkout") != code["subject"].get("root")
    assert len(briefs) == 3
    for brief in briefs:
        text = _brief_text(brief)
        assert rid in text and marker in text and rebuttal in text, brief["slot_id"]
        assert "another checkout's round" not in text, brief["slot_id"]


def test_a_brief_keeps_one_inline_copy_of_shared_words_and_a_pending_round_of_another_checkout_whole(tmp_path):
    """Astra RA2, both directions. Two seats on two checkouts answered the same raw-only bytes (the ledger keeps one
    text and names the other copy ``same_content_as``): a brief for the second checkout, which gives the first's
    round as another checkout's, writes the words back into its own whole round, so they stay inline exactly once. A
    pending round of another checkout, no settled decision of it in the index, stays whole (its subject and premise),
    and an abbreviated round names its record's reader."""
    from ouroboros import review_ledger as ledger
    from ouroboros.review_history import review_dispute_history
    from ouroboros.review_history_brief import render_review_history
    from tests.test_review_ledger import _facts, _raw

    first, second, third = (tmp_path / name for name in ("first", "second", "third"))
    same = "THE SAME INDEPENDENT RAW-ONLY WORDS, NO JSON HERE"

    def record(root, raws=None, rid=None):
        rid = rid or ledger.write_record(tmp_path, ledger.build_wave_record(_facts(raws, task_id="task-1"), surface="change",
                                                                             drive_root=tmp_path))["record_id"]
        ledger.revise_record(tmp_path, rid, lambda r: {**r, "subject": {**r["subject"], "root": str(root)}, "brief": {
            **r["brief"], "goal": "PENDING PREMISE" if root == third else r["brief"].get("goal"),
            "dispute_input": {"previous_records": [], "gaps": []}}})
        return rid

    one = record(first, [_raw("a", "m", parts=("change",), raw_text=same)])
    two = record(second, [_raw("b", "m", parts=("change",), raw_text=same)])
    raws = [_raw(slot, "m", "pending", operation_state="in_flight", late_result_pending=True) for slot in ("p1", "p2")]
    pending = record(third, rid=ledger.write_record(tmp_path, ledger.build_wave_record(
        _facts(raws, pending=True, task_id="task-1"), surface="change", drive_root=tmp_path))["record_id"])
    history = review_dispute_history(drive_root=tmp_path, repo_root=None, task_id="task-1", discover=True)
    assert {"same_content_as"} <= set(history["rounds"][1]["reviewers"][0]["response"])  # the ledger kept one text
    text = render_review_history(history, drive_root=None, repo_root=second, task_id="task-1")
    assert text.count(same) == 1 and one in text and two in text
    # whole: nothing of it in the index; only change: its root as the round's JSON spells it (escaped on Windows)
    assert "PENDING PREMISE" in text and json.dumps(str(third))[1:-1] in text and pending in text
    assert '"read": {"arguments": {"ids": ["' + one + '"]' in text or one in text.split("another checkout's round")[0]
    from ouroboros.review_history_brief import _rounds_in_brief, history_material
    [short] = [w for w in _rounds_in_brief(history["rounds"], second, set(), {one}) if w.get("review_record_id") == one]
    assert short["round"] in history_material()  # the words the seats read are review-contract material (Astra RA2)


def test_a_named_review_is_compared_beside_the_automatic_quota_never_in_place_of_a_head(tmp_path, monkeypatch):
    """Astra RA2 repair 4: the review the author names (here a result) is compared in addition to the first
    ``_COMPARED_ANCHORS`` heads of the checkout's code series, so naming it defers no code head; heads beyond the
    quota are named as not compared, and a named head is compared once."""
    from types import SimpleNamespace

    from ouroboros import review_history

    monkeypatch.setattr(review_history, "_current_subject", lambda ctx, frozen: dict.fromkeys(
        ("root", "kind", "base", "head", "tree", "surface"), "x"))
    monkeypatch.setattr(review_history, "_anchor", lambda ctx, drive, rid, now, *, named, excerpt: {
        "review_record_id": rid, "named": named, "relation": "changed"})
    ctx, heads = SimpleNamespace(drive_root=tmp_path, task_id="t"), ["h1", "h2", "h3", "h4", "h5"]
    out = review_history.subject_comparison(ctx, None, heads, named="result-1")
    assert [a["review_record_id"] for a in out["anchors"]] == ["result-1", "h1", "h2", "h3", "h4"]
    assert out["not_compared"] == ["h5"]
    again = review_history.subject_comparison(ctx, None, heads, named="h2")
    assert [a["review_record_id"] for a in again["anchors"]] == ["h2", "h1", "h3", "h4", "h5"] and again["not_compared"] == []


@pytest.mark.parametrize("window", ["fits", "unfit", "sizing", "none"])
@pytest.mark.parametrize("route,retrieves", [("api_chat", False), ("api_chat", True), ("agent_session", True)],
                         ids=["packet", "native", "delegated"])
def test_a_seat_reads_other_checkouts_rounds_whole_when_its_own_window_holds_them(
        staged_body, tmp_path, monkeypatch, route, retrieves, window):
    """A2_REWORK 12 (Fable D5: no blanket cap), both directions for each transport's own fit. A seat whose evidenced
    window holds the whole reading gets every round whole (another checkout's letter inline); one that cannot,
    measured against its own window (the packet's fit ladder; the retrieving brief's complete reading), gets the
    shortened rounds with every decision verbatim in the index, the letters by address and the words saying why. A
    window with no evidence is measured against the sizing figure the seat is sized with (Fable F2, BIBLE P1: unknown,
    not denied); only a route with no number at all reads the conservative shortened rounds, said so."""
    from ouroboros import capability_evidence, reviewer_window
    from ouroboros import review_ledger as ledger
    from ouroboros.reviewer_window import ReviewerWindow
    from ouroboros.tools import review as review_tool
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.review_admission import build_two_part_brief
    from ouroboros.tools.review_subject import ReviewSubjectSpec, freeze_subject
    from tests.test_review_ledger import BOTH, _answer, _facts, _raw

    # A delegated seat's letter takes the whole reading past its inline ceiling (400,000 characters): Carbon RA4D-F3.
    letter = "THE OTHER CHECKOUT'S WHOLE LETTER " + "evidence " * (60_000 if route == "agent_session" else 20_000)
    if window == "none" and not retrieves:
        pytest.skip("a packet seat is always sized with a number (the ladder's own sizing window)")
    tokens = {"fits": 1_000_000, "unfit": 90_000, "sizing": 1_000_000, "none": 0}[window]
    status = "confirmed" if window in ("fits", "unfit") else ""
    monkeypatch.setattr(reviewer_window, "resolve_reviewer_window", lambda model, **_k: ReviewerWindow(
        window_tokens=tokens if status else 0, status=status, model=model))
    monkeypatch.setattr("ouroboros.tools.scope_window.scope_window", lambda model, **_k: ReviewerWindow(
        window_tokens=tokens, status=status, model=model))
    for owner in (review_tool, reviewer_window):
        monkeypatch.setattr(owner, "reviewer_context_window", lambda *a, **k: tokens)
    monkeypatch.setattr(capability_evidence, "probe", lambda *a, **k: None)
    root, drive, there = Path(staged_body["repo"]), tmp_path / "data", tmp_path / "there"
    (there / ".git").mkdir(parents=True)
    frozen = freeze_subject(ToolContext(repo_dir=root, drive_root=drive), ReviewSubjectSpec(
        root_kind="system_repo", root=str(root), kind="index", governance_root=str(root), surface="change", layer="body"))
    answers = {"change": _answer("change", "FAIL", [{"item": "parser", "verdict": "FAIL", "severity": "critical",
                                                      "reason": "THERE FINDING"}]), "coupling": _answer("coupling")}
    rid = ledger.write_record(drive, ledger.build_commit_gate_record(_facts(
        [_raw("s1", "m1", parts=BOTH, raw_text=letter, answers=answers)], task_id="public-task"), drive_root=drive))[
        "record_id"]
    ledger.revise_record(drive, rid, lambda r: {**r, "surface": "change", "subject": {**r["subject"], "root": str(there)}})
    brief = build_two_part_brief(frozen, {"slot_id": "fresh", "model": "fake/reviewer", "route": route,
                                          "retrieves": retrieves}, drive_root=drive, task_id="public-task",
                                 review_history=[])
    text, manifest = brief["system"], brief.get("manifest") or {}
    if manifest.get("brief_delivery") == "paged":  # the complete brief as the seat reads it (stored under drive_root)
        from ouroboros.artifacts import read_actor_source_bytes

        text = read_actor_source_bytes(drive, "public-task", manifest["brief_source"]).decode("utf-8")
    assert "THERE FINDING" in text, len(text)  # the decision, verbatim in the index, in every reading
    if route == "agent_session":  # the diff paged only where the history this seat receives takes it past the ceiling
        assert manifest["diff_delivery"] == ("paged" if window in ("fits", "sizing") else "inline"), window
    if window in ("fits", "sizing"):
        assert "THE OTHER CHECKOUT'S WHOLE LETTER" in text and "another checkout's round" not in text
    else:
        assert "THE OTHER CHECKOUT'S WHOLE LETTER" not in text and "another checkout's round" in text, len(text)
        assert ("does not fit this seat's input limit" if window == "unfit" else "window is not evidenced") in text


@pytest.mark.parametrize("layer,case,history", [
    (None, "settlement fills past the seat", "whole"), (None, "nothing left out", "short"),
    ("body", "the short request exceeds the seat", "whole"), ("body", "the settled request exceeds the seat", "whole"),
    ("core", "nothing left out", "short"),
], ids=lambda value: str(value))
def test_a_history_cut_kept_for_a_seat_is_undone_when_the_settlement_fills_past_it(monkeypatch, layer, case, history):
    """Fable seat RA6D NF4 and RA7F N1 (Carbon RA7F-F1b, Astra RA7F R2), both directions: 200K/200K/128K packet seats
    (limits 90,909 / 90,909 / 58,181); other checkouts' rounds go short so the 128K seat holds the packet, then the
    governance settlement fills it to the quorum with a unit the share left out. Past that seat, the cut serves nobody:
    the whole reading goes and the settlement fills beside it (the seat named). A seat holds the request it is handed
    (``packet_request_tokens``: on a body review the constitutional head and the user turn beside the packet), so a
    cut whose short request, or settled request, still exceeds the seat is undone too. With nothing left out the short
    reading stays and every seat holds (a core review's head is a few tokens)."""
    from types import SimpleNamespace

    from ouroboros.review_records import ReviewSlot
    from ouroboros.tools import governance_context, review as review_tool
    from ouroboros.tools.review_admission import fit_triad_prompt, packet_request_tokens

    windows = (200_000, 200_000, 128_000)
    models = [f"fake/m{i}" for i in range(3)]
    monkeypatch.setattr(review_tool, "reviewer_context_window", lambda model, **_k: windows[models.index(model)])
    head = packet_request_tokens("", 0, layer) if layer else 0  # what a seat is handed beside the packet
    whole, short, left_out = {"settlement fills past the seat": (63_000, 48_000, 12_000),
                              "nothing left out": (63_000, 48_000, 0),
                              "the short request exceeds the seat": (63_000, 58_181 - head + 1_000, 0),
                              "the settled request exceeds the seat": (60_000, 58_181 - head - 1_000, 2_000)}[case]
    final = (whole if history == "whole" else short) + (left_out if whole + left_out <= 90_909 else 0)
    state = {"history": "whole", "extra": 0}

    def assemble(files, diff):
        return ("x" * (4 * ((whole if state["history"] == "whole" else short) + state["extra"])), 0)

    def shorten(reason):
        state["history"], assemble.shorten_history = "short", None

    def reset():
        state.update(history="whole", extra=0)
        assemble.shorten_history = shorten
    monkeypatch.setattr(governance_context, "settled_by_fit", lambda governance, tokens, limit, measure: (
        left_out if tokens + left_out <= limit else 0))
    assemble.shorten_history, assemble.reset, assemble.governance = shorten, reset, (lambda: "governance")
    assemble.settle = lambda extra: state.update(extra=extra)
    ctx = SimpleNamespace(_review_degraded_reasons=[])
    prompt, _stable, error = fit_triad_prompt(models, assemble, "files", "diff", "changed", ".", ctx=ctx, slots=[
        ReviewSlot(slot_id=f"s{i}", model=m) for i, m in enumerate(models)], compact_diff=lambda: "", layer=layer)
    assert not error and state["history"] == history and len(prompt) == 4 * final
    assert ("s2 (" in " ".join(ctx._review_degraded_reasons)) is (history == "whole")


@pytest.mark.parametrize("change", ["moderate", "one line"])
def test_a_delegated_seat_is_never_handed_an_assignment_above_its_capacity(staged_body, tmp_path, monkeypatch, change):
    """Astra RA5F F5, both directions: a delegated seat whose window holds 52,000 tokens reads other checkouts' rounds
    shortened, and a moderate staged diff that would leave the assignment above its capacity (though under the
    session's 400,000-character layout ceiling) is paged, priced with the page's real address; a one-line change
    stays inline beside the shortened reading."""
    import subprocess

    from ouroboros import capability_evidence, reviewer_window
    from ouroboros import review_ledger as ledger
    from ouroboros.reviewer_window import ReviewerWindow
    from ouroboros.tools import review as review_tool
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.review_admission import build_two_part_brief
    from ouroboros.tools.review_subject import ReviewSubjectSpec, freeze_subject
    from tests.test_review_ledger import BOTH, _answer, _facts, _raw

    monkeypatch.setattr("ouroboros.tools.scope_window.scope_window", lambda model, **_k: ReviewerWindow(
        window_tokens=52_000, status="confirmed", model=model))
    for owner in (review_tool, reviewer_window):
        monkeypatch.setattr(owner, "reviewer_context_window", lambda *a, **k: 52_000)
    monkeypatch.setattr(capability_evidence, "probe", lambda *a, **k: None)
    root, drive, there = Path(staged_body["repo"]), tmp_path / "data", tmp_path / "there"
    (there / ".git").mkdir(parents=True)
    if change == "moderate":
        (root / "moderate.txt").write_text("".join(f"line {i}: " + "y" * 60 + "\n" for i in range(3_000)), encoding="utf-8")
        subprocess.run(["git", "add", "moderate.txt"], cwd=root, check=True, capture_output=True)
    frozen = freeze_subject(ToolContext(repo_dir=root, drive_root=drive), ReviewSubjectSpec(
        root_kind="system_repo", root=str(root), kind="index", governance_root=str(root), surface="change", layer="body"))
    answers = {"change": _answer("change", "FAIL", [{"item": "parser", "verdict": "FAIL", "severity": "critical",
                                                      "reason": "THERE FINDING"}]), "coupling": _answer("coupling")}
    rid = ledger.write_record(drive, ledger.build_commit_gate_record(_facts([_raw(
        "s1", "m1", parts=BOTH, raw_text="A LONG FOREIGN LETTER " + "z " * 200_000, answers=answers)],
        task_id="public-task"), drive_root=drive))["record_id"]
    ledger.revise_record(drive, rid, lambda r: {**r, "surface": "change", "subject": {**r["subject"], "root": str(there)}})
    brief = build_two_part_brief(frozen, {"slot_id": "fresh", "model": "fake/reviewer", "route": "agent_session",
                                          "retrieves": True}, drive_root=drive, task_id="public-task", review_history=[])
    manifest = brief["manifest"]
    assert manifest["history"] == "shortened"
    assert manifest["diff_delivery"] == ("paged" if change == "moderate" else "inline"), manifest["diff_delivery"]
    assert len(brief["system"]) // 4 <= 32_500 or manifest.get("brief_delivery") == "paged"  # never above its capacity


@pytest.mark.parametrize("reply_max,usable", [(2_048, 172_952), (None, 125_000)],
                         ids=["route-confirmed reply maximum", "no known maximum"])
def test_a_native_seat_is_priced_with_its_route_confirmed_reply_maximum(monkeypatch, reply_max, usable):
    """Astra RA6D D12, both directions: a native seat with a 200,000-token window whose route confirms a 2,048-token
    reply maximum keeps that reserve when its diff and brief delivery are priced (172,952 usable tokens), not the
    window-scaled quarter (125,000, which paged a 125,663-token assignment that fit); with no known maximum the scaled
    reserve stays."""
    from ouroboros import response_limits
    from ouroboros.reviewer_window import ReviewerWindow
    from ouroboros.tools.review_brief_coupling import BriefInputs, _usable_input

    monkeypatch.setattr("ouroboros.tools.scope_window.scope_window", lambda model, **_k: ReviewerWindow(
        window_tokens=200_000, status="confirmed", model=model))
    monkeypatch.setattr(response_limits, "response_allowance",
                        lambda _model, requested, **_k: min(requested, reply_max) if reply_max else requested)
    assert _usable_input(BriefInputs(model="fake/native", slot_id="native")) == usable


@pytest.mark.parametrize("layer", [None, "body", "core"], ids=["the packet alone", "body review", "core review"])
def test_the_final_disclosure_names_every_seat_the_request_it_is_handed_exceeds(monkeypatch, layer):
    """Astra RA6D D6, both directions: a packet that fits a seat's limit by its own measure while the request the seat
    is handed (``triad_api_messages``: the constitutional head — BIBLE.md on a body review — and the user turn beside
    the packet) does not, names that seat; a seat that holds the whole request is not named."""
    from types import SimpleNamespace

    from ouroboros.review_records import ReviewSlot
    from ouroboros.tools import review as review_tool
    from ouroboros.tools.review_admission import fit_triad_prompt, packet_request_tokens

    models = ["fake/m0", "fake/m1"]
    monkeypatch.setattr(review_tool, "reviewer_context_window", lambda model, **_k: (ROOMY, SMALL)[models.index(model)])
    packet = "x" * (4 * (27_272 - 10))  # ten tokens under the small seat's limit
    ctx = SimpleNamespace(_review_degraded_reasons=[])
    prompt, stable, error = fit_triad_prompt(models, lambda *_a: (packet, 0), "files", "diff", "changed", ".", ctx=ctx,
                                             slots=[ReviewSlot(slot_id=f"s{i}", model=m) for i, m in enumerate(models)],
                                             compact_diff=lambda: "", layer=layer)
    notes = " ".join(ctx._review_degraded_reasons)
    assert prompt == packet and not error
    if layer is None:  # nothing priced beyond the packet: no seat is crossed
        assert not notes
        return
    sent = packet_request_tokens(prompt, stable, layer)
    assert sent > 27_272 and f"the request sent is {sent} tokens" in notes and "s1 (27272 tokens)" in notes, notes
    assert "s0 (" not in notes


def test_a_seat_entry_is_named_in_the_index_only_where_the_shown_row_holds_it_and_shared_bytes_stay_exact(tmp_path):
    """Fable F1, Carbon RA3-F4, Astra RA3 (author attribution), both directions. An entry is named `in_index` only
    where the row the brief shows still holds the critic's words: an author's note on a current FAIL keeps the
    critic's words inline in its round (the note in the index), an un-noted finding is still said once. Shared bytes
    are restored as their own exact text before any seat display: a later round whose answer has the same bytes as a
    shortened round's reads them raw against its own decisions, and an author's rebuttal quoting a critic's JSON
    verbatim keeps exactly the author's text."""
    import json
    from types import SimpleNamespace

    from ouroboros import review_ledger as ledger
    from ouroboros.review_history import review_dispute_history
    from ouroboros.review_history_brief import render_review_history
    from ouroboros.review_history_view import decision_entries, publish_review_history_view, retain_review_history_view
    from ouroboros.triad_review import parse_two_part_answer
    from tests.test_review_history_view import capsule
    from tests.test_review_ledger import _facts, _raw

    here, there = tmp_path / "here", tmp_path / "there"
    for root in (here, there):
        (root / ".git").mkdir(parents=True)
    finding = {"item": "code_quality", "verdict": "FAIL", "severity": "critical", "reason": "THE CRITIC'S OWN SENTENCE"}
    raw = json.dumps({"change": [finding]})

    def record(root, text, parts=("change",), rebuttal=None):
        answers = parse_two_part_answer(text, list(parts), model_label="m", slot_id="s1") or {}
        for answer in answers.values():
            answer.pop("items", None)
        rid = ledger.write_record(tmp_path, ledger.build_commit_gate_record(_facts([_raw(
            "s1", "m", "responded" if answers else "parse_failure", parts=parts, raw_text=text,
            answers=answers or None)], task_id="task-1"), drive_root=tmp_path))["record_id"]
        source = ledger.retain_text_source(tmp_path, "task-1", record_id=rid, seat_id="author", role="rebuttal",
                                           text=rebuttal) if rebuttal else None
        ledger.revise_record(tmp_path, rid, lambda r: {**r, "surface": "change", "subject": {**r["subject"], "root": str(root)},
            "brief": {**r["brief"], "dispute_input": {"previous_records": [], "gaps": [], "rebuttal": source}}})
        return rid

    first = record(there, raw)  # another checkout: shortened in a brief for `here`
    record(there, json.dumps({"change": [{**finding, "reason": "A SOLO FINDING"}]}))  # unique bytes, not noted
    same = record(here, raw, parts=("change", "coupling"))  # the same bytes; as two parts it parses to no finding
    quoting = record(here, json.dumps({"change": []}) , rebuttal=raw)  # the author quotes the critic verbatim
    history = review_dispute_history(drive_root=tmp_path, repo_root=None, task_id="task-1", discover=True)
    text = render_review_history(history, drive_root=None, repo_root=here, task_id="task-1")
    rounds = text.split("### Recorded review dispute index")[0]
    assert rounds.count(json.dumps(raw)[1:-1]) == 1  # once, exact: the copy the rebuttal names as the same bytes
    assert "in_index" not in rounds.split(f"### Round {same}")[1].split("### Round")[0]  # pointed at: never rewritten
    assert quoting in text and "another checkout's round" in text and first in text

    current = next(e for e in decision_entries(history) if e["bound_decision"] and e["row"]["review_record_id"] == first)
    note = {"bound_decision": current["bound_decision"], "remark": "AUTHOR NOTE", "reason": "AUTHOR REASON"}
    pointer = retain_review_history_view(tmp_path, "task-1", capsule=capsule([]), covered=[], review_notes=[note],
                                         applied_receipt={"status": "applied", "view_revision": "e" * 64})
    publish_review_history_view(SimpleNamespace(task_id="task-1", drive_root=tmp_path), capsule([]),
                                {"status": "applied"}, pointer=pointer)
    noted = render_review_history(history, drive_root=tmp_path, repo_root=there, task_id="task-1")
    assert "THE CRITIC'S OWN SENTENCE" in noted.split("### Recorded review dispute index")[0]  # inline, not in_index
    assert "AUTHOR NOTE" in noted.split("### Recorded review dispute index")[1]
    plain = render_review_history(review_dispute_history(drive_root=tmp_path, repo_root=None, task_id="task-1",
                                                         discover=True), drive_root=None, repo_root=there, task_id="task-1")
    assert '\\"in_index\\": \\"code_quality\\"' in plain and plain.count("A SOLO FINDING") == 1  # said once


@pytest.mark.parametrize("route,retrieves", [("api_chat", False), ("api_chat", True), ("agent_session", True)],
                         ids=["packet", "native", "delegated"])
def test_every_letter_a_brief_names_has_a_reader_its_seat_can_call(staged_body, tmp_path, monkeypatch, route, retrieves):
    """Fable F2/F3, Carbon RA3-F3, Astra RA3 (delegated project reader), per seat kind: a shortened round lists its
    letters with this seat's reader, and no source keeps its owner's task-relative reader. A native seat gets a copy in
    the artifact store its episode reads (its data root pinned); a delegated seat a project-relative `.review-drive`
    copy; a packet seat, which has no tools, the plain statement that the letter is not readable by it."""
    import json

    from ouroboros import capability_evidence, reviewer_window
    from ouroboros import review_ledger as ledger
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.review_admission import build_two_part_brief
    from ouroboros.tools.review_subject import ReviewSubjectSpec, freeze_subject
    from tests.test_review_ledger import BOTH, _answer, _facts, _raw

    from ouroboros import review_history_brief
    real_choice = review_history_brief.history_choice
    monkeypatch.setattr(review_history_brief, "history_choice", lambda *a, **k: {  # every seat reads them shortened
        **(choice := real_choice(*a, **k)), "whole": choice["short"]})
    monkeypatch.setattr(reviewer_window, "reviewer_context_window", lambda *a, **k: 1_000_000)
    monkeypatch.setattr(capability_evidence, "probe", lambda *a, **k: None)
    root, drive, there = Path(staged_body["repo"]), tmp_path / "data", tmp_path / "there"
    (there / ".git").mkdir(parents=True)
    frozen = freeze_subject(ToolContext(repo_dir=root, drive_root=drive), ReviewSubjectSpec(
        root_kind="system_repo", root=str(root), kind="index", governance_root=str(root), surface="change", layer="body"))
    answers = {"change": _answer("change", "FAIL", [{"item": "parser", "verdict": "FAIL", "severity": "critical",
                                                      "reason": "THERE FINDING"}]), "coupling": _answer("coupling")}
    rid = ledger.write_record(drive, ledger.build_commit_gate_record(_facts(
        [_raw("s1", "m1", parts=BOTH, raw_text="THE OTHER CHECKOUT'S LETTER", answers=answers)], task_id="public-task"),
        drive_root=drive))["record_id"]
    ledger.revise_record(drive, rid, lambda r: {**r, "surface": "change", "subject": {**r["subject"], "root": str(there)}})
    brief = build_two_part_brief(frozen, {"slot_id": "fresh", "model": "fake/reviewer", "route": route,
                                          "retrieves": retrieves}, drive_root=drive, task_id="public-task",
                                 review_history=[])  # no source_root: the canonical root it received (Astra RA4D)
    text = brief["system"]
    rounds = text.split("### Recorded review dispute index")[0]
    assert "THE OTHER CHECKOUT'S LETTER" not in rounds and '"letters"' in rounds and "THERE FINDING" in text
    index = json.loads(text.split("### Recorded review dispute index", 1)[1].split("```json\n", 1)[1].split("\n```", 1)[0])
    sources = [row["source"] for row in index["decision_rows"] if isinstance(row.get("source"), dict)]
    assert sources and all("read" not in source["ref"] and source.get("read") for source in sources)  # the seat's own
    if not retrieves:
        assert "not readable by this seat" in rounds
    elif route == "agent_session":
        path = next(line.split('"path": "')[1].split('"')[0] for line in rounds.splitlines() if ".review-drive" in line)
        assert (root / path).read_text(encoding="utf-8") == "THE OTHER CHECKOUT'S LETTER"
    else:
        assert brief["manifest"]["native_data_root"] == str(drive)
        blocks = [json.loads(block.split("\n```", 1)[0]) for block in rounds.split("```json\n")[1:]]
        from ouroboros import task_source_store as tss
        [letter] = [lt for block in blocks for lt in block.get("letters") or []]
        read = letter["read"]
        assert read["tool"] == "read_file" and (tss.get_source_bytes(drive, "public-task", read["arguments"]["path"]) or b"").decode("utf-8") == "THE OTHER CHECKOUT'S LETTER"


def test_every_shown_source_shape_gets_the_seats_reader_and_equal_bytes_read_by_the_address_that_opens(tmp_path):
    """Carbon RA4D-F2, Astra RA4D (G3), both directions: an author decision's source, historical feedback and an
    author group's ``{"source_ref", "field"}`` envelope get the seat's own reader like every letter (no owner
    read_file left); and of two addresses of the same bytes, one missing and one that opens, both carriers read
    by the copy that opened, whichever comes first, while a letter with no readable address says so."""
    from ouroboros.artifacts import store_actor_source_bytes
    from ouroboros.review_history_brief import _with_readers, packet_reader, render_review_history
    from ouroboros.tools.review_brief_coupling import BriefInputs, _history_reader

    owner_read = {"tool": "read_file", "arguments": {"root": "artifact_store", "path": "source_handles/x"}}
    bare = {"kind": "task_source", "root": "artifact_store", "path": "source_handles/x", "size": 1, "sha256": "e" * 64,
            "read": owner_read}
    wrapped = {"role": "author_decision", "status": "retained", "ref": dict(bare), "task_id": "task-1"}
    history = {"kind": "review_dispute_history", "status": "complete", "record_heads": [], "gaps": [],
               "rounds": [{"review_record_id": "rec-1", "author_decisions": [{"rationale": "R", "source_ref": wrapped}],
                           "historical_feedback": [{"source": {"source_ref": dict(bare), "field": "parsed_findings"}}]}],
               "decision_rows": [{"decision_kind": "actor_history_group", "group_ref": "g", "remark": "m", "reason": "r",
                                  "source": {"source_ref": dict(bare), "field": "review_notes[0]"}}]}
    history["rounds"][0]["reviewers"] = [{"seat_id": "s1", "response": {"source": dict(wrapped, role="response"), "text": {
        "representation": "actor_authored_view", "original": {"kind": "review_history_body", "source_ref": {
            k: v for k, v in bare.items() if k != "read"}, "field": "text", "content_sha256": "c" * 64},
        "selected_view": dict(bare)}}}]  # an author's view folded over the letter (Carbon RA5F-F2a)
    text = render_review_history(history, drive_root=None, repo_root=None, task_id="task-1", reader=packet_reader)
    assert '"tool": "read_file"' not in text and text.count("not readable by this seat") >= 3
    assert '"tool": "read_file"' in render_review_history(history, drive_root=None, repo_root=None, task_id="task-1")

    letter = b"THE SAME LETTER, KEPT AT TWO ADDRESSES"
    kept = store_actor_source_bytes(tmp_path, "task-1", category="context_checkpoints", source_id="review-ledger-b",
                                    data=letter, extension="txt")
    lost = {**kept, "path": kept["path"].replace("review-ledger-b", "review-ledger-a")}  # its file is gone
    project = tmp_path / "project"
    project.mkdir()
    brief = BriefInputs(delegated=True, drive_root=tmp_path, task_id="task-1", source_root=str(tmp_path))
    for order in ((lost, kept), (kept, lost)):
        carriers = [{"source": {"role": "response", "status": "retained", "ref": dict(ref), "task_id": "task-1"}}
                    for ref in order]
        _with_readers([{"reviewers": [{"response": carrier} for carrier in carriers]}], [], _history_reader(project, brief))
        reads = [carrier["source"]["read"] for carrier in carriers]
        assert all(isinstance(read, dict) and (project / read["path"]).read_bytes() == letter for read in reads), order
    # Carbon RA5F-F2b: rendered whole, another checkout's round shortened to its letters: the missing address first
    # still reads by the copy that opened, since every shown address is asked before a round is shortened.
    sources = [{"role": "response", "status": "retained", "ref": dict(ref), "task_id": "task-1"} for ref in (lost, kept)]
    there = {"kind": "review_dispute_history", "status": "complete", "record_heads": [], "gaps": [], "rounds": [{
        "review_record_id": "rec-x", "surface": "change", "subject": {"root": str(tmp_path / "there")},
        "reviewers": [{"seat_id": f"s{i}", "response": {"source": source}} for i, source in enumerate(sources)]}],
        "decision_rows": [{"review_record_id": "rec-x", "decision_kind": "review_part", "seat_id": "s0", "part": "change",
                           "history_role": "current", "source": sources[0], "remark": "m", "reason": {"verdict": "FAIL"}}]}
    shown = render_review_history(there, drive_root=None, repo_root=str(project), task_id="task-1",
                                  reader=_history_reader(project, brief))
    assert '"letters"' in shown and "not readable by this seat" not in shown.split("### Recorded review dispute index")[0]
    gone = {"source": {"role": "response", "status": "retained", "ref": dict(lost, sha256="f" * 64), "task_id": "task-1"}}
    _with_readers([{"reviewers": [{"response": gone}]}], [], _history_reader(project, brief))
    assert gone["source"]["read"] == packet_reader(None)  # no address opens: said not readable


@pytest.mark.parametrize("seat", ["packet", "delegated", "the author"])
def test_the_authors_selected_account_names_its_source_by_the_seats_own_reader(seat):
    """Astra RA3, found in the C11 re-measure, both directions: the author's selected account of earlier sources
    carries its exact source, and a seat is given that source by its own reader (a packet seat: not readable by it;
    a delegated seat: its project copy), never by the owner's task-relative read_file; without a seat's reader (the
    author's own reading) the owner's address stays."""
    from ouroboros.review_history_brief import packet_reader, render_review_history

    digest = "a" * 64
    owner = {"tool": "read_file", "arguments": {"root": "artifact_store", "path": f"source_handles/x-{digest}.json"}}
    source = {"kind": "task_source", "root": "artifact_store", "path": f"source_handles/x-{digest}.json",
              "sha256": digest, "size": 3, "read": owner}
    asked = []

    def delegated(given):
        asked.append(given)
        return {"path": f".review-drive/task-1/{digest}.txt", "read_with": "your own file tools"}
    history = {"kind": "review_dispute_history", "status": "complete", "rounds": [], "decision_rows": [], "gaps": [],
               "record_heads": [], "authored_view": {"authorship": "actor", "texts": ["THE AUTHOR'S ACCOUNT"],
                                                     "source_ref": source, "rule": "Author's account."}}
    reader = {"packet": packet_reader, "delegated": delegated, "the author": None}[seat]
    text = render_review_history(history, drive_root=None, repo_root=None, task_id="task-1", reader=reader)
    view = json.loads(text.split("### Author's selected account of earlier review sources\n\n", 1)[1].split("\n", 1)[0])
    assert view["texts"] == ["THE AUTHOR'S ACCOUNT"] and view["source_ref"]["sha256"] == digest
    if reader is None:
        assert view["source_ref"]["read"] == owner and "read" not in view
    else:
        assert "read" not in view["source_ref"] and '"tool": "read_file"' not in text
        assert view["read"] == (reader(source) if seat == "packet" else asked[0] and delegated(source))
    if seat == "delegated":
        assert asked[0] == {"ref": {k: v for k, v in source.items() if k != "read"}, "role": "authored_view",
                            "task_id": "task-1"}


ROOMY, SMALL = 1_000_000, 60_000  # input limits 566,341 and 27,272 tokens by the ladder's own formula


@pytest.mark.parametrize("windows,short,cut,named,final,exceeded,votes", [
    ((ROOMY, ROOMY), 20_000, 0, [], 200_000, [], None),
    ((ROOMY, SMALL), 20_000, 0, [("shorten", "shortened_packet")], 20_000, [], None),
    ((SMALL,), 20_000, 0, [("shorten", "shortened_unfit")], 20_000, [], None),
    ((ROOMY, ROOMY, SMALL), 30_000, 10_000, [("shorten", "shortened_packet"), ("reset", "")], 200_000, ["s2"], None),
    ((ROOMY, ROOMY, SMALL), 180_000, 0, [("shorten", "shortened_packet"), ("reset", "")], 200_000, ["s2"], None),
    ((ROOMY, ROOMY, 5_000), 20_000, 0, [("shorten", "shortened_packet"), ("reset", "")], 200_000, ["s2"], None),
    ((ROOMY, ROOMY, 200_000, 32_000), 80_000, 0, [("shorten", "shortened_packet")], 80_000, ["s3"], None),
    ((ROOMY, 48_000, ROOMY), 30_000, 10_000, [("shorten", "shortened_packet"), ("compact", "")], 20_000, [],
     (["s0", "s1"], 2)),  # s2 an adviser: the two voters' packet (Astra RA6D D7)
    ((ROOMY, 5_000), 20_000, 0, [("shorten", "shortened_packet"), ("reset", "")], 200_000, ["s1"],
     (["s0", "s1"], 1)),  # a counted retrieving seat supplies one vote; the zero-input voter degrades alone (D8)
    ((ROOMY, ROOMY, SMALL), 20_000, 0, [], 200_000, ["s2"], (["s0", "s1"], 2)),  # RA7F: nor shortens the voters' reading
    ((ROOMY, 5_000), 20_000, 0, [], 200_000, ["s1"], ([], 0)),  # RA7F: advisers only, sized to the roomiest
    ((5_000, ROOMY, ROOMY), 20_000, 0, [("shorten", "shortened_packet"), ("reset", "")], 200_000, ["s0"],
     (["s0"], 0)),  # RA7F R6: the retrieving voters make the quorum, so the roomy advisers still receive the packet
], ids=["roomy", "mixed", "small", "subject rungs at the quorum", "fits nobody", "zero limit", "middle tier",
        "an adviser sizes nothing", "a zero voter beside a retrieving voter", "an adviser shortens nothing",
        "advisers only", "no vote owed"])
def test_the_packet_ladder_shortens_other_checkouts_first_and_sizes_for_its_smallest_seat(monkeypatch, windows, short,
                                                                                          cut, named, final, exceeded,
                                                                                          votes):
    """Carbon RA3-F2, Astra RA3-RA5F, Fable RA4D ND1 and RA5F NF1-NF3, the lead's RA5F decision, both directions: one
    prompt serves every packet seat, so other checkouts' rounds go short first (said so) when that lets a seat hold
    the packet the whole reading did not fit (a middle tier too), or when the quorum needs it, before the owner's
    words or task evidence are compacted; otherwise the shortening is undone. Every subject rung and the admission
    keep the quorum's rule: a small seat (a zero limit included) never compacts the panel's evidence or blocks a
    viable quorum, and every seat the packet finally sent exceeds is named. Seats that hold the whole keep it."""
    from types import SimpleNamespace

    from ouroboros.review_records import ReviewSlot
    from ouroboros.tools import review as review_tool
    from ouroboros.tools.review_admission import fit_triad_prompt

    models = [f"fake/m{i}" for i in range(len(windows))]
    monkeypatch.setattr(review_tool, "reviewer_context_window", lambda model, **_k: windows[models.index(model)])
    calls, state = [], {"history": "whole", "compact": False}

    def assemble(files, diff):
        size = 200_000 if state["history"] == "whole" else short
        return ("x" * (4 * (size - (cut if state["compact"] else 0))), 0)

    def shorten(reason):
        calls.append(("shorten", reason))
        state["history"], assemble.shorten_history = "short", None

    def compact():
        calls.append(("compact", ""))
        state["compact"] = True

    def reset():
        calls.append(("reset", ""))
        state.update(history="whole", compact=False)
        assemble.shorten_history = shorten
    assemble.shorten_history, assemble.compact_optional_evidence, assemble.reset = shorten, compact, reset
    slots = [ReviewSlot(slot_id=f"s{i}", model=m) for i, m in enumerate(models)]
    ctx = SimpleNamespace(_review_degraded_reasons=[])
    prompt, _stable, error = fit_triad_prompt(models, assemble, "files", "diff", "changed", ".", ctx=ctx, slots=slots,
                                              compact_diff=lambda: "", votes=votes)
    assert [c for c in calls if c[0] in ("shorten", "compact", "reset")] == named and not error
    assert len(prompt) == 4 * final
    notes = " ".join(ctx._review_degraded_reasons)
    assert [f"s{i}" for i in range(len(windows)) if f"s{i} (" in notes] == exceeded, notes


@pytest.mark.parametrize("whole,named", [(570_000, ["count", "shorten", "reset", "count"]),
                                         (566_000, ["shorten", "reset"])], ids=["over by the runs", "fits whole"])
def test_the_ladder_counts_the_recorded_runs_again_after_it_undoes_a_history_cut(monkeypatch, whole, named):
    """The history step's undo returns to the whole reading, the tests exhibit whole with it (opus c7 H1, carbon c7
    H1), both directions: where that reading is over the quorum's limit (566,341) by less than counting the runs
    saves, the ladder takes its first step again and cuts no optional evidence; where it fits whole, nothing is
    counted. The small voter is held by neither reading, so the history cut serves nobody and is undone."""
    from types import SimpleNamespace

    from ouroboros.review_records import ReviewSlot
    from ouroboros.tools import review as review_tool
    from ouroboros.tools.review_admission import fit_triad_prompt

    windows = (ROOMY, ROOMY, SMALL)
    models = [f"fake/m{i}" for i in range(len(windows))]
    monkeypatch.setattr(review_tool, "reviewer_context_window", lambda model, **_k: windows[models.index(model)])
    calls, state = [], {"history": "whole", "counted": False, "compact": False}

    def assemble(files, diff):
        size = (whole if state["history"] == "whole" else 100_000) - 10_000 * (state["counted"] + state["compact"])
        return ("x" * (4 * size), 0)

    def count():
        calls.append("count")
        state["counted"] = True

    def shorten(_reason):
        calls.append("shorten")
        state["history"], assemble.shorten_history = "short", None

    def compact():
        calls.append("compact")
        state["compact"] = True

    def reset():
        calls.append("reset")
        state.update(history="whole", counted=False, compact=False)
        assemble.shorten_history = shorten
    assemble.compact_tests_exhibit, assemble.shorten_history = count, shorten
    assemble.compact_optional_evidence, assemble.reset = compact, reset
    slots = [ReviewSlot(slot_id=f"s{i}", model=m) for i, m in enumerate(models)]
    prompt, _stable, error = fit_triad_prompt(models, assemble, "files", "diff", "changed", ".",
                                              ctx=SimpleNamespace(_review_degraded_reasons=[]), slots=slots,
                                              compact_diff=lambda: "")
    assert calls == named and not error
    assert len(prompt) == 4 * (whole - 10_000 * ("count" in named))


def _change_records(tmp_path, task):
    """Real ledger records of one work (``record``), merged receipts on its task (``merged``) and the author's own
    word on a record (``word``), as the producer reads them."""
    from ouroboros import merge_receipts
    from ouroboros import review_ledger as ledger
    from tests.test_review_ledger import BOTH, _facts, _raw

    def record(root, previous=(), **fields):
        rid = ledger.write_record(tmp_path, ledger.build_commit_gate_record(
            _facts([_raw("s1", "m1", parts=BOTH, raw_text="Answer")], task_id=task), drive_root=tmp_path))["record_id"]
        ledger.revise_record(tmp_path, rid, lambda r: {**r, "surface": "change", "state": "settled",
            "subject": {**r["subject"], "root": str(root)}, **fields,
            "brief": {**r["brief"], "dispute_input": {"previous_records": list(previous), "gaps": []}}})
        return rid

    def merged(rid, number, status="merged", at="2026-11-25T17:29:28Z"):
        merge_receipts.write_receipt(tmp_path, task, {
            "schema": 1, "receipt_id": f"receipt-{number}", "state": "settled", "number": number,
            "repo": {"url": f"https://github.com/o/r/pull/{number}"}, "observed_before": {}, "coverage": {},
            "requested": {"method": "merge", "expected_head_sha": "a" * 40}, "review": {"record": {"record_id": rid}},
            "outcome": {"status": status, "merge_sha": "d" * 40, "merged_at": at}})

    def word(rid, state, at):
        ledger.revise_record(tmp_path, rid, lambda r: {**r, "author_conclusions": [*(r.get("author_conclusions") or []), {
            "state": state, "rationale": f"{state}: the simpler variant won", "recorded_at": at}]})
    return record, merged, word


def test_a_change_ends_only_by_a_record_in_the_data_and_its_earlier_rounds_inherit_it(tmp_path):
    """Owner 1A (28.11), both directions, on real ledger records and receipts. The work's resident reading names a code
    record concluded by a merged receipt naming it (that record alone: never the other half of a joint change), by a
    commit landed under it, or by its author's own word; an earlier round of the same checkout inherits it from a
    concluded head. A round superseded on a checkout whose head did not end, a receipt that is not merged, a pending
    record and one whose author deferred its findings stay in work. The author's word is no decision on the findings:
    the record's verdict and decision rows are as they were. A brief's reading (a checkout's series) and a rejoin's
    pinned reading carry no conclusion."""
    from ouroboros import review_ledger as ledger
    from ouroboros.review_history import review_dispute_history
    from ouroboros.review_records import build_author_disposition
    from ouroboros.task_results import write_task_result

    task, here = "task-1", tmp_path / "here"
    record, merged, word = _change_records(tmp_path, task)
    first = record(here)
    second = record(here, [first])
    head = record(here, [second])  # one checkout's series, its head merged
    joint = record(tmp_path / "hub")  # the joint change's other half, which the receipt does not name
    old = record(tmp_path / "other")
    newer = record(tmp_path / "other", [old])  # superseded, but its head did not end
    landed, dropped = record(tmp_path / "landed"), record(tmp_path / "dropped")
    pending, deferred = record(tmp_path / "pending", state="pending"), record(tmp_path / "deferred")
    write_task_result(tmp_path, task, "running")
    for number, rid in enumerate((head, pending, deferred), 7):
        merged(rid, number)
    merged(newer, 99, status="queued")
    assert ledger.note_commit_landing(tmp_path, landed, None, {"commit_sha": "a" * 40, "tree_sha": "b" * 40,
                                                                "parent_sha": "c" * 40, "author_subject": ""})
    assert ledger.note_author_decision(tmp_path, deferred, build_author_disposition(
        disposition="deferred", rationale="deferred: later", subject_hash="s" * 64, enforcement="advisory"))
    before = review_dispute_history(drive_root=tmp_path, repo_root=None, task_id=task, discover=True)
    verdict = ledger.load_record(tmp_path, dropped)["verdict"]
    word(dropped, "abandoned", "2026-11-26T09:00:00Z")
    history = review_dispute_history(drive_root=tmp_path, repo_root=None, task_id=task, discover=True)
    concluded = history["concluded"]
    assert concluded[head] == {"by": "merge_receipt", "pr": 7, "receipt_id": "receipt-7",
                               "merged_at": "2026-11-25T17:29:28Z"}
    assert concluded[second] == concluded[first] == {"by": "earlier_round_of", "record_id": head}
    assert concluded[landed]["by"] == "commit_landing" and concluded[landed]["commit_sha"] == "a" * 40
    assert concluded[dropped]["by"] == "author" and concluded[dropped]["state"] == "abandoned"
    assert set(concluded) == {first, second, head, landed, dropped}
    assert not {joint, old, newer, pending, deferred} & set(concluded)  # the other half, superseded, queued: in work
    assert set(before["concluded"]) == set(concluded) - {dropped}
    shown = lambda h: [{k: v for k, v in row.items() if k != "revision"} for row in h["decision_rows"]  # noqa: E731
                       if row.get("review_record_id") == dropped]
    assert shown(history) == shown(before) and ledger.load_record(tmp_path, dropped)["verdict"] == verdict
    for reading in (dict(repo_root=None, discover=True, series_root=here), dict(repo_root=here),
                    dict(repo_root=None, previous_records=[head])):
        assert "concluded" not in review_dispute_history(drive_root=tmp_path, task_id=task, **reading)


def test_only_the_work_that_ended_concludes_and_a_word_of_work_withdraws_it_with_its_inherited_rounds(tmp_path):
    """1A RQ1, both directions. Inheritance starts at an ended series head and reaches an earlier round only while no
    head still in work cites it (Astra F13): a middle round the author gave up concludes alone, and a round two heads
    share stays whole while one is in work. The author's ``in_work`` word withdraws the head's conclusion and every
    round it gave (Astra F2, Carbon F2) until a fact shown to be later: a merge another task recorded on the record
    (``merged_under``, Astra F10, Fable F1) concludes it again for its own work. A landing on a private body candidate
    concludes nothing until an adoption on the work took that commit (Astra F9)."""
    from ouroboros import review_ledger as ledger
    from ouroboros.review_doctrine import MERGED_UNDER_KEY
    from ouroboros.review_history import review_dispute_history
    from ouroboros.task_results import write_task_result

    task = "task-1"
    record, merged, word = _change_records(tmp_path, task)
    early = record(tmp_path / "a")
    middle = record(tmp_path / "a", [early])
    active = record(tmp_path / "a", [middle])  # the head still pursues the change
    shared = record(tmp_path / "b")
    done, going = record(tmp_path / "b", [shared]), record(tmp_path / "b", [shared])  # two heads on one earlier round
    round_c = record(tmp_path / "c")
    head_c = record(tmp_path / "c", [round_c])  # a merged head with an earlier round
    private = record(tmp_path / "d")
    write_task_result(tmp_path, task, "running")
    word(middle, "abandoned", "2026-11-26T09:00:00Z")
    merged(done, 5)
    concluded = lambda: review_dispute_history(drive_root=tmp_path, repo_root=None, task_id=task,  # noqa: E731
                                               discover=True).get("concluded", {})
    now = concluded()
    assert now[middle]["state"] == "abandoned" and now[done]["by"] == "merge_receipt"
    assert not {early, active, shared, going} & set(now)
    merged(going, 6)
    assert concluded()[shared] in ({"by": "earlier_round_of", "record_id": done},
                                   {"by": "earlier_round_of", "record_id": going})
    merged(head_c, 8, at="2026-11-25T10:00:00Z")
    assert concluded()[round_c] == {"by": "earlier_round_of", "record_id": head_c}
    word(head_c, "in_work", "2026-11-26T10:00:00Z")
    assert not {head_c, round_c} & set(concluded())  # the head's word of work withdraws what it gave
    ledger.revise_record(tmp_path, head_c, lambda r: {**r, MERGED_UNDER_KEY: [{
        "task_id": "task-parent", "receipt_id": "receipt-parent", "pr": 9, "merged_at": "2026-11-26T09:59:59Z"}]})
    assert head_c not in concluded()  # not shown to be later than the word
    ledger.revise_record(tmp_path, head_c, lambda r: {**r, MERGED_UNDER_KEY: [*r[MERGED_UNDER_KEY], {
        "task_id": "task-parent", "receipt_id": "receipt-later", "pr": 10, "merged_at": "2026-11-27T08:00:00Z"}]})
    now = concluded()
    assert now[head_c] == {"by": "merge_receipt", "task_id": "task-parent", "receipt_id": "receipt-later", "pr": 10,
                          "merged_at": "2026-11-27T08:00:00Z"} and now[round_c]["record_id"] == head_c
    assert ledger.note_commit_landing(tmp_path, private, None, {"commit_sha": "e" * 40, "tree_sha": "b" * 40,
        "parent_sha": "c" * 40, "author_subject": "", "candidate_branch": "candidate/task-1"})
    assert private not in concluded()  # a private candidate's commit, not adopted
    write_task_result(tmp_path, task, "running", body_adoptions=[{
        "adoption_id": "adopt-1", "outcome": "adopted", "commit_sha": "f" * 40, "commits": ["e" * 40]}])
    assert concluded()[private]["by"] == "commit_landing"


def test_an_earlier_rounds_own_word_of_work_outranks_an_inherited_conclusion(tmp_path):
    """RQ1D (Fable N1, Astra D4), both directions: the head of a checkout's series merged and its earlier round
    inherited that; the author's ``in_work`` said on the earlier round after the merge keeps that round in work (the
    head stays concluded), while a word of work said before the head ended does not hold it back."""
    from ouroboros.review_history import review_dispute_history
    from ouroboros.task_results import write_task_result

    task = "task-1"
    record, merged, word = _change_records(tmp_path, task)
    early, later = record(tmp_path / "a"), record(tmp_path / "b")
    head, head_b = record(tmp_path / "a", [early]), record(tmp_path / "b", [later])
    write_task_result(tmp_path, task, "running")
    merged(head, 3, at="2026-11-26T10:00:00Z")
    merged(head_b, 4, at="2026-11-26T10:00:00Z")
    concluded = lambda: review_dispute_history(drive_root=tmp_path, repo_root=None, task_id=task,  # noqa: E731
                                               discover=True).get("concluded", {})
    assert concluded()[early] == {"by": "earlier_round_of", "record_id": head}
    word(early, "in_work", "2026-11-26T11:00:00Z")  # after the head's merge: this variant is picked up again
    word(later, "in_work", "2026-11-26T09:00:00Z")  # before its head ended: the head's merge ends it too
    now = concluded()
    assert early not in now and now[head]["by"] == "merge_receipt"
    assert now[later] == {"by": "earlier_round_of", "record_id": head_b}
