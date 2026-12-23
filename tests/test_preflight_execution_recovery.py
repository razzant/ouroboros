"""C2 refusal and crash-before-ledger exhibits through their real consumers."""

import copy
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import preflight_receipts as receipts
from ouroboros import review_ledger
from ouroboros.tools.registry import ToolContext, ToolRegistry
from tests import _contributor_packet_shared as shared
from tests.test_preflight_receipts_consumers import _foreign_review, _recording
from tests.test_preflight_receipts import _git, _tiny_repo
from tests.test_review_change_end_to_end import (
    _brief_text, _paid_rows, _pending_then_answering_seat, staged_body,  # noqa: F401
)



@pytest.mark.parametrize("refusal", [
    "⚠️ PREFLIGHT_BLOCKED: staged release carriers disagree",
    "⚠️ PREFLIGHT_UNAVAILABLE: staged README could not be read",
], ids=["preflight", "infra"])
@pytest.mark.parametrize("prior_proof", ["absent", "matching", "stale"])
@pytest.mark.parametrize("skip_tests", [False, True], ids=["run", "skip"])
def test_deterministic_refusal_reaches_every_seat_without_starting_tests(
        staged_body, tmp_path, monkeypatch, refusal, prior_proof, skip_tests):  # noqa: F811
    import ouroboros.review_substrate as substrate
    from ouroboros.commit_admission import preflight_test_proof_matches
    from ouroboros.tools import commit_gate, git
    from ouroboros.tools.git_review_cycle import _run_reviewed_stage_cycle

    repo = Path(staged_body["repo"])
    # Unlike the fixture's Git helper, the real commit consumer uses repository identity.
    shared.git(repo, "config", "user.name", "Preflight fixture")
    shared.git(repo, "config", "user.email", "preflight@example.invalid")
    ctx = ToolContext(repo_dir=repo, drive_root=tmp_path / "gate-drive", task_id="preflight-refusal")
    if prior_proof != "absent":
        # Model a context that still owns a prior attestation. The selected gate
        # below must not mistake it for an invocation that got past preflight.
        # A worker mints it after its registry imported every tool module, so the browser
        # module's PLAYWRIGHT_BROWSERS_PATH default is already in the environment the proof
        # binds; a first registry built by the review below would change it (#2363).
        ToolRegistry(repo_dir=repo, drive_root=ctx.drive_root)
        shared.passing_test_runner(ctx)
        if prior_proof == "stale":
            (repo / "ouroboros" / "helper.py").write_text("VALUE = 3\n", encoding="utf-8")
        assert preflight_test_proof_matches(ctx, repo) is (prior_proof == "matching")
    proof = getattr(ctx, "_preflight_test_proof", None)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    checked, launched, briefs, evidence = [], [], [], []

    def refuse(*args, **kwargs):
        checked.append(args)
        return refusal

    def no_launch(*args, **kwargs):
        launched.append(args)
        pytest.fail("deterministic refusal must not start tests")

    monkeypatch.setattr(commit_gate, "deterministic_preflight", refuse)
    monkeypatch.setattr(git, "_run_review_preflight_tests", no_launch)
    monkeypatch.setattr(substrate, "run_review_request", _recording(shared.golden_substrate(briefs), evidence))

    head = shared.git(repo, "rev-parse", "HEAD")
    git._reset_commit_review_state(ctx)
    outcome = _run_reviewed_stage_cycle(ctx, "fix: proposal", time.time(), skip_advisory_review=True,
                                        skip_tests=skip_tests, goal="Ship the proposal", scope="helper.py")

    # Cyber continues to the real panel, whose received outcome returns to its author before any Git effect.
    assert outcome["status"] == "reviewed", outcome
    assert outcome["message"].startswith("Review outcome returned before commit."), outcome["message"]
    assert shared.git(repo, "rev-parse", "HEAD") == head, "no commit, tag or push before the author decides"
    reference = outcome["review_reference"]
    assert reference["task_id"] == ctx.task_id
    assert (reference["surface"], reference["tool_name"]) == ("commit", "commit_reviewed") and reference["review_record_id"]
    assert len(checked) == 1 and not launched
    assert getattr(ctx, "_preflight_test_proof", None) is proof  # do not destroy a prior proof
    record = review_ledger.load_record(ctx.drive_root, reference["review_record_id"])
    exhibit = record["preflight_execution"]
    assert exhibit["status"] == "not_run"
    # The same record's tests fact follows the exhibit this attempt froze, not the kept proof.
    assert record["tests"] == {"policy": "NOT_RUN", "result": "unknown", **(
        {"reason": "tests_not_started"} if prior_proof == "matching" else
        {"reason": "tests_proof_not_for_this_candidate"} if prior_proof == "stale" else {})}
    assert refusal in exhibit["reason"] and "not started" in exhibit["reason"]
    assert "skipped by the author" not in exhibit["reason"] and "suite failed" not in exhibit["reason"]
    assert sorted(brief["slot_id"] for brief in briefs) == ["s1", "t1", "t2"]
    assert all(_brief_text(brief).count(receipts.execution_section(exhibit)) == 1 for brief in briefs)
    assert len(evidence) == 3 and all(item["preflight_execution"] == exhibit for item in evidence)
    # Only the author's explicit continuation commits: the same record, no new critic, the refusal rechecked
    # and still disclosed, and still no test started.
    shared.git(repo, "add", "-A")
    committed = git._commit_reviewed(ctx, "fix: proposal", skip_advisory_review=True, skip_tests=skip_tests,
                                     goal="Ship the proposal", scope="helper.py", review_reference=reference,
                                     author_disposition={"disposition": "accepted",
                                                         "rationale": "Read all three seats; the refusal is known."})
    if prior_proof == "stale":  # the continuation's current check remains visible to its Cyber author
        assert "PREFLIGHT_BLOCKED" in committed and "ouroboros/helper.py" in committed, committed
    assert shared.git(repo, "rev-parse", "HEAD") != head and ctx._commit_review_status == "author_continued", committed
    assert f"review_record_id: {reference['review_record_id']}" in committed and refusal in committed
    assert len(briefs) == 3 and len(checked) == 2 and not launched
    assert ctx._preflight_execution["status"] == "not_run" and refusal in ctx._preflight_execution["reason"]
    assert review_ledger.load_record(ctx.drive_root, reference["review_record_id"])["preflight_execution"] == exhibit


@pytest.mark.parametrize("outcome", ["green_worktree", "skip", "failed", "failed_before_edit", "managed_unbound"])
def test_nonrefused_gate_keeps_real_test_and_skip_exhibits(tmp_path, monkeypatch, outcome):
    from ouroboros import commit_admission, preflight_runner
    from ouroboros.tools import commit_gate, git

    repo = _tiny_repo(tmp_path)
    # This fixture reaches the real runner; release policy is exercised separately.
    monkeypatch.setattr(commit_admission, "release_metadata_diagnostics", lambda *a, **kw: {
        "status": "not_applicable", "findings": [], "unavailable": []})
    failed = outcome.startswith("failed")
    if outcome == "green_worktree" or failed:
        imported = repo / "proof_import.py"
        imported.write_text("VALUE = 'staged'\n", encoding="utf-8")
        _git(repo, "add", "proof_import.py")
        _git(repo, "commit", "-qm", "Commit the import that the proposal will leave out of its diff")
        expected = "staged" if outcome == "failed" else "worktree"
        (repo / "tests" / "test_parallel.py").write_text(
            f"from proof_import import VALUE\n\ndef test_red():\n"
            f"    if VALUE != {expected!r}:\n"
            "        raise AssertionError(f'proof_import.VALUE: {VALUE}')\n", encoding="utf-8")
        _git(repo, "add", "tests/test_parallel.py")
        if outcome != "failed_before_edit":
            imported.write_text("VALUE = 'worktree'\n", encoding="utf-8")
    if outcome.endswith("unbound"):  # real green lanes whose tested checkout cannot be bound mint no proof
        monkeypatch.setattr(commit_admission, "capture_preflight_test_subject", lambda *_args, **_kwargs: None)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    monkeypatch.setenv("OUROBOROS_PRE_PUSH_TESTS", "1")
    monkeypatch.setenv("OUROBOROS_PREFLIGHT_TEST_WORKERS", "2")
    monkeypatch.setenv("OURO_TEST_WORKER_BUDGET", "2")  # nested slots: the gate must really run two workers
    execute, lanes = preflight_runner._execute_pytest_pass, []

    def counted(*args):
        lanes.append(tuple(args[3]))
        return execute(*args)

    monkeypatch.setattr(preflight_runner, "_execute_pytest_pass", counted)
    ctx = ToolContext(repo_dir=repo, drive_root=tmp_path / "gate-drive")
    if outcome == "managed_unbound":
        monkeypatch.setattr(git, "_managed_candidate_needs_proof", lambda _ctx: True)
    head, index = _git(repo, "rev-parse", "HEAD"), _git(repo, "write-tree")
    staged = {"binding": {"parents": [head], "tree_sha": index}}

    def gate(skip_tests=False):
        assert git._preflight_and_tests_gate(ctx, "candidate", time.time(),
                                             classification_paths=["tests/test_parallel.py"], staged=staged,
                                             skip_tests=skip_tests) is None
        return commit_gate._review_ledger_facts(
            ctx, "candidate", goal="", scope="", pre_fingerprint=staged, blocked=False, block_reason="",
            combined_findings=None, dispatch_refusal=None, pending=False)["tests"]

    tests = gate(skip_tests=outcome in ("skip", "managed_unbound"))
    # A red is asked twice more: alone, then on HEAD, whose module has no such test.
    assert len(lanes) == (4 if failed else {"green_worktree": 2, "skip": 0, "managed_unbound": 2}[outcome])
    if outcome == "green_worktree":
        exhibit = ctx._preflight_execution
        assert exhibit["status"] == "passed" and exhibit["lanes"] == ["parallel", "serial"]
        tested = exhibit["tested"]
        assert tested == {"head": head, "tree": ctx._preflight_test_proof.tree, "index_tree": index,
                          "file_surface": "worktree", "worktree_vs_index": "different_git_tree",
                          "worktree_vs_subject": "different_git_inputs"}
        assert tested["tree"] != index and _git(repo, "show", ":proof_import.py") == "VALUE = 'staged'"
        assert tests == {"policy": "run", "result": "passed", "proof": "candidate_bound", "tested": tested}
        for compact in (False, True):
            text = receipts.execution_section(exhibit, compact=compact)
            assert f"working-tree Git tree {tested['tree']}, index {index}" in text
            assert "differs from the index's Git tree" in text and "does not attest exact on-disk bytes" in text
        assert exhibit["evidence"] == "executed"
        assert gate() == tests and ctx._preflight_execution["evidence"] == "process_proof"
        assert "identical tested checkout and workload" in receipts.execution_section(ctx._preflight_execution)
        assert gate(skip_tests=True) == tests and ctx._preflight_execution["evidence"] == "process_proof"
        assert len(lanes) == 2 and ctx._commit_tests_this_call == "skipped by the author"
        current = ctx._preflight_test_disclosure
        counterfeit = {"status": "reused", "key": "other", "origin": {"task_id": "other"}}
        for key in ("workload_fingerprint", "evidence"):
            ctx._preflight_test_disclosure = {**current, key: "other", "receipt": counterfeit}
            assert gate(skip_tests=True) == tests
            readback = ctx._preflight_execution
            assert readback["evidence"] == "undisclosed" and readback["tested"] == tested
            assert not {"receipt", "receipt_origin"} & readback.keys()
        # The runner itself must not copy the neighbouring evidence into a fresh, otherwise matching event.
        assert gate() == tests and ctx._preflight_execution["evidence"] == "process_proof"
        assert not {"receipt", "receipt_origin"} & ctx._preflight_execution.keys()
        assert len(lanes) == 2
    else:  # the author's skip outranks a completed run that minted no proof
        reason = {"unbound": "the run completed but minted no proof of the tested subject",
                  "managed_unbound": "the run completed but minted no proof of the tested subject"}.get(
            outcome, "tests preflight did not pass" if failed else "skipped by the author (skip_tests)")
        exhibit = dict(ctx._preflight_execution)
        observed = exhibit.pop("observed", [])
        # The author's request is kept beside the gate's fact, all defaults included (a managed run ignores a skip).
        assert exhibit.pop("author_request", None) == {"skip_tests": outcome in ("skip", "managed_unbound"), "extra_tests": [],
                                                       "full_tests": False, "test_reason": ""}
        assert exhibit == {"status": "not_run", "reason": reason}
        if not failed:  # nothing ran red: the compatible NOT_RUN line stays the whole fact
            assert tests == {"policy": "NOT_RUN", "result": "unknown", **(
                {"reason": "tests_proof_not_for_this_candidate"} if outcome.endswith("unbound") else {})}
            section = receipts.execution_section(ctx._preflight_execution)
            assert not observed and section.splitlines()[1] == (
                f"NOT_RUN: {reason}. No passing test result is claimed for this candidate.")
            if outcome == "managed_unbound":
                monkeypatch.setattr(git, "_managed_candidate_needs_proof", lambda _ctx: False)
                gate(skip_tests=True)
                assert len(lanes) == 2 and ctx._preflight_execution["status"] == "not_run"
                assert ctx._preflight_execution["reason"] == "skipped by the author (skip_tests)"
            return
        # The same recorded red lane is distinct from green proof; Git comparisons name their targets.
        [run] = observed
        tested = run["tested"]
        same = outcome == "failed_before_edit"
        assert (run["outcome"], run["relation"], run["compared_with"]) == ("failed", "same_bytes", "the live checkout")
        assert tested == {"head": head, "tree": tested["tree"], "index_tree": index, "file_surface": "worktree",
                          "worktree_vs_index": "same_git_tree" if same else "different_git_tree",
                          "worktree_vs_subject": "same_git_inputs" if same else "different_git_inputs"}
        assert tested["tree"] and (tested["tree"] == index) is same
        assert tests == {"policy": "run", "result": "failed", "reason": "tests_preflight_blocked", "tested": tested,
                         "relation": "same_bytes", "compared_with": "the live checkout", "differs": []}
        assert run["evidence"] == ctx._preflight_test_evidence and run["terminal"] == "read"
        actual = "staged" if same else "worktree"
        assert "test_red" in run["diagnosis"] and f"proof_import.VALUE: {actual}" in run["diagnosis"]
        if same:
            imported.write_text("VALUE = 'later-unselected-edit'\n", encoding="utf-8")
            assert gate(skip_tests=True) == {"policy": "NOT_RUN", "result": "unknown"} and len(lanes) == 4
            [earlier] = ctx._preflight_execution["observed"]
            assert earlier["tested"] == tested and earlier["relation"] == "other_bytes" and earlier["differs"] == ["tree"]
        handback = receipts.exhibit_handback({"preflight_execution": ctx._preflight_execution}, ctx)
        [reported] = handback["tests_exhibit"]["observed"]
        assert reported == {"source": "hermetic_tests", "outcome": "failed", "tested": tested,
                            "relation": "other_bytes" if same else "same_bytes", "compared_with": "the live checkout",
                            "differs": ["tree"] if same else []}
        assert ("test_run_this_call" not in handback) is same
        section = receipts.execution_section(ctx._preflight_execution)
        assert "FAILED: a lane exited red" in section
        assert f"recorded Git inputs {'differ from' if same else 'match'} the live checkout" in section
        assert ("matches the review checkout's starting HEAD and Git tree" if same else
                "differs from the review checkout's starting HEAD or Git tree") in section
        assert "NOT_RUN names the missing proof only; the runs and checks below were recorded." in section
        assert "test_red" in section and "never proof" in section


def test_legacy_test_identity_does_not_supply_an_execution_surface(tmp_path, monkeypatch):
    _ctx, _project, old_exhibit = _foreign_review(tmp_path, monkeypatch)
    frozen = SimpleNamespace(parent_sha=old_exhibit["tested"]["head"], tree_sha=old_exhibit["tested"]["tree"])
    rebound = receipts.bind_execution_exhibit(old_exhibit, frozen)
    assert rebound == old_exhibit
    assert "Test file surface and its relation to the index are unrecorded" in receipts.execution_section(rebound)
    assert receipts.exhibit_summary(rebound)["tested"] == old_exhibit["tested"]


@pytest.mark.parametrize("legacy", [False, True], ids=["original-exhibit", "legacy-absent"])
def test_crash_before_first_ledger_write_rejoins_the_original_request_exhibit(tmp_path, monkeypatch, legacy):
    import ouroboros.review_substrate as substrate
    from ouroboros import review_custody
    from ouroboros.observability import read_call_payload
    from ouroboros.tools import review_change
    from ouroboros.tools.review_change_custody import recorded_commit_assignment

    ctx, project, original = _foreign_review(tmp_path, monkeypatch)
    later = {**original, "evidence": "receipt", "receipt": "f" * 64,
             "receipt_origin": {"task_id": "later-call"}}
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "1")
    sends, requests = [], []
    answer, starts = _pending_then_answering_seat("t2", "invocation-before-ledger")
    physical = shared.golden_physical_seam(sends, answer=answer)

    def transport(self, request, slot, **kwargs):
        if legacy:
            request.evidence.pop("preflight_execution", None)  # an actual old request without the field
        requests.append((slot.slot_id, copy.deepcopy(request)))
        return physical(self, request, slot, **kwargs)

    def crash(*args, **kwargs):
        raise SystemExit("crash before first ledger write")

    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", transport)
    ask = dict(subject="index", goal="Bump", scope="app.py")
    with monkeypatch.context() as fault:
        fault.setattr(review_change, "_settle", crash)
        with pytest.raises(SystemExit, match="crash before first ledger write"):
            review_change.run_review_change(ctx, **ask, _preflight_execution=None if legacy else original)

    [paid] = _paid_rows(ctx.drive_root, project)
    # The reservation opened its address before any send; the crash left it untouched, never settled.
    reserved = review_ledger.load_record(ctx.drive_root, paid.review_record_id)
    assert (reserved["revision"], reserved["state"]) == (0, "pending")
    assert len(sends) == 3 and len(starts) == 1
    assert all(row.get("operation_id") and not row.get("prompt_ref") for row in paid.triad_raw_results)
    collector = SimpleNamespace(**vars(ctx))
    collector._pending_review_attempt = paid
    collector._current_review_retry_key = paid.review_retry_key
    retained = {}
    for row in paid.triad_raw_results:
        request, slot = recorded_commit_assignment(collector, "multi_model_review", row)
        retained[slot.slot_id] = (row["operation_id"], copy.deepcopy(request.evidence))
        if legacy:
            assert "preflight_execution" not in request.evidence
        else:
            assert request.evidence["preflight_execution"] == original
        # These bytes were sent to each seat before the crash, not rebuilt by rejoin.
        sent = next(item for seat, item in requests if seat == slot.slot_id)
        assert sent.retry_key == request.retry_key and sent.evidence == request.evidence

    # Drop process-local custody and supply a conflicting newer fact on a fresh ctx.
    review_custody._ACTIVE.clear()
    review_custody._NO_RESEND.clear()
    restarted = ToolContext(repo_dir=ctx.repo_dir, system_repo_dir=ctx.system_repo_dir, drive_root=ctx.drive_root,
                            workspace_root=project, workspace_mode="external", task_id=ctx.task_id)
    result = review_change.run_review_change(restarted, **ask, _preflight_execution=later)

    assert (result["state"], result["record_id"]) == ("settled", paid.review_record_id), result
    assert len(sends) == 4 and sends[-1]["reconcile_only"]
    assert sends[-1]["operation_id"] == retained["t2"][0]
    assert sends[-1]["retry_state"] == {"pending_invocation_id": "invocation-before-ledger"}
    assert len(starts) == 1  # only the exact invocation was collected; no paid resend
    [settled] = _paid_rows(ctx.drive_root, project)
    assert settled.review_record_id == paid.review_record_id and not settled.late_result_pending
    record = review_ledger.load_record(ctx.drive_root, result["record_id"])
    assert record["preflight_execution"] == ({"status": "unobserved"} if legacy else original)
    for operation, evidence in retained.values():
        _manifest, payload, _refs = read_call_payload(ctx.drive_root, task_id=ctx.task_id,
                                                     call_id=operation + "_prompt")
        assert payload["request"]["evidence"] == evidence
