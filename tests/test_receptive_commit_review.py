"""#1741 receptive commit review (and review_change) through the real handlers, stage cycle,
wave, substrate, custody drain and frozen checkout over a real Git repository.

The stand-ins are a scripted two-seat retrieving reviewer (whose physical rounds
cross the attempt ledger), release metadata, the tests preflight and publication. An addressed message
ends the author's wait while launched AND unsent reviewers continue over the frozen
subject; the old handler never reaches Git; one whole-wave notice follows; the same
unchanged call rejoins at $0; only an explicit continuation commits.
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import threading
import time
from types import SimpleNamespace

import pytest

from ouroboros import model_wait, review_pause
from ouroboros import usage_accounting as ua
from ouroboros.owner_mailbox import drain_owner_entries, write_owner_message
from ouroboros.review_state import load_state
from ouroboros.task_results import write_task_result
from tests._slow_git import posix_git, slow_git  # noqa: F401
from tests._task_controls import ENDINGS, LETTERS, end_the_work, forget, last_turn_asked, running

TASK = "receptive-author"


def _git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def until(predicate, timeout=60.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.02)
    raise AssertionError("expected state did not arrive")


def _extract(_response):
    return {"prompt_tokens": 3, "completion_tokens": 2}, .01, True


class Reviewer:
    """Two retrieving seats. In the first wave ``m1`` launches at once and ``m2`` is still
    preparing (before its first physical send) until ``launch_m2`` is set; each first-wave seat
    answers only after its gate opens. Later waves run ungated. Every seat answers with the bytes
    of ``change.py`` it reads under the reading root its own wave received."""

    def __init__(self, roots):
        self.roots = roots
        self.gates = {"m1": threading.Event(), "m2": threading.Event()}
        self.sent = {"m1": threading.Event(), "m2": threading.Event()}
        self.launch_m2, self.preparing_m2 = threading.Event(), threading.Event()
        self.rounds, self.read, self.reads = [], {}, []
        self._first, self._lock = {"m1": True, "m2": True}, threading.Lock()

    def chat(self, messages, model, model_role="", **kwargs):
        root = self.roots[model]  # this wave's reading root, bound when its seat started
        with self._lock:
            first, self._first[model] = self._first[model], False
        if first and model == "m2":
            self.preparing_m2.set()
            assert self.launch_m2.wait(60)

        def send():
            from ouroboros.llm_attempt import require_physical_dispatch_window
            require_physical_dispatch_window()  # the real final-sender handoff: Pause's refusal lives here
            self.rounds.append(model)
            self.sent[model].set()
            assert not first or self.gates[model].wait(60)
            return {"round": model}
        ua.execute_physical_attempt(ua.AttemptRequest(model=model, provider="test", reservation_usd=.05),
                                    send, extractor=_extract)
        self.read[model] = text = (pathlib.Path(root) / "change.py").read_text(encoding="utf-8")
        self.reads.append((model, root, text))
        from ouroboros.tools.scope_review_contract import SCOPE_REQUIRED_ITEMS
        answer = {"change": [], "change_clean": True, "coupling": [
            {"item": item, "verdict": "PASS", "severity": "advisory",
             "reason": f"checked the change and its consumers; change.py reads {text.strip()!r}"}
            for item in sorted(SCOPE_REQUIRED_ITEMS)]}
        return {"content": json.dumps(answer)}, {"prompt_tokens": 3, "completion_tokens": 2}

    def release(self):
        self.launch_m2.set()
        for gate in self.gates.values():
            gate.set()


@pytest.fixture
def author(tmp_path, monkeypatch):
    from ouroboros import commit_admission, config
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.tools import git, review, review_helpers
    from ouroboros.tools.registry import ToolContext
    from ouroboros.triad_review import REVIEW_TWO_PART_OBJECT_CONTRACT

    config.reset_runtime_mode_baseline_for_tests()
    config.initialize_runtime_mode_baseline("pro")
    monkeypatch.setenv("TOTAL_BUDGET", "1000")
    monkeypatch.setattr(review_pause, "DETACH_POLL_SEC", 0.05)
    repo, data = tmp_path / "repo", tmp_path / "data"
    repo.mkdir()
    data.mkdir()
    for args in (("init",), ("config", "user.name", "Test"), ("config", "user.email", "test@example.invalid"),
                 ("config", "core.autocrlf", "false")):
        _git(repo, *args)
    (repo / "change.py").write_text("value = 1\n", encoding="utf-8")
    (repo / "VERSION").write_text("1.0.0\n", encoding="utf-8")
    _git(repo, "add", "change.py", "VERSION")
    _git(repo, "commit", "-m", "base")
    (repo / "change.py").write_text("value = 2\n", encoding="utf-8")
    write_task_result(data, TASK, "running", chat_id=7)
    ctx = ToolContext(repo_dir=repo, drive_root=data, task_id=TASK, emit_progress_fn=lambda *a, **k: None)
    ctx.task_attempt, ctx.current_task_type, ctx._loop_mailbox_seen_ids = 1, "task", set()
    ctx.branch_dev = _git(repo, "branch", "--show-current")
    ctx.owner_wait_callback = lambda *_a, **_k: "parked"  # an interactive author's continuation owner
    ctx.task_lifecycle_bound = True  # as the agent binds a task's context: Pause and budget scope apply
    monkeypatch.setattr(review_helpers, "check_worktree_readiness", lambda *a, **kw: [])
    monkeypatch.setattr(commit_admission, "release_metadata_diagnostics", lambda *a, **kw: {
        "status": "not_applicable", "findings": [], "unavailable": []})
    monkeypatch.setattr(git, "_managed_candidate_needs_proof", lambda ctx: False)
    monkeypatch.setattr(git, "_run_review_preflight_tests", lambda *a, **k: None)
    monkeypatch.setattr(git, "_post_commit_result", lambda *a, **k: None)
    pushes = []
    monkeypatch.setattr(git, "_auto_push", lambda *a, **k: pushes.append("push") or "")
    monkeypatch.setattr(git, "commit_review_contract_fingerprint", lambda: "receptive-contract")
    monkeypatch.setattr("ouroboros.tools.review_admission.admit_commit_gate_wave", lambda *_a: None)
    roots = {}
    from ouroboros import review_substrate
    real_run = review_substrate.run_review_request

    def recording(request, *, slots, **kw):
        roots[slots[0].model] = request.session_root  # each seat's reading root, as the substrate received it
        return real_run(request, slots=slots, **kw)
    monkeypatch.setattr(review_substrate, "run_review_request", recording)
    plan = {"models": ["m1", "m2"], "routes": [ReviewRouteKind.API_CHAT] * 2, "efforts": ["high"] * 2,
            "slot_ids": ["first", "second"], "use_local": [False] * 2, "subagent_ids": ["", ""],
            "session_targets": ["", ""], "session_profiles": ["", ""], "retrieves": [True, True],
            "parts": [("change", "coupling")] * 2, "session_tasks": ["Review this candidate."] * 2,
            "session_policies": [{"output_contract": REVIEW_TWO_PART_OBJECT_CONTRACT}] * 2,
            "brief_shas": ["brief-sha"] * 2}

    def prepared(ctx, commit_message, review_rebuttal="", repo_dir=None, goal="", scope="", subject=None):
        root = subject.review_root if subject is not None else ctx.repo_dir
        return ({"prompt": "Review this candidate.", "models": list(plan["models"]), "stable_prefix_len": 0,
                 "routes": list(plan["routes"]), "session_task": "", "target_repo": root,
                 "row_plan": json.loads(json.dumps(plan, default=str)) | {"routes": list(plan["routes"])},
                 "layer": "core", "brief_texts": {"brief-sha": "Review this candidate."}}, None, False)
    monkeypatch.setattr(review, "_prepare_unified_review", prepared)
    reviewer = Reviewer(roots)
    monkeypatch.setattr(review, "LLMClient", lambda: reviewer)
    events, producers = [], []
    yield SimpleNamespace(ctx=ctx, repo=repo, data=data, git=git, reviewer=reviewer, roots=roots, pushes=pushes,
                          events=events, producers=producers)
    reviewer.release()
    # Join every author call while its fakes are still installed: an empty operation registry does
    # not prove a call stopped (it may not have registered yet), and a call that outlives teardown
    # runs on restored real bindings (#1955).
    for producer in producers:
        producer.join(60)
    assert not [p.name for p in producers if p.is_alive()], "an author call outlived its test"
    from ouroboros import review_operation
    until(lambda: not [op for op in review_operation._LIVE.values() if op.task_id == TASK], timeout=60)
    config.reset_runtime_mode_baseline_for_tests()


def _parent(a):
    import queue
    return model_wait.task_model_wait_scope(task={"id": TASK, "chat_id": 7, "_attempt": 1}, drive_root=a.data,
                                            event_queue=queue.Queue(), worker_slot_held=False)


def _join(thread):
    """Wait for completion, failing at the hang bound before reading the result."""
    thread.join(60)
    assert not thread.is_alive(), f"author call {thread.name} did not finish"


def _produce(a, run):
    """Start one author call that the fixture owns and joins."""
    thread = threading.Thread(target=run)
    a.producers.append(thread)
    thread.start()
    return thread


def _commit(a, outcome, key="result", message="Change value", paths=("change.py",), **kwargs):
    def run():
        with _parent(a):
            outcome[key] = a.git._commit_reviewed(a.ctx, message, paths=list(paths),
                                                  skip_advisory_review=True, **kwargs)
    return _produce(a, run)


def _collected_at_zero(a, reference, settled):
    """What collecting a settled round at $0 owes (``settle_completed_round``, #2410), on the wave's own rows: the
    call's own row names the settled record yet bought nothing (unpaid, no custody), the settled row keeps its paid
    outcome with no custody left, and no third row names that record."""
    from ouroboros.review_state import _attempt_has_active_review_custody

    rows = {row.attempt: row for row in load_state(a.data).attempts if row.review_record_id == settled.review_record_id}
    own, old = rows[reference["attempt"]], rows[settled.attempt]
    assert sorted(rows) == sorted({own.attempt, old.attempt}) and own.attempt != old.attempt, rows
    assert not own.paid and not _attempt_has_active_review_custody(own), own
    assert old.paid and (old.status, old.phase) == ("reviewed", "review_only"), old
    assert not _attempt_has_active_review_custody(old), old


def _read_mail(a):
    """The loop's round-top drain: before its next call the author has read every message."""
    drain_owner_entries(a.data, TASK, a.ctx._loop_mailbox_seen_ids, 1)


def _notices(a, surface="commit"):
    """Every settlement notice written, delivered (acknowledged by a real loop) or not."""
    return [entry for entry in drain_owner_entries(a.data, TASK, set(), 1, include_acknowledged=True)
            if str(entry.get("msg_id") or "").startswith(f"{surface}-review-settled:")]


def test_mail_ends_the_author_wait_reviewers_continue_over_frozen_bytes_and_git_waits(author):
    a, outcome = author, {}
    head = _git(a.repo, "rev-parse", "HEAD")
    thread = _commit(a, outcome)
    assert a.reviewer.sent["m1"].wait(60) and a.reviewer.preparing_m2.wait(60)
    assert "review_checkouts" in a.roots["m1"], "a receptive wave reads the frozen checkout, never the live index"
    write_owner_message(a.data, "How is the commit going?", TASK)
    _join(thread)
    result = outcome["result"]
    assert result.startswith("Review outcome returned before commit: reviewers are still running."), result
    assert "An addressed message reached you" in result
    assert _git(a.repo, "rev-parse", "HEAD") == head and not a.pushes, "no Git effect before the author decides"
    rows = {row["slot_id"]: row for row in a.ctx._last_triad_raw_results}
    assert rows["first"]["operation_state"] == "in_flight" and rows["first"]["late_result_pending"]
    assert rows["second"]["operation_state"] == "pending_dispatch", "the unsent seat is awaited, not refused"
    wait = a.ctx._left_review_wait
    assert wait and wait["surface"] == "commit" and not wait["done"]
    attempt = load_state(a.data).attempts[-1]
    assert attempt.phase == "late_wait" and attempt.late_result_pending
    # The author keeps working on the live tree; the seats keep reading the frozen subject.
    (a.repo / "change.py").write_text("value = 3\n", encoding="utf-8")
    a.reviewer.launch_m2.set()
    assert a.reviewer.sent["m2"].wait(60), "mail is not Pause: the unsent seat still launches"
    a.reviewer.gates["m1"].set()
    a.reviewer.gates["m2"].set()
    until(lambda: len(a.reviewer.read) == 2)
    assert set(a.reviewer.read.values()) == {"value = 2\n"}, a.reviewer.read
    notices = until(lambda: _notices(a))
    assert len(notices) == 1 and "[Review settled]" in notices[0]["text"]
    assert notices[0]["review_feedback"]["attempt"] == attempt.attempt
    time.sleep(0.3)
    assert _git(a.repo, "rev-parse", "HEAD") == head and not a.pushes, "the left handler never reaches Git later"
    assert sorted(a.reviewer.rounds) == ["m1", "m2"]
    # The same unchanged call rejoins and collects the settled wave at $0.
    (a.repo / "change.py").write_text("value = 2\n", encoding="utf-8")
    _read_mail(a)
    again = {}
    _join(_commit(a, again))
    assert again["result"].startswith("Review outcome returned before commit."), again["result"]
    assert sorted(a.reviewer.rounds) == ["m1", "m2"], "no second paid send"
    reference = json.loads(again["result"].split("\n", 1)[1])["review_reference"]
    # Settled, the wave is a completed round: the call collects ITS record at $0 under its own row (#2587/#2590).
    assert reference["review_record_id"] == attempt.review_record_id
    _collected_at_zero(a, reference, attempt)
    # Only the explicit continuation commits, over the current bytes.
    (a.repo / "change.py").write_text("value = 3\n", encoding="utf-8")
    final = {}
    _join(_commit(a, final, review_reference=reference, author_disposition={
        "disposition": "partial", "rationale": "Read the settled PASS; committing my later correction."}))
    assert _git(a.repo, "rev-parse", "HEAD") != head, final
    assert _git(a.repo, "show", "HEAD:change.py") == "value = 3"
    assert a.ctx._commit_review_status == "author_continued" and len(a.pushes) == 1
    assert sorted(a.reviewer.rounds) == ["m1", "m2"]
    assert len(_notices(a)) == 1


def _closed_uncollected_wave(a):
    """A wave the author left in its late_wait (mail ended the call) whose reviewers then answered: one row of this
    task, ``reviewed`` in ``review_only``, no custody left, nobody collected it. The index still holds its subject,
    ``value = 2``. Returns that row and the reference the author was handed."""
    from ouroboros.review_state import _attempt_has_active_review_custody

    outcome = {}
    thread = _commit(a, outcome)
    assert a.reviewer.sent["m1"].wait(60) and a.reviewer.preparing_m2.wait(60)
    write_owner_message(a.data, "Checking the file after the review.", TASK)
    _join(thread)
    reference = json.loads(outcome["result"].split("\n", 1)[1])["review_reference"]
    a.reviewer.release()
    until(lambda: _notices(a))
    rows = [row for row in load_state(a.data).attempts if row.review_record_id == reference["review_record_id"]]
    assert len(rows) == 1 and not _attempt_has_active_review_custody(rows[0]), rows
    assert (rows[0].status, rows[0].phase) == ("reviewed", "review_only"), rows
    _read_mail(a)
    return rows[0], reference


@pytest.mark.parametrize("restaged", [False, True])
def test_a_new_subject_never_restages_a_closed_wave_s_index(author, monkeypatch, restaged):
    """A closed uncollected wave lends nothing to another subject: its staged ``value = 2`` (left by the wave, or
    restored and added again by hand) is never silently what a new subject reviews while the file holds
    ``value = 3`` (#5180): the call stops at $0 naming it. With ``stage_working_files`` the preflight sees the file,
    and the red gate returns exactly ``value = 2`` to the index, never HEAD."""
    a = author
    _closed_uncollected_wave(a)
    if restaged:
        _git(a.repo, "restore", "--staged", "--", "change.py")
        _git(a.repo, "add", "--", "change.py")
    (a.repo / "change.py").write_text("value = 3\n", encoding="utf-8")
    seen, outcome, forced = [], {}, {}
    monkeypatch.setattr(a.git, "_run_review_preflight_tests", lambda *_a, **_kw: seen.append(
        _git(a.repo, "show", ":change.py")) or "1 failed")

    _join(_commit(a, outcome, message="Separate new change"))

    assert "GIT_UNSTAGED_WORKTREE_EDITS_BLOCKED" in outcome["result"] and "change.py" in outcome["result"], outcome
    assert seen == [] and sorted(a.reviewer.rounds) == ["m1", "m2"]
    assert _git(a.repo, "show", ":change.py") == "value = 2"
    assert (a.repo / "change.py").read_text(encoding="utf-8") == "value = 3\n"

    _join(_commit(a, forced, message="Separate new change", stage_working_files=True))

    assert "1 failed" in forced["result"] and sorted(a.reviewer.rounds) == ["m1", "m2"], forced
    assert seen == ["value = 3"] and _git(a.repo, "show", ":change.py") == "value = 2"
    assert (a.repo / "change.py").read_text(encoding="utf-8") == "value = 3\n"


def _hand_staged_newer_file(a):
    """The author's hand-staged ``value = 2`` with the file already holding ``value = 3``: the #5180 state."""
    _git(a.repo, "add", "--", "change.py")
    (a.repo / "change.py").write_text("value = 3\n", encoding="utf-8")


def _reference(result):
    return json.loads(result.split("\n", 1)[1])["review_reference"]


@pytest.mark.parametrize("flagged", [False, True])
@pytest.mark.parametrize("new_doc", [False, True], ids=["one file", "file and new doc"])
def test_a_flagged_wave_hands_back_the_earlier_staged_version_and_names_the_continuation(author, flagged, new_doc):
    """A wave that took the working files (``stage_working_files``) read ``value = 3``; its settled handback releases that
    staging, so the hand-staged ``value = 2`` is the index's again. The outcome says which path it released and how to land
    the working files: the continuation repeats the flag (lands ``value = 3``) or, without it, is refused while the file
    differs and lands the earlier staged ``value = 2`` once the file matches it. A new doc named with the file is
    reviewed and landed the same way. One paid wave either way."""
    a = author
    head = _git(a.repo, "rev-parse", "HEAD")
    paths = ["change.py", "notes.md"] if new_doc else ["change.py"]
    if new_doc:
        (a.repo / "notes.md").write_text("new doc\n", encoding="utf-8")
    _hand_staged_newer_file(a)
    a.reviewer.release()
    outcome = {}
    _join(_commit(a, outcome, paths=paths, stage_working_files=True))
    result = outcome["result"]
    assert result.startswith("Review outcome returned before commit."), result
    assert set(a.reviewer.read.values()) == {"value = 3\n"} and sorted(a.reviewer.rounds) == ["m1", "m2"]
    assert ("stage_working_files staged the working files of change.py for this review over their earlier staged entries; "
            "this handback undoes that staging" in result and "review_reference and an author_disposition and repeat "
            "stage_working_files=true" in result), result
    assert "of the staged bytes" not in result  # the wave took the working files, so nothing was reviewed as staged bytes
    assert _git(a.repo, "show", ":change.py") == "value = 2" and _git(a.repo, "rev-parse", "HEAD") == head
    assert (a.repo / "change.py").read_text(encoding="utf-8") == "value = 3\n"
    assert not _git(a.repo, "ls-files", "--", "notes.md") and (a.repo / "notes.md").exists() == new_doc

    reference = _reference(result)
    with _parent(a):  # a read-only read-back: the index no longer holds the reviewed bytes, and the file differs from it
        drifted = a.git._commit_reviewed(a.ctx, review_reference=reference)
    assert "the index no longer holds the bytes it reviewed" in drifted
    # Readback notes the observed drift; the actual continuation below decides whether to stage it.
    assert "Note: the working files of change.py differ from what the index stages now" in drifted, drifted
    assert "stage_working_files=true" in drifted and "is refused while they differ" not in drifted, drifted
    (a.repo / "change.py").write_text("value = 2\n", encoding="utf-8")  # the file as the index stages it: nothing to note
    with _parent(a):
        matching = a.git._commit_reviewed(a.ctx, review_reference=reference)
    assert "the index no longer holds the bytes it reviewed" in matching and "Note: the working files" not in matching, matching
    assert "stage_working_files" not in matching.split("\n", 1)[0], matching  # a plain continuation lands it
    (a.repo / "change.py").write_text("value = 3\n", encoding="utf-8")

    landed = {}
    if not flagged:  # the owner's decision: without the flag the continuation is refused while the file differs
        _join(_commit(a, landed, review_reference=reference, author_disposition={"disposition": "accepted", "rationale": "Landing."},
                      paths=paths))
        assert "GIT_UNSTAGED_WORKTREE_EDITS_BLOCKED" in landed["result"], landed
        assert _git(a.repo, "rev-parse", "HEAD") == head and _git(a.repo, "show", ":change.py") == "value = 2", landed
        assert (a.repo / "change.py").read_text(encoding="utf-8") == "value = 3\n"
        assert not _git(a.repo, "ls-files", "--", "notes.md") and sorted(a.reviewer.rounds) == ["m1", "m2"] and not a.pushes
        (a.repo / "change.py").write_text("value = 2\n", encoding="utf-8")  # the file as the index stages it
    _join(_commit(a, landed, review_reference=reference, author_disposition={"disposition": "accepted", "rationale": "Landing."},
                  paths=paths, stage_working_files=flagged))

    assert landed["result"].startswith("OK: committed"), landed
    assert _git(a.repo, "show", "HEAD:change.py") == ("value = 3" if flagged else "value = 2"), landed
    assert not new_doc or _git(a.repo, "show", "HEAD:notes.md") == "new doc", landed
    assert (a.repo / "change.py").read_text(encoding="utf-8") == ("value = 3\n" if flagged else "value = 2\n")
    assert sorted(a.reviewer.rounds) == ["m1", "m2"] and len(a.pushes) == 1 and a.ctx._own_staging_tail is None


@pytest.mark.parametrize("flagged", [False, True])
def test_a_collected_wave_over_hand_staged_bytes_names_the_working_edits_and_keeps_both_continuations(author, flagged):
    """A wave reviewed the hand-staged ``value = 2`` while the file held the same; the author then wrote ``value = 3``. The
    same unchanged call collects that paid wave at $0: nothing was staged or bought, and the outcome says the working file
    differs from the staged bytes the wave read. A plain continuation is refused while the file differs and lands those
    staged bytes once the file matches them; with the flag the working ``value = 3`` lands. The earlier staging is never
    described as returned, because this call staged nothing over it."""
    a = author
    head = _git(a.repo, "rev-parse", "HEAD")
    _git(a.repo, "add", "--", "change.py")
    a.reviewer.release()
    outcome = {}
    _join(_commit(a, outcome))
    assert outcome["result"].startswith("Review outcome returned before commit."), outcome["result"]
    assert set(a.reviewer.read.values()) == {"value = 2\n"}
    reference = _reference(outcome["result"])
    (a.repo / "change.py").write_text("value = 3\n", encoding="utf-8")
    collected = {}
    _join(_commit(a, collected))
    text = collected["result"]

    assert text.startswith("Review outcome returned before commit."), text
    assert ("the working files of change.py differ from what the index stages, so this outcome is of those staged bytes"
            in text and "repeat stage_working_files=true" in text), text
    assert "returns the staging" not in text and "stage_working_files staged the working files" not in text
    assert sorted(a.reviewer.rounds) == ["m1", "m2"] and _git(a.repo, "show", ":change.py") == "value = 2"
    assert _git(a.repo, "rev-parse", "HEAD") == head

    landed = {}
    if not flagged:  # the owner's decision: a plain continuation is refused while the file differs from the staged bytes
        _join(_commit(a, landed, review_reference=reference, author_disposition={"disposition": "accepted", "rationale": "Landing."}))
        assert "GIT_UNSTAGED_WORKTREE_EDITS_BLOCKED" in landed["result"], landed
        assert _git(a.repo, "rev-parse", "HEAD") == head and _git(a.repo, "show", ":change.py") == "value = 2", landed
        assert (a.repo / "change.py").read_text(encoding="utf-8") == "value = 3\n" and not a.pushes
        assert sorted(a.reviewer.rounds) == ["m1", "m2"]
        (a.repo / "change.py").write_text("value = 2\n", encoding="utf-8")
    _join(_commit(a, landed, review_reference=reference, author_disposition={"disposition": "accepted", "rationale": "Landing."},
                  stage_working_files=flagged))

    assert landed["result"].startswith("OK: committed"), landed
    assert _git(a.repo, "show", "HEAD:change.py") == ("value = 3" if flagged else "value = 2"), landed
    assert (a.repo / "change.py").read_text(encoding="utf-8") == ("value = 3\n" if flagged else "value = 2\n")
    assert len(a.pushes) == 1
    assert sorted(a.reviewer.rounds) == ["m1", "m2"]


def test_a_collection_of_a_left_flagged_wave_names_the_staging_it_returns(author):
    """A flagged wave the author left keeps the working ``value = 3`` staged while its reviewers answer; the same
    unchanged call then collects it at $0. The pending outcome says the staging stays for the rejoin; the collected one
    says the handback returns it to the hand-staged ``value = 2`` and how to land the working files, which the
    continuation does with the flag. One paid wave."""
    a = author
    _hand_staged_newer_file(a)
    outcome = {}
    thread = _commit(a, outcome, stage_working_files=True)
    assert a.reviewer.sent["m1"].wait(60) and a.reviewer.preparing_m2.wait(60)
    write_owner_message(a.data, "Checking the file after the review.", TASK)
    _join(thread)
    reference = _reference(outcome["result"])
    assert "that staging stays for this wave's free rejoin" in outcome["result"], outcome["result"]
    assert _git(a.repo, "show", ":change.py") == "value = 3" and a.ctx._own_staging_tail is not None
    a.reviewer.release()
    until(lambda: _notices(a))
    _read_mail(a)
    collected = {}
    _join(_commit(a, collected))
    text = collected["result"]
    assert ("this handback returns the staging this task's earlier wave left for change.py" in text
            and "repeat stage_working_files=true" in text), text
    reference = _reference(text)
    assert sorted(a.reviewer.rounds) == ["m1", "m2"] and _git(a.repo, "show", ":change.py") == "value = 2"
    assert a.ctx._own_staging_tail is None
    landed = {}
    _join(_commit(a, landed, review_reference=reference, author_disposition={"disposition": "accepted", "rationale": "Landing."},
                  stage_working_files=True))
    assert landed["result"].startswith("OK: committed") and _git(a.repo, "show", "HEAD:change.py") == "value = 3", landed
    assert sorted(a.reviewer.rounds) == ["m1", "m2"] and a.ctx._own_staging_tail is None


def _restarted(a):
    """The task's worker started again: a new context over the same checkout, drive and task, holding nothing of the
    earlier worker's memory; its loop reads its mailbox before its next call."""
    from ouroboros.tools.registry import ToolContext

    ctx = ToolContext(repo_dir=a.repo, drive_root=a.data, task_id=TASK, emit_progress_fn=lambda *_a, **_k: None)
    ctx.task_attempt, ctx.current_task_type, ctx._loop_mailbox_seen_ids = 1, "task", set()
    ctx.branch_dev, ctx.task_lifecycle_bound = _git(a.repo, "branch", "--show-current"), True
    ctx.owner_wait_callback = lambda *_a, **_k: "parked"
    a.ctx = ctx
    _read_mail(a)


@pytest.mark.parametrize("commit_uncertain,stage_by_hand", [(False, True), (True, True), (False, False)],
                         ids=["confirmed", "uncertain", "confirmed-auto-stage"])
def test_landing_a_read_only_collected_wave_releases_its_carried_staging(author, monkeypatch, commit_uncertain, stage_by_hand):
    """A different index makes collection read-only. Restoring the reviewed index lets the author land it directly;
    only a verified landing retires the carried record and its recovery ref, without touching later manual staging."""
    from ouroboros.tools import kept_staging, patch_staging
    from ouroboros.tools.git_plumbing import _carried_file, _settle_own_staging, _stage_own

    a, outcome = author, {}
    _hand_staged_newer_file(a)
    head = _git(a.repo, "rev-parse", "HEAD")
    thread = _commit(a, outcome, stage_working_files=True)
    assert a.reviewer.sent["m1"].wait(60) and a.reviewer.preparing_m2.wait(60)
    write_owner_message(a.data, "Checking a different index entry.", TASK)
    _join(thread)
    reference = _reference(outcome["result"])
    carried = _carried_file(a.ctx)[0]
    refs = "refs/ouroboros/kept-staging/"
    [kept] = _git(a.repo, "for-each-ref", "--format=%(refname)", refs).split()
    _git(a.repo, "restore", "--staged", "--", "change.py")
    a.reviewer.release()
    until(lambda: _notices(a))
    _restarted(a)
    with _parent(a):
        collected = a.git._commit_reviewed(a.ctx, review_reference=reference)
    assert "read-only" in collected and carried.is_file(), collected
    assert _git(a.repo, "show", "HEAD:change.py") == "value = 1" and _git(a.repo, "diff", "--cached", "--name-only") == ""
    if stage_by_hand:
        _git(a.repo, "add", "--", "change.py")
    else:
        # An unrelated recovery entry for the same path must still be reported after landing.
        (a.repo / "change.py").write_text("value = 8\n", encoding="utf-8")
        _git(a.repo, "add", "--", "change.py")
        [other] = kept_staging.keep(a.ctx, a.repo, patch_staging.index_entries(a.repo, ["change.py"]))
        _git(a.repo, "restore", "--staged", "--", "change.py")
        (a.repo / "change.py").write_text("value = 3\n", encoding="utf-8")
    if commit_uncertain:
        run_cmd = a.git.run_cmd

        def lose_commit_confirmation(cmd, *args, **kwargs):
            result = run_cmd(cmd, *args, **kwargs)
            if cmd[:2] == ["git", "commit"]:
                raise OSError("commit result lost")
            return result

        monkeypatch.setattr(a.git, "run_cmd", lose_commit_confirmation)
    with _parent(a):
        landed = a.git._commit_reviewed(a.ctx, review_reference=_reference(collected),
                                        author_disposition={"disposition": "accepted", "rationale": "Land the reviewed index."})

    assert _git(a.repo, "rev-parse", "HEAD") != head and _git(a.repo, "show", "HEAD:change.py") == "value = 3", landed
    assert sorted(a.reviewer.rounds) == ["m1", "m2"]
    if commit_uncertain:
        assert "commit result lost" in landed and carried.is_file()
        assert _git(a.repo, "show", f"{kept}:change.py") == "value = 2"
    elif stage_by_hand:
        assert landed.startswith("OK: committed") and not carried.exists(), landed
        assert _git(a.repo, "for-each-ref", refs) == ""
    else:
        assert landed.startswith("OK: committed"), landed
        assert _git(a.repo, "for-each-ref", "--format=%(refname)", refs) == other
        # The next call stages fresh work, then exits without a commit.
        (a.repo / "change.py").write_text("value = 7\n", encoding="utf-8")
        _stage_own(a.ctx, ["change.py"], {}, [], exact=False)
        later = _settle_own_staging(a.ctx, retain=False)
        assert kept not in later and other in later, later
    (a.repo / "change.py").write_text("value = 4\n", encoding="utf-8")
    _git(a.repo, "add", "--", "change.py")
    _restarted(a)
    with _parent(a):
        a.git._commit_reviewed(a.ctx, review_reference=reference)
    assert _git(a.repo, "show", ":change.py") == "value = 4"


@pytest.mark.parametrize("collect", ["review_reference", "same call", "carried-file cleanup refused", "attempt write refused"])
def test_a_restarted_worker_returns_a_left_flagged_wave_s_staging_once(author, monkeypatch, collect):
    """#5180: the flag staged the working ``value = 3`` over the hand-staged executable ``value = 2`` beside a hand-staged
    neighbour, and the author left the wave; then the worker restarts. The new worker's $0 collection returns that exact
    entry, blob and mode, from the task's drive, and leaves the neighbour as staged. The author then stages the working
    file by hand again, and the next worker's read of the same reference changes nothing: the first collection spent
    the right to return it."""
    a = author
    (a.repo / "notes.md").write_text("new doc\n", encoding="utf-8")
    _git(a.repo, "add", "--", "notes.md")
    (a.repo / "change.py").write_bytes(b"value = 2\n")  # pin the executable entry's blob ID across platforms
    _git(a.repo, "add", "--chmod=+x", "--", "change.py")  # the hand-staged executable ``value = 2``
    (a.repo / "change.py").write_text("value = 3\n", encoding="utf-8")
    hand = _git(a.repo, "ls-files", "-s")
    outcome = {}
    thread = _commit(a, outcome, paths=("change.py", "notes.md"), stage_working_files=True)
    assert a.reviewer.sent["m1"].wait(60) and a.reviewer.preparing_m2.wait(60)
    write_owner_message(a.data, "Checking the file after the review.", TASK)
    _join(thread)
    reference = _reference(outcome["result"])
    assert "that staging stays for this wave's free rejoin" in outcome["result"], outcome["result"]
    left = _git(a.repo, "ls-files", "-s")
    assert _git(a.repo, "show", ":change.py") == "value = 3", left
    assert "100755 85ff5e81d7a1adb4de252446bfabeaa1211d2718 0\tchange.py" in hand, hand  # ``value = 2``, executable
    # C's mode is Git's (``core.fileMode``): never asserted here. Before the flag replaced B, Git kept it under a ref.
    kept = _git(a.repo, "for-each-ref", "--format=%(refname)", "refs/ouroboros/kept-staging/")
    assert kept and "100755 blob 85ff5e81d7a1adb4de252446bfabeaa1211d2718\tchange.py" in _git(
        a.repo, "ls-tree", "-r", kept), kept
    a.reviewer.release()
    until(lambda: _notices(a))
    _read_mail(a)
    _restarted(a)
    from ouroboros.tools.git_plumbing import _carried_file

    old_record = _carried_file(a.ctx)[0]
    old_unlink = pathlib.Path.unlink
    if collect == "attempt write refused":
        from ouroboros import review_state

        save_state = review_state._save_state_unlocked
        with monkeypatch.context() as m:
            def refuse_claim(root, state, **kwargs):
                if any(row.staging_handback_consumed for row in state.attempts):
                    raise PermissionError("attempt temporarily unwritable")
                return save_state(root, state, **kwargs)
            m.setattr(review_state, "_save_state_unlocked", refuse_claim)
            with _parent(a):
                blocked = a.git._commit_reviewed(a.ctx, review_reference=reference)
        assert "attempt temporarily unwritable" in blocked and "Review outcome returned" not in blocked
        assert old_record.is_file() and _git(a.repo, "ls-files", "-s") == left
    if collect == "carried-file cleanup refused":
        def unlink(path, *args, **kwargs):
            if path == old_record:
                raise PermissionError("carried staging cleanup refused")
            return old_unlink(path, *args, **kwargs)
        monkeypatch.setattr(pathlib.Path, "unlink", unlink)
    if collect == "same call":
        collected = {}
        _join(_commit(a, collected, paths=("change.py", "notes.md")))
        text = collected["result"]
    else:
        with _parent(a):
            text = a.git._commit_reviewed(a.ctx, review_reference=reference)

    assert text.startswith("Review outcome returned before commit."), text
    if collect == "carried-file cleanup refused":
        assert old_record.is_file() and "carried staging cleanup refused" in text
        monkeypatch.setattr(pathlib.Path, "unlink", old_unlink)
    else:
        assert "GIT_WARNING" not in text
    assert "this handback returns the staging this task's earlier wave left for change.py" in text, text
    assert _git(a.repo, "ls-files", "-s") == hand and sorted(a.reviewer.rounds) == ["m1", "m2"], text
    assert _git(a.repo, "for-each-ref", "refs/ouroboros/kept-staging/") == "", "returned: its ref goes"
    assert (a.repo / "change.py").read_text(encoding="utf-8") == "value = 3\n"
    _git(a.repo, "add", "--", "change.py")  # a later hand stages the working file again: the bytes the wave left
    assert _git(a.repo, "ls-files", "-s") == left
    _restarted(a)
    with _parent(a):
        again = a.git._commit_reviewed(a.ctx, review_reference=reference)

    assert again.startswith("Review outcome returned before commit.") and "GIT_WARNING" not in again, again
    assert "returns the staging" not in again and _git(a.repo, "ls-files", "-s") == left, again
    assert sorted(a.reviewer.rounds) == ["m1", "m2"]


def test_a_held_refusal_records_no_exhaustion_or_replay_and_the_review_only_cycle_refuses_alike(author, monkeypatch):
    """The task's review allowance is spent and the author starts a new intent over the hand-staged ``value = 2`` while the
    file holds ``value = 3``: the call stops at $0. It reads no cycle ceiling, so neither an exhaustion nor a free replay is
    recorded for a review nothing bought; the review-only operator cycle refuses the same way, and nothing is staged."""
    from ouroboros.tools import git as git_mod

    a = author
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "1")
    exhausted = []
    monkeypatch.setattr(git_mod, "emit_review_cycles_exhausted", lambda *_a, **_k: exhausted.append(_a))
    a.reviewer.release()
    outcome = {}
    _join(_commit(a, outcome))
    assert outcome["result"].startswith("Review outcome returned before commit."), outcome["result"]
    assert git_mod.check_review_cycles_ceiling(a.ctx, root_task_id=git_mod.resolve_root_task_id(a.ctx)) is not None
    _hand_staged_newer_file(a)
    refused = {}
    events = a.ctx.drive_logs() / "events.jsonl"
    before = events.read_text(encoding="utf-8") if events.exists() else ""

    _join(_commit(a, refused, message="Separate new change"))
    with _parent(a):
        review_only = a.git._run_non_committing_review_cycle(a.ctx, "Separate new look", paths=["change.py"], goal="Look only")

    assert "GIT_UNSTAGED_WORKTREE_EDITS_BLOCKED" in refused["result"] and exhausted == [], refused
    assert "GIT_UNSTAGED_WORKTREE_EDITS_BLOCKED" in str(review_only.get("message") if isinstance(review_only, dict) else review_only)
    assert "review_cycles_exhausted" not in events.read_text(encoding="utf-8")[len(before):]
    assert "commit_review_free_replay" not in events.read_text(encoding="utf-8")[len(before):]
    assert sorted(a.reviewer.rounds) == ["m1", "m2"] and _git(a.repo, "show", ":change.py") == "value = 2"
    assert (a.repo / "change.py").read_text(encoding="utf-8") == "value = 3\n"


def _tests_ran(ctx, *_args, **_kwargs):
    """The hermetic tests runner's seam, as ``commit_admission.run_tests_preflight_with_proof`` reads it: every lane
    passed and the proof covers the checkout as it is now."""
    from ouroboros import commit_admission
    from ouroboros.preflight_receipts import canonical_data_root

    ctx._preflight_test_proof = commit_admission.capture_preflight_test_subject(ctx.repo_dir, data_root=canonical_data_root(ctx))
    ctx._preflight_tests_passed = True


def _record(a, reference):
    from ouroboros import review_ledger

    return review_ledger.load_record(review_ledger.ledger_root(a.ctx), reference["review_record_id"])


def test_a_held_collection_keeps_the_paid_wave_s_own_tests_fact(author, monkeypatch):
    """The paid wave ran its tests on the bytes it reviewed; the author then wrote a newer file, and the same unchanged call
    collects the wave at $0 without testing those unreviewed edits. The record keeps the wave's own tests fact: this
    call's fact, read against the working files of now, is NOT_RUN and overwrites nothing. A later collection that does
    run the tests still records what it ran."""
    a = author
    monkeypatch.setattr(a.git, "_run_review_preflight_tests", _tests_ran)
    settled, reference = _closed_uncollected_wave(a)
    from ouroboros.tools import commit_gate

    record = _record(a, reference)
    passed = {"policy": "run", "result": "passed", "proof": "candidate_bound",
              "tested": record["preflight_execution"]["tested"]}
    assert record["tests"] == passed
    (a.repo / "change.py").write_text("value = 3\n", encoding="utf-8")
    outcome = {}
    _join(_commit(a, outcome))

    assert outcome["result"].startswith("Review outcome returned before commit."), outcome["result"]
    assert commit_gate._review_tests_facts(a.ctx, True)["policy"] == "NOT_RUN", "the newer file is not the tested checkout"
    assert _record(a, reference)["tests"] == passed
    assert sorted(a.reviewer.rounds) == ["m1", "m2"]


def test_a_collection_that_runs_the_tests_records_them(author, monkeypatch):
    """A wave sent with ``skip_tests`` records no tests fact; the same commit intent, collected again at $0 with its tests
    on, runs its tests gate (nothing is held), so the record then says that this checkout's tests passed."""
    a = author
    monkeypatch.setattr(a.git, "_run_review_preflight_tests", _tests_ran)
    a.reviewer.release()
    outcome = {}
    _join(_commit(a, outcome, skip_tests=True))
    reference = _reference(outcome["result"])
    assert _record(a, reference)["tests"] == {"policy": "NOT_RUN", "result": "unknown"}
    collected = {}
    _join(_commit(a, collected))

    assert collected["result"].startswith("Review outcome returned before commit."), collected["result"]
    record = _record(a, reference)
    tests = record["tests"]
    assert tests == {"policy": "run", "result": "passed", "proof": "candidate_bound", "tested": {
        **a.ctx._preflight_test_proof.tested_checkout, "worktree_vs_subject": "same_git_inputs"}}
    assert record["preflight_execution"]["status"] == "not_run"  # the original seat still saw the skip
    for reply in (outcome, collected):
        lead, data = reply["result"].split("\n", 1)
        assert "skip_tests" in lead
        assert json.loads(data)["tests_exhibit"]["author_request"]["skip_tests"] is True
    assert sorted(a.reviewer.rounds) == ["m1", "m2"]


def test_the_exact_collection_returns_a_closed_wave_s_index_to_head_and_keeps_the_newer_file(author):
    """The same unchanged call collects the closed wave at $0 from its staged ``value = 2`` while the file already
    holds ``value = 3``: the index returns to HEAD, HEAD and the file stay, and no reviewer is bought."""
    a = author
    head = _git(a.repo, "rev-parse", "HEAD")
    settled, _reference = _closed_uncollected_wave(a)
    (a.repo / "change.py").write_text("value = 3\n", encoding="utf-8")
    outcome = {}

    _join(_commit(a, outcome))

    assert outcome["result"].startswith("Review outcome returned before commit."), outcome["result"]
    reference = json.loads(outcome["result"].split("\n", 1)[1])["review_reference"]
    assert reference["review_record_id"] == settled.review_record_id and sorted(a.reviewer.rounds) == ["m1", "m2"]
    _collected_at_zero(a, reference, settled)
    assert _git(a.repo, "diff", "--cached", "--name-only") == "" and _git(a.repo, "rev-parse", "HEAD") == head
    assert (a.repo / "change.py").read_text(encoding="utf-8") == "value = 3\n" and a.ctx._own_staging_tail is None


@pytest.mark.parametrize("legacy", [False, True], ids=["current-binding", "legacy-binding"])
def test_the_public_reference_collects_a_closed_wave_at_zero_and_a_refused_reference_undoes_nothing(author, monkeypatch, legacy):
    """``commit_reviewed(review_reference=...)`` over a closed wave whose ``value = 2`` is staged while the file holds
    ``value = 3``. A reference refused after it named the wave's record (an unknown seat to continue) undoes nothing and
    spends nothing; the plain reference then collects at $0 and returns only that wave's staging to HEAD."""
    a = author
    head = _git(a.repo, "rev-parse", "HEAD")
    with monkeypatch.context() as original:
        if legacy:
            from ouroboros.tools import review_subject

            _git(a.repo, "config", "core.abbrev", "7")
            _git(a.repo, "config", "diff.mnemonicPrefix", "false")
            original.setattr(review_subject, "_GATE_PATCH_FLAGS", ())
        settled, reference = _closed_uncollected_wave(a)
    if legacy:
        _git(a.repo, "config", "core.abbrev", "13")
        _git(a.repo, "config", "diff.mnemonicPrefix", "true")
        assert a.git._fingerprint_staged_diff(a.repo)["fingerprint"] != settled.pre_review_fingerprint
        reviewed_tree = _git(a.repo, "write-tree")
        reviewed_bytes = subprocess.check_output(
            ["git", "cat-file", "blob", f"{reviewed_tree}:change.py"], cwd=a.repo)
    path = a.repo / "change.py"
    path.write_text("value = 3\n", encoding="utf-8")

    if legacy:
        newer_bytes = path.read_bytes()
        lock = a.git._acquire_git_lock

        def drift_under_lock(*args, **kwargs):
            acquired = lock(*args, **kwargs)
            _git(a.repo, "add", "change.py")  # this index change arrives after the first proof
            return acquired

        with monkeypatch.context() as changed, _parent(a):
            changed.setattr(a.git, "_acquire_git_lock", drift_under_lock)
            drifted = a.git._commit_reviewed(a.ctx, review_reference=reference)
        assert "REVIEW_BINDING_BLOCKED" in drifted and _git(a.repo, "show", ":change.py") == "value = 3", drifted
        path.write_bytes(reviewed_bytes)
        _git(a.repo, "add", "change.py")
        path.write_bytes(newer_bytes)
        assert _git(a.repo, "write-tree") == reviewed_tree

    with _parent(a):
        refused = a.git._commit_reviewed(a.ctx, review_reference=reference,
                                         continue_seats=[{"seat_id": "absent", "operation_id": "absent"}])
    assert "unknown_seat" in refused or "has no seat absent" in refused, refused
    assert _git(a.repo, "show", ":change.py") == "value = 2" and sorted(a.reviewer.rounds) == ["m1", "m2"]
    assert a.ctx._own_staging_tail is not None and a.ctx._own_staging_tail.record_id == settled.review_record_id
    with _parent(a):
        collected = a.git._commit_reviewed(a.ctx, review_reference=reference)

    assert collected.startswith("Review outcome returned before commit."), collected
    assert "GIT_WARNING" not in collected and sorted(a.reviewer.rounds) == ["m1", "m2"], collected
    assert _git(a.repo, "diff", "--cached", "--name-only") == "" and _git(a.repo, "rev-parse", "HEAD") == head
    assert (a.repo / "change.py").read_text(encoding="utf-8") == "value = 3\n" and a.ctx._own_staging_tail is None


def test_a_shown_collection_git_refused_leaves_no_right_to_clear_the_index_later(author, monkeypatch):
    """Git refuses the collection's undo: the outcome still returns with one warning saying what the index holds, and
    the tail is spent, so the next exact reference returns the same outcome at $0 and leaves ``value = 2`` staged."""
    from ouroboros.tools import patch_staging

    a = author
    _settled, reference = _closed_uncollected_wave(a)
    (a.repo / "change.py").write_text("value = 3\n", encoding="utf-8")
    restore = patch_staging.restore_index
    monkeypatch.setattr(patch_staging, "restore_index", lambda *_a: "another Git holds the index")
    with _parent(a):
        refused = a.git._commit_reviewed(a.ctx, review_reference=reference)
    monkeypatch.setattr(patch_staging, "restore_index", restore)

    head, warning = refused.split("\n\n---\n⚠️ GIT_WARNING (reset): ")
    assert head.startswith("Review outcome returned before commit.") and "review_reference" in head, head
    assert warning.startswith("Git refused to undo this call's staging (another Git holds the index); the index still "
                              "holds the staging of change.py; no lock was removed or worked around."), warning
    assert _git(a.repo, "show", ":change.py") == "value = 2" and a.ctx._own_staging_tail is None
    with _parent(a):
        again = a.git._commit_reviewed(a.ctx, review_reference=reference)

    assert again.startswith("Review outcome returned before commit.") and "GIT_WARNING" not in again, again
    assert _git(a.repo, "show", ":change.py") == "value = 2" and sorted(a.reviewer.rounds) == ["m1", "m2"]
    assert (a.repo / "change.py").read_text(encoding="utf-8") == "value = 3\n"


@pytest.mark.parametrize("fail", ["head moved", "index unread"])
def test_a_shown_collection_git_cannot_confirm_still_spends_its_right_once(author, monkeypatch, fail):
    """The same shown collection when HEAD moved under it or the index cannot be read before the undo: the outcome
    returns once with that reason naming the wave's change.py, nothing is undone, the tail is already spent, and the
    next exact reference returns the same outcome at $0 leaving ``value = 2`` staged."""
    from ouroboros.tools import git_plumbing, patch_staging
    a = author
    _settled, reference = _closed_uncollected_wave(a)
    (a.repo / "change.py").write_text("value = 3\n", encoding="utf-8")
    undo, calls = a.git._unstage_candidate, []

    def unconfirmed(*_args):
        raise RuntimeError("the index is unreadable")

    def first_undo_unconfirmed(ctx, **kwargs):
        with monkeypatch.context() as m:
            if not calls:
                m.setattr(*((git_plumbing, "_head_identity", lambda _repo: "a later commit") if fail == "head moved"
                            else (patch_staging, "index_entries", unconfirmed)))
            calls.append(fail)
            return undo(ctx, **kwargs)

    monkeypatch.setattr(a.git, "_unstage_candidate", first_undo_unconfirmed)
    with _parent(a):
        shown = a.git._commit_reviewed(a.ctx, review_reference=reference)
    head, warning = shown.split("\n\n---\n⚠️ GIT_WARNING (reset): ")
    assert head.startswith("Review outcome returned before commit.") and "review_reference" in head, head
    assert warning.startswith(
        "HEAD moved during this call, so the collected review's staging of change.py was left in the index as it is; "
        if fail == "head moved" else "Reading Git before undoing this call's staging failed (the index is "
        "unreadable); what the index holds of change.py is unconfirmed."), warning
    assert _git(a.repo, "show", ":change.py") == "value = 2" and a.ctx._own_staging_tail is None and calls
    with _parent(a):
        again = a.git._commit_reviewed(a.ctx, review_reference=reference)
    assert again.startswith("Review outcome returned before commit.") and "GIT_WARNING" not in again, again
    assert _git(a.repo, "show", ":change.py") == "value = 2" and sorted(a.reviewer.rounds) == ["m1", "m2"]
    assert (a.repo / "change.py").read_text(encoding="utf-8") == "value = 3\n"


@pytest.mark.parametrize("first_paths,collect,moved", [
    (["change.py", "maybe.txt"], {"paths": None}, False),
    (["maybe.txt"], {"paths": None}, False),
    (["maybe.txt"], "reference", False),
    (["change.py", "second.py"], {"paths": ["change.py"]}, False),
    (["change.py", "maybe.txt"], {"paths": None}, True),
    (["change.py", "maybe.txt"], "reference", True),
])
def test_frozen_wave_rejoin_keeps_the_actual_uncertain_candidate(author, monkeypatch, first_paths, collect, moved):
    """The real attribution resolver and frozen-review rejoin compose: collecting the open wave takes
    the composition it retained, an uncertain path included, and the settled handback unstages all of
    it, so the next commit starts from an index holding nothing of that wave.
    Only the reviewer/model, publication and test runner use the fixture's stand-ins.
    """
    from ouroboros.mutation_attribution import capture_mutation_baseline
    from ouroboros.tools.commit_gate import _readers_frozen

    a, outcome = author, {}
    (a.repo / "change.py").write_text("value = 1\n", encoding="utf-8")
    (a.repo / "maybe.txt").write_text("observed copy edit\n", encoding="utf-8")
    capture_mutation_baseline(a.data, TASK, [{
        "surface_type": "system_repo", "host_root": str(a.repo),
        "candidate": {"candidate_id": "recorded-copy"}, "basis": {"kind": "observed"},
    }])
    if moved:  # a real overlapping base move, accepted explicitly by the first call
        (a.repo / "change.py").write_text("value = 99\n", encoding="utf-8")
        _git(a.repo, "add", "change.py")
        _git(a.repo, "commit", "-qm", "advance the candidate")
    for name in {"change.py", "second.py"} & set(first_paths):
        (a.repo / name).write_text("value = 2\n", encoding="utf-8")
    selected, facts, error, _binding = a.git._task_attributed_commit_paths(a.ctx, first_paths)
    assert not error and selected == first_paths and facts["uncertain"] == ["maybe.txt"], error

    def call(key, **kwargs):
        with _parent(a):
            outcome[key] = a.git._commit_reviewed(a.ctx, "Change value", skip_advisory_review=True, **kwargs)

    first = _produce(a, lambda: call("first", paths=selected))
    assert a.reviewer.sent["m1"].wait(60) and a.reviewer.preparing_m2.wait(60)
    assert "review_checkouts" in a.roots["m1"]
    write_owner_message(a.data, "Keep working from the saved review.", TASK)
    _join(first)
    assert "reviewers are still running" in outcome["first"], outcome["first"]
    assert _readers_frozen(a.ctx, [load_state(a.data).attempts[-1]])
    uncertain = "selected with uncertain attribution: maybe.txt"
    assert (uncertain in outcome["first"]) is ("maybe.txt" in first_paths)
    entries, head = _git(a.repo, "ls-files", "-s", "-z"), _git(a.repo, "rev-parse", "HEAD")
    _read_mail(a)
    staged, observations = threading.Event(), []
    real_stage = a.git._stage_candidate_for_review

    def observe_stage(ctx, *args, **kwargs):
        result = real_stage(ctx, *args, **kwargs)
        observations.append(((bool(ctx._review_open_peers), bool(ctx._review_resume_pending)), kwargs["attribution"], result))
        staged.set()
        return result

    monkeypatch.setattr(a.git, "_stage_candidate_for_review", observe_stage)
    reference = json.loads(outcome["first"].split("\n", 1)[1])["review_reference"]
    second = _produce(a, lambda: call("second", **({"review_reference": reference} if collect == "reference"
                                                   else collect)))
    until(lambda: staged.is_set() or not second.is_alive())
    assert staged.is_set(), outcome.get("second")  # refused before staging: the wave is never collected
    route, attribution, (classified, _snapshot, refused) = observations[0]
    assert route == ((False, True) if collect == "reference" else (True, False)), route  # resumed / open-peer rejoin
    assert refused is None and set(classified) == set(first_paths), refused
    assert attribution["uncertain"] == ["maybe.txt"] and _git(a.repo, "ls-files", "-s", "-z") == entries
    a.reviewer.release()
    _join(second)
    assert outcome["second"].startswith("Review outcome returned before commit."), outcome["second"]
    assert (uncertain in outcome["second"]) is ("maybe.txt" in first_paths), outcome["second"]
    assert sorted(a.reviewer.rounds) == ["m1", "m2"], "the same frozen subject is collected without another send"
    assert _git(a.repo, "diff", "--cached", "--name-only") == "", "the handback leaves nothing of the wave staged"
    (a.repo / "other.py").write_text("value = 3\n", encoding="utf-8")
    _read_mail(a)  # the [Review settled] notice, read before the next call as the loop reads it
    _join(_produce(a, lambda: call("next", paths=["other.py"])))
    assert outcome["next"].startswith("Review outcome returned before commit."), outcome["next"]
    assert _git(a.repo, "diff", "--cached", "--name-only") == ""
    assert _git(a.repo, "rev-parse", "HEAD") == head and not a.pushes


@pytest.mark.parametrize("message,paths", [
    ("Release value", ["VERSION"]),  # a distinct intent leaving the staged uncertain carrier unnamed
    ("Release value", ["VERSION", "pyproject.toml"]),  # the same new subject naming it
    ("Change value", ["change.py"]),  # the open wave's own intent, over newer working bytes
])
def test_a_new_subject_beside_an_open_frozen_wave_keeps_its_own_selection(author, message, paths):
    """Only a call that collects an open frozen wave exactly keeps that wave's retained composition. A
    distinct intent, or the same intent over newer bytes, is a new subject under the ordinary rules: a
    staged uncertain carrier it does not name refuses before anything is staged or bought; naming it
    reviews it in a wave of its own."""
    from ouroboros.mutation_attribution import capture_mutation_baseline

    a, outcome, same_intent = author, {}, message == "Change value"
    (a.repo / "change.py").write_text("value = 1\n", encoding="utf-8")  # change.py: this task's own edit below
    carrier = a.repo / "pyproject.toml"
    carrier.write_text('[project]\nname = "ouroboros"\nversion = "1.0.0"\n', encoding="utf-8")
    _git(a.repo, "add", "pyproject.toml")
    _git(a.repo, "commit", "-qm", "carrier")
    carrier.write_text('[project]\nname = "ouroboros"\nversion = "1.0.1"\ndescription = "earlier work"\n',
                       encoding="utf-8")  # changed before the baseline: uncertain in this recorded copy
    capture_mutation_baseline(a.data, TASK, [{
        "surface_type": "system_repo", "host_root": str(a.repo),
        "candidate": {"candidate_id": "recorded-copy"}, "basis": {"kind": "observed"},
    }])
    (a.repo / "change.py").write_text("value = 2\n", encoding="utf-8")
    first = _commit(a, outcome, key="first", paths=["change.py", "pyproject.toml"] if same_intent else ["change.py"])
    assert a.reviewer.sent["m1"].wait(60) and a.reviewer.preparing_m2.wait(60)
    write_owner_message(a.data, "Keep working while the review runs.", TASK)
    _join(first)
    first_attempt = json.loads(outcome["first"].split("\n", 1)[1])["review_reference"]["attempt"]
    _read_mail(a)
    if same_intent:  # the frozen subject stays staged while its working file moves on
        (a.repo / "change.py").write_text("value = 3\n", encoding="utf-8")
    else:  # a release prepared while the old reviewers keep change.py
        _git(a.repo, "restore", "--staged", "change.py")
        _git(a.repo, "add", "pyproject.toml")
        (a.repo / "VERSION").write_text("1.0.1\n", encoding="utf-8")
    head, entries = _git(a.repo, "rev-parse", "HEAD"), _git(a.repo, "ls-files", "-s", "-z")
    rounds = list(a.reviewer.rounds)

    _join(_commit(a, outcome, key="second", message=message, paths=paths))

    open_wave = next(row for row in load_state(a.data).attempts if row.attempt == first_attempt)
    assert (open_wave.status, open_wave.phase) == ("reviewing", "late_wait"), "the open wave keeps its own row"
    if "pyproject.toml" in paths:
        second = json.loads(outcome["second"].split("\n", 1)[1])["review_reference"]
        assert second["attempt"] != first_attempt and len(a.reviewer.rounds) > len(rounds), outcome["second"]
        assert "selected with uncertain attribution: pyproject.toml" in outcome["second"]
    else:
        expected = ("REVIEW_SELECTION_CHANGED_BLOCKED" if same_intent else "GIT_INDEX_OUTSIDE_SELECTION_BLOCKED")
        assert expected in outcome["second"] and "pyproject.toml" in outcome["second"], outcome["second"]
        assert a.reviewer.rounds == rounds and _git(a.repo, "ls-files", "-s", "-z") == entries
    assert _git(a.repo, "rev-parse", "HEAD") == head and not a.pushes


def _commit_count(a):
    return int(_git(a.repo, "rev-list", "--count", "HEAD"))


def test_silence_keeps_one_receptive_wait_and_returns_the_settled_outcome(author):
    a, outcome = author, {}
    thread = _commit(a, outcome)
    assert a.reviewer.sent["m1"].wait(60) and a.reviewer.preparing_m2.wait(60)
    time.sleep(0.4)  # several drain slices with no addressed message
    assert thread.is_alive(), "a quiet wait never ends the author's call by itself"
    a.reviewer.release()
    _join(thread)
    assert outcome["result"].startswith("Review outcome returned before commit."), outcome["result"]
    assert not _notices(a) and a.ctx._left_review_wait is None
    assert sorted(a.reviewer.rounds) == ["m1", "m2"]


def test_a_synchronous_caller_keeps_its_wait_and_the_mail_stays_unread(author):
    a, outcome = author, {}
    a.ctx.owner_wait_callback = None  # no continuation owner: a script's synchronous compatibility
    thread = _commit(a, outcome)
    assert a.reviewer.sent["m1"].wait(60) and a.roots["m1"] == str(a.repo), "a synchronous wave keeps the live read"
    write_owner_message(a.data, "Status?", TASK)
    time.sleep(0.4)
    assert thread.is_alive()
    a.reviewer.release()
    _join(thread)
    assert outcome["result"].startswith("Review outcome returned before commit."), outcome["result"]
    assert [entry["text"] for entry in drain_owner_entries(a.data, TASK, set(), 1)] == ["Status?"]
    assert _commit_count(a) == 1, "the outcome still returns before any Git effect"


@pytest.mark.parametrize("mode", ["pro", "cyber_pro"])
def test_the_outcome_returns_while_the_author_hears_mail_in_every_access(author, monkeypatch, mode):
    from ouroboros import config

    config.reset_runtime_mode_baseline_for_tests()
    config.initialize_runtime_mode_baseline(mode)
    monkeypatch.setenv("OUROBOROS_REVIEW_ENFORCEMENT", "blocking")  # retired: read by nothing
    a, outcome = author, {}
    thread = _commit(a, outcome)
    assert a.reviewer.sent["m1"].wait(60) and a.reviewer.preparing_m2.wait(60)
    write_owner_message(a.data, "A question while you wait.", TASK)
    _join(thread)
    result = outcome["result"]
    assert _commit_count(a) == 1 and not a.pushes, result
    assert result.startswith("Review outcome returned before commit"), result
    # The returned outcome: the notice only while this task runs, the record always, collection by this task or its
    # recorded Continue successor (``review_collection.resolve_reference``).
    for fact in ("while this task runs", "stays in its record", "recorded Continue successor"):
        assert fact in result, (fact, result)
    reference = json.loads(result.split("\n", 1)[1])["review_reference"]
    _read_mail(a)
    final = {}
    _join(_commit(a, final, review_reference=reference, author_disposition={
        "disposition": "deferred", "rationale": "Proceeding now; the open review stays collectible."}))
    if mode == "cyber_pro":  # an explicit continuation may commit now; the left review stays collectible
        assert _commit_count(a) == 2, final
    else:  # outside Cyber Pro the decision waits for feedback it has received
        assert "needs received feedback" in final["result"] and _commit_count(a) == 1, final
    a.reviewer.release()
    assert until(lambda: _notices(a))
    time.sleep(0.3)
    assert _commit_count(a) == (2 if mode == "cyber_pro" else 1), "a settling review never commits by itself"
    assert sorted(a.reviewer.rounds) == ["m1", "m2"]


def test_pause_is_not_mail_it_refuses_the_unsent_seat_mail_does_not(author):
    """Pause detaches the author AND refuses the unsent seat at its first handoff; an addressed
    message refuses nothing (``test_mail_latches_no_launch_refusal``). Needs the agent's task binding
    (``task_lifecycle_bound``): without it the review scope is a non-task operation Pause cannot see."""
    from ouroboros import owner_pause

    a, outcome = author, {}
    thread = _commit(a, outcome)
    assert a.reviewer.sent["m1"].wait(60) and a.reviewer.preparing_m2.wait(60)
    owner_pause.install_fence(a.data, TASK, request_id="pause-is-not-mail")
    try:
        _join(thread)
        assert "An addressed message" not in outcome["result"], outcome["result"]
        row = [r for r in a.ctx._review_detached_operations if r["slot_id"] == "second"][-1]
        assert row["reason"] == "owner_pause"
        a.reviewer.launch_m2.set()
        a.reviewer.gates["m1"].set()
        time.sleep(0.8)
        assert not a.reviewer.sent["m2"].is_set(), "Pause refuses the unsent seat at its handoff"
        assert not _notices(a) and a.ctx._left_review_wait is None, "Pause sends no settlement wake"
    finally:
        owner_pause.release_fence(a.data, TASK, reason="owner_resume")
    assert _commit_count(a) == 1


def test_mail_latches_no_launch_refusal(author):
    from ouroboros.review_custody import _ACTIVE, _ACTIVE_LOCK

    a, outcome = author, {}
    thread = _commit(a, outcome)
    assert a.reviewer.sent["m1"].wait(60) and a.reviewer.preparing_m2.wait(60)
    write_owner_message(a.data, "Status?", TASK)
    _join(thread)
    row = [r for r in a.ctx._review_detached_operations if r["slot_id"] == "second"][-1]
    assert row["reason"] == review_pause.ADDRESSED_EVENT
    with _ACTIVE_LOCK:
        entry = _ACTIVE[row["attempt_key"]]
    assert not entry.pause_before_launch and entry.author_left_for == review_pause.ADDRESSED_EVENT
    a.reviewer.launch_m2.set()
    assert a.reviewer.sent["m2"].wait(60), "the unsent seat launches after its author left for mail"


def test_an_unfrozen_subject_keeps_the_synchronous_wait_and_says_so(author, monkeypatch):
    from ouroboros.tools import review_subject

    def unavailable(*_a, **_k):
        raise review_subject.StagedDiffUnavailable("checkout could not be created")
    monkeypatch.setattr(review_subject, "isolated_checkout", unavailable)
    a, outcome = author, {}
    thread = _commit(a, outcome)
    assert a.reviewer.sent["m1"].wait(60) and a.roots["m1"] == str(a.repo)
    write_owner_message(a.data, "Status?", TASK)
    time.sleep(0.4)
    assert thread.is_alive(), "a wave over unfrozen bytes is never left by its author"
    a.reviewer.release()
    _join(thread)
    assert "receptive_wait_unavailable" in json.dumps(load_state(a.data).attempts[-1].degraded_reasons)
    assert _commit_count(a) == 1


@posix_git
@pytest.mark.parametrize("ending", ENDINGS)
def test_a_shared_copy_ended_while_it_is_written_reviews_nothing_and_the_same_commit_reviews_the_copy(
        author, monkeypatch, slow_git, ending):  # noqa: F811
    """#5070: the ended wave does not fall back to the author's own folder, its copy does not hold the next one, and the
    attempt says whether the work was stopped or its time was over. The author is an ordinary pooled worker."""
    from ouroboros.tools import shell_process

    a, ended, outcome, stopped = author, [], {}, ENDINGS[ending][1] == "stopped"
    slow_git.mode("waiting")

    def commit():
        with running(a.ctx, a.data, TASK) as waiter:
            slow_git.once_writing(lambda: end_the_work(ending, waiter, monkeypatch))
            try:
                ended.append(a.git._commit_reviewed(a.ctx, "Change value", paths=["change.py"], skip_advisory_review=True))
            except shell_process.CommandStopped as exc:
                ended.append(exc)
    first = _produce(a, commit)
    until(lambda: not first.is_alive() or a.reviewer.sent["m1"].is_set())
    assert not a.reviewer.sent["m1"].is_set() and a.roots == {}, a.roots
    _join(first)
    assert _commit_count(a) == 1
    row = load_state(a.data).attempts[-1]
    reason = "owner_stopped" if stopped else "deadline_reserve"  # nobody pressed Stop when the time was over
    assert (row.status, row.block_reason, row.late_result_pending) == ("blocked", reason, False)
    if stopped:
        assert isinstance(ended[0], shell_process.CommandStopped), ended
    else:
        from ouroboros.review_copy_write import TIME_WORDS

        said = TIME_WORDS[ENDINGS[ending][0]]
        assert "REVIEW_STOPPED" in ended[0] and said in ended[0] and said in row.block_details, ended
    assert last_turn_asked(a.data, TASK) is (ending in LETTERS)
    forget(a.data, a.ctx)
    slow_git.mode("plain")
    second = _commit(a, outcome)
    until(lambda: not second.is_alive() or a.reviewer.sent["m1"].is_set())
    assert a.reviewer.sent["m1"].is_set() and "review_checkouts" in a.roots["m1"], outcome
    a.reviewer.release()
    _join(second)
    assert "Review outcome returned before commit" in outcome["result"], outcome["result"][:400]


def _native_pool(monkeypatch):
    from tests.review_pool_rosters import pool_roster, pool_seat, set_review_pool

    set_review_pool(monkeypatch, pool_roster(pool_seat("first", "test/m1", delivery="native"),
                                             pool_seat("second", "test/m2", delivery="native")))


@posix_git
@pytest.mark.parametrize("ending", ["stop", "deadline"])
def test_a_preflight_ended_while_its_copy_is_written_ends_the_commit_and_no_other_review_is_prepared(
        author, monkeypatch, slow_git, ending):  # noqa: F811
    from ouroboros.tools import review_subject, shell_process

    _native_pool(monkeypatch)
    a, ended, prepared, real = author, [], [], review_subject._materialize_checkout
    monkeypatch.setattr(review_subject, "_materialize_checkout", lambda *args, **options: (
        prepared.append(args[2])) or real(*args, **options))
    slow_git.mode("waiting")

    def commit():
        with running(a.ctx, a.data, TASK, pooled=False) as waiter:
            slow_git.once_writing(lambda: end_the_work(ending, waiter, monkeypatch))
            try:
                ended.append(a.git._commit_reviewed(a.ctx, "Change value", paths=["change.py"], preflight_reviewer="first"))
            except shell_process.CommandStopped as exc:
                ended.append(exc)
    _join(_produce(a, commit))
    assert len(prepared) == 1, "the panel's copy was not begun"
    assert not a.reviewer.sent["m1"].is_set() and a.roots == {} and _commit_count(a) == 1
    row = load_state(a.data).attempts[-1]
    assert (row.status, row.block_reason) == ("blocked", "owner_stopped" if ending == "stop" else "deadline_reserve")
    assert isinstance(ended[0], shell_process.CommandStopped) if ending == "stop" else "REVIEW_STOPPED" in ended[0], ended
    assert a.ctx._review_reconcile_only is False


@pytest.mark.parametrize("ending", ["stop", "deadline", "wrap_up", "intent", "restart", "reserve",
                                    "late_intent", "late_restart", "late_reserve", pytest.param(None, id="seat-only")])
def test_an_unsent_private_preflight_ends_the_panel_only_if_the_task_itself_stopped(author, monkeypatch, ending):
    """At the boundary after a private copy refusal, the seat's own clock is independent of the task's."""
    from datetime import datetime, timedelta, timezone

    from ouroboros import config, delegate_recovery
    from ouroboros.tools import commit_gate, review_subject
    from tests._task_controls import ask_to_stop

    _native_pool(monkeypatch)
    a, looks, result, prepared = author, [], [], []
    a.reviewer.release()
    materialize = review_subject._materialize_checkout
    monkeypatch.setattr(review_subject, "_materialize_checkout", lambda *args, **options: (
        prepared.append(args[2])) or materialize(*args, **options))

    def commit():
        with running(a.ctx, a.data, TASK, pooled=False) as waiter:
            def interrupt(ctx, cause):
                if cause == "intent":  # the supervisor is still settling descendants: no last-turn letter yet
                    ask_to_stop(waiter.canonical_root, TASK, wrap_up=True)
                elif cause == "restart":  # a returning task has no individual Stop
                    monkeypatch.setattr(delegate_recovery, "owner_restart_in_progress", lambda root: root == waiter.canonical_root)
                elif cause == "reserve":
                    monkeypatch.setattr(config, "get_finalization_grace_sec", lambda: 7200)
                    ctx.task_metadata = {**(ctx.task_metadata or {}),
                                         "deadline_at": (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()}
                else:
                    end_the_work(cause, waiter, monkeypatch)

            def unsent(ctx, reviewer, **kwargs):
                looks.append(reviewer)
                if ending and ending.startswith("late_"):
                    # The task still has time at the look's return. Its controls change during revalidation.
                    fingerprint = a.git._fingerprint_staged_diff

                    def recheck(repo):
                        value = fingerprint(repo)
                        monkeypatch.setattr(a.git, "_fingerprint_staged_diff", fingerprint)
                        interrupt(ctx, ending.removeprefix("late_"))
                        return value

                    monkeypatch.setattr(a.git, "_fingerprint_staged_diff", recheck)
                elif ending:
                    interrupt(ctx, ending)
                return {"status": "not_performed", "record_id": "", "reason": "not_dispatched", "reviewer": reviewer}

            monkeypatch.setattr(commit_gate, "run_commit_preflight", unsent)
            result.append(a.git._commit_reviewed(a.ctx, "Change value", paths=["change.py"], preflight_reviewer="first"))

    _join(_produce(a, commit))
    assert looks == ["first"] and _commit_count(a) == 1
    if ending:
        row = load_state(a.data).attempts[-1]
        assert not prepared, "the panel must not even start to populate a checkout"
        reason = "deadline_reserve" if ending in ("deadline", "reserve", "late_reserve") else "owner_stopped"
        assert (row.status, row.block_reason) == ("blocked", reason)
        assert not a.roots and "REVIEW_STOPPED" in result[0]
        assert last_turn_asked(a.data, TASK) is (ending == "wrap_up")
    else:
        assert prepared and a.reviewer.sent["m1"].is_set() and "Review outcome returned before commit" in result[0]


@posix_git
@pytest.mark.parametrize("ending", ["stop", "deadline"])
def test_review_change_ended_while_the_shared_copy_is_written_asks_nobody_and_the_same_call_is_reviewed(
        author, monkeypatch, slow_git, ending):  # noqa: F811
    from ouroboros.tools.registry import ToolRegistry

    _native_pool(monkeypatch)
    a, answers = author, []
    tools = ToolRegistry(repo_dir=a.repo, drive_root=a.data)
    tools._ctx = a.ctx
    _git(a.repo, "add", "change.py")

    def ask(end=lambda _waiter: None):
        with running(a.ctx, a.data, TASK) as waiter:
            end(waiter)
            answers.append(tools.execute("review_change", {"root": "system_repo", "subject": "index",
                                                           "goal": "Raise the value.", "scope": "change.py only"}))
    slow_git.mode("waiting")
    first = _produce(a, lambda: ask(lambda waiter: slow_git.once_writing(lambda: end_the_work(ending, waiter, monkeypatch))))
    until(lambda: not first.is_alive() or a.reviewer.sent["m1"].is_set())
    assert not a.reviewer.sent["m1"].is_set() and a.roots == {}, a.roots  # no copy, and not the author's folder either
    _join(first)
    said = "Stop now ended" if ending == "stop" else (
        "the task deadline expired while the reviewed copy was being written; nothing was sent")
    assert said in answers[0] and "live index" not in answers[0], answers
    assert load_state(a.data).attempts == [], "no attempt was opened, so none stays open"
    forget(a.data, a.ctx)
    slow_git.mode("plain")
    second = _produce(a, ask)
    until(lambda: not second.is_alive() or a.reviewer.sent["m1"].is_set())
    assert a.reviewer.sent["m1"].is_set() and "review_checkouts" in a.roots["m1"], answers
    a.reviewer.release()
    _join(second)
    assert '"state": "settled"' in answers[1] and sorted(a.reviewer.rounds) == ["m1", "m2"], answers[1][:400]


def _add_times_out(monkeypatch, calls, *, timeout=True):
    """#2602 fault injection (not the historical cause): the real ``worktree add`` runs, Git's
    ``locked``=initializing is restored as a killed add leaves it, and the call ends in TimeoutExpired;
    or (``timeout=False``) Git refuses the add outright, a confirmed end."""
    from ouroboros import work_domain

    real = work_domain.run

    def run(cmd, **kwargs):
        words = [str(word) for word in cmd]
        calls.append(words[1:3])
        if words[1:3] == ["worktree", "add"] and not timeout:
            return subprocess.CompletedProcess(words, 128, b"", b"fatal: invalid reference")
        if words[1:3] == ["worktree", "add"]:
            real(cmd, **kwargs)
            common = pathlib.Path(_git(kwargs["cwd"], "rev-parse", "--path-format=absolute", "--git-common-dir"))
            for registration in (common / "worktrees").iterdir():
                (registration / "locked").write_text("initializing", encoding="utf-8")
            raise subprocess.TimeoutExpired(words, 300)
        return real(cmd, **kwargs)
    monkeypatch.setattr(work_domain, "run", run)


def _left_copies(a):
    checkouts = a.data / "state" / "review_checkouts"
    return ([entry for entry in checkouts.iterdir() if entry.name not in {"seats", "views"}],
            _git(a.repo, "worktree", "list", "--porcelain").count("locked initializing"))


@pytest.mark.parametrize("ends", ["unconfirmed", "refused"])
def test_a_failed_checkout_preparation_reviews_live_once_and_its_rerun_collects_that_wave(author, monkeypatch, ends):
    """The first call is a fresh synchronous wave on the live index, disclosed with the original cause; the same
    unchanged call then collects THAT settled wave at $0. An unconfirmed preparation is left as Git left it, and
    the rerun neither removes nor rebuilds it; a confirmed refusal leaves nothing."""
    from ouroboros.tools import git_review_cycle

    a, calls, outcome, again = author, [], {}, {}
    _add_times_out(monkeypatch, calls, timeout=ends == "unconfirmed")
    a.reviewer.release()
    _join(_commit(a, outcome))
    assert outcome["result"].startswith("Review outcome returned before commit."), outcome["result"]
    settled = load_state(a.data).attempts[-1]
    reason = json.dumps(settled.degraded_reasons)
    assert "receptive_wait_unavailable" in reason and "kept the synchronous wait on the live index" in reason
    assert sorted(a.reviewer.rounds) == ["m1", "m2"] and a.roots["m1"] == str(a.repo), "a fresh synchronous read"
    kept, locked = _left_copies(a)
    if ends == "unconfirmed":
        assert "CheckoutPreparationUnconfirmed" in reason and "TimeoutExpired" in reason, "the original cause is kept"
        assert "Git registration registered, locked (initializing)" in reason and "no reviewer read it" in reason
        assert len(kept) == 1 and (kept[0] / "repo.noindex").is_dir() and locked == 1
        assert ["worktree", "remove"] not in calls, "a preparation that may still run is not removed"
    else:
        assert "invalid reference" in reason and "CheckoutPreparationUnconfirmed" not in reason
        assert kept == [] and locked == 0
    calls.clear()
    real, path = git_review_cycle._receptive_wave, a.repo / "change.py"
    def interleave(*args, **kwargs):
        # The reusable PASS was already selected; transient index drift does not create a new reader or pending row.
        saved = path.read_bytes()
        path.write_bytes(b"value = 99\n")
        _git(a.repo, "add", "change.py")
        try:
            return real(*args, **kwargs)
        finally:
            path.write_bytes(saved)
            _git(a.repo, "add", "change.py")
    with monkeypatch.context() as fault:
        fault.setattr(git_review_cycle, "_receptive_wave", interleave)
        _join(_commit(a, again))
    assert again["result"].startswith("Review outcome returned before commit."), again["result"]
    assert sorted(a.reviewer.rounds) == ["m1", "m2"], "the same call collects its result without another send"
    reference = json.loads(again["result"].split("\n", 1)[1])["review_reference"]
    assert reference["review_record_id"] == settled.review_record_id
    _collected_at_zero(a, reference, settled)
    assert ["worktree", "add"] not in calls and ["worktree", "remove"] not in calls
    if ends == "unconfirmed":  # a collector never touches the left preparation
        assert _left_copies(a)[1] == 1 and (kept[0] / "repo.noindex").is_dir()
    else:  # the collection does not attempt even a confirmed refusal
        assert _left_copies(a) == ([], 0)
    assert _commit_count(a) == 1


def test_an_unconfirmed_checkout_preparation_of_a_frozen_subject_answers_the_tool_call_without_a_model(author, monkeypatch):
    """What the author reads from the real ``review_change`` call: the original cause, what was observed at the
    copy and its registration, that no reviewer read it and what comes next; no model is called, and the
    same call again is refused from the left preparation's own marker without removing or rebuilding it."""
    from ouroboros.tools.registry import ToolRegistry
    from tests.review_pool_rosters import pool_roster, pool_seat, set_review_pool

    a, calls, outcome = author, [], {}
    _add_times_out(monkeypatch, calls)
    set_review_pool(monkeypatch, pool_roster(pool_seat("first", "test/m1", delivery="native"),
                                             pool_seat("second", "test/m2", delivery="native")))
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *_a, **_k: (True, ""))
    a.reviewer.release()
    registry = ToolRegistry(a.repo, a.data)
    registry.set_context(a.ctx)
    args = {"root": "system_repo", "subject": "worktree", "goal": "Raise the value.", "scope": "change.py only"}

    def run(key):
        with _parent(a):
            outcome[key] = registry.execute("review_change", args)
    _join(_produce(a, lambda: run("first")))
    first = outcome["first"]
    assert first.startswith("⚠️ TOOL_ERROR (review_change): isolated checkout could not be created: TimeoutExpired("), first
    assert "its end is not confirmed" in first and "folder present, .git present" in first
    assert "Git registration registered, locked (initializing)" in first and "no reviewer read it" in first
    assert a.reviewer.rounds == []
    calls.clear()
    _join(_produce(a, lambda: run("again")))
    again = outcome["again"]
    assert again.startswith("⚠️ TOOL_ERROR (review_change): isolated checkout was not prepared: an earlier "
                            "preparation at this path is left because its checkout.json records a preparation"), again
    assert "locked (initializing)" in again and a.reviewer.rounds == []
    assert ["worktree", "add"] not in calls and ["worktree", "remove"] not in calls
    kept, locked = _left_copies(a)
    assert len(kept) == 1 and (kept[0] / "repo.noindex").is_dir() and locked == 1
    assert json.loads((kept[0] / "checkout.json").read_bytes())["materializing"] is True


@pytest.mark.parametrize("marker", ["preparing", "unreadable", "finished", "markerless"])
def test_only_a_finished_or_markerless_checkout_isolates_its_wave_from_the_live_index(author, marker):
    """#2602, one state check (``round_checkout_ready``). Wave A leaves its retained checkout by mail; its
    ``checkout.json`` then says ``preparing`` (as written before ``worktree add``), cannot be read, is the finished
    record, or is absent (a checkout made before the marker). A synchronous author's gate reads that checkout in place
    only when it is finished or markerless; beside a left preparation it keeps the live read and raises nothing the
    cycle would disclose as a refused receptive wait. Another intent over other bytes gets its own panel only beside an
    isolated reader; otherwise the overlap guard refuses it and the live index keeps A's subject. The folder and its
    marker stay as they were."""
    from ouroboros.tools.review_subject import StagedDiffUnavailable, gate_reading_checkout, round_checkout_repo

    a, outcome = author, {}
    thread = _commit(a, outcome)
    assert a.reviewer.sent["m1"].wait(60) and a.reviewer.preparing_m2.wait(60)
    write_owner_message(a.data, "Status?", TASK)
    _join(thread)
    _read_mail(a)
    left = load_state(a.data).attempts[-1]
    checkout = round_checkout_repo(a.ctx, left.review_retry_key, TASK)
    record = checkout.parent / "checkout.json"
    assert left.phase == "late_wait" and not json.loads(record.read_text(encoding="utf-8")).get("preparing")
    if marker == "preparing":
        record.write_text(json.dumps({**json.loads(record.read_text(encoding="utf-8")), "preparing": True}),
                          encoding="utf-8")
    elif marker == "unreadable":
        record.write_text("{", encoding="utf-8")
    elif marker == "markerless":
        record.unlink()
    isolated, kept = marker in {"finished", "markerless"}, record.read_bytes() if record.exists() else None
    try:  # a synchronous author's gate read of this round; the cycle discloses a raise as receptive_wait_unavailable
        with gate_reading_checkout(a.ctx, retry_key=left.review_retry_key, receptive=False,
                                   retain=lambda: {"left_wave_reads_it": True}) as frozen:
            gate = ("live index" if frozen is None
                    else "its checkout" if pathlib.Path(frozen.checkout) == checkout else frozen.checkout)
    except StagedDiffUnavailable as exc:
        gate = type(exc).__name__
    (a.repo / "change.py").write_text("value = 5\n", encoding="utf-8")
    other = {}
    _join(_commit(a, other, message="Other intent"))
    result = other["result"]
    overlap = ("own panel" if result.startswith("Review outcome returned before commit.")
               else "refused" if "REVIEWED_ATTEMPT_IN_PROGRESS" in result else result)
    assert (gate, overlap) == (("its checkout", "own panel") if isolated else ("live index", "refused")), result
    if isolated:
        assert [text for _model, _root, text in a.reviewer.reads] == ["value = 5\n"] * 2, "B's panel read B's bytes"
    else:
        assert a.reviewer.rounds == ["m1"] and _git(a.repo, "show", ":change.py") == "value = 2", "nothing restaged"
    assert checkout.is_dir() and (record.read_bytes() if record.exists() else None) == kept
    assert next(row for row in load_state(a.data).attempts if row.attempt == left.attempt).phase == "late_wait"
    assert _commit_count(a) == 1


@pytest.mark.parametrize("legacy_tree", ["pinned", "different", "same_after_fallback"])
def test_overlap_depends_on_the_reserved_read_root_not_a_legacy_checkout(author, monkeypatch, legacy_tree):
    """An old locked copy was not the live reader's root, even if it comes to match the index later."""
    from contextlib import ExitStack

    from ouroboros import review_state
    from ouroboros.tools import commit_gate, git_review_cycle, parallel_review, review_subject

    a = author
    key = a.ctx._current_review_retry_key = "legacy-reader"
    _git(a.repo, "add", "change.py")
    checkout = review_subject.round_checkout_repo(a.ctx, key, TASK)
    checkout.parent.mkdir(parents=True)
    _git(a.repo, "worktree", "add", "--detach", str(checkout), "HEAD")
    if legacy_tree == "pinned":
        tree = _git(a.repo, "write-tree")
        _git(checkout, "read-tree", "--reset", "-u", tree)
    _git(a.repo, "worktree", "lock", "--reason", "keep legacy reader's copy", str(checkout))
    monkeypatch.setattr(a.git, "_review_custody_pending", lambda *_: True)
    reserved = []
    monkeypatch.setattr(a.ctx, "_review_paid_stamp", SimpleNamespace(reserve=lambda: reserved.extend(
        a.ctx._review_reserved_roster["multi_model_review"])), raising=False)
    with ExitStack() as wave:
        subject, note = git_review_cycle._receptive_wave(a.ctx, wave, review_only=True)
        parallel_review._reserve_parallel_review_roster(a.ctx, {"row_plan": {"models": ["m1"],
            "routes": ["api_chat"], "slot_ids": ["fixture"]}}, subject=subject)
    assert bool(subject) == (legacy_tree == "pinned"), note
    assert reserved and reserved[0]["operation_id"]
    if legacy_tree == "same_after_fallback":
        _git(checkout, "read-tree", "--reset", "-u", _git(a.repo, "write-tree"))
    row = review_state.CommitAttemptRecord(task_id=TASK, tool_name="commit_reviewed", status="reviewing",
        review_retry_key=key, triad_raw_results=reserved, ts="2026-01-01T00:00:00+00:00", commit_message="fixture",
        attempt=1, repo_key=review_state.make_repo_key(a.repo), phase="review")
    review_state.save_state(a.data, review_state.AdvisoryReviewState(attempts=[row]))
    [saved] = review_state.load_state(a.data).attempts
    assert commit_gate._readers_frozen(a.ctx, [saved]) == (legacy_tree == "pinned")


@pytest.mark.parametrize("interruption", ["before-checkout", "failed-add", "fallback-parent-unreadable"])
def test_a_transiently_restaged_checkout_is_not_dispatched_under_the_original_binding(author, monkeypatch, interruption):
    from ouroboros.review_cycles import paid_review_pool
    from ouroboros.review_state import AdvisoryReviewState
    from ouroboros.tools import commit_gate, git_review_cycle, review_checkout, review_collection, review_subject
    from ouroboros.tools.review_change_custody import recorded_commit_source

    a, result = author, {}
    real = git_review_cycle._receptive_wave
    path = a.repo / "change.py"

    def restage():
        path.write_bytes(b"value = 42\n")
        _git(a.repo, "add", "change.py")

    def interleave(*args, **kwargs):
        result["bound_tree"] = _git(a.repo, "write-tree")
        original = path.read_bytes()
        if interruption == "before-checkout":
            restage()
        try:
            return real(*args, **kwargs)
        finally:
            path.write_bytes(original)
            _git(a.repo, "add", "change.py")

    a.reviewer.release()
    git_checkout, git_bytes, writes = review_checkout._checkout_git, review_subject._git_bytes, []
    def failing_add(root, args, **kwargs):
        writes.append(args[:2])
        if interruption != "before-checkout" and args[:2] == ["worktree", "add"]:
            if interruption == "failed-add":
                restage()
            return subprocess.CompletedProcess(args, 128, b"", b"test: add refused before materialization")
        return git_checkout(root, args, **kwargs)

    def failing_parent(root, args, **kwargs):
        if interruption == "fallback-parent-unreadable" and writes and args == ["rev-parse", "--verify", "-q", "HEAD^{commit}"]:
            return 128, b"", "fixture: parent lookup unavailable"
        return git_bytes(root, args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(review_checkout, "_checkout_git", failing_add)
        fault.setattr(review_subject, "_git_bytes", failing_parent)
        fault.setattr(git_review_cycle, "_receptive_wave", interleave)
        _join(_commit(a, result))
    assert writes == ([] if interruption == "before-checkout" else [["worktree", "add"]])
    assert "frozen review subject could not be bound to the index" in result["result"], result
    if interruption == "fallback-parent-unreadable":
        assert "fixture: parent lookup unavailable" in result["result"], result
    assert not a.reviewer.rounds and _commit_count(a) == 1
    [row] = load_state(a.data).attempts
    assert row.status == "blocked" and not row.paid and not row.late_result_pending
    assert row.review_record_id and f"review_record_id: {row.review_record_id}" in result["result"].splitlines(), result
    assert "review_reference" not in result["result"]
    receipt = {"review_record_id": row.review_record_id}
    record = _record(a, receipt)
    assert record is not None, receipt
    assert record["state"] == "settled" and record["verdict"]["aggregate"] == "NOT_DISPATCHED" and not record["rows"]
    assert record["dispatch_refusal"]["kind"] == row.block_reason == "review_subject_binding_mismatch"
    assert record["subject"]["tree_sha"] == result["bound_tree"]
    assert row.pre_review_fingerprint and record["fingerprints"]["binding"] == row.pre_review_fingerprint
    assert record["cost"] == {"usd": 0.0, "unknown": False} and paid_review_pool(a.ctx, TASK, "commit_reviewed")[0] == 0
    reference = review_collection.reference_for(record, row)
    with pytest.raises(ValueError, match="missing or no longer has its exact evidence"):
        commit_gate.resolve_commit_review_reference(a.ctx, reference)
    assert recorded_commit_source(a.ctx, reference, AdvisoryReviewState()) is None  # no authority after attempt eviction either
    _join(_commit(a, result, key="retry"))
    assert result["retry"].startswith("Review outcome returned before commit.") and sorted(a.reviewer.rounds) == ["m1", "m2"]
    assert [text for _model, _root, text in a.reviewer.reads] == ["value = 2\n"] * 2
    assert paid_review_pool(a.ctx, TASK, "commit_reviewed")[0] == 1 and _commit_count(a) == 1
    assert _record(a, receipt) == record  # new wave, no rewrite of the refusal


def test_a_late_settlement_after_another_call_touches_only_its_own_attempt(author):
    """Another intent over the same bytes is another candidate: it gets its own panel while the
    left wave still runs; the left wave's late settlement writes only its own attempt and is
    collected by its own exact call, never by the other's."""
    a, outcome = author, {}
    thread = _commit(a, outcome)
    assert a.reviewer.sent["m1"].wait(60) and a.reviewer.preparing_m2.wait(60)
    write_owner_message(a.data, "Status?", TASK)
    _join(thread)
    left = load_state(a.data).attempts[-1]
    _read_mail(a)
    other = {}

    def run_other():
        with _parent(a):
            other["result"] = a.git._commit_reviewed(a.ctx, "Other intent", paths=["change.py"], skip_advisory_review=True)
    worker = _produce(a, run_other)
    _join(worker)
    assert other["result"].startswith("Review outcome returned before commit."), other["result"]
    other_attempt = json.loads(other["result"].split("\n", 1)[1])["review_reference"]["attempt"]
    assert other_attempt != left.attempt
    assert next(row for row in load_state(a.data).attempts if row.attempt == left.attempt).phase == "late_wait"
    a.reviewer.release()
    until(lambda: _notices(a))
    assert not a.ctx._review_custody_lost, "a late worker never writes the later call's custody state"
    _read_mail(a)
    again = {}
    _join(_commit(a, again))
    assert again["result"].startswith("Review outcome returned before commit."), again["result"]
    assert json.loads(again["result"].split("\n", 1)[1])["review_reference"]["review_record_id"] == left.review_record_id
    _collected_at_zero(a, json.loads(again["result"].split("\n", 1)[1])["review_reference"], left)
    collected = next(row for row in load_state(a.data).attempts if row.attempt == left.attempt)
    assert {row["slot_id"] for row in collected.triad_raw_results} >= {"first", "second"}
    assert sorted(a.reviewer.rounds) == ["m1", "m1", "m2", "m2"] and _commit_count(a) == 1


@pytest.mark.parametrize("mode", ["pro", "cyber_pro"])
def test_a_distinct_candidate_gets_its_own_panel_while_the_left_wave_keeps_custody(author, mode):
    """Plan f4: while A's reviewers still run over A's frozen checkout, other bytes B get their own
    paid panel (never A's verdict, never a $0 skip, in Cyber Pro too); A keeps its attempt, custody
    and checkout, and A's exact bytes and intent rejoin A at $0 later."""
    from ouroboros import config

    config.reset_runtime_mode_baseline_for_tests()
    config.initialize_runtime_mode_baseline(mode)
    a, outcome = author, {}
    thread = _commit(a, outcome)
    assert a.reviewer.sent["m1"].wait(60) and a.reviewer.preparing_m2.wait(60)
    write_owner_message(a.data, "Status?", TASK)
    _join(thread)
    a_attempt = load_state(a.data).attempts[-1]
    a_root = a.roots["m1"]
    assert a_attempt.phase == "late_wait" and "review_checkouts" in a_root
    # The author reads the message, edits while A still runs, and asks for a review of B.
    _read_mail(a)
    (a.repo / "change.py").write_text("value = 5\n", encoding="utf-8")
    b = {}
    _join(_commit(a, b))
    assert b["result"].startswith("Review outcome returned before commit."), b["result"]
    b_reference = json.loads(b["result"].split("\n", 1)[1])["review_reference"]
    assert b_reference["attempt"] != a_attempt.attempt, "B is its own attempt, never A's"
    rows = {row.attempt: row for row in load_state(a.data).attempts}
    assert rows[a_attempt.attempt].phase == "late_wait", "A keeps its open custody"
    assert rows[b_reference["attempt"]].pre_review_fingerprint != a_attempt.pre_review_fingerprint
    b_roots = {root for _model, root, _text in a.reviewer.reads}
    assert a_root not in b_roots and pathlib.Path(a_root).is_dir(), "B read its own frozen checkout; A's stays"
    assert [text for _model, _root, text in a.reviewer.reads] == ["value = 5\n"] * 2, "B's panel judged B's bytes"
    assert not a.reviewer.gates["m1"].is_set() and _commit_count(a) == 1, "A was still live throughout"
    # A settles over its own frozen bytes, though the live tree now holds B.
    a.reviewer.release()
    until(lambda: _notices(a))
    assert {text for _model, root, text in a.reviewer.reads if root == a_root} == {"value = 2\n"}
    # A's exact bytes and intent rejoin A at $0, never another purchase.
    rounds = len(a.reviewer.rounds)
    _read_mail(a)
    (a.repo / "change.py").write_text("value = 2\n", encoding="utf-8")
    again = {}
    _join(_commit(a, again))
    assert again["result"].startswith("Review outcome returned before commit."), again["result"]
    assert json.loads(again["result"].split("\n", 1)[1])["review_reference"]["review_record_id"] == a_attempt.review_record_id
    _collected_at_zero(a, json.loads(again["result"].split("\n", 1)[1])["review_reference"], a_attempt)
    assert len(a.reviewer.rounds) == rounds == 4, "the exact A identity was collected, not re-bought"
    assert _commit_count(a) == 1


def _review_change(a, outcome, key="result"):
    from ouroboros.tools.review_change import _handle_review_change

    def run():
        with _parent(a):
            outcome[key] = _handle_review_change(a.ctx, root="system_repo", subject="index",
                                                 goal="Raise the value.", scope="change.py only")
    return _produce(a, run)


def _payload(text):
    return json.loads(text[text.index("\n{") + 1:] if not text.startswith("{") else text)


def test_review_handler_entering_after_timeout_keeps_its_receipt_but_cannot_take_a_new_wait(author, monkeypatch):
    from concurrent.futures import TimeoutError as FutureTimeout
    from ouroboros import loop_tool_execution as tools
    from ouroboros.tools import review_change
    from ouroboros.tools.registry import ToolRegistry

    a, slot = author, {}
    monkeypatch.setenv("MCP_ENABLED", "false")
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *_a, **_k: (True, ""))
    registry = ToolRegistry(a.repo, a.data)
    registry.set_context(a.ctx)
    entered, release = threading.Event(), threading.Event()
    execute = registry.execute_result

    def delayed(*args, **kwargs):
        entered.set()
        assert release.wait(60)
        return execute(*args, **kwargs)

    def timeout(future, _seconds):
        assert entered.wait(60)
        raise FutureTimeout

    def review(ctx, **kwargs):
        if kwargs["subject"] == "index":
            ctx._left_review_wait = current
            return {"state": "pending"}
        return {"review_reference": {"surface": "result"}, "dispatch_refusal": {"kind": "old"}}

    current = {"surface": "change", "retry_key": "new"}
    monkeypatch.setattr(registry, "execute_result", delayed)
    monkeypatch.setattr(tools, "future_result", timeout)
    monkeypatch.setattr(review_change, "run_review_change", review)
    call = {"id": "old", "function": {"name": "review_change", "arguments": '{"subject":"result","answer":"draft"}'}}
    with _parent(a):
        try:
            first = tools._execute_with_timeout(registry, call, a.data / "logs", 120, TASK, slot=slot)
            assert first["wait_ended"] and first["tool_result"].code == "TOOL_TIMEOUT"
            review_change._handle_review_change(a.ctx, subject="index")
            assert a.ctx._left_review_wait is current
        finally:
            release.set()
            late = slot["invocation"]["_worker_future"].result(60)["tool_result"]
        assert late.meta["result_review_refusal"] == {"reason": "old"}
        assert a.ctx._left_review_wait is current


@pytest.mark.parametrize("held_at", ["handler", "settlement", "answered"])
def test_only_an_answered_call_gives_the_turn_its_review_wait(author, monkeypatch, held_at):
    """The caller stops waiting while the handler still runs, or after it returned but before its worker finished. The
    call then ends while its timeout is being recorded. The author never heard of the wait it chose, so the turn keeps
    the one it has. An answered call brings its wait."""
    from concurrent.futures import TimeoutError as FutureTimeout
    from ouroboros import loop_tool_execution as tools
    from ouroboros.review_waiting import take_review_wait
    from ouroboros.tools import review_change
    from ouroboros.tools.registry import ToolRegistry

    a, slot = author, {}
    monkeypatch.setenv("MCP_ENABLED", "false")
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *_a, **_k: (True, ""))
    registry = ToolRegistry(a.repo, a.data)
    registry.set_context(a.ctx)
    reached, release = threading.Event(), threading.Event()
    publish, record = tools._publish_settlement, tools._make_timeout_result

    def hold(step):
        if step == held_at:
            reached.set()
            assert release.wait(60)

    def review(ctx, **_kwargs):
        hold("handler")
        ctx._left_review_wait = chosen
        return {"state": "pending"}

    def settle(*args):
        hold("settlement")
        return publish(*args)

    def timeout(_future, _seconds):
        assert reached.wait(60)
        raise FutureTimeout

    def record_after_the_call_ended(*args, **kwargs):
        release.set()
        slot["invocation"]["_worker_future"].result(60)
        return record(*args, **kwargs)

    chosen = {"surface": "change", "retry_key": "chosen"}
    kept = ({"surface": "change", "retry_key": "kept"}, {"selection": {}}, [{"retry_key": "kept"}])
    take_review_wait(a.ctx, kept)
    monkeypatch.setattr(review_change, "run_review_change", review)
    if held_at != "answered":
        monkeypatch.setattr(tools, "_publish_settlement", settle)
        monkeypatch.setattr(tools, "future_result", timeout)
        monkeypatch.setattr(tools, "_make_timeout_result", record_after_the_call_ended)
    call = {"id": "asked", "function": {"name": "review_change", "arguments": '{"subject":"result","answer":"draft"}'}}
    with _parent(a):
        try:
            row = tools._execute_with_timeout(registry, call, a.data / "logs", 120, TASK, slot=slot)
        finally:
            release.set()
    now = (a.ctx._left_review_wait, a.ctx._review_wait_selection, a.ctx._review_detached_operations)
    if held_at == "answered":
        assert not row.get("wait_ended") and now[0] is chosen and now[1] is not kept[1] and now[2] == []
    else:
        assert row["wait_ended"] and row["tool_result"].code == "TOOL_TIMEOUT"
        assert all(value is same for value, same in zip(now, kept))


@pytest.mark.parametrize("next_tool", ["review_change", "commit_reviewed"])
def test_timed_out_handler_returns_inside_the_next_reservation(author, monkeypatch, next_tool):
    """A's outer wait ends. B reserves the same two seats before A returns its partial panel."""
    from concurrent.futures import TimeoutError as FutureTimeout

    from ouroboros import loop_tool_execution as tools
    from ouroboros.review_ledger import load_record
    from ouroboros.tools import parallel_review
    from ouroboros.tools.registry import ToolRegistry
    from tests._usage_store_testing import ledger_rows

    a, slot, observed = author, {}, {}
    _native_pool(monkeypatch)
    monkeypatch.setenv("MCP_ENABLED", "false")
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *_a, **_k: (True, ""))
    registry = ToolRegistry(a.repo, a.data)
    registry.set_context(a.ctx)
    _git(a.repo, "add", "change.py")

    def invoke(name, args, key):
        call = {"id": key, "function": {"name": name, "arguments": json.dumps(args)}}
        return tools._execute_with_timeout(registry, call, a.data / "logs", 120, TASK, slot=slot if key == "a" else None)

    def timeout(future, _seconds):
        until(lambda: future.done() or a.reviewer.sent["m1"].is_set() and a.reviewer.preparing_m2.is_set())
        assert not future.done(), future.result()
        raise FutureTimeout  # only the outer wait expires, with both real drains still running

    reserve = parallel_review._reserve_parallel_review_roster

    def interleave(ctx, *args, **kwargs):
        reserve(ctx, *args, **kwargs)
        observed["b"] = dict(ctx._review_reserved_operations["multi_model_review"])
        a.reviewer.gates["m1"].set()  # A leaves for its selected answer. Its second seat continues.
        observed["a"] = slot["invocation"]["_worker_future"].result(60)
        observed["left"] = getattr(a.ctx, "_left_review_wait", None)
        observed["roster"] = ctx._review_reserved_operations

    review = {"root": "system_repo", "subject": "index"}
    with _parent(a) as owner:
        owner.tool_context = a.ctx
        a.ctx.model_wait_context = owner
        try:
            with monkeypatch.context() as clock:
                clock.setattr(tools, "future_result", timeout)
                first = invoke("review_change", {**review, "wake_on": {"reviewers": ["first"]}}, "a")
            assert first["wait_ended"] and first["tool_result"].code == "TOOL_TIMEOUT"
            (a.repo / "change.py").write_text("value = 3\n", encoding="utf-8")
            _git(a.repo, "add", "change.py")
            monkeypatch.setattr(parallel_review, "_reserve_parallel_review_roster", interleave)
            second = invoke(next_tool, review if next_tool == "review_change" else {
                "commit_message": "Review B", "paths": ["change.py"], "skip_advisory_review": True}, "b")
            assert observed["left"] is None and observed["roster"] == {"multi_model_review": observed["b"]}
            late = observed["a"]["tool_result"]
            assert late.text.startswith("A selected outcome or wake time was ready"), late.text
            pending = json.JSONDecoder().raw_decode(late.text, late.text.index("\n{") + 1)[0]
            old = late.meta["review_delivery"]["record_id"]
            new = second["tool_result"].meta["review_delivery"]["record_id"]
            assert pending["state"] == "pending" and pending["record_id"] == old != new
            assert a.ctx._left_review_wait is None and not a.ctx._review_detached_operations
            assert not a.reviewer.launch_m2.is_set()
        finally:
            a.reviewer.release()
            if future := slot.get("invocation", {}).get("_worker_future"):
                future.result(60)
        [notice] = until(lambda: _notices(a, "change"))
        assert notice["review_feedback"]["record_id"] == old
    records = [load_record(a.data, key) for key in (old, new)]
    assert all(row["verdict"]["aggregate"] == "PASS" for row in records)
    seats = [{row["seat_id"]: row["operation_id"] for row in record["rows"]} for record in records]
    assert seats[1] == observed["b"] and set(seats[0]) == set(seats[1]) == {"first", "second"}
    assert set(seats[0].values()).isdisjoint(seats[1].values())
    assert sorted((r["review_wave_id"], r["review_slot_id"], r["state"]) for r in ledger_rows(a.data)) == sorted(
        (record["review_wave_id"], seat, "settled") for record in records for seat in ("first", "second"))
    assert sorted(a.reviewer.rounds) == ["m1", "m1", "m2", "m2"] and _commit_count(a) == 1


def test_review_change_hears_mail_and_the_same_unchanged_call_collects_its_wave(author, monkeypatch):
    """The second interactive surface: review_change leaves the same wait on an addressed
    message, its seats keep reading the frozen index while the author restages, one
    change-review notice follows, and the same unchanged call collects the wave at $0."""
    from tests.review_pool_rosters import pool_roster, pool_seat, set_review_pool

    set_review_pool(monkeypatch, pool_roster(pool_seat("first", "test/m1", delivery="native"),
                                             pool_seat("second", "test/m2", delivery="native")))
    a, outcome = author, {}
    _git(a.repo, "add", "change.py")
    thread = _review_change(a, outcome)
    assert a.reviewer.sent["m1"].wait(60) and a.reviewer.preparing_m2.wait(60)
    assert "review_checkouts" in a.roots["m1"], "a receptive review_change reads the frozen index"
    write_owner_message(a.data, "Is the review done?", TASK)
    _join(thread)
    result = outcome["result"]
    assert result.startswith("An addressed message reached you while the reviewers ran"), result
    # The notice reaches a running task only; after its end the record keeps the outcome, a room shows it only where
    # its ownership is proven, and its author collects it by reference (a recorded Continue successor only reads it).
    for fact in ("while this task runs", "stays in its record", "when the room is known", "its recorded Continue successor may read it, sending nothing"):
        assert fact in result, (fact, result)
    first = _payload(result)
    assert first["state"] != "settled", first
    wait = a.ctx._left_review_wait
    assert wait and wait["surface"] == "change" and not wait["done"]
    (a.repo / "change.py").write_text("value = 3\n", encoding="utf-8")
    _git(a.repo, "add", "change.py")
    a.reviewer.release()
    until(lambda: len(a.reviewer.reads) == 2)
    assert {text for _model, _root, text in a.reviewer.reads} == {"value = 2\n"}, a.reviewer.reads
    assert len(until(lambda: _notices(a, "change"))) == 1 and not _notices(a)
    (a.repo / "change.py").write_text("value = 2\n", encoding="utf-8")
    _git(a.repo, "add", "change.py")
    _read_mail(a)
    again = {}
    _join(_review_change(a, again))
    collected = _payload(again["result"])
    assert collected["state"] == "settled" and collected["aggregate"] == "PASS", again["result"]
    assert collected["record_id"] == first["record_id"], "the same wave's record, settled"
    assert sorted(a.reviewer.rounds) == ["m1", "m2"], "no second paid send"
    assert _commit_count(a) == 1


def test_a_wave_collected_by_its_reference_lets_go_of_its_frame_copies_only_once_no_seat_reads(author, monkeypatch, tmp_path):
    """A review that returned pending keeps the project copies of the author's frames: a seat may still read them.
    A collection through the reference that leaves while a seat is still owed takes nothing; the final settlement
    through the reference releases them, from the views the seats' own recorded requests name."""
    from ouroboros.review_frames import freeze_frames_manifest, materialize_frames_session_view
    from ouroboros.tools import review, review_change
    from ouroboros.tools.review_change import _handle_review_change
    from tests.review_pool_rosters import pool_roster, pool_seat, set_review_pool
    from tests.test_commit_review_task_evidence import _frames_manifest

    set_review_pool(monkeypatch, pool_roster(pool_seat("first", "test/m1", delivery="native"),
                                             pool_seat("second", "test/m2", delivery="native")))
    a, outcome = author, {}
    exhibit = freeze_frames_manifest(_frames_manifest(tmp_path / "shots"), data_root=a.data, task_id=TASK)
    (a.repo / ".git" / "info" / "exclude").write_text("/.review-drive/\n", encoding="utf-8")
    inner, run = review._prepare_unified_review, review_change.run_review_change
    # The wave carries the frozen exhibit as an in-process caller hands it (``_frames``, the operator script's way).
    monkeypatch.setattr(review_change, "run_review_change", lambda ctx, **args: run(ctx, **args, _frames=exhibit))

    def framed(ctx, *args, **kwargs):  # the real preparation's step for a session seat, in a project read in place
        prepared, early, exited = inner(ctx, *args, **kwargs)
        ctx._commit_review_frames = prepared["authored_frames"] = materialize_frames_session_view(
            ctx._commit_review_frames, a.repo)
        return prepared, early, exited
    monkeypatch.setattr(review, "_prepare_unified_review", framed)
    _git(a.repo, "add", "change.py")
    thread = _review_change(a, outcome)
    assert a.reviewer.sent["m1"].wait(60) and a.reviewer.preparing_m2.wait(60)
    write_owner_message(a.data, "Is the review done?", TASK)
    _join(thread)
    first = _payload(outcome["result"])
    copies = a.repo / ".review-drive" / TASK
    [copy] = (copies / "frames").glob("*.png")
    assert first["state"] != "settled" and copy.is_file()

    def collect(key):
        def run():
            with _parent(a):
                outcome[key] = _handle_review_change(a.ctx, review_reference=first["review_reference"])
        return _produce(a, run)
    _read_mail(a)
    partial = collect("partial")  # joins the wave while both seats are still owed, and leaves on the next message
    write_owner_message(a.data, "And now?", TASK)
    _join(partial)
    assert _payload(outcome["partial"])["state"] != "settled", outcome["partial"]
    assert copy.is_file() and list(pathlib.Path(f"{copy}.holders").iterdir()), "a running reader keeps its pictures"
    _read_mail(a)
    final = collect("final")
    a.reviewer.release()
    _join(final)
    settled = _payload(outcome["final"])
    assert settled["state"] == "settled" and settled["record_id"] == first["record_id"], outcome["final"]
    assert not copies.exists(), "the settled wave lets go of the frames' project copies and the folders they emptied"
    assert sorted(a.reviewer.rounds) == ["m1", "m2"], "no second paid send"


def test_negative_without_frozen_custody_detection_another_candidate_gets_no_panel(author, monkeypatch):
    """Negative control for f4: read A's open custody as live-index reading (the old overlap
    guard) and B's call is never reviewed while A is open: it is refused or folded into A's
    attempt (its edits stay unstaged), and no reviewer is sent for B."""
    from ouroboros.tools import commit_gate

    rejoining = threading.Event()

    def unfrozen(*_args):
        rejoining.set()
        return False

    monkeypatch.setattr(commit_gate, "_readers_frozen", unfrozen)
    a, outcome = author, {}
    thread = _commit(a, outcome)
    assert a.reviewer.sent["m1"].wait(60) and a.reviewer.preparing_m2.wait(60)
    write_owner_message(a.data, "Status?", TASK)
    _join(thread)
    left = load_state(a.data).attempts[-1]
    _read_mail(a)
    (a.repo / "change.py").write_text("value = 5\n", encoding="utf-8")
    b = {}
    pending = _commit(a, b)
    assert rejoining.wait(60), "the second call never checked the open readers"
    # The old overlap guard rejoins A. End that receptive wait with mail, not by
    # letting the reviewers' hang bounds expire and manufacturing terminal errors.
    write_owner_message(a.data, "Report the review that is still running.", TASK)
    _join(pending)
    result = b["result"]
    assert ("REVIEWED_ATTEMPT_IN_PROGRESS" in result
            or json.loads(result.split("\n", 1)[1])["review_reference"]["attempt"] == left.attempt), result
    assert a.reviewer.rounds == ["m1"] and _commit_count(a) == 1, "B bought no review of its own"


@pytest.mark.parametrize("pick", ["ordinary", "restaged", "legacy-binding"])
def test_an_exact_reissue_while_the_left_wave_runs_waits_receptively_and_collects(author, monkeypatch, pick):
    """Re-issuing the same unchanged call before the notice is no poll: it rejoins the live
    wave, waits (hearing mail again) until it settles, and collects it at $0."""
    from ouroboros.tools import git_review_cycle, review_subject

    a, outcome = author, {}
    path = a.repo / "change.py"
    candidate = path.read_bytes()  # The fixture writes native line endings and Git preserves them.
    with monkeypatch.context() as original:
        if pick == "legacy-binding":
            # Buy a real old-format binding; the collection sees differently rendered Git metadata.
            _git(a.repo, "config", "core.abbrev", "7")
            _git(a.repo, "config", "diff.mnemonicPrefix", "false")
            original.setattr(review_subject, "_GATE_PATCH_FLAGS", ())
        thread = _commit(a, outcome)
        assert a.reviewer.sent["m1"].wait(60) and a.reviewer.preparing_m2.wait(60)
        write_owner_message(a.data, "Status?", TASK)
        _join(thread)
    old = load_state(a.data).attempts[-1]
    if pick == "legacy-binding":
        _git(a.repo, "config", "core.abbrev", "13")
        _git(a.repo, "config", "diff.mnemonicPrefix", "true")
        assert a.git._fingerprint_staged_diff(a.repo)["fingerprint"] != old.pre_review_fingerprint
    if pick == "restaged":
        real, checkout = git_review_cycle._receptive_wave, pathlib.Path(a.roots["m1"])
        def interleave(*args, **kwargs):
            path.write_bytes(b"value = 42\n")
            _git(a.repo, "add", "change.py")
            try:
                entered = real(*args, **kwargs)
                assert _git(checkout, "show", ":change.py") == "value = 2"
                assert (checkout / "change.py").read_bytes() == candidate
                return entered
            finally:
                path.write_bytes(candidate)
                _git(a.repo, "add", "change.py")
        monkeypatch.setattr(git_review_cycle, "_receptive_wave", interleave)
    _read_mail(a)
    again = {}
    rejoin = _commit(a, again)
    rejoin.join(1.0)
    assert rejoin.is_alive(), "the rejoin waits for the running wave instead of returning at once"
    a.reviewer.release()
    _join(rejoin)
    assert again["result"].startswith("Review outcome returned before commit."), again["result"]
    assert json.loads(again["result"].split("\n", 1)[1])["review_reference"]["review_record_id"] == old.review_record_id
    [row] = [row for row in load_state(a.data).attempts if row.paid]
    assert row.pre_review_fingerprint == old.pre_review_fingerprint and row.review_retry_key == old.review_retry_key
    assert sorted(a.reviewer.rounds) == ["m1", "m2"] and _commit_count(a) == 1


@pytest.mark.parametrize("by_reference", [False, True], ids=["unchanged", "reference"])
def test_a_later_pause_on_the_rejoin_claims_no_addressed_message(author, monkeypatch, by_reference):
    """After reading the first letter, rejoin the exact wave and Pause the new wait without new mail."""
    from ouroboros import owner_pause, review_custody

    a, outcome = author, {}
    thread = _commit(a, outcome)
    assert a.reviewer.sent["m1"].wait(60) and a.reviewer.preparing_m2.wait(60)
    write_owner_message(a.data, "Status?", TASK)
    _join(thread)
    assert "An addressed message reached you" in outcome["result"]
    reference = _payload(outcome["result"])["review_reference"]
    retry_key = load_state(a.data).attempts[-1].review_retry_key
    _read_mail(a)
    waiting = threading.Event()
    detaches = review_custody.author_detaches

    def observe(operation, pending):
        result = detaches(operation, pending)
        if not result and operation.retry_key == retry_key:
            waiting.set()
        return result

    monkeypatch.setattr(review_custody, "author_detaches", observe)
    request = {"review_reference": reference} if by_reference else {}
    again = {}
    rejoin = _commit(a, again, **request)
    until(lambda: waiting.is_set() or not rejoin.is_alive(), timeout=60)
    assert waiting.is_set() and rejoin.is_alive(), again.get("result", "did not enter the original review's drain")[:400]
    owner_pause.install_fence(a.data, TASK, request_id="pause-on-rejoin")
    try:
        _join(rejoin)
        assert "reviewers are still running" in again["result"], again["result"]
        assert {row["reason"] for row in a.ctx._review_detached_operations} == {"owner_pause"}
        if not by_reference:
            assert a.ctx._left_review_wait is None  # an unchanged reissue arms no new mail wait
        assert "An addressed message" not in again["result"], again["result"].splitlines()[0]
        assert "a [Review settled] notice follows" not in again["result"].splitlines()[0]
        assert _payload(again["result"])["review_reference"]["review_record_id"] == reference["review_record_id"]
        assert a.reviewer.rounds == ["m1"], "Pause did not dispatch a new reviewer or release unsent preparation"
    finally:
        owner_pause.release_fence(a.data, TASK, reason="owner_resume")
    a.reviewer.release()
    result = {}
    _join(_commit(a, result, **request))
    assert result["result"].startswith("Review outcome returned before commit."), result["result"].splitlines()[0]
    assert _payload(result["result"])["review_reference"]["review_record_id"] == reference["review_record_id"]
    assert a.reviewer.rounds == ["m1"] and _commit_count(a) == 1 and not a.pushes


def test_a_seat_outside_live_custody_is_never_announced_as_settled():
    """``notify_when_settled``: a left seat no longer in live custody counts as settled only when
    this process retained its outcome; otherwise the notice names it unknown at once."""
    calls = []
    rows = [{"attempt_key": "gone", "reason": review_pause.ADDRESSED_EVENT},
            {"attempt_key": "retained", "reason": review_pause.ADDRESSED_EVENT}]
    assert review_pause.notify_when_settled(rows, calls.append, settled_keys={"retained"})
    assert until(lambda: calls) == [1]
    assert not review_pause.notify_when_settled([], calls.append), "nothing left, nothing announced"


def test_unknown_seat_notice_names_custody_instead_of_claiming_settlement(tmp_path, monkeypatch):
    from types import SimpleNamespace

    messages = []
    monkeypatch.setattr("ouroboros.owner_mailbox.mailbox_drain_ended", lambda *_a: False)
    def write(_root, text, _task, **facts):
        messages.append((text, facts))
        return True
    monkeypatch.setattr("ouroboros.owner_mailbox.write_task_message", write)
    ctx = SimpleNamespace(task_id="unknown-review", drive_root=tmp_path,
        _review_detached_operations=[{"attempt_key": "missing-seat", "retry_key": "left",
                                     "reason": review_pause.ADDRESSED_EVENT}], _review_settled_attempts={})
    wait = review_pause.watch_left_review(ctx, surface="commit", retry_key="left", reissue="the same call")
    assert until(lambda: wait["done"])
    text, facts = messages[0]
    assert text.startswith("[Review custody]") and "stay unknown" in text
    assert "[Review settled]" not in text and "has settled" not in text
    assert facts["review_feedback"]["settled"] is False
    assert facts["review_feedback"]["unknown_seats"] == 1


@pytest.mark.parametrize(("interactive", "mode"), [(True, "pro"), (False, "cyber_pro")])
def test_a_settled_handback_leaves_no_open_custody_behind(author, mode, interactive):
    """A settled outcome handed back before Git closes its attempt: a revised candidate then
    buys its own review (Cyber Pro included), never a $0 'still running' replay."""
    from ouroboros import config

    config.reset_runtime_mode_baseline_for_tests()
    config.initialize_runtime_mode_baseline(mode)
    a = author
    if not interactive:
        a.ctx.owner_wait_callback = None
    a.reviewer.release()
    first = {}
    _join(_commit(a, first))
    assert first["result"].startswith("Review outcome returned before commit."), first["result"]
    assert not load_state(a.data).attempts[-1].late_result_pending
    (a.repo / "change.py").write_text("value = 9\n", encoding="utf-8")
    second = {}
    _join(_commit(a, second))
    assert second["result"].startswith("Review outcome returned before commit."), second["result"]
    assert "still running" not in second["result"] and len(a.reviewer.rounds) == 4, a.reviewer.rounds
    assert _commit_count(a) == 1


# --- #1738: a left wave whose author can no longer read its notice stays in the author's room ---

def _late_marks(root):
    from ouroboros.chronicle_store import ChronicleStore, is_late_review_mark

    return [mark for mark in ChronicleStore(root).active_marks(None) if is_late_review_mark(mark)]


def _left_record(a, wait):
    keys = ("surface", "task_id", "attempt", "record_id", "retry_key", "msg_id")
    return {**{key: wait[key] for key in keys}, "unknown_seats": 0, "drive_root": str(a.data),
            "canonical_root": str(a.data)}


def _leave_wave_by_mail(a):
    from tests import _memory_inventory_shared as shared

    shared.projects(a.data)  # Main and two Projects: the room the mark lands in is a proven one
    outcome = {}
    thread = _commit(a, outcome)
    assert a.reviewer.sent["m1"].wait(60) and a.reviewer.preparing_m2.wait(60)
    write_owner_message(a.data, "How is the commit going?", TASK)
    _join(thread)
    assert outcome["result"].startswith("Review outcome returned before commit: reviewers are still running.")
    return a.ctx._left_review_wait, load_state(a.data).attempts[-1]


def test_a_left_wave_that_settles_after_its_author_ended_stays_in_its_room_once(author):
    """Nobody reads an ended author's mailbox, so the settlement keeps the wave's own recorded outcome in
    the author's room: collected at $0 from its attempt row, never a second send, never Git. The wave's own
    ledger record settles from the same seats (a journal fact, nothing committed or applied), so it no
    longer waits for a re-issue that will never come. A replay is unchanged and the mind's release is final."""
    from ouroboros import review_ledger
    from ouroboros.artifacts import read_actor_source_bytes
    from tests.test_late_review_marks import _release

    from ouroboros.late_review_marks import replay_owed_late_reviews

    a = author
    wait, attempt = _leave_wave_by_mail(a)
    write_task_result(a.data, TASK, "completed", chat_id=1, result="Finished without the commit.")
    # Ended, but its live controller may still settle seats that have no retained outcome: nothing is
    # composed early and no seat is called unknown.
    assert replay_owed_late_reviews(a.data) == {"settled": 0, "waiting": 1, "retired": 0, "failed": 0}
    assert _late_marks(a.data) == []
    a.reviewer.release()
    [mark] = until(lambda: _late_marks(a.data))
    assert mark["room_id"] == "1" and mark["review"]["surface"] == "commit_gate"
    text = mark["text"]
    settled = review_ledger.load_record(a.data, wait["record_id"])
    assert mark["review"]["settled_at"] == settled["ts"]
    assert text.splitlines()[0] == f"Late commit review of task {TASK}, settled {settled['ts']}."
    assert "Its record now reads PASS, no findings;" in text
    assert "No panel verdict was formed" not in text and "the review call itself committed or applied nothing" in text
    assert "nothing was committed or applied" not in text, "the task may have merged under another record"
    assert mark["review"]["outcome"]["verdict"] == "PASS" and mark["review"]["outcome"]["critical"] == 0
    assert "kept here because its author's task ended" in text and "has settled" not in text
    assert settled["state"] == "settled" and settled["verdict"]["aggregate"] == "PASS"
    assert {row["seat_id"]: row["status"] for row in settled["rows"]} == {"first": "responded", "second": "responded"}
    assert "- m1 (seat first): " in text and "- m2 (seat second): " in text and "outcome unknown" not in text
    until(lambda: _owed_left_rows(a) == {})  # the duty owed since the author left is discharged by the mark
    source = json.loads(read_actor_source_bytes(a.data, TASK, mark["target_ref"]))
    assert source["kind"] == "left_review_settlement" and source["attempt"] == attempt.attempt
    assert sorted(seat["slot_id"] for seat in source["seats"]) == ["first", "second"]
    assert all("value = 2" in seat["raw_text"] for seat in source["seats"]), "the frozen bytes' own answers"
    assert not _notices(a), "no notice is written into a mailbox nobody drains"
    assert sorted(a.reviewer.rounds) == ["m1", "m2"] and _commit_count(a) == 1 and not a.pushes
    record = _left_record(a, wait)
    assert review_pause.ended_left_review(record) == "unchanged"
    enriched = {**record, "selection": {"tasks": ["child"]}, "seen_helpers": ["task:child"],
                "seen_outcomes": ["same-wave:operation:outcome"], "review_reference": {"record_id": wait["record_id"]}}
    assert review_pause.ended_left_review(enriched) == "unchanged"
    assert _release(a.data, mark["id"], direct=True)["ok"]
    assert review_pause.ended_left_review(record) == "unchanged" and _late_marks(a.data) == []
    assert sorted(a.reviewer.rounds) == ["m1", "m2"], "composition collects at $0 only"


def _owed_left_rows(a):
    from ouroboros import store
    from ouroboros.late_review_marks import OWED_SET

    with store.open_store(a.data, write=False) as txn:
        return {key: row for key, row in txn.set_rows(OWED_SET).items() if "left_review" in row}


@pytest.mark.parametrize("read", [False, True])
def test_a_settled_notice_reaches_its_room_once_its_author_ended_whether_it_was_read_or_not(author, monkeypatch, read):
    """A notice written while the author ran is its wake, never the critique and never a release: the duty
    is already durable when the notice is written, and once the task ended the outcome is kept in the
    author's room exactly once, read or not. A replay neither duplicates nor resurrects it."""
    from ouroboros import owner_mailbox
    from ouroboros.late_review_marks import replay_owed_late_reviews
    from ouroboros.owner_mailbox import _ack_path, _mailbox_path, acknowledge_task_messages

    a = author
    real_write, at_notice = owner_mailbox.write_task_message, []

    def observed(root, text, task_id, **facts):  # the duty's durable state at the lossy notice boundary
        if str(facts.get("msg_id") or "").startswith("commit-review-settled:"):
            at_notice.append(dict(_owed_left_rows(a)))
        return real_write(root, text, task_id, **facts)

    with monkeypatch.context() as observing:
        observing.setattr(owner_mailbox, "write_task_message", observed)
        wait, _attempt = _leave_wave_by_mail(a)
        [(duty_id, row)] = _owed_left_rows(a).items()  # owed when the author left, before any settlement
        assert row["after_end"] is True and row["left_review"]["retry_key"] == wait["retry_key"]
        assert "settled" not in row, "settlement is read from the wave's records, never a second receipt"
        a.reviewer.release()
        [notice] = until(lambda: _notices(a))
    assert at_notice == [{duty_id: row}], "the duty is durable before the notice and the settlement rewrites nothing"
    until(lambda: replay_owed_late_reviews(a.data)["waiting"] == 1)  # owed for the moment the author ends
    assert _late_marks(a.data) == []
    if read:
        assert acknowledge_task_messages(a.data, TASK, [notice["msg_id"]], wake_id="loop_delivery")
    write_task_result(a.data, TASK, "completed", chat_id=1, result="Finished.")
    for path in (_mailbox_path(a.data, TASK), _ack_path(a.data, TASK)):  # as the settled mailbox cleanup leaves it
        path.unlink(missing_ok=True)
    assert replay_owed_late_reviews(a.data) == {"settled": 1, "waiting": 0, "retired": 0, "failed": 0}
    [mark] = _late_marks(a.data)
    assert mark["review"]["publication_id"] == f"commit-late:{wait['record_id'] or wait['retry_key']}:{wait['attempt']}"
    assert "kept here because its author's task ended" in mark["text"] and "has settled" not in mark["text"]
    assert replay_owed_late_reviews(a.data)["settled"] == 0 and _owed_left_rows(a) == {}
    assert sorted(a.reviewer.rounds) == ["m1", "m2"] and _commit_count(a) == 1


def test_a_failed_settled_duty_write_recovers_from_retained_seats_while_controller_lives(author, monkeypatch):
    """A lost completion receipt must not leave paid answers waiting for this process to die (G1 §6A).

    The store serves the duty written when the author left and refuses every later write of it. Once the
    task ended, the replay reads the wave's own attempt row and its producers' retained outcomes (local
    reads only) and keeps the paid answers in the room while their controller still lives: no resend,
    no "outcome unknown" for a seat whose outcome is on disk, and no second receipt is ever written."""
    from ouroboros import late_review_marks
    from ouroboros.late_review_marks import replay_owed_late_reviews
    from ouroboros.review_operation import controller_state

    a = author
    real_owe, written, refused = late_review_marks.owe_after_end, [], []

    def refuse_rewrites(drive_root, duty_id, duty, *, replace=True):
        if duty_id in written:
            refused.append(dict(duty))
            return False
        written.append(duty_id)
        return real_owe(drive_root, duty_id, duty, replace=replace)

    with monkeypatch.context() as fault:
        fault.setattr(late_review_marks, "owe_after_end", refuse_rewrites)
        wait, _attempt = _leave_wave_by_mail(a)
        a.reviewer.release()
        until(lambda: wait.get("done"))
    [row] = _owed_left_rows(a).values()
    assert len(written) == 1 and controller_state(row["controller"]) == "local"
    assert _late_marks(a.data) == [], "the author has not ended"
    write_task_result(a.data, TASK, "failed", chat_id=1, result="Ended after the notice.")
    assert replay_owed_late_reviews(a.data) == {"settled": 1, "waiting": 0, "retired": 0, "failed": 0}
    [mark] = _late_marks(a.data)
    assert "outcome unknown" not in mark["text"] and "each seat's recorded state follows" in mark["text"]
    assert _owed_left_rows(a) == {} and replay_owed_late_reviews(a.data)["settled"] == 0
    assert sorted(a.reviewer.rounds) == ["m1", "m2"] and _commit_count(a) == 1 and not a.pushes
    assert refused == [], "settlement writes no second receipt"


def test_a_duty_whose_controller_died_before_settlement_keeps_what_was_recorded(author):
    """A dead notice controller cannot erase positive live producer custody.

    The fixture's reviewers still run in this process. Losing only the duty's
    controller must keep them pending; actual API custody loss is tested at the
    collector boundary in test_review_operation_collection and test_review_waiting.
    """
    import subprocess
    import sys

    from ouroboros import store
    from ouroboros.late_review_marks import OWED_SET, replay_owed_late_reviews

    a = author
    wait, _attempt = _leave_wave_by_mail(a)  # both seats stay gated: no settlement can come
    [(duty_id, row)] = _owed_left_rows(a).items()
    gone = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True,
                          check=True).stdout.strip()
    with store.open_store(a.data, write=True) as txn:  # the controller this duty names has exited
        txn.put_row(OWED_SET, duty_id, {**row, "controller": {"pid": int(gone), "birth": "gone", "session": "gone"}})
    assert replay_owed_late_reviews(a.data)["waiting"] == 1, "a running author can still collect its wave"
    write_task_result(a.data, TASK, "failed", chat_id=1, result="The worker ended abnormally.")
    assert replay_owed_late_reviews(a.data) == {"settled": 0, "waiting": 1, "retired": 0, "failed": 0}
    from ouroboros import review_ledger

    pending = review_ledger.load_record(a.data, wait["record_id"])
    assert pending["state"] == "pending" and _late_marks(a.data) == []
    a.reviewer.release()
    [mark] = until(lambda: _late_marks(a.data))
    assert "outcome unknown" not in mark["text"] and "Its record now reads PASS" in mark["text"]
    until(lambda: _owed_left_rows(a) == {})  # the owed row retires right after the mark, not in the same write
    assert sorted(a.reviewer.rounds) == ["m1", "m2"]
    assert _commit_count(a) == 1 and not a.pushes
    assert replay_owed_late_reviews(a.data)["settled"] == 0
    assert wait["retry_key"] == mark["review"]["subject"]["retry_key"]


def test_an_unreadable_or_unknown_left_record_never_claims_a_settled_seat(tmp_path, monkeypatch):
    """A seat outside custody with no retained outcome is told unknown (a row still marked in flight or
    awaiting dispatch included: no live drain of its author collects it any more); a missing attempt row
    makes every seat unknown, said in the mark itself. Neither is a settled claim or a verdict."""
    from ouroboros.review_state import update_state
    from ouroboros.review_state_records import CommitAttemptRecord

    published = []
    monkeypatch.setattr("ouroboros.late_review_marks.publish_late_review",
                        lambda root, record: published.append(record) or SimpleNamespace(status="saved"))
    record = {"surface": "commit", "task_id": "gone", "attempt": 2, "record_id": "", "retry_key": "left-key",
              "msg_id": "commit-review-settled:x", "unknown_seats": 1, "drive_root": str(tmp_path),
              "canonical_root": str(tmp_path)}
    assert review_pause.ended_left_review(record) == "saved"
    head = published[-1]["lines"][0]
    assert "its record could not be read" in head and "every seat's outcome stays unknown" in head
    assert "has settled" not in head and "kept here because its author's task ended" in head
    update_state(tmp_path, lambda state: state.record_attempt(CommitAttemptRecord(
        ts="2026-10-14T00:00:00+00:00", commit_message="c", status="reviewing", task_id="gone",
        tool_name="commit_reviewed", attempt=2, phase="late_wait", late_result_pending=True,
        review_retry_key="left-key", triad_raw_results=[
            {"slot_id": "first", "model": "m1", "status": "ok", "raw_text": "[]", "operation_state": "settled"},
            {"slot_id": "second", "model": "m2", "operation_id": "review-op-lost", "operation_state": "in_flight",
             "late_result_pending": True},
            {"slot_id": "third", "model": "m3", "operation_id": "review-op-unsent", "operation_state": "pending_dispatch"}])))
    assert review_pause.ended_left_review(record) == "saved"
    lines = published[-1]["lines"]
    assert "2 seat(s) have no retained outcome and stay unknown" in lines[0] and "settled" not in lines[0]
    assert lines[1].startswith("- m1 (seat first): answered") and lines[2].startswith("- m2 (seat second): outcome unknown")
    assert lines[3].startswith("- m3 (seat third): outcome unknown"), "never 'the same unchanged call collects it'"


def _open_uncertain_wave(a, out, *, feedback=False):
    from ouroboros import review_custody
    from ouroboros.mutation_attribution import capture_mutation_baseline

    (a.repo / "change.py").write_text("value = 1\n")
    (a.repo / "maybe.txt").write_text("earlier uncertain work\n")
    capture_mutation_baseline(a.data, TASK, [{
        "surface_type": "system_repo", "host_root": str(a.repo),
        "candidate": {"candidate_id": "observed-copy"}, "basis": {"kind": "observed"},
    }])
    (a.repo / "change.py").write_text("value = 2\n")
    first = _commit(a, out, key="first", paths=["change.py", "maybe.txt"])
    assert a.reviewer.sent["m1"].wait(60) and a.reviewer.preparing_m2.wait(60)
    if feedback:
        with review_custody._ACTIVE_LOCK:
            entry = next(e for e in review_custody._ACTIVE.values()
                         if e.recovery_binding.get("slot_id") == "first")
        a.reviewer.gates["m1"].set()
        assert entry.event.wait(60)
        until(lambda: entry.key not in review_custody._ACTIVE)
    write_owner_message(a.data, "Continue after this retained observation", TASK)
    _join(first)
    _read_mail(a)
    return json.loads(out["first"].split("\n", 1)[1])["review_reference"]


@pytest.mark.parametrize("paths", [None, ["change.py"], ["change.py", "maybe.txt"]])
def test_collection_exception_belongs_to_final_subject_after_lock_wait(author, monkeypatch, paths):
    a, out = author, {}
    reference = _open_uncertain_wave(a, out)
    real_acquire, arrived = a.git._acquire_git_lock, threading.Event()
    held = real_acquire(a.ctx)

    def acquire(ctx, *args, **kwargs):
        arrived.set()
        return real_acquire(ctx, *args, **kwargs)

    monkeypatch.setattr(a.git, "_acquire_git_lock", acquire)
    rounds = list(a.reviewer.rounds)
    entries = _git(a.repo, "ls-files", "-s", "-z")
    [original] = load_state(a.data).attempts

    def run():
        with _parent(a):
            out["second"] = a.git._commit_reviewed(a.ctx, "Change value", paths=paths, skip_advisory_review=True)

    second = _produce(a, run)
    try:
        assert arrived.wait(60)
        (a.repo / "change.py").write_text("value = 3\n", encoding="utf-8")
    finally:
        a.git._release_git_lock(held)
    _join(second)
    if paths and "maybe.txt" in paths:
        current = json.loads(out["second"].split("\n", 1)[1])["review_reference"]
        assert current["attempt"] != reference["attempt"] and len(a.reviewer.rounds) > len(rounds)
    else:
        assert "REVIEW_SELECTION_CHANGED_BLOCKED" in out["second"], out["second"]
        assert "maybe.txt" in out["second"] and a.reviewer.rounds == rounds
        assert _git(a.repo, "ls-files", "-s", "-z") == entries
        assert load_state(a.data).attempts == [original]
    assert next(row for row in load_state(a.data).attempts if row.attempt == reference["attempt"]) == original


@pytest.mark.parametrize("refusal", ["changed_index", "cleared_index", "commit_timeout", "review_only_timeout"])
def test_two_git_calls_do_not_displace_the_paid_review_on_a_refusal(author, monkeypatch, refusal):
    """Two real handlers contend for the same Git lock after a paid handback with feedback. The waiter changes
    nothing about its old wave when a Git user stages another path or commits the index, or when the lock times out."""
    import copy

    from ouroboros.review_ledger import load_record
    from ouroboros.task_continuation import load_review_continuation
    from ouroboros.tools.commit_gate import resolve_commit_review_reference
    from ouroboros.tools.preflight_review import _handle_review_status

    a, out = author, {}
    reference = _open_uncertain_wave(a, out, feedback=True)
    before = load_state(a.data).attempts
    old = resolve_commit_review_reference(a.ctx, reference)
    record = load_record(a.data, old.review_record_id)
    continuation = load_review_continuation(a.data, TASK)
    status_reference = json.loads(_handle_review_status(a.ctx))["review_reference"]
    assert old.paid and old.late_result_pending and status_reference["attempt"] == old.attempt
    assert continuation.attempt == old.attempt and continuation.review_record_id == old.review_record_id
    rounds = list(a.reviewer.rounds)
    drift = refusal in {"changed_index", "cleared_index"}
    holder, held, queued, release = copy.copy(a.ctx), threading.Event(), threading.Event(), threading.Event()
    holder.task_id = "another-git-author"
    acquire = a.git._acquire_git_lock

    def ordered_lock(ctx):
        if ctx is holder:
            lock = acquire(ctx)
            held.set()
            if not release.wait(60):
                a.git._release_git_lock(lock)
                pytest.fail("test did not release the holder")
            return lock
        queued.set()
        return acquire(ctx, timeout_sec=60 if drift else 1)

    def retry():
        with _parent(a):
            if drift:
                out["retry"] = a.git._commit_reviewed(a.ctx, review_reference=reference)
            elif refusal == "review_only_timeout":
                out["retry"] = a.git._run_non_committing_review_cycle(a.ctx, "Change value")["message"]
            else:
                out["retry"] = a.git._commit_reviewed(a.ctx, "Change value")

    monkeypatch.setattr(a.git, "_acquire_git_lock", ordered_lock)
    first = _produce(a, lambda: out.update(holder=a.git._commit_reviewed(
        holder, "Another change", reviewers=["no-such-reviewer"])))  # absent selector refuses without creating a wave
    try:
        assert held.wait(60)
        second = _produce(a, retry)
        assert queued.wait(60) and first.is_alive()
        if refusal == "cleared_index":
            _git(a.repo, "commit", "-qm", "The other Git step consumed the staged changes")
            assert not _git(a.repo, "diff", "--cached", "--name-only")
        elif drift:
            (a.repo / "unrelated.txt").write_text("another staged path\n", encoding="utf-8")
            _git(a.repo, "add", "unrelated.txt")
        entries, head = _git(a.repo, "ls-files", "-s", "-z"), _git(a.repo, "rev-parse", "HEAD")
        if drift:
            release.set()
        _join(second)
        after = load_state(a.data).attempts
        selected = json.loads(_handle_review_status(a.ctx))
        retained = load_record(a.data, old.review_record_id)
        print(f"{refusal}: sends {len(rounds)} -> {len(a.reviewer.rounds)}; "
              f"attempts {[(row.attempt, row.status, row.phase, row.paid) for row in after]}; "
              f"default_reference={bool(selected.get('review_reference'))}; ledger_unchanged={retained == record}")
        assert ("REVIEW_BINDING_BLOCKED" if drift else "GIT_ERROR (lock)") in out["retry"], out["retry"]
        assert a.reviewer.rounds == rounds and _git(a.repo, "ls-files", "-s", "-z") == entries
        assert _git(a.repo, "rev-parse", "HEAD") == head and not a.pushes
        assert after == before and retained == record
        assert selected["review_reference"] == status_reference
        assert load_review_continuation(a.data, TASK) == continuation
        assert resolve_commit_review_reference(a.ctx, reference) == old
    finally:
        release.set()
    _join(first)
    assert "TOOL_ARG_ERROR" in out["holder"], out["holder"]
    a.reviewer.release()
    until(lambda: load_record(a.data, old.review_record_id)["state"] == "settled")
    with _parent(a):
        read = a.git._commit_reviewed(a.ctx, review_reference=reference)
    print(f"{refusal}: original reference read at {len(a.reviewer.rounds)} total sends (both original seats)")
    assert old.review_record_id in read and "review_reference" in read, read
    assert sorted(a.reviewer.rounds) == ["m1", "m2"] and _git(a.repo, "rev-parse", "HEAD") == head


@pytest.mark.parametrize("mode", ["pro", "cyber_pro"])
def test_a_decision_written_beside_its_review_lands_only_with_the_reference_it_read(author, monkeypatch, mode):
    """Owner 11.10 (review 06.11), both directions with real Git and the real batch: a decision written in the same
    assistant message as its review stages nothing and names that review's exact reference, which reaches the mind
    with the outcome; the next call quoting it lands, its empty message taken from the reviewed call."""
    from ouroboros import config, loop_tool_execution as le

    config.reset_runtime_mode_baseline_for_tests()
    config.initialize_runtime_mode_baseline(mode)
    a = author
    a.reviewer.release()
    shown, effects, base = [], [], _git(a.repo, "rev-parse", "HEAD")

    def execute(tools, tc, *args):
        with _parent(a):
            text = a.git._commit_reviewed(a.ctx, **json.loads(tc["function"]["arguments"]))
        effects.append((_git(a.repo, "rev-parse", "HEAD") != base, bool(shown), text))
        return {"result": text, "is_error": False}

    monkeypatch.setattr(le, "_execute_with_timeout", execute)
    monkeypatch.setattr(le, "_get_tool_timeout", lambda *a: 60)
    monkeypatch.setattr(le, "process_tool_results", lambda *a, **k: shown.append(a[0]) or 0)
    decided = {"disposition": "accepted", "rationale": "Accept the review."}

    def turn(*arguments):
        calls = [{"id": f"call-{len(effects) + n}", "function": {"name": "commit_reviewed", "arguments": json.dumps(args)}}
                 for n, args in enumerate(arguments)]
        le.handle_tool_calls(calls, SimpleNamespace(_ctx=a.ctx), a.data / "logs", TASK, None, [], {"tool_calls": []},
                             lambda *a: None)

    turn({"commit_message": "Change value", "paths": ["change.py"], "skip_advisory_review": True},
         {"commit_message": "", "author_disposition": decided})
    assert [effect[:2] for effect in effects] == [(False, False), (False, False)], effects
    refusal = effects[1][2]
    assert "Nothing was staged or committed" in refusal and "review_reference=" in refusal
    assert json.loads(refusal.split("review_reference=", 1)[1].split(" and no author_disposition", 1)[0])["attempt"]
    first = effects[0][2]  # the outcome that reached the mind names what it carried; the refusal rendered no outcome
    reference = json.JSONDecoder().raw_decode(first, first.index("\n{") + 1)[0]["review_reference"]
    turn({"commit_message": "", "author_disposition": decided, "review_reference": reference})
    assert effects[2][:2] == (True, True), effects[2][2]
    assert _git(a.repo, "log", "-1", "--format=%s") == "Change value"


def test_refused_author_continuation_preserves_source_and_corrected_reference(author):
    a, out = author, {}
    reference = _open_uncertain_wave(a, out, feedback=True)
    fields = ("status", "phase", "paid", "late_result_pending", "finished_ts", "review_retry_key", "review_record_id")

    def source():
        row = next(row for row in load_state(a.data).attempts if row.attempt == reference["attempt"])
        return {name: getattr(row, name) for name in fields}

    before, rounds = source(), list(a.reviewer.rounds)
    decision = {"disposition": "partial", "rationale": "Read the first seat's settled feedback."}
    _join(_commit(a, out, key="bad", paths=["absent.txt"], review_reference=reference, author_disposition=decision))
    assert "GIT_ATTRIBUTION_BLOCKED" in out["bad"], out["bad"]
    assert source() == before, "a fresh refusal must not adopt the source wave's row"
    _join(_commit(a, out, key="corrected", paths=["change.py", "maybe.txt"], review_reference=reference,
                  author_disposition=decision))
    assert "REVIEW_AUTHOR_CONTINUATION_INVALID" not in out["corrected"], out["corrected"]
    assert a.reviewer.rounds == rounds


@pytest.mark.parametrize("mode", ["pro", "cyber_pro"])
def test_a_settled_left_wave_frees_the_corrected_candidate_and_reads_back_without_its_bytes(author, monkeypatch, mode):
    """#2587/#2590 through the public tool, outside Cyber Pro and in it. The first wave finds a
    critical bug; mail releases the author and the wave settles FAIL in the background. The unchanged identical call
    collects that FAIL at $0 with no Git effect. With the settled round's checkout released, its reference returns
    the whole old outcome read-only without reverting the author's correction; the corrected candidate gets its own
    panel instead of waiting on finished work, and the old record keeps its FAIL."""
    import shutil

    from ouroboros import config
    from ouroboros.review_ledger import load_record
    from ouroboros.tools.review_subject import round_checkout_repo

    config.reset_runtime_mode_baseline_for_tests()
    config.initialize_runtime_mode_baseline(mode)
    a, outcome, answered, chat = author, {}, {}, author.reviewer.chat

    def first_wave_fails(messages, model, model_role="", **kwargs):
        response, usage = chat(messages, model, model_role, **kwargs)
        answered[model] = answered.get(model, 0) + 1
        if answered[model] == 1:  # the first wave finds a critical bug; later waves judge the correction
            answer = json.loads(response["content"])
            answer.update(change_clean=False, change=[{"item": "bug", "verdict": "FAIL", "severity": "critical",
                                                       "reason": "change.py sets the wrong value"}])
            response = {"content": json.dumps(answer)}
        return response, usage
    a.reviewer.chat = first_wave_fails
    head = _git(a.repo, "rev-parse", "HEAD")
    thread = _commit(a, outcome)
    assert a.reviewer.sent["m1"].wait(60) and a.reviewer.preparing_m2.wait(60)
    write_owner_message(a.data, "How is the commit going?", TASK)
    _join(thread)
    left = load_state(a.data).attempts[-1]
    reference = {"surface": "commit", "review_record_id": left.review_record_id, **{key: getattr(left, key) for key in (
        "repo_key", "task_id", "tool_name", "attempt", "pre_review_fingerprint")}}
    a.reviewer.release()
    until(lambda: _notices(a))
    settled = next(row for row in load_state(a.data).attempts if row.attempt == left.attempt)
    assert (settled.status, settled.phase, settled.late_result_pending) == ("reviewed", "review_only", False)
    assert load_record(a.data, left.review_record_id)["verdict"]["aggregate"] == "FAIL"
    _read_mail(a)
    unchanged = {}
    _join(_commit(a, unchanged))  # the same bytes and intent: the settled FAIL, collected at $0
    assert sorted(a.reviewer.rounds) == ["m1", "m2"] and _git(a.repo, "rev-parse", "HEAD") == head, unchanged
    assert "REVIEWED_ATTEMPT_IN_PROGRESS" not in unchanged["result"], unchanged["result"]
    shutil.rmtree(round_checkout_repo(a.ctx, left.review_retry_key, TASK).parent, ignore_errors=True)
    (a.repo / "change.py").write_text("value = 3\n", encoding="utf-8")  # the author's correction, staged
    _git(a.repo, "add", "change.py")
    index = _git(a.repo, "ls-files", "-s")

    with _parent(a):
        read = a.git._commit_reviewed(a.ctx, review_reference=reference)

    assert read.startswith("Review outcome already settled, returned read-only"), read
    shown = json.JSONDecoder().raw_decode(read, read.index("{"))[0]
    assert shown["aggregate"] == "FAIL" and shown["findings"]["critical_findings"] and len(shown["rows"]) == 2, shown
    assert (a.repo / "change.py").read_text(encoding="utf-8") == "value = 3\n" and _git(a.repo, "ls-files", "-s") == index
    assert _git(a.repo, "rev-parse", "HEAD") == head and sorted(a.reviewer.rounds) == ["m1", "m2"]
    corrected = {}
    _join(_commit(a, corrected))
    result = corrected["result"]
    assert "REVIEWED_ATTEMPT_IN_PROGRESS" not in result and "this other intent waits" not in result, result
    assert sorted(a.reviewer.rounds) == ["m1", "m1", "m2", "m2"], "the corrected candidate got its own panel"
    assert result.startswith("Review outcome returned before commit."), result
    assert load_record(a.data, left.review_record_id)["verdict"]["aggregate"] == "FAIL"


def test_a_late_outcome_is_collected_from_the_exact_staged_bytes_before_a_new_decision(author):
    """#2902 with the reviewed bytes still staged: the first handback left the second seat running; once it settles, the
    old decision is refused with the index untouched, the same reference resumes its own gate at $0 and returns a new
    reference, and the decision on that lands. No seat is sent again."""
    from ouroboros.review_ledger import ledger_root, load_record

    a, out = author, {}
    reference = _open_uncertain_wave(a, out, feedback=True)
    a.reviewer.release()
    until(lambda: load_record(ledger_root(a.ctx), reference["review_record_id"])["state"] == "settled")
    rounds, head, tree = list(a.reviewer.rounds), _git(a.repo, "rev-parse", "HEAD"), _git(a.repo, "write-tree")
    decision = {"disposition": "accepted", "rationale": "I read the review and accept these bytes."}
    with _parent(a):
        refused = a.git._commit_reviewed(a.ctx, "Change value", paths=["change.py", "maybe.txt"], review_reference=reference,
                                         author_disposition=decision)
    assert "REVIEW_AUTHOR_CONTINUATION_INVALID" in refused and "no author_disposition" in refused, refused
    assert (_git(a.repo, "rev-parse", "HEAD"), _git(a.repo, "write-tree")) == (head, tree), "refused before staging or Git"
    with _parent(a):
        collected = a.git._commit_reviewed(a.ctx, review_reference=reference)
    assert collected.startswith("Review outcome returned before commit"), collected
    assert _git(a.repo, "rev-parse", "HEAD") == head and a.reviewer.rounds == rounds, "collection sent nothing and landed nothing"
    fresh = json.JSONDecoder().raw_decode(collected, collected.index("\n{") + 1)[0]["review_reference"]
    assert fresh["shown_outcomes"] != reference["shown_outcomes"]
    with _parent(a):
        landed = a.git._commit_reviewed(a.ctx, "Change value", paths=["change.py", "maybe.txt"], review_reference=fresh,
                                        author_disposition=decision)
    assert _git(a.repo, "rev-parse", "HEAD") != head and a.reviewer.rounds == rounds, landed


_WHY = "I read the finding and choose to continue."


def _trace(a):
    """The work's review trace on its card (``review_overrides``)."""
    from tests._store_shared import read_result

    return (read_result(a.data, TASK) or {}).get("review_overrides") or {}


def _trace_events(a):
    path = a.ctx.drive_logs() / "events.jsonl"
    rows = map(json.loads, path.read_text(encoding="utf-8").splitlines()) if path.exists() else []
    return [row for row in rows if row.get("type") == "review_advisory_override"]


def _failing_seats(a):
    """The scripted seats answer with one critical finding."""
    answer = a.reviewer.chat

    def failing(*args, **kwargs):
        content, usage = answer(*args, **kwargs)
        said = json.loads(content["content"]) | {"change_clean": False, "change": [
            {"item": "code_quality", "verdict": "FAIL", "severity": "critical", "reason": "wrong value"}]}
        return {"content": json.dumps(said)}, usage
    a.reviewer.chat = failing


@pytest.mark.parametrize("verdict", ["PASS", "FAIL"])
@pytest.mark.parametrize("flow", ["open", "settled"])
def test_a_wave_handed_back_open_counts_how_it_ended_and_its_continuation_goes_over_that(author, flow, verdict):
    """Through the real gate (Advisory, REV6 C1/C2): a call hands back a wave still open; the same call made again
    collects it, rejoining its attempt while the wave runs or as a new attempt at $0 once it settled; the author's
    continuation then commits. A PASS is no outcome: the card, the counter, the events and the restart line stay
    empty. A FAIL counts once, however often it is collected, and the continuation and the commit go over it."""
    from ouroboros.review_ledger import ledger_root, load_record
    from ouroboros.review_overrides import COUNTER_REL, card_line, landed_line
    from ouroboros.utils import read_json_dict

    a, call, task = author, _commit, TASK
    if verdict == "FAIL":
        _failing_seats(a)
    head, first = _git(a.repo, "rev-parse", "HEAD"), {}
    thread = call(a, first)
    assert a.reviewer.sent["m1"].wait(60) and a.reviewer.preparing_m2.wait(60)
    write_owner_message(a.data, "Status?", task)
    _join(thread)
    _read_mail(a)
    assert "reviewers are still running" in first["result"], first["result"]
    assert _trace(a) == {} and _trace_events(a) == [], "a wave still open is no outcome yet"

    def collect():
        again = {}
        if flow == "open" and a.reviewer.launch_m2.is_set() is False:  # rejoin the open wave and collect it
            waiting = call(a, again)
            waiting.join(1.0)
            assert waiting.is_alive(), "the reissue rejoined the open wave"
            a.reviewer.release()
            _join(waiting)
        else:  # the wave settled: the same call collects the settled round at $0
            a.reviewer.release()
            until(lambda: len(a.reviewer.read) == 2)
            until(lambda: _notices(a))
            _read_mail(a)
            _join(call(a, again))
        assert again["result"].startswith("Review outcome returned before commit."), again["result"]
        return json.loads(again["result"].split("\n", 1)[1])["review_reference"]

    reference = collect()
    assert (load_record(ledger_root(a.ctx), reference["review_record_id"]) or {})["verdict"]["aggregate"] == verdict
    if verdict == "FAIL":
        reference = collect()  # collected once more, the counted FAIL counts nothing new
    final = {}
    _join(call(a, final, review_reference=reference, author_disposition={
        "disposition": "accepted", "rationale": _WHY}))
    sha = _git(a.repo, "rev-parse", "HEAD")
    assert sha != head, final["result"]
    work, line = _trace(a), landed_line(a.repo, a.data, base=head, target=sha, running=False)
    if verdict == "PASS":
        assert work == {} and _trace_events(a) == [] and line == "", (work, line)
        assert "landed" not in (read_json_dict(a.data / COUNTER_REL) or {})
        return
    assert card_line(work) == ('Review: FAIL or no verdict 1× (latest: critical findings) · author continued 1× '
                               f'(latest: accepted — "{_WHY}") · landed over it: 1 commit'), work
    assert len(_trace_events(a)) == 1 and read_json_dict(a.data / COUNTER_REL)["count"] == 1
    assert line.startswith(f"Committed over a FAIL or no verdict: {sha[:12]} (review FAIL: critical findings; "
                           "author continued: "), line


def test_a_new_failing_review_after_a_collected_fail_counts_on_its_own(author, monkeypatch):
    """A call that collected an already counted FAIL leaves that attempt on the context; a real review_change that
    fails afterwards in the same task is a new outcome and counts (REV6K N1): only a collecting call skips."""
    from ouroboros.review_overrides import COUNTER_REL
    from ouroboros.utils import read_json_dict
    from tests.review_pool_rosters import pool_roster, pool_seat, set_review_pool

    a = author
    _failing_seats(a)
    thread = _commit(a, {})
    assert a.reviewer.sent["m1"].wait(60) and a.reviewer.preparing_m2.wait(60)
    write_owner_message(a.data, "Status?", TASK)
    _join(thread)
    _read_mail(a)
    a.reviewer.release()
    until(lambda: len(a.reviewer.read) == 2)
    until(lambda: _notices(a))
    _read_mail(a)
    for _ in range(2):  # the same unchanged call collects the settled FAIL at $0, twice
        again = {}
        _join(_commit(a, again))
        assert again["result"].startswith("Review outcome returned before commit."), again["result"]
    assert len(_trace_events(a)) == 1 and getattr(a.ctx, "_pending_review_attempt", None) is not None
    set_review_pool(monkeypatch, pool_roster(pool_seat("first", "test/m1", delivery="native"),
                                             pool_seat("second", "test/m2", delivery="native")))
    _git(a.repo, "add", "change.py")
    out = {}
    _join(_review_change(a, out))
    assert _payload(out["result"]).get("aggregate") == "FAIL", out["result"][:300]
    assert _trace(a)["count"] == 2 and len(_trace_events(a)) == 2, _trace(a)
    assert read_json_dict(a.data / COUNTER_REL)["count"] == 2


def _left_open(a, verdict_seat_first=False):
    """A commit call the owner's message ends while the wave is open; returns that call's result text. With
    ``verdict_seat_first`` the counted seat m1's answer has landed in the attempt (its custody closed) first."""
    from ouroboros import review_custody

    first = {}
    thread = _commit(a, first)
    assert a.reviewer.sent["m1"].wait(60) and a.reviewer.preparing_m2.wait(60)
    if verdict_seat_first:  # as _open_uncertain_wave(feedback=True): m2 is still preparing
        with review_custody._ACTIVE_LOCK:
            entry = next(e for e in review_custody._ACTIVE.values() if e.recovery_binding.get("slot_id") == "first")
        a.reviewer.gates["m1"].set()
        assert entry.event.wait(60)
        until(lambda: entry.key not in review_custody._ACTIVE)
    write_owner_message(a.data, "Status?", TASK)
    _join(thread)
    _read_mail(a)
    return first["result"]


def test_a_fail_read_back_after_its_wave_settled_counts_once_when_the_author_goes_on_over_it(author):
    """A wave handed back open settles FAIL; the author restages other bytes, reads it back by its reference (a
    read-only collection, no new count) and goes on over it: that decision counts the FAIL once, loudly (REV6C C1a)."""
    from ouroboros.review_overrides import COUNTER_REL, card_line, landed_line
    from ouroboros.utils import read_json_dict

    a = author
    _failing_seats(a)
    head = _git(a.repo, "rev-parse", "HEAD")
    first_ref = _payload(_left_open(a))["review_reference"]
    a.reviewer.release()
    until(lambda: len(a.reviewer.read) == 2)
    until(lambda: _notices(a))
    _read_mail(a)
    (a.repo / "change.py").write_text("value = 3\n", encoding="utf-8")
    _git(a.repo, "add", "change.py")
    read = {}
    _join(_commit(a, read, paths=(), message="", review_reference=first_ref))
    assert read["result"].startswith("Review outcome already settled, returned read-only:"), read["result"][:200]
    assert _trace(a) == {} and _trace_events(a) == [], "reading an outcome back is no decision"
    final = {}
    _join(_commit(a, final, message="Change value v3", paths=("change.py",),
                  review_reference=_payload(read["result"])["review_reference"],
                  author_disposition={"disposition": "accepted", "rationale": _WHY}))
    sha = _git(a.repo, "rev-parse", "HEAD")
    assert sha != head, final["result"]
    assert card_line(_trace(a)) == ('Review: FAIL or no verdict 1× (latest: critical findings) · author continued 1× '
                                    f'(latest: accepted — "{_WHY}") · landed over it: 1 commit'), _trace(a)
    assert len(_trace_events(a)) == 1 and read_json_dict(a.data / COUNTER_REL)["count"] == 1
    assert "(review FAIL: critical findings; " in landed_line(a.repo, a.data, base=head, target=sha, running=False)


def test_going_on_over_an_open_wave_with_a_counted_fail_names_that_fail_and_counts_it_once(author):
    """One counted seat answered FAIL while the other still prepares; the owner's message ends the wait and the author
    continues at once: the record is still open, yet the decision goes over that FAIL and counts it (REV6C C1b)."""
    from ouroboros.review_overrides import COUNTER_REL, landed_line
    from ouroboros.utils import read_json_dict

    a = author
    _failing_seats(a)
    head = _git(a.repo, "rev-parse", "HEAD")
    result = _left_open(a, verdict_seat_first=True)
    assert "explicitly continue now with review_reference and author_disposition" in result, result[:300]
    final = {}
    _join(_commit(a, final, review_reference=_payload(result)["review_reference"],
                  author_disposition={"disposition": "accepted", "rationale": _WHY}))
    sha = _git(a.repo, "rev-parse", "HEAD")
    assert sha != head, final["result"]
    work = _trace(a)
    assert (work["count"], work["latest"]["reason"], work["continued"]["latest"]["reason"]) == (
        1, "critical_findings", "critical_findings"), work
    assert len(_trace_events(a)) == 1 and read_json_dict(a.data / COUNTER_REL)["count"] == 1
    assert "(review FAIL: critical findings; " in landed_line(a.repo, a.data, base=head, target=sha, running=False)


def test_a_settled_fail_collected_under_a_new_attempt_is_not_counted_again_by_its_first_reference(author):
    """The same unchanged call collects a settled FAIL as a new attempt and counts it; collecting it again by the
    first reference, whose attempt was handed back open, counts nothing new (REV6C A1)."""
    from ouroboros.review_overrides import COUNTER_REL
    from ouroboros.utils import read_json_dict

    a = author
    _failing_seats(a)
    first_ref = _payload(_left_open(a))["review_reference"]
    a.reviewer.release()
    until(lambda: len(a.reviewer.read) == 2)
    until(lambda: _notices(a))
    _read_mail(a)
    _join(_commit(a, {}))
    assert _trace(a)["count"] == 1 and len(_trace_events(a)) == 1
    _git(a.repo, "add", "change.py")
    again = {}
    _join(_commit(a, again, review_reference=first_ref))
    assert _trace(a)["count"] == 1 and len(_trace_events(a)) == 1, again["result"][:300]
    assert read_json_dict(a.data / COUNTER_REL)["count"] == 1


def test_a_panel_fail_behind_a_failed_check_is_named_and_counted_when_the_author_goes_on_over_it(author, monkeypatch):
    """A free check fails ahead of the panel (counted then); the panel's wave is handed back open and settles FAIL;
    the author fixes the bytes, reads it back and goes on: that panel FAIL is named and counted once, not hidden behind
    the check's reason (REV6K3 K3-1)."""
    from ouroboros.review_overrides import COUNTER_REL, landed_line
    from ouroboros.tools import review
    from ouroboros.utils import read_json_dict

    a = author
    _failing_seats(a)
    prepare, calls = review._prepare_unified_review, []

    def with_failed_check(ctx, *args, **kwargs):
        if not calls:  # as _prepare_unified_review does when the preflight finds something
            calls.append(True)
            ctx._last_review_block_reason = "preflight"
            assert review._handle_review_block_or_warning(ctx, "PREFLIGHT: the version carriers disagree", "") is None
        return prepare(ctx, *args, **kwargs)

    monkeypatch.setattr(review, "_prepare_unified_review", with_failed_check)
    head = _git(a.repo, "rev-parse", "HEAD")
    first_ref = _payload(_left_open(a))["review_reference"]
    assert (_trace(a)["count"], _trace(a)["latest"]["reason"]) == (1, "preflight")
    a.reviewer.release()
    until(lambda: len(a.reviewer.read) == 2)
    until(lambda: _notices(a))
    _read_mail(a)
    (a.repo / "change.py").write_text("value = 3\n", encoding="utf-8")
    _git(a.repo, "add", "change.py")
    read = {}
    _join(_commit(a, read, paths=(), message="", review_reference=first_ref))
    final = {}
    _join(_commit(a, final, message="Change value v3", paths=("change.py",),
                  review_reference=_payload(read["result"])["review_reference"],
                  author_disposition={"disposition": "accepted", "rationale": _WHY}))
    sha = _git(a.repo, "rev-parse", "HEAD")
    assert sha != head, final["result"]
    work = _trace(a)
    assert (work["count"], work["latest"]["reason"], work["continued"]["latest"]["reason"]) == (
        2, "critical_findings", "critical_findings"), work
    assert len(_trace_events(a)) == 2 and read_json_dict(a.data / COUNTER_REL)["count"] == 2
    assert "(review FAIL: critical findings; " in landed_line(a.repo, a.data, base=head, target=sha, running=False)

