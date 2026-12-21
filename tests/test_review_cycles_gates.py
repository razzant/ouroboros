"""Max-Review-Cycles semantics on the commit gate and skill review (Δ5/Δ6;
owner decisions Q12/Q16/Q17/Q22/Q23).

Contract under test:
* blocked commit attempts are TYPED (verdict vs infra) at record time;
* the paid fact is recorded at dispatch on the attempt ledger and survives the
  terminal merge; the counts are derived from it (P7): code review one allowance
  per work across its checkouts, copies, repositories and Continue episodes
  (owner 2A), and its typed fact is what the mind is shown;
* the free-cycle gate runs BEFORE advisory freshness: a spent allowance is a
  free replay marker (typed event, the outcome returns, no paid dispatch); a
  verdict never refuses an identical resubmission;
* skill review: panel-contract fingerprint, per-key paid-cycle counting,
  $0 replay of an identical substantive verdict, typed exhaustion refusal,
  and the Max-Review-Cycles facts on terminal history rows.
"""

from __future__ import annotations

import json
import pathlib
import types

import pytest

from tests.test_git_review_preflight_gate import candidate  # noqa: F401


REPO = pathlib.Path(__file__).resolve().parents[1]
KEY = "OUROBOROS_REVIEW_MAX_CYCLES"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(KEY, raising=False)
    yield


# ---------------------------------------------------------------------------
# Block-row classification at record time (Δ5.1)


def test_classify_review_block_verdict_vs_infra():
    from ouroboros.tools.commit_gate import classify_review_block

    # Triad critical findings = verdict.
    assert classify_review_block(
        triad_blocked=True, triad_block_reason="critical_findings",
        scope_blocked=False,
    ) == "verdict"
    # Triad fit/quorum/transport = infra.
    for reason in ("fixed_overflow", "review_quorum", "infra_failure"):
        assert classify_review_block(
            triad_blocked=True, triad_block_reason=reason, scope_blocked=False,
        ) == "infra"
    # Scope: a RESPONDED actor row that blocked on critical findings = verdict …
    responded = {"raw_results": [
        {"status": "responded", "critical_findings": [{"item": "x"}]},
    ]}
    assert classify_review_block(
        triad_blocked=False, triad_block_reason="", scope_blocked=True,
        scope_raw_result=responded,
    ) == "verdict"
    # … while sub-floor / overflow / error scope blocks are infra.
    for status in ("sub_floor", "fixed_overflow", "error", "empty_response", "parse_failure"):
        infra_rows = {"raw_results": [{"status": status, "critical_findings": []}]}
        assert classify_review_block(
            triad_blocked=False, triad_block_reason="", scope_blocked=True,
            scope_raw_result=infra_rows,
        ) == "infra"
    # A verdict on EITHER side wins even when the other side infra-blocked.
    assert classify_review_block(
        triad_blocked=True, triad_block_reason="review_quorum",
        scope_blocked=True, scope_raw_result=responded,
    ) == "verdict"


def test_finalize_blocked_review_records_block_class(tmp_path, monkeypatch):
    """git.py's blocked finalizer stamps the typed class on the durable row."""
    import ouroboros.tools.git as git_mod
    from ouroboros.review_state import load_state, make_repo_key

    monkeypatch.setattr(git_mod, "run_cmd", lambda *a, **k: "")
    ctx = types.SimpleNamespace(
        repo_dir=tmp_path, drive_root=tmp_path, task_id="t1", task_metadata={},
        _current_review_tool_name="commit_reviewed",
        _last_triad_models=[], _last_scope_model="",
        _last_triad_raw_results=[], _last_scope_raw_result={},
        _review_degraded_reasons=[],
    )
    git_mod._finalize_blocked_review(
        ctx, "msg", 0.0,
        combined_msg="blocked", block_reason="critical_findings",
        combined_findings=[{"item": "x", "reason": "r", "severity": "critical"}],
        pre_fingerprint={"fingerprint": "fp"}, post_fingerprint={"fingerprint": "fp"},
        block_class="verdict",
    )
    state = load_state(pathlib.Path(tmp_path))
    rows = state.filter_attempts(repo_key=make_repo_key(pathlib.Path(tmp_path)))
    assert rows and rows[-1].block_class == "verdict"
    assert rows[-1].root_task_id == "t1"  # ctx.task_id is its own root
    assert rows[-1].phase == "blocking_review", "a reviewer's refusal keeps its phase"


def test_an_owner_stop_is_named_by_its_cause_never_as_a_review_refusal(tmp_path, monkeypatch):
    """The owner's stop of a commit review: its cause in words, its own phase and continuation
    source, and no commit. Neither the stop nor a blocked review asks a model about the findings or turns them into
    obligations or debt: each attempt and its continuation keep the findings exactly as the reviewers gave them, and
    the state file gains no obligation or debt key."""
    import ouroboros.cancel_intents as intents
    import ouroboros.tools.git as git_mod
    from ouroboros import llm, review_custody
    from ouroboros.review_state import _STATE_RELPATH, load_state, make_repo_key
    from ouroboros.task_continuation import load_review_continuation

    ctx = types.SimpleNamespace(drive_root=tmp_path, task_id="t1")
    assert review_custody.review_stop_cause(ctx) == "" and not review_custody.review_retry_cancelled(ctx)
    monkeypatch.setattr(intents, "cancel_pending", lambda root, task, **k: task == "t1")
    assert review_custody.review_stop_cause(ctx) == "stopped" and review_custody.review_retry_cancelled(ctx)
    monkeypatch.setattr(intents, "cancel_pending", lambda *a, **k: (_ for _ in ()).throw(OSError("unreadable")))
    assert review_custody.review_stop_cause(ctx) == "stop_unreadable" and review_custody.review_retry_cancelled(ctx)
    assert set(review_custody.REVIEW_STOP_WORDS) == {"stopped", "owner_deadline", "stop_unreadable"}
    assert "owner" not in review_custody.REVIEW_STOP_WORDS["stopped"], "a stop is not always the owner's"

    monkeypatch.setattr(git_mod, "run_cmd", lambda *a, **k: "")
    monkeypatch.setattr(llm.LLMClient, "chat", lambda *a, **k: pytest.fail("no model is asked about the findings"))
    findings = [{"item": "x", "reason": "r", "severity": "critical", "verdict": "FAIL"},
                {"item": "bug_x", "reason": "the same root cause, worded by another seat", "severity": "critical",
                 "verdict": "FAIL"}]
    cases = (("t-stop", "owner_stopped", "owner_control", "owner_stopped"),
             ("t-refused", "critical_findings", "blocking_review", "blocked_review"))
    for task, reason, phase, _source in cases:
        work = types.SimpleNamespace(
            repo_dir=tmp_path, drive_root=tmp_path, task_id=task, task_metadata={},
            _current_review_tool_name="commit_reviewed", _last_triad_models=[], _last_scope_model="",
            _last_triad_raw_results=[], _last_scope_raw_result={}, _review_degraded_reasons=[])
        returned = git_mod._finalize_blocked_review(
            work, "msg", 0.0, combined_msg=f"{reason} words", block_reason=reason, combined_findings=list(findings),
            pre_fingerprint={"fingerprint": "fp"}, post_fingerprint={"fingerprint": "fp"}, block_class="verdict",
            phase=phase)
        assert returned == f"{reason} words"
    rows = {row.task_id: row for row in load_state(pathlib.Path(tmp_path)).filter_attempts(
        repo_key=make_repo_key(pathlib.Path(tmp_path)))}
    for task, reason, phase, source in cases:
        assert (rows[task].phase, rows[task].block_reason, rows[task].status) == (phase, reason, "blocked")
        assert rows[task].critical_findings == findings and rows[task].obligation_ids == []
        continuation = load_review_continuation(pathlib.Path(tmp_path), task)
        assert continuation.source == source and continuation.critical_findings == findings
        assert continuation.obligation_ids == [] and continuation.open_obligations == []
    saved = json.loads((pathlib.Path(tmp_path) / _STATE_RELPATH).read_text(encoding="utf-8"))
    for key in ("open_obligations", "next_obligation_seq", "commit_readiness_debts", "next_commit_readiness_debt_seq"):
        assert key not in saved, key


# ---------------------------------------------------------------------------
# Paid-at-dispatch on the ledger (Δ5 paid + merge semantics, Q23 root scoping)


def test_paid_fact_survives_terminal_merge_and_roundtrip(tmp_path):
    from ouroboros.review_state import (
        CommitAttemptRecord,
        load_state,
        make_repo_key,
        update_state,
        _utc_now,
    )

    repo_key = make_repo_key(pathlib.Path(tmp_path))

    def _record(state, **kw):
        base = dict(
            ts=_utc_now(), commit_message="m", repo_key=repo_key,
            tool_name="commit_reviewed", task_id="t1", attempt=1,
        )
        base.update(kw)
        state.record_attempt(CommitAttemptRecord(**base))

    # Dispatch-time row: paid recorded on the in-flight marker.
    update_state(pathlib.Path(tmp_path), lambda s: _record(
        s, status="reviewing", phase="review", paid=True,
        rebuttal_sha256="r" * 64, review_contract_fingerprint="c" * 64,
        root_task_id="root-1", pre_review_fingerprint="fp-1",
    ))
    # Terminal update on the SAME attempt does not pass paid — the merge must
    # keep it (a terminal row must never launder the spend).
    update_state(pathlib.Path(tmp_path), lambda s: _record(
        s, status="blocked", phase="blocking_review",
        block_reason="critical_findings", block_class="verdict",
        pre_review_fingerprint="fp-1",
    ))
    state = load_state(pathlib.Path(tmp_path))
    row = state.filter_attempts(repo_key=repo_key)[-1]
    assert row.status == "blocked" and row.paid is True
    assert row.block_class == "verdict"
    assert row.rebuttal_sha256 == "r" * 64
    assert row.review_contract_fingerprint == "c" * 64
    assert row.root_task_id == "root-1"
    # And all of it survives the JSON roundtrip (save happened in update_state).
    reloaded = load_state(pathlib.Path(tmp_path)).filter_attempts(repo_key=repo_key)[-1]
    assert (reloaded.paid, reloaded.block_class, reloaded.root_task_id) == (True, "verdict", "root-1")


def test_record_commit_attempt_reviewing_lands_paid_on_the_ledger(tmp_path):
    """Behavior test for the dispatch seam (wording-1): driving the REAL
    recorder with the reviewing-row kwargs must land paid/rebuttal/contract/
    root facts on the durable ledger, and the ceiling counter must see them."""
    from ouroboros.review_state import load_state, make_repo_key
    from ouroboros.tools.commit_gate import (
        _record_commit_attempt,
        count_paid_review_cycles,
    )

    ctx = types.SimpleNamespace(
        repo_dir=tmp_path, drive_root=tmp_path, task_id="t-1",
        task_metadata={"root_task_id": "root-9"},
        _current_review_tool_name="commit_reviewed",
    )
    _record_commit_attempt(
        ctx, "msg", "reviewing",
        duration_sec=0.0, phase="review",
        pre_review_fingerprint="fp-1", fingerprint_status="pending",
        paid=True, rebuttal_sha256="r" * 64, review_contract_fingerprint="c" * 64,
    )
    row = load_state(pathlib.Path(tmp_path)).filter_attempts(
        repo_key=make_repo_key(pathlib.Path(tmp_path)))[-1]
    assert row.status == "reviewing" and row.paid is True
    assert row.rebuttal_sha256 == "r" * 64
    assert row.review_contract_fingerprint == "c" * 64
    assert row.root_task_id == "root-9"
    # The pool no longer reads it (owner 2A), but the row still pins its budget owner: the allowance's checkout
    # breakdown, and the key a rollback to per-repository pools reads.
    assert row.review_budget_repo_key == str(pathlib.Path(tmp_path).resolve())
    assert count_paid_review_cycles(ctx, root_task_id="root-9") == 1


def test_stage_cycle_free_gate_runs_before_preflight_gate():
    """Order pin: the free Max-Review-Cycles gate precedes the preflight/tests
    gate, which precedes the paid dispatch."""
    import inspect

    from ouroboros.tools import git_review_cycle

    source = inspect.getsource(git_review_cycle._reviewed_stage_cycle)  # the cycle body under the panel
    assert source.index("_free_cycle_gate(") < source.index("_preflight_and_tests_gate(")
    assert source.index("_preflight_and_tests_gate(") < source.index("_run_parallel_review(")


def test_resolve_root_task_id_ignores_the_followup_chain():
    """machine-3 decision: a follow-up task is a FRESH root for the ceiling —
    origin_root_task_id (the follow-up chain marker) is deliberately not
    honored."""
    from ouroboros.tools.commit_gate import resolve_root_task_id

    followup = types.SimpleNamespace(
        task_metadata={"origin_root_task_id": "old-root", "origin_task_id": "old-task"},
        task_id="f-1",
    )
    assert resolve_root_task_id(followup) == "f-1"
    subtask = types.SimpleNamespace(
        task_metadata={"root_task_id": "tree-root", "origin_root_task_id": "old-root"},
        task_id="child-1",
    )
    assert resolve_root_task_id(subtask) == "tree-root"


def _paid_row(drive, tool, root, attempt, *, repo, task=None, record="", started=""):
    from ouroboros.review_state import CommitAttemptRecord, make_repo_key, update_state, _utc_now

    update_state(pathlib.Path(drive), lambda state: state.attempts.append(CommitAttemptRecord(
        ts=_utc_now(), commit_message="wave", status="reviewed", repo_key=make_repo_key(pathlib.Path(repo)),
        tool_name=tool, task_id=task or root, root_task_id=root, attempt=attempt, phase="review_only", paid=True,
        review_retry_key=f"{tool}-{root}-{attempt}", review_record_id=record, started_ts=started)))


def test_code_review_spends_one_allowance_per_work_and_result_and_skill_waves_keep_their_own(tmp_path):
    """Owner 2A (28.11): ``review_change`` and the commit gate (its alias included) spend ONE allowance of a work in
    every checkout, copy and repository it reviews (a hand-made clone, a snapshot sharing no history), and two real
    legacy waves that differ only by their checkout stay two; another work on the same repository, and the work's
    result and skill waves, are other pools."""
    from ouroboros.tools.commit_gate import count_paid_review_cycles

    repo, clone, snapshot = tmp_path / "repo", tmp_path / "clone", tmp_path / "snapshot"
    for path in (repo, clone, snapshot):
        (path / ".git").mkdir(parents=True)
    for attempt, tool in enumerate(("commit_reviewed", "vcs_commit_reviewed", "review_change",
                                    "review_result", "review_result", "review_skill"), 1):
        _paid_row(tmp_path, tool, "root-1", attempt, repo=repo)
    for checkout in (clone, snapshot):  # same tool, task, number and retry key: only the checkout tells them apart
        _paid_row(tmp_path, "review_change", "root-1", 9, repo=checkout)
    _paid_row(tmp_path, "commit_reviewed", "root-2", 1, repo=repo)

    def paid(tool, root="root-1", checkout=repo):
        ctx = types.SimpleNamespace(repo_dir=checkout, drive_root=tmp_path, task_id=root, _current_review_tool_name=tool)
        return count_paid_review_cycles(ctx, root_task_id=root)

    assert {paid(tool, checkout=checkout) for tool in ("commit_reviewed", "vcs_commit_reviewed", "review_change")
            for checkout in (repo, clone, snapshot)} == {5}
    assert paid("review_change", root="root-2") == 1 and paid("commit_reviewed", root="root-3") == 0
    assert (paid("review_result"), paid("review_skill")) == (2, 1)
    assert paid("review_result", checkout=clone) == 2  # a root's result allowance, wherever the material lives


def test_the_wave_after_the_cap_is_refused_in_every_checkout_of_the_work_and_says_where_it_went(tmp_path, monkeypatch):
    """The ceiling counts the work (owner 2A): the commit panel's held wave is kept across checkouts; at the cap the
    next code wave is refused in each checkout, one it never reviewed included, a child's wave in its own copy
    counting for its root; the refusal carries the work-wide fact and says when THIS checkout was never reviewed,
    with no path or breakdown in its words (a ``{`` in a folder name cannot reach the JSON after them); an
    independent work on the same repository keeps its own count."""
    from ouroboros.tools.commit_gate import check_review_cycles_ceiling

    monkeypatch.setenv(KEY, "3")
    body, clone, child_copy, fresh = (tmp_path / name for name in ("body", "clone", "child-copy", "fresh{copy}"))
    for path in (body, clone, child_copy, fresh):
        (path / ".git").mkdir(parents=True)
    _paid_row(tmp_path, "commit_reviewed", "root-1", 1, repo=body)
    _paid_row(tmp_path, "review_change", "root-1", 2, repo=clone)
    _paid_row(tmp_path, "commit_reviewed", "root-2", 1, repo=body)  # an independent work on the same repository

    def ceiling(checkout, root="root-1", held=0):
        ctx = types.SimpleNamespace(repo_dir=checkout, drive_root=tmp_path, task_id=root,
                                    _current_review_tool_name="review_change")
        return check_review_cycles_ceiling(ctx, root_task_id=root, held=held)

    assert ceiling(fresh) is None  # 2 of 3
    kept = ceiling(fresh, held=1)
    assert kept["held"] == 1 and "kept for the commit panel" in kept["message"], kept
    _paid_row(tmp_path, "review_change", "root-1", 3, repo=child_copy, task="child-1")  # a child's own copy
    for checkout in (body, clone, child_copy, fresh):
        refused = ceiling(checkout)
        assert (refused["cycles_paid"], refused["allowance"]["paid"], refused["allowance"]["remaining"]) == (3, 3, 0)
        assert "code review by this work (root root-1)" in refused["message"], refused["message"]
        assert "share one allowance across every checkout, copy and repository" in refused["message"]
    never, here = ceiling(fresh), ceiling(body)
    assert never["allowance"]["checkout_paid"] == 0, never
    assert "; this checkout had no paid code review in this work" in never["message"]
    assert "{" not in never["message"] and "by checkout" not in never["message"], never["message"]
    assert never["allowance"]["checkout"] == str(fresh.resolve())  # the path is the fact's alone
    assert here["allowance"]["checkout_paid"] == 1 and "had no paid code review" not in here["message"]
    assert not any(str(path.resolve()) in here["message"] for path in (body, clone, child_copy)), here["message"]
    assert here["allowance"]["by_checkout"] == {str(path.resolve()): 1 for path in (body, clone, child_copy)}
    assert here["allowance"]["by_root"] == {"root-1": 3}
    assert ceiling(body, root="root-2") is None  # the independent work: 1 of 3


def test_the_allowance_fact_counts_from_the_first_review_names_unread_states_and_keeps_counting_unlimited(
        tmp_path, monkeypatch):
    """The typed fact the mind is shown (owner 2A): a known empty work reads zero; each paid wave shows with the
    effective setting and its source; an attempt state that cannot be read is named (the count a floor, never a
    silent zero); ``unlimited`` refuses nothing and still counts; other kinds of review and an unknown root have none."""
    from ouroboros.review_cycles import allowance_field, code_review_allowance
    from ouroboros.review_state import _STATE_RELPATH
    from ouroboros.tools.commit_gate import check_review_cycles_ceiling

    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    ctx = types.SimpleNamespace(repo_dir=repo, drive_root=tmp_path, task_id="root-1",
                                _current_review_tool_name="review_change")
    empty = code_review_allowance(ctx, "root-1")
    assert (empty["paid"], empty["cap"], empty["cap_source"], empty["by_checkout"]) == (0, 2, "shipped_default", {})
    assert "floor" not in empty and "unread" not in empty and "lineage" not in empty
    _paid_row(tmp_path, "review_change", "root-1", 1, repo=repo)
    monkeypatch.setenv(KEY, "5")
    assert code_review_allowance(ctx, "root-1") == {
        "scope": "work", "root_task_id": "root-1", "continues": [], "paid": 1, "cap": 5, "cap_source": "owner_setting",
        "remaining": 4, "by_checkout": {str(repo.resolve()): 1}, "by_root": {"root-1": 1},
        "checkout": str(repo.resolve()), "checkout_paid": 1}
    assert allowance_field(ctx, "root-1", "review_change") == {"code_review_allowance": code_review_allowance(ctx, "root-1")}
    torn = tmp_path / "torn-drive"
    (torn / _STATE_RELPATH).parent.mkdir(parents=True)
    (torn / _STATE_RELPATH).write_text("{not json", encoding="utf-8")
    reader = types.SimpleNamespace(repo_dir=repo, drive_root=torn, task_id="root-1",
                                   task_metadata={"budget_drive_root": str(tmp_path)})
    floor = code_review_allowance(reader, "root-1")
    assert (floor["paid"], floor["floor"], floor["unread"]) == (1, True, [{"source": "attempt_state", "at": str(torn)}])
    assert "lineage" not in floor, floor
    monkeypatch.setenv(KEY, "unlimited")
    for attempt in range(2, 9):
        _paid_row(tmp_path, "commit_reviewed", "root-1", attempt, repo=repo)
    assert check_review_cycles_ceiling(ctx, root_task_id="root-1") is None
    unlimited = code_review_allowance(ctx, "root-1")
    assert (unlimited["paid"], unlimited["cap"], unlimited["remaining"]) == (8, "unlimited", "unlimited")
    monkeypatch.setenv(KEY, "5")  # a work already past a lowered cap (no grandfathering): nothing left, never negative
    over = check_review_cycles_ceiling(ctx, root_task_id="root-1")
    assert (over["cycles_paid"], over["allowance"]["remaining"]) == (8, 0) and "8 of 5" in over["message"], over
    assert code_review_allowance(ctx, "root-1", "review_result") is None
    assert code_review_allowance(ctx, "", "review_change") is None
    assert allowance_field(ctx, "root-1", "review_skill") == {}


def test_an_unread_source_never_proves_that_a_checkout_was_never_reviewed(tmp_path, monkeypatch):
    """RQ2 A4: with every source read, a checkout holding none of the work's paid waves is said to have had none.
    When an attempt state cannot be read (torn, or valid JSON of another shape) or a retained drive's placement
    cannot be checked, the count is a floor naming that source, and the words only say that none was found in the
    states that could be read; the refusal itself still stands on the known count."""
    import errno
    import ouroboros.source_retention as source_retention
    from ouroboros.review_state import _STATE_RELPATH
    from ouroboros.tools.commit_gate import check_review_cycles_ceiling

    monkeypatch.setenv(KEY, "1")
    body, fresh = tmp_path / "body", tmp_path / "fresh"
    for path in (body, fresh):
        (path / ".git").mkdir(parents=True)
    _paid_row(tmp_path, "review_change", "root-1", 1, repo=body)
    certain, uncertain = ("; this checkout had no paid code review in this work",
                          "; no paid code review of this checkout was found in the states that could be read")

    def refusal(drive):
        return check_review_cycles_ceiling(types.SimpleNamespace(
            repo_dir=fresh, drive_root=drive, task_id="root-1", _current_review_tool_name="commit_reviewed",
            task_metadata={"budget_drive_root": str(tmp_path)}), root_task_id="root-1")

    read = refusal(tmp_path)
    assert certain in read["message"] and uncertain not in read["message"], read["message"]
    assert "floor" not in read["allowance"] and "unread" not in read["allowance"], read["allowance"]
    for name, text in (("torn", "{not json"), ("other-shape", "[]")):
        drive = tmp_path / name
        (drive / _STATE_RELPATH).parent.mkdir(parents=True)
        (drive / _STATE_RELPATH).write_text(text, encoding="utf-8")
        partial = refusal(drive)
        assert (partial["cycles_paid"], partial["allowance"]["checkout_paid"], partial["allowance"]["floor"]) == (1, 0, True)
        assert partial["allowance"]["unread"] == [{"source": "attempt_state", "at": str(drive)}], partial["allowance"]
        assert uncertain in partial["message"] and certain not in partial["message"], partial["message"]
    hidden = tmp_path / "task_drives" / "root-1"
    hidden.mkdir(parents=True)
    real_child = source_retention.retained_child_root

    def unchecked(canonical, path, task_id="", **kwargs):
        if pathlib.Path(path).name == "root-1" and pathlib.Path(path).parent.name == "task_drives":
            raise OSError(errno.EIO, "placement unreadable")
        return real_child(canonical, path, task_id, **kwargs)

    monkeypatch.setattr(source_retention, "retained_child_root", unchecked)
    placed = refusal(tmp_path)
    assert placed["allowance"]["floor"] is True and uncertain in placed["message"], placed
    assert [gap["source"] for gap in placed["allowance"]["unread"]] == ["retained_drive"], placed["allowance"]
    assert pathlib.Path(placed["allowance"]["unread"][0]["at"]).resolve() == hidden.resolve()


def test_a_row_naming_no_repository_is_an_unknown_checkout_never_a_path_under_the_current_directory(
        tmp_path, monkeypatch):
    """RQ2 A2: a paid row of the work that names no repository (the legacy sentinel, or an empty key) counts for the
    work under the unknown checkout, never under a path built from the reader's current directory, and leaves
    "never reviewed" unproven for a checkout without other waves; without such a row the claim stands."""
    from ouroboros.review_cycles import UNKNOWN_CHECKOUT, code_review_allowance
    from ouroboros.review_state import CommitAttemptRecord, update_state
    from ouroboros.tools.commit_gate import check_review_cycles_ceiling

    monkeypatch.setenv(KEY, "1")
    body, fresh, elsewhere = (tmp_path / name for name in ("body", "fresh", "elsewhere"))
    for path in (body, fresh):
        (path / ".git").mkdir(parents=True)
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)  # what an old reader resolved a nameless row against
    _paid_row(tmp_path, "review_change", "root-1", 1, repo=body)
    ctx = types.SimpleNamespace(repo_dir=fresh, drive_root=tmp_path, task_id="root-1",
                                _current_review_tool_name="commit_reviewed")
    named = check_review_cycles_ceiling(ctx, root_task_id="root-1")
    assert "; this checkout had no paid code review in this work" in named["message"], named["message"]
    assert "checkout_unknown" not in named["allowance"], named["allowance"]
    for attempt, key in ((1, "__legacy_current_repo__"), (2, "")):
        update_state(tmp_path, lambda state: state.attempts.append(CommitAttemptRecord(
            ts="2026-10-01T00:00:00+00:00", started_ts=f"2026-10-01T0{attempt}:00:00+00:00", commit_message="legacy",
            status="reviewed", repo_key=key, tool_name="commit_reviewed", task_id="root-1", root_task_id="root-1",
            attempt=attempt, paid=True)))
    fact = code_review_allowance(ctx, "root-1")
    assert (fact["paid"], fact["checkout_unknown"], fact["checkout_paid"]) == (3, 2, 0), fact
    assert fact["by_checkout"] == {str(body.resolve()): 1, UNKNOWN_CHECKOUT: 2}, fact["by_checkout"]
    assert not any(str(elsewhere.resolve()) in key for key in fact["by_checkout"]), fact["by_checkout"]
    unknown = check_review_cycles_ceiling(ctx, root_task_id="root-1")
    assert "had no paid code review in this work" not in unknown["message"], unknown["message"]
    assert "; no paid code review of this checkout was found in the states that could be read" in unknown["message"]


def test_one_wave_is_counted_once_however_many_drives_hold_its_row(tmp_path):
    """A task's fork can hold a copy of a numbered attempt beside the drive that owns it: the wave's record is its
    identity, so the copy adds nothing, while a second paid send that reuses the local number stays a second wave."""
    from ouroboros.tools.commit_gate import count_paid_review_cycles

    repo, canonical = tmp_path / "repo", tmp_path / "data"
    (repo / ".git").mkdir(parents=True)
    fork = canonical / "state" / "headless_tasks" / "root-1" / "data"
    fork.mkdir(parents=True)
    ctx = types.SimpleNamespace(repo_dir=repo, drive_root=fork, task_id="root-1", _current_review_tool_name="commit_reviewed",
                                task_metadata={"budget_drive_root": str(canonical)})

    def paid():
        return count_paid_review_cycles(ctx, root_task_id="root-1")

    _paid_row(canonical, "commit_reviewed", "root-1", 1, repo=repo, record="rl-one", started="2026-11-20T10:00:00+00:00")
    assert paid() == 1
    _paid_row(fork, "commit_reviewed", "root-1", 1, repo=repo, record="rl-one", started="2026-11-20T12:00:00+00:00")
    assert paid() == 1, "the same recorded wave, copied with another start time"
    _paid_row(fork, "commit_reviewed", "root-1", 1, repo=repo, record="rl-two", started="2026-11-21T10:00:00+00:00")
    assert paid() == 2, "another paid send under the same local number"
    for drive in (canonical, fork):  # rows older than their record id: an exact copy is one wave
        _paid_row(drive, "review_change", "root-1", 7, repo=repo, started="2026-11-19T10:00:00+00:00")
    assert paid() == 3


def test_a_canonical_note_stands_for_its_own_send_and_never_hides_another_one(tmp_path):
    """Local attempt numbers are per drive: two paid sends of one task can share a number and a retry key on the
    canonical drive and on its own drive. The canonical note of the own-drive send hides only that drive's row of it
    (and a copy of its record elsewhere), never the other send: two waves, not one and not three."""
    from ouroboros.review_cycles import note_paid_code_wave
    from ouroboros.review_state import make_repo_key
    from ouroboros.tools.commit_gate import count_paid_review_cycles

    repo, canonical, fork = tmp_path / "repo", tmp_path / "data", tmp_path / "fork"
    (repo / ".git").mkdir(parents=True)
    own = canonical / "state" / "headless_tasks" / "root-1" / "data"
    own.mkdir(parents=True)
    ctx = types.SimpleNamespace(repo_dir=repo, drive_root=own, task_id="root-1", _current_review_tool_name="commit_reviewed",
                                task_metadata={"budget_drive_root": str(canonical)})

    def paid():
        return count_paid_review_cycles(ctx, root_task_id="root-1")

    _paid_row(canonical, "commit_reviewed", "root-1", 1, repo=repo, record="rl-canonical", started="2026-11-20T10:00:00+00:00")
    _paid_row(own, "commit_reviewed", "root-1", 1, repo=repo, record="rl-own", started="2026-11-21T10:00:00+00:00")
    assert paid() == 2
    note_paid_code_wave(ctx, own, repo_key=make_repo_key(repo), tool_name="commit_reviewed", task_id="root-1", attempt=1)
    assert paid() == 2, "the note of the own-drive send hides no other send under its local number"
    _paid_row(fork, "commit_reviewed", "root-1", 1, repo=repo, record="rl-own", started="2026-11-21T12:00:00+00:00")
    ctx.drive_root = fork  # the caller's drive holds a copy of the noted send's record, with its own copy time
    assert paid() == 2, "a copy of the noted send's record is that send"


def test_a_paid_commit_wave_on_a_tasks_own_drive_stays_counted_after_that_drive_is_retired(tmp_path):
    """The paid stamp of a commit wave on a task's own drive leaves one canonical fact: a Continue successor still
    counts the wave once its predecessor's drive is retired, a parent counts its child's, and the fact is no attempt
    of the canonical drive."""
    from ouroboros.headless import prepare_task_drive
    from ouroboros.owner_continue import binding_sha
    from ouroboros.review_dispatch import invoke_review_paid_stamp
    from ouroboros.review_cycles import note_paid_code_wave
    from ouroboros.review_state import load_state, make_repo_key, update_state
    from ouroboros.task_custody import settle_child_drive
    from ouroboros.task_results import write_task_result
    from ouroboros.task_store import patch_document
    from ouroboros.tools import git
    from ouroboros.tools.commit_gate import count_paid_review_cycles

    repo, canonical = tmp_path / "repo", tmp_path / "data"
    (repo / ".git").mkdir(parents=True)

    def ctx(task, drive, root=None):
        return types.SimpleNamespace(repo_dir=repo, drive_root=drive, task_id=task, _current_review_tool_name="commit_reviewed",
                                     task_metadata={"budget_drive_root": str(canonical), "root_task_id": root or task})

    def buy(author, retry_key, reserved=False):
        author._current_review_retry_key = retry_key
        before = len(load_state(canonical).paid_code_waves)
        git._install_paid_dispatch_stamp(author, "candidate", 0.0, {"fingerprint": "fp-" + retry_key})
        if reserved:  # the ordinary branch: the row is reserved before its first send
            author._review_paid_stamp.reserve()
        invoke_review_paid_stamp(author._review_paid_stamp)
        assert len(load_state(canonical).paid_code_waves) == before + 1, "the paid stamp itself notes the wave"
        for _again in range(2):  # noting the same stamped wave again adds nothing
            note_paid_code_wave(author, author.drive_root, repo_key=make_repo_key(repo), tool_name="commit_reviewed",
                                task_id=author.task_id, attempt=1)

    def paid(reader):
        return count_paid_review_cycles(reader, root_task_id=reader.task_metadata["root_task_id"])

    drive = prepare_task_drive(canonical, "first", "empty")
    first = ctx("first", drive)
    buy(first, "wave-1")
    update_state(drive, lambda state: setattr(state.attempts[0], "review_record_id", "rl-wave-1"))  # as its settlement binds it
    assert paid(first) == 1, "its own row and the canonical fact are one wave"
    [fact] = load_state(canonical).paid_code_waves
    assert (fact["task_id"], fact["root_task_id"], fact["tool_name"]) == ("first", "first", "commit_reviewed")
    assert load_state(canonical).attempts == [], "the fact is no attempt of the canonical drive"

    write_task_result(canonical, "first", "failed", root_task_id="first", reason_code="llm_api_error", memory_mode="empty",
                      headless_child_drive_root=str(drive), budget_drive_root=str(canonical))
    write_task_result(canonical, "second", "running")
    binding = {"successor_task_id": "second", "predecessor_task_id": "first", "action_nonce": "review-continue"}
    patch_document(canonical, "second", lambda row: {**row, "metadata": {"continuation": {"predecessor_task_id": "first"}}})
    patch_document(canonical, "first", lambda row: {**row, "continued_by": {
        "successor_task_id": "second", "action_nonce": binding["action_nonce"], "binding": binding,
        "binding_sha256": binding_sha(binding), "state": "admitted"}})
    second = ctx("second", prepare_task_drive(canonical, "second", "empty"))
    assert paid(second) == 1
    held = settle_child_drive(canonical, "first", drive, live=lambda _task: False)
    assert held["reason"] == "related_work_active" and drive.is_dir(), held
    write_task_result(canonical, "second", "completed")
    assert settle_child_drive(canonical, "first", drive, live=lambda _task: False)["status"] == "removed"
    assert not drive.exists() and paid(second) == 1, "the wave outlives the drive it was bought on"

    child = ctx("child", prepare_task_drive(canonical, "child", "empty"), root="second")
    buy(child, "wave-2", reserved=True)
    assert paid(second) == paid(child) == 2, "a child's wave on its own drive is its tree's"
    assert paid(ctx("stranger", canonical)) == 0


@pytest.mark.parametrize("link", ["valid", "tampered", "missing"])
def test_a_continue_successor_inherits_the_waves_its_predecessors_spent_on_their_own_drives(tmp_path, monkeypatch, link):
    """The roots a recorded Continue chain leads from share the successor's pool, their commit-gate rows read on
    their own retained drives, in whatever checkout they were bought (owner 2A); a chain that is not proved, like
    any independent task, starts a fresh allowance."""
    from ouroboros.owner_continue import binding_sha
    from ouroboros.task_results import write_task_result
    from ouroboros.task_store import patch_document
    from ouroboros.tools.commit_gate import check_review_cycles_ceiling, count_paid_review_cycles

    monkeypatch.setenv(KEY, "2")
    repo, clone = tmp_path / "repo", tmp_path / "hand-made-clone"
    for path in (repo, clone):
        (path / ".git").mkdir(parents=True)
    canonical = tmp_path / "data"

    def drive(task):
        path = canonical / "state" / "headless_tasks" / task / "data"
        path.mkdir(parents=True)
        return path

    chain = ["first", "middle", "last"]
    for task in (*chain, "independent"):
        write_task_result(canonical, task, "running")
    for predecessor, successor in zip(chain, chain[1:]):
        binding = {"successor_task_id": successor}
        patch_document(canonical, successor, lambda row, p=predecessor: {
            **row, "metadata": {**(row.get("metadata") or {}), "continuation": {"predecessor_task_id": p}}})
        if link != "missing":
            patch_document(canonical, predecessor, lambda row, s=successor, b=binding: {**row, "continued_by": {
                "successor_task_id": s, "binding": b,
                "binding_sha256": binding_sha(b) if link == "valid" else "tampered", "state": "admitted"}})
    _paid_row(drive("first"), "commit_reviewed", "first", 1, repo=clone)  # a predecessor's own drive, another checkout
    _paid_row(canonical, "review_change", "middle", 1, repo=repo)         # a review_change wave: canonical
    _paid_row(canonical, "commit_reviewed", "independent", 1, repo=repo)  # another task: never this pool

    def ctx(task, tool="commit_reviewed"):
        return types.SimpleNamespace(repo_dir=repo, drive_root=drive(task) if task == "last" else canonical, task_id=task,
                                     task_metadata={"budget_drive_root": str(canonical)}, _current_review_tool_name=tool)

    last = ctx("last")
    assert count_paid_review_cycles(last, root_task_id="last") == (2 if link == "valid" else 0)
    exhausted = check_review_cycles_ceiling(last, root_task_id="last")
    if link != "valid":
        assert exhausted is None
        return
    assert exhausted["cycles_paid"] == 2 and "middle, first" in exhausted["message"], exhausted
    assert "review_change and the commit gate" in exhausted["message"]
    from ouroboros.review_cycles import code_review_allowance

    fact = code_review_allowance(last, "last")
    assert (fact["continues"], fact["by_root"]) == (["middle", "first"], {"middle": 1, "first": 1}), fact
    assert fact["by_checkout"] == {str(repo.resolve()): 1, str(clone.resolve()): 1} and fact["checkout_paid"] == 1
    assert check_review_cycles_ceiling(ctx("independent", "review_change"), root_task_id="independent") is None
    assert count_paid_review_cycles(ctx("first"), root_task_id="first") == 1  # a predecessor never counts its successors


# ---------------------------------------------------------------------------
# The free-cycle gate (Δ5.2/Δ5.4): the spent allowance replays free; a verdict refuses nothing


def _gate_ctx(tmp_path, task_id="root-1"):
    (pathlib.Path(tmp_path) / "logs").mkdir(parents=True, exist_ok=True)
    return types.SimpleNamespace(
        repo_dir=tmp_path, drive_root=pathlib.Path(tmp_path), task_id=task_id,
        task_metadata={}, event_queue=None,
        drive_logs=lambda: pathlib.Path(tmp_path) / "logs",
        _current_review_tool_name="commit_reviewed",
    )


def _seed_verdict_block(tmp_path, fingerprint, contract_fp, **kw):
    from ouroboros.review_state import CommitAttemptRecord, make_repo_key, update_state, _utc_now

    repo_key = make_repo_key(pathlib.Path(tmp_path))
    row = dict(
        ts=_utc_now(), commit_message="m", status="blocked",
        block_reason="critical_findings", block_class="verdict",
        repo_key=repo_key, tool_name="commit_reviewed", task_id="root-1",
        attempt=1, phase="blocking_review", pre_review_fingerprint=fingerprint,
        review_contract_fingerprint=contract_fp,
        critical_findings=[{"item": "bug_y", "reason": "broken", "severity": "critical"}],
    )
    row.update(kw)
    update_state(pathlib.Path(tmp_path), lambda s: s.attempts.append(CommitAttemptRecord(**row)))


def test_free_cycle_gate_spent_ceiling_replays_with_a_typed_event(tmp_path, monkeypatch):
    """A spent allowance never refuses: the gate returns the replay marker (the outcome reaches the
    author, nothing is unstaged or recorded as a block) and emits the typed exhaustion event, with
    the recorded authority ``advisory`` even where the retired key still says ``blocking``. The wave that
    spent it was bought in another checkout of the work (owner 2A): the commit's own checkout, never
    reviewed in this work, meets the ceiling all the same, and the replay and the event say so."""
    import ouroboros.tools.git as git_mod
    from ouroboros.review_state import CommitAttemptRecord, load_state, make_repo_key, update_state, _utc_now

    monkeypatch.setenv("OUROBOROS_REVIEW_ENFORCEMENT", "blocking")  # retired: read by nothing
    monkeypatch.setenv(KEY, "1")
    monkeypatch.setattr(git_mod, "commit_review_contract_fingerprint", lambda: "cf-1")
    monkeypatch.setattr(
        git_mod, "run_cmd",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("no git calls on the replay path")),
    )

    ctx = _gate_ctx(tmp_path)
    clone = pathlib.Path(tmp_path) / "hand-made-clone"
    (clone / ".git").mkdir(parents=True)
    update_state(pathlib.Path(tmp_path), lambda s: s.attempts.append(CommitAttemptRecord(
        ts=_utc_now(), commit_message="m", status="succeeded", repo_key=make_repo_key(clone),
        tool_name="commit_reviewed", task_id="root-1", attempt=1, phase="commit",
        paid=True, root_task_id="root-1", pre_review_fingerprint="fp-old",
    )))
    outcome = git_mod._free_cycle_gate(
        ctx, "msg", 0.0, pre_fingerprint={"fingerprint": "fp-new"}, review_rebuttal="",
    )
    assert outcome is not None and "status" not in outcome and "block_reason" not in outcome
    assert outcome["replay_reason"] == "review_cycles_exhausted"
    assert "REVIEW_CYCLES_EXHAUSTED" in outcome["advisory_replay"]
    assert "Decide whether what was reviewed is enough" in outcome["advisory_replay"]
    assert "escalate to the owner" not in outcome["advisory_replay"]
    here = pathlib.Path(tmp_path).resolve()
    assert "; this checkout had no paid code review in this work" in outcome["advisory_replay"]
    events = [json.loads(line) for line in
              (pathlib.Path(tmp_path) / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    exhausted = [e for e in events if e["type"] == "review_cycles_exhausted"]
    assert exhausted and exhausted[0]["surface"] == "commit_gate"
    assert exhausted[0]["cycles_paid"] == 1 and exhausted[0]["cap"] == 1
    assert exhausted[0]["enforcement"] == "advisory"
    allowance = exhausted[0]["allowance"]
    assert (allowance["scope"], allowance["by_checkout"], allowance["checkout"], allowance["checkout_paid"]) == (
        "work", {str(clone.resolve()): 1}, str(here), 0), allowance
    replays = [e for e in events if e["type"] == "commit_review_free_replay"]
    assert replays and replays[0]["reason"] == "review_cycles_exhausted" and replays[0]["enforcement"] == "advisory"
    assert [row.status for row in load_state(pathlib.Path(tmp_path)).attempts] == ["succeeded"]
    # Below the ceiling the same gate lets the paid review run.
    monkeypatch.setenv(KEY, "2")
    assert git_mod._free_cycle_gate(
        ctx, "msg", 0.0, pre_fingerprint={"fingerprint": "fp-new"}, review_rebuttal="",
    ) is None


def test_a_verdict_never_refuses_an_identical_resubmission(tmp_path, monkeypatch):
    """The free identical-diff refusal left with Blocking: a recorded verdict or infra block of the
    same staged bytes refuses nothing (whatever the retired key says), and a spent allowance still
    replays (the control that the gate is live)."""
    import ouroboros.tools.git as git_mod

    monkeypatch.setattr(git_mod, "commit_review_contract_fingerprint", lambda: "cf-1")
    monkeypatch.setattr(git_mod, "run_cmd", lambda *a, **k: "")
    ctx = _gate_ctx(tmp_path)
    _seed_verdict_block(tmp_path, "fp-1", "cf-1")
    _seed_verdict_block(tmp_path, "fp-1", "cf-1", attempt=2, block_reason="review_quorum", block_class="infra",
                        critical_findings=[])
    for enforcement in ("blocking", "advisory"):
        monkeypatch.setenv("OUROBOROS_REVIEW_ENFORCEMENT", enforcement)
        assert git_mod._free_cycle_gate(
            ctx, "msg", 0.0, pre_fingerprint={"fingerprint": "fp-1"}, review_rebuttal="",
        ) is None
    _seed_verdict_block(tmp_path, "fp-0", "cf-1", attempt=3, status="succeeded", block_reason="", block_class="",
                        phase="commit", paid=True, root_task_id="root-1", critical_findings=[])
    monkeypatch.setenv(KEY, "1")
    replay = git_mod._free_cycle_gate(ctx, "msg", 0.0, pre_fingerprint={"fingerprint": "fp-1"}, review_rebuttal="")
    assert replay is not None and replay["replay_reason"] == "review_cycles_exhausted"


def test_commit_contract_fingerprint_tracks_resolved_review_efforts(monkeypatch):
    """Synthesis F4 (commit side): the commit fingerprint's pool rows carry their
    RESOLVED efforts, so a pool row's effort change lapses refusal/replay. PR-3:
    the pool reads no global review effort — a row with no effort of its own
    reviews at the pool default — so only the ROW's value moves the fingerprint.
    (The scope-review effort leg was the lane's; the fold that read it is gone, I3-B2.)"""
    import json

    from ouroboros.tools.commit_gate import commit_review_contract_fingerprint

    def _catalog(effort):
        return json.dumps({"enabled": True, "items": [{
            "subagent_id": "critic", "recommended_use": "Reviewer.",
            "route": {"kind": "api_model", "target_id": "openai/gpt-5.6-terra"},
            "effort": effort, "review_eligible": True,
        }]})

    monkeypatch.setenv("OUROBOROS_SUBAGENTS", _catalog("high"))
    monkeypatch.setenv("OUROBOROS_EFFORT_REVIEW", "high")
    base = commit_review_contract_fingerprint()
    assert base and len(base) == 64
    monkeypatch.setenv("OUROBOROS_EFFORT_REVIEW", "low")
    assert base == commit_review_contract_fingerprint()  # the lane-era global effort is not a pool fact
    monkeypatch.setenv("OUROBOROS_SUBAGENTS", _catalog("low"))
    assert base != commit_review_contract_fingerprint()
    monkeypatch.setenv("OUROBOROS_SUBAGENTS", _catalog("high"))
    assert base == commit_review_contract_fingerprint()
    monkeypatch.setenv("OUROBOROS_EFFORT_SCOPE_REVIEW", "low")
    assert base == commit_review_contract_fingerprint()  # the retired scope-lane effort is not a pool fact either


# ---------------------------------------------------------------------------
# Home of the authority after Blocking left (STEP4 7(iv) item 2): no outcome refuses a commit


@pytest.mark.parametrize("outcome", ["critical", "quorum", "not_performed", "owner_stop"])
def test_no_review_outcome_refuses_a_commit_and_an_owner_stop_still_ends_it(candidate, monkeypatch, tmp_path, outcome):  # noqa: F811
    """With the retired setting still saying Blocking in the environment and the settings document, a FAIL, a
    quorum failure and a NOT_PERFORMED all return before Git as ``reviewed``: nothing is committed, the author's
    bytes stay in the working tree, no ``phase=blocking_review`` row is written, and the author's explicit
    continuation on the returned reference lands them. The control: an owner Stop of the work still ends the call
    in ``owner_control`` without a commit."""
    from ouroboros import config
    from ouroboros.cancel_intents import request_cancel
    from ouroboros.mutation_attribution import capture_mutation_baseline
    from ouroboros.review_dispatch import invoke_review_paid_stamp
    from ouroboros.review_ledger import CouplingOutcome
    from ouroboros.review_state import load_state
    from ouroboros.task_results import write_task_result
    from ouroboros.tools import git

    ctx = candidate
    document = tmp_path / "settings.json"
    document.write_text(json.dumps({"OUROBOROS_REVIEW_ENFORCEMENT": "blocking"}), encoding="utf-8")
    monkeypatch.setattr(config, "SETTINGS_PATH", document)
    monkeypatch.setenv("OUROBOROS_REVIEW_ENFORCEMENT", "blocking")  # retired: read by nothing
    ctx.branch_dev = git.run_cmd(["git", "branch", "--show-current"], cwd=ctx.repo_dir).strip()
    git.run_cmd(["git", "reset", "--hard", "HEAD"], cwd=ctx.repo_dir)
    (ctx.repo_dir / "VERSION").write_text("1.0.0\n", encoding="utf-8")
    git.run_cmd(["git", "add", "VERSION"], cwd=ctx.repo_dir)
    git.run_cmd(["git", "commit", "-m", "fixture version"], cwd=ctx.repo_dir)
    write_task_result(ctx.drive_root, ctx.task_id, "running")
    capture_mutation_baseline(ctx.drive_root, ctx.task_id, [{"surface_type": "system_repo", "host_root": str(ctx.repo_dir)}])
    (ctx.repo_dir / "change.py").write_text("value = 2\n", encoding="utf-8")
    monkeypatch.setattr(git, "_run_review_preflight_tests", lambda *_a, **_kw: None)
    monkeypatch.setattr(git, "_post_commit_result", lambda *_a, **_kw: None)
    monkeypatch.setattr(git, "_auto_push", lambda *_a, **_kw: "")
    finding = {"item": "budget", "severity": "critical", "verdict": "FAIL", "reason": "wrong amount"}

    def reviewer(_ctx, message, **_kw):
        invoke_review_paid_stamp(ctx._review_paid_stamp)
        ctx._last_review_critical_findings = [finding] if outcome == "critical" else []
        ctx._last_triad_raw_results = [{"slot_id": "critic", "status": "responded", "parsed": [finding] if outcome == "critical" else [],
                                        "raw_text": "checked"}]
        if outcome == "quorum":
            ctx._last_triad_raw_results = [{"slot_id": "critic", "status": "error", "error": "unavailable"}]
            ctx._last_review_block_reason = "review_quorum"
            return "⚠️ REVIEW_BLOCKED: quorum", CouplingOutcome(), "review_quorum", []
        if outcome == "not_performed":
            return ("⚠️ REVIEW_BLOCKED: review NOT_PERFORMED", CouplingOutcome(blocked=True, status="error"),
                    "coupling_not_performed", [])
        if outcome == "owner_stop":
            request_cancel(ctx.drive_root, ctx.task_id, reason="owner_stopped", source="test")
        return None, CouplingOutcome(verdict="PASS", status="responded"), "", []

    monkeypatch.setattr(git, "_run_parallel_review", reviewer)
    head = git.run_cmd(["git", "rev-parse", "HEAD"], cwd=ctx.repo_dir)
    first = git._repo_commit_push(ctx, "Fix amount", skip_advisory_review=True)
    assert git.run_cmd(["git", "rev-parse", "HEAD"], cwd=ctx.repo_dir) == head, first
    assert (ctx.repo_dir / "change.py").read_text(encoding="utf-8") == "value = 2\n", "the author's bytes stay"
    rows = load_state(ctx.drive_root).attempts
    if outcome == "owner_stop":
        assert "REVIEW_STOPPED" in first and "this commit was not made" in first, first
        assert (rows[-1].phase, rows[-1].block_reason) == ("owner_control", "owner_stopped")
        return
    assert first.startswith("Review outcome returned before commit"), first
    assert all(row.phase != "blocking_review" for row in rows), [(row.phase, row.status) for row in rows]
    reference = json.loads(first.split("\n", 1)[1])["review_reference"]
    landed = git._repo_commit_push(ctx, "Fix amount", review_reference=reference, author_disposition={
        "disposition": "accepted", "rationale": "I read the returned outcome and accept these bytes."})
    assert git.run_cmd(["git", "rev-parse", "HEAD"], cwd=ctx.repo_dir) != head, landed
    assert git.run_cmd(["git", "show", "HEAD:change.py"], cwd=ctx.repo_dir).strip() == "value = 2"
