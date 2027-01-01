"""Tests for the AUTOMATED assisted managed-update merge (P2/SC2) — native MERGE_HEAD staged
in a real temp repo, the tx authorization gate, the conflict-marker gate, merge-state
classification, non-destructive boot recovery, and the rescue-before-rollback hook."""

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

import supervisor.git_ops as git_ops
import supervisor.update_merge as update_merge
from ouroboros.dialogue_store import THREAD_FORMAT
from tests._file_tools import repo_write


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)


def _init_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    _git(repo, "config", "commit.gpgsign", "false")
    (repo / "a.txt").write_text("base\n")
    (repo / "BIBLE.md").write_text("constitution\n")
    (repo / "ouroboros").mkdir()
    # A tree bearing every store a current release carries, its dialogue store naming the thread format it
    # reads: the ordinary rollback resets at once.
    for name in ("store.py", "usage_store.py", "dialogue_store.py"):
        (repo / "ouroboros" / name).write_text("# store\n", encoding="utf-8")
    (repo / "ouroboros" / "dialogue_store.py").write_text(f"THREAD_FORMAT = {THREAD_FORMAT!r}\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    head = _git(repo, "symbolic-ref", "--short", "HEAD").stdout.strip()
    return repo, head


def _point_at(monkeypatch, tmp_path, repo, head):
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    monkeypatch.setattr(git_ops, "BRANCH_DEV", head)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")
    monkeypatch.setattr(git_ops, "_managed_update_target", lambda branch=None: ("", "", "remote-sim"))
    monkeypatch.setattr(
        git_ops,
        "_resolve_managed_update_target",
        lambda *_args: (
            "remote-sim",
            _git(repo, "rev-parse", "remote-sim").stdout.strip(),
            "",
        ),
    )
    (tmp_path / "data" / "logs").mkdir(parents=True, exist_ok=True)


def _authority_metadata(tx):
    return {
        "managed_update": {
            "authority_fingerprint": update_merge.assisted_authority_fingerprint(tx),
        }
    }


def _conflict_repo(tmp_path, monkeypatch):
    """A legacy assisted transaction could merge the dirty snapshot instead of stashing it."""
    repo, head = _init_repo(tmp_path)
    _git(repo, "checkout", "-q", "-b", "remote-sim")
    (repo / "a.txt").write_text("remote change\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "remote edits a")
    _git(repo, "checkout", "-q", head)
    (repo / "a.txt").write_text("local change\n")  # uncommitted local edit collides
    _point_at(monkeypatch, tmp_path, repo, head)
    plan = update_merge.plan_managed_update_merge(fetch=False)
    return repo, head, plan


def test_materialize_sets_merge_head_and_markers(tmp_path, monkeypatch):
    repo, head, plan = _conflict_repo(tmp_path, monkeypatch)
    # Today's plan fast-forwards after stashing. A legacy resolver must still handle the old snapshot.
    assert plan["kind"] == "clean" and plan["local_snapshot"] != plan["base_sha"], plan
    ok, msg, _m0 = update_merge.materialize_assisted_merge_live(
        head, plan["local_snapshot"], plan["target_sha"], plan["base_sha"]
    )
    assert ok, msg
    # MERGE_HEAD points at the official target; HEAD is re-based to the REVIEWED pre-update
    # base (so the reviewed diff includes the owner's dirty work); a.txt carries markers.
    assert update_merge._merge_head_sha() == plan["target_sha"]
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == plan["base_sha"]
    body = (repo / "a.txt").read_text()
    assert "<<<<<<<" in body and ">>>>>>>" in body
    # The marker gate (after `git add`) must REJECT the unresolved markers.
    _git(repo, "add", "-A")
    ok2, err = update_merge.managed_assisted_marker_check()
    assert not ok2 and "conflict markers" in err
    # Resolve the conflict → the gate passes.
    (repo / "a.txt").write_text("reconciled\n")
    _git(repo, "add", "-A")
    ok3, _e = update_merge.managed_assisted_marker_check()
    assert ok3


def test_marker_gate_accepts_staged_deletion_and_binary_blob(tmp_path, monkeypatch):
    repo, head = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, head)
    (repo / "binary.bin").write_bytes(b"\x00<<<<<<< ours\n>>>>>>> theirs\n")
    _git(repo, "add", "binary.bin")
    _git(repo, "rm", "a.txt")

    ok, message = update_merge.managed_assisted_marker_check()

    assert ok, message


@pytest.mark.parametrize("path", ["materialize", "boot", "boot-inventory-unreadable", "boot-projection-inventory-unreadable"])
def test_materialize_projects_version_to_target_and_pins_m0(tmp_path, monkeypatch, path):
    """P9 projection (Q8): a conflicted VERSION file is mechanically resolved
    to the official target's side BEFORE the resolver sees the tree, and the
    pinned M0 baseline already includes that projection (the resolution delta
    must show only the resolver's own work). The local token is deliberately
    NOT a valid version: a well-formed token conflict is already resolved by
    the carrier-span engine at the PLANNER (D34) and never reaches this lane,
    while a degraded anchor falls past the span resolver to the projection —
    which projects VERSION conflicted-or-drifted alike."""
    repo, head = _init_repo(tmp_path)
    (repo / "VERSION").write_text("1.0.0\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "version base")
    _git(repo, "checkout", "-q", "-b", "remote-sim")
    (repo / "VERSION").write_text("2.0.0\n")
    (repo / "official.txt").write_text("official\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "official release")
    _git(repo, "checkout", "-q", head)
    (repo / "VERSION").write_text("not-a-version\n")
    (repo / "local.txt").write_text("local\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "local fork release")
    _point_at(monkeypatch, tmp_path, repo, head)
    plan = update_merge.plan_managed_update_merge(fetch=False)
    assert plan["kind"] == "conflicting", plan
    assert "VERSION" in (plan["doc_conflict_paths"] + plan["code_conflict_paths"])

    if path == "materialize":
        ok, msg, m0 = update_merge.materialize_assisted_merge_live(
            head, plan["base_sha"], plan["target_sha"], plan["base_sha"]
        )
        assert ok, msg
        assert "VERSION projected to the target's version" in msg
    else:
        assert _git(repo, "merge", "--no-commit", "--no-ff", plan["target_sha"]).returncode == 1
        assert update_merge.live_unmerged_paths() == ["VERSION"]
        update_merge.write_update_tx({"phase": "materializing_assisted", "task_id": "resolver",
                                      "pre_update_sha": plan["base_sha"], "pre_update_branch": head,
                                      "target_sha": plan["target_sha"], "resolution_attempts": 1,
                                      "conflict_paths": ["VERSION"]})
        _stub_worker_gates(monkeypatch)
        before = update_merge.read_update_tx()
        enqueued = []
        monkeypatch.setattr(update_merge, "enqueue_assisted_resolution_task",
                            lambda candidate: enqueued.append(candidate.copy()) or "resolver")
        capture = git_ops._run_git_process_bounded
        reads = []

        def observe(command, **kwargs):
            if path == "boot-projection-inventory-unreadable" and command == ["git", "diff", "--name-only", "--diff-filter=U"]:
                return 128, "", "VERSION projection's own inventory could not be read"
            if command == ["git", "diff", "--name-only", "--diff-filter=U", "-z"]:
                assert kwargs["env"]["GIT_NO_LAZY_FETCH"] == "1" and kwargs["env"]["GIT_ALLOW_PROTOCOL"] == ""
                reads.append(command)
                if path == "boot-inventory-unreadable" and len(reads) == 2:
                    return 128, b"", b"post-projection read failed"
            return capture(command, **kwargs)

        with monkeypatch.context() as recovery:
            recovery.setattr(git_ops, "_run_git_process_bounded", observe)
            result = update_merge.finalize_managed_update_on_boot()
        assert len(reads) == (1 if path == "boot-projection-inventory-unreadable" else 2)
        assert update_merge._merge_head_sha() == plan["target_sha"]
        if path.endswith("unreadable"):
            assert result["reason"] == "unknown_assisted_state" and not enqueued
            held = update_merge.read_update_tx()
            assert held.pop("resolution_tree")  # what this start saw of the merge is kept, though it is not counted
            assert held == {**before, "assisted_recovery_hold": "git_unverified"}
            assert _git(repo, "show", ":VERSION").stdout == "2.0.0\n"
            assert not _supervisor_events(tmp_path, "managed_update_rescue_captured")
            assert not update_merge.authorized_assisted_task("resolver", _authority_metadata(before))
            result = update_merge.finalize_managed_update_on_boot()
            assert "assisted_recovery_hold" not in update_merge.read_update_tx()
        # The held start projected VERSION itself, so the next one finds the merge further along and is the first again.
        assert result["resumed"] and result["resolution_attempts"] == (1 if path.endswith("unreadable") else 2)
        saved = update_merge.read_update_tx()
        assert saved["conflict_paths"] == enqueued[0]["conflict_paths"] == []
        m0 = saved["m0_tree"]
    assert update_merge.live_unmerged_paths() == []  # VERSION was the only conflict
    assert _git(repo, "show", ":VERSION").stdout == "2.0.0\n"  # staged = target's token
    assert (repo / "VERSION").read_text() == "2.0.0\n"  # worktree matches
    assert _git(repo, "show", f"{m0}:VERSION").stdout == "2.0.0\n"  # M0 includes projection


def test_materialize_is_immune_to_a_poisoned_rerere_cache(tmp_path, monkeypatch):
    """The mechanical merge must not replay remembered resolutions: with
    rerere.enabled=true and a poisoned rr-cache (a prior merge of the SAME
    conflict resolved to garbage), materialization still yields conflict
    markers as content — the M0 baseline never inherits rerere state."""
    repo, head, plan = _conflict_repo(tmp_path, monkeypatch)
    _git(repo, "config", "rerere.enabled", "true")
    # Poison the rr-cache: resolve this exact conflict once WITH rerere on.
    _git(repo, "-c", "rerere.enabled=true", "merge", "--no-commit", "--no-ff", plan["target_sha"])
    (repo / "a.txt").write_text("poisoned resolution\n")
    _git(repo, "add", "-A")
    _git(repo, "-c", "rerere.enabled=true", "rerere")  # record the resolution
    _git(repo, "merge", "--abort")
    (repo / "a.txt").write_text("local change\n")  # restore the dirty local edit

    ok, msg, _m0 = update_merge.materialize_assisted_merge_live(
        head, plan["local_snapshot"], plan["target_sha"], plan["base_sha"]
    )

    assert ok, msg
    content = (repo / "a.txt").read_text()
    assert "<<<<<<<" in content and ">>>>>>>" in content, (
        "rerere replayed a remembered resolution into the mechanical merge"
    )
    assert "poisoned resolution" not in content


def test_materialize_token_syncs_clean_carriers_and_leaves_conflicted_ones(tmp_path, monkeypatch):
    """Q8/Q24 carrier projection: a NON-conflicted carrier whose merged token
    drifted from the projected VERSION is token-synced and staged; a conflicted
    carrier keeps its markers for the resolver."""
    repo, head = _init_repo(tmp_path)
    (repo / "VERSION").write_text("1.0.0\n")
    (repo / "web").mkdir()
    (repo / "web" / "package.json").write_text('{\n  "version": "1.0.0"\n}\n')
    (repo / "pyproject.toml").write_text('[project]\nname = "x"\nversion = "1.0.0"\ndescription = "base"\n')
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "carrier base")
    _git(repo, "checkout", "-q", "-b", "remote-sim")
    (repo / "VERSION").write_text("2.0.0\n")
    (repo / "pyproject.toml").write_text('[project]\nname = "x"\nversion = "2.0.0"\ndescription = "official side"\n')
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "official bumps VERSION and pyproject")
    _git(repo, "checkout", "-q", head)
    (repo / "web" / "package.json").write_text('{\n  "version": "1.0.1"\n}\n')
    (repo / "pyproject.toml").write_text('[project]\nname = "x"\nversion = "1.0.1"\ndescription = "fork side"\n')
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "fork bumps package.json and pyproject")
    _point_at(monkeypatch, tmp_path, repo, head)
    plan = update_merge.plan_managed_update_merge(fetch=False)

    ok, msg, m0 = update_merge.materialize_assisted_merge_live(
        head, plan["base_sha"], plan["target_sha"], plan["base_sha"]
    )

    assert ok, msg
    assert "carrier file(s) token-synced" in msg
    assert '"version": "2.0.0"' in _git(repo, "show", ":web/package.json").stdout
    assert '"version": "2.0.0"' in _git(repo, "show", f"{m0}:web/package.json").stdout
    # The CONFLICTED carrier is never auto-resolved: it keeps its unmerged
    # stages and its markers for the resolver (the delta's key safety filter).
    assert "pyproject.toml" in _git(repo, "ls-files", "-u").stdout
    assert _git(repo, "rev-parse", ":pyproject.toml").returncode != 0
    assert "<<<<<<<" in (repo / "pyproject.toml").read_text()


def test_destructive_apply_guard_catches_late_mutations(tmp_path, monkeypatch):
    """The guard re-verifies the EXACT planned state immediately before the
    first destructive command: late edits, late commits, a moved branch, and a
    live merge all refuse; the pristine state passes."""
    repo, head = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, head)
    pre = _git(repo, "rev-parse", "HEAD").stdout.strip()
    _git(repo, "config", "status.showUntrackedFiles", "no").check_returncode()

    assert update_merge.destructive_apply_guard(head, pre) == ""
    (repo / "late.txt").write_text("late edit\n")
    assert not _git(repo, "status", "--porcelain").stdout.strip()
    assert "local changes" in update_merge.destructive_apply_guard(head, pre)
    (repo / "late.txt").unlink()
    assert update_merge.destructive_apply_guard(head, pre) == ""
    (repo / "a.txt").write_text("late committed\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "late commit")
    assert "HEAD moved" in update_merge.destructive_apply_guard(head, pre)


def test_clean_diverged_build_projects_version_to_target(tmp_path, monkeypatch):
    """Q8 on the CLEAN lane, end-to-end through plan(build=True): a fork-only
    VERSION bump that merges cleanly must still land under the official
    target's version blob inside the built merge commit."""
    repo, head = _init_repo(tmp_path)
    (repo / "VERSION").write_text("1.0.0\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "version base")
    _git(repo, "checkout", "-q", "-b", "remote-sim")
    (repo / "official.txt").write_text("official\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "official touches another file")
    _git(repo, "checkout", "-q", head)
    (repo / "VERSION").write_text("1.5.0\n")  # fork-only bump, merges clean
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "fork bump")
    _point_at(monkeypatch, tmp_path, repo, head)

    plan = update_merge.plan_managed_update_merge(fetch=False, build=True)

    assert plan["kind"] == "clean", plan
    merge_commit = plan["merge_commit"]
    assert merge_commit
    target_version = _git(repo, "show", f"{plan['target_sha']}:VERSION").stdout
    assert _git(repo, "show", f"{merge_commit}:VERSION").stdout == target_version


def test_failed_projection_aborts_materialization(tmp_path, monkeypatch):
    """A projection that cannot complete must abort materialization (typed
    failure) — never freeze a half-projected tree as the M0 baseline."""
    import ouroboros.tools.release_sync as release_sync

    repo, head = _init_repo(tmp_path)
    (repo / "VERSION").write_text("1.0.0\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "version base")
    _git(repo, "checkout", "-q", "-b", "remote-sim")
    (repo / "VERSION").write_text("2.0.0\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "official bump")
    _git(repo, "checkout", "-q", head)
    (repo / "local.txt").write_text("fork work\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "fork work")
    _point_at(monkeypatch, tmp_path, repo, head)
    plan = update_merge.plan_managed_update_merge(fetch=False)
    monkeypatch.setattr(
        release_sync, "sync_release_metadata",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("sync exploded")),
    )

    ok, msg, m0 = update_merge.materialize_assisted_merge_live(
        head, plan["base_sha"], plan["target_sha"], plan["base_sha"]
    )

    assert not ok
    assert "carrier projection failed" in msg
    assert m0 == ""


def test_cleanup_only_gate_block_retries_the_marker_and_never_rolls_back(tmp_path, monkeypatch):
    """A failed marker unlink after a HEALTHY outcome must not become a boot
    rollback: the cleanup-only gate_blocked branch retries ONLY the cleanup."""
    repo, head = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, head)
    pre = _git(repo, "rev-parse", "HEAD").stdout.strip()
    (repo / "landed.txt").write_text("healthy update result\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "healthy landed state")
    landed = _git(repo, "rev-parse", "HEAD").stdout.strip()
    update_merge.write_update_tx({
        "phase": update_merge.MARKER_CLEANUP_RETRY_PHASE,
        "gate_blocked_reason": "finalize_marker_cleanup_failed",
        "pre_update_sha": pre, "pre_update_branch": head,
    })
    _stub_worker_gates(monkeypatch)

    result = update_merge.finalize_managed_update_on_boot(supervisor_ready=True)

    assert result.get("finalized") is True, result
    assert update_merge.read_update_tx() == {}
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == landed, (
        "the cleanup-only recovery rolled back a healthy update"
    )


def test_restore_keeps_both_update_and_interleaved_foreign_stash(tmp_path, monkeypatch):
    """No positional drop exists, so an external stash push cannot lose its entry."""
    repo, head = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, head)
    (repo / "work.txt").write_text("ours\n", encoding="utf-8")
    status, our_sha, error = update_merge.stash_local_changes_for_update("race-test")
    assert status == "ok" and our_sha, error
    real_capture = git_ops.git_capture
    calls = []

    def racing_capture(cmd):
        calls.append(cmd)
        result = real_capture(cmd)
        if cmd[:3] == ["git", "stash", "apply"]:
            (repo / "foreign.txt").write_text("someone else\n", encoding="utf-8")
            assert _git(repo, "stash", "push", "--include-untracked", "-m", "foreign",
                        "--", "foreign.txt").returncode == 0
        return result

    monkeypatch.setattr(git_ops, "git_capture", racing_capture)
    result = update_merge.restore_update_stash(our_sha, context="race")
    assert result.status == "restored", result
    assert (repo / "work.txt").read_text(encoding="utf-8") == "ours\n"
    shas = _git(repo, "stash", "list", "--format=%H").stdout.split()
    assert our_sha in shas and len(shas) == 2
    assert not any(cmd[:3] == ["git", "stash", "drop"] for cmd in calls)


def test_boot_backfill_reprojects_before_pinning_m0(tmp_path, monkeypatch):
    """A crash between the merge and the mandatory projection must not let boot
    freeze the unprojected tree as M0: the typed projection re-runs first and a
    failure rolls back instead of pinning."""
    repo, head, plan, tx = _materialized_conflict_tx(tmp_path, monkeypatch)
    tx["phase"] = "materializing_assisted"
    tx.pop("m0_tree", None)
    tx["local_work_carrier"] = "none"
    update_merge.write_update_tx(tx)
    _stub_worker_gates(monkeypatch)
    monkeypatch.setattr(
        update_merge, "project_version_carriers",
        lambda *_a, **_k: (False, "", "sync exploded"),
    )

    result = update_merge.finalize_managed_update_on_boot(supervisor_ready=True)

    assert result.get("rolled_back") is True, result
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == plan["base_sha"]


def test_projection_postcondition_catches_an_unsyncable_carrier(tmp_path, monkeypatch):
    """The sync SSOT silently skips token shapes it does not recognize: the
    postcondition must turn that into a typed failure, never a half-projected
    M0 (single-quoted pyproject version = a shape the rewriter skips)."""
    repo, head = _init_repo(tmp_path)
    (repo / "VERSION").write_text("1.0.0\n")
    (repo / "pyproject.toml").write_text("[project]\nname = 'x'\nversion = '1.0.0'\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base with single-quoted pyproject")
    _git(repo, "checkout", "-q", "-b", "remote-sim")
    (repo / "VERSION").write_text("2.0.0\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "official bumps VERSION only")
    _git(repo, "checkout", "-q", head)
    (repo / "local.txt").write_text("fork\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "fork work")
    _point_at(monkeypatch, tmp_path, repo, head)
    plan = update_merge.plan_managed_update_merge(fetch=False)

    ok, msg, m0 = update_merge.materialize_assisted_merge_live(
        head, plan["base_sha"], plan["target_sha"], plan["base_sha"]
    )

    assert not ok
    assert "desynced" in msg or "carrier" in msg
    assert m0 == ""


def test_restore_with_marker_refuses_a_dirty_tree(tmp_path, monkeypatch):
    """Restoring onto a dirty tree is never safe (a conflicting apply's cleanup
    would wipe whatever made it dirty): the helper preserves the entry and
    identifies it without recommending an unverified apply."""
    repo, head = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, head)
    (repo / "work.txt").write_text("stashed work\n")
    status, stash_sha, error = update_merge.stash_local_changes_for_update("dirty-guard")
    assert status == "ok" and stash_sha, error
    (repo / "late.txt").write_text("late human edit\n")  # tree dirty again
    tx = {"stash_sha": stash_sha}

    note = update_merge.restore_stash_with_marker(tx, "unwind-test").note

    assert "NOT auto-applied" in note and stash_sha in note and "git stash apply" not in note
    assert (repo / "late.txt").read_text() == "late human edit\n"
    assert not (repo / "work.txt").exists()  # stayed in the stash, not half-applied
    assert stash_sha in _git(repo, "stash", "list", "--format=%H").stdout


def test_precommit_verify_requires_m0_or_its_reason_on_new_txs(tmp_path, monkeypatch):
    repo, head, plan, tx = _materialized_conflict_tx(tmp_path, monkeypatch)
    base = {
        "pre_update_branch": head, "target_sha": plan["target_sha"],
        "pre_update_sha": plan["base_sha"], "local_work_carrier": "none",
    }
    ok, message = update_merge.managed_assisted_precommit_verify(dict(base))
    assert not ok and "m0_tree" in message
    ok2, message2 = update_merge.managed_assisted_precommit_verify(
        dict(base, m0_missing_reason="resumed_with_progress_before_m0_pin")
    )
    assert ok2, message2
    # Legacy tx (no carrier field) is untouched by the requirement.
    legacy = dict(base)
    legacy.pop("local_work_carrier")
    ok3, message3 = update_merge.managed_assisted_precommit_verify(legacy)
    assert ok3, message3


def test_boot_stash_recovery_fails_safe_when_stash_storage_is_unreadable(tmp_path, monkeypatch):
    repo, head = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, head)
    update_merge.write_update_tx({
        "phase": "stashing_local_work", "attempt_id": "boot-unreadable",
        "pre_update_sha": "x" * 40, "pre_update_branch": head, "stash_sha": "",
    })
    real_capture = git_ops.git_capture

    def flaky(cmd):
        if cmd[:3] == ["git", "stash", "list"]:
            return 1, "", "storage down"
        return real_capture(cmd)

    monkeypatch.setattr(git_ops, "git_capture", flaky)

    result = update_merge.finalize_managed_update_on_boot(supervisor_ready=True)

    assert "unreadable" in str(result.get("reason") or "")
    assert update_merge.read_update_tx() != {}  # the pointer survives for a later boot


def test_proof_check_never_fires_for_non_managed_commits():
    from ouroboros.tools import git as git_tool

    ctx = SimpleNamespace(task_id="ordinary", task_metadata=None, repo_dir="/nonexistent")
    assert git_tool._managed_candidate_needs_proof(ctx) is False


def test_live_unmerged_paths_error_is_not_no_conflicts(monkeypatch):
    from supervisor import update_candidate

    monkeypatch.setattr(
        update_candidate._g, "_run_git_process_bounded", lambda cmd, **kw: (1, b"", b"boom")
    )
    assert update_candidate.live_unmerged_paths() is None


def test_marker_guarded_restore_replay_does_not_wipe_restored_work(tmp_path, monkeypatch):
    """Crash after the stash apply was recorded: the tx carries
    stash_restored=True, so a replayed restore must be a no-op — never a
    conflicting re-apply whose cleanup resets the already-restored copy."""
    repo, head = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, head)
    (repo / "work.txt").write_text("owner work\n")
    status, stash_sha, error = update_merge.stash_local_changes_for_update("replay-test")
    assert status == "ok" and stash_sha, error
    tx = {"stash_sha": stash_sha, "pre_update_sha": "x" * 40, "pre_update_branch": head}
    update_merge.write_update_tx(tx)

    note1 = update_merge.restore_stash_with_marker(tx, "first")
    assert (repo / "work.txt").read_text() == "owner work\n"
    assert tx.get("stash_restored") is True

    # Simulate post-restore progress that a naive re-apply would clobber.
    (repo / "work.txt").write_text("owner work + more\n")
    note2 = update_merge.restore_stash_with_marker(tx, "replay")
    assert note2.status == "restored"  # recorded outcome: no re-apply, no reset
    assert (repo / "work.txt").read_text() == "owner work + more\n", (note1, note2)


def test_carrier_guidance_reaches_the_resolver_objective():
    """Keeping both histories can break P9 even when each side fits on its own."""
    from ouroboros.tools.release_sync import carrier_spans_for, check_history_limit, substitute_carrier_spans
    from supervisor.update_merge_policy import assisted_objective, carrier_guidance

    history = next(span for span in carrier_spans_for("README.md") if span.carrier_id == "readme_history")
    official = "".join(f"| 1.0.{i} | Official release |\n" for i in range(5, 0, -1))
    local = "| 1.0.6 | Local release |\n"
    assert check_history_limit(local + official)
    merged, error = substitute_carrier_spans("Local intro\n" + local, (history,), official)
    assert not error and merged == "Local intro\n" + official
    assert not check_history_limit(merged)

    tx = {"target_sha": "t" * 40, "conflict_paths": ["README.md", "ouroboros/loop.py"]}
    guidance = carrier_guidance(tx["conflict_paths"]).strip()
    assert guidance and guidance in assisted_objective(tx)
    assert guidance not in assisted_objective({**tx, "conflict_paths": ["ouroboros/loop.py"]})


def test_assisted_head_state_in_progress_then_committed(tmp_path, monkeypatch):
    repo, head, plan = _conflict_repo(tmp_path, monkeypatch)
    update_merge.materialize_assisted_merge_live(
        head, plan["local_snapshot"], plan["target_sha"], plan["base_sha"]
    )
    tx = {"pre_update_sha": plan["base_sha"], "target_sha": plan["target_sha"]}
    # Before commit HEAD == pre_update_sha (the reviewed base) → in_progress.
    assert update_merge._assisted_head_state(tx) == "in_progress"
    # Resolve + commit (MERGE_HEAD makes it a real 2-parent merge) → committed.
    (repo / "a.txt").write_text("reconciled\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "merge resolved")
    parents = _git(repo, "rev-list", "--parents", "-n", "1", "HEAD").stdout.split()
    assert plan["target_sha"] in parents[1:]  # the official target is a real parent
    assert update_merge._assisted_head_state(tx) == "committed"


def test_managed_assisted_tx_for_authorizes_only_owner(tmp_path, monkeypatch):
    repo, head = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, head)
    tx_data = {"phase": "assisted_resolution", "task_id": "owner-task"}
    metadata = _authority_metadata(tx_data)
    update_merge.write_update_tx(tx_data)
    # The authorized task is allowed (no block); any other task is blocked.
    tx, block = update_merge.managed_assisted_tx_for("owner-task", metadata)
    assert tx and not block
    _tx2, block2 = update_merge.managed_assisted_tx_for("some-other-task", metadata)
    assert not _tx2 and "MANAGED_UPDATE_IN_PROGRESS" in block2
    for phase in ("pending_boot_smoke", "rolling_back"):
        update_merge.write_update_tx({"phase": phase, "task_id": "owner-task"})
        _tx3, block3 = update_merge.managed_assisted_tx_for("owner-task", metadata)
        assert not _tx3 and "MANAGED_UPDATE_IN_PROGRESS" in block3
    # No managed tx → never blocks.
    update_merge.clear_update_tx()
    assert update_merge.managed_assisted_tx_for("any") == ({}, "")


def test_managed_update_tool_gate_fails_closed_when_state_is_unavailable(monkeypatch):
    from ouroboros.tools.registry import _managed_update_code_tool_block

    monkeypatch.setattr(
        update_merge,
        "managed_assisted_tx_for",
        lambda *_args: (_ for _ in ()).throw(OSError("state unavailable")),
    )
    ctx = type("Context", (), {"task_id": "task", "task_metadata": {}})()

    block = _managed_update_code_tool_block(ctx, "write_file")

    assert "MANAGED_UPDATE_STATE_UNAVAILABLE" in block
    assert "write_file" in block


def test_authorized_resolver_can_edit_any_conflicting_official_file(tmp_path, monkeypatch):
    from ouroboros.tools.registry import ToolContext

    repo, head = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, head)
    (repo / "BIBLE.md").write_text("local\n", encoding="utf-8")
    tx_data = {
        "phase": "assisted_resolution",
        "task_id": "update-resolver",
    }
    metadata = _authority_metadata(tx_data)
    update_merge.write_update_tx(tx_data)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")

    authorized = ToolContext(
        repo_dir=repo,
        drive_root=tmp_path / "data",
        task_id="update-resolver",
        task_metadata=metadata,
    )
    other = ToolContext(
        repo_dir=repo,
        drive_root=tmp_path / "data",
        task_id="unrelated-task",
    )

    result = repo_write(authorized, path="BIBLE.md", content="reconciled\n")
    blocked = repo_write(other, path="BIBLE.md", content="unrelated\n")

    assert "Written 1 file" in result
    assert (repo / "BIBLE.md").read_text(encoding="utf-8") == "reconciled\n"
    assert "CORE_PROTECTION_BLOCKED" in blocked


def test_forged_marker_without_host_metadata_cannot_authorize_or_rollback(
    tmp_path, monkeypatch
):
    repo, head = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, head)
    pre = _git(repo, "rev-parse", "HEAD").stdout.strip()
    (repo / "keep.txt").write_text("keep\n", encoding="utf-8")
    update_merge.write_update_tx({
        "phase": "assisted_resolution",
        "task_id": "ordinary-task",
        "pre_update_sha": pre,
        "pre_update_branch": head,
        "target_sha": "b" * 40,
    })

    assert not update_merge.authorized_assisted_task("ordinary-task", {})
    managed, block = update_merge.managed_assisted_tx_for("ordinary-task", {})
    assert not managed and "MANAGED_UPDATE_IN_PROGRESS" in block
    result = update_merge.abort_orphaned_assisted_tx("ordinary-task", {})

    assert result == {"acted": False, "reason": "resolver authority mismatch"}
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == pre
    assert (repo / "keep.txt").read_text(encoding="utf-8") == "keep\n"


def test_cancelled_resolver_task_done_keeps_event_authority(tmp_path, monkeypatch):
    from supervisor.events import _handle_task_done

    metadata = {"managed_update": {"authority_fingerprint": "host-bound"}}
    calls = {}
    monkeypatch.setattr(
        update_merge,
        "abort_orphaned_assisted_tx",
        lambda task_id, task_metadata: calls.setdefault(
            "abort", (task_id, task_metadata)
        ),
    )
    monkeypatch.setattr(
        update_merge,
        "release_assisted_writer_gate_after_task",
        lambda task_metadata: calls.setdefault("release", task_metadata),
    )
    ctx = SimpleNamespace(
        RUNNING={},
        WORKERS={},
        DRIVE_ROOT=tmp_path,
        REPO_DIR=tmp_path,
        persist_queue_snapshot=lambda reason="": None,
        bridge=SimpleNamespace(push_log=lambda event: None),
    )

    _handle_task_done(
        {
            "type": "task_done",
            "task_id": "update-resolver",
            "task_type": "task",
            "status": "cancelled",
            "metadata": metadata,
        },
        ctx,
    )

    assert calls == {
        "abort": ("update-resolver", metadata),
        "release": metadata,
    }


def test_assisted_objective_never_calls_a_merge_clean_because_nothing_is_unmerged():
    """No path is unmerged after a mechanical resolution, and after an interrupted attempt that staged its own."""
    from supervisor.update_merge_policy import assisted_objective

    objective = assisted_objective({
        "target_sha": "b" * 40,
        "conflict_paths": [],
    })

    assert "clean" not in objective
    assert f'base="{"b" * 40}"' in objective  # the whole result is compared with the official version all the same
    assert "conflicts are marked" not in objective
    assert "see `git status` for unmerged paths" not in objective
    # No prior rescue on the tx → the objective must not invent one.
    assert "was rescued to" not in objective


def test_boot_resume_does_not_enqueue_a_duplicate_assisted_resolver(tmp_path, monkeypatch):
    """An older updater's queued resolver whose readable result allows the managed resume is
    refreshed in place, never enqueued twice (a lost result holds it: test_project_authority_outages)."""
    import supervisor.queue as queue
    import supervisor.workers as workers
    from ouroboros.task_results import write_task_result

    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path)
    write_task_result(tmp_path, "resolver-task", "interrupted", admitted_dispatch="possible")
    monkeypatch.setattr(workers, "ensure_worker_pool_started", lambda **_kwargs: True)
    pending = [{"id": "resolver-task", "type": "task", "legacy_field": "preserved"}]
    monkeypatch.setattr(workers, "PENDING", pending)
    monkeypatch.setattr(workers, "RUNNING", {})
    monkeypatch.setattr(queue, "enqueue_task", lambda *_args, **_kwargs: (_ for _ in ()).throw(
        AssertionError("existing resolver must not be enqueued again")))

    tx = {"task_id": "resolver-task", "target_sha": "b" * 40, "owner_chat_id": 0}
    task_id = update_merge.enqueue_assisted_resolution_task(tx)

    assert task_id == "resolver-task"
    assert pending[0]["legacy_field"] == "preserved"
    assert update_merge.assisted_task_metadata_authorizes(tx, pending[0]["metadata"])
    assert not pending[0].get("_project_admission_restore_hold")


def test_assisted_resolver_readiness_waits_for_clean_tree_boot(tmp_path, monkeypatch):
    import supervisor.workers as workers
    from supervisor import worker_pool_lifecycle

    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")
    monkeypatch.setattr(workers, "WORKERS", {})
    workers.close_repo_writer_admission(update_merge.assisted_writer_gate_reason({"task_id": "resolver"}))
    started = []

    def start_pool(**kwargs):
        started.append(kwargs)
        workers.WORKERS[0] = SimpleNamespace(proc=SimpleNamespace(pid=1234, is_alive=lambda: True))
        return True

    monkeypatch.setattr(workers, "ensure_worker_pool_started", start_pool)
    # The proof reads every ready row since its start: the resolver's project slot's, never the lane spare's.
    monkeypatch.setattr(worker_pool_lifecycle, "_worker_events_since",
                        lambda *_args: [{"pid": 1234, "git_sha": "base-sha"}])

    assert update_merge.ensure_assisted_resolver_ready("base-sha", timeout_sec=0.1) is True
    assert [start["preload_base"] for start in started] == ["base-sha"]  # #2988: the base its warm-up is granted on


def test_assisted_resolver_readiness_rejects_wrong_sha(tmp_path, monkeypatch):
    import supervisor.workers as workers
    from supervisor import worker_pool_lifecycle

    proc = SimpleNamespace(pid=1234, is_alive=lambda: True)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")
    monkeypatch.setattr(workers, "WORKERS", {})
    monkeypatch.setattr(
        workers,
        "ensure_worker_pool_started",
        lambda **_kwargs: workers.WORKERS.setdefault(0, SimpleNamespace(proc=proc)) is not None,
    )
    # The proof reads every ready row since its start: the resolver's project slot's, never the lane spare's.
    monkeypatch.setattr(worker_pool_lifecycle, "_worker_events_since",
                        lambda *_args: [{"pid": 1234, "git_sha": "stale-sha"}])

    assert update_merge.ensure_assisted_resolver_ready("base-sha", timeout_sec=0.1) is False


@pytest.mark.parametrize("case", ["walked", "walk_failed", "skipped", "check_failed"])
def test_a_told_child_names_what_came_of_its_warm_up_and_is_ready_either_way(monkeypatch, case):
    """#2988, the child's narrow seam (its real birth: ``test_conversation_lane_traps``): a told child walks its own
    code only on a confirmed base. Its row says it warmed (``preload``, with what the walk could not import, or that
    the walk itself failed) or why it did not (``preload_skipped``, the check's own failure included), and the check
    and the walk are the birth's sections; nothing here withholds readiness."""
    from ouroboros.context_timing import measured_sections, section_spans
    from supervisor import worker_chat_lane, worker_process

    walked = []

    def check(base):
        assert base == "b" * 40
        if case == "check_failed":
            raise OSError("git unavailable")
        return "status" if case == "skipped" else ""

    def walk():
        walked.append(True)
        if case == "walk_failed":
            raise RuntimeError("walk unavailable")
        return ["ouroboros._optional"]

    monkeypatch.setattr(worker_process, "_clean_base_refusal", check)
    monkeypatch.setattr(worker_chat_lane, "preload_first_party_code", walk)
    with measured_sections():
        row = worker_process._warm_own_code(1, "b" * 40)
        sections = section_spans()["sections_ms"]
    assert row == {"walked": {"preload": True, "preload_failed": ["ouroboros._optional"]},
                   "walk_failed": {"preload": True, "preload_failed": ["preload_first_party_code: RuntimeError"]},
                   "skipped": {"preload": False, "preload_skipped": "status"},
                   "check_failed": {"preload": False, "preload_skipped": "check: OSError"}}[case]
    assert bool(walked) is row["preload"] and "preload_check" in sections and ("preload" in sections) is bool(walked)


def test_only_gits_read_of_the_told_base_lets_a_child_warm_its_code(tmp_path, monkeypatch):
    """#2988, in the child (``worker_process._clean_base_refusal``): only Git's positive read of the base the child
    was told grants its warm-up. HEAD exactly that base, an empty status that lists untracked files even where
    ``status.showUntrackedFiles`` hides them, and no ``MERGE_HEAD`` carrier, whatever it holds, at the one path Git
    names, in its own bytes (a linked worktree's own, under a non-ASCII folder with a space). Each probe's rc comes
    before its answer, all three share one short budget, and every refusal names its reason."""
    from supervisor import worker_process

    refusal = worker_process._clean_base_refusal
    (tmp_path / "wört tree").mkdir()
    repo, head = _init_repo(tmp_path / "wört tree")
    _point_at(monkeypatch, tmp_path, repo, head)
    base = _git(repo, "rev-parse", "HEAD").stdout.strip()
    assert refusal(base) == ""
    assert refusal("0" * 40) == "head"  # another HEAD
    _git(repo, "config", "status.showUntrackedFiles", "no")  # a plain porcelain status now lists no untracked file
    (repo / "notes.txt").write_text("local\n")
    assert refusal(base) == "status"  # an untracked file that setting hides
    (repo / "notes.txt").unlink()
    (repo / "a.txt").write_text("changed\n")
    assert refusal(base) == "status"  # a changed tracked file
    _git(repo, "checkout", "--", "a.txt")
    index = repo / ".git" / "index"
    saved = index.read_bytes()
    index.write_bytes(b"not an index\n")
    assert refusal(base).startswith("status_rc_")  # status cannot read its index
    index.write_bytes(saved)
    merge_head = repo / ".git" / "MERGE_HEAD"
    for marker in (base + "\n", "not a commit\n"):  # a standing merge; a marker no ref read resolves
        merge_head.write_text(marker)
        assert _git(repo, "--no-optional-locks", "status", "--porcelain", "--untracked-files=normal").stdout == ""
        assert refusal(base) == "merge_head"  # the carrier alone refuses
    merge_head.unlink()
    bounded = git_ops._run_git_process_bounded
    (repo / ".git" / "info").mkdir(exist_ok=True)
    (repo / ".git" / "info" / "exclude").write_text("*MERGE_HEAD\n")  # status lists no carrier below
    (repo / " leading").mkdir()
    (repo / " leading" / "MERGE_HEAD").write_text("not a commit\n")
    for answer, why in (((128, b".git/MERGE_HEAD\n", b"fatal"), "merge_head_rc_128"),  # rc first, whatever it says
                        ((0, b"--git-path\n" + base.encode() + b"\n", b""), "merge_head_answer"),  # an echo
                        ((0, b".git/NOT_MERGE_HEAD\n", b""), "merge_head_answer"),  # not exactly that name
                        ((0, b".git/MERGE_HEAD", b""), "merge_head_answer"),  # no line end of Git's
                        ((0, b" leading/MERGE_HEAD\n", b""), "merge_head"),  # Git's bytes keep a leading space
                        ((0, b".git/MERGE_HEAD\r\n", b""), "")):  # CRLF is Git's line end
        monkeypatch.setattr(git_ops, "_run_git_process_bounded",
                            lambda cmd, answer=answer, **kw: answer if "--git-path" in cmd else bounded(cmd, **kw))
        assert refusal(base) == why
    clock, timeouts = [0.0], []

    def slow(cmd, *, timeout, **kw):  # each probe spends half the shared budget
        timeouts.append(timeout)
        clock[0] += worker_process._CLEAN_BASE_CHECK_SEC / 2
        return bounded(cmd, timeout=timeout, **kw)

    monkeypatch.setattr(git_ops, "_run_git_process_bounded", slow)
    assert refusal(base, clock=lambda: clock[0]) == "merge_head_budget"  # the third probe never starts
    assert timeouts == [worker_process._CLEAN_BASE_CHECK_SEC, worker_process._CLEAN_BASE_CHECK_SEC / 2]
    monkeypatch.setattr(git_ops, "_run_git_process_bounded", bounded)
    worktree = tmp_path / "worktree"
    _git(repo, "worktree", "add", "-q", "--detach", str(worktree), base)
    monkeypatch.setattr(git_ops, "REPO_DIR", worktree)
    merge_head.write_text(base + "\n")
    assert refusal(base) == ""  # the main checkout's merge is not this linked worktree's
    own = repo / ".git" / "worktrees" / worktree.name / "MERGE_HEAD"  # Git names it absolutely, through "wört tree"
    own.write_text("not a commit\n")
    assert refusal(base) == "merge_head"  # the worktree's own carrier, behind its `.git` file


@pytest.mark.parametrize(("diagnostic", "incomplete"), [
    (b"warning: could not open directory 'unreadable/': Permission denied", True),
    (b"warning: unable to access '.git/info/exclude': Permission denied", True),
    (b"warning: unable to read '.gitignore': Permission denied", True),
    (b"warning: unrelated diagnostic", False),
])
def test_clean_base_warm_up_needs_a_complete_status_scan(tmp_path, monkeypatch, diagnostic, incomplete):
    from supervisor import worker_chat_lane, worker_process

    repo, branch = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, branch)
    base = _git(repo, "rev-parse", "HEAD").stdout.strip()
    monkeypatch.setenv("LANGUAGE", "fr")
    bounded = git_ops._run_git_process_bounded

    def status_with_warning(cmd, **kwargs):
        if cmd[1:] == ["status", "--porcelain", "--untracked-files=normal"]:
            assert kwargs["env"]["LANGUAGE"] == "C"
            assert kwargs["text"] is False
            return 0, b"", diagnostic + b"\n"
        return bounded(cmd, **kwargs)

    def warm():
        assert not incomplete, "an incomplete scan cannot admit the import walk"
        return []

    monkeypatch.setattr(git_ops, "_run_git_process_bounded", status_with_warning)
    monkeypatch.setattr(worker_chat_lane, "preload_first_party_code", warm)
    row = worker_process._warm_own_code(1, base)
    if incomplete:
        assert row == {"preload": False, "preload_skipped": f"status_scan_warning: {diagnostic.decode('ascii')}"}
    else:
        assert row == {"preload": True, "preload_failed": []}


@pytest.mark.skipif(os.name == "nt", reason="a newline in a folder name is POSIX's")
def test_a_newline_in_the_folder_stays_in_the_carrier_path_git_names(tmp_path, monkeypatch):
    """#2988: ``git rev-parse --git-path`` prints a linked worktree's carrier absolutely and unquoted, so a newline
    in a folder above it is part of that one path; only Git's final line end is dropped, and the check still finds
    the worktree's own carrier and its absence."""
    from supervisor import worker_process

    (tmp_path / "a\nb").mkdir()
    repo, head = _init_repo(tmp_path / "a\nb")
    _point_at(monkeypatch, tmp_path, repo, head)
    base = _git(repo, "rev-parse", "HEAD").stdout.strip()
    worktree = tmp_path / "worktree"
    _git(repo, "worktree", "add", "-q", "--detach", str(worktree), base)
    monkeypatch.setattr(git_ops, "REPO_DIR", worktree)
    assert b"a\nb/" in subprocess.run(["git", "-C", str(worktree), "rev-parse", "--git-path", "MERGE_HEAD"],
                                      capture_output=True).stdout  # the newline Git keeps in its one answer
    assert worker_process._clean_base_refusal(base) == ""
    (repo / ".git" / "worktrees" / worktree.name / "MERGE_HEAD").write_text("not a commit\n")
    assert worker_process._clean_base_refusal(base) == "merge_head"


def test_a_boots_start_reads_its_base_from_the_marker_and_never_fails_on_it(monkeypatch):
    """A boot's start tells its children a valid assisted transaction's ``pre_update_sha``, read strictly from the
    marker (every other status: ``test_update_abort_retention``); a read that fails tells nothing."""
    from supervisor.update_candidate import resolver_start_base

    read = [("valid", {"phase": "assisted_resolution", "pre_update_sha": "a" * 40})]
    monkeypatch.setattr(update_merge, "read_update_tx_strict", lambda: read.pop())
    assert resolver_start_base() == "a" * 40
    assert resolver_start_base() == ""  # the read itself fails


def test_read_update_tx_strict_distinguishes_corrupt(tmp_path, monkeypatch):
    repo, head = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, head)
    assert update_merge.read_update_tx_strict()[0] == "absent"
    update_merge.write_update_tx({"phase": "assisted_resolution", "task_id": "x"})
    assert update_merge.read_update_tx_strict()[0] == "valid"
    update_merge._update_tx_marker_path().write_text("{ not json", encoding="utf-8")
    assert update_merge.read_update_tx_strict()[0] == "corrupt"
    # A corrupt marker counts as an ACTIVE tx (fail-closed) and blocks other tasks.
    assert update_merge.managed_assisted_tx_for("anyone")[1]


def test_pending_boot_smoke_not_finalized_on_failed_supervisor(tmp_path, monkeypatch):
    """A failed supervisor boot (supervisor_ready=False) must NOT clear a pending update as
    finalized, even when HEAD contains the merge — the boot-loop rollback must still fire later."""
    repo, head = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, head)
    cur = _git(repo, "rev-parse", "HEAD").stdout.strip()
    update_merge.write_update_tx({
        "phase": "pending_boot_smoke", "merge_commit": cur,
        "pre_update_sha": cur, "pre_update_branch": head,
    })
    res = update_merge.finalize_managed_update_on_boot(supervisor_ready=False)
    assert res.get("finalized") is not True, res
    assert update_merge.read_update_tx()["boot_attempts"] == 1
    res2 = update_merge.finalize_managed_update_on_boot(supervisor_ready=False)
    assert res2.get("rolled_back") is True, res2
    assert update_merge.read_update_tx()["phase"] == update_merge.MARKER_CLEANUP_RETRY_PHASE


def test_healthy_boot_clears_replace_intent_before_finalizing(tmp_path, monkeypatch):
    repo, head = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, head)
    cur = _git(repo, "rev-parse", "HEAD").stdout.strip()
    git_ops._write_update_intent({"target_sha": cur})
    update_merge.write_update_tx({
        "phase": "pending_boot_smoke", "merge_commit": cur,
        "pre_update_sha": cur, "pre_update_branch": head,
    })

    result = update_merge.finalize_managed_update_on_boot(supervisor_ready=True)

    assert result["finalized"] is True
    assert not git_ops._update_intent_marker_path().exists()
    assert update_merge.read_update_tx_strict()[0] == "absent"


def test_boot_replays_unproven_pre_restart_smoke_before_finalizing(
    tmp_path, monkeypatch
):
    repo, head = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, head)
    cur = _git(repo, "rev-parse", "HEAD").stdout.strip()
    calls = []
    monkeypatch.setattr(
        update_merge,
        "update_restart_smoke",
        lambda: calls.append("smoke") or {"ok": True},
    )
    update_merge.write_update_tx({
        "phase": "pending_boot_smoke",
        "pre_restart_smoke": "pending",
        "merge_commit": cur,
        "pre_update_sha": cur,
        "pre_update_branch": head,
    })

    result = update_merge.finalize_managed_update_on_boot(supervisor_ready=True)

    assert result["finalized"] is True
    assert calls == ["smoke"]
    assert update_merge.read_update_tx_strict()[0] == "absent"


def test_boot_rolls_back_when_recovered_pre_restart_smoke_fails(
    tmp_path, monkeypatch
):
    repo, head = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, head)
    cur = _git(repo, "rev-parse", "HEAD").stdout.strip()
    monkeypatch.setattr(
        update_merge,
        "update_restart_smoke",
        lambda: {"ok": False, "stderr": "broken", "returncode": 1},
    )
    update_merge.write_update_tx({
        "phase": "pending_boot_smoke",
        "pre_restart_smoke": "pending",
        "merge_commit": cur,
        "pre_update_sha": cur,
        "pre_update_branch": head,
    })

    result = update_merge.finalize_managed_update_on_boot(supervisor_ready=True)

    assert result["rolled_back"] is True
    assert update_merge.read_update_tx()["phase"] == update_merge.MARKER_CLEANUP_RETRY_PHASE


def test_assisted_commit_publishes_smoke_proof_only_after_pass(monkeypatch):
    writes = []
    monkeypatch.setattr(update_merge, "write_update_tx", lambda tx: writes.append(dict(tx)))
    monkeypatch.setattr(update_merge, "update_restart_smoke", lambda: {"ok": True})

    ok, _message = update_merge.managed_assisted_postcommit(
        {"phase": "committing_assisted", "task_id": "resolver"},
        "c" * 40,
    )

    assert ok is True
    assert [tx["pre_restart_smoke"] for tx in writes] == ["pending", "passed"]


def test_assisted_commit_crash_before_gates_rolls_back(tmp_path, monkeypatch):
    repo, head, plan = _conflict_repo(tmp_path, monkeypatch)
    update_merge.materialize_assisted_merge_live(
        head, plan["local_snapshot"], plan["target_sha"], plan["base_sha"]
    )
    (repo / "a.txt").write_text("resolved but unproven\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "unproven merge")
    update_merge.write_update_tx({
        "phase": "committing_assisted", "task_id": "resolver",
        "pre_update_sha": plan["base_sha"], "pre_update_branch": head,
        "target_sha": plan["target_sha"],
    })

    result = update_merge.finalize_managed_update_on_boot(supervisor_ready=True)

    assert result.get("rolled_back") is True, result
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == plan["base_sha"]
    assert update_merge.read_update_tx()["phase"] == update_merge.MARKER_CLEANUP_RETRY_PHASE


def test_replace_crash_before_checkout_preserves_dirty_tree(tmp_path, monkeypatch):
    repo, head = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, head)
    pre = _git(repo, "rev-parse", "HEAD").stdout.strip()
    (repo / "a.txt").write_text("owner dirty work\n")
    git_ops._write_update_intent({"target_sha": "b" * 40})
    update_merge.write_update_tx({
        "phase": "applying_replace", "pre_update_sha": pre,
        "pre_update_branch": head, "target_sha": "b" * 40,
        "merge_commit": "b" * 40, "pre_update_dirty_count": 1,
    })

    result = update_merge.finalize_managed_update_on_boot(supervisor_ready=True)

    assert result.get("abandoned") is True, result
    assert (repo / "a.txt").read_text() == "owner dirty work\n"
    assert update_merge.read_update_tx_strict()[0] == "absent"
    assert not git_ops._update_intent_marker_path().exists()


def test_replace_target_with_dirty_tree_is_rolled_back(tmp_path, monkeypatch):
    repo, head = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, head)
    pre = _git(repo, "rev-parse", "HEAD").stdout.strip()
    (repo / "a.txt").write_text("target\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "target")
    target = _git(repo, "rev-parse", "HEAD").stdout.strip()
    (repo / "a.txt").write_text("partial checkout dirt\n")
    git_ops._write_update_intent({"target_sha": target})
    update_merge.write_update_tx({
        "phase": "applying_replace", "pre_update_sha": pre,
        "pre_update_branch": head, "target_sha": target,
        "merge_commit": target, "pre_update_dirty_count": 0,
    })

    result = update_merge.finalize_managed_update_on_boot(supervisor_ready=True)

    assert result.get("rolled_back") is True, result
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == pre
    assert not _git(repo, "status", "--porcelain").stdout.strip()


def test_rollback_disarms_replay_before_touching_dirty_tree(tmp_path, monkeypatch):
    repo, head = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, head)
    pre = _git(repo, "rev-parse", "HEAD").stdout.strip()
    (repo / "a.txt").write_text("keep me\n")
    update_merge.write_update_tx({
        "phase": "pending_boot_smoke", "pre_update_sha": pre,
        "pre_update_branch": head, "target_sha": "b" * 40,
    })
    monkeypatch.setattr(git_ops, "_clear_update_intent", lambda: False)

    ok, _message = update_merge.rollback_managed_update("test")

    assert ok is False
    assert (repo / "a.txt").read_text() == "keep me\n"
    assert update_merge.read_update_tx()["phase"] == "rolling_back"
    detail = "rollback evidence " * 200
    assert update_merge.mark_update_tx_gate_blocked("test", detail) is True
    blocked = update_merge.read_update_tx()
    # The pre-gate phase is taken OFF the marker (a refused merge left in its
    # original phase reads as an interrupted step and gets resumed/promoted);
    # boot's gate_blocked branch retries the rollback, so recovery is preserved.
    assert blocked["phase"] == update_merge.GATE_BLOCKED_PHASE
    assert blocked["gate_blocked_from_phase"] == "rolling_back"
    assert blocked["gate_blocked_detail"] == detail

    monkeypatch.setattr(git_ops, "_clear_update_intent", lambda: True)
    recovered = update_merge.finalize_managed_update_on_boot(supervisor_ready=True)
    assert recovered["rolled_back"] is True
    assert update_merge.read_update_tx()["phase"] == update_merge.MARKER_CLEANUP_RETRY_PHASE


def test_restart_smoke_syncs_dependencies_before_code_checks(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(update_merge, "managed_update_constitution_present", lambda _ref: True)
    # An empty data root holds no update marker: no local work to prove, no real start owed (#6015).
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(git_ops, "git_capture", lambda _cmd: (0, "", ""))
    monkeypatch.setattr(
        git_ops, "sync_runtime_dependencies",
        lambda reason: (calls.append(("deps", reason)) or (True, "ok")),
    )
    monkeypatch.setattr(
        update_merge, "_run_update_smoke",
        lambda cmd, timeout_sec=120.0: (calls.append(("smoke", cmd)) or {
            "ok": True, "stdout": "", "stderr": "", "returncode": 0,
        }),
    )

    result = update_merge.update_restart_smoke()

    assert result["ok"] is True
    assert calls[0] == ("deps", "managed_update_pre_restart")
    assert [kind for kind, _payload in calls] == ["deps", "smoke", "smoke"]


def test_restart_smoke_timeout_kills_process_tree(monkeypatch):
    import ouroboros.platform_layer as platform_layer
    from ouroboros.tools import shell_process

    killed = []

    class HungProcess:
        def poll(self):
            return self.returncode

        returncode = 1

        def __init__(self):
            self.calls = 0

        def communicate(self, timeout=None):
            assert self in shell_process._active_subprocesses
            self.calls += 1
            if self.calls == 1:
                raise subprocess.TimeoutExpired(["python"], timeout)
            return "", ""

    proc = HungProcess()
    from tests.test_tracked_tree_containment import fake_tree_read
    fake_tree_read(monkeypatch, proc, remains=False)
    monkeypatch.setattr(update_merge.subprocess, "Popen", lambda *_a, **_k: proc)
    monkeypatch.setattr(platform_layer, "kill_process_tree", lambda value: killed.append(value))

    result = update_merge._run_update_smoke(["python"], timeout_sec=0.01)

    assert (result["ok"], result["returncode"]) == (False, 124)
    assert result["stderr"].endswith("process tree exit confirmed")
    assert killed == [proc]
    assert proc.calls == 2
    assert proc not in shell_process._active_subprocesses


def _smoke_scene(tmp_path, monkeypatch):
    """The static half of the pre-restart smoke, stubbed; the tx marker is real."""
    repo, head = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, head)
    monkeypatch.setattr(update_merge, "managed_update_constitution_present", lambda _ref: True)
    monkeypatch.setattr(git_ops, "git_capture", lambda _cmd: (0, "", ""))
    monkeypatch.setattr(git_ops, "sync_runtime_dependencies", lambda reason: (True, "ok"))
    monkeypatch.setattr(
        update_merge, "_run_update_smoke",
        lambda cmd, timeout_sec=120.0: {"ok": True, "stdout": "", "stderr": "", "returncode": 0},
    )


def test_restart_smoke_real_start_when_the_merge_holds_local_edits(tmp_path, monkeypatch):
    _smoke_scene(tmp_path, monkeypatch)
    update_merge.write_update_tx({
        "phase": "pending_boot_smoke", "stash_sha": "a" * 40, "local_work_carrier": "stash",
    })
    started = []
    monkeypatch.setattr(update_merge, "_merged_server_start_check",
                        lambda: started.append("check") or {"ok": True})

    result = update_merge.update_restart_smoke()

    assert result["ok"] is True
    assert started == ["check"], "a merge over local edits must really start the merged server once (#6015)"


def test_restart_smoke_real_start_refuses_when_the_merged_server_crashes(tmp_path, monkeypatch):
    _smoke_scene(tmp_path, monkeypatch)
    update_merge.write_update_tx({
        "phase": "pending_boot_smoke", "stash_sha": "a" * 40, "local_work_carrier": "stash",
    })
    monkeypatch.setattr(update_merge, "_merged_server_start_check",
                        lambda: {"ok": False, "stderr": "the merged server exited before serving (exit 1)",
                                 "returncode": 1})

    result = update_merge.update_restart_smoke()

    assert result["ok"] is False
    assert "exited before serving" in result["stderr"]


def test_restart_smoke_real_start_never_refuses_an_uncheckable_start(tmp_path, monkeypatch):
    _smoke_scene(tmp_path, monkeypatch)
    update_merge.write_update_tx({
        "phase": "pending_boot_smoke", "stash_sha": "a" * 40, "local_work_carrier": "stash",
    })
    monkeypatch.setattr(update_merge, "_merged_server_start_check",
                        lambda: {"ok": True, "skipped": "merged start could not be checked: busy computer"})

    result = update_merge.update_restart_smoke()

    assert result["ok"] is True
    assert result["skipped"] == "merged start could not be checked: busy computer"


def test_restart_smoke_owes_no_real_start_without_local_edits(tmp_path, monkeypatch):
    _smoke_scene(tmp_path, monkeypatch)
    monkeypatch.setattr(update_merge, "_merged_server_start_check",
                        lambda: pytest.fail("a merge without local edits owes no real start"))

    assert update_merge.update_restart_smoke()["ok"] is True  # no marker at all

    update_merge.write_update_tx({
        "phase": "pending_boot_smoke", "stash_sha": "", "local_work_carrier": "none",
    })
    assert update_merge.update_restart_smoke()["ok"] is True  # the prologue found no dirty work


def _start_stand_in(tmp_path, name, body):
    script = tmp_path / name
    script.write_text("\n".join(body) + "\n", encoding="utf-8")
    return [sys.executable, str(script)]


def _merge_scene(tmp_path, monkeypatch):
    """The pre-restart smoke over a REAL temp repo: git stays real so the merge evidence
    (the merged tree, the merge-base comparison) is the fixture's own."""
    repo, head = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, head)
    monkeypatch.setattr(update_merge, "managed_update_constitution_present", lambda _ref: True)
    monkeypatch.setattr(git_ops, "sync_runtime_dependencies", lambda reason: (True, "ok"))
    monkeypatch.setattr(
        update_merge, "_run_update_smoke",
        lambda cmd, timeout_sec=120.0: {"ok": True, "stdout": "", "stderr": "", "returncode": 0},
    )
    return repo, head


def test_restart_smoke_real_start_when_a_clean_tree_merge_combines_local_and_upstream(tmp_path, monkeypatch):
    """#6015 with a CLEAN working tree: a local commit gives the helper one more required
    argument; an upstream commit adds a call of the helper with the OLD signature in main().
    Git merges them cleanly and there is nothing to stash, so the smoke's local-edits
    evidence is empty — yet the merged main() raises, and only a real start witnesses it.
    The check must not be skipped just because the tree is clean."""
    repo, head = _merge_scene(tmp_path, monkeypatch)
    (repo / "helper.py").write_text("def helper(value):\n    return value\n")
    (repo / "main.py").write_text("def main():\n    print('started')\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base: helper and main")
    base = _git(repo, "rev-parse", "HEAD").stdout.strip()
    # The local commit: the helper gains one more required argument.
    (repo / "helper.py").write_text("def helper(value, extra):\n    return value + extra\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "local: the helper gains an argument")
    local_tip = _git(repo, "rev-parse", "HEAD").stdout.strip()
    # The upstream commit, from the base: a call of the helper with the OLD signature in main().
    _git(repo, "checkout", "-q", "-b", "upstream-sim", base)
    (repo / "main.py").write_text("import helper\n\n\ndef main():\n    helper(1)\n    print('started')\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "upstream: call the helper in main")
    target = _git(repo, "rev-parse", "HEAD").stdout.strip()
    _git(repo, "checkout", "-q", head)
    merged = _git(repo, "merge", "--no-edit", "upstream-sim")
    assert merged.returncode == 0, f"the two sides must merge cleanly: {merged.stderr}"
    assert _git(repo, "status", "--porcelain").stdout.strip() == ""  # clean: nothing to stash
    update_merge.write_update_tx({
        "phase": "pending_boot_smoke", "pre_restart_smoke": "pending",
        "pre_update_sha": local_tip, "target_sha": target,
        "stash_sha": "", "local_work_carrier": "none",
    })
    assert update_merge._update_tx_holds_local_work() is False  # the old evidence: nothing to stash
    seen = []

    def _witness_merged_main():
        """The real start's witness: run the merged tree's main() the way the server does."""
        seen.append("check")
        proc = subprocess.run([sys.executable, "-c", "import main; main.main()"],
                              cwd=str(repo), capture_output=True, text=True)
        if proc.returncode != 0:
            return {"ok": False, "returncode": proc.returncode,
                    "stderr": f"the merged server exited before serving (exit {proc.returncode}): {proc.stderr}"}
        return {"ok": True}

    monkeypatch.setattr(update_merge, "_merged_server_start_check", _witness_merged_main)

    result = update_merge.update_restart_smoke()

    assert seen == ["check"], (
        "a clean merge of local commits with upstream changes must really start the merged "
        "server once (#6015): nothing to stash must not skip the check")
    assert result["ok"] is False
    assert "exited before serving" in result["stderr"]


def test_restart_smoke_owes_no_real_start_for_a_fast_forward(tmp_path, monkeypatch):
    """No local commits ride the update: the tree is exactly the upstream one, so no local
    work can interact with it and the smoke owes no real start beyond its usual gates."""
    repo, _head = _merge_scene(tmp_path, monkeypatch)
    first = _git(repo, "rev-parse", "HEAD").stdout.strip()
    (repo / "a.txt").write_text("upstream only\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "upstream commit")
    second = _git(repo, "rev-parse", "HEAD").stdout.strip()
    update_merge.write_update_tx({
        "phase": "pending_boot_smoke", "pre_update_sha": first, "target_sha": second,
        "stash_sha": "", "local_work_carrier": "none",
    })
    monkeypatch.setattr(update_merge, "_merged_server_start_check",
                        lambda: pytest.fail("a fast-forward carries only upstream work: no real start owed"))

    assert update_merge.update_restart_smoke()["ok"] is True


def test_merged_start_check_refuses_a_server_that_dies_before_serving(tmp_path, monkeypatch):
    _start_scene(tmp_path, monkeypatch)
    command = _start_stand_in(tmp_path, "crash.py", [
        "import sys, time",
        "time.sleep(0.2)",
        "sys.stderr.write('Traceback: boom in main()\\n')",
        "sys.exit(1)",
    ])

    result = update_merge._merged_server_start_check(server_command=command)

    assert result["ok"] is False
    assert result["returncode"] == 1
    assert "exited before serving" in result["stderr"] and "boom in main()" in result["stderr"]


def test_merged_start_check_passes_a_server_that_serves_health(tmp_path, monkeypatch):
    _start_scene(tmp_path, monkeypatch)
    command = _start_stand_in(tmp_path, "healthy.py", [
        "import http.server, os",
        "class Handler(http.server.BaseHTTPRequestHandler):",
        "    def do_GET(self):",
        "        self.send_response(200)",
        "        self.send_header('Content-Length', '2')",
        "        self.end_headers()",
        "        self.wfile.write(b'ok')",
        "    def log_message(self, *_args):",
        "        pass",
        "port = int(os.environ['OUROBOROS_SERVER_PORT'])",
        "http.server.ThreadingHTTPServer(('127.0.0.1', port), Handler).serve_forever()",
    ])

    result = update_merge._merged_server_start_check(server_command=command)

    assert result["ok"] is True


def test_merged_start_check_runs_off_the_live_checkout_and_outside_its_marker(tmp_path, monkeypatch):
    """#6015 review: the second server must not share the first one's checkout or its update
    marker. A probe booted on the live checkout reads the live tx under repo/.git and takes
    the update-recovery path over the transaction the apply is mid-flight through; the
    isolated checkout it must run from sees neither the marker nor the live tree's own files."""
    repo, _head = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, _head)
    update_merge.write_update_tx({"phase": "pending_boot_smoke", "stash_sha": "a" * 40,
                                  "local_work_carrier": "stash"})
    (repo / "sentinel-untracked.txt").write_text("the live checkout's own file\n")
    monkeypatch.setenv("OUROBOROS_TEST_LIVE_REPO", str(repo))
    probe = _start_stand_in(tmp_path, "isolation-probe.py", [
        "import http.server, os, sys",
        "live = os.path.realpath(os.environ['OUROBOROS_TEST_LIVE_REPO'])",
        "here = os.path.realpath(os.getcwd())",
        "shared = (here == live",
        "          or os.path.exists(os.path.join(here, '.git', 'ouroboros-update-tx.json'))",
        "          or os.path.exists(os.path.join(here, 'sentinel-untracked.txt')))",
        "if shared:",
        "    sys.stderr.write('the probe ran on the live checkout or saw its update marker\\n')",
        "    sys.exit(1)",
        "class Handler(http.server.BaseHTTPRequestHandler):",
        "    def do_GET(self):",
        "        self.send_response(200)",
        "        self.send_header('Content-Length', '2')",
        "        self.end_headers()",
        "        self.wfile.write(b'ok')",
        "    def log_message(self, *_args):",
        "        pass",
        "port = int(os.environ['OUROBOROS_SERVER_PORT'])",
        "http.server.ThreadingHTTPServer(('127.0.0.1', port), Handler).serve_forever()",
    ])

    result = update_merge._merged_server_start_check(server_command=probe)

    assert result["ok"] is True, f"the probe must run isolated from the live checkout: {result}"
    # The live transaction and the live tree are untouched by the probe.
    assert update_merge.read_update_tx()["phase"] == "pending_boot_smoke"
    assert (repo / "sentinel-untracked.txt").exists()


def _start_scene(tmp_path, monkeypatch):
    """A real repo for the start check: its isolated-checkout step clones HEAD, so git stays
    real here — the smoke scene's git_capture stub would fake the clone away."""
    repo, head = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, head)
    return repo


def test_merged_start_check_does_not_refuse_a_start_that_could_not_finish(tmp_path, monkeypatch):
    _start_scene(tmp_path, monkeypatch)
    monkeypatch.setattr(update_merge, "_MERGED_START_WAIT_SEC", 1.0)
    hanging = _start_stand_in(tmp_path, "hang.py", ["import time", "time.sleep(300)"])

    result = update_merge._merged_server_start_check(server_command=hanging)

    assert result["ok"] is True
    assert result.get("skipped")
    exited_clean = _start_stand_in(tmp_path, "quiet.py", ["import sys", "sys.exit(0)"])
    result = update_merge._merged_server_start_check(server_command=exited_clean)
    assert result["ok"] is True and result.get("skipped")
    refused_spawn = [str(tmp_path / "no-such-executable"), "x"]
    result = update_merge._merged_server_start_check(server_command=refused_spawn)
    assert result["ok"] is True and "could not be checked" in result["skipped"]


def test_boot_recovery_diverged_keeps_worker_commit(tmp_path, monkeypatch):
    """A real reviewed commit that landed on top during resolution is NEVER reset away."""
    repo, head, plan = _conflict_repo(tmp_path, monkeypatch)
    # A worker landed a real reviewed commit on top of the pre-update base during resolution.
    _git(repo, "reset", "--hard", plan["base_sha"])
    (repo / "a.txt").write_text("a worker's reviewed change\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "unrelated reviewed commit")
    worker_head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    update_merge.write_update_tx({
        "phase": "assisted_resolution", "task_id": "t",
        "pre_update_sha": plan["base_sha"], "pre_update_branch": head,
        "local_snapshot": plan["local_snapshot"], "target_sha": plan["target_sha"],
    })
    res = update_merge.finalize_managed_update_on_boot(supervisor_ready=True)
    assert res.get("abandoned") is True, res
    # The worker's commit survives; the tx is cleared (no destructive rollback).
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == worker_head
    assert update_merge.read_update_tx_strict()[0] == "absent"


def test_boot_recovery_rolls_back_interrupted_materialization(tmp_path, monkeypatch):
    repo, head, plan = _conflict_repo(tmp_path, monkeypatch)
    import supervisor.workers as workers

    gate_calls = []
    monkeypatch.setattr(
        workers,
        "close_repo_writer_admission",
        lambda reason: gate_calls.append(("close", reason)),
    )
    monkeypatch.setattr(
        workers,
        "open_repo_writer_admission_after_update_abort",
        lambda expected_reason="": gate_calls.append(("open", expected_reason)) or True,
    )
    _git(repo, "reset", "--hard", "HEAD")
    _git(repo, "clean", "-fd")
    _git(repo, "checkout", "-B", head, plan["local_snapshot"])
    _git(repo, "merge", "--no-commit", "--no-ff", plan["target_sha"])
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == plan["local_snapshot"]
    update_merge.write_update_tx({
        "phase": "materializing_assisted", "task_id": "t",
        "pre_update_sha": plan["base_sha"], "pre_update_branch": head,
        "local_snapshot": plan["local_snapshot"], "target_sha": plan["target_sha"],
    })

    result = update_merge.finalize_managed_update_on_boot(supervisor_ready=True)

    assert result.get("rolled_back") is True, result
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == plan["base_sha"]
    assert update_merge._merge_head_sha() == ""
    assert update_merge.read_update_tx()["phase"] == update_merge.MARKER_CLEANUP_RETRY_PHASE
    assert gate_calls == [("close", "managed_update:rollback")]


def test_dirty_local_work_is_in_the_reviewed_diff(tmp_path, monkeypatch):
    """P3 regression: the owner's uncommitted/untracked local work must be part of the staged
    diff reviewed against pre_update_sha — never reachable in history as an unreviewed parent."""
    repo, head = _init_repo(tmp_path)
    _git(repo, "checkout", "-q", "-b", "remote-sim")
    (repo / "b.txt").write_text("official addition\n")  # disjoint official change (clean merge)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "official adds b")
    _git(repo, "checkout", "-q", head)
    (repo / "secret_local.txt").write_text("owner uncommitted work\n")  # untracked dirty work
    _point_at(monkeypatch, tmp_path, repo, head)
    plan = update_merge.plan_managed_update_merge(fetch=False)
    assert int(plan["local_dirty_count"]) > 0

    ok, msg, _m0 = update_merge.materialize_assisted_merge_live(
        head, plan["local_snapshot"], plan["target_sha"], plan["base_sha"]
    )
    assert ok, msg
    _git(repo, "add", "-A")
    # The reviewed baseline is pre_update_sha — the dirty/untracked file appears in the diff,
    # so commit_reviewed's triad/scope WILL see it (it cannot slip in unreviewed).
    staged = _git(repo, "diff", "--cached", "--name-only", plan["base_sha"]).stdout.split()
    assert "secret_local.txt" in staged, staged
    assert "b.txt" in staged  # the official change is in the same reviewed diff


def _stub_worker_gates(monkeypatch):
    """Stub pool and saved-work handoff outside these Git-focused rollback tests."""
    import supervisor.workers as workers

    monkeypatch.setattr(workers, "ensure_worker_pool_started", lambda **_kwargs: True)
    monkeypatch.setattr(update_merge, "refuse_unready_boot_resolver", lambda: {})
    monkeypatch.setattr(workers, "close_repo_writer_admission", lambda reason, **_kw: None)
    monkeypatch.setattr(workers, "open_repo_writer_admission_after_update_abort",
                        lambda expected_reason="": True)


def _supervisor_events(tmp_path, event_type):
    path = tmp_path / "data" / "logs" / "supervisor.jsonl"
    if not path.is_file():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [row for row in rows if row.get("type") == event_type]


def _materialized_conflict_tx(tmp_path, monkeypatch):
    """A live materialized assisted merge with an UNCOMMITTED resolution in the worktree."""
    repo, head, plan = _conflict_repo(tmp_path, monkeypatch)
    ok, msg, _m0 = update_merge.materialize_assisted_merge_live(
        head, plan["local_snapshot"], plan["target_sha"], plan["base_sha"]
    )
    assert ok, msg
    (repo / "a.txt").write_text("the resolver's precious resolution\n")
    tx = {
        "phase": "assisted_resolution", "task_id": "resolver",
        "pre_update_sha": plan["base_sha"], "pre_update_branch": head,
        "local_snapshot": plan["local_snapshot"], "target_sha": plan["target_sha"],
    }
    update_merge.write_update_tx(tx)
    return repo, head, plan, tx


@pytest.mark.parametrize("cause", ["boot_source", "lock", "foreign"])
def test_unproved_boot_never_dispatches_a_saved_resolver(tmp_path, monkeypatch, cause):
    from supervisor import workers

    repo, _head, _plan, tx = _materialized_conflict_tx(tmp_path, monkeypatch)
    monkeypatch.setattr(update_merge, "_unrecorded_assisted_hold", None)
    marker = update_merge._update_tx_marker_path()
    index = repo / ".git" / "index"
    resolution = repo / "a.txt"
    task = {"id": "resolver", "metadata": _authority_metadata(tx)}
    before = [p.read_bytes() for p in (marker, index, resolution)]
    assert workers.repo_writer_task_allowed(task)
    with monkeypatch.context() as refused:
        def unexpected(*_args, **_kwargs):
            pytest.fail("unproved boot reached checkout recovery")

        refused.setattr(update_merge, "_observe_assisted_checkout", unexpected)
        if cause == "lock":
            def busy():
                raise RuntimeError("The managed lock belongs to another process")

            refused.setattr(update_merge, "acquire_update_lock", busy)
            refused.setattr(update_merge, "read_update_tx_strict", unexpected)
            result = update_merge.finalize_managed_update_on_boot()
            assert result["reason"] == "managed update lock unavailable"
        elif cause == "boot_source":
            result = update_merge.finalize_managed_update_on_boot(boot_source=(repo.resolve(), "0" * 40))
            assert result["reason"] == "colab_boot_source_mismatch"
        else:
            (repo / ".git" / git_ops.MANAGED_REPO_META_NAME).write_text(json.dumps({
                "colab_source_mode": True, "managed_repo_dir": str(tmp_path / "somewhere-else"),
            }), encoding="utf-8")
            result = update_merge.finalize_managed_update_on_boot()
            assert result["reason"] == "foreign_colab_checkout" and not update_merge.active_update_tx()
    assert before == [p.read_bytes() for p in (marker, index, resolution)]
    assert not workers.repo_writer_task_allowed(task)
    if cause == "foreign":
        return

    _stub_worker_gates(monkeypatch)
    enqueued = []
    monkeypatch.setattr(update_merge, "enqueue_assisted_resolution_task", lambda row: enqueued.append(row.copy()) or "resolver")
    result = update_merge.finalize_managed_update_on_boot()
    assert result["resumed"] and enqueued[0]["task_id"] == task["id"]
    assert workers.repo_writer_task_allowed(task) and resolution.read_bytes() == before[-1]


def test_boot_does_not_rematerialize_a_paused_assisted_merge_with_no_marker(tmp_path, monkeypatch):
    from ouroboros.owner_pause import install_fence
    from ouroboros.task_results import write_task_result

    repo, _head, _plan, tx = _materialized_conflict_tx(tmp_path, monkeypatch)
    monkeypatch.setattr(update_merge, "_unrecorded_assisted_hold", None)
    marker = update_merge._update_tx_marker_path()
    index = repo / ".git" / "index"
    resolution = repo / "a.txt"
    (repo / ".git" / "MERGE_HEAD").unlink()
    write_task_result(git_ops.DRIVE_ROOT, "resolver", "running")
    install_fence(git_ops.DRIVE_ROOT, "resolver", request_id="owner-paused")
    before = [p.read_bytes() for p in (marker, index, resolution)]

    def unexpected(*_args, **_kwargs):
        pytest.fail("paused work must not be re-staged, rolled back or admitted")

    for name in ("_rematerialize_assisted_on_boot", "rollback_managed_update_on_boot", "enqueue_assisted_resolution_task"):
        monkeypatch.setattr(update_merge, name, unexpected)
    assert update_merge.finalize_managed_update_on_boot()["reason"] == "unknown_assisted_state"
    assert not update_merge.authorized_assisted_task("resolver", _authority_metadata(tx))
    assert before == [p.read_bytes() for p in (marker, index, resolution)]


@pytest.mark.parametrize("door", ["rollback", "orphan", "legacy-orphan"])
def test_unverified_assisted_checkout_cannot_be_rolled_back(tmp_path, monkeypatch, door):
    repo, _head, _plan, tx = _materialized_conflict_tx(tmp_path, monkeypatch)
    monkeypatch.setattr(update_merge, "_unrecorded_assisted_hold", None)
    if door == "legacy-orphan":
        tx["stash_restored"] = True
        update_merge.write_update_tx(tx)
    marker = update_merge._update_tx_marker_path()
    index = repo / ".git" / "index"
    resolution = repo / "a.txt"
    before = [p.read_bytes() for p in (marker, index, resolution)]
    # A terminal hook may have no server boot proof. A usable alternate index grants no authority.
    alternate = tmp_path / "other-index"
    alternate.write_bytes(before[1])
    monkeypatch.setenv("GIT_INDEX_FILE", str(alternate))

    def unexpected(*_args, **_kwargs):
        pytest.fail("unverified rollback reached Git after seeing a foreign index")

    monkeypatch.setattr(git_ops, "git_capture", unexpected)
    monkeypatch.setattr(git_ops, "rescue_git_capture", unexpected)
    if door == "rollback":
        outcome = update_merge.rollback_managed_update("test-redirected-checkout")
        assert not outcome[0] and outcome.before_tree_effects is True and "GIT_INDEX_FILE" in outcome[1]
    else:
        result = update_merge.abort_orphaned_assisted_tx("resolver", _authority_metadata(tx))
        assert not result["acted"] and result["reason"] == "unknown_assisted_state"
        assert update_merge.assisted_recovery_held(tx)
    assert [p.read_bytes() for p in (marker, index, resolution)] == before
    assert alternate.read_bytes() == before[1]


def test_orphan_rollback_rescues_uncommitted_resolutions(tmp_path, monkeypatch):
    repo, head, plan, tx = _materialized_conflict_tx(tmp_path, monkeypatch)
    _stub_worker_gates(monkeypatch)
    # A rollback rescue must never flip an active evolution transaction to "abandoned".
    monkeypatch.setattr(
        git_ops, "_link_rescue_to_evolution_transaction",
        lambda *_a, **_k: (_ for _ in ()).throw(
            AssertionError("rollback rescue must not link to the evolution tx")
        ),
    )

    result = update_merge.abort_orphaned_assisted_tx("resolver", _authority_metadata(tx))

    assert result.get("rolled_back") is True, result
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == plan["base_sha"]
    rescue_dirs = list((tmp_path / "data" / "archive" / "rescue").iterdir())
    assert len(rescue_dirs) == 1
    assert "the resolver's precious resolution" in (
        rescue_dirs[0] / "changes.diff"
    ).read_text(encoding="utf-8")
    meta = json.loads((rescue_dirs[0] / "rescue_meta.json").read_text(encoding="utf-8"))
    assert meta["reason"] == "managed_update_rollback:assisted_resolution_orphaned"
    assert meta["merge_head"] == plan["target_sha"]
    assert int(meta["unmerged_count"]) > 0
    assert meta["rescue_stash_error"]  # stash create fails on an unmerged index — disclosed
    assert (rescue_dirs[0] / "unmerged.txt").read_text(encoding="utf-8").strip()
    # The hook writes its own durable line BEFORE the destructive reset — a crash
    # between clear_update_tx and the terminal event cannot hide the rescue.
    captured = _supervisor_events(tmp_path, "managed_update_rescue_captured")
    assert captured and captured[-1]["rescue_path"] == str(rescue_dirs[0])
    rolled = _supervisor_events(tmp_path, "managed_update_rolled_back")
    assert rolled and rolled[-1]["rescue_path"] == str(rescue_dirs[0])
    assert rolled[-1]["reason"] == "assisted_resolution_orphaned"
    assert rolled[-1].get("rescue_ts")


def test_tests_evidence_records_only_for_authorized_resolver_and_live_suite(tmp_path, monkeypatch):
    """Single-run contract (Q10): the pre-commit proof is recorded only by the
    AUTHORIZED resolver and only when the suite actually ran (an env-disabled
    suite must not forge a proof)."""
    from ouroboros import preflight_runner as pr
    from ouroboros.commit_admission import preflight_test_proof_matches
    from tests.test_git_review_preflight_gate import _stub_preflight_lanes

    repo, head, plan, tx = _materialized_conflict_tx(tmp_path, monkeypatch)
    meta = _authority_metadata(tx)
    lanes = _stub_preflight_lanes(repo, monkeypatch)
    ctx = SimpleNamespace(task_id="resolver", task_metadata=meta, repo_dir=repo)
    assert update_merge.record_managed_tests_proof(ctx) == ""  # no execution yet
    monkeypatch.setenv("OUROBOROS_PRE_PUSH_TESTS", "0")
    assert update_merge.record_managed_tests_proof(ctx) == ""
    monkeypatch.setenv("OUROBOROS_PRE_PUSH_TESTS", "1")

    # The proof covers what the hermetic runner actually tests: the live
    # worktree projection INCLUDING unstaged edits and untracked files.
    (repo / "a.txt").write_text("the resolver's precious resolution, unstaged\n")
    (repo / "untracked_helper.py").write_text("VALUE = 1\n")
    assert pr.run_hermetic_pytest(repo, ctx=ctx, phase=pr.PRE_COMMIT_PHASE) is None
    tree = update_merge.record_managed_tests_proof(ctx)
    assert tree and len(lanes) == 2 and preflight_test_proof_matches(ctx, repo)
    assert _git(repo, "show", f"{tree}:untracked_helper.py").stdout == "VALUE = 1\n"
    assert "the resolver's precious resolution" in _git(repo, "show", f"{tree}:a.txt").stdout
    assert update_merge.managed_tests_evidence_covers(tree)
    assert not update_merge.managed_tests_evidence_covers("0" * 40)
    assert not update_merge.managed_tests_evidence_covers("")
    foreign = SimpleNamespace(**{**vars(ctx), "task_id": "other-task"})
    assert update_merge.record_managed_tests_proof(foreign, force=True) == ""
    # The copied symlink is a regular file in the tested projection, which
    # cannot prove the live candidate's different tree even after green lanes.
    (repo / "sneaky_link").symlink_to("a.txt")
    assert pr.run_hermetic_pytest(repo, ctx=ctx, phase=pr.PRE_COMMIT_PHASE) is None
    assert len(lanes) == 4 and not preflight_test_proof_matches(ctx, repo)


def test_managed_post_commit_gate_reuses_matching_workload_proof(tmp_path, monkeypatch):
    """The managed gate's mandate is 'the suite provably ran green on the exact
    committed tree' — proof-by-identity skips the duplicate run; any mismatch
    still pays a fresh mandatory run. Synthesis F2: the AUTHORITY is the
    process-held ctx record — FORGED durable ``tests_evidence`` (the tx marker
    is a plain resolver-writable file) never suppresses the mandatory run."""
    from ouroboros import preflight_runner as pr
    from ouroboros.tools import git as git_tool
    from tests.test_git_review_preflight_gate import _stub_preflight_lanes

    repo, head = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, head)
    ran = _stub_preflight_lanes(repo, monkeypatch)
    _git(repo, "commit", "-qm", "candidate with suite").check_returncode()
    committed_tree = _git(repo, "rev-parse", "HEAD^{tree}").stdout.strip()
    ctx = SimpleNamespace(repo_dir=str(repo), emit_progress_fn=lambda *_a, **_k: None)

    assert pr.run_hermetic_pytest(repo, ctx=ctx, phase=pr.PRE_COMMIT_PHASE) is None
    proof = ctx._preflight_test_proof
    assert proof.tree == committed_tree and len(ran) == 2
    assert git_tool._managed_post_commit_tests_gate(
        ctx, "msg", 0.0, True, [""], {"target_sha": "x" * 40},
    ) is None
    assert len(ran) == 2 and ctx._preflight_test_proof is proof

    # F2(a): a FORGED durable evidence file (tree matches the committed tree)
    # WITHOUT a ctx record -> the gate still runs the mandatory suite.
    update_merge.write_update_tx({
        "phase": "assisted_resolution", "task_id": "resolver",
        "tests_evidence": {"tree": committed_tree},
    })
    forged_ctx = SimpleNamespace(repo_dir=str(repo), emit_progress_fn=lambda *_a, **_k: None)
    # An old tree-set spelling is also insufficient; it is negative evidence
    # in this fixture, never installed as the successful proof.
    forged_ctx._managed_tests_proof_trees = {committed_tree}
    ran.clear()
    assert git_tool._managed_post_commit_tests_gate(
        forged_ctx, "msg", 0.0, True, [""], {"target_sha": "x" * 40},
    ) is None
    assert len(ran) == 2, "forged durable/legacy evidence suppressed the mandatory lanes"

    # Mismatched ctx proof -> the mandatory run still happens too.
    ctx._preflight_test_proof = proof._replace(tree="0" * 40)
    ran.clear()
    assert git_tool._managed_post_commit_tests_gate(
        ctx, "msg", 0.0, True, [""], {"target_sha": "x" * 40},
    ) is None
    assert len(ran) == 2


def test_rollback_preserves_uncommitted_resolution_on_deterministic_branch(tmp_path, monkeypatch):
    """An aborted resolution survives on ``failed-update-<target12>`` as a synthetic
    commit (private index — plain write-tree is fatal on an unmerged index) with the
    natural [pre, target] parents, and a retry can find it by the target alone."""
    repo, head, plan, tx = _materialized_conflict_tx(tmp_path, monkeypatch)
    _stub_worker_gates(monkeypatch)

    ok, msg = update_merge.rollback_managed_update("preserve_test")

    assert ok, msg
    name = f"failed-update-{plan['target_sha'][:12]}"
    assert name in msg
    kept = _git(repo, "rev-parse", name).stdout.strip()
    parents = _git(repo, "rev-list", "--parents", "-n", "1", kept).stdout.split()
    assert parents[1:] == [plan["base_sha"], plan["target_sha"]]
    assert "the resolver's precious resolution" in _git(repo, "show", f"{name}:a.txt").stdout
    rolled = _supervisor_events(tmp_path, "managed_update_rolled_back")
    assert rolled and rolled[-1]["failed_update_ref"] == name
    # A later retry of the SAME target finds the preserved attempt by target alone.
    assert update_merge.existing_failed_update_ref(plan["target_sha"]) == name
    # And the branch name reaches the resolver's objective text on that retry.
    retry_tx = dict(tx)
    retry_tx["failed_update_ref"] = name
    from supervisor.update_merge_policy import assisted_objective

    assert name in assisted_objective(retry_tx)


def test_replayed_rollback_does_not_clobber_the_preserved_attempt(tmp_path, monkeypatch):
    """A rollback replay (crash after the destructive reset) re-enters with a clean
    tree at the pre-update sha: it must NOT overwrite the deterministic branch —
    which holds the real attempt — with the bare base, and a rollback that never
    materialized anything must not mint a junk branch at all."""
    repo, head, plan, tx = _materialized_conflict_tx(tmp_path, monkeypatch)
    _stub_worker_gates(monkeypatch)
    name = f"failed-update-{plan['target_sha'][:12]}"

    ok, msg = update_merge.rollback_managed_update("first")
    assert ok, msg
    kept = _git(repo, "rev-parse", name).stdout.strip()
    assert kept != plan["base_sha"]  # a real attempt, not the base

    # Replay: boot re-enters rolling_back with a fresh tx, tree clean at pre.
    update_merge.write_update_tx({
        "pre_update_sha": plan["base_sha"], "pre_update_branch": head,
        "target_sha": plan["target_sha"],
    })
    ok2, msg2 = update_merge.rollback_managed_update("replay")
    assert ok2, msg2
    assert _git(repo, "rev-parse", name).stdout.strip() == kept, (
        "the replayed rollback overwrote the preserved attempt with the pre-update base"
    )
    # Never-materialized rollback of a DIFFERENT target mints no junk branch.
    other_target = "f" * 40
    update_merge.write_update_tx({
        "pre_update_sha": plan["base_sha"], "pre_update_branch": head,
        "target_sha": other_target,
    })
    ok3, _msg3 = update_merge.rollback_managed_update("no_mutation")
    assert ok3
    assert _git(repo, "rev-parse", f"failed-update-{other_target[:12]}").returncode != 0
    assert update_merge.existing_failed_update_ref(other_target) == ""
    # And the retry pointer filters a branch that merely sits on the base.
    _git(repo, "branch", "-f", f"failed-update-{other_target[:12]}", plan["base_sha"])
    assert update_merge.existing_failed_update_ref(other_target, not_at=plan["base_sha"]) == ""


def test_boot_diverged_abandon_restores_the_stash(tmp_path, monkeypatch):
    """The diverged-abandon branch clears the tx — the only pointer that a stash
    restore is owed — so it must bring the owner's stashed work back first."""
    repo, head = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, head)
    pre = _git(repo, "rev-parse", "HEAD").stdout.strip()
    (repo / "precious.txt").write_text("owner work\n")
    status, stash_sha, error = update_merge.stash_local_changes_for_update("diverge-test")
    assert status == "ok" and stash_sha, error
    # A real reviewed commit lands on top while the update is in flight.
    (repo / "landed.txt").write_text("reviewed\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "landed on top")
    update_merge.write_update_tx({
        "phase": "assisted_resolution", "task_id": "resolver",
        "pre_update_sha": pre, "pre_update_branch": head,
        "local_snapshot": pre, "target_sha": "e" * 40,
        "stash_sha": stash_sha, "local_work_carrier": "stash",
    })
    _stub_worker_gates(monkeypatch)

    result = update_merge.finalize_managed_update_on_boot(supervisor_ready=True)

    assert result.get("abandoned") is True, result
    assert (repo / "precious.txt").read_text() == "owner work\n", (
        "the abandoned update dropped the tx without restoring the owner's stash"
    )
    assert update_merge.read_update_tx() == {}


def test_boot_diverged_does_not_apply_the_stash_to_another_branch(tmp_path, monkeypatch):
    repo, branch = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, branch)
    base = _git(repo, "rev-parse", "HEAD").stdout.strip()
    work = repo / "precious.txt"
    work.write_text("owner work\n", encoding="utf-8")
    status, stash, error = update_merge.stash_local_changes_for_update("diverged-branch")
    assert status == "ok" and stash, error
    assert _git(repo, "checkout", "-qb", "another-branch").returncode == 0
    assert _git(repo, "commit", "--allow-empty", "-qm", "later work").returncode == 0
    tx = {"phase": "assisted_resolution", "task_id": "resolver", "pre_update_branch": branch,
          "pre_update_sha": base, "target_sha": "f" * 40, "stash_sha": stash}
    update_merge.write_update_tx(tx)

    result = update_merge.finalize_managed_update_on_boot()

    assert result["reason"] == "unknown_assisted_state" and not result.get("abandoned")
    assert _git(repo, "branch", "--show-current").stdout.strip() == "another-branch"
    assert not work.exists()
    assert update_merge.read_update_tx()["stash_sha"] == stash


def test_materialize_projects_fork_only_version_bump_to_target(tmp_path, monkeypatch):
    """Q8 is unconditional: a fork-only VERSION bump (target side unchanged, so no
    conflict) still lands under the official target's version."""
    repo, head = _init_repo(tmp_path)
    (repo / "VERSION").write_text("1.0.0\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "version base")
    _git(repo, "checkout", "-q", "-b", "remote-sim")
    (repo / "official.txt").write_text("official\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "official change, VERSION untouched")
    _git(repo, "checkout", "-q", head)
    (repo / "VERSION").write_text("1.0.1\n")  # fork-only bump
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "fork bump")
    _point_at(monkeypatch, tmp_path, repo, head)
    plan = update_merge.plan_managed_update_merge(fetch=False)

    ok, msg, _m0 = update_merge.materialize_assisted_merge_live(
        head, plan["base_sha"], plan["target_sha"], plan["base_sha"]
    )

    assert ok, msg
    assert "VERSION projected to the target's version" in msg
    assert _git(repo, "show", ":VERSION").stdout == "1.0.0\n"
    assert (repo / "VERSION").read_text() == "1.0.0\n"


def test_boot_cap_rollback_rescues_before_reset(tmp_path, monkeypatch):
    repo, head, plan, tx = _materialized_conflict_tx(tmp_path, monkeypatch)
    tx["resolution_attempts"] = 4  # past _ASSISTED_BOOT_ATTEMPT_CAP on the next boot
    update_merge.write_update_tx(tx)
    _stub_worker_gates(monkeypatch)

    result = update_merge.finalize_managed_update_on_boot(supervisor_ready=True)

    assert result.get("rolled_back") is True, result
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == plan["base_sha"]
    rescue_dirs = list((tmp_path / "data" / "archive" / "rescue").iterdir())
    assert len(rescue_dirs) == 1
    assert "the resolver's precious resolution" in (
        rescue_dirs[0] / "changes.diff"
    ).read_text(encoding="utf-8")
    rolled = _supervisor_events(tmp_path, "managed_update_rolled_back")
    assert rolled and rolled[-1]["rescue_path"] == str(rescue_dirs[0])
    assert rolled[-1]["reason"] == "assisted_resolution_expired"


def test_boot_counts_only_the_starts_that_brought_a_merge_nothing(tmp_path, monkeypatch):
    """My human closes the app every evening while I merge an update with their own changes. A start that finds the merge
    further along, or waiting for money, is the first again; the fourth start used to roll it back, paid work and all.
    A merge that stands still is still given up after three."""
    from supervisor import workers

    repo, _head, plan, _tx = _materialized_conflict_tx(tmp_path, monkeypatch)
    monkeypatch.setattr(update_merge, "enqueue_assisted_resolution_task", lambda current: "resolver")
    _stub_worker_gates(monkeypatch)

    def starts(times):
        return [update_merge.finalize_managed_update_on_boot().get("resolution_attempts") for _ in range(times)]

    for evening in range(4):
        (repo / "a.txt").write_text(f"resolved as far as step {evening}\n", encoding="utf-8")
        assert starts(1) == [1]
    assert starts(2) == [2, 3]
    for pause in ({"status": "paused_before_dispatch", "continuation": "working"}, {"reason": "budget", "checkpoint": {"pause_id": "p"}}):
        with monkeypatch.context() as money:  # both rows the queue keeps for it: refused before its first call, stopped in mid-work
            money.setattr(workers, "PENDING", [{"id": "resolver", "_budget_pause": pause}, {"id": "another"}])
            assert starts(1) == [1]
    with monkeypatch.context() as own:  # my human's own Pause rides the same marker, and is no wait for money
        own.setattr(workers, "PENDING", [{"id": "resolver", "_budget_pause": {"reason": "owner", "checkpoint": {"pause_id": "p"}}}])
        assert starts(2) == [2, 3]
    (repo / "a.txt").write_text("resolved further, then paused by my human\n", encoding="utf-8")
    with monkeypatch.context() as paused:  # a start under a Pause is not counted, and keeps what it saw of the progress
        paused.setattr(update_merge, "assisted_owner_control", lambda *_args: "pause")
        assert starts(1) == [None]
    assert starts(3) == [1, 2, 3]
    with monkeypatch.context() as unread:  # a full disk: the state of the merge could not be taken, so nothing is given up
        unread.setattr(update_merge, "worktree_snapshot_tree", lambda *_args: ("", "No space left on device"))
        assert starts(1) == [3]
    assert update_merge.finalize_managed_update_on_boot()["rolled_back"] is True
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == plan["base_sha"]


def test_boot_keeps_an_assisted_merge_resolved_to_ours(tmp_path, monkeypatch):
    repo, _head, plan, tx = _materialized_conflict_tx(tmp_path, monkeypatch)
    (repo / "a.txt").write_text(_git(repo, "show", "HEAD:a.txt").stdout, encoding="utf-8")
    assert _git(repo, "add", "a.txt").returncode == 0
    assert not _git(repo, "status", "--porcelain").stdout  # full resolution, not an absent merge
    tx["m0_tree"] = update_merge.worktree_snapshot_tree("HEAD")[0]
    assert tx["m0_tree"]
    update_merge.write_update_tx(tx)
    resumed = []
    monkeypatch.setattr(update_merge, "enqueue_assisted_resolution_task", lambda current: resumed.append(current.copy()) or "resolver")
    _stub_worker_gates(monkeypatch)
    index_before = (repo / ".git" / "index").read_bytes()

    out = update_merge.finalize_managed_update_on_boot()

    assert out["resumed"] and out["resolution_attempts"] == 1 and resumed[0]["task_id"] == "resolver"
    saved = update_merge.read_update_tx()
    assert saved["m0_tree"] == tx["m0_tree"] and saved["conflict_paths"] == []
    assert update_merge._merge_head_sha() == plan["target_sha"]
    assert (repo / ".git" / "index").read_bytes() == index_before
    assert not _git(repo, "status", "--porcelain").stdout
    assert not _supervisor_events(tmp_path, "managed_update_rescue_captured")


@pytest.mark.parametrize(("fault", "attempts"), [
    ("invalid-marker", 1), ("foreign-marker", 4), ("status", 1), ("conflicts", 4),
    ("other-branch", 4), ("other-branch-after-commit", 4),
])
def test_boot_does_not_spend_or_discard_an_assisted_resolution_on_unknown_git(tmp_path, monkeypatch, fault, attempts):
    repo, _head, plan, tx = _materialized_conflict_tx(tmp_path, monkeypatch)
    assert _git(repo, "add", "a.txt").returncode == 0  # a real decision, already staged
    assert _git(repo, "show", ":a.txt").stdout == "the resolver's precious resolution\n"
    tx.update(resolution_attempts=attempts, conflict_paths=["a.txt"], m0_tree=plan["base_sha"])
    update_merge.write_update_tx(tx)
    _stub_worker_gates(monkeypatch)
    marker = repo / ".git" / "MERGE_HEAD"
    status = git_ops.rescue_git_capture
    if fault == "invalid-marker":
        marker.write_bytes(b"not a commit\n")
    elif fault == "foreign-marker":
        marker.write_text(plan["base_sha"] + "\n", encoding="utf-8")
    elif fault == "status":
        monkeypatch.setattr(git_ops, "rescue_git_capture", lambda command: (
            (128, "", "index temporarily unreadable") if command == ["git", "status", "--porcelain"] else status(command)))
    elif fault == "conflicts":
        capture = git_ops._run_git_process_bounded
        monkeypatch.setattr(git_ops, "_run_git_process_bounded", lambda command, **kw: (
            (128, b"", b"conflict inventory unavailable") if "--diff-filter=U" in command else capture(command, **kw)))
    elif fault in {"other-branch", "other-branch-after-commit"}:
        if fault == "other-branch-after-commit":
            assert _git(repo, "commit", "-qm", "not yet verified").returncode == 0
            assert update_merge._assisted_head_state(tx) == "committed" and not marker.exists()
            (repo / "a.txt").write_text("subsequent owner work\n", encoding="utf-8")
        assert _git(repo, "branch", "unrelated", "HEAD").returncode == 0
        assert _git(repo, "symbolic-ref", "HEAD", "refs/heads/unrelated").returncode == 0
    enqueued = []
    monkeypatch.setattr(update_merge, "enqueue_assisted_resolution_task", lambda data: enqueued.append(data) or "resolver")
    tx_path = update_merge._update_tx_marker_path()
    before_tx = tx_path.read_bytes()
    before = {p: p.read_bytes() for p in (repo / ".git" / "index", repo / "a.txt", repo / ".git" / "HEAD")}
    merge_before = marker.read_bytes() if marker.exists() else None

    out = update_merge.finalize_managed_update_on_boot()

    assert out["reason"] == "unknown_assisted_state" and not (out.get("rolled_back") or out.get("abandoned")), out
    assert not enqueued and all(path.read_bytes() == content for path, content in before.items())
    assert update_merge.read_update_tx() == {**json.loads(before_tx), "assisted_recovery_hold": "git_unverified"}
    assert (marker.read_bytes() if marker.exists() else None) == merge_before
    assert not _supervisor_events(tmp_path, "managed_update_rescue_captured")
    assert _supervisor_events(tmp_path, "managed_update_assisted_unknown_state")[-1]["detail"]
    if fault == "status":
        from supervisor import budget_resume, workers

        resolver = {"id": "resolver", "chat_id": 1, "metadata": _authority_metadata(tx)}
        assert not workers.repo_writer_task_allowed(resolver)
        assert budget_resume._restart_or_update_refusal(
            SimpleNamespace(DRIVE_ROOT=git_ops.DRIVE_ROOT), resolver)["error"] == "update_in_progress"
        assert not update_merge.abort_orphaned_assisted_tx("resolver", resolver["metadata"])["acted"]
        assert update_merge.managed_assisted_tx_for("resolver", resolver["metadata"])[1]
        assert all(path.read_bytes() == content for path, content in before.items())
        # A marker from another installation can be out of scope; that does not release its old resolver.
        door = SimpleNamespace(DRIVE_ROOT=git_ops.DRIVE_ROOT, repo_writer_admission_closed=lambda: "",
                               repo_writer_task_allowed=lambda task: "managed_update" not in task.get("metadata", {}))
        assert budget_resume._restart_or_update_refusal(door, resolver)["error"] == (
            "selection_authority_unavailable")
        assert budget_resume._restart_or_update_refusal(door, {"id": "ordinary"}) is None


def test_rollback_on_clean_tree_creates_no_rescue(tmp_path, monkeypatch):
    repo, head = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, head)
    pre = _git(repo, "rev-parse", "HEAD").stdout.strip()
    update_merge.write_update_tx({
        "phase": "pending_boot_smoke", "pre_update_sha": pre, "pre_update_branch": head,
    })
    _stub_worker_gates(monkeypatch)

    ok, _message = update_merge.rollback_managed_update("clean_tree_test")

    assert ok is True
    assert not (tmp_path / "data" / "archive" / "rescue").exists()
    rolled = _supervisor_events(tmp_path, "managed_update_rolled_back")
    assert rolled
    assert "rescue_path" not in rolled[-1]
    assert "rescue_error" not in rolled[-1]


def test_rollback_replay_does_not_duplicate_rescue(tmp_path, monkeypatch):
    """No second snapshot when the tx ALREADY CARRIES a written rollback_rescue marker.

    Honest scope (accepted residual): the guarantee is at-least-once, not exactly-once —
    a crash in the window between creating the rescue dir and writing the tx marker
    replays the rescue and can leave one extra rescue dir on disk. That duplicate is
    cheap and durable; a two-phase planned/captured protocol was explicitly declined
    (Proportionality). This test pins the replay-with-marker case only."""
    repo, head = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, head)
    pre = _git(repo, "rev-parse", "HEAD").stdout.strip()
    (repo / "a.txt").write_text("dirt from the attempt that was already rescued\n")
    update_merge.write_update_tx({
        "phase": "rolling_back", "pre_update_sha": pre, "pre_update_branch": head,
        "rollback_rescue": {"path": "/rescued/earlier", "ref": "refs/rescue/x", "reason": "first"},
    })
    _stub_worker_gates(monkeypatch)
    monkeypatch.setattr(
        git_ops, "rescue_before_destructive_rollback",
        lambda reason, **_kw: (_ for _ in ()).throw(
            AssertionError("a rollback replay must not take a second rescue")
        ),
    )

    ok, _message = update_merge.rollback_managed_update("replay")

    assert ok is True
    rolled = _supervisor_events(tmp_path, "managed_update_rolled_back")
    assert rolled and rolled[-1]["rescue_path"] == "/rescued/earlier"
    assert rolled[-1]["rescue_ref"] == "refs/rescue/x"


def test_rescue_failure_is_fail_open_and_disclosed(tmp_path, monkeypatch):
    """Owner decision 4=A: a failed rescue never blocks the rollback — it is disclosed."""
    repo, head = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, head)
    pre = _git(repo, "rev-parse", "HEAD").stdout.strip()
    (repo / "a.txt").write_text("dirty work the rescue could not save\n")
    update_merge.write_update_tx({
        "phase": "pending_boot_smoke", "pre_update_sha": pre, "pre_update_branch": head,
    })
    _stub_worker_gates(monkeypatch)
    monkeypatch.setattr(
        git_ops, "_create_rescue_snapshot",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("disk full")),
    )

    ok, _message = update_merge.rollback_managed_update("rescue_fail")

    assert ok is True
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == pre
    rolled = _supervisor_events(tmp_path, "managed_update_rolled_back")
    assert rolled and "disk full" in rolled[-1]["rescue_error"]
    assert "rescue_path" not in rolled[-1]
    # The hook also wrote its own durable failure line before the reset.
    failed = _supervisor_events(tmp_path, "managed_update_rescue_failed")
    assert failed and "disk full" in failed[-1]["error"]
    assert failed[-1]["reason"] == "rescue_fail"


def test_failed_rollback_attempt_drops_marker_and_retry_rescues_fresh_tree(tmp_path, monkeypatch):
    """The rescue marker is per-ATTEMPT, not per-tx. A transient failure of the first
    destructive step must drop the just-written marker so the retry re-rescues the
    tree it actually finds — including second-generation work written in between."""
    import pathlib

    repo, head = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, head)
    pre = _git(repo, "rev-parse", "HEAD").stdout.strip()
    (repo / "a.txt").write_text("first-generation resolution\n")
    update_merge.write_update_tx({
        "phase": "assisted_resolution", "task_id": "resolver",
        "pre_update_sha": pre, "pre_update_branch": head,
    })
    _stub_worker_gates(monkeypatch)
    real_git_capture = git_ops.git_capture
    armed = {"on": True}

    def flaky(cmd, *, timeout=None):  # one transient failure (index.lock class) on the first reset
        if armed["on"] and cmd == ["git", "reset", "--hard", "HEAD"]:
            armed["on"] = False
            return 1, "", "fatal: Unable to create '.git/index.lock': File exists."
        return real_git_capture(cmd, timeout=timeout)

    monkeypatch.setattr(git_ops, "git_capture", flaky)

    ok1, msg1 = update_merge.rollback_managed_update("attempt_one")

    assert ok1 is False and "reset failed" in msg1
    assert len(list((tmp_path / "data" / "archive" / "rescue").iterdir())) == 1
    # The stale first-attempt marker is gone — the retry re-runs the hook.
    assert "rollback_rescue" not in update_merge.read_update_tx()

    # The tree keeps moving before the retry (second-generation work).
    (repo / "a.txt").write_text("SECOND-GENERATION resolution\n")
    (repo / "brand_new_untracked.txt").write_text("also new\n")

    ok2, _msg2 = update_merge.rollback_managed_update("attempt_two")

    assert ok2 is True
    rescue_dirs = sorted((tmp_path / "data" / "archive" / "rescue").iterdir())
    assert len(rescue_dirs) == 2, "the retry must take a FRESH rescue of the moved tree"
    rolled = _supervisor_events(tmp_path, "managed_update_rolled_back")
    latest = pathlib.Path(rolled[-1]["rescue_path"])
    assert "SECOND-GENERATION resolution" in (latest / "changes.diff").read_text(encoding="utf-8")
    assert (latest / "untracked" / "brand_new_untracked.txt").exists()


def test_boot_rematerialize_rescues_dirty_work_and_points_resolver_at_it(tmp_path, monkeypatch):
    """The re-materialization reset (boot resume, has_progress=False) rescues surviving
    dirty resolutions, persists the tx pointer BEFORE materialize runs (a crash inside
    it must not lose the pointer), and the resumed resolver's objective points at it.
    A further boot keeps that pointer, because `materialize_assisted_merge_live` sets
    MERGE_HEAD and dirties the tree WITHOUT replaying the rescued edits — dropping the
    pointer on those two signals would lose the rescue nobody has read yet.
    Both boots repeat the comparison of the histories that the start saved, and make none."""
    import supervisor.queue as queue
    import supervisor.workers as workers
    from ouroboros.task_results import write_task_result
    from supervisor.update_merge_policy import duplicate_commit_leads

    repo, head, plan, tx = _materialized_conflict_tx(tmp_path, monkeypatch)
    tx["duplicate_local_commits"] = {
        "scan": "partial", "matches": [{"sha": plan["base_sha"], "subject": "local a", "kind": "patch"}]}
    update_merge.write_update_tx(tx)
    leads = duplicate_commit_leads(tx)
    monkeypatch.setattr(update_merge, "detect_duplicate_local_commits",
                        lambda *_a: pytest.fail("a resumed resolver reads the saved comparison"))
    # The interrupted resolver's readable result: the managed resume of the same id.
    write_task_result(git_ops.DRIVE_ROOT, "resolver", "interrupted", admitted_dispatch="possible")
    (repo / "a.txt").write_text("half-finished resolution\n")
    # The residual class: MERGE_HEAD lost while dirty resolution work survives.
    (repo / ".git" / "MERGE_HEAD").unlink()
    assert update_merge._merge_head_sha() == ""
    _stub_worker_gates(monkeypatch)
    monkeypatch.setattr(workers, "PENDING", [])
    monkeypatch.setattr(workers, "RUNNING", {})
    captured = []
    monkeypatch.setattr(queue, "DRIVE_ROOT", git_ops.DRIVE_ROOT)
    monkeypatch.setattr(queue, "enqueue_task", lambda task, front=False, **_k: captured.append(task) or task)
    persisted_before_materialize = []
    real_materialize = update_merge.materialize_assisted_merge_live

    def spying_materialize(*args, **kwargs):
        persisted_before_materialize.append(
            (update_merge.read_update_tx().get("progress_rescue") or {}).get("path")
        )
        return real_materialize(*args, **kwargs)

    monkeypatch.setattr(update_merge, "materialize_assisted_merge_live", spying_materialize)

    result = update_merge.finalize_managed_update_on_boot(supervisor_ready=True)

    assert result.get("resumed") is True, result
    rescue_dirs = list((tmp_path / "data" / "archive" / "rescue").iterdir())
    assert len(rescue_dirs) == 1
    assert "half-finished resolution" in (
        rescue_dirs[0] / "changes.diff"
    ).read_text(encoding="utf-8")
    # The durable pointer was already on disk when materialize started.
    assert persisted_before_materialize == [str(rescue_dirs[0])]
    stored = update_merge.read_update_tx()
    assert stored["progress_rescue"]["path"] == str(rescue_dirs[0])
    meta = json.loads((rescue_dirs[0] / "rescue_meta.json").read_text(encoding="utf-8"))
    assert meta["reason"] == "managed_update_rescue:assisted_rematerialize"  # not rollback:*
    assert captured, "the resumed resolver task must be enqueued"
    assert str(rescue_dirs[0]) in captured[0]["text"]
    assert plan["base_sha"][:12] in leads and leads in captured[0]["text"]
    # Second boot with the merge state intact (has_progress=True). "MERGE_HEAD +
    # dirty" is exactly what the materialize above just produced, and materialize
    # never re-applies the rescued edits — so this state is NOT evidence that the
    # work came back, and the pointer must survive into the next objective.
    result2 = update_merge.finalize_managed_update_on_boot(supervisor_ready=True)
    assert result2.get("resumed") is True, result2
    assert update_merge.read_update_tx()["progress_rescue"]["path"] == str(rescue_dirs[0])
    assert str(rescue_dirs[0]) in captured[-1]["text"]
    assert "was rescued to" in captured[-1]["text"] and leads in captured[-1]["text"]


@pytest.mark.parametrize("post_read_outage", [False, True])
def test_boot_rematerialize_uses_actual_conflicts_after_projection(tmp_path, monkeypatch, post_read_outage):
    from supervisor import worker_chat_lane, workers

    repo, _branch, plan, tx = _materialized_conflict_tx(tmp_path, monkeypatch)
    (repo / ".git" / "MERGE_HEAD").unlink()
    tx.update(conflict_paths=[], m0_tree=plan["base_sha"], resolution_attempts=0)
    update_merge.write_update_tx(tx)
    _stub_worker_gates(monkeypatch)
    monkeypatch.setattr(workers, "_repo_writer_gate_reason", "")
    monkeypatch.setattr(worker_chat_lane, "preload_owner_control_path", lambda: None)
    admitted = []
    monkeypatch.setattr(update_merge, "enqueue_assisted_resolution_task", lambda current: admitted.append(dict(current)) or "resolver")
    capture = update_merge.live_unmerged_paths
    reads = []

    def inventory():
        paths = capture()
        reads.append(paths)
        return None if post_read_outage and len(reads) == 2 else paths

    monkeypatch.setattr(update_merge, "live_unmerged_paths", inventory)
    result = update_merge.finalize_managed_update_on_boot()

    assert reads[1] == ["a.txt"], reads
    if post_read_outage:
        assert result["reason"] == "unknown_assisted_state" and not admitted
        held = update_merge.read_update_tx()
        assert held["resolution_attempts"] == 0 and held["m0_tree"] != tx["m0_tree"]
        assert held["progress_rescue"]["path"] and workers.repo_writer_admission_closed().startswith("managed_update_tx:")
        assert not workers.repo_writer_task_allowed({"id": "resolver", "metadata": _authority_metadata(tx)})
        result = update_merge.finalize_managed_update_on_boot()
        assert admitted[0]["m0_tree"] == held["m0_tree"] and admitted[0]["progress_rescue"] == held["progress_rescue"]
    assert result["resumed"] and result["resolution_attempts"] == 1
    assert admitted[0]["conflict_paths"] == ["a.txt"] and "assisted_recovery_hold" not in admitted[0]


def test_staged_marker_batch_keeps_binary_and_unusual_filename_bytes(tmp_path, monkeypatch):
    import os
    import stat
    import sys
    from ouroboros import work_domain
    from ouroboros.tools import shell_process

    repo, head = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, head)
    paths = ["space name.txt", "café.txt"]
    if os.name != "nt":
        paths += ["tab\tname.txt", "line\nname.txt"]
    if os.name != "nt" and sys.platform != "darwin":  # APFS refuses a name that is not UTF-8
        paths.append(os.fsdecode(b"raw-\xff.txt"))
    for name in paths:
        (repo / name).write_bytes(b"<<<<<<< ours\n=======\n>>>>>>> theirs\n")
    (repo / "binary.bin").write_bytes(b"\0<<<<<<< ours\n")
    _git(repo, "add", "-A")
    real_start, sources = shell_process.contained_popen, []

    def start(factory, cmd, **kwargs):
        if cmd[-2:] == ["cat-file", "--batch"]:
            source = kwargs["stdin"]
            sources.append(source)
            assert stat.S_ISREG(os.fstat(source.fileno()).st_mode) and source.tell() == 0
            request = source.read()
            for name in paths:
                if "\n" not in name:
                    assert b":" + os.fsencode(name) + b"\n" in request
            source.seek(0)
        return real_start(factory, cmd, **kwargs)

    monkeypatch.setattr(shell_process, "contained_popen", start)
    ok, message = update_merge.managed_assisted_marker_check()
    assert not ok and "conflict markers" in message
    for name in paths:
        assert name in message
        (repo / name).write_bytes(b"resolved\n")
    _git(repo, "add", "-A")
    assert update_merge.managed_assisted_marker_check()[0]
    assert len(sources) == 2 and all(source.closed for source in sources)

    monkeypatch.setattr(work_domain.tempfile, "TemporaryFile",
                        lambda **kw: (_ for _ in ()).throw(OSError("no input storage")))
    ok, message = update_merge.managed_assisted_marker_check()
    assert not ok and "could not inspect staged file" in message
