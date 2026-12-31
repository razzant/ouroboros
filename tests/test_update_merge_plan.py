"""Tests for the managed-update merge planner (P2) — real 3-way merge in a temp repo."""

import asyncio
import json
import os
import re
import subprocess

import pytest

import supervisor.git_ops as git_ops
import supervisor.update_merge as update_merge
from ouroboros.dialogue_store import THREAD_FORMAT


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


def _point_at(monkeypatch, repo):
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    # DRIVE_ROOT too: restore_update_stash(context="test") logs stash_restored
    # through _log_supervisor — unpatched it leaked into the live
    # data/logs/supervisor.jsonl (issue #455 repro).
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", repo.parent / "data")
    current = _git(repo, "symbolic-ref", "--short", "HEAD").stdout.strip()
    monkeypatch.setattr(git_ops, "BRANCH_DEV", current)
    monkeypatch.setattr(git_ops, "_managed_update_target", lambda _channel: ("", "ouroboros", "remote-sim"))
    monkeypatch.setattr(
        git_ops,
        "_resolve_managed_update_target",
        lambda *_args: (
            "remote-sim",
            _git(repo, "rev-parse", "remote-sim").stdout.strip(),
            "",
        ),
    )


def test_plan_clean_when_disjoint(tmp_path, monkeypatch):
    repo, head = _init_repo(tmp_path)
    _git(repo, "checkout", "-q", "-b", "remote-sim")
    (repo / "b.txt").write_text("remote\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "remote adds b")
    _git(repo, "checkout", "-q", head)
    _point_at(monkeypatch, repo)

    plan = update_merge.plan_managed_update_merge(fetch=False)
    assert plan["available"] is True, plan
    assert plan["kind"] == "clean", plan
    assert plan["auto_mergeable"] is True
    assert plan["recommended_strategy"] == "auto_merge"


def test_clean_divergence_preflight_recommends_automatic_git_merge(tmp_path, monkeypatch):
    repo, head = _init_repo(tmp_path)
    _git(repo, "checkout", "-q", "-b", "remote-sim")
    (repo / "remote.txt").write_text("remote\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "remote")
    _git(repo, "checkout", "-q", head)
    (repo / "local.txt").write_text("local\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "local")
    _point_at(monkeypatch, repo)

    plan = update_merge.plan_managed_update_merge(fetch=False, build=False)

    assert plan["kind"] == "clean"
    assert plan["local_dirty_count"] == 0
    assert plan["recommended_strategy"] == "auto_merge"


def test_clean_fast_forward_lands_exact_official_sha(tmp_path, monkeypatch):
    repo, head = _init_repo(tmp_path)
    _git(repo, "checkout", "-q", "-b", "remote-sim")
    (repo / "b.txt").write_text("remote\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "remote adds b")
    target = _git(repo, "rev-parse", "HEAD").stdout.strip()
    _git(repo, "checkout", "-q", head)
    _point_at(monkeypatch, repo)

    plan = update_merge.plan_managed_update_merge(fetch=False, build=True)

    assert plan["kind"] == "clean"
    assert plan["local_snapshot"] == plan["base_sha"]
    assert plan["merge_commit"] == target
    ok, message = update_merge.apply_managed_merge_update(head, plan["merge_commit"])
    assert ok, message
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == target
    assert _git(repo, "symbolic-ref", "--short", "HEAD").stdout.strip() == head


def test_plan_distinguishes_an_unreadable_constitution_from_a_deleted_one(tmp_path, monkeypatch):
    repo, head = _init_repo(tmp_path)
    _git(repo, "checkout", "-qb", "remote-sim").check_returncode()
    (repo / "BIBLE.md").write_text("other constitution\n")
    _git(repo, "commit", "-qam", "new version").check_returncode()
    oid = _git(repo, "rev-parse", "HEAD:BIBLE.md").stdout.strip()
    _git(repo, "checkout", "-q", head).check_returncode()
    _point_at(monkeypatch, repo)
    (repo / ".git" / "objects" / oid[:2] / oid[2:]).rename(tmp_path / "unavailable")

    plan = update_merge.plan_managed_update_merge(fetch=False, build=True)
    assert not plan["available"] and plan["reason"] == "target_unreadable"
    assert "does not preserve" not in plan["error"]


def test_plan_rejects_official_target_that_deletes_constitution(tmp_path, monkeypatch):
    repo, head = _init_repo(tmp_path)
    _git(repo, "checkout", "-q", "-b", "remote-sim")
    _git(repo, "rm", "-q", "BIBLE.md")
    _git(repo, "commit", "-q", "-m", "delete constitution")
    _git(repo, "checkout", "-q", head)
    _point_at(monkeypatch, repo)

    plan = update_merge.plan_managed_update_merge(fetch=False, build=True)

    assert plan["available"] is False
    assert "does not preserve BIBLE.md" in plan["error"]


@pytest.mark.parametrize("conflict", [True, False], ids=["dirty-hides-conflict", "dirty-invents-conflict"])
def test_dirty_preflight_matches_the_post_stash_merge(tmp_path, monkeypatch, conflict):
    """Both sides have commits. An edit either mirrors the target or collides with it on its own."""
    from ouroboros import update_impact, update_qualification
    from ouroboros.gateway import control

    repo, head = _init_repo(tmp_path)
    title = "feat: tariffs"

    def commit(name, content):
        (repo / name).write_bytes(content)
        _git(repo, "add", name).check_returncode()
        _git(repo, "commit", "-qm", title, "--date=2026-01-02T03:04:05Z").check_returncode()

    _git(repo, "checkout", "-qb", "remote-sim").check_returncode()
    commit("a.txt", b"official\n")
    _git(repo, "checkout", "-q", head).check_returncode()
    commit("a.txt" if conflict else "other.txt", b"local commit\n")
    base, target = _pins(repo)
    dirty = b"official\n" if conflict else b"draft\n"
    (repo / "a.txt").write_bytes(dirty)
    _git(repo, "add", "a.txt").check_returncode()
    (repo / "notes.txt").write_bytes(b"untracked\n")
    _point_at(monkeypatch, repo)
    monkeypatch.setattr(update_impact, "update_effects", lambda _: {})
    monkeypatch.setattr(update_qualification, "preflight_description", lambda _: {})
    compare, calls = update_merge.detect_duplicate_local_commits, []
    monkeypatch.setattr(update_merge, "detect_duplicate_local_commits", lambda *a: calls.append(a) or compare(*a))

    plan = json.loads(asyncio.run(control.api_update_preflight(None)).body)["merge_plan"]
    assert (plan["base_sha"], plan["target_sha"]) == _pins(repo) == (base, target)
    assert plan["local_dirty_count"] == 2 and plan["local_snapshot"] != base
    assert _git(repo, "show", ":a.txt").stdout == dirty.decode() and (repo / "a.txt").read_bytes() == dirty
    assert (repo / "notes.txt").read_bytes() == b"untracked\n" and not update_merge._merge_head_sha()
    status, stash, error = update_merge.stash_local_changes_for_update("dirty-preview")
    assert status == "ok" and stash, error
    built = update_merge.plan_managed_update_merge(build=True)
    assert built["local_dirty_count"] == 0 and built["local_snapshot"] == base
    assert _git(repo, "show", f"{stash}^3:notes.txt").stdout == "untracked\n"
    assert _git(repo, "show", f"{stash}:a.txt").stdout == dirty.decode()
    assert plan["kind"] == built["kind"] == ("conflicting" if conflict else "clean"), (plan, built)
    assert plan["available"] and plan["auto_mergeable"] is not conflict
    assert plan["code_conflict_paths"] == built["code_conflict_paths"] == (["a.txt"] if conflict else [])
    assert plan["recommended_strategy"] == ("assisted" if conflict else "auto_merge")
    assert calls == ([(base, target)] if conflict else [])
    if conflict:
        assert plan["duplicate_local_commits"] == {"scan": "ok", "matches": [
            {"sha": base, "subject": title, "kind": "subject_time", "official_sha": target}]}
    else:
        assert "duplicate_local_commits" not in plan and built["merge_commit"]


def test_plan_document_conflict_uses_assisted_route(tmp_path, monkeypatch):
    repo, head = _init_repo(tmp_path)
    (repo / "README.md").write_text("base readme\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "add readme")
    _git(repo, "checkout", "-q", "-b", "remote-sim")
    (repo / "README.md").write_text("remote readme\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "remote edits readme")
    _git(repo, "checkout", "-q", head)
    (repo / "README.md").write_text("local readme\n")
    _commit_paths(repo, "local edits readme", "README.md")
    _point_at(monkeypatch, repo)

    plan = update_merge.plan_managed_update_merge(fetch=False)
    assert plan["available"] is True, plan
    assert plan["kind"] == "conflicting", plan
    assert "README.md" in plan["doc_conflict_paths"]


@pytest.mark.skipif(os.name == "nt", reason="newlines and trailing spaces in file names require POSIX")
def test_preflight_retains_the_exact_conflict_paths(tmp_path, monkeypatch):
    from ouroboros import update_impact, update_qualification
    from ouroboros.gateway import control

    repo, head = _init_repo(tmp_path)
    names = [" README.md", "two, files\nreally one.py "]
    _git(repo, "checkout", "-qb", "remote-sim").check_returncode()
    for branch in ("remote-sim", head):
        _git(repo, "checkout", "-q", branch).check_returncode()
        for path in names:
            (repo / path).write_text(branch + "\n", encoding="utf-8")
        _commit_paths(repo, branch, *names)
    _point_at(monkeypatch, repo)
    monkeypatch.setattr(update_impact, "update_effects", lambda _: {})
    monkeypatch.setattr(update_qualification, "preflight_description", lambda _: {})

    plan = json.loads(asyncio.run(control.api_update_preflight(None)).body)["merge_plan"]

    assert plan["kind"] == "conflicting" and plan["code_conflict_paths"] == names and not plan["doc_conflict_paths"]


def test_plan_current_when_no_divergence(tmp_path, monkeypatch):
    repo, head = _init_repo(tmp_path)
    _git(repo, "branch", "remote-sim")  # identical to HEAD
    _point_at(monkeypatch, repo)

    plan = update_merge.plan_managed_update_merge(fetch=False)
    assert plan["available"] is False
    assert plan["kind"] == "current"


def test_build_and_apply_clean_merge(tmp_path, monkeypatch):
    repo, head = _init_repo(tmp_path)
    _git(repo, "checkout", "-q", "-b", "remote-sim")
    (repo / "b.txt").write_text("remote\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "remote adds b")
    _git(repo, "checkout", "-q", head)
    (repo / "c.txt").write_text("local untracked\n")  # local dirty work to preserve
    _point_at(monkeypatch, repo)

    plan = update_merge.plan_managed_update_merge(fetch=False, build=True)
    assert plan["kind"] == "clean", plan
    assert plan["merge_commit"], plan

    # Q1=C: local dirty work rides a stash through the apply — it never becomes
    # part of committed history — and is restored as uncommitted content after.
    status, stash_sha, stash_error = update_merge.stash_local_changes_for_update("plan-test")
    assert status == "ok" and stash_sha, stash_error
    ok, msg = update_merge.apply_managed_merge_update(head, plan["merge_commit"])
    assert ok, msg
    assert (repo / "b.txt").exists()
    result = update_merge.restore_update_stash(stash_sha, context="test")
    assert result.status == "restored", result
    assert (repo / "c.txt").read_text() == "local untracked\n"
    # Base was fast-forwardable, so official history lands as-is: HEAD is the
    # target itself, with no synthetic merge commit carrying local work.
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == plan["target_sha"]


def test_rollback_managed_update(tmp_path, monkeypatch):
    repo, head = _init_repo(tmp_path)
    pre = _git(repo, "rev-parse", "HEAD").stdout.strip()
    data_dir = tmp_path / "data"
    (data_dir / "logs").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", data_dir)
    monkeypatch.setattr(git_ops, "_git_dir", lambda: repo / ".git")
    import supervisor.workers as workers
    gate_calls = []
    monkeypatch.setattr(workers, "close_repo_writer_admission", lambda reason: gate_calls.append(("close", reason)))
    monkeypatch.setattr(workers, "open_repo_writer_admission_after_update_abort",
                        lambda expected_reason="": gate_calls.append(("open", expected_reason)) or True)
    # simulate a bad update landed on top.
    (repo / "bad.txt").write_text("bad\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "bad update")
    update_merge.write_update_tx({"pre_update_sha": pre, "pre_update_branch": head})

    ok, msg = update_merge.rollback_managed_update("test")
    assert ok, msg
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == pre
    assert not (repo / "bad.txt").exists()
    assert update_merge.read_update_tx() == {}  # marker cleared
    assert gate_calls == [
        ("close", "managed_update:rollback"),
        ("open", "managed_update:rollback"),
    ]


def _wire_git_ops(monkeypatch, repo, data_dir):
    (data_dir / "logs").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", data_dir)
    monkeypatch.setattr(git_ops, "_git_dir", lambda: repo / ".git")


def test_finalize_clears_marker_on_healthy_boot(tmp_path, monkeypatch):
    repo, head = _init_repo(tmp_path)
    _wire_git_ops(monkeypatch, repo, tmp_path / "data")
    cur = _git(repo, "rev-parse", "HEAD").stdout.strip()
    update_merge.write_update_tx(
        {"phase": "pending_boot_smoke", "merge_commit": cur, "pre_update_sha": cur, "pre_update_branch": head}
    )
    res = update_merge.finalize_managed_update_on_boot(supervisor_ready=True)
    assert res["finalized"] is True, res
    assert update_merge.read_update_tx() == {}


def test_finalize_rolls_back_after_unhealthy_boot(tmp_path, monkeypatch):
    repo, head = _init_repo(tmp_path)
    pre = _git(repo, "rev-parse", "HEAD").stdout.strip()
    _wire_git_ops(monkeypatch, repo, tmp_path / "data")
    import supervisor.workers as workers
    gate_calls = []
    monkeypatch.setattr(workers, "close_repo_writer_admission", lambda reason: gate_calls.append(("close", reason)))
    monkeypatch.setattr(workers, "open_repo_writer_admission_after_update_abort",
                        lambda expected_reason="": gate_calls.append(("open", expected_reason)) or True)
    (repo / "bad.txt").write_text("bad\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "bad update")
    # merge_commit points at a sha that is NOT HEAD -> health check fails; attempts 1 -> 2 -> rollback.
    update_merge.write_update_tx(
        {"phase": "pending_boot_smoke", "merge_commit": "0" * 40, "pre_update_sha": pre,
         "pre_update_branch": head, "boot_attempts": 1}
    )
    res = update_merge.finalize_managed_update_on_boot(supervisor_ready=True)
    assert res.get("rolled_back") is True, res
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == pre
    assert gate_calls == [("close", "managed_update:rollback")]


def test_native_host_mismatch_rolls_back_even_when_core_booted(tmp_path, monkeypatch):
    repo, branch = _init_repo(tmp_path)
    pre = _git(repo, "rev-parse", "HEAD").stdout.strip()
    _wire_git_ops(monkeypatch, repo, tmp_path / "data")
    (repo / "native-change.txt").write_text("new host expected")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "native update")
    current = _git(repo, "rev-parse", "HEAD").stdout.strip()
    update_merge.write_update_tx({"phase": "pending_boot_smoke", "merge_commit": current,
                                  "pre_update_sha": pre, "pre_update_branch": branch})
    monkeypatch.setattr(update_merge, "external_host_restart_smoke",
                        lambda: {"ok": False, "stdout": "build_required", "returncode": 1})
    import supervisor.workers as workers
    monkeypatch.setattr(workers, "close_repo_writer_admission", lambda reason: True)
    monkeypatch.setattr(workers, "open_repo_writer_admission_after_update_abort",
                        lambda expected_reason="": True)
    result = update_merge.finalize_managed_update_on_boot(supervisor_ready=True)
    assert result["finalized"] is False and result["rolled_back"] is True
    assert result["smoke"]["stdout"] == "build_required"
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == pre
    assert not (repo / "native-change.txt").exists()


def test_external_host_boot_smoke_only_checks_installed_artifact(monkeypatch):
    seen = []
    monkeypatch.setenv("OUROBOROS_EXTERNAL_HOST_UPDATE", "/native/update-host")
    monkeypatch.setattr(update_merge, "_run_update_smoke",
                        lambda argv: seen.append(argv) or {"ok": True})
    assert update_merge.external_host_restart_smoke()["ok"]
    assert seen == [[update_merge.sys.executable, "/native/update-host", "--check"]]
    monkeypatch.delenv("OUROBOROS_EXTERNAL_HOST_UPDATE")
    assert update_merge.external_host_restart_smoke() == {"ok": True, "skipped": "no_external_host"}
    assert len(seen) == 1


def test_rollback_still_resets_when_the_forensics_ref_cannot_be_written(tmp_path, monkeypatch):
    """Recovery must not be traded away for a forensics branch name.

    `rollback_managed_update` publishes `failed-update-<target12>` (falling back to
    the candidate's own sha when the tx names no target) before it resets, so the
    rejected candidate keeps a name. That write is BEST-EFFORT on purpose: this
    function's job is to get the machine back onto a working revision, and every
    caller but the commit gate is a recovery path that ignores the boolean and
    relies on the reset having happened. An earlier revision returned early when the
    ref could not be written, which left the box still running the bad update — and
    `_finalize_pending_boot_smoke` returned before persisting `boot_attempts`, so the
    next boot repeated the same failing attempt forever.

    The failure is made real rather than stubbed: an existing `failed-update-<sha>/child`
    ref makes `git branch -f failed-update-<sha>` impossible (a ref cannot be both a
    directory and a file), which is exactly the name-collision case in the finding.
    """
    import supervisor.workers as workers

    repo, head = _init_repo(tmp_path)
    pre = _git(repo, "rev-parse", "HEAD").stdout.strip()
    _wire_git_ops(monkeypatch, repo, tmp_path / "data")
    monkeypatch.setattr(workers, "close_repo_writer_admission", lambda reason: True)
    monkeypatch.setattr(workers, "open_repo_writer_admission_after_update_abort",
                        lambda expected_reason="": True)
    (repo / "bad.txt").write_text("bad\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "bad update")

    short = _git(repo, "rev-parse", "HEAD").stdout.strip()[:12]
    blocked = _git(repo, "branch", f"failed-update-{short}/child", "HEAD")
    assert blocked.returncode == 0, blocked.stderr
    assert _git(repo, "branch", "-f", f"failed-update-{short}", "HEAD").returncode != 0, (
        "the collision did not actually make the forensics ref unwritable, so this "
        "test would pass without exercising the failure at all"
    )

    update_merge.write_update_tx({"pre_update_sha": pre, "pre_update_branch": head})
    ok, msg = update_merge.rollback_managed_update("test")

    assert ok, f"a forensics-ref failure aborted the recovery: {msg}"
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == pre, (
        "the machine was left on the bad update because a branch name could not be written"
    )
    assert not (repo / "bad.txt").exists()
    assert update_merge.read_update_tx() == {}, (
        "the tx marker survived, so the next boot resumes the update that was just rolled back"
    )


def test_mark_update_tx_gate_blocked_does_not_invent_a_transaction(tmp_path, monkeypatch):
    """No live tx means nothing to re-phase — writing one would CREATE a blocking marker.

    The caller reaches this helper on a failed rollback, and a rollback fails for
    reasons that include "the marker was already cleared". Writing a `gate_blocked`
    tx from nothing would leave a permanent phantom transaction that blocks every
    later managed update on a machine whose update had actually finished.
    """
    repo, _head = _init_repo(tmp_path)
    _wire_git_ops(monkeypatch, repo, tmp_path / "data")

    update_merge.mark_update_tx_gate_blocked("post_commit_gate_failed", "detail")
    assert update_merge.read_update_tx() == {}, "a gate-blocked marker was invented from no tx"


# ---------------------------------------------------------------------------
# #5610 — ignored files across the managed update lanes: private content never
# becomes a Git object, and no lane may apply rules that expose an ignored file,
# including the rules a restored stash brings back.
# ---------------------------------------------------------------------------

_PRIVATE = b"owner's private draft\n"


def _commit_paths(repo, message, *names):
    assert _git(repo, "add", "-Af", "--", *names).returncode == 0
    assert _git(repo, "commit", "-qm", message).returncode == 0


def _ignored_rules_repo(tmp_path, monkeypatch, *, root_rules, nested_rules=None, official=()):
    """A diverged fork whose base tracks ignore rules (root, optionally ``dir/.gitignore``) and
    ``config``; ``official`` lands on the target."""
    repo, head = _init_repo(tmp_path)
    (repo / ".gitignore").write_text(root_rules, encoding="utf-8")
    (repo / "config").write_bytes(b"tracked config\n")
    names = [".gitignore", "config"]
    if nested_rules is not None:
        (repo / "dir").mkdir()
        (repo / "dir" / ".gitignore").write_text(nested_rules, encoding="utf-8")
        names.append("dir/.gitignore")
    _commit_paths(repo, "rules", *names)
    _git(repo, "checkout", "-q", "-b", "remote-sim")
    for name, text in official:
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text, encoding="utf-8")
    _commit_paths(repo, "official", *(name for name, _text in official))
    _git(repo, "checkout", "-q", head)
    (repo / "local.txt").write_text("local commit\n")
    _commit_paths(repo, "local", "local.txt")
    _point_at(monkeypatch, repo)
    (repo.parent / "data" / "logs").mkdir(parents=True, exist_ok=True)
    return repo, head


def _pins(repo):
    """``(base, target)``: the fork HEAD and its official target."""
    return (_git(repo, "rev-parse", "HEAD").stdout.strip(), _git(repo, "rev-parse", "remote-sim").stdout.strip())


def _object_exists(repo, oid):
    return _git(repo, "cat-file", "-e", oid).returncode == 0


def _stash_prologue(monkeypatch, repo, *, plan=None):
    """The real stash-first prologue; only the worker restart a refusal triggers is stubbed."""
    from ouroboros.gateway import control

    monkeypatch.setattr(control, "_respawn_workers_after_failed_update", lambda *_a, **_k: None)
    base, target = _pins(repo)
    return control._stash_local_work_fenced(
        branch=_git(repo, "symbolic-ref", "--short", "HEAD").stdout.strip(),
        base_sha=base, target_sha=target, plan=plan or {},
    )


def _stub_apply_collaborators(monkeypatch):
    """No live services around either lane's real Git."""
    from ouroboros.gateway import control

    def unexpected_rollback(*_a, **_k):
        raise AssertionError("The disposable update must not enter the recovery worker lifecycle")

    monkeypatch.setattr(control, "_respawn_workers_after_failed_update", lambda *_a, **_k: None)
    monkeypatch.setattr(control, "_rollback_fenced_update", unexpected_rollback)
    monkeypatch.setattr(
        control, "_restart_response", lambda request, *, strategy, plan: {"ok": True, "strategy": strategy},
    )
    monkeypatch.setattr(update_merge, "update_restart_smoke", lambda: {"ok": True})
    monkeypatch.setattr(update_merge, "external_host_restart_smoke", lambda: {"ok": True})
    return control


def _refused(response, named):
    assert response is not None and response.status_code == 409, response
    body = json.loads(response.body)
    assert named in body["error"] and body["reason"] == "ignored_files_at_risk", body


def test_dirty_preflight_never_stores_an_ignored_config_as_a_git_object(tmp_path, monkeypatch):
    """A staged removal plus an ignore rule hides the new ``config``; both doors refuse before archiving it."""
    repo, _head = _ignored_rules_repo(tmp_path, monkeypatch, root_rules="*.log\n", official=[("b.txt", "official\n")])
    assert _git(repo, "rm", "--cached", "config").returncode == 0
    (repo / ".gitignore").write_text("*.log\nconfig\n", encoding="utf-8")
    (repo / "config").write_bytes(b"owner's private config\n")
    assert _git(repo, "check-ignore", "-q", "config").returncode == 0
    oid = _git(repo, "hash-object", "config").stdout.strip()  # computed here, never written by Git
    assert len(oid) == 40 and not _object_exists(repo, oid)
    status_before = _git(repo, "status", "--porcelain").stdout
    assert "D  config" in status_before and " M .gitignore" in status_before

    plan = update_merge.plan_managed_update_merge(fetch=False)  # the dirty preflight, before any stash
    assert plan["kind"] == "unknown" and plan["reason"] == "ignored_files_at_risk" and "config" in plan["error"], plan
    assert not _object_exists(repo, oid)
    control = _stub_apply_collaborators(monkeypatch)
    monkeypatch.setattr(control, "_quiesce_repo_writers", lambda _: pytest.fail("writers must not be stopped"))
    base, target = _pins(repo)
    for apply in (control._apply_smart_update_fenced, control._apply_replace_recovery_fenced):
        response = apply(object(), expected_base_sha=base, expected_target_sha=target)
        _refused(response, "config")
        assert json.loads(response.body)["merge_plan"]["reason"] == "ignored_files_at_risk"
    tx, error = _stash_prologue(monkeypatch, repo)
    _refused(error, "config")

    assert tx is None
    assert not _object_exists(repo, oid), "the ignored config's new content became a Git object"
    assert (repo / "config").read_bytes() == b"owner's private config\n"
    assert _git(repo, "status", "--porcelain").stdout == status_before
    assert not _git(repo, "stash", "list").stdout.strip()


def test_replace_checks_clean_target_before_stopping_writers(tmp_path, monkeypatch):
    repo, _head = _ignored_rules_repo(tmp_path, monkeypatch, root_rules="private.txt\n",
                                     official=[(".gitignore", "# removed\n")])
    control = _stub_apply_collaborators(monkeypatch)
    monkeypatch.setattr(control, "_quiesce_repo_writers", lambda _: pytest.fail("writers must not be stopped"))
    private = repo / "private.txt"
    private.write_bytes(_PRIVATE)
    base, target = _pins(repo)
    assert update_merge.plan_managed_update_merge()["kind"] == "clean"
    response = control._apply_replace_recovery_fenced(object(), expected_base_sha=base, expected_target_sha=target)
    _refused(response, "private.txt")
    assert _pins(repo) == (base, target) and private.read_bytes() == _PRIVATE and not update_merge.read_update_tx()


@pytest.mark.parametrize("late", [False, True], ids=["before-stash", "late-unwind"])
@pytest.mark.parametrize("broken", [{"diff_error": "could not capture diff"}, {"untracked": {"skipped_files": 1}}])
def test_rescue_failure_stops_checkout_and_returns_work(tmp_path, monkeypatch, late, broken):
    repo, head = _ignored_rules_repo(tmp_path, monkeypatch, root_rules="*.log\n", official=[("b.txt", "official\n")])
    control = _stub_apply_collaborators(monkeypatch)
    base, target = _pins(repo)
    (repo / "draft.txt").write_bytes(b"draft\n")
    monkeypatch.setattr(git_ops, "_create_rescue_snapshot", lambda *_a, **_k: {"path": "/archive", **broken})
    monkeypatch.setattr(update_merge, "apply_managed_merge_update", lambda *_: pytest.fail("tree effect"))
    if late:
        # The late guard must also work when the prologue did not make a raw archive.
        status, stash, error = update_merge.stash_local_changes_for_update("late-rescue")
        assert status == "ok" and stash, error
        tx = {"phase": "stashing_local_work", "attempt_id": "late-rescue", "pre_update_sha": base,
              "pre_update_branch": head, "target_sha": target, "stash_sha": stash}
        update_merge.write_update_tx(tx)
        plan = update_merge.plan_managed_update_merge(build=True)
        response = control._apply_clean_merge_fenced(object(), plan, tx)
        assert "restored" in json.loads(response.body)["stash_note"]
    else:
        tx, response = _stash_prologue(monkeypatch, repo)
        assert tx is None and not _git(repo, "stash", "list").stdout.strip()
    body = json.loads(response.body)
    assert response.status_code == 409 and body["reason"] == "update_rescue_incomplete"
    assert body["rescue_path"] == "/archive" and "Partial rescue snapshot: /archive" in body["stash_note"]
    assert _pins(repo) == (base, target) and (repo / "draft.txt").read_bytes() == b"draft\n"
    assert not update_merge.read_update_tx()


def test_dirty_preview_copies_with_local_rules_but_smart_stash_still_checks_reset(tmp_path, monkeypatch):
    repo, _head = _ignored_rules_repo(tmp_path, monkeypatch, root_rules="*.log\n", official=[("b.txt", "official\n")])
    (repo / ".gitignore").write_text("*.log\nprivate.txt\n", encoding="utf-8")
    (repo / "private.txt").write_bytes(_PRIVATE)
    (repo / "notes.txt").write_bytes(b"visible work\n")
    oid = _git(repo, "hash-object", "private.txt").stdout.strip()
    assert len(oid) == 40 and not _object_exists(repo, oid)
    assert _git(repo, "check-ignore", "-q", "--", "private.txt").returncode == 0
    before = _git(repo, "status", "--porcelain").stdout

    plan = update_merge.plan_managed_update_merge()

    assert plan["kind"] == "clean" and plan["local_snapshot"] != plan["base_sha"], plan
    snap = _git(repo, "ls-tree", "-r", "--name-only", plan["local_snapshot"])
    snap.check_returncode()
    assert "notes.txt" in snap.stdout.splitlines() and "private.txt" not in snap.stdout.splitlines()
    _stub_apply_collaborators(monkeypatch)
    tx, error = _stash_prologue(monkeypatch, repo)
    assert tx is None
    _refused(error, "private.txt")
    assert not _object_exists(repo, oid) and _git(repo, "status", "--porcelain").stdout == before
    assert (repo / "private.txt").read_bytes() == _PRIVATE


def _double_hidden_private_repo(tmp_path, monkeypatch):
    """``dir/private.txt`` is hidden by BOTH tracked rule files; the official side drops the nested rule."""
    repo, head = _ignored_rules_repo(
        tmp_path, monkeypatch, root_rules="*.log\nprivate.txt\n", nested_rules="/private.txt\n",
        official=[("dir/.gitignore", "# nothing ignored here\n"), ("remote.txt", "official\n")],
    )
    private = repo / "dir" / "private.txt"
    private.write_bytes(_PRIVATE)
    root, nested = repo / ".gitignore", repo / "dir" / ".gitignore"
    root_before, nested_before = root.read_bytes(), nested.read_bytes()
    root_rules = root.read_text(encoding="utf-8")
    # Each rule alone hides the file: losing either one matters only once the other is gone too.
    nested.write_text("", encoding="utf-8")
    assert _git(repo, "check-ignore", "-q", "dir/private.txt").returncode == 0
    nested.write_bytes(nested_before)
    root.write_text(root_rules.replace("private.txt\n", ""), encoding="utf-8")
    assert _git(repo, "check-ignore", "-q", "dir/private.txt").returncode == 0
    root.write_bytes(root_before)
    assert not _git(repo, "status", "--porcelain").stdout.strip()
    return repo, head, private, root, root_rules


def _stash_plan_and_apply(monkeypatch, repo, control):
    """Require a successful real stash prologue and reach the clean apply door with its exact replan."""
    tx, error = _stash_prologue(monkeypatch, repo)
    assert error is None, error
    assert tx["stash_sha"] and tx["local_work_carrier"] == "stash"
    assert not _git(repo, "status", "--porcelain").stdout.strip()
    plan = update_merge.plan_managed_update_merge(build=True)
    assert plan["kind"] == "clean" and plan["merge_commit"], plan
    return control._apply_clean_merge_fenced(object(), plan, tx)


def test_smart_update_refuses_a_merge_that_the_restored_stash_would_expose(tmp_path, monkeypatch):
    """The owner's uncommitted edit drops the root rule; the official side drops the nested one.
    Each side alone leaves ``dir/private.txt`` hidden, so the stash and the merge both look safe.
    Once the stash is back no rule covers the file: 409 before anything is applied, the bytes stay,
    and the owner's rule edit is back in the worktree."""
    repo, _head, private, root, root_before = _double_hidden_private_repo(tmp_path, monkeypatch)
    control = _stub_apply_collaborators(monkeypatch)
    working_rules = root_before.replace("private.txt\n", "# owner keeps drafts elsewhere\n")
    root.write_text(working_rules, encoding="utf-8")
    base = _pins(repo)[0]
    nested_before = (repo / "dir" / ".gitignore").read_text(encoding="utf-8")

    response = _stash_plan_and_apply(monkeypatch, repo, control)

    _refused(response, "private.txt")
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == base
    assert (repo / "dir" / ".gitignore").read_text(encoding="utf-8") == nested_before
    assert root.read_text(encoding="utf-8") == working_rules, "the owner's uncommitted rule edit was not returned"
    assert update_merge.read_update_tx() == {}
    assert private.read_bytes() == _PRIVATE
    assert _git(repo, "check-ignore", "-q", "dir/private.txt").returncode == 0


def test_smart_update_lands_around_a_stashed_rule_comment(tmp_path, monkeypatch):
    """Control pair: the stashed rule edit is a comment, the other rule stays, the update lands
    and the restored stash keeps the file hidden."""
    repo, _head, private, root, root_before = _double_hidden_private_repo(tmp_path, monkeypatch)
    control = _stub_apply_collaborators(monkeypatch)
    base = _pins(repo)[0]
    working_rules = root_before + "# owner's note\n"
    root.write_text(working_rules, encoding="utf-8")

    response = _stash_plan_and_apply(monkeypatch, repo, control)

    assert response == {"ok": True, "strategy": "auto_merge"}
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() != base
    result = update_merge.finalize_managed_update_on_boot(supervisor_ready=True)
    assert result.get("finalized") is True, result
    assert (repo / "remote.txt").read_text(encoding="utf-8") == "official\n"
    assert root.read_text(encoding="utf-8") == working_rules
    assert private.read_bytes() == _PRIVATE
    assert _git(repo, "check-ignore", "-q", "dir/private.txt").returncode == 0


@pytest.mark.parametrize("case", ["comments-only", "unrelated-drivers", "stash-drops-last-rule", "target-merge-attr"])
def test_smart_update_admits_only_a_harmless_stash_rule_conflict(tmp_path, monkeypatch, case):
    incoming = "private.txt\n# official note\n"
    official = [(".gitignore", incoming), ("dir/.gitignore", "# rule removed\n"), ("remote.txt", "official\n")]
    if case == "target-merge-attr":
        official.append((".gitattributes", "/.gitignore merge=union\n"))
    repo, _head = _ignored_rules_repo(
        tmp_path, monkeypatch, root_rules="private.txt\n# common note\n", nested_rules="/private.txt\n",
        official=official,
    )
    if case == "unrelated-drivers":
        _git(repo, "config", "--local", "filter.lfs.smudge", "cat").check_returncode()
        _git(repo, "config", "--local", "merge.unrelated.driver", "false").check_returncode()
        assert _git(repo, "check-attr", "filter", "merge", "--", ".gitignore").stdout.splitlines() == [
            ".gitignore: filter: unspecified", ".gitignore: merge: unspecified",
        ]
    control = _stub_apply_collaborators(monkeypatch)
    private = repo / "dir" / "private.txt"
    private.write_bytes(_PRIVATE)
    root = repo / ".gitignore"
    saved = ("" if case == "stash-drops-last-rule" else "private.txt\n") + "# owner note\n"
    root.write_text(saved, encoding="utf-8")
    base = _pins(repo)[0]
    oid = _git(repo, "hash-object", "dir/private.txt").stdout.strip()
    assert len(oid) == 40 and not _object_exists(repo, oid)

    response = _stash_plan_and_apply(monkeypatch, repo, control)

    if case in ("stash-drops-last-rule", "target-merge-attr"):
        _refused(response, ".gitignore")
        if case == "target-merge-attr":
            assert "Git attributes" in json.loads(response.body)["error"]
        assert _pins(repo)[0] == base and root.read_text(encoding="utf-8") == saved
    else:
        assert response == {"ok": True, "strategy": "auto_merge"}
        stash = update_merge.read_update_tx()["stash_sha"]
        result = update_merge.finalize_managed_update_on_boot(supervisor_ready=True)
        assert result.get("finalized") is True and result["stash_restore_status"] == "preserved", result
        assert ".gitignore" in result["stash_note"] and "conflicting paths" in result["stash_note"]
        assert stash in result["stash_command"] and _object_exists(repo, stash)
        assert _git(repo, "show", f"{stash}:.gitignore").stdout == saved
        assert _pins(repo)[0] != base and root.read_text(encoding="utf-8") == incoming
        assert not _git(repo, "status", "--porcelain").stdout.strip()
    assert update_merge.read_update_tx() == {}
    assert private.read_bytes() == _PRIVATE and not _object_exists(repo, oid)
    assert _git(repo, "check-ignore", "-q", "--", "dir/private.txt").returncode == 0


def _stub_assisted_services(monkeypatch):
    """Around the real Assisted Git: queue, money, resolver readiness, admission and the resolver
    task are stubbed; nothing is started, stopped or profiled."""
    import supervisor.state as state
    import supervisor.workers as workers
    from supervisor import worker_chat_lane
    from ouroboros.tools import review_admission

    def unexpected_worker_effect(*_a, **_k):
        raise AssertionError("The disposable update must not enqueue or control a real worker")

    monkeypatch.setattr("supervisor.queue_snapshot.saved_queue_ready", lambda: True)
    monkeypatch.setattr(state, "load_state", lambda: {})
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 10.0)
    monkeypatch.setattr(review_admission, "managed_update_wave_estimate", lambda _budget: {})
    monkeypatch.setattr(update_merge, "existing_failed_update_ref", lambda *_a, **_k: "")
    monkeypatch.setattr(workers, "handoff_repo_writer_admission", lambda *_a, **_k: None)
    monkeypatch.setattr(workers, "kill_workers_for_update", unexpected_worker_effect)
    monkeypatch.setattr(update_merge, "ensure_assisted_resolver_ready", lambda _sha: True)
    monkeypatch.setattr(update_merge, "_clear_assisted_hold", lambda *_a, **_k: None)
    monkeypatch.setattr(update_merge, "enqueue_assisted_resolution_task", unexpected_worker_effect)
    monkeypatch.setattr(worker_chat_lane, "preload_owner_control_path", lambda: None)


def _conflicting_rules_repo(tmp_path, monkeypatch, *, root_rules, official_rules=None):
    """The official side and a local COMMIT both edit ``a.txt``; the tree is otherwise clean.
    ``official_rules`` replaces the tracked root ``.gitignore`` when given."""
    official = [("a.txt", "remote change\n")]
    if official_rules is not None:
        official.append((".gitignore", official_rules))
    repo, head = _ignored_rules_repo(tmp_path, monkeypatch, root_rules=root_rules, official=official)
    (repo / "a.txt").write_text("fork change\n", encoding="utf-8")
    _commit_paths(repo, "fork edits a.txt", "a.txt")
    assert not _git(repo, "status", "--porcelain").stdout.strip()
    return repo, head


def test_assisted_update_refuses_before_materializing_when_the_merge_drops_the_rule(tmp_path, monkeypatch):
    """The only ignore rule leaves with the official side. The three-way result would show
    ``private.txt`` as a plain untracked file, so nothing is materialized: no markers, no MERGE_HEAD."""
    repo, _head = _conflicting_rules_repo(tmp_path, monkeypatch, root_rules="*.log\nprivate.txt\n", official_rules="*.log\n")
    control = _stub_apply_collaborators(monkeypatch)
    _stub_assisted_services(monkeypatch)
    (repo / "private.txt").write_bytes(_PRIVATE)
    base, target = _pins(repo)
    plan = update_merge.plan_managed_update_merge(build=True)
    assert plan["kind"] == "conflicting" and plan["code_conflict_paths"] == ["a.txt"], plan
    assert plan["local_dirty_count"] == 0 and plan["local_snapshot"] == base
    tx, error = _stash_prologue(monkeypatch, repo, plan=plan)
    assert error is None and tx["local_work_carrier"] == "none"

    response = control._start_assisted_merge_fenced(plan, tx)

    _refused(response, "private.txt")
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == base and base != target
    assert (repo / "a.txt").read_text(encoding="utf-8") == "fork change\n"
    assert (repo / ".gitignore").read_text(encoding="utf-8") == "*.log\nprivate.txt\n"
    assert (repo / "private.txt").read_bytes() == _PRIVATE
    assert not (repo / ".git" / "MERGE_HEAD").exists()
    assert not _git(repo, "status", "--porcelain").stdout.strip()
    assert not _git(repo, "stash", "list").stdout.strip()
    assert update_merge.read_update_tx() == {}


def test_assisted_update_stages_a_merge_whose_fork_rule_keeps_the_file_out_of_m0(tmp_path, monkeypatch):
    """The rule exists only in the fork and survives the three-way merge, so the merge is staged.
    The mechanical baseline is read back: it lists no ``private.txt`` and Git holds no object of its content."""
    repo, _head = _conflicting_rules_repo(tmp_path, monkeypatch, root_rules="*.log\n")
    (repo / ".gitignore").write_text("*.log\nprivate.txt\n", encoding="utf-8")
    _commit_paths(repo, "fork hides private drafts", ".gitignore")  # a commit, so the tree stays clean
    control = _stub_apply_collaborators(monkeypatch)
    _stub_assisted_services(monkeypatch)
    enqueued = []
    monkeypatch.setattr(update_merge, "enqueue_assisted_resolution_task", lambda tx: enqueued.append(tx) or "resolver")
    (repo / "private.txt").write_bytes(_PRIVATE)
    private_oid = _git(repo, "hash-object", "private.txt").stdout.strip()
    base, target = _pins(repo)
    plan = update_merge.plan_managed_update_merge(build=True)
    assert plan["kind"] == "conflicting" and plan["local_snapshot"] == base, plan
    tx, error = _stash_prologue(monkeypatch, repo, plan=plan)
    assert error is None
    assert not _object_exists(repo, private_oid)

    response = control._start_assisted_merge_fenced(plan, tx)

    assert response.status_code == 200 and json.loads(response.body)["status"] == "assisted_started"
    assert b"_ignored_" not in response.body
    m0 = update_merge.read_update_tx()["m0_tree"]
    assert m0 and "private.txt" not in _git(repo, "ls-tree", "-r", "--name-only", m0).stdout.split()
    assert not _object_exists(repo, private_oid), "the private file's content was stored while staging the merge"
    assert (repo / "private.txt").read_bytes() == _PRIVATE
    assert _git(repo, "check-ignore", "-q", "private.txt").returncode == 0
    assert (repo / ".gitignore").read_text(encoding="utf-8") == "*.log\nprivate.txt\n"
    assert update_merge._merge_head_sha() == target
    assert enqueued and enqueued[0]["m0_tree"] == m0


def test_assisted_start_saves_the_comparison_and_names_a_diff_that_shows_lines_beside_the_markers(tmp_path, monkeypatch):
    """A local change comes back reworked, under its own title and author time. The start compares the histories once,
    for the transaction and the resolver's text. Its full diff shows both files even when a path filter trims the
    space that distinguishes them, and the line Git joined outside the markers."""
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.vcs_read import _vcs_read
    from supervisor.update_merge_policy import assisted_objective

    repo, head = _init_repo(tmp_path)
    kept, title = "".join(f"line {n}\n" for n in range(9)), "feat: tariffs"

    def write(text, other, message):
        (repo / "a.txt").write_text(text, encoding="utf-8")
        (repo / " a.txt").write_text(other, encoding="utf-8")
        _git(repo, "add", " a.txt").check_returncode()
        _git(repo, "commit", "-qam", message, "--date=2026-01-02T03:04:05Z").check_returncode()

    write("first\n" + kept, "second file\n", "longer file")
    _git(repo, "checkout", "-q", "-b", "remote-sim")
    write("reviewed form\n" + kept, "second official\n", title)
    _git(repo, "checkout", "-q", head)
    write("first form\n" + kept + "left over\n", "second local\n", title)
    _point_at(monkeypatch, repo)
    data = repo.parent / "data"
    (data / "logs").mkdir(parents=True)
    control = _stub_apply_collaborators(monkeypatch)
    _stub_assisted_services(monkeypatch)
    real, compared, enqueued = update_merge.detect_duplicate_local_commits, [], []
    monkeypatch.setattr(update_merge, "detect_duplicate_local_commits", lambda *a: compared.append(a) or real(*a))
    monkeypatch.setattr(update_merge, "enqueue_assisted_resolution_task", lambda tx: enqueued.append(tx) or "resolver")
    base, target = _pins(repo)
    plan = update_merge.plan_managed_update_merge(build=True)
    assert plan["kind"] == "conflicting" and plan["code_conflict_paths"] == [" a.txt", "a.txt"] and not compared, plan
    tx, error = _stash_prologue(monkeypatch, repo, plan=plan)
    assert error is None

    response = control._start_assisted_merge_fenced(plan, tx)

    assert response.status_code == 200 and compared == [(base, target)], response.body
    saved = update_merge.read_update_tx()
    assert saved["conflict_paths"] == [" a.txt", "a.txt"]
    assert saved["duplicate_local_commits"] == {"scan": "ok", "matches": [
        {"sha": base, "subject": title, "kind": "subject_time", "official_sha": target}]}
    objective = assisted_objective(saved)
    assert [assisted_objective(tx) for tx in enqueued] == [objective] and base[:12] in objective
    assert (repo / "a.txt").read_text(encoding="utf-8").rpartition(">>>>>>>")[2].endswith(kept + "left over\n")
    calls = [dict(re.findall(r'(\w+)="([^"]*)"', call)) for call in re.findall(r'vcs_read\((.*?)\)', objective)]
    assert all(call["root"] == "system_repo" for call in calls)
    history, diff, status = calls
    ctx = ToolContext(repo_dir=repo, system_repo_dir=repo, drive_root=data, task_id="resolver")
    (repo / "new.txt").write_text("untracked work\n")
    assert base in _vcs_read(ctx, **history) and target in _vcs_read(ctx, **history, ref=target)
    assert diff["base"] == target and {" a.txt", "a.txt"} <= set(_vcs_read(ctx, **diff, name_only=True).splitlines())
    plain = _vcs_read(ctx, **diff, path="a.txt").splitlines()
    assert "+left over" in plain and "+second local" not in plain
    assert {"+left over", "+second local"} <= set(_vcs_read(ctx, **diff).splitlines())
    assert "?? new.txt" in _vcs_read(ctx, **status)


def _assisted_m0_ignores_private_draft(repo, monkeypatch, path, *, blocked_by=()):
    """Only a.txt conflicts in the planner; the live M0 can depend on other files."""
    draft = repo / path
    draft.write_bytes(_PRIVATE)
    assert _git(repo, "check-ignore", "-q", "--", path).returncode == 0
    assert not _git(repo, "status", "--porcelain", "--untracked-files=all").stdout.strip()
    oid = _git(repo, "hash-object", "--", path).stdout.strip()
    base, target = _pins(repo)
    control = _stub_apply_collaborators(monkeypatch)
    _stub_assisted_services(monkeypatch)
    enqueued = []
    if blocked_by:
        monkeypatch.setattr(update_merge, "materialize_assisted_merge_live",
                            lambda *_: pytest.fail("Assisted entered its live tree commands"))
    else:
        monkeypatch.setattr(update_merge, "enqueue_assisted_resolution_task", lambda tx: enqueued.append(tx) or "resolver")
    plan = update_merge.plan_managed_update_merge(build=True)
    assert plan["kind"] == "conflicting" and plan["code_conflict_paths"] == ["a.txt"], plan
    assert plan["local_dirty_count"] == 0 and plan["local_snapshot"] == base
    assert plan["_ignored_merge_tree"] and not plan["_ignored_conflict_trees"], plan
    tx, error = _stash_prologue(monkeypatch, repo, plan=plan)
    assert error is None and tx["local_work_carrier"] == "none"
    assert not _object_exists(repo, oid)

    response = control._start_assisted_merge_fenced(plan, tx)

    body = json.loads(response.body)
    if blocked_by:
        assert response.status_code == 409 and body["reason"] == "ignored_files_at_risk", body
        assert any(key in body["error"] for key in blocked_by), body
        assert not enqueued and not update_merge._merge_head_sha() and update_merge.read_update_tx() == {}
        assert not _git(repo, "status", "--porcelain", "--untracked-files=all").stdout.strip()
    else:
        assert response.status_code == 200 and body["status"] == "assisted_started", body
        [resolver] = enqueued
        m0 = update_merge.read_update_tx()["m0_tree"]
        assert m0 and resolver["m0_tree"] == m0 and update_merge._merge_head_sha() == target
        tree = _git(repo, "ls-tree", "-r", "--name-only", m0, "--", path)
        assert tree.returncode == 0 and not tree.stdout, tree
    assert _pins(repo) == (base, target) and draft.read_bytes() == _PRIVATE and not _object_exists(repo, oid)
    assert _git(repo, "check-ignore", "-q", "--", path).returncode == 0
    return plan


@pytest.mark.parametrize("parent_rule", [False, True], ids=["sparse-rule-only", "parent-keeps-draft"])
def test_assisted_m0_rechecks_missing_skip_worktree_ignore_rule(tmp_path, monkeypatch, parent_rule):
    path = "d/draft.local"
    repo, _head = _conflicting_rules_repo(tmp_path, monkeypatch,
                                        root_rules=f"/{path}\n" if parent_rule else "# no parent rule\n")
    (repo / "d").mkdir()
    (repo / "d" / ".gitignore").write_bytes(b"/draft.local\n")
    _commit_paths(repo, "fork ignores draft in d", "d/.gitignore")
    _git(repo, "update-index", "--skip-worktree", "d/.gitignore").check_returncode()
    (repo / "d" / ".gitignore").unlink()

    _assisted_m0_ignores_private_draft(repo, monkeypatch, path, blocked_by=() if parent_rule else (path,))


@pytest.mark.parametrize(("binary_ignore", "one_sided"), [
    pytest.param(False, False, id="unrelated-live-attribute"),
    pytest.param(True, False, id="binary-live-rule"),
    pytest.param(True, True, id="one-sided-binary-attribute"),
])
def test_assisted_m0_rechecks_ignored_live_merge_attributes(tmp_path, monkeypatch, binary_ignore, one_sided):
    repo, head = _init_repo(tmp_path)
    _git(repo, "config", "core.autocrlf", "false").check_returncode()
    rules = repo / "d" / ".gitignore"
    nested = repo / "d" / "sub" / ".gitignore"
    nested.parent.mkdir(parents=True)
    first = b"# base policy\n/.gitattributes\n" + b"# stable separation\n" * 10
    rules.write_bytes(first)
    nested.write_bytes(b"/draft.local\n")
    _commit_paths(repo, "base rule files", "d/.gitignore", "d/sub/.gitignore")
    _git(repo, "checkout", "-qb", "remote-sim").check_returncode()
    (repo / "a.txt").write_bytes(b"official conflict\n")
    incoming = first + (b"# upstream comment\n" if one_sided else b"/sub/draft.local\n")
    rules.write_bytes(incoming)
    official_paths = ["a.txt", "d/.gitignore"]
    if not one_sided:
        nested.unlink()
        official_paths.append("d/sub/.gitignore")
    _commit_paths(repo, "official conflict and rule edit", *official_paths)
    _git(repo, "checkout", "-q", head).check_returncode()
    (repo / "a.txt").write_bytes(b"fork conflict\n")
    if not one_sided:
        rules.write_bytes(first.replace(b"# base policy", b"# fork policy"))
    _commit_paths(repo, "fork edits a.txt", "a.txt", "d/.gitignore")
    _point_at(monkeypatch, repo)
    (repo / "d" / ".gitattributes").write_bytes(b".gitignore -merge\n" if binary_ignore else b"other.txt -merge\n")
    assert _git(repo, "check-ignore", "-q", "d/.gitattributes").returncode == 0
    attribute = _git(repo, "check-attr", "merge", "--", "d/.gitignore")
    assert attribute.returncode == 0 and attribute.stdout.strip().endswith("unset" if binary_ignore else "unspecified")

    plan = _assisted_m0_ignores_private_draft(
        repo, monkeypatch, "d/sub/draft.local",
        blocked_by=("d/.gitignore", "d/sub/draft.local") if binary_ignore and not one_sided else (),
    )

    tree = plan["_ignored_merge_tree"]
    if one_sided:
        m0 = update_merge.read_update_tx()["m0_tree"]
        assert _git(repo, "show", f"{m0}:d/.gitignore").stdout == incoming.decode("ascii")
        assert rules.read_bytes() == incoming and nested.read_bytes() == b"/draft.local\n"
    else:
        # The disposable plan text-merged the parent and removed the old nested rule.
        assert "/sub/draft.local\n" in _git(repo, "show", f"{tree}:d/.gitignore").stdout
        assert _git(repo, "cat-file", "-e", f"{tree}:d/sub/.gitignore").returncode != 0


@pytest.mark.parametrize("rule_name", [".gitignore", "local.ignore"])
def test_assisted_projects_both_sides_of_multiple_rule_conflicts(tmp_path, monkeypatch, rule_name):
    repo, head = _init_repo(tmp_path)
    if rule_name != ".gitignore":
        _git(repo, "config", "core.excludesFile", rule_name).check_returncode()
    (repo / rule_name).write_text("# common rule\n", encoding="utf-8")
    (repo / "dir").mkdir()
    (repo / "dir" / ".gitignore").write_text("private.txt\n", encoding="utf-8")
    _commit_paths(repo, "base rules", rule_name, "dir/.gitignore")
    _git(repo, "checkout", "-qb", "remote-sim").check_returncode()
    (repo / rule_name).write_text("private.txt\n", encoding="utf-8")
    (repo / "dir" / ".gitignore").write_text("# rule removed\n", encoding="utf-8")
    (repo / "other").mkdir()
    (repo / "other" / ".gitignore").write_text("remote.tmp\n", encoding="utf-8")
    _commit_paths(repo, "remote changes", rule_name, "dir/.gitignore", "other/.gitignore")
    _git(repo, "checkout", "-q", head).check_returncode()
    (repo / rule_name).write_text("# fork comment\n", encoding="utf-8")
    (repo / "other").mkdir()
    (repo / "other" / ".gitignore").write_text("local.tmp\n", encoding="utf-8")
    _commit_paths(repo, "fork changes", rule_name, "other/.gitignore")
    _point_at(monkeypatch, repo)
    private = repo / "dir" / "private.txt"
    private.write_bytes(_PRIVATE)
    private_oid = _git(repo, "hash-object", "dir/private.txt").stdout.strip()
    control = _stub_apply_collaborators(monkeypatch)
    _stub_assisted_services(monkeypatch)
    base, _target = _pins(repo)

    plan = update_merge.plan_managed_update_merge(build=True)
    assert plan["kind"] == "conflicting", plan
    choices = set()
    for tree in plan["_ignored_conflict_trees"]:
        choices.add((_git(repo, "show", f"{tree}:{rule_name}").stdout,
                     _git(repo, "show", f"{tree}:other/.gitignore").stdout))
        assert _git(repo, "show", f"{tree}:dir/.gitignore").stdout == "# rule removed\n"
    assert choices == {(primary, other) for primary in ("# fork comment\n", "private.txt\n")
                       for other in ("local.tmp\n", "remote.tmp\n")}
    tx, error = _stash_prologue(monkeypatch, repo, plan=plan)
    assert error is None
    _refused(control._start_assisted_merge_fenced(plan, tx), "dir/private.txt")
    assert _pins(repo)[0] == base and private.read_bytes() == _PRIVATE and not _object_exists(repo, private_oid)
    assert not update_merge._merge_head_sha()


@pytest.mark.parametrize("tracked", [False, True])
def test_assisted_checks_version_projection_before_writing_carriers(tmp_path, monkeypatch, tracked):
    repo, head = _init_repo(tmp_path)
    (repo / "VERSION").write_bytes(b"1.0.0\n")
    _commit_paths(repo, "base version", "VERSION")
    _git(repo, "checkout", "-qb", "remote-sim").check_returncode()
    (repo / "a.txt").write_bytes(b"official edit\n")
    _commit_paths(repo, "same version official update", "a.txt")
    _git(repo, "checkout", "-q", head).check_returncode()
    if not tracked:
        _git(repo, "rm", "--cached", "VERSION").check_returncode()
    (repo / ".gitignore").write_bytes(b"/VERSION\n")
    (repo / "a.txt").write_bytes(b"fork edit\n")
    _commit_paths(repo, "fork untracks VERSION", ".gitignore", "a.txt")
    if not tracked:
        (repo / "VERSION").write_bytes(_PRIVATE)
    _point_at(monkeypatch, repo)
    assert _git(repo, "check-ignore", "-q", "VERSION").returncode == int(tracked)
    control = _stub_apply_collaborators(monkeypatch)
    _stub_assisted_services(monkeypatch)
    enqueued = []
    monkeypatch.setattr(update_merge, "enqueue_assisted_resolution_task", lambda tx: enqueued.append(tx) or "resolver")
    base, _target = _pins(repo)

    plan = update_merge.plan_managed_update_merge(build=True)
    assert plan["kind"] == "conflicting" and plan["code_conflict_paths"] == ["a.txt"], plan
    assert _git(repo, "ls-tree", "--name-only", plan["_ignored_merge_tree"], "VERSION").stdout == (
        "VERSION\n" if tracked else ""
    )
    tx, error = _stash_prologue(monkeypatch, repo, plan=plan)
    assert error is None
    response = control._start_assisted_merge_fenced(plan, tx)

    if tracked:
        assert (repo / "VERSION").read_bytes() == b"1.0.0\n"
        assert response.status_code == 200 and json.loads(response.body)["status"] == "assisted_started"
        assert enqueued and update_merge._merge_head_sha() == _target
    else:
        assert (repo / "VERSION").read_bytes() == _PRIVATE
        _refused(response, "VERSION")
        assert not enqueued and not update_merge._merge_head_sha()
        assert (repo / "a.txt").read_bytes() == b"fork edit\n"
    assert _pins(repo)[0] == base


@pytest.mark.parametrize("safe", [False, True])
def test_assisted_checks_independent_root_and_nested_rule_choices(tmp_path, monkeypatch, safe):
    repo, _head = _ignored_rules_repo(
        tmp_path, monkeypatch, root_rules="# base root\n", nested_rules="# base nested\n",
        official=[(".gitignore", "# official root\n"), ("dir/.gitignore", "private.txt\n")],
    )
    (repo / ".gitignore").write_bytes(b"/dir/private.txt\n")
    (repo / "dir" / ".gitignore").write_bytes(b"private.txt\n# fork nested\n" if safe else b"# fork nested\n")
    _commit_paths(repo, "fork choices", ".gitignore", "dir/.gitignore")
    private = repo / "dir" / "private.txt"
    private.write_bytes(_PRIVATE)
    private_oid = _git(repo, "hash-object", "dir/private.txt").stdout.strip()
    assert _git(repo, "check-ignore", "-q", "dir/private.txt").returncode == 0
    control = _stub_apply_collaborators(monkeypatch)
    _stub_assisted_services(monkeypatch)
    enqueued = []
    monkeypatch.setattr(update_merge, "enqueue_assisted_resolution_task", lambda tx: enqueued.append(tx) or "resolver")
    base, target = _pins(repo)

    plan = update_merge.plan_managed_update_merge(build=True)
    assert plan["kind"] == "conflicting", plan
    tx, error = _stash_prologue(monkeypatch, repo, plan=plan)
    assert error is None
    response = control._start_assisted_merge_fenced(plan, tx)

    if safe:
        assert response.status_code == 200 and json.loads(response.body)["status"] == "assisted_started"
        assert enqueued and update_merge._merge_head_sha() == target
    else:
        _refused(response, "dir/private.txt")
        assert not enqueued and not update_merge._merge_head_sha()
        assert _git(repo, "show", ":.gitignore").stdout == "/dir/private.txt\n"
    assert _pins(repo)[0] == base and private.read_bytes() == _PRIVATE and not _object_exists(repo, private_oid)


@pytest.mark.parametrize("case", ["clean-deletion", "mixed-hunks", "comment-conflict"])
def test_assisted_checks_hunks_of_one_rule_file(tmp_path, monkeypatch, case):
    """Both complete sides keep the draft ignored; only a resolution of the Git hunks exposes it."""
    gap = "".join(f"# unchanged {n}\n" for n in range(10))
    if case == "clean-deletion":
        common = "# policy\n" + gap + "draft.local\n"
        fork, official = "*.local\n" + gap, "# official\n" + gap + "draft.local\n"
        exposed = "# official\n" + gap
    elif case == "mixed-hunks":
        common = "# policy\n" + gap + "# tail\n"
        fork, official = "draft.local\n" + gap + "# fork tail\n", "# official\n" + gap + "*.local\n"
        exposed = "# official\n" + gap + "# fork tail\n"
    else:
        common = "# policy\n" + gap + "draft.local\n"
        fork, official = (common.replace("# policy", comment) for comment in ("# fork", "# official"))
        exposed = None
    repo, _head = _ignored_rules_repo(tmp_path, monkeypatch, root_rules=common, official=[(".gitignore", official)])
    if case == "comment-conflict":
        _git(repo, "config", "merge.conflictStyle", "diff3").check_returncode()
        (repo / ".gitattributes").write_text(".gitignore conflict-marker-size=13\n", encoding="utf-8")
        _commit_paths(repo, "custom conflict presentation", ".gitattributes")
    rules = repo / ".gitignore"
    rules.write_text(fork, encoding="utf-8")
    _commit_paths(repo, "fork rule changes", ".gitignore")
    control = _stub_apply_collaborators(monkeypatch)
    _stub_assisted_services(monkeypatch)
    enqueued = []
    monkeypatch.setattr(update_merge, "enqueue_assisted_resolution_task", lambda tx: enqueued.append(tx) or "resolver")
    private = repo / "draft.local"
    private.write_bytes(_PRIVATE)
    oid = _git(repo, "hash-object", private.name).stdout.strip()
    assert _git(repo, "check-ignore", "-q", private.name).returncode == 0
    base, target = _pins(repo)

    plan = update_merge.plan_managed_update_merge(build=True)

    assert plan["kind"] == "conflicting" and not plan["_ignored_displaced_paths"], plan
    variants = {_git(repo, "show", f"{tree}:.gitignore").stdout for tree in plan["_ignored_conflict_trees"]}
    assert {fork, official} <= variants
    if exposed is None:
        marked = _git(repo, "show", f"{plan['_ignored_merge_tree']}:.gitignore").stdout
        assert marked.startswith("<" * 13 + " ") and "\n" + "|" * 13 + " " in marked
    else:
        assert exposed in variants
        if case == "mixed-hunks":
            assert "draft.local\n" + gap + "*.local\n" in variants
    tx, error = _stash_prologue(monkeypatch, repo, plan=plan)
    assert error is None
    response = control._start_assisted_merge_fenced(plan, tx)
    if exposed is not None:
        _refused(response, private.name)
        assert not enqueued and not update_merge._merge_head_sha()
        assert rules.read_text(encoding="utf-8") == fork
    else:
        assert response.status_code == 200 and json.loads(response.body)["status"] == "assisted_started"
        assert enqueued and update_merge._merge_head_sha() == target
    assert _pins(repo) == (base, target) and private.read_bytes() == _PRIVATE and not _object_exists(repo, oid)
    assert _git(repo, "check-ignore", "-q", private.name).returncode == 0


@pytest.mark.parametrize("late_private", [False, True], ids=["no-ignored-file", "late-ignored-file"])
def test_assisted_rechecks_unproved_root_hunks_after_planning(tmp_path, monkeypatch, late_private):
    """Five independent conflicts exceed the cap; the late check decides from live ignored names."""
    def rules(side):
        first = "draft.local\n" if side == "fork" else f"# {side} first\n"
        last = "*.local\n" if side == "official" else f"# {side} last\n"
        return "".join(
            rule + "".join(f"# gap {n}-{line}\n" for line in range(10))
            for n, rule in enumerate((first, *(f"/{side}-{i}.tmp\n" for i in range(3)), last))
        )

    repo, _head = _ignored_rules_repo(tmp_path, monkeypatch, root_rules=rules("common"),
                                     official=[(".gitignore", rules("official"))])
    (repo / ".gitignore").write_text(rules("fork"), encoding="utf-8")
    _commit_paths(repo, "five conflicting changes", ".gitignore")
    control = _stub_apply_collaborators(monkeypatch)
    _stub_assisted_services(monkeypatch)
    enqueued = []
    monkeypatch.setattr(update_merge, "enqueue_assisted_resolution_task", lambda tx: enqueued.append(tx) or "resolver")
    base, target = _pins(repo)

    plan = update_merge.plan_managed_update_merge(build=True)
    assert plan["kind"] == "conflicting" and plan["_ignored_displaced_paths"] == (b"",), plan
    assert len(plan["_ignored_conflict_trees"]) <= 16
    tx, error = _stash_prologue(monkeypatch, repo, plan=plan)
    assert error is None
    private = repo / "draft.local"
    if late_private:
        private.write_bytes(_PRIVATE)
        oid = _git(repo, "hash-object", private.name).stdout.strip()
        assert _git(repo, "check-ignore", "-q", private.name).returncode == 0
    response = control._start_assisted_merge_fenced(plan, tx)

    if late_private:
        _refused(response, private.name)
        assert not enqueued and not update_merge._merge_head_sha()
        assert private.read_bytes() == _PRIVATE and not _object_exists(repo, oid)
    else:
        assert response.status_code == 200 and json.loads(response.body)["status"] == "assisted_started"
        assert enqueued and update_merge._merge_head_sha() == target
    assert _pins(repo) == (base, target)


def test_assisted_projects_stage_one_only_path_displaced_by_directory(tmp_path, monkeypatch):
    from supervisor.update_candidate import _git_run
    from supervisor.update_merge_plan import _ignored_merge_projection

    repo, _head = _init_repo(tmp_path)
    _point_at(monkeypatch, repo)
    (repo / "directory").mkdir()
    (repo / "directory" / "kept.txt").write_bytes(b"kept\n")
    assert _git(repo, "add", "directory/kept.txt").returncode == 0
    oid = _git(repo, "rev-parse", "HEAD:a.txt").stdout.strip()
    # A rename conflict can leave only the ancestor at the old path.
    # Pass NUL-framed bytes so Windows text-mode stdin cannot append CR to the path.
    inserted = subprocess.run(["git", "-C", str(repo), "update-index", "-z", "--index-info"],
                              input=f"100644 {oid} 1\tdirectory\0".encode("ascii"), capture_output=True)
    assert inserted.returncode == 0, inserted.stderr
    assert _git(repo, "ls-files", "--unmerged").stdout == f"100644 {oid} 1\tdirectory\n"

    projected = _ignored_merge_projection(str(repo), _git_run)

    assert b"directory" in projected["_ignored_displaced_paths"]
    assert _git(repo, "show", f"{projected['_ignored_merge_tree']}:directory/kept.txt").stdout == "kept\n"
