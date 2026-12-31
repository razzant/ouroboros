"""The destructive bootstrap path requires launcher identity, not a copied marker."""

from __future__ import annotations

import json
import os
import subprocess

import pytest


class _GitOps:
    def __init__(self):
        self.safe_restart_calls = []
        self.local_sync_calls = []

    def init(self, **_kwargs):
        return None

    def ensure_repo_present(self):
        return None

    def safe_restart(self, **kwargs):
        self.safe_restart_calls.append(kwargs)
        return True, "reset"

    def sync_runtime_dependencies(self, **kwargs):
        self.local_sync_calls.append(kwargs)
        return True, "ok"

    def import_test(self):
        return {"ok": True}


def test_bootstrap_marker_without_matching_repo_identity_skips_reset(monkeypatch, tmp_path):
    import server

    git = _GitOps()
    monkeypatch.setattr(server, "REPO_DIR", tmp_path / "external")
    monkeypatch.setattr(server, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(server, "_LAUNCHER_MANAGED", True)
    monkeypatch.setattr(server, "_LAUNCHER_MANAGED_REPO_DIR", str(tmp_path / "other"))
    monkeypatch.setattr(server, "setup_remote_if_configured", lambda *args: None)

    ok, message = server._bootstrap_supervisor_repo({}, git)

    assert ok is True
    assert "local-dev" in message
    assert git.safe_restart_calls == []
    assert git.local_sync_calls == [{"reason": "bootstrap_local_dev"}]


def test_bootstrap_matching_repo_identity_keeps_managed_reset(monkeypatch, tmp_path):
    import server

    repo = tmp_path / "managed"
    repo.mkdir()
    git = _GitOps()
    monkeypatch.setattr(server, "REPO_DIR", repo)
    monkeypatch.setattr(server, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(server, "_LAUNCHER_MANAGED", True)
    monkeypatch.setattr(server, "_LAUNCHER_MANAGED_REPO_DIR", str(repo.resolve()))
    monkeypatch.setattr(server, "setup_remote_if_configured", lambda *args: None)
    monkeypatch.setattr(server, "_has_active_evolution_transaction", lambda: False)
    monkeypatch.setattr(server, "_safe_restart_serialized", lambda fn, **kwargs: fn(**kwargs))

    ok, message = server._bootstrap_supervisor_repo({}, git)

    assert ok is True
    assert message == "reset"
    assert git.safe_restart_calls == [{"reason": "bootstrap", "unsynced_policy": "rescue_and_reset"}]
    assert git.local_sync_calls == []


@pytest.mark.parametrize("evolving", [False, True])
def test_a_start_blocked_by_an_unfinished_update_leaves_the_campaign_alone(monkeypatch, tmp_path, evolving):
    """An unfinished update keeps the checkout from the start's reset as an evolution transaction does. Only the
    transaction pauses the campaign: over an update it was switched off, and told it had a transaction to protect."""
    import server
    from supervisor import evolution_lifecycle, update_merge

    repo, git, told = tmp_path / "managed", _GitOps(), []
    repo.mkdir()
    git.safe_restart = lambda **_kwargs: (False, "the checkout has unsaved work")
    monkeypatch.setattr(server, "REPO_DIR", repo)
    monkeypatch.setattr(server, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(server, "_LAUNCHER_MANAGED", True)
    monkeypatch.setattr(server, "_LAUNCHER_MANAGED_REPO_DIR", str(repo.resolve()))
    monkeypatch.setattr(server, "setup_remote_if_configured", lambda *args: None)
    monkeypatch.setattr(server, "_has_active_evolution_transaction", lambda: evolving)
    monkeypatch.setattr(server, "_safe_restart_serialized", lambda fn, **kwargs: fn(**kwargs))
    monkeypatch.setattr(update_merge, "active_update_tx", lambda: {"phase": "assisted_resolution"})
    monkeypatch.setattr(evolution_lifecycle, "disable_evolution_projection", lambda: told.append("off"))
    monkeypatch.setattr(evolution_lifecycle, "pause_evolution_campaign", told.append)

    assert server._bootstrap_supervisor_repo({}, git) == (False, "the checkout has unsaved work")
    assert [bool(told), "off" in told] == [evolving, evolving]


def test_bootstrap_legacy_launcher_metadata_keeps_managed_reset(monkeypatch, tmp_path):
    import server

    repo = tmp_path / "managed"
    (repo / ".git").mkdir(parents=True)
    # What a launcher older than v7.4.1 rewrites on every start: its bundle manifest, no repo path.
    (repo / ".git" / "ouroboros-managed.json").write_text(json.dumps({
        "schema_version": 1, "app_version": "7.4.0", "source_sha": "0" * 40,
        "managed_remote_name": "managed", "managed_local_branch": "ouroboros"}), encoding="utf-8")
    git = _GitOps()
    monkeypatch.setattr(server, "REPO_DIR", repo)
    monkeypatch.setattr(server, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(server, "_LAUNCHER_MANAGED", True)
    monkeypatch.setattr(server, "_LAUNCHER_MANAGED_REPO_DIR", "")
    monkeypatch.setattr(server, "setup_remote_if_configured", lambda *args: None)
    monkeypatch.setattr(server, "_has_active_evolution_transaction", lambda: False)
    monkeypatch.setattr(server, "_safe_restart_serialized", lambda fn, **kwargs: fn(**kwargs))

    ok, message = server._bootstrap_supervisor_repo({}, git)

    assert ok is True and message == "reset"
    assert git.safe_restart_calls == [{"reason": "bootstrap", "unsynced_policy": "rescue_and_reset"}]


@pytest.mark.parametrize("layout", ["archive", "archive-equal-branches", "unborn", "empty-dot-git", "broken-gitfile", "foreign-gitfile",
                                    "linked", "linked-newline-admin",
                                    "git-child", "same-top", "index", "common", "objects", "config",
                                    "archive-status", "archive-add", "archive-commit", "archive-branch", "archive-hook"])
def test_supervisor_boot_cannot_write_to_the_enclosing_repository(tmp_path, monkeypatch, layout):
    import json
    import server
    from ouroboros.git_selection import SOURCE_BOOTSTRAP_PENDING
    from supervisor import git_ops, git_ops_updates
    from tests._workspace_git import _git_environment

    # Keep both the production calls and the independent oracle away from a test runner's own Git dirs/config.
    clean_env = _git_environment()
    for name in set(os.environ) - set(clean_env):
        monkeypatch.delenv(name)
    for name in ("GIT_CONFIG_GLOBAL", "GIT_CONFIG_NOSYSTEM"):
        monkeypatch.setenv(name, clean_env[name])

    def git(repo, *args):
        return subprocess.run(["git", "-C", str(repo), *args], env=clean_env, check=True,
                              capture_output=True).stdout.strip()

    def seed(repo):
        repo.mkdir()
        git(repo, "init", "-q", "-b", "sentinel")
        git(repo, "config", "user.name", "Sentinel author")
        git(repo, "config", "user.email", "sentinel@example.invalid")
        (repo / "VERSION").write_text("7.13.3\n", encoding="utf-8")
        (repo / ".gitignore").write_text("src/\n", encoding="utf-8")
        git(repo, "add", "-A")
        git(repo, "-c", "commit.gpgsign=false", "commit", "-qm", "original contents")

    outer = tmp_path / "outer"
    seed(outer)
    repo = outer / "src"
    if layout in {"same-top", "index", "common", "objects", "config"}:
        seed(repo)
    elif layout in {"linked", "linked-newline-admin"}:
        if layout == "linked-newline-admin" and os.name == "nt":
            pytest.skip("line feed in a Git directory name is POSIX-only")
        own = tmp_path / ("linked\norigin" if layout == "linked-newline-admin" else "linked-origin")
        seed(own)
        git(own, "worktree", "add", "-q", "-b", "linked", str(repo))
    else:
        repo.mkdir()
    (repo / "VERSION").write_text("7.13.3\n", encoding="utf-8")
    marker = repo / ".git"
    outer_git = outer / ".git"
    if layout == "empty-dot-git":
        marker.mkdir()
    elif layout == "unborn":
        git(repo, "init", "-q", "-b", "kept-unborn")
    elif layout == "broken-gitfile":
        marker.write_text("gitdir: missing\n", encoding="utf-8")
    elif layout == "foreign-gitfile":
        marker.write_text("gitdir: ../.git\n", encoding="utf-8")
    if layout == "same-top":
        (marker / git_ops.MANAGED_REPO_META_NAME).write_text(json.dumps({"managed_remote_url": str(outer)}))
    if layout == "archive-hook":
        if os.name == "nt":
            pytest.skip("real failing POSIX pre-commit hook")
        hooks = tmp_path / "hooks"
        hooks.mkdir()
        hook = hooks / "pre-commit"
        hook.write_text("#!/bin/sh\necho 'fixture rejected commit' >&2\nexit 1\n", encoding="utf-8")
        hook.chmod(0o755)
        monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
        monkeypatch.setenv("GIT_CONFIG_KEY_0", "core.hooksPath")
        monkeypatch.setenv("GIT_CONFIG_VALUE_0", str(hooks))

    def outer_state():
        return (git(outer, "show-ref"), *(outer_git.joinpath(name).read_bytes() for name in ("config", "HEAD", "index")),
                sorted(path.relative_to(outer_git) for path in (outer_git / "objects").rglob("*") if path.is_file()))

    before = outer_state()
    for name, value in {
        "git-child": {"GIT_DIR": outer_git, "GIT_WORK_TREE": outer},
        "same-top": {"GIT_DIR": outer_git, "GIT_WORK_TREE": repo},
        "index": {"GIT_INDEX_FILE": outer_git / "index"},
        "common": {"GIT_COMMON_DIR": outer_git},
        "objects": {"GIT_OBJECT_DIRECTORY": outer_git / "objects"},
        "config": {"GIT_CONFIG": outer_git / "config"},
    }.get(layout, {}).items():
        monkeypatch.setenv(name, str(value))
    expected_env = dict(os.environ)
    data = tmp_path / "data"
    settings = {"GITHUB_REPO": "owner/sample", "GITHUB_TOKEN": "test token"}
    monkeypatch.setattr(server, "REPO_DIR", repo)
    monkeypatch.setattr(server, "DATA_DIR", data)
    monkeypatch.setattr(server, "_LAUNCHER_MANAGED", False)
    monkeypatch.delenv("OUROBOROS_MANAGED_BY_LAUNCHER", raising=False)
    expected_env.pop("OUROBOROS_MANAGED_BY_LAUNCHER", None)
    for name in ("REPO_DIR", "DRIVE_ROOT", "BRANCH_DEV", "BRANCH_STABLE", "REMOTE_URL"):
        monkeypatch.setattr(git_ops, name, getattr(git_ops, name))  # restore real init's rebindings
    downstream = []
    monkeypatch.setattr(server, "setup_remote_if_configured", lambda *_: downstream.append("remote"))
    monkeypatch.setattr(git_ops, "sync_runtime_dependencies", lambda **_: (True, "fixture"))
    monkeypatch.setattr(git_ops, "import_test", lambda: {"ok": True})
    if layout in {"archive-status", "archive-add", "archive-commit", "archive-branch"}:
        capture = git_ops.git_capture
        stopped = layout.removeprefix("archive-")
        monkeypatch.setattr(git_ops, "git_capture", lambda cmd, **kwargs:
                            (128, "", f"synthetic {stopped} failure") if cmd[1] == stopped else capture(cmd, **kwargs))
    if layout == "archive-equal-branches":
        monkeypatch.setattr(server, "_runtime_branch_defaults", lambda: ("ouroboros", "ouroboros"))

    ok, detail = server._bootstrap_supervisor_repo(settings)

    assert outer_state() == before
    assert dict(os.environ) == expected_env and settings == {"GITHUB_REPO": "owner/sample", "GITHUB_TOKEN": "test token"}
    if layout in {"archive", "archive-equal-branches", "linked", "linked-newline-admin"}:
        assert ok and downstream == ["remote"], detail
        assert git(repo, "cat-file", "-t", "v7.13.3") == b"tag"
        assert git(repo, "branch", "--show-current") == (b"ouroboros" if layout.startswith("archive") else b"linked")
        assert not (marker / SOURCE_BOOTSTRAP_PENDING).exists()
    else:
        assert not ok and "Git bootstrap skipped" in detail and downstream == []
        if layout == "unborn":
            assert "no verified HEAD commit" in detail
            assert git(repo, "symbolic-ref", "--short", "HEAD") == b"kept-unborn"
            assert git(repo, "status", "--porcelain") == b"?? VERSION"
        if layout == "git-child":
            assert not marker.exists(), "the redirected launch must not create a misleading bootstrap"
        if layout.startswith("archive-"):
            assert ("fixture rejected commit" if layout == "archive-hook" else f"synthetic {stopped} failure") in detail
            assert git(repo, "tag", "-l") == b""
            assert bool(git(repo, "branch", "--list")) == (layout == "archive-branch")
            pending = marker / SOURCE_BOOTSTRAP_PENDING
            assert pending.is_file()
            (repo / "new-work").write_bytes(b"do not adopt or remove")
            after = git(repo, "status", "--porcelain")
            config_before = (marker / "config").read_bytes()
            assert "did not finish" in server._bootstrap_supervisor_repo(settings)[1]
            assert git(repo, "status", "--porcelain") == after
            assert (marker / "config").read_bytes() == config_before
            assert pending.is_file() and not downstream and outer_state() == before
    if layout == "same-top":
        from types import SimpleNamespace
        from ouroboros import server_boot, server_restart, store_switch, update_letter
        from supervisor import state, update_merge

        def unexpected(*_args, **_kwargs):
            pytest.fail("startup ran an unchecked Git-dependent action")

        with monkeypatch.context() as probe:
            probe.setattr(git_ops, "git_capture", unexpected)
            probe.setattr(git_ops._update_source, "git_fetch_probe_bounded", unexpected)
            probe.setattr(state, "read_state", lambda *_a, **_k: SimpleNamespace(quality="initialized"))
            assert git_ops_updates.probe_managed_update_status() == ({}, "", False)
            checked = git_ops.compute_managed_update_status(fetch=True)
            assert checked["check_ok"] is False and not checked.get("checked_at")
            assert any("GIT_DIR" in warning for warning in checked["warnings"])
            passive = git_ops.compute_managed_update_status(fetch=False)
            assert passive["check_ok"] is False and not passive["current_sha"] and not passive.get("checked_at")
            assert any(w.startswith("git_checkout_unverified:") for w in passive["warnings"])
            assert update_merge.plan_managed_update_merge()["reason"] == "git_checkout_unverified"
            ok, refusal = git_ops.prepare_managed_update(expected_base_sha="1" * 40, expected_target_sha="2" * 40)
            assert not ok and refusal["reason"] == "git_checkout_unverified"
            assert git_ops.checkout_and_reset("sentinel")[0] is False
            probe.setattr(update_merge, "acquire_update_lock", unexpected)
            ok, why = server_restart._safe_restart_serialized(unexpected, reason="owner_restart", unsynced_policy="ignore")
            assert not ok and "GIT_DIR" in why

        # Independent boot workers cannot treat the supervisor's refusal as their own green light.
        monkeypatch.setattr(git_ops, "compute_managed_update_status", unexpected)
        monkeypatch.setattr(update_letter, "runtime_status", unexpected)
        monkeypatch.setattr(update_letter, "refresh_after_check", unexpected)
        monkeypatch.setattr(store_switch, "run_switch_seam", unexpected)
        monkeypatch.setattr(update_merge, "rollback_managed_update_on_boot", unexpected)
        target = git(repo, "rev-parse", "HEAD").decode("ascii")
        intent = store_switch.record_switch_intent(data, target_sha=target, target_ref="sentinel",
                                                  reason="fixture", door="ui_rollback")
        update_merge.write_update_tx({"phase": "rolling_back", "pre_update_sha": target})
        saved_tx = update_merge.read_update_tx()

        notices = []
        server_boot.run_boot_update_check(True, notices.append)
        assert notices == [{"type": "update_status_ready", "available": False, "check_ok": False}]
        assert store_switch.resume_pending_switch(data, repo_dir=repo)["status"] == "git_checkout_unverified"
        census = {"worker_exits": {"unconfirmed": []}, "live_children": [],
                  "owned_stop": {"state": "completed", "unconfirmed": []}}
        assert store_switch.switch_at_restart(data, repo, census, restart_drained=True)["status"] == "git_checkout_unverified"
        assert update_merge.finalize_managed_update_on_boot()["reason"] == "git_checkout_unverified"
        assert store_switch.read_switch_intent(data) == intent and update_merge.read_update_tx() == saved_tx
        assert outer_state() == before
