"""Real-Git preservation and crash boundaries of the managed-update stash owner."""

import json
import os
import sys
from types import SimpleNamespace

import pytest

from ouroboros.gateway import control
from supervisor import git_ops, update_candidate, update_merge
from tests import _dialogue as dialogue_test
from tests._telegram_phone import telegram_phone
from tests.test_update_dirty_stash import _git, _init_repo, _point_at
from tests.test_update_merge_assisted import _stub_worker_gates



class Crash(BaseException):
    """A process interruption must escape ordinary exception recovery."""


def _fixture(tmp_path, monkeypatch, consumer="boot_finalize", logs=()):
    """``logs``: files the base's ``.gitignore`` ignores and the owner's local change of it does not."""
    repo, branch = _init_repo(tmp_path)
    if logs:
        (repo / ".gitignore").write_text("*.ownlog\n", encoding="utf-8")
        assert _git(repo, "add", "-A").returncode == 0 and _git(repo, "commit", "-qm", "logs").returncode == 0
    _point_at(monkeypatch, tmp_path, repo, branch)
    _stub_worker_gates(monkeypatch)
    pre = _git(repo, "rev-parse", "HEAD").stdout.strip()
    (repo / "a.txt").write_text("owner work\n", encoding="utf-8")
    (repo / "scratch.txt").write_text("owner scratch\n", encoding="utf-8")
    for name in logs:
        (repo / ".gitignore").write_text("# logs are kept\n", encoding="utf-8")
        (repo / name).write_bytes(b"owner " + os.fsencode(name) + b"\n")
    status, sha, error = update_merge.stash_local_changes_for_update("fault-test")
    assert status == "ok" and sha, error
    assert update_merge.create_rescue_local_ref(sha)
    tx = {"pre_update_sha": pre, "pre_update_branch": branch, "stash_sha": sha,
          "target_sha": pre, "attempt_id": "fault-test"}
    if consumer in {"boot_finalize", "boot_diverged", "rollback"}:
        (repo / "official.txt").write_text("official\n", encoding="utf-8")
        assert _git(repo, "add", "-A").returncode == 0
        assert _git(repo, "commit", "-qm", "official").returncode == 0
        current = _git(repo, "rev-parse", "HEAD").stdout.strip()
        tx.update(target_sha=current, merge_commit=current, pre_restart_smoke="passed")
    if consumer == "boot_diverged":
        # An unrelated local descendant, not the update's merge commit.
        tx.pop("merge_commit")
        tx["target_sha"] = "f" * 40
        tx["phase"] = "assisted_resolution"
    elif consumer == "rollback":
        tx["phase"] = "rolling_back"
    elif consumer == "boot_finalize":
        tx["phase"] = "pending_boot_smoke"
    else:
        tx["phase"] = "stashing_local_work"
    update_merge.write_update_tx(tx)
    return repo, tx


def _drive(consumer, tx):
    if consumer == "gateway_unwind":
        return {"stash_note": control._unwind_stashed_update(tx, "test_unwind")}
    if consumer == "rollback":
        ok, note = update_merge.rollback_managed_update("test_rollback")
        return {"rolled_back": ok, "stash_note": note}
    return update_merge.finalize_managed_update_on_boot(supervisor_ready=True)


def _events(tmp_path):
    path = tmp_path / "data" / "logs" / "supervisor.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


@pytest.mark.parametrize("phase", ["boot_preapply", "rollback"])
def test_boot_recovery_retires_this_generations_reader_before_the_git_write(tmp_path, monkeypatch, phase):
    from ouroboros.gateway import history_reader

    repo, _tx = _fixture(tmp_path, monkeypatch, phase)
    root = tmp_path / "data"
    reader = history_reader.HistoryReader()
    reader.bind(root)
    monkeypatch.setattr(history_reader, "reader", reader)
    capture = git_ops.git_capture
    writes = []

    def observe(cmd, *args, **kwargs):
        if cmd[1] in {"checkout", "reset", "clean"} or cmd[:3] == ["git", "stash", "apply"]:
            assert reader._stopped and reader._failure == "checkout_changing"
            writes.append(cmd[1])
        return capture(cmd, *args, **kwargs)

    monkeypatch.setattr(git_ops, "git_capture", observe)
    result = update_merge.finalize_managed_update_on_boot(supervisor_ready=True)
    assert "stash" in writes and ("reset" in writes) is (phase == "rollback"), (writes, result)
    assert (repo / "a.txt").read_text(encoding="utf-8") == "owner work\n"
    assert not reader.live_children()


@pytest.mark.parametrize("consumer", ["rollback", "boot_preapply", "gateway_unwind"])
def test_each_consumer_retains_failed_marker_and_replay_preserves_later_edits(tmp_path, monkeypatch, consumer):
    repo, tx = _fixture(tmp_path, monkeypatch, consumer)
    real_write = update_merge.write_update_tx

    def fail_final_marker(payload):
        if payload.get("stash_restored"):
            raise OSError("injected completion write failure")
        real_write(payload)

    monkeypatch.setattr(update_merge, "write_update_tx", fail_final_marker)
    result = _drive(consumer, tx)
    assert "unconfirmed" in result["stash_note"], result
    assert result.get("rolled_back") is not True
    assert result.get("finalized") is not True
    saved = update_merge.read_update_tx()
    assert saved["stash_restore"]["status"] == "applying"
    assert saved["_schema_version"] == 2 and not saved.get("stash_restored")
    assert (repo / "a.txt").read_text(encoding="utf-8") == "owner work\n"
    assert tx["stash_sha"] in _git(repo, "stash", "list", "--format=%H").stdout
    assert not any(event["type"] == "managed_update_stash_restored" for event in _events(tmp_path))

    (repo / "a.txt").write_text("owner work plus later edits\n", encoding="utf-8")
    (repo / "later.txt").write_text("later untracked\n", encoding="utf-8")
    monkeypatch.setattr(update_merge, "write_update_tx", real_write)
    real_capture, calls = git_ops.git_capture, []

    def capture(cmd):
        calls.append(cmd)
        return real_capture(cmd)

    monkeypatch.setattr(git_ops, "git_capture", capture)
    resumed = update_merge.finalize_managed_update_on_boot(supervisor_ready=True)
    assert "unconfirmed" in resumed["stash_note"]
    if consumer == "rollback":
        assert update_merge.read_update_tx()["phase"] == update_merge.MARKER_CLEANUP_RETRY_PHASE
        resumed = update_merge.finalize_managed_update_on_boot(supervisor_ready=True)
        assert resumed["finalized"] is True and not resumed.get("rolled_back")
    assert update_merge.read_update_tx() == {}
    assert (repo / "a.txt").read_text(encoding="utf-8") == "owner work plus later edits\n"
    assert (repo / "later.txt").read_text(encoding="utf-8") == "later untracked\n"
    assert not any(cmd[1] in {"reset", "clean", "checkout"} or cmd[:3] == ["git", "stash", "apply"] for cmd in calls)


def test_crash_between_apply_and_marker_uses_old_reader_refusal_then_new_reader_handoff(tmp_path, monkeypatch):
    repo, tx = _fixture(tmp_path, monkeypatch, "rollback")
    real_capture = git_ops.git_capture

    def crash_after_apply(cmd):
        result = real_capture(cmd)
        if cmd[:3] == ["git", "stash", "apply"]:
            assert result[0] == 0
            raise Crash()
        return result

    monkeypatch.setattr(git_ops, "git_capture", crash_after_apply)
    with pytest.raises(Crash):
        update_merge.rollback_managed_update("crash")
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == tx["pre_update_sha"]
    assert (repo / "a.txt").read_text(encoding="utf-8") == "owner work\n"
    marker = update_merge._update_tx_marker_path()
    before = marker.read_bytes()
    monkeypatch.setattr(update_merge, "UPDATE_TX_SCHEMA_VERSION", 1)
    monkeypatch.setattr(git_ops, "git_capture", lambda cmd: pytest.fail(f"old reader ran Git: {cmd}"))
    assert update_merge.read_update_tx_strict()[0] == "future"
    assert update_merge.rollback_managed_update("old-reader")[0] is False
    refused = update_merge.finalize_managed_update_on_boot()
    assert "newer version" in refused["reason"]
    assert marker.read_bytes() == before
    monkeypatch.setattr(update_merge, "UPDATE_TX_SCHEMA_VERSION", 2)
    monkeypatch.setattr(git_ops, "git_capture", real_capture)
    (repo / "a.txt").write_text("later owner work\n", encoding="utf-8")
    resumed = update_merge.finalize_managed_update_on_boot()
    assert resumed["rolled_back"] is True
    assert "unconfirmed" in resumed["stash_note"]
    assert (repo / "a.txt").read_text(encoding="utf-8") == "later owner work\n"


def test_rollback_checkout_before_restore_refuses_unsafe_old_recovery(tmp_path, monkeypatch):
    repo, tx = _fixture(tmp_path, monkeypatch, "rollback")
    real_capture = git_ops.git_capture

    def crash_after_checkout(cmd):
        result = real_capture(cmd)
        if cmd[:3] == ["git", "checkout", "-B"]:
            raise Crash()
        return result

    monkeypatch.setattr(git_ops, "git_capture", crash_after_checkout)
    with pytest.raises(Crash):
        update_merge.rollback_managed_update("before-restore")
    saved = update_merge.read_update_tx()
    assert saved["_schema_version"] == 2 and "stash_restore" not in saved
    before = update_merge._update_tx_marker_path().read_bytes()
    monkeypatch.setattr(update_merge, "UPDATE_TX_SCHEMA_VERSION", 1)
    assert update_merge.read_update_tx_strict()[0] == "future"
    assert update_merge.rollback_managed_update("old-reader")[0] is False
    assert update_merge._update_tx_marker_path().read_bytes() == before
    monkeypatch.setattr(update_merge, "UPDATE_TX_SCHEMA_VERSION", 2)
    monkeypatch.setattr(git_ops, "git_capture", real_capture)
    assert update_merge.rollback_managed_update("resume")[0] is True
    assert (repo / "a.txt").read_text(encoding="utf-8") == "owner work\n"


def test_write_ahead_failure_does_not_apply_or_clear_and_retry_still_restores(tmp_path, monkeypatch):
    repo, tx = _fixture(tmp_path, monkeypatch, "boot_preapply")
    real_write = update_merge.write_update_tx
    monkeypatch.setattr(update_merge, "write_update_tx", lambda payload: (_ for _ in ()).throw(OSError("read-only disk")))
    result = update_merge.finalize_managed_update_on_boot()
    assert result["reason"] == "stash_recovery_incomplete"
    assert (repo / "a.txt").read_text(encoding="utf-8") == "base\n"
    assert update_merge.read_update_tx()["stash_sha"] == tx["stash_sha"]
    monkeypatch.setattr(update_merge, "write_update_tx", real_write)
    result = update_merge.finalize_managed_update_on_boot()
    assert result["stash_restore_status"] == "restored"
    assert (repo / "a.txt").read_text(encoding="utf-8") == "owner work\n"


def _conflict(tmp_path, monkeypatch):
    repo, branch = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, branch)
    path = "conflict 'named' file.txt" if sys.platform == "win32" else " conflict\nname.txt "
    (repo / path).write_text("base\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "conflict base")
    pre = _git(repo, "rev-parse", "HEAD").stdout.strip()
    (repo / path).write_text("owner\n", encoding="utf-8")
    (repo / "scratch.txt").write_text("owner scratch\n", encoding="utf-8")
    status, sha, _ = update_merge.stash_local_changes_for_update("conflict")
    assert status == "ok"
    (repo / path).write_text("official\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "official")
    target = _git(repo, "rev-parse", "HEAD").stdout.strip()
    tx = {"phase": "pending_boot_smoke", "pre_update_sha": pre, "pre_update_branch": branch,
          "target_sha": target, "merge_commit": target, "pre_restart_smoke": "passed", "stash_sha": sha}
    update_merge.write_update_tx(tx)
    return repo, tx, path


def test_real_conflict_census_and_stdout_are_recorded_before_cleanup_and_reach_notice(tmp_path, monkeypatch):
    repo, tx, path = _conflict(tmp_path, monkeypatch)
    real_capture = git_ops.git_capture
    before_cleanup = []

    def capture(cmd):
        if cmd[:3] == ["git", "reset", "--hard"]:
            record = update_merge.read_update_tx()["stash_restore"]
            assert record["status"] == "cleanup_pending"
            assert record["conflict_paths"] == [path]
            assert record["apply_returncode"] == 1
            assert record["stdout"] and not record["stderr"]
            assert (repo / "scratch.txt").exists()
            before_cleanup.append(record)
        return real_capture(cmd)

    monkeypatch.setattr(git_ops, "git_capture", capture)
    result = update_merge.finalize_managed_update_on_boot()
    assert before_cleanup and result["finalized"] is True
    assert result["stash_restore_status"] == "preserved"
    assert json.dumps(path) in result["stash_note"]
    assert "Git diagnostics:" in result["stash_note"]
    assert "git stash apply " + tx["stash_sha"] in result["stash_note"]
    # RVD4 15: the owner's notice carries the exact command as its own one-line instruction, apart from Git's note.
    notice = update_merge.boot_outcome_notice(result)["progress_meta"]["notice"]
    assert (notice["step"], notice["instruction"]) == ("restore_kept_changes", "git stash apply " + tx["stash_sha"])
    assert _git(repo, "status", "--porcelain").stdout == ""
    assert tx["stash_sha"] in _git(repo, "stash", "list", "--format=%H").stdout
    event = next(row for row in _events(tmp_path) if row["type"] == "managed_update_stash_restore_failed")
    assert event["conflict_paths"] == [path] and event["cleanup"]["verified_clean"] is True
    assert event["stdout"] == before_cleanup[0]["stdout"]
    assert not update_merge.active_update_tx()


def test_cleanup_failure_is_not_success_and_replay_preserves_unmerged_files(tmp_path, monkeypatch):
    from supervisor import worker_chat_lane, workers

    monkeypatch.setattr(workers, "_repo_writer_gate_reason", "")
    repo, tx, path = _conflict(tmp_path, monkeypatch)
    real_capture = git_ops.git_capture

    def fail_reset(cmd):
        if cmd[:3] == ["git", "reset", "--hard"]:
            return 1, "", "index write denied"
        return real_capture(cmd)

    monkeypatch.setattr(git_ops, "git_capture", fail_reset)
    result = update_merge.finalize_managed_update_on_boot()
    assert result["finalized"] is False and "cleanup failed" in result["stash_note"]
    assert update_candidate.live_unmerged_paths() == [path]
    partial = (repo / path).read_bytes()
    (repo / "late.txt").write_text("later work\n", encoding="utf-8")
    monkeypatch.setattr(git_ops, "git_capture", real_capture)
    resumed = update_merge.finalize_managed_update_on_boot()
    assert resumed["stash_restore_status"] == "preserved"
    assert "unconfirmed" in resumed["stash_note"] and "cleanup failed" in resumed["stash_note"]
    assert (repo / path).read_bytes() == partial
    assert (repo / "late.txt").read_text(encoding="utf-8") == "later work\n"
    assert update_candidate.live_unmerged_paths() == [path]
    assert update_merge.active_update_tx() == {}  # normal owner repair is available
    assert workers.repo_writer_admission_closed() == ""
    assert worker_chat_lane.owner_conversation_admitted(1) is True


def test_missing_stash_list_entry_uses_pinned_object_and_missing_object_stays_incomplete(tmp_path, monkeypatch):
    repo, tx = _fixture(tmp_path, monkeypatch, "boot_preapply")
    assert _git(repo, "stash", "drop", "stash@{0}").returncode == 0
    result = update_merge.finalize_managed_update_on_boot()
    assert result["stash_restore_status"] == "restored"
    assert (repo / "a.txt").read_text(encoding="utf-8") == "owner work\n"
    assert _git(repo, "rev-parse", "rescue-local-" + tx["stash_sha"][:12]).stdout.strip() == tx["stash_sha"]
    update_merge.write_update_tx({**tx, "stash_sha": "f" * 40})
    missing = update_merge.finalize_managed_update_on_boot()
    assert missing["reason"] == "stash_recovery_incomplete"
    assert update_merge.active_update_tx()
    assert (repo / "a.txt").read_text(encoding="utf-8") == "owner work\n"


def test_pin_failed_gateway_unwind_still_returns_local_work(tmp_path, monkeypatch):
    repo, branch = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, branch)
    pre = _git(repo, "rev-parse", "HEAD").stdout.strip()
    (repo / "a.txt").write_text("owner work\n", encoding="utf-8")
    (repo / "scratch.txt").write_text("owner scratch\n", encoding="utf-8")
    real_capture, failed_pins = git_ops.git_capture, []

    def fail_pin(cmd):
        if cmd[:3] == ["git", "branch", "-f"]:
            failed_pins.append(cmd)
            return 1, "", "ref write denied"
        return real_capture(cmd)

    monkeypatch.setattr(git_ops, "git_capture", fail_pin)
    monkeypatch.setattr(control, "_respawn_workers_after_failed_update", lambda: None)
    tx, response = control._stash_local_work_fenced(
        branch=branch, base_sha=pre, target_sha=pre, plan={},
    )
    body = json.loads(response.body)
    assert tx is None and response.status_code == 409 and "pin" in body["error"]
    assert "local changes restored" in body["stash_note"]
    assert (repo / "a.txt").read_text(encoding="utf-8") == "owner work\n"
    assert (repo / "scratch.txt").read_text(encoding="utf-8") == "owner scratch\n"
    assert len(failed_pins) == 1  # restore did not impose another ref-write gate
    sha = _git(repo, "stash", "list", "--format=%H").stdout.strip()
    assert sha and _git(repo, "rev-parse", "--verify", "rescue-local-" + sha[:12]).returncode != 0
    assert not update_merge.active_update_tx()


def test_interrupted_restore_preserves_exact_stash_without_repin(tmp_path, monkeypatch):
    repo, tx = _fixture(tmp_path, monkeypatch, "boot_preapply")
    assert _git(repo, "branch", "-D", "rescue-local-" + tx["stash_sha"][:12]).returncode == 0
    tx["stash_restore"] = {"status": "applying", "stash_sha": tx["stash_sha"]}
    update_merge.write_update_tx(tx)
    (repo / "late.txt").write_text("later work\n", encoding="utf-8")
    monkeypatch.setattr(update_merge, "create_rescue_local_ref", lambda *_a: pytest.fail("restore tried to repin"))
    result = update_merge.finalize_managed_update_on_boot()
    assert result["stash_restore_status"] == "preserved" and "unconfirmed" in result["stash_note"]
    assert "git stash apply " + tx["stash_sha"] in result["stash_note"]
    assert "rescue-local-" not in result["stash_note"]
    # RVD4 15: an interrupted apply's notice asks a look at the current files before its exact command.
    notice = update_merge.boot_outcome_notice(result)["progress_meta"]["notice"]
    assert (notice["step"], notice["instruction"]) == ("inspect_then_restore_kept_changes", "git stash apply " + tx["stash_sha"])
    assert (repo / "late.txt").read_text(encoding="utf-8") == "later work\n"
    assert tx["stash_sha"] in _git(repo, "stash", "list", "--format=%H").stdout
    assert not update_merge.active_update_tx()


def test_event_append_failure_retries_only_disclosure(tmp_path, monkeypatch):
    repo, tx = _fixture(tmp_path, monkeypatch, "boot_preapply")
    real_log = update_merge._log_supervisor
    monkeypatch.setattr(update_merge, "_log_supervisor", lambda row: False)
    failed = update_merge.finalize_managed_update_on_boot()
    assert failed["reason"] == "stash_recovery_incomplete"
    assert update_merge.read_update_tx()["stash_restored"] is True
    (repo / "a.txt").write_text("later edits\n", encoding="utf-8")
    monkeypatch.setattr(update_merge, "_log_supervisor", real_log)
    monkeypatch.setattr(git_ops, "git_capture", lambda cmd: pytest.fail(f"disclosure replay ran Git: {cmd}"))
    resumed = update_merge.finalize_managed_update_on_boot()
    assert resumed["stash_restore_status"] == "restored"
    assert (repo / "a.txt").read_text(encoding="utf-8") == "later edits\n"
    assert not update_merge.active_update_tx()


def test_secondary_completion_event_failure_keeps_the_deliverable_note(tmp_path, monkeypatch):
    repo, tx = _fixture(tmp_path, monkeypatch, "boot_preapply")
    real_append = update_merge.append_jsonl

    def append(path, row, **kwargs):
        if row["type"] == "managed_update_stash_recovered_on_boot":
            raise OSError("secondary event failure")
        return real_append(path, row, **kwargs)

    monkeypatch.setattr(update_merge, "append_jsonl", append)
    result = update_merge.finalize_managed_update_on_boot()
    assert result["stash_restore_status"] == "restored"
    assert "update stash was retained" in result["stash_note"]
    assert not update_merge.active_update_tx()
    assert (repo / "a.txt").read_text(encoding="utf-8") == "owner work\n"
    assert any(row["type"] == "managed_update_stash_restored" for row in _events(tmp_path))


@pytest.mark.parametrize("census", [[], None])
def test_failed_apply_without_census_does_not_invent_conflict_names(tmp_path, monkeypatch, census):
    repo, tx = _fixture(tmp_path, monkeypatch, "boot_preapply")
    real_capture = git_ops.git_capture
    monkeypatch.setattr(update_candidate, "live_unmerged_paths", lambda: census)

    def fail_apply(cmd):
        return (1, "apply output", "apply failure") if cmd[:3] == ["git", "stash", "apply"] else real_capture(cmd)

    monkeypatch.setattr(git_ops, "git_capture", fail_apply)
    result = update_merge.finalize_managed_update_on_boot()
    assert result["stash_restore_status"] == "preserved"
    assert "apply output" in result["stash_note"] and "apply failure" in result["stash_note"]
    assert ("inventory could not be read" if census is None else "without tracked conflicts") in result["stash_note"]
    event = next(row for row in _events(tmp_path) if row["type"] == "managed_update_stash_restore_failed")
    assert event["conflict_paths"] == census


def test_gateway_exception_after_restore_does_not_enter_destructive_rollback(tmp_path, monkeypatch):
    repo, tx = _fixture(tmp_path, monkeypatch, "gateway_unwind")
    real_active = update_merge.active_update_tx
    first_check = [True]

    def active():
        if first_check:
            first_check.pop()
            return {}
        return real_active()

    monkeypatch.setattr(update_merge, "active_update_tx", active)
    monkeypatch.setattr(update_merge, "clear_update_tx", lambda: False)
    monkeypatch.setattr(control, "_quiesce_repo_writers", lambda reason: [])
    monkeypatch.setattr(control, "_stash_local_work_fenced", lambda **kw: (tx, None))
    monkeypatch.setattr(control, "_rollback_fenced_update", lambda *a, **kw: pytest.fail("destructive generic rollback"))
    plan = {"available": True, "kind": "clean", "base_sha": tx["pre_update_sha"],
            "target_sha": tx["target_sha"]}

    def plan_then_fail(**kwargs):
        if kwargs.get("build"):
            control._unwind_stashed_update(tx, "exception_test")
            raise RuntimeError("response delivery failed")
        return plan

    monkeypatch.setattr(update_merge, "plan_managed_update_merge", plan_then_fail)
    response = control._apply_smart_update_fenced(
        object(), expected_base_sha=tx["pre_update_sha"], expected_target_sha=tx["target_sha"],
    )
    body = json.loads(response.body)
    assert response.status_code == 500 and body["reason"] == "stash_recovery_incomplete"
    assert "stash" in body["stash_note"] and body["restart_required"] is True
    assert (repo / "a.txt").read_text(encoding="utf-8") == "owner work\n"
    assert real_active()["stash_restored"] is True


@pytest.mark.parametrize("ok", [True, False])
def test_gateway_rollback_disclosure_uses_the_actual_stash_note_consumer(monkeypatch, ok):
    note = "rolled back to abc; conflicting paths: draft.txt; recover with git stash apply def"
    monkeypatch.setattr(update_merge, "rollback_managed_update", lambda reason: (ok, note))
    monkeypatch.setattr(update_merge, "active_update_tx", lambda: {})
    monkeypatch.setattr(update_merge, "mark_update_tx_gate_blocked", lambda *a: None)
    monkeypatch.setattr(control, "_respawn_workers_after_failed_update", lambda: None)
    response = control._rollback_fenced_update("test", "smoke failed")
    body = json.loads(response.body)
    assert body["rolled_back"] is ok
    assert body["stash_note"] == note == body["rollback"]


@pytest.mark.parametrize("strategy,ok,ready,deferred", [
    ("replace", True, True, False), ("replace", True, False, False),
    ("replace", True, True, True), ("replace", False, True, False), ("normal", True, True, False),
])
def test_only_verified_replace_rollback_reopens_history(tmp_path, monkeypatch, strategy, ok, ready, deferred):
    from ouroboros import store_switch
    from ouroboros.gateway import history_reader

    reader = history_reader.HistoryReader()
    root = tmp_path.resolve()
    reader.bind(root)
    monkeypatch.setattr(history_reader, "reader", reader)
    handoff = store_switch.HistoryHandoff()
    assert handoff.prepare(root) == ""
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(store_switch.store, "store_ready", lambda _root: ready)
    monkeypatch.setattr(store_switch.store, "forget_handoffs", lambda: None)
    if deferred:
        intent = tmp_path / store_switch.INTENT_REL
        intent.parent.mkdir(parents=True, exist_ok=True)
        intent.write_text("{}")
    monkeypatch.setattr(update_merge, "rollback_managed_update", lambda reason: (ok, "fixture"))
    monkeypatch.setattr(update_merge, "active_update_tx", lambda: {"strategy": strategy})
    monkeypatch.setattr(update_merge, "write_update_tx", lambda _tx: None)
    monkeypatch.setattr(update_merge, "mark_update_tx_gate_blocked", lambda *a: None)
    monkeypatch.setattr(control, "_respawn_workers_after_failed_update", lambda: None)
    owned = handoff if strategy == "replace" else None
    assert control._rollback_fenced_update("test", "smoke failed", handoff=owned).status_code == (409 if ok else 500)
    if owned and ok and ready and not deferred:
        assert reader._server_read(root, lambda: "history") == "history"
    else:
        with pytest.raises(history_reader.ReaderSwitching):
            reader._server_read(root, lambda: pytest.fail("the reader still owes its fence"))
    assert reader._stopped and reader._thread is None  # use fallback; do not launch again in the same generation


@pytest.mark.parametrize(("door", "proven", "pending"), [
    ("restart_recovery", True, False), ("restart_recovery", False, False),
    ("restart_recovery", True, True), ("boot_smoke", True, False), ("boot_smoke", False, False),
    ("boot_smoke_raised", True, False), ("boot_smoke_raised", False, False),
])
def test_continuing_checkout_door_restores_history_only_on_proven_refusal(tmp_path, monkeypatch, door, proven, pending):
    import asyncio
    from types import SimpleNamespace

    from ouroboros import store, store_switch
    from ouroboros.gateway import history_reader
    from ouroboros.gateway.history import make_chat_history_endpoint
    from supervisor import git_ops_reset
    from tests._dialogue import confirm_first_use, import_all

    repo, tx = _fixture(tmp_path, monkeypatch, "boot_finalize")
    root = tmp_path / "data"
    confirm_first_use(root)
    import_all(root)
    monkeypatch.setattr(git_ops, "current_drive_root", lambda: root)
    monkeypatch.setattr(git_ops, "BRANCH_STABLE", tx["pre_update_branch"])
    monkeypatch.setattr(store_switch, "switch_needs", lambda *_: {})
    monkeypatch.setattr(store_switch, "lacks_wake_chain_reader", lambda *_: False)
    reader = history_reader.HistoryReader()
    reader.bind(root)
    monkeypatch.setattr(history_reader, "reader", reader)
    get = make_chat_history_endpoint(root)
    assert asyncio.run(get(SimpleNamespace(query_params={}))).status_code == 200
    head = _git(repo, "rev-parse", "HEAD").stdout
    marker = root / store_switch.INTENT_REL

    def refuse_tree(*_a, **_kw):
        with pytest.raises(history_reader.ReaderSwitching):
            reader._server_read(root.resolve(), lambda: pytest.fail("Git's operation owns the fence"))
        if pending:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text("{}", encoding="utf-8")
        exc = git_ops_reset.IndexLockRefusal(128, ["git", "checkout"], stderr="fixture index.lock busy")
        exc.before_tree_effects = proven
        raise exc

    def clear_launcher():
        with pytest.raises(history_reader.ReaderSwitching):
            reader._server_read(root.resolve(), lambda: pytest.fail("Git's operation owns the fence"))
        if door == "boot_smoke_raised":
            raise OSError("fixture launcher marker unavailable")
        return False

    if door == "restart_recovery":
        monkeypatch.setattr(git_ops, "checkout_and_reset", refuse_tree)
        ok, note = git_ops_reset._recovery_checkout("fixture", store_switch.HistoryHandoff())
        assert "fixture index.lock busy" in note
    else:
        if not proven:  # Even an early refusal of the new call cannot prove an older attempt did nothing.
            update_merge.write_update_tx({**tx, "phase": "rolling_back"})
        monkeypatch.setattr(git_ops, "_clear_update_intent", clear_launcher)
        ok, note, shape = update_merge._boot_smoke_rollback(tx, "fixture")
        assert shape == {}
        assert ("fixture launcher marker unavailable" if door.endswith("raised") else "could not clear update intent") in note
    assert ok is False and reader._stopped and reader._thread is None
    assert not pending or marker.exists()
    assert _git(repo, "rev-parse", "HEAD").stdout == head
    try:
        response = asyncio.run(get(SimpleNamespace(query_params={})))
        assert response.status_code == (200 if proven and not pending else 503)
    finally:
        store.forget_handoffs()  # this test process serves only disposable isolated roots


@pytest.mark.parametrize("restore_status", [None, "applying", "preserved"])
def test_restart_keeps_ordinary_boot_smoke_but_never_resets_pending_restore(tmp_path, monkeypatch, restore_status):
    from ouroboros.server_restart import _safe_restart_serialized

    repo, tx = _fixture(tmp_path, monkeypatch)
    if restore_status:
        # Both the uncertain window and a recorded restore awaiting event/tx
        # cleanup may hold returned work. The current reader must refuse too.
        tx["stash_restore"] = {"status": restore_status, "stash_sha": tx["stash_sha"]}
        update_merge.write_update_tx(tx)
        assert _git(repo, "stash", "apply", tx["stash_sha"]).returncode == 0
        (repo / "a.txt").write_text("returned work plus later edits\n", encoding="utf-8")
    before = (repo / "a.txt").read_bytes()
    calls = []

    def destructive_restart(**kwargs):
        calls.append(kwargs)
        assert _git(repo, "reset", "--hard", "HEAD").returncode == 0
        assert _git(repo, "clean", "-fd").returncode == 0
        return True, "restarted"

    ok, message = _safe_restart_serialized(
        destructive_restart, reason="owner_restart", unsynced_policy="rescue_and_reset",
    )
    if restore_status:
        assert ok is False and not calls
        assert "Quit and reopen" in message and "server process" in message
        assert (repo / "a.txt").read_bytes() == before
    else:
        assert ok is True and calls == [{"reason": "owner_restart", "unsynced_policy": "rescue_and_reset"}]


def _checkout_state(tmp_path, monkeypatch, tx):
    from supervisor import state

    data = tmp_path / "data"
    for name, path in {"DRIVE_ROOT": data, "STATE_PATH": data / "state/state.json",
                       "STATE_LAST_GOOD_PATH": data / "state/state.last_good.json",
                       "STATE_LOCK_PATH": data / "locks/state.lock"}.items():
        monkeypatch.setattr(state, name, path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    assert state.init_state().quality == "current"
    state.update_state(lambda row: row.update(current_sha=tx["target_sha"],
                                             current_branch=tx["pre_update_branch"], evolution_cycle=17))
    return state


def _boot_chain(tmp_path, monkeypatch, *, fixture=None):
    """Real Git/bootstrap/finalizer with process exit, feeds and dependencies inert."""
    import server
    from ouroboros import update_letter
    from supervisor import evolution_lifecycle

    repo, tx = fixture or _fixture(tmp_path, monkeypatch, "rollback")
    (repo / ".git" / git_ops.MANAGED_REPO_META_NAME).write_text(json.dumps({
        "managed_local_branch": tx["pre_update_branch"], "managed_local_stable_branch": "stable",
    }), encoding="utf-8")
    state = _checkout_state(tmp_path, monkeypatch, tx)
    restarts = []
    monkeypatch.setattr(server, "REPO_DIR", repo)
    monkeypatch.setattr(server, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(server, "_runtime_branch_defaults", lambda: (tx["pre_update_branch"], "stable"))
    monkeypatch.setattr(server, "setup_remote_if_configured", lambda *_a: None)
    monkeypatch.setattr(server, "_launcher_managed_repo_matches", lambda: True)
    monkeypatch.setattr(server, "_has_active_evolution_transaction", lambda: False)
    monkeypatch.setattr(server, "_wait_for_supervisor_update_finalize", lambda: True)
    monkeypatch.setattr(server, "_request_restart_exit", lambda: restarts.append(True))
    monkeypatch.setattr(server, "broadcast_ws_sync", lambda *_a: None)
    monkeypatch.setattr(git_ops, "init", lambda **_kw: None)  # roots already pinned
    monkeypatch.setattr(git_ops, "_has_remote", lambda *_a: False)
    monkeypatch.setattr(git_ops, "sync_runtime_dependencies", lambda **_kw: (True, "fixture"))
    monkeypatch.setattr(git_ops, "import_test", lambda: {"ok": True})
    monkeypatch.setattr(git_ops, "compute_managed_update_status", lambda **_kw: {"available": False})
    monkeypatch.setattr(update_letter, "refresh_after_check", lambda *_a: None)
    monkeypatch.setattr(update_letter, "runtime_status", lambda value: value)
    monkeypatch.setattr(evolution_lifecycle, "disable_evolution_projection", lambda: None)
    monkeypatch.setattr(evolution_lifecycle, "pause_evolution_campaign", lambda *_a: None)
    monkeypatch.setenv("OUROBOROS_MANAGED_BY_LAUNCHER", "1")
    monkeypatch.delenv("OUROBOROS_DISABLE_MANAGED_UPDATES", raising=False)
    return server, repo, tx, state, restarts


def test_boot_rollback_restored_work_survives_its_required_restart(tmp_path, monkeypatch):
    from supervisor import worker_pool_lifecycle, workers

    server, repo, tx, state, restarts = _boot_chain(tmp_path, monkeypatch)
    assert state.load_state()["current_sha"] == tx["target_sha"]
    server._boot_managed_update_tasks()
    assert restarts == [True]
    assert (repo / "a.txt").read_text(encoding="utf-8") == "owner work\n"
    assert (repo / "scratch.txt").read_text(encoding="utf-8") == "owner scratch\n"
    handoff = update_merge.read_update_tx()
    assert handoff["phase"] == update_merge.MARKER_CLEANUP_RETRY_PHASE
    assert handoff["gate_blocked_reason"] == "rollback_restart_pending"
    assert handoff["_schema_version"] == 1 and handoff["stash_restored"] is True
    assert "stash_restore" not in handoff and handoff["stash_sha"] == tx["stash_sha"]

    # The new process first bootstraps, THEN finishes the handoff. A missing
    # marker here used to let actual managed bootstrap reset/clean both files.
    (repo / "a.txt").write_text("owner work plus later edit\n", encoding="utf-8")
    bootstrap_ok, _ = server._bootstrap_supervisor_repo({})
    assert bootstrap_ok is False  # the existing phase gate skips checkout/reset
    server._boot_managed_update_tasks()
    assert restarts == [True] and not update_merge.active_update_tx()
    assert (repo / "a.txt").read_text(encoding="utf-8") == "owner work plus later edit\n"
    assert (repo / "scratch.txt").read_text(encoding="utf-8") == "owner scratch\n"
    assert tx["stash_sha"] in _git(repo, "stash", "list", "--format=%H").stdout
    saved = json.loads(state.STATE_PATH.read_text(encoding="utf-8"))
    assert saved["current_sha"] == tx["pre_update_sha"] and saved["current_branch"] == tx["pre_update_branch"]
    assert saved["evolution_cycle"] == 17
    monkeypatch.setattr(workers, "REPO_DIR", repo)
    assert worker_pool_lifecycle._worker_sha_relation(saved["current_sha"], tx["pre_update_sha"])["relation"] == "equal"

    # After the pending handoff closes, unrelated later manual Restart keeps
    # its established reset policy. This fix grants no permanent dirty bypass.
    assert server._bootstrap_supervisor_repo({})[0] is True
    assert (repo / "a.txt").read_text(encoding="utf-8") == "base\n"
    assert not (repo / "scratch.txt").exists()


def test_assisted_boot_with_pre_update_head_reexecs_once_after_rollback(tmp_path, monkeypatch):
    from ouroboros import server_process
    from tests.test_update_merge_assisted import _materialized_conflict_tx

    repo, _branch, plan, tx = _materialized_conflict_tx(tmp_path, monkeypatch)
    _stub_worker_gates(monkeypatch)
    tx["resolution_attempts"] = 4
    update_merge.write_update_tx(tx)
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == plan["base_sha"]
    assert update_merge._merge_head_sha() == plan["target_sha"]
    assert _git(repo, "status", "--porcelain").stdout.strip()
    assert (repo / "a.txt").read_text(encoding="utf-8") != "base\n"
    monkeypatch.setattr(server_process, "_source_baseline", plan["base_sha"])
    server, repo, tx, _state, restarts = _boot_chain(tmp_path, monkeypatch, fixture=(repo, tx))
    server._boot_managed_update_tasks()
    assert restarts == [True] and update_merge.active_update_tx()
    assert (repo / "a.txt").read_text(encoding="utf-8") == "base\n"
    assert update_merge._merge_head_sha() == ""
    assert server._bootstrap_supervisor_repo({})[0] is False
    server._boot_managed_update_tasks()
    assert restarts == [True] and not update_merge.active_update_tx()


def test_failed_rollback_does_not_stamp_an_unreached_checkout(tmp_path, monkeypatch):
    repo, tx = _fixture(tmp_path, monkeypatch, "rollback")
    state = _checkout_state(tmp_path, monkeypatch, tx)
    before = state.STATE_PATH.read_bytes()
    real_capture = git_ops.git_capture

    def fail_checkout(cmd):
        return (1, "", "checkout denied") if cmd[:3] == ["git", "checkout", "-B"] else real_capture(cmd)

    monkeypatch.setattr(git_ops, "git_capture", fail_checkout)
    assert update_merge.rollback_managed_update("checkout-failure")[0] is False
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == tx["target_sha"]
    assert state.STATE_PATH.read_bytes() == before


def test_unavailable_state_is_disclosed_without_blocking_verified_rollback(tmp_path, monkeypatch, caplog):
    from supervisor.state import StateUnavailable

    repo, tx = _fixture(tmp_path, monkeypatch, "rollback")
    state = _checkout_state(tmp_path, monkeypatch, tx)
    before = state.STATE_PATH.read_bytes()

    def unavailable(_mutate):
        raise StateUnavailable("lock_timeout", "injected")

    monkeypatch.setattr(git_ops, "update_state", unavailable)
    ok, _note = update_merge.rollback_managed_update("state-unavailable", reopen_writer_admission=False)
    assert ok is True and "Checkout facts not recorded in state" in caplog.text
    assert state.STATE_PATH.read_bytes() == before
    assert (repo / "a.txt").read_text(encoding="utf-8") == "owner work\n"
    assert update_merge.read_update_tx()["gate_blocked_reason"] == "rollback_restart_pending"


@pytest.mark.parametrize("fail_stage", ["event", "handoff"])
def test_rollback_does_not_release_custody_before_handoff_is_durable(tmp_path, monkeypatch, fail_stage):
    repo, tx = _fixture(tmp_path, monkeypatch, "rollback")
    real_log, real_write = update_merge._log_supervisor, update_merge.write_update_tx

    def log(row):
        return False if row["type"] == "managed_update_rolled_back" else real_log(row)

    def write(payload):
        if payload.get("gate_blocked_reason") == "rollback_restart_pending":
            raise OSError("handoff write failed")
        real_write(payload)

    monkeypatch.setattr(update_merge, "_log_supervisor", log if fail_stage == "event" else real_log)
    monkeypatch.setattr(update_merge, "write_update_tx", write if fail_stage == "handoff" else real_write)
    ok, message = update_merge.rollback_managed_update("test", reopen_writer_admission=False)
    assert ok is False and "could not be saved" in message
    saved = update_merge.read_update_tx()
    assert saved["_schema_version"] == 2 and saved["stash_restored"] is True
    assert saved["phase"] == "rolling_back"
    (repo / "a.txt").write_text("later work\n", encoding="utf-8")
    monkeypatch.setattr(update_merge, "_log_supervisor", real_log)
    monkeypatch.setattr(update_merge, "write_update_tx", real_write)
    assert update_merge.rollback_managed_update("retry", reopen_writer_admission=False)[0] is True
    assert update_merge.read_update_tx()["_schema_version"] == 1
    assert (repo / "a.txt").read_text(encoding="utf-8") == "later work\n"


def test_completed_preservation_handoff_never_claims_a_successful_apply(tmp_path, monkeypatch):
    repo, tx = _fixture(tmp_path, monkeypatch, "rollback")
    real_capture = git_ops.git_capture

    def fail_apply(cmd):
        return (1, "", "apply failed") if cmd[:3] == ["git", "stash", "apply"] else real_capture(cmd)

    monkeypatch.setattr(git_ops, "git_capture", fail_apply)
    ok, message = update_merge.rollback_managed_update("test", reopen_writer_admission=False)
    assert ok is True and "apply failed" in message
    handoff = update_merge.read_update_tx()
    assert handoff["phase"] == update_merge.MARKER_CLEANUP_RETRY_PHASE
    assert handoff["_schema_version"] == 1 and not handoff.get("stash_restored")
    monkeypatch.setattr(git_ops, "git_capture", lambda cmd: pytest.fail(f"handoff replay mutated Git: {cmd}"))
    result = update_merge.finalize_managed_update_on_boot()
    assert "apply failed" in result["stash_note"] and not result.get("rolled_back")
    assert not update_merge.active_update_tx()
    assert (repo / "a.txt").read_text(encoding="utf-8") == "base\n"


# --------------------------------------------------------------------------- #
# #4070 item 1: what a rollback's restore did reaches the owner's paired Telegram chat. The real boot chain over real
# Git, the real bus and the real Telegram outbound handler; only the Bot API wire records instead of sending.
# --------------------------------------------------------------------------- #
ROLLED_BACK_KEPT = "The last update was rolled back; Git kept your local changes aside, so they are not lost."
ROLLED_BACK_RETURNED = "The last update was rolled back, and your local changes were put back."
ROLLED_BACK_UNCONFIRMED = ("The last update was rolled back; whether your local changes were put back is not "
                           "confirmed, so check the current files.")


@pytest.fixture
def phone(tmp_path, monkeypatch):
    return telegram_phone(tmp_path, monkeypatch)


@pytest.fixture
def paired_chat(tmp_path, monkeypatch, phone):
    """``paired_chat(consumer, logs)``: the boot chain over real Git for ``_fixture``'s transaction, its owner paired
    with Telegram chat 42; ``chat.mirror(mode, chat)`` sets the bridge's mirror mode and its paired chat."""
    plugin = phone.plugin
    plugin.telegram_i18n.configure(phone.data)

    def mirror(mode, chat="42"):  # chat "": a bridge nobody paired, which answers only Telegram's own conversations
        monkeypatch.setattr(plugin, "_load_settings",
                            lambda _api: {"TELEGRAM_CHAT_ID": chat, "TELEGRAM_MIRROR_MODE": mode})

    def pair(consumer="rollback", logs=()):
        server, repo, tx, state, restarts = _boot_chain(tmp_path, monkeypatch,
                                                         fixture=_fixture(tmp_path, monkeypatch, consumer, logs))
        state.update_state(lambda row: row.update(owner_chat_id=42))
        mirror("all")
        return SimpleNamespace(server=server, repo=repo, tx=tx, restarts=restarts, phone=phone, mirror=mirror)

    try:
        yield pair
    finally:
        plugin.telegram_i18n.configure(None)


def _refuse_stash_apply(monkeypatch):
    """Git refuses the restore's one `git stash apply`; every other command, the cleanup after it included, is real."""
    real_capture = git_ops.git_capture
    monkeypatch.setattr(git_ops, "git_capture", lambda cmd: (
        (1, "", "error: could not restore untracked files from stash") if cmd[:3] == ["git", "stash", "apply"]
        else real_capture(cmd)))


def _next_start(chat):
    """The restored generation: the managed bootstrap, which the rollback's handoff keeps off the files, then boot."""
    assert chat.server._bootstrap_supervisor_repo({})[0] is False
    chat.server._boot_managed_update_tasks()


def _texts(chat):
    return [sent["text"] for sent in chat.phone.sent()]


def _offers_the_stash(text, sha):
    """An offer to put the kept stash back: its exact command, or the note's step towards it. The name of a Git
    operation that failed (``git stash apply failed``) is evidence, not an offer."""
    return f"git stash apply {sha}" in text or "recovering with" in text


@pytest.mark.parametrize("handoff", ["typed", "untyped"])
def test_a_rollback_whose_stash_git_kept_sends_its_command_on_both_sides_of_its_restart(
        paired_chat, monkeypatch, record_property, handoff):
    """#4070: the exact command joins the ordinary rollback row. A boot rollback whose restore Git verifiably kept aside
    sends that row's line, its step and, after a blank line, the command, plain, from the process that rolled back and,
    when the restored generation is this release (a later update rolling back to it), again from that generation
    clearing the handoff. The handoff records the typed outcome and the SHA, never a ready command; its text, which an
    older restored release shows as it is (7.6-7.11 as the message itself, 7.12 and later as its details), names the
    kept stash and what Git reported, without the command. A handoff without the typed outcome (``untyped``, as an
    older writer leaves it) is read without inferring one."""
    from ouroboros.host_notice import STEPS

    chat = paired_chat()
    repo, tx = chat.repo, chat.tx
    command = f"git stash apply {tx['stash_sha']}"
    said = f"{ROLLED_BACK_KEPT} {STEPS['restore_kept_changes']}\n\n{command}"
    _refuse_stash_apply(monkeypatch)

    chat.server._boot_managed_update_tasks()
    assert chat.restarts == [True] and chat.phone.sent() == [{"chat_id": "42", "text": said}]
    written = update_merge.read_update_tx()
    assert (written["phase"], written["_schema_version"]) == (update_merge.MARKER_CLEANUP_RETRY_PHASE, 1)
    assert (written["stash_restore_status"], written["stash_sha"]) == ("preserved", tx["stash_sha"])
    assert not {"stash_command", "stash_restore"} & set(written)
    detail = written["gate_blocked_detail"]  # what a restored release shows from the handoff, as it is
    assert tx["stash_sha"][:12] in detail and "could not restore untracked files" in detail
    assert not _offers_the_stash(detail, tx["stash_sha"])
    if handoff == "untyped":
        update_merge.write_update_tx({key: value for key, value in written.items() if key != "stash_restore_status"})
    _next_start(chat)
    record_property("telegram_texts", _texts(chat))
    assert chat.restarts == [True] and not update_merge.active_update_tx()
    assert _texts(chat) == [said, "The last update was rolled back." if handoff == "untyped" else said]
    assert (repo / "a.txt").read_text(encoding="utf-8") == "base\n"  # nothing applied it: the owner decides
    assert tx["stash_sha"] in _git(repo, "stash", "list", "--format=%H").stdout  # an update stash is never dropped


@pytest.mark.parametrize("writer", ["this", "older", "cut_cleanup"])
def test_a_restore_cut_between_its_apply_and_its_record_offers_no_command_on_either_row(
        paired_chat, tmp_path, monkeypatch, record_property, writer):
    """No offer to apply the stash unless its preservation is confirmed (#4070). The rollback's real `git stash apply`
    put the files back and the process died before writing that result, so the start that finishes the rollback can
    only call the outcome unconfirmed: neither its row nor the restored generation's offers the stash again, in the
    phrase, the instruction or the details, and the handoff's text (an older restored release shows it in its row:
    7.6-7.11 as the message itself, 7.12 and later as its details) names the kept stash without a command. ``older``:
    a start of an older release already recorded that cut restore as ``preserved`` with ``evidence.interrupted``, its
    untyped note offering the command; this release, finishing the rollback, words it the same way, Git's facts kept.
    ``cut_cleanup``: the cut came after a failed apply's record written before its cleanup, whose note (as earlier
    releases word it) offers the command; no record this start saves on its way offers it either.
    Here this release finishes that rollback (as when a later update rolls back to it); one cut while rolling back to
    an older release is finished by that release's own code, in its own words."""
    chat = paired_chat()
    repo, tx = chat.repo, chat.tx
    sha = tx["stash_sha"]
    real_capture = git_ops.git_capture

    def die_after_the_apply(cmd):
        result = real_capture(cmd)
        if cmd[:3] == ["git", "stash", "apply"]:
            assert result[0] == 0
            raise Crash()
        return result

    monkeypatch.setattr(git_ops, "git_capture", die_after_the_apply)
    with pytest.raises(Crash):
        chat.server._boot_managed_update_tasks()
    monkeypatch.setattr(git_ops, "git_capture", real_capture)
    assert update_merge.read_update_tx()["stash_restore"]["status"] == "applying"
    assert (repo / "a.txt").read_text(encoding="utf-8") == "owner work\n" and chat.phone.sent() == []
    if writer == "older":  # its record, as 7.6-7.13.1 write it, before a failure kept that start from its handoff
        cut = update_merge.read_update_tx()
        older = ("the automatic restore was interrupted; its result is unconfirmed and current files were left unchanged; "
                 f"the original local changes remain in stash {sha[:12]} and current files should be inspected before "
                 f"recovering with `git stash apply {sha}`")
        cut["stash_restore"] = {"context": "rollback_resume", "stash_sha": sha, "status": "preserved", "note": older,
                                "evidence": {"interrupted": cut["stash_restore"]}}
        update_merge.write_update_tx(cut)
    if writer == "cut_cleanup":
        cut = update_merge.read_update_tx()
        cut["stash_restore"] = {"context": "rollback", "stash_sha": sha, "status": "cleanup_pending", "apply_returncode": 1,
                                "note": "git stash apply failed without tracked conflicts (untracked collisions are not in "
                                        f"that inventory); the original local changes remain in stash {sha[:12]} and current "
                                        f"files should be inspected before recovering with `git stash apply {sha}`"}
        update_merge.write_update_tx(cut)

    chat.server._bootstrap_supervisor_repo({})  # the next process: the transaction keeps its files where they are
    assert (repo / "a.txt").read_text(encoding="utf-8") == "owner work\n"
    written, records = update_merge.write_update_tx, []
    with monkeypatch.context() as finishing:
        finishing.setattr(update_merge, "write_update_tx", lambda payload: (
            records.append(dict(payload.get("stash_restore") or {})), written(payload)))
        chat.server._boot_managed_update_tasks()
    assert not any(_offers_the_stash(item.get("note", ""), sha) for item in records)
    assert chat.restarts == [True] and _texts(chat) == [ROLLED_BACK_UNCONFIRMED]
    handoff = update_merge.read_update_tx()
    assert handoff["stash_restore_status"] == "unconfirmed"
    assert "unconfirmed" in handoff["gate_blocked_detail"] and tx["stash_sha"][:12] in handoff["gate_blocked_detail"]
    assert not _offers_the_stash(handoff["gate_blocked_detail"], tx["stash_sha"])
    [restore] = [row for row in _events(tmp_path) if row["type"] == "managed_update_stash_restore_failed"]
    assert restore["interrupted"]["status"] == ("cleanup_pending" if writer == "cut_cleanup" else "applying")
    assert restore["stash_note"] == handoff["gate_blocked_detail"]  # the restore's own words, as the handoff carries them
    _next_start(chat)
    record_property("telegram_texts", _texts(chat))
    assert _texts(chat) == [ROLLED_BACK_UNCONFIRMED, ROLLED_BACK_UNCONFIRMED] and not update_merge.active_update_tx()
    notices = [row["notice"] for row in chat.phone.rows() if row.get("system_type") == "managed_update_notice"]
    assert len(notices) == 2 and not any({"step", "instruction"} & set(notice) for notice in notices)
    assert not any(_offers_the_stash(notice["details"], tx["stash_sha"]) for notice in notices)
    assert (repo / "a.txt").read_text(encoding="utf-8") == "owner work\n"
    assert (repo / "scratch.txt").read_text(encoding="utf-8") == "owner scratch\n"
    assert tx["stash_sha"] in _git(repo, "stash", "list", "--format=%H").stdout


def test_work_the_rollback_already_put_back_is_never_offered_again(paired_chat, record_property):
    """The files came back with the rollback, so neither the rolling-back process nor the restored generation sends a
    command that would apply the stash a second time; the row says the work was put back."""
    chat = paired_chat()
    repo = chat.repo

    chat.server._boot_managed_update_tasks()
    assert chat.restarts == [True] and _texts(chat) == [ROLLED_BACK_RETURNED]
    handoff = update_merge.read_update_tx()
    assert handoff["stash_restore_status"] == "restored"
    _next_start(chat)
    record_property("telegram_texts", _texts(chat))
    assert _texts(chat) == [ROLLED_BACK_RETURNED, ROLLED_BACK_RETURNED] and not update_merge.active_update_tx()
    assert (repo / "a.txt").read_text(encoding="utf-8") == "owner work\n"
    assert (repo / "scratch.txt").read_text(encoding="utf-8") == "owner scratch\n"


def _listing_cannot_say(monkeypatch, where):
    """One reader of the stash's untracked listing fails at its own entry: Git refuses the parent list or the tree list,
    or the OS refuses (EACCES, which is not absence) to look up the log the update left."""
    if where == "parents_refused":
        real_capture = git_ops.git_capture
        monkeypatch.setattr(git_ops, "git_capture", lambda cmd, **kw: (128, "", "fatal: unable to read object")
                            if cmd[:4] == ["git", "rev-list", "--no-walk", "--parents"] else real_capture(cmd, **kw))
    elif where == "tree_refused":
        real_run = git_ops._run_git_process_bounded
        monkeypatch.setattr(git_ops, "_run_git_process_bounded", lambda cmd, **kw: (128, b"", b"fatal: bad tree")
                            if cmd[:3] == ["git", "ls-tree", "-r"] else real_run(cmd, **kw))
    else:
        real_lstat = update_candidate.os.lstat

        def lstat(path, *args, **kwargs):
            if isinstance(path, bytes) and path.endswith(b"notes.ownlog"):
                raise PermissionError(13, "Permission denied", path)
            return real_lstat(path, *args, **kwargs)

        monkeypatch.setattr(update_candidate.os, "lstat", lstat)


@pytest.mark.parametrize("seen", ["returned", "kept", "parents_refused", "tree_refused", "file_denied"])
def test_a_clean_tree_after_a_failed_restore_offers_the_command_only_when_no_file_came_back(
        paired_chat, tmp_path, monkeypatch, record_property, seen):
    """#4070, Git itself: the owner's change of ``.gitignore`` (with the logs it un-ignored) is in the stash, and a log
    the update left is in its way, so ``git stash apply`` restores what it can and fails. The cleanup brings the base's
    ``.gitignore`` back, so the status reads clean whatever logs remain, and what Git ignores is never deleted. A log
    that came back (``returned``), or a list Git or the OS could not give (each at its real entry), makes the outcome
    unconfirmed: the row says to check the files, the details name the kept copy and what is back, and neither the row,
    the details, the handoff nor any record the rollback saved on its way (the one written before the cleanup included)
    offers to apply the whole stash again. With nothing back (``kept``) the stash is proven kept whole, and only its
    final record and the row carry the command."""
    from ouroboros.host_notice import STEPS

    unknown = seen not in ("returned", "kept")
    chat = paired_chat(logs=("notes.ownlog",) if seen == "kept" else ("extra.ownlog", "notes.ownlog"))
    repo, sha = chat.repo, chat.tx["stash_sha"]
    (repo / "notes.ownlog").write_text("written by the update\n", encoding="utf-8")
    written, records = update_merge.write_update_tx, []

    def record(payload):
        records.append(dict(payload.get("stash_restore") or {}))
        written(payload)

    with monkeypatch.context() as rolling_back:  # the restored generation reads with nothing refused
        if unknown:
            _listing_cannot_say(rolling_back, seen)
        rolling_back.setattr(update_merge, "write_update_tx", record)
        chat.server._boot_managed_update_tasks()

    said = ROLLED_BACK_UNCONFIRMED if seen != "kept" else (
        f"{ROLLED_BACK_KEPT} {STEPS['restore_kept_changes']}\n\ngit stash apply {sha}")
    assert chat.restarts == [True] and _texts(chat) == [said]
    assert _git(repo, "status", "--porcelain").stdout == "" and (repo / "a.txt").read_text(encoding="utf-8") == "base\n"
    assert (repo / "notes.ownlog").read_text(encoding="utf-8") == "written by the update\n"
    assert (repo / "extra.ownlog").exists() is (seen != "kept"), "what Git ignores is left as it is"
    [failed] = [row for row in _events(tmp_path) if row["type"] == "managed_update_stash_restore_failed"]
    assert failed["apply_returncode"] != 0 and failed["cleanup"]["verified_clean"] is True
    assert failed["returned"] == (None if unknown else {"returned": ["extra.ownlog"], "kept": []}[seen])
    saved = [(item["status"], _offers_the_stash(item["note"], sha)) for item in records if item.get("note")]
    assert saved == [("cleanup_pending", False), ("preserved", seen == "kept")]
    handoff = update_merge.read_update_tx()
    assert handoff["stash_restore_status"] == ("preserved" if seen == "kept" else "unconfirmed")
    assert sha[:12] in handoff["gate_blocked_detail"] and not _offers_the_stash(handoff["gate_blocked_detail"], sha)
    assert ("came back and stay in place (1): ['extra.ownlog']" in handoff["gate_blocked_detail"]) is (seen == "returned")
    assert ("could not be listed" in handoff["gate_blocked_detail"]) is unknown
    _next_start(chat)
    record_property("telegram_texts", _texts(chat))
    assert _texts(chat) == [said, said] and not update_merge.active_update_tx()
    if seen != "kept":
        notices = [row["notice"] for row in chat.phone.rows() if row.get("system_type") == "managed_update_notice"]
        assert len(notices) == 2 and not any({"step", "instruction"} & set(notice) for notice in notices)
        assert not any(_offers_the_stash(notice["details"], sha) for notice in notices)
    assert sha in _git(repo, "stash", "list", "--format=%H").stdout


def test_returned_stash_paths_keep_distinct_byte_names_in_the_journal():
    raw, literal = b"\xff.ownlog", br"\xff.ownlog"
    assert update_candidate._returned_stash_paths({literal}, {literal, raw}) == [r"\xff.ownlog"]
    labels = update_candidate._returned_stash_paths(set(), {raw, literal, "café".encode()})
    journal = json.dumps(labels, ensure_ascii=False).encode("utf-8")
    assert json.loads(journal) == [r"\\xff.ownlog", "café", r"\xff.ownlog"]


@pytest.mark.skipif(sys.platform != "linux", reason="requires a filesystem that accepts non-UTF-8 filename bytes")
def test_rollback_with_a_distinct_returned_byte_name_offers_no_stash_command(paired_chat, tmp_path):
    literal, returned = r"\xff.ownlog", os.fsdecode(b"\xff.ownlog")
    chat = paired_chat(logs=(literal, returned))
    (chat.repo / literal).write_bytes(b"already here\n")

    chat.server._boot_managed_update_tasks()

    assert (chat.repo / literal).read_bytes() == b"already here\n"
    assert (chat.repo / returned).read_bytes() == b"owner \xff.ownlog\n"
    [failed] = [row for row in _events(tmp_path) if row["type"] == "managed_update_stash_restore_failed"]
    assert failed["apply_returncode"] != 0 and failed["cleanup"]["verified_clean"] is True
    assert failed["returned"] == [r"\xff.ownlog"]
    handoff = update_merge.read_update_tx()
    assert handoff["stash_restore_status"] == "unconfirmed"
    assert not _offers_the_stash(handoff["gate_blocked_detail"], chat.tx["stash_sha"])
    assert _texts(chat) == [ROLLED_BACK_UNCONFIRMED]


@pytest.mark.parametrize("context", ["rollback", "boot_finalize"])
def test_a_stash_without_untracked_files_is_proven_whole_only_where_a_rollback_asks(tmp_path, monkeypatch, context):
    """#4070: a stash of tracked changes alone has no third parent, which Git states plainly (unlike a refusal), so a
    rollback's failed apply offers the exact command. Outside a rollback nothing depends on that list: it is not read."""
    repo, branch = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, branch)
    (repo / "a.txt").write_text("owner work\n", encoding="utf-8")
    status, sha, _error = update_merge.stash_local_changes_for_update("tracked-only")
    assert status == "ok" and sha
    _refuse_stash_apply(monkeypatch)
    refusing, asked = git_ops.git_capture, []
    monkeypatch.setattr(git_ops, "git_capture", lambda cmd, **kw: (asked.append(cmd[:2]), refusing(cmd, **kw))[1])

    result = update_candidate.restore_update_stash(sha, context)
    assert result.status == "preserved" and f"git stash apply {sha}" in result.note
    assert result.evidence.get("returned", "not read") == ([] if context == "rollback" else "not read")
    assert (["git", "rev-list"] in asked) is (context == "rollback")
    assert (repo / "a.txt").read_text(encoding="utf-8") == "base\n"


@pytest.mark.parametrize("handoff", [{}, {"stash_interrupted": True}, {"stash_sha": ""}])
def test_a_handoff_gives_the_command_only_with_its_stash_and_never_for_a_cut_restore(handoff):
    """A restart handoff yields the typed command only from its own SHA, never ``git stash apply None`` and never for a
    restore recorded as cut (#4070)."""
    sha = "a" * 40
    facts = update_candidate.recorded_notice_facts({"stash_restore_status": "preserved", "stash_sha": sha, **handoff})
    assert facts["stash_restore_status"] == "preserved"
    assert facts.get("stash_command") == (None if handoff else f"git stash apply {sha}")


@pytest.mark.parametrize("restored", ["without_notices", "with_notices"])
@pytest.mark.parametrize("mode", ["all", "telegram_only"])
def test_the_window_of_a_release_without_notices_gets_the_command_in_its_stored_words(
        paired_chat, monkeypatch, record_property, mode, restored):
    """#4070: a release before 7.12 has no notices, and its window shows a row's stored words (``text``) alone. The row
    of a rollback to such a tree is therefore stored with its line and the confirmed command as its words, whatever the
    mirror mode; the live frame, the phone (in quiet mode: nothing) and the handoff's text keep theirs. To a tree that
    has notices the stored words stay the phrase, and the command is the notice's instruction."""
    from ouroboros.host_notice import STEPS

    chat = paired_chat()
    chat.mirror(mode)
    if restored == "with_notices":  # Git's own exclude names it, so the checkout leaves it in the restored tree
        (chat.repo / ".git" / "info").mkdir(exist_ok=True)
        (chat.repo / ".git" / "info" / "exclude").write_text("ouroboros/\n", encoding="utf-8")
        (chat.repo / "ouroboros").mkdir()
        (chat.repo / "ouroboros" / "host_notice.py").write_text("", encoding="utf-8")
    _refuse_stash_apply(monkeypatch)
    command = f"git stash apply {chat.tx['stash_sha']}"
    line = f"{ROLLED_BACK_KEPT} {STEPS['restore_kept_changes']}"

    chat.server._boot_managed_update_tasks()
    [stored] = [row for row in dialogue_test.chat_rows(chat.phone.data) if row.get("type") == "managed_update_notice"]
    [frame] = [row for row in chat.phone.rows() if row.get("system_type") == "managed_update_notice"]
    record_property("stored_words", stored["text"])
    assert stored["text"] == (f"{line}\n\n{command}" if restored == "without_notices" else ROLLED_BACK_KEPT)
    assert stored["notice"]["instruction"] == command
    assert (frame["content"], frame["notice"]["line"], frame["notice"]["instruction"]) == (ROLLED_BACK_KEPT, line, command)
    assert _texts(chat) == [f"{line}\n\n{command}"] * (mode == "all")
    assert command not in update_merge.read_update_tx()["gate_blocked_detail"]


def test_a_rollback_restore_whose_cleanup_fails_offers_no_command_in_its_row_or_its_details(paired_chat, monkeypatch):
    """The rollback's `git stash apply` is refused and resetting its partial apply fails too: the restore is unfinished
    and the tree may hold part of the stash, so the row says the update did not finish, its details name the kept stash
    and Git's failures as evidence, and nothing (phrase, step, instruction or details) offers to apply the stash."""
    chat = paired_chat()
    real_capture, applied = git_ops.git_capture, []

    def capture(cmd):
        if cmd[:3] == ["git", "stash", "apply"]:
            applied.append(cmd)
            return 1, "", "error: could not restore untracked files from stash"
        if applied and cmd[:3] == ["git", "reset", "--hard"]:  # only the cleanup after that apply
            return 1, "", "fatal: index write denied"
        return real_capture(cmd)

    monkeypatch.setattr(git_ops, "git_capture", capture)
    chat.server._boot_managed_update_tasks()
    assert applied and chat.restarts == [] and _texts(chat) == ["The last update did not finish cleanly."]
    [notice] = [row["notice"] for row in chat.phone.rows() if row.get("system_type") == "managed_update_notice"]
    assert not {"step", "instruction"} & set(notice) and not _offers_the_stash(notice["details"], chat.tx["stash_sha"])
    assert "git stash apply failed" in notice["details"] and "cleanup failed at reset" in notice["details"]
    assert chat.tx["stash_sha"][:12] in notice["details"]
    assert update_merge.read_update_tx()["stash_restore"]["status"] == "incomplete"


def test_an_unfinished_restore_names_no_command_and_the_start_that_finishes_it_names_none_either(paired_chat):
    """Git's index lock holds the restore (its note says not to apply the stash by hand): the row says the update did
    not finish and gives no command. Once the lock is gone the next start returns the files, still without one."""
    chat = paired_chat()
    repo, tx = chat.repo, chat.tx
    assert _git(repo, "reset", "-q", "--hard", tx["pre_update_sha"]).returncode == 0  # the target is already there
    lock = repo / ".git" / "index.lock"
    lock.write_text("held by another Git process\n", encoding="utf-8")

    chat.server._boot_managed_update_tasks()
    assert chat.restarts == [] and _texts(chat) == ["The last update did not finish cleanly."]
    assert update_merge.read_update_tx()["phase"] == "rolling_back" and (repo / "a.txt").read_text() == "base\n"
    lock.unlink()
    chat.server._boot_managed_update_tasks()
    assert chat.restarts == [True] and (repo / "a.txt").read_text(encoding="utf-8") == "owner work\n"
    _next_start(chat)
    assert _texts(chat) == ["The last update did not finish cleanly.", ROLLED_BACK_RETURNED, ROLLED_BACK_RETURNED]


def test_a_deferred_boot_smoke_rollback_offers_nothing_before_its_switch_and_its_outcome_after_it(
        paired_chat, monkeypatch, record_property):
    """The boot-smoke door to a tree without the store or this dialogue format only records its switch, so its row says
    the rollback will happen and offers nothing: no restore has run. At the restart exit (after the bridge's loop has
    stopped, so that process sends nothing more) the seam consumes the intent and runs the door's own switching owner
    (its store export, which touches neither the stash nor the transaction, is not part of this check); a restored
    generation that reads the typed handoff then carries that rollback's outcome, a kept stash's command (here this
    release, as when a later format rolls back to it). A target with the store and this format takes the ordinary
    door instead; an older restored release's own reader decides what its row says."""
    from ouroboros import store_switch
    from ouroboros.host_notice import STEPS

    chat = paired_chat("boot_finalize")
    repo, tx = chat.repo, chat.tx
    monkeypatch.setattr(update_merge, "external_host_restart_smoke", lambda: {"ok": False, "error": "fixture refusal"})
    _refuse_stash_apply(monkeypatch)
    deferred = "The last update will be rolled back as the app restarts."

    chat.server._boot_managed_update_tasks()
    assert chat.restarts == [True] and _texts(chat) == [deferred]
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == tx["merge_commit"]  # nothing moved yet
    intent = store_switch.read_switch_intent(git_ops.DRIVE_ROOT)
    assert (intent["door"], intent["target_sha"]) == ("boot_smoke_rollback", tx["pre_update_sha"])
    (git_ops.DRIVE_ROOT / store_switch.INTENT_REL).unlink()  # consumed before the switching owner runs
    assert store_switch.switching_owner(intent["door"])(intent)[0] is True
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == tx["pre_update_sha"]
    _next_start(chat)
    record_property("telegram_texts", _texts(chat))
    command = f"git stash apply {tx['stash_sha']}"
    assert _texts(chat) == [deferred, f"{ROLLED_BACK_KEPT} {STEPS['restore_kept_changes']}\n\n{command}"]


@pytest.mark.parametrize("where", ["quiet_unbound", "quiet_bound", "unpaired_bound"])
def test_a_quiet_or_unpaired_chat_never_gets_the_kept_stashs_command(paired_chat, monkeypatch, where):
    """The quiet mode is unchanged (#4070): there, the instruction stays in the window.

    ``quiet_unbound``: with ``telegram_only`` and Main bound to no Telegram conversation, the rollback rows stay off the
    phone. Once an ordinary Telegram message bound Main to that chat (``quiet_bound``) the host's rows ride that binding
    as before, and with no paired chat (``unpaired_bound``) they go to the conversation that wrote: either way the
    phone gets the notice's phrase alone, never the step that names a command nor the command. A reply there still
    arrives, and the window keeps both rows with the command as their instruction."""
    from supervisor import message_bus

    chat = paired_chat()
    chat.mirror("telegram_only" if where.startswith("quiet") else "all", chat="" if where == "unpaired_bound" else "42")
    if where.endswith("_bound"):  # what an ordinary owner message from Telegram leaves on Main's chat
        chat.phone.bridge.activate_update_transport(
            {"chat_id": 42, "transport": {"kind": "telegram", "conversation_id": "42"}})
    _refuse_stash_apply(monkeypatch)

    chat.server._boot_managed_update_tasks()
    _next_start(chat)
    assert chat.restarts == [True]
    assert _texts(chat) == ([] if where == "quiet_unbound" else [ROLLED_BACK_KEPT] * 2)
    rows = [row for row in chat.phone.rows() if row.get("system_type") == "managed_update_notice"]
    assert [row["notice"].get("instruction") for row in rows] == [f"git stash apply {chat.tx['stash_sha']}"] * 2
    if where.endswith("_bound"):
        message_bus.send_with_budget(42, "Your answer, where you asked.")
        assert _texts(chat)[-1] == "Your answer, where you asked."


@pytest.mark.parametrize("settings", [{"TELEGRAM_CHAT_ID": "42", "TELEGRAM_MIRROR_MODE": "telegram_only"},
                                      {"TELEGRAM_CHAT_ID": "", "TELEGRAM_MIRROR_MODE": "all"}])
def test_another_notices_command_still_reaches_a_quiet_or_unpaired_chat(phone, settings):
    """#4070 narrows the rollback notice alone: another notice's instruction (here a finished update's kept stash)
    still comes under its line wherever its row goes, as before."""
    command = "git stash apply " + "a" * 40
    row = {"role": "system", "system_type": "managed_update_notice",
           "notice": {"code": "managed_update_finalized", "step": "restore_kept_changes", "instruction": command}}
    assert phone.plugin._phone_notice(settings, row) is row


def test_the_boot_restarts_after_a_rollback_only_once_the_bridge_holds_its_notice(paired_chat, monkeypatch):
    """#4070 through the real boot, the bridge's supervised sender running on the real extension loop: a rollback whose
    stash Git kept publishes its notice on the real bus to the bridge the skill's own ``register()`` subscribed, whose
    journal writes nothing before the boot waits for it (nothing reaches the internet). At the restart request the
    notice's record, still pending without a part, and its event (the line and command as the text a 7.11 bridge sends)
    are both what a new load's queue takes first, another message has gone out past it, this process has asked nothing
    of Telegram for it, and the handoff's text, which an older restored release shows as it is, names the kept stash
    without the command. The next load sends it, once. Were the boot not to wait, the restart would come before the
    journal's first write; were the sender to take it, its request would come before the restart: either fails here."""
    import asyncio
    import threading
    import time

    from ouroboros import event_bus
    from ouroboros.host_notice import STEPS
    from supervisor import message_bus

    chat = paired_chat()
    tx, registered = chat.tx, chat.phone.register()
    outbox = sys.modules[f"{chat.phone.plugin.__package__}.lib.telegram_outbox"]
    _refuse_stash_apply(monkeypatch)
    command = f"git stash apply {tx['stash_sha']}"
    said, other = f"{ROLLED_BACK_KEPT} {STEPS['restore_kept_changes']}\n\n{command}", "Another message."
    waiting, wait, write, held, found = threading.Event(), event_bus.held_before_sending, outbox._write_private, [], []

    def until(sent, journal=None):  # sent, and with ``journal`` its operation ended: the queue's lock is free again
        deadline = time.monotonic() + 10
        while sent not in _texts(chat) or journal is not None and (
                journal._ops or journal._lock is None or journal._lock.locked()):
            assert time.monotonic() < deadline, f"not sent: {sent}"
            time.sleep(0.01)

    def boot_waits(runs, *args, **kwargs):  # the boot's own wait for the runs it held: only then may the journal write
        held.extend(runs)
        waiting.set()
        return wait(runs, *args, **kwargs)

    def at_restart():  # what the next process reads: the journal, as a new load's queue takes it, and the handoff
        bus.publish("chat.outbound", {"text": other, "chat_id": 42, "transport": {}})
        until(other, outbox.outbox_for(registered))
        journal = outbox.Outbox(registered)
        journal._load()
        head, due = journal._next()
        found.append((head, due, head and json.loads(journal._payload_path(head).read_bytes()), journal._strays,
                      update_merge.read_update_tx(), [run.done() and run.result() for run in held], _texts(chat)))

    bus = event_bus.EventBus()
    for target, name, value in ((event_bus, "_GLOBAL_BUS", bus), (event_bus, "held_before_sending", boot_waits),
                                (message_bus, "publish_event", event_bus.publish_event),  # the real bus, no shortcut
                                (outbox, "_write_private", lambda *args: (waiting.wait(10), write(*args))[1]),
                                (chat.server, "_request_restart_exit", at_restart)):
        monkeypatch.setattr(target, name, value)
    loop = bus.start_loop()
    try:
        bus.subscribe("telegram", "chat.outbound", registered.subscriptions["chat.outbound"])
        asyncio.run_coroutine_threadsafe(registered.tasks["outbox"](), loop)
        chat.server._boot_managed_update_tasks()
    finally:
        bus.stop_loop()
    [(head, due, event, strays, handoff, saved, sent)] = found
    assert head is not None and due == 0.0, "nothing a new load's queue takes was on disk at the restart"
    assert (head["state"], head["parts"], strays, saved, sent) == ("pending", [], [], [True], [other])
    assert (event["notice"]["code"], event["transport"], event["text"]) == ("managed_update_rolled_back", {}, said)
    assert tx["stash_sha"][:12] in handoff["gate_blocked_detail"]
    assert not _offers_the_stash(handoff["gate_blocked_detail"], tx["stash_sha"])

    async def next_load():
        sender = asyncio.ensure_future(chat.phone.register().tasks["outbox"]())
        await asyncio.to_thread(until, said)
        await asyncio.sleep(0.1)  # a running sender finds nothing more to send
        sender.cancel()
        await asyncio.gather(sender, return_exceptions=True)
    asyncio.run(asyncio.wait_for(next_load(), timeout=60))
    assert _texts(chat) == [other, said]
