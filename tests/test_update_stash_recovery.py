"""Real-Git preservation and crash boundaries of the managed-update stash owner."""

import json
import os
import sys

import pytest

from ouroboros.gateway import control
from supervisor import git_ops, update_candidate, update_merge
from tests.test_update_dirty_stash import _git, _init_repo, _point_at
from tests.test_update_merge_assisted import _stub_worker_gates



class Crash(BaseException):
    """A process interruption must escape ordinary exception recovery."""


def _fixture(tmp_path, monkeypatch, consumer="boot_finalize", *, local_work=None, landed_work=None):
    repo, branch = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, branch)
    _stub_worker_gates(monkeypatch)
    pre = _git(repo, "rev-parse", "HEAD").stdout.strip()
    if local_work is None:
        (repo / "a.txt").write_text("owner work\n", encoding="utf-8")
        (repo / "scratch.txt").write_text("owner scratch\n", encoding="utf-8")
    else:
        assert _git(repo, "config", "core.autocrlf", "false").returncode == 0
        local_work(repo)
    status, sha, error = update_merge.stash_local_changes_for_update("fault-test")
    assert status == "ok" and sha, error
    assert update_merge.create_rescue_local_ref(sha)
    tx = {"pre_update_sha": pre, "pre_update_branch": branch, "stash_sha": sha,
          "target_sha": pre, "attempt_id": "fault-test"}
    if consumer in {"boot_finalize", "boot_diverged", "rollback"}:
        (repo / "official.txt").write_text("official\n", encoding="utf-8")
        if landed_work is not None:
            landed_work(repo)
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


_ROLLED_BACK_KEPT = "The last update was rolled back; Git kept your local changes aside, so they are not lost."


def _shown(result):
    """What the owner's notice says for this boot result: its text, step and command."""
    said = update_merge.boot_outcome_notice(result)
    notice = said["progress_meta"]["notice"]
    return said["text"], notice.get("step"), notice.get("instruction")


@pytest.mark.parametrize("shape", [
    "text", "tracked", "mixed", "importable", "dotfile", "directory", "symlink", "tracked_symlink",
    "executable", "collision", "assume_unchanged", "probe_failure", "preapply",
    "post-checkout", "post-checkout.exe", "filter=unset", "filter=unspecified", "-filter", "fixture-attribute",
])
def test_only_proven_inert_stash_can_restore_without_retirement(tmp_path, monkeypatch, shape):
    from ouroboros.gateway import history_reader

    name = {"importable": "local.PY", "dotfile": ".local.txt", "directory": "nested/note.txt"}.get(
        shape, "note.txt",
    )

    def local_work(repo):
        if shape in {"tracked", "mixed"}:
            (repo / "a.txt").write_bytes(b"owner edit\n")
        if shape == "tracked":
            return
        path = repo / name
        if shape == "symlink":
            try:
                path.symlink_to("a.txt")
            except OSError as exc:
                pytest.skip(f"symlinks unavailable: {exc}")
            assert _git(repo, "config", "core.symlinks", "true").returncode == 0
            return
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"local note\n")
        if shape == "executable":
            if sys.platform == "win32":
                pytest.skip("requires Git observing an executable file mode")
            assert _git(repo, "config", "core.fileMode", "true").returncode == 0
            path.chmod(0o755)

    def landed_work(repo):
        if shape == "collision":
            (repo / name).write_bytes(b"tracked by the update\n")
        elif shape == "tracked_symlink":
            try:
                (repo / "note-alias.txt").symlink_to(name)
            except (OSError, NotImplementedError) as exc:
                pytest.skip(f"symlinks unavailable: {exc}")
            assert _git(repo, "config", "core.symlinks", "true").returncode == 0

    repo, tx = _fixture(tmp_path, monkeypatch, "boot_preapply" if shape == "preapply" else "boot_finalize",
                        local_work=local_work, landed_work=landed_work)
    if shape == "tracked_symlink":
        index = _git(repo, "ls-files", "--stage", "--", "note-alias.txt")
        assert index.returncode == 0 and index.stdout.startswith("120000 ")
        status = _git(repo, "status", "--porcelain")
        assert status.returncode == 0 and not status.stdout  # the alias is tracked, its target is still absent
    if shape == "assume_unchanged":
        assert _git(repo, "update-index", "--assume-unchanged", "a.txt").returncode == 0
        assert _git(repo, "status", "--porcelain").stdout == ""  # silence is not proof of these tracked bytes
    if shape in {"filter=unset", "filter=unspecified", "-filter", "fixture-attribute"}:
        info = repo / ".git" / "info"
        info.mkdir(exist_ok=True)
        # The driver names are literal attributes; no filter command is configured or run.
        (info / "attributes").write_bytes(f"{name} {shape}\n".encode("ascii"))
    hook = None
    if shape in {"post-checkout", "post-checkout.exe"}:
        hooks = repo / ".git" / "fixture-hooks"
        hooks.mkdir()
        assert _git(repo, "config", "core.hooksPath", ".git/fixture-hooks").returncode == 0
        hook = hooks / shape
        hook.write_bytes(b"presence only; not a Git hook program\n")
    reader = history_reader.HistoryReader()
    reader.bind(tmp_path / "data")
    monkeypatch.setattr(history_reader, "reader", reader)
    expected_retirement = shape not in {"text", "fixture-attribute"}
    capture, applies = git_ops.git_capture, []

    def observe_apply(cmd, **kwargs):
        if cmd[1:3] == ["stash", "apply"]:
            assert reader._stopped is expected_retirement
            if hook is not None:
                hook.unlink()  # Presence was enough; do not let Git try to execute it.
            applies.append(cmd[-1])
        return capture(cmd, **kwargs)

    monkeypatch.setattr(git_ops, "git_capture", observe_apply)
    failed_probes = []
    if shape == "probe_failure":
        bounded = git_ops._run_git_process_bounded

        def fail_index_census(cmd, **kwargs):
            # Fault the history-reader proof without also faulting the stash-safety census.
            if cmd[-4:] == ["ls-files", "--stage", "-v", "-z"] and kwargs.get("text") is False:
                failed_probes.append(True)
                return 1, b"", b"could not read the index"
            return bounded(cmd, **kwargs)

        monkeypatch.setattr(git_ops, "_run_git_process_bounded", fail_index_census)

    result = update_merge.finalize_managed_update_on_boot(supervisor_ready=True)

    assert applies == [tx["stash_sha"]], result
    assert reader._stopped is expected_retirement
    assert bool(failed_probes) == (shape == "probe_failure")
    assert result["stash_restore_status"] == ("preserved" if shape == "collision" else "restored")
    assert _git(repo, "rev-parse", "rescue-local-" + tx["stash_sha"][:12]).stdout.strip() == tx["stash_sha"]
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == tx["target_sha"]
    assert (repo / "a.txt").read_text(encoding="utf-8") == ("owner edit\n" if shape in {"tracked", "mixed"} else "base\n")
    if shape == "symlink":
        assert (repo / name).is_symlink()
    elif shape != "tracked":
        assert (repo / name).read_bytes() == (b"tracked by the update\n" if shape == "collision" else b"local note\n")
    if shape == "tracked_symlink":
        assert (repo / "note-alias.txt").readlink().as_posix() == name


@pytest.mark.skipif(sys.platform != "linux", reason="requires a Linux filename containing invalid UTF-8")
def test_boot_restore_records_success_with_non_utf8_stash_output(tmp_path, monkeypatch):
    name = os.fsdecode(b"scratch-\xff.txt")

    def local_work(repo):
        _git(repo, "config", "core.quotePath", "false").check_returncode()
        _git(repo, "config", "status.showUntrackedFiles", "normal").check_returncode()
        (repo / name).write_bytes(b"owner scratch\n")

    repo, tx = _fixture(tmp_path, monkeypatch, local_work=local_work)
    result = update_merge.finalize_managed_update_on_boot()

    assert (repo / name).read_bytes() == b"owner scratch\n"
    assert result["finalized"] is True and result["stash_restore_status"] == "restored", result
    assert not update_merge.active_update_tx()
    event = next(row for row in _events(tmp_path) if row["type"] == "managed_update_stash_restored")
    assert event["stash_sha"] == tx["stash_sha"] and event["apply_returncode"] == 0
    assert r"scratch-\xff.txt" in event["stdout"]


@pytest.mark.parametrize("boundary", ["retired", "stop_unconfirmed", "crash_at_stop", "marker_write_failed"])
def test_inert_apply_failure_cannot_clean_until_marker_and_reader_stop_are_proven(tmp_path, monkeypatch, boundary):
    from ouroboros.gateway import history_reader

    repo, tx = _fixture(tmp_path, monkeypatch, local_work=lambda root: (root / "note.txt").write_bytes(b"owner\n"))
    note = repo / "note.txt"
    reader = history_reader.HistoryReader()
    reader.bind(tmp_path / "data")
    steps = []

    class ReaderProcess:
        """Model custody without a PID signal or an actual history process."""

        pid = 123
        returncode = None

        def poll(self):
            return self.returncode

        def kill(self):
            steps.append("stop")
            marker = update_merge.read_update_tx()["stash_restore"]
            assert marker["status"] == "cleanup_pending" and marker["apply_returncode"] == 1
            assert marker["stash_sha"] == tx["stash_sha"] and note.read_bytes() == b"owner\n"
            if boundary == "crash_at_stop":
                raise Crash()
            if boundary == "retired":
                self.returncode = -9

    reader._own(ReaderProcess())
    monkeypatch.setattr(history_reader, "reader", reader)
    capture, write = git_ops.git_capture, update_merge.write_update_tx

    def observe(cmd, **kwargs):
        if cmd[1:3] == ["stash", "apply"]:
            steps.append("apply")
            assert reader.live_children() and not reader._stopped, "the initial apply must try the eligible live path"
            assert update_merge.read_update_tx()["stash_restore"]["status"] == "applying"
            assert capture(cmd, **kwargs)[0] == 0 and note.read_bytes() == b"owner\n"
            # A nonzero result can follow partial writes, so cleanup would be destructive.
            return 1, "", "injected late apply failure"
        if cmd[1] in {"reset", "clean", "checkout"}:
            steps.append(cmd[1])
            assert update_merge.read_update_tx()["stash_restore"]["status"] == "cleanup_pending"
            assert not reader.live_children(), "Git mutates only after proven retirement"
        return capture(cmd, **kwargs)

    def persist(payload):
        if boundary == "marker_write_failed" and payload.get("stash_restore", {}).get("status") == "cleanup_pending":
            raise OSError("injected cleanup marker write failure")
        return write(payload)

    monkeypatch.setattr(git_ops, "git_capture", observe)
    monkeypatch.setattr(update_merge, "write_update_tx", persist)

    if boundary == "crash_at_stop":
        with pytest.raises(Crash):
            update_merge.finalize_managed_update_on_boot(supervisor_ready=True)
    else:
        result = update_merge.finalize_managed_update_on_boot(supervisor_ready=True)
        assert result["finalized"] is (boundary == "retired"), result
        if boundary != "retired":
            assert result["reason"] == "stash_recovery_incomplete"

    if boundary == "retired":
        assert result["stash_restore_status"] == "preserved" and not note.exists()
        assert steps == ["apply", "stop", "reset", "clean"]
    else:
        if boundary == "marker_write_failed":
            assert update_merge.read_update_tx()["stash_restore"]["status"] == "applying"
            assert steps == ["apply"]
        else:
            assert update_merge.read_update_tx()["stash_restore"]["status"] == "cleanup_pending"
            assert steps == ["apply", "stop"]
        assert note.read_bytes() == b"owner\n"
        steps.clear()
        note.write_bytes(b"owner and later edits\n")
        next_reader = history_reader.HistoryReader()
        next_reader.bind(tmp_path / "data")
        monkeypatch.setattr(history_reader, "reader", next_reader)
        resumed = update_merge.finalize_managed_update_on_boot(supervisor_ready=True)
        assert resumed["finalized"] is True and resumed["stash_restore_status"] == "preserved"
        assert resumed["stash_interrupted"] and not steps and not next_reader._stopped
        assert note.read_bytes() == b"owner and later edits\n"
    assert not update_merge.active_update_tx()
    assert _git(repo, "show", tx["stash_sha"] + "^3:note.txt").stdout == "owner\n"
    assert _git(repo, "rev-parse", "rescue-local-" + tx["stash_sha"][:12]).stdout.strip() == tx["stash_sha"]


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
    assert resumed["rolled_back"] is True and resumed["stash_interrupted"] is True
    assert "unconfirmed" in resumed["stash_note"] and _shown(resumed) == (_ROLLED_BACK_KEPT, None, None)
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


def _conflict(tmp_path, monkeypatch, *, stash_drops_ignore=False, landed_ignore=""):
    repo, branch = _init_repo(tmp_path)
    _point_at(monkeypatch, tmp_path, repo, branch)
    path = "conflict 'named' file.txt" if sys.platform == "win32" else " conflict\nname.txt "
    (repo / path).write_text("base\n", encoding="utf-8")
    if stash_drops_ignore:
        (repo / ".gitignore").write_text("draft.local\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "conflict base")
    pre = _git(repo, "rev-parse", "HEAD").stdout.strip()
    (repo / path).write_text("owner\n", encoding="utf-8")
    (repo / "scratch.txt").write_text("owner scratch\n", encoding="utf-8")
    if stash_drops_ignore:
        (repo / ".gitignore").write_text("# owner removed the rule\n", encoding="utf-8")
    status, sha, _ = update_merge.stash_local_changes_for_update("conflict")
    assert status == "ok"
    (repo / path).write_text("official\n", encoding="utf-8")
    if landed_ignore:
        (repo / ".gitignore").write_text(landed_ignore, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "official")
    target = _git(repo, "rev-parse", "HEAD").stdout.strip()
    tx = {"phase": "pending_boot_smoke", "pre_update_sha": pre, "pre_update_branch": branch,
          "target_sha": target, "merge_commit": target, "pre_restart_smoke": "passed", "stash_sha": sha}
    update_merge.write_update_tx(tx)
    return repo, tx, path


@pytest.mark.parametrize(("left", "content"), [
    ("", ""), ("draft.local", "new private draft\n"), ("scratch.txt", "owner scratch\n"),
], ids=["safe", "ignored_after_cleanup", "returned_then_ignored"])
def test_real_conflict_census_and_stdout_are_recorded_before_cleanup_and_reach_notice(tmp_path, monkeypatch, left, content):
    late_ignored = left == "draft.local"
    repo, tx, path = _conflict(tmp_path, monkeypatch, stash_drops_ignore=late_ignored,
                               landed_ignore="" if late_ignored or not left else f"{left}\n")
    real_capture = git_ops.git_capture
    before_cleanup = []

    def capture(cmd):
        if cmd[:3] == ["git", "reset", "--hard"]:
            record = update_merge.read_update_tx()["stash_restore"]
            assert record["status"] == "cleanup_pending"
            assert record["conflict_paths"] == [path]
            assert record["apply_returncode"] == 1
            assert record["stdout"] and not record["stderr"]
            assert "git stash apply " + tx["stash_sha"] not in record["note"]
            assert (repo / "scratch.txt").exists()
            before_cleanup.append(record)
        observed = real_capture(cmd)
        if late_ignored and cmd == ["git", "clean", "-fd"]:
            (repo / left).write_text(content, encoding="utf-8")
        return observed

    monkeypatch.setattr(git_ops, "git_capture", capture)
    result = update_merge.finalize_managed_update_on_boot()
    assert before_cleanup and result["finalized"] is True
    assert result["stash_restore_status"] == "preserved"
    assert json.dumps(path) in result["stash_note"]
    assert "Git diagnostics:" in result["stash_note"]
    command = "git stash apply " + tx["stash_sha"]
    notice = update_merge.boot_outcome_notice(result)["progress_meta"]["notice"]
    if left:
        assert (repo / left).read_text(encoding="utf-8") == content
        assert _git(repo, "check-ignore", "-q", left).returncode == 0
        assert repr(left) in result["stash_note"] and command not in result["stash_note"]
        assert "stash_command" not in result and "step" not in notice and "instruction" not in notice
    else:
        # The existing typed step and exact command survive a proven safe conflict.
        assert command in result["stash_note"]
        assert (notice["step"], notice["instruction"]) == ("restore_kept_changes", command)
    assert _git(repo, "status", "--porcelain").stdout == ""
    assert tx["stash_sha"] in _git(repo, "stash", "list", "--format=%H").stdout
    event = next(row for row in _events(tmp_path) if row["type"] == "managed_update_stash_restore_failed")
    assert event["conflict_paths"] == [path] and event["cleanup"]["verified_clean"] is True
    assert event["stdout"] == before_cleanup[0]["stdout"]
    if late_ignored:
        assert repr(left) in event["ignored_transition_refusal"]
        assert "partial_apply_refusal" not in event and "leftover_stash_paths_hex" not in event
    elif left:
        assert repr(left) in event["partial_apply_refusal"]
        assert [bytes.fromhex(name) for name in event["leftover_stash_paths_hex"]] == [os.fsencode(left)]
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
    assert "git stash apply " + tx["stash_sha"] not in result["stash_note"]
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

    def fail_pin(cmd, **kwargs):
        if cmd[:3] == ["git", "branch", "-f"] and cmd[3].startswith("rescue-local-"):
            failed_pins.append(cmd)
            return 1, "", "ref write denied"
        return real_capture(cmd, **kwargs)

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
    sha = _git(repo, "stash", "list", "--format=%H").stdout.strip()
    assert sha
    pin = "rescue-local-" + sha[:12]
    assert failed_pins == [["git", "branch", "-f", pin, sha]]  # restore did not impose another ref-write gate
    assert _git(repo, "rev-parse", "--verify", pin).returncode != 0
    assert not update_merge.active_update_tx()


@pytest.mark.parametrize("restore_status", ["applying", "cleanup_pending", "preserved", "rollback_restart_pending"])
def test_interrupted_restore_preserves_exact_stash_without_repin(tmp_path, monkeypatch, restore_status):
    repo, tx = _fixture(tmp_path, monkeypatch, "boot_preapply")
    sha = tx["stash_sha"]
    assert _git(repo, "branch", "-D", "rescue-local-" + sha[:12]).returncode == 0
    legacy_note = (f'conflicting paths: "a.py"; the original local changes remain in stash {sha[:12]} '
                   f"and current files should be inspected before recovering with `git stash apply {sha}`"
                   "\nGit diagnostics:\nCONFLICT (content)")
    rollback_handoff = restore_status == "rollback_restart_pending"
    if rollback_handoff:
        tx.update(phase=update_merge.MARKER_CLEANUP_RETRY_PHASE,
                  gate_blocked_reason="rollback_restart_pending", gate_blocked_detail=legacy_note)
    else:
        tx["stash_restore"] = {"status": restore_status, "stash_sha": sha}
        if restore_status != "applying":
            tx["stash_restore"]["note"] = legacy_note
    update_merge.write_update_tx(tx)
    (repo / "late.txt").write_text("later work\n", encoding="utf-8")
    monkeypatch.setattr(update_merge, "create_rescue_local_ref", lambda *_a: pytest.fail("restore tried to repin"))
    monkeypatch.setattr("supervisor.git_ops_rescue.ignored_transition_refusal",
                        lambda *_a, **_kw: pytest.fail("replaying a saved note rechecked the checkout"))
    real_capture = git_ops.git_capture

    def no_recovery(cmd, **kwargs):
        if cmd[:3] == ["git", "stash", "apply"] or cmd[1] in {"checkout", "clean", "reset"}:
            pytest.fail(f"replaying a saved note attempted a restore: {cmd}")
        return real_capture(cmd, **kwargs)

    monkeypatch.setattr(git_ops, "git_capture", no_recovery)
    result = update_merge.finalize_managed_update_on_boot()
    if rollback_handoff:  # an older version's handoff: it never saved the restore's status
        assert result["finalized"] is True and result["observed"]["outcome"] == "rolled_back"
        assert "stash_restore_status" not in result and _shown(result)[0] == "The last update was rolled back."
    else:
        assert result["stash_restore_status"] == "preserved"
        if restore_status != "preserved":
            assert result["stash_interrupted"] and "unconfirmed" in result["stash_note"]
    if restore_status != "applying":
        assert (f'conflicting paths: "a.py"; the original local changes remain in stash {sha}'
                "\nGit diagnostics:\nCONFLICT (content)") in result["stash_note"]
    assert sha in result["stash_note"] and "git stash apply" not in result["stash_note"]
    assert "rescue-local-" not in result["stash_note"]
    notice = update_merge.boot_outcome_notice(result)["progress_meta"]["notice"]
    assert "stash_command" not in result and "step" not in notice and "instruction" not in notice
    assert notice["details"] == result["stash_note"]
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
    if census is None:  # nor can the untracked files that apply may have returned
        listing = update_candidate.present_stash_files
        monkeypatch.setattr(update_candidate, "present_stash_files",
                            lambda _git, *where: listing(lambda *_a, **_kw: (1, b"", "denied"), *where))

    def fail_apply(cmd):
        return (1, "apply output", "apply failure") if cmd[:3] == ["git", "stash", "apply"] else real_capture(cmd)

    monkeypatch.setattr(git_ops, "git_capture", fail_apply)
    result = update_merge.finalize_managed_update_on_boot()
    assert result["stash_restore_status"] == "preserved"
    assert "apply output" in result["stash_note"] and "apply failure" in result["stash_note"]
    assert ("inventory could not be read" if census is None else "without tracked conflicts") in result["stash_note"]
    assert ("stash_command" in result) is (census is not None)
    event = next(row for row in _events(tmp_path) if row["type"] == "managed_update_stash_restore_failed")
    assert event["conflict_paths"] == census
    if census is None:
        assert "Could not verify" in event["partial_apply_refusal"]
        assert event["leftover_stash_paths_hex"] is None and "ignored_transition_refusal" not in event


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
    monkeypatch.setattr(update_letter, "refresh_after_check", lambda *_a, **_kw: None)
    monkeypatch.setattr(update_letter, "runtime_status", lambda value: value)
    monkeypatch.setattr(evolution_lifecycle, "disable_evolution_projection", lambda: None)
    monkeypatch.setattr(evolution_lifecycle, "pause_evolution_campaign", lambda *_a: None)
    monkeypatch.setenv("OUROBOROS_MANAGED_BY_LAUNCHER", "1")
    monkeypatch.delenv("OUROBOROS_DISABLE_MANAGED_UPDATES", raising=False)
    return server, repo, tx, state, restarts


def _boot_results(monkeypatch):
    results, finalize = [], update_merge.finalize_managed_update_on_boot

    def observe(*args, **kwargs):
        results.append(finalize(*args, **kwargs))
        return results[-1]

    monkeypatch.setattr(update_merge, "finalize_managed_update_on_boot", observe)
    return results


def test_unready_boot_resolver_keeps_cause_and_stash_status(tmp_path, monkeypatch):
    from supervisor import workers

    repo, tx = _fixture(tmp_path, monkeypatch, "rollback")
    assert _git(repo, "reset", "--hard", tx["pre_update_sha"]).returncode == 0
    tx.pop("merge_commit")
    tx.update(phase="assisted_resolution", local_snapshot=tx["pre_update_sha"])
    update_merge.write_update_tx(tx)
    _checkout_state(tmp_path, monkeypatch, tx)
    monkeypatch.setattr(update_merge, "refuse_unready_boot_resolver", update_candidate.refuse_unready_boot_resolver)
    monkeypatch.setattr(update_candidate, "_boot_resolver_ready", lambda _wait: False)
    monkeypatch.setattr(workers, "kill_workers_for_update", lambda **_kw: [])

    result = update_merge.finalize_managed_update_on_boot(supervisor_ready=True)
    assert result["rolled_back"] is True and result["stash_restore_status"] == "restored"
    assert "its workers were not all ready" in result["stash_note"]
    assert "local changes restored" in result["stash_note"]
    assert (repo / "a.txt").read_text(encoding="utf-8") == "owner work\n"


def test_boot_rollback_restored_work_survives_its_required_restart(tmp_path, monkeypatch):
    from supervisor import worker_pool_lifecycle, workers

    server, repo, tx, state, restarts = _boot_chain(tmp_path, monkeypatch)
    results = _boot_results(monkeypatch)
    put_back = ("The last update was rolled back, and your local changes were put back.", None, None)
    assert state.load_state()["current_sha"] == tx["target_sha"]
    server._boot_managed_update_tasks()
    assert restarts == [True] and _shown(results[0]) == put_back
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
    assert restarts == [True] and not update_merge.active_update_tx() and _shown(results[1]) == put_back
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


@pytest.mark.parametrize("returned", [
    (), ("заметки.local".encode("utf-8"),),
    pytest.param((b"n" * 120 + b"\xfe.local", b"n" * 120 + b"\xff.local"), marks=pytest.mark.skipif(
        sys.platform != "linux", reason="requires Linux filenames containing invalid UTF-8")),
], ids=["nothing_returned", "returned_and_ignored", "returned_raw_names"])
def test_boot_rollback_offers_the_command_only_when_the_failed_apply_left_nothing(tmp_path, monkeypatch, returned):
    """Git returns untracked files one by one; a returned file this checkout now ignores outlives ``clean -fd``."""
    def local_work(repo):
        (repo / "a.txt").write_bytes(b"owner work\n")
        (repo / "draft.local").write_bytes(b"owner draft\n")
        for raw in returned:
            (repo / os.fsdecode(raw)).write_bytes(b"owner notes\n")

    def landed_work(repo):
        info = repo / ".git" / "info"
        info.mkdir(exist_ok=True)
        (info / "exclude").write_bytes(b"*.local\n")
        (repo / "draft.local").write_bytes(b"later draft\n")  # newer work where the stash would write

    fixture = _fixture(tmp_path, monkeypatch, "rollback", local_work=local_work, landed_work=landed_work)
    server, repo, tx, _state, restarts = _boot_chain(tmp_path, monkeypatch, fixture=fixture)
    results = _boot_results(monkeypatch)
    command = "git stash apply " + tx["stash_sha"]
    server._boot_managed_update_tasks()
    event = next(row for row in _events(tmp_path) if row["type"] == "managed_update_stash_restore_failed")
    assert event["apply_returncode"] != 0 and "draft.local" in event["stderr"], event["stderr"]
    assert event["cleanup"]["verified_clean"] is True and (repo / "a.txt").read_text(encoding="utf-8") == "base\n"
    assert (repo / "draft.local").read_bytes() == b"later draft\n"
    [first] = results
    assert restarts == [True] and first["rolled_back"] is True and first["stash_restore_status"] == "preserved"
    if returned:
        for raw in returned:
            assert (repo / os.fsdecode(raw)).read_bytes() == b"owner notes\n"
        assert [bytes.fromhex(name) for name in event["leftover_stash_paths_hex"]] == list(returned)
        reason = event["partial_apply_refusal"]
        assert reason in first["stash_note"] and command not in first["stash_note"]
        assert repr(os.fsdecode(returned[0])[:120]) in reason
        if len(returned) > 1:
            assert "and 1 more" in reason and repr(os.fsdecode(returned[1])) not in reason
            assert "leftover_stash_paths_hex" in reason and "logs/supervisor.jsonl" in reason
        else:
            assert "leftover_stash_paths_hex" not in reason
        assert "stash_command" not in first and _shown(first) == (_ROLLED_BACK_KEPT, None, None)
    else:
        assert first["stash_command"] == command and command in first["stash_note"]
        assert _shown(first) == (_ROLLED_BACK_KEPT, "restore_kept_changes", command)

    # The proof was about that moment's files: no later process, older ones included, can read the command back.
    handoff = update_merge.read_update_tx()
    assert handoff["_schema_version"] == 1 and command not in json.dumps(handoff)
    assert server._bootstrap_supervisor_repo({})[0] is False
    server._boot_managed_update_tasks()
    assert restarts == [True] and results[1]["finalized"] is True and not update_merge.active_update_tx()
    assert command not in json.dumps(results[1]) and _shown(results[1]) == (_ROLLED_BACK_KEPT, None, None)
    assert tx["stash_sha"] in _git(repo, "stash", "list", "--format=%H").stdout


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
    result = update_merge.finalize_managed_update_on_boot()
    assert result["rolled_back"] is False and "could not be saved" in result["msg"]
    assert "stash_restore_status" not in result  # an unfinished rollback has no result to report yet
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


@pytest.mark.parametrize("stage", ["none", "event", "handoff", "close_admission", "clear", "reopen"])
def test_failed_rollback_exit_keeps_a_proven_stash_without_offering_its_command(tmp_path, monkeypatch, stage):
    """A safe failed apply proves the command for that moment only; an unfinished rollback must not offer it."""
    from supervisor import workers

    monkeypatch.setattr(workers, "_repo_writer_gate_reason", "")  # the process-local gate this test moves
    repo, tx = _fixture(tmp_path, monkeypatch, "rollback")
    rescue = str(tmp_path / "rescue" / "fault-test")
    tx["stash_rescue_path"] = rescue
    update_merge.write_update_tx(tx)
    sha, real_capture = tx["stash_sha"], git_ops.git_capture
    command = "git stash apply " + sha
    real_log, real_write, real_clear = update_merge._log_supervisor, update_merge.write_update_tx, update_merge.clear_update_tx
    real_handoff, real_reopen = workers.handoff_repo_writer_admission, workers.open_repo_writer_admission_after_update_abort

    def fail_apply(cmd):
        return (1, "", "apply failed") if cmd[:3] == ["git", "stash", "apply"] else real_capture(cmd)

    def write(payload):
        if payload.get("gate_blocked_reason") == "rollback_restart_pending":
            raise OSError("handoff write failed")
        real_write(payload)

    def close(*_a, **_kw):
        raise RuntimeError("writer gate unavailable")

    monkeypatch.setattr(git_ops, "git_capture", fail_apply)
    if stage == "event":
        monkeypatch.setattr(update_merge, "_log_supervisor",
                            lambda row: row["type"] != "managed_update_rolled_back" and real_log(row))
    elif stage == "handoff":
        monkeypatch.setattr(update_merge, "write_update_tx", write)
    elif stage == "close_admission":
        monkeypatch.setattr(workers, "handoff_repo_writer_admission", close)
    elif stage == "clear":
        monkeypatch.setattr(update_merge, "clear_update_tx", lambda: False)
    elif stage == "reopen":
        monkeypatch.setattr(workers, "open_repo_writer_admission_after_update_abort", lambda expected_reason="": False)
    if stage in {"clear", "reopen"}:  # writer admission reopens only on the direct API door
        monkeypatch.setattr(control, "_respawn_workers_after_failed_update", lambda: None)
        body = json.loads(control._rollback_fenced_update("test_rollback", "smoke failed").body)
        assert body["rolled_back"] is False and body["stash_note"] == body["rollback"]
        result, shown = body, json.dumps(body)
    else:
        result = update_merge.finalize_managed_update_on_boot()
        shown = json.dumps({**result, **update_merge.boot_outcome_notice(result)})
    note = result["stash_note"]
    assert (repo / "a.txt").read_text(encoding="utf-8") == "base\n"
    assert sha in _git(repo, "stash", "list", "--format=%H").stdout
    # Exact backup address and genuine Git diagnosis, never a broad scrub of "git stash apply".
    assert f"the local changes remain in stash {sha}" in note and f"Rescue snapshot: {rescue}." in note
    assert "git stash apply failed without tracked conflicts" in note and "Git diagnostics:\napply failed" in note
    if stage == "none":  # the fresh success control: the command is offered once, on the completed exit
        assert result["rolled_back"] is True and result["stash_command"] == command and command in note
        assert _shown(result) == (_ROLLED_BACK_KEPT, "restore_kept_changes", command)
        return
    assert "could not" in note or "remains held" in note
    assert command not in shown and "recovering with" not in shown and "stash_command" not in result
    if stage not in {"clear", "reopen"}:
        assert result["rolled_back"] is False and _shown(result)[1:] == (None, None)
    assert command not in json.dumps(update_merge.read_update_tx())
    if not update_merge.active_update_tx():
        return
    # The retained transaction finishes later from its record: status kept, command still not offered.
    for owner, name, value in ((update_merge, "_log_supervisor", real_log), (update_merge, "write_update_tx", real_write),
                               (update_merge, "clear_update_tx", real_clear), (git_ops, "git_capture", real_capture),
                               (workers, "handoff_repo_writer_admission", real_handoff),
                               (workers, "open_repo_writer_admission_after_update_abort", real_reopen)):
        monkeypatch.setattr(owner, name, value)
    if stage == "clear":
        ok, retried = update_merge.rollback_managed_update("retry")
        assert ok is True and command not in retried and sha in retried and not update_merge.active_update_tx()
        return
    retried = update_merge.finalize_managed_update_on_boot()
    assert retried["rolled_back"] is True and retried["stash_restore_status"] == "preserved"
    assert sha in retried["stash_note"] and command not in json.dumps(retried) and "stash_command" not in retried
    assert _shown(retried) == (_ROLLED_BACK_KEPT, None, None)


@pytest.mark.parametrize("cleared", [False, None], ids=["clear_failed", "transition_busy"])
def test_boot_restore_offers_its_command_only_after_the_marker_is_cleared(tmp_path, monkeypatch, cleared):
    """The safe-conflict control above offers the command; a retained marker means recovery is not finished yet."""
    repo, tx, path = _conflict(tmp_path, monkeypatch)
    real_clear, command = update_merge.clear_update_tx, "git stash apply " + tx["stash_sha"]
    monkeypatch.setattr(update_merge, "clear_update_tx", lambda: cleared)
    result = update_merge.finalize_managed_update_on_boot()
    assert result["finalized"] is False and result["stash_restore_status"] == "preserved"
    assert json.dumps(path) in result["stash_note"] and "Git diagnostics:" in result["stash_note"]
    assert f"the local changes remain in stash {tx['stash_sha']}" in result["stash_note"]
    assert command not in json.dumps(result) and "stash_command" not in result
    notice = update_merge.boot_outcome_notice(result)["progress_meta"]["notice"]
    assert "step" not in notice and "instruction" not in notice and command not in json.dumps(notice)
    assert update_merge.read_update_tx()["stash_restore"]["status"] == "preserved"
    monkeypatch.setattr(update_merge, "clear_update_tx", real_clear)
    finished = update_merge.finalize_managed_update_on_boot()
    assert finished["finalized"] is True and not update_merge.active_update_tx()
    assert command not in json.dumps(finished) and "stash_command" not in finished
    assert _git(repo, "status", "--porcelain").stdout == ""


@pytest.mark.parametrize("cleared, detail", [
    (True, ""), (False, "marker could not be cleared"), (None, "while another transition is active"),
], ids=["cleared", "clear_failed", "transition_busy"])
def test_update_refusal_offers_the_fresh_command_only_after_cleanup(tmp_path, monkeypatch, cleared, detail):
    repo, tx, path = _conflict(tmp_path, monkeypatch)
    tx["phase"] = "stashing_local_work"
    update_merge.write_update_tx(tx)
    if cleared is not True:
        monkeypatch.setattr(update_merge, "clear_update_tx", lambda: cleared)
    monkeypatch.setattr(control, "_respawn_workers_after_failed_update", lambda: None)
    response = control._refuse_unapplied_update(tx, "late_local_changes", "HEAD moved", outcome="not_applied")
    body = json.loads(response.body)
    assert response.status_code == 409 and body["outcome"] == "not_applied"
    note = body["stash_note"]
    sha = tx["stash_sha"]
    assert f"the local changes remain in stash {sha}" in note and json.dumps(path) in note
    assert (f"git stash apply {sha}" in note) is (cleared is True)
    assert (repo / path).read_text(encoding="utf-8") == "official\n"
    assert _git(repo, "status", "--porcelain").stdout == ""
    if cleared is True:
        assert not update_merge.active_update_tx()
    else:
        assert detail in note and update_merge.read_update_tx()["stash_restore"]["status"] == "preserved"
