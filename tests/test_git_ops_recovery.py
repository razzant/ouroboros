import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

import supervisor.git_ops as git_ops

from tests._git_ops_recovery_shared import (
    _git,
    _history_repo,
)


def test_manual_rollback_pins_previous_head_before_reset(tmp_path, monkeypatch):
    repo, first, second = _history_repo(tmp_path)
    git_ops.init(repo, tmp_path / "data", "")
    monkeypatch.setattr(git_ops, "_has_remote", lambda _name=None: False)
    monkeypatch.setattr(git_ops, "load_state", lambda: {})
    monkeypatch.setattr(git_ops, "save_state", lambda _state: None)
    git_run, local = git_ops._run_git_process_bounded, []

    def observe(cmd, **kwargs):
        if cmd[1] in ("rev-parse", "reset"):
            env = kwargs["env"]
            assert env.get("GIT_ALLOW_PROTOCOL") == "" and env.get("GIT_NO_LAZY_FETCH") == "1"
            local.append(cmd[1])
        return git_run(cmd, **kwargs)

    monkeypatch.setattr(git_ops, "_run_git_process_bounded", observe)

    ok, message = git_ops.rollback_to_version(first, reason="test")

    assert ok, message
    assert {"rev-parse", "reset"} <= set(local)
    assert _git(repo, "rev-parse", "HEAD") == first
    keep_branches = _git(repo, "branch", "--list", "rollback-keep-*").splitlines()
    assert len(keep_branches) == 1
    keep_branch = keep_branches[0].lstrip("* ")
    assert _git(repo, "rev-parse", keep_branch) == second
    assert keep_branch in message


def test_promotion_push_uses_captured_sha_when_dev_advances(tmp_path, monkeypatch):
    repo, first, second = _history_repo(tmp_path)
    _git(repo, "branch", "ouroboros-stable", first)
    git_ops.init(repo, tmp_path / "data", "")
    _git(repo, "remote", "add", "origin", str(tmp_path / "code-copy"))
    pushed = []

    def fake_push(args, **_kwargs):
        pushed.append(list(args))
        (repo / "value.txt").write_text("three\n", encoding="utf-8")
        _git(repo, "commit", "-qam", "three")
        return 0, "", ""

    monkeypatch.setattr(git_ops, "_git_network_bounded", fake_push)

    ok, result = git_ops.promote_branch_exact(
        "ouroboros", "ouroboros-stable", push_remote=True
    )

    assert ok, result
    assert result["sha"] == second
    assert _git(repo, "rev-parse", "ouroboros-stable") == second
    assert _git(repo, "rev-parse", "ouroboros") != second
    assert pushed == [[
        "push", "--no-follow-tags", "origin", f"{second}:refs/heads/ouroboros-stable"
    ]]

    # The update source never receives the promotion; the local recovery branch moves all the same.
    third = _git(repo, "rev-parse", "ouroboros")
    _git(repo, "remote", "set-url", "origin", "https://reader@github.com/razzant/ouroboros.git")
    ok, result = git_ops.promote_branch_exact("ouroboros", "ouroboros-stable", push_remote=True)
    assert ok and result["sha"] == _git(repo, "rev-parse", "ouroboros-stable") == third != second
    assert result["remote_pushed"] is False and "No separate code copy" in result["remote_skipped"] and len(pushed) == 1


def test_stable_push_keeps_the_destination_seen_before_local_promotion(tmp_path, monkeypatch):
    from supervisor import git_ops_remotes

    repo, _first, second = _history_repo(tmp_path)
    git_ops.init(repo, tmp_path / "data", "")
    _git(repo, "remote", "add", "origin", str(tmp_path / "first-copy"))
    push = git_ops_remotes.push_approved
    def switch_before_push(target, args):
        _git(repo, "remote", "set-url", "origin", str(tmp_path / "second-copy"))
        return push(target, args)

    monkeypatch.setattr(git_ops_remotes, "push_approved", switch_before_push)
    monkeypatch.setattr(git_ops, "_git_network_bounded", lambda *_a, **_k: pytest.fail("unexpected transfer"))
    ok, result = git_ops.promote_branch_exact("ouroboros", "ouroboros-stable", push_remote=True)
    assert ok and result["sha"] == second and not result["remote_pushed"] and result["remote_error"]


def test_promotion_checks_the_scoped_worktree_and_recovery_log_checks_its_own(tmp_path, monkeypatch):
    from supervisor.update_recovery import recovery_git_log

    repo, first, second = _history_repo(tmp_path)
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    _git(repo, "branch", "ouroboros-stable", first)
    scoped = repo / "source-folder"
    scoped.mkdir()
    (scoped / ".git").mkdir()  # a broken checkout inside the verified default one

    ok, refusal = git_ops.promote_branch_exact("ouroboros", "ouroboros-stable", repo_dir=str(scoped))
    assert not ok and refusal["reason"] == "git_checkout_unverified"
    assert _git(repo, "rev-parse", "ouroboros-stable") == first
    ok, result = git_ops.promote_branch_exact("ouroboros", "ouroboros-stable", expected_source_sha=first)
    assert not ok and "reviewed commit" in result["error"]
    ok, result = git_ops.promote_branch_exact("ouroboros", "ouroboros-stable", expected_source_sha=second)
    assert ok and _git(repo, "rev-parse", "ouroboros-stable") == result["sha"] == second
    status, history = recovery_git_log()
    assert status == 200 and history["commits"][0]["sha"] == second

    def unexpected(*_args, **_kwargs):
        pytest.fail("read from a redirected checkout")

    monkeypatch.setenv("GIT_DIR", str(repo / ".git"))
    monkeypatch.setattr(git_ops, "git_capture", unexpected)
    status, refusal = recovery_git_log()
    assert status == 409 and refusal["reason"] == "git_checkout_unverified"


def test_update_status_rechecks_the_checkout_when_there_was_no_boot_hold(tmp_path, monkeypatch):
    from supervisor import git_ops_updates

    repo, _first, second = _history_repo(tmp_path)
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")
    monkeypatch.setattr(git_ops_updates, "_boot_checkout_hold", (None, ""))
    assert git_ops.compute_managed_update_status()["current_sha"] == second

    nested = repo / "nested"
    nested.mkdir()
    marker = nested / ".git"
    marker.mkdir()
    # A legitimate managed record surviving loss of the rest of this checkout is not evidence for the parent.
    (marker / git_ops.MANAGED_REPO_META_NAME).write_text('{"managed_remote_name":"managed"}', encoding="utf-8")
    monkeypatch.setattr(git_ops, "REPO_DIR", nested)

    def unexpected(*_args, **_kwargs):
        pytest.fail("read history, change remotes or fetch before checkout proof")

    monkeypatch.setattr(git_ops, "git_capture", unexpected)
    monkeypatch.setattr(git_ops, "git_fetch_bounded", unexpected)
    for fetch in (False, True):
        result = git_ops.compute_managed_update_status(fetch=fetch)
        assert result["managed"] and result["check_ok"] is False
        assert not result["current_sha"] and not result["available"] and not result.get("checked_at")
        assert result["warnings"][0].startswith("git_checkout_unverified:")


def test_event_promotion_refuses_while_managed_update_is_active(monkeypatch):
    import supervisor.events as events
    import supervisor.update_merge as update_merge

    token = object()
    released = []
    monkeypatch.setattr(update_merge, "acquire_update_lock", lambda: token)
    monkeypatch.setattr(update_merge, "active_update_tx", lambda: {"phase": "pending_boot_smoke"})
    monkeypatch.setattr(update_merge, "release_update_lock", lambda value: released.append(value))
    monkeypatch.setattr(
        git_ops,
        "promote_branch_exact",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("promotion must be fenced")),
    )
    ctx = SimpleNamespace(
        BRANCH_DEV="ouroboros", BRANCH_STABLE="ouroboros-stable", load_state=lambda: {}
    )

    events._handle_promote_to_stable({}, ctx)

    assert released == [token]


def test_explicit_writer_repairs_corrupt_index(monkeypatch, tmp_path):
    git_dir = tmp_path / ".git"
    git_dir.mkdir()
    (git_dir / "index").write_text("broken", encoding="utf-8")
    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)

    calls = []

    def fake_runner(cmd, *, timeout, cwd=None, env=None, text=True):
        calls.append((cmd, timeout))
        if cmd == ["git", "reset", "--hard", "HEAD"] and len(calls) == 1:
            return 128, "", "fatal: .git/index: index file smaller than expected\n"
        if cmd == ["git", "reset", "--mixed", "HEAD"]:
            return 0, "", ""
        if cmd == ["git", "reset", "--hard", "HEAD"]:
            return 0, " M changed.py\n", ""
        raise AssertionError(cmd)

    monkeypatch.setattr(git_ops, "_run_git_process_bounded", fake_runner)

    rc, stdout, stderr = git_ops.git_capture(["git", "reset", "--hard", "HEAD"], repair_index=True)

    assert (rc, stdout, stderr) == (0, "M changed.py", "")
    assert calls == [
        (["git", "reset", "--hard", "HEAD"], None),
        (["git", "reset", "--mixed", "HEAD"], None),
        (["git", "reset", "--hard", "HEAD"], None),
    ], "the writer, its index rebuild and the retry keep the caller's unbounded wait"
    assert any(path.name.startswith("index.corrupt.") for path in git_dir.iterdir())


def test_bounded_writer_bounds_corrupt_index_rebuild(monkeypatch, tmp_path):
    git_dir = tmp_path / ".git"
    git_dir.mkdir()
    (git_dir / "index").write_text("broken", encoding="utf-8")
    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)

    calls = []

    def fake_bounded(cmd, *, timeout, cwd=None, env=None, text=True):
        calls.append((cmd, timeout, cwd, text))
        if cmd == ["git", "reset", "--hard", "HEAD"] and len(calls) == 1:
            return 128, "", "fatal: .git/index: index file smaller than expected"
        if cmd == ["git", "reset", "--mixed", "HEAD"]:
            return 0, "", ""
        if cmd == ["git", "reset", "--hard", "HEAD"]:
            return 0, " M changed.py\n", ""
        raise AssertionError(cmd)

    monkeypatch.setattr(git_ops, "_run_git_process_bounded", fake_bounded)

    rc, stdout, stderr = git_ops.git_capture(
        ["git", "reset", "--hard", "HEAD"], timeout=17, repair_index=True,
    )

    assert (rc, stdout, stderr) == (0, "M changed.py", "")
    assert [call[0] for call in calls] == [
        ["git", "reset", "--hard", "HEAD"],
        ["git", "reset", "--mixed", "HEAD"],
        ["git", "reset", "--hard", "HEAD"],
    ]
    assert all(call[1] == 17 for call in calls)


def test_git_capture_times_out_instead_of_hanging(monkeypatch, tmp_path):
    """Issue #182: a hung git process (fsmonitor deadlock, an unresponsive
    filesystem) must not stall the rescue/rollback graph indefinitely. A
    genuinely slow process under a small timeout returns a typed failure
    quickly rather than blocking for its full runtime."""
    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)

    started = time.monotonic()
    rc, stdout, stderr = git_ops.git_capture(
        [sys.executable, "-c", "import time; time.sleep(5)"], timeout=0.2,
    )
    elapsed = time.monotonic() - started

    assert rc == git_ops.FETCH_TIMEOUT_RC
    assert stdout == ""
    assert "timed out" in stderr
    assert elapsed < 4  # well under the 5s sleep; proves it did not wait it out


def test_git_capture_default_timeout_is_unbounded(monkeypatch, tmp_path):
    """Every call site other than the rescue graph passes no timeout at all: real Git
    waits without a bound and its inherited stdin, named in the tracked registry while
    it runs, and answers in the ordinary stripped text tuple."""
    from ouroboros.tools import shell_process

    repo, _first, _second = _history_repo(tmp_path)
    (repo / "value.txt").write_text("changed\n", encoding="utf-8")
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    waits = []
    communicate = subprocess.Popen.communicate

    def observed(proc, *args, **kwargs):
        if proc.args[1:] == ["status", "--porcelain", "--untracked-files=all"]:
            waits.append((proc, kwargs.get("timeout"), proc in shell_process._active_subprocesses, proc.stdin))
        return communicate(proc, *args, **kwargs)

    monkeypatch.setattr(subprocess.Popen, "communicate", observed)

    rc, stdout, stderr = git_ops.git_capture(["git", "status", "--porcelain"])

    assert (rc, stdout, stderr) == (0, "M value.txt", "")
    [(proc, timeout, published, stdin)] = waits
    assert (timeout, published, stdin) == (None, True, None), "unbounded, published, stdin not replaced"
    assert proc not in shell_process._active_subprocesses and shell_process._spawning_subprocesses == 0


@pytest.mark.parametrize("stderr, expected", [
    (b"warning: could not open directory 'notes/': Permission denied\n", 1),
    (b"warning: an unrelated diagnostic\n", 0),
])
@pytest.mark.parametrize("form, untracked", [
    (["git", "status", "--porcelain"], "--untracked-files=all"),
    (["git", "--no-optional-locks", "status", "--porcelain"], "--untracked-files=normal"),
])
def test_git_status_discloses_an_incomplete_directory_scan(monkeypatch, tmp_path, stderr, expected, form, untracked):
    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)
    monkeypatch.setenv("LANGUAGE", "de")

    def bounded(cmd, *, timeout, cwd, env, text):
        assert (cmd, cwd, text) == ([*form, untracked], tmp_path, False)
        assert env["LANGUAGE"] == env["LC_ALL"] == "C"
        return 0, b"?? note-\xff\n", stderr

    monkeypatch.setattr(git_ops, "_run_git_process_bounded", bounded)
    assert git_ops.git_capture(form) == (
        expected, "" if expected else r"?? note-\xff", stderr.decode().strip(),
    )


def test_git_capture_status_forms_override_display_settings(tmp_path, monkeypatch):
    """Both status forms override a repo's status.showUntrackedFiles display setting;
    the active host proof expands every hidden entry while the passive Updates read
    keeps Git's collapsed directory counters."""
    repo, _first, _second = _history_repo(tmp_path)
    _git(repo, "config", "status.showUntrackedFiles", "no")
    (repo / "notes").mkdir()
    (repo / "notes" / "draft.txt").write_text("draft\n", encoding="utf-8")
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)

    assert git_ops.git_capture(["git", "status", "--porcelain"]) == (0, "?? notes/draft.txt", "")
    assert git_ops.git_capture(["git", "--no-optional-locks", "status", "--porcelain"]) == (0, "?? notes/", "")


@pytest.mark.parametrize("returncode", [0, 1])
def test_git_stash_apply_capture_preserves_exit_and_escapes_binary_diagnostics(monkeypatch, tmp_path, returncode):
    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)
    argv = ["git", "stash", "apply", "a" * 40]

    def bounded(cmd, *, timeout, cwd, env, text):
        assert (cmd, cwd, text) == (argv, tmp_path, False)
        return returncode, b"dirty: note-\xff\n", b"warning: could not open directory 'notes-\xfe/'\n"

    monkeypatch.setattr(git_ops, "_run_git_process_bounded", bounded)
    assert git_ops.git_capture(argv) == (
        returncode, r"dirty: note-\xff", r"warning: could not open directory 'notes-\xfe/'",
    )


@pytest.mark.parametrize(("error_type", "timeout"), [
    pytest.param(KeyboardInterrupt, None, id='KeyboardInterrupt-None'),
    pytest.param(OSError, 30, id='OSError-30'),
])
def test_git_capture_exception_cleanup_preserves_the_exception(monkeypatch, tmp_path, timeout, error_type):
    """The public capture's exceptional exit must reap its real child and close its pipes,
    for both wait modes. Inject the communication failure only into this test's child."""
    from ouroboros import platform_layer
    from ouroboros.tools import shell_process

    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)
    marker = "ob-git-exception-child"
    failure = error_type("capture interrupted")
    children = []
    communicate = subprocess.Popen.communicate

    def interrupted(proc, *args, **kwargs):
        if isinstance(proc.args, list) and proc.args[-1] == marker:
            children.append(proc)
            assert proc in shell_process._active_subprocesses
            raise failure
        return communicate(proc, *args, **kwargs)

    monkeypatch.setattr(subprocess.Popen, "communicate", interrupted)
    try:
        with pytest.raises(error_type) as caught:
            git_ops.git_capture([sys.executable, "-c", "import time; time.sleep(60)", marker], timeout=timeout)
        assert caught.value is failure
        [child] = children
        assert child.poll() is not None, "an exceptional return must not leave its child running"
        assert child.stdout.closed and child.stderr.closed
        assert child not in shell_process._active_subprocesses
    finally:
        for child in children:
            if child.poll() is None:
                platform_layer.kill_process_tree(child)
                child.wait(timeout=10)
            for pipe in (child.stdout, child.stderr):
                pipe.close()
            shell_process._active_subprocesses.discard(child)


@pytest.mark.parametrize("failed_step", ["kill", "wait"])
def test_git_capture_unconfirmed_cleanup_keeps_custody_and_original_error(monkeypatch, tmp_path, failed_step, caplog):
    """A failed cleanup is not a successful exit and must not replace the caller's exception."""
    from io import StringIO
    from ouroboros import platform_layer
    from ouroboros.tools import shell_process

    failure = KeyboardInterrupt("original interruption")

    class UnconfirmedProcess:
        def poll(self):
            return self.returncode

        pid = 12345
        returncode = None
        stdin = None
        stdout = StringIO()
        stderr = StringIO()

        def communicate(self, **kwargs):
            raise failure

        def wait(self, timeout):
            raise subprocess.TimeoutExpired(["git"], timeout)

    child = UnconfirmedProcess()
    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)
    monkeypatch.setattr(git_ops.subprocess, "Popen", lambda *_a, **_k: child)

    def failed_kill(proc):
        assert proc is child
        if failed_step == "kill":
            raise PermissionError("kill unavailable")

    monkeypatch.setattr(platform_layer, "kill_process_tree", failed_kill)
    try:
        with pytest.raises(KeyboardInterrupt) as caught:
            git_ops.git_capture(["git", "status"])
        assert caught.value is failure
        assert child in shell_process._active_subprocesses
        assert not child.stdout.closed and not child.stderr.closed
        assert "unconfirmed" in caplog.text
    finally:
        shell_process._active_subprocesses.discard(child)
        child.stdout.close()
        child.stderr.close()


@pytest.mark.parametrize("outcome", ["empty_tree", "root_only", "root_unconfirmed"])
def test_git_pipe_error_waits_for_root_then_measures_tree_within_the_same_bound(monkeypatch, tmp_path, outcome):
    from contextlib import nullcontext
    from io import BytesIO

    from ouroboros import process_containment
    from ouroboros.tools import shell_process

    failure = OSError("fixture pipe read failed")
    now, calls, tracked = 100., [], set()

    class Child:
        returncode = None
        stdin, stdout, stderr = BytesIO(), BytesIO(), BytesIO()

        def communicate(self, *, timeout):
            calls.append(("read", timeout))
            raise failure

        def wait(self, *, timeout):
            nonlocal now
            calls.append(("root", timeout))
            if outcome == "root_unconfirmed":
                now += timeout
                raise subprocess.TimeoutExpired(["fixture"], timeout)
            now += 2
            self.returncode = 1
            return self.returncode

        def poll(self):
            return self.returncode

    child = Child()

    def request(proc, *, deadline):
        nonlocal now
        assert proc is child and child in tracked
        calls.append(("request", deadline))
        now += 4

    def tree(proc, *, wait):
        assert proc is child and child.returncode == 1
        calls.append(("tree", wait))
        return False if outcome == "empty_tree" else None

    clock = SimpleNamespace(monotonic=lambda: now)
    monkeypatch.setattr(process_containment, "time", clock)
    monkeypatch.setattr(git_ops, "time", clock)
    monkeypatch.setattr(shell_process, "tracked_start", lambda: nullcontext(tracked.add))
    monkeypatch.setattr(shell_process, "contained_popen", lambda *_a, **_kw: child)
    monkeypatch.setattr(shell_process, "_active_subprocesses", tracked)
    monkeypatch.setattr(shell_process, "stop_begun", lambda: False)
    monkeypatch.setattr(shell_process, "_kill_process_group", request)
    monkeypatch.setattr(shell_process, "_tree_remains", tree)

    with pytest.raises(OSError) as caught:
        git_ops._run_git_process_bounded(["fixture"], timeout=30, cwd=tmp_path, require_settled=True)
    assert caught.value is failure and failure.tree_ended is (outcome == "empty_tree")
    root_ended = outcome != "root_unconfirmed"
    assert calls == [("read", 30), ("request", 110), ("root", 6)] + ([("tree", 4)] if root_ended else [])
    assert child.stdout.closed is child.stderr.closed is child.stdin.closed is root_ended
    assert tracked == (set() if outcome == "empty_tree" else {child})


@pytest.mark.parametrize("ending", ["stop", "timeout"])
@pytest.mark.parametrize("outcome", ["empty_tree", "root_only", "root_unconfirmed", "budget_spent", "panic"])
def test_git_drain_error_preserves_interruption_and_uses_only_the_remaining_bound(monkeypatch, tmp_path, ending, outcome):
    from contextlib import nullcontext
    from io import BytesIO

    from ouroboros import config, process_containment
    from ouroboros.tools import shell_process

    now, calls, tracked = 100., [], set()
    stopped = False
    first_wait = 1 if ending == "stop" else 2
    expired = subprocess.TimeoutExpired(["fixture"], first_wait, output=b"prefix", stderr=b"first diagnostic")

    class Child:
        args = expired.cmd
        returncode = None
        stdin, stdout, stderr = BytesIO(), BytesIO(), BytesIO()

        def communicate(self, *, timeout):
            nonlocal now, stopped
            calls.append(("read", timeout))
            if len(calls) == 1:
                now += timeout
                stopped = ending == "stop"
                raise expired
            now += timeout if outcome == "budget_spent" else 2
            if outcome == "panic":
                monkeypatch.setattr(shell_process, "_panic_requested", True)
            raise OSError("fixture drain failed")

        def wait(self, *, timeout):
            nonlocal now
            calls.append(("root", timeout))
            if outcome == "root_unconfirmed":
                now += timeout
                raise subprocess.TimeoutExpired(self.args, timeout)
            now += 2
            self.returncode = 1
            return self.returncode

        def poll(self):
            return self.returncode

    child = Child()

    def request(proc, *, deadline):
        nonlocal now
        assert proc is child and child in tracked
        calls.append(("request", deadline))
        now += 3
        proc._ouroboros_kill_requested = True
        return True

    def tree(proc, *, wait):
        assert proc is child and child.returncode == 1
        calls.append(("tree", wait))
        return False if outcome == "empty_tree" else None

    clock = SimpleNamespace(monotonic=lambda: now)
    for module in (shell_process, process_containment, git_ops):
        monkeypatch.setattr(module, "time", clock)
    monkeypatch.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 1)
    monkeypatch.setattr(shell_process, "_active_subprocesses", tracked)
    monkeypatch.setattr(shell_process, "_panic_requested", False)
    monkeypatch.setattr(shell_process, "tracked_start", lambda: nullcontext(tracked.add))
    monkeypatch.setattr(shell_process, "contained_popen", lambda *_a, **_kw: child)
    monkeypatch.setattr(shell_process, "stop_begun", lambda: False)
    monkeypatch.setattr(shell_process, "_kill_process_group", request)
    monkeypatch.setattr(shell_process, "_tree_remains", tree)

    stop = (lambda: stopped) if ending == "stop" else None
    with pytest.raises(subprocess.SubprocessError) as caught:
        git_ops._run_git_process_bounded(child.args, timeout=2, cwd=tmp_path, stop=stop, require_settled=True)
    tree_ended = outcome == "empty_tree"
    assert caught.value.tree_ended is tree_ended
    if ending == "stop":
        assert isinstance(caught.value, shell_process.CommandStopped)
        assert (caught.value.output, caught.value.stderr) == ("prefix", "first diagnostic")
        assert caught.value.kill_requested is True and caught.value.exit_observed is tree_ended
    else:
        assert f"rc {git_ops.FETCH_TIMEOUT_RC}" in str(caught.value)
        assert "timed out after 2s; termination requested" in str(caught.value)
        assert "first diagnostic" in str(caught.value)
        assert (expired.output, expired.stderr) == (b"prefix", b"first diagnostic")
        assert expired.local_exit_observed is expired.tree_ended is tree_ended

    root_ended = outcome in {"empty_tree", "root_only"}
    expected = [("read", first_wait), ("request", 110 + first_wait), ("read", 7)]
    if outcome not in {"budget_spent", "panic"}:
        expected.append(("root", 5))
    if root_ended:
        expected.append(("tree", 3))
    assert calls == expected  # no second drain, termination request, or renewed wait
    assert child.stdout.closed is child.stderr.closed is child.stdin.closed is root_ended
    assert tracked == (set() if tree_ended else {child})


@pytest.mark.parametrize("chosen_git", [
    pytest.param("/fixture/System Git/bin/git", id="system"),
    pytest.param(r"Q:\Fixture App\git-standalone\cmd\git.exe", id="bundled"),
    pytest.param(None, id="no-selection"),
])
def test_supervisor_git_uses_launcher_selected_executable(monkeypatch, chosen_git):
    from contextlib import nullcontext
    from pathlib import Path

    from ouroboros import update_channels
    from ouroboros.git_selection import SELECTED_GIT_ENV
    from ouroboros.tools import shell_process

    if chosen_git is None:
        monkeypatch.delenv(SELECTED_GIT_ENV, raising=False)
    else:
        monkeypatch.setenv(SELECTED_GIT_ENV, chosen_git)
    repo = Path("fixture checkout")
    prepared_env = {"LC_ALL": "C", "GIT_OPTIONAL_LOCKS": "0"}
    monkeypatch.setattr(git_ops, "current_repo_dir", lambda: repo)
    monkeypatch.setattr(git_ops, "host_git_env", lambda: prepared_env)
    monkeypatch.setattr(update_channels, "get_rescue_git_timeout_sec", lambda: 5)
    monkeypatch.setattr(shell_process, "tracked_start", lambda: nullcontext(lambda proc: proc))
    starts = []

    def refuse_spawn(argv, **kwargs):
        starts.append((argv, kwargs))
        raise FileNotFoundError("in-memory spawn refusal")

    monkeypatch.setattr(git_ops, "subprocess", SimpleNamespace(
        Popen=refuse_spawn, PIPE=subprocess.PIPE, STDOUT=subprocess.STDOUT,
    ))
    tail = ["--no-optional-locks", "status", "--porcelain"]
    cmd = ["git", *tail]
    env = {"LC_ALL": "C", "LANG": "C"}
    assert git_ops._run_git_process_bounded(cmd, timeout=5, cwd=repo, env=env) == (
        127, "", "in-memory spawn refusal",
    )
    assert git_ops._attach_detached_head_locked("fixture-branch", "a" * 40) == (
        False, "FileNotFoundError: in-memory spawn refusal",
    )

    executable = chosen_git or "git"
    assert cmd == ["git", *tail]
    [(bounded, bounded_kwargs), (prepared, prepared_kwargs)] = starts
    assert bounded == [executable, *tail]
    assert prepared == [executable, "update-ref", "--no-deref", "--stdin"]
    assert bounded_kwargs["cwd"] == prepared_kwargs["cwd"] == str(repo)
    assert bounded_kwargs["env"] is env
    assert prepared_kwargs["env"] is prepared_env


def test_bounded_git_process_kills_tree_and_is_panic_tracked(monkeypatch):
    import ouroboros.platform_layer as platform_layer
    from ouroboros.tools import shell_process

    killed = []

    class HungProcess:
        def poll(self):
            return self.returncode

        returncode = -9
        stdin = stdout = stderr = None

        def __init__(self):
            self.pid = 12345
            self.calls = 0

        def communicate(self, input=None, timeout=None):
            assert self in shell_process._active_subprocesses
            self.calls += 1
            if self.calls == 1:
                raise subprocess.TimeoutExpired(["git", "status"], timeout)
            return "", "partial diagnostic"

    proc = HungProcess()
    from tests.test_tracked_tree_containment import fake_tree_read
    fake_tree_read(monkeypatch, proc, remains=False)
    monkeypatch.setattr(git_ops.subprocess, "Popen", lambda *_a, **_k: proc)
    monkeypatch.setattr(
        platform_layer, "kill_process_tree", lambda child: killed.append(child),
    )

    rc, stdout, stderr = git_ops._run_git_process_bounded(
        ["git", "status"], timeout=0.01,
    )

    assert rc == git_ops.FETCH_TIMEOUT_RC
    assert stdout == ""
    assert "timed out" in stderr
    assert "partial diagnostic" in stderr
    assert killed == [proc]
    assert proc not in shell_process._active_subprocesses


def test_rescue_git_capture_bounds_with_rescue_timeout(monkeypatch):
    """The rescue wrapper forwards the one settings-owned timeout authority."""
    captured = {}

    def fake_git_capture(cmd, *, timeout=None):
        captured["cmd"] = cmd
        captured["timeout"] = timeout
        return 0, "", ""

    from ouroboros import update_channels

    monkeypatch.setattr(git_ops, "git_capture", fake_git_capture)
    monkeypatch.setattr(update_channels, "get_rescue_git_timeout_sec", lambda: 321)

    rc, stdout, stderr = git_ops.rescue_git_capture(["git", "status", "--porcelain"])

    assert captured["cmd"] == ["git", "status", "--porcelain"]
    assert captured["timeout"] == 321
    assert (rc, stdout, stderr) == (0, "", "")


def test_collect_repo_sync_state_uses_rescue_bounded_capture(monkeypatch):
    """The rescue/rollback graph must go through the bounded wrapper, not the
    unbounded default: this is what actually closes #182 end to end."""
    calls = []

    def fake_rescue_git_capture(cmd):
        calls.append(cmd)
        if cmd == ["git", "rev-parse", "--abbrev-ref", "HEAD"]:
            return 0, "ouroboros", ""
        if cmd == ["git", "remote"]:
            return 0, "origin", ""
        if cmd == [
            "git", "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}",
        ]:
            return 0, "origin/ouroboros", ""
        if cmd == ["git", "log", "--oneline", "origin/ouroboros..HEAD"]:
            return 0, "", ""
        return 0, "", ""

    monkeypatch.setattr(git_ops, "rescue_git_capture", fake_rescue_git_capture)
    monkeypatch.setattr(
        git_ops, "git_capture",
        lambda cmd, **_kwargs: (_ for _ in ()).throw(
            AssertionError(f"unbounded capture escaped rescue graph: {cmd}")
        ),
    )

    git_ops._collect_repo_sync_state()

    assert ["git", "rev-parse", "--abbrev-ref", "HEAD"] in calls
    assert ["git", "status", "--porcelain"] in calls
    assert ["git", "remote"] in calls
    assert ["git", "log", "--oneline", "origin/ouroboros..HEAD"] in calls


@pytest.mark.parametrize("payload,text", [(None, False), (b"", False), (b"\x00\xff\r\n" * 40000, False),
                                          ("", True)],
                         ids=["inherit", "empty-bytes", "binary-160k", "empty-text"])
def test_git_bytes_stdin_is_a_rewound_file_until_wait_and_str_keeps_its_pipe(monkeypatch, tmp_path, payload, text):
    import os
    import stat
    from ouroboros.tools import shell_process
    from tests.test_tracked_tree_containment import fake_tree_read

    sources = []
    empty = "" if text else b""
    piped = payload if text else None  # str stays Popen's own text input; bytes are already in the file

    class Child:
        pid = 12345
        returncode = 0
        stdin = stdout = stderr = None

        def poll(self):
            return self.returncode

        def communicate(self, input=None, timeout=None):
            assert input == piped and timeout == 5.0, "a prepared file is never written again"
            assert self in shell_process._active_subprocesses
            assert not sources or not sources[0].closed
            return empty, empty

    child = Child()
    fake_tree_read(monkeypatch, child, remains=False)

    def start(_factory, _cmd, **kwargs):
        source = kwargs["stdin"]
        if payload is None or text:
            assert source == (None if payload is None else subprocess.PIPE), "None inherits; str keeps its pipe"
        else:
            sources.append(source)
            assert stat.S_ISREG(os.fstat(source.fileno()).st_mode) and source.tell() == 0
            assert os.read(source.fileno(), len(payload) + 1) == payload
        return child

    monkeypatch.setattr(shell_process, "contained_popen", start)
    assert git_ops._run_git_process_bounded(["git", "cat-file", "--batch"], timeout=5,
        cwd=tmp_path, text=text, input_data=payload) == (0, empty, empty)
    assert all(source.closed for source in sources)
    assert child not in shell_process._active_subprocesses


@pytest.mark.parametrize("stage", ["create", "write", "seek", "seek_and_close", "start", "stop", "timeout",
                                   "interrupt"])
def test_prepared_git_stdin_closes_on_failure_without_retry(monkeypatch, tmp_path, stage):
    import io
    from ouroboros import platform_layer, work_domain
    from ouroboros.tools import shell_process
    from tests.test_tracked_tree_containment import fake_tree_read

    sources, starts, killed = [], [], []
    failure = OSError("temp " + stage)

    class Source(io.BytesIO):
        def write(self, value):
            if stage == "write":
                raise failure
            return super().write(value)

        def seek(self, offset, *args):
            if stage in {"seek", "seek_and_close"}:
                raise failure
            return super().seek(offset, *args)

        def close(self):
            was_closed = self.closed
            super().close()
            if stage == "seek_and_close" and not was_closed:
                raise OSError("failed write flushes again at close")

    def temporary(**kwargs):
        if stage == "create":
            raise failure
        source = Source()
        sources.append(source)
        return source

    class Child:
        pid = 12345
        returncode = None
        stdin = stdout = stderr = None

        def poll(self):
            return self.returncode

        def communicate(self, input=None, timeout=None):
            assert input is None and not sources[0].closed
            if stage == "interrupt":
                raise KeyboardInterrupt("interrupted")
            if timeout == 5:
                raise subprocess.TimeoutExpired(["git"], timeout)
            return b"", b""  # the tail read after the kill

        def wait(self, timeout):
            assert 0 <= timeout <= 10 and not sources[0].closed  # the witness retry and drain share this allowance
            raise subprocess.TimeoutExpired(["git"], timeout)

    child = Child()
    fake_tree_read(monkeypatch, child, remains=None)

    def start(*args, **kwargs):
        starts.append(kwargs)
        if stage == "start":
            raise failure
        return child

    monkeypatch.setattr(work_domain.tempfile, "TemporaryFile", temporary)
    monkeypatch.setattr(shell_process, "contained_popen", start)
    monkeypatch.setattr(platform_layer, "kill_process_tree", lambda proc: killed.append(proc))
    if stage == "stop":
        monkeypatch.setattr(shell_process, "_panic_requested", True)
    try:
        def call():
            return git_ops._run_git_process_bounded(["git", "cat-file", "--batch"],
                                                    timeout=5, cwd=tmp_path, text=False, input_data=b"request\n")
        if stage == "interrupt":
            with pytest.raises(KeyboardInterrupt, match="interrupted"):
                call()
            assert killed == [child] and child in shell_process._active_subprocesses
        elif stage == "timeout":
            assert call()[0] == git_ops.FETCH_TIMEOUT_RC and killed == [child]
        else:
            rc, out, err = call()
            assert rc == 127 and out == b"" and err
        assert len(starts) == int(stage in {"start", "timeout", "interrupt"})
        assert all(source.closed for source in sources)
    finally:
        shell_process._active_subprocesses.discard(child)


@pytest.mark.parametrize("tree_ended", [False, True])
def test_stoppable_review_git_keeps_binary_input_and_measured_tree_end(monkeypatch, tmp_path, tree_ended):
    """The bounded reader sends no bytes to the pipe on any poll, and does not retry retirement with a fresh bound."""
    from contextlib import nullcontext

    from ouroboros import config, process_containment
    from ouroboros.tools import shell_process

    state = SimpleNamespace(now=0., stopped=False)
    clock = SimpleNamespace(monotonic=lambda: state.now)
    for module in (shell_process, process_containment):
        monkeypatch.setattr(module, "time", clock)
    monkeypatch.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 1)
    waits, requests, measurements, sources = [], [], [], []

    class Child:
        args = ["fixture"]
        returncode = stdin = stdout = stderr = None

        def communicate(self, *, timeout):  # no input argument: the child already owns its file
            waits.append(timeout)
            assert not sources[0].closed
            state.now += timeout
            self.returncode = 0  # root exit alone says nothing about the tree
            if not state.stopped:
                state.stopped = True
                raise subprocess.TimeoutExpired(self.args, timeout, output=b"first")
            return b"first and drained", b""

    child = Child()

    def spawn(_factory, _argv, *, stdin, **_opts):
        sources.append(stdin)
        assert stdin.read() == b"\0\xff\r\n"
        return child

    def retire(proc, *, deadline):
        assert proc is child and proc.returncode == 0
        measurements.append(deadline)
        return tree_ended

    def request(proc, *, deadline):
        requests.append((proc, deadline))
        return True

    monkeypatch.setattr(shell_process, "contained_popen", spawn)
    monkeypatch.setattr(shell_process, "tracked_start", lambda: nullcontext(lambda proc: proc))
    monkeypatch.setattr(shell_process, "_kill_process_group", request)
    monkeypatch.setattr(shell_process, "retire_tracked", retire)
    with pytest.raises(shell_process.CommandStopped) as raised:
        git_ops._run_git_process_bounded(child.args, timeout=30, cwd=tmp_path, text=False, input_data=b"\0\xff\r\n",
                                        require_settled=True, stop=lambda: state.stopped)
    assert waits == [1, 10] and requests == [(child, 11)] and measurements == [11]
    assert raised.value.tree_ended is raised.value.exit_observed is tree_ended
    assert raised.value.output == "first and drained" and sources[0].closed


@pytest.mark.parametrize("text", [True, False], ids=["text", "bytes"])
@pytest.mark.parametrize(
    "require_settled, tree_ended",
    [(False, False), (True, False), (True, True)],
    ids=["return-timeout", "require-unconfirmed", "require-measured"],
)
def test_git_timeout_reports_truncated_stderr_and_tree_custody(
    monkeypatch, tmp_path, text, require_settled, tree_ended,
):
    from contextlib import nullcontext

    from ouroboros import process_containment
    from ouroboros.tools import shell_process

    argv = ["fixture"]
    raw_stderr = b"  fatal: caf\xc3\xa9 \xe2\x82"
    expired = subprocess.TimeoutExpired(argv, 2, output=b"partial stdout", stderr=raw_stderr)
    now, calls, tracked = 100.0, [], set()

    class Child:
        returncode = stdin = stdout = stderr = None

        def communicate(self, *, timeout):
            nonlocal now
            calls.append(("read", timeout))
            if self.returncode is None and timeout == 2:
                now += timeout
                raise expired
            assert timeout == 10
            self.returncode = 0
            raise subprocess.TimeoutExpired(argv, timeout)

        def poll(self):
            return self.returncode

    child = Child()

    def unexpected_popen(*_args, **_kwargs):
        pytest.fail("fixture must not spawn a process")

    def spawn(_factory, cmd, *, text, **_kwargs):
        assert cmd == argv and text is expected_text
        return child

    def request(proc, *, deadline):
        assert proc is child and proc in tracked
        calls.append(("request", deadline))
        return True

    def tree(proc, *, wait):
        assert proc is child and proc.returncode == 0
        calls.append(("tree", wait))
        return False if tree_ended else None

    expected_text = text
    clock = SimpleNamespace(monotonic=lambda: now)
    for module in (shell_process, process_containment, git_ops):
        monkeypatch.setattr(module, "time", clock)
    monkeypatch.setattr(git_ops.subprocess, "Popen", unexpected_popen)
    monkeypatch.setattr(shell_process, "tracked_start", lambda: nullcontext(tracked.add))
    monkeypatch.setattr(shell_process, "_active_subprocesses", tracked)
    monkeypatch.setattr(shell_process, "_panic_requested", False)
    monkeypatch.setattr(shell_process, "stop_begun", lambda: False)
    monkeypatch.setattr(shell_process, "contained_popen", spawn)
    monkeypatch.setattr(shell_process, "_kill_process_group", request)
    monkeypatch.setattr(shell_process, "_tree_remains", tree)

    rc = git_ops.FETCH_TIMEOUT_RC
    message = "git process timed out after 2s; termination requested: fixture (fatal: caf\u00e9 \ufffd)"
    out, err = ("", message) if text else (b"", message.encode("utf-8"))
    options = dict(timeout=2, cwd=tmp_path, text=text, require_settled=require_settled)
    if require_settled:
        with pytest.raises(subprocess.SubprocessError) as caught:
            git_ops._run_git_process_bounded(argv, **options)
        assert str(caught.value) == f"fixture: normal process tree exit not proven (rc {rc}): {err}"
        assert caught.value.tree_ended is expired.tree_ended is tree_ended
    else:
        assert git_ops._run_git_process_bounded(argv, **options) == (rc, out, err)

    assert (expired.output, expired.stderr) == (b"partial stdout", raw_stderr)
    assert expired.local_exit_observed is tree_ended
    assert calls == [("read", 2), ("request", 112), ("read", 10), ("tree", 10)]
    assert tracked == (set() if tree_ended else {child})
