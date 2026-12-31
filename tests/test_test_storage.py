"""Real consumers of the #1908 result/scratch separation (not a disk benchmark)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from ouroboros.test_evidence import diagnostic_directory
from ouroboros.test_environment import declare_scratch, retain_tree
from tests._shared import suite_python

REPO = Path(__file__).resolve().parents[1]


def _safe(tmp_path, command, *, keep=False, evidence=None):
    evidence = evidence or diagnostic_directory(tmp_path / "evidence", "storage-" + tmp_path.name)
    result = subprocess.run([sys.executable, "-I", "-S", str(REPO / "scripts/safe_test.py"),
                             "--temp-parent", "/tmp" if os.name == "posix" else str(tmp_path),
                             "--evidence-dir", str(evidence), *(["--keep"] if keep else []),
                             "--", *command], cwd=REPO, capture_output=True, text=True, timeout=120)
    paths = [Path(line.split(" ", 1)[1]) for line in result.stderr.splitlines()
             if line.startswith("SAFE_TEST_EVIDENCE ")]
    return result, paths[-1] if paths else None


def test_safe_test_registered_private_copy_routes_implicit_evidence_to_task_store(tmp_path, monkeypatch):
    from ouroboros import artifacts, subagent_worktrees

    data = tmp_path / "data"
    temp_parent = tmp_path / "temp"
    data.mkdir()
    temp_parent.mkdir()
    task_id = "safe-test-copy-task"
    subagent_worktrees._put_record({"path": str(REPO), "task_id": task_id}, data)
    env = os.environ.copy()
    env["OUROBOROS_DATA_DIR"] = str(data)
    env.pop("OUROBOROS_TEST_EVIDENCE_ROOT", None)
    monkeypatch.delenv("OUROBOROS_TEST_EVIDENCE_ROOT", raising=False)
    result = subprocess.run(
        [sys.executable, "-I", "-S", str(REPO / "scripts" / "safe_test.py"),
         "--temp-parent", str(temp_parent), "--", sys.executable, "-c", "print('TASK_OWNED_EVIDENCE')"],
        cwd=REPO, env=env, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    evidence = Path(next(line.split(" ", 1)[1] for line in result.stderr.splitlines()
                         if line.startswith("SAFE_TEST_EVIDENCE ")))
    expected = artifacts.task_artifact_dir_path(data, task_id) / "source_handles" / "test-evidence"
    assert evidence.is_relative_to(expected)
    assert b"TASK_OWNED_EVIDENCE" in next(evidence.glob("command-*/stdout.bin")).read_bytes()


@pytest.mark.parametrize("locator", ["owner_data_root", "default_data_root"])
def test_safe_test_routes_private_copy_evidence_without_data_dir(tmp_path, monkeypatch, locator):
    """When claudexord strips OUROBOROS_DATA_DIR and supplies OUROBOROS_OWNER_DATA_ROOT, or a shell sets
    neither and the data root is the launchers' default, implicit safe_test private-copy evidence routing
    still reaches the task store."""
    from ouroboros import artifacts, subagent_worktrees

    home = tmp_path / "home"
    data = tmp_path / "owner_data" if locator == "owner_data_root" else home / "Ouroboros" / "data"
    temp_parent = tmp_path / "temp"
    data.mkdir(parents=True)
    temp_parent.mkdir()
    task_id = "safe-test-owner-locator-task"
    subagent_worktrees._put_record({"path": str(REPO), "task_id": task_id}, data)
    env = os.environ.copy()
    env.pop("OUROBOROS_DATA_DIR", None)
    env.pop("OUROBOROS_APP_ROOT", None)
    env.pop("OUROBOROS_TEST_EVIDENCE_ROOT", None)
    env.pop("OUROBOROS_OWNER_DATA_ROOT", None)
    if locator == "owner_data_root":
        env["OUROBOROS_OWNER_DATA_ROOT"] = str(data)
    else:
        env["HOME"] = env["USERPROFILE"] = str(home)
    monkeypatch.delenv("OUROBOROS_TEST_EVIDENCE_ROOT", raising=False)
    # Run safe_test.py from a subprocess that unsets OUROBOROS_DATA_DIR itself, bypassing
    # conftest._isolated_child_env's automatic injection of the outer pytest data root.
    launcher = (
        "import os, subprocess, sys; "
        "e = dict(os.environ); e.pop('OUROBOROS_DATA_DIR', None); e.pop('OUROBOROS_APP_ROOT', None); "
        "raise SystemExit(subprocess.run(sys.argv[1:], env=e).returncode)"
    )
    result = subprocess.run(
        [sys.executable, "-c", launcher, sys.executable, "-I", "-S", str(REPO / "scripts" / "safe_test.py"),
         "--temp-parent", str(temp_parent), "--", sys.executable, "-c",
         "import os; print('LOCATOR_EVIDENCE', 'OUROBOROS_OWNER_DATA_ROOT' in os.environ)"],
        cwd=REPO, env=env, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    evidence = Path(next(line.split(" ", 1)[1] for line in result.stderr.splitlines()
                         if line.startswith("SAFE_TEST_EVIDENCE ")))
    expected = artifacts.task_artifact_dir_path(data, task_id) / "source_handles" / "test-evidence"
    assert evidence.is_relative_to(expected)
    out = next(evidence.glob("command-*/stdout.bin")).read_bytes()
    assert b"LOCATOR_EVIDENCE False" in out


@pytest.mark.parametrize("red,keep", [(False, False), (True, False), (False, True)])
def test_known_pytest_scratch_released_with_complete_raw_output_and_diagnostics(tmp_path, red, keep):
    probe = tmp_path / "probe"
    probe.mkdir()
    (probe / "test_probe.py").write_text('''import os, pathlib, sys
from ouroboros.test_evidence import diagnostic_directory

def test_probe(tmp_path):
    (tmp_path / 'reproducible.bin').write_bytes(b'x' * 3_000_000)
    out = diagnostic_directory(tmp_path / 'evidence', 'declared')
    (out / 'screenshot.png').write_bytes(b'fake-png-diagnostic')
    (out / 'state.json').write_text('{"at":"assertion"}')
    print('STDOUT_HEAD' + 'o' * 100_000 + 'STDOUT_TAIL', flush=True)
    sys.stderr.write('STDERR_HEAD' + 'e' * 100_000 + 'STDERR_TAIL\\n')
    assert ''' + str(not red) + "\n", encoding="utf-8")
    args = [suite_python(), "-m", "pytest", "-p", "tests.conftest", "--rootdir", str(probe),
            "--confcutdir", str(probe), "-o", "addopts=", "-q", "-s", str(probe)]
    result, evidence = _safe(tmp_path, args, keep=keep)
    assert result.returncode == int(red), result.stderr
    record = json.loads((evidence / "result.json").read_text())
    root = Path(record["scratch"])
    if keep:  # debug retention holds even a passed test's folder, from the command's start
        assert next(root.glob("b*/t/test_probe*/reproducible.bin")).stat().st_size == 3_000_000
        import shutil
        shutil.rmtree(root)  # this test's own new ended root
    assert not root.exists(), record
    assert bool(record["cleanup"]["released"]) is not keep and record["containment_error"] == ""
    raw = next(evidence.glob("command-*/stdout.bin")).read_bytes()
    err = next(evidence.glob("command-*/stderr.bin")).read_bytes()
    assert b"STDOUT_HEAD" + b"o" * 100_000 + b"STDOUT_TAIL" in raw
    assert b"STDERR_HEAD" + b"e" * 100_000 + b"STDERR_TAIL" in err
    assert next(evidence.glob("declared/*/screenshot.png")).read_bytes() == b"fake-png-diagnostic"
    assert json.loads(next(evidence.glob("declared/*/state.json")).read_text()) == {"at": "assertion"}
    assert (evidence / "source/source.json").is_file()
    assert list(evidence.glob("pytest-*/results.json")), "post-test CI consumer lost its projection"


@pytest.mark.parametrize("keep", [False, True])
def test_arbitrary_unique_command_content_and_debug_are_not_declared_garbage(tmp_path, keep):
    code = "import pathlib,os; pathlib.Path(os.environ['HOME'],'unique').write_text('work'); raise SystemExit(7)"
    result, evidence = _safe(tmp_path, [sys.executable, "-c", code], keep=keep)
    assert result.returncode == 7
    record = json.loads((evidence / "result.json").read_text())
    root = Path(record["scratch"])
    assert (root / "home/unique").read_text() == "work"
    assert not record["containment_error"]
    assert (record["retention_reason"] == "debug retention") == keep
    # These are this test's new ended roots; preserve the needed unique bytes
    # before explicitly discarding our synthetic input, never scan old roots.
    (evidence / "unique.txt").write_bytes((root / "home/unique").read_bytes())
    import shutil
    shutil.rmtree(root)


def test_explicit_env_keeps_outer_containment_membership(monkeypatch):
    from tests.conftest import _isolated_child_env
    # Upper case: Windows stores every environment name upper-cased.
    monkeypatch.setenv("OURO_PROC_CONTAINER_OUTER_PROBE", "1")
    assert _isolated_child_env({})["OURO_PROC_CONTAINER_OUTER_PROBE"] == "1"
    assert _isolated_child_env({"OUROBOROS_TEST_EVIDENCE_ROOT": "/selected"})["OUROBOROS_TEST_EVIDENCE_ROOT"] == "/selected"


def test_controller_signatures_survive_a_bounded_preview(tmp_path):
    from ouroboros.preflight_runner import _controller_diagnostics, _classify_pass_result
    from ouroboros.test_evidence import preview_file
    line = b"[gw2] pytest-timeout callback invoked (300s) while running 't.py::test_x'; worker subsequently lost\n"
    (tmp_path / 'stdout.bin').write_bytes(b'H' * 300_000 + b'\n[gw2] node down: crashed\n' + line + b'T' * 300_000)
    (tmp_path / 'stderr.bin').write_bytes(b'+++++ Timeout +++++\n')
    preview = preview_file(tmp_path / 'stdout.bin')
    assert '[gw2]' not in preview
    output = _controller_diagnostics(tmp_path) + preview
    verdict = _classify_pass_result('parallel', 1, output, 8000, parallel=True)
    # The crash label and the controller's readable timeout line survive the cut. Neither that line nor a
    # banner names the cause: only the pass's own recorded crash rows do (tests/test_preflight_runner.py).
    assert 'PARALLEL_WORKER_CRASH' in verdict and 'callback invoked (300s)' in verdict
    assert 'nothing recorded why' in verdict and 'Do NOT mark' not in verdict


@pytest.mark.parametrize("held", ["nested", "unreadable", "root"])
def test_retention_keeps_only_its_own_folder_and_never_unknown_siblings_or_links(tmp_path, held):
    from ouroboros.safe_test_supervisor import release_scratch
    from ouroboros.test_environment import RETENTION_MARKER
    from tests._shared import retire_synthetic_retention

    if held == "unreadable" and (os.name == "nt" or os.geteuid() == 0):
        pytest.skip("needs a directory this user cannot list")
    run = tmp_path / "run"  # a finished battery: two tests of one worker, a session root, data nobody declared
    (run / "b0").mkdir(parents=True)
    declare_scratch(run / "b0", "pytest-basetemp")
    worker = run / "b0" / "t" / "popen-gw0"
    test, sibling, session, unknown = worker / "test_held0", worker / "test_other0", run / "p1", run / "unknown"
    (test / "deep").mkdir(parents=True)
    for path in (sibling, session, unknown):
        path.mkdir(parents=True)
    declare_scratch(session, "pytest-session")
    for path in (test / "work", sibling / "work", session / "work", unknown / "work"):
        path.write_text("bytes")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "target").write_text("not ours")
    (run / "link").symlink_to(outside, target_is_directory=True)  # a link is unknown data at the top, gone as a link below
    (worker / "link").symlink_to(outside, target_is_directory=True)
    sealed = test / "deep" / "sealed"
    sealed.mkdir()
    marked = {"nested": test / "deep", "root": run}.get(held)
    if marked is not None:
        retain_tree(marked, "unconfirmed child")
    else:
        sealed.chmod(0)
    try:
        result = release_scratch(run)
        assert result["retained"] == [str(run)]
        assert (test / "work").is_file(), "the test's processes work anywhere in its folder"
        assert (unknown / "work").is_file() and (run / "link").is_symlink() and (outside / "target").is_file()
        assert (run / "b0" / "OUROBOROS_TEST_SCRATCH.txt").is_file(), "what the kept folder lives in stays declared"
        if held == "root":
            assert result["released"] == [] and (sibling / "work").is_file() and (session / "work").is_file()
            assert "retention marker" in result["reason"]
        else:
            assert not sibling.exists() and not session.exists() and not (worker / "link").is_symlink()
            assert {str(sibling), str(session), str(worker / "link")} == set(result["released"])
            assert "reason" not in result and not (run / RETENTION_MARKER).exists(), "one marker kept the whole run"
        kept = [str(run)] if held == "root" else [str(test)]
        assert [row["path"] for row in result["kept"]] == kept
        if marked is not None:
            assert result["kept"][0]["reasons"] == ["unconfirmed child"]
    finally:
        sealed.chmod(0o700)
        if marked is not None:  # this marker models an unknown process; the fixture spawned none
            assert retire_synthetic_retention(marked, "unconfirmed child")



@pytest.mark.parametrize("case", ["plain", "kept", "linked", "unreadable", "linked root"])
def test_empty_defaults_go_only_through_unlinked_folders_of_the_run(tmp_path, monkeypatch, case):
    """#5072: the final removal of the launcher's empty defaults reads every folder from the run's root down to each
    one (``_linked``: a symlink or a Windows junction); one reached through a link, or whose metadata cannot be read,
    is not this run's to touch. The link and the refusal are simulated by metadata alone: no link is made, and a spy
    records each removal instead of making it."""
    from ouroboros import safe_test_supervisor, test_environment
    from ouroboros.test_environment import RETENTION_MARKER, isolated_environment
    from tests._shared import retire_synthetic_retention

    run = tmp_path / "run"
    run.mkdir()
    run = run.resolve()  # the root release_scratch's own defaults are spelled under
    isolated_environment(run, REPO, source={})  # the launcher's empty defaults, as a finished run leaves them
    away = {"linked": run / "cache", "unreadable": run / "cache", "linked root": run}.get(case)
    real_linked, removed = test_environment._linked, []

    def linked(path):
        if Path(path) == away:
            if case == "unreadable":
                raise PermissionError("metadata refused")
            return True
        return real_linked(path)

    monkeypatch.setattr(safe_test_supervisor, "_linked", linked)
    walked = []
    if case == "linked root":  # spies: a root that is not its own folder is neither walked nor released
        for name in ("retained_folders", "release_except_retained", "isolated_environment"):
            monkeypatch.setattr(safe_test_supervisor, name, lambda *args, _name=name, **kwargs: walked.append(_name))
    if case == "kept":
        assert retain_tree(run / "home", "a test's own report")
    real_rmdir = os.rmdir
    monkeypatch.setattr(os, "rmdir", lambda path: removed.append(Path(path)) or (
        real_rmdir(path) if away is None else None))
    try:
        result = safe_test_supervisor.release_scratch(run)
    finally:
        monkeypatch.setattr(os, "rmdir", real_rmdir)
        if case == "kept":  # this marker models a test's report; no process of this test reads it
            kept = (run / "home" / RETENTION_MARKER).is_file()
            assert retire_synthetic_retention(run / "home", "a test's own report")
    if case == "plain":
        assert result["retained"] == [] and not run.exists()
        assert {run / "home", run / "cache" / "uv", run} <= set(removed) and removed[-1] == run
    elif case == "kept":
        assert kept and result["retained"] == [str(run)] and (run / "home").is_dir()
    elif case == "linked root":
        assert removed == [] and walked == [] and "kept" not in result
        assert result == {"released": [], "retained": [str(run)], "reason": safe_test_supervisor._ROOT_UNCONFIRMED}
    else:
        assert {run / "home", run} <= set(removed), "the rest of the run's empty defaults still go"
        assert not [path for path in removed if path == away or away in path.parents], removed
        assert (run / "cache" / "uv").is_dir() and result["retained"] == [str(run)]


def _repo(root, source):
    root.mkdir()
    (root / "tests").mkdir()
    (root / "tests/test_probe.py").write_text(source, encoding="utf-8")
    for args in (["init"], ["add", "."], ["-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                                             "commit", "-qm", "fixture"]):
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)
    return root


@pytest.mark.parametrize("red", [False, True], ids=["passing-lane", "failing-lane"])
def test_git_remove_timeout_preserves_completed_gate_and_raw_evidence(tmp_path, monkeypatch, capsys, red):
    from ouroboros import preflight_runner
    from tests._shared import retire_synthetic_gate_hold
    from ouroboros.test_environment import RETENTION_MARKER

    source = f"def test_probe():\n    print('completed lane')\n    assert {not red}\n"
    repo = _repo(tmp_path.resolve() / "repo", source)
    (repo / "input.bin").write_bytes(b"unique input")
    root = tmp_path.resolve() / "gate"
    root.mkdir()
    monkeypatch.setattr(preflight_runner, "gate_root", lambda **kwargs: root)
    monkeypatch.delenv("OUROBOROS_PREFLIGHT_KEEP", raising=False)
    remove = ["git", "worktree", "remove", "--force", str(root / "repo")]
    real_run = subprocess.run
    timeout = subprocess.TimeoutExpired(remove, 30)
    # The exact removal keeps its own words; a timeout is never read as success and is not asked for again.
    reason = f"git worktree removal failed: TimeoutExpired: {timeout}"

    def timeout_on_remove(command, *args, **kwargs):
        if command == remove and kwargs.get("cwd") == str(repo) and kwargs.get("timeout") is not None:
            raise timeout
        return real_run(command, *args, **kwargs)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(subprocess, "run", timeout_on_remove)
            verdict = preflight_runner.run_hermetic_pytest(
                repo, pytest_args=["tests", "-q", "-s"], phase="pre_commit", timeout=60)
        stderr = capsys.readouterr().err
        evidence = Path(next(line.removeprefix("PREFLIGHT_EVIDENCE ") for line in stderr.splitlines()
                             if line.startswith("PREFLIGHT_EVIDENCE ")))
        record = json.loads((evidence / "result.json").read_text(encoding="utf-8"))
        if red:
            assert verdict and "pass, exit 1" in verdict
        else:
            assert verdict is None
        assert record["verdict"] == verdict
        [lane] = [lane for lane in record["lanes"] if lane["lane"] == "pytest"]
        assert (record["execution"], lane["returncode"], lane["containment_error"]) == ("executed", int(red), "")
        assert record["cleanup"] == "retained" and reason == record["retention_reason"]
        assert record["kept"] == [{"path": str(root), "reasons": [reason]}]
        assert "PREFLIGHT_RETAINED" in stderr and reason in stderr
        assert (root / RETENTION_MARKER).read_text(encoding="utf-8").splitlines() == [reason]
        assert (root / "repo" / "input.bin").read_bytes() == b"unique input"
        assert (evidence / "source/untracked/input.bin").read_bytes() == b"unique input"
        assert b"completed lane" in next(evidence.glob("pytest-*/stdout.bin")).read_bytes()
    finally:
        retire_synthetic_gate_hold(repo, root, reason)


@pytest.mark.parametrize("red", [False, True])
def test_native_ctxless_green_red_keep_full_source_and_logs(tmp_path, capsys, red):
    from ouroboros.preflight_runner import run_hermetic_pytest
    repo = _repo(tmp_path / "repo", "def test_probe():\n    print('NATIVE_HEAD' + 'x' * 100_000 + 'NATIVE_TAIL')\n    assert " + str(not red) + "\n")
    (repo / "admitted-input.bin").write_bytes(b'untracked\x00exact')
    # A second dirty tracked version must survive, not merely its initial HEAD.
    with (repo / "tests/test_probe.py").open("a") as stream:
        stream.write("\n# dirty input\n")
    result = run_hermetic_pytest(repo, pytest_args=["tests", "-q", "-s"], timeout=60, max_output=300)
    assert (result is not None) == red, result
    captured = capsys.readouterr()
    evidence = Path(next(line.split(" ", 1)[1] for line in captured.err.splitlines()
                         if line.startswith("PREFLIGHT_EVIDENCE ")))
    record = json.loads((evidence / "result.json").read_text())
    assert not Path(record["scratch"]).exists()
    assert b"NATIVE_HEAD" + b"x" * 100_000 + b"NATIVE_TAIL" in next(evidence.glob("pytest-*/stdout.bin")).read_bytes()
    assert (evidence / "source/untracked/admitted-input.bin").read_bytes() == b'untracked\x00exact'
    assert b"dirty input" in (evidence / "source/candidate.diff").read_bytes()


def test_native_debug_keep_holds_the_root_before_any_test_runs(tmp_path, monkeypatch, capsys):
    from ouroboros import preflight_runner
    from tests._shared import _retain_gate_source, retire_synthetic_gate_hold
    repo = _repo(tmp_path / "repo", "import os, pathlib\ndef test_probe():\n    assert (pathlib.Path("
                 "os.environ['OUROBOROS_TEST_TEMP_ROOT']) / 'OUROBOROS_RETAINED.txt').is_file()\n")
    monkeypatch.setenv("OUROBOROS_PREFLIGHT_KEEP", "1")
    allocate, root = preflight_runner.gate_root, None

    def capture_root(**kwargs):
        nonlocal root
        root = allocate(**kwargs)
        return root

    monkeypatch.setattr(preflight_runner, "gate_root", capture_root)
    try:
        verdict = preflight_runner.run_hermetic_pytest(repo, pytest_args=["tests", "-q"], timeout=60)
        evidence = Path(next(line.split(" ", 1)[1] for line in capsys.readouterr().err.splitlines()
                             if line.startswith("PREFLIGHT_EVIDENCE ")))
        assert root == Path(json.loads((evidence / "result.json").read_text())["scratch"])
        assert verdict is None, verdict
        assert retire_synthetic_gate_hold(repo, root, "explicit preflight debug retention")
    finally:
        if root is not None:
            _retain_gate_source(tmp_path, root)
    shutil.rmtree(root)  # this test's own new ended root


def test_native_timeout_preserves_obtained_output(tmp_path, capsys):
    from ouroboros.preflight_runner import run_hermetic_pytest
    repo = _repo(tmp_path / "repo", "import time\ndef test_hang():\n    print('LAST_TEST_BEFORE_TIMEOUT', flush=True)\n    time.sleep(120)\n")
    result = run_hermetic_pytest(repo, pytest_args=["tests", "-q", "-s"], timeout=2)
    assert "timed out" in result and "LAST_TEST_BEFORE_TIMEOUT" in result
    evidence = Path(next(line.split(" ", 1)[1] for line in capsys.readouterr().err.splitlines()
                         if line.startswith("PREFLIGHT_EVIDENCE ")))
    assert b"LAST_TEST_BEFORE_TIMEOUT" in next(evidence.glob("pytest-*/stdout.bin")).read_bytes()
    assert json.loads(next(evidence.glob("pytest-*/result.json")).read_text())["returncode"] is None


@pytest.mark.skipif(os.name == "nt", reason="POSIX detached child/stdio witness")
def test_direct_exit_reaps_descendant_before_log_read_and_release(tmp_path):
    marker = diagnostic_directory(tmp_path, "storage-descendant") / "child.pid"
    code = ("import os,subprocess,sys; subprocess.Popen([sys.executable,'-c',"
            f"\"import os,time;open({str(marker)!r},'w').write(str(os.getpid()));time.sleep(120)\"]); "
            "print('DIRECT_EXIT',flush=True)")
    started = time.monotonic()
    result, evidence = _safe(tmp_path, [sys.executable, "-c", code])
    assert result.returncode == 0, result.stderr
    assert time.monotonic() - started < 30, "waited for pipe EOF instead of direct process exit/reap"
    record = json.loads((evidence / "result.json").read_text())
    assert record["containment_error"] == "" and not Path(record["scratch"]).exists()
    if marker.exists():
        from ouroboros.platform_layer import pid_is_alive
        from ouroboros.process_containment import pid_is_zombie
        pid = int(marker.read_text())
        assert not pid_is_alive(pid) or pid_is_zombie(pid)


def test_evidence_failure_retains_source_without_changing_test_verdict(tmp_path, monkeypatch, capsys):
    from ouroboros import preflight_runner, test_evidence
    repo = _repo(tmp_path / "repo", "def test_probe():\n    assert True\n")
    original = test_evidence.write_record
    def broken(path, value):
        if Path(path).name == 'result.json' and 'verdict' in value:
            raise OSError('controlled export failure')
        return original(path, value)
    monkeypatch.setattr(test_evidence, "write_record", broken)
    assert preflight_runner.run_hermetic_pytest(repo, pytest_args=["tests", "-q"], timeout=60) is None
    text = capsys.readouterr().err
    evidence = Path(next(line.split(" ", 1)[1] for line in text.splitlines() if line.startswith("PREFLIGHT_EVIDENCE ")))
    assert evidence.is_dir(), "the observed execution's remaining diagnostics stay addressable"
    assert 'PREFLIGHT_EVIDENCE_INCOMPLETE' in text
    # The retained worktree is discoverable through Git as well as the marker.
    worktrees = subprocess.check_output(['git', 'worktree', 'list', '--porcelain'], cwd=repo, text=True)
    # Git prints C:/... on Windows: compare the resolved paths, never the spellings.
    scratch = [path for path in (Path(line.removeprefix('worktree ')) for line in worktrees.splitlines()
                                 if line.startswith('worktree ')) if path.resolve() != repo.resolve()]
    assert len(scratch) == 1 and (scratch[0].parent / 'OUROBOROS_RETAINED.txt').is_file()
    # Synthetic negative cleanup after asserting process outcome and preserving
    # its complete source/logs. This test alone created this exact registration.
    subprocess.run(['git', 'worktree', 'remove', '--force', str(scratch[0])], cwd=repo, check=True)
    import shutil
    shutil.rmtree(scratch[0].parent)


@pytest.mark.parametrize('module', ['tests.fixtures_e2e_cancellation', 'tests.system_e2e.harness'])
def test_fixture_transport_clones_keep_history_refs_and_independent_objects(tmp_path, monkeypatch, module):
    import importlib
    producer = importlib.import_module(module)
    source = _repo(tmp_path / 'source', 'def test_ok():\n    assert True\n')
    def git(root, *args):
        return subprocess.check_output(['git', *args], cwd=root).decode().strip()
    first = git(source, 'rev-parse', 'HEAD')
    git(source, 'tag', 'fixture-v1', first)
    git(source, 'branch', 'other-history', first)
    for index in range(3):
        (source / 'probe.txt').write_text(str(index))
        git(source, 'add', '.')
        git(source, '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid',
            'commit', '-qm', f'fixture-{index}')
    expected = git(source, 'rev-list', 'HEAD')
    destination = tmp_path / 'destination'
    destination.mkdir()
    monkeypatch.setattr(producer, 'REPO_ROOT', source)
    clone = producer.clone_repo(destination)
    assert git(clone, 'rev-list', 'HEAD') == expected
    assert git(clone, 'rev-parse', 'refs/tags/fixture-v1') == first
    assert git(clone, 'rev-parse', 'HEAD~3') == first
    assert not (clone / '.git/objects/info/alternates').exists()
    assert (clone / '.git/shallow').exists() is False
    # This existing fixture deliberately removes origin and its remote refs.
    assert git(clone, 'for-each-ref', 'refs/remotes') == ''
    moved = tmp_path / 'source-not-available'
    source.rename(moved)
    try:
        assert git(clone, 'rev-list', 'HEAD') == expected
        git(clone, 'reset', '--hard', first)
        assert git(clone, 'rev-parse', 'HEAD') == first
    finally:
        moved.rename(source)


def test_failed_containment_setup_never_reexecutes_the_command(tmp_path, monkeypatch):
    from ouroboros import safe_test_supervisor as owner
    root = tmp_path / 'new-boundary'
    root.mkdir()
    calls = []
    class BrokenContainer:
        token = 'OURO_PROC_CONTAINER_fixture'

        def spawn(self, command, **kwargs):
            calls.append('spawn')
            raise OSError('setup failed after possible creation')
        def reap(self):
            calls.append('reap')
            return 'setup outcome unknown'
        def close(self):
            calls.append('close')
    monkeypatch.setattr(owner, 'ProcessContainer', lambda **_options: BrokenContainer())
    try:
        assert owner.main(root, REPO, [sys.executable, '-c', 'raise RuntimeError("must not run")']) == 2
        assert calls == ['spawn', 'reap', 'close']
        assert (root / 'OUROBOROS_RETAINED.txt').is_file()
    finally:
        # BrokenContainer is a no-spawn synthetic owner, not a real leftover.
        (root / 'OUROBOROS_RETAINED.txt').unlink(missing_ok=True)


def test_stdlib_launcher_refuses_pending_adoption_before_package_import(tmp_path):
    import shutil
    repo = tmp_path / 'cold-copy'
    (repo / 'scripts').mkdir(parents=True)
    (repo / 'ouroboros').mkdir()
    (repo / '.git').mkdir()
    shutil.copyfile(REPO / 'scripts/safe_test.py', repo / 'scripts/safe_test.py')
    shutil.copyfile(REPO / 'ouroboros/test_environment.py', repo / 'ouroboros/test_environment.py')
    # The stdlib helper parses defaults only during execution, not this refusal.
    (repo / '.git/ouroboros-body-adoption').write_text('not-a-real-switch')
    marker = tmp_path / 'import-ran'
    (repo / 'ouroboros/__init__.py').write_text(f'from pathlib import Path\nPath({str(marker)!r}).write_text("ran")\n')
    result = subprocess.run([sys.executable, '-I', '-S', str(repo / 'scripts/safe_test.py'),
                             '--temp-parent', '/tmp' if os.name == 'posix' else str(tmp_path),
                             '--', sys.executable, '-c', 'print("must-not-run")'], capture_output=True, text=True)
    assert result.returncode == 2 and 'pending body adoption' in result.stderr
    assert not marker.exists() and not list((repo / 'ouroboros').glob('__pycache__/*'))


def test_nested_safe_test_retains_inner_evidence_after_outer_release(tmp_path):
    probe = tmp_path / 'probe'
    probe.mkdir()
    temp_parent = '/tmp' if os.name == 'posix' else str(tmp_path)
    (probe / 'test_nested.py').write_text(f'''import os, subprocess, sys
from pathlib import Path

def test_nested():
    run = subprocess.run([sys.executable, '-I', '-S', {str(REPO / 'scripts/safe_test.py')!r},
        '--temp-parent', {temp_parent!r}, '--', sys.executable, '-c', 'print("INNER_EVIDENCE_TAIL")'],
        capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    print(run.stderr, flush=True)
''')
    result, evidence = _safe(tmp_path, [suite_python(), '-m', 'pytest', '-p', 'tests.conftest',
        '--rootdir', str(probe), '--confcutdir', str(probe), '-o', 'addopts=', '-q', '-s', str(probe)])
    assert result.returncode == 0, result.stdout + result.stderr
    record = json.loads((evidence / 'result.json').read_text())
    assert not Path(record['scratch']).exists()
    inner = [path for path in evidence.glob('run-*') if (path / 'result.json').is_file()]
    assert len(inner) == 1
    assert b'INNER_EVIDENCE_TAIL' in next(inner[0].glob('command-*/stdout.bin')).read_bytes()
    assert not Path(json.loads((inner[0] / 'result.json').read_text())['scratch']).exists()


@pytest.mark.skipif(os.name == 'nt', reason='POSIX SIGKILL interruption witness')
@pytest.mark.parametrize('stage', ['launcher', 'supervisor'])
def test_hard_interruption_retains_scratch_and_partial_evidence(tmp_path, stage):
    from ouroboros.process_containment import ProcessContainer, MARKER_MEMBER, pid_marker_state
    from ouroboros.platform_layer import force_kill_pid
    import shutil
    evidence_parent = diagnostic_directory(tmp_path / 'evidence', 'interrupted-' + tmp_path.name)
    output = (evidence_parent / 'launcher.log').open('wb')
    container = ProcessContainer()
    command = [sys.executable, '-I', '-S', str(REPO / 'scripts/safe_test.py'),
        '--temp-parent', '/tmp', '--evidence-dir', str(evidence_parent), '--', sys.executable,
        '-c', 'import time; print("INTERRUPT_STARTED", flush=True); time.sleep(120)']
    proc = container.spawn(command, cwd=REPO, stdout=output, stderr=subprocess.STDOUT)
    root = None
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            owners = list(evidence_parent.glob('run-*/owner.json'))
            if owners:
                evidence = owners[0].parent
                logs = list(evidence.glob('command-*/stdout.bin'))
                if logs and b'INTERRUPT_STARTED' in logs[0].read_bytes():
                    break
            time.sleep(.02)
        else:
            pytest.fail('command did not reach the observed interruption point')
        owner = json.loads(owners[0].read_text())
        root = Path(owner['scratch'])
        pid = proc.pid if stage == 'launcher' else owner['supervisor_pid']
        assert pid_marker_state(pid, container._token) == MARKER_MEMBER
        force_kill_pid(pid)
        proc.wait(timeout=10)
        assert container.reap() == ''
        assert root.exists(), 'a hard-killed owner cannot attest completed cleanup'
        assert b'INTERRUPT_STARTED' in logs[0].read_bytes()
        assert not (evidence / 'result.json').exists(), 'do not fabricate a terminal result'
    finally:
        assert container.reap() == ''
        container.close()
        proc.wait(timeout=10)
        output.close()
        # Only this controlled test's root; full partial evidence already lives
        # outside it and its own measured container has now proven teardown.
        if root is not None:
            shutil.rmtree(root)


# A Ctrl-C consumer shaped like scripts/run_tests.py: its final line comes only after its own cleanup.
_INT_CONSUMER = '''import os, signal, sys, time
from pathlib import Path
def stop(_signum, _frame):
    print("CONSUMER_INTERRUPTED", flush=True)
    time.sleep(float(sys.argv[2]))
    print("=== consumer: exit 130", flush=True)
    sys.exit(130)
signal.signal(signal.SIGINT, stop)
ready = Path(sys.argv[1])
ready.with_suffix(".pending").write_text(str(os.getpid()))
ready.with_suffix(".pending").replace(ready)
time.sleep(120)
'''


@pytest.mark.skipif(os.name == 'nt', reason='POSIX INT export window; Windows keeps Job teardown')
@pytest.mark.parametrize('cleanup', [0, 60])  # inside the owner's 10 s INT window, or far beyond it
def test_ctrl_c_window_records_an_outer_cut_and_never_a_completion(tmp_path, cleanup):
    from ouroboros import platform_layer as pl
    from ouroboros.process_containment import ProcessContainer
    evidence_parent = diagnostic_directory(tmp_path / 'evidence', f'int-window-{cleanup}')
    ready = evidence_parent / 'ready'
    container = ProcessContainer()
    with (evidence_parent / 'launcher.log').open('wb') as output:
        proc = container.spawn([sys.executable, '-I', '-S', str(REPO / 'scripts/safe_test.py'), '--temp-parent', '/tmp',
                                '--evidence-dir', str(evidence_parent), '--', sys.executable, '-c', _INT_CONSUMER,
                                str(ready), str(cleanup)], cwd=REPO, stdout=output, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 60
            while not ready.exists() and proc.poll() is None and time.monotonic() < deadline:
                time.sleep(.02)
            assert ready.exists(), (evidence_parent / 'launcher.log').read_text()
            assert pl.signal_pid(proc.pid, signal.SIGINT)
            code = proc.wait(timeout=60)
        finally:
            assert container.reap() == ''
            container.close()
    [run] = [path for path in evidence_parent.glob('run-*') if (path / 'result.json').exists()]
    record = json.loads((run / 'result.json').read_bytes())
    command = json.loads(next(run.glob('command-*/result.json')).read_bytes())
    raw = next(run.glob('command-*/stdout.bin')).read_bytes()
    log = (evidence_parent / 'launcher.log').read_text()
    # Interrupted is never a success, whether or not the consumer finished its own cleanup.
    assert (code, record['returncode'], record['stopped']) == (130, 130, 'signal 2'), log
    assert b'CONSUMER_INTERRUPTED' in raw and command['interrupt_escalation'] == record['interrupt_escalation']
    if cleanup:
        assert record['interrupt_escalation'].endswith('its own completion is unconfirmed'), record
        assert 'SAFE_TEST_INTERRUPT_ESCALATED' in log and command['returncode'] == -signal.SIGTERM
        assert b'=== consumer: exit 130' not in raw, 'this case must really cut the completion'
    else:
        # A consumer that completed inside the window is never reported as cut.
        assert record['interrupt_escalation'] == '' and 'SAFE_TEST_INTERRUPT_ESCALATED' not in log, log
        assert command['returncode'] == 130 and b'=== consumer: exit 130' in raw
    assert record['containment_error'] == '' and not Path(record['scratch']).exists(), record


def test_a_lost_final_record_leaves_every_observed_fact_in_the_pending_one(tmp_path, monkeypatch, capsys):
    from ouroboros import safe_test_supervisor as owner
    repo = _repo(tmp_path / 'repo', 'def test_ok():\n    assert True\n')
    root = tmp_path / 'scratch'
    root.mkdir()
    real, written = owner.write_record, []

    def final_lost(path, value):
        if Path(path).name == 'result.json':
            written.append(dict(value))
            if value['cleanup'] != 'pending':
                raise OSError('controlled loss of the final record')
        return real(path, value)
    monkeypatch.setattr(owner, 'write_record', final_lost)
    assert owner.main(root, repo, [sys.executable, '-c', 'raise SystemExit(3)'],
                      evidence_parent=diagnostic_directory(tmp_path / 'evidence', 'pending-record')) == 3
    err = capsys.readouterr().err
    run = Path(next(line.split(' ', 1)[1] for line in err.splitlines() if line.startswith('SAFE_TEST_EVIDENCE ')))
    pending, final = written
    assert 'SAFE_TEST_EVIDENCE_INCOMPLETE controlled loss of the final record' in err
    assert json.loads((run / 'result.json').read_bytes()) == pending and pending['cleanup'] == 'pending'
    # Only cleanup and retention move on; the INT-window observation and every other fact are already there.
    moving = {'cleanup', 'retention_reason', 'kept', 'containment_tokens'}
    assert {key: value for key, value in final.items() if key not in moving} == {
        key: value for key, value in pending.items() if key not in moving}
    assert (pending['returncode'], pending['execution'], pending['stopped'], pending['interrupt_escalation']) == (
        3, 'executed', '', '')


@pytest.mark.parametrize("placement", ["explicit", "fallback", "enough", "held"])
def test_safe_test_checks_allocated_evidence_before_source_capture(tmp_path, monkeypatch, capsys, placement):
    from ouroboros import safe_test_supervisor as owner
    from ouroboros import test_evidence
    from tests._shared import retire_synthetic_retention

    checkout, root = tmp_path / "checkout", tmp_path / "scratch"
    checkout.mkdir()
    root.mkdir()
    monkeypatch.setenv("OUROBOROS_TEST_TEMP_ROOT", str(root))
    monkeypatch.delenv(test_evidence.EVIDENCE_ENV, raising=False)
    parent = tmp_path / "selected"
    if placement == "fallback":
        (tmp_path / ".test-evidence").touch()  # The ordinary default is unwritable.
        parent = root / "evidence"
    elif placement == "held":  # a debug hold precedes the floor check and outlives it
        parent = tmp_path / "selected"
    probed, captures, named = [], [], []

    def disk_usage(path):
        probed.append(path)
        assert path.parent == parent.resolve() and path.is_dir()
        if placement == "fallback":
            raise OSError("synthetic capacity read failure")
        return SimpleNamespace(free=7 if placement == "enough" else 6)

    def capture(repo, destination):
        captures.append(destination)
        named.append((destination.parent / "owner.json").is_file())
        return ""

    monkeypatch.setattr(shutil, "disk_usage", disk_usage)
    monkeypatch.setattr(owner, "_record_source", capture)
    try:
        status = owner.main(root, checkout, [sys.executable, "-c", "print('ran')"],
                            evidence_parent=None if placement == "fallback" else parent, minimum_free_bytes=7,
                            keep=placement == "held")
        err = capsys.readouterr().err
        run, = probed
        record = json.loads((run / "result.json").read_text(encoding="utf-8"))
        if placement == "enough":
            assert status == 0 and record["execution"] == "executed" and captures == [run / "source"]
            assert named == [True], "the launcher is named before its run writes anything (record_compression asks it)"
            assert not root.exists()
        else:
            assert status == 2 and record["execution"] == "not_run" and not captures
            assert f"evidence {run}" in err and "required 7 bytes" in err
            assert ("available unknown" if placement == "fallback" else "available 6 bytes") in err
            assert not list(run.glob("command-*"))
            assert record["evidence_error"].startswith("TestDiskSpaceError: SAFE_TEST_DISK_SPACE")
            if placement == "explicit":
                # Nothing but the launcher's empty scratch existed, so it is released like a green run's.
                assert not root.exists() and record["cleanup"]["retained"] == []
            else:  # the fallback's evidence inside it, or the debug hold, keeps the scratch folder
                assert root.exists() and record["cleanup"]["retained"] == [str(root)]
                assert ("evidence kept inside retained scratch" if placement == "fallback"
                        else "debug retention") in record["retention_reason"]
    finally:
        if root.exists():
            reasons = ["debug retention" if placement == "held" else "command not started"]
            if placement == "fallback":
                try:
                    (tmp_path / ".test-evidence").mkdir()
                except OSError as exc:
                    reasons.extend((f"default evidence parent unwritable ({exc}); evidence kept inside retained scratch",
                                    f"persistent test evidence selected inside scratch: {parent.resolve()}"))
            retire_synthetic_retention(root, *reasons)


def test_unwritable_default_evidence_falls_back_but_an_explicit_destination_never_moves(tmp_path, monkeypatch, capsys):
    """The implicit default and the parent a bound candidate's shell is handed as the host's default (the pair
    ``body_candidate.process_environment`` sets, both naming that parent) fall back into retained scratch; a
    destination the author chose, by argument or by overriding ``OUROBOROS_TEST_EVIDENCE_ROOT`` in that shell, is
    never redirected."""
    from ouroboros import safe_test_supervisor as owner
    from ouroboros.test_evidence import EVIDENCE_DEFAULT_ENV
    from ouroboros.test_environment import RETENTION_MARKER
    from tests._shared import retire_synthetic_retention
    checkout = tmp_path / 'checkout'
    checkout.mkdir()
    # The real default parent (`<checkout>/../.test-evidence`) cannot become a directory.
    (tmp_path / '.test-evidence').write_text('a file occupies the default evidence parent')
    root, explicit_root = tmp_path / 'scratch', tmp_path / 'explicit-scratch'
    host_root, chosen_root = tmp_path / 'host-scratch', tmp_path / 'chosen-scratch'
    for scratch in (root, explicit_root, host_root, chosen_root):
        scratch.mkdir()
    try:
        (tmp_path / '.test-evidence').resolve().mkdir(parents=True, exist_ok=True)
    except OSError as exc:  # the exact fault the owner meets below
        fallback = f'default evidence parent unwritable ({exc}); evidence kept inside retained scratch'
    unwritable = tmp_path / '.test-evidence' / 'task-store'  # a host-chosen task store that cannot be created
    try:
        unwritable.resolve().mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        host_fallback = f'default evidence parent unwritable ({exc}); evidence kept inside retained scratch'
    monkeypatch.delenv('OUROBOROS_TEST_EVIDENCE_ROOT', raising=False)
    monkeypatch.setenv('OUROBOROS_TEST_TEMP_ROOT', str(root))  # stage two's own root, as safe_test sets it
    try:
        assert owner.main(root, checkout, [sys.executable, '-c', 'print("FALLBACK_RAN"); raise SystemExit(5)']) == 5
        err = capsys.readouterr().err
        run = Path(next(line.split(' ', 1)[1] for line in err.splitlines() if line.startswith('SAFE_TEST_EVIDENCE ')))
        assert 'SAFE_TEST_EVIDENCE_FALLBACK default evidence parent unwritable' in err
        assert run.is_relative_to(root / 'evidence') and b'FALLBACK_RAN' in next(run.glob('command-*/stdout.bin')).read_bytes()
        record = json.loads((run / 'result.json').read_text())
        assert record['returncode'] == 5 and record['evidence_fallback'] and record['cleanup']['retained'] == [str(root)]
        assert (root / RETENTION_MARKER).is_file(), 'the only copy of the evidence lives in this scratch'
        # A selected destination that cannot be created is an error, never a silent redirect.
        ran = tmp_path / 'explicit-ran'
        monkeypatch.setenv('OUROBOROS_TEST_TEMP_ROOT', str(explicit_root))
        code = owner.main(explicit_root, checkout, [sys.executable, '-c', f'open({str(ran)!r}, "w")'],
                          evidence_parent=tmp_path / '.test-evidence' / 'selected')
        err = capsys.readouterr().err
        assert code == 2 and not ran.exists() and 'SAFE_TEST_EVIDENCE_FALLBACK' not in err
        assert 'SAFE_TEST_ERROR' in err and not (explicit_root / 'evidence').exists()
        # The bound shell's host-chosen parent that cannot be created: the command runs, evidence in scratch.
        monkeypatch.setenv('OUROBOROS_TEST_EVIDENCE_ROOT', str(unwritable))
        monkeypatch.setenv(EVIDENCE_DEFAULT_ENV, str(unwritable))
        monkeypatch.setenv('OUROBOROS_TEST_TEMP_ROOT', str(host_root))
        assert owner.main(host_root, checkout, [sys.executable, '-c', 'raise SystemExit(6)']) == 6
        err = capsys.readouterr().err
        assert 'SAFE_TEST_EVIDENCE_FALLBACK default evidence parent unwritable' in err
        assert json.loads(next((host_root / 'evidence').glob('run-*/result.json')).read_text(
            encoding='utf-8'))['returncode'] == 6
        # The same shell with only the path overridden is the author's choice: refused before the command.
        monkeypatch.setenv('OUROBOROS_TEST_EVIDENCE_ROOT', str(tmp_path / '.test-evidence' / 'chosen-store'))
        monkeypatch.setenv('OUROBOROS_TEST_TEMP_ROOT', str(chosen_root))
        chosen = tmp_path / 'chosen-ran'
        assert owner.main(chosen_root, checkout, [sys.executable, '-c', f'open({str(chosen)!r}, "w")']) == 2
        assert not chosen.exists() and 'SAFE_TEST_EVIDENCE_FALLBACK' not in capsys.readouterr().err
    finally:
        # Both faults were manufactured above and no command outlived its reap.
        retire_synthetic_retention(root, fallback, f"persistent test evidence selected inside scratch: {(root / 'evidence').resolve()}",
                                   f'retention marker or unreadable subtree: {root / RETENTION_MARKER}')
        retire_synthetic_retention(explicit_root, 'command not started')
        retire_synthetic_retention(host_root, host_fallback,
                                   f"persistent test evidence selected inside scratch: {(host_root / 'evidence').resolve()}",
                                   f'retention marker or unreadable subtree: {host_root / RETENTION_MARKER}')
        retire_synthetic_retention(chosen_root, 'command not started')
