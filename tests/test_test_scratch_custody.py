"""A test folder whose run was killed goes with a later commit gate; every other one stays (``test_scratch_custody``)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from ouroboros import test_scratch_custody as custody
from ouroboros.platform_layer import force_kill_pid
from ouroboros.test_environment import RETENTION_MARKER
from ouroboros.test_scratch_custody import temp_parents  # the real one: no test looks after the host's own folders
from tests._shared import retire_synthetic_retention
from tests.group_run import kill_survivors

REPO = Path(__file__).resolve().parents[1]
_LAUNCHER = [sys.executable, "-I", "-S", str(REPO / "scripts" / "safe_test.py")]


def _safe_test(parent: Path, *options: str, code: str):
    return subprocess.Popen([*_LAUNCHER, "--temp-parent", str(parent), "--evidence-dir", str(parent / "evidence"), *options,
                             "--", sys.executable, "-c", code], cwd=REPO, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def _roots(parent: Path) -> list:
    return sorted(path for path in parent.iterdir() if path.name.startswith(custody.PREFIXES))


def _sweep(parent: Path) -> list:
    """Two passes with no day between them: the first finds the owner gone, the second removes."""
    assert custody.sweep([parent], grace_sec=0) == []
    return custody.sweep([parent], grace_sec=0)


def test_the_folder_of_a_killed_run_goes_a_day_later_and_a_living_ones_stays(tmp_path):
    started = tmp_path / "started"
    run = _safe_test(tmp_path, code=f"import os, pathlib, time; path = pathlib.Path({str(started)!r}); "
                                    "part = path.with_suffix('.part'); part.write_text(str(os.getpid())); part.replace(path); "
                                    "time.sleep(600)")
    try:
        assert run.stdout.readline().startswith("SAFE_TEST_BOUNDARY ")
        root, = _roots(tmp_path)
        assert (root / custody.OWNER_MARKER).is_file()  # from the first moment, before stage two exists
        deadline = time.monotonic() + 120
        while not started.exists():
            assert run.poll() is None and time.monotonic() < deadline, run.stderr.read() if run.poll() is not None else "slow"
            time.sleep(0.05)
        assert _sweep(tmp_path) == [] and root.is_dir()  # its owner lives
        owner = json.loads((root / custody.OWNER_MARKER).read_text(encoding="utf-8"))["pid"]
        assert json.loads(next((tmp_path / "evidence").glob("*/owner.json")).read_text(encoding="utf-8"))["supervisor_pid"] == owner
        force_kill_pid(owner)
        run.communicate(timeout=120)
        kill_survivors([int(started.read_text(encoding="utf-8"))])
    finally:
        if run.poll() is None:
            run.terminate()  # its whole tree: killed alone it would leave stage two at work
            run.communicate()
    assert custody.sweep([tmp_path]) == custody.sweep([tmp_path]) == [] and root.is_dir()  # today somebody may look into it
    assert custody.sweep([tmp_path], grace_sec=0) == [root] and not root.exists()


@pytest.mark.parametrize("options, code, stays", [((), "raise SystemExit(3)", False), (("--keep",), "pass", True)],
                         ids=["red", "kept"])
def test_a_run_that_ended_settles_its_own_folder(tmp_path, options, code, stays):
    run = _safe_test(tmp_path, *options, code=code)
    _out, err = run.communicate(timeout=180)
    assert ("SAFE_TEST_RETAINED" in err) is stays, err
    assert run.returncode == (0 if stays else 3)
    roots = _roots(tmp_path)
    assert len(roots) == stays and not [root for root in roots if (root / custody.OWNER_MARKER).exists()]
    assert _sweep(tmp_path) == [] and _roots(tmp_path) == roots
    assert not stays or retire_synthetic_retention(roots[0], "debug retention")


def test_plain_pytest_names_itself_the_owner_of_its_session_folder(tmp_path):
    (tmp_path / "test_nothing.py").write_text("def test_nothing(tmp_path):\n    (tmp_path / 'x').write_text('x')\n", encoding="utf-8")
    env = {key: value for key, value in os.environ.items()
           if key not in {"OUROBOROS_TEST_TEMP_ROOT", "PYTEST_XDIST_WORKER", "PYTEST_XDIST_TESTRUNUID"}}
    env.update({key: str(tmp_path) for key in ("TMPDIR", "TEMP", "TMP")})
    run = subprocess.run([sys.executable, "-m", "pytest", "-p", "tests.conftest", "--rootdir", str(tmp_path), "--confcutdir",
                          str(tmp_path), "-o", "addopts=", "-q", "-p", "no:cacheprovider", "--junitxml=$HOME/report.xml",
                          str(tmp_path / "test_nothing.py")],
                         cwd=REPO, env=env, text=True, capture_output=True, timeout=300)
    assert run.returncode == 0, run.stdout + run.stderr
    root, = _roots(tmp_path)
    report, = root.rglob("report.xml")  # a report asked for by name, in the folder's own disposable home
    copy = shutil.copytree(root, tmp_path / f"{root.name}-to-look-into")  # with the record in it
    owner = (root / custody.OWNER_MARKER).read_bytes()
    assert _sweep(tmp_path) == [] and report.is_file()  # anything kept inside holds the whole folder, for good
    assert not (root / custody.OWNER_MARKER).exists()
    for marker in list(root.rglob(RETENTION_MARKER)):
        marker.unlink()
    (root / custody.OWNER_MARKER).write_bytes(owner)
    for marker in list(copy.rglob(RETENTION_MARKER)):
        marker.unlink()
    assert _sweep(tmp_path) == [root] and (copy / custody.OWNER_MARKER).is_file()


def test_only_a_proven_end_counts_and_a_cut_off_removal_is_taken_up_again(tmp_path, monkeypatch):
    from ouroboros import test_evidence

    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    records = {"ob-gone": {"pid": gone.pid}, "ob-living": {"pid": os.getpid()}, "ob-damaged": [], "ob-empty": {},
               "ob-nobody": {"pid": 0}, "other-gone": {"pid": gone.pid}, "ob-unmarked": None}
    for name, record in records.items():
        (tmp_path / name / "session" / "deep").mkdir(parents=True)
        if record:
            record["inode"] = (tmp_path / name).stat().st_ino
        if record is not None:
            (tmp_path / name / custody.OWNER_MARKER).write_text(json.dumps(record), encoding="utf-8")
    elsewhere = tmp_path / "elsewhere"
    (tmp_path / "ob-gone").rename(elsewhere)
    try:
        (tmp_path / "ob-link").symlink_to(elsewhere, target_is_directory=True)
    except OSError:
        pass  # Windows without the right to make links
    for _pass in range(2):
        assert custody.sweep([tmp_path, tmp_path / "missing"], grace_sec=0) == [] and elsewhere.is_dir()

    elsewhere.rename(tmp_path / "ob-gone")
    remove = test_evidence.remove_scratch_tree
    monkeypatch.setattr(test_evidence, "remove_scratch_tree", lambda _path: (_ for _ in ()).throw(OSError("busy")))
    assert _sweep(tmp_path) == [] and (tmp_path / "ob-gone" / custody.OWNER_MARKER).is_file()
    monkeypatch.setattr(test_evidence, "remove_scratch_tree", remove)
    assert custody.sweep([tmp_path], grace_sec=0) == [tmp_path / "ob-gone"]
    assert {path.name for path in tmp_path.iterdir()} >= records.keys() - {"ob-gone"}


def test_a_record_that_cannot_be_removed_holds_the_folder_and_changes_no_run(tmp_path, monkeypatch):
    (tmp_path / "ob-ended").mkdir()
    custody.answer_for(tmp_path / "ob-ended")
    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", lambda *_a, **_k: (_ for _ in ()).throw(PermissionError("in use")))
        custody.settle(tmp_path / "ob-ended")
    monkeypatch.setattr("ouroboros.platform_layer.pid_provably_gone", lambda _pid: True)
    assert _sweep(tmp_path) == [] and (tmp_path / "ob-ended").is_dir()
    assert retire_synthetic_retention(tmp_path / "ob-ended", "its owner record could not be removed: in use")


def test_two_gates_at_the_same_folder_leave_nothing(tmp_path, monkeypatch):
    from ouroboros import test_evidence

    root = tmp_path / "ob-gone"
    (root / "session").mkdir(parents=True)
    custody.answer_for(root)
    monkeypatch.setattr("ouroboros.platform_layer.pid_provably_gone", lambda _pid: True)
    remove = test_evidence.remove_scratch_tree

    def and_another_gate_settles_it(path):
        custody.settle(root)  # it met folders that vanished under it, and took them for a hold
        remove(path)

    monkeypatch.setattr(test_evidence, "remove_scratch_tree", and_another_gate_settles_it)
    assert _sweep(tmp_path) == [root] and not root.exists()


def test_a_commit_gate_removes_what_was_found_abandoned_a_day_ago(tmp_path, monkeypatch):
    from ouroboros import preflight_runner, test_evidence

    class Started(BaseException):
        pass

    def started(*_args, **_kwargs):
        raise Started

    (tmp_path / "repo" / ".git").mkdir(parents=True)
    for name, hours in (("ob-old", 25), ("ouroboros-pytest-old", 25), ("ob-young", 23)):
        (tmp_path / name / "session").mkdir(parents=True)
        record = {"pid": 1, "inode": (tmp_path / name).stat().st_ino, "gone": time.time() - hours * 3600}
        (tmp_path / name / custody.OWNER_MARKER).write_text(json.dumps(record), encoding="utf-8")
    assert custody.temp_parents() == []  # in a test the gate looks nowhere by itself (tests/conftest.py)
    monkeypatch.setattr(custody, "temp_parents", lambda: [tmp_path])
    monkeypatch.setattr(test_evidence, "sweep_abandoned_preflight_trees", lambda *_a, **_k: 0)
    monkeypatch.setattr(test_evidence, "evidence_directory", started)  # the gate's own work begins here
    with pytest.raises(Started):
        preflight_runner.run_hermetic_pytest(tmp_path / "repo")
    assert _roots(tmp_path) == [tmp_path / "ob-young"]


@pytest.mark.skipif(sys.platform != "darwin", reason="the user's own temporary directory of macOS")
def test_the_users_own_temporary_directory_is_looked_at_whatever_this_process_was_given(tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    parents = temp_parents()
    assert Path("/private/tmp") in parents
    assert [path for path in parents if path.parts[1:4] == ("private", "var", "folders") and path.name == "T"]
