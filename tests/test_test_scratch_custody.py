"""A test folder whose run was killed goes with a later run; every other one stays (``ouroboros.test_scratch_custody``)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from ouroboros import test_scratch_custody as custody
from ouroboros.platform_layer import force_kill_pid
from ouroboros.test_environment import RETENTION_MARKER
from tests._shared import retire_synthetic_retention
from tests.group_run import kill_survivors

REPO = Path(__file__).resolve().parents[1]
_LAUNCHER = [sys.executable, "-I", "-S", str(REPO / "scripts" / "safe_test.py")]


def _safe_test(parent: Path, *options: str, code: str, **popen):
    return subprocess.Popen([*_LAUNCHER, "--temp-parent", str(parent), "--evidence-dir", str(parent / "evidence"), *options,
                             "--", sys.executable, "-c", code], cwd=REPO, text=True, stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE, **popen)


def _roots(parent: Path) -> list:
    return sorted(path for path in parent.iterdir() if path.name.startswith(custody.PREFIXES))


def test_the_folder_of_a_killed_run_goes_a_day_later_and_a_living_ones_stays(tmp_path):
    started = tmp_path / "started"
    run = _safe_test(tmp_path, code=f"import os, pathlib, time; path = pathlib.Path({str(started)!r}); "
                                    "part = path.with_suffix('.part'); part.write_text(str(os.getpid())); part.replace(path); "
                                    "time.sleep(600)")
    try:
        deadline = time.monotonic() + 120
        while not started.exists():
            assert run.poll() is None and time.monotonic() < deadline, run.stderr.read() if run.poll() is not None else "slow"
            time.sleep(0.05)
        root, = _roots(tmp_path)
        assert custody.sweep([tmp_path], min_age_sec=0) == [] and root.is_dir()  # its owner lives
        owner = json.loads((root / custody.OWNER_MARKER).read_text(encoding="utf-8"))["pid"]
        assert json.loads(next((tmp_path / "evidence").glob("*/owner.json")).read_text(encoding="utf-8"))["supervisor_pid"] == owner
        force_kill_pid(owner)
        run.communicate(timeout=120)
        kill_survivors([int(started.read_text(encoding="utf-8"))])
    finally:
        if run.poll() is None:
            run.kill()
            run.communicate()
    assert (root / custody.OWNER_MARKER).is_file()
    assert custody.sweep([tmp_path]) == [] and root.is_dir()  # today somebody may still look into it
    assert custody.sweep([tmp_path], min_age_sec=0) == [root] and not root.exists()


@pytest.mark.parametrize("options, code, stays", [((), "raise SystemExit(3)", False), (("--keep",), "pass", True)],
                         ids=["red", "kept"])
def test_a_run_that_ended_settles_its_own_folder(tmp_path, options, code, stays):
    run = _safe_test(tmp_path, *options, code=code)
    _out, err = run.communicate(timeout=180)
    assert ("SAFE_TEST_RETAINED" in err) is stays, err
    roots = _roots(tmp_path)
    assert len(roots) == stays and not [root for root in roots if (root / custody.OWNER_MARKER).exists()]
    assert custody.sweep([tmp_path], min_age_sec=0) == [] and _roots(tmp_path) == roots
    assert not stays or retire_synthetic_retention(roots[0], "debug retention")


def test_plain_pytest_names_itself_the_owner_of_its_session_folder(tmp_path):
    (tmp_path / "test_nothing.py").write_text("def test_nothing(tmp_path):\n    (tmp_path / 'x').write_text('x')\n", encoding="utf-8")
    env = {key: value for key, value in os.environ.items()
           if key not in {"OUROBOROS_TEST_TEMP_ROOT", "PYTEST_XDIST_WORKER", "PYTEST_XDIST_TESTRUNUID"}}
    env.update({key: str(tmp_path) for key in ("TMPDIR", "TEMP", "TMP")})
    run = subprocess.run([sys.executable, "-m", "pytest", "-p", "tests.conftest", "--rootdir", str(tmp_path), "--confcutdir",
                          str(tmp_path), "-o", "addopts=", "-q", "-p", "no:cacheprovider", str(tmp_path / "test_nothing.py")],
                         cwd=REPO, env=env, text=True, capture_output=True, timeout=300)
    assert run.returncode == 0, run.stdout + run.stderr
    root, = _roots(tmp_path)
    (root / "held").mkdir()
    (root / "held" / RETENTION_MARKER).write_text("a person asked for this\n", encoding="utf-8")
    assert custody.sweep([tmp_path], min_age_sec=0) == []  # anything kept inside holds the whole folder
    (root / "held" / RETENTION_MARKER).unlink()
    assert custody.sweep([tmp_path], min_age_sec=0) == [root]


def test_only_a_proven_end_counts_and_a_cut_off_removal_is_taken_up_again(tmp_path, monkeypatch):
    from ouroboros import test_evidence

    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    records = {"ob-gone": {"pid": gone.pid, "birth": None}, "ob-unknown": {"pid": os.getpid(), "birth": None},
               "ob-damaged": [], "other-gone": {"pid": gone.pid, "birth": None}, "ob-unmarked": None}
    for name, record in records.items():
        (tmp_path / name / "session" / "deep").mkdir(parents=True)
        if record is not None:
            (tmp_path / name / custody.OWNER_MARKER).write_text(json.dumps(record), encoding="utf-8")
    elsewhere = tmp_path / "elsewhere"
    (tmp_path / "ob-gone").rename(elsewhere)
    try:
        (tmp_path / "ob-link").symlink_to(elsewhere, target_is_directory=True)
    except OSError:
        pass  # Windows without the right to make links
    assert custody.sweep([tmp_path, tmp_path / "missing"], min_age_sec=0) == [] and elsewhere.is_dir()

    elsewhere.rename(tmp_path / "ob-gone")
    remove = test_evidence.remove_scratch_tree
    monkeypatch.setattr(test_evidence, "remove_scratch_tree", lambda _path: (_ for _ in ()).throw(OSError("busy")))
    assert custody.sweep([tmp_path], min_age_sec=0) == [] and (tmp_path / "ob-gone" / custody.OWNER_MARKER).is_file()
    monkeypatch.setattr(test_evidence, "remove_scratch_tree", remove)
    assert custody.sweep([tmp_path], min_age_sec=0, stop=lambda: True) == []
    assert custody.sweep([tmp_path], min_age_sec=0) == [tmp_path / "ob-gone"]
    assert {path.name for path in tmp_path.iterdir()} >= {"ob-unknown", "ob-damaged", "ob-unmarked", "other-gone"}


@pytest.mark.skipif(sys.platform != "darwin", reason="the user's own temporary directory of macOS")
def test_the_users_own_temporary_directory_is_looked_at_whatever_this_process_was_given(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    parents = custody.temp_parents()
    assert tmp_path.resolve() in parents and Path("/private/tmp") in parents
    assert [path for path in parents if path.parts[1:4] == ("private", "var", "folders") and path.name == "T"]
