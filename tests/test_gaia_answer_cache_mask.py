"""GAIA: the answer key stays out of a solver's sight, whenever and wherever it is downloaded.

Empty folders and a made-up program name; no bubblewrap, dataset, server or model."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
from types import SimpleNamespace

import pytest

from devtools.benchmarks.gaia import bwrap_isolate, launch_server, run_gaia, run_harness

_CACHE_VARIABLES = ("XDG_CACHE_HOME", "XDG_DATA_HOME", "GAIA_LAUNCH_ROOT", "INSPECT_EVALS_CACHE_DIR", "HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE",
                    "HF_DATASETS_CACHE", "HF_XET_CACHE")
_GAIA_REPO = "datasets--gaia-benchmark--GAIA"


@pytest.fixture
def home(tmp_path, monkeypatch) -> pathlib.Path:
    """A home folder no download has touched, on a machine that has the mask program."""
    folder = tmp_path / "home"
    folder.mkdir()
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(folder))
    for name in _CACHE_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GAIA_BWRAP_ISOLATE", "1")
    monkeypatch.setattr(run_gaia, "_free_port", lambda: 1)
    monkeypatch.setattr("devtools.benchmarks.common.server_runner.free_port", lambda: 1)
    monkeypatch.setattr("devtools.benchmarks.common.manifests.repo_provenance", lambda _repo: {"head": "synthetic"})
    monkeypatch.setattr(bwrap_isolate.shutil, "which", lambda _name: "/usr/bin/bwrap")
    return folder.resolve()


def _hidden(command: list[str], path: pathlib.Path) -> bool:
    """Whether ``path`` lies under a folder this very command covers."""
    covered = [pathlib.Path(folder) for flag, folder in zip(command, command[1:]) if flag == "--tmpfs"]
    assert all(folder.is_dir() for folder in covered), "bwrap mounts only over a folder that exists"
    return any(folder in path.resolve().parents for folder in covered)


def test_a_cache_downloaded_after_the_server_started_is_already_covered(home):
    command = bwrap_isolate.wrap(["server"])
    cache = home / ".cache"
    for later in (cache / "inspect_evals" / "gaia_dataset" / "GAIA" / "metadata.parquet",
                  cache / "huggingface" / "datasets" / "gaia" / "train.arrow",
                  cache / "huggingface" / "hub" / _GAIA_REPO / "blobs" / "0",
                  # Inspect's own copy of a dataset it loaded, and its live buffer with each running sample's target.
                  cache / "inspect_ai" / "hf_datasets" / "GAIA-1" / "data.arrow",
                  home / ".local" / "share" / "inspect_ai" / "samplebuffer" / "1" / "own.db"):
        assert _hidden(command, later), later
    # inspect_evals may take an existing dataset folder for a finished download, so that one is never made.
    assert list((cache / "inspect_evals").iterdir()) == []
    assert not _hidden(command, home / ".codex" / "config.toml")
    assert not _hidden(command, cache / "huggingface" / "hub" / "models--other" / "x")


def test_a_cache_moved_by_the_environment_is_covered_where_it_is(home, tmp_path, monkeypatch):
    moved = tmp_path / "moved"
    monkeypatch.setenv("XDG_CACHE_HOME", str(moved / "xdg"))
    monkeypatch.setenv("XDG_DATA_HOME", str(moved / "data"))
    monkeypatch.setenv("HF_HOME", str(moved / "hf"))
    monkeypatch.setenv("HF_HUB_CACHE", str(moved / "hub"))
    command = bwrap_isolate.wrap(["server"])
    for later in (moved / "xdg" / "inspect_ai" / "hf_datasets" / "GAIA-1", moved / "data" / "inspect_ai" / "samplebuffer" / "1",
                  moved / "xdg" / "inspect_evals" / "gaia_dataset", moved / "hf" / "datasets" / "gaia",
                  moved / "hub" / _GAIA_REPO / "blobs", home / ".cache" / "inspect_evals" / "gaia_dataset"):
        assert _hidden(command, later), later
    monkeypatch.setenv("INSPECT_EVALS_CACHE_DIR", str(moved / "inspect"))
    assert _hidden(bwrap_isolate.wrap(["server"]), moved / "inspect" / "gaia_dataset")


@pytest.mark.skipif(os.name == "nt", reason="symbolic links")
def test_a_linked_cache_is_covered_at_its_real_place(home, tmp_path):
    real = tmp_path / "disk"
    real.mkdir()
    (home / ".cache").symlink_to(real)
    assert _hidden(bwrap_isolate.wrap(["server"]), real / "inspect_evals" / "gaia_dataset")


def test_a_private_neighbour_does_not_stop_the_scan(home, tmp_path, monkeypatch):
    launch = tmp_path / "current" / "launches" / "launch_now"
    private = tmp_path / "private"
    private.mkdir()
    earlier = tmp_path / "another" / "inspect_logs"
    earlier.mkdir(parents=True)
    is_dir = pathlib.Path.is_dir

    def check(path):
        if path.parent == private.resolve():
            raise PermissionError
        return is_dir(path)

    monkeypatch.setattr(pathlib.Path, "is_dir", check)
    command = bwrap_isolate.wrap(["solver"], launch)
    for logs in (earlier, launch / "inspect_logs"):
        assert _hidden(command, logs / "answers.json")


@pytest.mark.skipif(os.name == "nt", reason="symbolic links")
def test_neighbour_aliases_keep_the_current_launch_visible_and_old_answers_hidden(home, tmp_path):
    launch = tmp_path / "current" / "launches" / "launch_now"
    files = tmp_path / "scratch" / launch.name
    earlier = tmp_path / "archive" / "old" / "inspect_logs"
    for folder in (launch, files, earlier):
        folder.mkdir(parents=True)
    (tmp_path / "current-run").symlink_to(launch.parents[1])
    (tmp_path / "current-launch").symlink_to(launch)
    (launch.parent / "alias").symlink_to(launch)
    (files.parent / "launch_alias").symlink_to(files)
    (tmp_path / "old-run").symlink_to(earlier.parent)
    command = bwrap_isolate.wrap(["solver"], launch, user_files=files)
    assert _hidden(command, earlier / "answers.json")
    assert _hidden(command, launch / "inspect_logs" / "answers.json")
    assert not _hidden(command, launch / "sample") and not _hidden(command, files / "sample")
    with pytest.raises(SystemExit, match="would be hidden"):
        bwrap_isolate.wrap(["solver"], launch, shared_files=launch)


@pytest.mark.parametrize("launcher", ["run_gaia", "run_harness"])
def test_the_logs_of_this_run_are_covered_for_the_server_and_the_solvers(home, tmp_path, monkeypatch, launcher):
    """A re-run goes into the first launch's run folder, and Inspect's logs there hold the answers it repeats."""
    out, seen = tmp_path / "run", []
    first, older = out / "launches" / "one" / "inspect_logs", out / "inspect_logs"
    shared = tmp_path / "separate" / "validation"
    previous = tmp_path / "prior-run" / "launches" / "earlier" / "inspect_logs"
    for folder in (first, older, shared, previous):
        folder.mkdir(parents=True)
    if launcher == "run_harness":
        monkeypatch.setenv("GAIA_SHARED_FILES_ROOT", str(shared))
    real, begin = subprocess.run, subprocess.Popen

    def inspect(argv, *args, **kwargs):
        if "inspect_ai" not in argv:
            return real(argv, *args, **kwargs)
        monkeypatch.setattr(os, "environ", dict(kwargs["env"]))  # a solver wraps its CLI inside Inspect's process
        seen.append(bwrap_isolate.wrap(["codex"]))
        return SimpleNamespace(returncode=0)

    def popen(command, *args, **kwargs):
        if "server.py" not in command:
            return begin(command, *args, **kwargs)
        seen.append(command)
        return SimpleNamespace(pid=0, poll=lambda: 0)

    monkeypatch.setattr(run_harness.subprocess, "run", inspect)
    if launcher == "run_harness":
        run_harness.main(["--harness", "codex", "--out-dir", str(out), "--sample-id", "a"])
    else:
        monkeypatch.setattr(launch_server, "clone_checkout", lambda _repo, clone: clone.mkdir(parents=True) or 0)
        monkeypatch.setattr(launch_server.subprocess, "Popen", popen)
        monkeypatch.setattr(launch_server.LaunchServer, "_wait_ready", lambda *_: None)
        monkeypatch.setattr(launch_server.LaunchServer, "stop", lambda self: [])
        monkeypatch.setattr(run_gaia, "_resolve_provider_keys", lambda keys: dict.fromkeys(keys, "stub"))
        run_gaia.main(["--allow-dirty-seed", "--out-dir", str(out), "--solve-model", "openai/gpt-5.5",
                       "--shared-files-root", str(shared)])
    launch = out / json.loads((out / "run_manifest.json").read_text())["extra"]["launch"]
    assert len(seen) == (1 if launcher == "run_harness" else 2)  # a server first, then a solver
    for command in seen:
        for folder in (first, older, launch / "inspect_logs", shared, previous, first.parent / "samples"):
            assert _hidden(command, folder / "own.json"), folder
        assert not _hidden(command, launch / "samples" / "a") and not _hidden(command, launch / "run_root" / "a")


def test_the_self_check_of_the_mask_starts_by_its_path(home, tmp_path):
    """Run by hand before a launch, from any folder. Here it finds no mask program and has to say so."""
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    done = subprocess.run([sys.executable, bwrap_isolate.__file__], cwd=tmp_path, env={**env, "PATH": str(tmp_path)},
                          capture_output=True, text=True, timeout=120)
    assert "`bwrap` is not on PATH" in done.stderr, done.stderr


def test_a_folder_nobody_can_make_stops_no_launch(home):
    for name in (".cache", ".local"):
        (home / name).write_text("a file where the folder would be")
    assert "--tmpfs" not in bwrap_isolate.wrap(["server"])


def test_a_launch_without_the_mask_program_says_so_in_its_record(home, tmp_path, monkeypatch):
    monkeypatch.setattr(bwrap_isolate.shutil, "which", lambda _name: None)
    monkeypatch.setattr(launch_server, "clone_checkout", lambda _repo, clone: clone.mkdir(parents=True) or 0)
    monkeypatch.setattr(run_gaia, "_free_port", lambda: 1)
    monkeypatch.setattr(run_gaia, "_resolve_provider_keys", lambda keys: dict.fromkeys(keys, "stub"))
    out = tmp_path / "run"
    assert run_gaia.main(["--allow-dirty-seed", "--out-dir", str(out), "--solve-model", "openai/gpt-5.5",
                          "--shared-files-root", str(tmp_path)]) == 1
    extra = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))["extra"]
    assert (extra["outcome"], extra["refusal"]["stage"]) == ("server_not_started", "own_server")
    assert "bwrap" in extra["refusal"]["reason"]
