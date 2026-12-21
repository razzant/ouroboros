"""Shared synthetic-HOME fixtures for the private in-place scratch tests (#4093), and a watch on the one allocator of a
run's scratch (``scratch_allocations``); no real HOME, socket or temp family."""
from __future__ import annotations

import os
import pathlib

import pytest

from ouroboros import test_environment, workspace_preflight

REAL_PRIVATE_HOME = test_environment.private_scratch_home  # captured before any test's fixture replaces it


def scratch_allocations(monkeypatch, made) -> list[str]:
    """Watch the one allocator of a run's scratch: every attempt is listed, and unless ``made`` each fails as a full
    disk would, with an error that names the host's own folder."""
    attempts, allocate = [], workspace_preflight._session_scratch

    def watched(owner, execution, private=False):
        attempts.append(owner.name)
        if not made:
            raise OSError(28, "No space left on device", str(owner))
        return allocate(owner, execution, private)

    monkeypatch.setattr(workspace_preflight, "_session_scratch", watched)
    return attempts


def qualifying_home(tmp_path, monkeypatch, *, limit: int = 4096) -> pathlib.Path:
    """A physical 0700 HOME below ``tmp_path`` that the real decision accepts. Doubled on purpose: what the OS keeps above
    ``tmp_path`` (the chain judgment, and the real OS-managed family ``tmp_path`` itself sits in) and the length budget
    (``limit``); the decision, the allocator and the files are real."""
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    home.chmod(0o700)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(test_environment, "private_scratch_home", REAL_PRIVATE_HOME)  # a suite fixture's None undone
    monkeypatch.setattr(test_environment, "SUN_PATH", limit)
    monkeypatch.setattr(test_environment, "unsafe_ancestor", lambda _path, **_kw: "")
    monkeypatch.setattr(test_environment, "ephemeral_ancestor", lambda _path: "")
    return home.resolve()


def private_children(home: pathlib.Path) -> list[str]:
    return sorted(entry.name for entry in os.scandir(home) if entry.name.startswith(test_environment.PRIVATE_SCRATCH_PREFIX))


def use_synthetic_temp_parent(tmp_path, monkeypatch) -> None:
    """Keep session allocations under this test's own root, without using a physical HOME."""
    parent = tmp_path / "temp"
    parent.mkdir()
    monkeypatch.setattr(test_environment, "session_scratch_parent", lambda: parent)
    monkeypatch.setattr(test_environment, "private_scratch_home", lambda: None)


def assert_synthetic_scratch_sent(tmp_path, request) -> None:
    [workspace] = (tmp_path / "temp").resolve().glob(f"obs-*/{test_environment.SCRATCH_WORKSPACE}")
    assert workspace.is_dir() and str(workspace) in request["instructions"]


@pytest.fixture(autouse=True)
def _synthetic_temp_parent(tmp_path, monkeypatch):
    """Opted-in scratch suites share the same isolation as the specific allocating fixtures."""
    use_synthetic_temp_parent(tmp_path, monkeypatch)
