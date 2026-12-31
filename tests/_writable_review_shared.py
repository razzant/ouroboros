"""A reviewed repository and an engine whose seats may write: what the tests of reviewers' private copies share."""
from __future__ import annotations

import subprocess
import threading

import pytest

from tests._private_scratch import use_synthetic_temp_parent
from tests._review_session_route_shared import FakeGateway


def _git(cwd, *args):
    return subprocess.run(["git", *args], cwd=str(cwd), check=True, capture_output=True, text=True).stdout.strip()


def released_files_go():
    """A released copy's files go behind its answer: wait for the threads that delete them."""
    for thread in threading.enumerate():
        if thread.name == "released-review-copy":
            thread.join(60)
            assert not thread.is_alive()


@pytest.fixture
def author(tmp_path):
    repo = tmp_path / "author"
    repo.mkdir()
    for args in (("init", "-q"), ("config", "user.email", "a@b"), ("config", "user.name", "a")):
        _git(repo, *args)
    (repo / ".gitignore").write_text(".review-drive/\nbuild/\n.cache/\n")
    (repo / "f.txt").write_text("v0\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "init")
    # Frozen copies preserve bytes; text-mode writes would create CRLF on Windows.
    (repo / "f.txt").write_bytes(b"A staged\n")
    _git(repo, "add", "f.txt")
    (repo / "f.txt").write_bytes(b"A staged\nB unstaged\n")
    (repo / ".review-drive" / "task").mkdir(parents=True)
    (repo / ".review-drive" / "task" / "view.txt").write_bytes(b"byte-exact evidence\n")
    return repo


@pytest.fixture
def writable_engine(fake_route, tmp_path, monkeypatch):
    use_synthetic_temp_parent(tmp_path, monkeypatch)
    monkeypatch.setitem(FakeGateway.catalog_entry, "accessProfilesSupported", ["readonly", "workspace_write", "full"])
    original = FakeGateway.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self.engine_version = "3.22.0"
        self.trust = []
        self.ensure_full_access = lambda root: self.trust.append(root) or {"allowFullAccess": True}

    monkeypatch.setattr(FakeGateway, "__init__", init)
