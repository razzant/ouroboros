"""The real Git and facts-store inputs shared by restart switch and stop tests."""
import os
import pathlib
import shutil
import subprocess

import pytest

from ouroboros import usage_store
from ouroboros.store_import import ensure_current_store
from tests._legacy_store_fixture import fixture_root
from tests._usage_store_testing import seed

REPO = pathlib.Path(__file__).resolve().parents[1]


def git(repo: pathlib.Path, *args: str) -> str:
    env = {**os.environ, "LC_ALL": "C", "LANG": "C", "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@x",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@x"}
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True, env=env).stdout.strip()


@pytest.fixture
def target_repo(tmp_path):
    """Old lacks store modules; new names the dialogue thread format it reads."""
    from ouroboros.dialogue_store import THREAD_FORMAT

    repo = tmp_path / "repo"
    (repo / "ouroboros").mkdir(parents=True)
    git(repo, "init", "-q")
    (repo / "BIBLE.md").write_bytes(b"constitution\n")
    shutil.copy(REPO / "ouroboros" / "claudexor_runtime_pin.json", repo / "ouroboros" / "claudexor_runtime_pin.json")
    (repo / "ouroboros" / "task_results.py").write_text("# old\n", encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "old")
    old = git(repo, "rev-parse", "HEAD")
    for name in ("store.py", "usage_store.py", "dialogue_store.py"):
        (repo / "ouroboros" / name).write_text("# new\n", encoding="utf-8")
    (repo / "ouroboros" / "dialogue_store.py").write_text(f"THREAD_FORMAT = {THREAD_FORMAT!r}\n", encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "new")
    return repo, old, git(repo, "rev-parse", "HEAD")


@pytest.fixture
def switch_root(tmp_path, monkeypatch):
    """A published facts store (child drive included) and money imported from a two-attempt journal."""
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path / "data"))
    root = fixture_root(tmp_path)
    ensure_current_store(root)
    seed(root, 2)
    usage_store.migrate_from_journal(root)
    yield root
    usage_store.forget(root)


class Owner:
    """The switching owner lands HEAD on the target, as the real door would."""

    def __init__(self, repo, ok=True):
        self.repo, self.calls, self.ok = repo, [], ok

    def __call__(self, intent):
        self.calls.append(intent)
        if self.ok:
            git(self.repo, "checkout", "-q", "--detach", intent["target_sha"])
        return self.ok, f"switched to {intent['target_sha'][:8]}"
