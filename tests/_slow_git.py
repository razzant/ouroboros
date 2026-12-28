"""A real Git whose write of a reviewer's copy (``git read-tree --reset -u``) runs long, fails or waits for a Stop.

No test waits the minutes a loaded disk takes: ``lasting`` moves the process's monotonic clock on while Git writes, so
every limit counted by it passes. POSIX only: the stand-in is a ``sh`` script in front of the installed Git.
"""
from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import threading
import time
from pathlib import Path

import pytest

posix_git = pytest.mark.skipif(os.name != "posix", reason="stands a sh script in front of Git")

_SCRIPT = """#!/bin/sh
here={here}; git={git}
case " $* " in *" $(cat "$here/looking" 2>/dev/null || echo never) "*)
  case "$(cat "$here/mode")" in
    lasting) sleep 0.4; : > "$here/began"; sleep 0.6;;
    *) : > "$here/began"; sleep 25 & wait;;
  esac;;
esac
case " $* " in *" read-tree --reset "*)
  "$git" config --get checkout.workers > "$here/workers"
  case "$(cat "$here/mode")" in
    lasting) sleep 0.4; : > "$here/began"; sleep 0.6;;
    failing) "$git" "$@"; echo "the disk said no" >&2; : > "$here/began"; exit 5;;
    waiting) "$git" "$@"; sleep 25 & echo $! > "$here/child"; echo $$ > "$here/writer"; : > "$here/began"; wait; exit 6;;
  esac;;
esac
exec "$git" "$@"
"""


class SlowGit:
    def __init__(self, tmp_path: Path, monkeypatch) -> None:
        self.here, self.monkeypatch = tmp_path / "slow-git", monkeypatch
        (self.here / "bin").mkdir(parents=True)
        script = self.here / "bin" / "git"
        script.write_text(_SCRIPT.format(here=shlex.quote(str(self.here)), git=shlex.quote(shutil.which("git"))))
        script.chmod(0o755)
        self.mode("plain")
        monkeypatch.setenv("PATH", f"{script.parent}{os.pathsep}{os.environ['PATH']}")

    def mode(self, name: str) -> None:
        (self.here / "mode").write_text(name)

    def looking(self, command: str) -> None:
        """Another command of the writer (``ls-tree``, ``worktree remove``) does not answer, or takes long when
        ``lasting``."""
        (self.here / "began").unlink(missing_ok=True)
        (self.here / "looking").write_text(command)

    def lasting(self, seconds: float) -> None:
        """The next writes last SECONDS by every monotonic clock this process reads."""
        self.mode("lasting")
        self.passing(seconds)

    def passing(self, seconds: float) -> None:
        """SECONDS go by on every monotonic clock of this process as soon as the next write has begun."""
        real, began = time.monotonic, self.here / "began"
        began.unlink(missing_ok=True)

        def clock() -> float:
            return real() + (seconds if began.exists() else 0.0)

        self.monkeypatch.setattr(time, "monotonic", clock)
        self.monkeypatch.setattr(subprocess, "_time", clock)

    def once_writing(self, act) -> threading.Thread:
        """ACT happens as soon as Git writes the next copy; the caller joins the thread it happens in."""
        (self.here / "began").unlink(missing_ok=True)

        def wait_and_act() -> None:
            until = time.time() + 60
            while not self.writing and time.time() < until:
                time.sleep(0.02)
            if self.writing:
                act()

        thread = threading.Thread(target=wait_and_act, daemon=True)
        thread.start()
        return thread

    @property
    def writing(self) -> bool:
        return (self.here / "began").exists()

    @property
    def workers(self) -> str:
        """``checkout.workers`` as the last write's Git read it."""
        return (self.here / "workers").read_text().strip()

    def pids(self) -> tuple:
        """The waiting writer and the process it started."""
        return tuple(int((self.here / name).read_text()) for name in ("writer", "child"))


@pytest.fixture
def slow_git(tmp_path, monkeypatch) -> SlowGit:
    return SlowGit(tmp_path, monkeypatch)
