"""Writing a frozen tree's files into a reviewer's copy: the wave's shared checkout and a seat's private copy.

``git read-tree`` keeps no time limit here. How long tens of thousands of files take depends on what else the
machine is doing, and a fixed limit ended healthy writes and left the reviewer without the code (#5070). The writer
polls its ``CopyWatch`` instead: the write ends early when its work was stopped or the time given to it is over, and
then the whole Git process tree ends before the caller goes on. What a caller does with an unfinished copy is its own
contract (``tools/review_checkout``, ``review_checking``); nothing here removes files but those of a clone that did not
end well (``ready_copy``).
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import pathlib
import subprocess
import time
from typing import Any, Callable, Dict, Iterator, Optional, Sequence

from ouroboros.platform_layer import IS_MACOS
from ouroboros.ready_copy import start_from_ready
from ouroboros.work_domain_commands import command_owner

log = logging.getLogger(__name__)

OWNED_STOP_EXIT = 0x4F55524F  # a Stop of a copy's writer ends its Windows Job with it: measured as stopped, never Git's
COPY_WRITE_EVENT = "review_copy_write_ended"
READY, STOPPED, TIME_OVER, FAILED = "ready", "stopped", "time_over", "failed"
# The answers of ``TaskModelWait.control_reason`` that say the time is over, and how a refusal says it; any other is a Stop.
TIME_WORDS = {"deadline": "the task deadline expired", "execution_deadline": "the time left for this review ran out",
              "absolute_ceiling": "the task reached its maximum running time"}
_SAY_AFTER_SEC = 60.0
_REASON_CHARS = 4000  # Git can name every file it did not write; the whole message goes with the caller's refusal
_LOOKUP_SEC = 60  # Git's own answers beside the write: a setting, a list of names
_HOMES = ("HOME", "XDG_CONFIG_HOME", "USERPROFILE", "APPDATA")  # lead Git to the user's attributes; the last two on Windows
# Asks Git for the line ending rule of every path that nothing else converts, as it follows from all that Git goes by:
# attribute files, their macros, its settings. None of the files it names is read. A Git before 2.38 does not answer.
LINE_RULES = ("ls-files", "-z", "--format=%(eolattr)%x09%(path)", "--", ":(attr:!filter !ident !working-tree-encoding)")
# macOS, for a copy written alone: 3.5 to 4 times faster than one process (#5070). Reviewers' copies are written
# side by side: with eight processes each, three of them took nearly twice as long on a calm disk.
_WORKERS = 8


class CopyWatch:
    """What one copy's write asks of its work, and what it tells: a progress line after a minute, an event at its end.

    ``control()`` is that one question, answered in the words of a model wait: one of ``TIME_WORDS``, a Stop's word, or
    none. An unreadable answer ends nothing. It is asked at every poll of the process, so it reads little and waits
    for nothing."""

    def __init__(self, whose: str = "", *, data_root: Any = None, task_id: str = "",
                 control: Optional[Callable[[], Optional[str]]] = None, progress: Optional[Callable[[str], None]] = None,
                 refusal: Optional[Callable[["CopyWatch"], Exception]] = None) -> None:
        self.whose, self.data_root, self.task_id = whose, data_root, task_id
        self._control, self._progress, self._refusal = control, progress, refusal
        self.ended = self.cause = ""  # what ended the write early (STOPPED or TIME_OVER) and the control's own word for it
        self.files: Optional[int] = None
        self.workers: Optional[int] = None  # as asked of Git here; None leaves Git's own setting
        self.cloned = False  # the copy started from a ready one (``ready_copy``)
        self._began: Optional[float] = None  # while the files are written
        self.write_seconds: Optional[float] = None  # from the first look for a ready copy to ``read-tree``'s end; None: nothing was written

    def __call__(self) -> bool:
        """The process wait's stop reader: True ends Git."""
        if self._progress is not None and self._began is not None and time.monotonic() - self._began >= _SAY_AFTER_SEC:
            say, self._progress = self._progress, None
            with contextlib.suppress(Exception):
                say(f"{self.whose} is still being written" + (f" ({self.files:,} files)" if self.files else "")
                    + "; nothing has been sent to the reviewer yet.")
        return self.heard()

    def heard(self) -> bool:
        """Whether this work was stopped or its time is over, asked now; the first such answer stands."""
        if not self.ended and self._control is not None:
            try:
                self.cause = str(self._control() or "")
            except Exception:  # an unread control is not a Stop
                log.debug("A reviewer copy's control could not be read", exc_info=True)
            if self.cause:
                self.ended = TIME_OVER if self.cause in TIME_WORDS else STOPPED
        return bool(self.ended)

    def refusal(self) -> Exception:
        """The caller's typed answer for a copy this watch ended."""
        return self._refusal(self) if self._refusal is not None else RuntimeError(f"code copy {self.ended}")

    @contextlib.contextmanager
    def recorded(self) -> Iterator["CopyWatch"]:
        """One preparation of one copy, from its start to a copy in place or the reason there is none."""
        began = time.monotonic()
        try:
            yield self
        except BaseException as exc:
            self._record(began, self.ended or FAILED, f"{type(exc).__name__}: {exc}")
            raise
        self._record(began, READY)

    def _record(self, began: float, outcome: str, reason: str = "") -> None:
        if self.data_root is None:
            return
        from ouroboros.redaction import mask_for_log
        from ouroboros.utils import append_jsonl, truncate_for_log, utc_now_iso

        try:
            load = [round(value, 1) for value in os.getloadavg()]
        except (AttributeError, OSError):  # Windows keeps none
            load = None
        try:
            reason = mask_for_log(reason)
            append_jsonl(pathlib.Path(self.data_root) / "logs" / "events.jsonl", {
                "ts": utc_now_iso(), "type": COPY_WRITE_EVENT, "task_id": self.task_id, "copy": self.whose,
                "outcome": outcome, **({"cause": self.cause} if self.cause else {}),
                **({"reason": truncate_for_log(reason, _REASON_CHARS)} if reason else {}),
                **({"reason_chars": len(reason)} if len(reason) > _REASON_CHARS else {}),  # its middle was cut out
                "seconds": round(time.monotonic() - began, 1), "write_seconds": self.write_seconds,
                "files": self.files, "cloned": self.cloned, "workers": self.workers, "load": load})
        except Exception:  # a record of the copy never decides the copy
            log.debug("A reviewer copy's outcome was not recorded", exc_info=True)


def copy_git(cmd: Sequence[str], *, cwd: Any, env: Dict[str, str], timeout: Optional[float],
             stop: Optional[Callable[[], Any]] = None) -> subprocess.CompletedProcess:
    """One Git command of a copy's writer, here or in the work domain. A return requires measured process-tree exit.
    A Stop carries the available exit evidence, possibly unknown. ``stop`` is asked again when Git did not start or ended with
    an error: a Stop heard there is the answer (``_stop_after``), never a failed copy its caller would replace or do
    without. Any other closed admission is a refusal that started nothing."""
    from ouroboros import work_domain
    from ouroboros.tools.shell_process import CommandAdmissionClosed, CommandStopped
    from supervisor.git_ops import _run_git_process_bounded

    owner = command_owner()

    def local(cmd: Sequence[str], *, cwd: Any, env: Any, timeout: Optional[float],
              capture_output: bool) -> subprocess.CompletedProcess:
        with owner.watch_local() if owner else contextlib.nullcontext():
            code, out, err = _run_git_process_bounded(cmd, cwd=cwd, env=env, timeout=timeout, text=False,
                                                     require_settled=True, raise_start_failure=True,
                                                     stop_code=OWNED_STOP_EXIT, stop=stop)
        return subprocess.CompletedProcess(cmd, code, out, err)

    try:
        ended = work_domain.run(cmd, cwd=str(cwd), env=env, timeout=timeout, capture_output=True, local_run=local, stop=stop)
    except CommandStopped:
        raise
    except Exception as exc:
        if stop is not None and stop():
            raise _stop_after(cmd, exc) from exc
        if isinstance(exc, CommandAdmissionClosed):
            raise work_domain.WorkDomainRefused(str(exc)) from exc
        raise
    if ended.returncode and stop is not None and stop():
        raise _stop_after(cmd, ended)
    return ended


def _stop_after(cmd: Sequence[str], measured: Any) -> Exception:
    """The ``CommandStopped`` of a command that had already failed by itself, with what its result or exception
    ``measured`` about its end: it never started, its whole tree ended (a returned result's always has), or unknown."""
    from ouroboros.tools.shell_process import CommandStopped

    returned = isinstance(measured, subprocess.CompletedProcess)
    unstarted = getattr(measured, "process_not_started", None) is True
    gone = returned or getattr(measured, "tree_ended", None) is True
    stopped = CommandStopped(cmd, *((measured.stdout, measured.stderr) if returned else ("", "")),
                             exit_observed=gone or unstarted)
    stopped.process_not_started, stopped.tree_ended = unstarted, gone
    stopped.returncode = measured.returncode if returned else None  # Git's own refusal, not an interrupted command
    return stopped


def write_files(git: Callable[..., subprocess.CompletedProcess], tree: str, watch: CopyWatch, *,
                env: Dict[str, str], checkout: Any = None, parallel: bool = False) -> subprocess.CompletedProcess:
    """Fill the copy ``git(args, env=, timeout=, stop=)`` works in with ``tree``, index and files. Submodules are
    never entered: their folders belong to the author's repository. ``checkout``: the copy's new folder, which macOS
    first fills from a ready copy; ``read-tree`` then writes what that left. ``parallel``: macOS may write it with
    several processes. The write names the copy's own folder as its work tree, so a repository common
    ``core.worktree`` shared by linked checkouts cannot pull it into the folder named THERE (#6808)."""
    if parallel:
        env, watch.workers = _parallel(git, env, watch)
    listed = _looked_up(git, ["ls-tree", "-r", "-z", "--name-only", tree], env, watch)
    if listed is not None and not listed.returncode:  # the count is told, never needed
        watch.files = (listed.stdout or b"").count(b"\0")
    began = watch._began = time.monotonic()
    try:
        watch.cloned = checkout is not None and start_from_ready(checkout, git, env, tree=tree, stop=watch)
        here = f"--work-tree={checkout}" if checkout is not None else "--work-tree=."
        return git([here, "read-tree", "--reset", "-u", "--no-recurse-submodules", "--no-sparse-checkout", tree],
                   env=env, timeout=None, stop=watch)
    except BaseException as exc:
        if getattr(exc, "process_not_started", None) is True and not watch.cloned:
            began = None
        raise
    finally:
        watch._began = None
        if began is not None:
            watch.write_seconds = round(time.monotonic() - began, 1)


def wrote_unconverted(git: Callable[..., subprocess.CompletedProcess], copy: pathlib.Path, watch: CopyWatch, *,
                      env: Dict[str, str]) -> str:
    """The digest of Git's answer to ``LINE_RULES``, if ``write_files`` filled ``copy`` with the tree's own words, line
    endings apart, else ``""``: no rule Git went by (the tree's, the repository's ``info/attributes``, the user's
    default file) gives one of its paths a ``filter``, ``ident`` or ``working-tree-encoding``. One look at the index and
    those rules, which reads none of the copy's files and runs no filter. It is asked beside the copy, where Git finds
    no ``.gitattributes`` and so takes the index's, as the write did: on disk that file can itself be converted. A
    relative path leads elsewhere from there than it led the write, so a home that is not absolute is no, and so is any
    ``core.attributesFile``, whatever it names. Anything but a whole and silent answer is no."""
    quiet = {**env, **{key: "0" for key in os.environ if key.startswith("GIT_TRACE")}}
    quiet.pop("GIT_CONFIG", None)  # of Git's commands only ``config`` obeys it
    if any(quiet.get(key) and not pathlib.PurePath(quiet[key]).is_absolute() for key in _HOMES):
        return ""
    named = _looked_up(git, ["config", "--get", "core.attributesFile"], quiet, watch)
    if named is None or named.returncode != 1 or named.stdout or named.stderr:  # 1 and silent: none is configured
        return ""
    ruled = _looked_up(git, ["-C", str(copy.parent), f"--git-dir={copy / '.git'}", "--work-tree=.", *LINE_RULES],
                       quiet, watch)
    if ruled is None or ruled.returncode or ruled.stderr or (ruled.stdout or b"").count(b"\0") != watch.files:
        return ""
    return hashlib.sha256(ruled.stdout or b"").hexdigest()


def _looked_up(git: Callable[..., subprocess.CompletedProcess], args: Sequence[str], env: Dict[str, str],
               watch: CopyWatch) -> Optional[subprocess.CompletedProcess]:
    """What Git answers beside the write, or None: only a Stop or the ended time is passed on, never a failed look."""
    from ouroboros.tools.shell_process import CommandStopped

    try:
        return git(args, env=env, timeout=_LOOKUP_SEC, stop=watch)
    except CommandStopped:
        raise
    except Exception:
        return None


def _parallel(git: Callable[..., subprocess.CompletedProcess], env: Dict[str, str], watch: CopyWatch) -> tuple:
    """macOS only: ask Git for several checkout processes, unless a setting it reads here already says how many.
    Elsewhere nothing was measured, and Git's own default stays."""
    from ouroboros.git_observation import with_git_config

    if not IS_MACOS:
        return env, None
    chosen = _looked_up(git, ["config", "--get", "checkout.workers"], env, watch)
    if chosen is None or chosen.returncode != 1 or (chosen.stdout or b"").strip():  # set, or unknown: leave it
        return env, None
    workers = min(_WORKERS, os.cpu_count() or 1)
    asked = with_git_config(env, "checkout.workers", str(workers))
    return asked, None if asked == env else workers
