"""What a work tree holds now, read without waiting for one of its files.

A file can lie in the cloud, on a dead disk or behind a Git filter that hangs, and then a read of it does not come
back. ``changed_tree`` is ``git status`` and ``git_path_fingerprints`` the bytes and modes of named files, each by one
deadline: a file that gives no answer is ``unread`` beside the others' facts, which proves neither a change nor
equality. Whose a change is, ``mutation_attribution`` decides from these facts.
"""

from __future__ import annotations

import hashlib
import logging
import os
import pathlib
import posixpath
import re
import shutil
import stat
import subprocess
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import suppress
from contextvars import copy_context
from typing import Any, Callable, Dict, Iterable, Mapping, NamedTuple, Optional, Sequence

from ouroboros import work_domain
from ouroboros.git_observation import _pathspec_batches, git_output_line, git_rules_unread, host_git_env, nul_git_rows
from ouroboros.work_domain_commands import command_owner

OBSERVE_SEC = 20.0  # one whole observation of a work tree, its Git and its own reads together
_ASK_SEC = 2.0  # how long Git may stay silent about small files on a computer that is not overloaded, and
_ASK_PACES = 5  # on one that is, as many times what it just took to list the suspects without opening any
_ASK_SHARE = 0.7  # of the time left; the rest is for the list itself and the fingerprints
_ASK_EACH_SEC = 0.002  # many files earn more time, and
_ASK_BYTES_PER_SEC = 100 * 1024 * 1024  # large ones: slower than a disk, so size alone is not silence
_STAT_AT_ONCE = 16
_LEFT_OUT = 500  # answered files the list need not read again; Git compares each name with every tracked one
_ASK_AT_ONCE = 8  # batches asked side by side: a silent file holds one of them, not the others
_ASK_LARGE_AT_ONCE = 4  # files that earn more time than a silent one costs, each alone and beside the batches
SF_DATALESS = 0x40000000  # <sys/stat.h>, macOS: an evicted (File Provider) file; opening it would download it
# Full-content hashing is bounded: a dirty artifact bigger than this records a
# size-only fingerprint. Such an observation cannot establish exact predecessor
# content and therefore never authorizes a transfer by matching size alone.
_FINGERPRINT_MAX_BYTES = 32 * 1024 * 1024
_READ_AT_ONCE = 8  # fingerprint reads side by side: a silent file holds one of them, not the others
_READ_SEC = 4.0  # what the files get together before the silent ones are named; many or large ones earn more
_READ_EACH_SEC = 0.02
_READ_BYTES_PER_SEC = 100 * 1024 * 1024
# One row of ``ls-files --debug -z``: the name and the second of the date its index entry holds.
_INDEX_ROW = re.compile(rb"([^\0]+)\0  ctime: \d+:\d+\n  mtime: (\d+):\d+\n  dev: \d+\tino: \d+\n"
                        rb"  uid: \d+\tgid: \d+\n  size: \d+\tflags: [0-9a-f]+\n")
_CLOSED = "warning: could not open directory '"
_RULES_UNREAD = "Git could not read the rules for it"
_last_unread: Dict[str, Dict[str, Dict[str, Any]]] = {}  # per root: the files silent in this process's latest reading


class TreeUnlisted(RuntimeError):
    """Which files of a work tree differ could not be established in time: unknown, never "nothing changed"."""


class TreeReading(NamedTuple):
    names: list[str]  # changed files, one name per record field of ``git status``: both sides of a rename
    unread: Dict[str, Dict[str, Any]]  # may have changed, nobody could tell: ``{unread: why, size, mtime_ns}``


def _tracked_git(cmd: Sequence[str], *, cwd: Any, env: Any = None, timeout: Optional[float] = None,
                 **_ignored: Any) -> subprocess.CompletedProcess:
    """``work_domain.run``'s ``local_run``: at the limit the whole process group ends, a clean filter Git started too."""
    from supervisor.git_ops import _run_git_process_bounded

    code, out, err = _run_git_process_bounded(list(cmd), cwd=cwd, env=env, timeout=timeout, text=False, require_settled=True)
    return subprocess.CompletedProcess(list(cmd), code, out, err)


def bounded_git(root: Any, *args: str, deadline: float, ok: Sequence[int] = (0,),
                env: Mapping[str, str] | None = None) -> tuple[bytes, str]:
    """``(stdout, stderr)`` of one Git read of a work tree that ends, with every filter it started, by ``deadline``
    (``time.monotonic``); an error or no answer raises ``TreeUnlisted``. Its messages are read, so they are English: a
    container does not receive a value the service has too (``work_domain``), hence the other name of the same locale."""
    left = deadline - time.monotonic()
    if left <= 0:
        raise TreeUnlisted(f"no time left for git {args[0]}")
    try:
        done = work_domain.run(["git", *args], cwd=str(root), capture_output=True, check=False, timeout=left,
                               env={**host_git_env({key: value for key, value in os.environ.items() if key != "GIT_DIFF_OPTS"}),
                                    "GIT_LITERAL_PATHSPECS": "0", "LC_ALL": "POSIX" if os.environ.get("LC_ALL") == "C" else "C",
                                    **(env or {})},
                               **({} if command_owner() else {"local_run": _tracked_git}))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise TreeUnlisted(f"git {args[0]} gave no answer: {exc}"[:400]) from exc
    stderr = (done.stderr or b"").decode("utf-8", "surrogateescape")
    if done.returncode not in ok:
        raise TreeUnlisted(f"git {args[0]} failed (rc {done.returncode}): {stderr.strip()}"[:400])
    return done.stdout or b"", stderr


def _status_names(raw: bytes) -> list[str]:
    rows, names = iter(raw.split(b"\0")), []
    for row in rows:
        if not row:
            continue
        source = next(rows, b"") if b"R" in row[:2] or b"C" in row[:2] else None
        if len(row) < 4 or source == b"":
            raise TreeUnlisted("malformed git porcelain row")
        names.extend(part.decode("utf-8", "surrogateescape") for part in (row[3:], source) if part)
    return names


def _answers(ask: Callable[[Any, threading.Event], Any], items: Iterable[Any], end: float, *,
             at_once: int, name: str) -> dict:
    """What ``ask(item, stop)`` returned or raised for each item, in this order and several at once; an item without an
    entry gave no answer by ``end``. On daemon threads, since the system may hold a question about a dead disk for good:
    it cannot be ended, only left. ``stop`` is set once nobody waits any more. If the system gives no more threads,
    those it gave do the work; without any, nothing answers."""
    done: dict = {}
    todo, stop = deque(items), threading.Event()

    def work() -> None:
        while not stop.is_set():
            try:
                item = todo.popleft()
            except IndexError:
                return
            try:
                done[item] = ask(item, stop)
            except (OSError, ValueError, RuntimeError) as exc:
                done[item] = exc

    threads: list[threading.Thread] = []
    with suppress(RuntimeError):
        for _ in range(min(at_once, len(todo))):
            thread = threading.Thread(target=copy_context().run, args=(work,), daemon=True, name=name)
            thread.start()
            threads.append(thread)
    for thread in threads:
        thread.join(max(0.0, end - time.monotonic()))
    stop.set()
    return dict(done)


def _stats(root: Any, paths: Sequence[str], deadline: float) -> Dict[str, os.stat_result]:
    """Each path's own metadata, without those that have none now. Side by side, as Git asks for it: of a tree nobody
    has touched for a while one after the other can cost a millisecond each. No answer by ``deadline`` is
    ``TreeUnlisted``."""
    found = _answers(lambda path, _stop: work_domain.lstat(pathlib.Path(root) / path), paths, deadline,
                     at_once=_STAT_AT_ONCE, name="git-stat")
    if len(found) < len(set(paths)):
        raise TreeUnlisted("the metadata of the tracked files did not come in time")
    return {path: found[path] for path in paths if not isinstance(found[path], Exception)}


def _index_names(root: Any, index: pathlib.Path, deadline: float) -> tuple[list[str], list[str], int]:
    """``(tracked files, those that may be as new as the index, the index's own second)``. The index holds each file's
    date, so one Git read tells and no file is looked at. Git promises no format of that listing: under an unknown one
    every file may be young."""
    raw, _ = bounded_git(root, "ls-files", "--debug", "-z", deadline=deadline)
    stamp = _file_stamp(index, deadline)
    second = stamp[2] // 10**9 if stamp else 0
    rows = list(_INDEX_ROW.finditer(raw))
    known = sum(row.end() - row.start() for row in rows) == len(raw)
    if not known:
        raw, _ = bounded_git(root, "ls-files", "-z", deadline=deadline)
    names = [row[1] for row in rows] if known else [name for name in raw.split(b"\0") if name]
    young = [row[1] for row in rows if int(row[2]) >= second] if known else names
    tracked, may_be_young = (list(dict.fromkeys(name.decode("utf-8", "surrogateescape") for name in some))
                             for some in (names, young))
    return tracked, may_be_young, second


def _refused(errors: str, tracked: Sequence[str]) -> list[str]:
    """The tracked files whose metadata the system refused, as in a folder that may be listed but not entered: Git only
    writes ``name: reason`` and lists them neither as changed nor as deleted."""
    if not errors:
        return []
    named = {line.rpartition(": ")[0] for line in errors.split("\n")}
    return [path for path in tracked if path in named or ("\n" in path and f"\n{path}: " in f"\n{errors}")]


def _closed_folders(warnings: str) -> list[str]:
    """The folders Git could not open, each with its slash. Git writes a control character of a name as ``?``, but a line
    feed as it is: such a folder counts with the nearest one above it that is known by name. Without any, or if the
    message was cut, the list is incomplete."""
    folders = []
    for text in re.split("^" + re.escape(_CLOSED), warnings, flags=re.MULTILINE)[1:]:
        name, closed, _ = text.partition("/': ")
        folder = f"{name}/".partition("?")[0].rpartition("/")[0]
        if not closed or not folder:
            raise TreeUnlisted(f"a folder could not be opened: {text.strip()}"[:400])
        folders.append(f"{folder}/")
    return folders


def _rules_unread(warnings: str) -> list[str]:
    """Git lists files by the rules it could read: without one of the repository's own (``git_rules_unread``) the list
    is another tree's, and says so only here. The others that it could not read are returned (``_in_doubt``)."""
    own, others = git_rules_unread(warnings)
    if own:
        raise TreeUnlisted(f"git could not read its rules: {own}"[:400])
    return others


def _in_doubt(root: Any, rules: Iterable[str], names: Sequence[str], new: set[str], deadline: float) -> set[str]:
    """Those of the listed ``names`` that may be listed only because Git could not read ``rules``: files that a personal
    ignore rule hid at an earlier look, or that differ only without a personal attribute, such as a line ending.
    Whether an earlier look had read them, no look can tell.

    An ignore file hides ``new`` files only; any other file, one of unknown kind included, puts every change in doubt.
    So does a closed personal configuration, which ``status`` passes over in silence. Git names the files it reads as
    such, and one that it is told to include must be readable if it is there. A Git before 2.42 cannot name them: its
    ``config --global`` speaks of one, and a closed second one beside it stays unseen. A link in the place of the
    repository's own rules is no gap while it is tracked and unchanged, since it then says the same in every look."""
    if not names:
        return set()
    raw, _ = bounded_git(root, "var", "GIT_CONFIG_GLOBAL", deadline=deadline, ok=(0, 1, 129))  # 1: none, 129: unknown
    files = [file for file in raw.decode("utf-8", "surrogateescape").splitlines() if file]
    # Git includes no relative file from here: one alone, as Windows' null device (``nul``), is read by ``--global``.
    alone = len(files) == 1 and not (files[0].startswith("/") or os.path.isabs(files[0]))
    include = [] if alone else [part for file in files for part in ("-c", f"include.path={file}")]
    _, errors = bounded_git(root, *include, "config", *(() if include else ("--global",)), "--get", "core.excludesFile",
                            deadline=deadline, ok=(0, 1, 128))  # 128: a closed one, or there is no HOME
    if files and ("fatal: " in errors or alone and "warning: unable to " in errors):
        return set(names)
    rules = {*rules, *_rules_unread(errors)}
    links = {rule for rule in rules if not (rule.startswith("../") or os.path.isabs(rule))} - set(names)
    if links:
        tracked, _ = bounded_git(root, "ls-files", "--full-name", "-z", "--", *(f":(top,literal){rule}" for rule in links),
                                 deadline=deadline)
        rules -= links & {name.decode("utf-8", "surrogateescape") for name in tracked.split(b"\0")}
    if not rules:
        return set()
    personal, _ = bounded_git(root, "config", "--path", "--get", "core.excludesFile", deadline=deadline, ok=(0, 1))
    ignores = all(rule == git_output_line(personal) or rule.endswith((".gitignore", "/git/ignore", "/info/exclude"))
                  for rule in rules)
    return new.intersection(names) if ignores else set(names)


def _suspects(root: Any, index: pathlib.Path, folder: str, deadline: float,
              ) -> tuple[Dict[str, Optional[os.stat_result]], list[str], Dict[str, str], float]:
    """The tracked files Git would have to open, each with its metadata; those it was refused any metadata of
    (``_refused``); the environment in which Git opens no young one; and what one Git call takes just now.

    Young is a file as new as the index: Git opens it even if its stat data stands, because it can have been edited in
    the moment it was added. Many are after a clone, any under an index with an earlier date, usually none. Most builds
    of Git compare whole seconds; one that compares nanoseconds opens fewer. The others are those whose stat data moved
    while the mode stayed: a new date over equal bytes and an edit look alike. ``diff-files`` names them. Lest it
    opens a young one, it reads a copy of the index in ``folder``, dated after them all, by which their stat data alone
    says that they are clean: whoever uses it asks about them apart. A file that size already proves changed may be
    among them."""
    command = ["diff-files", "--raw", "--no-abbrev", "--no-renames", "--ignore-submodules=dirty", "-z"]
    tracked, may_be_young, second = _index_names(root, index, deadline)
    young, env = {path: info for path, info in _stats(root, may_be_young, deadline).items()
                  if stat.S_ISREG(info.st_mode) and info.st_mtime_ns // 10**9 >= second}, {}
    if young and work_domain.is_work(root):  # its Git runs elsewhere and sees no file of ours: name them instead
        batches = list(_pathspec_batches(["git", *command], young))
        if len(batches) > 1:
            raise TreeUnlisted(f"{len(young)} files are as new as the index")
        command += ["--", ":(top)", *(spec.replace(":(literal)", ":(exclude,literal)", 1) for spec in batches[0])]
    elif young:
        env["GIT_INDEX_FILE"] = os.path.join(folder, "index")
        copied = _answers(lambda target, _stop: shutil.copyfile(index, target), [env["GIT_INDEX_FILE"]], deadline,
                          at_once=1, name="git-index").get(env["GIT_INDEX_FILE"], "no answer in time")
        if copied != env["GIT_INDEX_FILE"]:
            raise TreeUnlisted(f"the index could not be copied: {copied}")
        later = max(info.st_mtime_ns for info in young.values()) // 10**9 + 2
        os.utime(env["GIT_INDEX_FILE"], (later, later))
    began = time.monotonic()
    raw, errors = bounded_git(root, *command, deadline=deadline, env=env)
    pace = time.monotonic() - began
    try:
        fields, moved, unmerged = nul_git_rows(raw), [], set()
    except ValueError as exc:
        raise TreeUnlisted(str(exc)) from exc
    for meta, name in zip(fields[0::2], fields[1::2]):
        old, new, _old_oid, _new_oid, code = meta[1:].split()
        path = name.decode("utf-8", "surrogateescape")
        if code == b"U":  # a conflict may also have a second row; status names it without opening the file
            unmerged.add(path)
        elif code == b"M" and old == new:
            moved.append(path)
    known = {**young, **_stats(root, [path for path in moved if path not in young], deadline)}
    return ({path: known.get(path) for path in dict.fromkeys((*young, *moved)) if path not in unmerged},
            _refused(errors, tracked), env, pace)


def _ask_about(root: Any, sizes: Mapping[str, int], options: Sequence[str], deadline: float,
               pace: float, rules: list[str] | None = None) -> tuple[set[str], set[str]]:
    """``(changed, silent)`` of the files in ``sizes``: ``status`` on literal paths, new files included, since one of
    them may have left the index meanwhile, or have become a folder: then what it holds is changed too. Batches run
    side by side; one that does not answer is split at once until the silent file stands alone. So a batch holds no more
    bytes than earn it the time of one silence, and at most half of the time left. A larger file is asked about alone,
    in places of its own: however long it stays silent, it takes no time from the others. ``pace`` is what one Git call
    takes just now.

    One silence proves nothing yet, since an overloaded computer can stand still for seconds and a file named silent
    stays so for a whole task. So the files silent alone are asked about once more, together and after all batches. First
    the pace is taken anew by a call that opens no file: it lasts as long as the standstill does, and a slower Git gets
    more time. Rules of the repository Git could not read are ``TreeUnlisted``; the others are added to ``rules``."""
    command = ["status", "--porcelain=v1", "-z", "--untracked-files=all", "--no-renames",
               *(option for option in options if option.startswith("--ignore-submodules")), "--"]
    light = _ASK_SEC * _ASK_BYTES_PER_SEC  # bytes that earn no more than the time of one silence

    def split(paths: list[str]) -> list[list[str]]:
        step, groups, weight = -(-len(paths) // _ASK_AT_ONCE) or 1, [], 0.0
        for path in paths:
            if not groups or len(groups[-1]) == step or weight + sizes[path] > light:
                groups.append([])
                weight = 0.0
            groups[-1].append(path)
            weight += sizes[path]
        return [[spec.removeprefix(":(literal)") for spec in specs] for group in groups
                for specs in _pathspec_batches(["git", *command], group)]

    def ask(batch: list[str]) -> Optional[set[str]]:
        now = time.monotonic()
        allowed = (max(_ASK_SEC, _ASK_PACES * pace) + len(batch) * _ASK_EACH_SEC
                   + sum(sizes[path] for path in batch) / _ASK_BYTES_PER_SEC)
        if len(batch) > 1:
            allowed = min(allowed, (deadline - now) / 2)
        try:
            raw, warnings = bounded_git(root, *command, *(f":(literal){path}" for path in batch),
                                        deadline=min(deadline, now + allowed))
        except TreeUnlisted:
            return None
        others = _rules_unread(warnings)
        if rules is not None:
            rules.extend(others)
        if any(folder.startswith(f"{path}/") for folder in _closed_folders(warnings) for path in batch):
            return None  # one of them has become a folder, and Git could not look into it
        return set(_status_names(raw))

    changed: set[str] = set()
    silent: set[str] = set()
    alone: list[str] = []
    again: set[str] = set()
    pending: Dict[Future, list[str]] = {}
    with (ThreadPoolExecutor(max_workers=_ASK_AT_ONCE, thread_name_prefix="git-ask") as batches,
          ThreadPoolExecutor(max_workers=_ASK_LARGE_AT_ONCE, thread_name_prefix="git-ask-large") as large):

        def submit(asked: list[list[str]]) -> None:
            for batch in asked:
                pool = large if sizes[batch[0]] > light else batches
                pending[pool.submit(copy_context().run, ask, batch)] = batch  # each thread as its caller

        try:
            submit(split(sorted(sizes, key=lambda path: sizes[path])))
            while pending or alone:
                if alone and all(sizes[batch[0]] > light for batch in pending.values()):
                    began = time.monotonic()
                    with suppress(TreeUnlisted):
                        bounded_git(root, "ls-files", "-z", deadline=deadline)
                    pace = max(pace, time.monotonic() - began)
                    again.update(alone)
                    submit([[path] for path in alone])
                    alone = []
                for answer in wait(pending, return_when=FIRST_COMPLETED).done:
                    batch = pending.pop(answer)
                    names = answer.result()
                    if names is not None:
                        changed |= names
                    elif batch[0] in again or time.monotonic() >= deadline:
                        silent.update(batch)
                    elif len(batch) == 1:
                        alone.extend(batch)
                    else:
                        submit(split(batch))
        finally:
            for answer in pending:  # after a failure: what has not begun does not begin
                answer.cancel()
    return changed, silent


def last_unread(root: Any) -> Dict[str, Dict[str, Any]]:
    """What this process's latest ``changed_tree`` of ``root`` could not read: a command's own look need not ask again."""
    return _last_unread.get(str(root), {})


def changed_tree(root: Any, *, deadline: float, known: Mapping[str, Mapping[str, Any]] | None = None,
                 options: Sequence[str] = ("--untracked-files=all", "--ignore-submodules=dirty", "--no-renames"),
                 attributing: bool = True) -> TreeReading:
    """What ``git status`` with ``options`` lists, without waiting for one file: a file on another disk, behind a stalled
    clean filter or evicted to the cloud is named ``unread`` beside the list, never taken for clean.

    ``status`` opens a file only when its stat data moved or it is as new as the index (``_suspects``). Those files are
    asked about first, side by side and in bounded batches (``_ask_about``); one ``status`` of the whole tree then
    answers for everything else. It leaves out the unread, and opens no answered file only for being new. If ``options``
    let Git pair a rename or a copy, it sees every changed file, since a pair is known only from both its sides.
    An evicted file, and one of ``known`` (an earlier ``unread``) with the same size and date, is not asked about at
    all. A folder Git could not open is unread as a whole, under its name with a slash.

    A personal rule file can be readable at one look and closed at the next, and then the files it hid would read as
    changed since. So a change that may be listed only for want of such rules is unread too (``_in_doubt``).
    ``attributing=False`` leaves it in the list, for a caller that asks what Git shows and not whose it is.

    All these answers belong to one index: one that anybody wrote between the first and the last of them could have
    taken a file out of every answer (``git add``, ``git restore --staged``), so the look is repeated while there is
    time. No complete list of one index by ``deadline`` is ``TreeUnlisted``.
    """
    index, known = _index_path(root, deadline), dict(known or {})
    while True:
        before = _file_stamp(index, deadline)
        with tempfile.TemporaryDirectory(prefix="ouro-index-", ignore_cleanup_errors=True) as folder:
            reading = _look(root, deadline, known, options, index, folder, attributing)
        if _file_stamp(index, deadline) == before:
            break
        known.update(reading.unread)  # what was silent a moment ago costs the next look nothing
    if len(_last_unread) >= 64:
        _last_unread.clear()
    _last_unread[str(root)] = {path: row for path, row in reading.unread.items() if not path.endswith("/")}
    return reading


def _index_path(root: Any, deadline: float) -> pathlib.Path:
    """The index Git uses for ``root``, a linked worktree's own included. A Git before 2.31 repeats the option it does
    not know, exits 0 and answers from the folder it ran in."""
    asked = "--path-format=absolute"
    raw, _ = bounded_git(root, "rev-parse", asked, "--git-path", "index", deadline=deadline)
    address = git_output_line(raw.removeprefix(f"{asked}\n".encode()).removeprefix(f"{asked}\r\n".encode()))
    if not address:
        raise TreeUnlisted(f"git did not name the index of {root}")
    try:
        if not work_domain.is_work(root):
            return pathlib.Path(root) / address
        return work_domain.mapped_host_path(posixpath.normpath(posixpath.join(work_domain.container_path(root), address)))
    except ValueError as exc:
        raise TreeUnlisted(f"the index of {root} cannot be watched: {exc}") from exc


def _file_stamp(path: pathlib.Path, deadline: float) -> tuple:
    info = _answers(lambda index, _stop: work_domain.lstat(index), [path], deadline,
                    at_once=1, name="git-index").get(path)
    if isinstance(info, FileNotFoundError):
        return ()  # no index yet
    if info is None or isinstance(info, Exception):
        raise TreeUnlisted(f"the index cannot be watched: {info or 'no answer in time'}")
    return info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _look(root: Any, deadline: float, known: Mapping[str, Mapping[str, Any]], options: Sequence[str],
          index: pathlib.Path, folder: str, attributing: bool = True) -> TreeReading:
    """One look of ``changed_tree``, whichever state of ``index`` it met."""
    unread: Dict[str, Dict[str, Any]] = {}
    sizes: Dict[str, int] = {}
    rules: list[str] = []
    suspects, refused, env, pace = _suspects(root, index, folder, deadline)
    for path, info in suspects.items():
        if info is None:
            sizes[path] = 0
            continue
        stamp, earlier = {"size": int(info.st_size), "mtime_ns": int(info.st_mtime_ns)}, known.get(path) or {}
        if getattr(info, "st_flags", 0) & SF_DATALESS:
            unread[path] = {"unread": "not on this disk", **stamp}
        elif (earlier.get("unread", _RULES_UNREAD) != _RULES_UNREAD  # rules can be back, and it is not the file's silence
              and all(earlier.get(key) == value for key, value in stamp.items())):
            unread[path] = {"unread": str(earlier["unread"]), **stamp}
        else:
            sizes[path] = stamp["size"]
            unread[path] = {"unread": "no answer in time", **stamp}  # until Git answers
    left = deadline - time.monotonic()
    changed, silent = (_ask_about(root, sizes, options, time.monotonic() + left * _ASK_SHARE, pace, rules)
                       if sizes else (set(), set()))
    unread = {path: row for path, row in unread.items() if path not in sizes or path in silent}
    unread.update((path, {"unread": "no answer in time"}) for path in silent if path not in unread)
    command = ["status", "--porcelain=v1", "-z", *options]
    # Left out: the unread, and of the answered files the largest, which are then read once. A changed one stays if Git
    # may pair files: without it the other side of its rename or copy would read as an addition or a deletion.
    answered = sizes.keys() - unread.keys() - (set() if "--no-renames" in options else changed)
    ordered = [*unread, *sorted(answered, key=lambda path: -sizes[path])[:_LEFT_OUT]]
    left_out = [spec.removeprefix(":(literal)") for spec in next(_pathspec_batches(["git", *command], ordered), [])]
    if len(left_out) < len(unread):
        raise TreeUnlisted(f"{len(unread)} files gave no answer in time")
    raw, warnings = bounded_git(root, *command, *(("--", ":(top)", *(f":(exclude,literal){path}" for path in left_out))
                                                  if left_out else ()), deadline=deadline, env=env)
    rules.extend(_rules_unread(warnings))
    closed = _closed_folders(warnings)
    unread.update((path, {"unread": "metadata refused"}) for path in refused if not path.startswith(tuple(closed)))
    unread.update((path, {"unread": "folder could not be opened"}) for path in closed)
    names = _status_names(raw)
    names.extend(sorted(changed.difference(names)))
    if attributing:
        new = {row[3:].decode("utf-8", "surrogateescape") for row in raw.split(b"\0") if row.startswith(b"?? ")}
        doubt = _in_doubt(root, rules, names, new | (changed - sizes.keys()), deadline)
        facts = _answers(lambda path, _stop: work_domain.lstat(pathlib.Path(root) / path),
                         sorted(path for path in doubt if not path.endswith("/")), deadline,
                         at_once=_STAT_AT_ONCE, name="git-stat")
        for path in doubt:  # with its size and date, which show later that nobody has touched it since
            info = facts.get(path)
            unread[path] = {"unread": _RULES_UNREAD, **({} if info is None or isinstance(info, Exception) else {
                "size": int(info.st_size), "mtime_ns": int(info.st_mtime_ns)})}
        names = [name for name in names if name not in doubt]
    return TreeReading(names, unread)


def _digest(path: pathlib.Path, size: int, stop: threading.Event) -> str:
    """A regular file's sha256, or "" once a file over the hashing limit has shown that it can be read. A work path's
    bytes come through the confined intake, never a service open of its pathname; the read of a file nobody waits for
    any more ends at its next chunk."""
    whole = size <= _FINGERPRINT_MAX_BYTES
    if work_domain.is_work(path):
        if whole:
            return str(work_domain.measure(path)["sha256"])
        work_domain.read_bytes(path, limit=1)
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            if not whole:
                return ""
            if stop.is_set():
                raise TimeoutError("no answer in time")
            digest.update(chunk)
    return digest.hexdigest()


def _digests(sizes: Mapping[pathlib.Path, int], deadline: float) -> dict[pathlib.Path, str | Exception]:
    """The sha256 of each file, or why it could not be read; a file without an entry did not answer in time. The smallest
    come first; a read nobody waits for any more ends at its next chunk."""
    earned = _READ_SEC + len(sizes) * _READ_EACH_SEC + (
        sum(size for size in sizes.values() if size <= _FINGERPRINT_MAX_BYTES) / _READ_BYTES_PER_SEC)
    return _answers(lambda path, stop: _digest(path, sizes[path], stop), sorted(sizes, key=lambda path: sizes[path]),
                    min(deadline, time.monotonic() + earned), at_once=_READ_AT_ONCE, name="fingerprint")


def _facts(path: pathlib.Path) -> tuple[os.stat_result, str]:
    info = work_domain.lstat(path)
    return info, work_domain.readlink(path) if stat.S_ISLNK(info.st_mode) else ""


def path_fingerprints(root: pathlib.Path, paths: Iterable[str], deadline: float | None = None,
                       ) -> dict[str, dict[str, Any]]:
    """Fingerprint exact known paths without walking any parent directory and without waiting for one of them: a file
    that did not answer by ``deadline``, could not be opened or is not on this disk is ``unread``, with why."""
    return _fingerprints(root, paths, time.monotonic() + OBSERVE_SEC if deadline is None else deadline)[0]


def _fingerprints(root: pathlib.Path, paths: Iterable[str],
                  deadline: float) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """``path_fingerprints``, and the mode of each regular file from the same look at its metadata. That look comes
    first and leaves the reads at least half of the time, whatever does not answer it."""
    paths, now = list(dict.fromkeys(paths)), time.monotonic()
    facts = _answers(lambda name, _stop: _facts(root / name), paths,
                     now + min((deadline - now) / 2, _READ_SEC + len(paths) * _READ_EACH_SEC),
                     at_once=_STAT_AT_ONCE, name="fingerprint-stat")
    rows: dict[str, dict[str, Any]] = {}
    sizes: dict[pathlib.Path, int] = {}
    modes: dict[str, int] = {}
    for name in paths:
        fact = facts.get(name)
        if fact is None:
            rows[name] = {"kind": "unknown", "unread": "no answer in time"}
        elif isinstance(fact, (FileNotFoundError, NotADirectoryError)):
            rows[name] = {"kind": "missing"}
        elif isinstance(fact, OSError):
            rows[name] = {"kind": "unknown", "unread": type(fact).__name__}
        elif isinstance(fact, Exception):
            raise fact
        else:
            info, target = fact
            size = int(info.st_size)
            if stat.S_ISLNK(info.st_mode):
                rows[name] = {"kind": "symlink", "target": target}
            elif stat.S_ISREG(info.st_mode):
                modes[name] = info.st_mode
                away = getattr(info, "st_flags", 0) & SF_DATALESS
                rows[name] = {"kind": "file", "size": size, "mtime_ns": int(info.st_mtime_ns),
                              "unread": "not on this disk" if away else "no answer in time"}  # until it is read
                if not away:
                    sizes[root / name] = size
            elif stat.S_ISDIR(info.st_mode):
                # Deliberately do not recurse.  user_files may be the owner's home and
                # the contract permits only declared targets / existing artifact refs.
                rows[name] = {"kind": "directory"}
            else:
                rows[name] = {"kind": "other", "size": size}
    answers = _digests(sizes, deadline) if sizes else {}
    for name, row in rows.items():
        answer = answers.get(root / name)
        if isinstance(answer, FileNotFoundError):
            rows[name] = {"kind": "missing"}
        elif isinstance(answer, Exception):
            row["unread"] = type(answer).__name__ if isinstance(answer, OSError) else "OSError"
        elif answer is not None:
            row.update({"sha256": answer} if answer else {"sha256_skipped": "over_size_cap"})
            del row["unread"], row["mtime_ns"]
    return rows, modes


def git_path_fingerprints(root: pathlib.Path, paths: Iterable[str], deadline: float | None = None,
                           unread: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, dict[str, Any]]:
    """Capture content and ordinary Git staging modes with one config/index read.

    Only regular files need an additional mode fact: symlink targets and absence
    already describe their Git type. Missing mode evidence remains unknown.
    ``core.filemode=false`` takes the indexed mode (default 100644) and
    ``core.symlinks=false`` keeps an indexed symlink mode; the index is only read.
    A file of ``unread`` already gave Git no answer: it keeps that fact and is not opened.
    """
    deadline = time.monotonic() + OBSERVE_SEC if deadline is None else deadline
    unread, paths = unread or {}, list(paths)
    fingerprints, live_modes = _fingerprints(root, [path for path in paths if path not in unread], deadline)
    files = {path: row for path, row in fingerprints.items() if row.get("kind") == "file"}
    fingerprints.update((path, {"kind": "directory" if path.endswith("/") else "file", **unread[path]})
                        for path in paths if path in unread)
    if not files:
        return fingerprints
    for row in files.values():
        row["git_mode"] = None
    try:
        config, _ = bounded_git(root, "config", "--type=bool", "--null", "--get-regexp",
                                r"^core\.(filemode|symlinks)$", deadline=deadline, ok=(0, 1))
        options = dict(row.split("\n", 1) for row in config.decode("utf-8", "surrogateescape").split("\0") if row)
        modes, unmerged = {}, set()
        staged, _ = bounded_git(root, "ls-files", "--stage", "-z", deadline=deadline)
        for entry in staged.decode("utf-8", "surrogateescape").split("\0"):
            if not entry:
                continue
            metadata, path = entry.split("\t", 1)
            mode, _oid, stage = metadata.split()
            if path in files:
                if stage == "0":
                    modes[path] = mode
                else:
                    unmerged.add(path)
        for path, row in files.items():
            if path in unmerged:
                continue
            indexed = modes.get(path)
            if options.get("core.symlinks", "true") == "false" and indexed == "120000":
                row["git_mode"] = indexed
            elif options.get("core.filemode", "true") == "false":
                row["git_mode"] = indexed if indexed in {"100644", "100755"} else "100644"
            else:
                row["git_mode"] = "100755" if live_modes[path] & stat.S_IXUSR else "100644"
    except (OSError, RuntimeError, ValueError):
        logging.getLogger(__name__).debug("Git fingerprint mode unavailable", exc_info=True)
    return fingerprints


def fingerprint_matches(previous: Any, current: Any) -> bool:
    """Unknown legacy mode must not globally block already-excluded foreign WIP; two unread facts prove nothing equal."""
    if not isinstance(previous, dict) or not isinstance(current, dict):
        return False
    if previous.get("unread") or current.get("unread"):
        return False
    if previous.get("git_mode") is not None and current.get("git_mode") is not None:
        return previous == current
    return ({key: value for key, value in previous.items() if key != "git_mode"}
            == {key: value for key, value in current.items() if key != "git_mode"})


def untouched_since(path: pathlib.Path, unread: Mapping[str, Any]) -> bool:
    """Whether an unread file still has the size and date it had then; no answer in time is no."""
    info = _answers(lambda name, _stop: work_domain.lstat(name), [path], time.monotonic() + _ASK_SEC, at_once=1,
                    name="fingerprint-stat").get(path)
    if info is None or isinstance(info, Exception):
        return False
    return (unread.get("size"), unread.get("mtime_ns")) == (int(info.st_size), int(info.st_mtime_ns))


def not_readable_now(root: Any, paths: Iterable[str], deadline: float) -> list[str]:
    """Those of ``paths`` that are not on this disk or whose metadata does not come by ``deadline``: a reader of the
    whole tree would wait for them. Nothing is opened."""
    paths = list(dict.fromkeys(paths))
    facts = _answers(lambda path, _stop: work_domain.lstat(pathlib.Path(root) / path), paths, deadline,
                     at_once=_STAT_AT_ONCE, name="git-stat")
    return [path for path in paths if path not in facts or getattr(facts[path], "st_flags", 0) & SF_DATALESS]
