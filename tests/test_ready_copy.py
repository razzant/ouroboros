"""A new checkout starts as a clone of a ready one (``ouroboros/ready_copy.py``).

Every copy made this way stands beside a control that today's command alone wrote from the same commit. In all cases
but one a plain copy takes the place of ``clonefile(2)``, so they run wherever Git says which attribute files it reads
(2.42); the product uses a ready copy on macOS alone.
"""
from __future__ import annotations

import importlib
import itertools
import json
import os
import pathlib
import shutil
import stat
import subprocess
import sys
import threading
import time
import unicodedata

import pytest

from ouroboros import body_candidate, private_copy_read, ready_copy, review_checking as rc, subagent_worktrees as trees
from ouroboros.launch_roots import BASIS_ENV
from ouroboros.review_copy_write import CopyWatch
from ouroboros.tools.shell_process import CommandStopped
from tests._slow_git import posix_git, slow_git  # noqa: F401 — a Git whose write of a copy runs long
from tests._task_controls import copies_recorded
from tests._worlds import clone_repository, world

pytestmark = pytest.mark.skipif(
    subprocess.run(["git", "var", "GIT_ATTR_GLOBAL"], capture_output=True).returncode not in (0, 1),
    reason="a Git before 2.42 does not say which attribute files it reads")
posix = pytest.mark.skipif(os.name != "posix", reason="Windows lets nobody rename a folder that holds an open lock")
REAL_CLONE, WAIT = ready_copy._clone, 30.0


def git(cwd, *args) -> str:
    return subprocess.run(["git", *map(str, args)], cwd=cwd, check=True, capture_output=True).stdout.decode().strip()


def plain(source, destination) -> bool:
    if source.is_dir() and not source.is_symlink():
        shutil.copytree(source, destination, symlinks=True)
    else:
        shutil.copy2(source, destination, follow_symlinks=False)
    return True


def todays_command(checkout) -> None:
    git(checkout, "reset", "--hard", "--quiet", "--no-recurse-submodules")


def held(root) -> dict:
    """What a checkout holds beside its ``.git``, each name as the disk spells it."""
    found = {}
    for folder, folders, files in os.walk(root):
        for path in (pathlib.Path(folder, name) for name in (*folders, *files)):
            mode = path.lstat().st_mode
            found[path.relative_to(root).as_posix()] = (stat.S_IFMT(mode), stat.S_IMODE(mode), (
                os.readlink(path) if path.is_symlink() else path.read_bytes() if path.is_file() else None))
    del found[".git"]
    return found


def written(root) -> dict:
    """Which file stands under each name, and since when: one that is written again is another."""
    return {path: (path.lstat().st_ino, path.lstat().st_mtime_ns) for path in pathlib.Path(root).rglob("*")
            if not path.is_dir() and path.name != ".git"}


def _lay_repository(folder: pathlib.Path) -> None:
    repo = folder / "repo"
    git(folder, "init", "-q", repo)
    with (repo / ".git" / "config").open("ab") as config:  # a filter program for every repository, as ``git lfs install`` sets
        config.write(b'[user]\n\tname = t\n\temail = t@t\n[core]\n\tautocrlf = false\n\tfileMode = true\n'
                     b'[filter "shout"]\n\tsmudge = tr a-z A-Z\n\tclean = tr A-Z a-z\n')
    for name, content in {".gitattributes": b"*.dos text eol=crlf\n*.psd filter=shout\n", "top.txt": b"top\n",
                          "pkg/same.txt": b"same\n", "pkg/lines.dos": b"one\ntwo\n", "pkg/deep/x.py": b"x = 1\n",
                          "Docs/read.md": b"read\n", "tool.sh": b"#!/bin/sh\n"}.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_bytes(content)
    if os.name == "posix":
        (repo / "tool.sh").chmod(0o755)
        os.symlink("pkg/deep", repo / "link")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "first")


class Stand:
    """A small repository, the copies made of it and the ready copies they start from."""

    def __init__(self, folder: pathlib.Path) -> None:
        self.folder, self.copies, self.data = folder, folder / "copies", folder / "data"
        self.repo = clone_repository(world("ready-copy", _lay_repository) / "repo", folder / "repo")
        self.homes, self._number = self.copies / "copies.noindex" / ready_copy.READY, itertools.count()

    def commit(self, files: dict, *gone: str) -> str:
        if gone:
            git(self.repo, "rm", "-rq", *gone)
        for name, text in files.items():
            (self.repo / name).parent.mkdir(parents=True, exist_ok=True)
            (self.repo / name).write_bytes(text.encode())
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-qm", "next")
        return git(self.repo, "rev-parse", "HEAD")

    def new(self, commit: str = "HEAD", under: str = "copies/copies.noindex") -> pathlib.Path:
        """A new linked checkout with nothing in it but its ``.git``, as every caller hands one over."""
        path = self.folder / under / f"copy{next(self._number)}"
        git(self.repo, "worktree", "add", "-q", "--detach", "--no-checkout", path, commit)
        return path

    def control(self, commit: str = "HEAD") -> dict:
        path = self.new(commit, "controls")
        todays_command(path)
        return held(path)

    def filled(self, commit: str = "HEAD") -> tuple:
        """Whether a new copy started from the ready one, and what it holds once today's command has followed."""
        path = self.new(commit)
        started = ready_copy.start_from_ready(path)
        todays_command(path)
        return started, held(path)

    def ready(self) -> dict:
        """The record of the one ready copy, with its folder and the folder of its files."""
        [current] = self.homes.glob("*/current")
        record = json.loads(current.read_text(encoding="utf-8"))
        return {**record, "home": current.parent, "files": current.parent / record["folder"] / "files"}


@pytest.fixture
def stand(tmp_path, monkeypatch) -> Stand:
    monkeypatch.setattr(ready_copy, "IS_MACOS", True)
    monkeypatch.setattr(ready_copy, "_clone", plain)
    monkeypatch.setattr(ready_copy, "_POLL_SEC", 0.01)
    # Finder spells such a name in two signs, and Git answers with one: every path here meets both on macOS.
    folder = tmp_path.resolve() / (unicodedata.normalize("NFD", "café") if sys.platform == "darwin" else "stand")
    folder.mkdir()
    monkeypatch.setenv(BASIS_ENV, "home")  # as a server pins it for its workers
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(folder / "copies"))
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(folder / "data"))
    return Stand(folder)


def index_of(checkout) -> pathlib.Path:
    return pathlib.Path(git(checkout, "rev-parse", "--path-format=absolute", "--git-path", "index"))


def cut_in(monkeypatch, word: str, act) -> None:
    """``act(run, env)`` answers in the place of the Git command of ours that has WORD among its own."""
    real = trees._git_env

    def run(checkout, *args, **options):
        def go():
            return real(checkout, *args, **options)
        return act(go, options["env"]) if word in args else go()
    monkeypatch.setattr(trees, "_git_env", run)


def begun(work) -> threading.Thread:
    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    return thread


# ---- what a copy holds -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("clone", [plain, pytest.param(REAL_CLONE, marks=pytest.mark.skipif(
    sys.platform != "darwin", reason="clonefile(2) is macOS's"))], ids=["plain copy", "clonefile"])
def test_the_copy_is_what_git_alone_writes_and_git_has_nothing_left_to_write_or_read(stand, monkeypatch, clone):
    monkeypatch.setattr(ready_copy, "_clone", clone)
    control, ran, hook = stand.control(), stand.folder / "ran", stand.repo / ".git" / "hooks" / "post-index-change"
    hook.parent.mkdir(exist_ok=True)
    hook.write_bytes(f"#!/bin/sh\necho ran >> '{ran.as_posix()}'\n".encode())
    hook.chmod(0o755)
    for whose in ("the copy the ready one is written for", "the copy that finds it"):
        path = stand.new()
        assert ready_copy.start_from_ready(path) is True and held(path) == control, whose
        assert not ran.exists(), "the repository's hooks run for the caller's command alone"
        assert git(path, "diff-files") == "", "judged by times and sizes alone: no later command reads a file again"
        before = written(path)
        todays_command(path)
        assert written(path) == before and git(path, "status", "--porcelain") == "", whose
        ran.unlink()
    assert control["pkg/lines.dos"][2] == b"one\r\ntwo\r\n" and stand.ready()["tree"] == git(stand.repo, "rev-parse", "HEAD^{tree}")
    assert ready_copy.READY not in git(stand.repo, "worktree", "list"), "Git does not know the ready copy"
    assert private_copy_read.made_here(stand.homes, stand.data) is None, "nor does Storage or Keep take it for a copy"


def test_the_ready_copy_moves_to_another_tree_and_back_and_only_what_differs_is_written(stand):
    with (stand.repo / ".git" / "config").open("ab") as config:
        config.write(b"[core]\n\tsplitIndex = true\n")  # Git then keeps part of an index in the checkout it runs in
    first = git(stand.repo, "rev-parse", "HEAD")
    stand.filled()
    git(stand.repo, "worktree", "remove", "--force", stand.copies / "copies.noindex" / "copy0")
    ready = stand.ready()
    same = ready["files"] / "pkg" / "same.txt"
    untouched = written(ready["files"])[same]
    if os.name == "posix":
        (stand.repo / "pkg" / "deep" / "x.py").chmod(0o755)  # its mode alone
    second = stand.commit({"Docs": "a folder became a file\n", "top.txt/b": "a file became a folder\n",
                           "pkg/lines.dos": "changed\n", "new/c": "c\n"}, "Docs", "top.txt")
    for commit in (second, first):
        assert stand.filled(commit) == (True, stand.control(commit))
    assert stand.ready()["folder"] == ready["folder"] and written(ready["files"])[same] == untouched


def test_a_rename_by_letter_case_alone_reaches_the_copy(stand):
    """A volume that takes both spellings for one file answers for either: only the names a fresh checkout has tell."""
    stand.filled()
    git(stand.repo, "mv", "pkg/same.txt", "between")
    git(stand.repo, "mv", "between", "pkg/Same.txt")
    git(stand.repo, "mv", "Docs", "between")
    git(stand.repo, "mv", "between", "docs")
    git(stand.repo, "commit", "-qm", "case")
    control = stand.control()
    assert {"pkg/Same.txt", "docs/read.md"} <= set(control) and stand.filled() == (True, control)


def test_a_changed_line_ending_rule_never_leaves_the_old_bytes(stand, monkeypatch):
    """Git writes a file again only when its content in the repository changed, so another rule means another folder."""
    config, attributes, rule = stand.folder / "gitconfig", stand.folder / "attributes", "*.txt text eol=crlf\n"
    config.write_bytes(f"[core]\n\tattributesFile = {attributes.as_posix()}\n".encode())
    attributes.write_bytes(b"")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    own = stand.repo / ".git" / "info" / "attributes"
    own.parent.mkdir(exist_ok=True)

    def ends() -> bytes:
        started, copy = stand.filled()
        assert started and copy == stand.control()
        return copy["pkg/same.txt"][2]
    assert ends() == b"same\n"
    for file in (attributes, own):  # the global file's setting stays the same: its bytes alone changed
        file.write_bytes(rule.encode())
        assert ends() == b"same\r\n", file
        file.write_bytes(b"")
    stand.commit({"pkg/.gitattributes": rule})
    assert ends() == b"same\r\n"
    stand.commit({}, "pkg/.gitattributes")
    own.write_bytes(b"*.txt text\n")
    ends()  # an ending nobody names: each system has its own, and the control above says which
    for eol, ending in (("lf", b"same\n"), ("crlf", b"same\r\n")):
        config.write_bytes(f"[core]\n\teol = {eol}\n".encode())
        assert ends() == ending


def test_what_a_setting_or_the_process_gives_a_file_never_comes_from_another_ones_copy(stand):
    config = stand.repo / ".git" / "config"
    for setting in ("autocrlf = true", "autocrlf = false", "symlinks = false", "symlinks = true"):
        with config.open("ab") as text:
            text.write(f"[core]\n\t{setting}\n".encode())
        assert stand.filled() == (True, stand.control()), setting
    if os.name == "posix":
        before = os.umask(0o077)
        try:
            assert stand.filled() == (True, stand.control())
        finally:
            os.umask(before)
        assert stand.filled() == (True, stand.control()), "nobody else can read what a private process wrote"


def test_a_file_that_is_not_gits_stays_behind_and_each_of_gits_own_names_comes(stand):
    """Finder can leave its file in the ready copy, and a helper's patch would bring it home as the helper's work. A name
    in two signs is Git's own too, though Git on macOS reads it back in one."""
    name, blob = unicodedata.normalize("NFD", "pkg/é.txt"), git(stand.repo, "hash-object", "-w", "pkg/same.txt")
    git(stand.repo, "-c", "core.precomposeunicode=false", "update-index", "--add", "--cacheinfo", f"100644,{blob},{name}")
    git(stand.repo, "commit", "-qm", "two signs")
    control = stand.control()
    assert name in control and stand.filled() == (True, control)
    files = stand.ready()["files"]
    (files / "pkg" / ".DS_Store").write_bytes(b"Finder's")
    (files / "left" / "behind").mkdir(parents=True)
    path = stand.new()
    assert ready_copy.start_from_ready(path) is True and held(path) == control
    before = written(path)
    todays_command(path)
    assert written(path) == before, "nothing of Git's own was removed and written again"


# ---- where Git writes everything itself --------------------------------------------------------------------------

def test_where_a_ready_copy_may_not_serve_nothing_is_written_and_git_writes_everything(stand, monkeypatch):
    def refused(why: str, control: dict, stray: bytes = b"") -> None:
        path = stand.new()
        if stray:
            (path / "stray").write_bytes(stray)
        assert ready_copy.start_from_ready(path) is False, why
        assert set(held(path)) == ({"stray"} if stray else set()) and not index_of(path).exists(), why
        assert not list(stand.homes.glob("*/*/files")), f"{why}: no tree was written either"
        todays_command(path)
        assert {name: what for name, what in held(path).items() if name != "stray"} == control, why

    control = stand.control()
    refused("a crash left a file there", control, b"half a write\n")
    for name, value in (("IS_MACOS", False), ("_clone", lambda *_: False)):
        with monkeypatch.context() as patched:
            patched.setattr(ready_copy, name, value)
            refused(f"{name}: another system, or a volume that makes no clones", control)
    with monkeypatch.context() as patched:
        patched.setattr(ready_copy.work_domain, "is_work", lambda _path: True)
        refused("a container's checkout", control)
    with monkeypatch.context() as patched:
        cut_in(patched, "GIT_ATTR_GLOBAL", lambda _run, _env: subprocess.CompletedProcess([], 129, b"", b"usage: git var"))
        refused("an older Git", control)
    with monkeypatch.context() as patched:
        patched.delenv(BASIS_ENV)
        refused("a review script: no server would retire the ready copy", control)
    settings = (stand.repo / ".git" / "config").read_bytes()
    for why, setting in {"modes Git is told not to trust": b"[core]\n\tfileMode = false\n",
                         "a partial clone: Git may have to fetch": b'[remote "o"]\n\tpromisor = true\n',
                         "attributes from a tree of their own": b"[attr]\n\ttree = HEAD\n"}.items():
        (stand.repo / ".git" / "config").write_bytes(settings + setting)
        refused(why, control)
    (stand.repo / ".git" / "config").write_bytes(settings)
    path = stand.new()
    index_of(path).with_name("index.lock").write_bytes(b"")
    assert ready_copy.start_from_ready(path) is False and index_of(path).with_name("index.lock").exists(), "another Git's"
    stand.commit({"pkg/loud.psd": "a program writes this file\n"})
    refused("a filter program", stand.control())
    git(stand.repo, "update-index", "--add", "--cacheinfo", f"160000,{git(stand.repo, 'rev-parse', 'HEAD')},vendored")
    git(stand.repo, "rm", "-q", "--cached", "pkg/loud.psd")
    git(stand.repo, "commit", "-qm", "a submodule")
    refused("a submodule", stand.control())
    git(stand.repo, "sparse-checkout", "set", "--no-cone", "/pkg/")
    git(stand.repo, "rm", "-q", "--cached", "--sparse", "vendored")
    git(stand.repo, "commit", "-qm", "no submodule")
    refused("a sparse checkout", stand.control())
    git(stand.repo, "sparse-checkout", "disable")
    blob = git(stand.repo, "hash-object", "-w", "top.txt")
    git(stand.repo, "update-index", "--add", "--cacheinfo", f"100644,{blob},pkg/SAME.txt")
    git(stand.repo, "commit", "-qm", "two names for one file")
    refused("names that differ by letter case alone", stand.control())
    git(stand.repo, "rm", "-rq", "--cached", "pkg", "Docs")
    git(stand.repo, "commit", "-qm", "no folder")
    refused("no folder", stand.control())


def test_a_work_tree_the_repository_names_is_never_ours_to_write_or_clean(stand):
    """``extensions.worktreeConfig`` set by hand beside a ``core.worktree``, which every submodule's repository has, leads
    each linked checkout's Git to that folder: a person's own, or the repository's Git folder itself."""
    control, theirs, path = stand.control(), stand.folder / "theirs", stand.new()
    (theirs / "notes").mkdir(parents=True)
    (theirs / "notes" / "mine.txt").write_bytes(b"not in Git\n")
    with (stand.repo / ".git" / "config").open("ab") as config:
        config.write(f"[core]\n\tworktree = {theirs.as_posix()}\n[extensions]\n\tworktreeConfig = true\n".encode())
    assert git(path, "rev-parse", "--show-toplevel") == theirs.as_posix(), "this is where Git goes by itself"
    assert ready_copy.start_from_ready(path) is True and held(path) == control
    assert [entry.name for entry in theirs.rglob("*")] == ["notes", "mine.txt"]


# ---- a write or a clone that did not end well --------------------------------------------------------------------

def test_what_is_wrong_in_the_ready_copy_costs_a_write_and_never_a_wrong_file(stand):
    """A head start, never a proof: Git reads each clone back, and what differs is no failure but left to be written."""
    control = stand.control()
    stand.filled()
    (stand.ready()["files"] / "pkg" / "same.txt").write_bytes(b"SAME\n")
    (stand.ready()["files"] / "tool.sh").unlink()
    for command in (todays_command, lambda path: git(path, "read-tree", "--reset", "-u", "HEAD")):  # a helper's, a reviewer's
        path = stand.new()
        assert ready_copy.start_from_ready(path) is True and held(path) != control
        command(path)
        assert held(path) == control


def test_a_write_killed_in_the_middle_is_never_gone_on_with_and_the_next_copy_is_exact(stand, monkeypatch):
    """A killed Git leaves half a tree and a locked index, and it can outlive the process that started it."""
    def killed(run, env):
        run()
        index = pathlib.Path(env["GIT_INDEX_FILE"])
        shutil.rmtree(index.parent / "files" / "pkg")
        (index.parent / "files" / "top.txt").write_bytes(b"to")
        index.with_name("index.lock").write_bytes(b"")
        raise subprocess.SubprocessError("git was killed and nobody saw its end")
    control = stand.control()
    with monkeypatch.context() as patched:
        cut_in(patched, "-u", killed)
        assert stand.filled() == (False, control)
    half = stand.ready()
    assert "tree" not in half and stand.filled() == (True, control)
    assert stand.ready()["folder"] != half["folder"] and half["files"].is_dir()
    assert ready_copy.retire_ready_copies(stand.data)[0] == 1 and not half["files"].exists()
    assert stand.filled() == (True, control)


@pytest.mark.parametrize("fault", ["Git said no", "a damaged record", "the folder is gone"])
def test_a_ready_copy_that_cannot_serve_is_begun_anew(stand, monkeypatch, fault):
    control = stand.control()
    if fault == "Git said no":  # a full disk, which needs back at once what was written
        with monkeypatch.context() as patched:
            cut_in(patched, "-u", lambda run, _env: (run(), subprocess.CompletedProcess([], 128, b"", b"fatal: no space"))[1])
            assert stand.filled() == (False, control) and not list(stand.homes.glob("*/*/files"))
    else:
        assert stand.filled() == (True, control)
        ready = stand.ready()
        if fault == "a damaged record":
            (ready["home"] / "current").write_bytes(b"{")
        else:
            shutil.rmtree(ready["files"].parent)
    assert stand.filled() == (True, control) == stand.filled()


def test_after_the_first_clone_a_failure_takes_everything_back_unless_a_git_may_still_be_at_work(stand, monkeypatch):
    control = stand.control()
    assert stand.filled() == (True, control)

    def killed(seen):
        def act(run, _env):
            run()
            index_of(path).with_name("index.lock").write_bytes(b"")
            ended = subprocess.SubprocessError("git was killed")
            ended.tree_ended = seen
            raise ended
        return act
    for fault, act in (("a refused clone", None), ("a killed read-back", killed(True)), ("an end nobody saw", killed(False)),
                       ("a failed read-back", lambda _run, _env: subprocess.CompletedProcess([], 128, b"", b"fatal: disk"))):
        path = stand.new()
        with monkeypatch.context() as patched:
            if act is None:
                patched.setattr(ready_copy, "_clone", lambda source, to: source.name != "pkg" and plain(source, to))
            else:
                cut_in(patched, "update-index", act)
            if fault == "an end nobody saw":
                with pytest.raises(subprocess.SubprocessError, match="was killed"):
                    ready_copy.start_from_ready(path)
                assert held(path) == control and index_of(path).exists(), "nothing is removed beside it"
                continue
            assert ready_copy.start_from_ready(path) is False, fault
        assert held(path) == {} and not list(index_of(path).parent.glob("index*")), fault
        todays_command(path)
        assert held(path) == control, fault


# ---- several at once, and a Stop ---------------------------------------------------------------------------------

def test_copies_are_cloned_side_by_side_and_a_writer_waits_for_them(stand, monkeypatch):
    first = git(stand.repo, "rev-parse", "HEAD")
    stand.filled()
    ready, second = stand.ready()["tree"], stand.commit({"top.txt": "changed\n"})
    slow, beside, other = stand.new(first), stand.new(first), stand.new(second)
    inside, go_on, waiting, ended = threading.Event(), threading.Event(), threading.Event(), {}

    def clone(source, target):
        if target.parent == slow:
            inside.set()
            assert go_on.wait(WAIT)
        return plain(source, target)
    monkeypatch.setattr(ready_copy, "_clone", clone)
    late = time.monotonic() + WAIT
    threads = [begun(lambda: ended.update(reader=ready_copy.start_from_ready(slow)))]
    try:
        assert inside.wait(WAIT)
        assert ready_copy.start_from_ready(beside, stop=lambda: time.monotonic() > late) is True, "a second reader needs no turn"
        threads.append(begun(lambda: ended.update(writer=ready_copy.start_from_ready(other, stop=waiting.set))))
        assert waiting.wait(WAIT) and stand.ready()["tree"] == ready
    finally:
        go_on.set()
        for thread in threads:
            thread.join(WAIT)
    assert ended == {"reader": True, "writer": True}
    assert held(slow) == held(beside) == stand.control(first) and held(other) == stand.control(second)


def test_a_stop_is_heard_between_our_steps_and_leaves_as_a_stopped_git_does(stand):
    stand.filled()
    home = stand.ready()["home"]

    def stopped(path) -> list:
        asked = itertools.count()
        with pytest.raises(CommandStopped) as ended:
            ready_copy.start_from_ready(path, stop=lambda: next(asked) == 1)
        assert ended.value.tree_ended is True, "nothing of ours runs at such a moment, and a checkout's marker asks"
        return os.listdir(path)
    with ready_copy._locked(home, shared=False):
        assert stopped(stand.new()) == [".git"], "while it waits for the lock"
    assert len(stopped(stand.new())) == 2, "between two clones, and no Stop waits for a removal"


@posix_git
def test_a_stop_ends_the_git_that_writes_the_ready_copy(stand, slow_git):  # noqa: F811
    source, stop = rc.freeze_checking_source(stand.repo, data_root=stand.data, subject=rc.SUBJECT_INDEX), []
    slow_git.mode("waiting")
    thread, began = slow_git.once_writing(lambda: stop.append("stopped")), time.monotonic()
    with pytest.raises(CommandStopped) as ended:
        rc.prepare_seat_area(stand.data, "task", "op-1", source, watch=CopyWatch(control=lambda: stop[0] if stop else ""))
    thread.join(WAIT)
    assert ended.value.tree_ended is True and ready_copy.READY in " ".join(ended.value.cmd) and time.monotonic() - began < 20
    assert "tree" not in stand.ready()


# ---- the remover -------------------------------------------------------------------------------------------------

@posix
def test_a_ready_copy_stays_while_a_copy_of_its_repository_stands_and_goes_after_it(stand):
    stand.filled()
    kept = {str(stand.ready()["home"]): "copy_source_in_use"}
    assert ready_copy.retire_ready_copies(stand.data) == (0, kept)
    shutil.rmtree(stand.copies / "copies.noindex" / "copy0")  # what Git still lists of a copy that is gone keeps nothing
    review = stand.new(under="data/state/review_checkouts/seats/one")
    assert ready_copy.retire_ready_copies(stand.data) == (0, kept), "a reviewer's copy counts like a helper's"
    shutil.rmtree(review)
    stand.new(under="elsewhere")  # and one that is not ours does not
    assert ready_copy.retire_ready_copies(stand.data) == (1, {}) and not any(stand.homes.iterdir())
    stand.filled()
    os.utime(stand.ready()["home"] / "lock", (1.0, 1.0))
    assert ready_copy.retire_ready_copies(stand.data) == (1, {}), "nobody used it for the term, though a copy stands"
    stand.filled()
    kept, lock = {str(stand.ready()["home"]): "copy_source_in_use"}, stand.ready()["home"] / "lock"
    os.utime(lock, (1.0, 1.0))
    stand.filled()
    assert ready_copy.retire_ready_copies(stand.data) == (0, kept), "a clone is a use"
    shutil.rmtree(stand.repo)
    assert ready_copy.retire_ready_copies(stand.data) == (1, {}), "its repository is gone"


@posix
def test_the_remover_passes_by_a_running_clone_and_goes_on_with_what_a_broken_off_pass_left(stand, monkeypatch):
    stand.filled()
    home = stand.ready()["home"]
    left = home.with_name(f"{home.name}.0123456789ab")
    shutil.copytree(home, left)  # whole, so it still says whose copy it was, and one of that repository stands
    os.utime(home / "lock", (1.0, 1.0))  # due, but somebody clones from it now
    assert ready_copy.retire_ready_copies(stand.data, stop=lambda: True) == (0, {}) and left.is_dir()
    os.utime(home / "lock")
    for half in ("aaaaaaaaaaaa", "bbbbbbbbbbbb"):  # two writes that did not end, in one ready copy
        (home / half / "files").mkdir(parents=True)
    asked = itertools.count()
    assert ready_copy.retire_ready_copies(stand.data, stop=lambda: next(asked) >= 2)[0] == 1
    assert len([half for half in ("aaaaaaaaaaaa", "bbbbbbbbbbbb") if (home / half).exists()]) == 1, "asked before each"
    assert ready_copy.retire_ready_copies(stand.data)[0] == 2 and not left.exists()
    shutil.copytree(home, left)
    os.utime(home / "lock", (1.0, 1.0))
    with ready_copy._locked(home, shared=True):
        assert ready_copy.retire_ready_copies(stand.data) == (1, {str(home): "busy"}) and list(stand.homes.iterdir()) == [home]
    monkeypatch.setattr(ready_copy, "force_rmtree", lambda _path: None)  # a folder the system does not let go
    removed, kept = ready_copy.retire_ready_copies(stand.data)
    [aside] = stand.homes.iterdir()
    assert aside != home and (removed, kept) == (0, {str(aside): "removal_failed"})


@posix
def test_who_waited_while_the_remover_took_the_ready_copy_away_waits_for_a_new_one(stand):
    """A lock counts only while its file stands at its path: the one of a folder that was taken away guards nothing."""
    stand.filled()
    home, waiting, ended = stand.ready()["home"], threading.Event(), []

    def clone_from_it():
        with ready_copy._locked(home, shared=True, stop=waiting.set), pytest.raises(BlockingIOError):
            with ready_copy._locked(home, shared=False, wait=False):
                pytest.fail("a writer got in beside a reader")
        ended.append(True)
    with ready_copy._locked(home, shared=False):
        reader = begun(clone_from_it)
        waited = waiting.wait(WAIT)
        home.rename(home.with_name(f"{home.name}.0123456789ab"))
    reader.join(WAIT)
    assert waited and ended == [True] and stand.filled() == (True, stand.control())


# ---- its callers -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("script", ["run_plan_review", "run_external_review"])
def test_a_review_script_started_from_a_workers_shell_is_not_the_server_it_descends_from(monkeypatch, script):
    monkeypatch.setenv(BASIS_ENV, "home")
    monkeypatch.setattr(sys, "argv", [script, "--no-such-option"])
    with pytest.raises(SystemExit):
        importlib.import_module(f"scripts.{script}").main()
    assert BASIS_ENV not in os.environ


def test_every_copy_of_a_helper_and_of_the_body_starts_from_the_ready_one(stand, monkeypatch):
    options, control, starts = {"worktree_root": stand.copies, "data_dir": stand.data}, stand.control(), []
    real = ready_copy.start_from_ready
    monkeypatch.setattr(ready_copy, "start_from_ready", lambda *args, **kwargs: starts.append(real(*args, **kwargs)))
    task = trees.provision_worktree(repo_dir=stand.repo, task_id="t1", **options).path
    run = trees.provision_execution_snapshot(target_root=stand.repo, task_id="t1", snapshot_id="s1", **options).path
    body = body_candidate._provision(stand.repo, "owner", stand.data)["path"]
    assert held(task) == held(run) == held(body) == control
    trees.capture_result_commit("s1", stand.folder / "out" / "workspace.patch", data_dir=stand.data)
    assert trees.release_snapshot_checkout("s1", **options) and trees.recreate_snapshot_checkout("s1", **options)["path"] == run
    assert held(run) == control and git(run, "status", "--porcelain") == "" and starts == [True] * 4


def test_a_reviewers_copy_starts_from_the_ready_one_and_its_event_says_so(stand, monkeypatch):
    source, control = rc.freeze_checking_source(stand.repo, data_root=stand.data, subject=rc.SUBJECT_INDEX), stand.control()
    for operation, macos in (("op-1", True), ("op-2", False)):
        monkeypatch.setattr(ready_copy, "IS_MACOS", macos)
        area = rc.prepare_seat_area(stand.data, "task", operation, source, watch=CopyWatch("seat", data_root=stand.data))
        assert held(area) == control and git(area, "write-tree") == source["tree"]
    cloned, written_by_git = copies_recorded(stand.data)
    assert cloned["cloned"] is True and written_by_git["cloned"] is False
    assert 0 <= cloned["write_seconds"] <= cloned["seconds"]
