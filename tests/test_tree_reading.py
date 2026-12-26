"""The bounded reading of a work tree against Git's own answer: pairs, old Git, silent metadata, large files, rules.

``test_unread_files.py`` follows one silent file through a whole task; here each part of the reading meets its own case.
"""
from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from ouroboros import mutation_attribution as attribution
from ouroboros import tree_reading as reading
from ouroboros import work_domain
from tests._unread_files_shared import _host, _start, _terminal
from tests._workspace_git import git, git_repository

MIB = 1024 * 1024
SOON = 60.0  # far more than any case here needs, far less than a file that never answers


def _committed(tmp_path: pathlib.Path, *names: str) -> pathlib.Path:
    root = git_repository(tmp_path / "repo", unborn=True, identity=True)
    for name in names:
        (root / name).parent.mkdir(exist_ok=True)
        (root / name).write_text(f"{name} as committed\nand a second line\n", encoding="utf-8")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "base")
    return root


def _look(root, **kwargs) -> reading.TreeReading:
    return reading.changed_tree(root, deadline=time.monotonic() + SOON, **kwargs)


def _git_names(root) -> list[str]:
    return reading._status_names(git(root, "status", "--porcelain=v1", "-z"))


@pytest.mark.parametrize("later", ["nothing", "same size, same date", "same bytes, other date", "other size"])
@pytest.mark.parametrize("pair", ["copy", "rename"])
def test_a_pair_as_new_as_the_index_keeps_both_its_names(tmp_path, pair, later):
    """Git opens files of the index's own second, so they are asked about apart. The list still names a record's fields
    as Git does, and an edit that size and date hide, or a date that moved over the same bytes, reads as Git reads it."""
    root = _committed(tmp_path, "seed.txt", "other.txt")
    git(root, "config", "core.trustctime", "false")  # else a date set back is itself a sign
    git(root, "config", "status.renames", "copies")
    committed = (root / "seed.txt").read_bytes()
    if pair == "copy":
        (root / "copy.txt").write_bytes(committed)
        (root / "seed.txt").write_text("the source changed too\n", encoding="utf-8")
    else:
        (root / "seed.txt").rename(root / "copy.txt")
    moment = int(time.time()) - 100
    for name in ("copy.txt", "seed.txt", "other.txt"):
        if (root / name).exists():
            os.utime(root / name, (moment, moment))
    git(root, "add", "-A")
    edited = root / "copy.txt"
    if later == "same size, same date":
        edited.write_bytes(committed.swapcase())
        os.utime(edited, (moment, moment))
    elif later == "same bytes, other date":
        os.utime(edited, (moment - 60, moment - 60))
    elif later == "other size":
        edited.write_bytes(committed + b"one more line\n")
        os.utime(edited, (moment, moment))
    index = root / ".git" / "index"
    os.utime(index, (moment, moment))
    raw = index.read_bytes()

    look = _look(root, options=())

    assert (index.read_bytes(), int(index.stat().st_mtime)) == (raw, moment)
    expected = _git_names(root)  # last, since the plain Git refreshes the index
    assert expected.count("seed.txt") == (2 if pair == "copy" else 1) and "copy.txt" in expected
    assert (look.names, look.unread) == (expected, {})


@pytest.mark.parametrize("place", ["repository", "subfolder", "linked", "GIT_INDEX_FILE"])
def test_a_git_that_does_not_know_the_path_format_still_names_the_index(tmp_path, monkeypatch, place):
    """Git before 2.31 repeats the unknown option as a line of its answer, exits 0 and answers relative to its folder."""
    root = _committed(tmp_path, "sub/slide.md")
    if place == "linked":
        git(root, "worktree", "add", "-q", "--detach", str(tmp_path / "linked"), "HEAD")
        root = tmp_path / "linked"
    if place == "GIT_INDEX_FILE":
        (root / "own-index").write_bytes((root / ".git" / "index").read_bytes())
        monkeypatch.setenv("GIT_INDEX_FILE", "own-index")
        index = root / "own-index"
    else:
        index = pathlib.Path(os.fsdecode(git(root, "rev-parse", "--path-format=absolute", "--git-path", "index").strip()))
    at = root / "sub" if place == "subfolder" else root
    real, answers = reading.bounded_git, []

    def old_git(where, *args, **kwargs):
        if "--path-format=absolute" not in args:
            return real(where, *args, **kwargs)
        raw, errors = real(where, *(arg for arg in args if arg != "--path-format=absolute"), **kwargs)
        answers.append(raw)
        return b"--path-format=absolute\n" + raw, errors

    monkeypatch.setattr(reading, "bounded_git", old_git)
    found = reading._index_path(at, time.monotonic() + SOON)
    assert answers and os.path.isabs(found) and os.path.samefile(found, index)
    if place != "linked":
        assert not os.path.isabs(os.fsdecode(answers[0])), "the case really ran"
    (root / "sub" / "slide.md").write_text("the new title\n", encoding="utf-8")
    assert "sub/slide.md" in _look(root).names


def test_a_relative_index_of_a_container_is_addressed_from_its_own_folder(monkeypatch):
    monkeypatch.setattr(reading, "bounded_git", lambda *_a, **_k: (b"--path-format=absolute\n../.git/index\n", ""))
    monkeypatch.setattr(work_domain, "is_work", lambda _path: True)
    monkeypatch.setattr(work_domain, "container_path", lambda _path: "/work/repo/sub")
    monkeypatch.setattr(work_domain, "mapped_host_path", lambda address: pathlib.Path("/host" + address))
    assert reading._index_path("/host/work/repo/sub", 0.0) == pathlib.Path("/host/work/repo/.git/index")


@pytest.mark.parametrize("silent", ["lstat", "readlink"])
def test_silent_metadata_costs_one_file_its_fact_and_no_other(tmp_path, monkeypatch, silent):
    root = _committed(tmp_path, "slide.md", "tool.sh", "held")
    (root / "tool.sh").chmod(0o755)
    (root / "held").unlink()
    try:
        (root / "held").symlink_to("slide.md")
    except OSError:
        pytest.skip("this system gives no link")
    asked, ended, real = [], threading.Event(), getattr(work_domain, silent)
    lstat = work_domain.lstat

    def counted(path, **kwargs):
        asked.append(pathlib.Path(path).name)
        return lstat(path, **kwargs)

    monkeypatch.setattr(work_domain, "lstat", counted)
    monkeypatch.setattr(work_domain, silent, lambda path, **kwargs: (
        pathlib.Path(path).name == "held" and ended.wait(300) and None) or (counted if silent == "lstat" else real)(path, **kwargs))
    began = time.monotonic()
    try:
        rows = reading.git_path_fingerprints(root, ["held", "slide.md", "tool.sh", "gone"], began + 6)
    finally:
        ended.set()
    assert time.monotonic() - began < SOON
    assert rows["held"] == {"kind": "unknown", "unread": "no answer in time"}
    assert rows["gone"] == {"kind": "missing"}
    assert "sha256" in rows["slide.md"] and "sha256" in rows["tool.sh"], "half of the time stays for the reads"
    assert rows["slide.md"]["git_mode"] == "100644"
    assert rows["tool.sh"]["git_mode"] == ("100644" if os.name == "nt" else "100755")
    assert (asked.count("slide.md"), asked.count("tool.sh")) == (1, 1), "the mode comes from the same look"


def test_an_index_that_gives_no_date_ends_the_look_in_time(tmp_path, monkeypatch):
    root, ended, real = _committed(tmp_path, "slide.md"), threading.Event(), work_domain.lstat
    monkeypatch.setattr(work_domain, "lstat", lambda path, **kwargs: (
        pathlib.Path(path).name == "index" and ended.wait(300) and None) or real(path, **kwargs))
    began = time.monotonic()
    try:
        with pytest.raises(reading.TreeUnlisted, match="index"):
            reading.changed_tree(root, deadline=began + 4)
    finally:
        ended.set()
    assert time.monotonic() - began < SOON


def test_the_reviewers_freeze_waits_for_no_metadata(tmp_path, monkeypatch):
    """The freeze would open every tracked file, a clean one too: one without metadata is named before that."""
    from ouroboros import review_checking

    root, ended, real = _committed(tmp_path, "clean.txt", "slide.md"), threading.Event(), work_domain.lstat
    moved = (root / "clean.txt").stat().st_mtime - 60
    os.utime(root / "clean.txt", (moved, moved))
    git(root, "update-index", "-q", "--refresh")
    monkeypatch.setattr("supervisor.update_candidate.worktree_snapshot_tree", lambda *_a, **_k: pytest.fail("opened"))
    monkeypatch.setattr(work_domain, "lstat", lambda path, **kwargs: (
        pathlib.Path(path).name == "clean.txt" and ended.wait(300) and None) or real(path, **kwargs))
    # Only a young file is looked at by the list itself; dated later, the index has none.
    later = time.time() + 5
    os.utime(root / ".git" / "index", (later, later))
    began = time.monotonic()
    try:
        assert review_checking._frozen_within(root, "HEAD", 5.0) == ("", "not read in time: clean.txt")
    finally:
        ended.set()
    assert time.monotonic() - began < SOON


@pytest.mark.skipif(os.name == "nt", reason="the stalled filter is a POSIX shell script")
def test_the_reviewers_freeze_does_not_open_what_was_silent_a_moment_ago(tmp_path, monkeypatch):
    from ouroboros import review_checking

    root, opened, script = _committed(tmp_path, "slide.md", "recording.m4a"), tmp_path / "opened", tmp_path / "stalled.sh"
    script.write_text(f'#!/bin/sh\necho >> "{opened}"\nexec sleep 300\n', encoding="utf-8")
    script.chmod(0o755)
    git(root, "config", "filter.stalled.clean", str(script))
    (root / ".git" / "info").mkdir(exist_ok=True)
    (root / ".git" / "info" / "attributes").write_text("*.m4a filter=stalled\n", encoding="utf-8")
    moved = (root / "recording.m4a").stat().st_mtime - 60
    os.utime(root / "recording.m4a", (moved, moved))
    assert set(_look(root).unread) == {"recording.m4a"}
    before = opened.read_bytes() if opened.exists() else b""
    monkeypatch.setattr("supervisor.update_candidate.worktree_snapshot_tree", lambda *_a, **_k: pytest.fail("opened"))
    assert review_checking._frozen_within(root, "HEAD", SOON) == ("", "not read in time: recording.m4a")
    assert (opened.read_bytes() if opened.exists() else b"") == before


def _asked(monkeypatch, sizes: dict[str, int], silent: set[str], seconds: float) -> tuple:
    """``_ask_about`` with a Git that lists every file it is asked about, but waits to its limit for a silent one."""
    calls, began = [], time.monotonic()
    deadline = began + seconds

    def asked_git(_root, command, *args, deadline, **_kwargs):
        batch = [arg.removeprefix(":(literal)") for arg in args if arg.startswith(":(literal)")]
        now = time.monotonic()
        calls.append((batch, now - began, deadline - now))
        if silent & set(batch):
            time.sleep(max(0.0, deadline - now))
            raise reading.TreeUnlisted("no answer")
        return b"".join(b" M " + os.fsencode(name) + b"\0" for name in batch), ""

    monkeypatch.setattr(reading, "bounded_git", asked_git)
    return (*reading._ask_about("root", sizes, (), deadline, 0.0), calls)


def test_a_large_silent_file_takes_no_time_from_the_slide_beside_it(tmp_path, monkeypatch):
    """2 GiB earn more than the whole look has: in one batch with the slide they would take the slide's answer too."""
    monkeypatch.setattr(reading, "_ASK_SEC", 0.5)
    small = {f"note-{number}.md": 100 for number in range(6)}
    sizes = {**small, "recording.mov": 2048 * MIB, "slide.md": 100, "quiet.md": 100}
    changed, silent, calls = _asked(monkeypatch, sizes, {"recording.mov", "quiet.md"}, 6.0)
    assert (changed, silent) == ({*small, "slide.md"}, {"recording.mov", "quiet.md"})
    assert not [batch for batch, _, _ in calls if "recording.mov" in batch and len(batch) > 1]
    quiet = [(at, limit) for batch, at, limit in calls if batch == ["quiet.md"]]
    assert len(quiet) == 2 and quiet[-1][0] < 5.0, "asked again beside the large one, not after it"


def test_large_silent_files_leave_the_batches_their_places(monkeypatch):
    monkeypatch.setattr(reading, "_ASK_SEC", 0.5)
    large = {f"film-{number:02}.mov": 2048 * MIB for number in range(12)}
    small = {f"note-{number:02}.md": 100 for number in range(40)}
    changed, silent, _ = _asked(monkeypatch, {**large, **small, "quiet.md": 100}, {*large, "quiet.md"}, 8.0)
    assert (changed, silent) == (set(small), {*large, "quiet.md"})


def test_a_batch_leaves_time_to_divide_it(monkeypatch):
    """A slow computer's pace earns every batch more than the look has."""
    monkeypatch.setattr(reading, "_ASK_SEC", 1000.0)
    sizes = {f"photo-{number:02}.raw": MIB for number in range(16)}
    changed, silent, calls = _asked(monkeypatch, sizes, {"photo-07.raw"}, 4.0)
    assert (changed, silent) == (sizes.keys() - {"photo-07.raw"}, {"photo-07.raw"})
    assert all(at + limit < 3.0 for batch, at, limit in calls if len(batch) > 1)


SEALED = pytest.mark.skipif(os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0,
                            reason="the mode closes a file to nobody here")


@SEALED
@pytest.mark.parametrize("question, rules", [
    ("the list", ".gitignore"), ("the list", "sub/.gitignore"), ("the list", ".git/info/exclude"),
    ("one file", ".gitignore"), ("one file", ".git/info/exclude"), ("one file", ".gitattributes")])
def test_a_list_by_rules_git_could_not_read_is_not_complete(tmp_path, question, rules):
    root = _committed(tmp_path, "sub/slide.md")
    slide = root / "sub" / "slide.md"
    slide.write_bytes(slide.read_bytes().swapcase())  # of the same size, with its own date: Git must open it
    moved = slide.stat().st_mtime - 60
    os.utime(slide, (moved, moved))
    moment = time.time() + 5  # nothing is young: the final list alone meets the rules in the first case
    os.utime(root / ".git" / "index", (moment, moment))
    (root / rules).parent.mkdir(exist_ok=True)
    (root / rules).write_text("*.tmp\n", encoding="utf-8")
    (root / rules).chmod(0)
    try:
        with pytest.raises(reading.TreeUnlisted, match="rules"):
            if question == "the list":
                reading._look(root, time.monotonic() + SOON, {"sub/slide.md": _unread(root / "sub/slide.md")}, (),
                              root / ".git" / "index", str(tmp_path))
            else:
                reading._ask_about(root, {"sub/slide.md": 14}, (), time.monotonic() + SOON, 0.0)
    finally:
        (root / rules).chmod(0o600)
    assert "sub/slide.md" in _look(root).names


def _unread(path: pathlib.Path) -> dict:
    info = path.stat()
    return {"unread": "no answer in time", "size": info.st_size, "mtime_ns": info.st_mtime_ns}


@SEALED
def test_the_rules_of_a_linked_worktree_lie_in_the_first_one(tmp_path):
    """Git names them by their whole address, as it does a personal file."""
    root, linked = _committed(tmp_path, "slide.md"), tmp_path / "linked"
    git(root, "worktree", "add", "-q", "--detach", str(linked), "HEAD")
    rules = root / ".git" / "info" / "exclude"
    rules.parent.mkdir(exist_ok=True)
    rules.write_text("*.tmp\n", encoding="utf-8")
    (linked / "new.tmp").write_text("", encoding="utf-8")
    rules.chmod(0)
    try:
        with pytest.raises(reading.TreeUnlisted, match="rules.*/info/exclude"):
            _look(linked)
    finally:
        rules.chmod(0o600)
    assert _look(linked).names == []


def _personal_rules(tmp_path, monkeypatch, root, config: str = ".gitconfig") -> pathlib.Path:
    """A HOME whose rules hide ``*.tmp``. ``core.excludesFile`` stands in its ``config``, beside a ``.gitconfig``."""
    home = tmp_path / "home"
    (home / ".config" / "git").mkdir(parents=True)
    (home / ".gitignore").write_text("*.tmp\n", encoding="utf-8")
    (home / ".config" / "git" / "attributes").write_text("*.md text\n", encoding="utf-8")
    (home / ".gitconfig").write_text("[user]\n\tname = Human\n", encoding="utf-8")
    (home / config).parent.mkdir(parents=True, exist_ok=True)
    (home / config).write_text(f'[core]\n\texcludesFile = "{home / ".gitignore"}"\n', encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("GIT_CONFIG_GLOBAL", raising=False)
    own_git = tmp_path / "bin" / "git"  # the test run gives each child process an XDG_CONFIG_HOME: this Git has none
    own_git.parent.mkdir()
    own_git.write_text(f'#!/bin/sh\nunset XDG_CONFIG_HOME\nexec "{shutil.which("git")}" "$@"\n', encoding="utf-8")
    own_git.chmod(0o755)
    monkeypatch.setenv("PATH", str(own_git.parent), prepend=os.pathsep)
    (root / "new.tmp").write_text("the human's draft\n", encoding="utf-8")
    return home


@SEALED
@pytest.mark.parametrize("closed", ["HOME", "core.excludesFile"])
def test_a_closed_personal_file_leaves_the_list_its_user_sees(tmp_path, monkeypatch, closed):
    """A command asks what Git shows, and only the repository's own rules leave it without an answer. Whose the files
    are is another question (``test_a_hidden_file_is_not_credited_...``)."""
    root = _committed(tmp_path, "sub/slide.md")
    home = _personal_rules(tmp_path, monkeypatch, root)
    (root / "sub" / "slide.md").write_text("the new title\n", encoding="utf-8")
    sealed, mode = (home, 0o700) if closed == "HOME" else (home / ".gitignore", 0o600)
    shown = {"options": (), "attributing": False}
    assert _look(root, **shown).names == ["sub/slide.md"], "the rule holds while it can be read"
    sealed.chmod(0)
    try:
        look = _look(root, **shown)
        assert (look.names, look.unread) == (["sub/slide.md", "new.tmp"], {})
        # Asked last, since the plain Git refreshes the index; its own warnings show that the case really ran.
        plain = subprocess.run(["git", "status", "--porcelain=v1", "-z"], cwd=root, check=True, capture_output=True)
        assert reading._status_names(plain.stdout) == look.names and os.fsencode(home) in plain.stderr
        (root / ".gitignore").write_text("", encoding="utf-8")
        (root / ".gitignore").chmod(0)
        with pytest.raises(reading.TreeUnlisted, match="rules.*'.gitignore'"):
            _look(root, **shown)
    finally:
        sealed.chmod(mode)


@SEALED
@pytest.mark.parametrize("lost, slide_is_known", [
    ("core.excludesFile", True), ("a loop in its place", True), ("attributes", False), (".gitconfig", False),
    (".config/git/config", False), ("HOME", False)])
def test_a_hidden_file_is_not_credited_once_the_personal_rules_are_lost(tmp_path, monkeypatch, lost, slide_is_known):
    """The baseline read the rules, so it could not list the human's hidden file, nor the one whose other line endings an
    attribute excuses; the end of the task cannot read them and lists it. An edit of a tracked file stays the task's as
    long as only ignore rules are missing."""
    root, data = _committed(tmp_path, "slide.md", "notes.md"), tmp_path / "data"
    configs = {name: name for name in (".gitconfig", ".config/git/config")}
    home = _personal_rules(tmp_path, monkeypatch, root, configs.get(lost, ".gitconfig"))
    notes = root / "notes.md"
    notes.write_bytes(notes.read_bytes().replace(b"\n", b"\r\n"))
    git(root, "add", "notes.md")
    os.utime(notes, (1, 1))  # Git has to open it
    baseline = _start(data, SimpleNamespace(root=root))
    assert not any(name in str(baseline) for name in ("new.tmp", "notes.md")), "no look can name what a rule hides"
    (root / "slide.md").write_text("the new title\n", encoding="utf-8")
    rules = home / ".gitignore"
    sealed = home / {"HOME": "", "attributes": ".config/git/attributes", **configs}.get(lost, ".gitignore")
    mode = sealed.stat().st_mode
    if lost == "a loop in its place":
        rules.rename(home / "kept")
        rules.symlink_to(rules)
    else:
        sealed.chmod(0)
    try:
        ended = _terminal(data)
    finally:
        if lost == "a loop in its place":
            rules.unlink()
            (home / "kept").rename(rules)
        else:
            sealed.chmod(mode)
    assert ended["candidates"] == (["slide.md"] if slide_is_known else []), ended
    assert ("notes.md" if lost == "attributes" else "new.tmp") in ended["unread"]
    assert ended["blockers"] == ["unread_files"], ended

    back = attribution.attributed_git_candidates(data, "chat", root)
    assert not {"new.tmp", "notes.md"} & {*back["candidates"], *(back.get("unread") or ())}, "hidden again and untouched"
    assert back["blockers"] == ([] if slide_is_known else ["unread_files"]), back


@pytest.mark.skipif(os.name == "nt", reason="needs a symbolic link")
def test_personal_rules_that_can_be_read_put_nothing_in_doubt(tmp_path, monkeypatch):
    """Dotfiles are often links into a folder of their own, an address may name no file at all, and there can be two
    configurations."""
    root, data = _committed(tmp_path, "slide.md"), tmp_path / "data"
    home = _personal_rules(tmp_path, monkeypatch, root, ".config/git/config")
    (home / ".gitignore").rename(home / "dotfiles")
    (home / ".gitignore").symlink_to("dotfiles")
    (home / ".config" / "git" / "attributes").unlink()
    _start(data, SimpleNamespace(root=root))
    for name in ("slide.md", "made.md"):
        (root / name).write_text("by the task\n", encoding="utf-8")
    ended = _terminal(data)
    assert (ended["candidates"], ended["blockers"], ended.get("unread")) == (["made.md", "slide.md"], [], None)


@pytest.mark.parametrize("relative", [False, True])
def test_a_global_configuration_under_any_name_puts_nothing_in_doubt(tmp_path, monkeypatch, relative):
    """An ordinary installation names its person's own file. Git refuses a relative include on its command line, and on
    Windows the null device, which a test run sets, is one (``nul``)."""
    root, home = _committed(tmp_path, "slide.md"), tmp_path / "home"
    home.mkdir()
    (home / ".gitconfig").write_text("[user]\n\tname = Human\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("GIT_CONFIG_GLOBAL", raising=False)
    if relative:
        monkeypatch.setenv("GIT_CONFIG_GLOBAL", "no-such-config")
    for name in ("slide.md", "made.md"):
        (root / name).write_text("by the task\n", encoding="utf-8")
    look = _look(root)
    assert (sorted(look.names), look.unread) == (["made.md", "slide.md"], {})


@SEALED
@pytest.mark.parametrize("setting", [
    "GIT_CONFIG_GLOBAL=closed/git/config", "XDG_CONFIG_HOME=closed", "HOME= XDG_CONFIG_HOME=closed"])
def test_a_closed_global_configuration_under_a_relative_name_keeps_the_doubt(tmp_path, monkeypatch, setting):
    """Alone, beside the person's own file, and where Git has no HOME to look for another."""
    root, installed = _committed(tmp_path, "slide.md"), shutil.which("git")
    _personal_rules(tmp_path, monkeypatch, root)
    (tmp_path / "bin" / "git").write_text(
        f'#!/bin/sh\nunset XDG_CONFIG_HOME\nexport {setting}\n[ -n "$HOME" ] || unset HOME\nexec "{installed}" "$@"\n',
        encoding="utf-8")
    closed = root / "closed" / "git" / "config"
    closed.parent.mkdir(parents=True)
    closed.write_text("", encoding="utf-8")
    (root / "slide.md").write_text("the new title\n", encoding="utf-8")
    closed.chmod(0)
    try:
        look = _look(root)
    finally:
        closed.chmod(0o600)
    assert look.names == [] and look.unread["slide.md"]["unread"] == reading._RULES_UNREAD


@pytest.mark.skipif(os.name == "nt", reason="needs a symbolic link")
def test_rules_that_became_a_link_put_new_files_in_doubt(tmp_path):
    """Git never follows a link there and says so every time: its list is what its own user sees. A link that is
    committed says the same in every look; one that took the place of the rules uncovers what they hid."""
    root, data = _committed(tmp_path, "slide.md", ".gitignore"), tmp_path / "data"
    (root / ".gitignore").write_text("*.tmp\n", encoding="utf-8")
    git(root, "commit", "-qam", "rules")
    (root / "new.tmp").write_text("the human's draft\n", encoding="utf-8")
    _start(data, SimpleNamespace(root=root))
    (root / "slide.md").write_text("the new title\n", encoding="utf-8")
    (tmp_path / "rules").write_text("*.tmp\n", encoding="utf-8")
    (root / ".gitignore").unlink()
    (root / ".gitignore").symlink_to(tmp_path / "rules")
    ended = _terminal(data)
    assert (ended["candidates"], list(ended["unread"])) == ([".gitignore", "slide.md"], ["new.tmp"])
    shown = _look(root, options=(), attributing=False)
    assert (shown.names, shown.unread) == ([".gitignore", "slide.md", "new.tmp"], {})
    git(root, "commit", "-qam", "a link")
    look = _look(root)
    assert (look.names, look.unread) == (_git_names(root), {}) == (["new.tmp"], {})


@pytest.mark.skipif(os.name == "nt", reason="the host stand is a POSIX one")
@pytest.mark.parametrize("when", ["before", "after"])
@pytest.mark.parametrize("missing", ["folder", "thread"])
def test_a_look_that_fails_costs_a_command_nothing_but_the_list(tmp_path, monkeypatch, when, missing):
    """No room for a temporary folder, or no thread to be had: the command still runs, and what it returned is kept."""
    from ouroboros import safety
    from ouroboros.tools import shell, shell_effects
    from ouroboros.tools.registry import ToolRegistry

    root = _committed(tmp_path, "slide.md")
    ctx = _host(tmp_path / "host", monkeypatch, root)
    monkeypatch.setattr(safety, "check_safety", lambda *a, **k: (True, ""))
    real, looks = shell_effects._get_changed_files, []

    def refuse(*_args, **_kwargs):
        raise OSError(28, "No space left on device") if missing == "folder" else RuntimeError("can't start new thread")

    def look(*args, **kwargs):
        with monkeypatch.context() as patch:
            if len(looks) == ("before", "after").index(when):
                patch.setattr(reading.tempfile, "TemporaryDirectory", refuse) if missing == "folder" else (
                    patch.setattr(reading.threading.Thread, "start", refuse))
            looks.append(real(*args, **kwargs))
        return looks[-1]

    monkeypatch.setattr(shell_effects, "_get_changed_files", look)
    monkeypatch.setattr(shell, "_get_changed_files", look)
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=pathlib.Path(ctx.drive_root))
    registry.set_context(ctx)
    text = str(registry.execute("run_command", {"cmd": [
        sys.executable, "-c", "open('slide.md', 'w').write('the new title'); print('all is written')"]}))
    assert looks == ([None, ["slide.md"]] if when == "before" else [[], None])
    assert (root / "slide.md").read_text(encoding="utf-8") == "the new title"
    assert "all is written" in text and "exit_code=0" in text and "CHANGED_FILES_UNKNOWN" in text, text


@SEALED
def test_a_file_that_became_a_closed_folder_did_not_answer(tmp_path):
    root = _committed(tmp_path, "slide.md")
    (root / "slide.md").unlink()
    (root / "slide.md").mkdir()
    (root / "slide.md" / "new.md").write_text("", encoding="utf-8")
    (root / "slide.md").chmod(0)
    try:
        assert reading._ask_about(root, {"slide.md": 1}, (), time.monotonic() + SOON, 0.0) == (set(), {"slide.md"})
    finally:
        (root / "slide.md").chmod(0o700)
