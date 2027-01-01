"""Private checking copies of writable reviewer seats (review_checking).

Real git on a temp fixture: the frozen subject is read once, every seat gets its
own linked worktree of the subject's repository, the author's HEAD, index and
unstaged work are never touched by what a reviewer does in its copy (branches,
tags, stash and config are the repository's, shared and announced), and the copy's
work survives as evidence before the copy is released.
"""
from __future__ import annotations

import errno
import json
import multiprocessing
import os
import pathlib
import shutil
import subprocess
import sys
import threading
import time
import unicodedata
from types import SimpleNamespace

import pytest

from ouroboros import review_checking as rc
from ouroboros.git_selection import SELECTED_GIT_ENV
from tests._slow_git import posix_git, slow_git  # noqa: F401 — a Git whose write of a copy runs long or fails
from tests._task_controls import copies_recorded
from tests._writable_review_shared import author as _author
from tests._writable_review_shared import released_files_go
from tests.test_review_checkout_lifecycle import directory_source

# Re-bound through a module attribute: a fixture imported by name that reappears
# as a test parameter is an F811 redefinition under the CI ruff gate.
author = _author


def _git(cwd, *args):
    return subprocess.run(["git", *args], cwd=str(cwd), check=True, capture_output=True, text=True).stdout.strip()


def _author_state(repo):
    """What a reviewer's copy never touches: the author's HEAD, index and files."""
    return {"head": _git(repo, "rev-parse", "HEAD"), "index": _git(repo, "write-tree"),
            "worktree": (repo / "f.txt").read_text()}


def old_clone_seat(data, author, source, operation, task="task"):
    """A seat made before linked worktrees: an independent clone at the frozen parent and tree,
    whose marker records no Git facts (installs keep such seats until they are captured)."""
    home = rc.seat_dir(data, task, operation)
    home.mkdir(parents=True)
    area = home / "area"
    _git(author.parent, "clone", "-q", "--shared", "--no-checkout", str(author), str(area))
    _git(area, "checkout", "-q", "--detach", source["parent"])
    _git(area, "read-tree", "--reset", "-u", source["tree"])
    (home / "checking.json").write_text(json.dumps({"schema": 1, "task_id": task, "operation_id": operation,
                                                    "source": dict(source), "area": str(area)}))
    return area


def test_staged_subject_reaches_every_seat_and_reviewer_git_never_moves_the_authors_head_index_or_files(
        author, tmp_path):
    data = tmp_path / "data"
    source = rc.freeze_checking_source(author, data_root=data, subject=rc.SUBJECT_INDEX)
    before = _author_state(author)
    one = pathlib.Path(rc.prepare_seat_area(data, "task", "op-1", source))
    two = pathlib.Path(rc.prepare_seat_area(data, "task", "op-2", source))
    assert (one / ".git").is_file()  # a linked worktree, sharing the author's object store:
    assert (one / _git(one, "rev-parse", "--git-common-dir")).resolve() == (author / ".git").resolve()
    assert (one / "f.txt").read_text() == "A staged\n"  # staged A, never unstaged B
    assert _git(one, "write-tree") == source["tree"]
    assert _git(one, "rev-parse", "HEAD") == source["parent"]
    assert "f.txt" in _git(one, "diff", "--cached", "--name-only")
    assert (one / ".review-drive" / "task" / "view.txt").read_text() == "byte-exact evidence\n"
    # Ordinary reviewer git in its own copy: stash, branch, tag, config, commit.
    (one / "probe_test.py").write_text("assert True\n")
    _git(one, "add", "probe_test.py")
    subprocess.run(["git", "-c", "user.email=r@r", "-c", "user.name=r", "stash"], cwd=one, check=True,
                   capture_output=True)
    subprocess.run(["git", "stash", "pop"], cwd=one, check=True, capture_output=True)
    _git(one, "branch", "reviewer-branch")
    _git(one, "config", "core.reviewerKnob", "set")
    assert _author_state(author) == before
    assert not (two / "probe_test.py").exists()  # seats never share a copy
    # Announced, not hidden: a branch or a config value a reviewer makes is the repository's.
    assert "refs/heads/reviewer-branch" in _git(author, "show-ref") and _git(author, "config", "core.reviewerKnob") == "set"
    assert "create no branch or tag, do not stash and change no Git config" in rc.checking_instructions(str(one), source)


def test_a_rejoin_reuses_the_copy_as_the_reviewer_left_it(author, tmp_path):
    data = tmp_path / "data"
    source = rc.freeze_checking_source(author, data_root=data, subject=rc.SUBJECT_INDEX)
    area = pathlib.Path(rc.prepare_seat_area(data, "task", "op-1", source))
    (area / "fixture.txt").write_text("reviewer work\n")
    _git(area, "add", "fixture.txt")  # an index-changed copy is still this seat's copy
    assert rc.prepare_seat_area(data, "task", "op-1", source) == str(area)
    assert (area / "fixture.txt").read_text() == "reviewer work\n"


def test_only_the_attempt_that_made_a_copy_retires_it_unsent(author, tmp_path):
    """``allocation`` is the maker's proof (operation, capture generation, ``allocated_by``): a rejoin or a handoff to
    an explicit successor revokes it, a remade copy has its own, an empty or partial one proves nothing, and a copy
    that could not be made names none."""
    from ouroboros.review_continuation import transfer_checking_copy

    data = tmp_path / "data"
    source = rc.freeze_checking_source(author, data_root=data, subject=rc.SUBJECT_INDEX)
    made, rejoined = {}, {}
    area = pathlib.Path(rc.prepare_seat_area(data, "task", "op-1", source, allocation=made))
    assert made == {"operation_id": "op-1", "capture_id": "", "allocated_by": made["allocated_by"]} and made["allocated_by"]
    assert rc.prepare_seat_area(data, "task", "op-1", source, allocation=rejoined) == str(area) and rejoined == {}
    for unsent in (made, {**made, "allocated_by": ""}, {}):
        assert rc.terminal_seat_evidence(data, "task", "op-1", None, unsent=unsent) == {} and area.is_dir()
    assert rc.capture_seat_evidence(data, "task", "op-1")["status"] == "retained" and not area.exists()
    again = {}
    assert rc.prepare_seat_area(data, "task", "op-1", source, allocation=again) == str(area)
    assert again["capture_id"] and again["capture_id"] != made["capture_id"]  # a new generation, a new maker
    assert rc.terminal_seat_evidence(data, "task", "op-1", None, unsent={**again, "capture_id": ""}) == {}
    transfer_checking_copy(data, "task", "op-1", "op-2")  # the copy now belongs to an explicit successor
    assert rc.terminal_seat_evidence(data, "task", "op-1", None, unsent=again).get("status") == "capture_failed"
    assert rc.terminal_seat_evidence(data, "task", "op-2", None, unsent=again) == {} and area.is_dir()
    for view in source["evidence_views"].values():
        shutil.rmtree(view)  # no longer retained: the next copy cannot be made
    failed = {}
    with pytest.raises(rc.CheckingAreaUnavailable, match="no longer retained"):
        rc.prepare_seat_area(data, "task", "op-3", source, allocation=failed)
    assert failed == {}


def test_terminal_evidence_keeps_patch_named_files_and_ignored_listing_then_releases(author, tmp_path):
    data = tmp_path / "data"
    source = rc.freeze_checking_source(author, data_root=data, subject=rc.SUBJECT_INDEX)
    area = pathlib.Path(rc.prepare_seat_area(data, "task", "op-1", source))
    (area / "new_test.py").write_bytes(b"print(1)\n")
    (area / ".cache").mkdir()
    (area / ".cache" / "out.bin").write_bytes(b"\x00\x01")
    (area / "tools").mkdir()
    (area / "tools" / "pyvenv.cfg").write_text("home = /usr/bin\n")  # an environment by its marker, not by its name
    (area / rc.EVIDENCE_DIRNAME).mkdir()
    (area / rc.EVIDENCE_DIRNAME / "log.txt").write_text("pytest: 1 failed\n")
    evidence = rc.capture_seat_evidence(data, "task", "op-1")
    assert evidence["status"] == "retained" and not area.exists()
    assert "A\tnew_test.py" in evidence["changed"]
    assert all(".review-drive" not in row for row in evidence["changed"])  # host evidence is not reviewer work
    assert evidence["ignored_not_retained"] == [".cache/", "tools/"]
    assert [row["path"] for row in evidence["named_evidence"]] == [f"{rc.EVIDENCE_DIRNAME}/log.txt"]
    patch = pathlib.Path(evidence["evidence_dir"], "delta.patch").read_bytes()
    assert b"new_test.py" in patch and b"f.txt" not in patch  # the subject itself is not the reviewer's delta
    assert rc.capture_seat_evidence(data, "task", "op-1")["status"] == "retained"  # replayed, not recomputed

    # A non-cache ignored output is listed, not retained: a capture without release keeps the copy,
    # the receipted replay releases it.
    area2 = pathlib.Path(rc.prepare_seat_area(data, "task", "op-2", source))
    (area2 / "build").mkdir()
    (area2 / "build" / "out.bin").write_bytes(b"built")
    with rc._seat_locked(rc.seat_dir(data, "task", "op-2")):
        ev2_norel = rc._capture_locked(data, "task", "op-2", release=False)
    assert ev2_norel["status"] == "retained" and area2.exists() and ev2_norel["ignored_not_retained"] == ["build/"]
    ev2_rec = rc.capture_seat_evidence(data, "task", "op-2")
    assert ev2_rec["status"] == "retained" and not area2.exists()


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="an unlistable folder needs POSIX modes, not root")
def test_a_failed_capture_keeps_the_recoverable_copy_and_names_the_gap(author, tmp_path):
    data = tmp_path / "data"
    source = rc.freeze_checking_source(author, data_root=data, subject=rc.SUBJECT_INDEX)
    area = pathlib.Path(rc.prepare_seat_area(data, "task", "op-1", source))
    (area / "locked").mkdir()
    (area / "locked" / "result.txt").write_text("reviewer output\n")
    (area / "locked").chmod(0)  # Git cannot list it: the inventory would be incomplete
    try:
        evidence = rc.capture_seat_evidence(data, "task", "op-1")
        assert evidence["status"] == "capture_failed" and "could not be fully listed" in evidence["error"]
        assert area.exists()
    finally:
        (area / "locked").chmod(0o755)
    assert rc.capture_seat_evidence(data, "task", "op-1")["status"] == "retained" and not area.exists()


@pytest.mark.skipif(os.name == "nt", reason="symlink privileges vary on Windows")
def test_a_replaced_git_pointer_is_never_read_and_the_copy_still_leaves_its_registration(author, tmp_path):
    data = tmp_path / "data"
    source = rc.freeze_checking_source(author, data_root=data, subject=rc.SUBJECT_INDEX)
    area = pathlib.Path(rc.prepare_seat_area(data, "task", "op-1", source))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (area / ".git").unlink()
    (area / ".git").symlink_to(elsewhere)  # what the copy's own pointer says is never followed
    (area / "probe.txt").write_text("reviewer change\n")
    evidence = rc.capture_seat_evidence(data, "task", "op-1")
    assert evidence["status"] == "retained" and "A\tprobe.txt" in evidence["changed"]
    assert not area.exists() and elsewhere.is_dir()
    assert len(_git(author, "worktree", "list", "--porcelain").split("\nworktree ")) == 1


def _aside(data):
    folder = data / "state" / "custody_staging"
    return sorted(folder.iterdir()) if folder.is_dir() else []


def _of_a_copy(path):
    return not {"custody_staging", "review_checkouts"}.isdisjoint(pathlib.Path(path).parts)  # a capture has its own folders


@pytest.fixture
def removal_behind(monkeypatch):
    """A released copy's files go once the test lets them, never in the caller's own thread, and Git is asked to forget
    a copy only once its place is empty."""
    from ouroboros import subagent_worktrees

    git, remove, caller, go = rc._worktree, subagent_worktrees._force_rmtree, threading.current_thread(), threading.Event()

    def worktree(common, *args):
        assert args[0] != "remove" or not os.path.lexists(args[-1]), "Git was left a whole copy to remove"
        return git(common, *args)

    def files(path):
        if not _of_a_copy(path):
            return remove(path)
        assert threading.current_thread() is not caller, f"the caller waited for the files of {path}"
        go.wait(30)
        remove(path)
    monkeypatch.setattr(rc, "_worktree", worktree)
    monkeypatch.setattr(subagent_worktrees, "_force_rmtree", files)
    yield go
    go.set()
    released_files_go()


@pytest.mark.parametrize("pointer", ["kept", "overwritten"])
def test_an_answer_does_not_wait_for_the_files_of_its_released_copy(author, tmp_path, removal_behind, request, pointer):
    """Once its evidence is in, a copy has left its place and Git's list, whatever its own pointer says; its files go
    behind the answer, read-only ones in read-only folders too."""
    data, before = tmp_path / "data", _author_state(author)
    source = rc.freeze_checking_source(author, data_root=data, subject=rc.SUBJECT_INDEX)
    area = pathlib.Path(rc.prepare_seat_area(data, "task", "op-1", source))
    if pointer == "overwritten":
        (area / ".git").unlink()  # Git hides it on Windows, where a hidden file is not opened to be written over
        (area / ".git").write_text(f"gitdir: {author / '.git'}\n")
    (area / "out").mkdir()
    (area / "out" / "note.txt").write_bytes(b"the reviewer's\n")
    (area / "out" / "note.txt").chmod(0o400)
    (area / "out").chmod(0o500)
    request.addfinalizer(lambda: [left.chmod(0o700) for left in data.rglob("out")])  # a red run leaves a folder that can go
    receipt = rc.terminal_seat_evidence(data, "task", "op-1", {"summary": {"state": "succeeded"}})
    assert receipt["status"] == "retained" and "cleanup_error" not in receipt and not area.exists()
    assert _git(author, "worktree", "list", "--porcelain").count("worktree ") == 1 and _author_state(author) == before
    [entry] = _aside(data)
    assert (entry / "area.noindex" / "out" / "note.txt").read_bytes() == b"the reviewer's\n"
    removal_behind.set()
    released_files_go()
    assert _aside(data) == [] and _author_state(author) == before


@pytest.mark.parametrize("parent", [object(), None], ids=["a pool worker", "a script it started"])
def test_only_a_pool_worker_may_end_before_the_files_of_a_released_copy(author, tmp_path, monkeypatch, removal_behind, parent):
    """What a worker leaves the server sweeps; a review script's own data root has no server, and a script started from a
    worker's shell has that worker's environment."""
    data = tmp_path / "data"
    source = rc.freeze_checking_source(author, data_root=data, subject=rc.SUBJECT_INDEX)
    rc.prepare_seat_area(data, "task", "op-1", source)
    monkeypatch.setenv("OUROBOROS_IN_WORKER", "1")
    monkeypatch.setattr(multiprocessing, "parent_process", lambda: parent)
    assert rc.terminal_seat_evidence(data, "task", "op-1", {"summary": {"state": "succeeded"}})["status"] == "retained"
    [behind] = [thread for thread in threading.enumerate() if thread.name == "released-review-copy"]
    assert behind.daemon is (parent is not None)


@pytest.mark.parametrize("fault", ["no thread", "no process"])
def test_a_full_machine_costs_a_released_copys_answer_nothing_but_time(author, tmp_path, monkeypatch, fault):
    data = tmp_path / "data"
    source = rc.freeze_checking_source(author, data_root=data, subject=rc.SUBJECT_INDEX)
    area = pathlib.Path(rc.prepare_seat_area(data, "task", "op-1", source))
    git, start = rc._git, threading.Thread.start

    def full(thread):
        if thread.name == "released-review-copy":
            raise RuntimeError("can't start new thread")
        start(thread)

    def spawn(cwd, *args, **options):
        if "remove" in args:
            raise BlockingIOError(errno.EAGAIN, "Resource temporarily unavailable")
        return git(cwd, *args, **options)
    if fault == "no thread":
        monkeypatch.setattr(threading.Thread, "start", full)
    else:
        monkeypatch.setattr(rc, "_git", spawn)
    receipt = rc.terminal_seat_evidence(data, "task", "op-1", {"summary": {"state": "succeeded"}})
    released_files_go()
    assert receipt["status"] == "retained" and "cleanup_error" not in receipt and not area.exists() and _aside(data) == []


@pytest.mark.parametrize("seat", ["thread", "thread without its marker", "operation"])
def test_a_new_copy_waits_for_no_removal_of_the_one_before(author, tmp_path, removal_behind, seat):
    data = tmp_path / "data"
    source = rc.freeze_checking_source(author, data_root=data, subject=rc.SUBJECT_INDEX)

    def prepare(turn):
        if seat == "operation":
            return pathlib.Path(rc.prepare_seat_area(data, "task", "op-1", source))
        return pathlib.Path(rc.thread_seat_area(data, "task", "plan_review:t1", source, operation_id=turn))
    area = prepare("turn-1")
    (area / "left.txt").write_bytes(b"of the turn before\n")
    if seat == "operation":
        assert rc.capture_seat_evidence(data, "task", "op-1", hold=True)["status"] == "retained"  # its copy still stands
    elif seat != "thread":
        (area.parent / "checking.json").unlink()
    assert prepare("turn-2") == area and _git(area, "write-tree") == source["tree"] and not (area / "left.txt").exists()
    [entry] = _aside(data)
    assert (entry / "area.noindex" / "left.txt").is_file()
    assert _git(author, "worktree", "list", "--porcelain").count("worktree ") == 2, "the author's and the new copy"


@pytest.mark.parametrize("why", ["another volume", "a junction", "a scanner on Windows"])
def test_a_copy_that_cannot_be_moved_is_removed_in_its_place(author, tmp_path, monkeypatch, why):
    from ouroboros import subagent_worktrees

    data, rename, remove, refusals, removed = tmp_path / "data", pathlib.Path.rename, subagent_worktrees._force_rmtree, [], []
    source = rc.freeze_checking_source(author, data_root=data, subject=rc.SUBJECT_INDEX)
    area = pathlib.Path(rc.prepare_seat_area(data, "task", "op-1", source))

    def refused(path, target):
        if "custody_staging" not in pathlib.Path(target).parts or why == "a scanner on Windows" and refusals:
            return rename(path, target)
        assert why != "a junction", "a junction is never moved"
        refusals.append(path)
        raise OSError(errno.EXDEV, "Cross-device link", str(path))
    monkeypatch.setattr(pathlib.Path, "rename", refused)
    monkeypatch.setattr(subagent_worktrees, "_force_rmtree",
                        lambda path: (removed.extend([path] if _of_a_copy(path) else []), remove(path)))
    monkeypatch.setattr(rc, "IS_WINDOWS", why == "a scanner on Windows")  # there a refusal can pass in a moment
    if why == "a junction":  # what ``Path.is_symlink`` does not see on Windows
        monkeypatch.setattr(rc.delegate_named_evidence, "linked", lambda path: pathlib.Path(path) == area)
    receipt = rc.terminal_seat_evidence(data, "task", "op-1", {"summary": {"state": "succeeded"}})
    released_files_go()
    assert receipt["status"] == "retained" and "cleanup_error" not in receipt and not area.exists()
    assert _git(author, "worktree", "list", "--porcelain").count("worktree ") == 1 and _aside(data) == []
    assert (removed == [area]) is (why != "a scanner on Windows")


def test_a_worktree_subject_freezes_the_live_tree_once(author, tmp_path):
    data = tmp_path / "data"
    source = rc.freeze_checking_source(author, data_root=data)
    area = pathlib.Path(rc.prepare_seat_area(data, "task", "op-1", source))
    (author / "f.txt").write_text("edited after the freeze\n")
    assert (area / "f.txt").read_text() == "A staged\nB unstaged\n"
    late = pathlib.Path(rc.prepare_seat_area(data, "task", "op-2", source))
    assert (late / "f.txt").read_text() == "A staged\nB unstaged\n"  # a later seat reads the same frozen input


@pytest.mark.parametrize("stalled", ["ouroboros.review_checking._stat_digest", "ouroboros.artifact_storage.clone_or_copy2"])
def test_a_result_freeze_refuses_in_time_when_the_ignored_evidence_does_not_answer(author, tmp_path, monkeypatch,
                                                                                   stalled):
    data, asked, release = tmp_path / "data", threading.Event(), threading.Event()

    def silent(*_args):
        asked.set()
        release.wait(120)
        raise OSError("fixture: released after the wave had its answer")

    monkeypatch.setattr(stalled, silent)
    seat = SimpleNamespace(route="agent_session", session_access="full")
    began = time.monotonic()
    try:
        source = rc.wave_checking_source(author, [seat], data_root=data, within=5.0)
        assert time.monotonic() - began < 60 and asked.is_set()
        assert source == {"unavailable": "CheckingAreaUnavailable: not read in time: .review-drive"}
        views = data / "state" / "review_checkouts" / "views"
        assert all(entry.name.startswith(".") for entry in views.glob("*"))  # nothing published, at most staging
    finally:
        release.set()
        for thread in threading.enumerate():
            if thread.name == "review-evidence":
                thread.join(30)


def test_a_result_freeze_in_time_equals_an_unbounded_one_with_and_without_a_commit(author, tmp_path):
    data = tmp_path / "data"
    bounded = rc.freeze_checking_source(author, data_root=data, within=30.0)
    assert bounded == rc.freeze_checking_source(author, data_root=data)
    view = pathlib.Path(bounded["evidence_views"][".review-drive"])
    assert (view / "task" / "view.txt").read_bytes() == b"byte-exact evidence\n"
    _git(author, "update-ref", "-d", "HEAD")  # unborn: the same files over the empty tree
    unborn = rc.freeze_checking_source(author, data_root=data, within=30.0)
    assert unborn == rc.freeze_checking_source(author, data_root=data)
    assert unborn == {**bounded, "parent": ""}


@pytest.mark.skipif(os.name == "nt", reason="the stalled Git is a POSIX shell script")
def test_a_result_freeze_refuses_in_time_when_head_does_not_answer(author, tmp_path, monkeypatch):
    shim = tmp_path / "bin" / "git"
    shim.parent.mkdir()
    shim.write_text(f'#!/bin/sh\ncase "$*" in *"HEAD^{{commit}}"*) exec sleep 60;; esac\n'
                    f'exec "{shutil.which("git")}" "$@"\n', encoding="utf-8")
    shim.chmod(0o755)
    monkeypatch.delenv(SELECTED_GIT_ENV, raising=False)
    monkeypatch.setenv("PATH", str(shim.parent), prepend=os.pathsep)
    seat = SimpleNamespace(route="agent_session", session_access="full")
    began = time.monotonic()
    source = rc.wave_checking_source(author, [seat], data_root=tmp_path / "data", within=3.0)
    assert source["unavailable"].startswith("TreeUnlisted: git rev-parse gave no answer"), source
    assert time.monotonic() - began < 45


def test_a_refused_result_freeze_names_every_file_that_did_not_answer(author, monkeypatch):
    names = [f"lost-{index}.bin" for index in range(7)]
    monkeypatch.setattr("ouroboros.tree_reading.not_readable_now", lambda *_args: names)
    assert rc._frozen_within(author, "HEAD", 30.0) == ("", f"not read in time: {', '.join(names)}")


def test_named_evidence_is_frozen_with_the_subject_not_read_live_by_each_seat(author, tmp_path):
    data, drive = tmp_path / "data", author / ".review-drive"
    source = rc.freeze_checking_source(author, data_root=data, subject=rc.SUBJECT_INDEX)
    first = pathlib.Path(rc.prepare_seat_area(data, "task", "op-1", source))
    (first / "probe.txt").write_text("seat experiment\n")
    (drive / "task" / "view.txt").write_text("rewritten after the freeze\n")
    (drive / "later").mkdir()
    (drive / "later" / "view.txt").write_text("a later attempt's view\n")
    late = pathlib.Path(rc.prepare_seat_area(data, "task", "op-2", source))
    thread = pathlib.Path(rc.thread_seat_area(data, "task", "plan_review:t1", source))
    for area in (first, late, thread):  # one wave, one evidence input
        assert (area / ".review-drive" / "task" / "view.txt").read_bytes() == b"byte-exact evidence\n"
        assert not (area / ".review-drive" / "later").exists()
    shutil.rmtree(drive)  # the attempt settled and released its view
    assert rc.prepare_seat_area(data, "task", "op-1", source) == str(first)  # a rejoin keeps the copy as left
    assert (first / "probe.txt").read_text() == "seat experiment\n"
    shutil.rmtree(late)  # a lost copy: the same operation's rejoin rematerializes the frozen input
    rc.prepare_seat_area(data, "task", "op-2", source)
    assert (late / ".review-drive" / "task" / "view.txt").read_bytes() == b"byte-exact evidence\n"
    shutil.rmtree(rc.seat_dir(data, "task", "op-2") / "area.noindex")
    for view in source["evidence_views"].values():
        shutil.rmtree(view)  # no longer retained: a named gap, never the live folder instead
    (drive / "task").mkdir(parents=True)
    (drive / "task" / "view.txt").write_text("newer live bytes\n")
    with pytest.raises(rc.CheckingAreaUnavailable, match="no longer retained"):
        rc.prepare_seat_area(data, "task", "op-2", source)
    with pytest.raises(rc.CheckingAreaUnavailable, match="no longer retained"):
        rc.thread_seat_area(data, "task", "plan_review:t2", source)
    assert not (rc.seat_dir(data, "task", "op-2") / "area.noindex").exists()  # refused before any copy


def test_an_ordinary_folder_is_read_in_place_and_a_view_keeps_links_modes_and_empty_dirs(tmp_path):
    folder, data = tmp_path / "plain", tmp_path / "data"
    folder.mkdir()
    (folder / "run.sh").write_text("echo hi\n")
    (folder / "run.sh").chmod(0o755)
    (folder / "empty").mkdir()
    (folder / "link").symlink_to("run.sh")
    assert rc.freeze_checking_source(folder, data_root=data) == {"kind": "workspace", "root": str(folder)}
    assert not (data / "state" / "review_checkouts" / "views").exists()  # reading in place copies nothing
    source = directory_source(folder, data)  # a skill payload's retained view still copies the folder whole
    assert directory_source(folder, data)["view"] == source["view"]  # unchanged folder, one view
    area = pathlib.Path(rc.prepare_seat_area(data, "task", "op-1", source))
    assert os.readlink(area / "link") == "run.sh" and (area / "empty").is_dir()
    assert os.access(area / "run.sh", os.X_OK)
    (folder / "run.sh").write_text("author edit\n")
    assert (area / "run.sh").read_text() == "echo hi\n"
    (area / "result.txt").write_text("checked")
    evidence = rc.capture_seat_evidence(data, "task", "op-1")
    assert evidence["changed"] == ["result.txt"] and [f["path"] for f in evidence["files"]] == ["result.txt"]


@pytest.mark.parametrize("link_times_supported", [False, True])
def test_directory_link_delta_compares_only_copyable_times(tmp_path, monkeypatch, link_times_supported):
    folder, data = tmp_path / "plain", tmp_path / "data"
    folder.mkdir()
    (folder / "target").write_bytes(b"original")
    for name in ("unchanged", "retargeted"):
        (folder / name).symlink_to("target")
    source = directory_source(folder, data)
    area = pathlib.Path(rc.prepare_seat_area(data, "task", "op-1", source))
    (area / "retargeted").unlink()
    (area / "retargeted").symlink_to("different-target")
    supported = os.supports_follow_symlinks - {os.utime}
    monkeypatch.setattr(os, "supports_follow_symlinks", supported | {os.utime} if link_times_supported else supported)
    lstat = pathlib.Path.lstat

    def changed_link_time(path):
        info = lstat(path)
        if path.parent == area and path.name in {"unchanged", "retargeted"}:
            # Deterministic copy-time drift, independent of the host's timestamp resolution.
            before = lstat(pathlib.Path(source["view"]) / path.name)
            return SimpleNamespace(st_mode=info.st_mode, st_mtime_ns=before.st_mtime_ns + 1_000_000_000)
        return info

    monkeypatch.setattr(pathlib.Path, "lstat", changed_link_time)
    evidence = rc.capture_seat_evidence(data, "task", "op-1")
    assert evidence["status"] == "retained" and evidence["gaps"] == []
    assert evidence["changed"] == (["retargeted", "unchanged"] if link_times_supported else ["retargeted"])
    assert evidence["files"] == []  # links stay typed metadata, never dereferenced
    change = evidence["entries"]["retargeted"]
    assert change["before"]["target"] == "target" and change["after"]["target"] == "different-target"
    assert ("mtime_ns" in change["after"]) is link_times_supported


@pytest.mark.parametrize("where", ["entry", "area"])
def test_a_junction_a_reviewer_made_is_a_link_whose_target_is_never_read(tmp_path, monkeypatch, where):
    """Windows lists a junction as a folder, and ``os.walk`` enters it. A writable copy's delta records one the reviewer
    made by its own lstat, a link to its target, never listed, beside the reviewer's ordinary file; a copy replaced
    by one is refused as a copy replaced by a symlink is, its target unread."""
    from tests.test_delegated_verification_scratch import _Junctions, _listed, _through

    folder, data, outside = tmp_path / "plain", tmp_path / "data", tmp_path / "outside"
    (folder / "sub").mkdir(parents=True)
    (folder / "sub" / "kept.txt").write_bytes(b"as reviewed\n")
    (outside / "nested").mkdir(parents=True)
    (outside / "nested" / "marker.log").write_bytes(b"not the reviewer's\n")
    area = pathlib.Path(rc.prepare_seat_area(data, "task", "op-1", directory_source(folder, data)))
    if where == "area":
        shutil.rmtree(area)
        link = area
    else:
        (area / "sub" / "report.txt").write_bytes(b"checked\n")
        link = area / "sub" / "linked"
    _Junctions(monkeypatch).make(outside, link)
    target, listed = os.readlink(link), _listed(monkeypatch)
    evidence = rc.capture_seat_evidence(data, "task", "op-1")
    assert _through(listed, link) == [], "its target was listed"
    if where == "area":
        assert evidence == {"status": "capture_failed", "area": str(area),
                            "error": "checking area was replaced by a symlink; target was not read"}
        return
    assert (evidence["status"], evidence["gaps"], evidence["changed"]) == ("retained", [], ["sub/linked", "sub/report.txt"])
    assert [f["path"] for f in evidence["files"]] == ["sub/report.txt"]
    after = evidence["entries"]["sub/linked"]["after"]
    assert (after["kind"], after["target"]) == ("symlink", target)


def test_a_payload_copy_must_carry_the_reviewed_hash(tmp_path):
    folder = tmp_path / "skill"
    folder.mkdir()
    (folder / "main.py").write_text("print('H')\n")
    digest = lambda root: (pathlib.Path(root) / "main.py").read_text()  # noqa: E731 - a stand-in loader hash
    bound = rc.bound_directory_source(folder, data_root=tmp_path / "data", expected_hash="print('H')\n",
                                      content_hash_of=digest)
    assert bound["kind"] == "directory" and bound["content_hash"] == "print('H')\n"
    moved = rc.bound_directory_source(folder, data_root=tmp_path / "data", expected_hash="H2", content_hash_of=digest)
    assert "unavailable" in moved


def test_only_writable_session_seats_freeze_a_source(author, tmp_path):
    seat = lambda route, access: SimpleNamespace(route=route, session_access=access)  # noqa: E731
    readonly = [seat("agent_session", "readonly"), seat("agent_session", ""), seat("api_chat", "full")]
    assert rc.wave_checking_source(str(author), readonly, data_root=tmp_path) == {}
    writable = [seat("agent_session", "full")]
    assert rc.wave_checking_source(str(author), writable, data_root=tmp_path)["kind"] == "git_tree"
    assert "unavailable" in rc.wave_checking_source(str(tmp_path / "missing"), [seat("agent_session", "full")],
                                                    data_root=tmp_path)


def test_a_thread_refresh_keeps_frozen_index_and_parent_without_synthetic_commits(author, tmp_path):
    data = tmp_path / "data"
    first = rc.freeze_checking_source(author, data_root=data, subject=rc.SUBJECT_INDEX)
    area = pathlib.Path(rc.thread_seat_area(data, "task", "plan_review:t1", first, operation_id="turn-1"))
    assert _git(area, "write-tree") == first["tree"]
    assert _git(area, "rev-parse", "HEAD") == first["parent"]
    (author / "f.txt").write_text("A staged\nround two\n")
    _git(author, "add", "f.txt")
    second = rc.freeze_checking_source(author, data_root=data, subject=rc.SUBJECT_INDEX)
    with pytest.raises(rc.CheckingAreaUnavailable, match="same thread operation"):
        rc.thread_seat_area(data, "task", "plan_review:t1", second, operation_id="turn-1")
    assert rc.thread_seat_area(data, "task", "plan_review:t1", second, operation_id="turn-2") == str(area)
    assert rc._receipt(data, "task", "turn-1")["status"] == "retained"  # captured before the refresh
    assert _git(area, "write-tree") == second["tree"]
    assert _git(area, "rev-parse", "HEAD") == second["parent"]


def test_instructions_name_the_copy_the_pristine_subject_and_no_apply(author, tmp_path):
    source = rc.freeze_checking_source(author, data_root=tmp_path, subject=rc.SUBJECT_INDEX)
    text = rc.checking_instructions("/copy", source, str(author))
    assert "/copy" in text and source["tree"] in text and "nothing you change is applied" in text
    assert "not an OS sandbox" in text
    folder = {"kind": "directory", "root": "/payload", "view": "/views/x"}
    assert "reference repository stays /repo" in rc.checking_instructions("/copy", folder, "/repo")
    assert json.dumps(source)  # the frozen source is a plain, durable record
    live = rc.checking_instructions("/seat", {"kind": "workspace", "root": "/task"}, "/task")
    assert "live folder /task: read it in place" in live and "do not write it" in live
    assert "starts empty" in live and "retains only .review-evidence/ as evidence" in live and "your copy's" not in live


def test_a_rejoin_cannot_replace_the_original_checking_subject(author, tmp_path):
    drive = tmp_path / "drive"
    original = rc.freeze_checking_source(author, data_root=drive, subject=rc.SUBJECT_INDEX)
    area = pathlib.Path(rc.prepare_seat_area(drive, "task-1", "original-op", original))
    (area / "retained-work.txt").write_bytes(b"unfinished check\n")
    (author / "f.txt").write_bytes(b"replacement subject\n")
    _git(author, "add", "f.txt")
    replacement = rc.freeze_checking_source(author, data_root=drive, subject=rc.SUBJECT_INDEX)
    with pytest.raises(rc.CheckingAreaUnavailable, match="cannot change its frozen source"):
        rc.prepare_seat_area(drive, "task-1", "original-op", replacement)
    assert (area / "f.txt").read_bytes() == b"A staged\n"
    assert (area / "retained-work.txt").read_bytes() == b"unfinished check\n"


def test_frozen_review_subject_survives_later_live_index_changes(author, tmp_path):
    from ouroboros.tools.review_subject import ReviewSubjectSpec, freeze_subject

    drive = tmp_path / "drive"
    frozen = freeze_subject(SimpleNamespace(), ReviewSubjectSpec(
        root_kind="active_workspace", root=str(author), kind="index", governance_root=str(author)))
    (author / "f.txt").write_bytes(b"later candidate\n")
    _git(author, "add", "f.txt")
    original_evidence = (author / ".review-drive/task/view.txt").read_bytes()
    source = rc.frozen_checking_source(frozen, data_root=drive)
    (author / ".review-drive/task/view.txt").write_bytes(b"later evidence\n")
    area = pathlib.Path(rc.prepare_seat_area(drive, "task", "original-subject", source))
    assert source["tree"] == frozen.tree_sha != _git(author, "write-tree")
    assert (area / "f.txt").read_bytes() == b"A staged\n"
    assert (area / ".review-drive/task/view.txt").read_bytes() == original_evidence
    assert (author / "f.txt").read_bytes() == b"later candidate\n"


def _clones_seen(monkeypatch):
    from ouroboros import artifact_storage

    seen, real = [], artifact_storage.clone_file

    def observed(source, destination):
        outcome = real(source, destination)
        seen.append((pathlib.Path(destination), outcome))
        return outcome

    monkeypatch.setattr(artifact_storage, "clone_file", observed)
    return seen


def _shape(root):
    """What a copy must keep of its folder: copy2's facts and the links and empty folders."""
    found = {}
    for path in sorted(root.rglob("*")):
        info = path.lstat()
        found[path.relative_to(root).as_posix()] = (info.st_mode, os.readlink(path) if path.is_symlink() else "",
                                                    info.st_size if path.is_file() else 0,
                                                    info.st_mtime_ns if path.is_file() and not path.is_symlink() else 0)
    return found


def test_a_skill_view_and_its_seat_copy_clone_and_every_reviewer_edit_stays_in_its_copy(tmp_path, monkeypatch):
    """The view and the seat's copy are physical copies of a folder that is read, not changed: each clones
    where it can, the comparison the capture rests on still sees no change, and an edit in place is seen,
    retained and never reaches the view or the author's folder."""
    folder, data = tmp_path / "skill", tmp_path / "data"
    (folder / "env" / "empty").mkdir(parents=True)
    (folder / "run.sh").write_bytes(b"echo hi\n" * 1024)
    (folder / "run.sh").chmod(0o755)
    (folder / "locked.txt").write_bytes(b"read only\n" * 1024)
    (folder / "locked.txt").chmod(0o440)
    os.utime(folder / "locked.txt", ns=(1_600_000_000_000_000_001, 1_600_000_001_000_000_001))
    (folder / "link").symlink_to("run.sh")
    (folder / "dangling").symlink_to("nowhere")
    seen = _clones_seen(monkeypatch)
    source = directory_source(folder, data)
    view = pathlib.Path(source["view"])
    area = pathlib.Path(rc.prepare_seat_area(data, "task", "op-1", source))
    assert len(seen) == 4, "two files, a view and a copy: links and folders never reach the clone"
    if sys.platform == "darwin":
        assert all(outcome for _path, outcome in seen), "APFS clones them"
    assert _shape(folder) == _shape(view) == _shape(area)
    with (area / "run.sh").open("r+b") as handle:  # the shared blocks' own inode, in place
        handle.write(b"EDITED")
    evidence = rc.capture_seat_evidence(data, "task", "op-1")
    assert evidence["changed"] == ["run.sh"] and evidence["status"] == "retained"
    retained = pathlib.Path(evidence["evidence_dir"]) / "files" / "run.sh"
    assert retained.read_bytes().startswith(b"EDITED")
    for pristine in (folder / "run.sh", view / "run.sh"):
        assert pristine.read_bytes() == b"echo hi\n" * 1024


def test_a_refused_clone_leaves_the_same_copy_and_the_same_comparison(tmp_path, monkeypatch):
    from ouroboros import artifact_storage

    folder, data = tmp_path / "skill", tmp_path / "data"
    folder.mkdir()
    (folder / "run.sh").write_bytes(b"echo hi\n")
    (folder / "run.sh").chmod(0o750)
    monkeypatch.setattr(artifact_storage, "clone_file", lambda source, destination: False)
    source = directory_source(folder, data)
    area = pathlib.Path(rc.prepare_seat_area(data, "task", "op-1", source))
    assert _shape(folder) == _shape(pathlib.Path(source["view"])) == _shape(area)
    (area / "new.txt").write_text("checked")
    assert rc.capture_seat_evidence(data, "task", "op-1")["changed"] == ["new.txt"]


def test_frozen_evidence_reaches_a_git_copy_through_clones_and_an_edit_stays_there(author, tmp_path, monkeypatch):
    live = author / ".review-drive" / "task" / "view.txt"
    os.utime(live, ns=(1_600_000_000_000_000_001, 1_600_000_001_000_000_001))
    data = tmp_path / "data"
    seen = _clones_seen(monkeypatch)
    source = rc.freeze_checking_source(author, data_root=data)
    area = pathlib.Path(rc.prepare_seat_area(data, "task", "op-1", source))
    view = pathlib.Path(source["evidence_views"][".review-drive"]) / "task" / "view.txt"
    copied = area / ".review-drive" / "task" / "view.txt"
    assert [path.name for path, _outcome in seen] == ["view.txt", "view.txt"], "the view, then the seat's copy"
    assert copied.read_bytes() == b"byte-exact evidence\n" and os.lstat(copied).st_mtime_ns == os.lstat(live).st_mtime_ns
    with copied.open("r+b") as handle:
        handle.write(b"EDITED")
    assert view.read_bytes() == live.read_bytes() == b"byte-exact evidence\n"


@pytest.mark.skipif(sys.platform != "darwin", reason="real APFS clones and compression")
def test_named_evidence_stays_a_stream_because_a_clone_would_be_refused_compression(tmp_path):
    """Why ``retain_files`` does not clone: the ``record_compression`` floor refuses a record while a clone of it
    lives, and for good where the volume counts no clones (APFS keeps the may-share mark after the peer is gone)."""
    from ouroboros import artifact_storage
    from ouroboros.delegate_named_evidence import retain_named_evidence

    area = tmp_path / "area"
    (area / rc.EVIDENCE_DIRNAME).mkdir(parents=True)
    source = area / rc.EVIDENCE_DIRNAME / "out.log"
    source.write_bytes(b"a finished test log, line after line\n" * 8192)
    (tmp_path / "evidence").mkdir()
    [kept] = retain_named_evidence(area, tmp_path / "evidence" / "files", [], preserve_mode=False)
    retained = tmp_path / "evidence" / "files" / kept["path"]
    assert artifact_storage._may_share(retained) is False
    assert artifact_storage.compression_outcome(retained) == "compressed"
    assert retained.read_bytes() == source.read_bytes()


@pytest.mark.parametrize("configured", [True, False])
def test_git_checking_delta_obeys_same_settings_floor(author, tmp_path, monkeypatch, configured):
    from ouroboros import config, review_checking as rc

    settings = {"MCP_SERVERS": [{"headers": {"Accept": "application/json",
                                            "Authorization": "Bearer sample-fixture-value"}}]}
    monkeypatch.setattr(config, "load_settings", lambda **kw: settings if configured else {})
    data = tmp_path / "data"
    copied = json.dumps(settings, indent=2).encode()  # the settings file's own bytes: a secret beside its name
    (author / "former-output").write_bytes(copied)
    _git(author, "add", "former-output")
    source = rc.freeze_checking_source(author, data_root=data, subject=rc.SUBJECT_INDEX)
    area = pathlib.Path(rc.prepare_seat_area(data, "task", "op-1", source))
    (area / "former-output").unlink()
    (area / "report.txt").write_text("sample result application/json, token sample-fixture-value", encoding="utf-8")
    (area / "renamed.json").write_bytes(b"x" * ((1 << 20) - 4) + copied)
    cache = area / "__pycache__"
    cache.mkdir()
    (cache / "byproduct.pyc").write_bytes(b"unused cache")
    readers = []
    popen = subprocess.Popen

    def observe(argv, *args, **kwargs):
        if "cat-file" in argv and ("--batch" in argv or "blob" in argv):
            readers.append(argv[argv.index("cat-file") + 1])
        return popen(argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", observe)
    receipt = rc.capture_seat_evidence(data, "task", "op-1")
    patch = (pathlib.Path(receipt["evidence_dir"]) / "delta.patch").read_bytes()
    assert readers == (["--batch"] if configured else [])
    assert {g["path"] for g in receipt["gaps"] if g.get("reason") == "installation_settings" and g["size"]} == (
        {"renamed.json", "former-output"} if configured else set())
    assert b"sample result application/json, token sample-fixture-value" in patch  # a mention is evidence
    assert (b'"Authorization": "Bearer sample-fixture-value"' in patch) != configured
    assert b"byproduct.pyc" not in patch


def test_receipted_seat_releases_at_run_end_with_ignored_outputs_unless_kept(author, tmp_path, monkeypatch):
    from ouroboros import owner_keep

    data = tmp_path / "data"
    (author / ".gitignore").write_text(".review-drive/\nbuild/\n.cache/\ndist/\n.coverage\n.DS_Store\n")
    _git(author, "add", ".gitignore")
    source = rc.freeze_checking_source(author, data_root=data, subject=rc.SUBJECT_INDEX)
    area = pathlib.Path(rc.prepare_seat_area(data, "task-out", "op-out", source))
    (area / "dist").mkdir()
    (area / "dist" / "pkg.whl").write_bytes(b"built wheel")
    (area / ".coverage").write_bytes(b"coverage data")
    (area / ".DS_Store").write_bytes(b"finder")
    receipt = rc.capture_seat_evidence(data, "task-out", "op-out")
    assert receipt["status"] in rc._RECEIPTED and "kept_reason" not in receipt
    assert not area.exists()  # released at run end, its ignored outputs disclosed by the receipt

    kept = pathlib.Path(rc.prepare_seat_area(data, "task-kept", "op-kept", source))
    (kept / ".coverage").write_bytes(b"coverage data")
    monkeypatch.setattr(owner_keep, "is_kept", lambda root, task_id: task_id == "task-kept")
    assert rc.capture_seat_evidence(data, "task-kept", "op-kept")["status"] in rc._RECEIPTED
    assert (kept / ".coverage").is_file()  # the owner's Keep holds the captured copy


def test_review_starts_while_task_custody_lock_is_briefly_held(author, tmp_path):
    import threading

    from ouroboros.task_custody import task_custody_lock

    data = tmp_path / "data"
    source = rc.freeze_checking_source(author, data_root=data, subject=rc.SUBJECT_INDEX)
    area = pathlib.Path(rc.prepare_seat_area(data, "task-busy", "op-busy", source))
    assert rc.capture_seat_evidence(data, "task-busy", "op-busy", hold=True)["status"] in rc._RECEIPTED
    (area / "left-by-run.txt").write_text("old run\n", encoding="utf-8")
    held, done = threading.Event(), threading.Event()

    def hold_lock():
        with task_custody_lock(data, "task-busy", timeout_sec=5) as locked:
            assert locked
            held.set()
            done.wait(30)

    worker = threading.Thread(target=hold_lock)
    worker.start()
    try:
        assert held.wait(30)
        again = pathlib.Path(rc.prepare_seat_area(data, "task-busy", "op-busy", source))
    finally:
        done.set()
        worker.join(30)
    assert again == area and area.is_dir() and not (area / "left-by-run.txt").exists()  # rebuilt from its frozen source


@posix_git
def test_a_copy_written_past_the_old_ten_minute_limit_is_ready(author, tmp_path, slow_git):  # noqa: F811
    """#5070: on a loaded Mac tens of thousands of files take longer than that, and nothing else is wrong."""
    source = rc.freeze_checking_source(author, data_root=tmp_path / "data", subject=rc.SUBJECT_INDEX)
    slow_git.lasting(700)
    area = pathlib.Path(rc.prepare_seat_area(tmp_path / "data", "task", "op-1", source))
    assert slow_git.writing and _git(area, "write-tree") == source["tree"]
    assert (area / "f.txt").read_text() == "A staged\n" and _git(area, "status", "--porcelain") == "M  f.txt"


@posix_git
def test_a_failed_write_leaves_nothing_under_the_copys_name_and_a_retry_removes_nothing(
        author, tmp_path, slow_git, monkeypatch):  # noqa: F811
    data = tmp_path / "data"
    source = rc.freeze_checking_source(author, data_root=data, subject=rc.SUBJECT_INDEX)
    home = rc.seat_dir(data, "task", "op-1")
    slow_git.mode("failing")
    with pytest.raises(rc.CheckingAreaUnavailable, match="the disk said no"):
        rc.prepare_seat_area(data, "task", "op-1", source)
    assert not (home / "area.noindex").exists()
    [unfinished] = home.parent.glob(".next-*")
    assert unfinished.name.endswith(".noindex") and rc.next_area_home(unfinished.name) == home.name
    assert (unfinished / "f.txt").read_text() == "A staged\n"
    slow_git.mode("plain")
    monkeypatch.setattr(rc, "_remove_checking_area", lambda *_a, **_k: pytest.fail("a retry waits for no removal"))
    area = pathlib.Path(rc.prepare_seat_area(data, "task", "op-1", source))
    assert area == home / "area.noindex" and _git(area, "write-tree") == source["tree"] and unfinished.is_dir()


def test_an_unfinished_copy_an_older_body_left_in_place_is_moved_aside(author, tmp_path, monkeypatch):
    data = tmp_path / "data"
    source = rc.freeze_checking_source(author, data_root=data, subject=rc.SUBJECT_INDEX)
    area = pathlib.Path(rc.prepare_seat_area(data, "task", "op-1", source))
    marker = area.parent / "checking.json"
    recorded = json.loads(marker.read_text())
    recorded.pop("git")
    marker.write_text(json.dumps({**recorded, "materializing": True}))
    (area / "partial.txt").write_text("half a copy\n")
    monkeypatch.setattr(rc, "_remove_checking_area", lambda *_a, **_k: pytest.fail("a retry waits for no removal"))
    assert rc.prepare_seat_area(data, "task", "op-1", source) == str(area)
    [aside] = area.parent.parent.glob(".next-*")
    assert (aside / "partial.txt").is_file() and not (area / "partial.txt").exists()
    assert _git(area, "write-tree") == source["tree"] == _git(aside, "write-tree")  # Git knows both


@pytest.mark.parametrize("fault", ["git-refuses", "registered-elsewhere"])
def test_a_written_copy_git_does_not_register_in_its_place_is_not_a_copy(author, tmp_path, monkeypatch, fault):
    data = tmp_path / "data"
    source = rc.freeze_checking_source(author, data_root=data, subject=rc.SUBJECT_INDEX)
    real = rc._worktree
    if fault == "git-refuses":
        monkeypatch.setattr(rc, "_worktree", lambda common, *args: args[0] != "move" and real(common, *args))
    else:
        monkeypatch.setattr("ouroboros.worktree_removal.checkout_identity", lambda *_a: [0, 0, 0, 0, str(tmp_path)])
    with pytest.raises(rc.CheckingAreaUnavailable):
        rc.prepare_seat_area(data, "task", "op-1", source)
    home = rc.seat_dir(data, "task", "op-1")
    assert not (home / "area.noindex").exists() and len(list(home.parent.glob(".next-*"))) == 1
    assert json.loads((home / "checking.json").read_text())["materializing"] is True


@pytest.mark.skipif(sys.platform != "darwin", reason="only macOS keeps a folder's letters decomposed and lets Git compose them")
@pytest.mark.parametrize("seat", ["run", "thread"])
def test_a_copy_reaches_its_place_under_a_folder_whose_letters_are_spelled_in_two_signs(author, tmp_path, seat):
    """Finder creates such names; Git writes the same folder's name composed, so the two links differ as text. The copy is
    still the one Git's entry names, so its reviewer's work is saved."""
    data = tmp_path / unicodedata.normalize("NFD", "Мой café") / "data"
    assert unicodedata.normalize("NFC", str(data)) != str(data)
    data.mkdir(parents=True)
    source = rc.freeze_checking_source(author, data_root=data, subject=rc.SUBJECT_INDEX)

    def prepare():
        if seat == "run":
            return pathlib.Path(rc.prepare_seat_area(data, "task", "op-1", source))
        return pathlib.Path(rc.thread_seat_area(data, "task", "plan_review:t1", source, operation_id="op-1"))
    area = prepare()
    assert _git(area, "write-tree") == source["tree"] and (area / "f.txt").read_bytes() == b"A staged\n"
    assert not list(area.parent.parent.glob(".next-*")) and prepare() == area  # and the same seat finds it again
    (area / "f.txt").write_bytes(b"edited\n")
    receipt = rc._capture_locked(data, "task", "op-1", release=False)
    assert (receipt["status"], receipt.get("changed")) == ("retained", ["M\tf.txt"])


def test_the_marker_tells_of_rules_the_copys_own_file_no_longer_says(author, tmp_path):
    """The marker says ``unconverted`` only of a copy no rule converted. A tree can have ``.gitattributes`` itself written
    in another encoding: the checkout went by its rules, but Git cannot read them in the copy's file."""
    data, told = tmp_path / "data", []
    (tmp_path / "rules").write_bytes(b".gitattributes working-tree-encoding=UTF-16LE\nf.txt ident\n")
    rules = _git(author, "hash-object", "-w", "--no-filters", str(tmp_path / "rules"))
    for operation in ("op-1", "op-2"):
        source = rc.freeze_checking_source(author, data_root=data, subject=rc.SUBJECT_INDEX)
        area = pathlib.Path(rc.prepare_seat_area(data, "task", operation, source))
        told.append(json.loads((area.parent / "checking.json").read_text(encoding="utf-8"))["git"].get("unconverted"))
        _git(author, "update-index", "--add", "--cacheinfo", f"100644,{rules},.gitattributes")
    assert (area / ".gitattributes").read_bytes().startswith(".git".encode("utf-16-le")) and told[0] and told[1] is None


@pytest.mark.parametrize("kind", ["git", "directory"])
@pytest.mark.parametrize("scanner", ["lets go", "stays until a Stop", "stays"])
def test_windows_tries_a_refused_move_again_while_a_scanner_holds_the_new_files(
        author, tmp_path, monkeypatch, kind, scanner):
    """The move itself is refused here as Windows refuses it; everything around it is real."""
    from ouroboros.review_copy_write import CopyWatch
    from ouroboros.tools.shell_process import CommandStopped

    data, refused, git, rename = tmp_path / "data", [], rc._worktree, pathlib.Path.rename
    (tmp_path / "skill").mkdir()
    (tmp_path / "skill" / "run.py").write_bytes(b"pass\n")
    source = (rc.freeze_checking_source(author, data_root=data, subject=rc.SUBJECT_INDEX) if kind == "git"
              else directory_source(tmp_path / "skill", data))
    monkeypatch.setattr(rc, "IS_WINDOWS", True)
    monkeypatch.setattr(rc, "_MOVE_PAUSE_SEC", 0.0)
    monkeypatch.setattr(rc, "_MOVE_RETRY_SEC", 0.2 if scanner == "stays" else 60.0)

    def held(source_path) -> bool:
        if ".next-" not in str(source_path) or scanner == "lets go" and len(refused) == 3:
            return False
        refused.append(source_path)
        return True

    def moved(path, target):
        if held(path):
            raise PermissionError(13, "The process cannot access the file because it is being used by another process")
        return rename(path, target)
    monkeypatch.setattr(rc, "_worktree", lambda common, *args: not (args[0] == "move" and held(args[-2])) and git(common, *args))
    monkeypatch.setattr(pathlib.Path, "rename", moved)
    watch = CopyWatch(control=lambda: "cancelled" if scanner == "stays until a Stop" and len(refused) > 4 else "")
    if scanner == "lets go":
        area = pathlib.Path(rc.prepare_seat_area(data, "task", "op-1", source, watch=watch))
        assert area.is_dir() and len(refused) == 3
        return
    with pytest.raises(CommandStopped if scanner == "stays until a Stop" else rc.CheckingAreaUnavailable):
        rc.prepare_seat_area(data, "task", "op-1", source, watch=watch)
    home = rc.seat_dir(data, "task", "op-1")
    assert len(refused) > 1 and not (home / "area.noindex").exists() and len(list(home.parent.glob(".next-*"))) == 1


def test_a_refused_move_is_final_at_once_where_nothing_holds_a_file_for_a_moment(author, tmp_path, monkeypatch):
    data, moves, real = tmp_path / "data", [], rc._worktree
    source = rc.freeze_checking_source(author, data_root=data, subject=rc.SUBJECT_INDEX)
    monkeypatch.setattr(rc, "IS_WINDOWS", False)
    monkeypatch.setattr(rc, "_worktree", lambda common, *args: not (
        args[0] == "move" and not moves.append(args)) and real(common, *args))
    with pytest.raises(rc.CheckingAreaUnavailable, match="did not move the written checking copy"):
        rc.prepare_seat_area(data, "task", "op-1", source)
    assert len(moves) == 1


@posix_git
def test_a_stop_that_comes_as_git_fails_is_the_answer(author, tmp_path, slow_git):  # noqa: F811
    from ouroboros.review_copy_write import STOPPED, CopyWatch
    from ouroboros.tools.shell_process import CommandStopped

    data = tmp_path / "data"
    source = rc.freeze_checking_source(author, data_root=data, subject=rc.SUBJECT_INDEX)
    slow_git.mode("failing")
    watch = CopyWatch(data_root=data, control=lambda: "cancelled" if slow_git.writing else "")
    with pytest.raises(CommandStopped) as ended:
        rc.prepare_seat_area(data, "task", "op-1", source, watch=watch)
    assert ended.value.tree_ended is True and watch.ended == STOPPED
    [copy] = copies_recorded(data)
    assert (copy["outcome"], copy["cause"]) == ("stopped", "cancelled")


@posix_git
def test_a_reviewers_own_copy_is_written_by_one_process_on_macos_too(
        author, tmp_path, slow_git, monkeypatch):  # noqa: F811
    """Reviewers' copies are written side by side, and several processes each made them slower (#5070)."""
    source = rc.freeze_checking_source(author, data_root=tmp_path / "data", subject=rc.SUBJECT_INDEX)
    monkeypatch.setattr("ouroboros.review_copy_write.IS_MACOS", True)
    rc.prepare_seat_area(tmp_path / "data", "task", "op-1", source)
    assert slow_git.workers == ""


@posix_git
@pytest.mark.parametrize("look", ["config", "ls-tree"])
def test_a_stop_is_heard_while_git_answers_beside_the_write(author, slow_git, monkeypatch, look):  # noqa: F811
    from ouroboros import review_copy_write as copies
    from ouroboros.tools.shell_process import CommandStopped

    monkeypatch.setattr(copies, "IS_MACOS", True)
    slow_git.looking(look)
    watch = copies.CopyWatch(control=lambda: "cancelled" if slow_git.writing else "")
    began = time.monotonic()
    with pytest.raises(CommandStopped):
        copies.write_files(lambda args, **options: copies.copy_git(["git", *args], cwd=author, **options), "HEAD^{tree}",
                           watch, env=dict(os.environ), parallel=True)
    assert watch.ended == copies.STOPPED and time.monotonic() - began < 20
    assert not (slow_git.here / "workers").exists(), "nothing was written after the Stop"
    assert watch.write_seconds is None, "a write that never started took no time, not zero"


@posix_git
def test_one_copy_tells_the_owner_once_that_it_is_long_and_records_how_it_ended(
        author, tmp_path, slow_git, monkeypatch):  # noqa: F811
    from ouroboros import delegate_custody, utils
    from ouroboros.review_copy_write import CopyWatch

    data, told, unfinished, append = tmp_path / "data", [], [], utils.append_jsonl
    source = rc.freeze_checking_source(author, data_root=data, subject=rc.SUBJECT_INDEX)
    home = rc.seat_dir(data, "task", "op-1")

    def recorded(path, row, **kwargs):
        unfinished.append("materializing" in json.loads((home / "checking.json").read_text()))
        return append(path, row, **kwargs)
    monkeypatch.setattr(utils, "append_jsonl", recorded)
    monkeypatch.setattr(delegate_custody, "emit", lambda *_a, **_k: pytest.fail("the task store keeps nothing of a copy"))

    def watch():
        return CopyWatch("Reviewer A's code copy", data_root=data, task_id="task", progress=told.append)
    slow_git.mode("failing")
    with pytest.raises(rc.CheckingAreaUnavailable):
        rc.prepare_seat_area(data, "task", "op-1", source, watch=watch())
    assert told == []  # a short write says nothing
    slow_git.lasting(700)
    rc.prepare_seat_area(data, "task", "op-1", source, watch=watch())
    files = len(_git(author, "ls-tree", "-r", "--name-only", source["tree"]).splitlines())
    [said] = told
    assert "Reviewer A" in said and str(files) in said and "nothing has been sent" in said
    failed, ready = copies_recorded(data)
    assert unfinished == [True, False], '"ready" follows the finished marker'
    assert failed["outcome"] == "failed" and "the disk said no" in failed["reason"] and failed["ts"]
    assert (ready["outcome"], ready["files"], ready["task_id"]) == ("ready", files, "task") and ready["seconds"] >= 700
    assert {"workers", "load", "copy"} <= set(ready) and not {"reason", "cause"} & set(ready)
    assert 700 <= ready["write_seconds"] <= ready["seconds"] and failed["write_seconds"] is not None


def test_a_long_reason_is_recorded_with_its_beginning_its_end_and_its_length(tmp_path):
    from ouroboros.review_copy_write import CopyWatch

    words = "error: unable to create file a.txt" + "\nerror: unable to create file b.txt" * 500 + "\nfatal: the disk is full"
    with pytest.raises(rc.CheckingAreaUnavailable) as raised, CopyWatch(data_root=tmp_path).recorded():
        raise rc.CheckingAreaUnavailable(words)
    [copy] = copies_recorded(tmp_path)
    assert str(raised.value) == words, "the caller's refusal is whole"
    assert "unable to create file a.txt" in copy["reason"] and copy["reason"].endswith("fatal: the disk is full")
    assert len(copy["reason"]) < len(words) < copy["reason_chars"] and "\n...\n" in copy["reason"]


def test_a_journal_that_cannot_be_written_never_costs_the_copy(author, tmp_path):
    from ouroboros.review_copy_write import CopyWatch

    data = tmp_path / "data"
    source = rc.freeze_checking_source(author, data_root=data, subject=rc.SUBJECT_INDEX)
    (data / "logs").write_text("a file where the journal's folder belongs")
    assert pathlib.Path(rc.prepare_seat_area(data, "task", "op-1", source, watch=CopyWatch(data_root=data))).is_dir()


def test_a_write_git_never_started_records_no_time():
    from ouroboros import review_copy_write as copies
    from ouroboros.tools.shell_process import CommandStopped

    def git(args, **_options):
        if "read-tree" not in args:  # the write names the copy's own work tree before it (#6808)
            return subprocess.CompletedProcess(args, 0, b"", b"")
        stopped = CommandStopped(args, "", "", exit_observed=True)
        stopped.process_not_started = True
        raise stopped
    watch = copies.CopyWatch()
    with pytest.raises(CommandStopped):
        copies.write_files(git, "HEAD^{tree}", watch, env={})
    assert watch.write_seconds is None
