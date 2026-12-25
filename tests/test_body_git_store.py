"""The managed checkout's own Git store (``body_git_store``): whole again after a filtered fetch, and collected.

Real Git over a local ``file://`` server that serves filtered fetches and single objects, as GitHub does.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import pathlib
import shutil
import subprocess
import time
from typing import NamedTuple

import pytest

from ouroboros import body_git_store, maintenance, maintenance_jobs, store
from ouroboros.process_census import INSTALL_SCOPE_PREFIX, mint_marker
from supervisor import git_ops

LANE = body_git_store.NAME
OFFLINE = {"GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": ""}
WHO = {f"GIT_{role}_{field}": value for role in ("AUTHOR", "COMMITTER")
       for field, value in (("NAME", "t"), ("EMAIL", "t@example.invalid"))}


def git(cwd, *args, data=None, check=True, env=None):
    """Bytes both ways: given text, Windows would send Git its own line ends."""
    done = subprocess.run(["git", *args], cwd=cwd, input=None if data is None else data.encode("utf-8"), capture_output=True,
                          env={**os.environ, **WHO, **(env or {})})
    done.stdout, done.stderr = (stream.decode("utf-8", "replace") for stream in (done.stdout, done.stderr))
    assert not check or done.returncode == 0, (args, done.stderr)
    return done


def gone(path: pathlib.Path) -> None:
    """Git writes its packs and objects read-only, and Windows removes no such file."""
    path.chmod(0o600)
    path.unlink()


def commit_on(server, name: str) -> str:
    """A commit only SERVER holds, on top of its ``main``: one new file ``new/<name>.txt``."""
    text = f"{name}\n"
    git(server, "fast-import", "--quiet", data=(
        f"commit refs/heads/{name}\ncommitter t <t@example.invalid> 1700000000 +0000\ndata 1\nx\n"
        f"from refs/heads/main^0\nM 100644 inline new/{name}.txt\ndata {len(text)}\n{text}\n"))
    return git(server, "rev-parse", name).stdout.strip()


class World(NamedTuple):
    root: pathlib.Path
    body: pathlib.Path
    server: pathlib.Path
    url: str

    def foreign(self, name: str) -> str:
        return commit_on(self.server, name)

    def filtered(self, *refspecs: str, url: str = "", form: str = "blob:none") -> None:
        git(self.body, "fetch", "-q", "--no-tags", f"--filter={form}", url or self.url, *refspecs)

    def reads(self, commit: str, name: str) -> bool:
        """The commit's own file, from this store alone."""
        return git(self.body, "show", f"{commit}:new/{name}.txt", env=OFFLINE, check=False).stdout == f"{name}\n"

    def packs(self) -> set:
        return {path.name for path in (self.body / ".git" / "objects" / "pack").glob("*.pack")}

    def crowd(self, word: str = "object") -> None:
        for n in range(body_git_store.PACKS + 1):
            self.one_more_pack(f"{word} {n}\n")

    def crowd_loose(self) -> None:
        """More loose objects than Git's threshold in the one fan-out folder it counts."""
        texts, made = (f"loose {n}\n" for n in itertools.count()), 0
        while made <= body_git_store.LOOSE_IN_ONE_FOLDER:
            text = next(texts)
            if hashlib.sha1(f"blob {len(text)}\0{text}".encode("ascii")).hexdigest().startswith("17"):
                made += bool(git(self.body, "hash-object", "-w", "--stdin", data=text))

    def one_more_pack(self, text: str) -> str:
        name = git(self.body, "hash-object", "-w", "--stdin", data=text).stdout.strip()
        git(self.body, "pack-objects", "-q", str(self.body / ".git" / "objects" / "pack" / "pack"), data=f"{name}\n")
        return name

    def marked(self) -> bool:
        return git(self.body, "config", "--local", "--get-regexp", "promisor|partialclone", check=False).returncode == 0

    def due(self) -> bool:
        return maintenance.due(self.root, lane=LANE) == [LANE]

    def pass_(self) -> str:
        return maintenance.run(self.root, lane=LANE)["jobs"][LANE]["state"]

    def row(self) -> dict:
        return maintenance_jobs.job(self.root, LANE)


@pytest.fixture
def world(tmp_path, monkeypatch):
    server, body, root = tmp_path / "server.git", tmp_path / "app" / "repo", tmp_path / "app" / "data"
    git(tmp_path, "init", "-q", "--bare", "-b", "main", str(server))
    for key in ("uploadpack.allowFilter", "uploadpack.allowAnySHA1InWant"):
        git(server, "config", key, "true")
    git(server, "fast-import", "--quiet", data="".join(
        f"commit refs/heads/main\ncommitter t <t@example.invalid> {1600000000 + n} +0000\ndata 1\nx\n"
        f"M 100644 inline f{n % 7}.txt\ndata {len(str(n))}\n{n}\n" for n in range(40)))
    git(tmp_path, "clone", "-q", server.as_uri(), str(body))
    git(body, "config", "maintenance.auto", "false")  # a test's own fetch starts no upkeep in the background
    git(body, "config", "gc.pruneExpire", "never")  # a pass was here before
    (body / ".git" / "ouroboros-managed.json").write_text(json.dumps(
        {"managed_repo_dir": str(body), "managed_remote_url": server.as_uri()}), encoding="utf-8")
    (root / "state").mkdir(parents=True)
    monkeypatch.setattr(git_ops, "REPO_DIR", body)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    return World(root, body, server, server.as_uri())


@pytest.fixture
def asked(monkeypatch):
    """The form and the address of each request the job makes, in order."""
    from supervisor import update_source

    fetch, requests = update_source._git_network_bounded, []
    monkeypatch.setattr(update_source, "_git_network_bounded",
                        lambda args, **kw: requests.append((args[3], args[-1])) or fetch(args, **kw))
    return requests


def broken_commit(world, n: int) -> str:
    """A commit whose folder no store has, as a crash can leave one."""
    return git(world.body, "hash-object", "-t", "commit", "-w", "--stdin", "--literally", data=(
        f"tree {str(n) * 40}\nauthor t <t@example.invalid> 1 +0000\ncommitter t <t@example.invalid> 1 +0000\n\nx\n")).stdout.strip()


@pytest.mark.parametrize("form", ["blob:none", "tree:0"])
def test_after_a_filtered_fetch_an_unknown_commit_is_again_a_local_no(world, tmp_path, form):
    named, copied = world.foreign("named"), world.foreign("copied")
    world.filtered(f"{named}:refs/remotes/x/named", copied, form=form)
    git(world.body, "worktree", "add", "-q", "--detach", "--no-checkout", str(tmp_path / "copy"), copied)
    before, early = world.packs(), world.foreign("early")
    git(world.body, "cat-file", "-e", early)  # the harm: the look-up downloads what it asks about
    assert world.marked() and world.packs() - before and world.due() and not world.reads(named, "named")

    assert world.pass_() == "done" and not world.marked() and not world.due()
    # What a ref and a linked copy name, and what a task only looked up: a ref made now would keep Git from bringing the rest.
    assert world.reads(named, "named") and world.reads(copied, "copied") and world.reads(early, "early")
    before = world.packs()
    assert git(world.body, "cat-file", "-e", world.foreign("later"), check=False).returncode != 0
    assert world.packs() == before
    git(world.body, "gc", "-q")  # what removing the mark alone breaks
    pack = world.body / ".git" / "objects" / "pack"
    assert len([name for name in world.packs() if not (pack / name).with_suffix(".mtimes").exists()]) == 1, (
        "one pack of what is in use, beside the young objects nothing refers to; no second one kept for a promise")


def test_an_object_nobody_can_bring_keeps_the_mark_and_waits_for_new_packs(world):
    named = world.foreign("named")
    world.filtered(f"{named}:refs/remotes/x/named")
    away = world.server.rename(world.server.with_name("away.git"))
    for n in range(body_git_store.PACKS + 1):
        world.one_more_pack(f"object {n}\n")

    assert world.pass_() == "failed" and world.marked()
    assert len(world.packs()) <= 3, "collected all the same: the mark tells Git what may be missing"
    assert world.row()["errors"][0].startswith("of 1 missing objects ") and not world.due()
    assert world.url not in json.dumps(world.row())  # a remote's address may carry a credential

    away.rename(world.server)
    git(world.body, "cat-file", "-e", world.foreign("early"))
    assert world.due() and world.pass_() == "done" and not world.marked() and not world.row()["errors"]


def test_nothing_a_marked_store_holds_is_pruned(world):
    """Git takes what a filtered commit names for the remote's promise, also when the store holds it and that remote is
    gone, and prunes it by the person's term although it is in use."""
    git(world.body, "config", "gc.pruneExpire", "2.weeks.ago")
    named = world.foreign("named")
    world.filtered(f"{named}:refs/remotes/x/named")
    old = [git(world.body, "hash-object", "-w", "--stdin", data=text).stdout.strip() for text in ("named\n", "idle\n")]
    for name in old:
        os.utime(world.body / ".git" / "objects" / name[:2] / name[2:], (1700000000, 1700000000))
    world.server.rename(world.server.with_name("away.git"))
    for last in (False, True):
        for n in range(body_git_store.PACKS + 1):
            world.one_more_pack(f"object {last} {n}\n")
        assert world.pass_() == "done" and not world.marked() and world.reads(named, "named")
        held = git(world.body, "cat-file", "-e", old[1], check=False).returncode == 0
        assert held is not last, "what nothing refers to goes by the person's term once the store is whole"


@pytest.mark.parametrize("by_hand", [False, True])
def test_what_a_shared_clone_uses_stays_whoever_collects(world, tmp_path, by_hand):
    """A branch the clone was made from is deleted here, and its commits grow older than Git's two weeks."""
    git(world.body, "config", "--unset", "gc.pruneExpire")
    git(world.body, "config", "gc.worktreePruneExpire", "never")  # another term: it says nothing about objects
    assert world.due() and world.pass_() == "done" and not world.due(), "a store at rest gets the setting, once"

    git(world.body, "fetch", "-q", "--no-tags", world.url, f"{world.foreign('work')}:refs/heads/work")
    clone = tmp_path / "clone"
    git(tmp_path, "clone", "-q", "--shared", "--branch", "work", str(world.body), str(clone))
    git(clone, "commit", "-q", "--allow-empty", "-m", "the clone's own")
    git(clone, "remote", "remove", "origin")
    git(world.body, "branch", "-D", "work")
    objects = world.body / ".git" / "objects"
    for entry in objects.rglob("*"):
        if entry.is_file():
            os.utime(entry, (1700000000, 1700000000))
    world.crowd()
    if by_hand:
        git(world.body, "gc", "-q")  # as any Git command in the checkout starts it
    assert world.pass_() == "done" if not by_hand else True
    assert len(world.packs()) <= 2
    git(clone, "fsck", "--connectivity-only")
    assert git(clone, "show", "HEAD:new/work.txt").stdout == "work\n"


def test_a_clock_that_cannot_be_stopped_is_named_and_does_not_run_in_the_pass(world):
    git(world.body, "config", "--unset", "gc.pruneExpire")
    idle = git(world.body, "hash-object", "-w", "--stdin", data="idle\n").stdout.strip()
    os.utime(world.body / ".git" / "objects" / idle[:2] / idle[2:], (1700000000, 1700000000))
    lock = world.body / ".git" / "config.lock"  # what a killed `git config` leaves
    lock.touch()
    world.crowd()
    assert world.pass_() == "failed" and len(world.packs()) <= 2 and not world.due()
    assert world.row()["errors"][0].startswith("old history can still go by Git's clock: ")
    git(world.body, "cat-file", "-e", idle)
    lock.unlink()
    world.one_more_pack("later")
    assert world.due() and world.pass_() == "done" and not world.due() and not world.row()["errors"]


def test_a_pass_that_failed_before_the_term_existed_does_not_hold_it_back(world, monkeypatch):
    """The row an older body left names no clock; the failed collection itself still waits for other packs."""
    world.crowd()
    left = {key: value for key, value in body_git_store._seen(world.body).items() if key != "expires"}
    maintenance_jobs.record(world.root, LANE, state="failed", left=left, errors=["no space"])
    assert not world.due()
    git(world.body, "config", "--unset", "gc.pruneExpire")
    monkeypatch.setattr(body_git_store, "_collect", None)
    assert world.due() and world.pass_() == "failed" and not world.due() and world.row()["errors"] == ["no space"]
    assert git(world.body, "config", "--local", "gc.pruneExpire").stdout == "never\n"


def test_a_term_taken_away_during_the_pass_wakes_the_next_one(world, monkeypatch):
    world.crowd()
    collect = body_git_store._collect
    monkeypatch.setattr(body_git_store, "_collect", lambda repo: (
        collect(repo), git(repo, "config", "--unset", "gc.pruneExpire"))[0])
    assert world.pass_() == "done" and world.due()
    monkeypatch.setattr(body_git_store, "_collect", collect)
    assert world.pass_() == "done" and not world.due()
    assert git(world.body, "config", "--local", "gc.pruneExpire").stdout == "never\n"


def test_the_row_of_a_long_pass_waits_while_others_write_the_store(world, monkeypatch):
    record, refusals = maintenance_jobs.record, ["contention", "contention"]

    def refused(*args, **facts):
        if refusals:
            raise store.StoreBusy("busy", reason=refusals.pop(0))
        return record(*args, **facts)
    monkeypatch.setattr(maintenance_jobs, "record", refused)
    monkeypatch.setattr(body_git_store.time, "sleep", lambda _seconds: None)
    world.crowd()
    assert world.pass_() == "done" and world.row()["left"]["packs"] <= 2
    refusals.append("uninspectable")  # waiting would not end this one
    world.crowd("later")
    assert world.pass_() == "pending" and not refusals


@pytest.mark.parametrize("text, says", [
    ("[gc]\n\tpruneExpire = never\n", "never"), ("[gc] pruneexpire=2.weeks.ago", "2.weeks.ago"),
    ('[gc]\r\n\tPRUNEEXPIRE = "Never" # kept\r\n', "never"), ("[gc]\n\tpruneExpire = now\n\tpruneExpire = never\n", "never"),
    ("[core]\n\tbare = false\n[gc]\n\tauto = 1\n\tpruneExpire = 1.year.ago\n[alias]\n\tx = y\n", "1.year.ago"),
    ("[gc]\n\tworktreePruneExpire = never\n[alias]\n\tpruneExpire = config gc.pruneExpire\n", ""),
    ("[gc]\n\t# pruneExpire = never\n", ""), (None, "")])
def test_the_term_a_repositorys_own_configuration_names(tmp_path, text, says):
    if text is not None:
        (tmp_path / "config").write_bytes(text.encode("utf-8"))
    assert body_git_store.term(tmp_path) == says


def test_a_term_the_look_could_not_read_is_not_replaced_and_wakes_one_pass(world, monkeypatch):
    git(world.body, "config", "gc.pruneExpire", "1.year.ago")
    monkeypatch.setattr(body_git_store, "term", lambda _git_dir: "")
    assert world.due() and world.pass_() == "done" and not world.due()
    assert git(world.body, "config", "--local", "gc.pruneExpire").stdout == "1.year.ago\n"


def test_completing_a_store_changes_no_ref_whatever_the_persons_fetch_settings_say(world):
    """An address without a section of its own (the update source here) is where Git adds the tags to what it prunes."""
    git(world.body, "tag", "only-here")
    git(world.server, "tag", "only-there")
    world.filtered(f"{world.foreign('named')}:refs/remotes/x/named")
    git(world.body, "config", "--local", "--remove-section", f"remote.{world.url}")
    for key in ("fetch.prune", "fetch.pruneTags"):
        git(world.body, "config", key, "true")
    before = git(world.body, "for-each-ref").stdout
    assert "only-here" in before and "only-there" not in before
    assert world.due() and world.pass_() == "done" and git(world.body, "for-each-ref").stdout == before


def test_a_broken_commit_nothing_refers_to_does_not_hold_the_mark(world, asked):
    """No remote has what it names: the request for the rest must not fail with it, and what a server said it does not
    have is not asked for again."""
    named = world.foreign("named")
    world.filtered(f"{named}:refs/remotes/x/named")
    for n in (1, 2):
        broken_commit(world, n)
    assert world.pass_() == "done" and not world.marked() and world.reads(named, "named")
    assert asked == [("--filter=blob:none", world.url)] * 3, "what is in use, then each of the two until none is left"


@pytest.mark.parametrize("holder", ["a reflog", "the index of a copy"])
def test_what_only_a_reflog_or_a_copys_index_needs_keeps_the_mark(world, tmp_path, holder):
    """``git gc`` walks these too: without the mark it would fail there for ever."""
    world.filtered(world.foreign("named"))
    if holder == "a reflog":
        git(world.body, "branch", "moved", broken_commit(world, 1))
        git(world.body, "branch", "-f", "moved", "HEAD")
    else:
        git(world.body, "worktree", "add", "-q", "--detach", str(tmp_path / "copy"))
        git(tmp_path / "copy", "update-index", "--add", "--cacheinfo", f"100644,{'1' * 40},staged.txt")
    assert world.pass_() == "failed" and world.marked() and "1" * 40 in world.row()["errors"][0]


def test_as_many_packs_as_a_failed_pass_left_but_other_ones_wake_it(world):
    world.filtered(f"{world.foreign('named')}:refs/remotes/x/named")
    world.server.rename(world.server.with_name("away.git"))
    others, pack = world.packs(), world.body / ".git" / "objects" / "pack"
    world.one_more_pack("goes")
    [goes] = world.packs() - others
    left = world.packs()
    assert world.pass_() == "failed" and world.packs() == left and not world.due()
    world.one_more_pack("comes")
    for path in pack.glob(f"{pathlib.Path(goes).stem}.*"):
        gone(path)
    assert len(world.packs()) == len(left) and world.due()


def test_a_pass_that_brought_nothing_does_not_repack_twice(world, monkeypatch):
    run, collected = body_git_store._git, []

    def refused(repo, *args, **kw):
        if "gc" in args:
            collected.append(args)
            return 128, "", "error: failed to run reflog\nfatal: no space"  # Git 2.53 goes on past an abandoned ref lock
        return run(repo, *args, **kw)

    monkeypatch.setattr(body_git_store, "_git", refused)
    broken_commit(world, 1)  # asked for, and nobody has it: nothing came
    for n in range(body_git_store.PACKS + 1):
        world.one_more_pack(f"object {n}\n")
    assert world.pass_() == "failed" and len(collected) == 1
    world.filtered(f"{world.foreign('named')}:refs/remotes/x/named")
    assert world.pass_() == "failed" and len(collected) == 3, "what was missing may be why Git refused"


def test_a_note_that_cannot_be_removed_is_said_and_not_walked_for_at_every_look(world, monkeypatch):
    world.filtered(f"{world.foreign('named')}:refs/remotes/x/named")
    unlink = os.unlink

    def held(path, *args, **kw):
        if str(path).endswith(".promisor"):
            raise PermissionError("held")
        return unlink(path, *args, **kw)

    monkeypatch.setattr(os, "unlink", held)
    assert world.pass_() == "failed" and "note could not be removed" in world.row()["errors"][0] and not world.due()


def test_a_remote_that_gave_no_answer_keeps_its_promise_for_what_nothing_refers_to(world):
    """Offline for a moment is not "I do not have it": a task may name that commit tomorrow, and an explicit fetch would
    then bring nothing more."""
    idle = world.foreign("idle")
    world.filtered(idle)
    away = world.server.rename(world.server.with_name("away.git"))
    assert world.pass_() == "failed" and world.marked() and not world.due()
    away.rename(world.server)
    git(world.body, "update-ref", "refs/remotes/task/idle", idle)
    world.one_more_pack("the store lives on")
    assert world.due() and world.pass_() == "done" and not world.marked() and world.reads(idle, "idle")


def test_a_pass_that_cannot_succeed_ends_at_the_first_object_nobody_brings(world, tmp_path, asked):
    """Otherwise every pass would ask the update source for each file of a deleted fork, one by one."""
    fork = tmp_path / "fork.git"
    git(tmp_path, "clone", "-q", "--bare", str(world.server), str(fork))
    git(fork, "config", "uploadpack.allowFilter", "true")
    for name in ("one", "two", "three"):
        world.filtered(f"{commit_on(fork, name)}:refs/remotes/y/{name}", url=fork.as_uri())
    fork.rename(tmp_path / "gone.git")
    assert world.pass_() == "failed" and world.marked()
    assert asked == [("--filter=blob:none", fork.as_uri()), ("--no-filter", world.url)]
    assert world.row()["errors"][0].startswith("of 3 missing objects ")

    git(tmp_path, "clone", "-q", "--bare", str(tmp_path / "gone.git"), str(tmp_path / "mirror.git"))
    mirror, dead = (tmp_path / "mirror.git").as_uri(), (tmp_path / "dead.git").as_uri()
    here = git(world.server, "rev-parse", f"{world.foreign('here')}:new/here.txt").stdout.strip()
    there = [git(tmp_path / "gone.git", "rev-parse", f"{name}:new/{name}.txt").stdout.strip() for name in ("one", "two", "three")]
    asked.clear()
    remotes = [(address, "--no-filter") for address in (dead, world.url, mirror)]
    assert list(body_git_store._not_brought(world.body, [*there, here], remotes)) == []
    assert [address for _form, address in asked].count(dead) == 1, "no answer once is enough for one round"


def test_the_update_source_is_asked_although_the_promise_names_its_repository_another_way(world, tmp_path):
    """The SSH address a task fetched from may have no key here, while the app's own HTTPS one answers."""
    ssh, https = "git@github.com:razzant/ouroboros.git", "https://github.com/razzant/ouroboros.git"
    named = world.foreign("named")
    git(world.body, "config", f"url.{world.url}.insteadOf", ssh)
    world.filtered(f"{named}:refs/remotes/x/named", url=ssh)
    git(world.body, "config", f"url.{world.url}.insteadOf", https)
    git(world.body, "config", f"url.{(tmp_path / 'gone.git').as_uri()}.insteadOf", ssh)
    (world.body / ".git" / "ouroboros-managed.json").write_text(json.dumps(
        {"managed_repo_dir": str(world.body), "managed_remote_url": https}), encoding="utf-8")
    assert world.pass_() == "done" and not world.marked() and world.reads(named, "named")


def test_a_lost_commit_a_task_turns_to_during_the_pass_keeps_the_mark(world, monkeypatch):
    world.filtered(f"{world.foreign('named')}:refs/remotes/x/named")
    broken, walk = broken_commit(world, 1), body_git_store._missing

    def turned_to(repo, *, every):
        missing = walk(repo, every=every)
        if every and git(repo, "branch", "--list", "task").stdout == "":
            git(repo, "branch", "task", broken)
        return missing

    monkeypatch.setattr(body_git_store, "_missing", turned_to)
    assert world.pass_() == "failed" and world.marked() and "1" * 40 in world.row()["errors"][0]


def test_a_dead_fork_does_not_keep_the_mark_for_what_nothing_refers_to(world, tmp_path):
    """While the update source answers it is not the network: that commit is Git's to drop, and the mark would stay for good."""
    fork = tmp_path / "fork.git"
    git(tmp_path, "clone", "-q", "--bare", str(world.server), str(fork))
    git(fork, "config", "uploadpack.allowFilter", "true")
    world.filtered(commit_on(fork, "idle"), url=fork.as_uri())
    fork.rename(tmp_path / "gone.git")
    assert world.pass_() == "done" and not world.marked() and not world.due()


def test_each_of_two_remotes_brings_what_only_it_holds(world, tmp_path):
    """A server refuses a whole request over one object it lacks."""
    fork = tmp_path / "fork.git"
    git(tmp_path, "clone", "-q", "--bare", str(world.server), str(fork))
    for key in ("uploadpack.allowFilter", "uploadpack.allowAnySHA1InWant"):
        git(fork, "config", key, "true")
    here, there = world.foreign("here"), commit_on(fork, "there")
    world.filtered(f"{here}:refs/remotes/x/here")
    world.filtered(f"{there}:refs/remotes/y/there", url=fork.as_uri())
    assert world.pass_() == "done" and not world.marked()
    assert world.reads(here, "here") and world.reads(there, "there")


def test_a_filtered_fetch_under_way_keeps_its_promise(world):
    """Git writes the mark before the pack arrives; a pass in between would leave the fetching task without its files."""
    named = world.foreign("named")
    away = world.server.rename(world.server.with_name("away.git"))
    assert git(world.body, "fetch", "-q", "--filter=blob:none", world.url, named, check=False).returncode != 0
    assert world.marked() and not world.due(), "marked, and nothing has landed"
    away.rename(world.server)
    world.filtered(named)
    assert world.due() and world.pass_() == "done" and not world.marked() and world.reads(named, "named")


@pytest.mark.parametrize("moment", ["while a walk runs", "after its answer", "while the mark goes"])
def test_a_filtered_fetch_that_lands_during_the_pass_is_completed_too(world, tmp_path, monkeypatch, moment):
    """By this pass, also from an address it did not know, whether its last walk saw what landed or not. After that walk:
    by the next pass, which the late pack's note wakes, from the update source."""
    walking = moment != "while the mark goes"
    fork = tmp_path / "fork.git"
    git(tmp_path, "clone", "-q", "--bare", str(world.server), str(fork))
    for key in ("uploadpack.allowFilter", "uploadpack.allowAnySHA1InWant"):
        git(fork, "config", key, "true")
    first, late = world.foreign("first"), commit_on(fork if walking else world.server, "late")
    where = fork.as_uri() if walking else world.url
    world.filtered(f"{first}:refs/remotes/x/first")
    run, landed = body_git_store._git, []

    def at_that_moment(repo, *args, **kw):
        if landed or not (("rev-list" in args and kw.get("stdin")) if walking else "--unset-all" in args):  # the last walk
            return run(repo, *args, **kw)
        seen = run(repo, *args, **kw) if moment == "after its answer" else None
        landed.append(world.filtered(f"{late}:refs/remotes/x/late", url=where))
        return seen or run(repo, *args, **kw)

    monkeypatch.setattr(body_git_store, "_git", at_that_moment)
    assert world.pass_() == "done" and landed and not world.marked()
    assert world.reads(late, "late") is walking is not world.due()
    assert walking or world.pass_() == "done"
    assert world.reads(late, "late") and not world.due()


def test_a_mark_taken_off_by_hand_leaves_a_store_the_pass_completes(world, monkeypatch):
    """Every collection fails there on the first missing object, so the store would only grow. With no promising remote
    left the update source is asked: the official one, where the app's record names a former home or none."""
    monkeypatch.setattr(git_ops, "OFFICIAL_UPDATE_REMOTE_URL", world.url)
    (world.body / ".git" / "ouroboros-managed.json").write_text(json.dumps(
        {"managed_repo_dir": str(world.body), "managed_remote_url": "https://github.com/joi-lab/ouroboros"}), encoding="utf-8")
    named = world.foreign("named")
    world.filtered(f"{named}:refs/remotes/x/named")
    git(world.body, "config", "--local", "--remove-section", f"remote.{world.url}")
    for note in (world.body / ".git" / "objects" / "pack").glob("*.promisor"):
        gone(note)
    for n in range(body_git_store.PACKS + 1):
        world.one_more_pack(f"object {n}\n")
    refused = git(world.body, "-c", "gc.autoDetach=false", "gc", "--auto", "--quiet", check=False, env=OFFLINE)
    assert not world.marked() and "unable to read" in refused.stderr

    assert world.due() and world.pass_() == "done" and not world.marked() and not world.row()["errors"]
    assert world.reads(named, "named") and len(world.packs()) <= 2


@pytest.mark.parametrize("mark", [("remote.x.promisor", None), ("remote.x.partialclonefilter", "blob:none"),
                                  ("extensions.partialClone", "x"), ("core.partialCloneFilter", "blob:none")],
                         ids=["promisor", "filter", "extension", "old filter"])
def test_each_key_that_alone_makes_git_fetch_is_a_mark(world, mark):
    key, value = mark
    git(world.body, "config", "remote.x.url", world.url)
    if value is None:  # a key without a value, as a person may write it: true
        with (world.body / ".git" / "config").open("a", encoding="utf-8") as config:
            config.write('[remote "x"]\n\tpromisor\n')
    else:
        git(world.body, "config", key, value)
    named = world.foreign("named")  # brought without its file: what a mark leaves out, whichever key made it
    world.filtered(f"{named}:refs/remotes/x/named")
    git(world.body, "config", "--local", "--remove-section", f"remote.{world.url}")
    assert world.marked() and world.due() and world.pass_() == "done" and not world.marked() and not world.due()
    assert world.reads(named, "named") and git(world.body, "config", "remote.x.url").stdout.strip() == world.url


def test_loose_objects_crowd_a_store_too_and_a_kept_pack_does_not(world):
    folder, pack = world.body / ".git" / "objects" / "17", world.body / ".git" / "objects" / "pack"
    for n in range(body_git_store.PACKS + 1):
        world.one_more_pack(f"object {n}\n")
    for name in world.packs():
        (pack / name).with_suffix(".keep").touch()
    folder.mkdir(exist_ok=True)
    for entry in folder.iterdir():
        gone(entry)
    for n in range(body_git_store.LOOSE_IN_ONE_FOLDER):
        (folder / f"{n:038x}").touch()
    assert not world.due()
    (folder / ("f" * 38)).touch()
    assert world.due()


def test_a_crowded_store_is_collected_past_an_abandoned_maintenance_lock(world):
    (world.body / ".git" / "objects" / "maintenance.lock").touch()
    made = [world.one_more_pack(f"object {n}\n") for n in range(body_git_store.PACKS + 1)]
    git(world.body, "maintenance", "run", "--auto", "--quiet")  # Git's own upkeep: refused by the lock without a word
    assert len(world.packs()) > body_git_store.PACKS and world.due()

    assert world.pass_() == "done" and len(world.packs()) <= 2 and not world.due()
    git(world.body, "cat-file", "-e", made[0])  # young and referred to by nothing: Git keeps it for its two weeks
    assert git(world.body, "rev-parse", "HEAD").stdout == git(world.server, "rev-parse", "main").stdout


def test_an_abandoned_lock_on_one_ref_is_named_and_does_not_stop_the_collection(world):
    """A command killed inside a ref update leaves one. Git before 2.53 locks every ref with a reflog first and gives up."""
    git(world.body, "branch", "kept")
    lock = world.body / ".git" / "refs" / "heads" / "kept.lock"
    lock.touch()
    for n in range(body_git_store.PACKS + 1):
        world.one_more_pack(f"object {n}\n")
    assert world.pass_() == "done" and len(world.packs()) <= 2 and not world.due() and lock.exists()
    assert all("kept.lock" in said for said in world.row()["errors"])
    git(world.body, "rev-parse", "kept", "HEAD")


def test_a_store_is_collected_past_a_pack_whose_removal_was_killed(world):
    """``git multi-pack-index expire`` takes a pack's index first and writes its own list last."""
    others, pack = world.packs(), world.body / ".git" / "objects" / "pack"
    world.one_more_pack("goes")
    [goes] = world.packs() - others
    for n in range(body_git_store.PACKS):
        world.one_more_pack(f"object {n}\n")
    git(world.body, "multi-pack-index", "write")
    gone((pack / goes).with_suffix(".idx"))
    refused = git(world.body, "-c", "gc.autoDetach=false", "gc", "--auto", "--quiet", check=False)
    assert refused.returncode and len(world.packs()) > body_git_store.PACKS, "Git alone gives up here, in words of its version"

    assert world.pass_() == "done" and len(world.packs()) <= 3 and not world.due() and not world.row()["errors"]


def test_a_half_written_pack_goes_once_nobody_has_touched_it_for_an_hour(world, monkeypatch):
    """A command ended by its time limit or an update leaves it, up to the size of the store; Git keeps it for two weeks."""
    pack = world.body / ".git" / "objects" / "pack"
    old, new = pack / "tmp_pack_old", pack / "tmp_pack_new"
    for path in (old, new):
        path.write_bytes(b"half a pack")
    os.utime(new, (time.time() - 3500, time.time() - 3500))
    assert not world.due(), "someone may be writing them"
    os.utime(old, (time.time() - 3700, time.time() - 3700))
    assert world.due() and world.pass_() == "done" and not world.due() and new.exists() and not old.exists()

    run, last = body_git_store._git, pack / "tmp_pack_last"
    last.write_bytes(b"the pass an update ended was writing this")

    def an_hour_later(repo, *args, **kw):
        if "gc" in args:
            os.utime(last, (time.time() - 3700, time.time() - 3700))  # not two weeks: Git would take it itself
        return run(repo, *args, **kw)

    world.crowd()
    with monkeypatch.context() as meanwhile:
        meanwhile.setattr(body_git_store, "_git", an_hour_later)
        assert world.pass_() == "done" and not last.exists() and new.exists(), "a long pass takes it at its end"

    os.utime(new, (1700000000, 1700000000))
    monkeypatch.setattr(body_git_store, "_remove", lambda _path: False)
    assert world.due() and world.pass_() == "done" and new.exists() and not world.due(), "one that stays is not asked for again"


@pytest.fixture
def disk(monkeypatch):
    """The free bytes the job sees, in a list a test may change."""
    free = [0]
    monkeypatch.setattr(shutil, "disk_usage", lambda _path: shutil._ntuple_diskusage(1 << 50, 0, free[0]))
    return free


def test_without_room_for_the_new_packs_the_collection_waits_for_it(world, disk, monkeypatch):
    """Git would fill the disk and leave it full with the pack it was writing."""
    world.crowd()
    left, run, started = world.packs(), body_git_store._git, []
    monkeypatch.setattr(body_git_store, "_git", lambda repo, *args, **kw: started.append(args) or run(repo, *args, **kw))
    disk[0] = needs = body_git_store._writes(world.body)
    sizes = git(world.body, "cat-file", "--batch-all-objects", "--batch-check=%(objectsize:disk)").stdout.split()
    assert needs == sum(map(int, sizes)) + 40 * len(sizes) and started.clear() is None
    assert world.pass_() == "failed" and world.packs() == left and not world.due()
    assert world.row()["errors"][0].startswith("not collected: that writes about ")
    assert [args[0] for args in started] == ["cat-file"], "neither packed nor walked: a whole store lacks nothing"
    disk[0] = needs + 1
    assert world.due() and world.pass_() == "done" and len(world.packs()) <= 2 and not world.due()


def test_a_marked_store_is_completed_though_there_is_no_room_to_collect_it(world, disk):
    named = world.foreign("named")
    world.filtered(f"{named}:refs/remotes/x/named")
    world.crowd()
    assert world.pass_() == "failed" and len(world.packs()) > body_git_store.PACKS and not world.due()
    assert not world.marked() and world.reads(named, "named")
    disk[0] = 1 << 40
    assert world.due() and world.pass_() == "done" and len(world.packs()) <= 3


def test_the_file_a_collection_could_not_write_on_goes_at_once(world, monkeypatch):
    """Git names it as it gives up; the one a task's own command is writing at that moment stays."""
    pack, run = world.body / ".git" / "objects" / "pack", body_git_store._git
    ours, theirs = pack / "tmp_pack_0urs", pack / "tmp_pack_theirs"

    def filled(repo, *args, **kw):
        if "gc" not in args:
            return run(repo, *args, **kw)
        for path in (ours, theirs):
            path.write_bytes(b"half a pack")
        return 128, "", f"fatal: sha1 file '{ours.as_posix()}' write error. Out of diskspace\nfatal: failed to run repack"

    monkeypatch.setattr(body_git_store, "_git", filled)
    world.crowd()
    assert world.pass_() == "failed" and theirs.exists() and not ours.exists() and "diskspace" in world.row()["errors"][0]


def test_a_failed_collection_is_not_tried_again_for_what_it_left(world, monkeypatch):
    """Git can finish the pack and fail on its index: the pack goes an hour later, and what failed waits for its reason."""
    pack, run, tried = world.body / ".git" / "objects" / "pack", body_git_store._git, []
    left = pack / "tmp_pack_finished"

    def no_index(repo, *args, **kw):
        if "gc" not in args:
            return run(repo, *args, **kw)
        tried.append(left.write_bytes(b"a whole pack without an index"))
        return 128, "", "fatal: sha1 file 'tmp_idx_x' write error. Out of diskspace"

    monkeypatch.setattr(body_git_store, "_git", no_index)
    world.crowd()
    assert world.pass_() == "failed" and left.exists() and not world.due()
    os.utime(left, (time.time() - 3700, time.time() - 3700))
    assert world.due() and world.pass_() == "failed" and not left.exists() and not world.due()
    assert len(tried) == 1 and "diskspace" in world.row()["errors"][0], "what failed, and why, is still said"
    world.crowd("later")
    assert world.due() and world.pass_() == "failed" and len(tried) == 2


def test_loose_objects_alone_need_room_for_themselves_only(world, disk):
    """Git packs them into one more pack then and leaves the others where they are."""
    big = world.root / "big"
    big.write_bytes(os.urandom(4 << 20))
    name = git(world.body, "hash-object", "-w", str(big)).stdout.strip()
    git(world.body, "pack-objects", "-q", str(world.body / ".git" / "objects" / "pack" / "pack"), data=f"{name}\n")
    git(world.body, "prune-packed")
    world.crowd_loose()
    disk[0] = 1 << 20  # less than the store takes, more than its loose objects
    assert world.due() and world.pass_() == "done" and not world.row()["errors"] and not world.due()
    disk[0] = 1
    assert body_git_store._collect(world.body)[0] is False, "not even for those"


def test_what_came_with_the_repair_is_not_collected_without_room(world, disk):
    named = world.foreign("named")
    world.filtered(f"{named}:refs/remotes/x/named")
    while len(world.packs()) < body_git_store.PACKS:
        world.one_more_pack(f"object {len(world.packs())}\n")
    assert world.pass_() == "failed" and not world.marked() and world.reads(named, "named")
    assert len(world.packs()) > body_git_store.PACKS and world.row()["errors"][0].startswith("not collected: ")


def test_what_a_killed_repack_left_goes_and_a_running_ones_files_stay(world):
    ended = subprocess.Popen(["git", "--version"], stdout=subprocess.DEVNULL)
    ended.wait()
    pack = world.body / ".git" / "objects" / "pack"
    dead, live = ([pack / f".tmp-{pid}-pack-{'a' * 40}.{kind}" for kind in ("pack", "promisor")] for pid in (ended.pid, os.getpid()))
    for path in (*dead, *live):
        path.write_bytes(b"a whole copy")
    assert not world.due(), "a running repack's own note is no mark"
    world.filtered(world.foreign("named"))
    assert world.pass_() == "done" and not world.marked()
    assert not any(path.exists() for path in dead) and all(path.exists() for path in live)


def test_a_damaged_checkout_inside_another_repository_never_reaches_that_one(world):
    around = world.body.parent
    git(around, "init", "-q")
    git(around, "config", "remote.x.promisor", "true")
    world.filtered(world.foreign("named"))
    (world.body / ".git" / "HEAD").unlink()
    before = (around / ".git" / "config").read_bytes()
    assert world.due() and world.pass_() == "failed" and (around / ".git" / "config").read_bytes() == before
    assert len(world.row()["errors"]) == 2, "both halves of the pass say what stopped them"


def test_gits_words_are_kept_without_a_credential_in_an_address(world):
    said = body_git_store._git(world.body, "-C", "https://me:secret@host.invalid/x", "gc")[2]
    assert "https://***@host.invalid/x" in said and "secret" not in said


def test_a_failed_collection_is_not_repeated_at_every_look(world, monkeypatch):
    for n in range(body_git_store.PACKS + 1):
        world.one_more_pack(f"object {n}\n")
    run = body_git_store._git
    monkeypatch.setattr(body_git_store, "_git", lambda repo, *args, **kw: (
        (128, "", "fatal: no space") if "gc" in args else run(repo, *args, **kw)))
    assert world.pass_() == "failed" and "no space" in world.row()["errors"][0] and not world.due()
    for n in range(body_git_store.PACKS + 1):
        world.one_more_pack(f"later {n}\n")
    assert world.due()

    monkeypatch.setattr(body_git_store, "_missing", lambda repo, **_scope: (_ for _ in ()).throw(
        body_git_store.GitRefused("unreadable")))
    world.filtered(world.foreign("named"))
    assert world.pass_() == "failed" and world.row()["errors"][0] == "unreadable" and not world.due()


def test_packs_that_came_after_someone_elses_collection_count_from_none(world):
    maintenance_jobs.record(world.root, LANE, state="done", left={"packs": 2000, "loose": 0})
    for n in range(body_git_store.PACKS + 1):
        world.one_more_pack(f"object {n}\n")
    assert world.due()


def test_its_child_runs_the_git_the_server_chose_and_reaches_the_network_as_it_does(world, monkeypatch):
    """The maintenance child's environment is a short list; a bundled Git and a proxy are not on it."""
    given = {"OUROBOROS_GIT": "/app/git", "GIT_EXEC_PATH": "/app/core", "https_proxy": "http://proxy.invalid:1",
             "CURL_CA_BUNDLE": "/app/ca.pem", "LOCALAPPDATA": "C:/app",
             mint_marker(INSTALL_SCOPE_PREFIX): "1"}  # Panic finds a process of this installation by its marker
    for name, value in {**given, "GIT_DIR": "/elsewhere", "OPENAI_API_KEY": "key"}.items():
        monkeypatch.setenv(name, value)
    spawned = {}
    monkeypatch.setattr(maintenance, "spawn_maintenance_job", lambda *_args, args, extra_env=None, **_kw: (
        spawned.update({args[1]: extra_env}) or (_ for _ in ()).throw(OSError("not started"))))
    monkeypatch.setattr(maintenance, "due", lambda _root, *, lane, **_kw: [lane])
    for lane in (LANE, "trash"):
        unit = maintenance.MaintenanceChild(lane)
        assert unit.tick(world.root, world.body)
        unit._thread.join(10)

    def named(env):  # Windows finds a name whatever its case: its environment capitalizes one, a marker keeps its own spelling
        return {name.upper() if os.name == "nt" else name: value for name, value in env.items()}

    assert spawned["trash"] is None and named(given).items() <= named(spawned[LANE]).items()
    assert not {"GIT_DIR", "OPENAI_API_KEY"} & set(spawned[LANE])


def test_a_developers_own_clone_is_left_alone(world):
    world.filtered(world.foreign("named"))
    (world.body / ".git" / "ouroboros-managed.json").unlink()
    assert world.marked() and not world.due()
