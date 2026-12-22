"""The managed checkout's own Git store (``body_git_store``): whole again after a filtered fetch, and collected.

Real Git over a local ``file://`` server that serves filtered fetches and single objects, as GitHub does.
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
from typing import NamedTuple

import pytest

from ouroboros import body_git_store, maintenance, maintenance_jobs
from supervisor import git_ops

LANE = body_git_store.NAME
OFFLINE = {"GIT_NO_LAZY_FETCH": "1"}
WHO = {f"GIT_{role}_{field}": value for role in ("AUTHOR", "COMMITTER")
       for field, value in (("NAME", "t"), ("EMAIL", "t@example.invalid"))}


def git(cwd, *args, data=None, check=True, env=None):
    done = subprocess.run(["git", *args], cwd=cwd, input=data, capture_output=True, text=True, encoding="utf-8",
                          env={**os.environ, **WHO, **(env or {})})
    assert not check or done.returncode == 0, (args, done.stderr)
    return done


class World(NamedTuple):
    root: pathlib.Path
    body: pathlib.Path
    server: pathlib.Path
    url: str

    def foreign(self, name: str) -> str:
        """A commit only the server holds, on top of its ``main``: one new file ``<name>.txt``."""
        text = f"{name}\n"
        git(self.server, "fast-import", "--quiet", data=(
            f"commit refs/heads/{name}\ncommitter t <t@example.invalid> 1700000000 +0000\ndata 1\nx\n"
            f"from refs/heads/main^0\nM 100644 inline {name}.txt\ndata {len(text)}\n{text}\n"))
        return git(self.server, "rev-parse", name).stdout.strip()

    def packs(self) -> set:
        return {path.name for path in (self.body / ".git" / "objects" / "pack").glob("*.pack")}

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
    (body / ".git" / "ouroboros-managed.json").write_text(json.dumps(
        {"managed_repo_dir": str(body), "managed_remote_url": server.as_uri()}), encoding="utf-8")
    (root / "state").mkdir(parents=True)
    monkeypatch.setattr(git_ops, "REPO_DIR", body)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    return World(root, body, server, server.as_uri())


def test_after_a_filtered_fetch_an_unknown_commit_is_again_a_local_no(world, tmp_path):
    named, copied = world.foreign("named"), world.foreign("copied")
    git(world.body, "fetch", "-q", "--no-tags", "--filter=blob:none", world.url, f"{named}:refs/remotes/x/named", copied)
    git(world.body, "worktree", "add", "-q", "--detach", "--no-checkout", str(tmp_path / "copy"), copied)
    before = world.packs()
    git(world.body, "cat-file", "-e", world.foreign("early"))  # the harm: the look-up downloads what it asks about
    assert world.marked() and world.packs() - before and world.due()

    assert world.pass_() == "done" and not world.marked() and not world.due()
    for commit, name in ((named, "named"), (copied, "copied")):  # a ref's and a linked copy's own objects were brought
        assert git(world.body, "show", f"{commit}:{name}.txt", env=OFFLINE).stdout == f"{name}\n"
    before = world.packs()
    assert git(world.body, "cat-file", "-e", world.foreign("later"), check=False).returncode != 0
    assert world.packs() == before
    git(world.body, "gc", "-q")  # what removing the mark alone breaks
    pack = world.body / ".git" / "objects" / "pack"
    assert len([name for name in world.packs() if not (pack / name).with_suffix(".mtimes").exists()]) == 1, (
        "one pack of what is in use, beside the young objects nothing refers to; no second one kept for a promise")


def test_an_object_nobody_can_bring_keeps_the_mark_and_waits_for_new_packs(world):
    named = world.foreign("named")
    git(world.body, "fetch", "-q", "--no-tags", "--filter=blob:none", world.url, f"{named}:refs/remotes/x/named")
    away = world.server.rename(world.server.with_name("away.git"))

    assert world.pass_() == "failed" and world.marked()
    assert world.row()["errors"][0].startswith("1 objects in use are missing") and not world.due()
    assert world.url not in json.dumps(world.row())  # a remote's address may carry a credential
    git(world.body, "gc", "-q")  # still collectable: the mark tells Git what may be missing

    away.rename(world.server)
    git(world.body, "cat-file", "-e", world.foreign("early"))
    assert world.due() and world.pass_() == "done" and not world.marked() and not world.row()["errors"]


def test_a_store_left_incomplete_without_a_mark_is_completed_when_git_refuses_it(world):
    """The mark taken off by hand (or a filtered fetch that landed after the walk): every collection fails on the first
    missing object, so the store would only grow."""
    named = world.foreign("named")
    git(world.body, "fetch", "-q", "--no-tags", "--filter=blob:none", world.url, f"{named}:refs/remotes/x/named")
    git(world.body, "config", "--local", "--remove-section", f"remote.{world.url}")
    for n in range(body_git_store.PACKS + 1):
        world.one_more_pack(f"object {n}\n")
    assert not world.marked() and git(world.body, "gc", "--auto", "--quiet", "--no-detach", check=False).returncode != 0

    assert world.due() and world.pass_() == "done" and not world.marked() and not world.row()["errors"]
    assert git(world.body, "show", f"{named}:named.txt", env=OFFLINE).stdout == "named\n" and len(world.packs()) <= 2


def test_a_crowded_store_is_collected_past_an_abandoned_maintenance_lock(world):
    (world.body / ".git" / "objects" / "maintenance.lock").touch()
    made = [world.one_more_pack(f"object {n}\n") for n in range(body_git_store.PACKS + 1)]
    git(world.body, "maintenance", "run", "--auto", "--quiet")  # Git's own upkeep: refused by the lock without a word
    assert len(world.packs()) > body_git_store.PACKS and world.due()

    assert world.pass_() == "done" and len(world.packs()) <= 2 and not world.due()
    git(world.body, "cat-file", "-e", made[0])  # young and referred to by nothing: Git keeps it for its two weeks
    assert git(world.body, "rev-parse", "HEAD").stdout == git(world.server, "rev-parse", "main").stdout


def test_what_a_killed_repack_left_goes_and_a_running_ones_files_stay(world):
    ended = subprocess.Popen(["git", "--version"], stdout=subprocess.DEVNULL)
    ended.wait()
    pack = world.body / ".git" / "objects" / "pack"
    dead, live = pack / f".tmp-{ended.pid}-pack-{'a' * 40}.pack", pack / f".tmp-{os.getpid()}-pack-{'b' * 40}.pack"
    for path in (dead, live):
        path.write_bytes(b"a whole copy")
    for n in range(body_git_store.PACKS + 1):
        world.one_more_pack(f"object {n}\n")
    assert world.pass_() == "done" and not dead.exists() and live.exists()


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

    monkeypatch.setattr(body_git_store, "_missing", lambda repo: (_ for _ in ()).throw(body_git_store.GitRefused("unreadable")))
    git(world.body, "config", "remote.x.promisor", "true")
    assert world.pass_() == "failed" and world.row()["errors"] == ["unreadable"] and not world.due()


def test_packs_that_came_after_someone_elses_collection_count_from_none(world):
    maintenance_jobs.record(world.root, LANE, state="done", left={"packs": 2000, "loose": 0})
    for n in range(body_git_store.PACKS + 1):
        world.one_more_pack(f"object {n}\n")
    assert world.due()


def test_its_child_runs_the_git_the_server_chose_and_reaches_the_network_as_it_does(world, monkeypatch):
    """The maintenance child's environment is a short list; a bundled Git and a proxy are not on it."""
    given = {"OUROBOROS_GIT": "/app/git", "GIT_EXEC_PATH": "/app/core", "https_proxy": "http://proxy.invalid:1"}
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
    assert spawned["trash"] is None and given.items() <= spawned[LANE].items()
    assert not {"GIT_DIR", "OPENAI_API_KEY"} & set(spawned[LANE])


def test_a_developers_own_clone_is_left_alone(world):
    named = world.foreign("named")
    git(world.body, "fetch", "-q", "--no-tags", "--filter=blob:none", world.url, named)
    (world.body / ".git" / "ouroboros-managed.json").unlink()
    assert world.marked() and not world.due()
