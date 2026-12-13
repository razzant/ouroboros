"""A managed Check/preflight fetch reads the selected feed, the development line and the release tags (real Git, synthetic repositories).

One listing of the remote's names precedes the one fetch, so a ``v*`` tag that is no version brings no history,
and both share one time ceiling.

The remote carries many branches and tags a Development or Stable owner never reads; the fetch must not file them
under ``refs/tags``, must keep Stable's semver authority and the tags Restore, the evolution history and
``git describe`` read offline, and must never replace or remove a user's own ref. Consumers traced:
``resolve_managed_update_target`` (managed tag namespace), ``list_versions`` and
``agent_startup_checks.check_version_sync`` (``refs/tags``), ``evolution_history.list_versions`` (``refs/tags``),
``rescue``'s upstream read, and ``reference_books.contribution_base`` plus the detached-HEAD repair (the cached
development line).

The copy into ``refs/tags`` is one ``create`` batch, so it costs one local process whatever the number of new
releases, a name the owner takes between the listing and the write is kept, never replaced, and a refused
batch whose re-listing offers the same names is returned, not re-asked. An owner's tag also takes a release
name from under it (``v1.0.0/notes``) or in another case, without costing the other releases their copy. The
check's own list of official releases reads the fetched mirror, not the network; unread is ``None``, not empty.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from ouroboros import evolution_history, reference_books
from supervisor import git_ops, update_source
from supervisor.update_source import MANAGED_TAG_NAMESPACE as NS

ENV = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
       "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
USER_TAGS = {"refs/tags/v9.9.9-user", "refs/tags/v1.1.0", "refs/tags/v1.1.0-mine"}
STRAY_TAGS = {f"v7.{n}.0-stray" for n in range(40)}


class _Clock:
    """A controlled monotonic counter: a test advances it explicitly, never by real elapsed time."""

    def __init__(self, start: float = 1000.0):
        self.now = start

    def monotonic(self) -> float:
        return self.now

    def advance(self, dt: float) -> None:
        self.now += dt


def _listing_raw(managed, present):
    """One ``for-each-ref`` read: managed-namespace tags and the names ``refs/tags`` already holds."""
    return "\n".join([f"{NS}/{name} {'a' * 40}" for name in managed]
                     + [f"refs/tags/{name} {'b' * 40}" for name in present])


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True, env=ENV).stdout.strip()


def commit(repo, name):
    git(repo, "commit", "-q", "--allow-empty", "-m", name)
    return git(repo, "rev-parse", "HEAD")


def refs(repo, *patterns):
    return set(git(repo, "for-each-ref", "--format=%(refname)", *patterns).splitlines())


def held(repo, oids):
    """Those of ``oids`` that ``cat-file`` can see in this repository."""
    res = subprocess.run(["git", "-C", str(repo), "cat-file", "--batch-check=%(objectname)"], check=True, env=ENV,
                         input="".join(f"{oid}\n" for oid in oids), capture_output=True, text=True)
    return {line for line in res.stdout.splitlines() if not line.endswith(" missing")}


def stray_commits(remote):
    commits = set(git(remote, "for-each-ref", "--format=%(objectname)", "refs/tags/v7.*").splitlines())
    assert len(commits) == len(STRAY_TAGS)
    return commits


def watch_git(monkeypatch):
    """Every Git process the bounded runner starts from here on, with its keywords; the processes still run."""
    calls = []
    real = git_ops._run_git_process_bounded

    def watched(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return real(cmd, **kwargs)

    monkeypatch.setattr(git_ops, "_run_git_process_bounded", watched)
    return calls


def network(calls):
    return [arg for cmd, _kwargs in calls if "-h" not in cmd for arg in cmd if arg in ("ls-remote", "fetch")]


def capture_in(repo):
    def capture(args):
        res = subprocess.run(args, cwd=str(repo), capture_output=True, text=True, env=ENV)
        return res.returncode, res.stdout.strip(), res.stderr.strip()

    return capture


@pytest.fixture(scope="module")
def world_template(tmp_path_factory):
    """The synthetic shape, built once per module: a remote with the three feed branches (main and the QA branch
    diverged), 40 stray branches each carrying its own commit and tag, plain releases (v1.0.0 is annotated and 35
    commits behind main's tip, v1.1.0 lightweight), a pre-release, ``vendor-note`` (matches ``v*``), a non-version
    tag and tags on main's tip; and a local checkout with a user tag, branch, a conflicting annotated ``v1.1.0`` of
    its own, a stale remote-tracking ref and a stale tag in the managed namespace.

    Rebuilding this per test cost about eighty Git processes a case; every test works on its own copy instead.
    """
    root = tmp_path_factory.mktemp("managed-world")
    remote, local = root / "remote", root / "local"
    git(root, "init", "-q", "-b", "main", str(remote))
    commit(remote, "c1")
    git(remote, "tag", "-a", "v1.0.0", "-m", "release 1.0.0")
    for n in range(35):
        commit(remote, f"main-{n}")
    git(remote, "tag", "v1.1.0")
    git(remote, "branch", "ouroboros-stable", "v1.0.0")
    git(remote, "branch", "ouroboros")
    git(remote, "tag", "v1.2.0")
    git(remote, "tag", "vendor-note")
    git(remote, "tag", "v1.3.0-alpha.1")
    git(remote, "tag", "candidate-1")
    git(remote, "checkout", "-q", "ouroboros")
    commit(remote, "dev-1")
    git(remote, "checkout", "-q", "main")
    for n in range(40):
        git(remote, "checkout", "-q", "-b", f"stray-{n}", "main")
        commit(remote, f"stray-{n}")
        git(remote, "tag", f"v7.{n}.0-stray")
    git(remote, "checkout", "-q", "main")
    git(root, "init", "-q", "-b", "ouroboros", str(local))
    commit(local, "local-1")
    git(local, "tag", "-a", "v1.1.0", "-m", "my own 1.1.0")
    git(local, "tag", "v9.9.9-user")
    git(local, "tag", "v1.1.0-mine")
    git(local, "branch", "user-work")
    git(local, "remote", "add", "managed", str(remote))
    git(local, "update-ref", "refs/remotes/managed/stray-0", git(local, "rev-parse", "HEAD"))
    git(local, "update-ref", f"{NS}/v8.8.8", "HEAD")
    return remote, local


@pytest.fixture()
def world(world_template, tmp_path, monkeypatch):
    """A private copy of the template: a test may rewrite its remote and its checkout freely."""
    remote, local = tmp_path / "remote", tmp_path / "local"
    for source, target in zip(world_template, (remote, local)):
        shutil.copytree(source, target)
    git(local, "remote", "set-url", "managed", remote.as_uri())
    monkeypatch.setattr(git_ops, "REPO_DIR", local)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    return remote, local


def fetch(channel):
    rc, _out, err = update_source.git_fetch_bounded("managed", update_channel=channel)
    assert rc == 0, err


def user_refs(local):
    names = ("refs/heads/ouroboros", "refs/heads/user-work", *sorted(USER_TAGS))
    return {ref: git(local, "rev-parse", ref) for ref in names}


def resolve(repo):
    return update_source.resolve_managed_update_target("managed", "main", "managed/main", update_channel="stable",
                                                       capture=capture_in(repo))


_FETCH_USAGE = "usage: git fetch [<options>] [<repository> [<refspec>...]]\n"


@pytest.mark.parametrize("option_lines,wants_atomic,wants_stdin", [
    ("    --tags            extraer todas las etiquetas\n", False, False),  # 2.25.1
    ("    --stdin           accept refspecs from stdin\n", False, True),    # 2.30.2
    ("    --[no-]atomic     update atomically\n    --[no-]stdin      read refspecs\n", True, True),
], ids=["argv", "stdin", "atomic-stdin"])
def test_atomic_and_stdin_are_each_asked_for_only_when_the_selected_git_knows_them(
    world, monkeypatch, option_lines, wants_atomic, wants_stdin,
):
    """Recorded option shapes drive the real fetch with the same exact names and byte-safe output."""
    _remote, local = world
    before = user_refs(local)
    real = git_ops._run_git_process_bounded

    def with_usage(cmd, **kw):
        if cmd[1:] == ["fetch", "-h"]:
            return 129, (_FETCH_USAGE + option_lines).encode(), b""
        return real(cmd, **kw)

    monkeypatch.setattr(git_ops, "_run_git_process_bounded", with_usage)
    calls = watch_git(monkeypatch)
    fetch("development")
    [(argv, kwargs)] = [(cmd, kw) for cmd, kw in calls if "fetch" in cmd and "-h" not in cmd]
    assert ("--atomic" in argv) == wants_atomic
    assert ("--stdin" in argv) == wants_stdin
    assert not kwargs["text"] and ("input_data" in kwargs) == wants_stdin
    specs = (kwargs["input_data"].decode().splitlines() if wants_stdin else argv[argv.index("managed") + 1:])
    versions = ("v1.0.0", "v1.1.0", "v1.2.0", "v1.3.0-alpha.1")
    assert specs == ["+refs/heads/ouroboros:refs/remotes/managed/ouroboros",
                     *(f"+refs/tags/{name}:{NS}/{name}" for name in versions)]
    assert refs(local, NS) == {f"{NS}/{name}" for name in versions}
    assert refs(local, "refs/remotes/managed") == {"refs/remotes/managed/ouroboros", "refs/remotes/managed/stray-0"}
    assert user_refs(local) == before


def test_the_option_probe_is_one_step_of_the_shared_ceiling_not_a_free_look(world, monkeypatch):
    """Constrain the actual runner. A failed probe neither fetches nor poisons the next Check."""
    clock = _Clock()
    monkeypatch.setattr(update_source, "time", clock)
    _remote, local = world
    before = refs(local)
    answers = iter([(124, b"", b"probe timed out"), (128, b"", b"probe refused"), (129, b"", b"bad usage"),
                    (129, (_FETCH_USAGE + "    --stdin\n").encode(), b"")])
    real = git_ops._run_git_process_bounded

    def bounded(cmd, *, timeout, **kw):
        if "ls-remote" in cmd:
            clock.advance(0.125)
            return 0, b"", b""
        if cmd[1:] == ["fetch", "-h"]:
            assert timeout == pytest.approx(0.875)
            clock.advance(0.625)
            return next(answers)
        if "fetch" in cmd:
            assert timeout == pytest.approx(0.25) and "--stdin" in cmd
            return 0, b"", b""
        return real(cmd, timeout=timeout, **kw)

    monkeypatch.setattr(git_ops, "_run_git_process_bounded", bounded)
    calls = watch_git(monkeypatch)
    for rc, reason in [(124, "probe timed out"), (128, "probe refused"), (129, "bad usage")]:
        calls.clear()
        assert update_source.git_fetch_bounded("managed", update_channel="development", timeout=1.0) == (rc, "", reason)
        assert network(calls) == ["ls-remote"] and refs(local) == before
    calls.clear()
    assert update_source.git_fetch_bounded("managed", update_channel="development", timeout=1.0)[0] == 0
    assert network(calls) == ["ls-remote", "fetch"]


@pytest.mark.parametrize("channel,expected", [("development", {"ouroboros"}), ("qa", {"ouroboros-stable", "ouroboros"}),
                                              ("stable", {"main", "ouroboros-stable", "ouroboros"})])
def test_only_the_feed_and_the_development_line_are_filed(world, channel, expected):
    """QA and Stable carry the development line along (contribution base, detached-HEAD repair)."""
    _remote, local = world
    before = user_refs(local)
    fetch(channel)
    assert refs(local, "refs/remotes/managed") == {f"refs/remotes/managed/{name}" for name in expected | {"stray-0"}}
    assert user_refs(local) == before, "a user's own branch and tags, a conflicting local release tag included, are never touched"


def test_git_tag_following_is_off_and_the_managed_namespace_mirrors_official_release_tags(world):
    """Git's tag following is off: no tag of the fetched history lands under ``refs/tags`` on its own, version or not,
    and a side branch's stray tag brings no stray branch. Only the managed index loses stale releases;
    non-release names an earlier fetch filed there are ignored, not rewritten."""
    _remote, local = world
    earlier = git(local, "rev-parse", "HEAD")
    git(local, "update-ref", f"{NS}/vendor-note", earlier)
    fetch("development")
    assert refs(local, "refs/tags") == USER_TAGS | {"refs/tags/v1.0.0", "refs/tags/v1.2.0", "refs/tags/v1.3.0-alpha.1"}, (
        "only version tags are copied there; vendor-note, candidate-1 and the strays never are")
    assert refs(local, NS) == {f"{NS}/{name}" for name in
                               ("v1.0.0", "v1.1.0", "v1.2.0", "v1.3.0-alpha.1", "vendor-note")}
    assert git(local, "rev-parse", f"{NS}/vendor-note") == earlier
    assert "refs/remotes/managed/stray-1" not in refs(local) and "refs/remotes/managed/stray-0" in refs(local)


@pytest.mark.parametrize("channel,kept", [("stable", {"main", "ouroboros-stable"}), ("qa", {"ouroboros-stable"})])
def test_a_mirror_with_only_its_channels_branches_still_checks_and_loses_no_cached_ref(world, channel, kept):
    """The development line is no new prerequisite: a mirror that dropped it answers for its feed. The fetch without
    it prunes no branch ref: the cached development ref and a stray remote-tracking ref of an earlier fetch stay."""
    remote, local = world
    fetch("development")
    git(remote, "checkout", "-q", "--detach")
    for name in {"main", "ouroboros-stable", "ouroboros", "stray-0"} - kept:
        git(remote, "branch", "-q", "-D", name)
    cached = git(local, "rev-parse", "managed/ouroboros")
    fetch(channel)
    assert refs(local, "refs/remotes/managed") == {f"refs/remotes/managed/{name}" for name in kept | {"ouroboros", "stray-0"}}
    assert git(local, "rev-parse", "managed/ouroboros") == cached


def test_a_mirror_missing_its_own_feed_branch_still_fails(world):
    remote, _local = world
    git(remote, "branch", "-q", "-D", "ouroboros")
    rc, _out, err = update_source.git_fetch_bounded("managed", update_channel="development")
    assert rc != 0 and "ouroboros" in err


def test_off_development_the_cached_line_still_serves_contribution_and_detached_repair(world, monkeypatch):
    _remote, local = world
    fetch("stable")
    monkeypatch.setattr(reference_books, "_official_fetch_url", lambda _url: True)
    monkeypatch.setattr(git_ops, "_detached_repair_blocked", lambda: False)
    git(local, "checkout", "-q", "--detach", "managed/main")
    git(local, "branch", "-q", "-D", "ouroboros")
    assert reference_books.contribution_base(local) == ("refs/remotes/managed/ouroboros",
                                                        git(local, "rev-parse", "managed/main"))
    git_ops._repair_detached_head_branch()
    assert git(local, "symbolic-ref", "HEAD") == "refs/heads/ouroboros"


@pytest.mark.parametrize("channel,line", [("development", True), ("qa", True), ("stable", True),
                                          ("qa", False), ("stable", False)])
def test_offline_release_tags_reach_restore_the_evolution_history_and_describe(world, tmp_path, monkeypatch,
                                                                              channel, line):
    """``refs/tags`` gets each official version tag, annotated or lightweight as it is, only where the name is free,
    on every channel and from a mirror without the development line; either way the network is one listing and one
    fetch, and no stray tag's commit arrives. With the source then unreachable, v1.0.0 (35
    commits behind main's tip, past ``list_commits``'s 30) is still a tag Restore and the evolution history find,
    and ``git describe`` names the channel tip's nearest version tag."""
    remote, local = world
    if not line:
        git(remote, "branch", "-q", "-D", "ouroboros")
    old, new = git(remote, "rev-parse", "v1.0.0^{commit}"), git(remote, "rev-parse", "main")
    annotated = git(remote, "rev-parse", "v1.0.0^{tag}")
    strays = stray_commits(remote)
    before = user_refs(local)
    calls = watch_git(monkeypatch)
    fetch(channel)
    assert network(calls) == ["ls-remote", "fetch"]
    assert held(local, strays) == set()
    remote.rename(tmp_path / "unreachable")
    assert refs(local, "refs/tags") == USER_TAGS | {"refs/tags/v1.0.0", "refs/tags/v1.2.0", "refs/tags/v1.3.0-alpha.1"}
    assert git(local, "cat-file", "-t", "refs/tags/v1.0.0") == "tag", "an annotated tag keeps its own object"
    assert git(local, "rev-parse", "refs/tags/v1.0.0^{tag}") == annotated
    assert git(local, "cat-file", "-t", "refs/tags/v1.2.0") == "commit", "a lightweight tag names its commit"
    assert user_refs(local) == before, "the owner's annotated v1.1.0 stays theirs; the official one lives in the namespace"
    assert git(local, "rev-parse", f"{NS}/v1.1.0^{{commit}}") == new
    tip, nearest = {"development": ("managed/ouroboros", {"v1.2.0", "v1.3.0-alpha.1"}),
                    "qa": ("managed/ouroboros-stable", {"v1.0.0"}),
                    "stable": ("managed/main", {"v1.2.0", "v1.3.0-alpha.1"})}[channel]
    assert git(local, "describe", "--tags", "--abbrev=0", tip) in nearest
    assert [row["sha"] for row in git_ops.list_versions(max_count=50) if row["tag"] == "v1.0.0"] == [old]
    versions = {row["tag"]: row["commit"] for row in evolution_history.list_versions(str(local))[1]}
    assert (versions["v1.0.0"], versions["v1.2.0"]) == (old, new)
    second = update_source.file_official_release_tags()
    assert (second.created, second.error) == (0, ""), "a second pass creates nothing and is no refusal"


@pytest.mark.parametrize("owner_tag,packed", [("v1.0.0/notes", False), ("v1.0.0/notes", True),
                                              ("V1.0.0", False), ("V1.0.0", True)])
def test_an_owner_tag_under_or_in_another_case_of_a_release_name_costs_only_that_name(world, owner_tag, packed):
    """Each of these made Git refuse the whole ``create`` batch, so no release at all reached ``refs/tags``; a
    packed ``V1.0.0`` on a case-insensitive disk instead let ``v1.0.0`` be written and then answer for the owner's
    tag. The name stays the owner's on every disk, and the other releases are filed in the same pass."""
    _remote, local = world
    git(local, "tag", owner_tag)
    if packed:
        git(local, "pack-refs", "--all")
    mine = git(local, "rev-parse", f"refs/tags/{owner_tag}")
    fetch("development")
    assert refs(local, "refs/tags") == USER_TAGS | {
        f"refs/tags/{owner_tag}", "refs/tags/v1.2.0", "refs/tags/v1.3.0-alpha.1"}
    assert git(local, "rev-parse", f"refs/tags/{owner_tag}") == mine
    assert f"{NS}/v1.0.0" in refs(local, NS), "the official release stays Stable's to rank"
    again = update_source.file_official_release_tags()
    assert (again.created, again.error) == (0, ""), "a name the owner holds is no refusal"


def test_the_release_list_reads_the_fetched_mirror_and_never_the_network(world, monkeypatch):
    """The check has just fetched the namespace, so listing it costs no second network wait. Only version tags are
    releases there, newest first, each with its ref's own object; the owner's ``refs/tags`` are not listed, and a
    revoked release leaves the list with the next fetch."""
    remote, local = world
    git(remote, "tag", "v1.4.0")
    fetch("development")
    git(remote, "tag", "-d", "v1.4.0")
    expected = [{"tag": name, "sha": git(remote, "rev-parse", f"refs/tags/{name}"), "source": "official"}
                for name in ("v1.3.0-alpha.1", "v1.2.0", "v1.1.0", "v1.0.0")]

    def no_network(*_args, **_kwargs):
        pytest.fail("the release list asked the network")

    with monkeypatch.context() as offline:
        offline.setattr(update_source, "_git_network_bounded", no_network)
        offline.setattr(git_ops, "_git_network_bounded", no_network)
        listed = git_ops.list_official_update_tags()
        assert [row["tag"] for row in listed] == ["v1.4.0", *(row["tag"] for row in expected)]
        assert listed[1:] == expected
        assert git_ops.list_official_update_tags(max_count=2) == listed[:2]
    fetch("development")
    assert git_ops.list_official_update_tags() == expected
    real = update_source.capture_ref_output
    with monkeypatch.context() as broken:
        broken.setattr(update_source, "capture_ref_output", lambda cmd, **kwargs: (
            (128, "", "fatal: unable to read refs") if "for-each-ref" in cmd else real(cmd, **kwargs)))
        assert git_ops.list_official_update_tags() is None, "an unread list is not an empty one"
    for ref in refs(local, NS):
        git(local, "update-ref", "-d", ref)
    assert git_ops.list_official_update_tags() == []
    git(local, "remote", "remove", "managed")
    assert git_ops.list_official_update_tags() is None


@pytest.mark.parametrize("channel", ["development", "qa", "stable"])
def test_only_the_feed_and_the_releases_bring_objects(world, monkeypatch, channel):
    """Object-level scope of the fetch, not a ref count. Never transferred: a side branch's commit and file, and the
    history only a tag that is no release names, whether the name starts with ``v`` or not, lightweight or annotated.
    The exact names ride stdin as LF bytes, so their number never reaches the command line. The plain ``v*``
    fetch at the end is the control: it does bring the extra history."""
    remote, local = world
    unwanted, annotated_tag = stray_commits(remote), ""
    for branch, tag, annotated in (("untagged-side", "", False), ("tagged-side", "candidate-side", False),
                                   ("v-side", "v7.99.0-side", False), ("v-note", "vendor-annotated", True)):
        git(remote, "checkout", "-q", "-b", branch, "main")
        (remote / f"{branch}.txt").write_text(f"only on {branch}\n", encoding="utf-8")
        git(remote, "add", f"{branch}.txt")
        git(remote, "commit", "-q", "-m", branch)
        unwanted |= {git(remote, "rev-parse", "HEAD"), git(remote, "rev-parse", f"HEAD:{branch}.txt")}
        if tag:
            git(remote, "tag", *(["-a", "-m", tag] if annotated else []), tag)
            if annotated:
                annotated_tag = git(remote, "rev-parse", f"refs/tags/{tag}")
                unwanted.add(annotated_tag)
            git(remote, "checkout", "-q", "main")
            git(remote, "branch", "-q", "-D", branch)
    git(remote, "checkout", "-q", "main")
    release = {git(remote, "rev-parse", "v1.0.0^{tag}"), git(remote, "rev-parse", "v1.0.0^{commit}")}

    calls = watch_git(monkeypatch)
    fetch(channel)
    assert held(local, release) == release
    assert held(local, unwanted) == set()
    [(argv, kwargs)] = [(cmd, kw) for cmd, kw in calls if "fetch" in cmd and "-h" not in cmd]
    specs = kwargs["input_data"]
    assert "--stdin" in argv and not any("refs/" in arg for arg in argv)
    tags = [row for row in specs.splitlines() if not row.startswith(b"+refs/heads/")]
    assert tags == [f"+refs/tags/{name}:{NS}/{name}".encode()
                    for name in ("v1.0.0", "v1.1.0", "v1.2.0", "v1.3.0-alpha.1")]
    assert b"\r" not in specs

    git(local, "fetch", "-q", "--no-tags", "--refmap=", "managed", f"+refs/tags/v*:{NS}/v*")
    assert annotated_tag in held(local, unwanted), "the control sees what the exclusions kept out"


@pytest.mark.skipif(os.name == "nt", reason="the fixture writes raw bytes into packed-refs")
def test_a_tag_name_that_is_not_utf8_is_excluded_and_fails_no_check(world):
    """A remote's non-text name is neither selected nor sent back."""
    remote, local = world
    stray = git(remote, "rev-parse", "stray-3")
    git(remote, "tag", "-d", "v7.3.0-stray")
    git(remote, "branch", "-q", "-D", "stray-3")
    git(remote, "pack-refs", "--all")
    packed = remote / ".git" / "packed-refs"
    rows = [row for row in packed.read_bytes().split(b"\n") if row and not row.startswith(b"#")]
    packed.write_bytes(b"\n".join([*rows, stray.encode() + b" refs/tags/v7-\xff"]) + b"\n")
    fetch("stable")
    assert held(local, {stray}) == set()
    assert f"{NS}/v1.0.0" in refs(local, NS)


@pytest.mark.skipif(os.name == "nt", reason="the fixture writes raw bytes into packed-refs")
def test_non_utf8_owner_tag_survives_check_and_does_not_hide_release_readbacks(world):
    remote, local = world
    mine = git(local, "rev-parse", "HEAD").encode()
    owner_row = mine + b" refs/tags/v-user-\xff"
    legacy_row = mine + f" {NS}/v7-".encode() + b"\xfe"
    packed = local / ".git" / "packed-refs"
    packed.write_bytes(legacy_row + b"\n" + owner_row + b"\n")
    # An older checkout may carry one such name before any new fetching check.
    assert git_ops.list_official_update_tags() == [{"tag": "v8.8.8", "sha": mine.decode(), "source": "official"}]
    fetch("stable")
    assert owner_row in packed.read_bytes().splitlines()
    assert legacy_row in packed.read_bytes().splitlines()
    assert git_ops._resolve_managed_update_target("managed", "main", "managed/main", "stable")[0] == f"{NS}/v1.0.0"
    official = git_ops.list_official_update_tags()
    assert official and official[-1]["tag"] == "v1.0.0"
    assert "v1.0.0" in json.dumps(official, ensure_ascii=False)
    restored = json.loads(json.dumps(git_ops.list_versions(), ensure_ascii=False).encode())
    assert any(row["tag"] == r"v-user-\udcff" and row["sha"].encode() == mine for row in restored)
    assert any(row["tag"] == "v1.0.0" for row in restored)
    versions = {row["tag"]: row["commit"] for row in evolution_history.list_versions(str(local))[1]}
    assert versions["v1.0.0"] == git(remote, "rev-parse", "v1.0.0^{commit}")


@pytest.mark.parametrize("removed", [False, True])
def test_changes_between_advertisement_and_fetch(world, monkeypatch, removed):
    remote, local = world
    git(remote, "branch", "late-side", "stray-4")
    git(remote, "tag", "v1.4.0", "main")
    git(remote, "branch", "-f", "ouroboros-stable", "main")
    fetch("stable")
    before = refs(local)
    late_commit = git(remote, "rev-parse", "late-side")
    real = update_source._git_network_bounded
    calls = []

    def change_after_listing(args, **kwargs):
        calls.append(args[0])
        result = real(args, **kwargs)
        if args[0] == "ls-remote":
            git(remote, "tag", "v-build-late", late_commit)
            if removed:
                git(remote, "tag", "-d", "v1.4.0")
        return result

    with monkeypatch.context() as racing:
        racing.setattr(update_source, "_git_network_bounded", change_after_listing)
        rc, _out, error = update_source.git_fetch_bounded("managed", update_channel="stable")
    assert calls == ["ls-remote", "fetch"] and held(local, {late_commit}) == set()
    assert f"{NS}/v-build-late" not in refs(local, NS)
    if removed:
        assert rc != 0 and "v1.4.0" in error
        assert refs(local) == before, "a failed transfer does not prune the previous mirror"
        fetch("stable")
        assert resolve(local)[0] == f"{NS}/v1.2.0", "the subsequent explicit check stops offering the revoked release"
        assert "refs/tags/v1.4.0" in refs(local)
    else:
        assert rc == 0, error
        assert resolve(local)[0] == f"{NS}/v1.4.0"


def test_a_failed_fetch_after_clearing_a_legacy_blocker_preserves_the_previous_releases(world, monkeypatch):
    remote, local = world
    fetch("stable")
    legacy = f"{NS}/v1.4.0/rc"
    git(local, "update-ref", legacy, "HEAD")
    git(remote, "tag", "-d", "v1.0.0")
    git(remote, "tag", "v1.4.0", "main")
    before = refs(local)
    real = update_source._git_network_bounded
    calls = []

    def refuse_transfer(args, **kwargs):
        calls.append(args[0])
        if args[0] == "fetch":
            assert refs(local) == before - {legacy}
            return 124, "", "simulated Git timeout"
        return real(args, **kwargs)

    monkeypatch.setattr(update_source, "_git_network_bounded", refuse_transfer)
    assert update_source.git_fetch_bounded("managed", update_channel="stable") == (124, "", "simulated Git timeout")
    assert calls == ["ls-remote", "fetch"] and refs(local) == before - {legacy}


@pytest.mark.parametrize("layout", ["packed-old-loose-new", "loose-old-packed-new", "both-revoked", "moved"])
def test_a_case_only_rename_left_by_the_wildcard_fetch_is_cleared_by_the_next_checks(world, tmp_path, monkeypatch,
                                                                                    layout):
    """The old updater's wildcard fetch mirrored ``v2.0.0-RC.1`` (tag object A), the refs were packed, upstream renamed
    the tag to ``v2.0.0-rc.1`` (object B) and the next wildcard fetch wrote that loose. On a case-insensitive disk the
    loose file answers for both names, so deleting the obsolete spelling at its listed A was refused and every Check
    failed. Both Checks now succeed and reach the feed's new tip; the swapped layout and a release revoked in both
    spellings settle the same way. A spelling moved during the Check to a value the listing never held is refused,
    and the next Check, reading the index afresh, recovers. Owner tags stay as they are throughout."""
    remote, local = world
    (tmp_path / "Probe").write_text("")
    folds = (tmp_path / "probe").exists()
    old, new = f"{NS}/v2.0.0-RC.1", f"{NS}/v2.0.0-rc.1"
    git(remote, "tag", "-a", "-m", "A", "v2.0.0-RC.1", "main")
    fetch("development")
    git(local, "tag", "-a", "-m", "owner sentinel", "v2.0.0-owner")
    a = git(local, "rev-parse", old)
    git(remote, "tag", "-d", "v2.0.0-RC.1")
    git(remote, "tag", "-a", "-m", "B", "v2.0.0-rc.1", "ouroboros")
    b = git(remote, "rev-parse", "refs/tags/v2.0.0-rc.1")
    git(local, "fetch", "-q", "--no-tags", "managed", "refs/tags/v2.0.0-rc.1")
    if layout == "loose-old-packed-new":
        git(local, "update-ref", "-d", old)
        git(local, "update-ref", new, b)
        git(local, "pack-refs", "--all", "--prune")
        git(local, "update-ref", old, a)
    else:
        git(local, "pack-refs", "--all", "--prune")
        git(local, "update-ref", new, b)
    if layout == "both-revoked":
        git(remote, "tag", "-d", "v2.0.0-rc.1")
    git(remote, "checkout", "-q", "ouroboros")
    tip = commit(remote, "feed moves on")
    listing = git(local, "for-each-ref", "--format=%(refname) %(objectname)", NS)
    listed = dict(row.split(" ") for row in listing.splitlines())
    assert (listed[old], listed[new]) == (a, b)
    assert git(local, "rev-parse", old) == (b if folds and layout != "loose-old-packed-new" else a)
    owner = {ref: git(local, "rev-parse", ref) for ref in refs(local, "refs/tags")}
    if folds and layout != "loose-old-packed-new":
        refused = subprocess.run(["git", "-C", str(local), "update-ref", "-d", old, a], capture_output=True, env=ENV)
        assert refused.returncode != 0, "the control: an obsolete spelling's own listed value no longer deletes it"
    if layout == "moved":
        stray = git(local, "rev-parse", "HEAD")
        real = update_source.capture_ref_output

        def move_before_the_read(cmd, **kwargs):
            if "rev-parse" in cmd and old in cmd:
                git(local, "update-ref", "--no-deref", old, stray)
            return real(cmd, **kwargs)

        with monkeypatch.context() as moving:
            moving.setattr(update_source, "capture_ref_output", move_before_the_read)
            rc, _out, err = update_source.git_fetch_bounded("managed", update_channel="development")
        assert rc != 0 and old in err, "a value the locked listing never held is not deleted"
        assert git(local, "rev-parse", old) == stray
    for _check in range(2):
        fetch("development")
        assert git(local, "rev-parse", "managed/ouroboros") == tip
        assert old not in refs(local, NS)
        assert (git(local, "rev-parse", new) == b) if layout != "both-revoked" else new not in refs(local, NS)
        assert {ref: git(local, "rev-parse", ref) for ref in refs(local, "refs/tags")} == owner


@pytest.mark.parametrize("serialized", [True, False], ids=["lock", "expected-old-alone"])
def test_checks_overlap_while_a_revoked_tag_is_restored_at_the_same_oid(world, monkeypatch, serialized):
    from ouroboros import platform_layer

    remote, local = world
    tag = "v1.4.0"
    git(remote, "tag", tag, "main")
    fetch("stable")
    git(remote, "tag", "-d", tag)
    deleting, allow_delete, second_at_lock = (threading.Event() for _ in range(3))
    real_capture = update_source.capture_ref_output
    real_lock = platform_layer.acquire_exclusive_file_lock

    def before_first_delete(cmd, **kwargs):
        if f"delete {NS}/{tag} ".encode() in (kwargs.get("input_data") or b"") and not deleting.is_set():
            deleting.set()
            assert allow_delete.wait(60)
        return real_capture(cmd, **kwargs)

    def witness_lock(path, **kwargs):
        if deleting.is_set():
            second_at_lock.set()
        return real_lock(path, **kwargs) if serialized else 7

    monkeypatch.setattr(update_source, "capture_ref_output", before_first_delete)
    monkeypatch.setattr(platform_layer, "acquire_exclusive_file_lock", witness_lock)
    if not serialized:
        monkeypatch.setattr(platform_layer, "release_exclusive_file_lock", lambda *_args: None)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(fetch, "stable")
        try:
            assert deleting.wait(60)
            git(remote, "tag", tag, "main")
            second = pool.submit(fetch, "stable")
            assert second_at_lock.wait(60)
            if not serialized:
                second.result(timeout=60)
                assert f"{NS}/{tag}" in refs(local, NS), "the newer Check confirmed the same OID"
        finally:
            allow_delete.set()
        first.result(timeout=60)
        second.result(timeout=60)
    assert (f"{NS}/{tag}" in refs(local, NS)) == serialized, "expected-old alone deletes the newly confirmed release"
    assert f"refs/tags/{tag}" in refs(local), "offline copy is preserved in either ordering"


def test_a_users_tag_is_never_replaced_and_survives_the_remote_dropping_its_own(world):
    remote, local = world
    mine = git(local, "rev-parse", "refs/tags/v1.1.0")
    fetch("stable")
    assert git(local, "rev-parse", "refs/tags/v1.1.0") == mine
    git(remote, "tag", "-d", "v1.1.0")
    git(remote, "tag", "v9.9.9")
    fetch("stable")
    assert f"{NS}/v1.1.0" not in refs(local, NS)
    assert git(local, "rev-parse", "refs/tags/v1.1.0") == mine
    assert git(local, "rev-parse", "refs/tags/v9.9.9^{commit}") == git(remote, "rev-parse", "v9.9.9^{commit}")


def test_a_users_extra_fetch_mapping_is_not_applied_beside_the_explicit_refspecs(world):
    """Git applies a remote's configured ``remote.<name>.fetch`` mappings to the refs a command-line fetch already
    carries, so a user's additional ``+refs/tags/*:refs/tags/*`` line made this very refspec set rewrite their
    same-named tag before any create-only copy ran. The Check's fetch passes ``--refmap=``, which leaves its
    explicit refspecs the whole fetch; the plain fetch below is the negative control proving the protection is
    load-bearing on this Git, not decoration."""
    _remote, local = world
    git(local, "config", "--add", "remote.managed.fetch", "+refs/tags/*:refs/tags/*")
    git(local, "config", "remote.managed.pruneTags", "true")
    git(local, "config", "remote.managed.prune", "true")
    mine = git(local, "rev-parse", "refs/tags/v1.1.0")
    before = user_refs(local)
    fetch("stable")
    assert user_refs(local) == before, "the owner's same-named tag is never rewritten through their own mapping"
    assert refs(local, "refs/tags") == USER_TAGS | {"refs/tags/v1.0.0", "refs/tags/v1.2.0", "refs/tags/v1.3.0-alpha.1"}, (
        "the mapping brings no tag of its own; only the version tags are filed, create-only as ever")
    assert "refs/remotes/managed/stray-1" not in refs(local), "no side branch rides the mapping in"
    git(local, "fetch", "-q", "--no-tags", "--prune", "managed",
        "+refs/heads/ouroboros:refs/remotes/managed/ouroboros", f"+refs/tags/v*:{NS}/v*")
    assert git(local, "rev-parse", "refs/tags/v1.1.0") != mine, (
        "a plain fetch of these refspecs rewrites the owner's tag through their configured mapping")
    assert "refs/tags/vendor-note" in refs(local, "refs/tags"), "a carried tag lands under refs/tags with it"


def test_stable_authority_matches_a_full_fetch_through_divergent_heads(world, tmp_path):
    remote, local = world
    twin = tmp_path / "twin"
    git(tmp_path, "clone", "-q", str(local), str(twin))
    git(twin, "remote", "add", "managed", str(remote))

    def broad_fetch_twin():
        git(twin, "fetch", "-q", "--no-tags", "managed", "+refs/heads/*:refs/remotes/managed/*", f"+refs/tags/*:{NS}/*")
        return resolve(twin)[:2]

    fetch("stable")
    assert broad_fetch_twin() == resolve(local)[:2] == (f"{NS}/v1.0.0", git(remote, "rev-parse", "v1.0.0^{commit}")), (
        "v1.2.0 is on main only; the QA branch is at v1.0.0 (plain v7.* strays are not releases)")
    # main is rewritten from v1.0.0 and the QA branch catches up: both tips are replaced, v1.1.0 is force-moved
    git(remote, "checkout", "-q", "main")
    git(remote, "reset", "-q", "--hard", "v1.0.0")
    commit(remote, "rewritten")
    git(remote, "tag", "-f", "v1.1.0")
    git(remote, "branch", "-f", "ouroboros-stable", "main")
    fetch("stable")
    assert git(local, "rev-parse", "managed/main") == git(remote, "rev-parse", "main")
    assert resolve(local)[:2] == broad_fetch_twin() == (f"{NS}/v1.1.0", git(remote, "rev-parse", "v1.1.0"))


def test_a_revoked_release_leaves_the_managed_namespace_and_is_no_longer_a_stable_target(world):
    """v1.4.0 is the Stable target while the remote has it. The remote then deletes the tag although main and the QA
    branch still contain its commit: the next Check drops it from the managed namespace and Stable takes the release
    below. The copy already filed under ``refs/tags`` stays, as every existing ref outside the namespace does."""
    remote, local = world
    git(remote, "branch", "-f", "ouroboros-stable", "main")
    git(remote, "tag", "v1.4.0")
    fetch("stable")
    assert resolve(local)[:2] == (f"{NS}/v1.4.0", git(remote, "rev-parse", "main"))
    git(remote, "tag", "-d", "v1.4.0")
    fetch("stable")
    assert not {f"{NS}/v1.4.0", f"{NS}/v8.8.8"} & refs(local, NS)
    assert resolve(local)[:2] == (f"{NS}/v1.2.0", git(remote, "rev-parse", "main")), "the next plain release both branches hold"
    assert git(local, "merge-base", "--is-ancestor", "refs/tags/v1.4.0", "managed/main") == ""
    assert refs(local, "refs/tags/v1.4.0") == {"refs/tags/v1.4.0"}


def test_the_fetch_files_far_fewer_refs_than_the_whole_remote(world, tmp_path):
    remote, local = world
    twin = tmp_path / "twin"
    git(tmp_path, "clone", "-q", str(local), str(twin))
    git(twin, "remote", "add", "managed", str(remote))
    git(twin, "fetch", "-q", "--no-tags", "managed", "+refs/heads/*:refs/remotes/managed/*", f"+refs/tags/*:{NS}/*")
    fetch("development")
    assert len(refs(local)) < 70 < len(refs(twin))


@pytest.mark.parametrize("refused,asked", [("ls-remote", ["ls-remote"]), ("fetch", ["ls-remote", "fetch"])])
def test_a_refused_listing_or_fetch_is_returned_as_git_left_it_and_nothing_more_is_asked(world, monkeypatch,
                                                                                        refused, asked):
    """A timeout, an authorization failure, a signal's empty output and a missing feed branch end the Check with
    Git's own answer: no retry, no fetch after a failed listing, no copy under ``refs/tags``."""
    _remote, local = world
    before = refs(local)
    for answer in ((124, "", "git exceeded 300s and was terminated"),
                   (128, "", "fatal: Authentication failed for 'https://github.com/razzant/ouroboros/'"),
                   (128, "", "fatal: couldn't find remote ref refs/heads/main"),
                   (-15, "", "")):
        calls = []
        monkeypatch.setattr(update_source, "_git_network_bounded",
                            lambda args, **_k: calls.append(args[0]) or (answer if args[0] == refused else (0, "", "")))
        assert update_source.git_fetch_bounded("managed", update_channel="stable") == answer
        assert calls == asked, answer
    assert refs(local) == before


@pytest.mark.parametrize("spent_by", [None, "ls-remote", "mirror", "fetch"])
def test_the_listing_the_fetch_and_the_copy_share_one_ceiling(tmp_path, monkeypatch, spent_by):
    """Each step gets what the monotonic clock still owes the Check, never a fresh limit. A listing that ate the
    ceiling is followed by no fetch; a fetch that ate it cannot report a reconciled tag index."""
    clock = _Clock()
    monkeypatch.setattr(update_source, "time", clock)
    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)
    seen = []

    def bounded(args, *, timeout=None, **_k):
        seen.append((args[0], timeout))
        clock.advance(1.5 if args[0] == spent_by else 0.25)
        return 0, "", ""

    monkeypatch.setattr(update_source, "_git_network_bounded", bounded)

    def inspect(cmd, *, timeout=None):
        if "rev-parse" in cmd:
            return 0, ".", ""
        if "fetch" in cmd:
            return 129, _FETCH_USAGE, ""
        if "for-each-ref" in cmd:
            seen.append(("mirror", timeout))
            clock.advance(1.5 if spent_by == "mirror" else 0.125)
            return 0, "", ""
        pytest.fail(f"unexpected Git command: {cmd}")

    monkeypatch.setattr(update_source, "capture_ref_output", inspect)
    monkeypatch.setattr(update_source, "file_official_release_tags",
                        lambda *, timeout=None: seen.append(("copy", timeout)) or update_source.ReleaseTagFiling(0, ""))
    rc, _out, err = update_source.git_fetch_bounded("managed", update_channel="stable", timeout=1.0)
    if spent_by == "ls-remote":
        assert (rc, seen) == (update_source.FETCH_TIMEOUT_RC, [("ls-remote", 1.0)])
        assert "nothing was fetched" in err
    elif spent_by == "mirror":
        assert (rc, seen) == (update_source.FETCH_TIMEOUT_RC, [("ls-remote", 1.0), ("mirror", 0.75)])
        assert "nothing was fetched" in err
    elif spent_by == "fetch":
        assert (rc, seen) == (update_source.FETCH_TIMEOUT_RC, [("ls-remote", 1.0), ("mirror", 0.75), ("fetch", 0.625)])
        assert "was not reconciled" in err
    else:
        assert (rc, seen) == (0, [("ls-remote", 1.0), ("mirror", 0.75), ("fetch", 0.625), ("copy", 0.375)])


def test_rescue_counts_the_commits_the_launchers_own_upstream_lacks(world, monkeypatch):
    """``_collect_repo_sync_state``: the launcher names ``managed/ouroboros``; commits on it are official, own commits
    above it are unpushed, whatever other branch of the same remote holds."""
    _remote, local = world
    monkeypatch.setattr(git_ops, "_read_managed_repo_meta",
                        lambda: {"managed_remote_name": "managed", "managed_remote_branch": "ouroboros"})
    fetch("development")
    git(local, "checkout", "-q", "-B", "ouroboros", "managed/ouroboros")
    assert git_ops._collect_repo_sync_state()["unpushed_lines"] == []
    commit(local, "my own work")
    assert [line.split(" ", 1)[1] for line in git_ops._collect_repo_sync_state()["unpushed_lines"]] == ["my own work"]


def test_rescue_before_its_upstream_was_ever_filed_reports_a_gap_not_the_whole_history(world, monkeypatch):
    remote, local = world
    git(remote, "branch", "-q", "-D", "ouroboros")
    monkeypatch.setattr(git_ops, "_read_managed_repo_meta",
                        lambda: {"managed_remote_name": "managed", "managed_remote_branch": "ouroboros"})
    fetch("stable")
    git(local, "checkout", "-q", "-B", "ouroboros", "managed/main")
    commit(local, "my own work")
    assert "refs/remotes/managed/ouroboros" not in refs(local)
    state = git_ops._collect_repo_sync_state()
    assert state["unpushed_lines"] == [] and any(w.startswith("unpushed_error:") for w in state["warnings"]), state


def test_a_name_taken_between_the_listing_and_the_write_stays_the_owners(world, monkeypatch):
    """The listing and the write are two steps, so the batch's own ``create`` is the existence check: a tag the
    owner makes in that window is kept as it is, the official one stays in the managed namespace, and the other
    free names still land."""
    remote, local = world
    fetch("development")
    git(local, "update-ref", f"{NS}/v2.0.0", git(remote, "rev-parse", "main"))
    git(local, "update-ref", f"{NS}/v2.1.0", git(remote, "rev-parse", "ouroboros"))
    mine = git(local, "rev-parse", "HEAD")
    real = update_source.capture_ref_output
    landed = []

    def listing_then_owner_writes(cmd, **kwargs):
        result = real(cmd, **kwargs)
        if "for-each-ref" in cmd and not landed:
            landed.append(True)
            git(local, "tag", "v2.0.0", mine)  # the owner's own tag, made in that window
        return result

    monkeypatch.setattr(update_source, "capture_ref_output", listing_then_owner_writes)
    filing = update_source.file_official_release_tags()
    assert (filing.created, filing.error) == (1, ""), filing
    assert git(local, "rev-parse", "refs/tags/v2.0.0") == mine, "the owner's tag is kept, not replaced"
    assert git(local, "rev-parse", f"{NS}/v2.0.0") != mine, "the official one stays in the managed namespace"
    assert git(local, "rev-parse", "refs/tags/v2.1.0^{commit}") == git(remote, "rev-parse", "ouroboros")


def test_many_new_releases_cost_one_batch_write_not_one_process_each(world, monkeypatch):
    """Forty free names are one local ``update-ref --stdin`` process, and a pass with nothing to file is its
    listing alone; the per-tag shape started one process for each of them."""
    remote, local = world
    fetch("development")
    tip = git(remote, "rev-parse", "main")
    names = [f"v2.{n}.0" for n in range(40)]
    for name in names:
        git(local, "update-ref", f"{NS}/{name}", tip)
    calls = []
    real = git_ops._run_git_process_bounded
    batches = []

    def counted(cmd, **kwargs):
        calls.append(cmd)
        if "--stdin" in cmd:
            batches.append((kwargs["text"], kwargs["input_data"]))
        return real(cmd, **kwargs)

    monkeypatch.setattr(git_ops, "_run_git_process_bounded", counted)
    filing = update_source.file_official_release_tags()
    assert (filing.created, filing.error) == (len(names), ""), filing
    assert len(calls) == 2, [call[:3] for call in calls]
    [(text, batch)] = batches
    assert text is False and batch.count(b"\n") == len(names) and b"\r" not in batch, (
        "bytes keep LF; Windows' text pipe would write CRLF")
    crlf = subprocess.run(["git", "-C", str(local), "update-ref", "--stdin"], env=ENV, capture_output=True,
                          input=f"create refs/tags/v3.0.0 {tip}\r\n".encode())
    assert crlf.returncode != 0 and "refs/tags/v3.0.0" not in refs(local), "Git refuses a CRLF line"
    assert all(git(local, "rev-parse", f"refs/tags/{name}^{{commit}}") == tip for name in names)
    calls.clear()
    assert update_source.file_official_release_tags().created == 0
    assert len(calls) == 1, "a pass with nothing to file costs its listing alone"


def test_a_refused_listing_or_write_is_reported_not_counted_as_nothing_to_do(world, monkeypatch):
    """``error`` carries the refusal, so an empty result and a failed copy stay distinct. A repeating refusal is
    returned, not re-asked — only a re-listing that offers new names is — and a timeout is not asked again."""
    remote, local = world
    fetch("development")
    git(local, "update-ref", f"{NS}/v2.0.0", git(remote, "rev-parse", "main"))
    real_capture, real_run = update_source.capture_ref_output, git_ops._run_git_process_bounded

    def refuse_listing(cmd, **kwargs):
        return (128, "", "fatal: unable to read refs") if "for-each-ref" in cmd else real_capture(cmd, **kwargs)

    monkeypatch.setattr(update_source, "capture_ref_output", refuse_listing)
    filing = update_source.file_official_release_tags()
    assert (filing.created, "unable to read refs" in filing.error) == (0, True), filing
    monkeypatch.setattr(update_source, "capture_ref_output", real_capture)

    def refuse_write(rc, detail, seen):
        def failing(cmd, **kwargs):
            if "--stdin" in cmd:
                seen.append(1)
                return rc, b"", detail.encode()
            return real_run(cmd, **kwargs)

        return failing

    writes = []
    monkeypatch.setattr(git_ops, "_run_git_process_bounded",
                        refuse_write(128, "fatal: cannot lock ref 'refs/tags/v2.0.0': permission denied", writes))
    filing = update_source.file_official_release_tags()
    assert (filing.created, "permission denied" in filing.error) == (0, True), filing
    assert len(writes) == 1, "a refusal whose re-listing offers the same names is not re-asked"

    attempts = []
    monkeypatch.setattr(git_ops, "_run_git_process_bounded",
                        refuse_write(update_source.FETCH_TIMEOUT_RC, "git process timed out after 300s", attempts))
    filing = update_source.file_official_release_tags()
    assert (filing.created, "timed out" in filing.error) == (0, True), filing
    assert len(attempts) == 1, "a timeout is not repeated"
    assert "refs/tags/v2.0.0" not in refs(local), "nothing was filed"


def test_the_filing_listing_and_every_write_pass_share_one_monotonic_ceiling(world, monkeypatch):
    """The local listing and each ``create`` batch get what the one monotonic clock still owes the filing —
    never a fresh full limit per pass — across a refused batch whose re-listing offers a smaller free set.
    A controlled counter advances on every command, so the remainders are exact, not load-sensitive."""
    clock = _Clock()
    monkeypatch.setattr(update_source, "time", clock)
    seen, state = [], {"pass": 0}

    def fake_capture(cmd, **kwargs):
        seen.append(("listing", kwargs.get("timeout")))
        clock.advance(4.0 if state["pass"] == 0 else 1.0)
        state["pass"] += 1
        if state["pass"] == 1:
            return 0, _listing_raw(["v2.0.0", "v2.1.0"], []), ""
        return 0, _listing_raw(["v2.0.0", "v2.1.0"], ["v2.0.0"]), ""  # the owner took v2.0.0 in the window

    def fake_run(cmd, **kwargs):
        seen.append(("write", kwargs.get("timeout")))
        if state["pass"] == 1:
            clock.advance(3.0)
            return 128, "", "fatal: cannot lock ref 'refs/tags/v2.0.0': already exists"
        clock.advance(0.5)
        return 0, "", ""

    monkeypatch.setattr(update_source, "capture_ref_output",
                        lambda cmd, **kw: (fake_capture if "for-each-ref" in cmd else fake_run)(cmd, **kw))
    filing = update_source.file_official_release_tags(timeout=10.0)
    assert (filing.created, filing.error) == (1, ""), filing
    assert seen == [("listing", 10.0), ("write", 6.0), ("listing", 3.0), ("write", 2.0)], seen


@pytest.mark.parametrize("eaten_by", ["listing", "write"])
def test_a_spent_filing_ceiling_is_reported_not_reset(world, monkeypatch, eaten_by):
    """A spent ceiling stops the filing and is reported, never reset to a default: before the write it spawns
    no batch, and after a refused write that ate the budget it starts no second listing."""
    clock = _Clock()
    monkeypatch.setattr(update_source, "time", clock)
    listings, writes = [], []

    def fake_capture(cmd, **kwargs):
        listings.append(kwargs.get("timeout"))
        clock.advance(5.0 if eaten_by == "listing" else 1.0)
        return 0, _listing_raw(["v2.0.0"], []), ""

    def fake_run(cmd, **kwargs):
        writes.append(kwargs.get("timeout"))
        clock.advance(4.0)
        return 128, "", "fatal: cannot lock ref 'refs/tags/v2.0.0': permission denied"

    monkeypatch.setattr(update_source, "capture_ref_output",
                        lambda cmd, **kw: (fake_capture if "for-each-ref" in cmd else fake_run)(cmd, **kw))
    filing = update_source.file_official_release_tags(timeout=5.0)
    assert filing.created == 0
    if eaten_by == "listing":
        assert listings == [5.0] and writes == [], "a spent ceiling spawns no write"
        assert "ceiling" in filing.error
    else:
        assert listings == [5.0] and writes == [4.0], "a spent ceiling starts no second listing"
        assert "permission denied" in filing.error, "the real refusal is returned, not re-asked"
