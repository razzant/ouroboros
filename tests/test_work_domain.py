"""Work-domain effects of a managed deployment, at their real consumers (``ouroboros.work_domain``).

The tools, Git, the private copies and a native run's material flow run over a work tree through the fake
container of ``test_execution_domain`` (its ``sh`` is dash, so the reference container's POSIX stdin rule
holds). An audit hook records what the service process itself does: any pathname open, folder or file effect,
or process started in a work folder is a violation; a held-descriptor descent shows only plain names. What the
container's own resolution reaches is the OS's isolation, which this host cannot stand in for: that is the
parent's Linux qualification. No Docker, daemon, network or engine is used.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import io
import os
import pathlib
import subprocess
import sys

import pytest

from ouroboros import work_domain
from tests._safety_fixtures import disable_safety
from tests.test_execution_domain import _registry, attached, fake_docker, posix_host, section
from tests.test_execution_domain import env as env  # fixture

_EFFECTS = frozenset({"open", "os.mkdir", "os.remove", "os.rename", "os.replace", "os.rmdir", "os.chmod",
                      "shutil.rmtree", "os.listdir", "os.scandir", "os.symlink", "os.truncate", "os.utime"})


@contextlib.contextmanager
def service_effects_on(*roots, allowed_opens=()):
    """What the service process itself does to a path under ``roots`` while active: pathname opens, folder and
    file effects and process starts in such a folder (``sys.addaudithook``; a hook cannot be removed, so it goes
    inert after). ``allowed_opens`` names the mapping roots a confined descent opens by their configured spelling."""
    seen, active = [], [True]
    prefixes = [os.fspath(root) for root in roots]

    def under(value):
        text = os.fspath(value) if isinstance(value, (str, bytes, os.PathLike)) else ""
        text = text.decode("utf-8", "replace") if isinstance(text, bytes) else text
        return any(text == prefix or text.startswith(prefix + "/") for prefix in prefixes)

    def hook(event, args):
        if not active[0]:
            return
        if event == "subprocess.Popen":
            if args[2] and under(args[2]):
                seen.append((event, [str(part) for part in (args[1] or [])][:3], os.fspath(args[2])))
        elif event in _EFFECTS and args:
            named = [arg for arg in args[:2] if isinstance(arg, (str, bytes, os.PathLike)) and under(arg)]
            if named and not (event == "open" and os.fspath(named[0]) in allowed_opens):
                seen.append((event, os.fspath(named[0])))

    sys.addaudithook(hook)
    try:
        yield seen
    finally:
        active[0] = False


def _git(repo, *args):
    env_git = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull,
               "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, env=env_git).stdout


def _work_repo(path, files):
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init", "-q")
    for rel, text in files.items():
        (path / rel).parent.mkdir(parents=True, exist_ok=True)
        (path / rel).write_text(text, encoding="utf-8")
    _git(path, "add", "-A")
    _git(path, "commit", "-qm", "base")
    return path


def _managed(env, monkeypatch, **extra):
    disable_safety(monkeypatch)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    raw = section(env)
    raw.update(extra)
    env.manage(raw)
    return fake_docker(env, monkeypatch)


@posix_host
@pytest.mark.parametrize("manifests", ["regular", "linked", "executor-readable", "unsettled-package", "unsettled-makefile"])
def test_workspace_preflight_observes_mapped_manifests(env, monkeypatch, manifests):
    from ouroboros import workspace_preflight as preflight

    env.manage(section(env, engine=False, path_mappings=[{"host_path": str(env.work), "backend_path": "/work"}]))
    app = env.work / "app"
    app.mkdir()
    contents = {"package.json": b'{"scripts": {"check": "bespoke-check --all"}}', "Makefile": b"check: deps\n\ttrue\n"}
    for name, text in contents.items():
        if manifests in {"regular", "executor-readable"}:
            (app / name).write_bytes(text)
        else:
            # These targets exist in the simulated executor namespace only.
            (app / name).symlink_to(f"/work/shared/{name}")
    if manifests == "linked":
        (app / "go.mod").symlink_to("/work/shared/directory")
        (app / "Cargo.toml").symlink_to("/work/shared/missing")

    calls = []
    git = {
        ("git", "rev-parse", "--verify", "HEAD^{commit}"): b"1" * 40 + b"\n",
        ("git", "rev-parse", "--abbrev-ref", "HEAD"): b"main\n",
        ("git", "status", "--porcelain=v1", "--untracked-files=all"): b"?? changed.txt\n",
    }

    def executor(argv, *, cwd=None, **_):
        command = tuple(argv)
        calls.append(command)
        if command in git:
            assert cwd == str(app)
            return subprocess.CompletedProcess(argv, 0, git[command], b"")
        name = pathlib.PurePosixPath(argv[-1]).name
        assert argv[-1] == f"/work/app/{name}"
        if argv[:2] == ["test", "-f"]:
            assert cwd == str(app)
            return subprocess.CompletedProcess(argv, 0 if name in contents else 1, b"", b"")
        assert argv[:2] == ["cat", "--"] and cwd is None
        result = subprocess.CompletedProcess(argv, 0, contents[name], b"")
        result.backend_settled = (name, manifests) not in {
            ("package.json", "unsettled-package"), ("Makefile", "unsettled-makefile"),
        }
        return result

    def no_local_command(argv, **_):
        pytest.fail(f"The service ran a command for a mapped preflight: {argv}")

    resolve = pathlib.Path.resolve

    def no_work_resolve(path, *args, **kwargs):
        assert not path.is_relative_to(app), "The service resolved a mapped workspace path"
        return resolve(path, *args, **kwargs)

    monkeypatch.setattr(work_domain, "run_in_work", executor)
    monkeypatch.setattr(subprocess, "run", no_local_command)
    monkeypatch.setattr(pathlib.Path, "resolve", no_work_resolve)
    monkeypatch.setattr(preflight, "bootstrap_process_path", list)
    monkeypatch.setattr(preflight, "_probe_tools", lambda names: dict.fromkeys(names))
    if manifests == "executor-readable":
        confined_parent = work_domain._confined_parent

        def service_read_refused(spelling):
            if spelling == str(app / "package.json"):
                raise PermissionError(errno.EACCES, "synthetic service read refusal", spelling)
            return confined_parent(spelling)

        monkeypatch.setattr(work_domain, "_confined_parent", service_read_refused)
    if manifests.startswith("unsettled"):
        with pytest.raises(work_domain.WorkDomainUnsettled, match="exit of its container process group is unconfirmed"):
            preflight.collect_workspace_preflight(app)
        return
    with service_effects_on(env.work, allowed_opens=(str(env.work),)) as seen:
        snapshot = preflight.collect_workspace_preflight(app)
    assert seen == []
    assert snapshot["workspace_root"] == str(app)
    assert snapshot["git"]["head"] == "1" * 40 and snapshot["git"]["head_state"] == "known"
    assert snapshot["git"]["branch"] == "main" and snapshot["git"]["status_porcelain"] == ["?? changed.txt"]
    assert snapshot["manifests"] == [
        {"path": "package.json", "type": "node", "scripts": ["check"], "script_commands": {"check": "bespoke-check --all"}},
        {"path": "Makefile", "type": "make", "scripts": ["check"]},
    ]
    assert "bespoke-check" in snapshot["tools"]
    expected = [
        ("test", "-f", "/work/app/package.json"), ("cat", "--", "/work/app/package.json"),
        ("test", "-f", "/work/app/go.mod"), ("test", "-f", "/work/app/Cargo.toml"),
        ("test", "-f", "/work/app/Makefile"), ("cat", "--", "/work/app/Makefile"),
    ] if manifests == "linked" else []
    if manifests == "executor-readable":
        expected = [("cat", "--", "/work/app/package.json")]
    assert calls == [*expected, *git]


@posix_host
def test_the_service_performs_no_pathname_effect_on_a_work_tree(env, monkeypatch):
    """Every tool over a managed work repository — write, edit, patch (add, update, delete with its recovery
    copy), read, list (flat and tree), search, Git status, diff and history — works, and the service itself
    opens, writes, removes or starts nothing in that tree by its own pathname: the container does it, and the
    service's reads are held-descriptor descents from the mapping's root."""
    docker = _managed(env, monkeypatch)
    repo = _work_repo(env.work / "app", {"src/main.py": "print('a')\n", "README.md": "readme\n", "old.txt": "gone\n"})
    registry = _registry(env, repo)
    calls = []
    with service_effects_on(env.work, allowed_opens=(str(env.work),)) as seen:
        calls.append(registry.execute("write_file", {"root": "active_workspace", "path": "src/new.py",
                                                     "content": "VALUE = 1\n"}))
        calls.append(registry.execute("edit_text", {"root": "active_workspace", "path": "src/main.py",
                                                    "old_str": "print('a')", "new_str": "print('b')"}))
        calls.append(registry.execute("apply_patch", {"patch": "*** Begin Patch\n*** Add File: added.txt\n+added\n"
                                                      "*** Update File: README.md\n@@\n-readme\n+readme v2\n"
                                                      "*** Delete File: old.txt\n*** End Patch\n"}))
        read = registry.execute("read_file", {"root": "active_workspace", "path": "src/main.py"})
        flat = registry.execute("list_files", {"root": "active_workspace", "path": "src"})
        tree = registry.execute("list_files", {"root": "active_workspace", "path": ".", "depth": 3})
        found = registry.execute("search_code", {"query": "VALUE", "root": "active_workspace"})
        status = registry.execute("vcs_read", {"action": "status"})
        diff = registry.execute("vcs_read", {"action": "diff"})
        log = registry.execute("vcs_read", {"action": "log", "max_count": 1})
        shown = registry.execute("vcs_read", {"action": "file", "path": "README.md"})
    assert seen == [], seen  # nothing the service did named a path inside the work tree
    assert all("⚠️" not in text for text in calls), calls
    assert (repo / "src" / "new.py").read_text() == "VALUE = 1\n" and "print('b')" in (repo / "src" / "main.py").read_text()
    assert (repo / "added.txt").read_text() == "added\n" and not (repo / "old.txt").exists()
    assert "print('b')" in read and "src/new.py" in flat and "src/main.py" in tree and "src/new.py:1" in found
    assert "new.py" in status and "readme v2" in diff and "base" in log and shown.startswith("readme")
    assert attached(docker, "git") and attached(docker, "mv -f") and not docker.records()


@pytest.mark.parametrize("managed", [False, pytest.param(True, marks=posix_host)], ids=["native", "managed"])
def test_architecture_impact_reads_only_admitted_work_book_sources(env, monkeypatch, managed):
    from ouroboros.tools import core_file_tools

    if managed:
        _managed(env, monkeypatch)
    else:
        disable_safety(monkeypatch)
    repo = env.work / "project"
    entry = repo / "docs/ARCHITECTURE.md"
    chapter = repo / "docs/architecture/contracts.md"
    chapter.parent.mkdir(parents=True)
    entry.write_text(
        "# Architecture\n\nProject source.\n\n## Chapters\n\n- [Contracts](architecture/contracts.md)\n", encoding="utf-8")
    contents = (
        "# Contracts\n\nPurpose.\n\n### 11.1 What is frozen\n\n"
        "A prose owner: `ouroboros/gateway/contracts.py`.\n\n"
        "| Contract | File | Anchored by |\n|---|---|---|\n"
        "| `Synthetic` | `ouroboros/gateway/contracts.py` | `tests/test_contracts.py::test_one` |\n"
    )
    chapter.write_text(contents, encoding="utf-8")
    registry = _registry(env, repo)
    options = {"root": "active_workspace", "op": "architecture",
               "query": "protected_contracts_affected ouroboros/gateway/contracts.py tests/test_contracts.py"}
    observation = (service_effects_on(env.work, allowed_opens=(str(env.work),)) if managed
                   else contextlib.nullcontext([]))
    with observation as seen:
        out = registry.execute("query_code", options)
    assert seen == [], seen
    assert "3 frozen-contract row(s) affected" in out, out
    assert "ouroboros/gateway/contracts.py -> frozen-contract" in out
    assert "`browser-envelope ABI` (owner: ouroboros/gateway/contracts.py)" in out
    assert "`Synthetic` (anchor: tests/test_contracts.py)" in out

    admit, read = core_file_tools.read_admission, work_domain.read_bytes
    consulted, opened = [], []

    def refuse_chapter(ctx, root, path, **kwargs):
        consulted.append(path)
        if path == chapter.relative_to(repo).as_posix():
            return root, None, "synthetic read refusal"
        return admit(ctx, root, path, **kwargs)

    def observe_read(path, **kwargs):
        if path in (entry, chapter):
            opened.append((path, kwargs.get("strict")))
        return read(path, **kwargs)

    with monkeypatch.context() as blocked:
        blocked.setattr(core_file_tools, "read_admission", refuse_chapter)
        blocked.setattr(work_domain, "read_bytes", observe_read)
        refused = registry.execute("query_code", options)
    assert consulted == [entry.relative_to(repo).as_posix(), chapter.relative_to(repo).as_posix()]
    assert opened == [(entry, True)]
    assert "frozen-contract coverage unavailable" in refused and "contracts.md" in refused

    if managed:
        confined = work_domain._confined_parent

        def unavailable_chapter(spelling):
            if spelling == str(chapter):
                raise PermissionError(errno.EACCES, "synthetic confined read refusal", spelling)
            return confined(spelling)

        with monkeypatch.context() as blocked:
            blocked.setattr(work_domain, "_confined_parent", unavailable_chapter)
            blocked.setattr(work_domain, "read_in_work", lambda *a, **kw: pytest.fail("must not retry this read"))
            confined_refusal = registry.execute("query_code", options)
        assert "frozen-contract coverage unavailable" in confined_refusal and "contracts.md" in confined_refusal
        assert "frozen-contract row(s) affected" not in confined_refusal

    chapter.unlink()
    unavailable = registry.execute("query_code", options)
    assert "frozen-contract coverage unavailable" in unavailable and "contracts.md" in unavailable
    chapter.write_text(contents + "| `Incomplete` | `ouroboros/gateway/contracts.py` |\n", encoding="utf-8")
    partial = registry.execute("query_code", options)
    assert "incomplete frozen-contract table row" in partial
    assert "frozen-contract row(s) affected" not in refused + unavailable + partial


@pytest.mark.parametrize("managed", [False, pytest.param(True, marks=posix_host)], ids=["native", "managed"])
def test_cached_patch_observation_borrows_work_objects_without_forwarding_service_alternates(env, monkeypatch, managed):
    from ouroboros.tools.patch_staging import observed_index

    suffix = ":\n" if os.name != "nt" else ""  # a list delimiter and newline are literal pathname bytes
    repo = _work_repo(env.work / ("repo ; space" + suffix), {"a.txt": "before\n"})
    _git(repo, "config", "core.autocrlf", "false")
    (repo / "a.txt").write_bytes(b"before\n")
    _git(repo, "add", "--", "a.txt")
    _git(repo, "commit", "-qm", "LF fixture", "--allow-empty")
    (repo / "a.txt").write_bytes(b"after\n")
    patch = _git(repo, "--no-optional-locks", "diff", "--full-index")
    index = repo / ".git" / "index"
    before = index.read_bytes()
    if managed:
        foreign = env.root / "service-only-objects"
        foreign.mkdir()
        monkeypatch.setenv("GIT_ALTERNATE_OBJECT_DIRECTORIES", str(foreign))
        docker = _managed(env, monkeypatch, staging_root=str(env.work / "staging"))
    with service_effects_on(env.work, allowed_opens=(str(env.work),)) as seen:
        with observed_index(repo, private_objects=True) as git:
            git("read-tree", "HEAD")
            assert git("show", ":a.txt").rstrip() == b"before"
            git("apply", "--cached", "--3way", "-", stdin=patch)
            assert git("show", ":a.txt").rstrip() == b"after"
            oid = git("rev-parse", ":a.txt").decode("ascii").strip()
    assert index.read_bytes() == before and (repo / "a.txt").read_bytes() == b"after\n"
    assert not (repo / ".git" / "objects" / oid[:2] / oid[2:]).exists()
    if managed:
        assert seen == [] and attached(docker, "--cached") and not docker.records()
        assert all(str(foreign) not in str(call) for call in docker.calls())


@posix_host
def test_native_preimages_keep_crlf_in_the_bound_work_mapping(env, monkeypatch):
    from ouroboros import confined_files, workspace_file_outputs as outputs

    repo = env.work / "repo"
    nested = repo / "nested"
    nested.mkdir(parents=True)
    source_alias = env.root.resolve() / "source-alias"
    source_alias.symlink_to(repo, target_is_directory=True)
    env.manage(section(env, engine=False, path_mappings=[
        {"host_path": str(env.work), "backend_path": str(env.work)},
        {"host_path": str(nested), "backend_path": "/nested-bind"},
    ]))
    assert work_domain.work_spelling(source_alias) == str(repo)
    assert work_domain.container_path(nested / "raw.txt") == "/nested-bind/raw.txt"

    crlf, lf = b"one\r\ntwo\r\n", b"one\ntwo\n"
    paths = ["raw.txt", "nested/raw.txt", "nested/clean.txt"]
    for name in paths:
        (repo / name).write_bytes(lf if name.endswith("clean.txt") else crlf)
        (repo / name).chmod(0o644)

    def git(*args):
        assert args == ("rev-parse", "--show-object-format")
        return b"sha1\n"

    def no_work_process(*_args, **_kwargs):
        pytest.fail("preimage intake must not launch a process in Work")

    anchored, confined = [], confined_files.confined_directory

    def open_parent(root, parts=(), **kwargs):
        anchored.append((os.fspath(root), tuple(parts)))
        return confined(root, parts, **kwargs)

    monkeypatch.setattr(work_domain, "run_in_work", no_work_process)
    monkeypatch.setattr(confined_files, "confined_directory", open_parent)
    clean_oid = hashlib.sha1(b"blob 8\0" + lf).hexdigest().encode("ascii")
    inventory = b"".join(b"100644 blob " + clean_oid + b"\t" + n.encode() + b"\0" for n in paths)
    with service_effects_on(env.work, source_alias, allowed_opens=(str(env.work), str(nested))) as seen:
        observed = outputs.observe_native_preimages(source_alias, git, b"", paths, set())
        receipt = outputs.finish_native_preimages(source_alias, source_alias, inventory, observed)
    assert seen == [], seen
    assert anchored == [(str(env.work), ("repo",)), (str(nested), ())] * 2
    side = {"kind": "file", "size": len(crlf), "sha256": hashlib.sha256(crlf).hexdigest(), "mode": 0o644}
    assert receipt == {"received_git_preimages": {}, "git_file_preimages": {"raw.txt": side, "nested/raw.txt": side}}


@posix_host
def test_a_work_root_swapped_for_a_link_reaches_nothing_of_the_service(env, monkeypatch):
    """The employee makes the workspace's folder a link to a service folder after the task began. Which domain an
    operation belongs to is read from its spelling, so the write goes to the container, the service's own read
    refuses to follow the link (the read becomes the work domain's), and the service never opens, writes or lists
    its folder through the link. (In the reference deployment the container cannot see that folder at all.)"""
    docker = _managed(env, monkeypatch)
    secret = env.root / "service-data"
    secret.mkdir()
    (secret / "settings.json").write_text("SERVICE SECRET\n", encoding="utf-8")
    repo = _work_repo(env.work / "app", {"a.txt": "work\n"})
    registry = _registry(env, repo)
    (env.work / "app").rename(env.work / "app-moved")
    (env.work / "app").symlink_to(secret, target_is_directory=True)
    monkeypatch.setattr(work_domain, "read_in_work", lambda path, limit=None: b"WORK-DOMAIN VIEW\n")
    with service_effects_on(secret, env.work, allowed_opens=(str(env.work),)) as seen:
        read = registry.execute("read_file", {"root": "active_workspace", "path": "settings.json"})
        listed = registry.execute("list_files", {"root": "active_workspace", "path": "."})
        found = registry.execute("search_code", {"query": "SECRET", "root": "active_workspace"})
        wrote = registry.execute("write_file", {"root": "active_workspace", "path": "planted.txt", "content": "x\n"})
    assert seen == [], seen
    assert "SERVICE SECRET" not in read + listed + found and "WORK-DOMAIN VIEW" in read
    assert "No matches" in found or "SEARCH_" in found
    assert attached(docker, "mv -f"), wrote  # the write was the container's, resolved in its own namespace


@posix_host
@pytest.mark.parametrize("redirect", [False, True], ids=["mapped-subfolder", "moved-subfolder"])
def test_restore_binds_git_scope_and_writes_to_the_same_work_checkout(env, monkeypatch, redirect):
    # The fake executor uses distinct folders for the two spellings of a bind.
    backend = env.root / "backend"
    mapping = {"host_path": str(env.work), "backend_path": str(backend)}
    docker = _managed(env, monkeypatch, executor=section(env, path_mappings=[mapping])["executor"])
    app, sub = "app\\name \n", "sub\\name \n"
    files = {f"{sub}/edit.txt": "base\n", "neighbor.txt": "outside scope\n"}
    host = _work_repo(env.work / app, files)
    work = _work_repo(backend / app, files)
    registry = _registry(env, host / sub)
    (host / sub / "edit.txt").write_bytes(b"host bytes\n")
    (work / sub / "edit.txt").write_bytes(b"work bytes\n")
    (work / "neighbor.txt").write_bytes(b"neighbour's edit\n")
    if redirect:
        other = _work_repo(backend / "other", {"deep/edit.txt": "other base\n"})
        (other / "deep/edit.txt").write_bytes(b"other bytes\n")
        (work / sub).rename(work / "kept")
        (work / sub).symlink_to(other / "deep", target_is_directory=True)

    with service_effects_on(env.work, backend, allowed_opens=(str(env.work),)) as seen:
        result = registry.execute("vcs_restore", {"paths": ["edit.txt"], "confirm": True})

    assert seen == [], seen
    assert (host / sub / "edit.txt").read_bytes() == b"host bytes\n"
    assert (work / "neighbor.txt").read_bytes() == b"neighbour's edit\n"
    if redirect:
        assert "Git worktree and prefix do not match the bound folder" in result, result
        assert not attached(docker, "checkout")
        assert (work / "kept/edit.txt").read_bytes() == b"work bytes\n"
        assert (other / "deep/edit.txt").read_bytes() == b"other bytes\n"
    else:
        assert "Restored 1 path(s)" in result and attached(docker, "checkout"), result
        assert (work / sub / "edit.txt").read_bytes() == b"base\n"


@posix_host
@pytest.mark.parametrize("state", ["mapped-orphan", "unmapped-log", "missing-reader", "wrong-path", "unborn"])
def test_restore_proves_unborn_head_in_the_domain_that_owns_git(env, monkeypatch, state):
    backend = env.root.resolve() / "backend" if state in {"mapped-orphan", "unmapped-log"} else env.work
    backend.mkdir(exist_ok=True)
    checkout = "linked work"
    host, work = env.work / checkout, backend / checkout
    host.mkdir()
    if state == "unborn":
        _git(work, "init", "-q")
    else:
        admin_root = env.root.resolve() / "unmapped" if state == "unmapped-log" else backend
        origin = _work_repo(admin_root / "origin ", {"base.txt": "base\n"})
        _git(origin, "config", "core.logAllRefUpdates", "true")
        _git(origin, "worktree", "add", "--detach", str(work), "HEAD")
        _git(work, "switch", "--orphan", "empty-head")
    history = pathlib.Path(_git(work, "rev-parse", "--path-format=absolute", "--git-path", "logs/HEAD")
                           .decode().removesuffix("\n"))
    if state != "unborn":
        assert history.stat().st_size > 0
    if state == "unmapped-log":
        history.unlink()  # this spelling is still outside the mappings, even when nothing is there
    loose = work / "loose.txt"
    loose.write_bytes(b"working bytes\n")
    index = _git(work, "ls-files", "-s", "-z")
    mapping = {"host_path": str(env.work), "backend_path": str(backend)}
    docker = _managed(env, monkeypatch, executor=section(env, path_mappings=[mapping])["executor"])
    registry = _registry(env, host)
    host_stat = pathlib.Path.stat
    run = work_domain.run_in_work
    failed_reads = []

    def no_host_history_stat(path, *args, **kwargs):
        assert path != history, "a backend Git address must not be stat'ed by the service"
        return host_stat(path, *args, **kwargs)

    def fail_read(argv, **kwargs):
        if argv[0] != "head":
            return run(argv, **kwargs)
        failed_reads.append(argv)
        if state == "missing-reader":
            code, stderr = 127, b"env: 'head': No such file or directory\n"
        else:
            other = os.fsencode(history.with_name("other"))
            code, stderr = 1, b"head: " + other + b": No such file or directory\n"
        outcome = subprocess.CompletedProcess(argv, code, stdout=b"", stderr=stderr)
        outcome.backend_settled = True
        return outcome

    with monkeypatch.context() as guarded:
        guarded.setattr(pathlib.Path, "stat", no_host_history_stat)
        if state in {"missing-reader", "wrong-path"}:
            guarded.setattr(work_domain, "run_in_work", fail_read)
        result = registry.execute("vcs_restore", {"paths": [loose.name], "confirm": True})

    if state == "unborn":
        assert "Removed 1 untracked path(s)" in result and not loose.exists(), result
    else:
        assert "could not be read or verified as unborn" in result, result
        assert loose.read_bytes() == b"working bytes\n" and not attached(docker, "clean -fx")
        assert bool(attached(docker, "head -c 1 --")) is (state == "mapped-orphan")
    if state in {"missing-reader", "wrong-path"}:
        expected = ["head", "-c", "1", "--", str(history)]
        assert failed_reads and all(argv == expected for argv in failed_reads)
    assert _git(work, "ls-files", "-s", "-z") == index


@posix_host
def test_work_reflog_read_keeps_the_command_owner_and_checks_exit_before_missing(env, monkeypatch):
    from ouroboros.git_observation import git_reflog_empty
    from ouroboros.work_domain_commands import CommandOwner, own_commands

    env.manage(section(env, path_mappings=[{"host_path": str(env.work), "backend_path": "/work"}]))
    history = "/work/checkout/.git/logs/HEAD"
    argv = ["head", "-c", "1", "--", history]
    missing = b"head: cannot open '" + os.fsencode(history) + b"' for reading: No such file or directory\n"
    result = subprocess.CompletedProcess(argv, 1, b"", missing)
    result.backend_settled, result.cli_settled = True, False
    calls = []

    def owned(words, **options):
        calls.append((words, options))
        return result

    def unowned(*_args, **_options):
        pytest.fail("the reflog read bypassed its operation's command owner")

    monkeypatch.setattr(work_domain, "run_in_work", unowned)
    with own_commands(CommandOwner(lambda: None, lambda: False, unowned, owned)):
        with pytest.raises(work_domain.WorkDomainUnsettled, match="local CLI tree") as caught:
            git_reflog_empty(env.work / "checkout", history)
        assert caught.value.result is result and result.stderr == missing
        result.cli_settled = True
        assert git_reflog_empty(env.work / "checkout", history) is True
    assert calls == [(argv, {"env": {"LC_ALL": "C", "QUOTING_STYLE": "literal"}, "timeout_sec": 5})] * 2


@posix_host
@pytest.mark.parametrize(("backend", "cli", "unseen"), [
    (False, True, "container process group"),
    (True, False, "local CLI tree"),
], ids=["backend-unconfirmed", "cli-unconfirmed"])
def test_restore_stops_after_unsettled_rmdir_even_when_its_exit_is_zero(env, monkeypatch, backend, cli, unseen):
    docker = _managed(env, monkeypatch)
    repo = _work_repo(env.work / "app", {"tracked.txt": "base\n"})
    _git(repo, "rm", "--", "tracked.txt")
    parent = repo / "tracked.txt"
    parent.mkdir()
    loose = parent / "loose.txt"
    loose.write_bytes(b"selected loose bytes\n")
    run = work_domain.run_in_work
    rmdirs = []

    def unconfirmed(argv, **kwargs):
        if argv[0] != "rmdir":
            return run(argv, **kwargs)
        rmdirs.append(argv)
        result = subprocess.CompletedProcess(argv, 0, stdout=b"", stderr=b"")
        result.backend_settled, result.cli_settled = backend, cli
        return result

    monkeypatch.setattr(work_domain, "run_in_work", unconfirmed)
    registry = _registry(env, repo)
    result = registry.execute("vcs_restore", {"paths": [parent.name], "confirm": True})

    assert rmdirs == [["rmdir", "--", str(parent)]]
    assert "RESTORE_PARTIAL" in result and f"exit of its {unseen} is unconfirmed" in result, result
    assert "file cleanup: tracked.txt/loose.txt" in result and "Stopped at post-cleanup checks" in result, result
    assert not loose.exists() and parent.is_dir() and not attached(docker, "checkout --no-overlay")
    assert _git(repo, "diff", "--cached", "--name-status") == b"D\ttracked.txt\n"


@posix_host
def test_a_failing_work_domain_never_falls_back_to_the_service(env, monkeypatch):
    """When the container refuses or the service has no Docker CLI, writes, Git and reads fail typed; nothing is
    done on the service instead, and the work tree is unchanged."""
    _managed(env, monkeypatch)
    repo = _work_repo(env.work / "app", {"a.txt": "one\n"})
    registry = _registry(env, repo)
    monkeypatch.setenv("PATH", str(env.root / "no-cli"))  # the CLI is gone: positive proof nothing can start
    with service_effects_on(env.work, allowed_opens=(str(env.work),)) as seen:
        wrote = registry.execute("write_file", {"root": "active_workspace", "path": "a.txt", "content": "two\n"})
        status = registry.execute("vcs_read", {"action": "status"})
        with pytest.raises(FileNotFoundError) as missing:
            work_domain.run_in_work(["true"], cwd=repo)
    assert seen == [] and missing.value.process_not_started is True
    assert "⚠️" in wrote and "GIT_ERROR" in status and (repo / "a.txt").read_text() == "one\n"


@posix_host
def test_work_domain_stdin_and_stdout_cross_byte_exact(env, monkeypatch):
    """A real pipe consumer in the container (dash, whose asynchronous list's stdin is /dev/null before explicit
    redirections): every byte the service sends arrives and returns unchanged, NUL and invalid UTF-8 included."""
    docker = _managed(env, monkeypatch)
    payload = bytes(range(256)) * 64 + b"\x00tail\xff"
    echoed = work_domain.run_in_work([sys.executable, "-c", "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read())"],
                                     cwd=env.work, stdin=payload, timeout_sec=30)
    assert echoed.returncode == 0 and echoed.stdout == payload and echoed.backend_settled is True
    assert not docker.records()


def test_an_unmanaged_run_hands_input_bytes_over_as_a_file_never_a_pipe_the_wait_writes(tmp_path, monkeypatch):
    """Outside the work domain too, ``input`` bytes reach the command from an unlinked temporary file. A pipe the
    wait wrote into hung the custody pass for four hours on 14.11.2026: macOS called git's full stdin writable, and
    ``git hash-object --stdin-paths`` waited on its unread answers. The bytes still arrive exact (more than a pipe
    holds), beside an explicit ``stdin=None`` too; a caller's own ``stdin`` goes as it is, ``input`` beside ``stdin``
    is still the stdlib's refusal, and with no room for a temporary file the bytes take the stdlib's pipe as before."""
    probe = ("import os, stat, sys\ndata = sys.stdin.buffer.read()\n"
             "sys.stdout.buffer.write((b'file ' if stat.S_ISREG(os.fstat(0).st_mode) else b'pipe ') + data)\n")
    command = [sys.executable, "-c", probe]
    payload = bytes(range(256)) * 512 + b"\x00tail\xff"  # 128 KiB
    done = work_domain.run(command, input=payload, capture_output=True, timeout=60)
    assert (done.returncode, done.stdout) == (0, b"file " + payload)
    beside_none = work_domain.run(command, input=bytearray(b"ba"), stdin=None, capture_output=True, timeout=60)
    assert beside_none.stdout == b"file ba"
    own = tmp_path / "own.bin"
    own.write_bytes(b"own")
    with own.open("rb") as handle:
        assert work_domain.run(command, stdin=handle, capture_output=True, timeout=60).stdout == b"file own"
    with pytest.raises(ValueError):
        work_domain.run(command, input=b"x", stdin=subprocess.DEVNULL, capture_output=True)

    def no_room(*_args, **_kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(work_domain.tempfile, "TemporaryFile", no_room)
    assert work_domain.run(command, input=payload, capture_output=True, timeout=60).stdout == b"pipe " + payload


@posix_host
def test_a_native_run_receives_its_inputs_and_returns_verified_outputs_through_the_work_domain(env, monkeypatch, tmp_path):
    """The material flow of a native run on a work repository: its selected inputs are delivered into the staging
    root as bytes the work domain unpacks; its private copy is made there by the work domain's Git (the
    repository's clean filter running in the container); the engine would read only work paths; the session's
    edits are captured into a service patch and applied to the target as the work domain, kept across a release
    (Free sizes the released copy's pins there too) and a continuation's recreate, and removed. The service never
    touches the tree by its own pathname."""
    from ouroboros import delegate_readonly_inputs, execution_domain, subagent_worktrees
    from ouroboros.storage_free import FreeSpace
    from ouroboros.tools.patch_staging import git_apply

    staging = env.work / "staging"
    docker = _managed(env, monkeypatch, staging_root=str(staging))
    data = env.root / "data"
    repo = _work_repo(env.work / "app", {"src/main.py": "print('a')\n", "notes.txt": "keep\n"})
    witness, script = env.root / "filter-ran", env.root / "mark-clean.sh"
    script.write_text(f"#!/bin/sh\nprintf '%s\\n' \"${{IN_FAKE_CONTAINER:-service}}\" >> {witness}\ncat\n", encoding="utf-8")
    script.chmod(0o755)
    _git(repo, "config", "filter.mark.clean", str(script))
    (repo / ".gitattributes").write_text("*.txt filter=mark\n", encoding="utf-8")
    (repo / "input.txt").write_text("selected input\n", encoding="utf-8")
    registry = _registry(env, repo)
    with service_effects_on(env.work, allowed_opens=(str(env.work),)) as seen:
        inputs = delegate_readonly_inputs.prepare_readonly_inputs(
            registry._ctx, "inv-1", [{"root": "active_workspace", "path": "input.txt"}])
        handle = subagent_worktrees.provision_execution_snapshot(target_root=repo, task_id="task-w", snapshot_id="snap-w",
                                                                data_dir=data)
    assert seen == [], seen
    delivered = pathlib.Path(inputs.selected[0]["local"])
    workspace = delivered.parents[3]
    held = workspace.parent  # <staging_root>/scratch/obs-*, owned by the task's drive (session_scratch_owners)
    assert held.parent == staging / "scratch" and held.name.startswith("obs-") and delivered.read_text() == "selected input\n"
    assert workspace == held / "w" and (workspace / "inputs.json").is_file()
    copy = pathlib.Path(handle.path)
    assert copy.is_relative_to(staging / "copies") and (copy / "src" / "main.py").read_text() == "print('a')\n"
    assert set(witness.read_text().split()) == {"1"}  # the repository's clean filter ran only in the container
    assert execution_domain.request_paths_refusal({"scope": {"root": str(copy)},
                                                   "execution": {"workspaceRoot": str(copy),
                                                                 "auxiliaryWritableRoots": [str(delivered.parent)]}}) == ""
    (copy / "src" / "main.py").write_text("print('session')\n", encoding="utf-8")  # the native session's own edits
    (copy / "src" / "extra.py").write_text("EXTRA = 2\n", encoding="utf-8")
    patch = tmp_path / "service-artifacts" / "result.patch"
    with service_effects_on(env.work, allowed_opens=(str(env.work),)) as seen:
        captured = subagent_worktrees.capture_result_commit("snap-w", patch, data_dir=data)
        applied = git_apply(repo, patch, [])
        released = subagent_worktrees.release_snapshot_checkout("snap-w", data_dir=data)
        pins = FreeSpace(live=lambda _task: False)._pins_size(data, subagent_worktrees.find_execution_snapshot("snap-w", data))
        recreated = subagent_worktrees.recreate_snapshot_checkout("snap-w", data_dir=data)
    restored = (copy / "src" / "extra.py").read_text()  # this test's own look, outside the audited window
    with service_effects_on(env.work, allowed_opens=(str(env.work),)) as removing:
        removed = subagent_worktrees.remove_execution_snapshot("snap-w", data_dir=data)
    assert seen == [] and removing == [], (seen, removing)
    body = patch.read_bytes()
    assert captured["patch_size"] == len(body) and b"print('session')" in body and b"EXTRA = 2" in body
    assert applied.returncode == 0, applied.stderr
    assert (repo / "src" / "main.py").read_text() == "print('session')\n" and (repo / "src" / "extra.py").is_file()
    assert released is True and recreated["snapshot_id"] == "snap-w" and restored == "EXTRA = 2\n"
    assert isinstance(pins, int) and pins > 0 and attached(docker, "rev-list --disk-usage"), "the pins' own objects, read there"
    assert removed is True and not copy.exists() and subagent_worktrees.find_execution_snapshot("snap-w", data) is None
    assert attached(docker, "worktree add") and attached(docker, "diff-tree") and attached(docker, "apply")
    assert not docker.records()  # every launch's group was confirmed ended and its record retired


@posix_host
def test_free_sizes_mapped_pins_only_as_the_work_domain_and_never_falls_back_to_the_service(env, monkeypatch):
    """A result's pins in a mapped repository are read only as the work domain, bounded at 120 s and polling Free's
    Stop: its refusal, an unconfirmed end, its timeout, Stop there, or a domain that cannot be read gives no size
    (unknown, never zero) and never a supervised Git read on the service; Stop before the read starts nothing."""
    from ouroboros import storage_free
    from ouroboros.tools import shell_process
    from ouroboros.tools.shell_process import CommandStopped

    _managed(env, monkeypatch)
    repo = _work_repo(env.work / "app", {"a.txt": "a\n"})
    row = {"snapshot_id": "s", "baseline_ref": "refs/heads/master", "git_dir": str(repo / ".git")}
    asked = []
    monkeypatch.setattr(shell_process, "contained_popen", lambda *_a, **_kw: pytest.fail("ran Git outside work domain"))
    owner = storage_free.FreeSpace(live=lambda _task: False)

    def refusing(error):
        def run(cmd, **kwargs):
            asked.append(kwargs)
            if error is CommandStopped:
                owner.stop()  # Panic while the container reads: its stop poll ends the launch
                raise CommandStopped(cmd, "", "", exit_observed=True)
            raise error
        return run

    for error in (work_domain.WorkDomainRefused("refused"), work_domain.WorkDomainUnsettled("unconfirmed"),
                  subprocess.TimeoutExpired("git", 120)):
        monkeypatch.setattr(work_domain, "run_in_work", refusing(error))
        assert owner._pins_size(env.root, row) is None
    assert all(kwargs["timeout_sec"] == 120 and kwargs["stop"] == owner._closed and kwargs["cwd"] == str(repo / ".git")
               for kwargs in asked)

    def unreadable(_path):
        raise OSError("policy unreadable")

    with monkeypatch.context() as patch:
        patch.setattr(work_domain, "work_spelling", unreadable)
        assert owner._pins_size(env.root, row) is None and len(asked) == 3, "an unknown domain runs Git nowhere"
    monkeypatch.setattr(work_domain, "run_in_work", refusing(CommandStopped))
    with pytest.raises(storage_free._Stopped):
        owner._pins_size(env.root, row)
    with pytest.raises(storage_free._Stopped):
        owner._pins_size(env.root, row)  # after Stop: nothing starts
    assert len(asked) == 4


@pytest.mark.parametrize("at_entry", [True, False], ids=["before-preparation", "after-adoption"])
def test_a_mapped_command_stopped_before_popen_starts_neither_side(monkeypatch, at_entry):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from ouroboros import execution_domain, tool_custody
    from ouroboros.tools import shell_process

    facts = []
    launch = SimpleNamespace(require_cli=lambda: facts.append("prepared"), adopt=lambda: facts.append("adopted"),
                             abandon=lambda: facts.append("abandoned"))
    monkeypatch.setattr(execution_domain, "attached_launch", lambda *_a: launch)
    monkeypatch.setattr(tool_custody, "external_handoff", lambda _kind: lambda: facts.append("no-start"))
    monkeypatch.setattr(shell_process, "tracked_start", nullcontext)
    monkeypatch.setattr(shell_process, "contained_popen", lambda *_a, **_kw: pytest.fail("started after Stop"))
    with pytest.raises(shell_process.CommandAdmissionClosed):
        work_domain.run_in_work(["fixture-command"], stop=lambda: at_entry or "adopted" in facts)
    assert facts == ([] if at_entry else ["prepared", "adopted", "no-start", "abandoned"])


@posix_host
def test_work_outputs_return_as_checked_bytes_and_a_planted_link_returns_nothing_of_the_service(env, monkeypatch):
    """A run's file outputs come back as bytes the service checks: a work file through the confined intake into the
    task's artifacts, a work folder as the container's tar stream (each member a requested regular file, hashed as
    received). A member the employee made a link to a service file is refused, never followed or packaged."""
    import hashlib
    import zipfile

    from ouroboros.artifact_directories import copy_directory_to_task_artifacts
    from ouroboros.artifacts import copy_file_to_task_artifacts

    docker = _managed(env, monkeypatch, staging_root=str(env.work / "staging"))
    secret = env.root / "service-secret.txt"
    secret.write_text("SERVICE SECRET\n", encoding="utf-8")
    out = env.work / "app" / "out"
    (out / "sub").mkdir(parents=True)
    payload = bytes(range(256)) * 4096  # 1 MiB: streamed in chunks, never held whole
    (out / "model.bin").write_bytes(payload)
    (out / "sub" / "notes.txt").write_text("notes\n", encoding="utf-8")
    (out / "leak.txt").symlink_to(secret)
    registry = _registry(env, env.work / "app")
    with service_effects_on(env.work, allowed_opens=(str(env.work),)) as seen:
        record = copy_file_to_task_artifacts(registry._ctx, out / "model.bin")
        received = work_domain.export_tree(out, ["model.bin", "sub/notes.txt"], env.root / "intake")
        with pytest.raises(work_domain.WorkDomainRefused):
            work_domain.export_tree(out, ["leak.txt"], env.root / "refused")
        folder = copy_directory_to_task_artifacts(registry._ctx, out)
    assert seen == [], seen
    assert pathlib.Path(record["path"]).read_bytes() == payload and record["source_path"] == str(out / "model.bin")
    assert {row["path"]: row["sha256"] for row in received} == {
        "model.bin": hashlib.sha256(payload).hexdigest(), "sub/notes.txt": hashlib.sha256(b"notes\n").hexdigest()}
    assert not (env.root / "refused" / "leak.txt").exists()
    with zipfile.ZipFile(folder[1]["path"]) as packaged:
        assert sorted(packaged.namelist()) == ["model.bin", "sub/notes.txt"]
        assert packaged.read("model.bin") == payload and b"SERVICE SECRET" not in packaged.read("sub/notes.txt")
    (out / "model.bin").write_bytes(b"retrained\n")  # the run's next output under the same name (outside the window)
    with service_effects_on(env.work, allowed_opens=(str(env.work),)) as again:
        second = copy_file_to_task_artifacts(registry._ctx, out / "model.bin")
    assert again == [] and second["path"] == record["path"] and second["source_path"] == str(out / "model.bin")
    assert pathlib.Path(second["path"]).read_bytes() == b"retrained\n"  # one artifact, versioned, not a new copy
    assert attached(docker, "tar -c") and not docker.records()


@posix_host
def test_workspace_recovery_uses_literal_names_under_the_work_mapping(env, monkeypatch):
    from hashlib import sha256

    from ouroboros.workspace_file_outputs import retain_unapplied_file, verify_unapplied_file_artifacts

    _managed(env, monkeypatch)
    checkout = env.work / "copy"
    (checkout / "a").mkdir(parents=True)
    raw = b"literal\\name\x00bytes"
    (checkout / r"a\b").write_bytes(raw)
    (checkout / "a/b").write_bytes(b"different bytes at the portable name")
    artifacts = env.root / "store"
    artifacts.mkdir()
    with service_effects_on(env.work, allowed_opens=(str(env.work),)) as effects:
        row = retain_unapplied_file(checkout, r"a\b", artifacts, present=True)
    assert not effects, effects
    record = row["unapplied_postimage"]
    assert row["path"] == r"a\b" and record["sha256"] == sha256(raw).hexdigest()
    assert (artifacts / record["name"]).read_bytes() == raw
    verify_unapplied_file_artifacts({"untracked_excluded": [row]}, artifacts)


_PROBE = ("import sys\nfrom ouroboros import work_domain\ntry:\n    print(work_domain.managed())\n"
          "except Exception as exc:\n    print(type(exc).__name__)\n"
          "print('ouroboros.execution_domain' in sys.modules)\n")


def _lookup():
    """A fresh interpreter's first work-domain lookup (its ``sys.modules`` is that lookup's own): what ``managed()``
    answers, or its error's type, and whether the execution-domain module was imported."""
    root = pathlib.Path(work_domain.__file__).resolve().parents[1]
    environ = {**os.environ, "PYTHONPATH": str(root)}
    done = subprocess.run([sys.executable, "-c", _PROBE], capture_output=True, text=True, cwd=root,
                          env=environ, timeout=60)
    assert done.returncode == 0, done.stderr
    return done.stdout.split()


def test_an_unmanaged_lookup_never_imports_the_execution_domain(env, monkeypatch):
    """The first work-domain lookup of a process on an install without an ``execution`` policy answers "no
    domain" without the execution-domain module graph, and an unusable policy still raises, on every host; a
    managed lookup is the next test's, where the product allows an execution domain."""
    from ouroboros import deployment_policy

    assert _lookup() == ["False", "False"]  # unmanaged
    env.manage()
    assert _lookup() == ["False", "False"]  # a policy without ``execution``
    monkeypatch.setenv(deployment_policy.POLICY_ENV, str(env.admin / "missing.json"))
    deployment_policy.reset_for_tests()
    assert _lookup() == ["DeploymentPolicyError", "False"]  # a bad file never reads as unmanaged


@posix_host
def test_a_managed_lookup_still_returns_the_domain_object(env):
    from ouroboros import execution_domain

    # A container path is POSIX on every host: name it, never derive it from the host's (a Windows drive path).
    env.manage(section(env, path_mappings=[{"host_path": str(env.work), "backend_path": "/work"}]))
    assert _lookup() == ["True", "True"]  # managed: the domain, through execution_domain.current()
    assert work_domain._domain() is execution_domain.current() is not None


@pytest.mark.parametrize("backend,cli", [(True, True), (True, False), (False, True)])
def test_work_timeout_only_proves_checkout_writer_gone_when_both_exits_are_measured(monkeypatch, backend, cli):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from ouroboros import execution_domain, work_domain
    from ouroboros.tools import shell_process

    child = SimpleNamespace(poll=lambda: 0 if cli else None)
    launch = SimpleNamespace(argv=["fixture"], env={}, require_cli=lambda: None, adopt=lambda: None,
                             settle=lambda: backend)
    monkeypatch.setattr(execution_domain, "attached_launch", lambda *_a: launch)
    monkeypatch.setattr(shell_process, "contained_popen", lambda *_a, **_k: child)
    monkeypatch.setattr(shell_process, "tracked_start", lambda: nullcontext(lambda _proc: None))
    error = subprocess.TimeoutExpired(["fixture"], 1, output=b"partial")

    def wait(proc, _timeout, _stop, settle, *, tracked):
        assert proc is child and tracked and settle() is backend
        error.local_exit_observed = cli
        raise error

    monkeypatch.setattr(shell_process, "communicate_or_stop", wait)
    with pytest.raises(subprocess.TimeoutExpired if backend and cli else work_domain.WorkDomainUnsettled) as caught:
        work_domain.run_in_work(["fixture"], timeout_sec=1)
    if backend and cli:
        assert caught.value is error and caught.value.tree_ended
    else:
        assert not getattr(caught.value, "tree_ended", False)
        assert (caught.value.result.backend_settled, caught.value.result.cli_settled) == (backend, cli)
        assert caught.value.result.stdout == b"partial"


def _work_read_spool(monkeypatch, cat, *, read_error=None, close_error=None):
    @contextlib.contextmanager
    def linked(spelling):
        raise OSError(errno.ELOOP, "a link", spelling)
        yield  # pragma: no cover

    class Spool(io.BytesIO):
        closes = 0

        def read(self, size=-1):
            if read_error is not None and self.tell():
                raise read_error
            return super().read(size)

        def close(self):
            self.closes += 1
            super().close()
            if close_error is not None:
                raise close_error

        def __exit__(self, *exc):
            self.close()  # the old `with` must reproduce the close failure, not a missing protocol method

    for name, value in (("work_spelling", str), ("container_path", str), ("_confined_parent", linked),
                        ("run_in_work", cat)):
        monkeypatch.setattr(work_domain, name, value)
    spool = Spool()
    monkeypatch.setattr(work_domain.tempfile, "TemporaryFile", lambda: spool)
    return spool


@pytest.mark.parametrize("ended", ["settled", "backend", "cli"])
@pytest.mark.parametrize("stop", ["complete", "sink_full", "read_failed", "spool_read", "spool_close", "read_and_close"])
def test_a_work_domain_read_names_its_unconfirmed_end_whatever_stopped_its_pour(monkeypatch, ended, stop):
    """A settled end keeps the first error; an unconfirmed end keeps both the result and the first error."""
    import hashlib

    payload = b"x" * ((1 << 20) + 4)  # one MiB poured, then four bytes
    result = subprocess.CompletedProcess(["cat", "--", "/work/x"], 1 if stop == "read_failed" else 0, None, b"")
    result.backend_settled, result.cli_settled = ended != "backend", ended != "cli"
    sink_error = OSError(errno.ENOSPC, "the copy has no room left") if stop == "sink_full" else None
    read_error = OSError(errno.EIO, "the service spool cannot be read") if stop in ("spool_read", "read_and_close") else None
    close_error = OSError(errno.ENOSPC, "service spool close failed") if stop in ("spool_close", "read_and_close") else None

    def cat(argv, *, stdout, **_kwargs):
        assert argv == result.args
        stdout.write(payload)
        return result

    class Sink(io.BytesIO):
        def write(self, chunk):
            if sink_error is not None and self.tell():
                raise sink_error
            return super().write(chunk)

    spool = _work_read_spool(monkeypatch, cat, read_error=read_error, close_error=close_error)
    sink = Sink()
    if stop == "complete" and ended == "settled":
        assert work_domain.measure("/work/x", sink) == {"size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    else:
        with pytest.raises(OSError if ended == "settled" else work_domain.WorkDomainUnsettled) as caught:
            work_domain.measure("/work/x", sink)
        failure = caught.value
        if ended != "settled":
            assert failure.result is result
            if stop != "complete":
                stopped = failure.__context__
                assert f"stopped by {type(stopped).__name__}: {stopped}" in str(failure)
                failure = stopped
        if stop == "read_failed":
            assert type(failure) is OSError and failure.__cause__.errno == errno.ELOOP
        elif stop != "complete":
            assert failure is (sink_error or read_error or close_error)
    expected = (b"" if stop == "read_failed" else payload[:1 << 20] if sink_error or read_error else payload)
    assert sink.getvalue() == expected and spool.closed and spool.closes == 1


@pytest.mark.parametrize("close_error", [False, True], ids=["clean-close", "failed-close"])
@pytest.mark.parametrize("stopped", ["unsettled", "refused", "stop", "halt"])
def test_a_work_domain_read_keeps_its_own_stop_when_its_spool_will_not_close(monkeypatch, stopped, close_error):
    """If the runner never returned, its original exception reaches the caller even if closing also fails."""
    from ouroboros.tools.shell_process import CommandStopped

    raised = {
        "unsettled": work_domain.WorkDomainUnsettled("unconfirmed start", subprocess.CompletedProcess([], None)),
        "refused": work_domain.WorkDomainRefused("no managed execution domain"),
        "stop": CommandStopped(["cat"], "", "", exit_observed=False),
        "halt": KeyboardInterrupt("interrupted"),
    }[stopped]

    def cat(_argv, **_kwargs):
        raise raised

    spool = _work_read_spool(monkeypatch, cat, close_error=OSError(errno.EIO, "close failed") if close_error else None)
    sink = io.BytesIO()
    with pytest.raises(type(raised)) as caught:
        work_domain.measure("/work/x", sink)
    assert caught.value is raised and sink.getvalue() == b""
    assert spool.closed and spool.closes == 1
