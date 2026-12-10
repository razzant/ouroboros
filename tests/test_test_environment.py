"""Real parent/child writes and concurrent runs stay on disposable roots."""
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from ouroboros import test_environment
from ouroboros.platform_layer import kill_process_tree
from ouroboros.preflight_runner import _preflight_env
from ouroboros.settings_defaults import settings_env_keys
from ouroboros.test_environment import isolated_environment, settings_keys
from tests._private_scratch import qualifying_home
from tests._shared import suite_python
from tests.group_run import kill_survivors, run_in_group
from concurrent.futures import ThreadPoolExecutor

REPO = Path(__file__).resolve().parents[1]


def test_pytest_cache_belongs_to_session_boundary(pytestconfig):
    from tests.conftest import _PYTEST_ROOT

    assert Path(pytestconfig.cache._cachedir).is_relative_to(_PYTEST_ROOT)


def test_static_settings_scrub_covers_runtime_vocabulary():
    assert set(settings_env_keys()) <= settings_keys()


def test_isolation_keeps_the_platform_default_text_encoding(tmp_path):
    """UTF-8 mode forced onto every child would hide the cp1252 bugs Windows CI
    catches; isolation is about roots, never about the interpreter's encoding."""
    env = isolated_environment(tmp_path, REPO, source={})
    assert "PYTHONUTF8" not in env and "PYTHONIOENCODING" not in env
    gate = _preflight_env(tmp_path / "data", tmp_path / "repo")
    assert "PYTHONUTF8" not in gate and "PYTHONIOENCODING" not in gate


def test_gate_runs_share_the_hosts_package_cache_and_browser_folder_while_isolation_stays_private(tmp_path, monkeypatch):
    """A gate reuses one uv cache and one browser folder (the host's settings, else the data root's own
    ``package-downloads/uv`` and ``playwright-browsers``); plain ``isolated_environment`` stays disposable."""
    from ouroboros.workspace_preflight import package_downloads_root

    data = tmp_path / "live-data"
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    monkeypatch.delenv("UV_CACHE_DIR", raising=False)
    monkeypatch.delenv("PLAYWRIGHT_BROWSERS_PATH", raising=False)
    plain = isolated_environment(tmp_path / "plain", REPO, source={"UV_CACHE_DIR": "/host/uv"})
    assert plain["UV_CACHE_DIR"] == str((tmp_path / "plain").resolve() / "cache" / "uv")
    assert "PLAYWRIGHT_BROWSERS_PATH" not in plain
    first, second = (_preflight_env(tmp_path / name, tmp_path / "repo", create=False) for name in ("run-1", "run-2"))
    for gate in (first, second):
        assert gate["UV_CACHE_DIR"] == str(package_downloads_root(data) / "uv")
        assert gate["PLAYWRIGHT_BROWSERS_PATH"] == str(data / "playwright-browsers")
    assert first["PIP_CACHE_DIR"] != second["PIP_CACHE_DIR"], "every other writable path stays per run"
    assert not (data / "package-downloads").exists() and not (data / "playwright-browsers").exists()
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "host-uv"))  # not a directory yet: no valid host cache
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", "0")  # Playwright's bundled-browsers convention passes through
    gate = _preflight_env(tmp_path / "run-3", tmp_path / "repo", create=False)
    assert (gate["UV_CACHE_DIR"], gate["PLAYWRIGHT_BROWSERS_PATH"]) == (str(package_downloads_root(data) / "uv"), "0")
    (tmp_path / "host-uv").mkdir()
    (tmp_path / "host-browsers").mkdir()
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(tmp_path / "host-browsers"))
    gate = _preflight_env(tmp_path / "run-4", tmp_path / "repo", create=False)
    assert (gate["UV_CACHE_DIR"], gate["PLAYWRIGHT_BROWSERS_PATH"]) == (str(tmp_path / "host-uv"),
                                                                        str(tmp_path / "host-browsers"))


def test_chromium_download_staging_uses_disposable_temp(tmp_path):
    env = isolated_environment(tmp_path, REPO, source={"MAC_CHROMIUM_TMPDIR": "/owner-temp"})
    assert env["MAC_CHROMIUM_TMPDIR"] == env["TMPDIR"]
    assert Path(env["MAC_CHROMIUM_TMPDIR"]).is_relative_to(tmp_path)
    assert Path(env["MAC_CHROMIUM_TMPDIR"]).is_dir()


# ---- the private scratch home (#4093): host-side judgment on this test's own folders; no socket here ----

POSIX = pytest.mark.skipif(os.name != "posix", reason="the private scratch home is a macOS and Linux path")


@POSIX
def test_the_os_ephemeral_families_are_refused_by_name_component_wise_and_through_aliases(tmp_path, monkeypatch):
    """``ephemeral_ancestor``: every known OS-managed root and its component-wise containment (a ``/tmporary``
    folder is no OS root) name the family, so does a symlink alias of one; a sibling outside them names none. Reads
    only. Configured so the ambient ``/tmp`` (this run's own root) and temp variables can neither satisfy nor spoil it:
    the variables are unset, and the alias and "outside" cases use a synthetic family below ``tmp_path``."""
    for variable in test_environment.OS_TEMP_VARIABLES:
        monkeypatch.delenv(variable, raising=False)
    osfamilies = test_environment.OS_EPHEMERAL_ROOTS
    assert osfamilies == (test_environment.Path("/tmp"), test_environment.Path("/var/tmp"),
                          test_environment.Path("/run"), test_environment.Path("/var/run"),
                          test_environment.Path("/var/folders"))
    for root in osfamilies:
        assert f"is under the OS-managed root {root}" in test_environment.ephemeral_ancestor(root / "home")
        assert test_environment.ephemeral_ancestor(root.parent / (root.name + "orary")) == ""
    family = tmp_path / "family"
    family.mkdir()
    monkeypatch.setattr(test_environment, "OS_EPHEMERAL_ROOTS", (family,))  # the real roots, ambient /tmp included, set aside
    alias = tmp_path / "alias"
    alias.symlink_to(family, target_is_directory=True)
    found = test_environment.ephemeral_ancestor(alias / "home")
    assert "is under the OS-managed root" in found and found.endswith("family")
    assert "is the OS-managed root" in test_environment.ephemeral_ancestor(family)  # the folder itself, not only below it
    assert test_environment.ephemeral_ancestor(tmp_path / "plain" / "home") == ""


@POSIX
def test_a_temp_variable_vetoes_only_its_own_absolute_folder_component_wise_and_never_slash(tmp_path, monkeypatch):
    for variable in test_environment.OS_TEMP_VARIABLES:
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setattr(test_environment, "OS_EPHEMERAL_ROOTS", ())  # the ambient /tmp can neither satisfy nor spoil a case
    named, other = tmp_path / "named", tmp_path / "named-not"
    named.mkdir()
    other.mkdir()
    for variable in test_environment.OS_TEMP_VARIABLES:
        monkeypatch.setenv(variable, str(named))
        assert f"is under ${variable} " in test_environment.ephemeral_ancestor(named / "home")
        assert f"is ${variable} " in test_environment.ephemeral_ancestor(named)  # the folder itself
        assert test_environment.ephemeral_ancestor(other / "home") == ""  # a sibling sharing its name prefix
        for unfit in ("/", "relative/tmp", ""):  # ``/`` is every path's ancestor: no family; the others name no folder
            monkeypatch.setenv(variable, unfit)
            assert test_environment.ephemeral_ancestor(named / "home") == ""
        monkeypatch.delenv(variable)


@POSIX
def test_an_issued_scratch_passes_the_posix_owner_mode_check_only_when_every_existing_component_through_w_was_read(tmp_path):
    problem = test_environment.issued_scratch_problem
    scratch = tmp_path / ".obs-abcdefgh" / "w"
    scratch.mkdir(parents=True)
    for folder in (scratch.parent, scratch):
        os.chmod(folder, 0o700)
    assert not problem(scratch) or not problem(scratch).startswith(str(tmp_path))  # at most what the OS keeps above
    assert problem(scratch / "x") == f"{scratch / 'x'} does not exist"  # selection may allow a leaf not made yet; a fact may not
    os.chmod(scratch, 0o770)
    assert problem(scratch).startswith(str(scratch))  # ``w`` itself decides, nearest first
    os.chmod(scratch, 0o700)
    os.chmod(scratch.parent, 0o707)
    assert problem(scratch).startswith(str(scratch.parent))  # then its container
    os.chmod(scratch.parent, 0o700)
    (tmp_path / "link").symlink_to(scratch, target_is_directory=True)
    assert problem(tmp_path / "link").startswith(str(tmp_path / "link"))  # a link is no private directory
    assert problem("relative/.obs-abcdefgh/w") == "relative/.obs-abcdefgh/w is not an absolute path"


@POSIX
def test_a_qualifying_home_is_judged_by_reading_only_and_elsewhere_nothing_changes(tmp_path, monkeypatch):
    home = qualifying_home(tmp_path, monkeypatch)
    assert test_environment.private_scratch_home() == home and test_environment.private_scratch_problem(home) == ""
    assert list(home.iterdir()) == []  # a pure read makes nothing, not even a parent
    monkeypatch.setattr(test_environment.sys, "platform", "win32")  # no such placement there: the platform default as before
    assert test_environment.private_scratch_home() is None
    assert test_environment.private_scratch_problem(None) == "no home directory"


@POSIX
@pytest.mark.parametrize("case", ["too-long-for-the-socket", "git-home", "group-writable-home", "root-directory",
                                  "unreadable-git-probe"])
def test_every_home_that_does_not_qualify_says_why_and_is_left_alone(tmp_path, monkeypatch, case):
    home = qualifying_home(tmp_path, monkeypatch)
    if case == "too-long-for-the-socket":
        monkeypatch.setattr(test_environment, "SUN_PATH", 104)  # this synthetic home is far over the real 21 bytes
        expected = "bytes, over the"
    elif case == "git-home":
        (home / ".git").mkdir()
        expected = "inside the Git working tree"
    elif case == "group-writable-home":
        monkeypatch.undo()  # the real chain judgment, nearest first: this home decides before anything above it
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setattr(test_environment, "SUN_PATH", 4096)
        monkeypatch.setattr(test_environment, "ephemeral_ancestor", lambda _path: "")
        os.chmod(home, 0o775)
        expected = f"{home} is not a directory only root or you can write"
    elif case == "root-directory":
        home, expected = Path("/"), "no home directory"
    else:
        def unreadable(_path):  # Python 3.10 ``Path.exists`` raises PermissionError on an unreadable directory
            raise PermissionError("unreadable")

        monkeypatch.setattr(test_environment, "git_ancestor", unreadable)
        expected = "cannot be read (PermissionError)"
    assert expected in test_environment.private_scratch_problem(home)
    if home != Path("/"):
        assert [entry.name for entry in home.iterdir() if entry.name != ".git"] == []


@POSIX
@pytest.mark.parametrize("limit, room", [(104, 21), (108, 25)], ids=["macos", "linux"])
def test_the_home_must_leave_the_deepest_nested_socket_its_bytes(monkeypatch, limit, room):
    """82 bytes below the home (``SOCKET_LAYOUT``), the NUL included, counted in BYTES: a UTF-8 name is wider than its letters."""
    monkeypatch.setattr(test_environment, "SUN_PATH", limit)
    monkeypatch.setattr(test_environment, "git_ancestor", lambda _path: None)
    monkeypatch.setattr(test_environment, "unsafe_ancestor", lambda _path: "")  # only the width is asked here
    monkeypatch.setattr(test_environment, "ephemeral_ancestor", lambda _path: "")
    problem = test_environment.private_scratch_problem
    scratch_suffix = f"/{test_environment.PRIVATE_SCRATCH_PREFIX}12345678/{test_environment.SCRATCH_WORKSPACE}"
    nested_tmpdir_suffix = "/ob-12345678.noindex/p12345678/tmp"
    listener_suffix = "/pymp-12345678/listener-12345678"
    assert test_environment.SOCKET_LAYOUT == scratch_suffix + nested_tmpdir_suffix + listener_suffix
    assert len(os.fsencode(test_environment.SOCKET_LAYOUT)) == 82 == limit - 1 - room
    assert problem(Path("/" + "a" * (room - 1))) == ""
    assert f"is {room + 1} bytes, over the {room}" in problem(Path("/" + "a" * room))
    wide = Path("/" + "é" * (room // 2 + 1))  # fewer letters than the room, more bytes than it
    assert len(str(wide)) <= room and f"is {len(os.fsencode(str(wide)))} bytes" in problem(wide)


@POSIX
def test_ephemeral_ancestor_catches_case_insensitive_aliases_by_identity_and_preserves_distinct_dirs_and_io_fallback(
    tmp_path, monkeypatch
):
    for variable in test_environment.OS_TEMP_VARIABLES:
        monkeypatch.delenv(variable, raising=False)
    base = tmp_path.resolve()
    named_root, alias_root, other_root, broken_root = base / "Named", base / "named", base / "other", base / "broken"
    meta = {
        named_root: SimpleNamespace(st_mode=stat.S_IFDIR | 0o700, st_dev=-1, st_ino=42),
        alias_root: SimpleNamespace(st_mode=stat.S_IFDIR | 0o700, st_dev=-1, st_ino=42),
        other_root: SimpleNamespace(st_mode=stat.S_IFDIR | 0o700, st_dev=-1, st_ino=43),
    }
    real_stat = os.stat

    def fake_stat(target, *args, **kwargs):
        if isinstance(target, (str, os.PathLike)):
            candidate = Path(target)
            if candidate == broken_root:
                raise PermissionError("unreadable")
            if candidate in meta:
                return meta[candidate]
        return real_stat(target, *args, **kwargs)

    monkeypatch.setattr(os, "stat", fake_stat)
    monkeypatch.setattr(test_environment, "OS_EPHEMERAL_ROOTS", (named_root,))
    assert f"is under the OS-managed root {named_root}" in test_environment.ephemeral_ancestor(alias_root / "home")
    assert f"is the OS-managed root {named_root}" in test_environment.ephemeral_ancestor(alias_root)
    assert test_environment.ephemeral_ancestor(other_root / "home") == ""
    assert "cannot be read (PermissionError)" in test_environment.ephemeral_ancestor(broken_root / "home")
    monkeypatch.setattr(test_environment, "OS_EPHEMERAL_ROOTS", (broken_root,))
    assert "cannot be read (PermissionError)" in test_environment.ephemeral_ancestor(other_root / "home")
    monkeypatch.setattr(test_environment, "OS_EPHEMERAL_ROOTS", ())
    monkeypatch.setenv("TMPDIR", str(named_root))
    assert f"is under $TMPDIR {named_root}" in test_environment.ephemeral_ancestor(alias_root / "home")


@POSIX
def test_non_utf8_home_is_ineligible_for_new_private_scratch_and_falls_back_to_shared_parent(tmp_path, monkeypatch):
    from ouroboros.session_scratch_allocation import prepare_session_scratch

    bad_home = Path("/u\udc80")
    monkeypatch.setattr(test_environment, "SUN_PATH", 4096)
    problem = test_environment.private_scratch_problem(bad_home)
    assert "UTF-8" in problem and problem.encode("utf-8")
    shared = tmp_path / "shared"
    shared.mkdir()
    monkeypatch.setattr(test_environment, "private_scratch_home", lambda: bad_home)
    monkeypatch.setattr(test_environment, "session_scratch_parent", lambda: shared)
    record = tmp_path / "owner" / "scratch.json"
    record.parent.mkdir()
    workspace = prepare_session_scratch(record, tmp_path / "exec", private=True)
    assert workspace.parent.parent == shared.resolve()
    assert workspace.parent.name.startswith("obs-") and workspace.is_dir() and record.is_file()


@POSIX
def test_a_private_ancestor_is_closed_to_group_and_others_a_sticky_bit_does_not_excuse_it_and_the_nearest_decides(tmp_path):
    inner = tmp_path / "a" / "b"
    inner.mkdir(parents=True)
    for folder in (tmp_path / "a", inner):
        os.chmod(folder, 0o700)
    unsafe = test_environment.unsafe_ancestor
    for mode in (0o1777, 0o775, 0o757):  # anyone, sticky or not; group; others
        os.chmod(inner.parent, mode)
        assert str(inner.parent) in unsafe(inner / "not-yet")  # a missing leaf is skipped; this folder is the nearest
    os.chmod(inner.parent, 0o700)
    (tmp_path / "link").symlink_to(inner, target_is_directory=True)
    assert str(tmp_path / "link") in unsafe(tmp_path / "link" / "not-yet")  # a link is no private directory
    found = unsafe(inner)
    assert not found or not found.startswith(str(tmp_path))  # at most what the OS keeps above this test's folders


_WRITE_ROOTS = """
import json, os, pathlib
from ouroboros import config
from supervisor import update_merge
roots = [config.DATA_DIR, pathlib.Path(config.get_subagent_projects_root()),
         pathlib.Path(config.get_subagent_worktree_root()), pathlib.Path(config.get_deliverables_root()),
         config.APP_ROOT, pathlib.Path.home(), pathlib.Path(os.environ['PYTHONUSERBASE'])]
for root in roots:
    root.mkdir(parents=True, exist_ok=True)
    (root / 'probe').write_text('test-only')
config.save_settings({'TOTAL_BUDGET': 0})
update_merge._log_supervisor({'type': 'isolation_probe'})
print(json.dumps([str(root) for root in roots]))
"""


def test_preflight_children_and_concurrent_runs_leave_owner_sentinels_untouched(tmp_path, monkeypatch):
    monkeypatch.setattr("site.ENABLE_USER_SITE", False)  # a gate's copy this session may read: not this test's to write
    owner = tmp_path / "owner"
    sentinels = []
    for name in ("data", "projects", "worktrees", "Deliverables", "home", "app", "userbase"):
        path = owner / name / "sentinel"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"unchanged")
        sentinels.append(path)
    for key, name in (("HOME", "home"), ("OUROBOROS_APP_ROOT", "app"),
                      ("OUROBOROS_DATA_DIR", "data"), ("OUROBOROS_SUBAGENT_PROJECTS_ROOT", "projects"),
                      ("OUROBOROS_SUBAGENT_WORKTREE_ROOT", "worktrees"),
                      ("OUROBOROS_DELIVERABLES_ROOT", "Deliverables"), ("PYTHONUSERBASE", "userbase")):
        monkeypatch.setenv(key, str(owner / name))
    monkeypatch.setenv("OUROBOROS_MANAGED_BY_LAUNCHER", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-secret")
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "https://invalid.example")
    before = {path.relative_to(owner): path.read_bytes() for path in sentinels}

    def run(number):
        root = tmp_path / f"run-{number}"
        env = _preflight_env(root, REPO)
        assert not {"OPENAI_API_KEY", "OPENAI_COMPATIBLE_BASE_URL", "OUROBOROS_MANAGED_BY_LAUNCHER"} & env.keys()
        result = subprocess.run([sys.executable, "-c", _WRITE_ROOTS], cwd=REPO, env=env,
                                text=True, capture_output=True, timeout=120)
        assert result.returncode == 0, result.stderr
        paths = json.loads(result.stdout.splitlines()[-1])
        assert all(Path(path).is_relative_to(root) for path in paths)
        assert (root / "data" / "settings.json").is_file()
        assert (root / "data" / "logs" / "supervisor.jsonl").is_file()
        return set(paths)

    with ThreadPoolExecutor(max_workers=2) as executor:
        first, second = executor.map(run, range(2))
    assert first.isdisjoint(second)
    assert {path.relative_to(owner): path.read_bytes() for path in owner.rglob("*") if path.is_file()} == before


def test_scrubbed_child_reinjects_roots_but_preserves_explicit_synthetic_home(tmp_path):
    from tests.conftest import _isolated_child_env, _PYTEST_DEFAULTS

    env = _isolated_child_env({})
    for key in ("HOME", "OUROBOROS_APP_ROOT", "OUROBOROS_SUBAGENT_PROJECTS_ROOT",
                "OUROBOROS_SUBAGENT_WORKTREE_ROOT", "OUROBOROS_DELIVERABLES_ROOT",
                "PYTHONPYCACHEPREFIX", "PYTHONUSERBASE"):
        assert env[key] == _PYTEST_DEFAULTS[key]
    empty = _isolated_child_env({key: "" for key in _PYTEST_DEFAULTS})
    for key in ("OUROBOROS_DATA_DIR", "OUROBOROS_SETTINGS_PATH", "OUROBOROS_APP_ROOT",
                "OUROBOROS_SUBAGENT_PROJECTS_ROOT", "OUROBOROS_SUBAGENT_WORKTREE_ROOT",
                "OUROBOROS_DELIVERABLES_ROOT", "PYTHONUSERBASE"):
        assert empty[key] == _PYTEST_DEFAULTS[key]
    assert empty["PYTHONDONTWRITEBYTECODE"] == empty["PYTHONPYCACHEPREFIX"] == ""
    selected = tmp_path / "synthetic-home"
    env = _isolated_child_env({"HOME": str(selected), "USERPROFILE": str(selected),
                               "OUROBOROS_DELIVERABLES_ROOT": str(tmp_path / "explicit")})
    assert env["HOME"] == str(selected)
    assert "OUROBOROS_SUBAGENT_PROJECTS_ROOT" not in env
    assert "OUROBOROS_SUBAGENT_WORKTREE_ROOT" not in env
    assert env["OUROBOROS_DELIVERABLES_ROOT"] == str(tmp_path / "explicit")


def test_git_discovery_cannot_escape_to_an_ancestor_checkout(tmp_path, monkeypatch):
    from ouroboros.workspace_admission import validate_workspace_root, WorkspaceRootError

    ancestor = tmp_path / "ancestor"
    ancestor.mkdir()
    subprocess.run(["git", "init", str(ancestor)], check=True, capture_output=True)
    root = ancestor / "test-boundary"
    env = isolated_environment(root, REPO)
    result = subprocess.run(["git", "rev-parse", "--show-toplevel"],
                            cwd=root / "tmp", env=env, capture_output=True)
    assert result.returncode != 0
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(root))
    assert validate_workspace_root(root / "tmp", system_repo_dir=REPO,
                                   drive_root=root / "data") == root / "tmp"
    (root / "tmp" / ".git").write_text("invalid git metadata", encoding="utf-8")
    with pytest.raises(WorkspaceRootError, match="could not be resolved"):
        validate_workspace_root(root / "tmp", system_repo_dir=REPO, drive_root=root / "data")
    (root / "tmp" / ".git").unlink()
    own = root / "tmp" / "own"
    subprocess.run(["git", "init", str(own)], env=env, check=True, capture_output=True)
    result = subprocess.run(["git", "rev-parse", "--show-toplevel"],
                            cwd=own, env=env, check=True, capture_output=True, text=True)
    assert Path(result.stdout.strip()).resolve() == own.resolve()


def test_an_isolated_shell_keeps_the_bundled_gits_helper_paths_and_no_other_git_setting(tmp_path, monkeypatch):
    """When the bundled POSIX Git (``git-standalone/bin/git``) is first on PATH, isolated_environment
    restores only its own GIT_EXEC_PATH and GIT_TEMPLATE_DIR while still scrubbing every other GIT_*
    override. Uses inert non-executable files and in-memory os.access interception."""
    bundled = tmp_path / "bundle" / "git-standalone"
    bundled_git = bundled / "bin" / "git"
    bundled_git.parent.mkdir(parents=True)
    bundled_git.write_text("inert git placeholder", encoding="utf-8")
    (bundled / "libexec" / "git-core").mkdir(parents=True)
    (bundled / "share" / "git-core" / "templates").mkdir(parents=True)

    system_git = tmp_path / "system" / "bin" / "git"
    system_git.parent.mkdir(parents=True)
    system_git.write_text("inert system git", encoding="utf-8")

    incomplete = tmp_path / "incomplete" / "git-standalone"
    incomplete_git = incomplete / "bin" / "git"
    incomplete_git.parent.mkdir(parents=True)
    incomplete_git.write_text("inert mingit or incomplete", encoding="utf-8")

    real_access = os.access
    fixture_gits = {bundled_git, system_git, incomplete_git}
    monkeypatch.setattr(
        os, "access",
        lambda path, mode, *a, **kw: (
            True if mode == os.X_OK and Path(path) in fixture_gits else real_access(path, mode, *a, **kw)
        ),
    )

    foreign = {
        "GIT_DIR": "/foreign/.git",
        "GIT_WORK_TREE": "/foreign/work",
        "GIT_AUTHOR_NAME": "Owner",
        "GIT_EXEC_PATH": "/forged/exec",
        "GIT_TEMPLATE_DIR": "/forged/templates",
    }
    bundled_env = isolated_environment(
        tmp_path / "iso-bundled", REPO,
        source={**foreign, "PATH": os.pathsep.join([str(bundled / "bin"), str(system_git.parent)])},
    )
    resolved_bundled = bundled.resolve()
    assert bundled_env["GIT_EXEC_PATH"] == str(resolved_bundled / "libexec" / "git-core")
    assert bundled_env["GIT_TEMPLATE_DIR"] == str(resolved_bundled / "share" / "git-core" / "templates")
    for dropped in ("GIT_DIR", "GIT_WORK_TREE", "GIT_AUTHOR_NAME"):
        assert dropped not in bundled_env
    assert bundled_env["GIT_CONFIG_NOSYSTEM"] == "1"
    assert bundled_env["GIT_CONFIG_GLOBAL"] == os.devnull
    assert bundled_env["GIT_OPTIONAL_LOCKS"] == "0"

    system_first_env = isolated_environment(
        tmp_path / "iso-system", REPO,
        source={**foreign, "PATH": os.pathsep.join([str(system_git.parent), str(bundled / "bin")])},
    )
    assert "GIT_EXEC_PATH" not in system_first_env and "GIT_TEMPLATE_DIR" not in system_first_env
    assert "GIT_DIR" not in system_first_env

    no_helpers_env = isolated_environment(
        tmp_path / "iso-incomplete", REPO,
        source={**foreign, "PATH": str(incomplete / "bin")},
    )
    assert "GIT_EXEC_PATH" not in no_helpers_env and "GIT_TEMPLATE_DIR" not in no_helpers_env

    empty_path_env = isolated_environment(tmp_path / "iso-empty", REPO, source={**foreign, "PATH": ""})
    assert "GIT_EXEC_PATH" not in empty_path_env and "GIT_TEMPLATE_DIR" not in empty_path_env

    # A test copy's own Git calls (tests/candidate_checkout.py; its --no-local clone starts git-upload-pack by name)
    # scrub GIT_* the same way and keep the same two paths, with the copy as the only Git a bare git runs.
    from types import SimpleNamespace

    from tests import candidate_checkout

    passed: list[dict] = []

    def run(argv, **kwargs):  # in memory: no Git runs
        passed.append(kwargs["env"])
        return SimpleNamespace(returncode=0, stdout=b"")

    monkeypatch.setattr(candidate_checkout.subprocess, "run", run)
    for name, value in foreign.items():
        monkeypatch.setenv(name, value)
    for first in (bundled / "bin", system_git.parent):
        monkeypatch.setenv("PATH", str(first))
        candidate_checkout._git(tmp_path, "clone", "--no-local", "--no-checkout", "--", "source", "target")
    only_bundled, system_first = passed
    assert only_bundled["GIT_EXEC_PATH"] == str(resolved_bundled / "libexec" / "git-core")
    assert only_bundled["GIT_TEMPLATE_DIR"] == str(resolved_bundled / "share" / "git-core" / "templates")
    assert "GIT_EXEC_PATH" not in system_first and "GIT_TEMPLATE_DIR" not in system_first
    for env in passed:
        assert not {"GIT_DIR", "GIT_WORK_TREE", "GIT_AUTHOR_NAME"} & set(env)
        assert env["GIT_CONFIG_GLOBAL"] == os.devnull and env["GIT_CONFIG_NOSYSTEM"] == "1"


def test_boundary_is_established_before_runtime_imports_in_nested_collection(tmp_path):
    root = tmp_path / "boundary"
    env = isolated_environment(root, REPO)
    result = subprocess.run([suite_python(), "-c", "import tests.conftest\n" + _WRITE_ROOTS],
                            cwd=REPO, env=env, text=True, capture_output=True, timeout=120)
    assert result.returncode == 0, result.stderr
    paths = json.loads(result.stdout.splitlines()[-1])
    assert all(Path(path).is_relative_to(root) for path in paths)


def test_safe_test_refuses_a_disposable_root_inside_the_checkout(tmp_path):
    """A nested root is not disposable: git walks up from it into THIS working tree."""
    launcher = [sys.executable, "-I", "-S", str(REPO / "scripts" / "safe_test.py")]
    probe = [str(sys.executable), "-c", "print('boundary ran')"]

    refused = subprocess.run(launcher + ["--temp-parent", str(REPO / "build"), "--"] + probe,
                             cwd=REPO, text=True, capture_output=True, timeout=120)
    assert refused.returncode == 2, refused.stdout
    assert "outside the repository working tree" in refused.stderr
    assert "boundary ran" not in refused.stdout

    accepted = subprocess.run(launcher + ["--temp-parent", str(tmp_path), "--"] + probe,
                              cwd=REPO, text=True, capture_output=True, timeout=120)
    assert accepted.returncode == 0, accepted.stderr
    assert "boundary ran" in accepted.stdout

    # Any enclosing checkout is the same hazard, not only this one.
    outer = tmp_path / "outer-checkout"
    subprocess.run(["git", "init", str(outer)], check=True, capture_output=True)
    (outer / "nested").mkdir()
    before = sorted(path.name for path in (outer / "nested").iterdir())
    refused = subprocess.run(launcher + ["--temp-parent", str(outer / "nested"), "--"] + probe,
                             cwd=REPO, text=True, capture_output=True, timeout=120)
    assert refused.returncode == 2, refused.stdout
    assert "must not be inside a Git working tree" in refused.stderr
    assert sorted(path.name for path in (outer / "nested").iterdir()) == before == []


def test_safe_test_retains_its_new_root_and_keeps_the_command_status(tmp_path):
    """Unknown command data remains even after reap; only declared scratch is released."""
    launcher = [sys.executable, "-I", "-S", str(REPO / "scripts" / "safe_test.py")]
    probe = [sys.executable, "-c", "import os, pathlib, sys; "
             "pathlib.Path(os.environ['HOME'], 'probe').write_text('kept'); "
             "print(os.environ['OUROBOROS_TEST_TEMP_ROOT']); sys.exit(7)"]
    result = subprocess.run(launcher + ["--temp-parent", str(tmp_path), "--"] + probe,
                            cwd=REPO, text=True, capture_output=True, timeout=120)
    assert result.returncode == 7, result.stderr  # The command's own status, retention is not failure.
    retained = [line.split(" ", 1)[1] for line in result.stderr.splitlines()
                if line.startswith("SAFE_TEST_RETAINED ")]
    assert len(retained) == 1, result.stderr
    root = Path(retained[0])
    assert root.parent == tmp_path.resolve() and root.name.startswith("ob-")
    # Spotlight skips everything below it (fake app bundles among the fixtures), and it stays short:
    # nested in a session's /tmp/obs-* scratch, a pool listener below it still fits AF_UNIX's 104 bytes.
    assert root.name.endswith(".noindex") and len(root.name) == len("ob-12345678.noindex")
    assert (root / "home" / "probe").read_text() == "kept"
    # Handed down so each pytest controller claims its own basetemp beneath it.
    assert Path(result.stdout.splitlines()[-1]) == root


def test_safe_test_keeps_the_ci_sshd_requirement_without_allowing_other_ouroboros_vars(tmp_path):
    command = [sys.executable, "-c", "import os; assert os.environ.get('OUROBOROS_REQUIRE_REAL_SSHD') == '1'; "
               "assert 'OUROBOROS_UNKNOWN_TEST_SENTINEL' not in os.environ"]
    result = subprocess.run(_LAUNCHER + ["--temp-parent", str(tmp_path), "--"] + command,
                            cwd=REPO, env={**os.environ, "OUROBOROS_REQUIRE_REAL_SSHD": "1",
                                           "OUROBOROS_UNKNOWN_TEST_SENTINEL": "not allowed"},
                            text=True, capture_output=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


def test_a_session_under_an_owner_keeps_the_runs_prefix_and_collects_with_gc_paused(tmp_path):
    """Under an owner root (safe_test, the gate) every session reads and hands on the OWNER's warmed bytecode
    prefix (a prefix of its own would start cold), while bare pytest keeps one under its own session root; and
    the conftest collects with the cyclic collector paused, freezing the collected tree afterwards."""
    owner = tmp_path / "owner"
    env = isolated_environment(owner, REPO)
    script = "import json, os, sys, tests.conftest; print(json.dumps([sys.pycache_prefix, os.environ['PYTHONPYCACHEPREFIX']]))"
    owned = subprocess.run([suite_python(), "-c", script], cwd=REPO, env={**env, "OUROBOROS_TEST_TEMP_ROOT": str(owner)},
                           text=True, capture_output=True, timeout=120)
    assert owned.returncode == 0, owned.stderr
    assert json.loads(owned.stdout.splitlines()[-1]) == [env["PYTHONPYCACHEPREFIX"]] * 2
    bare = subprocess.run([suite_python(), "-c", script], cwd=REPO, env=env, text=True, capture_output=True, timeout=120)
    assert bare.returncode == 0, bare.stderr
    prefix, handed = json.loads(bare.stdout.splitlines()[-1])
    assert prefix == handed and prefix != env["PYTHONPYCACHEPREFIX"] and prefix.endswith("pycache.noindex")
    suite, witness = tmp_path / "suite", tmp_path / "gc-at-collection.txt"
    (suite / "tests").mkdir(parents=True)
    (suite / "tests" / "test_gc.py").write_text(
        f"import gc, pathlib\npathlib.Path({str(witness)!r}).write_text(str(gc.isenabled()))\n"
        "def test_after_collection():\n    assert gc.isenabled() and gc.get_freeze_count() > 0\n", encoding="utf-8")
    run = subprocess.run([suite_python(), "-m", "pytest", "-p", "tests.conftest", "--rootdir", str(suite), "--confcutdir",
                          str(suite), "-o", "addopts=", "-q", "-p", "no:cacheprovider", str(suite / "tests")],
                         cwd=REPO, env={**env, "OUROBOROS_TEST_TEMP_ROOT": str(owner)}, text=True, capture_output=True,
                         timeout=180)
    assert run.returncode == 0, run.stdout + run.stderr
    assert witness.read_text(encoding="utf-8") == "False"


# The command keeps a child in a session of its own, as tests/group_run.py keeps node's runner.
# It records the SIGTERM it gets; an "obedient" command then exits, a "stubborn" one keeps running,
# so only the SIGKILL that follows can stop it.
_TREE = """\
import os, pathlib, signal, subprocess, sys, time
own = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"], **own)
def term(*_):
    pathlib.Path(sys.argv[1] + ".term").write_text("TERM")
    if sys.argv[2] == "obedient":
        os._exit(0)
if os.name != "nt":
    signal.signal(signal.SIGTERM, term)
pathlib.Path(sys.argv[1]).write_text(f"{os.getpid()} {child.pid}")
time.sleep(600)
"""
_LAUNCHER = [sys.executable, "-I", "-S", str(REPO / "scripts" / "safe_test.py")]


def _final_root(stderr):
    """Exactly one final line names the launcher's root, and it is the last one."""
    lines = stderr.splitlines()
    final = [line for line in lines if line.startswith(("SAFE_TEST_RETAINED ", "SAFE_TEST_RELEASED "))]
    assert len(final) == 1 and lines[-1] == final[0], stderr
    return final[0].split(" ", 1)


def _recorded_tree(path, within=30.0):
    deadline = time.monotonic() + within
    while not (path.exists() and len(path.read_text(encoding="utf-8").split()) == 2):
        assert time.monotonic() < deadline, "the command never recorded its tree"
        time.sleep(0.05)
    return [int(pid) for pid in path.read_text(encoding="utf-8").split()]


def test_safe_test_timeout_stops_the_whole_tree_and_exits_124(tmp_path):
    """The deadline reaches a child outside the command's group and a command deaf to SIGTERM."""
    pids = tmp_path / "pids"
    result = run_in_group(_LAUNCHER + ["--temp-parent", str(tmp_path), "--timeout", "3", "--",
                                       sys.executable, "-c", _TREE, str(pids), "stubborn"], cwd=REPO, timeout=120)
    survivors = kill_survivors(_recorded_tree(pids))
    assert result.returncode == 124, result.stderr
    assert "SAFE_TEST_TIMEOUT after 3s" in result.stderr
    # Teardown was confirmed, so the declared scratch went even on this red outcome.
    assert _final_root(result.stderr)[0] == "SAFE_TEST_RELEASED", result.stderr
    if sys.platform != "win32":  # the graceful SIGTERM came before the SIGKILL that stopped it
        assert (tmp_path / "pids.term").read_text(encoding="utf-8") == "TERM"
    assert not survivors


def test_safe_test_timeout_keeps_a_finished_command_status(tmp_path):
    result = run_in_group(_LAUNCHER + ["--temp-parent", str(tmp_path), "--timeout", "60", "--",
                                       sys.executable, "-c", "import sys; sys.exit(7)"], cwd=REPO, timeout=120)
    assert result.returncode == 7, result.stderr
    assert "SAFE_TEST_TIMEOUT" not in result.stderr and _final_root(result.stderr)
    refused = run_in_group(_LAUNCHER + ["--timeout", "0", "--", sys.executable, "-c", "pass"],
                           cwd=REPO, timeout=120)
    assert refused.returncode == 2 and "positive number of seconds" in refused.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.parametrize("stop", ["SIGTERM", "SIGINT"])
def test_safe_test_forwards_interrupt_then_reaps_the_whole_tree(tmp_path, stop):
    """INT lets the root finish; TERM requests tree stop; both reap detached children."""
    stop = getattr(signal, stop)
    pids = tmp_path / "pids"
    launcher = subprocess.Popen(_LAUNCHER + ["--temp-parent", str(tmp_path), "--timeout", "600", "--",
                                             sys.executable, "-c", _TREE, str(pids), "obedient"],
                                cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                start_new_session=True)
    tree = []
    try:
        tree = _recorded_tree(pids)
        os.kill(launcher.pid, stop)
        os.kill(launcher.pid, stop)  # a repeated signal cannot cut the teardown short
        _, stderr = launcher.communicate(timeout=60)
    finally:
        if launcher.poll() is None:
            kill_process_tree(launcher)
            launcher.wait()
        survivors = kill_survivors(tree)  # a launcher that failed to stop the tree must not leave it behind
    assert launcher.returncode == 128 + stop, stderr
    assert _final_root(stderr)[0] == "SAFE_TEST_RELEASED", stderr
    if stop == signal.SIGTERM:
        assert (tmp_path / "pids.term").read_text(encoding="utf-8") == "TERM"
    else:
        assert not (tmp_path / "pids.term").exists(), "Ctrl-C was incorrectly translated to TERM"
    assert not survivors


def _live_conftest():
    return next(module for module in list(sys.modules.values())
                if getattr(module, "__file__", "")
                and Path(module.__file__).as_posix().endswith("tests/conftest.py")
                and hasattr(module, "_guard_test_tree_deletion"))


def _pytest_config(tmp_path, *, policy="all", basetemp=None, worker=False):
    from types import SimpleNamespace

    config = SimpleNamespace(getini=lambda name: policy, option=SimpleNamespace(basetemp=basetemp))
    if worker:
        config.workerinput = {"workerid": "gw0"}
    return config


def test_pytest_is_refused_any_deletion_of_test_trees(tmp_path, monkeypatch):
    conftest = _live_conftest()
    monkeypatch.setattr(conftest, "_SAFE_TEMP_ROOT", "")
    with pytest.raises(pytest.UsageError, match="tmp_path_retention_policy"):
        conftest._guard_test_tree_deletion(_pytest_config(tmp_path, policy="failed"))
    previous = tmp_path / "previous-basetemp"
    (previous / "test_x0").mkdir(parents=True)
    with pytest.raises(pytest.UsageError, match="fresh, never-used path"):
        conftest._guard_test_tree_deletion(_pytest_config(tmp_path, basetemp=str(previous)))
    assert (previous / "test_x0").is_dir()
    # An EMPTY existing directory is refused too: pytest's rm_rf runs on any existing
    # explicit basetemp, and emptiness never proves the process that owns it is gone.
    empty = tmp_path / "empty-basetemp"
    empty.mkdir()
    with pytest.raises(pytest.UsageError, match="already exists"):
        conftest._guard_test_tree_deletion(_pytest_config(tmp_path, basetemp=str(empty)))
    assert empty.is_dir()
    conftest._guard_test_tree_deletion(_pytest_config(tmp_path, basetemp=str(tmp_path / "fresh")))
    # Bare pytest claims one too, beneath its own fresh session root: pytest's numbered
    # basetemp would be subject to tmp_path_retention_count cleanup at exit.
    session_root = tmp_path / "session-root"
    session_root.mkdir()
    monkeypatch.setattr(conftest, "_PYTEST_ROOT", session_root)
    bare = _pytest_config(tmp_path)
    conftest._guard_test_tree_deletion(bare)
    assert bare.option.basetemp == str(session_root / "b0" / "t")
    # Every controller under the launcher claims its own never-used basetemp.
    launcher_root = tmp_path / "launcher-root"
    launcher_root.mkdir()
    monkeypatch.setattr(conftest, "_SAFE_TEMP_ROOT", str(launcher_root))
    first, second = _pytest_config(tmp_path), _pytest_config(tmp_path)
    conftest._guard_test_tree_deletion(first)
    conftest._guard_test_tree_deletion(second)
    assert first.option.basetemp == str(launcher_root / "b0" / "t")
    assert second.option.basetemp == str(launcher_root / "b1" / "t")
    assert not Path(first.option.basetemp).exists()  # pytest creates it; nothing to empty
    worker = _pytest_config(tmp_path, worker=True)
    conftest._guard_test_tree_deletion(worker)
    assert worker.option.basetemp is None


def test_basetemp_dotdot_cannot_delete_an_existing_tree(tmp_path):
    retained = tmp_path / "retained"
    retained.mkdir()
    sentinel = retained / "sentinel"
    sentinel.write_bytes(b"keep")
    spelling = tmp_path / "nonexistent" / ".." / "retained"
    with pytest.raises(pytest.UsageError, match="already exists"):
        _live_conftest()._guard_test_tree_deletion(_pytest_config(tmp_path, basetemp=str(spelling)))
    assert sentinel.read_bytes() == b"keep"


def test_two_sequential_pytest_sessions_under_one_launcher_root_never_share_a_basetemp(tmp_path):
    """scripts/run_tests.py --sequential runs two pytest processes with the SAME env."""
    import os

    launcher_root = tmp_path / "launcher-root"
    launcher_root.mkdir()
    env = {**os.environ, "OUROBOROS_TEST_TEMP_ROOT": str(launcher_root)}
    node = "tests/test_test_environment.py::test_git_discovery_cannot_escape_to_an_ancestor_checkout"
    basetemps = []
    for _pass in range(2):
        result = subprocess.run([sys.executable, "-m", "pytest", node, "-o", "addopts=", "-q"],
                                cwd=REPO, env=env, text=True, capture_output=True, timeout=300)
        assert result.returncode == 0, result.stdout + result.stderr
        line = next(row for row in result.stdout.splitlines() if row.startswith("test session trees retained"))
        basetemps.append(Path(line.rsplit(", ", 1)[-1]))
    assert basetemps == [launcher_root / "b0" / "t", launcher_root / "b1" / "t"]
    # The second session neither reused nor removed the first one's tree.
    for basetemp in basetemps:
        assert basetemp.is_dir(), basetemp


_NODE = "tests/test_test_environment.py::test_git_discovery_cannot_escape_to_an_ancestor_checkout"


_SESSION_PROBE = """
import json, os, pathlib, tempfile

def pytest_sessionstart(session):
    worker = getattr(session.config, "workerinput", {}).get("workerid", "controller")
    record = {"tmpdir": os.environ.get("TMPDIR", ""), "gettempdir": tempfile.gettempdir(),
              "session_root": str(pathlib.Path(os.environ["OUROBOROS_DATA_DIR"]).parent)}
    pathlib.Path(os.environ["SESSION_PROBE_OUT"], worker + ".json").write_text(json.dumps(record))
"""


def _nested_env(**overrides):
    import os

    # The nested run is its own session: when THIS test runs inside an xdist
    # worker, the inherited worker id would make the nested controller write
    # its probe as that worker and the record set would never show "controller".
    dropped = {"OUROBOROS_TEST_TEMP_ROOT", "PYTEST_XDIST_WORKER", "PYTEST_XDIST_TESTRUNUID"}
    env = {key: value for key, value in os.environ.items() if key not in dropped}
    env.update(overrides)
    return env


@pytest.mark.parametrize("mode", ["launcher", "bare"])
def test_every_pytest_process_takes_a_short_sibling_session_root(tmp_path, mode):
    """A real xdist run: workers inherit the controller's TMPDIR, yet none nests beneath it."""
    pytest.importorskip("xdist")
    probe, out, parent = tmp_path / "probe", tmp_path / "out", tmp_path / "parent"
    for path in (probe, out, parent):
        path.mkdir()
    (probe / "session_probe.py").write_text(_SESSION_PROBE, encoding="utf-8")
    # Under the launcher its root is the parent; bare pytest keeps an explicitly chosen TMPDIR.
    selected = {"OUROBOROS_TEST_TEMP_ROOT": str(parent)} if mode == "launcher" else {"TMPDIR": str(parent)}
    # Two real workers are the scenario, so this child is explicitly allocated two slots.
    env = _nested_env(PYTHONPATH=str(probe), SESSION_PROBE_OUT=str(out), OURO_TEST_WORKER_BUDGET="2", **selected)
    result = subprocess.run([sys.executable, "-m", "pytest", _NODE, "-o", "addopts=", "-q",
                             "-n", "2", "-p", "session_probe"],
                            cwd=REPO, env=env, text=True, capture_output=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
    records = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in out.glob("*.json")}
    assert set(records) == {"controller", "gw0", "gw1"}, records
    roots = {Path(record["session_root"]) for record in records.values()}
    assert len(roots) == 3 and {root.parent for root in roots} == {parent}, roots
    for record in records.values():
        expected = str(Path(record["session_root"]) / "tmp") if mode == "launcher" else str(parent)
        assert record["tmpdir"] == record["gettempdir"] == expected, record
        assert len(record["tmpdir"]) <= len(str(parent)) + len("/p12345678/tmp"), record


def test_bare_pytest_with_zero_retention_count_keeps_its_session_tree(tmp_path):
    """pytest's numbered basetemp would delete the CURRENT session tree at exit here."""
    result = subprocess.run([sys.executable, "-m", "pytest", _NODE, "-o", "addopts=", "-q",
                             "-o", "tmp_path_retention_count=0"],
                            cwd=REPO, env=_nested_env(TMPDIR=str(tmp_path)),
                            text=True, capture_output=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
    line = next(row for row in result.stdout.splitlines() if row.startswith("test session trees retained"))
    root = Path(line.split(": ", 1)[1].split(", ")[0])
    assert root.parent == tmp_path, line
    assert (root / "b0" / "t").is_dir(), sorted(root.rglob("*"))[:20]


def test_session_finish_retains_the_session_tree(tmp_path, monkeypatch):
    from types import SimpleNamespace

    conftest = _live_conftest()
    session_root = tmp_path / "session-root"
    (session_root / "data").mkdir(parents=True)
    monkeypatch.setattr(conftest, "_PYTEST_ROOT", session_root)
    monkeypatch.setattr(conftest, "_PYTEST_DATA_DIR", session_root / "data")
    monkeypatch.setattr(conftest, "_mock_pollution_files", lambda root: set())
    session = SimpleNamespace(config=SimpleNamespace(_ouroboros_initial_mock_pollution=set()), exitstatus=0)
    conftest.pytest_sessionfinish(session, 0)
    assert (session_root / "data").is_dir() and session.exitstatus == 0


_RETENTION_PROBE = """
import os
import pytest

@pytest.fixture(autouse=True)
def _manufactured_retention(tmp_path):
    from ouroboros.test_environment import retain_tree
    from tests._shared import retire_synthetic_retention
    held = tmp_path / "held"
    held.mkdir()
    assert retain_tree(held, "probe: stubbed reap")
    yield
    if os.environ["RETENTION_PROBE"] == "retire":
        assert retire_synthetic_retention(held, "probe: stubbed reap")
"""


@pytest.mark.parametrize("mode", ["leave", "retire", "bare"])
def test_a_marker_left_in_a_tests_tmp_path_fails_that_test_under_a_releasing_owner(tmp_path, mode):
    """#1908: one forgotten synthetic marker kept every green battery's whole root. Without an owner
    nobody fails it, and the marker still keeps its folder."""
    from tests._shared import retire_synthetic_retention

    probe, launcher_root = tmp_path / "probe", tmp_path / "launcher-root"
    probe.mkdir()
    launcher_root.mkdir()
    (probe / "retention_probe.py").write_text(_RETENTION_PROBE, encoding="utf-8")
    owner = {"TMPDIR": str(launcher_root)} if mode == "bare" else {"OUROBOROS_TEST_TEMP_ROOT": str(launcher_root)}
    env = _nested_env(PYTHONPATH=str(probe), RETENTION_PROBE=mode, **owner)
    try:
        result = subprocess.run([sys.executable, "-m", "pytest", _NODE, "-o", "addopts=", "-q",
                                 "-p", "retention_probe"],
                                cwd=REPO, env=env, text=True, capture_output=True, timeout=300)
        output = result.stdout + result.stderr
        if mode == "leave":
            assert result.returncode == 1 and "1 passed" in output and "1 error" in output, output
            assert "ERROR at teardown of test_git_discovery_cannot_escape_to_an_ancestor_checkout" in output, output
            assert "left retention in its tmp_path" in output and "held (probe: stubbed reap)" in output, output
            assert "retire_synthetic_retention" in output, output
            assert len(list(launcher_root.glob("b*/t/*/held"))) == 1, "a marker keeps its test's folder"
        else:
            assert result.returncode == 0, output
            assert len(list(launcher_root.glob("**/t/*/held"))) == (mode == "bare"), "a retired marker holds nothing"
    finally:
        for held in launcher_root.glob("**/t/*/held"):
            retire_synthetic_retention(held, "probe: stubbed reap")  # the nested run's manufactured marker


_RELEASE_PROBE = """
import json, multiprocessing, os, pathlib, subprocess, sys, time
import pytest

PYTHON, PIDS = sys.executable, pathlib.Path(os.environ["RELEASE_PROBE_OUT"]).with_suffix(".pids")
LEAVE_A_DESCENDANT = ("import pathlib, subprocess, sys; child = subprocess.Popen([sys.executable, '-c', "
                      "'import time; time.sleep(300)']); pathlib.Path(sys.argv[1]).write_text(str(child.pid))")
seen, session_folders = {}, []


@pytest.fixture(autouse=True)
def _a_folder_with_bytes(request, tmp_path):
    seen[request.node.name] = tmp_path
    (tmp_path / "work").write_text("scratch")


@pytest.fixture(scope="session")
def session_folder(tmp_path_factory):
    session_folders.append(tmp_path_factory.mktemp("session"))
    return session_folders[0]


def test_passed(session_folder):
    assert session_folder.is_dir()


def test_failed():
    assert False


def test_skipped():
    pytest.skip("skipped is not failed")


def test_exited_child():
    subprocess.run([PYTHON, "-c", "pass"], check=True)


def test_live_child():
    subprocess.Popen([PYTHON, "-c", "import time; time.sleep(300)"])


def test_live_multiprocessing_child():
    multiprocessing.get_context("spawn").Process(target=time.sleep, args=(300,), daemon=True).start()


@pytest.mark.skipif(os.name == "nt", reason="no census there: a detached child's folder waits for the run")
def test_detached_child_left_nothing():
    subprocess.run([PYTHON, "-c", "pass"], start_new_session=True, check=True)


@pytest.mark.skipif(os.name == "nt", reason="no census there: a detached child's folder waits for the run")
def test_detached_child_left_a_descendant():
    subprocess.run([PYTHON, "-c", LEAVE_A_DESCENDANT, str(PIDS)], start_new_session=True, check=True)


@pytest.mark.parametrize("case", ["first", "second"])
def test_one_basename_for_two_cases_cut_at_thirty(case):
    pass


def test_zz_witness():
    seen.pop("test_zz_witness")
    cut = {path for name, path in seen.items() if name.startswith("test_one_basename")}
    pathlib.Path(os.environ["RELEASE_PROBE_OUT"]).write_text(json.dumps(
        {**{name: path.exists() for name, path in seen.items()}, "session": session_folders[0].is_dir(),
         "a released number stays spent": len(cut) == 2}))
"""


def test_a_passed_tests_folder_goes_with_its_processes_and_all_others_wait_for_the_runs_proof(tmp_path):
    """Live inside the run: what went, what waits. After it the owner's reap and release take the rest."""
    probe, out = tmp_path / "probe", tmp_path / "out.json"
    probe.mkdir()
    (probe / "test_release_probe.py").write_text(_RELEASE_PROBE, encoding="utf-8")
    env = {**os.environ, "RELEASE_PROBE_OUT": str(out)}
    result = run_in_group(_LAUNCHER + ["--temp-parent", str(tmp_path), "--", suite_python(), "-m", "pytest",
                                       "-p", "tests.conftest", "--rootdir", str(probe), "--confcutdir", str(probe),
                                       "-o", "addopts=", "-q", str(probe)], cwd=REPO, env=env, timeout=120)
    pids = out.with_suffix(".pids")
    survivors = kill_survivors([int(pids.read_text())]) if pids.exists() else []
    assert "1 failed" in result.stdout, result.stdout + result.stderr
    gone = {"test_passed", "test_skipped", "test_exited_child", "test_one_basename_for_two_cases_cut_at_thirty[first]"}
    waiting = {"test_failed", "test_live_child", "test_live_multiprocessing_child", "session", "a released number stays spent"}
    if os.name != "nt":
        gone, waiting = gone | {"test_detached_child_left_nothing"}, waiting | {"test_detached_child_left_a_descendant"}
    present = json.loads(out.read_text(encoding="utf-8"))
    assert {name for name, there in present.items() if there} >= waiting, present
    assert not {name for name, there in present.items() if there} & gone, present
    assert _final_root(result.stderr)[0] == "SAFE_TEST_RELEASED", result.stderr
    assert not survivors
    assert f"{len(gone) + 2} released" in result.stdout, result.stdout  # the second cut name and the witness too
