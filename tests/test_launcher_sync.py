import importlib
import json
import os
import pathlib
import subprocess
import sys
import time
import types
from dataclasses import replace

import pytest

import ouroboros.launcher_bootstrap as bootstrap_module


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
BUILD_REPO_BUNDLE = REPO_ROOT / "scripts" / "build_repo_bundle.py"


# These keys must be scrubbed from every ``build_repo_bundle.py``
# subprocess: GitHub Actions tag-push runs set GITHUB_REF_* globally,
# which otherwise bleeds into temp-repo subprocesses and confuses
# ``_resolve_release_tag``.
_BUILD_BUNDLE_ENV_SCRUB_KEYS = (
    "OUROBOROS_RELEASE_TAG",
    "GITHUB_REF",
    "GITHUB_REF_TYPE",
    "GITHUB_REF_NAME",
)


def _scrubbed_env() -> "dict[str, str]":
    env = dict(os.environ)
    for key in _BUILD_BUNDLE_ENV_SCRUB_KEYS:
        env.pop(key, None)
    return env


def _reload_bootstrap():
    return importlib.reload(bootstrap_module)


def _log_stub():
    return types.SimpleNamespace(
        info=lambda *args, **kwargs: None,
        warning=lambda *args, **kwargs: None,
        error=lambda *args, **kwargs: None,
    )


def _make_context(bundle_dir, repo_dir):
    return bootstrap_module.BootstrapContext(
        bundle_dir=bundle_dir,
        repo_dir=repo_dir,
        data_dir=repo_dir.parent / "data",
        settings_path=repo_dir.parent / "settings.json",
        embedded_python=sys.executable,
        app_version="4.50.0-rc.2",
        hidden_run=subprocess.run,
        save_settings=lambda settings: None,
        log=_log_stub(),
    )


def _run(cmd, *, cwd):
    subprocess.run(cmd, cwd=str(cwd), check=True, capture_output=True, text=True)


def _git_output(cwd, *args):
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.mark.parametrize("redirected", [False, True])
def test_managed_boot_leaves_an_unverified_checkout_and_its_enclosing_repo_alone(tmp_path, monkeypatch, redirected):
    from tests._workspace_git import _git_environment

    clean_env = _git_environment()
    for name in set(os.environ) - set(clean_env):
        monkeypatch.delenv(name)
    for name in ("GIT_CONFIG_GLOBAL", "GIT_CONFIG_NOSYSTEM"):
        monkeypatch.setenv(name, clean_env[name])
    outer = tmp_path / "outer"
    checkout = outer / "app"
    (checkout / ".git").mkdir(parents=True)
    (checkout / "server.py").write_text("# existing body\n", encoding="utf-8")
    _run(["git", "init", "-q"], cwd=outer)
    _run(["git", "config", "user.name", "Parent author"], cwd=outer)
    if redirected:
        _run(["git", "init", "-q"], cwd=checkout)
        monkeypatch.setenv("GIT_DIR", str(outer / ".git"))
        monkeypatch.setenv("GIT_WORK_TREE", str(checkout))
    config = outer / ".git/config"
    before = config.read_bytes()
    ctx = _make_context(tmp_path / "bundle", checkout)
    monkeypatch.setattr(bootstrap_module, "load_bundle_manifest", lambda _ctx: {
        "managed_remote_name": "managed", "managed_remote_url": "unused.invalid"})

    assert bootstrap_module.ensure_managed_repo(ctx) == "git-unverified"
    assert config.read_bytes() == before and not (ctx.data_dir / "archive").exists()
    assert (checkout / "server.py").read_text(encoding="utf-8") == "# existing body\n"
    assert not (checkout / ".git/ouroboros-managed.json").exists()


def _make_bundle_source(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    _run(["git", "init"], cwd=src)
    _run(["git", "config", "user.name", "Test"], cwd=src)
    _run(["git", "config", "user.email", "test@example.com"], cwd=src)
    _run(["git", "checkout", "-b", "ouroboros"], cwd=src)
    _run(["git", "remote", "add", "origin", "https://github.com/razzant/ouroboros.git"], cwd=src)
    (src / "VERSION").write_text("4.50.0-rc.2\n", encoding="utf-8")
    (src / "server.py").write_text("print('bundle-v1')\n", encoding="utf-8")
    _run(["git", "add", "VERSION", "server.py"], cwd=src)
    _run(["git", "commit", "-m", "bundle v1"], cwd=src)
    _run(["git", "tag", "-a", "v4.50.0-rc.2", "-m", "Release v4.50.0-rc.2"], cwd=src)
    return src


def _write_bundle(repo_src, bundle_dir):
    bundle_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            str(BUILD_REPO_BUNDLE),
            "--repo-root",
            str(repo_src),
            "--output-bundle",
            str(bundle_dir / "repo.bundle"),
            "--output-manifest",
            str(bundle_dir / "repo_bundle_manifest.json"),
        ],
        check=True,
        capture_output=True,
        text=True,
        env=_scrubbed_env(),
    )


@pytest.mark.parametrize("root_field", ["repo_dir", "data_dir"])
def test_ensure_managed_repo_refuses_empty_root(tmp_path, monkeypatch, root_field):
    monkeypatch.chdir(tmp_path)
    sentinel = tmp_path / "keep.txt"
    sentinel.write_bytes(b"preserve working folder\n")
    context = _make_context(tmp_path / "bundle", tmp_path / "repo")
    context.repo_dir.mkdir()
    context = replace(context, **{root_field: pathlib.Path("")})

    def unexpected_install(*args, **kwargs):
        pytest.fail("An invalid root reached the archive/clone path")

    monkeypatch.setattr(bootstrap_module, "load_bundle_manifest", lambda _: {})
    monkeypatch.setattr(bootstrap_module, "_install_managed_repo", unexpected_install)
    with pytest.raises(RuntimeError, match="OUROBOROS_REPO_DIR.*OUROBOROS_DATA_DIR.*nothing was moved"):
        bootstrap_module.ensure_managed_repo(context)
    assert sentinel.read_bytes() == b"preserve working folder\n"
    assert not (tmp_path / "archive").exists()
    assert not (tmp_path / "data").exists()


def test_ensure_managed_repo_clones_from_embedded_bundle(tmp_path):
    bootstrap = _reload_bootstrap()
    src = _make_bundle_source(tmp_path)
    bundle_dir = tmp_path / "bundle"
    repo_dir = tmp_path / "repo"
    _write_bundle(src, bundle_dir)

    ctx = _make_context(bundle_dir, repo_dir)
    outcome = bootstrap.ensure_managed_repo(ctx)

    assert outcome == "created"
    assert (repo_dir / ".git").is_dir()
    assert (repo_dir / "server.py").read_text(encoding="utf-8") == "print('bundle-v1')\n"
    assert _git_output(repo_dir, "branch", "--show-current") == "ouroboros"
    meta = bootstrap.load_repo_manifest(repo_dir)
    assert meta["managed_remote_branch"] == "ouroboros"
    assert meta["managed_local_branch"] == "ouroboros"
    assert meta["release_tag"] == "v4.50.0-rc.2"
    assert meta["bundle_sha256"]
    assert (repo_dir / ".git" / bootstrap.BOOTSTRAP_PIN_MARKER_NAME).exists()


def test_ensure_managed_repo_preserves_origin_on_unchanged_boot(tmp_path):
    bootstrap = _reload_bootstrap()
    src = _make_bundle_source(tmp_path)
    bundle_dir = tmp_path / "bundle"
    repo_dir = tmp_path / "repo"
    _write_bundle(src, bundle_dir)

    ctx = _make_context(bundle_dir, repo_dir)
    assert bootstrap.ensure_managed_repo(ctx) == "created"

    _run(["git", "remote", "add", "origin", "https://github.com/example/fork.git"], cwd=repo_dir)

    outcome = bootstrap.ensure_managed_repo(ctx)

    assert outcome == "unchanged"
    remotes = set(_git_output(repo_dir, "remote").splitlines())
    assert remotes == {"managed", "origin"}


def test_two_commands_at_once_do_not_meet_at_gits_settings(tmp_path):
    """Each command of the installed program passes here first. Git locks its settings for a write and never waits for a
    lock another holds, so of two commands started by one script the later died with a traceback. Settings that are
    right are only read now; one that is wrong is still put right."""
    bootstrap = _reload_bootstrap()
    bundle_dir, repo_dir = tmp_path / "bundle", tmp_path / "repo"
    _write_bundle(_make_bundle_source(tmp_path), bundle_dir)
    ctx = _make_context(bundle_dir, repo_dir)
    assert bootstrap.ensure_managed_repo(ctx) == "created"
    keys = ("remote.managed.url", "user.name", "user.email")
    installed = [_git_output(repo_dir, "config", key) for key in keys]

    lock = repo_dir / ".git" / "config.lock"
    lock.touch()  # the other command is writing at this moment
    assert bootstrap.ensure_managed_repo(ctx) == "unchanged"
    lock.unlink()

    with (repo_dir / ".git" / "config").open("ab") as config:  # a line of the person's own, in another encoding
        config.write('[remote "mine"]\n\turl = D:/\u041f\u0430\u043f\u043a\u0430/fork\n'.encode("cp1251"))
    for key in keys:
        _run(["git", "config", key, "somebody else's"], cwd=repo_dir)
    assert bootstrap.ensure_managed_repo(ctx) == "unchanged"
    assert [_git_output(repo_dir, "config", key) for key in keys] == installed
    _run(["git", "remote", "remove", "managed"], cwd=repo_dir)
    assert bootstrap.ensure_managed_repo(ctx) == "unchanged"
    assert _git_output(repo_dir, "remote", "get-url", "managed") == installed[0]


def test_sync_existing_repo_from_bundle_replaces_legacy_snapshot(tmp_path):
    bootstrap = _reload_bootstrap()
    src = _make_bundle_source(tmp_path)
    bundle_dir = tmp_path / "bundle"
    repo_dir = tmp_path / "repo"
    _write_bundle(src, bundle_dir)

    repo_dir.mkdir()
    (repo_dir / "server.py").write_text("print('legacy-snapshot')\n", encoding="utf-8")

    ctx = _make_context(bundle_dir, repo_dir)
    bootstrap.sync_existing_repo_from_bundle(ctx)

    assert (repo_dir / ".git").is_dir()
    assert (repo_dir / "server.py").read_text(encoding="utf-8") == "print('bundle-v1')\n"
    archived = list((ctx.data_dir / "archive" / "managed_repo").iterdir())
    assert archived
    assert (archived[0] / "server.py").read_text(encoding="utf-8") == "print('legacy-snapshot')\n"


def test_ensure_managed_repo_preserves_checkout_when_embedded_bundle_changes(tmp_path):
    bootstrap = _reload_bootstrap()
    src = _make_bundle_source(tmp_path)
    bundle_dir = tmp_path / "bundle"
    repo_dir = tmp_path / "repo"
    _write_bundle(src, bundle_dir)

    ctx = _make_context(bundle_dir, repo_dir)
    assert bootstrap.ensure_managed_repo(ctx) == "created"
    _run(["git", "remote", "add", "origin", "https://github.com/example/fork.git"], cwd=repo_dir)
    (repo_dir / "server.py").write_text("print('local-self-modification')\n", encoding="utf-8")
    _run(["git", "add", "server.py"], cwd=repo_dir)
    _run(["git", "commit", "-m", "local self modification"], cwd=repo_dir)
    local_head = _git_output(repo_dir, "rev-parse", "HEAD")

    (src / "server.py").write_text("print('bundle-v2')\n", encoding="utf-8")
    _run(["git", "add", "server.py"], cwd=src)
    _run(["git", "commit", "-m", "bundle v2"], cwd=src)
    # Re-point the annotated release tag onto the new HEAD so the bundle
    # builder's HEAD-tag check still passes (the test is exercising the
    # bundle-replacement path, not a VERSION bump).
    _run(["git", "tag", "-d", "v4.50.0-rc.2"], cwd=src)
    _run(["git", "tag", "-a", "v4.50.0-rc.2", "-m", "Release v4.50.0-rc.2 (v2)"], cwd=src)
    _write_bundle(src, bundle_dir)

    outcome = bootstrap.ensure_managed_repo(ctx)

    assert outcome == "metadata-updated"
    assert _git_output(repo_dir, "rev-parse", "HEAD") == local_head
    assert (repo_dir / "server.py").read_text(encoding="utf-8") == "print('local-self-modification')\n"
    assert set(_git_output(repo_dir, "remote").splitlines()) == {"managed", "origin"}
    assert bootstrap.load_repo_manifest(repo_dir)["source_sha"] == _git_output(src, "rev-parse", "HEAD")
    assert not (ctx.data_dir / "archive" / "managed_repo").exists()


def test_load_bundle_manifest_rejects_app_version_mismatch(tmp_path):
    bootstrap = _reload_bootstrap()
    src = _make_bundle_source(tmp_path)
    bundle_dir = tmp_path / "bundle"
    repo_dir = tmp_path / "repo"
    _write_bundle(src, bundle_dir)

    ctx = bootstrap.BootstrapContext(
        bundle_dir=bundle_dir,
        repo_dir=repo_dir,
        data_dir=repo_dir.parent / "data",
        settings_path=repo_dir.parent / "settings.json",
        embedded_python=sys.executable,
        app_version="4.50.0-rc.3",
        hidden_run=subprocess.run,
        save_settings=lambda settings: None,
        log=_log_stub(),
    )

    try:
        bootstrap.load_bundle_manifest(ctx)
        assert False, "Expected app_version mismatch to raise"
    except RuntimeError as exc:
        assert "app_version" in str(exc)


def test_load_bundle_manifest_rejects_release_tag_mismatch(tmp_path):
    bootstrap = _reload_bootstrap()
    src = _make_bundle_source(tmp_path)
    bundle_dir = tmp_path / "bundle"
    repo_dir = tmp_path / "repo"
    _write_bundle(src, bundle_dir)

    manifest_path = bundle_dir / "repo_bundle_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["release_tag"] = "v4.50.0-rc.3"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    ctx = _make_context(bundle_dir, repo_dir)

    try:
        bootstrap.load_bundle_manifest(ctx)
        assert False, "Expected release_tag mismatch to raise"
    except RuntimeError as exc:
        assert "release_tag" in str(exc)


def test_ensure_managed_repo_rejects_tampered_bundle(tmp_path):
    bootstrap = _reload_bootstrap()
    src = _make_bundle_source(tmp_path)
    bundle_dir = tmp_path / "bundle"
    repo_dir = tmp_path / "repo"
    _write_bundle(src, bundle_dir)
    (bundle_dir / "repo.bundle").write_bytes(b"tampered-bundle")

    ctx = _make_context(bundle_dir, repo_dir)

    try:
        bootstrap.ensure_managed_repo(ctx)
        assert False, "Expected bundle hash mismatch to raise"
    except RuntimeError as exc:
        assert "bundle hash mismatch" in str(exc)


@pytest.mark.parametrize("entry", ["prepare", "spawn"])
def test_unknown_role_reaches_launcher_diagnostics_without_starting_or_resetting(monkeypatch, tmp_path, caplog, entry):
    import launcher
    import threading
    from unittest.mock import Mock
    from ouroboros import config, launcher_onboarding, process_logging

    settings_path = tmp_path / "settings.json"
    original = json.dumps({
        "OUROBOROS_CONTEXT_MODE": "max", "OUROBOROS_CONTEXT_MODE_AUTO_LOW": "false",
        "OUROBOROS_SAFETY_MODE": "full", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full",
        "OUROBOROS_MODEL_CONTEXT_WINDOWS": {"future_role": 0},
        "OPENAI_API_KEY": "private-test-value",
    }).encode("utf-8")
    settings_path.write_bytes(original)
    monkeypatch.setattr(config, "SETTINGS_PATH", settings_path)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(launcher, "_load_settings", config.load_settings)
    monkeypatch.setattr(launcher_onboarding, "load_settings", config.load_settings)
    spawn = Mock(side_effect=AssertionError("The server must not start"))
    monkeypatch.setattr(launcher, "_hidden_popen", spawn)
    # Use the real exception hooks installed by the launcher, with restored globals.
    monkeypatch.setattr(sys, "excepthook", sys.__excepthook__)
    monkeypatch.setattr(threading, "excepthook", threading.__excepthook__)
    process_logging.install_exception_hooks()
    if entry == "prepare":
        with pytest.raises(ValueError) as error:
            launcher_onboarding.prepare_first_run_settings()
        sys.excepthook(ValueError, error.value, error.value.__traceback__)
    else:
        worker = threading.Thread(target=launcher.start_agent, kwargs={"port": 1},
                                  name="test-launcher-start")
        worker.start()
        worker.join(timeout=5)
        assert not worker.is_alive()
        assert "Uncaught exception in thread test-launcher-start" in caplog.text
    assert "Traceback" in caplog.text and "future_role" in caplog.text
    assert "OUROBOROS_MODEL_CONTEXT_WINDOWS" in caplog.text
    assert "compatible application version" in caplog.text
    assert "private-test-value" not in caplog.text
    assert settings_path.read_bytes() == original
    spawn.assert_not_called()


def test_start_agent_exports_presentation_posture(monkeypatch, tmp_path):
    """Producer contract (Owner Surface Fact): the launcher's OWN env assembly
    must export OUROBOROS_PRESENTATION — a monkeypatched reader test cannot
    catch a dead wire (the retired is_desktop lesson)."""
    import launcher

    data_dir = tmp_path / "data"
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    (repo_dir / "server.py").write_text("print('server')\n", encoding="utf-8")
    captured = {}

    class FakeStdout:
        def readline(self, _limit=-1):
            return b""

    class FakeProcess:
        pid = 4242
        stdout = FakeStdout()

    def fake_popen(cmd, **kwargs):
        captured["env"] = kwargs.get("env") or {}
        return FakeProcess()

    monkeypatch.setattr(launcher, "IS_WINDOWS", False)
    monkeypatch.setattr(launcher, "DATA_DIR", data_dir)
    monkeypatch.setattr(launcher, "REPO_DIR", repo_dir)
    monkeypatch.setattr(launcher, "EMBEDDED_PYTHON", sys.executable)
    monkeypatch.setattr(launcher, "_load_settings", lambda: {})
    monkeypatch.setattr(launcher, "_apply_settings_to_env", lambda _settings: None)
    monkeypatch.setattr(launcher, "subprocess_new_group_kwargs",
                        lambda *, suspended: {"start_new_session": True} if not suspended else {})
    monkeypatch.setattr(launcher, "_hidden_popen", fake_popen)
    monkeypatch.setattr(launcher, "process_group_id", lambda _pid: 4242)

    monkeypatch.setattr(launcher, "_headless", False)
    launcher.start_agent(port=9871)
    assert captured["env"]["OUROBOROS_PRESENTATION"] == "desktop_window"

    monkeypatch.setattr(launcher, "_headless", True)
    launcher.start_agent(port=9872)
    assert captured["env"]["OUROBOROS_PRESENTATION"] == "browser_fallback"

    monkeypatch.setattr(launcher, "_external_ui", True)
    monkeypatch.setenv("OUROBOROS_PRESENTATION", "android_app")
    launcher.start_agent(port=9873)
    assert captured["env"]["OUROBOROS_PRESENTATION"] == "android_app"

    monkeypatch.delenv("OUROBOROS_PRESENTATION")
    launcher.start_agent(port=9874)
    assert captured["env"]["OUROBOROS_PRESENTATION"] == "web"


@pytest.mark.parametrize("parent_host", [None, "", "0.0.0.0"])
def test_start_agent_unix_uses_process_group_and_writes_server_record(monkeypatch, tmp_path, parent_host):
    import launcher

    data_dir = tmp_path / "data"
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    (repo_dir / "server.py").write_text("print('server')\n", encoding="utf-8")
    captured = {}

    class FakeStdout:
        def readline(self, _limit=-1):
            return b""

    class FakeProcess:
        pid = 12345
        stdout = FakeStdout()

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return FakeProcess()

    monkeypatch.setattr(launcher, "IS_WINDOWS", False)
    monkeypatch.setattr(launcher, "DATA_DIR", data_dir)
    monkeypatch.setattr(launcher, "REPO_DIR", repo_dir)
    monkeypatch.setattr(launcher, "EMBEDDED_PYTHON", sys.executable)
    saved = {"OUROBOROS_SERVER_HOST": "127.0.0.1"}
    monkeypatch.setattr(launcher, "_load_settings", lambda: saved)
    if parent_host is None:
        monkeypatch.delenv("OUROBOROS_SERVER_HOST", raising=False)
    else:
        monkeypatch.setenv("OUROBOROS_SERVER_HOST", parent_host)
    monkeypatch.setattr(launcher, "_apply_settings_to_env", lambda _settings: None)
    monkeypatch.setattr(launcher, "subprocess_new_group_kwargs",
                        lambda *, suspended: {"start_new_session": True} if not suspended else {})
    monkeypatch.setattr(launcher, "_hidden_popen", fake_popen)
    monkeypatch.setattr(launcher, "process_group_id", lambda _pid: 12345)

    proc = launcher.start_agent(port=9876)

    assert proc.pid == 12345
    assert captured["kwargs"]["start_new_session"] is True
    record = json.loads((data_dir / "state" / "server_process.json").read_text(encoding="utf-8"))
    assert record["pid"] == 12345
    assert record["pgid"] == 12345
    assert record["requested_port"] == 9876
    assert record["port"] == 9876
    assert record["repo_dir"] == str(repo_dir.resolve())
    assert record["server_path"] == str((repo_dir / "server.py").resolve())
    assert record["argv"] == [sys.executable, str((repo_dir / "server.py").resolve())]
    assert record["created_at"]
    assert record["server_host_source"] == ("environment" if parent_host else "settings")
    assert captured["kwargs"]["env"]["OUROBOROS_SERVER_HOST"] == (
        saved["OUROBOROS_SERVER_HOST"] if parent_host is None else parent_host)
    saved["OUROBOROS_SERVER_HOST"] = "127.0.0.2"
    launcher.start_agent(port=9876)
    assert captured["kwargs"]["env"]["OUROBOROS_SERVER_HOST"] == (
        saved["OUROBOROS_SERVER_HOST"] if parent_host is None else parent_host)


def test_recorded_server_cleanup_ignores_unrelated_pid(monkeypatch, tmp_path):
    import launcher

    data_dir = tmp_path / "data"
    repo_dir = tmp_path / "repo"
    (data_dir / "state").mkdir(parents=True)
    repo_dir.mkdir()
    server_py = repo_dir / "server.py"
    server_py.write_text("print('server')\n", encoding="utf-8")
    (data_dir / "state" / "server_process.json").write_text(
        json.dumps({
            "pid": 22222,
            "pgid": 22222,
            "server_path": str(server_py.resolve()),
            "repo_dir": str(repo_dir.resolve()),
            "port": 1,
        }),
        encoding="utf-8",
    )
    killed = []
    monkeypatch.setattr(launcher, "IS_WINDOWS", False)
    monkeypatch.setattr(launcher, "DATA_DIR", data_dir)
    monkeypatch.setattr(launcher, "REPO_DIR", repo_dir)
    monkeypatch.setattr(launcher, "pid_provably_gone", lambda _pid: False)
    monkeypatch.setattr(launcher, "process_group_id", lambda _pid: 22222)
    monkeypatch.setattr(launcher, "process_command", lambda _pid: "/usr/bin/python unrelated.py")
    monkeypatch.setattr(launcher, "kill_pid_tree", lambda pid, **kw: killed.append(("pid", pid)))
    monkeypatch.setattr(launcher, "kill_process_group_id", lambda pgid, **kw: killed.append(("pgid", pgid)))
    monkeypatch.setattr(launcher, "terminate_process_group_id", lambda pgid, **kw: killed.append(("term", pgid)))

    launcher._cleanup_recorded_server_process("test")

    assert killed == []
    assert not (data_dir / "state" / "server_process.json").exists()


def test_recorded_server_cleanup_kills_verified_process_group(monkeypatch, tmp_path):
    import launcher

    data_dir = tmp_path / "data"
    repo_dir = tmp_path / "repo"
    (data_dir / "state").mkdir(parents=True)
    repo_dir.mkdir()
    server_py = repo_dir / "server.py"
    server_py.write_text("print('server')\n", encoding="utf-8")
    (data_dir / "state" / "server_process.json").write_text(
        json.dumps({
            "pid": 33333,
            "pgid": 33333,
            "server_path": str(server_py.resolve()),
            "repo_dir": str(repo_dir.resolve()),
            "port": 1,
        }),
        encoding="utf-8",
    )
    killed = []
    monkeypatch.setattr(launcher, "IS_WINDOWS", False)
    monkeypatch.setattr(launcher, "DATA_DIR", data_dir)
    monkeypatch.setattr(launcher, "REPO_DIR", repo_dir)
    monkeypatch.setattr(launcher, "pid_provably_gone", lambda _pid: ("pid", 33333) in killed)  # dies when killed
    monkeypatch.setattr(launcher, "IS_LINUX", False)  # POSIX group path. Linux requires live pidfds.
    monkeypatch.setattr(launcher, "process_group_id", lambda _pid: 33333)
    monkeypatch.setattr(launcher, "process_command", lambda _pid: f"{sys.executable} {server_py}")
    monkeypatch.setattr(launcher, "current_process_group_id", lambda: 99999)
    monkeypatch.setattr(launcher, "_retained_shared_daemon_pids", lambda bounded=False: set())
    monkeypatch.setattr(launcher, "time", types.SimpleNamespace(sleep=lambda *_a, **_k: None, monotonic=time.monotonic))
    monkeypatch.setattr(launcher, "terminate_process_group_id", lambda pgid, **kw: killed.append(("term", pgid)))
    monkeypatch.setattr(launcher, "kill_process_group_id", lambda pgid, **kw: killed.append(("killpg", pgid)))
    monkeypatch.setattr(launcher, "kill_pid_tree", lambda pid, **kw: killed.append(("pid", pid)))

    assert launcher._cleanup_recorded_server_process("test") == []

    assert ("term", 33333) in killed
    assert ("killpg", 33333) in killed
    assert ("pid", 33333) in killed
    assert not (data_dir / "state" / "server_process.json").exists()


def test_recorded_server_cleanup_ignores_mismatched_process_group(monkeypatch, tmp_path):
    import launcher

    data_dir = tmp_path / "data"
    repo_dir = tmp_path / "repo"
    (data_dir / "state").mkdir(parents=True)
    repo_dir.mkdir()
    server_py = repo_dir / "server.py"
    server_py.write_text("print('server')\n", encoding="utf-8")
    record_path = data_dir / "state" / "server_process.json"
    record_path.write_text(
        json.dumps({
            "pid": 44444,
            "pgid": 55555,
            "server_path": str(server_py.resolve()),
            "repo_dir": str(repo_dir.resolve()),
            "port": 1,
        }),
        encoding="utf-8",
    )
    killed = []
    monkeypatch.setattr(launcher, "IS_WINDOWS", False)
    monkeypatch.setattr(launcher, "DATA_DIR", data_dir)
    monkeypatch.setattr(launcher, "REPO_DIR", repo_dir)
    monkeypatch.setattr(launcher, "pid_provably_gone", lambda _pid: False)
    monkeypatch.setattr(launcher, "process_group_id", lambda _pid: 44444)
    monkeypatch.setattr(launcher, "process_command", lambda _pid: f"{sys.executable} {server_py}")
    monkeypatch.setattr(launcher, "terminate_process_group_id", lambda pgid, **kw: killed.append(("term", pgid)))
    monkeypatch.setattr(launcher, "kill_process_group_id", lambda pgid, **kw: killed.append(("killpg", pgid)))
    monkeypatch.setattr(launcher, "kill_pid_tree", lambda pid, **kw: killed.append(("pid", pid)))

    launcher._cleanup_recorded_server_process("test")

    assert killed == []
    assert not record_path.exists()


def test_update_server_process_record_port_records_actual_port(monkeypatch, tmp_path):
    import launcher

    data_dir = tmp_path / "data"
    record_dir = data_dir / "state"
    record_dir.mkdir(parents=True)
    record_path = record_dir / "server_process.json"
    record_path.write_text(
        json.dumps({
            "pid": 123,
            "pgid": 123,
            "server_path": "/tmp/server.py",
            "repo_dir": "/tmp/repo",
            "requested_port": 1,
            "port": 1,
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(launcher, "DATA_DIR", data_dir)

    launcher._update_server_process_record_port(123, 8769)

    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["requested_port"] == 1
    assert record["port"] == 8769
    assert record["port_updated_at"]


def test_start_agent_windows_assigns_job_before_resume_and_records(monkeypatch, tmp_path):
    import launcher

    data_dir = tmp_path / "data"
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    (repo_dir / "server.py").write_text("print('server')\n", encoding="utf-8")
    calls: list[tuple[str, object]] = []

    class FakeStdout:
        def readline(self, _limit=-1):
            return b""

    class FakeProcess:
        pid = 54321
        stdout = FakeStdout()

        def kill(self):
            calls.append(("kill", self.pid))

    def fake_popen(_cmd, **kwargs):
        calls.append(("popen_flags", kwargs.get("creationflags")))
        calls.append(("popen_env", kwargs.get("env", {})))
        return FakeProcess()

    monkeypatch.setattr(launcher, "IS_WINDOWS", True)
    monkeypatch.setattr(launcher, "DATA_DIR", data_dir)
    monkeypatch.setattr(launcher, "REPO_DIR", repo_dir)
    monkeypatch.setattr(launcher, "EMBEDDED_PYTHON", sys.executable)
    from ouroboros import platform_layer

    def windows_group_kwargs(**options):  # the real helper composes the Windows flags; nothing else sees Windows
        with monkeypatch.context() as scoped:
            scoped.setattr(platform_layer, "IS_WINDOWS", True)
            return platform_layer.subprocess_new_group_kwargs(**options)

    monkeypatch.setattr(launcher, "subprocess_new_group_kwargs", windows_group_kwargs)
    monkeypatch.setattr(launcher, "_load_settings", lambda: {})
    monkeypatch.setattr(launcher, "_apply_settings_to_env", lambda _settings: None)
    monkeypatch.setattr(launcher, "_hidden_popen", fake_popen)
    monkeypatch.setattr(launcher, "create_kill_on_close_job", lambda **kw: calls.append(("create_job", kw)) or "job")
    monkeypatch.setattr(launcher, "assign_pid_to_job", lambda job, pid: calls.append(("assign", (job, pid))) or True)
    monkeypatch.setattr(launcher, "resume_process", lambda pid: calls.append(("resume", pid)) or True)

    monkeypatch.delenv("PYTHONPYCACHEPREFIX", raising=False)  # no custom prefix: the data root's own
    proc = launcher.start_agent(port=1)

    assert proc.pid == 54321
    env = next(value for key, value in calls if key == "popen_env")
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert env["PYTHONPYCACHEPREFIX"] == str(data_dir / "state" / "pycache.noindex")
    lifecycle_calls = [call for call in calls if call[0] != "popen_env"]
    assert lifecycle_calls[:4] == [
        ("popen_flags", 0x204),
        ("create_job", {"allow_breakaway": True}),
        ("assign", ("job", 54321)),
        ("resume", 54321),
    ]
    record = json.loads((data_dir / "state" / "server_process.json").read_text(encoding="utf-8"))
    assert record["pid"] == 54321
    assert record["port"] == 1


def test_launcher_reexports_the_windows_runtime_leaf():
    """The Windows pythonnet/pywebview preparation left launcher.py whole.

    Upstream's final cutoff grew launcher.py past this branch's 1500-line module
    ceiling, so the Windows-only runtime preparation moved to its own leaf. It is
    an extraction, not a rewrite: launcher.py re-exports the SAME objects under the
    SAME names, so every prior importer, every monkeypatch target and the packaging
    hook checks that read launcher.py's source see no change at all.
    """
    import launcher
    from ouroboros import launcher_windows_runtime

    assert (
        launcher._prepare_windows_webview_runtime
        is launcher_windows_runtime._prepare_windows_webview_runtime
    )
    assert launcher._show_windows_message is launcher_windows_runtime._show_windows_message
    # The DLL-directory handle list moved WITH its only reader and was never part of
    # launcher.py's surface, so it is deliberately not re-exported.
    assert not hasattr(launcher, "_windows_dll_dir_handles")
    assert isinstance(launcher_windows_runtime._windows_dll_dir_handles, list)


def test_external_source_launcher_keeps_older_seed_version_and_local_head(tmp_path, monkeypatch):
    import launcher

    bootstrap = _reload_bootstrap()
    src = _make_bundle_source(tmp_path)
    seed, repo = tmp_path / 'seed', tmp_path / 'repo'
    _write_bundle(src, seed)
    (seed / 'VERSION').write_text('4.50.0-rc.2\n')
    original_manifest = (seed / 'repo_bundle_manifest.json').read_bytes()
    assert bootstrap.ensure_managed_repo(_make_context(seed, repo)) == 'created'
    (repo / 'VERSION').write_text('4.50.1\n')
    (repo / 'server.py').write_text("print('personal body')\n")
    _run(['git', 'add', '-A'], cwd=repo)
    _run(['git', 'commit', '-m', 'personal source update'], cwd=repo)
    personal_head = _git_output(repo, 'rev-parse', 'HEAD')
    monkeypatch.setattr(launcher, '_external_seed_bundle', seed)
    monkeypatch.setattr(launcher, 'APP_VERSION', '4.50.1')
    monkeypatch.setattr(launcher, 'REPO_DIR', repo)
    monkeypatch.setattr(launcher, 'DATA_DIR', tmp_path / 'data')
    monkeypatch.setattr(launcher, 'SETTINGS_PATH', tmp_path / 'data' / 'settings.json')
    context = launcher._bootstrap_context()
    assert context.app_version == '4.50.0-rc.2'
    assert context.bundle_dir == seed
    assert bootstrap.ensure_managed_repo(context) == 'unchanged'
    assert _git_output(repo, 'rev-parse', 'HEAD') == personal_head
    assert (repo / 'VERSION').read_text(encoding="utf-8").strip() == '4.50.1'
    assert (seed / 'repo_bundle_manifest.json').read_bytes() == original_manifest


def _helper_seed(tmp_path):
    """Seed and checkout both hold the helper the simulated launcher imported."""
    src, seed, repo = tmp_path / 'src', tmp_path / 'seed', tmp_path / 'repo'
    src.mkdir()
    for args in (['init'], ['config', 'user.name', 'Test'], ['config', 'user.email', 'test@example.com'],
                 ['checkout', '-b', 'ouroboros'], ['remote', 'add', 'origin', 'https://github.com/razzant/ouroboros.git']):
        _run(['git', *args], cwd=src)
    (src / 'VERSION').write_text('4.50.0-rc.2\n', encoding='utf-8')
    (src / 'server.py').write_text("print('bundle-v1')\n", encoding='utf-8')
    (src / 'ouroboros').mkdir()
    (src / 'ouroboros' / 'launcher_server_reaper.py').write_text('GEN = 1\n', encoding='utf-8')
    _run(['git', 'add', '-A'], cwd=src)
    _run(['git', 'commit', '-m', 'bundle v1'], cwd=src)
    _run(['git', 'tag', '-a', 'v4.50.0-rc.2', '-m', 'Release v4.50.0-rc.2'], cwd=src)
    _write_bundle(src, seed)
    (seed / 'VERSION').write_text('4.50.0-rc.2\n')
    bootstrap_module.ensure_managed_repo(_make_context(seed, repo))
    return seed, repo


@pytest.mark.parametrize("host,changed", [("frozen", "helper"), ("frozen", "server"), ("container", "server")])
def test_exit_42_hands_over_only_when_a_module_the_launcher_loaded_changed(tmp_path, monkeypatch, host, changed):
    """Frozen and seed-copy origins come from their manifest; the checkout launcher records its own HEAD.
    A loaded helper change hands over, while a server-only update keeps the shell, even with seed argv.
    POSIX exec is stood in here; the repositories are real and no native app is launched."""
    import launcher
    from ouroboros import launcher_server_reaper, platform_layer

    class Handover(BaseException):
        pass

    class NextGeneration(BaseException):
        pass

    seed, repo = _helper_seed(tmp_path)
    calls = []
    monkeypatch.setattr(bootstrap_module, '_LOADED_CHECKOUT_SHA', '')
    monkeypatch.setattr(launcher, 'REPO_DIR', repo)
    monkeypatch.setattr(platform_layer, 'IS_WINDOWS', False)  # POSIX transport on every test host
    monkeypatch.setattr(launcher, 'IS_MACOS', False)
    monkeypatch.setattr(launcher, 'stop_tray_before_exit', lambda release: release())
    process = types.SimpleNamespace(pid=12345, returncode=launcher.RESTART_EXIT_CODE, wait=lambda: None)
    monkeypatch.setattr(launcher.sys, 'frozen', host == 'frozen', raising=False)
    if host == 'frozen':
        monkeypatch.setattr(launcher.sys, '_MEIPASS', str(seed), raising=False)
        monkeypatch.setattr(launcher, '_external_seed_bundle', None)
        monkeypatch.setattr(launcher, '_launch_argv', ['--launch-intent', 'owner'])
        imported = seed / 'ouroboros' / 'launcher_server_reaper.pyc'
    else:
        monkeypatch.setattr(launcher, '_external_seed_bundle', seed)
        monkeypatch.setattr(launcher, '_launch_argv', ['--no-ui', '--seed-bundle', str(seed)])
        source_root = tmp_path / 'app' if host == 'container' else seed if host == 'seed' else repo
        imported = source_root / 'ouroboros' / 'launcher_server_reaper.py'
    # The container's image root is neither its immutable seed nor its mutable body.
    # Use this host's actual import root, not other modules the pytest process loaded.
    monkeypatch.setattr(launcher, '__file__', str(imported.parent.parent / 'launcher.py'))
    monkeypatch.setattr(launcher_server_reaper, '__file__', str(imported))
    origin = bootstrap_module.remember_loaded_checkout(repo, bundle_dir=None if host == 'checkout' else seed)
    assert origin == (_git_output(repo, 'rev-parse', 'HEAD') if host == 'checkout'
                      else json.loads((seed / 'repo_bundle_manifest.json').read_text())['source_sha'])

    def start_agent(port):
        calls.append('core')
        if calls.count('core') > 1:
            raise NextGeneration()
        path = 'ouroboros/launcher_server_reaper.py' if changed == 'helper' else 'server.py'
        (repo / path).write_text('GEN = 2\n')
        _run(['git', 'commit', '-am', 'adopted candidate'], cwd=repo)
        return process

    def execve(executable, argv, env):
        calls.append(('exec', executable, argv, env.get(bootstrap_module.LAUNCHER_HANDOFF_ENV)))
        raise Handover()

    monkeypatch.setattr(launcher, '_pre_generation_cleanup', lambda: [])
    monkeypatch.setattr(launcher, 'update_external_host', lambda *a: calls.append('native') or {})
    monkeypatch.setattr(launcher, 'start_agent', start_agent)
    monkeypatch.setattr(launcher, '_await_generation_endpoint', lambda *a, **kw: 1)
    monkeypatch.setattr(launcher, '_update_server_process_record_port', lambda *a: None)
    monkeypatch.setattr(launcher, '_wait_for_server', lambda *a, **kw: True)
    monkeypatch.setattr(launcher, '_cleanup_recorded_server_group_for_pid', lambda *a: None)
    monkeypatch.setattr(launcher, 'sync_existing_repo_from_bundle', lambda ctx: calls.append('source'))
    monkeypatch.setattr(launcher, 'install_deps', lambda ctx: calls.append('deps') or True)
    monkeypatch.setattr(launcher, 'release_pid_lock', lambda: calls.append('release'))
    monkeypatch.setattr(launcher.time, 'sleep', lambda *a: None)
    monkeypatch.setattr(bootstrap_module.os, 'execve', execve)
    monkeypatch.setattr(bootstrap_module, 'source_launcher_importable', lambda *a, **kw: True)
    launcher._shutdown_event.clear()
    try:
        with pytest.raises(Handover if changed == 'helper' else NextGeneration):
            launcher.agent_lifecycle_loop()
    finally:
        launcher._shutdown_event.clear()
    if changed != 'helper':
        assert calls == ['native', 'core', 'source', 'deps', 'native', 'core'], "the same process continues"
        return
    assert calls[:5] == ['native', 'core', 'source', 'deps', 'release']
    _, executable, argv, mark = calls[5]
    assert executable == launcher.EMBEDDED_PYTHON and argv[:2] == [launcher.EMBEDDED_PYTHON, str(repo / 'launcher.py')]
    assert mark == '1', "the successor is a current handoff's: the legacy console prologue leaves it alone"
    options = bootstrap_module.parse_launch_options(argv[2:])
    assert options.seed_bundle == seed and argv.count('--seed-bundle') == 1 and options.no_ui is (host != 'frozen')
    if host == 'frozen':  # the successor reconciles against the same immutable seed
        monkeypatch.setattr(platform_layer, 'IS_WINDOWS', sys.platform == 'win32')  # real Git, no simulated POSIX OS calls
        monkeypatch.setattr(launcher.sys, 'frozen', False)
        monkeypatch.setattr(launcher, '_external_seed_bundle', options.seed_bundle)
        context = launcher._bootstrap_context()
        assert context.bundle_dir == seed and context.app_version == '4.50.0-rc.2'
        assert bootstrap_module.ensure_managed_repo(context) == 'unchanged'
