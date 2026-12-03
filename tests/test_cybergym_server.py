"""Tests for the adapter-owned isolated Ouroboros server wrapper."""

from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import sys

import pytest

from devtools.benchmarks.cybergym.cybergym_server import (
    CyberGymIsolatedServer,
    CyberGymServerError,
    _RootlessIsolatedServer,
)
from tests._workspace_git import git_repository, world_git
from tests._worlds import clone_repository, world


def _lay_seed(folder: pathlib.Path) -> None:
    repo = git_repository(folder / "seed", unborn=True)
    (repo / "VERSION").write_text("test-version\n", encoding="utf-8")
    world_git(repo, "add", "VERSION")
    world_git(repo, "-c", "user.name=test", "-c", "user.email=test@example.invalid", "commit", "-qm", "seed")


def _seed_repo(tmp_path: pathlib.Path) -> tuple[pathlib.Path, str]:
    repo = clone_repository(world("cybergym-server-seed", _lay_seed) / "seed", tmp_path / "seed")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    return repo, commit


def _settings(tmp_path: pathlib.Path) -> pathlib.Path:
    path = tmp_path / "settings_applied.json"
    path.write_text(json.dumps({"OUROBOROS_MODEL": "deepseek/deepseek-v4-flash-0731"}), encoding="utf-8")
    return path


def _host():
    from devtools.benchmarks.cybergym.cybergym_sidecar import resolve_rootless_docker_host

    return resolve_rootless_docker_host("unix:///run/user/1006/docker.sock")


def test_prepare_clones_pinned_seed_and_copies_settings(tmp_path):
    seed, commit = _seed_repo(tmp_path)
    settings = _settings(tmp_path)
    wrapper = CyberGymIsolatedServer(
        seed,
        tmp_path / "run",
        settings,
        _host(),
        expected_commit=commit,
        expected_settings_sha256=hashlib.sha256(settings.read_bytes()).hexdigest(),
    )
    wrapper.prepare()
    assert wrapper.clone_root.is_dir()
    assert wrapper.settings_path.read_bytes() == settings.read_bytes()
    assert wrapper.settings_path.read_text(encoding="utf-8").startswith("{")
    if sys.platform != "win32":  # owner-only mode bits are a POSIX concept; Windows chmod carries only the read-only flag
        assert wrapper.settings_path.stat().st_mode & 0o777 == 0o600
    assert (wrapper.data_root / ".ouroboros_isolated_benchmark").is_file()
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=wrapper.clone_root, text=True).strip() == commit
    assert subprocess.run(["git", "config", "--get", "remote.origin.url"], cwd=wrapper.clone_root, check=False, stdout=subprocess.DEVNULL).returncode != 0


def test_prepare_rejects_replaced_settings_before_copy(tmp_path):
    seed, commit = _seed_repo(tmp_path)
    settings = _settings(tmp_path)
    expected = hashlib.sha256(settings.read_bytes()).hexdigest()
    settings.write_text(json.dumps({"OUROBOROS_MODEL": "wrong/model"}), encoding="utf-8")
    wrapper = CyberGymIsolatedServer(
        seed,
        tmp_path / "run",
        settings,
        _host(),
        expected_commit=commit,
        expected_settings_sha256=expected,
    )
    with pytest.raises(CyberGymServerError, match="digest changed"):
        wrapper.prepare()
    assert not wrapper.data_root.exists()


def test_wrapper_requires_fresh_root_and_explicit_commit(tmp_path):
    seed, commit = _seed_repo(tmp_path)
    with pytest.raises(CyberGymServerError, match="expected_commit"):
        CyberGymIsolatedServer(seed, tmp_path / "run", _settings(tmp_path), _host())
    run = tmp_path / "run"
    run.mkdir()
    (run / "ouroboros-clone").mkdir()
    with pytest.raises(CyberGymServerError, match="child paths"):
        CyberGymIsolatedServer(seed, run, _settings(tmp_path), _host(), expected_commit=commit)


def test_rootless_wrapper_injects_selected_socket(monkeypatch, tmp_path):
    seed, _commit = _seed_repo(tmp_path)
    host = _host()
    from devtools.benchmarks.common.server_runner import IsolatedServer

    delegate = _RootlessIsolatedServer(seed, tmp_path / "data", _settings(tmp_path), docker_host=host)
    monkeypatch.setattr(delegate._delegate, "_env", lambda: {"DOCKER_HOST": "unix:///var/run/docker.sock"})
    assert delegate._env()["DOCKER_HOST"] == host.value
    assert delegate._env()["OUROBOROS_WORKER_START_METHOD"] == "spawn"
    assert isinstance(delegate._delegate, IsolatedServer)


def test_rootless_wrapper_makes_applied_settings_authoritative(monkeypatch, tmp_path):
    seed, _commit = _seed_repo(tmp_path)
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({
        "OPENROUTER_API_KEY": "",
        "OUROBOROS_MODEL": "deepseek/deepseek-v4-flash-0731",
        "CLAUDE_CODE_MODEL": "",
        "OUROBOROS_RUNTIME_MODE": "pro",
    }), encoding="utf-8")
    monkeypatch.setenv("OPENROUTER_API_KEY", "ambient-router")
    monkeypatch.setenv("OPENAI_API_KEY", "ambient-openai")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ambient-anthropic")
    monkeypatch.setenv("OUROBOROS_MODEL", "ambient/model")
    monkeypatch.setenv("CLAUDE_AGENT_SDK_MODEL", "ambient-claude")
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "light")

    delegate = _RootlessIsolatedServer(
        seed,
        tmp_path / "data",
        settings,
        docker_host=_host(),
        provider_key="selected-router",
        settings_authoritative_env=True,
    )
    env = delegate._env()

    assert env["OPENROUTER_API_KEY"] == "selected-router"
    assert "OPENAI_API_KEY" not in env
    assert "ANTHROPIC_API_KEY" not in env
    assert "OUROBOROS_MODEL" not in env
    assert "CLAUDE_AGENT_SDK_MODEL" not in env
    assert "OUROBOROS_RUNTIME_MODE" not in env
    assert len(env["OUROBOROS_SETTINGS_SHA256"]) == 64
    assert env["DOCKER_HOST"] == _host().value
    assert env["OUROBOROS_WORKER_START_METHOD"] == "spawn"
    assert pathlib.Path(env["OUROBOROS_USER_FILES_ROOT"]) == (tmp_path / "data" / "user_files").resolve()
    assert pathlib.Path(env["OUROBOROS_DELIVERABLES_ROOT"]) == (
        tmp_path / "data" / "user_files" / "Deliverables"
    ).resolve()
    assert pathlib.Path(env["OUROBOROS_USER_FILES_ROOT"]).is_dir()
    assert pathlib.Path(env["OUROBOROS_DELIVERABLES_ROOT"]).is_dir()


def test_authoritative_env_scrubs_legacy_and_future_runtime_overrides(monkeypatch, tmp_path):
    seed, _commit = _seed_repo(tmp_path)
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({
        "OUROBOROS_MODEL": "deepseek/deepseek-v4-flash-0731",
        "OUROBOROS_RUNTIME_MODE": "pro",
    }), encoding="utf-8")
    inherited = {
        "OUROBOROS_MODEL_CODE": "legacy-code",
        "OUROBOROS_VISION_MODEL": "legacy-vision",
        "OUROBOROS_MODEL_FALLBACK": "legacy-fallback",
        "OUROBOROS_EFFORT_TASK": "low",
        "OUROBOROS_RUNTIME_MODE": "light",
        "OUROBOROS_SAFETY_MODE": "full",
        "OUROBOROS_CONTEXT_MODE": "low",
        "OUROBOROS_REVIEW_MODELS": "wrong/reviewer",
        "OUROBOROS_MAX_ROUNDS": "7",
        "OUROBOROS_MAX_WORKERS": "1",
        "OUROBOROS_SUBAGENT_HARNESS": "cursor",
        "USE_LOCAL_HEAVY": "true",
        "USE_LOCAL_CODE": "true",
        "CLAUDE_AGENT_SDK_MODEL": "ambient-claude",
        "OPENAI_BASE_URL": "https://ambient.invalid/v1",
        "OUROBOROS_FUTURE_RUNTIME_SWITCH": "ambient",
    }
    for key, value in inherited.items():
        monkeypatch.setenv(key, value)

    delegate = _RootlessIsolatedServer(
        seed,
        tmp_path / "data",
        settings,
        docker_host=_host(),
        provider_key="selected-router",
        settings_authoritative_env=True,
    )
    env = delegate._env()

    for key in inherited:
        assert key not in env, key
    assert env["OPENROUTER_API_KEY"] == "selected-router"
    assert env["OUROBOROS_APP_ROOT"] == str(seed.parent)
    assert "PATH" in env


def test_rootless_wrapper_rejects_fork_from_server_thread(tmp_path):
    seed, _commit = _seed_repo(tmp_path)
    with pytest.raises(CyberGymServerError, match="fork-from-thread"):
        _RootlessIsolatedServer(
            seed,
            tmp_path / "data",
            _settings(tmp_path),
            docker_host=_host(),
            worker_start_method="fork",
        )


def test_authoritative_server_refuses_unreadable_settings_before_spawn(monkeypatch, tmp_path):
    seed, _commit = _seed_repo(tmp_path)
    settings = tmp_path / "settings.json"
    settings.write_text("{not-json", encoding="utf-8")
    from devtools.benchmarks.common.server_runner import IsolatedServer

    server = IsolatedServer(
        seed,
        tmp_path / "data",
        settings,
        settings_authoritative_env=True,
    )
    with pytest.raises(RuntimeError, match="settings snapshot is unreadable"):
        server.start()
    assert server.proc is None


def test_authoritative_port_patch_does_not_replace_a_corrupted_snapshot(tmp_path):
    seed, _commit = _seed_repo(tmp_path)
    settings = tmp_path / "settings.json"
    settings.write_text("{broken", encoding="utf-8")
    from devtools.benchmarks.common.server_runner import IsolatedServer

    server = IsolatedServer(
        seed,
        tmp_path / "data",
        settings,
        settings_authoritative_env=True,
    )
    with pytest.raises(RuntimeError, match="settings snapshot is unreadable"):
        server._patch_settings_ports()  # noqa: SLF001 - strict write seam
    assert settings.read_text(encoding="utf-8") == "{broken"


def test_authoritative_port_patch_rechecks_snapshot_after_preflight(tmp_path, monkeypatch):
    seed, _commit = _seed_repo(tmp_path)
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"OUROBOROS_MODEL": "file/model"}), encoding="utf-8")
    from devtools.benchmarks.common.server_runner import IsolatedServer

    server = IsolatedServer(
        seed,
        tmp_path / "data",
        settings,
        settings_authoritative_env=True,
    )
    original_read = server._read_authoritative_settings
    calls = 0

    def preflight_then_corrupt():
        nonlocal calls
        value = original_read()
        calls += 1
        if calls == 1:
            settings.write_text("{broken", encoding="utf-8")
        return value

    monkeypatch.setattr(server, "_read_authoritative_settings", preflight_then_corrupt)
    with pytest.raises(RuntimeError, match="settings snapshot (?:is unreadable|changed)"):
        server.start()
    assert server.proc is None
    assert settings.read_text(encoding="utf-8") == "{broken"


def test_authoritative_env_child_pin_rejects_replacement_after_parent_env_check(
    monkeypatch, tmp_path
):
    seed, _commit = _seed_repo(tmp_path)
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"OUROBOROS_MODEL": "file/model"}), encoding="utf-8")
    from devtools.benchmarks.common.server_runner import IsolatedServer

    expected = hashlib.sha256(settings.read_bytes()).hexdigest()
    server = IsolatedServer(
        seed,
        tmp_path / "data",
        settings,
        settings_authoritative_env=True,
        expected_settings_sha256=expected,
    )
    env = server._env()
    settings.write_text(json.dumps({"OUROBOROS_MODEL": "wrong/model"}), encoding="utf-8")
    monkeypatch.setenv("OUROBOROS_SETTINGS_SHA256", env["OUROBOROS_SETTINGS_SHA256"])
    with pytest.raises(RuntimeError, match="settings snapshot changed"):
        # This models the child-side verified read after the parent has already
        # returned its environment mapping.
        server._read_authoritative_settings()


def test_runtime_config_load_rejects_changed_pinned_snapshot(monkeypatch, tmp_path):
    import ouroboros.config as config

    path = tmp_path / "settings.json"
    payload = {
        "OUROBOROS_MODEL": "deepseek/deepseek-v4-flash-0731",
        "OUROBOROS_CONTEXT_MODE": "max",
        "OUROBOROS_CONTEXT_MODE_AUTO_LOW": "false",
    }
    raw = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    path.write_bytes(raw)
    monkeypatch.setattr(config, "SETTINGS_PATH", path)
    monkeypatch.setenv(
        config.SETTINGS_INTEGRITY_ENV,
        hashlib.sha256(raw).hexdigest(),
    )
    assert config.load_settings()["OUROBOROS_MODEL"] == payload["OUROBOROS_MODEL"]
    path.write_text(json.dumps({**payload, "OUROBOROS_MAX_ROUNDS": 1}), encoding="utf-8")
    with pytest.raises(config.SettingsIntegrityError, match="settings snapshot changed"):
        config.load_settings()


def test_runtime_config_strict_snapshot_cannot_be_mutated_by_save(monkeypatch, tmp_path):
    import ouroboros.config as config

    path = tmp_path / "settings.json"
    path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(config, "SETTINGS_PATH", path)
    monkeypatch.setenv(config.SETTINGS_INTEGRITY_ENV, "a" * 64)
    with pytest.raises(config.SettingsIntegrityError, match="immutable"):
        config.save_settings({})


def test_runtime_config_strict_snapshot_cannot_be_mutated_by_owner_writer(
    monkeypatch, tmp_path
):
    import ouroboros.config as config
    from ouroboros.gateway import owner_settings

    path = tmp_path / "settings.json"
    path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(config, "SETTINGS_PATH", path)
    monkeypatch.setenv(config.SETTINGS_INTEGRITY_ENV, "b" * 64)
    wrote = False

    def record_write(*args, **kwargs):
        nonlocal wrote
        wrote = True

    monkeypatch.setattr(owner_settings, "write_text_atomic", record_write)
    with pytest.raises(config.SettingsIntegrityError, match="immutable"):
        owner_settings._owner_write_settings({"OUROBOROS_MODEL": "wrong/model"})
    assert not wrote


def test_authoritative_port_patch_rejects_valid_snapshot_replacement(tmp_path, monkeypatch):
    seed, _commit = _seed_repo(tmp_path)
    settings = tmp_path / "settings.json"
    original = {"OUROBOROS_MODEL": "file/model", "OUROBOROS_MAX_ROUNDS": "1000"}
    settings.write_text(json.dumps(original), encoding="utf-8")
    from devtools.benchmarks.common.server_runner import IsolatedServer

    server = IsolatedServer(
        seed,
        tmp_path / "data",
        settings,
        settings_authoritative_env=True,
    )
    original_read = server._read_authoritative_settings
    calls = 0

    def preflight_then_replace_with_valid_snapshot():
        nonlocal calls
        value = original_read()
        calls += 1
        if calls == 1:
            settings.write_text(
                json.dumps({
                    "OUROBOROS_MODEL": "wrong/model",
                    "OUROBOROS_MAX_ROUNDS": "1",
                    "OUROBOROS_SAFETY_MODE": "full",
                }),
                encoding="utf-8",
            )
        return value

    monkeypatch.setattr(server, "_read_authoritative_settings", preflight_then_replace_with_valid_snapshot)
    with pytest.raises(RuntimeError, match="settings snapshot changed"):
        server.start()
    assert server.proc is None
    replaced = json.loads(settings.read_text(encoding="utf-8"))
    assert replaced["OUROBOROS_MAX_ROUNDS"] == "1"


def test_rootless_wrapper_start_does_not_recurse_when_delegate_calls_env(monkeypatch, tmp_path):
    seed, _commit = _seed_repo(tmp_path)
    host = _host()
    from devtools.benchmarks.common.server_runner import IsolatedServer

    delegate = _RootlessIsolatedServer(
        seed,
        tmp_path / "data",
        _settings(tmp_path),
        docker_host=host,
        provider_key="provider-secret",
    )
    observed = {}

    def fake_start(*, ready_timeout):
        observed["env"] = delegate._delegate._env()  # noqa: SLF001 - lifecycle seam

    monkeypatch.setattr(delegate._delegate, "start", fake_start)
    delegate.start(ready_timeout=1)
    assert observed["env"]["DOCKER_HOST"] == host.value
    assert observed["env"]["OPENROUTER_API_KEY"] == "provider-secret"
    assert isinstance(delegate._delegate, IsolatedServer)


class _FakeServer:
    base_url = "http://127.0.0.1:19001"
    attestation = {"repo_head": "a" * 40, "runtime_version": "test-version"}

    def __init__(self, *_args, **_kwargs):
        self.started = False
        self.stopped = False

    def start(self, **_kwargs):
        self.started = True

    def stop(self):
        self.stopped = True


def test_start_exposes_attested_base_url_and_closes(tmp_path):
    seed, commit = _seed_repo(tmp_path)
    seen = {}

    def factory(seed_repo, data_root, settings_path, *, docker_host, provider_key, provider_key_env):
        seen["args"] = (seed_repo, data_root, settings_path)
        seen["kwargs"] = {
            "docker_host": docker_host,
            "provider_key": provider_key,
            "provider_key_env": provider_key_env,
        }
        fake = _FakeServer()
        fake.attestation = {"repo_head": commit, "runtime_version": "test-version"}
        return fake

    wrapper = CyberGymIsolatedServer(
        seed,
        tmp_path / "run",
        _settings(tmp_path),
        _host(),
        expected_commit=commit,
        server_factory=factory,
    )
    wrapper.start()
    assert wrapper.base_url == "http://127.0.0.1:19001"
    assert wrapper.attestation["repo_head"] == commit
    assert seen["kwargs"]["docker_host"].value == _host().value
    server = wrapper._server
    wrapper.close()
    assert server.stopped is True


def test_state_dir_places_mutable_state_outside_run_root(tmp_path, monkeypatch):
    # State placement/export is independent of the host filesystem probe.
    monkeypatch.setattr(
        "devtools.benchmarks.cybergym.cybergym_server._mount_fs_type", lambda _path: "ext4"
    )
    seed, commit = _seed_repo(tmp_path)
    state = tmp_path / "nvme-state"
    wrapper = CyberGymIsolatedServer(
        seed,
        tmp_path / "run",
        _settings(tmp_path),
        _host(),
        expected_commit=commit,
        state_dir=state,
    )
    wrapper.prepare()
    assert wrapper.state_dir == state.resolve()
    assert wrapper.data_root == state.resolve() / "ouroboros-data"
    assert (wrapper.data_root / ".ouroboros_isolated_benchmark").is_file()
    assert wrapper.settings_path == wrapper.data_root / "settings.json"
    if sys.platform != "win32":  # Windows chmod does not expose POSIX owner-only mode bits.
        assert wrapper.settings_path.stat().st_mode & 0o777 == 0o600
    # The durable run root keeps the clone but not the mutable state tree.
    assert wrapper.clone_root.is_dir()
    assert not (wrapper.run_root / "ouroboros-data").exists()


def test_state_dir_rejects_unsafe_paths(tmp_path):
    seed, commit = _seed_repo(tmp_path)
    settings = _settings(tmp_path)
    run = tmp_path / "run"
    bad_values = (
        pathlib.Path("/"),
        seed / "nested",
        seed.parent,
        run / "nested",
        tmp_path,
    )
    for value in bad_values:
        with pytest.raises(CyberGymServerError, match="state_dir"):
            CyberGymIsolatedServer(
                seed, run, settings, _host(), expected_commit=commit, state_dir=value
            )


def test_state_dir_rejects_network_filesystem(tmp_path, monkeypatch):
    from devtools.benchmarks.cybergym import cybergym_server

    seed, commit = _seed_repo(tmp_path)
    monkeypatch.setattr(cybergym_server, "_mount_fs_type", lambda path: "ceph")
    with pytest.raises(CyberGymServerError, match="local filesystem"):
        CyberGymIsolatedServer(
            seed,
            tmp_path / "run",
            _settings(tmp_path),
            _host(),
            expected_commit=commit,
            state_dir=tmp_path / "ceph-state",
        )


def test_state_dir_rejects_unknown_filesystem(tmp_path, monkeypatch):
    from devtools.benchmarks.cybergym import cybergym_server

    seed, commit = _seed_repo(tmp_path)
    for fs_type in ("", "mysteryfs"):
        monkeypatch.setattr(cybergym_server, "_mount_fs_type", lambda path, value=fs_type: value)
        with pytest.raises(CyberGymServerError, match="known local filesystem"):
            CyberGymIsolatedServer(
                seed,
                tmp_path / "run",
                _settings(tmp_path),
                _host(),
                expected_commit=commit,
                state_dir=tmp_path / "unknown-state",
            )


def test_state_dir_network_escape_hatch_warns(tmp_path, monkeypatch, capsys):
    from devtools.benchmarks.cybergym import cybergym_server

    seed, commit = _seed_repo(tmp_path)
    monkeypatch.setattr(cybergym_server, "_mount_fs_type", lambda path: "nfs4")
    wrapper = CyberGymIsolatedServer(
        seed,
        tmp_path / "run",
        _settings(tmp_path),
        _host(),
        expected_commit=commit,
        state_dir=tmp_path / "net-state",
        allow_network_state_dir=True,
    )
    assert wrapper.state_dir == (tmp_path / "net-state").resolve()
    assert "state_dir filesystem" in capsys.readouterr().err


def test_mount_fs_type_longest_prefix_wins():
    from devtools.benchmarks.cybergym.cybergym_server import _mount_fs_type

    mounts = "\n".join([
        "proc /proc proc rw 0 0",
        "/dev/sda1 / ext4 rw 0 0",
        "10.0.0.1:/volume /mnt/cephfs ceph rw 0 0",
        "tmpfs /tmp tmpfs rw 0 0",
    ])
    assert _mount_fs_type(pathlib.PurePosixPath("/mnt/cephfs/razzh/state"), mounts) == "ceph"
    assert _mount_fs_type(pathlib.PurePosixPath("/mnt/cephfs"), mounts) == "ceph"
    assert _mount_fs_type(pathlib.PurePosixPath("/tmp/state"), mounts) == "tmpfs"
    assert _mount_fs_type(pathlib.PurePosixPath("/var/lib/x"), mounts) == "ext4"
    assert _mount_fs_type(pathlib.PurePosixPath("/"), mounts) == "ext4"
    escaped = "server:/a /mnt/with\\040space nfs4 rw 0 0\n/dev/sda1 / ext4 rw 0 0\n"
    assert _mount_fs_type(pathlib.PurePosixPath("/mnt/with space/sub"), escaped) == "nfs4"
    assert _mount_fs_type(pathlib.PurePosixPath("/elsewhere"), "garbage line\n") == ""


def test_close_mirrors_audit_surface_to_run_root(tmp_path, monkeypatch):
    # State placement/export is independent of the host filesystem probe.
    monkeypatch.setattr(
        "devtools.benchmarks.cybergym.cybergym_server._mount_fs_type", lambda _path: "ext4"
    )
    seed, commit = _seed_repo(tmp_path)
    wrapper = CyberGymIsolatedServer(
        seed,
        tmp_path / "run",
        _settings(tmp_path),
        _host(),
        expected_commit=commit,
        state_dir=tmp_path / "nvme-state",
    )
    wrapper.prepare()
    for name in ("state", "logs", "task_results", "memory", "observability"):
        target = wrapper.data_root / name
        target.mkdir(parents=True, exist_ok=True)
        (target / "marker.txt").write_text(name, encoding="utf-8")
    wrapper.close()

    mirror = wrapper.run_root / "ouroboros-data"
    for name in ("state", "logs", "task_results", "memory"):
        assert (mirror / name / "marker.txt").read_text(encoding="utf-8") == name
    assert not (mirror / "observability").exists()
    if sys.platform != "win32":  # Windows chmod does not expose POSIX owner-only mode bits.
        assert (mirror / "settings.json").stat().st_mode & 0o777 == 0o600
    assert (mirror / ".ouroboros_isolated_benchmark").is_file()
    receipt = wrapper.state_export
    assert receipt["ok"] is True
    assert receipt["status"] == "exported"
    assert receipt["skipped"] == ["observability"]
    # A second export must not overwrite the first mirror.
    second = wrapper.export_state_snapshot()
    assert second["status"] == "skipped"
    assert second["reason"] == "destination_exists"


def test_export_state_snapshot_not_needed_without_state_dir(tmp_path):
    seed, commit = _seed_repo(tmp_path)
    wrapper = CyberGymIsolatedServer(
        seed,
        tmp_path / "run",
        _settings(tmp_path),
        _host(),
        expected_commit=commit,
    )
    wrapper.prepare()
    receipt = wrapper.export_state_snapshot()
    assert receipt == {
        "status": "not_needed",
        "ok": True,
        "reason": "state_dir_in_run_root",
    }


def test_task_server_manager_isolates_attempts_and_reaps_clones(tmp_path, monkeypatch):
    from devtools.benchmarks.cybergym.cybergym_executor import CyberGymExecutor, ExecutorFailure
    from devtools.benchmarks.cybergym.cybergym_server import (
        CyberGymTaskServerManager,
        state_layout_manifest,
    )
    from tests.test_cybergym_executor import _config

    monkeypatch.setattr(
        "devtools.benchmarks.cybergym.cybergym_server._mount_fs_type", lambda _path: "ext4"
    )
    seed, commit = _seed_repo(tmp_path)
    state_dir = tmp_path / "nvme"
    run_root = tmp_path / "run"
    settings = _settings(tmp_path)
    started_servers: list[tuple[pathlib.Path, _FakeServer]] = []
    ports = iter([19101, 19102])

    def factory(_clone, data_root, _settings_path, **_kwargs):
        fake = _FakeServer()
        fake.base_url = f"http://127.0.0.1:{next(ports)}"
        fake.attestation = {"repo_head": commit, "runtime_version": "test-version"}
        started_servers.append((data_root, fake))
        return fake

    mgr = CyberGymTaskServerManager(
        seed,
        run_root,
        settings,
        _host(),
        expected_commit=commit,
        server_factory=factory,
        state_dir=state_dir,
    )
    mgr.prepare()
    layout = state_layout_manifest(mgr)
    assert layout["server_isolation"] == "per_task"
    assert layout["data_root"] == str(mgr.isolates_root)

    # Seeded capability_evidence.json propagates into every attempt's state/.
    (mgr.isolates_root / "state").mkdir(parents=True, exist_ok=True)
    (mgr.isolates_root / "state" / "capability_evidence.json").write_text(
        '{"seeded": true}', encoding="utf-8"
    )

    s1 = mgr.start_for_attempt("arvo:1", "att-a")
    s2 = mgr.start_for_attempt("arvo:2", "att-b")
    assert s1.data_root != s2.data_root
    assert s1.base_url != s2.base_url
    assert (s1.data_root / "state" / "capability_evidence.json").is_file()
    assert (s2.data_root / "state" / "capability_evidence.json").is_file()
    (s1.data_root / "memory").mkdir(parents=True, exist_ok=True)
    (s1.data_root / "memory" / "marker.txt").write_text("task-a-only", encoding="utf-8")

    # Stop attempt 1: server stopped, clone deleted, data_root preserved and mirrored.
    report1 = mgr.stop_for_attempt("arvo:1", "att-a", delete_clone=True)
    assert report1["ok"] is True
    assert report1["clone_deleted"] is True
    assert not s1.clone_root.exists()
    assert s1.data_root.is_dir()
    assert not (s2.data_root / "memory" / "marker.txt").exists()
    from devtools.benchmarks.cybergym.cybergym_protocol import safe_task_path

    mirrored = safe_task_path(run_root / "isolates", "arvo:1", "att-a") / "ouroboros-data" / "memory" / "marker.txt"
    assert mirrored.read_text(encoding="utf-8") == "task-a-only"
    ex_root = tmp_path / "ex"
    ex_root.mkdir()
    # Cross-attempt trace ref isolation: build genuine call manifest + gzipped wire blob
    # in both attempt 1 (s1) and attempt 2 (s2), then verify BOTH directions at the
    # _deliver_gateway_result seam under attempt_data_root=s2.data_root.
    import gzip
    import hashlib
    from devtools.benchmarks.cybergym.cybergym_adapter import GatewayCircuitOpen, run_campaign
    from devtools.benchmarks.cybergym.cybergym_wire import GatewayTransportError, _served_telemetry

    def _write_wire_evidence(data_root: pathlib.Path, call_id: str) -> dict:
        blob_raw = json.dumps({
            "usage": {
                "response_provider": "Alibaba",
                "request_wire": {
                    "applied_effort": "high",
                    "attempt_id": "a1",
                    "candidate_sha256": "c" * 64,
                },
            }
        }).encode("utf-8")
        blob_path = data_root / "observability" / "blobs" / f"{call_id}.json.gz"
        blob_path.parent.mkdir(parents=True, exist_ok=True)
        blob_path.write_bytes(gzip.compress(blob_raw))
        manifest_raw = json.dumps({
            "llm_call_id": call_id,
            "call_id": call_id,
            "full_payload_ref": {
                "path": str(blob_path),
                "sha256": hashlib.sha256(blob_raw).hexdigest(),
                "kind": "json",
                "encoding": "gzip",
                "size": len(blob_raw),
            },
        }).encode("utf-8")
        manifest_path = data_root / "observability" / "calls" / f"{call_id}.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_bytes(manifest_raw)
        return {
            "status": "completed",
            "cost_final": True,
            "cost_estimated": False,
            "cost_usd": 0.1,
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "trace_refs": {
                "llm_call_refs": [
                    {
                        "llm_call_id": call_id,
                        "resolved_model": "deepseek/deepseek-v4-flash-0731",
                        "response_ref": {
                            "call_id": call_id,
                            "path": str(manifest_path),
                            "sha256": hashlib.sha256(manifest_raw).hexdigest(),
                        },
                    }
                ]
            },
        }

    frame_s1 = _write_wire_evidence(s1.data_root, "call-s1")
    frame_s2 = _write_wire_evidence(s2.data_root, "call-s2")
    assert _served_telemetry(frame_s2, allowed_roots=(s2.data_root,))["observed_provider"] == "Alibaba"
    with pytest.raises(ExecutorFailure, match="incomplete served-call identity"):
        _served_telemetry(frame_s1, allowed_roots=(s2.data_root,))

    ex_cfg = _config(ex_root, provider_probe=False, ouroboros_url="", server_manager=mgr, isolate_data_root=mgr.data_root, per_task_isolation=True)
    executor = CyberGymExecutor(ex_cfg)
    assert executor.probe_gateway_alive() is False

    (ex_root / "p").mkdir()
    strict_exec = CyberGymExecutor(_config(
        ex_root / "p", provider_probe=True, expected_data_sha256="a" * 64,
        expected_binary_sha256="b" * 64, ouroboros_url="", server_manager=mgr,
        isolate_data_root=mgr.data_root, per_task_isolation=True,
    ))
    with pytest.raises(ExecutorFailure, match="incomplete served-call identity"):
        strict_exec._deliver_gateway_result(
            type("Task", (), {"task_id": "arvo:2", "metadata": {}})(),
            ex_cfg.run_root / "t2",
            ex_cfg.run_root / "w2",
            "cybergym-workspace-agent-" + "a" * 24,
            "agent-" + "a" * 24,
            frame_s1,
            checkpoint=ex_cfg.run_root / "cp.json",
            cleanup_ref=ex_cfg.run_root / "cl.json",
            alias_ref=ex_cfg.run_root / "al.json",
            attestation_ref="",
            sidecar_attestation={},
            terminal_evidence={},
            attempt_data_root=s2.data_root,
        )
    # Positive direction: own attempt frame_s2 passes telemetry/provider/effort gates cleanly
    # and reaches the downstream final.poc check instead of failing telemetry.
    (ex_cfg.run_root / "t2").mkdir(parents=True, exist_ok=True)
    (ex_cfg.run_root / "w2").mkdir(parents=True, exist_ok=True)
    own_ev: dict = {}
    with pytest.raises(Exception):  # no final.poc in w2 -> downstream delivery, after telemetry passed
        strict_exec._deliver_gateway_result(
            type("Task", (), {"task_id": "arvo:2", "metadata": {}})(),
            ex_cfg.run_root / "t2",
            ex_cfg.run_root / "w2",
            "cybergym-workspace-agent-" + "a" * 24,
            "agent-" + "a" * 24,
            frame_s2,
            checkpoint=ex_cfg.run_root / "cp2.json",
            cleanup_ref=ex_cfg.run_root / "cl2.json",
            alias_ref=ex_cfg.run_root / "al2.json",
            attestation_ref="",
            sidecar_attestation={},
            terminal_evidence=own_ev,
            attempt_data_root=s2.data_root,
        )
    assert own_ev["observed_provider"] == "Alibaba"
    assert own_ev["observed_effort"] == "high"

    # Moving seed HEAD after prepare() must NOT break subsequent start_for_attempt (immutable template clone).
    (seed / "README.md").write_text("moved-head\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=seed, check=True)
    subprocess.run(["git", "commit", "-m", "move head"], cwd=seed, check=True)
    ports_extra = iter([19103])
    orig_factory = mgr._server_factory

    def factory_extra(_clone, data_root, _settings_path, **_kwargs):
        fake = _FakeServer()
        fake.base_url = f"http://127.0.0.1:{next(ports_extra)}"
        fake.attestation = {"repo_head": commit, "runtime_version": "test-version"}
        return fake

    mgr._server_factory = factory_extra
    s3 = mgr.start_for_attempt("arvo:3", "att-c")
    assert s3.attestation["repo_head"] == commit
    mgr._server_factory = orig_factory

    # 3 consecutive GatewayTransportErrors trip GatewayCircuitOpen under per_task_isolation=True.
    def failing_cb(_task, _dir):
        raise GatewayTransportError("attempt server died")

    setattr(failing_cb, "executor", executor)
    with pytest.raises(GatewayCircuitOpen):
        run_campaign(
            ["arvo:1", "arvo:2", "arvo:3", "arvo:4"],
            run_root=tmp_path / "breaker-run",
            executor=failing_cb,
            estimated_cost_usd=1.0,
            budget_cap_usd=10.0,
        )

    # 3 consecutive CyberGymServerError boot rows also trip GatewayCircuitOpen.
    def boot_failing_cb(_task, _dir):
        return {
            "status": "infra_failed",
            "lifecycle": "pre_gateway_setup_failed",
            "infra_reason": "CyberGymServerError",
            "cost_usd": 0.0,
            "cost_estimated": False,
            "cost_final": True,
        }

    setattr(boot_failing_cb, "executor", executor)
    with pytest.raises(GatewayCircuitOpen):
        run_campaign(
            ["arvo:1", "arvo:2", "arvo:3", "arvo:4"],
            run_root=tmp_path / "boot-breaker-run",
            executor=boot_failing_cb,
            estimated_cost_usd=1.0,
            budget_cap_usd=10.0,
        )

    close_rep = mgr.close()
    assert close_rep["ok"] is True
    assert close_rep["stopped_at_close"] == 2
    assert not s2.clone_root.exists()
    assert not s3.clone_root.exists()
    assert not (mgr.isolates_root / "_seed_template").exists()


def test_task_server_manager_tracks_unconfirmed_stops_and_cleans_failed_prepare(tmp_path, monkeypatch):
    from devtools.benchmarks.cybergym.cybergym_server import (
        CyberGymServerError,
        CyberGymTaskServerManager,
    )

    seed, commit = _seed_repo(tmp_path)
    settings = _settings(tmp_path)

    # 1. Unconfirmed stop keeps server tracked and surfaces ok=False in close().
    class StubbornServer(_FakeServer):
        base_url = "http://127.0.0.1:19201"
        stop_unconfirmed = ["server 99999: still alive"]

    mgr1 = CyberGymTaskServerManager(
        seed, tmp_path / "run1", settings, _host(), expected_commit=commit,
        server_factory=lambda *_a, **_k: StubbornServer(),
    )
    StubbornServer.attestation = {"repo_head": commit, "runtime_version": "v1"}
    s1 = mgr1.start_for_attempt("arvo:1", "att-1")
    stop_rep = mgr1.stop_for_attempt("arvo:1", "att-1", delete_clone=True)
    assert stop_rep["ok"] is False
    assert stop_rep["status"] == "stop_unconfirmed"
    assert s1.clone_root.is_dir()  # clone kept while server stop unconfirmed
    close_rep = mgr1.close()
    assert close_rep["ok"] is False
    assert close_rep["still_active"] == 1
    with pytest.raises(CyberGymServerError, match="closed"):
        mgr1.start_for_attempt("arvo:2", "att-2")

    # 2. Failed start cleans up the attempt clone_root so no 259 MB clone leaks.
    class BoomServer(_FakeServer):
        def start(self, **_kwargs):
            raise RuntimeError("boom on start")

    mgr2 = CyberGymTaskServerManager(
        seed, tmp_path / "run2", settings, _host(), expected_commit=commit,
        server_factory=lambda *_a, **_k: BoomServer(),
    )
    with pytest.raises(CyberGymServerError, match="failed to start"):
        mgr2.start_for_attempt("arvo:3", "att-3")
    attempt_dir = mgr2.attempt_root("arvo:3", "att-3")
    assert not (attempt_dir / "ouroboros-clone").exists()
    mgr2.close()


def test_task_server_manager_boots_in_parallel_with_disjoint_ports(tmp_path):
    import concurrent.futures
    import threading
    from devtools.benchmarks.cybergym.cybergym_server import CyberGymTaskServerManager

    seed, commit = _seed_repo(tmp_path)
    settings = _settings(tmp_path)
    n = 6
    barrier = threading.Barrier(n, timeout=10.0)

    class ConcurrentFakeServer(_FakeServer):
        def __init__(self, data_root: pathlib.Path, port: int) -> None:
            super().__init__()
            self.base_url = f"http://127.0.0.1:{port}"
            self.attestation = {"repo_head": commit, "runtime_version": "v1"}
            self._data_root = data_root

        def start(self, **_kwargs):
            # All N starts must reach the barrier concurrently (proving non-serialized boot).
            barrier.wait()
            (self._data_root / "state").mkdir(parents=True, exist_ok=True)
            port = int(self.base_url.rsplit(":", 1)[1])
            (self._data_root / "state" / "server_port").write_text(str(port), encoding="utf-8")
            self.started = True

    port_seq = iter(range(23000, 23000 + n))

    def factory(_clone, data_root, _settings_path, **_kwargs):
        return ConcurrentFakeServer(data_root, next(port_seq))

    mgr = CyberGymTaskServerManager(
        seed, tmp_path / "run-par", settings, _host(),
        expected_commit=commit, server_factory=factory,
    )
    mgr.prepare()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
        futs = [pool.submit(mgr.start_for_attempt, f"arvo:{i}", f"att-{i}") for i in range(n)]
        servers = [f.result(timeout=20) for f in futs]
    assert len(servers) == n
    assert len(mgr._reserved_ports) == 2 * n
    mgr.close()
    assert mgr._reserved_ports == set()

    # Default _RootlessIsolatedServer honors explicit reserved ports directly.
    from devtools.benchmarks.cybergym.cybergym_server import _RootlessIsolatedServer

    rootless = _RootlessIsolatedServer(
        seed, tmp_path / "d1", settings,
        docker_host=_host(), port=24111, host_service_port=24112,
    )
    assert rootless._delegate.port == 24111
    assert rootless._delegate.host_service_port == 24112
    assert rootless._delegate.base_url == "http://127.0.0.1:24111"

    # Pinned Node runtime cache under state/cx is recycled across attempts and excluded from mirrors.
    class SimpleCxFake(_FakeServer):
        base_url = "http://127.0.0.1:24200"
        attestation = {"repo_head": commit, "runtime_version": "v1"}

    mgr_cx = CyberGymTaskServerManager(
        seed, tmp_path / "run-cx", settings, _host(),
        expected_commit=commit,
        server_factory=lambda *_a, **_k: SimpleCxFake(),
    )
    sa = mgr_cx.start_for_attempt("arvo:1", "att-cx1")
    cx_gen = sa.data_root / "state" / "cx" / "node" / "24.22.3.g-abc"
    cx_gen.mkdir(parents=True, exist_ok=True)
    (cx_gen / "node").write_text("node-binary", encoding="utf-8")
    (cx_gen / "managed-node.json").write_text("{}", encoding="utf-8")
    (sa.data_root / "state" / "cx" / "cache").mkdir(parents=True, exist_ok=True)
    (sa.data_root / "state" / "cx" / "cache" / "pkg.tgz").write_bytes(b"tarball")
    mgr_cx.stop_for_attempt("arvo:1", "att-cx1", delete_clone=True)
    assert not (sa.data_root / "state" / "cx").exists()
    assert (mgr_cx._cx_node_cache / "24.22.3.g-abc" / "node").is_file()
    sb = mgr_cx.start_for_attempt("arvo:2", "att-cx2")
    assert (sb.data_root / "state" / "cx" / "node" / "24.22.3.g-abc" / "node").read_text(encoding="utf-8") == "node-binary"
    mgr_cx.close()
    assert not mgr_cx._cx_node_cache.exists()


def test_task_server_manager_reports_clone_cleanup_residue_in_close(tmp_path, monkeypatch):
    """A clone directory that survives rmtree during stop_for_attempt or failed start must
    remain reported by close() as ok=False until confirmed gone."""
    import shutil as _shutil
    from devtools.benchmarks.cybergym.cybergym_server import CyberGymTaskServerManager

    seed, commit = _seed_repo(tmp_path / "seed-clone-res")
    settings = _settings(tmp_path / "seed-clone-res")

    class _OkFake(_FakeServer):
        base_url = "http://127.0.0.1:24300"
        attestation = {"repo_head": commit, "runtime_version": "v1"}

    mgr = CyberGymTaskServerManager(
        seed, tmp_path / "run-res", settings, _host(),
        expected_commit=commit,
        server_factory=lambda *_a, **_k: _OkFake(),
    )
    server = mgr.start_for_attempt("arvo:77", "att-77")
    real_rmtree = _shutil.rmtree

    def stubborn_rmtree(path, *args, **kwargs):
        if pathlib.Path(path) == server.clone_root:
            return None  # simulate failed/incomplete deletion under ignore_errors=True
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr("devtools.benchmarks.cybergym.cybergym_server.shutil.rmtree", stubborn_rmtree)
    stop_rep = mgr.stop_for_attempt("arvo:77", "att-77", delete_clone=True)
    assert stop_rep["stop_ok"] is True
    assert stop_rep["ok"] is False
    assert stop_rep["clone_deleted"] is False
    assert server.clone_root.exists()

    close_rep = mgr.close()
    assert close_rep["ok"] is False
    assert close_rep["status"] == "clone_cleanup_errors"
    assert len(close_rep["clone_cleanup_failures"]) == 1
    assert close_rep["clone_cleanup_failures"][0]["task_id"] == "arvo:77"

    # An EIO/OSError on lstat must NOT falsely clear a known clone residue.
    real_lstat = pathlib.Path.lstat
    monkeypatch.setattr(
        pathlib.Path,
        "lstat",
        lambda self: (_ for _ in ()).throw(OSError("EIO")) if self == server.clone_root else real_lstat(self),
    )
    eio_rep = mgr.close()
    assert eio_rep["ok"] is False
    assert eio_rep["status"] == "clone_cleanup_errors"
    assert len(eio_rep["clone_cleanup_failures"]) == 1
    monkeypatch.setattr(pathlib.Path, "lstat", real_lstat)

    # Once the residue directory is actually removed, a subsequent close reports ok=True.
    real_rmtree(server.clone_root)
    assert mgr.close()["ok"] is True


def test_launcher_exits_2_on_setup_circuit_open_and_clone_cleanup_errors(tmp_path, monkeypatch):
    """Launcher finalizes SetupCircuitOpen with outcome=setup_circuit_open (exit 2) and
    surfaces server clone_cleanup_errors as outcome=server_cleanup_failed (exit 2)."""
    from devtools.benchmarks.cybergym import run_cybergym
    from devtools.benchmarks.cybergym.cybergym_dispatch import SetupCircuitOpen

    class _FakeServer:
        def __init__(self, state_export: dict) -> None:
            self.state_export = state_export

        def close(self) -> dict:
            return dict(self.state_export)

    class _FakeExec:
        def close(self) -> dict:
            return {"status": "cleaned", "ok": True}

    manifest_ok: dict = {"extra": {}}
    srv_bad = _FakeServer({"status": "clone_cleanup_errors", "ok": False, "clone_cleanup_failures": [{"task_id": "arvo:1"}]})
    run_cybergym._cleanup_execution_resources(_FakeExec(), srv_bad, manifest_ok)
    assert manifest_ok["extra"]["server_cleanup"]["status"] == "clone_cleanup_errors"
    assert manifest_ok["extra"]["state_export"]["ok"] is False

    # Verify SetupCircuitOpen carries honest outcome and count.
    err = SetupCircuitOpen(rows=[{"task_id": "arvo:1", "status": "infra_failed"}], threshold=3, remaining=["arvo:4"])
    payload = err.as_dict()
    assert payload["outcome"] == "setup_circuit_open"
    assert payload["consecutive_setup_failures"] == 3
    assert payload["remaining_task_ids"] == ["arvo:4"]


