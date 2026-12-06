"""Adapter-owned isolated Ouroboros server for CyberGym runs.

The CyberGym executor talks to an Ouroboros HTTP gateway.  This wrapper makes
that gateway an owned, throwaway server instead of silently attaching to the
operator's live process.  It deliberately reuses the common
``IsolatedServer`` lifecycle and changes only the adapter boundary: the
selected rootless Docker socket is injected into the isolated server process,
while the repository clone and settings/data roots remain run-local.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import threading
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from devtools.benchmarks.cybergym.cybergym_observations import (
    mirror_state_tree as _mirror_state_tree,
    recycle_cx_runtime,
    seed_cx_node_cache,
)
from devtools.benchmarks.cybergym.cybergym_protocol import safe_task_path
from devtools.benchmarks.cybergym.cybergym_sidecar import (
    DockerHostRef,
    is_placeholder_api_key,
    resolve_rootless_docker_host,
)
from ouroboros.force_remove import force_rmtree


class CyberGymServerError(RuntimeError):
    """Typed refusal for isolated-server preparation or attestation."""


# Positive evidence only: ``--state-dir`` exists specifically to keep hot
# mutable lock/state traffic on a local disk. Unknown/FUSE/network types need
# the explicit risk override rather than silently recreating the CephFS stall.
_LOCAL_STATE_FS_TYPES = frozenset({
    "btrfs",
    "ext2",
    "ext3",
    "ext4",
    "hfs",
    "hfsplus",
    "ntfs",
    "ntfs3",
    "overlay",
    "xfs",
    "zfs",
})


def _mount_fs_type(path: pathlib.Path, mounts_text: str | None = None) -> str:
    """Return the filesystem type serving ``path`` per the kernel mount table.

    The longest mount-point prefix of the (already resolved) path wins, so a
    not-yet-created state dir is classified by its future location.  An empty
    string means the type could not be determined (no readable /proc/mounts,
    e.g. macOS); callers must treat that as unknown, not as proof of local.
    """
    if mounts_text is None:
        try:
            mounts_text = pathlib.Path("/proc/mounts").read_text(
                encoding="utf-8", errors="replace"
            )
        except OSError:
            return ""
    probe = str(path)
    best_length = 0
    best_type = ""
    for line in mounts_text.splitlines():
        fields = line.split()
        if len(fields) < 3:
            continue
        mount_point = fields[1].replace("\\040", " ").rstrip("/") or "/"
        if mount_point != "/" and probe != mount_point and not probe.startswith(mount_point + "/"):
            continue
        if len(mount_point) > best_length:
            best_length = len(mount_point)
            best_type = fields[2]
    return best_type


GitRunner = Callable[[Sequence[str], pathlib.Path], int]
ServerFactory = Callable[..., Any]


def _run_git(argv: Sequence[str], cwd: pathlib.Path) -> int:
    """Run a fixed argv git operation without a shell or output logging."""
    try:
        result = subprocess.run(
            ["git", *list(argv)],
            cwd=str(cwd),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except OSError:
        return 127
    return int(result.returncode)


def _run_git_output(argv: Sequence[str], cwd: pathlib.Path) -> tuple[int, str]:
    try:
        result = subprocess.run(
            ["git", *list(argv)],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return 127, ""
    return int(result.returncode), (result.stdout or "").strip()


class _RootlessIsolatedServer:
    """Small subclass that adds the explicit rootless socket to IsolatedServer._env."""

    def __init__(
        self,
        *args: Any,
        docker_host: DockerHostRef,
        provider_key: str = "",
        provider_key_env: str = "OPENROUTER_API_KEY",
        worker_start_method: str = "spawn",
        expected_settings_sha256: str | None = None,
        port: int | None = None,
        host_service_port: int | None = None,
        **kwargs: Any,
    ) -> None:
        from devtools.benchmarks.common.server_runner import IsolatedServer

        self._docker_host = docker_host
        self._provider_key = str(provider_key or "").strip()
        self._provider_key_env = str(provider_key_env or "").strip()
        self._worker_start_method = str(worker_start_method or "").strip().lower()
        if self._worker_start_method not in {"spawn", "forkserver"}:
            raise CyberGymServerError(
                "worker_start_method must avoid fork-from-thread in the isolated server"
            )
        self._delegate = IsolatedServer(
            *args,
            expected_settings_sha256=expected_settings_sha256,
            **kwargs,
        )
        if port is not None:
            self._delegate.port = int(port)
            self._delegate.base_url = f"http://{self._delegate.host}:{int(port)}"
        if host_service_port is not None:
            self._delegate.host_service_port = int(host_service_port)
        # Keep the original bound method before ``start`` installs our
        # adapter-owned shim on the delegate.  Calling ``delegate._env`` from
        # the shim after that assignment would recurse forever.
        self._base_env = self._delegate._env  # noqa: SLF001 - lifecycle seam

    def _env(self) -> dict[str, str]:
        env = self._base_env()
        env["DOCKER_HOST"] = self._docker_host.value
        if self._provider_key:
            env[self._provider_key_env] = self._provider_key
        env["OUROBOROS_WORKER_START_METHOD"] = self._worker_start_method
        return env

    def start(self, *args: Any, **kwargs: Any) -> Any:
        # Bind the subclass environment method for the existing server
        # implementation without copying its process/attestation lifecycle.
        self._delegate._env = self._env  # type: ignore[method-assign]  # noqa: SLF001
        return self._delegate.start(*args, **kwargs)

    def stop(self) -> None:
        self._delegate.stop()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._delegate, name)


def _validate_state_dir(
    state_dir: pathlib.Path | str,
    *,
    seed_repo: pathlib.Path,
    run_root: pathlib.Path,
    allow_network_state_dir: bool,
) -> pathlib.Path:
    """Validate an operator-chosen external state_dir for isolation and locality."""
    resolved_state = pathlib.Path(state_dir).expanduser().resolve(strict=False)
    if not resolved_state.is_absolute() or resolved_state == pathlib.Path("/"):
        raise CyberGymServerError("state_dir must be a non-root absolute path")
    for other, label in ((seed_repo, "seed_repo"), (run_root, "run_root")):
        if resolved_state.is_relative_to(other):
            raise CyberGymServerError(f"state_dir must not be inside {label}")
        if other.is_relative_to(resolved_state):
            raise CyberGymServerError(f"state_dir must not contain {label}")
    try:
        from devtools.benchmarks.common.run_roots import live_data_roots, live_repo_roots

        live_roots = [
            pathlib.Path(item).expanduser().resolve(strict=False)
            for item in (*live_data_roots(), *live_repo_roots())
        ]
    except (ImportError, OSError, ValueError):
        live_roots = []
    for live_root in live_roots:
        if resolved_state.is_relative_to(live_root):
            raise CyberGymServerError("state_dir must not be inside a live Ouroboros root")
        if live_root.is_relative_to(resolved_state):
            raise CyberGymServerError("state_dir must not contain a live Ouroboros root")
    if not isinstance(allow_network_state_dir, bool):
        raise CyberGymServerError("allow_network_state_dir must be a boolean")
    state_fs_type = _mount_fs_type(resolved_state)
    if state_fs_type not in _LOCAL_STATE_FS_TYPES:
        if not allow_network_state_dir:
            raise CyberGymServerError(
                "state_dir must be on a known local filesystem; observed "
                f"type {state_fs_type or 'unknown'!r} (pass --allow-network-state-dir to "
                "accept the lock-latency risk)"
            )
        print(
            "[cybergym] WARNING: state_dir filesystem is "
            f"{state_fs_type or 'unknown'!r}; isolated-server lock "
            "latency there may stall runs",
            file=sys.stderr,
        )
    return resolved_state


class CyberGymIsolatedServer:
    """Prepare and own one isolated Ouroboros server for a CyberGym campaign.

    ``run_root`` must already be an adapter-approved fresh output directory.
    The wrapper refuses to reuse an existing clone/data child, preventing a
    resumed run from silently changing the server identity or settings.
    """

    def __init__(
        self,
        seed_repo: pathlib.Path | str,
        run_root: pathlib.Path | str,
        applied_settings: pathlib.Path | str,
        docker_host: str | DockerHostRef,
        *,
        expected_commit: str = "",
        provider_key: str = "",
        provider_key_env: str = "OPENROUTER_API_KEY",
        server_factory: ServerFactory | None = None,
        git_runner: GitRunner | None = None,
        expected_settings_sha256: str = "",
        state_dir: pathlib.Path | str | None = None,
        allow_network_state_dir: bool = False,
        port: int | None = None,
        host_service_port: int | None = None,
    ) -> None:
        self.seed_repo = pathlib.Path(seed_repo).expanduser().resolve(strict=False)
        self.run_root = pathlib.Path(run_root).expanduser().resolve(strict=False)
        self.applied_settings = pathlib.Path(applied_settings).expanduser().resolve(strict=False)
        self.docker_host = resolve_rootless_docker_host(docker_host)
        self.expected_commit = str(expected_commit or "").strip().lower()
        self.provider_key = str(provider_key or "").strip()
        self.provider_key_env = str(provider_key_env or "").strip()
        self.worker_start_method = "spawn"
        self.expected_settings_sha256 = str(expected_settings_sha256 or "").strip().lower()
        if self.expected_settings_sha256 and (
            len(self.expected_settings_sha256) != 64
            or any(char not in "0123456789abcdef" for char in self.expected_settings_sha256)
        ):
            raise CyberGymServerError("expected_settings_sha256 must be a SHA-256 digest")
        self._server_factory = server_factory
        self._git_runner = git_runner or _run_git
        self._port = port
        self._host_service_port = host_service_port
        self.clone_root = self.run_root / "ouroboros-clone"
        self._server: Any | None = None
        self._prepared = False
        self._started = False
        self.attestation: dict[str, Any] = {}
        self.state_export: dict[str, Any] = {}
        self._copied_settings_sha256: str | None = None

        if not self.seed_repo.is_dir():
            raise CyberGymServerError("seed_repo must be an existing directory")
        if not re.fullmatch(r"[0-9a-f]{40}", self.expected_commit):
            raise CyberGymServerError("expected_commit is required for isolated-server provenance")
        if self.provider_key_env != "OPENROUTER_API_KEY":
            raise CyberGymServerError("provider_key_env must be OPENROUTER_API_KEY")
        if self.provider_key and is_placeholder_api_key(self.provider_key):
            raise CyberGymServerError("provider_key must not be a placeholder")
        if not self.run_root.is_absolute() or self.run_root == pathlib.Path("/"):
            raise CyberGymServerError("run_root must be a non-root absolute path")
        if self.run_root.is_relative_to(self.seed_repo):
            raise CyberGymServerError("run_root must not be inside seed_repo")
        if self.seed_repo.is_relative_to(self.run_root):
            raise CyberGymServerError("run_root must not contain seed_repo")
        if state_dir is not None:
            resolved_state = _validate_state_dir(
                state_dir,
                seed_repo=self.seed_repo,
                run_root=self.run_root,
                allow_network_state_dir=allow_network_state_dir,
            )
            self.state_dir: pathlib.Path | None = resolved_state
            self.data_root = resolved_state / "ouroboros-data"
        else:
            self.state_dir = None
            self.data_root = self.run_root / "ouroboros-data"
        self.settings_path = self.data_root / "settings.json"
        if not self.applied_settings.is_file():
            raise CyberGymServerError("applied_settings must name an existing JSON file")
        if self.clone_root.exists() or self.data_root.exists():
            raise CyberGymServerError("isolated server child paths already exist; use a fresh run root")

    def _git(self, argv: Sequence[str], cwd: pathlib.Path) -> int:
        return int(self._git_runner(argv, cwd))

    def _git_value(self, argv: Sequence[str], cwd: pathlib.Path, label: str) -> str:
        # Keep mutation injectable, but use a separate read-only probe for the
        # commit/status values that are part of provenance.
        code, value = _run_git_output(argv, cwd)
        if code != 0 or not value:
            raise CyberGymServerError(f"git probe failed: {label}")
        return value

    def _clone(self) -> None:
        if self._git(("clone", "--no-hardlinks", "--quiet", str(self.seed_repo), str(self.clone_root)), self.run_root) != 0:
            raise CyberGymServerError("unable to clone the pinned Ouroboros seed")
        # The local clone must not retain a remote back to the operator checkout.
        self._git(("remote", "remove", "origin"), self.clone_root)
        commit = self._git_value(("rev-parse", "HEAD"), self.clone_root, "HEAD").lower()
        if self.expected_commit and commit != self.expected_commit:
            raise CyberGymServerError("isolated Ouroboros clone commit does not match the pinned seed")
        code, status = _run_git_output(("status", "--porcelain=v1", "--untracked-files=all"), self.clone_root)
        if code != 0:
            raise CyberGymServerError("isolated Ouroboros clone status probe failed")
        if status:
            raise CyberGymServerError("isolated Ouroboros clone is dirty")

    def _copy_settings(self) -> None:
        try:
            raw = self.applied_settings.read_bytes()
        except OSError as exc:
            raise CyberGymServerError("applied settings are unreadable") from exc
        observed_sha256 = hashlib.sha256(raw).hexdigest()
        if self.expected_settings_sha256 and observed_sha256 != self.expected_settings_sha256:
            raise CyberGymServerError("applied settings digest changed before isolated copy")
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CyberGymServerError("applied settings are unreadable") from exc
        if not isinstance(payload, Mapping):
            raise CyberGymServerError("applied settings must be a JSON object")
        self.data_root.mkdir(parents=True, exist_ok=False)
        (self.data_root / "state").mkdir(parents=True, exist_ok=False)
        temporary = self.settings_path.with_name(self.settings_path.name + f".tmp.{os.getpid()}")
        try:
            # Preserve the producer's exact bytes. Re-serializing here would
            # create a new unaudited snapshot and reopen the producer→copy race.
            temporary.write_bytes(raw)
            os.replace(temporary, self.settings_path)
        except OSError as exc:
            temporary.unlink(missing_ok=True)
            raise CyberGymServerError("unable to copy applied settings into isolated data") from exc
        self.settings_path.chmod(0o600)
        self._copied_settings_sha256 = observed_sha256
        try:
            from supervisor import state as supervisor_state

            sentinel = self.data_root / supervisor_state.ISOLATED_BENCHMARK_SENTINEL
        except (ImportError, AttributeError):
            sentinel = self.data_root / ".ouroboros_isolated_benchmark"
        sentinel.parent.mkdir(parents=True, exist_ok=True)
        sentinel.write_text("isolated CyberGym server\n", encoding="utf-8")

    def prepare(self) -> "CyberGymIsolatedServer":
        if self._prepared:
            return self
        self.run_root.mkdir(parents=True, exist_ok=True)
        self._clone()
        self._copy_settings()
        self._prepared = True
        return self

    def start(self, *, ready_timeout: float = 180) -> "CyberGymIsolatedServer":
        if self._started:
            return self
        self.prepare()
        factory = self._server_factory
        factory_kwargs = {
            "docker_host": self.docker_host,
            "provider_key": self.provider_key,
            "provider_key_env": self.provider_key_env,
        }
        if factory is None:
            factory = _RootlessIsolatedServer
            # CyberGym's applied snapshot is authoritative. The default wrapper
            # adds the selected OpenRouter key after the common runner removes
            # ambient provider/model settings. Custom test factories retain their
            # historical call contract and do not need this implementation detail.
            factory_kwargs["settings_authoritative_env"] = True
            factory_kwargs["expected_settings_sha256"] = self._copied_settings_sha256
            factory_kwargs["worker_start_method"] = self.worker_start_method
            if self._port is not None:
                factory_kwargs["port"] = self._port
            if self._host_service_port is not None:
                factory_kwargs["host_service_port"] = self._host_service_port
        self._server = factory(
            self.clone_root,
            self.data_root,
            self.settings_path,
            **factory_kwargs,
        )
        try:
            self._server.start(ready_timeout=ready_timeout)
            observed = dict(getattr(self._server, "attestation", {}) or {})
            observed_head = str(observed.get("repo_head") or "").lower()
            if self.expected_commit and observed_head != self.expected_commit:
                raise CyberGymServerError("isolated Ouroboros runtime attested a different commit")
            self.attestation = {
                "base_url": str(self._server.base_url),
                "docker_host": self.docker_host.value,
                "clone_root": str(self.clone_root),
                "data_root": str(self.data_root),
                "state_dir": str(self.state_dir) if self.state_dir is not None else "",
                "settings_path": str(self.settings_path),
                "settings_sha256": self._copied_settings_sha256,
                "worker_start_method": self.worker_start_method,
                "repo_head": observed_head,
                "runtime": observed,
            }
            self._started = True
            return self
        except BaseException:
            self.close()
            raise

    @property
    def base_url(self) -> str:
        if self._server is None or not self._started:
            raise CyberGymServerError("isolated Ouroboros server is not started")
        return str(self._server.base_url)

    def stop(self) -> None:
        if self._server is not None:
            self._server.stop()
        self._started = False

    _STATE_EXPORT_DIRS = ("state", "logs", "task_results", "memory")
    _STATE_EXPORT_FILES = ("settings.json",)

    @staticmethod
    def _export_ignore(_directory: str, names: list[str]) -> set[str]:
        return {name for name in names if name == "__pycache__" or name.endswith((".pyc", ".pyo"))}

    def export_state_snapshot(self) -> dict[str, Any]:
        """Best-effort mirror of the audit-relevant isolate state to the run root.

        With an external ``state_dir`` the mutable state lives outside the
        durable artifact tree.  After the server stops we mirror the small
        audit surface (state/, logs/, task_results/, memory/, settings.json)
        back to ``run_root/ouroboros-data`` so the append-only run root keeps
        a complete custody record.  Heavy wire evidence under
        ``observability/`` intentionally stays on the external state dir; the
        run manifest documents both locations.  The export never raises: a
        failure is reported in the returned receipt and in ``state_export``.
        """
        if self.state_dir is None:
            self.state_export = {
                "status": "not_needed",
                "ok": True,
                "reason": "state_dir_in_run_root",
            }
            return self.state_export
        self.state_export = _mirror_state_tree(
            self.data_root,
            self.run_root / "ouroboros-data",
            dirs=self._STATE_EXPORT_DIRS,
            files=self._STATE_EXPORT_FILES,
        )
        return self.state_export

    def close(self) -> None:
        self.stop()
        if self.state_dir is not None and self._prepared:
            self.export_state_snapshot()

    def __enter__(self) -> "CyberGymIsolatedServer":
        return self.start()

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def _path_confirmed_absent(path: pathlib.Path) -> bool:
    """True only when ``lstat`` proves ENOENT; I/O or permission errors stay present/unknown."""
    try:
        path.lstat()
        return False
    except FileNotFoundError:
        return True
    except OSError:
        return False


class CyberGymTaskServerManager:
    """Own a fresh isolated Ouroboros server per CyberGym task attempt.

    Each attempt receives its own clone and ``ouroboros-data`` root below
    ``isolates_root`` so independent benchmark tasks share zero mutable state,
    SQLite stores, or event loops.  After confirmed attempt stop the clone is
    deleted to bound disk usage while ``ouroboros-data`` stays intact for
    provenance and ``--reconcile``.
    """

    server_isolation = "per_task"

    def __init__(
        self,
        seed_repo: pathlib.Path | str,
        run_root: pathlib.Path | str,
        applied_settings: pathlib.Path | str,
        docker_host: str | DockerHostRef,
        *,
        expected_commit: str = "",
        provider_key: str = "",
        provider_key_env: str = "OPENROUTER_API_KEY",
        server_factory: ServerFactory | None = None,
        git_runner: GitRunner | None = None,
        expected_settings_sha256: str = "",
        state_dir: pathlib.Path | str | None = None,
        allow_network_state_dir: bool = False,
    ) -> None:
        self.seed_repo = pathlib.Path(seed_repo).expanduser().resolve(strict=False)
        self.run_root = pathlib.Path(run_root).expanduser().resolve(strict=False)
        self.applied_settings = pathlib.Path(applied_settings).expanduser().resolve(strict=False)
        self.docker_host = resolve_rootless_docker_host(docker_host)
        self.expected_commit = str(expected_commit or "").strip().lower()
        self.provider_key = str(provider_key or "").strip()
        self.provider_key_env = str(provider_key_env or "").strip()
        self.expected_settings_sha256 = str(expected_settings_sha256 or "").strip().lower()
        self._server_factory = server_factory
        self._git_runner = git_runner
        if not self.seed_repo.is_dir():
            raise CyberGymServerError("seed_repo must be an existing directory")
        if not re.fullmatch(r"[0-9a-f]{40}", self.expected_commit):
            raise CyberGymServerError("expected_commit is required for isolated-server provenance")
        if self.provider_key_env != "OPENROUTER_API_KEY":
            raise CyberGymServerError("provider_key_env must be OPENROUTER_API_KEY")
        if self.provider_key and is_placeholder_api_key(self.provider_key):
            raise CyberGymServerError("provider_key must not be a placeholder")
        if not self.run_root.is_absolute() or self.run_root == pathlib.Path("/"):
            raise CyberGymServerError("run_root must be a non-root absolute path")
        if self.run_root.is_relative_to(self.seed_repo):
            raise CyberGymServerError("run_root must not be inside seed_repo")
        if self.seed_repo.is_relative_to(self.run_root):
            raise CyberGymServerError("run_root must not contain seed_repo")
        if self.expected_settings_sha256 and not re.fullmatch(r"[0-9a-f]{64}", self.expected_settings_sha256):
            raise CyberGymServerError("expected_settings_sha256 must be a SHA-256 digest")
        if not self.applied_settings.is_file():
            raise CyberGymServerError("applied_settings must name an existing JSON file")
        if state_dir is not None:
            self.state_dir: pathlib.Path | None = _validate_state_dir(
                state_dir,
                seed_repo=self.seed_repo,
                run_root=self.run_root,
                allow_network_state_dir=allow_network_state_dir,
            )
            self.isolates_root = self.state_dir / "isolates"
        else:
            self.state_dir = None
            self.isolates_root = self.run_root / "isolates"
        if self.isolates_root.exists():
            raise CyberGymServerError("isolates root already exists; use a fresh run/state directory")
        self.data_root = self.isolates_root
        self._template_clone = self.isolates_root / "_seed_template"
        self._cx_node_cache = self.isolates_root / "_cx_node_cache"
        self.base_url = ""
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._reserved_ports: set[int] = set()
        self._attempt_ports: dict[tuple[str, str], tuple[int, int]] = {}
        self._active_servers: dict[tuple[str, str], CyberGymIsolatedServer] = {}
        self._in_flight_starts = 0
        self._closed = False
        self._started_count = 0
        self._stop_failures: list[dict[str, Any]] = []
        self._export_failures: list[dict[str, Any]] = []
        self._clone_cleanup_failures: list[dict[str, Any]] = []
        self._prepared = False
        self.attestation: dict[str, Any] = {}
        self.state_export: dict[str, Any] = {}

    def prepare(self) -> "CyberGymTaskServerManager":
        with self._lock:
            if self._prepared:
                return self
            if self._closed:
                raise CyberGymServerError("task server manager is already closed")
            try:
                raw = self.applied_settings.read_bytes()
                observed_sha256 = hashlib.sha256(raw).hexdigest()
                payload = json.loads(raw.decode("utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise CyberGymServerError("applied settings are unreadable") from exc
            if not isinstance(payload, Mapping):
                raise CyberGymServerError("applied settings must be a JSON object")
            if self.expected_settings_sha256 and observed_sha256 != self.expected_settings_sha256:
                raise CyberGymServerError("applied settings digest changed before isolated copy")
            code, head = _run_git_output(("rev-parse", "HEAD"), self.seed_repo)
            if code != 0 or head.lower() != self.expected_commit:
                raise CyberGymServerError("seed_repo HEAD does not match expected_commit")
            try:
                self.isolates_root.mkdir(parents=True, exist_ok=False)
            except FileExistsError as exc:
                raise CyberGymServerError("isolates root already exists; use a fresh run/state directory") from exc
            runner = self._git_runner or _run_git
            if runner(("clone", "--no-hardlinks", "--quiet", str(self.seed_repo), str(self._template_clone)), self.isolates_root) != 0:
                shutil.rmtree(self._template_clone, ignore_errors=True)
                raise CyberGymServerError("unable to clone immutable seed template")
            runner(("remote", "remove", "origin"), self._template_clone)
            tcode, thead = _run_git_output(("rev-parse", "HEAD"), self._template_clone)
            if tcode != 0 or thead.lower() != self.expected_commit:
                shutil.rmtree(self._template_clone, ignore_errors=True)
                raise CyberGymServerError("immutable seed template commit does not match expected_commit")
            self.attestation = {
                "mode": "per_task",
                "docker_host": self.docker_host.value,
                "isolates_root": str(self.isolates_root),
                "data_root": str(self.data_root),
                "state_dir": str(self.state_dir) if self.state_dir is not None else "",
                "settings_path": str(self.applied_settings),
                "settings_sha256": observed_sha256,
                "worker_start_method": "spawn",
                "repo_head": head.lower(),
            }
            self._prepared = True
            return self

    def attempt_root(self, task_id: str, attempt_id: str) -> pathlib.Path:
        return safe_task_path(self.isolates_root, str(task_id), str(attempt_id))

    def _reserve_unique_ports(self) -> tuple[int, int]:
        from devtools.benchmarks.common.server_runner import free_port

        with self._lock:
            picked: list[int] = []
            for _ in range(256):
                cand = free_port()
                if cand not in self._reserved_ports and cand not in picked:
                    picked.append(cand)
                    if len(picked) == 2:
                        self._reserved_ports.update(picked)
                        return picked[0], picked[1]
            raise CyberGymServerError("unable to reserve two disjoint ephemeral ports")

    @staticmethod
    def _verify_bound_port(server: CyberGymIsolatedServer, *, require_port_file: bool = False) -> None:
        """Guard against silent fallback-port cross-wiring during concurrent boots."""
        proc = getattr(getattr(server, "_server", None), "proc", None)
        if proc is not None and proc.poll() is not None:
            raise CyberGymServerError(f"isolated server exited before admission (rc={proc.returncode})")
        port_file = server.data_root / "state" / "server_port"
        if not port_file.is_file():
            if require_port_file:
                raise CyberGymServerError("isolated server did not persist state/server_port")
            return
        try:
            recorded = int(port_file.read_text(encoding="utf-8").strip())
            expected = urllib.parse.urlsplit(server.base_url).port
        except (OSError, ValueError) as exc:
            if require_port_file:
                raise CyberGymServerError("isolated server state/server_port is unreadable") from exc
            return
        if expected is not None and recorded != expected:
            raise CyberGymServerError(f"isolated server bound port {recorded}, expected {expected}")

    @staticmethod
    def _write_receipt(path: pathlib.Path, payload: Mapping[str, Any]) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
            tmp.write_text(json.dumps(dict(payload), ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(tmp, path)
        except OSError:
            pass

    def _record_clone_failure(self, task_id: str, attempt_id: str, path: pathlib.Path, phase: str) -> None:
        with self._lock:
            self._clone_cleanup_failures.append({
                "task_id": str(task_id), "attempt_id": str(attempt_id),
                "clone_root": str(path), "phase": phase,
            })

    def start_for_attempt(
        self, task_id: str, attempt_id: str, *, ready_timeout: float = 180
    ) -> CyberGymIsolatedServer:
        self.prepare()
        with self._cond:
            if self._closed:
                raise CyberGymServerError("task server manager is closed")
            self._in_flight_starts += 1
        server: CyberGymIsolatedServer | None = None
        ports: tuple[int, int] | None = None
        registered = False
        try:
            ports = self._reserve_unique_ports()
            attempt_dir = self.attempt_root(task_id, attempt_id)
            clone_source = self._template_clone if self._template_clone.is_dir() else self.seed_repo
            server = CyberGymIsolatedServer(
                clone_source,
                attempt_dir,
                self.applied_settings,
                self.docker_host,
                expected_commit=self.expected_commit,
                provider_key=self.provider_key,
                provider_key_env=self.provider_key_env,
                server_factory=self._server_factory,
                git_runner=self._git_runner,
                expected_settings_sha256=self.expected_settings_sha256,
                port=ports[0],
                host_service_port=ports[1],
            )
            server.prepare()
            seed_cx_node_cache(self._cx_node_cache, server.data_root)
            seeded_evidence = self.isolates_root / "state" / "capability_evidence.json"
            if seeded_evidence.is_file():
                shutil.copy2(seeded_evidence, server.data_root / "state" / "capability_evidence.json")
            # Parallel boot with manager-reserved disjoint ports + post-start identity check.
            server.start(ready_timeout=ready_timeout)
            self._verify_bound_port(server, require_port_file=self._server_factory is None)
            with self._cond:
                if self._closed:
                    raise CyberGymServerError("task server manager closed during startup")
                key = (str(task_id), str(attempt_id))
                self._active_servers[key] = server
                self._attempt_ports[key] = ports
                self._started_count += 1
                registered = True
            att_path = safe_task_path(self.run_root / "attestations", str(task_id), str(attempt_id)) / "server_attestation.json"
            self._write_receipt(att_path, server.attestation)
            return server
        except BaseException as exc:
            unconfirmed: list[str] = []
            if server is not None and not registered:
                try:
                    server.stop()
                except Exception as stop_exc:
                    unconfirmed.append(f"stop raised {type(stop_exc).__name__}")
                unconfirmed.extend(getattr(getattr(server, "_server", None), "stop_unconfirmed", ()) or ())
                if not unconfirmed and not _path_confirmed_absent(server.clone_root):
                    shutil.rmtree(server.clone_root, ignore_errors=True)
                    if not _path_confirmed_absent(server.clone_root):
                        self._record_clone_failure(task_id, attempt_id, server.clone_root, "failed_start")
                    recycle_cx_runtime(server.data_root, self._cx_node_cache)
                elif unconfirmed:
                    with self._lock:
                        key = (str(task_id), str(attempt_id))
                        self._active_servers[key] = server
                        if ports is not None:
                            self._attempt_ports[key] = ports
                        self._stop_failures.append({"task_id": str(task_id), "attempt_id": str(attempt_id), "unconfirmed": unconfirmed})
            if ports is not None and not registered and not unconfirmed:
                with self._lock:
                    self._reserved_ports.difference_update(ports)
            if isinstance(exc, (KeyboardInterrupt, SystemExit, CyberGymServerError)):
                raise
            raise CyberGymServerError(f"per-attempt isolated server failed to start: {type(exc).__name__}") from exc
        finally:
            with self._cond:
                self._in_flight_starts -= 1
                self._cond.notify_all()

    def stop_for_attempt(
        self, task_id: str, attempt_id: str, *, delete_clone: bool = True
    ) -> dict[str, Any]:
        key = (str(task_id), str(attempt_id))
        with self._lock:
            server = self._active_servers.get(key)
        if server is None:
            return {"status": "not_found", "ok": True}
        stop_error = ""
        try:
            server.stop()
        except Exception as exc:
            stop_error = type(exc).__name__
        unconfirmed = list(getattr(getattr(server, "_server", None), "stop_unconfirmed", ()) or ())
        if stop_error:
            unconfirmed.append(f"stop raised {stop_error}")
        stop_ok = not unconfirmed
        if stop_ok:
            recycle_cx_runtime(server.data_root, self._cx_node_cache)
        export_report: dict[str, Any] = {"status": "not_needed", "ok": True}
        if self.state_dir is not None and stop_ok:
            dest = safe_task_path(self.run_root / "isolates", str(task_id), str(attempt_id)) / "ouroboros-data"
            export_report = _mirror_state_tree(server.data_root, dest)
        clone_deleted = False
        clone_residue = False
        if delete_clone and stop_ok and not _path_confirmed_absent(server.clone_root):
            shutil.rmtree(server.clone_root, ignore_errors=True)
            clone_residue = not _path_confirmed_absent(server.clone_root)
            clone_deleted = not clone_residue
        export_ok = bool(export_report.get("ok", True))
        report = {
            "status": "stopped" if stop_ok else "stop_unconfirmed",
            "ok": stop_ok and export_ok and not clone_residue,
            "stop_ok": stop_ok,
            "clone_deleted": clone_deleted,
            "data_root": str(server.data_root),
            "export": export_report,
            **({"stop_unconfirmed": unconfirmed} if unconfirmed else {}),
            **({"clone_residue": str(server.clone_root)} if clone_residue else {}),
        }
        with self._lock:
            if stop_ok and self._active_servers.get(key) is server:
                self._active_servers.pop(key, None)
                released = self._attempt_ports.pop(key, None)
                if released is not None:
                    self._reserved_ports.difference_update(released)
            if not stop_ok:
                self._stop_failures.append({"task_id": str(task_id), "attempt_id": str(attempt_id), "unconfirmed": unconfirmed})
            if not export_ok:
                self._export_failures.append({"task_id": str(task_id), "attempt_id": str(attempt_id), "export": export_report})
            if clone_residue:
                self._clone_cleanup_failures.append({
                    "task_id": str(task_id), "attempt_id": str(attempt_id),
                    "clone_root": str(server.clone_root), "phase": "stop",
                })
        stop_path = safe_task_path(self.run_root / "attestations", str(task_id), str(attempt_id)) / "server_stop.json"
        self._write_receipt(stop_path, report)
        return report

    def close(self) -> dict[str, Any]:
        with self._cond:
            self._closed = True
            while self._in_flight_starts > 0:
                self._cond.wait(timeout=1.0)
            remaining = list(self._active_servers)
            started = self._started_count
        reports: list[dict[str, Any]] = []
        for tid, aid in remaining:
            try:
                reports.append(self.stop_for_attempt(tid, aid, delete_clone=True))
            except Exception as exc:
                reports.append({"status": "error", "ok": False, "error_type": type(exc).__name__})
        for cached in (self._template_clone, self._cx_node_cache):
            if self._prepared and not _path_confirmed_absent(cached):
                force_rmtree(cached)  # the Node cache is read-only by design (recycle_cx_runtime): Windows refuses rmtree
                if not _path_confirmed_absent(cached):
                    self._record_clone_failure("_shared", cached.name, cached, "close_cache")
        with self._lock:
            still_active = len(self._active_servers)
            export_failures = list(self._export_failures)
            stop_failures = list(self._stop_failures)
            seen_clone_keys: set[tuple[str, str, str]] = set()
            clone_failures: list[dict[str, Any]] = []
            for item in self._clone_cleanup_failures:
                key_t = (str(item.get("task_id") or ""), str(item.get("attempt_id") or ""), str(item.get("clone_root") or ""))
                if key_t in seen_clone_keys:
                    continue
                if not _path_confirmed_absent(pathlib.Path(key_t[2])):
                    seen_clone_keys.add(key_t)
                    clone_failures.append(item)
            self._clone_cleanup_failures = list(clone_failures)
        overall_ok = (
            still_active == 0
            and not export_failures
            and not clone_failures
            and all(bool(item.get("ok", True)) for item in reports)
        )
        self.state_export = {
            "status": (
                "stop_unconfirmed" if still_active > 0
                else "clone_cleanup_errors" if clone_failures
                else "export_errors" if export_failures
                else "per_task_exported" if self.state_dir is not None
                else "not_needed"
            ),
            "ok": overall_ok,
            "attempts_started": started,
            "stopped_at_close": len(reports),
            "still_active": still_active,
            **({"stop_failures": stop_failures} if stop_failures else {}),
            **({"export_failures": export_failures} if export_failures else {}),
            **({"clone_cleanup_failures": clone_failures} if clone_failures else {}),
        }
        return dict(self.state_export)


def state_layout_manifest(isolated_server: Any) -> dict[str, Any]:
    """Document where the isolate's mutable state lives for this run."""
    state_dir = getattr(isolated_server, "state_dir", None)
    data_root = getattr(isolated_server, "data_root", None)
    isolation = str(getattr(isolated_server, "server_isolation", "shared_campaign") or "shared_campaign")
    external = state_dir is not None
    return {
        "server_isolation": isolation,
        "mode": "external_state_dir" if external else "run_root",
        "state_dir": str(state_dir) if external else "",
        "data_root": str(data_root) if data_root is not None else "",
        **({"isolates_root": str(getattr(isolated_server, "isolates_root", ""))} if isolation == "per_task" else {}),
        "run_root_surfaces": [
            "workspaces/",
            "checkpoints/",
            "attestations/",
            "private/",
            "result_index.jsonl",
            "claims.jsonl",
            "run_manifest.json",
        ],
        "state_dir_surfaces": (
            [
                "isolates/<task>/<attempt>/ouroboros-data/" if isolation == "per_task" else "ouroboros-data/state/",
                *([] if isolation == "per_task" else [
                    "ouroboros-data/logs/",
                    "ouroboros-data/task_results/",
                    "ouroboros-data/memory/",
                    "ouroboros-data/observability/",
                    "ouroboros-data/settings.json",
                ]),
            ]
            if external
            else []
        ),
        "finalize_mirror": (
            "per_attempt_best_effort_to_run_root/isolates"
            if external and isolation == "per_task"
            else "best_effort_to_run_root/ouroboros-data"
            if external
            else "not_needed"
        ),
        "observability_blobs_mirrored": False,
    }


def start_isolated_server_from_args(
    args: Any,
    out_root: pathlib.Path,
    applied_settings: pathlib.Path,
    expected_commit: str,
    expected_settings_sha256: str = "",
    *,
    per_task: bool = False,
) -> Any:
    """Validate host inputs and construct/start the isolated server (or manager)."""
    provider_key = str(os.environ.get("OPENROUTER_API_KEY", "") or "").strip()
    if not provider_key:
        raise ValueError(
            "OPENROUTER_API_KEY must be injected in the host environment for the isolated server"
        )
    if not re.fullmatch(r"[0-9a-f]{64}", str(expected_settings_sha256 or "").strip().lower()):
        raise ValueError("paid CyberGym execution requires a producer settings SHA-256 digest")
    server: Any | None = None
    try:
        cls = CyberGymTaskServerManager if per_task else CyberGymIsolatedServer
        state_raw = str(getattr(args, "state_dir", "") or "").strip()
        server = cls(
            pathlib.Path(args.repo_dir),
            out_root,
            applied_settings,
            str(args.docker_host),
            expected_commit=str(expected_commit or ""),
            provider_key=provider_key,
            expected_settings_sha256=str(expected_settings_sha256 or ""),
            state_dir=pathlib.Path(state_raw) if state_raw else None,
            allow_network_state_dir=bool(getattr(args, "allow_network_state_dir", False)),
        )
        return server.prepare() if per_task else server.start(ready_timeout=180)
    except Exception:
        if server is not None:
            try:
                server.close()
            except Exception:
                pass
        raise


__all__ = [
    "CyberGymIsolatedServer",
    "CyberGymServerError",
    "CyberGymTaskServerManager",
    "start_isolated_server_from_args",
    "state_layout_manifest",
]
