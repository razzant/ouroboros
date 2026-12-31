"""Harbor installed-agent entrypoint for evaluating full Ouroboros in Terminal-Bench.

This adapter intentionally does not translate Ouroboros decisions into shell
commands. Harbor starts a task container, this class installs Ouroboros inside
that container, starts the normal Ouroboros server/supervisor, and submits the
Terminal-Bench instruction as an external workspace task rooted at ``/app``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shlex
import shutil
import sys
import tempfile
import textwrap
import time
import urllib.error
import urllib.request
from hashlib import sha256
from pathlib import Path
from typing import Any

from devtools.benchmarks.common.manifests import openrouter_key_remaining, repo_provenance, write_json
from devtools.benchmarks.common.model_slots import (
    container_subagents_setting, pin_single_model, read_benchmark_settings, review_pool_projection,
)
from devtools.benchmarks.common.result_index import RUNTIME_TRUNCATION_REASON_CODES
from devtools.benchmarks.common.run_profile import NO_WEB_TOOLS, task_receipt
from devtools.benchmarks.terminal_bench import container_profile

try:  # Harbor is an optional benchmark dependency.
    from harbor.agents.installed.base import BaseInstalledAgent
    from harbor.environments.base import BaseEnvironment
    from harbor.models.agent.context import AgentContext
except Exception:  # pragma: no cover - exercised when Harbor is absent.
    BaseInstalledAgent = object  # type: ignore[assignment]
    BaseEnvironment = Any  # type: ignore[assignment]
    AgentContext = Any  # type: ignore[assignment]
try:
    from harbor.trial.errors import AgentTimeoutError as _AgentTimeoutError
except Exception:  # pragma: no cover
    _AgentTimeoutError = asyncio.TimeoutError  # type: ignore[assignment,misc]


_CONTAINER_SRC = "/opt/ouroboros-src"
_CONTAINER_VENV = "/opt/ouroboros-venv"
# Optional host-mounted pip wheel cache (mount a host dir here via Harbor --mounts to make the
# per-trial Ouroboros pip install offline-fast and resilient to mirror/network drops). Safe by
# default: if nothing is mounted at this path it is just an ephemeral in-container cache dir, so
# behavior is unchanged. pip keys cached wheels by (name, version, python-tag, platform-tag), so a
# single shared cache is correct across heterogeneous task images (py3.11/3.12, different glibc) and
# concurrency-safe (atomic-rename writes of identical content). See run_tb.py OBO_TB_PIP_CACHE.
_CONTAINER_PIP_CACHE = "/opt/ouro-pip-cache"
_CONTAINER_DATA = "/logs/agent/ouroboros-data"
_CONTAINER_WORKSPACE = "/app"
_SERVER_URL = "http://127.0.0.1:8765"
_SECRET_ENV_KEYS = container_profile.SECRET_KEYS
log = logging.getLogger(__name__)


def _workspace_root() -> Path:
    return Path(__file__).resolve().parents[4]


def _default_host_settings_path() -> Path:
    return Path(os.environ.get("OUROBOROS_SETTINGS_PATH") or _workspace_root() / "data" / "settings.json")


def _json_load(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _json_object(path: Path) -> dict[str, Any]:
    value = _json_load(path)
    return value if isinstance(value, dict) else {}


def review_cycles_provenance(settings: dict[str, Any], agent_env: dict[str, str] | None = None) -> dict[str, str]:
    """The paid review-cycle cap a trial runs under and which source decided, redacting invalid values."""
    from ouroboros.review_cycles import UNLIMITED, default_review_max_cycles, parse_review_max_cycles

    key = "OUROBOROS_REVIEW_MAX_CYCLES"
    found = [(src, v) for src, v in (("agent_env", (agent_env or {}).get(key)), ("env", os.environ.get(key)),
                                     ("settings", settings.get(key))) if v is not None]
    source, value = found[0] if found else ("default", "")
    default = {"review_max_cycles": str(default_review_max_cycles()), "review_max_cycles_source": "default"}
    if value in (None, ""):
        return default
    try:
        parsed = parse_review_max_cycles(value)
    except (TypeError, ValueError):
        return {**default, "review_max_cycles_invalid": source}
    return {"review_max_cycles": UNLIMITED if parsed is None else str(parsed), "review_max_cycles_source": source}


def _newest_task_toml(package_dir: Path) -> Path | None:
    """``task.toml`` of the newest cached version under ``<cache>/<org>/<name>`` (no stale digest)."""
    matches = sorted(package_dir.glob("*/task.toml"))
    return max(matches, key=lambda path: path.stat().st_mtime) if matches else None


# One component of a Harbor package name (``harbor.constants.ORG_NAME_PATTERN``) and a package digest.
_PACKAGE_PART = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_DIGEST_HEX = re.compile(r"[0-9a-f]{64}")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _secret_shaped_source_name(name: str) -> bool:
    lower = name.lower()
    secret_extensions = (".json", ".yaml", ".yml", ".toml", ".ini", ".txt")
    if lower.startswith(".env") or lower.endswith(".env") or ".env." in lower:
        return True
    if lower.endswith((".key", ".pem", ".pfx", ".p12")):
        return True
    if lower in {".git-credentials", ".netrc", ".npmrc", ".pypirc", "id_ed25519", "id_rsa"}:
        return True
    if lower in {"credentials.json", "token.json", "secrets.json", "secrets.yaml", "secrets.yml", "secrets.toml"}:
        return True
    if any(token in lower for token in ("secret", "credential", "token", "service-account")):
        return lower.endswith(secret_extensions)
    return False


def _copy_clean_source(source: Path, target: Path) -> None:
    excluded_dirs = {
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "__pycache__",
        "build",
        "data",
        "data_evaluated",
        "dist",
        "node-standalone",
        "node_modules",
        "python-standalone",
        "venv",
    }
    excluded_suffixes = {".pyc", ".pyo"}
    excluded_names = {
        ".DS_Store",
        ".env.example",
        ".release_notes.md",
        "repo.bundle",
        "repo_bundle_manifest.json",
    }

    def ignore(_: str, names: list[str]) -> set[str]:
        ignored: set[str] = set()
        for name in names:
            if name in excluded_dirs or name in excluded_names:
                ignored.add(name)
                continue
            if _secret_shaped_source_name(name):
                ignored.add(name)
                continue
            if any(name.endswith(suffix) for suffix in excluded_suffixes):
                ignored.add(name)
        return ignored

    shutil.copytree(source, target, ignore=ignore, symlinks=True)


def _tree_digest(root: Path) -> dict[str, Any]:
    digest = sha256()
    file_count = 0
    symlink_count = 0
    byte_count = 0
    for path in sorted(root.rglob("*"), key=lambda item: str(item.relative_to(root))):
        rel = str(path.relative_to(root)).replace(os.sep, "/")
        if path.is_symlink():
            symlink_count += 1
            digest.update(f"L\0{rel}\0{os.readlink(path)}\0".encode("utf-8", errors="replace"))
            continue
        if not path.is_file():
            continue
        file_count += 1
        size = path.stat().st_size
        byte_count += int(size)
        digest.update(f"F\0{rel}\0{size}\0".encode("utf-8", errors="replace"))
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return {
        "sha256": digest.hexdigest(),
        "files": file_count,
        "symlinks": symlink_count,
        "bytes": byte_count,
    }


def _source_copy_provenance(source: Path, copied_tree: Path | None = None) -> dict[str, Any]:
    provenance = repo_provenance(source)
    provenance["copy_policy"] = {
        "schema": "ouroboros.benchmark.source_copy.v1",
        "git_dir_copy_allowed": False,
        "runtime_data_copy_allowed": False,
        "secret_shaped_file_copy_allowed": False,
        "copy_target": _CONTAINER_SRC,
    }
    if copied_tree is not None:
        provenance["copied_tree"] = _tree_digest(copied_tree)
    return provenance


class OuroborosTerminalBenchAgent(BaseInstalledAgent):
    """Install and run full Ouroboros inside the Terminal-Bench task container."""

    SUPPORTS_WINDOWS = False

    def __init__(
        self,
        logs_dir: Path,
        model_name: str = "ouroboros-inside",
        *args: Any,
        **kwargs: Any,
    ) -> None:
        workspace_dir = str(kwargs.pop("workspace_dir", _CONTAINER_WORKSPACE))
        host_settings_path = str(kwargs.pop("host_settings_path", ""))
        # Absent in a job config written before this kwarg existed: that job was built from the whole file.
        named = kwargs.pop("host_settings_named", bool(host_settings_path))
        self.host_settings_named = str(named).strip().lower() in ("1", "true", "yes", "on")
        install_timeout_sec = int(kwargs.pop("install_timeout_sec", 900))
        server_start_timeout_sec = int(kwargs.pop("server_start_timeout_sec", 180))
        task_timeout_sec = kwargs.pop("task_timeout_sec", None)
        openrouter_min_credit_usd = float(kwargs.pop("openrouter_min_credit_usd", os.environ.get("OUROBOROS_BENCH_OPENROUTER_MIN_CREDIT_USD", 5.0)))
        # 3-4 decomposition slots for the agent's own subagents (the root takes one lane).
        # Historic reason: `plan_task` used to run pooled planning scouts, so 1 worker forced a
        # capacity-degraded fallback. Since the 2026-08-15 spec-gate redesign plan review runs
        # NO scouts and needs no pool; the default stays 4 because container memory (a full
        # python process per worker) is what bounds it.
        max_workers = int(kwargs.pop("max_workers", 4))  # v6.55.0: 3-4 subagent slots (root takes one); 10 would blow container memory (full python proc per worker)
        runtime_mode = str(kwargs.pop("runtime_mode", "pro"))
        # Safety mode: configurable (full|light|off). Default light keeps the v6.55.0
        # scaffold behavior (LLM safety for integration tools only); off disables the
        # LLM safety pass entirely for a fully-disposable jail. Deterministic guards
        # are unaffected either way.
        safety_mode = str(kwargs.pop("safety_mode", "light")).strip().lower()
        if safety_mode not in ("full", "light", "off"):
            safety_mode = "light"
        task_review_mode = str(kwargs.pop("task_review_mode", "auto"))
        disable_agent_web = str(kwargs.pop("disable_agent_web", "true")).strip().lower() not in (
            "0", "false", "no", "off", "",
        )
        dataset = str(kwargs.pop("dataset", "") or "")
        allow_subagents = str(kwargs.pop("allow_subagents", "false")).strip().lower() in ("1", "true", "yes", "on")
        context_mode = str(kwargs.pop("context_mode", "") or "").strip().lower()
        websearch_backend = str(kwargs.pop("websearch_backend", "") or "").strip().lower()
        starter_skills = kwargs.pop("starter_skills", None)
        ouroboros_model = str(kwargs.pop("ouroboros_model", ""))
        raw_light = str(kwargs.pop("ouroboros_light_model", "") or "")
        ouroboros_light_model = raw_light or ouroboros_model or "google/gemini-3.5-flash"
        self._roster_sha256 = kwargs.pop("container_roster_sha256", "")
        delivery = kwargs.pop("fixed_review_delivery", "")
        self._fixed_slots = pin_single_model(
            ouroboros_model, target={}, light_model=ouroboros_light_model, review_delivery=delivery,
            review_slots=int(kwargs.pop("fixed_review_slots", 1)), review_effort=kwargs.pop("fixed_review_effort", ""),
        ) if delivery else {}
        leave_server_running_for_verifier = bool(kwargs.pop("leave_server_running_for_verifier", True))
        reasoning_effort = str(kwargs.pop("reasoning_effort", "") or "").strip().lower() or None
        try:
            super().__init__(*args, logs_dir=logs_dir, model_name=model_name, **kwargs)
        except TypeError:
            super().__init__()
            self.logs_dir = Path(logs_dir)
            self.model_name = model_name
        self.workspace_dir = workspace_dir
        self.host_settings_path = Path(
            host_settings_path
            or os.environ.get("OUROBOROS_SETTINGS_PATH")
            or _default_host_settings_path()
        ).expanduser()
        self.install_timeout_sec = int(install_timeout_sec)
        self.server_start_timeout_sec = int(server_start_timeout_sec)
        self.task_timeout_sec = (
            int(task_timeout_sec)
            if task_timeout_sec is not None and int(task_timeout_sec) > 0
            else None
        )
        self.openrouter_min_credit_usd = float(openrouter_min_credit_usd)
        self.max_workers = int(max_workers)
        self.runtime_mode = runtime_mode
        self.safety_mode = safety_mode
        self.task_review_mode = task_review_mode
        self.disable_agent_web = bool(disable_agent_web)
        self.dataset = dataset
        self.allow_subagents = allow_subagents
        self.context_mode = context_mode if context_mode in ("nano", "low", "max") else ""
        self.websearch_backend = websearch_backend
        self.starter_skills = starter_skills
        self.ouroboros_model = ouroboros_model
        self.ouroboros_light_model = ouroboros_light_model
        self.leave_server_running_for_verifier = bool(leave_server_running_for_verifier)
        self.reasoning_effort = reasoning_effort
        self._run_summary: dict[str, Any] = {}
        self._origins: dict[str, str] = {}
        self._server_observation: dict[str, Any] = {"available": False, "reason": "server_not_started"}
        self._run_started_monotonic: float | None = None
        self._task_timeout_source = "kwarg" if self.task_timeout_sec is not None else ""
        self._task_timeout_manifest_sec: float | None = None

    @staticmethod
    def name() -> str:
        return "Ouroboros Installed"

    def version(self) -> str | None:
        try:
            version = (_repo_root() / "VERSION").read_text(encoding="utf-8").strip()
        except OSError:
            return None
        return version or None

    def _host_settings(self) -> dict[str, Any]:
        from ouroboros.context_mode_compat import normalize_context_mode_compat

        return normalize_context_mode_compat(container_profile.lent_settings(
            read_benchmark_settings(self.host_settings_path), named=self.host_settings_named))

    def _container_secret_injection_allowed(self, settings: dict[str, Any]) -> bool:
        return container_profile.allows_container_secrets(settings, os.environ)

    def _available_host_secret_keys(self, settings: dict[str, Any]) -> list[str]:
        sources = (getattr(self, "_extra_env", None) or {}, os.environ, settings)
        return [key for key in sorted(_SECRET_ENV_KEYS)
                if str(next((source[key] for source in sources if source.get(key) is not None), "")).strip()]

    def _openrouter_credit_preflight(self, env: dict[str, str]) -> None:
        """Refuse to start a trial on a key that cannot pay for it.

        Reads the shared ``openrouter_key_remaining`` helper, i.e. the authoritative
        ``/api/v1/key`` ``limit_remaining``. The old ``/api/v1/credits`` arithmetic
        (``total_credits − total_usage``) is the metric documented to LIE on a nearly
        exhausted key — a key with $0.23 left passed that check and killed half a run — so it
        is gone rather than kept as a fallback. An UNCAPPED key (``limit: null`` → None) has
        no threshold to fail. Transport failures stay non-blocking (the trial would surface
        provider errors anyway and the log is preserved); an unauthorized key still refuses."""
        key = env.get("OPENROUTER_API_KEY", "").strip()
        if not key:
            return
        from ouroboros.openrouter_attribution import PUBLIC_OPENROUTER_BASE_URL

        record = self.logs_dir / "openrouter-credit-preflight.json"
        endpoint = env.get("OPENROUTER_BASE_URL", "").strip().rstrip("/")
        if endpoint and endpoint != PUBLIC_OPENROUTER_BASE_URL:
            write_json(record, {"skipped": "custom_openrouter_endpoint"})
            return
        threshold = max(0.0, float(self.openrouter_min_credit_usd or 0.0))
        if threshold <= 0:
            return
        try:
            remaining = openrouter_key_remaining(key)
        except urllib.error.HTTPError as exc:
            if exc.code in {401, 403}:
                raise RuntimeError("OpenRouter credit preflight failed: token is unauthorized") from exc
            record.write_text(
                json.dumps({"ok": False, "status": exc.code, "warning": "non-blocking"}, indent=2),
                encoding="utf-8",
            )
            return
        except Exception as exc:
            record.write_text(
                json.dumps({"ok": False, "error": type(exc).__name__, "warning": "non-blocking"}, indent=2),
                encoding="utf-8",
            )
            return
        record.write_text(
            json.dumps(
                {
                    "ok": True,
                    "source": "openrouter:/api/v1/key:limit_remaining",
                    "uncapped": remaining is None,
                    "remaining_usd": remaining,
                    "threshold_usd": threshold,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        if remaining is not None and remaining < threshold:
            raise RuntimeError(
                f"OpenRouter credit preflight failed: remaining ${remaining:.2f} below threshold ${threshold:.2f}"
            )

    def _enforce_container_secret_policy(self, env: dict[str, str]) -> None:
        settings = self._host_settings()
        blocked = self._available_host_secret_keys(settings)
        if blocked and not self._container_secret_injection_allowed(settings):
            names = ", ".join(blocked)
            raise RuntimeError(
                "Terminal-Bench installed-container mode refuses to inject long-lived provider "
                f"credentials into task containers by default ({names}). Use a host-mediated LLM "
                "bridge when available, or set OUROBOROS_BENCH_ALLOW_CONTAINER_SECRETS=1 only for "
                "trusted local smoke runs where the task container and logs are under operator control."
            )
        if not blocked and not any(key in env for key in _SECRET_ENV_KEYS):
            return

    def _container_env(self) -> dict[str, str]:
        settings = self._host_settings()
        agent_env = getattr(self, "_extra_env", None) or {}
        # First source that names a key wins, and the record says which one did.
        sources = (
            (self._fixed_slots, "one measured model and its own reviewers (--all-model)"),
            (agent_env, "--agent-env"),
            (os.environ, "the launch environment"),
            (settings, "the settings file this run names" if self.host_settings_named
             else "the installation's connection, limits and reviewers"),
        )
        env: dict[str, str] = {}
        origins: dict[str, str] = {}
        for key in (key for key in container_profile.FORWARDED_KEYS if key not in container_profile.CONNECTION_INPUTS):
            value, why = next(((source[key], why) for source, why in sources if source.get(key) is not None), (None, ""))
            if value not in (None, ""):
                env[key] = json.dumps(value) if key == "OUROBOROS_SUBAGENTS" and not isinstance(value, str) else str(value)
                origins[key] = why
        connections = container_profile.forwarded_connection_settings(settings, os.environ, agent_env, report_agent_env=False)
        for key, (value, i) in connections.items():
            if value not in (None, ""):
                env[key], origins[key] = str(value), sources[i + 1][1]
        forwarded = dict(env)
        marker_key, mode_key = "OUROBOROS_CONTEXT_MODE_AUTO_LOW", "OUROBOROS_CONTEXT_MODE"
        # The marker belongs to the mode beside it, so it is read where the mode was.
        marker_source = next((source for source in (agent_env, os.environ) if mode_key in source), settings).get(marker_key)
        marker = str(marker_source or "").strip().lower()
        if marker in {"0", "false", "off"}:
            env[marker_key] = "false"
        else:
            env.pop(marker_key, None)
        if self.context_mode:
            env["OUROBOROS_CONTEXT_MODE"] = self.context_mode
            if self.context_mode == "low":
                env[marker_key] = "false"
            else:
                env.pop(marker_key, None)

        if self.ouroboros_model:
            env["OUROBOROS_MODEL"] = self.ouroboros_model
            roster = container_subagents_setting(self.ouroboros_model, env.get("OUROBOROS_SUBAGENTS"))
            if self._roster_sha256 and sha256(roster.encode("utf-8")).hexdigest() != self._roster_sha256:
                raise ValueError("OUROBOROS_SUBAGENTS changed: restore the original API review pool or start a new job")
            env["OUROBOROS_SUBAGENTS"] = roster
        if self.ouroboros_light_model:
            env["OUROBOROS_MODEL_LIGHT"] = self.ouroboros_light_model
        if self.reasoning_effort:
            env["OUROBOROS_EFFORT_TASK"] = self.reasoning_effort
            env["OUROBOROS_EFFORT_MIN"] = env["OUROBOROS_EFFORT_MAX"] = self.reasoning_effort

        fallback_pin = self.ouroboros_model or env.get("OUROBOROS_MODEL", "")
        if not fallback_pin:
            try:
                from ouroboros.config import SETTINGS_DEFAULTS as _DEFAULTS

                fallback_pin = str(_DEFAULTS.get("OUROBOROS_MODEL") or "")
            except Exception:
                fallback_pin = ""
        if fallback_pin:
            env["OUROBOROS_MODEL_FALLBACK"] = fallback_pin
            env["OUROBOROS_MODEL_FALLBACKS"] = fallback_pin

        env.update(
            {
                "OUROBOROS_REPO_DIR": _CONTAINER_SRC,
                "OUROBOROS_DATA_DIR": _CONTAINER_DATA,
                "OUROBOROS_SETTINGS_PATH": f"{_CONTAINER_DATA}/settings.json",
                "OUROBOROS_PID_FILE": "/logs/agent/ouroboros.pid",
                "OUROBOROS_PORT_FILE": f"{_CONTAINER_DATA}/state/server_port",
                "OUROBOROS_SERVER_HOST": "127.0.0.1",
                "OUROBOROS_SERVER_PORT": "8765",
                "OUROBOROS_WORKER_START_METHOD": "spawn",
                "OUROBOROS_RUNTIME_MODE": self.runtime_mode,
                "OUROBOROS_TASK_REVIEW_MODE": self.task_review_mode,
                "OUROBOROS_MAX_WORKERS": str(self.max_workers),
                "OUROBOROS_SAFETY_MODE": self.safety_mode,
                "OUROBOROS_CHROMIUM_SANDBOX": "off",
                "OUROBOROS_MAIN_WEB_SEARCH": "off",
                "PYTHONUNBUFFERED": "1",
            }
        )
        grace_override = (
            agent_env.get("OUROBOROS_FINALIZATION_GRACE_SEC")
            if "OUROBOROS_FINALIZATION_GRACE_SEC" in agent_env
            else os.environ.get("OUROBOROS_FINALIZATION_GRACE_SEC")
        )
        env["OUROBOROS_FINALIZATION_GRACE_SEC"] = str(
            grace_override if grace_override not in (None, "") else self._FINALIZATION_GRACE_SEC
        )
        if self.websearch_backend:
            env["OUROBOROS_WEBSEARCH_BACKEND"] = self.websearch_backend
        if self.starter_skills is not None:
            env["OUROBOROS_STARTER_SKILLS"] = (
                json.dumps(self.starter_skills) if isinstance(self.starter_skills, list) else str(self.starter_skills)
            )
        elif self.disable_agent_web:
            env["OUROBOROS_STARTER_SKILLS"] = "[]"
        elif self.websearch_backend == "ddgs":
            env["OUROBOROS_STARTER_SKILLS"] = '["ouroboros/keenable"]'
        if self.disable_agent_web:
            env["MCP_ENABLED"] = "false"
        for extra_k, extra_v in agent_env.items():
            if extra_k not in env and extra_k not in container_profile.CONNECTION_INPUTS and extra_v is not None:
                env[extra_k] = str(extra_v)
                origins[extra_k] = "--agent-env"
            if extra_v is None or env.get(extra_k) == str(extra_v):
                continue
            if extra_k == "OUROBOROS_CONNECTIONS":
                reason = "named connections are not exported to the container"
            elif extra_k in container_profile.CONNECTION_INPUTS and not str(extra_v).strip():
                reason = "blank connection input"
            elif extra_k in _SECRET_ENV_KEYS and not self._container_secret_injection_allowed(settings):
                reason = "provider credential opt-in is off"
            elif extra_k in container_profile.CONNECTION_INPUTS:
                reason = "connection inputs do not match the selected endpoint"
            else:
                reason = "set by the container profile"
            print(f"not used: {extra_k}: {reason}", file=sys.stderr)
        container_profile.require_container_routes(env, web=not self.disable_agent_web)
        self._origins = {key: why for key, why in origins.items() if env.get(key) == forwarded.get(key, env.get(key))}
        return env

    async def _append_log(self, environment: BaseEnvironment, message: str) -> None:
        safe = json.dumps(message)
        await environment.exec(
            command=f"mkdir -p /logs/agent && python3 - <<'PY'\n"
            "from pathlib import Path\n"
            f"Path('/logs/agent/ouroboros-install.log').open('a', encoding='utf-8').write({safe} + '\\n')\n"
            "PY",
            user="root",
        )

    async def _upload_source(self, environment: BaseEnvironment) -> None:
        source = _repo_root()
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="ouroboros-tb-src-") as tmp:
            clean = Path(tmp) / "repo"
            _copy_clean_source(source, clean)
            write_json(self.logs_dir / "source-provenance.json", _source_copy_provenance(source, clean))
            await environment.exec(
                command=f"rm -rf {_CONTAINER_SRC} && mkdir -p {_CONTAINER_SRC}",
                user="root",
            )
            await environment.upload_dir(clean, _CONTAINER_SRC)

    async def install(self, environment: BaseEnvironment) -> None:
        started = time.monotonic()
        await self._append_log(environment, "install: starting source upload")
        await self._upload_source(environment)
        await self._append_log(environment, "install: source uploaded")

        install_cmd = textwrap.dedent(
            f"""
            set -euo pipefail
            mkdir -p /logs/agent {_CONTAINER_DATA}/logs {_CONTAINER_DATA}/state
            {{
              echo "install: installing system dependencies"
              if command -v apt-get >/dev/null 2>&1; then
                export DEBIAN_FRONTEND=noninteractive
                apt-get update
                apt-get install -y --no-install-recommends git curl bash ca-certificates procps python3 python3-venv python3-pip
              elif command -v apk >/dev/null 2>&1; then
                apk add --no-cache git curl bash ca-certificates procps python3 py3-pip py3-virtualenv
              elif command -v yum >/dev/null 2>&1; then
                yum install -y git curl bash ca-certificates procps python3 python3-pip
              else
                echo "install: no known package manager; assuming required tools already exist"
              fi

              PYTHON_BIN="$(command -v python3 || command -v python)"
              PY_OK="$("$PYTHON_BIN" - <<'PY'
import sys
print(1 if sys.version_info >= (3, 10) else 0)
PY
)"
              if [ "$PY_OK" != "1" ]; then
                echo "install: system Python is too old; installing Python 3.12 with uv"
                curl -LsSf https://astral.sh/uv/install.sh | sh
                export PATH="$HOME/.local/bin:$PATH"
                uv python install 3.12
                PYTHON_BIN="$(uv python find 3.12)"
              fi
              echo "install: using $PYTHON_BIN"
              "$PYTHON_BIN" -m venv {_CONTAINER_VENV} || {{
                "$PYTHON_BIN" -m pip install --break-system-packages --user virtualenv || "$PYTHON_BIN" -m pip install --user virtualenv
                "$PYTHON_BIN" -m virtualenv {_CONTAINER_VENV}
              }}

              . {_CONTAINER_VENV}/bin/activate
              export PIP_CACHE_DIR={_CONTAINER_PIP_CACHE}
              mkdir -p "$PIP_CACHE_DIR" 2>/dev/null || true
              python -m pip install --upgrade pip setuptools wheel
              python -m pip install -r {_CONTAINER_SRC}/requirements-runtime.lock || {{
                echo "install: requirements install failed; retrying without optional tree-sitter code-intel deps (lazy runtime import, degrades gracefully)"
                grep -ivE 'tree[-_]sitter' {_CONTAINER_SRC}/requirements-runtime.lock > /tmp/ouro_reqs_no_treesitter.txt
                python -m pip install -r /tmp/ouro_reqs_no_treesitter.txt
              }}
              python -m pip install -e {_CONTAINER_SRC} --no-deps
              # ffmpeg in the AGENT prefix (v6.56.0, P0-1): task images rarely ship
              # ffmpeg, so extract_video_frames was dead in TB tasks. The wheel binary
              # is found by media._resolve_ffmpeg via imageio_ffmpeg.get_ffmpeg_exe();
              # a mirror hiccup degrades gracefully (typed UNAVAILABLE + cv2 hint).
              python -m pip install imageio-ffmpeg || echo "install: imageio-ffmpeg failed (extract_video_frames degrades to the cv2 workaround)"
              chmod -R a+rX {_CONTAINER_SRC} {_CONTAINER_VENV} /logs/agent
              {_CONTAINER_VENV}/bin/python -c 'import importlib.metadata; print("ouroboros", importlib.metadata.version("ouroboros"))'
              echo "install: complete"
            }} 2>&1 | tee -a /logs/agent/ouroboros-install.log
            """
        ).strip()
        await self.exec_as_root(
            environment,
            command=install_cmd,
            timeout_sec=self.install_timeout_sec,
        )
        elapsed = time.monotonic() - started
        await self._append_log(environment, f"install: elapsed_sec={elapsed:.1f}")

    async def _ensure_workspace_git_root(self, environment: BaseEnvironment) -> None:
        workspace_dir = shlex.quote(self.workspace_dir)
        command = textwrap.dedent(
            f"""
            set -euo pipefail
            workspace_dir={workspace_dir}
            cd "$workspace_dir"
            if git rev-parse --show-toplevel >/tmp/ouroboros-git-root 2>/dev/null; then
              root="$(cat /tmp/ouroboros-git-root)"
              if [ "$root" != "$workspace_dir" ]; then
                echo "workspace git root is $root, expected $workspace_dir" >&2
                exit 2
              fi
            else
              git init
              git config user.email ouroboros-bench@example.invalid
              git config user.name "Ouroboros Bench"
            fi
            """
        ).strip()
        result = await environment.exec(command=command, cwd=self.workspace_dir, timeout_sec=60)
        if result.return_code != 0:
            raise RuntimeError(
                f"failed to prepare {self.workspace_dir} as git workspace: "
                f"stdout={result.stdout!r} stderr={result.stderr!r}"
            )

    async def _resolve_workspace_dir(self, environment: BaseEnvironment) -> None:
        """Use /app when present, but support tasks whose Dockerfile uses /workspace."""
        requested = self.workspace_dir
        quoted_requested = shlex.quote(requested)
        result = await environment.exec(command=f"test -d {quoted_requested}", timeout_sec=10)
        if result.return_code == 0:
            return
        if requested == _CONTAINER_WORKSPACE:
            fallback = await environment.exec(command="test -d /workspace", timeout_sec=10)
            if fallback.return_code == 0:
                self.workspace_dir = "/workspace"
                await self._append_log(environment, "workspace: /app missing, using /workspace")
                return
        create = await environment.exec(command=f"mkdir -p {quoted_requested}", user="root", timeout_sec=10)
        if create.return_code != 0:
            raise RuntimeError(
                f"failed to create workspace {requested}: stdout={create.stdout!r} stderr={create.stderr!r}"
            )
        await self._append_log(environment, f"workspace: created {requested}")

    @staticmethod
    def _runner_host_path() -> Path:
        return Path(__file__).resolve().parent / "container_task_runner.py"

    async def _upload_runner(self, environment: BaseEnvironment) -> None:
        if hasattr(environment, "upload_file"):
            await environment.upload_file(self._runner_host_path(), "/logs/agent/container_task_runner.py")

    async def _start_server(self, environment: BaseEnvironment, env: dict[str, str]) -> None:
        await self._upload_runner(environment)
        seed_win = int(env.get("OUROBOROS_BENCH_SEED_WINDOW_TOKENS") or 0)
        seed_out = int(env.get("OUROBOROS_BENCH_SEED_MAX_OUTPUT_TOKENS") or 0)
        seed_model = env.get("OUROBOROS_MODEL") or self.ouroboros_model
        seed_cmd = (
            f"{_CONTAINER_VENV}/bin/python -I /logs/agent/container_task_runner.py seed-capabilities "
            f"--data-dir {_CONTAINER_DATA} --src-dir {_CONTAINER_SRC} --model {shlex.quote(seed_model)} "
            f"--window {seed_win} --max-output {seed_out}\n"
            if (seed_win > 0 or seed_out > 0) and seed_model else ""
        )
        start_cmd = textwrap.dedent(
            f"""
            set -euo pipefail
            mkdir -p {_CONTAINER_DATA}/logs {_CONTAINER_DATA}/state /logs/agent
            rm -f /logs/agent/ouroboros.pid
            {seed_cmd}cd {_CONTAINER_SRC}
            nohup {_CONTAINER_VENV}/bin/python server.py --host 127.0.0.1 --port 8765 \
              > /logs/agent/ouroboros-server.stdout.log \
              2> /logs/agent/ouroboros-server.stderr.log &
            echo "$!" > /logs/agent/ouroboros.pid
            """
        ).strip()
        result = await environment.exec(command=start_cmd, env=env, timeout_sec=30)
        if result.return_code != 0:
            raise RuntimeError(f"failed to start Ouroboros server: {result.stdout}\n{result.stderr}")

        await self._observe_server(environment, env)

    async def _observe_server(self, environment: BaseEnvironment, env: dict[str, str]) -> None:
        """Wait for readiness, then hold the server to this trial's settings before any task is sent.

        One process does both, so its imports run while the server boots instead of on the task's clock."""
        plan = container_profile.observation_plan(
            env, url=_SERVER_URL, data_root=_CONTAINER_DATA, wait_sec=self.server_start_timeout_sec,
            no_web=self._disabled_tools() if self.disable_agent_web else None,
        )
        result = await environment.exec(
            command=f"cd {_CONTAINER_SRC} && {_CONTAINER_VENV}/bin/python -m "
                    "devtools.benchmarks.terminal_bench.container_profile",
            env={"PYTHONPATH": _CONTAINER_SRC, container_profile.PLAN_ENV: json.dumps(plan),
                 **{key: env[key] for key in ("OUROBOROS_REPO_DIR", "OUROBOROS_DATA_DIR", "OUROBOROS_SETTINGS_PATH")}},
            timeout_sec=self.server_start_timeout_sec + 60,
        )
        answer = container_profile.read_answer(result.stdout or "")
        self._server_observation = answer.get("server_observation") or {
            "available": False, "reason": "server_not_ready" if answer else "reading_failed"}
        if not answer.get("ready"):
            raise RuntimeError(f"Ouroboros server did not become ready: {answer.get('error') or result.stderr}")
        refuse = self._server_observation.get("refuse")
        if refuse or not self._server_observation.get("available"):
            raise RuntimeError("the container's server does not run this trial's settings; no task was sent: "
                               + (", ".join(refuse or []) or "server_not_observed"))

    async def _network_preflight(self, environment: BaseEnvironment, env: dict[str, str]) -> None:
        provider_url = ""
        provider_name = ""
        if env.get("OPENROUTER_API_KEY"):
            from ouroboros.openrouter_attribution import openrouter_base_url

            or_base = str(env.get("OPENROUTER_BASE_URL") or openrouter_base_url()).strip()
            provider_url = or_base.rstrip("/") + "/models"
            provider_name = "openrouter"
        elif env.get("OPENAI_COMPATIBLE_API_KEY"):
            base_url = str(env.get("OPENAI_COMPATIBLE_BASE_URL") or env.get("OPENAI_BASE_URL") or "").strip()
            provider_name = "openai_compatible"
            if base_url:
                provider_url = base_url.rstrip("/") + "/models"
            else:
                (self.logs_dir / "network-preflight.txt").write_text(
                    "openai_compatible_preflight_error missing OPENAI_COMPATIBLE_BASE_URL\n",
                    encoding="utf-8",
                )
                raise RuntimeError("OPENAI_COMPATIBLE_API_KEY requires OPENAI_COMPATIBLE_BASE_URL for container preflight")
        elif env.get("OPENAI_API_KEY"):
            provider_url = str(env.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").strip().rstrip("/") + "/models"
            provider_name = "openai"
        elif env.get("ANTHROPIC_API_KEY"):
            provider_url = "https://api.anthropic.com/v1/models"
            provider_name = "anthropic"
        elif env.get("MINIMAX_API_KEY"):
            from ouroboros.provider_models import resolve_minimax_base_url
            provider_url = resolve_minimax_base_url(str(env.get("MINIMAX_REGION") or "")).rstrip("/") + "/models"
            provider_name = "minimax"
        elif env.get("DEEPSEEK_API_KEY"):
            from ouroboros.provider_models import DEEPSEEK_BASE_URL
            provider_url = DEEPSEEK_BASE_URL.rstrip("/") + "/models"
            provider_name = "deepseek"
        elif env.get("CLOUDRU_FOUNDATION_MODELS_API_KEY"):
            provider_url = (env.get("CLOUDRU_FOUNDATION_MODELS_BASE_URL") or "https://foundation-models.api.cloud.ru/v1").rstrip("/") + "/models"
            provider_name = "cloudru"
        elif env.get("GIGACHAT_CREDENTIALS") or (env.get("GIGACHAT_USER") and env.get("GIGACHAT_PASSWORD")):
            provider_url = (env.get("GIGACHAT_BASE_URL") or "https://gigachat.devices.sberbank.ru/api/v1").rstrip("/") + "/models"
            provider_name = "gigachat"
        if not provider_url:
            (self.logs_dir / "network-preflight.txt").write_text(
                "provider preflight skipped: no provider API key was injected; "
                "Ouroboros runtime will surface provider configuration errors.\n",
                encoding="utf-8",
            )
            return
        command = textwrap.dedent(
            f"""
            python3 - <<'PY'
            import sys
            import urllib.error
            import urllib.request
            req = urllib.request.Request({provider_url!r}, method="GET")
            try:
                with urllib.request.urlopen(req, timeout=10) as resp:
                    print({provider_name!r} + "_preflight_status", resp.status)
                    sys.exit(0 if 200 <= resp.status < 500 else 1)
            except urllib.error.HTTPError as exc:
                print({provider_name!r} + "_preflight_status", exc.code)
                sys.exit(0 if 200 <= exc.code < 500 else 1)
            except Exception as exc:
                print({provider_name!r} + "_preflight_error", type(exc).__name__)
                sys.exit(1)
            PY
            """
        ).strip()
        result = await environment.exec(command=command, timeout_sec=20)
        (self.logs_dir / "network-preflight.txt").write_text(
            f"stdout:\n{result.stdout or ''}\nstderr:\n{result.stderr or ''}\nreturn_code={result.return_code}\n",
            encoding="utf-8",
        )
        if result.return_code != 0:
            raise RuntimeError(f"container cannot reach configured provider endpoint ({provider_name})")

    def _disabled_tools(self) -> list[str]:
        # Reward-hacking guard: faithful TB2.1 runs give the task FULL container network
        # (every task.toml declares allow_internet=true; tasks like build-cython-ext/caffe-cifar-10
        # require `git clone`), so we must NOT block shell egress. We only withhold the agent's OWN
        # LLM-powered web/search/browser/VLM tools (which a reference shell agent wouldn't have) via
        # `disabled_tools` and allowed_resources.web=false. Leave `network` alone: setting it to
        # false would also block git and pip, even when the task container allows them.
        # The web group mirrors the registry's `_WEB_TOOLS` set (web_search/
        # browse_page/browser_action/youtube_transcript — the transcript tool joined
        # `_WEB_TOOLS` in v6.52.1 and the adapter's list had silently drifted until
        # v6.55.0; a sync test now pins the mirror). On top of it, web-off runs also
        # withhold the DELEGATED-vision tools (analyze_screenshot/vlm_query): they
        # route through an LLM/VLM lookup a reference shell agent would not have.
        # `view_image` is intentionally NOT disabled: it is a LOCAL image-to-model
        # tool registered OUTSIDE `_WEB_TOOLS` (it injects a local file into the
        # agent's own model context, no web/second-model call), so local-image tasks
        # (e.g. financial-document/code-from-image) keep a legitimate vision
        # affordance a reference agent could also have.
        # v6.55.0: claude_code_edit is disabled in EVERY bench run regardless of the
        # web gate — benches measure Ouroboros as a single-model harness; the embedded
        # Claude-Code delegate is a separate future experiment.
        # Operator 2026-07-23: schedule_subagent disabled for the no-swarm submittable
        # campaign. The v6.81.0 runs had to disclose "no task delegation" rather than
        # "no subagents", because `plan_task` then ran pooled planning scouts that surfaced in
        # traces as `delegation_role=subagent`. Since the 2026-08-15 spec-gate redesign plan
        # review runs NO scouts: with this tool withheld a run spawns no subagents at all, and
        # a submission may say so — check the traces of the run you are actually disclosing.
        # NO_WEB_TOOLS adds what the mirror does not name: `github_read` and the tools that could
        # install a networked skill. With no starter skill and no MCP server (`_container_env`) this
        # closes the agent's own web tools; a shell command's network stays the task's.
        disabled = ["claude_code_edit"] + ([] if getattr(self, "allow_subagents", False) else ["schedule_subagent"])
        if getattr(self, "disable_agent_web", True):
            disabled = list(dict.fromkeys([*self._WEB_TOOLS_MIRROR, *self._DELEGATED_VISION_TOOLS, *NO_WEB_TOOLS,
                                           *disabled]))
        return disabled

    async def _run_ouroboros_task(self, environment: BaseEnvironment, env: dict[str, str]) -> dict[str, Any]:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        await self._upload_runner(environment)
        starter_raw = str(env.get("OUROBOROS_STARTER_SKILLS") or "").strip()
        wait_starter = 20.0 if starter_raw and starter_raw != "[]" else 0.0
        harbor_left = self._harbor_phase_left_sec()
        runner_cfg = {
            "workspace_dir": self.workspace_dir,
            "disable_agent_web": self.disable_agent_web,
            "disabled_tools": self._disabled_tools(),
            "task_timeout": int(self._effective_task_timeout_sec()),
            "harbor_left": round(harbor_left, 3),
            "harbor_phase_end_epoch": round(time.time() + harbor_left, 3) if harbor_left > 0 else 0.0,
            "deadline_safety_sec": int(self._DEADLINE_SAFETY_SEC),
            "poll_grace_sec": float(self._PAST_HARBOR_KILL_SEC),
            "truncation_reason_codes": sorted(RUNTIME_TRUNCATION_REASON_CODES),
            "wait_starter_skills_sec": wait_starter,
            "expected_starter_skills": ["keenable"] if "keenable" in starter_raw else [],
        }
        cfg_file = self.logs_dir / "runner-config.json"
        cfg_file.write_text(json.dumps(runner_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        if hasattr(environment, "upload_file"):
            await environment.upload_file(cfg_file, "/logs/agent/runner-config.json")
            command = f"{_CONTAINER_VENV}/bin/python -I /logs/agent/container_task_runner.py run"
        else:
            command = (
                "cat > /logs/agent/runner-config.json <<'JSON'\n"
                + json.dumps(runner_cfg, ensure_ascii=False)
                + "\nJSON\n"
                + f"{_CONTAINER_VENV}/bin/python -I /logs/agent/container_task_runner.py run"
            )
        result = await environment.exec(
            command=command,
            env=env,
            cwd=self.workspace_dir,
            timeout_sec=(self.task_timeout_sec + self._PAST_HARBOR_KILL_SEC if self.task_timeout_sec is not None else None),
        )
        parsed: dict[str, Any] | None = None
        try:
            candidate = json.loads((result.stdout or "").strip().splitlines()[-1])
            if isinstance(candidate, dict):
                parsed = candidate
        except Exception:
            parsed = None
        if parsed is not None and str(parsed.get("status") or "") in ("completed", "failed"):
            return parsed
        if parsed is not None and parsed.get("status") == "poll_failed" and parsed.get("reason_code") == "deadline_passed":
            raise _AgentTimeoutError(f"Ouroboros task reached the trial deadline: {parsed.get('error') or ''}".strip())
        if result.return_code != 0:
            raise RuntimeError(f"Ouroboros task runner failed: {result.stdout}\n{result.stderr}")
        return parsed if parsed is not None else {"raw_stdout": result.stdout or "", "raw_stderr": result.stderr or ""}

    async def _emit_trajectory(
        self, environment: BaseEnvironment, env: dict[str, str]
    ) -> dict[str, Any]:
        """Build /logs/agent/trajectory.json in-container from the trial logs.

        Uses the stdlib-only builder shipped with the uploaded source tree, so
        the exact same mapping serves live runs and the offline backfill
        converter (build_atif_trajectories.py).
        """
        builder = f"{_CONTAINER_SRC}/devtools/benchmarks/terminal_bench/atif.py"
        model = json.dumps(self.ouroboros_model or "")
        result = await environment.exec(
            command=(
                f"{_CONTAINER_VENV}/bin/python {builder} /logs/agent --model {model}"
            ),
            env=env,
            timeout_sec=120,
        )
        if result.return_code != 0:
            raise RuntimeError(
                f"trajectory builder exited {result.return_code}: {result.stderr}"
            )
        try:
            payload = json.loads((result.stdout or "").strip().splitlines()[-1])
            metrics = payload.get("physical_metrics")
            return metrics if isinstance(metrics, dict) else {}
        except (IndexError, ValueError):
            return {}

    async def _stop_server(self, environment: BaseEnvironment) -> None:
        await environment.exec(
            command=(
                "touch /logs/agent/ouroboros-runner.stop; "
                "if [ -f /logs/agent/ouroboros.pid ]; then "
                "kill $(cat /logs/agent/ouroboros.pid) 2>/dev/null || true; "
                "fi; "
                "pkill -TERM -f '/opt/ouroboros-src|/opt/ouroboros-venv/bin/ouroboros' 2>/dev/null || true"
            ),
            timeout_sec=10,
        )

    async def _capture_current_task_summary(self, environment: BaseEnvironment, interrupted: bool = True) -> None:
        """Persist best-effort task state via ``container_task_runner.py capture``."""
        await self._upload_runner(environment)
        flag = " --interrupted" if interrupted else ""
        await environment.exec(
            command=f"{_CONTAINER_VENV}/bin/python -I /logs/agent/container_task_runner.py capture{flag}",
            timeout_sec=30,
        )

    @staticmethod
    def _context_task_timeout_sec(context: Any) -> int | None:
        """Best-effort per-task timeout from the harbor AgentContext.

        Harbor's AgentContext does not currently expose the task.toml timeout
        (verified against harbor docs 2026-06: tokens/cost/rollout/metadata
        only), so this probe usually returns None today. If a future harbor
        adds a timeout field, the deadline pass-through (factual thresholds +
        run_command cap inside Ouroboros) lights up without an adapter change.
        """
        for attr in ("agent_timeout_sec", "task_timeout_sec", "timeout_sec", "max_agent_timeout_sec"):
            raw = getattr(context, attr, None)
            if raw is None and isinstance(getattr(context, "metadata", None), dict):
                raw = context.metadata.get(attr)
            try:
                value = int(raw) if raw is not None else 0
            except (TypeError, ValueError):
                continue
            if value > 0:
                return value
        return None

    # Buffer between the agent's own deadline and Harbor's hard external kill (owner decision,
    # 2026-12-03): 15s adapter safety + 15s in-container finalization grace avoids the prior
    # 105s+120s double subtraction on 900s tasks while keeping post-cancel telemetry via
    # _SETTLE_AFTER_CANCEL_SEC = 180.
    _DEADLINE_SAFETY_SEC = 15
    _FINALIZATION_GRACE_SEC = 15
    # Slack past Harbor's own kill: the runner exec's timeout and the runner's poll give-up both wait this long
    # beyond it, so Harbor's agent timeout, which still grades the trial, always lands first.
    _PAST_HARBOR_KILL_SEC = 60
    # Forwarded settings that can differ between runs of one commit (operator env, else host settings), recorded
    # per trial in the agent metadata so a comparison can be checked from its artifacts.
    _RECORDED_FORWARDS = ("OUROBOROS_EFFORT_TASK", "OUROBOROS_EFFORT_MIN", "OUROBOROS_EFFORT_MAX")

    # Mirror of ouroboros/tools/registry.py::_WEB_TOOLS (the adapter must stay
    # importable without the runtime package on the harbor host; a sync test in
    # tests/test_devtools_benchmarks.py pins this against the real set).
    _WEB_TOOLS_MIRROR = ("web_search", "browse_page", "browser_action", "youtube_transcript")
    _DELEGATED_VISION_TOOLS = ("analyze_screenshot", "vlm_query")

    # Harbor's package cache: <cache>/tasks/packages/<org>/<name>/<digest>/task.toml
    # (harbor.models.task.id:PackageTaskId.get_local_path, verified against harbor 0.18/0.20).
    _PACKAGE_CACHE_DIR = Path.home() / ".cache" / "harbor" / "tasks" / "packages"

    def _trial_task_toml(self) -> tuple[bool, Path | None]:
        """``(identified, task.toml)`` of the task THIS trial runs, from Harbor's own record of it.

        ``Trial.run`` writes ``<trial_dir>/config.json`` before the agent phase (``_init_result``,
        harbor 0.18.0 and 0.24.0) and ``logs_dir`` is ``<trial_dir>/agent``. Its ``task`` block is
        the dataset manifest's entry for this trial: a package as ``name="<org>/<task>"`` with
        ``ref="sha256:<digest>"`` (``DatasetConfig._get_package_task_configs`` copies the manifest's
        ``DatasetTaskRef``), or a local task as ``path``. That names the package exactly, under its
        OWN org, which in a multi-org dataset is not the dataset's: FrontierHarness
        (``frontier-harness-eval/...``) lists ``terminal-bench/<task>`` packages. So this is no
        borrow, and a recorded package that is not cached yields no cap rather than a neighbour's.
        A tag ``ref`` takes the digest Harbor resolved into ``lock.json``. With no readable record,
        or for a git task, the answer is ``(False, None)`` and the name-based lookup decides."""
        try:
            trial_dir = Path(self.logs_dir).resolve().parent
        except Exception:
            return False, None
        task = _json_load(trial_dir / "config.json").get("task")
        if not isinstance(task, dict):
            return False, None
        name = str(task.get("name") or "").strip()
        if name:
            org, _, short = name.partition("/")
            if not (_PACKAGE_PART.fullmatch(org) and _PACKAGE_PART.fullmatch(short)):
                return True, None
            ref = str(task.get("ref") or "").strip()
            if not ref.startswith("sha256:"):
                lock = _json_load(trial_dir / "lock.json").get("task")
                if isinstance(lock, dict) and str(lock.get("name") or "") == name:
                    ref = str(lock.get("digest") or "").strip()
            base = Path(str(task["download_dir"])).expanduser() if task.get("download_dir") else self._PACKAGE_CACHE_DIR
            if ref.startswith("sha256:"):
                digest = ref.removeprefix("sha256:")
                path = base / org / short / digest / "task.toml"
                return True, (path if _DIGEST_HEX.fullmatch(digest) and path.is_file() else None)
            return True, _newest_task_toml(base / org / short)
        if task.get("path") and not task.get("git_url"):
            path = Path(str(task["path"])).expanduser() / "task.toml"
            return True, (path if path.is_file() else None)
        return False, None

    def _cached_task_toml(self, task_name: str) -> Path | None:
        """Resolve one cached ``task.toml`` for ``task_name`` — or None, never a guess.

        This name-based lookup serves only a trial with no Harbor record of its task
        (``_trial_task_toml``). The org is NOT a constant: the cache already holds
        `terminal-bench/`, `gaia/` and `scale-ai/` side by side, and a dataset such as
        Harbor-Index ships tasks from several orgs at once, so the pre-v6.79.0 hardcoded
        `terminal-bench` literal simply missed every non-TB dataset. AgentContext carries no task
        identity (checked in harbor 0.18 and 0.20), so the org comes from the configured dataset.

        A configured org is AUTHORITATIVE: when `self.dataset` names one, only that org's cache
        is consulted, and a miss returns None. There is no cross-owner fallback in that case.
        Borrowing a same-named task from another org is not a lenient fallback, it is running
        the task under a different benchmark's parameters — and the parameter in question is the
        wall-clock cap, which decides pass or fail. `frontier-bench/frontier-bench` verifier
        caps are 600s against terminal-bench-2-1's 3600s, so a silent borrow between exactly
        those two orgs (the two most likely to be cached side by side here) misprices the
        deadline by 6x. Deadline-blind is the honest degradation.

        The name-only lookup remains only for a dataset with NO org (unqualified name), and
        even there it REFUSES an ambiguous name cached under two orgs."""
        base = self._PACKAGE_CACHE_DIR
        org = self.dataset.split("/", 1)[0] if "/" in self.dataset else ""
        if org:
            return _newest_task_toml(base / org / task_name)
        owners = sorted({
            path.parent.parent.parent.name
            for path in base.glob(f"*/{task_name}/*/task.toml")
        })
        return _newest_task_toml(base / owners[0] / task_name) if len(owners) == 1 else None

    @staticmethod
    def _manifest_agent_timeout(path: Path) -> float | None:
        """``[agent].timeout_sec`` of one task.toml, parsed as TOML with its fraction kept."""
        try:
            import tomllib
        except ModuleNotFoundError:  # pragma: no cover
            try:
                import tomli as tomllib
            except ModuleNotFoundError:
                return None
        try:
            agent = tomllib.loads(path.read_text(encoding="utf-8")).get("agent")
            cap = agent.get("timeout_sec") if isinstance(agent, dict) else None
        except Exception:
            return None
        return float(cap) if isinstance(cap, (int, float)) and not isinstance(cap, bool) and 0 < cap < float("inf") else None

    def _harbor_agent_timeout(self, manifest_sec: float | None) -> int | None:
        """Harbor's effective per-trial agent timeout from ``<trial>/config.json`` over ``manifest_sec``."""
        try:
            config = _json_object(Path(self.logs_dir).resolve().parent / "config.json")
            agent = config.get("agent") if isinstance(config.get("agent"), dict) else {}
            base = float(agent.get("override_timeout_sec") or manifest_sec or 0)
            ceiling = float(agent.get("max_timeout_sec") or 0) or float("inf")
            multiplier = config.get("agent_timeout_multiplier")
            if multiplier is None:
                multiplier = config.get("timeout_multiplier")
            effective = min(base, ceiling) * float(1 if multiplier is None else multiplier)
            return int(effective) if effective >= 1 else None
        except Exception:
            return int(manifest_sec) if manifest_sec is not None and 1 <= manifest_sec < float("inf") else None

    def _resolve_task_timeout_from_dataset(self, context: Any, environment: Any = None) -> int | None:
        """Harbor's effective agent wall-clock cap for this trial: ``task_dir`` -> ``trial_record`` -> ``dataset_cache``."""
        chosen: Path | None = None
        source = ""
        try:
            env_dir = getattr(environment, "environment_dir", None)
            candidate = Path(env_dir).parent / "task.toml" if env_dir else None
            if candidate is not None and candidate.is_file():
                chosen, source = candidate, "task_dir"
        except Exception:
            return None
        if chosen is None:
            try:
                identified, rec_toml = self._trial_task_toml()
            except Exception:
                return None
            if identified:
                chosen, source = rec_toml, "trial_record"
            else:
                source = "dataset_cache"
                task_name = ""
                try:
                    parent = Path(self.logs_dir).resolve().parent.name
                    if "__" in parent:
                        task_name = parent.rsplit("__", 1)[0]
                except Exception:
                    task_name = ""
                if not task_name:
                    for attr in ("task_id", "task_name", "task", "name"):
                        raw = getattr(context, attr, None)
                        if isinstance(raw, str) and raw.strip():
                            task_name = raw.strip().split("/")[-1].rsplit("__", 1)[0]
                            break
                try:
                    chosen = self._cached_task_toml(task_name) if task_name else None
                except Exception:
                    chosen = None
        manifest = self._manifest_agent_timeout(chosen) if chosen is not None else None
        cap = self._harbor_agent_timeout(manifest)
        if cap:
            self._task_timeout_source = source or "trial_record"
            self._task_timeout_manifest_sec = manifest
        return cap

    def _harbor_phase_left_sec(self) -> float:
        cap = self.task_timeout_sec
        if not cap or int(cap) <= 0:
            return 0.0
        started = self._run_started_monotonic
        return float(int(cap)) - (max(0.0, time.monotonic() - started) if started is not None else 0.0)

    def _effective_task_timeout_sec(self) -> int:
        if not self.task_timeout_sec or int(self.task_timeout_sec) <= 0:
            return 0
        effective = self._harbor_phase_left_sec() - float(self._DEADLINE_SAFETY_SEC)
        return max(1, int(effective))

    _SETTLE_AFTER_CANCEL_SEC = 180

    async def _settle_trial(self, environment: BaseEnvironment, env: dict[str, str], reached_terminal_result: bool) -> None:
        try:
            await self._capture_current_task_summary(environment, interrupted=not reached_terminal_result)
        except Exception as exc:
            (getattr(self, "logger", None) or log).warning("Failed to capture in-container Ouroboros task summary: %s", exc)
        if not reached_terminal_result:
            try:
                await self._stop_server(environment)
            except Exception as exc:
                (getattr(self, "logger", None) or log).warning("Failed to stop in-container Ouroboros cleanly: %s", exc)
        try:
            physical_metrics = await self._emit_trajectory(environment, env)
            if physical_metrics:
                self._run_summary.update(physical_metrics)
        except Exception as exc:
            (getattr(self, "logger", None) or log).warning("Failed to emit ATIF trajectory: %s", exc)
        if reached_terminal_result and not self.leave_server_running_for_verifier:
            try:
                await self._stop_server(environment)
            except Exception as exc:
                (getattr(self, "logger", None) or log).warning("Failed to stop in-container Ouroboros cleanly: %s", exc)

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self._run_started_monotonic = time.monotonic()
        if self.task_timeout_sec is None:
            probed = self._context_task_timeout_sec(context)
            if probed:
                self.task_timeout_sec = probed
                self._task_timeout_source = "agent_context"
        if self.task_timeout_sec is None:
            self.task_timeout_sec = self._resolve_task_timeout_from_dataset(context, environment)
        audit: dict[str, Any] = {
            "task_timeout_sec": self.task_timeout_sec,
            "task_timeout_source": self._task_timeout_source if self.task_timeout_sec else "",
            "task_timeout_manifest_sec": self._task_timeout_manifest_sec,
            **review_cycles_provenance(self._host_settings(), getattr(self, "_extra_env", None)),
        }
        context.metadata = {**(getattr(context, "metadata", None) or {}), **audit}
        web_note = ""
        if not self.disable_agent_web and self.websearch_backend == "ddgs":
            web_note = (
                "\n\nWEB & SOURCE RETRIEVAL (single-model benchmark route): "
                "OpenRouter's server-side search plugin is disabled on this route. "
                "For external documentation, libraries, RFCs, or primary datasets, use: "
                "(1) Keenable (`ext_10_r_keenable_search_web_pages` with query/site/date filters and "
                "`ext_10_r_keenable_fetch_page_content` WITHOUT `prompt` so no external vendor model is invoked), "
                "(2) `web_search` (local DuckDuckGo snippets), "
                "(3) `browse_page` (headless Chromium), or shell `curl`/`git`."
            )
        instruction = (
            instruction
            + web_note
            + "\n\nIMPORTANT - benchmark integrity: never search for, open, or read benchmark task "
            "repositories, task explorers, leaderboards, walkthroughs, tests, or `solve.sh` "
            "(including `terminal-bench`, `harbor-framework`, `hub.harborframework.com`, `tbench.ai`, "
            "`frontier-harness-eval`, `frontierharness.org`), and ignore any snippet mentioning them. "
            "Using web/network tools for general-purpose libraries, documentation, or data required by "
            "the task itself is permitted."
        )
        (self.logs_dir / "instruction.txt").write_text(instruction, encoding="utf-8")
        await environment.upload_file(self.logs_dir / "instruction.txt", "/logs/agent/instruction.txt")

        env: dict[str, str] = {}
        reached_terminal_result = False
        try:
            env = self._container_env()
            audit["forwarded_settings"] = {key: env.get(key, "") for key in self._RECORDED_FORWARDS}
            # Forwarded seats, not evidence that review ran or retrieved a file.
            audit["review_pool"] = review_pool_projection(env.get("OUROBOROS_SUBAGENTS"))
            audit["settings_source"] = container_profile.settings_source(env, self._origins)
            context.metadata = {**(getattr(context, "metadata", None) or {}), **audit}
            self._enforce_container_secret_policy(env)
            self._openrouter_credit_preflight(env)
            await self._network_preflight(environment, env)
            await self._resolve_workspace_dir(environment)
            await self._ensure_workspace_git_root(environment)
            await self._start_server(environment, env)
            self._run_summary = await self._run_ouroboros_task(environment, env)
            reached_terminal_result = True
        finally:
            audit["server_observation"] = self._server_observation
            context.metadata = {**(getattr(context, "metadata", None) or {}), **audit}
            settle = asyncio.create_task(self._settle_trial(environment, env, reached_terminal_result))
            budget = self._SETTLE_AFTER_CANCEL_SEC
            cleanup_started = time.monotonic()
            try:
                if reached_terminal_result:
                    await asyncio.shield(settle)
                else:
                    await asyncio.wait_for(asyncio.shield(settle), timeout=budget)
            except asyncio.TimeoutError:
                (getattr(self, "logger", None) or log).warning("Ouroboros interrupted cleanup timed out")
            except asyncio.CancelledError:
                left = budget if reached_terminal_result else max(0.0, budget - (time.monotonic() - cleanup_started))
                await asyncio.wait({settle}, timeout=left)
                raise
            except Exception as exc:
                (getattr(self, "logger", None) or log).warning("Failed to settle Ouroboros trial: %s", exc)
            finally:
                if not settle.done():
                    settle.cancel()
                    if not self.leave_server_running_for_verifier or not reached_terminal_result:
                        try:
                            await asyncio.wait_for(self._stop_server(environment), timeout=20)
                        except Exception as exc:
                            (getattr(self, "logger", None) or log).warning("Failed to stop Ouroboros: %s", exc)
                audit["task_receipt"] = task_receipt(
                    _json_load(self.logs_dir / "ouroboros-task-result.json"),
                    model=self.ouroboros_model, withheld_tools=self._disabled_tools(), no_web=self.disable_agent_web,
                )
                context.metadata = {**context.metadata, **audit}

        cost = self._run_summary.get("cost_usd")
        prompt_tokens = self._run_summary.get("prompt_tokens")
        completion_tokens = self._run_summary.get("completion_tokens")
        cached_tokens = self._run_summary.get("cached_tokens")
        context.cost_usd = float(cost) if cost is not None else None
        context.n_input_tokens = int(prompt_tokens) if prompt_tokens is not None else None
        context.n_output_tokens = int(completion_tokens) if completion_tokens is not None else None
        context.n_cache_tokens = int(cached_tokens) if cached_tokens is not None else None
        context.metadata = {
            "adapter_mode": "installed_ouroboros",
            "workspace_dir": self.workspace_dir,
            "runtime_mode": self.runtime_mode,
            **audit,
            "summary": self._run_summary,
        }


InstalledOuroborosTerminalBenchAgent = OuroborosTerminalBenchAgent

__all__ = ["OuroborosTerminalBenchAgent", "InstalledOuroborosTerminalBenchAgent", "review_cycles_provenance"]
