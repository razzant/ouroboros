"""Harbor installed-agent entrypoint for evaluating full Ouroboros in Terminal-Bench.

This adapter intentionally does not translate Ouroboros decisions into shell
commands. Harbor starts a task container, this class installs Ouroboros inside
that container, starts the normal Ouroboros server/supervisor, and submits the
Terminal-Bench instruction as an external workspace task rooted at ``/app``.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import shutil
import tempfile
import textwrap
import time
import urllib.error
import urllib.request
from hashlib import sha256
from pathlib import Path
from typing import Any

from devtools.benchmarks.common.manifests import openrouter_key_remaining, repo_provenance, write_json
from devtools.benchmarks.common.model_slots import container_subagents_setting
from devtools.benchmarks.common.result_index import RUNTIME_TRUNCATION_REASON_CODES

try:  # Harbor is an optional benchmark dependency.
    from harbor.agents.installed.base import BaseInstalledAgent
    from harbor.environments.base import BaseEnvironment
    from harbor.models.agent.context import AgentContext
except Exception:  # pragma: no cover - exercised when Harbor is absent.
    BaseInstalledAgent = object  # type: ignore[assignment]
    BaseEnvironment = Any  # type: ignore[assignment]
    AgentContext = Any  # type: ignore[assignment]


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
_CONTAINER_SECRET_OPT_IN = "OUROBOROS_BENCH_ALLOW_CONTAINER_SECRETS"
_SECRET_ENV_KEYS = frozenset({
    "ANTHROPIC_API_KEY",
    "CLOUDRU_FOUNDATION_MODELS_API_KEY",
    "GIGACHAT_CREDENTIALS",
    "GIGACHAT_PASSWORD",
    "GIGACHAT_USER",
    "DEEPSEEK_API_KEY",
    "MINIMAX_API_KEY",
    "OPENAI_API_KEY",
    "OPENAI_COMPATIBLE_API_KEY",
    "OPENROUTER_API_KEY",
})
log = logging.getLogger(__name__)


def _workspace_root() -> Path:
    return Path(__file__).resolve().parents[4]


def _default_host_settings_path() -> Path:
    return Path(os.environ.get("OUROBOROS_SETTINGS_PATH") or _workspace_root() / "data" / "settings.json")


def _json_load(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return value if isinstance(value, dict) else {}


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
        task_review_mode = str(kwargs.pop("task_review_mode", "required"))
        disable_agent_web = str(kwargs.pop("disable_agent_web", "true")).strip().lower() not in (
            "0", "false", "no", "off", "",
        )
        # Dataset identity ("<org>/<name>"), threaded from the job config so the adapter can
        # resolve the right per-task cache subtree instead of assuming one hardcoded org.
        dataset = str(kwargs.pop("dataset", "") or "")
        ouroboros_model = str(kwargs.pop("ouroboros_model", ""))
        ouroboros_light_model = str(kwargs.pop("ouroboros_light_model", "google/gemini-3.5-flash"))
        leave_server_running_for_verifier = bool(kwargs.pop("leave_server_running_for_verifier", True))
        # Declared reasoning effort of the submission key (job config kwargs).
        # Forwarded into the container as OUROBOROS_EFFORT_TASK below, so the
        # effort declared in the job config always equals the one the agent
        # actually runs with (leaderboard-honest labeling).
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
        self.ouroboros_model = ouroboros_model
        self.ouroboros_light_model = ouroboros_light_model
        self.leave_server_running_for_verifier = bool(leave_server_running_for_verifier)
        self.reasoning_effort = reasoning_effort
        self._run_summary: dict[str, Any] = {}
        # Monotonic timestamp of run() start, so the deadline we hand the agent accounts for the
        # install/server time already consumed inside Harbor's external per-task wall-clock cap.
        self._run_started_monotonic: float | None = None
        # Where the cap came from (kwarg | agent_context | trial_record | dataset_cache), recorded
        # in the trial's agent metadata so a run's deadline coverage is countable afterwards.
        self._task_timeout_source = "kwarg" if self.task_timeout_sec is not None else ""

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

        return normalize_context_mode_compat(_json_load(self.host_settings_path))

    def _container_secret_injection_allowed(self, settings: dict[str, Any]) -> bool:
        value = os.environ.get(_CONTAINER_SECRET_OPT_IN)
        if value is None:
            value = settings.get(_CONTAINER_SECRET_OPT_IN)
        return str(value or "").strip().lower() in {"1", "true", "yes", "allow"}

    def _available_host_secret_keys(self, settings: dict[str, Any]) -> list[str]:
        keys: list[str] = []
        for key in sorted(_SECRET_ENV_KEYS):
            if str(os.environ.get(key) or settings.get(key) or "").strip():
                keys.append(key)
        return keys

    def _openrouter_credit_preflight(self, settings: dict[str, Any]) -> None:
        """Refuse to start a trial on a key that cannot pay for it.

        Reads the shared ``openrouter_key_remaining`` helper, i.e. the authoritative
        ``/api/v1/key`` ``limit_remaining``. The old ``/api/v1/credits`` arithmetic
        (``total_credits − total_usage``) is the metric documented to LIE on a nearly
        exhausted key — a key with $0.23 left passed that check and killed half a run — so it
        is gone rather than kept as a fallback. An UNCAPPED key (``limit: null`` → None) has
        no threshold to fail. Transport failures stay non-blocking (the trial would surface
        provider errors anyway and the log is preserved); an unauthorized key still refuses."""
        key = str(os.environ.get("OPENROUTER_API_KEY") or settings.get("OPENROUTER_API_KEY") or "").strip()
        if not key:
            return
        threshold = max(0.0, float(self.openrouter_min_credit_usd or 0.0))
        if threshold <= 0:
            return
        record = self.logs_dir / "openrouter-credit-preflight.json"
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

    def _container_env(self) -> dict[str, str]:
        settings = self._host_settings()
        allow_secrets = self._container_secret_injection_allowed(settings)
        keys = [
            "OPENAI_BASE_URL",
            "OPENAI_COMPATIBLE_BASE_URL",
            "CLOUDRU_FOUNDATION_MODELS_BASE_URL",
            "GIGACHAT_SCOPE",
            "GIGACHAT_BASE_URL",
            "GIGACHAT_VERIFY_SSL_CERTS",
            "GIGACHAT_PROFANITY_CHECK",
            "MINIMAX_REGION",
            "OUROBOROS_MODEL",
            "OUROBOROS_MODEL_LIGHT",
            "OUROBOROS_SUBAGENTS",
            "USE_LOCAL_MAIN",
            "USE_LOCAL_LIGHT",
            "USE_LOCAL_FALLBACK",
            "USE_LOCAL_CONSCIOUSNESS",
            # OUROBOROS_MODEL_FALLBACK is deliberately NOT forwarded: the
            # benchmark metric must stay single-model (a host-configured
            # fallback would silently contaminate the measurement).
            "OUROBOROS_WEBSEARCH_MODEL",
            "OUROBOROS_EFFORT_TASK",
            # The helpers' ceiling (reviewers and subagents run at most here). Without it the
            # container reads the shipped "high", which only the legacy-format widening of a
            # missing settings document lifts to the task's level.
            "OUROBOROS_EFFORT_MAX",
            "OUROBOROS_RETURN_REASONING",
            # The owner's shared paid review-cycle cap: forwarded when the operator set one, so
            # the run follows it; otherwise the container's shipped default ("2") applies.
            "OUROBOROS_REVIEW_MAX_CYCLES",
            # Working-context mode (low | max) for context-ablation runs: the
            # container has no settings.json, so without this forward the
            # runtime silently falls back to the default ("max"). The one-window
            # false provenance tombstone travels with an explicit persisted Low;
            # a bare env Low intentionally remains owner Max for P3.
            "OUROBOROS_CONTEXT_MODE",
            "OUROBOROS_CONTEXT_MODE_AUTO_LOW",
            "TOTAL_BUDGET",
            "OUROBOROS_PER_TASK_COST_USD",
            "OUROBOROS_TOOL_TIMEOUT_SEC",
        ]
        if allow_secrets:
            keys.extend(sorted(_SECRET_ENV_KEYS))
        env: dict[str, str] = {}
        for key in keys:
            value = os.environ.get(key)
            if value is None:
                value = settings.get(key)
            if value not in (None, ""):
                env[key] = str(value)
        marker_key = "OUROBOROS_CONTEXT_MODE_AUTO_LOW"
        mode_from_env = "OUROBOROS_CONTEXT_MODE" in os.environ
        marker_source = os.environ.get(marker_key) if mode_from_env else settings.get(marker_key)
        marker = str(marker_source or "").strip().lower()
        if marker in {"0", "false", "off"}:
            env[marker_key] = "false"
        else:
            # Context intent is one authority pair.  When mode comes from env, an
            # absent/legacy env marker cannot inherit false owner provenance from disk.
            # Keep that Low bare (effective Low, owner Max) and never recreate true.
            env.pop(marker_key, None)

        if self.ouroboros_model:
            env["OUROBOROS_MODEL"] = self.ouroboros_model
            # The container roster: the measured actor plus the review pool it
            # can run (a fixed-model host roster verbatim, else the host pool's
            # API seats, else one packet seat on the measured model).
            env["OUROBOROS_SUBAGENTS"] = container_subagents_setting(
                self.ouroboros_model, env.get("OUROBOROS_SUBAGENTS"),
            )
        if self.ouroboros_light_model:
            env["OUROBOROS_MODEL_LIGHT"] = self.ouroboros_light_model
        if self.reasoning_effort:
            env["OUROBOROS_EFFORT_TASK"] = self.reasoning_effort
            # The declared effort is the run's effort for every role: the ceiling equals it, so
            # an Auto reviewer row (the range's top) and a subagent (nearest the task's level)
            # run at it, and no role runs above the label. A reviewer row's own pin still wins.
            env["OUROBOROS_EFFORT_MAX"] = self.reasoning_effort

        # Pin the fallback to the EFFECTIVE main model: the container has no
        # settings.json, so leaving the key unset resurrects the
        # SETTINGS_DEFAULTS fallback (a DIFFERENT model) and contaminates the
        # single-model metric; an empty-string env value is skipped by
        # load_settings the same way. Resolution order: explicit kwarg ->
        # forwarded host main model -> packaged default main model.
        fallback_pin = self.ouroboros_model or env.get("OUROBOROS_MODEL", "")
        if not fallback_pin:
            try:
                from ouroboros.config import SETTINGS_DEFAULTS as _DEFAULTS

                fallback_pin = str(_DEFAULTS.get("OUROBOROS_MODEL") or "")
            except Exception:
                fallback_pin = ""
        if fallback_pin:
            # Pin BOTH the legacy singular AND the current plural key. config.parse_fallback_chain
            # reads OUROBOROS_MODEL_FALLBACKS (plural) BEFORE the legacy singular, and the container's
            # SETTINGS_DEFAULTS plural is a DIFFERENT model (the shipped cross-model chain). Leaving
            # the plural unset lets that default shadow the singular pin and contaminate the
            # single-model metric, so we pin the plural to the main model too.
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
                # OUROBOROS_REVIEW_MAX_CYCLES is NOT pinned here (METHODOLOGY "Review-mode
                # disclosure"): an operator's value is forwarded above, else the shipped default.
                "OUROBOROS_MAX_WORKERS": str(self.max_workers),
                # v6.55.0: the container is an isolated jail — the LLM safety layer
                # adds cost/latency without protecting anything the deterministic
                # guards don't (34% of all LLM calls in the k=5 run); light keeps
                # the LLM check for integration tools only (Owner decision #14).
                # Configurable via the safety_mode agent-kwarg (full|light|off).
                "OUROBOROS_SAFETY_MODE": self.safety_mode,
                "PYTHONUNBUFFERED": "1",
            }
        )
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

    async def _start_server(self, environment: BaseEnvironment, env: dict[str, str]) -> None:
        start_cmd = textwrap.dedent(
            f"""
            set -euo pipefail
            mkdir -p {_CONTAINER_DATA}/logs {_CONTAINER_DATA}/state /logs/agent
            rm -f /logs/agent/ouroboros.pid
            cd {_CONTAINER_SRC}
            nohup {_CONTAINER_VENV}/bin/python server.py --host 127.0.0.1 --port 8765 \
              > /logs/agent/ouroboros-server.stdout.log \
              2> /logs/agent/ouroboros-server.stderr.log &
            echo "$!" > /logs/agent/ouroboros.pid
            """
        ).strip()
        result = await environment.exec(command=start_cmd, env=env, timeout_sec=30)
        if result.return_code != 0:
            raise RuntimeError(f"failed to start Ouroboros server: {result.stdout}\n{result.stderr}")

        wait_cmd = textwrap.dedent(
            f"""
            {_CONTAINER_VENV}/bin/python - <<'PY'
            import json
            import pathlib
            import sys
            import time
            import urllib.request

            deadline = time.time() + {self.server_start_timeout_sec}
            last_error = ""
            while time.time() < deadline:
                try:
                    with urllib.request.urlopen("{_SERVER_URL}/api/state", timeout=5) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    pathlib.Path("/logs/agent/ouroboros-state.json").write_text(
                        json.dumps(data, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                    if data.get("supervisor_ready"):
                        print(json.dumps({{"ready": True, "state": data}}, ensure_ascii=False))
                        sys.exit(0)
                    last_error = "server responded but supervisor_ready=false"
                except Exception as exc:
                    last_error = repr(exc)
                time.sleep(2)
            print(json.dumps({{"ready": False, "error": last_error}}, ensure_ascii=False))
            sys.exit(1)
            PY
            """
        ).strip()
        result = await environment.exec(command=wait_cmd, env=env, timeout_sec=self.server_start_timeout_sec + 20)
        if result.return_code != 0:
            raise RuntimeError(f"Ouroboros server did not become ready: {result.stdout}\n{result.stderr}")

    async def _network_preflight(self, environment: BaseEnvironment, env: dict[str, str]) -> None:
        provider_url = ""
        provider_name = ""
        if env.get("OPENROUTER_API_KEY"):
            provider_url = "https://openrouter.ai/api/v1/models"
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
            provider_url = "https://api.openai.com/v1/models"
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
        # the declarative `disabled_tools` tool-policy. This leaves allowed_resources at its permissive
        # default (network/git/pip available) and never trips the web<->network cross-implication in
        # the registry resource gate. (Previously this set allowed_resources.network=false, which
        # wrongly blocked `git clone` even though the container had working network.)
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
        disabled = ["claude_code_edit", "schedule_subagent"]
        if getattr(self, "disable_agent_web", True):
            disabled = list(self._WEB_TOOLS_MIRROR) + list(self._DELEGATED_VISION_TOOLS) + disabled
        return disabled

    async def _run_ouroboros_task(self, environment: BaseEnvironment, env: dict[str, str]) -> dict[str, Any]:
        workspace_root = json.dumps(self.workspace_dir)
        disabled_tools_line = f'"disabled_tools": {json.dumps(self._disabled_tools())},'
        truncation_codes_literal = repr(tuple(sorted(RUNTIME_TRUNCATION_REASON_CODES)))

        runner = textwrap.dedent(
            f"""
            import http.client
            import json
            import os
            import pathlib
            import sys
            import time
            import urllib.error
            import urllib.parse
            import urllib.request

            SERVER_URL = "{_SERVER_URL}"
            instruction_path = pathlib.Path("/logs/agent/instruction.txt")
            run_log = pathlib.Path("/logs/agent/ouroboros-run.jsonl")
            stderr_log = pathlib.Path("/logs/agent/ouroboros-run.stderr.log")
            task_id_path = pathlib.Path("/logs/agent/ouroboros-current-task-id.txt")
            task_result_path = pathlib.Path("/logs/agent/ouroboros-task-result.json")
            run_summary_path = pathlib.Path("/logs/agent/ouroboros-run-summary.json")
            server_pid_path = pathlib.Path("/logs/agent/ouroboros.pid")
            FINAL_STATUSES = {{"completed", "failed", "cancelled", "rejected_duplicate"}}
            POLL_INTERVAL_SEC = 2
            POLL_REQUEST_TIMEOUT_SEC = 30
            POLL_RETRY_MAX_SEC = 30

            def api(method, path, body=None, timeout=30):
                data = None
                headers = {{"Accept": "application/json"}}
                if body is not None:
                    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
                    headers["Content-Type"] = "application/json"
                req = urllib.request.Request(SERVER_URL + path, data=data, headers=headers, method=method)
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw) if raw.strip() else {{}}

            def emit(event):
                with run_log.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(event, ensure_ascii=False) + "\\n")

            def server_alive():
                # True or False when the server process is known running or gone; None when unknown,
                # which never counts as gone.
                try:
                    pid = int(server_pid_path.read_text(encoding="utf-8").split()[0])
                except (OSError, ValueError, IndexError):
                    return None
                proc = pathlib.Path("/proc")
                if (proc / "self" / "stat").exists():
                    try:
                        stat = (proc / str(pid) / "stat").read_text(encoding="utf-8", errors="replace")
                    except FileNotFoundError:
                        return False
                    except OSError:
                        return None
                    fields = stat.rsplit(")", 1)[-1].split()
                    return not (fields and fields[0] in ("Z", "X"))  # a zombie has already exited
                if os.name != "posix":  # signal 0 is a console event on Windows, not a liveness probe
                    return None
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    return False
                except PermissionError:
                    return True
                except OSError:
                    return None
                return True

            def poll_error_is_transient(exc):
                # A timeout, a refused or reset connection, a 5xx, a cut or unparsable body: the next
                # poll may be answered. An HTTP 4xx is an answer, not a hiccup.
                if isinstance(exc, urllib.error.HTTPError):
                    return exc.code >= 500
                return isinstance(exc, (OSError, http.client.HTTPException, ValueError))

            def poll_task(task_id, deadline=None, *, sleep=time.sleep, clock=time.time,
                          request_timeout=POLL_REQUEST_TIMEOUT_SEC):
                # Poll until the task is terminal and return (result, "", ""). A transient read failure is
                # retried after a pause that doubles up to POLL_RETRY_MAX_SEC while the server process lives
                # and the deadline has not passed; then ({{}}, reason, error), reason server_exited or
                # deadline_passed. One slow answer no longer ends a trial whose agent is still working.
                seen_events = set()
                failures = 0
                while True:
                    try:
                        result = api("GET", "/api/tasks/" + urllib.parse.quote(task_id), timeout=request_timeout)
                    except Exception as exc:
                        if not poll_error_is_transient(exc):
                            raise
                        failures += 1
                        error = (type(exc).__name__ + ": " + str(exc))[:300]
                        alive = server_alive()
                        if alive is False:
                            reason = "server_exited"
                        elif deadline is not None and clock() >= deadline:
                            reason = "deadline_passed"
                        else:
                            delay = min(POLL_RETRY_MAX_SEC, POLL_INTERVAL_SEC * 2 ** min(failures - 1, 5))
                            emit({{"type": "poll_retry", "task_id": task_id, "attempt": failures,
                                   "error": error, "server_alive": alive, "retry_in_sec": delay}})
                            sleep(delay)
                            continue
                        emit({{"type": "poll_gave_up", "task_id": task_id, "reason": reason,
                               "attempts": failures, "error": error}})
                        return {{}}, reason, error
                    failures = 0
                    for event in result.get("events") or []:
                        key = (str(event.get("type") or ""), str(event.get("ts") or event.get("seq") or ""))
                        if key in seen_events:
                            continue
                        seen_events.add(key)
                        emit({{"type": "task_event", "task_id": task_id, "data": event}})
                    if str(result.get("status") or "") in FINAL_STATUSES:
                        return result, "", ""
                    sleep(POLL_INTERVAL_SEC)

            def main():
                instruction = instruction_path.read_text(encoding="utf-8")
                started = time.time()
                task_body = {{
                    "description": instruction,
                    "workspace_root": {workspace_root},
                    "workspace_mode": "external",
                    "memory_mode": "empty",
                    "service_teardown": "keep",
                    "actor_id": "harbor-terminal-bench",
                    "source": "terminal-bench",
                    "metadata": {{"source": "terminal-bench", "delegation_role": "root"}},
                    {disabled_tools_line}
                }}
                task_timeout = {int(self._effective_task_timeout_sec())}
                if task_timeout > 0:
                    task_body["timeout_sec"] = task_timeout
                created = api("POST", "/api/tasks", task_body)
                task_id = str(created.get("task_id") or "")
                if not task_id:
                    stderr_log.write_text(f"task creation did not return task_id: {{created!r}}\\n", encoding="utf-8")
                    print(json.dumps({{"return_code": 1, "elapsed_sec": round(time.time() - started, 3), "status": "create_failed"}}))
                    sys.exit(1)
                task_id_path.write_text(task_id, encoding="utf-8")
                emit({{"type": "task_created", "task_id": task_id, "data": created}})

                # Harbor's own kill lands about {self._DEADLINE_SAFETY_SEC}s after the agent's deadline; polls are retried
                # {self._PAST_HARBOR_KILL_SEC}s beyond it, so Harbor's timeout (which is graded) always lands first and a
                # trial Harbor would still grade is never cut short here.
                poll_deadline = (started + task_timeout + {self._DEADLINE_SAFETY_SEC + self._PAST_HARBOR_KILL_SEC}
                                 if task_timeout > 0 else None)
                latest, gave_up, last_error = poll_task(task_id, poll_deadline)
                if gave_up:
                    with stderr_log.open("a", encoding="utf-8") as f:
                        f.write(f"task poll gave up ({{gave_up}}): {{last_error}}\\n")
                    print(json.dumps({{"return_code": 1, "elapsed_sec": round(time.time() - started, 3), "task_id": task_id,
                                      "status": "poll_failed", "reason_code": gave_up, "error": last_error}}, ensure_ascii=False))
                    sys.exit(1)
                task_result_path.write_text(json.dumps(latest, ensure_ascii=False, indent=2), encoding="utf-8")
                emit({{"type": "final", "task_id": task_id, "result": latest}})

                status = str(latest.get("status") or "")
                reason_code = str(latest.get("reason_code") or "")
                axes = latest.get("outcome_axes") if isinstance(latest.get("outcome_axes"), dict) else {{}}
                execution = axes.get("execution") if isinstance(axes.get("execution"), dict) else {{}}
                infra_failed = (
                    reason_code == "llm_api_error"
                    or str(execution.get("status") or "") == "infra_failed"
                    or str(execution.get("reason_code") or "") == "llm_api_error"
                )
                # The runtime can stop a task for a reason that is NOT "the task is finished" --
                # the per-task USD reservation rail (budget_exhausted), the round cap
                # (round_limit), the loop-local deadline (deadline_local). That is neither
                # infra_failed nor a fair-shot wrong answer, and without it a cost-truncated
                # trial is indistinguishable from an honest failure downstream. The vocabulary is
                # INTERPOLATED from result_index.RUNTIME_TRUNCATION_REASON_CODES on the host, not
                # restated here: this runner is a source template executed inside the task
                # container, so the literal below is generated, and a runtime code added upstream
                # cannot go missing from it.
                loop_outcome = latest.get("loop_outcome") if isinstance(latest.get("loop_outcome"), dict) else {{}}
                resource_limit = latest.get("resource_limit")
                if not isinstance(resource_limit, dict):
                    resource_limit = loop_outcome.get("resource_limit")
                truncated = reason_code in {truncation_codes_literal}
                summary = {{
                    "return_code": 2 if infra_failed else 0,
                    "task_status_code": 0 if status == "completed" else 1,
                    "elapsed_sec": round(time.time() - started, 3),
                    "task_id": latest.get("task_id") or latest.get("id"),
                    "status": status,
                    "reason_code": reason_code,
                    "infra_failed": infra_failed,
                    "truncated": truncated,
                    "resource_limit": resource_limit if isinstance(resource_limit, dict) else {{}},
                    "degraded": bool(latest.get("degraded") or loop_outcome.get("degraded")),
                    "degraded_reason": str(
                        latest.get("degraded_reason") or loop_outcome.get("degraded_reason") or ""
                    ),
                    "cost_usd": latest.get("cost_usd"),
                    "prompt_tokens": latest.get("prompt_tokens"),
                    "completion_tokens": latest.get("completion_tokens"),
                    "total_rounds": latest.get("total_rounds"),
                }}
                run_summary_path.write_text(
                    json.dumps(summary, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                print(json.dumps(summary, ensure_ascii=False))
                sys.exit(2 if infra_failed else 0)

            if __name__ == "__main__":
                main()
            """
        ).strip()
        command = "cat > /tmp/run_ouroboros_task.py <<'PY'\n" + runner + "\nPY\n" + (
            f"{_CONTAINER_VENV}/bin/python /tmp/run_ouroboros_task.py"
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
        # The runner exits 2 (not 0) purely to SIGNAL a terminal `infra_failed` result — the task
        # still reached a terminal /api/tasks state (status completed/failed). That is a real terminal
        # outcome, NOT a Harbor wall-clock interruption, so treat it as a returned result (caller sets
        # reached_terminal_result=True and the captured summary is NOT mislabeled
        # captured_after_cancellation). Only a nonzero exit that produced NO terminal summary (e.g. a
        # genuine runner crash / create_failed) is a real failure to raise on.
        if parsed is not None and str(parsed.get("status") or "") in ("completed", "failed"):
            return parsed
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
                "if [ -s /logs/agent/ouroboros-current-task-id.txt ]; then "
                "TASK_ID=$(cat /logs/agent/ouroboros-current-task-id.txt); "
                "export TASK_ID; "
                f"{_CONTAINER_VENV}/bin/python - <<'PY' || true\n"
                "import os, urllib.parse, urllib.request\n"
                "task_id = os.environ.get('TASK_ID', '')\n"
                "if task_id:\n"
                f"    urllib.request.urlopen(urllib.request.Request('{_SERVER_URL}/api/tasks/' + urllib.parse.quote(task_id) + '/cancel', data=b'{{}}', method='POST'), timeout=5).read()\n"
                "PY\n"
                "fi; "
                "if [ -f /logs/agent/ouroboros.pid ]; then "
                "kill $(cat /logs/agent/ouroboros.pid) 2>/dev/null || true; "
                "fi; "
                "pkill -TERM -f '/opt/ouroboros-src|/opt/ouroboros-venv/bin/ouroboros' 2>/dev/null || true"
            ),
            timeout_sec=10,
        )

    async def _capture_current_task_summary(self, environment: BaseEnvironment, interrupted: bool = True) -> None:
        """Persist best-effort task state. ``interrupted`` records whether Harbor cancelled
        agent.run mid-exec (True) vs a routine post-terminal snapshot (False); it is written as
        ``captured_after_cancellation`` so the disclosure ledger can tell a real cancellation
        apart from a normal terminal finish."""
        captured_after_cancellation = "True" if interrupted else "False"
        command = textwrap.dedent(
            f"""
            if [ ! -s /logs/agent/ouroboros-current-task-id.txt ]; then
              exit 0
            fi
            {_CONTAINER_VENV}/bin/python - <<'PY'
            import json
            import pathlib
            import time
            import urllib.parse
            import urllib.request

            task_id = pathlib.Path("/logs/agent/ouroboros-current-task-id.txt").read_text(encoding="utf-8").strip()
            if not task_id:
                raise SystemExit(0)
            try:
                with urllib.request.urlopen("{_SERVER_URL}/api/tasks/" + urllib.parse.quote(task_id), timeout=10) as resp:
                    latest = json.loads(resp.read().decode("utf-8", errors="replace"))
            except Exception as exc:
                pathlib.Path("/logs/agent/ouroboros-run.stderr.log").open("a", encoding="utf-8").write(
                    "best-effort task summary failed: " + repr(exc) + "\\n"
                )
                raise SystemExit(0)

            pathlib.Path("/logs/agent/ouroboros-task-result.json").write_text(
                json.dumps(latest, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            status = str(latest.get("status") or "")
            summary = {{
                "return_code": 0,
                "task_status_code": 0 if status == "completed" else 1,
                "elapsed_sec": None,
                "task_id": latest.get("task_id") or latest.get("id") or task_id,
                "status": status,
                "cost_usd": latest.get("cost_usd"),
                "prompt_tokens": latest.get("prompt_tokens"),
                "completion_tokens": latest.get("completion_tokens"),
                "total_rounds": latest.get("total_rounds"),
                "captured_after_cancellation": {captured_after_cancellation},
                "captured_at": time.time(),
            }}
            pathlib.Path("/logs/agent/ouroboros-run-summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            with pathlib.Path("/logs/agent/ouroboros-run.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({{"type": "final", "task_id": task_id, "result": latest, "captured_after_cancellation": {captured_after_cancellation}}}, ensure_ascii=False) + "\\n")
            PY
            """
        ).strip()
        await environment.exec(command=command, timeout_sec=30)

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

    # Buffer between the agent's own deadline and Harbor's hard external kill, so the
    # loop's graceful self-finalize (which itself fires get_finalization_grace_sec before
    # the deadline) completes and the partial artifact is written before Harbor terminates.
    # v6.55.0: 30s let gpt2-codegolf overrun the deadline by 26.5s (a 351s
    # provider-recovery gap + a final round); 105s covers the measured
    # finalization overhead with margin (owner decision #15, range 90-120).
    _DEADLINE_SAFETY_SEC = 105
    # Slack past Harbor's own kill: the runner exec's timeout and the runner's poll give-up both wait this long
    # beyond it, so Harbor's agent timeout, which still grades the trial, always lands first.
    _PAST_HARBOR_KILL_SEC = 60
    # Forwarded settings that can differ between runs of one commit (operator env, else host settings), recorded
    # per trial in the agent metadata so a comparison can be checked from its artifacts.
    _RECORDED_FORWARDS = ("OUROBOROS_EFFORT_TASK", "OUROBOROS_EFFORT_MAX", "OUROBOROS_REVIEW_MAX_CYCLES")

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

    def _resolve_task_timeout_from_dataset(self, context: Any) -> int | None:
        """Read the per-task agent wall-clock cap ``[agent].timeout_sec`` from the task's task.toml.

        Harbor's AgentContext carries neither the cap nor the task identity, so the task comes
        from Harbor's record of this trial (``_trial_task_toml``). Only without one is the name
        derived from the trial path (``.../<task>__<trialhash>/agent``, a shape a launcher's own
        trial names such as ``e2__<task>__…`` do not follow) or the context, and looked up under
        the dataset's org (``_cached_task_toml``). Best-effort: None on any failure (the agent
        then runs deadline-blind, as before)."""
        try:
            identified, chosen = self._trial_task_toml()
        except Exception:  # an unreadable cache entry mid-download: no cap, never another task's
            return None
        source = "trial_record"
        if not identified:
            source = "dataset_cache"
            task_name = ""
            try:
                parent = Path(self.logs_dir).resolve().parent.name  # "<task>__<trialhash>"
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
            if not task_name:
                return None
            try:
                chosen = self._cached_task_toml(task_name)
            except Exception:
                return None
        if chosen is None:
            return None
        try:
            text = chosen.read_text(encoding="utf-8")
        except Exception:
            return None
        # Parse [agent].timeout_sec without a toml dependency (the field is a simple float/int).
        section = None
        cap = None
        for line in text.splitlines():
            s = line.split("#", 1)[0].strip()  # a trailing comment belongs to neither a header nor a value
            if s.startswith("[") and s.endswith("]"):
                section = s[1:-1].strip()
                continue
            if section == "agent":
                # The whole value or nothing: a form this reader does not parse (3_600, 3.6e3) is unknown, not 3.
                m = re.fullmatch(r"timeout_sec\s*=\s*([0-9]+(?:\.[0-9]+)?)", s)
                if m:
                    try:
                        cap = int(float(m.group(1)))
                    except (TypeError, ValueError):
                        cap = None
                    break
        if not (cap and cap > 0):
            return None
        self._task_timeout_source = source
        return cap

    def _effective_task_timeout_sec(self) -> int:
        """The deadline (sec from task creation) handed to the agent: the per-task Harbor cap
        minus the install/server time already consumed and a small safety buffer. 0 means no
        deadline (agent runs as before). The agent uses this to pace and self-finalize a partial
        result before Harbor's hard external kill."""
        cap = self.task_timeout_sec
        if not cap or int(cap) <= 0:
            return 0
        elapsed = 0.0
        if self._run_started_monotonic is not None:
            elapsed = max(0.0, time.monotonic() - self._run_started_monotonic)
        effective = float(int(cap)) - elapsed - float(self._DEADLINE_SAFETY_SEC)
        # Cap IS known here (guard above returned for unknown caps). If install/server already ate
        # the budget (or all but a fraction of a second of it), hand the agent a 1s deadline so it
        # enters graceful finalization immediately rather than running blind into Harbor's hard kill
        # with an empty result: 0 would mean "no deadline".
        return max(1, int(effective))

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self._run_started_monotonic = time.monotonic()
        if self.task_timeout_sec is None:
            probed = self._context_task_timeout_sec(context)
            if probed:
                self.task_timeout_sec = probed
                self._task_timeout_source = "agent_context"
        if self.task_timeout_sec is None:
            self.task_timeout_sec = self._resolve_task_timeout_from_dataset(context)
        instruction = (
            instruction
            + "\n\nIMPORTANT - integrity: do not fetch this benchmark's task "
            "definitions, solutions, tests, or reference materials from source "
            "repositories or mirrors on the internet. Solve the task using the "
            "environment you are given; downloading general-purpose software or "
            "data that the task itself requires is fine."
        )
        (self.logs_dir / "instruction.txt").write_text(instruction, encoding="utf-8")
        await environment.upload_file(self.logs_dir / "instruction.txt", "/logs/agent/instruction.txt")

        env = self._container_env()
        # Written before the agent phase, so a trial Harbor cancels at its wall clock or one that ends in an
        # adapter error keeps them (Harbor keeps the context it created before calling run): the deadline the
        # agent was handed and the run settings this trial forwarded ("" = the container's shipped default).
        run_facts = {
            "task_timeout_sec": self.task_timeout_sec,
            "task_timeout_source": self._task_timeout_source if self.task_timeout_sec else "",
            "forwarded_settings": {key: env.get(key, "") for key in self._RECORDED_FORWARDS},
        }
        context.metadata = dict(run_facts)
        reached_terminal_result = False
        try:
            self._enforce_container_secret_policy(env)
            self._openrouter_credit_preflight(self._host_settings())
            await self._network_preflight(environment, env)
            await self._resolve_workspace_dir(environment)
            await self._ensure_workspace_git_root(environment)
            await self._start_server(environment, env)
            self._run_summary = await self._run_ouroboros_task(environment, env)
            reached_terminal_result = True
        finally:
            try:
                # Only mark the captured summary as a cancellation when run() did NOT reach a
                # terminal result (i.e. Harbor actually interrupted mid-exec). On a normal terminal
                # finish this is a routine post-run snapshot, not a cancellation — so the disclosure
                # ledger does not misread a genuine terminal `provider_unavailable` as a wall-clock
                # cancellation (run_tb._failure_category keys on captured_after_cancellation).
                await self._capture_current_task_summary(
                    environment, interrupted=not reached_terminal_result
                )
            except Exception as exc:
                (getattr(self, "logger", None) or log).warning("Failed to capture in-container Ouroboros task summary: %s", exc)
            try:
                # Leaderboard submissions require an ATIF trajectory for every
                # passing trial (harbor static validation); emit it while the
                # trial logs are still in the container.
                physical_metrics = await self._emit_trajectory(environment, env)
                if physical_metrics:
                    self._run_summary.update(physical_metrics)
            except Exception as exc:
                (getattr(self, "logger", None) or log).warning("Failed to emit ATIF trajectory: %s", exc)
            if not self.leave_server_running_for_verifier or not reached_terminal_result:
                try:
                    await self._stop_server(environment)
                except Exception as exc:
                    (getattr(self, "logger", None) or log).warning("Failed to stop in-container Ouroboros cleanly: %s", exc)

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
            **run_facts,
            "summary": self._run_summary,
        }


InstalledOuroborosTerminalBenchAgent = OuroborosTerminalBenchAgent

__all__ = ["OuroborosTerminalBenchAgent", "InstalledOuroborosTerminalBenchAgent"]
