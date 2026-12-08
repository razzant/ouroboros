"""Settings and lifecycle for the real Ouroboros server inside one PLE trial."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import time
import urllib.parse
from pathlib import Path

from devtools.benchmarks.common import model_slots, server_runner
from ouroboros.deployment_policy import POLICY_ENV
from ouroboros.net_transport import MODEL_PROXY_REQUIRED_ENV
from ouroboros.node_runtime import CARRIED_NODE_ENV
from ouroboros.settings_defaults import FINALIZATION_GRACE_DEFAULT_SEC

from . import policy
from .vendor.taskbridge import time_share

LOCAL_NO_PROXY = "127.0.0.1,localhost"
INITIAL_FREE_BYTES = 64 * 1024 * 1024


def git_environment(repo: Path) -> dict[str, str]:
    return {
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "safe.directory",
        "GIT_CONFIG_VALUE_0": str(repo),
    }


def settings_for(model: policy.Model, servers: list[dict], *, time_left: float | None = None) -> dict:
    """Compile the fixed-model benchmark actor without any installation settings."""
    overrides = {
        "OPENAI_COMPATIBLE_BASE_URL": model.base_url,
        "OPENAI_COMPATIBLE_API_KEY": model.key,
        "OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED": model.base_url,
        "OUROBOROS_EFFORT_MIN": model.effort,
        "OUROBOROS_EFFORT_TASK": model.effort,
        "OUROBOROS_EFFORT_MAX": model.effort,
        "OUROBOROS_TASK_REVIEW_MODE": "required",
        "OUROBOROS_RUNTIME_MODE": "advanced",
        "OUROBOROS_MAX_WORKERS": 2,
        "OUROBOROS_POST_TASK_EVOLUTION": "false",
        "OUROBOROS_MAIN_WEB_SEARCH": "off",
        "OUROBOROS_STARTER_SKILLS": "[]",
        # The organizer controls spending on the one permitted endpoint.
        "TOTAL_BUDGET": 0.0,
        "OUROBOROS_PER_TASK_COST_USD": 0.0,
        "MCP_ENABLED": True,
        "MCP_SERVERS": servers,
        "MCP_TOOL_TIMEOUT_SEC": 620,
    }
    if time_left is not None:
        # On short tasks the native 120-second grace would trigger finalization
        # at the first round, before the agent can use the task's tools.
        left = max(0.0, time_left)
        overrides["OUROBOROS_FINALIZATION_GRACE_SEC"] = int(left - time_share(left, FINALIZATION_GRACE_DEFAULT_SEC))
    model_slots.fixed_model_actor_snapshot(
        model.route, review_slots=1, review_effort=model.effort, target=overrides,
    )
    settings = server_runner.build_isolated_settings({}, include_claude_sdk_defaults=False, **overrides)
    actor = model_slots.runtime_actor_snapshot(settings, expected_model=model.route)
    grants = server_runner.isolated_credential_grants(settings, include_claude_sdk_defaults=False)
    compatible = {
        "OPENAI_COMPATIBLE_BASE_URL", "OPENAI_COMPATIBLE_API_KEY", "OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED",
    }
    if actor["mismatches"] or set(grants["granted"]) - compatible:
        raise RuntimeError("PLE model pin or credential boundary failed")
    return settings


class TrialServer(server_runner.IsolatedServer):
    """A read-only source snapshot with all mutable state in a trial directory."""

    def __init__(self, repo: Path, root: Path, node: Path, settings: dict):
        self.trial_root = root
        self.node = node
        data = root / "data"
        data.mkdir()
        server_runner.seed_owner_state(data)
        path = data / "settings.json"
        raw = server_runner._settings_json_bytes(settings)
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as output:
            output.write(raw)
        super().__init__(
            repo, data, path, settings_authoritative_env=True,
            expected_settings_sha256=hashlib.sha256(raw).hexdigest(),
            stdio_path=root / "server.log",
        )

    def _env(self) -> dict:
        env = super()._env()
        # Forward the fresh settings snapshot and only the platform/egress inputs
        # required to start it. The organizer aliases and operator SDK state stop here.
        keep = {
            "PATH", "TMPDIR", "TMP", "TEMP", "LANG", "LC_ALL", "USER", "LOGNAME",
            "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy",
            "SSL_CERT_FILE", "SSL_CERT_DIR",
            "OUROBOROS_APP_ROOT", "OUROBOROS_REPO_DIR", "OUROBOROS_DATA_DIR",
            "OUROBOROS_SETTINGS_PATH", "OUROBOROS_SETTINGS_SHA256",
            "OUROBOROS_SERVER_HOST", "OUROBOROS_SERVER_PORT", "OUROBOROS_HOST_SERVICE_PORT",
            "OUROBOROS_USER_FILES_ROOT", "OUROBOROS_DELIVERABLES_ROOT",
        }
        env = {key: value for key, value in env.items() if key in keep}
        home = self.trial_root / "home"
        home.mkdir(exist_ok=True)
        env.update({
            "HOME": str(home),
            "NO_PROXY": LOCAL_NO_PROXY,
            "no_proxy": LOCAL_NO_PROXY,
            "PYTHONDONTWRITEBYTECODE": "1",
            **git_environment(self.clone),
            "OUROBOROS_SUBAGENT_WORKTREE_ROOT": str(self.trial_root / "worktrees"),
            "OUROBOROS_SUBAGENT_PROJECTS_ROOT": str(self.trial_root / "projects"),
            MODEL_PROXY_REQUIRED_ENV: "1",
            POLICY_ENV: str(self.clone.parent / "deployment.json"),
            CARRIED_NODE_ENV: str(self.node),
        })
        return env

    def prepare(self, servers: list[dict], cancelled) -> None:
        """Start the real server and allow discovery to settle before submitting."""
        self.start(ready_timeout=100)
        for name in policy.HOST_SKILLS:
            if cancelled.is_set():
                return
            reply = server_runner._api_status(
                self.base_url, "POST", f"/api/skills/{name}/toggle", {"enabled": False}, timeout=10,
            )
            if reply["status"] == 404:
                continue
            if reply["status"] != 200 or reply["body"].get("enabled") is not False:
                raise RuntimeError("could not disable a host-only skill")

        expected = {row["id"] for row in servers}
        deadline = time.monotonic() + 60
        while not cancelled.is_set():
            status = server_runner._api(self.base_url, "GET", "/api/mcp/status", timeout=5)
            ready = {row["id"] for row in status.get("servers", []) if row.get("complete")}
            if expected <= ready:
                return
            if time.monotonic() >= deadline:
                raise RuntimeError("PLE task MCP discovery did not complete")
            time.sleep(0.5)

    def submit_trial(self, description: str, effort: str, timeout: int) -> str:
        scratch = self.trial_root / "scratch"
        scratch.mkdir()
        body = {
            "description": description,
            "workspace_root": str(scratch),
            "workspace_mode": "external",
            "memory_mode": "empty",
            "reasoning_effort": effort,
            "execution_timeout_sec": timeout,
            "timeout_sec": timeout,
            "actor_id": "ple",
            "source": "ple",
            "disabled_tools": list(policy.DISABLED_TOOLS),
        }
        result = server_runner._api(self.base_url, "POST", "/api/tasks", body, timeout=15)
        if not result.get("task_id"):
            raise RuntimeError("Ouroboros did not admit the PLE task")
        return str(result["task_id"])

    def result(self, task_id: str) -> dict:
        return server_runner._api(
            self.base_url, "GET", "/api/tasks/" + urllib.parse.quote(task_id, safe=""), timeout=5,
        )


def source_provenance(repo: Path) -> tuple[str, str]:
    """Submitted source commit and the source-only Git commit the runtime can read."""
    submitted = (repo.parent / "submitted-source-sha").read_text(encoding="ascii").strip()
    if not re.fullmatch(r"[0-9a-f]{40}", submitted):
        raise ValueError("invalid submitted source SHA in the installation")
    runtime = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], env=os.environ | git_environment(repo),
        text=True, timeout=5,
    ).strip()
    return submitted, runtime
