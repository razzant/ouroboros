"""The environment that configures the container's Ouroboros, and the checks before a key may enter it.

The container is a fresh install without a settings file, so this environment is its whole configuration.
``container_profile`` says which host settings may reach it and records how it differs from a fresh install.
"""

from __future__ import annotations

import functools
import json
import os
import sys
import urllib.error
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

from devtools.benchmarks.common.manifests import openrouter_key_remaining, write_json
from devtools.benchmarks.common.model_slots import (
    container_subagents_setting, read_benchmark_settings, renamed_subagents_setting,
)
from devtools.benchmarks.common.run_profile import NO_WEB_TOOLS
from devtools.benchmarks.harbor_agent import container_profile
from devtools.benchmarks.harbor_agent.source_copy import CONTAINER_SRC
from ouroboros.provider_models import MODEL_SETTING_KEYS


def default_host_settings_path() -> Path:
    workspace = Path(__file__).resolve().parents[4]
    return Path(os.environ.get("OUROBOROS_SETTINGS_PATH") or workspace / "data" / "settings.json")


def served_names(env: Mapping[str, str]) -> dict[str, str]:
    """The models that ``env`` names, in every role and API row, each as ``container_profile.served_name`` says."""
    served = functools.cache(lambda name: container_profile.served_name(name, env) if name else name)
    roster = container_profile.ROSTER_KEY
    return {**{key: ",".join(served(name.strip()) for name in env[key].split(",")) for key in MODEL_SETTING_KEYS if env.get(key)},
            **({roster: renamed_subagents_setting(env[roster], served)} if env.get(roster) else {})}


class ContainerEnvironment:
    """The configuration half of the agent. Reads the kwargs (``agent_kwargs``) of the class it joins."""

    # Seconds the product keeps to finish its answer once its own deadline is near (owner decision, 2026-12-03):
    # with the 15 s of ``deadline_safety_sec`` they replace the former 105 s + 120 s on 900 s tasks.
    _FINALIZATION_GRACE_SEC = 15
    # Mirror of ouroboros/tools/registry.py::_WEB_TOOLS; tests/test_devtools_benchmarks.py compares the two.
    _WEB_TOOLS_MIRROR = ("web_search", "browse_page", "browser_action", "youtube_transcript")
    _DELEGATED_VISION_TOOLS = ("analyze_screenshot", "vlm_query")

    def _host_settings(self) -> dict[str, Any]:
        from ouroboros.context_mode_compat import normalize_context_mode_compat

        return normalize_context_mode_compat(container_profile.lent_settings(
            read_benchmark_settings(self.host_settings_path), named=self.host_settings_named))

    def _container_secret_injection_allowed(self, settings: dict[str, Any]) -> bool:
        return container_profile.allows_container_secrets(settings, os.environ)

    def _available_host_secret_keys(self, settings: dict[str, Any]) -> list[str]:
        sources = (getattr(self, "_extra_env", None) or {}, os.environ, settings)
        return [key for key in sorted(container_profile.SECRET_KEYS)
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
                "The installed Harbor agent refuses to inject long-lived provider "
                f"credentials into task containers by default ({names}). Use a host-mediated LLM "
                "bridge when available, or set OUROBOROS_BENCH_ALLOW_CONTAINER_SECRETS=1 only for "
                "trusted local runs where the task container and logs are under operator control."
            )

    def _task_mcp_servers(self) -> list[dict[str, Any]]:
        """The MCP servers that the task declares, as rows of the product's own setting. A local server keeps its
        process for the whole task; one behind an address gets a new session for each call, as everywhere in Ouroboros."""
        rows: list[dict[str, Any]] = []
        for server in getattr(self, "mcp_servers", None) or []:
            place = ({"command": server.command, "args": list(server.args), "task_session": True}
                     if server.transport == "stdio" else {"url": server.url})
            rows.append({"id": server.name, "name": server.name, "enabled": True,
                         "transport": server.transport.replace("-", "_"), **place})
        return rows

    def _container_env(self, *, report: bool = True) -> dict[str, str]:
        settings = self._host_settings()
        given = getattr(self, "_extra_env", None) or {}
        agent_env = {container_profile.SIGN_IN if key.upper() == container_profile.SIGN_IN else key: value for key, value in given.items()}
        # First source that names a key wins, and the record says which one did.
        sources = (
            (self._fixed_slots, "one measured model and its own reviewers (--all-model)"),
            (self.server_settings, "chosen by this run (server_settings)"),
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
        connections = container_profile.forwarded_connection_settings(settings, os.environ, given, report_agent_env=False)
        for key, (value, i) in connections.items():
            if str("" if value is None else value).strip():  # blanks are no key and no address
                env[key], origins[key] = str(value), sources[i + 2][1]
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

        # Model names stay as they were given until the end; a job's digest is of its rows under the name that it stores.
        measured = self.ouroboros_model or env.get("OUROBOROS_MODEL", "")  # by kwarg, environment or named settings
        if measured:
            env["OUROBOROS_MODEL"] = measured
            roster = container_subagents_setting(measured, env.get("OUROBOROS_SUBAGENTS"))
            if self._roster_sha256 and sha256(roster.encode("utf-8")).hexdigest() != self._roster_sha256:
                raise ValueError("OUROBOROS_SUBAGENTS changed: restore the original API review pool or start a new job")
            env["OUROBOROS_SUBAGENTS"] = roster
        if light := self.ouroboros_light_model or env.get("OUROBOROS_MODEL_LIGHT") or measured:
            env["OUROBOROS_MODEL_LIGHT"] = light
        if self.reasoning_effort:
            env["OUROBOROS_EFFORT_TASK"] = self.reasoning_effort
            env["OUROBOROS_EFFORT_MIN"] = env["OUROBOROS_EFFORT_MAX"] = self.reasoning_effort

        fallback_pin = measured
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
                "OUROBOROS_REPO_DIR": CONTAINER_SRC,
                "OUROBOROS_DATA_DIR": self.data_dir,
                "OUROBOROS_SETTINGS_PATH": f"{self.data_dir}/settings.json",
                "OUROBOROS_PID_FILE": "/logs/agent/ouroboros.pid",
                "OUROBOROS_PORT_FILE": f"{self.data_dir}/state/server_port",
                "OUROBOROS_SERVER_HOST": "127.0.0.1",
                "OUROBOROS_SERVER_PORT": "8765",
                "OUROBOROS_WORKER_START_METHOD": "spawn",
                "OUROBOROS_RUNTIME_MODE": self.runtime_mode,
                "OUROBOROS_TASK_REVIEW_MODE": self.task_review_mode,
                "OUROBOROS_MAX_WORKERS": str(self.max_workers),
                "OUROBOROS_SAFETY_MODE": self.safety_mode,
                "OUROBOROS_CHROMIUM_SANDBOX": "off",
                "OUROBOROS_MAIN_WEB_SEARCH": "off",
                "PYTHONUNBUFFERED": "1",  # for the agent's commands; the server itself starts with -E -u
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
        if servers := self._task_mcp_servers():
            env["MCP_ENABLED"], env["MCP_SERVERS"] = "true", json.dumps(servers)
            origins.update(dict.fromkeys(("MCP_ENABLED", "MCP_SERVERS"), "the task declares these servers"))
        elif self.disable_agent_web:
            env["MCP_ENABLED"] = "false"
        # The run named these itself, so they decide over the defaults above (``agent_kwargs`` refuses what it may not
        # name). A forwarded one was already taken from its first source.
        for key in self.server_settings.keys() - set(container_profile.FORWARDED_KEYS):
            env[key], origins[key] = self.server_settings[key], "chosen by this run (server_settings)"
        closed = container_profile.CONNECTION_INPUTS | container_profile.WITHHELD_SETTINGS | self._fixed_slots.keys()
        for extra_k, extra_v in agent_env.items():
            if extra_k not in env and extra_k.upper() not in closed and extra_v is not None:
                env[extra_k] = str(extra_v)
                origins[extra_k] = "--agent-env"
        if measured:  # every role and row has its model by now, and every connection is on or off
            env.update(served_names(env))
        self._unused_credentials = container_profile.unused_secrets(env, web=self._can_search())
        for key in self._unused_credentials:
            del env[key]
        if container_profile.SIGN_IN_KEY not in env:
            env.pop(container_profile.SIGN_IN, None)
        self._withheld_credentials = sorted(set(self._available_host_secret_keys(settings)) - env.keys())
        for extra_k, extra_v in agent_env.items():
            if extra_v is None or env.get(extra_k) == str(extra_v):
                continue
            if extra_k in self._unused_credentials:
                reason = "no model of this run calls its provider"
            elif extra_k not in closed and extra_k.upper() in closed:
                reason = "this name counts in capitals only"
            elif extra_k == "OUROBOROS_CONNECTIONS":
                reason = "named connections are not exported to the container"
            elif extra_k in container_profile.CONNECTION_INPUTS and not str(extra_v).strip():
                reason = "blank connection input"
            elif extra_k in container_profile.SECRET_KEYS and not self._container_secret_injection_allowed(settings):
                reason = "provider credential opt-in is off"
            elif extra_k in container_profile.CONNECTION_INPUTS:
                reason = "connection inputs do not match the selected endpoint"
            elif extra_k in container_profile.WITHHELD_SETTINGS:
                reason = "a run may not put this secret, or a place for one, into a container"
            elif extra_k in self._fixed_slots:
                reason = "every role has the measured model (--all-model)"
            else:
                reason = "set by the container profile"
            if report:
                print(f"not used: {extra_k}: {reason}", file=sys.stderr)
        container_profile.require_container_routes(env, web=not self.disable_agent_web)
        self._origins = {key: why for key, why in origins.items() if env.get(key) == forwarded.get(key, env.get(key))}
        return env

    def _can_search(self) -> bool:
        """Whether the agent's own web search can run in this task, by the questions that the product's dispatch asks. It calls models
        that no role names, so their keys belong into the container only then."""
        from ouroboros.contracts.task_contract import normalize_allowed_resources
        from ouroboros.tools import registry_guards

        task = SimpleNamespace(task_contract={
            "disabled_tools": self._disabled_tools(), "allowed_resources": normalize_allowed_resources(self.task_fields.get("allowed_resources"))})
        return "web_search" not in registry_guards._disabled_tools(task) and registry_guards._resource_allowed(task, "web")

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
        if self.disabled_tools is not None:  # the run's own list, under the same promise of no web
            disabled = list(self.disabled_tools)
        if getattr(self, "disable_agent_web", True):
            disabled = list(dict.fromkeys([*self._WEB_TOOLS_MIRROR, *self._DELEGATED_VISION_TOOLS, *NO_WEB_TOOLS,
                                           *disabled]))
        return disabled
