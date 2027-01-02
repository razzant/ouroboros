"""The constructor kwargs of the shared agent: the whole interface a run or a benchmark subclass can set.

Harbor stores them in the job's configuration, so a kwarg that a saved job may name is never removed or given
another meaning. ``--agent-kwarg name=value`` arrives as JSON when it parses as JSON, else as text.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field, fields
from typing import Any, Mapping

from ouroboros.config import EFFORT_SCALE

#: What the agent may do to the task's folder: nothing; nothing, and it must be a Git root; create and ``git init`` it.
WORKSPACE_GIT = ("leave", "require", "init")
#: Fields of ``POST /api/tasks`` that the agent itself decides, under every name the gateway reads them by.
_OWN_TASK_FIELDS = frozenset({"description", "workspace_root", "workspace_mode", "timeout_sec", "timeout", "deadline_at",
                              "disabled_tools", "task_id", "reasoning_effort"})
#: Kwargs whose value is one Ouroboros setting (or its group); ``server_settings`` may not name it a second time.
SETTING_KWARGS = {
    "OUROBOROS_MODEL": "ouroboros_model", "OUROBOROS_MODEL_LIGHT": "ouroboros_light_model",
    "OUROBOROS_MODEL_FALLBACK": "ouroboros_model", "OUROBOROS_MODEL_FALLBACKS": "ouroboros_model",
    "OUROBOROS_EFFORT_TASK": "reasoning_effort", "OUROBOROS_EFFORT_MIN": "reasoning_effort",
    "OUROBOROS_EFFORT_MAX": "reasoning_effort", "OUROBOROS_MAX_WORKERS": "max_workers",
    "OUROBOROS_RUNTIME_MODE": "runtime_mode", "OUROBOROS_SAFETY_MODE": "safety_mode",
    "OUROBOROS_TASK_REVIEW_MODE": "task_review_mode", "OUROBOROS_CONTEXT_MODE": "context_mode",
    "OUROBOROS_CONTEXT_MODE_AUTO_LOW": "context_mode", "OUROBOROS_WEBSEARCH_BACKEND": "websearch_backend",
    "OUROBOROS_STARTER_SKILLS": "starter_skills",
}


def _flag(value: Any) -> bool:
    return value if isinstance(value, bool) else str(value or "").strip().lower() in ("1", "true", "yes", "on")


def _text(value: Any) -> str:
    return str(value or "").strip()


def _object(name: str, value: Any) -> dict[str, Any]:
    if isinstance(value, str):  # Harbor hands on as text what does not parse; its content is not ours to repeat
        try:
            value = json.loads(value) if value.strip() else None
        except ValueError:
            raise ValueError(f"{name} must be a JSON object, and this is no JSON") from None
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a JSON object")
    return dict(value)


def _names(value: Any) -> list[str]:
    """A list from a JSON list or a comma-separated text, in its order."""
    if isinstance(value, str) and value.lstrip().startswith("["):
        value = json.loads(value)
    parts = value.split(",") if isinstance(value, str) else value
    return list(dict.fromkeys(name for part in parts if (name := str(part).strip())))


@dataclass
class AgentKwargs:
    """One run's kwargs over the benchmark's defaults, typed. ``README.md`` explains each to its user."""

    # The task
    workspace_dir: Any = ""  # a folder, or candidates in order; "" is the image's own working directory
    workspace_git: str = "leave"
    instruction_suffix: str | None = None  # a paragraph after the task's text; "": none; None: the benchmark's own note
    task_fields: dict[str, Any] = field(default_factory=dict)
    disabled_tools: Any = None  # None: the derived list
    dataset: str = ""
    # The clock
    install_timeout_sec: int = 900
    server_start_timeout_sec: int = 180
    task_timeout_sec: Any = None  # None: what Harbor's own record of the trial says
    deadline_safety_sec: int = 15  # between the task's own deadline and Harbor's kill
    # The measured model and its reviewers
    ouroboros_model: str = ""
    ouroboros_light_model: str = ""
    reasoning_effort: Any = None
    container_roster_sha256: str = ""
    fixed_review_delivery: str = ""
    fixed_review_slots: int = 1
    fixed_review_effort: str = ""
    openrouter_min_credit_usd: Any = None
    # The product's settings
    host_settings_path: str = ""
    host_settings_named: Any = None  # absent in a job written before this kwarg: it was built from the whole file
    server_settings: dict[str, Any] = field(default_factory=dict)
    data_dir: str = "/logs/agent/ouroboros-data"
    # A full Python process per worker lives in the task's own memory, so this stays small.
    max_workers: int = 4
    runtime_mode: str = "pro"
    safety_mode: str = "light"  # full, light or off: the paid Safety check; deterministic guards stay either way
    task_review_mode: str = "auto"
    context_mode: str = ""
    disable_agent_web: bool = True
    websearch_backend: str = ""
    starter_skills: Any = None
    allow_subagents: bool = False
    leave_server_running_for_verifier: bool = False

    @classmethod
    def names(cls) -> frozenset[str]:
        return frozenset(item.name for item in fields(cls))

    @classmethod
    def of(cls, defaults: Mapping[str, Any], given: Mapping[str, Any]) -> AgentKwargs:
        """A run's kwarg replaces the benchmark's default; the two objects merge key by key."""
        merged = {**defaults, **given}
        for name in ("server_settings", "task_fields"):
            merged[name] = {**_object(name, defaults.get(name)), **_object(name, given.get(name))}
        return cls(**merged)

    def __post_init__(self) -> None:
        folders = self.workspace_dir
        if isinstance(folders, str) and folders.lstrip().startswith("["):
            folders = json.loads(folders)
        self.workspace_dir = [str(item) for item in folders] if isinstance(folders, (list, tuple)) else [str(folders)]
        if self.workspace_git not in WORKSPACE_GIT or not self.workspace_dir:
            raise ValueError(f"workspace_git must be one of {', '.join(WORKSPACE_GIT)}, with at least one workspace_dir")
        self.task_fields = _checked_task_fields(self.task_fields)
        if self.instruction_suffix is not None:
            self.instruction_suffix = str(self.instruction_suffix)
        self.disabled_tools = None if self.disabled_tools is None else _names(self.disabled_tools)
        for name in ("install_timeout_sec", "server_start_timeout_sec", "max_workers", "fixed_review_slots",
                     "deadline_safety_sec"):
            setattr(self, name, int(getattr(self, name)))
        limit = None if self.task_timeout_sec is None else int(self.task_timeout_sec)
        self.task_timeout_sec = limit if limit and limit > 0 else None
        credit = os.environ.get("OUROBOROS_BENCH_OPENROUTER_MIN_CREDIT_USD", 5.0)
        self.openrouter_min_credit_usd = float(credit if self.openrouter_min_credit_usd is None else self.openrouter_min_credit_usd)
        for name in ("ouroboros_model", "host_settings_path", "dataset", "runtime_mode", "task_review_mode",
                     "container_roster_sha256", "fixed_review_delivery", "fixed_review_effort", "data_dir"):
            setattr(self, name, str(getattr(self, name) or ""))
        if not re.fullmatch(r"/[A-Za-z0-9._/-]+", self.data_dir):
            raise ValueError("data_dir must be an absolute path of letters, digits and ._-/")
        self.ouroboros_light_model = str(self.ouroboros_light_model or "") or self.ouroboros_model
        self.reasoning_effort = _text(self.reasoning_effort).lower() or None
        if self.reasoning_effort not in (None, *EFFORT_SCALE):
            raise ValueError(f"reasoning_effort must be one of {', '.join(EFFORT_SCALE)}")
        safety, context = _text(self.safety_mode).lower(), _text(self.context_mode).lower()
        self.safety_mode = safety if safety in ("full", "light", "off") else "light"
        self.context_mode = context if context in ("nano", "low", "max") else ""
        self.websearch_backend = _text(self.websearch_backend).lower()
        web_off = self.disable_agent_web
        self.disable_agent_web = web_off if isinstance(web_off, bool) else web_off is None or _text(web_off).lower() not in ("0", "false", "no", "off", "")
        self.allow_subagents = _flag(self.allow_subagents)
        self.leave_server_running_for_verifier = _flag(self.leave_server_running_for_verifier)
        self.host_settings_named = _flag(bool(self.host_settings_path) if self.host_settings_named is None else self.host_settings_named)
        self.server_settings = _checked_settings(self.server_settings)


def _checked_task_fields(given: Mapping[str, Any]) -> dict[str, Any]:
    """The gateway ignores a field it does not know and drops a protected record it cannot read; then the task would
    not be the one that was asked for, or a file the run declared closed would be open."""
    from ouroboros.contracts.task_contract import normalize_resource_policy
    from ouroboros.gateway.contracts import TaskCreateRequest

    fields = {name: _object(f"task_fields.{name}", value) if name in ("metadata", "allowed_resources", "resource_policy")
              else value for name, value in given.items()}
    if teardown := _text(fields.pop("service_teardown", "")).lower():  # the gateway takes any case, and so do our own readers
        if teardown not in ("stop", "keep"):
            raise ValueError("task_fields.service_teardown must be stop or keep")
        fields["service_teardown"] = teardown
    metadata, policy = fields.get("metadata", {}), fields.get("resource_policy", {})
    if own := sorted(_OWN_TASK_FIELDS & (fields.keys() | metadata.keys())):
        raise ValueError(f"task_fields may not name {', '.join(own)}: the agent sets it from its own kwargs")
    known = TaskCreateRequest.__annotations__.keys()
    if unknown := sorted(fields.keys() - known):
        raise ValueError(f"task_fields names what POST /api/tasks does not take: {', '.join(unknown)}")
    if second := sorted((metadata.keys() & known) - {"source"}):  # the gateway reads some of them there as well
        raise ValueError(f"task_fields.metadata may not name {', '.join(second)}: name it in task_fields itself")
    named, kept = policy.get("protected_artifacts"), normalize_resource_policy(policy).get("protected_artifacts") or []
    if named and (not isinstance(named, list) or len(kept) != len(named)):
        raise ValueError('task_fields.resource_policy.protected_artifacts must be a list of {"paths": ["/file", ...]} records')
    return fields


def _checked_settings(chosen: dict[str, Any]) -> dict[str, str]:
    """``server_settings`` as the environment text the container's server reads."""
    from devtools.benchmarks.harbor_agent.container_profile import CONNECTION_INPUTS, FIXED_KEYS, WITHHELD_SETTINGS
    from ouroboros.config import setting_env_text
    from ouroboros.provider_connections import connection_rows
    from ouroboros.provider_models import BUILTIN_CONNECTION, CONNECTIONS_KEY
    from ouroboros.settings_defaults import _DISK_AUTHORED_SETTINGS, ENDPOINT_AUTHORED_SETTINGS, SETTINGS_DEFAULTS

    file_only = ENDPOINT_AUTHORED_SETTINGS | set(_DISK_AUTHORED_SETTINGS)
    secrets = CONNECTION_INPUTS | WITHHELD_SETTINGS
    texts: dict[str, str] = {}
    for key, value in chosen.items():
        if key == CONNECTIONS_KEY:
            rows = connection_rows(value)
            if not rows or any(row != {"kind": row.get("kind"), "name": BUILTIN_CONNECTION, "enabled": False} for row in rows):
                raise ValueError(f"server_settings: {key} may only switch built-in providers off, as "
                                 '[{"kind": "openrouter", "name": "default", "enabled": false}]')
            value = list(rows)
        elif key in SETTING_KWARGS:
            raise ValueError(f"server_settings may not name {key}: it has a kwarg of its own, {SETTING_KWARGS[key]}")
        elif key == "MCP_SERVERS":
            if setting_env_text(key, value) not in (None, "", "[]"):
                raise ValueError("server_settings may only empty MCP_SERVERS: a task declares its own servers, and a saved "
                                 "job is no place for tokens")
        elif key in secrets or key in FIXED_KEYS or key in file_only or key not in SETTINGS_DEFAULTS:
            raise ValueError(f"server_settings may not name {key}: "
                             + ("credentials and addresses come from the environment, not from a saved job" if key in secrets else
                                "the container fixes it" if key in FIXED_KEYS else
                                "only a saved settings file can set it, and the container has none" if key in file_only else
                                "Ouroboros has no such setting"))
        text = setting_env_text(key, value)
        texts[key] = "" if text is None else text
    return texts
