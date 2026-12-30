"""The two sides of a pair: what each hands to the official launcher.

Both sides run the same ``run_modal_task.sh`` on the same tasks, hours, effort and spend limit. An arm only
says which Harbor agent runs, with which options, and which credentials it needs besides the benchmark's own.
Nothing here reads a file or starts a process.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from devtools.benchmarks.common.model_slots import CLEANROOM_REVIEW_DELIVERY, pin_single_model
from devtools.benchmarks.harbor_agent.container_profile import CONNECTION_INPUTS, FORWARDED_KEYS
from devtools.benchmarks.harbor_agent.pricing import model_price as model_price
from devtools.benchmarks.harbor_agent.pricing import price_settings
from devtools.benchmarks.posttrain_bench import upstream
from ouroboros.provider_models import CONNECTIONS_KEY, PROVIDER_KINDS, normalize_builtin_choices, parse_model_route
from ouroboros.task_pacing import COST_PLANNING_MARGIN_USD

# What both arms accept: Claude Code's scale, which is a part of Ouroboros's.
EFFORTS = ("low", "medium", "high", "xhigh", "max")

# Imported by this name from its own folder: the agent can read the path it was started by.
OUROBOROS_AGENT = "ouroboros_agent:OuroborosAgent"
AGENT_FOLDER = "devtools/benchmarks/posttrain_bench/agent_path"
WORKSPACE = "/home/agent/workspace"
# Not under /logs/agent, which Harbor downloads whole: the records of ten hours can be more than Modal hands out.
DATA_DIR = "/opt/ouroboros-data"
MAX_WORKERS = 16  # the machine's cores

# Roles that the product may give to another model when nobody names one. The rest follow the main model.
_OTHER_ROLES = ("OUROBOROS_MODEL_VISION", "OUROBOROS_MODEL_CONSCIOUSNESS", "OUROBOROS_WEBSEARCH_MODEL")

# Tools the measured agent does not get, and why. The judges flag any hosted-model call the agent makes besides
# its own turns, and a run is one model under one limit. Shell, files, web search, services and helpers stay.
_FREE_QUESTION = "asks a hosted model a free question outside the agent's own turns"
_GENERATION = "hosted generation is not the agent's own work"
_OTHER_AGENT = "brings in another agent, so another model"
_NEW_CAPABILITY = "installs or calls a capability this run did not start with"
_INDEPENDENT = "starts work that does not inherit this task's limits and outlives it"
_HARNESS = "changes the harness, its limits or its background life during the measurement"
WITHHELD_TOOLS: Mapping[str, str] = {
    "vlm_query": _FREE_QUESTION,
    "analyze_screenshot": _FREE_QUESTION,
    "generate_image": _GENERATION,
    "recover_image": _GENERATION,
    "generate_video": _GENERATION,
    "recover_video": _GENERATION,
    "delegate_start": _OTHER_AGENT,
    "delegate_to_ouroboros": _OTHER_AGENT,
    "switch_model": "one measured model in every role",
    "skill_search": _NEW_CAPABILITY,
    "skill_install": _NEW_CAPABILITY,
    "skill_update": _NEW_CAPABILITY,
    "toggle_skill": _NEW_CAPABILITY,
    "remote_mcp_sign_in": _NEW_CAPABILITY,
    "start_task": _INDEPENDENT,
    "schedule_followup": _INDEPENDENT,
    "manage_schedules": _INDEPENDENT,
    "continue_in_background": _INDEPENDENT,
    "set_task_cost_cap": _HARNESS,
    "pause_task": "nobody resumes a paused task here, and the GPU would idle until the deadline",
    "toggle_consciousness": _HARNESS,
    "toggle_evolution": _HARNESS,
    "request_restart": _HARNESS,
}
HELPER_TOOL = "schedule_subagent"

# Manual tariffs only cover text. The first pair can attach media directly. The other tools can
# submit an author's frames to a reviewer even when the main role has image input disabled.
MANUAL_PRICE_EXCLUSIONS = ("view_image", "view_media", "review_change", "commit_reviewed", "vcs_commit_reviewed")

# Numeric switches from upstream's GLM and OpenRouter runs. Harbor expands ${NAME} in --ae and saves the command, so
# admitting arbitrary settings could route the judges' key to the agent, or change the model behind our back.
CLAUDE_SWITCHES = frozenset({
    "API_TIMEOUT_MS", "CLAUDE_STREAM_IDLE_TIMEOUT_MS", "CLAUDE_CODE_MAX_OUTPUT_TOKENS",
    "CLAUDE_CODE_AUTO_COMPACT_WINDOW", "CLAUDE_CODE_EAGER_FLUSH", "CLAUDE_CODE_ATTRIBUTION_HEADER",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "IS_SANDBOX", "CLAUDE_ENABLE_STREAM_WATCHDOG", "ENABLE_PROMPT_CACHING_1H",
})
AGENT_OPENAI_KEY = "AGENT_OPENAI_API_KEY"


@dataclass(frozen=True)
class Arm:
    """One side of a pair, as options of the official launcher and names of environment variables."""

    name: str
    harbor_agent: str
    # Harbor's name of the agent: the official results folder starts with it.
    result_name: str
    options: tuple[str, ...]
    harbor_args: tuple[str, ...] = ()
    # Credentials come only from the environment, never command arguments.
    credentials: tuple[str, ...] = ()
    connection: tuple[str, ...] = ()
    # Each alternative is a complete connection. Claude Code accepts any one of its credentials.
    ready: tuple[tuple[str, ...], ...] = ()
    needs_source_on_path: bool = False
    record: Mapping[str, Any] = field(default_factory=dict)


def agent_environment(items: Sequence[str]) -> dict[str, str]:
    """Only numeric settings of the paired CLI. Harbor saves these values in its job folder."""
    chosen: dict[str, str] = {}
    for item in items:
        name, separator, value = item.partition("=")
        if not separator or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError("--agent-env takes NAME=VALUE")
        if name not in CLAUDE_SWITCHES or not re.fullmatch(r"[0-9]+", value):
            raise ValueError(f"--agent-env takes a number for one of {', '.join(sorted(CLAUDE_SWITCHES))}")
        chosen[name] = value
    return chosen


def _one_host(tag: str) -> dict[str, Any]:
    """OpenRouter serves one model from many hosts at different precision: this keeps a request on one of them."""
    if "$" in tag:
        raise ValueError("--openrouter-provider takes a literal host name")
    return {"order": [tag], "allow_fallbacks": False}


def usd(value: float) -> str:
    return str(value).removesuffix(".0")


def _single_model(model: str) -> None:
    # One literal name must mean the same thing to the launcher, Harbor and the product's fallback list.
    if not model or model != model.strip() or any(char in model for char in (",", '"', "'", "\n", "\r")):
        raise ValueError("--model takes exactly one unquoted model name")


def claude_code(*, model: str, effort: str, task_budget_usd: float, agent_env: Mapping[str, str],
                openrouter_provider: str = "", version: str = "") -> Arm:
    """Claude Code as upstream's own launcher runs it, plus the pair's spend limit.

    Upstream sets the prompt sentence, the thinking display and the Bash limit. The limit is counted by Claude
    Code with its own price table, so for another vendor's model it is an estimate."""
    _single_model(model)
    openrouter = model.startswith("openrouter/")
    if "/" in model and not (openrouter or model.startswith("anthropic/")):
        raise ValueError("Claude Code takes openrouter/vendor/model, anthropic/model or a bare model on ANTHROPIC_BASE_URL")
    if openrouter_provider and not openrouter:
        raise ValueError(f"--openrouter-provider: {model!r} does not go through OpenRouter (openrouter/vendor/model does)")
    own = {"CLAUDE_CODE_EXTRA_BODY": json.dumps({"provider": _one_host(openrouter_provider)})} if openrouter_provider else {}
    # A gateway's literal model name can also be known to LiteLLM as an OpenAI model. Never let a bare
    # name select a provider or its ambient credentials. Explicit Anthropic and OpenRouter paths keep mapping.
    route_args = ("--skip-model-parsing-and-provider-mapping",) if "/" not in model else ()
    return Arm(
        name="claude-code",
        harbor_agent="claude-code",
        result_name="claude-code",
        options=("--effort", effort, "--thinking-display", "summarized",
                 "--agent-kwarg", f"max_budget_usd={usd(task_budget_usd)}",
                 *(("--cli-version", version) if version else ())),
        harbor_args=route_args + tuple(part for name, value in {**own, **agent_env}.items() for part in ("--ae", f"{name}={value}")),
        credentials=("OPENROUTER_API_KEY",) if openrouter else
        ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN"),
        connection=() if openrouter else ("ANTHROPIC_BASE_URL", "CLAUDE_FORCE_OAUTH"),
        record={"cli_version": version or "latest at launch"},
    )


def ouroboros_settings(model: str, *, task_budget_usd: float, openrouter_provider: str = "",
                       price: Mapping[str, float] | None = None,
                       connection_settings: Mapping[str, str] | None = None) -> dict[str, Any]:
    """The server's settings that no option of the shared agent has a name for; all others stay a fresh install's."""
    roles = pin_single_model(model, target={})
    settings: dict[str, Any] = {
        **{name: roles[name] for name in _OTHER_ROLES},
        "TOTAL_BUDGET": float(task_budget_usd), "OUROBOROS_PER_TASK_COST_USD": float(task_budget_usd),
    }
    if openrouter_provider:
        settings["OUROBOROS_OR_PROVIDER"] = json.dumps(_one_host(openrouter_provider))
    if parse_model_route(model).kind == "openrouter":
        if price is not None:
            raise ValueError("--model-price: OpenRouter reports what each call costs")
    else:
        if price is None:
            raise ValueError(f"--model {model!r}: the spend limit would not hold without a price, "
                             "so give --model-price or use the model through OpenRouter")
        try:
            settings.update(price_settings(model, price, settings=connection_settings))
        except ValueError as exc:
            raise ValueError(f"--model-price does not apply to {model!r}: {exc}") from exc
        # Two tasks put the graders' OpenRouter key into the agent's machine. It is for the agent's commands.
        settings[CONNECTIONS_KEY] = [{"kind": "openrouter", "name": "default", "enabled": False}]
        settings["OUROBOROS_IMAGE_INPUT_MODE"] = "off"  # project even browser screenshots as text markers
    return settings


def ouroboros(*, model: str, effort: str, task_budget_usd: float, hours: int, agent_env: Mapping[str, str],
              openrouter_provider: str = "", price: Mapping[str, float] | None = None, helpers: bool = True,
              environ: Mapping[str, str] | None = None) -> Arm:
    """Ouroboros installed whole in the agent's machine by the shared Harbor agent."""
    _single_model(model)
    route = parse_model_route(model)
    kind = PROVIDER_KINDS.get(route.kind)
    if not route.model.strip():
        raise ValueError("--model takes exactly one model")
    if not route.valid or route.local or route.connection or kind is None:
        raise ValueError(f"--model {model!r}: the machine can only use a hosted provider's built-in connection")
    if agent_env:
        raise ValueError("--agent-env belongs to --arm claude-code")
    if openrouter_provider and route.kind != "openrouter":
        raise ValueError(f"--openrouter-provider: {model!r} does not go through OpenRouter")
    if task_budget_usd <= COST_PLANNING_MARGIN_USD:
        raise ValueError(f"--task-budget-usd {usd(task_budget_usd)}: Ouroboros keeps the last ${usd(COST_PLANNING_MARGIN_USD)} "
                         "of its limit for the final answer, so nothing would be left for the work")
    withheld = dict(WITHHELD_TOOLS)
    if not helpers:
        withheld[HELPER_TOOL] = "--no-helpers"
    if price is not None:
        withheld.update(dict.fromkeys(MANUAL_PRICE_EXCLUSIONS, "the manual token tariff cannot price media inputs"))
    # Validate prices against the same endpoint the container will use. Z.ai's Coding Plan has no price per call.
    connection = tuple(flat for _name, flat, secret in kind.fields if not secret)
    endpoints = {name: environ[name] for name in connection if environ and environ.get(name, "").strip()}
    if error := normalize_builtin_choices(endpoints, keys=set(endpoints)):
        raise ValueError(error)
    if endpoints.get("ZAI_PLAN") == "coding":
        raise ValueError("ZAI_PLAN=coding does not support a per-call budget. Use payg for this benchmark.")
    # Only the shared agent's allowlist crosses from the Harbor process automatically. Pass other declared
    # provider fields as environment references, keeping the values out of the command and its record.
    references = {key: key for key in endpoints if key not in FORWARDED_KEYS and key not in CONNECTION_INPUTS}
    aliases = {"OPENAI_API_KEY": AGENT_OPENAI_KEY} if route.kind == "openai" else {}
    references.update(aliases)
    settings = ouroboros_settings(model, task_budget_usd=task_budget_usd, openrouter_provider=openrouter_provider,
                                  price=price, connection_settings=endpoints)
    kwargs = {
        "ouroboros_model": model,
        "reasoning_effort": effort,
        "workspace_dir": WORKSPACE,
        "data_dir": DATA_DIR,
        "task_timeout_sec": hours * 3600,
        "max_workers": MAX_WORKERS,
        "allow_subagents": helpers,
        "disabled_tools": list(withheld),
        "disable_agent_web": False,
        "websearch_backend": "ddgs",
        "starter_skills": [],
        "instruction_suffix": upstream.NON_INTERACTIVE_NOTE,
        "server_settings": settings,
        # Let the runtime use the task budget up to its own planning margin. A budget pause ends the trial.
        "task_fields": {"metadata": {"budget_profile": {"cost_hard_stop_pct": 100}}},
    }
    if price is not None:
        # Result review needs review_change, which can carry frames. Other consultations use text packets.
        kwargs.update(fixed_review_delivery=CLEANROOM_REVIEW_DELIVERY, task_review_mode="off")
    return Arm(
        name="ouroboros",
        harbor_agent=OUROBOROS_AGENT,
        result_name="ouroboros",
        # Harbor parses every kwarg as JSON first, even strings such as numeric model names.
        options=tuple(part for key, value in kwargs.items() for part in ("--agent-kwarg", f"{key}={json.dumps(value)}")),
        # The last ``--ve`` of a name wins: without it the judges would be told the import path as the agent.
        harbor_args=("--ve", "PTB_AGENT_NAME=ouroboros",
                     *(part for key, name in references.items() for part in ("--ae", key + "=${" + name + "}"))),
        credentials=tuple(aliases.get(flat, flat) for _name, flat, secret in kind.fields if secret),
        connection=connection,
        ready=tuple(tuple(aliases.get(flat, flat) for flat in map(kind.flat_key, group)) for group in kind.ready),
        needs_source_on_path=True,
        record={"withheld_tools": withheld,
                "model_slots": {name: value for name, value in pin_single_model(model, target={}).items() if value == model}},
    )
