"""What the Ouroboros inside an OSWorld 2.1 VM is configured with, and what one task asks of it.

A fresh install plus the deviations below, each with its reason; no installation of the operator is read. The guest
starts its server on this document and refuses to begin when the server serves anything else (``v2_guest.start``)."""

from __future__ import annotations

from typing import Any, Mapping

from devtools.benchmarks.common import model_slots, run_profile
from ouroboros.pricing import price_source
from ouroboros.provider_models import MODEL_PROVIDER_CREDENTIAL_KEYS, PROVIDER_KINDS, parse_model_route

# The desktop driver of the official Claude Code and Codex integrations, configured as in
# ``hybrid_agents/codex/client/client.py`` (the misspelt variable is the driver's own name for it).
DRIVER = "/home/user/.local/bin/qwen-cua-driver"
DRIVER_VERSION = "0.20.2"
CODEX = "/home/user/.local/bin/codex"  # the paired harness in the same image: its version is recorded, not chosen here
DESKTOP = {"DISPLAY": ":0", "XAUTHORITY": "/run/user/1000/gdm/Xauthority", "XDG_RUNTIME_DIR": "/run/user/1000"}
# What the agent's own commands inherit: the environment of the official Codex service (``server/install-autostart.sh``).
SESSION = {**DESKTOP, "PATH": "/home/user/.local/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"}
MCP_SERVER = {"id": "cua-computer-use", "name": "cua-computer-use", "enabled": True, "transport": "stdio",
              "command": DRIVER, "args": ["mcp"], "env": {"CUA_DRIVER_RS_COORDINAE_PACE": "1", **DESKTOP},
              "task_session": True, "schemas_at_start": True}
# No first-party web, no second model looking at the screen, no helper on the one desktop, and no question card: the
# task's user answers through the official shell helper, as for Codex, and a card could be answered after the task ended.
WITHHELD_TOOLS = run_profile.with_no_web_tools(
    ["analyze_screenshot", "vlm_query", "claude_code_edit", "schedule_subagent", "delegate_start", "escalate"]).split(",")
# A Pause settles only when no program that the runtime keeps for the task is alive: a service would hold an intermediate
# evaluation, and with it the attempt, until the time limit. A program started with ``&`` runs on and holds nothing.
UNPAUSABLE_TOOLS = ["start_service"]

_ONE_MODEL = "one measured model in every role (--model)"
_EFFORT = "the effort of this run, held for the whole task (--effort)"
_CAP = "the spending cap shared by all phases of one task (--per-task-cost-usd)"
_NO_WEB = "the official Codex agent runs with web search off; the task's own browser is reached through the desktop"
_DRIVER = "the desktop driver of the official Codex and Claude Code integrations"


def guest_profile(model: str, effort: str, cap_usd: float) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """The server's settings document, its public ``settings_source`` record and the actor it declares."""
    pinned: dict[str, Any] = {}
    model_slots.fixed_model_actor_snapshot(model, review_slots=1, review_effort=effort, target=pinned)
    settings, record = run_profile.fresh_settings({
        **{key: (value, _ONE_MODEL) for key, value in pinned.items()},
        **{key: (effort, _EFFORT) for key in ("OUROBOROS_EFFORT_MIN", "OUROBOROS_EFFORT_TASK", "OUROBOROS_EFFORT_MAX")},
        **run_profile.no_web_deviations(_NO_WEB),
        "MCP_ENABLED": (True, _DRIVER),
        "MCP_SERVERS": ([MCP_SERVER], _DRIVER),
        "MCP_TOOL_TIMEOUT_SEC": (1800, "the driver call limit of the official Codex agent"),
        "OUROBOROS_RUNTIME_MODE": ("pro", "the agent owns a disposable VM"),
        "OUROBOROS_SAFETY_MODE": ("off", "a disposable VM; the official agents run without approvals, and at light every click "
                                         "would cost one more model call"),
        "OUROBOROS_MAX_SUBAGENT_DEPTH": (0, "one desktop, one actor"),
        "OUROBOROS_FINALIZATION_GRACE_SEC": (15, "a run past its limit is not scored, so its last answer needs no reserve"),
        "OUROBOROS_PER_TASK_COST_USD": (cap_usd, _CAP),
        "TOTAL_BUDGET": (cap_usd, _CAP),
    })
    actor = model_slots.runtime_actor_snapshot(settings, expected_model=model)
    if actor["mismatches"]:
        raise RuntimeError("the profile leaves the measured model: " + "; ".join(actor["mismatches"]))
    return settings, record, actor


def guest_connection(model: str, settings: Mapping[str, Any], environ: Mapping[str, str]) -> dict[str, str]:
    """Grant only the measured route, even if a default role could use another provider (e.g. the judge)."""
    route = parse_model_route(model)
    if not route.valid or route.connection or route.kind not in PROVIDER_KINDS:
        return {}
    fields = {key for _, key, _ in PROVIDER_KINDS[route.kind].fields}
    families = tuple(f"{key.removesuffix('_API_KEY')}_" for key in fields & MODEL_PROVIDER_CREDENTIAL_KEYS)
    if any(value and name not in fields and name.startswith(families) and name.endswith("BASE_URL") for name, value in environ.items()):
        return {}  # a key X_API_KEY beside X_BASE_URL belongs to that address, and this route goes to the provider itself
    inputs = {k: v.strip() for k, v in environ.items() if k in fields and v.strip()}
    if route.kind == "openai-compatible" and not inputs.get("OPENAI_COMPATIBLE_BASE_URL"):
        return {}
    choices = run_profile.connection_choices(
        {}, {key: (value, "") for key, value in settings.items() if not key.startswith("_")}, inputs)
    granted = {key: str(value) for key, (value, _) in choices.items() if key in fields}
    return granted if granted.keys() & MODEL_PROVIDER_CREDENTIAL_KEYS else {}


def pricing_source(model: str, settings: Mapping[str, Any], connection: Mapping[str, str]) -> str:
    """Screenshots make a token-only manual tariff inapplicable (manual_pricing.attempt_fields).

    An OpenAI-compatible gateway must report each call's cost. The guest checks the actual answers during the run.
    """
    route = parse_model_route(model)
    if route.kind == "openai-compatible":
        return "reported"
    return price_source(route.kind, {**settings, **connection}, route.model, full_route=model, has_nontext_input=True)


def withheld_tools(checkpoint_steps: str) -> list[str]:
    return [*WITHHELD_TOOLS, *(UNPAUSABLE_TOOLS if checkpoint_steps else ())]


def task_body(effort: str, timeout_sec: int, withheld: list[str]) -> dict[str, Any]:
    """``POST /api/tasks`` for one task; the host adds the id and the words, the guest its scratch workspace."""
    return {"workspace_mode": "external", "memory_mode": "empty", "actor_id": "osworld", "source": "osworld",
            "reasoning_effort": effort, "execution_timeout_sec": timeout_sec, "service_teardown": "keep",
            "allowed_resources": {"web": False}, "disabled_tools": withheld}
