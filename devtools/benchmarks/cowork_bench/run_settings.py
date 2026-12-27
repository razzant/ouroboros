"""The choices applied to each fresh CoWork task container and their provenance."""
from __future__ import annotations

import argparse
import pathlib
from typing import Any

from devtools.benchmarks.common.model_slots import pin_single_model, runtime_actor_snapshot
from devtools.benchmarks.common.run_profile import fresh_settings, no_web_deviations, profile_choices, shipped_template

SETTINGS_TEMPLATE = pathlib.Path(__file__).with_name("settings_base.json")


def setting_choices(template: dict[str, Any], args: argparse.Namespace) -> dict[str, tuple[Any, str]]:
    """``{setting: (value, why)}``: everything this run changes in a fresh install, credentials excluded."""
    named, _withheld = profile_choices(template, "chosen in the settings template",
                                       trusted_reasons=shipped_template(SETTINGS_TEMPLATE, template))
    pinned = {key: value for key, (value, _why) in named.items()}
    delivery = getattr(args, "review_delivery", "")
    pin_single_model(args.model, review_slots=args.review_slots, review_effort=args.review_effort,
                     review_delivery=delivery, target=pinned)
    named = {key: (value, named[key][1] if key in named and named[key][0] == value
                   else "one measured model in every role (--model)") for key, value in pinned.items()}
    if delivery:
        named["OUROBOROS_SUBAGENTS"] = (pinned["OUROBOROS_SUBAGENTS"], f"--review-delivery {delivery} of this run")
    flags = {
        "--effort": ("OUROBOROS_EFFORT_TASK", args.effort),
        "--task-review-mode": ("OUROBOROS_TASK_REVIEW_MODE", args.task_review_mode),
        "--review-max-cycles": ("OUROBOROS_REVIEW_MAX_CYCLES", str(args.review_max_cycles)),
        "--safety-mode": ("OUROBOROS_SAFETY_MODE", args.safety_mode),
        "--runtime-mode": ("OUROBOROS_RUNTIME_MODE", args.runtime_mode),
        "--max-steps": ("OUROBOROS_MAX_ROUNDS", int(args.max_steps)),
        "--max-workers": ("OUROBOROS_MAX_WORKERS", int(args.max_workers)),
        "--subagents": ("OUROBOROS_MAX_SUBAGENT_DEPTH", int(args.subagent_depth) if args.subagents else 0),
        "--per-task-cost-usd": ("OUROBOROS_PER_TASK_COST_USD", float(args.per_task_cost_usd)),
        "--mcp-tool-timeout": ("MCP_TOOL_TIMEOUT_SEC", int(args.mcp_tool_timeout)),
        **({"--or-provider": ("OUROBOROS_OR_PROVIDER", args.or_provider)} if args.or_provider else {}),
    }
    return {
        **named,
        **{key: (value, f"{flag} of this run") for flag, (key, value) in flags.items()},
        "TOTAL_BUDGET": (float(args.per_task_cost_usd), "one container serves one task (--per-task-cost-usd)"),
        "OUROBOROS_POST_TASK_EVOLUTION": ("false", "a task container is thrown away after its task"),
        **no_web_deviations("the benchmark's answers are public, so the agent works without the web"),
        "MCP_ENABLED": (True, "the task's own tools are MCP servers"),
    }


def compile_profile(template: dict[str, Any], args: argparse.Namespace) -> tuple[dict, dict, dict]:
    """Read the actor and settings provenance from the very document the container receives."""
    settings, record = fresh_settings(setting_choices(template, args))
    actor = runtime_actor_snapshot(settings, expected_model=args.model,
                                   review_delivery=getattr(args, "review_delivery", ""))
    if actor["mismatches"]:
        raise RuntimeError("the run's settings leave the measured model: " + "; ".join(actor["mismatches"]))
    return settings, actor, record
