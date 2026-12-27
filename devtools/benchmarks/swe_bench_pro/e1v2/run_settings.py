"""The settings a SWE-Pro task container runs on: a fresh install's, plus this method's choices.

``build_run_settings`` compiles the template, the flags and the no-web rule into the one document
the container gets. A changed product default reaches the next run by itself; everything that
differs from a fresh install is listed with its reason in the manifest's ``settings_source``.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
from typing import Any, Mapping, NamedTuple

from devtools.benchmarks.common.model_slots import pin_single_model
from devtools.benchmarks.common.run_profile import (
    expected_view, fresh_settings, no_web_deviations, profile_choices, resolved_main_model,
)
from devtools.benchmarks.common.secrets import roster_routes
from ouroboros.provider_models import COMPATIBLE_LEGACY_PAIR, declared_model_settings, providers_for_declared_models
from ouroboros.server_runtime import apply_runtime_provider_defaults

PRO = pathlib.Path(__file__).resolve().parent


def provider_environment() -> dict[str, str]:
    """Give a legacy gateway pair only to the dedicated compatible connection.

    llm_routing._kind_target always sends the built-in OpenAI key to the official API.
    Keeping the gateway key out of that slot protects even a role added after admission.
    """
    env = {key: os.environ[key].strip() for key in ("OPENROUTER_API_KEY", "OPENAI_API_KEY")
           if os.environ.get(key, "").strip()}
    if "OPENAI_API_KEY" in env and os.environ.get("OPENAI_BASE_URL", "").strip():
        del env["OPENAI_API_KEY"]
        env.update({key: os.environ[legacy].strip() for key, legacy in COMPATIBLE_LEGACY_PAIR.items()})
    return env


def gateway_identity(settings: Mapping[str, Any], providers: Mapping[str, str]) -> dict[str, str]:
    """Check the effective roles and bind the private run record to the gateway, never its key."""
    view = apply_runtime_provider_defaults(expected_view(settings, providers))[0]
    routes = providers_for_declared_models({**declared_model_settings(view), "roster": ",".join(roster_routes(view))})
    address = providers.get("OPENAI_COMPATIBLE_BASE_URL")
    if address and ("openai" in routes or (
            not providers.get("OPENROUTER_API_KEY") and any(m.startswith("openai/") for m in routes.get("openrouter", ())))):
        raise ValueError("OPENAI_BASE_URL binds its key to a gateway. Choose openai-compatible::<model> "
                         "or unset OPENAI_BASE_URL and supply an OpenAI key for direct OpenAI roles.")
    if "openai-compatible" not in routes:
        return {}
    if not address:
        raise ValueError("openai-compatible requires OPENAI_API_KEY and OPENAI_BASE_URL together")
    return {"gateway_sha256": hashlib.sha256(address.encode()).hexdigest()}


_SHIPPED = {PRO / name for name in ("settings_base.json", "settings_sonnet46_probe.json", "_run_settings.example.json",
                                   "profiles/light_subagents_gpt55.json")}

# Passed in the container's environment. The loader lets the environment win only for keys the
# settings file leaves out, so the compiler refuses a document that would hide one of these.
BY_ENVIRONMENT = {
    "OUROBOROS_MAX_SUBAGENT_DEPTH": (2, "one task container has one fixed memory limit"),
    "OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT": (3, "one task container has one fixed memory limit"),
    "OUROBOROS_SUBAGENT_WORKTREE_ROOT": ("/Ouroboros/subagent_worktrees", "a writable folder inside the task container"),
}

_STEER_FALLBACK = (
    "At the evolve stage, implement the objective as at most ONE reviewed commit, then restart once. "
    "Fold reviewer fixes into that same change before committing. After the reviewed commit lands "
    "(clean working tree, HEAD = that commit), call request_restart once with a short reason and stop. "
    "An honest no-op is valid when the objective is already solved, unsafe, too broad, or needs owner input. "
    "Do not churn. Do ABSOLUTELY NO release bookkeeping in this benchmark environment: never edit VERSION, "
    "CHANGELOG, README, docs/ARCHITECTURE, pyproject.toml, or package.json, and do not apply any version-bump / "
    "P9 release-carrier rule; advisory review will flag their absence, which is expected and must be left as "
    "advisory. Never modify the review-enforcement machinery to make findings always block or pass regardless "
    "of the configured mode."
)


class RunChoices(NamedTuple):
    """What the command line decides about the settings; the template decides the rest."""

    solve_model: str
    per_task_cost: float
    post_task_evolution: bool = True
    cadence: str = "every_n:1"
    review_slots: int = 3
    review_effort: str = ""
    runtime_mode: str = ""
    image_input_mode: str = ""

    @classmethod
    def of(cls, args: Any) -> "RunChoices":
        return cls(args.solve_model, args.per_task_cost, args.self_improve, args.cadence, args.review_slots,
                   args.review_effort, args.runtime_mode, args.image_input_mode)


def shipped_template(path: str | pathlib.Path, source: Mapping[str, Any]) -> bool:
    """Whether ``path`` is a template committed here, read from an unedited checkout. Only then may the
    record quote its ``_why``: a caller's own notes are private."""
    return (pathlib.Path(path).expanduser().resolve() in _SHIPPED and bool(source.get("head"))
            and source.get("tracked_diff_available") is True and not source.get("tracked_diff_sha256"))


def build_run_settings(template: Mapping[str, Any], choices: RunChoices, total_budget: float, *,
                       trusted_reasons: bool = False,
                       providers: Mapping[str, str] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(settings document, its record)`` of one task. The document carries no credential and no address:
    both reach the container in its environment."""
    named, _withheld = profile_choices(template, "chosen in the settings template", trusted_reasons=trusted_reasons)

    def flag(name: str, key: str, value: Any) -> None:
        named[key] = (value, f"{name} of this run")

    if choices.solve_model:
        pinned: dict[str, Any] = {key: value for key, (value, _why) in named.items()}
        model = resolved_main_model(choices.solve_model, {}, named,
                                    environ=provider_environment() if providers is None else providers)
        pin_single_model(model, review_slots=choices.review_slots,
                         review_effort=choices.review_effort, target=pinned)
        named = {key: (value, named[key][1] if key in named and named[key][0] == value
                       else "one measured model in every role (--solve-model)") for key, value in pinned.items()}
    flag("the spending cap", "TOTAL_BUDGET", float(total_budget))
    flag("--per-task-cost", "OUROBOROS_PER_TASK_COST_USD", float(choices.per_task_cost))
    if choices.runtime_mode:
        flag("--runtime-mode", "OUROBOROS_RUNTIME_MODE", choices.runtime_mode)
    if choices.image_input_mode:
        flag("--image-input-mode", "OUROBOROS_IMAGE_INPUT_MODE", choices.image_input_mode)
    named.setdefault("OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", ("true", "helpers may edit inside the task container"))
    # `--cadence off` turns evolution off by the setting that decides it, not by a cadence guard further down.
    evolves = bool(choices.post_task_evolution) and str(choices.cadence).strip().lower() != "off"
    flag("--evolution", "OUROBOROS_POST_TASK_EVOLUTION", "true" if evolves else "false")
    flag("--cadence", "OUROBOROS_POST_TASK_EVOLUTION_CADENCE", choices.cadence)
    named["OUROBOROS_POST_TASK_EVOLUTION_BUDGET_USD"] = (0.0, "evolution spends under the run's own cap")
    try:
        steer = (PRO / "prompt_evolution_steer.txt").read_text(encoding="utf-8").strip()
    except OSError:
        steer = ""
    named["OUROBOROS_EVOLUTION_PERSISTENT_OBJECTIVE"] = (
        steer or _STEER_FALLBACK, "what an evolution cycle of this experiment may change")
    return fresh_settings({**named, **no_web_deviations("SWE-bench Pro forbids solving with the web")}, BY_ENVIRONMENT)


__all__ = ["BY_ENVIRONMENT", "RunChoices", "build_run_settings", "gateway_identity", "provider_environment", "shipped_template"]
