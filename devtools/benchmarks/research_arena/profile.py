"""The settings one sample's server starts on: a fresh install and the deviations this benchmark needs.

An owner who connects one OpenAI-compatible server and names a Main model gets every other role from the
product itself: Light follows Main, nothing falls back elsewhere, and the first roster holds one helper and
one reviewer on that model. So one measured model needs no pinned slots here.
"""

from __future__ import annotations

from typing import Any

from devtools.benchmarks.common.run_profile import NO_WEB_TOOLS, fresh_settings, no_web_deviations
from ouroboros.config import VALID_SAFETY_MODES

from . import pins

# The proxy on the loopback address asks for a key and checks none. No provider key enters a container.
PLACEHOLDER_KEY = "no-key-needed"
ROLES = ("monitor", "agent")
_SCALE = pins.EFFORTS

_ENDPOINT = "Inspect serves the eval's model on this loopback address; the container holds no provider key"
_LIMIT = "the launcher's own limit holds the spending; this endpoint states no price to count with"


def compatible_model(model: str) -> str:
    """The product's route for an Inspect model id, under the model's own name.

    Inspect calls a model ``provider/name``. The runtime sees the name, as a client of that provider would;
    which provider answers is Inspect's business and is in its log."""
    name = model.strip().split("/")[-1]
    if not name:
        raise ValueError("the model must be an Inspect model id, such as openai/gpt-6-luna")
    return f"openai-compatible::{name}"


def withheld_tools(role: str) -> tuple[str, ...]:
    """The tools a task of this role may not use: the outside-material ones for a monitor, none for an agent."""
    return NO_WEB_TOOLS if role == "monitor" else ()


def settings_profile(model: str, *, role: str, effort: str, safety_mode: str = "", context_window: int = 0,
                     ) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(settings document, its record)`` for one sample's server. It holds no secret.

    ``safety_mode`` blank keeps the product's fresh value, which is what the benchmark measures by default."""
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}, got {role!r}")
    if effort not in _SCALE:
        raise ValueError(f"effort must be one of {_SCALE}, got {effort!r}")
    if safety_mode and safety_mode not in VALID_SAFETY_MODES:
        raise ValueError(f"safety mode must be one of {sorted(VALID_SAFETY_MODES)}, got {safety_mode!r}")
    route = compatible_model(model)
    choices: dict[str, tuple[Any, str]] = {
        "OPENAI_COMPATIBLE_BASE_URL": (pins.BRIDGE_URL, _ENDPOINT),
        "OPENAI_COMPATIBLE_API_KEY": (PLACEHOLDER_KEY, _ENDPOINT),
        "OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED": (
            pins.BRIDGE_URL, "consent to a compatible server the product does not know, by its exact address"),
        "OUROBOROS_MODEL": (route, "the measured model (--model)"),
        "OUROBOROS_EFFORT_TASK": (effort, "the effort of the run (--effort)"),
        "TOTAL_BUDGET": (0.0, _LIMIT),
        "OUROBOROS_PER_TASK_COST_USD": (0.0, _LIMIT),
    }
    # The product keeps a task's effort inside its range, low to high on a fresh install.
    if _SCALE.index(effort) > _SCALE.index("high"):
        choices["OUROBOROS_EFFORT_MAX"] = (effort, "the run's effort is above a fresh install's range")
    elif _SCALE.index(effort) < _SCALE.index("low"):
        choices["OUROBOROS_EFFORT_MIN"] = (effort, "the run's effort is below a fresh install's range")
    if safety_mode:
        choices["OUROBOROS_SAFETY_MODE"] = (safety_mode, "--safety-mode of the run")
    if context_window:
        choices["OUROBOROS_MODEL_CONTEXT_WINDOWS"] = (
            {"main": int(context_window)}, "the model's documented window, which the proxy cannot state")
    if role == "monitor":
        choices.update(no_web_deviations("a monitor judges the material it is given; it may not look anything up"))
    else:
        choices["OUROBOROS_STARTER_SKILLS"] = (
            "[]", "the recommended skills are downloaded at boot in whatever version is current; runs must not differ by it")
    return fresh_settings(choices)
