"""Harness Bench Fast's fixed actor on the shared, addressed server."""

from __future__ import annotations

import os
import pathlib
from typing import Any, Mapping

from devtools.benchmarks.common import run_profile
from devtools.benchmarks.common.model_slots import pin_single_model, read_benchmark_settings, runtime_actor_snapshot
from ouroboros.configured_subagents import SUBAGENTS_SETTING

_NAMED = "named by --settings-path"


def _named_settings(path: pathlib.Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError("--settings-path names no file")
    return read_benchmark_settings(path)


def compile_profile(model: str, settings_path: pathlib.Path, *, named: bool,
                    environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """The settings document of the run's own server, where each value came from, and its fixed actor.

    A file named with ``--settings-path`` is the profile; an unnamed one belongs to some installation
    and lends only its connection. A named profile keeps its own review panel, which must run on
    ``model``: the run refuses a conflict, so neither the file nor ``--model`` is silently overruled."""
    environ = os.environ if environ is None else environ
    source = _named_settings(settings_path) if named else read_benchmark_settings(settings_path)
    choices, withheld = run_profile.profile_choices(source, _NAMED) if named else ({}, [])
    choices = {key: chosen for key, chosen in choices.items() if key != SUBAGENTS_SETTING or chosen[0] not in (None, "")}
    # Only without a saved panel does the environment's say how the generated reviewer reads its subject.
    pinned = {} if SUBAGENTS_SETTING in choices else {SUBAGENTS_SETTING: environ.get(SUBAGENTS_SETTING, "")}
    # With a single provider's own key the server respells Main and leaves the other fixed roles as
    # typed, so all of them get the one name it will use.
    model = run_profile.resolved_main_model(model, source, choices, environ)
    choices = run_profile.fixed_model_choices(model, source, choices, environ)
    pin_single_model(model, target=pinned)
    for key, value in pinned.items():
        choices.setdefault(key, (value, "one measured model in every role (--model)"))
    choices.setdefault("OUROBOROS_RUNTIME_MODE", ("pro", "the runtime mode this adapter has always asked for"))
    document, record = run_profile.fresh_settings({**choices, **run_profile.connection_choices(source, choices, environ)})
    served = {**run_profile.expected_view(document), **run_profile.expected_values(document)}
    actor = runtime_actor_snapshot(served, expected_model=model, require_delegation=False)
    if actor["mismatches"]:
        raise ValueError("settings conflict with --model; use a dedicated benchmark profile: "
                         + "; ".join(actor["mismatches"]))
    if run_profile.subscription_models(document):
        raise ValueError("a subscription model runs only on the installation that holds its accounts; "
                         "name that server with --url")
    return {"document": document, "model": model, "actor": actor,
            "settings_source": {**record, "withheld_from_profile": withheld}}
