#!/usr/bin/env python3
"""Generate GAIA predictions with the reviewed Ouroboros CLI adapter.

The adapter intentionally keeps scoring official: it prepares a run root,
records exact settings/argv, and uses an inspect-evals solver wrapper that reads
Ouroboros's structured ``final_answer`` via ``--result-json-out``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import socket
import subprocess
import sys
from typing import Any, Mapping

if __package__ in {None, ""}:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from devtools.benchmarks.common.launch_folder import claim_launch_folder
from devtools.benchmarks.common.manifests import (
    ACTIVE_MODEL_SLOT_KEYS, admit_benchmark_run, finalize_run_manifest, model_slot_snapshot,
    provider_credential_disclosure, write_json,
)
from devtools.benchmarks.common.model_slots import (
    configured_subagents_snapshot, declared_review_delivery, single_model_subagents_setting,
)
from devtools.benchmarks.common.run_profile import (
    bind_connection_inputs, fresh_settings, no_web_deviations, profile_choices, resolved_main_model,
    with_no_web_tools, write_private_settings,
)
from devtools.benchmarks.common.run_roots import assert_outside_repo, run_root, timestamp_run_id
from devtools.benchmarks.common.secrets import (
    LEGACY_OPENAI_KEYS, STRIP_ONLY_PROVIDER_KEYS, STRIP_ONLY_PROVIDER_KINDS, _same_launch_address,
    flat_credential_keys, legacy_openai_grant_keys, omit_strip_only_credentials,
)
from devtools.benchmarks.gaia.bwrap_isolate import LAUNCH_ROOT, isolation_enabled
from devtools.benchmarks.gaia.inspect_solver.observed_run import NO_WEB_TOOLS_ENV, OBSERVATION, PLANNED_SETTINGS
from devtools.benchmarks.gaia.launch_server import ServerNotStarted, own_server
from devtools.benchmarks.gaia.score_gaia import (
    LAUNCHES, LOG_FOLDER, NO_TASK_RESULT, inspect_log_files, log_digest, official_score_value,
    selected_sample_ids,
)
from ouroboros.config import SETTINGS_DEFAULTS
from ouroboros.openrouter_attribution import openrouter_base_url
from ouroboros.provider_connections import connection_rows, find_row
from ouroboros.provider_models import (
    ALL_PROVIDER_CREDENTIAL_KEYS, BUILTIN_CONNECTION, COMPATIBLE_LEGACY_PAIR, CONNECTIONS_KEY, PROVIDER_KINDS,
    model_has_credentials_in_settings, parse_model_route,
)
from ouroboros.utils import truncate_review_artifact

REPO = pathlib.Path(__file__).resolve().parents[3]
HERE = pathlib.Path(__file__).resolve().parent
_GAIA_PINNED_MODEL_KEYS = {
    "OUROBOROS_MODEL",
    "OUROBOROS_MODEL_LIGHT",
    "OUROBOROS_MODEL_VISION",
    "OUROBOROS_MODEL_CONSCIOUSNESS",
    "OUROBOROS_MODEL_FALLBACKS",
}
# The task-review panel rides the roster (OUROBOROS_SUBAGENTS): three seats on the
# solve model by default, or the explicit ``--review-models`` panel.
_GAIA_DEFAULT_REVIEW_SEATS = 3
_INPUT_KEYS = ALL_PROVIDER_CREDENTIAL_KEYS | {"OPENROUTER_BASE_URL"}
_PROVIDER_ENV_KEYS = _INPUT_KEYS | {"GITHUB_TOKEN"}
# The flat settings of each built-in connection. OpenAI's own key and the older compatible address are
# one connection: that key belongs to that address whenever one is named.
_CONNECTIONS = tuple(
    {flat for _field, flat, _secret in spec.fields} | (LEGACY_OPENAI_KEYS if kind == "openai" else set())
    for kind, spec in PROVIDER_KINDS.items())
_SECRETS = {flat for spec in PROVIDER_KINDS.values() for _field, flat, secret in spec.fields if secret}
# Where a key is good: a key read without the one its own source meant can reach another service.
_PLACES = {flat for spec in PROVIDER_KINDS.values() for field, flat, _secret in spec.fields
           if field in {"base_url", "region", "plan", "scope"}} | {"OPENAI_BASE_URL"}
# What says neither whose connection it is nor where it leads (certificate checks, the API surface).
_OPTIONS = set().union(*_CONNECTIONS) - _SECRETS - _PLACES - {"GIGACHAT_USER"}


_ROUTE_HELP = "Use provider/model for OpenRouter (openai/gpt-4o) or provider::model for direct access (openai::gpt-4o)."
_ROUTER_CONFLICT = ("OPENROUTER_BASE_URL only sets a probe address. Remove the conflicting address and supply "
                    "an OPENROUTER_API_KEY for OpenRouter in --settings, the environment or the saved settings.")


def _free_port() -> int:
    """An OS-assigned free TCP port (bind :0 then release). Lets a dedicated bench server
    coexist with a running desktop app instead of colliding on the default ports."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _resolve_provider_keys(needed: frozenset[str]) -> dict[str, Any]:
    """Consult saved built-in switches before model migration, without importing named rows."""
    if not needed:
        return {}
    try:
        saved = json.loads((REPO.parent / "data" / "settings.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(saved, dict):
        return {}
    allowed = needed & flat_credential_keys((), True, saved)
    # Even when the gateway is disabled or superseded, its address still binds a
    # copy of OPENAI_API_KEY supplied alone in the environment or --settings.
    allowed |= needed & {"OPENAI_BASE_URL"}
    return {k: saved[k] for k in allowed | {"OPENROUTER_BASE_URL"} if k in saved}


def _bound_connections(template: Mapping[str, Any], models: tuple[str, ...], backend: str) -> tuple[dict[str, Any], set[str]]:
    """Bind all three sources before a role can filter away the address that goes with a key."""
    # Named rows stand alone. Any built-in role (including a slash id subject to migration)
    # needs the full picture, even when its key appears in the template.
    flat = _planned_credential_keys(*_connection_routes(template, models, backend))
    keys = _INPUT_KEYS if flat else frozenset()
    saved = _resolve_provider_keys(ALL_PROVIDER_CREDENTIAL_KEYS if flat else frozenset())
    sources = [{k: str(source[k]).strip() for k in keys if source.get(k) is not None and str(source[k]).strip()}
               for source in (template, os.environ, saved)]
    # Without a key to check, a saved legacy address has no role in this launch.
    if not any("OPENAI_API_KEY" in source for source in sources):
        sources[-1].pop("OPENAI_BASE_URL", None)
    # A saved form used as a template spells out default addresses even for providers it never chose.
    declared = sources[0]
    for group in _CONNECTIONS:
        bindings = (group - _OPTIONS) & declared.keys()
        if all(declared[k] == str(SETTINGS_DEFAULTS.get(k, "")) for k in bindings):
            for key in bindings:
                del declared[key]
    picked = bind_connection_inputs(*sources, keys=keys, quiet_keys=keys)
    out = {key: value for key, (value, _source) in picked.items()}
    # A probe address cannot change the product's actual OpenRouter transport.
    probe = out.pop("OPENROUTER_BASE_URL", "")
    if probe and not _same_launch_address(probe, openrouter_base_url()):
        out.pop("OPENROUTER_API_KEY", None)
    if template.get(CONNECTIONS_KEY):
        out[CONNECTIONS_KEY] = template[CONNECTIONS_KEY]  # named rows stay whole
    omit_strip_only_credentials(out)
    # The template can also turn off a built-in supplied by another source.
    allowed = flat_credential_keys((), True, out)
    for key in (out.keys() & _SECRETS) - allowed:
        del out[key]
    unused = {k for source in sources for k in source.keys() & _SECRETS} - out.keys()
    return out, unused


def _credential_keys_for_model(model: str) -> set[str]:
    """The flat settings planned for a model. A keyless lane keeps the historical OpenRouter fallback."""
    from ouroboros.provider_models import PROVIDER_CREDENTIAL_GROUPS

    route = parse_model_route(str(model or "").strip())  # tolerate "a, b"-split entries with leading spaces
    if route.connection or not route.valid or route.kind in STRIP_ONLY_PROVIDER_KINDS:
        return set()  # no benchmark grant; do not treat it as an implicit OpenRouter route
    if route.kind == "openai":
        return {"OPENAI_API_KEY"}
    return set(PROVIDER_CREDENTIAL_GROUPS.get(route.kind) or ()) or {"OPENROUTER_API_KEY"}


_WEBSEARCH_BACKEND_KEYS: dict[str, tuple[str, ...]] = {
    # An official search leg may use the key only if it is not bound to a compatible endpoint.
    "openai": ("OPENAI_API_KEY",),
    "openrouter": ("OPENROUTER_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "deepseek": ("DEEPSEEK_API_KEY",),
    # 'auto' may try the OpenAI-first cascade; keep all three so it can reach any leg.
    "auto": ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY"),
    "ddgs": (),  # pure retrieval, no provider key
}


def _planned_credential_keys(models: tuple[str, ...], websearch_backend: str) -> set[str]:
    """Include separately pinned solve, vision, review and search routes."""
    keys = {key for model in models if model.strip() for key in _credential_keys_for_model(model)}
    return keys | set(_WEBSEARCH_BACKEND_KEYS.get(websearch_backend.strip().lower(), ()))


def _gaia_legacy_grant(settings, models: tuple[str, ...], backend: str) -> frozenset[str]:
    kinds = {route.kind for route in map(parse_model_route, filter(str.strip, models)) if not route.connection}
    return legacy_openai_grant_keys(settings, official="openai" in kinds or backend.strip().lower() in {"auto", "openai"},
                                   compatible="openai-compatible" in kinds)


def _connection_routes(template: Mapping[str, Any], models: tuple[str, ...], backend: str) -> tuple[tuple[str, ...], str]:
    models = (*models, *(str(template.get(key) or "") for key in (
        "OUROBOROS_MODEL_SAFETY", "OUROBOROS_MODEL_SAFETY_RECHECK")))
    if backend and (str(template.get("OUROBOROS_WEBSEARCH_MODEL") or "").strip() or backend.strip().lower() != "auto"):
        # A search Model may itself select a named key. Let the product resolve its legs,
        # including a separate built-in leg on Auto, before granting any flat settings.
        from ouroboros.search_routes import SEARCH_BACKENDS, resolve_web_search_route

        if backend.strip().lower() in {"auto", *SEARCH_BACKENDS}:
            search = resolve_web_search_route(backend=backend, settings=template)
            models = (*models, *(leg["source"] + "::search" for leg in search["legs"] + search["unavailable"]
                                 if not leg.get("connection") and leg["source"] != "ddgs"))
            backend = ""
    return models, backend


def _connection(template: Mapping[str, Any], models: tuple[str, ...], backend: str,
                *, available: dict[str, Any] | None = None) -> dict[str, Any]:
    """Grant the launch only the bound inputs its models and search can use."""
    if available is None:
        available, _ = _bound_connections(template, models, backend)
    models, backend = _connection_routes(template, models, backend)
    planned = _planned_credential_keys(models, backend)
    chosen = {key for connection in _CONNECTIONS if connection & planned for key in connection & _OPTIONS}
    planned = (planned - LEGACY_OPENAI_KEYS) | _gaia_legacy_grant(available, models, backend)
    held = {k: available[k] for k in (planned | chosen | {CONNECTIONS_KEY}) & available.keys()}
    if all(held.get(key) for key in LEGACY_OPENAI_KEYS):
        # The product's compatible lane reads this pair, but its official lane reads
        # the very same key and always sends to api.openai.com (llm_routing._kind_target).
        # Keep even an ad hoc direct call from using the gateway credential.
        rows = connection_rows(held.get(CONNECTIONS_KEY))
        if find_row(rows, "openai", BUILTIN_CONNECTION):
            # Preserve an explicit switch. Only the compatible lane reads the dedicated fields.
            held.update({key: held.pop(old) for key, old in COMPATIBLE_LEGACY_PAIR.items()})
        else:
            held[CONNECTIONS_KEY] = [*rows, {"kind": "openai", "name": BUILTIN_CONNECTION, "enabled": False}]
    return held


def _served_model(template: Mapping[str, Any], typed: str, others: tuple[str, ...], backend: str,
                  available: dict[str, Any] | None = None) -> str:
    """``--solve-model`` by the name its server will serve: the product respells it for a server that holds one
    provider's key alone. First over every connection at hand, then over the ones this launch hands on."""
    if available is None:
        available, _ = _bound_connections(template, (typed, *others), backend)
    choices, _withheld = profile_choices(template, "chosen in the settings template")
    name = typed
    if "::" not in typed and "/" in typed:
        name = resolved_main_model(typed, available, choices, environ={})
    held = _connection(template, (name, *others), backend, available=available)
    return resolved_main_model(name, held, choices, environ={})


def _connection_refusal(template: Mapping[str, Any], models: tuple[str, ...], backend: str, *,
                        bound: tuple[dict[str, Any], set[str]] | None = None) -> str:
    """Why a model of this launch has no whole connection although a part of one was named; empty when none lacks it."""
    available, unused = bound or _bound_connections(template, models, backend)
    held = _connection(template, models, backend, available=available)
    # Check the same built-ins we granted, including Safety, its second check and pinned search.
    # Unpinned Auto already skips an unavailable OpenAI leg (search_routes).
    routes, _ = _connection_routes(template, models, backend)
    for index, model in enumerate(map(str.strip, routes)):
        if not model:
            continue
        route = parse_model_route(model)
        if route.kind not in PROVIDER_KINDS or route.connection or route.kind in STRIP_ONLY_PROVIDER_KINDS:
            continue
        if route.kind == "openai" and available.get("OPENAI_BASE_URL"):
            return (f"{model}: OPENAI_BASE_URL names a gateway. Use openai-compatible::<model> for that gateway "
                    "or supply OpenAI's own OPENAI_API_KEY without the address.")
        if model_has_credentials_in_settings(model, held):
            continue
        if conflicts := unused & _credential_keys_for_model(model):
            if "OPENROUTER_API_KEY" in conflicts:
                return f"{model}: {_ROUTER_CONFLICT}"
            bindings = set().union(*(group for group in _CONNECTIONS if group & conflicts)) - _SECRETS - _OPTIONS
            return (f"{model}: conflicting connection inputs for {', '.join(sorted(conflicts))}. "
                    f"Set the credentials and their connection settings ({', '.join(sorted(bindings))}) together "
                    "in --settings, the environment or the saved settings.")
        if 0 < index < len(models) and route.kind == "openrouter" and "/" in model:
            flag = "--vision-model" if index == 1 else "--review-models"
            return f"{flag} {model} requires OPENROUTER_API_KEY. {_ROUTE_HELP}"
    return ""


def _sanitized_host_env(*models: str, websearch_backend: str = "", legacy_from_settings: bool = False) -> dict[str, str]:
    env = os.environ
    blocked = set(SETTINGS_DEFAULTS) | _PROVIDER_ENV_KEYS | STRIP_ONLY_PROVIDER_KEYS
    keep = {key: env[key] for key in env if key not in blocked and not key.startswith(("USE_LOCAL_", "OUROBOROS_"))}
    planned = _planned_credential_keys(models, websearch_backend)
    if legacy_from_settings or not planned:
        return keep  # the server's own file holds the whole connection; nothing else needs a part of it
    preserve = planned - LEGACY_OPENAI_KEYS
    preserve.update(_gaia_legacy_grant(env, models, websearch_backend))
    keep.update({key: env[key] for key in preserve if env.get(key)})
    return keep


def _gaia_subagents_setting(solve_model: str, review_models: str = "", declared: str = "") -> str:
    """The run roster: the one solve-model actor plus the task-review pool — three
    seats on the solve model, or one per ``--review-models`` entry, packet where the
    settings file's own roster (``declared``) is."""
    panel = [m.strip() for m in str(review_models or "").split(",") if m.strip()]
    return single_model_subagents_setting(
        solve_model, review_slots=_GAIA_DEFAULT_REVIEW_SEATS, review_models=panel,
        review_delivery=declared_review_delivery(declared),
    )


def _shipped_template(template: Mapping[str, Any]) -> bool:
    """Only the reviewed GAIA template can supply public reasons."""
    from devtools.benchmarks.common.run_profile import shipped_template

    return shipped_template(HERE / "settings_base.json", dict(template))


def _settings_profile(
    template: dict, solve_model: str, *,
    vision_model: str = "", review_models: str = "", review_mode: str = "required",
    runtime_mode: str = "light", websearch_backend: str = "auto", or_provider: str = "",
    total_budget: float = 0.0, task_ceiling_sec: float = 0.0, max_workers: int = 1,
    main_web_search: str = "off", main_web_search_engine: str = "auto",
    main_web_search_max_total_results: int = 10, no_web: bool = False,
) -> tuple[dict, dict]:
    """``(settings document, its record)``: a fresh install's settings plus this run's choices, no credential."""
    named, _withheld = profile_choices(template, "chosen in the settings template",
                                       trusted_reasons=_shipped_template(template))
    if no_web:
        # The settings half of `--profile web_off_baseline`: a blank starter list selects the
        # recommended skills, which are web-capable, and MCP servers bring their own doors.
        named.update(no_web_deviations())
        main_web_search = "off"  # the provider's own search is a web route like any other

    def choose(key: str, value: object, why: str) -> None:
        named[key] = (value, why)

    for key in sorted(_GAIA_PINNED_MODEL_KEYS):
        choose(key, solve_model, "one measured model in every role (--solve-model)")
    # A fixed MAIN reasoner may route vision to a SEPARATE model (e.g. sonnet main +
    # gpt-4o vision, the HAL methodology) without breaking the fixed-model claim.
    if vision_model:
        choose("OUROBOROS_MODEL_VISION", vision_model, "--vision-model of this run")
    # One exact API actor preserves fixed-model methodology even when the product's
    # install defaults would otherwise add a Light scout or a session-backed row;
    # the task-review pool rides the same roster.
    choose("OUROBOROS_SUBAGENTS", _gaia_subagents_setting(solve_model, review_models, template.get("OUROBOROS_SUBAGENTS")),
           "helpers and reviewers on the measured model, or the --review-models panel")
    choose("OUROBOROS_RUNTIME_MODE", runtime_mode, "--runtime-mode of this run")
    choose("OUROBOROS_TASK_REVIEW_MODE", review_mode, "--review-mode of this run")
    choose("OUROBOROS_MAX_WORKERS", max(1, int(max_workers or 1)), "--max-workers of this run")
    choose("OUROBOROS_POST_TASK_EVOLUTION", "false", "samples share one server and must not change it")
    choose("OUROBOROS_WEBSEARCH_BACKEND", websearch_backend, "the web profile of this run (--profile)")
    choose("OUROBOROS_MAIN_WEB_SEARCH", main_web_search, "the web profile of this run (--profile)")
    if main_web_search != "off":
        choose("OUROBOROS_MAIN_WEB_SEARCH_ENGINE", main_web_search_engine, "--main-web-search-engine of this run")
        choose("OUROBOROS_MAIN_WEB_SEARCH_MAX_TOTAL_RESULTS", int(main_web_search_max_total_results or 10),
               "--main-web-search-max-total-results of this run")
    choose("OUROBOROS_OR_PROVIDER", or_provider, "--or-provider of this run")
    choose("TOTAL_BUDGET", float(total_budget), "--total-budget; samples share one wallet, so 0 leaves it unbounded")
    # Server-side per-task ceiling: the solver's CLIENT timeout only kills the CLI; the
    # server-side task would otherwise ORPHAN and block the shared single-worker
    # queue for the next sample. A ceiling set BELOW the client timeout makes the server
    # reap its own task first, so the next sample finds a free server (no cascade).
    if task_ceiling_sec and task_ceiling_sec > 0:
        choose("OUROBOROS_TASK_ABS_CEILING_SEC", float(task_ceiling_sec),
               "the server ends a task before --sample-timeout-sec ends its client")
    return fresh_settings(named)


def _render_run_settings(
    base_settings_path: pathlib.Path, solve_model: str, run_dir: pathlib.Path, *,
    vision_model: str = "", review_models: str = "", websearch_backend: str = "auto",
    host_service_port: int = 0, template: dict | None = None, available: dict | None = None, **choices,
) -> pathlib.Path:
    """Write the server's own file: ``_settings_profile``'s document plus the connection and port it runs on."""
    template = template if template is not None else json.loads(base_settings_path.read_text(encoding="utf-8"))
    settings, _record = _settings_profile(template, solve_model, vision_model=vision_model, review_models=review_models,
                                          websearch_backend=websearch_backend, **choices)
    # Inject the REAL provider keys for every configured model + the pinned web backend.
    # Without them -> "No supported provider configured." Keys land only in the isolated,
    # gitignored run dir.
    models = (solve_model, vision_model, *(review_models or "").split(","))
    settings.update(_connection(template, models, websearch_backend, available=available))
    omit_strip_only_credentials(settings)
    # Dedicated Host-Service port: the default 8767 collides with a running desktop app and
    # crashes startup ("port 8767 busy") — auto-pick a free one for the bench server.
    if host_service_port and host_service_port > 0:
        settings["OUROBOROS_HOST_SERVICE_PORT"] = int(host_service_port)
    # Owner-only from the first byte, and never over an earlier run's file in the same folder.
    path, number = run_dir / "settings.json", 1
    while path.exists() or path.is_symlink():
        number += 1
        path = run_dir / f"settings-{number}.json"
    write_private_settings(path, settings)
    return path


def _settings_env(settings_path: pathlib.Path, solve_model: str, run_dir: pathlib.Path,
                  main_port: int = 0) -> dict[str, str]:
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    # Copy every scalar setting (web backend, OR_PROVIDER, TOTAL_BUDGET, runtime/review
    # mode) verbatim, then pin the model slots to solve_model — honoring the per-config
    # vision / review-models OVERRIDES already written into the settings file.
    env = {
        k: str(v)
        for k, v in settings.items()
        if k not in _PROVIDER_ENV_KEYS and k not in STRIP_ONLY_PROVIDER_KEYS
        and k not in {"OUROBOROS_SUBAGENTS", CONNECTIONS_KEY}
        and v not in (None, "") and not isinstance(v, (list, dict)) and not k.startswith("_")
    }
    for key in ACTIVE_MODEL_SLOT_KEYS:
        if key.startswith("OUROBOROS_EFFORT_") or key not in _GAIA_PINNED_MODEL_KEYS:
            continue
        if key == "OUROBOROS_MODEL_VISION" and settings.get(key):
            env[key] = str(settings[key])
        else:
            env[key] = solve_model
    # The roster (actor + review pool) already written into the settings file wins
    # (it honors the per-config --review-models panel) and the server reads it there, never
    # from an environment copy (config.SETTINGS_KEYS_NOT_EXPORTED_TO_ENV); else the default panel.
    if not str(settings.get("OUROBOROS_SUBAGENTS") or "").strip():
        env["OUROBOROS_SUBAGENTS"] = _gaia_subagents_setting(solve_model)
    env["OUROBOROS_SETTINGS_PATH"] = str(settings_path)
    env["OUROBOROS_DATA_DIR"] = str(run_dir / "ouroboros_data")
    # Free main port (caller passes one) so the dedicated server doesn't collide with the
    # desktop app's 8765 and parallel configs never share a port; PID fallback if unset.
    port = int(main_port) if main_port and main_port > 0 else (19000 + (os.getpid() % 1000))
    env["OUROBOROS_SERVER_PORT"] = str(port)
    env["GAIA_OUROBOROS_URL"] = f"http://127.0.0.1:{port}"
    return env


def _requested_task_ids(args: argparse.Namespace) -> list[str]:
    """The ids this run named itself (``--sample-id``), the same ones ``build_inspect_argv`` passes on.

    ``--limit`` names none: which samples that takes is Inspect's answer, so the ids are read from the
    eval's own log afterwards (``read_inspect_eval_summary``) and never made up here."""
    return [s.strip() for s in str(getattr(args, "sample_id", "") or "").split(",") if s.strip()]


def _default_shared_files_root() -> pathlib.Path | None:
    for candidate in (
        pathlib.Path.home() / "Library" / "Caches" / "inspect_evals" / "gaia_dataset" / "GAIA" / "2023" / "validation",
        pathlib.Path.home() / ".cache" / "huggingface" / "datasets",
    ):
        if candidate.exists() and candidate.is_dir():
            return candidate.resolve(strict=False)
    return None


def _admit_run(root: pathlib.Path, args: argparse.Namespace, planned_argv: list[str],
               launch: pathlib.Path | None = None) -> dict:
    """ADMISSION seam: persist the run manifest, THEN let the seed gate refuse.

    Deliberately takes no settings path and runs BEFORE ``_render_run_settings``: that
    renderer writes REAL provider keys into the run dir, so a refused run must be refused
    while the run dir still holds nothing but this manifest. The settings-derived fields are
    added afterwards by ``_augment_manifest``.

    ``launch`` is this launch's own folder: everything it writes is there, its manifest included.
    """
    home = launch or root
    return admit_benchmark_run(
        home / "run_manifest.json",
        benchmark="gaia",
        settings_authoritative_env=True,
        run_root=root,
        repo_dir=REPO,
        requested_task_ids=_requested_task_ids(args),
        # The seed gate runs HERE, before the inspect subprocess spends anything (owner Q19=B).
        # What the server then runs is checked where this launch starts it (``launch_server``).
        require_clean=not getattr(args, "allow_dirty_seed", False),
        argv=planned_argv,
        dataset="inspect_evals/gaia",
        official_command=planned_argv,
        isolated_data_root=str(home / "ouroboros_data"),
        output_paths={"inspect_logs": str(home / LOG_FOLDER), "samples": str(home / "samples")},
        harness={"solver": "inspect_solver/ouroboros_solver.py", "official_scorer": "gaia_scorer"},
        extra={
            "outcome": "started",
            # Even a dry run or a refusal owns a log selection: no log at all. Never
            # let a single file left in this directory become the new run's result.
            "inspect_eval": {"log_files": []},
            "launch": launch.relative_to(root).as_posix() if launch else "",
            "split": args.split,
            "level": args.level,
            "limit": args.limit,
            "selection": {"by": "sample_id" if _requested_task_ids(args) else "limit",
                          "dataset_ids": "unknown until Inspect has selected them"},
            "solve_model": args.solve_model,
            "profile": str(getattr(args, "profile", "") or ""),
            "answer_cache_isolation_requested": isolation_enabled(),
            "disable_tools": str(getattr(args, "disable_tools", "") or ""),
            "websearch_backend": str(getattr(args, "websearch_backend", "") or ""),
            "max_workers": int(getattr(args, "max_workers", 1) or 1),
            "sample_timeout_sec": float(getattr(args, "sample_timeout_sec", 0) or 0),
            "main_web_search": str(getattr(args, "main_web_search", "off") or "off"),
            "main_web_search_engine": str(getattr(args, "main_web_search_engine", "auto") or "auto"),
            "worker_scaffold_disclosure": (
                "strict_baseline" if int(getattr(args, "max_workers", 1) or 1) == 1
                else "worker_pool_scaffold_change"
            ),
        },
    )


def _publish_current(out: pathlib.Path, launch: pathlib.Path) -> None:
    """Keep ``<run>/run_manifest.json`` the latest launch's record, as a copy.

    The launch's own manifest is the lasting one. A manifest from before launches had folders exists
    only here, and an old log is counted by it, so it is set aside under ``launches/`` first."""
    try:
        record = json.loads((launch / "run_manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return  # admission wrote nothing to publish
    current = out / "run_manifest.json"
    if current.is_file():
        earlier = current.read_bytes()
        try:
            has_folder = bool(json.loads(earlier)["extra"]["launch"])
        except (ValueError, KeyError, TypeError):
            has_folder = False
        kept = out / LAUNCHES / f"earlier_{hashlib.sha256(earlier).hexdigest()[:12]}" / "run_manifest.json"
        if not has_folder and not kept.exists():
            kept.parent.mkdir(parents=True, exist_ok=True)
            kept.write_bytes(earlier)
    write_json(current, record)


def _augment_manifest(manifest: dict, args: argparse.Namespace, root: pathlib.Path,
                      settings_path: pathlib.Path) -> None:
    """Add the facts that exist only once the run settings have been RENDERED, i.e. after
    admission. The finalization seam persists the augmented dict on every exit path.
    """
    manifest["model_slots"] = {**model_slot_snapshot(settings_path, env_overrides=False),
                               **{k: v for k, v in _settings_env(settings_path, args.solve_model, root).items()
                                  if k in ACTIVE_MODEL_SLOT_KEYS}}
    if not getattr(args, "dry_run", False):
        manifest["provider_credentials"] = provider_credential_disclosure(settings_path)
    manifest["available_subagents"] = configured_subagents_snapshot(
        settings_path,
        env_overrides=False,
    )
    manifest.setdefault("extra", {})["image_input_mode"] = json.loads(
        settings_path.read_text(encoding="utf-8")
    ).get("OUROBOROS_IMAGE_INPUT_MODE", "")


# Inspect can exit zero even when every sample failed setup. Read its own logs for the outcome.
# Keep errors whole up to the limit; beyond it name the omission and retain the complete log path.
_INSPECT_ERROR_DISCLOSED_LIMIT = 20000


def read_inspect_eval_summary(log_paths: list[pathlib.Path]) -> dict[str, object]:
    """Summarize what the eval REALLY did, straight out of inspect's own logs.

    A sample counts as scored only when it carries a non-empty ``scores`` mapping, and that is
    what makes the honest distinction possible: a sample the official scorer marked incorrect IS
    scored (a genuine zero), while a sample that died before reaching the scorer is not (an infra
    zero). Tolerant by construction — an unreadable log is COUNTED, never swallowed, because
    "could not tell" must not read as "fine".
    """
    statuses: list[str] = []
    scored = sample_errors = unreadable = eval_errors = 0
    unattempted = unattempted_scored = without_result = answered = answered_wrong = 0
    results: dict[str, int] = {}
    selected: list[str] = []
    selection_known = bool(log_paths)
    first_error = ""
    first_error_log = ""
    for path in log_paths:
        try:
            data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = None
        if not isinstance(data, dict):
            unreadable += 1
            selection_known = False
            continue
        status = str(data.get("status") or "unknown")
        statuses.append(status)
        error = data.get("error") if isinstance(data.get("error"), dict) else None
        # inspect's terminal status is `success`; `error`/`cancelled`/`started` all mean the eval
        # did not finish, and only `error` additionally carries a message/traceback.
        if status != "success" or error is not None:
            eval_errors += 1
            if error is not None and not first_error:
                first_error = truncate_review_artifact(
                    str(error.get("message") or ""), limit=_INSPECT_ERROR_DISCLOSED_LIMIT
                )
                first_error_log = str(path)
        ids = selected_sample_ids(data)
        selection_known = selection_known and ids is not None
        selected += [name for name in ids or [] if name not in selected]
        for sample in data.get("samples") or []:
            if not isinstance(sample, dict):
                continue
            sample_scores = sample.get("scores")
            metadata = sample.get("metadata") if isinstance(sample.get("metadata"), dict) else {}
            status = metadata.get("ouroboros_result_status") or metadata.get("harness_result_status")
            unattempted += status == "not_started"
            results[str(status or "unrecorded")] = results.get(str(status or "unrecorded"), 0) + 1
            if isinstance(sample_scores, dict) and sample_scores:
                scored += 1
                unattempted_scored += status == "not_started"
                without_result += status in NO_TASK_RESULT
                if status == "read":
                    answered += 1
                    first = next(iter(sample_scores.values()))
                    answered_wrong += official_score_value(
                        first.get("value") if isinstance(first, dict) else first) is False
            if sample.get("error"):
                sample_errors += 1
    return {
        "logs": len(log_paths),
        "statuses": sorted(set(statuses)),
        "scored_samples": scored,
        # The solver sent no task for these; Inspect may still have scored their empty answers.
        "unattempted_samples": unattempted,
        "unattempted_scored": unattempted_scored,
        # Every sample by what the solver found of its task, whether or not Inspect scored it.
        "task_results": results,
        # Scored answers of samples that left no readable task result (``score_gaia.NO_TASK_RESULT``),
        # beside those that did and, of these, the wrong ones: the only genuine zeros.
        "scored_without_result": without_result,
        "scored_with_result": answered,
        "incorrect_with_result": answered_wrong,
        # The dataset ids Inspect selected, in its order; ``None`` when a log does not say.
        "selected_ids": selected if selection_known else None,
        "sample_errors": sample_errors,
        "unreadable_logs": unreadable,
        "eval_errors": eval_errors,
        "error": first_error,
        # The complete, untouched error (message AND traceback) lives here. Recorded even when
        # `error` was not truncated, because the traceback is never carried in the manifest.
        "error_log": first_error_log,
    }


def classify_inspect_outcome(summary: dict[str, object], returncode: int) -> tuple[str, int]:
    """The typed outcome AND the real exit status for an inspect eval.

    Keeps three different facts apart, because only the last of them is a result:

    ``eval_error``        the eval raised or never reached `success` — an INFRA zero: the
                          benchmark did not run, whatever the harness exit code claims.
    ``no_scored_samples`` the eval finished and scored NOTHING — also not a result.
    ``no_task_sent``      every scored answer is the empty one of a sample no task was sent for.
    ``no_task_result``    no scored sample left a readable task result: each was unsent, missing, timed
                          out or unreadable, so every scored answer is the empty one.
    ``unattempted_samples`` some samples got a task and some did not: the scores stand, the run is
                          not a complete success.
    ``completed``         samples reached the official scorer. A mean of 0.0 over attempted and
                          scored samples is a GENUINE zero and stays `completed`; collapsing it
                          into the failures above would hide real capability data.

    ``eval_status_unavailable`` is the fourth, deliberately fail-closed case: with no readable log
    there is no evidence of success to record, and unknown success is not success (the same rule
    the seed gate applies to unknown cleanliness).
    """
    code = int(returncode)
    if int(summary.get("eval_errors") or 0):
        return "eval_error", code or 1
    if code:
        return "harness_nonzero_exit", code
    if int(summary.get("unreadable_logs") or 0) or not int(summary.get("logs") or 0):
        return "eval_status_unavailable", 1
    if not int(summary.get("scored_samples") or 0):
        return "no_scored_samples", 1
    if int(summary.get("unattempted_scored") or 0) >= int(summary.get("scored_samples") or 0):
        return "no_task_sent", 1
    if int(summary.get("scored_without_result") or 0) >= int(summary.get("scored_samples") or 0):
        return "no_task_result", 1
    if int(summary.get("unattempted_samples") or 0):
        return "unattempted_samples", 1
    return "completed", 0


def _record_selection(manifest: dict, selected: list[str] | None) -> None:
    """Complete the manifest with the dataset ids Inspect's own log names; a run's own ``--sample-id`` list stays."""
    selection = manifest["extra"]["selection"]
    if selected is None:
        selection["dataset_ids"] = "unknown: no readable log names them"
        return
    selection["dataset_ids"] = selected
    if selection["by"] == "limit":
        manifest["requested_task_ids"], manifest["requested_count"] = selected, len(selected)
    else:
        selection["requested_but_not_selected"] = [i for i in manifest["requested_task_ids"] if i not in selected]


def record_inspect_logs(manifest: dict, out: pathlib.Path, launch: pathlib.Path) -> dict[str, object]:
    """What this launch's own logs say, with their names and digests; its selection goes into ``manifest``."""
    logs = inspect_log_files(launch / LOG_FOLDER)  # this launch's folder, so every log in it is its own
    names = {f"{launch.relative_to(out).as_posix()}/{LOG_FOLDER}/{log.name}": log for log in logs}
    summary = {**read_inspect_eval_summary(logs), "log_files": list(names),
               "log_sha256": {name: log_digest(log) for name, log in names.items()}}
    _record_selection(manifest, summary["selected_ids"])
    return summary


def _attempt_dirs(root: pathlib.Path) -> set[pathlib.Path]:
    return set((root / "samples").glob("*/attempt-*"))


def summarize_attempts(attempts: list[pathlib.Path]) -> dict:
    """What the servers of this eval's attempts said before their tasks, equal observations counted once.

    ``not_observed`` attempts left no reading (killed, or their inputs could not be staged)."""
    distinct: dict[str, dict] = {}
    not_observed = no_task_sent = 0
    for attempt in attempts:
        try:
            seen = json.loads((attempt / OBSERVATION).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            seen = None
        # The wrapper writes its observation before it may send: no file, no task.
        no_task_sent += bool(seen and seen.get("refuse")) or not (attempt / OBSERVATION).exists()
        if not seen or not seen.get("available"):
            not_observed += 1
        if seen:
            distinct.setdefault(json.dumps(seen, sort_keys=True), {"attempts": 0, **seen})["attempts"] += 1
    return {"attempts": len(attempts), "not_observed": not_observed, "no_task_sent": no_task_sent,
            "observations": list(distinct.values())}


def build_inspect_argv(args: argparse.Namespace, run_dir: pathlib.Path) -> list[str]:
    solver = HERE / "inspect_solver" / "ouroboros_solver.py"
    argv = [
        sys.executable,
        "-m",
        "inspect_ai",
        "eval",
        "inspect_evals/gaia",
        "-T",
        f"subset={getattr(args, 'subset', '') or f'2023_level{int(args.level)}'}",
        "-T",
        f"split={args.split}",
        "--solver",
        f"{solver}@ouroboros_solver",
        "--max-samples",
        str(getattr(args, "max_samples", 1)),
        "--max-sandboxes",
        str(getattr(args, "max_sandboxes", 1)),
        "--log-format",
        "json",
        "--log-dir",
        str(run_dir / LOG_FOLDER),
    ]
    sample_ids = str(getattr(args, "sample_id", "") or "").strip()
    if sample_ids:
        argv += ["--sample-id", sample_ids]
    else:
        argv += ["--limit", str(args.limit)]
    epochs = int(getattr(args, "epochs", 1) or 1)
    if epochs > 1:
        argv += ["--epochs", str(epochs)]
        reducer = str(getattr(args, "epochs_reducer", "") or "").strip()
        if reducer:
            argv += ["--epochs-reducer", reducer]
    return argv


def _no_web_profile(args: argparse.Namespace) -> bool:
    """Whether this run's method forbids the web, so both halves of the no-web profile apply."""
    return str(getattr(args, "profile", "") or "strict_ddgs") == "web_off_baseline"


def _apply_profile_defaults(args: argparse.Namespace) -> None:
    profile = str(getattr(args, "profile", "") or "strict_ddgs")
    explicit_disable = getattr(args, "disable_tools", None) is not None
    if profile == "web_off_baseline":
        # Withholding `web_search` alone left `browse_page`, `github_read`, `skill_install` and the
        # rest of the outside-material tools open, so the baseline measured a task that could still
        # look the answer up. The list is completed even when the operator named one: under this
        # profile the method forbids the web, it is not a default to be overridden by omission.
        args.disable_tools = with_no_web_tools(
            args.disable_tools if explicit_disable else "web_search,claude_code_edit")
        # Pure retrieval even when another backend was named: the search tool is withheld, and
        # `auto`/`openai`/`openrouter`/`anthropic` only grant provider search keys to this run.
        args.websearch_backend = "ddgs"
        args.main_web_search = "off"
    elif profile == "quality_openrouter_web":
        if not explicit_disable:
            args.disable_tools = "web_search,claude_code_edit"
        args.main_web_search = "openrouter"
        args.main_web_search_engine = args.main_web_search_engine or "auto"
        if not args.websearch_backend:
            # A blank is Auto on the server. The default profile uses only native search.
            args.websearch_backend = "ddgs" if "web_search" in args.disable_tools.split(",") else "auto"
    else:  # strict_ddgs
        if not explicit_disable:
            args.disable_tools = "claude_code_edit"
        if not getattr(args, "websearch_backend", ""):
            args.websearch_backend = "ddgs"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Ouroboros on GAIA via the official inspect_evals task.")
    parser.add_argument("--out-dir", default="", help="output run directory (outside repo/data)")
    parser.add_argument("--settings", default=str(HERE / "settings_base.json"))
    parser.add_argument("--solve-model", default="google/gemini-2.5-pro")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--level", type=int, default=1)
    parser.add_argument("--subset", default="", help="override subset, e.g. 2023_all (all levels); default 2023_level{level}")
    parser.add_argument("--sample-id", default="", help="comma-separated sample ids (overrides --limit). "
                        "A subset re-run fills gaps only and keeps earlier results, including wrong answers.")
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=1, help="inspect parallel samples")
    parser.add_argument("--max-sandboxes", type=int, default=1, help="inspect parallel sandboxes")
    # Per-config knobs (the 3 run configs are different invocations of these).
    parser.add_argument("--vision-model", default="", help="Separate vision model. " + _ROUTE_HELP)
    parser.add_argument("--review-models", default="", help="Comma-separated reviewers (default solve model x3). " + _ROUTE_HELP)
    parser.add_argument("--review-mode", default="required", choices=["required", "auto", "off"])
    parser.add_argument("--runtime-mode", default="light")
    parser.add_argument("--profile", default="strict_ddgs", choices=["web_off_baseline", "strict_ddgs", "quality_openrouter_web"], help="GAIA scaffold profile. strict_ddgs keeps web_search on with pure retrieval; quality_openrouter_web uses main-model OpenRouter server web.")
    parser.add_argument("--websearch-backend", default="", help="auto|ddgs|openai|openrouter|anthropic (empty = profile default; web_off_baseline always uses ddgs)")
    parser.add_argument("--main-web-search", default="off", choices=["off", "openrouter"], help="Opt-in main-loop web search server tool. `openrouter` injects openrouter:web_search into the solve-model request.")
    parser.add_argument("--main-web-search-engine", default="auto", help="OpenRouter web_search engine for --main-web-search=openrouter")
    parser.add_argument("--main-web-search-max-total-results", type=int, default=10)
    parser.add_argument("--or-provider", default="", help="''|resilience|repro|JSON")
    parser.add_argument("--total-budget", type=float, default=0.0, help="TOTAL_BUDGET (0 = unbounded)")
    parser.add_argument("--disable-tools", default=None, help="comma-separated tools to disable (default follows --profile)")
    parser.add_argument("--shared-files-root", default="", help="host dir holding GAIA /shared_files attachments (HF cache validation dir)")
    parser.add_argument("--user-files-root", default="", help="where each launch makes its own user_files folder (default: inside the launch's folder)")
    parser.add_argument("--sample-timeout-sec", type=float, default=7200.0)
    parser.add_argument("--max-workers", type=int, default=4, help="Ouroboros worker pool size inside the GAIA run (v6.55.0 default 4 — owner decision #16: the old strict 1 starved subagent decomposition; pass 1 explicitly for a strict-baseline ablation)")
    parser.add_argument("--epochs", type=int, default=1, help="pass@N best-of-N epochs (inspect)")
    parser.add_argument("--epochs-reducer", default="", help="inspect epochs reducer, e.g. pass_at_1 / mode")
    parser.add_argument("--dry-run", action="store_true", help="write manifest and planned argv without spending")
    parser.add_argument(
        "--allow-dirty-seed",
        action="store_true",
        help="record and proceed with an unclean/unidentifiable seed checkout instead of refusing",
    )
    args = parser.parse_args(argv)
    _apply_profile_defaults(args)

    out = pathlib.Path(args.out_dir).expanduser() if args.out_dir else run_root("gaia")
    out = assert_outside_repo(out, REPO)
    launch = claim_launch_folder(out / LAUNCHES / timestamp_run_id("launch"), exact=True)
    planned = build_inspect_argv(args, launch)
    try:
        # Admission precedes every settings write, so a refused launch holds only the persisted
        # refusal -- no rendered settings.json carrying live provider keys, no bound ports, no subprocess.
        manifest = _admit_run(out, args, planned, launch)
        _publish_current(out, launch)
        return _run_admitted(args, out, launch, planned, manifest)
    finally:
        _publish_current(out, launch)


def _run_admitted(args: argparse.Namespace, out: pathlib.Path, launch: pathlib.Path, planned: list[str],
                  manifest: dict) -> int:
    """One admitted launch, recorded in its own folder on every exit path."""
    with finalize_run_manifest(launch / "run_manifest.json", manifest) as final:
        try:
            base_settings_path = pathlib.Path(args.settings).expanduser().resolve(strict=False)
            template = json.loads(base_settings_path.read_text(encoding="utf-8"))
            if not isinstance(template, dict):
                raise ValueError
        except (OSError, ValueError, RuntimeError):
            reason = "--settings must name a readable UTF-8 JSON object."
            final.update({"outcome": "refused", "exit_code": 1,
                          "refusal": {"stage": "settings_template", "reason": reason, "exit_code": 1}})
            print(f"[run_gaia] {reason}", file=sys.stderr)
            return 1
        try:
            declared_review_delivery(template.get("OUROBOROS_SUBAGENTS"))
        except ValueError:
            final.update({"outcome": "refused", "exit_code": 1,
                          "refusal": {"stage": "settings_template", "reason": "invalid_subagents", "exit_code": 1}})
            print("[run_gaia] invalid OUROBOROS_SUBAGENTS in the settings template", file=sys.stderr)
            return 1
        others = (args.vision_model, *(args.review_models or "").split(","))
        # One name from here on, in every role, the plan and the task's receipt; the typed one stays beside it.
        available, unused = _bound_connections(template, (args.solve_model, *others), args.websearch_backend)
        args.solve_model = _served_model(template, args.solve_model, others, args.websearch_backend, available)
        manifest["extra"]["solve_model_served_as"] = args.solve_model
        if args.main_web_search == "openrouter":
            route_refusal, route = "", parse_model_route(args.solve_model)
            if route.kind != "openrouter" or "::" in route.model:
                route_refusal = (
                    "--main-web-search=openrouter requires an OpenRouter-routed tool-calling solve model "
                    "(provider/model, not provider::model). Use --profile strict_ddgs or "
                    "--main-web-search=off if this route cannot use OpenRouter server tools."
                )
            elif not route.connection and not available.get("OPENROUTER_API_KEY"):
                route_refusal = _ROUTER_CONFLICT if "OPENROUTER_API_KEY" in unused else (
                    "--main-web-search=openrouter requires OPENROUTER_API_KEY for the solve-model route; "
                    "the adapter assumes OpenRouter server-tool support for routed tool-calling models."
                )
            if route_refusal:
                # A config refusal is a REFUSAL, not a crash: name it in the record.
                final.update({"outcome": "refused", "exit_code": 1,
                              "refusal": {"stage": "main_web_search_route", "exit_code": 1}})
                raise SystemExit(route_refusal)
        reason = _connection_refusal(template, (args.solve_model, *others), args.websearch_backend,
                                     bound=(available, unused))
        if reason:
            final.update({"outcome": "refused", "exit_code": 1,
                          "refusal": {"stage": "connection", "reason": reason, "exit_code": 1}})
            print(f"[run_gaia] {reason}", file=sys.stderr)
            return 1
        choices = {
            "vision_model": args.vision_model, "review_models": args.review_models, "review_mode": args.review_mode,
            "runtime_mode": args.runtime_mode, "websearch_backend": args.websearch_backend,
            "or_provider": args.or_provider, "total_budget": args.total_budget, "max_workers": args.max_workers,
            "main_web_search": args.main_web_search, "main_web_search_engine": args.main_web_search_engine,
            "main_web_search_max_total_results": args.main_web_search_max_total_results,
            # Server reaps its own task well before the solver's client timeout — the buffer
            # covers BOTH the finalization grace (~120s default) AND margin, so the server is
            # idle again before the client gives up (no orphaned task blocking the next sample).
            "task_ceiling_sec": max(60.0, float(args.sample_timeout_sec) - 240.0),
            "no_web": _no_web_profile(args),
        }
        planned_settings, manifest["settings_source"] = _settings_profile(template, args.solve_model, **choices)
        # The public settings view withholds e.g. custom provider preferences. Compare the
        # actual profile too, without the launch's wallet or any ephemeral port.
        profile = {key: value for key, value in planned_settings.items() if key != "TOTAL_BUDGET"}
        manifest["extra"]["profile_sha256"] = hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest()
        planned_settings_path = launch / "planned_settings.json"
        write_json(planned_settings_path, planned_settings)
        if args.dry_run:
            # A dry run spends nothing and leaves nothing to clean up: no live provider key in the
            # run dir and no bound port. Every settings-derived manifest field the real run records
            # is already in the credential-free planned document, so the record loses nothing.
            _augment_manifest(manifest, args, launch, planned_settings_path)
            print(json.dumps({"run_root": str(out), "launch": str(launch), "planned_argv": planned}, indent=2))
            final["outcome"] = "dry_run"
            return 0
        # Auto-pick distinct free ports so the dedicated bench server coexists with a running
        # desktop app (no 8765 main / 8767 Host-Service collision) and parallel configs don't clash.
        main_port = _free_port()
        host_service_port = _free_port()
        settings_path = _render_run_settings(base_settings_path, args.solve_model, launch, template=template,
                                             host_service_port=host_service_port, available=available, **choices)
        settings_sha256 = log_digest(settings_path)
        _augment_manifest(manifest, args, launch, settings_path)
        _review_models = [m.strip() for m in (args.review_models or "").split(",") if m.strip()]
        env = {
            **_sanitized_host_env(args.solve_model, args.vision_model, *_review_models,
                                  websearch_backend=args.websearch_backend, legacy_from_settings=True),
            **_settings_env(settings_path, args.solve_model, launch, main_port=main_port),
            "GAIA_OUROBOROS_RUN_ROOT": str(launch),
            LAUNCH_ROOT: str(launch),
            PLANNED_SETTINGS: str(planned_settings_path),
            "GAIA_OUROBOROS_SOLVE_MODEL": args.solve_model,
            # Solver-side knobs (run_gaia strips host OUROBOROS_* env, so pass GAIA_* through).
            "GAIA_DISABLE_TOOLS": args.disable_tools,
            "GAIA_SAMPLE_TIMEOUT_SEC": str(args.sample_timeout_sec),
        }
        env.pop(NO_WEB_TOOLS_ENV, None)  # only this run's profile may set it
        if _no_web_profile(args):
            # Under a method that forbids the web, every attempt also checks the SERVED settings and
            # the server's installed skills for a web route the withheld tool list does not close.
            env[NO_WEB_TOOLS_ENV] = args.disable_tools
        shared = args.shared_files_root or env.get("GAIA_SHARED_FILES_ROOT")
        shared_files_root = pathlib.Path(shared).expanduser().resolve() if shared else _default_shared_files_root()
        if shared_files_root:
            env["GAIA_SHARED_FILES_ROOT"] = str(shared_files_root)
        # Under a named root too, a launch gets a folder of its own: an earlier one's deliverables are answers.
        scratch = (
            assert_outside_repo(pathlib.Path(args.user_files_root), REPO) / launch.name
            if args.user_files_root else launch / "user_files"
        )
        scratch.mkdir(parents=True)
        env["OUROBOROS_USER_FILES_ROOT"] = str(scratch)
        # Keep the unnamed-deliverables container INSIDE the jail too: otherwise a bare
        # write_file(root='user_files', path='answer.txt') resolves to ~/Ouroboros/
        # Deliverables (outside the scratch home) and is blocked as outside_home.
        deliverables = scratch / "Deliverables"
        deliverables.mkdir(parents=True, exist_ok=True)
        env["OUROBOROS_DELIVERABLES_ROOT"] = str(deliverables)
        manifest["own_server"] = {}
        final.checkpoint("own_server_start")
        try:
            with own_server(launch, REPO, settings_path, port=main_port, host_service_port=host_service_port,
                            user_files=scratch, shared_files=shared_files_root, record=manifest["own_server"],
                            expected_settings_sha256=settings_sha256):
                final.checkpoint("inspect_dispatch")
                code = int(subprocess.run(planned, env=env).returncode)
        except ServerNotStarted as exc:
            final.update({"outcome": "server_not_started", "exit_code": 1,
                          "refusal": {"stage": "own_server", "reason": str(exc), "exit_code": 1}})
            print(f"[run_gaia] {exc}", file=sys.stderr)
            return 1
        # THE STATUS COMES FROM THE EVAL, NOT FROM ITS EXIT CODE. `inspect eval` returns 0 for an
        # eval that raised, so `code` alone would let a dead run record `completed` (see the
        # comment above `read_inspect_eval_summary`). The raw harness code is kept alongside the verdict
        # so the two are never confused for each other in an audit.
        summary = record_inspect_logs(manifest, out, launch)
        manifest["server_observation"] = served = summarize_attempts(sorted(_attempt_dirs(launch)))
        outcome, exit_code = classify_inspect_outcome(summary, code)
        if served["attempts"] and served["no_task_sent"] == served["attempts"]:
            # Inspect scores the empty answers of refused attempts, so its log alone reads as genuine zeros.
            outcome, exit_code = "no_task_sent", exit_code or 1
        elif outcome == "completed" and (
                served["no_task_sent"] or manifest["extra"]["selection"].get("requested_but_not_selected")):
            outcome, exit_code = "unattempted_samples", 1
        final.update({"outcome": outcome, "exit_code": exit_code,
                      "harness_exit_code": code, "inspect_eval": summary})
        if outcome != "completed":
            print(f"[run_gaia] this run is not a complete result: outcome={outcome} "
                  f"harness_exit_code={code} inspect_eval={json.dumps(summary)}", file=sys.stderr)
        return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
