"""What a task container's Ouroboros is configured with, and what its server says it runs.

The container is a fresh install configured by its environment alone: no settings file is handed to
it. This module keeps the three halves of that in one place: which host settings may reach the
container, the ``{setting: (value, reason)}`` record of how it differs from a fresh install, and the
reading of the server's own answer. The reading, ``main()``, runs INSIDE the container; its plan comes in
``$OUROBOROS_BENCH_OBSERVE``.
"""

from __future__ import annotations

import collections
import functools
import json
import os
import pathlib
import sys
import time
from typing import Any, Callable, Iterable, Mapping

from devtools.benchmarks.common import run_profile
from devtools.benchmarks.common.secrets import (
    STRIP_ONLY_PROVIDER_KINDS, _connection_disabled, flat_credential_keys, roster_routes,
)
from devtools.benchmarks.common.server_runner import supervisor_state_is_ready
from ouroboros.gateway.owner_authorship import in_force
from ouroboros.openrouter_attribution import openrouter_base_url
from ouroboros.provider_connections import connection_configured, connection_rows, settings_view
from ouroboros.provider_models import (
    ALL_PROVIDER_CREDENTIAL_KEYS, CONNECTIONS_KEY, MODEL_SETTING_KEYS, PROVIDER_CREDENTIAL_GROUPS, PROVIDER_KINDS, RouteParts,
    connection_id, legacy_openai_base, migrate_model_value, parse_model_route,
)
from ouroboros.secret_masking import MASKED_SECRET_SETTING_KEYS
from ouroboros.settings_defaults import SETTINGS_DEFAULTS

PLAN_ENV = "OUROBOROS_BENCH_OBSERVE"
_OBSERVE_ATTEMPTS = 3
SECRET_OPT_IN = "OUROBOROS_BENCH_ALLOW_CONTAINER_SECRETS"
SECRET_KEYS = frozenset({
    "AIMLAPI_API_KEY", "ANTHROPIC_API_KEY", "CLOUDRU_FOUNDATION_MODELS_API_KEY", "GIGACHAT_CREDENTIALS", "GIGACHAT_PASSWORD",
    "GIGACHAT_USER", "DEEPSEEK_API_KEY", "MINIMAX_API_KEY", "OPENAI_API_KEY", "OPENAI_COMPATIBLE_API_KEY",
    "OPENROUTER_API_KEY", "ZAI_API_KEY",
})
#: What no run may put into a container by name, by ``--agent-env`` or ``server_settings``: secrets that pay for no model
#: call, GigaChat's temporary token, which would run out in the middle of a job, and rows of MCP servers, which can hold
#: tokens. The task declares its own servers. Nor the address of Anthropic's web search: no container can run that search
#: (``search_routes``), and every other call with Anthropic's key goes to Anthropic whatever it says.
WITHHELD_SETTINGS = (MASKED_SECRET_SETTING_KEYS - SECRET_KEYS) | {"GIGACHAT_ACCESS_TOKEN", "MCP_SERVERS", "ANTHROPIC_BASE_URL"}

#: Where GigaChat's client signs in with its authorization key before its first call: the one address of a key that is no
#: setting of the product, and what the client takes when nobody names one.
SIGN_IN, SIGN_IN_KEY, PUBLIC_SIGN_IN = "GIGACHAT_AUTH_URL", "GIGACHAT_CREDENTIALS", "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
# How the container reaches the model: addresses and what the endpoint can take. Named in the
# record, never published with a value.
CONNECTION_KEYS = (
    "OPENROUTER_BASE_URL", "OPENAI_BASE_URL", "OPENAI_COMPATIBLE_BASE_URL", "CLOUDRU_FOUNDATION_MODELS_BASE_URL", SIGN_IN,
    "GIGACHAT_SCOPE", "GIGACHAT_BASE_URL", "GIGACHAT_VERIFY_SSL_CERTS", "GIGACHAT_PROFANITY_CHECK", "MINIMAX_REGION", "ZAI_PLAN",
    "OUROBOROS_BENCH_SEED_WINDOW_TOKENS", "OUROBOROS_BENCH_SEED_MAX_OUTPUT_TOKENS",
)
LIMIT_KEYS = ("TOTAL_BUDGET", "OUROBOROS_PER_TASK_COST_USD")
ROSTER_KEY = "OUROBOROS_SUBAGENTS"
# Everything else a launch may choose: from its environment, ``--agent-env`` or a NAMED settings file.
CHOICE_KEYS = (
    "OUROBOROS_OR_PROVIDER", "OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT", "USE_LOCAL_MAIN", "USE_LOCAL_LIGHT",
    "USE_LOCAL_FALLBACK", "USE_LOCAL_CONSCIOUSNESS", "OUROBOROS_WEBSEARCH_MODEL", "OUROBOROS_EFFORT_TASK",
    "OUROBOROS_EFFORT_MIN", "OUROBOROS_EFFORT_MAX", "OUROBOROS_RETURN_REASONING", "OUROBOROS_REVIEW_MAX_CYCLES",
    "OUROBOROS_CONTEXT_MODE", "OUROBOROS_CONTEXT_MODE_AUTO_LOW", "OUROBOROS_TOOL_TIMEOUT_SEC",
    # Options of a connection that change neither where it leads nor who pays, so ``server_settings`` may name them too.
    "OPENAI_API_SURFACE", "OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED", "OPENAI_COMPATIBLE_OLLAMA_KEEP_ALIVE",
)
FORWARDED_KEYS = (*CONNECTION_KEYS, *CHOICE_KEYS, ROSTER_KEY, *LIMIT_KEYS)

_LENT = frozenset({*CONNECTION_KEYS, *LIMIT_KEYS, ROSTER_KEY, *ALL_PROVIDER_CREDENTIAL_KEYS, SECRET_OPT_IN}) - set(CHOICE_KEYS)
CONNECTION_INPUTS = SECRET_KEYS | frozenset(CONNECTION_KEYS) | {CONNECTIONS_KEY}
FIXED_KEYS = frozenset({"OUROBOROS_SERVER_HOST", "OUROBOROS_SERVER_PORT"})  # the runner asks this address
_ONE_MODEL = "one measured model in every role"
_ADAPTER_REASONS = {
    "OUROBOROS_MODEL": _ONE_MODEL,
    "OUROBOROS_MODEL_LIGHT": "the light model this run names, the measured one by default",
    "OUROBOROS_MODEL_FALLBACKS": _ONE_MODEL,
    ROSTER_KEY: "the measured model plus the API reviewers this run configured",
    "OUROBOROS_EFFORT_TASK": "the effort this run asks for",
    "OUROBOROS_EFFORT_MIN": "the effort this run asks for, held for the whole task",
    "OUROBOROS_EFFORT_MAX": "the effort this run asks for, held for the whole task",
    "OUROBOROS_CONTEXT_MODE": "the context mode this run asks for",
    "OUROBOROS_CONTEXT_MODE_AUTO_LOW": "marks the context mode as chosen",
    "OUROBOROS_RUNTIME_MODE": "the runtime mode this adapter has always used",
    "OUROBOROS_SAFETY_MODE": "a disposable container; --safety-mode",
    "OUROBOROS_TASK_REVIEW_MODE": "--task-review-mode",
    "OUROBOROS_MAX_WORKERS": "each worker is a full process in the task's own memory",
    "OUROBOROS_FINALIZATION_GRACE_SEC": "the answer must land before Harbor's deadline",
    "OUROBOROS_MAIN_WEB_SEARCH": "no provider-side search inside the measured model's calls",
    "OUROBOROS_WEBSEARCH_BACKEND": "--websearch-backend",
    "OUROBOROS_STARTER_SKILLS": "the skills this run allows in the container",
    "MCP_ENABLED": "the run withholds the agent's web tools",
}


def lent_settings(settings: Mapping[str, Any], *, named: bool) -> dict[str, Any]:
    """The host settings a container may be built from.

    A file the launch NAMED supplies this run's choices. The installation the launcher
    merely found lends its connection, its spending limits and its reviewers; any other choice it
    holds is that installation's, and the container keeps a fresh install's value."""
    lent = {key: value for key, value in settings.items() if named or key in _LENT or key.upper() == SIGN_IN}
    lent.pop(CONNECTIONS_KEY, None)
    if rows := connection_rows(settings.get(CONNECTIONS_KEY)):
        # A built-in can be switched off by a row while its flat key remains on disk.
        disabled = flat_credential_keys((), True, lent) - flat_credential_keys((), True, settings)
        # Harbor has its own explicit opt-in list, including providers the common launcher strips.
        for kind in STRIP_ONLY_PROVIDER_KINDS:
            if _connection_disabled(kind, "", rows):
                disabled.update(PROVIDER_CREDENTIAL_GROUPS[kind])
        for key in disabled:
            lent.pop(key, None)
    return lent


def allows_container_secrets(settings: Mapping[str, Any], environ: Mapping[str, Any]) -> bool:
    value = environ.get(SECRET_OPT_IN, settings.get(SECRET_OPT_IN))
    return str(value or "").strip().lower() in {"1", "true", "yes", "allow"}


def _sign_in(source: Mapping[str, Any]) -> dict[str, Any]:
    """The places where this source lets GigaChat's client sign in, each with the value that names it. The client reads the name in
    any case, so every spelling counts."""
    return {str(value).strip().rstrip("/") or PUBLIC_SIGN_IN: value for name, value in source.items()
            if name.upper() == SIGN_IN and value is not None}


def forwarded_connection_settings(settings: Mapping[str, Any], environ: Mapping[str, Any],
                                  agent_env: Mapping[str, Any], *, report_agent_env: bool = True) -> dict[str, tuple[Any, int]]:
    """The only connection inputs Harbor can hand to a task container (no saved connection rows)."""
    keys = set(CONNECTION_KEYS) - {SIGN_IN}
    if allows_container_secrets(settings, environ):
        keys.update(SECRET_KEYS)
    quiet = () if report_agent_env else agent_env.keys()
    sources = (agent_env, environ, run_profile.file_connection_inputs(settings))
    forwarded = run_profile.bind_connection_inputs(*sources, keys=keys, quiet_keys=quiet)
    if SIGN_IN_KEY in forwarded:  # bound as the settings are: what the first source says, if the key's own source says the same
        places, default = [_sign_in(source) for source in sources], {PUBLIC_SIGN_IN: ""}
        said, first = next(((place, i) for i, place in enumerate(places) if place), (default, 0))
        if len({**said, **(places[forwarded[SIGN_IN_KEY][1]] or default)}) > 1:
            del forwarded[SIGN_IN_KEY]
            if SIGN_IN_KEY not in quiet:
                print(f"not used: {SIGN_IN_KEY}: {SIGN_IN} came from different sources or in two spellings; "
                      "name the whole connection once, in one source", file=sys.stderr)
        elif value := next(iter(said.values())):
            forwarded[SIGN_IN] = (value, first)
    base = str(forwarded.get("OPENROUTER_BASE_URL", ("", 0))[0]).strip().rstrip("/")
    if (base and base != openrouter_base_url().rstrip("/") and forwarded.pop("OPENROUTER_API_KEY", None)
            and "OPENROUTER_API_KEY" not in quiet):
        # That environment name configures our network probe, not the server's OpenRouter route.
        print("not used: OPENROUTER_API_KEY: OPENROUTER_BASE_URL differs from the container's built-in endpoint",
              file=sys.stderr)
    return forwarded


def require_container_routes(slots: Mapping[str, str], *, web: bool = True) -> None:
    """Harbor lends flat connection settings only. Check the selected roles and active API seats. A malformed connection
    is no built-in one either."""
    models = roster_routes(slots)
    for key in MODEL_SETTING_KEYS:
        if web or key != "OUROBOROS_WEBSEARCH_MODEL":
            models.extend(slots.get(key, "").split(","))
    if any(route.connection or not route.valid for route in map(parse_model_route, models)):
        raise ValueError("The agent cannot forward named connections to Harbor. Choose a built-in connection.")


def server_view(env: Mapping[str, str]) -> dict[str, Any]:
    """The settings a fresh server makes of this environment, its own proposals for unnamed models included."""
    return run_profile._resolved_settings({}, env, present=False)


def can_serve(route: RouteParts, view: Mapping[str, Any]) -> bool:
    """Whether a server with these settings has a connection of its own for this route."""
    if route.kind == "openai" and legacy_openai_base(view):
        return False  # any ``OPENAI_BASE_URL`` makes the key that endpoint's, for the launchers and the server's reading alike
    return route.valid and not route.connection and connection_configured(route, *settings_view(view), launch=False)


def served_name(name: str, env: Mapping[str, str]) -> str:
    """The name under which a container configured by ``env`` can call this model: as its server reads it, or if nothing
    serves that, the model's name at its own provider, when ``env`` has that one's key. With no OpenRouter key
    ``openai/m`` is ``openai::m``. The server says so itself for a run with one provider, and for Main, Light and
    Fallbacks alone; every other role and reviewer would keep a name for which the container has no key."""
    view = server_view({**env, "OUROBOROS_MODEL": name})
    main = str(view.get("OUROBOROS_MODEL") or name)
    spellings = (main, *(migrate_model_value(kind, main) for kind in PROVIDER_KINDS))
    return next((spelled for spelled in spellings if can_serve(parse_model_route(spelled), view)), main)


def _routes(models: Iterable[str]) -> list[RouteParts]:
    routes = [parse_model_route(model.strip()) for model in models if model.strip()]
    return list(dict.fromkeys(route for route in routes if route.valid))


@functools.cache
def container_packages() -> frozenset[str]:
    """What ``container_install.sh`` brings beside the product: the distributions of the lock, and nothing that they would ask for."""
    lock = pathlib.Path(__file__).resolve().parents[3] / "requirements-runtime.lock"
    return frozenset(line.partition("==")[0].strip().lower() for line in lock.read_text(encoding="utf-8").splitlines() if "==" in line)


def search_routes(env: Mapping[str, str]) -> list[RouteParts]:
    """The model routes that the agent's own web search has in the container, by the product's rule
    (``tools/search._available_web_search_backends``): those of the saved choice, or if nothing serves that, DDGS neither, those
    that a call naming its own model meets. What needs a package counts by the container's, not by what this host has."""
    from ouroboros.search_routes import MODELLESS_SOURCES, _SDK_PACKAGES, resolve_web_search_route

    view, legs = server_view(env), []
    for choice in ({}, {"model": ""}):
        route = resolve_web_search_route(settings=view, **choice)
        legs = [leg for leg in (*route["legs"], *route["unavailable"]) if leg.get("unavailable_reason") in (None, "package_missing")
                and _SDK_PACKAGES.get(leg["source"]) in {None, *container_packages()}]
        if legs or route["source"] in MODELLESS_SOURCES:
            break
    return _routes(f"{connection_id(leg['source'], leg.get('connection', ''))}::{leg['model']}"
                   for leg in legs if leg["source"] in PROVIDER_KINDS)


def run_routes(env: Mapping[str, str], *, web: bool = False) -> list[RouteParts]:
    """The model routes a task on ``env`` can take: Main, every model role the run names, its API rows and, with
    ``web``, the models that the agent's own web search calls."""
    view = server_view(env)
    named = [key for key in MODEL_SETTING_KEYS if key in env and key not in ("OUROBOROS_MODEL", "OUROBOROS_WEBSEARCH_MODEL")]
    models = [part for key in ("OUROBOROS_MODEL", *named) for part in str(view.get(key) or "").split(",")]
    return list(dict.fromkeys([*_routes([*models, *roster_routes(view)]), *(search_routes(env) if web else ())]))


def call_targets(env: Mapping[str, str], routes: Iterable[RouteParts]) -> list[dict[str, Any]]:
    """The runtime's own answer for each of these routes that ``env`` can serve: where it sends, and with which key."""
    from ouroboros.response_limits import dispatch_target

    view = server_view(env)
    models = [f"{route.kind}::{route.model}" for route in routes if can_serve(route, view)]
    return [target for model in models if (target := dispatch_target(model, view)).get("base_url")]


def unused_secrets(env: Mapping[str, str], *, web: bool) -> set[str]:
    """The provider credentials in ``env`` that the runtime takes for no call which this run can make, with ``web`` those of the
    agent's own web search included. A container holds the agent's commands too, so a key it has no use for, such as the one that
    pays the benchmark's judges, does not belong there. The runtime is asked by name: in a copy each credential stands for itself,
    so two with one value stay two, and a blank one is none."""
    present, taken = SECRET_KEYS & env.keys(), set()
    named = {**env, **{key: key if str(env[key]).strip() else "" for key in present}}
    for target in call_targets(named, run_routes(named, web=web)):
        # GigaChat's client signs in with a user and a password only when it has no authorization key.
        taken.update(target.get(field) for field in (("api_key",) if target.get("api_key") else ("user", "password")))
    return present - taken


def launch_models(model: str, light: str, settings: Mapping[str, Any], environ: Mapping[str, Any],
                  agent_env: Mapping[str, Any]) -> tuple[str, str]:
    """Pin the launcher and its container reviewers to the spelling the container can serve."""
    require_container_routes({"OUROBOROS_MODEL": model, "OUROBOROS_MODEL_LIGHT": light or ""})
    connection = {key: str(value) for key, (value, _) in forwarded_connection_settings(settings, environ, agent_env).items() if value is not None}
    primary = served_name(model, connection)
    return primary, served_name(light, connection) if light else primary


def settings_source(env: Mapping[str, str], origins: Mapping[str, str]) -> dict[str, Any]:
    """The publishable record of how a container started on ``env`` differs from a fresh install.

    ``origins`` gives the reason for a value the adapter took from elsewhere; its own have theirs."""
    connection = {key for key in env if key in CONNECTION_KEYS or key in ALL_PROVIDER_CREDENTIAL_KEYS} - set(CHOICE_KEYS)
    chosen = {key: (value, origins.get(key) or _ADAPTER_REASONS.get(key) or "set by this adapter")
              for key, value in env.items() if key in SETTINGS_DEFAULTS and key not in connection | FIXED_KEYS}
    _document, record = run_profile.fresh_settings(chosen)
    # The common record describes a saved file. Here nothing is saved: the environment is the whole
    # configuration, so what follows from it is read the way the container reads it.
    fresh, view = in_force({}, present=False, environ={}), in_force({}, present=False, environ=dict(env))
    for row in record["deviations"].values():
        row["set_by"] = "environment"
    return {
        **record,
        "applied_as": "container_environment",
        "implied_by_deviations": {key: run_profile.public_value(key, view.get(key)) for key in run_profile.OBSERVED_KEYS
                                  if key not in chosen and fresh.get(key) != view.get(key)},
        "carried_first_save_values": {},
        "connection_settings": sorted(connection),
    }


def review_cycles_provenance(settings: dict[str, Any], agent_env: dict[str, str] | None = None,
                             server_settings: Mapping[str, str] | None = None) -> dict[str, str]:
    """The paid review-cycle cap a trial runs under and which source decided, redacting invalid values. The sources
    stand in the order in which the container's environment takes them (``container_env``)."""
    from ouroboros.review_cycles import UNLIMITED, default_review_max_cycles, parse_review_max_cycles

    key = "OUROBOROS_REVIEW_MAX_CYCLES"
    found = [(src, v) for src, v in (("server_settings", (server_settings or {}).get(key)), ("agent_env", (agent_env or {}).get(key)),
                                     ("env", os.environ.get(key)), ("settings", settings.get(key))) if v is not None]
    source, value = found[0] if found else ("default", "")
    default = {"review_max_cycles": str(default_review_max_cycles()), "review_max_cycles_source": "default"}
    if value in (None, ""):
        return default
    try:
        parsed = parse_review_max_cycles(value)
    except (TypeError, ValueError):
        return {**default, "review_max_cycles_invalid": source}
    return {"review_max_cycles": UNLIMITED if parsed is None else str(parsed), "review_max_cycles_source": source}


def observation_plan(env: Mapping[str, str], *, url: str, data_root: str, wait_sec: int,
                     no_web: Iterable[str] | None, pid_file: str = "", task_mcp: bool = False) -> dict[str, Any]:
    """What the in-container reading holds the server to: the values ``env`` gives a fresh install."""
    return {"url": url, "data_root": data_root, "wait_sec": int(wait_sec), "pid_file": pid_file, "task_mcp": task_mcp,
            "expected": run_profile.expected_values({}, env, present=False),
            "chosen": sorted(key for key in run_profile.OBSERVED_KEYS if key in env),
            "no_web": None if no_web is None else list(no_web)}


def process_user(pid_file: str) -> dict[str, Any]:
    """Who a process really runs as, by the kernel's own record of it; empty when that cannot be read."""
    try:
        status = pathlib.Path("/proc", pathlib.Path(pid_file).read_text(encoding="utf-8").split()[0], "status")
        uid = int(next(line for line in status.read_text(encoding="utf-8").splitlines() if line.startswith("Uid:")).split()[2])
    except (OSError, ValueError, IndexError, StopIteration):
        return {}
    import pwd

    try:
        return {"uid": uid, "name": pwd.getpwuid(uid).pw_name}
    except KeyError:  # a user that the image never named
        return {"uid": uid, "name": ""}


def _supervisor_ready(url: str) -> bool:
    return supervisor_state_is_ready(run_profile._get(url, "/api/state", 5))


def wait_and_observe(plan: Mapping[str, Any], *, sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    """Wait for the container's own server, then read what it serves. Read-only and typed."""
    deadline, error = time.monotonic() + float(plan["wait_sec"]), "never answered"
    while True:
        try:
            if _supervisor_ready(plan["url"]):
                break
            error = "supervisor_not_ready"
        except Exception as exc:  # noqa: BLE001 - not up yet; its text is not ours to publish
            error = type(exc).__name__
        if time.monotonic() >= deadline:
            return {"ready": False, "error": error}
        sleep(1)
    root = pathlib.Path(plan["data_root"])
    for attempt in range(1, _OBSERVE_ATTEMPTS + 1):
        seen = run_profile.observe_server(plan["url"], expected=plan["expected"], chosen=plan["chosen"],
                                          data_root=root, no_web=plan["no_web"], skills_root=root,
                                          task_mcp=bool(plan.get("task_mcp")))
        if seen["available"] or attempt == _OBSERVE_ATTEMPTS:
            break
        sleep(1)
    return {"ready": True, "server_observation": seen, "server_user": process_user(str(plan.get("pid_file") or ""))}


def read_answer(stdout: str) -> dict[str, Any]:
    """The in-container reading's last line; empty when it left none."""
    try:
        answer = json.loads((stdout or "").strip().splitlines()[-1])
    except (IndexError, ValueError):
        return {}
    return answer if isinstance(answer, dict) else {}


def trial_metadata(result: Any) -> dict[str, Any]:
    """The agent metadata inside one parsed Harbor trial result; empty when the trial left none."""
    agent = result.get("agent_result") if isinstance(result, Mapping) else None
    meta = agent.get("metadata") if isinstance(agent, Mapping) else None
    return dict(meta) if isinstance(meta, Mapping) else {}


def trial_evidence(trials: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """What the servers of these trials ran with, from each trial's own agent metadata.

    Trials whose server answered alike share one ``servers`` row. A trial without a reading is
    counted, never filled in from the launch configuration."""
    counts: collections.Counter[str] = collections.Counter()
    receipts: collections.Counter[str] = collections.Counter()
    servers: dict[str, dict[str, Any]] = {}
    for meta in trials:
        counts["trials"] += 1
        seen = meta.get("server_observation") if isinstance(meta.get("server_observation"), Mapping) else {}
        if not seen.get("available"):
            counts["not_observed"] += 1
        else:
            counts["refused" if seen.get("refuse") else "observed"] += 1
            facts = {key: seen.get(key) for key in ("runtime_version", "running_runtime_mode", "running_context_mode",
                                                    "settings", "mismatches", "model_respelling",
                                                    "refuse", "open_web_routes", "declared_web_routes",
                                                    "different_from_fresh", "unknown") if key in seen}
            facts["settings_source"] = meta.get("settings_source")
            row = servers.setdefault(json.dumps(facts, sort_keys=True), {**facts, "trials": 0})
            row["trials"] += 1
        receipt = meta.get("task_receipt") if isinstance(meta.get("task_receipt"), Mapping) else {}
        pinned = receipt.get("used_model_is_the_pinned_one", "unknown") if receipt.get("available") else "no_task_record"
        receipts[{True: "pinned_model_answered", False: "another_model_answered"}.get(pinned, str(pinned))] += 1
    return {**{key: counts[key] for key in ("trials", "observed", "refused", "not_observed")},
            "servers": list(servers.values()), "task_receipts": dict(sorted(receipts.items()))}


def main() -> int:
    answer = wait_and_observe(json.loads(os.environ[PLAN_ENV]))
    print(json.dumps(answer, ensure_ascii=False))
    return 0 if answer["ready"] else 1
