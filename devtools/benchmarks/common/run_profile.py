"""Opt-in profile seam: a run's settings come from a fresh install, its report from the server.

``fresh_settings`` uses the product's own defaults plus the adapter's reasoned deviations.
``observe_server`` compares those with the selected server and returns only typed public
values: Settings masking keeps key prefixes, and addresses and error bodies are private.

An adapter whose server the operator or a container starts uses the same halves as commands, from
the checkout's root: ``python -m devtools.benchmarks.common.run_profile render|observe --help``.

Even a ports-only file can turn fresh Low/unlimited/Light into legacy Max/200/Full
(``settings_scales.EXISTING_DOCUMENT_DEFAULTS``). The compiler carries values a first save
would otherwise change, and persists background coverage separately as ``config.py`` does.
"""

from __future__ import annotations

import argparse
import contextlib
import http.client
import ipaddress
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import urllib.parse
from typing import Any, Iterable, Mapping, Sequence

from devtools.benchmarks.common.manifests import MODEL_ROUTE_OPTION_KEYS, write_json
from devtools.benchmarks.common.secrets import _same_launch_address, declared_settings_view, grant_provider_credentials
from ouroboros.config import flag_value
from ouroboros.context_mode_compat import normalize_context_mode_compat
from ouroboros.gateway.owner_authorship import in_force, landed_document
from ouroboros.openrouter_attribution import openrouter_base_url
from ouroboros.provider_models import (
    ALL_PROVIDER_CREDENTIAL_KEYS,
    CONNECTIONS_KEY,
    MODEL_PROVIDER_CREDENTIAL_KEYS,
    PROVIDER_KINDS,
    choice_error,
    parse_model_route,
    provider_credential_plan,
    resolve_minimax_base_url,
    resolve_zai_base_url,
)
from ouroboros.safety_config import OWN_LIFE_COVERAGE_KEY
from ouroboros.search_sources import is_skill_source
from ouroboros.server_runtime import apply_runtime_provider_defaults
from ouroboros.settings_defaults import SETTINGS_DEFAULTS
from ouroboros.tools.registry_guards import _NETWORK_BUILTIN_TOOLS

Deviations = Mapping[str, "tuple[Any, str]"]  # {setting: (value, why this run differs)}

# Tools that bring in outside material, and the ones that could install a skill which does. A shell
# command's own network access belongs to the task's container, not to tool admission: nothing here
# claims to close it. ``tests/test_benchmark_run_profile.py`` holds this list to the product's own.
NO_WEB_TOOLS = (*sorted(_NETWORK_BUILTIN_TOOLS), "skill_search", "skill_install", "skill_update", "toggle_skill",
                "start_task", "schedule_followup")
_NO_WEB_REASON = "the method forbids web access"
_PASSES = 8  # the compiler settles in two or three; more means two readers disagree

# What a supplied profile may not carry into a throwaway server that untrusted tasks can read:
# the launcher owns the address and paths, the rest belongs to the installation it came from.
_WITHHELD = frozenset({
    "OUROBOROS_SERVER_HOST", "OUROBOROS_SERVER_PORT", "OUROBOROS_HOST_SERVICE_PORT",
    "OUROBOROS_NETWORK_PASSWORD", "GITHUB_TOKEN", "GITHUB_REPO", "OUROBOROS_MODEL_ROUTING",
    "OUROBOROS_SKILLS_REPO_PATH", "OUROBOROS_FILE_BROWSER_DEFAULT", "MCP_SERVERS", "OUROBOROS_NEW_SESSIONS_COMPUTER",
    "OUROBOROS_SUBAGENT_WORKTREE_ROOT", "OUROBOROS_SUBAGENT_PROJECTS_ROOT", "OUROBOROS_DELIVERABLES_ROOT",
    "OUROBOROS_SAFETY_OWNER_RULES",
})


# A profile that declares no web access

def no_web_deviations(reason: str = _NO_WEB_REASON) -> dict[str, tuple[Any, str]]:
    """Settings half of a no-web profile. ``"[]"`` selects no starter skill; a BLANK value would
    select the recommended set, which includes web-capable ones. ``NO_WEB_TOOLS`` is the task half."""
    return {
        "OUROBOROS_STARTER_SKILLS": ("[]", reason),
        "OUROBOROS_MAIN_WEB_SEARCH": ("off", reason),
        "MCP_ENABLED": (False, reason),
    }


def with_no_web_tools(tools: str | Iterable[str]) -> str:
    """A comma list of withheld tools, completed with every tool a no-web task may not use."""
    return ",".join(dict.fromkeys([*_names(tools), *NO_WEB_TOOLS]))


def open_web_routes(settings: Mapping[str, Any], withheld_tools: str | Iterable[str],
                    data_root: pathlib.Path | None = None) -> list[str]:
    """What still offers a task the web under a profile that forbids it; empty when every door is shut.

    ``data_root`` adds the skills already on it: an empty starter list installs none and removes none."""
    from ouroboros.tools.registry_guards import _disabled_tools

    view = in_force(normalize_context_mode_compat(dict(settings)), present=True, environ={})
    withheld = _disabled_tools(argparse.Namespace(task_contract={"disabled_tools": _names(withheld_tools)}))
    doors = [f"tool:{name}" for name in NO_WEB_TOOLS if name not in withheld]
    starter_selection = public_value(_STARTERS, view.get(_STARTERS))
    if starter_selection == "unreadable":
        doors.append("starter_skills_unreadable")
    elif starter_selection != {"listed": 0}:
        doors.append("starter_skills")
    if data_root is not None and networked_skills(data_root):
        doors.append("networked_skill_installed")
    if public_value("OUROBOROS_MAIN_WEB_SEARCH", view.get("OUROBOROS_MAIN_WEB_SEARCH")) != "off":
        doors.append("provider_search")
    if public_value("MCP_ENABLED", view.get("MCP_ENABLED")) != "false":
        doors.append("mcp_servers")
    if any(_online(part) for key in _MODEL_KEYS if key != "OUROBOROS_WEBSEARCH_MODEL"
           for part in str(view.get(key) or "").split(",")):
        doors.append("online_model")
    roster = _roster(settings.get(_ROSTER, view.get(_ROSTER)))
    # Named reviews can use any enabled row, independently of the automatic result panel and the delegation switch.
    manual_review = not {"review_change", "plan_task", "preflight_review", "commit_reviewed", "request_deep_self_review",
                         "skill_review", "skill_install", "skill_update"} <= withheld
    result_reviews = public_value("OUROBOROS_TASK_REVIEW_MODE", view.get("OUROBOROS_TASK_REVIEW_MODE")) != "off"
    starts = roster is not None and roster.enabled and (
        "delegate_start" not in withheld or
        "schedule_subagent" not in withheld and str(view.get("OUROBOROS_SUBAGENTS_MODE") or "auto") != "off")
    reachable = [row for row in roster.items if row.enabled and (
        starts or manual_review or row.review_eligible and result_reviews)] if roster else []
    if roster is None or any(row.route.is_session for row in reachable):
        doors.append("agent_session")
    if any(not row.route.is_session and _online(row.route.target_id) for row in reachable) and "online_model" not in doors:
        doors.append("online_model")
    return doors


def networked_skills(data_root: pathlib.Path) -> list[str]:
    """Installed skills that declare network use, or whose manifest cannot say."""
    from ouroboros.skill_loader import discover_skills

    return sorted(skill.name for skill in discover_skills(pathlib.Path(data_root), repo_path="")
                  if skill.enabled and (skill.load_error or "net" in skill.manifest.permissions))


def _online(model: str) -> bool:
    route = parse_model_route(model.strip())
    return route.kind == "openrouter" and route.model.endswith(":online")


def installed_skills(data_root: pathlib.Path) -> list[str]:
    """Skill payload folders already on a data root."""
    root = pathlib.Path(data_root) / "skills"
    return sorted(str(p.parent.relative_to(root)) for p in root.glob("*/*/SKILL.md")) if root.is_dir() else []


def _names(tools: str | Iterable[str]) -> list[str]:
    return [name for part in (tools.split(",") if isinstance(tools, str) else tools) if (name := str(part).strip())]


# The settings document: a fresh install plus named deviations

def profile_choices(raw: Mapping[str, Any], reason: str, *,
                    trusted_reasons: bool = False) -> tuple[dict[str, tuple[Any, str]], list[str]]:
    """The choices a supplied settings file makes, and the keys withheld from the throwaway server.

    Read the way the product reads that file: a legacy value the old form saved for everyone
    (a 10-worker cap without its format mark) is not a choice, and an unproved Low reads as Max.
    A key the file does not name stays a FRESH install's, not an older one's. The caller supplies a
    publication-safe source description. ``trusted_reasons`` is only for an adapter's own
    shipped template; free-form reasons in a file supplied by the caller stay private."""
    from ouroboros.model_slots import migrate_legacy_slot_keys
    from ouroboros.settings_scales import unchosen_saved_document

    raw = dict(raw)
    stated = raw.pop("_why", None)
    why = stated if trusted_reasons and isinstance(stated, Mapping) else {}
    raw = normalize_context_mode_compat(migrate_legacy_slot_keys(raw))
    read, view = unchosen_saved_document(raw), in_force(raw, present=True, environ={})
    withheld = sorted(k for k in raw if k in _WITHHELD and raw[k] not in (None, "", [], "[]"))
    skip = _WITHHELD | ALL_PROVIDER_CREDENTIAL_KEYS | {CONNECTIONS_KEY, "OUROBOROS_CONTEXT_MODE_AUTO_LOW"}
    return {key: (view[key], why[key] if isinstance(why.get(key), str) and why[key].strip() else reason)
            for key in raw
            if key in SETTINGS_DEFAULTS and key in view and key not in skip and read.get(key) == raw[key]}, withheld


def _binding_keys(kind: str) -> set[str]:
    bindings = {flat for field, flat, _ in PROVIDER_KINDS[kind].fields
                if field in {"base_url", "region", "plan", "scope", "user"}}
    if kind in {"openai", "openrouter"}:
        bindings.add(f"{kind.upper()}_BASE_URL")  # legacy compatible address or reachability probe
    return bindings


def file_connection_inputs(settings: Mapping[str, Any]) -> dict[str, Any]:
    """Saved form placeholders are not overrides unless a binding accompanies its own key."""
    values = dict(settings)
    for kind, spec in PROVIDER_KINDS.items():
        secrets = {flat for _, flat, secret in spec.fields if secret}
        active = {key for key in secrets if str(values.get(key) or "").strip()}
        for key in (secrets - active) | (set() if active else _binding_keys(kind)):
            if not str(values.get(key) or "").strip():
                values.pop(key, None)
    return values


def _same_binding(binding: str, own: str, actual: str) -> bool:
    if own == actual:
        return True
    if binding in {"OPENAI_BASE_URL", "OPENAI_COMPATIBLE_BASE_URL"}:
        return _same_launch_address(own, actual)
    if binding == "OPENROUTER_BASE_URL":
        return (own or openrouter_base_url()).rstrip("/") == (actual or openrouter_base_url()).rstrip("/")
    if binding == "GIGACHAT_SCOPE":
        default = SETTINGS_DEFAULTS[binding]
        return (own or default) == (actual or default)
    if binding in ("MINIMAX_REGION", "ZAI_PLAN"):
        kind, field, resolve = (("minimax", "region", resolve_minimax_base_url) if binding == "MINIMAX_REGION"
                                else ("zai", "plan", resolve_zai_base_url))
        return not any(choice_error(kind, field, value) for value in (own, actual)) and resolve(own) == resolve(actual)
    return False


def bind_connection_inputs(*sources: Mapping[str, Any], keys: Iterable[str] = ALL_PROVIDER_CREDENTIAL_KEYS,
                           quiet_keys: Iterable[str] = ()) -> dict[str, tuple[Any, int]]:
    """Take flat connection inputs in precedence order, with the source index of each value.

    A secret may travel only with its source's binding (including its defaults). API shape and
    other non-binding options may be chosen independently. Named rows never merge field by field.
    """
    take = set(keys)
    picked = {key: (source[key], i) for i, source in reversed(list(enumerate(sources)))
              for key in take & source.keys() if source[key] is not None}
    withheld, shadowed = set(), set()
    for kind, spec in PROVIDER_KINDS.items():
        secrets = {flat for _field, flat, secret in spec.fields if secret} & take
        bindings = _binding_keys(kind)
        active = {key: i for key, (value, i) in picked.items() if key in secrets and str(value).strip()}
        if not active:
            continue
        owner = min(active.values())
        for key, i in active.items():
            foreign = set()
            for binding in bindings & picked.keys():
                value, j = picked[binding]
                if i == j:
                    continue
                own = str(sources[i].get(binding, SETTINGS_DEFAULTS.get(binding, "")) or "").strip()
                actual = str(value or "").strip()
                if not _same_binding(binding, own, actual):
                    foreign.add(binding)
                    # A lower source's explicit endpoint must not shadow a higher key's endpoint.
                    if j > i:
                        shadowed.add(binding)
            if i != owner or foreign:
                withheld.add(key)
    if unreported := withheld.difference(quiet_keys):
        print("not used: " + ", ".join(sorted(unreported)) + ": connection inputs came from different sources; "
              "name the whole connection in one source", file=sys.stderr)
    return {key: pair for key, pair in picked.items() if key not in withheld | shadowed}


def _connection_inputs(source: Mapping[str, Any], environ: Mapping[str, str]) -> dict[str, Any]:
    picked = bind_connection_inputs(file_connection_inputs(source), environ)
    declared = {key: value for key, (value, i) in picked.items() if i == 0}
    launch_env = {key: value for key, (value, i) in picked.items() if i == 1}
    if CONNECTIONS_KEY in source:
        declared[CONNECTIONS_KEY] = source[CONNECTIONS_KEY]
    return declared_settings_view(declared, launch_env)


def _resolved_settings(document: Mapping[str, Any], environ: Mapping[str, str] | None = None,
                       *, present: bool = True) -> dict[str, Any]:
    view = in_force(normalize_context_mode_compat(dict(document)), present=present, environ=dict(environ or {}))
    return apply_runtime_provider_defaults(view)[0]


def _model_profile(model: str, source: Mapping[str, Any], choices: Deviations,
                   environ: Mapping[str, str] | None) -> dict[str, Any]:
    live = _connection_inputs(source, os.environ if environ is None else environ)
    decided = {key: value for key, (value, _why) in choices.items()}
    if model:
        decided["OUROBOROS_MODEL"] = model
    return _resolved_settings({**live, **decided}, present=False)


def resolved_main_model(model: str, source: Mapping[str, Any], choices: Deviations,
                        environ: Mapping[str, str] | None = None) -> str:
    """Resolve a CLI Main before callers pin all roles or construct an explicit reviewer roster."""
    return _model_profile(model, source, choices, environ)["OUROBOROS_MODEL"]


def fixed_model_choices(model: str, source: Mapping[str, Any], choices: Deviations,
                        environ: Mapping[str, str]) -> dict[str, tuple[Any, str]]:
    """When a fixed-model launcher intentionally pins more roles than the product migrates,
    keep an explicit role only if it is the same actor under this run's actual connection."""
    from ouroboros.provider_models import exclusive_direct_kind, migrate_model_value, proposal_connection

    view = _model_profile(model, source, choices, environ)
    kind = exclusive_direct_kind(view)
    if not kind or proposal_connection(kind, view) != "":
        return dict(choices)
    out = dict(choices)
    for key in _MODEL_KEYS:
        if key in choices and (items := _names(str(choices[key][0] or ""))):
            migrated = ",".join(migrate_model_value(kind, item) for item in items)
            if all(model_routes_match(model, item) for item in _names(migrated)):
                out[key] = (migrated, choices[key][1])
    return out


def connection_choices(source: Mapping[str, Any], choices: Deviations,
                       environ: Mapping[str, str] | None = None) -> dict[str, tuple[Any, str]]:
    """Grant only routes the product selects with the available, consistently bound access."""
    live = _connection_inputs(source, os.environ if environ is None else environ)
    decided = {key: value for key, (value, _why) in choices.items()}
    plan = provider_credential_plan(_resolved_settings({**live, **decided}, present=False))
    granted: dict[str, Any] = dict(decided)
    grant_provider_credentials(live, granted, plan, {})
    return {key: (value, "the run's connection") for key, value in granted.items()
            if key not in decided and key in SETTINGS_DEFAULTS}


def fresh_settings(deviations: Deviations, by_environment: Deviations | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """``{key: (value, reason)}`` to a settings document that reads back as a fresh install plus them.

    The document stores the deviations, their format marks and the carried first-save values,
    nothing else: writing the whole view would freeze today's defaults and proposals as choices.
    ``by_environment`` names the deviations the adapter passes in the server's environment. The
    loader lets the environment win only for keys the document leaves out, so these are checked to
    survive the document rather than assumed to."""
    by_environment = dict(by_environment or {})
    both = {**deviations, **by_environment}
    bad = sorted(key for key, (_value, why) in both.items() if key not in SETTINGS_DEFAULTS or not str(why).strip())
    if bad:
        raise ValueError(f"unknown settings or deviations without a reason: {', '.join(bad)}")
    decided = {key: value for key, (value, _why) in deviations.items()}
    fresh = in_force({}, present=False, environ={})
    marks = {key: value for key, value in fresh.items() if key.startswith("_")}
    # First save persists the independent background level even if it agrees with foreground.
    target = in_force({**marks, OWN_LIFE_COVERAGE_KEY: fresh[OWN_LIFE_COVERAGE_KEY], **decided}, present=False, environ={})
    document: dict[str, Any] = {OWN_LIFE_COVERAGE_KEY: target[OWN_LIFE_COVERAGE_KEY]}
    # Carrying one value can move another; repeat until the document stops changing.
    for _ in range(_PASSES):
        landed = landed_document({**target, **document}, view=target, saved=document, decided=decided, environ={})
        if landed == document:
            break
        document = landed
    else:
        raise RuntimeError("fresh settings did not settle; the settings readers disagree")
    if "OUROBOROS_CONTEXT_MODE" in document:
        document["OUROBOROS_CONTEXT_MODE_AUTO_LOW"] = "false"  # a saved Low without it reads as Max
    after = in_force(normalize_context_mode_compat(document), present=True, environ={})
    moved = sorted(key for key in target.keys() | after.keys() if not key.startswith("_")
                   and key != "OUROBOROS_CONTEXT_MODE_AUTO_LOW" and target.get(key) != after.get(key))
    if moved:
        raise RuntimeError(f"saving the profile would change: {', '.join(moved)}")
    launched = expected_view(document, {key: str(value) for key, (value, _why) in by_environment.items()})
    lost = sorted(key for key, (value, _why) in by_environment.items() if not _same(key, value, launched.get(key)))
    if lost:
        raise RuntimeError(f"the settings document would hide the environment's: {', '.join(lost)}")
    record = {
        "schema": "ouroboros.benchmark.settings_source.v1",
        "source": "product_fresh_install",
        "deviations": {key: {"reason": str(why), "value": public_value(key, value),
                             "same_as_fresh": _same(key, value, fresh.get(key)),
                             "set_by": "environment" if key in by_environment else "settings_file"}
                       for key, (value, why) in sorted(both.items())},
        # The product derives these from named choices (e.g. a connection proposes models).
        "implied_by_deviations": {key: public_value(key, value) for key, value in sorted(target.items())
                                  if key not in both and not key.startswith("_") and fresh.get(key) != value},
        "carried_first_save_values": {key: public_value(key, value) for key, value in sorted(document.items())
                                      if key not in decided and not key.startswith("_")},
    }
    return document, record


def expected_view(document: Mapping[str, Any], environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """The document's settings-loader view, before the serving layer respells model ids."""
    return in_force(normalize_context_mode_compat(dict(document)), present=True, environ=dict(environ or {}))


def subscription_models(settings: Mapping[str, Any]) -> list[str]:
    """Model settings only an installation with signed-in accounts can serve; a throwaway server has none."""
    return [key for key in _MODEL_KEYS
            if any(parse_model_route(part).kind == "claudexor" for part in str(settings.get(key) or "").split(","))]


def write_private_settings(path: pathlib.Path, document: Mapping[str, Any]) -> pathlib.Path:
    """Create ``path`` (never replace it) readable by its owner alone: it can hold a credential."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as fh:
        json.dump(document, fh, ensure_ascii=False, indent=2)
    return path


# The throwaway installation

class ForeignDataRoot(RuntimeError):
    """The named data root holds something no benchmark created; nothing was written to it."""


def claim_data_root(root: pathlib.Path, *, fresh: bool = False) -> str:
    """Make ``root`` this benchmark's own BEFORE anything else is written there: ``new`` or ``benchmark_owned``.

    The proof is the product's own birth record: an absent or empty root is initialized with the
    ``isolated_benchmark`` origin, and any other root must already carry it. A desktop's, a
    container's or a hand-made data folder is refused untouched. A new server for an
    independent run requires ``fresh`` so it cannot restore an earlier run's queue."""
    from devtools.benchmarks.common.server_runner import seed_owner_state
    from ouroboros.launch_roots import read_witness

    root = pathlib.Path(root)
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        status, witness = read_witness(root)
        if status != "ok" or witness.get("origin") != "isolated_benchmark":
            raise ForeignDataRoot("the data root is not empty and no benchmark created it; name a new or empty folder")
        if fresh:
            raise ForeignDataRoot("an earlier benchmark owns this data root; name a new or empty folder")
        return "benchmark_owned"
    root.mkdir(parents=True, exist_ok=True)
    seed_owner_state(root)
    return "new"


def clone_checkout(repo: pathlib.Path, clone: pathlib.Path) -> int:
    """A server checkout of ``repo``'s commit plus its tracked edits; returns how many untracked files stayed behind.

    Untracked files can be private and no commit names them, so they never reach a server that
    untrusted tasks read (``git add -N`` makes a new file a tracked edit). History stays behind too:
    solving needs the code, and a shallow clone is a fraction of the object store."""
    def git(*args: str, cwd: pathlib.Path, data: bytes | None = None) -> bytes:
        try:
            done = subprocess.run(["git", *args], cwd=str(cwd), input=data, capture_output=True,
                                  timeout=300 if args[0] in {"fetch", "checkout"} else 60)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"preparing the server checkout timed out at git {args[0]}") from exc
        if done.returncode != 0:
            detail = done.stderr.decode("utf-8", errors="replace").strip()[:400]
            raise RuntimeError(f"preparing the server checkout failed at git {args[0]}: {detail}")
        return done.stdout

    # Fetch only this checkout's HEAD. No remote or branches of other runs are needed.
    clone.mkdir(parents=True)
    head = git("rev-parse", "HEAD", cwd=repo).decode().strip()
    git("init", "-q", cwd=clone)
    git("fetch", "-q", "--depth=1", "--no-tags", "--no-recurse-submodules",
        pathlib.Path(repo).resolve().as_uri(), "HEAD", cwd=clone)
    if git("rev-parse", "FETCH_HEAD", cwd=clone).decode().strip() != head:
        raise RuntimeError("the server checkout is not at the commit this run was admitted on")
    git("checkout", "-q", "-B", "ouroboros", head, cwd=clone)
    diff = git("diff", head, "--binary", cwd=repo)
    if diff.strip():
        git("apply", "-", cwd=clone, data=diff)
    return len([name for name in git("ls-files", "--others", "--exclude-standard", "-z", cwd=repo).split(b"\0") if name])


# What may be published, and what a server says it runs

_WORDS = frozenset(
    "nano low max none minimal medium high xhigh ultra light advanced pro cyber_pro full off on auto swarm required "
    "true false inline caption ddgs openai openrouter anthropic deepseek unlimited resilience "
    "chat_completions responses".split())
_WORD_EFFORTS = frozenset({"auto", "none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra"})
_CONTEXT, _SEARCH, _RECHECK = "OUROBOROS_CONTEXT_MODE", "OUROBOROS_WEBSEARCH_BACKEND", "OUROBOROS_MODEL_SAFETY_RECHECK"
_MODEL_KEYS = ("OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_FALLBACKS", "OUROBOROS_MODEL_SAFETY",
               _RECHECK, "OUROBOROS_MODEL_VISION", "OUROBOROS_MODEL_CONSCIOUSNESS", "OUROBOROS_WEBSEARCH_MODEL")
_WORD_KEYS = ("OUROBOROS_RUNTIME_MODE", "OUROBOROS_CONTEXT_MODE", "OUROBOROS_SAFETY_MODE",
              "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE", "OUROBOROS_TASK_REVIEW_MODE", "OUROBOROS_SUBAGENTS_MODE",
              "OUROBOROS_EFFORT_TASK", "OUROBOROS_EFFORT_MIN", "OUROBOROS_EFFORT_MAX", "OUROBOROS_IMAGE_INPUT_MODE",
              "OUROBOROS_MAIN_WEB_SEARCH", "OUROBOROS_WEBSEARCH_BACKEND", "OUROBOROS_POST_TASK_EVOLUTION",
              "OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", "MCP_ENABLED")
_NUMBER_KEYS = ("OUROBOROS_MAX_ROUNDS", "OUROBOROS_TASK_ABS_CEILING_SEC", "OUROBOROS_MAX_SUBAGENT_DEPTH",
                "OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT", "OUROBOROS_REVIEW_MAX_CYCLES", "OUROBOROS_MAX_WORKERS",
                "OUROBOROS_TOOL_TIMEOUT_SEC", "TOTAL_BUDGET", "OUROBOROS_PER_TASK_COST_USD")
_STARTERS, _ROSTER = "OUROBOROS_STARTER_SKILLS", "OUROBOROS_SUBAGENTS"
# Published when a document carries them, but no server is compared on them.
_LOCAL_WORDS = ("OUROBOROS_CONTEXT_MODE_AUTO_LOW", "USE_LOCAL_MAIN", "USE_LOCAL_LIGHT", "USE_LOCAL_FALLBACK",
                "USE_LOCAL_CONSCIOUSNESS", "OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS", "OUROBOROS_OR_PROVIDER",
                "OUROBOROS_RETURN_REASONING", "OPENAI_API_SURFACE")
_LOCAL_NUMBERS = ("OUROBOROS_POST_TASK_EVOLUTION_BUDGET_USD", "OUROBOROS_TASK_IDLE_TIMEOUT_SEC", "MCP_TOOL_TIMEOUT_SEC")
_CADENCE = "OUROBOROS_POST_TASK_EVOLUTION_CADENCE"
OBSERVED_KEYS = (*_MODEL_KEYS, *_WORD_KEYS, *_NUMBER_KEYS, _CADENCE, _STARTERS, _ROSTER)
# Without an author these follow the configured access, so a server may propose others than a
# serverless read does. Observed always, expected only when the run chose them.
_PROPOSED = frozenset({*_MODEL_KEYS, _ROSTER})
# A run that chose nothing still depends on these.
_LOAD_BEARING = frozenset({
    _CONTEXT, "OUROBOROS_SAFETY_MODE", "OUROBOROS_MAX_ROUNDS", "OUROBOROS_TASK_ABS_CEILING_SEC",
    "OUROBOROS_RUNTIME_MODE", _STARTERS,
})
_WEB_EVIDENCE_KEYS = (_STARTERS, "OUROBOROS_MAIN_WEB_SEARCH", "MCP_ENABLED", "OUROBOROS_MODEL")
_RUNTIME_MODES = {"light", "advanced", "pro", "cyber_pro"}
_CONTEXT_MODES = {"nano", "low", "max"}
_VERSION = re.compile(r"\d{1,4}\.\d{1,4}\.\d{1,4}(?:-?(?:alpha|beta|rc|dev)\.?\d{0,4})?")
_TASK_ID = re.compile(r"[0-9a-f]{16}")  # what the product mints (``task_results.new_task_id``)
_PART = r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}"
# Where a model id's SHAPE is public vocabulary: a public catalog's vendor/model, a direct provider's
# own family name, a subscription engine's harness=model. No entry means the id is an operator's own
# text (a compatible endpoint's or a local model's).
_CATALOG_ID = re.compile(rf"~?{_PART}/{_PART}(?::[a-z]{{2,12}})?")
_PUBLIC_IDS = {
    "openrouter": _CATALOG_ID, "aimlapi": _CATALOG_ID, "cloudru": _CATALOG_ID,
    "openai": re.compile(r"(?:gpt-|chatgpt-|codex-|o\d)[A-Za-z0-9._-]{0,60}"),
    "anthropic": re.compile(r"claude-[A-Za-z0-9._-]{1,60}"),
    "deepseek": re.compile(r"deepseek-[A-Za-z0-9._-]{1,60}"),
    "zai": re.compile(r"glm-[A-Za-z0-9._-]{1,60}"),
    "minimax": re.compile(r"MiniMax-[A-Za-z0-9._-]{1,60}"),
    "gigachat": re.compile(r"GigaChat[A-Za-z0-9._-]{0,60}"),
    "claudexor": re.compile(rf"[a-z]{{2,16}}(?:={_PART}(?:\[1m\])?)?"),
}
# A key, digest or uuid can wear any of those shapes; no public model name contains one.
_KEY_SHAPED = re.compile(r"(?=[A-Za-z]*\d)(?=\d*[A-Za-z])[A-Za-z0-9]{16,}|[0-9a-f]{8}-[0-9a-f]{4}-|\b(?:sk|pk|ghp|key)[-_]",
                         re.IGNORECASE)


def public_model(value: Any) -> str:
    """A model route for publication: its public id, or ``withheld`` for anything an operator named.

    A named connection shows only that it is one. Two routes that publish alike can still differ, so
    every comparison here uses the raw values."""
    text = str(value or "").strip()
    if not text:
        return ""
    route = parse_model_route(text)
    if not route.valid or route.kind not in _PUBLIC_IDS.keys() | {"local", "openai-compatible"}:
        return "withheld"
    shape = _PUBLIC_IDS.get(route.kind)
    public = route.model if shape and shape.fullmatch(route.model) and not _KEY_SHAPED.search(route.model) else "withheld"
    if route.kind == "openrouter" and not route.connection:
        return public
    return f"{route.kind}{'@named' if route.connection else ''}::{public}"


def _roster(value: Any) -> Any:
    """The parsed subagents list, empty when none is configured; ``None`` when it cannot be read."""
    from ouroboros.configured_subagents import make_configured_subagents, parse_configured_subagents

    try:
        return make_configured_subagents(()) if value in (None, "") else parse_configured_subagents(value)
    except (TypeError, ValueError):
        return None


def _public_roster(value: Any) -> dict[str, Any]:
    if value in (None, ""):
        return {"configured": False}
    if (roster := _roster(value)) is None:
        return {"configured": True, "readable": False}
    rows = []
    for row in (row for row in roster.items if row.enabled):
        session = row.route.is_session
        rows.append({
            "kind": "agent_session" if session else "api_model",
            "model": public_model(f"claudexor::{row.route.target_id}" if session else row.route.target_id),
            "reviews": bool(row.review_eligible),
            **({"effort": row.effort} if row.review_eligible and row.effort in _WORD_EFFORTS else {}),
            # A session reads the subject itself, so only an API reviewer has a delivery.
            **({"delivery": row.delivery if row.delivery in {"native", "packet"} else "unknown"}
               if row.review_eligible and not session else {})})
    return {"configured": True, "delegation": bool(roster.enabled), "rows": rows}


def _starter_ids(value: Any) -> list[str] | str:
    if value in (None, ""):
        return "recommended"
    try:
        ids = json.loads(value) if isinstance(value, str) else value
    except ValueError:
        return "unreadable"
    if not isinstance(ids, list) or not all(isinstance(item, str) for item in ids):
        return "unreadable"
    return list(dict.fromkeys(ids))  # same ordered selection as skill_starter.starter_ids


def public_value(key: str, value: Any) -> Any:
    """The typed, publishable form of one setting. A key outside the allowlist is ``"withheld"``."""
    if key in _MODEL_KEYS:
        return ", ".join(public_model(part) for part in str(value or "").split(",") if part.strip())
    if key == _ROSTER:
        return _public_roster(value)
    if key == _STARTERS:
        ids = _starter_ids(value)
        return {"listed": len(ids)} if isinstance(ids, list) else ids
    if key == _SEARCH and is_skill_source(str(value or "").strip()):
        return "plugin:withheld"
    text = "" if value is None else str(value).strip().lower()
    if key in _WORD_KEYS or key in _LOCAL_WORDS:
        return text if not text or text in _WORDS else "unrecognized"
    if key == _CADENCE:
        return text if not text or re.fullmatch(r"every_n:\d{1,4}|llm|off", text) else "unrecognized"
    if key in _NUMBER_KEYS or key in _LOCAL_NUMBERS:
        if not text or text in ("unlimited", "inf", "∞"):
            return "unlimited" if text else ""
        try:
            number = float(text)
        except ValueError:
            return "unrecognized"
        if not math.isfinite(number):
            return "unrecognized"
        return int(number) if number.is_integer() else number
    return "withheld"


def _same(key: str, expected: Any, served: Any) -> bool:
    if key in _MODEL_KEYS:
        return model_routes_match(expected, served)
    if key == _ROSTER:
        from ouroboros.configured_subagents import configured_subagents_dict

        left, right = _roster(expected), _roster(served)
        return (expected in (None, "")) == (served in (None, "")) and None not in (left, right) and (
            configured_subagents_dict(left) == configured_subagents_dict(right))
    if key == _STARTERS:
        left, right = _starter_ids(expected), _starter_ids(served)
        return left == right and left != "unreadable"
    if key == _SEARCH or (key not in OBSERVED_KEYS and key not in _LOCAL_WORDS and key not in _LOCAL_NUMBERS):
        return str("" if expected is None else expected).strip() == str("" if served is None else served).strip()
    left, right = public_value(key, expected), public_value(key, served)
    return left == right and left not in ("unrecognized", "unreadable")


def model_routes_match(expected: Any, served: Any) -> bool:
    """Compare ordered model routes before redaction; do not infer providers from a slash."""
    left, right = ([parse_model_route(part) for part in _names(str(value or ""))] for value in (expected, served))
    return left == right and all(route.valid for route in left)


def expected_values(document: Mapping[str, Any], environ: Mapping[str, str] | None = None, *,
                    present: bool = True) -> dict[str, Any]:
    """What a server started on ``document`` should serve, for the keys it can be held to."""
    view, environ = _resolved_settings(document, environ, present=present), environ or {}
    return {key: view[key] for key in OBSERVED_KEYS if not _inapplicable(key, view)
            if key in view and (key not in _PROPOSED or key in document or key in environ)}


def _inapplicable(key: str, settings: Mapping[str, Any]) -> bool:
    if key == _CADENCE:
        return not flag_value(settings.get("OUROBOROS_POST_TASK_EVOLUTION"))
    return key == "OUROBOROS_WEBSEARCH_MODEL" and settings.get("OUROBOROS_WEBSEARCH_BACKEND") == "off"


def _served_web_routes(base_url: str, served: dict, withheld: str | Iterable[str],
                       skills_root: pathlib.Path | None, timeout: float) -> list[str]:
    meta = served.get("_meta")
    candidate = meta.get("available_subagents") if isinstance(meta, dict) else None
    effective = dict(served)
    if isinstance(candidate, dict) and isinstance(candidate.get("candidate"), dict):
        effective[_ROSTER] = candidate["candidate"]
    doors = open_web_routes(effective, withheld, skills_root)
    if any(key not in served for key in _WEB_EVIDENCE_KEYS):
        doors.append("settings_unobserved")
    try:
        skills = _get(base_url, "/api/extensions", timeout).get("skills")
        if not isinstance(skills, list) or any(not isinstance(skill, dict) or
                not isinstance(skill.get("enabled"), bool) for skill in skills):
            raise ValueError("skill inventory is missing")
        if any((skill.get("enabled") is True or skill.get("dispatch_live") is True) and
               (skill.get("load_error") or not isinstance(skill.get("permissions"), list)
                or "net" in skill["permissions"]) for skill in skills):
            doors.append("networked_skill_installed")
    except (OSError, ValueError, http.client.HTTPException):
        doors.append("skills_unobserved")
    return list(dict.fromkeys(doors))


def _get(base_url: str, path: str, timeout: float) -> dict[str, Any]:
    """One GET to exactly this address: no proxy and no redirect, so the answer is the named server's own."""
    parts = urllib.parse.urlsplit(base_url)
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.port == 0:
        raise ValueError("not an HTTP server address")
    connection = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    with contextlib.closing(connection(parts.hostname or "", parts.port, timeout=timeout)) as conn:
        conn.request("GET", parts.path.rstrip("/") + path, headers={"Accept": "application/json"})
        answer = conn.getresponse()
        if answer.status != 200:
            raise ValueError("not answered with 200")
        loaded = json.loads(answer.read().decode("utf-8", errors="replace"))
    if not isinstance(loaded, dict):
        raise ValueError("not an object")
    return loaded


_UNREAD = object()  # in a ``raw`` reading: the setting applies and the server did not say it


def observe_server(base_url: str, *, expected: Mapping[str, Any] | None = None, chosen: Iterable[str] = (),
                   data_root: pathlib.Path | None = None, attached: bool = False,
                   no_web: str | Iterable[str] | None = None, skills_root: pathlib.Path | None = None,
                   timeout: float = 30, fixed_model: str = "", task_mcp: bool = False,
                   raw: dict[str, Any] | None = None, raw_routing: bool = False) -> dict[str, Any]:
    """Read-only facts about the server at ``base_url``. Nothing is assumed when a fact is absent.

    ``mismatches`` compare served values with ``expected`` (raw values, before projection, so two
    values that publish alike still differ). ``refuse`` names the ones a run must not spend
    under: a value this run chose or depends on, another installation's server, a runtime mode
    that waits for a restart. ``no_web`` names the tools a no-web run withholds from its tasks and
    adds every web route the SERVED settings, and the skills under ``skills_root``, still open.

    ``settings`` keeps the Settings endpoint's values. Admission and deviations use the process's
    Context mode instead, and check a runtime mode that is pending restart. Which model answered
    a task is the task's own record (``task_receipt``).

    ``raw`` receives the served values themselves for ``settings_changed``. They can name private
    models, so they stay in the caller's memory. With ``raw_routing``, include the target and its
    routing choices for a private resume comparison. Neither goes into the public projection."""
    from devtools.benchmarks.common.server_runner import supervisor_state_is_ready
    from ouroboros.server_process import serves_data_root

    out: dict[str, Any] = {
        "schema": "ouroboros.benchmark.server_observation.v1",
        "server": "attached" if attached else "own", "available": False,
        "serves_expected_data_root": "unknown", "settings": {}, "unknown": [], "mismatches": [], "refuse": [],
    }
    expected, chosen = dict(expected or {}), set(chosen)
    try:
        # The root witness interprets an omitted port as Ouroboros's default; HTTP would dial 80/443.
        if data_root is not None:
            parts = urllib.parse.urlsplit(base_url)
            if parts.port is None:
                return {**out, "reason": "explicit_port_required", "unknown": list(OBSERVED_KEYS),
                        "refuse": ["explicit_port_required"]}
            try:
                ipaddress.ip_address(parts.hostname or "")
            except ValueError:
                return {**out, "reason": "ip_literal_required", "unknown": list(OBSERVED_KEYS), "refuse": ["ip_literal_required"]}
        health, state, served = (_get(base_url, path, timeout) for path in ("/api/health", "/api/state", "/api/settings"))
    except (OSError, ValueError, http.client.HTTPException):
        return {**out, "reason": "unreadable", "unknown": list(OBSERVED_KEYS),
                "refuse": ["server_not_observed"]}
    version = str(health.get("runtime_version") or "")
    if raw is not None and raw_routing:
        from ouroboros.provider_connections import connection_rows

        # Settings masks keys but may retain prefixes. Compare only routing fields, including
        # the per-connection provider rule that can supersede the server's OpenRouter rule.
        keys = (ALL_PROVIDER_CREDENTIAL_KEYS - MODEL_PROVIDER_CREDENTIAL_KEYS) | {
            *MODEL_ROUTE_OPTION_KEYS, "OUROBOROS_OR_PROVIDER", "OPENROUTER_BASE_URL",
            "USE_LOCAL_MAIN", "USE_LOCAL_LIGHT", "USE_LOCAL_FALLBACK", "USE_LOCAL_CONSCIOUSNESS",
            "LOCAL_MODEL_SOURCE", "LOCAL_MODEL_FILENAME", "LOCAL_MODEL_CONTEXT_LENGTH",
        }
        raw.update({key: served[key] for key in keys if key in served})
        raw["_server_sha"] = state.get("sha")
        fields = {"kind", "name", "enabled", "profile", "provider_routing",
                  *(field for spec in PROVIDER_KINDS.values() for field, _, secret in spec.fields if not secret)}
        raw[CONNECTIONS_KEY] = [{k: v for k, v in row.items() if k in fields}
                               for row in connection_rows(served.get(CONNECTIONS_KEY))]
    try:
        ready = supervisor_state_is_ready(state)
    except (TypeError, ValueError, OverflowError):
        ready = False
    out.update(available=True, runtime_version=version if _VERSION.fullmatch(version) else "unknown",
               supervisor_ready=ready)
    if not out["supervisor_ready"]:
        out["refuse"].append("supervisor_not_ready")
    if data_root is not None:
        out["serves_expected_data_root"] = serves_data_root(base_url, pathlib.Path(data_root))
        if not out["serves_expected_data_root"]:
            out["refuse"].append("another_data_root")
    meta = served.get("_meta") if isinstance(served.get("_meta"), dict) else {}
    fresh = in_force({}, present=False, environ={})
    out["different_from_fresh"] = {}
    if meta.get("unreadable") is True:
        out["refuse"].append("settings_unreadable")
    # A legacy gateway owns this key. Direct OpenAI ignores the gateway address.
    if served.get("OPENAI_API_KEY") and str(served.get("OPENAI_BASE_URL") or "").strip():
        roles = [part for key in _MODEL_KEYS if key != "OUROBOROS_WEBSEARCH_MODEL"
                 for part in str(served.get(key) or "").split(",")]
        pool = meta.get("available_subagents")
        roster = _roster(pool.get("candidate", served.get(_ROSTER)) if isinstance(pool, dict) else served.get(_ROSTER))
        if roster:
            roles.extend(r.route.target_id for r in roster.items if r.enabled and not r.route.is_session)
        if any(r.kind == "openai" and not r.connection for r in map(parse_model_route, roles)):
            out["refuse"].append("gateway_key_with_direct_openai_role")
    effects = meta.get("effects") if isinstance(meta.get("effects"), dict) else {}
    context_mode = state.get("context_mode")
    context_known = isinstance(context_mode, str) and context_mode in _CONTEXT_MODES
    out["running_context_mode"] = context_mode if context_known else "unknown"
    # Only this server can prove the provider selection for an attached run. Its Settings
    # response masks credentials but retains presence and connection state. A partial
    # response must not turn an actual route difference into an accepted spelling change.
    from ouroboros.server_runtime import MODEL_SLOT_KEYS

    canonical = expected.copy()
    if ALL_PROVIDER_CREDENTIAL_KEYS | {CONNECTIONS_KEY} <= served.keys():
        checked_slots = {key: expected[key] for key in MODEL_SLOT_KEYS if key in expected}
        view, _, _ = apply_runtime_provider_defaults({**served, **checked_slots})
        canonical = {**expected, **{key: view[key] for key in checked_slots}}
    if fixed_model and str(served.get(_RECHECK) or "").strip() and _RECHECK not in expected:
        # Only an implicit pin follows Main. Never migrate an explicitly named second checker.
        expected[_RECHECK] = fixed_model
        canonical[_RECHECK] = (canonical["OUROBOROS_MODEL"] if expected.get("OUROBOROS_MODEL") == fixed_model
                               else fixed_model)
        chosen.add(_RECHECK)
    for key in OBSERVED_KEYS:
        if _inapplicable(key, served):
            continue
        if key in served:
            out["settings"][key] = public_value(key, served[key])
        known = context_known if key == _CONTEXT else key in served
        actual = (context_mode if key == _CONTEXT else served[key]) if known else _UNREAD
        if raw is not None:
            raw[key] = actual
        if not known:
            out["unknown"].append(key)
            if key in expected and (key in chosen or key in _LOAD_BEARING):
                out["refuse"].append(f"{key}:unobserved")
            continue
        shown = context_mode if key == _CONTEXT else out["settings"][key]
        if key in fresh and not _same(key, fresh[key], actual):
            out["different_from_fresh"][key] = {"fresh": public_value(key, fresh[key]), "observed": shown}
        if key in expected and not _same(key, canonical[key], actual):
            effect = str(effects.get(key) or "")
            out["mismatches"].append({
                "key": key, "expected": public_value(key, expected[key]), "observed": shown,
                "applies": effect if effect in {"now", "next_call", "next_task", "restart"} else "unknown"})
            if key in chosen or key in _LOAD_BEARING:
                out["refuse"].append(key)
        elif key in expected and not _same(key, expected[key], actual):
            out.setdefault("model_respelling", {})[key] = {"expected": public_value(key, expected[key]), "observed": shown}
    if "OUROBOROS_MODEL" in served and not str(served["OUROBOROS_MODEL"] or "").strip():
        out["refuse"].append("no_main_model")
    if no_web is not None and "another_data_root" not in out["refuse"]:
        out["open_web_routes"] = _served_web_routes(base_url, served, no_web, skills_root or data_root, timeout)
        # A benchmark may supply task servers to its own isolated instance. No other route is exempt.
        allowed = {"mcp_servers"} if task_mcp else set()
        if task_mcp:
            out["declared_web_routes"] = [f"web:{door}" for door in out["open_web_routes"] if door in allowed]
        out["refuse"] += [f"web:{door}" for door in out["open_web_routes"] if door not in allowed]
    running = state.get("runtime_mode")
    out["running_runtime_mode"] = running if isinstance(running, str) and running in _RUNTIME_MODES else "unknown"
    desired = out["settings"].get("OUROBOROS_RUNTIME_MODE")
    if desired in _RUNTIME_MODES and out["running_runtime_mode"] == "unknown":
        out["refuse"].append("runtime_mode_unobserved")
    elif desired in _RUNTIME_MODES and running != desired:
        out["refuse"].append("runtime_mode_waits_for_restart")
    return out


def settings_changed(before: Mapping[str, Any], after: Mapping[str, Any]) -> list[str] | str:
    """The settings that moved between two ``raw`` readings of one server.

    ``[]`` says that every setting that applies was read both times and stayed. ``unknown``: nothing was
    seen to move, and a reading is missing or incomplete."""
    changed, complete = [], bool(before and after)
    for key in OBSERVED_KEYS:
        if key not in before and key not in after:
            continue  # it applied neither time
        was, now = before.get(key, _UNREAD), after.get(key, _UNREAD)
        if was is _UNREAD or now is _UNREAD:
            complete = False
        elif was != now and not _same(key, was, now):
            changed.append(key)
    return changed if changed or complete else "unknown"


def _provider_failure(task_result: Mapping[str, Any]) -> str:
    """Why the model service ended this task; ``""`` when it did not, ``unknown`` without an outcome record."""
    axes = task_result.get("outcome_axes")
    execution = axes.get("execution") if isinstance(axes, Mapping) else None
    if not isinstance(execution, Mapping):
        return "unknown"
    if execution.get("status") != "infra_failed":
        return ""
    failure = execution.get("failure") if isinstance(execution.get("failure"), Mapping) else {}
    if not failure.get("kind"):
        return "unknown"  # the host closed the task and named no side
    # The service also reports a prompt past the model's window, but that is the task's own size.
    if failure["kind"] != "provider" or failure.get("error_kind") == "context_overflow":
        return ""
    code = failure.get("reason_code")
    return code if code in ("provider_unavailable", "llm_api_error") else "provider_failure"


def task_receipt(task_result: Any, *, model: str = "", withheld_tools: str | Iterable[str] = (),
                 no_web: bool = False) -> dict[str, Any]:
    """What one task's own record proves about it; ``unknown`` wherever that record says nothing.

    ``model`` is the pinned one and ``withheld_tools`` what the run asked to withhold: both are
    compared raw, and only the verdict is published."""
    if not isinstance(task_result, Mapping) or not task_result:
        return {"available": False}
    ran = task_result.get("model_execution") if isinstance(task_result.get("model_execution"), Mapping) else {}
    contract = task_result.get("task_contract") if isinstance(task_result.get("task_contract"), Mapping) else {}
    task_id, used = str(task_result.get("task_id") or ""), str(ran.get("used_model") or "").strip()
    out: dict[str, Any] = {
        "available": True,
        "task_id": task_id if _TASK_ID.fullmatch(task_id) else "withheld" if task_id else "unknown",
        "used_model": public_model(used) or "unknown",
        "reported_model": public_model(ran.get("reported_model")) or "unknown",
        "provider_failure": _provider_failure(task_result),
    }
    if model:
        out["used_model_is_the_pinned_one"] = model_routes_match(model, used) if used else "unknown"
    if names := _names(withheld_tools):
        listed = contract.get("disabled_tools")
        out["tools_withheld"] = set(names) <= {str(t) for t in listed} if isinstance(listed, (list, tuple)) else "unknown"
    if no_web:
        allowed = contract.get("allowed_resources")
        out["web_denied"] = allowed.get("web") is False if isinstance(allowed, Mapping) else "unknown"
    return out


# The same halves for a server this process does not start

REFUSED_EXIT, UNOBSERVED_EXIT = 3, 4


def shipped_template(path: pathlib.Path, document: Mapping[str, Any]) -> bool:
    """Only committed template text is publishable, including when the live file is edited in place."""
    root = pathlib.Path(__file__).resolve().parents[3]
    try:
        name = path.resolve().relative_to(root).as_posix()
        if not re.fullmatch(r"devtools/benchmarks/(?:(?:continual_learning|cowork_bench|gaia|osworld|programbench)/settings_base|"
                            r"swe_bench_pro/e1v2/(?:settings_base|settings_sonnet46_probe|profiles/light_subagents_gpt55))\.json", name):
            return False
        shipped = subprocess.run(["git", "show", f"HEAD:{name}"], cwd=root, check=True,
                                 capture_output=True, timeout=5)
        return json.loads(shipped.stdout) == document
    except (OSError, ValueError, subprocess.SubprocessError):
        return False


def _choose_delivery(choices: dict[str, tuple[Any, str]], delivery: str) -> None:
    """Switch the active API seats without reminting the panel or changing anyone's effort or model."""
    from dataclasses import replace

    from devtools.benchmarks.common.model_slots import (
        BENCHMARK_PACKET_REVIEW_RECOMMENDATION, BENCHMARK_REVIEW_RECOMMENDATION,
    )
    from ouroboros.configured_subagents import serialize_configured_subagents

    roster = _roster(choices.get(_ROSTER, (None, ""))[0])
    if not roster or not any(r.enabled and r.review_eligible and not r.route.is_session for r in roster.items):
        raise ValueError("the profile has no active API reviewer")
    names = {"native": BENCHMARK_REVIEW_RECOMMENDATION, "packet": BENCHMARK_PACKET_REVIEW_RECOMMENDATION}
    rows = tuple(replace(r, delivery=delivery, recommended_use=(
        names[delivery] if r.recommended_use in names.values() else r.recommended_use))
        if r.enabled and r.review_eligible and not r.route.is_session else r for r in roster.items)
    choices[_ROSTER] = (serialize_configured_subagents(replace(roster, items=rows)),
                        f"template panel with --review-delivery {delivery}")


def main(argv: Sequence[str] | None = None) -> int:
    """Exit status: 0, ``REFUSED_EXIT`` when the server must not be used for the run, ``UNOBSERVED_EXIT``
    when it could not be read, 2 for an unusable input."""
    parser = argparse.ArgumentParser(prog="python -m devtools.benchmarks.common.run_profile",
                                     description="Settings for, and facts about, a benchmark server started elsewhere.")
    commands = parser.add_subparsers(dest="command", required=True)
    render = commands.add_parser("render", help="write a fresh install's settings plus a template's choices")
    render.add_argument("template")
    render.add_argument("--output", required=True, help="new settings file; an existing one is never replaced")
    render.add_argument("--review-delivery", choices=("native", "packet"),
                        help="set the template's API reviewers to file inspection or packet-only review")
    render.add_argument("--no-web", action="store_true", help="also select no starter skill, MCP server or provider search")
    observe = commands.add_parser("observe", help="compare what a running server serves with its settings file")
    observe.add_argument("--url", required=True)
    observe.add_argument("--settings", required=True, help="the file the server was started on; its environment is this one's")
    observe.add_argument("--data-root", default="", help="also require the server to serve this data root")
    observe.add_argument("--no-web", metavar="WITHHELD_TOOLS", help="also refuse any web route left open beside these tools")
    observe.add_argument("--skills-root", default="", help="data root whose installed skills --no-web checks")
    observe.add_argument("--task-mcp", action="store_true", help="keep the task's declared local MCP tools in a no-web run")
    observe.add_argument("--output", default="", help="write the observation here instead of printing it")
    args = parser.parse_args(argv)
    source = pathlib.Path(args.template if args.command == "render" else args.settings)
    try:
        document = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(document, dict):
            raise ValueError("not a settings object")
        if args.command == "render":
            choices, withheld = profile_choices(document, "chosen in the settings template",
                                                trusted_reasons=shipped_template(source, document))
            if args.review_delivery:
                _choose_delivery(choices, args.review_delivery)
            compiled, record = fresh_settings({**choices, **(no_web_deviations() if args.no_web else {})})
            write_private_settings(pathlib.Path(args.output), compiled)
            print(json.dumps({**record, "withheld_from_the_template": withheld}, ensure_ascii=False, indent=2))
            return 0
        expected = expected_values(document, os.environ)
    except (OSError, ValueError, RuntimeError):
        print("error: the settings input or output could not be processed", file=sys.stderr)
        return 2
    seen = observe_server(args.url, expected=expected, chosen=[k for k in expected if k in document or k in os.environ],
                          data_root=pathlib.Path(args.data_root) if args.data_root else None, no_web=args.no_web,
                          skills_root=pathlib.Path(args.skills_root) if args.skills_root else None,
                          task_mcp=args.task_mcp and flag_value(document.get("MCP_ENABLED")))
    if args.output:
        write_json(pathlib.Path(args.output), seen)
    else:
        print(json.dumps(seen, ensure_ascii=False, indent=2))
    if seen["refuse"]:
        print(f"refused: {', '.join(seen['refuse'])}", file=sys.stderr)
    return UNOBSERVED_EXIT if not seen["available"] else REFUSED_EXIT if seen["refuse"] else 0


__all__ = [
    "NO_WEB_TOOLS", "OBSERVED_KEYS", "REFUSED_EXIT", "UNOBSERVED_EXIT", "ForeignDataRoot", "claim_data_root",
    "clone_checkout", "connection_choices", "expected_values", "expected_view", "fresh_settings", "installed_skills",
    "main", "model_routes_match", "networked_skills", "no_web_deviations", "observe_server", "open_web_routes", "profile_choices",
    "public_model", "public_value", "resolved_main_model", "settings_changed", "subscription_models", "task_receipt", "with_no_web_tools",
    "shipped_template", "write_private_settings",
]

if __name__ == "__main__":
    raise SystemExit(main())
