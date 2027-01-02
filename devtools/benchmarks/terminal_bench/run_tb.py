#!/usr/bin/env python3
"""Plan or run Terminal-Bench 4.1, a historical 2.1 run or FrontierHarness through Harbor."""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import re
import shlex
import subprocess
import sys
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from errno import ENAMETOOLONG
from hashlib import sha256
from typing import Any, Mapping

if __package__ in {None, ""}:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from devtools.benchmarks.common.manifests import (
    ACTIVE_MODEL_SLOT_KEYS,
    SAFETY_RECHECK_KEYS,
    admit_benchmark_run,
    finalize_run_manifest,
    model_slot_snapshot,
    write_json,
)
from devtools.benchmarks.common.model_slots import (
    container_subagents_setting,
    fixed_model_actor_snapshot,
    read_benchmark_settings,
    review_pool_projection,
)
from devtools.benchmarks.common.run_roots import (
    caller_settings_path,
    assert_outside_repo,
    ensure_outside_repo,
    repo_root_from_devtools,
    safe_benchmark_id,
    safe_join_under,
)
from devtools.benchmarks.harbor_agent.container_profile import (
    launch_models, lent_settings, require_container_routes, review_cycles_provenance,
)
from devtools.benchmarks.terminal_bench.datasets import (
    FRONTIER_BENCH_DATASET as FRONTIER_BENCH_DATASET, FRONTIER_HARNESS_DATASET, HARBOR_VERSION, PRESETS,
    TASK_COUNTS, TB21, TB41, agent_options, check_job_config, harbor_model, registry_name,
)
from devtools.benchmarks.terminal_bench.run_harbor_smoke import (
    AGENT_IMPORT,
    add_force_build_option,
    add_model_price_option,
    agent_environment_force_build,
    declared_effort,
    direct_trial_results,
    force_build_flag,
    generated_job_name,
    job_prices,
    run_harbor,
    trial_payload,
)
from ouroboros.config import EFFORT_SCALE
from ouroboros.configured_subagents import configured_subagents_dict, parse_configured_subagents


DEFAULT_DATASET = TB41

# Every model slot the in-container adapter forwards (plus the review pool, which rides the
# roster: ``review_slots`` identical seats on the measured model, written as catalog rows).
# Used by --all-model for a single-model run: review STAYS ON but lightened to ONE reviewer at the
# task's effort by default (configurable). Exported to os.environ so the harbor subprocess and the adapter's forwarded-slot reads
# (harbor_installed_agent._container_env) pick them up. This does NOT change repo config defaults.
# Only slots the in-container adapter actually forwards (harbor_installed_agent._container_env).
# Deliberately omitted because the container already covers them: the internal Consciousness
# role defaults to Main, the adapter pins both fallback spellings to Main, and child selection is
# the explicit Available-subagents value below. Scope review and the advisory pre-review are
# commit-time gates that never fire inside a task; neither is pinned.
_ALL_MODEL_SLOT_KEYS = (
    "OUROBOROS_MODEL",
    "OUROBOROS_MODEL_LIGHT",
    "OUROBOROS_WEBSEARCH_MODEL",
)


# ``--review-effort`` spelling of a reviewer row with no pin of its own.
REVIEW_EFFORT_AUTO = "auto"


def apply_all_model(model: str, review_slots: int = 1,
                    review_effort: str = "", *, settings: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Force every FORWARDED model slot to ``model`` for a single-model run. Mutates only this
    process's env, which propagates to the harbor subprocess and the in-container adapter; it does
    NOT edit repo config defaults. The container's internal Consciousness role defaults to Main,
    the adapter pins fallback to Main, and this function authors one exact API actor for child
    work. Legacy Heavy is removed rather than pinned.

    Review for a single-model run defaults to ONE reviewer (configurable via --review-slots):
    three identical-model reviewers add latency/cost but no diversity (a monoculture), and a
    single-model run cannot achieve reviewer-model diversity anyway. Its row carries no effort pin
    (Auto) by default, so it reviews at the top of the container's effort range, which the adapter
    sets to the run's declared effort (``OUROBOROS_EFFORT_TASK``): the reviewer runs at the task's
    effort, as FrontierHarness's proxy runs every call (owner's choice, 27.11.2026). An undeclared
    run has no label to follow: the adapter forwards the operator's ``OUROBOROS_EFFORT_MAX``
    (environment, else host settings), else the container ships ``high``, widened to a forwarded
    ``OUROBOROS_EFFORT_TASK`` above it; the reviewer runs at that top. ``review_effort`` pins another level.
    The seats are catalog rows on the roster (the host never multiplies a seat). This is a
    BENCHMARK setting, NOT a claim that the review subsystem got more reliable
    (single_reviewer_no_diversity stays loud); scope review does not fire on a terminal-bench
    task (it is a commit-time gate) and is not pinned."""
    return fixed_model_actor_snapshot(
        model,
        review_slots=review_slots,
        review_effort=review_effort,
        target=os.environ,
        target_is_env=True,
        roster_default=(settings or {}).get("OUROBOROS_SUBAGENTS"),
    )


@dataclass
class HarborCommandConfig:
    dataset: str
    model: str
    k: int
    jobs_dir: pathlib.Path
    harbor_bin: str
    n_concurrent: int
    task_filters: list[str]
    settings_path: pathlib.Path
    # Read by nothing here: `main()` dispatches on its own `--execute`, and the argv never depends on
    # it. Kept so existing constructor callers stay valid.
    execute: bool
    light_model: str
    safety_mode: str = "light"
    task_review_mode: str = "auto"
    context_mode: str = ""
    websearch_backend: str = ""
    setup_timeout_multiplier: float = 1.0
    build_timeout_multiplier: float = 1.0
    disable_agent_web: bool = True
    allow_subagents: bool = False
    override_storage_mb: int = 0
    base_job_config: pathlib.Path | None = None
    agent_env: tuple[str, ...] = ()
    verifier_env: tuple[str, ...] = ()
    harbor_env: str = ""
    force_build: bool | None = None
    job_config_path: pathlib.Path | None = None
    job_name: str = ""
    reasoning_effort: str = ""
    container_roster: str = ""
    pin_all_models: bool = False
    # Whether the operator NAMED this file; the installation's own lends only `lent_settings`.
    settings_named: bool = True
    # The model as asked for, where ``model`` is the name the container's server uses for it.
    typed_model: str = ""
    prices: dict[str, Any] | None = None
    # A preset's effort for a launch that declares none.
    preset_effort: str = ""

    def effort(self) -> str:
        return declared_effort(self.reasoning_effort, self.agent_env) or self.preset_effort

    def host_settings(self) -> dict[str, Any]:
        return _host_settings(self.settings_path, named=self.settings_named)

    def roster(self, settings: Mapping[str, Any] | None = None) -> str:
        if self.container_roster:
            return self.container_roster
        host = self.host_settings() if settings is None else settings
        return container_subagents_setting(self.model, _host_roster_raw(host))


def _host_settings(path: pathlib.Path | None, *, named: bool = True) -> dict[str, Any]:
    """The host settings the container adapter will read, filtered exactly as it filters them."""
    return lent_settings(read_benchmark_settings(path), named=named)


def _host_roster_raw(settings: Mapping[str, Any] | None) -> Any:
    """The host roster the container adapter reads: operator env first, else
    the host settings file (the adapter's own precedence)."""
    raw = os.environ.get("OUROBOROS_SUBAGENTS")
    if raw is None and settings:
        raw = settings.get("OUROBOROS_SUBAGENTS")
    return raw


def _container_review_pool(measured_model: str, settings: Mapping[str, Any] | None):
    """The review-pool rows the container EXECUTES: the marked rows of the
    roster the adapter forwards (``container_subagents_setting``)."""
    from ouroboros.reviewer_slot_config import review_pool_rows

    raw = container_subagents_setting(measured_model, _host_roster_raw(settings))
    return review_pool_rows({"OUROBOROS_SUBAGENTS": raw})


def triad_rows_not_executable_in_container(
    measured_model: str, settings: Mapping[str, Any] | None = None,
) -> list[str]:
    """Typed provenance disclosure: the host review-pool seats a Terminal-Bench
    task container structurally cannot run — the agent-session rows (no harness
    CLI/daemon in the image, no harness credentials in the forwarded-env
    allowlist, container secret policy) — as their `harness[=model]` targets in
    row order. Recorded on the run manifest and as a comment in metadata.yaml;
    never declared as a used model. The container runs the pool's API seats
    instead, so a TB run should configure api seats."""
    from devtools.benchmarks.common.model_slots import host_pool_session_targets

    return host_pool_session_targets(_host_roster_raw(settings))


def _effective_helper_models(
    measured_model: str, light_model: str, *, disable_agent_web: bool = False,
    settings: Mapping[str, Any] | None = None, websearch_backend: str = "", fixed_actor: str = "",
) -> list[tuple[str, str]]:
    """Resolve EVERY model that materially assists a measured run, with its role.

    With ``task_review_mode=required`` the host forces a multi-model
    result review whose findings re-enter the measured agent's
    context, so the review pool / light / web-search models genuinely
    assist the run. Scope review and the advisory pre-review are commit-time
    gates that never fire inside a task and are NOT declared. Declaring only
    the measured model in metadata.yaml would misrepresent the submission.
    Values mirror what the container EXECUTES: the review pool is the marked
    rows of the roster the container adapter forwards (operator env first, else
    the host settings file; ``container_subagents_setting``). Inside a
    Terminal-Bench task nothing commits: the pool reaches the run through the
    result review, which runs every seat on its own delivery (owner R2,
    2026-09-01) — an api seat executes in the container and is declared by
    model id; an agent-session seat structurally cannot (the image has no
    harness CLI/daemon and the forwarded-env allowlist carries no harness
    credentials), so it is never forwarded or declared as a used model and is
    carried by `triad_rows_not_executable_in_container` instead. A malformed
    host roster is a typed refusal (ValueError), never a declared-but-never-run
    default. The web search model is the value the adapter forwards (operator env first, else the
    host settings file); a blank one is planned as the recommended models of the container's own
    Source (`_planned_blank_search_models`). Returns ordered (model_id, role) pairs, deduped by model id.
    """
    websearch = os.environ.get("OUROBOROS_WEBSEARCH_MODEL")
    if websearch is None and settings:
        websearch = settings.get("OUROBOROS_WEBSEARCH_MODEL")
    websearch = str(websearch or "").strip()
    ordered: list[tuple[str, str]] = [(measured_model, "agent")]
    for row in _container_review_pool(measured_model, settings):
        ordered.append((row.target_id.strip(), "commit_review_triad"))
    if light_model.strip():
        ordered.append((light_model.strip(), "light_safety_post_task_synthesis"))
    # Only declare a web_search model if web tools are actually available this run. With
    # disable_agent_web (the default), the agent's web tools are blocked, so declaring a
    # web_search role would misrepresent the submission.
    if not disable_agent_web and websearch_backend != "ddgs":
        ordered.extend((model_id, "web_search") for model_id in ([websearch] if websearch else _planned_blank_search_models()))
    deduped: dict[str, str] = {}
    for model_id, role in ordered:
        # Under --all-model the container respells the whole actor. Give the leaderboard
        # one row in the requested spelling, with every role folded into that row.
        if fixed_actor and model_id == fixed_actor:
            model_id = measured_model
        if model_id in deduped:
            if role not in deduped[model_id].split("+"):
                deduped[model_id] = deduped[model_id] + "+" + role
        else:
            deduped[model_id] = role
    return list(deduped.items())


def _planned_blank_search_models() -> list[str]:
    """The models a blank web search Model plans inside the container, as `org/model` ids: the
    recommended legs `search_routes` resolves for the container's Source, which the adapter does not
    forward (Auto). Planned, not observed: which leg answers depends on the container's keys, and this
    reads no host route, credential or Source."""
    from ouroboros.search_routes import resolve_web_search_route

    route = resolve_web_search_route(settings={"OUROBOROS_WEBSEARCH_BACKEND": "auto", "OUROBOROS_WEBSEARCH_MODEL": ""})
    legs = route["legs"] + route["unavailable"]
    return list(dict.fromkeys(leg["model"] if leg["source"] == "openrouter" else f"{leg['source']}/{leg['model']}"
                              for leg in legs if leg["model"]))


def leaderboard_metadata(
    *, agent_name: str, org_name: str, model: str, light_model: str = "",
    disable_agent_web: bool = False, settings: Mapping[str, Any] | None = None,
    websearch_backend: str = "", fixed_actor: str = "",
) -> str:
    lines = [
        "agent_url: https://github.com/razzant/ouroboros",
        f"agent_display_name: {json.dumps(agent_name)}",
        f"agent_org_display_name: {json.dumps(org_name)}",
        "models:",
    ]
    for model_id, role in _effective_helper_models(
        model, light_model, disable_agent_web=disable_agent_web, settings=settings,
        websearch_backend=websearch_backend, fixed_actor=fixed_actor,
    ):
        if "::" in model_id:
            provider, display = model_id.split("::", 1)
        elif "/" in model_id:
            provider, display = model_id.split("/", 1)
        else:
            provider, display = "openrouter", model_id
        lines.append(f"  - model_name: {json.dumps(model_id)}")
        lines.append(f"    model_provider: {json.dumps(provider)}")
        lines.append(f"    model_display_name: {json.dumps(display)}")
        lines.append(f"    model_org_display_name: {json.dumps(provider)}")
        lines.append(f"    role: {json.dumps(role)}")
    not_executable = triad_rows_not_executable_in_container(model, settings)
    if not_executable:
        # A comment, not a key: the leaderboard schema owns metadata.yaml's keys;
        # the typed field lives on run_manifest.json.
        lines.append(f"# triad_rows_not_executable_in_container: {json.dumps(not_executable)}")
    return "\n".join(lines) + "\n"


def validate_methodology(
    *,
    k: int,
    timeout_multiplier: float,
    resource_overrides: list[str],
    setup_timeout_multiplier: float = 1.0,
    build_timeout_multiplier: float = 1.0,
    allow_setup_build_multipliers: bool = False,
    allow_low_k: bool = False,
) -> None:
    if int(k) < 1:
        raise ValueError(f"k must be >= 1 (got {k!r})")
    for m_val in (float(timeout_multiplier), float(setup_timeout_multiplier), float(build_timeout_multiplier)):
        if not (m_val > 0.0 and math.isfinite(m_val)):
            raise ValueError(
                "Timeout multipliers must be finite and > 0 "
                f"(got timeout={timeout_multiplier}, setup={setup_timeout_multiplier}, build={build_timeout_multiplier})"
            )
    if int(k) < 5 and not allow_low_k:
        raise ValueError(
            "Terminal-Bench leaderboard mode requires k >= 5. Pass --allow-low-k for a LOCAL, "
            "non-leaderboard-valid measurement run (e.g. a k=1 first pass)."
        )
    if float(timeout_multiplier) != 1.0:
        raise ValueError("Terminal-Bench leaderboard mode requires timeout_multiplier == 1.0")
    if resource_overrides:
        raise ValueError(f"Terminal-Bench leaderboard mode forbids resource overrides: {resource_overrides}")
    # Harbor's leaderboard static_validation REJECTS non-1.0 agent_setup / environment_build
    # timeout multipliers (the top published submissions leave them null). Default them to 1.0;
    # a non-1.0 value is allowed only for an explicitly-flagged LOCAL, non-leaderboard run.
    if not allow_setup_build_multipliers and (
        float(setup_timeout_multiplier) != 1.0 or float(build_timeout_multiplier) != 1.0
    ):
        raise ValueError(
            "Terminal-Bench leaderboard mode requires agent-setup and environment-build timeout "
            f"multipliers == 1.0 (got setup={setup_timeout_multiplier}, build={build_timeout_multiplier}). "
            "Pass --allow-setup-build-multipliers for a LOCAL, non-leaderboard-valid run."
        )


def report_grade(*, k: int, leaderboard_valid: bool, low_k_floor: int = 5) -> tuple[str, str]:
    """Three-tier honesty grade for a TB run, reusing the existing leaderboard_valid
    vocabulary (NOT a parallel taxonomy):
      - leaderboard_valid : k >= 5 AND every leaderboard gate passed.
      - debug_only        : k == 1 (a single trial — noise, not a measurement).
      - local_low_k       : anything else not leaderboard-valid (1 < k < floor, or
                            k >= 5 with a non-faithful setting like web-on).
    `main` grades an explicit `job_name` `named_job` (or `partial_named_job` when
    reused with stored `config.json` or prior direct trials) with `leaderboard_valid=False`,
    a run from an unclean checkout `unclean_seed` and one that was refused `not_admitted`.
    Returns (grade, human_warning); warning is '' for a leaderboard-valid run.
    """
    if leaderboard_valid:
        return "leaderboard_valid", ""
    if int(k) <= 1:
        return "debug_only", (
            "⚠️ k=1: a SINGLE trial — this is noise, not a measurement. Do NOT cite this "
            "number; use k>=5 with leaderboard-faithful settings for any reported result."
        )
    if int(k) < int(low_k_floor):
        return "local_low_k", (
            f"⚠️ k={k} (< {low_k_floor}): LOCAL low-confidence run, NOT leaderboard-valid — "
            "high variance. Use k>=5 with leaderboard-faithful settings for any reported number."
        )
    # k >= floor but NOT leaderboard-valid: the reason is an off-spec leaderboard setting
    # (agent web, a multiplier, a resource or verifier override), NOT low-k variance — so the
    # warning must NOT claim "k < floor".
    return "local_low_k", (
        f"⚠️ k={k} is >= {low_k_floor} but this run is NOT leaderboard-valid — a leaderboard-faithful "
        "setting is off-spec (agent web enabled / timeout multiplier / resource override / a 4.1 verifier's variables). "
        "Do not report it as a leaderboard number."
    )


_ENV_PASSTHROUGH_FLAGS = ("--ae", "--ve", "--agent-env", "--verifier-env")

# A POSIX-shaped environment variable name. Deliberately stricter than "anything before the
# first `=`": a name is the only part of an `--ae`/`--ve` pair this launcher ever writes down,
# so it must be a NAME, not whatever the shell happened to hand us.
_ENV_NAME_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_]*\Z")


def env_assignment(token: str) -> str:
    """argparse ``type=`` for ``--agent-env`` / ``--verifier-env``: require ``NAME=VALUE``.

    SECURITY, and the reason it is validated HERE rather than downstream: every consumer of these
    tokens splits on the first `=` and treats the left half as a non-secret NAME it may persist
    (`agent_env_keys` / `verifier_env_keys` in `run_manifest.json`), print (the passthrough
    warning) or emit (`redacted_command`'s `NAME=<redacted>`). `"x".split("=", 1)[0]` is `"x"`,
    so a token with NO `=` — exactly what a fat-fingered `--ve $OPENAI_API_KEY` produces — made
    the WHOLE token, credential included, the "name" and put it in the clear in all three places.
    Phase v6.75.0 exists partly to harden secret scrubbing; the scrubber's own input path was
    writing the secret out. A malformed name could also inject control characters into those
    artifacts or produce an unmatchable scrub marker.

    Refusing at the point of parse means the process dies before `ensure_outside_repo`, before
    admission and before any artifact exists. The token is NEVER echoed — it may BE the secret,
    which is also why this raises `ArgumentTypeError` (argparse quotes only our message) rather
    than `ValueError` (argparse would render `invalid env_assignment value: '<token>'`)."""
    name, sep, _value = str(token).partition("=")
    if not sep or not _ENV_NAME_RE.match(name):
        raise argparse.ArgumentTypeError(
            "expected NAME=VALUE with a POSIX environment variable name "
            "([A-Za-z_][A-Za-z0-9_]*) and an explicit '='. The offending token is not echoed: "
            "a token without '=' is usually an expanded credential."
        )
    return str(token)


def agent_env_assignment(token: str) -> str:
    # Harbor saves --ae values in its job files before our installed agent can drop them.
    if env_assignment(token).partition("=")[0] == "OUROBOROS_CONNECTIONS":
        raise argparse.ArgumentTypeError("Harbor cannot use named connections. Omit OUROBOROS_CONNECTIONS.")
    return token


def redacted_command(cmd: list[str]) -> list[str]:
    """The harbor command with agent-/verifier-env VALUES removed.

    Everything THIS LAUNCHER writes to the run root or prints (manifest `official_command`,
    `harbor_command.txt`, stdout) goes through here: `--ve OPENAI_API_KEY=sk-…` names a real
    credential, and a published Harbor artifact tree must not carry it. Only the argv handed
    to the subprocess keeps the values.

    Scope limit, stated because it was previously overstated: this covers our own writes only.
    Harbor persists the values itself into the job directory (see `harbor_command()`), so the
    submission copy still needs the value sweep in `scrub_submission_secrets.py`.

    Defence in depth against a malformed pair: `main()` refuses one at parse time
    (`env_assignment`), but this helper is also callable on an argv assembled elsewhere, and its
    old `token.split("=", 1)[0]` published the WHOLE token as a "name" when there was no `=`.
    Anything that is not a well-formed `NAME=…` is now replaced wholesale, name included."""
    out: list[str] = []
    redact_next = False
    for token in cmd:
        if redact_next:
            name, sep, _value = str(token).partition("=")
            out.append(f"{name}=<redacted>" if sep and _ENV_NAME_RE.match(name) else "<redacted>")
            redact_next = False
            continue
        out.append(token)
        redact_next = token in _ENV_PASSTHROUGH_FLAGS
    return out


def redacted_argv(argv: Sequence[str], assignments: Collection[str]) -> list[str]:
    """This launcher's own argv for its manifest, without the values of the pairs that argparse took from it. A pair is a
    whole token, or all that follows ``--flag=``, however the flag was abbreviated."""
    out = []
    for token in argv:
        flag, _, value = token.partition("=") if token.startswith("--") else ("", "", token)
        if value in assignments:
            token = (f"{flag}=" if flag else "") + value.partition("=")[0] + "=<redacted>"
        out.append(token)
    return out


def _load_job_config(path: pathlib.Path) -> dict:
    """Load a base Harbor JobConfig (JSON, or YAML when PyYAML is available)."""
    text = pathlib.Path(path).read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        import yaml  # optional: only a YAML base config needs it

        loaded = yaml.safe_load(text)
    else:
        loaded = json.loads(text)
    if not isinstance(loaded, dict):
        raise ValueError(f"base job config {path} must be a mapping, got {type(loaded).__name__}")
    return loaded


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into ``base`` (override wins; lists are replaced)."""
    merged = dict(base)
    for key, value in override.items():
        current = merged.get(key)
        merged[key] = _deep_merge(current, value) if isinstance(current, dict) and isinstance(value, dict) else value
    return merged


# Harbor's own default for `-e/--env` when the flag is absent. Recorded (not guessed) so a run that
# leaves the flag off still discloses which backend produced its numbers.
HARBOR_DEFAULT_ENV = "docker"


def effective_harbor_env(harbor_env: str, job_config: Mapping[str, Any] | None = None) -> str:
    """Configured Harbor backend: CLI `--harbor-env` > base config (`import_path`, then `type`) > docker."""
    cli = str(harbor_env or "").strip()
    if cli:
        return cli
    environment = (job_config or {}).get("environment", {})
    if not isinstance(environment, Mapping):
        return ""
    for key in ("import_path", "type"):
        value = environment.get(key)
        if value is not None:
            return value.strip() if isinstance(value, str) else ""
    return HARBOR_DEFAULT_ENV


def harbor_version(harbor_bin: str) -> str:
    """Best-effort version of the harbor binary this run will actually invoke.

    Provenance, not control flow: a number produced by harbor 0.18.0 and one produced by 0.20.0 are
    not interchangeable, and this host deliberately keeps several harbor venvs side by side (TB2.1
    stays pinned at 0.18.0 so published rows keep their harness, while a newer dataset may need a
    newer harbor via --harbor-bin). Any failure — missing binary, non-zero exit, timeout — yields
    "" rather than raising: unknown provenance must not abort a run, it must be visibly unknown."""
    try:
        proc = subprocess.run(
            [str(harbor_bin), "--version"], capture_output=True, text=True, timeout=30, check=False,
        )
    except Exception:
        return ""
    if proc.returncode != 0:
        return ""
    return (proc.stdout or proc.stderr or "").strip().splitlines()[0].strip() if (proc.stdout or proc.stderr).strip() else ""


def submission_subtree(dataset: str) -> tuple[str, str]:
    """Derive ``(family, version)`` for the leaderboard submission tree from the DATASET.

    TB2.1's leaderboard repo files submissions under `submissions/terminal-bench/2.1/…`, which
    was hardcoded here: a run on any other dataset (Harbor-Index) would have been filed under
    the TB2.1 tree — a wrong, silently misleading path. The dataset name carries the identity
    (`<org>/<family>-<major>-<minor>`), so derive it and keep the TB2.1 output byte-identical.
    A name with no trailing version segment yields `(<name>, "")`, and the caller drops the
    empty component. The exact upstream layout for a NON-TB2.1 leaderboard must still be read
    from that leaderboard's own SUBMIT.md before a real submission (see METHODOLOGY.md);
    `--submission-subtree` overrides this derivation when it differs.

    A harbor `@ref` pin is stripped first: the version a run is PINNED to (`@v0.1.0`, `@3`,
    `@sha256:…`) is harbor registry addressing, not part of the leaderboard tree, and leaving it in
    would put a literal `@` in a submission directory name."""
    name = str(dataset or "").split("/")[-1].split("@", 1)[0]
    if dataset in TASK_COUNTS:
        return name, "4.1.0"
    parts = name.rsplit("-", 2)
    if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
        return parts[0], f"{parts[1]}.{parts[2]}"
    return name, ""


def confined_submission_subtree(raw_subtree: str, *, dataset: str) -> list[str]:
    """Validate the leaderboard subtree into CONFINED single path components.

    `submission_root` is checked by `ensure_outside_repo`, but the job directory is DERIVED from
    it — and validating an ancestor does not confine its descendant. `--submission-subtree ../../..`
    (or a family derived from a `--dataset` such as `org/..-2-1`, since `submission_subtree` splits
    the name and does not judge it) walks straight back out of the checked root and writes
    `metadata.yaml` and Harbor's jobs wherever it lands — including inside the Ouroboros
    repository that guard exists to keep out of benchmark output. So the components that are about
    to BE created are what get validated here, before anything is created.

    Each component must be a single safe path component (`safe_benchmark_id` — the same closed rule
    the other launchers already apply to untrusted ids, not a second one): `.`, `..`, empty, and any
    embedded separator are refused rather than normalised away. Absolute and drive-qualified forms
    are refused up front instead of being silently reinterpreted as relative. Backslash and `C:` are
    named explicitly and not left to POSIX intuition: this repository runs a three-OS CI matrix, and
    on Windows `\\` IS a separator and `C:` IS a drive qualifier, so a value that is an inert
    directory name here is a live escape there.
    """
    if raw_subtree:
        field, text = "--submission-subtree", str(raw_subtree)
    else:
        field = "submission subtree derived from --dataset"
        text = "/".join(part for part in submission_subtree(dataset) if part)
    if (
        pathlib.PurePosixPath(text).is_absolute()
        or pathlib.PureWindowsPath(text).drive
        or text.startswith("\\")
    ):
        raise ValueError(f"{field} must be a relative path under the submission root, got: {text!r}")
    parts = [part for part in text.split("/") if part]
    if not parts:
        raise ValueError(f"{field} must name at least one path component, got: {text!r}")
    return [safe_benchmark_id(part, field=field) for part in parts]


def submission_model_component(model: str) -> str:
    """Keep the old provider-model directory when the spelling is reversible."""
    stem = re.sub(r"[^a-z0-9_.-]+", "-", model.lower())[:64].strip("-._")
    # The first dash stands for the slash in provider/model. Reserve a double
    # dash for a digest so a literal label cannot alias a shortened one.
    if "--" in stem or stem.replace("-", "/", 1) != model:
        stem = f"{stem or 'model'}--{sha256(model.encode('utf-8')).hexdigest()[:16]}"
    return safe_benchmark_id(f"ouroboros__{stem}", field="--model")


def _write_agent_job_config(config: HarborCommandConfig) -> tuple[pathlib.Path, dict]:
    """Write the agents[] section of the Harbor JobConfig for `harbor run -c` to
    `config.job_config_path`; return its path and the merged mapping (the one read of a base job
    config).

    The agent MUST be launched through a job config rather than the bare
    `--agent-import-path` flag: the flag path records `agents[0].name = null`
    in the job config, while trials report the runtime class name — and the
    TB2.1 leaderboard static analysis matches `config.agents[].name` against
    the trial-side name, so a null name makes the submission permanently
    invalid ("no matching agent in job config", terminal-bench-2-1#121).
    The name here must stay equal to OuroborosTerminalBenchAgent.name().
    """
    kwargs: dict[str, object] = {
        "ouroboros_model": config.model,
        "ouroboros_light_model": config.light_model or config.model,
        "host_settings_path": str(config.settings_path),
        "task_review_mode": config.task_review_mode or "auto",
        "safety_mode": config.safety_mode,
        "install_timeout_sec": 1200,
        "server_start_timeout_sec": 240,
        "disable_agent_web": bool(config.disable_agent_web),
        "dataset": config.dataset,
        **agent_options(config.dataset),
    }
    if not config.settings_named:
        kwargs["host_settings_named"] = False
    if config.prices:
        kwargs["server_settings"] = config.prices
    # Harbor resumes from these kwargs without the launcher's process environment.
    # Store the fixed recipe, never an operator's free-text catalog in a portable job.
    roster = config.roster()
    if config.pin_all_models:
        pool = review_pool_projection(roster)
        kwargs.update(fixed_review_delivery=pool[0]["delivery"], fixed_review_slots=len(pool),
                      fixed_review_effort=pool[0]["effort"])
    else:
        kwargs["container_roster_sha256"] = sha256(roster.encode("utf-8")).hexdigest()
    if config.allow_subagents:
        kwargs["allow_subagents"] = True
    if config.context_mode:
        kwargs["context_mode"] = config.context_mode
    if config.websearch_backend:
        kwargs["websearch_backend"] = config.websearch_backend
    if effort := config.effort():
        kwargs["reasoning_effort"] = effort
    job_config: dict[str, object] = {
        "agents": [
            {
                "name": "Ouroboros Installed",
                "import_path": AGENT_IMPORT,
                "model_name": harbor_model(config.dataset, config.typed_model or config.model),
                "kwargs": kwargs,
            }
        ]
    }
    base = _load_job_config(config.base_job_config) if config.base_job_config is not None else {}
    if config.override_storage_mb > 0 and effective_harbor_env(config.harbor_env, base) == "runta":
        job_config["environment"] = {"override_storage_mb": int(config.override_storage_mb)}
    job_config = _deep_merge(base, job_config)  # replace the agents list, preserve backend settings
    if config.dataset in TASK_COUNTS:
        check_job_config(job_config)
    if config.job_name and "job_name" not in job_config:
        job_config["job_name"] = config.job_name
    if "job_name" in job_config and harbor_job_dir(config.jobs_dir, job_config) is None:
        raise ValueError(
            f"job_name must be a string staying inside jobs_dir ({config.jobs_dir}), "
            f"got: {job_config.get('job_name')!r}"
        )
    path = config.job_config_path or config.jobs_dir / "agent_job_config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    # A launch's own file is created once and never rewritten; the shared default stays rewritable.
    with path.open("x" if config.job_config_path else "w", encoding="utf-8") as handle:
        handle.write(json.dumps(job_config, indent=2) + "\n")
    return path, job_config


# Model slots this launcher must NOT copy out of the host settings file: the in-container adapter
# (`harbor_installed_agent._container_env`) does not forward them, so a container never sees them.
# Recording them would put a model in the manifest that provably did not assist the run — the same
# class of lie as recording the wrong one, just in the other direction.
_UNFORWARDED_MODEL_SLOT_KEYS = (
    "OUROBOROS_MODEL_VISION", "OUROBOROS_MODEL_CONSCIOUSNESS",
    *SAFETY_RECHECK_KEYS,
)


def resolved_model_slots(config: HarborCommandConfig) -> dict[str, str]:
    """The model slots this run ACTUALLY uses, resolved the way the container resolves them.

    Derived from the assembled ``HarborCommandConfig`` — the very object ``harbor_command()``
    turns into the job config the adapter reads — and never from a settings TEMPLATE or from
    ``--model`` before the ``--all-model`` override has rewritten it. SWE-Pro's manifest once
    named a model that did not run because it snapshotted the template instead of the derived
    settings; a manifest that is merely SILENT about the model (TB's previous state: the model
    existed only in ``argv`` and the disclosure ledger) is the same failure one step quieter,
    because an auditor still cannot reconstruct which model produced the numbers.

    Resolution order mirrors ``harbor_installed_agent._container_env`` exactly: the forwarded
    host env / settings snapshot first, then the job-config kwargs, which are the last word —
    so the recorded main model is the one the adapter pins, not whatever ``OUROBOROS_MODEL``
    happened to sit in the operator's shell. ``ouroboros_model`` also drives the one explicit
    Available-subagent row and both fallback keys in the container. Heavy remains readable in
    old manifests but is no longer an active slot written by a new benchmark run.
    """
    slots = {
        key: value
        for key, value in model_slot_snapshot(config.settings_path if config.settings_named else None).items()
        if key not in _UNFORWARDED_MODEL_SLOT_KEYS
    }
    if config.model:
        slots["OUROBOROS_MODEL"] = config.model
        slots["OUROBOROS_MODEL_FALLBACKS"] = config.model
    if config.light_model:
        slots["OUROBOROS_MODEL_LIGHT"] = config.light_model
    if effort := config.effort():
        slots["OUROBOROS_EFFORT_TASK"] = effort
    return {key: value for key, value in slots.items() if key in ACTIVE_MODEL_SLOT_KEYS}


def augment_manifest(manifest: dict, config: HarborCommandConfig, *, merged_job_config: Mapping[str, Any] | None = None) -> None:
    """Mirror the run's resolved models, container subagents, and review-cycle provenance into the manifest."""
    manifest["model_slots"] = resolved_model_slots(config)
    settings = config.host_settings()
    raw = config.roster(settings) if config.model else _host_roster_raw(settings)
    manifest["available_subagents"] = roster = configured_subagents_dict(parse_configured_subagents(raw)) if raw else {}
    selectable = config.allow_subagents and roster.get("enabled")
    manifest["available_subagents_selectable"] = [r["subagent_id"] for r in roster.get("items", []) if selectable
                                                  and r.get("enabled", True)]
    harness = manifest.setdefault("harness", {})
    harness["profile_evidence"] = "launch_projection_not_effective_environment"
    job_agent_env = {}
    if isinstance(merged_job_config, Mapping):
        agents = merged_job_config.get("agents")
        if isinstance(agents, list) and agents and isinstance(agents[0], Mapping):
            raw_env = agents[0].get("env")
            if isinstance(raw_env, Mapping):
                job_agent_env = {str(k): str(v) for k, v in raw_env.items() if v is not None}
    cli_agent_env = dict(str(item).split("=", 1) for item in config.agent_env)
    harness.update(review_cycles_provenance(settings, {**job_agent_env, **cli_agent_env}))


def harbor_command(config: HarborCommandConfig) -> list[str]:
    return harbor_invocation(config)[0]


def harbor_invocation(config: HarborCommandConfig) -> tuple[list[str], dict[str, Any]]:
    """The harbor argv and the job config its `--config` names, as written here."""
    job_config_path, job_config = _write_agent_job_config(config)
    cmd = [
        config.harbor_bin,
        "run",
        "--config",
        str(job_config_path),
        "--dataset",
        config.dataset,
        "--n-concurrent",
        str(int(config.n_concurrent)),
        "-k",
        str(int(config.k)),
        "--jobs-dir",
        str(config.jobs_dir),
        "--yes",
    ]
    # Optional host pip wheel cache (opt-in via OBO_TB_PIP_CACHE): bind-mount a durable host dir at
    # /opt/ouro-pip-cache in every task container so the per-trial Ouroboros pip install hits cached
    # wheels instead of the network (offline-fast, resilient to mirror drops). Read-write + shared is
    # safe: pip keys wheels by py/platform tag and writes via atomic rename of identical content, so
    # heterogeneous task images and n-concurrent trials populate/reuse one cache without conflict.
    # This is NOT a leaderboard-config field (it's a deploy mount, like --n-concurrent), so it does
    # not affect static_validation. Unset → no --mounts emitted → behavior unchanged.
    pip_cache = os.environ.get("OBO_TB_PIP_CACHE", "").strip()
    if pip_cache:
        cache_dir = ensure_outside_repo(pathlib.Path(pip_cache), repo_root_from_devtools())
        mounts = [{"type": "bind", "source": str(cache_dir), "target": "/opt/ouro-pip-cache"}]
        cmd.extend(["--mounts", json.dumps(mounts)])
    # Execution backend (harbor's own `-e/--env`): emitted only when explicitly chosen; otherwise
    # the argv names no backend.
    if str(config.harbor_env or "").strip():
        cmd.extend(["--env", str(config.harbor_env).strip()])
    # Setup/build timeout multipliers default to 1.0 (Harbor static_validation rejects non-1.0
    # agent_setup / environment_build multipliers). Emit the flags ONLY when an explicit
    # local-only override is set; a leaderboard-valid run leaves them absent (== Harbor default).
    if float(config.setup_timeout_multiplier) != 1.0:
        cmd.extend(["--agent-setup-timeout-multiplier", str(float(config.setup_timeout_multiplier))])
    if float(config.build_timeout_multiplier) != 1.0:
        cmd.extend(["--environment-build-timeout-multiplier", str(float(config.build_timeout_multiplier))])
    # Only the launcher redacts these values. Harbor persists phase environments throughout the job,
    # including config/lock/result files. Use environment references and scrub a copy before sharing
    # (METHODOLOGY.md and scrub_submission_secrets.py).
    for value in config.agent_env:
        cmd.extend(["--ae", value])
    for value in config.verifier_env:
        cmd.extend(["--ve", value])
    for task in config.task_filters:
        cmd.extend(["--include-task-name", task])
    cmd.extend(force_build_flag(config.force_build))
    return cmd, job_config


def harbor_job_dir(jobs_dir: pathlib.Path, job_config: Mapping[str, Any]) -> pathlib.Path | None:
    """`<jobs-dir>/<job_name>`, where Harbor 0.18 writes this job config's job, when `job_name` is
    a string staying inside `jobs_dir` (`safe_join_under`; spaces, Unicode, and jobs-root spellings
    `.` / `""` / `./` / canonical `jobs_dir` path are supported Harbor names). Missing/non-string,
    parent-traversing (`..`, `sub/..`), or escaping names return None."""
    name = job_config.get("job_name")
    if not isinstance(name, str):
        return None
    if ".." in pathlib.PurePosixPath(name).parts or ".." in pathlib.PureWindowsPath(name).parts:
        return None
    base = pathlib.Path(jobs_dir).expanduser().resolve(strict=False)
    if not isinstance(base, pathlib.PureWindowsPath) and (
        pathlib.PureWindowsPath(name).drive or name.startswith("\\")
    ):
        return None
    try:
        path = safe_join_under(base, name)
    except ValueError:
        return None
    parts = pathlib.PurePath(name).parts
    if path == base and parts and not pathlib.Path(name).is_absolute():
        return None
    return path


def _existing_job_state(
    job_dir: pathlib.Path, *, need_fingerprints: bool = True,
) -> tuple[bool, bool, dict[str, str | None] | None]:
    """Return `(has_config, has_prior_trials, fingerprints)` for an operator-named job dir before
    dispatch. Stored `config.json` means Harbor resumes or refuses; prior direct trial results (or
    an unreadable entry/dir) mean only new/changed valid rows may count. An empty/parent dir or
    sibling job-level summaries alone trigger neither. When `need_fingerprints` is False (preview),
    skip hashing and stop as soon as reuse is proved."""
    import hashlib

    if not job_dir.is_dir():
        return False, False, {}
    has_config = (job_dir / "config.json").exists()
    if has_config and not need_fingerprints:
        return True, False, None
    fingerprints: dict[str, str | None] | None = {} if need_fingerprints else None
    has_prior_trials = False
    try:
        for trial, raw in direct_trial_results(job_dir):
            if fingerprints is not None:
                fingerprints[trial] = None if raw is None else hashlib.sha256(raw).hexdigest()
            if raw is None or trial_payload(raw) is not None:
                has_prior_trials = True
                if not need_fingerprints:
                    return has_config, True, None
    except OSError:
        return has_config, True, None
    return has_config, has_prior_trials, fingerprints


def _check_legacy_named_job(
    submission_root: pathlib.Path, subtree: list[str], legacy_component: str,
    jobs_dir: pathlib.Path, job_config: Mapping[str, Any],
) -> None:
    """Do not dispatch an existing explicitly named job as new after a path change."""
    # An absolute name has already been validated against the new jobs directory.
    # The previous directory cannot reinterpret it as a different job.
    if pathlib.Path(job_config["job_name"]).is_absolute():
        return
    # A POSIX name with a colon can have old results; Windows cannot have used such a path.
    if "\0" in legacy_component or (os.name == "nt" and re.search(r'[<>:"|?*\x00-\x1f]', legacy_component)):
        return
    try:
        legacy_jobs_dir = safe_join_under(submission_root, "submissions", *subtree, legacy_component, "job")
        if legacy_jobs_dir == jobs_dir:
            return
        legacy_job = harbor_job_dir(legacy_jobs_dir, job_config)
        if legacy_job is None:
            raise ValueError(f"cannot verify named Harbor job under previous jobs directory {legacy_jobs_dir}")
        # is_dir/exists can hide permission errors. Only absence permits starting over.
        legacy_job.stat()  # A fresh layout has no previous directory to scan.
        try:
            (legacy_job / "config.json").lstat()
        except FileNotFoundError:
            if next(direct_trial_results(legacy_job), None) is None:
                return
    except FileNotFoundError:
        return  # No old job directory.
    except (OSError, RuntimeError) as exc:
        if isinstance(exc, OSError) and exc.errno == ENAMETOOLONG:
            return  # A path the filesystem could not have accepted for the old job.
        raise ValueError(f"cannot verify the previous Harbor job directory: {exc}") from exc
    raise ValueError(
        f"Harbor job name already in use at {legacy_job}. Old directory names can match several models; "
        "check the stored model before resuming, or choose another job_name or submission root for a fresh run"
    )


def _harbor_job_record(
    job_dir: pathlib.Path | None, *, generated: bool, reused: bool, present: bool = True,
) -> dict[str, Any]:
    """Planned or post-dispatch `{job_dir, binding, trials}` attribution record."""
    if job_dir is None or (not present and not reused):
        binding = "unattributed"
    elif reused:
        binding = "reused"
    else:
        binding = "invocation" if generated else "named_job"
    trials = "none" if binding == "unattributed" else ("new_or_changed" if binding == "reused" else "all")
    return {"job_dir": str(job_dir or ""), "binding": binding, "trials": trials}


def attributed_harbor_job(
    job_dir: pathlib.Path | None, *, generated: bool, existed: bool,
    before: Mapping[str, str | None] | None = None,
) -> tuple[pathlib.Path | None, list[tuple[str, bytes]] | None, dict[str, Any]]:
    """The job directory whose trials this run records, if any, the results it counts (None: all
    of the job's, streamed by the ledger) and their scope (`binding`). `before` is the pre-dispatch
    digest map for a reused job (None: unknown, so nothing counts).

    `invocation` — generated name (this invocation's trials); `named_job` — explicit base name
    without stored `config.json` or prior direct trials (overlapping writers cannot be told apart);
    `reused` — stored `config.json` or prior direct trials existed before dispatch (streams direct
    results, keeping only new/changed valid trial payloads and dropping unchanged bytes);
    `unattributed` — directory absent or name missing/non-string/parent-traversing/escaping."""
    import hashlib

    present = bool(job_dir is not None and job_dir.is_dir())
    record = _harbor_job_record(job_dir, generated=generated, reused=existed, present=present)
    counted: list[tuple[str, bytes]] | None = None
    if job_dir is not None and record["binding"] == "reused":
        counted = []
        if before is not None:
            try:
                for trial, raw in direct_trial_results(job_dir):
                    if raw is None:
                        continue
                    if trial in before and before[trial] in (None, hashlib.sha256(raw).hexdigest()):
                        continue
                    if trial_payload(raw) is not None:
                        counted.append((trial, raw))
            except OSError:
                counted = []
    attributed = record["binding"] != "unattributed" and (counted is None or bool(counted))
    return (job_dir if attributed else None), counted, record


def write_disclosure_ledger(
    *, job_dir: pathlib.Path, out_path: pathlib.Path, run_meta: dict,
    results: list[tuple[str, bytes | None]] | None = None,
) -> dict | None:
    """Delegate to ``tb_trial_audit.write_disclosure_ledger`` (poll-stall + anti-cheat lookup screening)."""
    from devtools.benchmarks.terminal_bench.tb_trial_audit import write_disclosure_ledger as _write_ledger

    return _write_ledger(
        job_dir=job_dir, out_path=out_path, run_meta=run_meta, results=results,
    )


def classify_harbor_outcome(ledger: dict | None, returncode: int) -> tuple[str, int]:
    """The typed outcome AND real exit status for a harbor job — from the job's own trials.

    Same class as GAIA's swallowed inspect failure: `harbor run` has no non-zero exit path for a
    job whose trials all ERRORED, so its return code cannot tell a dead job from a scored one
    (2026-07-04: a job wrote 444 trial `result.json` files and zero rewards, and looked healthy).
    Three facts kept apart, only the last being a result:

    ``no_scored_trials``   no trial reached the verifier — an INFRA zero (also covers zero trials).
    ``trials_unverified``  the ledger could not be built, or no job is this dispatch's own evidence
                           (`attributed_harbor_job`), so there is no evidence of a result; fail
                           closed, because unknown success is not success.
    ``completed``          at least one trial carries a numeric reward. An all-zero reward
                           distribution over scored trials is a GENUINE zero and stays `completed`.
    """
    code = int(returncode)
    if code:
        return "harness_nonzero_exit", code
    if not isinstance(ledger, dict):
        return "trials_unverified", 1
    n_trials = int(ledger.get("n_trials") or 0)
    distribution = ledger.get("reward_distribution")
    # `null` is the disclosure ledger's bucket for a trial with no numeric reward, i.e. one the
    # verifier never scored (errored, cancelled before verification, unparseable result).
    unscored = int((distribution or {}).get("null") or 0) if isinstance(distribution, dict) else n_trials
    if n_trials - unscored <= 0 or ledger.get("n_scored_trials") == 0:
        return "no_scored_trials", 1
    return "completed", 0


def _build_arg_parser() -> argparse.ArgumentParser:
    """Every CLI flag this launcher accepts, in one place.

    Extracted from ``main`` purely to keep it under the per-function limit in
    docs/DEVELOPMENT.md. It BUILDS the parser and does nothing else — no parsing, no
    filesystem, no network, nothing that can fail — so it cannot move a failure ahead of the
    admission gate (ADMISSION IS THE OUTER BOUNDARY). ``main`` keeps ``parse_args`` and every
    ``parser.error`` path, because those depend on the PARSED values.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--methodology",
        choices=list(PRESETS),
        help="default tb4.1 (66 tasks). tb4.1-cpu selects 63 tasks. tb2.1 and frontier-harness-v1.1 keep their prior settings.",
    )
    parser.add_argument("--dataset", type=registry_name, default="")
    parser.add_argument("--model", default="", help="measured/declared model; or use --all-model to set every slot")
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--low-k-floor", type=int, default=5, help="k below this is graded local/low-confidence (debug_only at k=1) in report_grade (default 5).")
    parser.add_argument("--n-concurrent", "--n", type=int, default=1)
    parser.add_argument("--task", action="append", default=[], help="optional include-task-name; repeatable")
    parser.add_argument("--safety-mode", default="light", choices=["full", "light", "off"],
                        help="LLM safety mode inside the task container (default light; off disables the LLM safety pass, deterministic guards stay)")
    parser.add_argument("--task-review-mode", default="auto", choices=["off", "auto", "required"],
                        help="in-container task result review mode (default auto, matching product default)")
    parser.add_argument("--context-mode", default="", choices=["", "nano", "low", "max"],
                        help="explicit working-context mode inside the container (nano|low|max)")
    parser.add_argument("--websearch-backend", default="", choices=["", "auto", "ddgs"],
                        help="built-in web_search backend inside the container (ddgs uses zero extra LLM)")
    parser.add_argument("--run-root", default="")
    parser.add_argument("--submission-root", default="")
    parser.add_argument("--settings-path", default="")
    parser.add_argument("--harbor-bin", default="harbor")
    parser.add_argument("--light-model", help="defaults to Main on 4.1, google/gemini-3.5-flash on historical runs")
    parser.add_argument("--reasoning-effort", choices=EFFORT_SCALE, default="")
    add_model_price_option(parser)
    parser.add_argument("--timeout-multiplier", type=float, default=1.0)
    parser.add_argument("--resource-override", action="append", default=[])
    parser.add_argument("--agent-name", default="Ouroboros")
    parser.add_argument("--org-name", default="Ouroboros")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--dry-run", action="store_true", help="write the plan without launching Harbor trials (default)")
    add_force_build_option(parser)
    parser.add_argument("--setup-timeout-multiplier", type=float, default=1.0)
    parser.add_argument("--build-timeout-multiplier", type=float, default=None)
    parser.add_argument(
        "--allow-setup-build-multipliers",
        action="store_true",
        help="LOCAL-only: permit non-1.0 setup/build multipliers (run is NOT leaderboard-valid)",
    )
    parser.add_argument(
        "--allow-low-k",
        action="store_true",
        help="LOCAL-only: permit k<5 (e.g. a k=1 first pass); run is NOT leaderboard-valid",
    )
    parser.add_argument(
        "--disable-agent-web",
        dest="disable_agent_web",
        action="store_true",
        default=None,
        help="block the in-container agent's web/browser tools (default for Terminal-Bench)",
    )
    parser.add_argument(
        "--allow-agent-web",
        dest="disable_agent_web",
        action="store_false",
        help="LOCAL-only: allow the agent's web tools (not a leaderboard run)",
    )
    parser.add_argument(
        "--all-model",
        default="",
        help="convenience: set ALL model slots (incl. review/scope/websearch) to this model",
    )
    parser.add_argument(
        "--review-slots",
        type=int,
        default=1,
        help="number of in-task result reviewers for --all-model (default 1; 3 identical = monoculture, no diversity)",
    )
    parser.add_argument(
        "--review-effort",
        default=REVIEW_EFFORT_AUTO,
        choices=[REVIEW_EFFORT_AUTO, *EFFORT_SCALE],
        help="reasoning effort for the in-task review under --all-model (default auto: top of container effort range)",
    )
    parser.add_argument(
        "--allow-subagents",
        action="store_true",
        help="leave schedule_subagent to the in-container agent (default: withheld on tb2.1, enabled on frontier-harness-v1.1)",
    )
    parser.add_argument(
        "--base-job-config",
        default="",
        help="upstream Harbor JobConfig (json/yaml) to deep-merge UNDER our agents[] block; "
             "every key we do not set is preserved verbatim",
    )
    parser.add_argument(
        "--agent-env",
        action="append",
        default=[],
        type=agent_env_assignment,
        help="KEY=VALUE forwarded to harbor --ae (agent phase); repeatable. THE VALUE IS "
             "PERSISTED: this launcher redacts only the command artifacts it owns, while harbor "
             "writes the pair into its own job config/lock/result files. Before publishing a "
             "submission copy, sweep it with scrub_submission_secrets.py --env-passthrough "
             "KEY=VALUE (see terminal_bench/METHODOLOGY.md)",
    )
    parser.add_argument(
        "--verifier-env",
        action="append",
        default=[],
        type=env_assignment,
        help="KEY=VALUE forwarded to harbor --ve (verifier phase); repeatable. THE VALUE IS "
             "PERSISTED: this launcher redacts only the command artifacts it owns, while harbor "
             "writes the pair into its own job config/lock/result files. Before publishing a "
             "submission copy, sweep it with scrub_submission_secrets.py --env-passthrough "
             "KEY=VALUE (see terminal_bench/METHODOLOGY.md)",
    )
    parser.add_argument(
        "--harbor-env",
        default="",
        help="harbor execution backend passed to its own -e/--env (e.g. docker, modal, daytona). "
             f"Default: unset, i.e. harbor's own default ({HARBOR_DEFAULT_ENV}, the local daemon)",
    )
    parser.add_argument(
        "--submission-subtree",
        default="",
        help="override the derived submissions/<family>/<version> path (default: derived from "
             "--dataset). Must be a relative path of plain components: absolute, drive-qualified "
             "and '..' forms are refused, not normalised",
    )
    parser.add_argument(
        "--allow-dirty-seed",
        action="store_true",
        help="record and proceed with an unclean/unidentifiable seed checkout instead of refusing",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    preset = args.methodology
    implicit_dataset = not (preset or args.dataset)
    args.dataset = args.dataset or (PRESETS[preset] if preset else DEFAULT_DATASET)
    if preset and args.dataset in TASK_COUNTS and PRESETS[preset] != args.dataset:
        parser.error("the chosen methodology conflicts with the pinned Terminal-Bench 4.1 dataset")
    if preset in ("tb4.1", "tb4.1-cpu") and PRESETS[preset] != args.dataset:
        parser.error("use the exact registry dataset of the selected 4.1 methodology")
    tb41 = args.dataset in TASK_COUNTS
    args.methodology = preset or (("tb4.1" if args.dataset == TB41 else "tb4.1-cpu") if tb41 else "tb2.1")
    fh = args.methodology == "frontier-harness-v1.1"
    if args.light_model is None and not tb41:
        args.light_model = "google/gemini-3.5-flash"
    if args.k is None:
        args.k = 4 if fh else 5
    if args.build_timeout_multiplier is None:
        args.build_timeout_multiplier = 2.0 if fh else 1.0
    if args.disable_agent_web is None:
        args.disable_agent_web = not fh
    if fh:
        args.allow_subagents = True
        args.allow_low_k = True
        args.allow_setup_build_multipliers = True
        if not args.websearch_backend:
            args.websearch_backend = "ddgs"

    if args.all_model:
        args.model = args.all_model
        args.light_model = args.all_model
    if not args.model:
        parser.error("either --model or --all-model is required")
    if not args.light_model:
        args.light_model = args.model

    validate_methodology(
        k=args.k,
        timeout_multiplier=args.timeout_multiplier,
        resource_overrides=list(args.resource_override or []),
        setup_timeout_multiplier=args.setup_timeout_multiplier,
        build_timeout_multiplier=args.build_timeout_multiplier,
        allow_setup_build_multipliers=args.allow_setup_build_multipliers,
        allow_low_k=args.allow_low_k,
    )
    if not args.disable_agent_web:
        print(
            "WARNING: --allow-agent-web leaves the agent's web tools ENABLED; this run is NOT "
            "leaderboard-faithful (reward-hacking guard off).",
            file=sys.stderr,
        )
    # Resolved BEFORE anything is written: an escaping subtree must refuse while nothing exists
    # yet (`assert_outside_repo` below is pure; `run_root` materializes only with the manifest).
    subtree = confined_submission_subtree(args.submission_subtree, dataset=args.dataset)

    repo = repo_root_from_devtools()
    run_root = assert_outside_repo(
        pathlib.Path(args.run_root).expanduser() if args.run_root else pathlib.Path.cwd() / (
            "tb41_ouroboros_run" if tb41 else "tb21_ouroboros_run"),
        repo,
    )
    settings_path = caller_settings_path(args.settings_path)
    settings_named = bool(args.settings_path) or fh  # the preset is defined over the host's whole profile
    submission_root = assert_outside_repo(
        pathlib.Path(args.submission_root).expanduser()
        if args.submission_root
        else run_root / "submission",
        repo,
    )
    # The FrontierHarness preset and dataset can be selected independently.
    keep_layout = fh or args.dataset.partition("@")[0] == FRONTIER_HARNESS_DATASET
    legacy_component = f"ouroboros__{args.model.replace('/', '-')}"
    model_dir = legacy_component if keep_layout else submission_model_component(args.model)
    job_dir = safe_join_under(submission_root, "submissions", *subtree, model_dir, "job")
    metadata_path = job_dir.parent / "metadata.yaml"
    # Backend + harness provenance, finalized from the merged job config once admitted (CLI > base
    # job config > Harbor's default) and shared by the manifest and the ledger.
    harbor_env_effective = str(args.harbor_env or "").strip() or ("" if args.base_job_config else HARBOR_DEFAULT_ENV)
    by_the_rules = bool(
        int(args.k) >= 5
        and float(args.timeout_multiplier) == 1.0
        and float(args.setup_timeout_multiplier) == 1.0
        and float(args.build_timeout_multiplier) == 1.0
        and bool(args.disable_agent_web)
        and not list(args.resource_override or [])
        and not (tb41 and args.verifier_env)  # it can replace what a task's own verifier measures against
    )
    leaderboard_valid = by_the_rules and (args.dataset.partition("@")[0] == TB21 or (args.dataset == TB41 and not args.task))
    # D: 3-tier honesty grade + warning, printed on ALL paths (incl. dry-run / command-gen,
    # which returns before --execute) so a low-k run is never silently cited as a measurement.
    report_grade_value, report_grade_warning = report_grade(
        k=int(args.k), leaderboard_valid=leaderboard_valid, low_k_floor=int(args.low_k_floor)
    )
    if tb41 and by_the_rules and not leaderboard_valid:
        report_grade_value, report_grade_warning = "subset", "Only the full, unfiltered 4.1 dataset qualifies for the 4.1 leaderboard."
    if report_grade_warning:
        print(report_grade_warning, file=sys.stderr)
    manifest_path = run_root / "run_manifest.json"
    # Admission is the outermost REFUSAL point and the first side effect: the manifest write below
    # is what materializes `run_root`. Everything that costs or publishes — the leaderboard
    # metadata render, the submission skeleton's CONTENTS, harbor's job config and the
    # `harbor --version` probe — happens INSIDE the finalize seam, so a refused run leaves one
    # directory with the persisted refusal, never a half-built submission tree.
    manifest = admit_benchmark_run(
        manifest_path,
        benchmark="terminal_bench",
        run_root=run_root,
        repo_dir=repo,
        requested_task_ids=list(args.task or []),
        require_clean=not args.allow_dirty_seed,
        argv=redacted_argv(sys.argv if argv is None else [sys.argv[0], *argv], [*args.agent_env, *args.verifier_env]),
        # dataset + official_command are promoted to top-level by benchmark_run_manifest;
        # everything else must go through `extra` (the helper drops unknown top-level keys).
        dataset=args.dataset,
        extra={
            "outcome": "started",
            "methodology": args.methodology,
            "expected_dataset_tasks": TASK_COUNTS.get(args.dataset),
            "harbor_version_pin": HARBOR_VERSION if tb41 else "",
            "k": int(args.k),
            "n_concurrent": int(args.n_concurrent),
            "timeout_multiplier": float(args.timeout_multiplier),
            "setup_timeout_multiplier": float(args.setup_timeout_multiplier),
            "build_timeout_multiplier": float(args.build_timeout_multiplier),
            "resource_overrides": list(args.resource_override or []),
            "disable_agent_web": bool(args.disable_agent_web),
            "allow_subagents": bool(args.allow_subagents),
            "task_review_mode": args.task_review_mode,
            "context_mode": args.context_mode,
            "websearch_backend": args.websearch_backend,
            "all_model": args.all_model or "",
            # The measured models, recorded at ADMISSION so even a refused or crashed run names
            # what it was about to measure. These are post-`--all-model` values (the override
            # above rewrites both), i.e. what actually reaches the harbor job config — the same
            # numbers `model_slots` carries once `augment_manifest` runs.
            "model": args.model,
            "light_model": args.light_model,
            # A fitness for the leaderboard goes on record only with its grounds: a run that was let in, from a clean
            # checkout and with a complete plan, and for 4.1 the trials too. One that ends before that keeps this.
            "leaderboard_valid": False,
            "report_grade": "not_admitted" if leaderboard_valid else report_grade_value,
            "report_grade_warning": report_grade_warning,
            "leaderboard_submission_root": str(submission_root),
            "submission_subtree": "/".join(subtree),
            "metadata_yaml": str(metadata_path),
            "base_job_config": str(args.base_job_config or ""),
            # Harness/backend provenance. `harbor_env` is what was REQUESTED (empty = flag
            # omitted); `harbor_env_effective` is what ran. `harbor_version` is resolved
            # after admission (it shells out) and is "" when the binary could not be
            # interrogated -- visibly unknown, never assumed.
            "harbor_bin": str(args.harbor_bin),
            "harbor_env": str(args.harbor_env or ""),
            "harbor_env_effective": harbor_env_effective,
            # NAMES only -- no value ever enters an artifact THIS launcher writes. Splitting on
            # the first `=` is safe ONLY because `type=env_assignment` already refused any token
            # without one: without that guard a `--ve <expanded-secret>` typo made the whole
            # credential the "name" and persisted it here in the clear.
            "agent_env_keys": [str(item).split("=", 1)[0] for item in (args.agent_env or [])],
            "verifier_env_keys": [str(item).split("=", 1)[0] for item in (args.verifier_env or [])],
            # Typed audit fact, not a string to grep: harbor writes these values into
            # its own job/trial config+lock+result files under the job dir (partially
            # redacted at best, verbatim when the NAME looks non-sensitive), so a
            # submission built from this run MUST be value-scrubbed. See harbor_command().
            "env_passthrough_persisted_by_harbor": bool(
                list(args.agent_env or []) or list(args.verifier_env or [])
            ),
        },
    )
    if leaderboard_valid and not manifest["seed_gate"]["ok"]:  # --allow-dirty-seed let it in
        leaderboard_valid, report_grade_value = False, "unclean_seed"
        report_grade_warning = f"No clean checkout to reproduce this run from ({manifest['seed_gate']['reason']}): not for the leaderboard."
        print(report_grade_warning, file=sys.stderr)
    with finalize_run_manifest(manifest_path, manifest) as final:
        # Rendered FIRST inside the seam (after admission, before the submission
        # skeleton exists): a malformed reviewer panel, or a row the container
        # roster cannot resolve, is a typed refusal recorded on the durable
        # manifest — never a traceback, never a half-built submission tree.
        try:
            host_settings = _host_settings(settings_path, named=settings_named)
            # With a single provider's own key the container's server respells Main, Light and Fallbacks and
            # leaves the other fixed roles and the roster as typed, so one model gets one name in every role:
            # the name that server uses. Harbor's record and the leaderboard keep the one asked for.
            agent_env = dict(item.split("=", 1) for item in args.agent_env or [])
            served_model, served_light = launch_models(args.model, args.light_model, host_settings, os.environ, agent_env)
            prices = job_prices(served_model, args.model_price, host_settings, agent_env)
            if args.all_model:
                fixed_actor = apply_all_model(
                    served_model, review_slots=args.review_slots,
                    review_effort="" if args.review_effort == REVIEW_EFFORT_AUTO else args.review_effort,
                    settings=host_settings,
                )
                manifest["model_slots"] = {
                    key: value for key, value in fixed_actor["model_slots"].items()
                    if key not in _UNFORWARDED_MODEL_SLOT_KEYS
                }
                manifest["available_subagents"] = fixed_actor["available_subagents"]
                manifest["harness"]["fixed_model_actor"] = fixed_actor
                final.checkpoint("fixed_model_actor")
            metadata_text = leaderboard_metadata(
                agent_name=args.agent_name, org_name=args.org_name, model=args.model,
                light_model=args.light_model, disable_agent_web=bool(args.disable_agent_web),
                settings=host_settings, websearch_backend=args.websearch_backend,
                fixed_actor=served_model if args.all_model else "",
            )
            roster = container_subagents_setting(served_model, _host_roster_raw(host_settings))
            require_container_routes({"OUROBOROS_SUBAGENTS": roster})
            # Typed provenance: the configured triad rows this container cannot run —
            # on the manifest, as a metadata comment, and (owner R40) said ONCE, loudly,
            # at admission: the run continues, but the operator must not learn this
            # from the artifacts afterwards.
            not_executable = triad_rows_not_executable_in_container(args.model, host_settings)
            final["triad_rows_not_executable_in_container"] = not_executable
            if not_executable:
                print(
                    "[run_tb] WARNING: the configured review pool carries agent-session rows the "
                    f"task container CANNOT run: {', '.join(not_executable)}. A Terminal-Bench container "
                    "has no harness CLI/daemon and no harness credentials, so these rows are not "
                    "forwarded, not declared as used models, and the container reviews with the "
                    "pool's API seats only. Configure api seats for a submittable run.",
                    file=sys.stderr,
                )
        except (ValueError, OSError, RuntimeError) as exc:
            final.update({
                "outcome": "refused", "exit_code": 1,
                "refusal": {"stage": "leaderboard_metadata", "reason": str(exc), "exit_code": 1},
            })
            print(f"[run_tb] REFUSED: leaderboard metadata cannot be rendered: {exc}", file=sys.stderr)
            return 1
        # One identity per launch, fixed before anything is written: it names this launch's own job
        # config file, its own disclosure ledger and, unless the base job config names the job, the
        # Harbor job itself.
        invocation = generated_job_name()
        harbor_config = HarborCommandConfig(
            dataset=args.dataset,
            model=served_model,
            typed_model=args.model,
            prices=prices,
            k=args.k,
            jobs_dir=job_dir,
            harbor_bin=args.harbor_bin,
            n_concurrent=args.n_concurrent,
            task_filters=list(args.task or []),
            settings_path=settings_path,
            settings_named=settings_named,
            execute=bool(args.execute),
            container_roster=roster,
            pin_all_models=bool(args.all_model),
            light_model=served_light,
            safety_mode=args.safety_mode,
            task_review_mode=args.task_review_mode,
            context_mode=args.context_mode,
            websearch_backend=args.websearch_backend,
            setup_timeout_multiplier=args.setup_timeout_multiplier,
            build_timeout_multiplier=args.build_timeout_multiplier,
            disable_agent_web=bool(args.disable_agent_web),
            allow_subagents=bool(args.allow_subagents),
            override_storage_mb=32768 if fh else 0,
            base_job_config=pathlib.Path(args.base_job_config).expanduser() if args.base_job_config else None,
            agent_env=tuple(args.agent_env or []),
            verifier_env=tuple(args.verifier_env or []),
            harbor_env=args.harbor_env,
            force_build=args.force_build,
            job_config_path=run_root / f"agent_job_config.{invocation}.json",
            job_name=invocation,
            reasoning_effort=args.reasoning_effort,
            preset_effort="max" if fh else "",
        )
        try:
            augment_manifest(manifest, harbor_config)
            cmd, job_config = harbor_invocation(harbor_config)
            generated_job = job_config.get("job_name") == invocation
            if not generated_job and model_dir != legacy_component:
                _check_legacy_named_job(submission_root, subtree, legacy_component, job_dir, job_config)
            # An old named launch repeated verbatim must not silently pay for a fresh 4.1 job.
            if not generated_job and implicit_dataset:
                previous_root = (submission_root if args.submission_root or args.run_root else
                                 pathlib.Path.cwd() / "tb21_ouroboros_run" / "submission")
                previous_tree = confined_submission_subtree(args.submission_subtree, dataset=TB21)
                for component in dict.fromkeys((model_dir, legacy_component)):
                    _check_legacy_named_job(previous_root, previous_tree, component, job_dir, job_config)
        except ValueError as exc:
            final.update({
                "outcome": "refused", "exit_code": 1,
                "refusal": {"stage": "job_config", "reason": str(exc), "exit_code": 1},
            })
            print(f"[run_tb] REFUSED: invalid Harbor job config: {exc}", file=sys.stderr)
            return 1
        augment_manifest(manifest, harbor_config, merged_job_config=job_config)
        job_dir.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text(metadata_text, encoding="utf-8")
        own_job = harbor_job_dir(job_dir, job_config)
        assert own_job is not None
        has_config, has_prior_trials, before = (
            _existing_job_state(own_job, need_fingerprints=bool(args.execute))
            if not generated_job else (False, False, {})
        )
        reused_job = has_config or has_prior_trials
        planned_harbor_job = _harbor_job_record(own_job, generated=generated_job, reused=reused_job)
        if not generated_job:
            # An explicit base job_name can be shared by overlapping writers even on first
            # observation: never claim leaderboard_valid. Named full-run outputs stay available,
            # while leaderboard submission requires a qualifying generated-name run.
            leaderboard_valid = False
            if reused_job:
                report_grade_value = "partial_named_job"
                prefix = (
                    "existing Harbor job config.json found (Harbor resumes matching config or refuses a different one)"
                    if has_config else "existing direct trial results found under this job_name (no stored config.json)"
                )
                named_warning = (
                    f"⚠️ {prefix}: this run's record counts only valid trial results observed to appear or "
                    "change in this named job during the invocation (overlapping writers cannot be told "
                    "apart), a partial named-job observation, NOT leaderboard-valid "
                    "(named full-run outputs remain available, but leaderboard submission requires a "
                    "qualifying generated-name run)."
                )
                report_grade_warning = named_warning
            else:
                named_warning = (
                    "⚠️ explicit operator-selected job_name can be shared by overlapping writers, "
                    "so this run's record is NOT leaderboard-valid (named full-run outputs and image "
                    "flags remain available, but leaderboard submission requires a qualifying "
                    "generated-name run)."
                )
                if report_grade_value == "leaderboard_valid":
                    report_grade_value, report_grade_warning = "named_job", named_warning
                else:
                    report_grade_warning = (
                        f"{report_grade_warning} {named_warning}" if report_grade_warning else named_warning
                    )
            print(named_warning, file=sys.stderr)
        force_build_policy = agent_environment_force_build(args.force_build, job_config)
        harbor_env_effective = effective_harbor_env(args.harbor_env, job_config)
        harbor_version_value = harbor_version(args.harbor_bin)
        manifest["official_command"] = redacted_command(cmd)
        actor = job_config["agents"][0]
        manifest["extra"].update({
            "harbor_version": harbor_version_value,
            "harbor_model": actor["model_name"],
            "reasoning_effort": actor["kwargs"].get("reasoning_effort"),
            "harbor_env_effective": harbor_env_effective,
            "agent_environment_force_build": force_build_policy,
            "harbor_job": planned_harbor_job,
        })
        safe_cmd = shlex.join(redacted_command(cmd))
        (run_root / "harbor_command.txt").write_text(safe_cmd + "\n", encoding="utf-8")
        print(safe_cmd)
        if tb41:
            print(f"[run_tb] {args.methodology}, {actor['model_name']}, effort={actor['kwargs'].get('reasoning_effort') or 'default'}, "
                  f"k={args.k}, {report_grade_value}, Harbor {harbor_version_value or 'unknown'} (pin {HARBOR_VERSION})")
        passthrough_keys = [str(item).split("=", 1)[0]
                            for item in [*(args.agent_env or []), *(args.verifier_env or [])]]
        if passthrough_keys:
            # Names only. Harbor writes these VALUES into its own job/trial config+lock+result
            # files inside the submission tree, so the scrub is not optional on the upload path.
            print(f"[run_tb] WARNING: {len(passthrough_keys)} --ae/--ve value(s) "
                  f"({','.join(sorted(set(passthrough_keys)))}) will be persisted by harbor into the "
                  "job dir. Before ANY upload, scrub a COPY with: scrub_submission_secrets.py --root "
                  "<job_copy> --secrets-from … --env-passthrough NAME=VALUE (one per value above).",
                  file=sys.stderr)
        # The plan is complete, and nothing can fail between its word and the outcome or the checkpoint that carries it.
        claim = {"leaderboard_valid": leaderboard_valid, "report_grade": report_grade_value, "report_grade_warning": report_grade_warning}
        if not args.execute:
            final.update({"outcome": "command_generated", "exit_code": 0, **claim})
            return 0
        by_trials = tb41 and leaderboard_valid
        if by_trials:
            claim = {"leaderboard_valid": False, "report_grade": "incomplete", "report_grade_warning": "There is no record of the trials."}
        # The ledger is empty already in the dispatch checkpoint; it names this invocation's only once written.
        manifest["extra"].update(claim, disclosure_ledger="")
        # Durable before Harbor can spend: a run stopped mid-job still records its command and policy.
        final.checkpoint("harbor_dispatch")
        code = run_harbor(cmd, cwd=repo, env={**os.environ, "PYTHONPATH": str(repo), "HARBOR_TELEMETRY": "0"})
        ledger: dict | None = None
        try:
            harbor_job, counted, final["harbor_job"] = attributed_harbor_job(
                own_job, generated=generated_job, existed=reused_job, before=before,
            )
            # A job this run cannot attribute is no evidence: no ledger, so the outcome fails closed.
            ledger_path = run_root / f"disclosure_ledger.{invocation}.json"
            ledger = None if harbor_job is None else write_disclosure_ledger(
                job_dir=harbor_job,
                results=counted,
                out_path=ledger_path,
                run_meta={
                    "invocation": invocation,
                    "dataset": args.dataset,
                    "k": int(args.k),
                    "task_filters": list(args.task or []),
                    "reasoning_effort": actor["kwargs"].get("reasoning_effort"),
                    "assigned_tasks": list(args.task or []) if all(not any(c in task for c in "*?[]")
                                                                    for task in args.task or []) else [],
                    "n_concurrent": int(args.n_concurrent),
                    "disable_agent_web": bool(args.disable_agent_web),
                    "setup_timeout_multiplier": float(args.setup_timeout_multiplier),
                    "build_timeout_multiplier": float(args.build_timeout_multiplier),
                    "leaderboard_valid": leaderboard_valid,
                    "report_grade": report_grade_value,
                    "report_grade_warning": report_grade_warning,
                    "source_head": manifest["source"].get("head"),
                    "model": args.model,
                    "model_provider_prefix": (actor["model_name"].partition("/")[0] if tb41 else args.model.partition("/")[0] if "/" in args.model else ""),
                    "all_model": args.all_model or "",
                    "harbor_bin": str(args.harbor_bin),
                    "harbor_version": harbor_version_value,
                    "harbor_env_effective": harbor_env_effective,
                    "agent_environment_force_build": force_build_policy,
                    "harbor_job": final["harbor_job"],
                    "harbor_returncode": code,
                },
            )
            if ledger is not None:
                final["disclosure_ledger"] = str(ledger_path)
                final["server_evidence"] = ledger["server_evidence"]
                try:
                    write_json(run_root / "disclosure_ledger.json", ledger)
                except OSError as exc:
                    print(f"[run_tb] latest disclosure ledger alias skipped: {exc!r}", file=sys.stderr)
        except Exception as exc:  # disclosure is best-effort; never mask the harbor result
            print(f"[run_tb] disclosure ledger skipped: {exc!r}", file=sys.stderr)
        # THE STATUS COMES FROM THE TRIALS, NOT FROM HARBOR'S EXIT CODE (see
        # `classify_harbor_outcome`). The raw harness code is kept next to the verdict so an
        # audit never confuses "harbor exited 0" with "the job produced a result".
        outcome, exit_code = classify_harbor_outcome(ledger, code)
        if tb41:
            for field in ("trial_coverage_complete", "accuracy_pct", "hub_accuracy_pct", "n_scored_trials"):
                final[field] = (ledger or {}).get(field)
            if by_trials and ledger:
                final.update({key: ledger["run"][key] for key in ("leaderboard_valid", "report_grade", "report_grade_warning")})
        trials = {
            "n_trials": int((ledger or {}).get("n_trials") or 0),
            "reward_distribution": dict((ledger or {}).get("reward_distribution") or {}),
        } if isinstance(ledger, dict) else {"n_trials": 0, "reward_distribution": {}}
        final.update({"outcome": outcome, "exit_code": exit_code,
                      "harness_exit_code": code, "harbor_trials": trials})
        if outcome != "completed":
            print(f"[run_tb] harbor job did not produce a result: outcome={outcome} "
                  f"harness_exit_code={code} trials={json.dumps(trials)} "
                  f"harbor_job={json.dumps(final.get('harbor_job'))}", file=sys.stderr)
        return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
