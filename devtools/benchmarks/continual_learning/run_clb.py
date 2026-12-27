#!/usr/bin/env python3
"""Launcher wrapper for the EXTERNAL CL-Bench (continual-learning-bench) runner.

CL-Bench (continual-learning-bench.com, arXiv 2606.05661) feeds a system a
STRICTLY SEQUENTIAL stream of task instances and measures continual learning:
a memoryless *stateless* baseline vs a *stateful* rollout where one persistent
system carries state across the whole ordered sequence. For Ouroboros the
carried state is its native MEMORY (scratchpad/knowledge), which is the whole
point of running this bench — so runs go against a LIVE agent with memory ON,
and cross-task parallelism is FORBIDDEN by the bench design.

This wrapper does NOT reimplement the benchmark. The runner, its tasks, its
scoring, and the in-runner Ouroboros adapter (``src/systems/ouroboros/``,
pinned at commit 56764d6 in the run handoff bundle) live in the external
``continual-learning-bench`` repository, which must be obtained separately and
pointed at via ``--runner-path``. The wrapper adds the house launch pattern:

- fresh append-only run root under ``bench_runs/continual_learning/``; an ``--out-dir``
  that already exists is left as it is and gets a subfolder for this launch;
- per-run settings: a fresh install's plus the named choices of
  ``settings_base.json`` and the flags (no key in the on-disk copy; live keys
  travel via child env only);
- a refusal before anything starts when the adapter checkout could not prove its
  server's settings and withheld tools before the first task (``launch_blockers``);
- a ``run_manifest.json`` with provenance + an explicit template-fidelity
  report (which template knobs the pinned external adapter actually enforces);
- normalized ``results.json`` + denominator-preserving ``result_index.jsonl``
  collected from the runner's per-question trace artifacts.

Two observed entrypoints of the external repo are planned and collected; a real
launch takes the first one only (``launch_blockers`` says why):

- ``standard``: ``python run_benchmark.py run <domain> --system ouroboros
  --system-params '{...}' --task.schedule default --runs 1 --max-workers 1
  --no-live-dashboard`` (the adapter METHODOLOGY's "clean path": per-action
  interaction, runner owns the loop, evaluate() once at the end).
- ``bridge``: ``python -m src.systems.ouroboros.run_clbench_bridge_agent ...``
  (one whole Ouroboros agent task per question via the host-side shim; this is
  what produced the reference full40 DB run of 2026-07-01).

Official scoring stays with the external runner/leaderboard scripts; the
normalized results here are audit sidecars, not replacement scoring.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
from typing import Mapping

if __package__ in {None, ""}:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from devtools.benchmarks.common.launch_folder import claim_launch_folder
from devtools.benchmarks.common.manifests import (
    admit_benchmark_run,
    finalize_run_manifest,
    model_slot_snapshot,
    repo_provenance,
    write_json,
)
from devtools.benchmarks.common.run_roots import assert_outside_repo, live_repo_roots, run_root
from devtools.benchmarks.common.secrets import SECRET_KEYS, flat_credential_keys, redacted_env_summary, settings_path
from devtools.benchmarks.common.model_slots import (
    configured_subagents_snapshot,
    declared_review_delivery,
    pin_single_model,
    read_benchmark_settings,
    review_pool_projection,
)
from devtools.benchmarks.common.run_profile import (
    _binding_keys,
    bind_connection_inputs,
    expected_view,
    file_connection_inputs,
    fresh_settings,
    no_web_deviations,
    profile_choices,
    resolved_main_model,
    shipped_template,
    with_no_web_tools,
)
from devtools.benchmarks.continual_learning.results import (
    AUTO_RESOLVED_STATUS as AUTO_RESOLVED_STATUS, DISABLED_TOOLS_KEY, bare_model as _bare_model, collect_results, read_object,
)
from ouroboros.openrouter_attribution import openrouter_base_url
from ouroboros.provider_models import CONNECTIONS_KEY, PROVIDER_ENV_KEYS

REPO = pathlib.Path(__file__).resolve().parents[3]
HERE = pathlib.Path(__file__).resolve().parent

DOMAINS = (
    "database_exploration",
    "exploitable_poker",
    "codebase_adaptation",
    "cohort_studies",
    "blind_spectrum_monitoring",
    "sales_prediction",
)
BRIDGE_PHASES = ("stateless", "stateful_noevo", "stateful_evo")
BRIDGE_MODULE = "src.systems.ouroboros.run_clbench_bridge_agent"
# In-runner Ouroboros adapter subtree + the commit the reference run pinned it at
# (MANIFEST.json of the v6.52.2_full40_db handoff bundle).
ADAPTER_REL = pathlib.Path("src") / "systems" / "ouroboros"
ADAPTER_PINNED_COMMIT = "56764d61afa2860e4893bc14e6229e33fcebf06b"

# Exported like the knobs the adapter is known to read, but whether it writes them into its own
# server's settings file is not visible from here.
_EXPORTED_UNCONFIRMED = (
    "OUROBOROS_REVIEW_MAX_CYCLES", "OUROBOROS_MAX_ROUNDS", "OUROBOROS_TASK_ABS_CEILING_SEC",
    "OUROBOROS_CONTEXT_MODE", "OUROBOROS_MAX_SUBAGENT_DEPTH", "OUROBOROS_STARTER_SKILLS",
    "OUROBOROS_MAIN_WEB_SEARCH",
)
# The ones among them that ``clb_env_campaign_overrides.v6745`` writes into the container's settings.
_PATCHED_INTO_CONTAINER = frozenset({"OUROBOROS_CONTEXT_MODE", "OUROBOROS_MAX_SUBAGENT_DEPTH"})


def _litellm_model(model: str) -> str:
    """Ouroboros ``anthropic/claude-sonnet-4.6`` -> litellm ``openrouter/anthropic/claude-sonnet-4.6``.

    The pinned external adapter only strips an ``openrouter/`` prefix, so this launcher
    supports OpenRouter-routed models; pass a full litellm id to override.
    """
    text = str(model or "").strip()
    return text if text.startswith("openrouter/") else f"openrouter/{text}"


def _is_secret(key: str) -> bool:
    return key == CONNECTIONS_KEY or any(
        token in key.upper() for token in ("API_KEY", "TOKEN", "PASSWORD", "SECRET", "CREDENTIALS"))


def setting_choices(template: dict, *, solve_model: str, evolution: bool, total_budget: float | None,
                    cadence: str = "", effort: str = "", or_provider: str = "") -> dict[str, tuple[object, str]]:
    """``{setting: (value, why)}``: what this run changes in a fresh install, credentials excluded."""
    shipped = shipped_template(HERE / "settings_base.json", template)
    template = dict(template)
    if "OUROBOROS_CONTEXT_MODE" in template:
        # A benchmark template's mode is an explicit choice, never an older install's leftover.
        template.setdefault("OUROBOROS_CONTEXT_MODE_AUTO_LOW", "false")
    named, _withheld = profile_choices(template, "chosen in the settings template", trusted_reasons=shipped)
    pinned = {key: value for key, (value, _why) in named.items()}
    # As many seats as the template's panel has: a rebuilt roster must not shrink the review.
    seats = len(review_pool_projection(named["OUROBOROS_SUBAGENTS"][0])) if "OUROBOROS_SUBAGENTS" in named else 0
    pin_single_model(_bare_model(solve_model), review_slots=seats or 3, target=pinned)
    named = {key: (value, named[key][1] if key in named and named[key][0] == value
                   else "one measured model in every role") for key, value in pinned.items()}

    def flag(key: str, value: object, why: str) -> None:
        if key not in named or named[key][0] != value:
            named[key] = (value, why)

    flag("OUROBOROS_TASK_REVIEW_MODE", "required", "every answer of this benchmark is reviewed before delivery")
    flag("OUROBOROS_POST_TASK_EVOLUTION", "true" if evolution else "false", "--evolution of this run")
    if evolution and cadence:
        flag("OUROBOROS_POST_TASK_EVOLUTION_CADENCE", cadence, "--cadence of this run")
    if effort:
        flag("OUROBOROS_EFFORT_TASK", effort, "--effort of this run")
    if or_provider:
        flag("OUROBOROS_OR_PROVIDER", or_provider, "--or-provider of this run")
    if total_budget is not None:
        flag("TOTAL_BUDGET", float(total_budget), "--total-budget of this run")
    return {**named, **no_web_deviations("the web could hold the benchmark's answers")}


def render_run_settings(base_path: pathlib.Path, run_dir: pathlib.Path, *, solve_model: str,
                        evolution: bool, total_budget: float | None, template: dict | None = None,
                        **flags: str) -> dict:
    """Write ``<run>/_run_settings.json``: a fresh install's settings plus ``setting_choices``.

    It is the run's DECLARED configuration, beside the solve-time tool list the external bridge
    reads; the manifest ``fidelity`` block says how each key reaches the adapter's own server. A
    template's secret-shaped keys are blanked: live keys enter only through the child environment.
    """
    if template is None:
        template = json.loads(pathlib.Path(base_path).expanduser().read_text(encoding="utf-8"))
    settings, _record = fresh_settings(setting_choices(
        template, solve_model=solve_model, evolution=evolution, total_budget=total_budget, **flags))
    settings[DISABLED_TOOLS_KEY] = with_no_web_tools(template.get(DISABLED_TOOLS_KEY) or []).split(",")
    settings.update({key: "" for key in template if _is_secret(key)})
    write_json(run_dir / "_run_settings.json", settings)
    return settings


def _unused_template_keys(template: dict, settings: dict) -> list[str]:
    """Template keys this version of the product has no setting for; they change nothing."""
    return sorted(key for key in template if key not in settings and not key.startswith("_"))


def check_runner(runner: pathlib.Path) -> dict:
    """Presence report for the external runner checkout (nothing is vendored here)."""
    runner = pathlib.Path(runner).expanduser().resolve(strict=False)
    adapter = runner / ADAPTER_REL
    return {
        "path": str(runner),
        "present": runner.is_dir(),
        "run_benchmark_present": (runner / "run_benchmark.py").is_file(),
        "adapter_present": (adapter / "system.py").is_file(),
        "bridge_present": (adapter / "run_clbench_bridge_agent.py").is_file(),
        "adapter_pinned_commit": ADAPTER_PINNED_COMMIT,
    }


# Tracked operator patches whose EFFECT this launcher's provenance block describes, each keyed
# to markers that only the applied patch puts into the ADAPTER checkout (`--runner-path`, the
# external continual-learning-bench tree) — NOT the `--ouroboros-clone` execution seed the
# seed gate binds to; the two are different trees and an operator who patches the wrong one
# gets an honest "unpatched" report. See operator_patches/README.md; a patch renamed there
# must be renamed here in the same commit.
#
# MARKER-UNIQUENESS REQUIREMENT — do not weaken this. Every token below must be something ONLY
# the applied patch writes: its own comment tag, a `def` line, the exact expression it
# introduces. A bare env-var NAME is NOT such a token. The pinned adapter may legitimately
# mention `OUROBOROS_SAFETY_MODE` or `CLBENCH_SOLVE_DISABLED_TOOLS` in a comment or a `-e`
# passthrough list without the patch being applied, and the resulting false positive errs in
# the DANGEROUS direction: the manifest reports `enforced_via_operator_patch` for a run that
# actually executed unenforced. Every token of every file must match, never just one.
SERVER_PROFILE_PATCH = "clb_server_profile.v7149"  # the one a real launch requires
ADAPTER_PATCH_MARKERS: dict[str, dict[str, tuple[str, ...]]] = {
    "clb_docker_runtime_attestation.v6746": {"_docker_launcher.py": (
        "def _attest_runtime(", "self.runtime_attestation")},
    "clb_env_campaign_overrides.v6745": {"_docker_launcher.py": (
        "Operator env overrides (campaign knobs)", "_v = os.environ.get(_k)",
        '"OUROBOROS_SUBAGENTS"):')},
    "clb_host_available_subagents.phase1d": {"_launcher.py": (
        "Canonical benchmark actor bytes are authored by run_clb.py through Phase-1A",
        'OUROBOROS_SUBAGENTS=os.environ.get("OUROBOROS_SUBAGENTS", "")')},
    "clb_disabled_tools_env.v6745": {"run_clbench_bridge_agent.py": (
        "Operator patch 2026-07-23: honor CLBENCH_SOLVE_DISABLED_TOOLS",
        '_os.environ.get("CLBENCH_SOLVE_DISABLED_TOOLS"')},
    SERVER_PROFILE_PATCH: {
        "_run_profile.py": ("def withheld_tools(", "def run_settings(", "def launch_environment(",
                            "def confirm_server(", "file_connection_inputs("),
        "_launcher.py": ("_run_profile.run_settings(self, overrides)",
                         "_run_profile.confirm_server(self, launch_env=self._server._env(), same_host=True)",
                         "self._submit(self.primer, pt)", "self._submit(prompt, self.task_timeout)"),
        "_docker_launcher.py": ("_run_profile.run_settings(self, overrides)",
                                "if not _run_profile.profile_requested():",
                                "_run_profile.launch_environment(env_flags)",
                                "_run_profile.confirm_server(self, launch_env=launch_env)",
                                '"allowed_resources": {"web": False}',
                                '"disabled_tools": _run_profile.withheld_tools()')},
}

# Which adapter module each entrypoint actually executes. The bridge entrypoint runs
# `run_clbench_bridge_agent.py`; `--path standard` (the DEFAULT) goes through
# `run_benchmark.py` -> `system.py` -> `_docker_launcher.submit()`, which hardcodes
# `"disabled_tools": []` until SERVER_PROFILE_PATCH is applied. A marker in a module the chosen
# entrypoint never imports says nothing about the run.
_DISABLED_TOOLS_FORWARDING_ENTRYPOINTS = ("bridge",)


def adapter_patch_probe(runner: pathlib.Path) -> dict:
    """Which tracked operator patches are ACTUALLY present in the adapter checkout.

    The provenance and fidelity blocks used to describe the patched adapter from CONSTANTS —
    "``--docker`` was passed, therefore the attestation hook is there; the adapter is the
    pinned commit, therefore these three knobs are dropped". Both statements are about a tree,
    and the tree is the thing that was never consulted: the adapter subtree is patched (or
    not) by an operator, out of band, per run.

    So the record is DERIVED, by looking for markers the applied patch leaves behind. An
    unreadable or absent adapter file yields ``False``: absent provenance recorded honestly is
    fine, a claimed one that did not happen is not.

    NOTE THE SUBJECT. This probes the ``--runner-path`` ADAPTER subtree (the external
    continual-learning-bench checkout, ``<runner>/src/systems/ouroboros``), NOT the
    ``--ouroboros-clone`` execution seed the seed gate binds to. They are different trees;
    ``adapter_path`` in the returned probe names the one that was read.

    THIS PROBE IS STATIC by design (owner-approved goal: a tree probe). It answers "is the
    patch in this tree", never "did the effect happen at runtime" — which is why the field it
    feeds is named ``runtime_attestation_available``, not ``runtime_attested``.
    """
    adapter = pathlib.Path(runner).expanduser().resolve(strict=False) / ADAPTER_REL
    probe: dict = {"adapter_path": str(adapter), "evidence": "static_source_scan", "patches": {}}
    sources: dict[str, str] = {}
    for filename in {filename for files in ADAPTER_PATCH_MARKERS.values() for filename in files}:
        try:
            sources[filename] = (adapter / filename).read_text(encoding="utf-8")
        except OSError:
            sources[filename] = ""
    for name, files in ADAPTER_PATCH_MARKERS.items():
        probe["patches"][name] = all(marker in sources[filename]
                                     for filename, markers in files.items() for marker in markers)
    return probe


def refuse_live_repo_clone(clone: pathlib.Path) -> pathlib.Path:
    """PURE argument validation: the clone must never be the LIVE repo. Returns it resolved.

    The authority is ``live_repo_roots()`` — the runtime's configured checkout — NOT this
    launcher's own ``REPO``. Comparing against ``REPO`` asked "is this the tree I am executing
    from?", which is the same question only in the development workspace: ship the launcher
    inside a pinned seed and passing that seed as ``--ouroboros-clone``, which is exactly the
    recipe METHODOLOGY prescribes, was refused. The gate's intent is unchanged — a run must
    never be pointed at the live working repo, where it could disturb a running server.

    Deliberately free of any filesystem probe so it can run BEFORE `admit_benchmark_run` —
    "you passed the wrong path" is an argument error with nothing to record, unlike the
    shape probe below, which is a preflight and belongs inside the admitted run.
    """
    resolved = pathlib.Path(clone).expanduser().resolve(strict=False)
    for live in live_repo_roots():
        if resolved == live.expanduser().resolve(strict=False):
            raise SystemExit("--ouroboros-clone must be a dedicated CLONE, never the LIVE repo "
                             f"({live}); the adapter's engines boot throwaway sub-clones from it "
                             "and a benchmark must not touch the tree a running server serves.")
    return resolved


def check_clone(clone: pathlib.Path) -> None:
    """The Ouroboros clone handed to the external adapter must be a real checkout."""
    resolved = refuse_live_repo_clone(clone)
    if not (resolved / "devtools" / "benchmarks" / "common" / "server_runner.py").exists():
        raise SystemExit(f"--ouroboros-clone does not look like an Ouroboros checkout "
                         f"(missing devtools/benchmarks/common/server_runner.py): {resolved}")


_UNCONFIRMED_STATUS = (
    "exported in env; not known here whether the external adapter passes it on or writes another value into its "
    "server's settings file. A file that leaves it out can read as an older install's value")


def _fidelity_report(settings: dict, args: argparse.Namespace,
                     patch_probe: dict | None = None) -> dict:
    """Declared-vs-enforced template knobs, read off the EXECUTION CLONE rather than a constant.

    Four knobs — safety mode, review enforcement, the exact Available-subagents value and the
    solve-time disabled-tools list — are forwarded only by tracked operator patches. Whether
    they are enforced is therefore a fact about the clone this run will execute, not about
    the pinned commit id: on a patched clone the old text understated a run that was actually
    STRICTER than declared, and a
    reader trusting it would discount the numbers. ``patch_probe`` supplies the fact; when it
    is absent (callers that never resolved a runner) every knob falls back to the pinned
    adapter's unpatched behaviour, which is the conservative direction.

    Knobs land under ``enforced_via_operator_patch`` when the patch is present and under
    ``declared_only_pinned_adapter_gap`` when it is not, so a reader can tell what was
    actually in force without inspecting the clone. ``SERVER_PROFILE_PATCH`` closes every gap of
    ``--path standard`` at once: the server starts on this run's own settings file, each task
    carries the tool list, and the adapter compares what is served before it sends the first one.
    """
    disabled = list(settings.get(DISABLED_TOOLS_KEY) or [])
    settings = {**expected_view(settings), DISABLED_TOOLS_KEY: disabled}
    applied = dict((patch_probe or {}).get("patches") or {})
    # ONE marker for the env knobs is CORRECT, not a shortcut: the campaign-override
    # patch adds OUROBOROS_RUNTIME_MODE, OUROBOROS_SAFETY_MODE and OUROBOROS_SUBAGENTS
    # (and the retired review-enforcement key) in one loop/hunk, so they arrive
    # together or not at all. The patch probe includes the new key itself as a marker;
    # an older applied copy is conservatively reported as not enforcing actor purity.
    # The host engine boots a real `IsolatedServer`, so the ordinary scalar env knobs remain
    # effective there whether or not the docker-only patch is applied. The structured actor
    # value is different: IsolatedServer strips inherited runtime env, so it requires the
    # host adapter's explicit settings transport marker below.
    env_knobs_forwarded = (not args.docker) or bool(applied.get("clb_env_campaign_overrides.v6745"))
    subagents_forwarded = (
        bool(applied.get("clb_env_campaign_overrides.v6745"))
        if args.docker
        else bool(applied.get("clb_host_available_subagents.phase1d"))
    )
    # ENTRYPOINT-SPECIFIC. The patch lives in `run_clbench_bridge_agent.py`, which ONLY the
    # bridge entrypoint executes. On the DEFAULT `--path standard` the run goes
    # run_benchmark.py -> system.py -> `_docker_launcher.submit()`, which hardcodes
    # `"disabled_tools": []`; `system.py` never mentions the list at all. Keying purely on the
    # marker therefore filed the knob as ENFORCED on the default path against a patched clone
    # and claimed every declared tool — claude_code_edit included — was excluded from the task
    # contract, for a run whose executed path excluded nothing. Overstating enforcement is the
    # dangerous direction, and it is exactly the class this fix exists to remove.
    tools_forwarded = (bool(applied.get("clb_disabled_tools_env.v6745"))
                       and args.path in _DISABLED_TOOLS_FORWARDING_ENTRYPOINTS)
    enforced: dict = {}
    gap: dict = {}
    _env_status = ("exported in env and applied in-container by operator patch "
                   "clb_env_campaign_overrides.v6745 (docker engine `_overrides`)"
                   if args.docker else
                   "exported in env — effective on the HOST engine path "
                   "(IsolatedServer inherits env)") if env_knobs_forwarded else (
        "exported in env, but the docker engine forwards only an explicit -e list and DROPS "
        "it: operator patch clb_env_campaign_overrides.v6745 is NOT applied in this adapter "
        "checkout")
    # The host adapter's own patch writes "light" into the server's file, and a file wins over the environment.
    safety_hard_set = (not args.docker and applied.get("clb_host_available_subagents.phase1d")
                       and settings.get("OUROBOROS_SAFETY_MODE") != "light")
    (enforced if env_knobs_forwarded and not safety_hard_set else gap)["OUROBOROS_SAFETY_MODE"] = {
        "declared": settings.get("OUROBOROS_SAFETY_MODE"),
        "status": "exported in env, but the host adapter writes light into the server's settings file"
        if safety_hard_set else _env_status,
    }
    unconfirmed: dict = {}
    for key in _EXPORTED_UNCONFIRMED:
        patched = args.docker and env_knobs_forwarded and key in _PATCHED_INTO_CONTAINER
        (enforced if patched else unconfirmed)[key] = {
            "declared": settings.get(key),
            "status": _env_status if patched else _UNCONFIRMED_STATUS,
        }
    gap["OUROBOROS_TASK_REVIEW_MODE"] = {
        "declared": "required",
        "status": "requested in rendered settings and child environment; executing external adapter settings and pre-review output producer are not attested by this launcher",
    }
    _subagents_status = (
        "exported in env and materialized in isolated settings by the host adapter"
        if not args.docker and subagents_forwarded
        else _env_status
    ) if subagents_forwarded else (
        "exported in env, but the selected external adapter does not materialize the "
        "structured value into isolated settings"
    )
    (enforced if subagents_forwarded else gap)["OUROBOROS_SUBAGENTS"] = {
        "declared": settings.get("OUROBOROS_SUBAGENTS"),
        "status": _subagents_status,
    }
    (enforced if tools_forwarded else gap)["CLBENCH_SOLVE_DISABLED_TOOLS"] = {
        "declared": disabled,
        "status": ("exported in env as a comma list and read by operator patch "
                   "clb_disabled_tools_env.v6745 (bridge agent `DISABLED_TOOLS`), so every "
                   "declared tool — including claude_code_edit — is excluded from the task "
                   "contract")
        if tools_forwarded else
        ((f"exported in env as a comma list, but this run uses --path {args.path} "
          "(run_benchmark.py -> system.py -> _docker_launcher.submit, which hardcodes "
          "disabled_tools=[]); operator patch clb_disabled_tools_env.v6745 patches "
          "run_clbench_bridge_agent.py, which that entrypoint never executes")
         if applied.get("clb_disabled_tools_env.v6745") else
         ("exported in env as a comma list; operator patch clb_disabled_tools_env.v6745 is NOT "
          "applied in this clone, so the pinned adapter submits tasks WITHOUT disabled_tools "
          "(no claude_code_edit exclusion)")),
    }
    profile_applied = bool(applied.get(SERVER_PROFILE_PATCH)) and args.path == "standard"
    if profile_applied:
        served = ("in the settings file the server starts on; the adapter sends no task unless the server "
                  f"serves it (operator patch {SERVER_PROFILE_PATCH})")
        enforced = {key: {**row, "status": served} for key, row in {**enforced, **gap, **unconfirmed}.items()}
        enforced[DISABLED_TOOLS_KEY]["status"] = (
            f"sent with every task (operator patch {SERVER_PROFILE_PATCH})" if not args.evolution else
            f"sent with every benchmark task (operator patch {SERVER_PROFILE_PATCH}); evolution tasks, which the "
            "server creates itself, do not carry it")
        gap, unconfirmed = {}, {}
    return {
        # STATIC availability of each tracked patch in the `--runner-path` ADAPTER checkout —
        # NOT a claim that any of them ran. The full probe (adapter_path, evidence) is recorded
        # separately at `extra.adapter_operator_patches`; METHODOLOGY §6 names both.
        "adapter_operator_patches": applied,
        "adapter_operator_patches_evidence": "static_source_scan",
        "enforced_via_operator_patch": enforced,
        "declared_only_pinned_adapter_gap": gap,
        "exported_but_not_confirmed": unconfirmed,
        "enforced_via_runner_interface": {
            "model_slots": _bare_model(args.model) + " (every active slot)",
            "OUROBOROS_MAX_WORKERS": int(settings.get("OUROBOROS_MAX_WORKERS") or 1),
            "OUROBOROS_POST_TASK_EVOLUTION": settings.get("OUROBOROS_POST_TASK_EVOLUTION"),
            "OUROBOROS_EFFORT_TASK": (
                f"{args.effort} (task effort via env; when the generated Auto reviewer is used, "
                "it defaults to the runtime's effort ceiling)"
            ),
            "OUROBOROS_OR_PROVIDER": args.or_provider,
            "TOTAL_BUDGET": settings.get("TOTAL_BUDGET"),
            # Same test as the three knobs above: the pinned adapter hard-sets `advanced`, but
            # `clb_env_campaign_overrides.v6745` lets an exported value WIN. Stating the
            # constant on a patched clone naming a different mode would misreport the run.
            "OUROBOROS_RUNTIME_MODE": (
                f"{settings.get('OUROBOROS_RUNTIME_MODE')} (this run's settings file)" if profile_applied else
                f"{settings.get('OUROBOROS_RUNTIME_MODE')} (exported; operator patch "
                "clb_env_campaign_overrides.v6745 lets the export override the adapter's "
                "hard-set 'advanced')"
                if applied.get("clb_env_campaign_overrides.v6745") and settings.get("OUROBOROS_RUNTIME_MODE")
                else "advanced (hard-set by the adapter; template must stay 'advanced')"
            ),
            "memory": "shared memory_mode on every solve task; one persistent server per stateful rollout",
        },
    }


def _print_fidelity_warnings(fidelity: dict) -> None:
    for key, info in fidelity.get("declared_only_pinned_adapter_gap", {}).items():
        print(f"[clb] WARNING: template knob {key} is DECLARED but not enforced by the pinned "
              f"external adapter — {info['status']}", file=sys.stderr)
    if unconfirmed := fidelity.get("exported_but_not_confirmed"):
        print(f"[clb] note: exported, but this launcher cannot confirm the server uses: {', '.join(unconfirmed)}",
              file=sys.stderr)


def launch_blockers(args: argparse.Namespace, patches: Mapping[str, bool],
                    clone: pathlib.Path | None) -> dict[str, str]:
    """``{reason: what to do}``: why this launch could not prove its profile before the first task.

    The external runner starts the servers and sends the tasks, so the proof is the adapter's to make.
    What its saved source (``operator_patches/``) does not carry is refused here, before anything is
    started: a warning would let a no-web run spend with the web open. ``--evolution`` is no reason to
    refuse: it is an experiment of its own, and ``experiment`` says which of its tasks keep the web."""
    blockers: dict[str, str] = {}
    if args.path == "bridge":
        blockers["bridge_transport_not_installed"] = (
            "the bridge agent answers only through the remote_work skill, which Ouroboros no longer installs into a "
            "fresh data root; use --path standard --no-resume")
    elif not args.no_resume:
        blockers["conversation_resume_not_supported"] = (
            "with resume the adapter sends only the latest observation and leaves the earlier turns to the server, "
            "which no longer replays them; add --no-resume")
    if not patches.get(SERVER_PROFILE_PATCH):
        blockers["adapter_without_server_profile_patch"] = (
            "this adapter neither starts its server on the run's settings file nor withholds the web tools from a "
            f"task; apply operator_patches/{SERVER_PROFILE_PATCH}.patch to --runner-path (operator_patches/README.md)")
    if clone is not None and not (clone / "devtools" / "benchmarks" / "common" / "run_profile.py").is_file():
        blockers["clone_without_run_profile"] = (
            "the adapter checks its server with common/run_profile.py of --ouroboros-clone, which has none; "
            "use a clone of this launcher's version")
    return blockers


def served_profiles(run_dir: pathlib.Path) -> dict:
    """What each server of this run served before its first task, as the adapter's check recorded it.

    One row per engine root under ``runner_state``. A root without a readable record is a refusal
    too: the check ended before it could confirm that server."""
    unread = {"available": False, "mismatches": [], "refuse": ["server_not_observed"]}
    servers = {root.name: read_object(root / "server_observation.json") or unread
               for root in sorted((pathlib.Path(run_dir) / "runner_state").glob("obo_*"))}
    rows = list(servers.values()) or [unread]
    return {"available": all(row.get("available") is True for row in rows),
            "mismatches": sorted({str(item["key"]) for row in rows for item in row.get("mismatches") or []}),
            "refuse": sorted({str(reason) for row in rows for reason in row.get("refuse") or []}),
            "servers": servers}


def _provider_env() -> dict[str, str]:
    """This process's environment without live-runtime settings and secrets, plus the provider keys a run may use."""
    env = {
        key: value for key, value in os.environ.items()
        if not key.startswith(("OUROBOROS_", "USE_LOCAL_"))
        and not any(token in key.upper() for token in ("API_KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIALS"))
    }
    # A saved key travels with its endpoint; an environment key owns its region and plan.
    saved = file_connection_inputs(read_benchmark_settings(settings_path()))
    allowed = flat_credential_keys((), True, saved)
    for kind, key in PROVIDER_ENV_KEYS.items():
        if key not in SECRET_KEYS:
            continue
        if os.environ.get(key, "").strip():
            env[key] = os.environ[key]
        elif key in allowed and saved.get(key):
            inputs = bind_connection_inputs(env, saved, keys={key, *_binding_keys(kind)})
            if key in inputs:
                env.update({name: str(value) for name, (value, _) in inputs.items()})
    base = env.get("OPENROUTER_BASE_URL", "").strip().rstrip("/")
    if base and base != openrouter_base_url().rstrip("/") and env.pop("OPENROUTER_API_KEY", None):
        print("not used: OPENROUTER_API_KEY: the server uses its built-in OpenRouter endpoint", file=sys.stderr)
    return env


def _sanitized_child_env(run_dir: pathlib.Path, settings: dict, args: argparse.Namespace,
                         *, provider_env: dict[str, str] | None = None) -> dict:
    """Child env for the external runner: strip live-runtime/secret env, add the knobs the
    adapter observes, resolve provider keys env-first (never printed)."""
    disabled = settings.get(DISABLED_TOOLS_KEY) or []
    # What the document means, not only what it spells out: the adapter's own file may leave a key out.
    settings = expected_view(settings)
    env = _provider_env() if provider_env is None else dict(provider_env)
    env.update({
        "OUROBOROS_BENCH_CLONE": str(pathlib.Path(args.ouroboros_clone).expanduser().resolve(strict=False)),
        # Adapter sidecar ledgers + engine run roots (obo_clbench_*/obo_dockerclbench_*)
        # land INSIDE this run dir instead of the default ~/cl_bench_runs.
        "OUROBOROS_BENCH_RUNS_ROOT": str(run_dir / "runner_state"),
        # Read by SERVER_PROFILE_PATCH: the file every server of this run starts on.
        "CLBENCH_RUN_SETTINGS": str(run_dir / "_run_settings.json"),
        "OUROBOROS_EFFORT_TASK": args.effort,
        "OUROBOROS_TOTAL_BUDGET": str(float(settings.get("TOTAL_BUDGET") or 0.0)),
        "OUROBOROS_TASK_REVIEW_MODE": "required",
        DISABLED_TOOLS_KEY: disabled if isinstance(disabled, str) else ",".join(disabled),
    })
    # The adapter observes these through its environment (``_fidelity_report`` says which reach its server).
    for _knob in ("OUROBOROS_SAFETY_MODE", "OUROBOROS_RUNTIME_MODE", "OUROBOROS_CONTEXT_MODE_AUTO_LOW",
                  "OUROBOROS_MAX_WORKERS", "OUROBOROS_SUBAGENTS", *_EXPORTED_UNCONFIRMED):
        _val = settings.get(_knob)
        if _val not in (None, ""):
            env[_knob] = str(_val)
    if args.or_provider:
        env["OUROBOROS_OR_PROVIDER"] = args.or_provider
    return env


def experiment(args: argparse.Namespace) -> dict[str, str]:
    """Which of the two experiments this launch is, and how far its web prohibition reaches."""
    if not args.evolution:
        return {"name": "memory", "web_tools_withheld_from": "every task the adapter sends"}
    return {
        "name": "self_evolution",
        "web_tools_withheld_from": "the benchmark's own tasks and the primer",
        "web_tools_kept_by": "evolution tasks, which the server creates itself between instances",
        "server_checked": "before its first task; an absorbed evolution restarts it on code it changed",
        "comparable_with": "other self_evolution runs only",
    }


def _system_params(settings: dict, args: argparse.Namespace) -> dict:
    return {
        "model": _litellm_model(args.model),
        "engine": "ouroboros",
        "mode": "stateful",
        "docker": bool(args.docker),
        "docker_image": args.docker_image,
        "resume": not args.no_resume,
        "ouroboros_repo": str(pathlib.Path(args.ouroboros_clone).expanduser().resolve(strict=False)),
        "evolution": bool(args.evolution),
        "cadence": args.cadence,
        "max_workers": int(settings.get("OUROBOROS_MAX_WORKERS") or 1),
        "task_timeout_sec": int(args.task_timeout_sec),
    }


def build_planned_argv(args: argparse.Namespace, settings: dict, run_dir: pathlib.Path,
                       runner_python: str) -> list[list[str]]:
    """The exact external-runner invocation(s), from the runner's observed interface."""
    if args.path == "standard":
        argv = [
            runner_python, "run_benchmark.py", "run", args.domain,
            "--system", "ouroboros",
            "--system-params", json.dumps(_system_params(settings, args), sort_keys=True),
            "--task.schedule", args.schedule,
            "--runs", str(args.runs),
            "--max-workers", str(args.instance_workers),
            "--no-live-dashboard",
        ]
        return [argv]
    plans: list[list[str]] = []
    for phase in args.phases.split(","):
        phase = phase.strip()
        if phase not in BRIDGE_PHASES:
            raise SystemExit(f"unknown bridge phase {phase!r}; choose from {BRIDGE_PHASES}")
        argv = [
            runner_python, "-m", BRIDGE_MODULE,
            "--domain", args.domain,
            "--phases", phase,
            "--num-instances", str(args.num_instances),
            "--model", _litellm_model(args.model),
            "--ouroboros-repo", str(pathlib.Path(args.ouroboros_clone).expanduser().resolve(strict=False)),
            "--result-dir", str(run_dir / "traces"),
            "--task-timeout-sec", str(args.task_timeout_sec),
            "--max-workers", str(int(settings.get("OUROBOROS_MAX_WORKERS") or 1)),
            "--cadence", args.cadence,
        ]
        if args.memory_instruction:
            argv += ["--memory-instruction", args.memory_instruction]
        if args.run_index is not None:
            argv += ["--run-index", str(args.run_index)]
        if phase == "stateless" and args.instance_workers > 1:
            argv += ["--concurrency", str(args.instance_workers)]
        if args.docker:
            argv += ["--docker", "--docker-image", args.docker_image]
        plans.append(argv)
    return plans


# ------------------------------------------------------------------------ main
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Ouroboros on CL-Bench via the EXTERNAL continual-learning-bench runner "
                    "(obtain separately; nothing is vendored here).")
    parser.add_argument("--runner-path", default=os.environ.get("CLBENCH_RUNNER_PATH", ""),
                        help="path to the external continual-learning-bench checkout "
                             "(must contain run_benchmark.py and src/systems/ouroboros/)")
    parser.add_argument("--runner-python", default="",
                        help="python interpreter with the runner's deps (default: <runner>/.venv/bin/python "
                             "if present, else the current interpreter)")
    parser.add_argument("--ouroboros-clone", default=os.environ.get("OUROBOROS_BENCH_CLONE", ""),
                        help="dedicated Ouroboros CLONE for the adapter's isolated servers (NEVER the live repo)")
    parser.add_argument("--settings", default=str(HERE / "settings_base.json"))
    parser.add_argument("--out-dir", default="",
                        help="run root (default: fresh bench_runs/continual_learning/<ts>); one that already "
                             "exists is left as it is, and this launch gets its own attempt_* subfolder")
    parser.add_argument("--path", default="standard", choices=["standard", "bridge"],
                        help="standard = run_benchmark.py per-action clean path (adapter METHODOLOGY go-forward); "
                             "bridge = run_clbench_bridge_agent whole-question path (reference full40 run shape)")
    parser.add_argument("--domain", default="database_exploration", choices=DOMAINS)
    parser.add_argument("--model", default="",
                        help="solve model, litellm or bare OpenRouter id (default: settings OUROBOROS_MODEL)")
    parser.add_argument("--schedule", default="default",
                        help="standard path --task.schedule (default = canonical schema_drift schedule)")
    parser.add_argument("--runs", type=int, default=1,
                        help="standard path rollout seeds (leaderboard grade needs 5; 1 = smoke)")
    parser.add_argument("--phases", default="stateless,stateful_noevo",
                        help="bridge path conditions, comma-separated in run order "
                             f"(choices per phase: {', '.join(BRIDGE_PHASES)})")
    parser.add_argument("--num-instances", type=int, default=40, help="bridge path question count (full DB = 40)")
    parser.add_argument("--run-index", type=int, default=None,
                        help="bridge path per-seed question-shuffle index (None == CC baseline order)")
    parser.add_argument("--memory-instruction", default="tools", choices=["", "generic", "tools"],
                        help="bridge path memory nudge; 'tools' was the reference run's A/B winner")
    parser.add_argument("--instance-workers", type=int, default=1,
                        help="runner-level parallelism (standard --max-workers / bridge stateless --concurrency). "
                             "MUST stay 1 for anything stateful: cross-task order is the benchmark.")
    parser.add_argument("--allow-parallel-baseline", action="store_true",
                        help="explicitly allow --instance-workers>1 (stateless baseline arm only; "
                             "each worker boots its own container — watch disk)")
    parser.add_argument("--docker", dest="docker", action="store_true", default=True,
                        help="run the agent inside Docker (leak-proof: task+DB stay host-side; default)")
    parser.add_argument("--no-docker", dest="docker", action="store_false")
    parser.add_argument("--docker-image", default="clbench-ouroboros:dev")
    parser.add_argument("--no-resume", action="store_true",
                        help="standard path: disable within-question conversation-resume chaining "
                             "(required: this Ouroboros replays no earlier turn)")
    parser.add_argument("--evolution", action="store_true",
                        help="run the separate self_evolution experiment: post-task self-evolution on (OFF by "
                             "default). The benchmark's own tasks still go without the web tools; the evolution tasks "
                             "the server creates keep them, so its numbers are not the memory experiment's")
    parser.add_argument("--cadence", default="every_n:1", help="post-task evolution cadence (with --evolution)")
    parser.add_argument("--effort", default="", help=(
        "task reasoning effort (default: settings OUROBOROS_EFFORT_TASK or low); "
        "the Auto reviewer defaults to the runtime's effort ceiling"))
    parser.add_argument("--or-provider", default="", help="OpenRouter provider routing (default: settings OUROBOROS_OR_PROVIDER)")
    parser.add_argument("--task-timeout-sec", type=int, default=900)
    parser.add_argument("--total-budget", type=float, default=None,
                        help="isolated-server TOTAL_BUDGET (default: settings TOTAL_BUDGET)")
    parser.add_argument("--allow-dirty-seed", action="store_true",
                        help="run even when the EXECUTION seed — the --ouroboros-clone the adapter boots "
                             "its agent servers from — is dirty or its git identity is unreadable (default: "
                             "fail closed). The escape is recorded in the manifest; a dirty seed makes the "
                             "run's provenance irreproducible and NOT submittable.")
    parser.add_argument("--dry-run", action="store_true", help="write manifest + rendered settings + planned argv, spend nothing")
    parser.add_argument("--collect-only", default="",
                        help="skip launching; (re)normalize results in an EXISTING run dir")
    args = parser.parse_args(argv)

    if args.collect_only:
        results = collect_results(pathlib.Path(args.collect_only).expanduser())
        print(json.dumps(results, indent=2))
        return 0

    # --- PURE argument validation / local derivation (everything before admission) ------
    # Strict-sequential guard: the bench design forbids cross-task parallelism. Only the
    # per-instance-independent stateless baseline may fan out, and only on explicit opt-in.
    if args.instance_workers > 1:
        if not args.allow_parallel_baseline:
            raise SystemExit("--instance-workers>1 requires --allow-parallel-baseline: CL-Bench task order is "
                             "STRICTLY SEQUENTIAL (only the stateless baseline arm may run instances in parallel).")
        if args.path == "standard":
            raise SystemExit("--instance-workers>1 is stateless-baseline-only, but the standard path always "
                             "runs mode='stateful' — a parallel stateful run would break the strict-sequential "
                             "contract. Use --path bridge --phases stateless for the parallel baseline.")
        non_stateless = [ph.strip() for ph in args.phases.split(",") if ph.strip() and ph.strip() != "stateless"]
        if non_stateless:
            raise SystemExit(f"--instance-workers>1 allows ONLY stateless phases; drop {non_stateless} "
                             "or run them in a separate sequential invocation.")
    if args.ouroboros_clone:
        # Pure path comparison only; the checkout-shape probe is a preflight and runs after
        # admission, so its refusal leaves a durable record.
        execution_clone = refuse_live_repo_clone(pathlib.Path(args.ouroboros_clone))
    elif not args.dry_run:
        raise SystemExit("--ouroboros-clone (or $OUROBOROS_BENCH_CLONE) is required for a real run")
    else:
        args.ouroboros_clone = "(unset)"
        execution_clone = None

    out = pathlib.Path(args.out_dir).expanduser() if args.out_dir else run_root("continual_learning")
    # Confine against EVERY checkout this run touches, not just the launcher's own. Validating
    # only against REPO let admission artefacts land inside the execution clone — the very seed
    # whose cleanliness the gate is about to attest — which both pollutes it and can make the
    # seed dirty. ASSERT, not ensure: ``claim_launch_folder`` alone creates it, once every check has passed.
    for authority in (REPO, execution_clone):
        if authority is not None:
            out = assert_outside_repo(out, authority)
    requested_root, out = out, claim_launch_folder(out)
    if out != requested_root:
        print(f"[clb] {requested_root} already exists and is left as it is; this launch is in {out}", file=sys.stderr)
    manifest_path = out / "run_manifest.json"
    if args.path == "bridge":
        requested = [f"{args.domain}:q{i:03d}" for i in range(args.num_instances)]
    else:
        requested = [f"{args.domain}:{args.schedule}:run{r}" for r in range(args.runs)]

    # --- ADMISSION -----------------------------------------------------------------------
    # The seed gate is bound to the EXECUTION clone — the checkout the adapter actually boots
    # its agent servers from (`--ouroboros-clone`) — not to this launcher's own checkout. The
    # two are different trees by construction (the clone may never be the live repo), so
    # gating REPO let a DIRTY execution seed pass whenever the launcher happened to be clean:
    # the run's numbers came from code the manifest never described. The launcher's own
    # provenance is recorded ALONGSIDE it, never instead of it.
    manifest = admit_benchmark_run(
        manifest_path,
        benchmark="continual_learning",
        run_root=out,
        # dry-run without a clone has no execution seed; the launcher checkout stands in and
        # `seed_gate_target` records which tree the verdict is about.
        repo_dir=execution_clone if execution_clone is not None else REPO,
        requested_task_ids=requested,
        require_clean=not args.allow_dirty_seed,
        metadata={
            "argv": sys.argv if argv is None else [sys.argv[0], *argv],
            "dataset": "continual-learning-bench (external)",
            "settings_path": str(out / "_run_settings.json"),
            # Both engines start their server on that file, never on this process's environment.
            "settings_authoritative_env": True,
            "output_paths": {"traces": str(out / "traces"), "runner_state": str(out / "runner_state"),
                             "results": str(out / "results.json")},
            "timeout_sec": args.task_timeout_sec,
            "extra": {
                "domain": args.domain,
                "requested_out_dir": str(requested_root),
                "experiment": experiment(args),
                "path": args.path,
                "phases": args.phases if args.path == "bridge" else "",
                "schedule": args.schedule if args.path == "standard" else "default",
                "runs": args.runs if args.path == "standard" else 1,
                "num_instances": args.num_instances if args.path == "bridge" else None,
                "docker": bool(args.docker),
                "evolution": bool(args.evolution),
                "memory": "ouroboros_native_shared (persistent server per stateful rollout; "
                          "conversation reset at question boundaries — memory, not ICL)",
                "strict_sequential": {
                    "instance_workers": args.instance_workers,
                    "note": "cross-task order is strictly sequential by bench design; "
                            "OUROBOROS_MAX_WORKERS is a WITHIN-task subagent pool, not cross-task parallelism",
                },
                "allow_dirty_seed": bool(args.allow_dirty_seed),
                "seed_gate_target": ("execution_clone" if execution_clone is not None
                                     else "launcher_checkout_dry_run"),
                "execution_clone": str(execution_clone) if execution_clone is not None else "",
                # `runtime_attestation_path` is NOT claimed here. On the docker path it is a
                # fact about the ADAPTER checkout (is the operator patch applied?), and a
                # filesystem probe may not run before `admit_benchmark_run`. It is derived
                # post-admission and attached to the retained manifest, next to `fidelity`.
                "report_grade": "local_low_seed" if (args.runs < 5 or args.path == "bridge") else "leaderboard_shape",
            },
        },
    )

    # --- POST-ADMISSION: preflight, settings rendering, the external runner ---------------
    with finalize_run_manifest(manifest_path, manifest) as final:
        settings_template = json.loads(pathlib.Path(args.settings).expanduser().read_text(encoding="utf-8"))
        try:
            declared_review_delivery(settings_template.get("OUROBOROS_SUBAGENTS"))
        except ValueError:
            final.update({"outcome": "refused", "exit_code": 1,
                          "refusal": {"stage": "settings_template", "reason": "invalid_subagents", "exit_code": 1}})
            print("[clb] invalid OUROBOROS_SUBAGENTS in the settings template", file=sys.stderr)
            return 1
        # The launcher's own provenance is a GIT SUBPROCESS probe. Evaluated in the admission
        # call's argument list it would have run before the seam was even entered (Python
        # evaluates arguments first) — the same shape phase P1 was blocked on. It is attached
        # to the RETAINED manifest here instead, which `finalize_run_manifest` writes.
        manifest["extra"]["launcher_provenance"] = repo_provenance(REPO)
        args.model = args.model or str(settings_template.get("OUROBOROS_MODEL") or "")
        args.effort = args.effort or str(settings_template.get("OUROBOROS_EFFORT_TASK") or "low")
        args.or_provider = args.or_provider or str(settings_template.get("OUROBOROS_OR_PROVIDER") or "")
        if not args.model:
            raise SystemExit("no solve model: pass --model or set OUROBOROS_MODEL in the settings template")
        # With one direct provider's key the server respells some roles alone, so every role and the record
        # get that name here. The docker engine hands its container the OpenRouter key and no other.
        provider_env = _provider_env()
        keys = {key: value for key, value in provider_env.items() if not args.docker or key == "OPENROUTER_API_KEY"}
        args.model = resolved_main_model(_bare_model(args.model), {}, {}, keys)
        if args.evolution and args.path == "bridge" and "stateful_evo" not in args.phases:
            print("[clb] note: --evolution on the bridge path only takes effect in the stateful_evo phase",
                  file=sys.stderr)

        runner_report = check_runner(pathlib.Path(args.runner_path or "."))
        if not args.runner_path or not runner_report["present"] or not (
                runner_report["run_benchmark_present"] if args.path == "standard" else runner_report["bridge_present"]):
            message = (
                "external runner not found/incomplete at "
                f"{runner_report['path'] or '(unset)'} — the continual-learning-bench repo is REQUIRED and is "
                "NOT vendored in this repository. Obtain it separately; its Ouroboros adapter "
                f"(src/systems/ouroboros/, pinned commit {ADAPTER_PINNED_COMMIT[:7]}) ships in the run handoff "
                "bundle under bench-config/external-adapters/ouroboros/. See README.md."
            )
            if not args.dry_run:
                final.update({"outcome": "refused", "exit_code": 1,
                              "refusal": {"stage": "external_runner", "reason": "runner_missing",
                                          "exit_code": 1}})
                raise SystemExit(message)
            print(f"[clb] WARNING (dry-run): {message}", file=sys.stderr)
        if execution_clone is not None:
            check_clone(execution_clone)

        choices = {"solve_model": args.model, "evolution": args.evolution, "total_budget": args.total_budget,
                   "cadence": args.cadence, "effort": args.effort, "or_provider": args.or_provider}
        rendered = render_run_settings(pathlib.Path(args.settings), out, template=settings_template, **choices)
        manifest["settings_source"] = {
            **fresh_settings(setting_choices(settings_template, **choices))[1],
            "template_keys_without_a_setting": _unused_template_keys(settings_template, rendered)}
        manifest["server_observation"] = {"available": False, "reason": "no server was started", "servers": {}}
        # RE-SNAPSHOT the slots from the settings the engines are actually handed. Admission
        # declared this path, but the file did not exist yet at that moment. The launcher's own
        # environment describes neither engine: a container gets a fresh one, and
        # `_sanitized_child_env` keeps the inherited model slots from the host engine.
        rendered_path = out / "_run_settings.json"
        manifest["model_slots"] = model_slot_snapshot(rendered_path, env_overrides=False)
        manifest["available_subagents"] = configured_subagents_snapshot(
            rendered_path,
            env_overrides=False,
        )
        runner_python = args.runner_python
        if not runner_python:
            venv_python = pathlib.Path(runner_report["path"]) / ".venv" / "bin" / "python"
            runner_python = str(venv_python) if venv_python.exists() else sys.executable
        plans = build_planned_argv(args, rendered, out, runner_python)
        patch_probe = adapter_patch_probe(pathlib.Path(runner_report["path"]))
        fidelity = _fidelity_report(rendered, args, patch_probe)
        _print_fidelity_warnings(fidelity)
        blockers = launch_blockers(args, patch_probe["patches"], execution_clone)
        child_env = (_sanitized_child_env(out, rendered, args, provider_env=provider_env)
                     if args.ouroboros_clone != "(unset)" else provider_env)

        # Late facts on the RETAINED manifest: the finalization seam writes this same dict.
        manifest["official_command"] = plans[0]
        manifest["harness"] = {"external_runner": runner_report, "entrypoint": args.path,
                               "planned_invocations": plans,
                               "settings_template": str(pathlib.Path(args.settings).expanduser()),
                               "settings_derived": str(rendered_path)}
        # NAME THE FACT YOU HAVE. This is a TREE probe (owner-approved goal): it establishes
        # that the attestation hook is PRESENT in the adapter checkout the run will execute,
        # which is not the same claim as "attestation ran" — a dry run establishes it without a
        # container ever starting. The field is therefore `runtime_attestation_available`, and
        # the enforcement itself still lives where it belongs: the hook fails the run closed on
        # skew / unreachable runtime / unknown commit, before any paid task.
        hook_available = bool(patch_probe["patches"]["clb_docker_runtime_attestation.v6746"])
        manifest["extra"].update({
            "solve_model": _litellm_model(args.model),
            "fidelity": fidelity,
            "launch_blockers": blockers,
            "adapter_operator_patches": patch_probe,
            "runtime_attestation_path": (
                ("docker engine: operator_patch clb_docker_runtime_attestation.v6746 "
                 "(DockerOuroborosEngine._attest_runtime, post-health, pre-solve)"
                 if hook_available else
                 "NONE: the docker engine never calls IsolatedServer._wait_ready() and operator "
                 "patch clb_docker_runtime_attestation.v6746 is NOT applied in the "
                 "--runner-path ADAPTER checkout (not the --ouroboros-clone seed) — "
                 "THIS RUN IS UNATTESTED")
                if args.docker else
                "host engine: IsolatedServer._wait_ready()"
            ),
            "runtime_attestation_available": (not args.docker) or hook_available,
            "runtime_attestation_evidence": (
                "static_source_scan of the --runner-path adapter checkout" if args.docker
                else "in-tree IsolatedServer._wait_ready (no operator patch involved)"),
            "provider_env_present": redacted_env_summary(child_env),
        })
        if args.docker and not hook_available:
            print("[clb] WARNING: docker path with NO runtime attestation hook — operator patch "
                  "clb_docker_runtime_attestation.v6746 is not applied in "
                  f"{patch_probe['adapter_path']}; the run's provenance records this honestly "
                  "rather than claiming a check that did not run.", file=sys.stderr)

        if args.dry_run:
            for reason, remedy in blockers.items():
                print(f"[clb] WARNING (dry-run): a real launch is refused, {reason}: {remedy}", file=sys.stderr)
            final.update({"outcome": "dry_run", "exit_code": 0})
            print(json.dumps({"run_root": str(out), "experiment": experiment(args)["name"],
                              "planned_invocations": plans, "fidelity": fidelity,
                              "launch_blockers": blockers}, indent=2))
            return 0
        if blockers:
            final.update({"outcome": "refused", "exit_code": 1, "refusal": {
                "stage": "launch_path", "reason": "server_profile_not_provable", "blockers": list(blockers),
                "exit_code": 1}})
            raise SystemExit("[clb] nothing was started: " + "; ".join(
                f"{reason}: {remedy}" for reason, remedy in blockers.items()))

        # Durable before anything is spent: a run stopped halfway still says what it started.
        manifest["server_observation"]["reason"] = "the run ended before its servers' records were read"
        final.checkpoint("runner_dispatch")
        rc = 0
        for plan in plans:
            proc = subprocess.run(plan, cwd=runner_report["path"], env=child_env)
            rc = proc.returncode or rc
            if proc.returncode != 0:
                print(f"[clb] runner invocation failed rc={proc.returncode}: {' '.join(plan[:4])} ...",
                      file=sys.stderr)
                break
        served = manifest["server_observation"] = served_profiles(out)
        collect_results(out)
        outcome = "runner_failed" if rc else "refused" if served["refuse"] else "completed"
        if served["refuse"]:  # the runner may exit 0 although its adapter sent such a server no task
            rc = rc or 1
            final["refusal"] = {"stage": "server_observation", "refuse": served["refuse"], "exit_code": int(rc),
                                "reason": "served_settings_mismatch" if served["available"] else "server_not_observed"}
            print("[clb] not every server of this run was confirmed to serve its settings: "
                  + ", ".join(served["refuse"]), file=sys.stderr)
        final.update({"outcome": outcome, "exit_code": int(rc)})
        print(f"[clb] run root: {out}")
        return rc


if __name__ == "__main__":
    raise SystemExit(main())
