"""Shared configuration: paths, locked settings lifecycle and mode-aware writes.
Defaults, scales, model slots, routes and limits live in sibling leaves and are
re-exported here: one import surface for settings knowledge.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import pathlib
import re
import sys
from typing import Any, Callable, Mapping, Optional, Sequence  # noqa: F401

from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock
from ouroboros.context_mode_compat import (
    VALID_CONTEXT_MODES, normalize_and_persist_context_mode_compat, normalize_context_mode, owner_declared_low,
)
from ouroboros.platform_layer import pid_lock_acquire as _compat_pid_lock_acquire, pid_lock_release as _compat_pid_lock_release
from ouroboros.provider_models import fallback_candidate_targets, local_only_review_route_env, migrate_model_value, resolve_model_target, review_model_uses_local as review_model_uses_local  # noqa: F401
from ouroboros.secret_masking import strip_masked_secrets
from ouroboros.runtime_mode_policy import runtime_mode_at_least
from ouroboros.settings_launch_inputs import LAUNCH_LIST_KEYS, layered_list, list_layer_key
from ouroboros.settings_defaults import (
    CLAUDEXOR_STARTUP_WAIT_SEC, CLAUDEXOR_STARTUP_POLL_SEC,  # noqa: F401
    CLAUDEXOR_ADMISSION_WAIT_SEC, CLAUDEXOR_ADMISSION_POLL_SEC,  # noqa: F401
    ENDPOINT_AUTHORED_SETTINGS, ENDPOINT_WRITTEN_SETTINGS, ENDPOINT_WRITERS,  # noqa: F401
    FINALIZATION_GRACE_DEFAULT_SEC,  # noqa: F401
    OPENROUTER_DEFAULTS,  # noqa: F401
    OPENROUTER_REVIEW_DEFAULTS,  # noqa: F401
    OWNER_STOP_OUTER_CAP_SEC,  # noqa: F401
    RETIRED_COMMA_LIST_SETTING_KEYS,  # noqa: F401
    RETIRED_SETTING_KEYS,  # noqa: F401
    RETIRED_SETTING_SUCCESSORS, REVIEW_POOL_MIGRATED_SETTING_KEYS, REVIEW_POOL_MIGRATION_CLASS_LINE,  # noqa: F401
    retired_setting_keys_notice,  # noqa: F401
    SETTINGS_DEFAULTS,  # noqa: F401
    GITHUB_LOCAL_REVISION, legacy_github_blank,
    EXPLICIT_BLANKS_KEY, EXPLICIT_BLANK_KEYS, explicit_blank_choices, store_explicit_blanks,
    SAVED_CHOICE_SETTINGS, SETTINGS_KEYS_NOT_EXPORTED_TO_ENV, unauthored_saved_choices,  # noqa: F401
    SUPERVISOR_LIVENESS_DEADLINE_DEFAULT_SEC,  # noqa: F401
    _DISK_AUTHORED_SETTINGS,  # noqa: F401
    settings_env_keys,  # noqa: F401
)
from ouroboros.settings_scales import (
    EFFORT_SCALE, EFFORT_RANGE_KEYS, EFFORT_FORMAT_KEY, normalize_effort_document, OPTIONAL_BOUND_LEGACY, UNLIMITED,  # noqa: F401
    PROMPT_CACHE_TTL_SCALE, defaults_for_settings_document, monthly_sum, optional_bound_value, OPTIONAL_VALUE_KEYS, document_optional_value, unchosen_saved_document,  # noqa: F401
    REVIEW_POOL_DEFAULT_EFFORT,  # noqa: F401
    VALID_RUNTIME_MODES, VALID_SUBAGENTS_MODES, mode_word, normalize_subagents_mode, normalize_task_review_mode,  # noqa: F401
    VALID_SAFETY_MODES,  # noqa: F401
    _RUNTIME_MODE_RANK,  # noqa: F401
    _SAFETY_MODE_RANK,  # noqa: F401
    clamp_effort_to,  # noqa: F401
    effort_one_step_down,  # noqa: F401
    effort_rank,  # noqa: F401
    normalize_runtime_mode,  # noqa: F401
    normalize_safety_mode,  # noqa: F401
    resolve_effort,  # noqa: F401
    resolve_prompt_cache_ttl,  # noqa: F401
)
from ouroboros.model_slots import (
    MODEL_ACCOUNTS_KEY,
    MODEL_CONTEXT_WINDOWS_KEY,
    MODEL_PROCESSING_PREFERENCES_KEY,
    normalize_model_role_options,
    role_tier_document,
    _LEGACY_SLOT_RENAMES,  # noqa: F401
    ResolvedModelTarget,  # noqa: F401
    _main_model,  # noqa: F401
    _parse_model_list,  # noqa: F401
    get_consciousness_model,  # noqa: F401
    get_fallback_models,  # noqa: F401
    get_heavy_model,  # noqa: F401
    get_image_input_mode,  # noqa: F401
    get_light_model,  # noqa: F401
    get_safety_model,  # noqa: F401
    get_vision_model,  # noqa: F401
    migrate_legacy_slot_keys,  # noqa: F401
    parse_fallback_chain,  # noqa: F401
)
from ouroboros.review_model_routes import (
    _exclusive_direct_remote_provider_env,  # noqa: F401
    adaptive_quorum,  # noqa: F401
    resolved_review_model_target,  # noqa: F401
)
from ouroboros.runtime_limits import (
    ARTIFACT_COMPRESSION_TIMEOUT_SEC, EXTERNAL_PLATFORM_UPDATE_TIMEOUT_SEC, WORKER_SPAWN_GRACE_SEC,  # noqa: F401
    GIT_READ_CAPTURE_TIMEOUT_SEC,  # noqa: F401
    VERIFICATION_CMP_TIMEOUT_SEC,  # noqa: F401
    WORKER_READY_WINDOW_SEC,  # noqa: F401
    WORKER_READY_MAX_ATTEMPTS, WORKER_READY_CEILING_SEC,  # noqa: F401
    CHILD_RESUME_CONFIRM_WAIT_SEC,  # noqa: F401
    SUPERVISOR_EVENT_BATCH_MAX_EVENTS, SUPERVISOR_EVENT_BATCH_MAX_SEC, BUDGET_PROJECTION_RETRY_SEC,  # noqa: F401
    SUPERVISOR_EVENT_TAKE_MAX_EVENTS,  # noqa: F401
    SUPERVISOR_BRIDGE_STOP_CHECK_SEC,  # noqa: F401
    EXTENSION_STREAM_CHUNK_BYTES,  # noqa: F401
    EXTENSION_CHILD_CLEANUP_GRACE_SEC, LAUNCHER_STOP_GRACE_SEC, SERVER_GRACEFUL_SHUTDOWN_TIMEOUT_SEC,  # noqa: F401
    RESTART_NOTICE_SAVE_WAIT_SEC, RESTART_NOTICE_SAVE_POLL_SEC,  # noqa: F401
    NESTED_SETTLEMENT_MARGIN_SEC, STOP_ADMISSION_DRAIN_SEC, REPO_WRITER_DRAIN_SEC,  # noqa: F401
    NETWORK_WAIT_NOTE_INTERVAL_SEC, NETWORK_WAIT_BACKOFF_START_SEC, NETWORK_WAIT_BACKOFF_MAX_SEC,  # noqa: F401
    TCP_KEEPALIVE_IDLE_SEC, TCP_KEEPALIVE_INTERVAL_SEC, TCP_KEEPALIVE_PROBE_COUNT,  # noqa: F401
    EXTENSION_STREAM_METADATA_BYTES,  # noqa: F401
    WS_RELAY_BURST, WS_RELAY_REFILL_PER_SEC,  # noqa: F401
    MCP_TASK_SESSION_CLOSE_WAIT_SEC, MCP_TASK_SESSION_RETURN_WAIT_SEC, MCP_TASK_SESSION_IDLE_POLL_SEC,  # noqa: F401
    MCP_BROWSER_GUARD_READ_SEC, MCP_BROWSER_GUARD_LINE_BYTES, MCP_BROWSER_GUARD_WORKERS,  # noqa: F401
    MCP_BROWSER_GUARD_PENDING, MCP_STDIO_STDERR_TAIL_BYTES, MCP_STDIO_STDERR_NOTE_BYTES,  # noqa: F401
    CLAUDEXOR_MODEL_POLL_INTERVAL_SEC, CLAUDEXOR_OPERATOR_STOP_TIMEOUT_SEC,  # noqa: F401
    CLAUDEXOR_STOP_EXIT_WAIT_SEC, BODY_MAINTENANCE_INTERVAL_SEC,  # noqa: F401
    IDLE_LEASE_MAX_SEC,  # noqa: F401
    MAX_ACTIVE_SUBAGENTS_HARD_CAP, MAX_SUBAGENT_DEPTH_HARD_CAP,  # noqa: F401
    WAKE_DEFAULT_SEC,  # noqa: F401
    _bounded_positive_int_setting,  # noqa: F401
    _clamped_number_setting,  # noqa: F401
    WAKE_RETRY_MAX_SEC, get_bg_wakeup_max_sec, get_bg_wakeup_min_sec,  # noqa: F401
    get_claudexor_harness_install_timeout_sec,  # noqa: F401
    get_claudexor_quota_refresh_timeout_sec,  # noqa: F401
    get_consciousness_autonomy,  # noqa: F401
    get_consciousness_daily_usd,  # noqa: F401
    get_consciousness_max_tasks,  # noqa: F401
    get_finalization_grace_sec,  # noqa: F401
    get_direct_turn_stop_wait_sec,  # noqa: F401
    get_llm_transport_read_timeout_sec,  # noqa: F401
    get_max_active_subagents_per_root,  # noqa: F401
    get_max_subagent_depth,  # noqa: F401
    get_max_workers,  # noqa: F401
    get_onboarding_snapshot_timeout_sec,  # noqa: F401
    get_post_task_evolution_budget_usd,  # noqa: F401
    get_model_substitution_redos,  # noqa: F401
    get_restart_drain_max_sec,  # noqa: F401
    get_safety_call_timeout_sec,  # noqa: F401
    get_settings_document_lock_timeout_sec,  # noqa: F401
    get_safety_max_tokens,  # noqa: F401
    get_search_code_wall_sec, get_supervisor_liveness_deadline_sec,  # noqa: F401
    get_task_abs_ceiling_sec, get_max_rounds,  # noqa: F401
    explicit_execution_timeout_sec, _CURRENT_TASK_CEILING,  # noqa: F401
    resolve_task_execution_timeout_sec as _resolve_task_execution_timeout_sec,
    get_task_idle_timeout_sec, get_vision_caption_timeout_sec,  # noqa: F401
    get_ui_translation_timeout_sec, get_websearch_timeout_sec,  # noqa: F401
)
from ouroboros.update_channels import UPDATE_SETTINGS_DEFAULTS, normalize_update_channel  # noqa: F401

# Physical safety budgets, not test-value judgments or kernel-enforced quotas.
TEST_WORKER_PEAK_RSS_BYTES = 1024**3  # Provisional 1 GiB; loaded P0 observed 690 MiB/worker.
HOST_MEMORY_RESERVE_FRACTION = 0.10  # Kept out of every physical-memory admission for the OS and other work.
TEST_PROCESS_SAMPLE_SEC = 1.0  # Poll latency; allocations between samples can outrun the stop.
TEST_PROCESS_TOKEN_SCAN_SEC = 5.0  # Detached members are found by token this often; the scan reads every environment.


def resolve_task_execution_timeout_sec(task: dict, *, global_ceiling=_CURRENT_TASK_CEILING) -> Optional[float]:
    """The leaf's bound arithmetic with this facade's (patchable) configured ceiling."""
    if global_ceiling is _CURRENT_TASK_CEILING:
        global_ceiling = get_task_abs_ceiling_sec()
    return _resolve_task_execution_timeout_sec(task, global_ceiling=global_ceiling)


# Paths. resolve_*() is the per-call form of the constants below, which freeze the env at first
# import: a writer that must follow isolation applied AFTER its import (an isolated test, a child
# whose OUROBOROS_* env landed late) resolves per call (the hermeticity class of issue #455).


from ouroboros import launch_roots as _launch_roots  # noqa: E402 — the one derivation of the launch tuple

resolve_app_root, resolve_data_dir = _launch_roots.app_root, _launch_roots.data_dir


def resolve_repo_dir() -> pathlib.Path:
    return _launch_roots.configured_roots().repo_dir


def resolve_port_file(data_dir=None, *, hosting_data_dir=None) -> pathlib.Path:
    """The main-server port file of ``data_dir`` (default: the hosting root). ``OUROBOROS_PORT_FILE``
    relocates only the root this process hosts (``hosting_data_dir``, default ``resolve_data_dir()``),
    so an inspected foreign root (a task drive, another installation) keeps its ``state/server_port``."""
    hosting = pathlib.Path(hosting_data_dir if hosting_data_dir is not None else resolve_data_dir())
    root = hosting if data_dir is None else pathlib.Path(data_dir)
    override = os.environ.get("OUROBOROS_PORT_FILE", "").strip()
    if override and (root == hosting or os.path.realpath(root) == os.path.realpath(hosting)):
        return pathlib.Path(override)
    return root / "state" / "server_port"


HOME = pathlib.Path.home()
APP_ROOT, REPO_DIR, DATA_DIR, SETTINGS_PATH, PID_FILE, PORT_FILE = _launch_roots.configured_roots()

# Settings pin + write guards: SSOT settings_integrity; re-exported for config.X imports.
from ouroboros import deployment_policy as _deployment_policy, settings_integrity as _settings_integrity  # noqa: E402
SETTINGS_INTEGRITY_ENV = _settings_integrity.SETTINGS_INTEGRITY_ENV
SettingsIntegrityError = _settings_integrity.SettingsIntegrityError
from ouroboros.settings_integrity import (  # noqa: E402, F401 — public config read seam
    runtime_setting, runtime_settings, runtime_environ, selection_settings, task_settings_scope,
)

RESTART_EXIT_CODE = 42
PANIC_EXIT_CODE = 99
AGENT_SERVER_PORT = 8765


def _guard_live_settings_write() -> None:
    _settings_integrity.guard_live_settings_write(SETTINGS_PATH, HOME)


# Claudexor control-plane contract, checked at handshake so an old daemon is a typed
# lane refusal rather than a mid-run schema surprise.
CLAUDEXOR_PROTOCOL_MAJOR: int = 3
# The TRANSPORT floor: the lowest engine that serves the READ-ONLY lane, which sends no `execution` block at all.
# 3.2.0 schema-accepts every field that lane does send (verified live: the body comes back with only the fake-root
# error, never a field error), and a read-only run is already scoped by Claudexor's ordinary envelope. Keeping the
# floor AT the oldest serving engine is the owner's explicit decision — it lets an older daemon keep read-only
# delegation instead of losing the lane; a floor set to the newest daemon anyone happens to run is not conservative,
# it is an outage (3.2.1 here refused the operator's own 3.2.0 engine and took read-only delegation down with it).
CLAUDEXOR_MIN_VERSION: str = "3.2.0"
# The MARKER floor: the oldest engine whose SCHEMA ACCEPTS `execution.delegated`, which is
# the only delegated-lane question a version can answer honestly. Measured: `RunExecution`
# is `.strict()` and has no `delegated` key below 3.3.0, so the field is a 400 (live against
# the running 3.2.0 daemon, which names `/execution/delegated` in `fieldErrors`) and the run
# never starts. Refusing here turns a certain failure into a typed one before a token is
# spent — the only work this number does. It cannot be a probe either: the marker is nested
# under `execution` while the catalog lists TOP-LEVEL keys, and the one behavioural probe is
# to send it, which on an engine that accepts it STARTS THE RUN.
#
# It is NOT the floor for a BOUNDARY existing. It used to be, pinned at 3.3.2 (macOS
# Seatbelt), and a version standing in for "a boundary was applied" lies in both directions:
# Claudexor's `docs/DELEGATED_CONFINEMENT.md` says the mechanism is macOS-only, so a build
# declares the same number on a host where it applies nothing — and a version describes a
# BUILD, never what THIS attempt did. That question goes to the attempt record
# (`gateways.claudexor.attempt_containment`), and a run reporting no mechanism is DISCLOSED,
# not refused: the child already holds a shell here, so the step to "shell plus token" does
# not buy a lane-wide refusal (AGENTS.md "Disclose instead of forbid"). Two gates, two
# questions, no overlap; bands: docs/DELEGATED_ADMISSION.md.
CLAUDEXOR_DELEGATED_MARKER_MIN_VERSION: str = "3.3.0"
# Engine floor for the delegated ``workspaceRoot`` field (#362 stable-target routes).
CLAUDEXOR_DELEGATED_WORKSPACE_ROOT_MIN_VERSION: str = "3.8.1"
CLAUDEXOR_MODEL_TURN_STATE_MIN_VERSION: str = "3.10.4"  # active-turn request field (`llm_claudexor.py` docstring)
CLAUDEXOR_EPHEMERAL_SCOPE_MIN_VERSION: str = "3.3.7"  # `scope.ephemeral` for host-minted roots (`delegate_registration_policy`)
# The same on a sticky thread: its lane needs an engine that sweeps unregistered namespaces (Claudexor C6, 5.1.0).
CLAUDEXOR_EPHEMERAL_THREAD_MIN_VERSION: str = "5.1.0"
# A scoped trust answer whose ``source`` tells a missing record from a written one (``ensure_full_access``).
CLAUDEXOR_TRUST_SOURCE_MIN_VERSION: str = "5.1.0"


# Boot-time runtime-mode baseline. Pinning the owner-selected mode after settings load stops an
# out-of-process settings edit from becoming the new baseline through a later load/save round-trip.
# The pin is exported via ``OUROBOROS_BOOT_RUNTIME_MODE`` so fresh subprocess imports inherit the
# same ratchet; a child can clobber only its own env, not the parent's in-memory pin.
_BOOT_RUNTIME_MODE: Optional[str] = None
BOOT_RUNTIME_MODE_ENV_KEY = "OUROBOROS_BOOT_RUNTIME_MODE"


def _resolve_baseline_from_env() -> Optional[str]:
    """Return the parent-pinned runtime-mode baseline inherited via env."""
    raw = os.environ.get(BOOT_RUNTIME_MODE_ENV_KEY, "")
    return normalize_runtime_mode(raw) if raw else None


def initialize_runtime_mode_baseline(mode: Optional[str] = None) -> None:
    """Pin the immutable runtime-mode baseline before any agent code runs: call it after
    ``load_settings``/``apply_settings_to_env``, before worker or supervisor startup."""
    global _BOOT_RUNTIME_MODE
    if _BOOT_RUNTIME_MODE is not None:
        return
    if mode is None:  # prefer the parent-exported BOOT key; RUNTIME_MODE is mutable app state
        mode = _resolve_baseline_from_env() or os.environ.get("OUROBOROS_RUNTIME_MODE", "advanced") or "advanced"
    _BOOT_RUNTIME_MODE = normalize_runtime_mode(mode)
    # Propagate the pin to subprocesses.
    os.environ[BOOT_RUNTIME_MODE_ENV_KEY] = _BOOT_RUNTIME_MODE


def reset_runtime_mode_baseline_for_tests() -> None:
    """Test-only helper to clear the pinned baseline and env export."""
    global _BOOT_RUNTIME_MODE
    _BOOT_RUNTIME_MODE = None
    os.environ.pop(BOOT_RUNTIME_MODE_ENV_KEY, None)


def get_post_task_evolution_enabled() -> bool:
    """V4 envelope: is owner-enabled post-task self-evolution on? Default OFF."""
    raw = str(runtime_setting(
        "OUROBOROS_POST_TASK_EVOLUTION",
        SETTINGS_DEFAULTS["OUROBOROS_POST_TASK_EVOLUTION"],
    ) or "").strip().lower()
    return raw in ("1", "true", "yes", "on")


_EVERY_N_CADENCE_RE = re.compile(r"^every_n:[1-9][0-9]*$")


def is_valid_post_task_evolution_cadence(raw: str) -> bool:
    """SSOT predicate: True iff `raw` is an exact valid cadence — 'off' | 'llm' |
    'every_n:<positive int>'. Used both at read time (normalize) and at the API
    boundary (reject), so a malformed value (every_n:0, every_nonsense, typos) can
    never silently force an evolution cycle after every task."""
    value = str(raw or "").strip().lower()
    return value in {"off", "llm"} or bool(_EVERY_N_CADENCE_RE.match(value))


def get_post_task_evolution_cadence() -> str:
    """Cadence for post-task evolution: 'off' | 'llm' | 'every_n:<k>'. Default 'llm'.
    Unknown/malformed values normalize to 'llm' so a typo can never silently force
    an evolution cycle after every task."""
    raw = str(runtime_setting(
        "OUROBOROS_POST_TASK_EVOLUTION_CADENCE",
        SETTINGS_DEFAULTS["OUROBOROS_POST_TASK_EVOLUTION_CADENCE"],
    ) or "").strip().lower()
    return raw if is_valid_post_task_evolution_cadence(raw) else "llm"


def get_evolution_persistent_objective() -> str:
    """Optional owner-set standing steer APPENDED to each evolution cycle's
    objective. Never overrides the LLM-first promotion; empty = pure LLM choice."""
    return str(runtime_setting(
        "OUROBOROS_EVOLUTION_PERSISTENT_OBJECTIVE",
        SETTINGS_DEFAULTS["OUROBOROS_EVOLUTION_PERSISTENT_OBJECTIVE"],
    ) or "").strip()


def get_allow_mutative_subagents(write_surface: str = "", *, source_is_system_repo: bool = True) -> bool:
    """Whether the parent may spawn mutative (acting) subagents.

    Owner-controlled. An explicit truthy/falsey value applies to EVERY surface.
    Empty/unset follows the runtime mode: advanced/pro allow every acting
    surface; light is SURFACE-AWARE (Q4 sandbox unwind, owner 2026-08-08) —
    External work, including an isolated copy of a foreign Git project, stays
    allowed. Light is a self-modification boundary: a self_worktree sourced
    from the Ouroboros body stays off. Legacy callers default to that source.
    A bare call (no surface) answers "may ANY acting child be scheduled".
    Gates only SCHEDULING: light-mode self-repo writes stay blocked by the
    runtime sandbox regardless."""
    key = "OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS"
    raw = runtime_setting(key, SETTINGS_DEFAULTS.get(key, ""))
    text = str(raw or "").strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    # Runtime modes are ordered in settings_scales.  Keep this scheduling
    # decision on the shared rank seam so a higher-power mode such as Cyber Pro
    # cannot silently fall through to Light's self-worktree default.
    if runtime_mode_at_least(get_runtime_mode(), "advanced"):
        return True
    surface = str(write_surface or "").strip().lower()
    # Unset + light (or unknown mode): allowed for the external build surfaces,
    # off for own-body copies; an unknown surface string fails closed (the surface
    # validity gate elsewhere rejects it with its own message). A bare query
    # reports True because SOME acting children are allowed.
    return (not surface or surface in {"external_workspace", "genesis"}
            or (surface == "self_worktree" and not source_is_system_repo))


def _work_root(key: str, leaf: str) -> str:
    """A work root: the saved setting, else the environment (``runtime_setting``), else ``<leaf>`` under
    the data root's work-root basis, never saved (``launch_roots``: ``~/Ouroboros`` or APP_ROOT)."""
    raw = str(runtime_setting(key, "") or SETTINGS_DEFAULTS.get(key, "")).strip()
    return raw or _launch_roots.work_root_default(key, leaf)


def get_subagent_worktree_root() -> str:
    """Filesystem root for acting self_worktree checkouts (outside repo/ and data/)."""
    return _work_root("OUROBOROS_SUBAGENT_WORKTREE_ROOT", "subagent_worktrees")


def get_subagent_projects_root() -> str:
    """Durable root for genesis ("from scratch") subagent projects.

    Outside repo/ and data/. Unlike self_worktree checkouts, genesis projects are
    durable deliverables and are never age-pruned by the GC retention sweep."""
    return _work_root("OUROBOROS_SUBAGENT_PROJECTS_ROOT", "projects")


def get_deliverables_root() -> str:
    """Visible container for UNNAMED user deliverables: a bare filename (no directory) lands here
    instead of cluttering the home root. Sibling of the genesis projects root, outside data/,
    and never GC-pruned. An explicit placement (Desktop/..., Downloads/..., or any
    path WITH a directory) is always honored as given. Override with OUROBOROS_DELIVERABLES_ROOT."""
    return _work_root("OUROBOROS_DELIVERABLES_ROOT", "Deliverables")


def get_task_review_mode() -> str:
    default_val = str(SETTINGS_DEFAULTS["OUROBOROS_TASK_REVIEW_MODE"])
    return normalize_task_review_mode(runtime_setting("OUROBOROS_TASK_REVIEW_MODE", "")) or default_val


FLAG_SETTING_KEYS = ("OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS", "OUROBOROS_TRUST_NATIVE_SEEDED_SKILLS",
                     "OUROBOROS_STARTER_SKILLS_TURN_ON", "OUROBOROS_CLAUDE_MODEL_SOURCE")  # on/off, spelled as ``flag_value`` reads


def flag_value(raw: Any) -> bool:
    """A flag's spelling read as on: a stored JSON ``false``, ``0`` or blank is off."""
    return str(raw or "").strip().lower() in {"1", "true", "yes", "on"}


def _settings_flag_enabled(key: str) -> bool:
    """Disk-then-env-then-default boolean: an explicitly STORED value wins, so a UI toggle
    applies without a restart, while env still seeds a key the file never mentions."""
    raw = None
    try:
        disk = _settings_integrity.read_settings_json_strict(SETTINGS_PATH)
        if isinstance(disk, dict) and key in disk:
            raw = disk.get(key)
    except SettingsIntegrityError:
        raise
    except _settings_integrity.SettingsDocumentUnknown:
        raw = os.environ.get(key)  # no proven removal; keep the applied value
    if raw is None:
        raw = _settings_integrity.process_launch_value(key, SETTINGS_DEFAULTS[key])
    return flag_value(raw)


def get_auto_grant_enabled() -> bool:
    """Return whether reviewed skills should receive requested grants."""
    return _settings_flag_enabled("OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS")


def get_trust_native_seeded_skills() -> bool:
    """Whether built-ins install trusted when the source list has no built-in row (the derived row reads it too)."""
    return _settings_flag_enabled("OUROBOROS_TRUST_NATIVE_SEEDED_SKILLS")


def get_starter_skills_turn_on() -> bool:
    """Whether the build's starter installs request first enablement when ready."""
    return _settings_flag_enabled("OUROBOROS_STARTER_SKILLS_TURN_ON")


def get_runtime_mode() -> str:
    """Effective Access: the restart-bound baseline (the ratchets' raw pin) under the deployment's ceiling."""
    mode = _BOOT_RUNTIME_MODE or _resolve_baseline_from_env() or os.environ.get("OUROBOROS_RUNTIME_MODE", "")
    return _deployment_policy.effective_value("OUROBOROS_RUNTIME_MODE", normalize_runtime_mode(mode))


def get_context_mode() -> str:
    """Working-context choice in the current settings read view.

    Future tasks see a new choice; an active TaskSettingsSnapshot stays captured.
    """
    raw = runtime_setting("OUROBOROS_CONTEXT_MODE", "")
    if raw:
        return normalize_context_mode(raw)
    snap = _settings_integrity._TASK_SETTINGS.get()
    if snap is not None and snap.settings.get("OUROBOROS_CONTEXT_MODE"):
        return normalize_context_mode(snap.settings["OUROBOROS_CONTEXT_MODE"])
    return normalize_context_mode(_saved_or_default("OUROBOROS_CONTEXT_MODE"))


def get_owner_context_mode() -> str:
    """Keep legacy auto-Low provenance distinct from an explicit or fresh-install context choice."""
    mode = get_context_mode()
    if mode != "low":
        return mode
    if owner_declared_low(runtime_setting("OUROBOROS_CONTEXT_MODE_AUTO_LOW", "")):
        return "low"
    snap = _settings_integrity._TASK_SETTINGS.get()
    if snap is not None:
        return "low" if not snap.environ.get("OUROBOROS_CONTEXT_MODE") else "max"
    if not runtime_setting("OUROBOROS_CONTEXT_MODE", ""):
        present = SETTINGS_PATH.exists()
        return "low" if owner_declared_low(_settings_file_value("OUROBOROS_CONTEXT_MODE_AUTO_LOW", "" if present else "false")) else "max"
    return "max"


def _disk_setting_present(value) -> bool:
    return value is not None and value != ""


def _settings_file_value(key: str, default: str) -> str:
    """Read ONE persisted setting off disk, without normalizing the whole file. DISK ONLY, for EVERY caller: env
    is inherited and freely rewritten by any subprocess, so it can never be a ratchet's PREVIOUS value — reading it
    there turns ``max -> low`` into ``low -> low`` and the gate opens. Absent/corrupt = the fail-closed default."""
    try:
        disk_settings = role_tier_document(json.loads(SETTINGS_PATH.read_text(encoding="utf-8")))
    except (OSError, ValueError):  # ValueError: bytes that are not UTF-8, text that is not JSON
        return default
    value = disk_settings.get(key, default) if isinstance(disk_settings, dict) else default
    return str(value if _disk_setting_present(value) else default)


def _saved_or_default(key: str) -> str:
    """A disk-authored setting as read outside a task: its saved value, else what an absent key reads with or without
    a settings document (``defaults_for_settings_document``), an unreadable one included."""
    return _settings_file_value(key, str(defaults_for_settings_document(SETTINGS_PATH.exists())[key]))


def _guard_context_mode_lowering(settings: dict, *, allow_context_lowering: bool = False) -> None:
    """Outside Cyber Pro, lowering requires the dedicated owner endpoint.
    Authoring false on ambiguous Low lowers the horizon unless this same write
    restores Max; Max+false is the non-lowering compatibility migration."""
    if runtime_mode_at_least(get_runtime_mode(), "cyber_pro"):
        return
    present = SETTINGS_PATH.exists()
    default_mode = str(defaults_for_settings_document(present)["OUROBOROS_CONTEXT_MODE"])
    previous_mode = normalize_context_mode(_settings_file_value("OUROBOROS_CONTEXT_MODE", default_mode))
    next_mode = normalize_context_mode(settings.get("OUROBOROS_CONTEXT_MODE", previous_mode))
    if VALID_CONTEXT_MODES.index(next_mode) < VALID_CONTEXT_MODES.index(previous_mode) and not allow_context_lowering:
        raise PermissionError(
            f"OUROBOROS_CONTEXT_MODE lowering refused: {previous_mode!r} -> {next_mode!r}. "
            "Context mode is owner-controlled — use the dedicated owner endpoint/UI/CLI."
        )
    if allow_context_lowering or "OUROBOROS_CONTEXT_MODE_AUTO_LOW" not in settings:
        return
    previous_flag = _settings_file_value("OUROBOROS_CONTEXT_MODE_AUTO_LOW", "" if present else "false")
    if (next_mode == "low" and owner_declared_low(settings["OUROBOROS_CONTEXT_MODE_AUTO_LOW"])
            and not owner_declared_low(previous_flag)):
        raise PermissionError(
            f"OUROBOROS_CONTEXT_MODE_AUTO_LOW clearing refused: {previous_flag or 'unknown'!r} -> 'false'. "
            "Authoring explicit owner-Low is owner-controlled; use the dedicated owner endpoint/UI/CLI."
        )


def prepare_settings_for_persist(settings: dict, *, authored_keys: Sequence[str] = (),
        allow_context_lowering: bool = False, allow_safety_lowering: bool = False,
        judge: Optional[Callable[[dict], None]] = None, unset: Sequence[str] = (),
        previous_out: Optional[dict] = None, previous_stored: Optional[dict] = None, agent_processing: tuple = (),
        drive_root: Any = None, whole_document: bool = False, explicit_role_options: Optional[Mapping[str, str]] = None) -> dict:
    """Normalize settings writes under existing ratchets. Only the actual writer names authored_keys; a defaults
    merge preserves absent disk-owned intent, forwarded environment choices (an absent ``SAVED_CHOICE_SETTINGS``
    key stays absent) and install-time provenance. An unreadable pre-image refuses, as does deployment policy,
    before any write or receipt. Deployment policy and the writer's ``judge`` see the prepared document including
    intentional ``unset`` removals, before saving migration receipts or keeping the rooms' cognition."""
    stored = _settings_integrity.read_settings_json_strict(
        SETTINGS_PATH, **({"as_stored": True} if previous_stored is not None else {}))
    if previous_stored is not None and stored:
        previous_stored.update(stored)
        stored = role_tier_document(stored)
    settings = role_tier_document(settings)  # whole-document callers can supply the on-disk form
    if previous_out is not None and stored:
        previous_out.update(stored)
    if whole_document and stored:
        settings = dict(settings)
        blanks = explicit_blank_choices(settings) | {key for key in explicit_blank_choices(stored)
                                                     if settings.get(key) == "" and key not in unset}
        store_explicit_blanks(settings, blanks)
        # A materialized empty list that previously used a layer is deliberately empty.
        # Keep just that fact, not the former row choices; otherwise [] exposes launch again.
        for key in LAUNCH_LIST_KEYS:
            marker = list_layer_key(key)
            if marker in stored and marker not in settings and settings.get(key) == []:
                settings[marker] = False

    tier_chosen = False

    def finalize(document):
        nonlocal tier_chosen
        prepared, tier_chosen = _prepare_settings_document(
            document, stored, authored_keys=authored_keys, unset=unset,
            allow_context_lowering=allow_context_lowering, allow_safety_lowering=allow_safety_lowering,
            explicit_role_options=explicit_role_options)
        from ouroboros.settings_launch_inputs import without_unset

        return without_unset(prepared, unset) if unset else prepared

    prepared = _deployment_policy.prepare_write(
        settings, lambda: normalize_settings_raw(stored) if stored is not None else {}, finalize=finalize)
    from ouroboros.remote_session_policy import prune_silent_periods  # no engine's choice outlives its trust

    prepared = prune_silent_periods(prepared, stored, unset)
    if judge is not None:
        judge(prepared)
    from ouroboros.remote_placement import revise_agent_processing
    from ouroboros.review_pool_receipts import persist_write_receipts
    from ouroboros.composer_cognition import preserve_project_cognition

    revise_agent_processing(prepared, stored or {}, agent_processing, owner_write=allow_safety_lowering)
    persist_write_receipts(DATA_DIR, prepared, SETTINGS_PATH)
    preserve_project_cognition(prepared, SETTINGS_PATH, saved=stored or {}, tier_chosen=tier_chosen,
                               data_dir=drive_root if drive_root is not None else DATA_DIR)
    return prepared


def _prepare_settings_document(settings: dict, stored: dict | None, *, authored_keys: Sequence[str],
                               unset: Sequence[str], allow_context_lowering: bool,
                               allow_safety_lowering: bool, explicit_role_options: Optional[Mapping[str, str]]) -> tuple[dict, bool]:
    """Apply compatibility and the existing ratchets before the deciding read of the saved document."""
    authored = set(authored_keys or ())
    unauthored = unauthored_saved_choices(settings, stored, authored)
    doc_defaults = defaults_for_settings_document(True)
    env_context = stored is None and "OUROBOROS_CONTEXT_MODE" not in authored and any(
        k in os.environ for k in ("OUROBOROS_CONTEXT_MODE", "OUROBOROS_CONTEXT_MODE_AUTO_LOW")
    )
    if "OUROBOROS_CONTEXT_MODE" not in settings:
        if stored is None and not env_context:
            settings = {"OUROBOROS_CONTEXT_MODE": "low", "OUROBOROS_CONTEXT_MODE_AUTO_LOW": "false", **settings}
        elif isinstance(stored, dict) and "OUROBOROS_CONTEXT_MODE" in stored:
            carried = {"OUROBOROS_CONTEXT_MODE": stored["OUROBOROS_CONTEXT_MODE"]}
            if "OUROBOROS_CONTEXT_MODE_AUTO_LOW" in stored and "OUROBOROS_CONTEXT_MODE_AUTO_LOW" not in settings:
                carried["OUROBOROS_CONTEXT_MODE_AUTO_LOW"] = stored["OUROBOROS_CONTEXT_MODE_AUTO_LOW"]
            settings = {**carried, **settings}
    if isinstance(stored, dict):  # a saved Safety level or dedicated Second check left out of a whole-doc write stays;
        # only an explicit write or ``unset`` changes or removes it.
        settings = {**{key: stored[key] for key in ("OUROBOROS_SAFETY_MODE", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE",
                                                    "OUROBOROS_MODEL_SAFETY_RECHECK",
                                                    "OUROBOROS_MODEL_SAFETY_RECHECK_ACCOUNT",
                                                    "OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING")
                       if key in stored and key not in settings}, **settings}
    carry_fresh_low = (stored is None and not env_context
                       and settings.get("OUROBOROS_CONTEXT_MODE") == "low")
    prepared = {k: v for k, v in settings.items() if k not in unauthored and not (
        env_context and k in ("OUROBOROS_CONTEXT_MODE", "OUROBOROS_CONTEXT_MODE_AUTO_LOW")
    ) and not (
        k in _DISK_AUTHORED_SETTINGS and k not in authored and not _disk_setting_present((stored or {}).get(k))
        and not (
            k == "OUROBOROS_CONTEXT_MODE_AUTO_LOW"
            and (carry_fresh_low or "OUROBOROS_CONTEXT_MODE" in authored or _disk_setting_present((stored or {}).get("OUROBOROS_CONTEXT_MODE")))
        )
        and str(v) == str(doc_defaults.get(k, "")))}
    if stored is None:  # this write creates the document: once it exists, an absent owner key reads the existing
        # document's Full and an owner key alone seeds the own-life one, so a new install's two levels land with it.
        # Only the owner's level may be left to the operator's variable or the deployment: the next locked read
        # saves an own-life level whatever the environment says, and no level is ever copied from the environment.
        for key in ("OUROBOROS_SAFETY_MODE", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE"):
            factory, named = str(SETTINGS_DEFAULTS[key]), settings.get(key)
            if _disk_setting_present(named) and (key in authored or str(named).strip().lower() != factory):
                prepared[key] = named  # this write's own choice: the ratchet below judges it
            elif key == "OUROBOROS_SAFETY_MODE" and (
                    key in authored or os.environ.get(key) or _deployment_policy.choice_refusal(key, factory)):
                prepared.pop(key, None)  # the variable or the deployment decides, or took back the owner's named Full
            else:
                prepared[key] = factory
        # Each level where this write's own view has it, so a later save that changes nothing writes the same bytes.
        prepared = {key: prepared[key] for key in (*settings, *prepared) if key in prepared}
    if GITHUB_LOCAL_REVISION not in authored:
        prepared.pop(GITHUB_LOCAL_REVISION, None)
        if stored and GITHUB_LOCAL_REVISION in stored:
            prepared[GITHUB_LOCAL_REVISION] = stored[GITHUB_LOCAL_REVISION]
            if "GITHUB_REPO" not in authored and not stored.get("GITHUB_REPO"):
                prepared["GITHUB_REPO"] = ""
    from ouroboros.model_slots import PROCESSING_PREFERENCE_KEY, retained_processing_pair
    from ouroboros.settings_launch_inputs import has_role_map_layer
    tiers, as_read = MODEL_PROCESSING_PREFERENCES_KEY, {}
    map_chosen = tiers in authored or tiers in unset
    chat_tier_chosen = "OUROBOROS_MAIN_CHAT_PROCESSING" in authored
    if isinstance(stored, dict) and PROCESSING_PREFERENCE_KEY in stored:  # as its reader reads it, our mirrors aside
        with _settings_integrity.settings_read_environ(_settings_integrity.skill_environ()):
            as_read = settings_of_document(stored, present=True)
        retained = retained_processing_pair(stored)
        # A lower writer naming nothing can replace a retained source by changing the map from the read.
        if not map_chosen and retained and not authored and tiers in prepared:
            map_chosen = normalize_model_role_options(tiers, prepared[tiers])[1] != as_read[tiers]
        if map_chosen and not has_role_map_layer(prepared, tiers):
            prepared.pop(PROCESSING_PREFERENCE_KEY, None)
        elif retained:
            if not has_role_map_layer(prepared, tiers):
                prepared.pop(tiers, None)  # do not materialize the old tier's fill
            prepared[PROCESSING_PREFERENCE_KEY] = stored[PROCESSING_PREFERENCE_KEY]
    _guard_context_mode_lowering(prepared, allow_context_lowering=allow_context_lowering)
    _guard_safety_mode_lowering(prepared, allow_safety_lowering=allow_safety_lowering)
    from ouroboros import remote_recipients  # what goes to a server engine needs the owner's answer on this write
    remote_recipients.judge_settings_write(stored, prepared, unset=unset, explicit_options=explicit_role_options,
        authority=allow_safety_lowering or runtime_mode_at_least(get_runtime_mode(), "cyber_pro"))  # the checker guard's own
    _guard_safety_configuration(prepared, stored=stored, owner_write=allow_safety_lowering, unset=unset)
    if runtime_mode_at_least(get_runtime_mode(), "cyber_pro") and prepared.get("OUROBOROS_CONTEXT_MODE") == "low":
        # Cyber may author Low. Keep that explicit choice distinct from retired auto-Low.
        prepared["OUROBOROS_CONTEXT_MODE_AUTO_LOW"] = "false"
    for key in (MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_WINDOWS_KEY, MODEL_PROCESSING_PREFERENCES_KEY):
        if key in prepared:
            prepared[key] = normalize_model_role_options(key, prepared[key])[1]
    if as_read:
        from ouroboros.model_slots import carry_env_slot_processing_migration
        carry_env_slot_processing_migration(prepared, stored, as_read,
                                           map_chosen=map_chosen, chat_tier_chosen=chat_tier_chosen)
    from ouroboros import remote_placement
    remote_placement.carry_legacy_computers(prepared, stored if isinstance(stored, dict) else None)  # beside the roster
    prepared = strip_masked_secrets(prepared, known_setting_keys=SETTINGS_DEFAULTS)
    return prepared, map_chosen or (chat_tier_chosen and not prepared.get("OUROBOROS_MAIN_CHAT_PROCESSING"))


def _guard_safety_mode_lowering(settings: dict, *, allow_safety_lowering: bool = False) -> None:
    """Refuse agent-reachable settings writes that lower LLM-safety coverage.

    ``full -> light -> off`` is a strictly decreasing coverage ladder; any downward step is
    owner-only outside Cyber Pro (mirrors the context-mode ratchet, BIBLE P3)."""
    if runtime_mode_at_least(get_runtime_mode(), "cyber_pro"):
        return
    raw = _settings_integrity.read_settings_json_verified(SETTINGS_PATH)
    previous = {**defaults_for_settings_document(SETTINGS_PATH.exists()),
                **normalize_consciousness_safety(raw if isinstance(raw, dict) else {})}
    for key in ("OUROBOROS_SAFETY_MODE", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE"):
        previous_mode = normalize_safety_mode(previous[key])
        next_mode = normalize_safety_mode(settings.get(key, previous_mode))
        if _SAFETY_MODE_RANK[next_mode] < _SAFETY_MODE_RANK[previous_mode] and not allow_safety_lowering:
            raise PermissionError(
                f"{key} lowering refused: {previous_mode!r} -> {next_mode!r}. "
                "Safety mode is owner-controlled — use the dedicated /api/owner/safety-mode endpoint."
            )


def get_skills_repo_path() -> str:
    """Return the configured external skills checkout path, expanding ``~``."""
    raw = (os.environ.get("OUROBOROS_SKILLS_REPO_PATH", "") or "").strip()
    if not raw:
        return ""
    try:
        return str(pathlib.Path(raw).expanduser())
    except Exception:
        return raw


# Skills data layout: runtime skill packages live under ``data/skills/<source>/<slug>/``.
# The git-tracked ``repo/skills/`` tree is only a launcher seed; the optional
# ``OUROBOROS_SKILLS_REPO_PATH`` adds a user-managed checkout.

SKILL_SOURCE_NATIVE = "native"
SKILL_SOURCE_CLAWHUB = "clawhub"
SKILL_SOURCE_EXTERNAL = "external"
SKILL_SOURCE_OUROBOROSHUB = "ouroboroshub"
SKILL_SOURCE_SELF_AUTHORED = "self_authored"
SKILL_SOURCE_USER_REPO = "user_repo"

SKILL_SOURCE_SUBDIRS = (
    SKILL_SOURCE_NATIVE,
    SKILL_SOURCE_CLAWHUB,
    SKILL_SOURCE_EXTERNAL,
    SKILL_SOURCE_OUROBOROSHUB,
)


def ensure_data_skills_dir(data_dir: pathlib.Path) -> pathlib.Path:
    """Create and return the data skills root plus source subdirectories."""
    root = data_dir / "skills"
    try:
        root.mkdir(parents=True, exist_ok=True)
        for sub in SKILL_SOURCE_SUBDIRS:
            (root / sub).mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return root


def resolve_data_skills_dir(data_dir: pathlib.Path) -> Optional[pathlib.Path]:
    """Return existing ``<data_dir>/skills/`` without creating it."""
    candidate = data_dir / "skills"
    return candidate if candidate.is_dir() else None


def get_ouroboroshub_catalog_url() -> str:
    """The public hub's v1 catalog URL: the derived hub source rows and the publish fallback read it."""
    return str(runtime_settings().get("OUROBOROS_HUB_CATALOG_URL") or SETTINGS_DEFAULTS["OUROBOROS_HUB_CATALOG_URL"]).strip()


def get_clawhub_registry_url() -> str:
    """Return the normalized ClawHub registry URL; callers enforce host allowlists."""
    raw = (runtime_setting("OUROBOROS_CLAWHUB_REGISTRY_URL", "") or "").strip()
    default_url = "https://clawhub.ai/api/v1"
    if not raw:
        return default_url
    import urllib.parse as _urlparse
    components = _urlparse.urlparse(raw)
    cleaned = _urlparse.urlunparse(
        (components.scheme, components.netloc, components.path.rstrip("/"), "", "", "")
    )
    return cleaned


# Version
def read_version() -> str:
    try:
        if getattr(sys, "frozen", False):
            vp = pathlib.Path(sys._MEIPASS) / "VERSION"
        else:
            vp = pathlib.Path(__file__).parent.parent / "VERSION"
        return vp.read_text(encoding="utf-8").strip()
    except Exception:
        return "0.0.0"


# Settings file locking
def _settings_lock_path() -> pathlib.Path:
    # Call-time so a repointed SETTINGS_PATH locks beside its own file.
    return pathlib.Path(str(SETTINGS_PATH) + ".lock")


def _acquire_settings_lock(timeout: float = 2.0) -> Optional[int]:
    # None means the lock was NOT taken: every WRITER must abort on it (`save_settings` raises
    # TimeoutError, `gateway.owner_settings` SettingsLockUnavailable) — writing anyway makes
    # "atomic" a claim the code does not keep. Only READS may proceed unlocked. Under the
    # integrity pin every read is verified and every writer refuses, so nothing is taken
    # (or created) beside a pinned file this process does not own.
    lock_path = _settings_lock_path()
    if _settings_integrity.expected_settings_sha256() or not os.access(lock_path.parent, os.W_OK | os.X_OK):
        return None  # nor in a folder that is missing or takes no new file: every try would be refused until the timeout
    # An active holder keeps the lock. Empty files from earlier versions or a cleared owner
    # stamp retain the original ten-second grace.
    with contextlib.suppress(OSError):  # the folder went away in between
        return acquire_exclusive_file_lock(lock_path, timeout_sec=timeout, stale_sec=10.0, poll_sec=0.01, owner_aware_stale=True)
    return None


def _release_settings_lock(fd: Optional[int]) -> None:
    release_exclusive_file_lock(_settings_lock_path(), fd)


# Closed choices a read normalizes so all consumers see the enum: a text outside the set reads the key's default.
_CLOSED_CHOICES = {
    "OUROBOROS_RUNTIME_MODE": normalize_runtime_mode, "OUROBOROS_UPDATE_CHANNEL": normalize_update_channel,
    "OUROBOROS_SUBAGENTS_MODE": normalize_subagents_mode, "OUROBOROS_CONTEXT_MODE": normalize_context_mode,
    "OUROBOROS_TASK_REVIEW_MODE": normalize_task_review_mode,
}
_NO_VALUE = object()  # the fallback ``settings_of_document`` passes to tell a text read as written from a typo
# Text settings whose blank is not the "no": it means Auto, the recommended list or what the launch environment says (the
# switches among them that ship as "true" or "false" are known by that). Every other blank already is one: no model, no
# password, no file. There a stored false stays nothing and never becomes a name.
_BLANK_IS_NOT_NO = frozenset({"OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", "GIGACHAT_PROFANITY_CHECK", "OUROBOROS_MAIN_WEB_SEARCH",
                              "OUROBOROS_STARTER_SKILLS", "OUROBOROS_SKILL_SOURCES"})


def _coerce_setting_value(key: str, value, *, fallback: Any = None, clamp_wake_bounds: bool = True):
    """``value`` typed as ``key``'s default declares. A text that names no value of that type (a number, list or
    closed choice that does not parse; an effort tier its range does not know) reads the key's own fallback, or
    ``fallback`` when given. An optional bound or cap reads a typo as its finite value by design, never refused."""
    default = SETTINGS_DEFAULTS.get(key)
    if key in ("OUROBOROS_MODEL_ROUTING", "OUROBOROS_WEBSEARCH_APPROVAL"):
        return dict(value) if isinstance(value, dict) else default
    if key in (MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_WINDOWS_KEY, MODEL_PROCESSING_PREFERENCES_KEY):
        return normalize_model_role_options(key, value)[1]
    if key in ("OUROBOROS_SUBAGENT_COMPUTERS", "OUROBOROS_MANUAL_PRICING") and isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if key in _CLOSED_CHOICES:
        choice = _CLOSED_CHOICES[key](value)
        return choice if fallback is None or choice == mode_word(value) else fallback
    if key in OPTIONAL_VALUE_KEYS:  # a number, else "unlimited" or blank; a typo is finite
        value = document_optional_value(key, value)
        return max(60, value) if clamp_wake_bounds and key == "OUROBOROS_BG_WAKEUP_MAX" and value != "" else value
    if key == "OUROBOROS_MONTHLY_BUDGET_USD":  # a sum, else no month
        return monthly_sum(value) or UNLIMITED
    # Trim so whitespace-only config is not treated as a configured skills repo.
    if key == "OUROBOROS_SKILLS_REPO_PATH":
        return str(value or "").strip()
    if isinstance(default, list):  # MCP_SERVERS, OUROBOROS_CONNECTIONS: a list of row objects
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except (TypeError, ValueError):
                value = None
        if not isinstance(value, list):
            return [] if fallback is None else fallback
        return [dict(item) for item in value if isinstance(item, dict)]
    if isinstance(default, bool):
        if isinstance(value, bool):
            return value
        return str(value or "").strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(default, (int, float)):
        cast = int if isinstance(default, int) else float
        try:
            parsed = cast(value)
            if isinstance(parsed, float) and not math.isfinite(parsed):
                return default if fallback is None else fallback
            return max(60, parsed) if clamp_wake_bounds and key == "OUROBOROS_BG_WAKEUP_MIN" else parsed
        except (TypeError, ValueError, OverflowError):
            return default if fallback is None else fallback
    if fallback is not None and key in EFFORT_RANGE_KEYS and str(value or "").strip().lower() not in EFFORT_SCALE:
        return fallback  # its range reads an unknown tier as the default (``settings_scales.effort_range``)
    if value is None or not value and default not in ("true", "false") and key not in _BLANK_IS_NOT_NO:
        return ""
    if key in ("OUROBOROS_STANDING_TOOLS", "OUROBOROS_MODEL_FALLBACKS") and isinstance(value, (list, tuple)):  # comma lists
        return ", ".join(text for item in value if (text := str(item or "").strip()))
    if isinstance(value, (bool, list, tuple, dict)):  # as the JSON text its reader takes
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return str(value)


def coerce_settings_raw(raw: Any, *, clamp_wake_bounds: bool = True) -> dict:
    """Type known keys, leaving unknown ones alone; saved-spelling comparison skips the legacy wake-bound migration."""
    return {key: _coerce_setting_value(key, value, clamp_wake_bounds=clamp_wake_bounds)
            if key in SETTINGS_DEFAULTS else value for key, value in role_tier_document(dict(raw or {})).items()}


def verify_settings_integrity() -> str | None:
    """A server start's settings trust roots: load and pin this generation's deployment policy, then verify the
    strict child pin, returning its observed digest when present; either failure is a ``SettingsIntegrityError``."""
    _deployment_policy.load_for_generation()
    return _settings_integrity.verify_settings_integrity(SETTINGS_PATH)


from ouroboros.safety_config import (  # noqa: F401 -- the settings API stays config.*
    get_safety_mode, safety_configuration, _guard_safety_configuration, _migrate_consciousness_safety,
    normalize_consciousness_safety,
)

log = logging.getLogger(__name__)

# Retired-key combinations reported by normalize_settings_raw each get one notice.
_RETIREMENT_NOTICE_SEEN: set[tuple[str, ...]] = set()


def retired_key_sets_seen() -> tuple[tuple[str, ...], ...]:
    """The dropped-retired-key sets this process's settings reads have reported so far.
    The boot-time owner chat notice (``server_maintenance``) reads them from here instead
    of re-reading the document or keeping a second retirement table."""
    return tuple(sorted(_RETIREMENT_NOTICE_SEEN))


def review_pool_migrations_seen() -> tuple:
    """Review-lane -> review-pool ``MigrationOutcome`` records this process computed, oldest first."""
    from ouroboros.review_pool_migration import migrations_seen
    return migrations_seen()


def normalize_settings_raw(raw: dict) -> dict:
    """THE raw-stage normalization every settings READER applies BEFORE defaults.

    A settings document on disk is written by whatever release the owner last used, so a
    reader's first job is to translate it into today's vocabulary: coerce every known key to
    the type its default declares, seed absent consciousness coverage from saved owner coverage,
    fold the deprecated per-subsystem retention keys into the
    unified one, seed the shared review-cycle cap from the retired acceptance-pass count,
    turn the former review lanes into reviewer rows of the subagent catalog (``review_pool_migration``:
    pure, once per document digest; one that cannot finish keeps its keys for the owner's next save),
    drop the keys a release retired, promote the renamed model slots, and repair secret placeholders.
    Every step exists to PRESERVE an owner customization written under a former key, which is why
    the order matters: the pass count and the lanes are consumed BEFORE the retired purge would drop
    them, and the purge runs BEFORE the slot rename so a retired spelling is never promoted into a
    live key. Unknown keys pass through untouched — ``settings.json`` is the owner's document.

    Pure — it reads no file, persists no document, and consults no environment but GigaChat's launch token (access, no
    setting), so a reader can apply it and a read stays a read. It is the seam BECAUSE it was previously inline in
    ``load_settings``: the owner endpoints' reader merged defaults over the raw document
    instead, and then wrote that document back, turning a wrong read into a lost setting.
    The ONE disclosed effect is the retirement notice below: dropping a key the owner
    authored is a loss the owner has to be able to see, so the first read that finds one
    says so on the module logger (once per process per dropped set — this seam runs on
    every settings read, and routing the notice into the typed event store would make each
    read a write, which is exactly what the seam exists to prevent); the supervisor boot
    then tells the OWNER once, in their chat, from the sets recorded here
    (``retired_key_sets_seen`` -> ``server_maintenance._startup_retired_settings_notice``)."""
    from ouroboros.retention import LEGACY_RETENTION_KEYS, pick_legacy_retention_seed

    loaded = normalize_consciousness_safety(coerce_settings_raw(unchosen_saved_document(raw)))  # a saved shipped 10 or 3 reads blank
    store_explicit_blanks(loaded, explicit_blank_choices(raw))
    if legacy_github_blank(loaded):
        loaded.pop("GITHUB_REPO")
    # Prefer a CUSTOMIZED legacy retention value so a rename never orphans it; an
    # all-defaults file collapses to the unified default.
    if "OUROBOROS_GC_RETENTION_DAYS" not in loaded:
        seed = pick_legacy_retention_seed(loaded.get)
        if seed is not None:
            loaded["OUROBOROS_GC_RETENTION_DAYS"] = seed
    for _legacy in LEGACY_RETENTION_KEYS:
        loaded.pop(_legacy, None)
    # Migrate the retired acceptance-pass key into ``OUROBOROS_REVIEW_MAX_CYCLES``
    # (cycles = passes + 1) at LOAD: a runtime "is it customized?" test cannot tell
    # a deliberate "2" from an untouched default, and left acceptance on the
    # legacy number. A malformed legacy value seeds nothing.
    _legacy_passes = loaded.pop("OUROBOROS_ACCEPTANCE_MAX_IMPROVEMENT_PASSES", None)
    try:
        _passes = int(str(_legacy_passes).strip()) if _legacy_passes is not None else 1
    except (TypeError, ValueError):
        _passes = 1  # 1 = shipped legacy default: nothing to seed
    if _passes != 1 and "OUROBOROS_REVIEW_MAX_CYCLES" not in loaded:
        loaded["OUROBOROS_REVIEW_MAX_CYCLES"] = str(max(0, _passes) + 1)
    loaded.pop("OUROBOROS_REVIEW_ENFORCEMENT", None)  # value-aware notice: upgrade_notices.review_enforcement_notice
    from ouroboros.model_slots import (PROCESSING_PREFERENCE_KEY, migrate_retired_processing_preference,
                                       retained_processing_pair)
    from ouroboros.review_pool_migration import apply_at_read_seam
    _retained = apply_at_read_seam(loaded)  # the lanes become reviewer rows BEFORE the purge
    migrate_retired_processing_preference(loaded)  # valid legacy global tier migrates BEFORE the purge
    if retained_processing_pair(loaded):  # no saved role map: its reader fills after the launch map
        _retained = (*_retained, PROCESSING_PREFERENCE_KEY)
    dropped = tuple(key for key in RETIRED_SETTING_KEYS if key in loaded and key not in _retained)
    for _retired in dropped:
        loaded.pop(_retired, None)
    if dropped and dropped not in _RETIREMENT_NOTICE_SEEN:
        _RETIREMENT_NOTICE_SEEN.add(dropped)
        log.warning("settings: %s", retired_setting_keys_notice(dropped))
    migrate_legacy_slot_keys(loaded)
    return strip_masked_secrets(loaded, known_setting_keys=SETTINGS_DEFAULTS)


def serialize_settings(settings: dict, *, preserve_tier_encoding: bool = False, legacy=None, keep=(),
                       acceleration_confirmation: bool = False) -> str:
    """Every writer commits exactly ``serialize_settings(document).encode("utf-8")``.

    Keep the declaration in memory through authorization, receipts and dispatch. Only the file
    uses the spelling an older reader can open without buying Fast. Raw Safety and context
    upgrades keep the original tier spelling: a failed boot can return to their old reader.
    Connection proofs compare these same bytes after publication. Write them through ``write_text_atomic`` or the direct
    saver's ``Path.write_bytes`` fallback to avoid newline translation on Windows.
    ``tests/test_settings_read_seam.py`` pins the writers, their helpers and the UTF-8 spelling."""
    if legacy is not None and "legacy_fill" in keep:
        from ouroboros.settings_tier_boot import before_tier_fill

        settings = before_tier_fill(legacy, settings)
    disk = settings if preserve_tier_encoding else role_tier_document(settings, for_disk=True, legacy=legacy, keep=keep)
    if legacy is not None:
        from ouroboros.settings_tier_boot import check_disk_change

        check_disk_change(legacy, disk, confirmation=acceleration_confirmation)
    return json.dumps(disk, ensure_ascii=False, indent=2)


class SettingsConfirmationFailed(RuntimeError):
    """The document is already on disk. Never repeat the save to recover its confirmation."""

    saved = True
    post_commit_failed = "Fast confirmation"


def _carry_saved_connections(stamp: tuple | None, written: dict, *, before: dict | None = None,
                             payload: bytes | None = None) -> None:
    from ouroboros.provider_connections import carry_connection_revisions

    try:
        carry_connection_revisions(stamp, written, before=before, **({"payload": payload} if payload is not None else {}))
    except Exception as exc:
        if before is not None:
            raise SettingsConfirmationFailed("Settings saved, but Fast confirmation failed afterwards.") from exc
        # A compatibility upgrade must leave the readable settings available at boot. A missing
        # companion withholds Fast. Do not retry against a later document or invent a replacement.
        log.error("Settings upgrade saved, but Fast confirmation failed. Unconfirmed Fast choices stay inactive.",
                  exc_info=True)


def load_settings(*, migrate: bool = False, strict: bool = False) -> dict:
    """A read takes no lock file and writes nothing; ``migrate`` (boot, onboarding) persists the compatibility upgrades;
    ``strict``: a present document that is not one readable object is ``SettingsDocumentUnknown``, never defaults."""
    fd = _acquire_settings_lock() if migrate else None
    try:
        if fd is not None and not _settings_integrity.expected_settings_sha256():
            from ouroboros.settings_launch_inputs import BOUND_LAUNCH_LIST_KEYS, ensure_launch_binding_key

            environ = _settings_integrity.read_environ()
            if any(_coerce_setting_value(key, environ.get(key)) for key in BOUND_LAUNCH_LIST_KEYS):
                try:
                    _guard_live_settings_write()
                    ensure_launch_binding_key(SETTINGS_PATH)
                except OSError:
                    log.warning("Launch connection bindings cannot be kept: their private comparison key could not be created")
        return load_settings_lock_held(_settings_lock_held=fd is not None, strict=strict)
    finally:
        _release_settings_lock(fd)


def load_settings_lock_held(*, _settings_lock_held: bool = True, strict: bool = False,
                            persist_upgrades: bool = True, snapshot_out: dict | None = None) -> dict:
    """The same read, for a caller that ALREADY holds the (not re-entrant) settings lock: a write
    precondition needs the effective settings as of NOW. Locked reads may upgrade the stored Safety
    and context fields, never the tier encoding or a defaults-merged view. Pass ``persist_upgrades=False`` to judge an
    uncommitted write: read without releasing or re-acquiring the lock, but persist nothing.
    A strict read can record the file stamp it opened, before any migration, in ``snapshot_out``."""
    may_persist = _settings_lock_held and persist_upgrades
    if may_persist:
        from ouroboros.provider_connections import settings_snapshot

        stamp = settings_snapshot()
    try:
        if strict:
            raw = _settings_integrity.read_settings_json_strict(
                SETTINGS_PATH, behind_writer=not _settings_lock_held, snapshot_out=snapshot_out, as_stored=may_persist)
        else:
            raw = _settings_integrity.read_settings_json_verified(SETTINGS_PATH, behind_writer=not _settings_lock_held,
                                                                  as_stored=may_persist)
    except (SettingsIntegrityError, _settings_integrity.SettingsDocumentUnknown):
        raise
    except Exception:
        if strict:  # an unexpected read failure is unknown too, never defaults
            raise _settings_integrity.SettingsDocumentUnknown("settings document could not be read")
        raw = None
    if isinstance(raw, dict):
        if may_persist and stamp != settings_snapshot():
            may_persist = False
        upgraded = _migrate_consciousness_safety(raw, lock_held=may_persist)
        if may_persist and upgraded is not raw:
            _carry_saved_connections(stamp, upgraded)
            stamp = settings_snapshot()
        raw = normalize_and_persist_context_mode_compat(
            upgraded,
            settings_path=SETTINGS_PATH,
            lock_held=may_persist,
            guard_live_write=_guard_live_settings_write,
        )
        if may_persist and raw != upgraded:
            _carry_saved_connections(stamp, raw)
    # An existing (even unreadable) document keeps the optional bounds it ran under.
    return settings_of_document(raw, present=raw is not None or SETTINGS_PATH.exists())


def settings_of_document(raw: Any, *, present: bool = True, sources_out: Optional[dict] = None) -> dict:
    """The loader's read of one document, pure: defaults, its normalized keys, the environment the read
    binds (``settings_integrity.read_environ``) where it leaves a key to it, proposals, the deployment policy
    last. ``load_settings`` reads the saved document; a write's policy step, the one it would save.
    ``sources_out`` (given) receives each key the read took from that environment with a text naming a value of its
    type (no fallback stood in: ``_coerce_setting_value``), mapped to the value it read, normalized and before the
    deployment policy's overlay, which is a constraint on the operator's choice and never the choice itself."""
    from ouroboros.model_slots import (MODEL_ROLE_OPTION_KEYS, PROCESSING_PREFERENCE_KEY, apply_retired_processing_for_env_slots,
                                       fill_retained_processing, retained_processing_pair)
    from ouroboros.review_pool_migration import apply_at_read_seam, environment_overridable_keys
    from ouroboros.remote_placement import AGENT_REVISIONS
    from ouroboros.server_runtime import SAVED_MODEL_ROLE_KEYS, authored_model_slots, local_fallback_only, propose_unauthored_model_slots
    from ouroboros.settings_launch_inputs import has_role_map_layer, merge_role_map, role_map_layer_key
    raw = role_tier_document(raw)
    loaded = normalize_settings_raw(raw) if isinstance(raw, dict) else {}
    settings = defaults_for_settings_document(present)
    settings.update(loaded)
    settings.pop(GITHUB_LOCAL_REVISION, None)  # metadata of the saved choice, never a control or receipt row
    settings.pop(AGENT_REVISIONS, None)
    blanks = settings.pop(EXPLICIT_BLANKS_KEY, ())
    layers = {key for key in MODEL_ROLE_OPTION_KEYS if has_role_map_layer(loaded, key)}
    for key in MODEL_ROLE_OPTION_KEYS:
        settings.pop(role_map_layer_key(key), None)
    legacy = retained_processing_pair(loaded)  # the document's to keep: no reader serves the retired key itself
    settings.pop(PROCESSING_PREFERENCE_KEY, None)
    env_wins = environment_overridable_keys(raw)  # a seam default for an ABSENT key is not the owner's value
    env_authored, echo = set(), _settings_integrity.projected_proposals(environ := _settings_integrity.read_environ())
    # An unreadable existing document proves no unset; keep the process values as before.
    scalars = set() if present and not isinstance(raw, dict) else _settings_integrity.launch_keys()
    operator = _settings_integrity.operator_inputs(environ, raw=raw, keys=scalars) if scalars else {}
    for key in SETTINGS_DEFAULTS:
        raw_env = operator.get(key) if key in scalars else environ.get(key)
        if key in layers:
            settings[key] = merge_role_map(key, raw_env, normalize_model_role_options(key, settings[key])[0])
            continue
        if key in LAUNCH_LIST_KEYS and (marker := list_layer_key(key)) in loaded:
            settings[key] = layered_list(
                key, settings[key], _coerce_setting_value(key, raw_env if raw_env != echo.get(key) else None), settings.pop(marker))
            continue
        if key in FLAG_SETTING_KEYS:  # same vocabulary and disk precedence as the live flags' getter
            saved_flag = raw.get(key) if isinstance(raw, dict) else None
            value = saved_flag if saved_flag is not None else raw_env
            settings[key] = SETTINGS_DEFAULTS[key] if value is None else "true" if flag_value(value) else "false"
            if sources_out is not None and saved_flag is None and raw_env is not None:
                sources_out[key] = settings[key]
            continue
        if raw_env is None or key in _DISK_AUTHORED_SETTINGS or key in ENDPOINT_AUTHORED_SETTINGS:  # DISK-authored
            continue
        if key in blanks or (key not in scalars and raw_env == echo.get(key)) or (
                key in loaded and (key in SAVED_MODEL_ROLE_KEYS or key in SAVED_CHOICE_SETTINGS)):
            continue  # this tree's own projection of a proposal is no choice; a saved slot or choice (blank too) is the owner's
        if key == "OUROBOROS_RETURN_REASONING" and raw_env == "":
            settings[key] = ""
            if sources_out is not None:
                sources_out[key] = None  # an operator's blank: no reasoning
            continue
        if raw_env == "" and key not in OPTIONAL_BOUND_LEGACY:
            continue
        if key in loaded and key not in env_wins and settings.get(key) not in (None, "", []):  # a list row setting too
            continue
        settings[key] = _coerce_setting_value(key, raw_env)
        env_authored.add(key)
        if sources_out is not None and _coerce_setting_value(key, raw_env, fallback=_NO_VALUE) is not _NO_VALUE:
            sources_out[key] = None  # its normalized value follows, read before the policy's overlay
    settings.update(normalize_effort_document({EFFORT_FORMAT_KEY: loaded.get(EFFORT_FORMAT_KEY),
        **{key: settings[key] for key in EFFORT_RANGE_KEYS if key in loaded or key in env_authored}}))
    # Unauthored slots and the never-configured catalog follow the configured access; a local-only Fallback names its lane.
    propose_unauthored_model_slots(settings, authored_model_slots(loaded) | env_authored)
    settings.update(local_fallback_only(loaded, settings))
    if legacy:  # the old tier where the launch map sets none, on the routes as proposed
        key = MODEL_PROCESSING_PREFERENCES_KEY
        chosen = normalize_model_role_options(key, loaded[key])[0] if key in layers else ()
        fill_retained_processing(settings, legacy, chosen=chosen)
    else:
        apply_retired_processing_for_env_slots(settings, raw, env_authored)
    apply_at_read_seam(settings, merged=True)
    if sources_out is not None:
        sources_out.update({key: settings.get(key) for key in sources_out})
    return _deployment_policy.effective_settings(settings)


def retained_tier_fact(document: Any) -> dict:
    """``{"tier", "launch"}``: the retired global tier a document keeps (``model_slots.retained_processing_pair``) and
    the launch map its reader fills it after, so an editor shows the fill on routes it has not saved; {} without one.
    Web search, a route no role editor changes, holds its fill in ``launch`` as its own: a tier chosen there keeps it."""
    from ouroboros.model_slots import PROCESSING_PREFERENCE_KEY, fill_retained_processing, retained_processing_pair
    from ouroboros.settings_launch_inputs import has_role_map_layer

    loaded = normalize_settings_raw(document) if isinstance(document, dict) else {}
    if not (legacy := retained_processing_pair(loaded)):
        return {}
    with _settings_integrity.settings_read_environ(_settings_integrity.skill_environ()):
        launch = settings_of_document({key: value for key, value in loaded.items() if key != PROCESSING_PREFERENCE_KEY})
    key = MODEL_PROCESSING_PREFERENCES_KEY
    chosen = sorted(normalize_model_role_options(key, loaded[key])[0]) if has_role_map_layer(loaded, key) else []
    fill_retained_processing(filled := dict(launch), legacy, chosen=chosen)
    tiers = normalize_model_role_options(key, launch.get(key))[0]
    if search := normalize_model_role_options(key, filled.get(key))[0].get("websearch"):
        tiers["websearch"] = search
    return {"tier": legacy, "launch": tiers, **({"chosen": chosen} if chosen else {})}


def tier_edit_facts(document: Mapping[str, Any], effective: Mapping[str, Any], *, retained: Optional[dict] = None) -> list:
    """Settings and Start bind the normalized saved map, the retained tier's pre-fill inputs and the map in force.

    With a saved map the old global key is migration input, not an editable source: a route moving its fill still
    changes the effective map, but merely cleaning the retired key need not change any fact here.
    """
    key = MODEL_PROCESSING_PREFERENCES_KEY
    return [document.get(key), retained_tier_fact(document) if retained is None else retained,
            normalize_model_role_options(key, effective.get(key))[0]]


def save_settings(
    settings: dict,
    *,
    allow_elevation: bool = False,
) -> None:
    """Persist a view; only an owner writer's authored_keys authors a first saved-choice key.

    Existing SAVED_CHOICE_SETTINGS survive; changed values alone are not authorship. Elevation
    after initialization is refused (``allow_elevation`` then inert); production calls
    ``initialize_runtime_mode_baseline`` before agent code. Outside Cyber Pro, context lowering
    needs the owner path; the retired auto-Low flag stays false."""
    from ouroboros.settings_tier_boot import preserving, unchanged_legacy_tiers

    _guard_live_settings_write()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    preserving(DATA_DIR)  # warm any historical reader proof outside the settings lock
    fd = _acquire_settings_lock()
    if fd is None:
        raise TimeoutError(f"Could not acquire settings lock {_settings_lock_path()} within 2 seconds")
    try:
        from ouroboros.provider_connections import settings_snapshot
        stamp, previous, disk = settings_snapshot(), {}, {} if preserving(DATA_DIR, allow_git=False) else None
        settings = prepare_settings_for_persist(settings, whole_document=True, previous_out=previous, previous_stored=disk)
        # Baseline: the in-process pin, else the STRICTEST of the inherited env pin and disk. The env pin
        # exists only so a subprocess inherits the parent's ratchet, so it may only TIGHTEN — letting it
        # RAISE the baseline would be the caller-controlled "previous value" hole of _settings_file_value
        # on a fourth key (a subprocess exporting BOOT_RUNTIME_MODE=pro persisting its own elevation).
        baseline_pinned_in_process = _BOOT_RUNTIME_MODE is not None
        inherited_baseline = None if baseline_pinned_in_process else _resolve_baseline_from_env()
        baseline_inherited_from_env = inherited_baseline is not None
        disk_baseline = normalize_runtime_mode(_settings_file_value("OUROBOROS_RUNTIME_MODE", "advanced"))
        baseline_mode = _BOOT_RUNTIME_MODE or min(
            [m for m in (inherited_baseline, disk_baseline) if m], key=_RUNTIME_MODE_RANK.__getitem__)
        new_mode = normalize_runtime_mode(settings.get("OUROBOROS_RUNTIME_MODE"))
        # Once a boot baseline is pinned, allow_elevation is inert.
        baseline_pinned = baseline_pinned_in_process or baseline_inherited_from_env
        consent_honoured = allow_elevation and not baseline_pinned
        if (_RUNTIME_MODE_RANK[new_mode] > _RUNTIME_MODE_RANK[baseline_mode]
                and not consent_honoured):
            if baseline_pinned and allow_elevation:
                hint = (
                    " The boot baseline is pinned for this run "
                    f"(source={'in-process' if baseline_pinned_in_process else 'env-var'}); "
                    "``allow_elevation=True`` is inert post-init. To "
                    "change the mode, stop the agent and edit "
                    "settings.json directly, then restart."
                )
            else:
                hint = (
                    " Runtime mode is owner-controlled — change it by "
                    "editing settings.json directly while the agent is "
                    "stopped, then restart."
                )
            raise PermissionError(
                f"OUROBOROS_RUNTIME_MODE elevation refused: "
                f"{baseline_mode!r} -> {new_mode!r}.{hint}"
            )
        from ouroboros.utils import write_text_atomic
        keep = unchanged_legacy_tiers(disk, settings, choices=set(), environ=_settings_integrity.skill_environ()) if disk is not None else ()
        text = serialize_settings(settings, legacy=disk, keep=keep)
        with _settings_integrity.settings_publication_boundary(DATA_DIR):
            if settings_snapshot() != stamp:
                stamp = None
            try:
                write_text_atomic(SETTINGS_PATH, text, fsync=True)
            except OSError:  # a filesystem that cannot rename a sibling: write in place, same bytes
                SETTINGS_PATH.write_bytes(text.encode("utf-8"))
        _carry_saved_connections(stamp, settings, before=previous, payload=text.encode("utf-8") if keep else None)
    finally:
        _release_settings_lock(fd)


def get_mcp_servers() -> list:
    return list(_coerce_setting_value("MCP_SERVERS", load_settings().get("MCP_SERVERS")))


def get_mcp_tool_timeout_sec() -> int:
    # Like MCP discovery, read the current document with its launch fallback, not an idle worker's old mirror.
    key = "MCP_TOOL_TIMEOUT_SEC"
    value = _coerce_setting_value(key, load_settings().get(key))
    return value if value > 0 else SETTINGS_DEFAULTS[key]


def setting_env_text(key: str, value) -> Optional[str]:
    """How ``apply_settings_to_env`` writes one settings value into an environment; ``None`` removes the key."""
    if isinstance(value, (bool, list, dict)) or value == 0 and isinstance(SETTINGS_DEFAULTS.get(key), str):
        value = _coerce_setting_value(key, value)  # a save projects what it was sent: as the next read of the document types it
    if value == "" and (key in EXPLICIT_BLANK_KEYS or key in {"OUROBOROS_RETURN_REASONING", "OUROBOROS_MODEL_FALLBACKS"}):
        return ""  # an effective blank that means something stays present
    if value is None or value == "":
        return None
    if key in (MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_WINDOWS_KEY, MODEL_PROCESSING_PREFERENCES_KEY):
        return normalize_model_role_options(key, value)[1]
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")) if isinstance(value, (dict, list)) else str(value)


def apply_settings_to_env(settings: dict, *, environ=None, keys=None) -> None:
    """Project the whole view, or only a committed endpoint's fields, with their input provenance."""
    with _settings_integrity.SETTINGS_ENV_LOCK:
        environ = os.environ if environ is None else environ
        selected = None if keys is None else set(keys)
        # Disk-authored ratchets PROJECT ONLY WHAT THE FILE ACTUALLY SAYS: a default standing in for an absent
        # key is not an owner decision, so overwriting/popping the env entry would clobber a legitimately
        # forwarded value (harbor_installed_agent runs with NO settings.json; server_runner documents the same
        # "settings.json over env" clobber). Silence stays silent. ONE fail-closed exception: env may not author
        # the explicit-false owner-Low provenance claim, which would switch the BIBLE P3 scope gate off.
        # One decoded document for both authorship and the launch mirrors. The Second check's
        # physical null can represent the owner's saved Fast.
        document = _settings_integrity.projection_document()
        saved = document[0] if document and document[0] else {}
        unauthored = {k for k in _DISK_AUTHORED_SETTINGS if not _disk_setting_present(saved.get(k))}
        before = dict(environ)
        for k in settings_env_keys():
            if selected is not None and k not in selected:
                continue
            if k in unauthored and not owner_declared_low(
                    environ.get(k) if k == "OUROBOROS_CONTEXT_MODE_AUTO_LOW" else ""):
                continue
            text = setting_env_text(k, settings.get(k))
            if text is None:
                environ.pop(k, None)
            else:
                environ[k] = text
        if selected is None and not environ.get("OUROBOROS_TASK_REVIEW_MODE"):
            environ["OUROBOROS_TASK_REVIEW_MODE"] = str(SETTINGS_DEFAULTS["OUROBOROS_TASK_REVIEW_MODE"])
        # The note must see this tree's own injected default: labelled here, it drops with the mirror at a Reset;
        # unlabelled it would ride the drop as if the operator had supplied it.
        _settings_integrity.note_proposal_projection(environ, before, settings, document=document, keys=selected)
    if environ is os.environ:
        from ouroboros.redaction import saved_key_values

        saved_key_values()  # this process's logs hide what it runs on from here


# PID lock: platform_layer uses OS-released locks on Unix and Windows.

def acquire_pid_lock() -> bool:
    for root in (APP_ROOT, PID_FILE.parent):  # an overridden PID_FILE may live elsewhere (a data volume)
        root.mkdir(parents=True, exist_ok=True)
    return _compat_pid_lock_acquire(str(PID_FILE))


def release_pid_lock() -> None:
    _compat_pid_lock_release(str(PID_FILE))
