"""Structural contracts for the semantic-no-op settings-configuration extraction."""

from __future__ import annotations

import ast
import pathlib
import re

import pytest

from ouroboros import (
    config,
    model_slots,
    provider_models,
    review_model_routes,
    runtime_limits,
    settings_defaults,
    settings_integrity,
    settings_scales,
    safety_config,
)


_LEAVES = (settings_defaults, settings_scales, model_slots, review_model_routes, runtime_limits, safety_config)

# New subscription capabilities belong to the same leaves, but did not exist on
# the historical extraction's facade and need not add compatibility re-exports.
_ADDED_OWNERS = {
    # Factory helper composition was added in this leaf, never moved out of the config facade.
    "OPENROUTER_HELPER_DEFAULTS": settings_defaults,
    "retired_setting_keys_parts": settings_defaults,
    "VALID_SUBAGENTS_MODES": settings_scales,
    "normalize_subagents_mode": settings_scales,
    "VALID_TASK_REVIEW_MODES": settings_scales,
    "normalize_task_review_mode": settings_scales,
    "mode_word": settings_scales,
    "OWNER_COVERAGE_KEY": safety_config,
    "OWN_LIFE_COVERAGE_KEY": safety_config,
    "SAFETY_RECHECK_MODEL_KEY": safety_config,
    "SAFETY_RECHECK_ACCOUNT_KEY": safety_config,
    "SAFETY_RECHECK_PROCESSING_KEY": safety_config,
    "SAFETY_RECHECK_KEYS": safety_config,
    "_resolved_recheck_signature": safety_config,
    "resolve_safety_second_check": safety_config,
    "SUPERVISOR_AXES": safety_config,
    "_own_life_seed": safety_config,
    "_own_life_upgrade_seed": safety_config,
    "supervisor_process_inputs": safety_config,
    "supervisor_levels": safety_config,
    "supervisor_settings_view": safety_config,
    "_safety_values": safety_config,
    "_resolved_safety_configuration": safety_config,
    "_fast_row": safety_config,
    "_same_checker": safety_config,
    "_proposal_input": safety_config,
    "safety_configuration_requires_owner": safety_config,
    "SupervisorOwnerRefusal": safety_config,
    "normalize_consciousness_safety": safety_config,
    "OWNER_RULES_KEY": safety_config,
    "_RULES_ADDRESS": safety_config,
    "owner_rules_section": safety_config,
    # A managed deployment's organization rules ride the same section under their own provenance.
    "organization_rules_section": safety_config,
    # Which coverage setting a call meets: work a linked Ouroboros's letter began meets my
    # own life's (safety.py, peer_replies.py, peer_letters.py), everything else follows work_kind.
    "coverage_kind": safety_config,
    "_owner_rules": safety_config,
    # The Supervisor's model with its lane, one reader for a document and a live send.
    "safety_route": model_slots,
    "MODEL_ROLE_OPTION_KEYS": model_slots,
    "_whole_tier_map": model_slots,
    "WORKER_READY_CEILING_SEC": runtime_limits,
    # A spawned direct-Restart successor's bounded wait for its exiting parent's data-root admission.
    "SERVER_ADMISSION_WAIT_SEC": runtime_limits,
    # The server's interpreter switch interval (``server_entrypoint.shorten_switch_interval``).
    "SERVER_SWITCH_INTERVAL_SEC": runtime_limits,
    # The server's young-generation collection threshold (``server_entrypoint.raise_gc_threshold``).
    "SERVER_GC_THRESHOLD0": runtime_limits,
    "STOP_ADMISSION_DRAIN_SEC": runtime_limits,
    "REPO_WRITER_DRAIN_SEC": runtime_limits,
    "MACOS_HANDOFF_FULLSCREEN_WAIT_SEC": runtime_limits,
    # The supervisor loop's bounded events pass and the budget-projection retry interval.
    "SUPERVISOR_EVENT_BATCH_MAX_EVENTS": runtime_limits,
    "SUPERVISOR_EVENT_BATCH_MAX_SEC": runtime_limits,
    "SUPERVISOR_EVENT_TAKE_MAX_EVENTS": runtime_limits,
    "SUPERVISOR_BRIDGE_STOP_CHECK_SEC": runtime_limits,
    "BUDGET_PROJECTION_RETRY_SEC": runtime_limits,
    # The usage store display read's short wait (then the fact is reported unavailable).
    "USAGE_DISPLAY_LOCK_TIMEOUT_SEC": runtime_limits,
    # The kill-and-reap bound of one captured local Git read (vcs_read history and identity).
    "GIT_READ_CAPTURE_TIMEOUT_SEC": runtime_limits,
    "VERIFICATION_CMP_TIMEOUT_SEC": runtime_limits,
    "IMMEDIATE_SETTINGS": settings_scales,
    "RESTART_REQUIRED_SETTINGS": settings_scales,
    # When a saved choice is consumed (the Settings row's timing): one label over the sets above, the route
    # keys and the keys the consciousness clock reads at each wake decision.
    "CONSCIOUSNESS_CLOCK_SETTINGS": settings_scales,
    "setting_effect": settings_scales,
    # The owner's optional cap on acting tasks: its key, legacy value, disk format and its reads (pool-capacity D).
    "OWNER_CAP_KEY": settings_scales,
    "MODEL_CAP_KEY": settings_scales,
    "OPTIONAL_VALUE_KEYS": settings_scales,
    "OWNER_CAP_LEGACY": settings_scales,
    "OWNER_CAP_FORMAT_KEY": settings_scales,
    "document_optional_value": settings_scales,
    # The one reading of the sum for each month: the money gates', the loader's and the save's.
    "monthly_sum": settings_scales,
    # The owner's optional number of one root's acting subagents (owner, 21.11.2026), and the table of such numbers.
    "SUBAGENT_CAP_KEY": settings_scales,
    "SUBAGENT_CAP_LEGACY": settings_scales,
    "SUBAGENT_CAP_FORMAT_KEY": settings_scales,
    "OWNER_NUMBERS": settings_scales,
    "WAKE_MAX_KEY": settings_scales,
    "WAKE_MAX_LEGACY": settings_scales,
    "WAKE_MAX_FORMAT_KEY": settings_scales,
    # The owner's optional limit on requests per model, and the one read seam that takes a shipped value saved
    # before either number became optional as not chosen (owner cap 09.11, model limit 13.11).
    "MODEL_CAP_LOCAL": settings_scales,
    "MODEL_CAP_LEGACY": settings_scales,
    "MODEL_CAP_FORMAT_KEY": settings_scales,
    "model_cap_value": settings_scales,
    "_UNCHOSEN_SAVED": settings_scales,
    "unchosen_saved_document": settings_scales,
    # The built-in model's GPU layers every save once wrote (0) read once as Auto inside the document, whatever
    # the document's spelling of the number (owner, 29.11.2026).
    "LOCAL_GPU_KEY": settings_scales,
    "LOCAL_GPU_LEGACY": settings_scales,
    "LOCAL_GPU_FORMAT_KEY": settings_scales,
    "_UNCHOSEN_LAUNCH": settings_scales,
    # The local runtime chosen alone as the fallback, kept beside a saved blank chain.
    "LOCAL_FALLBACK_ONLY_KEY": settings_scales,
    "saved_number": settings_scales,
    # An explicit root starting effort is validated against the effort scale it names.
    "requested_effort": settings_scales,
    # The lane-era global review effort, frozen as the legacy skill-review fingerprint literal.
    "REVIEW_POOL_DEFAULT_EFFORT": settings_scales,
    # The owner's effort range: its keys, the owner-facing tiers, the tolerant read, the Cyber
    # Pro predicate, the clamp, the one effort decision and its recorded fact.
    "EFFORT_RANGE_KEYS": settings_scales,
    "EFFORT_FORMAT_KEY": settings_scales,
    "normalize_effort_document": settings_scales,
    "normalize_legacy_effort_settings": settings_scales,
    "OWNER_EFFORT_TIERS": settings_scales,
    "EFFORT_SOURCES": settings_scales,
    "_tier": settings_scales,
    "effort_range": settings_scales,
    "clamp_effort_into": settings_scales,
    "choose_effort": settings_scales,
    "effort_fact": settings_scales,
    "effort_fact_says": settings_scales,
    "effort_fact_phrase": settings_scales,
    # The retired role effort keys the range replaced (the RC auditor's note class).
    "EFFORT_RANGE_RETIRED_SETTING_KEYS": settings_defaults,
    # Replaceable interface: a saved value (blank included) wins over the environment, an absent key
    # stays the environment's, and a merged write does not author it (config read and persist seams).
    "SAVED_CHOICE_SETTINGS": settings_defaults,
    "unauthored_saved_choices": settings_defaults,
    # The explicitly chosen GitHub code copy: the marker of a saved choice and the older whole-form blank it tells
    # apart (config read and persist seams, the GitHub origin endpoint).
    "GITHUB_LOCAL_REVISION": settings_defaults,
    "legacy_github_blank": settings_defaults,
    # A saved clear can override launch input unlike a legacy whole-form blank.
    "EXPLICIT_BLANKS_KEY": settings_defaults,
    "EXPLICIT_BLANK_KEYS": settings_defaults,
    "explicit_blank_choices": settings_defaults,
    "store_explicit_blanks": settings_defaults,
    "get_finalization_grace_sec": runtime_limits,
    "CHILD_RESUME_CONFIRM_WAIT_SEC": runtime_limits,
    "PROMOTE_CONFIRM_WAIT_SEC": runtime_limits,
    "get_promote_confirm_wait_sec": runtime_limits,
    "ROUTING_MANIFEST_RESULT_ROWS": runtime_limits,
    "get_routing_manifest_result_rows": runtime_limits,
    "get_model_substitution_redos": runtime_limits,
    "NETWORK_WAIT_BACKOFF_MAX_SEC": runtime_limits,
    "MODEL_ACCOUNTS_KEY": model_slots,
    "MODEL_CONTEXT_WINDOWS_KEY": model_slots,
    "MODEL_PROCESSING_PREFERENCES_KEY": model_slots,
    "role_tier_document": model_slots,
    "PROCESSING_PREFERENCE_KEY": model_slots,
    "PROCESSING_PREFERENCES": model_slots,
    "task_processing_preference": model_slots,
    # One send's tier for the destination it is bound to, and a moved waiting send's: a tier confirmed for one
    # destination (the Main chat's Ultrafast) is asked of that destination alone.
    "send_processing_preference": model_slots,
    "send_processing_options": model_slots,
    "processing_on_target": model_slots,
    "moved_send_processing_options": model_slots,
    # The role whose work one send serves: a fallback row's is the work's own binding, so the built-in lane's
    # template switch and a fresh start's count follow the work, not the fallback slot (context_fit, llm_local).
    "served_work_role": model_slots,
    "normalize_processing_preference": model_slots,
    "resolve_processing_preference": model_slots,
    # Main and call tiers, including Ultrafast, and their /api/state projection.
    "CALL_TIERS": model_slots,
    "normalize_call_tier": model_slots,
    "processing_tiers": model_slots,
    "MODEL_ROLE_SETTINGS": model_slots,
    "ROLE_FOLLOWS": model_slots,
    "log": model_slots,
    "_ENV_RETIRED_PROCESSING_WARNED": model_slots,
    "_role_breaks_follow": model_slots,
    "_follow_chain": model_slots,
    "_same_physical_route": model_slots,
    "_authored_role_option_with_owner": model_slots,
    "_effective_slot_view": model_slots,
    "_fill_retired_processing": model_slots,
    "retained_processing_pair": model_slots,
    "chat_takes_retired_processing": model_slots,
    "migrate_retired_processing_preference": model_slots,
    "fill_retained_processing": model_slots,
    "apply_retired_processing_for_env_slots": model_slots,
    "carry_env_slot_processing_migration": model_slots,
    "_legacy_env_processing_preference": model_slots,
    "normalize_model_role_options": model_slots,
    "model_role_option": model_slots,
    "model_role_option_with_owner": model_slots,
    # Subscription pins and windows belong to the role's configured source on its engine.
    "_authored_role_option": model_slots,
    "_configured_option_route": model_slots,
    "ACCELERATED_TIERS": model_slots,
    "FAST_BIND_PREFIX": model_slots,
    "fast_bind_target": model_slots,
    "fast_roles": model_slots,
    "launch_fast_roles": model_slots,
    "carried_role_fast": model_slots,
    "withheld_role_fast": model_slots,
    "_witnessed_payer": model_slots,
    "_fast_witness": model_slots,
    "_role_fast": model_slots,
    "_bind_fast": model_slots,
    "tier_on_route": model_slots,
    "valid_processing_revision": model_slots,
    "_current_revision": model_slots,
    "captured_tier": model_slots,
    "_row_tier_on_route": model_slots,
    "_task_tier": model_slots,
    "_send_route": model_slots,
    "WaitTier": model_slots,
    "ProfileUltrafast": model_slots,
    "_check_frozen_pin": model_slots,
    # The reviewer's own slot role, and the catalog id Main's reviewer carries.
    "reviewer_model_role": model_slots,
    "_CATALOG_MAIN_REVIEW_ROLE": model_slots,
    "acting_model_role": model_slots,
    "_acting_task_role": model_slots,
    "task_model_role": model_slots,
    "task_model_binding": model_slots,
    "prepared_model_binding": model_slots,
    "route_binding": model_slots,
    "kept_route_binding": model_slots,
    "send_binding_options": model_slots,
    "SafetySlotWatch": model_slots,
    "SAFETY_SLOT_WATCH": model_slots,
    "safety_slot_watch": model_slots,
    "apply_wait_rebind": model_slots,
    "apply_model_role_override": model_slots,
    "_persisted_role": model_slots,
    "model_role_local_key": model_slots,
    "saved_model_role_binding": model_slots,
    "model_role_setting_keys": model_slots,
    # A model as shown, and as a place without a local box saves it.
    "local_lane_label": model_slots,
    "own_lane_text": model_slots,
    "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC": runtime_limits,
    "CLAUDEXOR_OPERATOR_STOP_TIMEOUT_SEC": runtime_limits,
    "CLAUDEXOR_STOP_EXIT_WAIT_SEC": runtime_limits,
    # Thread-export and retirement responses may re-hash all named bytes before answering.
    "CLAUDEXOR_WHOLE_BYTES_READ_SEC": runtime_limits,
    # A remote engine's SSH transport bounds (``remote_engines``): one short command, the forward's readiness,
    # one whole staged copy or result.
    "REMOTE_ENGINE_SSH_COMMAND_SEC": runtime_limits,
    "REMOTE_ENGINE_FORWARD_READY_SEC": runtime_limits,
    "REMOTE_ENGINE_TRANSFER_SEC": runtime_limits,
    # The native platform build envelope is owned by the common runtime-limits leaf.
    "EXTERNAL_PLATFORM_UPDATE_TIMEOUT_SEC": runtime_limits,
    # Consciousness settings scaffolding: the alarm's SSOT default interval, the closed
    # autonomy enum and the readers for the three consciousness keys.
    "WAKE_DEFAULT_SEC": runtime_limits,
    "WAKE_RETRY_MAX_SEC": runtime_limits,
    "CONSCIOUSNESS_AUTONOMY_LEVELS": runtime_limits,
    "get_consciousness_autonomy": runtime_limits,
    "get_consciousness_daily_usd": runtime_limits,
    "get_consciousness_max_tasks": runtime_limits,
    "get_bg_wakeup_min_sec": runtime_limits,
    "get_bg_wakeup_max_sec": runtime_limits,
    # The host-only free-space floor of a helper's local input copies, with its environment key.
    "HELPER_INPUT_RESERVE_KEY": runtime_limits,
    "helper_input_reserve_bytes": runtime_limits,
    # Governance tiers: the share of a reviewer's usable window tier-2 documents may take inline.
    "REVIEW_GOVERNANCE_INLINE_SHARE": runtime_limits,
    # The pooled worker's short acceptance-fence ack wait (one wait, one re-send, then a typed unknown).
    "ACCEPTANCE_FENCE_ACK_WAIT_SEC": runtime_limits,
    "get_acceptance_fence_ack_wait_sec": runtime_limits,
    # #1196 optional bounds: the shared positive-or-unlimited vocabulary (also the review-cycle
    # cap's), the legacy finite values of documents that predate it, and their readers.
    "UNLIMITED": settings_scales,
    "UNLIMITED_ALIASES": settings_scales,
    "parse_positive_or_unlimited": settings_scales,
    "OPTIONAL_BOUND_LEGACY": settings_scales,
    "_WARNED_OPTIONAL_BOUNDS": settings_scales,
    "optional_bound_value": settings_scales,
    "defaults_for_settings_document": settings_scales,
    "EXISTING_DOCUMENT_DEFAULTS": settings_scales,
    "_optional_bound_setting": runtime_limits,
    "get_max_rounds": runtime_limits,
    "IDLE_LEASE_MAX_SEC": runtime_limits,
    # #939: the numeric duration resolver is a leaf; config supplies its settings seam.
    "_CURRENT_TASK_CEILING": runtime_limits,
    "explicit_execution_timeout_sec": runtime_limits,
    "resolve_task_execution_timeout_sec": runtime_limits,
    # MCP task sessions and their browser-policy callback: fixed structural bounds.
    "MCP_TASK_SESSION_CLOSE_WAIT_SEC": runtime_limits,
    "MCP_TASK_SESSION_RETURN_WAIT_SEC": runtime_limits,
    "MCP_TASK_SESSION_IDLE_POLL_SEC": runtime_limits,
    "MCP_BROWSER_GUARD_READ_SEC": runtime_limits,
    "MCP_BROWSER_GUARD_LINE_BYTES": runtime_limits,
    "MCP_BROWSER_GUARD_WORKERS": runtime_limits,
    "MCP_BROWSER_GUARD_PENDING": runtime_limits,
    "MCP_STDIO_STDERR_TAIL_BYTES": runtime_limits,
    "OAUTH_MIN_VALID_MAX_SEC": runtime_limits,
    "MCP_STDIO_STDERR_NOTE_BYTES": runtime_limits,
    "MCP_OAUTH_HTTP_TIMEOUT_SEC": runtime_limits,
    "MCP_OAUTH_LOCK_WAIT_SEC": runtime_limits,
    "RESTART_NOTICE_SAVE_WAIT_SEC": runtime_limits,
    "RESTART_NOTICE_SAVE_POLL_SEC": runtime_limits,
}

_MOVED_OWNERS = {
    "get_safety_mode": safety_config,
    "safety_configuration": safety_config,
    "_guard_safety_configuration": safety_config,
    "_migrate_consciousness_safety": safety_config,
    "get_safety_model": model_slots,
    "WORKER_SPAWN_GRACE_SEC": runtime_limits,
    "ARTIFACT_COMPRESSION_TIMEOUT_SEC": runtime_limits,
    "WORKER_READY_WINDOW_SEC": runtime_limits,
    "WORKER_READY_MAX_ATTEMPTS": runtime_limits,
    "EXTENSION_STREAM_CHUNK_BYTES": runtime_limits,
    "EXTENSION_CHILD_CLEANUP_GRACE_SEC": runtime_limits,
    "LAUNCHER_STOP_GRACE_SEC": runtime_limits,
    "SERVER_GRACEFUL_SHUTDOWN_TIMEOUT_SEC": runtime_limits,
    "NESTED_SETTLEMENT_MARGIN_SEC": runtime_limits,
    "NETWORK_WAIT_NOTE_INTERVAL_SEC": runtime_limits,
    "NETWORK_WAIT_BACKOFF_START_SEC": runtime_limits,
    "TCP_KEEPALIVE_IDLE_SEC": runtime_limits,
    "TCP_KEEPALIVE_INTERVAL_SEC": runtime_limits,
    "TCP_KEEPALIVE_PROBE_COUNT": runtime_limits,
    "EXTENSION_STREAM_METADATA_BYTES": runtime_limits,
    "WS_RELAY_BURST": runtime_limits,
    "WS_RELAY_REFILL_PER_SEC": runtime_limits,
    "CLAUDEXOR_STARTUP_WAIT_SEC": settings_defaults,
    "CLAUDEXOR_STARTUP_POLL_SEC": settings_defaults,
    "CLAUDEXOR_ADMISSION_WAIT_SEC": settings_defaults,
    "CLAUDEXOR_ADMISSION_POLL_SEC": settings_defaults,
    "ENDPOINT_AUTHORED_SETTINGS": settings_defaults,
    "ENDPOINT_WRITTEN_SETTINGS": settings_defaults,
    "ENDPOINT_WRITERS": settings_defaults,
    # v6.104.0 upstream: the OpenRouter shipped-model defaults arrive in the
    # vocabulary leaf the v7 split created for exactly this class of fact.
    "OPENROUTER_DEFAULTS": settings_defaults,
    "OPENROUTER_REVIEW_DEFAULTS": settings_defaults,
    "FINALIZATION_GRACE_DEFAULT_SEC": settings_defaults,
    "OWNER_STOP_OUTER_CAP_SEC": settings_defaults,
    "RETIRED_SETTING_KEYS": settings_defaults,
    # ABI 7.0 (ABI-7b): the comma-list classification INSIDE the retirement
    # SSOT, born in this leaf (not an extraction) for the RC auditor to snap.
    "RETIRED_COMMA_LIST_SETTING_KEYS": settings_defaults,
    # The stage-2 close-out's second classification inside that same SSOT: the
    # retired keys whose successor SETTING the table states, so the first-boot
    # notice can name it instead of claiming there is none.
    "RETIRED_SETTING_SUCCESSORS": settings_defaults,
    # PR-3 (review pool): the third classification inside the retirement SSOT —
    # the review-lane keys whose stored value is MIGRATED into reviewer rows of
    # the subagent catalog at load (`review_pool_migration`), never dropped — and
    # the one «migrated» class line the RC auditor and the boot notice share.
    "REVIEW_POOL_MIGRATED_SETTING_KEYS": settings_defaults,
    "REVIEW_POOL_MIGRATION_CLASS_LINE": settings_defaults,
    # D-07: the ONE sentence both the read seam's log line and the boot-time
    # owner chat notice say about retired keys, next to the tables it reads.
    "retired_setting_keys_notice": settings_defaults,
    "SETTINGS_DEFAULTS": settings_defaults,
    "SETTINGS_KEYS_NOT_EXPORTED_TO_ENV": settings_defaults,
    "SUPERVISOR_LIVENESS_DEADLINE_DEFAULT_SEC": settings_defaults,
    "_DISK_AUTHORED_SETTINGS": settings_defaults,
    "settings_env_keys": settings_defaults,
    "EFFORT_SCALE": settings_scales,
    "PROMPT_CACHE_TTL_SCALE": settings_scales,
    "VALID_RUNTIME_MODES": settings_scales,
    "VALID_SAFETY_MODES": settings_scales,
    "_RUNTIME_MODE_RANK": settings_scales,
    "_SAFETY_MODE_RANK": settings_scales,
    "clamp_effort_to": settings_scales,
    "effort_one_step_down": settings_scales,
    "effort_rank": settings_scales,
    "normalize_runtime_mode": settings_scales,
    "normalize_safety_mode": settings_scales,
    "resolve_effort": settings_scales,
    "resolve_prompt_cache_ttl": settings_scales,
    "_LEGACY_SLOT_RENAMES": model_slots,
    # ABI-4 (F3.2): the typed resolved-model destination lives with the slot
    # vocabulary leaf (D02-owner seam) and is re-exported by the facade.
    "ResolvedModelTarget": model_slots,
    "_main_model": model_slots,
    "_parse_model_list": model_slots,
    "get_consciousness_model": model_slots,
    "get_fallback_models": model_slots,
    "get_heavy_model": model_slots,
    "get_image_input_mode": model_slots,
    "get_light_model": model_slots,
    "get_vision_model": model_slots,
    "migrate_legacy_slot_keys": model_slots,
    "parse_fallback_chain": model_slots,
    "_exclusive_direct_remote_provider_env": review_model_routes,
    "adaptive_quorum": review_model_routes,
    "resolved_review_model_target": review_model_routes,
    "BODY_MAINTENANCE_INTERVAL_SEC": runtime_limits,
    "MAX_ACTIVE_SUBAGENTS_HARD_CAP": runtime_limits,
    # Upstream reshaped the hard-cap assignment into a tuple that also binds the
    # nesting ceiling (`MAX_ACTIVE_..., MAX_SUBAGENT_DEPTH_... = 500, 10`), so the
    # unrowed twin rides the rowed statement into the same owner leaf.
    "MAX_SUBAGENT_DEPTH_HARD_CAP": runtime_limits,
    "_bounded_positive_int_setting": runtime_limits,
    "_clamped_number_setting": runtime_limits,
    # get_acceptance_reserve_pct / get_acceptance_review_est_sec left with the task-acceptance launch
    # floor (the review fold); their two keys are retired in settings_defaults.
    "get_llm_transport_read_timeout_sec": runtime_limits,
    "get_claudexor_quota_refresh_timeout_sec": runtime_limits,
    "get_claudexor_harness_install_timeout_sec": runtime_limits,
    "get_onboarding_snapshot_timeout_sec": runtime_limits,
    "get_settings_document_lock_timeout_sec": runtime_limits,
    "get_direct_turn_stop_wait_sec": runtime_limits,
    "get_max_active_subagents_per_root": runtime_limits,
    "get_max_subagent_depth": runtime_limits,
    "get_max_workers": runtime_limits,
    "get_post_task_evolution_budget_usd": runtime_limits,
    "get_restart_drain_max_sec": runtime_limits,
    "get_safety_call_timeout_sec": runtime_limits,
    "get_safety_max_tokens": runtime_limits,
    "get_search_code_wall_sec": runtime_limits,
    "get_supervisor_liveness_deadline_sec": runtime_limits,
    "get_task_abs_ceiling_sec": runtime_limits,
    "get_task_idle_timeout_sec": runtime_limits,
    "get_vision_caption_timeout_sec": runtime_limits,
    "get_ui_translation_timeout_sec": runtime_limits,
    "get_websearch_timeout_sec": runtime_limits,
}

# The settings-file lifecycle, the path roots and the owner-only ratchets stay with the
# parent: every one of them reads or writes ``config.SETTINGS_PATH``/``config.DATA_DIR``,
# or the in-process boot runtime-mode pin, which a leaf could only see through a
# back-edge into its own parent.
_PARENT_RETAINED = (
    "SETTINGS_PATH", "DATA_DIR", "APP_ROOT", "REPO_DIR", "PID_FILE", "PORT_FILE", "HOME",
    "_BOOT_RUNTIME_MODE", "_guard_live_settings_write", "_settings_file_value",
    "_settings_flag_enabled", "_settings_lock_path", "_acquire_settings_lock",
    "_release_settings_lock", "_coerce_setting_value", "load_settings",
    "load_settings_lock_held", "save_settings", "prepare_settings_for_persist",
    "apply_settings_to_env", "get_runtime_mode", "get_context_mode",
    "get_owner_context_mode", "initialize_runtime_mode_baseline",
    "_guard_context_mode_lowering", "_guard_safety_mode_lowering",
)


def _top_level_names(path: pathlib.Path) -> set[str]:
    names: set[str] = set()
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
            # Upstream binds the two subagent hard caps in one tuple statement.
            for target in node.targets:
                if isinstance(target, ast.Tuple):
                    names.update(e.id for e in target.elts if isinstance(e, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


def _imports(nodes) -> set[str]:
    """These files all live directly in ouroboros. Check every name independently of the test selector."""
    names = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.module == "ouroboros" or (node.level == 1 and node.module is None):
                names.update(f"ouroboros.{alias.name}" for alias in node.names)
            elif node.module:
                names.add(f"ouroboros.{node.module}" if node.level else node.module)
    return names


def test_settings_leaves_never_import_their_parent():
    # A negative check alone stays green if the reader stops recognising one spelling.
    for spelling in ("import os, ouroboros.config as cfg, sys", "from ouroboros import utils, config as cfg, loop",
                     "from . import config", "from ouroboros.config import load_settings", "from .config import load_settings"):
        assert "ouroboros.config" in _imports(ast.parse(spelling).body), spelling
    for module in _LEAVES:
        tree = ast.parse(pathlib.Path(module.__file__).read_text(encoding="utf-8"))
        if module is safety_config:
            # Its functions may reach config through the package, but never import from config directly.
            assert not any(
                (isinstance(node, ast.ImportFrom) and (node.module == "ouroboros.config"
                                                       or (node.level == 1 and node.module == "config")))
                or (isinstance(node, ast.Import) and any(a.name == "ouroboros.config" for a in node.names))
                for node in ast.walk(tree)
            ), module.__name__
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    node.body = []
        assert "ouroboros.config" not in _imports(ast.walk(tree)), module.__name__


def test_provider_models_reads_the_shared_leaves_instead_of_importing_config():
    """The former config <-> provider_models tangle: ``provider_models`` needed the
    fallback chain and the shipped defaults, and could only reach them by importing
    its own importer at call time. Both now live in leaves both sides import."""
    tree = ast.parse(pathlib.Path(provider_models.__file__).read_text(encoding="utf-8"))
    assert "ouroboros.config" not in _imports(ast.walk(tree))
    # Preserve the direct module-body imports; do not count imports in TYPE_CHECKING or call-time code.
    assert {"ouroboros.model_slots", "ouroboros.settings_defaults"} <= _imports(tree.body)
    assert provider_models.parse_fallback_chain is model_slots.parse_fallback_chain
    assert provider_models.SETTINGS_DEFAULTS is settings_defaults.SETTINGS_DEFAULTS
    assert provider_models.OPENROUTER_DEFAULTS is settings_defaults.OPENROUTER_DEFAULTS
    assert (provider_models.OPENROUTER_REVIEW_DEFAULTS
            is settings_defaults.OPENROUTER_REVIEW_DEFAULTS)


def test_execution_bound_resolution_keeps_leaf_and_facade_defaults_separate(monkeypatch):
    task = {"execution_timeout_sec": 900}
    ceiling = "OUROBOROS_TASK_ABS_CEILING_SEC"
    reads: list[str] = []

    def observed_setting(key, default=None):
        reads.append(key)
        return settings_integrity.runtime_setting(key, default)

    monkeypatch.setattr(runtime_limits, "get_task_abs_ceiling_sec", lambda: reads.append(ceiling) or 300)
    monkeypatch.setattr(config, "get_task_abs_ceiling_sec", lambda: reads.append(ceiling) or 600)
    for module in (runtime_limits, config):
        monkeypatch.setattr(module, "runtime_setting", observed_setting)
    assert runtime_limits.resolve_task_execution_timeout_sec(task) == 300
    assert runtime_limits.resolve_task_execution_timeout_sec({"execution_timeout_sec": 100}) == 100
    assert config.resolve_task_execution_timeout_sec(task) == 600
    assert config.resolve_task_execution_timeout_sec({"execution_timeout_sec": 100}) == 100
    monkeypatch.setenv(ceiling, "50")  # A direct environment lookup must not lower the supplied snapshot.
    reads.clear()
    for resolver in (runtime_limits.resolve_task_execution_timeout_sec, config.resolve_task_execution_timeout_sec):
        assert resolver(task, global_ceiling=None) == 900
        assert resolver(task, global_ceiling=120) == 120
        # An explicit snapshot is not lowered by the current setting, and a shorter task budget still binds.
        assert resolver(task, global_ceiling=750) == 750
        assert resolver({"execution_timeout_sec": 100}, global_ceiling=120) == 100
        assert resolver({}, global_ceiling=None) is None
    assert ceiling not in reads  # whoever passes a snapshot has already read the setting
    monkeypatch.setattr(config, "get_task_abs_ceiling_sec", lambda: None)
    assert config.resolve_task_execution_timeout_sec(task) == 900


def test_config_facade_reexports_every_moved_identity():
    """``config`` keeps the exact objects, so every existing importer and every
    ``monkeypatch.setattr(config, ...)`` consumer sees no identity change."""
    for name, owner in _MOVED_OWNERS.items():
        assert hasattr(config, name), name
        assert getattr(config, name) is getattr(owner, name), name
    owned = {name for module in _LEAVES for name in vars(module)}
    assert set(_MOVED_OWNERS) <= owned
    assert config.EXTERNAL_PLATFORM_UPDATE_TIMEOUT_SEC is runtime_limits.EXTERNAL_PLATFORM_UPDATE_TIMEOUT_SEC


def test_settings_file_lifecycle_and_path_roots_stay_with_the_parent():
    parent_names = _top_level_names(pathlib.Path(config.__file__))
    assert set(_PARENT_RETAINED) <= parent_names
    for module in _LEAVES:
        leaf_names = _top_level_names(pathlib.Path(module.__file__))
        assert not (leaf_names & set(_PARENT_RETAINED)), module.__name__


def test_settings_extraction_owner_inventory_is_exact():
    """Every extracted or explicitly added name has exactly one declared owner."""
    owners = {**_MOVED_OWNERS, **_ADDED_OWNERS}
    seen: dict[str, str] = {}
    for module in _LEAVES:
        for name in _top_level_names(pathlib.Path(module.__file__)):
            assert name not in seen, f"{name} owned by {seen.get(name)} and {module.__name__}"
            seen[name] = module.__name__
            assert owners.get(name) is module, f"{module.__name__} owns an unmapped name: {name}"
    assert set(seen) == set(owners)


@pytest.mark.parametrize("value", [None, "0", " 0 "])
def test_the_helper_input_reserve_is_off_only_when_unset_or_zero(monkeypatch, value):
    key = runtime_limits.HELPER_INPUT_RESERVE_KEY
    monkeypatch.delenv(key, raising=False)
    if value is not None:
        monkeypatch.setenv(key, value)
    assert runtime_limits.helper_input_reserve_bytes() == 0

    # The host can change the floor after a task took its snapshot.
    snapshot = settings_integrity.task_settings_snapshot({}, {key: "8192"})
    with settings_integrity.task_settings_scope(snapshot):
        assert settings_integrity.runtime_setting(key) == "8192"
        assert runtime_limits.helper_input_reserve_bytes() == 0
        if value is None:
            for floor in (1, 4097, (64 << 30) + 1):  # below a block, across a block and beyond 32 bits
                monkeypatch.setenv(key, str(floor))
                assert runtime_limits.helper_input_reserve_bytes() == floor
            monkeypatch.delenv(key)
            assert runtime_limits.helper_input_reserve_bytes() == 0


@pytest.mark.parametrize("value", ["", " ", "\t\n ", "-1", "1MB", "1.5"])
def test_a_blank_or_malformed_helper_input_reserve_is_refused_by_name_and_never_echoed(monkeypatch, value):
    """A supplied blank would otherwise turn a chosen floor off without a word."""
    key = "OUROBOROS_HELPER_INPUT_RESERVE_BYTES"  # written out: the reader's constant would follow a mistaken rename
    assert runtime_limits.HELPER_INPUT_RESERVE_KEY == key

    def refusal(raw: str) -> str:
        monkeypatch.setenv(key, raw)
        with pytest.raises(ValueError) as caught:
            runtime_limits.helper_input_reserve_bytes()
        message = str(caught.value)
        assert re.search(rf"\b{key}\b", message)
        if raw.strip():
            assert raw.casefold() not in message.casefold()
        return message

    message = refusal(value)
    if value and not value.strip():  # Compare whitespace variants; an empty value may have its own diagnostic.
        assert message == refusal(value + " ")
    elif value == "-1":
        refusal("-2")  # -1 alone would also match the reader's sentinel for a failed conversion
