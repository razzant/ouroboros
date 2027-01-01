"""Ouroboros — numeric runtime settings and bounds.

Worker count, task liveness windows, reviewer budgets,
subagent caps and delegation windows, plus fixed process and transport
bounds. Clamped settings use shipped values for malformed input. The optional
host-environment helper input reserve instead refuses copying on malformed input;
only an unset value or zero disables the reserve.
"""

from __future__ import annotations

import math
import os
from typing import Optional

from ouroboros.settings_defaults import (
    FINALIZATION_GRACE_DEFAULT_SEC,
    SETTINGS_DEFAULTS,
    SUPERVISOR_LIVENESS_DEADLINE_DEFAULT_SEC,
)
from ouroboros.settings_integrity import runtime_setting
from ouroboros.settings_scales import optional_bound_value

# Local controls keep their cadence even as operation status reads thin out.
CLAUDEXOR_MODEL_POLL_INTERVAL_SEC = 0.25


def claudexor_model_poll_ticks(elapsed: float) -> int:
    """Control ticks per status read, by seconds since create. Poll at 0.25, 1, then 2 seconds."""
    return 1 if elapsed < 10 else 4 if elapsed < 60 else 8


# Existing CLI RPC (10s), termination confirmation (20s), and process startup slack.
CLAUDEXOR_OPERATOR_STOP_TIMEOUT_SEC = 35.0
# Physical exit observation after a clean operator-stop receipt, not a task deadline.
CLAUDEXOR_STOP_EXIT_WAIT_SEC = 5.0
# Phone-native source compilation exceeds ten minutes; one contained platform
# preparation may run for an hour, independently of ordinary tool/harness calls.
EXTERNAL_PLATFORM_UPDATE_TIMEOUT_SEC = 3600.0
# Kill-and-reap bound for one captured local Git read (vcs_read history/identity); it sits
# inside the default ToolEntry envelope so the reader reports and reaps before the loop abandons.
GIT_READ_CAPTURE_TIMEOUT_SEC = 300.0
# The executor's byte comparison has its own wait, separate from the verification command.
VERIFICATION_CMP_TIMEOUT_SEC = 60
# Read bound for one Claudexor answer the engine gives only after re-hashing every byte it names (a thread export
# item, a thread retirement or its abandon); expiry leaves the outcome unknown, never refused.
CLAUDEXOR_WHOLE_BYTES_READ_SEC = 900.0
# A remote engine's SSH transport (``remote_engines``): one short command (descriptor, token, a folder step), the
# loopback forward's readiness, and one whole staged copy or result patch streamed over SSH. Transport bounds,
# never a judgment of the work: an expired command is stopped here and its effect on the host stays unknown.
REMOTE_ENGINE_SSH_COMMAND_SEC = 30.0
REMOTE_ENGINE_FORWARD_READY_SEC = 15.0
REMOTE_ENGINE_TRANSFER_SEC = 1800.0


EXTENSION_STREAM_CHUNK_BYTES = 64 * 1024
# Exit/pipe-drain grace after a response ends; never a response lifetime timer.
EXTENSION_CHILD_CLEANUP_GRACE_SEC = 2
# Ordinary close (#1142): the launcher waits this long for the server to exit before the group SIGKILL
# fallback; uvicorn's graceful drain of open HTTP/WS tasks is bounded to the second value so the lifespan
# teardown — the terminal-custody write `kill_workers` — starts well inside the first. The pair is one
# budget, not two knobs: raise the drain only with the launcher wait (which ships with a release).
LAUNCHER_STOP_GRACE_SEC = 10.0
# A warm macOS source handoff's wait for its windows to leave native full screen (about a second of animation);
# it only delays a refusal. Panic and Quit never wait for it.
MACOS_HANDOFF_FULLSCREEN_WAIT_SEC = 10.0
SERVER_GRACEFUL_SHUTDOWN_TIMEOUT_SEC = 3.0
# Boot rollback waits only for connector-local writes; short slices let Stop end the wait.
RESTART_NOTICE_SAVE_WAIT_SEC = 5.0
RESTART_NOTICE_SAVE_POLL_SEC = 0.05
# A process-ending stop waits at most this long for launches and Resumes already writing their marks to hand
# over to the still-running pool before it names returns and retires the pool (``pause_admission``). On Quit
# it follows the supervisor join and precedes the custody write: at most this much more of the launcher wait above.
# A returning stop then waits at most this long again, within a grace it began, for the durable host admissions
# already writing before it takes its list (``queue.settle_durable_admissions``; its later list, the remainder).
STOP_ADMISSION_DRAIN_SEC = 2.0
# One window of an update, Replace or Restore door, spent at most twice before any author is interrupted: on
# the direct turns already running (``workers.drain_repo_writers``), then on the server's own maintenance
# children it asked to end (``maintenance.child.settle``). Neither wait decides anything by itself: what is
# still unsettled at its end declines the request with the pool untouched.
REPO_WRITER_DRAIN_SEC = 30.0
# A direct Restart's spawned successor (Windows, POSIX exec fallback) starts while its parent still
# holds the data root: admission waits the same handoff the old port gets (find_free_port), no longer.
SERVER_ADMISSION_WAIT_SEC = 10.0
# The server's interpreter switch interval (CPython's default 0.005 s): a computing thread is asked to hand the lock
# over after this long when another thread waits (owner, 14.11.2026, #3399; ``server_entrypoint``). No setting.
SERVER_SWITCH_INTERVAL_SEC = 0.001
# The server's young-generation collection threshold (CPython's default 700 net new container objects): a large
# JSON decode no longer runs a collection under the interpreter lock every 700 objects (owner, 15.11.2026, #3399;
# ``server_entrypoint``). The older generations keep CPython's thresholds. No setting.
SERVER_GC_THRESHOLD0 = 20_000
NESTED_SETTLEMENT_MARGIN_SEC = 30  # Structural ordering margin, not a cognition timeout.
# The longest slice of a transport wait: between two of its durable rows and two renewals of its lease (``loop_transport``).
NETWORK_WAIT_NOTE_INTERVAL_SEC = 300
# First free-redial pause of a transport-wait episode; doubles per wait iteration up to the existing 60s transient backoff cap (Q10: an existing bound, not a new knob).
NETWORK_WAIT_BACKOFF_START_SEC = 4.0
NETWORK_WAIT_BACKOFF_MAX_SEC = 60.0
# TCP keepalive for long-lived remote LLM sockets (idle threshold, probe interval, probe count): kernel probes
# detect a silently dropped NAT/VPN mapping instead of hanging to the read timeout; platform_layer builds the options.
TCP_KEEPALIVE_IDLE_SEC = 60
TCP_KEEPALIVE_INTERVAL_SEC = 60
TCP_KEEPALIVE_PROBE_COUNT = 5
# One response frame may carry metadata or a body chunk; never a total response cap.
EXTENSION_STREAM_METADATA_BYTES = 512 * 1024
# Only the out-of-process WS relay is limited: the existing reserve refills gradually.
WS_RELAY_BURST = 60
WS_RELAY_REFILL_PER_SEC = 1.0
# MCP task sessions (mcp_task_session) and their browser-policy callback (mcp_browser_guard): structural
# bounds, not cognition timeouts. A caller waits CLOSE_WAIT for a session's end (inside the loop's MCP timeout
# + 3 s outer margin; the SDK's own shutdown continues on the worker) and RETURN_WAIT for an answered call's end
# record; an idle session notices a departed server within IDLE_POLL. One policy question must arrive within
# GUARD_READ of its acceptance and fit GUARD_LINE_BYTES (the asker sends a larger body as unavailable);
# GUARD_WORKERS decide at once and GUARD_PENDING questions (deciding or waiting) are held, more are refused.
# A stdio server's stderr is logged at its transport's end as at most STDERR_TAIL_BYTES of whole last lines. That
# bounds only the read and the record's lines, not the file: the server writes its temporary stderr file directly, so
# a task session's file grows on disk with whatever its server writes until the loop ends (no ring buffer).
MCP_TASK_SESSION_CLOSE_WAIT_SEC = 2.0
MCP_TASK_SESSION_RETURN_WAIT_SEC = 1.0
MCP_TASK_SESSION_IDLE_POLL_SEC = 0.25
MCP_BROWSER_GUARD_READ_SEC = 10.0
MCP_BROWSER_GUARD_LINE_BYTES = 32 * 1024 * 1024
MCP_BROWSER_GUARD_WORKERS = 16
MCP_BROWSER_GUARD_PENDING = 64
MCP_STDIO_STDERR_TAIL_BYTES = 64 * 1024
MCP_STDIO_STDERR_NOTE_BYTES = 2 * 1024  # the last words a failure shows; the log keeps the longer tail
# The most a caller of the OAuth client (oauth_engine.current_token) may ask a token to stay valid: a stored
# token that expires sooner is refreshed first (a transport bound, not a refresh schedule).
OAUTH_MIN_VALID_MAX_SEC = 300.0
# A remote MCP sign-in (mcp_oauth): one authorization-server request is bounded by HTTP_TIMEOUT; a refresh holds
# its server's lock for one such request, so a second process waits at most LOCK_WAIT before it is told.
MCP_OAUTH_HTTP_TIMEOUT_SEC = 30.0
MCP_OAUTH_LOCK_WAIT_SEC = 45.0


# Worker-pool spawn bounds (structural constants, not env knobs). Grace after a full-pool spawn before the crash
# detector counts dead workers (up to ~60s to init: spawn + pip); workers.py binds it as `_SPAWN_GRACE_SEC`, the extension import-staging sweep reads it too.
WORKER_SPAWN_GRACE_SEC = 90.0
# Readiness window for ONE spawned/respawned slot: unassignable until the child's own `worker_ready` row lands; alive
# but silent past this = torn down and replaced. A child's own entry progress permits one longer window for
# expensive extension loading; an empty mock install does not establish production startup latency.
# Readiness is a contract distinct from process liveness
# (`proc.is_alive`, worker_health.py) and from the task idle rail (queue_timeouts.py): a deadlocked child is alive.
WORKER_READY_WINDOW_SEC = 90.0
# Consecutive readiness failures of one slot before it is parked and reported (three strikes).
WORKER_READY_MAX_ATTEMPTS = 3
# One extension for a child that wrote its own entry progress, measured from birth, never from the last poll.
WORKER_READY_CEILING_SEC = 300.0

# Bound the manager transfer separately from the supervisor pass. A fast backlog can use
# several transfers before bridge intake; the time check is between handlers, not preemption.
SUPERVISOR_EVENT_TAKE_MAX_EVENTS = 100
SUPERVISOR_EVENT_BATCH_MAX_EVENTS = 500
SUPERVISOR_EVENT_BATCH_MAX_SEC = 2.0
# A held progress write's bridge wait observes plain stop Events without acquiring the inbox from the signal path.
SUPERVISOR_BRIDGE_STOP_CHECK_SEC = 0.1
# Existing body bookkeeping cadence; unchanged technical debt waits for the next
# pass while current observation and explicit requests remain independent.
BODY_MAINTENANCE_INTERVAL_SEC = 20.0
# After a compatibility budget-projection write returned False or raised (unknown or stale ledger
# marker, corrupt ledger), the loop keeps the projection dirty and retries no more often than this,
# so a frozen-marker install cannot render the ledger every turn forever.
BUDGET_PROJECTION_RETRY_SEC = 30.0


def _clamped_number_setting(key: str, *, low, high=float("inf"), cast=float):
    """Env-or-default numeric setting clamped to [low, high]; a typo falls back to the
    shipped default. SSOT for the clamped scalar getters below — the seven of them were
    byte-identical except for key, caster and bounds (P7 DRY)."""
    try:
        value = cast(runtime_setting(key, "") or SETTINGS_DEFAULTS[key])
    except (TypeError, ValueError):
        value = cast(SETTINGS_DEFAULTS[key])
    return max(low, min(value, high))


def _bounded_positive_int_setting(key: str, *, default: int, hard_max: int, min_value: int = 1) -> int:
    """Bounded int setting; below ``min_value`` it is a typo and falls back to ``default``. Only
    subagent depth passes 0 — there an explicit 0 is a real owner choice, not unset (owner Q26)."""
    raw = runtime_setting(key, SETTINGS_DEFAULTS.get(key, default))
    try:
        parsed = int(raw)
    except (TypeError, ValueError):
        parsed = default
    if parsed < min_value:
        parsed = default
    return max(min_value, min(parsed, hard_max))


def get_max_workers() -> Optional[int]:
    """The owner's optional cap on acting project tasks, read live on every pass: None is no number (the machine's
    memory is the limit); a typo reads finite, never as no cap (``settings_scales.optional_bound_value``)."""
    return optional_bound_value("OUROBOROS_MAX_WORKERS", runtime_setting("OUROBOROS_MAX_WORKERS"))


def get_task_idle_timeout_sec() -> int:
    """Silence window: a managed task with no REAL progress (its own last_progress_at)
    AND no progressing subtree for this long gets dated attention, never a stop (#1376).
    A call's unopened replacement connection also waits for accounting no longer than this.
    The periodic 30s process heartbeat is liveness, NOT progress."""
    return _clamped_number_setting("OUROBOROS_TASK_IDLE_TIMEOUT_SEC", low=60, cast=int)


def _optional_bound_setting(key: str, *, low: int) -> Optional[int]:
    """Env-or-default optional bound (``settings_scales.optional_bound_value``): ``None`` = no
    bound, else at least ``low``. An absent variable is the shipped default; an explicitly empty
    or malformed one is a typo and takes the finite legacy fallback, never "no bound"."""
    raw = runtime_setting(key)
    value = optional_bound_value(key, SETTINGS_DEFAULTS[key] if raw is None else raw)
    return None if value is None else max(low, value)


def get_max_rounds() -> Optional[int]:
    """The total round limit of one task loop; ``None`` = no limit (the shipped default).
    A Place turn adds none; only a retained pre-Places Presence turn still carries the positive
    inline cap it was admitted with (``loop.carried_inline_round_cap``), the narrower binds."""
    return _optional_bound_setting("OUROBOROS_MAX_ROUNDS", low=1)


def get_task_abs_ceiling_sec() -> Optional[int]:
    """Absolute wall-clock backstop per task, independent of activity; ``None`` = no lifetime
    bound (the shipped default). Budget/cost and an explicit deadline stay separate hard axes,
    and a productively-waiting orchestrator is never killed by a flat wall-clock timer. An
    accepted positive value applies as written; a typo takes the finite legacy fallback."""
    return _optional_bound_setting("OUROBOROS_TASK_ABS_CEILING_SEC", low=1)


_CURRENT_TASK_CEILING = object()


def explicit_execution_timeout_sec(task: dict) -> Optional[float]:
    """A task's additive API/CLI execution budget; absent, zero or invalid adds no bound."""
    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    raw = task.get("execution_timeout_sec")
    if raw is None:
        raw = metadata.get("execution_timeout_sec")
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if not isinstance(raw, bool) and math.isfinite(value) and value > 0 else None


def resolve_task_execution_timeout_sec(task: dict, *, global_ceiling=_CURRENT_TASK_CEILING) -> Optional[float]:
    """One pause-excluded execution bound: the narrower of the task budget and the global ceiling.

    Calendar ``deadline_at`` and the submit-relative ``timeout_sec`` stay separate axes.
    A caller holding a settings snapshot passes its ceiling instead of rereading it.
    """
    if global_ceiling is _CURRENT_TASK_CEILING:
        global_ceiling = get_task_abs_ceiling_sec()
    owner = task.get("_execution_owner") if isinstance(task.get("_execution_owner"), dict) else {}
    if owner.get("lane") == "conversation" and owner.get("kind") in {"direct", "presence"}:
        # An owner's or a correspondent's turn carried by the conversation lane has no
        # project ceiling: it runs as long as its dialogue lives (#1959, "the bubble is the
        # work"), as it did in the server process; Stop and its own deadline bound it.
        global_ceiling = None
    bounds = [float(value) for value in (explicit_execution_timeout_sec(task), global_ceiling) if value is not None]
    return min(bounds) if bounds else None


# How long one typed in-flight fact (a cognitive operation lease, a review drain's in-slot
# mark) may spare the idle rail when its task has no finite execution bound, so a lost
# terminal row cannot hide silence forever. Attention only: it never stops, times out or
# narrows the operation it describes, which an explicit window, deadline or lifetime bounds
# or nothing does. Structural, not a settings key.
IDLE_LEASE_MAX_SEC = 21600


def get_model_substitution_redos() -> int:
    """How many times one round may be asked again after the route served ANOTHER
    model. Each redo is a new operation, so the ceiling is small on purpose: the
    configured model fallback chain owns the case where the whole pool substitutes."""
    return _clamped_number_setting("OUROBOROS_SERVED_MODEL_REDOS", low=0, high=5, cast=int)


def get_restart_drain_max_sec() -> int:
    return _clamped_number_setting(
        "OUROBOROS_RESTART_DRAIN_MAX_SEC", low=0, cast=lambda v: int(float(v)))


def get_safety_max_tokens() -> int:
    """Output-token budget for safety-supervisor LLM calls (parse-bug fix)."""
    return _clamped_number_setting("OUROBOROS_SAFETY_MAX_TOKENS", low=256, high=16384, cast=int)


def get_safety_call_timeout_sec() -> float:
    """Transport timeout for safety-supervisor LLM calls (prevents indefinite hang)."""
    return _clamped_number_setting("OUROBOROS_SAFETY_CALL_TIMEOUT_SEC", low=5.0, high=600.0)


def get_ui_translation_timeout_sec() -> float:
    """Transport ceiling of ONE translation-generator batch call (`ui_translation.py`)."""
    return _clamped_number_setting("OUROBOROS_UI_TRANSLATION_TIMEOUT_SEC", low=10.0, high=600.0)


def get_websearch_timeout_sec() -> float:
    """Per-attempt transport timeout for provider-backed web_search calls."""
    return _clamped_number_setting("OUROBOROS_WEBSEARCH_TIMEOUT_SEC", low=30.0, high=3600.0)


def get_llm_transport_read_timeout_sec() -> float:
    """Default httpx read/write timeout for no_proxy LLM clients (v6.54.3, D).

    The DEAD-SOCKET bound, not a latency target; explicit per-call timeouts win."""
    return _clamped_number_setting("OUROBOROS_LLM_TRANSPORT_READ_TIMEOUT_SEC", low=60.0, high=7200.0)


def get_claudexor_quota_refresh_timeout_sec() -> int:
    return _clamped_number_setting("OUROBOROS_CLAUDEXOR_QUOTA_REFRESH_TIMEOUT_SEC", low=1, high=90, cast=int)


def get_claudexor_harness_install_timeout_sec() -> int:
    return _clamped_number_setting("OUROBOROS_CLAUDEXOR_HARNESS_INSTALL_TIMEOUT_SEC", low=1, cast=int)


def get_onboarding_snapshot_timeout_sec() -> int:
    """Bound of the single Claudexor snapshot read during onboarding completion (#464)."""
    return _clamped_number_setting("OUROBOROS_ONBOARDING_SNAPSHOT_TIMEOUT_SEC", low=1, high=300, cast=int)


def get_settings_document_lock_timeout_sec() -> int:
    """Bound of the in-process settings-document lock (one read-merge-write plus its effects)."""
    return _clamped_number_setting("OUROBOROS_SETTINGS_DOCUMENT_LOCK_TIMEOUT_SEC", low=1, high=300, cast=int)


def get_direct_turn_stop_wait_sec() -> float:
    """How long custody waits for a stopped direct-chat turn to reach its next round boundary."""
    return _clamped_number_setting("OUROBOROS_DIRECT_TURN_STOP_WAIT_SEC", low=0, high=10, cast=float)


# How long a pooled worker waits for ONE answer to a root-admission-seal request (the
# ``acceptance_fence`` event of its historical name); it re-sends
# the same request once and waits this long again, then the outcome is a typed unknown. Short
# by design: the idle rail does not count heartbeats as progress, so this wait is never
# lengthened to ride out a stalled supervisor. Structural, not a settings key.
ACCEPTANCE_FENCE_ACK_WAIT_SEC = 10.0


def get_acceptance_fence_ack_wait_sec() -> float:
    return ACCEPTANCE_FENCE_ACK_WAIT_SEC


# Bound the one choice-receipt wait at a voluntary cold sleep, never a retry window.
CHILD_RESUME_CONFIRM_WAIT_SEC = 10.0


# How long an act whose next step depends on its outcome looks for the supervisor's DURABLE
# receipt: my own move, model switch and restart, and my human's click on a routing card. A note
# or a start to another work never waits: it is answered as queued, and a refusal comes back
# (``supervisor.steering``). Short by design: a busy supervisor is cured by a later read of the
# same receipt, never by a longer wait. Structural, not a settings key.
PROMOTE_CONFIRM_WAIT_SEC = 15.0


def get_promote_confirm_wait_sec() -> float:
    return PROMOTE_CONFIRM_WAIT_SEC


# How many of a lane's newest ROOT results one routing manifest offers as continuation
# candidates. A HINT window: what promote ACCEPTS is a predicate (same project, a root, a
# readable result, not live), so a root older than this window stays addressable in its own
# room. Structural, not a settings key.
ROUTING_MANIFEST_RESULT_ROWS = 16


def get_routing_manifest_result_rows() -> int:
    return ROUTING_MANIFEST_RESULT_ROWS


def get_vision_caption_timeout_sec() -> int:
    return _clamped_number_setting("OUROBOROS_VISION_CAPTION_TIMEOUT_SEC", low=1, cast=int)


def get_supervisor_liveness_deadline_sec(settings: Optional[dict] = None) -> int:
    """Supervisor-loop stall deadline in seconds (0 disables the watchdog)."""
    raw = runtime_setting("OUROBOROS_SUPERVISOR_LIVENESS_DEADLINE_SEC")
    if raw is None and isinstance(settings, dict):
        raw = settings.get("OUROBOROS_SUPERVISOR_LIVENESS_DEADLINE_SEC")
    try:
        parsed = int(raw)
    except (TypeError, ValueError):
        parsed = int(SUPERVISOR_LIVENESS_DEADLINE_DEFAULT_SEC)
    return max(0, parsed)


def get_post_task_evolution_budget_usd() -> float:
    """Start floor of a post-task promotion: below this remaining global budget (USD) a pending
    request is dropped instead of starting its campaign. 0 (default) adds no floor beyond the
    ordinary TOTAL_BUDGET admission; it is no per-cycle or per-window budget and caps no cycle."""
    return _clamped_number_setting("OUROBOROS_POST_TASK_EVOLUTION_BUDGET_USD", low=0.0)


# Share of a reviewer's USABLE window that CHANGE-CLASS governance may occupy
# inline (`tools/governance_context.py` tiers 2 and 3 together): the handbook
# sections the change activates and, for a packet row, the architecture sections
# that name a touched file. The rest of both books arrives as navigation the
# reviewer reads on demand, so a 272K-token governance corpus can never crowd
# out the change itself. Structural, not a settings key.
REVIEW_GOVERNANCE_INLINE_SHARE = 0.20


# Per-root active-child ceiling (v6.82: 50->500) and absolute host-visible nesting ceiling, used by supervisor gates and ARCHITECTURE §7.
MAX_ACTIVE_SUBAGENTS_HARD_CAP, MAX_SUBAGENT_DEPTH_HARD_CAP = 500, 10


def get_max_active_subagents_per_root() -> Optional[int]:
    """The owner's optional number of one root's acting subagents, read live at every admission: None is no number
    (how many to call is the mind's; the pool's memory admission and the hard cap still bound the tree); a typo reads
    finite, never as no number (``settings_scales.optional_bound_value``); above the hard cap it reads as the cap."""
    value = optional_bound_value("OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT",
                                 runtime_setting("OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT"))
    return None if value is None else min(value, MAX_ACTIVE_SUBAGENTS_HARD_CAP)


def get_max_subagent_depth() -> int:
    """Structural nesting cap; 0 = NO delegation at all (every child refused, root tasks still
    run). Before v6.79.0 a configured 0 was silently rewritten to 2, so "no-swarm" delegated."""
    return _bounded_positive_int_setting(
        "OUROBOROS_MAX_SUBAGENT_DEPTH",
        default=int(SETTINGS_DEFAULTS["OUROBOROS_MAX_SUBAGENT_DEPTH"]),
        hard_max=MAX_SUBAGENT_DEPTH_HARD_CAP,
        min_value=0,
    )


# Consciousness wake-ups. The interval between wakes is the MODEL's choice (``set_next_wakeup``), never below
# ``get_bg_wakeup_min_sec`` nor above the longest wait the owner gave, if any (``get_bg_wakeup_max_sec``);
# WAKE_DEFAULT_SEC is the interval used when it has chosen none — 55 minutes, just under the default
# ``OUROBOROS_PROMPT_CACHE_TTL`` of 1 h, so the shared prefix is still warm on TTL-metered routes when the next
# wake lands. A wake that did not happen (it failed or was refused) is tried again within WAKE_RETRY_MAX_SEC,
# however long a sleep was chosen. SSOT for the alarm; ``consciousness.py`` adopts these readers in P2.
WAKE_DEFAULT_SEC = 3300
WAKE_RETRY_MAX_SEC = 14400
CONSCIOUSNESS_AUTONOMY_LEVELS = ("observe", "act", "full")
# A DISPLAY reader of the usage store (heartbeat cost fields, the ``llm_usage`` budget
# refresh, loop-thread budget pre-checks, ``/api/state``, the cost views) waits at most
# this long for the store, then reports the fact unavailable: a 45 s wait on the
# supervisor loop or a gateway thread starves every worker behind it. Money never
# reads through this bound — ``reserve_attempt`` keeps the full monetary timeout.
USAGE_DISPLAY_LOCK_TIMEOUT_SEC = 0.25


def get_consciousness_autonomy() -> str:
    """What a consciousness wake may do: ``observe`` | ``act`` | ``full``. A closed enum read the
    ``resolve_effort`` way — an unknown value is a typo, not a new level, and falls back to the
    shipped default rather than widening or silently disabling what consciousness may do."""
    value = str(runtime_setting("OUROBOROS_CONSCIOUSNESS_AUTONOMY", "") or "").strip().lower()
    if value in CONSCIOUSNESS_AUTONOMY_LEVELS:
        return value
    return str(SETTINGS_DEFAULTS["OUROBOROS_CONSCIOUSNESS_AUTONOMY"])


def get_consciousness_daily_usd() -> float:
    """Rolling-24h USD ceiling on consciousness spend — its wakes plus the tasks they start.
    ``0`` is a real owner choice, not unset: consciousness may not spend at all."""
    return _clamped_number_setting("OUROBOROS_CONSCIOUSNESS_DAILY_USD", low=0.0)


def get_consciousness_max_tasks() -> int:
    """How many consciousness-started tasks may run at once; ``0`` = never start tasks (the explicit
    zero of ``get_max_subagent_depth``). The hard max is a sanity ceiling — the real bounds are the
    daily allowance and the worker pool, not this number."""
    return _bounded_positive_int_setting(
        "OUROBOROS_CONSCIOUSNESS_MAX_TASKS",
        default=int(SETTINGS_DEFAULTS["OUROBOROS_CONSCIOUSNESS_MAX_TASKS"]),
        hard_max=32,
        min_value=0,
    )


def get_bg_wakeup_min_sec() -> int:
    """Lower bound of the wake-up interval, floored at 60s so a typo cannot busy-wake the tick."""
    return _clamped_number_setting("OUROBOROS_BG_WAKEUP_MIN", low=60, cast=int)


def get_bg_wakeup_max_sec() -> Optional[int]:
    """The owner's longest wait between wake-ups; ``None`` is no number, the mind's own choice (a typo reads finite,
    ``settings_scales.optional_bound_value``). Never below the lower bound, so an inverted pair collapses to a
    fixed interval instead of an empty range."""
    value = optional_bound_value("OUROBOROS_BG_WAKEUP_MAX", runtime_setting("OUROBOROS_BG_WAKEUP_MAX"))
    return None if value is None else max(get_bg_wakeup_min_sec(), value)


HELPER_INPUT_RESERVE_KEY = "OUROBOROS_HELPER_INPUT_RESERVE_BYTES"


def helper_input_reserve_bytes() -> int:
    """The free-space floor, in bytes, that every local copy of a helper's read-only inputs keeps on its volume
    (``delegate_readonly_inputs``); unset or 0 keeps none and measures nothing; a blank or non-number is malformed.
    Host-only: the installation's environment, never a setting. Only a start that copies reads it, so a malformed
    value refuses that start by name, never by its own text, instead of copying without the floor its operator chose."""
    raw = os.environ.get(HELPER_INPUT_RESERVE_KEY)
    if raw is None:
        return 0
    try:
        floor = int(raw.strip())
    except ValueError:
        floor = -1
    if floor < 0:
        raise ValueError(f"{HELPER_INPUT_RESERVE_KEY} must be a whole number of bytes, 0 or more")
    return floor


def get_search_code_wall_sec() -> float:
    """Total wall-clock budget (seconds) for ONE search_code call — bounds both the rg
    directory walk and the batched rg loop so a scan over a very large root cannot run
    unbounded. Env/setting: ``OUROBOROS_SEARCH_CODE_WALL_SEC`` (floored at 5s)."""
    return _clamped_number_setting("OUROBOROS_SEARCH_CODE_WALL_SEC", low=5.0)


def get_finalization_grace_sec(settings: Optional[dict] = None) -> int:
    """Grace window in seconds: env, else the ``settings`` argument, else the
    shipped default — the ``_clamped_number_setting`` shape. Deliberately NO
    ``load_settings()`` fallback: the caller's document or the environment
    answers, so a read-only observer (``task_pacing._reserve_sec``) reads no
    settings file."""
    raw = runtime_setting("OUROBOROS_FINALIZATION_GRACE_SEC")
    if raw is None and isinstance(settings, dict):
        raw = settings.get("OUROBOROS_FINALIZATION_GRACE_SEC")
    try:
        parsed = int(raw)
    except (TypeError, ValueError):
        parsed = int(FINALIZATION_GRACE_DEFAULT_SEC)
    return max(0, min(parsed, 300))
