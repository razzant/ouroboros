"""Isolated-server runner for evolution benchmark drivers (B-full, production-faithful).

Spawns a REAL isolated Ouroboros ``server.py`` against a throwaway repo clone + data
root on a free port, so a benchmark drives the ACTUAL supervisor loop (post-task
evolution -> reviewed commit -> os.execvpe restart -> verify_restart absorb) instead
of a headless ``ouroboros run`` that would attach to whatever server is on the
default port. The live Ouroboros is never touched: a unique port, an isolated clone,
and an isolated data root keep it fully separate.

Why a server (not headless): the post-task evolution signal is only consumed by the
supervisor tick inside ``server.py`` (``apply_pending_request`` +
``enqueue_evolution_task_if_needed``); ``ouroboros run`` is a thin HTTP client.

Model: tests/test_ui_smoke_playwright.py::direct_server_with_data +
devtools/benchmarks/terminal_bench/harbor_installed_agent.py.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import pathlib
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

if __package__ in {None, ""}:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from devtools.benchmarks.common.manifests import ACTIVE_MODEL_SLOT_KEYS, MODEL_SLOT_KEYS, runtime_attestation
from devtools.benchmarks.common.secrets import (
    grant_provider_credentials,
    isolated_credential_grants,  # noqa: F401 (re-export)
    run_flat_credential_keys,
)
from ouroboros.context_mode_compat import normalize_context_mode_compat
from ouroboros.model_slots import migrate_legacy_slot_keys
from ouroboros.platform_layer import (
    kill_pid_tree,
    subprocess_new_group_kwargs,
    terminate_process_tree,
)
from ouroboros.provider_models import (
    ALL_PROVIDER_CREDENTIAL_KEYS,
    CONNECTIONS_KEY,
    LEGACY_MODEL_SETTING_KEYS,
    provider_credential_plan,
)
from ouroboros.routing_policy import SETTINGS_KEY as MODEL_ROUTING_SETTINGS_KEY

_FINAL_STATUSES = {"completed", "failed", "cancelled", "rejected_duplicate"}

# Live/managed runtime env keys that must NEVER leak into an isolated benchmark server:
# the sanitized settings.json is the source of truth, so an inherited value here would
# silently route the throwaway server through the LIVE local-model/runtime/host config.
# SSOT for BOTH IsolatedServer._env() (process env) and the drivers' _seed_settings()
# (copied settings.json) so the two sanitizations can never drift apart.
STALE_INHERITED_ENV_KEYS = (
    "OUROBOROS_SERVER_HOST", "OUROBOROS_SERVER_PORT", "OUROBOROS_HOST_SERVICE_PORT",
    "OUROBOROS_APP_ROOT", "OUROBOROS_REPO_DIR", "OUROBOROS_DATA_DIR", "OUROBOROS_SETTINGS_PATH",
    "OUROBOROS_URL", "OUROBOROS_MANAGED_BY_LAUNCHER",
    "OUROBOROS_SETTINGS_SHA256",
    # The launcher-exported presentation posture describes the OPERATOR's desktop
    # process; an isolated benchmark server is a headless web process and must
    # not inherit "desktop_window".
    "OUROBOROS_PRESENTATION",
    # The parent-pinned runtime-mode baseline is exported to subprocesses and is PREFERRED
    # over settings.json (config.initialize_runtime_mode_baseline / get_runtime_mode), so an
    # inherited value would boot the isolated server in the LIVE mode instead of its own
    # advanced sandbox — strip it so the sanitized settings win.
    "OUROBOROS_BOOT_RUNTIME_MODE",
    "USE_LOCAL_MAIN", "USE_LOCAL_CODE", "USE_LOCAL_LIGHT", "USE_LOCAL_FALLBACK",
    "USE_LOCAL_CONSCIOUSNESS",
    # The review pool rides the roster (OUROBOROS_SUBAGENTS, stripped above); the
    # lane-era panel key is inert but must not leak either.
    "OUROBOROS_REVIEWER_SLOTS",
    # Owner/control SECRETS must never leak into the isolated server's env (untrusted
    # benchmark tasks run here). Provider creds are loaded from the sanitized settings.json.
    "GITHUB_TOKEN", "GITHUB_REPO", "OUROBOROS_NETWORK_PASSWORD",
)

# Allowlist for seeding an ISOLATED benchmark settings.json from live settings: ONLY provider
# credentials/endpoints, model slots, effort, and budget. Owner/control secrets and knobs
# (GITHUB_TOKEN, OUROBOROS_NETWORK_PASSWORD, transport/skill secrets, owner chat ids, etc.)
# are NEVER copied — the isolated data root is readable by untrusted benchmark tasks.
# Model-slot / effort / local-model key families; the private routing record is dropped below.
# NOTE the absent `GIGACHAT_` prefix: every provider credential family, GigaChat's included,
# is gated on the run's DECLARED slots below instead of riding an unconditional prefix.
_ISO_SETTINGS_ALLOW_PREFIX = ("OUROBOROS_MODEL", "OUROBOROS_EFFORT", "LOCAL_MODEL_")
# NON-credential review/budget/model keys. Provider credentials are deliberately NOT here —
# see grant_provider_credentials. Deliberately NOT a `*_API_KEY` pattern either: a custom
# skill secret could be named `<x>_API_KEY` and must NOT be copied.
_ISO_SETTINGS_ALLOW_EXACT = frozenset({
    # The roster carries the delegation actor AND the review pool (its marked rows).
    "OUROBOROS_SUBAGENTS",
    # The web search Source and Model are one choice: a ddgs pin's stale Model must not become
    # paid Auto search, nor an Anthropic pin's legacy bare id change meaning. Overrides still win.
    "OUROBOROS_WEBSEARCH_MODEL", "OUROBOROS_WEBSEARCH_BACKEND",
    # Review policy knobs (non-secret): must propagate so settings.json's result-review
    # config is honored by isolated benchmark servers (else it silently
    # falls back to the "auto" default and the end-of-task review never runs).
    "OUROBOROS_TASK_REVIEW_MODE",
    # Shared paid review-cycle ceiling (non-secret): bench templates pin it to
    # "unlimited" for methodology comparability; a live-settings pin must forward
    # into isolated bench servers the same way the other review knobs do.
    "OUROBOROS_REVIEW_MAX_CYCLES",
    # One-window false provenance tombstone: it travels with an explicit Low so
    # the isolated run keeps owner-Low/P3 semantics. Legacy true is normalized.
    "TOTAL_BUDGET", "OUROBOROS_PER_TASK_COST_USD", "OUROBOROS_CONTEXT_MODE",
    "OUROBOROS_CONTEXT_MODE_AUTO_LOW",
})


# Provider credentials the isolated agent legitimately needs in its env (kept, in the env-first mode
# only where a route of the run reads them: ``IsolatedServer._env``); every other
# secret-shaped inherited env var is stripped so untrusted benchmark tasks (which inherit the
# server env via shell tools) cannot read owner/skill secrets like TELEGRAM_BOT_TOKEN.
_PROVIDER_ENV_KEYS = frozenset({
    "OPENROUTER_API_KEY", "OPENAI_API_KEY", "OPENAI_COMPATIBLE_API_KEY",
    "CLOUDRU_FOUNDATION_MODELS_API_KEY", "ANTHROPIC_API_KEY", "MINIMAX_API_KEY",
    "DEEPSEEK_API_KEY",
    "ZAI_API_KEY",
    "GIGACHAT_CREDENTIALS", "GIGACHAT_PASSWORD",
})

# In the CyberGym wrapper the applied settings snapshot is the authority.  A
# parent process can still carry compatibility aliases and newer runtime knobs
# that are not present in ``SETTINGS_DEFAULTS``; retaining any of those would
# make an otherwise identical run depend on the operator shell.  Keep only the
# path/port values that this lifecycle writes back explicitly, plus one
# operational host-load lever: ``OUROBOROS_PREFLIGHT_TEST_WORKERS`` caps the
# xdist fan-out of the commit gate's hermetic pytest pass (read by
# ``preflight_probe._preflight_worker_count`` in the server process, never a
# model/credential/settings key, and still scrubbed from the candidate suite's
# own environment by ``preflight_runner._preflight_env``).  Without it every
# isolated server resolves ``-n auto`` to the host's CPU count.  This is scoped
# to ``settings_authoritative_env`` below; older env-first benchmark drivers
# retain their historical inheritance contract.
_AUTHORITATIVE_ENV_KEEP = frozenset({
    "OUROBOROS_APP_ROOT",
    "OUROBOROS_REPO_DIR",
    "OUROBOROS_DATA_DIR",
    "OUROBOROS_SETTINGS_PATH",
    "OUROBOROS_SERVER_HOST",
    "OUROBOROS_SERVER_PORT",
    "OUROBOROS_HOST_SERVICE_PORT",
    "OUROBOROS_PREFLIGHT_TEST_WORKERS",
})
_AUTHORITATIVE_ENV_PREFIXES = (
    "OUROBOROS_",
    "OPENROUTER_",
    "OPENAI_",
    "ANTHROPIC_",
    "MINIMAX_",
    "DEEPSEEK_",
    "ZAI_",
    "AIMLAPI_",
    "CLOUDRU_",
    "GIGACHAT_",
    "CLAUDE_",
    "MCP_",
    "USE_LOCAL_",
    "LOCAL_MODEL_",
    "HOST_SERVICE_",
)
_AUTHORITATIVE_ENV_EXACT = frozenset({
    # Legacy model/local aliases that predate the current settings registry.
    "OUROBOROS_MODEL_CODE",
    "OUROBOROS_VISION_MODEL",
    "OUROBOROS_MODEL_FALLBACK",
    "USE_LOCAL_CODE",
    "TOTAL_BUDGET",
})

# A strict isolated server receives the digest of the post-port-patch settings
# bytes in its child environment. The child verifies the same open-file bytes
# before applying defaults, so a replacement between parent preflight and child
# import cannot silently fall back to product defaults.
SETTINGS_INTEGRITY_ENV = "OUROBOROS_SETTINGS_SHA256"


def _settings_json_bytes(config: dict) -> bytes:
    """Serialize a settings snapshot exactly as it is written to disk."""
    return json.dumps(config, ensure_ascii=False, indent=2).encode("utf-8")


def _is_secret_env_key(key: str) -> bool:
    """A non-provider secret-shaped env var (token/secret/password/api-key/credentials), or the
    added API keys' rows (``OUROBOROS_CONNECTIONS``), whose fields carry their keys."""
    ku = str(key).upper()
    if ku in _PROVIDER_ENV_KEYS:
        return False
    return (
        "TOKEN" in ku or "SECRET" in ku or "PASSWORD" in ku
        or ku.endswith("_API_KEY") or ku.endswith("_CREDENTIALS") or ku == CONNECTIONS_KEY
    )


def _settings_document(path: pathlib.Path) -> dict:
    """A server's written settings file, ``{}`` when unreadable (its server then boots on the defaults)."""
    try:
        loaded = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def build_isolated_settings(
    live_cfg: dict,
    *,
    include_claude_sdk_defaults: bool = True,
    **overrides,
) -> dict:
    """Build an isolated benchmark settings.json from live settings: copy the non-credential
    model/effort/budget/review allowlist above, apply the explicit isolated overrides, and
    then narrow the grant from the run's DECLARED model slots and search legs to credentials
    its routes read. Runnable roster rows can select within that grant, not widen it.

    Owner/control secrets (GITHUB_TOKEN, OUROBOROS_NETWORK_PASSWORD, transport/skill secrets,
    owner knobs) were never copied and still are not. What changes here is narrower and was
    the real defect: the copied provider set used to be a function of whatever happened to be
    in the live settings file at launch, so a run pinned to OpenRouter still received direct
    ANTHROPIC_API_KEY / OPENAI_API_KEY / Cloud.ru / GigaChat credentials. A routing fallback
    could then spend outside the declared bucket while the manifest said otherwise, and two
    nominally identical runs could reach different providers invisibly — a pinned seed that
    pins the code but not the environment is not reproducible.

    Credentials travel in whole GROUPS (``PROVIDER_CREDENTIAL_GROUPS``), so a key never
    arrives without the endpoint/auth fields it is useless without (GigaChat
    CREDENTIALS+PASSWORD+endpoint+scope, Cloud.ru key+base_url), and only to built-in routes
    whose connection is on: a named connection travels as its own row, beside each built-in connection's saved on/off
    choice, never the whole saved list (``secrets.grant_provider_credentials``). An explicit override always
    wins over the derived grant for supported providers; strip-only kinds have no grant.
    Use ``isolated_credential_grants`` on the RESULT to record what was granted."""
    out: dict = {}
    for key, value in (live_cfg or {}).items():
        ks = str(key)
        if ks in LEGACY_MODEL_SETTING_KEYS:
            continue
        if ks in ALL_PROVIDER_CREDENTIAL_KEYS:
            continue  # gated below on the declared slots, never copied wholesale
        if ks in _ISO_SETTINGS_ALLOW_EXACT or ks.startswith(_ISO_SETTINGS_ALLOW_PREFIX):
            out[ks] = value
    # Slots as the isolated server reads them (``config.normalize_settings_raw``): a legacy spelling
    # names its renamed slot unless that slot is set, a blank included; an override keeps precedence.
    migrate_legacy_slot_keys(out)
    out.update(migrate_legacy_slot_keys(dict(overrides)))
    # Rules, tool bindings and recipient approvals belong to the originating installation.
    out.pop(MODEL_ROUTING_SETTINGS_KEY, None)
    # Historical manifest keys are never execution settings for a new run.
    for key in set(MODEL_SLOT_KEYS) - set(ACTIVE_MODEL_SLOT_KEYS):
        out.pop(key, None)
    if "OUROBOROS_CONTEXT_MODE" in overrides and "OUROBOROS_CONTEXT_MODE_AUTO_LOW" not in overrides:
        # A benchmark override is an explicit operator choice, not ambiguous legacy disk state.
        out["OUROBOROS_CONTEXT_MODE_AUTO_LOW"] = "false"
    out = normalize_context_mode_compat(out)
    plan = provider_credential_plan(out, include_claude_sdk_defaults=include_claude_sdk_defaults)
    grant_provider_credentials(live_cfg or {}, out, plan, overrides)
    return out


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _api(base_url: str, method: str, path: str, payload: dict | None = None, timeout: float = 60) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(base_url + path, data=data, method=method, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    return json.loads(raw) if raw.strip() else {}


def _api_status(base_url: str, method: str, path: str, payload: dict | None = None,
                timeout: float = 60) -> dict:
    """Like ``_api`` but returns ``{"status": <http status>, "body": {...}}`` and never
    raises for an error status.

    The owner control surface answers its REFUSALS typed (404 ``task_not_live``, 409
    ``cancel_pending``, 503 ``cancel_intent_projection_corrupt``, 202 ``pending``), and
    urllib turns every non-2xx into an exception — so a driver built on ``_api`` can only
    see "it threw", which is exactly the distinction an owner-control scenario has to
    assert. Transport failures (server gone) surface as ``status == 0``.
    """
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(base_url + path, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(resp.status)
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        status = int(exc.code)
        raw = exc.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, OSError) as exc:
        return {"status": 0, "body": {}, "error": repr(exc)}
    try:
        parsed = json.loads(raw) if raw.strip() else {}
    except ValueError:
        parsed = {}
    return {"status": status, "body": parsed if isinstance(parsed, dict) else {"raw": parsed}}


def seed_owner_state(data_root: pathlib.Path, *, evolution_enabled: bool = False) -> None:
    """Initialize a fresh isolated root before boot; never repair/reseed old state.

    The real boot completes this pending identity before admitting work. Defaults
    are valid here only because the existing initializer witnessed a fresh root.
    """
    from ouroboros import own_time_seed
    from supervisor import state, state_initialization

    root = pathlib.Path(data_root)
    state_path, lock_path = root / "state/state.json", root / "locks/state.lock"
    lock_fd = state.acquire_file_lock(lock_path)
    if lock_fd is None:
        raise state.StateUnavailable("lock_timeout", "benchmark seed")
    try:
        for path in (state_path, state_path.with_name("state.last_good.json")):
            status, _, detail = state.read_state_copy(path)
            if status != "missing":
                raise state.StateUnavailable("seed_requires_new_state", f"{path.name}: {status} {detail}")
        decision = state_initialization.initialization_decision(root, origin="isolated_benchmark")
        if not decision.get("create"):
            raise state.StateUnavailable(decision["reason"], str(decision.get("detail") or ""))
        st = state.ensure_state_defaults({"initialization_id": decision["initialization_id"], "owner_chat_id": 1,
                                          **own_time_seed.born(False)})  # a fresh root, never an older install
        if evolution_enabled:
            now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            state.atomic_write_text(root / "state/evolution_campaign.json", json.dumps({
                "schema_version": 1, "id": uuid.uuid4().hex[:8], "status": "active",
                "objective": "Autonomously improve Ouroboros from benchmark evidence.",
                "source": "benchmark", "started_at": now, "updated_at": now,
                "cycles_done": 0, "absorbed_cycles_done": 0,
            }))
            st["evolution_mode_enabled"] = True
        state.atomic_write_text(state_path, json.dumps(st))
    finally:
        state.release_file_lock(lock_path, lock_fd)


def campaign_summary(data_root: pathlib.Path) -> dict:
    """The durable campaign facts an absorb wait reasons about: evolution_campaign.json (presence, status,
    source, a pending ``active_transaction``, the newest transaction outcome, the absorbed counter) and the
    post-task promotion counter (``post_task_evolution_counter.json``: the decision ran at least once)."""
    state_dir = pathlib.Path(data_root) / "state"
    try:
        campaign = json.loads((state_dir / "evolution_campaign.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        campaign = {}
    campaign = campaign if isinstance(campaign, dict) else {}
    try:
        counter = int(json.loads((state_dir / "post_task_evolution_counter.json").read_text(encoding="utf-8"))["n"])
    except (OSError, ValueError, TypeError, KeyError):
        counter = 0
    history = [tx for tx in (campaign.get("transaction_history") or []) if isinstance(tx, dict)]
    return {"present": bool(campaign), "status": str(campaign.get("status") or ""),
            "source": str(campaign.get("source") or ""),
            "active_transaction": isinstance(campaign.get("active_transaction"), dict),
            "absorbed_cycles_done": int(campaign.get("absorbed_cycles_done") or 0),
            "history_len": len(history),
            "newest_outcome": str(history[-1].get("cycle_outcome") or "") if history else "",
            "post_task_counter": counter}


def absorb_idle_reason(campaign: dict, history_len_at_start: int = 0) -> str:
    """Typed non-confirmation of an idle lane (``IsolatedServer.wait_for_absorb``), relative to the wait's
    start so a resumed campaign's OLDER cycles never speak for this boundary: ``campaign_<status>`` (paused/
    stopped/completed wins), ``no_promotion`` (no campaign although an ``every_n`` post-task tick was
    recorded — the decision may still have declined), ``no_decision`` (no campaign, no tick recorded: ``llm``
    cadences write none), ``cycle_no_op`` / ``cycle_not_absorbed`` (a cycle newer than the wait ended without
    an absorb) or ``cycle_not_enqueued`` (a campaign that attached no new cycle)."""
    if campaign.get("status") in ("paused", "stopped", "completed"):
        return f"campaign_{campaign['status']}"
    if not campaign.get("present"):
        return "no_promotion" if campaign.get("post_task_counter") else "no_decision"
    if int(campaign.get("history_len") or 0) > int(history_len_at_start or 0):
        return "cycle_no_op" if campaign.get("newest_outcome") == "no_op" else "cycle_not_absorbed"
    return "cycle_not_enqueued"


def absorbed_cycles_done(data_root: pathlib.Path) -> int:
    """Read absorbed self-evolution cycle count from evolution_campaign.json."""
    path = pathlib.Path(data_root) / "state" / "evolution_campaign.json"
    try:
        return int(json.loads(path.read_text(encoding="utf-8")).get("absorbed_cycles_done") or 0)
    except (OSError, ValueError, TypeError):
        return 0


def patch_settings_ports(settings_path: pathlib.Path, *, host: str, port: int,
                         host_service_port: int, require_existing_object: bool = False,
                         expected_sha256: str | None = None) -> dict:
    """Write the chosen ports INTO a settings.json, returning the merged config.

    THE reason this exists rather than exporting the ports in the environment: the server
    applies settings.json OVER the environment at startup (``apply_settings_to_env``), so an
    env-only ``OUROBOROS_HOST_SERVICE_PORT`` is overwritten by whatever the settings file says
    — or by the 8767 default when it says nothing — and every server started from a shared
    template collides on that port. Shared with the generated OSWorld lanes, which need the
    same per-instance isolation ``IsolatedServer`` gets.
    """
    settings_path = pathlib.Path(settings_path)
    cfg: dict = {}
    raw: bytes | None = None
    try:
        raw = settings_path.read_bytes()
        if expected_sha256 is not None:
            observed_sha256 = hashlib.sha256(raw).hexdigest()
            if observed_sha256 != expected_sha256:
                raise RuntimeError("isolated settings snapshot changed")
        loaded = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        if require_existing_object:
            # Do not fall through to the legacy ports-only write after a strict
            # snapshot disappears or becomes malformed between reads.
            raise RuntimeError("isolated settings snapshot is unreadable") from exc
    else:
        if isinstance(loaded, dict):
            cfg = loaded
        elif require_existing_object:
            raise RuntimeError("isolated settings snapshot must be a JSON object")
    cfg["OUROBOROS_SERVER_HOST"] = host
    cfg["OUROBOROS_SERVER_PORT"] = int(port)
    cfg["OUROBOROS_HOST_SERVICE_PORT"] = int(host_service_port)
    if expected_sha256 is not None and raw is None:  # pragma: no cover - defensive invariant
        raise RuntimeError("isolated settings snapshot is unreadable")
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_bytes(_settings_json_bytes(cfg))
    return cfg


def supervisor_state_is_ready(state: dict) -> bool:
    """THE readiness contract for an Ouroboros server, from the frozen `/api/state` shape.

    `/api/health` answering 200 is NOT readiness: it can succeed while the supervisor is
    still starting, which is exactly why `supervisor_ready` exists as a separate field. A
    ready server also has at least one worker — `supervisor_ready` with `workers_total == 0`
    accepts a task that nothing will pick up. Shared so every launch path (this class and the
    generated OSWorld lanes) asks the same question instead of each inventing its own.
    """
    return bool(state.get("supervisor_ready")) and int(state.get("workers_total") or 0) > 0


@contextlib.contextmanager
def alarm_deferred():
    """Hold a SIGALRM that lands inside the block and deliver it once the block is done.

    A test's timeout alarm (pytest-timeout's signal method) raises from its handler wherever
    the main thread is. Landing inside a server stop it would unwind the stop before the
    forced kill and reap, and leave a live server for whatever runs next. Inside this block
    the cleanup runs to completion first; the held alarm then reaches the handler it was
    meant for, so the timeout still fails its test. Python runs signal handlers only in the
    main thread, so another thread needs no hold, and a host without SIGALRM has no alarm.
    """
    if not hasattr(signal, "SIGALRM") or threading.current_thread() is not threading.main_thread():
        yield
        return
    held: list = []
    previous = signal.signal(signal.SIGALRM, lambda _signum, frame: held.append(frame))
    try:
        yield
    finally:
        # None: a handler installed outside Python, which cannot be put back; the default stands in.
        signal.signal(signal.SIGALRM, signal.SIG_DFL if previous is None else previous)
        if held and callable(previous):
            previous(signal.SIGALRM, held[0])
        elif held and previous == signal.SIG_DFL:
            signal.raise_signal(signal.SIGALRM)


# ``server_control.restart_current_process`` ledgers a spawned successor (the POSIX
# fallback after a failed exec, the normal transfer on Windows) under this purpose.
RESTART_SUCCESSOR_PURPOSE = "server_restart_fallback"


def stop_restart_successors(data_root: pathlib.Path, *, grace_sec: float, rounds: int = 5) -> list[str]:
    """Stop every restart successor this run's own custody ledger proves live; return what stays unconfirmed.

    The original process exits 42 once its successor runs under another PID and group.
    Identity is the row this data root's ledger recorded, re-proved by its measured
    birth and command (``process_custody``), never a name, a port or a bare PID; an
    unreadable ledger or unmeasurable identity is reported, not signalled. A successor
    that itself restarted is found by the next read; ``rounds`` only bounds a restart loop.
    One that died before this stop is reported while its recorded group still runs.
    """
    from ouroboros.process_custody import process_stop_snapshot

    unconfirmed: list[str] = []
    handled: set = set()  # each successor is judged once
    for _ in range(rounds):
        try:
            rows = process_stop_snapshot(pathlib.Path(data_root), {RESTART_SUCCESSOR_PURPOSE})
        except OSError as exc:
            return [*unconfirmed, f"restart successor custody unreadable: {exc}"]
        fresh = [row for row in rows if _custody_key(row) not in handled]
        if not fresh:
            return unconfirmed + _leaderless_successor_groups(pathlib.Path(data_root), handled)
        for row in fresh:
            handled.add(_custody_key(row))
            unconfirmed += _stop_restart_successor(row, grace_sec)
    return [*unconfirmed, f"restart successors still appearing after {rounds} reads"]


def _custody_key(row: dict) -> tuple:
    """A ledger row's pid with its recorded birth/command."""
    return row.get("pid"), json.dumps(row.get("fingerprint"), sort_keys=True)


def _leaderless_successor_groups(data_root: pathlib.Path, handled: set) -> list[str]:
    """Recorded successor groups this stop never judged that still have live members.

    The live snapshot omits a successor that died first, but a child sharing its group (a
    plain ``subprocess.run``, as ``supervisor.git_ops`` runs git) can outlive it. Nothing
    re-proves who those members are, so they are reported and never signalled. As in the
    reaper's ``_service_group_survives_leader``, a measured foreign process at the group's
    own PID refutes the group: that PID could not be reused while the recorded group had
    members.
    """
    from ouroboros.process_containment import process_group_has_live_members
    from ouroboros.process_custody import _read_ledger_strict, measured_identity_mismatch

    readable, rows = _read_ledger_strict(data_root)
    if not readable:
        return ["restart successor custody unreadable after the stop"]
    found = []
    for row in rows:
        pid, pgid = int(row.get("pid") or 0), int(row.get("pgid") or 0)
        if (row.get("purpose") == RESTART_SUCCESSOR_PURPOSE and _custody_key(row) not in handled and pgid > 0
                and not (pgid == pid and measured_identity_mismatch(row)) and process_group_has_live_members(pgid)):
            found.append(f"restart successor {pid}: process group {pgid} still has live members, not signalled")
    return found


def _stop_restart_successor(row: dict, grace_sec: float) -> list[str]:
    """Graceful then forced stop of one ledgered successor, as ``stop`` treats the original server."""
    from ouroboros.platform_layer import (
        IS_WINDOWS, current_process_group_id, deliver_signal, kill_process_group_id, process_group_id,
        terminate_process_group_id,
    )
    from ouroboros.process_containment import process_group_has_live_members
    from ouroboros.process_custody import process_fingerprint_matches

    pid, pgid = int(row.get("pid") or 0), int(row.get("pgid") or 0)
    if not process_fingerprint_matches(row, require_measured=True):
        return [f"restart successor {pid}: identity unmeasurable, not signalled"]
    # Its own group, recorded at spawn and still led by it: the graceful signal reaches its workers too.
    group = pgid if pgid == pid and process_group_id(pid) == pgid != current_process_group_id() else 0

    def gone(within: float) -> bool:
        deadline = time.monotonic() + within
        while process_fingerprint_matches(row) or (group and process_group_has_live_members(group)):
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)
        return True

    if not IS_WINDOWS:  # Windows has no graceful signal for a process the caller did not start
        if group:
            terminate_process_group_id(group)
        else:
            deliver_signal(pid, graceful=True)
        if gone(grace_sec):
            return []
    if process_fingerprint_matches(row, require_measured=True):  # re-proved before forcing
        kill_pid_tree(pid, include_process_group=bool(group))
    elif group:
        kill_process_group_id(group)  # the leader left; its live group cannot have been reused
    return [] if gone(5.0) else [f"restart successor {pid}: exit unconfirmed after a forced stop"]


class IsolatedServer:
    """A throwaway Ouroboros server bound to an isolated clone + data root + port."""

    # How long the server's tree gets after SIGTERM before it is force-killed.
    stop_grace_sec = 15.0

    def __init__(self, clone: pathlib.Path, data_root: pathlib.Path, settings_path: pathlib.Path,
                 *, host: str = "127.0.0.1", settings_authoritative_env: bool = False,
                 expected_settings_sha256: str | None = None, stdio_path: pathlib.Path | None = None) -> None:
        self.clone = pathlib.Path(clone)
        self.data_root = pathlib.Path(data_root)
        self.settings_path = pathlib.Path(settings_path)
        self.host = host
        # Where the server's stdout and stderr go, appended (``None``: nowhere, the historical
        # DEVNULL). ``start`` hands the child the descriptor and closes only its own copy: the
        # process keeps writing through its in-place re-exec, and a failure before the first
        # import (a missing dependency, a syntax error) stays readable after the stop.
        self.stdio_path = pathlib.Path(stdio_path) if stdio_path else None
        # Some adapters inject one deliberately selected credential after this base
        # environment is built. Those adapters opt into settings-authoritative mode so
        # ambient provider/model settings cannot shadow the applied snapshot. The default
        # stays compatible with older env-first drivers (for example CLB's host path).
        self.settings_authoritative_env = bool(settings_authoritative_env)
        self.port = free_port()
        self.host_service_port = free_port()
        self.base_url = f"http://{host}:{self.port}"
        self.proc: subprocess.Popen | None = None
        self.stop_unconfirmed: list[str] = []
        # Stable per-task hurry request ids (see `hurry_task`), the driver-side mirror of
        # the UI's `hurryRequestId` map.
        self._hurry_request_ids: dict = {}
        # Digest of the exact settings snapshot admitted by a strict adapter.  It
        # is carried across the port patch and checked again immediately before
        # spawn, so a valid replacement cannot silently alter the applied run.
        expected = str(expected_settings_sha256 or "").strip().lower()
        if expected and (
            len(expected) != 64
            or any(char not in "0123456789abcdef" for char in expected)
        ):
            raise ValueError("expected_settings_sha256 must be a lowercase SHA-256 digest")
        if expected and not self.settings_authoritative_env:
            raise ValueError("expected_settings_sha256 requires settings_authoritative_env")
        self._authoritative_settings_sha256: str | None = expected or None
        # Filled by _wait_ready: the HTTP runtime_version + the clone's HEAD/VERSION that
        # produced it, so a driver can record WHICH agent identity its numbers came from.
        self.attestation: dict = {}

    def _env(self) -> dict:
        env = dict(os.environ)
        # Strip ALL stale live/managed runtime keys FIRST, so an Ouroboros-managed launch
        # environment cannot REINTRODUCE values that _seed_settings stripped from the copied
        # settings (hermetic isolation: the sanitized settings.json is the source of truth;
        # a leaked USE_LOCAL_*/host/path here would route the throwaway server through live
        # config). This includes OUROBOROS_MANAGED_BY_LAUNCHER (direct self-re-exec, not
        # launcher-managed) and OUROBOROS_URL (never point the in-process CLI at another server).
        for key in STALE_INHERITED_ENV_KEYS:
            env.pop(key, None)
        for key in list(env):
            if _is_secret_env_key(key):
                env.pop(key, None)
        # Playwright's driver Node: this process's automatic selection is not the server's (it selects anew at boot;
        # a clone from before the marker would read an inherited value as an operator's), in either settings mode.
        # The shared reader owns the marker's spelling and case; a literal stays byte-exact.
        from ouroboros.node_runtime import without_selected_driver_node

        without_selected_driver_node(env)
        if self.settings_authoritative_env:
            # The applied settings file is the source of truth for this adapter.  Do
            # not merely clear today's known slots: remove the complete Ouroboros
            # namespace plus provider/SDK families, including legacy aliases and
            # future settings keys.  The file is read strictly; a malformed or
            # vanished snapshot must stop before a child can boot on defaults.
            self._read_authoritative_settings()
            for key in list(env):
                if key in _AUTHORITATIVE_ENV_KEEP:
                    continue
                if key in _AUTHORITATIVE_ENV_EXACT or key.startswith(_AUTHORITATIVE_ENV_PREFIXES):
                    env.pop(key, None)
        else:
            # Use the written settings plus the launch inputs the runtime accepts; a saved
            # blank role does not let the inherited environment select another provider.
            for key in ALL_PROVIDER_CREDENTIAL_KEYS - run_flat_credential_keys(
                    _settings_document(self.settings_path), env):
                env.pop(key, None)
        # Then apply the isolated overrides explicitly (these win over anything inherited).
        env.update({
            "OUROBOROS_APP_ROOT": str(self.clone.parent),
            "OUROBOROS_REPO_DIR": str(self.clone),
            "OUROBOROS_DATA_DIR": str(self.data_root),
            "OUROBOROS_SETTINGS_PATH": str(self.settings_path),
            "OUROBOROS_SERVER_HOST": self.host,
            "OUROBOROS_SERVER_PORT": str(self.port),
            "OUROBOROS_HOST_SERVICE_PORT": str(self.host_service_port),
        })
        if self.settings_authoritative_env:
            # _read_authoritative_settings above has just verified the exact
            # post-port-patch bytes. Carry that digest into the child; the
            # child repeats the open/read/hash check before defaults are applied.
            if not self._authoritative_settings_sha256:
                raise RuntimeError("isolated settings snapshot has no integrity digest")
            env[SETTINGS_INTEGRITY_ENV] = self._authoritative_settings_sha256
            # A headless benchmark task may still resolve the logical
            # user_files/deliverables roots.  Keep those roots inside the
            # throwaway data root instead of letting the runtime fall back to
            # the operator's real home when the ambient variables were scrubbed.
            user_files = self.data_root / "user_files"
            deliverables = user_files / "Deliverables"
            user_files.mkdir(parents=True, exist_ok=True)
            deliverables.mkdir(parents=True, exist_ok=True)
            env.update({
                "OUROBOROS_USER_FILES_ROOT": str(user_files),
                "OUROBOROS_DELIVERABLES_ROOT": str(deliverables),
            })
        return env

    def _read_authoritative_settings(self) -> dict:
        """Read the applied snapshot or fail closed before spawning the server."""
        try:
            raw = self.settings_path.read_bytes()
            observed_sha256 = hashlib.sha256(raw).hexdigest()
            if (
                self._authoritative_settings_sha256 is not None
                and observed_sha256 != self._authoritative_settings_sha256
            ):
                raise RuntimeError("isolated settings snapshot changed")
            loaded = json.loads(raw.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("isolated settings snapshot is unreadable") from exc
        if not isinstance(loaded, dict):
            raise RuntimeError("isolated settings snapshot must be a JSON object")
        self._authoritative_settings_sha256 = observed_sha256
        return loaded

    def _patch_settings_ports(self) -> None:
        """Write the chosen free ports INTO settings.json (see `patch_settings_ports`)."""
        _patched_settings = patch_settings_ports(
            self.settings_path,
            host=self.host,
            port=self.port,
            host_service_port=self.host_service_port,
            require_existing_object=self.settings_authoritative_env,
            expected_sha256=(
                self._authoritative_settings_sha256
                if self.settings_authoritative_env
                else None
            ),
        )
        if self.settings_authoritative_env:
            # Derive the digest from the exact bytes handed to the writer,
            # rather than accepting an independently replaced file as the next
            # baseline during a second read.
            self._authoritative_settings_sha256 = hashlib.sha256(
                _settings_json_bytes(_patched_settings)
            ).hexdigest()

    def start(self, ready_timeout: float = 180) -> "IsolatedServer":
        if self.settings_authoritative_env:
            # Validate before ``patch_settings_ports``: that helper is deliberately
            # permissive for legacy drivers and would otherwise turn malformed JSON
            # into a defaults-only file, defeating the authority contract.
            self._read_authoritative_settings()
        self._patch_settings_ports()
        sink = None
        if self.stdio_path is not None:
            self.stdio_path.parent.mkdir(parents=True, exist_ok=True)
            # 0600 like a strict lane's settings file: a server's output can carry what it was configured with.
            sink = os.fdopen(os.open(self.stdio_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "ab")
            sink.write(f"=== IsolatedServer.start {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} "
                       f"port {self.port} ===\n".encode("utf-8"))
            sink.flush()
        try:
            # Own process group/session so a hung server + its worker children can be
            # killed as a tree (platform_layer), not orphaned past graceful SIGTERM.
            self.proc = subprocess.Popen(
                [sys.executable, "server.py"], cwd=str(self.clone), env=self._env(),
                stdout=sink or subprocess.DEVNULL, stderr=subprocess.STDOUT if sink else subprocess.DEVNULL,
                **subprocess_new_group_kwargs(),
            )
        finally:
            if sink is not None:
                sink.close()
        try:
            self._wait_ready(ready_timeout)
        except BaseException:
            # NEVER orphan the spawned server/worker tree if readiness fails (timeout, etc.):
            # via __enter__ a raise here would skip __exit__, leaking the process group.
            self.stop()
            raise
        return self

    def _state(self, timeout: float = 5) -> dict:
        return _api(self.base_url, "GET", "/api/state", timeout=timeout)

    def _wait_ready(self, timeout: float) -> None:
        """Poll until the SUPERVISOR is ready (see `supervisor_state_is_ready`)."""
        deadline = time.time() + timeout
        last = ""
        while time.time() < deadline:
            if self.proc is not None and self.proc.poll() is not None:
                raise RuntimeError(f"isolated server exited early (rc={self.proc.returncode})")
            try:
                st = self._state()
                if supervisor_state_is_ready(st):
                    # Owner Q9=A+B: the identity attestation rides inside the readiness path
                    # every IsolatedServer driver must run, so no driver can skip it. It is a
                    # ONE-SHOT step here (not part of the polled probe): a raise inside the
                    # poll would be swallowed as "not ready yet" and burn the whole timeout.
                    self.attestation = runtime_attestation(self.base_url, self.clone)
                    return
                last = f"supervisor_ready={st.get('supervisor_ready')} workers={st.get('workers_total')}"
            except (urllib.error.URLError, OSError, ValueError) as exc:
                last = repr(exc)
            time.sleep(2)
        raise RuntimeError(f"isolated server not ready in {timeout}s ({last})")

    def current_sha(self) -> str:
        try:
            return str(self._state(timeout=10).get("sha") or "")
        except (urllib.error.URLError, OSError, ValueError):
            return ""

    def submit(self, description: str, *, workspace_root: str = "",
               memory_mode: str = "forked", timeout_sec: int = 1800) -> str:
        body: dict = {
            "description": description,
            "memory_mode": memory_mode,
            "actor_id": "evolve-driver",
            "source": "evolve-driver",
            "timeout_sec": timeout_sec,
            "metadata": {"source": "evolve-driver", "delegation_role": "root"},
        }
        if workspace_root:
            body["workspace_root"] = str(workspace_root)
            body["workspace_mode"] = "external"
        created = _api(self.base_url, "POST", "/api/tasks", body, timeout=60)
        return str(created.get("task_id") or "")

    def wait_task(self, task_id: str, timeout: float = 2400) -> dict:
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                result = _api(self.base_url, "GET", "/api/tasks/" + urllib.parse.quote(task_id), timeout=30)
                if str(result.get("status") or "") in _FINAL_STATUSES:
                    return result
            except (urllib.error.URLError, OSError, ValueError):
                pass  # transient (e.g. server re-exec restart) — keep polling
            time.sleep(3)
        return {"status": "timeout"}

    def cancel_task(self, task_id: str, *, cascade: bool = False, stop_policy: str = "",
                    timeout: float = 300) -> dict:
        """Owner stop over the SAME HTTP surface the web UI drives.

        Body assembled exactly like ``cancelTask`` in ``web/modules/api_client.js``: the
        two axes are independent — ``cascade`` selects the subtree teardown, ``stop_policy``
        selects the terminalization policy (``finalize_then_cancel`` = the graceful
        202/``cancel_state=pending`` acknowledgement; absent or ``immediate`` = today's hard
        cancel). An options-free call still posts ``{}``, so the pre-existing best-effort
        callers (a driver cleaning up after its own ``wait_task`` deadline) keep the
        byte-identical legacy single-task request they have always sent.

        A hard Stop records the intent first and answers 200 once the teardown was driven,
        404 when nothing was live, or 202 ``cancel_state=pending`` while the intent is still
        open for the watchdog; the cascade lane still waits for the kills it asked for, hence
        the wide default timeout. Returns the ``_api_status`` envelope; the refusal statuses
        are part of the contract under test, so nothing is raised or swallowed.
        """
        body: dict = {}
        if cascade:
            body["cascade"] = True
        policy = str(stop_policy or "")
        if policy and policy != "immediate":
            body["stop_policy"] = policy
        return _api_status(
            self.base_url, "POST",
            "/api/tasks/" + urllib.parse.quote(task_id) + "/cancel", body, timeout=timeout)

    def hurry_task(self, task_id: str, request_id: str = "") -> dict:
        """Owner hurry over the SAME HTTP surface the web UI drives (``hurryTask`` in
        ``web/modules/api_client.js``): ``POST /api/tasks/{id}/hurry`` with a body carrying
        ONLY the stable client-generated ``request_id`` — the endpoint refuses any other
        field rather than dropping it, and this path never produces a chat message.

        An omitted ``request_id`` mints a per-driver STABLE id for the task, mirroring the
        UI's ``hurryRequestId`` map: a retry of the same logical hurry reuses the id and is
        acknowledged idempotently instead of minting a second typed control.
        """
        rid = str(request_id or "").strip() or self._hurry_request_ids.setdefault(
            task_id, f"hurry-{uuid.uuid4()}")
        return _api_status(
            self.base_url, "POST",
            "/api/tasks/" + urllib.parse.quote(task_id) + "/hurry",
            {"request_id": rid}, timeout=30)

    def wait_for_health(self, timeout: float = 180) -> bool:
        """Wait for /api/state to answer with supervisor ready again after a restart: an
        exec keeps the PID, a spawned successor does not, and only HTTP is polled here."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                st = self._state(timeout=5)
                if st.get("supervisor_ready") and int(st.get("workers_total") or 0) > 0:
                    return True
            except (urllib.error.URLError, OSError, ValueError):
                pass
            time.sleep(2)
        return False

    def wait_for_absorb(self, prev_sha: str, prev_absorbed: int, timeout: float = 1800,
                        idle_grace: float = 90, idle_polls: int = 6) -> dict:
        """Between instances, wait for an absorbed self-evolution cycle: the server re-execs onto a
        new SHA and ``absorbed_cycles_done`` increments. Returns ``{absorbed, new_sha, cycles, reason,
        campaign}``. An EARLY ``absorbed=False`` needs PROOF that no cycle is pending, held on
        ``idle_polls`` consecutive polls after ``idle_grace``: the queue idle AND ``supervisor_ready``
        AND no ``post_task_evolution_request.json`` AND no campaign ``active_transaction``. One idle
        sample is not proof: a cycle that committed keeps its transaction as ``waiting_for_restart``
        while the supervisor restarts synchronously (queue empty, counter unchanged), and the re-exec'd
        server answers ``/api/state`` with zero counts before its supervisor is up — the counter moves
        only when the worker boot verifies the restart (rc.15 stand, adversarial finding of 2026-09-06).
        The typed reason is what the durable campaign state proves (``absorb_idle_reason``)."""
        deadline = time.time() + timeout
        start = time.time()
        request_path = self.data_root / "state" / "post_task_evolution_request.json"
        idle_streak, history_at_start = 0, campaign_summary(self.data_root)["history_len"]
        while time.time() < deadline:
            cycles = absorbed_cycles_done(self.data_root)
            sha = self.current_sha()
            if cycles > prev_absorbed and sha and sha != prev_sha:
                self.wait_for_health(timeout=180)
                return {"absorbed": True, "new_sha": sha, "cycles": cycles, "reason": "absorbed",
                        "campaign": campaign_summary(self.data_root)}
            if time.time() - start > idle_grace and cycles == prev_absorbed:
                campaign = campaign_summary(self.data_root)
                try:
                    st = self._state(timeout=5)
                    idle = (int(st.get("pending_count") or 0) == 0 and int(st.get("running_count") or 0) == 0
                            and bool(st.get("supervisor_ready")))
                except (urllib.error.URLError, OSError, ValueError):
                    idle = False
                idle = idle and not request_path.exists() and not campaign["active_transaction"]
                idle_streak = idle_streak + 1 if idle else 0
                if idle_streak >= max(1, int(idle_polls)):
                    return {"absorbed": False, "new_sha": sha, "cycles": cycles,
                            "reason": absorb_idle_reason(campaign, history_at_start), "campaign": campaign}
            time.sleep(5)
        return {"absorbed": False, "new_sha": self.current_sha(), "cycles": absorbed_cycles_done(self.data_root),
                "reason": "timeout", "campaign": campaign_summary(self.data_root)}

    def stop(self) -> list[str]:
        """SIGTERM the server's tree, then force-kill and reap it, and do the same for a
        restart successor it spawned (``stop_restart_successors``); a timeout alarm landing
        inside is held until the trees are down (``alarm_deferred``). Returns, and keeps in
        ``stop_unconfirmed``, every exit this stop could not prove; nothing is deleted."""
        unconfirmed: list[str] = []
        with alarm_deferred():
            if self.proc is not None and self.proc.poll() is None:
                pid = self.proc.pid
                terminate_process_tree(self.proc)
                try:
                    self.proc.wait(timeout=self.stop_grace_sec)
                except subprocess.TimeoutExpired:
                    kill_pid_tree(pid)
                    try:
                        self.proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        unconfirmed.append(f"server {pid}: exit unconfirmed after a forced stop")
            unconfirmed += stop_restart_successors(self.data_root, grace_sec=self.stop_grace_sec)
        self.stop_unconfirmed = unconfirmed
        if unconfirmed:
            print(f"isolated server stop unconfirmed under {self.data_root}: {'; '.join(unconfirmed)}",
                  file=sys.stderr)
        return unconfirmed

    def __enter__(self) -> "IsolatedServer":
        return self.start()

    def __exit__(self, *_exc) -> None:
        self.stop()
