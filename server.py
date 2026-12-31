"""Self-editable Starlette/uvicorn entry point for UI and supervisor runtime."""

import asyncio
import json
import subprocess as subprocess
import os
import pathlib
import sys
import threading
import time
import uuid
from functools import partial
# Before any import resolves a path: the executing checkout is the implicit repository and the data root is
# settled; an explicit value wins, and APP_ROOT alone never silently leaves historical memory (#1239).
from ouroboros.launch_roots import enter_direct, packaged_body  # noqa: E402 — standard library only
os.environ.update(enter_direct(os.path.dirname(os.path.abspath(__file__))))
# Protect Python import diagnostics too. Only the forkserver's preload stays thread-free (it forks
# every pool child); a spawned child, the event-bus manager's included, relays from here.
from ouroboros.process_logging import _install_output_relay, configure_process_logging, preloading_forkserver  # noqa: E402
_install_output_relay(start_thread=not preloading_forkserver())
from ouroboros.utils import read_json_dict as read_json_dict, utc_now_iso  # noqa: E402
from typing import Any, Dict, Optional

from starlette.applications import Starlette
from starlette.routing import Route
import uvicorn
from ouroboros.server_control import (PanicIngress, drain_display_projections, execute_panic_stop as _execute_panic_stop_impl,
                                      exit_after_shutdown, finish_display_and_socket_lines, finish_supervisor_telemetry,
                                      _half_of_the_grace_left, finish_consciousness_tick, panic_termination_requested,
                                      SUPERVISOR_JOIN_SEC, dialogue_exit_facts, finish_supervisor_progress,
                                      restart_current_process as _restart_current_process_impl)  # noqa: F401 — restart lifecycle binding
from ouroboros.card_store import is_card_press
from ouroboros.owner_commands import DIALOGUE, message_command, read_command
from ouroboros.owned_shutdown import (begin_owned_stop, finish_unconfirmed_stops, start_inherited_import,
                                       stop_begun, stop_owned_work)
from ouroboros.server_auth import (
    NetworkAuthGate, recall_serving_app,
    get_network_auth_startup_warning,
    validate_network_auth_configuration,
)
from ouroboros.server_entrypoint import (ResetLaunch, ServerAdmissionRefused, admit_data_root, bind_refusal_words,
                                         bound_service_socket, find_free_port, parse_server_args,
                                         reserved_service_ports, tune_server_process, unisolated_test_root, write_port_file)
from ouroboros.launcher_bootstrap import automatic_launch_allowed
from ouroboros import body_adoption, display_projections, host_notice, places, queue_observation, server_boot, starlette_backport, store_switch
from ouroboros.server_web import TEXT_COMPRESSION, ServedUI
from ouroboros.config import resolve_port_file
from ouroboros import usage_days, usage_store  # the boot import of the retired journal (run_startup_phase below), its calls by day
from ouroboros.gateway import collect_routes
from ouroboros.gateway import settings as _gateway_settings
from ouroboros.gateway.ws import (
    broadcast_ws,
    broadcast_ws_sync,
    close_all_ws,
    has_ws_clients as _has_ws_clients,
    set_event_loop as _set_ws_event_loop,
)

from ouroboros.server_process import (  # noqa: F401
    DATA_DIR, _owner_restart_requested,
    _request_restart_exit, _restart_requested,
    _supervisor_stop, _exit_signalled,
    _SignalStopServer,
    capture_server_source_baseline, server_stop_cause, log, restart_notice, restored_queue_parts,
    FAULT_BUS_LOST, FAULT_LOOP_FAILED, bind_fault_exit, end_generation_on_fault, fault_cancel_reason,
    fault_exit, held_saved_work_count, previous_fault_parts, end_fault_held_runs, raise_open_file_limit,
)
from ouroboros.server_routing_context import (  # noqa: F401
    _addressable_root_tasks,
    _chat_running_tasks,
    _clip_marked,
    _decision_turn_metadata,
    _latest_project_task_result,
    _main_routing_manifest,
    _owner_binding_chat_id,
    _reserved_project_for_chat,
    _scoped_task_metadata,
    main_lane_routing_metadata,
)
from ouroboros.server_owner_routing import (  # noqa: F401
    _owner_evolution_stop,
    _route_owner_message,
    _route_project_chat_to_running_task,
)
from ouroboros.server_liveness import (  # noqa: F401
    BOOT, start_boot_coordinator, wait_event,
    _chat_turn_wedged,
    _start_supervisor_liveness_watchdog,
    _supervisor_loop_stalled,
    drain_foreground, drain_worker_events, publish_supervisor_load,
)
from ouroboros.server_event_consumers import rotate_worker_event_journals, start_telemetry, telemetry_in_flight
from ouroboros.server_maintenance import (  # noqa: F401
    bind_body_lifespan,
    _startup_worker_pids,
    _periodic_supervisor_maintenance,
    _prune_delegated_snapshots,
    _prune_worktrees,
    _reconcile_delegated_runs,
    _resume_interrupted_project_deletions,
    _run_startup_task_recovery,
    _startup_retired_settings_notice,
    _startup_environment_review_notice,
    _startup_review_pool_notice,
    _startup_custody_sweep,
    _startup_prune_sweeps,
)
from ouroboros.ui_translation import start_background as _start_ui_translation
from supervisor.workspace_preparation import start_generation as _start_preparation_generation
from supervisor.event_observation import pending_idle_observations
from ouroboros import server_restart as _restart_lifecycle
from ouroboros.server_restart import (  # noqa: F401
    _begin_task_teardown, _live_running_task_ids, _managed_update_pending_kwargs,
    _perform_owner_restart, _safe_restart_serialized,
    _shutdown_supervisor_event_bus, _shutdown_task_cleanup_args,
    _stop_owned_daemon_for_new_pin,
)

REPO_DIR = pathlib.Path(os.environ["OUROBOROS_REPO_DIR"])
_COLAB_BOOT_SOURCE = server_boot.colab_boot_source(__file__, REPO_DIR, capture_server_source_baseline)
DEFAULT_HOST = os.environ.get("OUROBOROS_SERVER_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.environ.get("OUROBOROS_SERVER_PORT", "8765"))
PORT_FILE = resolve_port_file(DATA_DIR, hosting_data_dir=DATA_DIR)

sys.path.insert(0, str(REPO_DIR))
if isinstance(sys.executable, str) and sys.executable:  # this host's interpreter, never an inherited (moved-app) one
    os.environ["OUROBOROS_AGENT_PYTHON"] = sys.executable

# Logging is configured in main(), not at import: a spawn/forkserver worker re-imports
# this module as ``__mp_main__`` and configures itself in ``worker_main``
# (ouroboros/process_logging.py), so importing the server never attaches handlers.
_pytest_default_real_data_dir = unisolated_test_root(DATA_DIR)

RESTART_EXIT_CODE = 42
PANIC_EXIT_CODE = 99
_planned_delegate_restart_transaction_id = ""
_LAUNCHER_MANAGED = str(os.environ.get("OUROBOROS_MANAGED_BY_LAUNCHER", "") or "").strip() == "1"
_LAUNCHER_MANAGED_REPO_DIR = str(os.environ.get("OUROBOROS_MANAGED_REPO_DIR", "") or "").strip()

# Captured in main() for Settings LAN-reachability metadata.
_BIND_HOST = DEFAULT_HOST


def _has_active_evolution_transaction() -> bool:
    try:
        path = DATA_DIR / "state" / "evolution_campaign.json"
        if not path.is_file():
            return False
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return False
        if raw.get("status") not in {"active", "paused"}:
            return False
        tx = raw.get("active_transaction")
        return isinstance(tx, dict) and not str(tx.get("commit_sha") or "").strip()
    except Exception:
        return False


def _launcher_managed_repo_matches() -> bool:
    try:
        from supervisor import git_ops as git_ops_module
        return git_ops_module.launcher_managed_repo_matches(
            REPO_DIR, managed_by_launcher=_LAUNCHER_MANAGED, managed_repo_dir=_LAUNCHER_MANAGED_REPO_DIR)
    except (OSError, RuntimeError, ValueError, ImportError):
        return False


def _restart_current_process(host: str, port: int) -> None:
    return _restart_lifecycle._restart_current_process(sys.modules[__name__], host, port)

from ouroboros.config import (
    SERVER_GRACEFUL_SHUTDOWN_TIMEOUT_SEC,
    SettingsIntegrityError,
    load_settings, save_settings, verify_settings_integrity, apply_settings_to_env as _apply_settings_to_env,
)
from ouroboros.server_runtime import (
    apply_runtime_provider_defaults,
    has_startup_ready_provider,
    needs_local_model_autostart,
    setup_remote_if_configured,
    start_settings, start_ws_heartbeat,
)

_supervisor_ready = threading.Event()  # a live generation finished init: the API's `supervisor_ready`
# Init reached ready or `_supervisor_error`. Stop before init is deliberately no outcome:
# a dying generation must not release the update finalizer waiting on this event.
_supervisor_init_done = threading.Event()
_supervisor_error: Optional[str] = None
_bootstrap_ok: Optional[bool] = None  # this generation's `_bootstrap_supervisor_repo` outcome; None until it ran
_body_stop: threading.Event | None = None  # the lifespan's stop, captured when its background threads are started
_readiness_lock, _supervisor_starts = threading.Lock(), 0  # a providerless boot's readiness yields to a started one
_event_loop: Optional[asyncio.AbstractEventLoop] = None
_supervisor_thread: Optional[threading.Thread] = None
_consciousness: Any = None
# This generation's extensions registered their event-bus subscribers: the supervisor's first tick
# (an overdue note) waits for it. Set outside a lifespan, cleared when one starts, set by its boot step.
_extensions_ready = threading.Event()
_extensions_ready.set()
_dialogue_bridge: Any = None  # the chat bridge published at the store's publication (`dialogue_ready`)
_dialogue_lock = threading.Lock()


from ouroboros.consciousness_view import _clock_of as _clock_of, describe_consciousness, describe_consciousness_state


def _ready_consciousness() -> Any:
    return _consciousness if _supervisor_ready.is_set() else None


def _describe_bg_consciousness_state(requested_enabled: bool | None, *, behind: bool = False) -> dict:
    clock = _ready_consciousness()
    return describe_consciousness_state(clock.status_snapshot(behind=behind) if clock is not None else {}, requested_enabled,
                                        supervisor_failed=bool(_supervisor_error))


def _start_supervisor_if_needed(settings: dict) -> bool:
    """Start the supervisor once when runtime providers become available; a failed boot begins nothing until a restart."""
    global _supervisor_thread, _supervisor_error, _bootstrap_ok, _supervisor_starts
    if not has_startup_ready_provider(settings) or BOOT.phase() == "failed":
        return False
    with _readiness_lock:  # the live check, this generation's claim on readiness and its start: one step (#5136)
        if ((_supervisor_thread and _supervisor_thread.is_alive()) or _exit_signalled.is_set()
                or (_body_stop is not None and _body_stop.is_set())):
            return False  # a live generation, or the process exiting: no revival behind the teardown
        _supervisor_error = _bootstrap_ok = None
        _supervisor_stop.clear()  # in-process revival after a teardown-stopped generation
        _supervisor_starts += 1
        _supervisor_ready.clear()  # readiness is THIS generation's: Starting, not a stale Online, until init succeeds
        _supervisor_init_done.clear()
        _supervisor_thread = threading.Thread(target=_supervisor_generation, args=(settings, _body_stop), daemon=True,
                                              name="supervisor-main")
        _supervisor_thread.start()
    return True


def _supervisor_generation(settings: dict, body_stop: threading.Event | None) -> None:
    """Thread body: re-check the exit latch, then run one supervisor generation.

    SIGTERM is no part of `_start_supervisor_if_needed`'s one step, so a settings save can
    pass its latch check a moment before it; a generation that starts anyway must end
    here, before its startup kill/spawn would run behind the teardown's `kill_workers` (#1142).
    """
    global _supervisor_thread
    if not _await_extensions_ready(body_stop):
        _supervisor_thread = None
        return
    _run_supervisor(settings, body_stop=body_stop)


def _await_extensions_ready(*stops: threading.Event | None) -> bool:
    """Wait until this generation's extensions registered their event-bus subscribers; False when
    the generation ends first. The supervisor's first scheduler tick may consume an overdue note
    and the bus keeps no history, so a subscriber attached later (Telegram) would miss it."""
    return wait_event(_extensions_ready, _exit_signalled, _supervisor_stop, _restart_requested, *(s for s in stops if s is not None))


def _process_bridge_updates(bridge, offset: int, ctx: Any, *, timeout: float = 1, offset_state=None) -> int:
    from supervisor.message_bus import preserve_unprocessed_updates
    updates = bridge.get_updates(offset=offset, timeout=timeout)
    cursor = [0]  # updates taken up so far, the one in flight included
    try:
        return _handle_bridge_update_batch(bridge, updates, offset, ctx, cursor)
    except Exception as exc:
        # The failing update is the crash the loop accounts for; the ones behind it were
        # only dequeued, never handled, and come back next tick (the hand-back never raises).
        failed = (updates[cursor[0] - 1] if 0 < cursor[0] <= len(updates) else {}).get("update_id")
        if offset_state is not None and type(failed) is int:
            offset_state[0] = failed + 1  # the failing update was taken; only the tail comes back
        kept = preserve_unprocessed_updates(bridge, updates, cursor[0])
        log.error("Bridge update %s failed: %s; %d later update(s) handed back to the bridge", failed, exc, kept)
        raise


_drain_foreground = partial(drain_foreground, sys.modules[__name__])


def _handle_bridge_update_batch(bridge, updates, offset: int, ctx: Any, cursor: list) -> int:
    from supervisor.message_bus import coerce_chat_identity, preserve_unprocessed_updates, record_inbound_message
    from ouroboros.chat_uploads import attachment_placeholder, local_message_words
    from ouroboros.dialogue_provenance import declared_author

    for upd in updates:
        cursor[0] += 1
        offset = int(upd["update_id"]) + 1
        msg = upd.get("message") or {}
        if not msg:
            continue
        # get_updates may return several already-queued messages. Rebind the
        # transport per message rather than using the last route in the batch.
        if hasattr(bridge, "activate_update_transport"):
            bridge.activate_update_transport(msg)

        sender_id, conversation_id = (msg.get("from") or {}).get("id"), (msg.get("chat") or {}).get("id")
        chat_id = coerce_chat_identity(conversation_id, 1)
        user_id = coerce_chat_identity(sender_id, chat_id or 1)
        text = str(msg.get("text") or "")
        source = str(msg.get("source") or "web")
        sender_session_id = str(msg.get("sender_session_id") or "")
        client_message_id = str(msg.get("client_message_id") or "")
        image_base64 = str(msg.get("image_base64") or "")
        image_mime = str(msg.get("image_mime") or "image/jpeg")
        image_caption = str(msg.get("image_caption") or "")
        declared = declared_author(msg.get("accepted_source_row"))
        log_text = text if declared else local_message_words(source, text, image_caption) or attachment_placeholder(image_base64, msg.get("task_metadata"))
        now_iso = utc_now_iso()
        if not client_message_id:
            # Some owner transports have no client-generated id.  Give the
            # canonical row a deterministic host id before logging/routing so a
            # typed non-bubble acknowledgement cannot be silently dropped and a
            # replay of the same inbound update remains idempotent. The
            # bridge's counter starts over in a new generation.
            identity = json.dumps(
                {
                    "source": source,
                    "session": sender_session_id,
                    "chat_id": chat_id,
                    "user_id": user_id,
                    "update_id": int(upd.get("update_id") or 0),
                    "bridge_generation": upd.get("bridge_generation", ""),
                    "text": text,
                    "caption": image_caption,
                    "transport": msg.get("transport") if isinstance(msg.get("transport"), dict) else {},
                },
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            )
            client_message_id = f"host-{uuid.uuid5(uuid.NAMESPACE_URL, identity).hex}"

        # Words that arrived as something else than a typed message are no command: an agent's note (its accepted row's
        # recorded author), a card's label its author wrote, a forward, a late answer to a question. Panic typed as one here stops;
        # a skill's answer names no phone, so it could only register one that is not there.
        is_external_transport = source != "web"
        command = DIALOGUE if declared or is_card_press(client_message_id) else message_command(text, msg.get("transport"))
        panic = command.name == "/panic"
        if (msg.get("accepted_source_row") or {}).get("late_answer") and (is_external_transport or not panic):
            command, panic = DIALOGUE, False
        external_identity_present = (not is_external_transport) or (chat_id > 0 and user_id > 0)
        # Emergency Stop Invariant (#1307): the local door stops before any state read,
        # chat record, state update or reply; an external transport's Panic goes to its door
        # (``PanicIngress``: a positively bound pair, or a slot observed free) and never registers anyone.
        if panic and not is_external_transport:
            _execute_panic_stop(ctx.consciousness)
            return offset  # Never drain another already-queued message after Panic.
        from supervisor.state import StateUnavailable, control_value

        st = ctx.load_state()
        if getattr(bridge, "panic", None) is not None:
            bridge.panic.observe_owner(st)
        from ouroboros.server_control import command_line, command_reply_kwargs, external_owner_binding

        ext_known, owner_ext_id, bound_pair = external_owner_binding(st)
        bound_owner = external_identity_present and ext_known and owner_ext_id is not None and bound_pair == (user_id, chat_id)
        if panic and bound_owner:
            _execute_panic_stop(ctx.consciousness)
            return offset
        # A task's owner binding and the owner's zone match the bridge's positive identities, not the display defaults above.
        bound_external_owner = is_external_transport and bound_owner and all(type(value) is int and value > 0 for value in (sender_id, conversation_id))

        # The writer validates or mints the canonical row and may resolve Reply in task metadata.
        origin_message_ref = record_inbound_message(
            bridge, msg, chat_id=chat_id, user_id=user_id,
            client_message_id=client_message_id, text=log_text, ts=now_iso,
        )
        task_metadata = msg.get("task_metadata") if isinstance(msg.get("task_metadata"), dict) else None
        if task_metadata or msg.get("accepted_source_ref"):
            task_metadata = {k: v for k, v in (task_metadata or {}).items() if k != "_host_operation"}
            if msg.get("accepted_source_ref"):
                task_metadata["_host_operation"] = True
        reply_source = origin_message_ref if msg.get("accepted_source_ref") else None
        def reply(body: str, status: str = "completed", said=None) -> None:  # said: a host notice's fields (principle 7)
            kwargs = command_reply_kwargs(msg, reply_source, status, client_message_id, bound_external_owner=bound_external_owner)
            ctx.send_with_budget(chat_id, body, **host_notice.carried(kwargs, said), role="system", system_type="command_reply")
        def bind_primary_owner(live: dict) -> None:
            # Global owner = primary chat for outbound notices (web on desktop, the first
            # transport on headless Colab), bound once — only into a slot KNOWN to be empty.
            if control_value(live, "owner_id") == (True, None) and external_identity_present:
                live["owner_id"] = user_id
                live["owner_chat_id"] = _owner_binding_chat_id(ctx, chat_id, is_external_transport)

        if not declared:
            display_projections.record_owner_activity(
                ctx, st, now_iso, bind_primary_owner, ordinary=not command.name,
                sender=(sender_id, conversation_id) if is_external_transport else None,
                owns_zone=not is_external_transport or bound_external_owner,
                metadata=task_metadata, accepted=msg.get("accepted_source_row"), message=origin_message_ref)

        if not text and not image_base64 and not (task_metadata or {}).get("chat_attachment_uploads"):
            continue

        if is_external_transport and command.name:
            if not external_identity_present:
                reply(*command_line("⚠️ ", "failed", "command_ignored_no_identity", "Command ignored: this transport did not provide owner identity."))
                continue
            if not ext_known:
                reply(*command_line("⚠️ ", "failed", "command_ignored_no_owner_chat",
                                     "Command ignored: the bound owner chat is unknown right now (runtime state is unavailable or recovering), "
                                     "so no command runs and no chat is registered."))
                continue
            if owner_ext_id is None:
                bound = {"ok": False}

                def _bind_external_owner(live: dict) -> None:
                    if control_value(live, "owner_external_id") == (True, None):
                        live["owner_external_id"] = user_id
                        live["owner_external_chat_id"] = chat_id
                        live["owner_external_bound_at"] = now_iso
                        bound["ok"] = True

                try:
                    saved_owner = ctx.update_state(_bind_external_owner)
                    if getattr(bridge, "panic", None) is not None:
                        bridge.panic.observe_owner(saved_owner)
                except StateUnavailable:
                    pass
                reply(*(command_line("✅ ", "completed", "owner_chat_registered", "Owner chat registered. Send the command again to execute it.") if bound["ok"] else
                         command_line("⚠️ ", "failed", "owner_chat_not_registered", "Command ignored: the owner chat could not be registered right now.")))
                continue
            if bound_pair != (user_id, chat_id):
                reply(*command_line("⚠️ ", "failed", "command_ignored_other_chat", "Command ignored: this transport is not the bound owner chat."))
                continue

        if command.name == "/restart":
            body, said = restart_notice(REPO_DIR, DATA_DIR)
            reply(body, "", said)
            ok, restart_msg = _perform_owner_restart(ctx, reply)
            if not ok:
                reply(host_notice.fixed_source("restart_cancelled"), "failed", host_notice.fields("restart_cancelled", details=restart_msg))
                continue
            preserve_unprocessed_updates(bridge, updates, cursor[0])  # best effort; this generation handles nothing more
            return offset  # Remaining accepted rows stay durable; no replay is promised.
        elif command.name == "/review":
            # Target the requesting chat so the ack and results return to the
            # external transport owner, not the default web owner_chat_id.
            # `/review <row>` names the executor (the Web selector sends it);
            # a bare `/review` (Telegram) runs on the Main model.
            ctx.queue_deep_self_review_task(reason="owner:/review", force=True, chat_id=chat_id, client_message_id=client_message_id,
                                            reviewer=command.words, origin={"work_kind": "owner"})
        elif command.name == "/evolve":
            if command.action == "on":
                from supervisor.events_runtime_controls import owner_evolution_start

                refusal = owner_evolution_start(command.words, source="owner_chat")
                reply(*((refusal["text"], "failed", refusal) if refusal else
                        command_line("🧬 ", "completed", "evolution_campaign_on", "Evolution campaign: ON")))
            else:
                reply(*_owner_evolution_stop(ctx, chat_id, said=True))
        elif command.name == "/bg":
            if command.action != "status":
                from ouroboros.consciousness import OWNER_STOP
                on = command.action == "on"  # the owner's door: the app, Telegram and a custom setup page send /bg
                result = ctx.consciousness.start() if on else ctx.consciousness.stop(source=OWNER_STOP)
                reply(f"🧠 {result}")
            else:
                known, enabled = control_value(ctx.load_state(), "bg_consciousness_enabled")
                described = _describe_bg_consciousness_state(bool(enabled) if known else None)
                from ouroboros.consciousness_view import status_reply
                reply(status_reply(described))  # the switch's position, its level while on, the state line (5A)
        elif command.name == "/status":
            from supervisor.state import status_text

            reply(status_text(ctx.WORKERS, ctx.PENDING, ctx.RUNNING))
        else:
            _route_owner_message(
                bridge,
                ctx,
                {
                    "chat_id": chat_id,
                    "text": text,
                    "image_caption": image_caption,
                    "client_message_id": client_message_id,
                    "image_data": (image_base64, image_mime, image_caption) if image_base64 else None,
                    "task_constraint": msg.get("task_constraint") if isinstance(msg.get("task_constraint"), dict) else None,
                    "task_metadata": task_metadata,
                    "log_text": log_text, "origin_message_ref": origin_message_ref,
                    "accepted_source_row": msg.get("accepted_source_row") if reply_source else None,
                    "origin_message_snapshot": msg.get("_origin_snapshot"), "origin_unkept": msg.get("_origin_unkept") is True,
                    "source": source, "received_at": str(msg.get("received_at") or ""),
                    "bound_external_owner": bound_external_owner, "declared_author": declared,
                },
            )
    return offset


def _runtime_branch_defaults() -> tuple[str, str]:
    try:
        from supervisor import git_ops as git_ops_module, git_ops_updates
        if _LAUNCHER_MANAGED or git_ops_updates.colab_checkout_kind(REPO_DIR) not in {"", "foreign"}:
            return git_ops_module.managed_branch_defaults(REPO_DIR)
    except Exception:
        pass
    return "ouroboros", "ouroboros-stable"


def _bootstrap_supervisor_repo(settings: dict, git_ops_module=None):
    if git_ops_module is None:
        from supervisor import git_ops as git_ops_module

    branch_dev, branch_stable = _runtime_branch_defaults()

    git_ops_module.init(
        repo_dir=REPO_DIR,
        drive_root=DATA_DIR,
        remote_url="",
        branch_dev=branch_dev,
        branch_stable=branch_stable,
    )
    if packaged_body(REPO_DIR):  # its installer owns the files and packages: no Git, remote, reset or dependency sync
        return git_ops_module.safe_restart(reason="bootstrap")
    if refusal := git_ops_module.ensure_repo_present():
        return False, refusal  # no dependent remote setup, checkout or boot receipt
    from supervisor import git_ops_updates
    colab = git_ops_updates.colab_checkout_kind(REPO_DIR)
    if colab != "foreign" and not (colab and git_ops_updates.colab_update_pending(REPO_DIR)):
        setup_remote_if_configured(settings, log)

    # This tree is inside an adoption transition (landed, returned or still open): never reset it.
    adoption_boot = body_adoption.holds_checkout(DATA_DIR, REPO_DIR)
    if _launcher_managed_repo_matches() and not adoption_boot:
        # An in-flight managed-update assisted merge intentionally leaves MERGE_HEAD + the partly
        # resolved merge in the live worktree (over pre_update_sha). Use the NON-destructive
        # rescue_and_block policy so the bootstrap restart does not reset/clean that merge state
        # away before finalize_managed_update_on_boot / _recover_assisted_on_boot can resume it.
        try:
            from supervisor.update_merge import active_update_tx

            _managed_update_active = bool(active_update_tx())
        except Exception:
            _managed_update_active = False
        evolving = _has_active_evolution_transaction()
        policy = "rescue_and_block" if evolving or _managed_update_active else "rescue_and_reset"
        from ouroboros.server_restart import _noticed_bootstrap  # its failure, not a deferral, is told
        ok, msg = _safe_restart_serialized(
            _noticed_bootstrap(git_ops_module.safe_restart),
            reason="bootstrap",
            unsynced_policy=policy,
        )
        if not ok and evolving:  # an unfinished update blocks this reset too, and says nothing of the campaign
            try:
                from supervisor.evolution_lifecycle import disable_evolution_projection, pause_evolution_campaign

                disable_evolution_projection()
                pause_evolution_campaign("startup_refused", msg)
            except Exception:
                log.debug("Failed to pause evolution after blocked bootstrap", exc_info=True)
        return ok, msg

    if _LAUNCHER_MANAGED and not adoption_boot:
        log.warning("Managed marker lacks matching repository identity; skipping destructive bootstrap for %s.", REPO_DIR)

    log.info("Local-dev server start detected — skipping bootstrap git reset.")
    deps_ok, deps_msg = git_ops_module.sync_runtime_dependencies(reason="bootstrap_local_dev")
    if not deps_ok:
        return False, f"Failed local-dev deps sync: {deps_msg}"

    import_result = git_ops_module.import_test()
    if import_result.get("ok"):
        return True, "OK: local-dev bootstrap"
    return False, f"Local-dev import test failed (rc={import_result.get('returncode', -1)})"


def _initialize_runtime_state(*, stop_requested=None) -> None:
    """Initialize before ingress; unavailable controls stay unknown while independent work continues."""
    from supervisor.state import init as state_init, init_state

    state_init(DATA_DIR, stop_requested=stop_requested)
    boot_state = init_state()
    if boot_state.quality not in {"current", "recovered"}:
        log.critical("Runtime state is %s (%s): owner binding, evolution and consciousness "
                     "controls stay unknown until it is readable", boot_state.quality, boot_state.reason)


def _dialogue_cutover(root: pathlib.Path) -> None:
    """The dialogue store takes over the live chat/progress files once per root (recent client ids
    dedup before the first accepted message); a failure is this step's, and the dialogue still opens:
    its writer seam repeats an unfinished cutover before it stores a row, and readers answer
    "still importing" until one completes."""
    from ouroboros.dialogue_import import cutover

    BOOT.step_started("dialogue_cutover")
    try:
        cutover(root, initialize_journal=True)  # the boot alone chooses an existing file's journal
    except Exception as exc:
        log.warning("Dialogue cutover did not complete; the first stored row repeats it", exc_info=True)
        BOOT.step_ended("dialogue_cutover", error=f"{type(exc).__name__}: {exc}")
        return
    BOOT.step_ended("dialogue_cutover")


def _open_dialogue(settings: dict, *, stop_requested=None, drive_root=None):
    """Publish the chat bridge and bus once per process: from then on an owner message is
    accepted durably (its canonical chat row is written and the turn waits for its executor),
    which is ``dialogue_ready``. The boot runs this at the store's publication, before any
    repair; the supervisor attaches to the published bridge instead of creating a second one
    (a direct supervisor start without a boot creates it here)."""
    global _dialogue_bridge
    from supervisor.message_bus import LocalChatBridge, init as bus_init, try_get_bridge

    with _dialogue_lock:
        if _dialogue_bridge is not None and try_get_bridge() is _dialogue_bridge:
            return _dialogue_bridge
        _initialize_runtime_state(stop_requested=stop_requested)
        from supervisor.state import load_state

        bridge = LocalChatBridge(settings)
        bridge.startup_owner_command = _startup_owner_command
        root = DATA_DIR if drive_root is None else drive_root  # its door and its stop: one folder (#5015)
        bridge.panic = PanicIngress(_startup_owner_command("/panic", data_dir=root), root)
        bridge.panic.observe_owner(load_state())
        bridge._broadcast_fn = broadcast_ws_sync

        from ouroboros.utils import set_log_sink
        from supervisor.events import make_server_log_sink

        set_log_sink(make_server_log_sink(bridge, pathlib.Path(DATA_DIR)))

        bus_init(drive_root=DATA_DIR, chat_bridge=bridge)
        _dialogue_bridge = bridge
        BOOT.dialogue_ready()
        log.info("Dialogue ready: owner messages are accepted.")
        return bridge


def _start_deferred_terminal_file_recovery(deferred) -> None:
    """#6350: a start never pays an ended task's workspace capture on the supervisor loop.

    Startup recovery named each owed capture unresolved -- the prune and the orphan
    reconcile spare it -- and lists it here. One daemon duty runs the same locked
    preparation off the loop thread, so the loop takes its first work (and answers)
    without the capture's hundreds of busy-disk seconds."""
    from ouroboros.startup_task_files import complete_deferred_terminal_files

    def run():
        try:
            complete_deferred_terminal_files(DATA_DIR, deferred, log=log)
        except Exception:
            log.warning("Deferred startup terminal file recovery failed", exc_info=True)

    threading.Thread(target=run, name="startup-terminal-files", daemon=True).start()


def _run_supervisor(settings: dict, *, body_stop: threading.Event | None = None) -> None:
    """Initialize and run the supervisor loop. Called in a background thread."""
    global _supervisor_error, _supervisor_thread, _consciousness, _bootstrap_ok

    # Revival must drop the prior consciousness. Native turns own fresh agents.
    if _consciousness is not None:
        try:
            _consciousness.stop()
        except Exception:
            log.debug("Failed to stop previous consciousness instance", exc_info=True)
        _consciousness = None
    prior_worker_pids: dict[int, dict] | None = None
    prior_ledger_checked = False
    _watchdog_stop = threading.Event()  # per-generation: set on EVERY exit of this generation
    def server_stopping(*, include_restart=True) -> bool:
        return (body_stop is not None and body_stop.is_set()) or _boot_stopping(include_restart=include_restart)

    def stop_requested(*, include_restart=True) -> bool:
        return _watchdog_stop.is_set() or server_stopping(include_restart=include_restart)
    bootstrap_ok = None
    try:
        _apply_settings_to_env(settings)
        BOOT.step_started("supervisor")  # tasks_ready is this generation's; its sub-steps follow
        # Watch startup stalls; even a failed watchdog start publishes an init outcome.
        from ouroboros.server_liveness import loop_phase_facts, note_supervisor_ready, run_startup_phase
        _loop_liveness = [time.monotonic(), {}, time.thread_time(), None]  # slots: server_liveness.py
        _loop_liveness[1], _loop_liveness[0] = loop_phase_facts(_loop_liveness, "startup", new_tick=True), time.monotonic()
        _start_supervisor_liveness_watchdog(_loop_liveness, _watchdog_stop)
        run_startup_phase(_loop_liveness, "startup:usage_store", lambda: usage_store.migrate_from_journal(pathlib.Path(DATA_DIR)))
        run_startup_phase(_loop_liveness, "startup:current_store", lambda: store_switch.require_published(DATA_DIR))  # published before any worker or recovery write
        from supervisor.state import control_is, load_state, save_state, update_state
        from supervisor.state import append_jsonl, update_budget_from_usage
        # The dialogue opened at the store's publication; this generation attaches to it.
        bridge = _open_dialogue(settings, stop_requested=stop_requested)

        from supervisor.git_ops import safe_restart
        ok, msg = run_startup_phase(_loop_liveness, "startup:bootstrap", lambda: _bootstrap_supervisor_repo(settings))
        bootstrap_ok = bool(ok)
        if not ok:
            log.error("Supervisor bootstrap failed: %s", msg)
        from ouroboros.store_import import note_current_stamp
        note_current_stamp(DATA_DIR)  # the stamp the bootstrap just wrote: the legacy detector's observation

        from supervisor.queue import (
            enqueue_task, enforce_due_task_timeouts, enqueue_evolution_task_if_needed,
            persist_queue_snapshot, publish_queue_changes, publish_queue_snapshot, restore_pending_from_snapshot,
            queue_deep_self_review_task, sort_pending, start_queue_writer, stop_queue_writer, tick_publisher_started,
        )
        from supervisor.workers import (
            init as workers_init, get_event_q, WORKERS, PENDING, RUNNING,
            spawn_workers, kill_workers, assign_tasks, ensure_workers_healthy,
            handle_chat_direct, auto_resume_after_restart, EventBusLost, event_bus_exitcode,
        )

        branch_dev, branch_stable = _runtime_branch_defaults()  # managed manifest defaults drive worker commit/restart flows too
        if not server_boot.wait_event_queue(stop_requested):
            return server_boot.stopped_before_init(_watchdog_stop, BOOT)
        run_startup_phase(_loop_liveness, "startup:workers_init", lambda: workers_init(
            repo_dir=REPO_DIR, drive_root=DATA_DIR, restore_owed=True,  # restore runs next (#5136)
            branch_dev=branch_dev, branch_stable=branch_stable,
        ))

        from supervisor.message_bus import send_with_budget
        from supervisor.progress_writer import ProgressWriter
        from ouroboros.consciousness import BackgroundConsciousness, owner_chat_of

        prior_worker_pids = _startup_worker_pids(DATA_DIR)
        prior_ledger_checked = True
        interrupted_running = []
        saved_queue = server_boot.SavedQueueWait(_loop_liveness, stop_requested, BOOT, drive_root=DATA_DIR, body_stop=body_stop)
        restored_pending = run_startup_phase(_loop_liveness, "startup:queue_restore", lambda: restore_pending_from_snapshot(
            terminalized=interrupted_running, waiting=saved_queue, stop_requested=stop_requested))
        if restored_pending is None or stop_requested():  # the restore may already own the saved rows
            return server_boot.stopped_before_init(_watchdog_stop, BOOT)
        # A failed pool start ends the watchdog, but the Host still serves Presence on the restored queue.
        _start_preparation_generation(stop=stop_requested, host_stop=server_stopping)
        run_startup_phase(_loop_liveness, "startup:old_workers_stop", lambda: kill_workers(preserve_pending=True, startup=True))
        run_startup_phase(_loop_liveness, "startup:worker_spawn", lambda: None if stop_requested() else spawn_workers())
        if stop_requested():
            return server_boot.stopped_before_init(_watchdog_stop, BOOT)
        from ouroboros.server_process import record_applied_restart_settings
        record_applied_restart_settings({"OUROBOROS_SKILLS_REPO_PATH": settings.get("OUROBOROS_SKILLS_REPO_PATH", "")})
        persist_queue_snapshot(reason="startup")
        run_startup_phase(_loop_liveness, "startup:delegate_pre_adopt", lambda: server_boot.restore_delegated_work(
            DATA_DIR, PENDING, saved_queue, stop_requested))
        if stop_requested():
            return server_boot.stopped_before_init(_watchdog_stop, BOOT)
        run_startup_phase(_loop_liveness, "startup:custody", _startup_custody_sweep)
        recovered_files = run_startup_phase(_loop_liveness, "startup:task_recovery", lambda: _run_startup_task_recovery(
            DATA_DIR, REPO_DIR, skip_live_data=_pytest_default_real_data_dir, prior_worker_pids=prior_worker_pids,
            defer_terminal_files=True,  # #6350: the capture never stands between the loop and its first answer
        ))
        if recovered_files.get("deferred"):
            _start_deferred_terminal_file_recovery(recovered_files["deferred"])
        _resume_interrupted_project_deletions()
        run_startup_phase(_loop_liveness, "startup:prune", lambda: _startup_prune_sweeps(saved_queue_gap=saved_queue.set_aside,
            preserve_task_sources=bool(recovered_files.get("script_blockers", recovered_files["unresolved"])
            or recovered_files["protected"] or recovered_files["errors"]), recovery_report=recovered_files))

        previous_fault = previous_fault_parts(held_saved_work_count(PENDING))  # the last generation's fault, if one
        parts = restored_queue_parts(restored_pending, PENDING, DATA_DIR)
        if parts or interrupted_running or previous_fault:
            st_boot = load_state()
            if st_boot.get("owner_chat_id"):
                # The second clause states an INTENT, not an outcome: restore only fences an interrupted task with a
                # durable cancel intent; cancellation custody writes its terminal a watchdog window later (task_lifecycle._INTENT_WATCHDOG_MIN_AGE_SEC).
                if interrupted_running:
                    count = len(interrupted_running)
                    noun = "task that was" if count == 1 else "tasks that were"
                    parts.append({"template": f"Settling {{n}} {noun} still running when the server stopped.", "values": {"n": count}})
                text, meta = host_notice.composed("startup_restore", parts + previous_fault + places.paused_places_parts(DATA_DIR))
                send_with_budget(int(st_boot["owner_chat_id"]), f"♻️ {text}", role="system", system_type="startup_notice",
                                 progress_meta=meta)
        _startup_retired_settings_notice(settings)
        _startup_environment_review_notice()
        _startup_review_pool_notice(settings)
        store_switch.startup_notice(DATA_DIR)
        from ouroboros.upgrade_notices import startup_upgrade_notices
        startup_upgrade_notices(settings)

        run_startup_phase(_loop_liveness, "startup:resume", lambda: None if stop_requested() else auto_resume_after_restart())
        from supervisor.first_meeting import admit_first_meeting  # setup's Start opens one root, at most once a state
        run_startup_phase(_loop_liveness, "startup:first_meeting", lambda: None if stop_requested() else admit_first_meeting(DATA_DIR))

        _consciousness = BackgroundConsciousness(  # wakes speak in the bound chat, or Main while it is known empty
            drive_root=DATA_DIR, repo_dir=REPO_DIR, owner_chat_id_fn=lambda: owner_chat_of(load_state()),
            routing_metadata_fn=lambda cid: main_lane_routing_metadata(_event_ctx, cid))  # _event_ctx is built below
        from supervisor.panic_choice import bind_launcher_start
        bind_launcher_start(_ready_consciousness)
        # A boot grant needs a KNOWN True and no unconsumed Panic flag (#1307).
        from ouroboros.installation_stop import installation_panic
        if control_is(load_state(), "bg_consciousness_enabled", True) and not installation_panic(DATA_DIR) and not stop_requested():
            _consciousness.start()
            log.info("Background consciousness auto-restored from saved state.")

        dispatch_stopping = lambda: stop_begun() or stop_requested(include_restart=False)  # noqa: E731
        progress_writer = ProgressWriter.for_bridge(DATA_DIR, bridge, stopping=dispatch_stopping)
        _event_ctx = SimpleNamespace(
            DRIVE_ROOT=DATA_DIR, REPO_DIR=REPO_DIR,
            BRANCH_DEV=branch_dev, BRANCH_STABLE=branch_stable,
            bridge=bridge, progress_writer=progress_writer, WORKERS=WORKERS, PENDING=PENDING, RUNNING=RUNNING,
            send_with_budget=send_with_budget, load_state=load_state, save_state=save_state,
            update_state=update_state,
            update_budget_from_usage=update_budget_from_usage, append_jsonl=append_jsonl,
            enqueue_task=enqueue_task,
            queue_deep_self_review_task=queue_deep_self_review_task, persist_queue_snapshot=persist_queue_snapshot,
            publish_queue_snapshot=publish_queue_snapshot, safe_restart=safe_restart, kill_workers=kill_workers, spawn_workers=spawn_workers,
            sort_pending=sort_pending, consciousness=_consciousness,
            handle_chat_direct=handle_chat_direct,
            request_restart=_request_restart_exit,
        )
    except Exception as exc:
        error = f"Supervisor init failed: {exc}"
        _consciousness = None
        log.critical("Supervisor initialization failed", exc_info=True)
        try:
            # Provider-configured lifespan normally relies on this supervisor
            # owner for boot recovery. If initialization itself fails, keep the
            # same custody pass instead of serving with orphan RUNNING rows.
            recovery_pids = prior_worker_pids
            if not prior_ledger_checked:  # an unreadable pre-spawn ledger stays unknown after custody changes it
                try:
                    recovery_pids = _startup_worker_pids(DATA_DIR)
                except Exception:
                    recovery_pids = None
            _run_startup_task_recovery(
                DATA_DIR, REPO_DIR, skip_live_data=_pytest_default_real_data_dir,
                prior_worker_pids=recovery_pids,
            )
        except Exception:
            log.critical("Startup recovery after supervisor initialization failure failed", exc_info=True)
        with _readiness_lock:
            if not stop_requested():
                _supervisor_ready.clear()
                _supervisor_error, _bootstrap_ok = error, bootstrap_ok
                _supervisor_init_done.set()
                BOOT.step_ended("supervisor", error=error)
        _supervisor_thread = None
        _watchdog_stop.set()  # a generation that died in init has no loop to watch
        return

    with _readiness_lock:  # don't publish an old initializer's outcome into a new lifespan's latches
        if stop_requested():
            return server_boot.stopped_before_init(_watchdog_stop, BOOT)
        _bootstrap_ok = bootstrap_ok
        _supervisor_ready.set()
        _supervisor_init_done.set()
        BOOT.step_ended("supervisor")
    note_supervisor_ready()

    offset = [0]
    crash_count = 0
    _last_custody_reap = [0.0]  # due on the first tick, off-loop: the generation's first delegated reconcile (copies retire on stamps of their own)
    _last_review_job_reconcile = [time.time()]
    # The watchdog was started before startup recovery; never start another here.
    try:
        tick_publisher_started()  # queue marks publish on this loop's tick while it lives (queue_publication)
        start_queue_writer()  # ...and their documents are written on the publisher thread, never on this one
        display_projections.bind(_event_ctx)  # the exit's last display pass takes a mark no tick took (drain)
        telemetry = None
        while not _restart_requested.is_set() and not _supervisor_stop.is_set() and not _exit_signalled.is_set():
            try:
                _loop_liveness[1], _loop_liveness[0] = loop_phase_facts(_loop_liveness, "events", new_tick=True), time.monotonic()
                if progress_writer is None or not progress_writer.pending:
                    rotate_worker_event_journals(DATA_DIR)
                if stop_requested():
                    break
                event_q = get_event_q()  # the bus fact first: no dead worker is handed to the reaper on a dead bus
                if telemetry is None:
                    telemetry = start_telemetry(event_q, _event_ctx, stopping=stop_requested)
                if progress_writer is None or not progress_writer.pending:
                    ensure_workers_healthy()
                backlog = _drain_foreground(
                    event_q, _event_ctx, _loop_liveness, offset, on_restart=_handle_restart_in_supervisor,
                    stopping=dispatch_stopping,
                    restart_requested=lambda: _restart_requested.is_set() or _restart_lifecycle._OWNER_STOP_BEGAN.is_set(),
                    split_telemetry=telemetry is not None and telemetry.splitting(),
                )
                if stop_requested():
                    break  # drained usage reaches state.json in the generation's last display pass

                _loop_liveness[1], _loop_liveness[0] = loop_phase_facts(_loop_liveness, "maintenance"), time.monotonic()
                enforce_due_task_timeouts(lambda **window: pending_idle_observations(event_q, **window))
                _periodic_supervisor_maintenance(  # starts the off-loop duties, the turn's display projections last
                    _last_custody_reap, _last_review_job_reconcile, stop_event=_watchdog_stop, ctx=_event_ctx,
                )
                _loop_liveness[1], _loop_liveness[0] = loop_phase_facts(_loop_liveness, "assign"), time.monotonic()
                # The requester's finalization starts the drain; its accepted intent
                # already holds independent starts. Existing trees still finish.
                draining = _check_pending_restart_drain(_event_ctx)
                if not draining and not _restart_lifecycle.agent_restart_pending():
                    try:
                        from ouroboros.post_task_evolution import apply_pending_request
                        from supervisor import state as _pte_state

                        apply_pending_request(_pte_state.DRIVE_ROOT)
                    except Exception:
                        log.debug("Post-task evolution apply failed", exc_info=True)
                    enqueue_evolution_task_if_needed()
                if _restart_requested.is_set():
                    break  # restart just triggered (drain done) — exit without assigning new work (bridge intake already ran early this iteration)
                assign_tasks()
                if publish_queue_changes() is False:  # captured here, written by the publisher thread; None: a saved queue kept as it is
                    raise RuntimeError("queue publication failed")
                if (clock := _consciousness) is not None and not draining and not _restart_lifecycle.agent_restart_pending():
                    try:
                        clock.tick_background(time.time(), stopping=lambda clock=clock: _consciousness is not clock or stop_requested())
                    except Exception:
                        log.warning("Consciousness alarm tick failed", exc_info=True)

                crash_count = 0
                publish_supervisor_load(event_q, DATA_DIR)  # one row a minute, never under Q; never raises
                if not backlog:
                    time.sleep(0.5)  # a turn that hit its events bound drains the backlog at full speed

            except Exception as exc:
                if _supervisor_stop.is_set() or _restart_requested.is_set() or _exit_signalled.is_set() or panic_termination_requested():
                    # A shutdown-torn Manager proxy is not a supervisor crash; nor is the bus Panic itself killed.
                    log.info("Supervisor loop exiting on shutdown: %s", exc)
                    break
                # Two causes, one door (end_generation_on_fault): the core is lost (the bus fact, confirmed for a proxy error too; no retries) or the third consecutive failure on a live bus.
                bus_exitcode = exc.exitcode if isinstance(exc, EventBusLost) else event_bus_exitcode()
                if bus_exitcode is not None:
                    _supervisor_ready.clear()
                    end_generation_on_fault(FAULT_BUS_LOST, exitcode=bus_exitcode, error=exc)
                    break
                crash_count += 1
                log.error("Supervisor loop crash #%d: %s", crash_count, exc, exc_info=True)
                if crash_count >= 3:
                    _supervisor_ready.clear()
                    end_generation_on_fault(FAULT_LOOP_FAILED, error=exc)
                    break
                # Backoff on the stop event, not time.sleep, so a shutdown is prompt.
                _supervisor_stop.wait(min(30, 2 ** crash_count))
    finally:
        progress_deadline = time.monotonic() + SUPERVISOR_JOIN_SEC if stop_requested() and not fault_cancel_reason() else None
        _watchdog_stop.set()
        try:
            stop_queue_writer()  # the doors after the loop publish synchronously where they stand
        finally:
            finish_supervisor_progress(DATA_DIR, progress_writer, deadline=progress_deadline, taken_tail=_event_ctx.__dict__.pop("taken_restart_tail", ()))
            _supervisor_thread = None


# Re-check deferred restarts each tick; sleeping here would block task_done.
_pending_restart: Dict[str, Any] = {}


def _handle_restart_in_supervisor(evt: Dict[str, Any], ctx: Any) -> None:
    return _restart_lifecycle._handle_restart_in_supervisor(sys.modules[__name__], evt, ctx)


def _check_pending_restart_drain(ctx: Any) -> bool:
    return _restart_lifecycle._check_pending_restart_drain(sys.modules[__name__], ctx)


def _perform_supervisor_restart(ctx: Any, *, restart_reason="agent_restart_request", evolution_restart=False) -> None:
    return _restart_lifecycle._perform_supervisor_restart(
        sys.modules[__name__], ctx, restart_reason=restart_reason, evolution_restart=evolution_restart)


def _boot_stopping(*, include_restart=True) -> bool:
    return (panic_termination_requested() or _supervisor_stop.is_set() or _exit_signalled.is_set()
            or (include_restart and (_restart_requested.is_set() or _restart_lifecycle._OWNER_STOP_BEGAN.is_set())))


def _wait_for_supervisor_update_finalize(*, stopping=None) -> Optional[bool]:
    """Slow dependency sync is not failure; a stopped or unpublished boot has no init outcome to spend."""
    stopping = stopping or _boot_stopping
    if server_boot.wait_init_outcome(_supervisor_init_done, stopping):
        return not bool(_supervisor_error)


def _boot_managed_update_tasks(body_stop: threading.Event | None = None) -> bool:
    """Finalize a pending update, restart after rollback, then refresh its feed."""
    try:
        from supervisor import git_ops, git_ops_updates as checkout
        from supervisor.update_merge import finalize_managed_update_on_boot

        colab = checkout.colab_checkout_kind(REPO_DIR)
        stopping = lambda: (body_stop is not None and body_stop.is_set()) or _boot_stopping()  # noqa: E731
        boot = server_boot.finalize_boot_update(sys.modules[__name__], finalize_managed_update_on_boot,
                                               colab=colab, body_stop=body_stop, stopping=stopping)
        if boot is None:
            return False
        result, handoff, ready, bootstrap_ok, adoption_ready = boot
        # A failed bootstrap (dependency sync or the import test of this tree) is not a ready generation even when
        # the supervisor thread survived it: the adoption of a tree that does not import is returned, not finalized.
        # An unproven Colab source settles nothing; its status still releases the Updates panel below. A switched
        # adoption refuses the update lock before that check and is judged by its own loaded-tree attestation.
        if result.get("reason") not in {"colab_boot_source_mismatch", "foreign_colab_checkout"}:
            body_adoption.settle_on_boot(DATA_DIR, REPO_DIR, supervisor_ready=adoption_ready)
        restarts = server_boot.publish_boot_stash_notice(result, stopping=stopping)  # its one marker reading decides
        if stopping():
            return False
        if restarts:
            # Completed restore custody survives re-exec; the restored generation
            # clears it without another checkout or restart.
            from supervisor.workers import close_repo_writer_admission

            close_repo_writer_admission("managed_update:rollback_restart")
            _request_restart_exit()
            return False
        if result.get("rolled_back") is True and not result.get("rollback_deferred"):
            handoff.resume_inline()  # completed restore, no restart follows
        server_boot.run_boot_update_check(not (colab and checkout.colab_update_pending(REPO_DIR)), broadcast_ws_sync,
            result=result, stopping=stopping, on_verified=(lambda: git_ops.advance_recovery_point(True))
            if not colab and ready and bootstrap_ok and result.get("rolled_back") is not True else None)
        return not stopping()
    except Exception:
        log.debug("boot managed-update tasks failed", exc_info=True)
        return False


def _execute_panic_stop(consciousness, data_dir=None) -> None:
    _execute_panic_stop_impl(consciousness, data_dir=DATA_DIR if data_dir is None else data_dir,
                             panic_exit_code=PANIC_EXIT_CODE, log=log)  # the accepting door's folder, end to end (#5015)

def _startup_owner_command(command: str, *, send_kwargs=None, source="web", user_id=0, chat_id=0, reply=None, data_dir=None):
    """Bind the emergency owner directly; startup Restart retains normal routing."""
    verb = read_command(command).name
    if verb not in {"/panic", "/restart"}:
        return None
    if verb == "/panic":  # nothing is loaded for it: a broken module cannot stand between Panic and the exit
        # ``accepted``: a Panic door's other folder than the one it was built for (#5015)
        return lambda accepted=None: _execute_panic_stop(_consciousness, data_dir if accepted is None else accepted)
    from supervisor.message_bus import try_get_bridge

    if (_supervisor_thread and _supervisor_thread.is_alive()
            and _supervisor_ready.is_set() and try_get_bridge() is not None):
        return None  # Preserve the ready transport's ordinary metadata/acceptance path.

    def execute():
        if source != "web":
            from ouroboros.server_control import external_owner_binding
            from supervisor.state import load_state

            known, owner, pair = external_owner_binding(load_state())
            if not (known and owner is not None and user_id > 0 and chat_id > 0 and pair == (user_id, chat_id)):
                return False  # Existing intake still owns refusal or first-time binding.
        # Onboarding may finish after HTTP admission. A newly live consumer
        # owns the ordinary command rather than two concurrent control paths.
        bridge = try_get_bridge()
        if (_supervisor_thread and _supervisor_thread.is_alive()
                and _supervisor_ready.is_set() and bridge is not None):
            if source == "web" and not (send_kwargs or {}).get("accepted_source_ref"):
                bridge.ui_send(command, **({"broadcast": False, **(send_kwargs or {})}))
            else:
                bridge.enqueue_local_message(command, source=source, user_id=user_id,
                                             chat_id=chat_id, **(send_kwargs or {}))
            return True
        from supervisor import state, git_ops, workers
        state.init(DATA_DIR)
        branch_dev, branch_stable = _runtime_branch_defaults()
        git_ops.init(REPO_DIR, DATA_DIR, "", branch_dev, branch_stable)
        context = SimpleNamespace(REPO_DIR=REPO_DIR, safe_restart=git_ops.safe_restart, PENDING=workers.PENDING,
                                  RUNNING=workers.RUNNING, kill_workers=workers.kill_workers)
        if reply is not None:
            body, said = restart_notice(REPO_DIR, DATA_DIR)
            reply(body, "", said)
        ok, message = _perform_owner_restart(context, reply)
        if not ok:
            log.error("Startup owner restart cancelled: %s", message)
            if reply is not None:
                reply(host_notice.fixed_source("restart_cancelled"), "failed", host_notice.fields("restart_cancelled", details=message))
        return True

    return execute


APP_START = time.time()


def _sync_gateway_settings_module() -> None:
    """Keep legacy server.* monkeypatch tests wired to gateway.settings."""
    _gateway_settings.load_settings = load_settings
    _gateway_settings.save_settings = save_settings
    _gateway_settings._apply_settings_to_env = _apply_settings_to_env
    _gateway_settings.apply_runtime_provider_defaults = apply_runtime_provider_defaults


async def api_settings_get(request):
    _sync_gateway_settings_module()
    return await _gateway_settings.api_settings_get(request)


async def api_settings_post(request):
    _sync_gateway_settings_module()
    return await _gateway_settings.api_settings_post(request)

starlette_backport.enable()  # before any route below compiles (Python 3.10's Starlette 1.6.0)
served_ui = ServedUI(REPO_DIR)  # `/` and `/static`; the lifespan applies OUROBOROS_UI_DIR per generation
index_page = served_ui.index_page

routes = [
    Route("/", endpoint=index_page),
    *collect_routes(
        data_dir=DATA_DIR,
        settings_handlers={
            "api_settings_get": api_settings_get,
            "api_settings_post": api_settings_post,
        },
    ),
    *served_ui.mounts(),  # public selected /auth, builtin /onboarding/static, selected /static last
]

from contextlib import ExitStack, asynccontextmanager, suppress
from types import SimpleNamespace


@asynccontextmanager
async def lifespan(app):
    """Admit the data root, UI/settings and import window before serving. ``/api/health`` reports the boot thread's steps."""
    from supervisor.update_merge import set_assisted_admission_generation
    global _event_loop, _dialogue_bridge, _supervisor_error, _bootstrap_ok, _body_stop
    BOOT.reset()
    _extensions_ready.clear()  # this generation's extensions have not registered yet
    with _readiness_lock:
        _supervisor_ready.clear()
        _supervisor_init_done.clear()
        _supervisor_error = _bootstrap_ok = None
    display_projections.reopen()  # an earlier lifespan's end closed the display duty: this generation's opens it again
    _dialogue_bridge = None
    lifespan_drive_root = pathlib.Path(getattr(getattr(app, "state", None), "drive_root", DATA_DIR))
    body_stop = _body_stop = threading.Event()  # lifespan-owned, survives supervisor revival
    pytest_default_real_data_dir = unisolated_test_root(lifespan_drive_root)
    live = not pytest_default_real_data_dir  # a bare pytest run must not initialize the real data root
    if live:  # an imported ASGI app is admitted here; main() already settled the same pre-serve step
        admit_data_root(lifespan_drive_root)
        server_boot.begin_settings_tier_boot(lifespan_drive_root, body_stop)
        server_boot.prepare_process_scope(lifespan_drive_root)
        queue_observation.bind_prior_pool(lifespan_drive_root)  # Stop can arrive as soon as the store opens
    _event_loop = asyncio.get_running_loop()
    ws_heartbeat_task = start_ws_heartbeat(_event_loop, _set_ws_event_loop, _has_ws_clients, broadcast_ws)
    held = live and server_boot.hold_interrupted_reset(lifespan_drive_root, BOOT)
    # Only an ordinary settings read persists the two compatibility upgrades. Boot
    # applies the provider defaults in-process, as launcher_onboarding.prepare_first_run_settings does.
    # The two normalizations are read-side: every reader applies the vocabulary
    # through config.normalize_settings_raw; readers that need a route re-derive
    # the provider defaults (task-start projection, Settings GET, onboarding and
    # the context-fit route resolver). Boot must not be a second author of those defaults.
    # Like the wizard, readiness takes operator input, not a previous projection.
    saved, unread = (load_settings(), "") if held else start_settings(partial(load_settings, migrate=True))
    settings, _, _ = apply_runtime_provider_defaults(saved)
    if unread and live:
        held = server_boot.hold_boot(lifespan_drive_root, BOOT, "settings", unread)
    _apply_settings_to_env(settings)
    served_ui.apply(app, settings)  # the saved UI choice and process-local restart facts, before serving
    # Pin boot-time runtime-mode after env apply; save_settings compares to this owner baseline.
    from ouroboros.config import initialize_runtime_mode_baseline
    initialize_runtime_mode_baseline()
    if held:
        yield  # keep the owner controls available, with no store, old queue, supervisor or first-run setup
        ws_heartbeat_task.cancel()
        return
    has_local = needs_local_model_autostart(settings)

    from ouroboros.gateway.history_reader import begin_generation
    history_reader = begin_generation(lifespan_drive_root) if live else None
    if live:
        store_switch.start(lifespan_drive_root, repo_dir=REPO_DIR, request_restart=_request_restart_exit)  # a pending switch, then the import owner off the ready path (P1)
    if not _exit_signalled.is_set():
        _supervisor_stop.clear()  # symmetric with teardown
    from ouroboros.gateway.update_progress import finalizer_retired, finalizer_started
    def stopping() -> bool:
        return body_stop.is_set() or _boot_stopping()
    start_body = bind_body_lifespan(
        lifespan_drive_root, body_stop, collection_ready=_supervisor_ready.is_set) if live else (lambda: None)
    startup_provider_ready = has_startup_ready_provider(settings)
    starts = _supervisor_starts
    if not startup_provider_ready:  # readiness follows the store's publication (store_switch.when_ready below)
        _supervisor_init_done.set()
        log.info("No supported provider or local routing configured. Supervisor not started.")

    boot = SimpleNamespace(host_service_task=None, host_service_server=None, host_service_listener=ExitStack(),
                           peer_door_task=None, peer_door_server=None, peer_door_listener=ExitStack(),
                           extension_reconcile_task=None)

    def _dialogue() -> None:
        """Import callback: cut over surviving dialogue before repairs (T2), even providerless.
        Open the owner bridge once provider-ready: here, or when settings start the supervisor."""
        from ouroboros import dialogue_store

        has_dialogue = dialogue_store.present(lifespan_drive_root) or dialogue_store.holds_dialogue_files(lifespan_drive_root)
        if (startup_provider_ready or has_dialogue) and not body_stop.is_set() and live:
            _dialogue_cutover(lifespan_drive_root)
        if startup_provider_ready and not body_stop.is_set() and live:
            _open_dialogue(settings, drive_root=lifespan_drive_root, stop_requested=stopping)

    def _after_extensions() -> None:
        """Ready stores and subscribers, before any worker consumes their events (even providerless)."""
        if body_stop.is_set() or not _await_extensions_ready(body_stop):
            return
        if history_reader is not None:
            history_reader.start(lifespan_drive_root, REPO_DIR, check_checkout=True)
        start_body()
        if not startup_provider_ready:  # after the store's publication: recovery writes, then readiness (P1)
            if not body_stop.is_set():
                _run_startup_task_recovery(lifespan_drive_root, REPO_DIR, skip_live_data=pytest_default_real_data_dir,
                    prior_worker_pids=_startup_worker_pids(lifespan_drive_root) if live else None,
                    providerless_hold=lambda: _supervisor_starts == starts and not stopping())
            if not body_stop.is_set():
                if live:
                    server_boot.recover_dialogue(lifespan_drive_root, REPO_DIR)
                with _readiness_lock:  # a supervisor a settings save started meanwhile owns readiness (#5136)
                    if _supervisor_starts == starts:
                        _supervisor_ready.set()
        elif not body_stop.is_set():
            _start_supervisor_if_needed(settings)

    finalizer_started(body_stop)
    set_assisted_admission_generation(serving=True, body_stop=body_stop)
    store_switch.when_ready(lifespan_drive_root, _dialogue, _after_extensions)  # never on this thread: it starts the coordinator next

    # --- the boot coordinator's steps, in the order the lifespan ran them before it served ---
    def _usage_store() -> None:  # the one journal import, on every door (providerless included)
        try:
            if live:
                usage_store.migrate_from_journal(lifespan_drive_root, initialize_journal=True, stop_requested=stopping)
        except Exception:
            log.critical("Usage store import failed at startup; money reads report it unavailable "
                         "until it succeeds", exc_info=True)
            raise

    def _extensions() -> None:  # reload enabled+reviewed extensions across restarts
        try:
            from ouroboros.config import get_skills_repo_path, load_settings as _load_settings
            from ouroboros.extension_import_staging import retire_extension_import_trees
            from ouroboros.extension_loader import reload_all as _reload_extensions, set_ws_broadcaster as _set_extension_ws_broadcaster
            _set_extension_ws_broadcaster(broadcast_ws_sync)
            if not live:
                log.info("Skipping extension reload_all against real DATA_DIR during pytest")
            else:
                _reload_extensions(lifespan_drive_root, _load_settings, repo_path=get_skills_repo_path() or None)
                retire_extension_import_trees(lifespan_drive_root)  # before a worker loads any
        finally:
            _extensions_ready.set()  # loaded or not, the subscribers that exist are registered: the supervisor may start

    async def _start_extension_reconcile() -> None:
        from ouroboros.config import get_skills_repo_path, load_settings as _load_settings
        from ouroboros.extension_reconcile_queue import extension_reconcile_pickup_loop

        boot.extension_reconcile_task = asyncio.create_task(
            extension_reconcile_pickup_loop(
                lifespan_drive_root,
                _load_settings,
                repo_path_getter=lambda: get_skills_repo_path() or None,
            ),
            name="extension-reconcile-pickup",
        )

    steps = [
        ("owned_stops", lambda: live and finish_unconfirmed_stops(lifespan_drive_root)),  # before any extension/replacement process (§9)
        ("inherited_records", lambda: live and start_inherited_import(lifespan_drive_root)),  # the one-time disk walk, off the ready path
        ("usage_store", _usage_store),
        ("usage_days", lambda: live and usage_days.start_count(lifespan_drive_root)),  # the calls by day, off the ready path
        ("event_queue_preparation", lambda: live and startup_provider_ready and server_boot.prepare_event_queue(lifespan_drive_root, stopping)),
        ("pinned_node", lambda: live and server_boot.prepare_pinned_node(lifespan_drive_root)),  # local, before any Playwright
        ("skills", lambda: live and server_boot.seed_skills(lifespan_drive_root, settings, provider_ready=startup_provider_ready)),
        ("projects", lambda: live and server_boot.reconcile_projects(lifespan_drive_root)),
        ("log_listings", lambda: live and server_boot.remember_log_listings(lifespan_drive_root)),
        ("services", lambda: server_boot.start_background_services(
            settings, local_model=has_local, boot_managed_update=lambda: _boot_managed_update_tasks(body_stop), warm_daemon=live,
            body_stop=body_stop,
            update_check=(body_stop, _restart_requested, _owner_restart_requested, _exit_signalled) if live else None)),  # the 6 h check
        ("host_service", lambda: server_boot.on_loop(_event_loop, server_boot.serve_host_service(
            lifespan_drive_root, boot, startup_owner_command=_startup_owner_command))),
        ("peer_door", lambda: live and server_boot.on_loop(_event_loop, server_boot.serve_peer_door(lifespan_drive_root, boot, supervisor_ready_event=_supervisor_ready, repo_dir=REPO_DIR))),
        ("review_jobs", lambda: live and server_boot.reconcile_review_jobs(lifespan_drive_root)),
        ("extensions", _extensions),
        ("ui_translation", lambda: live and _start_ui_translation(lifespan_drive_root, _supervisor_stop)),  # after the skills registered their tables
        ("mcp", server_boot.mcp_startup),
        ("extension_reconcile", lambda: live and server_boot.on_loop(_event_loop, _start_extension_reconcile())),
        ("store", lambda: live and server_boot.wait_store_published(lifespan_drive_root, body_stop)),
        ("supervisor_outcome", lambda: server_boot.wait_supervisor_outcome(_supervisor_ready, lambda: _supervisor_error, body_stop)),
    ]
    start_boot_coordinator(steps, stop=stopping)
    BOOT.serving()

    try:
        yield
    finally:
        _supervisor_stop.set()  # first: the loop must know a teardown owns what follows
        body_stop.set()  # the body runtime and the boot coordinator stop with the generation
        from ouroboros.delegate_collection import stop_body_runtime
        stop_body_runtime(lifespan_drive_root, wait=False)
        from ouroboros.maintenance import child as maintenance_child
        maintenance_child.stop()
        begin_owned_stop(lifespan_drive_root, cause=server_stop_cause())  # the grace starts here; cause and pending stops are recorded before any wait
        log.info("Server shutting down...")
        if history_reader is not None:
            history_reader.stop()
        # Let the tick leave before killing workers or closing their bridge, or it can respawn
        # a killed worker or meet EOF. Bounded inside the force-exit budget; stop suppresses crash counting.
        supervisor_thread = _supervisor_thread
        if supervisor_thread is not None and supervisor_thread.is_alive():
            supervisor_thread.join(timeout=SUPERVISOR_JOIN_SEC)
        # Terminal custody FIRST: this is the teardown's one irreversible durable
        # write and every wait below it is best effort (ARCHITECTURE, Shutdown).
        try:
            restart_requested = _restart_requested.is_set()
            from supervisor.workers import kill_workers
            cleanup_status, cleanup_reason = _begin_task_teardown(restart_requested)
            kill_workers(
                force=True,
                terminal_status=cleanup_status,
                result_reason=fault_cancel_reason() or cleanup_reason,  # a fault's unsaved rows name their cause
                stop_source="server_shutdown",
                **_restart_cleanup_kwargs(),
                **_managed_update_pending_kwargs(),
            )
            end_fault_held_runs()  # a fault's held tasks keep their saved work; their own delegated runs end
            # Record an explicit shutdown cause so a task interrupted by the shutdown is
            # never later read as a worker death. Diagnostic, so it runs AFTER the
            # custody write: append_jsonl waits up to two seconds for the log lock, and
            # that wait must never spend the force-exit budget on unterminalized workers.
            try:
                from ouroboros.utils import append_jsonl, utc_now_iso
                append_jsonl(
                    lifespan_drive_root / "logs" / "supervisor.jsonl",
                    {
                        "ts": utc_now_iso(),
                        "type": "server_shutdown",
                        "cause": server_stop_cause(restart_requested),
                        "restart_exit": restart_requested,
                    },
                )
            except Exception:
                log.debug("Failed to record server_shutdown event", exc_info=True)
        except Exception:
            pass
        finish_display_and_socket_lines()  # the last display pass, then the socket lines, while the grace is fresh
        if _restart_requested.is_set():
            try:
                _stop_owned_daemon_for_new_pin()
            except Exception:
                log.critical("Planned restart: engine pin check raised; the owned daemon is left serving",
                             exc_info=True)
        extension_reconcile_task = boot.extension_reconcile_task
        if extension_reconcile_task is not None:
            extension_reconcile_task.cancel()
            with suppress(asyncio.CancelledError, asyncio.TimeoutError):
                await asyncio.wait_for(extension_reconcile_task, timeout=30)
        await server_boot.stop_embedded_services(boot)
        ws_heartbeat_task.cancel()
        with suppress(asyncio.CancelledError):
            await ws_heartbeat_task

        try:
            from ouroboros.local_model import get_manager
            get_manager().stop_server()
        except Exception:
            pass
        stop_owned_work(lifespan_drive_root)  # the generation's one bounded stop; a started one is joined
        server_boot.stop_extension_loop()
        try:
            from ouroboros.extension_companion import get_global_supervisor
            supervisor = get_global_supervisor()
            if supervisor is not None:
                supervisor.stop_all()
        except Exception:
            pass
        try:
            from supervisor.message_bus import get_bridge
            get_bridge().shutdown()
        except Exception:
            pass
        _shutdown_supervisor_event_bus()
        finalizer_retired(body_stop)
        if _body_stop is body_stop:
            set_assisted_admission_generation(serving=False)
            _body_stop = None


app = NetworkAuthGate(Starlette(routes=routes, lifespan=lifespan, middleware=TEXT_COMPRESSION), served_ui=served_ui)
app.app.state.drive_root = pathlib.Path(DATA_DIR)  # type: ignore[attr-defined]
app.app.state.repo_dir = pathlib.Path(REPO_DIR)  # type: ignore[attr-defined]
app.app.state.broadcast_ws_sync = broadcast_ws_sync  # type: ignore[attr-defined]
app.app.state.app_start = APP_START  # type: ignore[attr-defined]
app.app.state.supervisor_ready_event = _supervisor_ready  # type: ignore[attr-defined]
app.app.state.supervisor_init_done_event = _supervisor_init_done  # type: ignore[attr-defined]
app.app.state.get_supervisor_error = lambda: _supervisor_error  # type: ignore[attr-defined]
app.app.state.describe_bg_consciousness_state = partial(_describe_bg_consciousness_state, behind=True)  # type: ignore[attr-defined]
app.app.state.describe_consciousness = lambda: describe_consciousness(_ready_consciousness(), supervisor_failed=bool(_supervisor_error))  # type: ignore[attr-defined]
app.app.state.startup_owner_command = _startup_owner_command
app.app.state.request_restart = _request_restart_exit  # type: ignore[attr-defined]
app.app.state.runtime_branch_defaults = _runtime_branch_defaults  # type: ignore[attr-defined]
app.app.state.bind_host = _BIND_HOST  # type: ignore[attr-defined]
app.app.state.port_file = PORT_FILE  # type: ignore[attr-defined]
app.app.state.default_port = DEFAULT_PORT  # type: ignore[attr-defined]
app.app.state.start_supervisor_if_needed = _start_supervisor_if_needed  # type: ignore[attr-defined]


def _restart_cleanup_kwargs() -> dict:
    """Owner Restart already asked its delegated runs to stop (the engine is kept): no second reconcile
    here; every application stop keeps saved work and accepted queue for the next boot (#1563)."""
    if _owner_restart_requested.is_set():
        return {"reconcile_delegate_custody": False, "retain_saved_work": True}
    return {"retain_saved_work": True}


def _emergency_process_cleanup() -> dict:
    """Kill child processes, workers and companions; the kill census. The main and
    Host Service listeners close with this process: no port is swept."""
    from ouroboros.startup_historical_audit import live_background_children, stop_background_children
    background = stop_background_children()
    with suppress(Exception):  # a teardown cut short may not have stopped the local model: ask the loaded one, if any
        if (model := sys.modules["ouroboros.local_model"].get_manager(create=False)) is not None:  # no import: it waits
            model.panic_stop(request_only=True)  # its server, an install and a stop still waiting: no lock, no wait
    begin_owned_stop(DATA_DIR, cause=server_stop_cause())  # the grace starts here; cause and pending stops are recorded before any wait
    worker_exits = None  # the pool's own PID census; None until kill_workers ran to its end
    try:
        from supervisor.workers import kill_workers, last_worker_exit_census
        cleanup_kwargs = _restart_cleanup_kwargs()
        if _restart_requested.is_set():
            # Even after a Uvicorn timeout, finalize tasks as interrupted by restart, not worker death.
            cleanup_status, cleanup_reason = _shutdown_task_cleanup_args(True)
            cleanup_kwargs.update(terminal_status=cleanup_status, result_reason=cleanup_reason,
                                  stop_source="server_shutdown")
        kill_workers(force=True, archive_service_logs=False,
                     **cleanup_kwargs, **_managed_update_pending_kwargs())
        worker_exits = last_worker_exit_census()
    except Exception:
        pass
    share = _half_of_the_grace_left()
    finish_supervisor_telemetry(share)  # before the manager joins the child census
    finish_consciousness_tick(share)
    if _restart_requested.is_set():
        try:
            _stop_owned_daemon_for_new_pin()
        except Exception:
            log.critical("Planned restart: engine pin check raised; the owned daemon is left serving",
                         exc_info=True)
    owned_stop = stop_owned_work(DATA_DIR)  # the same one stop: joined until it completes or its deadline
    import multiprocessing
    for child in multiprocessing.active_children():
        try:
            child.kill()  # by its own Process: a number alone may be another program's by now
        except OSError:
            pass
        try:  # reap it: a zombie would keep active_children non-empty past this exit
            child.join(timeout=2)
        except Exception:
            pass
    if _restart_requested.is_set() and not panic_termination_requested():
        from ouroboros.gateway.history_reader import reader
        reader.wait_stopped()  # unfinished history still appears in the census below
        body_adoption.arm(DATA_DIR, worker_exits=worker_exits,
                          live_children=multiprocessing.active_children() + live_background_children(background),
                          owned_stop=owned_stop, owner_restart=_owner_restart_requested.is_set())
    try:
        from ouroboros.extension_companion import panic_kill_all
        panic_kill_all()
    except Exception:
        pass
    supervisor = _supervisor_thread  # includes final dialogue handoff after a timed-out join
    clock = sys.modules.get("ouroboros.consciousness")  # no cold import on teardown
    return {"worker_exits": worker_exits, "owned_stop": owned_stop, "display_pass_alive": not drain_display_projections(share),
            "telemetry_pass_alive": telemetry_in_flight(), "consciousness_pass_alive": bool(clock and clock.tick_in_flight(share)),
            "supervisor_alive": supervisor is not None and supervisor.is_alive(), **dialogue_exit_facts(DATA_DIR),
            "live_children": multiprocessing.active_children() + live_background_children(background)}

def main() -> int:
    from ouroboros.delegate_recovery import observe_restart_parent
    # A Windows direct successor first waits for its parent, which holds the data root until it exits;
    # admission then follows that exit, and a Panic exit ends the successor before any write.
    if observe_restart_parent().get("exit_code") == PANIC_EXIT_CODE:
        configure_process_logging(drive_logs=None)
        log.critical("The previous server generation exited by Panic; its restart successor stops")
        return PANIC_EXIT_CODE
    reset_launch = ResetLaunch(REPO_DIR, _LAUNCHER_MANAGED) if not _pytest_default_real_data_dir else None
    if not _pytest_default_real_data_dir:
        try:
            admit_data_root(DATA_DIR, reset_launch=reset_launch)
        except ServerAdmissionRefused as refusal:
            configure_process_logging(drive_logs=None)
            log.error("Server not started: %s", refusal)
            return 2
    # Sole server.log writer; tests on the real default data root retain only the stream handler.
    configure_process_logging(drive_logs=None if _pytest_default_real_data_dir else DATA_DIR / "logs")
    raise_open_file_limit()  # the body follows each live run on its own transport: hundreds of runs are hundreds of files
    tune_server_process()  # threads hand over sooner and collect less often; on a Mac they go before ordinary processes
    try:
        if not _pytest_default_real_data_dir:
            server_boot.prepare_process_scope(DATA_DIR)
    except ServerAdmissionRefused as refusal:
        log.error("Server not started: %s", refusal)
        return 2
    if not automatic_launch_allowed(os.environ.get("OUROBOROS_LAUNCH_INTENT", "owner"), DATA_DIR, log):
        return 0
    # Verify the settings trust roots before resolving the saved bind host: a benchmark parent's exact integrity
    # pin and a named deployment policy; a malformed/replaced one never becomes product defaults or unmanaged.
    try:
        verify_settings_integrity()
    except SettingsIntegrityError as refusal:
        log.error("Server not started: settings verification failed: %s", refusal)
        return 2
    env_host = os.environ.get("OUROBOROS_SERVER_HOST", "").strip()
    try:  # with a start's patience: a refusal of a few seconds must not bind this server to another address
        saved_host = "" if env_host else str(start_settings(load_settings)[0].get("OUROBOROS_SERVER_HOST") or "").strip()
    except Exception:
        saved_host = ""
    default_host = (reset_launch and reset_launch.boot_host) or env_host or saved_host or DEFAULT_HOST
    args = parse_server_args(default_host, DEFAULT_PORT)
    host_source = "cli" if args.host_explicit else (
        ("launcher" if _LAUNCHER_MANAGED else "environment") if env_host else "settings")
    global _BIND_HOST
    _BIND_HOST = args.host
    app.app.state.bind_host = args.host  # type: ignore[attr-defined]
    auth_warning = get_network_auth_startup_warning(args.host)
    if auth_warning:
        log.warning(auth_warning)
    auth_error = validate_network_auth_configuration(args.host)
    if auth_error:
        log.error(auth_error)
        return 2
    server = _SignalStopServer(None)  # the config follows the port choice; the stop watcher must not
    server.watch_launcher_stop()  # wait for it: a launcher quit or exit from here on ends this start
    try:
        actual_port = find_free_port(args.host, args.port, reserved=reserved_service_ports())
    except OSError as refusal:
        log.error("Server not started: %s", bind_refusal_words(args, refusal))
        return 2
    if _exit_signalled.is_set():
        log.info("Stop requested before the server started serving; exiting.")
        return 0
    server.config = uvicorn.Config(
        **recall_serving_app(app),  # proxy headers apply inside the recall door's raw-peer check (server_auth)
        host=args.host,
        port=actual_port,
        log_level="warning",
        log_config=None,  # uvicorn loggers propagate to the root handlers
        ws_ping_interval=20,
        ws_ping_timeout=20,
        # Leave time for terminal custody inside the launcher stop budget (#1142).
        timeout_graceful_shutdown=SERVER_GRACEFUL_SHUTDOWN_TIMEOUT_SEC,
    )
    _uvicorn_exited = threading.Event()

    def _check_restart():
        """Own final cleanup and transfer, whether or not uvicorn returns."""
        while not _restart_requested.wait(0.5):
            if _uvicorn_exited.is_set():
                return
        log.info("Restart requested — closing WebSocket clients and shutting down server.")

        loop = _event_loop
        if loop:
            try:
                asyncio.run_coroutine_threadsafe(close_all_ws(), loop).result(timeout=3)
            except Exception:
                pass

        server.should_exit = True

        # This bounds the graceful wait; the owned-work stop below has its own
        # deadline inside the launcher's grace, then this thread exits.
        force_exit_timeout_sec = 5 if _LAUNCHER_MANAGED else 30
        if not _uvicorn_exited.wait(timeout=force_exit_timeout_sec):
            log.warning("Uvicorn did not exit within %ss; finishing cleanup before restart",
                        force_exit_timeout_sec)
        try:
            # Our listeners close on exit/exec; port sweeps add no ownership proof.
            cleanup = _emergency_process_cleanup()
            restart_drained = _uvicorn_exited.is_set() and not _exit_signalled.is_set() and not panic_termination_requested()
            outcome = store_switch.switch_at_restart(DATA_DIR, REPO_DIR, cleanup, restart_drained=restart_drained)
            if not _LAUNCHER_MANAGED:
                if reset_launch is not None:
                    reset_launch.select_reset_reexec(outcome)
                if _planned_delegate_restart_transaction_id:
                    from ouroboros.delegate_recovery import PLANNED_RESTART_TRANSACTION_ENV

                    os.environ[PLANNED_RESTART_TRANSACTION_ENV] = _planned_delegate_restart_transaction_id
                _restart_current_process(args.host, actual_port)
        except Exception:
            log.exception("Restart failed; cleanup or transfer is unconfirmed, custody retained")
            return exit_after_shutdown(1)  # Panic retains termination even when cleanup/transfer failed.
        exit_after_shutdown(RESTART_EXIT_CODE)

    restart_thread = threading.Thread(target=_check_restart, daemon=True)
    restart_thread.start()
    app.app.state.restart_consumer = restart_thread  # type: ignore[attr-defined]  # actual Reset consumer

    try:
        with bound_service_socket(DATA_DIR, "main", args.host, actual_port,
                                  server_host_source=host_source) as listener:
            bound_host, actual_port = listener.getsockname()[:2]
            if reset_launch is not None:
                app.app.state.reset_launch_protection = lambda root: reset_launch.approve(bound_host, root)
            write_port_file(PORT_FILE, actual_port)
            bind_fault_exit(args.host, actual_port, launcher_managed=_LAUNCHER_MANAGED, repo_dir=REPO_DIR, cleanup=_emergency_process_cleanup, restart=_restart_current_process_impl)  # the fault door: main's return and its backstop
            log.info("Starting Ouroboros server on %s:%d", args.host, actual_port)
            server.run(sockets=[listener])
    finally:
        _uvicorn_exited.set()
        if _restart_requested.is_set():
            restart_thread.join()  # uvicorn returning does not complete cleanup or direct re-exec

    return fault_exit()  # the bound fault decision, taken once; 0 without a fault


def executable_main() -> None:
    """Command boundary: unwind lifecycle cleanup before bypassing capture joins."""
    import signal
    from ouroboros.platform_layer import SHUTDOWN_SIGNALS

    exit_signal = None

    def stop(signum, _frame):
        # Uvicorn replays here after its lifespan. Never interrupt main's final
        # restart join; before serving, its existing stop latch ends startup.
        nonlocal exit_signal
        exit_signal = signum
        _exit_signalled.set()
        _supervisor_stop.set()

    handlers = {}
    try:
        signals = list(SHUTDOWN_SIGNALS)
        if hasattr(signal, "SIGBREAK"):
            signals.append(signal.SIGBREAK)
        for signum in signals:
            handlers[signum] = signal.signal(signum, stop)
        code = main()
        if exit_signal is not None:
            code = 128 + exit_signal
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except (OSError, ValueError):
            code = code or 120  # Broken/closed output cannot restore the executor join.
        exit_after_shutdown(code)  # Accepted Panic retains its writes and exit.
    finally:
        for signum, handler in handlers.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    executable_main()
