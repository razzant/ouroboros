"""The boot coordinator's steps of the server lifespan.

What the lifespan ran before it served now runs here, in the same order, on the boot
coordinator's thread while the socket already answers (``server_liveness.start_boot_coordinator``;
the step list and the pinned seams stay in ``server.py::lifespan``). A step does its work or
raises, and the coordinator records the outcome in the boot document; ``on_loop`` and
``stop_extension_loop`` are helpers, not steps. One step, ``prepare_event_queue``, gives the event
bus a head start on its own thread while the extensions load; the supervisor waits for it to end
(``wait_event_queue``) before it initializes its workers, and its queue restore waits for a saved
queue it cannot decide yet (``SavedQueueWait``). Nothing here decides readiness; the two waits at the
end only observe the store's publication and the supervisor's outcome for the document's phase.
"""

from __future__ import annotations

import asyncio
import os
import pathlib
import sys
import threading
import time
from concurrent.futures import Future, wait
from typing import Any, Callable, Optional

import uvicorn

from ouroboros import store_switch
from ouroboros.config import RESTART_NOTICE_SAVE_POLL_SEC, RESTART_NOTICE_SAVE_WAIT_SEC
from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
from ouroboros.host_notice import SAVED_QUEUE_WORDS as _SAVED_QUEUE_WORDS
from ouroboros.launch_roots import packaged_body
from ouroboros.server_entrypoint import bound_service_socket, finish_admitted_start
from ouroboros.server_liveness import BOOT, HELD_WORDS, BootDocument
from ouroboros.server_process import _embedded_uvicorn_server, log


def prepare_process_scope(root: pathlib.Path) -> None:
    """Complete the post-lock, pre-serve step once, also for imported ASGI and repeated lifespan entry."""
    finish_admitted_start(root, lambda: _prepare_admitted_process(root))


def _prepare_admitted_process(root: pathlib.Path) -> str:
    """Retry Panic's local duties before any exit-proof refusal or new connection."""
    from ouroboros import process_scope
    from ouroboros.installation_stop import installation_panic

    process_scope.initialize_installation_scope(root)
    try:
        if installation_panic(root, strict=True):
            from ouroboros.remote_stops import close_forwards

            result = close_forwards(root)
            if result.get("error") or any(row["unconfirmed"] or row.get("publication_cleanup")
                                          for row in result.get("tunnels", {}).values()):
                log.warning("Local remote-engine cleanup after Panic is not confirmed: %s", result)
    except Exception:
        log.warning("Local remote-engine cleanup after Panic is not confirmed", exc_info=True)
    return restart_proof_refusal(root)


def restart_proof_refusal(root: pathlib.Path) -> str:
    """After the old Panic's saved identities are retried and before serving, the admitted server receives its
    restart's exit proof (``delegate_recovery.receive_restart_return``), so a later start never meets it as an offer.
    What it cannot read or bind refuses this start: the reason, its path named, is logged and returned, and the caller
    still ends Panic's local duties before it exits (#5136)."""
    from ouroboros.delegate_recovery import PLANNED_RESTART_TRANSACTION_ENV, receive_restart_return

    try:
        try:
            receive_restart_return(root)
        except OSError as exc:
            if isinstance(exc, TimeoutError) or not os.environ.get(PLANNED_RESTART_TRANSACTION_ENV):
                raise  # the publisher's lock already waited; the launcher has its own retry
            time.sleep(0.05)  # a direct successor gets one fresh look before its only process would exit
            receive_restart_return(root)
    except Exception as exc:
        log.error("Server not started: Restart return could not be received before serving: %s", exc)
        return f"Restart return could not be received before serving: {exc}"
    return ""


def warm_skill_source_caches(root: pathlib.Path) -> Optional[threading.Thread]:
    """Refresh absent or stale hub/git source snapshots off the boot path so Turn-0 catalogs stay warm."""
    if os.environ.get("OUROBOROS_PYTEST_ACTIVE") == "1":
        return None
    from ouroboros.installation_stop import installation_panic

    try:
        if installation_panic(root, strict=True):
            return None
    except Exception:
        return None

    def _warm() -> None:
        try:
            from ouroboros.skill_source_catalog import _stale, read_snapshot, refresh_source
            from ouroboros.skill_source_git import read_meta, refresh_in_background
            from ouroboros.skill_sources import load_sources

            for row in load_sources():
                if row.get("kind") not in {"hub", "git"}:
                    continue
                if read_snapshot(root, row) is None or _stale(read_meta(root, row)):
                    refresh_in_background(root, row, refresh_source)
        except Exception:
            log.debug("Background skill source cache warm failed", exc_info=True)

    thread = threading.Thread(target=_warm, daemon=True, name="skill-sources-warm")
    thread.start()
    return thread


def seed_skills(root: pathlib.Path, settings: dict, *, provider_ready: bool) -> None:
    """The skills part of startup: the built-in source's work on this data root, then the starter
    installer for a new install that skips onboarding (``skill_starter.skills_startup``)."""
    from ouroboros.skill_starter import skills_startup

    skills_startup(root, settings, provider_ready=provider_ready)
    warm_skill_source_caches(root)


def reconcile_projects(root: pathlib.Path) -> None:
    """Initialize a first Project registry, restore a certified copy, or reconcile the existing rooms."""
    from ouroboros.projects_registry import reconcile_projects as reconcile

    reconcile(root)


def maintenance_lanes() -> Any:
    """The serving root's maintenance lanes, for a dispatch of their looks: they start no child while this server's
    update door is closed. Bound here, at each dispatch and never at boot, so the maintenance module (also the
    child's own) imports no pool and the boot path imports nothing for it."""
    from ouroboros.maintenance import child

    child.bind_hold(_writer_gate_held)
    return child


def _writer_gate_held() -> bool:
    """This server's writer gate as the lanes read it (``workers.repo_writer_gate_held``), asked at every check and
    without importing the pool: a pool this process never loaded, or one an interrupted merge left unimportable,
    never closed its latch, and a look (the providerless boot's dialogue call) does not wait on its import."""
    held = getattr(sys.modules.get("supervisor.workers"), "repo_writer_gate_held", None)
    return bool(held and held())


def recover_dialogue(root: pathlib.Path, repo_dir: pathlib.Path) -> None:
    """Without a supervisor, start the boot-only look in the same maintenance slot."""
    maintenance_lanes().tick(root, repo_dir, after_dialogue=lambda: reconcile_projects(root))


def resume_peer_replies(root: pathlib.Path) -> None:
    """Once boot recovery reconciled their producers (``server_maintenance._run_startup_task_recovery``, on either
    boot path): the replies a restart left owed to linked Ouroboroses, from their addressed records only
    (``peer_replies.resume_owed``), never a scan of history, plus startup channel announcements (R6)."""
    from ouroboros.peer_channel import announce_existing_channels_at_start
    from ouroboros.peer_replies import resume_owed

    try:
        resume_owed(root)
    except Exception:  # noqa: BLE001 - a boot step never fails over an owed reply; its record stays for a later start
        log.warning("owed peer replies were not resumed", exc_info=True)
    try:
        announce_existing_channels_at_start(root)
    except Exception:  # noqa: BLE001
        log.warning("peer channels were not announced at startup", exc_info=True)
    try:
        from ouroboros.peer_ssh_manager import sync_all as sync_peer_ssh

        sync_peer_ssh(root)
    except Exception:  # noqa: BLE001
        log.warning("peer SSH channel holders did not start at boot", exc_info=True)


def remember_log_listings(root: pathlib.Path) -> threading.Thread:
    """The archive listing a process's first owner turn would make for its task's recent tools and
    events, made once off the turn, so that turn starts from it (``Memory.remember_log_listings``).
    It grows with the archive, so a daemon thread makes it, off the steps readiness waits for, as the
    catalogue is observed; a turn that comes first lists for itself."""
    from ouroboros.memory import Memory

    thread = threading.Thread(target=Memory(root).remember_log_listings, daemon=True, name="log-listings")
    thread.start()
    return thread


def prepare_pinned_node(root: pathlib.Path) -> Optional[threading.Thread]:
    """Boot step, on disk only: before skills, extensions, MCP servers and companions, this process names Playwright's
    driver Node (``node_runtime.select_local_playwright_node``), so in-process extensions and every child it builds an
    environment for never run the SDK's own Node. Preparing the pin's Node, when it still has to be copied or
    downloaded (an operator's explicit driver does not change that: skills and the gate's Node lane use the pin's
    too), is ``request_pinned_node``'s, off the steps readiness waits for, as the owned daemon's warm-up is."""
    from ouroboros.node_runtime import select_local_playwright_node

    return request_pinned_node(root) if select_local_playwright_node() else None


_PREPARING = threading.Lock()  # one preparation thread per process; the install lock orders processes


def request_pinned_node(root: "pathlib.Path | None" = None) -> Optional[threading.Thread]:
    """Prepare the pin's Node off the caller's path (``finish_pinned_node`` on a daemon thread), single-flight: a
    request while one runs in this process is that one. Asked by the boot step and by an acting consumer that found the
    pin unprepared after a failed attempt (a skill or companion start, the attach role, the gate's Node lane), never by
    a lookup, an environment built for a child, a status read or read-only work. No timer: the next acting consumer
    asks again. ``OUROBOROS_PYTEST_ACTIVE=1`` starts none, as it blocks dependency installs. ``root``: the data root
    whose extensions are asked again, by default this process's."""
    if os.environ.get("OUROBOROS_PYTEST_ACTIVE") == "1" or not _PREPARING.acquire(blocking=False):
        return None
    if root is None:
        from ouroboros.config import DATA_DIR as root

    def _prepare() -> None:
        try:
            finish_pinned_node(root)
        finally:
            _PREPARING.release()

    thread = threading.Thread(target=_prepare, daemon=True, name="pinned-node")
    thread.start()
    return thread


def finish_pinned_node(root: pathlib.Path) -> str:
    """Prepare the pin's Node, Node only (never the engine or an account), under the install lock a browser call joins;
    then this process's automatic selection names it, and ``requeue_waiting_extensions`` asks again. A failure is
    logged: the next acting consumer (``request_pinned_node``), the browser tool and the next boot try again."""
    from ouroboros.claudexor_runtime import get_runtime_manager
    from ouroboros.node_runtime import select_playwright_node

    try:
        get_runtime_manager().reviewed_node(allow_install=True)
        node = select_playwright_node()
    except Exception as exc:
        log.warning("The pinned Node for Playwright's driver was not prepared: %s", exc)
        return ""
    requeue_waiting_extensions(root)
    return node


def requeue_waiting_extensions(root: pathlib.Path) -> None:
    """After the pin's Node was prepared: each enabled extension not live in this process is asked again through the
    server's reconcile queue (``request_extension_reconcile``, file-backed, so a worker's request reaches it too): one
    whose load failed on the planned path, as one starting Playwright while loading does, or one still loading, whose
    reconcile waits for that load (its lifecycle lock). A disabled one is never asked; a live one is not reloaded."""
    from ouroboros.config import get_skills_repo_path
    from ouroboros.extension_reconcile_queue import request_extension_reconcile
    from ouroboros.extension_registry_state import _extensions, _lock
    from ouroboros.skill_loader import discover_skills

    skills = discover_skills(root, repo_path=get_skills_repo_path() or None)
    with _lock:
        live = set(_extensions)
    for name in sorted(s.name for s in skills if s.manifest.is_extension() and s.enabled and s.name not in live):
        request_extension_reconcile(root, name, reason="pinned Node prepared", source="server")


def start_background_services(settings: dict, *, local_model: bool, boot_managed_update: Callable[[], Any],
                              warm_daemon: bool, update_check: Optional[tuple] = None,
                              body_stop: threading.Event | None = None) -> None:
    """P2: finalize a pending managed merge update (post-boot smoke / boot-loop rollback) and run a
    one-shot boot-time update check (check-on-restart) so the main-screen Update badge reflects
    availability, then — where the lifespan passes ``update_check`` (``(stop, *restart_events)``) — keep
    checking every six hours on one thread of the serving lifespan (``update_check_cadence``); the
    boot check and timer discover builds without requesting a description or running a model.
    Local autostart goes first. The owned daemon is warmed, and an
    OpenRouter install's model catalogue observed unless a process recorded a current one with prices, for
    provisioned homes only (``warm_daemon``): background work off the startup path, so a request
    reads the catalogue and never waits for it. The warm-up starts at once unless this boot inherited a
    pending transition (``pending_transition``): after an update marker alone it follows the boot's verdict,
    only once the marker is gone (``_finish_boot_update``); after a body adoption it is left to the first real
    caller, since the adoption's finalizer archives outcomes it did not accept before that verdict. So the host's
    own speculative start never raises the engine's data floor for a version about to be rolled back. That holds
    back this start only: a task that needs the engine before the verdict still starts it. A sign-in entry naming a copy
    of the app that is gone is re-pointed at this one (``desktop_autostart.follow_moved_app``, fail-soft)."""
    try:
        if local_model and settings.get("LOCAL_MODEL_SOURCE"):
            from ouroboros.local_model_autostart import auto_start_local_model

            threading.Thread(target=auto_start_local_model, args=(settings,), daemon=True, name="local-model-autostart").start()
        pending = pending_transition() if warm_daemon else ""
        threading.Thread(target=_finish_boot_update, args=(boot_managed_update, pending == "update", body_stop),
                         daemon=True, name="boot-managed-update").start()
    except Exception:
        if body_stop is not None:
            from ouroboros.gateway.update_progress import finalizer_finished

            finalizer_finished(body_stop, unobserved=body_stop.is_set)
        raise
    if update_check is not None:  # one thread per serving lifespan, with or without a provider (owner 8.12)
        stop, *restart_events = update_check
        restarting = lambda: stop.is_set() or any(e.is_set() for e in restart_events)  # noqa: E731
        threading.Thread(target=update_check_cadence, args=(stop, restarting), daemon=True, name="update-check").start()
    if warm_daemon:
        from ouroboros.claudexor_daemon import warm_owned_daemon

        if not pending:
            warm_owned_daemon()
    from ouroboros.execution_domain import say_what_panic_leaves

    say_what_panic_leaves()
    from ouroboros.provider_models import configured_kinds

    if warm_daemon and "openrouter" in configured_kinds(settings):  # any OpenRouter key, built-in or added, that serves
        from ouroboros.llm import LLMClient

        threading.Thread(target=LLMClient.prefetch_openrouter_catalog, daemon=True, name="openrouter-catalog").start()
    from ouroboros.desktop_autostart import follow_moved_app

    follow_moved_app()


def pending_transition() -> str:
    """The transition this data root holds pending: ``"adoption"`` while a body adoption is in a pending phase
    (``body_adoption.transition_pending``), with an update marker or without; else ``"update"`` while a managed
    update's transaction marker exists (valid, corrupt or future: ``supervisor.update_merge.active_update_tx``); else
    ``""``. A read that fails is doubt and answers ``"adoption"``, the transition that withholds the warm-up."""
    try:
        from ouroboros import body_adoption
        from ouroboros.config import DATA_DIR
        from supervisor.update_merge import active_update_tx

        if body_adoption.transition_pending(DATA_DIR):
            return "adoption"
        return "update" if active_update_tx() else ""
    except Exception:
        log.warning("Whether an update or adoption is pending could not be read; the engine warm-up waits",
                    exc_info=True)
        return "adoption"


def _finish_boot_update(boot_managed_update: Callable[[], Any], warm_after: bool,
                        body_stop: threading.Event | None = None) -> None:
    """The boot's managed-update finalization, then, when this boot's only pending transition was an update marker
    (``warm_after``), the owned engine's warm-up only on positive evidence that this boot was accepted: nothing is
    pending anymore. A marker still present (a rollback that restarts, a corrupt or future marker, a deferred Colab
    boot, an unfinished smoke), an exception or any doubt starts nothing: the first real caller starts the engine."""
    try:
        if boot_managed_update() is not False and warm_after and not pending_transition() and (
            body_stop is None or not body_stop.is_set()
        ):
            from ouroboros.claudexor_daemon import warm_owned_daemon

            warm_owned_daemon()
    except Exception:
        log.warning("The boot's update finalization raised; the engine warm-up is left to the first caller",
                    exc_info=True)
    finally:
        if body_stop is not None:
            from ouroboros.gateway.update_progress import finalizer_finished

            finalizer_finished(body_stop, unobserved=body_stop.is_set)


UPDATE_CHECK_SEC = 6 * 3600  # the host's own update check; the boot's check stands for the first


def update_check_cadence(stop: threading.Event, restarting: Callable[[], bool], *, interval: float = UPDATE_CHECK_SEC,
                         check: Callable[[Callable[[], bool]], Any] = None) -> None:
    """The background update check's loop, on its own thread of the serving lifespan: the first check comes one
    cadence after the thread starts (the boot's own check stands for the first), each later one a cadence after
    the previous returned. A failed check is quiet (DEBUG) and ends no cadence. ``stop`` ends the loop at once and
    is never held on a network call: a check in flight runs to its own bounded timeouts and holds nothing the
    teardown waits for, so Stop and Panic stay immediate."""
    check = check or background_update_check
    while not stop.wait(interval):
        try:
            check(restarting)
        except Exception:
            log.debug("background update check failed", exc_info=True)


def _owner_update_busy(restarting: Callable[[], bool], repo: pathlib.Path) -> bool:
    """True whenever an owner update, rollback, store switch, or pending restart owns this generation."""
    from ouroboros.deployment_policy import body_replacement_refusal
    from ouroboros.gateway import update_progress
    from supervisor import git_ops, update_merge
    from supervisor.git_ops_updates import colab_checkout_kind, colab_update_pending

    if (restarting() or body_replacement_refusal()
            or (colab_checkout_kind(repo) and colab_update_pending(repo))
            or str(os.environ.get("OUROBOROS_DISABLE_MANAGED_UPDATES", "") or "").strip() == "1"
            or bool(update_merge._UPDATE_LOCK_HELD)):
        return True
    tx = update_merge.active_update_tx()
    if tx:
        return True
    progress = update_progress.snapshot(tx)
    if progress.get("current_generation") is True and (
        bool(progress.get("active"))
        or bool(progress.get("restart_required"))
        or str(progress.get("result") or "") in ("restart_requested", "restart_required")
    ):
        return True
    return os.path.lexists(git_ops.current_drive_root() / store_switch.INTENT_REL)


def background_update_check(restarting: Callable[[], bool], *, repo: Optional[pathlib.Path] = None) -> str:
    """The host's periodic 6 h update probe fetches the selected feed into its own bare Git under the
    installation's data. It writes no serving Git data or ``update_letter.json`` and uses no GitHub HTTP,
    remote tag-list request, or model. It yields immediately while an owner update, rollback, store switch, or
    current-generation pending restart is active, managed updates are disabled, or the deployment owns the
    program (``"owner"``), and while a manual/boot check is mid-flight (``"press"``). A skipped, aborted,
    failed or unpublished probe publishes nothing; each probe whose record the state store commits
    publishes one ``update_progress_changed``, so a connected page reads the fresh ``checked_at`` even
    when the feed's tip did not change. An empty answer is one completed probe, found or not."""
    from ouroboros.gateway import update_progress
    from supervisor import git_ops
    from supervisor.git_ops_updates import probe_managed_update_status

    repo_path = pathlib.Path(repo or git_ops.current_repo_dir())
    _status, aborted, published = probe_managed_update_status(
        owner_busy=lambda: _owner_update_busy(restarting, repo_path),
    )
    if aborted:
        return aborted
    if published:
        update_progress.notify_changed()
    return ""


async def serve_host_service(root: pathlib.Path, boot: Any, *, startup_owner_command: Any = None) -> None:
    """Start the shared extension loop, then the companions' Host Service on the ASGI loop.

    Supervised tasks and async subscribers use the extension loop. The Host Service
    task, server and bound socket stay on this loop and land on ``boot`` for teardown.
    ``startup_owner_command``: what a phone's Panic reaches before the chat opens.
    """
    from ouroboros.event_bus import init_global_event_bus
    from ouroboros.extension_companion import init_global_supervisor
    from ouroboros.gateway.host_service import DEFAULT_HOST_SERVICE_HOST, create_host_service_app, host_service_port

    init_global_event_bus().start_loop()
    init_global_supervisor(root)
    host_service_app = create_host_service_app(root, managed_queue=True)
    host_service_app.state.startup_owner_command = startup_owner_command
    host_port = host_service_port()
    # Bind before starting the asyncio task: uvicorn's bind-error SystemExit otherwise escapes
    # run_forever and kills the main server. Keep that socket, removing the former
    # probe-close/rebind race as well.
    host_socket = boot.host_service_listener.enter_context(bound_service_socket(
        root, "host_service", DEFAULT_HOST_SERVICE_HOST, host_port))
    config = uvicorn.Config(host_service_app, host=DEFAULT_HOST_SERVICE_HOST, port=host_port,
                            log_level="warning", log_config=None)  # uvicorn loggers propagate to the root handlers
    boot.host_service_server = _embedded_uvicorn_server(config)
    boot.host_service_task = asyncio.create_task(boot.host_service_server.serve(sockets=[host_socket]), name="host-service-api")
    boot.host_service_task.add_done_callback(lambda _task: boot.host_service_listener.close())
    log.info("Host Service API listening on %s:%d", DEFAULT_HOST_SERVICE_HOST, host_port)


async def serve_peer_door(root: pathlib.Path, boot: Any, *, supervisor_ready_event: Any = None,
                          repo_dir: Any = None) -> None:
    """Start the dedicated peer letters door on the ASGI loop, and arm its TLS door (failure logs and leaves main
    server up)."""
    from ouroboros.peer_door import arm_tls_door
    from ouroboros.peer_door import serve_peer_door as _serve_peer_door

    await _serve_peer_door(root, boot, supervisor_ready_event=supervisor_ready_event, repo_dir=repo_dir)
    await arm_tls_door(root, boot, supervisor_ready_event=supervisor_ready_event, repo_dir=repo_dir)


async def stop_embedded_services(boot: Any) -> None:
    """Shut down SSH channel holders, embedded ASGI listeners (Host Service and peer letters door) and sockets."""
    from contextlib import suppress

    from ouroboros import peer_door

    boot.peer_door_stopping = True  # the door's own done-callback must not stop SSH a second time
    alive, stopped = None, False  # a raising or interrupted stop confirms nothing
    try:
        with suppress(Exception):
            from ouroboros.peer_ssh_manager import stop_all_for_shutdown

            alive = await asyncio.to_thread(stop_all_for_shutdown, 3.0)
        try:
            await _stop_embedded_server(boot, "peer_door")
            stopped = True
        except Exception as exc:  # noqa: BLE001 - the Host Service and the rest of shutdown still stop
            # Text only: a record that kept the traceback would keep the stopped door's session alive with it.
            log.warning("the peer letters door failed while stopping: %s", f"{type(exc).__name__}: {exc}")
    finally:  # a Windows door (a loopback TCP port) is settled however the wait ended: held while ssh.exe may live
        try:
            await peer_door.stop_tls_door(boot, alive)  # its socket leaves the door folder before the plain one
        finally:
            listener = getattr(boot, "peer_door_listener", None)
            if listener is not None and (stopped or peer_door.IS_WINDOWS):
                with suppress(Exception):
                    peer_door.settle_door_listener(listener, alive)
    await _stop_embedded_server(boot, "host_service")
    if (listener := getattr(boot, "host_service_listener", None)) is not None:
        with suppress(Exception):
            listener.close()


async def _stop_embedded_server(boot: Any, prefix: str) -> None:
    from contextlib import suppress

    if (server := getattr(boot, f"{prefix}_server", None)) is not None:
        with suppress(Exception):
            server.should_exit = True
    if (task := getattr(boot, f"{prefix}_task", None)) is not None:
        with suppress(asyncio.CancelledError, asyncio.TimeoutError):
            await asyncio.wait_for(task, timeout=5)
        if not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError, asyncio.TimeoutError):
                await asyncio.wait_for(task, timeout=2)


def stop_extension_loop(timeout: float = 5.0) -> None:
    """Cancel the extension loop so a skill ``finally`` still runs on shutdown."""
    try:
        from ouroboros.event_bus import get_global_event_bus

        get_global_event_bus().stop_loop(timeout)
    except Exception:
        log.debug("extension loop did not stop", exc_info=True)


def on_loop(loop: asyncio.AbstractEventLoop, coroutine) -> Any:
    """Run a loop-bound step from the coordinator's thread and wait for its outcome."""
    return asyncio.run_coroutine_threadsafe(coroutine, loop).result()


def reconcile_review_jobs(root: pathlib.Path) -> None:
    from ouroboros.skill_review_runner import reconcile_stale_review_jobs

    reconcile_stale_review_jobs(root)


def mcp_startup() -> None:
    from ouroboros.mcp_client import get_manager, configuration_changed

    get_manager().become_lister()
    # Read the saved document when the step runs, never the early boot snapshot,
    # and without waiting for a Save: one that changes MCP applies its own event.
    configuration_changed(reason="startup")


def hold_interrupted_reset(root: pathlib.Path, document: BootDocument) -> bool:
    """Report the recoverable boot failure before admitting a single writer of the old profile. The boot's own
    custody retries still run (``_retry_previous_stops``): the repeated Reset proves the previous work stopped
    from those records, and nothing else of that profile starts."""
    from supervisor.state_initialization import reset_status

    if reset_status(root)["status"] != "interrupted":
        return False
    return hold_boot(root, document, "reset", HELD_WORDS["reset"])


def hold_boot(root: pathlib.Path, document: BootDocument, step: str, reason: str) -> bool:
    """A start that opens no store and begins nothing, until a restart: its failed ``step`` says why, the pages stay,
    and only the stops the generation before it still owes are retried."""
    document.step_ended(step, error=reason)
    document.fail(reason)
    threading.Thread(target=_retry_previous_stops, args=(root,), name=f"{step}-hold-custody", daemon=True).start()
    return True


def _retry_previous_stops(root: pathlib.Path) -> None:
    """What every start does first for the generation before it, kept while the profile is held: retry its
    stamped stops, then end the task and session processes its ledger still names, by measured identity
    (``reap_orphaned_processes``). Installation daemons stay, and no task is running to own anything."""
    try:
        from ouroboros.claudexor_daemon import CUSTODY_PURPOSE
        from ouroboros.owned_shutdown import finish_unconfirmed_stops
        from ouroboros.process_custody import reap_orphaned_processes

        finish_unconfirmed_stops(root)
        reap_orphaned_processes(root, running_task_ids=set(), retained_purposes={CUSTODY_PURPOSE})
    except Exception:
        log.warning("The held boot could not retry the previous generation's stops", exc_info=True)


def wait_init_outcome(done: Any, stopping: Callable[[], bool]) -> bool:
    """A stopped initializer need not set ``done`` and owns no boot decision."""
    while not stopping():
        if done.wait(0.5):
            return not stopping()
    return False


def wait_store_published(root: pathlib.Path, stop: threading.Event, document: BootDocument = BOOT) -> None:
    """The import's outcome: a boot whose store did not publish cannot become ready."""
    outcome = store_switch.wait_ready(root, timeout=0.5)
    while outcome.get("status") == "importing" and not stop.is_set():
        outcome = store_switch.wait_ready(root, timeout=0.5)
    if outcome.get("status") not in ("published", "not_started", "importing"):
        document.fail(f"current-facts store not published: {outcome.get('error') or outcome.get('status')}")
        raise RuntimeError(f"store not published: {outcome.get('status')}")


def wait_supervisor_outcome(ready: threading.Event, error: Callable[[], Optional[str]], stop: threading.Event,
                            document: BootDocument = BOOT) -> None:
    """The generation is ready once the supervisor (or the providerless recovery) is; its failure
    is this step's failure. The lifespan names the step ``supervisor_outcome``: ``supervisor`` is the
    generation's own step with its startup sub-steps, which this observation never overwrites."""
    while not (ready.wait(0.5) or error() or stop.is_set() or document.phase() == "failed"):
        pass
    if error():
        raise RuntimeError(error())


def colab_boot_source(server_file: str, configured: pathlib.Path, capture: Callable[..., str]) -> tuple[pathlib.Path, str]:
    """The entry witness, imported server, configured checkout and post-import HEAD must agree.

    ``capture`` owns this generation's source baseline; on Colab it publishes only that agreed SHA (else unknown),
    so Updates never shows a later checkout as running. Other checkouts keep their plain baseline."""
    from ouroboros import _SERVER_ENTRY_SOURCE, _git_head
    from supervisor.git_ops_updates import colab_checkout_kind

    repo, served = pathlib.Path(server_file).resolve().parent, [""]

    def confirm(after: str) -> str:
        after = after or _git_head(configured / ".git")  # a ref store the file reader cannot read (reftable)
        served[0] = after if repo == configured.resolve() and _SERVER_ENTRY_SOURCE == (str(repo), after) else ""
        return served[0]

    capture(configured, confirm=confirm if colab_checkout_kind(configured) else None)
    return repo, served[0]


def colab_update_bootstrap(ready: threading.Event, done: threading.Event, error: Callable[[], Optional[str]],
                           stop: threading.Event, bootstrap_ok: Callable[[], Optional[bool]], repo: pathlib.Path,
                           data: pathlib.Path, branches: Callable[[], tuple[str, str]], *, smoke: bool = True,
                           halted: Callable[[], bool] = lambda: False) -> Optional[bool]:
    """Store failure or interruption leaves Update alone; a completed supervisor failure spends a boot attempt.
    Without a provider, Update can use the checkout smoke after the boot steps finish (``smoke``); adoption cannot.
    A supervisor that onboarding starts meanwhile clears ``done``: its own outcome decides, over the smoke. The smoke
    runs once; one that could not run leaves Update alone unless that supervisor's outcome decides."""
    smoked: Optional[bool] = None
    tried = False
    while True:
        while (phase := BOOT.phase(supervisor_done=done.is_set())) not in ("ready", "failed"):
            if stop.wait(0.1) or halted():
                return None
        if stop.is_set() or halted() or phase == "failed":
            return None
        ok = bootstrap_ok()
        if ok is False or error():
            return False
        if not ready.is_set():
            return None
        if ok is not None or tried or not smoke:
            return bool(ok) if ok is not None else (smoked if smoke else False)
        from supervisor import git_ops

        tried = True
        try:
            git_ops.init(repo, data, "", *branches())
            smoked = bool(git_ops.import_test()["ok"])
        except Exception:
            log.warning("Colab bootstrap could not smoke the providerless checkout", exc_info=True)


def begin_settings_tier_boot(root: pathlib.Path, body_stop: threading.Event) -> None:
    """Sample the update marker once, before boot or Settings writes any settings bytes."""
    from ouroboros.server_process import server_source_baseline
    from ouroboros.settings_tier_boot import begin, read_marker

    status, transaction = read_marker()
    begin(root, body_stop, status, transaction, server_source_baseline())


def finalize_boot_update(server, finalize, *, colab, body_stop, stopping) -> Optional[tuple]:
    """Use only this lifespan's init outcome and store handoff. Colab also requires its entry source witness;
    providerless smoke can qualify Update, never adoption. Missing evidence spends no update attempt."""
    from functools import partial
    from ouroboros.gateway.update_progress import check_return_source, finalizer_finished, observe_boot

    if colab:
        source = server._COLAB_BOOT_SOURCE
        ready = colab_update_bootstrap(server._supervisor_ready, server._supervisor_init_done, lambda: server._supervisor_error,
                                      server._supervisor_stop, lambda: server._bootstrap_ok, server.REPO_DIR, server.DATA_DIR,
                                      server._runtime_branch_defaults, smoke=bool(source[1]), halted=stopping)
        if ready is not None:
            ready = ready and bool(source[1])
        bootstrap_ok = ready is True
        finalize = partial(finalize, boot_source=source)
        adopted = (server._supervisor_ready.is_set() and server._supervisor_init_done.is_set()
                   and not server._supervisor_error and server._bootstrap_ok is True)
    else:
        ready = (server._wait_for_supervisor_update_finalize() if body_stop is None else
                 server._wait_for_supervisor_update_finalize(stopping=lambda: stopping() or BOOT.phase() == "failed"))
        bootstrap_ok = server._bootstrap_ok is True
        adopted = bool(ready and bootstrap_ok)
    if ready and adopted:  # only this lifespan's whole start can confirm the update to its returned sleeps
        finalize = partial(finalize, check_return_source=check_return_source)
    if stopping():
        return None
    if ready is None:
        finalizer_finished(body_stop, unobserved=stopping)
        return None
    handoff = None

    def finish(*, supervisor_ready):
        nonlocal handoff
        if body_stop is None:
            with store_switch.capture_history_handoff() as handoff:
                return finalize(supervisor_ready=supervisor_ready)
        result, handoff = _finish_assisted_or_smoke(server, finalize, supervisor_ready, body_stop, stopping)
        return result

    result = observe_boot(finish, ready=ready, bootstrap_ok=bootstrap_ok, body_stop=body_stop, halted=stopping)
    if not stopping():
        from ouroboros.settings_tier_boot import confirm

        confirm(body_stop, result or {})
    return None if stopping() else (result, handoff, ready, bootstrap_ok, adopted)


def _finish_assisted_or_smoke(server, finalize, ready, body_stop, stopping):
    """Only an assisted resolver's wait outlives the first pass. Never park holding the lock or handoff."""
    from ouroboros.gateway.update_progress import clear_assisted_wait, defer_boot
    from supervisor.queue_snapshot import saved_queue_ready
    from supervisor.update_recovery import (
        ASSISTED_AWAITS_DISPATCH, AssistedBoot, assisted_boot, deferred_resolver_changed, startup_provider_configured,
    )

    provider = None

    def dispatch_ready():
        nonlocal provider
        provider = None
        runner = server._supervisor_thread
        if (runner is not None and server._bootstrap_ok is not None and server._supervisor_ready.is_set()
                and saved_queue_ready(publisher=runner)):
            provider = startup_provider_configured()
        return provider is True

    boot = AssistedBoot(body_stop, stopping, dispatch_ready)
    token = assisted_boot.set(boot)
    try:
        while not stopping():
            with store_switch.capture_history_handoff() as handoff:
                result = finalize(supervisor_ready=ready)
            if result.get("reason") != ASSISTED_AWAITS_DISPATCH or boot.expected is None:
                return result, handoff
            # This is the existing detached finalizer, not the boot coordinator or assignment loop.
            # Between lock acquisitions, Stop and replacement of the exact transaction can still win.
            while not stopping():
                dispatch = boot.dispatch_status(boot.needs_slot)
                if deferred_resolver_changed(boot) or dispatch != "waiting":
                    clear_assisted_wait(body_stop)
                    ready = dispatch == "ready"
                    break
                configured = startup_provider_configured() if provider is None else provider
                kind = "assisted_provider" if configured is False else "assisted_dispatch"
                defer_boot(stopping, assisted_wait=(kind, boot.expected), body_stop=body_stop)
                if body_stop.wait(1):
                    return {}, None
        return {}, None
    finally:
        boot.clear_quiz_wait()
        assisted_boot.reset(token)


def publish_boot_stash_notice(result: dict, *, stopping=lambda: False) -> bool:
    """A conflicted restore keeps the stash; tell the owner its exact recovery command. Return whether a rollback's
    restart follows (its marker is still there): this one reading decides the exit too. Before that restart a connector
    saves the rollback notice for the next process, waiting on no network. When it carries a command, a subscriber
    without that ability gets only the phrase, even without a restart. Other notices go out whole, a finished
    update's command included. The app's own row is a separate write, which can fail. A reading that fails sends
    the notice at once and is raised after it, as before."""
    from supervisor.update_merge import active_update_tx

    try:
        restarts, unreadable = result.get("rolled_back") is True and bool(active_update_tx()), None
    except Exception as exc:
        restarts, unreadable = False, exc
    if result.get("stash_note") and not stopping():
        try:
            from ouroboros.event_bus import saving_for_restart
            from ouroboros.host_notice import phrase_only
            from supervisor.message_bus import send_with_budget
            from supervisor.state import load_state
            from supervisor.update_merge import boot_outcome_notice

            owner_chat = int((load_state() or {}).get("owner_chat_id") or 0)
            if owner_chat and not stopping():
                notice = boot_outcome_notice(result)
                said = notice["progress_meta"]["notice"]
                rollback = said.get("code") == "managed_update_rolled_back"
                with saving_for_restart(keep=restarts and rollback,
                                        legacy_view=phrase_only if rollback and said.get("instruction") else None) as saves:
                    send_with_budget(owner_chat, **notice, role="system", system_type="managed_update_notice")
                _wait_restart_saves(saves, stopping)
        except Exception:
            log.debug("stash note owner notification failed", exc_info=True)
    if unreadable is not None:
        raise unreadable
    return restarts


def _wait_restart_saves(saves: list, stopping: Callable[[], bool], timeout: float = RESTART_NOTICE_SAVE_WAIT_SEC) -> None:
    """Wait briefly for connector-local saves, yielding to Stop or Panic; app history is written separately."""
    deadline = time.monotonic() + timeout
    while saves and not stopping() and time.monotonic() < deadline:
        if not wait(saves, timeout=RESTART_NOTICE_SAVE_POLL_SEC).not_done:
            break
    for save in saves:
        saved = save.result() if save.done() and not save.cancelled() and save.exception() is None else False
        if saved:
            log.info("The rollback's recovery notice is saved for the next start to send.")
        elif saved is not None:
            log.warning("The rollback's recovery notice was not confirmed as saved for the next start.")


def publish_boot_update_status(update_status: dict, broadcast_ws_sync: Callable[[dict], Any], *, stopping) -> None:
    """Record a successful check before invalidating the panel, even when no feed could be checked."""
    if stopping():
        return
    if update_status.get("check_ok") is True:
        try:
            from ouroboros.update_letter import refresh_after_check, runtime_status

            refresh_after_check(runtime_status(update_status))
        except Exception:
            log.debug("boot update letter refresh failed", exc_info=True)
    if not stopping():
        broadcast_ws_sync({"type": "update_status_ready", "available": bool(update_status.get("available")),
                           "check_ok": update_status.get("check_ok")})


def run_boot_update_check(fetch: bool, broadcast_ws_sync: Callable[[dict], Any], *, result: dict | None = None,
                          on_verified: Callable[[], Any] | None = None, stopping=lambda: False) -> None:
    """Publish this boot's feed check only while its lifespan serves; endorse recovery only after checkout proof."""
    from ouroboros.git_observation import local_git_objects
    from supervisor import git_ops
    from supervisor.git_ops_updates import boot_checkout_refusal, fetching_update_check, record_boot_checkout_refusal

    if stopping():
        return
    result = result or {}
    reason = result.get("reason")
    if reason in {"unknown_assisted_state", "colab_boot_source_mismatch", "foreign_colab_checkout", "managed update lock unavailable"}:
        status = {"check_ok": None if reason == "unknown_assisted_state" else False}
    elif packaged_body(git_ops.current_repo_dir()):  # its installer updates it: nothing to check or to warn about
        status = {"check_ok": None}
    else:
        repo = git_ops.current_repo_dir()
        refusal = (result.get("msg") or "Git checkout could not be verified") if reason == "git_checkout_unverified" else boot_checkout_refusal(repo)
        if stopping():
            return
        if not refusal:
            if on_verified is not None:
                on_verified()
            with (fetching_update_check() if fetch else local_git_objects()):
                if not stopping():
                    publish_boot_update_status(git_ops.compute_managed_update_status(fetch=fetch), broadcast_ws_sync, stopping=stopping)
            return
        record_boot_checkout_refusal(repo, refusal)
        log.warning("Boot update check skipped: %s", refusal)
        status = {"check_ok": False}
    publish_boot_update_status(status, broadcast_ws_sync, stopping=stopping)


_head_start: Optional[Future] = None  # the latest provider-ready lifespan's (prepare_event_queue); a done one is inert


def prepare_event_queue(root: pathlib.Path, stop_requested: Callable[[], bool],
                        document: BootDocument = BOOT) -> Future:
    """Start the process-lifetime event bus on its own thread while the extensions load: a head
    start, never workers or recovery, which still wait for the registered subscribers.

    The supervisor waits for it to end (``wait_event_queue``), then makes its ordinary
    ``get_event_q`` call: that returns this queue, or after a failure (this step's, in the boot
    document) ends the attempt's never-published manager and creates anew, as without the head
    start. Stop/Panic is rechecked under the queue's lock, and fences the manager's start."""
    global _head_start
    future = _head_start = Future()

    def prepare():
        try:
            outcome = store_switch.wait_ready(root, timeout=0.1)
            while outcome.get("status") == "importing" and not stop_requested():
                outcome = store_switch.wait_ready(root, timeout=0.1)
            if stop_requested():
                future.cancel()
                return
            if outcome.get("status") not in ("published", "not_started"):
                raise RuntimeError(f"store not published: {outcome.get('status')}")
            from supervisor.workers import get_event_q

            with document.step("startup:event_queue"):
                queue = get_event_q(drive_root=root, stop_requested=stop_requested)
            future.set_result(queue)
        except BaseException as exc:
            log.warning("The event bus head start failed; unless the boot stops, the supervisor creates the bus itself",
                        exc_info=True)
            future.set_exception(exc)

    try:
        threading.Thread(target=prepare, daemon=True, name="boot-event-queue").start()
    except BaseException as exc:
        future.set_exception(exc)
    return future


def wait_event_queue(stop_requested: Callable[[], bool]) -> bool:
    """Wait until the head start ended, never past a Stop; False once stopping. Its outcome is not
    re-raised: the caller's own ``get_event_q`` call owns creation, as without a head start."""
    while _head_start is not None and not _head_start.done() and not stop_requested():
        wait([_head_start], timeout=0.1)
    return not stop_requested()


def stopped_before_init(watchdog_stop: threading.Event, document: BootDocument = BOOT) -> None:
    """Every exit of a generation stopped before its supervisor initialised: its watchdog ends, its step says so."""
    watchdog_stop.set()
    document.step_ended("supervisor", error="stopped before init")


def restore_delegated_work(root, pending, waiting: "SavedQueueWait", stopping: Callable[[], bool]) -> None:
    """The queue was applied already. A late receipt read waits in this step under the boot's one wait, named as the
    restart records' and still holding the stops this boot owes; they end with this step (#5136)."""
    from ouroboros.delegate_recovery import pre_adopt_planned_handoffs

    waiting.enter("startup:delegate_pre_adopt")
    try:
        while not stopping():
            try:
                pre_adopt_planned_handoffs(root, list(pending))
                return
            except OSError as exc:
                if not waiting("restart_record", f"{type(exc).__name__}: {exc}"):
                    return
            except Exception:
                log.warning("Planned delegate pre-adoption failed", exc_info=True)
                return
    finally:
        waiting.release()


class SavedQueueWait:
    """The boot's patience with a saved task queue its restore cannot decide yet (#5136), passed as
    ``restore_pending_from_snapshot(waiting=...)`` and asked before each new look. It sleeps 50 ms doubling to 15 s, in
    slices that end at a stop (False) and keep the loop's liveness. A wait that outlasts 1.5 s, or then changes its
    cause, is named on the start status (the step's ``wait``: closed codes alone, its cause and the owner's step, as
    /health is no place for a path or an OS error; the detail goes to the log); a cause only the owner ends is also one
    System row in Main per cause and step, its strict append retried on each look until stored. ``read`` and
    ``set_aside`` clear the status, ``read`` closing in Main what this boot stored there. ``set_aside`` requires the
    warning naming the verified copy in history before replacement; its gap stays for the prune. ``restart_record`` is
    the restart's receipt the restore spends or a later step reads (``enter``). The first named wait also starts the
    stops this boot owes that need no queue (``_held_boot_stops``), held until ``release`` or a stop."""

    PHASE, FIRST_SEC, CAP_SEC, QUIET_SEC = "startup:queue_restore", 0.05, 15.0, 1.5

    def __init__(self, liveness: list, stopping: Callable[[], bool], document: BootDocument = BOOT, *,
                 drive_root, body_stop: threading.Event | None = None) -> None:
        self._liveness, self._stopping, self._document = liveness, stopping, document
        self._root, self._shown, self._notice, self._holding = drive_root, set(), {}, True
        self._loss_delivery, self._stops, self._update_deferred = None, None, False
        self._body_stop = body_stop
        self.set_aside = ""
        self.enter(self.PHASE)

    def enter(self, phase: str) -> None:
        """A later step's wait: named afresh on its own step, under the stops already held."""
        self._phase, self._started, self._pause = phase, time.monotonic(), self.FIRST_SEC
        self._named = self._step = ""

    def release(self) -> None:
        """The restore and the steps reading its receipts ended: the held stops yield to the boot's own sweep."""
        self._holding = False

    def __call__(self, code: str, detail: str) -> bool:
        if self._stopping():
            return False
        if code in {"read", "set_aside"}:
            if code == "set_aside" and self.set_aside != detail:
                from ouroboros.utils import utc_now_iso

                if self._loss_delivery is None or self._loss_delivery[0] != detail:
                    self._loss_delivery = (detail, utc_now_iso())
                if not _saved_queue_notice(WEB_UI_CHAT_ID, code, detail, ts=self._loss_delivery[1]):
                    return False
                self.set_aside = detail
            elif code == "read":
                if self._shown or self.set_aside:  # a row or the loss warning this boot left in Main
                    _saved_queue_notice(WEB_UI_CHAT_ID, code, detail)
                self.set_aside = ""
            self._named = ""  # a later wait is named afresh, its rows already in Main not again
            self._document.step_waiting(self._phase, None)
            return not self._stopping()
        if self._named or time.monotonic() - self._started >= self.QUIET_SEC:
            if not self._update_deferred:
                self._update_deferred = _defer_update_for_saved_queue(self._stopping, body_stop=self._body_stop)
            step = _owner_step(code, self._step if code == self._named else "") if code in _SAVED_QUEUE_WORDS else ""
            if (code, step) != (self._named, self._step):  # its cause, or the step it asks of the owner, changed
                if code != self._named:
                    log.warning("The start waits (%s): %s", code, detail)
                self._named, self._step = code, step
                self._document.step_waiting(self._phase, {"code": code, **({"step": step} if step else {})})
                if self._stops is None:
                    self._stops = start_held_boot_stops(self._root, lambda: self._holding and not self._stopping())
        said = (code, self._step)
        if code == self._named and code in _SAVED_QUEUE_WORDS and said not in self._shown:
            from ouroboros.utils import utc_now_iso

            if said not in self._notice:  # the same addressed row even if a later read adds different diagnostics
                self._notice[said] = detail, utc_now_iso()
            original_detail, ts = self._notice[said]
            if _saved_queue_notice(WEB_UI_CHAT_ID, code, original_detail, ts=ts, step=self._step or None):
                self._shown.add(said)
        from ouroboros.server_liveness import loop_phase_facts

        until = time.monotonic() + self._pause
        while not self._stopping() and (left := until - time.monotonic()) > 0:
            self._liveness[1], self._liveness[0] = loop_phase_facts(self._liveness, self._phase), time.monotonic()
            time.sleep(min(left, 0.1))
        self._pause = min(self._pause * 2, self.CAP_SEC)
        return not self._stopping()


def _defer_update_for_saved_queue(stopping: Callable[[], bool], *, body_stop: threading.Event | None = None) -> bool:
    """True once this boot's landed Update is identified (even if its finalizer already settled)."""
    from ouroboros.gateway.update_progress import defer_boot
    from ouroboros.server_process import server_source_baseline
    from supervisor.update_merge import read_update_tx_strict

    try:
        status, tx = read_update_tx_strict()
        attempt, landed = tx.get("attempt_id"), tx.get("merge_commit")
        if (status == "valid" and tx.get("phase") == "pending_boot_smoke" and attempt and landed
                and server_source_baseline() == landed and not stopping()):
            defer_boot(stopping, queue_tx=(attempt, landed), body_stop=body_stop)
            return True
    except Exception:
        log.debug("Saved queue wait could not identify a boot update", exc_info=True)
    return False


def _owner_step(code: str, held: str = "") -> str:
    """The owner's step for ``code``, asked at each look. A newer queue under a pending update cannot take Update: its
    door refuses while the transaction is active, and only this boot's restore would finish that transaction; a
    program another owner replaces names that owner's way, as the engine floor does. A failed read
    keeps ``held``, the step already said (#5136)."""
    from ouroboros.deployment_policy import newer_version_step
    from supervisor.update_merge import active_update_tx

    step = _SAVED_QUEUE_WORDS[code][1]
    if step != "update_ouroboros":
        return step
    try:
        if active_update_tx():
            return "restore_saved_queue"
        return newer_version_step()
    except Exception:
        return held or step


def start_held_boot_stops(root, holding: Callable[[], bool]) -> threading.Thread:
    thread = threading.Thread(target=_held_boot_stops, daemon=True, name="saved-queue-held-stops", args=(root, holding))
    try:
        thread.start()
    except Exception:
        log.warning("Could not start the saved queue's stop requests; custody is retained", exc_info=True)
    return thread


def _held_boot_stops(root, holding: Callable[[], bool]) -> None:
    """Retry existing obligations without deciding any queue owner. Only previous-generation processes are reaped.
    A positive Panic input can record controls and owed stops, never its receipt. Owed run/start delivery attaches
    only while the hold stands; model cancels stay one best-effort batch, never a settlement or a retry policy."""
    if not holding():
        return
    try:
        from ouroboros.claudexor_daemon import CUSTODY_PURPOSE
        from ouroboros.process_custody import reap_orphaned_processes

        reap_orphaned_processes(root, running_task_ids=None, retained_purposes={CUSTODY_PURPOSE})
    except Exception:
        log.warning("While the saved queue waits, the previous generation's processes were not stopped", exc_info=True)
    from ouroboros import remote_stops
    from ouroboros.installation_stop import door_input

    from ouroboros.server_control import PANIC_CONTROL_KEYS, _panic_controls
    from supervisor.state import update_state_for

    seen, delivered, pause = None, set(), 60.0
    controls = intent = model_attempted = False
    while holding():
        held = door_input(root)
        if held and held != seen:
            seen, controls, intent, model_attempted = held, True, True, False
        if held and controls and holding():
            try:
                update_state_for(root, _panic_controls, confirm=PANIC_CONTROL_KEYS, lock_timeout_sec=0.5)
                controls = False
            except Exception:
                log.warning("Panic's controls could not be confirmed during queue restore", exc_info=True)
        if held and intent and holding():
            try:
                if remote_stops.remote_configured(root):
                    remote_stops.record_owed_stops(root)
                intent = False
            except Exception:
                log.warning("Panic's remote stops are not all recorded yet", exc_info=True)
        try:
            left = remote_stops.deliver_owed_stops(root, delivered, active=holding) if holding() else 0
        except Exception:
            left = 1  # unavailable is not none
            log.warning("While the saved queue waits, owed remote stops were not all read or sent", exc_info=True)
        if held and not model_attempted and holding():
            model_attempted = True
            try:
                remote_stops.cancel_open_model_operations(root, panic_identity=held, active=holding)
            except Exception:
                log.warning("Remote model cancel could not be requested during queue restore", exc_info=True)
        if not left and held is not None and not (held and (controls or intent)):
            return
        until, pause = time.monotonic() + pause, min(pause * 2, 900.0)
        while holding() and time.monotonic() < until:
            time.sleep(1.0)


def _saved_queue_notice(chat_id: int, code: str, detail: str, *, ts: str | None = None,
                        step: str | None = None) -> bool:
    """A System row in Main itself, never the transport id the owner first wrote from: that id can also be a Project's,
    whose rows Main does not show (#5136). With a stable timestamp its strict append is idempotent."""
    from ouroboros.host_notice import fields
    from supervisor.message_bus import MessageTransportError, send_with_budget

    text, step = _SAVED_QUEUE_WORDS[code][0], _SAVED_QUEUE_WORDS[code][1] if step is None else step
    try:
        send_with_budget(chat_id, text, role="system", system_type="startup_notice", require_write=ts is not None,
                         ts=ts, progress_meta=fields(f"saved_queue_{code}", step=step, details=detail))
        return True
    except MessageTransportError:
        log.warning("Saved task queue notice (%s) had no live delivery", code, exc_info=True)
        return ts is not None  # transport follows the strict history append; do not send a second row
    except Exception:
        log.debug("Saved task queue notice (%s) was not saved", code, exc_info=True)
        return False
