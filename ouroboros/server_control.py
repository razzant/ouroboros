"""Process-control helpers for the self-editable server entrypoint."""

from __future__ import annotations

import contextlib
import os
import json
import pathlib
import sys
import threading
import time
from typing import Any

from ouroboros.platform_layer import IS_WINDOWS

# The successor this generation spawned, published before custody I/O so Panic can stop it.
_restart_successors: list = []
_restart_stop_requested = False
# Panic's installation input, published once per data folder when Panic is accepted (#5015).
PANIC_INPUT_BOUND_SEC = 2.0  # the hard exit's wait for the name to hold it: the old final write's bound
PANIC_ACK_BOUND_SEC = 1.5  # an acknowledgement's wait for it to be flushed: inside the clients' own 2-second waits
PANIC_UNCONFIRMED = "Panic is stopping Ouroboros, but its saved stop was not confirmed. Check Ouroboros on the host computer."
_PANIC_INPUTS: dict = {}
_PANIC_INPUTS_LOCK = threading.Lock()


class _PanicInput:
    """``placed`` once the name holds the input (what the next start reads); ``done`` once its write ended, and
    ``written`` when it was also flushed with its folder (what an acknowledgement waits for)."""

    def __init__(self) -> None:
        self.placed = threading.Event()
        self.done = threading.Event()
        self.settled = threading.Event()  # placed, or done without it: the hard exit's wake-up
        self.written = False
        self._waiters: list = []

    def place(self) -> None:
        self.placed.set()
        self.settled.set()

    def finish(self, written: bool) -> None:
        with _PANIC_INPUTS_LOCK:
            self.written = written
            self.done.set()
            waiters, self._waiters = self._waiters, []
        self.settled.set()
        for waiter in waiters:
            with contextlib.suppress(Exception):
                waiter()

    def notify(self, waiter) -> None:
        with _PANIC_INPUTS_LOCK:
            if not self.done.is_set():
                self._waiters.append(waiter)
                return
        with contextlib.suppress(Exception):
            waiter()


def _panic_input_key(data_dir=None) -> str:
    if data_dir is None:
        from ouroboros.config import resolve_data_dir
        data_dir = resolve_data_dir()
    return os.path.abspath(os.fspath(data_dir))


def publish_panic_input(data_dir=None, *, again: bool = False) -> None:
    """Start writing Panic's installation input once per data folder (default: this process's), on its own
    thread. No stop, exit or acknowledgement waits here; a thread that cannot start leaves it unconfirmed.
    ``again``: the hard exit's one more write, in place of a publication that ended without placing it."""
    if data_dir is None:
        from ouroboros.config import resolve_data_dir
        data_dir = resolve_data_dir()
    data_dir = pathlib.Path(data_dir)
    key = _panic_input_key(data_dir)
    with _PANIC_INPUTS_LOCK:
        prior = _PANIC_INPUTS.get(key)
        if prior is not None and not (again and prior.done.is_set() and not prior.placed.is_set()):
            return
        publication = _PANIC_INPUTS[key] = _PanicInput()

    def run() -> None:
        try:
            _write_panic_flag(data_dir)
        except Exception:
            publication.finish(False)
        else:
            publication.place()  # a write that returned holds the name
            publication.finish(True)

    try:
        threading.Thread(target=run, name="panic-input", daemon=True).start()
    except Exception:
        publication.finish(False)


def panic_input_written(timeout: float, data_dir=None) -> bool:
    """Whether this process's Panic input for ``data_dir`` was saved and flushed, waiting at most ``timeout``."""
    try:
        publication = _PANIC_INPUTS.get(_panic_input_key(data_dir))
    except Exception:
        return False
    return publication is not None and publication.done.wait(max(0.0, timeout)) and publication.written


async def panic_input_confirmed(timeout: float | None = None, data_dir=None) -> bool:
    """``panic_input_written`` on the caller's event loop, without an executor thread, for at most
    ``PANIC_ACK_BOUND_SEC`` by default. A timeout or a cancelled caller ends only this wait: never the
    write, never another client's wait."""
    import asyncio

    timeout = PANIC_ACK_BOUND_SEC if timeout is None else timeout
    try:
        publication = _PANIC_INPUTS.get(_panic_input_key(data_dir))
    except Exception:
        return False
    if publication is None:
        return False
    if not publication.done.is_set():
        loop = asyncio.get_running_loop()
        landed = loop.create_future()

        def wake() -> None:
            try:
                loop.call_soon_threadsafe(lambda: landed.done() or landed.set_result(None))
            except RuntimeError:
                pass  # this caller's loop has closed: nobody waits on it any more

        publication.notify(wake)
        try:
            await asyncio.wait_for(landed, max(0.0, timeout))
        except asyncio.TimeoutError:
            return False
    return publication.written


def external_owner_binding(state: dict) -> tuple[bool, Any, tuple[int, int]]:
    """Ordinary commands use this current state observation, never Panic's cached pair."""
    from supervisor.state import control_value

    user_known, owner = control_value(state, "owner_external_id")
    chat_known, chat = control_value(state, "owner_external_chat_id")
    try:
        pair = (int(owner or 0), int(chat or 0))
    except (TypeError, ValueError):
        pair = (0, 0)
    return user_known and chat_known, owner, pair


def restart_consumer_is_live(state: Any) -> bool:
    """Only the started restart coordinator may accept a Reset, never a bare callback."""
    is_alive = getattr(getattr(state, "restart_consumer", None), "is_alive", None)
    if not callable(is_alive):
        return False
    try:
        return bool(is_alive())
    except Exception:
        return False


def request_owner_restart(state: Any, *, require_consumer: bool = False) -> bool:
    """Schedule an owner-initiated restart (Reset, Rollback, or Apply Update).

    Unlike an agent restart through the supervisor, this re-reads the runtime mode
    from settings instead of re-pinning the inherited boot baseline. True means the
    callback was called, not that restart completed; Reset also needs a live coordinator.
    """
    if require_consumer and not restart_consumer_is_live(state):
        return False
    callback = getattr(state, "request_restart", None)
    if callable(callback):
        callback(owner=True)
        return True
    return False


def dispatch_accepted_restart(bridge, text: str, *, callback=None, **message) -> None:
    """Schedule accepted Restart after its transport captured the canonical receipt."""
    import logging
    import threading

    callback = callback or getattr(bridge, "startup_owner_command", None)
    if text.strip().lower() != "/restart" or not callable(callback):
        bridge.enqueue_local_message(text, **message)
        return
    from ouroboros.task_finalization import host_operation_reply_kwargs
    from supervisor.message_bus import send_with_budget

    def reply(body, status="", said=None):  # said: a host notice's fields (a cancelled restart's diagnostic)
        from ouroboros.host_notice import carried

        bridge.activate_update_transport(message)
        send_with_budget(message["chat_id"], body, role="system", system_type="command_reply",
                         **carried(host_operation_reply_kwargs(message.get("accepted_source_ref"), status,
                                                               str(message.get("client_message_id") or "")), said))

    identity = {key: message[key] for key in ("source", "user_id", "chat_id")}
    action = callback(text, **identity, reply=reply,
                      send_kwargs={key: value for key, value in message.items() if key not in identity})
    if action is None:
        bridge.enqueue_local_message(text, **message)
        return

    def execute():
        try:
            if not action():  # A changed/unknown owner uses ordinary authenticated intake.
                bridge.enqueue_local_message(text, **message)
        except Exception:
            logging.getLogger(__name__).exception("Accepted startup Restart failed; its canonical receipt remains retained")

    threading.Thread(target=execute, name="startup-owner-restart", daemon=True).start()


_EXTERNAL_OWNER_FREE = object()


class PanicIngress:
    """One bridge generation's emergency door, independent of ordinary intake.

    A positively observed external binding is immutable until owner Reset. Keep
    that pair through state outages; never derive one from an unknown/empty slot.
    A slot positively observed free has nobody to compare a sender with: a
    positive private sender's Panic stops, and nothing is bound or written on
    this path (the ordinary writer still binds the pair; this cell follows it).
    Reset closes this generation before disk work. Readers already holding its
    old cell cannot republish into the new, closed cell.
    """

    def __init__(self, stop=None):
        self._stop = stop
        self._owner = [True, None]

    def observe_owner(self, state: dict) -> None:
        from supervisor.state import control_value

        cell = self._owner
        if not cell[0] or type(cell[1]) is tuple or not isinstance(state, dict) or not state.get("initialization_id"):
            return
        user_known, user = control_value(state, "owner_external_id")
        chat_known, chat = control_value(state, "owner_external_chat_id")
        if user_known and chat_known and type(user) is int and type(chat) is int and user > 0 and chat > 0:
            cell[1] = (user, chat)
        elif user_known and chat_known and user is None and chat is None:
            cell[1] = _EXTERNAL_OWNER_FREE  # positively observed free: nobody to compare a sender with yet

    def invalidate_owner(self) -> None:
        self._owner = [False, None]

    def request(self, text: str, *, source="web", user_id=0, chat_id=0, evidence=None) -> bool:
        if self._stop is None or not str(text).strip().lower().startswith("/panic"):
            return False
        pair = self._owner[1]
        if source != "web":
            positive = type(user_id) is int and type(chat_id) is int and user_id > 0 and chat_id > 0
            if pair is None or not positive or (pair is not _EXTERNAL_OWNER_FREE and pair != (user_id, chat_id)):
                return False
        global _restart_stop_requested
        # Claim termination before the callback is scheduled: the restart
        # watcher must leave Panic time to persist its stop even if it runs first.
        _restart_stop_requested = True
        import threading

        # Do not wait for the supervisor, the chat ingress lock, a fresh state
        # read, or a shared executor slot. Existing emergency owners do the stop.
        try:
            threading.Thread(target=self._stop, name="panic-ingress", daemon=True).start()
            started = True
        except Exception:
            started = False
        # The saved input and the source evidence start beside the stop, never ahead of it (#5015).
        try:
            publish_panic_input()
        except Exception:
            import logging
            logging.getLogger(__name__).exception("Panic input publication unavailable")
        try:
            from ouroboros.config import resolve_data_dir
            from ouroboros.panic_source import record_source
            record_source(resolve_data_dir(), **(evidence or {
                "ingress": "chat_command" if source == "web" else "host_service",
                "owner_surface": "unknown", "skill_name": source.removeprefix("skill:") if source != "web" else None}))
        except Exception:
            import logging
            logging.getLogger(__name__).exception("Panic source recording unavailable")
        if not started:
            # Acceptance is irrevocable: the restart watcher already yields to us.
            self._stop()
        return True


def request_panic(bridge, text: str, *, startup_owner_command=None, evidence=None,
                  source="web", user_id=0, chat_id=0) -> bool:
    """Accept an emergency through its owner, never ordinary command admission.

    Only authenticated web ingress may use the startup callback. External
    senders need the bridge's positively bound owner pair even during startup,
    or a slot the door observed positively free (``PanicIngress``).
    """
    panic = getattr(bridge, "panic", None)
    identity = {"source": source, "user_id": user_id, "chat_id": chat_id}
    if panic is not None and panic.request(text, evidence=evidence, **identity):
        return True
    if source != "web" or not callable(startup_owner_command):
        return False
    action = startup_owner_command(text, send_kwargs={"broadcast": False})
    return action is not None and PanicIngress(action).request(text, evidence=evidence)


def restart_arguments(environ) -> tuple[str, ...]:
    """The restart transport's actual argument selection, also used by Reset."""
    try:
        saved = json.loads(environ.get("OUROBOROS_SERVER_REEXEC_ARGV_JSON", "") or "[]")
        if isinstance(saved, list) and saved and all(isinstance(item, str) and item for item in saved):
            return tuple(saved)
    except Exception:
        pass
    return tuple(sys.argv)


def restart_current_process(
    host: str,
    port: int,
    *,
    repo_dir: pathlib.Path,
    log: Any,
    owner_initiated: bool = False,
) -> None:
    """Hand this server over to its successor: exec on POSIX, supervised spawn on Windows.

    ``owner_initiated`` marks the restart the OWNER asked for (the chat Restart
    button, and the control endpoints that restart on the owner's behalf). Only
    that restart drops the inherited runtime-mode ratchet pin, so the child
    re-pins from ``load_settings()``; an agent- or supervisor-initiated restart
    keeps inheriting it exactly as before.
    """
    from ouroboros.node_runtime import without_selected_driver_node

    env = without_selected_driver_node(os.environ.copy())  # the successor selects Playwright's driver Node itself
    desired_host = str(host)
    try:
        from ouroboros.config import load_settings
        desired_host = (
            str(os.environ.get("OUROBOROS_SERVER_HOST") or "").strip()
            or str(load_settings().get("OUROBOROS_SERVER_HOST") or "").strip()
            or desired_host
        )
    except Exception:
        desired_host = str(host)
    # Keep real env/argv overrides, but do not turn a Settings-derived host into
    # an env pin: the next owner save must still apply on the following restart.
    env["OUROBOROS_SERVER_PORT"] = str(port)
    env.pop("OUROBOROS_MANAGED_BY_LAUNCHER", None)
    env.pop("OUROBOROS_MANAGED_REPO_DIR", None)
    if owner_initiated:
        # The ratchet pin is exported so a CHILD inherits the parent's baseline
        # and cannot widen its own scope. Carried across an owner restart it also
        # pinned the mode the owner just raised in Settings and pressed Restart to
        # apply: the replacement re-pinned the OLD baseline from this env and the
        # new mode never took effect, on this restart or any later one. Dropping
        # the key here makes the child re-pin from load_settings() — the file only
        # the owner can author. Agent/supervisor restarts keep inheriting it.
        from ouroboros.config import BOOT_RUNTIME_MODE_ENV_KEY

        env.pop(BOOT_RUNTIME_MODE_ENV_KEY, None)
    argv = [sys.executable, *restart_arguments(env)]
    handoff_context = contextlib.nullcontext((None, {}))
    if IS_WINDOWS:
        # Windows has no process-image replacement. Its C runtime emulates exec by
        # starting an UNQUOTED command line and exiting the caller, so a spaced or
        # empty argument (a Python under "Program Files") reaches the successor
        # broken. The supervised spawn below quotes argv and IS the transfer here.
        log.info("Starting the replacement direct server on %s:%d", desired_host, port)
        # A venv redirector's PID is not the server. Panic must own the server
        # even when this restart carries no planned continuation transaction.
        base = getattr(sys, "_base_executable", None) or sys.executable
        if base != sys.executable:
            argv[0], env["__PYVENV_LAUNCHER__"] = base, sys.executable
        # Parent exit observation also stops a cold-bootstrap descendant on Panic
        # when there are no prepared continuations to bind.
        handoff_context = _windows_restart_handoff(env, log)
    else:
        log.info("Re-executing direct server mode on %s:%d", desired_host, port)
        if _restart_stop_requested:
            return  # the watcher parks in exit_after_shutdown; Panic keeps its thread and writes
        finish_display_and_socket_lines()  # the exec ends this image as an exit would, each wait bounded
        if _restart_stop_requested:
            return  # a Panic accepted during those waits owns the exit as well
        try:
            os.execvpe(sys.executable, argv, env)
            return  # exec does not return; only a test double of it reaches this line
        except Exception:
            log.exception("Direct re-exec failed; attempting spawned restart fallback.")
    try:
        from ouroboros import delegate_recovery
        from ouroboros.config import DATA_DIR
        from ouroboros.process_custody import spawn_supervised

        # Hold publication across Popen and custody: an early child must read
        # the completed receipt, never consume its token before it is bound.
        with handoff_context as (parent, handoff), delegate_recovery.direct_restart_transaction(
            DATA_DIR, env.get(delegate_recovery.PLANNED_RESTART_TRANSACTION_ENV, ""),
        ) as transaction:
            proc = spawn_supervised(
                argv,
                drive_root=pathlib.Path(DATA_DIR),
                # daemon, NOT session: the replacement IS the next server
                # generation. Session scope would make startup reap itself.
                purpose="server_restart_fallback",
                scope="daemon",
                # Windows keeps CTRL+C; POSIX isolates custody failure cleanup
                # and the successor from the caller's terminal hangup.
                new_process_group=not IS_WINDOWS,
                on_spawn=_hold_restart_successor,
                cwd=str(repo_dir),
                env=env,
                **handoff,
            )
            # Windows proves only through the inherited parent; without it nothing is bound.
            if (transaction and transaction.get("supervisor_pid") == os.getpid()
                    and (parent is not None or not IS_WINDOWS)):
                try:
                    delegate_recovery.bind_restart_successor(DATA_DIR, transaction, proc)
                except Exception:
                    # A custodied successor stays available; it only cannot prove the continuation.
                    log.exception("Restart binding for successor %s failed: it is not stopped, "
                                  "but its saved work remains held", proc.pid)
        log.info("Spawned the replacement server process.")
    except Exception:
        log.exception("Spawned restart fallback failed; no successor was started.")
        raise


@contextlib.contextmanager
def _windows_restart_handoff(env: dict, log: Any):
    """Let a Windows successor observe this generation's exit (handoff 0/42, Panic 99).

    It inherits a handle to this process. The platform context owns the parent and stdio handles
    until Popen has inherited them, retaining absent streams as absent.
    """
    from ouroboros.delegate_recovery import PLANNED_RESTART_PARENT_ENV
    from ouroboros.platform_layer import inheritable_self_handle

    with contextlib.ExitStack() as resources:
        try:
            parent, handoff = resources.enter_context(inheritable_self_handle())
        except Exception:
            log.exception("Restart parent handle unavailable; the successor cannot prove its continuation")
            parent, handoff = None, {}
        if parent is not None:
            env[PLANNED_RESTART_PARENT_ENV] = str(int(parent))
        yield parent, handoff


def _hold_restart_successor(proc: Any) -> None:
    from ouroboros.platform_layer import request_process_tree_kill

    _restart_successors.append(proc)
    if _restart_stop_requested:  # Panic began first and found no successor to stop
        request_process_tree_kill(proc)


def stop_restart_successor() -> list[dict]:
    """Panic's request to stop a successor this generation spawned; never waits, locks or writes."""
    global _restart_stop_requested
    from ouroboros.platform_layer import request_process_tree_kill

    _restart_stop_requested = True
    return [request_process_tree_kill(proc) for proc in list(_restart_successors)]


def panic_termination_requested() -> bool:
    """Whether an accepted Panic owns this process's termination: every other stop door, the Fault door
    and its backstop included, defers to it (the Emergency Stop is never a fault)."""
    return bool(_restart_stop_requested)


def exit_after_shutdown(exit_code: int) -> None:
    """Exit after lifecycle cleanup, unless Panic owns termination and its writes.

    The executable and restart watcher must not enter Python's executor joins:
    interrupted capture stays owed to the next generation. An accepted Panic
    parks the caller until its own flag/control writes and exit finish; Panic
    never waits for this caller. Ordinary imported main()/ASGI shutdown returns.
    Before the exit the display projections' last pass, the socket lifecycle lines still queued and then
    the output relay's handover to a reading launcher finish, each bounded inside the ordinary stop's own
    deadline (``finish_display_and_socket_lines``, ``finish_output_relay``); Panic and the backstops never
    wait for any of them.
    """
    if not _restart_stop_requested:
        finish_display_and_socket_lines()
        try:
            from ouroboros.owned_shutdown import stop_deadline
            from ouroboros.process_logging import finish_output_relay

            finish_output_relay(stop_deadline())
        except Exception:
            pass  # the handover never stands between this exit and the process's end
    if _restart_stop_requested:  # Panic, also one accepted during the handover, owns the exit
        import threading

        threading.Event().wait()
    else:
        os._exit(exit_code)


# Compatibility for existing restart callers.
exit_after_restart = exit_after_shutdown


def finish_display_and_socket_lines() -> None:
    """An ordinary end of this image's serving, at each door that has one (the lifespan teardown right after its
    terminal custody, the exit, the direct re-exec): the display projections' last pass (``drain_display_projections``),
    then the lines the record handoffs still hold (the socket lifecycle lines, the drain's own warnings:
    ``_finish_record_handoffs``), both inside ONE share of the stop grace taken here once, half of what is left, so
    what follows the door keeps the larger part (the owned stop after the teardown's call, the output relay's handover
    after the exit's). An accepted Panic owns the exit and waits for neither; it never raises."""
    if not _restart_stop_requested:
        try:
            share = _half_of_the_grace_left()
        except Exception:
            share = None  # no grace known: neither waits
        drain_display_projections(share)
        _finish_record_handoffs(share)


def drain_display_projections(share: float | None = None) -> bool:
    """The display-projection duty's last pass of this lifespan (``display_projections.drain``) until ``share``, the one
    its door took for the pass and the socket lines (``finish_display_and_socket_lines``), or else half of the stop
    grace left at this call (the restart census before the store switch): the teardown takes the pass; a later call
    waits for it and reads, and takes it only where no teardown did. True when no pass is left running; it never
    raises, and an error reads as a pass still running, so the store switch refuses rather than run beside one."""
    try:
        from ouroboros.display_projections import drain

        return drain(_half_of_the_grace_left() if share is None else share)
    except Exception:
        return False


def _half_of_the_grace_left() -> float | None:
    """The monotonic end of half of the ordinary stop's grace still left (``owned_shutdown.stop_deadline``; the bound
    ``server_process.end_task_runs`` keeps, so the owned stop keeps the rest), or None before a door started that
    grace: nothing waits then."""
    from ouroboros.owned_shutdown import stop_deadline

    deadline, now = stop_deadline(), time.monotonic()
    return None if deadline is None else now + max(0.0, (deadline - now) / 2)


def _finish_record_handoffs(deadline: float | None) -> None:
    """What the record handoffs still hold (the socket lifecycle lines and the display projections' drain warnings:
    ``process_logging.finish_record_handoffs``), until ``deadline`` at most; it never stands between this image and
    its end."""
    try:
        from ouroboros.process_logging import finish_record_handoffs

        finish_record_handoffs(deadline)
    except Exception:
        pass


def execute_panic_stop(
    consciousness: Any,
    kill_workers_fn,
    *,
    data_dir: pathlib.Path,
    panic_exit_code: int,
    log: Any,
) -> None:
    """Request owned emergency stops, write panic flag, hard-exit; disclose unknowns.

    The main and Host Service listeners belong to this process: the final hard
    exit closes them, so no port is swept and an unrelated listener on a
    default port survives.

    Owner-local request-only APIs signal captured children before settlement.
    Normal admission pins attested daemon identities; ``stop_outcome`` later
    settles custody and attempts same-home CLI shutdown for unresolved targets.
    The shared daemon runs outside the Windows launcher Job (closing that Job never ends it),
    so that Job is not a Panic backstop.
    Unconfirmed shutdown remains disclosed with custody retained; names or
    recycled descriptor ports never authorize signalling an unrelated process.
    A managed execution domain's dedicated containers are killed by the identity
    this generation measured (``execution_domain``); their settlement only reports.
    A remote engine's open runs, starts without a run id (looked up by their task group on
    the recorded store) and model operations get one best-effort stop each on their own
    thread, never joined and never ahead of a local kill. Beside the census, the SSH
    forwards the process ledger names are stopped by measured identity whatever Settings
    name now, so such a stop is often cut. The remote engine itself is never stopped; the
    owed stop stays in custody and the next start delivers it (``remote_stops``). Without a
    remote engine connection the remote request imports and reads nothing remote.
    """
    global _restart_stop_requested
    _restart_stop_requested = True  # claim termination before any import, stop callback or I/O
    requests, settlements = {}, {}
    try:  # an ingress already started it; a direct door starts it here, beside the stop (#5015)
        publish_panic_input(data_dir)
    except Exception:
        pass
    try:
        import threading
        import time

        request_threads = []

        def attempt(name, fn, *, settle=False, native=False, join_request=True):
            def run():
                try:
                    value = fn()
                    (settlements if settle else requests)[name] = value
                    return value
                except Exception as exc:
                    (settlements if settle else requests)[name] = {"requested": False,
                        "error": f"{type(exc).__name__}: {exc}"}
                    if settle and name == "daemon":
                        try:
                            _record_unconfirmed_daemon_stop(data_dir, exc)
                        except Exception as disclosure_error:
                            settlements[name]["disclosure_error"] = type(disclosure_error).__name__
            if native:
                return run()  # retained native owner or noncreating singleton lookup
            (settlements if settle else requests)[name] = "unfinished"
            try:
                thread = threading.Thread(target=run, name=f"panic-{name}", daemon=True)
                thread.start()
            except Exception as exc:
                (settlements if settle else requests)[name] = {"requested": False, "error": str(exc)}
                return  # failure of one owner cannot skip the remaining native children
            if not settle and join_request:
                request_threads.append(thread)

        from ouroboros.gateway.history_reader import reader as history_reader
        from ouroboros.startup_historical_audit import audit

        attempt("room-history-reader", history_reader.stop, native=True)
        attempt("startup-audit", audit.stop, native=True)
        from ouroboros.maintenance import child as maintenance_child

        attempt("maintenance", maintenance_child.stop, native=True)
        from ouroboros.storage import count as storage_count

        attempt("storage-count", storage_count.stop, native=True)
        from ouroboros.storage_free import free as storage_free

        attempt("storage-free", storage_free.stop, native=True)
        import multiprocessing

        from ouroboros.claudexor_daemon import get_owned_daemon
        from ouroboros.execution_domain import panic_request, panic_scope, panic_settle
        from ouroboros.extension_companion import panic_kill_all
        from ouroboros.local_model import get_manager
        from ouroboros.peer_ssh import panic_stop_peer_ssh
        from ouroboros.tools.services import kill_all_services
        from ouroboros.tools.shell import kill_all_tracked_subprocesses
        from ouroboros.workspace_executor import kill_all_foreground
        from supervisor import workers  # noqa: F401 — initialize the facade before its lifecycle leaf in a cold launcher
        from supervisor.worker_pool_lifecycle import kill_worker_tree

        # Singleton creation can wait on a startup lock; only already-owned handles
        # belong to this immediate phase. Unknown attachments stay explicitly unproved.
        model = attempt("local-model", lambda: get_manager(create=False), native=True)
        daemon = attempt("daemon", lambda: get_owned_daemon(create=False), native=True)
        if model is not None:
            attempt("local-model", lambda: model.panic_stop(request_only=True))
        if daemon is not None:
            attempt("daemon", lambda: daemon.panic_stop(request_only=True))
        elif requests.get("daemon") is None:
            requests["daemon"] = {"requested": False, "error": "no captured daemon identity"}
            # Early tray Panic can precede this process's daemon manager. The
            # retained installation daemon still has measured ledger custody;
            # request its stop now, not only after asynchronous CLI settlement.
            from ouroboros.claudexor_daemon import CUSTODY_PURPOSE
            from ouroboros.process_custody import stop_ledgered_processes

            attempt("retained-daemon", lambda: stop_ledgered_processes(
                data_dir, {CUSTODY_PURPOSE}, timeout_sec=0))
        domain = panic_scope()  # a managed execution domain's own containers, by measured identity, unwaited
        if domain:
            attempt("execution-domain", panic_request)
        attempt("commands", lambda: kill_all_tracked_subprocesses(request_only=True))
        attempt("executors", lambda: kill_all_foreground(data_dir, request_only=True))
        attempt("services", lambda: kill_all_services(data_dir, request_only=True))
        attempt("companions", lambda: panic_kill_all(request_only=True))
        attempt("peer-ssh", lambda: panic_stop_peer_ssh(request_only=True))
        attempt("restart-successor", stop_restart_successor)
        from ouroboros.launch_custody import panic_stop_kept

        # A kept launch whose worker retired: no worker tree or Popen here reaches it, and on
        # macOS a platform binary hides its markers from the census below.
        attempt("kept-services", lambda: panic_stop_kept(data_dir))
        # Remote engines: one best-effort stop each, on its own thread, imported there (a broken remote module ends
        # that attempt only) and never joined: its custody reads and intent writes hold up no local settlement.
        attempt("remote-engines", lambda: _remote_panic_step(data_dir), join_request=False)
        # One more bounded request attempt: every live member of the installation scope
        # (marker, recorded task groups, the engine's recorded runs) by re-measured identity,
        # excluding this server, its launcher and pid 1; a restart successor carries the
        # marker and is one more owned stop. The durable pending record is written first, so
        # whatever this process cannot finish before the hard exit is completed by the
        # launcher or the next start. Never a condition for the exit, never a wait.
        from ouroboros.process_scope import panic_scope_census

        attempt("scope-census", lambda: panic_scope_census(data_dir))
        # Beside it, the SSH forwards the process ledger names, by measured identity: a platform ssh can hide its
        # marker from the census, and a removed connection's forward is still this installation's to stop.
        attempt("remote-engines", lambda: _remote_panic_step(data_dir, settle=True), settle=True)
        children = multiprocessing.active_children()
        for child in children:
            attempt(f"child-{child.pid}", lambda child=child: kill_worker_tree(
                child.pid, panic_process=child), native=True)

        request_deadline = time.monotonic() + .25
        for thread in request_threads:
            thread.join(timeout=max(0, request_deadline - time.monotonic()))

        # Complete bounded native requests BEFORE settlement. Worker cooperation is
        # never the root-stop authority.
        backstop_deadline = time.monotonic() + 1
        for child in children:
            backstop = getattr(child, "_ouroboros_stop_backstop", None)
            if backstop is not None and backstop.ident is not None:
                backstop.join(timeout=max(0, backstop_deadline - time.monotonic()))

        # Each owner had an independent request attempt; unfinished callbacks remain
        # unconfirmed. Existing owners settle trees/custody independently; neither
        # their launch nor this process's exit is proof that another process died.
        if consciousness is not None:
            attempt("consciousness", consciousness.stop, settle=True)
        if model is not None:
            attempt("local-model", model.stop_server, settle=True)
        attempt("daemon", lambda: get_owned_daemon().stop_outcome(), settle=True)
        if domain:
            attempt("execution-domain", lambda: panic_settle(data_dir), settle=True)
        attempt("commands", kill_all_tracked_subprocesses, settle=True)
        attempt("executors", lambda: kill_all_foreground(data_dir, wait=False), settle=True)
        attempt("services", lambda: kill_all_services(data_dir, wait=False), settle=True)
        attempt("companions", panic_kill_all, settle=True)
        attempt("peer-ssh", lambda: panic_stop_peer_ssh(data_dir), settle=True)
        # Workers received private lifeline requests above. Root-first tree cleanup
        # here would destroy their local child ownership before those requests run.
        # Queue/custody reconciliation belongs to the following supervisor boot.

    except Exception as exc:
        requests["executor"] = {"requested": False, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        try:
            flag_written = _panic_input_saved(data_dir)
            controls_written = _bounded(lambda: _persist_panic_controls(data_dir), 2.0)
            _bounded(lambda: log.critical("PANIC STOP: requests=%s; settlement=%s; flag persisted=%s; controls=%s; "
                                          "hard exit %d, unresolved custody retained.",
                                          requests, settlements, flag_written, controls_written, panic_exit_code), 0.5)
        finally:
            os._exit(panic_exit_code)


def _remote_panic_step(data_dir: pathlib.Path, *, settle: bool = False) -> Any:
    """Panic's remote-engine steps, each inside its own ``attempt`` thread. ``settle``: the local SSH forwards the
    process ledger names, whatever Settings name now (``remote_stops.close_forwards``; no engine is asked). Else
    nothing on an installation with no remote engine connection and no recorded remote work, otherwise one
    best-effort stop per known remote run, start and model operation (``remote_stops.panic_stop_work``)."""
    if settle:
        from ouroboros.remote_stops import close_forwards

        return close_forwards(data_dir)
    from ouroboros.delegate_recovery import remote_engines_named

    if not remote_engines_named(data_dir):  # the raw setting, else current custody: nothing remote is opened
        return {"requested": True, "remote_engines": 0}
    from ouroboros.remote_stops import panic_stop_work

    return panic_stop_work(data_dir)


def _bounded(fn, timeout_sec: float) -> bool:
    """Run one best-effort Panic write on a daemon thread and wait at most
    ``timeout_sec``: a stalled disk or lock can never hold the exit. True only
    when it finished without raising."""
    def _run() -> None:
        try:
            fn()
            done.set()
        except Exception:
            pass

    try:
        import threading

        done = threading.Event()
        threading.Thread(target=_run, name="panic-bounded-write", daemon=True).start()
        return done.wait(timeout_sec)
    except Exception:
        return False  # no synchronous disk/lock fallback may hold up the hard exit


def _panic_input_saved(data_dir: pathlib.Path) -> bool:
    """The hard exit's look at Panic's input, at most the old final write's bound counted from here. It waits until
    the name holds the input (the rename) or its write ends, never for the flush, which conditions an acknowledgement
    only. An input the early write ended without placing is published once more, as the old final write was, and
    waited for the same way. Never a condition for the exit; the log's ``flag persisted`` reports this placement."""
    deadline = time.monotonic() + PANIC_INPUT_BOUND_SEC
    try:
        key = _panic_input_key(data_dir)
        publication = _PANIC_INPUTS.get(key)
        if publication is not None:
            publication.settled.wait(PANIC_INPUT_BOUND_SEC)
            if publication.placed.is_set() or not publication.done.is_set():
                return publication.placed.is_set()  # placed, or still writing at the bound: no longer, as before
        if time.monotonic() >= deadline:
            return False
        publish_panic_input(data_dir, again=True)
        publication = _PANIC_INPUTS[key]
        return publication.settled.wait(max(0.0, deadline - time.monotonic())) and publication.placed.is_set()
    except Exception:
        return False


def _write_panic_flag(data_dir: pathlib.Path) -> None:
    from ouroboros.installation_stop import write_panic_input

    publication = _PANIC_INPUTS.get(_panic_input_key(data_dir))
    write_panic_input(data_dir, placed=None if publication is None else publication.place)


def _persist_panic_controls(data_dir: pathlib.Path) -> None:
    """Panic is an owner stop: disable evolution and consciousness as KNOWN controls
    (short lock, never unlocked), record the evolution stop intent, close the campaign
    without git cleanup and drop a queued promotion. Each step is independent."""
    from ouroboros.post_task_evolution import drop_pending_request
    from supervisor import state
    from supervisor.evolution_lifecycle import complete_evolution_campaign, record_evolution_stop_intent

    failures = []
    for step in (
        lambda: state.update_state(_panic_controls, confirm=PANIC_CONTROL_KEYS, lock_timeout_sec=0.5),
        lambda: record_evolution_stop_intent("panic", "panic stop"),
        # cleanup_worktree=False: Panic never runs git stash/reset; the flag + boot reconcile own it.
        lambda: complete_evolution_campaign("panic stop", status="stopped", cleanup_worktree=False),
        lambda: drop_pending_request(data_dir),
    ):
        try:
            if step() is False:
                failures.append("write returned False")
        except Exception as exc:
            failures.append(type(exc).__name__)
    if failures:
        raise OSError(f"Panic controls unconfirmed: {failures}")


def _panic_controls(st: dict) -> None:
    st.update(evolution_mode_enabled=False, bg_consciousness_enabled=False, bg_consciousness_stop_source="panic",
              evolution_owner_stopped=True, post_task_autostop=False)
    st.pop("evolution_stop_source", None)  # an owner stop: no agent source may un-stick it


PANIC_CONTROL_KEYS = ("evolution_mode_enabled", "bg_consciousness_enabled", "bg_consciousness_stop_source",
                      "evolution_owner_stopped", "evolution_stop_source", "post_task_autostop")


def _record_unconfirmed_daemon_stop(data_dir: pathlib.Path, exc: BaseException) -> None:
    from ouroboros.utils import append_jsonl, utc_now_iso

    append_jsonl(data_dir / "logs" / "supervisor.jsonl", {
        "ts": utc_now_iso(), "type": "process_stop_unconfirmed",
        "purpose": "claudexor_daemon", "reason": f"stop raised {type(exc).__name__}",
    })
