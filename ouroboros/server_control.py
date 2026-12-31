"""Restarts the server and carries out Panic, also when /restart or /panic comes from a chat.

Process-control helpers for the self-editable server entrypoint."""

from __future__ import annotations

import contextlib
import logging
import multiprocessing
import operator
import os
import json
import pathlib
import sys
import threading
import time
from typing import Any

from ouroboros.owner_commands import message_command, read_command
from ouroboros.platform_layer import IS_WINDOWS
from ouroboros.process_logging import RecordHandoff

# The successor this generation spawned, published before custody I/O so Panic can stop it.
_restart_successors: list = []
_restart_stop_requested = False
SUPERVISOR_JOIN_SEC = 2.0  # the existing ordinary teardown allowance, shared with its final delivery pass
_DIALOGUE_EXIT_LOG = RecordHandoff("dialogue-exit-log")
# Panic's installation input, published once per data folder when Panic is accepted (#5015).
PANIC_INPUT_BOUND_SEC = 2.0  # the hard exit's wait for the name to hold it: the old final write's bound
PANIC_ACK_BOUND_SEC = 1.5  # an acknowledgement's wait for it to be flushed: inside the clients' own 2-second waits
PANIC_DRAIN_SEC = (0.3, 0.1)  # the exit's wait, only while an acknowledgement asks: for the flush, then for replies
PANIC_UNCONFIRMED = "Panic is stopping Ouroboros, but its saved stop was not confirmed. Check Ouroboros on the host computer."
_PANIC_INPUTS: dict = {}  # a data folder's pinned path (``panic_root``) -> its publication
_PANIC_ROOTS: dict = {}  # a data folder's spelling -> its real path, pinned before any request is served
_PANIC_INPUTS_LOCK = threading.Lock()
_PANIC_PUBLISHED = threading.Condition(_PANIC_INPUTS_LOCK)  # wakes an acknowledgement asking before its publication
_PANIC_EXIT_CODE = 99  # config.PANIC_EXIT_CODE: Panic imports nothing before its stop
# In a launcher or a starting server an owner Panic asks by the installation's records may have to load first: the
# exit waits this long, from the first request, for such a step alone.
_PANIC_LOAD_SEC = 3.0


class _PanicInput:
    """One data folder's publication across its write attempts. ``placed`` once the name holds the input (what the
    next start reads); ``done`` once an attempt also flushed it with its folder (``written``) or every attempt ended
    without that (what an acknowledgement waits for); ``settled``: placed, or done (the hard exit's wake-up)."""

    def __init__(self) -> None:
        self.placed = threading.Event()
        self.done = threading.Event()
        self.settled = threading.Event()
        self.written = False
        self.running = 0  # attempts still writing
        self.asking = 0  # acknowledgements waiting on it: only then does the exit drain (``_drain_acknowledgements``)
        self.answered = 0.0  # when an acknowledgement last had its answer (monotonic)
        self._waiters: list = []

    def place(self) -> None:
        self.placed.set()
        self.settled.set()

    def finish(self, written: bool) -> None:
        with _PANIC_INPUTS_LOCK:
            self.running -= 1
            self.written = self.written or written
            if not self.written and self.running > 0:
                return  # another attempt is still writing
            self.done.set()
            waiters, self._waiters = self._waiters, []
        self.settled.set()
        for waiter in waiters:
            with contextlib.suppress(Exception):
                waiter()

    def notify(self, waiter) -> None:
        with _PANIC_INPUTS_LOCK:
            self.asking += 1
            if not self.done.is_set():
                self._waiters.append(waiter)
                return
        with contextlib.suppress(Exception):
            waiter()

    def answer(self) -> None:
        with _PANIC_INPUTS_LOCK:
            self.asking -= 1
            self.answered = time.monotonic()


def pin_panic_root(data_dir) -> str:
    """Resolve ``data_dir`` once as spelled, by the kernel's own walk (a link first, then its ``..``), and pin it for
    every later look: the server before it serves any request (``server_entrypoint.admit_data_root``), the launcher's
    and the Host Service's door when they are built. The only disk walk of Panic's data folder; no Panic runs it."""
    spelled = _spelling(data_dir)
    root = _PANIC_ROOTS.get(spelled)
    if root is None:
        root = os.path.realpath(spelled)
        _PANIC_ROOTS.setdefault(root, root)
        _PANIC_ROOTS[spelled] = root
    return root


def panic_root(data_dir=None) -> str:
    """Where Panic's input of ``data_dir`` (default: this process's) is written, confirmed and keyed: its pinned real
    path (``pin_panic_root``), else the spelling itself. A look never walks the disk, so neither an acceptance before
    its stop latches nor the exit waits on a hung mount. An unpinned spelling keys a publication of its own: confirmed
    through another spelling, it reads unconfirmed, never saved."""
    if data_dir is None:
        from ouroboros.config import resolve_data_dir
        data_dir = resolve_data_dir()
    spelled = _spelling(data_dir)
    return _PANIC_ROOTS.get(spelled, spelled)


def _spelling(data_dir) -> str:
    return os.fspath(pathlib.Path(data_dir))  # lexical only: ``.`` and repeated separators, never a ``..``


def publish_panic_input(data_dir=None, *, again: bool = False) -> None:
    """Start writing Panic's installation input once per data folder (default: this process's), at its pinned path,
    on its own thread. No stop, exit or acknowledgement waits here; a thread that cannot start leaves it unconfirmed.
    ``again``: the hard exit's one more write while the name does not hold it yet: beside a write still running,
    or in place of a publication that ended without placing it."""
    root = panic_root(data_dir)
    with _PANIC_PUBLISHED:
        publication = _PANIC_INPUTS.get(root)
        if publication is not None and (not again or publication.placed.is_set()):
            return
        if publication is None or publication.done.is_set():
            publication = _PANIC_INPUTS[root] = _PanicInput()
            _PANIC_PUBLISHED.notify_all()
        publication.running += 1

    def run() -> None:
        try:
            _write_panic_flag(pathlib.Path(root))  # the pinned path: the file the doors confirm is the file written
        except Exception:
            publication.finish(False)
        else:
            publication.place()  # a write that returned holds the name
            publication.finish(True)

    try:
        threading.Thread(target=run, name="panic-input", daemon=True).start()
    except Exception:
        publication.finish(False)


def panic_input_stands(data_dir=None) -> None:
    """The name already holds this Panic's input, as another process saved it: the stop here writes none in its place."""
    with _PANIC_PUBLISHED:
        publication = _PANIC_INPUTS.setdefault(panic_root(data_dir), _PanicInput())
    publication.place()


def panic_input_written(timeout: float, data_dir=None) -> bool:
    """Whether this process's Panic input for ``data_dir`` was saved and flushed, waiting at most ``timeout``,
    also for a publication a concurrent acceptance is about to start (a second press of the same door)."""
    deadline = time.monotonic() + max(0.0, timeout)
    try:
        root = panic_root(data_dir)
        with _PANIC_PUBLISHED:
            while (publication := _PANIC_INPUTS.get(root)) is None:
                if not _PANIC_PUBLISHED.wait(max(0.0, deadline - time.monotonic())):
                    return False
            publication.asking += 1
    except Exception:
        return False
    try:
        return publication.done.wait(max(0.0, deadline - time.monotonic())) and publication.written
    finally:
        publication.answer()


async def panic_input_confirmed(timeout: float | None = None, data_dir=None) -> bool:
    """``panic_input_written`` on the caller's event loop, without an executor thread, for at most
    ``PANIC_ACK_BOUND_SEC`` by default. A timeout or a cancelled caller ends only this wait: never the
    write, never another client's wait."""
    import asyncio

    timeout = PANIC_ACK_BOUND_SEC if timeout is None else timeout
    try:
        publication = _PANIC_INPUTS.get(panic_root(data_dir))
    except Exception:
        return False
    if publication is None:
        return False
    loop = asyncio.get_running_loop()
    landed = loop.create_future()

    def wake() -> None:
        try:
            loop.call_soon_threadsafe(lambda: landed.done() or landed.set_result(None))
        except RuntimeError:
            pass  # this caller's loop has closed: nobody waits on it any more

    publication.notify(wake)
    try:
        # Not wait_for: Python 3.10's loses a stop that lands with this word.
        if not publication.done.is_set() and not (await asyncio.wait({landed}, timeout=max(0.0, timeout)))[0]:
            return False
    finally:
        publication.answer()  # counted from the first look: the exit's drain knows a reply is being written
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


def command_line(mark: str, status: str, code: str, template: str, **values: Any) -> tuple:
    """A host command reply's ``reply`` arguments: the phrase under its mark, the status, and its notice
    (the same phrase without the mark; its values as written)."""
    from ouroboros.host_notice import phrase

    body, said = phrase(code, template, **values)
    return f"{mark}{body}", status, said


def command_reply_kwargs(message: dict, source_ref: Any, status: str, client_message_id: str,
                         *, bound_external_owner: bool) -> dict:
    """Extend command correlation with the bound Host Service skill's ingress source, never its transport."""
    from ouroboros.task_finalization import host_operation_reply_kwargs

    kwargs = host_operation_reply_kwargs(source_ref, status, client_message_id)
    source = message.get("source")
    if (bound_external_owner and isinstance(source, str) and source.startswith("skill:")
            and (message.get("_authenticated_inject") is True or kwargs.get("progress_meta", {}).get("origin_message_ref"))):
        kwargs.setdefault("progress_meta", {})["source"] = source
    return kwargs


def dispatch_accepted_restart(bridge, text: str, *, callback=None, **message) -> None:
    """Schedule accepted Restart after its transport captured the canonical receipt."""
    import logging
    import threading

    callback = callback or getattr(bridge, "startup_owner_command", None)
    if message_command(text, message.get("transport")).name != "/restart" or not callable(callback):
        bridge.enqueue_local_message(text, **message)
        return
    from supervisor.message_bus import send_with_budget

    def reply(body, status="", said=None):  # said: a host notice's fields (a cancelled restart's diagnostic)
        from ouroboros.host_notice import carried

        bridge.activate_update_transport(message)
        # The external startup callback replies only after rechecking the current owner binding.
        kwargs = command_reply_kwargs(message, message.get("accepted_source_ref"), status,
                                      str(message.get("client_message_id") or ""), bound_external_owner=True)
        send_with_budget(message["chat_id"], body, role="system", system_type="command_reply",
                         **carried(kwargs, said))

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

    def __init__(self, stop=None, data_dir=None):
        self._stop = stop
        self._owner = [True, None]
        self._data_dir = None if data_dir is None else pathlib.Path(data_dir)
        if stop is not None and data_dir is None:  # the server's data folder, captured once from its environment
            with contextlib.suppress(Exception):
                from ouroboros.config import resolve_data_dir
                self._data_dir = pathlib.Path(resolve_data_dir())
        # No disk here: the bridge-less startup door is built on the press itself. The server pinned the folder's
        # path before serving any request (``pin_panic_root``); a press only looks it up (#5015).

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

    def request(self, text: str, *, source="web", user_id=0, chat_id=0, evidence=None, data_dir=None) -> bool | None:
        """Whether the stop runs; None for a phone while who the owner is is not known: the same press can come again.
        ``data_dir``: the door's data folder, whose publication it confirms (default: this door's). The stop is
        bound to this door's own folder; a press for another one takes that folder to it (``stop(folder)``), so its
        input, its stop and its controls keep one (#5015)."""
        if self._stop is None or read_command(text).name != "/panic":
            return False
        root = self._data_dir if data_dir is None else pathlib.Path(data_dir)
        stop = self._stop if root == self._data_dir else lambda: self._stop(root)
        pair = self._owner[1]
        if source != "web":
            positive = type(user_id) is int and type(chat_id) is int and user_id > 0 and chat_id > 0
            if not positive or pair not in (None, _EXTERNAL_OWNER_FREE, (user_id, chat_id)):
                return False
            if pair is None:
                return None
        global _restart_stop_requested
        # Claim termination before the callback is scheduled: the restart
        # watcher must leave Panic time to persist its stop even if it runs first.
        _restart_stop_requested = True
        import threading

        # Do not wait for the supervisor, the chat ingress lock, a fresh state
        # read, or a shared executor slot. Existing emergency owners do the stop.
        try:
            threading.Thread(target=lambda: _stop_or_exit(stop, root), name="panic-ingress", daemon=True).start()
            started = True
        except Exception:
            started = False
        # The saved input and the source evidence start beside the stop, never ahead of it (#5015).
        try:
            publish_panic_input(root)
        except Exception:
            import logging
            logging.getLogger(__name__).exception("Panic input publication unavailable")
        if not started:
            # Acceptance is irrevocable: the restart watcher already yields to us. Where no thread starts, the evidence
            # below could only log its own failure, and a hung log would hold the stop.
            _stop_or_exit(stop, root)
            return True
        try:
            from ouroboros.config import resolve_data_dir
            from ouroboros.panic_source import record_source
            record_source(root or resolve_data_dir(), **(evidence or {
                "ingress": "chat_command" if source == "web" else "host_service",
                "owner_surface": "unknown", "skill_name": source.removeprefix("skill:") if source != "web" else None}))
        except Exception:
            import logging
            logging.getLogger(__name__).exception("Panic source recording unavailable")
        return True


def _stop_or_exit(stop, root: pathlib.Path | None) -> None:
    """An accepted Panic ends this process even where its stop raises before it can: every other exit already
    yields to it (``exit_after_shutdown``). Its input is saved first, within its bound, or the next start would
    resume the work this stop never reached."""
    try:
        stop()
    except BaseException:
        try:
            _panic_input_saved(root)
        finally:
            os._exit(_PANIC_EXIT_CODE)


def loaded_bridge():
    """The chat's bridge as this process already holds it, for a door of Panic: a message bus nobody loaded, or one still
    loading, has none yet, and a door that loaded it would put a slow disk or a broken copy between a press and its stop."""
    with contextlib.suppress(Exception):
        return sys.modules["supervisor.message_bus"].try_get_bridge()
    return None


def request_panic(bridge, text: str, *, startup_owner_command=None, evidence=None,
                  source="web", user_id=0, chat_id=0, data_dir=None) -> bool | None:
    """Accept an emergency through its owner, never ordinary command admission. None: ``PanicIngress.request``.

    External senders need the bridge's positively bound owner pair, or a slot the
    door observed positively free (``PanicIngress``). Before the chat opens the
    startup callback serves both; for an external sender it reads the pair once.
    ``data_dir``: the door's data folder, whose publication it confirms (the bridge's door's and the startup
    callback's); either stop takes it too, so its own writes and drain stay there (#5015).
    """
    panic = getattr(bridge, "panic", None)
    identity = {"source": source, "user_id": user_id, "chat_id": chat_id}
    stops = None if panic is None else panic.request(text, evidence=evidence, data_dir=data_dir, **identity)
    if stops or (source != "web" and panic is not None) or not callable(startup_owner_command):
        return stops
    action = startup_owner_command(text, send_kwargs={"broadcast": False}, data_dir=data_dir)
    if action is None:
        return False
    door = PanicIngress(action, data_dir)
    if source != "web":
        with contextlib.suppress(Exception):  # an unreadable pair stays unknown, and this door refuses
            from supervisor.state import read_state

            door.observe_owner(read_state(data_dir).projection())
    return door.request(text, evidence=evidence, **identity)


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
    from ouroboros.settings_integrity import successor_settings_environ

    env = without_selected_driver_node(successor_settings_environ())  # select Playwright's driver Node again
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
        finish_display_and_socket_lines(leaving_process=True)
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
        from ouroboros.launch_roots import packaged_body
        from ouroboros.process_custody import spawn_supervised

        if _restart_stop_requested:
            return  # accepted since: Panic owns the exit, and no successor is started for it to find and stop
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
                # An installed package is a library, not a place to run in: keep this folder, as exec does.
                cwd=None if packaged_body(repo_dir) else str(repo_dir),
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
        finish_display_and_socket_lines(leaving_process=True)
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


def finish_display_and_socket_lines(*, leaving_process: bool = False) -> None:
    """An ordinary end of this image's serving, at each door that has one (the lifespan teardown right after its
    terminal custody, the exit, the direct re-exec): the worker-event telemetry prefix and the in-flight clock pass,
    then the display projections' last pass and the record handoffs (socket lifecycle lines and drain warnings).
    They share ONE stop deadline, half of what is left, so the owned stop after teardown and the output relay's
    handover at exit have their reserve. An accepted Panic owns the exit and waits for none of them."""
    if not _restart_stop_requested:
        try:
            share = _half_of_the_grace_left()
        except Exception:
            share = None  # no grace known: none waits
        finish_supervisor_telemetry(share)
        finish_consciousness_tick(share)
        drain_display_projections(share)
        if leaving_process and not _restart_stop_requested:
            _report_dialogue_exit()
        _finish_record_handoffs(share)


def finish_consciousness_tick(deadline: float | None) -> bool:
    """Finish the already offered clock pass within this door's share, without loading a cold clock."""
    finish = getattr(sys.modules.get("ouroboros.consciousness"), "finish_tick", None)
    return finish is None or finish(deadline)


def finish_supervisor_telemetry(share: float | None = None) -> bool:
    """Join the process-bus reader only inside the ordinary stop budget; false means it may still write."""
    if panic_termination_requested():
        return False
    from ouroboros.server_event_consumers import finish_telemetry

    if share is None:
        try:
            share = _half_of_the_grace_left()
        except Exception:
            pass  # no known grace: signal no new work and do not wait
    return finish_telemetry(share)


def dialogue_exit_facts(root: pathlib.Path) -> dict:
    """The same process-local facts for the last log and the restart's store-transfer census."""
    maintenance = sys.modules.get("ouroboros.server_maintenance")
    delivery = sys.modules.get("supervisor.events_chat_delivery")
    progress = sys.modules.get("supervisor.progress_writer")
    # The delivery latch is held across the writer's unbounded close join, and a spent-grace exit
    # never takes it: a busy writer slot is the owner the exit must own up to either way.
    return {"terminal_delivery_replay_alive": bool(maintenance and maintenance.host_duty("terminal_delivery_replay").latch.locked()),
            "terminal_delivery_unsaved": delivery.unsaved_deferred_delivery_count(root) if delivery is not None else 0,
            "progress_owner_active": bool(progress and (progress.load_snapshot(root) or {}).get("busy"))}


def _report_dialogue_exit() -> None:
    """Snapshot volatile debt before exit or exec, without publishing chat or waiting on a log sink."""
    from ouroboros.server_process import DATA_DIR, log

    retry = sys.modules.get("ouroboros.dialogue_retry")
    try:
        rows = retry.snapshot()["rows"] if retry is not None else 0
        facts = dialogue_exit_facts(DATA_DIR)
        unsaved = facts["terminal_delivery_unsaved"]
        active = facts["terminal_delivery_replay_alive"] or facts["progress_owner_active"]
        if rows or unsaved or active:
            _DIALOGUE_EXIT_LOG.log(log, logging.WARNING,
                "Ordinary exit: %d buffered dialogue rows and %d terminal deliveries lack confirmed durable custody; "
                "a delivery or progress owner is still active: %s", rows, unsaved, active)
    except Exception as exc:
        _DIALOGUE_EXIT_LOG.log(log, logging.WARNING, "Dialogue custody at exit is unconfirmed (%s)", type(exc).__name__)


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


def finish_supervisor_progress(root: pathlib.Path, writer: Any, *, deadline: float | None, taken_tail=()) -> None:
    """Save without sending on the exiting supervisor; a slow COMMIT stays owned after the bounded join."""
    if deadline is None or panic_termination_requested():
        if writer is not None:
            writer.close()
        return

    from ouroboros import dialogue_retry
    from ouroboros.owned_shutdown import stop_deadline
    from ouroboros.server_maintenance import host_duty, log
    from supervisor.events_chat_delivery import (
        handoff_volatile, retain_taken_terminal_tail, save_closed_child_endings, unsaved_deferred_delivery_count,
    )

    latch = host_duty("terminal_delivery_replay").latch

    def end() -> float:
        grace = stop_deadline()
        return deadline if grace is None else min(deadline, grace)

    def saving() -> bool:
        return not panic_termination_requested() and time.monotonic() < end()

    held = False
    unsaved = 0
    child_terminal = None
    try:
        try:
            if taken_tail:
                retain_taken_terminal_tail(root, taken_tail)  # no wait or write: the original pass may spend all the grace
            if saving():
                held = latch.acquire(timeout=max(0.0, end() - time.monotonic()))
            if held and saving():
                try:  # Save the terminal envelope before joining a potentially slow progress writer.
                    unsaved = handoff_volatile(root, deadline=end(), saving=saving)
                except Exception as exc:
                    unsaved = unsaved_deferred_delivery_count(root)
                    log.warning("Shutdown could not confirm terminal-delivery handoff (%s)", type(exc).__name__)
        finally:
            if writer is not None:
                child_terminal = writer.close(retain_unwritten=not panic_termination_requested())
        if saving():
            try:
                from ouroboros.server_owner_routing import drain_owed_refusals

                # Closing the writer may have freed the dialogue lock. Save decided refusals before
                # the retry drain can spend the remaining grace, without repeating their notices.
                drain_owed_refusals(may_start=saving)
            except Exception as exc:
                log.warning("Shutdown could not save an owed owner-routing refusal (%s)", type(exc).__name__)
        if held and saving():
            if unsaved:
                from ouroboros._usage_wait import ACQUISITION_SLICE_SEC

                # Retry only record custody, with the existing wait slice and only what is left of ordinary grace.
                until = min(end(), time.monotonic() + ACQUISITION_SLICE_SEC)
                try:
                    handoff_volatile(root, deadline=until, saving=lambda: saving() and time.monotonic() < until,
                                     wait_sec=ACQUISITION_SLICE_SEC)
                except Exception as exc:
                    log.warning("Shutdown could not confirm terminal-delivery handoff (%s)", type(exc).__name__)
        if held and saving():
            until = end()
            dialogue_retry.drain(wait_sec=max(0.0, until - time.monotonic()), deadline=until, may_continue=saving)
            save_closed_child_endings(root, saving=saving)
            if child_terminal is not None and saving():
                # The notice is already committed or had the first chance from the shared retry buffer.
                try:
                    child_terminal(saving=saving)
                except Exception as exc:
                    log.warning("Shutdown could not confirm a child's ending projection (%s)", type(exc).__name__)
    finally:
        if held:
            latch.release()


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
    *,
    data_dir: pathlib.Path,
    panic_exit_code: int,
    log: Any,
) -> None:
    """Request owned emergency stops, write panic flag, hard-exit; disclose unknowns.

    Every owner is reached inside its own attempt, its module included: a broken, absent or slow one costs its own
    stop, never another's or the exit. Nothing is loaded before the first requests. An owner whose handles live in
    this process is looked up, never imported (``held``): one never loaded here holds nothing. One that reads the
    installation's records loads on its own thread.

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
    A managed execution domain's dedicated containers are killed by the names its
    administrator gave them (``execution_domain``); their settlement only reports.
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
    with contextlib.suppress(Exception):  # every door's spelling: the folder pinned at admission, a look (#5015)
        data_dir = pathlib.Path(panic_root(data_dir))
    try:  # an ingress already started it; a direct door starts it here, beside the stop (#5015)
        publish_panic_input(data_dir)
    except Exception:
        pass
    try:
        loading_until, loaded = time.monotonic() + _PANIC_LOAD_SEC, frozenset(sys.modules)
        request_threads, loading = [], []

        def attempt(name, fn, *, loads="", settle=False, native=False, join_request=True):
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
            if loads and loads not in loaded:  # as Panic found it: a module another step is importing now is no owner yet
                loading.append(thread)
            elif not settle and join_request:
                request_threads.append(thread)

        def held(module, stop, *args, **kwargs):
            owner = sys.modules.get(module)  # not an import: one still in flight is not waited for either
            return None if owner is None else operator.attrgetter(stop)(owner)(*args, **kwargs)

        attempt("room-history-reader", lambda: held("ouroboros.gateway.history_reader", "reader.stop"), native=True)
        attempt("startup-audit", lambda: held("ouroboros.startup_historical_audit", "audit.stop"), native=True)
        attempt("maintenance", lambda: held("ouroboros.maintenance", "child.stop"), native=True)
        attempt("storage-count", lambda: held("ouroboros.storage", "count.stop"), native=True)
        attempt("storage-free", lambda: held("ouroboros.storage_free", "free.stop"), native=True)
        # Singleton creation can wait on a startup lock; only already-owned handles
        # belong to this immediate phase. Unknown attachments stay explicitly unproved.
        model = attempt("local-model", lambda: held("ouroboros.local_model", "get_manager", create=False), native=True)
        daemon = attempt("daemon", lambda: held("ouroboros.claudexor_daemon", "get_owned_daemon", create=False), native=True)
        if model is not None:
            attempt("local-model", lambda: model.panic_stop(request_only=True))
        if daemon is not None:
            attempt("daemon", lambda: daemon.panic_stop(request_only=True))
        else:
            requests["daemon"] = requests.get("daemon") or {"requested": False, "error": "no captured daemon identity"}
            # Early tray Panic can precede this process's daemon manager, or its lookup failed. The
            # retained installation daemon still has measured ledger custody;
            # request its stop now, not only after asynchronous CLI settlement.
            attempt("retained-daemon", lambda: _retained_daemon_panic_step(data_dir), loads="ouroboros.process_custody")
        managed = bool(os.environ.get("OUROBOROS_DEPLOYMENT_POLICY", "").strip())
        if managed:  # an execution domain's own containers, by their declared names, each asked unwaited
            attempt("execution-domain", lambda: _domain_panic_step(attempt), loads="ouroboros.execution_domain")
        attempt("commands", lambda: held("ouroboros.tools.shell_process", "kill_all_tracked_subprocesses", request_only=True))
        attempt("executors", lambda: held("ouroboros.workspace_executor", "kill_all_foreground", data_dir, request_only=True))
        attempt("services", lambda: held("ouroboros.tools.services", "kill_all_services", data_dir, request_only=True))
        attempt("companions", lambda: held("ouroboros.extension_companion", "panic_kill_all", request_only=True))
        attempt("peer-ssh", lambda: held("ouroboros.peer_ssh", "panic_stop_peer_ssh", request_only=True))
        attempt("restart-successor", stop_restart_successor)
        # A kept launch whose worker retired: no worker tree or Popen here reaches it, and on
        # macOS a platform binary hides its markers from the census below.
        attempt("kept-services", lambda: _kept_services_panic_step(data_dir), loads="ouroboros.launch_custody")
        # Remote engines: one best-effort stop each, on its own thread, imported there (a broken remote module ends
        # that attempt only) and never joined: its custody reads and intent writes hold up no local settlement.
        attempt("remote-engines", lambda: _remote_panic_step(data_dir), join_request=False)
        # One more bounded request attempt: every live member of the installation scope
        # (marker, recorded task groups, the engine's recorded runs) by re-measured identity,
        # excluding this server, its launcher and pid 1; a restart successor carries the
        # marker and is one more owned stop. The durable pending record is written first, so
        # whatever this process cannot finish before the hard exit is completed by the
        # launcher or the next start. Never a condition for the exit, never a wait.
        attempt("scope-census", lambda: _scope_census_panic_step(data_dir), loads="ouroboros.process_scope")
        # Beside it, the SSH forwards the process ledger names, by measured identity: a platform ssh can hide its
        # marker from the census, and a removed connection's forward is still this installation's to stop.
        attempt("remote-engines", lambda: _remote_panic_step(data_dir, settle=True), loads="ouroboros.remote_stops", settle=True)
        from ouroboros.platform_layer import request_process_tree_kill  # this module's own dependency, loaded with it

        children = multiprocessing.active_children()
        for child in children:  # a worker's private lifeline request, else its own native tree
            attempt(f"child-{child.pid}", lambda child=child: request_process_tree_kill(child), native=True)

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
        attempt("daemon", _daemon_panic_settle, loads="ouroboros.claudexor_daemon", settle=True)
        if managed:
            attempt("execution-domain", lambda: _domain_panic_step(attempt, data_dir), loads="ouroboros.execution_domain",
                    settle=True)
        attempt("commands", lambda: held("ouroboros.tools.shell_process", "kill_all_tracked_subprocesses"), settle=True)
        attempt("executors", lambda: _executors_panic_settle(data_dir), loads="ouroboros.workspace_executor", settle=True)
        attempt("services", lambda: _services_panic_settle(data_dir), loads="ouroboros.workspace_executor", settle=True)
        attempt("companions", lambda: held("ouroboros.extension_companion", "panic_kill_all"), settle=True)
        attempt("peer-ssh", lambda: _peer_ssh_panic_settle(data_dir), loads="ouroboros.peer_ssh", settle=True)
        for thread in loading:
            thread.join(timeout=max(0, loading_until - time.monotonic()))
        # Workers received private lifeline requests above. Root-first tree cleanup
        # here would destroy their local child ownership before those requests run.
        # Queue/custody reconciliation belongs to the following supervisor boot.

    except Exception as exc:
        requests["executor"] = {"requested": False, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        try:
            flag_placed = _panic_input_saved(data_dir)
            controls_written = _bounded(lambda: _persist_panic_controls(data_dir), 2.0)
            _bounded(lambda: log.critical("PANIC STOP: requests=%s; settlement=%s; flag placed=%s; controls=%s; "
                                          "hard exit %d, unresolved custody retained.",
                                          requests, settlements, flag_placed, controls_written, panic_exit_code), 0.5)
            _drain_acknowledgements(data_dir)
        finally:
            os._exit(panic_exit_code)


# The owners Panic asks by the installation's records. Each imports its module itself, inside its own attempt.
_DAEMON_PURPOSE = "claudexor_daemon"  # ``claudexor_daemon.CUSTODY_PURPOSE``, spelled here: the ledger alone names the engine


def _retained_daemon_panic_step(data_dir: pathlib.Path) -> Any:
    from ouroboros.process_custody import stop_ledgered_processes

    return stop_ledgered_processes(data_dir, {_DAEMON_PURPOSE}, timeout_sec=0)


def _daemon_panic_settle() -> Any:
    from ouroboros.claudexor_daemon import get_owned_daemon

    return get_owned_daemon().stop_outcome()


def _kept_services_panic_step(data_dir: pathlib.Path) -> Any:
    from ouroboros.launch_custody import panic_stop_kept

    return panic_stop_kept(data_dir)


def _scope_census_panic_step(data_dir: pathlib.Path) -> Any:
    from ouroboros.process_scope import panic_scope_census

    return panic_scope_census(data_dir)


def _executors_panic_settle(data_dir: pathlib.Path) -> Any:
    from ouroboros.workspace_executor import kill_all_foreground

    return kill_all_foreground(data_dir, wait=False)


def _services_panic_settle(data_dir: pathlib.Path) -> Any:
    """This process's own services and the recorded ones; without the service tool loaded here, the recorded ones."""
    if (services := sys.modules.get("ouroboros.tools.services")) is None:
        from ouroboros import workspace_executor as services
    return services.kill_all_services(data_dir, wait=False)


def _peer_ssh_panic_settle(data_dir: pathlib.Path) -> Any:
    from ouroboros.peer_ssh import panic_stop_peer_ssh

    return panic_stop_peer_ssh(data_dir)


def _domain_panic_step(attempt: Any, settle: pathlib.Path | None = None) -> Any:
    """The dedicated containers of a managed execution domain, each in an ``attempt`` of its own: Docker answers for one
    only when that one ended. ``settle``: the folder that records what they did."""
    from ouroboros.execution_domain import panic_request, panic_scope, panic_settle

    containers, shared = panic_scope()
    for name in containers:
        if settle is None:
            attempt(f"container-{name}", lambda name=name: panic_request(name), loads="ouroboros.execution_domain")
        else:
            attempt(f"container-{name}", lambda name=name: panic_settle(settle, name), loads="ouroboros.execution_domain",
                    settle=True)
    if shared and settle is None:  # in the record written before the exit, with no answer to wait for
        attempt(f"container-{shared}", lambda: "not asked to stop: the policy does not list this name", native=True)
    return {"containers": len(containers)}


def _remote_panic_step(data_dir: pathlib.Path, *, settle: bool = False) -> Any:
    """Panic's remote-engine steps, each inside its own ``attempt`` thread. ``settle``: the local SSH forwards the
    process ledger names, whatever Settings name now (``remote_stops.close_forwards``; no engine is asked). Else
    nothing on an installation with no remote engine connection and no recorded remote work, otherwise one
    best-effort stop per known remote run, start and model operation (``remote_stops.panic_stop_work``)."""
    if settle:
        from ouroboros.remote_stops import close_forwards

        return close_forwards(data_dir)
    from ouroboros.remote_stops import panic_stop_work, remote_configured

    if not remote_configured(data_dir):  # the raw setting, else current custody: nothing remote is opened
        return {"requested": True, "remote_engines": 0}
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
    the name holds the input (the rename), never for the flush, which conditions an acknowledgement only. While the
    name does not hold it yet, one more write starts at once, as the old final write did: beside a write still
    running, or in place of one that ended without placing it; the first to place it ends the wait (or every write
    ending without it). Never a condition for the exit; the exit log's ``flag placed`` reports this placement."""
    deadline = time.monotonic() + PANIC_INPUT_BOUND_SEC
    try:
        root = panic_root(data_dir)
        publication = _PANIC_INPUTS.get(root)
        if publication is not None and publication.placed.is_set():
            return True
        publish_panic_input(data_dir, again=True)
        publication = _PANIC_INPUTS[root]
        return publication.settled.wait(max(0.0, deadline - time.monotonic())) and publication.placed.is_set()
    except Exception:
        return False


def _drain_acknowledgements(data_dir: pathlib.Path) -> None:
    """The exit's last wait, only while an acknowledgement asks or was just answered: at most ``PANIC_DRAIN_SEC[0]``
    for the flush it waits for, then at most ``PANIC_DRAIN_SEC[1]`` for its reply to be written. A flush still
    running at the first bound ends it: that client answers no faster than the exit. Never longer, never a
    condition for the exit."""
    try:
        publication = _PANIC_INPUTS.get(panic_root(data_dir))
        if publication is None:
            return
        if publication.asking:
            if not publication.done.wait(PANIC_DRAIN_SEC[0]):
                return
        elif time.monotonic() - publication.answered >= PANIC_DRAIN_SEC[1]:
            return  # nobody asks, and any answer had its time to be written
        end = time.monotonic() + PANIC_DRAIN_SEC[1] if publication.asking else publication.answered + PANIC_DRAIN_SEC[1]
        time.sleep(max(0.0, min(PANIC_DRAIN_SEC[1], end - time.monotonic())))
    except Exception:
        pass


def _write_panic_flag(data_dir: pathlib.Path) -> None:
    from ouroboros.installation_stop import write_panic_input

    publication = _PANIC_INPUTS.get(panic_root(data_dir))
    write_panic_input(data_dir, placed=None if publication is None else publication.place)


def _persist_panic_controls(data_dir: pathlib.Path) -> None:
    """Panic is an owner stop: disable evolution and consciousness as KNOWN controls
    (short lock, never unlocked) in ``data_dir``, the folder its input is saved in, record the
    evolution stop intent, close the campaign (both in that pinned folder too, never the link
    walked again, #5015) without git cleanup and drop a queued promotion. Each step is independent, its module too."""
    def controls():
        from supervisor import state

        return state.update_state_for(data_dir, _panic_controls, confirm=PANIC_CONTROL_KEYS, lock_timeout_sec=0.5)

    def intent():
        from supervisor.evolution_lifecycle import record_evolution_stop_intent

        return record_evolution_stop_intent("panic", "panic stop", drive_root=data_dir)

    def campaign():
        from supervisor.evolution_lifecycle import complete_evolution_campaign

        # cleanup_worktree=False: Panic never runs git stash/reset; the flag + boot reconcile own it.
        return complete_evolution_campaign("panic stop", status="stopped", cleanup_worktree=False, drive_root=data_dir)

    def promotion():
        from ouroboros.post_task_evolution import drop_pending_request

        return drop_pending_request(data_dir)

    failures = []
    for step in (controls, intent, campaign, promotion):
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
        "purpose": _DAEMON_PURPOSE, "reason": f"stop raised {type(exc).__name__}",
    })
