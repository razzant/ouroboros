"""Desktop background mode: what closing the window does, the one consent question, the way back.

The owner's choice is ``OUROBOROS_DESKTOP_KEEP_RUNNING`` (``desktop_autostart``), read when the window closes. A close
hides the window only while a platform indicator is live (``launcher_tray`` on Windows, ``launcher_tray_macos`` on
macOS); otherwise it quits as before, and a window hidden on purpose is shown again if its indicator goes away. Once
the crash fuse ended a server that served (``stopped``, #5185), a close is a terminal notice's: Quit unless kept.
Windows keeps its one icon for the whole desktop run, because system notifications are balloons on it (owner
decision 1A); macOS shows its item only while background is on. Until the owner decides, the first close asks once
and stores the answer; dismissing the question quits. A quit request (the indicator's Quit, Cmd+Q, sign-out,
shutdown) and Panic never reach the question and are never cancelled. A quit latches shutdown at once and runs the
launcher's close body once, off the UI/STA thread that received it; the window, its event loop and the indicator
with its Panic stay until that body's terminal exit, which an accepted Panic overrides (``exit_launcher``,
``leave``). An alert never raises a window hidden on purpose. Linux and other hosts have no indicator: closing quits.

Second launch: a manual one shows the running window (``activate_running_instance`` -> ``Background.listen``),
an automatic one only logs. Windows signals a named auto-reset kernel event derived from the PID-lock
path; elsewhere the loser sends SIGURG to the PID in the lock file (an older launcher without a handler
ignores it). A lock loser never truncates the lock file. The listener starts right after the lock is
taken; a request that arrives before pywebview has shown the window is kept until then and cancels a
quiet start.

``DesktopApi`` is inherited by ``launcher.MainApi``: the independent Panic stop, attention cue, shell facts, a Windows
hosting change's approval (``win_hosting_consent``), system notifications of ``desktop_notifications`` (a click
opens the window and hands the page its token) and the painted palette for the window's native caption
(``launcher_appearance``). On macOS the window's title bar and appearance follow each document it shows
(``launcher_window_chrome``). The owner's Interface size is the window's own page zoom (``launcher_page_zoom``).
"""
from __future__ import annotations

import json
import logging
import os
import pathlib
import re
import signal
import sys
import threading
import urllib.parse
from contextlib import contextmanager

from ouroboros.config import PANIC_EXIT_CODE, read_version
from ouroboros.desktop_autostart import BACKGROUND_ENV, keep_running_choice, set_keep_running
from ouroboros.desktop_notifications import UNAVAILABLE, capability, native_notifier, platform_name, refused
from ouroboros.launcher_appearance import NativeAppearance
from ouroboros.launcher_page_zoom import PageZoom
from ouroboros.launcher_pre_main import PreMainClose
from ouroboros.launcher_server_reaper import yield_to_panic_exit
from ouroboros.launcher_window_chrome import WindowChrome
from ouroboros.loopback_http import open_url
from ouroboros.platform_layer import request_native_attention, signal_pid
from ouroboros.win_hosting_consent import DesktopHostingApproval

log = logging.getLogger("launcher.background")
_MACOS = sys.platform == "darwin"

CONSENT_TITLE = "Keep Ouroboros running?"
CONSENT_MESSAGE = ("Ouroboros will keep working in the background: tasks, schedules, Telegram. "
                   "Keep it running in the background, or quit?")
INDICATOR_WAIT_SEC = 3.0
CAPTURED_STOP_WAIT_SEC = 3.5  # Panic's coordinator waits this long for the captured walk (``ps``: 3 s)
SAVED_PANIC_GRACE_SEC = 5.0  # a server that took the Panic itself has ended by then (``watch_saved_panic``)
# Launcher, onboarding and startup notices pass ``private_mode=False`` to every ``webview.start``:
# pywebview's private mode erases the WebView's website data each time a window opens (ARCHITECTURE §3).
PERSISTENT_WEBVIEW_STORAGE = True
_SHELL_VERSION = read_version()  # the loaded code; a later in-place Update is not a new shell
STATUS_POLL_SEC = 15.0
_active = None  # the started indicator, for the exit and Panic paths (a Windows icon outlives its process)
_bindings_seen = ""  # the task-bindings revision of the last state answer (``status_line`` echoes it)


def indicator_class():
    """This platform's indicator, or None: closing the window quits, as before."""
    if sys.platform == "win32":
        from ouroboros.launcher_tray import WindowsTray
        return WindowsTray
    if sys.platform == "darwin":
        from ouroboros.launcher_tray_macos import MacStatusItem
        return MacStatusItem
    return None


def background_env(presentation: str) -> dict:
    """The server's ``BACKGROUND_ENV``: "1" where this launcher can hide its window and still be reached."""
    return {BACKGROUND_ENV: "1" if presentation == "desktop_window" and sys.platform in ("win32", "darwin") else ""}


TRAY_LINE_MAX = 63  # the Windows notify-icon tooltip limit (launcher_tray.py)


def status_line(port: int) -> str:
    """The indicator's state line from the server's own ``/api/state`` work projection: a work is working,
    pausing, paused or waiting as the server classified it, an incomplete projection is said as unknown, and
    what waits for the owner is counted (gateway/work_status.py)."""
    global _bindings_seen
    try:
        # The line reads no task bindings: it names the revision the server last sent, so that map stays home.
        seen = f"?bindings_since={urllib.parse.quote(_bindings_seen)}" if _bindings_seen else ""
        with open_url(f"http://127.0.0.1:{int(port)}/api/state{seen}", timeout=5) as response:
            state = json.loads(response.read().decode("utf-8"))
        works = [work for work in state["works"] if isinstance(work, dict)]
        summary = state["work_summary"]
        _bindings_seen = str(state.get("task_bindings_revision") or "")
    except Exception:
        return "Ouroboros: not responding"
    if state.get("supervisor_error"):
        return "Ouroboros: error, tasks are not running"
    if state.get("supervisor_ready") is not True:
        return "Ouroboros: starting"
    if state.get("works_complete") is not True or not isinstance(summary, dict) or summary.get("confirmed") is not True \
            or any(work.get("activity") == "unknown" and work.get("confirmed") is not True for work in works):
        return "Ouroboros: activity unconfirmed"
    # A confirmed work whose only remainder is a run nobody can confirm is said beside the rest, never as all of it.
    unconfirmed = sum(work.get("activity") == "unknown" for work in works)
    known = [work for work in works if work.get("activity") != "unknown"]
    # The server's order (working, queued, waiting, paused), with the room's own transitions.
    activities = {work.get("activity") for work in known}
    working = [work for work in known if work.get("activity") == "working"]
    transitions = {work.get("transition") or "none" for work in working}
    moving = [work for work in working if work.get("transition") != "pausing"]
    if working and transitions == {"finalizing"}:
        line = "Ouroboros: finalizing"  # only answers' upkeep runs, as the page says
    elif working and "none" not in transitions and "pausing" in transitions:
        line = "Ouroboros: pausing"  # settling its Pause: neither working nor paused yet, as on the page
    elif moving:
        line = f"Ouroboros: working on {len(moving)} task{'' if len(moving) == 1 else 's'}"
    elif working:
        line = "Ouroboros: pausing"
    elif "queued" in activities:
        line = "Ouroboros: queued"
    elif "paused" in activities and "waiting" not in activities:
        line = "Ouroboros: paused"
    elif unconfirmed and not known:
        line = f"Ouroboros: {unconfirmed} task{'' if unconfirmed == 1 else 's'} unconfirmed"
    else:
        line = "Ouroboros: waiting"
    # What waits for the owner, as the server counts it: each work with a turn, and each unanswered question whose
    # work has ended (``work_status.roll_up_summary``).
    waits = int(summary.get("turn") or 0)
    if waits:
        line += f" · {waits} {'waits' if waits == 1 else 'wait'} for you"
    if unconfirmed and known:  # after what waits for the owner, which a cut line must keep
        line += f" · {unconfirmed} unconfirmed"
    return line if len(line) <= TRAY_LINE_MAX else line[:TRAY_LINE_MAX - 1] + "…"


def signin_startup_on(port: int) -> bool:
    """Sign-in startup as the OS reports it (``desktop_autostart.autostart_status``), asked of the server:
    the packaged-launcher facts it needs live in the server's environment, not in this process."""
    try:
        with open_url(f"http://127.0.0.1:{int(port)}/api/desktop/autostart", timeout=10) as response:
            return json.loads(response.read().decode("utf-8")).get("state") == "on"
    except Exception:
        log.warning("Sign-in startup state unreadable; the window is shown.", exc_info=True)
        return False


def activate_running_instance(lock_path) -> bool:
    """A manual second launch asks the running launcher to show its window; False: nobody answered."""
    if sys.platform == "win32":
        from ouroboros.launcher_tray import activate_existing_tray
        return activate_existing_tray(lock_path)
    try:
        pid = int(pathlib.Path(lock_path).read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return False
    # SIGURG is ignored by default, so an older launcher without a handler survives it.
    return pid > 0 and pid != os.getpid() and signal_pid(pid, signal.SIGURG)


def other_copy_line(lock_path, port_file, bundle_dir) -> str:
    """The one line a manual second launch of a packaged copy shows first when the running instance is another
    copy, from that instance's own report: its command line names its copy (the text after its last
    ``--seed-bundle``, which the source handoff appends, else its executable) and its ``/api/health`` its
    ``app_version``. ``""`` when this copy's path occurs in that command line as a whole path (at its start or
    after a space or a quote, so ``~/Applications/Ouroboros.app`` is not ``/Applications/Ouroboros.app``), for an
    unreadable instance, a source run (no bundle manifest here), or this app's own AppImage, whose per-launch
    mount names no copy. ``ps`` joins argv without quoting, so the command line is never split into arguments."""
    from ouroboros.desktop_autostart import app_copy, own_appimage
    from ouroboros.platform_layer import process_command

    bundle = pathlib.Path(bundle_dir)
    if own_appimage(bundle) or not (bundle / "repo_bundle_manifest.json").is_file():
        return ""
    try:
        command = process_command(int(pathlib.Path(lock_path).read_text(encoding="utf-8").strip()))
    except (OSError, ValueError):
        return ""
    mine = app_copy(bundle)
    if not command or any(re.search(r'(?:^|[\s"])' + re.escape(os.path.normcase(path) + os.sep), os.path.normcase(command))
                          for path in (str(mine), os.path.realpath(mine))):
        return ""
    _, seeded, tail = command.rpartition(" --seed-bundle ")
    theirs = app_copy(pathlib.Path((tail if seeded else command.split(" --", 1)[0]).strip().strip('"')))
    try:
        port = int(pathlib.Path(port_file).read_text(encoding="utf-8").strip())
        with open_url(f"http://127.0.0.1:{port}/api/health", timeout=2) as response:
            app_version = str(json.loads(response.read().decode("utf-8")).get("app_version") or "").strip()
    except Exception:
        app_version = ""
    running = f"Ouroboros {app_version}" if app_version else "Ouroboros"  # no stamp, or no answer: no version named
    return f"{running} is already running from {theirs}. Quit it, then open this copy."


def request_tray_cleanup() -> None:
    """Panic: start removing the icon without waiting for it."""
    if _active is not None:
        try:
            _active.stop(wait=0)
        except Exception:
            log.warning("Icon cleanup request failed; Panic continues.", exc_info=True)


def stop_tray_before_exit(release_lock, *, wait: float = 0.5) -> None:
    """Remove the icon before an ordinary exit (bounded); Panic passes ``wait=0``."""
    if _active is not None:
        try:
            _active.stop(wait=wait)
        except Exception:
            log.warning("Icon cleanup failed before process exit.", exc_info=True)
    release_lock()


def restore_tray_after_handoff() -> None:
    """A definite spawn refusal, with the PID lock retaken: restore the same shell's indicator.

    Removal can precede pump exit; never start a second pump while the stopped one still owns it.
    If restoration fails, show a hidden window (or let cold startup create its visible window).
    """
    if _active is None or _active.background.shutdown.is_set():
        return
    indicator, background = _active, _active.background
    if indicator._idle.wait(INDICATOR_WAIT_SEC) and background._indicator_up():
        return
    log.warning("The launcher continues without its indicator; showing the window.")
    if background.window is not None:
        indicator._show_or_exit(background.window)


class Indicator:
    """Common half of a platform indicator: ``start → bool``, ``hide_on_close``,
    ``show_if_unavailable``, ``stop(wait)``. The window hides only while the icon is
    live, and a window hidden on purpose comes back if the icon goes away."""

    decides_natively = False  # Windows: the form's FormClosing handler sees the close reason
    carries_notifications = False  # Windows: notifications are balloons on this icon, up for the whole run

    def __init__(self, background: "Background") -> None:
        self.background = background
        self.ready = threading.Event()  # the icon is visible
        self._stop = threading.Event()
        self._idle = threading.Event()  # no icon and no pump: start() may create one
        self._idle.set()
        self._hidden = False
        self._recovering = False
        self._state_lock = threading.Lock()

    @property
    def hidden(self) -> bool:
        return self._hidden

    def begin_hidden(self) -> None:
        self._hidden = True  # quiet start: the window is created hidden

    def start(self) -> bool:
        """Create the icon once; ``ready`` is set when it is visible."""
        global _active
        with self._state_lock:
            if not self._idle.is_set():
                return not self._stop.is_set()
            self._idle.clear()
            self._stop.clear()
        try:
            started = bool(self._launch())
        except Exception:
            log.warning("Background indicator could not start; closing the window quits.", exc_info=True)
            started = False
        if started:
            _active = self
        else:
            self._idle.set()
        return started

    def hide_on_close(self, window) -> bool:
        """Hide for a close; False (the close quits) when there is no live icon to come back through.

        ``hide()`` runs outside the state lock: on Windows it is a synchronous Invoke onto the UI
        thread, which may itself be waiting for this lock in a second close. The hidden state is
        committed under the lock only if the icon is still live; otherwise the close quits. A macOS window in or
        moving through full screen leaves it first and hides at its DidExit (``WindowChrome.hide_when_windowed``)."""
        if not self.ready.is_set() or self.background.shutdown.is_set():
            return False
        if not self.background.chrome.hide_when_windowed(lambda: self._hide_later(window)):
            return True
        try:
            window.hide()
        except Exception:
            log.warning("Could not hide the window; closing it quits.", exc_info=True)
            return False
        with self._state_lock:
            if not self.ready.is_set() or self.background.shutdown.is_set():
                return False  # the icon went away while hiding: never a hidden window without it
            self._hidden = True
            return True

    def _hide_later(self, window) -> None:
        """macOS main thread, the closed window out of full screen: hidden only behind a live icon, committed first so
        an icon that goes away afterwards shows it again (``_stopped``). An open is a main-thread turn of its own
        (``Background.show_window``), never inside this one. pywebview queues ``hide`` and ``show`` as main-thread turns
        in call order, so a stop between the commit and ``hide()`` queued its show before this hide: it is shown once
        more, after it, unless a quit runs."""
        with self._state_lock:
            if not self.ready.is_set() or self.background.shutdown.is_set():
                log.info("The indicator went away while the window left full screen; it stays open.")
                return
            self._hidden = True
        try:
            window.hide()
        except Exception:
            with self._state_lock:
                self._hidden = False
            raise
        with self._state_lock:
            again = not self.background.shutdown.is_set() and (not self._hidden or not self.ready.is_set())
            if again:
                self._hidden = False
        if again:
            try:
                window.show()
            except Exception:
                log.warning("Could not show the window again after its hide; the request can be repeated.", exc_info=True)

    def show_if_unavailable(self, window) -> None:
        """Quiet start: the window stays hidden only if the icon actually came up."""
        if not self.ready.wait(INDICATOR_WAIT_SEC) or self._stop.is_set() or self.background.shutdown.is_set():
            self._show_or_exit(window)

    def restore(self, window) -> None:
        try:
            window.show()
        except Exception:
            log.warning("Could not show the window; the request can be repeated.", exc_info=True)
            return
        with self._state_lock:
            self._hidden = False
        self._shown()

    def stop_if_visible(self) -> bool:
        """Background turned off: remove the icon unless the window is hidden. ``ready`` clears under the lock a hide
        commits under, so no close hides behind an icon this removes."""
        with self._state_lock:
            if self._hidden:
                return False
            self.ready.clear()
        self.stop()
        return True

    def stop(self, *, wait: float = 0.0) -> None:
        self.ready.clear()
        self._stop.set()
        self._dispose(wait)

    def _show_or_exit(self, window) -> None:
        if self.background.shutdown.is_set():
            return
        with self._state_lock:
            if not self._hidden or self._recovering:
                return  # another recovery already made the window visible
            self._recovering = True
        log.warning("Background indicator unavailable; showing the window.")
        try:
            for attempt in range(2):
                try:
                    window.show()
                except Exception:
                    log.error("Could not show the window.", exc_info=True)
                    if attempt == 0 and not self.background.shutdown.wait(0.1):
                        continue
                    if not self.background.shutdown.is_set():
                        self.background.exit_launcher(owner=False)  # no usable UI: never hidden without a way back
                else:
                    with self._state_lock:
                        self._hidden = False
                break
        finally:
            with self._state_lock:
                self._recovering = False

    def _stopped(self) -> None:
        """The icon is gone; a window hidden on purpose must come back unless this is a stop."""
        with self._state_lock:
            self.ready.clear()
            must_restore = self._hidden and not self._stop.is_set() and not self.background.shutdown.is_set()
            self._idle.set()
        if must_restore:
            if self.background.window is None:
                self.background.exit_launcher(owner=False)
            else:
                self._show_or_exit(self.background.window)

    # Platform half.
    def attach_native(self, window) -> None:
        raise NotImplementedError

    def attach_app(self) -> None:
        """App-level quit requests before the main window exists (macOS Cmd+Q, Dock Quit, logout); none elsewhere."""

    def _launch(self) -> bool:
        raise NotImplementedError

    def _dispose(self, wait: float) -> None:
        pass

    def _shown(self) -> None:
        pass

    def notify(self, title: str, body: str, sound: bool = True) -> bool:
        """Show a native banner for an alert; False when there is certainly none (the caller plays the sound)."""
        return False

    def set_status(self, text: str) -> None:
        pass

    def confirm(self, window, title: str, message: str) -> bool:
        return bool(window.create_confirmation_dialog(title, message))


def _request_captured_stops(child, notes: list) -> None:
    """Panic's stop requests for what this launcher itself started: its server's tree, then its bootstrap commands. Each
    is asked whatever became of the other; ``notes`` takes the lines to log later."""
    try:
        proc, job = child()
        if proc is not None and proc.poll() is None:
            from ouroboros.platform_layer import IS_WINDOWS, kill_process_tree, request_process_tree_kill

            if IS_WINDOWS:
                stopped = request_process_tree_kill(proc, job_handle=job)
                notes.append((f"Panic captured server stop: {stopped}", None))
            else:
                # Capture descendants before server exit orphans workers' separate-session children.
                kill_process_tree(proc)
    except Exception as exc:
        notes.append(("Captured server stop request failed; installation Panic continues.", exc))
    finally:  # the bootstrap requests too, before the coordinator: a frozen POSIX child has no guardian (#5015)
        try:
            from ouroboros.launcher_bootstrap import stop_bootstrap_commands

            notes.append((f"Bootstrap stop requests: {stop_bootstrap_commands()}", None))
        except Exception as exc:
            notes.append(("Bootstrap stop request failed; installation Panic continues.", exc))


def _panic_placed(path) -> tuple:
    """The file at Panic's name: its inode, the whole second it was written and whether it holds anything; () for none."""
    try:
        entry = os.lstat(path)
    except OSError:
        return ()
    return entry.st_ino, int(entry.st_mtime), entry.st_size > 0


def watch_saved_panic(shutdown, child, exiting, lifecycle) -> threading.Thread:
    """Android's launcher has no window or tray to press Panic in: it carries out one that reaches it as its saved input.
    Stop saves that (``android/bootstrap/core-control``) before it asks the core, which may still be starting, or hang.

    Every such input is a new file at the one name; boot only empties the one it received, in place. So a file other
    than the one that stood when Start was pressed (``OUROBOROS_PANIC_AT_START``) is a Panic pressed since, received or
    not. A server that took it itself ends within the grace, and this launcher by it; else the stop here is a tray
    Panic's, with this launcher's own exit code. ``child``: its server's Popen and Job; ``exiting``: which thread owns
    the Panic exit; ``lifecycle``: the thread that starts its servers, None before the first."""
    from ouroboros.config import DATA_DIR
    from ouroboros.installation_stop import panic_input_path
    from ouroboros.server_control import _bounded, execute_panic_stop, panic_input_stands

    path = panic_input_path(DATA_DIR)
    pressed = os.environ.get("OUROBOROS_PANIC_AT_START", "")  # empty: nobody could tell, so this looks itself
    named = re.fullmatch(r"(\d+) (\d+)", pressed)
    stood = () if pressed == "none" else (int(named[1]), int(named[2]), True) if named else _panic_placed(path)

    def pressed_since() -> bool:
        now = _panic_placed(path)
        return bool(now) and (not stood or now[0] != stood[0] or now[2] and now[1] != stood[1])

    def serving() -> bool:
        server = child()[0]
        return server is not None and server.poll() is None

    def run() -> None:
        while not pressed_since():
            if shutdown.wait(1.0):
                return
        if served := serving():
            shutdown.wait(SAVED_PANIC_GRACE_SEC)
        if not exiting.claim():
            return
        shutdown.set()
        notes = [("Saved Panic: this launcher stops the installation.", None)]
        _request_captured_stops(child, notes)
        if not served and (starting := lifecycle()) and starting.is_alive():
            starting.join(CAPTURED_STOP_WAIT_SEC)  # it may build the phone's app: at that latch it ends the build, then itself
        if (standing := _panic_placed(path)) and standing[2]:  # saved again, it would stop a Start pressed meanwhile
            panic_input_stands(DATA_DIR)
        _bounded(lambda: [log.error(line, exc_info=exc) for line, exc in notes], 0.5)
        execute_panic_stop(None, data_dir=DATA_DIR, panic_exit_code=0, log=log)

    watch = threading.Thread(target=run, name="ouroboros-saved-panic", daemon=True)
    watch.start()
    return watch


class Background:
    """The desktop window's close policy, its indicator (None where there is none) and the way back."""

    def __init__(self, exit_launcher, read_port, shutdown_event, *, panic_child=lambda: (None, None),
                 owner_exit=None, panic_exiting=None) -> None:
        cls = indicator_class()
        self._close = exit_launcher  # the launcher's close body: stop the agent, clean up, ``leave``
        self._closing = False  # that body runs now, on the one closer thread
        self._owner_late = False  # an owner's exit met that running body: it decides Quit again before it ends
        self._sealed = False  # the terminal exit made its last Quit decision: no exit is admitted after it
        self._admitted = False  # an exit reached the close body, which decides Quit (``ended_before_main``)
        self._closer_lock = threading.Lock()
        self._setup_notice = None  # the live pre-main window and its readiness-bound close request
        self._terminal = threading.Lock()  # orders the ordinary exit against an accepted Panic; held for no I/O
        try:  # the data folder's real path, pinned now: never resolved on Panic's path (#5015)
            from ouroboros.config import DATA_DIR
            from ouroboros.server_control import pin_panic_root

            pin_panic_root(DATA_DIR)
        except Exception:
            log.debug("Panic data folder unresolved at start", exc_info=True)
        self.read_port = read_port
        self.panic_child = panic_child  # snapshot of this launcher's Popen and optional Job, not a PID scan
        self.shutdown = shutdown_event
        self.quit = threading.Event()  # a quit request: never asked, never cancelled
        self.app_quit = threading.Event()  # AppKit's terminate before the main window waits for this process's exit
        self.owner_exit = owner_exit or threading.Event()  # set when an owner gesture, not a lost UI, exits
        self.panic = threading.Event()
        self.panic_exiting = panic_exiting or threading.Event()  # the lifecycle's Panic exit owns the process (#5015)
        self.window = None
        self.stopped = ""  # the indicator's line once the crash fuse ended a server that served (#5185)
        self.native_ready = False
        self.indicator = cls(self) if cls is not None else None
        self.appearance = NativeAppearance()  # the window's caption tint follows its page (Windows)
        self.chrome = WindowChrome()  # the main window's title bar follows its document (macOS)
        self.zoom = PageZoom(on_changed=lambda: self.chrome.zoom_changed())  # the owner's Interface size here
        self.notifications = native_notifier(self.open_notification, self.indicator)
        self._asking = threading.Lock()
        self._poller = None
        # An open request (a second launch) can arrive during the boot, before the window exists: it is
        # kept until pywebview's ``shown`` and cancels a quiet start. Re-entrant: a POSIX signal handler
        # runs on the thread that may hold it.
        self._opening = threading.RLock()
        self._open_pending = False
        self._can_show = False

    def listen(self, lock_path) -> "Background":
        """A manual second launch shows this window: a kernel event on Windows, SIGURG elsewhere.

        Installed right after the single-instance lock, before the boot; a request that comes
        before the window can be shown is kept (``show_window``)."""
        try:
            if sys.platform == "win32":
                from ouroboros.launcher_tray import listen_for_activation
                listen_for_activation(lock_path, self.show_window, self.shutdown)
            elif sys.platform == "darwin":
                from PyObjCTools import MachSignals  # wakes the run loop; a Python handler waits for bytecode
                MachSignals.signal(signal.SIGURG, lambda *_: self.show_window())
            else:
                signal.signal(signal.SIGURG, lambda *_: self.show_window())
        except Exception:
            log.warning("A second launch cannot show this window on this host.", exc_info=True)
        if self.indicator is not None and self.indicator.carries_notifications:
            self._indicator_up()  # Windows: after the PID lock/runtime preparation, before long bootstrap
        return self

    def start_hidden(self, intent: str) -> bool:
        """Quiet start (D3): an automatic launch starts hidden only with both checkboxes on, sign-in startup as
        the OS reports it and background; ``run`` shows it if no icon comes up. Any other state, a failed
        read, or a manual launch that asked for the window during the boot shows it."""
        with self._opening:
            if self._open_pending:
                return False
        hidden = (self.indicator is not None and intent == "automatic" and keep_running_choice() == "true"
                  and signin_startup_on(self.read_port()))
        if hidden:
            self.indicator.begin_hidden()
        return hidden

    def attach(self, window):
        self.window = window
        self.appearance.attach(window)  # every window, indicator or not: its own before_show and close
        self.chrome.attach(window)
        self.zoom.attach(window)
        window.events.closing += self.closing
        window.events.shown += self._window_shown  # set for a hidden window too (pywebview 5.4)
        if self.indicator is not None:
            window.events.before_show += self._attach_native
        return window

    def attach_setup(self, window):
        """A Git-setup, onboarding or Startup Failed window: the app's Quit is this launcher's Quit (``request_quit``),
        while the window's own close keeps its meaning (no ``closing`` policy, no ``native_ready``)."""
        if self.indicator is not None:
            window.events.before_show += self._attach_app
        return window

    @contextmanager
    def pre_main_window(self, create, windows, *, startup_failed=False):
        """Own the window through its GUI loop. Only Startup Failed may follow its own shutdown latch."""
        closer = None
        with self._closer_lock:
            if not (self._admitted or self.quit.is_set() or self.panic.is_set() or self.panic_exiting.is_set()
                    or (self.shutdown.is_set() and not startup_failed)):
                # create_window registers a Python window; the native loop starts outside the lock.
                self._setup_notice = closer = PreMainClose(create(), windows, self._closer_lock)
        try:
            yield (closer.window, closer.close) if closer is not None else (None, None)
        finally:
            with self._closer_lock:
                if self._setup_notice is closer:
                    self._setup_notice = None

    def create_main_window(self, create):
        """Order Python-window publication against Quit, without holding a lock in the native loop or Panic."""
        with self._closer_lock:
            if not (self._admitted or self.shutdown.is_set() or self.panic.is_set() or self.panic_exiting.is_set()):
                return create()  # only registers the window; the caller publishes it before returning

    def quit_app(self) -> None:
        """AppKit's terminate before the main window (Cmd+Q, Dock Quit, logout), answered ``NSTerminateLater``: the
        owner's Quit, whose startup close body ends the process (``end_setup``); that exit answers AppKit, so a
        logout goes on, as the main window's closer answers it through ``leave``."""
        self.app_quit.set()  # before the body is admitted: it reads this at its end
        self.request_quit()

    def end_setup(self, release_lock, windows) -> None:
        """A startup close body's end, after its stops. A pending AppKit terminate is answered by this process's exit
        (``leave``: lock, then exit); destroying the windows first would stop pywebview's loop (``app.stop_``,
        ``abortModal``) inside AppKit's wait. Otherwise, or under an accepted Panic, the setup windows close so
        their ``webview.start`` returns to main."""
        if self.app_quit.is_set():
            self.leave(release_lock)  # returns only when an accepted Panic owns the exit
        notice = self._setup_notice
        for window in list(windows):
            if notice is not None and notice.window is window:
                notice.quit_when_ready()
            else:
                window.destroy()

    def _attach_app(self) -> None:
        try:
            self.indicator.attach_app()
        except Exception:
            log.warning("App quit hooks unavailable before the main window: an app quit there is no Quit.",
                        exc_info=True)

    def run(self) -> None:
        """``webview.start(func=...)``: keep Windows' early icon; start other indicators for background."""
        if self.indicator is None or (not self.indicator.carries_notifications and keep_running_choice() != "true"
                                      and not self.indicator.hidden):
            return
        self._indicator_up()  # the state poller starts only once the icon is visible
        if self.indicator.hidden:
            self.indicator.show_if_unavailable(self.window)

    def closing(self):
        """pywebview ``closing``; False keeps the window (hidden, asking, or quitting through the closer)."""
        if self.quit.is_set():
            return self.exit_launcher()  # an explicit Quit (Cmd+Q, the indicator's, sign-out) is the owner's
        if self.indicator is None or not self.native_ready:  # no close hooks: closing exits, Quit unless kept
            return self.exit_launcher(owner=keep_running_choice() != "true")
        if self.indicator.decides_natively:
            return None  # Windows: its FormClosing handler holds the close reason
        return self.window_closed()

    def exit_launcher(self, *, owner: bool = True):
        """Quit: latch shutdown now and run the close body, off the calling UI/STA thread and never twice
        at once. False: the caller's window and event loop stay, so Panic keeps its ingress until the
        body's exit. A body that returned without exiting (a startup close) lets a later quit run it again.
        ``owner=False``: no owner Quit, only a window or indicator lost or a hide failed. An owner's exit is
        marked and admitted in one step, so a running body reads it at its last decision (``_run_close``, ``leave``);
        once ``leave`` made that decision, this exit is already leaving and admits none."""
        with self._closer_lock:
            if self._sealed:
                return False
            if owner:
                self.owner_exit.set()
            self.shutdown.set()
            self._admitted = True
            if self._closing:
                self._owner_late |= owner
                return False
            self._closing = True
        try:  # not a daemon: a main() that returns meanwhile still lets the body finish its stop
            threading.Thread(target=self._run_close, name="ouroboros-quit", daemon=False).start()
        except RuntimeError:
            self._run_close()  # thread admission failure cannot turn the owner's quit into a no-op
        return False

    def _run_close(self) -> None:
        done = False
        try:
            while not done:  # a body that returned (a startup close) runs again for an owner's exit it met
                self._close()
                with self._closer_lock:
                    done = not self._owner_late or self.panic.is_set()
                    self._owner_late, self._closing = False, not done
        finally:
            if not done:  # the body raised: a later quit may run it again
                with self._closer_lock:
                    self._closing = self._owner_late = False

    def panic_owns_exit(self) -> bool:
        """True once this launcher's own Panic was accepted: its non-daemon coordinator persists and exits, so the
        caller returns. The lifecycle's Panic exit owns the process too: this thread never returns over it
        (``yield_to_panic_exit``)."""
        yield_to_panic_exit(self.panic_exiting, self)
        return self.panic.is_set()

    def leave(self, release_lock, code: int = 0, *, decide=lambda: None) -> None:
        """The close body's terminal exit: make the Quit decision (``decide``: Quit's engine stop, ``"not_requested"``
        without one) while the icon and its Panic stay, remove the icon, release the lock, then exit, unless an accepted
        Panic owns persistence and the exit (decided under Panic's acceptance lock). An owner's exit the first decision
        met, until the icon is gone, is decided again, at most once, since a stop is final; the last decision and the
        end of admission are one step under the closer lock, none is admitted after it. No lock is held for the
        icon's removal or the engine stop."""
        made = []  # this exit's decisions, True for a stop

        def decided(removed: bool) -> None:
            while not self.panic_owns_exit():
                with self._closer_lock:
                    owed = not made or (self._owner_late and not made[-1] and len(made) < 2)
                    self._owner_late = False
                    if not owed:
                        self._sealed = removed or made[-1] or len(made) == 2
                        return
                made.append(decide() != "not_requested")

        def last_decision_then_release() -> None:
            decided(removed=True)  # an owner's exit that met the icon's removal
            release_lock()

        decided(removed=False)
        stop_tray_before_exit(last_decision_then_release)
        with self._terminal:
            if not (self.panic.is_set() or self.panic_exiting.is_set()):
                os._exit(code)
        yield_to_panic_exit(self.panic_exiting, self)  # no wait under the lock Panic's acceptance takes
        with self._closer_lock:  # Panic owns the exit: this one did not leave, so admission is no longer closed
            self._sealed = False

    def ended_before_main(self, decide) -> None:
        """A pre-main window whose close ends the app returned its loop: with no exit admitted, the owner closed it,
        a Quit by ``closing``'s rule without close hooks (unless keep-running is saved), then ``decide`` (Quit's engine
        stop). An admitted exit's body decided already; an accepted Panic owns the exit, so nothing waits here, and
        the lifecycle's Panic exit is never returned over."""
        yield_to_panic_exit(self.panic_exiting, self)
        owner = keep_running_choice() != "true"
        with self._closer_lock:
            if self._admitted or self.panic.is_set():
                return
            if owner:
                self.owner_exit.set()
        decide()

    def window_closed(self):
        """The owner closed the window (never a quit request). False cancels the close."""
        choice = keep_running_choice()
        if choice == "" and not self.stopped:  # a stopped server's window closes as a terminal notice
            if self._asking.acquire(blocking=False):
                threading.Thread(target=self._ask, name="ouroboros-background-consent", daemon=True).start()
            return False
        return self._close_with_choice(choice == "true")

    def _close_with_choice(self, keep: bool):
        if keep and not self.stopped and self._indicator_up() and not self.stopped:
            if self.indicator.hide_on_close(self.window) and not self.stopped:
                return False
        return self.exit_launcher(owner=not keep)  # a failed hide or stopped window keeps the chosen engine policy

    def request_quit(self) -> None:
        """The indicator's Quit: a plain exit; no Panic flag, sign-in startup untouched. Returns at once."""
        self.shutdown.set()
        self.quit.set()
        self.exit_launcher()

    def request_panic(self, ingress="launcher_tray") -> None:
        """Latch this launcher closed, start the stop's coordinator, start saving the stop for the next start, request
        captured stops, then record and log; the coordinator persists and exits.

        No callback registration, server port, HTTP request or reconnect is needed.
        The upstream emergency coordinator owns installation custody and hard exit.
        Accepted under the terminal lock, the one every exit decides under (``leave``, ``end_process``), and refused
        once a POSIX handoff's exec was decided (``_SourceHandoff.commit``): an accepted Panic is never cut or replaced.
        Between the latch and the coordinator (or its inline run) nothing logs or waits on disk or a lock; it waits
        for the captured stop requests, bounded; the log lines come last, bounded: a stalled log holds no stop (#5015).
        """
        from ouroboros.launcher_bootstrap import source_handoff

        with self._terminal:  # the handoff's claim: never with Popen; refused once an exec of the checkout's launcher
            if self.panic.is_set() or not source_handoff.claim_stop():  # was decided: that launcher's Panic stops it
                return
            self.panic.set()
        self.shutdown.set()
        self.quit.set()
        walked, notes = threading.Event(), []  # notes: (line, exception), logged last
        from ouroboros.config import DATA_DIR

        def stop() -> None:  # after the captured stops: the census could end the server before its tree is captured
            walked.wait(CAPTURED_STOP_WAIT_SEC)
            from ouroboros.server_control import execute_panic_stop

            execute_panic_stop(None, data_dir=DATA_DIR, panic_exit_code=PANIC_EXIT_CODE, log=log)

        try:  # A main() returning at the shutdown latch must not lose the stop marker.
            threading.Thread(target=stop, name="ouroboros-indicator-panic", daemon=False).start()
            inline = None
        except RuntimeError:  # run below, after the stop requests: with no thread its own requests start nothing
            inline = stop
        from ouroboros.server_control import _bounded, publish_panic_input

        try:  # on its own thread; nothing here waits for it, a second press waits for this one (#5015)
            publish_panic_input(DATA_DIR)
        except Exception as exc:
            notes.append(("Panic input publication unavailable; installation Panic continues.", exc))
        try:
            _request_captured_stops(self.panic_child, notes)
        finally:
            walked.set()
        if inline is not None:
            inline()  # never returns: thread admission failure cannot turn the owner gesture into a no-op
        request_tray_cleanup()
        try:  # its own sidecar records it, a thread start that never waits (#5015)
            from ouroboros.panic_source import record_source

            record_source(DATA_DIR, ingress=ingress, owner_surface="owner", receiver_is_server=False,
                          peer={"pid": os.getpid(), "ppid": os.getppid(),
                                "executable": sys.executable[:2048], "command": str(sys.argv)[:2048]})
        except Exception as exc:
            notes.append(("Launcher Panic source evidence unavailable", exc))
        _bounded(lambda: [log.error(line, exc_info=exc) for line, exc in notes], 0.5)

    def show_window(self) -> None:
        """Open the window: the icon or its Open, a banner, the Dock, a second launch.

        Before pywebview has shown the window (hidden or not) the request is kept, never dropped. On macOS a request
        from another thread (a notification click, the boot's kept one) opens in a main-thread turn, the thread every
        close is decided and hidden on: the open comes wholly before or after a hide, never between its steps."""
        with self._opening:
            if not self._can_show:
                self._open_pending = True
                return
        if _MACOS and threading.current_thread() is not threading.main_thread():
            try:
                from PyObjCTools import AppHelper

                AppHelper.callAfter(self._open)
                return
            except Exception:
                log.warning("The main thread cannot take the open; opening from here.", exc_info=True)
        self._open()

    def _open(self) -> None:
        self.chrome.keep()  # a close still waiting for full screen to end hides nothing
        if self.indicator is not None:
            self.indicator.restore(self.window)
            return
        try:
            self.window.show()
        except Exception:
            log.warning("Could not show the window.", exc_info=True)

    def attention(self, sound: bool = True, title: str = "", body: str = "", cue_when_visible: bool = True) -> dict:
        """The bridge's alert cue (D7): never raises a window the owner hid on purpose, or one a close is taking out
        of full screen to hide (``WindowChrome.hiding``; only an open cancels that close). A page that
        will show its own browser banner asks first with ``cue_when_visible=False``: a visible
        window then gets nothing from here (that banner owns the sound) and answers "visible"."""
        if self.indicator is not None and (self.indicator.hidden or self.chrome.hiding):
            banner = self.indicator.notify(title or "Ouroboros", body or "Something needs your attention.",
                                           bool(sound))
            cue = request_native_attention(None, sound=bool(sound) and not banner)
            return {"ok": bool(banner or cue.get("ok")), "status": "background", "banner": bool(banner),
                    "sound_played": bool(cue.get("sound_played"))}
        if not cue_when_visible:
            return {"ok": False, "status": "visible"}
        return request_native_attention(self.window.show if self.window is not None else None, sound=bool(sound))

    def open_notification(self, token: str) -> None:
        """A system notification was clicked: open the window as it was left, then hand the page the
        token it chose; the page maps it to the source (an unknown token after a reload only opens)."""
        self.show_window()
        if not token or self.window is None:
            return
        try:
            self.window.evaluate_js(f"window.ouroNotifications && window.ouroNotifications.activate({json.dumps(token)})")
        except Exception:
            log.warning("The page could not be told which notification was clicked; the window is open.", exc_info=True)

    def _window_shown(self) -> None:
        """pywebview ``shown``: from now on a request opens the window; one kept since the boot does so now."""
        with self._opening:
            self._can_show = True
            pending, self._open_pending = self._open_pending, False
        if pending:
            self.show_window()

    def _attach_native(self) -> None:
        try:
            self.indicator.attach_native(self.window)
            self.native_ready = True
        except Exception:
            log.warning("Window close hooks unavailable; closing the window quits.", exc_info=True)

    def _indicator_up(self) -> bool:
        if not self.indicator.ready.is_set():
            if not self.indicator.start() or not self.indicator.ready.wait(INDICATOR_WAIT_SEC):
                log.warning("Background indicator did not appear; closing the window quits.")
                return False
            self._watch()
        return True

    def _ask(self) -> None:
        try:
            try:
                keep = bool(self.indicator.confirm(self.window, CONSENT_TITLE, CONSENT_MESSAGE))
            except Exception:
                log.error("The background question could not be shown; quitting as before.", exc_info=True)
                self.exit_launcher(owner=False)  # the owner's answer is unknown: no engine stop on a guess
                return
            try:
                set_keep_running(keep)
            except Exception:
                log.warning("Could not save the background choice; it applies to this close only.", exc_info=True)
            if not self.quit.is_set():
                self._close_with_choice(keep)
        finally:
            self._asking.release()

    def _watch(self) -> None:
        if self._poller is None or not self._poller.is_alive():
            self._poller = threading.Thread(target=self._poll, name="ouroboros-indicator-status", daemon=True)
            self._poller.start()

    def _poll(self) -> None:
        while self.indicator.ready.is_set() and not self.shutdown.is_set():
            if (not self.indicator.carries_notifications and keep_running_choice() != "true"
                    and self.indicator.stop_if_visible()):
                return  # the owner turned background off: no icon while the window is visible
            line = self.stopped or ("Ouroboros: starting" if self.window is None else status_line(self.read_port()))
            self.indicator.set_status(self.stopped or line)  # the fuse may have tripped during the status read
            if self.shutdown.wait(STATUS_POLL_SEC):
                return


def request_panic_consciousness_start(port: int, confirm_fn, send_stdin) -> dict:
    """Read the server's passive post-Panic switch preview, ask one native OS confirmation dialog, and write
    ``panic_start <basis>`` to the private launcher->server stdin pipe. Reports pipe submission, not outcome."""
    if not port:
        return {"submitted": False, "error": "The local server is restarting; try again in a moment."}
    try:
        with open_url(f"http://127.0.0.1:{int(port)}/api/consciousness?switch=on", timeout=15) as resp:
            preview = json.loads(resp.read().decode("utf-8") or "{}")
    except (OSError, ValueError) as exc:
        return {"submitted": False, "error": f"Could not read the consciousness preview from the local server: {exc}"}
    lines = ([str(line) for line in (preview.get("lines") or ()) if isinstance(line, str) and line.strip()]
             if isinstance(preview, dict) else [])
    after_panic = preview.get("after_panic") if isinstance(preview, dict) else None
    why = after_panic.get("why") if isinstance(after_panic, dict) else None
    if why not in ("panic", "unknown", "held"):
        return {"submitted": False, "reason": "not_after_panic", "error": "No post-Panic consciousness action is pending."}
    basis = str(after_panic.get("basis") or "")
    if not lines or len(basis) != 32 or any(ch not in "0123456789abcdef" for ch in basis):
        return {"submitted": False, "error": "Consciousness state could not be read; nothing was sent."}
    title = "Allow wakes to resume Panic-stopped tasks?" if why == "held" else "Turn on consciousness?"
    if not confirm_fn(title, "\n\n".join(lines)):
        return {"submitted": False, "cancelled": True}
    if not send_stdin(f"panic_start {basis}\n".encode("ascii")):
        return {"submitted": False, "error": "The desktop shell could not send the confirmation to the local server; "
                                             "nothing was sent."}
    return {"submitted": True, "confirmed": False}


class DesktopApi(DesktopHostingApproval):
    """Alerts, shell facts, emergency stop, hosting approval. A page feature-detects each method per call: a launcher
    built before one of them simply lacks it (the page then falls back and says so, DESIGN §9)."""

    _background = None  # set by the inheriting MainApi; a leading underscore keeps it off the bridge
    _shell_facts = {}  # installed seed and loaded source, supplied by launcher.MainApi

    def panic_stop(self) -> dict:
        """Independent desktop emergency door; no server or reconnect dependency. ``stopping`` with ``persisted``
        once the stop is saved for the next start, else ``unconfirmed``: the stop runs either way. A page treats a
        ``stopping`` without ``persisted`` (an older launcher's) as unconfirmed (#5015)."""
        self._background.request_panic("desktop_bridge")
        from ouroboros.config import DATA_DIR
        from ouroboros.server_control import PANIC_ACK_BOUND_SEC, panic_input_written

        if panic_input_written(PANIC_ACK_BOUND_SEC, DATA_DIR):
            return {"status": "stopping", "persisted": True}
        return {"status": "unconfirmed"}

    def request_attention(self, sound: bool = True, title: str = "", body: str = "", cue_when_visible: bool = True) -> dict:
        return self._background.attention(bool(sound), str(title or ""), str(body or ""), bool(cue_when_visible))

    notify_owner = request_attention  # newer pages send the alert text; older launchers lack this name

    def set_native_appearance(self, theme: str = "", page: float | None = None, sequence: int | None = None) -> dict:
        """The page's painted palette for this window's native caption; the newest request wins."""
        return self._background.appearance.request(theme, page, sequence)

    def set_interface_size(self, percent: int = 100, page: float | None = None, sequence: int | None = None) -> dict:
        """The owner's Interface size for this window, in percent (Settings → Appearance, ⌘/Ctrl + − 0); the newest
        request wins, and the next window opens at it."""
        return self._background.zoom.request(percent, page, sequence)

    def shell_info(self) -> dict:
        """Installed bundle and loaded shell are separate facts; capabilities are read from this process."""
        from ouroboros.launcher_context_report import webview2_renderer

        return {"shell_version": _SHELL_VERSION, **self._shell_facts, "persistent_storage": PERSISTENT_WEBVIEW_STORAGE,
                "native_notifications": self._notifier_answer("status"), "interface_size": self._zoom_info(),
                "panic_consciousness_confirm": callable(getattr(self, "request_panic_consciousness_start", None)),
                "local_context_archive": webview2_renderer(sys.modules.get("webview"))}

    def open_local_context_report(self) -> dict:
        """Open the separate offline viewer; the ordinary page gets only its window status."""
        from ouroboros.config import DATA_DIR, REPO_DIR
        from ouroboros.launcher_context_report import open_local_report

        return open_local_report(sys.modules.get("webview"), DATA_DIR, REPO_DIR / "web" / "context-report.html")

    def _zoom_info(self) -> dict:
        zoom = getattr(self._background, "zoom", None)
        return zoom.info() if zoom is not None else {"supported": False}

    def request_native_notifications(self) -> dict:
        """The system's one permission question. The page asks it only from the owner's own gesture
        (switching notifications on, the Test button); a notification never does."""
        return self._notifier_answer("ask")

    def show_native_notification(self, title: str = "", body: str = "", sound: bool = True, token: str = "") -> dict:
        """One system notification: ``submitted`` (the system took it and owns its sound: no page tone),
        ``unknown`` (handed over, unanswered: it may still appear, so the page adds nothing) or a typed
        refusal on which the page falls back."""
        notifier = getattr(self._background, "notifications", None)
        if notifier is None:
            return refused(platform_name(), UNAVAILABLE, "no_platform_adapter")
        return notifier.notify(str(title or ""), str(body or ""), bool(sound), str(token or ""))

    def _notifier_answer(self, method: str) -> dict:
        notifier = getattr(self._background, "notifications", None)
        if notifier is None:
            return capability(platform_name(), UNAVAILABLE, "no_platform_adapter")
        return getattr(notifier, method)()
