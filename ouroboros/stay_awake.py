"""Asking this computer not to fall asleep by itself while Ouroboros has unfinished work.

A process holds at most one request, named so that the system's own list says who asks (``pmset -g assertions``,
``powercfg /requests``). The screen still goes dark; a closed lid, the Sleep command and an empty battery still put the
computer to sleep. A request ends with its process and at most ``TERM_SEC`` after its last renewal, so a stuck server
lets the computer go. The server's 20 s duty decides when to ask (``supervisor/unfinished_work.py``); the launcher asks
once at each restart, because the old server's request ended with it.

macOS, Windows and a GNOME session are asked. No other Linux desktop is, nor a server, which does not fall asleep, nor
the computer under a container, which may and cannot be reached from inside. A Windows laptop with Modern Standby ends every such request on battery five minutes after its own sleep
time. ``unattended_fact`` tells the mind what holds here.
"""

from __future__ import annotations

import logging
import os
import pathlib
import select
import shutil
import subprocess
import sys
import threading
import time
from typing import Callable, Optional, Tuple

log = logging.getLogger(__name__)

NAME = "Ouroboros has unfinished work"
TERM_SEC = 600.0  # what an unrenewed request still holds: a restart with its dependency install, or a stuck server
_SUPPLIES = pathlib.Path("/sys/class/power_supply")

_lock = threading.Lock()
_held: Optional[Tuple[float, Callable[[], None]]] = None  # when it was asked, and how to let go
_refused = False


def supported() -> bool:
    """Whether this computer can be asked at all."""
    if sys.platform in ("darwin", "win32"):
        return True
    from ouroboros.platform_layer import is_container_env

    return ("GNOME" in os.environ.get("XDG_CURRENT_DESKTOP", "").upper().split(":")
            and not is_container_env() and shutil.which("gnome-session-inhibit") is not None)


def hold() -> None:
    """Ask, or renew a request past half its term; the older one goes only after the newer one stands. Never raises,
    and asks nothing of a system that is not asked."""
    global _held, _refused
    if not supported():
        return
    with _lock:
        if _held is not None and time.monotonic() - _held[0] < TERM_SEC / 2:
            return
        try:
            release = _expiring(_ask())
        except Exception:
            log.log(logging.DEBUG if _refused else logging.WARNING, "This computer did not take the request to stay awake",
                    exc_info=True)
            _refused = True
            return
        _refused = False
        older, _held = _held, (time.monotonic(), release)
    if older is not None:
        older[1]()


def let_go() -> None:
    """The computer may fall asleep as it is set to."""
    global _held
    with _lock:
        older, _held = _held, None
    if older is not None:
        older[1]()


def _expiring(release: Callable[[], None]) -> Callable[[], None]:
    """``release``, once: when called, or by itself after ``TERM_SEC``."""
    once = threading.Lock()

    def end() -> None:
        if once.acquire(blocking=False):
            timer.cancel()
            try:
                release()
            except Exception:
                log.warning("The request to stay awake was not withdrawn", exc_info=True)

    timer = threading.Timer(TERM_SEC, end)
    timer.daemon = True
    try:
        timer.start()
    except RuntimeError:  # no thread to be had: a request nothing would end is not kept
        end()
        raise
    return end


def _ask() -> Callable[[], None]:
    """Place one request; the call that withdraws it. Raises OSError when the system refuses."""
    if sys.platform == "darwin":
        from ouroboros.platform_darwin_abi import hold_idle_sleep

        return hold_idle_sleep(NAME, TERM_SEC)
    if sys.platform == "win32":
        from ouroboros.platform_layer import hold_idle_sleep

        return hold_idle_sleep(NAME)
    # The session keeps the request while its command runs, and ``cat`` runs until this end of the pipe closes.
    child = subprocess.Popen(["gnome-session-inhibit", "--app-id", "ouroboros", "--inhibit", "suspend", "--reason", NAME, "cat"],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)

    def release() -> None:
        child.stdin.close()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=5)
        child.stdout.close()

    try:  # the session is asked before ``cat`` starts: a byte it echoes proves that the request stands
        child.stdin.write(b"\n")
        answer = select.poll()
        answer.register(child.stdout, select.POLLIN)
        if not (answer.poll(10_000) and child.stdout.read(1)):
            raise OSError("the GNOME session did not take the request")
    except BaseException:
        release()
        raise
    return release


def on_mains() -> Optional[bool]:
    """Whether the computer runs from mains power: True without a battery, None when the system does not say."""
    try:
        if sys.platform == "darwin":
            from ouroboros.platform_darwin_abi import on_mains as read
        elif sys.platform == "win32":
            from ouroboros.platform_layer import on_mains as read
        else:
            read = _linux_on_mains
        return read()
    except Exception:
        log.debug("Power supply unreadable", exc_info=True)
        return None


def _linux_on_mains() -> Optional[bool]:
    def fact(supply: pathlib.Path, name: str) -> str:
        path = supply / name
        return path.read_text(encoding="utf-8").strip() if path.is_file() else ""

    # A mouse's battery and a phone's own port power no computer.
    supplies = [supply for supply in (_SUPPLIES.iterdir() if _SUPPLIES.is_dir() else ()) if fact(supply, "scope") != "Device"]
    batteries = {fact(supply, "status") for supply in supplies if fact(supply, "type") == "Battery"}
    if not batteries:
        return True
    adapters = {fact(supply, "online") for supply in supplies if fact(supply, "type") not in ("Battery", "")} - {""}
    if adapters:
        return adapters != {"0"}
    return False if "Discharging" in batteries else True if "Charging" in batteries else None


# A one-time hour the mind named (a schedule, its own next wake), kept: its receipt says so (owner, 23.12.2026).
UNTIL_THEN = (" On mains power this computer is asked not to fall asleep until then; if that is long, tell your human so. "
              "A closed lid still puts it to sleep; keep_awake=false lets it sleep.")


def unattended_fact() -> str:
    """What a work left alone for hours meets on this computer: the mind's own words to its human start from it
    (``context.py`` ``runtime_env.unattended``, beside ``autostart``). Where this module asks nobody, no code can tell a
    server from a laptop, so the sentence names both; the mind may still ask by its own hand (KDE, a phone)."""
    from ouroboros.platform_layer import is_container_env

    if not supported():
        return (f"Nothing keeps {'the computer under this container' if is_container_env() else 'this computer'} awake. "
                "A server never sleeps by itself; a PC, laptop or phone may, and work waits.")
    power = {True: "mains", False: "battery"}.get(on_mains(), "unknown")
    return ("This computer stays awake while work runs; for a one-time hour or keep_awake schedule, only on mains "
            f"(now: {power}). A closed lid, Sleep or reboot stops it; after a reboot I start only with autostart on."
            + (" On battery some Windows laptops sleep anyway." if sys.platform == "win32" else ""))
