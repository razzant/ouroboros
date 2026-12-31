"""First-run onboarding as the desktop launcher presents it.

Setup has no window of its own: the gateway starts first, then the one main window opens on the page that
shows setup (``first_run_page``). That core can be older than this launcher (a preserved checkout): one without
``/onboarding`` keeps its setup in its own main page, and one serving neither page gets a readable notice, never
its 404.
"""

from __future__ import annotations

import http.client
import logging
import sys
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import replace

from ouroboros import config as _config
from ouroboros.config import (
    apply_settings_to_env as _apply_settings_to_env,
    load_settings,
)
from ouroboros.desktop_renderer import MAIN_FACE, Face
from ouroboros.launcher_window_chrome import paint_room
from ouroboros.server_runtime import apply_runtime_provider_defaults, has_startup_ready_provider, start_settings
from ouroboros.standalone_page import window_page

# The launcher's own logger: these lines belong in launcher.log next to the
# startup sequence they are part of.
log = logging.getLogger("launcher")

# A transport bound for one local answer, never a verdict: no answer is not absence.
_PROBE_TIMEOUT_SEC = 5
_SetupEndpointReader = Callable[[], tuple[int, object] | None]

# Launcher dialogs stay English; launcher.log keeps the answers behind them.
_RELOAD_MAIN = ("Reload the main page?", "This core opens setup on its main page if setup is needed. "
                                        "Reloading discards unsaved entries in this window.")
_NO_SETUP = ("Setup cannot open", "The local Ouroboros server answered, but neither the setup page nor the main "
             "page was found.", "Before reopening Ouroboros, check that its repository contains web/index.html. "
             "See logs/launcher.log in the Ouroboros data directory for details. Keep the repository and data "
             "directory in place.")
SETUP_FACE = replace(MAIN_FACE, path="/onboarding")  # the main window, opened on the setup page itself


def _answer(port: int, method: str, path: str) -> int | None:
    """The status the core on loopback ``port`` gives ``method path``; None without an answer.
    Plain ``http.client`` follows no redirect and takes no proxy: the answer is the core's own."""
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=_PROBE_TIMEOUT_SEC)
    try:
        connection.request(method, path)
        return connection.getresponse().status
    except (OSError, http.client.HTTPException):
        return None
    finally:
        connection.close()


def _setup_page_status(port: int) -> int | None:
    """Probe the route without invoking its handler or a settings-writing legacy read.

    Cores before that page build their setup inside their main page from ``/api/onboarding``,
    whose GET (and so HEAD) may write settings, so it is never asked. ``OPTIONS`` is answered by
    routing alone, without running a page's handler: a mounted page answers 405, an unrouted path
    404. Only that 404 is absence; it is not the same as a refused or unanswered probe.
    """
    return _answer(port, "OPTIONS", "/onboarding")


def _main_page_status(port: int) -> int | None:
    """Ask an older core for its main page without the body; only 404 proves absence."""
    return _answer(port, "HEAD", "/")


def _show_legacy_setup_alert(window, *, missing_main: bool, reload: Callable[[], None]) -> None:
    """Use a window sheet on the AppKit thread: pywebview 5.4's blocking confirmation can outlive its window."""
    import AppKit
    from PyObjCTools import AppHelper

    native = window.native
    if native.attachedSheet() is not None:
        return  # a previous click already opened a sheet (or another native question is open)
    title, message = (_NO_SETUP[0], "\n\n".join(_NO_SETUP[1:])) if missing_main else _RELOAD_MAIN
    alert = AppKit.NSAlert.alloc().init()
    alert.setAlertStyle_(AppKit.NSAlertStyleWarning)
    alert.setMessageText_(title)
    alert.setInformativeText_(message)
    alert.addButtonWithTitle_("OK")
    if not missing_main:
        alert.addButtonWithTitle_("Cancel")

    def answered(code):
        if not missing_main and code == AppKit.NSAlertFirstButtonReturn:
            AppHelper.callAfter(reload)  # the next turn judges the parent window after the sheet goes away

    alert.beginSheetModalForWindow_completionHandler_(native, answered)


def setup_recovery_menu(window, read_endpoint: _SetupEndpointReader) -> list:
    """macOS recovery outside the selected page; other hosts keep their existing chrome.

    pywebview 5.4 retains its application menu across GUI loops. Each normal
    window gets a fresh binding; a retained action cannot navigate a successor
    (including Startup Failed) or use an endpoint the launcher no longer owns.
    Foreign code that froze the page is not this menu's to rescue: a hung web view
    commits no new load until the loop ends, so the way out is Quit and reopen, and
    the start ledger (web/modules/holds.js) keeps the code that did not finish its
    start from running again by itself. A core without ``/onboarding`` gets its own
    main page, its place of setup: it has no setup to force once it is configured.
    Reloading that page can retry a failed setup overlay, but needs confirmation
    so typed entries stay until the owner chooses. If a probe is inconclusive,
    keep the current document; another Help press can retry.
    Probe off the AppKit thread; act on that thread only while the window and the
    generation still match, even when a replacement runs on the same port.
    """
    if sys.platform != "darwin":
        return []
    import webview

    if window not in webview.windows:
        return []
    from webview.menu import Menu, MenuAction

    def active() -> bool:
        return window in webview.windows and webview.active_window() is window

    def open_setup() -> None:
        try:
            endpoint = read_endpoint() if window in webview.windows else None
            if endpoint is None:
                return
            port, process = endpoint

            def still_bound() -> bool:
                current = read_endpoint()
                return current is not None and current[0] == port and current[1] is process

            status = _setup_page_status(port)
            if window not in webview.windows or not still_bound():
                return
            legacy = status == 404
            if legacy:
                status = _main_page_status(port)
            # A redirect may be the sign-in gate, not evidence that the destination is mounted.
            if status not in ((200, 404) if legacy else (405,)):
                log.info("Setup probe on port %d is inconclusive (%s); keeping the current page.", port, status)
                return
            missing_main = legacy and status == 404

            def reload() -> None:
                try:
                    if active() and still_bound():
                        window.load_url(f"http://127.0.0.1:{port}/")
                except Exception:
                    log.warning("Could not reload setup in this window.", exc_info=True)

            def show() -> None:
                try:
                    if not active() or not still_bound():
                        return
                    if legacy:
                        log.info("The core on port %d has no /onboarding page; %s.", port,
                                 "its main page answers 404 too" if missing_main else "setup lives on its main page")
                        _show_legacy_setup_alert(window, missing_main=missing_main, reload=reload)
                    else:
                        window.load_url(f"http://127.0.0.1:{port}/onboarding?builtin=1")
                except Exception:
                    log.warning("Could not open setup in this window.", exc_info=True)

            from PyObjCTools import AppHelper

            AppHelper.callAfter(show)
        except Exception:
            log.warning("Could not open setup in this window.", exc_info=True)

    return [Menu("Help", [MenuAction("Open built-in setup", open_setup)])]


def prepare_first_run_settings() -> tuple[dict, bool]:
    """Normalize provider defaults; answer whether first-run onboarding is due.

    Runs BEFORE the managed server starts, because the answer decides what the
    launcher shows once it is healthy. The onboarding SURFACE is not rendered
    here: the live server serves it (``first_run_page``).
    """
    saved, unread = start_settings(load_settings)
    settings, _provider_defaults_changed, _provider_default_keys = apply_runtime_provider_defaults(saved)
    # The normalization is APPLIED, not persisted. Startup is a read, and a read that
    # rewrites the file it read is how a normalization becomes an owner decision: the
    # fresh-install case already had to be carved out of this save (it would create
    # settings.json before the owner's own onboarding write and lose safety-light
    # authorship and the install-time agent presets), which is the same objection in a
    # narrower dress. Nothing is dropped, because nothing here was the only place the
    # normalization happens: every reader re-derives it (`/api/settings`, `/onboarding`,
    # the onboarding host, the plan-review script), and the completion save persists it.
    _apply_settings_to_env(settings)
    from supervisor.state_initialization import reset_status

    if unread or has_startup_ready_provider(settings):  # over settings only not read nothing is set up: the main page says so
        return settings, False
    # Only where the wizard could be due: an interrupted Reset keeps recovery, not the replaced profile's setup.
    return settings, reset_status(_config.DATA_DIR).get("status") != "interrupted"


def first_setup_due() -> bool:
    """Whether this install is still new and waits for its first setup, asked again at every close of the window.
    A saved document ends it, whoever wrote it; before one exists the read is defaults and environment alone."""
    if _config.SETTINGS_PATH.exists():
        return False
    from supervisor.state_initialization import reset_status

    settings, _changed, _keys = apply_runtime_provider_defaults(load_settings())
    return not has_startup_ready_provider(settings) and reset_status(_config.DATA_DIR).get("status") != "interrupted"


def first_run_page(
    settings: dict, port: int, *, headless: bool = False, attach: Callable | None = None,
    stopping: Callable[[], bool] = lambda: False, renderer=None, crash_fuse=None, background=None,
) -> Face | None:
    """Where the main window opens while first-run setup is due, as the ``Face`` that names its path.

    ``MAIN_FACE`` is the ordinary start: the main page frames setup over itself. ``SETUP_FACE`` is a desktop whose
    selected interface replaces that page (``OUROBOROS_UI_DIR``: a directory of one's own, or ``none``) and so need
    not show setup: there the window opens the live ``/onboarding`` page itself, which leads to ``/`` when it is
    done. A directory the core refuses leaves its own main page in place, and setup finishes from either.

    ``None`` means one thing: neither page exists and the owner dismissed the notice that says so, which ends
    startup. A stop, an inconclusive probe or a notice the fuse replaced with its stopped page never answers it.
    The notice has no bridge; its fuse handoff needs ``background``'s native close.
    """
    if headless:
        # Browser mode (#56): no GUI backend, so setup is served in the browser, the same path Docker uses.
        log.info("First-run setup opens no window: no GUI backend; onboarding is served in the browser.")
        print("No GUI backend (GTK/QT) for a window; onboarding is served in the browser at the URL below.", flush=True)
        return MAIN_FACE
    if crash_fuse is not None and background is None:
        raise ValueError("Setup crash-fuse handoff needs the desktop background owner")
    if stopping() or (crash_fuse is not None and crash_fuse.failure is not None):
        return MAIN_FACE
    if _setup_page_status(port) != 404:
        return SETUP_FACE if str(settings.get("OUROBOROS_UI_DIR") or "").strip() else MAIN_FACE
    if stopping():
        return MAIN_FACE
    if _main_page_status(port) != 404:
        log.info("The core on port %d has no /onboarding page; its own setup opens in the main window.", port)
        return MAIN_FACE

    import webview

    log.warning("The core on port %d answers 404 for /onboarding and for its main page (its checkout may lack "
                "web/index.html); a window says why setup cannot open.", port)
    heading, message, hint = _NO_SETUP
    page = window_page("Ouroboros — Setup", f'<h2>{heading}</h2><p>{message}</p><p class="muted">{hint}</p>')
    face, replaced = Face(heading, f"{message} {hint}"), False
    if stopping():
        return MAIN_FACE

    def create_notice():
        return webview.create_window("Ouroboros — Setup", html=page, width=520, height=300)

    def handed_off():
        nonlocal replaced
        replaced = True

    scope = (nullcontext((create_notice(), None)) if background is None
             else background.pre_main_window(create_notice, webview.windows))
    with scope as (window, close):
        if window is None:
            return MAIN_FACE
        if attach is not None:
            attach(window)  # app-level Quit, not a change to the window's own close policy
        if crash_fuse is not None:
            crash_fuse.attach(window, background, renderer, face=face,
                              handoff=lambda active: close(active, handed_off=handed_off))
        elif renderer is not None:
            renderer.watch(window, face)
        paint_room(window)
        webview.start(private_mode=False)  # no recovery menu on a terminal explanation
    return MAIN_FACE if replaced else None


__all__ = ["SETUP_FACE", "first_run_page", "first_setup_due", "prepare_first_run_settings", "setup_recovery_menu"]
