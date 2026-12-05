"""First-run onboarding as the desktop launcher presents it.

Extracted from ``launcher.py`` (which stays the process/window orchestrator)
because the wizard is no longer a detached pre-server document: the gateway
starts first and this module only opens a window onto its ``/onboarding`` page.
That core can be older than this launcher (a preserved checkout): one without
the page keeps its setup in its own main page, and one
serving neither page gets a readable notice, never its 404.
"""

from __future__ import annotations

import http.client
import logging
import sys
from collections.abc import Callable

from ouroboros import config as _config
from ouroboros.config import (
    apply_settings_to_env as _apply_settings_to_env,
    load_settings,
)
from ouroboros.launcher_appearance import NativeAppearance
from ouroboros.launcher_window_chrome import fit_to_work_area, paint_room
from ouroboros.server_runtime import apply_runtime_provider_defaults, has_startup_ready_provider
from ouroboros.settings_integrity import skill_settings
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


def setup_recovery_menu(window, read_endpoint: _SetupEndpointReader, *, reveal_local: Callable[[], None] | None = None) -> list:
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

            def navigate(path: str) -> None:
                if reveal_local is not None:
                    reveal_local()
                window.load_url(f"http://127.0.0.1:{port}{path}")

            def reload() -> None:
                try:
                    if active() and still_bound():
                        navigate("/")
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
                        navigate("/onboarding?builtin=1")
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
    here: the live server serves it (``present_first_run_onboarding``).
    """
    settings, _provider_defaults_changed, _provider_default_keys = apply_runtime_provider_defaults(
        skill_settings(load_settings))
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

    if has_startup_ready_provider(settings):
        return settings, False
    # Only where the wizard could be due: an interrupted Reset keeps recovery, not the replaced profile's setup.
    return settings, reset_status(_config.DATA_DIR).get("status") != "interrupted"


def present_first_run_onboarding(
    settings: dict, port: int, *, open_external_url: Callable[[str], dict],
    headless: bool = False, read_endpoint: _SetupEndpointReader | None = None, attach: Callable | None = None,
    stopping: Callable[[], bool] = lambda: False, register_notice: Callable | None = None,
) -> dict | None:
    """Show first-run onboarding served by the ALREADY-RUNNING managed gateway.

    D-8: one wizard on every host. The setup window loads the same live
    ``/onboarding`` page a browser owner sees and can reach ``/api/*`` while the
    owner is still setting up — which is what makes connecting an agent
    subscription during first-run possible at all. A gateway without a
    supervisor is a supported runtime state (ARCHITECTURE §2), so nothing new
    is started to make this work.

    Returns ``{"saved": bool, "restart_required": bool}`` — reported BY the page
    through the lifecycle bridge, not written here: this module persists
    nothing. Closing the window without saving stays non-fatal: startup
    continues and the main window's blocking overlay still offers the same
    wizard. A core without ``/onboarding`` gets no setup window: its own main
    page offers its setup and saves it, with nothing reported here. A core
    serving neither page gets a terminal notice; ``None`` tells the launcher
    to end startup on dismissal instead of opening the known missing main page.

    ``settings`` is the already-normalized snapshot, unused here: completion
    reloads and validates for itself. A stop latched while probing creates no
    window and leaves the existing startup-abort path in charge.
    """
    outcome = {"saved": False, "restart_required": False}

    if headless:
        # Browser mode (#56): no GUI backend for a setup window, so the
        # ESTABLISHED web-onboarding flow (/api/onboarding probe + blocking
        # overlay + hot supervisor start after save) is the first-run surface —
        # the same path Docker/browser installs already use.
        log.info(
            "First-run setup window skipped: no GUI backend; onboarding is "
            "served in the browser."
        )
        print(
            "No GUI backend (GTK/QT) for the setup window; onboarding is "
            "served in the browser at the URL below.",
            flush=True,
        )
        return outcome
    if stopping():
        return outcome
    unrouted = _setup_page_status(port) == 404
    if stopping():
        return outcome
    if unrouted:
        missing_main = _main_page_status(port) == 404
        if stopping():
            return outcome
        if not missing_main:
            log.info("The core on port %d has no /onboarding page; its own setup opens in the main window.", port)
            return outcome

    import webview

    if unrouted:
        log.warning("The core on port %d answers 404 for /onboarding and for its main page (its checkout may lack "
                    "web/index.html); the setup window says why setup cannot open.", port)
        heading, message, hint = _NO_SETUP
        page = window_page("Ouroboros — Setup", f'<h2>{heading}</h2><p>{message}</p><p class="muted">{hint}</p>')
        if stopping():
            return outcome

        def create_notice():
            return webview.create_window("Ouroboros — Setup", html=page, width=520, height=300)

        notice = register_notice(create_notice) if register_notice is not None else create_notice()
        if notice is None:
            return outcome
        if attach is not None:
            attach(notice)  # the setup window's app-level Quit: a Quit here never falls through to the main window
        paint_room(notice)
        # Once registered, this window still needs its native loop: the startup closer
        # dispatches its close at shown if teardown gets there before the backend.
        webview.start(private_mode=False)  # no recovery menu on a terminal explanation
        return None

    appearance = NativeAppearance()  # this window's own caption tint (the main window keeps its own)

    class OnboardingHostApi:
        """Window lifecycle, caption tint and external-link bridge for desktop setup.

        NOT a settings authority, and no longer even capable of being one. The
        page completes through ``POST /api/onboarding/complete`` exactly as a
        browser owner does, and that endpoint authors the fresh-install
        ``light`` safety coverage on its OWN server-side freshness proof — the
        one reason a desktop-only save path ever existed. A bridge method that
        can write ``settings.json`` while nothing calls it is not dead code but
        a live authority nobody audits, so it is gone. External links use the
        same launcher-owned handoff as the main window, without settings writes.
        """

        def open_external_url(self, url: str) -> dict:
            return open_external_url(url)

        def set_native_appearance(self, theme: str = "", page: float | None = None, sequence: int | None = None) -> dict:
            return appearance.request(theme, page, sequence)

        def onboarding_finished(self, result: dict | None = None) -> str:
            payload = result if isinstance(result, dict) else {}
            # Absent/malformed payload means the wizard told us NOTHING, and on
            # the flag that says "the owner's settings were saved" the honest
            # default is no (BIBLE P1). Unreachable today — the wizard only
            # calls this with the completion envelope — but the default must
            # not be the one that invents a save.
            if payload.get("ok", False):
                outcome["saved"] = True
            if payload.get("restart_required"):
                outcome["restart_required"] = True
            for window in webview.windows:
                window.destroy()
            return "ok"

    window = webview.create_window(
        "Ouroboros — Setup",
        url=f"http://127.0.0.1:{port}/onboarding",
        js_api=OnboardingHostApi(),
        width=980,
        height=780,
        min_size=(840, 640),
    )
    fit_to_work_area(window)  # Windows: the size asked for, scaled by the display, may exceed a laptop's screen
    appearance.attach(window)
    if attach is not None:
        attach(window)  # the launcher's app-level Quit (``Background.attach_setup``), never a close policy
    paint_room(window)  # macOS: opens in the Mac's room colour until its page paints the saved choice
    # Share persistent local UI storage with the same-origin main window.
    # This includes cookies and website data, not only the appearance choice.
    webview.start(private_mode=False, menu=setup_recovery_menu(window, read_endpoint) if read_endpoint else [])
    if not outcome["saved"]:
        log.info("Setup was closed without saving. Launching anyway "
                 "(the blocking onboarding overlay and Settings remain available).")
    return outcome


__all__ = ["prepare_first_run_settings", "present_first_run_onboarding", "setup_recovery_menu"]
