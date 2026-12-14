"""The Startup Failed window: what failed, where the logs are, and this start's own last output.

``launcher.main`` opens it when its server never became ready. By then the failure has latched the launcher's
shutdown and stopped that server, so the page offers no retry of its own: opening Ouroboros again is the retry, and
closing the window keeps the launcher's pre-main close. A server that served and then crashed until the lifecycle's
crash fuse stopped restarting it gets the same page, worded so, during Setup or in Main (``CrashFuse``, #5185). A window
that cannot render shows the same facts natively (``desktop_renderer``). A headless launcher prints the details to
stderr, and the Windows box shown when pywebview cannot start names the same launcher log (``log_hint``). Nothing
here starts or stops a server: it words the facts the launcher hands over, after a bounded wait for the copy of the
server's output.

Only what this start's own pipe carried is shown. ``agent_stdout.log`` is shared by every start, capped and rotated,
so its end can be an earlier start's (and a fresh install has no such file before its first start); the copy
(``process_logging.copy_capped_output``) keeps the last bytes it read from this start's pipe instead
(``StartOutput.tail``), exact by construction and kept even when a full disk refused them. That tail is decoded whole
in the child's own stream encoding and masked whole by the diagnostic copy's mask, ``redaction.redact_call_projection``
(configured Settings values, private-key blocks, secret shapes; it cannot judge prose fit to publish), before any line
of it is cut, and is escaped where the page shows it; when reading or masking fails, or the Settings values the mask
hides cannot be read, no excerpt is shown, and the exit code and paths stay. "Copy details" copies that same text in
the page itself: the details field selected and the engine's copy command, as the interface's own copy does in the
desktop shell; a refusal leaves the field selected and says so.
"""

from __future__ import annotations

import html
import locale
import logging
import os
import pathlib
import sys
import threading
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, ClassVar, Optional

from ouroboros.desktop_renderer import MAIN_FACE, Face
from ouroboros.launcher_peer import leave_visit
from ouroboros.platform_layer import git_install_hint, open_path_external
from ouroboros.standalone_page import window_page

log = logging.getLogger(__name__)

COPY_SETTLE_SEC = 2.0  # the copy's last lines after its server is gone; a pipe a survivor still holds is not awaited
EXCERPT_LINES = 40

# Details shrink and scroll on their own. If the controls and the minimum details field
# still don't fit, the auto margins collapse first and the document scrolls from the heading.
_PAGE_CSS = """
.window { width: 100%; max-width: 720px; height: 100vh; display: flex; flex-direction: column; text-align: left; }
.window h2, .window p { flex-shrink: 0; }
.window h2 { margin-top: auto; }
.window p:last-of-type { margin-bottom: auto; }
.failure-details { box-sizing: border-box; flex: 0 1 auto; min-height: 4.5em; width: 100%; margin: 12px 0 0;
  padding: 8px 10px; resize: none; overflow: auto; overflow-wrap: anywhere; font-family: var(--font-mono, monospace);
  font-size: var(--type-meta, 12px); line-height: var(--line-meta, 1.35); color: var(--text-primary, CanvasText);
  background: var(--code-bg, Field); border: 1px solid var(--field-border, GrayText);
  border-radius: var(--radius-inner, 8px); }
.failure-actions { flex: none; display: flex; flex-wrap: wrap; gap: var(--space-2, 8px); margin-top: 12px; }
.failure-actions [hidden] { display: none; }
.failure-status:empty { display: none; }
"""

# The output's end in view; Open logs folder through the window's bridge; Copy details by selection, then the async
# clipboard where the engine offers one; a refusal leaves the details selected for the person's own copy.
_PAGE_SCRIPT = """(() => {
  const details = document.getElementById('details');
  const status = document.getElementById('status');
  details.scrollTop = details.scrollHeight;
  document.getElementById('open-logs').addEventListener('click', async () => {
    let answer = null;
    try { answer = await window.pywebview.api.open_logs_folder(); } catch (error) { answer = null; }
    status.textContent = answer && answer.ok ? '' : 'The logs folder did not open. Its path is above.';
  });
  document.getElementById('copy-details').addEventListener('click', async () => {
    details.focus();
    details.select();
    let copied = false;
    try { copied = document.execCommand('copy') === true; } catch (error) { copied = false; }
    if (!copied && navigator.clipboard && navigator.clipboard.writeText) {
      try { await navigator.clipboard.writeText(details.value); copied = true; } catch (error) { copied = false; }
    }
    if (!copied) { details.focus(); details.select(); }
    status.textContent = copied ? 'Details copied.'
      : 'Select and copy: this window could not copy the details, so they are selected.';
  });
  const panic = document.getElementById('panic');
  if (!panic) return;
  // The interface's own Panic over the window's bridge, offered only where that bridge has it.
  const offer = () => { panic.hidden = !(window.pywebview && window.pywebview.api
    && typeof window.pywebview.api.panic_stop === 'function'); };
  offer();
  window.addEventListener('pywebviewready', offer);
  panic.addEventListener('click', async () => {
    let answer = null;
    try { answer = await window.pywebview.api.panic_stop(); } catch (error) { answer = null; }
    status.textContent = answer && answer.status === 'stopping' && answer.persisted === true
      ? 'Panic is stopping Ouroboros.' : panic.dataset.unconfirmed;
  });
})();"""


def log_hint(log_dir: Any) -> str:
    """The sentence naming the launcher's log by its real path (the Windows box shown before pywebview starts)."""
    return f"Check {pathlib.Path(log_dir) / 'launcher.log'} for details."


def git_setup_notice(unverified) -> tuple[str, str, str]:
    """The Git notice names no path: the terminal and launcher.log keep unverified probe details."""
    message = "Ouroboros needs Git to manage its local repository."
    if unverified is None:
        return "Git is required", message, git_install_hint()
    return ("Git did not answer in time", message,
            "Open Ouroboros again. Check launcher.log in the Ouroboros data directory for details.")


def show_git_required(unverified, *, webview=None, background=None, attach=None, watch=None) -> None:
    """Explain a failed Git check before any owned server starts, with neither browser nor installer."""
    heading, message, hint = git_setup_notice(unverified)
    logging.getLogger("launcher").error("%s: %s", heading, hint)
    print(f"{heading} to run Ouroboros." if unverified is None else f"{heading}: {unverified}.", hint, sep="\n",
          file=sys.stderr)
    if webview is None:
        return
    title = "Ouroboros — Setup Required"
    body = f"<h2>{html.escape(heading)}</h2><p>{html.escape(message)}</p><p class=\"muted\">{html.escape(hint)}</p>"
    document = window_page(title, body)

    def create():
        return webview.create_window(title, html=document, width=520, height=300)

    with background.pre_main_window(create, webview.windows) as (window, _):
        if window is not None:
            attach(window)
            watch(window, Face(heading, f"{message} {hint}"))
            webview.start(private_mode=False)


def _child_stream_encoding(environ: Any) -> str:
    """What the server's piped output is written in. Nothing sets it for the child, which inherits this launcher's
    environment and locale, so its interpreter's own rule answers the same here: ``PYTHONIOENCODING``, else UTF-8
    mode, else the locale's encoding (on Windows the ANSI code page: a pipe is no console)."""
    stated = str(environ.get("PYTHONIOENCODING") or "").partition(":")[0].strip()
    return stated or ("utf-8" if environ.get("PYTHONUTF8") == "1" else locale.getpreferredencoding(False))


@dataclass
class StartOutput:
    """One server start: its process and, once allowed to run, its output copy and last bytes."""

    proc: Any
    copier: Any
    tail: bytearray

    def last_lines(self) -> str:
        """The masked end of this start's output; "" when it wrote nothing, reading or masking failed, or the Settings
        values the mask hides could not be read. The kept tail is decoded whole, in the child's own encoding, and
        masked whole before any line of it is cut: the line the byte cap cut is dropped only then, so a key block whose
        opening line it holds keeps the framing its mask reads, and a wide encoding's two-byte line break is never
        split."""
        if self.copier is None:
            return ""
        try:
            from ouroboros.process_logging import OUTPUT_TAIL_BYTES

            self.copier.join(timeout=COPY_SETTLE_SEC)
            data = bytes(self.tail)
            text = data.decode(_child_stream_encoding(os.environ), errors="replace")
            if not text.strip():
                return ""
            from ouroboros.redaction import redact_call_projection
            from ouroboros.secret_masking import installation_secret_bytes

            # The mask hides no Settings value when their inventory cannot be collected (it then answers none): the
            # strict collection (document and inventory) raises first instead, and no excerpt is shown.
            installation_secret_bytes()
            lines = str(redact_call_projection(text).value).rstrip().splitlines()
            if len(data) >= OUTPUT_TAIL_BYTES and len(lines) > 1:  # the kept tail was cut: its first line is a part
                lines = lines[1:]  # of one, unless that line is all it holds (one line longer than the tail)
            return "\n".join(line.rstrip() for line in lines[-EXCERPT_LINES:]).strip("\n")
        except Exception:
            log.warning("The Startup Failed window shows no output: it could not be read or masked", exc_info=True)
            return ""


@dataclass(frozen=True)
class StartupFailure:
    """One start that never served, or (``crashes``) repeated unplanned exits or failed starts until the fuse
    stopped restarting it: what its window, a headless launcher's stderr and "Copy details" say."""

    exit_code: Optional[int]
    version: str
    log_dir: pathlib.Path
    output: str = ""
    crashes: int = 0  # the crash fuse's count within ``window_sec`` seconds; 0: a start that never served
    window_sec: int = 0
    css: ClassVar[str] = _PAGE_CSS

    @classmethod
    def of(cls, start: Optional[StartOutput], exited: bool, version: Any, log_dir: Any, *, crashes: int = 0,
           window_sec: int = 0) -> "StartupFailure":
        """``start``: the latest child and any copy of its output. ``exited``: its server ended by itself
        before it served, so the exit code is its own, never one the launcher's stop caused."""
        code = getattr(getattr(start, "proc", None), "returncode", None) if exited else None
        return cls(code, str(version or ""), pathlib.Path(log_dir), start.last_lines() if start is not None else "",
                   crashes, window_sec)

    @property
    def heading(self) -> str:
        return "Ouroboros stopped" if self.crashes else "Ouroboros failed to start"

    @property
    def title(self) -> str:
        return "Ouroboros — Stopped" if self.crashes else "Ouroboros — Startup Failed"

    @property
    def what_failed(self) -> str:
        if self.crashes:
            last = ("" if self.exit_code is None else f" It last ended on signal {-self.exit_code}."
                    if self.exit_code < 0 else f" Its last exit code was {self.exit_code}.")
            return (f"Ouroboros stopped restarting the local agent server after {self.crashes} unexpected exits "
                    f"or failed starts within {self.window_sec} seconds.{last}")
        if self.exit_code is None:
            return "The local agent server did not become ready."
        if self.exit_code < 0:  # POSIX: the signal that ended it
            return f"The local agent server ended on signal {-self.exit_code} before it became ready."
        return f"The local agent server exited with code {self.exit_code} before it became ready."

    @property
    def details(self) -> str:
        """Plain text: a headless launcher's stderr, and what "Copy details" copies."""
        outcome = "stopped" if self.crashes else "failed to start"
        lines = [f"Ouroboros {self.version} {outcome}." if self.version else f"Ouroboros {outcome}.",
                 self.what_failed, f"Launcher log: {self.log_dir / 'launcher.log'}",
                 f"Server output log: {self.log_dir / 'agent_stdout.log'}"]
        if self.output:
            lines += ["", "Last output from its last start:" if self.crashes else "Last output from this start:",
                      self.output]
        return "\n".join(lines)

    @property
    def page(self) -> str:
        """The window's body for ``standalone_page.window_page`` with ``css``: what failed, where the logs are, the
        details (the output's end in view) and the two commands; after the crash fuse also Panic, shown where the
        window's bridge has it."""
        details = self.details
        logs = " and ".join(html.escape(str(self.log_dir / name)) for name in ("launcher.log", "agent_stdout.log"))
        panic = ""
        if self.crashes:
            door = {"win32": "tray", "darwin": "menu bar"}.get(sys.platform)
            next_step = (f"Use Panic in the {door} if its icon is visible. " if door else "")
            unconfirmed = f"Panic was not confirmed. {next_step}Check Ouroboros on the host computer."
            panic = ('<button type="button" class="btn btn-danger" id="panic" hidden '
                     f'data-unconfirmed="{html.escape(unconfirmed)}">Panic</button>')
        return (
            f"<h2>{self.heading}</h2><p>{html.escape(self.what_failed)}</p>"
            f'<p class="muted">Logs: {logs}</p>'
            f'<textarea id="details" class="failure-details" rows="{details.count(chr(10)) + 1}" readonly '
            f'spellcheck="false" aria-label="Details">{html.escape(details)}</textarea>'
            '<div class="failure-actions">'
            '<button type="button" class="btn btn-default" id="open-logs">Open logs folder</button>'
            f'<button type="button" class="btn btn-default" id="copy-details">Copy details</button>{panic}</div>'
            '<p class="muted failure-status" id="status" role="status"></p>'
            f'<p class="muted">{RETRY}</p>'
            f"<script>{_PAGE_SCRIPT}</script>"
        )

    def document(self) -> str:
        return window_page(self.title, self.page, self.css)

    def face(self, panic: bool = False) -> Face:
        """The same facts in native widgets, for a window that cannot render this page."""
        return Face(self.heading, f"{self.what_failed} {RETRY}", details=self.details,
                    logs=FailurePageApi(self.log_dir).open_logs_folder, panic=panic)

    def show(self, webview: Any, attach: Any, watch: Any = None, *, background=None) -> None:
        """The Startup Failed window before the main one, ``attach``-ed (the launcher's setup attachment and paint)
        and watched; returns when it closes."""
        document = self.document()

        def create():
            return webview.create_window(self.title, html=document, js_api=FailurePageApi(self.log_dir),
                                         width=760, height=560)

        scope = (nullcontext((create(), None)) if background is None
                 else background.pre_main_window(create, webview.windows, startup_failed=True))
        with scope as (window, _):
            if window is not None:
                attach(window)
                if watch is not None:
                    watch(window, self.face())
                webview.start(private_mode=False)


RETRY = "To try again, close this window and open Ouroboros again."


class FailurePageApi:
    """The window's bridge. pywebview exposes every public method of it, so this one is all the page can call."""

    def __init__(self, log_dir: Any) -> None:
        self._log_dir = pathlib.Path(log_dir)

    def open_logs_folder(self) -> dict:
        """Show the logs folder in the system's file manager."""
        try:
            open_path_external(self._log_dir)
            return {"ok": True}
        except Exception as exc:
            log.warning("The logs folder %s did not open: %s", self._log_dir, exc)
            return {"ok": False, "error": str(exc)}


class CrashFuse:
    """An installation that served, then exhausted the lifecycle's crash fuse (#5185).

    Setup yields its window to the stopped page without gaining a bridge method. Main shows it in place (even
    hidden). The indicator and Close policy follow ``Background.stopped``; Quit and Panic keep their own exit."""

    status = "Ouroboros: stopped after repeated exits"

    def __init__(self, version: Any, log_dir: Any, window_sec: int) -> None:
        self.failure: Optional[StartupFailure] = None
        self._version, self.log_dir, self._window_sec = version, log_dir, window_sec
        self._lock = threading.Lock()
        self._html = None
        self._notify = None  # current window only

    def trip(self, start: Optional[StartOutput], crashes: int, served: bool) -> None:
        """At the fuse, with the last start's output. ``served``: a generation of this launcher served and a desktop
        window can say what followed; otherwise nothing changes (main()'s Startup Failed window, a headless exit)."""
        if not served:
            return
        failure = StartupFailure.of(start, True, self._version, self.log_dir, crashes=crashes,
                                    window_sec=self._window_sec)
        page = failure.document()  # assets and masking are read on the lifecycle thread, never on the UI thread
        with self._lock:
            self._html, self.failure = page, failure
            notify = self._notify
        if notify is not None:
            notify(page)

    def document(self, url: str) -> dict:
        """The main window's content: the interface's address, or this page once tripped (no dead address loads)."""
        page = self._html
        return {"url": url} if page is None else {"html": page}

    def attach(self, window: Any, background: Any, renderer: Any = None, *, face: Face = MAIN_FACE,
               handoff=None) -> Any:
        """Bind the window; ``handoff`` closes active Setup so that the launcher can show the stopped page."""
        def current_face() -> Face:
            return face if handoff is not None else self.face(face)

        if renderer is not None:
            renderer.watch(window, current_face)

        def active() -> bool:
            return self._notify is notify and not background.shutdown.is_set()

        def retire() -> None:
            with self._lock:
                if self._notify is notify:
                    self._notify = None

        def notify(page: str) -> None:
            if not active():
                return
            background.stopped = self.status
            if getattr(window, "html", None) != page:
                threading.Thread(target=present, args=(page,), name="ouroboros-crash-fuse-page", daemon=True).start()

        def before_show() -> None:
            # Cover a trip between create_window(url=...) and attachment before the pending renderer consumes it.
            page = self._html
            if (page is not None and active() and _is_webview2(window)
                    and window.native.webview.CoreWebView2 is None):
                _seed_stopped_document(window, page)

        def present(page: str) -> None:
            window.events.before_show.wait()
            # GTK sets shown on *the web view's* visibility, which an early renderer failure can preempt.
            if getattr(getattr(window, "gui", None), "__name__", "") != "webview.platforms.gtk":
                window.events.shown.wait()
            if not active() or getattr(window, "html", None) == page:
                return
            try:
                if handoff is not None:
                    handoff(active)
                else:
                    def stopped_document() -> None:
                        _show_stopped_document(window, page, active, renderer)

                    # Uncover the local window on its native loop. A wedged page cannot delay this face.
                    if not leave_visit(window, stopped_document, after_visibility=False, terminal=True):
                        stopped_document()
            except Exception:
                log.warning("The window could not show the crash fuse's page", exc_info=True)

        window.events.closed += retire
        if handoff is not None:  # Setup's close is not cancellable by the background hide policy
            window.events.closing += retire
        else:
            window.events.before_show += before_show
        with self._lock:
            self._notify, page = notify, self._html
        if page is not None:
            notify(page)
        return window

    def face(self, normal: Face = MAIN_FACE) -> Face:
        """The native face of a window that can present the stopped document."""
        failure = self.failure
        return normal if failure is None else failure.face(panic=True)


def _is_webview2(window: Any) -> bool:
    return getattr(getattr(window, "gui", None), "renderer", "") == "edgechromium"


def _seed_stopped_document(window: Any, page: str) -> None:
    window.html = page
    window.original_url = window.real_url = None


def _show_stopped_document(window, page: str, active, renderer) -> None:
    gui = getattr(window, "gui", None)
    if getattr(gui, "__name__", "") == "webview.platforms.gtk":
        def show_gtk():
            # Check on GTK's thread immediately before loading, not before another queued idle callback.
            view = gui.BrowserView.instances.get(window.uid)
            if (active() and view is not None and view.pywebview_window is window
                    and (renderer is None or not renderer.refresh(window))):
                window.events.loaded.clear()
                window.events.before_load.clear()
                window.events._pywebviewready.clear()
                view.load_html(page, "")

        gui.glib.idle_add(show_gtk)
        return
    # The Form's shown event precedes WebView2 initialization on some starts (pywebview 5.4). Update its
    # initial document on that very STA. If initialization is pending it consumes these fields itself;
    # otherwise the ordinary load_html submits the replacement. No later init can restore the old URL.
    if _is_webview2(window):
        from System import Action

        def show():
            if active():
                _seed_stopped_document(window, page)
                if form.webview.CoreWebView2 is not None:
                    window.load_html(page)

        form = window.native
        form.BeginInvoke(Action(show))
    elif active() and (renderer is None or not renderer.refresh(window)):
        window.load_html(page)
