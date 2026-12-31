"""A Linux desktop window whose page renderer ended (#4752): its interface once in the browser, and a native face.

WebKitGTK draws each page in a separate web process. When that process ends by itself (a graphics library's abort
as it starts, a memory limit), the window stays open and empty: pywebview 5.4 watches no such end. ``watch``
connects WebKitGTK's ``web-process-terminated`` on a window's views before its first load (``before_show``, as
``desktop_media`` does) and ignores the end this process asked for (``terminated-by-api``) and any end after the
window closed. Nothing is loaded into that view again: a new web process could fail the same way.

On a renderer's end the window shows plain GTK widgets instead (``Face``): what it was showing, the address of this
launcher's live server where it has one, and the owner's ways on (Open in browser, Copy details, Open logs folder,
Panic, Quit Ouroboros). That address is opened in the system browser at most once per launcher, by the launcher's
detached opener with the host's environment: at once for a visible window, else at its first show, and only if then
the window is still open and the server it verified when the renderer ended is still the live one (no quit or
Panic, the same process on the same port). The text never says that the browser opened. Other platforms and
backends are untouched. Generation changes refresh the address in place; only the owner can open it again.
"""

from __future__ import annotations

import logging
import sys
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from ouroboros.desktop_media import gtk_web_views

log = logging.getLogger("launcher")

INTENTIONAL_END = "terminated-by-api"  # WebKitGTK ended the web process because this process asked
PANIC_INGRESS = "desktop_window"  # the native face's Panic, recorded beside the tray's and the bridge's


@dataclass(frozen=True)
class Face:
    """What a window says in GTK widgets once its page renderer ended."""

    heading: str
    text: str
    path: Optional[str] = None  # the window's place on the live server ("/", "/onboarding"); None: no address
    details: str = ""  # a failure's text: selectable, with Copy details
    logs: Optional[Callable[[], dict]] = None  # Open logs folder: one fixed folder
    panic: bool = False  # the main window's Panic, which its page offered


MAIN_FACE = Face("This window cannot show Ouroboros", "Keep this window open to use Ouroboros in your browser; "
                 "closing it quits Ouroboros.", path="/", panic=True)


@dataclass
class _Watched:
    window: Any
    face: Callable[[], Face]
    gui: Any = None
    signals: list = field(default_factory=list)
    closed: bool = False
    reason: str = ""  # how its renderer ended, once it did
    address: Any = None  # label for a face with a server path; no label on a terminal notice
    gone: Any = None  # endpoint the last worker could not verify; explicit Open checks it again
    kept: list = field(default_factory=list)  # the dead view's container: pywebview still holds the view


class RendererWatch:
    """One launcher's watch over its desktop windows' page renderers; Linux GTK only."""

    def __init__(self, endpoint: Callable[[], Any], open_url: Callable[..., Any], background: Any,
                 *, listener_is_current: Callable[..., bool]) -> None:
        self._endpoint = endpoint  # () -> (port, process) of this launcher's live, verified server; None otherwise
        self._open_url = open_url  # the launcher's detached opener
        self._listener_is_current = listener_is_current  # the worker's check, never GTK's
        self._background = background  # its Quit and Panic
        self.failed = False  # even if Setup's failed window closed before Main: keep recovery teardown limited
        self._opened = False  # one automatic attempt, selected on GTK's thread
        self._checking = threading.Lock()  # only detached browser workers take this lock, never GTK or shutdown
        self._watched: dict[int, _Watched] = {}

    def watch(self, window, face):
        """Watch ``window`` from before its first load; ``face``: a ``Face``, or a callable giving the current one."""
        events = getattr(window, "events", None)
        if not sys.platform.startswith("linux") or events is None:
            return window
        watched = _Watched(window, face if callable(face) else (lambda: face))

        def before_show() -> None:
            try:
                watched.gui, views = gtk_web_views(window)
                if not views:
                    return
                window.native.connect("destroy", closed)
                self._watched[id(window)] = watched
                for view in views:
                    watched.signals.append((view, view.connect("web-process-terminated",
                                           lambda _view, reason: self._ended(watched, reason))))
            except Exception:
                log.warning("This window cannot report its renderer's end; it stays as it is.", exc_info=True)

        def closed(_native) -> None:
            # GTK's destroy signal is synchronous. pywebview's closed event starts a thread after this.
            watched.closed = True
            self._watched.pop(id(window), None)
            for view, signal in watched.signals:
                if view.handler_is_connected(signal):
                    view.disconnect(signal)
            watched.signals.clear()
            if watched.kept:
                watched.kept.pop().destroy()  # no longer a child of the window; GTK won't destroy it for us
            events.before_show -= before_show

        events.before_show += before_show
        return window

    def refresh(self, window) -> bool:
        """From any thread: True when ``window``'s renderer ended, its native face then shows its current facts again
        (nothing may load into it); False while its page renders."""
        watched = self._watched.get(id(window))
        if watched is None or not watched.reason:
            return False
        watched.gui.glib.idle_add(lambda: self._render(watched) and False)
        return True

    def endpoint_changed(self) -> None:
        """A proven generation arrived or retired. Post to GTK only for existing fallback faces."""
        for watched in tuple(self._watched.values()):
            if watched.address is not None and not watched.closed:
                try:
                    watched.gui.glib.idle_add(self._refresh_address, watched)
                except Exception:
                    log.warning("Could not update the native browser address.", exc_info=True)

    def _live_endpoint(self, path):
        return self._endpoint() if path is not None and not self._background.shutdown.is_set() else None

    def _refresh_address(self, watched: _Watched) -> None:
        if not watched.closed and watched.address is not None:
            path = watched.face().path
            text = _address_text(path, _unless_gone(watched, self._live_endpoint(path)))
            if watched.address.get_text() != text:
                watched.address.set_text(text)

    def _ended(self, watched: _Watched, reason) -> None:
        """GTK's thread: the native face, then the one automatic open (now, or at the window's first show)."""
        nick = str(getattr(reason, "value_nick", reason) or "unknown").lower().replace("_", "-")
        if watched.closed or watched.reason or INTENTIONAL_END in nick:
            return
        watched.reason = nick
        self.failed = True
        verified = self._render(watched)
        if verified is None:
            return
        native = watched.window.native
        if native.get_visible():
            self._open_once(watched, verified)
        else:
            def first_show(widget):
                widget.disconnect(signal)
                self._open_once(watched, verified)

            signal = native.connect("show", first_show)
            watched.signals.append((native, signal))

    def _open_once(self, watched: _Watched, verified) -> None:
        """The launcher's one automatic open, rechecked at the open: the window open and still giving an address,
        and the live server the one verified when its renderer ended (same port, same process)."""
        if not self._opened:
            self._opened = self._submit(watched, watched.face().path, verified)

    def _submit(self, watched: _Watched, path, endpoint) -> bool:
        if path is None or endpoint is None:
            return False
        port, process = endpoint

        def still_current() -> bool:
            # Inside the detached worker: the old process may still be alive after its socket closed.
            with self._checking:
                if not current_window_endpoint():
                    return False
                answering = self._listener_is_current(port, process)
                before = watched.gone
                watched.gone = None if answering else endpoint
                if not answering or before is not None:
                    watched.gui.glib.idle_add(self._refresh_address, watched)
                return answering and current_window_endpoint()

        def current_window_endpoint() -> bool:
            return (not watched.closed and watched.face().path == path
                    and _same_endpoint(self._live_endpoint(path), endpoint))

        if not current_window_endpoint():
            return False
        self._open_url(f"http://127.0.0.1:{port}{path}", still_current=still_current)
        return True

    def _render(self, watched: _Watched):
        """GTK's thread: put the window's current face in place of its content; returns the live server it names."""
        if watched.closed:
            return None
        face = watched.face()
        gtk, native = watched.gui.gtk, watched.window.native
        # Publish the label before reading the endpoint so a concurrent generation change either reaches
        # this first read or posts a refresh of the attached label on the same GUI loop.
        watched.address = gtk.Label() if face.path is not None else None
        endpoint = self._live_endpoint(face.path)
        if watched.address is not None:
            watched.address.set_text(_address_text(face.path, _unless_gone(watched, endpoint)))
        status = gtk.Label()
        actions = []
        if face.path is not None:
            actions.append(("Open in browser", lambda: self._open_now(watched, face.path)))
        if face.details:
            actions.append(("Copy details", lambda: _copy(watched.gui, face.details, status)))
        if face.logs is not None:
            def open_logs():
                answer = face.logs()

                def report():
                    if not watched.closed and status.get_toplevel() is native:
                        status.set_text("" if answer.get("ok") else f"The logs folder did not open: {answer.get('path')}")

                watched.gui.glib.idle_add(report)

            actions.append(("Open logs folder", lambda: threading.Thread(target=open_logs, daemon=True).start()))
        if face.panic:
            actions.append(("Panic", lambda: self._background.request_panic(PANIC_INGRESS)))
        actions.append(("Quit Ouroboros", self._background.request_quit))
        box = face_box(watched.gui, face, watched.reason, watched.address, actions, status)
        current = native.get_child()
        if current is not None:
            kept = bool(watched.kept)
            if not watched.kept:
                # Use a system background with GTK's system foreground, not pywebview's fixed fill.
                css = gtk.CssProvider()
                css.load_from_data(b"window { background-color: @theme_bg_color; }")
                native.get_style_context().add_provider(css, gtk.STYLE_PROVIDER_PRIORITY_APPLICATION + 1)
                watched.kept.append(current)  # the dead view, unloaded; a face box goes
            native.remove(current)
            if kept:
                current.destroy()
        native.add(box)
        box.show_all()
        return endpoint

    def _open_now(self, watched: _Watched, path: str) -> None:
        if not watched.closed and watched.face().path == path:
            endpoint = self._live_endpoint(path)
            if not self._submit(watched, path, endpoint):
                self._refresh_address(watched)


def _same_endpoint(current, expected) -> bool:
    return current is not None and current[0] == expected[0] and current[1] is expected[1]


def _unless_gone(watched: _Watched, endpoint):
    """Even a delayed GTK callback draws the latest check, and only for the generation it checked."""
    gone = watched.gone
    return None if gone is not None and _same_endpoint(endpoint, gone) else endpoint


def _copy(gui, text: str, status) -> None:
    try:
        gui.gtk.Clipboard.get(gui.Gdk.SELECTION_CLIPBOARD).set_text(text, -1)
        status.set_text("Details copied.")
    except Exception:
        status.set_text("Select the details and copy them.")


def _address_text(path, endpoint) -> str:
    return (f"http://127.0.0.1:{endpoint[0]}{path}" if endpoint is not None
            else "Its local server is not answering right now.")


def face_box(gui, face: Face, reason: str, address, actions, status):
    """The face's widgets: heading, what ended, the window's text, its address, the details, the commands."""
    gtk = gui.gtk
    box = gtk.Box(orientation=gtk.Orientation.VERTICAL, spacing=12)
    box.set_border_width(24)
    heading = gtk.Label()
    heading.set_markup(f"<big><b>{gui.glib.markup_escape_text(face.heading)}</b></big>")
    lines = [f"This window's page renderer stopped ({reason.replace('-', ' ')}).", face.text]
    labels = [heading, *(gtk.Label(label=line) for line in lines)]
    if address is not None:
        labels.append(address)
    for label in labels:
        label.set_xalign(0)
        label.set_line_wrap(True)
        label.set_selectable(True)
        box.pack_start(label, False, False, 0)
    if face.details:
        view = gtk.TextView()
        view.set_editable(False)
        view.set_monospace(True)
        view.set_wrap_mode(gtk.WrapMode.WORD_CHAR)
        view.get_buffer().set_text(face.details)
        scroll = gtk.ScrolledWindow()
        scroll.set_vexpand(True)
        scroll.add(view)
        box.pack_start(scroll, True, True, 0)
    row = gtk.Box(orientation=gtk.Orientation.HORIZONTAL, spacing=8)
    for label, act in actions:
        button = gtk.Button(label=label)
        button.connect("clicked", lambda _button, act=act: act())
        row.pack_start(button, False, False, 0)
    box.pack_start(row, False, False, 0)
    status.set_xalign(0)
    status.set_line_wrap(True)
    box.pack_start(status, False, False, 0)  # what a command did, under the commands
    return box
