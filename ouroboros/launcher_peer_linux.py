"""Show one unbridged WebKitGTK guest beside the retained pywebview 5.4 primary.

The GTK stack only maps one page at a time. A native strip belongs to this
computer, including when the guest is busy or offline. Guest data lives in one
WebKit context per selected installation, never the primary's default context.
Only the most recently visited guest stays mounted; ordinary saved drafts of
other peers belong to their own persistent website data.
"""
from __future__ import annotations

import logging
from pathlib import Path

from ouroboros.launcher_peer import (
    GUEST_DOCUMENT_START, OPEN_FAILED, SCOPE_SCRIPT, WRONG_INSTALLATION, browse_guest_link, discard_guest, guest_download,
    guest_navigation, guest_popup, guest_returned, hold_guest, is_home, origin_of, scope_mismatch, ui_origin, visibility_script,
)

log = logging.getLogger(__name__)
HOME_LABEL = "Home"
PANIC_LABEL = "Panic · This computer"
_HOSTS: dict[int, _PeerWindow] = {}


def _toolkit(window):
    # Use the backend that created this window, including its WebKit2 4.1 / 4.0 ABI selection.
    backend = window.gui
    if getattr(backend, "__name__", "") != "webview.platforms.gtk":
        raise ValueError("not a pywebview GTK window")
    from gi.repository import Pango

    return backend.glib, backend.gtk, backend.webkit, Pango


class _PeerWindow:
    """Owns one window's GTK widgets. All methods execute on the GTK thread."""

    def __init__(self, native, primary, toolkit, on_detach):
        self.glib, Gtk, self.webkit, Pango = toolkit
        self.gtk, self.native, self.primary = Gtk, native, primary
        self.guest = self.visit = self.on_home = self.on_panic = self.saved_focus = self.chooser = None
        self.on_detach = on_detach
        self.reload, self.ready = False, False
        self.loading = self.load_committed = self.load_redirected = self.reenter = False
        self.load_number = 0
        self.committed_uri = ""
        self.async_download = (self.webkit.get_major_version(), self.webkit.get_minor_version()) >= (2, 40)
        self.page = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        self.strip = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.strip.get_style_context().add_class("peer-strip")
        self.page.pack_start(self.strip, False, False, 0)
        self.home_button = self._button(HOME_LABEL, lambda *_: self.leave())
        self.panic_button = self._button(PANIC_LABEL, self._panic)
        self.home_button.set_tooltip_text("Go back to this computer's Ouroboros")
        self.panic_button.set_tooltip_text("Stop everything on this computer")
        self.panic_button.get_style_context().add_class("destructive-action")
        self.title = Gtk.Label(xalign=0, ellipsize=Pango.EllipsizeMode.MIDDLE, width_chars=1, max_width_chars=52)
        self.title.get_style_context().add_class("peer-ink")
        self.strip.pack_start(self.home_button, False, False, 0)
        self.strip.pack_start(self.title, True, True, 0)
        self.strip.pack_end(self.panic_button, False, False, 0)
        self.status = Gtk.Label(xalign=0, wrap=True, wrap_mode=Pango.WrapMode.WORD_CHAR, max_width_chars=54)
        self.status.set_no_show_all(True)
        self.status.get_style_context().add_class("peer-notice")
        self.page.pack_start(self.status, False, False, 0)

        self.notice = Gtk.InfoBar()
        self.notice.set_message_type(Gtk.MessageType.WARNING)
        self.notice.set_no_show_all(True)
        self.notice.add_button("Dismiss", Gtk.ResponseType.CLOSE)
        self.notice.connect("response", lambda bar, *_: bar.hide())
        self.notice_text = Gtk.Label(xalign=0, wrap=True, wrap_mode=Pango.WrapMode.WORD_CHAR, max_width_chars=54)
        self.notice.get_content_area().add(self.notice_text)
        self.notice_text.show()
        self.stack = Gtk.Stack(hhomogeneous=False, vhomogeneous=False)
        shell = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        shell.pack_start(self.notice, False, False, 0)
        shell.pack_start(self.stack, True, True, 0)
        self.provider = Gtk.CssProvider()
        for widget in (self.strip, self.title, self.status, self.home_button, self.panic_button):
            widget.get_style_context().add_provider(self.provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)
        focus = native.get_focus()
        native.remove(primary)
        try:
            self.stack.add_named(primary, "home")
            self.stack.add_named(self.page, "peer")
            self.stack.set_visible_child(primary)
            native.add(shell)
            shell.show_all()
        except Exception:
            if shell.get_parent() is native:
                native.remove(shell)
            if primary.get_parent() is self.stack:
                self.stack.remove(primary)
            native.add(primary)
            primary.show()
            raise
        if focus is not None:
            focus.grab_focus()
        # Recovery detaches and retains the old shell as evidence; destroying the window is not the only exit.
        shell.connect("parent-set", self._parent_changed)
        shell.connect("destroy", lambda *_: self._detached())

    def _button(self, label, callback):
        button = self.gtk.Button.new_with_label(label)
        button.get_style_context().add_class("peer-control")
        button.connect("clicked", callback)
        return button

    def _panic(self, *_):
        if self.on_panic is not None:
            self.on_panic()  # no GTK layout, download or guest call before the emergency ingress

    def open(self, visit, on_home, on_panic):
        if self.on_home is not None:
            on_home()  # shared launcher normally refuses a second visit before scheduling
            return
        self.on_home, self.on_panic = on_home, on_panic
        self.saved_focus = self.native.get_focus()
        try:
            replace = self.guest is None or self.visit["key"] != visit["key"] or self.reload
            if replace:
                self._drop_guest()
            self.visit = visit
            self.reenter = not replace
            self._paint(visit["dark"])
            title = f"{visit['label']} · {visit['origin']}"
            self.title.set_text(title)
            self.title.set_tooltip_text(title)
            self.notice.hide()
            if replace:
                self._replace_guest()
            self.guest.set_zoom_level(visit["zoom"])
            self.stack.set_visible_child(self.page)
            if replace:
                self.home_button.grab_focus()
                self._say("Opening…")
                self.guest.load_uri(visit["url"])
            elif self.ready and not self.loading:
                self._show_guest(self.guest)
                self.guest.grab_focus()
        except Exception:
            self.reload = True
            log.exception("Peer view could not be opened")
            self.leave()
            self.notice_text.set_text(f"Could not open {visit['label']}. You are back in your own Ouroboros.")
            self.notice.show()

    def _drop_guest(self):
        previous, self.guest = self.guest, None
        if previous is not None:
            discard_guest(self.visit)
            previous.destroy()

    def _replace_guest(self):
        self.committed_uri = ""
        self.reload = self.ready = self.loading = self.load_committed = self.load_redirected = False
        storage = Path(self.visit["storage_dir"])
        manager = self.webkit.WebsiteDataManager(base_data_directory=str(storage), base_cache_directory=str(storage / "cache"))
        context = self.webkit.WebContext.new_with_website_data_manager(manager)
        context.set_tls_errors_policy(self.webkit.TLSErrorsPolicy.FAIL)
        context.get_cookie_manager().set_persistent_storage(
            str(storage / "cookies.sqlite"), self.webkit.CookiePersistentStorage.SQLITE
        )
        content = self.webkit.UserContentManager.new()
        content.add_script(self.webkit.UserScript.new(GUEST_DOCUMENT_START, self.webkit.UserContentInjectedFrames.TOP_FRAME,
                                                     self.webkit.UserScriptInjectionTime.START, None, None))
        guest = self.webkit.WebView(web_context=context, user_content_manager=content)
        guest.get_settings().set_javascript_can_open_windows_automatically(False)
        self.guest = guest
        for signal, callback in (
            ("decide-policy", self._decide), ("create", self._create), ("load-changed", self._load_changed),
            ("load-failed", self._load_failed), ("web-process-terminated", self._process_terminated),
        ):
            guest.connect(signal, callback)
        context.connect("download-started", self._download_started)
        self.page.pack_end(guest, True, True, 0)
        guest.set_no_show_all(True)  # a new document is shown only after its scope observation
        guest.set_sensitive(False)

    def _decide(self, view, decision, kind):
        policy = self.webkit.PolicyDecisionType
        if view is not self.guest or self.reload:
            decision.ignore()
            return True
        if kind == policy.RESPONSE:
            uri = decision.get_response().get_uri()
            main = getattr(decision, "is_main_frame_main_resource", lambda: False)()
            if main and is_home(uri, self.visit):
                request = decision.get_request()
                if (self.on_home is not None and self.loading and not self.load_redirected and not self.load_committed
                        and is_home(request.get_uri(), self.visit) and request.get_http_method() == "GET"):
                    # The response identifies the main resource if STARTED still exposed the old URI.
                    # It is not a requirement for the usual early return, and is never shown in the guest.
                    self.loading = False
                    self._queue_home(view)
                decision.ignore()
                return True
            if not guest_download(uri, self.visit) and guest_navigation(
                    uri, self.visit, main_frame=main, link=False) != "allow":
                decision.ignore()
                return True
            if decision.is_mime_type_supported():
                return False  # let WebKit handle Content-Disposition and regular responses
            if self.on_home is not None and guest_download(uri, self.visit):
                decision.download()
            else:
                decision.ignore()
            return True
        action = decision.get_navigation_action()
        request = action.get_request()
        uri = request.get_uri()
        get = request.get_http_method() == "GET"
        gesture = action.is_user_gesture() and get and not action.is_redirect()
        marker = is_home(uri, self.visit)
        if kind == policy.NEW_WINDOW_ACTION:
            # A clicked target=_blank can arrive here before create; window.open can go straight to create.
            # Only create hands off, and it never gives WebKit a second view.
            if self.on_home is not None and gesture and not marker and origin_of(uri):
                return False  # WebKit's default policy (use) can ask create
            decision.ignore()
            return True
        # GTK's navigation decision does not identify the frame. Only the view's
        # provisional *main document* load can trigger Home; checking frame_name
        # here would mistake an unnamed iframe for the top level.
        allowed = guest_navigation(uri, self.visit, main_frame=False, link=False) == "allow"
        if kind == policy.NAVIGATION_ACTION and allowed and (
                not marker or (self.on_home is not None and get and not action.is_redirect())):
            return False
        decision.ignore()
        if (self.on_home is None or not gesture or marker
                or action.get_navigation_type() != self.webkit.NavigationType.LINK_CLICKED):
            return True
        # At this signal GTK supplies the link gesture, not its frame identity. A clicked foreign link
        # may open in the browser (never in the guest); only a top-level load can act as Home.
        if guest_navigation(uri, self.visit, main_frame=True, link=True) == "browser":
            browse_guest_link(self.visit, uri)
        return True

    def _create(self, view, action):
        if view is self.guest and self.on_home is not None and self.ready and not self.reload:
            request = action.get_request()
            guest_popup(request.get_uri(), self.visit, gesture=(action.is_user_gesture()
                        and request.get_http_method() == "GET" and not action.is_redirect()))
        return None

    def _load_changed(self, view, event):
        if view is not self.guest or self.reload:
            return
        if event == self.webkit.LoadEvent.STARTED:
            self.load_redirected = False
            if is_home(view.get_uri(), self.visit):
                # GTK supplies the provisional top-level URI at STARTED. Stop
                # outside signal dispatch; an already issued same-origin GET is
                # harmless. Home never waits for the other installation's reply.
                self._queue_home(view)
            else:
                self.load_number += 1
                self.loading = True
                self.load_committed = False
                if self.on_home is None:
                    hold_guest(self.visit)
        elif event == self.webkit.LoadEvent.REDIRECTED:
            self.load_redirected = True
        elif event == self.webkit.LoadEvent.COMMITTED:
            self.committed_uri = view.get_uri()
            self.load_committed = True
            self.ready = False
            view.set_visible(False)
            view.set_sensitive(False)
        elif event == self.webkit.LoadEvent.FINISHED and self.loading and not is_home(view.get_uri(), self.visit):
            # GTK emits FINISHED even after an interrupted load. Only a committed peer document is eligible.
            if not self.load_committed or origin_of(self.committed_uri) != self.visit["origin"]:
                self._interrupted(view)
            elif self.visit["scope"]:
                self._check_scope(view)
            else:
                self._show_guest(view)

    def _queue_home(self, view):
        if self.on_home is not None:
            self.glib.idle_add(self._return_from_page, view, self.visit, self.on_home, self.load_number)

    def _return_from_page(self, view, visit, callback, generation):
        if (self.on_home is callback and self.guest is view and self.visit is visit
                and self.load_number == generation):
            # The GET might have committed by this point. Never show its page on re-entry.
            self.reload = self.reload or is_home(self.committed_uri, visit)
            self.leave()
        return False

    def _check_scope(self, view):
        scope, generation = self.visit["scope"], self.load_number

        def read(marker):
            if view is not self.guest or generation != self.load_number or self.reload:
                return
            if scope_mismatch(scope, marker):
                self._unavailable(view, WRONG_INSTALLATION)
            elif isinstance(marker, str):
                self._show_guest(view)  # a legacy document may have no scope at all
            else:
                self._unavailable(view, "Could not check this page. Return Home and try again.")

        self._evaluate(view, SCOPE_SCRIPT, read, world="ouro-peer-observation")

    @staticmethod
    def _evaluate(view, script, report=None, *, world=None):
        modern = hasattr(view, "evaluate_javascript")

        def done(sender, result, *_):
            value = None
            try:
                js = (sender.evaluate_javascript_finish(result) if modern
                      else sender.run_javascript_finish(result).get_js_value())
                if js.is_boolean():
                    value = js.to_boolean()
                elif js.is_string():
                    value = js.to_string()
            except Exception:
                log.debug("The peer document could not answer.", exc_info=True)
            report(value)

        callback = done if report is not None else None
        if modern:
            view.evaluate_javascript(script, -1, world, None, None, callback, None)
        else:
            view.run_javascript(script, None, callback, None)

    def _show_guest(self, view):
        first = not self.ready
        self.ready, self.loading = True, False
        if self.on_home is None:
            return
        reenter, self.reenter = self.reenter, False
        self._evaluate(view, visibility_script(away=False, main=reenter))
        self._say("")
        view.set_sensitive(True)
        view.show()
        if first:
            view.grab_focus()

    def _unavailable(self, view, message):
        self.reload, self.ready, self.loading = True, False, False
        view.set_sensitive(False)
        view.hide()
        if self.on_home is not None:
            self._say(message)
        else:
            discard_guest(self.visit)

    def _interrupted(self, view):
        if self.ready:  # the provisional load never replaced the checked document
            self.loading = False
            if self.reenter and self.on_home is not None:
                self._show_guest(view)
        else:
            self._unavailable(view, OPEN_FAILED)

    def _load_failed(self, view, _event, uri, error):
        if view is not self.guest or self.reload or not self.loading or is_home(uri, self.visit):
            return True  # already settled or a cancelled return, not a connection failure
        if error is not None and (
                error.matches(self.webkit.policy_error_quark(), self.webkit.PolicyError.FRAME_LOAD_INTERRUPTED_BY_POLICY_CHANGE)
                or error.matches(self.webkit.network_error_quark(), self.webkit.NetworkError.CANCELLED)):
            self._interrupted(view)
            return True
        if origin_of(uri) == self.visit["origin"]:
            self._unavailable(view, OPEN_FAILED)
            return True
        return False

    def _process_terminated(self, view, _reason):
        if view is self.guest:
            if self.on_home is not None:
                self._unavailable(view, OPEN_FAILED)
            else:
                self.reload, self.ready = True, False
                discard_guest(self.visit)

    def _download_started(self, context, download):
        if (self.on_home is not None and self.guest is not None and self.guest.get_context() == context
                and guest_download(download.get_request().get_uri(), self.visit)):
            download.connect("decide-destination", self._save_download, self.on_home)
        else:
            download.cancel()

    def _save_download(self, download, suggested, expected=None):
        if expected is not None and self.on_home is not expected:
            download.cancel()  # a pending offer that belongs to a visit already left, even on the same origin
            return True
        if not self.async_download or self.on_home is None or self.chooser is not None:
            download.cancel()
            if not self.async_download:
                self._say("This WebKit version cannot ask where to save a download. Open the installation in a browser to save it.")
            return True
        response = download.get_response()
        if response is not None and not guest_download(response.get_uri(), self.visit):
            download.cancel()
            return True
        Gtk = self.gtk
        chooser = Gtk.FileChooserNative.new("Save file", self.native, Gtk.FileChooserAction.SAVE, None, None)
        chooser.set_modal(False)
        chooser.set_local_only(True)
        chooser.set_current_name(Path(suggested or "").name or "download")
        self.chooser = chooser, download

        def answered(dialog, response):
            if self.chooser is None or self.chooser[0] is not dialog:
                return
            self.chooser = None
            try:
                path = dialog.get_filename() if response == Gtk.ResponseType.ACCEPT else None
                if path and self.on_home is not None:
                    download.set_destination(Path(path).as_uri())
                else:
                    download.cancel()
            except Exception:
                download.cancel()
                self._say("The selected download could not be saved.")
            finally:
                dialog.destroy()

        chooser.connect("response", answered)
        chooser.show()
        return True  # WebKit 2.40+: wait for explicit destination; don't save to Downloads automatically

    def _cancel_save(self):
        if self.chooser is not None:
            chooser, download = self.chooser
            self.chooser = None
            try:
                chooser.destroy()
            finally:
                download.cancel()

    def _say(self, text):
        self.status.set_text(text)
        self.status.set_visible(bool(text))

    def _paint(self, dark):
        room, ink = ("#0f0f11", "#efeff2") if dark else ("#ffffff", "#20232b")
        self.provider.load_from_data((
            f".peer-strip {{ background-color: {room}; padding: 4px 8px; }}"
            f".peer-ink, .peer-notice {{ color: {ink}; background-color: {room}; }}"
            ".peer-notice { padding: 4px 8px; } .peer-control { border-radius: 999px; padding: 4px 12px; }"
        ).encode())

    def leave(self):
        callback, self.on_home = self.on_home, None
        if callback is None:
            return False
        self.on_panic = None
        try:
            self.stack.set_visible_child(self.primary)
            focus, self.saved_focus = self.saved_focus, None
            if focus is not None and focus.get_mapped():
                focus.grab_focus()
        finally:
            guest = self.guest
            warm = (guest is not None and (self.ready or self.loading) and not self.reload
                    and not is_home(self.committed_uri, self.visit))
            guest_returned(self.visit, callback, (lambda script, report: self._evaluate(guest, script, report))
                           if warm else None, navigating=warm and self.loading, document=lambda: self.load_number)
        self._cancel_save()
        if not warm:
            self._drop_guest()
        elif is_home(guest.get_uri(), self.visit):
            # Native Home or a notification may have won the race with the deferred page Home.
            guest.stop_loading()
        return False

    def _parent_changed(self, shell, _old_parent):
        if shell.get_parent() is None:
            self._detached()

    def _detached(self):
        retire, self.on_detach = self.on_detach, None
        if retire is None:
            return
        retire()
        callback, self.on_home = self.on_home, None
        self.on_panic = self.saved_focus = None
        try:
            self._cancel_save()
        finally:
            try:
                self._drop_guest()
            finally:
                if callback is not None:
                    callback(detached=True)  # there is no primary renderer to show, focus or notify


def _open(window, visit, on_home, on_panic, toolkit):
    try:
        # A queued visit can meet the primary renderer's native fallback. That face is not a guest host.
        browser = window.gui.BrowserView.instances.get(window.uid)
        if (browser is None or browser.pywebview_window is not window
                or browser.webview.get_toplevel() is not window.native):
            on_home(detached=True)
            return False
        peer = _HOSTS.get(id(window))
        if peer is None:
            primary = window.native.get_child()
            if primary is None:
                raise RuntimeError("The primary page no longer exists.")
            peer = _PeerWindow(window.native, primary, toolkit, lambda: _HOSTS.pop(id(window), None))
            _HOSTS[id(window)] = peer
    except Exception:
        log.exception("Peer surfaces could not be built")
        on_home()
        return False
    peer.open(visit, on_home, on_panic)
    return False


def present(window, visit, on_home, on_panic):
    """Accept this visit onto the GTK thread, without claiming it loaded."""
    if (not ui_origin(visit["origin"]) or origin_of(visit["url"]) != visit["origin"]
            or not is_home(visit["home_url"], visit) or not Path(visit["storage_dir"]).is_absolute()
            or not callable(on_home) or not callable(on_panic)):
        return {"ok": False, "error": "The destination or its way home is missing."}
    try:
        toolkit = _toolkit(window)
    except (ImportError, ValueError):
        return {"ok": False, "error": "This window's toolkit cannot show another Ouroboros here."}
    glib, gtk, _, _ = toolkit
    if not isinstance(window.native, gtk.ApplicationWindow):
        return {"ok": False, "error": "This window's toolkit cannot show another Ouroboros here."}
    try:
        # present runs on the bridge call thread, before the GTK turn is queued.
        Path(visit["storage_dir"]).mkdir(mode=0o700, parents=True, exist_ok=True)
    except OSError:
        log.warning("The guest's GTK profile could not be prepared.", exc_info=True)
        return {"ok": False, "error": "The browser profile for this Ouroboros is not available."}
    glib.idle_add(_open, window, dict(visit), on_home, on_panic, toolkit)
    return {"ok": True}


def leave(window, *, expected=None):
    """Return to the primary before opening an OS notification addressed to it."""
    glib, *_ = _toolkit(window)

    def return_home():
        peer = _HOSTS.get(id(window))
        return peer.leave() if peer is not None and (expected is None or peer.on_home is expected) else False

    glib.idle_add(return_home)
