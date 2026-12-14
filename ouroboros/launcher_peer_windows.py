"""An unbridged WebView2 guest inside pywebview 5.4's existing WinForms window.

The Form and its primary WebView2 stay mounted. A single warm guest may keep
its DOM on return; all other peers keep their ordinary site storage on disk.
The guest uses the stock WinForms control, never pywebview's EdgeChrome wrapper
(which installs the local bridge). The SDK bundled by 5.4 is 1.0.2957.106. Native
controls, callbacks and the approved origin are host-owned even during load.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
import re
import sys
from types import SimpleNamespace

from ouroboros.launcher_peer import (
    GUEST_DOCUMENT_START, OPEN_FAILED, SCOPE_SCRIPT, WRONG_INSTALLATION, browse_guest_link, discard_guest, guest_download,
    guest_navigation, guest_popup, guest_returned, hold_guest, origin_of, scope_mismatch, visibility_script,
)


log = logging.getLogger("launcher.peer.windows")
_KEY = re.compile(r"[0-9a-f]{64}\Z")


def _native(form):
    # WinForms has already loaded pythonnet and the same assemblies as our guest.
    from webview.platforms import winforms
    if not winforms.is_chromium or not isinstance(form, winforms.WinForms.Form):
        return None
    from webview.platforms.edgechromium import CoreWebView2CreationProperties, WebView2
    from System import Action
    from System.Drawing import ColorTranslator, ContentAlignment
    from System.Threading.Tasks import TaskScheduler

    if not isinstance(form.webview, WebView2):
        return None
    return SimpleNamespace(forms=winforms.WinForms, create=WebView2, props=CoreWebView2CreationProperties,
                           action=Action, color=ColorTranslator.FromHtml, alignment=ContentAlignment,
                           scheduler=TaskScheduler)


def _navigation(uri, visit, *, redirect=False, gesture=False):
    # Top-level NavigationStarting only. Home's click may call location.assign;
    # WebView2 does not promise IsUserInitiated for page script. Dismissal grants nothing.
    if uri.startswith("blob:") and guest_download(uri, visit):
        return "allow"  # Files fetches a blob before clicking its own download link
    action = guest_navigation(uri, visit, main_frame=True, link=gesture and not redirect)
    return "block" if action == "home" and redirect else action


def _control(cls, **properties):
    control = cls()
    for name, value in properties.items():
        setattr(control, name, value)
    return control


def present(window, visit, on_home, on_panic):
    """Schedule presentation on the Form's STA; acceptance is not navigation or login."""
    if sys.platform != "win32":
        return {"ok": False, "error": "This window does not use Windows WebView2."}
    visit = dict(visit)
    if not _KEY.fullmatch(visit["key"]) or not Path(visit["storage_dir"]).is_absolute():
        return {"ok": False, "error": "This Ouroboros has no local browser profile."}
    try:
        form = window.native
        native = _native(form)
        if native is None:
            return {"ok": False, "error": "Opening another Ouroboros needs Microsoft Edge WebView2."}

        def show():
            surface = getattr(window, "_peer_windows", None)
            try:
                if surface is None:
                    surface = window._peer_windows = _PeerSurface(form, native)
                surface.open(visit, on_home, on_panic)
            except Exception:
                log.exception("The peer window could not open.")
                if surface is not None and surface.on_home is on_home:
                    surface.presentation_failed()
                else:
                    on_home()

        form.BeginInvoke(native.action(show))
    except Exception:
        log.exception("The Windows peer view could not be scheduled.")
        return {"ok": False, "error": "The desktop window is not available."}
    return {"ok": True}


def leave(window, *, expected=None):
    """Queue after present even if its UI turn has not yet created a peer surface."""
    form = window.native
    from System import Action

    def return_home():
        surface = getattr(window, "_peer_windows", None)
        if surface is not None and (expected is None or surface.on_home is expected):
            surface.home()

    form.BeginInvoke(Action(return_home))


@dataclass
class _Download:
    args: object
    deferral: object
    filename: str

    def finish(self, accepted=False):
        try:
            self.args.Cancel = not accepted
        finally:
            self.deferral.Complete()


class _PeerSurface:
    def __init__(self, form, native):
        self.form, self.native = form, native
        self.primary = form.webview
        self.guest = None
        self.on_home = self.on_panic = None
        self.download = None
        forms = native.forms
        self.panel = _control(forms.Panel, Name="peer-surface", Dock=forms.DockStyle.Fill, Visible=False)
        self.body = _control(forms.Panel, Dock=forms.DockStyle.Fill)
        height = round(40 * form.DeviceDpi / 96)
        self.strip = _control(forms.TableLayoutPanel, Name="peer-strip", Dock=forms.DockStyle.Top, Height=height,
                              RowCount=1, ColumnCount=5, Padding=forms.Padding(8, 2, 8, 2))
        self.location = _control(forms.Label, Name="peer-location", Dock=forms.DockStyle.Fill, AutoEllipsis=True,
                                 TextAlign=native.alignment.MiddleLeft, UseMnemonic=False)
        self.failure_tip = forms.ToolTip()
        self.home_button = self._button("peer-home", "Home", self.home)
        self.save_button = self._button("peer-save", "Save to Downloads", lambda: self._finish_download(True))
        self.cancel_button = self._button("peer-cancel-download", "Cancel", self._finish_download)
        self.panic_button = self._button("peer-panic", "Panic · This computer", self.panic)
        self.panic_button.Margin = forms.Padding(16, 0, 0, 0)
        for index, control in enumerate((self.home_button, self.location, self.save_button,
                                         self.cancel_button, self.panic_button)):
            control.TabIndex = index
            self.strip.ColumnStyles.Add(forms.ColumnStyle(forms.SizeType.Percent, 100) if index == 1
                                        else forms.ColumnStyle(forms.SizeType.AutoSize))
            self.strip.Controls.Add(control, index, 0)
        self.strip.RowStyles.Add(forms.RowStyle(forms.SizeType.Percent, 100))
        self.panel.Controls.Add(self.body)
        self.panel.Controls.Add(self.strip)  # WinForms docks the last control first
        form.Controls.Add(self.panel)
        form.Disposed += self._closed

    def _button(self, name, text, callback):
        forms = self.native.forms
        button = _control(forms.Button, Name=name, Text=text, AccessibleName=text, AutoSize=True,
                          Dock=forms.DockStyle.Fill, Margin=forms.Padding(0, 0, 4, 0),
                          Padding=forms.Padding(8, 0, 8, 0))
        button.Click += lambda *_: callback()
        return button

    def post(self, callback):
        self.form.BeginInvoke(self.native.action(callback))

    def _paint(self, dark):
        forms = self.native.forms
        if forms.SystemInformation.HighContrast:
            # Keep the system palette and press/focus rendering in its contrast themes.
            from System.Drawing import SystemColors
            self.panel.BackColor, self.location.ForeColor = SystemColors.Window, SystemColors.WindowText
            for button in (self.home_button, self.save_button, self.cancel_button, self.panic_button):
                button.UseVisualStyleBackColor = True
            return
        color = self.native.color
        self.panel.BackColor = color("#0f0f11" if dark else "#fafbfc")
        self.location.ForeColor = color("#efeff2" if dark else "#20232b")
        for button in (self.home_button, self.save_button, self.cancel_button, self.panic_button):
            button.BackColor = color("#242426" if dark else "#ffffff")
            button.ForeColor = self.location.ForeColor
        self.panic_button.ForeColor = color("#fe9498" if dark else "#b52b3b")

    def status(self, message=""):
        visit = self.guest.visit
        where = f"{visit['label']} · {visit['origin']}"
        if self.download is not None:
            # The name gets the strip's width while the choice is pending, even with a long host/name.
            words = f"Save {self.download.filename}?"
            self.location.Text, self.location.AccessibleName = words, f"{words} · {where}"
        else:
            self.location.Text = self.location.AccessibleName = f"{where} · {message}" if message else where
        self.failure_tip.SetToolTip(self.location, self.location.AccessibleName)
        self._show_file_buttons(self.download is not None)

    def _show_file_buttons(self, visible):
        self.save_button.Visible = self.cancel_button.Visible = visible

    def open(self, visit, on_home, on_panic):
        self.on_home, self.on_panic = on_home, on_panic
        self.failure_tip.Hide(self.primary)
        # An updated scope/origin never inherits an already loaded page.
        if self.guest and (self.guest.message or any(
                self.guest.visit[key] != visit[key] for key in ("key", "url", "scope", "storage_dir"))):
            self._finish_download(False)
            self._drop_guest()
        created = self.guest is None
        if created:
            self.guest = _Guest(self, visit)
        self.guest.visit = visit
        self._paint(visit["dark"])
        self.status("Opening…" if created else self.guest.message)
        self.panel.Visible = True
        self.panel.BringToFront()
        self.primary.Hide()
        self.home_button.Focus()
        if created:
            self.guest.start()
        else:
            self.guest.view.ZoomFactor = visit["zoom"]
            self.guest.restore()

    def panic(self):
        # No waits, browser callbacks, disposal or disk work ahead of the local stop.
        if self.on_panic is not None:
            self.on_panic()

    def home(self, *, keep=True):
        callback, self.on_home = self.on_home, None
        self.on_panic = None
        if callback is None:
            return
        try:
            self.panel.Hide()
            self.primary.Show()
            self.primary.Focus()
        finally:
            guest = self.guest
            warm = bool(keep and guest and not guest.message and (guest.ready or guest.navigation_id is not None))
            try:
                guest_returned(guest.visit if guest is not None else {}, callback, guest.evaluate if warm else None,
                               navigating=warm and guest.loading, document=lambda: guest.navigation_id)
            finally:
                self._finish_download(False)
                # A healthy hidden view stays live. Explicit WebView2 suspension can finish after re-entry;
                # eviction on suspension failure also loses the very work Home promised to keep.
                if warm:
                    guest.reenter = False
                else:
                    self._drop_guest()

    def presentation_failed(self):
        self.home(keep=False)
        if not self.form.IsDisposed:
            self.failure_tip.Show("Could not open the other Ouroboros in this window.", self.primary, 6000)

    def _drop_guest(self):
        guest, self.guest = self.guest, None
        if guest is not None:
            discard_guest(guest.visit)
            guest.dispose()

    def _closed(self, *_):
        try:
            self._finish_download(False)
            self._drop_guest()
            self.failure_tip.Dispose()
        finally:
            if self.on_home is not None:
                callback, self.on_home = self.on_home, None
                callback()
            self.on_panic = None

    def ask_download(self, guest, args):
        args.Handled = True  # don't open WebView2's separate downloads flyout
        args.Cancel = True
        if (self.on_home is None or self.guest is not guest or self.download is not None or
                not guest.ready or not guest_download(str(args.DownloadOperation.Uri), guest.visit)):
            return
        # Defer before returning to the message pump. We do not set ResultFilePath: the engine keeps its
        # Downloads location and default collision handling. Nothing is saved without a native press.
        filename = Path(str(args.ResultFilePath or "")).name or "download"
        pending = self.download = _Download(args, args.GetDeferral(), filename)
        try:
            self.status(guest.message)
        except Exception:
            self.download = None
            pending.finish()
            raise

    def _finish_download(self, accepted=False):
        pending, self.download = self.download, None
        if pending is not None:
            try:
                pending.finish(accepted)
            except Exception:
                log.exception("The peer download could not be settled.")
            if self.guest and not self.form.IsDisposed:
                self.status(self.guest.message)


class _Guest:
    def __init__(self, surface, visit):
        self.surface, self.visit = surface, visit
        self.core = None
        self.navigation_id = None
        self.loading = True
        self.ready = False
        self.reenter = False
        self.message = ""
        native = surface.native
        self.view = native.create()
        self.view.Name = "peer-webview"
        self.view.Dock = native.forms.DockStyle.Fill
        self.view.Visible = False
        self.view.DefaultBackgroundColor = native.color("#0f0f11" if visit["dark"] else "#ffffff")
        props = native.props()
        props.UserDataFolder = visit["storage_dir"]
        props.set_IsInPrivateModeEnabled(False)  # this profile's own cookies and ordinary drafts survive eviction
        self.view.CreationProperties = props
        self.view.CoreWebView2InitializationCompleted += self._initialized
        surface.body.Controls.Add(self.view)

    def start(self):
        # Initialization is asynchronous, even though the Form is already running.
        self.view.EnsureCoreWebView2Async(None)

    def _current(self):
        return self.surface.guest is self and self.surface.on_home is not None

    def _initialized(self, _sender, args):
        if not self._current():
            return
        if not args.IsSuccess:
            self.surface.post(lambda: self._current() and self.surface.presentation_failed())
            return
        try:
            self.core = self.view.CoreWebView2
            settings = self.core.Settings
            settings.AreHostObjectsAllowed = False
            settings.IsWebMessageEnabled = False
            settings.AreDevToolsEnabled = False
            settings.AreDefaultScriptDialogsEnabled = False
            self.core.NavigationStarting += self._starting
            self.core.FrameNavigationStarting += self._frame_starting
            self.core.NavigationCompleted += self._completed
            self.core.NewWindowRequested += self._popup
            self.core.LaunchingExternalUriScheme += self._external_scheme
            self.core.DownloadStarting += self._download
            self.core.ProcessFailed += self._process_failed
            self._script_done(self.core.AddScriptToExecuteOnDocumentCreatedAsync(GUEST_DOCUMENT_START), self._armed)
        except Exception:
            log.exception("The unbridged peer browser could not be configured.")
            self.surface.post(lambda: self._current() and self.surface.presentation_failed())

    def _armed(self, installed):
        if not self._current():
            return  # no request started; Home already had nothing to keep
        if not installed:
            self.surface.presentation_failed()
            return
        try:
            self.view.ZoomFactor = self.visit["zoom"]
            self.core.Navigate(self.visit["url"])
        except Exception:
            log.exception("The guest page could not start loading.")
            self.surface.presentation_failed()

    def _starting(self, _sender, args):
        uri = str(args.Uri)
        action = _navigation(uri, self.visit, redirect=args.IsRedirected, gesture=args.IsUserInitiated)
        # Let the same-origin transition finish if Home races it (notably the GET after sign-in).
        # Every document begins away; no hidden navigation can take the native strip or open a browser.
        retained = self.surface.guest is self
        if not retained or action != "allow" or (not self._current() and origin_of(uri) != self.visit["origin"]):
            args.Cancel = True
            if self._current() and action == "home":
                visit = self.visit
                self.surface.post(lambda: self._current() and self.visit is visit and self.surface.home())
            elif self._current() and action == "browser":
                browse_guest_link(self.visit, uri)
            elif self._current():
                self.surface.status("This address is outside this Ouroboros.")
            return
        self.navigation_id = args.NavigationId
        self.loading = True
        if not self._current():
            hold_guest(self.visit)
        self.surface._finish_download(False)
        if self.visit["scope"]:
            self.view.Hide()  # reveal the new document only after checking its advertised identity

    def _frame_starting(self, _sender, args):
        args.Cancel = self.surface.guest is not self or guest_navigation(
            str(args.Uri), self.visit, main_frame=False, link=False) != "allow"

    def _completed(self, _sender, args):
        if self.surface.guest is not self or args.NavigationId != self.navigation_id:
            return
        # The builtin sign-in is an HTTP 401 document, not a failed network load. Check its advertised
        # scope just like the post-login document; never substitute a native auth handler.
        sign_in = getattr(args, "HttpStatusCode", None) == 401 and origin_of(str(self.core.Source)) == self.visit["origin"]
        if not args.IsSuccess and not sign_in:
            if str(args.WebErrorStatus) == "OperationCanceled" and self.ready:
                # The guest's own link can become a download instead of replacing its document.
                self._ready()
            else:
                self.fail(OPEN_FAILED)
            return
        nav_id = args.NavigationId
        if not self.visit["scope"]:
            self._ready()
            return
        # Read one public cosmetic value, no page-supplied commands and no blocking on the renderer.
        try:
            self.evaluate(SCOPE_SCRIPT, lambda result: self._checked(nav_id, result))
        except Exception:
            log.exception("The peer scope could not be read.")
            self.fail("Could not check this page. Return Home and try again.")

    def evaluate(self, script, report=None):
        task = self.core.ExecuteScriptAsync(script)
        if report is not None:
            def decoded(raw):
                try:
                    value = json.loads(raw)
                except (TypeError, ValueError):
                    value = None
                report(value)

            self._script_done(task, decoded)

    def _script_done(self, task, report):
        from System import Action, String
        from System.Threading.Tasks import Task

        def done(finished):
            report(None if finished.IsFaulted or finished.IsCanceled else str(finished.Result or ""))

        task.ContinueWith(Action[Task[String]](done),
                          self.surface.native.scheduler.FromCurrentSynchronizationContext())

    def _checked(self, nav_id, result):
        if self.surface.guest is not self or self.navigation_id != nav_id:
            return
        if not isinstance(result, str):
            self.fail("Could not check this page. Return Home and try again.")
        elif scope_mismatch(self.visit["scope"], result):
            self.fail(WRONG_INSTALLATION)
        else:
            self._ready()

    def restore(self):
        self.reenter = True
        if self.ready and not self.loading:
            self._ready()

    def _ready(self):
        self.loading = False
        self.ready = True
        self.message = ""
        if not self._current():
            return
        first = not self.view.Visible
        self.view.Show()
        if first:
            self.view.Focus()
        self.surface.status()
        reenter, self.reenter = self.reenter, False
        try:
            self.evaluate(visibility_script(away=False, main=reenter))
        except Exception:
            log.debug("Could not tell the guest page it is shown.", exc_info=True)

    def fail(self, message):
        self.loading = self.ready = False
        self.message = message
        self.view.Hide()
        if self._current():
            self.surface.status(message)
        else:
            discard_guest(self.visit)
            self.surface.post(lambda: self.surface.guest is self and not self._current() and self.surface._drop_guest())

    def _popup(self, _sender, args):
        args.Handled = True
        if self._current():
            guest_popup(str(args.Uri), self.visit, gesture=bool(args.IsUserInitiated))

    @staticmethod
    def _external_scheme(_sender, args):
        args.Cancel = True

    def _download(self, _sender, args):
        self.surface.ask_download(self, args)

    def _process_failed(self, _sender, args):
        if str(args.ProcessFailedKind) not in {"BrowserProcessExited", "RenderProcessExited"}:
            return
        if self.surface.guest is self:
            self.fail("The browser view stopped. Return Home and try again.")

    def dispose(self):
        self.view.Dispose()  # WinForms removes this child and WebView2 releases its own controller
