"""Close the exact native startup window, before the reusable pywebview 'master' id moves on."""

from __future__ import annotations


class PreMainClose:
    """One captured GUI recipient for Setup's completion/handoff and the launcher's Quit.

    Quit may owe its close before the backend exists. GTK is ready at before_show: its
    WebView can die before shown. Other backends first take an early Quit when shown
    (WinForms then has its handle). Never call a dispatcher under the closer lock.
    """

    def __init__(self, window, windows, lock) -> None:
        self.window, self._windows, self._lock = window, windows, lock
        self._post = self._destroy = None
        self._ready = self._quit_pending = self._quit_sent = False
        window.events.before_show += self._capture
        window.events.shown += self._shown

    def _capture(self) -> None:
        window = self.window
        gui, native = window.gui, window.native
        backend = gui.__name__.rsplit(".", 1)[-1]
        if backend == "gtk":
            view = gui.BrowserView.instances.get(window.uid)
            if view is None or view.pywebview_window is not window:
                return  # a uid alone cannot close a different view

            def close_gtk():
                if gui.BrowserView.instances.get(window.uid) is view:
                    view.close_window()

            self._post, self._destroy = gui.glib.idle_add, close_gtk
            self._dispatch_quit(ready=True)
        elif backend == "cocoa":
            from PyObjCTools import AppHelper

            self._post, self._destroy = AppHelper.callAfter, native.close
        elif backend == "winforms":
            from System import Action

            self._post, self._destroy = lambda callback: native.BeginInvoke(Action(callback)), native.Close
        elif backend == "qt":
            class Closer(gui.QtCore.QObject):
                posted = gui.QtCore.Signal(object)

                @gui.QtCore.Slot(object)
                def run(self, callback):
                    callback()

            closer = Closer(native)
            closer.posted.connect(closer.run)
            self._post, self._destroy = closer.posted.emit, native.destroy_

    def _shown(self) -> None:
        if self._post is None:
            # An adapter without a native recipient uses the public close, but only
            # after the readiness bit pywebview sets after starting this callback.
            gui = getattr(self.window, "gui", None)
            if getattr(gui, "__name__", "") == "webview.platforms.gtk":
                return
            self.window.events.shown.wait()
            self._post, self._destroy = lambda callback: callback(), self.window.destroy
        self._dispatch_quit(ready=True)

    def quit_when_ready(self) -> None:
        self._dispatch_quit(request=True)

    def _dispatch_quit(self, *, ready=False, request=False) -> None:
        with self._lock:
            self._ready |= ready
            self._quit_pending |= request
            if not (self._ready and self._quit_pending) or self._quit_sent:
                return
            self._quit_sent = True
        self.close(lambda: True)

    def close(self, active, *, handed_off=None) -> None:
        """Queue on the native loop; recheck the same window and the caller's intent there."""
        def close_bound():
            if self.window in self._windows and active():
                self._destroy()
                if handed_off is not None and self.window not in self._windows:
                    handed_off()

        if self._post is not None and self.window in self._windows and active():
            self._post(close_bound)
