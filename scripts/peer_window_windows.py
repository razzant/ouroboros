"""Owner choice №9 in a real Windows window (``launcher_peer_windows``, WinForms and WebView2): Home's Main, Velm's
own Main and project in the same window, and back. The journey, the two installations and the evidence are
``scripts/peer_window_pair.py``; this file is the window's native side.

``python -m scripts.peer_window_windows --evidence-dir DIR`` on a disposable Windows runner with the desktop extras
and Microsoft's Edge WebView2 Runtime (``CI=true`` there, or ``--disposable-runner``) writes ``DIR/windows.json`` and
the nine named pair frames: each shown WebView2's ``CapturePreviewAsync`` and the strip's own
``DrawToBitmap``, laid where they stand in the Form; nothing reads the screen. Presses in the guest are trusted
renderer input (DevTools ``Input.dispatchMouseEvent``), so its Home control navigates as a person's click does.
Besides the shared journey it checks that the guest is a second WebView2 in the same Form, without host objects or
web messages, under the strip, and Cancel and Save on separate downloads from Velm's Files. Exit status as in
``peer_window_pair``.
"""
from __future__ import annotations

import functools
import importlib.metadata
import json
import pathlib
import platform
import stat
import sys
import threading
from typing import Any, Callable

if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from scripts import peer_window_pair as pair  # noqa: E402

SCHEMA = pair.SCHEMA
runner_refusal = functools.partial(pair.runner_refusal, wanted="win32")


class Evidence(pair.Evidence):
    witness = "windows"


def _download_entries(folder: pathlib.Path) -> dict[str, int | None]:
    """Names and ordinary-file sizes in this disposable folder; None is not a valid temporary file."""
    entries = {}
    for path in folder.iterdir():
        try:
            info = path.lstat()
        except FileNotFoundError:  # an engine rename can race the listing; never infer absence from it
            entries[path.name] = None
        else:
            ordinary = stat.S_ISREG(info.st_mode) and not (
                getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)
            entries[path.name] = info.st_size if ordinary else None
    return entries


def _final_name(name: str) -> bool:
    return name.rstrip(". ").casefold() == pair.FILE_NAME.casefold()


def _download_evidence(entries: dict[str, int | None]) -> dict:
    """Project at most two entries, without recording paths, arbitrary names or data."""
    def shape(name: str) -> str:
        suffix = pathlib.Path(name).suffix.lower()
        return "final" if _final_name(name) else (
            suffix if suffix in {".crdownload", ".tmp"} else "other suffix" if suffix else "no suffix")

    return {"count": len(entries), "target_present": any(map(_final_name, entries)),
            "entries": [{"name_kind": shape(name), "regular_bytes": size}
                        for name, size in list(entries.items())[:2]]}


class Windows:
    """The window's native side for ``pair.Journey``: every WinForms or WebView2 call on the Form's UI thread."""

    START = {"gui": "edgechromium"}
    HOME_STAYS_LOCAL = False  # WebView2 may start the Home address's GET before NavigationStarting is cancelled

    def __init__(self, window: Any, evidence: pair.Evidence, work: pathlib.Path) -> None:
        self.window, self.evidence, self.work = window, evidence, work

    def gui(self, action: Callable[[Any], Any], timeout: float = 15.0) -> Any:
        from System import Action

        box: dict = {}
        done = threading.Event()
        form = self.window.native

        def run() -> None:
            try:
                box["value"] = action(form)
            except BaseException as exc:  # handed to the waiting worker
                box["error"] = exc
            finally:
                done.set()

        form.BeginInvoke(Action(run))
        if not done.wait(timeout):
            raise TimeoutError("the Form's UI thread did not answer")
        if "error" in box:
            raise box["error"]
        return box.get("value")

    def task(self, action: Callable[[Any], Any], timeout_ms: int = 15000) -> Any:
        task = self.gui(action)
        if not task.Wait(timeout_ms):
            raise TimeoutError("the browser's asynchronous call did not complete")
        return task

    @staticmethod
    def find(form: Any, name: str) -> Any:
        found = list(form.Controls.Find(name, True))
        return found[0] if len(found) == 1 else None

    def view(self, form: Any, guest: bool) -> Any:
        if not guest:
            return form.webview
        view = self.find(form, "peer-webview")
        if view is None:
            raise RuntimeError("there is not exactly one guest WebView2")
        return view

    def js(self, guest: bool, expression: str) -> str | None:
        answer = json.loads(str(self.task(lambda form: self.view(form, guest).CoreWebView2.ExecuteScriptAsync(
            expression)).Result))
        return answer if isinstance(answer, str) else None

    def surface(self) -> dict:
        def read(form: Any) -> dict:
            panel, location = self.find(form, "peer-surface"), self.find(form, "peer-location")
            guest = self.find(form, "peer-webview")
            return {"shown": bool(panel is not None and panel.Visible),
                    "home_visible": bool(form.webview.Visible),
                    "guest_visible": bool(guest is not None and guest.Visible and guest.Width > 0 and guest.Height > 0
                                          and guest.FindForm().Handle.Equals(form.Handle)),
                    "status": str(location.Text) if location is not None and location.Visible else ""}

        return self.gui(read)

    def press(self, selector: str) -> None:
        """A person's click on SELECTOR in the guest: trusted renderer input to the control's own handler.

        Home uses location.assign; WebView2 need not mark that navigation IsUserInitiated.
        """
        box = json.loads(self.js(True, pair.CENTRE % json.dumps(selector)) or "null")
        if box is None:
            raise RuntimeError(f"{selector} is not in the guest")
        for kind in ("mousePressed", "mouseReleased"):
            data = json.dumps({"type": kind, "x": box[0], "y": box[1], "button": "left", "clickCount": 1})
            self.task(lambda form, data=data: self.view(form, True).CoreWebView2.CallDevToolsProtocolMethodAsync(
                "Input.dispatchMouseEvent", data))
        self.evidence.facts.setdefault("guest_presses", []).append("trusted renderer click")

    def strip(self, name: str) -> None:
        def press(form: Any) -> None:
            button = self.find(form, f"peer-{name}")
            if button is None or not (button.Visible and button.Enabled):
                raise RuntimeError(f"the strip's {name} control is not there to press")
            button.PerformClick()  # the real WinForms control and its handler

        self.gui(press)

    def facts(self) -> dict:
        import webview

        def read(form: Any) -> dict:
            view = form.webview
            return {"windows": platform.version(), "build": sys.getwindowsversion().build,
                    "machine": platform.machine(), "python": platform.python_version(),
                    "pywebview": importlib.metadata.version("pywebview"), "renderer": str(webview.guilib.renderer),
                    "webview2": str(view.CoreWebView2.Environment.BrowserVersionString),
                    "sdk": str(view.GetType().Assembly.GetName().Version)}

        return self.gui(read)

    def shot(self, path: pathlib.Path) -> None:
        """PATH: each shown WebView2's own capture and the strip's own drawing, laid where they stand in the Form."""
        from Microsoft.Web.WebView2.Core import CoreWebView2CapturePreviewImageFormat as Format
        from System.Drawing import Bitmap, Color, Graphics, Image, Point, Rectangle
        from System.Drawing.Imaging import ImageFormat
        from System.IO import MemoryStream

        def parts(form: Any) -> list:
            controls = [form.webview, self.find(form, "peer-webview"), self.find(form, "peer-strip")]
            return [(control, form.PointToClient(control.PointToScreen(Point(0, 0))), control.Width, control.Height,
                     hasattr(control, "CoreWebView2"))
                    for control in controls if control is not None and control.Visible]

        layers = []
        for control, place, width, height, web in self.gui(parts):
            if web:
                stream = MemoryStream()
                self.task(lambda form, control=control, stream=stream: control.CoreWebView2.CapturePreviewAsync(
                    Format.Png, stream))
                stream.Position = 0
                layers.append((Image.FromStream(stream), place, width, height))
            else:
                def draw(form: Any, control: Any = control, width: int = width, height: int = height) -> Any:
                    bitmap = Bitmap(width, height)
                    control.DrawToBitmap(bitmap, Rectangle(0, 0, width, height))
                    return bitmap

                layers.append((self.gui(draw), place, width, height))

        def compose(form: Any) -> None:
            size = form.ClientSize
            canvas = Bitmap(size.Width, size.Height)
            painter = Graphics.FromImage(canvas)
            try:
                painter.Clear(Color.White)
                for image, place, width, height in layers:
                    painter.DrawImage(image, Rectangle(place.X, place.Y, width, height))
                canvas.Save(str(path), ImageFormat.Png)
            finally:
                painter.Dispose()
                canvas.Dispose()
                for image, *_ in layers:
                    image.Dispose()

        self.gui(compose)

    # -- what only this window has ------------------------------------------------------------------------------
    def extras(self, journey: pair.Journey) -> None:
        def measure(form: Any) -> dict:
            view, strip = self.view(form, True), self.find(form, "peer-strip")
            top = strip.PointToClient(view.PointToScreen(view.ClientRectangle.Location)).Y
            settings = view.CoreWebView2.Settings
            return {"host_objects": bool(settings.AreHostObjectsAllowed),
                    "web_messages": bool(settings.IsWebMessageEnabled), "guest_top": int(top),
                    "strip_height": int(strip.Height), "guest_height": int(view.Height),
                    "guests": len(list(form.Controls.Find("peer-webview", True)))}

        layout = self.gui(measure)
        self.evidence.facts["layout"] = layout
        journey.check("Velm is the only guest under the strip, without this app's channels",
                      not layout["host_objects"] and not layout["web_messages"] and layout["guests"] == 1
                      and layout["guest_top"] >= layout["strip_height"]
                      and layout["guest_height"] > 3 * layout["strip_height"], layout)

    def download(self, journey: pair.Journey, folder: pathlib.Path) -> None:
        cancelled = folder.with_name("cancelled-downloads")
        cancelled.mkdir()
        self._download_choice(journey, cancelled, accept=False)
        self._download_choice(journey, folder, accept=True)

    def _download_choice(self, journey: pair.Journey, folder: pathlib.Path, *, accept: bool) -> None:
        choice = "Save" if accept else "Cancel"
        folder = folder.absolute()
        saved = folder / pair.FILE_NAME
        journey.require(f"Windows {choice} uses a fresh destination", not any(folder.iterdir()))

        def set_destination(form: Any) -> bool:
            profile = self.view(form, True).CoreWebView2.Profile
            profile.DefaultDownloadFolderPath = str(folder)
            return pathlib.Path(str(profile.DefaultDownloadFolderPath)) == folder

        journey.require("WebView2 reports the isolated Downloads folder before the click", self.gui(set_destination))

        def state(operation: Any) -> tuple[str, str]:
            return str(operation.State), str(operation.InterruptReason)

        def choose(form: Any) -> tuple | None:
            save, cancel = (self.find(form, name) for name in ("peer-save", "peer-cancel-download"))
            location = self.find(form, "peer-location")
            if not (location is not None and location.Visible and all(
                    button is not None and button.Visible and button.Enabled for button in (save, cancel))):
                return None
            args = self.window._peer_windows.download.args
            operation = args.DownloadOperation
            entries = _download_entries(folder)
            detail = {"offer_matches": str(location.Text) == f"Save {pair.FILE_NAME}?",
                      "expected_destination": pathlib.Path(str(args.ResultFilePath)) == saved,
                      "cancel_armed": bool(args.Cancel), "state": state(operation), **_download_evidence(entries)}
            # The engine can allocate a provisional file before the deferral settles. A different
            # name (even .crdownload) is not proof of staging: only the terminal checks below
            # distinguish it from unexpected output. Never accept the final name before consent.
            ok = (detail["offer_matches"] and detail["expected_destination"] and detail["cancel_armed"]
                  and detail["state"] == ("InProgress", "None") and not detail["target_present"]
                  and len(entries) <= 1 and all(size is not None and size <= len(pair.FILE_BYTES)
                                               for size in entries.values()))
            if ok:
                (save if accept else cancel).PerformClick()  # the visible WinForms control in the same UI turn
            return operation, ok, detail

        journey.press("#files-download")
        operation, pressed, before = journey.wait(
            "visible WebView2 Save and Cancel with their offer", lambda: self.gui(choose), timeout=15)
        journey.require(f"Windows presses {choice} on a pending offer with no final file", pressed, before)

        expected = ("Completed", "None") if accept else ("Interrupted", "UserCanceled")
        expected_entries = {pair.FILE_NAME: len(pair.FILE_BYTES)} if accept else {}

        def observe() -> tuple:
            return self.gui(lambda _: state(operation)), _download_entries(folder)

        def settled(result: tuple) -> bool:
            after, entries = result
            # Terminal state and filesystem cleanup need not arrive together. Never wait a
            # published final away on Cancel, even if it subsequently disappears.
            if not accept and any(map(_final_name, entries)):
                return True
            return after[0] != "InProgress" and (after != expected or entries == expected_entries)

        after, entries = journey.settle(observe, settled, timeout=20)
        detail = {"state": after, **_download_evidence(entries)}
        if accept:
            journey.require("Windows Save completes with one file and the exact served bytes",
                            after == expected and entries == expected_entries and saved.read_bytes() == pair.FILE_BYTES,
                            detail)
        else:
            journey.require("Windows Cancel interrupts the download and leaves the fresh folder empty",
                            after == expected and not entries, detail)


def main(argv: list[str] | None = None) -> int:
    return pair.main(argv, __doc__ or "", Windows, Evidence, runner_refusal)


if __name__ == "__main__":
    raise SystemExit(main())
