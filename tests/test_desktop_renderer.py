"""A Linux desktop window whose WebKitGTK page renderer ended (#4752), at the pywebview/WebKit boundary.

Stand-ins replace GTK, WebKit and pywebview's window (``gui``, ``native``, its ``before_show`` and ``closed``); the
browser opener, the launcher's live endpoint, Quit and Panic are recorders. No window, browser or process starts.
"""
from __future__ import annotations

import html
import itertools
import sys
import threading
import types
from types import SimpleNamespace

import pytest

from ouroboros import desktop_renderer as renderer
from ouroboros import launcher_startup_failure
from ouroboros.desktop_renderer import MAIN_FACE, RendererWatch
from ouroboros.launcher_onboarding import _SETUP_FACE
from ouroboros.launcher_startup_failure import RETRY, StartupFailure

_ids = itertools.count(1)


class Hook:
    def __init__(self):
        self.handlers = []

    def __iadd__(self, handler):
        self.handlers.append(handler)
        return self

    def __isub__(self, handler):
        self.handlers.remove(handler)
        return self

    def fire(self):
        for handler in list(self.handlers):
            handler()


class Widget:
    """One GTK widget: its children, its text, its signal handlers."""

    def __init__(self, label="", **_properties):
        self.children, self.text, self.markup, self.visible = [], label, "", False
        self.handlers = {}
        self.parent, self.styles = None, []

    def connect(self, name, callback):
        key = next(_ids)
        self.handlers[key] = (name, callback)
        return key

    def disconnect(self, key):
        del self.handlers[key]

    def handler_is_connected(self, key):
        return key in self.handlers

    def emit(self, name, *args):
        for signal, callback in list(self.handlers.values()):
            if signal == name:
                callback(self, *args)

    def add(self, child):
        self.children.append(child)
        child.parent = self

    def pack_start(self, child, _expand, _fill, _padding):
        self.add(child)

    def remove(self, child):
        self.children.remove(child)
        child.parent = None

    def destroy(self):
        self.emit("destroy")
        for child in self.children:
            child.destroy()

    def get_toplevel(self):
        return self if self.parent is None else self.parent.get_toplevel()

    def get_style_context(self):
        return SimpleNamespace(add_provider=lambda provider, priority: self.styles.append(provider.data))

    def get_child(self):
        return self.children[0] if self.children else None

    def get_children(self):
        return list(self.children)

    def show_all(self):
        pass

    def get_visible(self):
        return self.visible

    def set_text(self, text, _length=-1):
        self.text = text

    def get_text(self):
        return self.text

    def set_markup(self, markup):
        self.markup = markup

    def get_buffer(self):
        return self

    def _setter(self, *_args):
        pass

    set_xalign = set_line_wrap = set_selectable = set_border_width = set_editable = _setter
    set_monospace = set_wrap_mode = set_vexpand = _setter


class WebView(Widget):
    pass


class Label(Widget):
    pass


class TextView(Widget):
    pass


class Button(Widget):
    pass


class CssProvider:
    def load_from_data(self, data):
        self.data = data


class World:
    """GTK and WebKit as pywebview's GTK backend exposes them, and what the launcher hands the watch."""

    def __init__(self, endpoint=(8765, "server process")):
        self.server = {"now": endpoint}
        self.opened, self.quits, self.panics, self.idles = [], [], [], []
        self.clipboard = SimpleNamespace(set_text=lambda text, length: self.copied.append(text))
        self.copied = []
        self.gui = SimpleNamespace(
            __name__="webview.platforms.gtk", webkit=SimpleNamespace(WebView=WebView),
            gtk=SimpleNamespace(Label=Label, Box=Widget, Button=Button, TextView=TextView, ScrolledWindow=Widget,
                                Orientation=SimpleNamespace(VERTICAL="v", HORIZONTAL="h"),
                                WrapMode=SimpleNamespace(WORD_CHAR="word-char"),
                                CssProvider=CssProvider, STYLE_PROVIDER_PRIORITY_APPLICATION=600,
                                Clipboard=SimpleNamespace(get=lambda selection: self.clipboard)),
            Gdk=SimpleNamespace(SELECTION_CLIPBOARD="clipboard"),
            glib=SimpleNamespace(idle_add=self.idle_add, markup_escape_text=html.escape))
        self.background = SimpleNamespace(shutdown=threading.Event(), request_quit=lambda: self.quits.append(True),
                                          request_panic=lambda ingress: self.panics.append(ingress))
        self.watch = RendererWatch(lambda: self.server["now"], self.open_url, self.background,
                                    listener_is_current=lambda *_: True)

    def open_url(self, url, *, still_current):
        if still_current():
            self.opened.append(url)

    def idle_add(self, callback, *args):  # GTK's thread runs it now; a source that asks to repeat is a defect
        self.idles.append(callback)
        assert not callback(*args), "an idle source must run once"

    def window(self, *, visible=True, gui=None):
        view, holder, native = WebView(), Widget(), Widget()
        holder.add(view)
        native.add(holder)
        native.visible = visible
        return SimpleNamespace(title="Ouroboros", gui=gui or self.gui, native=native, view=view, holder=holder,
                               events=SimpleNamespace(before_show=Hook(), closed=Hook()))


def texts(widget):
    """What the face's labels and details field say under ``widget``, in order."""
    found = [text for text in (widget.markup, widget.text) if text] if isinstance(widget, (Label, TextView)) else []
    for child in widget.children:
        found += texts(child)
    return found


def buttons(widget):
    found = {child.text: child for child in widget.children if isinstance(child, Button)}
    for child in widget.children:
        found.update(buttons(child))
    return found


def status(window):
    """The line under the commands: what the last one did."""
    return window.native.get_child().children[-1].text


def press(window, label):
    buttons(window.native)[label].emit("clicked")


def end(window, nick="crashed"):
    window.view.emit("web-process-terminated", SimpleNamespace(value_nick=nick))


@pytest.fixture
def linux(monkeypatch):
    monkeypatch.setattr(renderer.sys, "platform", "linux")


@pytest.mark.parametrize("reason", [SimpleNamespace(value_nick="crashed"), "WEBKIT_WEB_PROCESS_EXCEEDED_MEMORY_LIMIT"])
def test_an_ended_renderer_gets_a_native_face_and_the_interface_opens_once(linux, reason):
    world = World()
    window = world.watch.watch(world.window(), MAIN_FACE)
    window.events.before_show.fire()  # pywebview: the native window exists, nothing loaded yet
    window.view.emit("web-process-terminated", reason)
    said = texts(window.native)
    assert said[0] == "<big><b>This window cannot show Ouroboros</b></big>"
    assert said[1].startswith("This window's page renderer stopped (")
    assert "closing it quits Ouroboros" in said[2] and said[3] == "http://127.0.0.1:8765/"
    assert not any("opened" in line for line in said), "the face never claims the browser opened"
    assert window.native.styles == [b"window { background-color: @theme_bg_color; }"]
    assert list(buttons(window.native)) == ["Open in browser", "Panic", "Quit Ouroboros"]
    assert window.holder not in window.native.children, "nothing renders into the dead view again"
    assert world.opened == ["http://127.0.0.1:8765/"]

    end(window)  # a second end of the same window changes nothing
    assert world.opened == ["http://127.0.0.1:8765/"] and len(window.native.children) == 1
    press(window, "Open in browser")  # the owner's own open is always theirs
    assert world.opened == ["http://127.0.0.1:8765/"] * 2
    assert not status(window), "a browser handoff need not give an answer (e.g. a console browser)"
    press(window, "Panic")
    press(window, "Quit Ouroboros")
    assert world.panics == ["desktop_window"] and world.quits == [True]


@pytest.mark.parametrize("nick", ["terminated-by-api", "WEBKIT_WEB_PROCESS_TERMINATED_BY_API"])
def test_an_end_this_process_asked_for_and_a_closed_window_change_nothing(linux, nick):
    world = World()
    window = world.watch.watch(world.window(), MAIN_FACE)
    window.events.before_show.fire()
    end(window, nick)
    assert window.native.children == [window.holder] and world.opened == []

    late = [callback for _, callback in window.view.handlers.values()][0]  # an end GTK queued before the close
    window.native.destroy()  # pywebview's asynchronous closed callback has not started
    assert window.view.handlers == {} and not window.events.before_show.handlers and not window.events.closed.handlers
    late(window.view, SimpleNamespace(value_nick="crashed"))
    assert window.native.children == [window.holder] and world.opened == []
    assert world.watch.refresh(window) is False


@pytest.mark.parametrize(("change", "opens"), [
    ("none", True), ("server stopped", False), ("same port, new process", False), ("other port", False),
    ("window closed", False)])
def test_a_hidden_window_opens_at_its_first_show_only_for_the_server_it_verified(linux, change, opens):
    """The automatic open is rechecked when it happens, not when the end arrived: a quit, Panic or stop leaves no
    endpoint; a restart on the same port is another process; a closed window opens nothing."""
    world = World()
    window = world.watch.watch(world.window(visible=False), MAIN_FACE)
    window.events.before_show.fire()
    end(window)
    assert world.opened == [] and "http://127.0.0.1:8765/" in texts(window.native)
    if change == "server stopped":
        world.server["now"] = None
    elif change == "same port, new process":
        world.server["now"] = (8765, "its successor")
    elif change == "other port":
        world.server["now"] = (8766, "server process")
    elif change == "window closed":
        window.native.destroy()
    window.native.emit("show")
    window.native.emit("show")  # shown again: still one open
    assert world.opened == (["http://127.0.0.1:8765/"] if opens else [])


def test_one_automatic_open_per_launcher_from_setup_to_the_main_window(linux):
    world = World()
    setup = world.watch.watch(world.window(), _SETUP_FACE)
    setup.events.before_show.fire()
    end(setup)
    assert world.opened == ["http://127.0.0.1:8765/onboarding"]
    assert "Closing this window continues starting Ouroboros." in texts(setup.native)[2]
    assert "Panic" not in buttons(setup.native)
    setup.native.destroy()  # active Setup closes; Main's renderer fails the same way
    main = world.watch.watch(world.window(), MAIN_FACE)
    main.events.before_show.fire()
    end(main)
    assert world.opened == ["http://127.0.0.1:8765/onboarding"], "no second automatic tab"
    assert "http://127.0.0.1:8765/" in texts(main.native)


@pytest.mark.parametrize("core", ["current", "serving neither page"])
def test_both_setup_windows_are_watched_before_the_backend_starts(monkeypatch, core):
    """The wizard gets Setup's face (its live address, no Panic); the two-404 notice its own words and no address.
    Each window is watched once, before ``webview.start`` creates its native widget (``before_show``)."""
    from ouroboros import launcher_onboarding as host

    steps, windows, watched = [], [], []
    webview = types.ModuleType("webview")
    webview.windows = windows
    webview.create_window = lambda title, **kw: windows.append(SimpleNamespace(title=title, **kw)) or windows[-1]
    webview.start = lambda **kw: steps.append("start")
    monkeypatch.setitem(sys.modules, "webview", webview)
    monkeypatch.setattr(host, "_setup_page_status", lambda port: 405 if core == "current" else 404)
    monkeypatch.setattr(host, "_main_page_status", lambda port: 404)
    monkeypatch.setattr(host, "NativeAppearance", lambda: SimpleNamespace(attach=lambda window: None))
    monkeypatch.setattr(host, "fit_to_work_area", lambda window: None)
    monkeypatch.setattr(host, "paint_room", lambda window: steps.append("paint"))
    outcome = host.present_first_run_onboarding(
        {}, 8765, open_external_url=lambda url: {}, attach=lambda window: steps.append("attach"),
        renderer=SimpleNamespace(watch=lambda window, face: steps.append("watch") or watched.append((window, face))))
    assert steps.count("watch") == 1 and steps[-1] == "start" and [window for window, _ in watched] == windows
    assert steps.count("paint") == 1 and steps.index("paint") < steps.index("start")
    face = watched[0][1]
    if core == "current":
        assert outcome == {"saved": False, "restart_required": False}
        assert face is _SETUP_FACE and (face.path, face.panic) == ("/onboarding", False)
    else:
        heading, message, hint = host._NO_SETUP
        assert outcome is None and face == renderer.Face(heading, f"{message} {hint}")
        assert (face.path, face.panic, face.details) == (None, False, "")


def test_without_a_live_server_the_face_says_so_and_opens_nothing(linux):
    world = World(endpoint=None)
    window = world.watch.watch(world.window(), MAIN_FACE)
    window.events.before_show.fire()
    end(window)
    assert "Its local server is not answering right now." in texts(window.native) and world.opened == []
    assert not any("is running" in line for line in texts(window.native))
    press(window, "Open in browser")
    assert world.opened == [] and not status(window), "the address row already explains the missing endpoint"


@pytest.mark.parametrize("initially_serving", [True, False])
def test_fallback_address_and_manual_open_follow_the_live_generation(linux, initially_serving):
    world = World(endpoint=(8765, object()) if initially_serving else None)
    current = [MAIN_FACE]
    window = world.watch.watch(world.window(), lambda: current[0])
    window.events.before_show.fire()
    end(window)
    native_face = window.native.get_child()
    opens = ["http://127.0.0.1:8765/"] if initially_serving else []
    assert world.opened == opens
    world.server["now"] = None
    world.watch.endpoint_changed()
    said = texts(window.native)
    assert "Its local server is not answering right now." in said and not any("http://" in line for line in said)
    press(window, "Open in browser")
    assert world.opened == opens and not status(window)

    world.server["now"] = (8877, object())
    world.watch.endpoint_changed()
    assert window.native.get_child() is native_face  # replace the address, not the face or the focused buttons
    assert "http://127.0.0.1:8877/" in texts(window.native) and world.opened == opens and not status(window)
    press(window, "Open in browser")
    assert world.opened == [*opens, "http://127.0.0.1:8877/"]

    old_open = buttons(window.native)["Open in browser"]
    world.background.shutdown.set()  # Quit has latched even if the server still exists
    world.watch.endpoint_changed()
    assert not any("http://" in line for line in texts(window.native))
    old_open.emit("clicked")
    world.background.shutdown.clear()  # separate control: the fuse, not Quit, owns this window
    current[0] = renderer.Face("Ouroboros stopped", "The server did not restart.", panic=True)
    assert world.watch.refresh(window)
    world.watch.endpoint_changed()
    old_open.emit("clicked")
    assert "Open in browser" not in buttons(window.native) and world.opened == [*opens, "http://127.0.0.1:8877/"]


@pytest.mark.parametrize(("notice", "quit_before_native"), [
    ("setup", False), ("two 404s", False), ("startup failed", False), ("startup failed", True), ("git", False),
])
def test_quit_reaches_the_captured_pre_main_gtk_view_without_shown(linux, monkeypatch, tmp_path, notice, quit_before_native):
    from ouroboros import launcher_background as lb, launcher_onboarding as host

    world = World(endpoint=None)
    windows, ui_jobs, closes = [], [], []
    webview = SimpleNamespace(windows=windows)
    stopped = threading.Event()
    if notice == "startup failed":
        stopped.set()  # main latched its failed start, not an explicit Quit
    monkeypatch.setattr(lb, "indicator_class", lambda: None)
    monkeypatch.setattr(lb, "native_notifier", lambda *a: None)
    monkeypatch.setattr("ouroboros.config.DATA_DIR", tmp_path)
    monkeypatch.setattr(lb, "threading", SimpleNamespace(
        Event=threading.Event, Lock=threading.Lock, RLock=threading.RLock,
        Thread=lambda target, **_kw: SimpleNamespace(start=target)))
    background = lb.Background(lambda: background.end_setup(lambda: None, windows), lambda: 0, stopped)
    world.watch._background = background
    world.gui.glib.idle_add = lambda callback, *args: ui_jobs.append(lambda: callback(*args))
    world.gui.BrowserView = SimpleNamespace(instances={})

    class Unshown(Hook):
        def wait(self, *_args):
            pytest.fail("the dead WebView never became shown")

    def create_window(title, **kwargs):
        window = world.window()
        window.uid = "master"
        window.events.shown = Unshown()
        window.destroy = lambda: pytest.fail("public Window.destroy waits for shown")
        window.js_api = kwargs.get("js_api")
        windows.append(window)
        return window

    def start(**kwargs):
        [window] = windows
        if quit_before_native:
            background.request_quit()
            assert not ui_jobs, "no native recipient until before_show"

        def close_view():
            window.native.destroy()
            del world.gui.BrowserView.instances[window.uid]
            windows.remove(window)
            closes.append(window)

        world.gui.BrowserView.instances[window.uid] = SimpleNamespace(pywebview_window=window, close_window=close_view)
        window.events.before_show.fire()
        end(window)
        assert "Quit Ouroboros" in buttons(window.native)
        if notice in {"two 404s", "git"}:
            assert window.js_api is None and "Open in browser" not in buttons(window.native)
        if not quit_before_native:
            press(window, "Quit Ouroboros")
        assert background.owner_exit.is_set() and not closes and windows == [window]
        (close,) = ui_jobs
        assert not close()
        assert closes == [window] and not windows and not world.gui.BrowserView.instances

    webview.start, webview.create_window = start, create_window
    if notice == "startup failed":
        StartupFailure(3, "1.2.3", tmp_path).show(webview, lambda window: None, world.watch.watch, background=background)
    elif notice == "git":
        launcher_startup_failure.show_git_required(None, webview=webview, background=background,
                                                   attach=lambda window: None, watch=world.watch.watch)
    else:
        monkeypatch.setitem(sys.modules, "webview", webview)
        monkeypatch.setattr(host, "_setup_page_status", lambda port: 405 if notice == "setup" else 404)
        monkeypatch.setattr(host, "_main_page_status", lambda port: 404)
        monkeypatch.setattr(host, "paint_room", lambda window: None)
        monkeypatch.setattr(host, "NativeAppearance", lambda: SimpleNamespace(attach=lambda window: None))
        monkeypatch.setattr(host, "fit_to_work_area", lambda window: None)
        host.present_first_run_onboarding({}, 8765, open_external_url=lambda url: {},
                                          background=background, renderer=world.watch, stopping=stopped.is_set)
    assert len(closes) == 1 and background._setup_notice is None and not world.opened


@pytest.mark.parametrize("intent", ["automatic", "manual"])
@pytest.mark.parametrize("change", ["none", "legacy", "new generation", "listener retired", "unreadable", "close", "quit"])
def test_renderer_open_rechecks_inside_the_detached_worker(linux, monkeypatch, tmp_path, intent, change):
    import launcher
    from ouroboros import server_process

    proc = SimpleNamespace(pid=42, poll=lambda: None)
    world = World(endpoint=(8765, proc))
    queued, submitted, readings = [], [], []
    binding = {"pid": proc.pid, "port": 8765, "fingerprint": {"start_time": "test"}}
    records = {"main": binding}

    def read(root):
        assert root is tmp_path and in_worker
        readings.append(root)
        if change == "unreadable":
            raise ValueError("unreadable binding")
        return records

    in_worker = False
    monkeypatch.setattr(server_process, "read_service_bindings", read)
    for name, value in {"DATA_DIR": tmp_path, "_agent_proc": proc, "_generation_at": ("127.0.0.1", 8765),
                        "_generation_binding": None if change == "legacy" else (proc, binding),
                        "_shutdown_event": world.background.shutdown, "_agent_start": None,
                        "_agent_stopping": None}.items():
        monkeypatch.setattr(launcher, name, value)
    world.watch = RendererWatch(launcher._ready_setup_endpoint, launcher._open_browser_detached, world.background,
                                listener_is_current=launcher._setup_listener_is_current)
    monkeypatch.setattr(launcher, "IS_LINUX", True)
    monkeypatch.setenv("OUROBOROS_DESKTOP_ENV_SAVED", "1")
    monkeypatch.setattr(launcher, "host_environment", lambda: {})
    monkeypatch.setattr(launcher, "threading", SimpleNamespace(
        Thread=lambda target, **opts: SimpleNamespace(start=lambda: queued.append(target))))
    monkeypatch.setattr(launcher.subprocess, "run", lambda command, **opts: (
        submitted.append(command[-3]), SimpleNamespace(returncode=0))[1])
    window = world.watch.watch(world.window(), MAIN_FACE)
    window.events.before_show.fire()
    end(window)
    if intent == "manual":
        queued.clear()  # only execute the manual worker
        press(window, "Open in browser")
    assert len(queued) == 1 and not submitted
    if change == "new generation":
        launcher._agent_proc = SimpleNamespace(poll=lambda: None)  # even reuse of the same port is not the same request
    elif change == "listener retired":
        records.clear()  # the process remains alive after closing its listener
    elif change == "close":
        window.native.destroy()
    elif change == "quit":
        world.background.shutdown.set()  # Panic latches the same shutdown event
    in_worker = True
    queued[0]()
    assert submitted == (["http://127.0.0.1:8765/"] if change in {"none", "legacy"} else [])
    assert len(readings) == int(change in {"none", "listener retired", "unreadable"})
    if change in {"listener retired", "unreadable"}:
        assert "Its local server is not answering right now." in texts(window.native) and not status(window)


def test_manual_open_recovers_the_address_and_a_late_refresh_respects_retirement(linux):
    world = World(endpoint=(8765, object()))
    workers, answers, queued = [], [], []
    world.watch = RendererWatch(lambda: world.server["now"], lambda url, *, still_current: workers.append(still_current),
                                world.background, listener_is_current=lambda *_: answers.pop(0))
    window = world.watch.watch(world.window(), MAIN_FACE)
    window.events.before_show.fire()
    end(window)  # the automatic open waits in workers
    world.gui.glib.idle_add = lambda callback, *args: queued.append(lambda: callback(*args))
    live, gone = "http://127.0.0.1:8765/", "Its local server is not answering right now."

    def check(answer, *, press_open=True):
        answers.append(answer)
        if press_open:
            press(window, "Open in browser")
        return workers.pop()()

    def gtk():
        while queued:
            queued.pop(0)()
        return texts(window.native)[3]

    assert check(False, press_open=False) is False and gtk() == gone  # unreadable at the automatic open
    assert check(True) is True and gtk() == live  # the owner's next Open finds it answering
    assert check(True) is True and not queued  # a plain success posts nothing
    assert check(False) is False and gtk() == gone
    assert check(True) is True and check(False) is False  # recovered, then retired before GTK ran the first refresh
    queued.pop(0)()
    assert texts(window.native)[3] == gone
    world.watch.endpoint_changed()  # the lifecycle still lists the same process
    assert gtk() == gone
    assert world.watch.refresh(window) and gtk() == gone
    world.server["now"] = (8765, object())  # the same port, but a new process
    world.watch.endpoint_changed()
    assert gtk() == live


def test_gtk_refresh_queued_before_native_destroy_does_not_render(linux):
    world = World()
    window = world.watch.watch(world.window(), MAIN_FACE)
    window.events.before_show.fire()
    end(window)
    face = window.native.get_child()
    world.gui.glib.idle_add = world.idles.append
    assert world.watch.refresh(window)
    window.native.destroy()
    assert not world.idles[0]() and window.native.get_child() is face


def test_a_failure_face_names_no_address_and_keeps_its_details(linux, tmp_path, monkeypatch):
    world = World()
    monkeypatch.setattr(renderer, "threading", SimpleNamespace(Thread=lambda target, **kw: SimpleNamespace(start=target)))
    world.watch._endpoint = lambda: pytest.fail("a failure's face reads no server")
    failure = StartupFailure(3, "1.2.3", tmp_path, "Traceback: boom")
    window = world.watch.watch(world.window(), failure.face())
    window.events.before_show.fire()
    end(window)
    said = texts(window.native)
    assert said[0] == "<big><b>Ouroboros failed to start</b></big>" and said[2] == f"{failure.what_failed} {RETRY}"
    assert failure.details in said and not any("http://" in line for line in said) and world.opened == []
    assert list(buttons(window.native)) == ["Copy details", "Open logs folder", "Quit Ouroboros"]
    press(window, "Copy details")
    assert world.copied == [failure.details] and status(window) == "Details copied."
    opened_folders = []
    monkeypatch.setattr(launcher_startup_failure, "open_path_external", opened_folders.append)
    press(window, "Open logs folder")
    assert opened_folders == [tmp_path] and status(window) == ""

    def refused(path):
        raise OSError("no file manager")

    monkeypatch.setattr(launcher_startup_failure, "open_path_external", refused)
    press(window, "Open logs folder")
    assert status(window) == f"The logs folder did not open: {tmp_path}", "a notice's details hold only an address"


def test_the_startup_failed_window_is_watched_with_its_facts_before_the_backend_starts(tmp_path):
    failure = StartupFailure(3, "1.2.3", tmp_path, "Traceback: boom")
    steps, made = [], []
    webview = SimpleNamespace(start=lambda **kw: steps.append("start"),
                              create_window=lambda title, **kw: made.append(SimpleNamespace(**kw)) or made[-1])
    failure.show(webview, lambda window: steps.append("attach"), lambda window, face: steps.append((window, face)))
    window, face = steps[1]
    assert steps[0] == "attach" and steps[2] == "start" and window is made[0] and window.html == failure.document()
    assert (face.heading, face.text, face.path, face.details, face.panic) == (
        failure.heading, f"{failure.what_failed} {RETRY}", None, failure.details, False)


def test_refresh_reports_only_an_ended_renderer_and_shows_the_current_facts(linux, tmp_path):
    world = World()
    current = [MAIN_FACE]
    window = world.watch.watch(world.window(), lambda: current[0])
    assert world.watch.refresh(window) is False  # not yet shown
    window.events.before_show.fire()
    assert world.watch.refresh(window) is False and world.idles == []  # its page renders: load into it
    end(window)
    failure = StartupFailure(-6, "1.2.3", tmp_path, crashes=5, window_sec=120)
    current[0] = failure.face(panic=True)
    assert world.watch.refresh(window) is True and len(world.idles) == 1
    said = texts(window.native)
    assert said[0] == "<big><b>Ouroboros stopped</b></big>" and failure.what_failed in said[2]
    assert not any("http://" in line for line in said)
    assert list(buttons(window.native)) == ["Copy details", "Open logs folder", "Panic", "Quit Ouroboros"]
    assert len(window.native.children) == 1, "the earlier face is replaced, not stacked"
    assert world.opened == ["http://127.0.0.1:8765/"]


@pytest.mark.parametrize("platform", ["darwin", "win32"])
def test_other_platforms_are_untouched(monkeypatch, platform):
    monkeypatch.setattr(renderer.sys, "platform", platform)
    world = World()
    window = world.window()
    assert world.watch.watch(window, MAIN_FACE) is window
    assert not window.events.before_show.handlers and not window.events.closed.handlers


def test_other_backends_and_windows_without_events_are_untouched(linux):
    world = World()
    qt = world.window(gui=SimpleNamespace(__name__="webview.platforms.qt"))
    world.watch.watch(qt, MAIN_FACE)
    qt.events.before_show.fire()
    assert qt.view.handlers == {} and world.watch.refresh(qt) is False
    bare = SimpleNamespace(title="no events")  # a stand-in without pywebview's events stays as it is
    assert world.watch.watch(bare, MAIN_FACE) is bare
