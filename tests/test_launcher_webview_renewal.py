"""The macOS main window's fresh WKWebView after the owner's Restart or a completed Update (#2791), with stand-ins.

pywebview's Cocoa BrowserView registry, its ``WebKitHost`` views, the NSWindow, AppKit, Foundation, WebKit, WebKit's script
messages and AppKit's main thread (with a clock the tests move) are stand-ins, so this runs on every CI OS. What it pins is
the contract of ``ouroboros/launcher_webview_renewal.py`` and of the launcher around it:

- whose exit 42 it was comes from what the exited process itself wrote, through its real producers: the owner's Restart
  door, or the update attempt that process began, past its own check and before any boot; never a marker alone;
- nothing joins the first open; afterwards only the top-level document of the named view, at its own root, is heard;
- the window keeps its view until a fresh one shows its document for the same generation before a deadline; a step
  without a result, a Stop, another process, port or generation gives it back, into the window again if needed, and
  never navigates to an endpoint that is not the ready, owned one;
- a page is asked about an unsaved change only once nothing more reaches it (its view hidden, the window's keyboard
  elsewhere), so a change made after the owner's Restart and before the swap is asked about, in this process and before
  an exec; one its editor can save here gets one AppKit sheet in the page's words: Stay (Return, Esc) settles the
  window, only the other button asks for the fresh view, which leaves just what was offered; elsewhere or unanswered it
  comes at once and says so; another sheet is not added to, its end asks the page there then, and Quit waits for none;
  the page writes nothing from an exit 42 until a generation answers at its address;
- the newest record goes whole, however large, to that one successor's own storage as an argument, at whatever port, only
  once that generation's chat page names the record's profile; where that storage refuses it the window keeps its page;
  otherwise only that something may have stayed goes; the replaced page is asked to let nothing of its own go;
- an exec hands its successor the same record in a file only the two hold, and the successor brings it the same way; one
  that could not carry it whole is refused, and the window keeps its page.

Not proven here (the native check's): that a hidden view without the window's keyboard takes no more input, that AppKit
posts a sheet's end and lets Quit pass one as its headers say, that WebKit gives the fresh view working web content and
GPU processes, runs the staging function in it before the root (web/tests/window_handover.test.js runs its text) and
says when its storage refuses, attributes messages as these stand-ins do, that an exec through the signed entry keeps the
descriptor, and what the window shows meanwhile.
"""
from __future__ import annotations

import ast
import inspect
import json
import logging
import os
import pathlib
import re
import stat
import sys
import threading
import types
import urllib.parse

import pytest

from ouroboros import launcher_context_menu as context_menu
from ouroboros import launcher_webview_renewal as renewal
from ouroboros.launcher_page_zoom import PageZoom
from ouroboros.launcher_window_chrome import WindowChrome

REPO = pathlib.Path(__file__).resolve().parents[1]
FRAME = (0.0, 0.0, 1100.0, 750.0)
ROOT, MOVED = "http://127.0.0.1:8765", "http://127.0.0.1:8771"
PROOF = ROOT + renewal.PROOF_PATH
PROFILE = "0123456789abcdef"
LOST = {renewal.STAGED: ""}  # what a page takes as: something may have stayed behind


def whole(record):
    return {renewal.STAGED: PROFILE, f"{renewal.STAGED}:{PROFILE}": record}


# -- stand-ins --------------------------------------------------------------------------------------------------------
class MainThread:
    """AppHelper's callAfter and callLater: everything in due order, on a clock the test moves; ``at_once`` runs a call
    right away, its delay over, as the main thread would while the lifecycle thread waits for it."""

    def __init__(self):
        self.now, self._sequence, self.items, self.at_once = 0.0, 0, [], False

    def __call__(self, callback, *args, after=None):
        if self.at_once:
            return callback(*args)
        self._sequence += 1
        self.items.append((self.now + (after or 0.0), self._sequence, callback, args))

    def run(self, seconds=0.0):
        end = self.now + seconds
        while due := sorted((item for item in self.items if item[0] <= end + 1e-9), key=lambda item: item[:2]):
            self.items.remove(due[0])
            self.now = max(self.now, due[0][0])
            due[0][2](*due[0][3])
        self.now = end


class Flag:
    def __init__(self, is_set=True):
        self._set = is_set

    def is_set(self):
        return self._set


class Handlers:
    """A pywebview event: ``+=`` registers a handler."""

    def __init__(self):
        self.items = []

    def __iadd__(self, item):
        self.items.append(item)
        return self


class Url:
    def __init__(self, text):
        self._text = text

    def absoluteString(self):  # noqa: N802 (Foundation)
        return self._text


class Error:
    def __init__(self, domain, code):
        self._domain, self._code = domain, code

    def domain(self):
        return self._domain

    def code(self):
        return self._code

    def userInfo(self):  # noqa: N802 (Foundation)
        raise AssertionError("an error's own words or address are never read")


class Configuration:
    def __init__(self):
        self.added = []

    def userContentController(self):  # noqa: N802 (WebKit)
        return types.SimpleNamespace(addScriptMessageHandler_name_=lambda handler, name: self.added.append((handler, name)))


class WebKitHost:
    """pywebview's WKWebView subclass: a load ends when the test says so, a script answers as ``answer`` says."""

    made: list = []
    refuse = False
    main_thread = None

    def __init__(self):
        self.in_window, self._frame = None, FRAME
        self.retains = self.releases = 0
        self.configuration_ = self.ui = self.nav = None
        self.agent, self.zoom, self.hidden = "", None, False
        self.address, self.pending, self.loads, self.takes_loads = "", "", [], 99
        self.blank, self.scripts, self.asked = [], [], []
        self.session, self.answer, self.late = {}, "runs", None  # its own sessionStorage; what its script does
        self.page = "clear one"  # its page's answer to the question (window_handover.js `asked`): words, an Error or None
        self.reachable_when_asked = []  # at each question, whether input could still reach it

    @classmethod
    def alloc(cls):
        return cls()

    def initWithFrame_configuration_(self, frame, configuration):  # noqa: N802 (WebKit)
        if WebKitHost.refuse:
            raise RuntimeError("stand-in WebKit refused the view")
        self._frame, self.configuration_ = frame, configuration
        WebKitHost.made.append(self)
        return self

    def frame(self):
        return self._frame

    def window(self):
        return self.in_window

    def retain(self):
        self.retains += 1
        return self

    def release(self):
        self.releases += 1

    def configuration(self):
        return self.configuration_

    def UIDelegate(self):  # noqa: N802 (WebKit)
        return self.ui

    def navigationDelegate(self):  # noqa: N802 (WebKit)
        return self.nav

    def setUIDelegate_(self, delegate):  # noqa: N802 (WebKit)
        self.ui = delegate

    def setNavigationDelegate_(self, delegate):  # noqa: N802 (WebKit)
        self.nav = delegate

    def customUserAgent(self):  # noqa: N802 (WebKit)
        return self.agent

    def setCustomUserAgent_(self, agent):  # noqa: N802 (WebKit)
        self.agent = agent

    def setHidden_(self, hidden):  # noqa: N802 (AppKit)
        self.hidden = hidden

    def setPageZoom_(self, factor):  # noqa: N802 (WebKit)
        self.zoom = factor

    def loadRequest_(self, request):  # noqa: N802 (WebKit)
        if len(self.loads) < self.takes_loads:
            self.pending = request.absoluteString()
            self.loads.append(self.pending)

    def isLoading(self):  # noqa: N802 (WebKit)
        return bool(self.pending)

    def finish(self):
        self.address, self.pending = self.pending, ""

    def fail(self):
        self.pending = ""

    def URL(self):  # noqa: N802 (WebKit)
        return Url(self.address) if self.address else None

    def callAsyncJavaScript_arguments_inFrame_inContentWorld_completionHandler_(  # noqa: N802 (WebKit)
            self, body, arguments, frame, world, done):
        self.scripts.append((body, dict(arguments), frame, world, self.address))
        self.late = done
        if self.answer in ("runs", "full"):  # "full": its own storage takes a word, not a record
            taken = not (self.answer == "full" and arguments["record"])
            if taken and arguments["say"]:
                if arguments["record"]:
                    self.session[f"{arguments['key']}:{arguments['whose']}"] = arguments["record"]
                self.session[arguments["key"]] = arguments["whose"]
                if arguments["left"]:
                    self.session[f"{arguments['key']}:left"] = "1"
            WebKitHost.main_thread(done, taken, None)
        elif self.answer == "refuses":
            WebKitHost.main_thread(done, None, Error("WKErrorDomain", 4))

    def evaluateJavaScript_completionHandler_(self, script, done):  # noqa: N802 (WebKit)
        self.asked.append((script, done))
        if script == renewal._UNSAVED:
            responder = getattr(self.in_window, "first_responder", None)
            self.reachable_when_asked.append(not self.hidden or responder is self)
            if self.page is not None:
                WebKitHost.main_thread(done, *((None, self.page) if isinstance(self.page, Error) else (self.page, None)))

    def loadHTMLString_baseURL_(self, html, base):  # noqa: N802 (WebKit)
        self.blank.append((html, base))

    def removeFromSuperview(self):  # noqa: N802 (AppKit)
        pass


class Panel:
    """A sheet's own window, which stops the application's termination while it is open unless told otherwise (NSWindow.h)."""

    def __init__(self):
        self.stops_quit = True

    def setPreventsApplicationTerminationWhenModal_(self, stops):  # noqa: N802 (AppKit)
        self.stops_quit = stops


class Alert:
    """AppKit's NSAlert, shown as a sheet: its words and buttons, and the handler its sheet ends with."""

    shown: list = []

    @classmethod
    def alloc(cls):
        return cls()

    def init(self):
        self.title = self.text = ""
        self.buttons, self.style, self.done, self.panel = [], None, None, Panel()
        return self

    def setAlertStyle_(self, style):  # noqa: N802 (AppKit)
        self.style = style

    def setMessageText_(self, text):  # noqa: N802 (AppKit)
        self.title = text

    def setInformativeText_(self, text):  # noqa: N802 (AppKit)
        self.text = text

    def addButtonWithTitle_(self, title):  # noqa: N802 (AppKit)
        self.buttons.append(title)
        return title

    def window(self):
        return self.panel

    def beginSheetModalForWindow_completionHandler_(self, window, done):  # noqa: N802 (AppKit)
        assert window.sheet is None, "one sheet at a time"
        window.sheet, self.done = self, done
        Alert.shown.append(self)


STAY, FRESH, STOPPED = 1000, 1001, -1000  # NSAlertFirstButtonReturn, NSAlertSecondButtonReturn, NSModalResponseStop


class Key:
    """An NSEvent of a key: its code and the window it goes to."""

    def __init__(self, code, window):
        self._code, self._window = code, window

    def keyCode(self):  # noqa: N802 (AppKit)
        return self._code

    def window(self):
        return self._window


class NativeWindow:
    """An NSWindow: one content view, one first responder, at most one sheet. A sheet is attached until AppKit orders it
    out after its handler (NSAlert.h; with ``slow``, when the test says so), and that end is posted to its observers."""

    def __init__(self):
        self.content, self.first_responder, self.sheet = None, "untouched", None
        self.slow, self.observers = False, {}

    def attachedSheet(self):  # noqa: N802 (AppKit)
        return None if self.sheet is None else self.sheet.panel

    def endSheet_returnCode_(self, panel, code):  # noqa: N802 (AppKit)
        assert self.sheet is not None and self.sheet.panel is panel
        self.sheet.done(code)
        if not self.slow:
            self.sheet_gone()

    def sheet_gone(self):
        self.sheet = None
        for block in list(self.observers.values()):
            block(None)

    def endSheet_(self, panel):  # noqa: N802 (AppKit)
        self.endSheet_returnCode_(panel, STOPPED)

    def setContentView_(self, view):  # noqa: N802 (AppKit)
        if self.content is not None:
            self.content.in_window = None
        self.content, view.in_window = view, self

    def makeFirstResponder_(self, responder):  # noqa: N802 (AppKit)
        self.first_responder = responder


class PywebviewWindow:
    def __init__(self, uid="main"):
        self.uid, self.real_url, self._quote_menu_origin = uid, ROOT, ""
        self.events = types.SimpleNamespace(shown=Flag(), loaded=Handlers(), before_show=Handlers())


class Message:
    """A WKScriptMessage: WebKit's own word on the view, the frame, its document and the origin it came from."""

    def __init__(self, view, body, main=True, origin=("http", "127.0.0.1", 8765), at=None):
        self._view, self._body, self._main, self._origin = view, body, main, origin
        self._at = at or "%s://%s:%d/" % origin

    def webView(self):  # noqa: N802 (WebKit)
        return self._view

    def body(self):
        return self._body

    def frameInfo(self):  # noqa: N802 (WebKit)
        protocol, host, port = self._origin
        origin = types.SimpleNamespace(protocol=lambda: protocol, host=lambda: host, port=lambda: port)
        request = types.SimpleNamespace(URL=lambda: Url(self._at))
        return types.SimpleNamespace(isMainFrame=lambda: self._main, securityOrigin=lambda: origin, request=lambda: request)


class World:
    """One main window over one server generation after another."""

    def __init__(self, data_dir, repo_dir):
        self.data_dir, self.repo_dir = data_dir, repo_dir
        self.main_thread, self.mouse, self.moving = MainThread(), 0, False
        self.window, self.native = PywebviewWindow(), NativeWindow()
        self.original = WebKitHost()
        self.original.configuration_, self.original.address = Configuration(), ROOT + "/"
        self.original.ui = self.original.nav = self.delegate = object()
        self.original.agent = "Ouroboros stand-in agent"
        self.native.setContentView_(self.original)  # pywebview's first finished navigation
        self.browser = types.SimpleNamespace(webview=self.original, window=self.native, url=ROOT)
        self.registry = types.SimpleNamespace(instances={self.window.uid: self.browser}, WebKitHost=WebKitHost)
        self.endpoint, self.adopted, self.views = (8765, object()), [], []
        self.document = 1.0  # which document the window shows, by its title bar's script (WindowChrome.document)
        self.profiles, self.asked = {}, []  # the profile a port's generation serves (PROFILE unless named); ports asked
        self.transfers = []  # what each turn that found every window windowed ran: the view reachable before and after
        self.owner = self.renewal()

    def renewal(self, carried=None):
        """This window's renewal; ``carried``: what a predecessor's exec handed it."""
        def profile_of(port):
            self.asked.append(port)
            return self.profiles.get(port, PROFILE)

        return renewal.MainViewRenewal(
            self.window, lambda: self.endpoint, adopt=(lambda view, origin: self.adopted.append((view, origin)),),
            waits=(lambda: self.moving,), second_view=lambda: self.views.append(len(WebKitHost.made)),
            on_appkit=self.main_thread, data_dir=self.data_dir, repo_dir=self.repo_dir, carried=carried,
            document=lambda: self.document, profile_of=profile_of, off_appkit=lambda work: work())

    def transfer(self, final, cancelled=lambda: False):
        """``launcher_window_chrome.transfer_when_windowed``: ``final`` in a turn of the main thread, which the lifecycle
        thread (the test's own) waits for; what reaches the window's view before and after that turn."""
        before = self.reachable()
        final()
        self.transfers.append((before, self.reachable()))
        return True

    def reachable(self):
        return not self.original.hidden or self.native.first_responder is self.original

    def exited(self, pid=None, due=False, handoff=lambda windowed: None):
        """The observed exit 42 of server ``pid`` (this process's own unless named) through the launcher's renewal, with
        the changed launcher's exec when ``due``: ``handoff`` runs as ``exec_source_launcher`` does, through ``windowed``."""
        self.owner.after_restart_exit(os.getpid() if pid is None else pid, due, handoff, self.transfer)

    def owner_exit(self, due=False, handoff=lambda windowed: None):
        """The owner's Restart as that generation's own door records it, then its observed exit 42."""
        from ouroboros.delegate_recovery import prepare_owner_restart

        prepare_owner_restart(self.data_dir)
        self.exited(due=due, handoff=handoff)

    def ready(self, port=8765):
        """The next generation answers on ``port``; the fresh view this began, or None."""
        made = len(WebKitHost.made)
        self.endpoint = (port, object())
        self.owner.generation_ready()
        self.main_thread.run()
        return WebKitHost.made[-1] if len(WebKitHost.made) > made else None

    def restart(self, port=8765):
        self.owner_exit()
        return self.ready(port)

    def to_settling(self, fresh):
        fresh.finish()
        self.main_thread.run(renewal.STEP_SEC)

    def to_placed(self, fresh):
        self.to_settling(fresh)
        self.main_thread.run(renewal.SETTLE_SEC)

    def did_finish(self, view):
        """pywebview's didFinishNavigation: it serves only the view its BrowserView names, once into the window."""
        view.finish()
        if view.nav is not None and self.browser.webview is view and view.window() is None:
            self.native.setContentView_(view)
            self.native.makeFirstResponder_(view)
        self.main_thread.run(renewal.WAIT_SEC)

    def renew(self, port=8765):
        fresh = self.restart(port)
        self.to_placed(fresh)
        self.did_finish(fresh)
        return fresh

    def say(self, record, unsent=True, view=None, scope=PROFILE, **frame):
        body = {"scope": scope, "record": record, "unsent": unsent}
        self.owner.heard(Message(view or self.browser.webview, body, **frame))

    def kept(self):
        """The window has the view it began with, visible and named; nothing of it was retired."""
        return (self.browser.webview is self.original and self.browser.url == ROOT and not self.original.hidden
                and self.native.content is self.original and self.original.releases == 0)


@pytest.fixture
def world(monkeypatch, tmp_path):
    monkeypatch.setattr(WebKitHost, "made", [])
    monkeypatch.setattr(WebKitHost, "refuse", False)
    made = World(tmp_path / "data", tmp_path / "repo")
    monkeypatch.setattr(WebKitHost, "main_thread", made.main_thread)
    appkit, foundation, webkit = (types.ModuleType(name) for name in ("AppKit", "Foundation", "WebKit"))
    monitors = made.monitors = []
    appkit.NSEvent = types.SimpleNamespace(
        pressedMouseButtons=lambda: made.mouse,
        addLocalMonitorForEventsMatchingMask_handler_=lambda mask, handler: monitors.append(handler) or handler,
        removeMonitor_=monitors.remove)
    appkit.NSAlert, appkit.NSAlertStyleWarning, appkit.NSEventMaskKeyDown = Alert, "warning", 1 << 10
    appkit.NSAlertFirstButtonReturn, appkit.NSAlertSecondButtonReturn = STAY, FRESH
    monkeypatch.setattr(Alert, "shown", [])

    class Center:
        def addObserverForName_object_queue_usingBlock_(self, name, window, queue, block):  # noqa: N802 (Foundation)
            assert (name, window, queue) == (appkit.NSWindowDidEndSheetNotification, made.native, None)
            observer = object()
            window.observers[observer] = block
            return observer

        def removeObserver_(self, observer):  # noqa: N802 (Foundation)
            del made.native.observers[observer]

    center = Center()
    appkit.NSNotificationCenter = types.SimpleNamespace(defaultCenter=lambda: center)
    appkit.NSWindowDidEndSheetNotification = "a sheet of the window ended"

    class NSObject:
        @classmethod
        def alloc(cls):
            return cls()

        def init(self):
            return self

    foundation.NSObject = NSObject
    foundation.NSURL = types.SimpleNamespace(URLWithString_=Url)
    foundation.NSURLRequest = types.SimpleNamespace(requestWithURL_=lambda url: url)
    webkit.WKContentWorld = types.SimpleNamespace(defaultClientWorld=lambda: "the launcher's own world")
    cocoa = types.ModuleType("webview.platforms.cocoa")
    cocoa.BrowserView = made.registry
    for name, module in (("AppKit", appkit), ("Foundation", foundation), ("WebKit", webkit),
                         ("webview.platforms.cocoa", cocoa)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(renewal, "_classes", {})
    monkeypatch.setattr(renewal, "time", types.SimpleNamespace(monotonic=lambda: made.main_thread.now))
    return made


# -- whose exit 42 it was ---------------------------------------------------------------------------------------------
def test_the_owners_restart_door_of_that_very_process_is_the_owners(tmp_path):
    from ouroboros import delegate_recovery as recovery

    row = recovery.prepare_owner_restart(tmp_path)
    assert renewal.restart_provenance(tmp_path, tmp_path, os.getpid()) == renewal.OWNER_RESTART
    assert renewal.restart_provenance(tmp_path, tmp_path, os.getpid() + 1) == "", "another process's door"
    recovery._write_restart_transaction(tmp_path, {**row, "status": "normal_exit_acknowledged"})
    assert renewal.restart_provenance(tmp_path, tmp_path, os.getpid()) == renewal.OWNER_RESTART, "the launcher's own ACK"
    recovery.consume_owner_restart(tmp_path, row)
    assert renewal.restart_provenance(tmp_path, tmp_path, os.getpid()) == "", "a boot consumed it"


def test_an_agents_restart_transaction_is_not_the_owners(tmp_path):
    from ouroboros import delegate_recovery as recovery

    row = recovery.prepare_owner_restart(tmp_path)
    recovery._write_restart_transaction(tmp_path, {key: value for key, value in row.items() if key != "door"})
    assert renewal.restart_provenance(tmp_path, tmp_path, os.getpid()) == ""


def _begun_update(monkeypatch):
    """The transaction a managed update begins with, from its real producer, over a clean checkout."""
    import supervisor.git_ops as git_ops
    from ouroboros.gateway import control

    monkeypatch.setattr(git_ops, "git_capture", lambda cmd: (0, "", ""))
    tx, failure = control._stash_local_work_fenced(branch="ouroboros", base_sha="a" * 40, target_sha="b" * 40, plan={})
    assert failure is None
    return tx


def _marker(repo, tx):
    (repo / ".git").mkdir(parents=True, exist_ok=True)
    (repo / ".git" / "ouroboros-update-tx.json").write_text(json.dumps(tx), encoding="utf-8")


def test_the_update_that_very_process_began_and_checked_is_the_managed_update(monkeypatch, tmp_path):
    tx = _begun_update(monkeypatch)
    waiting = {**tx, "phase": "pending_boot_smoke", "pre_restart_smoke": "passed"}
    _marker(tmp_path, waiting)
    assert renewal.restart_provenance(tmp_path, tmp_path, os.getpid()) == renewal.MANAGED_UPDATE
    assert renewal.restart_provenance(tmp_path, tmp_path, os.getpid() + 1) == "", "a marker another generation left"
    for change in ({"pre_restart_smoke": "pending"}, {"phase": "rolling_back"}, {"phase": "assisted_resolution"},
                   {"boot_attempts": 1}, {"supervisor_pid": None}):
        _marker(tmp_path, {**waiting, **change})
        assert renewal.restart_provenance(tmp_path, tmp_path, os.getpid()) == "", change
    _marker(tmp_path, {key: value for key, value in waiting.items() if key != "supervisor_pid"})
    assert renewal.restart_provenance(tmp_path, tmp_path, os.getpid()) == "", "a marker an older release wrote"


def test_the_recovery_replacement_names_the_server_that_began_it_too():
    from ouroboros.gateway import control

    assert '"supervisor_pid": os.getpid()' in inspect.getsource(control._apply_replace_recovery_fenced)


def test_unreadable_records_owe_nothing(tmp_path):
    _marker(tmp_path, {})
    (tmp_path / ".git" / "ouroboros-update-tx.json").write_text("{not json", encoding="utf-8")
    assert renewal.restart_provenance(tmp_path, tmp_path, os.getpid()) == ""
    assert renewal.restart_provenance(tmp_path / "absent", tmp_path / "absent", os.getpid()) == ""


# -- the first open, and what is heard --------------------------------------------------------------------------------
def test_nothing_joins_the_first_open_and_the_port_joins_once_after_its_first_loaded_page(world, monkeypatch, caplog):
    monkeypatch.setattr(renewal.sys, "platform", "darwin")
    part = types.SimpleNamespace(adopt_view=lambda view: None, transitioning=lambda: False,
                                 share_script=lambda: pytest.fail("no second view exists"))
    owner = renewal.main_view_renewal(world.window, types.SimpleNamespace(chrome=part, zoom=part), lambda: None)
    assert world.window.events.before_show.items == [] and world.window.events.loaded.items == [owner.listen]
    assert world.original.configuration_.added == [] and world.original.asked == [], "the first open has no port yet"
    owner._on_appkit = world.main_thread
    with caplog.at_level(logging.INFO, logger="launcher.webview_renewal"):
        owner.listen()
        assert "again" not in caplog.text
        owner.listen()  # a later load of the window: a fact for the log, nothing more
        assert "finished loading again" in caplog.text
    world.main_thread.run()
    (handler, name), = world.original.configuration_.added
    assert name == renewal.HANDLER and world.original.asked == [(renewal._ANNOUNCE % "false", None)]
    handler.userContentController_didReceiveScriptMessage_(
        None, Message(world.original, {"scope": PROFILE, "record": "mine", "unsent": True}))
    assert owner._tab == (PROFILE, "mine", True) and WebKitHost.made == []


def test_a_refused_port_only_costs_the_tab_and_the_successor_is_told(world, caplog):
    browser = world.registry.instances.pop(world.window.uid)  # the window is not there for a moment
    with caplog.at_level(logging.WARNING, logger="launcher.webview_renewal"):
        world.owner.listen()
        world.main_thread.run()
    assert "is not heard" in caplog.text
    world.registry.instances[world.window.uid] = browser
    assert world.renew().session == LOST, "a page that never spoke may have kept anything"


@pytest.mark.parametrize("change", [
    {"main": False},  # a frame of the page: a widget, a setup frame
    {"view": WebKitHost()},  # another view of this process, a retired one included
    {"origin": ("http", "127.0.0.1", 9999)}, {"origin": ("https", "127.0.0.1", 8765)},
    {"origin": ("http", "localhost", 8765)},
    {"at": ROOT + "/onboarding"}, {"at": ROOT + "/api/tasks/t/page.html"},  # another document of the origin in the view
    {"scope": ""}, {"scope": "another form"}, {"scope": None},  # no proven data profile
])
def test_only_the_named_views_top_level_document_at_its_own_root_is_heard(world, change):
    world.say("the window's own")
    world.say("not it", **change)
    assert world.renew().session == whole("the window's own")


def test_an_odd_message_is_not_heard_and_never_raises(world):
    world.say("the window's own", at=ROOT + "/?_ouro_refresh=1")
    for body in ("words", None, {}, {"record": 7, "scope": PROFILE}, {"record": None, "scope": PROFILE, "unsent": True}):
        world.owner.heard(Message(world.original, body))
    world.owner.heard(object())
    assert world.renew().session == whole("the window's own")


def test_the_newest_record_decides_and_is_kept_whole_however_large(world):
    world.say("older")
    world.say("large " * 400_000)  # 2.4 million characters: no cap of its own, only what a tab's storage can keep
    assert world.renew().session == whole("large " * 400_000), "never the older one, never a part"


def test_the_document_of_the_port_this_process_moved_the_window_to_is_the_one_heard(world):
    world.say("at the old port")
    world.browser.url = MOVED + "/onboarding?builtin=1"  # Help's setup page, through pywebview's own load_url
    world.say("a page of the old port, still there")
    world.say("at the new port", origin=("http", "127.0.0.1", 8771))
    fresh = world.restart(8771)
    fresh.finish()
    world.main_thread.run(renewal.STEP_SEC + renewal.SETTLE_SEC)
    assert fresh.session == whole("at the new port")


# -- the renewal ------------------------------------------------------------------------------------------------------
def test_a_generation_nobody_asked_for_makes_no_appkit_call(world):
    world.exited()  # an agent's own restart: no door, no update
    world.owner.generation_ready()  # also the first open's, a crash restart's, the launcher's own recycle
    assert world.main_thread.items == [] and world.views == [] and world.kept()


def test_the_owners_restart_shows_the_next_root_in_a_fresh_view(world, caplog):
    record = '{"v":1,"entries":{"key":"private words"}}'
    world.say(record)
    with caplog.at_level(logging.DEBUG, logger="launcher.webview_renewal"):
        fresh, old = world.restart(), world.original
        assert fresh.frame() == FRAME and fresh.configuration() is old.configuration() and fresh.retains == 1
        assert fresh.pywebview_window is world.window and fresh.agent == "Ouroboros stand-in agent"
        assert fresh.loads == [PROOF] and (fresh.ui, fresh.nav) == (None, None), "an inert document first, out of sight"
        assert world.kept() and world.views == [0], "the title bar knew before a second view existed"
        world.to_settling(fresh)
        assert old.hidden and world.native.first_responder is None and fresh.scripts == [], "nothing more is typed into it"
        assert world.browser.webview is old
        world.main_thread.run(renewal.SETTLE_SEC)
        (body, arguments, frame, content_world, at), = fresh.scripts
        assert (body, frame, content_world, at) == (renewal._STAGE, None, "the launcher's own world", PROOF)
        assert arguments == {"key": renewal.STAGED, "whose": PROFILE, "record": record, "say": "yes", "left": ""}
        assert fresh.session == whole(record) and old.session == {} and world.asked == [8765]
        assert fresh.loads == [PROOF, ROOT] and (fresh.ui, fresh.nav) == (world.delegate, world.delegate)
        assert world.browser.webview is fresh and world.adopted == [(fresh, ROOT)]
        assert world.native.content is old and old.releases == 0, "the old view stays until the fresh one shows"
        world.did_finish(fresh)
    assert world.native.content is fresh and world.native.first_responder is fresh
    assert (old.ui, old.nav, old.blank, old.releases) == (None, None, [("", None)], 1)
    assert fresh.releases == 0 and world.window.real_url == world.browser.url == ROOT
    assert "private words" not in caplog.text + "".join(fresh.loads) + body, "never in a log, an address or a script"
    world.main_thread.run(renewal.LOAD_SEC + 1)
    assert world.ready() is None and world.main_thread.items == [], "paid: a later generation makes no AppKit call"


def test_a_completed_update_owes_a_fresh_view_too(world, monkeypatch):
    _marker(world.repo_dir, {**_begun_update(monkeypatch), "phase": "pending_boot_smoke", "pre_restart_smoke": "passed"})
    world.exited()
    fresh = world.ready()
    world.to_placed(fresh)
    world.did_finish(fresh)
    assert world.native.content is fresh and fresh.session == {}, "no page had loaded: nothing to bring or to say"


def test_what_the_old_page_had_already_sent_is_still_heard_and_after_that_only_the_successor_is(world):
    world.say("first")
    fresh = world.restart()
    world.to_settling(fresh)
    world.say("the last words")  # on its way while the view was hidden
    world.main_thread.run(renewal.SETTLE_SEC)
    assert fresh.session == whole("the last words")
    world.say("a retired page", view=world.original)
    world.did_finish(fresh)
    world.say("the new tab")
    world.say("a retired page", view=world.original)
    assert world.renew().session == whole("the new tab")


def test_a_record_heard_after_the_staged_one_is_staged_before_anything_opens(world):
    world.say("typed")
    fresh = world.restart()
    world.to_settling(fresh)
    fresh.answer = "silent"
    world.main_thread.run(renewal.SETTLE_SEC)
    world.say("sent meanwhile")  # the old page's own late change, while the first answer is on its way
    fresh.answer = "runs"
    fresh.late(True, None)
    world.main_thread.run()
    assert [arguments["record"] for _body, arguments, *_ in fresh.scripts] == ["typed", "sent meanwhile"]
    assert fresh.session == whole("sent meanwhile") and world.browser.webview is fresh
    fresh.late(True, None)  # an answer already used
    assert fresh.loads == [PROOF, ROOT]


def test_a_page_that_never_stops_changing_keeps_its_view(world, caplog):
    fresh = world.restart()
    world.to_settling(fresh)
    fresh.answer = "silent"
    with caplog.at_level(logging.WARNING, logger="launcher.webview_renewal"):
        world.main_thread.run(renewal.SETTLE_SEC)
        for turn in range(renewal.STAGINGS):
            world.say(f"change {turn}")
            fresh.late(True, None)
    assert len(fresh.scripts) == renewal.STAGINGS and world.kept() and "kept changing" in caplog.text


@pytest.mark.parametrize("port, serves, comes", [
    (8765, PROFILE, True), (8771, PROFILE, True),  # the same profile at its own port or at another: the whole tab
    (8765, "fedcba9876543210", False), (8771, "", False),  # a Reset's new profile at the same port; a page proving none
])
def test_the_tab_goes_only_to_a_generation_whose_chat_page_names_its_profile(world, port, serves, comes):
    world.profiles[port] = serves
    world.say("private words")
    fresh = world.renew(port)
    at = f"http://127.0.0.1:{port}"
    assert world.asked == [port] and fresh.loads == [at + renewal.PROOF_PATH, at] and world.adopted == [(fresh, at)]
    assert fresh.session == (whole("private words") if comes else LOST)
    assert questions(world.original) == [renewal._UNSAVED], "whatever came, the replaced page is asked to let nothing go"
    assert comes or "private words" not in json.dumps([arguments for _body, arguments, *_ in fresh.scripts]), \
        "never given, to be removed by the page"
    world.say("the old address is no longer the window's", origin=("http", "127.0.0.1", 8765 + 8771 - port))
    world.say("the new tab", origin=("http", "127.0.0.1", port))
    world.profiles[port] = PROFILE
    assert world.renew(port).session == whole("the new tab")


def _never_loads(world, fresh):
    world.main_thread.run(renewal.LOAD_SEC + 1)


def _loads_nothing(world, fresh):
    fresh.fail()
    world.main_thread.run(renewal.STEP_SEC)


def _runs_no_script(world, fresh):
    fresh.answer = "refuses"
    world.to_placed(fresh)


def _answers_no_script(world, fresh):
    fresh.answer = "silent"
    world.to_placed(fresh)
    world.main_thread.run(renewal.SCRIPT_SEC + 1)


def _takes_no_navigation(world, fresh):
    fresh.takes_loads = 1
    world.to_placed(fresh)


def _shows_nothing(world, fresh):
    world.to_placed(fresh)
    assert world.browser.webview is fresh
    world.say("of a successor that never shows")
    fresh.fail()
    world.main_thread.run(renewal.WAIT_SEC)


def _never_shows(world, fresh):
    world.to_placed(fresh)
    world.main_thread.run(renewal.LOAD_SEC - renewal.WAIT_SEC)
    assert world.browser.webview is fresh and world.original.hidden, "still waiting, within the deadline"
    world.main_thread.run(2 * renewal.WAIT_SEC)  # its root never finishes: the wait has an end


@pytest.mark.parametrize("goes_wrong, missing", [
    (_never_loads, "loaded nothing from the server"), (_loads_nothing, "loaded nothing from the server"),
    (_runs_no_script, "ran no script"), (_answers_no_script, "answered no script in time"),
    (_takes_no_navigation, "took no navigation"), (_shows_nothing, "document did not show"),
    (_never_shows, "document did not show"),
])
def test_a_step_without_its_result_gives_the_window_its_own_view_back_and_says_which(world, caplog, goes_wrong, missing):
    world.say("its own page's")
    fresh = world.restart()
    with caplog.at_level(logging.INFO, logger="launcher.webview_renewal"):
        goes_wrong(world, fresh)
    assert world.kept() and fresh.releases == fresh.retains == 1 and (fresh.ui, fresh.nav) == (None, None)
    assert missing in caplog.text and "holds the root" not in caplog.text
    assert not world.adopted or world.adopted[-1] == (world.original, ROOT), "its parts follow the view it has"
    if fresh.late is not None:
        fresh.late(True, None)  # the script's answer, after all
        assert world.kept() and fresh.releases == 1
    again = world.ready()  # the next answering generation is asked again
    world.to_placed(again)
    world.did_finish(again)
    assert world.native.content is again and again.session == whole("its own page's")


@pytest.mark.parametrize("change", ["stopped", "another process", "another port"])
@pytest.mark.parametrize("step", ["loading", "settling", "staged"])
def test_an_endpoint_that_is_no_longer_the_ready_owned_one_is_never_navigated_to(world, step, change):
    fresh = world.restart()
    if step != "loading":
        world.to_settling(fresh)
    if step == "staged":
        fresh.answer = "silent"
        world.main_thread.run(renewal.SETTLE_SEC)
    port, process = world.endpoint
    world.endpoint = {"stopped": None, "another process": (port, object()), "another port": (8771, process)}[change]
    if step == "loading":
        fresh.finish()
    if step == "staged":
        fresh.late(True, None)
    world.main_thread.run(renewal.LOAD_SEC + 1)
    assert fresh.loads == [PROOF] and world.kept() and fresh.releases == 1


def test_a_stop_before_the_turn_makes_nothing_and_the_view_stays_owed(world):
    world.owner_exit()
    world.owner.generation_ready()
    world.endpoint = None  # Quit, Panic or a crash before AppKit took the turn
    world.main_thread.run()
    assert WebKitHost.made == [] and world.kept()
    assert world.ready() is not None


def test_a_newer_generation_takes_over_a_view_not_yet_placed(world):
    first = world.restart()
    world.to_settling(first)
    second = world.ready(8771)
    assert second is not first and not world.original.hidden and first.releases == 1
    world.to_placed(second)
    world.did_finish(second)
    assert first.loads == [PROOF] and second.loads[-1] == MOVED and world.native.content is second


@pytest.mark.parametrize("shown", [False, True])
def test_a_fresh_view_is_never_confirmed_for_a_generation_that_changed_and_the_window_gets_its_own_back(world, caplog,
                                                                                                        shown):
    world.say("its own page's")
    placed = world.restart()
    world.to_placed(placed)
    placed.finish()
    if shown:
        world.native.setContentView_(placed)  # pywebview's finished navigation, in the turn before the change was seen
    world.endpoint = (8765, object())  # another process answers on that port meanwhile
    with caplog.at_level(logging.INFO, logger="launcher.webview_renewal"):
        world.main_thread.run(renewal.WAIT_SEC)
    assert world.kept() and placed.releases == 1 and world.window.real_url == ROOT and "holds the root" not in caplog.text
    assert world.native.first_responder is world.original
    again = world.ready()  # the next answering generation: owed still, and its own record
    world.to_placed(again)
    world.did_finish(again)
    assert world.native.content is again and again.session == whole("its own page's")


@pytest.mark.parametrize("late", ["into this window after its deadline", "with another document", "into another window"])
def test_a_fresh_view_is_taken_only_in_this_window_with_its_root_and_before_its_deadline(world, caplog, late):
    placed = world.restart()
    world.to_placed(placed)
    if late == "into this window after its deadline":
        world.main_thread.run(renewal.LOAD_SEC - 0.1)  # its last look before the deadline found it loading
    if late == "with another document":
        placed.pending = ROOT + "/onboarding"  # the root answered with another page
    placed.finish()
    (NativeWindow() if late == "into another window" else world.native).setContentView_(placed)
    with caplog.at_level(logging.INFO, logger="launcher.webview_renewal"):
        world.main_thread.run(renewal.LOAD_SEC)
    assert "holds the root" not in caplog.text and placed.releases == 1 and world.browser.webview is world.original
    assert world.native.content is world.original and not world.original.hidden


def test_a_placed_view_yields_to_a_generation_that_answered_after_it(world):
    placed = world.restart()
    world.to_placed(placed)
    assert world.ready() is None, "its document is on its way: no second view beside it"
    world.did_finish(placed)  # it shows, but for the generation before
    newest = WebKitHost.made[-1]
    assert newest is not placed and placed.releases == 1 and world.native.content is world.original
    world.to_placed(newest)
    world.did_finish(newest)
    assert world.native.content is newest and newest.loads[-1] == ROOT


def test_a_press_or_a_full_screen_move_postpones_each_step_that_takes_the_view(world):
    world.mouse = 1
    assert world.restart() is None
    world.main_thread.run(1)
    assert WebKitHost.made == []
    world.mouse = 0
    world.main_thread.run(renewal.WAIT_SEC)
    fresh, = WebKitHost.made
    world.moving = True
    fresh.finish()
    world.main_thread.run(1)
    assert not world.original.hidden, "never hidden under a transition"
    world.moving = False
    world.main_thread.run(renewal.STEP_SEC)  # its next look
    assert world.original.hidden and fresh.scripts == []
    world.moving = True
    world.main_thread.run(1)
    assert len(fresh.scripts) == 1 and fresh.loads == [PROOF] and world.browser.webview is world.original
    world.moving = False
    world.main_thread.run(renewal.WAIT_SEC)
    assert fresh.loads == [PROOF, ROOT] and world.browser.webview is fresh


def test_a_view_that_cannot_be_made_leaves_the_window_as_it_was(world):
    WebKitHost.refuse = True
    assert world.restart() is None and world.kept()
    WebKitHost.refuse = False
    assert world.ready() is not None


@pytest.mark.parametrize("state", ["closed", "not shown"])
def test_a_closed_or_unshown_window_is_left_to_pywebview(world, state):
    if state == "closed":
        world.registry.instances.clear()
    else:
        world.window.events.shown = Flag(False)
    assert world.restart() is None


@pytest.mark.parametrize("placed", [False, True])
def test_a_window_that_closes_meanwhile_is_not_touched_again(world, placed):
    fresh = world.restart()
    (world.to_placed if placed else world.to_settling)(fresh)
    world.registry.instances.clear()
    world.browser.webview = None  # pywebview's windowWillClose
    adopted = list(world.adopted)
    world.main_thread.run(renewal.LOAD_SEC + 1)
    assert world.browser.webview is None and world.adopted == adopted and world.main_thread.items == []


@pytest.mark.parametrize("page, said, left", [
    ("clear one", "page answered", False), ("", "page answered", False),  # an older page without the answer holds none
    (Error("WKErrorDomain", 2), "page refused (WKErrorDomain 2)", True),
    (Error("com.example.private", 7), "page refused (another domain 7)", True), (None, "page silent", True),
])
def test_the_replaced_view_is_one_bounded_line_and_a_page_that_did_not_answer_is_said(world, caplog, page, said, left):
    world.original.address, world.original.page = ROOT + "/?private=address", page
    world.say("its words")
    with caplog.at_level(logging.INFO, logger="launcher.webview_renewal"):
        fresh = world.restart()
        world.to_placed(fresh)
        assert page is not None or world.browser.webview is world.original, "a page is given its time to answer"
        world.main_thread.run(renewal.ANSWER_SEC)
        (question, done), = [(script, done) for script, done in world.original.asked if script == renewal._UNSAVED]
        assert question == renewal._UNSAVED, "a fixed question: only whether an unsaved change is held"
        world.did_finish(fresh)
        done("unsaved late", None)  # WebKit answers a retired view's question too
    line, = [record.getMessage() for record in caplog.records if "holds the root" in record.getMessage()]
    assert line.endswith(f"The replaced view: document chat, not loading, {said}.") and "private" not in caplog.text
    assert fresh.session == {**whole("its words"), **({f"{renewal.STAGED}:left": "1"} if left else {})}


WORDS = {"title": "Ouroboros перезапущен", "text": "В этом окне есть несохранённая правка в Files.",
         "stay": "Остаться и сохранить", "fresh": "Открыть свежее окно без неё", "later": "Само приложение обновится позже."}
UNSAVED = "unsaved\n" + json.dumps(WORDS, ensure_ascii=False)  # window_handover.js `asked`, in the page's language


def questions(view):
    """What the shell asked or told a view, besides whether its writes are held."""
    return [script for script, _done in view.asked if script not in (renewal._AWAY % "true", renewal._AWAY % "false")]


def _sheet(world, page=UNSAVED, port=8765):
    """The owner's Restart while the window's page holds an unsaved change it can save here: asked once nothing more
    reaches it, its view and input come back with the one sheet it gets."""
    world.original.page = page
    world.say("its words")
    fresh = world.restart(port)
    world.to_placed(fresh)
    assert world.original.reachable_when_asked[-1] is False, "asked only when nothing more reached it"
    assert world.kept() and world.native.first_responder is world.original, "the editor and its input are back"
    assert fresh.releases == fresh.retains == 1 and fresh.scripts == [], "nothing was given to the fresh view"
    alert, = Alert.shown
    assert world.native.sheet is alert and alert.style == "warning"
    return alert


def _place(world, fresh):
    world.to_placed(fresh)
    world.did_finish(fresh)
    assert world.native.content is fresh


def test_an_unsaved_change_its_editor_can_save_here_gets_one_sheet_in_the_pages_words_and_nothing_waits(world):
    alert = _sheet(world)
    assert (alert.title, alert.text, alert.buttons) == (WORDS["title"], WORDS["text"], [WORDS["stay"], WORDS["fresh"]])
    assert alert.window().stops_quit is False, "Quit, the Dock's and a logout go on as without it"
    world.main_thread.run(10 * renewal.ANSWER_SEC)
    assert questions(world.original) == [renewal._UNSAVED], "asked once: no clock asks it again"
    assert len(WebKitHost.made) == 1 and world.main_thread.items == [], "the server and the window wait for nobody"


@pytest.mark.parametrize("how", ["Stay", "Esc"])
def test_stay_keeps_the_view_sends_nothing_and_settles_what_this_restart_owed(world, how):
    alert = _sheet(world)
    if how == "Esc":
        escape, = world.monitors
        assert escape(Key(36, alert.window())) is not None, "another key goes on to the sheet"
        assert escape(Key(53, alert.window())) is None, "Esc on the sheet is Stay"
    else:
        world.native.endSheet_returnCode_(alert.window(), STAY)
    world.main_thread.run(renewal.LOAD_SEC)
    assert len(WebKitHost.made) == 1 and world.kept() and world.monitors == [] and world.original.scripts == []
    assert world.reachable(), "its editor goes on taking input"
    world.original.page = "clear one"  # saved afterwards: no fresh view comes by itself
    assert world.ready() is None and len(WebKitHost.made) == 1 and len(Alert.shown) == 1
    assert world.restart() is not None, "the next Restart is owed a fresh view again"


def test_the_fresh_window_is_asked_for_by_its_own_button_only_and_says_nothing_lost(world):
    alert = _sheet(world)
    world.native.endSheet_returnCode_(alert.window(), FRESH)
    fresh = WebKitHost.made[-1]
    assert not world.reachable(), "from that very turn nothing more is typed into what it leaves"
    _place(world, fresh)
    assert fresh.session == whole("its words"), "its owner chose it: nothing is said to be lost"
    assert questions(world.original) == [renewal._UNSAVED], "its page is not asked again"


@pytest.mark.parametrize("then", ["Stay", "Esc", "discard", "failed switch"])
def test_a_file_edited_after_the_restart_and_before_the_swap_is_asked_about_and_never_swapped_away(world, then):
    """Files holds nothing when the generation answers; its owner adds a line while the fresh view is loading its proof."""
    world.say("its words")
    fresh = world.restart()  # the page has nothing to say yet, and nothing of it was asked
    assert questions(world.original) == [] and world.reachable(), "the editor goes on taking input until the proof is there"
    world.original.page = UNSAVED
    world.to_placed(fresh)
    assert world.original.reachable_when_asked == [False], "its answer came after its input stopped: nothing followed it"
    alert, = Alert.shown
    assert world.kept() and world.reachable() and fresh.releases == 1 and fresh.scripts == []
    if then in ("Stay", "Esc"):
        if then == "Esc":
            escape, = world.monitors
            escape(Key(53, alert.window()))
        else:
            world.native.endSheet_returnCode_(alert.window(), STAY)
        world.main_thread.run(renewal.LOAD_SEC)
        assert world.ready() is None and len(WebKitHost.made) == 1 and world.kept() and world.reachable()
        return
    world.native.endSheet_returnCode_(alert.window(), FRESH)
    second = WebKitHost.made[-1]
    world.original.page = "unsaved\n" + json.dumps({**WORDS, "text": "В этом окне есть несохранённая правка в Settings."})
    if then == "failed switch":
        world.main_thread.run(renewal.LOAD_SEC + 1)  # its proof never loads: the window has its own view, change and input back
        assert second.releases == 1 and world.kept() and world.reachable() and questions(world.original) == [renewal._UNSAVED]
        again = world.ready()  # the fresh view stays owed: its page, still unsaved, is asked again
        world.to_placed(again)
        assert len(Alert.shown) == 2 and world.kept() and world.reachable()
        return
    _place(world, second)
    assert questions(world.original) == [renewal._UNSAVED] and len(Alert.shown) == 1, "only what it offered is left; nothing new is asked"


@pytest.mark.parametrize("page", ["clear one", UNSAVED, None])
def test_the_page_is_asked_once_and_only_after_nothing_more_reaches_it(world, page):
    world.original.page = page
    world.say("its words")
    fresh = world.restart()
    assert world.original.reachable_when_asked == []
    world.to_settling(fresh)
    assert not world.reachable() and world.original.reachable_when_asked == [], "what it was sent is heard before it is asked"
    world.main_thread.run(renewal.SETTLE_SEC)
    assert world.original.reachable_when_asked == [False]
    world.main_thread.run(renewal.ANSWER_SEC)
    assert world.original.reachable_when_asked == [False], "asked once, whatever it answered"
    assert (world.reachable() and len(Alert.shown) == 1) if page == UNSAVED else not world.original.releases
    assert world.reachable() is (page == UNSAVED)


def test_an_older_page_without_its_words_gets_the_english_ones(world):
    alert = _sheet(world, page="unsaved one")
    assert (alert.title, alert.buttons) == (renewal._SHEET["title"], [renewal._SHEET["stay"], renewal._SHEET["fresh"]])
    assert renewal._SHEET["later"] not in alert.text, "the app's own update is not said to wait when it does not"


def test_at_another_port_the_change_cannot_be_saved_so_the_fresh_view_comes_at_once_and_says_so(world):
    world.owner.listen()
    world.main_thread.run()
    world.original.page = UNSAVED
    world.say("its words")
    world.owner_exit()
    world.main_thread.run()
    assert world.original.asked[-1] == (renewal._AWAY % "true", None), "no write goes until an address is confirmed"
    fresh = world.ready(8771)
    assert Alert.shown == [] and fresh is not None, "no sheet promises a Save that cannot reach this installation"
    assert (renewal._AWAY % "false", None) not in world.original.asked, "its writes stay held, the replacement or not"
    world.to_placed(fresh)
    assert Alert.shown == [], "its answer is no promise either"
    world.did_finish(fresh)
    assert fresh.session == {**whole("its words"), f"{renewal.STAGED}:left": "1"}
    assert questions(world.original) == [renewal._ANNOUNCE % "false", renewal._UNSAVED] and world.original.releases == 1, \
        "retired: what that port saved stays there"


def test_a_restart_holds_the_pages_writes_until_a_generation_answers_at_its_address_again(world):
    world.owner.listen()
    world.main_thread.run()
    world.original.page = UNSAVED
    world.owner_exit()
    world.main_thread.run()
    assert world.original.asked[-1] == (renewal._AWAY % "true", None)
    fresh = world.ready(8765)
    assert (renewal._AWAY % "false", None) in world.original.asked, "the same address again: Save goes there"
    world.to_placed(fresh)
    world.native.endSheet_returnCode_(world.native.sheet.window(), STAY)


def test_a_later_generation_while_the_sheet_is_open_asks_nothing_and_the_answer_is_for_the_one_ready_then(world):
    alert = _sheet(world)
    newest = world.ready(8765)
    assert newest is None and len(Alert.shown) == 1, "no second sheet"
    world.native.endSheet_returnCode_(alert.window(), FRESH)
    fresh = WebKitHost.made[-1]
    assert world.owner._attempt.process is world.endpoint[1]
    _place(world, fresh)


def test_a_generation_at_another_port_while_the_sheet_is_open_turns_stay_into_a_fresh_view_that_says_so(world):
    alert = _sheet(world)
    world.ready(8771)
    world.native.endSheet_returnCode_(alert.window(), STAY)
    fresh = WebKitHost.made[-1]
    world.to_placed(fresh)  # its page, asked again, holds what it cannot save there
    world.did_finish(fresh)
    assert fresh.session == {**whole("its words"), f"{renewal.STAGED}:left": "1"}


def test_a_stop_or_a_closed_window_takes_nothing_from_the_answer(world):
    alert = _sheet(world)
    world.endpoint = None  # Stop or Panic while the sheet is open
    world.native.endSheet_returnCode_(alert.window(), FRESH)
    world.main_thread.run(renewal.LOAD_SEC)
    assert len(WebKitHost.made) == 1 and world.kept() and world.reachable()
    world.original.page = "clear one"
    assert world.ready() is not None, "still owed: the next generation renews it"


def test_a_sheet_about_a_document_that_went_is_ended_and_the_one_there_now_is_asked(world):
    world.owner.listen()
    world.main_thread.run()
    alert = _sheet(world)
    world.original.page = "clear one"  # ws.js reloaded it after its Save
    world.owner.listen()  # pywebview: the window's document finished loading again
    world.main_thread.run(renewal.ANSWER_SEC)
    assert world.native.sheet is None and alert.done is not None
    fresh = WebKitHost.made[-1]
    _place(world, fresh)


@pytest.mark.parametrize("code", [STAY, FRESH])
def test_an_answer_about_a_document_that_went_decides_nothing_for_the_one_there_now(world, code):
    alert = _sheet(world)
    world.document, world.original.page = 2.0, "clear two"  # it spoke; pywebview has not said yet that it finished loading
    world.native.endSheet_returnCode_(alert.window(), code)
    assert len(WebKitHost.made) == 2 and questions(world.original) == [renewal._UNSAVED] and world.reachable(), \
        "the one there now is asked first, when nothing more reaches it"
    fresh = WebKitHost.made[-1]
    _place(world, fresh)
    assert questions(world.original) == [renewal._UNSAVED] * 2


def _another_sheet(world):
    """A sheet that is not this module's is open in the window: the launcher's setup question (Help), or WebKit's own."""
    other = world.native.sheet = Alert.alloc().init()
    other.done = lambda code: None
    return other


@pytest.mark.parametrize("then", ["still unsaved", "saved meanwhile", "stopped meanwhile"])
def test_another_sheet_is_not_added_to_and_its_end_asks_the_page_there_then(world, then):
    other = _another_sheet(world)
    world.original.page = UNSAVED
    world.say("its words")
    first = world.restart()
    world.to_placed(first)
    assert Alert.shown == [] and world.native.sheet is other and world.kept() and world.reachable() and first.releases == 1
    world.main_thread.run(10 * renewal.ANSWER_SEC)
    assert questions(world.original) == [renewal._UNSAVED] and world.main_thread.items == [], "no clock asks again"
    assert world.ready() is None and len(world.native.observers) == 1, "a later generation waits for the same end"
    world.main_thread.run(renewal.ANSWER_SEC)
    later = {**WORDS, "text": "В этом окне есть несохранённая правка в Settings."}
    world.original.page = "clear one" if then == "saved meanwhile" else "unsaved\n" + json.dumps(later, ensure_ascii=False)
    if then == "stopped meanwhile":
        world.endpoint = None
    world.native.endSheet_returnCode_(other.window(), STAY)  # its own answer, whatever it was, is not this module's
    assert Alert.shown == [] and questions(world.original) == [renewal._UNSAVED], "nothing inside AppKit's own end of it"
    world.main_thread.run()
    assert world.native.observers == {}, "its end is heard once"
    if then == "stopped meanwhile":
        assert Alert.shown == [] and len(WebKitHost.made) == 1 and world.kept()
        world.original.page = "clear one"
        world.ready()  # still owed: the next generation renews it
    fresh = WebKitHost.made[-1]
    world.to_placed(fresh)
    if then == "still unsaved":
        alert, = Alert.shown
        assert alert.text == later["text"], "the answer then, never the one that met that sheet"
        world.native.endSheet_returnCode_(alert.window(), FRESH)
        fresh = WebKitHost.made[-1]
        world.to_placed(fresh)
    world.did_finish(fresh)
    assert world.native.content is fresh
    assert fresh.session == whole("its words") and len(Alert.shown) == (then == "still unsaved")


def test_another_sheet_holds_up_no_fresh_view_at_another_address_and_its_end_disturbs_none_on_its_way(world):
    other = _another_sheet(world)
    world.original.page = UNSAVED
    first = world.restart()
    world.to_placed(first)
    fresh = world.ready(8771)
    assert fresh is not None, "a change that cannot be saved there waits for no sheet"
    world.to_settling(fresh)
    world.native.endSheet_returnCode_(other.window(), STAY)
    world.main_thread.run()
    assert WebKitHost.made == [first, fresh] and fresh.releases == 0 and world.native.observers == {}
    world.main_thread.run(renewal.SETTLE_SEC)
    world.did_finish(fresh)
    assert world.native.content is fresh and Alert.shown == []


def test_a_sheet_whose_document_went_and_is_still_closing_is_waited_out_before_the_new_ones_question(world):
    world.owner.listen()
    world.main_thread.run()
    first = _sheet(world)
    world.native.slow = True
    world.owner.listen()  # another document finished loading there, and its own editor holds an unsaved change
    world.main_thread.run(renewal.ANSWER_SEC)
    assert Alert.shown == [first] and world.native.sheet is first
    second = WebKitHost.made[-1]
    world.to_placed(second)  # its page answers while the sheet is still closing
    assert Alert.shown == [first] and world.native.sheet is first and world.kept() and second.releases == 1
    world.native.sheet_gone()
    world.main_thread.run()
    third = WebKitHost.made[-1]
    assert third is not second
    world.to_placed(third)
    assert len(Alert.shown) == 2 and world.native.sheet is Alert.shown[1] and world.kept()
    first.done(FRESH)  # a late word of the sheet that is gone
    assert WebKitHost.made[-1] is third and world.native.sheet is Alert.shown[1]


@pytest.mark.parametrize("page, left", [(None, True), ("clear two", False)])
def test_a_page_that_does_not_answer_in_time_or_holds_nothing_gets_its_fresh_view_without_a_sheet(world, page, left):
    world.original.page = page
    world.say("its words")
    fresh = world.restart()
    world.to_placed(fresh)
    world.main_thread.run(renewal.ANSWER_SEC)
    world.did_finish(fresh)
    assert Alert.shown == [] and fresh.session == {**whole("its words"), **({f"{renewal.STAGED}:left": "1"} if left else {})}


@pytest.mark.parametrize("silent", [False, True])
def test_a_fresh_view_whose_storage_refuses_the_record_leaves_the_window_its_page_or_tells_it_where_nobody_is_there(world, silent,
                                                                                                                   caplog):
    world.original.page = None if silent else "clear one"
    world.say("its own words")
    fresh = world.restart()
    fresh.answer = "full"  # its storage has no room for the record
    with caplog.at_level(logging.WARNING, logger="launcher.webview_renewal"):
        world.to_placed(fresh)
        world.main_thread.run(renewal.ANSWER_SEC)
    if silent:  # nobody can go on in a page that does not answer: the fresh one comes, with the word that something stayed
        world.did_finish(fresh)
        assert fresh.session == {**LOST, f"{renewal.STAGED}:left": "1"} and world.native.content is fresh
        assert len(fresh.scripts) == 2 and "storage did not take" not in caplog.text
        return
    assert world.kept() and world.reachable() and fresh.releases == 1 and fresh.session == {}, "nothing was retired for it"
    assert "storage did not take" in caplog.text
    again = world.ready()  # still owed, and what the page holds is as it was
    world.to_placed(again)
    world.did_finish(again)
    assert world.native.content is again and again.session == whole("its own words")


def _execs(calls):
    """The changed launcher's exec as ``exec_source_launcher`` runs it: teardown and exec only through ``windowed``, here
    read from its environment; what ``windowed`` answered ends the list."""
    return lambda windowed: calls.append(windowed(lambda: calls.append(dict(os.environ))))


def test_a_due_handoff_execs_first_and_a_refused_one_leaves_the_fresh_view_owed(world, monkeypatch):
    monkeypatch.delenv(renewal.CARRIER_ENV, raising=False)
    calls = []
    world.owner.listen()
    world.main_thread.run()
    world.say("private words")
    world.main_thread.at_once = True  # the main thread answers while the lifecycle thread waits for it
    world.exited(os.getpid() + 1, True, _execs(calls))  # an agent's restart
    assert [type(call) for call in calls] == [dict, bool] and renewal.CARRIER_ENV not in calls[0], \
        "only the owner's Restart or Update carries the tab"
    assert world.transfers == [(True, False), (False, False)], "input stops in the turn that found the windows windowed"
    calls.clear()
    world.owner_exit(due=True, handoff=_execs(calls))
    world.main_thread.at_once = False
    assert [type(call) for call in calls] == [dict, bool] and renewal.CARRIER_ENV in calls[0] and world.reachable(), \
        "an exec that returns was refused: the window has its view and input"
    assert world.ready() is not None


@pytest.mark.parametrize("page, execs", [("clear one", True), (UNSAVED, False), (None, True)])
def test_an_exec_decides_on_what_the_page_says_once_nothing_more_reaches_it(world, monkeypatch, page, execs):
    """The launcher's probe and full-screen wait may take seconds: an edit made meanwhile is asked about, never lost."""
    monkeypatch.delenv(renewal.CARRIER_ENV, raising=False)
    monkeypatch.setattr(renewal, "EXEC_ANSWER_SEC", 0.01)  # a page that does not answer is waited for that long, no longer
    world.owner.listen()
    world.main_thread.run()
    world.say("its words")
    calls = []

    def handoff(windowed):
        assert world.original.reachable_when_asked == [] and world.reachable(), "until then the window takes input as ever"
        world.original.page = page  # its owner edits a file while the launcher is being probed
        _execs(calls)(windowed)

    world.main_thread.at_once = True
    world.owner_exit(due=True, handoff=handoff)
    world.main_thread.at_once = False
    assert world.original.reachable_when_asked == [False], "asked once, after its input stopped"
    assert [type(call) for call in calls] == ([dict, bool] if execs else [bool]) and calls[-1] is execs
    assert len(world.transfers) == (2 if execs else 1), "refused before any teardown"
    assert world.kept() and world.reachable(), "what returned was refused, and the page has its input and its change"


def test_the_question_before_an_exec_waits_from_the_turn_that_took_the_input(world, monkeypatch):
    """The settle delay before the question is asked for in the main thread's turn that took the page's input, so it counts
    from that turn, while the lifecycle thread waits for the answer."""
    monkeypatch.delenv(renewal.CARRIER_ENV, raising=False)
    world.owner.listen()
    world.main_thread.run()
    world.say("its words")
    main, delayed_by, turns, calls = threading.get_ident(), [], [], []
    on_appkit = world.owner._on_appkit

    def watched(callback, *args, after=None):
        if after is not None:
            delayed_by.append(threading.get_ident())
        on_appkit(callback, *args, after=after)

    def transfer(final, cancelled=lambda: False):  # the lifecycle thread waits for the main thread's turn
        turn = (final, threading.Event())
        turns.append(turn)
        return turn[1].wait(10)

    world.owner._on_appkit, world.transfer = watched, transfer
    lifecycle = threading.Thread(target=lambda: world.owner_exit(due=True, handoff=_execs(calls)), daemon=True)
    lifecycle.start()
    while lifecycle.is_alive():
        while turns:
            final, done = turns.pop(0)
            final()
            done.set()
        world.main_thread.run(renewal.SETTLE_SEC)
        lifecycle.join(0.01)
    world.main_thread.run()
    assert delayed_by == [main], "the delay was asked for in the turn that took the input"
    assert [type(call) for call in calls] == [dict, bool] and calls[-1] is True and world.reachable()


@pytest.mark.parametrize("why", ["no file could be made", "the file could not be written", "the successor could not keep it"])
def test_an_exec_that_could_not_carry_the_tab_whole_is_refused_and_the_page_keeps_it(world, monkeypatch, why):
    monkeypatch.delenv(renewal.CARRIER_ENV, raising=False)
    world.owner.listen()
    world.main_thread.run()
    record = "its words " * 100
    world.say(record)

    def refuse(*_args):
        raise OSError("no room")

    if why == "no file could be made":
        monkeypatch.setattr(renewal, "_carrier", refuse)
    elif why == "the file could not be written":
        monkeypatch.setattr(renewal, "_fill", lambda fd, data: refuse() if data else None)
    else:
        monkeypatch.setattr(renewal, "STORE_BYTES", 2 * len(record) - 1)
    calls, before = [], dict(os.environ)
    world.main_thread.at_once = True
    world.owner_exit(due=True, handoff=_execs(calls))
    world.main_thread.at_once = False
    assert calls == ([] if why == "no file could be made" else [False]) and dict(os.environ) == before
    assert world.kept() and world.reachable() and len(world.transfers) == (0 if calls == [] else 1), "no teardown came of it"
    fresh = world.ready()  # this shell brings the tab itself
    world.to_placed(fresh)
    world.did_finish(fresh)
    assert fresh.session == whole(record)


def test_what_the_successor_could_not_keep_is_measured_in_the_bytes_its_storage_counts(world, monkeypatch):
    monkeypatch.delenv(renewal.CARRIER_ENV, raising=False)
    monkeypatch.setattr(renewal, "STORE_BYTES", 20)
    seen = []
    for record, kept in (("x" * 10, True), ("x" * 11, False), ("\U0001f600" * 5, True), ("\U0001f600" * 6, False)):
        owner = world.renewal()
        owner._tab = (PROFILE, record, True)
        fd = renewal._carrier(b"")
        seen.append(owner._fill_carrier(fd, False))
        os.close(fd)
        assert seen[-1] is kept, (record, "two bytes for each UTF-16 unit, as the storage counts them")


def test_an_unsaved_change_keeps_the_shell_so_the_next_server_starts_here_and_the_sheet_says_the_app_waits(world, monkeypatch):
    monkeypatch.delenv(renewal.CARRIER_ENV, raising=False)
    world.original.page = UNSAVED
    world.owner.listen()
    world.main_thread.run()
    world.say("its words")
    calls, before = [], dict(os.environ)
    world.main_thread.at_once = True
    world.owner_exit(due=True, handoff=_execs(calls))
    world.main_thread.at_once = False
    assert calls == [False] and dict(os.environ) == before, "refused before any teardown, as a failed probe refuses it"
    assert world.kept() and world.reachable()
    fresh = world.ready()
    world.to_placed(fresh)
    assert world.kept() and world.reachable()
    alert, = Alert.shown
    assert alert.text == WORDS["text"] + "\n\n" + WORDS["later"], "no word of a launcher it did not become"
    world.native.endSheet_returnCode_(alert.window(), FRESH)
    fresh = WebKitHost.made[-1]
    _place(world, fresh)
    assert fresh.session == whole("its words")


def _successor_reads(seen):
    """The exec, as its successor meets it: the descriptor its environment names, read through a copy of it."""
    fd = int(os.environ[renewal.CARRIER_ENV])
    facts = os.fstat(fd)
    assert os.get_inheritable(fd) and stat.S_ISREG(facts.st_mode) and facts.st_nlink == 0, "a file without a name"
    assert stat.S_IMODE(facts.st_mode) == 0o600 and os.lseek(fd, 0, os.SEEK_CUR) == 0
    os.environ[renewal.CARRIER_ENV] = str(os.dup(fd))
    seen.append((fd, renewal._take_carried()))
    assert renewal.CARRIER_ENV not in os.environ, "taken once"


@pytest.mark.parametrize("page, answer, carried", [
    ("not loaded", "clear one", None), ("never spoke", "clear one", ("", None, True)),
    ("spoke", "clear one", (PROFILE, "private words", False)),
    ("spoke", None, (PROFILE, "private words", True)),  # a page that did not answer: its successor says what may be lost
])
def test_an_exec_hands_its_successor_the_tab_in_a_file_only_the_two_hold(world, monkeypatch, page, answer, carried):
    monkeypatch.delenv(renewal.CARRIER_ENV, raising=False)
    monkeypatch.setattr(renewal, "EXEC_ANSWER_SEC", 0.01)  # a page that does not answer is waited for that long, no longer
    world.original.page = answer
    if page != "not loaded":
        world.owner.listen()
        world.main_thread.run()
    if page == "spoke":
        world.say("private words")
    before, seen = dict(os.environ), []
    world.main_thread.at_once = True  # the main thread answers while the lifecycle thread waits for it
    world.owner_exit(due=True, handoff=lambda windowed: windowed(lambda: _successor_reads(seen)))
    world.main_thread.at_once = False
    (fd, taken), = seen
    assert taken == carried and dict(os.environ) == before
    with pytest.raises(OSError):
        os.fstat(fd)  # a refused exec keeps nothing of it
    with pytest.raises(RuntimeError):
        world.owner_exit(due=True, handoff=lambda windowed: (_ for _ in ()).throw(RuntimeError("the exec broke")))
    assert dict(os.environ) == before


def test_a_successor_takes_only_an_unnamed_file_of_its_own_bound(monkeypatch, tmp_path):
    named = tmp_path / "named"
    named.write_text(json.dumps({"v": 1, "whose": PROFILE, "record": "words"}), encoding="utf-8")
    fd = os.open(named, os.O_RDONLY)
    try:
        for value in (str(fd), "", "words", str(2 ** 20)):
            monkeypatch.setenv(renewal.CARRIER_ENV, value)
            assert renewal._take_carried() is None and renewal.CARRIER_ENV not in os.environ
        os.fstat(fd)  # a descriptor that is not such a file is not this module's to close
    finally:
        os.close(fd)
    words = b'{"v": 1, "whose": "%s", "record": "words"%s}'
    for payload, taken in ((words % (PROFILE.encode(), b', "left": false'), (PROFILE, "words", False)),
                           (words % (PROFILE.encode(), b""), (PROFILE, "words", True)),  # unsaid: it may have held one
                           (b'{"v": 2, "whose": "%s", "record": "words"}' % PROFILE.encode(), ("", None, True)),
                           (b'{"v": 1, "whose": "", "record": "words"}', ("", None, True)), (b"{not json", ("", None, True)),
                           (b"", None)):  # an empty file: nothing to bring, nothing to say
        monkeypatch.setenv(renewal.CARRIER_ENV, str(renewal._carrier(payload)))
        assert renewal._take_carried() == taken
    monkeypatch.setattr(renewal, "_CARRIER_LIMIT", 8)
    monkeypatch.setenv(renewal.CARRIER_ENV, str(renewal._carrier(b"a file past its bound")))
    assert renewal._take_carried() is None, "not read at all"


def _successor(world, carried):
    """An exec's successor: its own first page loaded by pywebview, then the tab its predecessor handed it."""
    world.owner = world.renewal(carried=carried)
    world.owner.listen()
    world.main_thread.run()


@pytest.mark.parametrize("left", [False, True])  # True: its predecessor's page did not answer
def test_an_execs_successor_brings_the_tab_into_a_fresh_view_while_its_first_page_stays_silent(world, left):
    _successor(world, (PROFILE, "private words", left))
    (_handler, name), = world.original.configuration_.added
    assert name == renewal.HANDLER and world.original.asked == [], "its first page is not told to speak"
    world.say("its first page's empty tab")  # a later document of that view would find the port: not heard either
    fresh, = WebKitHost.made
    world.to_placed(fresh)
    assert questions(world.original) == [renewal._UNSAVED] and world.original.reachable_when_asked == [False], \
        "asked once, as any page is, when nothing more reaches it"
    world.did_finish(fresh)
    assert fresh.session == {**whole("private words"), **({f"{renewal.STAGED}:left": "1"} if left else {})}
    assert world.native.content is fresh and world.asked == [8765]
    world.say("the new tab")
    assert world.owner._tab == (PROFILE, "the new tab", True) and world.ready() is None, "paid"


@pytest.mark.parametrize("answer", [STAY, FRESH])
def test_a_first_page_edited_before_the_carried_tab_comes_is_asked_about_too(world, answer):
    _successor(world, (PROFILE, "private words", False))
    fresh, = WebKitHost.made
    world.original.page = UNSAVED  # edited in the first moments of the replaced launcher's window
    world.to_placed(fresh)
    alert, = Alert.shown
    assert world.kept() and world.reachable() and fresh.releases == 1
    world.native.endSheet_returnCode_(alert.window(), answer)
    if answer == STAY:  # its first page stays, and says that the carried tab did not come
        assert world.kept() and world.original.asked[-1] == (renewal._ANNOUNCE % "true", None) and world.ready() is None
        return
    second = WebKitHost.made[-1]
    _place(world, second)
    assert second.session == whole("private words")


@pytest.mark.parametrize("why", ["another profile", "a fresh view that shows nothing"])
def test_a_carried_tab_that_cannot_come_is_said_by_the_first_page_which_is_heard_from_then_on(world, why):
    if why == "another profile":
        world.profiles[8765] = "fedcba9876543210"
    _successor(world, (PROFILE, "private words", False))
    if why == "another profile":
        assert WebKitHost.made == [], "its first page is fresh already: no second view only to say so"
    else:
        fresh, = WebKitHost.made
        world.to_placed(fresh)
        fresh.fail()
        world.main_thread.run(renewal.WAIT_SEC)
    assert world.kept() and world.original.asked[-1] == (renewal._ANNOUNCE % "true", None)
    world.say("typed into the first page")
    assert world.owner._tab == (PROFILE, "typed into the first page", True) and world.ready() is None


def test_a_successor_that_got_only_the_fact_says_it_at_once(world):
    _successor(world, ("", None, True))
    assert world.original.asked == [(renewal._ANNOUNCE % "true", None)] and WebKitHost.made == []


# -- the parts of the window that hold its view -----------------------------------------------------------------------
def test_only_macos_has_a_renewal_and_elsewhere_a_due_handoff_still_runs(monkeypatch):
    background = types.SimpleNamespace(chrome=types.SimpleNamespace(transitioning=lambda: False), zoom=None)
    monkeypatch.setattr(renewal.sys, "platform", "linux")
    kept = renewal.main_view_renewal(PywebviewWindow(), background, lambda: None)
    assert kept is renewal.NO_RENEWAL
    calls = []
    kept.after_restart_exit(4200, True, calls.append, "the transfer")
    kept.after_restart_exit(4200, False, calls.append, "never")
    kept.generation_ready()
    assert calls == ["the transfer"], "a due handoff runs through the launcher's own transfer, as before"
    monkeypatch.setattr(renewal.sys, "platform", "darwin")
    assert renewal.main_view_renewal(None, background, lambda: None) is renewal.NO_RENEWAL


def test_the_window_parts_follow_the_view_the_window_names(monkeypatch):
    calls = []

    def part(name):
        return types.SimpleNamespace(adopt_view=lambda view: calls.append((name, view)), transitioning=lambda: False,
                                     share_script=lambda: calls.append(name + " shares"))

    monkeypatch.setattr(renewal.sys, "platform", "darwin")
    monkeypatch.setattr(context_menu, "adopt_quote_view", lambda window, view, url: calls.append(("quote", view, url)))
    owner = renewal.main_view_renewal(PywebviewWindow(), types.SimpleNamespace(chrome=part("chrome"), zoom=part("zoom")),
                                      lambda: None)
    browser = types.SimpleNamespace(webview="old", url=ROOT)
    owner._second_view()
    owner._name(browser, "fresh", MOVED)
    assert calls == ["chrome shares", ("chrome", "fresh"), ("zoom", "fresh"), ("quote", "fresh", MOVED)]
    assert (browser.webview, browser.url) == ("fresh", MOVED)


def test_once_a_second_view_shares_its_script_only_the_windows_own_view_speaks_for_the_title_bar(monkeypatch):
    class Of:
        def __init__(self, view):
            self.view = view

        def webView(self):  # noqa: N802 (WebKit)
            return self.view

    class Unasked:
        def webView(self):  # noqa: N802 (WebKit)
            raise AssertionError("the ordinary window makes no new WebKit call")

    chrome, switched = WindowChrome(), []
    chrome._native, chrome._webview = object(), "the window's"
    monkeypatch.setattr(chrome, "_reconcile", lambda: switched.append(chrome._wanted))
    monkeypatch.setattr(chrome, "_set_appearance", lambda *args: None)
    chrome.receive({"type": "declare", "doc": 1.0, "chrome": "integrated"}, Unasked())
    assert switched == [True]
    chrome.share_script()
    chrome.receive({"type": "declare", "doc": 2.0, "chrome": ""}, Of("a fresh view"))  # its inert first document
    assert switched == [True] and chrome._doc == 1.0
    chrome.receive({"type": "declare", "doc": 3.0, "chrome": "integrated"}, Of("the window's"))
    chrome.adopt_view("a fresh view")
    chrome.receive({"type": "declare", "doc": 4.0, "chrome": "integrated"}, Of("a fresh view"))
    chrome.receive({"type": "declare", "doc": 5.0, "chrome": ""}, Of("the window's"))
    assert switched == [True, True, True] and chrome.document == 4.0, "the document the window shows"


def test_the_title_bar_measures_into_the_fresh_view_and_says_when_full_screen_moves():
    chrome = WindowChrome()
    chrome.adopt_view("fresh")
    assert chrome._webview is None, "a window whose title bar never integrated has nothing to move"
    chrome._webview, chrome._sent = "old", (1.0, 28.0, 70.0, 14.0)
    chrome.adopt_view("fresh")
    assert chrome._webview == "fresh" and chrome._sent == ()
    for phase, moving in (("entering", True), ("full", False), ("exiting", True), ("windowed", False), (None, False)):
        chrome._phase = phase
        assert chrome.transitioning() is moving
    chrome._closed = True
    chrome.adopt_view("later")
    assert chrome._webview == "fresh"


def test_the_page_zoom_carries_the_owners_size_to_the_fresh_view(tmp_path):
    zoom = PageZoom(data_dir=lambda: tmp_path)
    fresh = WebKitHost()
    zoom.adopt_view(fresh)
    assert fresh.zoom is None and zoom._view is None, "a window without a Cocoa page zoom keeps none"
    zoom._kind, zoom._percent, zoom._view = "cocoa", 125, "old"
    zoom.adopt_view(fresh)
    assert zoom._view is fresh and fresh.zoom == 1.25
    at_actual_size = WebKitHost()
    zoom._percent = 100
    zoom.adopt_view(at_actual_size)
    assert zoom._view is at_actual_size and at_actual_size.zoom is None


def test_the_quote_action_follows_the_fresh_view_and_its_port(monkeypatch):
    window = PywebviewWindow()
    monkeypatch.setattr(context_menu, "_quote_view", None)
    monkeypatch.setattr(context_menu, "_quote_ticket", "pending")
    context_menu.adopt_quote_view(window, "fresh", MOVED)
    assert context_menu._quote_view is None and context_menu._quote_ticket == "pending", "no quote action here"
    monkeypatch.setattr(context_menu, "_quote_view", "old")
    monkeypatch.setattr(context_menu, "_quote_origin", ROOT)
    context_menu.adopt_quote_view(window, "fresh", MOVED)
    assert context_menu._quote_view == "fresh" and context_menu._quote_origin == MOVED
    assert context_menu._quote_ticket == "", "a menu the old view opened offers nothing"


# -- the page, the server and the launcher around it ------------------------------------------------------------------
def test_the_page_and_the_launcher_name_the_same_port_key_word_and_bounds():
    from ouroboros.server_auth import _PUBLIC_HTTP_PATHS

    page = (REPO / "web" / "modules" / "window_handover.js").read_text(encoding="utf-8")
    leaf = (REPO / "web" / "modules" / "tab_state.js").read_text(encoding="utf-8")
    assert f"SHELL_PORT = '{renewal.HANDLER}'" in leaf and f"STAGED = '{renewal.STAGED}'" in page
    assert f"LEFT = '{renewal.STAGED}:left'" in leaf and "`${key}:left`" in renewal._STAGE, "one word that something stayed"
    word, asked = re.search(r"READY = '([^']+)', ASKED = '([^']+)'", page).groups()
    assert f"new CustomEvent('{word}', {{ detail: {{ left: %s }} }})" in renewal._ANNOUNCE and "detail.left" in page
    assert f"new CustomEvent('{word}', {{ detail: {{ away: %s }} }})" in renewal._AWAY and "detail.away" in page
    assert f"new CustomEvent('{asked}'" in renewal._UNSAVED
    assert set(re.findall(r"CustomEvent\('([^']+)'", inspect.getsource(renewal))) == {word, asked}, "it tells a page no more"
    assert "`unsaved\\n${JSON.stringify(sheetWords(kind))}` : 'clear'" in page
    words = re.search(r"const sheetWords = [\s\S]*?\}\);", page).group(0)
    assert all(f"{key}:" in words for key in renewal._SHEET) and "discard" not in page and "detail.holds" not in page
    assert "LIMIT" not in page and not hasattr(renewal, "TAB_LIMIT"), "no character bound of one room's words costs another its own"
    assert renewal.STORE_BYTES < 5 * 1024 * 1024 and renewal._CARRIER_LIMIT >= 3 * renewal.STORE_BYTES
    assert renewal.PROOF_PATH in _PUBLIC_HTTP_PATHS


class Index:
    """A generation's answer to ``/``, as urllib gives it."""

    def __init__(self, page):
        self.page, self.asked = page, []

    def __call__(self, url, timeout):
        self.asked.append((url, timeout))
        if isinstance(self.page, Exception):
            raise self.page
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, size):
        return self.page[:size]


def test_the_profile_is_read_off_the_generations_own_chat_page(monkeypatch):
    from ouroboros import server_web

    served = server_web.ServedUI.__new__(server_web.ServedUI)
    for scope, read in ((PROFILE, PROFILE), ("", "")):  # a generation that proves none names none
        served._current = server_web._Generation(server_web.UiSelection("builtin", REPO / "web"), None, profile_scope=scope)
        page = server_web._core_owned("<!doctype html><html><head><title>Ouroboros</title>", served.chat_preview_meta())
        index = Index(page.encode())
        monkeypatch.setattr(renewal.urllib.request, "urlopen", index)
        assert renewal.serving_profile(8771) == read and index.asked == [("http://127.0.0.1:8771/", 2)]
    served._current = server_web._Generation(server_web.UiSelection("directory", REPO / "web"), None, profile_scope=PROFILE)
    assert served.chat_preview_meta() == "", "another interface's page proves none: nothing goes"
    monkeypatch.setattr(renewal.urllib.request, "urlopen", Index(OSError("refused")))
    assert renewal.serving_profile(8771) == ""


def _bridge_resolver(endpoint):
    """launcher.main's own validator of a bridge file address, over a stand-in ready generation."""
    source = REPO / "launcher.py"
    function = next(node for node in ast.walk(ast.parse(source.read_text(encoding="utf-8")))
                    if isinstance(node, ast.FunctionDef) and node.name == "_resolve_bridge_file_url")
    namespace = {"_ready_setup_endpoint": lambda: endpoint, "urllib": types.SimpleNamespace(parse=urllib.parse)}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["_resolve_bridge_file_url"]


def test_the_file_bridge_addresses_the_ready_generation_or_refuses():
    path = "/api/tasks/t/reviews/skill/j?format=text"
    moved = _bridge_resolver((8771, None))
    assert moved(path) == moved(MOVED + path) == MOVED + path
    for resolve, address in ((moved, ROOT + path), (_bridge_resolver(None), path)):  # an older port; between generations
        with pytest.raises(ValueError):
            resolve(address)


class Proc:
    def __init__(self, pid, returncode):
        self.pid, self.returncode = pid, returncode

    def wait(self):
        return self.returncode

    def poll(self):
        return self.returncode


def _lifecycle(monkeypatch, view_renewal, exits, *, sources_changed=False, recycle=False):
    """Run ``launcher.agent_lifecycle_loop`` over children exiting with ``exits`` (this process's pid, then the next ones),
    every other launcher step a stand-in; returns the source handoffs it asked for."""
    import launcher
    from ouroboros import delegate_recovery

    shutdown, ports, procs, handoffs = threading.Event(), iter(range(8771, 8800)), [], []
    exits = list(exits)

    def start_agent(port):
        if not exits:
            shutdown.set()
            return None
        procs.append(Proc(os.getpid() + len(procs), exits.pop(0)))
        return procs[-1]

    requested = threading.Event()
    if recycle:
        requested.set()  # the first-run configuration's recycle, the launcher's own decision
    monkeypatch.setattr(launcher, "_view_renewal", view_renewal)
    monkeypatch.setattr(launcher, "_agent_restart_requested", requested)
    monkeypatch.setattr(launcher, "_shutdown_event", shutdown)
    monkeypatch.setattr(launcher, "_generation_port", None)
    monkeypatch.setattr(launcher, "_pre_generation_cleanup", lambda: [])
    monkeypatch.setattr(launcher, "automatic_launch_allowed", lambda *a: True)
    monkeypatch.setattr(launcher, "_clear_port_file", lambda: True)
    monkeypatch.setattr(launcher, "update_external_host", lambda *a: None)
    monkeypatch.setattr(launcher, "start_agent", start_agent)
    monkeypatch.setattr(launcher, "stop_agent", lambda: True)
    monkeypatch.setattr(launcher, "_await_generation_endpoint", lambda proc, **kw: next(ports))
    monkeypatch.setattr(launcher, "_update_server_process_record_port", lambda *a: None)
    monkeypatch.setattr(launcher, "_wait_for_server", lambda *a, **kw: True)
    monkeypatch.setattr(launcher, "_retire_agent", lambda *a: True)
    monkeypatch.setattr(launcher, "_bootstrap_context", lambda: None)
    monkeypatch.setattr(launcher, "sync_existing_repo_from_bundle", lambda *a: None)
    monkeypatch.setattr(launcher, "install_deps", lambda *a: True)
    monkeypatch.setattr(launcher, "launcher_sources_changed", lambda *a, **kw: sources_changed)
    monkeypatch.setattr(launcher, "_exec_source_launcher", lambda *a: handoffs.append("exec refused"))
    monkeypatch.setattr(delegate_recovery, "acknowledge_observed_restart_exit", lambda *a, **kw: True)
    monkeypatch.setattr(launcher.time, "sleep", lambda seconds: None)
    launcher.agent_lifecycle_loop(1)
    return handoffs


@pytest.mark.parametrize("changed", [False, True])
def test_the_loop_hands_every_exit_42_and_ready_generation_to_the_renewal(monkeypatch, changed):
    import launcher

    calls = []
    recorder = types.SimpleNamespace(
        after_restart_exit=lambda pid, due, handoff, transfer: (calls.append(("exit 42", pid, due)), due and handoff(transfer)),
        generation_ready=lambda: calls.append(("ready", launcher._generation_port)))  # published before it is told
    handoffs = _lifecycle(monkeypatch, recorder, [42, 1, 0], sources_changed=changed)
    # Exit 42, then a crash (exit 1) and an ordinary end (exit 0): only the first reaches the renewal's exit door.
    assert calls == [("ready", 8771), ("exit 42", os.getpid(), changed), ("ready", 8772), ("ready", 8773)]
    assert handoffs == (["exec refused"] if changed else []), "a due handoff still runs through the renewal"


def test_the_launchers_own_recycle_never_reaches_the_exit_door(monkeypatch):
    calls = []
    recorder = types.SimpleNamespace(after_restart_exit=lambda *a: calls.append("exit 42"),
                                     generation_ready=lambda: calls.append("ready"))
    _lifecycle(monkeypatch, recorder, [7], recycle=True)
    assert calls == ["ready"]


@pytest.mark.parametrize("door", [True, False])
def test_through_the_loop_only_the_owners_exit_schedules_a_turn(monkeypatch, tmp_path, door):
    if door:
        from ouroboros.delegate_recovery import prepare_owner_restart

        prepare_owner_restart(tmp_path)  # the owner's Restart, pressed in a browser while this window stayed black
    turns = []
    owner = renewal.MainViewRenewal(PywebviewWindow(), lambda: None, data_dir=tmp_path, repo_dir=tmp_path / "repo",
                                    on_appkit=lambda callback, *args, after=None: turns.append(args),
                                    off_appkit=lambda work: work())
    _lifecycle(monkeypatch, owner, [42, 0])
    assert turns == ([(1,)] if door else []), "the first open's generation schedules nothing either way"
