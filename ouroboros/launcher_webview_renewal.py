"""macOS: the owner's explicit Restart or a completed managed Update gives the main window a fresh WKWebView (#2791).

A server that exits 42 is replaced by the next generation while this shell and its NSWindow stay, and so did the web view:
in #2791 the window drew nothing until the app quit, while the server answered and the same chat worked in another
browser. Whose exit it was is read from the records of the exited process itself (``restart_provenance``). The launcher's
setup recycle, an agent's own restart, an older marker, a crash, Stop and Panic owe nothing, nor does a SHA or a port. A
due source handoff execs first, as before; a shell that goes on owes its window a fresh view. The server never waits for
any of it. The first open is untouched: nothing here runs before pywebview says its first page is loaded, and no delegate
or class is changed, so WebKit's and pywebview's own recovery of a failed process stays as it is.

**The turn** (AppKit's main thread) makes a fresh ``WebKitHost`` of the old view's configuration, which loads the ready
generation's ``/api/health`` out of sight and without a delegate (the window's title-bar script runs there as in every
document and is not heard): the view reaches this server and runs script. Then **input is handed off**: the old view is
hidden and the window's keyboard leaves it, what its page already sent is heard, and only now is that page asked
(``_UNSAVED``) whether an editor holds an unsaved change (Files, a Settings or Extensions form; only that it does and the
sheet's words, never what). Asked sooner it could be edited after its answer; asked now, its answer is its last word. An
editor that holds one and can still save it to this installation (the generation answers at its page's own address) gets
its view and input back and one AppKit sheet over the window, which AppKit draws however the page does: Stay (Return and
Esc) keeps the view, sends and saves nothing, and settles what this Restart or Update owed it, so no fresh view comes
later by itself; the other button asks for the fresh view without that change and takes the input from that very turn on,
so it leaves what the sheet named and nothing typed since. The answer acts only for the document asked about and the
generation ready then, never after a Stop, Panic, a closed window or another view; nothing waits for it, Quit neither.
While another sheet is open in the window none is added: when AppKit says that one ended, the page there then is asked
from the start. Any other answer lets the turn go on: a page that did not answer in time, or holds a change it cannot save
where it is, gets a fresh page that says once that something may not have come. From an observed exit 42 until a
generation this launcher owns answers at the page's address again, the page sends no write (``_AWAY``, tab_state.js),
whether the fresh view comes or not. Next the tab's record is staged (below). In one turn that asks again which generation
is ready and owned, the root is loaded, without pywebview's deferred ``load_url``, and the BrowserView names the fresh
view: pywebview's own first finished navigation puts it into the window and injects its bridge. Only then, while that same
generation still answers, the view is this window's and holds that generation's root, and before a deadline, is the old
view retired; that a frame was drawn is not claimed. Any step without its result, another generation, a Stop or Panic
(``_ready_setup_endpoint`` is None) gives the window its own view and input back, into the window again if pywebview had
already put the fresh one there, and logs which result is missing; the view stays owed for the next answering generation.
pywebview's mouse handlers fail on a view its BrowserView does not name, so nothing is hidden or placed in the turn while
a button is down or AppKit moves the window into or out of full screen. Nothing is shown, ordered or toggled.

**The tab's record** (``web/modules/window_handover.js``) is private to the document that wrote it and to the one view
made here to succeed it. After the first page is loaded the main view gets one message port. ``heard`` keeps only the
newest record WebKit itself attributes to the top-level document of the view this window names, at the root of the
loopback origin this process loaded there; a frame, a widget, a retired view, another origin or document is not heard. It
is one opaque string in this process's memory, never parsed, written to a file or logged here, and whole: no room of it
crowds out another's words or quote. It goes to the fresh view only once the generation it loads has shown its own data
profile, read off that generation's chat page before anything is given (``serving_profile``): the record's profile,
whatever the port. It is then an argument of one fixed function, in that view's own not yet shown document of that origin,
which puts it into that view's own sessionStorage, and says whether that storage took it: no address, script source,
storage copy, bridge method or endpoint carries it. Where the storage refused it, a page that answered keeps its view and
all it holds; one that did not is replaced, with the word that something may have stayed, as where the record cannot go.
It is a copy: that a fresh page opened shows neither what it took nor that it keeps it, so the replaced page is asked to
let nothing of its own drafts go.

**An exec** of a changed launcher (``_exec_with_tab``) hands input off in the turn that found every window out of full
screen (``launcher_window_chrome.transfer_when_windowed``), then asks the page, briefly (``EXEC_ANSWER_SEC``). One holding
an unsaved change, and a record that could not be written or that the successor's view could not keep whole
(``STORE_BYTES``), keeps this shell: the exec is refused before any teardown, as a failed probe refuses it, so the next
generation starts here once, its turn asks as above, and the changed launcher waits for its next start, which the sheet
says. Otherwise, for the owner's Restart or Update only, the same record goes along once: in a file without a name that
only this process and its successor hold, gone when the successor reads it at its start or when either process ends, named
by number in the successor's environment; a page that did not answer is said to have maybe lost something. The successor's
first page, which pywebview loads itself, stays silent, and the same turn brings the record into a fresh view; if that
turn cannot, the first page says that something stayed. Quit, or a launcher that kept no record (an older one), carries
nothing.

**Observed**, after the first open only: that a document finished loading again (pywebview's own ``loaded``), and when the
replaced view goes, a fixed category of its document, whether it was loading, and whether its page answered the question,
or WebKit's error domain (from a fixed list) and code; never an address or a message, and no cause is drawn from it.
Unqualified natively: that a hidden view without the keyboard takes no more input and still answers (a key already in
WebKit's own queue reaches the page first, unless a key handler there outlasts ``SETTLE_SEC``), that the fresh view gets
working web content and GPU processes, what the window shows meanwhile, and that a sheet's end and a Quit under this
module's sheet come as AppKit's headers say.
"""
from __future__ import annotations

import json
import logging
import os
import pathlib
import re
import stat
import sys
import threading
import time
import urllib.request
from typing import Any, Callable, Iterable, Optional
from urllib.parse import urlsplit

log = logging.getLogger("launcher.webview_renewal")

OWNER_RESTART, MANAGED_UPDATE = "owner_restart", "managed_update"
_CAUSES = {OWNER_RESTART: "the owner's Restart", MANAGED_UPDATE: "the managed Update it landed"}
HANDLER = "ouroborosWindowTab"  # the main document's port (tab_state.js SHELL_PORT)
STAGED = "ouro_window_handover"  # the fresh view's sessionStorage key: whose profile's record waits beside it, '' for none
# What a record may take of a tab's sessionStorage: WebKit's 5 MiB of an origin less its keys, at two bytes a character.
STORE_BYTES = 5 * 1024 * 1024 - 64 * 1024
PROOF_PATH = "/api/health"  # answers without a script, a store or sign-in (server_auth._PUBLIC_HTTP_PATHS)
STEP_SEC, SETTLE_SEC, WAIT_SEC = 0.05, 0.2, 0.25
LOAD_SEC, SCRIPT_SEC = 15.0, 6.0  # each document of the fresh view (the old view shows, then waits hidden), its script
# The page's time to answer the question: before an exec the next server's start waits for it; before a fresh view in
# this process only the window does, so a busy page is not taken for a silent one as soon.
EXEC_ANSWER_SEC, ANSWER_SEC = 2.0, 10.0
_WORDS = 400  # characters of each line of the page's own words for the sheet
# The sheet's words when the page names none (an older page, or words that do not read): English, as the app is authored.
_SHEET = {"title": "Ouroboros restarted",
          "text": "This window has an unsaved change. Stay to save it here, or open a fresh window without it.",
          "stay": "Stay and save", "fresh": "Open a fresh window without it",
          "later": "The app itself updates at its next start."}
STAGINGS = 5  # how often a record newer than the staged one is staged again
_PROFILE = re.compile(r"[0-9a-f]{16}")  # chat_preview.provenScope
# The profile a generation's chat page names, first in its <head> (server_web.chat_preview_meta, CHAT_PREVIEW_SCOPE_META).
_SCOPE_META = re.compile(rb'<meta name="ouroboros-chat-preview-scope" content="([0-9a-f]{16})">')
_DOMAINS = ("WKErrorDomain", "NSURLErrorDomain", "WebKitErrorDomain", "NSPOSIXErrorDomain")
CARRIER_ENV = "OUROBOROS_WINDOW_TAB_FD"  # one shot, for an exec's successor: the number of the file the tab came in
_CARRIER_LIMIT = 3 * STORE_BYTES + 1024  # bytes: the record's JSON escapes at most six of them per character
Adopt = Callable[[Any, str], None]  # (the view the window names now, its origin), on the main thread
_classes: dict = {}  # Objective-C class names are process-wide: the handler class is defined once

# Fixed, with no data in them: the loaded page may say what it keeps (its later documents find the port at their start),
# and a fresh window waits for an unsaved change there.
_ANNOUNCE = "window.dispatchEvent(new CustomEvent('ouro:window-tab', { detail: { left: %s } }))"
# Whether this document's writes may go: false while no generation this launcher owns is confirmed at its own address
# (after an exit 42 until the next one answers there, or when that one answers at another port).
_AWAY = "window.dispatchEvent(new CustomEvent('ouro:window-tab', { detail: { away: %s } }))"
# The question: "clear", or "unsaved" and, on its next line, the sheet's words in the page's language (JSON of
# ``_SHEET``'s keys, no content of the change); a page without its answer says "".
_UNSAVED = ("(() => { const asked = new CustomEvent('ouro:window-unsaved', { detail: { answer: '' } });"
            " window.dispatchEvent(asked); return String(asked.detail.answer); })()")
# The fixed function the fresh view runs in its own content world; ``say``, ``key``, ``whose``, ``record`` and ``left``
# are its arguments. False: the view's own storage refused something of it.
_STAGE = ("if (say) { try { if (record) sessionStorage.setItem(`${key}:${whose}`, record); sessionStorage.setItem(key, whose);"
          " if (left) sessionStorage.setItem(`${key}:left`, '1'); } catch (error) { return false; } } return true;")


def restart_provenance(data_dir: Any, repo_dir: Any, pid: int) -> str:
    """Whose request the observed exit 42 of server ``pid`` was: ``owner_restart`` when the active restart transaction is
    the owner's door that process prepared and no boot consumed; ``managed_update`` when the managed update that process
    itself began (``supervisor_pid`` in its transaction) passed its own check and waits for a first boot of the code it
    landed; "" for anything else, unreadable included."""
    try:
        from ouroboros.delegate_recovery import active_restart_transaction

        door = active_restart_transaction(data_dir)
        if (door.get("door") == OWNER_RESTART and door.get("supervisor_pid") == pid and not door.get("door_applied_at")
                and door.get("status") in ("prepared", "normal_exit_acknowledged")):
            return OWNER_RESTART
        marker = pathlib.Path(repo_dir) / ".git" / "ouroboros-update-tx.json"
        update = json.loads(marker.read_text(encoding="utf-8")) if marker.is_file() else {}
        if (update.get("supervisor_pid") == pid and update.get("phase") == "pending_boot_smoke"
                and update.get("pre_restart_smoke") == "passed" and not update.get("boot_attempts")):
            return MANAGED_UPDATE
    except Exception:
        log.warning("Whose restart server pid %s made could not be read; the window keeps its web view.", pid, exc_info=True)
    return ""


def serving_profile(port: int) -> str:
    """The data profile the ready generation on ``port`` serves its chat page for, read off its own index (a page of
    another profile is never given this one's words); "" when it proves none or does not answer. Off AppKit's thread."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{int(port)}/", timeout=2) as response:
            found = _SCOPE_META.search(response.read(16384))
    except Exception:
        return ""
    return found.group(1).decode("ascii") if found else ""


def _carrier(data: bytes) -> int:
    """A file without a name, readable only through the descriptor returned, which an exec keeps: written, rewound."""
    import tempfile

    fd, path = tempfile.mkstemp(prefix="ouroboros-tab-")  # owner-only, in this user's own temporary folder
    try:
        os.unlink(path)
        _fill(fd, data)
        os.set_inheritable(fd, True)
    except BaseException:
        os.close(fd)
        raise
    return fd


def _fill(fd: int, data: bytes) -> None:
    """``data`` into an empty carrier, rewound for its reader."""
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view):]
    os.lseek(fd, 0, os.SEEK_SET)


def _take_carried() -> Optional[tuple]:
    """What a predecessor's exec handed this launcher (``_exec_with_tab``), taken once as this module loads, before this
    launcher starts any process: ``(whose, record, left)``, ``("", None, True)`` when only the fact that something stayed
    came, None for nothing (an empty file). ``left``: its page did not answer. A descriptor of no such file is left alone."""
    raw = os.environ.pop(CARRIER_ENV, "")
    if not raw.isdigit():
        return None
    fd = int(raw)
    try:
        facts = os.fstat(fd)
        if not stat.S_ISREG(facts.st_mode) or facts.st_nlink != 0 or facts.st_size > _CARRIER_LIMIT:
            return None
        carrier = os.fdopen(fd, "rb")
    except OSError:
        return None
    try:
        with carrier:
            data = carrier.read(_CARRIER_LIMIT + 1)
        if not data:
            return None
        payload = json.loads(data.decode("utf-8"))
        whose, record = payload.get("whose"), payload.get("record")
        if payload.get("v") == 1 and isinstance(whose, str) and _PROFILE.fullmatch(whose) and isinstance(record, str):
            return whose, record, payload.get("left") is not False
    except Exception:
        log.warning("The tab a replaced launcher handed over could not be read; the window says what may have stayed.")
    return "", None, True


_carried = _take_carried()


class _KeptView:
    """Every shell without a renewal (Windows, Linux, a browser fallback, before the main window exists): an exit 42
    runs its source handoff as before, and every generation keeps the view it has."""

    def after_restart_exit(self, pid: int, due: bool, handoff: Callable[..., None], transfer: Callable[..., bool]) -> None:
        if due:
            handoff(transfer)

    def generation_ready(self) -> None:
        pass


NO_RENEWAL = _KeptView()


def main_view_renewal(window: Any, background: Any, read_endpoint: Callable[[], Any]) -> Any:
    """The main window's renewal on macOS, ``NO_RENEWAL`` elsewhere; its title bar, page zoom and quote action follow it.
    ``read_endpoint`` is the launcher's (port, process) of the ready generation it owns, or None."""
    global _carried
    if sys.platform != "darwin" or window is None or background is None:
        return NO_RENEWAL
    from ouroboros.config import DATA_DIR, REPO_DIR
    from ouroboros.launcher_context_menu import adopt_quote_view

    chrome, zoom = background.chrome, background.zoom
    renewal = MainViewRenewal(window, read_endpoint, data_dir=DATA_DIR, repo_dir=REPO_DIR, carried=_carried,
                              adopt=(lambda view, _origin: chrome.adopt_view(view), lambda view, _origin: zoom.adopt_view(view),
                                     lambda view, origin: adopt_quote_view(window, view, origin)),
                              waits=(chrome.transitioning,), second_view=chrome.share_script,
                              document=lambda: chrome.document)
    _carried = None  # one window takes it
    window.events.loaded += renewal.listen
    return renewal


def _call_on_appkit(callback: Callable[..., None], *args: Any, after: Optional[float] = None) -> None:
    """``callback`` in a later turn of AppKit's main thread, ``after`` seconds on when given. In the pinned PyObjC (12.2.1)
    ``callLater`` itself has the main thread set the timer, so either call may come from any thread."""
    from PyObjCTools import AppHelper

    if after is None:
        AppHelper.callAfter(callback, *args)
    else:
        AppHelper.callLater(after, callback, *args)


def _request(url: str) -> Any:
    import Foundation

    return Foundation.NSURLRequest.requestWithURL_(Foundation.NSURL.URLWithString_(url))


def _address(view: Any) -> str:
    url = view.URL()
    return "" if url is None else str(url.absoluteString())


def _port_of(url: Any) -> int:
    parts = urlsplit(str(url or ""))
    return (parts.port or 0) if parts.scheme == "http" and parts.hostname == "127.0.0.1" else 0


def _mouse_down() -> bool:
    import AppKit

    return bool(AppKit.NSEvent.pressedMouseButtons())


def _handler_class() -> Any:
    if "handler" not in _classes:
        import Foundation

        class OuroborosWindowTabHandler(Foundation.NSObject):
            def userContentController_didReceiveScriptMessage_(self, controller, message):
                self.renewal.heard(message)

        _classes["handler"] = OuroborosWindowTabHandler
    return _classes["handler"]


def _say(view: Any, script: str) -> None:
    view.evaluateJavaScript_completionHandler_(script, None)


def _outcome(error: Any) -> str:
    """The page's answer, as a fixed category: WebKit's error domain from a fixed list and its code, never its words."""
    if error is None:
        return "answered"
    domain = str(error.domain())
    return f"refused ({domain if domain in _DOMAINS else 'another domain'} {int(error.code())})"


def _read_answer(answer: Optional[str]) -> tuple:
    """The page's answer: whether an editor holds an unsaved change, and the sheet's words, the page's own where they
    read as short lines (never more than ``_WORDS`` characters each), else ``_SHEET``'s."""
    first, _, rest = (answer or "").partition("\n")
    if first.split(" ", 1)[0] != "unsaved":
        return False, {}
    words = dict(_SHEET)
    try:
        said = json.loads(rest) if rest else {}
        for key in _SHEET:
            value = said.get(key) if isinstance(said, dict) else None
            if isinstance(value, str) and value.strip():
                words[key] = value.strip()[:_WORDS]
    except Exception:
        log.debug("The page's words for the sheet did not read; its English ones are shown.")
    return True, words


def _hold_input(browser: Any, view: Any, held: bool) -> None:
    """``held``: nothing more reaches ``view``, which is hidden and has not the window's keyboard; else both come back."""
    view.setHidden_(held)
    browser.window.makeFirstResponder_(None if held else view)


class _Sheet:
    """The one open sheet: the window, view and document it asked about, the alert and its key monitor; ``stale`` once
    another document finished loading there."""

    def __init__(self, browser: Any, old: Any, alert: Any, document: Any) -> None:
        self.browser, self.old, self.alert, self.document = browser, old, alert, document
        self.monitor: Any = None
        self.stale = False


def _retire(view: Any) -> None:
    """As pywebview's own close retires its view, then the retain held for it is given back, each step on its own."""
    for step in (lambda: view.setNavigationDelegate_(None), lambda: view.setUIDelegate_(None),
                 lambda: view.loadHTMLString_baseURL_("", None), view.removeFromSuperview, view.release):
        try:
            step()
        except Exception:
            log.debug("A retired web view refused a step.", exc_info=True)


class _Attempt:
    """One fresh view on its way into the window: the old one is hidden, its page asked, its record staged, then the fresh
    one placed (the BrowserView names it) until pywebview shows its document. ``discard``: its owner chose it on the sheet,
    so no page is asked. ``left``: its page will say that something may not have come; ``bare``: only that is staged."""

    def __init__(self, ticket: int, owed: int, endpoint: Any, browser: Any, old: Any, new: Any, discard: bool,
                 left: bool) -> None:
        self.ticket, self.owed, self.port, self.process = ticket, owed, int(endpoint[0]), endpoint[1]
        self.browser, self.old, self.new, self.old_url = browser, old, new, browser.url
        self.root = f"http://127.0.0.1:{self.port}"
        self.deadline = time.monotonic() + LOAD_SEC
        self.hidden = self.placed = self.bare = False
        self.tab: Any = None  # the old view's record as the fresh one was given it
        self.stagings, self.waiting = 0, None  # ``waiting``: the question or staging call whose answer is awaited
        self.document, self.loading, self.discard, self.left = "unread", False, discard, left
        self.script = "answered" if discard else "not asked"

    def observe_old(self) -> None:
        """What the view about to be replaced was, in fixed categories."""
        try:
            at = urlsplit(_address(self.old))
            self.document = "none" if not at.netloc else (
                "chat" if at.path in ("", "/") and at.netloc == f"127.0.0.1:{_port_of(self.old_url)}" else "other")
            self.loading = bool(self.old.isLoading())
        except Exception:
            log.debug("The replaced web view was not observed.", exc_info=True)


class MainViewRenewal:
    """The lifecycle thread counts what is owed (``_owed``) and which generation answered last (``_ticket``), and runs an
    exec's steps; the profile a generation serves is read off AppKit's thread; everything else is the main thread's."""

    def __init__(self, window: Any, read_endpoint: Callable[[], Any], adopt: Iterable[Adopt] = (),
                 waits: Iterable[Callable[[], bool]] = (), second_view: Callable[[], None] = lambda: None,
                 on_appkit: Callable[..., None] = _call_on_appkit, data_dir: Any = ".", repo_dir: Any = ".",
                 carried: Optional[tuple] = None, document: Callable[[], Any] = lambda: None,
                 profile_of: Callable[[int], str] = serving_profile,
                 off_appkit: Callable[[Callable[[], None]], None] = lambda work: threading.Thread(
                     target=work, name="window-renewal-profile", daemon=True).start()) -> None:
        self._window, self._read_endpoint = window, read_endpoint
        self._adopt, self._waits, self._second_view = tuple(adopt), (_mouse_down, *waits), second_view
        self._on_appkit, self._off_appkit, self._profile_of = on_appkit, off_appkit, profile_of
        self._document = document  # which document the window shows now (its title bar's word on it)
        self._data_dir, self._repo_dir = data_dir, repo_dir
        self._owed = self._paid = self._ticket = 0
        self._cause = ""
        self._tab: Any = None  # (its profile, its record, whether unsent things are in it); None: never heard
        self._serving: Any = None  # (process, port, the profile its chat page names) of the generation last asked
        self._attempt: Optional[_Attempt] = None
        self._sheet: Any = None  # the one sheet that asks the owner about an unsaved change, while it is open
        self._sheet_end: Any = None  # AppKit's observer of the end of another sheet, while the question waits for it
        self._away: Any = None  # (the view, whether its writes are held) as that view's document was last told
        self._withheld: Any = None  # the view an exec's question took input from, until it goes or gives it back
        self._shell_waits = self._listening = False  # a changed launcher was not exec'd: it waits for its next start
        whose, record, left = carried or ("", None, False)
        self._carried, self._carried_left = record is not None, bool(left)
        if self._carried:  # an exec's predecessor: owed into a fresh view; until then the first page stays silent
            self._tab, self._owed, self._cause = (whose, record, True), 1, "the launcher's replacement"
        self._left = carried is not None and record is None

    # -- the lifecycle thread ------------------------------------------------------------------------------------------
    def after_restart_exit(self, pid: int, due: bool, handoff: Callable[..., None], transfer: Callable[..., bool]) -> None:
        """After the observed exit 42 of server ``pid`` and the dependency sync: ``handoff`` (the changed launcher's exec)
        runs when ``due``, as before, through ``transfer``, its steps on the main thread
        (``launcher_window_chrome.transfer_when_windowed``), the tab along when the exit was the owner's; it returns only
        when refused, and then this shell goes on, starts the next generation and owes the owner a fresh view. Whoever's
        exit it was, the window's page sends no write until a generation this launcher owns answers at its address again."""
        if self._listening:
            self._on_appkit(self._hold_writes, True)
        cause = restart_provenance(self._data_dir, self._repo_dir, pid)
        if due:
            self._exec_with_tab(handoff, transfer, bool(cause))
        if cause:
            self._cause, self._owed = _CAUSES[cause], self._owed + 1
            log.info("Server pid %s exited 42 for %s; the main window is owed a fresh web view.", pid, self._cause)

    def _exec_with_tab(self, handoff: Callable[..., None], transfer: Callable[..., bool], owners: bool) -> None:
        """The exec with input handed off first (``_guarded``), the newest whole record along in a file without a name for
        the owner's Restart or Update (``owners``). What returns is refused, and leaves the window its view."""
        try:
            fd = _carrier(b"") if owners else None  # its successor reads what it holds by then (``_fill_carrier``)
        except Exception:
            self._shell_waits = True
            return log.warning("The changed launcher waits for its next start: no file for its tab.", exc_info=True)
        if fd is not None:
            os.environ[CARRIER_ENV] = str(fd)
        try:
            handoff(lambda final, cancelled=lambda: False: self._guarded(transfer, final, cancelled, fd))
        finally:
            os.environ.pop(CARRIER_ENV, None)
            if fd is not None:
                os.close(fd)
            if self._withheld is not None:
                self._on_appkit(self._give_back)

    def _guarded(self, transfer: Callable[..., bool], final: Callable[[], None], cancelled: Callable[[], bool],
                 fd: Optional[int]) -> bool:
        """``transfer`` with the window's page asked between its turn that takes input and the one that runs ``final``
        (teardown and exec). False refuses before any teardown, as ``transfer`` does: for an unsaved change, or a record
        that cannot go whole. The next server's start waits ``EXEC_ANSWER_SEC`` for the answer, no longer."""
        answers, done = [], threading.Event()

        def answered(result: Any, error: Any) -> None:
            try:
                answers.append(str(result or "") if error is None else None)
            except BaseException:  # a Python error leaving a WebKit callback ends the process
                pass
            done.set()

        def ask() -> None:
            try:
                self._withheld.evaluateJavaScript_completionHandler_(_UNSAVED, answered)
            except Exception:
                done.set()

        def hand_off() -> None:  # the main thread's turn that takes the input; the settle delay counts from it
            if self._attempt is not None:
                self._end(self._attempt, "the server restarts", final=False)
            browser = self._browser()
            self._withheld = getattr(browser, "webview", None)
            if self._withheld is not None:
                _hold_input(browser, self._withheld, True)
            self._on_appkit(ask, after=SETTLE_SEC)

        if self._listening:
            if not transfer(hand_off, cancelled):
                return False
            done.wait(SETTLE_SEC + EXEC_ANSWER_SEC)
        answer = answers[0] if answers else None
        if _read_answer(answer)[0]:
            refused = "the main window's page holds an unsaved change"
        elif not self._fill_carrier(fd, self._listening and answer is None):
            refused = "the main window's tab cannot go whole"
        else:
            return transfer(final, cancelled)
        self._shell_waits = True
        log.info("The changed launcher waits for its next start: %s.", refused)
        return False

    def _give_back(self) -> None:
        """Main thread: a refused exec leaves the view that its question took input from as it was."""
        view, self._withheld = self._withheld, None
        browser = self._browser()
        try:
            if view is not None and browser is not None and browser.webview is view:
                _hold_input(browser, view, False)
        except Exception:
            log.warning("The main window's own web view could not be given back whole.", exc_info=True)

    def _fill_carrier(self, fd: Optional[int], left: bool) -> bool:
        """The record as it last stood, for the exec's successor (an empty file: nothing to bring); False where it cannot go
        whole, so that its only copy stays with the page. ``fd`` None: nothing travels."""
        if fd is None:
            return True
        whose, record, unsent = self._last_word()
        if record is None and not unsent and not left:
            return True
        try:
            if record is not None and len(record.encode("utf-16-le")) > STORE_BYTES:
                return False
            payload = {"v": 1, "whose": whose, "record": record, "left": left}
            _fill(fd, json.dumps(payload, ensure_ascii=False).encode("utf-8"))
        except Exception:
            log.warning("The tab could not be handed to the replacing launcher.", exc_info=True)
            return False
        return True

    def generation_ready(self) -> None:
        """A generation answers health. Nothing is scheduled unless a fresh view is owed: the first open, a crash restart
        and a recycle make no call; an owed view first asks which profile that generation serves. Each one says whether
        the window's page may write again: only to this generation at that page's own address."""
        if self._listening:
            try:
                self._on_appkit(self._confirm_address)
            except Exception:
                log.warning("The main window's page was not told whether it may write.", exc_info=True)
        if self._owed == self._paid:
            return
        self._ticket += 1
        ticket = self._ticket
        try:
            self._off_appkit(lambda: self._ask(ticket))
        except Exception:
            log.warning("The main window's web view turn could not be scheduled.", exc_info=True)

    def _ask(self, ticket: int) -> None:
        """Off AppKit's thread: the ready generation's profile, kept unless a newer generation answered meanwhile, then
        its turn."""
        endpoint = self._read_endpoint()
        if endpoint is not None:
            serving = (endpoint[1], int(endpoint[0]), self._profile_of(int(endpoint[0])))
            if ticket == self._ticket:
                self._serving = serving
        self._on_appkit(self._turn, ticket)

    # -- the tab's record ----------------------------------------------------------------------------------------------
    def listen(self) -> None:
        """pywebview ``loaded`` (a worker thread): the ordinary path has its first page, so its view may be listened to; a
        carried tab is brought now. A later one is a fact for the log: the page or WebKit's own recovery loaded it
        again, or a fresh view showed."""
        if self._listening:
            log.info("Main window: its document finished loading again.")
            self._on_appkit(self._document_loaded)
            return
        self._listening = True
        self._on_appkit(self._hear)
        if self._carried:
            self._ask(self._ticket)

    def _hear(self) -> None:
        try:
            view = self._browser().webview
            handler = _handler_class().alloc().init()  # the content controller, shared by a successor, retains it
            handler.renewal = self
            view.configuration().userContentController().addScriptMessageHandler_name_(handler, HANDLER)
            if not self._carried:
                _say(view, _ANNOUNCE % ("true" if self._left else "false"))
        except Exception:
            log.warning("The main page's tab is not heard; a renewed window opens without it.", exc_info=True)

    def heard(self, message: Any) -> None:
        """A message of the port (main thread). WebKit, not the message, says which view, frame, origin and document sent
        it; only the top-level document of the view this window names, at the root of the origin loaded there, is kept,
        and nothing while a carried tab waits for its fresh view."""
        try:
            frame, browser = message.frameInfo(), self._browser()
            if self._carried or browser is None or message.webView() != browser.webview or not frame.isMainFrame():
                return
            origin, document = frame.securityOrigin(), urlsplit(str(frame.request().URL().absoluteString()))
            port = _port_of(browser.url)  # pywebview's record of what this process loaded there
            if (not port or (str(origin.protocol()), str(origin.host()), int(origin.port())) != ("http", "127.0.0.1", port)
                    or document.path not in ("", "/")):
                return
            body = dict(message.body())
            whose, record = body.get("scope"), body.get("record")
            if isinstance(record, str) and isinstance(whose, str) and _PROFILE.fullmatch(whose):
                self._tab = (str(whose), str(record), bool(body.get("unsent")))
        except BaseException:  # a Python error leaving a WebKit callback ends the process
            log.debug("A tab message was not read.", exc_info=True)

    def _last_word(self) -> tuple:
        """What the main page last said; one that loaded and never spoke may have kept anything."""
        return self._tab or ("", None, self._listening)

    def _whole(self, process: Any, port: int) -> bool:
        """The record may go whole to a page of the generation (``process`` on ``port``): it names that one's profile."""
        whose, record, _ = self._last_word()
        serving = self._serving
        return bool(record is not None and serving is not None and serving[0] is process and serving[1] == port
                    and serving[2] == whose)

    def _handover(self, attempt: _Attempt) -> dict:
        """The staging function's arguments for the attempt's successor: the newest record whole, else only that something
        may stay behind, else nothing; and whether it says that something may not have come."""
        whose, record, unsent = self._last_word()
        whole = not attempt.bare and self._whole(attempt.process, attempt.port)
        return {"key": STAGED, "whose": whose if whole else "", "record": record if whole else "",
                "say": "yes" if whole or unsent or attempt.left else "", "left": "yes" if attempt.left else ""}

    def _drop_carried(self, view: Any) -> None:
        """The carried tab cannot come: the window's own page says so, and is heard from now on."""
        self._carried, self._tab, self._paid = False, None, self._owed
        try:
            _say(view, _ANNOUNCE % "true")
        except Exception:
            log.warning("The main page was not told that its tab stayed behind.", exc_info=True)
        log.warning("Main window: the tab the replaced launcher handed over did not come; its page says so.")

    # -- the main thread -----------------------------------------------------------------------------------------------
    def _browser(self) -> Any:
        from webview.platforms.cocoa import BrowserView

        return BrowserView.instances.get(self._window.uid)

    def _busy(self) -> bool:
        for wait in self._waits:
            try:
                if wait():
                    return True
            except Exception:
                log.debug("A window wait could not be read.", exc_info=True)
        return False

    def _turn(self, ticket: int) -> None:
        """An older generation's turn yields to the newest; a view already placed ends on its own and looks again."""
        if (ticket != self._ticket or self._owed == self._paid or self._sheet is not None
                or (self._attempt is not None and self._attempt.placed)):
            return  # an open sheet: its answer is for the generation ready then
        if self._attempt is not None:
            self._end(self._attempt, "a newer generation answers", final=False)
        try:
            endpoint = self._read_endpoint()
            if endpoint is None:
                return  # it stopped meanwhile: the next answering generation asks again
            if self._sheet_end is not None and int(endpoint[0]) == _port_of(getattr(self._browser(), "url", "")):
                return  # another sheet is open there: its end asks the page there then
            if self._busy():
                self._on_appkit(self._turn, ticket, after=WAIT_SEC)
            else:
                self._begin(ticket, endpoint)
        except BaseException:  # an AppKit turn: nothing may leave it
            log.warning("The main window's turn failed; its web view stays.", exc_info=True)

    def _begin(self, ticket: int, endpoint: Any) -> None:
        browser = self._browser()
        old = getattr(browser, "webview", None)
        if old is None or not self._window.events.shown.is_set():
            return  # closed, or not yet shown: its first document is still the window's own
        if self._carried and not self._whole(endpoint[1], int(endpoint[0])):
            return self._drop_carried(old)  # its first page is as fresh: only the tab would have needed a second view
        self._make(ticket, endpoint, browser, old)

    def _ask_owner(self, browser: Any, old: Any, words: dict) -> None:
        """One AppKit sheet over the window, seen however the page draws: Stay is Return and Esc too, only the other button
        asks for the fresh view, and nothing waits for the answer."""
        import AppKit

        window = browser.window
        if window.attachedSheet() is not None:
            return self._ask_after_sheet(window)
        alert = AppKit.NSAlert.alloc().init()
        alert.setAlertStyle_(AppKit.NSAlertStyleWarning)
        alert.setMessageText_(words["title"])
        alert.setInformativeText_(words["text"] + ("\n\n" + words["later"] if self._shell_waits else ""))
        alert.addButtonWithTitle_(words["stay"])  # the first button: Return
        alert.addButtonWithTitle_(words["fresh"])
        # By default a window shown modally stops the app's termination (NSWindow.h): Quit goes on as without this one.
        alert.window().setPreventsApplicationTerminationWhenModal_(False)
        sheet = self._sheet = _Sheet(browser, old, alert, self._document())

        def escape(event: Any) -> Any:  # Esc on the sheet is Stay too
            try:
                if event.keyCode() == 53 and event.window() == alert.window() and self._sheet is sheet:
                    window.endSheet_returnCode_(alert.window(), AppKit.NSAlertFirstButtonReturn)
                    return None
            except BaseException:  # an AppKit callback: nothing may leave it
                log.debug("Esc on the sheet was not taken.", exc_info=True)
            return event

        def answered(code: Any) -> None:
            try:
                self._sheet_answered(sheet, code)
            except BaseException:  # an AppKit callback: nothing may leave it
                log.warning("The sheet's answer was not taken.", exc_info=True)

        sheet.monitor = AppKit.NSEvent.addLocalMonitorForEventsMatchingMask_handler_(AppKit.NSEventMaskKeyDown, escape)
        alert.beginSheetModalForWindow_completionHandler_(window, answered)
        log.info("Main window: its page holds an unsaved change; a sheet asks its owner whether to stay.")

    def _ask_after_sheet(self, window: Any) -> None:
        """Another sheet is open in the window: the launcher's own setup question, WebKit's, or one whose document went
        and which is still closing. AppKit would queue this one behind it, with an answer that grows old; instead, once
        AppKit says that a sheet of this window ended, a later turn asks the page there then. Nothing polls meanwhile."""
        if self._sheet_end is not None:
            return  # an earlier question waits for the same end
        import AppKit

        center = AppKit.NSNotificationCenter.defaultCenter()

        def again() -> None:
            try:
                observer, self._sheet_end = self._sheet_end, None
                if observer is not None:
                    center.removeObserver_(observer)
                    if self._attempt is None:  # else a fresh view is on its way by a later question
                        self._turn(self._ticket)
            except BaseException:  # an AppKit turn: nothing may leave it
                log.warning("The end of another sheet was not taken.", exc_info=True)

        def ended(_note: Any) -> None:  # where AppKit posts it: the main thread, inside that sheet's own end
            try:
                self._on_appkit(again)
            except BaseException:  # an AppKit callback: nothing may leave it
                log.warning("The end of another sheet was not taken.", exc_info=True)

        self._sheet_end = center.addObserverForName_object_queue_usingBlock_(
            AppKit.NSWindowDidEndSheetNotification, window, None, ended)
        log.info("Main window: its page holds an unsaved change, and another sheet is open; its owner is asked after that.")

    def _sheet_answered(self, sheet: "_Sheet", code: Any) -> None:
        """The owner's answer, for the document the sheet asked about and the generation ready now; a sheet whose
        document went, a Stop or Panic, a closed window or another view take nothing from it."""
        import AppKit

        if self._sheet is not sheet:
            return
        self._sheet = None
        try:
            AppKit.NSEvent.removeMonitor_(sheet.monitor)
        except Exception:
            log.debug("The sheet's key monitor was not removed.", exc_info=True)
        if sheet.stale or self._document() != sheet.document:  # its document went: the one there now is asked
            return self._turn(self._ticket)
        current, browser, old = self._read_endpoint(), sheet.browser, sheet.old
        if (current is None or self._owed == self._paid or self._attempt is not None or self._browser() is not browser
                or browser.webview is not old):
            return
        moved = int(current[0]) != _port_of(browser.url)  # a later generation answers elsewhere: Save cannot go there
        if code == AppKit.NSAlertFirstButtonReturn and not moved:
            if self._carried:
                self._drop_carried(old)  # the first page stays, and says that its predecessor's tab did not come
            self._paid = self._owed
            log.info("Main window: its owner stays with an unsaved change; the window keeps its web view until the next "
                     "Restart or Update.")
        elif code in (AppKit.NSAlertFirstButtonReturn, AppKit.NSAlertSecondButtonReturn):
            self._make(self._ticket, current, browser, old, discard=code == AppKit.NSAlertSecondButtonReturn)

    def _hold_writes(self, held: bool) -> None:
        """Main thread: the document of the view this window names hears, at each change, whether its writes are held
        (tab_state.js); a document never told holds none."""
        try:
            view = getattr(self._browser(), "webview", None)
            if view is None or held == (self._away is not None and self._away[0] is view and self._away[1]):
                return
            _say(view, _AWAY % ("true" if held else "false"))
            self._away = (view, held)
        except Exception:
            log.warning("The main window's page was not told whether it may write.", exc_info=True)

    def _confirm_address(self) -> None:
        """Its writes go again only while the generation this launcher owns answers at that page's own address."""
        browser, endpoint = self._browser(), self._read_endpoint()
        if browser is not None:
            self._hold_writes(endpoint is None or int(endpoint[0]) != _port_of(browser.url))

    def _document_loaded(self) -> None:
        """Another document in the window's view: its writes start free and are said again; a sheet that asked about
        the document before is ended, and the new one is asked."""
        self._away = None
        self._confirm_address()
        sheet = self._sheet
        if sheet is not None:
            sheet.stale = True
            try:
                sheet.browser.window.endSheet_(sheet.alert.window())
            except Exception:
                log.warning("A sheet about a document that went was not ended.", exc_info=True)

    def _make(self, ticket: int, endpoint: Any, browser: Any, old: Any, discard: bool = False) -> None:
        """The fresh view loads its first document out of sight. ``discard``: its owner chose it on the sheet, so the old
        view takes no input from this very turn on and its page is not asked again."""
        from webview.platforms.cocoa import BrowserView

        try:
            self._second_view()
            new = BrowserView.WebKitHost.alloc().initWithFrame_configuration_(old.frame(), old.configuration())
            new.retain()  # as pywebview holds its own view; _retire gives it back
            attempt = self._attempt = _Attempt(ticket, self._owed, endpoint, browser, old, new, discard,
                                               self._carried and self._carried_left)
            if discard:
                attempt.hidden = True
                _hold_input(browser, old, True)
            new.pywebview_window = self._window
            agent = old.customUserAgent()
            if agent:
                new.setCustomUserAgent_(agent)
            new.loadRequest_(_request(attempt.root + PROOF_PATH))
            self._later(STEP_SEC, self._prove, attempt)
        except BaseException:  # an AppKit turn: nothing may leave it
            log.warning("The main window keeps its web view: a fresh one could not be made.", exc_info=True)
            if self._attempt is not None:
                self._end(self._attempt, "the fresh view could not be made")

    def _later(self, after: float, step: Callable[[_Attempt], None], attempt: _Attempt) -> None:
        def run() -> None:
            if attempt is not self._attempt:
                return
            try:
                step(attempt)
            except BaseException:  # an AppKit turn: nothing may leave it
                log.warning("A step of the main window's fresh web view failed.", exc_info=True)
                self._end(attempt, "a step failed")

        self._on_appkit(run, after=after)

    def _alive(self, attempt: _Attempt, view: Any) -> bool:
        """The same ready generation, process and port this attempt began with, and the window still names ``view``."""
        endpoint = self._read_endpoint()
        return bool(attempt.ticket == self._ticket and endpoint is not None and endpoint[1] is attempt.process
                    and int(endpoint[0]) == attempt.port and self._browser() is attempt.browser
                    and attempt.browser.webview is view)

    def _prove(self, attempt: _Attempt) -> None:
        """The fresh view's first document is there: input is handed off, and what the old page already sent is heard."""
        if not self._alive(attempt, attempt.old):
            return self._end(attempt, "the generation it was made for ended", final=False)
        loading = attempt.new.isLoading()
        if loading and time.monotonic() < attempt.deadline:
            return self._later(STEP_SEC, self._prove, attempt)
        if loading or _address(attempt.new) != attempt.root + PROOF_PATH:
            return self._end(attempt, "the fresh view loaded nothing from the server")
        if self._busy():
            return self._later(WAIT_SEC, self._prove, attempt)
        attempt.observe_old()
        attempt.hidden = True
        _hold_input(attempt.browser, attempt.old, True)
        self._later(SETTLE_SEC, self._handoff, attempt)

    def _handoff(self, attempt: _Attempt) -> None:
        """Nothing more reaches the old page: its answer now is its last word on what its editors hold."""
        if attempt.discard:
            return self._stage(attempt)
        asking = attempt.waiting = object()

        def answered(result: Any, error: Any) -> None:
            try:
                if attempt is self._attempt and attempt.waiting is asking:
                    self._decide(attempt, _outcome(error), str(result or "") if error is None else None)
            except BaseException:  # a Python error leaving a WebKit callback ends the process
                log.warning("The main page's answer was not taken.", exc_info=True)
                self._end(attempt, "the page's answer was not taken")

        attempt.old.evaluateJavaScript_completionHandler_(_UNSAVED, answered)
        self._later(ANSWER_SEC, lambda late: late.waiting is asking and self._decide(late, "silent", None), attempt)

    def _decide(self, attempt: _Attempt, script: str, answer: Optional[str]) -> None:
        """``answer`` (None: none came) is final. An editor holding an unsaved change it can save where it is has its view and
        input back, and its owner is asked; any other answer stages the record, and a page that did not answer, or whose
        change cannot be saved there, has its successor say once that something may not have come."""
        attempt.waiting, attempt.script = None, script
        if not self._alive(attempt, attempt.old):
            return self._end(attempt, "the generation it was made for ended", final=False)
        unsaved, words = _read_answer(answer)
        if unsaved and attempt.port == _port_of(attempt.browser.url):
            self._end(attempt, "", final=False)
            return self._ask_owner(attempt.browser, attempt.old, words)
        attempt.left = attempt.left or answer is None or unsaved
        self._stage(attempt)

    def _stage(self, attempt: _Attempt) -> None:
        """The newest record goes to this one view, in its own document of this origin, as an argument of a fixed function."""
        if not self._alive(attempt, attempt.old):
            return self._end(attempt, "the generation it was made for ended", final=False)
        import WebKit

        attempt.tab, attempt.stagings = self._tab, attempt.stagings + 1
        waiting = attempt.waiting = object()

        def staged(taken: Any, error: Any) -> None:
            if attempt is not self._attempt or attempt.waiting is not waiting:
                return
            attempt.waiting = None
            try:
                if error is not None:
                    self._end(attempt, "the fresh view ran no script")
                elif taken:
                    self._place(attempt)
                elif attempt.left and not attempt.bare and not self._carried:  # a page nobody can go on working in
                    attempt.bare = True
                    self._stage(attempt)
                else:
                    self._end(attempt, "the fresh view's own storage did not take what the page before holds")
            except BaseException:  # a Python error leaving a WebKit callback ends the process
                log.warning("The main window's fresh web view was not placed.", exc_info=True)
                self._end(attempt, "the fresh view was not placed")

        attempt.new.callAsyncJavaScript_arguments_inFrame_inContentWorld_completionHandler_(
            _STAGE, self._handover(attempt), None, WebKit.WKContentWorld.defaultClientWorld(), staged)
        self._later(SCRIPT_SEC, lambda late: late.waiting is waiting and self._end(
            late, "the fresh view answered no script in time"), attempt)

    def _place(self, attempt: _Attempt) -> None:
        """One turn: the generation is asked once more, its root starts to load, the BrowserView names the fresh view. A
        record heard after the staged one is staged first: no older one opens there."""
        if not self._alive(attempt, attempt.old):
            return self._end(attempt, "the generation it was made for ended", final=False)
        if self._busy():
            return self._later(WAIT_SEC, self._place, attempt)
        if self._tab is not attempt.tab:
            return self._stage(attempt) if attempt.stagings < STAGINGS else self._end(attempt, "the page before kept changing")
        old, new = attempt.old, attempt.new
        new.setUIDelegate_(old.UIDelegate())
        new.setNavigationDelegate_(old.navigationDelegate())
        new.loadRequest_(_request(attempt.root))
        if not new.isLoading():
            return self._end(attempt, "the fresh view took no navigation")
        attempt.placed, attempt.deadline = True, time.monotonic() + LOAD_SEC
        self._name(attempt.browser, new, attempt.root)
        self._later(STEP_SEC, self._watch, attempt)

    def _name(self, browser: Any, view: Any, url: Any) -> None:
        """The window names ``view``, whose document is heard at the origin of ``url``; the parts that hold its view follow."""
        browser.webview, browser.url = view, url
        for adopt in self._adopt:
            try:
                adopt(view, f"http://127.0.0.1:{_port_of(url)}")
            except Exception:
                log.warning("A part of the window did not follow its web view.", exc_info=True)

    def _watch(self, attempt: _Attempt) -> None:
        """Taken once pywebview's first finished navigation put the fresh view into this window holding this generation's
        root, in a turn before the deadline where that generation still answers; never later, never for another view,
        document or generation. That a frame was drawn is not claimed."""
        if self._browser() is not attempt.browser or attempt.browser.webview is None:
            self._attempt = None  # the window closed: pywebview retired the view it named, this one the view it hid
            _retire(attempt.old)
            return
        if not self._alive(attempt, attempt.new):
            return self._end(attempt, "the generation it was made for ended", final=False)
        if time.monotonic() >= attempt.deadline:
            return self._end(attempt, "the fresh view's document did not show in time")
        if attempt.new.window() != attempt.browser.window:
            if attempt.new.isLoading():
                return self._later(WAIT_SEC, self._watch, attempt)
            return self._end(attempt, "the fresh view's document did not show")
        at = urlsplit(_address(attempt.new))
        if at.netloc != f"127.0.0.1:{attempt.port}" or at.path not in ("", "/"):
            return self._end(attempt, "the fresh view holds another document")
        self._attempt, self._paid, self._carried = None, attempt.owed, False
        self._window.real_url = attempt.root  # with browser.url, as pywebview's own load_url keeps them
        log.info("Main window: a fresh web view holds the root document on port %d after %s. The replaced view: document "
                 "%s, %s, page %s.", attempt.port, self._cause, attempt.document,
                 "loading" if attempt.loading else "not loading", attempt.script)
        _retire(attempt.old)
        if self._owed != self._paid:
            self._turn(self._ticket)

    def _end(self, attempt: _Attempt, missing: str, final: bool = True) -> None:
        """No fresh document showed: the window keeps, or gets back, its view and input, into the window again if pywebview
        had put the fresh one there. ``missing`` says which result did not come ("": its page holds an unsaved change).
        The fresh view stays owed; a carried tab waits for the next generation when this one ended (not ``final``),
        otherwise the window's own page says it."""
        if attempt is not self._attempt:
            return
        self._attempt = None
        kept = False
        try:
            browser, old = attempt.browser, attempt.old
            if self._browser() is browser and browser.webview is not None:
                kept = True
                if attempt.placed:
                    self._tab = attempt.tab
                    self._name(browser, old, attempt.old_url)
                    if old.window() is None:
                        browser.window.setContentView_(old)
                if attempt.hidden:
                    _hold_input(browser, old, False)
        except Exception:
            log.warning("The main window's own web view could not be given back whole.", exc_info=True)
        _retire(attempt.new)
        if missing:
            log.warning("Main window: no fresh web view after %s (%s); the window has the view it had, and the next answering "
                        "generation is asked again.", self._cause, missing)
        if final and kept and self._carried:
            self._drop_carried(attempt.old)
        if attempt.placed and attempt.ticket != self._ticket:
            self._turn(self._ticket)
