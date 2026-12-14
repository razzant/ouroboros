"""The parts of the macOS presenter (``launcher_peer_mac``) and of its native script that need no window.

The origin fence WebKit compiles is checked here with WebKit's own reading of a content rule list: ordered rules, the
last matching ``block`` or ``ignore-previous-rules`` deciding, ``url-filter`` case-insensitive and limited to the
subset WebKit's parser accepts. Everything AppKit and WebKit do with a real window is the native script's
(``scripts/peer_window_mac.py``), run on an isolated macOS runner, never here.
"""
from __future__ import annotations

import json
import pathlib
import re
import sys
import types
from unittest.mock import Mock

import pytest

from ouroboros import launcher_peer_mac as mac
from ouroboros.launcher_peer import GuestDeparture, build_visit
from scripts import peer_window_mac as runner


def allowed(rules, url, resource="raw"):
    blocked = False
    for rule in rules:
        types = rule["trigger"].get("resource-type")
        if types is not None and resource not in types:
            continue
        if re.search(rule["trigger"]["url-filter"], url, re.IGNORECASE):
            blocked = rule["action"]["type"] == "block"
    return not blocked


@pytest.mark.parametrize("url, resource, ok", [
    ("https://peer.example/", "document", True),
    ("https://PEER.example/static/app.js?v=1", "script", True),
    ("https://peer.example:443/api/state", "raw", True),
    ("https://peer.example", "document", True),
    ("wss://peer.example/ws", "websocket", True),
    ("blob:https://peer.example/1b2c", "media", True),
    ("about:blank", "document", True),
    ("data:image/png;base64,AAAA", "image", True),
    ("data:text/html,<p>x</p>", "document", False),
    ("http://peer.example/", "document", False),
    ("ws://peer.example/ws", "websocket", False),
    ("https://peer.example.evil.com/", "document", False),
    ("https://peer.example:8443/", "raw", False),
    ("https://evil.example/?u=https://peer.example/", "raw", False),
    ("http://127.0.0.1:8765/api/state", "raw", False),
    ("blob:https://evil.example/1b2c", "media", False),
    ("file:///etc/hosts", "document", False),
])
def test_the_guest_reaches_only_its_origin(url, resource, ok):
    assert allowed(mac.origin_rules("https://peer.example"), url, resource) is ok


def test_a_loopback_and_an_ipv6_origin_are_fenced_alike():
    rules = mac.origin_rules("http://127.0.0.1:9000")
    assert allowed(rules, "http://127.0.0.1:9000/") and allowed(rules, "ws://127.0.0.1:9000/ws")
    assert not allowed(rules, "http://127.0.0.1:90001/") and not allowed(rules, "http://127.0.0.1:8765/")
    assert not allowed(rules, "http://127.0.0.10:9000/")
    rules = mac.origin_rules("https://[::1]:9443")
    assert allowed(rules, "https://[::1]:9443/") and not allowed(rules, "https://[::2]:9443/")


def test_the_rules_are_what_webkit_compiles():
    for origin in ("https://peer.example", "http://127.0.0.1:9000", "https://[::1]:9443"):
        rules = mac.origin_rules(origin)
        json.dumps(rules)
        assert rules[0] == {"trigger": {"url-filter": ".*"}, "action": {"type": "block"}}
        for rule in rules:
            pattern = rule["trigger"]["url-filter"]
            assert "|" not in pattern and "(?" not in pattern and "{" not in pattern, pattern
            assert pattern.count("^") <= 1 and (not pattern.count("^") or pattern.startswith("^")), pattern
    with pytest.raises(ValueError):
        mac.origin_rules("https://peer.example/app")


@pytest.mark.parametrize("visit", [
    None, {}, {"origin": "https://peer.example", "key": "0" * 64, "url": "https://evil.example/"},
    {"origin": "https://peer.example", "key": "nope", "url": "https://peer.example/"},
    {"origin": "peer", "key": "0" * 64, "url": "peer/x"},
])
def test_a_malformed_visit_never_reaches_the_window(visit):
    answer = mac.present(object(), visit, lambda: None, lambda: None)
    assert answer["ok"] is False and answer["error"]


def test_off_macos_the_presenter_says_so(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    visit = build_visit(own_install_id="a" * 32, link_id="link_0123abcd", peer_install_id="f" * 32,
                        origin="https://peer.example", label="Studio", data_dir="/data")
    assert mac.present(object(), visit, lambda: None, lambda: None) == {
        "ok": False, "error": "This presenter runs on macOS."}
    mac.leave(object())  # no host for that window: nothing to leave


def test_the_home_face_only_dismisses_its_current_presentation(monkeypatch):
    pending, returned = [], []
    monkeypatch.setitem(sys.modules, "PyObjCTools", types.SimpleNamespace(
        AppHelper=types.SimpleNamespace(callAfter=pending.append)))
    host = mac._Host(None)
    host._shown = True
    host._on_home = lambda: None
    host.home = lambda: returned.append("home")
    visit = build_visit(own_install_id="a" * 32, link_id="link_0123abcd", peer_install_id="f" * 32,
                        origin="https://peer.example", label="Studio", data_dir="/data")
    view = object()
    host._guest = types.SimpleNamespace(view=view, ready=True, visit=visit, problem="")
    for main, method, expected in ((False, "GET", mac._ALLOW), (True, "POST", mac._CANCEL),
                                   (True, "GET", mac._CANCEL)):
        request = types.SimpleNamespace(URL=lambda: types.SimpleNamespace(absoluteString=lambda: visit["home_url"]),
                                        HTTPMethod=lambda: method)
        action = types.SimpleNamespace(request=lambda: request, targetFrame=lambda: types.SimpleNamespace(
            isMainFrame=lambda: main), navigationType=lambda: 5)  # WKNavigationTypeOther (script)
        assert host._navigation(view, action) == expected
    assert len(pending) == 1 and not returned
    pending[0]()
    assert returned == ["home"]
    host._on_home = lambda: None  # already presenting a later visit
    pending[0]()
    assert returned == ["home"]


def test_only_the_popup_delegate_or_an_explicit_native_press_hands_off_a_link():
    host = mac._Host(None)
    host._shown = True
    view, opened = object(), []
    visit = dict(origin="https://peer.example", open_external=opened.append)
    host._guest = types.SimpleNamespace(view=view, ready=True, visit=visit, problem="")
    foreign, local = "https://foreign.example/read", "https://peer.example/report"

    def action(uri, *, popup, nav_type=5, method="GET"):
        request = types.SimpleNamespace(URL=lambda: types.SimpleNamespace(absoluteString=lambda: uri),
                                        HTTPMethod=lambda: method)
        return types.SimpleNamespace(request=lambda: request, navigationType=lambda: nav_type,
                                     targetFrame=lambda: None if popup else types.SimpleNamespace(isMainFrame=lambda: True))

    # WebKit's pre-filtered creation callback is the authority for script window.open, not Other on its own.
    popup = action(local, popup=True)
    assert host._navigation(view, popup) == mac._ALLOW and not opened
    host._popup(view, popup)
    host._popup(view, action(visit["origin"] + "/?_ouro_home=1", popup=True))
    host._popup(view, action(foreign, popup=True, method="POST"))
    host._popup(view, action(foreign, popup=False))
    assert opened == [local] and not host._browser_offer

    assert host._navigation(view, action(foreign, popup=False)) == mac._CANCEL
    assert not host._browser_offer
    assert host._navigation(view, action(foreign, popup=False, nav_type=mac._LINK_ACTIVATED)) == mac._CANCEL
    assert opened == [local] and host._browser_offer == foreign
    host.open_in_browser()
    host.open_in_browser()
    assert opened == [local, foreign] and not host._browser_offer


def test_the_unbridged_files_blob_uses_webkits_explicit_download_policy():
    host = mac._Host(None)
    host._shown = True
    view, origin = object(), "https://peer.example"
    host._guest = types.SimpleNamespace(view=view, ready=True, visit={"origin": origin}, problem="")
    request = types.SimpleNamespace(URL=lambda: types.SimpleNamespace(absoluteString=lambda: f"blob:{origin}/file"),
                                    HTTPMethod=lambda: "GET")
    action = types.SimpleNamespace(request=lambda: request, navigationType=lambda: 5,
                                  targetFrame=lambda: types.SimpleNamespace(isMainFrame=lambda: True),
                                  shouldPerformDownload=lambda: True)
    # Files fetches a Blob, then clicks an <a download> from script after the fetch.
    assert host._navigation(view, action) == mac._DOWNLOAD
    action.shouldPerformDownload = lambda: False
    assert host._navigation(view, action) == mac._CANCEL


def test_home_between_start_and_commit_keeps_signin_navigation_but_not_a_visible_document(monkeypatch):
    monkeypatch.setitem(sys.modules, "WebKit", types.SimpleNamespace())
    local, window, view, delegate = Mock(), Mock(), Mock(), Mock()
    host = mac._Host(types.SimpleNamespace(window=window, webview=local))
    visit = build_visit(own_install_id="a" * 32, link_id="link_0123abcd", peer_install_id="f" * 32,
                        origin="https://peer.example", label="Studio", data_dir="/data")
    visit["departure"] = departure = GuestDeparture()
    guest = host._guest = mac._Guest(visit, view, delegate, True)
    guest.ready = guest.committed = guest.presented = host._shown = True
    host._on_home, host._on_panic = Mock(), Mock()
    home = host._on_home
    host._evaluate_guest, host._refresh = Mock(), Mock()
    navigation = object()
    host._started(view, navigation)
    host.home()
    home.assert_called_once_with()
    assert departure.safe is None and host._guest is guest
    host._evaluate_guest.assert_called_once_with(guest, mac.visibility_script(away=True), None)
    view.stopLoading.assert_not_called()

    answer = types.SimpleNamespace(URL=lambda: types.SimpleNamespace(absoluteString=lambda: visit["url"]))
    response = types.SimpleNamespace(response=lambda: answer, isForMainFrame=lambda: True, canShowMIMEType=lambda: True)
    assert host._response(view, response) == mac._ALLOW
    stale = object()
    host._committed(view, stale)
    host._finished(view, stale)
    host._failed(view, stale, _Error(-1009))
    assert guest.navigation is navigation and host._evaluate_guest.call_count == 1
    host._committed(view, navigation)
    host._finished(view, navigation)
    assert host._evaluate_guest.call_args.args[1] == mac.SCOPE_SCRIPT
    host._evaluate_guest.call_args.args[2](visit["scope"])
    assert not host._shown and guest.committed and not guest.loading and departure.safe is None
    assert host._evaluate_guest.call_count == 2

    host._mount, host._build = Mock(), Mock()
    host.show(dict(visit, zoom=1.5), Mock(), Mock())
    view.setPageZoom_.assert_called_once_with(1.5)
    host._evaluate_guest.assert_called_with(guest, mac.visibility_script(away=False, main=True))
    view.loadRequest_.assert_not_called()


def test_hidden_terminated_guest_cannot_be_reused_and_active_retry_loads_the_marked_entry(opening_timers):
    host, view, delegate = mac._Host(None), Mock(), Mock()
    visit = dict(key="key", url="https://peer.example/?_ouro_visit=link_0123abcd&_ouro_guest=1",
                 departure=GuestDeparture(safe=None))
    guest = host._guest = mac._Guest(visit, view, delegate, True)
    guest.ready = guest.committed = True
    host._stopped(view)
    assert host._guest is None and visit["departure"].safe is True and delegate.host is None
    view.removeFromSuperview.assert_called_once_with()

    view = Mock()
    guest = host._guest = mac._Guest(visit, view, delegate, True)
    guest.ready = guest.committed = host._shown = True
    host._refresh = Mock()
    host._stopped(view)
    host.retry()
    view.loadRequest_.assert_called_once_with(visit["url"])
    view.setHidden_.assert_called_once_with(True)
    view.reload.assert_not_called()
    assert not guest.committed and guest.loading


class _Error:
    def __init__(self, code, domain="NSURLErrorDomain"):
        self._code, self._domain = code, domain

    def code(self):
        return self._code

    def domain(self):
        return self._domain


@pytest.fixture
def opening_timers(monkeypatch):
    timers = []

    def schedule(interval, repeats, callback):
        assert interval == mac._OPEN_SECONDS and not repeats
        timer = types.SimpleNamespace(invalidate=Mock())
        timer.fire = lambda: callback(timer)
        timers.append(timer)
        return timer

    monkeypatch.setitem(sys.modules, "Foundation", types.SimpleNamespace(
        NSURLRequest=types.SimpleNamespace(requestWithURL_=lambda url: url),
        NSURL=types.SimpleNamespace(URLWithString_=lambda url: url),
        NSTimer=types.SimpleNamespace(scheduledTimerWithTimeInterval_repeats_block_=schedule)))
    return timers


@pytest.fixture
def navigation_host(monkeypatch, opening_timers):
    monkeypatch.setitem(sys.modules, "WebKit", types.SimpleNamespace())
    host = mac._Host(types.SimpleNamespace(window=Mock(), webview=Mock()))
    visit = build_visit(own_install_id="a" * 32, link_id="link_0123abcd", peer_install_id="f" * 32,
                        origin="https://peer.example", label="Studio", data_dir="/data")
    visit["departure"] = GuestDeparture()
    host._guest = mac._Guest(visit, Mock(), Mock(), True)
    host._guest.ready = host._shown = True
    host._on_home, host._on_panic = Mock(), Mock()
    host._evaluate_guest, host._refresh = Mock(), Mock()
    return host


@pytest.mark.parametrize("outcome", ["network failure", "wrong scope", "unreadable scope", "cancelled"])
def test_a_hidden_navigation_without_a_usable_document_releases_the_visit(navigation_host, outcome):
    host = navigation_host
    guest, navigation = host._guest, object()
    guest.presented = guest.committed = True  # a usable old document was shown before starting a new load
    host._started(guest.view, navigation)
    host.home()
    assert guest.visit["departure"].safe is None and host._guest is guest

    host._committed(guest.view, navigation)
    if outcome in {"wrong scope", "unreadable scope"}:
        host._finished(guest.view, navigation)
        scope_reply = host._evaluate_guest.call_args.args[2]
        scope_reply("00000000deadbeef" if outcome == "wrong scope" else None)
    else:
        host._failed(guest.view, navigation, _Error(-999 if outcome == "cancelled" else -1009))

    assert host._guest is None and guest.visit["departure"].safe is True
    guest.view.removeFromSuperview.assert_called_once_with()
    host._build, host._mount, host._fence = Mock(), Mock(), Mock()
    host._new_guest = Mock(side_effect=lambda visit: mac._Guest(visit, Mock(), Mock(), True))
    host.show(dict(guest.visit), Mock(), Mock())
    assert host._guest is not guest and not host._guest.problem
    host._fence.assert_called_once_with(host._guest)


@pytest.mark.parametrize("error", [_Error(-999), _Error(102, "WebKitErrorDomain")], ids=["cancelled", "download"])
@pytest.mark.parametrize("phase", ["initial", "prior document", "checking new document"])
def test_a_cancelled_mac_navigation_keeps_only_a_verified_document(navigation_host, error, phase):
    host = navigation_host
    guest, navigation = host._guest, object()
    guest.committed = phase != "initial"
    host._started(guest.view, navigation)
    if phase == "checking new document":
        host._committed(guest.view, navigation)
        host._finished(guest.view, navigation)
        scope_reply = host._evaluate_guest.call_args.args[2]
    host._failed(guest.view, navigation, error)
    if phase == "checking new document":
        scope_reply(guest.visit["scope"])  # a cancelled document cannot become ready from a late reply
    host._finished(guest.view, navigation)  # nor from a trailing completion
    assert not guest.loading
    if phase == "prior document":
        assert guest.committed and not guest.problem
        host._evaluate_guest.assert_called_once_with(guest, mac.visibility_script(away=False))
        guest.view.stopLoading.assert_not_called()
    else:
        assert not guest.committed and guest.problem == mac.OPEN_FAILED and guest.retry
        host.home()
        assert host._guest is None and guest.visit["departure"].safe is True


@pytest.mark.parametrize("phase", ["fence", "provisional", "scope"])
def test_the_first_page_cannot_leave_the_native_strip_opening_forever(
        navigation_host, opening_timers, monkeypatch, phase):
    host = navigation_host
    guest = host._guest
    guest.ready = phase != "fence"
    if not guest.ready:
        compile_list = Mock()
        store = types.SimpleNamespace(compileContentRuleListForIdentifier_encodedContentRuleList_completionHandler_=
                                      compile_list)
        monkeypatch.setitem(sys.modules, "WebKit", types.SimpleNamespace(
            WKContentRuleListStore=types.SimpleNamespace(defaultStore=lambda: store)))
    home, panic = host._on_home, host._on_panic
    host.retry()
    timer, = opening_timers
    if phase == "scope":
        host._committed(guest.view, guest.navigation)
        host._finished(guest.view, guest.navigation)
        late_scope = host._evaluate_guest.call_args.args[2]

    timer.fire()  # neither a successful document nor a usable terminal callback arrived
    timer.invalidate.assert_called_once_with()
    assert guest.problem == mac.OPEN_FAILED and guest.retry and not guest.loading and not guest.committed
    if phase == "fence":
        compile_list.call_args.args[2](object(), None)
        guest.view.loadRequest_.assert_not_called()
        assert not guest.ready
    elif phase == "scope":
        late_scope(guest.visit["scope"])
        assert not guest.committed and not guest.presented
    host.panic()
    panic.assert_called_once_with()
    host.home()
    home.assert_called_once_with()
    assert host._guest is None and guest.visit["departure"].safe is True


def test_home_before_the_first_page_leaves_no_replacement_hold(navigation_host, opening_timers):
    host = navigation_host
    guest = host._guest
    host.retry()
    current = guest.navigation
    home = host._on_home
    host.home()
    home.assert_called_once_with()
    opening_timers[0].invalidate.assert_called_once_with()
    assert guest.visit["departure"].safe is True and host._guest is None
    host._evaluate_guest.assert_not_called()

    # The old view's network failure and queued deadline cannot affect another visit.
    other = host._guest = mac._Guest(dict(guest.visit, departure=GuestDeparture()), Mock(), Mock(), True)
    host._shown = other.ready = True
    host.retry()
    opening_timers[0].fire()
    host._failed(guest.view, current, _Error(-1004))
    assert other.loading and not other.problem and other.open_timer is opening_timers[1]


def test_the_checked_signin_form_retires_the_deadline_before_a_slow_signed_in_get(navigation_host, opening_timers):
    host = navigation_host
    guest = host._guest
    host.retry()
    first = guest.navigation
    host._committed(guest.view, first)
    host._finished(guest.view, first)
    host._evaluate_guest.call_args.args[2](guest.visit["scope"])
    timer, = opening_timers
    timer.invalidate.assert_called_once_with()
    assert guest.presented and guest.committed and guest.open_timer is None

    later = object()
    host._started(guest.view, later)
    host.home()
    host._failed(guest.view, first, _Error(-1004))
    timer.fire()
    assert host._guest is guest and guest.loading and not guest.problem and guest.visit["departure"].safe is None
    host._committed(guest.view, later)
    host._finished(guest.view, later)
    host._evaluate_guest.call_args.args[2](guest.visit["scope"])
    assert guest.committed and not guest.loading and guest.open_timer is None


def test_webkit_refusing_to_start_a_request_does_not_wait_for_the_deadline(navigation_host, opening_timers):
    host = navigation_host
    guest = host._guest
    guest.view.loadRequest_.return_value = None
    host.retry()
    opening_timers[0].invalidate.assert_called_once_with()
    assert guest.problem == mac.OPEN_FAILED and guest.retry and not guest.loading


def _save_panels(monkeypatch, chosen, *, disk=None):
    """Stand-in Save panels that answer CHOSEN when the owner presses Save; AppKit's own run on the native script."""
    panels = []

    class Panel:
        def __init__(self):
            self.answer = None
            panels.append(self)

        def setNameFieldStringValue_(self, _name):
            pass

        def setDirectoryURL_(self, _url):
            pass

        def beginWithCompletionHandler_(self, answer):
            self.answer = answer

        def cancel_(self, _sender):
            self.answer(0)  # AppKit may call the completion synchronously while dismissing the panel

        def URL(self):
            return types.SimpleNamespace(isFileURL=lambda: True, path=lambda: str(chosen() if callable(chosen) else chosen))

    monkeypatch.setitem(sys.modules, "AppKit", types.SimpleNamespace(
        NSSavePanel=types.SimpleNamespace(savePanel=Panel), NSModalResponseOK=1))
    monkeypatch.setitem(sys.modules, "Foundation", types.SimpleNamespace(
        NSFileManager=types.SimpleNamespace(defaultManager=lambda: types.SimpleNamespace(
            URLsForDirectory_inDomains_=lambda *_: [])),
        NSDownloadsDirectory=15, NSUserDomainMask=1,
        NSURL=types.SimpleNamespace(fileURLWithPath_isDirectory_=lambda path, _directory: path)))
    monkeypatch.setitem(sys.modules, "PyObjCTools", types.SimpleNamespace(AppHelper=types.SimpleNamespace(
        callAfter=lambda callback, result: callback(result) if disk is None else disk.ui.append((callback, result)))))

    def thread(*, target, name, daemon):
        assert daemon  # the application can exit even with a stalled mount
        return types.SimpleNamespace(start=target if disk is None else lambda: disk.work.append(target))

    monkeypatch.setattr(mac, "threading", types.SimpleNamespace(Thread=thread))
    host, said = mac._Host(None), []
    host._shown = True
    monkeypatch.setattr(host, "_say", said.append)
    return panels, host, said


NOT_SAVED = "The file was not saved; anything already at that place is unchanged."


def test_a_download_takes_the_chosen_place_only_once_it_is_whole(tmp_path, monkeypatch):
    target = tmp_path / "notes.txt"
    chosen = [target]
    panels, host, said = _save_panels(monkeypatch, lambda: chosen[0])
    given = []
    host._save("first", "notes.txt", given.append)
    panels[0].answer(1)
    hidden = pathlib.Path(given[0])
    assert hidden.parent == tmp_path.resolve() and hidden.name.startswith(".notes.txt.") and hidden.suffix == ".download"
    hidden.write_text("half", encoding="utf-8")
    target.write_text("kept", encoding="utf-8")  # arrived independently after the first Save
    host._saved("first", _Error(-1009))  # the connection went away midway
    assert target.read_text(encoding="utf-8") == "kept" and not hidden.exists() and said == [NOT_SAVED]

    host._save("second", "notes.txt", given.append)
    panels[1].answer(1)
    assert given[1] is None and said[-1] == mac._SAVE_COLLISION
    chosen[0] = renamed = tmp_path / "notes-new.txt"
    host._save("third", "notes.txt", given.append)
    panels[2].answer(1)
    pathlib.Path(given[2]).write_text("whole", encoding="utf-8")
    assert not renamed.exists()
    host._saved("third", None)
    assert target.read_text(encoding="utf-8") == "kept" and renamed.read_text(encoding="utf-8") == "whole"
    assert {p.name for p in tmp_path.iterdir()} == {target.name, renamed.name}
    assert said[-1] == "Saved notes-new.txt." and not host._transfers


def test_a_second_save_cannot_reserve_the_same_name_and_a_late_file_is_never_replaced(tmp_path, monkeypatch):
    target = tmp_path / "notes.txt"
    panels, host, said = _save_panels(monkeypatch, target)
    given = []
    host._save("first", target.name, given.append)
    panels[0].answer(1)
    host._save("second", target.name, given.append)
    panels[1].answer(1)
    assert given[1] is None and set(host._transfers) == {"first"} and not target.exists()
    assert said[-1] == mac._SAVE_COLLISION
    pathlib.Path(given[0]).write_text("whole", encoding="utf-8")
    target.write_text("new file", encoding="utf-8")
    host._saved("first", None)
    assert target.read_text(encoding="utf-8") == "new file" and not pathlib.Path(given[0]).exists()
    assert said == [mac._SAVE_COLLISION, mac._SAVE_COLLISION] and not host._transfers


def test_no_overwriting_rename_if_volume_cannot_publish_exclusively(tmp_path, monkeypatch):
    target = tmp_path / "notes.txt"
    panels, host, said = _save_panels(monkeypatch, target)
    monkeypatch.setattr(mac, "publish_exclusive", lambda *_: "volume does not support publication")
    given = []
    host._save("file", target.name, given.append)
    panels[0].answer(1)
    pathlib.Path(given[0]).write_text("whole", encoding="utf-8")
    host._saved("file", None)
    assert not list(tmp_path.iterdir()) and said == [NOT_SAVED]


def test_a_download_that_ends_while_its_panel_is_open_writes_nothing(tmp_path, monkeypatch):
    panels, host, said = _save_panels(monkeypatch, tmp_path / "notes.txt")
    given = []
    host._save("failed", "notes.txt", given.append)
    host._saved("failed", _Error(-1009))
    panels[0].answer(1)  # a place chosen after the failure
    assert given == [None] and said == [NOT_SAVED]
    host._save("cancelled", "notes.txt", given.append)
    panels[1].answer(0)
    host._saved("cancelled", _Error(-999))  # WebKit's cancellation of a refused destination is not news
    assert given == [None, None] and said == [NOT_SAVED] and not host._transfers and not list(tmp_path.iterdir())


def test_home_cancels_a_waiting_save_once_without_disturbing_an_authorized_transfer(tmp_path, monkeypatch):
    target = tmp_path / "report.txt"
    panels, host, _said = _save_panels(monkeypatch, target)
    actions = []
    host._shown, host._on_home = True, lambda: actions.append("Home")
    host._browser = types.SimpleNamespace(window=types.SimpleNamespace(makeFirstResponder_=lambda *_: None),
                                          webview=types.SimpleNamespace(setHidden_=lambda hidden: actions.append(hidden)))
    host._save("authorized", target.name, lambda value: actions.append(value))
    panels[0].answer(1)
    hidden, destination = host._transfers["authorized"].paths
    assert hidden != target and destination == target.resolve()
    host._save("pending", target.name, lambda value: actions.append(value))
    host.home()
    panels[1].answer(1)  # late positive completion after the window has already returned
    assert actions == [str(hidden), False, "Home", None]
    assert set(host._transfers) == {"authorized"}
    hidden.write_text("complete", encoding="utf-8")
    host._saved("authorized", None)
    assert target.read_text(encoding="utf-8") == "complete"


class _DiskSteps:
    """Drive the worker and AppKit queues separately; no timing assumptions or native imports."""

    def __init__(self):
        self.work, self.ui = [], []

    def receive(self):
        callback, result = self.ui.pop(0)
        callback(result)


def test_a_stalled_destination_and_publish_never_delay_panic_or_home(tmp_path, monkeypatch):
    disk, events = _DiskSteps(), []
    target = tmp_path / "notes.txt"
    panels, host, said = _save_panels(monkeypatch, target, disk=disk)
    host._on_home, host._on_panic = lambda: events.append("Home"), lambda: events.append("Panic")
    host._browser = types.SimpleNamespace(window=types.SimpleNamespace(makeFirstResponder_=lambda *_: None),
                                          webview=types.SimpleNamespace(setHidden_=lambda *_: None))
    given = []
    host._save("file", target.name, given.append)
    panels[0].answer(1)
    assert not given and len(disk.work) == 1 and not disk.ui
    host.panic()
    host.home()
    assert events == ["Panic", "Home"] and not given
    disk.work.pop(0)()
    assert not given
    disk.receive()
    hidden = pathlib.Path(given[0])
    hidden.write_text("saved bytes", encoding="utf-8")
    host._saved("file", None)
    host._saved("file", None)  # duplicate terminal callback must not schedule another publisher
    assert len(disk.work) == 1 and hidden.exists() and not target.exists() and host._reserved
    disk.work.pop(0)()
    assert not hidden.exists() and not said
    disk.receive()
    assert given == [str(hidden)] and not said and not host._reserved
    assert target.read_text(encoding="utf-8") == "saved bytes"


def test_native_failure_during_path_resolution_answers_once_and_never_reserves_the_name(tmp_path, monkeypatch):
    disk = _DiskSteps()
    target = tmp_path / "notes.txt"
    panels, host, said = _save_panels(monkeypatch, target, disk=disk)
    given = []
    host._save("file", target.name, given.append)
    panels[0].answer(1)
    host._saved("file", _Error(-1009))
    assert given == [None] and said == [NOT_SAVED] and not host._transfers
    disk.work.pop(0)()
    disk.receive()
    assert given == [None] and not disk.work and not host._reserved and not list(tmp_path.iterdir())


def test_failed_file_worker_admission_answers_native_destination_once(tmp_path, monkeypatch):
    panels, host, said = _save_panels(monkeypatch, tmp_path / "notes.txt")

    def cannot_start():
        raise RuntimeError("thread unavailable")

    monkeypatch.setattr(mac.threading, "Thread", lambda **_: types.SimpleNamespace(start=cannot_start))
    given = []
    host._save("file", "notes.txt", given.append)
    panels[0].answer(1)
    host._saved("file", _Error(-999))
    panels[0].answer(1)
    assert given == [None] and said == [NOT_SAVED] and not host._reserved and not host._transfers


@pytest.mark.parametrize("error_code", [None, -999, -1009], ids=["complete", "cancelled", "failed"])
def test_refused_terminal_worker_frees_the_name_without_touching_disk_on_appkit(tmp_path, monkeypatch, error_code):
    target = tmp_path / "notes.txt"
    panels, host, said = _save_panels(monkeypatch, target)
    given = []
    host._save("first", target.name, given.append)
    panels[0].answer(1)
    staged = pathlib.Path(given[0])
    staged.write_text("bytes from WebKit", encoding="utf-8")
    assert host._reserved

    def cannot_start():
        raise RuntimeError("thread unavailable")

    with monkeypatch.context() as m:
        m.setattr(mac.threading, "Thread", lambda **_: types.SimpleNamespace(start=cannot_start))
        host._saved("first", None if error_code is None else _Error(error_code))
    assert not host._reserved and not host._transfers
    assert not target.exists() and staged.read_text(encoding="utf-8") == "bytes from WebKit"
    assert said == ([] if error_code == -999 else [NOT_SAVED])

    host._save("second", target.name, given.append)
    panels[1].answer(1)
    replacement = pathlib.Path(given[1])
    assert replacement != staged
    replacement.write_text("retry", encoding="utf-8")
    host._saved("second", None)
    assert target.read_text(encoding="utf-8") == "retry" and not host._reserved


@pytest.mark.parametrize("transition", ["new presentation", "wrong address"])
def test_old_publication_cannot_annotate_the_new_strip(tmp_path, monkeypatch, transition):
    disk = _DiskSteps()
    target = tmp_path / "notes.txt"
    panels, host, said = _save_panels(monkeypatch, target, disk=disk)
    given = []
    host._save("file", target.name, given.append)
    panels[0].answer(1)
    disk.work.pop(0)()
    disk.receive()
    pathlib.Path(given[0]).write_text("complete", encoding="utf-8")
    host._saved("file", None)
    disk.work.pop(0)()  # the previous result was queued before the presentation changed
    if transition == "wrong address":
        guest = mac._Guest({}, types.SimpleNamespace(stopLoading=lambda: None), None, False)
        host._problem(guest, mac.WRONG_INSTALLATION, retry=False)
        guest.problem = ""  # even a later recovery must not resurrect this completion
    else:
        visit = {"key": "new"}
        host._build = host._mount = host.retry = host._refresh = lambda *_: None
        host._new_guest = lambda _: types.SimpleNamespace(ready=False)
        host.show(visit, lambda: None, lambda: None)
    visible = list(said)
    disk.receive()
    assert said == visible and target.read_text(encoding="utf-8") == "complete"


def test_home_cancels_a_waiting_file_input_once(monkeypatch):
    events = []
    panel = types.SimpleNamespace(setCanChooseFiles_=lambda *_: None, setAllowsMultipleSelection_=lambda *_: None,
                                  beginWithCompletionHandler_=events.append, cancel_=lambda *_: events[0](0),
                                  URLs=lambda: ["selected file"])
    monkeypatch.setitem(sys.modules, "AppKit", types.SimpleNamespace(
        NSOpenPanel=types.SimpleNamespace(openPanel=lambda: panel), NSModalResponseOK=1))
    host = mac._Host(None)
    chosen = []
    host._choose(types.SimpleNamespace(allowsMultipleSelection=lambda: False), chosen.append)
    host._end_offers()
    events[0](1)
    assert chosen == [None]


def test_older_webkit_retains_each_guests_store_not_a_webview(monkeypatch):
    monkeypatch.setattr(mac, "_session_stores", {})
    stores = types.SimpleNamespace(nonPersistentDataStore=object)
    first, persistent = mac._website_data_store("a" * 64, stores, None)
    second, _ = mac._website_data_store("b" * 64, stores, None)
    assert persistent is False and first is not second
    assert mac._website_data_store("a" * 64, stores, None) == (first, False)


@pytest.mark.parametrize("system, environ, disposable, runs", [
    ("linux", {"CI": "true"}, True, False),
    ("darwin", {}, False, False),
    ("darwin", {"CI": "false", "GITHUB_ACTIONS": ""}, False, False),
    ("darwin", {"CI": "true"}, False, True),
    ("darwin", {"GITHUB_ACTIONS": "True"}, False, True),
    ("darwin", {}, True, True),
])
def test_the_native_script_opens_its_window_only_on_a_disposable_mac(system, environ, disposable, runs):
    assert (runner.runner_refusal(system, environ, disposable) == "") is runs


@pytest.mark.parametrize("argv, mode, rest", [
    (["--evidence-dir", "e"], "save", ["--evidence-dir", "e"]),
    (["--evidence-dir", "e", "--cancel-on-home"], "cancel-on-home", ["--evidence-dir", "e"]),
    (["--evidence-dir", "e", "--save-by-person"], "save-by-person", ["--evidence-dir", "e", "--timeout", "1200"]),
    (["--save-by-person", "--timeout", "900", "--evidence-dir", "e"], "save-by-person",
     ["--timeout", "900", "--evidence-dir", "e"]),
    (["--timeout=900", "--save-by-person"], "save-by-person", ["--timeout=900"]),
])
def test_alternative_download_modes_are_opt_in_and_keep_explicit_timeouts(argv, mode, rest):
    assert runner.download_arguments(argv) == (mode, rest)
    assert runner.PERSON_SECONDS >= 240 and runner.PERSON_TIMEOUT >= 840 + runner.PERSON_SECONDS


def test_cancellation_cannot_replace_a_requested_interactive_save():
    with pytest.raises(SystemExit, match="mutually exclusive"):
        runner.download_arguments(["--save-by-person", "--cancel-on-home"])


@pytest.mark.parametrize("altered", [
    {}, {"save_choice": "pending"}, {"save_choice": "accepted"}, {"save_destination_answers": []},
    {"save_destination_answers": ["path"]}, {"save_destination_answers": ["no_path", "no_path"]},
    {"save_panel_visible": True}, {"save_panel_key": True}, {"save_chooser_present": True},
    {"save_transfer_pending": True},
])
def test_cancellation_needs_no_destination_and_no_remaining_panel_or_transfer(altered):
    cancelled = dict(save_choice="not_accepted", save_destination_answers=["no_path"], save_panel_visible=False,
                     save_panel_key=False, save_chooser_present=False, save_transfer_pending=False)
    assert runner._cancelled_save(cancelled | altered) is (not altered)


def test_the_native_evidence_says_which_part_failed(tmp_path):
    def write(evidence, status, *, checks_ok, ok=False, finished=True, error=""):
        assert evidence.write(finished=finished, error=error) == status
        report = json.loads((evidence.out / "mac.json").read_text(encoding="utf-8"))
        assert report["checks_ok"] is checks_ok
        assert report["ok"] is ok
        assert report["finished"] is finished
        assert report["error"] == error
        return report

    incomplete = runner.Evidence(tmp_path / "inconclusive")
    incomplete.check("not shown on this runner", None, "no key window")
    write(incomplete, 1, checks_ok=False)
    incomplete.check("seen", True)
    incomplete.screenshot = {"ok": True}
    report = write(incomplete, 1, checks_ok=False)
    assert [row["ok"] for row in report["checks"]] == [None, True]
    assert report["checks"][0]["detail"] == "no key window"

    evidence = runner.Evidence(tmp_path / "out")
    assert write(evidence, 1, checks_ok=False)["checks"] == []
    evidence.check("seen", True)
    assert write(evidence, 3, checks_ok=True)["screenshot"]["ok"] is False

    evidence.screenshot = {"ok": True}
    assert write(evidence, 0, checks_ok=True, ok=True)["schema"] == runner.SCHEMA
    write(evidence, 1, checks_ok=False, finished=False)
    write(evidence, 1, checks_ok=False, finished=False, error="timed out during enter")
    evidence.check("broken", False)
    assert [row["ok"] for row in write(evidence, 1, checks_ok=False)["checks"]] == [True, False]
