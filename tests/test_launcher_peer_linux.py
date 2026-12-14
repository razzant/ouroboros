"""Exercise GTK signal decisions without importing GTK; the native witness is peer_window_linux.py."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ouroboros import launcher_peer_linux as adapter
from ouroboros.launcher_peer import GuestDeparture

ORIGIN = "https://velm.example"
HOME = ORIGIN + "/?_ouro_home=1"
PROJECT = ORIGIN + "/project"


def visit(**changes):
    return {"key": "a" * 64, "url": ORIGIN + "/?_ouro_visit=fixture-link&_ouro_guest=1", "origin": ORIGIN,
            "home_url": HOME, "scope": "0123456789abcdef", "storage_dir": "",
            "label": "Velm", "dark": True, "zoom": 1.25} | changes


class Request:
    def __init__(self, uri, method):
        self.uri, self.method = uri, method

    def get_uri(self):
        return self.uri

    def get_http_method(self):
        return self.method


class Decision:
    def __init__(self, uri, method="GET", *, gesture=False, main=False, supported=True, redirect=False, link=False,
                 response_uri=None):
        self.request, self.gesture, self.main, self.supported = Request(uri, method), gesture, main, supported
        self.response, self.redirect, self.link = Request(response_uri or uri, method), redirect, link
        self.ignore, self.download = Mock(), Mock()

    def get_request(self):
        return self.request

    def get_navigation_action(self):
        return self

    def get_response(self):
        return self.response

    def get_navigation_type(self):
        return "clicked" if self.link else "other"

    def is_user_gesture(self):
        return self.gesture

    def is_redirect(self):
        return self.redirect

    def is_main_frame_main_resource(self):
        return self.main

    def is_mime_type_supported(self):
        return self.supported


@pytest.fixture
def peer():
    peer = adapter._PeerWindow.__new__(adapter._PeerWindow)
    peer.visit = visit()
    peer.guest = Mock()
    peer.guest.get_uri.return_value = PROJECT
    peer.primary, peer.stack = Mock(), Mock()
    peer.saved_focus = Mock()
    peer.glib = Mock()
    peer.on_home, peer.on_panic = Mock(), Mock()
    peer._say = Mock()
    peer.chooser = None
    peer.reload, peer.ready = False, True
    peer.loading, peer.load_committed, peer.load_redirected, peer.reenter = False, True, False, False
    peer.committed_uri = PROJECT
    peer.load_number = 0
    peer.webkit = SimpleNamespace(
        PolicyDecisionType=SimpleNamespace(NAVIGATION_ACTION="nav", NEW_WINDOW_ACTION="new", RESPONSE="response"),
        PolicyError=SimpleNamespace(FRAME_LOAD_INTERRUPTED_BY_POLICY_CHANGE="interrupted"),
        NetworkError=SimpleNamespace(CANCELLED="cancelled"),
        policy_error_quark=lambda: "policy", network_error_quark=lambda: "network",
        NavigationType=SimpleNamespace(LINK_CLICKED="clicked"),
        LoadEvent=SimpleNamespace(STARTED="started", REDIRECTED="redirected", COMMITTED="committed", FINISHED="finished"),
    )
    return peer


@pytest.mark.parametrize("change", [
    {"origin": "https://other.example"}, {"url": "https://elsewhere.example/"},
    {"home_url": ORIGIN + "/other"}, {"storage_dir": "relative/dir"},
])
def test_inconsistent_visit_cannot_enter_gtk(change, tmp_path):
    window = SimpleNamespace()
    candidate = visit(**({"storage_dir": str(tmp_path)} | change))
    assert adapter.present(window, candidate, lambda: None, lambda: None)["ok"] is False


def test_profile_is_prepared_before_the_gtk_turn_is_queued(monkeypatch, tmp_path):
    class Window:
        pass

    path = tmp_path / "guest-only" / "profile"
    glib, gtk = Mock(), SimpleNamespace(ApplicationWindow=Window)
    glib.idle_add.side_effect = lambda *_: path.is_dir() or pytest.fail("unprepared profile entered GTK")
    monkeypatch.setattr(adapter, "_toolkit", lambda _: (glib, gtk, None, None))
    window = SimpleNamespace(native=Window())
    assert adapter.present(window, visit(storage_dir=str(path)), Mock(), Mock()) == {"ok": True}
    assert path.is_dir()
    glib.idle_add.assert_called_once()


@pytest.mark.parametrize("renderer_attached", [True, False])
def test_a_queued_visit_does_not_mount_over_the_local_renderer_fallback(monkeypatch, renderer_attached):
    primary, native = Mock(), Mock()
    window = SimpleNamespace(uid="primary", native=native)
    browser = SimpleNamespace(pywebview_window=window, webview=primary)
    window.gui = SimpleNamespace(BrowserView=SimpleNamespace(instances={window.uid: browser}))
    primary.get_toplevel.return_value = native if renderer_attached else object()
    # Crash recovery kept the old WebView in a detached container and gave the window a new fallback child.
    candidate, toolkit, home, panic, build = visit(), object(), Mock(), Mock(), Mock()
    monkeypatch.setattr(adapter, "_HOSTS", {})
    monkeypatch.setattr(adapter, "_PeerWindow", build)
    assert adapter._open(window, candidate, home, panic, toolkit) is False
    if renderer_attached:
        assert build.call_args.args[:3] == (native, native.get_child.return_value, toolkit)
        build.return_value.open.assert_called_once_with(candidate, home, panic)
        home.assert_not_called()
    else:
        home.assert_called_once_with(detached=True)
        native.get_child.assert_not_called()
        build.assert_not_called()


def test_top_level_provisional_home_is_independent_of_server_response(peer):
    callback = peer.on_home
    decision = Decision(HOME)
    assert peer._decide(peer.guest, decision, "nav") is False
    peer.glib.idle_add.assert_not_called()  # no inference from NavigationPolicyDecision's missing frame name
    peer.guest.get_uri.return_value = HOME
    peer.guest.stop_loading.side_effect = lambda: setattr(peer.guest.get_uri, "return_value", PROJECT)
    peer._load_changed(peer.guest, "started")  # main-document signal, without a response
    dispatch, *args = peer.glib.idle_add.call_args.args
    assert dispatch(*args) is False
    callback.assert_called_once_with()
    peer.stack.set_visible_child.assert_called_once_with(peer.primary)
    assert peer.saved_focus is None
    assert peer.reload is False
    dispatch(*args)  # stale idle event cannot return twice or call Panic
    callback.assert_called_once_with()
    assert peer.on_panic is None


def test_a_fast_home_response_never_replaces_the_guest_and_subframes_are_not_home(peer):
    iframe = Decision(HOME, main=False)
    assert peer._decide(peer.guest, iframe, "response") is False
    iframe.ignore.assert_not_called()
    main = Decision(HOME, main=True)
    assert peer._decide(peer.guest, main, "response") is True
    main.ignore.assert_called_once_with()
    peer.glib.idle_add.assert_not_called()  # LOAD_STARTED owns the once-only return


def test_main_home_response_can_complete_a_return_when_started_still_had_the_old_uri(peer):
    callback, guest = peer.on_home, peer.guest
    assert peer._decide(guest, Decision(HOME), "nav") is False
    peer._load_changed(guest, "started")  # WebKit still exposes PROJECT at this point.
    peer.glib.idle_add.assert_not_called()
    assert peer._decide(guest, Decision(HOME, main=True), "response") is True
    dispatch, *args = peer.glib.idle_add.call_args.args
    dispatch(*args)
    dispatch(*args)
    callback.assert_called_once_with()
    peer.stack.set_visible_child.assert_called_once_with(peer.primary)
    assert peer.guest is guest and peer.ready and not peer.loading
    assert peer.committed_uri == PROJECT


@pytest.mark.parametrize(("request_uri", "method", "main", "redirected"), [
    (HOME, "GET", False, False),
    (HOME, "POST", True, False),
    (PROJECT, "GET", True, False),
    ("https://other.example/?_ouro_home=1", "GET", True, False),
    (HOME, "GET", True, True),
])
def test_home_response_fallback_never_returns_for_a_subframe_blocked_request_or_redirect(
        peer, request_uri, method, main, redirected):
    peer._load_changed(peer.guest, "started")
    if redirected:
        peer._load_changed(peer.guest, "redirected")
    decision = Decision(request_uri, method, main=main, response_uri=HOME)
    assert peer._decide(peer.guest, decision, "response") is main
    assert decision.ignore.called is main
    peer.glib.idle_add.assert_not_called()


def test_queued_home_cannot_act_on_a_later_document(peer):
    callback, guest = peer.on_home, peer.guest
    peer._load_changed(guest, "started")
    assert peer._decide(guest, Decision(HOME, main=True), "response") is True
    dispatch, *args = peer.glib.idle_add.call_args.args
    peer._load_changed(guest, "started")
    dispatch(*args)
    callback.assert_not_called()
    assert peer.on_home is callback


def test_marker_does_not_dismiss_on_redirect_or_popup(peer):
    for decision, kind in ((Decision(HOME, redirect=True), "nav"), (Decision(HOME, gesture=True), "new")):
        assert peer._decide(peer.guest, decision, kind) is True
        decision.ignore.assert_called_once_with()
    peer.glib.idle_add.assert_not_called()


def test_notification_crossing_a_pending_home_load_preserves_return_and_panic_order(peer):
    calls = Mock()
    peer.on_home, peer.on_panic = calls.home, calls.panic
    peer.stack.set_visible_child = calls.show_primary
    peer.guest.stop_loading = calls.stop_guest
    peer.guest.get_uri.return_value = HOME
    peer._load_changed(peer.guest, "started")
    dispatch, *args = peer.glib.idle_add.call_args.args
    peer._panic()
    peer.leave()  # a notification wins before the pending guest Home callback runs
    peer._panic()
    dispatch(*args)
    assert [call[0] for call in calls.mock_calls] == ["panic", "show_primary", "home", "stop_guest"]


@pytest.mark.parametrize("uri, method", [(HOME, "POST"), ("https://foreign.example/path", "GET"), ("file:///etc/example", "GET")])
def test_guest_navigation_does_not_leave_the_selected_origin(peer, uri, method):
    decision = Decision(uri, method, gesture=True)
    assert peer._decide(peer.guest, decision, "nav") is True
    decision.ignore.assert_called_once_with()
    peer.glib.idle_add.assert_not_called()
    peer.guest.load_uri.assert_not_called()


def test_clicked_popups_go_to_the_browser_once_without_changing_the_warm_guest(peer, tmp_path):
    # Use the registered signal, not a direct call to an otherwise unwired handler.
    webkit = Mock()
    webkit.PolicyDecisionType, webkit.NavigationType = peer.webkit.PolicyDecisionType, peer.webkit.NavigationType
    peer.webkit, peer.page = webkit, Mock()
    peer.visit["storage_dir"] = str(tmp_path)
    peer._replace_guest()
    webkit.UserScript.new.assert_called_once_with(adapter.GUEST_DOCUMENT_START, webkit.UserContentInjectedFrames.TOP_FRAME,
                                                 webkit.UserScriptInjectionTime.START, None, None)
    peer.ready = True
    handlers = dict(call.args for call in peer.guest.connect.call_args_list)
    decide, create = handlers["decide-policy"], handlers["create"]
    opened = []
    peer.visit["open_external"] = opened.append
    untrusted = (Decision(PROJECT), Decision(HOME, gesture=True), Decision("file:///tmp/example", gesture=True),
                 Decision(PROJECT, "POST", gesture=True), Decision(PROJECT, gesture=True, redirect=True))
    for decision in untrusted:
        assert decide(peer.guest, decision, "new") is True
        decision.ignore.assert_called_once_with()
        assert create(peer.guest, decision) is None
    assert not opened

    # Link target=_blank: policy leads to create. A genuine window.open has type Other and can go to create directly.
    link = Decision("https://other.example/page", gesture=True, link=True)
    assert decide(peer.guest, link, "new") is False
    link.ignore.assert_not_called()
    assert not opened
    assert create(peer.guest, link) is None
    scripted = Decision(PROJECT, gesture=True)
    assert create(peer.guest, scripted) is None
    stale_view = object()
    assert create(stale_view, scripted) is None
    peer.on_home = None
    assert create(peer.guest, scripted) is None
    assert opened == ["https://other.example/page", PROJECT]
    peer.glib.idle_add.assert_not_called()
    peer.guest.load_uri.assert_not_called()


def test_an_early_home_does_not_keep_a_guest_without_a_finished_document(peer):
    guest = peer.guest
    peer.ready, peer.committed_uri = False, ""
    callback = peer.on_home
    peer.leave()
    callback.assert_called_once_with()
    assert peer.guest is None
    guest.destroy.assert_called_once_with()


def test_same_origin_document_finishes_while_away_but_stays_hidden(peer):
    peer.visit["departure"] = departure = GuestDeparture()
    guest = peer.guest
    peer._load_changed(guest, "started")
    callback = peer.on_home
    peer.leave()
    callback.assert_called_once_with()
    assert peer.guest is guest and departure.safe is None
    reply = Decision(PROJECT, main=True)
    assert peer._decide(guest, reply, "response") is False
    reply.ignore.assert_not_called()
    peer._load_changed(guest, "committed")
    peer._load_changed(guest, "finished")
    scope = guest.evaluate_javascript_finish.return_value
    scope.is_boolean.return_value = False
    scope.is_string.return_value = True
    scope.to_string.return_value = peer.visit["scope"]
    guest.evaluate_javascript.call_args.args[-2](guest, object())
    assert peer.ready and not peer.loading and departure.safe is None
    guest.show.assert_not_called()
    guest.grab_focus.assert_not_called()
    peer.on_home, peer.reenter = Mock(), True
    peer._show_guest(guest)
    guest.show.assert_called_once_with()
    assert guest.evaluate_javascript.call_args.args[0] == adapter.visibility_script(away=False, main=True)


def test_detaching_the_shell_disposes_the_guest_even_if_the_shell_survives(peer):
    calls = Mock()
    peer.on_detach = calls.retire
    peer.on_home = calls.home
    peer.chooser = calls.chooser, calls.download
    guest = peer.guest = calls.guest
    peer.visit["departure"] = GuestDeparture(safe=False)
    shell = Mock()
    shell.get_parent.return_value = object()
    peer._parent_changed(shell, None)
    assert not calls.mock_calls
    shell.get_parent.return_value = None
    peer._parent_changed(shell, object())  # desktop_renderer retains its old child rather than destroying it
    peer._detached()                       # a later destroy signal must do nothing
    assert [call[0] for call in calls.mock_calls] == [
        "retire", "chooser.destroy", "download.cancel", "guest.destroy", "home",
    ]
    calls.home.assert_called_once_with(detached=True)
    assert peer.visit["departure"].safe is True
    assert peer.guest is peer.on_home is peer.on_panic is peer.chooser is None
    assert not peer.stack.mock_calls and not peer.primary.mock_calls and not guest.evaluate_javascript.called


def test_gtk_opens_only_a_real_clicked_link_outside_and_not_as_a_guest_navigation(peer):
    opened = []
    peer.visit["open_external"] = opened.append
    url = "https://other.example/news"
    for kwargs in ({"gesture": True}, {"link": True}, {"gesture": True, "link": True, "redirect": True}):
        decision = Decision(url, **kwargs)
        assert peer._decide(peer.guest, decision, "nav") is True
        decision.ignore.assert_called_once_with()
    assert not opened
    decision = Decision(url, gesture=True, link=True)
    assert peer._decide(peer.guest, decision, "nav") is True
    decision.ignore.assert_called_once_with()
    assert opened == [url]
    peer.guest.load_uri.assert_not_called()


def test_webkit_load_failed_signature_keeps_home_and_panic_reachable(peer):
    peer._load_changed(peer.guest, "started")
    assert peer._load_failed(peer.guest, "started", ORIGIN + "/", None) is True
    peer._say.assert_called_once_with(adapter.OPEN_FAILED)
    peer.on_home.assert_not_called()
    peer.on_panic.assert_not_called()
    assert peer.reload is True


@pytest.mark.parametrize("scope", ["", "0123456789abcdef"])
@pytest.mark.parametrize("signal", ["policy", "finish only", "cancel after commit"])
def test_gtk_finishing_without_a_verified_document_does_not_keep_a_blank_guest(peer, scope, signal):
    peer.visit.update(scope=scope, departure=GuestDeparture())
    peer.ready, peer.committed_uri = False, ""
    guest = peer.guest
    peer._load_changed(guest, "started")
    peer.leave()
    assert peer.guest is guest and peer.visit["departure"].safe is None
    if signal == "cancel after commit":
        peer._load_changed(guest, "committed")
        error = SimpleNamespace(matches=lambda domain, code: (domain, code) == ("network", "cancelled"))
        assert peer._load_failed(guest, "committed", PROJECT, error) is True
    elif signal == "policy":
        error = SimpleNamespace(matches=lambda domain, code: (domain, code) == ("policy", "interrupted"))
        assert peer._load_failed(guest, "started", PROJECT, error) is True
    guest.get_uri.return_value = "about:blank"
    peer._load_changed(guest, "finished")
    assert peer.reload and not peer.ready and not peer.loading and peer.visit["departure"].safe is True
    assert not any(call.args[0] == adapter.SCOPE_SCRIPT for call in guest.evaluate_javascript.call_args_list)
    guest.show.assert_not_called()


def test_a_gtk_download_interruption_keeps_the_previous_verified_document(peer):
    guest = peer.guest
    requested = f"blob:{ORIGIN}/report"
    guest.get_uri.return_value = requested
    peer._load_changed(guest, "started")
    error = SimpleNamespace(matches=lambda domain, code: (domain, code) == ("policy", "interrupted"))
    assert peer._load_failed(guest, "started", requested, error) is True
    guest.get_uri.return_value = PROJECT
    peer._load_changed(guest, "finished")
    assert peer.ready and not peer.loading and not peer.reload and peer.committed_uri == PROJECT
    guest.evaluate_javascript.assert_not_called()
    guest.hide.assert_not_called()
    peer._say.assert_not_called()


def test_scope_callback_cannot_annotate_a_later_navigation(peer):
    peer._check_scope(peer.guest)
    answer = peer.guest.evaluate_javascript.call_args.args[-2]
    result = peer.guest.evaluate_javascript_finish.return_value
    result.is_boolean.return_value = False
    result.is_string.return_value = True
    result.to_string.return_value = "00000000deadbeef"
    peer.load_number += 1
    answer(peer.guest, object())
    peer._say.assert_not_called()
    peer._check_scope(peer.guest)
    peer.guest.evaluate_javascript.call_args.args[-2](peer.guest, object())
    peer._say.assert_called_once_with(adapter.WRONG_INSTALLATION)
    assert peer.reload and not peer.ready
    peer.guest.set_sensitive.assert_called_once_with(False)
    peer.guest.hide.assert_called_once_with()


def test_a_foreign_response_is_not_downloaded_but_the_files_blob_is(peer):
    wrong = Decision(PROJECT, response_uri="https://other.example/report.txt", supported=False)
    blob = Decision(f"blob:{ORIGIN}/opaque", supported=False)
    for decision in (wrong, blob):
        assert peer._decide(peer.guest, decision, "response") is True
    wrong.ignore.assert_called_once_with()
    wrong.download.assert_not_called()
    blob.download.assert_called_once_with()


@pytest.mark.parametrize("uri, allowed", [(PROJECT, True), (f"blob:{ORIGIN}/opaque", True), ("https://other.example", False)])
def test_gtk_download_started_rechecks_the_actual_request_origin(peer, uri, allowed):
    download = Mock()
    context = peer.guest.get_context.return_value
    download.get_request.return_value.get_uri.return_value = uri
    peer._download_started(context, download)
    if allowed:
        download.connect.assert_called_once_with("decide-destination", peer._save_download, peer.on_home)
        download.cancel.assert_not_called()
    else:
        download.connect.assert_not_called()
        download.cancel.assert_called_once_with()


def test_older_webkit_cancels_instead_of_auto_saving(peer):
    peer.async_download = False
    download = Mock()
    assert peer._save_download(download, "report.txt") is True
    download.cancel.assert_called_once_with()
    download.set_destination.assert_not_called()


def test_gtk_does_not_show_a_previous_visits_pending_save_choice(peer):
    download = Mock()
    peer.async_download = True
    assert peer._save_download(download, "report.txt", expected=object()) is True
    download.cancel.assert_called_once_with()
    assert peer.chooser is None


@pytest.mark.parametrize("response, returning", [("accept", False), ("cancel", False), ("accept", True)])
def test_download_waits_for_explicit_destination_and_return_cancels_the_chooser(peer, response, returning, tmp_path):
    chooser = Mock()
    target = tmp_path / "explicit report.txt"
    chooser.get_filename.return_value = str(target)
    peer.gtk = SimpleNamespace(FileChooserNative=SimpleNamespace(new=Mock(return_value=chooser)),
                               FileChooserAction=SimpleNamespace(SAVE="save"), ResponseType=SimpleNamespace(ACCEPT="accept"))
    peer.native, peer.async_download = Mock(), True
    download = Mock()
    download.get_response.return_value.get_uri.return_value = f"blob:{ORIGIN}/opaque"
    assert peer._save_download(download, None) is True
    chooser.set_current_name.assert_called_once_with("download")
    chooser.set_modal.assert_called_once_with(False)
    chooser.show.assert_called_once_with()
    download.set_destination.assert_not_called()
    answer = chooser.connect.call_args.args[1]
    if returning:
        peer.leave()
    answer(chooser, response)
    assert peer.chooser is None
    if response == "accept" and not returning:
        download.set_destination.assert_called_once_with(target.as_uri())
        download.cancel.assert_not_called()
    else:
        download.set_destination.assert_not_called()
        download.cancel.assert_called_once_with()
    chooser.destroy.assert_called_once_with()
