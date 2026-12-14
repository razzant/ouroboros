"""Windows peer lifecycle logic without loading WinForms or making network calls.

The actual toolkit consumer is scripts/peer_window_windows.py on Windows; these
checks falsify wrong navigation/return decisions without desktop dependencies.
"""
from types import SimpleNamespace
from unittest.mock import Mock, MagicMock

import pytest

from ouroboros import launcher_peer_windows as peer
from ouroboros.launcher_peer import GuestDeparture


VISIT = dict(origin="https://velm.example", url="https://velm.example/?_ouro_guest=1",
             home_url="https://velm.example/?_ouro_home=1", label="Velm", scope="1234567890abcdef",
             key="a" * 64, zoom=1.0, dark=False)


@pytest.mark.parametrize(("uri", "redirect", "expected"), [
    ("https://velm.example/?_ouro_home=1", False, "home"),
    ("https://velm.example:443/?_ouro_home=1", False, "home"),
    ("https://velm.example/?_ouro_home=1", True, "block"),
    ("https://velm.example:443/auth/login", True, "allow"),
    ("https://velm.example/project#new", False, "allow"),
    ("https://velm.example:8443/?_ouro_home=1", False, "block"),
    ("https://user@velm.example/", False, "block"),
    ("https://velm.example.invalid/?_ouro_home=1", False, "block"),
    ("http://velm.example/", False, "block"),
    ("https://velm.example:broken/", False, "block"),
    ("file:///some-file.txt", False, "block"),
    ("mailto:test@example.invalid", False, "block"),
])
def test_only_the_admitted_origin_navigates_inside_the_guest(uri, redirect, expected):
    assert peer._navigation(uri, VISIT, redirect=redirect) == expected


@pytest.mark.parametrize(("uri", "allowed"), [
    ("https://velm.example/api/files/download", True),
    ("blob:https://velm.example/opaque-id", True),
    ("blob:https://wrong.example/opaque-id", False),
    ("file:///some-file.txt", False),
])
def test_downloads_belong_to_this_guest_origin(uri, allowed):
    assert peer.guest_download(uri, VISIT) is allowed


def test_scope_distinguishes_wrong_address_from_missing_advertisement():
    guest = object.__new__(peer._Guest)
    guest.visit, guest.navigation_id = VISIT, 1
    guest.surface = SimpleNamespace(guest=guest, on_home=object())
    outcomes = []
    guest._ready, guest.fail = lambda: outcomes.append("ready"), outcomes.append
    for scope in ("", VISIT["scope"], "a" * 16):
        guest._checked(1, scope)
    assert outcomes[:2] == ["ready", "ready"]
    assert "different Ouroboros" in outcomes[2]


def test_other_platform_does_not_touch_the_native_window(monkeypatch):
    monkeypatch.setattr(peer, "sys", SimpleNamespace(platform="linux"))
    assert peer.present(object(), {}, None, None)["ok"] is False


def test_present_schedules_but_does_not_claim_guest_loaded(monkeypatch, tmp_path):
    pending, called = [], []
    monkeypatch.setattr(peer, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(peer, "_native", lambda form: SimpleNamespace(action=lambda callback: callback))
    monkeypatch.setattr(peer, "_PeerSurface", lambda *_: SimpleNamespace(open=lambda *args: called.append(args)))
    window = SimpleNamespace(native=SimpleNamespace(BeginInvoke=pending.append))
    visit = dict(VISIT, storage_dir=str(tmp_path))
    home, panic = object(), object()
    assert peer.present(window, visit, home, panic) == {"ok": True}
    assert not called
    pending.pop()()
    assert called == [(visit, home, panic)]


def test_schedule_and_unsupported_renderer_fail_without_callbacks(monkeypatch, tmp_path):
    monkeypatch.setattr(peer, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(peer, "_native", lambda form: None)
    form = SimpleNamespace(BeginInvoke=lambda _: pytest.fail("unsupported renderer reached the UI queue"))
    no_callback = lambda: pytest.fail("no view was handed off")
    assert not peer.present(SimpleNamespace(native=form), dict(VISIT, storage_dir=str(tmp_path)),
                            no_callback, no_callback)["ok"]


def test_native_home_restores_the_primary_before_guest_cleanup():
    calls = []
    surface = object.__new__(peer._PeerSurface)
    surface.panel = SimpleNamespace(Hide=lambda: calls.append("hide guest"))
    surface.primary = SimpleNamespace(Show=lambda: calls.append("show primary"), Focus=lambda: calls.append("focus primary"))
    surface.on_home = lambda: calls.append("notify Home")
    surface.on_panic = lambda: calls.append("Panic")
    surface._finish_download = lambda approved: calls.append(("settle offer", approved))
    surface.guest = SimpleNamespace(visit=VISIT, ready=True, reenter=True, loading=False, message="", navigation_id=1,
                                    evaluate=lambda *_: calls.append("evaluate away"))
    surface.panic()
    assert calls == ["Panic"]
    surface.home()
    surface.home()
    surface.panic()
    assert calls == ["Panic", "hide guest", "show primary", "focus primary", "notify Home", "evaluate away",
                     ("settle offer", False)]
    assert surface.guest is not None and not surface.guest.reenter


def test_home_marker_is_cancelled_in_renderer_and_processed_later():
    calls, pending = [], []
    surface = SimpleNamespace(on_home=object(), post=pending.append, home=lambda: calls.append("home"))
    guest = object.__new__(peer._Guest)
    guest.visit, guest.surface, surface.guest = VISIT, surface, guest
    args = SimpleNamespace(Uri=VISIT["home_url"], IsUserInitiated=False, IsRedirected=False, Cancel=False)
    guest._starting(None, args)
    assert args.Cancel and not calls
    pending.pop()()
    assert calls == ["home"]
    guest._starting(None, args)
    guest.visit = dict(VISIT)  # already returned and reopened the same warm guest
    pending.pop()()
    assert calls == ["home"]


def test_notification_return_queues_even_before_the_surface_is_built(monkeypatch):
    import sys

    pending, actions = [], []
    monkeypatch.setitem(sys.modules, "System", SimpleNamespace(Action=lambda callback: callback))
    window = SimpleNamespace(native=SimpleNamespace(BeginInvoke=pending.append))
    peer.leave(window)
    window._peer_windows = SimpleNamespace(home=lambda: actions.append("home"))
    assert not actions
    pending.pop()()
    assert actions == ["home"]


@pytest.mark.parametrize("approved", [False, True])
def test_download_waits_for_native_choice_and_leaves_destination_to_engine(approved):
    events = []
    guest = SimpleNamespace(ready=True, visit=VISIT, message="")
    surface = object.__new__(peer._PeerSurface)
    surface.guest, surface.on_home, surface.download = guest, object(), None
    surface.form = SimpleNamespace(IsDisposed=False)
    surface.location = SimpleNamespace()
    surface.save_button = SimpleNamespace()
    surface.cancel_button = SimpleNamespace()
    surface.failure_tip = SimpleNamespace(SetToolTip=lambda *_: None)
    args = SimpleNamespace(DownloadOperation=SimpleNamespace(Uri="blob:https://velm.example/id"),
                           ResultFilePath="/runner/Downloads/example.txt", Cancel=False, Handled=False,
                           GetDeferral=lambda: SimpleNamespace(Complete=lambda: events.append("deferral returned")))
    surface.ask_download(guest, args)
    assert args.Cancel and args.Handled
    assert surface.save_button.Visible and surface.cancel_button.Visible
    assert "Save example.txt?" in surface.location.Text
    surface.status("A navigation callback changed the guest's status")
    assert surface.location.Text == "Save example.txt?"
    surface._finish_download(approved)
    assert args.Cancel is not approved
    assert args.ResultFilePath == "/runner/Downloads/example.txt"
    assert surface.download is None
    assert events == ["deferral returned"]
    assert "example.txt" not in surface.location.Text and not surface.save_button.Visible


def test_hidden_guest_cannot_request_download():
    guest = SimpleNamespace(ready=True, visit=VISIT)
    surface = object.__new__(peer._PeerSurface)
    surface.guest, surface.on_home, surface.download = guest, None, None
    args = SimpleNamespace(Cancel=False, Handled=False)
    surface.ask_download(guest, args)
    assert args.Cancel and args.Handled and surface.download is None


def test_warm_document_reopens_at_main_without_suspend_reload_or_recreation():
    guest = object.__new__(peer._Guest)
    events = []
    guest.surface = SimpleNamespace(guest=guest, on_home=object(), status=lambda: events.append("status"))
    guest.view = SimpleNamespace(Visible=False, Show=lambda: events.append("show"), Focus=lambda: events.append("focus"))
    guest.ready, guest.loading = True, False
    guest.evaluate = lambda script: events.append(script)
    guest.restore()
    assert events == ["show", "focus", "status", peer.visibility_script(away=False, main=True)]
    assert guest.ready and not guest.reenter


@pytest.mark.parametrize("installed", ["script-id", None])
def test_document_start_registration_precedes_the_first_guest_request(installed):
    guest = object.__new__(peer._Guest)
    guest.visit = VISIT
    core = MagicMock()
    guest.view = SimpleNamespace(CoreWebView2=core)
    guest.surface = SimpleNamespace(guest=guest, on_home=object(), presentation_failed=Mock(),
                                    post=lambda callback: callback())
    guest._script_done = Mock()
    guest._initialized(None, SimpleNamespace(IsSuccess=True))
    core.AddScriptToExecuteOnDocumentCreatedAsync.assert_called_once_with(peer.GUEST_DOCUMENT_START)
    core.Navigate.assert_not_called()
    _, complete = guest._script_done.call_args.args
    complete(installed)
    if installed:
        core.Navigate.assert_called_once_with(VISIT["url"])
        guest.surface.presentation_failed.assert_not_called()
    else:
        core.Navigate.assert_not_called()
        guest.surface.presentation_failed.assert_called_once_with()


def test_home_during_guest_navigation_keeps_the_view_hidden_until_reentry():
    calls = []
    surface = object.__new__(peer._PeerSurface)
    surface.panel = SimpleNamespace(Hide=lambda: calls.append("hide panel"))
    surface.primary = SimpleNamespace(Show=lambda: calls.append("Home surface"), Focus=lambda: None)
    surface.status = lambda *_: None
    surface.on_home, surface.on_panic = lambda: calls.append("Home"), None
    surface.download = None
    guest = surface.guest = object.__new__(peer._Guest)
    departure = GuestDeparture()
    guest.surface, guest.visit = surface, dict(VISIT, departure=departure)
    guest.loading, guest.ready, guest.reenter, guest.message, guest.navigation_id = True, False, False, "", 1
    guest.view = SimpleNamespace(Visible=False, Hide=lambda: None,
                                 Show=lambda: calls.append("show guest"), Focus=lambda: None)
    guest.evaluate = lambda script, report=None: calls.append((script, report))
    guest.core = SimpleNamespace(Source=VISIT["url"])
    surface.home()
    assert calls == ["hide panel", "Home surface", "Home", (peer.visibility_script(away=True), None)]
    assert surface.guest is guest and departure.safe is None
    args = SimpleNamespace(Uri=VISIT["url"], NavigationId=2, IsRedirected=True, IsUserInitiated=False, Cancel=False)
    guest._starting(None, args)
    assert not args.Cancel and guest.navigation_id == 2
    guest._completed(None, SimpleNamespace(NavigationId=2, IsSuccess=True, HttpStatusCode=200))
    script, checked = calls[-1]
    assert script == peer.SCOPE_SCRIPT
    checked(VISIT["scope"])
    assert "show guest" not in calls and departure.safe is None
    surface.on_home = object()
    guest.restore()
    assert calls[-2:] == ["show guest", (peer.visibility_script(away=False, main=True), None)]


@pytest.mark.parametrize("path, http, loaded", [("/", 401, True), ("/auth/login?next=/", 200, True), ("/", 0, False)])
def test_password_document_gets_the_same_scope_check_as_main(path, http, loaded):
    guest = object.__new__(peer._Guest)
    guest.visit, guest.navigation_id = VISIT, 3
    guest.core = SimpleNamespace(Source=VISIT["origin"] + path)
    guest.surface = SimpleNamespace(guest=guest, on_home=object())
    seen = []
    guest.evaluate = lambda script, report: (seen.append(script), report("11111111deadbeef"))
    guest.fail = seen.append
    guest._completed(None, SimpleNamespace(NavigationId=3, IsSuccess=http == 200, HttpStatusCode=http,
                                           WebErrorStatus="Unknown"))
    assert seen == ([peer.SCOPE_SCRIPT, peer.WRONG_INSTALLATION] if loaded else [peer.OPEN_FAILED])


def test_only_a_user_navigation_opens_a_foreign_browser_not_a_frame_or_redirect():
    guest = object.__new__(peer._Guest)
    offered, blocked = [], []
    guest.visit = dict(VISIT, open_external=offered.append)
    guest.surface = SimpleNamespace(guest=guest, on_home=object(), status=blocked.append)
    uri = "https://another.example/article"
    args = SimpleNamespace(Uri=uri, IsRedirected=False, IsUserInitiated=True, Cancel=False)
    guest._frame_starting(None, args)
    assert args.Cancel and offered == []
    guest._starting(None, args)
    assert args.Cancel and offered == [uri]
    args.IsRedirected = True
    guest._starting(None, args)
    args.IsRedirected, args.IsUserInitiated = False, False
    guest._starting(None, args)
    assert offered == [uri] and len(blocked) == 2


def test_guest_popup_never_replaces_its_document_or_acts_as_home():
    guest = object.__new__(peer._Guest)
    opened = []
    guest.visit = dict(VISIT, open_external=opened.append)
    guest.surface = SimpleNamespace(guest=guest, on_home=object())  # no native navigation method
    same = VISIT["origin"] + "/file"
    foreign = "https://another.example/file"
    for uri, gesture in ((same, False), (same, True), (foreign, True), (VISIT["home_url"], True)):
        args = SimpleNamespace(Uri=uri, IsUserInitiated=gesture, Handled=False)
        guest._popup(None, args)
        assert args.Handled
    guest.surface.on_home = None
    args = SimpleNamespace(Uri=foreign, IsUserInitiated=True, Handled=False)
    guest._popup(None, args)
    assert args.Handled and opened == [same, foreign]
