"""A linked installation's own UI in this desktop window (``launcher_peer``): the checks, the visit and its lifecycle.

Fakes stand in for pywebview's window and for the platform presenter (no window is opened, no WebKit is loaded): the
lead is checked for what it refuses, what it hands the presenter, what it tells the local page and when, and that the
strip's Panic is this computer's own stop. Each platform's presenter has its own tests and native script.
"""
from __future__ import annotations

import json
import pathlib
import re
import threading
from types import SimpleNamespace

import pytest

from ouroboros import install_identity, launcher_peer
from ouroboros.launcher_peer import (
    PeerUiRefused,
    appearance_scope_of,
    build_visit,
    guest_navigation,
    is_home,
    loopback_port,
    origin_of,
    scope_mismatch,
    ui_origin,
    verified_link,
)

LINK = "link_0123abcd"
PEER = "f" * 32
OWN = "a" * 32
PORT = 8765


@pytest.mark.parametrize("text, origin", [
    ("https://Example.COM", "https://example.com"),
    ("https://example.com:443/", "https://example.com"),
    ("https://example.com:8443", "https://example.com:8443"),
    ("http://127.0.0.1:8765/", "http://127.0.0.1:8765"),
    ("http://127.0.0.1:80", "http://127.0.0.1"),
    ("http://127.0.0.2:9", "http://127.0.0.2:9"),
    ("http://[0:0:0:0:0:0:0:1]:8765", "http://[::1]:8765"),
    ("https://xn--e1afmkfd.xn--p1ai", "https://xn--e1afmkfd.xn--p1ai"),
    ("https://192.168.1.20", "https://192.168.1.20"),
])
def test_an_installation_is_named_by_its_root(text, origin):
    assert ui_origin(text) == origin


@pytest.mark.parametrize("text", [
    "http://example.com", "http://localhost:8765", "http://192.168.1.20:8765",  # plain http only on a loopback literal
    "https://user:secret@example.com", "https://example.com/app", "https://example.com/?x=1", "https://example.com/#a",
    "https://example.com?", "https://exa mple.com", "https://пример.рф", "javascript:alert(1)", "file:///tmp/x",
    "https://[::ffff:127.0.0.1]", "https://[fe80::1%25en0]", "https://1.2.3", "https://example.0x1", "https://-a.com",
    "https://example.com:0", "https://example.com:65536", "https://example.com\\@evil.com", "", None, 8765,
])
def test_anything_else_is_refused_before_a_window_changes(text):
    assert ui_origin(text) == ""


def test_loopback_is_an_ip_literal_never_a_name():
    assert loopback_port("http://127.0.0.1:8765") == PORT
    assert loopback_port("http://[::1]:5") == 5
    assert loopback_port("http://localhost:8765") is None
    assert loopback_port("https://example.com") is None
    assert origin_of("http://example.com/a?b#c") == "http://example.com"


def test_the_scope_is_what_the_peers_pages_declare(tmp_path):
    from ouroboros.server_web import appearance_scope

    root = install_identity.layout_root(tmp_path)
    (root / "state").mkdir(parents=True)
    (root / "state" / "install.json").write_text(json.dumps({"id": PEER, "root": str(root)}), encoding="utf-8")
    assert appearance_scope_of(PEER) == appearance_scope(root) and re.fullmatch(r"[0-9a-f]{16}", appearance_scope(root))
    assert appearance_scope_of("") == ""


@pytest.mark.parametrize("expected, seen, mismatch", [
    ("0123456789abcdef", "0123456789abcdef", False), ("0123456789abcdef", "fedcba9876543210", True),
    ("0123456789abcdef", "", False), ("0123456789abcdef", None, False), ("0123456789abcdef", "nope", False),
    ("", "fedcba9876543210", False),
])
def test_only_another_installations_scope_is_a_wrong_address(expected, seen, mismatch):
    assert scope_mismatch(expected, seen) is mismatch


def _visit(**changes):
    values = {"own_install_id": OWN, "link_id": LINK, "peer_install_id": PEER, "origin": "https://peer.example",
              "label": "  Studio\n Mac  ", "data_dir": "/data"} | changes
    return build_visit(**values)


def test_the_visit_names_the_guest_and_its_storage():
    visit = _visit(zoom=1.25, dark=True)
    assert visit["url"] == f"https://peer.example/?_ouro_visit={LINK}&_ouro_guest=1"
    assert visit["home_url"] == "https://peer.example/?_ouro_home=1" and is_home(visit["home_url"], visit)
    assert visit["label"] == "Studio Mac" and visit["zoom"] == 1.25 and visit["dark"] is True
    assert visit["scope"] == appearance_scope_of(PEER) and re.fullmatch(r"[0-9a-f]{64}", visit["key"])
    assert pathlib.Path(visit["storage_dir"]) == pathlib.Path("/data", "state", "peer_links", LINK, "ui",
                                                              visit["key"][:32]), "inside the link's guarded state"
    assert visit == _visit(zoom=1.25, dark=True), "the same link keeps its guest's storage"
    keys = {_visit(**change)["key"] for change in ({}, {"own_install_id": "b" * 32}, {"link_id": "link_other1"},
                                                    {"peer_install_id": "e" * 32},
                                                    {"origin": "http://127.0.0.1:9000"})}
    assert len(keys) == 5, "another installation, link or address never shares a guest's storage"
    assert _visit(label="", zoom=9)["label"] == "peer.example" and _visit(zoom=9)["zoom"] == 1.0
    assert len(_visit(label="x" * 200)["label"]) == 80
    with pytest.raises(ValueError):
        _visit(link_id="../../x")


@pytest.mark.parametrize("url, main_frame, link, verdict", [
    ("https://peer.example/?_ouro_home=1", True, False, "home"),
    ("https://peer.example:443/?_ouro_home=1", True, True, "home"),
    ("https://peer.example/?_ouro_home=1", False, False, "allow"),  # a frame never takes the window home
    ("https://peer.example/?_ouro_home=1&x=1", True, False, "allow"),
    ("https://peer.example/?_ouro_home=1#top", True, False, "allow"),
    ("https://peer.example/?_ouro_home=1#", True, False, "allow"),
    ("https://peer.example/onboarding", True, False, "allow"),
    ("https://peer.example.evil.com/", True, False, "block"),
    ("https://github.com/x", True, True, "browser"),
    ("https://github.com/x", True, False, "block"),
    ("https://github.com/x", False, True, "block"),
    ("mailto:someone@example.com", True, True, "block"),
    ("about:blank", False, False, "allow"),
    ("about:blank", True, False, "block"),
    ("blob:https://peer.example/9f1c", False, False, "allow"),
    ("blob:https://other.example/9f1c", False, False, "block"),
    ("http://127.0.0.1:8765/", True, True, "browser"),  # the owner's click elsewhere: the default browser, never here
    ("http://127.0.0.1:8765/", False, False, "block"),
])
def test_a_guest_stays_on_its_origin(url, main_frame, link, verdict):
    assert guest_navigation(url, _visit(), main_frame=main_frame, link=link) == verdict


def _registry(root, rows):
    (root / "state").mkdir(parents=True, exist_ok=True)
    document = {"schema": 1, "revision": 1, "links": rows, "invites": {}, "accepting": {}}
    (root / "state" / "peer_links.json").write_text(json.dumps(document), encoding="utf-8")


def _row(**changes):
    return {"place_id": "p1", "peer_install_id": PEER, "own_install_id": OWN, "peer_label": "Studio Mac",
            "code_confirmed_at": "2026-12-13T10:00:00+00:00", "revoked_at": ""} | changes


@pytest.fixture
def own(monkeypatch):
    identity = {"id": OWN}
    monkeypatch.setattr(install_identity, "recorded_id", lambda _root: identity["id"])
    return identity


@pytest.mark.parametrize("row, link_id, peer, says", [
    (None, "short", PEER, "not known"),
    (None, LINK, PEER, "not active"),
    (_row(revoked_at="2026-12-13T11:00:00+00:00"), LINK, PEER, "not active"),
    (_row(remote_unknown_at="2026-12-13T11:00:00+00:00"), LINK, PEER, "no longer knows this link"),
    (_row(code_confirmed_at=""), LINK, PEER, "Confirm this link's code first."),
    (_row(), LINK, "e" * 32, "another installation"),
    (_row(own_install_id="b" * 32), LINK, PEER, "from this installation"),
    ({key: value for key, value in _row().items() if key != "own_install_id"}, LINK, PEER, "from this installation"),
    (_row(peer_install_id=OWN), LINK, OWN, "from this installation"),
])
def test_only_a_confirmed_live_link_from_this_installation_is_visited(tmp_path, own, row, link_id, peer, says):
    _registry(tmp_path, {LINK: row} if row else {})
    with pytest.raises(PeerUiRefused, match=says):
        verified_link(tmp_path, link_id, peer)


def test_a_link_read_now(tmp_path, own):
    _registry(tmp_path, {LINK: _row()})
    assert verified_link(tmp_path, LINK, PEER) == (_row(), OWN)
    own["id"] = ""
    with pytest.raises(PeerUiRefused, match="from this installation"):
        verified_link(tmp_path, LINK, PEER)
    (tmp_path / "state" / "peer_links.json").write_text("{", encoding="utf-8")
    with pytest.raises(PeerUiRefused, match="cannot be read now"):
        verified_link(tmp_path, LINK, PEER)


class _Events:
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


class _Window:
    uid = "main"

    def __init__(self, url=f"http://127.0.0.1:{PORT}/?_ouro_desktop=1"):
        self.url = url
        self.events = SimpleNamespace(loaded=_Events(), closed=_Events())
        self.told = []
        self.said = threading.Condition()

    def get_current_url(self):
        return self.url

    def evaluate_js(self, script):
        assert script == "document.documentElement.getAttribute('data-theme')"
        return "dark"

    def run_js(self, script):
        with self.said:
            self.told.append(script)
            self.said.notify_all()

    def wait_told(self, count):
        with self.said:
            assert self.said.wait_for(lambda: len(self.told) >= count, timeout=5)
            return [json.loads(re.search(r"detail: (\{[^{}]*\})", line).group(1))["away"] for line in self.told]


class _Presenter:
    def __init__(self, answer=None):
        self.answer = {"ok": True} if answer is None else answer
        self.shown, self.left = [], []

    def present(self, window, visit, on_home, on_panic):
        self.shown.append((window, visit, on_home, on_panic))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer

    def leave(self, window, *, expected):
        assert self.shown[-1][2] is expected
        self.left.append(window)


@pytest.fixture
def lead(tmp_path, own):
    _registry(tmp_path, {LINK: _row()})
    panics = []
    background = SimpleNamespace(panic=threading.Event(), shutdown=threading.Event(), read_port=lambda: PORT,
                                 zoom=SimpleNamespace(info=lambda: {"supported": True, "percent": 125}),
                                 request_panic=panics.append)
    presenter = _Presenter()
    window = _Window()
    visits = launcher_peer.PeerVisits(background, window, data_dir=tmp_path, present=lambda: presenter)
    return SimpleNamespace(visits=visits, window=window, presenter=presenter, background=background, panics=panics,
                           root=tmp_path)


def test_a_visit_hands_the_presenter_its_guest_and_the_way_back(lead):
    assert lead.visits.open(LINK, PEER, "https://Peer.Example/") == {"ok": True}
    window, visit, on_home, on_panic = lead.presenter.shown[0]
    assert window is lead.window and {k: v for k, v in visit.items() if k not in {"departure", "open_external"}} == build_visit(
        own_install_id=OWN, link_id=LINK, peer_install_id=PEER, origin="https://peer.example", label="Studio Mac",
        data_dir=lead.root, zoom=1.25, dark=True)
    assert lead.visits.away and lead.window.wait_told(1) == [True]
    assert lead.visits.open(LINK, PEER, "https://peer.example") == {
        "ok": False, "error": "Another installation is already open in this window."}
    lead.window.events.loaded.fire()  # the local page reloaded behind the guest: it hears it is hidden again
    assert lead.window.wait_told(2) == [True, True]
    on_panic()
    assert lead.panics == ["launcher_peer_strip"], "the strip's Panic is this computer's own stop"
    on_home()
    assert not lead.visits.away and lead.window.wait_told(3) == [True, True, False]
    on_home()
    lead.window.events.loaded.fire()
    assert lead.visits.open(LINK, PEER, "https://peer.example") == {"ok": True}
    on_home()  # the first presentation's way back never ends the second one
    assert lead.visits.away and lead.window.wait_told(4) == [True, True, False, True]


def test_a_notification_click_returns_through_the_presenter(lead):
    lead.visits.leave()
    assert lead.presenter.left == []
    lead.visits.open(LINK, PEER, "https://peer.example")
    lead.visits.leave()
    assert lead.presenter.left == [lead.window]


def test_replacement_reads_only_a_late_leave_boolean_without_holding_home(lead):
    here, there = "https://peer.example", "https://other.example"
    visits, shown = lead.visits, lead.presenter.shown
    assert visits.open(LINK, PEER, here)["ok"]
    _, visit, home, _ = shown[-1]
    held = []

    def evaluate(script, report):
        assert not visits.away
        assert script.startswith(launcher_peer.visibility_script(away=True))
        assert "new CustomEvent('ouro-peer-can-leave', {cancelable:true, detail:{}})" in script
        assert "window.dispatchEvent(event) && event.detail.safe === true" in script
        held.append(report)

    launcher_peer.guest_returned(visit, home, evaluate)
    refused = {"ok": False, "confirm_replace": True}
    assert visits.open(LINK, PEER, there) == refused
    first = held.pop()
    first("true")  # a non-boolean or a hung renderer proves nothing
    assert visits.open(LINK, PEER, there) == refused and len(shown) == 1
    assert visits.open(LINK, PEER, here)["ok"]  # same view may be revisited without consent
    _, visit, home, _ = shown[-1]
    launcher_peer.guest_returned(visit, home, evaluate)
    assert visits.open(LINK, PEER, there, True) == refused  # the preceding visit's offer did not survive re-entry
    first(True)  # that visit's late completion did not observe the current page
    assert visits.open(LINK, PEER, there) == refused
    held.pop()(False)
    _registry(lead.root, {LINK: _row(revoked_at="now")})
    assert "not active" in visits.open(LINK, PEER, there, True)["error"]
    _registry(lead.root, {LINK: _row()})
    assert visits.open(LINK, PEER, there, True)["ok"] and len(shown) == 3


@pytest.mark.parametrize("evaluated", [True, None])
def test_a_clean_or_empty_guest_is_replaced_without_a_dialog(lead, evaluated):
    shown = lead.presenter.shown
    assert lead.visits.open(LINK, PEER, "https://peer.example")["ok"]
    _, visit, home, _ = shown[-1]
    evaluate = (lambda _script, read: read(True)) if evaluated else None
    launcher_peer.guest_returned(visit, home, evaluate)
    assert lead.visits.open(LINK, PEER, "https://other.example")["ok"]


def test_a_returning_documents_boolean_cannot_clear_a_later_hidden_navigation(lead):
    assert lead.visits.open(LINK, PEER, "https://peer.example")["ok"]
    _, visit, home, _ = lead.presenter.shown[-1]
    document, held = [object()], []
    launcher_peer.guest_returned(visit, home, lambda _script, observe: held.append(observe),
                                 document=lambda: document[0])
    document[0] = object()
    launcher_peer.hold_guest(visit)
    held.pop()(True)
    assert visit["departure"].safe is None
    assert lead.visits.open(LINK, PEER, "https://other.example") == {"ok": False, "confirm_replace": True}


@pytest.mark.parametrize("detached", [False, True])
def test_the_terminal_face_takes_home_without_waiting_for_local_or_guest_renderer(lead, detached, monkeypatch):
    visits = lead.visits
    assert visits.open(LINK, PEER, "https://peer.example")["ok"]
    assert lead.window.wait_told(1) == [True]
    monkeypatch.setattr(visits, "_tell_page", lambda *_: pytest.fail("the terminal return must not try the renderer"))
    events = []
    assert visits.leave(lambda: events.append("old notification"))
    assert visits.leave(lambda: events.append("stopped face"), after_visibility=False, terminal=True)
    assert visits.leave(lambda: events.append("new Help"), after_visibility=False)
    assert len(lead.presenter.left) == 1 and not events
    home = lead.presenter.shown[-1][2]
    home(detached=detached)
    home(detached=detached)
    assert events == ["stopped face"] and not visits.away
    if detached:
        assert visits.open(LINK, PEER, "https://other.example") == {
            "ok": False, "error": "This window cannot show another installation now."}


def test_actual_close_drops_the_window_binding_and_ignores_the_pending_home(lead, monkeypatch):
    primary = lead.window
    monkeypatch.setattr(launcher_peer, "_visits", {primary.uid: lead.visits})
    assert lead.visits.open(LINK, PEER, "https://peer.example")["ok"]
    called = []
    assert launcher_peer.leave_visit(primary, lambda: called.append("unexpected"))
    primary.events.closed.fire()
    lead.presenter.shown[-1][2]()
    assert primary.uid not in launcher_peer._visits and not primary.events.loaded.handlers
    assert primary.events.closed.handlers == [] and not called


def test_a_local_notification_opens_its_target_after_home_is_restored(lead, monkeypatch):
    from ouroboros.launcher_background import Background

    shown, delivered = [], threading.Event()
    primary, background = lead.window, lead.background
    background.window = primary
    background.show_window = lambda: shown.append("show window")

    def evaluate(command):
        if "data-theme" in command:
            return "dark"
        assert primary.wait_told(2) == [True, False]
        assert not lead.visits.away
        shown.append(command)
        delivered.set()

    monkeypatch.setattr(launcher_peer, "_visits", {primary.uid: lead.visits})
    monkeypatch.setattr(primary, "evaluate_js", evaluate)
    assert lead.visits.open(LINK, PEER, "https://peer.example")["ok"]
    assert primary.wait_told(1) == [True]
    Background.open_notification(background, "n-old")
    Background.open_notification(background, "n-latest")
    assert lead.presenter.left == [primary]
    assert shown == []  # the presenter has queued, but not yet shown the primary
    lead.presenter.shown[0][2]()
    assert delivered.wait(5)
    assert shown == ["show window", 'window.ouroNotifications && window.ouroNotifications.activate("n-latest")']


@pytest.mark.parametrize("answer, error", [
    ({"ok": False, "error": "This window cannot show another installation now."},
     "This window cannot show another installation now."),
    ({"ok": "yes"}, "This window could not show that installation."),
    (RuntimeError("no view"), "This window could not show that installation."),
])
def test_a_refused_presentation_leaves_the_page_where_it_was(lead, answer, error):
    lead.presenter.answer = answer
    assert lead.visits.open(LINK, PEER, "https://peer.example") == {"ok": False, "error": error}
    assert not lead.visits.away and lead.window.told == []


@pytest.mark.parametrize("page, origin, error", [
    ("https://peer.example/", "https://peer.example", "Only this installation's own page can open another one."),
    (f"http://127.0.0.1:{PORT + 1}/", "https://peer.example", "Only this installation's own page can open another one."),
    (None, "https://peer.example", "Only this installation's own page can open another one."),
    (f"http://127.0.0.1:{PORT}/", "http://peer.example", "Enter the other installation's address as https://host or "
                                                         "http://127.0.0.1:port."),
    (f"http://127.0.0.1:{PORT}/", f"http://127.0.0.1:{PORT}/", "That address is this installation."),
    (f"http://127.0.0.1:{PORT}/", f"http://[::1]:{PORT}", "That address is this installation."),
])
def test_the_request_must_come_from_this_page_for_another_address(lead, page, origin, error):
    lead.window.url = page
    assert lead.visits.open(LINK, PEER, origin) == {"ok": False, "error": error}
    assert lead.presenter.shown == []


def test_nothing_is_presented_while_this_computer_stops_or_cannot_present(lead):
    lead.background.panic.set()
    assert lead.visits.open(LINK, PEER, "https://peer.example")["error"] == "Ouroboros is stopping on this computer."
    lead.background.panic.clear()
    lead.visits._presenter = lambda: None
    assert lead.visits.open(LINK, PEER, "https://peer.example")["error"] == (
        "This app cannot show another installation here.")
    assert lead.presenter.shown == []


def test_the_local_fuse_stops_new_visits_without_taking_away_home(lead, monkeypatch):
    assert lead.visits.open(LINK, PEER, "https://peer.example")["ok"]
    lead.background.stopped = "Ouroboros: stopped after repeated exits"
    primary = lead.window
    assert primary.wait_told(1) == [True]
    monkeypatch.setattr(launcher_peer, "_visits", {primary.uid: lead.visits})
    _, _, home, panic = lead.presenter.shown[0]
    panic()
    assert lead.panics == ["launcher_peer_strip"]
    assert launcher_peer.leave_visit(primary)
    home()  # native Home does not wait for the local server or the guest renderer
    assert not lead.visits.away
    assert primary.wait_told(2) == [True, False]
    assert lead.visits.open(LINK, PEER, "https://peer.example")["error"] == "Ouroboros stopped on this computer."
    assert len(lead.presenter.shown) == 1


def test_the_bridge_door_needs_this_apps_window():
    from ouroboros.launcher_background import DesktopApi

    assert issubclass(DesktopApi, launcher_peer.PeerVisitApi)
    assert DesktopApi().open_peer_ui(LINK, PEER, "https://peer.example") == {
        "ok": False, "error": "This app cannot show another installation here."}
    assert not launcher_peer.leave_visit(None)  # nothing shown: nothing to leave


def test_each_platform_names_its_presenter(monkeypatch):
    import ouroboros

    seen = []
    for platform, module in (("darwin", "launcher_peer_mac"), ("win32", "launcher_peer_windows"),
                             ("linux", "launcher_peer_linux")):
        monkeypatch.setattr(launcher_peer.sys, "platform", platform)
        monkeypatch.setitem(launcher_peer.sys.modules, f"ouroboros.{module}", SimpleNamespace(name=module))
        monkeypatch.setattr(ouroboros, module, SimpleNamespace(name=module), raising=False)
        seen.append(getattr(launcher_peer.presenter(), "name", None))
    monkeypatch.setattr(launcher_peer.sys, "platform", "sunos5")
    assert seen == ["launcher_peer_mac", "launcher_peer_windows", "launcher_peer_linux"]
    assert launcher_peer.presenter() is None
