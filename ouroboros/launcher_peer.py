"""A linked installation's own interface in this desktop window: the owner's visit and the way back.

Main's face of a link calls ``DesktopApi.open_peer_ui(link_id, peer_install_id, origin)`` (``PeerVisitApi``) from
the local page; a guest never has this bridge. The request is checked against what this computer holds now: the
calling page is this installation's own server; the link exists here, its code is confirmed, it is not revoked, it
names that installation and belongs to this one; the origin is a root the owner entered (``https://host[:port]``, or
``http://`` on a loopback IP literal), never this window's own server. Nothing is sent, started, retried or carried
over: no credential, cookie or storage of this installation reaches the guest.

An accepted request goes to this platform's presenter (``launcher_peer_mac``, ``launcher_peer_windows``,
``launcher_peer_linux``): ``present(window, visit, on_home, on_panic)``, callable off the UI thread, answers
``{"ok": True}`` (the presentation was accepted, nothing more) or ``{"ok": False, "error"}``, and queues a return
through ``leave(window)``. ``visit``: ``url`` (``origin/?_ouro_visit=<link_id>&_ouro_guest=1``), ``origin``, ``label``,
``key`` (64 hex of this installation, link, peer and origin), ``home_url`` (``origin/?_ouro_home=1``, the guest's
Home face, whose top-level navigation the presenter consumes itself), ``scope`` (the peer's appearance scope, a
wrong-address check and never authentication), ``storage_dir`` (this guest's own website data, inside the link's
guarded peer state: ``state/peer_links/<link_id>/ui/<key32>``), ``zoom``, ``dark``.
The presenter owns the guest and a native strip: Home, the target, and ``Panic · This computer``, which calls
``on_panic`` at once, without the guest or any server. It calls ``on_home`` once when the owner is back, or when the
presentation failed. The local page stays loaded and hidden, so its draft, selection and reading place stay;
``ouro-peer-visibility`` (``detail.away``) tells it whether it is hidden, again after each load while it is, so it
marks nothing read meanwhile. A notification or Help returns home first. The presenter keeps at most one warm
guest. After restoring Home it asks the retained document to acknowledge readiness for replacement, without waiting;
an absent acknowledgement or unsaved work needs explicit confirmation on the local page. A warm re-entry
notifies its guest to open its own Main without a reload. Neither notification is a bridge.
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import logging
import pathlib
import re
import sys
import threading
import urllib.parse
from dataclasses import dataclass
from typing import Any, Callable

log = logging.getLogger("launcher.peer")

DESKTOP_MARK = "_ouro_desktop=1"  # the native primary's start query (launcher.py): the page knows it is in the app
VISIBILITY_EVENT = "ouro-peer-visibility"
# A new guest document is out of sight until its presenter clears the scope check.
# Use the same in-document value for listeners that start after a native visibility event.
GUEST_DOCUMENT_START = "if (window === window.top) window.__ouroPeerAway = true;"
HOME_QUERY = "_ouro_home=1"
PANIC_INGRESS = "launcher_peer_strip"  # panic_source ingress: the strip over a guest, like "launcher_tray"
WRONG_INSTALLATION = "A different Ouroboros answered. Return Home and check its address."
OPEN_FAILED = "This Ouroboros did not open. Return Home and try again."
SCOPE_SCRIPT = "(document.querySelector('meta[name=\"ouroboros-appearance-scope\"]') || {}).content || ''"
_LINK_ID = re.compile(r"\A[A-Za-z0-9_-]{8,64}\Z")  # peer_link_store._valid_link_id, read without importing it here
_NETLOC = re.compile(r"\A(\[[0-9a-f:.]+\]|[a-z0-9.-]{1,253})(?::([0-9]{1,5}))?\Z")
_LABEL = re.compile(r"\A[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\Z")
_NUMERIC_LABEL = re.compile(r"\A(?:0x[0-9a-f]*|[0-9]+)\Z")  # a browser reads such a last label as IPv4
_SCOPE = re.compile(r"\A[0-9a-f]{16}\Z")
_visits: dict[str, "PeerVisits"] = {}
_visits_lock = threading.Lock()


class PeerUiRefused(ValueError):
    """A request this computer will not present; the message is the owner's words."""


def origin_of(url: Any) -> str:
    """``scheme://host[:port]`` of an http(s) URL in one canonical spelling, else ``""``: lowercase, default port
    dropped, IPv6 compressed in brackets; no credentials, zone, IPv4-mapped address or numeric-looking name."""
    if not isinstance(url, str) or not url.isascii() or any(ch <= " " or ch in "\\\x7f" for ch in url):
        return ""
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        return ""
    found = _NETLOC.fullmatch(parts.netloc.lower()) if parts.scheme in ("http", "https") else None
    if found is None:
        return ""
    default = 443 if parts.scheme == "https" else 80
    port = int(found.group(2)) if found.group(2) else default
    host = _host(found.group(1))
    if not host or not 1 <= port <= 65535:
        return ""
    return f"{parts.scheme}://{host}" + ("" if port == default else f":{port}")


def _host(text: str) -> str:
    if text.startswith("["):
        try:
            address = ipaddress.IPv6Address(text[1:-1])
        except ValueError:
            return ""
        return "" if address.ipv4_mapped is not None else f"[{address.compressed}]"
    try:
        return str(ipaddress.IPv4Address(text))
    except ValueError:
        labels = text.split(".")
    if not all(_LABEL.fullmatch(label) for label in labels) or _NUMERIC_LABEL.fullmatch(labels[-1]):
        return ""
    return text


def loopback_port(origin: str) -> int | None:
    """The port of an origin whose host is a loopback IP literal, else None (``localhost`` is a name)."""
    parts = urllib.parse.urlsplit(origin)
    try:
        if parts.hostname and ipaddress.ip_address(parts.hostname).is_loopback:
            return parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError:
        pass
    return None


def ui_origin(text: Any) -> str:
    """TEXT as the canonical origin of an installation's interface when it is exactly such a root, else ``""``:
    ``https://`` any host, ``http://`` only on a loopback IP literal; no path, query, fragment or credentials."""
    origin = origin_of(text)
    if not origin or "?" in text or "#" in text or urllib.parse.urlsplit(text).path not in ("", "/"):
        return ""
    return origin if origin.startswith("https://") or loopback_port(origin) is not None else ""


def appearance_scope_of(install_id: str) -> str:
    """The appearance scope an installation's pages declare (``server_web.appearance_scope`` of its identity)."""
    return hashlib.sha256(f"ouroboros appearance scope\0{install_id}".encode()).hexdigest()[:16] if install_id else ""


def scope_mismatch(expected: str, seen: Any) -> bool:
    """True only when the document declared another installation's scope; a page without one proves nothing."""
    return bool(_SCOPE.fullmatch(expected or "")) and isinstance(seen, str) and bool(_SCOPE.fullmatch(seen)) \
        and seen != expected


def is_home(url: Any, visit: dict) -> bool:
    """The guest's own Home face: exactly ``home_url``'s top-level GET, which returns to this installation."""
    if origin_of(url) != visit.get("origin"):
        return False
    parts = urllib.parse.urlsplit(url)
    return parts.path == "/" and parts.query == HOME_QUERY and "#" not in url


def guest_navigation(url: Any, visit: dict, *, main_frame: bool, link: bool) -> str:
    """A guest's navigation request: ``"home"`` (its Home face), ``"allow"`` (its own origin), ``"browser"`` (the
    owner's click on an http(s) link elsewhere: the default browser opens it), or ``"block"``."""
    text = url if isinstance(url, str) else ""
    if main_frame and is_home(text, visit):
        return "home"
    if origin_of(text) == visit.get("origin"):
        return "allow"
    if not main_frame and (text in ("about:blank", "about:srcdoc") or text.startswith(f"blob:{visit.get('origin')}/")):
        return "allow"
    return "browser" if main_frame and link and origin_of(text) else "block"


def guest_download(url: Any, visit: dict) -> bool:
    """Downloads are from the visit's origin, including Files' fetch followed by a same-origin blob."""
    return isinstance(url, str) and origin_of(url.removeprefix("blob:")) == visit["origin"]


def guest_popup(url: str, visit: dict, *, gesture: bool) -> None:
    """A new-window request never navigates the guest or acts as Home. Only hand off an engine-approved click."""
    if gesture and origin_of(url) and not is_home(url, visit):
        browse_guest_link(visit, url)


def browse_guest_link(visit: dict, url: str) -> None:
    """Hand a classified user click to the launcher's detached browser opener."""
    if (open_external := visit.get("open_external")) is not None:
        try:
            open_external(url)
        except Exception:
            log.warning("The guest link could not be handed to the browser.", exc_info=True)


def visibility_script(*, away: bool, main: bool = False) -> str:
    detail = {"away": away, "main": True} if main else {"away": away}
    return (f"window.__ouroPeerAway = {json.dumps(away)}; "
            f"window.dispatchEvent(new CustomEvent({json.dumps(VISIBILITY_EVENT)}, {{detail: {json.dumps(detail)}}}))")


@dataclass(eq=False)
class GuestDeparture:
    # One object per presentation: an old renderer completion cannot clear a newer visit's guard.
    safe: bool | None = True  # empty until the presenter has a document it is keeping


def guest_returned(visit: dict, on_home: Callable[[], None], evaluate: Callable | None, *, navigating: bool = False,
                   document: Callable | None = None) -> None:
    """After the native swap, publish Home first. A missing/failed boolean never grants replacement."""
    departure = visit.get("departure")
    if departure is not None:
        departure.safe = True if evaluate is None else None
    on_home()
    if evaluate is not None:
        expected = document() if document is not None else None

        def observed(answer: Any) -> None:
            if (departure is not None and departure.safe is None and isinstance(answer, bool)
                    and (document is None or document() == expected)):
                departure.safe = answer

        try:
            script = visibility_script(away=True)
            if navigating:
                # A provisional load can still answer from the outgoing document; it cannot release its replacement.
                evaluate(script, None)
                return
            evaluate(script + "; (() => {"
                     "const event = new CustomEvent('ouro-peer-can-leave', {cancelable:true, detail:{}});"
                     "return window.dispatchEvent(event) && event.detail.safe === true;"
                     "})()", observed)
        except Exception:
            log.debug("The hidden peer's work could not be observed.", exc_info=True)


def discard_guest(visit: dict) -> None:
    """The presenter observed that no live document remains to preserve."""
    if (departure := visit.get("departure")) is not None:
        departure.safe = True


def hold_guest(visit: dict) -> None:
    """A retained document started to change; the previous page cannot attest the replacement."""
    if (departure := visit.get("departure")) is not None:
        departure.safe = None


def verified_link(root: Any, link_id: Any, peer_install_id: Any) -> tuple[dict, str]:
    """The link row and this installation's id, read now; ``PeerUiRefused`` when the link may not be visited."""
    from ouroboros.install_identity import recorded_id
    from ouroboros.peer_link_store import PeerLinkError, read_registry

    if not isinstance(link_id, str) or not _LINK_ID.fullmatch(link_id) or not isinstance(peer_install_id, str) \
            or not peer_install_id or len(peer_install_id) > 300:
        raise PeerUiRefused("This link is not known on this computer.")
    try:
        row = read_registry(root)["links"].get(link_id)
    except PeerLinkError:
        raise PeerUiRefused("The links on this computer cannot be read now.") from None
    if not isinstance(row, dict) or row.get("revoked_at"):
        raise PeerUiRefused("This link is not active on this computer.")
    if row.get("remote_unknown_at"):
        raise PeerUiRefused("The other Ouroboros no longer knows this link. Introduce the installations again.")
    if not row.get("code_confirmed_at"):
        raise PeerUiRefused("Confirm this link's code first.")
    if row.get("peer_install_id") != peer_install_id:
        raise PeerUiRefused("This link leads to another installation.")
    own = recorded_id(root)
    if not own or own == peer_install_id or row.get("own_install_id") != own:
        raise PeerUiRefused("This link does not lead from this installation to another one.")
    return row, own


def build_visit(*, own_install_id: str, link_id: str, peer_install_id: str, origin: str, label: str, data_dir: Any,
                zoom: float = 1.0, dark: bool = False) -> dict:
    """The presenter's ``visit`` (module docstring); ``key`` names this guest's storage and nothing else."""
    if not _LINK_ID.fullmatch(link_id or ""):
        raise ValueError("not a link id")
    key = hashlib.sha256("\0".join(("ouroboros peer ui", own_install_id, link_id, peer_install_id, origin))
                         .encode()).hexdigest()
    host = urllib.parse.urlsplit(origin).hostname or origin
    return {"url": f"{origin}/?_ouro_visit={urllib.parse.quote(link_id, safe='')}&_ouro_guest=1", "origin": origin,
            "label": " ".join(str(label or "").split())[:80] or host, "key": key, "home_url": f"{origin}/?{HOME_QUERY}",
            "scope": appearance_scope_of(peer_install_id),
            "storage_dir": str(pathlib.Path(data_dir) / "state" / "peer_links" / link_id / "ui" / key[:32]),
            "zoom": float(zoom) if 0.25 <= float(zoom) <= 5 else 1.0, "dark": bool(dark)}


def presenter() -> Any:
    """This platform's presenter module, or None where the app cannot show another installation."""
    try:
        if sys.platform == "darwin":
            from ouroboros import launcher_peer_mac as module
        elif sys.platform == "win32":
            from ouroboros import launcher_peer_windows as module
        elif sys.platform.startswith("linux"):
            from ouroboros import launcher_peer_linux as module
        else:
            return None
    except Exception:
        log.warning("This platform's presenter for another installation is unavailable.", exc_info=True)
        return None
    return module


def _refused(error: str) -> dict:
    return {"ok": False, "error": error}


class PeerVisits:
    """One window's visits, one at a time: the checks, the hand-over to the presenter, and the local page's
    ``away`` state, sent again after each of its loads while a guest is shown."""

    def __init__(self, background: Any, window: Any, *, data_dir: Any = None,
                 present: Callable[[], Any] = presenter) -> None:
        self._background, self._window, self._data_dir, self._presenter = background, window, data_dir, present
        self._lock = threading.RLock()  # order native scheduling, never hold while running page JS
        self._telling = threading.Lock()  # one page dispatch at a time, each with the state current when it runs
        self._active = None  # the presenter that took this visit, until it returns to the primary
        self._warm: tuple[str, GuestDeparture] | None = None
        self._replacement = None
        self._after_home = None
        self._waiting_home = False
        self._closed = False
        self._renderer_detached = False
        window.events.loaded += self._loaded
        window.events.closed += self._close

    @property
    def away(self) -> bool:
        return self._active is not None

    def open(self, link_id: Any, peer_install_id: Any, origin: Any, confirm_replace: bool = False) -> dict:
        """The bridge call (``PeerVisitApi.open_peer_ui``), on pywebview's call thread."""
        background = self._background
        stop_latches = (getattr(background, "panic", None), getattr(background, "shutdown", None))

        def local_unavailable() -> str:
            if self._closed or any(latch is not None and latch.is_set() for latch in stop_latches):
                return "Ouroboros is stopping on this computer."
            if self._renderer_detached:
                return "This window cannot show another installation now."
            return "Ouroboros stopped on this computer." if getattr(background, "stopped", "") else ""

        if error := local_unavailable():
            return _refused(error)
        module = self._presenter()
        if module is None:
            return _refused("This app cannot show another installation here.")
        try:
            port = int(background.read_port() or 0)
        except (TypeError, ValueError, OSError):
            port = 0
        page = origin_of(self._window.get_current_url() or "")
        if not port or not page.startswith("http://") or loopback_port(page) != port:
            return _refused("Only this installation's own page can open another one.")
        canonical = ui_origin(origin)
        if not canonical:
            return _refused("Enter the other installation's address as https://host or http://127.0.0.1:port.")
        if loopback_port(canonical) == port:
            return _refused("That address is this installation.")
        try:
            row, own = verified_link(self._root(), link_id, peer_install_id)
        except PeerUiRefused as exc:
            return _refused(str(exc))
        visit = build_visit(own_install_id=own, link_id=link_id, peer_install_id=peer_install_id, origin=canonical,
                            label=str(row.get("peer_label") or ""), data_dir=self._root(), zoom=self._zoom(),
                            dark=self._dark())
        with self._lock:
            if error := local_unavailable():
                return _refused(error)
            if self.away:
                return _refused("Another installation is already open in this window.")
            previous = self._warm
            key = visit["key"]
            if previous is not None and previous[0] != key and previous[1].safe is not True:
                offer = previous[1], key
                if confirm_replace is not True or self._replacement != offer:
                    self._replacement = offer
                    return {"ok": False, "confirm_replace": True}
            self._replacement = None
            departure = visit["departure"] = GuestDeparture()
            visit["open_external"] = getattr(background, "open_external", None)
            self._warm = key, departure

            def home(*, detached: bool = False) -> None:
                self._home(home, detached=detached)

            self._active = module, home
            try:
                answer = module.present(self._window, visit, home, self._panic)
            except Exception:
                log.warning("The presenter refused a visit to %s.", canonical, exc_info=True)
                answer = None
            if not isinstance(answer, dict) or answer.get("ok") is not True:
                if self.away:
                    self._active = None
                self._warm = previous  # no UI work was accepted; the previous page is unchanged
                error = answer.get("error") if isinstance(answer, dict) else ""
                return _refused(str(error or "This window could not show that installation."))
            if self.away:  # an immediate native failure may already have called on_home
                self._tell_page()
        return {"ok": True}

    def leave(self, after_home: Callable[[], None] | None = None, *, after_visibility: bool = True,
              terminal: bool = False) -> bool:
        """Queue native Home; a terminal replacement outranks notifications and Help for the departing page."""
        with self._lock:
            if self._active is None:
                return False
            if after_home is not None and (terminal or self._after_home is None or not self._after_home[2]):
                self._after_home = after_home, after_visibility, terminal
            if self._waiting_home:
                return True
            self._waiting_home = True
            module, home = self._active
            try:
                module.leave(self._window, expected=home)
            except Exception:
                self._after_home = None
                self._waiting_home = False
                log.warning("Could not return from another installation.", exc_info=True)
                return False
            return True

    def _root(self) -> Any:
        if self._data_dir is not None:
            return self._data_dir
        from ouroboros.config import DATA_DIR

        return DATA_DIR

    def _zoom(self) -> float:
        try:
            info = self._background.zoom.info()
            return int(info["percent"]) / 100 if info.get("supported") else 1.0
        except Exception:
            return 1.0

    def _dark(self) -> bool:
        try:  # the theme the local page painted: the guest's room starts in the same one
            return self._window.evaluate_js("document.documentElement.getAttribute('data-theme')") == "dark"
        except Exception:
            return False

    def _panic(self) -> None:
        self._background.request_panic(PANIC_INGRESS)

    def _home(self, home: Callable, *, detached: bool = False) -> None:
        with self._lock:
            if self._active is None or self._active[1] is not home:
                return
            self._active = None
            self._renderer_detached = detached
            self._waiting_home = False
            (after_home, after_visibility, terminal), self._after_home = self._after_home or (None, False, False), None
        if not (detached or terminal):
            self._tell_page(after_home if after_visibility else None)
        if after_home is not None and not after_visibility:
            after_home()

    def _close(self) -> None:
        with self._lock:
            self._closed = True
            self._active = self._warm = self._replacement = self._after_home = None
        with _visits_lock:
            if _visits.get(self._window.uid) is self:
                _visits.pop(self._window.uid)
        self._window.events.loaded -= self._loaded
        self._window.events.closed -= self._close

    def _loaded(self) -> None:
        if self.away:
            self._tell_page()

    def _tell_page(self, after: Callable[[], None] | None = None) -> None:
        """Dispatch ``ouro-peer-visibility`` on the local page from a worker: pywebview waits for the script."""
        def run() -> None:
            with self._telling:
                try:
                    if self._closed or self._renderer_detached:
                        return
                    self._window.run_js(visibility_script(away=self.away))
                except Exception:
                    log.debug("The local page was not told it is %s.", "hidden" if self.away else "shown",
                              exc_info=True)
            if after is not None:
                after()

        threading.Thread(target=run, name="ouroboros-peer-visibility", daemon=True).start()


def visits_of(background: Any) -> PeerVisits | None:
    """The background's window's visits, created at the first request; None without a window."""
    window = getattr(background, "window", None)
    if window is None:
        return None
    with _visits_lock:
        visits = _visits.get(window.uid)
        if visits is None:
            visits = _visits[window.uid] = PeerVisits(background, window)
        return visits


def _window_visits(window: Any) -> PeerVisits | None:
    with _visits_lock:
        return _visits.get(getattr(window, "uid", None))


def guest_is_shown(window: Any) -> bool:
    visits = _window_visits(window)
    return visits is not None and visits.away


def leave_visit(window: Any, after_home: Callable[[], None] | None = None, *, after_visibility: bool = True,
                terminal: bool = False) -> bool:
    """Return from a shown guest, if any; Help needs no renderer confirmation, notifications use the local page."""
    visits = _window_visits(window)
    return visits is not None and visits.leave(after_home, after_visibility=after_visibility, terminal=terminal)


class PeerVisitApi:
    """``DesktopApi``'s door to a linked installation's own interface (module docstring); the inheriting class
    sets ``_background``."""

    def open_peer_ui(self, link_id: str = "", peer_install_id: str = "", origin: str = "",
                     confirm_replace: bool = False) -> dict:
        """Show that installation's own UI in this window; ``ok`` means the presentation was accepted, never that
        the other installation answered or signed the owner in."""
        visits = visits_of(getattr(self, "_background", None))
        if visits is None:
            return _refused("This app cannot show another installation here.")
        return visits.open(link_id, peer_install_id, origin, confirm_replace)
