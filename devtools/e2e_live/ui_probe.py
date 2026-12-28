"""Minimal real-browser client of the live E2E stand, resolved typed.

``resolve_ui_client`` prefers the suite's own ``tests.system_e2e.interfaces.PlaywrightUIClient``
when that lane has landed an implementation with this surface (open/goto/color_scheme/
computed_property/send_chat/screenshot/rebind/close); otherwise the built-in ``UIProbe`` below runs headless
Chromium against the lane's ``IsolatedServer``. Every unavailability is a TYPED reason recorded
in the lane result (``ui_unavailable:<why>``) — never a silently passed acceptance check.

The browser is opened at USE time, through ``GuardedUI``: the v7.0.0-rc.14 paid run opened it at
lane start, and after a 10-23 minute self-mod absorb wait the first ``goto`` met a dead target
(``TargetClosedError``) that escaped the scenario and turned a lane with complete task-side checks
into ``infra_error``. A Playwright failure is now a typed ``ui_unavailable:<ExceptionType>`` reason
on the UI checks alone.
"""
from __future__ import annotations

import pathlib
from typing import Any, Callable

REPO = pathlib.Path(__file__).resolve().parents[2]
UI_METHODS = ("open", "goto", "color_scheme", "computed_property", "send_chat", "screenshot", "rebind", "close")
SCREENSHOT_SETTLE_MS = 10_000


class UIProbe:
    """Headless Chromium over one lane's web UI."""

    def __init__(self, base_url: str) -> None:
        self.base_url = str(base_url).rstrip("/")
        self._pw = None
        self._browser = None
        self.page = None

    def open(self) -> "UIProbe":
        from playwright.sync_api import sync_playwright

        # Read the core's guard as a file: importing browser.py can set PLAYWRIGHT_BROWSERS_PATH.
        quiet = (REPO / "ouroboros/tools/browser_quiet.js").read_text(encoding="utf-8").strip()
        if not quiet:
            raise RuntimeError("Empty browser_quiet.js")
        self._pw = sync_playwright().start()
        try:
            self._browser = self._pw.chromium.launch(headless=True, args=["--disable-audio-output", "--mute-audio"])
            context = self._browser.new_context(viewport={"width": 1280, "height": 900})
            context.add_init_script(f'{quiet}("chromium")')
            self.page = context.new_page()
        except Exception:
            self.close()
            raise
        return self

    def rebind(self, base_url: str) -> None:
        """A restarted lane server listens on new ports; the page stays open."""
        self.base_url = str(base_url).rstrip("/")

    def goto(self, path: str = "/", *, ready_selector: str = "#chat-input") -> None:
        self.page.goto(self.base_url + path, wait_until="domcontentloaded", timeout=60_000)
        self.page.wait_for_selector(ready_selector, timeout=60_000)

    def color_scheme(self, scheme: str) -> None:
        """The device appearance this page's next documents see: what a client with no saved choice follows (System)."""
        self.page.emulate_media(color_scheme=scheme)

    def computed_property(self, selector: str, prop: str) -> str:
        return str(self.page.evaluate(
            "([sel, prop]) => getComputedStyle(document.querySelector(sel)).getPropertyValue(prop)",
            [selector, prop]))

    def send_chat(self, text: str, *, swarm: bool = False) -> None:
        """The owner's send path: when asked, put this room's Subagents capsule on Swarm first (a setting of the
        room, saved before the send and kept after it), then send."""
        if swarm:
            self.page.click("#chat-subagents-mode .chat-subagents-head")
            self.page.click('#chat-subagents-mode .chat-seg[data-mode="swarm"]')
            self.page.wait_for_selector('#chat-subagents-mode[data-mode="swarm"][data-disabled="false"]', timeout=30_000)
            self.page.keyboard.press("Escape")
        self.page.fill("#chat-input", text)
        self.page.click("#chat-send")

    def screenshot(self, path: pathlib.Path) -> None:
        """A shot of the page, not of its first frame (SM1_a1 of 2026-11-03 captured `Connecting…`). The wait is bounded
        and no gate: a page that keeps polling is shot as it stands; a dead one still raises for ``GuardedUI`` to type."""
        from playwright.sync_api import TimeoutError as PlaywrightTimeout

        pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
        try:
            self.page.wait_for_load_state("networkidle", timeout=SCREENSHOT_SETTLE_MS)
        except PlaywrightTimeout:
            pass
        self.page.screenshot(path=str(path), full_page=True)

    def close(self) -> None:
        # Thread affinity: Playwright's sync API binds the browser to the thread that opened it; a
        # close() from another thread raises ("cannot switch to a different thread"), is swallowed
        # below, and LEAKS the whole browser tree. Open, use and close on the lane thread only.
        for closer in (getattr(self._browser, "close", None), getattr(self._pw, "stop", None)):
            try:
                if closer is not None:
                    closer()
            except Exception:  # noqa: BLE001 - teardown must not mask the lane verdict
                pass


class GuardedUI:
    """The lane's view of an OPEN client. A failure of any browser call — a closed target, a dead
    browser, a timeout — becomes ``ui_unavailable:<ExceptionType>`` handed to ``on_unavailable``
    (the lane records it as the reason of its UI checks) and every later call is a no-op returning
    None; the exception never escapes into the scenario, whose other checks stay recorded."""

    def __init__(self, client: Any, on_unavailable: Callable[[str, str], None]) -> None:
        self.client = client
        self.reason = ""
        self._closed = False
        self._on_unavailable = on_unavailable

    def _call(self, name: str, *args: Any, **kwargs: Any) -> Any:
        if self.reason:
            return None
        try:
            return getattr(self.client, name)(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - a browser failure is a typed reason, never a lost lane
            self.reason = f"ui_unavailable:{type(exc).__name__}"
            self._on_unavailable(self.reason, f"{type(exc).__name__}: {exc}"[:300])
            self.close()
            return None

    def goto(self, path: str = "/", *, ready_selector: str | None = None) -> None:
        self._call("goto", path, **({"ready_selector": ready_selector} if ready_selector else {}))

    def color_scheme(self, scheme: str) -> None:
        self._call("color_scheme", scheme)

    def computed_property(self, selector: str, prop: str) -> str | None:
        return self._call("computed_property", selector, prop)

    def send_chat(self, text: str, *, swarm: bool = False) -> None:
        self._call("send_chat", text, swarm=swarm)

    def screenshot(self, path: pathlib.Path) -> None:
        self._call("screenshot", path)

    def rebind(self, base_url: str) -> None:
        self._call("rebind", base_url)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.client.close()
        except Exception:  # noqa: BLE001 - teardown of a possibly dead browser must not mask the verdict
            pass


def _suite_client(base_url: str):
    """The suite's ``PlaywrightUIClient`` when landed with this surface, else None."""
    try:
        from tests.system_e2e.interfaces import PlaywrightUIClient
    except ImportError:
        return None
    if not all(callable(getattr(PlaywrightUIClient, name, None)) for name in UI_METHODS):
        return None
    try:
        return PlaywrightUIClient(base_url)
    except NotImplementedError:
        return None


def resolve_ui_client(base_url: str) -> tuple[object | None, str]:
    """``(client, "")`` with the client OPEN, or ``(None, "ui_unavailable:<reason>")``."""
    client = _suite_client(base_url)
    if client is None:
        try:
            import playwright.sync_api  # noqa: F401 - availability probe
        except ImportError:
            return None, "ui_unavailable:playwright_not_installed"
        client = UIProbe(base_url)
    try:
        client.open()
    except Exception as exc:  # noqa: BLE001 - a missing browser binary is a typed reason, not a crash
        text = str(exc)
        reason = "browser_missing" if ("Executable doesn't exist" in text or "playwright install" in text.lower()) \
            else f"{type(exc).__name__}"
        return None, f"ui_unavailable:{reason}"
    return client, ""
