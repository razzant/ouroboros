"""Worker custody for a transient view and owner control of a task's existing tab."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import pathlib
import secrets
import threading
import time
import weakref
from types import SimpleNamespace

from ouroboros.browser_view_transport import MAX_FRAME
from ouroboros.tools import browser_session

log = logging.getLogger(__name__)
OWNED = "The owner is controlling the task browser. Try again after they return control."
LEASE_SECONDS = 8
_OPERATION_WAIT = 8
KEYS = frozenset({"Backspace", "Delete", "Enter", "Tab", "Shift+Tab", "Escape", "ArrowUp",
                  "ArrowDown", "ArrowLeft", "ArrowRight", "Home", "End", "PageUp",
                  "PageDown", "ControlOrMeta+a"})


class Control:
    def __init__(self):
        self.lock = threading.Lock()
        self.agent_calls = 0
        self.viewer = ""
        self.lease = ""
        self.expires = 0.0
        self.sequence = 0
        self.input_pending = False

    def expire(self):
        if self.expires <= time.monotonic():
            self.clear()

    def clear(self):
        self.viewer = self.lease = ""
        self.expires = 0.0

    def renew(self):
        self.expires = time.monotonic() + LEASE_SECONDS


_registry_lock = threading.Lock()
_contexts: weakref.WeakValueDictionary = weakref.WeakValueDictionary()


def control(ctx):
    with _registry_lock:
        if not hasattr(ctx, "_browser_control"):
            ctx._browser_control = Control()
        return ctx._browser_control


def discover(ctx):
    if getattr(ctx, "task_lifecycle_bound", False) and ctx.task_id and ctx.current_chat_id is not None:
        with _registry_lock:
            _contexts[str(ctx.task_id)] = ctx


def detach(ctx):
    state = control(ctx)
    with state.lock:
        state.clear()


@contextlib.contextmanager
def agent_call(ctx):
    state = control(ctx)
    with state.lock:
        state.expire()
        admitted = not (state.lease or state.input_pending)
        if admitted:
            state.agent_calls += 1
    try:
        yield admitted
    finally:
        if admitted:
            with state.lock:
                state.agent_calls -= 1


def request(task_id, room, viewer, message):
    with _registry_lock:
        ctx = _contexts.get(task_id)
    if ctx is None or ctx.current_chat_id != room:
        return {"state": "unavailable"}, b""
    generation = ctx.browser_state
    if generation.page is None:
        return {"state": "unavailable"}, b""
    owner = browser_session.owner_of(generation)
    is_input = message.get("op") == "input"

    async def bounded_operation():
        return await asyncio.wait_for(operate(ctx, generation, owner, viewer, message), _OPERATION_WAIT)

    try:
        return owner.run(bounded_operation(), clean=True, active=False)
    except TimeoutError:
        return {"state": "input_unknown" if is_input else "busy"}, b""
    except browser_session.BrowserSessionClosed:
        return {"state": "input_unknown" if is_input else "unavailable"}, b""
    except Exception as exc:
        # Page/transport errors may quote page content and input. Only the type is diagnostic.
        log.debug("Browser view operation failed (%s)", type(exc).__name__)
        return {"state": "input_unknown" if is_input else "unavailable"}, b""


def authority(ctx):
    """The same strict task fences as between-call requests, including a graceful Stop."""
    from ouroboros import owner_pause
    from ouroboros._usage_wait import ACQUISITION_SLICE_SEC
    from ouroboros.cancel_intents import cancel_pending
    from ouroboros.store import acquisition_budget

    root, tree, task = owner_pause._member_coordinates(ctx)
    if not (root and tree and task):
        return None
    with acquisition_budget(ACQUISITION_SLICE_SEC):
        if (pathlib.Path(root) / "state" / "panic_stop.flag").exists():
            return None
        before = owner_pause.read_fence(root, tree)
        if before.get("state") == "unknown" or browser_session._idle_admission(ctx):
            return None
        if cancel_pending(root, task, strict=True):
            return None
        after = owner_pause.read_fence(root, tree)
        if after == before:
            return int(after.get("generation") or 0)
    return None


def identity(ctx, generation):
    from ouroboros.safety_gates import browser_document_identity

    page = generation.page
    if page is None or page.is_closed() or ctx.browser_state is not generation:
        return {}
    return {**browser_document_identity(SimpleNamespace(browser_state=generation)),
            "navigation": generation.view_navigation}


def navigation_targets(page, generation):
    from ouroboros.tools.browser import _observed_navigation_targets

    return tuple(dict.fromkeys((*_observed_navigation_targets(page, generation),
                                *(frame.url for frame in getattr(page, "frames", ())))))


async def navigation_allowed(ctx, owner, targets):
    from ouroboros.tools.browser import _first_url_block, _readonly_subagent

    return not await owner.decide(_first_url_block, targets, ctx, _readonly_subagent(ctx), between_calls=True)


async def operate(ctx, generation, owner, viewer, message):
    page = generation.page
    state = control(ctx)
    if not hasattr(generation, "view_lock"):
        generation.view_lock = asyncio.Lock()
    async with generation.view_lock:
        operation = message.get("op")
        if operation == "disconnect":
            with state.lock:
                if state.viewer == viewer:
                    state.clear()
            return {"state": "released"}, b""
        fence = await owner.decide(authority, ctx, between_calls=True)
        document = identity(ctx, generation)
        if not document:
            return {"state": "unavailable"}, b""
        with state.lock:
            state.expire()
            if fence is None or getattr(generation, "view_fence", None) != fence:
                state.clear()
            generation.view_fence = fence
        if fence is None:
            return {"state": "unavailable"}, b""
        targets = navigation_targets(page, generation)

        def still_current():
            return identity(ctx, generation) == document and navigation_targets(page, generation) == targets

        async def check_navigation():
            if not await navigation_allowed(ctx, owner, targets):
                return "unavailable"
            if not still_current():
                return "stale"
            return ""

        if operation != "return" and (failure := await check_navigation()):
            return {"state": failure}, b""
        if operation == "frame":
            frame = await page.screenshot(type="jpeg", quality=65, scale="css", timeout=2500)
            after = await owner.decide(authority, ctx, between_calls=True)
            if after != fence or not still_current() or len(frame) > MAX_FRAME:
                return {"state": "stale"}, b""
            if failure := await check_navigation():
                return {"state": failure}, b""
            with state.lock:
                state.expire()
                if state.viewer == viewer:
                    state.renew()
                mode = "owner" if state.viewer == viewer else "other" if state.lease else "agent"
                lease = state.lease if mode == "owner" else ""
            return {"state": "live", "mode": mode, "lease": lease, **document}, frame
        if operation != "return":
            current_fence = await owner.decide(authority, ctx, between_calls=True)
            if not still_current() or current_fence != fence:
                return {"state": "stale"}, b""
            if failure := await check_navigation():
                return {"state": failure}, b""
        with state.lock:
            state.expire()
            if operation == "return":
                if state.viewer == viewer and state.lease and message.get("lease") == state.lease:
                    state.clear()
                    return {"state": "released"}, b""
                return {"state": "stale"}, b""
            if any(message.get(key) != value for key, value in document.items()):
                return {"state": "stale"}, b""
            if operation == "take":
                if state.agent_calls or state.input_pending or (state.lease and state.viewer != viewer):
                    return {"state": "busy"}, b""
                if not state.lease:
                    state.viewer, state.lease = viewer, secrets.token_hex(16)
                    state.sequence = 0
                state.renew()
                return {"state": "taken", "lease": state.lease, **document}, b""
            if state.viewer != viewer or not state.lease or message.get("lease") != state.lease:
                return {"state": "stale"}, b""
            sequence = message.get("seq")
            if operation != "input" or type(sequence) is not int or sequence <= state.sequence:
                return {"state": "stale"}, b""
            event = message.get("event")
            if not isinstance(event, dict):
                return {"state": "invalid"}, b""
            state.sequence = sequence
            state.input_pending = True
        try:
            accepted = await apply_input(page, event, still_current)
            if not still_current():
                return {"state": "stale"}, b""
            return {"state": "accepted" if accepted else "invalid"}, b""
        except Exception as exc:
            log.debug("Browser input acknowledgement failed (%s)", type(exc).__name__)
            return {"state": "input_unknown"}, b""
        finally:
            with state.lock:
                state.input_pending = False


async def apply_input(page, event, still_current):
    """Apply a bounded input vocabulary. Page JavaScript and arbitrary Playwright calls have no wire form."""
    kind = event.get("kind")
    if kind == "text":
        text = event.get("text")
        if isinstance(text, str) and 0 < len(text) <= 1024 and all(ord(ch) >= 32 for ch in text):
            await page.keyboard.insert_text(text)
            return True
    if kind == "key":
        key = event.get("key")
        if isinstance(key, str) and key in KEYS:
            await page.keyboard.press(key)
            return True
    if kind in ("click", "scroll"):
        x, y = event.get("x"), event.get("y")
        if not all(type(value) in (int, float) and 0 <= value < 1 for value in (x, y)):
            return False
        viewport = page.viewport_size
        if not viewport:
            return False
        x, y = x * viewport["width"], y * viewport["height"]
        if kind == "click":
            await page.mouse.click(x, y)
            return True
        delta = event.get("delta")
        if type(delta) is int and abs(delta) <= 1500:
            await page.mouse.move(x, y)
            if not still_current():
                return False
            await page.mouse.wheel(0, delta)
            return True
    return False
