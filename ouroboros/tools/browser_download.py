"""Observe document navigation and capture an explicit HTTP file navigation.

Playwright has no Download-to-Request reference. Require the native goto
transition and the aborted main-frame request; associate its terminal response
with a unique download only while observed request activity permits it. An
engine may instead commit an explicit attachment as a document (Linux WebKit
downloads only types it cannot show); then goto's own response is the file.
"""
from __future__ import annotations

import asyncio
import codecs
import json
import os
import subprocess
import threading
import time
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass
from email.message import Message
from pathlib import PurePath
from urllib.parse import urlsplit

from ouroboros import artifacts
from ouroboros.task_custody import fence_publication, publication_fence
from ouroboros.tool_access import canonical_data_root, task_id_for_artifacts

DOWNLOAD_DESCRIPTION = "If this navigation starts an HTTP(S) download, retain the completed file and return its read address."


class DownloadError(Exception):
    """No readable download was published for this call."""


def navigation_deadline(timeout_ms):
    from ouroboros.model_wait import dispatch_deadline_remaining_sec

    budget = float("inf") if timeout_ms == 0 else (30000 if timeout_ms is None else timeout_ms) / 1000
    now, outer = time.monotonic(), dispatch_deadline_remaining_sec()
    # Leave room for the synchronous result handoff, not a nested model round.
    available = budget if outer is None else outer - min(0.1, max(0, outer / 10))
    return now + min(budget, available)


def goto_timeout(deadline):
    if deadline == float("inf"):
        return 0
    available = int((deadline - time.monotonic()) * 1000)
    if available < 1:  # Playwright interprets timeout=0 as unlimited.
        from playwright.async_api import TimeoutError as PlaywrightTimeoutError

        raise PlaywrightTimeoutError("Page.goto: Timeout before navigation: the call window ended.")
    return available


def _wire_url(value):
    # Strip only the fragment: preserve even a trailing empty query marker.
    return value.partition("#")[0]


def _serialize_http_url(node, value, deadline):
    """The selected Playwright driver's WHATWG parser, not code in the active page."""
    from ouroboros.platform_layer import _hidden_run

    if not node or not os.path.isabs(node):
        raise DownloadError("The requested navigation URL could not be confirmed.")
    try:
        return _hidden_run(
            [node, "-e", "const u = new (require('node:url').URL)(require('node:fs').readFileSync(0, 'utf8'));"
                         "u.hash = ''; process.stdout.write(u.href)"],
            input=value.encode("utf-8"), capture_output=True, check=True, timeout=_remaining_timeout(deadline),
            env={key: val for key, val in os.environ.items() if key.upper() in ("SYSTEMROOT", "WINDIR")},
        ).stdout.decode("utf-8")
    except subprocess.TimeoutExpired as exc:
        raise asyncio.TimeoutError from exc
    except (OSError, UnicodeError, subprocess.CalledProcessError) as exc:
        raise DownloadError("The requested navigation URL could not be confirmed.") from exc


def is_download_transition(exc):
    from playwright.async_api import Error

    return isinstance(exc, Error) and exc.message.split("\n", 1)[0] == "Page.goto: Download is starting"


def redirect_targets(request):
    targets = []
    while request is not None:
        targets.append(str(request.url))
        request = request.redirected_from
    return targets


_REQUEST_LIMIT = 1024  # Bound per-call observation, not the lifetime of the page.


def _failed_before_response(request):
    # The SDK links Response on the Request channel before reporting a failed
    # handoff. Neither a missing field nor a frame abort proves that it failed
    # without a response: the SDK sets failure at the requestfailed event.
    native = _native_request(request)
    return bool(getattr(native, "failure", None)) and getattr(native, "_response", ...) is None


def _potential_download_request(page, request):
    # Fetch/XHR and other known subresources cannot become a native Download.
    if not (request.is_navigation_request() or getattr(request, "resource_type", "") in ("", "document", "other")):
        return False
    try:
        return page is None or request.frame.page == page
    except Exception:  # Unknown frame attribution cannot exclude a potential producer.
        return True


class RequestActivity:
    """Generation-local evidence for native downloads that can outlive a call."""

    def __init__(self, events, page=None):
        self.events = events
        self.pending = {}  # Exact wire URL -> native request identities still able to explain a Download.
        self.page = page
        self.capture = None
        for name, callback in (("request", self.started), ("requestfinished", self.resolved),
                               ("requestfailed", self.failed)):
            events.on(name, callback)
        if page is not None:
            page.on("download", self.downloaded)

    def started(self, request):
        if _potential_download_request(self.page, request):
            self.pending.setdefault(_wire_url(request.url), {})[id(_native_request(request))] = request

    def failed(self, request):
        if _failed_before_response(request):
            self.resolved(request)

    def resolved(self, request):
        url = _wire_url(request.url)
        matches = self.pending.get(url)
        if matches is not None:
            matches.pop(id(_native_request(request)), None)
            if not matches:
                self.pending.pop(url)

    def downloaded(self, download):
        if self.capture is None and (request := self.single_handoff(_wire_url(download.url))) is not None:
            # Account for an already observed handoff, not file custody. The
            # context owns clicks and background downloads; never touch their bytes.
            self.resolved(request)

    def single_handoff(self, url):
        matches = self.pending.get(url, {})
        if len(matches) == 1:
            request = next(iter(matches.values()))
            # This is the local Playwright Response observed on the Request
            # channel, not request.response(), which sends another SDK query.
            if getattr(_native_request(request), "_response", None) is not None:
                return request
        return None


def watch_document(page, generation):
    """One owner for redirect facts, including between calls.

    Playwright's public `framenavigated` represents both document commits and
    same-document changes. On the pinned protocol its Frame `navigated` event
    carries `newDocument` for a replacement (also used by wait_for_navigation).
    If a binding doesn't expose this fact, keep old observations rather than
    dropping them on a possibly same-document event or an attachment response.
    """
    generation.navigations, generation.document_epoch = [], 0
    impl = getattr(page.main_frame, "_impl_obj", None)
    emitter = getattr(impl, "_event_emitter", None)
    activity = generation.download_requests = RequestActivity(getattr(page, "context", page), page)

    def commit(event):
        document = event.get("newDocument")
        if document is None:
            return
        # Both SDK bindings unwrap Channel to the same Request identity via
        # _object, but the helper module and nullable keys changed in 1.65.
        request = getattr(document.get("request"), "_object", None)
        if event.get("error"):
            if activity.capture is not None and request is not None:
                activity.capture.on_abort(request)
            return
        # Chromium can commit its internal error view for the preceding failed
        # navigation *after* the next goto starts. It has no HTTP source and
        # cannot produce this call's download; keep real document commits fenced.
        if request is not None or event.get("url") != "chrome-error://chromewebdata/":
            generation.document_epoch += 1
        generation.navigations = redirect_targets(request)

    def observe(response):
        request = response.request
        if (request.is_navigation_request() and request.redirected_from is not None
                and (emitter is None or NavigationDownload._navigation_frame(request) != page.main_frame)):
            generation.navigations.extend(redirect_targets(request))

    if emitter is not None:
        emitter.on("navigated", commit)
    page.on("response", observe)


# A page script Full reads runs only through a handle Playwright gives for the main document's own JavaScript
# context (``hold_read_document``): once that document is replaced the handle refuses, it never moves.
DOCUMENT_CHANGED = ("SAFETY_DOCUMENT_CHANGED: not run. The page loaded another document after Safety read this "
                    "script; call it again to have it read on the current page.")
DOCUMENT_UNHELD = ("SAFETY_DOCUMENT_UNAVAILABLE: not run. Safety holds no confirmed page document for this script "
                   "(no page then, or the page changed while it was taken); call it again to have it read on the "
                   "current page, or reopen the page with browse_page if this repeats.")
DOCUMENT_NONE = ("SAFETY_DOCUMENT_UNAVAILABLE: not run. No page is open for Safety to read this script on; open it with "
                 "browse_page, then call it again.")
DOCUMENT_ELSEWHERE = ("SAFETY_DOCUMENT_UNAVAILABLE: not run. The page is open in {}, and the "
                      "call asks for {}, which would close that page. The page is still open: call it without engine "
                      "and device, or open the page in that browser with browse_page first.")
DOCUMENT_LEFT = ("SAFETY_DOCUMENT_CHANGED: outcome unknown. The page loaded another document while this script was "
                 "being sent: it ran at most in the document Safety read, never in another, and was not repeated. "
                 "Inspect the page before deciding what to do next.")


@dataclass(frozen=True)
class HeldDocument:
    """What one Safety reading of a page script is about, fixed once: the main document's handle and the host's own
    facts of that document (generation token, ``document_epoch``, origin and path from Playwright's events, never
    from the page's script), all taken on the generation's loop in the step the handle arrived. The reading's facts,
    its verdict and card keys and the one run come from here and are never read again from the page or context."""
    handle: object
    generation: str
    document: int
    origin: str = ""
    path: str = ""

    @property
    def identity(self):
        return {"generation": self.generation, "document": self.document}

    @property
    def page(self):
        return {"origin": self.origin, "path": self.path} if self.origin else {}


def _call_seconds(arguments):
    try:  # the session default of the call itself (``browser._browser_action``)
        return max(int((arguments or {}).get("timeout") or 0), 30000) / 1000
    except (TypeError, ValueError):
        return 30.0


async def _hold(page, generation, seconds):
    from types import SimpleNamespace

    from ouroboros.safety_gates import browser_document_identity, browser_page_host_fact

    deadline = asyncio.get_running_loop().time() + seconds

    async def release(handle):
        with suppress(Exception):
            await asyncio.wait_for(handle.dispose(), max(0, deadline - asyncio.get_running_loop().time()))

    previous, generation._safety_document_handle = getattr(generation, "_safety_document_handle", None), None
    if previous is not None:  # an earlier reading's handle no call used (a refused or held one)
        await release(previous)
    view = SimpleNamespace(browser_state=generation)
    before = browser_document_identity(view)
    if not before or generation.page is not page or getattr(generation, "_retired", False):
        return None
    handle = await asyncio.wait_for(page.main_frame.evaluate_handle("document"),
                                    max(0, deadline - asyncio.get_running_loop().time()))
    after, fact = browser_document_identity(view), browser_page_host_fact(view)  # the answer's own step: nothing ran
    if after != before or generation.page is not page or getattr(generation, "_retired", False):
        await release(handle)
        return None
    generation._safety_document_handle = handle
    return HeldDocument(handle, after["generation"], after["document"], fact.get("origin", ""), fact.get("path", ""))


@dataclass(frozen=True)
class ReadScript:
    """What this one invocation's Safety reading is about: the script and the document it was read on (None: none was
    held). It lives on the invocation's own cell (``browser._BrowserCall``), so the reading, its verdict and card keys
    and the one run share it, while no other call of the same task can see, replace or use it."""
    value: object
    held: HeldDocument | None


def _own_call(ctx):
    from ouroboros.tools.browser import _browser_call

    call = _browser_call.get()
    return call if call is not None and call.ctx is ctx else None


def page_reading_scope(ctx, name):
    """The one cell of a ``browser_action`` around its Safety check and its handler; an outer cell of the same
    invocation (``loop_tool_execution`` pins the submitted generation) is kept. Any other call opens none."""
    from ouroboros.tools.browser import browser_call_scope

    return browser_call_scope(ctx) if name == "browser_action" and ctx is not None else nullcontext()


def bind_read_script(ctx, value=None, held=None, *, clear=False):
    if (call := _own_call(ctx)) is not None:
        call.reading = None if clear else ReadScript(value, held)


def held_document(ctx):
    """The document this invocation's reading is about, or None."""
    reading = getattr(_own_call(ctx), "reading", None)
    return reading.held if reading is not None else None


def _reading_generation(ctx):
    call = _own_call(ctx)
    return call.generation if call is not None else getattr(ctx, "browser_state", None)


def _browser_mismatch(generation, engine, device):
    from ouroboros.tools.browser import _normalize_browser_engine

    own = (getattr(generation, "_browser_engine", "") or "chromium", getattr(generation, "_browser_device", "") or "")
    asked = (_normalize_browser_engine(engine) if engine else own[0], str(device or "").strip() or own[1])
    if (asked[0], asked[1].lower()) == (own[0], own[1].lower()):
        return ""
    return DOCUMENT_ELSEWHERE.format(" ".join(filter(None, own)), " ".join(filter(None, asked)))


def prepare_script_reading(ctx, arguments):
    """Bind one confirmed document to this call, or return its refusal before a model call."""
    generation = _reading_generation(ctx)
    refusal = (DOCUMENT_NONE if getattr(generation, "page", None) is None else
               _browser_mismatch(generation, arguments.get("engine"), arguments.get("device")))
    held = None if refusal else hold_read_document(generation, arguments)
    bind_read_script(ctx, arguments.get("value"), held)
    return held, "" if held else refusal or DOCUMENT_UNHELD


def hold_read_document(generation, arguments):
    """Observe the invocation's chosen generation on its loop; a commit during the read is unconfirmed."""
    owner, page = getattr(generation, "_owner", None), getattr(generation, "page", None)
    if page is None or owner is None or not owner.started:
        return None
    try:
        return owner.run(_hold(page, generation, _call_seconds(arguments)), active=False)
    except Exception:
        return None  # nothing is held: the script will not run on this reading (``DOCUMENT_UNHELD``)


def _reads_page_scripts(ctx):
    try:  # the coverage Safety itself applies to this work (Full reads a page script before it runs)
        from ouroboros import safety

        return safety.get_safety_mode(safety.coverage_kind(getattr(ctx, "task_metadata", None))) == "full"
    except Exception:
        return True  # unknown coverage never runs a script unbound


def unread_script_refusal(ctx, call, value, engine="", device=""):
    """Why this page script cannot run on the document it was read on, said before the call opens, replaces or retires
    any browser; "" when it can, or where no reading binds it (Off, Outgoing). Asking for another engine or device
    would close the page the reading was about, so the page stays and the call says so."""
    reading, generation = call.reading, call.generation
    if ctx.browser_state is not generation or (reading is None and not _reads_page_scripts(ctx)):
        return ""  # a retired generation keeps its own refusal
    if getattr(generation, "page", None) is None:
        return DOCUMENT_NONE
    if mismatch := _browser_mismatch(generation, engine, device):
        return mismatch
    return "" if reading is not None and reading.value == value and reading.held is not None else DOCUMENT_UNHELD


async def run_on_read_document(ctx, page, generation, value, run):
    """``(kind, payload)`` of ``run(target)`` for a page script. Off and Outgoing read none: ``run(page)`` as before.
    Under Full it runs once, only through the handle of the ``HeldDocument`` its reading recorded for this very
    script, else not at all: ``not_run`` with ``DOCUMENT_UNHELD`` (no confirmed document, another script's reading,
    or a handle a later reading released) or ``DOCUMENT_CHANGED`` (a new document already seen), ``unknown`` with
    ``DOCUMENT_LEFT`` when the document goes away once the script is sent. No retry; the handle is released. Any
    other failure propagates as before."""
    call = _own_call(ctx)
    reading = getattr(call, "reading", None)
    if reading is None or reading.value != value:
        if not _reads_page_scripts(ctx):
            return "observation", str(await run(page))
        return "not_run", DOCUMENT_UNHELD
    held, call.reading = reading.held, ReadScript(value, None)  # one reading, one run
    live = held is not None and getattr(generation, "_safety_document_handle", None) is held.handle
    try:
        if not live or held.generation != getattr(generation, "_safety_generation", None):
            return "not_run", DOCUMENT_UNHELD
        if held.document != getattr(generation, "document_epoch", 0):
            return "not_run", DOCUMENT_CHANGED
        try:
            return "observation", str(await run(held.handle))
        except Exception as exc:
            left = held.document != getattr(generation, "document_epoch", 0)
            if left or "Execution context was destroyed" in str(exc):
                return "unknown", DOCUMENT_LEFT
            raise
    finally:
        if live:
            if getattr(generation, "_safety_document_handle", None) is held.handle:  # a newer reading's handle stays
                generation._safety_document_handle = None
            with suppress(Exception):
                await held.handle.dispose()


@dataclass(frozen=True)
class Candidate:
    download: object
    targets: tuple[str, ...]
    status: int
    content_type: str
    length: int | None
    request: object


def _native_request(request):
    return getattr(request, "_impl_obj", request)


class NavigationDownload:
    def __init__(self, page, url, owner, document_changed, activity=None):
        self.page, self.url, self.owner = page, url, owner
        self.document_changed = document_changed
        self.available = urlsplit(url).scheme in ("http", "https") and callable(getattr(page, "on", None))
        self.activity = activity
        self.root = None
        self.aborted = {}  # Native identities; a prior abort can precede requestfailed.
        self.responses = {}  # Native Request identity -> terminal Response.
        self.response_conflicts = set()
        self.requests = {}   # Exact wire URL -> observed Request identities for this navigation window.
        self.downloads = {}  # Exact wire URL -> Download(s); unrelated arrivals are not touched.
        self.accounted = {}  # Single producer at event arrival; settle only when the window ends.
        self.event_count = 0
        self.ambiguous = False
        self.selected = None
        self.invalidated = False
        self.changed = asyncio.Event()

    @contextmanager
    def observe(self):
        if not self.available:
            yield
            return
        activity = self.activity
        events = activity.events if activity is not None else self.page
        if activity is not None:
            self.ambiguous = activity.capture is not None
            if activity.capture is None:
                activity.capture = self
            else:
                activity.capture.ambiguous = activity.capture.invalidated = True
                activity.capture.changed.set()
        listeners = ((events, "request", self.on_request), (self.page, "response", self.on_response),
                     (self.page, "download", self.on_download))
        for source, event, callback in listeners:
            source.on(event, callback)
        try:
            yield
        finally:
            for source, event, callback in listeners:
                source.remove_listener(event, callback)
            if activity is not None and activity.capture is self:
                activity.capture = None
                for url, request in self.accounted.items():
                    pending = activity.pending.get(url, {})
                    if len(self.downloads[url]) == 1 and pending.keys() == {id(_native_request(request))}:
                        activity.resolved(request)

    @staticmethod
    def _navigation_frame(request):
        try:
            return request.frame if request.is_navigation_request() else None
        except Exception:  # Playwright may not know a frame for a request yet.
            return None

    def _new_event(self):
        self.event_count += 1
        self.ambiguous |= self.owner.commands != 1 or self.event_count > _REQUEST_LIMIT
        if self.ambiguous:
            self.invalidated = True
            self.changed.set()
        return not self.ambiguous

    def on_request(self, request):
        if not _potential_download_request(self.page, request) or not self._new_event():
            return
        final = _wire_url(request.url)
        self.requests.setdefault(final, {})[id(_native_request(request))] = request
        if self.selected is not None and final == _wire_url(self.selected.targets[-1]):
            self.invalidated = True
        if self._navigation_frame(request) == self.page.main_frame and request.redirected_from is None:
            self.ambiguous |= self.root is not None and self.root is not request
            self.invalidated |= self.ambiguous
            self.root = request
            self.changed.set()

    def _retired_prior_abort(self, key, request):
        return (_failed_before_response(request) and key not in self.responses
                and key not in self.requests.get(_wire_url(request.url), {}))

    def on_abort(self, request):
        if self._new_event():
            identity = _native_request(request)
            key = id(identity)
            self.aborted[key] = identity
            if (self.selected is not None and identity is not _native_request(self.selected.request)
                    and not self._retired_prior_abort(key, identity)):
                self.invalidated = True
            self.changed.set()

    def on_response(self, response):
        request = response.request
        # A redirect response is never the downloaded body, even before the
        # next Request has been delivered or a chain revisits the final URL.
        if (self._navigation_frame(request) != self.page.main_frame
                or (300 <= response.status < 400 and response.headers.get("location"))
                or not self._new_event()):
            return
        key = id(_native_request(request))
        first = self.responses.setdefault(key, response)
        # WebKit can emit the same terminal metadata more than once.
        if first is not response and self._metadata(first) != self._metadata(response):
            self.response_conflicts.add(key)
            self.invalidated |= key in self.aborted
        self.changed.set()

    def on_download(self, download):
        if self._new_event():
            final = _wire_url(download.url)
            self.downloads.setdefault(final, []).append(download)
            if self.activity is not None and (request := self.activity.single_handoff(final)) is not None:
                self.accounted[final] = request
            if self.selected is not None and final == _wire_url(self.selected.targets[-1]):
                self.invalidated = True
            self.changed.set()

    @staticmethod
    def _request_chain(request):
        chain = []
        while request is not None:
            chain.append(request)
            request = request.redirected_from
        return tuple(reversed(chain))

    def candidate(self):
        if self.document_changed() or self.ambiguous or self.owner.commands != 1:
            raise DownloadError("Ambiguous download: no one uncommitted main-page navigation owns it.")
        aborts = [key for key, request in self.aborted.items() if not self._retired_prior_abort(key, request)]
        if len(aborts) > 1:
            raise DownloadError("Ambiguous download: no one uncommitted main-page navigation owns it.")
        if not self.root or not aborts or not self.downloads:
            return None
        if self.root.method != "GET":
            raise DownloadError("The download did not belong to the requested GET navigation.")
        key, = aborts
        response = self.responses.get(key)
        if response is None or getattr(response.request, "redirected_to", None) is not None:
            return None
        if key in self.response_conflicts:
            raise DownloadError("Ambiguous download: the navigation response metadata disagrees.")
        chain = self._request_chain(response.request)
        if chain[0] is not self.root:
            return None
        targets = tuple(request.url for request in chain)
        final = _wire_url(targets[-1])
        matching = self.downloads.get(final, ())
        if not matching:
            return None
        expected = {id(_native_request(req)) for req in chain if _wire_url(req.url) == final}
        unresolved = self.activity is not None and bool(self.activity.pending.get(final, {}).keys() - expected)
        if len(matching) != 1 or unresolved or self.requests.get(final, {}).keys() != expected:
            raise DownloadError("Ambiguous download: multiple or unresolved requests match the same URL.")
        return Candidate(matching[0], targets, *self._metadata(response), request=response.request)

    @staticmethod
    def _metadata(response):
        headers = response.headers
        length = headers.get("content-length", "")
        encoding = headers.get("content-encoding", "identity").lower()
        measured = (int(length) if len(length) <= 20 and length.isascii() and length.isdecimal()
                    and encoding == "identity" else None)
        return response.status, headers.get("content-type", ""), measured

    async def wait(self, deadline):
        while True:
            self.changed.clear()
            if candidate := self.candidate():
                return candidate
            try:
                await _within(deadline, self.changed.wait)
            except asyncio.TimeoutError as exc:
                raise DownloadError("The navigation's download could not be confirmed before its deadline.") from exc


def remaining(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise asyncio.TimeoutError
    return seconds


async def _within(deadline, function, *args):
    timeout = _remaining_timeout(deadline)  # Avoid creating an unawaited coroutine after expiry.
    return await asyncio.wait_for(function(*args), timeout)


def _remaining_timeout(deadline):
    return None if deadline == float("inf") else remaining(deadline)


async def _dispose(download, complete):
    # Cleanup belongs to this generation and must not extend the call's wait.
    # Do not delete if cancellation is unconfirmed; the context owns leftovers.
    from ouroboros.tools.browser_session import _CLOSE_STEP_SEC

    try:
        if not complete:
            await asyncio.wait_for(download.cancel(), _CLOSE_STEP_SEC)
        await asyncio.wait_for(download.delete(), _CLOSE_STEP_SEC)
    except Exception:
        pass


async def capture_file(ctx, generation, observation, deadline, readonly, decide):
    candidate, complete = None, False
    revoked = threading.Event()

    def is_current():
        return (ctx.browser_state is generation and not revoked.is_set()
                and not observation.invalidated and not observation.document_changed())

    try:
        proposed = await observation.wait(deadline)
        request_url = _wire_url(proposed.targets[0])
        if request_url != _wire_url(observation.url):
            driver = getattr(generation, "_pw_driver", None)
            normalized = await _within(deadline, asyncio.to_thread, _serialize_http_url,
                                       getattr(driver, "node_executable", None), observation.url, deadline)
            if request_url != normalized:
                raise DownloadError("The download did not belong to the requested GET navigation.")
        if observation.candidate() != proposed:
            raise DownloadError("The download response could not be confirmed.")
        candidate = observation.selected = proposed
        reason = await _within(deadline, observation.owner.decide, decide, candidate.targets, ctx, readonly)
        if reason:
            return "blocked", reason
        if not 200 <= candidate.status < 300 or candidate.status == 206:
            raise DownloadError(f"HTTP {candidate.status} did not provide a complete successful document.")
        try:
            path = await _within(deadline, candidate.download.path)
            complete = True
        except asyncio.TimeoutError:
            raise
        except Exception as exc:
            raise DownloadError("The browser did not complete the download.") from exc
        if observation.candidate() != candidate:
            raise DownloadError("The download response could not be confirmed.")
        saved = await _within(deadline, asyncio.to_thread, retain, ctx, path, candidate,
                              candidate.download.suggested_filename, deadline, is_current)
        remaining(deadline)
        if not is_current() or observation.candidate() != candidate:
            raise DownloadError("The download ownership changed before its receipt could be returned.")
        return "download", saved
    except (asyncio.TimeoutError, DownloadError, OSError, artifacts.ArtifactIdentityError) as exc:
        return _failed(exc)
    finally:
        revoked.set()
        if candidate is not None:
            try:
                owned = observation.candidate() == candidate
            except DownloadError:
                owned = False
            if owned:
                if observation.activity is not None:
                    observation.activity.resolved(candidate.request)
                asyncio.create_task(_dispose(candidate.download, complete))


def _failed(exc):
    if isinstance(exc, asyncio.TimeoutError):
        detail = "The download did not complete within the navigation timeout."
    elif isinstance(exc, DownloadError):
        detail = str(exc)
    else:
        detail = "A complete local copy could not be retained."
    return "download_failed", f"⚠️ BROWSER_DOWNLOAD_FAILED: {detail}"


def attachment_name(response):
    """The file name when goto's own response is an explicit attachment (RFC 6266, any case), else None."""
    disposition = getattr(response, "headers", {}).get("content-disposition") if response is not None else None
    if disposition is None:
        return None
    headers = Message()
    headers["Content-Disposition"] = disposition
    if headers.get_content_disposition() != "attachment":
        return None
    return headers.get_filename() or PurePath(urlsplit(response.url).path).name


async def capture_response(ctx, generation, response, name, deadline):
    """Retain the body of an attachment the engine committed: goto's response, never a second request.

    None when that body cannot be shown to be the bytes sent: WebKit answers a shown text document as its
    decoded text written again as UTF-8, so a legacy charset, a byte order mark or an invalid byte changes it.
    Only the identity length the server stated, in a charset that round trip keeps, is the file.
    """
    revoked = threading.Event()

    def is_current():
        return ctx.browser_state is generation and not revoked.is_set()

    try:
        status, content_type, length = NavigationDownload._metadata(response)
        if not 200 <= status < 300 or status == 206:
            raise DownloadError(f"HTTP {status} did not provide a complete successful document.")
        if length is None or _utf8_decoder(content_type) is None:
            return None
        try:
            body = await _within(deadline, response.body)
        except asyncio.TimeoutError:
            raise
        except Exception as exc:
            raise DownloadError("The browser did not provide the complete response body.") from exc
        if len(body) != length or (b"\xef\xbf\xbd" in body and _is_utf8(body)):
            return None  # a replacement character in re-encoded text stands where other bytes of that length stood
        candidate = Candidate(None, tuple(reversed(redirect_targets(response.request))), status, content_type,
                              length, response.request)
        saved = await _within(deadline, asyncio.to_thread, retain, ctx, body, candidate, name, deadline, is_current)
        remaining(deadline)
        if not is_current():
            raise DownloadError("The download ownership changed before its receipt could be returned.")
        return "download", saved
    except (asyncio.TimeoutError, DownloadError, OSError, artifacts.ArtifactIdentityError) as exc:
        return _failed(exc)
    finally:
        revoked.set()


def _is_utf8(body):
    try:
        body.decode("utf-8")
    except UnicodeDecodeError:
        return False  # not text an engine wrote again: the bytes sent, whatever they hold
    return True


def _utf8_decoder(content_type):
    headers = Message()
    headers["Content-Type"] = content_type
    charset = headers.get_content_charset()
    if charset is not None:
        try:
            if codecs.lookup(charset).name not in ("ascii", "utf-8", "utf-8-sig"):
                return None
        except LookupError:
            return None
    return codecs.getincrementaldecoder("utf-8")()


def retain(ctx, path, candidate, suggested_name, deadline, is_current):
    """Transfer a completed browser file (a path, or a committed response's bytes) into source custody, once."""
    from ouroboros.tools.media import _OCR_PDF_MAX_BYTES, _PDF_FILES_MAX_BYTES

    task_id = task_id_for_artifacts(ctx)
    canonical = canonical_data_root(ctx)
    suffix = PurePath(suggested_name).suffix.removeprefix(".")
    mime = candidate.content_type.partition(";")[0].strip().lower()
    pdf = mime == "application/pdf" or suffix.lower() == "pdf"
    archive = mime in ("application/zip", "application/x-zip-compressed") or suffix.lower() == "zip"
    text = not (pdf or archive) and (mime.startswith("text/") or mime in ("application/json", "application/xml"))
    decoder = _utf8_decoder(candidate.content_type) if text else None
    if not suffix and (pdf or archive):
        suffix = "pdf" if pdf else "zip"

    def current():
        remaining(deadline)
        if not is_current():
            raise DownloadError("The browser session ended before the download could be retained.")

    def check_text(chunk, *, final=False):
        nonlocal decoder
        if decoder is not None:
            try:
                decoder.decode(chunk, final=final)
            except UnicodeDecodeError:
                decoder = None

    class Sink:
        def __init__(self, sink):
            self.sink = sink

        def write(self, chunk):
            current()
            check_text(chunk)
            return self.sink.write(chunk)

    def fill(sink):
        current()
        if isinstance(path, bytes):
            Sink(sink).write(path)
        else:
            artifacts.stream_artifact_file(path, Sink(sink))
        check_text(b"", final=True)
        current()

    def admit(target):
        from ouroboros.tools.core_file_tools import read_admission

        _, _, refusal = read_admission(ctx, "artifact_store", str(target))
        if refusal is not None:
            raise DownloadError("This task has no readable address for the retained download.")

    current()
    fence_publication()
    with publication_fence(lambda: time.monotonic() >= deadline or not is_current()):
        ref = artifacts.stream_actor_source(
            canonical, task_id, category="tool_results", source_id="browser-download", extension=suffix,
            fill=fill, expected={"size": candidate.length}, admit_target=admit,
        )
    absolute = artifacts.task_artifact_dir_path(canonical, task_id) / ref["path"]
    arguments = {"path": str(absolute)}
    reader = ""
    tool = None
    if pdf:
        if ref["size"] <= _OCR_PDF_MAX_BYTES:
            tool = "extract_pdf_text"
        elif ref["size"] <= _PDF_FILES_MAX_BYTES:  # past the text layer's limit, pages still come as files
            tool = "extract_pdf_text"
            arguments.update(pages="1", output="images")
            reader = (f"PDF retained whole; extract_pdf_text refuses the text layer of files over {_OCR_PDF_MAX_BYTES} "
                      "bytes (FILE_TOO_LARGE). Page 1 as a picture:\n")
        else:
            reader = (f"PDF retained whole; extract_pdf_text refuses files over {_PDF_FILES_MAX_BYTES} bytes "
                      "(FILE_TOO_LARGE), for text and for pages.")
    elif archive or decoder is not None:
        arguments = {"root": "artifact_store", **arguments}
        tool = "read_archive" if archive else "read_file"
    elif text:
        reader = "Text retained without conversion; read_file requires UTF-8."
    if tool:
        args_text = ", ".join(f"{key}={json.dumps(value)}" for key, value in arguments.items())
        reader += f"{tool}({args_text})"
        ref["read"] = {"tool": tool, "arguments": arguments}
    else:
        ref.pop("read", None)
    # Strings are JSON-quoted, including remote MIME/filename metadata. Neither
    # chooses the destination folder or causes any content to be parsed here.
    return (
        f"Download saved: {json.dumps(suggested_name)} ({ref['size']} bytes; HTTP {candidate.status}; "
        f"Content-Type: {json.dumps(candidate.content_type or 'unknown')})\nSHA-256: {ref['sha256']}\n"
        f"Absolute path: {absolute}" + (f"\n{reader}" if reader else ""),
        ref,
    )
