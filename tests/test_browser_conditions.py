"""#1606: the built-in browser no longer empties srcdoc frames, and says how it observed.

Only playwright-stealth's ``iframe.contentWindow`` evasion is disabled; every other
evasion stays. Each browser generation records its own engine, actual version and
stealth facts after a complete setup, and every successful observation (DOM text,
HTML, markdown, screenshot, evaluate) carries them as a host note through
``producer_text``/``host_annotations``: the model sees the note, programs read the
clean data. Refusals, action receipts and errors are never relabelled.

The real-engine qualification against the production module-widget mount lives in the
CI browser lane, ``tests/test_browser_tools_smoke.py``.
"""
from __future__ import annotations

import base64
import json
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor

import pytest

import ouroboros.tools.browser as browser_mod
from ouroboros import chromium_runtime, owner_pause
from ouroboros.task_results import write_task_result
from ouroboros.tools import browser_session
from ouroboros.tools.registry import ToolRegistry
from tests._browser_fakes import Error, close_generations, coro, install_async_api, track_sessions, wait_event
from tests._tool_result_delivery_shared import measured_fit

PINNED = chromium_runtime.CHROMIUM_VERSION
CHROMIUM_SUPPLY = ("(Playwright; pinned Chrome for Testing headless shell, Chromium sandbox requested at launch "
                   "(no per-process isolation check)); audio output disabled at launch and speech blocked by page script; ")
WEBKIT_CONDITIONS = ("Browser conditions: webkit 26.0 (Playwright); page script forces mute and blocks "
                     "Web Audio output and speech; no device-level mute; ")
PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")


class FakeStealth:
    applied = []

    def __init__(self, **options):
        self.options = options

    async def apply_stealth_async(self, page):
        FakeStealth.applied.append((self.options, page))


class FakePage:
    def __init__(self, ctx, text="Fake page body", on_read=None):
        self.ctx, self.text, self.on_read, self.url = ctx, text, on_read, "https://observed.example/"
        self.main_frame, self.listeners = object(), {}

    def set_default_timeout(self, _ms):
        pass

    def on(self, event, callback):
        self.listeners.setdefault(event, []).append(callback)

    def remove_listener(self, event, callback):
        self.listeners[event].remove(callback)

    def emit(self, event, value):
        for callback in tuple(self.listeners.get(event, ())):
            callback(value)

    async def goto(self, url, **_kw):
        self.url = url

    async def title(self):
        return "Observed"

    async def inner_text(self, _selector):
        if self.on_read:
            self.on_read()
        return self.text

    async def content(self):
        return f"<html><body>{self.text}</body></html>"

    async def evaluate(self, expression, *_a):
        if "__obo_result" in expression and "MARKDOWN_PROBE" in expression:
            return "# Fake markdown"
        if "__obo_result" in expression and "querySelectorAll('canvas')" in expression:
            return {"canvas": 0, "img": 0}
        if "__obo_result" in expression:
            return 42
        return None

    async def wait_for_function(self, *_a, **_kw):
        pass

    async def wait_for_timeout(self, _ms):
        pass

    async def screenshot(self, **_kw):
        return PNG

    async def click(self, *_a, **_kw):
        pass

    async def close(self):
        pass  # as Playwright's: a page closes, and one whose target is already gone answers as closed too


def _fake_playwright(ctx, launches, page_factory):
    def engine(name, version):
        async def launch(**_kw):
            launches.append(name)
            scripts = []

            async def new_page():
                assert scripts == [browser_mod.quiet_browser_script(name)]
                return page_factory(ctx)

            context = types.SimpleNamespace(add_init_script=coro(scripts.append), new_page=new_page,
                                            route=coro(lambda *_a: None), close=coro(lambda: None))
            return types.SimpleNamespace(new_context=coro(lambda **_kw: context), is_connected=lambda: True,
                                         close=coro(lambda: None), version=version)
        return types.SimpleNamespace(launch=launch)
    return types.SimpleNamespace(chromium=engine("chromium", PINNED), webkit=engine("webkit", "26.0"),
                                 devices={}, stop=coro(lambda: None))


def pinned_install(*, engine="chromium", **_kw):
    """The production contract: Chromium resolves to the pinned executable, WebKit to None."""
    return "/pinned/chrome-headless-shell" if engine == "chromium" else None


@pytest.fixture(autouse=True)
def _sessions_close(monkeypatch):
    """Every generation a test opened closes with it, as at a task's end: no session loop outlives it."""
    seen = track_sessions(monkeypatch)
    yield
    close_generations(*seen)


@pytest.fixture
def fake_browser(monkeypatch):
    def install(ctx, *, stealth=True, page_factory=FakePage):
        launches = []
        playwright = _fake_playwright(ctx, launches, page_factory)
        install_async_api(monkeypatch, playwright)
        monkeypatch.setattr(browser_mod, "_ensure_playwright_installed", pinned_install)
        monkeypatch.delenv(chromium_runtime.SANDBOX_ENV, raising=False)
        monkeypatch.setattr(browser_mod, "_HAS_STEALTH", stealth)
        monkeypatch.setattr(browser_mod, "Stealth", FakeStealth, raising=False)
        monkeypatch.setattr(browser_mod.browser_policy, "browser_url_block_reason", lambda *a, **k: "")
        FakeStealth.applied = []
        return launches
    return install


def _ctx():
    from ouroboros.tools.registry import BrowserState

    return types.SimpleNamespace(browser_state=BrowserState(), task_constraint=None)


def test_setup_disables_only_the_iframe_evasion_and_records_generation_facts(fake_browser):
    ctx = _ctx()
    launches = fake_browser(ctx)

    page, generation = browser_mod._ensure_browser(ctx)

    ((options, applied_page),) = FakeStealth.applied
    assert options == {"iframe_content_window": False} and applied_page is page
    assert generation.browser_conditions == (f"Browser conditions: chromium {PINNED} {CHROMIUM_SUPPLY}"
                                             "playwright-stealth evasions applied except iframe.contentWindow.")
    again, same = browser_mod._ensure_browser(ctx)  # reuse: the generation's own facts, no second setup
    assert (again, same) == (page, generation) and len(FakeStealth.applied) == 1 and launches == ["chromium"]
    _page, recreated = browser_mod._ensure_browser(ctx, engine="webkit")
    assert recreated is not generation and launches == ["chromium", "webkit"]
    assert recreated.browser_conditions.startswith(WEBKIT_CONDITIONS)
    assert generation.browser_conditions.startswith(f"Browser conditions: chromium {PINNED}")


def test_missing_stealth_is_reported_absent(fake_browser):
    ctx = _ctx()
    fake_browser(ctx, stealth=False)

    _page, generation = browser_mod._ensure_browser(ctx)

    assert FakeStealth.applied == []
    assert generation.browser_conditions == (f"Browser conditions: chromium {PINNED} {CHROMIUM_SUPPLY}"
                                             "playwright-stealth is not installed, so no stealth evasions were applied.")


def test_an_incomplete_setup_records_no_facts(fake_browser):
    ctx = _ctx()

    def broken(_ctx):
        raise RuntimeError("new_page failed")

    fake_browser(ctx, page_factory=broken)
    with pytest.raises(RuntimeError, match="new_page failed"):
        browser_mod._ensure_browser(ctx)
    assert not getattr(ctx.browser_state, "browser_conditions", "")


@pytest.mark.parametrize("content", [None, "  "])
def test_no_page_opens_without_the_quiet_script(tmp_path, fake_browser, monkeypatch, content):
    ctx = _ctx()
    fake_browser(ctx, page_factory=lambda _: pytest.fail("page opened without the script"))
    monkeypatch.setattr(browser_mod, "__file__", str(tmp_path / "browser.py"))
    if content is not None:
        (tmp_path / "browser_quiet.js").write_text(content, encoding="utf-8")
    with pytest.raises((FileNotFoundError, RuntimeError), match="browser_quiet.js"):
        browser_mod._ensure_browser(ctx, engine="webkit")
    assert ctx.browser_state.browser is None


def test_a_retired_call_reports_its_own_generation_never_the_replacement(monkeypatch):
    from ouroboros.tools.registry import BrowserState

    own, replacement = BrowserState(), BrowserState()
    own.browser_conditions, replacement.browser_conditions = "Browser conditions: OWN", "Browser conditions: NEW"
    ctx = types.SimpleNamespace(browser_state=own, task_constraint=None)
    page = FakePage(ctx)

    def ensure_and_retire(c, engine="chromium", device=""):
        c.browser_state = replacement  # the mid-call timeout detach
        return page, own

    monkeypatch.setattr(browser_mod, "_ensure_browser", ensure_and_retire)
    monkeypatch.setattr(browser_mod, "_readonly_subagent", lambda c: False)
    monkeypatch.setattr(browser_mod.browser_policy, "browser_url_block_reason", lambda *a, **k: "")

    out = browser_mod._browse_page(ctx, "https://observed.example/")

    assert out == "Fake page body\n\nBrowser conditions: OWN"


@pytest.fixture
def sticky(tmp_path, monkeypatch, fake_browser):
    """The production path: the registry invocation handed to one sticky executor."""
    import ouroboros.safety as safety

    monkeypatch.setattr(safety, "check_safety", lambda *_a, **_k: (True, ""))
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    write_task_result(tmp_path, "root", "running", root_task_id="root")
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    registry._ctx.task_id = registry._ctx.root_task_id = "root"
    registry._ctx.messages = []
    executor = ThreadPoolExecutor(max_workers=1)

    def call(name, args):
        return owner_pause.submit_tool(registry._ctx, name, executor.submit, registry.execute_result,
                                       name, dict(args)).result()

    world = types.SimpleNamespace(registry=registry, call=call, install=lambda **kw: fake_browser(registry._ctx, **kw))
    try:
        yield world
    finally:
        executor.submit(browser_mod.cleanup_browser, registry._ctx).result()
        executor.shutdown()


CONDITIONS = (f"Browser conditions: chromium {PINNED} {CHROMIUM_SUPPLY}"
              "playwright-stealth evasions applied except iframe.contentWindow.")


@pytest.mark.parametrize("tool,args,producer", [
    ("browse_page", {"url": "https://observed.example/", "output": "text"}, "Fake page body"),
    ("browse_page", {"url": "https://observed.example/", "output": "screenshot"}, None),
    ("browser_action", {"action": "screenshot"}, None),
], ids=["text", "screenshot", "action-screenshot"])
def test_successful_observations_carry_the_note_and_keep_clean_data(sticky, tool, args, producer):
    sticky.install()
    if tool == "browser_action":
        sticky.call("browse_page", {"url": "https://observed.example/"})

    result = sticky.call(tool, args)

    assert (result.status, result.code) == ("ok", "OK"), result.text
    assert result.host_annotations == (CONDITIONS,)
    assert result.text == result.producer_text + "\n\n" + CONDITIONS
    if producer is not None:
        assert result.producer_text == producer
    else:
        assert result.producer_text.startswith("Screenshot captured (") and CONDITIONS not in result.producer_text


def test_markdown_output_is_annotated_like_the_other_reads(sticky, monkeypatch):
    sticky.install()
    monkeypatch.setattr(browser_mod, "_MARKDOWN_JS", "() => 'MARKDOWN_PROBE'")

    result = sticky.call("browse_page", {"url": "https://observed.example/", "output": "markdown"})

    assert result.producer_text == "# Fake markdown" and result.host_annotations == (CONDITIONS,)


def test_a_blocked_subrequest_and_the_conditions_are_both_host_notes(sticky):
    ctx = sticky.registry._ctx
    reason = "BROWSER_REQUEST_BLOCKED: a subresource target was refused"
    # The page's own request guard records it on the call's generation while the read runs.
    sticky.install(page_factory=lambda c: FakePage(c, on_read=lambda: browser_session.record_block(
        ctx.browser_state, reason)))

    result = sticky.call("browse_page", {"url": "https://observed.example/"})

    assert result.producer_text == "Fake page body" and result.host_annotations == (reason, CONDITIONS)
    assert result.text == "Fake page body\n\n" + reason + "\n\n" + CONDITIONS


def test_refusals_and_action_receipts_are_never_relabelled(sticky, monkeypatch):
    sticky.install()
    clicked = sticky.call("browser_action", {"action": "click", "selector": "#go"})
    assert clicked.text == "Clicked: #go" and clicked.producer_text is None
    missing = sticky.call("browser_action", {"action": "evaluate", "value": ""})
    assert missing.producer_text is None and CONDITIONS not in missing.text
    monkeypatch.setattr(browser_mod, "_navigation_block_reason", coro(lambda *a, **k: "BROWSER_URL_BLOCKED: refused"))
    blocked = sticky.call("browse_page", {"url": "https://observed.example/"})
    assert blocked.text == "⚠️ BROWSER_URL_BLOCKED: refused" and blocked.status != "ok"
    assert blocked.producer_text is None


@pytest.mark.parametrize('nullable_fields', [False, True])
def test_download_keeps_old_and_new_subframe_observations(sticky, monkeypatch, nullable_fields):
    monkeypatch.setitem(sys.modules, 'playwright._impl._connection', None)
    base = "https://observed.example"
    document, download = base + "/document", base + "/notes.txt"
    subframe = object()

    def request(url, frame, previous=None):
        return types.SimpleNamespace(url=url, frame=frame, method="GET", redirected_from=previous,
                                     is_navigation_request=lambda: True)

    class Page(FakePage):
        def __init__(self, *args):
            super().__init__(*args)
            self.main_frame = types.SimpleNamespace(_impl_obj=types.SimpleNamespace(
                _event_emitter=types.SimpleNamespace(on=lambda _name, callback: setattr(self, 'commit', callback))))

        def frame_redirect(self, name):
            start = request(f"{base}/frame/{name}", subframe)
            final = request(start.url + "/finished", subframe, start)
            self.emit("response", types.SimpleNamespace(frame=subframe, request=final))

        def navigation_event(self, **event):
            if nullable_fields:
                event = {'error': None, 'newDocument': None, **event}
            self.commit(event)

        async def goto(self, url, **kwargs):
            if url == document:
                await super().goto(url, **kwargs)
                self.navigation_event(newDocument={})
                self.frame_redirect("old")
                return None
            self.frame_redirect("during")
            root = request(download, self.main_frame)
            self.emit("request", root)
            self.emit("response", types.SimpleNamespace(frame=self.main_frame, request=root, status=200, headers={}))
            self.navigation_event(error='synthetic aborted navigation',
                                  newDocument={'request': types.SimpleNamespace(_object=root)})
            self.frame_redirect("later")
            self.emit("download", types.SimpleNamespace(url=download, delete=coro(lambda: None)))
            raise Error("Page.goto: Download is starting")

    targets_seen = []

    def decide(targets, *_args):
        targets_seen.append(set(targets))
        return "BROWSER_URL_BLOCKED: synthetic document decision" if download in targets else ""

    sticky.install(page_factory=Page)
    monkeypatch.setattr(browser_mod, "_first_url_block", decide)
    assert sticky.call("browse_page", {"url": document}).producer_text == "Fake page body"
    page = sticky.registry._ctx.browser_state.page
    page.navigation_event(url=document + '#part')
    denied = sticky.call("browse_page", {"url": download})
    assert denied.status == "blocked" and "synthetic document decision" in denied.text
    assert sticky.call("browser_action", {"action": "screenshot"}).status == "ok"
    assert targets_seen[-1] == {document} | {
        f"{base}/frame/{name}{suffix}" for name in ("old", "during", "later") for suffix in ("", "/finished")
    }
    # Only the generation's passive observers remain, one of each. No
    # navigation capture callback retains the finished call.
    assert {event: len(callbacks) for event, callbacks in page.listeners.items() if callbacks} == dict.fromkeys(
        ("request", "requestfinished", "requestfailed", "response", "download"), 1,
    )
    page.navigation_event(newDocument={})
    assert sticky.call("browser_action", {"action": "screenshot"}).status == "ok"
    assert targets_seen[-1] == {document}


class DyingPage(FakePage):
    """A page whose navigation dies under it (a crashed renderer, a closed target)."""

    def __init__(self, ctx, release=None):
        super().__init__(ctx)
        self.closed, self.release = False, release
        self.generation = ctx.browser_state

    async def goto(self, url, **_kw):
        if self.release is not None:
            assert await wait_event(self.release, 10)
        self.generation.browser_conditions = "Browser conditions: FAILED FIRST ATTEMPT"
        self.closed = True
        raise RuntimeError("Target page, context or browser has been closed")

    def is_closed(self):
        return self.closed


def _browse_through_the_loop(registry, tmp_path, timeout_sec, *, executor=None, engine="chromium"):
    """The production stateful branch: submit wrapper, generation pin, sticky worker."""
    from ouroboros import loop_tool_execution as execution

    (tmp_path / "logs").mkdir(exist_ok=True)
    executor = executor or execution.StatefulToolExecutor()
    tc = {"id": "call-retry", "function": {"name": "browse_page",
                                           "arguments": json.dumps({"url": "https://observed.example/",
                                                                    "engine": engine})}}
    return execution._execute_with_timeout(registry, tc, tmp_path / "logs", timeout_sec, "root",
                                           stateful_executor=executor), executor


def test_an_infrastructure_retry_delivers_its_own_generations_observation(sticky, tmp_path):
    ctx = sticky.registry._ctx
    pages = iter([DyingPage, FakePage])
    launches = sticky.install(page_factory=lambda c: next(pages)(c))
    first = ctx.browser_state

    row, executor = _browse_through_the_loop(sticky.registry, tmp_path, 30)
    try:
        result = row["tool_result"]
        assert (result.status, result.producer_text) == ("ok", "Fake page body"), result.text
        assert result.host_annotations == (CONDITIONS,) and "FAILED FIRST ATTEMPT" not in result.text
        assert launches == ["chromium", "chromium"] and first._cleanup_done
        assert ctx.browser_state is not first
        assert executor.submit(browser_mod._browser_call.get).result() is None
    finally:
        executor.submit(browser_mod.cleanup_browser, ctx).result()
        executor.shutdown()


def test_a_timeout_retirement_during_the_retry_checks_wins_the_swap(fake_browser, monkeypatch):
    ctx = _ctx()
    launches = fake_browser(ctx, page_factory=DyingPage)
    own = ctx.browser_state
    retirements = []

    def retired_while_checking(generation):
        assert generation is own
        retirements.append(browser_mod._detach_browser(ctx))  # the call's own timeout, from the main thread
        return True

    monkeypatch.setattr(browser_mod, "_is_infrastructure_error", retired_while_checking)
    monkeypatch.setattr(browser_mod, "_readonly_subagent", lambda c: False)

    out = browser_mod._browse_page(ctx, "https://observed.example/")

    ((retired, replacement),) = retirements
    assert out == browser_mod._SESSION_RETIRED_VOID and retired is own and own._cleanup_done
    assert ctx.browser_state is replacement and replacement.browser is None and launches == ["chromium"]


def test_engine_switch_then_infrastructure_retry_keeps_its_own_expectation(sticky, tmp_path):
    ctx = sticky.registry._ctx
    pages = iter([FakePage, DyingPage, FakePage])
    generations = []

    def page_factory(c):
        generations.append(c.browser_state)
        return next(pages)(c)

    launches = sticky.install(page_factory=page_factory)
    _, executor = _browse_through_the_loop(sticky.registry, tmp_path, 30)
    try:
        row, _ = _browse_through_the_loop(sticky.registry, tmp_path, 30, executor=executor, engine="webkit")
        result = row["tool_result"]
        assert (result.status, result.producer_text) == ("ok", "Fake page body"), result.text
        assert result.host_annotations == (
            WEBKIT_CONDITIONS + "playwright-stealth evasions applied except iframe.contentWindow.",)
        assert launches == ["chromium", "webkit", "webkit"]
        assert all(g._cleanup_done for g in generations[:2])
        assert ctx.browser_state is generations[2]
    finally:
        executor.submit(browser_mod.cleanup_browser, ctx).result()
        executor.shutdown()


@pytest.mark.parametrize("replacement_kind", ["engine", "disconnected"])
def test_timeout_wins_ensure_replacement_race(fake_browser, monkeypatch, replacement_kind):
    ctx = _ctx()
    launches = fake_browser(ctx)
    _, own = browser_mod._ensure_browser(ctx)
    if replacement_kind == "disconnected":
        own.browser.is_connected = lambda: False
    detach = browser_mod._detach_browser
    retirements = []

    def timeout_first(c, expected=None):
        if not retirements:
            retirements.append(detach(c))
        return detach(c, expected=expected)

    monkeypatch.setattr(browser_mod, "_detach_browser", timeout_first)
    out = browser_mod._browse_page(ctx, "https://observed.example/",
                                   engine="webkit" if replacement_kind == "engine" else "chromium")
    ((retired, replacement),) = retirements
    assert out == browser_mod._SESSION_RETIRED_VOID
    assert retired is own and own._cleanup_done
    assert ctx.browser_state is replacement and replacement.browser is None
    assert launches == ["chromium"]


def test_timeout_wins_action_cleanup_race_without_replay(fake_browser, monkeypatch):
    ctx = _ctx()
    clicks, retirements = [], []

    class Page(FakePage):
        def click(self, *_a, **_kw):
            clicks.append("click")
            raise RuntimeError("connection lost after dispatch")

    launches = fake_browser(ctx, page_factory=Page)
    own = ctx.browser_state

    def timeout_during_check(generation):
        assert generation is own
        retirements.append(browser_mod._detach_browser(ctx))
        return True

    monkeypatch.setattr(browser_mod, "_is_infrastructure_error", timeout_during_check)
    out = browser_mod._browser_action(ctx, "click", selector="#submit")
    ((retired, replacement),) = retirements
    assert out == browser_mod._SESSION_RETIRED_VOID and clicks == ["click"]
    assert retired is own and own._cleanup_done
    assert ctx.browser_state is replacement and replacement.browser is None
    assert launches == ["chromium"]


def test_a_call_abandoned_by_its_timeout_never_retries_into_the_replacement(sticky, tmp_path):
    ctx = sticky.registry._ctx
    release = threading.Event()
    launches = sticky.install(page_factory=lambda c: DyingPage(c, release))
    first = ctx.browser_state

    row, executor = _browse_through_the_loop(sticky.registry, tmp_path, 1)
    replacement = ctx.browser_state
    release.set()  # the abandoned call's navigation now dies on the retired generation
    deadline = time.monotonic() + 10
    while not getattr(first, "_cleanup_done", False) and time.monotonic() < deadline:
        time.sleep(0.05)
    executor.shutdown()

    assert row["tool_result"].code == "TOOL_TIMEOUT"
    assert first._cleanup_done and launches == ["chromium"]
    assert ctx.browser_state is replacement is not first and replacement.browser is None


@pytest.mark.parametrize("a_stage", ["navigation", "click", "before_wrapper"])
def test_abandoned_a_unwinds_while_b_opens_on_the_replacement(sticky, tmp_path, monkeypatch, a_stage):
    """A times out, B enters the real bound wrapper, THEN A's navigation dies."""
    from ouroboros import loop_tool_execution as execution

    ctx = sticky.registry._ctx
    first = ctx.browser_state
    a_entered, release_a = threading.Event(), threading.Event()
    a_cleaned = threading.Event()
    b_opening, release_b = threading.Event(), threading.Event()
    trace, navigations, clicks, a_futures = [], [], [], []

    def hold_a():
        trace.append(f"A entered {a_stage}")
        a_entered.set()
        assert release_a.wait(10)
        trace.append("A released")

    async def hold_a_on_its_loop():  # the page waits without blocking its session's other requests
        trace.append(f"A entered {a_stage}")
        a_entered.set()
        assert await wait_event(release_a, 10)
        trace.append("A released")

    class Page(FakePage):
        def __init__(self, c):
            super().__init__(c)
            self.generation = c.browser_state

        async def goto(self, url, **kw):
            navigations.append(url)
            if self.generation is first:
                await hold_a_on_its_loop()
                trace.append("A raises")
                raise RuntimeError("Target page, context or browser has been closed")
            return await super().goto(url, **kw)

        async def click(self, selector, **_kw):
            clicks.append(selector)
            await hold_a_on_its_loop()
            raise RuntimeError("Target page, context or browser has been closed")

    sticky.install(page_factory=Page)
    cleanup = browser_mod.cleanup_browser_handles

    def record_cleanup(generation):
        cleanup(generation)
        if generation is first:
            a_cleaned.set()

    monkeypatch.setattr(browser_mod, "cleanup_browser_handles", record_cleanup)

    def opening(**kw):
        if threading.get_ident() == b_thread[0]:
            trace.append("B opening")
            b_opening.set()
            assert release_b.wait(10)
        return pinned_install(**kw)

    # Capture B's worker identity at the existing wrapper, without replacing it.
    bound = execution._execute_browser_tool_bound
    b_thread = [None]

    def record_bound(tools, tc, *args):
        if tc["id"] == "call-b":
            b_thread[0] = threading.get_ident()
        elif a_stage == "before_wrapper":
            hold_a()
        return bound(tools, tc, *args)

    execute_single = execution._execute_single_tool

    def before_session(tools, tc, *args, **kwargs):
        if tc["id"] == "call-a" and a_stage == "before_session":
            hold_a()  # wrapper bound A, but the handler has not captured a page yet
        return execute_single(tools, tc, *args, **kwargs)

    monkeypatch.setattr(execution, "_execute_browser_tool_bound", record_bound)
    monkeypatch.setattr(execution, "_execute_single_tool", before_session)
    monkeypatch.setattr(browser_mod, "_ensure_playwright_installed", opening)
    wait = execution.future_result

    def timeout_a(future, seconds):
        if not a_futures:
            a_futures.append(future)
            assert a_entered.wait(10)
            raise TimeoutError()  # deterministically enter the production timeout branch
        return wait(future, seconds)

    monkeypatch.setattr(execution, "future_result", timeout_a)
    executor = execution.StatefulToolExecutor()
    (tmp_path / "logs").mkdir(exist_ok=True)

    def call(letter):
        name, args = "browse_page", {"url": f"https://observed.example/{letter}"}
        if letter == "a" and a_stage == "click":
            name, args = "browser_action", {"action": "click", "selector": "#submit"}
        tc = {"id": f"call-{letter}", "function": {"name": name, "arguments": json.dumps(args)}}
        return execution._execute_with_timeout(sticky.registry, tc, tmp_path / "logs", 30, "root",
                                                stateful_executor=executor)

    with ThreadPoolExecutor(max_workers=1) as caller:
        try:
            a_row = call("a")
            replacement = ctx.browser_state
            trace.append("A timeout retired its generation")
            b_future = caller.submit(call, "b")
            assert b_opening.wait(10)
            release_a.set()
            a_late = a_futures[0].result(timeout=10)
            assert a_cleaned.wait(10)  # include the cleanup queued on the retired worker
            trace.append("A settled")
            b_still_owned = ctx.browser_state is replacement
            b_not_closed = not getattr(replacement, "_cleanup_done", False)
            release_b.set()
            b_row = b_future.result(timeout=10)
            trace.append("B settled")
            evidence = {"stage": a_stage, "trace": trace, "navigations": navigations, "clicks": clicks,
                        "b_still_owned": b_still_owned,
                        "b_not_closed": b_not_closed, "a_late": a_late["result"]}
            print(json.dumps(evidence))
            assert a_row["tool_result"].code == "TOOL_TIMEOUT"
            assert b_still_owned and b_not_closed, evidence
            assert "BROWSER_SESSION_RETIRED" in a_late["result"], evidence
            expected = ["https://observed.example/a"] if a_stage == "navigation" else []
            assert navigations == expected + ["https://observed.example/b"], evidence
            assert clicks == (["#submit"] if a_stage == "click" else []), evidence
            assert b_row["tool_result"].producer_text == "Fake page body"
            assert b_row["tool_result"].host_annotations == (CONDITIONS,)
            assert ctx.browser_state is replacement and first._cleanup_done
        finally:
            release_a.set()
            release_b.set()
            executor.submit(browser_mod.cleanup_browser, ctx).result(timeout=10)
            executor.shutdown()


def test_the_note_survives_loop_truncation_of_a_large_page(sticky, tmp_path, monkeypatch):
    from ouroboros import loop_tool_execution as execution

    ctx = sticky.registry._ctx
    (tmp_path / "logs").mkdir(exist_ok=True)
    sticky.install(page_factory=lambda c: FakePage(c, text="x" * 29000))
    monkeypatch.setattr(execution, "persist_call", lambda *a, **k: {})
    row = execution._execute_single_tool(
        types.SimpleNamespace(_ctx=ctx, CODE_TOOLS=frozenset(),
                              execute_result=lambda name, args: sticky.call(name, args)),
        {"id": "call-browse", "function": {"name": "browse_page",
                                           "arguments": json.dumps({"url": "https://observed.example/"})}},
        tmp_path / "logs", "root")
    messages, trace = [], {"tool_calls": []}
    execution.process_tool_results([row], messages, trace, lambda *a, **k: None,
                                   types.SimpleNamespace(_ctx=ctx),
                                   fit_candidate=measured_fit(window=16_000, reserve=4_000))
    content = messages[0]["content"]
    assert len(content) < 29000 and CONDITIONS in content
    assert trace["tool_calls"][0]["host_annotations"] == [CONDITIONS]
