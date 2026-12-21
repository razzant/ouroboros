"""Phase 4 (v6.39) J: visual verification — SwiftShader launch, bounded paint wait,
evaluate IIFE retry."""

from __future__ import annotations


import pytest
import types

from ouroboros.tools import browser
from tests._browser_fakes import TimeoutError as FakeTimer, close_generations, install_async_api, track_sessions
from tests._safety_fixtures import disable_safety


@pytest.fixture(autouse=True)
def _sessions_close(monkeypatch):
    """Each generation these fakes run on closes with its test: no session loop outlives it. The fake
    async api also stands in for the optional Playwright module in every unit test here (a base install
    has none), so the click branch's own import resolves before the fake page is clicked; the real 0/1
    smoke keeps the installed pinned Chromium."""
    disable_safety(monkeypatch)  # the handler itself, outside a call Safety reads
    seen = track_sessions(monkeypatch)
    install_async_api(monkeypatch, types.SimpleNamespace(stop=lambda: None))
    yield
    close_generations(*seen)


def test_evaluate_runtime_error_not_misreported_as_syntax(monkeypatch):
    # raw SyntaxError -> IIFE retry -> the wrapped code throws a RUNTIME error: it must
    # surface as that runtime error, NOT be misreported as a syntax parse failure.
    class _Page:
        def set_default_timeout(self, ms):
            pass

        async def evaluate(self, js):
            if "})()" not in js:
                raise RuntimeError("SyntaxError: Illegal return statement")
            raise RuntimeError("ReferenceError: missingFn is not defined")

    class _BrowserState:
        last_screenshot_b64 = ""

    class _Ctx:
        browser_state = _BrowserState()

    monkeypatch.setattr(browser, "_ensure_browser", lambda ctx, *a, **k: (_Page(), ctx.browser_state))
    monkeypatch.setattr(browser, "_readonly_subagent", lambda ctx: False)
    monkeypatch.setattr(browser, "_is_infrastructure_error", lambda ctx: False)
    with pytest.raises(Exception) as exc:
        browser._browser_action(_Ctx(), "evaluate", value="return missingFn();")
    assert "ReferenceError" in str(exc.value)
    assert "BROWSER_EVALUATE_SYNTAX_ERROR" not in str(exc.value)


def test_browser_disconnect_after_click_never_replays_action(monkeypatch):
    seen = []
    page = _RecordingPage()
    async def click(*args, **kwargs):
        seen.append("click")
        raise RuntimeError("connection disconnected after dispatch")
    page.click = click
    monkeypatch.setattr(browser, "_ensure_browser", lambda ctx, *a, **k: (page, ctx.browser_state))
    monkeypatch.setattr(browser, "_readonly_subagent", lambda ctx: False)
    monkeypatch.setattr(browser, "_is_infrastructure_error", lambda ctx: True)
    ctx = _action_ctx()
    ctx._active_builtin_tool_result = None
    result = browser._browser_action(ctx, "click", selector="#submit")
    assert seen == ["click"]
    assert "BROWSER_ACTION_OUTCOME_UNKNOWN" in result
    assert ctx._active_builtin_tool_result.meta["operation_outcome"] == "unknown"


def _clicking(monkeypatch, *, click_error=None, settle_error=None, fill_error=None):
    """A fake page whose click, the settle after it and fill record what ran and may raise; the tab must never reset."""
    seen, page = [], _RecordingPage()

    async def click(selector, timeout=None):
        seen.append(("click", selector, timeout))
        if click_error is not None:
            raise click_error

    async def settle(ms):
        seen.append(("settle", ms))
        if settle_error is not None:
            raise settle_error

    async def fill(selector, value, timeout=None):
        seen.append(("fill", selector, timeout))
        if fill_error is not None:
            raise fill_error

    page.click, page.wait_for_timeout, page.fill = click, settle, fill
    ctx = _action_ctx()
    monkeypatch.setattr(browser, "_ensure_browser", lambda ctx, *a, **k: (page, ctx.browser_state))
    monkeypatch.setattr(browser, "_readonly_subagent", lambda ctx: False)
    monkeypatch.setattr(browser, "_is_infrastructure_error", lambda ctx: False)
    monkeypatch.setattr(browser, "cleanup_browser", lambda *a, **k: pytest.fail("a click timer must not reset the tab"))
    return seen, ctx


def test_click_timer_expiry_says_the_click_may_have_fired_and_keeps_playwrights_diagnostic(monkeypatch):
    """Playwright's timer ends a refused click and a click whose answer is late in the same words, so the call says
    which it cannot tell; the class, the diagnostic and the tab are the ones it had, and nothing clicks twice."""
    original = FakeTimer('Page.click: Timeout 700ms exceeded.\nCall log:\n  - waiting for locator("#send")\n'
                         "  - attempting click action\n    - waiting for scheduled navigations to finish")
    seen, ctx = _clicking(monkeypatch, click_error=original)
    generation = ctx.browser_state
    with pytest.raises(FakeTimer) as raised:
        browser._browser_action(ctx, "click", selector="#send", timeout=700)
    text = str(raised.value)
    assert type(raised.value) is type(original) and raised.value.__cause__ is original
    assert text == browser._CLICK_TIMEOUT_NOTE + str(original), "the note, then Playwright's own log, whole"
    assert seen == [("click", "#send", 700)] and ctx.browser_state is generation


@pytest.mark.parametrize("where", ["fill", "after the click", "click, not a timer"])
def test_an_error_outside_the_clicks_own_timer_keeps_its_own_words(monkeypatch, where):
    original = (RuntimeError("Page.click: Target page, context or browser has been closed") if where == "click, not a timer"
                else FakeTimer("Timeout 700ms exceeded.\nCall log:\n  - elsewhere"))
    errors = {"fill": {"fill_error": original}, "after the click": {"settle_error": original},
              "click, not a timer": {"click_error": original}}[where]
    seen, ctx = _clicking(monkeypatch, **errors)
    action, extra = ("fill", {"value": "x"}) if where == "fill" else ("click", {})
    with pytest.raises(type(original)) as raised:
        browser._browser_action(ctx, action, selector="#send", timeout=700, **extra)
    assert raised.value is original and browser._CLICK_TIMEOUT_NOTE not in str(raised.value)
    assert [step[0] for step in seen] == {"fill": ["fill"], "after the click": ["click", "settle"],
                                            "click, not a timer": ["click"]}[where]


def test_a_click_that_lands_in_time_is_unchanged(monkeypatch):
    seen, ctx = _clicking(monkeypatch)
    assert browser._browser_action(ctx, "click", selector="#ok") == "Clicked: #ok"
    assert seen == [("click", "#ok", 5000), ("settle", 500)]


@pytest.mark.parametrize("own_timer", [True, False])
def test_a_refused_page_request_keeps_its_refusal_and_the_clicks_unknown_outcome(monkeypatch, own_timer):
    """A separately refused page request keeps its own refusal line — the classification and the access boundary
    unchanged — and the click's own expired timer no longer disappears behind it: the model reads the refusal and,
    in this module's own words, that the click may already have fired. The refusal reopens no hidden detail."""
    from ouroboros.tools import browser_session

    reason = "ERR_BLOCKED_BY_CLIENT: the request guard refused a page request"
    ctx = _action_ctx()
    page = _RecordingPage()

    async def click(selector, timeout=None):
        browser_session.record_block(ctx.browser_state, reason)  # the click's own request, refused mid-wait
        if own_timer:
            raise FakeTimer("Timeout 700ms exceeded.")
        # Another failure that merely speaks the same words is not this call's click timer.
        raise RuntimeError("The click may already have taken effect (the timer ran out inside the click call itself): "
                           "check the result in the target service before repeating it. Playwright reported: x")

    page.click = click
    monkeypatch.setattr(browser, "_ensure_browser", lambda ctx, *a, **k: (page, ctx.browser_state))
    monkeypatch.setattr(browser, "_readonly_subagent", lambda ctx: False)
    monkeypatch.setattr(browser, "_is_infrastructure_error", lambda ctx: False)
    result = browser._browser_action(ctx, "click", selector="#send", timeout=700)
    assert result.startswith(f"⚠️ {reason}"), "the refusal keeps line 1 and its classification"
    assert ("The click may already have taken effect" in result) is own_timer  # independent of the product constant
    assert ("check the result in the target service before repeating it" in result) is own_timer
    assert "Playwright reported" not in result, "the refusal path reopens no Playwright detail"
    assert own_timer or result == f"⚠️ {reason}", "a failure outside the click's own timer adds nothing"


class _RecordingPage:
    """Fake page: records evaluate payloads and the session default timeout."""

    def __init__(self, result="ok"):
        self.evaluated = []
        self.default_ms = None
        self.url = "http://example.test/"
        self._result = result

    def set_default_timeout(self, ms):
        self.default_ms = ms

    async def evaluate(self, js):
        self.evaluated.append(js)
        return self._result

    async def title(self):
        return "t"

    async def inner_text(self, _selector):
        return "body text"

    async def goto(self, url, timeout=None, wait_until=None):
        self.evaluated.append(("goto", url, timeout))


def _action_ctx():
    class _BrowserState:
        last_screenshot_b64 = ""
        _browser_engine = "chromium"
        _browser_device = ""

    class _Ctx:
        browser_state = _BrowserState()

    return _Ctx()


def test_action_evaluate_and_scroll_route_through_bounded_wrapper(monkeypatch):
    page = _RecordingPage()
    monkeypatch.setattr(browser, "_ensure_browser", lambda ctx, *a, **k: (page, ctx.browser_state))
    monkeypatch.setattr(browser, "_readonly_subagent", lambda ctx: False)

    out = browser._browser_action(_action_ctx(), "evaluate", value="document.title")
    assert "ok" in out
    assert "Promise.race" in page.evaluated[-1] and "document.title" in page.evaluated[-1]
    # The 5s action default cannot strangle default-honoring capture calls.
    assert page.default_ms == 30000

    browser._browser_action(_action_ctx(), "scroll", value="bottom")
    assert "Promise.race" in page.evaluated[-1]
    assert "document.body.scrollHeight" in page.evaluated[-1]

    # An explicitly larger caller timeout widens the session default and the
    # in-page evaluate deadline alike.
    browser._browser_action(_action_ctx(), "evaluate", value="1 + 1", timeout=120000)
    assert page.default_ms == 120000
    assert "120000ms" in page.evaluated[-1]
