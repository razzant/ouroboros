"""The main window's bridge, setup's links included, hands links to the browser in bounded time and never saves."""


import pytest

from tests._desktop_bridge import native_file_api


@pytest.mark.parametrize("settled", [True, False, None])
def test_the_main_bridge_opens_links_in_bounded_time(monkeypatch, settled):
    import launcher

    opened, joins = [], []

    class OpenThread:
        def join(self, timeout):
            joins.append(timeout)

    def open_browser(url, outcome):
        opened.append(url)
        if settled is not None:
            outcome.append(settled)
        return OpenThread()

    monkeypatch.setattr(launcher, "_open_browser_detached", open_browser)
    # Evaluate the actual main-window API class without launching a server/UI.
    api, _digest = native_file_api(1, _open_external_url=launcher._open_external_url)
    for url in ("https://example.test/signin", "http://example.test/", "mailto:owner@example.test"):
        answer = api.open_external_url(url)
        assert answer["ok"] is (settled is True or settled is None)
        if not answer["ok"]:
            assert "default browser could not be opened" in answer["error"]
    for url in ("javascript:alert(1)", "file:///tmp/signin", "/relative", ""):
        assert api.open_external_url(url)["ok"] is False
    assert len(opened) == 3 and joins == [3.0] * 3
    # Setup finishes through the page and the server; a bridge that could save settings or that an older setup page
    # would wait on (its own window's) is not offered here.
    assert not hasattr(api, "save_wizard") and not hasattr(api, "onboarding_finished")


def test_external_opener_returns_thread_start_failure(monkeypatch):
    import launcher

    def fail(*_):
        raise RuntimeError("thread unavailable")

    monkeypatch.setattr(launcher, "_open_browser_detached", fail)
    assert launcher._open_external_url("https://example.test/") == {
        "ok": False, "error": "thread unavailable",
    }


def test_main_bridge_request_attention_delegates_to_the_background_policy():
    """The bridge only forwards: the window-or-banner choice belongs to launcher_background
    (a window hidden on purpose is never raised). `notify_owner` is the same method under the
    name newer pages feature-detect to send the alert text; older launchers lack it."""
    seen = []
    api, _digest = native_file_api(1, background=type("Background", (), {
        "attention": lambda self, *args: seen.append(args) or {"ok": True}})())
    assert api.request_attention(False) == {"ok": True}  # an older page: sound only
    assert api.notify_owner(1, "Task finished", None) == {"ok": True}
    assert api.notify_owner(True, "Task finished", "", False) == {"ok": True}  # a page with its own banner asks first
    assert seen == [(False, "", "", True), (True, "Task finished", "", True), (True, "Task finished", "", False)]
