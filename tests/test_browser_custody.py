import json

from ouroboros.tools import browser


def test_cleanup_none_is_confirmed():
    assert browser.cleanup_browser_handles(None) is True


def test_unconfirmed_closure_is_recorded(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    retired = object()
    browser._record_browser_custody(retired, attempts=2)
    lines = (tmp_path / "state" / "browser_custody.jsonl").read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[-1])
    assert record["event"] == "browser_cleanup_unconfirmed"
    assert record["attempts"] == 2
    assert record["generation"] == id(retired)


def test_retry_is_a_single_delegated_attempt(monkeypatch):
    calls = []

    def fake_handles(retired):
        calls.append(retired)
        return True

    monkeypatch.setattr(browser, "cleanup_browser_handles", fake_handles)
    assert browser.retry_browser_custody("generation") is True
    assert calls == ["generation"]
