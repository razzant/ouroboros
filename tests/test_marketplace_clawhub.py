"""Security-focused tests for ouroboros.marketplace.clawhub.

Trimmed in v5.16.0-rc.2 to keep only the host-allowlist, redirect,
response-size-cap, traversal-slug, and registry-URL invariants. The
broader search/info/enrichment matrix (mocked HTTP envelope variants)
was removed because it pinned implementation envelopes more than real
security boundaries. ``test_marketplace_fetcher.py`` continues to cover
archive validation; this file now covers registry-client boundaries.
"""

from __future__ import annotations

import urllib.request
from unittest import mock

import pytest

from ouroboros.marketplace import clawhub as clawhub_mod
from ouroboros.marketplace.clawhub import ClawHubClientError, info
from tests._clawhub_registry import Registry
from tests._proxies import PROXY, behind_a_proxy


def _mock_response(body: bytes, *, status: int = 200, headers: dict | None = None):
    response = mock.MagicMock()
    response.status = status
    response.getcode.return_value = status
    response.headers = headers or {"Content-Type": "application/json"}
    chunks = [body[: max(1, len(body) // 2)], body[max(1, len(body) // 2) :], b""]
    iter_chunks = iter(chunks)
    response.read = lambda _n=64 * 1024: next(iter_chunks, b"")
    cm = mock.MagicMock()
    cm.__enter__.return_value = response
    cm.__exit__.return_value = False
    return cm


def _patch_opener(body, *, status=200, headers=None):
    # Openers are now built lazily and selected by process role via
    # _active_opener(); patch that selector to return a fake opener so the test
    # does not depend on a module-level opener being pre-built.
    fake = mock.Mock()
    fake.open.return_value = _mock_response(body, status=status, headers=headers)
    return mock.patch.object(clawhub_mod, "_active_opener", return_value=fake)


@pytest.mark.parametrize("record,expected", [
    ({"ownerHandle": " alice ", "updatedAt": 1789594554485},
     {"owner": "alice", "updated_at": "2026-09-16T21:35:54.485000+00:00"}),
    ({"skill": {"slug": "demo"}, "owner": {"handle": "carol"}}, {"owner": "carol"}),
    ({"updatedAt": 1e300}, {"owner": ""}),
])
def test_adapter_owns_catalog_author_and_update_facts(record, expected):
    summary = clawhub_mod._summary_from_record({"slug": "demo", **record})
    assert summary.catalog_facts() == expected


def test_a_skill_is_asked_for_by_its_author_and_a_shared_name_answers_with_its_authors(monkeypatch):
    """Several authors publish ``weather``. A search names each with its author, every later request sends that author
    beside the name, and a name alone comes back with the authors instead of a bare HTTP 409."""
    registry = Registry("steipete/weather", "lfengwa2/weather", "hillstreet-ph/oc-weather").attach(monkeypatch)
    hits = clawhub_mod.search("weather")
    assert [hit.slug for hit in hits] == ["steipete/weather", "lfengwa2/weather", "hillstreet-ph/oc-weather"]
    assert {hit.latest_version for hit in hits} == {"1.0.0"} and hits[0].stats["stars"] == 8

    registry.asked.clear()
    assert info("@Steipete/weather").slug == "steipete/weather"  # the registry's own reference, in any case
    assert clawhub_mod.download("steipete/weather", version="1.0.0").slug == "steipete/weather"
    assert registry.asked == [("packages weather", "Steipete"), ("download weather", "steipete")]
    assert info("oc-weather").slug == "hillstreet-ph/oc-weather", "a name one author publishes names its author"

    with pytest.raises(clawhub_mod.ClawHubAuthorNeeded, match="on ClawHub: steipete/weather, lfengwa2/weather. Name one") as asked:
        info("weather")
    assert asked.value.choices == ["steipete/weather", "lfengwa2/weather"]
    with pytest.raises(clawhub_mod.ClawHubNotFoundError):
        info("nobody/weather")


@pytest.mark.parametrize("stated,worker,no_proxy", [("0", True, False), ("1", False, True), (None, True, True)])
def test_the_registry_follows_the_process_proxy_rule(monkeypatch, stated, worker, no_proxy):
    """A worker the server started without the fork hazard reads ClawHub through the owner's proxy, as the server does."""
    from ouroboros import utils

    monkeypatch.setattr(clawhub_mod, "_OPENERS", {})
    monkeypatch.setattr(clawhub_mod, "_build_opener", lambda no_proxy: no_proxy)
    monkeypatch.setattr(utils, "in_worker_process", lambda: worker)
    monkeypatch.delenv(utils.TRANSPORT_NO_PROXY_ENV, raising=False)
    if stated is not None:
        monkeypatch.setenv(utils.TRANSPORT_NO_PROXY_ENV, stated)
    assert clawhub_mod._active_opener() is no_proxy


def test_a_process_told_not_to_ask_the_system_keeps_the_environments_proxy(monkeypatch):
    behind_a_proxy(monkeypatch, forked=True)
    [handler] = [each for each in clawhub_mod._build_opener(True).handlers if isinstance(each, urllib.request.ProxyHandler)]
    assert handler.proxies["https"] == PROXY


# ---------------------------------------------------------------------------
# Registry host allowlist
# ---------------------------------------------------------------------------


def test_evil_host_is_blocked():
    with pytest.raises(clawhub_mod.ClawHubClientHostBlocked):
        clawhub_mod._registry_base_url("https://evil.example.com/api")


def test_http_only_blocked_for_non_localhost():
    with pytest.raises(clawhub_mod.ClawHubClientHostBlocked):
        clawhub_mod._registry_base_url("http://clawhub.ai/api")


def test_localhost_http_allowed_for_dev():
    assert clawhub_mod._registry_base_url(
        "http://localhost:8081/api/v1"
    ).startswith("http://localhost")


def test_clawhub_ai_default():
    assert clawhub_mod._registry_base_url(None) == "https://clawhub.ai/api/v1"


def test_clawhub_com_host_no_longer_allowed():
    """v4.50 removed clawhub.com from the host allowlist (ownership unverified)."""
    with pytest.raises(clawhub_mod.ClawHubClientHostBlocked):
        clawhub_mod._registry_base_url("https://clawhub.com/api/v1")


def test_registry_url_strips_query_strings(monkeypatch):
    """Query strings on the registry URL must be discarded."""
    from ouroboros.config import get_clawhub_registry_url

    monkeypatch.setenv("OUROBOROS_CLAWHUB_REGISTRY_URL", "https://clawhub.ai/api/v1?key=foo")
    assert get_clawhub_registry_url() == "https://clawhub.ai/api/v1"


# ---------------------------------------------------------------------------
# Redirect handler allowlist
# ---------------------------------------------------------------------------


def test_redirect_to_evil_host_is_blocked():
    """A 30x Location pointing outside the allowlist must raise."""
    handler = clawhub_mod._redirect_handler()
    fake_req = mock.MagicMock()
    fake_fp = mock.MagicMock()
    fake_headers = {"Location": "https://evil.example.com/x"}
    with pytest.raises(clawhub_mod.ClawHubClientHostBlocked):
        handler.redirect_request(
            fake_req, fake_fp, 302, "Found", fake_headers, "https://evil.example.com/x"
        )


def test_redirect_to_allowed_host_is_followed():
    """A redirect within the allowlist must not be blocked at the host check."""
    handler = clawhub_mod._redirect_handler()
    fake_req = mock.MagicMock()
    fake_fp = mock.MagicMock()
    fake_headers = {}
    try:
        handler.redirect_request(
            fake_req, fake_fp, 302, "Found", fake_headers, "https://www.clawhub.ai/x"
        )
    except clawhub_mod.ClawHubClientHostBlocked:
        pytest.fail("Allowed host was incorrectly blocked")
    except Exception:
        # Other exceptions from the parent class for missing args are fine —
        # what matters is that it's NOT ClawHubClientHostBlocked.
        pass


# ---------------------------------------------------------------------------
# Response-size cap and slug-traversal guards
# ---------------------------------------------------------------------------


def test_response_size_cap_enforced():
    """Massive payload should raise rather than allocate without bound."""
    huge = b"x" * (clawhub_mod._MAX_JSON_RESPONSE_BYTES + 100)
    with _patch_opener(huge):
        with pytest.raises(ClawHubClientError):
            clawhub_mod.search("foo")


def test_info_blank_slug_rejected():
    with pytest.raises(ClawHubClientError):
        info("")


@pytest.mark.parametrize("bad_slug", ["../etc", "../../etc", "./x"])
def test_info_rejects_traversal_slugs(bad_slug):
    with pytest.raises(ClawHubClientError, match="must not contain"):
        info(bad_slug)


def _browse_url(monkeypatch, **kwargs) -> dict:
    """The query GET packages receives for a browse (nothing leaves this process)."""
    from urllib.parse import parse_qs, urlsplit

    seen = {}

    def fake_get(url, timeout):
        seen.update(url=url)
        return b'{"items": [], "nextCursor": "next"}', {}

    monkeypatch.setattr(clawhub_mod, "_http_get", fake_get)
    clawhub_mod.search("", registry_url="https://clawhub.ai", include_metadata=True, **kwargs)
    return {key: values[0] for key, values in parse_qs(urlsplit(seen["url"]).query).items()}


@pytest.mark.parametrize(("ours", "sent"), [("popular", "downloads"), ("downloads", "downloads"), ("installs", "downloads"),
                                            ("updated", "updated"), ("recommended", "recommended")])
def test_browse_sends_the_sort_the_registry_accepts(monkeypatch, ours, sent):
    assert _browse_url(monkeypatch, sort=ours)["sort"] == sent


@pytest.mark.parametrize("unsent", ["registry", "stars", "trending", "", "; drop"])
def test_browse_sends_no_sort_for_the_legacy_default_or_a_value_the_registry_refuses(monkeypatch, unsent):
    assert "sort" not in _browse_url(monkeypatch, sort=unsent)
    assert "sort" not in _browse_url(monkeypatch)


def test_a_text_search_sends_no_sort(monkeypatch):
    seen = []
    monkeypatch.setattr(clawhub_mod, "_http_get", lambda url, timeout: (seen.append(url), (b'{"results": []}', {}))[1])
    clawhub_mod.search("weather", sort="popular", registry_url="https://clawhub.ai")
    assert "/search?" in seen[0] and "sort=" not in seen[0]
