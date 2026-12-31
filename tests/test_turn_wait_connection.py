"""#6879: a turn whose configured alternatives were never asked waits for the connection.

When the primary answers with a RECEIVED error and every configured fallback then fails BEFORE
delivery (transport_not_delivered / connect_failure, zero bytes, custody released), the round's
walk ends on an attempt that never left the host. Such a turn opens a transport wait and redials
instead of ending as ``infra_failed``/``provider_unavailable``: the configured alternatives were
never asked, so the connection is worth waiting for.

The fix keys on the walk's LAST row (``reconcile_transport_wait`` in ``loop_transport``): an
unsent ``transport_unavailable`` tail opens the wait even when no wait is open yet and the round's
own error was received. It is therefore primary-error-agnostic -- the same tail check covers a
received HTTP refusal, a Claude Code failed result, or any other primary error -- while a tail that
was RECEIVED (every route answered) or SKIPPED (no key, over size) still ends the turn.
"""

from __future__ import annotations

import httpx
import pytest

import ouroboros.loop as loop_mod
import ouroboros.loop_transport as loop_transport
from tests.test_loop_transport_wait import _read_network_wait_events, _typed_transport_exc
from tests.test_unknown_fallback_first import PRIMARY, _http_refusal, _KeylessRoutes, _RouteLLM, _run


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    root = tmp_path / "data"
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(root / "settings.json"))
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.delenv("USE_LOCAL_FALLBACK", raising=False)
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY
    monkeypatch.delenv(MODEL_ACCOUNTS_KEY, raising=False)
    monkeypatch.setattr(loop_mod, "_rebind_context_fit_plan", lambda plan, *_a, **_kw: (plan, "max"))
    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", lambda *_a: False)
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", lambda *_a, **_kw: {})
    (root / "state").mkdir(parents=True)
    return root


def _connect_failure():
    """A connection that failed before any byte left the host: typed transport, released custody."""
    return _typed_transport_exc(exc_cls=httpx.ConnectError)


def _phases(tmp_path):
    return [event.get("phase") for event in _read_network_wait_events(tmp_path)]


def test_a_received_primary_with_never_asked_alternatives_waits_and_resumes(data_root, tmp_path, monkeypatch):
    """The primary answers HTTP 409 (received); both fallbacks then fail before delivery. The walk's last
    attempt never left the host, so the turn opens a connection wait and redials the primary -- it resumes
    with an answer instead of ending as provider_unavailable. (#6879: was ending with no wait.)"""
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "fb/one,fb/two")
    llm = _RouteLLM(data_root, **{
        PRIMARY: [lambda: _http_refusal(409)],   # first send: a received error; a redial answers
        "fb/one": [_connect_failure],            # never delivered
        "fb/two": [_connect_failure],            # never delivered
    })
    notes = []
    text, _usage, trace, _registry = _run(tmp_path, llm, notes=notes)
    assert "entered" in _phases(tmp_path)  # the turn waited for the connection (#6879)
    assert text == f"answer from {PRIMARY}"  # ... and resumed once redialed
    assert (trace or {}).get("forced_finalization") is None  # not ended as provider_unavailable
    assert any("did not reach the provider" in note for note in notes)  # the wait says why it opened


def test_every_route_answering_with_a_received_error_still_ends_without_a_wait(data_root, tmp_path, monkeypatch):
    """KEEP: the primary AND both fallbacks answer with a received error. A route that answered is not an
    outage to wait out -- no connection wait opens and the turn ends on the provider's refusal."""
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "fb/one,fb/two")
    llm = _RouteLLM(data_root, **{
        PRIMARY: [lambda: _http_refusal(409)] * 10,
        "fb/one": [lambda: _http_refusal(409)] * 10,
        "fb/two": [lambda: _http_refusal(409)] * 10,
    })
    _text, _usage, trace, _registry = _run(tmp_path, llm)
    assert "entered" not in _phases(tmp_path)  # a received error on every route is not waited out
    assert (trace or {}).get("forced_finalization") is not None  # the turn ends, degraded


def test_an_alternative_skipped_without_its_key_opens_no_wait(data_root, tmp_path, monkeypatch):
    """KEEP: the primary answers a received error and the only fallback is skipped for want of a key.
    A skip is a configuration fact, not a connection outage: no wait opens, the turn ends on the
    primary's own refusal and names the alternative that was not asked."""
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "fb/one")
    llm = _KeylessRoutes(data_root, {"fb/one"}, **{PRIMARY: [lambda: _http_refusal(409)] * 10})
    text, _usage, _trace, _registry = _run(tmp_path, llm)
    assert not _phases(tmp_path)  # a keyless skip is not an outage to wait for
    assert "was not asked" in text  # the primary's refusal stays the reason, naming the unsent alternative
