"""A review seat whose row names a ``family/<key>`` model (owner decision 2026-12-03): the seat's engine must
declare Claudexor's model families before the selector is sent, on a fresh seat and on a continued review thread
alike. An older or unread engine refuses the seat typed before any start or turn; where admitted the selector goes
verbatim. A native pin on an older engine is sent as saved. The engine is the shared offline ``FakeGateway``."""
from __future__ import annotations

import pytest

from tests._review_session_route_shared import _owned_gateway_uses_each_test_transport as __autouse
from tests._review_session_route_shared import _run_session_directly
from tests._review_session_route_shared import fake_route as __fake_route
from tests._delegated_transport_shared import NEWER, OLDER

# Re-bound through module attributes: the fixtures are requested by name (see test_review_agent_session_route).
_owned_gateway_uses_each_test_transport = __autouse
fake_route = __fake_route


def _route(target):
    from ouroboros.subagents import parse_subagent_harness

    return parse_subagent_harness(target)


def _declare(fake_route, monkeypatch, catalog):
    """The engine's /v2/operations answer; the shared FakeGateway (an older engine) has none at all."""
    reads = []

    def operations(self, **_kw):
        reads.append(1)
        return catalog

    monkeypatch.setattr(fake_route, "operations", operations, raising=False)
    return reads


def _sent(fake_route):
    return [request for engine in fake_route.instances for request in engine.start_requests]


def test_an_admitted_family_seat_sends_the_selector_verbatim(tmp_path, fake_route, monkeypatch):
    _declare(fake_route, monkeypatch, NEWER)
    _run_session_directly(tmp_path, session_route=_route("fake-review=family/fake-neon:low"))
    [sent] = _sent(fake_route)
    assert (sent["model"], sent["effort"]) == ("family/fake-neon", "low")


@pytest.mark.parametrize("catalog,code", [(None, "model_family_capability_unread"),
                                          (OLDER, "model_family_unsupported")])
def test_an_older_engine_refuses_a_family_seat_before_any_start(tmp_path, fake_route, monkeypatch, catalog, code):
    from ouroboros.review_execution import ReviewRouteUnavailable

    if catalog is not None:
        _declare(fake_route, monkeypatch, catalog)
    with pytest.raises(ReviewRouteUnavailable) as refused:
        _run_session_directly(tmp_path, session_route=_route("fake-review=family/fake-neon"))
    assert refused.value.code == code
    assert _sent(fake_route) == []


def test_a_continued_review_thread_is_refused_before_its_turn(tmp_path, fake_route, monkeypatch):
    """A continued thread skips the headroom read, never the engine's family declaration."""
    from ouroboros.review_execution import ReviewRouteUnavailable, SessionInvocation, run_delegated_review_session

    turns = []
    monkeypatch.setattr(fake_route, "start_thread_turn",  # a sent turn is recorded, then answered with no run
                        lambda self, thread_id, request, **_kw: turns.append(dict(request)) or {}, raising=False)
    _declare(fake_route, monkeypatch, OLDER)
    invocation = SessionInvocation(task_id="t-b", surface="scope_review", slot_id="scope_slot_1", timeout_sec=30,
                                   session_route=_route("fake-review=family/fake-neon"),
                                   use_thread=True, thread_id="thread-1")
    with pytest.raises(ReviewRouteUnavailable) as refused:
        run_delegated_review_session(prompt="review this", root="/tmp/fake-repo", custody_drive=tmp_path,
                                     invocation=invocation)
    assert (refused.value.code, turns, _sent(fake_route)) == ("model_family_unsupported", [], [])


def test_a_native_seat_on_an_older_engine_is_sent_as_saved(tmp_path, fake_route, monkeypatch):
    reads = _declare(fake_route, monkeypatch, OLDER)
    _run_session_directly(tmp_path, session_route=_route("fake-review=fake-small:low"))
    [sent] = _sent(fake_route)
    assert (sent["model"], sent["effort"]) == ("fake-small", "low")
    assert reads == [], "a native model never reads the family capability"
