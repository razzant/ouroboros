"""A review seat whose row names a ``family/<key>`` model (owner decision 2026-12-03): the seat's engine must
declare Claudexor's model families before the selector is sent, on a fresh seat and on a continued review thread
alike. An older or unread engine refuses the seat typed before any start or turn; where admitted the selector goes
verbatim. A native pin on an older engine is sent as saved. The engine is the shared offline ``FakeGateway``."""
from __future__ import annotations

import pytest

from tests._delegated_transport_shared import (
    CURSOR_CONTEXT_CATALOG as DECLARED,
    CURSOR_CONTEXT_SELECTOR as WINDOW,
    NEWER,
    OLDER,
)
from tests._review_session_route_shared import _owned_gateway_uses_each_test_transport as __autouse
from tests._review_session_route_shared import _run_session_directly
from tests._review_session_route_shared import fake_route as __fake_route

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


@pytest.mark.parametrize("thread_id", ["", "thread-1"], ids=["fresh", "continued"])
@pytest.mark.parametrize("catalog,keys,code", [
    (DECLARED, ["strictModel"], ""),
    (NEWER, ["strictModel"], "model_context_unsupported"),
    (DECLARED, ["strictModel", None], "model_context_capability_unread"),
])
def test_a_cursor_review_sends_only_an_admitted_strict_window(
        tmp_path, fake_route, monkeypatch, thread_id, catalog, keys, code):
    from ouroboros.review_execution import ReviewRouteUnavailable, SessionInvocation, run_delegated_review_session

    monkeypatch.setenv("OUROBOROS_PROMPT_CACHE_TTL", "default")
    reads = _declare(fake_route, monkeypatch, catalog)
    controls, turns = [], []

    def capabilities(self):
        controls.append(1)
        return {"runControlKeys": keys, "harnesses": [{**fake_route.catalog_entry, "id": "cursor"}]}

    def start_turn(self, addressed_thread, request, **_kw):
        turns.append((addressed_thread, dict(request)))
        return {"runId": "run-1", "turnId": "turn-1"}

    monkeypatch.setattr(fake_route, "agent_capabilities", capabilities)
    monkeypatch.setattr(fake_route, "start_thread_turn", start_turn, raising=False)
    monkeypatch.setattr(fake_route, "get_thread", lambda _self, _thread_id: {
        "thread": {"headRunId": "run-1"}, "turns": [{"id": "turn-1", "runId": "run-1"}],
    }, raising=False)
    invocation = SessionInvocation(task_id="t-b", surface="scope_review", slot_id="scope_slot_1", timeout_sec=30,
                                   session_route=_route(f"cursor={WINDOW}"), use_thread=bool(thread_id), thread_id=thread_id)

    def run():
        return run_delegated_review_session(prompt="review this", root="/tmp/fake-repo", custody_drive=tmp_path,
                                            invocation=invocation)

    if code:
        with pytest.raises(ReviewRouteUnavailable) as refused:
            run()
        assert (refused.value.code, turns, _sent(fake_route)) == (code, [], [])
    elif thread_id:
        assert run()["run_id"] == "run-1"
        [(thread, sent)] = turns
        assert (thread, sent["model"], sent["strictModel"], _sent(fake_route)) == (thread_id, WINDOW, True, [])
    else:
        assert run()["run_id"] == "run-1"
        [sent] = _sent(fake_route)
        assert (sent["model"], sent["strictModel"], turns) == (WINDOW, True, [])
    assert (reads, controls) == ([1], [1]), "one admission observation serves the send and strict field"


def test_a_native_seat_on_an_older_engine_is_sent_as_saved(tmp_path, fake_route, monkeypatch):
    reads = _declare(fake_route, monkeypatch, OLDER)
    _run_session_directly(tmp_path, session_route=_route("fake-review=fake-small:low"))
    [sent] = _sent(fake_route)
    assert (sent["model"], sent["effort"]) == ("fake-small", "low")
    assert reads == [], "a native model never reads the family capability"
