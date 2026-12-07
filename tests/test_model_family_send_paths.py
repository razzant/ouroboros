"""Every real send of a ``family/<key>`` model asks the serving engine first (owner decision 2026-12-03).

``test_model_family_dispatch`` covers a fresh ``delegate_start``; this file follows the other sends as they are
actually invoked: a malformed catalog (unread, not unsupported), ``retry_of`` and the recovery sweep's same-key
replay after the engine changed under the recorded request, ``continue_from``, a review seat's recovery resend and
a plan-review seat. A lookup that finds the accepted run is not a send and asks nothing. Engines are in-process
stand-ins from ``_delegated_transport_shared`` (its store engine speaks the real gateway's wire); nothing reaches an engine, account or provider.
"""
from __future__ import annotations

import json

import httpx
import pytest

from ouroboros import delegate_custody as custody
from tests._delegated_transport_shared import (  # noqa: F401 - autouse transport fixture
    NEWER,
    OLDER,
    FamilyEngine as _Engine,
    StoreEngine as _StoreEngine,
    _delegating_ctx,
    _owned_gateway_uses_each_test_transport,
    _start_family as _start,
    _transport_snapshot,
)
from tests._review_session_route_shared import _record_pending_review_invocation, _run_session_directly
from tests._review_session_route_shared import fake_route as __fake_route

fake_route = __fake_route  # requested by name below


_MODELS = "/v2/harnesses/:id/models"


@pytest.mark.parametrize("body", [
    {"unexpected": "shape"}, {"operations": "not a list"}, {"operations": []}, {"operations": [{}]},
    {"operations": [{"method": "GET"}, {"path": _MODELS}, "row"]},
    {"operations": [{"method": "POST", "path": "/v2/runs/lookup"}, {"method": "GET", "path": _MODELS, "parameters": 5}]},
    {"operations": [{"method": "GET", "path": "/v2/quota"}, {"method": "GET", "path": _MODELS, "parameters": "view"}]},
])
def test_a_malformed_catalog_body_reads_as_unread_through_the_real_gateway(tmp_path, body):
    """A body with no readable route (a method and a path), or whose models row is malformed, declares nothing."""
    from ouroboros.subagents import family_admission

    class _Malformed(_StoreEngine):
        def __call__(self, request):
            if request.url.path == "/v2/operations":
                return httpx.Response(200, json=body)
            return super().__call__(request)

    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    gateway = _Malformed(tmp_path).gateway()
    assert family_admission(gateway, "family/neon") == "model_family_capability_unread"
    assert family_admission(gateway, "neon-high") == "", "a native model reads nothing"
    listed = body.get("operations")
    if isinstance(listed, list) and all(isinstance(row, dict) for row in listed):
        assert gateway.operations() == listed, "a list of operation objects reaches its other readers as listed"
    else:  # not a list of operation objects: the typed unread read every caller meets, never an empty catalog
        with pytest.raises(ClaudexorUnavailable) as caught:
            gateway.operations()
        assert caught.value.code == "malformed_response"


_ROUTES = {"method": "POST", "path": "/v2/runs", "parameters": []}


@pytest.mark.parametrize("malformed", [
    [_ROUTES, {**NEWER[0], "parameters": [None]}],
    [_ROUTES, {**NEWER[0], "parameters": [*NEWER[0]["parameters"], 7]}],
    [_ROUTES, {**NEWER[0], "parameters": None}],
    [_ROUTES, {"method": "GET", "path": _MODELS}, {"method": "GET", "path": _MODELS, "parameters": []}],
    [_ROUTES, {**NEWER[0], "method": None}],
    # ``view=accounts`` is declared properly; the families enum is a string, not a list: unread, never "older engine".
    [_ROUTES, {**NEWER[0], "parameters": [NEWER[0]["parameters"][0], {**NEWER[0]["parameters"][1], "enum": "true"}]}],
    [_ROUTES, {**NEWER[0], "parameters": [{**NEWER[0]["parameters"][0], "enum": "accounts"}, NEWER[0]["parameters"][1]]}],
    # The outer list holds a non-object: the whole answer is unread, never the shorter list of an older engine.
    [_ROUTES, None],
    [_ROUTES, *NEWER, None],
])
def test_a_malformed_models_row_is_read_again_on_the_same_healthy_descriptor(tmp_path, malformed):
    """The first answer lists routes but its models row is malformed or duplicated: admission says unread and the
    catalog is not kept, so the next admission on the same descriptor reads again and sees the valid declaration."""
    from ouroboros.subagents import family_admission

    answers, asked = [malformed], []

    class _Healing(_StoreEngine):
        def __call__(self, request):
            if request.url.path == "/v2/operations":
                asked.append(1)
                return httpx.Response(200, json={"operations": answers.pop(0) if answers else [_ROUTES, *NEWER]})
            return super().__call__(request)

    engine = _Healing(tmp_path)
    gateway = engine.gateway()
    assert family_admission(gateway, "family/neon") == "model_family_capability_unread"
    assert len(asked) == 1 and engine.posts == [], "the unread answer refuses before any run is posted"
    assert family_admission(gateway, "family/neon") == "", "the same descriptor asked again and read the declaration"
    assert family_admission(gateway, "family/neon") == ""
    assert len(asked) == 2, "the readable catalog is kept for the generation; the malformed one was not"


@pytest.mark.parametrize("operations", [[{"method": "POST", "path": "/v2/runs/lookup", "parameters": []}],
                                        [{}, *OLDER]])
def test_a_readable_catalog_without_the_declaration_reads_as_unsupported(tmp_path, operations):
    """Readable routes, the models row absent or listed without families: an engine that does not resolve them."""
    from ouroboros.subagents import family_admission

    class _Readable(_StoreEngine):
        def __call__(self, request):
            if request.url.path == "/v2/operations":
                return httpx.Response(200, json={"operations": operations})
            return super().__call__(request)

    assert family_admission(_Readable(tmp_path).gateway(), "family/neon") == "model_family_unsupported"


def test_an_unread_catalog_refusal_names_its_next_step(tmp_path, monkeypatch):
    engine = _Engine([])
    payload = _start(tmp_path, monkeypatch, "agy=family/gemini-4-neon", engine)
    assert (payload["status"], payload["reason"], engine.starts) == ("refused", "model_family_capability_unread", [])
    assert "could not be read" in payload["detail"] and "Settings › Agents" in payload["detail"], payload


def test_an_unsupported_family_refusal_says_update_or_pick_an_exact_model(tmp_path, monkeypatch):
    payload = _start(tmp_path, monkeypatch, "agy=family/gemini-4-neon", _Engine(OLDER))
    assert payload["reason"] == "model_family_unsupported"
    assert "Update the engine" in payload["detail"] and "wait for the reset" not in payload["detail"], payload


class _FamilyStore(_StoreEngine):
    """The store-identity engine with an operation catalog that may (``families``) declare model families."""

    families = True

    def __call__(self, request):
        if request.url.path == "/v2/operations":
            return httpx.Response(200, json={"operations": NEWER if self.families else OLDER})
        return super().__call__(request)


def _recorded_family_start(tmp_path, *, families):
    """A start whose POST went to ``store-a`` and whose outcome is unknown (its row names the admitting store,
    so the sweep may replay it under its own key); the engine never kept it, so only a replay could start it."""
    request = {"prompt": "summarize", "mode": "ask", "access": "readonly", "harnesses": ["some-route"],
               "primaryHarness": "some-route", "model": "family/neon", "effort": "low"}
    assert custody.record_start_requested(tmp_path, run_id="", task_id="t-gone", invocation_id="inv-family",
                                          idempotency_key="k", request=request, route="some-route", project_id="",
                                          project_owned=False, daemon_store_id="store-a",
                                          store_identity_unproven=False)
    engine = _FamilyStore(tmp_path)
    engine.families = families
    return engine


@pytest.mark.parametrize("still_declares", [True, False])
def test_the_recovery_sweep_replays_a_family_only_where_the_engine_still_declares_it(tmp_path, still_declares):
    engine = _recorded_family_start(tmp_path, families=still_declares)
    outcomes = custody.reconcile_orphaned_runs(tmp_path, set(), gateway_factory=engine.gateway,
                                               replay_pending=lambda: True)
    if still_declares:  # the recorded request under its own key, verbatim
        assert [(key, body["model"]) for key, _s, _o, body in engine.posts] == [("inv-family", "family/neon")]
        return
    outcome, = [row for row in outcomes if row.get("invocation_id") == "inv-family"]
    assert (outcome["action"], outcome["reason"]) == ("invocation_retained", "model_family_unsupported"), outcome
    assert engine.posts == [] and custody.invocation_record(tmp_path, "inv-family")["state"] == "pending"


class _ContinuingEngine(_Engine):
    engine_version = "3.22.0"

    def __init__(self, catalog, run_id, calls):
        super().__init__(catalog, route_id="some-route")
        self.run_id, self.starts = run_id, calls

    def agent_capabilities(self, **_kw):
        return {"runControlKeys": ["continueFrom"], "harnesses": [{
            "id": "some-route", "enabled": True, "status": "ok",
            "accessProfilesSupported": ["readonly", "workspace_write", "full"]}]}
    def register_project(self, root): return "prj-new"
    def remove_project(self, project_id): return {}
    def ensure_full_access(self, root): return {}
    def start_run(self, request, *, idempotency_key=""):
        self.starts.append(dict(request))
        return {"runId": self.run_id, "runDir": f"/tmp/{self.run_id}"}


def _exact_start(tmp_path, monkeypatch, catalog, run_id, **spec):
    import ouroboros.tools.delegate as delegate
    from ouroboros import subagent_runtime, subagents
    from ouroboros.gateways import claudexor as gw

    calls = []
    monkeypatch.setenv("OUROBOROS_SUBAGENT_HARNESS", "some-route=family/neon:low")
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(tmp_path / "snap_root"))
    monkeypatch.setattr(gw, "ClaudexorGateway", lambda *a, **k: _ContinuingEngine(catalog, run_id, calls))
    monkeypatch.setattr(delegate, "prepare_delegate_start_actor", subagent_runtime.prepare_delegate_start_actor)
    delegate._CUSTODY.clear()
    spec.update(snapshot=_transport_snapshot(subagents.get_subagent_harness(), "full"), access="readonly")
    payload = json.loads(subagent_runtime.exact_start(_delegating_ctx(tmp_path, acting=True, task_id="t-nanny"),
                                                      "finish the work", spec).text)
    delegate._CUSTODY.clear()
    return calls, payload


def test_continue_from_sends_a_family_only_to_an_engine_that_declares_it(tmp_path, monkeypatch):
    calls, first = _exact_start(tmp_path, monkeypatch, NEWER, "run-first")
    assert first["status"] == "started" and calls[-1]["model"] == "family/neon", first
    assert custody.emit(tmp_path, custody.SETTLED, {"run_id": "run-first", "task_id": "t-nanny",
                                                    "route": "some-route", "state": "failed",
                                                    "outcome_reason": "subscription_window_exhausted"})
    custody._CUSTODY.clear()
    calls, refused = _exact_start(tmp_path, monkeypatch, OLDER, "run-old", continue_from="run-first")
    assert (calls, refused["reason"], refused["definitely_unrun"]) == ([], "model_family_unsupported", True), refused
    calls, payload = _exact_start(tmp_path, monkeypatch, NEWER, "run-next", continue_from="run-first")
    assert payload["status"] == "started", payload
    assert (calls[-1]["continueFrom"], calls[-1]["model"], calls[-1]["effort"]) == ("run-first", "family/neon", "low")


def _declare(fake_route, monkeypatch, catalog):
    monkeypatch.setattr(fake_route, "operations", lambda self, **_kw: catalog, raising=False)


def _route(target):
    from ouroboros.subagents import parse_subagent_harness

    return parse_subagent_harness(target)


@pytest.mark.parametrize("still_declares", [True, False])
def test_a_review_seats_recovery_resend_asks_the_engine_again(tmp_path, fake_route, monkeypatch, still_declares):
    """A pending seat whose admitting store is recorded is re-sent under its key only where families still resolve;
    a lookup of the accepted run (``run_id`` known) is never a send and asks nothing."""
    from ouroboros.review_execution import ReviewRouteUnavailable

    request = {"prompt": "review this", "instructions": "stored", "authPreference": "subscription", "mode": "ask",
               "access": "readonly", "scope": {"kind": "project", "root": "/tmp/fake-repo"},
               "harnesses": ["fake-review"], "primaryHarness": "fake-review", "maxSeconds": 30,
               "model": "family/fake-neon", "effort": "low"}
    _record_pending_review_invocation(tmp_path, invocation_id="inv-seat", daemon_store_id="store-a", request=request)
    monkeypatch.setattr(fake_route, "store_identity", "store-a", raising=False)
    _declare(fake_route, monkeypatch, NEWER if still_declares else OLDER)
    state = {"pending_invocation_id": "inv-seat"}
    sent = lambda: [(key, req["model"]) for gateway in fake_route.instances  # noqa: E731
                    for key, req in zip(gateway.start_keys, gateway.start_requests)]
    if still_declares:
        result = _run_session_directly(tmp_path, retry_state=state)
        assert result["idempotent_recovery"] is True and sent() == [("inv-seat", "family/fake-neon")]
        return
    with pytest.raises(ReviewRouteUnavailable) as refused:
        _run_session_directly(tmp_path, retry_state=state)
    assert refused.value.code == "model_family_unsupported" and "Update the engine" in str(refused.value)
    assert sent() == [] and state == {"pending_invocation_id": "inv-seat"}


def test_a_plan_review_seat_is_refused_before_its_first_thread_send(tmp_path, fake_route, monkeypatch):
    """A plan seat runs as a review thread (``use_thread``) whose first send has no thread yet."""
    from ouroboros.review_execution import ReviewRouteUnavailable, SessionInvocation, run_delegated_review_session

    _declare(fake_route, monkeypatch, OLDER)
    invocation = SessionInvocation(task_id="t-b", surface="plan_review", slot_id="plan_slot_1", timeout_sec=30,
                                   session_route=_route("fake-review=family/fake-neon"), use_thread=True)
    with pytest.raises(ReviewRouteUnavailable) as refused:
        run_delegated_review_session(prompt="review this plan", root="/tmp/fake-repo", custody_drive=tmp_path,
                                     invocation=invocation)
    assert refused.value.code == "model_family_unsupported"
    assert [request for engine in fake_route.instances for request in engine.start_requests] == []
