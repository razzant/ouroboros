"""Model-family and Cursor context selectors on actual delegated and review send paths.

Fresh starts, continuation and recovery replays require a declaration from the serving
engine. Cursor context offers also require strict model selection; a context-like
string on another harness is native. Lookup of an accepted run is not a new send.
All engines are in-process doubles; nothing reaches a real engine or provider.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import delegate_custody as custody
from tests._delegated_transport_shared import (  # noqa: F401 - autouse transport fixture
    CURSOR_CONTEXT_CATALOG as DECLARED,
    CURSOR_CONTEXT_NATIVE as NATIVE,
    CURSOR_CONTEXT_SELECTOR as WINDOW,
    LOOKUPS,
    NEWER,
    OLDER,
    UNREAD,
    Engine as _LookupEngine,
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
        return {"runControlKeys": ["continueFrom", "strictModel"], "harnesses": [{
            "id": harness, "enabled": True, "status": "ok",
            "accessProfilesSupported": ["readonly", "workspace_write", "full"]}
            for harness in ("some-route", "cursor", "claude")]}
    def register_project(self, root): return "prj-new"
    def remove_project(self, project_id): return {}
    def ensure_full_access(self, root): return {}
    def start_run(self, request, *, idempotency_key=""):
        self.starts.append(dict(request))
        return {"runId": self.run_id, "runDir": f"/tmp/{self.run_id}"}


def _exact_start(tmp_path, monkeypatch, catalog, run_id, *, target="some-route=family/neon:low", **spec):
    import ouroboros.tools.delegate as delegate
    from ouroboros import subagent_runtime, subagents
    from ouroboros.gateways import claudexor as gw

    calls = []
    monkeypatch.setenv("OUROBOROS_SUBAGENT_HARNESS", target)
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


@pytest.mark.parametrize("target,harness,routing", [
    pytest.param("cursor:low", "cursor", {"models": {}, "strictModel": False, "effort": "low"}, id="engine-default"),
    pytest.param("cursor=auto:low", "cursor", {"model": "auto", "strictModel": False, "effort": "low"}, id="explicit-auto"),
    pytest.param("claude:low", "claude", {"models": {}, "strictModel": False, "effort": "low"}, id="other-harness-default"),
    pytest.param("claude=another-model:low", "claude", {"model": "another-model", "strictModel": False, "effort": "low"},
                 id="other-harness-pinned"),
    pytest.param(f"cursor={WINDOW}", "cursor", {"model": WINDOW, "strictModel": True, "effort": "xhigh"},
                 id="same-window"),
    pytest.param(f"cursor={WINDOW.replace('/1m/', '/300k/')}", "cursor", {
        "model": WINDOW.replace("/1m/", "/300k/"), "strictModel": True, "effort": "xhigh"}, id="different-window"),
])
def test_continue_from_a_chosen_window_sends_the_successors_routing(tmp_path, monkeypatch, target, harness, routing):
    first_calls, first = _exact_start(tmp_path, monkeypatch, DECLARED, "run-first", target=f"cursor={WINDOW}")
    assert first["status"] == "started", first
    assert _model_routing(first_calls[0]) == {"model": WINDOW, "effort": "xhigh", "strictModel": True}
    assert custody.emit(tmp_path, custody.SETTLED, {"run_id": "run-first", "task_id": "t-nanny",
                                                    "route": "cursor", "state": "failed"})
    calls, successor = _exact_start(tmp_path, monkeypatch, DECLARED, "run-next", target=target,
                                    continue_from="run-first")
    assert successor["status"] == "started", successor
    [sent] = calls
    assert (sent["continueFrom"], sent["harnesses"], sent["primaryHarness"]) == ("run-first", [harness], harness)
    assert _model_routing(sent) == routing
    assert custody.invocation_record(tmp_path, successor["invocation_id"])["request"] == sent


def _model_routing(body):
    return {key: body[key] for key in ("model", "models", "strictModel", "effort", "efforts") if key in body}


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


@pytest.mark.parametrize("strict,accepted", [(False, False), (True, False), (False, True)],
                         ids=["non-strict-miss", "strict-miss", "found-legacy"])
def test_a_cursor_review_recovery_looks_up_before_admitting_the_exact_replay(tmp_path, monkeypatch, strict, accepted):
    """A legacy body is lookup-only; a previously accepted run remains readable on an older engine."""
    from ouroboros import claudexor_daemon
    from ouroboros.review_execution import ReviewRouteUnavailable

    class _ReviewStore(_LookupEngine):
        def __call__(self, request):
            path = request.url.path
            if request.method == "POST" and path in ("/v2/runs/lookup", "/v2/runs"):
                wire.append((path, request.headers["Idempotency-Key"], request.read()))
            if path == "/v2/operations":
                return httpx.Response(200, json={"operations": LOOKUPS + (OLDER if accepted else DECLARED)})
            if path == "/v2/agent-capabilities":
                controls.append(path)
                return httpx.Response(200, json={"runControlKeys": [] if accepted else ["strictModel"],
                    "harnesses": [{"id": "cursor", "enabled": True, "status": "ok",
                                   "accessProfilesSupported": ["readonly"]}]})
            return super().__call__(request)

        def _detail(self, job):
            detail = super()._detail(job)
            detail["summary"]["state"] = "succeeded"
            detail["primaryOutput"] = {"text": "[]", "bytes": 2, "truncated": False}
            return detail

    wire, controls = [], []
    engine = _ReviewStore(tmp_path)
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", engine.gateway)
    token = "inv-review-window"
    request = {"prompt": "review this", "instructions": "stored\nreview instructions — preserve the body",
               "authPreference": "subscription", "mode": "ask", "access": "readonly",
               "scope": {"kind": "project", "root": "/tmp/fake-repo"},
               "harnesses": ["cursor"], "primaryHarness": "cursor", "maxSeconds": 23,
               "credentialProfileId": "cursor-profile", "model": WINDOW, "effort": "xhigh"}
    if strict:
        request["strictModel"] = True
    assert custody.record_start_requested(tmp_path, run_id="", task_id="t-b", invocation_id=token,
                                          idempotency_key=token, request=request, route="cursor", project_id="",
                                          project_owned=False, daemon_store_id=engine.store, surface="scope_review",
                                          store_identity_unproven=False, slot_id="scope_slot_1", max_seconds=23)
    if accepted:
        engine.accept(token, request, state="succeeded")
    state = {"pending_invocation_id": token}
    if not (strict or accepted):
        with pytest.raises(ReviewRouteUnavailable) as refused:
            _run_session_directly(tmp_path, retry_state=state)
        assert refused.value.code == "model_context_not_strict"
        assert state == {"pending_invocation_id": token}
    else:
        facts = _run_session_directly(tmp_path, retry_state=state)
        assert (facts["run_id"], facts["text"], facts["idempotent_recovery"], state) == ("run-1", "[]", True, {})

    lookup_path, lookup_key, lookup_bytes = wire[0]
    assert (lookup_path, lookup_key, json.loads(lookup_bytes)) == ("/v2/runs/lookup", token, request)
    assert wire[1:] == ([("/v2/runs", token, lookup_bytes)] if strict else [])
    assert controls == (["/v2/agent-capabilities"] if strict else [])
    record = custody.invocation_record(tmp_path, token)
    assert record["state"] == ("started" if strict or accepted else "pending")
    assert record["request"] == request


class _WindowEngine(_Engine):
    """``keys``: its ``runControlKeys`` as served; ``None`` leaves the field out."""

    def __init__(self, catalog, keys=("strictModel",), route_id="cursor"):
        super().__init__(catalog, route_id=route_id)
        self.keys = list(keys) if isinstance(keys, tuple) else keys

    def agent_capabilities(self):
        served = super().agent_capabilities()
        return served if self.keys is None else {**served, "runControlKeys": self.keys}


def test_a_chosen_window_is_sent_verbatim_and_strict_at_its_own_level(tmp_path, monkeypatch):
    engine = _WindowEngine(DECLARED)
    payload = _start(tmp_path, monkeypatch, f"cursor={WINDOW}", engine)
    assert payload["status"] == "started", payload
    [sent] = engine.starts
    assert (sent["model"], sent["effort"], sent["strictModel"]) == (WINDOW, "xhigh", True), sent
    assert engine.reads == 1


@pytest.mark.parametrize("catalog,keys,reason", [
    (NEWER, ("strictModel",), "model_context_unsupported"),  # families, no context offers
    (OLDER, ("strictModel",), "model_context_unsupported"),
    (UNREAD, ("strictModel",), "model_context_capability_unread"),
    (DECLARED, ("continueFrom",), "model_context_unsupported"),  # offers listed, the model not kept strict
    (DECLARED, ["strictModel", None], "model_context_capability_unread"),  # proves neither support nor its absence
    (DECLARED, "strictModel", "model_context_capability_unread"),
    (DECLARED, None, "model_context_capability_unread"),
])
def test_an_engine_unable_to_run_a_window_as_chosen_is_never_sent_one(tmp_path, monkeypatch, catalog, keys, reason):
    engine = _WindowEngine(catalog, keys=keys)
    payload = _start(tmp_path, monkeypatch, f"cursor={WINDOW}", engine)
    outcome = (payload["status"], payload.get("reason"), payload.get("definitely_unrun"), engine.starts)
    assert outcome == ("refused", reason, True, []), payload
    assert "Default under Context" in payload["detail"], payload


@pytest.mark.parametrize("harness", ["claude", "agy"])
@pytest.mark.parametrize("catalog", [UNREAD, OLDER])
def test_a_context_string_on_another_harness_is_an_ordinary_model_on_any_engine(tmp_path, monkeypatch, harness, catalog):
    engine = _WindowEngine(catalog, keys=None, route_id=harness)
    payload = _start(tmp_path, monkeypatch, f"{harness}=context/foo", engine)
    assert payload["status"] == "started", payload
    [sent] = engine.starts
    assert sent["model"] == "context/foo" and "strictModel" not in sent, sent
    assert engine.reads == 0, "an ordinary model never reads a declaration"


def test_admission_reads_the_harness_named_by_its_caller_or_its_request():
    from ouroboros.subagent_route_health import family_admission

    engine = _WindowEngine(UNREAD, keys=None)
    strict = {"primaryHarness": "cursor", "harnesses": ["cursor"], "model": WINDOW, "strictModel": True}
    assert family_admission(engine, WINDOW, harness="claude") == ""
    assert family_admission(engine, WINDOW, {**strict, "primaryHarness": "claude", "harnesses": ["claude"]}) == ""
    assert engine.reads == 0
    assert family_admission(engine, WINDOW, {**strict, "strictModel": False}) == "model_context_not_strict"
    assert family_admission(engine, WINDOW, {**strict, "primaryHarness": "claude", "harnesses": ["claude", "cursor"],
                                             "strictModel": None}) == "model_context_not_strict", "any harness it may reach"
    assert engine.reads == 0, "a body that could run the window as another model is refused before any read"
    assert family_admission(_WindowEngine(DECLARED), WINDOW, strict) == ""
    assert family_admission(_WindowEngine(DECLARED), WINDOW, harness="cursor") == ""


class _ContextStore(_StoreEngine):
    """The store-identity engine (its real gateway's wire) serving a context declaration and run controls."""

    contexts, keys = True, ["strictModel"]

    def __call__(self, request):
        if request.url.path == "/v2/operations":
            return httpx.Response(200, json={"operations": DECLARED if self.contexts else NEWER})
        if request.url.path == "/v2/agent-capabilities":
            return httpx.Response(200, json={"runControlKeys": self.keys, "harnesses": [
                {"id": harness, "enabled": True, "status": "ok", "accessProfilesSupported": ["readonly"]}
                for harness in ("cursor", "claude")]})
        return super().__call__(request)


@pytest.mark.parametrize("harness,strict,contexts,keys,reason", [
    ("cursor", True, True, ["strictModel"], ""),
    ("cursor", True, False, ["strictModel"], "model_context_unsupported"),
    ("cursor", True, True, ["strictModel", 1], "model_context_capability_unread"),
    ("cursor", False, True, ["strictModel"], "model_context_not_strict"),  # recorded before strictness rode it
    ("claude", False, False, None, ""),  # an ordinary model id: replayed as recorded
])
def test_the_recovery_sweep_replays_a_window_only_strict_on_an_engine_that_still_runs_it(
        tmp_path, harness, strict, contexts, keys, reason):
    model = WINDOW if harness == "cursor" else "context/foo"
    request = {"prompt": "summarize", "mode": "ask", "access": "readonly", "harnesses": [harness],
               "primaryHarness": harness, "model": model, "effort": "xhigh", **({"strictModel": True} if strict else {})}
    assert custody.record_start_requested(tmp_path, run_id="", task_id="t-gone", invocation_id="inv-window",
                                          idempotency_key="k", request=request, route=harness, project_id="",
                                          project_owned=False, daemon_store_id="store-a",
                                          store_identity_unproven=False)
    engine = _ContextStore(tmp_path)
    engine.contexts, engine.keys = contexts, keys
    outcomes = custody.reconcile_orphaned_runs(tmp_path, set(), gateway_factory=engine.gateway,
                                               replay_pending=lambda: True)
    if not reason:
        assert [(key, body) for key, _store, _opted, body in engine.posts] == [("inv-window", request)], "verbatim"
        return
    outcome, = [row for row in outcomes if row.get("invocation_id") == "inv-window"]
    assert (outcome["action"], outcome["reason"]) == ("invocation_retained", reason), outcome
    assert engine.posts == [] and custody.invocation_record(tmp_path, "inv-window")["state"] == "pending"


class _Capabilities:
    engine_version = "6.7.0"

    def __init__(self, keys=None, fail=False, *, catalog=DECLARED):
        self.keys, self.fail = keys, fail
        self.catalog, self.reads = catalog, []

    def operations(self):
        self.reads.append("operations")
        return self.catalog

    def agent_capabilities(self, **_kw):
        self.reads.append("controls")
        if self.fail:
            raise RuntimeError("capabilities refused")
        return {"runControlKeys": self.keys, "harnesses": []} if self.keys is not None else {"harnesses": []}


@pytest.fixture
def _ttl(monkeypatch):
    monkeypatch.setenv("OUROBOROS_PROMPT_CACHE_TTL", "default")


def _seat(gateway, route_id="cursor", model=WINDOW):
    from ouroboros.review_session_preparation import prepare_review_session_request

    invocation = SimpleNamespace(timeout_sec=60, instructions="review", use_thread=False, output_schema=None,
                                 thread_id="", access="readonly", source_delivery={}, task_id="t-1")
    route = SimpleNamespace(route_id=route_id, model=model, effort="", profile_id="")
    return prepare_review_session_request(invocation, route, prompt="review diff", root="/repo", thread_id="",
                                          schema_asked=False, delivery_facts={}, gateway=gateway)


@pytest.mark.usefixtures("_ttl")
def test_a_review_seat_sends_a_window_strict_or_not_at_all():
    gateway = _Capabilities(["strictModel"])
    request = _seat(gateway)
    assert (request["primaryHarness"], request["model"], request["strictModel"]) == ("cursor", WINDOW, True)
    assert gateway.reads == ["controls", "operations"]
    older = _Capabilities(["promptCacheTtl"], catalog=OLDER)
    ordinary = _seat(older, route_id="claude", model="context/foo")
    assert ordinary["model"] == "context/foo" and "strictModel" not in ordinary, "elsewhere an ordinary pin"
    assert older.reads == ["controls"]


@pytest.mark.parametrize("options,code", [
    ({"keys": ["promptCacheTtl"]}, "model_context_unsupported"),
    ({"keys": ["strictModel"], "catalog": OLDER}, "model_context_unsupported"),
    ({"keys": ["strictModel", None]}, "model_context_capability_unread"),
    ({"keys": "strictModel"}, "model_context_capability_unread"),
    ({"keys": None}, "model_context_capability_unread"),
    ({"fail": True}, "model_context_capability_unread"),
    (None, "model_context_capability_unread"),
])
def test_direct_review_preparation_refuses_unproven_context_offers(options, code):
    from ouroboros.review_execution import ReviewRouteUnavailable

    gateway = _Capabilities(**options) if options is not None else None
    with pytest.raises(ReviewRouteUnavailable) as refused:
        _seat(gateway)
    assert refused.value.code == code and "Default under Context" in str(refused.value)
    if gateway is not None:
        assert gateway.reads == ["controls", "operations"]


def test_a_window_runs_identity_is_read_on_its_requested_harness():
    from ouroboros.delegate_custody_usage import session_model_delta
    from ouroboros.gateways.claudexor_identity import submitted_model_argument

    label = "Gemini 4 Neon 1M Extra High"
    attempt = {"model": label, "requested_model": WINDOW, "submitted_model": NATIVE}
    for reported in (label, "Gemini 4 Neon 300K Extra High"):
        delta = session_model_delta(WINDOW, {**attempt, "model": reported}, harness="cursor")
        assert delta["reason"] == "context_native_differs"
        assert (delta["submitted"], delta["effective"]) == (f"model {NATIVE}", f"model {reported}")
        assert "could not be verified" in delta["note"]
    assert session_model_delta(WINDOW, {**attempt, "observed_model_catalog_match": {"id": NATIVE}}, harness="cursor") is None
    assert session_model_delta(WINDOW, {**attempt, "requested_model": "auto"}, harness="cursor")["reason"] == (
        "context_request_differs")
    assert session_model_delta(WINDOW, {"model": label, "requested_model": WINDOW}, harness="cursor")["reason"] == (
        "context_native_not_recorded")
    # The same string asked of Claude is its own model: compared as any native request is.
    assert session_model_delta("context/foo", {"model": "context/foo"}, harness="claude") is None
    assert session_model_delta("context/foo", {"model": "other"}, harness="claude")["reason"] == (
        "session_route_resolves_its_own_model")
    cursor = {"harness_id": "cursor", "processing": {"submittedNative": NATIVE}}
    assert submitted_model_argument(cursor) == NATIVE
    assert submitted_model_argument({**cursor, "processing": {"submittedNative": WINDOW}}) == "", "a selector, not a sent id"
    assert submitted_model_argument({"harness_id": "agy", "processing": {"submittedNative": "context/foo"}}) == (
        "context/foo"), "on Antigravity the string is the native id it sent"
