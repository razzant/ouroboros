"""An explicit ``delegate_start(retry_of=...)`` of a ``family/<key>`` start, and the found run's other readers.

The original start was sent while the engine declared model families and its reply was lost. The engine is
then served by another build of the same store (a new descriptor generation, so its catalog is read again):
one that declares no families, one whose catalog cannot be read, or one whose models row is malformed. A run the
lookup finds is answered as started with no POST and no family question (reads are allowed); a start the lookup
does not find is re-sent, the recorded body under its own key, only where families are still declared. The
recovery sweep and a review seat that find the accepted run likewise send nothing and ask nothing. Engines are the
shared in-process doubles speaking the real gateway's wire; nothing reaches an engine, account or provider.
"""
from __future__ import annotations

import json
import pathlib

import httpx
import pytest

from ouroboros import delegate_custody as c
from ouroboros.gateways import claudexor as cx
from ouroboros.gateways import claudexor_metadata as metadata
from tests._delegated_transport_shared import (  # noqa: F401 - autouse transport fixture
    CURSOR_CONTEXT_CATALOG as DECLARED,
    CURSOR_CONTEXT_SELECTOR as WINDOW,
    LOOKUPS,
    NEWER,
    OLDER,
    Engine,
    _delegate_registry,
    _held,
    _owned_gateway_uses_each_test_transport,
    _select_transport_access,
    _start,
    _sweep,
)
from tests._review_session_route_shared import _record_pending_review_invocation
from tests._review_session_route_shared import fake_route as __fake_route

fake_route = __fake_route  # requested by name below
_MALFORMED_MODELS = [{"method": "GET", "path": "/v2/harnesses/:id/models", "parameters": "view=accounts"}]
_CATALOGS = {"newer": LOOKUPS + NEWER, "older": LOOKUPS + OLDER, "malformed": LOOKUPS + _MALFORMED_MODELS,
             "context": LOOKUPS + DECLARED}


class _FamilyEngine(Engine):
    """The shared store double; its catalog declares (or not) the models route's families, or cannot be read."""

    catalog = "newer"

    def __call__(self, request):
        if self.catalog == "context" and request.url.path == "/v2/agent-capabilities":
            self.paths.append((request.method, request.url.path))
            return httpx.Response(200, json={"runControlKeys": ["strictModel"], "harnesses": [
                {"id": "cursor", "enabled": True, "accessProfilesSupported": ["readonly"]}]})
        if request.url.path != "/v2/operations":
            return super().__call__(request)
        self.paths.append((request.method, request.url.path))
        if self.catalog == "unread":
            return httpx.Response(503, json={"code": "daemon_busy", "message": "catalog unavailable", "retryable": True})
        return httpx.Response(200, json={"operations": _CATALOGS[self.catalog]})

    def serve(self, catalog):
        """The same store served by another engine build: a new descriptor generation, read afresh."""
        self.catalog = catalog
        descriptor = pathlib.Path(self.endpoint.descriptor_path)
        descriptor.write_text(json.dumps({"build": catalog}), encoding="utf-8")
        self.endpoint = cx.DaemonEndpoint("127.0.0.1", 1, "secret-token", str(descriptor),
                                          metadata.descriptor_stamp(descriptor))
        self.paths[:] = []


@pytest.fixture
def asked(monkeypatch):
    """Every family question, wherever it is asked (``route_health`` and the review seat read it from here)."""
    from ouroboros import subagent_route_health, subagents

    calls, real = [], subagent_route_health.family_admission

    def spy(gateway, model, *rest, **named):
        calls.append(model)
        return real(gateway, model, *rest, **named)
    monkeypatch.setattr(subagent_route_health, "family_admission", spy)
    monkeypatch.setattr(subagents, "family_admission", spy)
    return calls


def _lost_family_start(tmp_path, monkeypatch, *, kept):
    """A real family start the engine accepted while declaring families, its reply lost; ``kept=False``: the
    store holds nothing under its key (the POST never landed), so only a replay could start it."""
    engine = _FamilyEngine(tmp_path)
    _select_transport_access(monkeypatch, "readonly")
    monkeypatch.setenv("OUROBOROS_SUBAGENT_HARNESS", "some-route=family/neon:low")
    monkeypatch.setattr(cx, "ClaudexorGateway", lambda *_a, **_k: engine.gateway())
    registry = _delegate_registry(tmp_path, monkeypatch)
    engine.lose = 1
    token = _start(registry)["pending_invocation_id"]
    c._CUSTODY.clear()  # the worker that held the reply is gone
    (_job, accepted), = engine.commands.items()
    assert (accepted["body"]["model"], accepted["body"]["effort"]) == ("family/neon", "low")
    if kept:
        return registry, engine, token, accepted
    engine.commands.clear()
    # The same recorded request, its admitting store proven (``daemon_store_id``): the only pending row an explicit
    # retry may replay into a store-naming engine (``replay_store_unproven``); a lost reply alone never proves it.
    record = c.invocation_record(tmp_path, token)
    assert c.record_start_requested(tmp_path, run_id="", task_id=record["task_id"], invocation_id="inv-proven",
                                    idempotency_key="inv-proven", request=record["request"], route="some-route",
                                    project_id=str(record.get("project_id") or ""), project_owned=False,
                                    daemon_store_id="store-a", store_identity_unproven=False)
    return registry, engine, "inv-proven", record["request"]


@pytest.mark.parametrize("catalog", ["older", "malformed", "newer"])
def test_a_retry_whose_start_was_accepted_answers_the_run_with_no_post_and_no_family_question(
        tmp_path, monkeypatch, asked, catalog):
    registry, engine, token, accepted = _lost_family_start(tmp_path, monkeypatch, kept=True)
    engine.serve(catalog)
    asked.clear()
    payload = _start(registry, retry_of=token)
    assert (payload["status"], payload["run_id"], payload["recovered_without_start"]) == (
        "started", accepted["run"], True), payload
    assert len(engine.creates) == 1 and [(kind, key) for kind, key, _ in engine.lookups] == [("run", token)]
    assert asked == [], "work already accepted asks no family question"
    assert ("GET", "/v2/agent-capabilities") not in engine.paths, "nor any route health"
    assert not any(path.endswith("/models") for _m, path in engine.paths), "nor rediscovers the family"
    assert c.invocation_record(tmp_path, token)["state"] == "started"


def test_a_retry_against_an_unread_catalog_sends_nothing_and_keeps_the_start_pending(tmp_path, monkeypatch, asked):
    """With no catalog the lookup's own route is unknown, so nothing is looked up or sent: the start stays pending
    (the accepted run is bound later, by a retry or the sweep, once the catalog answers)."""
    registry, engine, token, _accepted = _lost_family_start(tmp_path, monkeypatch, kept=True)
    engine.serve("unread")
    payload = _start(registry, retry_of=token)
    assert payload["status"] != "started" and len(engine.creates) == 1, payload
    assert c.invocation_record(tmp_path, token)["state"] == "pending"
    engine.serve("older")
    again = _start(registry, retry_of=token)
    assert (again["status"], again["recovered_without_start"], len(engine.creates)) == ("started", True, 1), again


@pytest.mark.parametrize("catalog, reason", [("older", "model_family_unsupported"),
                                             ("malformed", "model_family_capability_unread"),
                                             ("unread", "model_family_capability_unread")])
def test_a_retry_the_lookup_cannot_find_is_refused_unsent_where_families_are_not_declared(
        tmp_path, monkeypatch, asked, catalog, reason):
    registry, engine, token, _accepted = _lost_family_start(tmp_path, monkeypatch, kept=False)
    engine.serve(catalog)
    asked.clear()
    payload = _start(registry, retry_of=token)
    assert (payload["status"], payload["reason"]) == ("refused", reason), payload
    assert payload["pending_invocation_id"] == token and "stays pending and its outcome unknown" in payload["detail"]
    assert asked == ["family/neon"] and len(engine.creates) == 1, "refused before any POST"
    assert c.invocation_record(tmp_path, token)["state"] == "pending"
    if catalog != "unread":  # the lookup was asked first, under the same key, and found nothing
        assert [key for _kind, key, _body in engine.lookups] == [token]


def test_a_retry_the_lookup_cannot_find_replays_the_recorded_body_under_its_key_where_declared(
        tmp_path, monkeypatch, asked):
    registry, engine, token, recorded = _lost_family_start(tmp_path, monkeypatch, kept=False)
    engine.serve("newer")
    asked.clear()
    payload = _start(registry, retry_of=token)
    assert payload["status"] == "started", payload
    (_first_key, _s, first_body), (key, store, body) = engine.creates
    assert (key, store, body) == (token, "store-a", recorded) and body == first_body, "the exact body under its key"
    assert (body["model"], body["effort"], asked) == ("family/neon", "low", ["family/neon"])
    assert [key for _kind, key, _body in engine.lookups] == [token], "looked up before the replay"


@pytest.mark.parametrize("accepted", [False, True], ids=["lookup-miss", "accepted"])
def test_explicit_retry_of_non_strict_cursor_window_is_lookup_only_even_when_supported(
        tmp_path, monkeypatch, asked, accepted):
    engine = _FamilyEngine(tmp_path)
    engine.serve("context")  # the engine would accept a strict window and supports lookup in this store
    monkeypatch.setattr(cx, "ClaudexorGateway", lambda *_a, **_k: engine.gateway())
    registry, token = _delegate_registry(tmp_path, monkeypatch), "inv-old-window"
    request = {"prompt": "Summarize.", "instructions": "Read only.", "authPreference": "subscription",
               "mode": "ask", "access": "readonly", "scope": {"kind": "project", "root": str(tmp_path)},
               "harnesses": ["cursor"], "primaryHarness": "cursor", "model": WINDOW, "effort": "xhigh"}
    assert c.record_start_requested(tmp_path, run_id="", task_id="t-family", invocation_id=token,
                                    idempotency_key=token, request=request, route="cursor", project_id="prj-existing",
                                    project_owned=False, daemon_store_id=engine.store, store_identity_unproven=False)
    if accepted:
        engine.accept(token, request)  # the original wire send was accepted but its reply never reached this process
    payload = _start(registry, retry_of=token)
    record = c.invocation_record(tmp_path, token)
    if accepted:
        assert (payload["status"], payload["run_id"], payload["recovered_without_start"]) == ("started", "run-1", True)
        assert record["state"] == "started" and not asked
        assert ("GET", "/v2/agent-capabilities") not in engine.paths
    else:
        assert (payload["status"], payload["reason"], payload["pending_invocation_id"]) == (
            "refused", "model_context_not_strict", token), payload
        assert "stays pending and its outcome unknown" in payload["detail"]
        assert "before starting another run" in payload["detail"]
        assert record["state"] == "pending" and asked == [WINDOW]
    assert engine.lookups == [("run", token, request)] and not engine.creates


@pytest.mark.parametrize("catalog", ["older", "malformed"])
def test_the_sweep_binds_a_found_family_start_with_no_post_and_no_family_question(
        tmp_path, monkeypatch, asked, catalog):
    _registry, engine, token, accepted = _lost_family_start(tmp_path, monkeypatch, kept=True)
    engine.serve(catalog)
    asked.clear()
    _sweep(tmp_path, engine)
    held, = _held(tmp_path, token)
    assert held.run_id == accepted["run"] and len(engine.creates) == 1 and asked == []


def test_a_review_seat_that_finds_its_accepted_family_start_sends_nothing_and_asks_nothing(
        tmp_path, monkeypatch, fake_route, asked):
    from tests._review_session_route_shared import _run_session_directly, _terminal_detail

    request = {"prompt": "review this", "instructions": "stored", "authPreference": "subscription", "mode": "ask",
               "access": "readonly", "scope": {"kind": "project", "root": "/tmp/fake-repo"},
               "harnesses": ["fake-review"], "primaryHarness": "fake-review", "maxSeconds": 30,
               "model": "family/fake-neon", "effort": "low"}
    _record_pending_review_invocation(tmp_path, invocation_id="inv-seat", daemon_store_id="store-a", request=request)
    reads = []

    def lookup_run(self, sent, *, idempotency_key):
        reads.append(idempotency_key)
        return {"status": "found", "storeId": "store-a",
                "handle": {"jobId": "job-seat", "runId": "run-1", "state": "succeeded"}}
    monkeypatch.setattr(fake_route, "store_identity", "store-a", raising=False)
    monkeypatch.setattr(fake_route, "operations", lambda self, **_kw: LOOKUPS + OLDER, raising=False)
    monkeypatch.setattr(fake_route, "lookup_run", lookup_run, raising=False)
    fake_route.detail = _terminal_detail('{"findings": []}', conformance="passed")
    facts = _run_session_directly(tmp_path, retry_state={"pending_invocation_id": "inv-seat"})
    assert (facts["run_id"], facts["idempotent_recovery"], reads, asked) == ("run-1", True, ["inv-seat"], [])
    assert [sent for gateway in fake_route.instances for sent in gateway.start_requests] == []
