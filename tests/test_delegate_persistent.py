"""Persistent reasoning for one delegated task (``ouroboros.persistent_reasoning``).

My human's words choose it; an Auto-effort session row naming one model runs it; the start sends the mode and no
ordinary level only when the engine and the harness declare it, else nothing is sent; a continuation follows its
run's mode and exact harness/model, not its account; a physical retry retains both the existing invocation and its
compatibility requirement. A scheduled child's first start alone carries it, and only a native turn confirms it."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from ouroboros import delegate_custody as custody, delegate_custody_current
from ouroboros import persistent_reasoning as persistent
from ouroboros.delegate_shared import delegate_payload
from tests._delegated_transport_shared import (  # noqa: F401 -- autouse transport fixture
    Engine as TransportEngine,
    _delegate_registry,
    _delegating_ctx,
    _owned_gateway_uses_each_test_transport,
    _rows,
    _transport_snapshot,
)

TASK = "t-nanny"
WORDS = "run this one on the Codex row in Persistent mode"
SAID = f"It is a hard task: {WORDS}, please."
KEYS = ("continueFrom", "reasoningMode", "strictModel")
CATALOG_GET = ("GET", "/v2/agent-capabilities")


class _Engine:
    """A serving engine that continues runs; its catalog declares Persistent unless ``keys``/``modes`` narrow it."""

    engine_version = "3.22.0"

    def __init__(self, keys=KEYS, modes=("persistent",)):
        self.calls, self.keys, self.modes = [], keys, modes

    def handshake(self, **_kw): return {}
    def agent_capabilities(self, **_kw):
        row = {"enabled": True, "status": "ok",
               "accessProfilesSupported": ["readonly", "workspace_write", "full"]}
        return {**({"runControlKeys": list(self.keys)} if self.keys is not None else {}),
                "harnesses": [{**row, "id": lane, **({"reasoningModes": list(self.modes)} if self.modes is not None else {})}
                              for lane in ("some-route", "other-route")]}
    def quota_snapshots(self): return []
    def find_project_id(self, root): return "prj-existing"
    def register_project(self, root): return "prj-new"
    def remove_project(self, project_id): return {}
    def ensure_full_access(self, root): return {}
    def start_run(self, request, *, idempotency_key=""):
        self.calls.append(request)
        return {"runId": f"run-{len(self.calls)}", "runDir": f"/tmp/run-{len(self.calls)}"}
    def close(self): pass


def _serve(monkeypatch, engine):
    import ouroboros.tools.delegate as delegate
    from ouroboros import subagent_runtime
    from ouroboros.gateways import claudexor as gw

    monkeypatch.setattr(gw, "ClaudexorGateway", lambda *a, **k: engine)
    # The real actor preparation reads the start's own selection (the fixture's stand-in would drop its decision).
    monkeypatch.setattr(delegate, "prepare_delegate_start_actor", subagent_runtime.prepare_delegate_start_actor)


def _start(tmp_path, monkeypatch, engine, *, said=SAID, pin="", **spec):
    """One ``delegate_start`` as the tool reaches ``exact_start``: a read-only Auto session row naming one model.
    Returns (the request the engine received or None, the payload, the context)."""
    import ouroboros.tools.delegate as delegate
    from ouroboros import subagent_runtime, subagents

    monkeypatch.setenv("OUROBOROS_SUBAGENT_HARNESS", "some-route=weak-model")
    _serve(monkeypatch, engine)
    delegate._CUSTODY.clear()
    ctx = _delegating_ctx(tmp_path, acting=False, task_id=TASK)
    ctx._owner_directives = [{"source": "initial_user", "content": said}]
    spec.setdefault("snapshot", {**_transport_snapshot(subagents.get_subagent_harness(), "readonly"), "effort": pin})
    sent = len(engine.calls)
    payload = json.loads(subagent_runtime.exact_start(ctx, "finish the work", spec).text)
    delegate._CUSTODY.clear()
    return (engine.calls[-1] if len(engine.calls) > sent else None), payload, ctx


def _settle(tmp_path, run_id, task=TASK):
    assert custody.emit(tmp_path, custody.SETTLED, {"run_id": run_id, "task_id": task, "route": "some-route",
                                                    "state": "failed", "outcome_reason": "subscription_window_exhausted"})
    custody._CUSTODY.clear()


def _public_start(tmp_path, monkeypatch, engine_factory, task_id=TASK, *, preference=""):
    """Call the public tool as ``task_id`` and let it resolve configured rows; only the serving engine is stubbed."""
    from ouroboros import subagent_runtime as runtime
    from tests._helper_owner_words_shared import _session_row, _settings

    src = {**_session_row("original", target="some-route=weak-model", effort=""), "access": "readonly",
           "processing_preference": preference}
    alternate = {**src, "subagent_id": "different-account",
                 "route": {**src["route"], "credential_profile_id": "profile-2"}}
    model = {**src, "subagent_id": "different-model",
             "route": {**src["route"], "target_id": "some-route=other-model"}}
    harness = {**src, "subagent_id": "different-harness",
               "route": {**src["route"], "target_id": "other-route=weak-model"}}
    settings = _settings(src, alternate, model, harness)
    if preference == "fast":
        from ouroboros.remote_placement import bind_agent_fast

        bind_agent_fast(settings, "original", {})
    monkeypatch.setattr(runtime, "runtime_subagent_settings", lambda **_kw: settings)
    import ouroboros.tools.delegate as delegate
    from ouroboros.gateways import claudexor as gw

    monkeypatch.setattr(gw, "ClaudexorGateway", lambda *_a, **_kw: engine_factory())
    monkeypatch.setattr(delegate, "prepare_delegate_start_actor", runtime.prepare_delegate_start_actor)
    registry = _delegate_registry(tmp_path, monkeypatch, task_id=task_id)
    registry._ctx._owner_directives = [{"source": "initial_user", "content": SAID, "msg_id": "original-words"}]

    def start(**args):
        return json.loads(registry.execute_result("delegate_start", args).text)

    return start


def test_my_humans_words_send_the_mode_and_no_level_and_custody_keeps_what_was_sent(tmp_path, monkeypatch):
    engine = _Engine()
    request, payload, ctx = _start(tmp_path, monkeypatch, engine, persistent=WORDS)
    assert payload["status"] == "started", payload
    assert (request["reasoningMode"], request["strictModel"], request["authPreference"]) == ("persistent", True, "subscription")
    assert "effort" not in request and request["harnesses"] == ["some-route"] and request["model"] == "weak-model"
    assert payload["persistent"]["origin"] == "owner_words" and payload["persistent"]["basis"]["source"] == "initial_user"
    sent = delegate_custody_current.run(custody.custody_root(ctx), payload["run_id"]).request_event["persistent"]
    assert (sent["requested"], sent["submitted"], sent["origin"]) == ("persistent", "persistent", "owner_words")
    # The same row without words starts an ordinary run: no mode, no strict model, its own level.
    request, payload, _ctx = _start(tmp_path, monkeypatch, engine)
    assert payload["status"] == "started" and "persistent" not in payload, payload
    assert "reasoningMode" not in request and "strictModel" not in request and request.get("effort")


@pytest.mark.parametrize("engine,code", [
    (_Engine(keys=None), "persistent_engine_unsupported"),  # an engine that declares no run controls
    (_Engine(keys=("continueFrom", "strictModel")), "persistent_engine_unsupported"),
    (_Engine(modes=None), "persistent_harness_unsupported"),  # the harness lists no reasoning modes
    (_Engine(modes=("standard",)), "persistent_harness_unsupported"),
])
def test_an_engine_or_harness_without_the_mode_sends_nothing(tmp_path, monkeypatch, engine, code):
    request, payload, _ctx = _start(tmp_path, monkeypatch, engine, persistent=WORDS)
    assert request is None and engine.calls == []
    assert (payload["reason"], payload["definitely_unrun"]) == (code, True), payload
    assert "No run in another mode took Persistent's place" in payload["detail"]


@pytest.mark.parametrize("selector", ["retry_of", "continue_from"])
@pytest.mark.parametrize("supported", [False, True], ids=["unavailable", "available"])
def test_blank_public_start_selectors_do_not_change_persistent_intent(tmp_path, monkeypatch, selector, supported):
    engine = _Engine(modes=("persistent",) if supported else ("standard",))
    start = _public_start(tmp_path, monkeypatch, lambda: engine)
    payload = start(subagent_id="original", prompt="Finish the work", persistent=WORDS, **{selector: " \t "})
    if not supported:
        assert payload["reason"] == "persistent_harness_unsupported" and payload["definitely_unrun"], payload
        assert not engine.calls
    else:
        assert payload["status"] == "started", payload
        [request] = engine.calls
        assert request["reasoningMode"] == "persistent" and request["strictModel"] is True
        assert not {"effort", "continueFrom"} & request.keys()


@pytest.mark.parametrize("change,code,host", [
    ({"said": "Something else entirely."}, "persistent_words_unverified", "TOOL_ARG_ERROR"),
    ({"pin": "high"}, "persistent_effort_conflict", "TOOL_REPORTED_FAILURE"),  # my human's pin locks the row's level
    ({"effort": "xhigh"}, persistent.SELECTOR_CONFLICT, "TOOL_ARG_ERROR"),  # an ordinary level beside the mode
    ({"mode": "plan"}, persistent.SELECTOR_CONFLICT, "TOOL_ARG_ERROR"),  # the mode runs ask and agent turns
    ({"retry_of": "inv-1", "snapshot": None}, "retry_selector_conflict", "TOOL_ARG_ERROR"),  # a retry replays its request
])
def test_words_that_are_not_my_humans_or_a_row_that_cannot_run_it_send_nothing(tmp_path, monkeypatch, change, code, host):
    """The call's own argument conflicts are the caller's fault; the row's lock is the row's. Each Persistent refusal
    is a definite no-run, and unverified words name this argument's repair and the ordinary start as another choice."""
    engine = _Engine()
    request, payload, _ctx = _start(tmp_path, monkeypatch, engine, persistent=WORDS, **change)
    assert request is None and (payload["reason"], payload["host_code"]) == (code, host), payload
    assert bool(payload.get("definitely_unrun")) == code.startswith("persistent_"), payload
    if code == "persistent_words_unverified":
        assert "An ordinary start is a separate choice. Nothing was started." in payload["detail"], payload
        assert "owner_words" not in payload["detail"] and "omit persistent" not in payload["detail"]


@pytest.mark.parametrize("target,pin,asked,code", [
    ("some-route=weak-model", "", "auto", ""),
    ("some-route=weak-model", "high", "", "persistent_effort_conflict"),
    ("cursor=grok-4.7-xhigh-fast", "", "", "persistent_effort_conflict"),  # a level the model name carries
    ("some-route=weak-model", "", "high", persistent.SELECTOR_CONFLICT),  # the call's own level, not the row's
    ("some-route=weak-model", "high", "high", persistent.SELECTOR_CONFLICT),
    ("some-route=auto", "", "", "persistent_needs_concrete_model"),
    ("some-route=family/auto", "", "", "persistent_needs_concrete_model"),
    ("some-route", "", "", "persistent_needs_concrete_model"),
])
def test_only_an_auto_effort_session_row_naming_one_model_runs_it(target, pin, asked, code):
    snapshot = {"route": {"kind": "agent_session", "target_id": target}, "effort": pin}
    assert persistent.locked_effort(snapshot, asked)[0] == code
    api = {"route": {"kind": "api_model", "target_id": "openai::gpt-model"}, "effort": ""}
    assert persistent.locked_effort(api)[0] == "persistent_needs_agent_session"
    for row in (snapshot, api):  # an explicit argument conflict answers before any row's lock
        assert persistent.locked_effort(row, "auto", "plan")[0] == persistent.SELECTOR_CONFLICT


def test_the_gate_refuses_an_unread_catalog_and_plan_turns_and_leaves_ordinary_starts_alone(tmp_path):
    ctx = _delegating_ctx(tmp_path, acting=False, task_id=TASK)
    chosen, route = {"effort_fact": persistent.persistent_fact("owner_words")}, SimpleNamespace(route_id="some-route")

    class Unread:
        engine_version = ""
        def agent_capabilities(self): raise OSError("engine away")

    def gate(gateway, mode="ask", actor=chosen):
        result, catalog = persistent.start_gate(ctx, gateway, actor, route, SimpleNamespace(mode=mode))
        assert (catalog is not None) == (result is None and actor is chosen)
        return result if result is None else delegate_payload(result)["reason"]

    assert gate(Unread()) == "persistent_engine_unread" and gate(_Engine(), "plan") == "persistent_mode_unsupported"
    assert gate(_Engine(), "agent") is None and gate(Unread(), actor={"effort_fact": {"source": "auto"}}) is None


@pytest.mark.parametrize("carrier", ["auto", "packet"])
def test_public_continuation_binds_persistent_mode_to_the_predecessors_harness_and_model(tmp_path, monkeypatch, carrier):
    engine = _Engine()
    start = _public_start(tmp_path, monkeypatch, lambda: engine)
    first = start(subagent_id="original", prompt="Finish the work", persistent=WORDS)
    assert first["status"] == "started", first
    _settle(tmp_path, first["run_id"])
    options = {"continue_from": first["run_id"], "continue_carrier": carrier}
    for actor in ("different-model", "different-harness"):
        refused = start(subagent_id=actor, **options)
        assert (refused["reason"], refused["definitely_unrun"]) == ("persistent_continuation_target_mismatch", True), refused
        assert len(engine.calls) == 1
    refused = start(subagent_id="original", persistent=WORDS, **options)
    assert refused["reason"] == "persistent_continuation_conflict" and len(engine.calls) == 1, refused

    # Same exact target, different account and selected row: permitted, not pinned to the old profile.
    payload = start(subagent_id="different-account", **options)
    assert payload["status"] == "started", payload
    prior, request = engine.calls
    assert request["continueFrom"] == first["run_id"] and request["continueCarrier"] == carrier
    assert (request["harnesses"], request["model"], request["credentialProfileId"]) == (["some-route"], "weak-model", "profile-2")
    assert prior["credentialProfileId"] == "profile-1"
    assert (request["reasoningMode"], request["strictModel"], request["authPreference"]) == ("persistent", True, "subscription")
    assert "effort" not in request and payload["persistent"]["origin"] == "continuation"


def test_public_ordinary_continuation_allows_a_different_executor(tmp_path, monkeypatch):
    engine = _Engine()
    start = _public_start(tmp_path, monkeypatch, lambda: engine)
    first = start(subagent_id="original", prompt="Finish the work")
    assert first["status"] == "started", first
    _settle(tmp_path, first["run_id"])
    continued = start(subagent_id="different-model", continue_from=first["run_id"], continue_carrier="packet")
    assert continued["status"] == "started" and "executor_changed" in continued["continuation"]["advice"], continued
    request = engine.calls[-1]
    assert request["model"] == "other-model" and request.get("effort")
    assert "reasoningMode" not in request and "strictModel" not in request


def test_public_continuation_never_submits_ordinary_effort_when_a_predecessor_read_is_missing(tmp_path, monkeypatch):
    from ouroboros import delegate_continuation as continuation

    engine = _Engine()
    start = _public_start(tmp_path, monkeypatch, lambda: engine)
    first = start(subagent_id="original", prompt="Finish the work", persistent=WORDS)
    _settle(tmp_path, first["run_id"])
    options = {"subagent_id": "original", "continue_from": first["run_id"]}
    with monkeypatch.context() as gap:
        # A predecessor only visible at the floor cannot get ordinary effort from the earlier selection.
        gap.setattr(continuation, "predecessor_for_start", lambda *_a: None)
        refused = start(**options)
        assert (refused["reason"], refused["definitely_unrun"]) == ("persistent_continuation_unread", True), refused

    def unreadable(*_a):
        raise OSError("store busy")

    monkeypatch.setattr(delegate_custody_current, "run", unreadable)
    refused = start(**options)
    assert (refused["reason"], refused["definitely_unrun"]) == ("continuation_source_unknown", True), refused
    assert len(engine.calls) == 1


def test_public_continuation_answers_its_custody_floors_before_any_engine_or_its_mode(tmp_path, monkeypatch):
    """A run this task cannot continue (another task's, one still live) answers with that floor before any gateway
    is built or catalog read, whatever row or effort the start chose, so the mode it ran in never shows. A held
    Persistent run answers its target, then the start's own effort argument, still before any engine."""

    class Spy(_Engine):
        """Counts the gateways starts build and the catalogs they read; only some-route serves Persistent."""

        def __init__(self):
            super().__init__()
            self.built = self.reads = 0

        def __call__(self):
            self.built += 1
            return self

        def agent_capabilities(self, **kw):
            self.reads += 1
            catalog = super().agent_capabilities(**kw)
            catalog["harnesses"][1].pop(persistent.HARNESS_MODES)  # other-route lists no reasoning modes
            return catalog

    spy = Spy()
    foreign = _public_start(tmp_path, monkeypatch, spy, task_id="t-other")(
        subagent_id="original", prompt="Their own work", persistent=WORDS)
    assert foreign["status"] == "started", foreign
    _settle(tmp_path, foreign["run_id"], task="t-other")
    start = _public_start(tmp_path, monkeypatch, spy)
    live = start(subagent_id="original", prompt="Work still running", persistent=WORDS)
    held = start(subagent_id="original", prompt="Work that stopped", persistent=WORDS)
    assert live["status"] == held["status"] == "started", (live, held)
    _settle(tmp_path, held["run_id"])
    seen = (spy.built, spy.reads, len(spy.calls))
    for source, actor, effort, code in (
        (foreign, "original", "auto", "continuation_source_not_owned"),
        (foreign, "different-harness", "high", "continuation_source_not_owned"),
        (live, "different-harness", "auto", "continuation_source_not_terminal"),
        (live, "original", "high", "continuation_source_not_terminal"),
        (held, "different-harness", "auto", "persistent_continuation_target_mismatch"),
        (held, "original", "high", persistent.SELECTOR_CONFLICT),
    ):
        refused = start(subagent_id=actor, continue_from=source["run_id"], effort=effort)
        assert (refused["reason"], refused["definitely_unrun"]) == (code, True), refused
        assert (spy.built, spy.reads, len(spy.calls)) == seen, (code, refused)
    assert refused["host_code"] == "TOOL_ARG_ERROR" and "omit effort high" in refused["detail"], refused

    continued = start(subagent_id="original", continue_from=held["run_id"])
    assert continued["status"] == "started" and continued["persistent"]["origin"] == "continuation", continued
    assert (spy.calls[-1]["continueFrom"], spy.calls[-1]["reasoningMode"]) == (held["run_id"], "persistent")


@pytest.fixture
def persistent_retry_transport(tmp_path, monkeypatch):
    import httpx

    monkeypatch.setenv("OUROBOROS_PROMPT_CACHE_TTL", "1h")

    class Engine(TransportEngine):
        post_accept_error = False

        def __call__(self, request):
            operation = (request.method, request.url.path)
            if operation == CATALOG_GET:
                self.paths.append(operation)
                return httpx.Response(200, json=catalog.agent_capabilities())
            response = super().__call__(request)
            if self.post_accept_error and operation == ("POST", "/v2/runs"):
                assert response.is_success  # the keyed command exists before the HTTP error goes back
                self.commands[response.json()["jobId"]]["state"] = "failed"
                return httpx.Response(400, json={"code": "start_failed", "message": "The start ended in error",
                                                 "retryable": False})
            return response

    catalog, engine = _Engine(), Engine(tmp_path, lookup=False)
    return _public_start(tmp_path, monkeypatch, engine.gateway, preference="fast"), engine, catalog


@pytest.mark.parametrize("words, access, reason", [
    ("", "readonly", ""), (WORDS, "readonly", ""),
    (WORDS, "full", "access_profile_unsupported:readonly"),
], ids=["ordinary", "persistent", "persistent-route-refusal"])
def test_public_start_shares_admission_catalog_with_request_options(persistent_retry_transport, monkeypatch, words, access, reason):
    start, engine, catalog = persistent_retry_transport
    original = catalog.agent_capabilities

    def capabilities():
        value = original()
        first = engine.paths.count(CATALOG_GET) == 1
        value["harnesses"][0].update(
            accessProfilesSupported=[access],
            promptCacheTtls=["1h" if first else "5m"],
            processingPreferences=["fast" if first else "standard"],
        )
        return value

    monkeypatch.setattr(catalog, "agent_capabilities", capabilities)
    payload = start(subagent_id="original", prompt="Finish the work", **({"persistent": words} if words else {}))
    if reason:
        assert (payload["reason"], payload["definitely_unrun"]) == (reason, True), payload
        assert not engine.creates
    else:
        assert payload["status"] == "started", payload
        (_, _, request), = engine.creates
        # An independent read would see only 5m and standard, omitting the requested fields.
        assert request["promptCacheTtl"] == payload["prompt_cache_ttl"]["submitted"] == "1h"
        assert request["processingPreference"] == payload["processing"]["submitted"] == "fast"
        if words:
            assert request["reasoningMode"] == "persistent" and "effort" not in request
        else:
            assert "reasoningMode" not in request and request.get("effort")
    assert engine.paths.count(CATALOG_GET) == 1, engine.paths
    if not reason:
        # Another fresh start is entitled to its own current reply, not the first one's declaration.
        later = start(subagent_id="original", prompt="Check the next work", **({"persistent": words} if words else {}))
        assert later["status"] == "started", later
        assert len(engine.creates) == engine.paths.count(CATALOG_GET) == 2
        assert {"promptCacheTtl", "processingPreference"}.isdisjoint(engine.creates[-1][2])
        assert later["prompt_cache_ttl"]["reason"] == "harness_unsupported"
        assert later["processing"]["reason"] == "processing_not_submitted"


def test_public_start_binds_accepted_work_behind_an_http_error_with_its_persistent_basis(tmp_path, persistent_retry_transport):
    start, engine, _catalog = persistent_retry_transport
    engine.lookup = engine.post_accept_error = True
    payload = start(subagent_id="original", prompt="Finish the work", persistent=WORDS)
    [(token, store, request)] = engine.creates
    [accepted] = engine.commands.values()
    assert engine.lookups == [("run", token, request)]
    assert engine.paths.count(CATALOG_GET) == 1, engine.paths
    assert request["reasoningMode"] == "persistent" and request["strictModel"] is True and "effort" not in request
    assert (payload["status"], payload["run_id"], payload["invocation_id"]) == ("started", accepted["run"], token), payload
    assert payload["recovered_without_start"] and payload["custody_durable"]
    assert payload["lookup"]["start_refusal"] == {"code": "start_failed", "status": 400}
    assert payload["lookup"]["state"] == "failed"  # starting the accepted command is not a success verdict
    expected = {"requested": "persistent", "submitted": "persistent", "origin": "owner_words",
                "basis": {"source": "initial_user", "msg_id": "msg original-words"}}
    assert payload["persistent"] == expected
    [bound] = _rows(tmp_path, custody.STARTED, token)
    assert bound["start_refusal"] == payload["lookup"]["start_refusal"]
    held = delegate_custody_current.run(tmp_path, accepted["run"])
    assert held.daemon_store_id == store and held.request_event["persistent"] == expected
    assert not custody.pending_invocations(tmp_path)


@pytest.mark.parametrize("lookup", [True, False], ids=["accepted-lookup", "unproven-store"])
def test_public_retry_reads_accepted_work_before_checking_compatibility_for_a_replay(tmp_path, persistent_retry_transport, lookup):
    start, engine, catalog = persistent_retry_transport
    engine.lose = 1
    first = start(subagent_id="original", prompt="Finish the work", persistent=WORDS)
    assert first["reason"] == "daemon_unreachable", first
    token = first["pending_invocation_id"]
    [original] = engine.creates
    assert original[2]["reasoningMode"] == "persistent" and "effort" not in original[2]
    [accepted] = engine.commands.values()
    recorded = custody.invocation_record(tmp_path, token)
    assert (recorded["handshake_store_id"], recorded["daemon_store_id"], recorded["store_identity_unproven"]) == (
        engine.store, "", True)

    # Same serving store; this catalog now no longer supports the mode. Its read path can still recover the run.
    catalog.keys = ("continueFrom", "strictModel")
    engine.lookup = lookup
    engine.paths.clear()
    retried = start(retry_of=token)
    assert engine.creates == [original]
    if lookup:
        assert (retried["status"], retried["run_id"], retried["recovered_without_start"]) == (
            "started", accepted["run"], True), retried
        assert ("GET", "/v2/agent-capabilities") not in engine.paths
        bound = delegate_custody_current.run(tmp_path, accepted["run"])
        assert bound.daemon_store_id == engine.store and bound.request_event["persistent"]["submitted"] == "persistent"
        return

    assert (retried["reason"], retried["pending_invocation_id"]) == ("persistent_engine_unsupported", token), retried
    assert not retried.get("definitely_unrun")
    catalog.keys = KEYS
    retried = start(retry_of=token)
    assert (retried["reason"], retried["pending_invocation_id"]) == ("invocation_store_unproven", token), retried
    assert not retried.get("definitely_unrun") and custody.invocation_record(tmp_path, token)["state"] == "pending"
    assert engine.creates == [original] and list(engine.commands.values()) == [accepted]


def test_restart_sweep_retains_incompatible_persistent_replay_but_can_bind_accepted_work(tmp_path, persistent_retry_transport):
    from ouroboros.delegate_custody_reconcile import _recover_pending_invocation

    _, engine, catalog = persistent_retry_transport
    key = "sweep-persistent-start"
    body = {"prompt": "Finish the work", "scope": {"kind": "project", "root": str(tmp_path)}, "mode": "ask",
            "access": "readonly", "harnesses": ["some-route"], "primaryHarness": "some-route", "model": "weak-model",
            "authPreference": "subscription", "strictModel": True, "reasoningMode": "persistent"}
    gateway = engine.gateway()
    try:
        receipt = gateway.start_run(body, idempotency_key=key)
        store = custody.admitted_store_id(receipt)
        assert store == engine.store and store  # proof from the admitted POST, not from the handshake
        assert custody.record_start_requested(tmp_path, run_id="", task_id=TASK, invocation_id=key,
                                              idempotency_key=key, request=body, route="some-route", project_id="prj-existing",
                                              project_owned=False, daemon_store_id=store, store_identity_unproven=False)
        [record] = custody.pending_invocations(tmp_path)
        [original] = engine.creates
        catalog.keys = ("continueFrom", "strictModel")
        engine.lookup = True
        engine.answer = (200, {"status": "not_found", "storeId": store})  # a lookup miss is not proof of absence
        retained = _recover_pending_invocation(tmp_path, gateway, record, may_read=True)
        assert (retained["action"], retained["reason"]) == ("invocation_retained", "persistent_engine_unsupported"), retained
        assert engine.creates == [original] and custody.invocation_record(tmp_path, key)["state"] == "pending"

        # A readable, accepted run is recoverable even though this engine cannot accept a new Persistent POST.
        engine.answer = None
        engine.paths.clear()
        _recover_pending_invocation(tmp_path, gateway, record, may_read=True)
        bound = delegate_custody_current.run(tmp_path, receipt["runId"])
        assert bound is not None and bound.invocation_id == key and bound.daemon_store_id == store
        assert engine.creates == [original] and ("GET", "/v2/agent-capabilities") not in engine.paths
    finally:
        gateway.close()


def test_public_physical_retry_requires_persistent_support_and_the_proven_admitting_store(tmp_path, persistent_retry_transport):
    start, engine, catalog = persistent_retry_transport
    token = "receipt-bound-persistent-start"
    request = {"prompt": "Finish the work", "instructions": "Keep the result.",
               "scope": {"kind": "project", "root": str(tmp_path)}, "mode": "ask", "access": "readonly",
               "harnesses": ["some-route"], "primaryHarness": "some-route", "model": "weak-model",
               "authPreference": "subscription", "strictModel": True, "reasoningMode": "persistent"}
    gateway = engine.gateway()
    try:
        receipt = gateway.start_run(request, idempotency_key=token)
    finally:
        gateway.close()
    [original] = engine.creates
    # A retained request with an admitting-store receipt, but no bound local run. This is a different
    # fixture from a lost POST response: it uses the proof in the POST receipt, never the handshake.
    store_id = custody.admitted_store_id(receipt)
    assert store_id == engine.store and store_id
    assert custody.record_start_requested(
        tmp_path, run_id="", task_id=TASK, invocation_id=token, idempotency_key=token, request=request,
        route="some-route", project_id="prj-existing", project_owned=False,
        daemon_store_id=store_id, store_identity_unproven=False)

    catalog.keys = ("continueFrom", "strictModel")
    refused = start(retry_of=token)
    assert (refused["reason"], refused["pending_invocation_id"]) == ("persistent_engine_unsupported", token), refused
    assert not refused.get("definitely_unrun") and engine.creates == [original]
    catalog.keys = KEYS
    engine.store = "store-b"
    refused = start(retry_of=token)
    assert (refused["reason"], refused["pending_invocation_id"]) == ("invocation_store_unproven", token), refused
    assert engine.creates == [original] and custody.invocation_record(tmp_path, token)["state"] == "pending"

    engine.store = store_id
    engine.paths.clear()
    retried = start(retry_of=f"  {token}  ")
    assert retried["status"] == "started" and retried["idempotent_recovery"], retried
    assert retried["run_id"] == receipt["runId"] and not retried.get("recovered_without_start"), retried
    assert engine.creates == [original, original]
    assert engine.paths.count(CATALOG_GET) == 1, engine.paths
    assert len(engine.commands) == 1 and not custody.pending_invocations(tmp_path)
    assert delegate_custody_current.run(tmp_path, receipt["runId"]).daemon_store_id == store_id


def test_a_scheduled_childs_first_start_alone_carries_the_mode(tmp_path, monkeypatch):
    """The real ``schedule_subagent`` captures the words; dispatch decides Persistent; the work order's first
    assignment start sends it with the words' basis, even after its nanny ran independent work. A later fresh start
    of the same work order, in this episode or a restored one, runs at an ordinary level and says so; the nanny
    cannot add words of its own; unreadable first-start custody sends nothing and does not claim no-run. The
    assigned readonly Agent's packet continuation keeps both that shape and the selected reasoning mode."""
    import ouroboros.subagent_runtime as runtime
    from ouroboros.subagent_bootstrap import _prepare_actor_first_bootstrap
    from ouroboros.tools.registry import ToolContext
    from tests._helper_owner_words_shared import _session_row, _settings, root_context, schedule

    leaf = {**_session_row(target="some-route=weak-model", effort=""), "access": "readonly"}
    owner = [{"source": "initial_user", "content": SAID}]
    pinned = root_context(tmp_path, _settings({**leaf, "effort": "high"}), monkeypatch)
    pinned._owner_directives = owner
    assert "persistent_effort_conflict" in schedule(pinned, persistent=WORDS)
    ctx = root_context(tmp_path, _settings(leaf), monkeypatch)
    ctx._owner_directives = owner
    assert "omit effort" in schedule(ctx, persistent=WORDS, effort="high")
    assert "mode agent or ask" in schedule(ctx, persistent=WORDS, mode="plan")
    unverified = schedule(ctx, persistent="words nobody said")
    assert unverified.startswith("⚠️ TOOL_ARG_ERROR (schedule_subagent): persistent:"), unverified
    assert schedule(ctx, persistent=WORDS, mode="agent").startswith("Subagent request queued")
    event = [e for e in ctx.pending_events if e["type"] == "schedule_subagent"][-1]
    assert event["persistent"]["origin"] == "scheduled"

    engine = _Engine()
    _serve(monkeypatch, engine)
    rec = runtime.resolve_configured_actor_dispatch(event, task_type="task").record_fields()
    assert (rec["effort_level"], rec["effort_requested"], rec["effort_source"]) == ("", "", "persistent")
    child = {"id": "child", "configured_subagent": event["configured_subagent"], "task_contract": {"objective": "Build"},
             "delegated_mode": event["delegated_mode"],
             "persistent": event["persistent"],  # the scheduled intent a restored episode reads its basis from
             **{key: rec[key] for key in ("effort_level", "effort_requested", "effort_source")}}

    def episode():
        leaf_ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path)
        leaf_ctx.task_id, leaf_ctx.active_effort = "child", "high"
        leaf_ctx._owner_directives = owner  # the parent's words reach the child; its nanny cites none of them
        _prepare_actor_first_bootstrap(leaf_ctx, child, None)
        return leaf_ctx

    leaf_ctx = episode()
    words = json.loads(runtime.delegate_start_entry(leaf_ctx, "", persistent=WORDS).text)
    assert (words["reason"], words["host_code"]) == ("persistent_words_unverified", "TOOL_ARG_ERROR"), words
    assert engine.calls == []
    with monkeypatch.context() as unread:
        unread.setattr(runtime, "_before_first_work_order_start", lambda *_a: (None, ""))
        unknown = json.loads(runtime.delegate_start_entry(leaf_ctx, "").text)
    assert unknown["reason"] == "initial_invocation_unknown" and not unknown.get("definitely_unrun"), unknown
    assert engine.calls == []

    leaf_ctx = episode()  # restored before its first start: nothing was sent, so the decision still stands
    # Its nanny's own independent run is an ordinary run, not the work order's first assignment start.
    independent = json.loads(runtime.delegate_start_entry(
        leaf_ctx, "Check the build log first", subagent_id="session-builder").text)
    assert independent["status"] == "started" and "persistent" not in independent, independent
    assert not {"reasoningMode", "persistent_replacement"} & engine.calls[-1].keys()
    assert "Persistent" not in str(independent.get("note") or "")
    _settle(tmp_path, independent["run_id"], task="child")
    first = json.loads(runtime.delegate_start_entry(leaf_ctx, "", continue_from=" \t ").text)
    assert first["status"] == "started", first
    assigned = engine.calls[-1]
    assert (assigned["reasoningMode"], assigned["mode"], assigned["access"]) == ("persistent", "agent", "readonly")
    assert "effort" not in assigned
    assert first["persistent"]["origin"] == "scheduled" and first["persistent"]["basis"] == event["persistent"]["basis"]
    _settle(tmp_path, first["run_id"], task="child")
    followup = {"continue_from": f"  {first['run_id']}  ", "continue_carrier": "packet"}
    sent = len(engine.calls)
    bad_placement = json.loads(runtime.delegate_start_entry(
        leaf_ctx, "Summarize the result", directory_strategy="copy", scope_paths=["draft"], **followup).text)
    assert bad_placement["reason"] == "directory_execution_unavailable" and bad_placement["definitely_unrun"]
    assert len(engine.calls) == sent
    continued = json.loads(runtime.delegate_start_entry(leaf_ctx, "Summarize the result", **followup).text)
    assert continued["status"] == "started" and continued["persistent"]["origin"] == "continuation", continued
    request = engine.calls[-1]
    assert (request["continueFrom"], request["continueCarrier"]) == (first["run_id"], "packet")
    assert {key: request[key] for key in ("mode", "access", "reasoningMode", "strictModel", "model")} == {
        key: assigned[key] for key in ("mode", "access", "reasoningMode", "strictModel", "model")}
    assert not {"execution", "effort"} & request.keys()
    for later in (leaf_ctx, episode()):  # this episode after its start; a restored one finds it in custody
        sent = len(engine.calls)
        again = json.loads(runtime.delegate_start_entry(later, "One more pass over the edge cases").text)
        assert again["status"] == "started" and len(engine.calls) == sent + 1, again
        assert "reasoningMode" not in engine.calls[-1] and engine.calls[-1].get("effort") and "persistent" not in again
        assert "persistent_replacement" not in engine.calls[-1]
        assert "this start is not another Persistent run" in again["note"], again


@pytest.mark.parametrize(("mode", "restored", "lost"), [
    ("ask", False, ""), ("agent", True, ""),
    ("ask", True, "independent"), ("agent", False, "assigned"),
])
def test_an_independent_start_with_the_same_work_order_words_leaves_the_assignment_unclaimed(
        tmp_path, monkeypatch, mode, restored, lost):
    from ouroboros import delegate_documents, subagent_bootstrap, subagent_runtime as runtime
    from ouroboros.artifacts import attachment_manifest_projection, stage_task_attachments
    from ouroboros.delegate_bootstrap_identity import read_identity
    from ouroboros.knowledge import resolve_knowledge_address, write_knowledge_note
    from ouroboros.subagent_work_order import compile_external_work_order
    from tests._delegate_documents_shared import BRIEF, DocumentEngine
    from tests._helper_owner_words_shared import _session_row, _settings, root_context

    class Engine(DocumentEngine):
        def agent_capabilities(self, **kwargs):
            catalog = super().agent_capabilities(**kwargs)
            catalog["runControlKeys"] = list(KEYS)
            catalog["harnesses"][0]["reasoningModes"] = ["persistent"]
            return catalog

    actor_id = "session-builder"
    settings = _settings({**_session_row(actor_id, target="some-route=weak-model", effort=""), "access": "readonly"})
    root_context(tmp_path, settings, monkeypatch)
    actor, _ = runtime.select_subagent_snapshot(settings, subagent_id=actor_id)
    dispatch = SimpleNamespace(executor="harness", blocked=False, availability={})
    engine = Engine()
    _serve(monkeypatch, engine)

    brief = tmp_path / "brief.md"
    brief.write_bytes(BRIEF)
    docs = stage_task_attachments(tmp_path, TASK, [{"path": str(brief), "label": "brief.md"}])
    contract = {**attachment_manifest_projection(tmp_path, TASK, docs), "objective": "Inspect the brief"}
    note_text = "Use the archived review checklist."
    note = write_knowledge_note(resolve_knowledge_address(tmp_path, "review-checklist", "global"), note_text)
    assert note.ok, note.reason
    selected = {"topic": "review-checklist", "scope": "global"}
    task = {"id": TASK, "configured_subagent": actor, "delegated_mode": "agent", "task_contract": contract,
            "effort_source": "persistent", "persistent": {"origin": "scheduled"},
            "attachment_paths": ["attachments/brief.md"], "knowledge_notes": [selected]}

    def context():
        ctx = _delegating_ctx(tmp_path, acting=False, task_id=TASK)
        ctx.task_metadata.update(task_contract=contract, knowledge_notes=[selected])
        return ctx

    def busy(*_args):
        raise delegate_documents._refusal("document_import_busy", "Another start is importing the document.")

    ctx = context()
    with monkeypatch.context() as fault:
        fault.setattr(delegate_documents, "_import_lock", busy)
        wake = json.loads(subagent_bootstrap.bootstrap_before_context(ctx, task, dispatch))
    assert wake["startup"]["reason"] == "document_import_busy" and wake["startup"]["definitely_unrun"], wake
    assert not read_identity(tmp_path, TASK) and not engine.of("run")

    if lost == "independent":
        engine.faults = [("run", "lose")]
    text = compile_external_work_order(task)
    independent = delegate_payload(runtime.delegate_start_entry(ctx, text, subagent_id=actor_id, mode=mode))
    [(_, _, first_body)] = engine.of("run")
    assert (first_body["prompt"], first_body["mode"]) == (text, mode)
    assert not {"reasoningMode", "attachments", "independent_start"} & first_body.keys()
    assert note_text not in first_body["instructions"]
    if lost == "independent":
        first_id = independent["pending_invocation_id"]
    else:
        assert independent["status"] == "started", independent
        first_id = independent["invocation_id"]
        _settle(tmp_path, independent["run_id"])
    (row,) = _rows(tmp_path, custody.START_REQUESTED)
    assert row["invocation_id"] == first_id and row["independent_start"] is True, row
    assert all(row[key] == ctx._configured_actor_bootstrap[key] for key in (
        "selected_subagent_id", "config_fingerprint", "work_order_fingerprint")), row

    if restored:
        ctx = context()
        wake = json.loads(subagent_bootstrap.bootstrap_before_context(ctx, {**task, "_working_recovery": {}}, dispatch))
        assert wake["status"] == "configured_session_continuation" and len(engine.of("run")) == 1, wake
    if lost == "assigned":
        engine.faults = [("run", "lose")]
    assigned = delegate_payload(runtime.delegate_start_entry(ctx, "Start the scheduled assignment."))
    assert len(engine.of("run")) == 2
    _, second_id, body = engine.of("run")[-1]
    assert second_id != first_id
    assert (body["reasoningMode"], body["strictModel"], body["mode"]) == ("persistent", True, "agent")
    assert body["attachments"] == [{"resourceId": "res_1"}] and note_text in body["instructions"]
    assert "effort" not in body and "independent_start" not in body
    recorded = custody.invocation_record(tmp_path, second_id)
    assert recorded["request"] == body and recorded["named_notes"]["sent"][0]["topic"] == selected["topic"]

    ctx = context()
    subagent_bootstrap._prepare_actor_first_bootstrap(ctx, task, dispatch)
    receipt = json.loads(subagent_bootstrap._pre_start_leaf(ctx, task, ctx._configured_actor_bootstrap))["startup"]
    assert receipt["invocation_id"] == read_identity(tmp_path, TASK)["invocation_id"] == second_id, receipt
    assert receipt["physical_start"] == "not_repeated" and len(engine.of("run")) == 2
    assert receipt["persistent"]["origin"] == "scheduled" and "independent_start" not in receipt
    if lost == "assigned":
        assert receipt["invocation_state"] == "pending" and receipt["retry_of"] == assigned["pending_invocation_id"]
    else:
        assert receipt["invocation_state"] == "started" and receipt["run_id"] == assigned["run_id"]


def test_overlapping_first_persistent_assignment_starts_claim_only_one_invocation(tmp_path, monkeypatch):
    """After an unrun import wakes the nanny, both calls finish preparation before either can claim.

    This fixes the interleaving, not its winner; each call has its own invocation ID and the real actor lock runs.
    A sequential caller could instead see an already-consumed mode and become an ordinary replacement.
    """
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from ouroboros import delegate_documents, subagent_bootstrap, subagent_runtime
    from ouroboros.delegate_bootstrap_identity import read_identity
    from ouroboros.subagents import DelegationRoute
    from ouroboros.tools import delegate

    ctx = _delegating_ctx(tmp_path, acting=False, task_id=TASK)
    actor = _transport_snapshot(DelegationRoute("some-route", "weak-model"), "readonly")
    task = {"id": TASK, "configured_subagent": actor, "task_contract": {"objective": "Inspect the work"},
            "effort_source": "persistent", "persistent": {"origin": "scheduled"}}
    engine = _Engine()
    _serve(monkeypatch, engine)

    def busy(*_args):
        raise delegate_documents._refusal("document_import_busy", "Another start is importing the document.")

    with monkeypatch.context() as first:
        first.setattr(delegate, "attach_selected_documents", busy)
        wake = json.loads(subagent_bootstrap.bootstrap_before_context(
            ctx, task, SimpleNamespace(executor="harness", blocked=False, availability={})))
    assert wake["status"] == "configured_session_startup_fault", wake
    assert wake["startup"]["reason"] == "document_import_busy" and wake["startup"]["definitely_unrun"]
    assert not read_identity(tmp_path, TASK) and not engine.calls

    barrier = Barrier(2, timeout=20)
    observed, real_claim = [], delegate.claimed_start_request

    def overlapping_claim(*args, **kwargs):
        observed.append((kwargs["invocation_id"], kwargs["request"]["reasoningMode"]))
        barrier.wait()
        return real_claim(*args, **kwargs)

    def start(coordination):
        return delegate_payload(subagent_runtime.delegate_start_entry(ctx, coordination))

    monkeypatch.setattr(delegate, "claimed_start_request", overlapping_claim)
    with ThreadPoolExecutor(max_workers=2) as threads:
        results = list(threads.map(start, ("Begin the review", "Use the original work order")))
    assert len(observed) == 2 and {mode for _, mode in observed} == {"persistent"}, (observed, results)
    assert len({invocation_id for invocation_id, _ in observed}) == 2
    [winner] = [p for p in results if p["status"] == "started"]
    [stale] = [p for p in results if p["status"] == "refused"]
    identity = winner["invocation_id"]
    assert (stale["reason"], stale["invocation_id"], stale["host_code"]) == (
        "initial_start_already_claimed", identity, "TOOL_REPORTED_FAILURE"), stale
    assert read_identity(tmp_path, TASK)["invocation_id"] == identity
    [sent] = engine.calls
    assert sent["reasoningMode"] == "persistent" and sent["strictModel"] is True and "effort" not in sent
    [request] = _rows(tmp_path, custody.START_REQUESTED)
    assert request["invocation_id"] == identity


def test_a_read_only_persistent_start_still_proves_read_only_to_resume():
    from ouroboros.delegate_resume import _read_only_link

    record, granted = {"task_id": TASK, "invocation_id": "inv-1"}, ("readonly", "ask")
    body = {"prompt": "x", "access": "readonly", "mode": "ask", "scope": {"kind": "project", "root": "/w"},
            "harnesses": ["some-route"], "primaryHarness": "some-route", "model": "weak-model",
            "authPreference": "subscription"}
    assert _read_only_link(record, body, granted)
    assert _read_only_link(record, {**body, "reasoningMode": "persistent", "strictModel": True}, granted)
    assert not _read_only_link(record, {**body, "threadId": "thread-1"}, granted)


@pytest.mark.parametrize("observation, expected", [
    ({"observed": "persistent", "observedSource": "codex.turn_context.effort"}, "confirmed"),
    ({"observed": "persistent", "observedSource": "provider_applied_options"}, "missing"),
    ({"observed": "high", "observedSource": "codex.turn_context.effort"}, "mismatched"),
    ({}, "missing"),
    ({"submitted": "high", "resolution": "downward"}, "mismatched"),
    ({"submitted": None, "resolution": "rejected", "reason": "unsupported mode"}, "rejected"),
    (None, "missing"),
], ids=["native", "echo", "wrong-native-mode", "unobserved", "downward", "rejected", "work-engine-path"])
def test_the_terminal_payload_carries_the_receipt_of_a_run_that_sent_the_mode(tmp_path, monkeypatch, observation, expected):
    from ouroboros.subagents import DelegatedRunShape
    from ouroboros.tools.delegate_terminal_evidence import resolved_terminal_payload

    _request, payload, ctx = _start(tmp_path, monkeypatch, _Engine(), persistent=WORDS)
    run_id = payload["run_id"]
    entry = custody.replay(custody.custody_root(ctx))[run_id]
    root = tmp_path / run_id
    telemetry = root / "final" / "telemetry.yaml"
    telemetry.parent.mkdir(parents=True)
    report = {"requested": "persistent", "submitted": "persistent", "parameter": "effort", "source": "adapter",
              "observed": None, "observedSource": None, "resolution": "exact", **(observation or {})}
    attempt = {"harness_id": "some-route", "observed_model": "weak-model"}
    earlier = {**report, "submitted": "persistent", "resolution": "exact", "observed": "persistent",
               "observedSource": "codex.turn_context.effort"}
    telemetry.write_text(json.dumps({"schema_version": 2, "run_id": run_id, "task_id": "task-fixture",
        "final_attempt_id": "a02", "attempts": [
            {**attempt, "attempt_id": "a01", "effort_resolution": earlier},
            {**attempt, "attempt_id": "a02", "effort_resolution": report}]}), encoding="utf-8")
    # A managed work gateway exposes workRunDir but not a local address for final telemetry. Neither that
    # path nor an effort-looking summary echo can prove the native turn's mode.
    state = "failed" if expected == "rejected" else "succeeded"
    detail = {"summary": {"workRunDir" if observation is None else "runDir": str(root), "state": state,
                          "spendUsd": 0.0, "spendEstimated": False, "effortResolution": earlier}}
    shape = DelegatedRunShape("readonly", "ask", "live", False)
    terminal, _, _ = resolved_terminal_payload(run_id, detail, shape, entry=entry)
    receipt = terminal["persistent"]
    assert receipt == {**payload["persistent"], "receipt": expected, "observed": report["observed"],
                       "observed_source": report["observedSource"],
                       **({"engine": {key: value for key, value in report.items()
                                       if key not in {"observed", "observedSource"}}}
                          if expected != "confirmed" and observation is not None else {})}
    unselected, _, _ = resolved_terminal_payload(run_id, detail, shape)
    assert "persistent" not in unselected, "a native observation is not a host request"
