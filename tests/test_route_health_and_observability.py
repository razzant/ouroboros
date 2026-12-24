"""Targeted tests for Commit C2: route health, connection attribution, free-404 settlement, and projections."""
from __future__ import annotations

import json
import queue

import httpx
import openai
import pytest

from ouroboros import (
    capability_breakage,
    lead_fact,
    loop_llm_call,
    pricing,
    primary_route_observation,
    route_health,
    route_inspection,
    usage_accounting as ua,
    usage_store,
)
from tests._api_provider_testing import transport as transport
from tests._usage_store_testing import ledger_rows


@pytest.fixture
def isolated_root(tmp_path, monkeypatch):
    root = tmp_path / "data"
    root.mkdir()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(root / "settings.json"))
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    route_health._CACHE.clear()
    return root


class _HttpError(RuntimeError):
    def __init__(self, message: str, *, status_code: int, body: dict | None = None, code: str = "", error_type: str = ""):
        super().__init__(message)
        self.status_code = status_code
        self.body = body
        if code:
            self.code = code
        if error_type:
            self.type = error_type


@pytest.mark.parametrize("provider,status,metadata,expected", [
    ("openrouter", 403, {"limit_source": "openrouter_key_limit"}, route_health.API_KEY_BILLING),
    ("openrouter", 403, {"limit_source": "openrouter_workspace_budget"}, ""),
    ("openrouter", 403, {"limit_source": "openrouter_key_limit", "error_type": "content_policy_violation"}, ""),
    ("openrouter", 402, {"limit_source": "openrouter_in_flight_budget"}, ""),
    ("openai-compatible", 403, {"limit_source": "openrouter_key_limit"}, ""),
    ("openai-compatible", 401, {}, route_health.API_KEY_AUTH),
    ("openrouter", 401, {"is_byok": True}, route_health.API_KEY_AUTH),
    ("openrouter", 401, {"is_byok": True, "cost_details": {"upstream_inference_cost": .03}}, ""),
], ids=["key-budget", "workspace-budget", "content-policy", "in-flight", "other-provider", "network-local-label",
        "byok-label-is-not-a-bill", "byok-partial-bill"])
def test_key_refusal_follows_the_dispatched_network_model_and_provider(isolated_root, provider, status, metadata, expected):
    from ouroboros.failure_classification import confirmed_api_key_refusal
    from ouroboros.llm_routing import resolve_target

    route = f"{provider}@fixture::model (local)"
    target = resolve_target(route, {"OUROBOROS_CONNECTIONS": [{"kind": provider, "name": "fixture",
                            "api_key": "fixture-key", "base_url": "https://gateway.invalid/v1"}]})
    body = {"error": {"code": status, "message": "Fixture refusal", "metadata": metadata}}
    response = httpx.Response(status, json=body, request=httpx.Request("POST", "https://gateway.invalid/v1/chat/completions"))
    error = openai.APIStatusError("Fixture refusal", response=response, body=body["error"])
    request = ua.AttemptRequest(model=target["usage_model"], provider=target["provider"], connection=target["connection"],
                                connection_revision="sent-key", drive_root=isolated_root, reservation_usd=1.0)
    with pytest.raises(openai.APIStatusError):
        ua.execute_physical_attempt(request, lambda: (_ for _ in ()).throw(error))

    assert error.physical_attempt_capture.model == route
    assert confirmed_api_key_refusal(error, model=route, use_local=False) == expected
    assert not confirmed_api_key_refusal(error, model=route, use_local=True)
    assert not confirmed_api_key_refusal(error, model=route.removesuffix(" (local)"), use_local=False)
    assert not confirmed_api_key_refusal(error, model=route.replace("@fixture", "@other"), use_local=False)
    episode = route_health.active_connection_refusal(isolated_root, provider, "fixture", current_revision="sent-key")
    if expected == route_health.API_KEY_BILLING:
        assert (episode["status_code"], episode["code"], episode["model"]) == (403, "openrouter_key_limit", route)
    if status == 402 or metadata.get("error_type") == "content_policy_violation":
        assert episode is None
    if metadata.get("is_byok"):
        [row] = ledger_rows(isolated_root)
        assert (row["state"], row.get("cost_usd"), bool(row.get("cost_final"))) == ("unresolved", None, False)


@pytest.mark.parametrize("body, can_wait", [(b"", True), (b"opaque upstream failure", False), (None, False)],
                         ids=["received-empty", "received-opaque", "unread"])
def test_native_messages_401_requires_a_received_body_without_opacity(transport, monkeypatch, body, can_wait):
    from types import SimpleNamespace

    import requests

    from ouroboros.failure_classification import confirmed_api_key_refusal

    root, client, _ = transport
    model = "anthropic::fixture"
    reply = requests.Response()
    reply.status_code, reply.reason, reply.url = 401, "Unauthorized", "https://messages.invalid/v1/messages"

    def must_not_read(*_args, **_kwargs):
        pytest.fail("accounting and wait classifiers cannot read an unconsumed wire")

    if body is None:
        reply.raw = SimpleNamespace(stream=must_not_read)
        request = ua.AttemptRequest(model=model, provider="anthropic", drive_root=root, reservation_usd=1.)

        def fail():
            raise requests.HTTPError("401 Unauthorized", response=reply)

        send = lambda: ua.execute_physical_attempt(request, fail)
    else:
        # Drive the native Messages adapter's actual receive/raise path.
        target = client._resolve_remote_target(model)
        monkeypatch.setattr(client, "_resolve_remote_target", lambda _: {**target, "base_url": reply.url.rsplit("/", 1)[0]})

        def post(url, **_kwargs):
            assert url == reply.url
            reply._content, reply._content_consumed = body, True
            return reply

        monkeypatch.setattr("requests.post", post)
        send = lambda: client.chat([{"role": "user", "content": "go"}], model, wait_for_resources=False)

    with pytest.raises(requests.HTTPError) as failure:
        send()
    assert confirmed_api_key_refusal(failure.value, model=model, use_local=False) == (
        route_health.API_KEY_AUTH if can_wait else "")
    [row] = ledger_rows(root)
    assert (row["state"], row.get("cost_usd"), bool(row.get("cost_final"))) == ("unresolved", None, False)
    assert reply._content_consumed is (body is not None)


def test_connection_revision_key_saved_env_local_and_unproven():
    assert route_health.connection_revision_key("anthropic/claude-opus-5.5", dispatch_account="api:openrouter#abc123") == "api:openrouter#abc123"
    proc_rev = route_health.connection_revision_key("openrouter@or-anth::anthropic/claude-opus-5.5")
    assert proc_rev.startswith(f"proc:{route_health._session_boot_id()}:openrouter@or-anth:env")
    assert route_health.connection_revision_key("local-model", use_local=True) == ""
    assert route_health.connection_revision_key("anthropic/claude-opus-5.5", connection_document="unproven:deadbeef") == ""


def test_refusal_episode_filter_revision_staleness_and_accept_clear(isolated_root):
    # Transient / policy / in-flight / rate-limit failures must NOT open connection episodes.
    assert not route_health.is_connection_refusal_episode(status_code=429, words="Rate limit exceeded")
    assert not route_health.is_connection_refusal_episode(status_code=503, words="Service unavailable")
    assert not route_health.is_connection_refusal_episode(status_code=402, code="openrouter_in_flight_budget", is_in_flight_budget=True)
    assert not route_health.is_connection_refusal_episode(status_code=403, words="prohibited due to a violation of provider terms of service")
    assert not route_health.is_connection_refusal_episode(status_code=400, words="Invalid parameter foo")

    # Access / billing / guardrail 404 / structured billing 429 & BYOK 400 MUST open episodes.
    assert route_health.is_connection_refusal_episode(status_code=401, words="Invalid key")
    assert route_health.is_connection_refusal_episode(status_code=402, words="Insufficient credits")
    # The key's own refusal in words that also belong to a content filter, and a filter's 403 that sent only a phrase.
    assert route_health.is_connection_refusal_episode(
        status_code=401, code="invalid_api_key", words="This key was flagged by our abuse prevention system")
    assert route_health.is_connection_refusal_episode(status_code=402, words="Held until content moderation billing clears")
    assert not route_health.is_connection_refusal_episode(status_code=403, words="Refused by content moderation")
    assert route_health.is_connection_refusal_episode(status_code=404, words="No endpoints available matching your guardrail")
    assert route_health.is_connection_refusal_episode(status_code=429, code="1113", words="Insufficient balance")
    assert route_health.is_connection_refusal_episode(status_code=400, words="Your credit balance is too low to access the Anthropic API")

    ep1 = route_health.record_connection_refusal(
        isolated_root, provider="openrouter", connection="or-anth",
        connection_revision="api:openrouter:or-anth#rev1", status_code=404,
        words="No endpoints available matching your guardrail", upstream=[["Anthropic", 400]],
        model="openrouter@or-anth::anthropic/claude-opus-5.5", now="2026-12-09T10:00:00+00:00",
    )
    ep2 = route_health.record_connection_refusal(
        isolated_root, provider="openrouter", connection="or-anth",
        connection_revision="api:openrouter:or-anth#rev1", status_code=404,
        words="No endpoints available matching your guardrail",
        model="openrouter@or-anth::anthropic/claude-opus-5.5", now="2026-12-09T10:05:00+00:00",
    )
    assert ep1 is not None and ep2 is not None
    assert ep2["failing_since"] == "2026-12-09T10:00:00+00:00"
    assert ep2["count"] == 2

    # Same revision: active; rotated revision: stale (None); accepted send: cleared immediately.
    assert route_health.active_connection_refusal(isolated_root, "openrouter", "or-anth", current_revision="api:openrouter:or-anth#rev1") is not None
    assert route_health.active_connection_refusal(isolated_root, "openrouter", "or-anth", current_revision="api:openrouter:or-anth#rev2") is None
    sent = {"provider": "openrouter", "connection": "or-anth", "connection_revision": "api:openrouter:or-anth#rev1"}
    assert route_health.record_connection_accepted(isolated_root, **sent) is True
    assert route_health.active_connection_refusal(isolated_root, "openrouter", "or-anth", current_revision="api:openrouter:or-anth#rev1") is None
    # Subsequent accepted call is an O(1) no-op.
    assert route_health.record_connection_accepted(isolated_root, **sent) is False

    # Stale proc: revision from a prior boot never matches current boot.
    route_health.record_connection_refusal(
        isolated_root, provider="openrouter", connection="",
        connection_revision="proc:oldboot12345:openrouter:env", status_code=401, words="Bad key",
    )
    assert route_health.active_connection_refusal(isolated_root, "openrouter", "") is None


@pytest.mark.parametrize("late_accepts", [True, False], ids=["late-success", "late-refusal"])
def test_late_attempt_cannot_change_the_current_keys_refusal(isolated_root, monkeypatch, late_accepts):
    from ouroboros import config, llm_routing, provider_connections as connections
    from ouroboros.utils import write_text_atomic

    provider, name = "openai-compatible", "fixture"
    model = f"{provider}@{name}::model"
    path = isolated_root / "settings.json"
    monkeypatch.setattr(config, "DATA_DIR", isolated_root)
    monkeypatch.setattr(config, "SETTINGS_PATH", path)
    monkeypatch.delenv("OUROBOROS_CONNECTIONS", raising=False)

    def request(key):
        before = json.loads(path.read_text("utf-8")) if path.exists() else {}
        document = {"OUROBOROS_CONNECTIONS": [
            {"kind": provider, "name": name, "api_key": key, "base_url": "https://fixture.invalid/v1"}]}
        revisions = connections.plan_connection_revisions(connections.settings_snapshot(), before, document)
        write_text_atomic(path, config.serialize_settings(document))
        connections.record_connection_revisions(document, revisions["after"])
        target = llm_routing.resolve_target(model)
        revision = target["dispatch_account"]
        assert connections.connection_account_matches(revision, model, False)
        return ua.AttemptRequest(model=model, provider=provider, connection=name, connection_revision=revision,
                                 drive_root=isolated_root, reservation_usd=0.01)

    def rejected(status):
        raise _HttpError("Fixture key refusal", status_code=status, body={"error": {"code": status}})

    def success():
        return {"id": "fixture-ok", "choices": [{"message": {"content": "ok"}}], "usage": {"cost": 0.01}}

    first = request("fixture-a")
    with pytest.raises(_HttpError):
        ua.execute_physical_attempt(first, lambda: rejected(401))
    read_current = lambda: route_health.active_connection_refusal(isolated_root, provider, name)
    assert read_current()["connection_revision"] == first.connection_revision

    def slow_reply():
        replacement = request("fixture-b")  # rotate while the first send's own revision is already bound
        assert replacement.connection_revision != first.connection_revision
        assert read_current() is None
        with pytest.raises(_HttpError):
            ua.execute_physical_attempt(replacement, lambda: rejected(402))
        episode = read_current()
        assert episode["connection_revision"] == replacement.connection_revision and episode["status_code"] == 402
        current.extend([replacement, episode])
        return success() if late_accepts else rejected(401)

    current = []
    if late_accepts:
        ua.execute_physical_attempt(first, slow_reply)
    else:
        with pytest.raises(_HttpError) as late:
            ua.execute_physical_attempt(first, slow_reply)
        assert late.value.status_code == 401
    replacement, episode = current
    assert read_current() == episode
    key = {"provider": provider, "connection": name, "connection_revision": ""}
    assert route_health.record_connection_refusal(isolated_root, **key, status_code=401) is None
    assert route_health.record_connection_accepted(isolated_root, **key) is False
    assert read_current() == episode
    ua.execute_physical_attempt(replacement, success)
    assert read_current() is None


def test_openrouter_404_guardrail_settles_free_records_words_upstream_and_clears_on_accept(isolated_root):
    guardrail_body = {
        "error": {"code": 404, "message": "No endpoints available matching your guardrail restrictions and data policy"},
        "openrouter_metadata": {"attempts": [], "ineligibility_reasons": {"Anthropic": "ignored"}},
    }
    err = _HttpError("Error code: 404 - guardrail", status_code=404, body=guardrail_body)
    req = ua.AttemptRequest(
        model="openrouter@or-anth::anthropic/claude-opus-5.5",
        provider="openrouter",
        connection="or-anth",
        connection_revision="api:openrouter:or-anth#rev1",
        reservation_usd=1.0,
        drive_root=isolated_root,
        task_id="t1",
        root_task_id="t1",
    )
    with pytest.raises(_HttpError):
        ua.execute_physical_attempt(req, lambda: (_ for _ in ()).throw(err))
    aid = ua.last_physical_attempt_capture().attempt_id
    with usage_store.read(isolated_root, allow_stale=True) as txn:
        row = txn.attempt(aid)
    assert row["state"] == "settled"
    assert row["cost_usd"] == 0.0 and row["cost_final"] is True
    assert row["settle_reason"] == "pre_routing_rejection"
    assert row["connection"] == "or-anth"
    assert "guardrail restrictions" in row["physical_failure"]["words"]
    assert route_health.active_connection_refusal(isolated_root, "openrouter", "or-anth", current_revision="api:openrouter:or-anth#rev1") is not None

    # Upstream 404 (provider_name + non-empty attempts) must NOT settle at $0.00.
    upstream_404 = _HttpError(
        "Error code: 404 - model not found upstream",
        status_code=404,
        body={
            "error": {"code": 404, "message": "Not found", "metadata": {"provider_name": "Anthropic"}},
            "openrouter_metadata": {"attempts": [{"provider_name": "Anthropic", "status_code": 404}]},
        },
    )
    with pytest.raises(_HttpError):
        ua.execute_physical_attempt(req, lambda: (_ for _ in ()).throw(upstream_404))
    aid2 = ua.last_physical_attempt_capture().attempt_id
    with usage_store.read(isolated_root, allow_stale=True) as txn:
        row2 = txn.attempt(aid2)
    assert row2["state"] == "unresolved"
    assert row2["physical_failure"]["upstream"] == [["Anthropic", 404]]

    # Accepted attempt on the same connection clears the refusal episode immediately.
    ua.execute_physical_attempt(req, lambda: {"id": "gen-ok", "choices": [{"message": {"content": "ok"}}], "usage": {"cost": 0.01}})
    assert route_health.active_connection_refusal(isolated_root, "openrouter", "or-anth", current_revision="api:openrouter:or-anth#rev1") is None


def test_cross_provider_billing_classification_and_usage_event_connection():
    # Z.ai 429 code 1113 -> quota_exhausted (non-retryable).
    zai_err = _HttpError("Insufficient balance", status_code=429, code="1113")
    c_zai = loop_llm_call.classify_llm_exception(zai_err)
    assert c_zai.kind == "quota_exhausted" and not c_zai.retry_same_request

    # OpenAI 429 billing_hard_limit_reached / insufficient_quota -> quota_exhausted.
    oai_err = _HttpError("Quota exceeded", status_code=429, code="billing_hard_limit_reached")
    c_oai = loop_llm_call.classify_llm_exception(oai_err)
    assert c_oai.kind == "quota_exhausted" and not c_oai.retry_same_request

    # Anthropic-via-OpenRouter BYOK HTTP 400 -> quota_exhausted.
    byok_err = _HttpError(
        "Your credit balance is too low to access the Anthropic API",
        status_code=400,
        body={"error": {"code": 400, "message": "Your credit balance is too low to access the Anthropic API"}},
    )
    c_byok = loop_llm_call.classify_llm_exception(byok_err)
    assert c_byok.kind == "quota_exhausted" and not c_byok.retry_same_request

    # Ordinary 429 rate limit stays transient.
    rl_err = _HttpError("Too many requests", status_code=429)
    c_rl = loop_llm_call.classify_llm_exception(rl_err)
    assert c_rl.kind == "provider_transient" and c_rl.retry_same_request

    # llm_usage carries explicit connection for both default and named OpenRouter routes.
    q: queue.Queue = queue.Queue()
    pricing.emit_llm_usage_event(q, "t1", "anthropic/claude-opus-5.5", {"prompt_tokens": 10}, 0.01, provider="openrouter")
    pricing.emit_llm_usage_event(q, "t2", "openrouter@or-anth::anthropic/claude-opus-5.5", {"prompt_tokens": 10}, 0.01, provider="openrouter")
    ev1, ev2 = q.get_nowait(), q.get_nowait()
    assert ev1["connection"] == "default"
    assert ev2["connection"] == "or-anth"


def test_inspect_route_all_roles_connection_disclosure_failure_causes_and_breakage(isolated_root, monkeypatch):
    monkeypatch.setenv("OUROBOROS_MODEL", "anthropic/claude-opus-5.5")
    monkeypatch.setenv("OUROBOROS_MODEL_SAFETY", "openrouter@or-anth::anthropic/claude-opus-5.5")
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "google/gemini-4-neon,openai/gpt-5.4")
    monkeypatch.setenv(
        "OUROBOROS_CONNECTIONS",
        json.dumps([{"kind": "openrouter", "name": "or-anth", "label": "Claude credits", "api_key": "sk-or-test"}]),
    )

    # Record one failed attempt with explicit connection, one legacy attempt with NULL connection on default route.
    req_default = ua.AttemptRequest(
        model="anthropic/claude-opus-5.5", provider="openrouter", connection="default",
        connection_revision=route_health.connection_revision_key("anthropic/claude-opus-5.5"),
        reservation_usd=1.0, drive_root=isolated_root, task_id="t1", root_task_id="t1",
    )
    ua.execute_physical_attempt(req_default, lambda: {"id": "gen-1", "choices": [{"message": {"content": "hi"}}], "usage": {"cost": 0.02}})
    # Legacy row without connection field.
    req_legacy = ua.AttemptRequest(
        model="anthropic/claude-opus-5.5", provider="openrouter", connection="",
        reservation_usd=1.0, drive_root=isolated_root, task_id="t2", root_task_id="t2",
    )
    ua.execute_physical_attempt(req_legacy, lambda: {"id": "gen-2", "choices": [{"message": {"content": "hi"}}], "usage": {"cost": 0.03}})

    # Named connection refusal + failure cause.
    err_404 = _HttpError(
        "No endpoints available matching your guardrail",
        status_code=404,
        body={"error": {"code": 404, "message": "No endpoints available matching your guardrail"}, "openrouter_metadata": {"attempts": []}},
    )
    req_named = ua.AttemptRequest(
        model="openrouter@or-anth::anthropic/claude-opus-5.5", provider="openrouter", connection="or-anth",
        connection_revision=route_health.connection_revision_key("openrouter@or-anth::anthropic/claude-opus-5.5"),
        reservation_usd=1.0, drive_root=isolated_root, task_id="t3", root_task_id="t3",
    )
    with pytest.raises(_HttpError):
        ua.execute_physical_attempt(req_named, lambda: (_ for _ in ()).throw(err_404))

    # Inspect safety role (previously rejected!) and fallback:0 role.
    safety_view = route_inspection.inspect_route(role="safety", drive_root=isolated_root)
    assert safety_view["target"]["effective_connection"] == "or-anth"
    assert safety_view["target"]["connection_display"] == "OpenRouter · Claude credits"
    assert safety_view["target"]["refusal_episode"]["status_code"] == 404
    assert safety_view["empirical"]["failure_causes"][0]["status"] == 404
    assert "guardrail" in safety_view["empirical"]["failure_causes"][0]["words"]

    fb0_view = route_inspection.inspect_route(role="fallback:0", drive_root=isolated_root)
    assert fb0_view["target"]["model"] == "google/gemini-4-neon"
    assert fb0_view["target"]["effective_connection"] == "default"
    assert fb0_view["target"]["connection_display"] == "OpenRouter"

    main_view = route_inspection.inspect_route(role="main", drive_root=isolated_root)
    assert main_view["empirical"]["calls"] == 2
    assert main_view["empirical"]["unattributed_legacy_calls"] == 1

    # Named connection shows display label in [CONTEXT_FACTS] and [ROUTE FACTS]; default stays unchanged.
    assert "(OpenRouter · Claude credits)" in lead_fact.model_fact_words(None, "openrouter@or-anth::anthropic/claude-opus-5.5")
    assert lead_fact.model_fact_words(None, "anthropic/claude-opus-5.5") == "model anthropic/claude-opus-5.5"
    named_words = primary_route_observation._route_words(("openrouter@or-anth::anthropic/claude-opus-5.5", False, None))
    assert "OpenRouter · Claude credits" in named_words

    # capability_breakage surfaces active connection refusal and closes on acceptance!
    seen = capability_breakage.read_facts(isolated_root, mcp=False, skills=False, connections=True)
    assert "conn:openrouter@or-anth" in seen.broken
    assert "OpenRouter · Claude credits" in seen.broken["conn:openrouter@or-anth"]
    text, after = capability_breakage.change_text({}, seen)
    assert "HTTP 404" in text and "conn:openrouter@or-anth" in after

    route_health.record_connection_accepted(isolated_root, provider="openrouter", connection="or-anth",
                                            connection_revision=req_named.connection_revision)
    seen_after = capability_breakage.read_facts(isolated_root, mcp=False, skills=False, connections=True)
    text_rec, after_rec = capability_breakage.change_text(after, seen_after)
    assert "no longer reported broken" in text_rec and "conn:openrouter@or-anth" not in after_rec


def test_proc_session_id_sharing_document_invalidation_provider_test_isolation_and_multi_code_tos(isolated_root, monkeypatch):
    from ouroboros import llm_attempt, process_custody

    # 1. Shared custody session id makes proc: episodes visible across server & workers, and fresh on restart!
    orig_sid = process_custody.current_custody_session_id()
    try:
        process_custody.adopt_session_id("session_aaa111222333")
        rev_a = route_health.live_connection_revision_key("anthropic/claude-opus-5.5")
        assert rev_a.startswith("proc:session_aaa1:openrouter:")
        route_health.record_connection_refusal(
            isolated_root, provider="openrouter", connection="", connection_revision=rev_a,
            status_code=402, words="Insufficient credits",
        )
        assert route_health.active_connection_refusal(isolated_root, "openrouter", "") is not None
        # Restart (new custody session id) invalidates old proc: episode immediately.
        process_custody.adopt_session_id("session_bbb444555666")
        assert route_health.active_connection_refusal(isolated_root, "openrouter", "") is None

        # 2. Saved api: episode is invalidated when live connection switches to env/proc!
        route_health.record_connection_refusal(
            isolated_root, provider="openrouter", connection="", connection_revision="api:openrouter#rev1",
            status_code=401, words="Unauthorized",
        )
        assert route_health.active_connection_refusal(isolated_root, "openrouter", "") is None
    finally:
        process_custody.adopt_session_id(orig_sid)

    # 3. Unsaved Settings Test draft (request_source='provider_test' / _explicit_settings) never writes/clears route_health!
    draft_target = {
        "provider": "openrouter", "resolved_model": "anthropic/claude-opus-5.5",
        "usage_model": "anthropic/claude-opus-5.5", "connection": "", "_explicit_settings": True,
    }
    req = llm_attempt._attempt_request(
        draft_target, {"model": "anthropic/claude-opus-5.5", "messages": [{"role": "user", "content": "hi"}]},
        source="provider_test",
    )
    assert req.connection_revision == ""

    # 4. Multi-code 403 content_policy_violation never opens a connection refusal episode.
    assert route_health.is_connection_refusal_episode(
        status_code=403, code="403", provider_code="403",
        codes=["403", "content_policy_violation"], words="Blocked by safety policy",
    ) is False

    # 5. Real on-disk settings.json without connection_revisions.json: dispatch document revision MUST match live_connection_revision_key
    # and editing settings.json MUST invalidate the episode!
    from ouroboros import config as _cfg, llm_routing

    settings_file = isolated_root / "settings.json"
    settings_file.write_text(json.dumps({"OPENROUTER_API_KEY": "sk-or-hand-edited-1"}), encoding="utf-8")
    monkeypatch.setattr(_cfg, "SETTINGS_PATH", settings_file)
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(settings_file))
    target = llm_routing.resolve_target("anthropic/claude-opus-5.5")
    dispatch_rev = route_health.connection_revision_key(
        "anthropic/claude-opus-5.5",
        dispatch_account=str(target.get("dispatch_account") or ""),
        connection_document=str(target.get("connection_document") or ""),
    )
    assert ":document:" in dispatch_rev
    assert route_health.live_connection_revision_key("anthropic/claude-opus-5.5") == dispatch_rev
    route_health.record_connection_refusal(
        isolated_root, provider="openrouter", connection="", connection_revision=dispatch_rev,
        status_code=404, words="No endpoints available matching your guardrail",
    )
    active = route_health.active_connection_refusal(isolated_root, "openrouter", "")
    assert active is not None and active["status_code"] == 404
    # Editing settings.json changes its stat tuple -> old document refusal is immediately invalidated!
    settings_file.write_text(json.dumps({"OPENROUTER_API_KEY": "sk-or-hand-edited-2", "EXTRA": 1}), encoding="utf-8")
    assert route_health.live_connection_revision_key("anthropic/claude-opus-5.5") != dispatch_rev
    assert route_health.active_connection_refusal(isolated_root, "openrouter", "") is None
