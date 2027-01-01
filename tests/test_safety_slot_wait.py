"""Safety's resource wait follows Settings without losing the route that was sent."""

import json
import socket
import time
from queue import Queue
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import config, deployment_policy, kimi_code, llm_claudexor, llm_local, model_slots, model_wait, route_choice, safety
from ouroboros.gateway import task_model_wait as wait_card
from ouroboros.gateways import claudexor_metadata
from ouroboros.llm import LLMClient
from ouroboros.task_results import write_task_result
from ouroboros.usage_accounting import UsageScope, usage_scope
from tests._native_model_testing import Gateway, result as native_result
from tests._openrouter_wire import _socket_wire
from tests._safety_fixtures import supervisor as supervisor_fixture
from tests._shared import saved_settings
from tests._task_settings_helpers import save_role_choices
from tests._socket_seal import block_network_except_socketpair
from tests._usage_store_testing import ledger_rows


supervisor = supervisor_fixture
OLD, FALLBACK, NEW = "claudexor::codex=old", "openai::backup", "openai::new"
MEMBER = "openai-compatible@membership::k3.1-pro"
LOCAL = "built-in local runtime"
SAFE = '{"status":"SAFE","reason":"a harmless note"}'
JSON_FORMAT = {"type": "json_object"}
QUOTA = {"code": "subscription_window_exhausted", "message": "fixture quota"}
REAL_MODEL_CALL = safety._safety_model_call
REAL_ROUTING = safety._resolve_safety_routing


def completion(wire, content=SAFE, *, limited=False):
    return httpx.Response(200, json={
        "id": "fixture", "object": "chat.completion", "created": 0, "model": wire["model"],
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 42, "completion_tokens": int(bool(content)), "cost": 0.02},
        **({"error": {"code": 429, "message": "temporarily rate limited"}} if limited else {}),
    })


def refusal(status, message, *, billed=None):
    return httpx.Response(status, json={"error": {"message": message},
                                       **({"total_cost_usd": billed} if billed is not None else {})})


def fallback_refusal():
    # The fallback answered and its bill is known. A missing bill can keep the Safety chain on hold.
    return refusal(400, "fixture fallback outage", billed=0)


@pytest.fixture
def waiting_safety(supervisor, tmp_path, monkeypatch):
    h = supervisor
    task_id = h.ctx.task_id
    h.stop, h.rows, h.on_wait = "", [], lambda _row: None
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(tmp_path / "settings.json"))
    saved_settings(monkeypatch, tmp_path, OUROBOROS_MODEL=OLD, OUROBOROS_MODEL_LIGHT=OLD, OUROBOROS_MODEL_SAFETY="",
                   OUROBOROS_MODEL_FALLBACKS=FALLBACK, OPENAI_API_KEY="fixture-openai", OPENAI_API_SURFACE="chat_completions",
                   USE_LOCAL_MAIN=False, USE_LOCAL_LIGHT=False, USE_LOCAL_FALLBACK=False, TOTAL_BUDGET=100,
                   OUROBOROS_SAFETY_MAX_TOKENS=2000, OUROBOROS_MODEL_ACCOUNTS={"light": "old-profile"})
    monkeypatch.setattr(safety, "_safety_model_call", REAL_MODEL_CALL)
    monkeypatch.setattr(safety, "_resolve_safety_routing", REAL_ROUTING)
    monkeypatch.setattr(safety, "safety_route", model_slots.safety_route)
    monkeypatch.setattr(safety, "runtime_setting", config.runtime_setting)
    monkeypatch.setattr(safety, "_LAST_MARKED_STORM_UNTIL", 0)
    monkeypatch.setattr(safety, "_safety_rate_limit_backoff", lambda _ctx: None)
    monkeypatch.setattr(deployment_policy, "checker", lambda: None)
    monkeypatch.setattr(safety, "checker", lambda: None)

    def unexpected_io(*_args, **_kwargs):
        pytest.fail("unexpected socket or engine poll in the Safety wait fixture")

    block_network_except_socketpair(monkeypatch, unexpected_io)
    monkeypatch.setattr(socket, "getaddrinfo", unexpected_io)
    monkeypatch.setattr(LLMClient, "claudexor_model_sources", unexpected_io)
    monkeypatch.setattr(model_wait, "time", SimpleNamespace(monotonic=time.monotonic, time=time.time, sleep=unexpected_io))
    monkeypatch.setattr("ouroboros.pricing._fetch_live_rows", lambda *_args: {})

    def sent(model, wire):
        h.calls.append({"model": model, "wire": wire})
        if len(h.calls) > 6:
            pytest.fail(f"unexpected extra physical call: {[call['model'] for call in h.calls]}")
        return h.send(model, wire)

    engine = Gateway()
    engine.results, engine.dispatch = [], []
    create = engine.create_model_operation

    def create_operation(ref, **kwargs):
        wire = engine.uploads[-1][0]
        model = f"claudexor::{wire['source']}={wire['model']}"
        reply = sent(model, wire)
        route = {"source": wire["source"], "model": wire["model"], "accountFingerprint": "fixture-account",
                 "credentialProfileId": wire["account"].get("profileId", "fixture-auto")}
        if isinstance(reply, dict):
            response = native_result(outcome="failed", route=route, problem=reply)
            response["message"] = None
            if reply == QUOTA:
                response["usage"] = dict.fromkeys(response["usage"])
                response["appliedOptions"] = {}
                response["cost"].update(valuationUsd=None, valuationKnowledge="unknown")
            engine.dispatch.append("not_started" if reply == QUOTA else "response_received")
        else:
            response = native_result(route=route)
            response["message"] = {"role": "assistant", "content": reply}
            engine.dispatch.append("response_received")
        engine.results.append(response)
        return create(ref, **kwargs)

    monkeypatch.setattr(engine, "create_model_operation", create_operation)
    monkeypatch.setattr(llm_claudexor, "ensure_owned_gateway", lambda **_kw: engine)
    monkeypatch.setattr(claudexor_metadata, "serving_build", lambda _connection: None)
    monkeypatch.setattr(llm_claudexor, "model_sources", lambda **_kw: {
        "sources": [{"id": "codex", "processingPreferences": ["standard", "fast", "economy"]}]})

    def api(request):
        if request.method == "GET":  # no vendor metadata is needed for a synthetic Chat response
            return httpx.Response(404)
        assert request.method == "POST" and request.url.path.endswith("/chat/completions")
        wire = json.loads(request.content)
        if request.url.host == "api.kimi.ai":
            assert request.headers["authorization"] == "Bearer synthetic-key"
            return sent(f"openai-compatible@membership::{wire['model']}", wire)
        assert request.url.host == "api.openai.com" and request.headers["authorization"] == "Bearer fixture-openai"
        return sent(f"openai::{wire['model']}", wire)

    _socket_wire(monkeypatch, api)
    h.sent = sent

    class WaitEvents(Queue):
        def put(self, event, *args, **kwargs):
            super().put(event, *args, **kwargs)
            if event["type"] == "task_model_wait":
                h.rows.append(event)
                if event["state"] == "waiting":
                    h.on_wait(event)  # after the real row write, before the next live wait check

    h.ctx.event_queue = WaitEvents()
    task = {"id": task_id, "type": "task", "source": "start_task", "metadata": {"work_kind": "owner"}}
    write_task_result(tmp_path, task_id, "running", root_task_id=task_id)
    monkeypatch.setattr(wait_card, "_live_task", lambda _task_id: task)
    monkeypatch.setattr("supervisor.queue._task_drive_for_task", lambda *_args: tmp_path)

    def choose(row, action, request_id, **fields):
        response = wait_card._decide(tmp_path, {
            "decision_id": f"model_wait:{task_id}:{row['wait_id']}", "revision": row["revision"],
            "request_id": request_id, "action": action, **fields,
        })
        answer = json.loads(response.body)
        assert response.status_code == 202, answer
        assert answer["applied"] is False and answer["saved"] is False

    h.choose = choose
    h.check = lambda: safety._run_llm_check("write_remote", {"body": "a community notice"}, None, h.ctx)
    with (usage_scope(UsageScope(drive_root=tmp_path, task_id=task_id, root_task_id=task_id, category="safety")),
          model_wait.task_model_wait_scope(task=task, drive_root=tmp_path, event_queue=h.ctx.event_queue,
                                          worker_slot_held=False, owner_control=lambda: h.stop) as waiter):
        h.waiter = waiter
        yield h


@pytest.mark.parametrize("when, finish", [("before-wait", "repair"), ("parked", "storm")])
def test_a_moved_checker_keeps_one_binding_for_throttle_retry_repair_and_usage(waiting_safety, monkeypatch, when, finish):
    h = waiting_safety

    def move():
        saved_settings(monkeypatch, None, OUROBOROS_MODEL_LIGHT=NEW,
                       OUROBOROS_MODEL_PROCESSING_PREFERENCES={"light": "economy"})

    if when == "parked":
        h.on_wait = lambda _row: move()

    def send(model, wire):
        n = len(h.calls)
        if model == OLD:
            if n == 3 and when == "before-wait":
                move()  # after the Supervisor and its fallbacks were selected, before wait_watch_entry
            return QUOTA
        if model == FALLBACK:
            return fallback_refusal()
        assert model == NEW
        assert wire["response_format"] == JSON_FORMAT and wire["service_tier"] == "flex"
        assert wire["max_completion_tokens"] == 2000
        content = "" if n == 4 or finish == "storm" else "not a verdict" if n == 5 else SAFE
        return completion(wire, content, limited=not content)

    h.send = send
    result = h.check()
    assert result[0] == (finish == "repair")
    assert [row["model"] for row in h.calls] == [OLD, FALLBACK, OLD, NEW, NEW] + ([NEW] if finish == "repair" else [])
    for call in (h.calls[0], h.calls[2]):
        assert call["wire"]["account"] == {"mode": "pin", "profileId": "old-profile"}
        assert "response_format" not in call["wire"]
    assert h.calls[1]["wire"]["response_format"] == JSON_FORMAT
    assert [(row["state"], row.get("resolution")) for row in h.rows] == [("waiting", None), ("resolved", "route_moved")]
    assert not h.waiter.overrides
    if finish == "repair":
        assert safety.REPAIR_INSTRUCTION in h.calls[-1]["wire"]["messages"][1]["content"]
        assert not safety._PRIMARY_STORMS
    else:
        assert result.status == "UNAVAILABLE" and set(safety._PRIMARY_STORMS) == {(NEW, False, "")}
        assert [event["action"] for event in h.events if event["type"] == "safety_check_rate_limited"] == [
            "blocked_unchecked_after_retry"]
    usage = [row for row in h.ctx.event_queue.queue if row["type"] == "llm_usage"]
    assert [(row["provider"], row["model"], row["cost"]) for row in usage] == [("openai", "openai/new", 0.02)] * (len(h.calls) - 3)
    assert all(row["usage"]["model_role_route"]["model"] == NEW for row in usage)
    charged = {row["attempt_id"] for row in ledger_rows(h.ctx.drive_root)
               if row["provider"] == "openai" and row["state"] == "settled" and row.get("cost_usd") == 0.02}
    assert len(charged) == len(usage) and charged <= {aid for row in usage for aid in row["ledger_attempt_ids"]}


@pytest.mark.parametrize("move", [False, True], ids=["same-binding-retry", "first-429-after-rebind"])
def test_safety_names_the_first_429_on_a_rebound_second_attempt(waiting_safety, monkeypatch, caplog, move):
    h = waiting_safety
    saved_settings(monkeypatch, None, OUROBOROS_MODEL_FALLBACKS="")
    h.on_wait = lambda _row: saved_settings(monkeypatch, None, OUROBOROS_MODEL_LIGHT=NEW)

    def send(model, wire):
        number = len(h.calls)
        if model == OLD:
            assert wire["account"] == {"mode": "pin", "profileId": "old-profile"}
            if move and number == 2:
                return QUOTA
            return {"code": "rate_limited", "message": "old provider throttled", "context": {"httpStatus": 429}}
        assert move and number == 3 and model == NEW and wire["response_format"] == JSON_FORMAT
        return refusal(429, "new provider throttled")

    h.send = send
    outcome = h.check()
    assert outcome.status == "UNAVAILABLE" and not outcome[0]
    assert [row["model"] for row in h.calls] == [OLD, OLD] + ([NEW] if move else [])
    assert [(row["state"], row.get("resolution")) for row in h.rows] == (
        [("waiting", None), ("resolved", "route_moved")] if move else [])
    events = [event for event in h.events if event["type"] == "safety_check_rate_limited"]
    assert len(events) == 1
    if move:
        assert "reached its attempt limit without retrying this route" in outcome[1]
        assert "new provider throttled" in outcome[1] and "old provider throttled" not in outcome[1]
        assert events[0]["action"] == "blocked_unchecked_attempt_limit"
        assert "after one retry" not in caplog.text and "deadline expired" not in caplog.text
        assert not safety._PRIMARY_STORMS
    else:
        assert "old provider throttled" in outcome[1] and "attempt limit" not in outcome[1]
        assert events[0]["action"] == "blocked_unchecked_after_retry" and "after one retry" in caplog.text
        assert set(safety._PRIMARY_STORMS) == {(OLD, False, "old-profile")}


def test_discarded_slot_observation_does_not_consume_safety_rebind(waiting_safety, monkeypatch):
    h = waiting_safety

    def observe(model):
        state = route_choice.wait_watch_entry(h.waiter, "safety", model, False)
        return route_choice.wait_watch_change(h.waiter, state)

    def send(model, wire):
        if model == OLD:
            if len(h.calls) == 3:
                saved_settings(monkeypatch, None, OUROBOROS_MODEL_LIGHT=NEW)
                # Drop this passive wake without applying it, then let the real wait enter again.
                assert observe(model) == (route_choice.ROUTE_MOVED_WAKE, (NEW, False, ""))
            return QUOTA
        if model == FALLBACK:
            return fallback_refusal()
        assert model == NEW and wire["response_format"] == JSON_FORMAT
        assert observe(model) == ("", None)  # The applied binding is now the next wait's baseline.
        return completion(wire)

    h.send = send
    assert h.check()[0]
    assert [row["model"] for row in h.calls] == [OLD, FALLBACK, OLD, NEW]
    assert h.rows[-1]["resolution"] == "route_moved"


@pytest.mark.parametrize("carrier", ["explicit-slot", "wait-card", "deployment", "switch"])
def test_unrelated_settings_do_not_move_an_explicit_or_managed_checker(waiting_safety, monkeypatch, carrier):
    h = waiting_safety
    saved_settings(monkeypatch, None, OUROBOROS_MODEL_FALLBACKS="", OUROBOROS_MODEL_LIGHT=NEW)
    if carrier in {"switch", "explicit-slot"}:
        saved_settings(monkeypatch, None, OUROBOROS_MODEL_SAFETY=OLD)
    elif carrier == "wait-card":
        h.waiter.restore_continuation({"overrides": {"safety": {
            "model": OLD, "use_local": False, "model_account_override": "card-profile",
        }}}, started_at=None)
    else:
        managed = SimpleNamespace(routes=lambda: [(OLD, False, "managed-profile")])
        monkeypatch.setattr(deployment_policy, "checker", lambda: managed)
        monkeypatch.setattr(safety, "checker", lambda: managed)

    def choose(row):
        saved_settings(monkeypatch, None, OUROBOROS_MODEL_LIGHT="openai::unrelated")
        if carrier == "switch":
            h.choose(row, "switch", "chosen-checker", model=NEW, use_local=False, credential_profile_id="")
        else:
            h.choose(row, "retry", "retry-refused-check")

    def send(model, wire):
        if model == OLD:
            return QUOTA if len(h.calls) == 1 else SAFE
        assert model == NEW and wire["response_format"] == JSON_FORMAT
        return completion(wire, "not JSON" if len(h.calls) == 2 else SAFE)

    h.on_wait, h.send = choose, send
    assert h.check()[0]
    if carrier == "switch":
        assert [row["model"] for row in h.calls] == [OLD, NEW, NEW]
        assert (h.rows[-1]["resolution"], h.rows[-1]["applied_request_id"]) == ("model_switched", "chosen-checker")
        assert h.waiter.overrides["safety"]["model"] == NEW
    else:
        assert [row["model"] for row in h.calls] == [OLD, OLD]
        assert (h.rows[-1]["resolution"], h.rows[-1]["applied_request_id"]) == ("retry_requested", "retry-refused-check")
        assert h.calls[0]["wire"]["account"] == h.calls[1]["wire"]["account"]
        if carrier in {"wait-card", "deployment"}:
            profile = "card-profile" if carrier == "wait-card" else "managed-profile"
            assert h.calls[1]["wire"]["account"] == {"mode": "pin", "profileId": profile}


def test_restored_safety_route_does_not_take_codex_fast_to_api_or_repair(waiting_safety, monkeypatch):
    h = waiting_safety
    saved_settings(monkeypatch, None, OUROBOROS_MODEL_SAFETY=OLD, OUROBOROS_MODEL_FALLBACKS="",
                   OUROBOROS_MODEL_PROCESSING_PREFERENCES={"safety": "fast"})
    save_role_choices({"safety": (OLD, False)})
    h.waiter.restore_continuation({"overrides": {"safety": {
        "model": NEW, "use_local": False, "model_account_override": "",
    }}}, started_at=None)
    h.send = lambda model, wire: completion(wire, "not JSON" if len(h.calls) == 1 else SAFE)
    assert h.check()[0]
    assert [call["model"] for call in h.calls] == [NEW, NEW]
    assert safety.REPAIR_INSTRUCTION in h.calls[1]["wire"]["messages"][1]["content"]
    assert all("service_tier" not in call["wire"] for call in h.calls)


@pytest.mark.parametrize("tier, switched, asked", [("fast", "claudexor::codex=newer", "fast"), ("economy", NEW, "flex")])
def test_a_switched_checker_keeps_the_inherited_tier_its_route_allows(waiting_safety, monkeypatch, tier, switched, asked):
    """Economy goes with the check anywhere; Fast goes with it only while the same subscription pays."""
    h = waiting_safety
    saved_settings(monkeypatch, None, OUROBOROS_MODEL_FALLBACKS="", OUROBOROS_MODEL_PROCESSING_PREFERENCES={"light": tier})
    save_role_choices({"light": (OLD, False)} if tier == "fast" else {})
    h.waiter.restore_continuation({"overrides": {"safety": {
        "model": switched, "use_local": False, "model_account_override": "",
    }}}, started_at=None)
    h.send = lambda model, wire: completion(wire) if model == NEW else SAFE
    assert h.check()[0]
    [call] = h.calls
    assert call["model"] == switched
    assert (call["wire"].get("service_tier") or call["wire"]["options"]["processingPreference"]) == asked


@pytest.mark.parametrize("recheck_tier,chosen", [("", False), ("fast", False), ("fast", True)])
def test_blind_second_safety_read_uses_its_own_tier(waiting_safety, monkeypatch, recheck_tier, chosen):
    from ouroboros.settings_integrity import runtime_catalog_settings

    h = waiting_safety
    monkeypatch.setattr(safety, "runtime_catalog_settings", runtime_catalog_settings)
    saved_settings(monkeypatch, None, OUROBOROS_MODEL_FALLBACKS="", OUROBOROS_MODEL_PROCESSING_PREFERENCES={"light": "fast"},
                   OUROBOROS_MODEL_SAFETY_RECHECK=NEW, OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING=recheck_tier)
    save_role_choices({"light": (OLD, False), **({"safety_recheck": (NEW, False)} if chosen else {})})

    def send(model, wire):
        if model == OLD:
            return '{"status":"SUSPICIOUS","reason":"check the audience"}'
        return completion(wire)

    h.send = send
    assert h.check()[0]
    assert [call["model"] for call in h.calls] == [OLD, NEW]
    assert h.calls[0]["wire"]["options"]["processingPreference"] == "fast"
    assert h.calls[1]["wire"].get("service_tier") == ("priority" if chosen else None)


def test_manual_safety_switch_rebuilds_wire_both_ways_without_recapturing_tier(waiting_safety, monkeypatch):
    h = waiting_safety
    rows = [{"kind": "openai-compatible", "name": "membership", "profile": kimi_code.PROFILE,
             "base_url": kimi_code.BASE_URL, "api_key": "synthetic-key"}]
    settings_path = saved_settings(monkeypatch, None, OUROBOROS_MODEL_LIGHT=MEMBER, OUROBOROS_MODEL_FALLBACKS="",
                                  OUROBOROS_CONNECTIONS=rows, OUROBOROS_MODEL_PROCESSING_PREFERENCES={"light": "fast"})
    revision = save_role_choices({"light": (MEMBER, False)})["light"][-1]
    choices = iter([(OLD, "card-profile", "choose-native"), (MEMBER, "", "choose-membership")])
    document = None

    def switch(row):
        nonlocal document
        model, profile, request_id = next(choices)
        # Fast is paid on the connection it was captured on: Codex gets the ordinary mode, the way back gets Fast again.
        assert row["processing_preference"] == ("fast" if model == OLD else "")
        if model == OLD:
            assert row["connection_profile"] == kimi_code.PROFILE and row["refusal_code"] == "subscription_window_exhausted"
            # Change only the saved tier while the card is open; Switch keeps the call's captured tier.
            save_role_choices({}, OUROBOROS_MODEL_PROCESSING_PREFERENCES={"light": "economy"})
            document = settings_path.read_bytes()
        h.choose(row, "switch", request_id, model=model, use_local=False, credential_profile_id=profile)

    def send(model, wire):
        if model == OLD:
            assert h.rows[-1]["applied_request_id"] == "choose-native"
            assert "response_format" not in wire
            assert wire["account"] == {"mode": "pin", "profileId": "card-profile"}
            assert "processingPreference" not in wire["options"]
            return QUOTA
        assert model == MEMBER and wire["response_format"] == JSON_FORMAT and wire["max_tokens"] == 2000
        assert "service_tier" not in wire  # Kimi's wire has no native tier field
        if len(h.calls) == 1:
            return refusal(429, "You've reached your 5-hour usage limit")
        assert h.rows[-1]["applied_request_id"] == "choose-membership"
        return completion(wire)

    h.on_wait, h.send = switch, send
    assert h.check()[0]
    assert [row["model"] for row in h.calls] == [MEMBER, OLD, MEMBER]
    assert [(row["model"], row["resolution"], row["applied_request_id"]) for row in h.rows if row["state"] == "resolved"] == [
        (MEMBER, "model_switched", "choose-native"), (OLD, "model_switched", "choose-membership")]
    [usage] = [row["usage"] for row in h.ctx.event_queue.queue if row["type"] == "llm_usage"]
    assert usage["model_role_route"] == {"role": "safety", "model": MEMBER, "use_local": False,
                                         "processing_connection": (revision, ""),
                                         "processing_preference": "fast", "credential_profile_id": ""}
    assert h.waiter.overrides["safety"] == {"model": MEMBER, "use_local": False, "model_account_override": ""}
    assert settings_path.read_bytes() == document


@pytest.mark.parametrize("stop", [False, True])
def test_stop_or_unknown_after_a_slot_move_cannot_become_a_new_check(waiting_safety, monkeypatch, stop):
    h = waiting_safety
    unknown = httpx.ReadTimeout("fixture response disconnected")

    def change(_row):
        saved_settings(monkeypatch, None, OUROBOROS_MODEL_LIGHT=NEW, USE_LOCAL_LIGHT=True)
        if stop:
            h.stop = "finalize_requested"

    def local_send(**wire):
        h.sent(LOCAL, wire)
        raise unknown

    sdk = SimpleNamespace(base_url="http://127.0.0.1:8766/v1/", chat=SimpleNamespace(completions=SimpleNamespace(create=local_send)))
    monkeypatch.setattr(LLMClient, "_get_local_client", lambda _self: sdk)
    monkeypatch.setattr(llm_local, "_serving_evidence", lambda _base_url: {})  # no live model or formatter to probe

    def send(model, wire):
        if model == OLD:
            return QUOTA
        if model == FALLBACK:
            return fallback_refusal()
        assert model == LOCAL and "response_format" not in wire

    h.on_wait, h.send = change, send
    if stop:
        with pytest.raises(model_wait.ModelWaitInterrupted) as caught:
            h.check()
        assert caught.value.control_reason == "finalize_requested"
    else:
        result = h.check()
        assert not result[0] and "fixture response disconnected" in result[1]
        assert unknown.model_role_route["model"] == NEW and unknown.model_role_route["use_local"]
        assert unknown.physical_attempt_capture.state == "unresolved"
    assert [row["model"] for row in h.calls] == [OLD, FALLBACK, OLD] + ([] if stop else [LOCAL])
    assert h.rows[-1]["resolution"] == ("finalize_requested" if stop else "route_moved")


BACKUP_SUB, MOVED_SUB = "claudexor::codex=backup", "claudexor::codex=moved"


def test_safety_fallback_repair_quota_on_a_moved_slot_stays_scoped_to_the_walk(waiting_safety, monkeypatch):
    """#6948: a Safety fallback JSON-repair retry that hits quota while OUROBOROS_MODEL_FALLBACKS moved must not
    let a bare ROUTE_MOVED_WAKE escape the check. The wait-entry interrupt carries helper_rebind, the waitable
    wrapper rebinds the repair onto the moved slot, and the parent tool call is never aborted."""
    h = waiting_safety
    saved_settings(monkeypatch, None, OUROBOROS_MODEL_FALLBACKS=BACKUP_SUB)

    def send(model, wire):
        number = len(h.calls)
        if model == OLD:
            return QUOTA  # the primary's quota walks the chain down to the fallback
        if model == BACKUP_SUB:
            if number == 2:
                saved_settings(monkeypatch, None, OUROBOROS_MODEL_FALLBACKS=MOVED_SUB)  # the slot moves between
                return "not a verdict"  # the walk's selection and the repair retry's wait entry
            return QUOTA  # the repair retry hits quota at the moved slot's wait entry
        assert model == MOVED_SUB
        return SAFE  # the rebinding repair answers on the moved slot

    h.send = send
    assert h.check()[0]  # the check answers: no ModelWaitInterrupted escapes into the parent call
    assert [row["model"] for row in h.calls] == [OLD, BACKUP_SUB, BACKUP_SUB, MOVED_SUB]
    assert safety.REPAIR_INSTRUCTION in h.calls[-1]["wire"]["messages"][1]["content"]
    assert h.rows == []  # the interrupt stayed at wait entry: no card was published, nothing woke the round


def test_safety_fallback_repair_quota_wait_survives_an_account_edit_and_a_later_slot_move(waiting_safety, monkeypatch):
    """The positive path beside #6948: an account-only edit on the same fallback model passes wait entry while
    ignored_slot is empty, and the published card stays scoped — the helper's watch state carries no fallback
    entry, so a later OUROBOROS_MODEL_FALLBACKS move cannot wake it — until the owner's Retry keeps the call on
    its own route and the repair answers."""
    h = waiting_safety
    saved_settings(monkeypatch, None, OUROBOROS_MODEL_FALLBACKS=BACKUP_SUB)

    def send(model, wire):
        number = len(h.calls)
        if model == OLD:
            return QUOTA
        if model == BACKUP_SUB:
            if number == 2:
                saved_settings(monkeypatch, None,
                               OUROBOROS_MODEL_ACCOUNTS={"light": "old-profile", "fallback": ["fallback-profile"]})
                from ouroboros.model_slots import kept_route_binding
                assert kept_route_binding(BACKUP_SUB, False, "fallback:0")[2] == "fallback-profile"
                return "not a verdict"
            if number == 3:
                return QUOTA  # the repair retry waits: its wait entry passes the account-only edit
            return SAFE
        pytest.fail(f"unexpected route {model}")

    def on_wait(row):
        # After publication the helper's watch state holds no fallback entry: a move cannot wake this wait.
        state = route_choice.wait_watch_entry(h.waiter, "fallback:0", BACKUP_SUB, False)
        assert state["fallback_entry"] is None
        saved_settings(monkeypatch, None, OUROBOROS_MODEL_FALLBACKS=MOVED_SUB)
        assert route_choice.wait_watch_change(h.waiter, state) == ("", None)
        saved_settings(monkeypatch, None, OUROBOROS_MODEL_FALLBACKS=BACKUP_SUB)  # the owner retries the same route
        h.choose(row, "retry", "retry-after-account-edit")

    h.on_wait, h.send = on_wait, send
    assert h.check()[0]
    assert [row["model"] for row in h.calls] == [OLD, BACKUP_SUB, BACKUP_SUB, BACKUP_SUB]
    assert [(row["state"], row.get("resolution")) for row in h.rows] == [("waiting", None), ("resolved", "retry_requested")]
    assert safety.REPAIR_INSTRUCTION in h.calls[-1]["wire"]["messages"][1]["content"]
