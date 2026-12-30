"""Owner model switches reprepare frozen review assignments, never their tools."""

from copy import deepcopy
from dataclasses import asdict, replace
import asyncio
import json
from types import SimpleNamespace

import pytest

from ouroboros import capability_evidence as ce
from ouroboros.llm import LLMClient
from ouroboros.review_records import ReviewSlot, apply_review_model_override
from ouroboros.reviewer_slot_config import ConfiguredReviewerSlot
from tests.test_llm_claudexor import MODEL, ROUTE, result, ledger, setup as gateway_fixture
from tests.test_model_wait import live_wait as wait_fixture

setup = gateway_fixture
live_wait = wait_fixture


def _switch(model, profile="", local=False):
    return {"model": model, "model_account_override": profile, "use_local": local}


def _advertise_fast(monkeypatch):
    from ouroboros import llm_claudexor

    monkeypatch.setattr(llm_claudexor, "_PROCESSING_PREFERENCES", {})
    monkeypatch.setattr(llm_claudexor, "model_sources", lambda **kw: {
        "sources": [{"id": "codex", "processingPreferences": ["standard", "fast"]}]})


@pytest.mark.parametrize("tier", ["fast", "ultrafast"])
def test_remote_review_rechecks_the_recipient_even_when_the_engine_keeps_its_name(monkeypatch, tier):
    from ouroboros import remote_placement
    from ouroboros.review_execution import ApiChatReviewExecutor, ReviewAssignment

    route = "claudexor@lab::codex=first"
    recipients = {"lab": "a" * 64, "other": "b" * 64}
    monkeypatch.setattr(remote_placement, "processing_recipient", recipients.get)
    seat = ReviewSlot("critic", route, processing_preference=tier)
    executor = ApiChatReviewExecutor(ReviewAssignment(SimpleNamespace(), seat))
    first = executor.assignment.slot
    assert executor._api_binding()["processing_connection"] == ("remote:" + "a" * 64, "")
    def move(slot, model):
        return apply_review_model_override(slot, {slot.model_role: _switch(model)})

    away = move(first, "claudexor@other::codex=first")
    assert not away.processing_preference
    for replaced in ("b" * 64, ""):
        recipients["lab"] = replaced
        assert not move(away, route).processing_preference
    recipients["lab"] = "a" * 64
    assert move(away, route).processing_preference == tier


def test_catalog_placement_keeps_fast_and_the_pin_on_their_own_engine():
    from ouroboros.remote_placement import bind_agent_fast
    from ouroboros.reviewer_slot_config import (
        PoolSeat, composed_review_pool, review_pool_rows, review_pool_slots, row_at_effort_order,
    )
    from tests.review_pool_rosters import pool_roster, pool_seat

    settings = {"OUROBOROS_SUBAGENTS": pool_roster(
        pool_seat("critic", MODEL, processing_preference="fast", profile_id="mac-pin")),
        "OUROBOROS_NEW_SESSIONS_COMPUTER": "lab"}
    [legacy] = review_pool_rows(settings)
    assert legacy.processing_preference == "" and legacy.held_processing is None
    bind_agent_fast(settings, "critic", {})
    [here] = review_pool_rows(settings)
    assert (here.target_id, here.processing_preference, here.profile_id) == (MODEL, "fast", "mac-pin")
    there = {**settings, "OUROBOROS_SUBAGENT_COMPUTERS": '{"critic":"vps"}'}
    [row], [seat] = review_pool_rows(there), review_pool_slots(there)
    assert (row.target_id, row.processing_preference, row.profile_id) == ("claudexor@vps::codex=exact-model", "", "")
    assert (seat.model, seat.processing_preference, seat.session_profile) == (row.target_id, "", "")
    ordered = row_at_effort_order(row, "high")
    with composed_review_pool([PoolSeat(seat, ("change",))]):
        [composed] = review_pool_slots(role_hint="critic")
    assert ordered and ordered.effort and composed.role_hint == "critic"
    for placed in (row, seat, ordered, composed):
        assert placed.held_processing == here.held_processing and "held_processing" not in asdict(placed)
        back = apply_review_model_override(placed, {"reviewer:critic": _switch(MODEL)})
        assert back.processing_preference == "fast"
    assert apply_review_model_override(seat, {"reviewer:critic": _switch(MODEL)}).session_profile == ""


@pytest.mark.parametrize("tier", ["fast", "ultrafast", "standard", "economy", "", None])
def test_switch_prices_the_effective_tier_and_keeps_the_reviewers_choice_for_its_return(tier, monkeypatch, tmp_path):
    from ouroboros import usage_accounting as ua
    from ouroboros.usage_admission import review_slot_wave_fields

    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    monkeypatch.setenv("OPENAI_API_SURFACE", "chat_completions")
    monkeypatch.setenv("OUROBOROS_PROCESSING_PREFERENCE", "")
    monkeypatch.setattr(ua, "estimate_cost_optional",
                        lambda *a, **kw: 2.0 if kw.get("processing_mode") == "priority" else 0.25)
    slot = ReviewSlot("critic", MODEL, processing_preference=tier, session_profile="a")
    role = slot.model_role
    expected = "" if tier in ("fast", "ultrafast") else tier
    for choice in (_switch("claudexor@vps::codex=exact-model"), _switch("claudexor::claude=other"),
                   _switch(MODEL, local=True), _switch("openai::test-model")):
        changed = apply_review_model_override(slot, {role: choice})
        assert changed.processing_preference == expected
        assert apply_review_model_override(changed, {role: choice}) == changed
        slot = changed
    # A peer actually chose Fast on that API. Only that seat buys priority.
    peer = ReviewSlot("peer", "openai::first", processing_preference="fast")
    peer = apply_review_model_override(peer, {peer.model_role: _switch(slot.model)})
    wave = review_slot_wave_fields([slot, peer])
    assert wave["processing_preferences"] == [expected or "", "fast"]
    price = ua.review_wave_admission(tmp_path, root_task_id="review", prompt_chars=400,
                                     remaining_usd_override=10, **wave)
    assert price["slot_bounds"] == [0.25, 2.0]
    other = "claudexor::codex=another-model"
    for choice in (_switch(other, "b"), _switch(other, "a"), _switch(MODEL, "b"), _switch(MODEL)):
        slot = apply_review_model_override(slot, {role: choice})
        assert slot.processing_preference == ("" if tier == "ultrafast" else tier)
        assert slot.session_profile == choice["model_account_override"]
    back = apply_review_model_override(slot, {role: _switch(MODEL, "a")})
    assert back.processing_preference == tier and back.session_profile == "a"


def test_pure_projection_preserves_native_delivery_and_changes_only_one_role():
    # F8: the delivery class is the slot's own fact; the subagent id is identity only.
    native = ReviewSlot(slot_id="critic", model=MODEL, effort="high", subagent_id="frozen-actor", session_profile="a",
                        native_retrieval_override=True)
    other = replace(native, slot_id="other", session_profile="other-pin")
    override = {"reviewer:critic": {"model": "local-review", "model_account_override": "", "use_local": True},
                "main": {"model": "unrelated", "model_account_override": "main", "use_local": False}}
    applied = apply_review_model_override(native, override)
    assert (applied.slot_id, applied.effort, applied.subagent_id, applied.native_retrieval) == ("critic", "high", "frozen-actor", True)
    assert (applied.model, applied.session_profile, applied.use_local) == ("local-review", "", True)
    assert native.model == MODEL and native.session_profile == "a"
    assert apply_review_model_override(other, override) is other
    configured = ConfiguredReviewerSlot("critic", "api_chat", MODEL, subagent_id="actor")
    assert apply_review_model_override(configured, override).native_retrieval
    # The override is keyed by the row's identity alone: a caller-named identity
    # (the deep review's Main row, a preflight seat) takes the same projection.
    assert apply_review_model_override(configured, {"reviewer:main": override["reviewer:critic"]},
                                       slot_id="main").use_local is True


def test_catalog_id_main_is_a_distinct_send_role_from_the_builtin_main_reviewer(tmp_path, monkeypatch):
    from ouroboros import remote_recipients as recipients, reviewer_window
    from tests.test_remote_recipients import THERE, _admitted, _grant, _settings
    from ouroboros.configured_subagents import parse_configured_subagents
    from ouroboros.model_slots import _persisted_role
    from ouroboros.remote_recipients import send_purpose
    from ouroboros.review_execution import ApiChatReviewExecutor, ReviewAssignment
    from ouroboros.review_native_episode import NativeToolRoundReviewExecutor
    from ouroboros.review_records import ReviewRequest

    raw = {"subagent_id": "main", "recommended_use": "fixture reviewer",
           "route": {"kind": "api_model", "target_id": MODEL}, "review_eligible": True}
    parsed = parse_configured_subagents({"enabled": True, "items": [raw]})
    with pytest.raises(ValueError, match="subagent_id must match"):
        parse_configured_subagents({"enabled": True, "items": [{**raw, "subagent_id": "catalog:main"}]})
    request = ReviewRequest(surface="test", goal="inspect a fixture", session_task="Inspect the fixture.",
                            session_root=str(tmp_path), policy={"output_shape": "report"})
    configured = ReviewSlot(slot_id="main", subagent_id=parsed.items[0].subagent_id, model=THERE)
    builtin = replace(configured, subagent_id="")
    for slot, purpose, persistence in ((configured, "", ("reviewer", "main")),
                                       (builtin, "main", ("main", ""))):
        assignment = ReviewAssignment(request=request, slot=slot)
        packet = ApiChatReviewExecutor(assignment)._kwargs()["model_role"]
        native = NativeToolRoundReviewExecutor(assignment)._chat_kwargs([], [], 128)["model_role"]
        assert packet == native and send_purpose(packet) == purpose and _persisted_role(packet) == persistence
    assert send_purpose("subagent:main") == "" and _persisted_role("subagent:main") == ("subagent", "main")

    grants, sends = [], []
    monkeypatch.setattr(recipients, "_live_settings", lambda: _settings(THERE, grants=list(grants)))
    monkeypatch.setattr(reviewer_window, "resolve_reviewer_window",
                        lambda model, **_kw: reviewer_window.ReviewerWindow(model=model))

    class Sender:
        def chat(self, **kwargs):
            sends.append(_admitted(kwargs["model"], kwargs["model_role"]))
            return {"content": "Read."}, {}

    for executor in (ApiChatReviewExecutor, NativeToolRoundReviewExecutor):
        for slot, consent, admitted in ((configured, [], True), (builtin, [], False), (builtin, ["main"], True)):
            grants[:] = [_grant(scope) for scope in consent]
            sends.clear()
            executor(ReviewAssignment(request=request, slot=slot), llm=Sender()).execute()
            assert sends == [admitted], (executor.__name__, slot.model_role, consent)
    grants[:] = [_grant("main")]
    assert not _admitted(THERE, configured.model_role), "outside its seat a catalog label is no consent"


def test_triad_cold_probe_is_sent_as_its_own_seat(tmp_path, monkeypatch):
    from ouroboros import config, remote_recipients as recipients
    from ouroboros.density_identity import target_scope
    from ouroboros.llm_routing import resolve_target
    from ouroboros.remote_engines import DEFAULT_ENGINE_HOME
    from ouroboros.reviewer_window import SizedWindow
    from ouroboros.tools import review, review_admission
    from tests.test_remote_recipients import ENGINE, HERE, THERE, _admitted, _settings

    sends = []
    settings = _settings(HERE)  # Trusted SSH principal and engine store, but no Main send grant.
    next(row for row in settings["OUROBOROS_ENGINE_CONNECTIONS"] if row["name"] == ENGINE)["engine_home"] = DEFAULT_ENGINE_HOME
    monkeypatch.setattr(recipients, "_live_settings", lambda: settings)
    monkeypatch.setattr(config, "runtime_settings", lambda: settings)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(review, "LLMClient", object)

    def small_window(model, **binding):
        assert binding["model_role"] == "reviewer:catalog:main"
        target = resolve_target(model, config.runtime_settings())
        density_scope = target_scope(target)
        assert density_scope  # A seat-denial test cannot pass by preventing the probe from binding any recipient.
        return SizedWindow(40_000, capability_route=target["capability_route"], density_scope=density_scope,
                           use_local=False)

    monkeypatch.setattr(review, "reviewer_context_window", small_window)
    monkeypatch.setattr("ouroboros.llm_observability.chat_observed", lambda _llm, **kw: (
        sends.append((kw["model_role"], _admitted(kw["model"], kw["model_role"]))) or {"content": "OK"}, {}))
    review_admission.fit_triad_prompt(
        [THERE], lambda *_a: ("x" * 400_000, 1), "files", "diff", "file.py", tmp_path,
        ctx=SimpleNamespace(drive_root=tmp_path), slots=[ReviewSlot("main", THERE, subagent_id="main")],
        compact_diff=lambda: "")
    assert sends == [("reviewer:catalog:main", True)]


@pytest.mark.parametrize("narrow", [False, True])
def test_native_wait_switch_keeps_reads_and_sends_with_the_new_window_facts(live_wait, monkeypatch, narrow):
    from ouroboros.review_native_episode import NativeToolRoundReviewExecutor
    from ouroboros.review_execution import ReviewAssignment
    from ouroboros.review_records import ReviewRequest

    root, gateway, client, controller, events, decide = live_wait
    subject = root / "subject"
    subject.mkdir(parents=True)
    (subject / "file.txt").write_text("completed original read", encoding="utf-8")
    route_b = {**ROUTE, "credentialProfileId": "account-b", "accountFingerprint": "fingerprint-b"}
    first = result()
    first["message"] = {"role": "assistant", "content": "Inspecting", "tool_calls": [
        {"id": "read-one", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"file.txt"}'}}]}
    quota = result(outcome="failed", problem={"code": "subscription_window_exhausted", "message": "quota"})
    final = result(route=route_b)
    final["message"] = {"role": "assistant", "content": '[{"severity":"advisory","item":"x","evidence":"e","recommendation":"r"}]'}
    gateway.results, gateway.dispatch = [first, quota, final], ["response_received", "not_started", "response_received"]
    monkeypatch.setattr(ce, "resolve_review_token_density", lambda *_a, **_kw: (1.0, "measured"))

    def catalog(source, profile=None, *, requested_model=None):
        profile = profile or "account-a"
        return {"source": source, "credentialProfileId": profile,
                "accountFingerprint": "fingerprint-b" if profile == "account-b" else "fingerprint-a",
                "observedAt": ce.utc_now_iso(), "provenance": "fixture",
                "models": [{"id": "exact-model", "contextWindow": 4_000 if narrow and profile == "account-b" else 800_000}]}

    monkeypatch.setattr(LLMClient, "claudexor_model_catalog", staticmethod(catalog))
    from ouroboros import config
    monkeypatch.setattr(config, "DATA_DIR", root)
    # Native facts read existing metadata without fetching. Seed exact account
    # evidence so the returned physical account can resolve its own window.
    for route in (ROUTE, route_b):
        ce.probe(root, provider="claudexor", model=MODEL,
                 options=ce.model_account_options(MODEL,
                     credential_profile_id=route["credentialProfileId"], model_route=route))
    decisions = []

    def choose(*_args, **_kwargs):
        event = next(event for event in reversed(list(events.queue)) if event.get("type") == "task_model_wait")
        response = decide({"request_id": "switch", "decision_id": f"model_wait:task-one:{event['wait_id']}",
                           "revision": event["revision"], "action": "switch", "model": MODEL,
                           "credential_profile_id": "account-b", "use_local": False, "persist_role": False})
        assert response.status_code == 202
        decisions.append(response)
        return {}

    monkeypatch.setattr(client, "claudexor_model_catalog", choose)
    request = ReviewRequest(surface="multi_model_review", goal="Review", task_id="task-one",
                            session_root=str(subject), session_task="Read file.txt and review it.",
                            policy={"output_contract": "JSON array of findings"})
    slot = ReviewSlot("critic", MODEL, session_profile="account-a", subagent_id="frozen-actor")
    executor = NativeToolRoundReviewExecutor(ReviewAssignment(request, slot, call_id="episode"), llm=client)
    reads = []
    real_read = executor._execute_inspection_call

    def read_once(*args, **kwargs):
        reads.append(1)
        return real_read(*args, **kwargs)

    monkeypatch.setattr(executor, "_execute_inspection_call", read_once)
    prepared_facts = []
    real_reprepare = executor._reprepare_model_call

    def reprepare(*args, **kwargs):
        prepared = real_reprepare(*args, **kwargs)
        prepared_facts.append(executor._context_facts(prepared["messages"], prepared["tools"]))
        return prepared

    monkeypatch.setattr(executor, "_reprepare_model_call", reprepare)
    answer = executor.execute()
    assert answer.raw_text == final["message"]["content"]
    assert answer.usage["model_role_route"]["credential_profile_id"] == "account-b"
    assert answer.usage["claudexor"]["route"] == route_b
    sent = gateway.uploads[-1][0]
    assert sent["account"] == {"mode": "pin", "profileId": "account-b"}
    assert any(message.get("role") == "tool" and "completed original read" in message["content"] for message in sent["messages"])
    assert answer.usage["native_rounds"] == 2 and len(gateway.accepted_operations) == 3
    window = answer.usage["native_context"]["window"]
    assert window["window_tokens"] == (4_000 if narrow else 800_000)
    assert window["status"] == "confirmed"
    assert "native_transcript_bound" not in answer.usage
    switched = prepared_facts[-1]
    # Before the new account has physically responded its fingerprint is not
    # known on this request, so the old account's window is never substituted.
    assert switched["window"]["window_tokens"] is None
    assert switched["window"]["model"] == MODEL
    assert switched["previous_request"]["requested_profile"] == "account-a"
    assert switched["previous_request"]["round"] == 1
    assert switched["previous_request"]["prompt_tokens"] == 20
    assert "free_tokens" not in switched
    # Local format repair keeps the already-completed episode, even for the small window.
    assert executor.execute().raw_text == answer.raw_text
    assert len(gateway.accepted_operations) == 3
    assert len(reads) == len(decisions) == 1
    assert controller.overrides.keys() == {"reviewer:critic"}
    assert [row["state"] for row in ledger(root)].count("settled") == 2


def test_native_switch_prices_both_api_reads_without_fast_and_returns_to_codex(live_wait, monkeypatch):
    from ouroboros import pricing, reviewer_window, usage_accounting as ua
    from ouroboros.model_slots import apply_wait_rebind
    from ouroboros.review_execution import ReviewAssignment
    from ouroboros.review_native_episode import NativeToolRoundReviewExecutor
    from ouroboros.review_records import ReviewRequest
    from tests._native_model_testing import receipt

    root, gateway, client, controller, _events, _decide = live_wait
    subject = root / "subject"
    subject.mkdir()
    for i in (1, 2):
        (subject / f"{i}.txt").write_text(f"evidence-{i}", encoding="utf-8")
    monkeypatch.setattr(reviewer_window, "resolve_reviewer_window",
                        lambda model, **_kw: reviewer_window.ReviewerWindow(model=model))
    _advertise_fast(monkeypatch)
    quota = result(outcome="failed", problem={"code": "subscription_window_exhausted", "message": "quota"})
    answer = '[{"severity":"advisory","item":"x","evidence":"e","recommendation":"r"}]'
    final = {**result(), "message": {"role": "assistant", "content": answer},
             "processing": receipt("fast", "priority", "fast")}
    gateway.results, gateway.dispatch = [quota, final], ["not_started", "response_received"]
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    monkeypatch.setenv("OPENAI_API_SURFACE", "chat_completions")
    monkeypatch.setattr("ouroboros.llm.transport_no_proxy", lambda: False)
    monkeypatch.setattr(client, "_get_supported_parameters", lambda *a: None)
    monkeypatch.setattr(pricing, "estimate_cost_optional", lambda *a, **kw: None)
    monkeypatch.setattr(ua, "estimate_cost_optional",
                        lambda *a, **kw: 2.0 if kw.get("processing_mode") == "priority" else 0.25)
    sent = []

    def create(**payload):
        sent.append(deepcopy(payload))
        i = len(sent)
        data = json.dumps({"path": f"{i}.txt"})
        call = {"id": f"read-{i}", "type": "function", "function": {"name": "read_file", "arguments": data}}
        if payload["tools"][0]["type"] == "custom":
            call = {"id": f"read-{i}", "type": "custom", "function": None, "custom": {"name": "read_file", "input": data}}
        return SimpleNamespace(model_dump=lambda: {
            "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [call]}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 7, "cost": 0}})

    remote = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(client, "_get_remote_client", lambda target: remote)
    monkeypatch.setattr(client, "_make_no_proxy_client", lambda *a, **kw: (remote, SimpleNamespace(close=lambda: None)))
    slot = ReviewSlot("critic", MODEL, session_profile="account-a", processing_preference="fast")
    request = ReviewRequest(surface="multi_model_review", goal="Review", task_id="task-one",
                            session_root=str(subject), session_task="Read both files and review them.",
                            policy={"output_contract": "JSON array of findings"})
    executor = NativeToolRoundReviewExecutor(ReviewAssignment(request, slot, call_id="episode"), llm=client)
    read = executor._execute_inspection_call

    def switch(_client, _error, values):
        assert not sent
        controller.overrides[slot.model_role] = _switch("openai::test-model")
        return apply_wait_rebind(values, ("openai::test-model", False, ""), explicit=True)

    def inspect(*args, **kwargs):
        message = read(*args, **kwargs)
        if len(sent) == 2:
            controller.overrides[slot.model_role] = _switch(MODEL, "account-a")
        return message

    monkeypatch.setattr(controller, "wait", switch)
    monkeypatch.setattr(executor, "_execute_inspection_call", inspect)
    assert executor.execute().raw_text == answer
    assert executor.execute().raw_text == answer  # a format retry reads the completed episode
    assert len(sent) == 2
    assert all("service_tier" not in body and "service_tier" not in (body.get("extra_body") or {}) for body in sent)
    assert "evidence-1" in str(sent[1]["messages"])
    assert "evidence-2" in str(gateway.uploads[-1][0]["messages"])
    assert [body["options"]["processingPreference"] for body, *_ in gateway.uploads] == ["fast", "fast"]
    paid = [row for row in ledger(root) if row["provider"] == "openai"]
    assert [row["reservation_upper_bound_usd"] for row in paid] == [0.25, 0.25]


def test_packet_return_uses_frozen_tier_but_paid_identity_only_records_the_effective_choice(live_wait, monkeypatch):
    from ouroboros.review_dispatch import review_operation_binding, review_reconciliation_identity
    from ouroboros.review_execution import ApiChatReviewExecutor, ReviewAssignment
    from ouroboros.review_records import ReviewRequest
    from tests._native_model_testing import receipt

    _root, gateway, client, controller, _events, _decide = live_wait
    _advertise_fast(monkeypatch)
    gateway.results = [{**result(), "message": {"role": "assistant", "content": "[]"},
                        "processing": receipt("fast", "priority", "fast")}]
    request = ReviewRequest(surface="multi_model_review", goal="Review", task_id="task-one",
                            messages=[{"role": "user", "content": "Review this"}])
    home = ReviewSlot("critic", MODEL, processing_preference="fast")
    away = apply_review_model_override(home, {home.model_role: _switch("openai::test-model")})
    saved = asdict(away)
    assert "held_processing" not in saved and saved["processing_preference"] == ""
    restored = ReviewSlot(**saved)
    assert review_operation_binding(request, away, "once") == review_operation_binding(request, restored, "once")
    assert review_reconciliation_identity(request, [away], root_task_id="task-one") == (
        review_reconciliation_identity(request, [restored], root_task_id="task-one"))
    controller.overrides[home.model_role] = _switch(MODEL, "account-a")
    ApiChatReviewExecutor(ReviewAssignment(request, away, call_id="packet"), llm=client).execute()
    assert [body["options"]["processingPreference"] for body, *_ in gateway.uploads] == ["fast"]


def test_packet_retry_starts_on_the_switched_payer_and_can_return_to_fast(live_wait):
    from ouroboros.model_wait import model_waitable
    from ouroboros.review_execution import ApiChatReviewExecutor, ReviewAssignment
    from ouroboros.review_records import ReviewRequest

    _root, _gateway, _client, controller, _events, _decide = live_wait
    home = ReviewSlot("critic", MODEL, session_profile="account-a", processing_preference="fast")
    away = _switch("openai::test-model")
    sent = []

    class Receiver:
        @model_waitable
        def chat(self, model, model_account_override, processing_preference, **kwargs):
            sent.append((model, model_account_override, processing_preference))
            return {"content": "" if len(sent) == 1 else "[]"}, {}

    request = ReviewRequest(surface="multi_model_review", goal="Review", task_id="task-one")
    executor = ApiChatReviewExecutor(ReviewAssignment(request, home), llm=Receiver())
    controller.overrides[home.model_role] = away
    assert executor.execute().raw_text == ""
    retry = executor._kwargs()
    assert (retry["model"], retry["model_account_override"], retry["processing_preference"]) == sent[0]
    controller.overrides[home.model_role] = _switch(MODEL, "account-a")
    assert executor.execute().raw_text == "[]"
    assert sent == [(away["model"], "", ""), (MODEL, "account-a", "fast")]


@pytest.mark.parametrize("native", [False, True], ids=["packet-retry", "native-tool-round"])
@pytest.mark.parametrize("change", ["unchanged", "before-return", "after-prepare", "during-wait", "through-reprepare",
                                    "first-record", "first-record-after-prepare", "document-after-prepare"])
def test_review_returns_only_to_the_original_api_revision(live_wait, monkeypatch, native, change):
    """Switch back to a second model on the same named API. Replace it even after the next call was prepared."""
    from ouroboros import provider_connections, reviewer_window
    from ouroboros.model_slots import apply_wait_rebind
    from ouroboros.route_health import API_KEY_AUTH, connection_revision_key, live_connection_revision_key
    from ouroboros.review_execution import ApiChatReviewExecutor, ReviewAssignment
    from ouroboros.review_native_episode import NativeToolRoundReviewExecutor
    from ouroboros.review_records import ReviewRequest
    from tests._shared import saved_settings
    from tests.test_api_key_wait import _write_recorded_settings

    root, _gateway, client, controller, _events, _decide = live_wait
    for key in ("OUROBOROS_CONNECTIONS", "OUROBOROS_SETTINGS_SHA256"):
        monkeypatch.delenv(key, raising=False)
    model = "openai@team::second"

    def document(key):
        return {"OUROBOROS_CONNECTIONS": [{"kind": "openai", "name": "team", "api_key": key}]}

    def replace_key():
        _write_recorded_settings(document("fixture-b"))
        new = provider_connections.live_connection_account(model)
        assert new.startswith("api:openai@team#") and new != old

    def save_before_record(**extra):
        # Pause the real settings writer between publishing the document and its revision record.
        pending = []
        with monkeypatch.context() as save:
            save.setattr(provider_connections, "record_connection_revisions", lambda *args: pending.append(args))
            _write_recorded_settings({**document("fixture-a"), **extra})
        return pending.pop()

    saved_settings(monkeypatch, root, **document("fixture-a"))
    recorded = change not in ("first-record", "first-record-after-prepare", "document-after-prepare")
    if recorded:
        _write_recorded_settings(document("fixture-a"))
    elif change == "first-record-after-prepare":
        first = save_before_record()
    old = live_connection_revision_key(model)
    assert old.startswith("api:openai@team#") if recorded else ":openai@team:document:" in old
    home = ReviewSlot("critic", "openai@team::first", processing_preference="fast")
    wait = change in ("during-wait", "through-reprepare")
    start = home if wait else apply_review_model_override(home, {home.model_role: _switch(MODEL)})
    subject = root / "subject"
    subject.mkdir()
    (subject / "file.txt").write_text("evidence", encoding="utf-8")
    request = ReviewRequest(surface="multi_model_review", task_id="task-one", goal="Review",
                            session_root=str(subject), session_task="Read file.txt.", policy={"output_shape": "report"})
    executor_type = NativeToolRoundReviewExecutor if native else ApiChatReviewExecutor
    executor = executor_type(ReviewAssignment(request, start, call_id="return"), llm=client)
    if not wait:
        controller.overrides[home.model_role] = _switch(model)
    if change == "before-return":
        replace_key()
    sent = []
    resolve = client._resolve_remote_target

    def switch(_client, _error, values):
        assert wait and not controller.overrides
        controller.overrides[home.model_role] = _switch(model)
        rebound = apply_wait_rebind(values, (model, False, ""), explicit=True)
        assert rebound["processing_preference"] == "fast"
        # The same account becomes provable again just before or just after the seat is prepared.
        pending = save_before_record(OUROBOROS_TOOL_TIMEOUT_SEC=601)
        prepare = controller.reprepare

        def publish(role, kwargs):
            monkeypatch.setattr(controller, "reprepare", prepare)
            assert kwargs["processing_preference"] == ""
            prepared = prepare(role, kwargs) if change == "through-reprepare" else None
            provider_connections.record_connection_revisions(*pending)
            assert provider_connections.live_connection_account(model) == old
            return prepared if prepared is not None else prepare(role, kwargs)

        monkeypatch.setattr(controller, "reprepare", publish)
        return rebound

    def target(selected):
        if len(sent) == 1:
            if change == "after-prepare":
                replace_key()
            elif change == "first-record-after-prepare":
                provider_connections.record_connection_revisions(*first)  # same file, first revision
                assert provider_connections.live_connection_account(model).startswith("api:openai@team#")
            elif change == "document-after-prepare":
                saved_settings(monkeypatch, root, **document("fixture-edited"))
        return resolve(selected)

    def send(resolved, messages, *_args, **_kwargs):
        if wait and not controller.overrides:
            assert resolved["dispatch_account"] == old and resolved["processing_preference"] == "fast"
            refused = RuntimeError("fixture refusal")
            refused.task_resource_wait_reason = API_KEY_AUTH
            refused.physical_attempt_capture = SimpleNamespace(connection_revision=old)
            raise refused
        actual = connection_revision_key(model, dispatch_account=resolved.get("dispatch_account", ""),
                                         connection_document=resolved.get("connection_document", ""))
        sent.append((resolved["usage_model"], actual == old, resolved["processing_preference"]))
        message = {"role": "assistant", "content": "Done."}
        if len(sent) == 1:
            if change == "first-record":
                replace_key()
            message["content"] = ""
            if native:
                message["tool_calls"] = [{"id": "one", "type": "function", "function": {
                    "name": "read_file", "arguments": '{"path":"file.txt"}'}}]
        return message, {"prompt_tokens": 20, "completion_tokens": 7, "cost": 0}

    monkeypatch.setattr(reviewer_window, "resolve_reviewer_window",
                        lambda model, **_kw: reviewer_window.ReviewerWindow(model=model))
    monkeypatch.setattr(controller, "wait", switch)
    monkeypatch.setattr(client, "_resolve_remote_target", target)
    monkeypatch.setattr(client, "_chat_remote", send)
    if not native:
        assert executor.execute().raw_text == ""
    assert executor.execute().raw_text == "Done."
    fast, ordinary = (model, True, "fast"), (model, False, "")
    if wait:
        assert sent == [(model, True, "")] * 2
    else:
        assert sent == [ordinary if change == "before-return" else fast, fast if change == "unchanged" else ordinary]


@pytest.mark.parametrize("tier,expected", [("fast", "fast"), ("ultrafast", "")])
def test_direct_review_only_fast_can_use_a_temporary_revision(monkeypatch, tmp_path, tier, expected):
    from ouroboros import config, llm_routing
    from ouroboros.model_slots import processing_on_target
    from ouroboros.review_execution import ApiChatReviewExecutor, ReviewAssignment
    from ouroboros.review_native_episode import NativeToolRoundReviewExecutor
    from ouroboros.review_records import ReviewRequest
    from tests._shared import saved_settings
    from tests.test_review_pool import provider_call

    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-env")
    slot = ReviewSlot("critic", "openai::first", processing_preference=tier)
    request = ReviewRequest(surface="plan", goal="Review", messages=[{"role": "user", "content": "Review"}])
    assignment = ReviewAssignment(request, slot)
    packet = ApiChatReviewExecutor(assignment)._kwargs()
    native = NativeToolRoundReviewExecutor(assignment)._chat_kwargs(request.messages, [], 8)
    for kwargs in (packet, native):
        assert kwargs["processing_connection"][0].startswith("proc:")
        assert provider_call(monkeypatch, kwargs)[3] == expected
    read = llm_routing.connection_values

    def first_save(*args):
        saved_settings(monkeypatch, tmp_path, OPENAI_API_KEY="fixture-saved")
        return read(*args)

    with monkeypatch.context() as during:
        during.setattr(llm_routing, "connection_values", first_save)
        mixed = llm_routing.resolve_target(slot.model)
    assert mixed["connection_document"].startswith("unproven:")
    for kwargs in (packet, native):
        assert processing_on_target(mixed, tier, kwargs["processing_connection"]) == ""
        assert provider_call(monkeypatch, kwargs)[3] == ""


def test_unproven_reads_never_match_and_a_document_cannot_confirm_ultrafast():
    from ouroboros.model_slots import processing_on_target
    from ouroboros.provider_connections import processing_revision
    from ouroboros.route_health import connection_revision_key

    model = "openai::first"
    target = {"capability_route": {"model": model}, "connection_document": "unproven:one"}
    assert connection_revision_key(model, connection_document=target["connection_document"]) == ""
    assert processing_on_target(target, "fast", ("", "economy")) == "economy"
    target["connection_document"] = "document:1:2:3"
    raw = connection_revision_key(model, connection_document=target["connection_document"])
    key = processing_revision(raw, target=target)
    assert not processing_on_target(target, "fast", (raw, ""))
    assert processing_on_target(target, "fast", (key, "")) == "fast"
    assert processing_on_target(target, "ultrafast", (key, "")) == ""


def test_synthetic_prompt_keeps_the_paid_slot_and_omits_the_live_return_choice(monkeypatch, tmp_path):
    from ouroboros import observability, route_health
    from ouroboros.triad_review import review_query_error_payload

    monkeypatch.setattr(route_health, "live_connection_revision_key", lambda model, **_kw: "api:openai#" + "a" * 32)
    slot = ReviewSlot("critic", "openai::first", processing_preference="fast")
    away = apply_review_model_override(slot, {slot.model_role: _switch(MODEL)})
    writes = []
    monkeypatch.setattr(observability, "persist_call", lambda _root, **call: writes.append(call) or {"stored": True})
    review_query_error_payload(ctx=SimpleNamespace(drive_root=tmp_path), model=away.model, slot_id=away.slot_id,
                               slot=away, messages=[], error="outer timeout")
    prompt, _error = writes
    assert prompt["manifest"]["synthetic"] is True
    assert prompt["payload"]["slot"] == asdict(ReviewSlot("critic", MODEL, processing_preference=""))
    assert "held_processing" not in prompt["payload"]["slot"]


def test_plan_review_prepares_the_effective_slot_before_capacity(live_wait, monkeypatch):
    # The acceptance packet budget, the other caller this test once covered, left with task acceptance.
    from ouroboros.tools.plan_review_runtime import plan_slot_fit
    from ouroboros import reviewer_window

    _root, _gateway, _client, controller, _events, _decide = live_wait
    slot = ReviewSlot("critic", MODEL, session_profile="account-a")
    controller.overrides["reviewer:critic"] = {"model": "local-review", "use_local": True, "model_account_override": ""}
    calls = []

    def capacity(model, **binding):
        calls.append((model, binding))
        return 600_000

    monkeypatch.setattr(reviewer_window, "reviewer_context_window", capacity)
    accepted, _rows = plan_slot_fit([slot], prompt_chars=200)
    assert accepted[0].model == "local-review" and accepted[0].use_local
    assert calls and all(model == "local-review" and binding["use_local"] is True
                         and binding["credential_profile_id"] == "" for model, binding in calls)
    assert slot.model == MODEL and slot.session_profile == "account-a"


def test_triad_density_switch_reprepares_cap_and_mutates_only_the_frozen_slot(live_wait, monkeypatch):
    from ouroboros.tools import review, review_admission

    root, _gateway, _client, controller, _events, _decide = live_wait
    slots = [ReviewSlot("critic", MODEL, session_profile="account-a", processing_preference="fast")]
    models = [MODEL]
    caps = []

    def window(model, **kwargs):
        caps.append((model, kwargs["credential_profile_id"]))
        return 40_000 if model == MODEL else 800_000

    def switched(*_args, **_kwargs):
        controller.overrides["reviewer:critic"] = {"model": "changed-model", "model_account_override": "account-b", "use_local": False}
        return "unrecorded"

    monkeypatch.setattr(review, "reviewer_context_window", window)
    monkeypatch.setattr(review_admission, "density_probe_before_size_refusal", switched)
    _prompt, _stable, error = review_admission.fit_triad_prompt(
        models, lambda *_args: ("x" * 80_000, 1), "files", "diff", "file.py", root,
        ctx=SimpleNamespace(drive_root=root), slots=slots)
    assert not error and models == ["changed-model"]
    assert slots[0].model == "changed-model" and slots[0].session_profile == "account-b"
    assert slots[0].processing_preference == ""
    assert caps == [(MODEL, "account-a"), ("changed-model", "account-b")]


def test_review_substrate_dispatches_the_effective_profile_with_real_ledger(live_wait, monkeypatch):
    from ouroboros.review_substrate import run_review_request
    from ouroboros.review_records import ReviewRequest

    root, gateway, client, controller, _events, _decide = live_wait
    controller.overrides["reviewer:critic"] = {"model": MODEL, "model_account_override": "account-b", "use_local": False}
    final = result()
    final["message"] = {"content": '[{"severity":"advisory","item":"x","evidence":"e","recommendation":"r"}]'}
    gateway.results = [final]
    request = ReviewRequest(surface="multi_model_review", goal="Review", task_id="task-one",
                            messages=[{"role":"user","content":"Review this"}])
    outcome = run_review_request(request, slots=[ReviewSlot("critic", MODEL, session_profile="account-a")],
                                 drive_root=root, llm=client)
    assert outcome.actors[0]["status"] == "ok"
    assert gateway.uploads[0][0]["account"] == {"mode":"pin", "profileId":"account-b"}
    assert ledger(root)[-1]["state"] == "settled"


def test_raw_triad_query_keeps_frozen_profile_without_wait_override_rescuing_it(setup):
    from ouroboros.tools.review_multi_model import _query_model
    from ouroboros.tools.registry import ToolContext

    root, gateway, client = setup
    completed = result(route={**ROUTE, "credentialProfileId": "account-b", "accountFingerprint": "fingerprint-b"})
    completed["message"] = {"content": '[{"severity":"advisory","item":"x","evidence":"e","recommendation":"r"}]'}
    gateway.results = [completed]
    ctx = ToolContext(repo_dir=root, drive_root=root, task_id="task-one")

    async def run():
        return await _query_model(client, MODEL, [{"role": "user", "content": "Review"}], asyncio.Semaphore(1),
                                  ctx, slot_id="critic", session_profile="account-b", effort="high")

    _model, payload, _extra = asyncio.run(run())
    assert "error" not in payload
    assert gateway.uploads[0][0]["account"] == {"mode": "pin", "profileId": "account-b"}
    assert gateway.uploads[0][0]["options"]["reasoningEffort"] == "high"
    assert ledger(root)[-1]["state"] == "settled" and ledger(root)[-1]["cost_usd"] is None


def test_retrieving_seat_sends_under_the_row_plan_profile_not_the_original_slot(setup, monkeypatch):
    """The one wave dispatches each retrieving seat with the profile its row plan
    carries (`session_profiles`), never the configured slot object's original
    profile: the reservation, the catalog lookup and the pinned send all name
    that account, and the seat's output reserve is scaled by THAT account's window."""
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.review_multi_model import _query_model, _review_output_budget
    from ouroboros.tools.scope_review_contract import SCOPE_REQUIRED_ITEMS
    from ouroboros import config

    root, gateway, client = setup
    monkeypatch.setattr(config, "DATA_DIR", root)
    catalog_reads = []

    def catalog(source, profile=None, *, requested_model=None, for_dispatch=False):
        catalog_reads.append((source, profile, requested_model, for_dispatch))
        return {"source": source, "credentialProfileId": profile, "accountFingerprint": "fingerprint-b",
                "observedAt": ce.utc_now_iso(), "provenance": "fixture",
                "models": [{"id": "exact-model", "contextWindow": 200_000 if profile == "account-b" else 800_000}]}

    monkeypatch.setattr(LLMClient, "claudexor_model_catalog", staticmethod(catalog))
    original = ReviewSlot("scope-one", MODEL, session_profile="account-a")
    completed = result(route={**ROUTE, "credentialProfileId": "account-b", "accountFingerprint": "fingerprint-b"})
    matrix = [{"item": item, "verdict": "PASS", "severity": "advisory", "reason": "ok"} for item in sorted(SCOPE_REQUIRED_ITEMS)]
    completed["message"] = {"content": json.dumps({"change": [], "change_clean": True, "coupling": matrix})}
    gateway.results = [completed]

    async def seat():
        return await _query_model(client, MODEL, [], asyncio.Semaphore(1),
                                  ToolContext(repo_dir=root, drive_root=root, task_id="task-one"),
                                  slot_id=original.slot_id, route=ReviewRouteKind.API_CHAT, effort="high",
                                  session_profile="account-b", native_retrieval=True,
                                  session_task="Review the staged change", session_root=str(root))

    _model, payload, _extra = asyncio.run(seat())
    # Window size no longer decides authority: the seat answers on the account
    # its row was PREPARED with, and that account's profile is what gets pinned.
    assert "error" not in payload and payload["choices"][0]["message"]["content"]
    assert gateway.uploads[0][0]["account"] == {"mode": "pin", "profileId": "account-b"}
    assert set(catalog_reads) == {("codex", "account-b", "exact-model", True)}
    assert payload["usage"]["prompt_tokens"] == 20 and ledger(root)[-1]["state"] == "settled"
    assert payload["prompt_ref"]  # The real substrate persisted its actual request.
    # Every seat of the one wave reserves the one review output budget
    # (review_multi_model._review_output_budget), the retrieving seat included.
    assert payload["usage"]["claudexor"]["output_reserve_tokens"] == _review_output_budget()
    assert original.session_profile == "account-a"
