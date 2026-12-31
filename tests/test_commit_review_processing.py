"""Commit/skill delivery vectors retain the pool's captured processing binding."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from ouroboros import reviewer_slot_config as slots
from ouroboros.remote_placement import bind_agent_fast
from ouroboros.review_execution import ApiChatReviewExecutor, ReviewAssignment, ReviewRouteKind
from ouroboros.review_native_episode import NativeToolRoundReviewExecutor
from ouroboros.settings_integrity import task_settings_scope, task_settings_snapshot
from ouroboros.tools.review_admission import drop_api_rows, seat_vectors
from tests.review_pool_rosters import pool_roster, pool_seat
from tests.test_review_pool import provider_call


MODEL = "openai::gpt-5.6-sol"


@pytest.fixture
def dispatch(monkeypatch, tmp_path):
    """Run the real vector fan-out/constructor, then inspect both executors' sends.

    The substrate is replaced before any custody or provider work; provider_call
    below separately exercises the stock client's resolution with fake transports.
    """
    from ouroboros.tools import review, review_multi_model

    monkeypatch.setenv("OPENAI_API_KEY", "sk-present-key")
    monkeypatch.setenv("OUROBOROS_PROCESSING_PREFERENCE", "fast")
    monkeypatch.setenv("OUROBOROS_MODEL_PROCESSING_PREFERENCES", "{}")
    monkeypatch.setattr(review, "LLMClient", lambda: object())
    monkeypatch.setattr(review, "_parse_model_response", lambda _model, payload, _headers: payload)
    monkeypatch.setattr(review_multi_model, "triad_api_messages", lambda *a, **kw: (
        [{"role": "user", "content": "Review this packet."}], ""))
    seen = {}

    def run(request, *, slots, **_kwargs):
        [slot] = slots
        assignment = ReviewAssignment(request, slot)
        if slot.native_retrieval:
            kwargs = NativeToolRoundReviewExecutor(assignment)._chat_kwargs([], [], 8)
        else:
            kwargs = ApiChatReviewExecutor(assignment)._kwargs()
        seen[slot.slot_id] = (slot, kwargs)
        return SimpleNamespace(actors=[{"slot_id": slot.slot_id, "status": "ok", "raw_text": "[]"}])

    monkeypatch.setattr("ouroboros.review_substrate.run_review_request", run)

    def deliver(plan):
        seen.clear()
        ctx = SimpleNamespace(task_id="processing-regression", drive_root=tmp_path, task_metadata={})
        result = asyncio.run(review_multi_model._multi_model_review_async(
            "review evidence", "review prompt", plan["models"], ctx,
            routes=plan["routes"], row_plan=plan, session_task="Read the change.",
            session_root=str(tmp_path), checking_source={}, layer="core"))
        assert result["model_count"] == len(plan["models"])
        assert all("error" not in row for row in result["results"]), result
        assert len(seen) == len(plan["models"])
        return dict(seen)

    return deliver


@pytest.mark.parametrize(("processing", "local"), [("economy", False), ("ultrafast", False), ("", True)])
def test_empty_pool_main_processing_survives_commit_vectors(monkeypatch, dispatch, local, processing, tmp_path):
    from ouroboros import config
    from ouroboros.provider_connections import live_processing_revision
    from tests._shared import saved_settings
    from tests._task_settings_helpers import save_role_choices

    settings = {
        "OUROBOROS_SUBAGENTS": pool_roster(), "OUROBOROS_MODEL": MODEL,
        "USE_LOCAL_MAIN": str(local), "OUROBOROS_MODEL_ACCOUNTS": '{"main":"main-pin"}',
        "OUROBOROS_PROCESSING_PREFERENCE": "standard" if processing else "",
        "OUROBOROS_MODEL_PROCESSING_PREFERENCES": json.dumps({"main": processing}),
    }
    before = dict(settings)
    if processing == "ultrafast":
        # The task supplies Main's tier, the saved API connection its dispatch revision.
        monkeypatch.setattr(config, "DATA_DIR", tmp_path)
        monkeypatch.delenv("OPENAI_API_KEY")
        monkeypatch.delenv("OPENAI_API_SURFACE", raising=False)
        saved_settings(monkeypatch, tmp_path, OPENAI_API_KEY="fixture-first")
        save_role_choices({})
    with task_settings_scope(task_settings_snapshot(settings, settings)):
        plan = seat_vectors(slots.commit_triad_delivery())
    # Dispatch outside the captured plane: ambient processing is Fast.
    assert plan["processing_preferences"] == [processing]
    seat, kwargs = dispatch(plan)["main"]
    assert seat.native_retrieval and seat.subagent_id == ""
    assert seat.effort == plan["efforts"][0]
    assert seat.processing_preference == kwargs["processing_preference"] == processing
    assert provider_call(monkeypatch, kwargs) == (MODEL, "reviewer:main", "main-pin", processing, local)
    if processing == "ultrafast":
        revision = live_processing_revision(MODEL)
        assert revision.startswith("api:") and kwargs["processing_connection"] == (revision, "")
        save_role_choices({}, OPENAI_API_KEY="fixture-next")
        assert live_processing_revision(MODEL) not in ("", revision)
        assert provider_call(monkeypatch, kwargs)[3] == ""
    assert settings == before


@pytest.mark.parametrize(("processing", "native"), [
    pytest.param("", True, id='-native-chat'), pytest.param("economy", False, id='economy-packet-chat'),
    pytest.param(None, True, id='None-native-chat')
])
def test_local_candidate_keeps_captured_processing_or_inherits_when_unspecified(
        monkeypatch, dispatch, native, processing):
    from ouroboros.llm import LLMClient

    plan = {"models": [MODEL], "routes": [ReviewRouteKind.API_CHAT], "slot_ids": ["main"],
            "use_local": [True], "retrieves": [native], "processing_preferences": [processing]}
    _, kwargs = dispatch(plan)["main"]
    seen = []

    class CandidateBuilt(BaseException):
        """Stop after real construction, before measurement or physical dispatch."""

    def finalized(_client, target, payload, *, measure=True):
        seen.append((target, payload))
        raise CandidateBuilt()

    monkeypatch.setattr("ouroboros.local_model.get_manager", lambda: SimpleNamespace(
        serving_context_evidence=lambda: {"confirmed": True, "context_window": 8192}))
    monkeypatch.setattr(LLMClient, "_get_local_client", lambda _client: object())
    monkeypatch.setattr(LLMClient, "_finalize_local_candidate", finalized)
    client = LLMClient()
    with pytest.raises(CandidateBuilt):
        client.chat(**kwargs)
    [(target, payload)] = seen
    assert target["provider"] == "local" and payload["model"] == "local-model"
    assert target["processing_preference"] == ("fast" if processing is None else processing)


@pytest.mark.parametrize("delivery", ["native", "packet"])
def test_catalog_processing_survives_commit_vectors(monkeypatch, dispatch, delivery):
    settings = {"OUROBOROS_SUBAGENTS": pool_roster(pool_seat(
        "critic", MODEL, delivery=delivery, effort="high",
        processing_preference="economy")), "OUROBOROS_PROCESSING_PREFERENCE": "standard"}
    with task_settings_scope(task_settings_snapshot(settings, settings)):
        plan = seat_vectors(slots.commit_triad_delivery())
    seat, kwargs = dispatch(plan)["critic"]
    assert seat.native_retrieval == (delivery == "native")
    assert (seat.subagent_id, seat.effort) == ("critic", "high")
    assert provider_call(monkeypatch, kwargs) == (MODEL, "reviewer:critic", "", "economy", False)


@pytest.mark.parametrize(("processing", "native"), [
    (None, False),
    pytest.param(["", None], True, id='processing1-True'),
])
def test_missing_processing_vector_or_tail_keeps_unbound_compatibility(monkeypatch, dispatch, native, processing):
    plan = {"models": [MODEL] * 3, "routes": [ReviewRouteKind.API_CHAT] * 3,
            "slot_ids": ["first", "second", "tail"], "use_local": [False] * 3,
            "retrieves": [native] * 3}
    if processing is not None:
        plan["processing_preferences"] = processing
    sent = dispatch(plan)
    for index, name in enumerate(plan["slot_ids"]):
        expected = processing[index] if processing is not None and index < len(processing) else None
        seat, kwargs = sent[name]
        assert seat.processing_preference == expected
        assert provider_call(monkeypatch, kwargs)[3] == ("fast" if expected is None else expected)


def test_filtered_vectors_keep_processing_with_the_selected_seats(dispatch):
    settings = {"OUROBOROS_SUBAGENTS": pool_roster(
        pool_seat("packet", MODEL, processing_preference="fast"),
        pool_seat("native", MODEL, delivery="native", processing_preference="economy"),
        pool_seat("native-empty", MODEL, delivery="native")),
        "OUROBOROS_PROCESSING_PREFERENCE": ""}
    with task_settings_scope(task_settings_snapshot(settings, settings)):
        plan = seat_vectors(slots.commit_triad_delivery())
    assert plan["processing_preferences"][0] == ""  # a bare Fast never identified the payer
    filtered = drop_api_rows(plan)
    assert filtered["slot_ids"] == ["native", "native-empty"]
    sent = dispatch(filtered)
    assert sent["native"][0].processing_preference == "economy"
    assert sent["native-empty"][0].processing_preference == ""


def test_restored_main_review_needs_the_original_ultrafast_profile(dispatch, tmp_path):
    from ouroboros.model_wait import task_model_wait_scope
    from ouroboros.review_records import apply_review_model_override

    model = "claudexor::codex=exact-model"
    settings = {"OUROBOROS_SUBAGENTS": pool_roster(), "OUROBOROS_MODEL": model,
                "OUROBOROS_MODEL_ACCOUNTS": '{"main":"original"}',
                "OUROBOROS_MODEL_PROCESSING_PREFERENCES": '{"main":"ultrafast"}'}
    away = {"model": model, "model_account_override": "", "use_local": False}
    with task_model_wait_scope(task={"id": "wave"}, drive_root=tmp_path, event_queue=None, worker_slot_held=False) as owner:
        owner.restore_continuation({"overrides": {"reviewer:main": away}}, started_at=None)
        with task_settings_scope(task_settings_snapshot(settings, settings)):
            row = apply_review_model_override(slots.main_review_row(), owner.overrides)
            plan = seat_vectors(slots.commit_triad_delivery())
    seat, kwargs = dispatch(plan)["main"]
    assert row.processing_preference == seat.processing_preference == kwargs["processing_preference"] == ""
    for reviewer in (row, seat):
        back = apply_review_model_override(reviewer, {"reviewer:main": {**away, "model_account_override": "original"}})
        assert back.processing_preference == "ultrafast"


def test_restored_switch_carries_only_the_active_tier_through_fit_drop_and_dispatch(dispatch, tmp_path):
    from ouroboros.model_wait import task_model_wait_scope
    from ouroboros.review_records import apply_review_model_override
    from ouroboros.tools.review_admission import packet_seats

    codex = "claudexor::codex=exact-model"
    settings = {"OUROBOROS_SUBAGENTS": pool_roster(
        pool_seat("packet", codex, processing_preference="fast"),
        pool_seat("api", MODEL, delivery="native", processing_preference="economy"),
        pool_seat("reader", codex, delivery="native", processing_preference="fast"))}
    for key in ("packet", "reader"):
        bind_agent_fast(settings, key, {})
    away = {"model": MODEL, "model_account_override": "", "use_local": False}
    with task_model_wait_scope(task={"id": "wave"}, drive_root=tmp_path, event_queue=None, worker_slot_held=False) as owner:
        owner.restore_continuation({"overrides": {"reviewer:packet": away, "reviewer:reader": away}}, started_at=None)
        with task_settings_scope(task_settings_snapshot(settings, settings)):
            plan = seat_vectors(slots.commit_triad_delivery())
    assert plan["processing_preferences"] == ["", "economy", ""]
    [probe], _votes = packet_seats(plan, [0])
    filtered = drop_api_rows(plan)
    assert filtered["processing_preferences"] == ["economy", ""]
    sent = dispatch(filtered)
    assert sent["api"][1]["processing_preference"] == "economy"
    assert sent["reader"][1]["processing_preference"] == ""  # ambient Fast must stay out
    for seat in (probe, sent["reader"][0]):
        assert seat.model == MODEL and seat.processing_preference == ""
        back = apply_review_model_override(seat, {seat.model_role: {**away, "model": codex}})
        assert back.processing_preference == "fast"


def test_prepared_review_keeps_each_api_revision_through_fit_and_drop(dispatch, monkeypatch):
    from ouroboros import route_health
    from ouroboros.model_slots import processing_on_target
    from ouroboros.provider_connections import processing_revision
    from ouroboros.provider_models import CONNECTIONS_KEY, PROVIDER_CREDENTIAL_GROUPS
    from ouroboros.tools.review_admission import packet_seats

    # Both revisions below represent saved connections. The dispatch fixture's launch key
    # would also bind the first choice to this server generation.
    for key in (*PROVIDER_CREDENTIAL_GROUPS["openai"], CONNECTIONS_KEY):
        monkeypatch.delenv(key, raising=False)
    team = "openai@team::other"
    first, second = "api:openai#" + "a" * 32, "api:openai@team#" + "b" * 32
    chosen = {MODEL: first, team: second}
    monkeypatch.setattr(route_health, "live_connection_revision_key", lambda model, **_kw: chosen[model])
    settings = {"OUROBOROS_SUBAGENTS": pool_roster(
        pool_seat("packet", MODEL, processing_preference="fast", minted_from="factory_default"),
        pool_seat("reader", team, delivery="native", processing_preference="fast"))}
    # A factory copy and an old handwritten Fast both lack a payer until an explicit pick.
    assert [seat.processing_preference for seat in slots.review_pool_rows(settings)] == ["", ""]
    connections = {"before": {}, "after": {"openai": first.split("#")[1], "openai@team": second.split("#")[1]}}
    bind_agent_fast(settings, "packet", connections, confirmed_connection="openai")
    bind_agent_fast(settings, "reader", connections, confirmed_connection="openai@team")
    with task_settings_scope(task_settings_snapshot(settings, settings)):
        plan = seat_vectors(slots.commit_triad_delivery())
    assert [seat.processing_preference for seat in slots.review_pool_rows(settings)] == ["fast", "fast"]
    chosen[MODEL] = "api:openai#" + "c" * 32
    assert [seat.processing_preference for seat in slots.review_pool_rows(settings)] == ["", "fast"]
    chosen[team] = "api:openai@team#" + "d" * 32
    assert [seat.processing_preference for seat in slots.review_pool_rows(settings)] == ["", ""]
    [probe], _votes = packet_seats(plan, [0])
    assert probe.held_processing.revision == processing_revision(first)
    sent = dispatch(plan)
    for seat, old in ((sent["packet"], first), (sent["reader"], second), (dispatch(drop_api_rows(plan))["reader"], second)):
        slot, kwargs = seat
        tier, connection = kwargs["processing_preference"], kwargs["processing_connection"]
        assert processing_on_target({"dispatch_account": old}, tier, connection) == "fast"
        assert processing_on_target({"dispatch_account": chosen[slot.model]}, tier, connection) == ""


def test_filtered_session_rights_stay_with_their_original_seats():
    settings = {"OUROBOROS_SUBAGENTS": pool_roster(
        pool_seat("packet", MODEL, processing_preference="fast"),
        pool_seat("write", "codex", kind="agent_session", access="workspace_write",
                  processing_preference="economy"),
        pool_seat("native", MODEL, delivery="native"),
        pool_seat("packet-tail", MODEL),
        pool_seat("full", "claude", kind="agent_session", access="full",
                  processing_preference="standard")), "OUROBOROS_PROCESSING_PREFERENCE": ""}
    with task_settings_scope(task_settings_snapshot(settings, settings)):
        plan = seat_vectors(slots.commit_triad_delivery())
    filtered = drop_api_rows(plan)
    assert filtered["slot_ids"] == ["write", "native", "full"]
    assert filtered["session_accesses"] == ["workspace_write", "", "full"]
    assert filtered["processing_preferences"] == ["economy", "", "standard"]
    assert filtered["row_processing"] == [{"processing_preference": "economy"}, None,
                                          {"processing_preference": "standard"}]
    assert plan["session_accesses"] == ["", "workspace_write", "", "", "full"]
