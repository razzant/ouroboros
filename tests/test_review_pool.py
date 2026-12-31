"""The review pool (PR-3, contract §1.1–1.3, §2 F4/F5/F8): the catalog's marked rows ARE the panel.

`OUROBOROS_REVIEWER_SLOTS` lanes are gone as a review surface: every surface — the
commit gate, plan review, skill review, the result review, the author's own wave —
reads ONE builder (``review_pool_slots``) over the enabled catalog rows the owner
marked ``review_eligible``. A row rides its own identity (``slot_id`` is its
stored ``subagent_id``), its own delivery (an api row's ``delivery`` field, a
session always retrieves — F8: never inferred from an actor id) and its own
effort (row, then a compound slug, then the pool default). A malformed catalog
is a typed refusal on every reader; a catalog with no marked row is an EMPTY
pool, a configured fact every surface reviews on the Main model alone — never a
shipped default panel (F4/F5).
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from ouroboros import reviewer_slot_config as rsc
from ouroboros.configured_subagents import (
    MAX_CONFIGURED_SUBAGENTS,
    SUBAGENTS_SETTING,
    parse_configured_subagents,
    roster_handles,
)
from ouroboros.review_execution import ReviewRouteKind
from tests.test_defaults_provenance import _task_start, _write
from tests.test_defaults_provenance import install as provenance_install

install = provenance_install


def _row(subagent_id: str, target: str, *, kind: str = "api_model", effort: str = "", marked: bool = True,
         **extra) -> dict:
    row = {"subagent_id": subagent_id, "recommended_use": "Reviews diffs.",
           "route": {"kind": kind, "target_id": target}, **extra}
    if effort:
        row["effort"] = effort
    if marked:
        row["review_eligible"] = True
    return row


def _roster(*rows: dict, enabled: bool = True) -> str:
    return json.dumps({"enabled": enabled, "items": list(rows)})


_SESSION = {"kind": "agent_session", "target_id": "codex=gpt-5.6-sol", "credential_profile_id": "profile-1"}

_MIXED = _roster(
    _row("api-critic", "openai/gpt-5.6-terra", effort="medium"),
    _row("packet-critic", "openai/gpt-5.6-sol", delivery="packet"),
    {"subagent_id": "session-critic", "recommended_use": "Subscription reviewer.", "route": _SESSION,
     "effort": "high", "review_eligible": True},
    _row("helper", "openai/gpt-5.6-luna", marked=False),
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in (SUBAGENTS_SETTING, "OUROBOROS_REVIEWER_SLOTS", "OUROBOROS_REVIEW_MODELS",
                "OUROBOROS_SCOPE_REVIEW_MODELS", "OUROBOROS_SCOPE_REVIEW_MODEL", "OUROBOROS_EFFORT_REVIEW"):
        monkeypatch.delenv(key, raising=False)
    return monkeypatch


def _handles() -> dict[str, str]:
    import os

    return roster_handles(parse_configured_subagents(os.environ[SUBAGENTS_SETTING]), dict(os.environ))


# --- membership -------------------------------------------------------------------------


def test_the_pool_is_the_marked_enabled_rows_in_catalog_order_regardless_of_the_catalog_switch(clean_env):
    clean_env.setenv(SUBAGENTS_SETTING, _roster(
        _row("b", "m/b"), _row("a", "m/a", marked=False), _row("c", "m/c"),
        _row("off", "m/off", enabled=False),
        enabled=False,  # delegation switched off does not switch review off (F6)
    ))
    rows = rsc.review_pool_rows()
    assert [(row.slot_id, row.subagent_id, row.target_id) for row in rows] == [("b", "b", "m/b"), ("c", "c", "m/c")]
    assert rsc.review_pool_state(_roster(_row("x", "m/x"), enabled=False)) == {"state": "structured", "error": ""}


def test_review_pool_state_is_three_valued():
    assert rsc.review_pool_state(_roster(_row("x", "m/x"))) == {"state": "structured", "error": ""}
    assert rsc.review_pool_state(_roster(_row("x", "m/x", marked=False))) == {"state": "empty", "error": ""}
    assert rsc.review_pool_state("") == {"state": "empty", "error": ""}
    assert rsc.review_pool_state(None) == {"state": "empty", "error": ""}
    broken = rsc.review_pool_state('{"enabled": true, "items": [{"subagent_id": "x"}]}')
    assert broken["state"] == "error" and broken["error"]
    assert rsc.review_pool_state("{nope")["state"] == "error"


def test_the_save_judge_refuses_an_unmarked_catalog_unless_the_owner_allows_an_empty_pool():
    unmarked = _roster(_row("x", "m/x", marked=False))
    assert "no reviewers marked" in rsc.review_pool_save_error(unmarked, allow_empty=False)
    assert rsc.review_pool_save_error(unmarked, allow_empty=True) == ""
    assert rsc.review_pool_save_error(_roster(_row("x", "m/x")), allow_empty=False) == ""
    # An absent catalog or one without rows is not "unmarked": nothing to judge.
    assert rsc.review_pool_save_error("", allow_empty=False) == ""
    assert rsc.review_pool_save_error(_roster(), allow_empty=False) == ""
    assert "not valid JSON" in rsc.review_pool_save_error("{nope", allow_empty=True)


def test_catalog_review_row_names_any_enabled_row_by_handle_or_stored_id(clean_env):
    clean_env.setenv(SUBAGENTS_SETTING, _roster(
        _row("critic", "openai/gpt-5.6-terra", marked=False), _row("gone", "m/gone", enabled=False)))
    handles = _handles()
    by_id, by_handle = rsc.catalog_review_row(None, "critic"), rsc.catalog_review_row(None, handles["critic"])
    assert by_id == by_handle and (by_id.slot_id, by_id.target_id, by_id.native_retrieval) == (
        "critic", "openai/gpt-5.6-terra", True)  # unmarked rows are the author's to name
    with pytest.raises(ValueError, match="switched off"):
        rsc.catalog_review_row(None, "gone")
    with pytest.raises(ValueError, match="unknown_subagent_id"):
        rsc.catalog_review_row(None, "ghost")
    clean_env.delenv(SUBAGENTS_SETTING)
    with pytest.raises(ValueError, match="not configured"):
        rsc.catalog_review_row({}, "critic")  # an explicit absent catalog, not the document's factory proposal
    assert [seat.slot_id for seat in rsc.review_pool_slots(snapshot={})] == ["main"]


def test_a_marked_session_row_without_a_concrete_harness_is_a_typed_refusal(clean_env):
    """The catalog parser refuses a session target that names no harness; the
    pool readers surface that typed error instead of a shared-route guess."""
    clean_env.setenv(SUBAGENTS_SETTING, _roster(
        {"subagent_id": "vague", "recommended_use": "r", "review_eligible": True,
         "route": {"kind": "agent_session", "target_id": "=gpt-5.6-sol"}}))
    with pytest.raises(ValueError, match=f"{SUBAGENTS_SETTING}: items\\[0\\] session harness"):
        rsc.review_pool_slots()
    assert rsc.review_pool_state(_roster(_row("v", "=x", kind="agent_session")))["state"] == "error"


# --- slots: identity, delivery, pin -------------------------------------------------------


def test_review_pool_slots_carry_identity_delivery_and_pin(clean_env):
    clean_env.setenv(SUBAGENTS_SETTING, _MIXED)
    api, packet, session = rsc.review_pool_slots(role_hint="task acceptance")

    assert [s.slot_id for s in (api, packet, session)] == ["api-critic", "packet-critic", "session-critic"]
    assert all(s.subagent_id == s.slot_id for s in (api, packet, session)), "slot_id IS the stored id"
    assert all(s.role_hint == "task acceptance" for s in (api, packet, session))
    assert (api.route, api.native_retrieval, api.retrieves, api.model) == (
        ReviewRouteKind.API_CHAT, True, True, "openai/gpt-5.6-terra")
    assert (packet.route, packet.native_retrieval, packet.retrieves) == (ReviewRouteKind.API_CHAT, False, False)
    assert (session.route, session.retrieves, session.native_retrieval) == (ReviewRouteKind.AGENT_SESSION, True, False)
    assert (session.session_target, session.session_profile, session.model) == (
        "codex=gpt-5.6-sol", "profile-1", "codex=gpt-5.6-sol")
    assert "helper" not in {s.slot_id for s in (api, packet, session)}


def test_a_malformed_catalog_raises_on_every_pool_reader_never_a_default_panel(clean_env):
    clean_env.setenv(SUBAGENTS_SETTING, "{broken")
    clean_env.setenv("OUROBOROS_REVIEW_MODELS", "m/one,m/two")  # the env plane is not a panel
    for reader in (rsc.review_pool_slots, rsc.triad_delivery_slots, rsc.commit_triad_delivery, rsc.review_pool_rows):
        with pytest.raises(ValueError, match="not valid JSON"):
            reader()
    assert "not valid JSON" in rsc.reviewer_slot_config_error()
    clean_env.setenv(SUBAGENTS_SETTING, _roster(_row("x", "m/x", marked=False)))
    # Empty is not an error: it reviews on the Main seat alone.
    assert [s.slot_id for s in rsc.review_pool_slots()] == ["main"] and rsc.reviewer_slot_config_error() == ""


# --- an empty pool: the Main model reviews alone (owner decision B) ------------------------


@pytest.mark.parametrize("catalog", ["unmarked", "switched_off", "no_rows"])
def test_an_empty_valid_pool_is_one_main_seat_that_reads_and_answers_both_parts(install, clean_env, catalog):
    """No enabled marked row (rows unmarked, the marked row switched off, an explicitly
    empty list) is ONE seat on every pool reader: ``main``, the direct Main row on Main's own
    model, a native reading seat asked both parts and carrying the caller's slot properties.
    The catalog's own facts stay: ``review_pool_state`` is ``empty``, ``review_pool_rows`` is
    empty, and nothing is an error."""
    from ouroboros.review_ledger import PARTS, seat_parts
    from ouroboros.tools.review_admission import seat_vectors

    clean_env.setenv("OUROBOROS_MODEL", "openai/gpt-5.6-sol")
    raw = {"unmarked": _roster(_row("helper", "m/helper", marked=False)),
           "switched_off": _roster(_row("off", "m/off", enabled=False)),
           "no_rows": _roster()}[catalog]
    _write(install, {SUBAGENTS_SETTING: raw, "OUROBOROS_MODEL": "openai/gpt-5.6-sol"})

    [seat] = rsc.review_pool_slots(role_hint="plan reviewer", timeout_sec=7)
    assert (seat.slot_id, seat.subagent_id, seat.model) == ("main", "", "openai/gpt-5.6-sol")
    assert (seat.route, seat.native_retrieval, seat.retrieves) == (ReviewRouteKind.API_CHAT, True, True)
    assert (seat.role_hint, seat.timeout_sec) == ("plan reviewer", 7)
    assert seat.effort == rsc.row_effort(rsc.main_review_row()) and seat_parts(seat) == PARTS
    plan = seat_vectors(rsc.commit_triad_delivery())  # the commit gate's and skill review's reader
    assert (plan["models"], plan["slot_ids"], plan["retrieves"], plan["parts"]) == (
        ["openai/gpt-5.6-sol"], ["main"], [True], [PARTS])
    assert rsc.review_pool_state(raw) == {"state": "empty", "error": ""}
    assert rsc.review_pool_rows() == [] and rsc.reviewer_slot_config_error() == ""


def provider_call(monkeypatch, kwargs: dict) -> tuple:
    """A review seat's call as the stock client hands it to its transport (``model_waitable``
    has captured processing by then): model, role, account, processing, local route."""
    from ouroboros.llm import LLMClient

    seen = {}

    def remote(_client, target, *_args, **_kwargs):
        seen.update(processing=target.get("processing_preference"), local=False)
        return {"role": "assistant", "content": "ok"}, {}

    def local(_client, *_args, **local_kwargs):
        seen.update(processing=local_kwargs.get("processing_preference"), local=True)
        return {"role": "assistant", "content": "ok"}, {}

    monkeypatch.setattr(LLMClient, "_chat_remote", remote)
    monkeypatch.setattr(LLMClient, "_chat_local", local)
    LLMClient().chat(**kwargs)
    return (kwargs["model"], kwargs["model_role"], kwargs["model_account_override"], seen["processing"], seen["local"])


def _sent(monkeypatch, seat) -> tuple:
    from ouroboros.review_execution import ReviewAssignment
    from ouroboros.review_native_episode import NativeToolRoundReviewExecutor
    from ouroboros.review_substrate import ReviewRequest

    executor = NativeToolRoundReviewExecutor(ReviewAssignment(ReviewRequest(surface="plan", goal="g"), seat))
    return provider_call(monkeypatch, executor._chat_kwargs([], [], 8))


@pytest.mark.parametrize(("catalog", "local"), [
    pytest.param(_roster(_row("helper", "m/helper", marked=False)), False, id='unmarked-remote'),
    pytest.param(_roster(), True, id='no_rows-local'),
])
def test_an_empty_pools_main_seat_sends_mains_binding_from_the_settings_the_pool_reads(install, clean_env,
                                                                                         catalog, local):
    """The Main seat is Main's whole binding — model, local flag, account pin, processing — in the settings the
    pool is read from: the task's own (implicit) or the snapshot a caller hands in, never the process's Main
    beside it; the provider call carries all of it. Outside any task the route keys read the saved document
    too (``route_choice``): an environment Main beside a saved one is never the seat."""
    from ouroboros.settings_integrity import task_settings_scope
    from tests._task_settings_helpers import save_role_choices

    _write(install, {"OPENAI_API_KEY": "sk-present-key", SUBAGENTS_SETTING: catalog,
                     "OUROBOROS_MODEL": "openai::gpt-5.6-sol", "USE_LOCAL_MAIN": local,
                     "OUROBOROS_MODEL_ACCOUNTS": {"main": "pin-7"},
                     "OUROBOROS_PROCESSING_PREFERENCE": "economy",
                     "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {"main": "fast", "light": "standard"}})
    choices = {"main": ("openai::gpt-5.6-sol", local)}
    save_role_choices(choices)
    snapshot = _task_start()
    with clean_env.context() as patch:
        for key, value in {"OUROBOROS_MODEL": "openai::ambient-main", "USE_LOCAL_MAIN": str(not local),
                           "OUROBOROS_MODEL_ACCOUNTS": "{}", "OUROBOROS_PROCESSING_PREFERENCE": "standard",
                           "OUROBOROS_MODEL_PROCESSING_PREFERENCES": "{}"}.items():
            patch.setenv(key, value)
        with task_settings_scope(snapshot):
            [implicit] = rsc.review_pool_slots()
        [explicit] = rsc.review_pool_slots(dict(snapshot.settings))
        expected = ("openai::gpt-5.6-sol", "reviewer:main", "pin-7", "fast", local)
        assert _sent(patch, implicit) == expected
        assert _sent(patch, explicit) == expected
        [ambient] = rsc.review_pool_slots()
        assert _sent(patch, ambient) == expected  # the saved slots, not the environment's copies beside them
        if not local:
            # A new Fast choice for the replacement key cannot authorize the already prepared seat.
            save_role_choices(choices, OPENAI_API_KEY="sk-replacement-key")
            assert _sent(patch, explicit)[3] == ""
            [fresh] = rsc.review_pool_slots()
            assert _sent(patch, fresh) == expected


def test_catalog_reviewer_cannot_take_a_retired_fast_without_a_payer():
    settings = {SUBAGENTS_SETTING: _roster(_row("critic", "openai::reader")),
                "OUROBOROS_PROCESSING_PREFERENCE": "fast"}
    [seat] = rsc.review_pool_slots(settings)
    assert seat.processing_preference == ""
    [main] = rsc.review_pool_slots({**settings, SUBAGENTS_SETTING: _roster(), "OUROBOROS_MODEL": "openai::reader"})
    assert main.processing_preference == ""


def test_captured_empty_processing_and_unspecified_processing_have_distinct_recovery_identities():
    """The executors send different preferences; recovery must not reuse the other seat's result."""
    from dataclasses import replace
    from ouroboros.review_custody import _attempt_key
    from ouroboros.review_dispatch import review_reconciliation_identity
    from ouroboros.review_substrate import ReviewRequest, ReviewSlot

    request = ReviewRequest(surface="plan", goal="binding", retry_key="same")
    bare = ReviewSlot(slot_id="main", model="openai::gpt-5.6-sol")
    captured = replace(bare, processing_preference="")
    assert _attempt_key(request, bare) != _attempt_key(request, captured)
    identities = [review_reconciliation_identity(request, [seat], root_task_id="root")
                  for seat in (bare, captured)]
    assert identities[0]["roster_hash"] != identities[1]["roster_hash"]
    assert _attempt_key(request, bare) == _attempt_key(request, replace(bare, processing_preference=None))


def test_a_seat_captured_without_processing_never_takes_the_senders_but_an_unspecified_slot_does(install, clean_env):
    """An explicit snapshot whose Main and global processing are both empty captures that empty: the
    native and packet calls send no preference even where the sending process says Fast/Economy. A slot
    built with no processing at all is unspecified and still inherits the sender's at the send."""
    from ouroboros.review_execution import ApiChatReviewExecutor, ReviewAssignment
    from ouroboros.review_substrate import ReviewRequest, ReviewSlot

    _write(install, {"OPENAI_API_KEY": "sk-present-key", SUBAGENTS_SETTING: _roster(),
                     "OUROBOROS_MODEL": "openai::gpt-5.6-sol"})
    snapshot = dict(_task_start().settings)
    with clean_env.context() as patch:
        patch.setenv("OUROBOROS_PROCESSING_PREFERENCE", "economy")
        patch.setenv("OUROBOROS_MODEL_PROCESSING_PREFERENCES", '{"main": "fast"}')
        [seat] = rsc.review_pool_slots(snapshot)
        packet = ApiChatReviewExecutor(ReviewAssignment(ReviewRequest(surface="plan", goal="g"), seat))._kwargs()
        assert _sent(patch, seat)[3] == provider_call(patch, dict(packet))[3] == ""
        bare = ReviewSlot(slot_id="manual", model="openai::gpt-5.6-sol")
        assert _sent(patch, bare)[1:4] == ("reviewer:manual", "", "economy")


def test_a_marked_pool_a_composed_wave_and_a_malformed_catalog_never_take_the_main_seat(clean_env):
    """The other directions: one enabled marked row is the whole pool (Main does not join
    it); a composed wave's seats replace the pool exactly, an empty one included; a malformed
    catalog still refuses on every reader instead of falling back to Main."""
    from ouroboros.review_substrate import ReviewSlot

    clean_env.setenv("OUROBOROS_MODEL", "openai/gpt-5.6-sol")
    clean_env.setenv(SUBAGENTS_SETTING, _roster(_row("critic", "openai/gpt-5.6-terra"),
                                                _row("helper", "m/helper", marked=False)))
    assert [s.slot_id for s in rsc.review_pool_slots()] == ["critic"]
    assert rsc.commit_triad_delivery()["slot_ids"] == ["critic"]

    clean_env.setenv(SUBAGENTS_SETTING, _roster(_row("helper", "m/helper", marked=False)))
    named = ReviewSlot(slot_id="named-by-author", model="m/extra", route=ReviewRouteKind.API_CHAT,
                       native_retrieval_override=True)
    with rsc.composed_review_pool((rsc.PoolSeat(named, ("change", "coupling")),)):
        assert [s.slot_id for s in rsc.review_pool_slots()] == ["named-by-author"]
    with rsc.composed_review_pool(()):
        assert rsc.review_pool_slots() == []

    clean_env.setenv(SUBAGENTS_SETTING, "{broken")
    for reader in (rsc.review_pool_slots, rsc.commit_triad_delivery):
        with pytest.raises(ValueError, match="not valid JSON"):
            reader()


def test_the_surfaces_read_the_main_seat_from_the_one_builder(clean_env):
    """Plan review and the author's ``review_change`` wave read that same one seat: the wave
    seats it as the frozen whole pool (both parts, counted). An adviser-only request
    names no counted seat: refused outside Cyber Pro, never widened; Cyber Pro hears the adviser
    alone, Main unseated (no self-review). The
    ``/review`` row and the empty pool's seat are one function, re-exported where it lived."""
    from ouroboros import deep_self_review
    from ouroboros.tools import plan_review_runtime
    from ouroboros.tools.review_change import ReviewChangeArgumentError, compose_panel, parse_request

    clean_env.setenv("OUROBOROS_MODEL", "openai/gpt-5.6-sol")
    clean_env.setenv(SUBAGENTS_SETTING, _roster(_row("scout", "openai/scout-model", marked=False)))
    [plan_seat] = plan_review_runtime.plan_review_slots()
    assert (plan_seat.slot_id, plan_seat.max_tokens) == ("main", plan_review_runtime.PLAN_REVIEW_MAX_TOKENS)
    for strictness in ("advisory", "cyber_pro"):
        panel = compose_panel(parse_request({"root": "system_repo", "subject": "index"}),
                              body=True, strictness=strictness)
        assert [(slot.slot_id, parts, extra) for slot, parts, extra in panel.seats] == [("main", ("change", "coupling"), False)]
        assert panel.override is True and panel.facts["composition"] == "full_pool"
        assert panel.facts["pool_empty"] is True and panel.facts["main_self_review"] is True
        request = parse_request({"root": "system_repo", "subject": "index", "reviewers": ["scout"]})
        if strictness == "cyber_pro":
            alone = compose_panel(request, body=True, strictness=strictness)
            assert (alone.facts["assigned"], alone.additional) == ([], ("scout",))
            assert (alone.facts["pool_empty"], alone.facts["main_self_review"]) == (True, False)
        else:
            with pytest.raises(ReviewChangeArgumentError, match="name main"):
                compose_panel(request, body=True, strictness=strictness)
        named = compose_panel(parse_request({"root": "system_repo", "subject": "index", "reviewers": ["main", "scout"]}),
                              body=True, strictness=strictness)
        assert named.facts["assigned"] == ["main"] and named.additional == ("scout",)
    assert deep_self_review.main_review_row is rsc.main_review_row


def test_triad_delivery_slots_is_the_pool_under_its_historical_name(clean_env):
    clean_env.setenv(SUBAGENTS_SETTING, _MIXED)
    pool = rsc.review_pool_slots(role_hint="plan reviewer", timeout_sec=7)
    alias = rsc.triad_delivery_slots(role_hint="plan reviewer", timeout_sec=7)
    assert alias == pool and [s.timeout_sec for s in alias] == [7, 7, 7]


def test_commit_triad_delivery_projects_aligned_vectors_from_the_pool(clean_env):
    clean_env.setenv(SUBAGENTS_SETTING, _MIXED)
    plan = rsc.commit_triad_delivery()

    assert plan["slot_ids"] == plan["subagent_ids"] == ["api-critic", "packet-critic", "session-critic"]
    assert plan["models"] == ["openai/gpt-5.6-terra", "openai/gpt-5.6-sol", "codex=gpt-5.6-sol"]
    assert plan["routes"] == [ReviewRouteKind.API_CHAT, ReviewRouteKind.API_CHAT, ReviewRouteKind.AGENT_SESSION]
    assert plan["efforts"] == ["medium", "high", "high"]
    assert plan["session_targets"] == ["", "", "codex=gpt-5.6-sol"]
    assert plan["session_profiles"] == ["", "", "profile-1"]
    assert plan["retrieves"] == [True, False, True] and plan["use_local"] == [False, False, False]
    # The pool is always a configured panel: the pre-structured all-packet identity never applies.
    assert plan["legacy_skill_fingerprint"] is False
    assert [rsc.row_plan_retrieves(plan, i) for i in range(3)] == [True, False, True]
    # A plan without the vector is the route's own class, with no native retrieval (F8).
    legacy = {k: v for k, v in plan.items() if k != "retrieves"}
    assert [rsc.row_plan_retrieves(legacy, i) for i in range(4)] == [False, False, True, False]


def test_the_shared_contract_fingerprint_names_native_delivery_only_where_a_row_reads(clean_env):
    """One contract identity for every wave (commit, change, result, skill): a row's delivery is part of it."""
    from ouroboros.tools.commit_gate import commit_review_contract_fingerprint

    def fingerprint(roster):
        clean_env.setenv(SUBAGENTS_SETTING, roster)
        return commit_review_contract_fingerprint()

    bare = fingerprint(_roster(_row("t", "m/one")))  # the catalog default is native
    native = fingerprint(_roster(_row("t", "m/one", delivery="native")))
    packet = fingerprint(_roster(_row("t", "m/one", delivery="packet")))
    assert bare == native != packet


# --- effort -------------------------------------------------------------------------------


def test_pool_effort_is_the_model_name_then_the_pin_then_the_top_of_the_range(clean_env):
    clean_env.setenv("OUROBOROS_EFFORT_REVIEW", "low")  # the lane-era surface setting; not the pool's
    clean_env.setenv("OUROBOROS_EFFORT_MAX", "xhigh")  # the range's top is the Auto reviewer's level
    clean_env.setenv(SUBAGENTS_SETTING, _roster(
        _row("pinned", "m/one", effort="medium"),
        _row("cursor-row", "cursor=cursor-grok-4.6-max-fast", kind="agent_session"),
        _row("bare", "m/two"),
        _row("plain-session", "codex=gpt-5.6-sol", kind="agent_session"),
        _row("named-api", "claudexor::agy=gemini-3.1-pro-low"),
    ))
    assert rsc.commit_triad_delivery()["efforts"] == ["medium", "max", "xhigh", "xhigh", "low"]
    assert [s.declared_effort for s in rsc.review_pool_slots()] == ["", "", "", "", ""]
    clean_env.setenv("OUROBOROS_EFFORT_MAX", "medium")
    assert rsc.commit_triad_delivery()["efforts"] == ["medium", "max", "medium", "medium", "low"]


def test_a_declared_plan_effort_decides_auto_rows_clamped_and_leaves_pins_and_names(clean_env, monkeypatch):
    """The envelope's reviewer_effort is an ORDER for this plan alone: it decides the Auto
    rows, clamped into the owner's range; a pinned row keeps its pin outside Cyber Pro and
    a model-named row always keeps its level. In Cyber Pro the order beats the pin, not the
    name, unclamped. The commit gate, acceptance and skill-review identities are
    byte-identical around it."""
    from ouroboros import config
    from ouroboros.tools import plan_review_runtime
    from ouroboros.tools.commit_gate import commit_review_contract_fingerprint

    clean_env.setenv("OUROBOROS_EFFORT_MAX", "high")
    clean_env.setenv(SUBAGENTS_SETTING, _roster(
        _row("cursor-row", "cursor=cursor-grok-4.6-xhigh-fast", kind="agent_session"),
        _row("plain-row", "codex=gpt-5.6-sol", kind="agent_session"),
        _row("pinned-row", "openai/gpt-5.6-sol", effort="low"),
    ))
    before = (rsc.commit_triad_delivery(), commit_review_contract_fingerprint())
    declared = plan_review_runtime.plan_review_slots(default_effort="max")
    assert [s.effort for s in declared] == ["xhigh", "high", "low"]  # Auto row: the order clamped to the top
    assert [s.declared_effort for s in declared] == ["", "max", ""]
    assert [s.effort for s in plan_review_runtime.plan_review_slots(default_effort="none")] == ["xhigh", "low", "low"]
    assert [s.effort for s in plan_review_runtime.plan_review_slots()] == ["xhigh", "high", "low"]
    assert [s.slot_id for s in declared] == ["cursor-row", "plain-row", "pinned-row"]
    after = (rsc.commit_triad_delivery(), commit_review_contract_fingerprint())
    assert before == after and before[0]["efforts"] == ["xhigh", "high", "low"]
    monkeypatch.setattr(config, "_BOOT_RUNTIME_MODE", "cyber_pro")
    cyber = plan_review_runtime.plan_review_slots(default_effort="max")
    assert [s.effort for s in cyber] == ["xhigh", "max", "max"] and [s.declared_effort for s in cyber] == ["", "max", "max"]


def test_compound_effort_stabilizes_replay_identity_against_global_drift(clean_env):
    from ouroboros.tools.commit_gate import commit_review_contract_fingerprint

    def fingerprint():
        return rsc.commit_triad_delivery()["efforts"], commit_review_contract_fingerprint()

    clean_env.setenv(SUBAGENTS_SETTING, _roster(_row("c", "cursor=cursor-grok-4.6-xhigh", kind="agent_session")))
    clean_env.setenv("OUROBOROS_EFFORT_REVIEW", "low")
    first = fingerprint()
    clean_env.setenv("OUROBOROS_EFFORT_REVIEW", "high")
    assert fingerprint() == first and first[0] == ["xhigh"]
    clean_env.setenv(SUBAGENTS_SETTING, _roster(_row("c", "cursor=cursor-grok-4.6-max", kind="agent_session")))
    changed = fingerprint()
    assert changed[0] == ["max"] and changed[1] != first[1]


# --- the surfaces -------------------------------------------------------------------------


def test_plan_review_rows_are_the_pool_rows_and_duplicate_models_stay_distinct(tmp_path, clean_env):
    """Two marked rows on the SAME model keep their own ids all the way into the
    raw rows the engine records (identity is CARRIED, never re-derived)."""
    from ouroboros import review_substrate
    from ouroboros.tools import plan_review_runtime

    ran_as: list = []
    findings = [{"item": "x", "verdict": "PASS", "severity": "advisory", "reason": "checked"}]

    def run(request, *, slots, drive_root, llm, usage_ctx=None, reserved_operations=None):
        assert reserved_operations == {"dup-b": "dup-b-operation"}
        ran_as.extend(slot.slot_id for slot in slots)
        return SimpleNamespace(actors=[{
            "slot_id": slot.slot_id, "model": slot.model, "status": "ok", "raw_text": json.dumps(findings),
            "usage": {}, "prompt_ref": {}, "response_ref": {},
        } for slot in slots])

    clean_env.setattr(review_substrate, "run_review_request", run)
    clean_env.setattr(plan_review_runtime, "LLMClient", lambda *a, **k: object())
    clean_env.setenv(SUBAGENTS_SETTING, _roster(_row("dup-a", "m/dup", delivery="packet"),
                                                _row("dup-b", "m/dup", delivery="packet")))
    ctx = SimpleNamespace(repo_dir=tmp_path, drive_root=tmp_path, task_id="pool-identity",
                          pending_events=[], drive_logs=lambda: tmp_path)
    slots = plan_review_runtime.plan_review_slots()
    assert [s.slot_id for s in slots] == ["dup-a", "dup-b"]
    raw = asyncio.run(plan_review_runtime.run_plan_review_slots(
        ctx, slots, system_prompt="system prompt", user_content="user content",
        reserved_operations={"dup-b": "dup-b-operation"}))
    assert ran_as == ["dup-a", "dup-b"], ran_as
    assert [r.get("model") for r in raw] == ["m/dup", "m/dup"]
    assert [r.get("slot_id") for r in raw] == ["dup-a", "dup-b"]
    assert {r.get("route") for r in raw} == {"api_chat"}
    assert {r.get("host_file_read_attestation") for r in raw} == {"host_assembled_packet"}


def test_execution_records_are_keyed_by_the_catalog_id(clean_env, tmp_path):
    clean_env.setattr(rsc, "_last_execution_path", lambda: tmp_path / "last.json")
    clean_env.setenv(SUBAGENTS_SETTING, _MIXED)
    slots = {slot.slot_id: slot for slot in rsc.review_pool_slots()}
    actors = [SimpleNamespace(slot_id=sid, status="ok", usage={}) for sid in slots]
    rsc.record_reviewer_slot_executions("multi_model_review", actors, slots)
    last = rsc.reviewer_slot_last_executions()
    assert set(last) == {"api-critic", "packet-critic", "session-critic"}
    assert last["session-critic"]["requested"]["session_target"] == "codex=gpt-5.6-sol"
    assert last["session-critic"]["requested"]["profile_id"] == "profile-1"


# --- the composed wave ---------------------------------------------------------------------


def test_a_composed_wave_replaces_the_pool_for_its_readers_only(clean_env):
    from ouroboros.review_substrate import ReviewSlot

    clean_env.setenv(SUBAGENTS_SETTING, _MIXED)
    extra = ReviewSlot(slot_id="named-by-author", model="m/extra", effort="low", route=ReviewRouteKind.API_CHAT,
                       native_retrieval_override=False)
    configured = rsc.review_pool_slots()
    seats = (rsc.PoolSeat(configured[2], ("change", "coupling")), rsc.PoolSeat(extra, ("change",), additional=True))

    assert rsc.composed_pool_seats() is None
    with rsc.composed_review_pool(seats):
        assert rsc.composed_pool_seats() == seats
        assert [s.slot_id for s in rsc.review_pool_slots()] == ["session-critic", "named-by-author"]
        assert [s.role_hint for s in rsc.review_pool_slots(role_hint="author wave")] == ["author wave"] * 2
        assert rsc.commit_triad_delivery()["slot_ids"] == ["session-critic", "named-by-author"]
        assert rsc.commit_triad_delivery()["retrieves"] == [True, False]
    assert rsc.composed_pool_seats() is None
    assert [s.slot_id for s in rsc.review_pool_slots()] == ["api-critic", "packet-critic", "session-critic"]


def test_w1_the_gate_vectors_carry_a_composed_seats_own_parts_and_the_added_bit(clean_env):
    """A ``coupling_only`` seat the author added is asked Part 2 alone and is heard, not
    counted: ``commit_triad_delivery`` projects the composed seats' ``parts`` and
    ``additional`` on the same index as every other vector, so ``seat_vectors`` keeps them
    instead of re-deriving both parts from the seat's delivery."""
    from ouroboros.tools.review_admission import seat_vectors

    clean_env.setenv(SUBAGENTS_SETTING, _MIXED)
    configured = rsc.review_pool_slots()
    seats = (rsc.PoolSeat(configured[1], ("change",)), rsc.PoolSeat(configured[2], ("change", "coupling")),
             rsc.PoolSeat(configured[0], ("coupling",), additional=True))
    with rsc.composed_review_pool(seats):
        plan = seat_vectors(rsc.commit_triad_delivery())
    assert plan["slot_ids"] == ["packet-critic", "session-critic", "api-critic"]
    assert plan["retrieves"] == [False, True, True], "the retrieving critic would be asked both parts by delivery"
    assert plan["parts"] == [("change",), ("change", "coupling"), ("coupling",)]
    assert plan["additional"] == [False, False, True]
    # Outside a composed wave the vectors are the configured pool's: parts by delivery, no added seat.
    pool_plan = seat_vectors(rsc.commit_triad_delivery())
    assert pool_plan["parts"] == [("change", "coupling"), ("change",), ("change", "coupling")]
    assert pool_plan["additional"] == [False, False, False]


# --- ceilings pinned to their owners ------------------------------------------------------------


def test_the_commit_review_ceiling_is_the_catalog_ceiling():
    from ouroboros.tools.review import MAX_MODELS
    from ouroboros.tools.review_multi_model import CONCURRENCY_LIMIT
    from ouroboros.tools.review_multi_model import MAX_MODELS as POOL_MAX

    assert MAX_MODELS == POOL_MAX == MAX_CONFIGURED_SUBAGENTS == 50
    assert CONCURRENCY_LIMIT == 5, "how many seats run at once is its own limit"


def test_a_wave_seats_a_whole_fifty_row_pool_and_refuses_a_fifty_first_seat(clean_env):
    """A full catalog of marked rows is one wave in catalog order: two rows of one model stay two seats, and the
    vectors stay aligned to the last seat (a 64-character id, a session route). The 51st seat is reachable only
    beside an empty pool (Main plus every row named as an adviser); it is refused before anything is sent."""
    clean_env.setenv("OUROBOROS_MODEL", "openai/gpt-5.6-sol")
    last = {"subagent_id": "z" * 64, "recommended_use": "Последний.", "effort": "high", "review_eligible": True,
            "route": dict(_SESSION, target_id="codex=gpt-last")}
    rows = [_row(f"r{i}", "openai/shared" if i < 2 else f"openai/m-{i}") for i in range(MAX_CONFIGURED_SUBAGENTS - 1)]
    clean_env.setenv(SUBAGENTS_SETTING, _roster(*rows, last))
    panel = rsc.compose_review_panel(surface="change")
    assert [seat.slot.slot_id for seat in panel.seats] == [row["subagent_id"] for row in (*rows, last)]
    assert panel.facts["seats"] == MAX_CONFIGURED_SUBAGENTS and panel.additional == ()
    with rsc.composed_review_pool(panel.seats):
        plan = rsc.commit_triad_delivery()
    assert {len(vector) for vector in plan.values() if isinstance(vector, list)} == {MAX_CONFIGURED_SUBAGENTS}
    assert plan["models"][:2] == ["openai/shared"] * 2 and plan["slot_ids"][-1] == "z" * 64
    assert (plan["routes"][-1], plan["session_targets"][-1]) == (ReviewRouteKind.AGENT_SESSION, "codex=gpt-last")
    clean_env.setenv(SUBAGENTS_SETTING, _roster(*(dict(row, review_eligible=False) for row in (*rows, last))))
    names = ["main", *(row["subagent_id"] for row in (*rows, last))]
    assert len(rsc.compose_review_panel(names[:-1], surface="change").seats) == MAX_CONFIGURED_SUBAGENTS
    with pytest.raises(rsc.PanelCompositionError, match=r"REVIEW_PANEL_TOO_LARGE: a wave seats at most 50 reviewers "
                                                        r"\(this call asks 51\)"):
        rsc.compose_review_panel(names, surface="change")


# --- the wait card's persistent choice names a catalog row -----------------------------


def test_a_persisted_reviewer_choice_changes_that_catalog_rows_route_and_nothing_else():
    """``reviewer:<id>`` on the wait card is the pool seat's own row: its route
    changes (pin included), while the mark, delivery, effort, the other rows and
    the catalog order are exactly as saved — and no review lanes key is authored."""
    from ouroboros.model_slots import apply_model_role_override

    before = {SUBAGENTS_SETTING: _MIXED, "OUROBOROS_MODEL": "openai/gpt-5.6-sol"}
    saved = apply_model_role_override(before, role="reviewer:packet-critic", model="claudexor::codex=gpt-5.6-luna",
                                      credential_profile_id="pin-2", use_local=False)

    assert before[SUBAGENTS_SETTING] == _MIXED, "the input document is never mutated"
    assert "OUROBOROS_REVIEWER_SLOTS" not in saved
    rows = json.loads(saved[SUBAGENTS_SETTING])["items"]
    assert [row["subagent_id"] for row in rows] == ["api-critic", "packet-critic", "session-critic", "helper"]
    changed = rows[1]
    assert changed["route"] == {"kind": "api_model", "target_id": "claudexor::codex=gpt-5.6-luna",
                                "credential_profile_id": "pin-2"}
    assert changed["delivery"] == "packet" and changed["review_eligible"] is True
    from ouroboros.configured_subagents import normalize_configured_subagents

    untouched = json.loads(normalize_configured_subagents(_MIXED)[1])["items"]
    assert [rows[index] for index in (0, 2, 3)] == [untouched[index] for index in (0, 2, 3)]
    seats = rsc.review_pool_slots(saved)
    assert [(seat.slot_id, seat.model, seat.session_profile) for seat in seats][1] == (
        "packet-critic", "claudexor::codex=gpt-5.6-luna", "pin-2")
    replayed = apply_model_role_override(saved, role="reviewer:packet-critic", model="claudexor::codex=gpt-5.6-luna",
                                         credential_profile_id="pin-2", use_local=False)
    assert replayed == saved, "replaying a saved choice changes nothing"


def test_the_review_commands_main_seat_persists_its_wait_card_as_mains_own_role():
    """``/review`` runs on the direct Main row when no reviewer is named (decision 3A,
    ``deep_self_review.main_review_row`` → ``slot_id == "main"``); its wait card
    carries ``reviewer:main``, which is Main's role — no catalog row is invented and
    the pool is untouched."""
    from ouroboros.model_slots import apply_model_role_override

    before = {SUBAGENTS_SETTING: _MIXED, "OUROBOROS_MODEL": "openai/gpt-5.6-sol", "USE_LOCAL_MAIN": False}
    saved = apply_model_role_override(before, role="reviewer:main", model="owner/local-main",
                                      credential_profile_id="", use_local=True)
    assert (saved["OUROBOROS_MODEL"], saved["USE_LOCAL_MAIN"]) == ("owner/local-main", True)
    assert saved[SUBAGENTS_SETTING] == _MIXED and "OUROBOROS_REVIEWER_SLOTS" not in saved
    assert json.loads(saved["OUROBOROS_MODEL_ACCOUNTS"])["main"] == ""
    pinned = apply_model_role_override(saved, role="reviewer:main", model="claudexor::codex=gpt-5.6-luna",
                                       credential_profile_id="pin-7", use_local=False)
    assert (pinned["OUROBOROS_MODEL"], pinned["USE_LOCAL_MAIN"]) == ("claudexor::codex=gpt-5.6-luna", False)
    assert json.loads(pinned["OUROBOROS_MODEL_ACCOUNTS"])["main"] == "pin-7"


def test_a_persisted_reviewer_choice_for_a_row_that_is_gone_is_a_typed_refusal_naming_the_pool():
    from ouroboros.model_slots import apply_model_role_override

    with pytest.raises(ValueError, match=r"no longer exists \(the review pool is: api-critic, packet-critic, session-critic\)"):
        apply_model_role_override({SUBAGENTS_SETTING: _MIXED}, role="reviewer:retired-critic",
                                  model="openai/gpt-5.6-terra", credential_profile_id="", use_local=False)
    with pytest.raises(ValueError, match=r"the review pool is: empty"):
        apply_model_role_override({SUBAGENTS_SETTING: _roster(_row("helper", "openai/gpt-5.6-luna", marked=False))},
                                  role="reviewer:retired-critic", model="openai/gpt-5.6-terra",
                                  credential_profile_id="", use_local=False)


def test_t3_plan_review_auto_rows_run_at_the_range_top_and_the_canon_says_so(clean_env):
    """F6: a bare pool row under a plan with no order runs at the top of the owner's
    effort range — the lane-era ``OUROBOROS_EFFORT_REVIEW`` tunes nothing — and the
    architecture plan-review section plus the builder's own docstring name the range,
    never a hidden pool default."""
    import pathlib

    from ouroboros.reference_books import load_reference_book, read_book_section
    from ouroboros.tools.plan_review_runtime import plan_review_slots

    clean_env.setenv("OUROBOROS_EFFORT_REVIEW", "low")
    clean_env.setenv("OUROBOROS_EFFORT_MAX", "xhigh")
    clean_env.setenv(SUBAGENTS_SETTING, _roster(_row("bare", "m/two"), _row("pinned", "m/one", effort="medium")))
    assert [s.effort for s in plan_review_slots("")] == ["xhigh", "medium"]
    assert [s.effort for s in plan_review_slots("ultra")] == ["xhigh", "medium"]  # clamped; the pin stays
    assert [s.effort for s in plan_review_slots("low")] == ["low", "medium"]

    book = load_reference_book(pathlib.Path(__file__).resolve().parents[1], "architecture")
    section = read_book_section(book, "Plan construction and review").text
    assert "effort range" in section and "REVIEW_POOL_DEFAULT_EFFORT" not in section
    assert "`reviewer_effort`" in section
    assert "range" in plan_review_slots.__doc__ and "REVIEW_POOL_DEFAULT_EFFORT" not in plan_review_slots.__doc__
