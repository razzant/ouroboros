"""The owner's tier act on a live work: a durable decision beside the primary's, applied from the next call.

``POST /api/tasks/{id}/model`` with ``action: processing`` writes ``metadata.processing`` and its own
``owner_processing`` record only; the worker mirrors the stored carrier into its metadata, tells the mind once
and moves nothing of the route. Default is a decision too: stale copies, checkpoints and a Continue keep it.
The card says the chosen tier beside the newest receipt of the work's own calls.
"""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest

from ouroboros import loop, owner_model, owner_wait, route_choice
from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as ROLES
from ouroboros.model_slots import PROCESSING_PREFERENCE_KEY as GLOBAL
from ouroboros.model_slots import task_processing_preference
from ouroboros.task_results import load_task_result, write_task_result
from tests import test_owner_model_custody as _custody
from tests._task_settings_helpers import isolated_runtime, save_owner, save_role_choices  # noqa: F401 -- the shared isolated root
from tests.test_owner_model_custody import A, B, C, act, drain_and_apply, queued, running, turn

_model_host = _custody.host  # the live queue, its worker maps and the model-act endpoint
API_SETTINGS = {"OUROBOROS_MODEL": A, "OPENAI_API_KEY": "fixture-openai-only"}
CODEX = "claudexor::codex=gpt-6.3-astra"
FAST = {"source": "owner", "tier": "fast"}
DEFAULT = {"source": "default"}
ROOM_ECONOMY = {"source": "room", "tier": "economy"}
UNCHANGED = " from its next call; the route and model are unchanged."
FAST_WORDS = "[ROUTE FACTS] This work keeps Fast for "
FLEX_WORDS = "[ROUTE FACTS] My human set this work's processing tier to Flex (economy)" + UNCHANGED
STANDARD_WORDS = "[ROUTE FACTS] My human set this work's processing tier to Standard" + UNCHANGED
DEFAULT_WORDS = "[ROUTE FACTS] My human returned this work's processing tier to the default" + UNCHANGED


@pytest.fixture
def host(_model_host):
    save_owner(API_SETTINGS.copy())
    return _model_host


def _api_fast(model=A, *, tier="fast", source="owner"):
    from ouroboros.provider_connections import live_processing_revision

    revision = live_processing_revision(model)
    assert revision.startswith("api:")
    return {"source": source, "bound_tier": tier, "chosen_on": [model, False], "connection": revision}


def _token(model):
    from ouroboros.room_choices import processing_target

    token = processing_target({"kind": "model", "model": model, "use_local": False}).token
    assert token
    return token


def tier(host, processing, request_id="tier", task_id="work", *, shown=None):
    return act(host, "processing", request_id=request_id, task_id=task_id, processing=processing,
               **({"if_target": _token(shown)} if shown else {}))


def live(host, metadata):
    """A running root admitted with these carriers."""
    task = queued(host, metadata=copy.deepcopy(metadata))
    host[2].PENDING.remove(task)
    host[2].RUNNING["work"] = {"task": task, "attempt": 1, "lead": {"model": A, "use_local": False, "basis": "main"}}
    write_task_result(host[0], "work", "running")
    return task


@pytest.fixture
def mail(monkeypatch):
    from ouroboros import owner_mailbox

    written, real = [], owner_mailbox.write_owner_message

    def record(*args, **kwargs):
        written.append((args, kwargs))
        return real(*args, **kwargs)
    monkeypatch.setattr(owner_mailbox, "write_owner_message", record)
    return written


# --- The act: validation, durability, receipts and wakes ----------------------------------------------------------


def test_a_queued_tier_act_is_durable_at_start_with_an_exact_retry_and_no_wake(host, mail, monkeypatch):
    from supervisor import queue as q

    reasons, persist = [], q.persist_queue_snapshot
    monkeypatch.setattr(q, "persist_queue_snapshot", lambda **kw: reasons.append(kw.get("reason")) or persist(**kw))
    task = queued(host, metadata={"lead": {"source": "main"}, "processing": ROOM_ECONOMY})
    response = tier(host, "fast", request_id="first", shown=A)
    assert response.status_code == 200, response.text
    receipt = {"ok": True, "task_id": "work", "applied": "at_start", "processing": {"choice": "fast", "resolved": "fast", "source": "owner"}}
    assert response.json() == receipt
    stored = load_task_result(host[0], "work")
    assert stored["metadata"]["processing"] == _api_fast() == task["metadata"]["processing"]
    assert stored["metadata"]["lead"] == {"source": "main"} == task["metadata"]["lead"]
    decision = {"action": "processing", "processing": "fast", "if_target": _token(A)}
    assert stored["owner_processing"] == task["owner_processing"] == {
        "request_id": "first", "receipts": {"first": {**receipt, "_conditional": decision}}}
    assert "owner_model" not in stored and "owner_model" not in task
    assert reasons == ["owner_processing"], "the queue snapshot mirrors the act"
    assert not mail, "a queued work reads its tier when it starts"
    saved = copy.deepcopy(task)
    assert tier(host, "economy", request_id="first").json()["reason_code"] == "model_request_conflict"
    assert tier(host, "fast", request_id="first", shown=A).json() == receipt
    assert task == saved and load_task_result(host[0], "work")["metadata"]["processing"] == _api_fast()
    # Default is a decision of its own: recorded, so nothing later re-reads the room's tier for this work.
    reset = tier(host, "", request_id="reset")
    assert reset.json() == {**receipt, "processing": {"choice": "", "resolved": ""}}
    assert load_task_result(host[0], "work")["metadata"]["processing"] == DEFAULT == task["metadata"]["processing"]
    assert tier(host, "fast", request_id="first", shown=A).json() == receipt, "an older press never undoes a later one"
    assert load_task_result(host[0], "work")["metadata"]["processing"] == DEFAULT
    assert not (host[0] / "state/ui_preferences.json").exists(), "a tier act records no model recent"
    assert not mail


def test_a_running_tier_act_wakes_the_work_by_its_own_id(host, mail):
    from ouroboros.owner_mailbox import KIND_OWNER_MODEL

    running(host)
    response = tier(host, "economy", request_id="r-tier")
    assert response.status_code == 200, response.text
    assert response.json() == {"ok": True, "task_id": "work", "applied": "next_step",
                               "processing": {"choice": "economy", "resolved": "economy", "source": "owner"}}
    assert len(mail) == 1
    args, kwargs = mail[0]
    assert args[1:3] == ("owner_model", "work")
    assert kwargs == {"msg_id": "owner_processing:r-tier", "kind": KIND_OWNER_MODEL}
    assert tier(host, "fast", request_id="r-tier").json() == response.json()
    assert {call[1]["msg_id"] for call in mail} == {"owner_processing:r-tier"}
    assert load_task_result(host[0], "work")["metadata"]["processing"] == {"source": "owner", "tier": "economy"}


def test_a_work_takes_ultrafast_and_its_mind_hears_it(host, monkeypatch):
    running(host)
    _tools, ctx = turn(host, monkeypatch)
    response = tier(host, "ultrafast", request_id="uf", shown=A)
    assert response.status_code == 200, response.text
    assert response.json()["processing"] == {"choice": "ultrafast", "resolved": "ultrafast", "source": "owner"}
    assert load_task_result(host[0], "work")["metadata"]["processing"] == _api_fast(tier="ultrafast")
    assert owner_model.apply_current(ctx) is False
    assert ctx.task_metadata["processing"] == _api_fast(tier="ultrafast")
    assert "Ultrafast" in ctx._route_facts_pending and A in ctx._route_facts_pending
    assert task_processing_preference({"task_metadata": ctx.task_metadata}, route=(A, False, "")) == "ultrafast"


def test_a_lost_tier_wake_reports_its_failure_after_the_decision_was_saved(host, monkeypatch):
    from ouroboros import owner_mailbox

    running(host)
    monkeypatch.setattr(owner_mailbox, "write_owner_message", lambda *a, **k: False)
    response = tier(host, "fast", request_id="lost", shown=A)
    assert response.status_code == 503 and response.json()["reason_code"] == "model_wake_failed"
    assert load_task_result(host[0], "work")["metadata"]["processing"] == _api_fast()


@pytest.mark.parametrize("body", [
    {"action": "processing"},  # a tier act names its tier
    {"action": "processing", "processing": "fast", "model": B},  # and never a model
    {"action": "processing", "processing": "fast", "use_local": False},
    {"action": "processing", "processing": "turbo"},
    {"action": "processing", "processing": "auto"},
    {"action": "processing", "processing": 1},
    {"action": "processing", "processing": None},
    {"action": "processing", "processing": ["fast"]},
    {"action": "processing", "processing": "fast", "if_target": "   "},
    {"action": "processing", "processing": "fast", "if_target": None},
    {"action": "set", "model": B, "if_target": "token"},
    {"action": "set", "model": B, "processing": "fast"},  # only a tier act names a tier
    {"action": "follow", "processing": ""},
    {"action": "return", "processing": "fast"},
    {"action": "processing", "processing": "fast", "text": "hi"},
])
def test_a_malformed_tier_act_writes_nothing(host, mail, body):
    task = queued(host)
    before = copy.deepcopy(load_task_result(host[0], "work"))
    response = host[3].post("/api/tasks/work/model", json={"request_id": "bad", **body})
    assert response.status_code == 400, response.text
    assert response.json()["reason_code"] == "task_model_invalid"
    assert load_task_result(host[0], "work") == before
    assert "processing" not in task["metadata"] and "owner_processing" not in task and not mail


@pytest.mark.parametrize("fields,code", [
    ({"parent_task_id": "parent", "root_task_id": "parent", "delegation_role": "subagent"}, "not_a_root_task"),
    ({"metadata": {"execution_transport": "live_call"}}, "live_call_model_unsupported"),
    ({"_presence_turn": True, "execution_owner": {"kind": "presence", "executor": "inline_call"}}, "live_call_model_unsupported"),
])
def test_a_tier_act_is_refused_where_a_model_act_is(host, fields, code):
    queued(host, **fields)
    response = tier(host, "fast")
    assert response.status_code == 409 and response.json()["reason_code"] == code
    assert "processing" not in load_task_result(host[0], "work")["metadata"]


def test_presence_text_turn_accepts_processing_tier_without_bloat(host):
    seed = {"id": "place-tier", "root_task_id": "place-tier", "_presence_turn": True, "drive_root": str(host[0]),
            "metadata": {"source": "presence", "presence_request_waits": True}}
    host[2].RUNNING["place-tier"] = {
        "task": seed, "attempt": 1,
        "lead": {"model": A, "use_local": False, "basis": "place"},
    }
    write_task_result(host[0], "place-tier", "running", source="presence",
                      execution_owner={"kind": "presence", "lane": "conversation", "executor": "worker"},
                      metadata={"source": "presence", "model_role": "consciousness",
                                "lead": {"source": "place", "model": A, "use_local": False},
                                "focus_work_here": "DO_NOT_MIRROR"})
    resp = host[3].post("/api/tasks/place-tier/model",
                        json={"request_id": "pt-1", "action": "processing", "processing": "fast", "if_target": _token(A)})
    assert resp.status_code == 200 and resp.json()["processing"]["resolved"] == "fast"
    assert "focus_work_here" not in seed["metadata"]
    assert seed["metadata"]["processing"] == _api_fast()


def test_unknown_and_finished_work_take_no_tier(host):
    assert tier(host, "fast").json()["reason_code"] == "task_not_live"
    queued(host)
    write_task_result(host[0], "work", "completed")
    response = tier(host, "fast")
    assert response.status_code == 404 and response.json()["reason_code"] == "task_not_live"
    assert "processing" not in load_task_result(host[0], "work")["metadata"]


def test_a_tier_act_and_a_model_act_never_touch_each_others_decision(host):
    task = queued(host)
    assert act(host, model=B, request_id="model").status_code == 200
    stored = load_task_result(host[0], "work")
    control = copy.deepcopy(stored["owner_model"])
    recents = (host[0] / "state/ui_preferences.json").read_bytes()
    assert tier(host, "fast", request_id="tier", shown=B).status_code == 200
    stored = load_task_result(host[0], "work")
    assert stored["owner_model"] == control and task["owner_model"] == control
    assert stored["metadata"]["lead"] == {"source": "owner", "model": B, "use_local": False}
    assert (host[0] / "state/ui_preferences.json").read_bytes() == recents
    # A later model act and a follow keep the tier and its record.
    assert act(host, model=C, request_id="model-2").status_code == 200
    assert act(host, "follow", request_id="follow").status_code == 200
    stored = load_task_result(host[0], "work")
    assert stored["metadata"]["processing"] == _api_fast(B) == task["metadata"]["processing"]
    assert stored["owner_processing"]["request_id"] == "tier" == task["owner_processing"]["request_id"]


# --- Consumers: the worker applies both axes, each on its own ------------------------------------------------------


def test_a_model_act_then_a_tier_act_before_the_next_round_apply_both_axes(host, monkeypatch):
    running(host)
    _tools, ctx = turn(host, monkeypatch)
    assert act(host, model=B, request_id="r1").status_code == 200
    assert tier(host, "fast", request_id="r2", shown=B).status_code == 200
    assert load_task_result(host[0], "work")["owner_model"]["request_id"] == "r1"
    assert owner_model.apply_current(ctx) is True
    assert ctx.task_model_override == B and ctx.active_model_override == B
    assert ctx._owner_model_request_id == "r1", "the model handover waits for the round boundary"
    assert ctx.task_metadata["processing"] == _api_fast(B)
    assert ctx.task_metadata["lead"] == {"source": "owner", "model": B, "use_local": False}
    assert load_task_result(host[0], "work")["owner_model"]["request_id"] == "r1"
    assert task_processing_preference({"task_metadata": ctx.task_metadata}, route=(A, False, "")) == "fast"
    assert task_processing_preference({"task_metadata": ctx.task_metadata}, model_role="lead", route=(B, False, "")) == "fast"
    assert f"[ROUTE FACTS] My human set this work's primary: {B}." in ctx._route_facts_pending
    assert FAST_WORDS in ctx._route_facts_pending


@pytest.mark.parametrize("tier_first", [False, True])
def test_both_wakes_drained_in_one_round_tell_the_mind_of_both_acts(host, monkeypatch, tier_first):
    running(host)
    tools, ctx = turn(host, monkeypatch)
    acts = [lambda: act(host, model=B, request_id="r-model"), lambda: tier(host, "fast", request_id="r-tier", shown=A if tier_first else B)]
    for press in (reversed(acts) if tier_first else acts):
        assert press().status_code == 200
    controls = drain_and_apply(host, tools, ctx)
    assert controls.get("owner_model")
    assert ctx.active_model == B and ctx._owner_model_applied_id == "r-model" and ctx._owner_model_request_id is None
    assert ctx.task_metadata["processing"] == _api_fast(A if tier_first else B) and ctx._owner_processing_applied_id == "r-tier"
    assert f"[ROUTE FACTS] My human set this work's primary: {B}." in ctx._route_facts_pending
    assert FAST_WORDS in ctx._route_facts_pending, ctx._route_facts_pending


ROUTE_KEYS = ("route_choice", "active_model", "active_use_local", "active_model_override", "active_use_local_override",
              "active_role_override", "active_effort_override", "route_wait_on_primary", "primary_route",
              "task_model_override", "task_use_local_override", "task_route_source", "_owner_model_request_id",
              "_owner_model_applied_id", "_owner_model_primary_changed", "_lead_return_from", "_lead_episode")


def _route_state(ctx) -> dict:
    return {key: copy.deepcopy(getattr(ctx, key, None)) for key in ROUTE_KEYS}


def _hold_a_route(ctx):
    """A route the owner and a wait card already shaped: a tier act must leave every piece of it."""
    ctx.model_wait_context = SimpleNamespace(overrides={"main": {"model": C, "use_local": False,
                                                                 "model_account_override": "card-account"}})
    ctx.active_model_override, ctx.active_use_local_override, ctx.active_role_override = C, False, "main"
    ctx.active_effort_override = "high"
    ctx.route_wait_on_primary = True
    ctx.route_choice = route_choice.explicit("wait_card")


def test_a_tier_act_alone_moves_nothing_of_the_route(host, monkeypatch):
    running(host)
    tools, ctx = turn(host, monkeypatch)
    monkeypatch.setattr(owner_model, "primary_action", lambda *_a, **_k: pytest.fail("a tier act never acts on the primary"))
    _hold_a_route(ctx)
    turn_state, before = ctx.model_turn_state, _route_state(ctx)
    overrides = copy.deepcopy(ctx.model_wait_context.overrides)
    assert tier(host, "economy", request_id="tier").status_code == 200
    assert owner_model.apply_current(ctx) is False
    assert _route_state(ctx) == before
    assert ctx.model_wait_context.overrides == overrides and ctx.model_turn_state is turn_state
    assert ctx.task_metadata["processing"] == {"source": "owner", "tier": "economy"}
    assert ctx._route_facts_pending == FLEX_WORDS
    assert owner_model.apply_current(ctx) is False
    assert ctx._route_facts_pending == FLEX_WORDS, "the same act is told once"
    # Through the mail: the wake is consumed and no round handover is asked for.
    assert not drain_and_apply(host, tools, ctx).get("owner_model")
    assert _route_state(ctx) == before and ctx.model_turn_state is turn_state
    assert ctx._route_facts_pending == FLEX_WORDS
    # The Default reset is told as such, once.
    assert tier(host, "", request_id="reset").status_code == 200
    assert owner_model.apply_current(ctx) is False
    assert ctx.task_metadata["processing"] == DEFAULT
    assert ctx._route_facts_pending == f"{FLEX_WORDS} {DEFAULT_WORDS}"
    assert _route_state(ctx) == before


def test_a_tier_act_ends_no_owner_wait_or_sleep_and_reaches_the_next_call_at_the_drain(host, monkeypatch):
    """A work parked on the owner's question (warm, inline) or sleeping (warm, or cold through the supervisor's own
    ``wake_reason``) is not woken by a tier act: its mail stays unread until a real wake, and the round's drain then
    applies the tier to the next call. A model act, the owner's words and an answer still wake."""
    import pathlib

    from ouroboros import model_sleep
    from ouroboros.owner_mailbox import OwnerMailboxPeek, write_owner_message

    running(host)
    tools, ctx = turn(host, monkeypatch)
    ctx.drive_root, ctx._loop_mailbox_seen_ids = host[0], set()
    root = pathlib.Path(host[0])

    def woken():
        seen = set(ctx._loop_mailbox_seen_ids)
        return (OwnerMailboxPeek().pending(root, "work", seen, 1),  # the parked owner wait's poll
                OwnerMailboxPeek(waking_only=True).pending(root, "work", seen, 1),  # inline wait, waits, transport
                owner_wait.classify_wake(owner_wait._wait_entries(ctx), "q-1"),
                model_sleep.wake_reason(ctx, {"any_mail": True}))  # a warm sleep, and the cold sleep's supervisor pass
    assert woken() == (False, False, "unknown", "")
    assert tier(host, "economy", request_id="tier").status_code == 200
    assert woken() == (False, False, "unknown", ""), "a tier act alone ends no wait and no sleep"
    assert ctx.task_metadata.get("processing") is None, "nothing applied it yet"
    # Controls: a model act still wakes both, as does the owner's own answer.
    assert act(host, "set", request_id="model", model=B).status_code == 200
    assert woken() == (True, True, "model", "control:owner_model")
    # The round's drain after the wake applies both acts; the next call asks the owner's tier.
    drain_and_apply(host, tools, ctx, seen=ctx._loop_mailbox_seen_ids)
    assert ctx.task_metadata["processing"] == {"source": "owner", "tier": "economy"}
    assert task_processing_preference({"task_metadata": ctx.task_metadata}) == "economy"
    assert FLEX_WORDS in ctx._route_facts_pending
    assert woken() == (False, False, "unknown", "")
    assert tier(host, "fast", request_id="tier-2", shown=B).status_code == 200
    assert write_owner_message(root, "my answer", "work", msg_id="quiz_answer:t:q-1", kind="quiz_answer")
    assert woken() == (True, True, "answer", "owner_text"), "the answer wakes even beside a newer tier act"


def test_a_running_loop_reads_a_tier_act_only_through_its_mail(host, monkeypatch):
    """Why the producer keeps the tier act's mail: a running loop rereads the durable tier only when a round drains an
    owner_model entry (a fresh start and a cold restore read it too). Without the mail the next call keeps the old tier."""
    from ouroboros import owner_mailbox

    running(host)
    tools, ctx = turn(host, monkeypatch)
    monkeypatch.setattr(owner_mailbox, "write_owner_message", lambda *_a, **_k: True)  # the act saved, no mail written
    assert tier(host, "economy", request_id="silent").status_code == 200
    assert load_task_result(host[0], "work")["metadata"]["processing"] == {"source": "owner", "tier": "economy"}
    drain_and_apply(host, tools, ctx)
    assert ctx.task_metadata.get("processing") is None, "an ordinary round boundary does not reread the stored tier"
    assert task_processing_preference({"task_metadata": ctx.task_metadata}) != "economy"


@pytest.mark.parametrize("row_tier,confirmed,expected", [
    ("fast", True, "fast"),
    ("standard", False, "standard"),
    pytest.param("fast", False, "", id="unconfirmed-fast"),
])
def test_a_card_tier_on_a_fallback_row_is_what_its_next_call_and_its_new_helpers_ask(
        host, monkeypatch, row_tier, confirmed, expected):
    """Default restores the fallback's applicable tier. A saved Fast needs proof of its payer."""
    from ouroboros.model_slots import model_role_option
    from ouroboros.supervisor_route import work_tier

    save_owner({**API_SETTINGS, "OUROBOROS_MODEL_FALLBACKS": B, ROLES: json.dumps({"fallback": [row_tier]})})
    if confirmed:
        save_role_choices({"fallback:0": (B, False)})
    _, shown = _custody._fallback_card(host)
    assert model_role_option(ROLES, shown["role"]) == row_tier
    _tools, ctx = turn(host, monkeypatch)
    ctx.route_choice = route_choice.explicit("fallback")
    ctx.active_model, ctx.active_model_role = shown["model"], shown["role"]
    ctx.context_fit_plan = SimpleNamespace(model_role=ctx.active_model_role)

    def assert_tier(wanted):
        route = (ctx.active_model, ctx.active_use_local, "")
        assert task_processing_preference({"task_metadata": ctx.task_metadata}, model_role=ctx.active_model_role,
                                          route=route) == wanted
        assert work_tier(ctx, {}, route) == wanted

    assert_tier(expected)
    response = tier(host, "economy", request_id="flex")
    assert response.status_code == 200, response.text
    assert response.json()["applied"] == "next_step"
    assert response.json()["processing"] == {"choice": "economy", "resolved": "economy", "source": "owner"}
    assert owner_model.apply_current(ctx) is False
    assert ctx.route_choice == route_choice.explicit("fallback"), "a tier act moves nothing of the route"
    assert ctx._route_facts_pending == FLEX_WORDS
    assert_tier("economy")
    reset = tier(host, "", request_id="reset")
    assert reset.status_code == 200, reset.text
    assert reset.json()["processing"] == {"choice": "", "resolved": expected}
    assert owner_model.apply_current(ctx) is False
    assert ctx.task_metadata["processing"] == DEFAULT
    assert_tier(expected)


def test_a_tier_act_after_an_applied_model_act_moves_nothing_of_the_route(host, monkeypatch):
    running(host)
    tools, ctx = turn(host, monkeypatch)
    assert act(host, model=B, request_id="r1").status_code == 200
    drain_and_apply(host, tools, ctx)
    assert ctx._owner_model_applied_id == "r1" and ctx.active_model == B
    monkeypatch.setattr(owner_model, "primary_action", lambda *_a, **_k: pytest.fail("a tier act never acts on the primary"))
    ctx._route_facts_pending = ""  # the round after the handover told the mind
    _hold_a_route(ctx)
    turn_state, before = ctx.model_turn_state, _route_state(ctx)
    overrides = copy.deepcopy(ctx.model_wait_context.overrides)
    assert tier(host, "standard", request_id="r2").status_code == 200
    assert not drain_and_apply(host, tools, ctx).get("owner_model")
    assert _route_state(ctx) == before
    assert ctx.model_wait_context.overrides == overrides and ctx.model_turn_state is turn_state
    assert ctx.task_metadata["processing"] == {"source": "owner", "tier": "standard"}
    assert ctx._route_facts_pending == STANDARD_WORDS
    assert load_task_result(host[0], "work")["owner_model"]["request_id"] == "r1"


@pytest.mark.parametrize("stored", [None, FAST])
def test_applying_the_stored_tier_keeps_sharing_the_works_metadata(host, monkeypatch, stored):
    """Whoever else holds the work's metadata (a deadline written during a round) keeps seeing what the loop reads."""
    running(host)
    if stored:
        write_task_result(host[0], "work", "running", metadata={"lead": {"source": "main"}, "processing": stored})
    _tools, ctx = turn(host, monkeypatch, {"lead": {"source": "main"}, **({"processing": stored} if stored else {})})
    held = ctx.task_metadata
    for _ in range(2):  # every fresh loop start and wake applies the stored decision again
        owner_model.apply_current(ctx)
        assert ctx.task_metadata is held
    held["deadline_at"] = "2026-11-14T12:00:00+00:00"
    assert ctx.task_metadata["deadline_at"] == "2026-11-14T12:00:00+00:00"
    assert tier(host, "economy", request_id="flex").status_code == 200  # a new tier reaches the same object
    owner_model.apply_current(ctx)
    assert ctx.task_metadata is held and held["processing"] == {"source": "owner", "tier": "economy"}
    assert held["deadline_at"] == "2026-11-14T12:00:00+00:00"


def test_a_row_without_a_tier_clears_a_stale_one_from_the_work(host, monkeypatch):
    running(host)  # admitted before tiers: the stored row has no carrier
    _tools, ctx = turn(host, monkeypatch, {"lead": {"source": "main"}, "processing": FAST})
    assert owner_model.apply_current(ctx) is False
    assert "processing" not in ctx.task_metadata and ctx._route_facts_pending == ""
    assert ctx.task_metadata["lead"] == {"source": "main"}


def test_a_checkpoint_keeps_what_the_mind_was_told_and_a_newer_act_is_told_once(host, monkeypatch):
    running(host)
    _tools, ctx = turn(host, monkeypatch)
    assert tier(host, "fast", request_id="t1", shown=A).status_code == 200
    owner_model.apply_current(ctx)
    ctx._route_facts_pending = ""  # the next round told the mind
    saved = json.loads(json.dumps(owner_wait.continuation_state(ctx, [], {}, {}, 3, [], set())))
    assert saved["route"]["_owner_processing_applied_id"] == "t1"
    fresh_tools, fresh = turn(host, monkeypatch)
    owner_wait.restore_continuation_state(fresh_tools, saved, [], {}, {}, set())
    assert fresh.task_metadata["processing"] == _api_fast() and fresh._route_facts_pending == ""
    assert tier(host, "standard", request_id="t2").status_code == 200
    second_tools, second = turn(host, monkeypatch)
    owner_wait.restore_continuation_state(second_tools, saved, [], {}, {}, set())
    assert second.task_metadata["processing"] == {"source": "owner", "tier": "standard"}
    assert second._route_facts_pending == STANDARD_WORDS
    loop._reset_turn_state(second)  # a new turn has told its mind nothing yet
    assert second._owner_processing_applied_id is None


def test_a_default_reset_survives_stale_copies_checkpoints_and_a_continue(host, monkeypatch):
    from ouroboros import projects_registry as projects
    from ouroboros.agent_task_pipeline import _store_task_result
    from ouroboros.composer_cognition import update_project_processing_choice
    from supervisor.continuation_admission import _successor_task
    from tests.test_continue_work_identity import SOURCES

    root = host[0]
    save_owner({**API_SETTINGS, ROLES: json.dumps({"main": "standard"}), GLOBAL: "economy"})
    projects.create_project(root, "alpha", origin="owner_ui")
    update_project_processing_choice(root, "alpha", "economy")
    # The owner's work as admission stamps it (``work_kind``): a Continue of it is the owner's work again.
    task = live(host, {"lead": {"source": "main"}, "processing": ROOM_ECONOMY, "work_kind": "owner"})
    _tools, ctx = turn(host, monkeypatch, task["metadata"])
    assert task_processing_preference({"task_metadata": ctx.task_metadata}) == "economy"
    assert tier(host, "fast", request_id="fast", shown=A).status_code == 200
    owner_model.apply_current(ctx)
    assert ctx.task_metadata["processing"] == _api_fast()
    assert task_processing_preference({"task_metadata": ctx.task_metadata}, route=(A, False, "")) == "fast"
    ctx._route_facts_pending = ""
    checkpoint = json.loads(json.dumps(owner_wait.continuation_state(ctx, [], {}, {}, 3, [], set())))
    stale = copy.deepcopy(task)  # the worker's copy: the explicit tier
    assert stale["metadata"]["processing"] == _api_fast()
    assert tier(host, "", request_id="reset").status_code == 200
    assert load_task_result(root, "work")["metadata"]["processing"] == DEFAULT
    # (i) A stale worker copy cannot bring the explicit tier back.
    write_task_result(root, "work", "running", metadata=stale["metadata"], owner_processing={"request_id": "stale"})
    stored = load_task_result(root, "work")
    assert stored["metadata"]["processing"] == DEFAULT and stored["owner_processing"]["request_id"] == "reset"
    # (ii) A checkpoint taken before the reset, restored over the stale copy, reads the stored Default and says so once.
    fresh_tools, fresh = turn(host, monkeypatch, stale["metadata"])
    assert fresh.task_metadata["processing"] == _api_fast()
    owner_wait.restore_continuation_state(fresh_tools, checkpoint, [], {}, {}, set())
    assert fresh.task_metadata["processing"] == DEFAULT
    assert fresh._route_facts_pending == DEFAULT_WORDS
    assert task_processing_preference({"task_metadata": fresh.task_metadata}) == "standard"  # Main's own, again
    owner_model.restore_current(fresh)
    assert fresh.task_metadata["processing"] == DEFAULT and fresh._route_facts_pending == DEFAULT_WORDS
    _plain_tools, plain = turn(host, monkeypatch, stale["metadata"])
    owner_model.restore_current(plain)
    assert plain.task_metadata["processing"] == DEFAULT
    # The finishing pipeline's stale copy keeps it too.
    env = SimpleNamespace(drive_root=root, repo_dir=root, drive_path=lambda rel: root / rel)
    _store_task_result(env, stale, "Done.", {"rounds": 1, "cost": 0}, {"tool_calls": [], "reasoning_notes": []})
    stored = load_task_result(root, "work")
    assert stored["status"] == "completed" and stored["metadata"]["processing"] == DEFAULT
    # (iii) A Continue keeps the stored Default; the room's newer tier reaches only new work.
    update_project_processing_choice(root, "alpha", "fast", if_target=_token(A))
    successor = _successor_task(SimpleNamespace(DRIVE_ROOT=root), "work", stored,
                                {"successor_task_id": "next", "chat_id": 7, "project_id": "alpha"},
                                {"cause": "context_overflow"}, SOURCES, {})
    assert successor["project_id"] == "alpha" and successor["metadata"]["processing"] == DEFAULT
    route_choice.capture_lead(successor, root)
    assert successor["metadata"]["processing"] == DEFAULT
    bare = copy.deepcopy(successor)
    bare["metadata"].pop("processing")
    route_choice.capture_lead(bare, root)
    assert bare["metadata"]["processing"] == _api_fast(source="room"), "the control: the room would stamp it"


@pytest.mark.parametrize("carried", [FAST, DEFAULT, ROOM_ECONOMY])
def test_a_continue_keeps_the_predecessors_stored_tier(host, carried):
    from tests.test_continue_work_identity import _successor

    write_task_result(host[0], "pred", "failed", metadata={"lead": {"source": "main"}, "processing": carried})
    assert _successor(host[0], "pred")["metadata"]["processing"] == carried


def test_a_continue_of_work_admitted_before_tiers_keeps_the_default_and_never_the_rooms_newer_tier(host):
    from ouroboros import projects_registry as projects
    from ouroboros.composer_cognition import update_project_processing_choice
    from supervisor.continuation_admission import _successor_task
    from tests.test_continue_work_identity import SOURCES

    root = host[0]
    save_owner({**API_SETTINGS, GLOBAL: "economy"})
    projects.create_project(root, "alpha", origin="owner_ui")
    write_task_result(root, "legacy", "failed", metadata={"lead": {"source": "main"}, "work_kind": "owner"})
    update_project_processing_choice(root, "alpha", "fast", if_target=_token(A))  # the room chose Fast after that work was admitted
    successor = _successor_task(SimpleNamespace(DRIVE_ROOT=root), "legacy", load_task_result(root, "legacy"),
                                {"successor_task_id": "next", "chat_id": 7, "project_id": "alpha"},
                                {"cause": "context_overflow"}, SOURCES, {})
    assert successor["metadata"]["processing"] == DEFAULT, "the decided Default its predecessor ran on"
    route_choice.capture_lead(successor, root)  # its admission (queue.enqueue_task's own call)
    assert successor["metadata"]["processing"] == DEFAULT
    assert task_processing_preference({"task_metadata": successor["metadata"]}) == "economy"
    fresh = {"id": "new", "type": "task", "chat_id": 7, "project_id": "alpha", "metadata": {"work_kind": "owner"}}
    route_choice.capture_lead(fresh, root)
    assert fresh["metadata"]["processing"] == _api_fast(source="room"), "new work takes the room's tier"


# --- Conditional changes, passive restoration and the first Continue receipt --------------------------------------

def _if_current(*, attempt=1, source="room", tier="fast", model_request=None, processing_request=None):
    return {"task_attempt": attempt, "model": A, "use_local": False, "source": source, "tier": tier,
            "model_request_id": model_request, "processing_request_id": processing_request}


def _restore(host, task="work", *, expected=None, source="default", processing="", request_id="restore"):
    return act(host, "processing", task_id=task, request_id=request_id, processing=processing,
               restore_source=source, if_current=expected or _if_current())


def _legacy_work(model=CODEX, **extra):
    return {"lead": {"source": "room", "model": model, "use_local": False},
            "processing": {"source": "room", "tier": "fast", **extra}}


def _codex_condition(**extra):
    return {**_if_current(), "model": CODEX, "chosen_on": None, **extra}


def _bind(host, task="work", *, expected=None, request_id="bind"):
    return act(host, "processing", task_id=task, request_id=request_id, processing="fast",
               bind_existing=True, if_current=expected or _codex_condition())


def _card(host):
    from ouroboros.lead_fact import lead_processing_fields

    meta = host[2].RUNNING["work"]
    return lead_processing_fields(meta["lead"], meta["task"])["processing"]


@pytest.mark.parametrize("speed", ["fast", "ultrafast"])
def test_old_window_without_target_cannot_pay_on_the_new_route(host, speed):
    task = running(host)
    old = _card(host)["processing_target"]
    save_owner({**API_SETTINGS, "OPENAI_API_KEY": "synthetic-replacement"})
    target = _card(host)["processing_target"]
    assert target != old
    first = tier(host, speed, request_id="old-window")
    assert first.status_code == 200 and first.json()["processing"] == {
        "choice": "", "withheld": speed, "resolved": ""}
    assert task["metadata"]["processing"] == {"source": "owner", "bound_tier": speed, "chosen_on": []}
    assert _card(host)["withheld"] == speed
    assert act(host, "processing", request_id="new", processing=speed, if_target=target).status_code == 200
    assert tier(host, speed, request_id="old-window").json() == first.json()
    assert task["metadata"]["processing"] == _api_fast(tier=speed)
    assert _card(host)["choice"] == speed
    assert tier(host, "", request_id="clear").status_code == 200
    assert task["metadata"]["processing"] == DEFAULT


@pytest.mark.parametrize("speed", ["fast", "ultrafast"])
def test_card_target_and_receipt_name_the_connection_seen_at_the_press(host, mail, speed):
    task = running(host)
    target = _card(host)["processing_target"]
    assert target and A not in target and _api_fast()["connection"] not in target
    body = {"processing": speed, "if_target": target, "request_id": "shown"}
    first = act(host, "processing", **body)
    assert first.json() == {"ok": True, "task_id": "work", "applied": "next_step",
                            "processing": {"choice": speed, "source": "owner", "resolved": speed}}
    assert len(mail) == 1 and mail[0][1]["msg_id"] == "owner_processing:shown" and "admit" not in mail[0][1]
    original = _api_fast(tier=speed)
    assert task["metadata"]["processing"] == original
    save_owner({**API_SETTINGS, "OPENAI_API_KEY": "synthetic-replacement"})
    changed = _card(host)
    assert changed["choice"] == "" and changed["withheld"] == speed
    assert changed["processing_target"] != target
    saved = load_task_result(host[0], "work")
    assert act(host, "processing", **body).json() == first.json()
    assert act(host, "processing", **{**body, "if_target": changed["processing_target"]}).json()[
        "reason_code"] == "model_request_conflict"
    assert act(host, "processing", **{**body, "request_id": "stale"}).json()["reason_code"] == "model_choice_changed"
    assert load_task_result(host[0], "work") == saved and task["metadata"]["processing"] == original
    save_owner({"OUROBOROS_MODEL": A, "OPENAI_API_KEY": ""})
    assert _card(host)["withheld"] == speed
    assert act(host, "processing", **{**body, "request_id": "removed"}).status_code == 409
    assert tier(host, "", request_id="off").status_code == 200 and task["metadata"]["processing"] == DEFAULT


@pytest.mark.parametrize("speed", ["fast", "ultrafast"])
def test_a_bulk_acceleration_needs_the_api_revision_seen_before_the_edit(host, mail, speed):
    task = running(host, _attempt=1, task_attempt=1, metadata={"lead": {"source": "main"}, "processing": DEFAULT})
    seen = _card(host)["processing_target"]
    expected = _if_current(source="default", tier="")
    for key in ("synthetic-replacement", ""):
        save_owner({"OUROBOROS_MODEL": A, "OPENAI_API_KEY": key})
        for proof in ({}, {"if_target": seen}):
            refused = act(host, "processing", processing=speed, if_current=expected, **proof)
            assert refused.status_code == 409 and refused.json()["reason_code"] == "model_choice_changed"
        assert not mail and "owner_processing" not in load_task_result(host[0], "work")
    assert _card(host)["processing_target"] == ""
    assert tier(host, speed).json()["processing"]["withheld"] == speed
    assert task["metadata"]["processing"] == {"source": "owner", "bound_tier": speed, "chosen_on": []}


def test_launch_only_work_fast_expires_without_rebinding_retry_or_continue(host, monkeypatch):
    from ouroboros import config
    from ouroboros.llm_routing import resolve_target
    from ouroboros.model_slots import processing_on_target, send_processing_options
    from tests.test_continue_work_identity import _successor

    config.SETTINGS_PATH.unlink()
    monkeypatch.setenv("OUROBOROS_MODEL", A)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-launch")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "synthetic-project")
    monkeypatch.delenv("OPENAI_CUSTOM_HEADERS", raising=False)
    monkeypatch.setattr("ouroboros.route_health._session_boot_id", lambda: "a" * 12)
    task = queued(host)
    shown = _token(A)
    request = dict(request_id="pick", processing="fast", if_target=shown)
    reply = act(host, "processing", **request)
    assert reply.is_success and reply.json()["processing"]["choice"] == "fast"
    carried = copy.deepcopy(task["metadata"]["processing"])
    assert carried["connection"].startswith("proc:") and carried["connection"].endswith(":env")
    assert "synthetic-" not in json.dumps(carried)
    options = send_processing_options(task["metadata"], B, False, "lead")
    guard = options["processing_connection"]
    assert processing_on_target(resolve_target(B), "fast", guard) == "fast"
    monkeypatch.setenv("OPENAI_PROJECT_ID", "synthetic-other")
    assert not processing_on_target(resolve_target(B), "fast", guard)
    assert _token(A) != shown
    monkeypatch.setenv("OPENAI_PROJECT_ID", "synthetic-project")
    monkeypatch.setattr("ouroboros.route_health._session_boot_id", lambda: "b" * 12)
    assert act(host, "processing", **request).json() == reply.json()
    assert task["metadata"]["processing"] == carried
    assert act(host, "processing", **{**request, "request_id": "stale"}).status_code == 409
    write_task_result(host[0], "pred", "failed", metadata={"lead": {"source": "main"}, "processing": carried})
    successor = _successor(host[0], "pred")["metadata"]
    assert successor["processing"] == carried and route_choice.task_processing(successor, (B, False)) is None
    assert tier(host, "fast", request_id="fresh", shown=A).is_success
    assert task["metadata"]["processing"]["connection"] != carried["connection"]
    assert route_choice.task_processing(successor, (A, False)) is None


def test_a_session_revision_only_supports_fast(host, monkeypatch):
    from ouroboros import route_health
    from ouroboros.lead_fact import processing_fact
    from ouroboros.provider_connections import live_processing_revision

    save_owner({"OUROBOROS_MODEL": A, "OPENAI_API_KEY": ""})
    revision = live_processing_revision(A)
    assert revision.startswith("proc:")
    route = (A, False, "")
    fast = {"processing": route_choice.processing_carrier("owner", "fast", [A, False], connection=revision)}
    ultra = {"processing": route_choice.processing_carrier("owner", "ultrafast", [A, False], connection=revision)}
    assert processing_fact(fast, route=route)["choice"] == "fast"
    assert processing_fact(ultra, route=route)["withheld"] == "ultrafast"
    monkeypatch.setattr(route_health, "live_connection_revision_key", lambda *_a, **_kw: "")
    assert processing_fact(fast, route=route)["withheld"] == "fast"


def test_acting_fallback_and_batch_primary_address_different_payers(host):
    task = running(host, _attempt=1, task_attempt=1, metadata={"lead": {"source": "main"}, "processing": DEFAULT})
    meta = host[2].RUNNING["work"]
    main = meta["lead"]
    primary = _card(host)["processing_target"]
    meta["lead"] = {"model": CODEX, "use_local": False, "basis": "fallback", "role": "fallback:0", "primary": main}
    target = _card(host)["processing_target"]
    conditional = _if_current(source="default", tier="")
    result = act(host, "processing", processing="fast", request_id="batch", if_current=conditional, if_target=primary)
    assert result.json()["processing"]["withheld"] == "fast" and task["metadata"]["processing"] == _api_fast()
    assert _card(host)["choice"] == ""
    assert act(host, "processing", processing="fast", if_target=target).json()["processing"]["choice"] == "fast"
    assert task["metadata"]["processing"] == {"source": "owner", "bound_tier": "fast", "chosen_on": [CODEX, False]}
    meta["lead"]["model"] = "claudexor::codex=another"
    assert _card(host)["choice"] == "fast"
    meta["lead"] = main
    assert _card(host)["withheld"] == "fast" and _card(host)["choice"] == ""
    save_owner({**API_SETTINGS, "OUROBOROS_MODEL": CODEX})
    assert _card(host)["processing_target"] == target and _card(host)["choice"] == "fast"
    assert act(host, "processing", processing="fast", if_target=target, request_id="pending").status_code == 200
    assert task["metadata"]["processing"]["chosen_on"] == [CODEX, False]


@pytest.mark.parametrize("move", ["worker", "main"])
def test_changed_lead_at_commit_refuses_the_card_act(host, mail, monkeypatch, move):
    from ouroboros import task_store

    task = running(host)
    target = _card(host)["processing_target"]
    patch = task_store.patch_document

    def race(root, task_id, mutate, *, last_word):
        def moved(txn, row, updated):
            if move == "worker":
                with host[1]._queue_lock:
                    host[2].RUNNING["work"]["lead"].update(model=CODEX, basis="fallback")
            else:
                monkeypatch.setattr(route_choice, "following_route", lambda *_a, **_kw: (CODEX, False))
            return last_word(txn, row, updated)
        return patch(root, task_id, mutate, last_word=moved)

    monkeypatch.setattr(task_store, "patch_document", race)
    result = act(host, "processing", processing="fast", if_target=target)
    assert result.json()["reason_code"] == "model_choice_changed" and not mail
    assert "owner_processing" not in task and "owner_processing" not in load_task_result(host[0], "work")


def test_a_card_target_cannot_grant_a_different_remote_recipient(host, monkeypatch):
    from ouroboros import remote_placement

    remote = "claudexor@lab::codex=native"
    task = running(host, metadata=_legacy_work(remote))
    host[2].RUNNING["work"]["lead"] = {"model": remote, "use_local": False, "basis": "room"}
    identity = {"lab": "a" * 64}
    monkeypatch.setattr(remote_placement, "processing_recipient", lambda name, settings=None: identity[name])
    target = _card(host)["processing_target"]
    assert target != identity["lab"]
    first = act(host, "processing", processing="fast", if_target=target)
    assert first.status_code == 200, first.text
    saved = copy.deepcopy(task["metadata"])
    assert saved["processing"] == {"source": "owner", "bound_tier": "fast", "chosen_on": [remote, False],
                                   "recipient": identity["lab"]}
    assert "started_recipient" not in saved
    identity["lab"] = "b" * 64
    changed = _card(host)
    assert changed["processing_target"] != target and changed["withheld"] == "fast"
    assert act(host, "processing", processing="fast", if_target=target, request_id="other").status_code == 409
    identity["lab"] = ""
    assert _card(host)["processing_target"] == ""
    assert act(host, "processing", processing="fast", if_target=target, request_id="stale").status_code == 409
    assert task["metadata"] == saved
    receipt = tier(host, "fast", request_id="missing").json()["processing"]
    assert receipt["withheld"] == "fast" and "processing_target" not in receipt
    assert task["metadata"]["processing"] == {"source": "owner", "bound_tier": "fast", "chosen_on": []}
    assert "started_recipient" not in task["metadata"]


@pytest.mark.parametrize("source,completed", [("room", False), ("owner", False), ("owner", True)])
def test_bind_then_restore_replays_both_acts_and_only_the_final_choice_reaches_continue(host, mail, source, completed):
    from supervisor.continuation_admission import admit_continuation
    from tests._owner_continue_helpers import NONCE, _interrupted, _running_predecessor

    root, q, _, _ = host
    original = {"source": source, "tier": "fast"}
    prior = {"request_id": "old", "receipts": {"old": {"ok": True, "task_id": "pred-1",
             "applied": "next_step", "processing": {"choice": "fast", "source": "owner"}}}}
    facts = dict(task_attempt=1, metadata=_legacy_work(source=source), model_execution={"processing": RECEIPT})
    if source == "owner":
        facts["owner_processing"] = prior
    if completed:
        _running_predecessor(root, "pred-1")
        write_task_result(root, "pred-1", "completed", result="draft", reason_code="final_message",
                          task_completion={"action": "stop", "rationale": "More time needed"}, **facts)
    else:
        _interrupted(root, **facts)
    before = load_task_result(root, "pred-1")
    old_id = "old" if source == "owner" else None
    expected = _codex_condition(source=source, processing_request_id=old_id)
    first = _bind(host, "pred-1", expected=expected)
    assert first.json() == {"ok": True, "task_id": "pred-1", "applied": "on_continue",
                            "processing": {"choice": "fast", "source": source}}
    bound = load_task_result(root, "pred-1")
    assert bound["metadata"]["processing"] == {"source": source, "bound_tier": "fast", "chosen_on": [CODEX, False]}
    assert _bind(host, "pred-1", expected=expected).json() == first.json()
    assert _restore(host, "pred-1", expected=expected).json()["reason_code"] == "model_choice_changed"
    after = {**expected, "processing_request_id": "bind", "chosen_on": [CODEX, False]}
    incomplete = {k: v for k, v in after.items() if k != "chosen_on"}
    assert _restore(host, "pred-1", expected=incomplete).json()["reason_code"] == "model_choice_changed"
    for wrong in (None, [], [A, False], [CODEX, True]):
        assert _restore(host, "pred-1", expected={**after, "chosen_on": wrong}).status_code == 409
    second = _restore(host, "pred-1", expected=after)
    assert second.json() == {"ok": True, "task_id": "pred-1", "applied": "on_continue", "processing": {"choice": ""}}
    saved = load_task_result(root, "pred-1")
    control = saved["owner_processing"]
    assert saved["metadata"]["processing"] == DEFAULT and not q.PENDING and not mail
    assert control["request_id"] == "restore" and control["ending"] == {"processing": original, "request_id": old_id}
    assert control["receipts"]["bind"] == bound["owner_processing"]["receipts"]["bind"]
    if old_id:
        assert control["receipts"][old_id] == prior["receipts"][old_id]
    for field in ("status", "task_attempt", "result", "model_execution"):
        assert saved[field] == before[field]
    if completed:
        assert saved["task_completion"] == before["task_completion"]
    assert _bind(host, "pred-1", expected=expected).json() == first.json()
    assert _restore(host, "pred-1", expected=after).json() == second.json()
    assert load_task_result(root, "pred-1") == saved
    assert admit_continuation("pred-1", action_nonce=NONCE)["ok"]
    [child] = q.PENDING
    assert "owner_processing" not in child and child["metadata"]["processing"] == DEFAULT
    assert _bind(host, "pred-1", expected=expected).json() == first.json()
    assert _restore(host, "pred-1", expected=after).json() == second.json()
    assert admit_continuation("pred-1", action_nonce=NONCE)["replay"]
    assert load_task_result(root, "pred-1")["owner_processing"] == control
    assert q.PENDING == [child] and child["metadata"]["processing"] == DEFAULT and not mail


def test_binding_cannot_reopen_or_rewrite_a_finished_work(host, mail):
    from tests._owner_continue_helpers import _running_predecessor

    root, q, _, _ = host
    _running_predecessor(root, "work")
    write_task_result(root, "work", "completed", result="done", reason_code="final_message",
                      task_attempt=1, metadata=_legacy_work())
    before = load_task_result(root, "work")
    rejected = _bind(host)
    assert rejected.status_code == 409 and rejected.json()["reason_code"] == "author_finished"
    assert load_task_result(root, "work") == before and not mail and not q.PENDING


def test_live_bind_and_undo_replay_after_settlement_without_mailing_or_rebinding(host, mail):
    from supervisor.continuation_admission import admit_continuation
    from tests._owner_continue_helpers import NONCE, _running_predecessor

    root, q, workers, _ = host
    _running_predecessor(root, "work")
    task = running(host, _attempt=1, task_attempt=1, metadata=_legacy_work())
    workers.RUNNING["work"]["lead"] = {"model": CODEX, "use_local": False, "basis": "room"}
    bound = _bind(host).json()
    after = _codex_condition(processing_request_id="bind", chosen_on=[CODEX, False])
    undo = dict(expected=after, source="room", processing="economy")
    restored = _restore(host, **undo).json()
    assert bound["applied"] == restored["applied"] == "next_step"
    assert task["metadata"]["processing"] == ROOM_ECONOMY
    workers.RUNNING.clear()
    write_task_result(root, "work", "failed", reason_code="provider_failure")
    before, sent = load_task_result(root, "work"), list(mail)
    assert _bind(host).json() == bound
    assert _restore(host, **undo).json() == restored
    assert load_task_result(root, "work") == before and mail == sent
    assert admit_continuation("work", action_nonce=NONCE)["ok"]
    [child] = q.PENDING
    assert child["metadata"]["processing"] == ROOM_ECONOMY and "owner_processing" not in child


def test_only_the_physical_choice_reaches_continue_and_a_later_card_wins(host, mail):
    from supervisor.continuation_admission import admit_continuation
    from tests._owner_continue_helpers import NONCE, _interrupted

    root, q, _, _ = host
    _interrupted(root, task_attempt=1, metadata=_legacy_work())
    first = _bind(host, "pred-1")
    assert first.status_code == 200
    successor = admit_continuation("pred-1", action_nonce=NONCE)["task_id"]
    [child] = q.PENDING
    bound = {"source": "room", "bound_tier": "fast", "chosen_on": [CODEX, False]}
    assert child["metadata"]["processing"] == load_task_result(root, successor)["metadata"]["processing"] == bound
    current = _codex_condition(processing_request_id="bind", chosen_on=[CODEX, False])
    refused = _restore(host, "pred-1", expected=current)
    assert refused.json()["reason_code"] == "already_continued" and refused.json()["successor_task_id"] == successor
    assert tier(host, "", task_id=successor, request_id="turn-off").status_code == 200
    stale = {**current, "task_attempt": None, "processing_request_id": None}
    assert _restore(host, successor, expected=stale).json()["reason_code"] == "model_choice_changed"
    assert _bind(host, "pred-1").json() == first.json()
    assert admit_continuation("pred-1", action_nonce=NONCE)["replay"]
    assert q.PENDING[0]["metadata"]["processing"] == DEFAULT and not mail


@pytest.mark.parametrize("chosen", ["fast", ""])
def test_passive_binding_does_not_wake_sleep_and_cannot_replace_a_new_press(host, monkeypatch, chosen):
    from ouroboros import model_sleep, owner_mailbox
    from tests._budget_pause_exact_helpers import _save_warm_sleep

    task = running(host, _attempt=1, task_attempt=1, metadata=_legacy_work())
    host[2].RUNNING["work"]["lead"] = {"model": CODEX, "use_local": False, "basis": "room"}
    tools, ctx = turn(host, monkeypatch, task["metadata"])
    ctx.drive_root, ctx._loop_mailbox_seen_ids = host[0], set()
    wait = _save_warm_sleep(host[0], "work")
    with monkeypatch.context() as lost:
        lost.setattr(owner_mailbox, "write_owner_message", lambda *_a, **_kw: False)
        assert _bind(host).json()["reason_code"] == "model_wake_failed"
    first = _bind(host)
    assert first.json()["applied"] == "next_step" and first.json()["processing"]["source"] == "room"
    assert _bind(host).json() == first.json()
    assert load_task_result(host[0], "work")["owner_wait"] == wait
    assert model_sleep.wake_reason(ctx, {"any_mail": True}) == ""
    drain_and_apply(host, tools, ctx, seen=ctx._loop_mailbox_seen_ids)
    assert ctx.task_metadata["processing"] == {"source": "room", "bound_tier": "fast", "chosen_on": [CODEX, False]}
    assert tier(host, chosen, request_id="personal", shown=CODEX).status_code == 200
    assert _bind(host).json() == first.json()
    assert _bind(host, request_id="later").json()["reason_code"] == "model_choice_changed"
    after = _codex_condition(processing_request_id="bind", chosen_on=[CODEX, False])
    assert _restore(host, expected=after).json()["reason_code"] == "model_choice_changed"
    assert task["owner_processing"]["request_id"] == "personal"
    assert task["metadata"]["processing"] == ({"source": "owner", "bound_tier": "fast",
                                               "chosen_on": [CODEX, False]} if chosen else DEFAULT)


def test_binding_requires_bare_fast_and_exact_local_subscription_evidence(host, mail):
    pause = {"reason": "sleep", "sleep": {"mode": "cold", "sleep_id": "nap"}, "exact_continuation": True}
    task = queued(host, _attempt=1, task_attempt=1, metadata=_legacy_work(), _budget_pause=copy.deepcopy(pause))
    host[1].BUDGET_ROOT_FENCES["work"] = {"status": "paused", "cause": "owner_pause"}
    original = load_task_result(host[0], "work")
    expected = _codex_condition()
    body = {"bind_existing": True, "processing": "fast", "if_current": expected}
    for change in ({"bind_existing": 1}, {"bind_existing": False}, {"processing": "ultrafast"},
                   {"restore_source": "room"}, {"if_target": "other"}, {"if_current": _if_current()},
                   *({"if_current": {k: v for k, v in expected.items() if k != key}} for key in expected),
                   *({"if_current": {**expected, "chosen_on": bad}} for bad in ([A], [A, 0], [False, False], ["", True]))):
        assert act(host, "processing", **{**body, **change}).status_code == 400
    for change in ({"model": A}, {"model": "claudexor@other::codex=native"}, {"model": "claudexor::codex="},
                   {"use_local": True}):
        assert _bind(host, expected={**expected, **change}).status_code == 400
    for change in ({"model": "claudexor::claude=opus"}, {"model_request_id": "other"}, {"task_attempt": 2},
                   {"processing_request_id": "other"}, {"source": "owner"}, {"chosen_on": []}):
        assert _bind(host, expected={**expected, **change}).json()["reason_code"] == "model_choice_changed"
    assert not mail and original == load_task_result(host[0], "work")
    assert _bind(host).json()["applied"] == "at_start"
    assert _bind(host).json()["applied"] == "at_start"
    assert task["_budget_pause"] == pause and host[1].BUDGET_ROOT_FENCES["work"]["status"] == "paused"
    assert host[1].PENDING == [task] and not host[1].RUNNING
    after = _codex_condition(processing_request_id="bind", chosen_on=[CODEX, False])
    assert _bind(host, expected=after, request_id="again").status_code == 409
    conflict = act(host, "processing", request_id="bind", processing="fast", if_current=expected)
    assert conflict.json()["reason_code"] == "model_request_conflict"
    assert task["owner_processing"]["request_id"] == "bind" and not mail


@pytest.mark.parametrize("place", [None, []])
def test_a_bare_or_unknown_fast_stays_withheld_until_a_proven_act(host, place):
    from ouroboros.lead_fact import lead_processing_fields

    legacy = _legacy_work(**({"chosen_on": place} if place is not None else {}))
    task = queued(host, _attempt=1, task_attempt=1, metadata=legacy)
    before = copy.deepcopy(task["metadata"])
    fact = lead_processing_fields(task=task, queued=True)["processing"]
    assert fact["choice"] == "" and fact["withheld"] == "fast" and fact["resolved"] != "fast"
    assert task["metadata"] == before
    if place == []:
        assert _bind(host).status_code == 409
    wrong = _codex_condition(chosen_on=None if place == [] else [])
    assert _restore(host, expected=wrong).json()["reason_code"] == "model_choice_changed"
    assert _restore(host, expected=_codex_condition(chosen_on=place)).status_code == 200


def _start_fast(host):
    return running(host, _attempt=1, task_attempt=1,
                   metadata={"lead": {"source": "main"}, "processing": {"source": "room", "tier": "fast"}})


@pytest.mark.parametrize("job", ["confirmed_dead_worker", "terminal_file_recovery", "another_slot"])
def test_bulk_skips_a_running_attempt_already_with_the_reaper(host, monkeypatch, mail, job):
    from supervisor import worker_health
    from tests._worker_recovery_helpers import _make_worker

    root, q, workers, _ = host
    task = _start_fast(host)
    meta = q.RUNNING["work"]
    meta["worker_id"] = 0
    if job == "another_slot":
        workers.WORKERS[0] = _make_worker(busy_task_id="work", alive=True, exitcode=None)
        workers.WORKERS[1] = SimpleNamespace(busy_task_id="work", reaping=True)
        assert act(host, "processing", processing="standard", if_current=_if_current()).status_code == 200
        assert len(mail) == 1
        return
    slot = workers.WORKERS[0] = _make_worker(busy_task_id="work", exitcode=1)
    jobs = []
    monkeypatch.setattr(worker_health, "_DEATHS_RECORDED", {})
    monkeypatch.setattr(worker_health, "_STOP_HANDOFFS", {})
    monkeypatch.setattr(q, "_ensure_reaper_started", lambda: None)
    monkeypatch.setattr(q, "_reap_queue", SimpleNamespace(put=jobs.append))
    if job == "confirmed_dead_worker":
        with q._queue_lock:
            worker_health._ensure_workers_healthy_locked(q)
        assert slot.reaping and slot.busy_task_id == "work"
    else:
        assert worker_health.enqueue_terminal_file_recovery(workers, {"task_id": "work"}, task)
        assert meta["_terminal_file_recovery"]["attempt"] == 1 and not slot.reaping
    assert [item["kind"] for item in jobs] == [job] and q.RUNNING["work"] is meta
    before = load_task_result(root, "work")
    assert before["status"] == "running"
    for action, fields in (("set", {"model": B}), ("processing", {"processing": "standard"})):
        response = act(host, action, if_current=_if_current(), **fields)
        assert response.status_code == 409 and response.json()["reason_code"] == "task_held", response.text
    assert _restore(host).status_code == 409
    assert load_task_result(root, "work") == before and not mail and not q.PENDING
    assert tier(host, "standard").status_code == 200  # an explicit choice still belongs to the work


@pytest.mark.parametrize("gate", ["restart", "deployment", "stale_row", "stale_attempt", "unsent", "started"])
def test_pending_bulk_uses_the_dispatch_hold_for_this_launch(host, monkeypatch, mail, gate):
    from ouroboros import deployment_extensions, deployment_policy, server_restart
    from supervisor import worker_assignment

    root, q, _, _ = host
    task = q.enqueue_with_admission_receipt({"id": "work", "type": "task", "chat_id": 1, "metadata": {
        "lead": {"source": "main"}, "processing": {"source": "room", "tier": "fast"}}})
    assert q.PENDING[0] is task and load_task_result(root, "work")["host_admission"]["status"] == "accepted"
    monkeypatch.setattr(server_restart, "_AGENT_RESTART", {"status": "accepted"})
    monkeypatch.setattr(worker_assignment, "_COMMITTED_UNSENT", {})
    if gate == "started":
        with q._queue_lock:
            server_restart.note_started_restart_work(task)
    elif gate != "restart":
        task["admitted_dispatch"] = "possible"
        worker_assignment._COMMITTED_UNSENT["work"] = {
            "row": dict(task) if gate == "stale_row" else task, "attempt": 2 if gate == "stale_attempt" else 1}

    def requirements():
        assert not q._queue_lock._is_owned()  # checking a required extension can resolve its directory
        return (deployment_policy.RequiredExtension("missing", str(root / "missing"), "0" * 64),)

    monkeypatch.setattr(deployment_extensions, "when_unmet", lambda: "hold" if gate == "deployment" else "")
    monkeypatch.setattr(deployment_extensions, "required_extensions", requirements)
    expected = _if_current(attempt=None)
    response = act(host, "processing", processing="standard", if_current=expected)
    if gate in ("unsent", "started"):
        assert response.status_code == 200 and response.json()["applied"] == "at_start", response.text
    else:
        assert response.status_code == 409 and response.json()["reason_code"] == "task_held", response.text
        assert act(host, model=B, if_current=expected).status_code == 409
        assert "owner_processing" not in load_task_result(root, "work") and "owner_model" not in task
        assert _restore(host, expected=expected).status_code == 200 and task["metadata"]["processing"] == DEFAULT
        assert tier(host, "standard").status_code == 200
    assert q.PENDING == [task] and not mail


@pytest.mark.parametrize("kind", ["finalization_requested_at", "connection_wait", "consent_wait", "model_wait",
                                  "reviewer", "resolved", "old_attempt", "resumed", "resumed_again",
                                  "resumed_without_wait", "paused_again", "old_limit"])
def test_bulk_respects_the_authors_current_wait_only(host, mail, kind):
    task = _start_fast(host)
    root, _, workers, _ = host
    meta = workers.RUNNING["work"]
    if kind == "finalization_requested_at":
        meta[kind] = 1
    elif kind in ("connection_wait", "consent_wait"):
        meta["active_operation_leases"] = {"op": {"kind": kind, "task_attempt": 1, "until_ts": 10**10}}
    elif kind in ("resumed", "resumed_again", "resumed_without_wait", "paused_again"):
        write_task_result(root, "work", "running", owner_wait={"state": "retained", "wait_id": "nap"},
                          budget_pause={"pause_id": "first", "state": "resumed", "retained_owner_wait_id": "nap"})
        if kind != "resumed":
            pause = {"pause_id": "second", "state": "paused" if kind == "paused_again" else "resumed"}
            if kind == "resumed_again":
                pause["retained_owner_wait_id"] = "later"
            write_task_result(root, "work", "running", budget_pause=pause)
            row = load_task_result(root, "work")
            assert row["budget_pause"] == pause and row["owner_wait"] == {"state": "retained", "wait_id": "nap"}
    elif kind == "old_limit":
        write_task_result(root, "work", "running", resource_limit={"status": "paused_before_dispatch"})
    else:
        wait = {"task_attempt": 2 if kind == "old_attempt" else 1, "state": "resolved" if kind == "resolved" else "waiting"}
        if kind == "reviewer":
            wait["review_operation"] = {"slot_id": "s"}
        task["model_waits"] = {"w": wait}
    response = act(host, model=B, if_current=_if_current())
    if kind in ("reviewer", "resolved", "old_attempt", "resumed", "resumed_again", "resumed_without_wait", "old_limit"):
        assert response.status_code == 200, response.text
    else:
        assert response.status_code == 409 and response.json()["reason_code"] == "task_held", response.text
        assert not mail and "owner_model" not in load_task_result(root, "work")
        assert act(host, model=B).status_code == 200


@pytest.mark.parametrize("outcome", ["author_stop", "revision", None])
def test_bulk_skips_a_root_its_authors_ordinary_stop_has_sealed(host, mail, outcome):
    """The stop leaves only the root's seal. An open review, or work it returned, is still ordinary work."""
    root, q, workers, _ = host
    _start_fast(host)
    assert q.transition_acceptance_fence(action="begin", token="review", root_task_id="work")["status"] == "active"
    if outcome:
        q.transition_acceptance_fence(action="end", token="review", outcome=outcome)
    assert "finalization_requested_at" not in workers.RUNNING["work"]
    if outcome != "author_stop":
        assert act(host, model=B, if_current=_if_current()).status_code == 200
        return
    for action, fields in (("set", {"model": B}), ("processing", {"processing": "standard"})):
        response = act(host, action, if_current=_if_current(), **fields)
        assert response.status_code == 409 and response.json()["reason_code"] == "task_held", response.text
    row = load_task_result(root, "work")
    assert not mail and "owner_model" not in row and "owner_processing" not in row
    assert _restore(host).status_code == 200  # a passive return, for a later Continue
    assert act(host, model=B, request_id="mine").status_code == 200  # their own press
    assert q.ACCEPTANCE_FENCES["work"]["status"] == "sealed"


@pytest.mark.parametrize("reviewer", [False, True])
def test_bulk_sees_a_durable_author_wait_before_the_queue_event(host, mail, reviewer):
    from ouroboros.model_wait import TaskModelWait

    task = _start_fast(host)
    root, events = host[0], []
    waiter = TaskModelWait(task=dict(task), drive_root=root, event_queue=SimpleNamespace(put=events.append),
                           worker_slot_held=True)
    wait = {"wait_id": "w", "state": "waiting", "task_attempt": 1}
    if reviewer:
        wait["review_operation"] = {"slot_id": "review"}
    waiter._publish(wait)
    assert events[-1]["type"] == "task_model_wait" and not task.get("model_waits")
    assert load_task_result(root, "work")["model_waits"]["w"]["state"] == "waiting"
    response = act(host, model=B, if_current=_if_current())
    if reviewer:
        assert response.status_code == 200, response.text
    else:
        assert response.status_code == 409 and response.json()["reason_code"] == "task_held", response.text
        assert not mail and "owner_model" not in load_task_result(root, "work")


@pytest.mark.parametrize("where,waits", [("queue", ["w"]), ("queue", {"w": None}), ("queue", {"w": "waiting"}),
                                         ("saved", {"w": "waiting"})])
def test_a_damaged_wait_refuses_a_bulk_change_for_good(host, mail, where, waits):
    """Sending the same request again repairs no record: 409, never the endpoint's 503 for a passing fault."""
    from ouroboros.task_store import patch_document

    task = _start_fast(host)
    if where == "queue":
        task["model_waits"] = waits
    else:
        patch_document(host[0], "work", lambda row: {**row, "model_waits": waits})
        assert load_task_result(host[0], "work")["model_waits"] == waits
    for action, fields in (("set", {"model": B}), ("processing", {"processing": "standard"})):
        response = act(host, action, if_current=_if_current(), **fields)
        assert response.status_code == 409 and response.json()["reason_code"] == "model_control_unavailable", response.text
    row = load_task_result(host[0], "work")
    assert not mail and "owner_model" not in row and "owner_processing" not in row
    assert act(host, model=B, request_id="mine").status_code == 200  # their own press asks for no wait


@pytest.mark.parametrize("selected", ["current", "older", ""])
def test_bulk_respects_the_roots_selection_while_the_fence_holds_its_siblings(host, mail, selected):
    task = _start_fast(host)
    fences = host[1].BUDGET_ROOT_FENCES
    fences["work"] = {"status": "paused", "scope": "root", "fence_id": "current"}
    if selected:
        task["_resume_selection"] = {"fence_id": selected}
    response = act(host, "processing", processing="standard", if_current=_if_current())
    assert response.status_code == (200 if selected == "current" else 409), response.text
    assert bool(mail) == (selected == "current")
    assert fences["work"]["fence_id"] == "current"


def _hold_saved(host, physical, *, money=False):
    from ouroboros import working_checkpoint as wc
    from supervisor.events_budget import HOLD_SAVED_WORK, hold_budget_row
    from tests._budget_pause_exact_helpers import _loop_ctx

    root, _, workers, _ = host
    task = running(host, _attempt=physical or 1, task_attempt=physical,
                   execution_owner={"kind": "direct", "task_id": "work", "task_attempt": physical},
                   metadata={"lead": {"source": "main"}, "processing": {"source": "room", "tier": "fast"}})
    workers.RUNNING.pop("work")
    _, limit = _loop_ctx(root, "work", attempt=physical or 1)
    wc.save_round(limit, "ready")
    task["_attempt"] += 1
    assert wc.attach_recovery(root, task, source_task_id="work", from_attempt=physical or 1, cause="app_stop")
    if money:  # worker_assignment parks the returned queue row before the lane gets it
        task["_budget_pause"] = {"status": "paused_before_dispatch", "scope": "global", "continuation": "working",
                                 "physical_calls": 1, "replay_safe": False, "auto_resume": False}
        write_task_result(root, "work", "scheduled", resource_limit=task["_budget_pause"])
    else:
        hold_budget_row(task, reason=HOLD_SAVED_WORK, result_root=root)
    workers.PENDING.append(task)
    return task


@pytest.mark.parametrize("physical,money", [(0, False), (1, False), (3, False), (0, True), (1, True)])
def test_saved_work_restore_checks_the_physical_launch_outside_q(host, monkeypatch, mail, physical, money):
    from ouroboros import working_checkpoint as wc

    held = _hold_saved(host, physical, money=money)
    before = copy.deepcopy(held)
    read, calls = wc.recovery_source_for_task, []
    def observed(*args, **kwargs):
        assert not host[1]._queue_lock._is_owned()
        calls.append(1)
        return read(*args, **kwargs)
    monkeypatch.setattr(wc, "recovery_source_for_task", observed)
    expected = _if_current(attempt=physical)
    assert act(host, model=B, if_current=expected).status_code == 409
    response = _restore(host, expected=expected)
    assert response.status_code == 200 and response.json()["applied"] == "at_start", response.text
    assert calls and not mail and host[2].PENDING == [held]
    for key in ("_attempt", "_budget_pause" if money else "_budget_pause_hold", "_working_recovery"):
        assert held[key] == before[key]
    assert load_task_result(host[0], "work")["task_attempt"] == physical


@pytest.mark.parametrize("physical", [0, 1])
@pytest.mark.parametrize("launched", [False, True])
def test_second_quit_holds_the_unsent_seed_until_its_next_launch(host, mail, physical, launched):
    from ouroboros.task_store import patch_document
    from supervisor.restart_returns import hold_stopped_queue, queued_stopped_seed
    from supervisor.task_admission import prestart_returned_unsent

    root, _, workers, _ = host
    task = _start_fast(host)
    workers.RUNNING.pop("work")
    task.update(_is_direct_chat=True, admitted_dispatch="possible")
    patch_document(root, "work", lambda row: {**row, "task_attempt": physical,
                   "execution_owner": {"kind": "direct", "task_id": "work", "task_attempt": physical}})
    returned = queued_stopped_seed(task, {}, {"source_task_id": "work", "from_attempt": 1})
    workers.PENDING.append(returned)
    proof = prestart_returned_unsent(returned, load_task_result(root, "work"))
    assert proof["seed_return"]
    hold_stopped_queue(returned, root, "app_stop", proof=proof)
    if launched:
        patch_document(root, "work", lambda row: {**row, "admitted_dispatch_attempt": 2})
    response = _restore(host, expected=_if_current(attempt=physical))
    assert response.status_code == (409 if launched else 200), response.text
    assert ("owner_processing" in load_task_result(root, "work")) is not launched
    assert returned["_attempt"] == 2 and returned["_budget_pause_hold"] and not mail


@pytest.mark.parametrize("lane,door", [(True, "panic"), (False, "panic"), (False, "resume"),
                                       (False, "selection"), (False, "pause")])
@pytest.mark.parametrize("launched", [False, True])
def test_pre_body_return_expires_even_when_the_attempt_number_does_not_change(host, mail, lane, door, launched):
    from ouroboros.task_store import patch_document
    from supervisor.restart_returns import hold_stopped_queue
    from supervisor.task_admission import PRESTART_PROOF, prestart_returned_unsent

    root = host[0]
    task = queued(host, metadata={"lead": {"source": "main"}, "processing": {"source": "room", "tier": "fast"}})
    task.update(_attempt=1, _project_scope_none=True)
    pause = {"status": "paused_before_dispatch", "scope": "global", "replay_safe": True, "physical_calls": 0}
    if lane:
        task["_is_direct_chat"] = True
        pause.update(before_task_start=True, cause="owner_pause", task_attempt=1)
    else:
        task["admitted_dispatch"] = "possible"
        patch_document(root, "work", lambda row: {**row, "task_attempt": 1, "admitted_dispatch_attempt": 1,
                       "admitted_dispatch_mark": "first", "started_at": "2026-12-01T01:00:00Z"})
    task["_budget_pause"] = pause
    write_task_result(root, "work", "scheduled", resource_limit=pause)
    proof = prestart_returned_unsent(task, load_task_result(root, "work"))
    assert proof and "_working_recovery" not in task
    if door != "pause":
        task.pop("_budget_pause")
        if door == "selection":
            task["_resume_selection"] = {"fence_id": "selected"}
        else:
            task["budget_resumed_at"] = "2026-12-01T01:01:00Z"
        write_task_result(root, "work", "scheduled", resource_limit={"status": "resumed", PRESTART_PROOF: proof})
        if door == "panic":
            hold_stopped_queue(task, root, "panic", proof=proof)
    if launched:
        if door == "pause":
            task.pop("_budget_pause")  # the launch consumed the standing proof
            task["budget_resumed_at"] = "2026-12-01T01:01:00Z"
        patch_document(root, "work", lambda row: {**row, "started_at": "2026-12-01T01:02:00Z"})
    assert bool(prestart_returned_unsent(task, load_task_result(root, "work"))) is not launched
    before = copy.deepcopy(task)
    response = _restore(host, expected=_if_current(attempt=None if lane else 1))
    assert response.status_code == (409 if launched else 200), response.text
    assert ("owner_processing" in load_task_result(root, "work")) is not launched
    assert not mail and host[2].PENDING == [task] and not host[2].RUNNING
    for key in ("_attempt", "_budget_pause_hold", "_budget_pause", "budget_resumed_at", "_resume_selection"):
        assert task.get(key) == before.get(key)


@pytest.mark.parametrize("resumed", [False, True])
def test_moved_presence_restore_follows_the_first_owner_through_its_exact_park(host, mail, monkeypatch, resumed):
    from ouroboros import budget_pause as bp
    from ouroboros.control_actor import owner_door
    from ouroboros.gateway.projects import _owner_task_origin
    from ouroboros.projects_registry import bind_task_to_project
    from ouroboros.task_store import patch_document
    from supervisor.events import _handle_budget_pause
    from tests._budget_pause_exact_helpers import _pause, _supervisor_ctx
    from tests.test_presence_moved_lifecycle import PROJECT, _admit_lane_row, _seed_and_built
    from tests.test_presence_project_activity import _Bridge

    root, q, workers, _ = host
    monkeypatch.setattr("supervisor.message_bus._BRIDGE", _Bridge())
    _, turn = _seed_and_built(root)
    tid = turn["id"]
    turn.update(workspace_root=str(root / "place-folder"), workspace_mode="external")
    turn["metadata"].update(lead={"source": "main"}, processing={"source": "room", "tier": "fast"})
    _admit_lane_row(turn)
    owner = workers.RUNNING[tid]["task"]["_execution_owner"]
    assert owner["task_attempt"] == 0
    _, _, pause = _pause(root, monkeypatch, task_id=tid)
    bp.end_dispatch_fence(tid)
    patch_document(root, tid, lambda row: {**row, "metadata": turn["metadata"], "task_attempt": 0, "execution_owner": owner})
    bind_task_to_project(root, tid, PROJECT, origin=_owner_task_origin(root, tid))
    sup = _supervisor_ctx(root, workers, q, [], [])
    sup.publish_queue_snapshot = q.publish_queue_snapshot
    event = bp.pause_event(turn, pause)
    event.pop("worker_id")
    _handle_budget_pause(event, sup)
    if resumed:
        with owner_door("api_task_resume"):
            assert q.resume_budget_paused_task(tid)["ok"]
    parked, = workers.PENDING
    assert parked["_attempt"] == 1 and "_execution_owner" not in parked
    point = parked["_budget_pause_resume"] if resumed else parked["_budget_pause"]["checkpoint"]
    key = "grant_id" if resumed else "pause_id"
    with monkeypatch.context() as fault:
        fault.setitem(point, key, "other")
        assert _restore(host, tid, expected=_if_current(attempt=0)).status_code == 409
    assert _restore(host, tid, expected=_if_current(attempt=1)).status_code == 409
    before = bp.budget_pause_row(root, tid)
    response = _restore(host, tid, expected=_if_current(attempt=0))
    assert response.status_code == 200 and response.json()["applied"] == "at_start", response.text
    assert bp.budget_pause_row(root, tid) == before and workers.PENDING == [parked] and not mail
    assert load_task_result(root, tid)["metadata"]["processing"] == parked["metadata"]["processing"] == DEFAULT
    current = _if_current(attempt=0, source="default", tier="", processing_request="restore")
    if resumed:  # A dispatch can overtake the RUNNING mirror.
        patch_document(root, tid, lambda row: {**row, "admitted_dispatch_attempt": 1})
    else:  # Choosing Default again also invalidates this condition.
        assert tier(host, "", task_id=tid, request_id="again").status_code == 200
    late = _restore(host, tid, expected=current, source="room", processing="standard", request_id="late")
    assert late.status_code == 409 and not mail
    assert load_task_result(root, tid)["owner_processing"]["request_id"] == ("restore" if resumed else "again")


@pytest.mark.parametrize("cold", [False, True])
def test_first_direct_sleep_restore_keeps_the_same_saved_source(host, monkeypatch, mail, cold):
    from tests._budget_pause_exact_helpers import _save_warm_sleep, cold_park

    root, q, workers, _ = host
    task = running(host, _is_direct_chat=True, _attempt=1, task_attempt=0,
                   execution_owner={"task_id": "work", "kind": "direct", "task_attempt": 0},
                   metadata={"lead": {"source": "main"}, "processing": {"source": "room", "tier": "fast"}})
    if cold:
        cold_park(root, monkeypatch, workers, q, "work", wake_after_sec=3600)
        point = workers.PENDING[0]["_budget_pause"]["checkpoint"]
    else:  # The restart queue carries the native wait.
        point = task["_owner_wait_resume"] = _save_warm_sleep(root, "work")
        workers.RUNNING.pop("work")
        workers.PENDING.append(task)
    field = "budget_pause" if cold else "owner_wait"
    before = load_task_result(root, "work")[field]
    with monkeypatch.context() as fault:
        fault.setitem(point, "source_ref", {})
        assert _restore(host, expected=_if_current(attempt=0)).status_code == 409
    response = _restore(host, expected=_if_current(attempt=0))
    assert response.status_code == 200 and response.json()["applied"] == "at_start", response.text
    assert load_task_result(root, "work")[field] == before and not mail and not workers.RUNNING
    assert workers.PENDING[0]["metadata"]["processing"] == DEFAULT


@pytest.mark.parametrize("mirrored,mark", [(False, 1), (False, 2), (False, 3), (True, 2), (True, 3)])
def test_saved_work_restore_uses_the_last_receiver_of_a_relay(host, mail, mirrored, mark):
    from ouroboros import working_checkpoint as wc
    from ouroboros.task_store import patch_document
    from supervisor.task_admission import working_resume_refusal

    root = host[0]
    held = _hold_saved(host, 1)
    # The dispatch stamp precedes the RUNNING mirror. Attempt 2 stopped before saving newer bytes.
    patch_document(root, "work", lambda row: {**row, "admitted_dispatch_attempt": 2})
    if mirrored:
        patch_document(root, "work", lambda row: {**row, "task_attempt": 2,
                                                  "execution_owner": {**row["execution_owner"], "task_attempt": 2}})
    prior = dict(held)
    held["_attempt"] = 3
    assert wc.attach_recovery(root, held, source_task_id="work", from_attempt=2, cause="app_stop", prior_task=prior)
    assert held["_working_recovery"]["from_attempt"] == 1
    assert not working_resume_refusal(held, root)
    assert _restore(host, expected=_if_current(attempt=1 if mirrored else 2)).status_code == 409
    if mark != 2:
        patch_document(root, "work", lambda row: {**row, "admitted_dispatch_attempt": mark})
    physical = 2 if mirrored else 1
    response = _restore(host, expected=_if_current(attempt=physical))
    assert response.status_code == (200 if mark == 2 else 409), response.text
    row = load_task_result(root, "work")
    assert ("owner_processing" in row) == (mark == 2)
    assert row["task_attempt"] == row["execution_owner"]["task_attempt"] == physical
    assert not mail and held["_attempt"] == 3 and held["_budget_pause_hold"]


@pytest.mark.parametrize("changed", ["marker", "malformed", "running_mirror", "source", "queue", "owner"])
def test_saved_work_restore_rejects_stale_holds_even_with_a_matching_attempt(host, monkeypatch, mail, changed):
    from ouroboros import working_checkpoint as wc
    from ouroboros.task_store import patch_document

    physical = 0 if changed == "owner" else 1
    held = _hold_saved(host, physical)
    if changed in ("marker", "malformed"):
        patch_document(host[0], "work", lambda row: {**row, "admitted_dispatch_attempt": 2 if changed == "marker" else "2"})
    elif changed == "running_mirror":
        physical = 2
        patch_document(host[0], "work", lambda row: {**row, "task_attempt": 2})
    elif changed == "owner":
        patch_document(host[0], "work", lambda row: {**row, "execution_owner": {**row["execution_owner"], "task_id": "other"}})
    elif changed == "source":
        held["_working_recovery"]["source_ref"] = {}
    else:
        read = wc.recovery_source_for_task
        def replace(*args, **kwargs):
            source = read(*args, **kwargs)
            held["_working_recovery"]["source_ref"] = {}
            return source
        monkeypatch.setattr(wc, "recovery_source_for_task", replace)
    response = _restore(host, expected=_if_current(attempt=physical))
    assert response.status_code == 409, response.text
    assert not mail and "owner_processing" not in load_task_result(host[0], "work")


@pytest.mark.parametrize("fault", ["", "in_custody", "launched", "source", "no_checkpoint"])
@pytest.mark.parametrize("bind", [False, True])
def test_a_crash_retry_takes_a_restore_only_from_its_saved_unlaunched_work(host, mail, monkeypatch, fault, bind):
    """A dead worker's row stays ``interrupted`` while its retry waits in the queue."""
    from ouroboros import working_checkpoint as wc
    from ouroboros.task_store import patch_document
    from tests._budget_pause_exact_helpers import _loop_ctx
    from tests._worker_recovery_helpers import _crash

    root, q, workers, _ = host
    if bind:
        running(host, _attempt=1, task_attempt=1, metadata=_legacy_work())
        workers.RUNNING["work"]["lead"] = {"model": CODEX, "use_local": False, "basis": "room"}
    else:
        _start_fast(host)
    workers.RUNNING["work"]["worker_id"] = 0
    if fault != "no_checkpoint":
        wc.save_round(_loop_ctx(root, "work")[1], "ready")
    if fault == "in_custody":  # the crash writes this status before its retry reaches the queue
        write_task_result(root, "work", "interrupted")
    else:
        _crash(q, workers, monkeypatch, "work")
        retry, = workers.PENDING
        assert retry["_attempt"] == 2 and bool(retry.get("_working_recovery")) == (fault != "no_checkpoint")
    if fault == "launched":  # the dispatch mark precedes the RUNNING row
        patch_document(root, "work", lambda row: {**row, "admitted_dispatch_attempt": 2})
    elif fault == "source":
        retry["_working_recovery"]["source_ref"] = {}
    assert load_task_result(root, "work")["status"] == "interrupted"
    before = copy.deepcopy(workers.PENDING)
    assert act(host, model=B, if_current=_if_current()).status_code == 409  # never an ordinary bulk change
    response = _bind(host) if bind else _restore(host)
    row = load_task_result(root, "work")
    assert row["status"] == "interrupted" and not mail
    if fault:
        assert response.status_code == 409, response.text
        assert "owner_processing" not in row and workers.PENDING == before
        return
    assert response.status_code == 200 and response.json()["applied"] == "at_start", response.text
    if bind:
        bound = {"source": "room", "bound_tier": "fast", "chosen_on": [CODEX, False]}
        assert row["metadata"]["processing"] == retry["metadata"]["processing"] == bound
        assert _bind(host).json() == response.json()
        after = _codex_condition(processing_request_id="bind", chosen_on=[CODEX, False])
        assert _restore(host, expected=after).status_code == 200
        row = load_task_result(root, "work")
        assert not mail and row["status"] == "interrupted"
    assert row["metadata"]["processing"] == retry["metadata"]["processing"] == DEFAULT
    assert (retry["_attempt"], retry["_working_recovery"]) == (2, before[0]["_working_recovery"])


@pytest.mark.parametrize("fault", ["none", "foreign_source", "missing_link", "launched"])
def test_timeout_retry_with_a_new_id_requires_its_own_unlaunched_return(host, mail, fault):
    from ouroboros import working_checkpoint as wc
    from ouroboros.task_store import patch_document
    from supervisor.task_admission import record_project_dispatch_possible
    from tests._budget_pause_exact_helpers import _loop_ctx
    from tests._silence_reaper_support import historical_successor

    root, q, _, _ = host
    original = running(host, _attempt=3, task_attempt=3, delegation_role="root", admitted_dispatch_attempt=3)
    assert wc.save_round(_loop_ctx(root, "work", attempt=3)[1], "post_batch")
    q.RUNNING.clear()
    retry = historical_successor(original, 3, "work-retry")
    assert retry["_attempt"] == 4 and "task_attempt" not in load_task_result(root, "work-retry")
    assert tier(host, "fast", request_id="card", task_id="work-retry", shown=A).status_code == 200
    expected = _if_current(attempt=None, source="owner", processing_request="card")
    expected["chosen_on"] = [A, False]
    if fault == "foreign_source":
        write_task_result(root, "other", "running", task_attempt=3)
        assert wc.save_round(_loop_ctx(root, "other", attempt=3)[1], "post_batch")
        retry.update(original_task_id="other", timeout_retry_from="other")
        assert wc.attach_recovery(root, retry, source_task_id="other", from_attempt=3, cause="idle_timeout")
        assert wc.recovery_source_for_task(root, retry)["task_id"] == "other"  # valid bytes, wrong predecessor
    elif fault == "missing_link":
        patch_document(root, "work", lambda row: {**row, "retry_task_id": "", "superseded_by": ""})
    elif fault == "launched":
        assert record_project_dispatch_possible(retry)
        assert load_task_result(root, "work-retry")["admitted_dispatch_attempt"] == 4
    before = load_task_result(root, "work-retry")
    assert _restore(host, "work-retry", expected={**expected, "task_attempt": 4}).status_code == 409
    assert act(host, model=B, task_id="work-retry", if_current=expected).status_code == 409
    response = _restore(host, "work-retry", expected=expected)
    after = load_task_result(root, "work-retry")
    assert not mail and q.PENDING == [retry] and not q.RUNNING and retry["_attempt"] == 4
    if fault != "none":
        assert response.status_code == 409 and after == before and retry["metadata"]["processing"] == _api_fast()
    else:
        assert response.status_code == 200 and response.json()["applied"] == "at_start", response.text
        assert after["metadata"]["processing"] == retry["metadata"]["processing"] == DEFAULT
        assert "task_attempt" not in after and after["timeout_retry_from"] == "work"


def _direct_crash_retry(host, monkeypatch, *, bind=False):
    """Let the lane publish its retry while the replacement slot is still booting. Both inboxes are lists."""
    from ouroboros.agent import OuroborosAgent
    from ouroboros.working_checkpoint import save_round
    from supervisor import conversation_lane as lane, inline_carrier
    from tests._budget_pause_exact_helpers import _loop_ctx
    from tests._worker_recovery_helpers import _crash
    from tests.conversation_carrier_support import dispatched_tasks, install_lane_spare

    root, q, workers, _ = host
    monkeypatch.setattr(inline_carrier, "start_inline_turn", lambda *a, **kw: pytest.fail("unexpected inline turn"))
    slot = install_lane_spare(workers, 0)
    task = {"id": "work", "type": "task", "chat_id": 1, "_is_direct_chat": True,
            "metadata": {"lead": {"source": "main"}, "processing": {"source": "room", "tier": "fast"}}}
    if bind:
        task["metadata"] = _legacy_work()
    with q._queue_lock:
        first = lane.admit_turn(task, chat_id=1)
    lane.dispatch_admitted_turn(first)
    dispatched, = dispatched_tasks(slot)
    agent = SimpleNamespace(env=SimpleNamespace(drive_root=root, budget_drive_root=root))
    assert OuroborosAgent._persist_running_record(agent, dispatched)
    ctx, limit = _loop_ctx(root, "work", direct=True, attempt=0)
    ctx.task_metadata = copy.deepcopy(dispatched["metadata"])
    assert save_round(limit, "ready")
    spare = install_lane_spare(workers)
    spare.booting = spare.reaping = True
    _crash(q, workers, monkeypatch, "work")
    retry = workers.RUNNING["work"]
    assert retry is not first and retry["worker_id"] is None and "_unpublished" not in retry and not workers.PENDING
    assert retry["attempt"] == retry["task"]["_attempt"] == 2 and retry["task"]["_working_recovery"]["from_attempt"] == 1
    stored = load_task_result(root, "work")
    assert stored["status"] == "interrupted" and stored["task_attempt"] == stored["execution_owner"]["task_attempt"] == 0
    spare.booting = spare.reaping = False
    return retry, spare


@pytest.mark.parametrize("bind", [False, True])
def test_direct_crash_restore_reaches_the_next_carrier_without_waking_it(host, mail, monkeypatch, bind):
    from supervisor.conversation_lane import dispatch_admitted_turn
    from tests.conversation_carrier_support import dispatched_tasks

    retry, spare = _direct_crash_retry(host, monkeypatch, bind=bind)
    task = retry["task"]
    saved = copy.deepcopy(task["_working_recovery"])
    expected = _codex_condition(task_attempt=0) if bind else _if_current(attempt=0)
    for ordinal in (1, 2):  # neither the checkpoint nor the next launch is the recorded physical attempt
        assert (_bind if bind else _restore)(host, expected={**expected, "task_attempt": ordinal}).status_code == 409
    assert act(host, "processing", processing="standard", if_current=expected).status_code == 409
    assert "owner_processing" not in load_task_result(host[0], "work")
    if bind:
        bound = _bind(host, expected=expected)
        assert bound.status_code == 200 and bound.json()["applied"] == "at_start", bound.text
        assert task_processing_preference(task, route=(CODEX, False, "")) == "fast"
        assert task_processing_preference(task, route=(A, False, "")) == ""
        assert not mail and not spare.in_q
        expected = {**expected, "processing_request_id": "bind", "chosen_on": [CODEX, False]}
    response = _restore(host, expected=expected)
    assert response.status_code == 200 and response.json()["applied"] == "at_start", response.text
    stored = load_task_result(host[0], "work")
    assert stored["status"] == "interrupted" and stored["task_attempt"] == 0 and "ending" not in stored["owner_processing"]
    assert stored["metadata"]["processing"] == task["metadata"]["processing"] == DEFAULT
    assert retry["worker_id"] is None and not mail and not spare.in_q
    dispatch_admitted_turn(retry)
    sent, = dispatched_tasks(spare)
    assert sent["id"] == "work" and sent["_attempt"] == 2 and sent["_working_recovery"] == saved
    assert sent["owner_processing"] == stored["owner_processing"] and sent["metadata"]["processing"] == DEFAULT
    assert task_processing_preference(sent) == ""
    assert _restore(host, expected=expected).json() == response.json() and not mail


def test_direct_crash_restore_survives_dispatch_before_the_queue_mirror(host, mail, monkeypatch):
    from ouroboros import task_store
    from ouroboros.agent import OuroborosAgent
    from supervisor.conversation_lane import dispatch_admitted_turn
    from tests.conversation_carrier_support import dispatched_tasks

    retry, spare = _direct_crash_retry(host, monkeypatch)
    root, patch = host[0], task_store.patch_document

    def handoff(*args, **kwargs):
        stored = patch(*args, **kwargs)
        dispatch_admitted_turn(retry)
        return stored

    with monkeypatch.context() as during:
        during.setattr(task_store, "patch_document", handoff)
        response = _restore(host, expected=_if_current(attempt=0))
    assert response.status_code == 200 and response.json()["applied"] == "at_start" and not mail
    sent, = dispatched_tasks(spare)
    assert sent["metadata"]["processing"]["tier"] == "fast" and retry["task"]["metadata"]["processing"] == DEFAULT
    agent = SimpleNamespace(env=SimpleNamespace(drive_root=root, budget_drive_root=root))
    assert OuroborosAgent._persist_running_record(agent, sent)
    ctx = SimpleNamespace(task_id=sent["id"], drive_root=root, task_metadata=sent["metadata"])
    owner_model.restore_current(ctx)
    assert ctx.task_metadata["processing"] == DEFAULT and ctx._owner_processing_applied_id == "restore"


@pytest.mark.parametrize("change", ["locator", "dispatch", "reservation", "_inline_bind", "_unpublished",
                                    "_placement_retry", "hold"])
def test_direct_crash_restore_rechecks_the_awaiting_turn_after_reading_its_source(host, mail, monkeypatch, change):
    from ouroboros import working_checkpoint as wc
    from supervisor.conversation_lane import dispatch_admitted_turn

    retry, spare = _direct_crash_retry(host, monkeypatch)
    task, read, checked = retry["task"], wc.recovery_source_for_task, []
    before = load_task_result(host[0], "work")

    def race(*args, **kwargs):
        assert not host[1]._queue_lock._is_owned()
        state = read(*args, **kwargs)
        checked.append(state["task_id"])
        if change == "dispatch":
            dispatch_admitted_turn(retry)  # same task object, now really handed to a slot
        else:
            with host[1]._queue_lock:
                if change == "locator":
                    task["_working_recovery"]["source_ref"].clear()
                elif change == "reservation":
                    monkeypatch.setitem(host[1].ADMISSION_RESERVATIONS, "work", "another-admission")
                elif change == "hold":
                    task["_budget_pause_hold"] = {"reason": "owner"}
                else:
                    retry[change] = True
        return state

    monkeypatch.setattr(wc, "recovery_source_for_task", race)
    response = _restore(host, expected=_if_current(attempt=0))
    assert response.status_code == 409 and checked == ["work"], response.text
    assert (retry["worker_id"] == spare.wid) == bool(spare.in_q) == (change == "dispatch")
    assert not mail and "owner_processing" not in task and load_task_result(host[0], "work") == before


@pytest.mark.parametrize("media_first,conditional", [(True, False), (True, True), (False, True)])
def test_media_only_and_primary_changes_have_different_replay_intent(host, monkeypatch, media_first, conditional):
    from ouroboros import remote_recipients
    from ouroboros.gateway import task_model

    running(host, _attempt=1, task_attempt=1,
            metadata={"lead": {"source": "room", "model": A, "use_local": False},
                      "processing": {"source": "room", "tier": "fast"}})
    monkeypatch.setattr(remote_recipients, "verify_work_recipient", lambda recipient, *a, **kw: recipient)
    media = {"recipient_confirmation": {"media_scope": "work", "fingerprint": "a" * 32}}
    fields = {"model": A, **({"if_current": _if_current()} if conditional else {})}
    if media_first:
        monkeypatch.setattr(task_model, "_confirmed", lambda *_: ({"purpose": "work", "media_only": True, "media": False}, None))
    first = {**fields, **(media if media_first else {})}
    response = act(host, **first)
    assert response.status_code == 200, response.text
    monkeypatch.setattr(task_model, "_confirmed", lambda *_: pytest.fail("judged a recorded id again"))
    assert act(host, **first).json() == response.json()
    conflict = act(host, **fields, **({} if media_first else media))
    assert conflict.status_code == 409 and conflict.json()["reason_code"] == "model_request_conflict", conflict.text
    if media_first:
        assert "request_id" not in load_task_result(host[0], "work")["owner_model"]
        restored = _restore(host)
        assert restored.status_code == 200, restored.text


def test_receipts_without_a_primary_must_all_be_media_only(host, mail):
    _start_fast(host)
    from ouroboros.task_store import patch_document

    control = {"receipts": {"files": {"ok": True, "task_id": "work"}}}
    patch_document(host[0], "work", lambda row: {**row, "owner_model": control})
    response = _restore(host)
    assert response.status_code == 409 and response.json()["reason_code"] == "model_control_unavailable"
    assert not mail


@pytest.mark.parametrize("damaged", [
    {"owner_model": None}, {"owner_processing": []}, {"owner_model": {"receipts": None}},
    {"owner_processing": {"receipts": {"restore": None}}}, {"owner_model": {"receipts": {"restore": False}}},
    {"metadata": {"processing": FAST, "lead": {"source": "main"}}, "continuation_admission": {"binding": []}},
])
def test_a_damaged_control_is_neither_a_missing_act_nor_a_replay(host, mail, damaged):
    from ouroboros.task_store import patch_document

    _start_fast(host)
    before = patch_document(host[0], "work", lambda row: {**row, **damaged})
    expected = _if_current(source="owner" if "metadata" in damaged else "room")
    response = _restore(host, expected=expected)
    assert response.status_code == 409 and response.json()["reason_code"] == "model_control_unavailable"
    assert not mail and load_task_result(host[0], "work") == before


@pytest.mark.parametrize("action", ["processing", "set"])
def test_one_explicit_press_retries_contention_after_releasing_the_write(host, mail, monkeypatch, action):
    from ouroboros import cancel_intents, task_store

    _start_fast(host)
    lock = cancel_intents.cancellation_projection_lock
    attempts, sleeps = [], []
    def busy_once(root, *, wait):
        attempts.append(wait)
        if len(attempts) == 1:
            error = TimeoutError("busy")
            error.reason = "contention"
            raise error
        return lock(root, wait=wait)
    def rest(delay):
        assert not host[1]._queue_lock._is_owned()
        # A separate write can land here and must survive the retry.
        task_store.patch_document(host[0], "work", lambda row: {**row, "note": "during retry"})
        sleeps.append(delay)
    monkeypatch.setattr(cancel_intents, "cancellation_projection_lock", busy_once)
    monkeypatch.setattr(owner_model, "time", SimpleNamespace(sleep=rest))
    fields = {"processing": "economy"} if action == "processing" else {"model": B}
    response = act(host, action, **fields)
    assert response.status_code == 200 and attempts == [False, False] and len(sleeps) == 1
    assert load_task_result(host[0], "work")["note"] == "during retry" and len(mail) == 1


@pytest.mark.parametrize("lock", ["queue", "cancel"])
def test_model_write_does_not_wait_in_the_transaction(host, mail, monkeypatch, lock):
    from ouroboros import cancel_intents, task_store

    _start_fast(host)
    root, q, _, _ = host
    attempts = []
    class Busy:
        def acquire(self, blocking=True):
            attempts.append(blocking)
            return False
    def cancel(*args, wait=True):
        attempts.append(wait)
        error = TimeoutError("busy")
        error.reason = "contention"
        raise error
    patch = task_store.patch_document
    def race(root, task_id, mutate, *, last_word):
        def contended(*args):
            with monkeypatch.context() as busy:
                if lock == "queue":
                    busy.setattr(q, "_queue_lock", Busy())
                else:
                    busy.setattr(cancel_intents, "cancellation_projection_lock", cancel)
                return last_word(*args)
        return patch(root, task_id, mutate, last_word=contended)
    with monkeypatch.context() as blocked:
        blocked.setattr(task_store, "patch_document", race)
        response = _restore(host)
    assert attempts == [False]
    assert response.status_code == 503 and response.json()["reason_code"] == "model_control_busy", response.text
    assert "owner_processing" not in load_task_result(root, "work") and not mail
    assert _restore(host).status_code == 200


def test_model_change_reports_unreadable_state_without_disclosing_the_path(host, monkeypatch, mail):
    from ouroboros import task_results

    _start_fast(host)
    def unreadable(*a, **kw):
        raise OSError("private/task/record")
    monkeypatch.setattr(task_results, "load_task_result", unreadable)
    response = act(host, model=B, if_current=_if_current())
    assert response.status_code == 503 and "private" not in response.text and not mail
    assert response.json()["task_id"] == "work" and response.json()["reason_code"] == "model_control_unavailable"


def test_older_copies_cannot_substitute_a_damaged_continuation():
    for key in ("continued_by", "continuation_admission"):
        earlier = {key: {"request_id": "prior"}}
        for damaged in ({}, None):
            assert owner_model.preserve_carrier({key: damaged}, earlier)[key] == damaged
        assert owner_model.preserve_carrier({}, earlier)[key] == earlier[key]


@pytest.mark.parametrize("first", ["set", "processing"])
@pytest.mark.parametrize("conditional_first", [True, False])
def test_adding_or_dropping_a_condition_conflicts_across_both_controls(host, mail, monkeypatch, first, conditional_first):
    from ouroboros import remote_recipients

    _start_fast(host)
    condition = {"if_current": _if_current()}
    fields = {"model": B} if first == "set" else {"processing": "standard"}
    original = {**fields, **(condition if conditional_first else {})}
    receipt = act(host, first, **original)
    assert receipt.status_code == 200, receipt.text
    stored, sent = load_task_result(host[0], "work"), len(mail)
    monkeypatch.setattr(remote_recipients, "judge_work_switch", lambda *a, **kw: pytest.fail("asked again"))
    for retry, changed in (("set", {"model": C}), ("processing", {"processing": "economy"})):
        answer = act(host, retry, **changed, **({} if conditional_first else condition))
        assert answer.status_code == 409 and answer.json()["reason_code"] == "model_request_conflict", answer.text
    assert load_task_result(host[0], "work") == stored and len(mail) == sent
    assert act(host, first, **original).json() == receipt.json()


def test_ordinary_model_and_tier_presses_can_still_share_an_id(host):
    _start_fast(host)
    speed = act(host, "processing", processing="standard")
    model = act(host, model=B)
    assert speed.status_code == model.status_code == 200
    assert act(host, "processing", processing="economy").json() == speed.json()
    assert act(host, model=C).json() == model.json()
    row = load_task_result(host[0], "work")
    assert row["metadata"]["lead"]["model"] == B and row["metadata"]["processing"]["tier"] == "standard"


def test_saved_continue_correction_binds_its_id_even_without_a_live_row(host):
    from tests._owner_continue_helpers import _interrupted

    _interrupted(host[0], task_attempt=1, metadata={"lead": {"source": "main"},
                                                  "processing": {"source": "room", "tier": "fast"}})
    receipt = _restore(host, "pred-1")
    assert receipt.status_code == 200 and receipt.json()["applied"] == "on_continue"
    stored = load_task_result(host[0], "pred-1")
    for changed in ({"action": "set", "model": B}, {"action": "processing", "processing": "economy"}):
        for condition in ({}, {"if_current": _if_current()}):
            response = act(host, request_id="restore", task_id="pred-1", **changed, **condition)
            assert response.status_code == 409 and response.json()["reason_code"] == "model_request_conflict"
    assert _restore(host, "pred-1").json() == receipt.json()
    assert load_task_result(host[0], "pred-1") == stored


def test_same_tier_confirmation_then_restore_before_continue_replays_both_acts(host, mail):
    from supervisor.continuation_admission import admit_continuation
    from tests._owner_continue_helpers import NONCE, _interrupted

    root, q, _, _ = host
    _interrupted(root, task_attempt=1, metadata={"lead": {"source": "main"}, "processing": ROOM_ECONOMY})
    prior = _if_current(tier="economy")
    confirm = dict(expected=prior, source="room", processing="economy", request_id="confirm")
    first = _restore(host, "pred-1", **confirm)
    assert first.json()["applied"] == "on_continue"
    assert _restore(host, "pred-1", expected=prior).json()["reason_code"] == "model_choice_changed"
    expected = {**prior, "processing_request_id": "confirm"}
    second = _restore(host, "pred-1", expected=expected)
    assert second.json()["applied"] == "on_continue" and not q.PENDING
    saved = load_task_result(root, "pred-1")
    assert saved["metadata"]["processing"] == DEFAULT and "continue_processing" not in saved
    control = saved["owner_processing"]
    assert control["ending"] == {"request_id": None, "processing": ROOM_ECONOMY}
    assert control["request_id"] == "restore" and set(control["receipts"]) == {"confirm", "restore"}
    assert _restore(host, "pred-1", **confirm).json() == first.json()
    assert _restore(host, "pred-1", expected=expected).json() == second.json()
    assert not mail and load_task_result(root, "pred-1") == saved
    assert admit_continuation("pred-1", action_nonce=NONCE)["ok"]
    assert q.PENDING[0]["metadata"]["processing"] == DEFAULT and "owner_processing" not in q.PENDING[0]


@pytest.mark.parametrize("action", ["set", "processing"])
def test_conditional_act_compares_the_actual_decision_and_attempt_at_the_write(host, monkeypatch, action):
    from ouroboros import task_store

    _start_fast(host)
    fields = {"model": B} if action == "set" else {"processing": "standard"}
    patch = task_store.patch_document
    def competing_write(*args, **kwargs):
        assert not host[1]._queue_lock._is_owned()
        monkeypatch.setattr(task_store, "patch_document", patch)
        patch(host[0], "work", lambda row: {**row, "owner_pause": {"state": "requested"}})
        return patch(*args, **kwargs)
    monkeypatch.setattr(task_store, "patch_document", competing_write)
    response = act(host, action, if_current=_if_current(), **fields)
    assert response.status_code == 409 and response.json()["reason_code"] == "task_held", response.text
    row = load_task_result(host[0], "work")
    assert "owner_processing" not in row and "owner_model" not in row
    assert act(host, action, **fields).status_code == 200, "an explicit choice still reaches this held work"


def test_passive_restore_of_a_warm_sleep_reaches_the_real_drain_without_ending_the_wait(host, monkeypatch):
    from ouroboros import delegate_supervision, model_sleep
    from tests._budget_pause_exact_helpers import _save_warm_sleep

    task = _start_fast(host)
    tools, ctx = turn(host, monkeypatch, task["metadata"])
    ctx.drive_root, ctx._loop_mailbox_seen_ids = host[0], set()
    wait = _save_warm_sleep(host[0], "work")
    assert act(host, "processing", processing="", if_current=_if_current()).status_code == 409
    result = _restore(host, source="room", processing="economy")
    assert result.status_code == 200, result.text
    assert result.json()["processing"]["source"] == "room"
    row = load_task_result(host[0], "work")
    assert row["owner_wait"] == wait and row["metadata"]["processing"] == task["metadata"]["processing"] == ROOM_ECONOMY
    assert model_sleep.wake_reason(ctx, {"any_mail": True}) == ""
    assert not delegate_supervision._addressed_wakes(ctx, {})
    assert owner_wait.classify_wake(owner_wait._wait_entries(ctx), "question") == "unknown"
    drain_and_apply(host, tools, ctx)
    assert ctx.task_metadata["processing"] == ROOM_ECONOMY
    assert "room" in ctx._owner_processing_notice


@pytest.mark.parametrize("seeded", [False, True], ids=["queue_only", "control_seed"])
def test_a_prepared_continue_must_publish_before_a_restore_can_follow_it(host, monkeypatch, mail, seeded):
    from supervisor.continuation_admission import admit_continuation
    from tests._owner_continue_helpers import NONCE, _interrupted

    root, q, _workers, _client = host
    _interrupted(root, task_attempt=1, metadata={"lead": {"source": "main"},
                                              "processing": {"source": "room", "tier": "fast"}})
    before = load_task_result(root, "pred-1")
    publish, seen = q.publish_queue_snapshot, []
    def interrupt(reason):
        if reason == "owner_continue_admitted":
            assert q.PENDING[0]["_continuation_prepared"]
            if seeded:
                seed = q.ensure_control_task_result(q.PENDING[0]["id"])
                assert seed["metadata"]["processing"]["tier"] == "fast"
            response = _restore(host, "pred-1")
            assert response.status_code == 503 and response.json()["reason_code"] == "continuation_unconfirmed"
            assert "successor_task_id" not in response.json()
            seen.append(response.json())
        return publish(reason=reason)
    monkeypatch.setattr(q, "publish_queue_snapshot", interrupt)
    answer = admit_continuation("pred-1", action_nonce=NONCE)
    assert answer["ok"] and len(seen) == 1
    successor = answer["successor_task_id"]
    assert load_task_result(root, successor)["metadata"]["processing"] == q.PENDING[0]["metadata"]["processing"] == before["metadata"]["processing"]
    prior = load_task_result(root, "pred-1")
    assert prior["metadata"] == before["metadata"] and "owner_processing" not in prior
    assert _restore(host, "pred-1").json()["successor_task_id"] == successor and not mail


def test_conditional_contract_and_stale_or_partial_choices(host, mail):
    from ouroboros.gateway.schema import contract_document

    contract = contract_document()
    request = contract["schemas"]["TaskModelRequest"]
    assert set(request["properties"]["if_current"]["required"]) == _if_current().keys()
    optional = {"restore_source", "if_current", "bind_existing", "if_target"}
    assert optional <= request["properties"].keys() and optional.isdisjoint(request["required"])
    assert "chosen_on" in request["properties"]["if_current"]["properties"]
    _start_fast(host)
    for fields in ({"restore_source": "default"}, {"if_current": {"model": A}},
                   {"if_current": {**_if_current(), "use_local": 1}},
                   {"if_current": {**_if_current(), "task_attempt": True}},
                   {"if_current": {**_if_current(), "unknown": True}},
                   {"if_current": _if_current(), "restore_source": "owner"}):
        assert act(host, "processing", processing="", **fields).status_code == 400
    assert _restore(host, source="owner", processing="fast").status_code == 400
    for changed in ({"tier": "standard"}, {"source": "owner"}, {"model": B}, {"use_local": True},
                    {"task_attempt": 2}, {"model_request_id": "absent"}, {"processing_request_id": "absent"}):
        response = _restore(host, expected={**_if_current(), **changed})
        assert response.status_code == 409 and response.json()["reason_code"] == "model_choice_changed"
    assert not mail and "owner_processing" not in load_task_result(host[0], "work")


def test_conditional_attempt_uses_a_direct_turns_physical_zero_and_an_unstarted_roots_absence(host, mail):
    from starlette.routing import Route
    from ouroboros.agent import OuroborosAgent
    from ouroboros.gateway.tasks import api_task_get
    from supervisor.conversation_lane import admit_turn

    root, q, _, client = host
    client.app.routes.append(Route("/api/tasks/{task_id}", api_task_get))
    metadata = {"lead": {"source": "main"}, "processing": {"source": "room", "tier": "fast"}}
    task = {"id": "turn", "type": "task", "chat_id": 1, "_is_direct_chat": True, "metadata": metadata}
    with q._queue_lock:
        meta = admit_turn(task, chat_id=1, standalone_host=True)
    agent = SimpleNamespace(env=SimpleNamespace(drive_root=root, budget_drive_root=root))
    assert OuroborosAgent._persist_running_record(agent, task)
    direct = client.get("/api/tasks/turn").json()
    assert direct["task_attempt"] == direct["execution_owner"]["task_attempt"] == 0 and meta["attempt"] == 1
    assert _restore(host, "turn", expected=_if_current(attempt=0)).status_code == 409  # awaiting a carrier
    meta["worker_id"] = 3
    assert _restore(host, "turn").status_code == 409  # queue ordinal
    assert _restore(host, "turn", expected=_if_current(attempt=direct["task_attempt"])).status_code == 200
    assert len(mail) == 1
    pending = q.enqueue_with_admission_receipt({"id": "future", "type": "task", "chat_id": 1, "metadata": metadata})
    future = client.get("/api/tasks/future").json()
    assert future["status"] == "scheduled" and "task_attempt" not in future and pending["_attempt"] == 1
    for response in (act(host, model=B, task_id="future", if_current=_if_current()), _restore(host, "future")):
        assert response.status_code == 409 and response.json()["reason_code"] == "model_choice_changed", response.text
    assert "owner_model" not in pending and "owner_processing" not in load_task_result(root, "future")
    assert _restore(host, "future", expected=_if_current(attempt=None)).json()["applied"] == "at_start"
    assert len(mail) == 1 and q.PENDING[0]["metadata"]["processing"] == DEFAULT


def test_hurry_card_cannot_stand_in_for_the_api_admission_receipt(host, monkeypatch, mail):
    from starlette.requests import Request
    from starlette.routing import Route
    from ouroboros.gateway.tasks import _create_task_from_body, api_task_hurry

    root, q, workers, client = host
    workers.WORKERS[0] = SimpleNamespace(busy_task_id=None, reaping=False)
    client.app.routes.append(Route("/api/tasks/{task_id}/hurry", api_task_hurry, methods=["POST"]))
    expected = _if_current(source="default", tier="")
    publish, responses = q.publish_queue_snapshot, []

    def before_receipt(reason):
        if reason == "api_task_create":
            assert "work" not in q.ADMISSION_RESERVATIONS
            assert client.post("/api/tasks/work/hurry", json={"request_id": "hurry"}).status_code == 200
            seed = load_task_result(root, "work")
            assert seed["status"] == "scheduled" and seed["task_attempt"] == 1 and "api_admission" not in seed
            responses.append(act(host, "processing", processing="fast", if_target=_token(A), if_current=expected))
        return publish(reason=reason)

    with monkeypatch.context() as racing:
        racing.setattr(q, "publish_queue_snapshot", before_receipt)
        created = _create_task_from_body(Request({"type": "http", "app": client.app}),
                                         {"task_id": "work", "description": "A report", "source": "custom"})
    assert created.status_code == 200, created.body
    task, = q.PENDING
    row = load_task_result(root, "work")
    assert row["api_admission"] == {"status": "accepted", "token": task["_admission_owner_token"]}
    sent = list(mail)
    with monkeypatch.context() as changed:
        changed.setitem(task, "_admission_owner_token", "another")
        responses.append(act(host, "processing", processing="fast", if_target=_token(A), if_current=expected))
    assert len(responses) == 2
    for refused in responses:
        assert refused.status_code == 409 and refused.json()["reason_code"] == "model_control_unavailable", refused.text
    assert load_task_result(root, "work") == row and "owner_processing" not in row and "owner_processing" not in task
    assert act(host, "processing", processing="fast", if_target=_token(A), if_current={**expected, "task_attempt": None}).status_code == 409
    response = act(host, "processing", processing="fast", if_target=_token(A), if_current=expected)
    assert response.status_code == 200 and response.json()["applied"] == "at_start", response.text
    assert task["metadata"]["processing"] == _api_fast() and mail == sent


def test_bulk_compares_a_followed_primary_on_one_settings_read(host, monkeypatch, mail):
    """A local, then B remote. A remote never held, even if a save separates the two key reads."""
    _start_fast(host)
    save_owner({"OUROBOROS_MODEL": A, "USE_LOCAL_MAIN": True})
    assert route_choice.following_route("main") == (A, True)
    first = route_choice._route_view_reading()
    save_owner({"OUROBOROS_MODEL": B, "USE_LOCAL_MAIN": False})
    assert route_choice.following_route("main") == (B, False)
    second = route_choice._route_view_reading()
    primary, readings = owner_model.recorded_primary, []

    def settings():
        assert not host[1]._queue_lock._is_owned()
        readings.append(1)
        return first if len(readings) == 1 else second

    def at_comparison(row):
        with monkeypatch.context() as changing:
            changing.setattr(route_choice, "_route_view_reading", settings)
            return primary(row)

    with monkeypatch.context() as race:
        race.setattr(owner_model, "recorded_primary", at_comparison)
        response = act(host, "processing", processing="standard", if_current=_if_current())
    assert response.status_code == 409 and response.json()["reason_code"] == "model_choice_changed", response.text
    assert readings == [1] and not mail and "owner_processing" not in load_task_result(host[0], "work")
    assert act(host, "processing", processing="standard", if_current={**_if_current(), "model": B}).status_code == 200


def test_conditional_malformed_stored_attempt_cannot_fall_back_to_the_queue_ordinal(host, mail):
    from ouroboros.task_store import patch_document

    _start_fast(host)
    for value in (True, "1", -1, None):
        patch_document(host[0], "work", lambda row: {**row, "task_attempt": value})
        response = _restore(host)
        assert response.status_code == 409 and response.json()["reason_code"] == "model_control_unavailable"
    assert not mail and "owner_processing" not in load_task_result(host[0], "work")


def test_legacy_queue_attempt_is_a_fallback_only_without_an_execution_owner(host):
    from ouroboros.task_store import patch_document

    _start_fast(host)
    def legacy(row):
        return {key: value for key, value in row.items() if key != "task_attempt"}
    patch_document(host[0], "work", lambda row: {**legacy(row), "execution_owner": {"task_id": "other", "task_attempt": 1}})
    assert _restore(host).json()["reason_code"] == "model_control_unavailable"
    patch_document(host[0], "work", lambda row: {key: value for key, value in row.items() if key != "execution_owner"})
    assert _restore(host, expected=_if_current(attempt=None)).json()["reason_code"] == "model_choice_changed"
    assert _restore(host).status_code == 200


def test_conditional_mail_yields_to_queue_custody_and_the_same_request_retries(host, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from ouroboros import owner_mailbox

    _start_fast(host)
    tools, ctx = turn(host, monkeypatch)
    held, release = Event(), Event()
    def settlement():
        with host[1]._queue_lock:
            held.set()
            assert release.wait(5), "delivery waited on Q while holding the mail lock"
    send = owner_mailbox.write_owner_message
    def contended(*args, **kwargs):
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(settlement)
            try:
                assert held.wait(5)
                return send(*args, **kwargs)
            finally:
                release.set()
                future.result()
    with monkeypatch.context() as busy:
        busy.setattr(owner_mailbox, "write_owner_message", contended)
        first = _restore(host, source="room", processing="economy")
    assert first.status_code == 503 and first.json()["reason_code"] == "model_wake_failed"
    assert load_task_result(host[0], "work")["owner_processing"]["request_id"] == "restore"
    assert _restore(host, source="room", processing="economy").status_code == 200
    drain_and_apply(host, tools, ctx)
    assert ctx.task_metadata["processing"] == ROOM_ECONOMY


def test_live_conditional_tier_then_terminal_correction_keep_the_call_receipt_and_survive_a_late_writer(host, monkeypatch):
    from supervisor.continuation_admission import admit_continuation
    from tests._owner_continue_helpers import NONCE, _running_predecessor

    root, q, workers, _ = host
    _running_predecessor(root, "work")
    task = running(host, _attempt=1, task_attempt=1, metadata={"lead": {"source": "main"}, "processing": DEFAULT})
    tools, ctx = turn(host, monkeypatch, task["metadata"])
    first = act(host, "processing", request_id="choose", processing="fast", if_target=_token(A),
                if_current=_if_current(source="default", tier=""))
    assert first.status_code == 200 and first.json()["processing"]["choice"] == "fast"
    drain_and_apply(host, tools, ctx)
    assert ctx.task_metadata["processing"] == _api_fast()
    workers.RUNNING.clear()
    write_task_result(root, "work", "failed", reason_code="provider_failure", model_execution={"processing": RECEIPT})
    old = load_task_result(root, "work")
    expected = {**_if_current(source="owner", processing_request="choose"), "chosen_on": [A, False]}
    answered = _restore(host, expected=expected, source="room", processing="standard")
    assert answered.status_code == 200 and answered.json()["applied"] == "on_continue", answered.text
    write_task_result(root, "work", "failed", metadata=old["metadata"], owner_processing=old["owner_processing"])
    final = load_task_result(root, "work")
    assert final["metadata"]["processing"] == {"source": "room", "tier": "standard"}
    assert final["owner_processing"]["ending"] == {"processing": _api_fast(), "request_id": "choose"}
    assert final["owner_processing"]["receipts"]["choose"] == old["owner_processing"]["receipts"]["choose"]
    assert final["model_execution"] == old["model_execution"]
    assert act(host, "processing", request_id="choose", processing="fast", if_target=_token(A),
               if_current=_if_current(source="default", tier="")).json() == first.json()
    answer = admit_continuation("work", action_nonce=NONCE)
    assert answer["ok"], answer
    assert q.PENDING[0]["metadata"]["processing"] == {"source": "room", "tier": "standard"}
    assert _restore(host, expected=expected, source="room", processing="standard").json() == answered.json()


def test_author_stop_keeps_the_original_act_call_and_mail_while_continue_inherits_default(host, mail):
    from starlette.routing import Route
    from ouroboros.gateway.tasks import api_task_get
    from ouroboros.owner_mailbox import write_owner_message
    from supervisor.continuation_admission import admit_continuation
    from tests._owner_continue_helpers import NONCE, _running_predecessor

    root, q, _, client = host
    client.app.routes.append(Route("/api/tasks/{task_id}", api_task_get))
    _running_predecessor(root, "work")
    task = running(host, _attempt=1, task_attempt=1)
    original = tier(host, "fast", request_id="manual", shown=A)
    assert original.status_code == 200
    assert write_owner_message(root, "Keep the figures", "work", msg_id="letter")
    sent = list(mail)
    q.RUNNING.clear()
    write_task_result(root, "work", "completed", task_completion={"action": "stop", "rationale": "More time needed"},
                      reason_code="final_message", model_execution={"processing": RECEIPT})
    prior = client.get("/api/tasks/work").json()
    expected = {**_if_current(source="owner", processing_request="manual"), "chosen_on": [A, False]}
    restored = _restore(host, expected=expected)
    assert restored.json()["applied"] == "on_continue" and not q.PENDING
    write_task_result(root, "work", "completed", metadata=task["metadata"], owner_processing={})
    now = client.get("/api/tasks/work").json()
    assert now["metadata"]["processing"] == DEFAULT
    assert now["owner_processing"]["ending"] == {"processing": _api_fast(), "request_id": "manual"}
    assert now["owner_processing"]["receipts"]["manual"] == prior["owner_processing"]["receipts"]["manual"]
    assert now["continuation_offer"]["cause"] == "author_stop"
    for key in ("model_execution", "task_completion", "owner_mailbox"):
        assert now[key] == prior[key]
    assert tier(host, "fast", request_id="manual", shown=A).json() == original.json()
    assert _restore(host, expected=expected).json() == restored.json() and mail == sent
    answer = admit_continuation("work", action_nonce=NONCE)
    assert answer["ok"], answer
    [child] = q.PENDING
    assert child["metadata"]["processing"] == DEFAULT and "owner_processing" not in child
    assert child["metadata"]["owner_corpus"][-1]["content"] == "Keep the figures"


@pytest.mark.parametrize("changed", ["park", "retry"])
def test_a_queue_change_inside_the_write_wins_the_conditional_race(host, mail, monkeypatch, changed):
    from ouroboros import task_store

    task = _start_fast(host)
    meta, patch = host[2].RUNNING["work"], task_store.patch_document
    def race(root, task_id, mutate, *, last_word):
        def changed_queue(txn, row, updated):
            assert not host[1]._queue_lock._is_owned()
            with host[1]._queue_lock:
                if changed == "retry":
                    meta["attempt"] = task["_attempt"] = 2
                else:
                    meta["owner_wait_park_pending"] = {"event": {"checkpoint": {"reason": "sleep"}}}
            return last_word(txn, row, updated)
        return patch(root, task_id, mutate, last_word=changed_queue)
    monkeypatch.setattr(task_store, "patch_document", race)
    response = act(host, "processing", processing="standard", if_current=_if_current())
    assert response.status_code == 409 and not mail
    assert "owner_processing" not in load_task_result(host[0], "work")


@pytest.mark.parametrize("mark", ["owner_wait_park_pending", "sleep_parked_at", "in_slot_wait",
                                  "budget_pause", "budget_fence", "_continuation_prepared",
                                  "_admission_receipt_hold", "_project_admission_restore_hold",
                                  "_budget_pause_hold", "_owner_hold", "cancel", "unreadable", "unknown"])
def test_conditional_changes_skip_inactive_work_at_each_authority(host, mail, mark):
    from ouroboros.cancel_intents import request_cancel
    from ouroboros.task_store import patch_document

    task = _start_fast(host)
    root, q, workers, _ = host
    meta = workers.RUNNING["work"]
    if mark == "budget_fence":
        q.BUDGET_ROOT_FENCES["work"] = {"status": "paused", "scope": "root"}
    elif mark == "budget_pause":
        patch_document(root, "work", lambda row: {**row, mark: {"state": "pausing"}})
    elif mark == "unknown":
        patch_document(root, "work", lambda row: {**row, "status": "unclassified"})
    elif mark == "cancel":
        request_cancel(root, "work")
    elif mark == "unreadable":
        (root / "state/cancel_intents.json").write_text("{", encoding="utf-8")
    elif mark == "in_slot_wait":
        import time
        meta["active_operation_leases"] = {"wait": {"kind": "in_slot_wait", "until_ts": time.time() + 60}}
    elif mark.startswith("_"):
        workers.RUNNING.pop("work")
        workers.PENDING.append(task)
        task[mark] = {"reason": "held"}
    else:
        meta[mark] = {"event": {}} if mark == "owner_wait_park_pending" else 1
    response = act(host, "processing", processing="standard", if_current=_if_current())
    assert response.status_code == (503 if mark == "unreadable" else 409), response.text
    if mark == "unreadable":
        assert response.json()["reason_code"] == "cancel_intent_projection_corrupt"
    assert "owner_processing" not in load_task_result(root, "work") and not mail


def test_later_identical_card_choices_win_and_a_lost_conditional_delivery_rejoins_its_receipt(host, monkeypatch):
    from ouroboros import delegate_supervision, model_sleep, owner_mailbox

    task = _start_fast(host)
    tools, ctx = turn(host, monkeypatch, task["metadata"])
    ctx.drive_root, ctx._loop_mailbox_seen_ids = host[0], set()
    with monkeypatch.context() as lost:
        lost.setattr(owner_mailbox, "write_owner_message", lambda *_a, **_kw: False)
        response = act(host, model=B, if_current=_if_current())
    assert response.status_code == 503 and response.json()["reason_code"] == "model_wake_failed"
    recorded = load_task_result(host[0], "work")["owner_model"]["receipts"]["press"]
    meta = host[2].RUNNING["work"]
    meta["owner_wait"] = {"state": "waiting", "reason": "sleep"}
    replay = act(host, model=B, if_current=_if_current())
    assert replay.status_code == 200 and replay.json()["lead"] == recorded["lead"]
    waiter = SimpleNamespace(tool_context=ctx, drive_root=host[0], task_id="work", attempt=1)
    assert owner_model.waiting_wake(waiter) is None
    assert model_sleep.wake_reason(ctx, {"any_mail": True}) == "" and not delegate_supervision._addressed_wakes(ctx, {})
    assert act(host, model=C, if_current=_if_current()).json()["reason_code"] == "model_request_conflict"
    meta.pop("owner_wait")
    drain_and_apply(host, tools, ctx)
    assert ctx.active_model == B
    assert act(host, model=B, request_id="same-model").status_code == 200
    assert owner_model.waiting_wake(waiter) == "owner_model"
    expected = {**_if_current(model_request="press"), "model": B}
    assert _restore(host, expected=expected).json()["reason_code"] == "model_choice_changed"
    assert tier(host, "fast", request_id="first", shown=B).status_code == 200
    assert tier(host, "fast", request_id="again", shown=B).status_code == 200
    expected.update(source="owner", model_request_id="same-model", processing_request_id="first")
    assert _restore(host, expected=expected).json()["reason_code"] == "model_choice_changed"
    assert load_task_result(host[0], "work")["owner_processing"]["request_id"] == "again"


@pytest.mark.parametrize("kind", ["model", "tier", "restore", "personal"])
def test_bulk_mail_is_passive_by_the_fact_an_earlier_core_reads(host, monkeypatch, kind):
    """The saved line itself says ``context_only``. A core from before bulk changes knows that fact and no new id."""
    from ouroboros import delegate_supervision, model_sleep, owner_mailbox

    task = _start_fast(host)
    tools, ctx = turn(host, monkeypatch, task["metadata"])
    ctx.drive_root, ctx._loop_mailbox_seen_ids = host[0], set()

    def send():
        if kind == "restore":
            return _restore(host, request_id="press")
        if kind == "tier":
            return act(host, "processing", processing="standard", if_current=_if_current())
        return act(host, model=B, **({} if kind == "personal" else {"if_current": _if_current()}))

    assert send().status_code == 200
    path = owner_mailbox._mailbox_path(host[0], "work")
    saved = path.read_bytes()
    line, = map(json.loads, saved.splitlines())
    prefix = {"model": "bulk_model", "personal": "owner_model"}.get(kind, "owner_processing")
    assert (line["msg_id"], line["kind"], line["text"]) == (f"{prefix}:press", "owner_model", "owner_model")
    assert line.get("host_carried") == (None if kind == "personal" else {"context_only": True})
    assert not owner_mailbox.passive_mail({**line, "host_carried": None})  # the id alone proves nothing
    woken = kind == "personal"
    assert bool(model_sleep.wake_reason(ctx, {"any_mail": True})) is woken
    assert bool(delegate_supervision._addressed_wakes(ctx, {})) is woken
    if woken:
        return
    assert send().status_code == 200 and path.read_bytes() == saved
    drain_and_apply(host, tools, ctx, ctx._loop_mailbox_seen_ids)
    assert ctx.active_model == (B if kind == "model" else A)
    assert ctx.task_metadata["processing"] == {"model": {"source": "room", "tier": "fast"},
                                               "tier": {"source": "owner", "tier": "standard"}, "restore": DEFAULT}[kind]
    assert send().status_code == 200 and path.read_bytes() == saved  # read once, a repeat adds no second letter


@pytest.mark.parametrize("msg_id", ["bulk_model:press", "owner_processing:restore"])
@pytest.mark.parametrize("revoked", [False, True])
def test_conditional_retry_reaches_the_round_past_a_torn_later_append(host, monkeypatch, msg_id, revoked):
    from ouroboros import owner_mailbox

    root = host[0]
    task = _start_fast(host)
    tools, ctx = turn(host, monkeypatch, task["metadata"])
    ctx.drive_root, ctx._loop_mailbox_seen_ids = root, set()
    processing = msg_id.startswith("owner_processing:")

    def send():
        return _restore(host) if processing else act(host, model=B, if_current=_if_current())

    receipt = send()
    assert receipt.status_code == 200, receipt.text
    if revoked:
        assert owner_mailbox.revoke_owner_control(root, "work", msg_id)
    path = owner_mailbox._mailbox_path(root, "work")
    with path.open("ab") as handle:
        handle.write(b'{"text":"unfinished')
    torn = path.read_bytes()
    seen = ctx._loop_mailbox_seen_ids
    drain_and_apply(host, tools, ctx, seen)
    assert msg_id not in seen and ctx.active_model == A and ctx.task_metadata["processing"]["tier"] == "fast"

    assert send().json() == receipt.json()
    recovered = path.read_bytes()
    assert recovered.startswith(torn + b"\n") and json.loads(recovered[len(torn) + 1:])["msg_id"] == msg_id
    assert send().json() == receipt.json() and path.read_bytes() == recovered
    drain_and_apply(host, tools, ctx, seen)
    assert msg_id in seen
    assert ctx.active_model == (A if processing or revoked else B)
    assert ctx.task_metadata["processing"] == (DEFAULT if processing and not revoked else {"source": "room", "tier": "fast"})


def test_passive_restore_on_a_cold_pause_keeps_the_original_hold_and_a_late_result_keeps_the_tier(host, mail):
    root, q, workers, _ = host
    marker = {"reason": "sleep", "sleep": {"mode": "cold", "sleep_id": "nap"}, "exact_continuation": True}
    task = queued(host, _attempt=1, task_attempt=1, _budget_pause=marker)
    assert tier(host, "fast", request_id="card", shown=A).status_code == 200
    stale = copy.deepcopy(task)
    q.BUDGET_ROOT_FENCES["work"] = {"status": "paused", "cause": "owner_pause"}
    write_task_result(root, "work", "scheduled", owner_pause={"state": "paused"},
                      budget_pause={**marker, "state": "paused"})
    expected = {**_if_current(source="owner", processing_request="card"), "chosen_on": [A, False]}
    assert act(host, "follow", if_current=expected).status_code == 409
    restored = _restore(host, expected=expected, source="owner", processing="standard")
    assert restored.status_code == 200, restored.text
    assert workers.PENDING == [task] and not workers.RUNNING and not mail
    assert task["_budget_pause"] == marker and q.BUDGET_ROOT_FENCES["work"]["status"] == "paused"
    row = load_task_result(root, "work")
    assert row["owner_pause"]["state"] == row["budget_pause"]["state"] == "paused"
    write_task_result(root, "work", "failed", metadata=stale["metadata"], owner_processing=stale["owner_processing"])
    workers.PENDING.clear()
    stored = load_task_result(root, "work")
    assert stored["metadata"]["processing"] == {"source": "owner", "tier": "standard"}
    assert stored["owner_processing"]["request_id"] == "restore"
    assert _restore(host, expected=expected, source="owner", processing="standard").json() == restored.json()


def test_only_a_verified_successor_is_returned_and_newer_acts_on_it_win(host):
    from supervisor.continuation_admission import admit_continuation
    from tests._owner_continue_helpers import NONCE, _interrupted

    root, q, _, _ = host
    _interrupted(root, task_attempt=1, metadata={"lead": {"source": "main"}, "processing": {"source": "room", "tier": "fast"}})
    successor = admit_continuation("pred-1", action_nonce=NONCE)["task_id"]
    response = _restore(host, "pred-1")
    assert response.status_code == 409 and response.json()["reason_code"] == "already_continued"
    assert response.json()["successor_task_id"] == successor
    assert "owner_processing" not in load_task_result(root, "pred-1")
    expected = _if_current(attempt=None)
    assert _restore(host, successor, expected=expected).status_code == 200
    assert q.PENDING[0]["metadata"]["processing"] == DEFAULT
    assert tier(host, "fast", task_id=successor, request_id="chosen-again", shown=A).status_code == 200
    assert admit_continuation("pred-1", action_nonce=NONCE)["replay"]
    assert _restore(host, successor, expected=expected).status_code == 200  # first receipt
    assert load_task_result(root, successor)["owner_processing"]["request_id"] == "chosen-again"
    assert q.PENDING[0]["metadata"]["processing"] == _api_fast()


def test_terminal_restore_follows_only_an_admitted_link_and_preserves_direct_fast_evidence(host):
    from ouroboros.gateway.tasks import api_task_get
    from ouroboros.task_store import patch_document
    from starlette.routing import Route
    from supervisor.continuation_admission import admit_continuation
    from tests._owner_continue_helpers import NONCE, _running_predecessor

    root, q, _, client = host
    client.app.routes.append(Route("/api/tasks/{task_id}", api_task_get))
    _running_predecessor(root, "work")
    running(host, _attempt=1, task_attempt=1)
    assert tier(host, "fast", request_id="original", shown=A).status_code == 200
    q.RUNNING.clear()
    write_task_result(root, "work", "failed", reason_code="provider_failure")
    prior = client.get("/api/tasks/work").json()
    expected = {**_if_current(attempt=prior["task_attempt"], source="owner", processing_request="original"), "chosen_on": [A, False]}
    successor = admit_continuation("work", action_nonce=NONCE)["task_id"]
    assert _restore(host, expected=expected).json()["successor_task_id"] == successor
    actual = client.get(f"/api/tasks/{successor}").json()
    assert "owner_processing" not in actual and actual["metadata"]["processing"]["source"] == "owner"
    inherited = {**_if_current(attempt=actual.get("task_attempt"), source="owner"), "chosen_on": [A, False]}
    assert _restore(host, successor, expected=inherited).status_code == 200
    assert client.get(f"/api/tasks/{successor}").json()["metadata"]["processing"] == DEFAULT
    assert client.get("/api/tasks/work").json()["owner_processing"] == prior["owner_processing"]
    patch_document(root, successor, lambda row: {**row, "continuation_admission": {
        **row["continuation_admission"], "binding_sha256": "broken"}})
    refusal = _restore(host, expected=expected)
    assert refusal.status_code == 409 and refusal.json()["reason_code"] == "continuation_identity_conflict"
    assert "successor_task_id" not in refusal.json()


def test_a_late_conditional_mail_cannot_recreate_a_finished_tasks_mailbox(host, monkeypatch):
    from ouroboros import owner_mailbox

    _start_fast(host)
    append = owner_mailbox.write_owner_message
    def finish_then_deliver(*args, **kwargs):
        host[1].RUNNING.clear()
        write_task_result(host[0], "work", "completed")
        return append(*args, **kwargs)
    monkeypatch.setattr(owner_mailbox, "write_owner_message", finish_then_deliver)
    assert _restore(host).status_code == 200
    assert not owner_mailbox.drain_owner_entries(host[0], "work", include_acknowledged=True)
    assert _restore(host).json()["applied"] == "next_step"


def test_conditional_model_delivery_survives_a_failed_recent_suggestion(host, monkeypatch):
    from ouroboros.gateway import ui_preferences

    _start_fast(host)
    tools, ctx = turn(host, monkeypatch)
    def failed(*args, **kwargs):
        raise OSError("preferences busy")
    with monkeypatch.context() as fault:
        fault.setattr(ui_preferences, "record_model_recent", failed)
        response = act(host, model=B, if_current=_if_current())
    assert response.status_code == 503 and response.json()["reason_code"] == "model_recents_pending"
    drain_and_apply(host, tools, ctx)
    assert ctx.active_model == B
    assert act(host, model=B, if_current=_if_current()).status_code == 200
    assert load_task_result(host[0], "work")["owner_model"]["recent_recorded"]


@pytest.mark.parametrize("failure", ["first_barrier", "prepared", "after_receipt"])
def test_conditional_restore_after_interrupted_continue_publication(host, monkeypatch, failure):
    from ouroboros import task_results
    from supervisor.continuation_admission import admit_continuation
    from tests._owner_continue_helpers import NONCE, _interrupted

    root, q, _, _ = host
    _interrupted(root, task_attempt=1, metadata={"lead": {"source": "main"}, "processing": {"source": "room", "tier": "fast"}})
    write, publish = task_results.write_task_result, q.publish_queue_snapshot
    with monkeypatch.context() as fault:
        if failure == "prepared":
            def lost(*args, **kwargs):
                if "continuation_admission" in kwargs:
                    raise OSError("receipt unavailable")
                return write(*args, **kwargs)
            fault.setattr(task_results, "write_task_result", lost)
        else:
            barrier = "owner_continue_admitted" if failure == "first_barrier" else "owner_continue_committed"
            fault.setattr(q, "publish_queue_snapshot", lambda reason: reason != barrier and publish(reason=reason))
        failed = admit_continuation("pred-1", action_nonce=NONCE)
    assert not failed["ok"] and load_task_result(root, "pred-1")["continued_by"]["state"] == "bound"
    response = _restore(host, "pred-1")
    if failure != "first_barrier":
        assert response.status_code == 503 and response.json()["reason_code"] == "continuation_unconfirmed"
        assert "successor_task_id" not in response.json()
        assert "owner_processing" not in load_task_result(root, "pred-1")
    else:
        assert response.status_code == 200 and response.json()["applied"] == "on_continue"
    resumed = admit_continuation("pred-1", action_nonce=NONCE)
    assert resumed["ok"] and resumed["task_id"] == failed["successor_task_id"]
    if failure != "first_barrier":
        assert _restore(host, "pred-1").json()["successor_task_id"] == resumed["task_id"]
        assert _restore(host, resumed["task_id"], expected=_if_current(attempt=None)).status_code == 200
    assert load_task_result(root, resumed["task_id"])["metadata"]["processing"] == q.PENDING[0]["metadata"]["processing"] == DEFAULT


@pytest.mark.parametrize("partial", [False, True], ids=["prepared", "uncertified"])
def test_an_early_continue_retry_cannot_redirect_a_restore_before_queue_release(host, monkeypatch, partial):
    from ouroboros import projects_registry
    from ouroboros.queue_observation import load_queue_document, queue_stamp
    from supervisor import queue_publication
    from supervisor.continuation_admission import admit_continuation
    from tests._owner_continue_helpers import NONCE, _interrupted

    root, q, workers, _ = host
    room = projects_registry.create_project(root, "open", name="Open room")
    _interrupted(root, project_id=room["id"], chat_id=room["chat_id"], task_attempt=1,
                 metadata={"lead": {"source": "main"}, "processing": {"source": "room", "tier": "fast"}})
    publish = q.publish_queue_snapshot

    def lose_release(reason):
        if reason != "owner_continue_committed":
            return publish(reason=reason)
        if not partial:
            return False
        with monkeypatch.context() as lost:
            lost.setattr(queue_publication, "_write_alive", lambda *_args: False)
            return publish(reason=reason)

    with monkeypatch.context() as fault:
        fault.setattr(q, "publish_queue_snapshot", lose_release)
        failed = admit_continuation("pred-1", action_nonce=NONCE)
    assert failed["error"] == "queue_snapshot_persist_failed"
    successor = failed["successor_task_id"]
    saved = load_queue_document(root)
    assert bool(queue_stamp(saved)) is not partial
    assert bool(saved["pending"][0]["task"].get("_continuation_prepared")) is not partial
    q.PENDING.clear()
    q.init(root, restore_owed=True)
    q.init_queue_refs(workers.PENDING, workers.RUNNING, workers.QUEUE_SEQ_COUNTER_REF)
    early = admit_continuation("pred-1", action_nonce=NONCE)
    assert early["error"] == "continuation_unconfirmed" and not q.PENDING
    assert load_task_result(root, "pred-1")["continued_by"]["state"] == "bound"
    response = _restore(host, "pred-1")
    assert response.status_code == 503 and response.json()["reason_code"] == "continuation_unconfirmed"
    assert "successor_task_id" not in response.json()
    assert q.restore_pending_from_snapshot() == 1
    replay = admit_continuation("pred-1", action_nonce=NONCE)
    assert replay["ok"] and replay["replay"] and replay["task_id"] == successor
    assert queue_stamp(load_queue_document(root))
    assert _restore(host, "pred-1").json()["successor_task_id"] == successor
    hold = q.PENDING[0]["_budget_pause_hold"]
    corrected = _restore(host, successor, expected=_if_current(attempt=None))
    assert corrected.status_code == 200, corrected.text
    assert q.PENDING[0]["_budget_pause_hold"] == hold and not q.RUNNING
    assert load_task_result(root, successor)["metadata"]["processing"] == q.PENDING[0]["metadata"]["processing"] == DEFAULT


def test_retry_during_continue_input_copy_cannot_consume_the_first_reservation_or_drop_a_restore(host, monkeypatch):
    from ouroboros.queue_observation import load_queue_document
    from supervisor import continuation_admission as admission
    from tests._owner_continue_helpers import NONCE, _interrupted

    root, q, _, _ = host
    _interrupted(root, task_attempt=1, metadata={"lead": {"source": "main"}, "processing": {"source": "room", "tier": "fast"}})
    carry, publish = admission._carry_inputs, q.publish_queue_snapshot
    def concurrent_retry(queue, task, predecessor, inputs):
        assert not q._queue_lock._is_owned()
        monkeypatch.setattr(admission, "_carry_inputs", carry)
        retry = admission.admit_continuation(predecessor, action_nonce=NONCE)
        assert retry.get("error") == "continuation_unconfirmed" and not q.PENDING
        assert _restore(host, predecessor).json()["applied"] == "on_continue"
        return carry(queue, task, predecessor, inputs)
    monkeypatch.setattr(admission, "_carry_inputs", concurrent_retry)
    def save_then_stop(reason):
        result = publish(reason=reason)
        if reason == "owner_continue_admitted":
            [saved] = load_queue_document(root)["pending"]
            assert saved["task"]["_continuation_prepared"] and saved["task"]["metadata"]["processing"] == DEFAULT
            assert q.ensure_control_task_result(saved["id"])["metadata"]["processing"] == DEFAULT
        return result
    monkeypatch.setattr(q, "publish_queue_snapshot", save_then_stop)
    result = admission.admit_continuation("pred-1", action_nonce=NONCE)
    assert result["ok"] and [t["id"] for t in q.PENDING] == [result["task_id"]]
    assert q.PENDING[0]["metadata"]["processing"] == DEFAULT


OWNER_ACT = {"request_id": "reset", "receipts": {"reset": {"ok": True}}}


@pytest.mark.parametrize("existing,fields,expected", [
    ({"metadata": {"processing": DEFAULT}, "owner_processing": OWNER_ACT},
     {"metadata": {"processing": FAST, "note": 1}, "owner_processing": {"request_id": "stale"}},
     {"metadata": {"processing": DEFAULT, "note": 1}, "owner_processing": OWNER_ACT}),
    ({"metadata": {"processing": ROOM_ECONOMY}}, {"metadata": {"processing": FAST}},
     {"metadata": {"processing": ROOM_ECONOMY}}),
    ({"metadata": {"processing": FAST}}, {"metadata": {}}, {"metadata": {"processing": FAST}}),
    ({"metadata": {}, "owner_processing": OWNER_ACT}, {"metadata": {"processing": FAST}},
     {"metadata": {}, "owner_processing": OWNER_ACT}),
    ({"metadata": {"processing": FAST}}, {"status": "running"}, {"status": "running"}),
])
def test_a_workers_older_copy_never_replaces_the_stored_tier(existing, fields, expected):
    assert owner_model.preserve_carrier(existing, copy.deepcopy(fields)) == expected


# --- The card: the chosen tier beside the newest receipt of the work's own calls -----------------------------------


RECEIPT = {"requested": "fast", "submitted": "fast", "submittedNative": "priority", "observed": "fast",
           "observedNative": ["ultrafast"], "reason": None}


CALL = {"task_attempt": 1, "llm_call_id": "call", "execution_id": "execution", "round_id": "round", "call_attempt": 1}
UNANSWERED = object()  # a terminal frame nothing proves answered: it carries no ``processing_last``


def _answered(ctx, receipt=RECEIPT, task_id="work", *, phase="finished", start=True, **call):
    """One call of the work through the supervisor's handler (``main_llm_call_state``): its start, then its terminal
    frame with the Last call its provider answered (``None``: answered without a receipt); returns what it carried."""
    from supervisor.events import _handle_main_llm_call_state

    identity = {**CALL, **call}
    if start:
        _handle_main_llm_call_state({"type": "main_llm_call_state", "task_id": task_id, **identity, "phase": "started"}, ctx)
    sent = copy.deepcopy(receipt)
    event = {"type": "main_llm_call_state", "task_id": task_id, **identity, "phase": phase}
    _handle_main_llm_call_state(event if receipt is UNANSWERED else {**event, "processing_last": sent}, ctx)
    return sent


def _usage(ctx, source=None, receipt=None, task_id="work"):
    """One llm_usage telemetry row through the supervisor's handler: it never moves the card's Last call."""
    from supervisor.events_budget import _handle_llm_usage

    event = {"type": "llm_usage", "task_id": task_id, "model": A,
             "usage": {"prompt_tokens": 3, "completion_tokens": 1, "processing": copy.deepcopy(receipt or RECEIPT)}}
    _handle_llm_usage(event if source is None else {**event, "source": source}, ctx)


def test_the_works_own_answered_call_reaches_its_card_and_nothing_else_does(host):
    running(host)
    (host[0] / "logs").mkdir(exist_ok=True)
    meta = host[2].RUNNING["work"]
    ctx = SimpleNamespace(DRIVE_ROOT=host[0], RUNNING=host[2].RUNNING)
    _answered(ctx, {**RECEIPT, "source": "native_session", "extra": "dropped"})
    assert meta["processing_last"] == RECEIPT and "active_llm_call" not in meta
    for source in ("loop", "review", "web_search", "safety_check", "vision_caption", None):
        _usage(ctx, source, {"requested": "economy", "submitted": "economy", "observed": "economy", "reason": None})
    assert meta["processing_last"] == RECEIPT, "a telemetry row, the loop's own too, never moves the Last call"
    sent = _answered(ctx)
    sent["observedNative"].append("mutated")  # the card keeps its own copy of what the call reported
    assert meta["processing_last"] == RECEIPT
    newer = {**RECEIPT, "observed": "economy"}
    _answered(ctx, newer, task_id="another-task")  # another id: no row of this one
    _answered(ctx, newer, start=False, llm_call_id="closed")  # not the attempt's active call
    _answered(ctx, newer, task_attempt=2)  # another attempt's frame
    _answered(ctx, UNANSWERED, phase="failed")  # nothing proves its provider answered: the older stays
    assert meta["processing_last"] == RECEIPT
    _answered(ctx, newer, phase="failed")  # a failed call its provider answered says what ran
    assert meta["processing_last"] == newer


def test_a_newer_call_without_a_receipt_clears_the_older_one_from_the_card(host):
    """A call that asked no tier (a route that sends none) has no receipt: the card never says an older call's."""
    from ouroboros.lead_fact import processing_fields
    from supervisor.events_budget import _handle_llm_usage

    task = running(host)
    (host[0] / "logs").mkdir(exist_ok=True)
    meta = host[2].RUNNING["work"]
    ctx = SimpleNamespace(DRIVE_ROOT=host[0], RUNNING=host[2].RUNNING)
    _answered(ctx)
    assert meta["processing_last"] == RECEIPT
    for source in ("review", "loop"):
        _handle_llm_usage({"type": "llm_usage", "task_id": "work", "model": A, "source": source,
                           "usage": {"prompt_tokens": 3, "completion_tokens": 1}}, ctx)
    assert meta["processing_last"] == RECEIPT, "a telemetry row without a receipt changes nothing either"
    _answered(ctx, None)
    assert "processing_last" not in meta
    assert "last" not in processing_fields({**task, "processing_last": meta.get("processing_last")})["processing"]


def test_a_vision_helpers_receipt_never_lands_on_the_works_card(host):
    import queue

    from ouroboros.tools.vision import _emit_usage
    from supervisor.events_budget import _handle_llm_usage

    running(host)
    (host[0] / "logs").mkdir(exist_ok=True)
    meta = host[2].RUNNING["work"]
    ctx = SimpleNamespace(DRIVE_ROOT=host[0], RUNNING=host[2].RUNNING)
    _answered(ctx)
    # The vision tool reports its own helper call under the work's id, as the tool emits it.
    tool = SimpleNamespace(event_queue=queue.Queue(), task_id="work", current_task_type="task")
    _emit_usage(tool, {"prompt_tokens": 3, "completion_tokens": 1, "processing": {
        "requested": "economy", "submitted": "economy", "submittedNative": "flex", "observed": "economy",
        "observedNative": ["flex"], "reason": None}}, "openai::vision-model")
    [event] = list(tool.event_queue.queue)
    _handle_llm_usage(event, ctx)
    assert meta["processing_last"] == RECEIPT, "a helper's call is not the work's own call"


def test_the_works_card_shows_its_tier_and_what_ran(host, monkeypatch):
    from ouroboros.gateway.state import _chat_activities_snapshot_safe
    from ouroboros.gateway.work_projection import works_snapshot

    running(host)
    (host[0] / "logs").mkdir(exist_ok=True)

    def card():
        raw, owners = {}, []
        [activity] = _chat_activities_snapshot_safe(host[0], work_facts=raw, decision_owners=owners)
        [work] = works_snapshot(host[0], owners, raw)["works"]
        assert activity["processing"] == work["processing"]
        assert work["processing"].pop("task_attempt") == 1, "every snapshot names the attempt its facts are of"
        assert work["processing"].pop("processing_target")
        return work["processing"]
    assert card() == {"choice": "", "resolved": ""}, "admitted before tiers: the default resolution"
    assert tier(host, "fast", request_id="tier", shown=A).status_code == 200
    assert card() == {"choice": "fast", "resolved": "fast", "source": "owner"}
    _answered(SimpleNamespace(DRIVE_ROOT=host[0], RUNNING=host[2].RUNNING))
    assert card() == {"choice": "fast", "resolved": "fast", "source": "owner", "last": RECEIPT}
    assert tier(host, "", request_id="reset").status_code == 200
    assert card() == {"choice": "", "resolved": "", "last": RECEIPT}


def test_a_queued_works_card_says_its_admitted_tier(host):
    from ouroboros.gateway.state import _chat_activities_snapshot_safe
    from ouroboros.gateway.work_projection import works_snapshot

    queued(host, metadata={"lead": {"source": "main"}, "processing": ROOM_ECONOMY})
    raw, owners = {}, []
    [activity] = _chat_activities_snapshot_safe(host[0], work_facts=raw, decision_owners=owners)
    [work] = works_snapshot(host[0], owners, raw)["works"]
    assert activity["processing"] == work["processing"]
    assert work["processing"].pop("processing_target")
    assert work["processing"] == {"choice": "economy", "resolved": "economy", "source": "room"}


def test_api_state_publishes_the_running_works_tier(host):
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros.gateway.state import api_state

    running(host)
    (host[0] / "logs").mkdir(exist_ok=True)
    assert tier(host, "economy", request_id="tier").status_code == 200
    _answered(SimpleNamespace(DRIVE_ROOT=host[0], RUNNING=host[2].RUNNING))
    app = Starlette(routes=[Route("/api/state", api_state)])
    app.state.drive_root, app.state.app_start = host[0], 0.0
    response = TestClient(app).get("/api/state")
    assert response.status_code == 200, response.text
    [work] = response.json()["works"]  # the one live root
    assert work["processing"].pop("processing_target")
    assert work["processing"] == {"choice": "economy", "resolved": "economy", "source": "owner", "last": RECEIPT,
                                  "task_attempt": 1}
    assert response.json()["processing_tiers"] == {"main": "", "default": ""}


def test_lane_and_gateway_read_the_card_target_outside_the_queue_lock(host, monkeypatch):
    from ouroboros import lead_fact, provider_connections
    from ouroboros.gateway import state
    from ouroboros.gateway.work_projection import works_snapshot
    from ouroboros.task_carrier import LANE_CONVERSATION
    from supervisor import conversation_lane

    root, q, workers, _ = host
    running(host, _is_direct_chat=True)
    meta = workers.RUNNING["work"]
    meta.update(lane=LANE_CONVERSATION, worker_id=1, processing_last=RECEIPT)
    expected = _token(A)
    readings = []
    project, account = lead_fact.lead_processing_fields, provider_connections.live_connection_account

    def observe(read):
        def capture(*args, **kwargs):
            readings.append((read.__name__, q._queue_lock._is_owned()))
            return read(*args, **kwargs)
        return capture

    monkeypatch.setattr(lead_fact, "lead_processing_fields", observe(project))
    monkeypatch.setattr(provider_connections, "live_connection_account", observe(account))
    # The history reader already owns Q. It needs the same turn, without any model or tier projection.
    direct, *_ = state.copy_activity_inputs(root, owners_only=True)
    assert [row["activity_id"] for row in direct] == ["work"] and not readings
    [lane] = conversation_lane.lane_turn_rows()
    assert lane["processing"]["processing_target"] == expected
    assert (account.__name__, False) in readings
    actor = {k: v for k, v in lane.items() if k != "processing"}
    actor["turn_phase"] = "context_building"
    with monkeypatch.context() as inline:
        registry = SimpleNamespace(snapshot=lambda: [dict(actor)])
        inline.setattr("supervisor.active_activity.get_direct_activity_registry", lambda: registry)
        [merged] = state._direct_turns_snapshot_safe()
        assert merged == {**actor, "processing": lane["processing"]}
    copied = state.copy_activity_inputs(root)
    with q._queue_lock:
        meta["lead"].update(model=CODEX, basis="fallback")
    facts, owners = {}, []
    [row] = state._chat_activities_snapshot_safe(root, copied=copied, work_facts=facts, decision_owners=owners)
    [work] = works_snapshot(root, owners, facts)["works"]
    for view in (copied[0][0], row, work):
        assert view["lead"]["model"] == A and view["processing"]["processing_target"] == expected
        assert view["processing"]["last"] == RECEIPT
    assert not any(held for _, held in readings), readings
    assert tier(host, "fast", shown=A).status_code == 409


def test_a_conversation_turns_admitted_tier_reaches_its_row(host, monkeypatch):
    from ouroboros.lead_fact import processing_fields
    from supervisor import conversation_lane

    task = {"id": "turn", "type": "task", "chat_id": 7, "metadata": {}, "_is_direct_chat": True}
    host[2].RUNNING["turn"] = {"task": task, "attempt": 2}
    ctx = SimpleNamespace(RUNNING=host[2].RUNNING)
    bound = {"type": "direct_turn_bound", "task_id": "turn", "task_attempt": 2}
    conversation_lane.handle_direct_turn_bound({**bound, "facts": {"processing": {"source": "room", "tier": "turbo"}}}, ctx)
    assert "processing" not in task["metadata"], "an unreadable carrier is not a tier"
    conversation_lane.handle_direct_turn_bound({**bound, "task_attempt": 1, "facts": {"processing": ROOM_ECONOMY}}, ctx)
    assert "processing" not in task["metadata"], "another attempt's frame moves nothing"
    conversation_lane.handle_direct_turn_bound({**bound, "facts": {"processing": ROOM_ECONOMY}}, ctx)
    assert task["metadata"]["processing"] == ROOM_ECONOMY
    assert processing_fields({**task, "processing_last": RECEIPT}) == {
        "processing": {"choice": "economy", "resolved": "economy", "source": "room", "last": RECEIPT}}
    assert processing_fields({**task, "processing_last": {**RECEIPT, "observed": ""}}) == {
        "processing": {"choice": "economy", "resolved": "economy", "source": "room"}}, "a receipt that saw nothing says nothing ran"


@pytest.mark.parametrize("owner", ["fast", ""])  # the owner's Fast, and the owner's Default (recorded as a decision)
def test_an_older_admission_frame_never_replaces_the_owners_tier_act_on_the_row(host, owner):
    """The owner set the tier while the turn was still preparing (no lead fact yet); the carrier's admission frame
    arrives after. The row keeps the owner's decision; the frame's Project facts still land."""
    from ouroboros.lead_fact import processing_fields
    from supervisor import conversation_lane

    task = live(host, {})
    host[2].RUNNING["work"].pop("lead")  # preparation: no lead fact yet
    assert tier(host, owner).status_code == 200
    decided = copy.deepcopy(task["metadata"]["processing"])
    assert decided == ({"source": "owner", "bound_tier": "fast", "chosen_on": []} if owner else DEFAULT)
    ctx = SimpleNamespace(RUNNING=host[2].RUNNING)
    conversation_lane.handle_direct_turn_bound({"type": "direct_turn_bound", "task_id": "work", "task_attempt": 1,
        "facts": {"processing": ROOM_ECONOMY, "project_id": "room-a"}}, ctx)
    assert task["metadata"]["processing"] == decided and task["project_id"] == "room-a"
    projection = processing_fields(task)["processing"]
    assert projection["choice"] == "" and projection.get("withheld", "") == owner
    # Control: a row without an owner act takes the admitted room tier from the same frame.
    task.pop("owner_processing")
    conversation_lane.handle_direct_turn_bound({"type": "direct_turn_bound", "task_id": "work", "task_attempt": 1,
        "facts": {"processing": ROOM_ECONOMY}}, ctx)
    assert task["metadata"]["processing"] == ROOM_ECONOMY


@pytest.mark.parametrize('own,expected', [('', 'economy'), ('standard', 'standard'), ('fast', 'fast')])
def test_card_resolves_the_acting_fallback_and_pending_return_through_server(host, own, expected):
    from ouroboros.lead_fact import lead_processing_fields
    from ouroboros.model_slots import task_processing_preference
    from tests._task_settings_helpers import save_owner

    save_owner({**API_SETTINGS, 'OUROBOROS_PROCESSING_PREFERENCE': 'standard',
                'OUROBOROS_MODEL_PROCESSING_PREFERENCES': {'main': 'fast', 'fallback': ['economy']}})
    save_role_choices({"main": (A, False)})
    task = live(host, {'lead': {'source': 'main'}, 'processing': DEFAULT})
    lead = {'model': B, 'use_local': False, 'basis': 'fallback', 'role': 'fallback:0',
            'primary': {'model': A, 'use_local': False, 'basis': 'main'}}
    host[2].RUNNING['work']['lead'] = lead
    receipt = tier(host, own, shown=B).json()['processing']
    assert receipt['resolved'] == expected
    fact = lead_processing_fields(lead, {**task, 'processing_last': RECEIPT})['processing']
    assert fact['resolved'] == task_processing_preference(task, model_role='fallback:0', route=(B, False, '')) == expected
    assert fact['last'] == RECEIPT  # a new choice never rewrites the last actual call
    if not own:
        task['owner_model'] = {'request_id': 'return-to-main'}
        pending = lead_processing_fields(lead, task)['processing']
        assert pending['resolved'] == 'fast'


def test_default_tier_receipt_during_pending_model_switch_and_wait_card_same_route(host):
    from ouroboros.lead_fact import processing_fields
    from tests._task_settings_helpers import save_owner

    save_owner({**API_SETTINGS, 'OUROBOROS_MODEL_PROCESSING_PREFERENCES': {'main': 'fast', 'consciousness': 'economy'}})
    save_role_choices({"main": (A, False)})
    live(host, {'lead': {'source': 'main'}})
    host[2].RUNNING['work']['lead'] = {'model': A, 'use_local': False, 'basis': 'main'}
    assert act(host, 'set', request_id='pend-set', model=B).status_code == 200
    # Default tier pressed before the worker acknowledges the model switch must resolve to the new owner lead's default
    # (''), not the old acting Main route's tier ('fast').
    resp = tier(host, '', request_id='def-during-switch')
    assert resp.status_code == 200
    assert resp.json()['processing'] == {'choice': '', 'resolved': ''}
    # Wait-card Switch to the same route publishes basis='owner' without explicit work-owned lead (including
    # explicit Main reference {'source': 'main'}): keep Main's tier ('fast').
    wait_lead = {'model': A, 'use_local': False, 'basis': 'owner'}
    assert processing_fields({'metadata': {}, 'owner_model': {}}, wait_lead)['processing']['resolved'] == 'fast'
    assert processing_fields({'metadata': {'lead': {'source': 'main'}}, 'owner_model': {}}, wait_lead)['processing']['resolved'] == 'fast'
