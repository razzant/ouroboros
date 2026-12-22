"""Routing rules (``route_rules``): admission carriers, the worker's one decision, its recovery and the doors.

The unit tests (``world``) fake the policy, its recipients, the router, the work's sources and the task store: they pin
the host's decisions (what is asked once, what runs, what is recorded, what ends the turn). The tests on ``ruled``
take the ordinary channels instead: rules confirmed through the Settings door, a room set to them through the
composer's, a Send and a ``start_task`` through their own admission, the worker's own entry, the task store, the final
result and a Continue. Only the router (a plugin's) and the work's sources stay fakes there.
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest

# The modules imported here unused bind, at their own import, a name ``world`` fakes: imported first, with the real
# one, a fake bound there cannot outlive its test and reach the ordinary channels below.
from ouroboros import (  # noqa: F401
    owner_continue,
    route_choice,
    route_rules,
    task_results,
    usage_admission,
    work_sources,
)
from ouroboros.contracts.plugin_api import HostCallError
from ouroboros.tools import control_models, control_routing  # noqa: F401
from supervisor import continuation_admission  # noqa: F401
from tests._task_settings_helpers import isolated_runtime, save_owner  # noqa: F401 -- the shared isolated root

LEAD = route_choice.LEAD_KEY
INTENT = route_rules.INTENT_KEY
REVISION, APPROVAL = route_rules.REVISION_KEY, route_rules.APPROVAL_KEY
CLOUD = {"model": "acme/cloud-ordinary", "use_local": False}
LOCAL = {"model": "local-ordinary", "use_local": True}
POLICY = {
    "router": "pick:router", "rules": "Short questions go to the small model.",
    "evaluator": {"model": "acme/evaluator", "use_local": False},
    "options": [{"id": "small", "name": "Small", "model": "acme/small", "use_local": False},
                {"id": "large", "name": "Large", "model": "acme/large", "use_local": False}],
    "default": "small", "reads": ["conversation"],
}
LOCAL_POLICY = {**POLICY, "options": [{"id": "small", "name": "Small", "model": "local-small", "use_local": True}]}
SELECTED = {"status": "selected", "model": "acme/large", "reason": "a long design question"}
LARGE_APPROVAL = "approval:acme/large:confirmed-recipient"


class Store:
    """``task_store.patch_document``: None from the mutator writes nothing; the current document is returned.
    ``fail_on`` refuses a write, ``lose_on`` answers the document as another writer left it."""

    def __init__(self, row: dict):
        self.row, self.fail_on, self.lose_on = row, None, None

    def patch(self, root, task_id, mutator):
        updated = mutator(dict(self.row))
        if updated is None:
            return dict(self.row)
        if self.fail_on and self.fail_on(updated):
            raise OSError("store busy")
        if self.lose_on and self.lose_on(updated):
            return dict(self.row)
        self.row = {**updated, "task_id": task_id}
        return dict(self.row)


class Crash(BaseException):
    """The worker process ends mid-call: nothing after the dispatch runs."""


def _row(task_id="t1", lead=None, intent=None) -> dict:
    return {"id": task_id, "metadata": {LEAD: dict(lead or {"source": "room", **CLOUD}),
                                        INTENT: dict(intent or {"revision": "r1", "room": ""})}}


def _act(row: dict, lead: dict, action="set") -> dict:
    """``row`` after my human's model act for its work (``owner_model.admit``: its lead and its durable receipt)."""
    return {**row, "metadata": {**row.get("metadata", {}), LEAD: dict(lead)},
            "owner_model": {"request_id": "rq-1", "action": action, "receipts": {"rq-1": {"ok": True}}}}


def _ctx(task_id, metadata) -> SimpleNamespace:
    return SimpleNamespace(task_id=task_id, task_attempt=1, task_metadata=metadata, task_depth=0, drive_root="root")


@pytest.fixture
def world(monkeypatch):
    from ouroboros import extension_routing, routing_policy, task_store

    state = SimpleNamespace(policy=POLICY, saved=POLICY, revision="r1", after=None, permitted=None, pays=False,
                            answer={"option": "large", "reason": "a long design question"}, error=None, crash=None,
                            calls=[], opening=("acme/cloud-ordinary", False), sources_error=None, state=None,
                            window=None, left=None, recipient="confirmed-recipient", reads=[],
                            publication={"permissions": frozenset({"read_sources"})})
    store = Store(_row())
    state.store = store

    def revision(settings=None):
        if state.after is not None and state.calls:
            return state.after
        return state.revision

    def profile(settings=None):
        if callable(state.state):
            return state.state()
        if isinstance(state.state, str):
            return state.state, None
        return ("active", state.policy) if state.policy else ("off", None)

    def permitted(route):
        return bool(state.permitted(route)) if state.permitted else True

    def availability(revision, settings=None):
        if not state.policy or revision != state.revision:
            return {}
        return {option["id"]: permitted(option) for option in state.policy["options"]}

    def approval(route, settings=None):
        if (not state.policy or state.state == "unreadable" or not permitted(route) or not any(
                all(option[key] == route[key] for key in ("model", "use_local")) for option in state.policy["options"])):
            return ""
        return f"approval:{route['model']}:{state.recipient}"

    monkeypatch.setattr(routing_policy, "active_profile", profile)
    monkeypatch.setattr(routing_policy, "get_policy", lambda settings=None: profile()[1])
    monkeypatch.setattr(routing_policy, "policy_revision", revision)
    monkeypatch.setattr(routing_policy, "saved_profile", lambda settings=None: {"policy": state.saved})
    monkeypatch.setattr(routing_policy, "normalize_policy", lambda raw: raw)
    monkeypatch.setattr(routing_policy, "ask_binding", lambda skill, router=False, settings=None: (
        {**state.policy["evaluator"], "reads": state.policy["reads"]} if profile()[1] and router else None))
    monkeypatch.setattr(routing_policy, "permitted_route", lambda route, settings=None: permitted(route))
    monkeypatch.setattr(routing_policy, "lead_approval", approval)
    monkeypatch.setattr(routing_policy, "option_availability", availability)
    monkeypatch.setattr(task_store, "patch_document", store.patch)
    monkeypatch.setattr(usage_admission, "needs_paid_admission", lambda work, root=None: state.pays)
    monkeypatch.setattr(route_rules, "_opening", lambda task, metadata: state.opening)
    monkeypatch.setattr(route_rules, "_window", lambda evaluator: state.window)
    monkeypatch.setattr(route_rules, "_time_left", lambda ctx, task: state.left() if callable(state.left) else state.left)

    def sources(task, *, ctx, reads):
        state.reads.append(reads)
        if state.sources_error:
            raise ValueError(state.sources_error)
        return SimpleNamespace(request={"room": {"kind": "project", "name": "Room"}, "work": {"text": "hi"}})

    def dispatch(ctx, router, request, *, sources, deadline, publication):
        assert publication is state.publication
        state.calls.append({"router": router, "request": request, "mark": state.store.row.get(route_rules.MARK_KEY),
                            "local": state.store.row.get(route_rules.LOCAL_KEY), "deadline": deadline,
                            "revision": ctx.task_metadata.get(REVISION)})
        if state.crash:
            raise state.crash
        if state.error:
            raise HostCallError(state.error)
        return state.answer

    monkeypatch.setattr(work_sources, "open_work_sources", sources)
    monkeypatch.setattr(extension_routing, "model_router_publication", lambda router: state.publication)
    monkeypatch.setattr(extension_routing, "dispatch_model_router", dispatch)
    return state


def _work(intent=None, lead=None, task_id="t1"):
    metadata = {LEAD: dict(lead or {"source": "room", **CLOUD}), INTENT: dict(intent or {"revision": "r1", "room": ""})}
    return _ctx(task_id, metadata), {"id": task_id, "metadata": dict(metadata)}, metadata


# --- admission -----------------------------------------------------------------------------------------------------


def test_admission_carries_ordinary_lead_and_intent_without_reading_recipients(monkeypatch):
    from ouroboros import routing_policy

    for name in ("get_policy", "active_profile", "permitted_route", "ask_binding", "option_availability"):
        monkeypatch.setattr(routing_policy, name, lambda *a, **k: pytest.fail("no recipient reads at admission"))
    seen = []
    monkeypatch.setattr(routing_policy, "policy_revision", lambda settings=None: seen.append(settings) or "r9")
    rules = {"kind": "rules", "fallback": {"kind": "model", **LOCAL}, "fallback_copied": True}
    carriers = route_rules.admission_carriers(rules, False, "p1", {"k": "v"})
    assert carriers[LEAD] == {"source": "room", **LOCAL, "copied": True}  # the local ordinary, never Main
    assert carriers[INTENT] == {"revision": "r9", "room": "p1"} and seen == [{"k": "v"}]
    # Under Q without a settings snapshot the intent is carried without a revision that could authorize a router.
    assert route_rules.admission_carriers(rules, False, "p1", None)[INTENT] == {"revision": "", "room": "p1"}
    assert len(seen) == 1
    # The acceptance's own revision is kept as given; a Main-following ordinary records the follow.
    main_rules = {"kind": "rules", "fallback": {"kind": "main"}}
    assert route_rules.admission_carriers(main_rules, False, "", None, "r2") == {
        LEAD: {"source": "main"}, INTENT: {"revision": "r2", "room": ""}}
    assert route_rules.admission_carriers({"kind": "model", **CLOUD}, False, "", None) == {
        LEAD: {"source": "room", **CLOUD}}


def test_admission_records_local_only_rules_from_the_same_settings(monkeypatch):
    from ouroboros import routing_policy

    read = []
    monkeypatch.setattr(routing_policy, "policy_revision", lambda settings=None: "r3")
    monkeypatch.setattr(routing_policy, "saved_profile", lambda settings=None: read.append(settings) or {
        "policy": LOCAL_POLICY})
    monkeypatch.setattr(routing_policy, "normalize_policy", lambda raw: raw)
    rules = {"kind": "rules", "fallback": {"kind": "model", **LOCAL}}
    assert route_rules.admission_carriers(rules, False, "p1", {"k": "v"})[INTENT] == {
        "revision": "r3", "room": "p1", "local_only": True}
    assert read == [{"k": "v"}]  # the very settings the door read before Q, not a second read
    # An acceptance's own word stands as given.
    assert "local_only" not in route_rules.admission_carriers(rules, False, "p1", {"k": "v"}, local_only=False)[INTENT]


def test_admission_distinguishes_no_saved_policy_from_an_unknown_settings_read():
    from ouroboros.routing_policy import SETTINGS_KEY

    rules = {"kind": "rules", "fallback": {"kind": "model", **LOCAL}}
    assert route_rules.admission_carriers(rules, False, "", {})[INTENT]["policy_absent"] is True
    assert "policy_absent" not in route_rules.admission_carriers(rules, False, "", None)[INTENT]
    assert "policy_absent" not in route_rules.admission_carriers(rules, False, "", {SETTINGS_KEY: "bad"})[INTENT]


def test_new_work_carriers_keep_the_acceptance_revision_room_and_local_only():
    assigned = {"model_choice": {"kind": "rules", "fallback": {"kind": "model", **CLOUD}},
                "processing_choice": "", "routing_revision": "r7", "routing_room": "p1"}
    carriers = route_choice.new_work_carriers(assigned)
    assert carriers[LEAD] == {"source": "room", **CLOUD}
    assert carriers[INTENT] == {"revision": "r7", "room": "p1"}  # the destination its acceptance read
    assert route_choice.new_work_carriers({**assigned, "routing_local_only": True})[INTENT] == {
        "revision": "r7", "room": "p1", "local_only": True}
    main = {**assigned, "routing_room": ""}  # the Main chat's rules: work without a room
    assert route_choice.new_work_carriers(main)[INTENT] == {"revision": "r7", "room": ""}
    off = {**main, "routing_revision": "", "routing_policy_absent": True}
    assert route_choice.new_work_carriers(off)[INTENT] == {"revision": "", "room": "", "policy_absent": True}


# --- the decision ----------------------------------------------------------------------------------------------------


def test_selected_option_is_recorded_before_it_runs_and_router_asked_once(world):
    ctx, task, metadata = _work()
    assert route_rules.decide(ctx, task, metadata) is None
    call, = world.calls
    assert call["mark"]["revision"] == "r1" and call["revision"] == "r1"  # durable mark before the dispatch
    assert call["local"] is None  # rules that may reach the cloud record no local-only fact
    request = call["request"]
    assert [o["available"] for o in request["options"]] == [True, True]
    assert request["schema"] == "ouroboros.model_route/1" and request["default"] == "small"
    assert request["model"] == {"name": "acme/evaluator", "context_tokens": None}  # the router's own model
    assert request["work"] == {"text": "hi"} and request["rules"] == POLICY["rules"]
    lead = {"source": "rules", "model": "acme/large", "use_local": False}
    assert metadata[LEAD] == lead and world.store.row["metadata"][LEAD] == lead
    assert metadata[APPROVAL] == world.store.row["metadata"][APPROVAL] == LARGE_APPROVAL
    assert world.store.row[route_rules.RESULT_KEY] == SELECTED and ctx.model_routing_result == SELECTED
    # A retry of this work adopts the decision: the router is never asked again.
    ctx2, task2, metadata2 = _work()
    assert route_rules.decide(ctx2, task2, metadata2) is None
    assert len(world.calls) == 1 and metadata2[LEAD] == lead and ctx2.model_routing_result == SELECTED
    assert metadata2[REVISION] == "r1" and metadata2[APPROVAL] == LARGE_APPROVAL


def test_the_accepted_router_reason_survives_record_and_continue_verbatim(world):
    from ouroboros.contracts.model_routing import REASON_MAX_CHARS, route_answer

    tail = "\n\n  Qualification: leave the ordinary choice for unrelated work."
    reason = "a" * (REASON_MAX_CHARS - len(tail)) + tail
    world.answer = route_answer({"option": "large", "reason": reason},
                               {"options": [{"id": "large", "available": True}]})
    ctx, task, metadata = _work()
    assert route_rules.decide(ctx, task, metadata) is None
    stored = world.store.row[route_rules.RESULT_KEY]
    assert stored["reason"] == ctx.model_routing_result["reason"] == reason
    assert route_rules.carried(world.store.row)[INTENT]["carried"] == stored


def test_the_router_reads_its_models_window_only_from_held_evidence(world):
    world.window = 120000
    ctx, task, metadata = _work()
    route_rules.decide(ctx, task, metadata)
    assert world.calls[0]["request"]["model"] == {"name": "acme/evaluator", "context_tokens": 120000}


def test_an_option_without_its_recipient_now_is_offered_as_unavailable(world):
    world.permitted = lambda route: route["model"] != "acme/large"
    world.answer = {"option": "small", "reason": "short"}
    ctx, task, metadata = _work()
    route_rules.decide(ctx, task, metadata)
    assert [(o["id"], o["available"], o["reason"]) for o in world.calls[0]["request"]["options"]] == [
        ("small", True, ""), ("large", False, "Not confirmed now.")]
    assert metadata[LEAD]["model"] == "acme/small"


def test_abstention_takes_the_policy_default(world):
    world.answer = None
    ctx, task, metadata = _work()
    route_rules.decide(ctx, task, metadata)
    assert metadata[LEAD]["model"] == "acme/small" and ctx.model_routing_result["status"] == "default"


@pytest.mark.parametrize("code", ["failed", "invalid", "deadline", "not_permitted", "context_overflow"])
def test_router_refusal_keeps_the_ordinary_carrier(world, code):
    world.error = code
    ctx, task, metadata = _work()
    assert route_rules.decide(ctx, task, metadata) is None
    assert metadata[LEAD] == {"source": "room", **CLOUD}
    assert ctx.model_routing_result["status"] == "unavailable"
    assert ctx.model_routing_result["model"] == "acme/cloud-ordinary"
    assert "Traceback" not in ctx.model_routing_result["reason"]
    if code in ("deadline", "context_overflow"):  # the host's own words for what happened to the router's request
        assert ctx.model_routing_result["reason"] == route_rules._WORDS[code]


def test_an_option_whose_model_would_be_paid_at_the_reached_limit_is_not_offered(world, monkeypatch):
    seen = []

    def refusals(works, *, root=None, read="cache", wait=None):  # the budget's own reading: the large model pays
        seen.append((dict(works), read))
        return {key: key == "large" for key in works}

    monkeypatch.setattr(usage_admission, "task_route", lambda work: (work["metadata"][LEAD]["model"], False, "", False))
    monkeypatch.setattr(usage_admission, "global_limit_refusals", refusals)
    world.answer = {"option": "small", "reason": "short"}
    ctx, task, metadata = _work()
    route_rules.decide(ctx, task, metadata)
    assert seen == [({"small": ("acme/small", False, "", False), "large": ("acme/large", False, "", False)}, "fetch")]
    assert [(o["id"], o["available"], o["reason"]) for o in world.calls[0]["request"]["options"]] == [
        ("small", True, ""), ("large", False, route_rules._PAID)]
    assert metadata[LEAD]["model"] == "acme/small"
    # An unreadable ledger offers every option: the first call's own reservation decides then.
    def unreadable(works, **_kw):
        raise OSError("ledger busy")

    world.store.row = _row()
    monkeypatch.setattr(usage_admission, "global_limit_refusals", unreadable)
    ctx, task, metadata = _work()
    route_rules.decide(ctx, task, metadata)
    assert [o["available"] for o in world.calls[1]["request"]["options"]] == [True, True]


def test_stop_and_lost_consent_end_the_turn_without_a_fallback(world):
    world.error = "stopped"
    ctx, task, metadata = _work()
    halt = route_rules.decide(ctx, task, metadata)
    text, usage = route_rules.halt_terminal(halt)
    assert usage["execution_status"] == "cancelled" and usage["reason_code"] == "model_routing_stopped"
    assert usage[route_rules.RESULT_KEY]["model"] == "" and text
    assert world.store.row[route_rules.HALT_KEY]["kind"] == "stopped"
    world.store.row = _row()
    world.error = "recipient_unconfirmed"
    ctx, task, metadata = _work()
    halt = route_rules.decide(ctx, task, metadata)
    assert halt["kind"] == "consent" and metadata[LEAD] == {"source": "room", **CLOUD}
    assert route_rules.halt_terminal(halt)[1]["execution_status"] == "infra_failed"
    assert world.store.row[route_rules.HALT_KEY] == {"kind": "consent", "detail": "recipient_unconfirmed"}


@pytest.mark.parametrize("state,kind,code", [("recipient_unconfirmed", "consent", "model_routing_unconfirmed"),
                                             ("unreadable", "unread", "model_routing_unreadable")])
@pytest.mark.parametrize("marked", [False, True], ids=["fresh", "after an earlier dispatch"])
def test_lost_consent_or_unread_rules_halt_before_any_other_model(world, state, kind, code, marked):
    world.state = state
    if marked:
        world.store.row[route_rules.MARK_KEY] = {"token": "t1:1:old", "revision": "r1"}
    ctx, task, metadata = _work()
    halt = route_rules.decide(ctx, task, metadata)
    assert halt["kind"] == kind and world.calls == [] and metadata[LEAD] == {"source": "room", **CLOUD}
    assert route_rules.halt_terminal(halt)[1]["reason_code"] == code
    assert world.store.row[route_rules.RESULT_KEY]["model"] == "" and world.store.row[route_rules.HALT_KEY]["kind"] == kind


def test_a_router_failure_after_consent_fell_meanwhile_halts(world):
    world.error = "failed"
    world.state = lambda: ("recipient_unconfirmed", None) if world.calls else ("active", world.policy)
    ctx, task, metadata = _work()
    assert route_rules.decide(ctx, task, metadata)["kind"] == "consent"
    assert metadata[LEAD] == {"source": "room", **CLOUD} and len(world.calls) == 1


def test_a_halt_repeats_until_my_humans_model_act_and_a_stop_stands_over_it(world):
    world.state = "recipient_unconfirmed"
    ctx, task, metadata = _work()
    assert route_rules.decide(ctx, task, metadata)["kind"] == "consent"
    world.state = None  # the consent stands again: still no router, no other model for this work
    held = dict(world.store.row)
    ctx, task, metadata = _work()
    halt = route_rules.decide(ctx, task, metadata)
    assert halt["kind"] == "consent" and world.calls == [] and world.store.row == held
    owner = {"source": "owner", "model": "acme/pinned", "use_local": False}
    world.store.row = _act(world.store.row, owner)  # my human chose this work's model
    ctx, task, metadata = _work()
    assert route_rules.decide(ctx, task, metadata) is None and metadata[LEAD] == owner and world.calls == []
    # A Stop is never undone by a model choice.
    world.store.row = _row()
    world.error = "stopped"
    ctx, task, metadata = _work()
    assert route_rules.decide(ctx, task, metadata)["kind"] == "stopped"
    world.store.row = _act(world.store.row, owner)
    ctx, task, metadata = _work()
    assert route_rules.decide(ctx, task, metadata)["kind"] == "stopped" and len(world.calls) == 1


def test_chosen_option_that_lost_its_agreement_after_the_router_halts(world):
    world.permitted = lambda route: not (world.calls and route["model"] == "acme/large")
    ctx, task, metadata = _work()
    assert route_rules.decide(ctx, task, metadata)["kind"] == "consent"
    assert metadata[LEAD] == {"source": "room", **CLOUD}


def test_rules_changed_while_the_router_ran_keep_the_ordinary(world):
    world.after = "r2"
    ctx, task, metadata = _work()
    assert route_rules.decide(ctx, task, metadata) is None
    assert metadata[LEAD] == {"source": "room", **CLOUD} and ctx.model_routing_result["status"] == "unavailable"
    assert ctx.model_routing_result["reason"] == route_rules._WORDS["changed"]


def test_an_earlier_dispatch_is_never_replayed(world):
    world.store.row[route_rules.MARK_KEY] = {"token": "t1:1:old", "revision": "r1"}
    ctx, task, metadata = _work()
    assert route_rules.decide(ctx, task, metadata) is None
    assert world.calls == [] and ctx.model_routing_result["status"] == "unavailable"
    assert ctx.model_routing_result["reason"] == route_rules._WORDS["unknown"]


def test_changed_or_removed_rules_never_reach_the_router(world):
    ctx, task, metadata = _work({"revision": "r0", "room": ""})
    route_rules.decide(ctx, task, metadata)
    assert world.calls == [] and ctx.model_routing_result["reason"] == route_rules._WORDS["changed"]
    world.store.row = _row()
    ctx, task, metadata = _work({"revision": "", "room": ""})  # legacy or unreadable acceptance
    route_rules.decide(ctx, task, metadata)
    assert world.calls == [] and ctx.model_routing_result["reason"] == route_rules._WORDS["unbound"]
    world.store.row = _row()
    world.policy = world.saved = None  # my human turned the rules off: the ordinary carrier runs as admitted
    ctx, task, metadata = _work()
    route_rules.decide(ctx, task, metadata)
    assert world.calls == [] and metadata[LEAD] == {"source": "room", **CLOUD}
    assert ctx.model_routing_result == {"status": "unavailable", "model": "acme/cloud-ordinary",
                                        "reason": route_rules._WORDS["off"]}


def test_local_only_rules_never_reach_the_cloud_on_their_own(world):
    # The admission fact stands after the rules are removed: the cloud ordinary never runs for this work.
    world.policy = world.saved = None
    ctx, task, metadata = _work({"revision": "r1", "room": "", "local_only": True})
    halt = route_rules.decide(ctx, task, metadata)
    assert halt["kind"] == "local" and world.calls == []
    assert world.store.row[route_rules.LOCAL_KEY] is True and world.store.row[route_rules.HALT_KEY]["kind"] == "local"
    assert route_rules.halt_terminal(halt)[1]["reason_code"] == "model_routing_local"
    # Saved local-only rules keep a Send's work here too, whatever its acceptance said.
    world.store.row = _row()
    world.policy = world.saved = LOCAL_POLICY
    ctx, task, metadata = _work({"revision": "r0", "room": ""})
    assert route_rules.decide(ctx, task, metadata)["kind"] == "local" and world.calls == []
    # A local ordinary carrier runs, and keeps the work here.
    world.store.row = _row(lead={"source": "room", **LOCAL})
    world.policy = world.saved = None
    world.opening = ("local-ordinary", True)
    ctx, task, metadata = _work({"revision": "r1", "room": "", "local_only": True}, lead={"source": "room", **LOCAL})
    assert route_rules.decide(ctx, task, metadata) is None
    assert ctx.model_routing_result == {"status": "unavailable", "model": "local-ordinary",
                                        "reason": route_rules._WORDS["off"]}
    assert route_rules.keeps_local(ctx, "acme/cloud-fallback", False) is True
    assert route_rules.keeps_local(ctx, "local-other", True) is False
    ctx.task_metadata[LEAD] = {"source": "owner", **CLOUD}  # my human changed this work's model
    assert route_rules.keeps_local(ctx, "acme/cloud-fallback", False) is False


def test_the_local_only_fact_written_with_the_mark_outlives_a_crash_and_the_rules(world):
    world.policy = world.saved = LOCAL_POLICY
    world.crash = Crash()
    ctx, task, metadata = _work()  # a Send's intent says nothing of local-only (``new_work_choice``)
    with pytest.raises(Crash):
        route_rules.decide(ctx, task, metadata)
    assert world.calls[0]["local"] is True and route_rules.RESULT_KEY not in world.store.row
    world.crash, world.policy, world.saved = None, POLICY, POLICY  # the rules offer the cloud now
    ctx, task, metadata = _work()
    halt = route_rules.decide(ctx, task, metadata)
    assert halt["kind"] == "local" and len(world.calls) == 1  # never asked again, never sent to the cloud


def test_my_humans_switch_refusal_keeps_local_only_work_here(world):
    from ouroboros.tools.control_models import tactical_switch_refusal

    ctx, _, _ = _work({"revision": "r1", "room": "", "local_only": True}, lead={"source": "rules", **LOCAL})
    assert "keep it on this computer" in tactical_switch_refusal(ctx, "acme/cloud-fallback", False)


def test_paid_router_at_reached_limit_keeps_the_ordinary_unpaid(world):
    world.pays = True
    ctx, task, metadata = _work()
    route_rules.decide(ctx, task, metadata)
    assert world.calls == [] and ctx.model_routing_result["reason"] == route_rules._WORDS["limit"]


@pytest.mark.parametrize("has_grant", [False, True])
def test_router_source_acquisition_uses_its_publication_permissions(world, has_grant):
    world.publication = {"permissions": frozenset({"read_sources"} if has_grant else ())}
    ctx, task, metadata = _work()
    assert route_rules.decide(ctx, task, metadata) is None
    assert world.reads == [POLICY["reads"] if has_grant else []]
    assert len(world.calls) == 1 and ctx.model_routing_result == SELECTED


def test_absent_router_is_unavailable_without_opening_sources_or_marking_dispatch(world):
    world.publication = None
    ctx, task, metadata = _work()
    assert route_rules.decide(ctx, task, metadata) is None
    assert world.reads == [] and world.calls == [] and route_rules.MARK_KEY not in world.store.row
    assert ctx.model_routing_result["status"] == "unavailable" and metadata[LEAD] == {"source": "room", **CLOUD}


def test_unreadable_sources_never_dispatch(world):
    world.sources_error = "unbound"
    ctx, task, metadata = _work()
    route_rules.decide(ctx, task, metadata)
    assert world.calls == [] and ctx.model_routing_result["status"] == "unavailable"


def test_owner_act_before_the_decision_stands(world):
    owner = {"source": "owner", "model": "acme/pinned", "use_local": False}
    world.store.row = _act(_row(), owner)
    ctx, task, metadata = _work()
    assert route_rules.decide(ctx, task, metadata) is None
    assert world.calls == [] and metadata[LEAD] == owner and not hasattr(ctx, "model_routing_result")
    assert INTENT not in metadata  # their choice came first: the rules decide nothing for this work
    # The queue row already mirrors their act (``owner_model._mirror_route_metadata``): it is still theirs.
    ctx, task, metadata = _work(lead=owner)
    assert route_rules.decide(ctx, task, metadata) is None and world.calls == [] and metadata[LEAD] == owner
    # An explicit Follow of Main is their choice too, and local-only rules no longer hold the work here.
    world.store.row = _act(_row(), {"source": "main"}, action="follow")
    ctx, task, metadata = _work({"revision": "r1", "room": "", "local_only": True}, lead={"source": "main"})
    assert route_rules.decide(ctx, task, metadata) is None and world.calls == [] and metadata[LEAD] == {"source": "main"}
    assert route_rules.keeps_local(ctx, "acme/cloud-fallback", False) is False
    # A lead that names my human without their act's durable receipt is no act of theirs: the rules decide.
    world.store.row = {**_row(), "metadata": {**_row()["metadata"], LEAD: owner}}
    ctx, task, metadata = _work(lead=owner)
    assert route_rules.decide(ctx, task, metadata) is None and len(world.calls) == 1


def test_unsaved_decision_ends_the_turn(world):
    world.store.fail_on = lambda row: route_rules.RESULT_KEY in row and row[route_rules.RESULT_KEY]["model"]
    ctx, task, metadata = _work()
    halt = route_rules.decide(ctx, task, metadata)
    assert halt["kind"] == "unrecorded" and metadata[LEAD] == {"source": "room", **CLOUD}
    assert len(world.calls) == 1


def test_inherited_rules_yield_to_a_destination_that_binds_its_model(world):
    ctx, task, metadata = _work({"revision": "r1", "room": "p2", "inherited": True})
    task["project_id"] = "p2"
    assert route_rules.decide(ctx, task, metadata) is None
    assert world.calls == [] and INTENT not in metadata
    ctx, task, metadata = _work({"revision": "r1", "room": "p2", "inherited": True},
                                lead={"source": "room", **CLOUD, "copied": True})
    task["project_id"] = "p2"
    route_rules.decide(ctx, task, metadata)
    assert len(world.calls) == 1  # a copied model binds nothing: the starter's rules decide this work


def test_a_continue_keeps_the_same_works_decision_and_never_routes_again(world, monkeypatch):
    from ouroboros import routing_policy

    ctx, task, metadata = _work()
    route_rules.decide(ctx, task, metadata)
    kept = route_rules.carried(world.store.row)
    expected = {INTENT: {"decided": "selected", "carried": SELECTED}, REVISION: "r1", APPROVAL: LARGE_APPROVAL}
    assert kept == expected
    seen = []
    monkeypatch.setattr(routing_policy, "lead_dispatch", lambda model, use_local, approval: seen.append(
        approval) or nullcontext())
    # The mark stays on the original work, but both successors keep the admitted lead on the same approval.
    world.revision = "r2"  # only the instruction changed
    for task_id in ("t2", "t3"):
        successor = {LEAD: dict(world.store.row["metadata"][LEAD]), **kept}
        world.store.row = {"id": task_id, "metadata": dict(successor)}
        follow = _ctx(task_id, successor)
        assert route_rules.decide(follow, {"id": task_id, "metadata": dict(successor)}, successor) is None
        assert len(world.calls) == 1 and follow.model_routing_result == SELECTED
        assert world.store.row[route_rules.RESULT_KEY] == SELECTED
        with route_rules.lead_send(follow, "acme/large", False, nullcontext()):
            pass
        kept = route_rules.carried(world.store.row)
        assert kept == expected
    assert seen == [LARGE_APPROVAL, LARGE_APPROVAL]
    # An ask of unknown outcome is carried as unavailable, with the local-only fact: never the cloud, never again.
    world.store.row = {**_row("t4"), route_rules.MARK_KEY: {"token": "t4:1:x", "revision": "r1"},
                       route_rules.LOCAL_KEY: True}
    kept = route_rules.carried(world.store.row)
    assert kept[INTENT] == {"decided": "unavailable", "local_only": True, "carried": {
        "status": "unavailable", "model": "", "reason": route_rules._WORDS["unknown"]}}
    successor = {LEAD: {"source": "room", **CLOUD}, **kept}
    world.store.row = {"id": "t5", "metadata": dict(successor)}
    follow = _ctx("t5", successor)
    assert route_rules.decide(follow, {"id": "t5", "metadata": dict(successor)}, successor)["kind"] == "local"
    assert len(world.calls) == 1
    # Undecided work keeps its intent; work the rules do not route keeps nothing of them.
    assert route_rules.carried(_row("t6")) == {INTENT: {"revision": "r1", "room": ""}}
    assert route_rules.carried({"id": "t7", "metadata": {LEAD: {"source": "room", **CLOUD}}}) == {}


@pytest.mark.parametrize("kind,detail", [("consent", "recipient_unconfirmed"), ("unread", "unreadable"),
                                         ("stopped", "stopped")])
def test_a_continue_ends_on_its_predecessors_very_halt(world, kind, detail):
    world.store.row = {**_row("h1"), route_rules.MARK_KEY: {"token": "h1:1:x", "revision": "r1"},
                       route_rules.RESULT_KEY: {"status": "unavailable", "model": "", "reason": "x"},
                       route_rules.HALT_KEY: {"kind": kind, "detail": detail}}
    kept = route_rules.carried(world.store.row)
    assert kept[INTENT]["halt"] == {"kind": kind, "detail": detail} and kept[INTENT]["decided"] == "unavailable"
    # Its consent stands again meanwhile: the successor still ends the same way, with no router and no other model.
    for task_id in ("h2", "h3"):  # and so does a Continue of that one
        successor = {LEAD: {"source": "room", **CLOUD}, **kept}
        world.store.row = {"id": task_id, "metadata": dict(successor)}
        halt = route_rules.decide(_ctx(task_id, successor), {"id": task_id, "metadata": dict(successor)}, successor)
        assert halt["kind"] == kind and world.calls == [] and successor[LEAD] == {"source": "room", **CLOUD}
        assert world.store.row[route_rules.HALT_KEY] == {"kind": kind, "detail": detail}
        kept = route_rules.carried(world.store.row)
    # My human's own model act on a successor stands over a carried halt, but never over a Stop.
    owner = {"source": "owner", "model": "acme/pinned", "use_local": False}
    successor = {LEAD: {"source": "room", **CLOUD}, **kept}
    world.store.row = _act({"id": "h4", "metadata": dict(successor)}, owner)
    held = route_rules.decide(_ctx("h4", successor), {"id": "h4", "metadata": dict(successor)}, successor)
    assert (held["kind"] == "stopped") if kind == "stopped" else (held is None and successor[LEAD] == owner)
    # And their act on the predecessor itself carries on as its lead, with nothing of the rules (but over a Stop).
    acted = _act({**_row("h5"), route_rules.HALT_KEY: {"kind": kind, "detail": detail}}, owner)
    assert (route_rules.carried(acted) != {}) is (kind == "stopped")


def test_an_unsaved_record_never_lets_the_work_go_on(world):
    # The router failed, and the ordinary carrier's record could not be written: nothing runs on it.
    world.error = "failed"
    world.store.fail_on = lambda row: (row.get(route_rules.RESULT_KEY) or {}).get("model") == "acme/cloud-ordinary"
    ctx, task, metadata = _work()
    assert route_rules.decide(ctx, task, metadata)["kind"] == "unrecorded"
    assert world.store.row[route_rules.HALT_KEY]["kind"] == "unrecorded"
    # Another writer left the document without it: the same.
    world.store.row, world.store.fail_on = _row(), None
    world.store.lose_on = lambda row: (row.get(route_rules.RESULT_KEY) or {}).get("model") == "acme/cloud-ordinary"
    ctx, task, metadata = _work()
    assert route_rules.decide(ctx, task, metadata)["kind"] == "unrecorded"
    # A Continue's carried decision that could not be recorded on its own document does not run either.
    world.store.lose_on = lambda row: route_rules.RESULT_KEY in row and row[route_rules.RESULT_KEY]["model"]
    successor = {LEAD: {"source": "rules", "model": "acme/large", "use_local": False},
                 INTENT: {"decided": "selected", "carried": SELECTED}, REVISION: "r1", APPROVAL: LARGE_APPROVAL}
    world.store.row = {"id": "t2", "metadata": dict(successor)}
    assert route_rules.decide(_ctx("t2", successor), {"id": "t2", "metadata": dict(successor)},
                              successor)["kind"] == "unrecorded"
    assert len(world.calls) == 2  # each first work asked once; the Continue asked nothing


def test_a_spent_window_opens_no_lead_and_the_router_gets_only_what_remains(world):
    import time

    expired = {"status": "unavailable", "model": "", "reason": route_rules._WORDS["expired"]}
    world.left = 0.0
    ctx, task, metadata = _work()
    assert route_rules.decide(ctx, task, metadata) is None  # its own window ends the turn, as for any work
    assert world.calls == [] and ctx.model_routing_result == expired and metadata[LEAD] == {"source": "room", **CLOUD}
    assert world.store.row[route_rules.RESULT_KEY] == expired
    assert route_rules.MARK_KEY not in world.store.row and route_rules.HALT_KEY not in world.store.row
    # Never asked: a Continue, in a window of its own, may ask (also once the final record holds what it decided).
    assert route_rules.carried(world.store.row) == {INTENT: {"revision": "r1", "room": ""}}
    final = {**world.store.row, "metadata": {**world.store.row["metadata"], INTENT: metadata[INTENT]}}
    assert metadata[INTENT]["decided"] == "unavailable" and route_rules.carried(final) == {
        INTENT: {"revision": "r1", "room": ""}}
    # The router gets what remains of this work's time, beside its own bound.
    for left, bound in ((12.5, 12.5), (None, route_rules.DECISION_DEADLINE_SEC)):
        world.store.row, world.left = _row(), left
        before = time.monotonic()
        route_rules.decide(*_work())
        assert before < world.calls[-1]["deadline"] <= time.monotonic() + bound
    # A router that ran out of its own time leaves the ordinary carrier; one this work's time ran out under, no lead.
    world.error = "deadline"
    for spent, model in ((False, "acme/cloud-ordinary"), (True, "")):
        world.store.row, asked = _row(), len(world.calls)
        world.left = lambda: 0.0 if spent and len(world.calls) > asked else 50.0  # noqa: B023 -- read in this pass
        ctx, task, metadata = _work()
        assert route_rules.decide(ctx, task, metadata) is None and len(world.calls) == asked + 1
        assert ctx.model_routing_result["model"] == model and metadata[LEAD] == {"source": "room", **CLOUD}
        assert ctx.model_routing_result["reason"] == route_rules._WORDS["expired" if spent else "deadline"]


def test_start_intent_for_this_work_only(world, monkeypatch):
    from ouroboros import composer_cognition

    rooms = {"existing": {"id": "existing"}, "ruled": {"id": "ruled", "model_choice": {"kind": "rules"}}, "fresh": {}}
    monkeypatch.setattr(composer_cognition, "read_room", lambda root, pid, unregistered=False: rooms.get(pid))
    monkeypatch.setattr(composer_cognition, "model_choice_binds", lambda room: room.get("id") == "existing")
    monkeypatch.setattr(composer_cognition, "project_model_choice", lambda room: {
        "kind": (room.get("model_choice") or {}).get("kind", "main")})
    monkeypatch.setattr(composer_cognition, "main_chat_choice", lambda settings=None: {"model_choice": {"kind": "main"}})
    ctx, _, _ = _work()
    assert route_rules.start_intent(ctx, "existing") == ({}, "")
    assert route_rules.start_intent(ctx, "ruled") == ({}, "")  # its own rules decide its work
    fields, words = route_rules.start_intent(ctx, "fresh")
    assert fields == {INTENT: {"revision": "r1", "room": "fresh", "inherited": True}} and words
    assert route_rules.start_intent(SimpleNamespace(task_metadata={}), "fresh") == ({}, "")
    world.saved = LOCAL_POLICY
    assert route_rules.start_intent(ctx, "fresh")[0][INTENT]["local_only"] is True
    # A ruled lead may still be working when the evaluator becomes unconfirmed. New work keeps the intent and
    # local-only limit even if the Settings read itself can no longer recover the policy.
    for state, revision, kind in (("recipient_unconfirmed", "r1", "consent"), ("unreadable", "", "unread")):
        world.state, world.saved = state, None
        ctx.task_metadata[INTENT]["local_only"] = True
        fields, words = route_rules.start_intent(ctx, "fresh")
        assert fields[INTENT] == {"revision": revision, "room": "fresh", "inherited": True, "local_only": True}
        assert words and route_rules.start_intent(ctx, "existing") == ({}, "")
        inherited, task, metadata = _work(fields[INTENT], lead={"source": "room", **CLOUD, "copied": True})
        task["project_id"] = "fresh"
        world.store.row = _row(intent=fields[INTENT])
        assert route_rules.decide(inherited, task, metadata)["kind"] == kind
        assert not world.calls and world.store.row[route_rules.LOCAL_KEY] is True
    world.state = None
    world.policy = None
    assert route_rules.start_intent(ctx, "fresh") == ({}, "")


def test_window_is_read_from_held_evidence_and_never_fetched(monkeypatch):
    from ouroboros import capability_evidence, context_window, llm_routing

    asked = []
    monkeypatch.setattr(llm_routing, "resolve_target", lambda model, *a, **k: asked.append(model) or {
        "provider": "openrouter", "requested_model": model, "base_url": "https://router.example.invalid/v1"})
    monkeypatch.setattr(capability_evidence, "canonical_evidence_root", lambda: "evidence")

    def probe(root, **route):
        assert route["allow_fetch"] is False and route["include_response_limit"] is False
        return "held"

    held = context_window.WindowRecord("scope", total=context_window.WindowLimit(64000, "total", "declared"))

    def window(evidence, reserve, *, root=None, publish=True, observation_fp=None, **_):
        assert (evidence, reserve, root, publish, observation_fp) == ("held", 0, "evidence", False, "scope")
        return held

    monkeypatch.setattr(capability_evidence, "probe", probe)
    monkeypatch.setattr(context_window, "route_observation_scope", lambda route, settings, target=None: "scope")
    monkeypatch.setattr(context_window, "resolve_window", window)
    assert route_rules._window({"model": "acme/evaluator", "use_local": False}) == 64000
    assert route_rules._window({"model": "local-router", "use_local": True}) is None and asked == ["acme/evaluator"]
    held = context_window.WindowRecord("scope", input=context_window.WindowLimit(32000, "input", "accepted"))
    assert route_rules._window({"model": "acme/evaluator", "use_local": False}) is None
    monkeypatch.setattr(llm_routing, "resolve_target", lambda model, *a, **k: {"provider": "claudexor"})
    assert route_rules._window({"model": "claudexor::codex=router", "use_local": False}) is None
    monkeypatch.setattr(llm_routing, "resolve_target", lambda model, *a, **k: (_ for _ in ()).throw(ValueError("x")))
    assert route_rules._window({"model": "acme/evaluator", "use_local": False}) is None


# --- doors and sends -------------------------------------------------------------------------------------------------


def test_door_paths_and_refusal(world, monkeypatch):
    from ouroboros import model_slots, routing_policy, usage_admission

    monkeypatch.setattr(model_slots, "resolve_processing_preference", lambda *a, **kw: "")
    monkeypatch.setattr(usage_admission, "task_route", lambda work: (work["metadata"][LEAD]["model"], False, "", False))
    _, task, _ = _work()
    assert route_rules.door_paths(task, "fetch") == [[("acme/evaluator", False, "", False), ("acme/small", False, "", False)],
                                                    [("acme/evaluator", False, "", False), ("acme/large", False, "", False)]]
    monkeypatch.setattr(routing_policy, "get_policy", lambda settings=None: pytest.fail("supervisor doors read no recipients"))
    assert len(route_rules.door_paths(task, "warm")) == 2
    decided = {**task, "metadata": {**task["metadata"], INTENT: {"revision": "r1", "decided": "selected"}}}
    assert route_rules.door_paths(decided, "warm") == []
    free = {"acme/evaluator": False, "acme/small": False, "acme/large": True, "ordinary": True}
    paid = lambda route: free[route]  # noqa: E731
    assert route_rules.door_refuses([["ordinary"], ["acme/evaluator", "acme/small"]], paid) is False
    free["acme/evaluator"] = True
    assert route_rules.door_refuses([["ordinary"], ["acme/evaluator", "acme/small"]], paid) is True
    assert route_rules.door_refuses([["ordinary"], ["acme/small", None]], lambda r: None if r is None else free[r]) is None


def test_both_money_gates_price_the_evaluator_without_the_leads_tier_or_search(world, monkeypatch):
    from ouroboros import model_slots

    # The work's own sends ask for Fast and have server web search, the evaluator gets its own role's tariff.
    def preference(role, *, model, use_local):
        assert (role, model, use_local) == ("model_router", "acme/evaluator", False)
        return "standard"

    def lead_route(work):
        lead = work["metadata"][LEAD]
        return lead["model"], lead["use_local"], "fast", True

    free_evaluator = ("acme/evaluator", False, "standard", False)
    free_alternative = ("local-small", True, "fast", True)
    world.policy = world.saved = LOCAL_POLICY
    world.answer = {"option": "small", "reason": "here"}
    monkeypatch.setattr(model_slots, "resolve_processing_preference", preference)
    monkeypatch.setattr(usage_admission, "task_route", lead_route)
    monkeypatch.setattr(usage_admission, "needs_paid_admission", lambda work, *, root: work != free_evaluator)
    ctx, task, metadata = _work()
    paths = route_rules.door_paths(task, "fetch")
    assert paths[0] == [free_evaluator, free_alternative]
    assert route_rules.door_refuses(paths, lambda route: route not in (free_evaluator, free_alternative)) is False
    assert route_rules.decide(ctx, task, metadata) is None
    assert len(world.calls) == 1 and ctx.model_routing_result == {"status": "selected", "model": "local-small",
                                                                  "reason": "here"}


def _assert_changed_recipient_guidance(guidance):
    assert "was not asked" in guidance
    assert "recipient than the one confirmed" in guidance
    assert "check any work already done" in guidance
    assert "choose a model by name" in guidance
    assert "start a separate task" in guidance


def test_only_the_ruled_lead_send_passes_its_dispatch_guard(world, monkeypatch):
    from ouroboros import llm_attempt, loop_llm_call, routing_policy
    from ouroboros.llm_attempt import ProviderPolicyRefusal

    seen, entered = [], []

    @contextmanager
    def scope():
        entered.append("scope")
        yield

    monkeypatch.setattr(routing_policy, "lead_dispatch", lambda model, use_local, approval: seen.append(
        (model, use_local, approval)) or nullcontext())
    ctx, task, metadata = _work()
    route_rules.decide(ctx, task, metadata)
    with route_rules.lead_send(ctx, "acme/large", False, scope()):
        pass
    assert seen == [("acme/large", False, LARGE_APPROVAL)]
    with route_rules.lead_send(ctx, "acme/configured-fallback", False, scope()):  # its own authorization
        pass
    with route_rules.lead_send(SimpleNamespace(task_metadata={LEAD: {"source": "room", **CLOUD}}),
                               CLOUD["model"], False, scope()):
        pass
    assert len(seen) == 1 and entered == ["scope"] * 3

    def moved(model, use_local, approval):
        raise routing_policy.RoutingRecipientChanged("The chosen lead's recipient no longer matches.")

    monkeypatch.setattr(routing_policy, "lead_dispatch", moved)
    with pytest.raises(ProviderPolicyRefusal) as refused:  # typed and unsent: $0, and no other model of this round
        with route_rules.lead_send(ctx, "acme/large", False, scope()):
            pytest.fail("a lead whose recipient moved sends nothing")
    assert isinstance(refused.value, llm_attempt.RoutingRefusal) and entered == ["scope"] * 3
    assert refused.value.code == llm_attempt.ROUTING_WITHHELD
    _assert_changed_recipient_guidance(refused.value.presend_guidance)
    assert loop_llm_call.classify_llm_exception(refused.value).kind == loop_llm_call.HOST_DISPATCH_WITHHELD


def test_the_per_send_work_route_scope_carries_the_rules_guard(world, monkeypatch):
    from ouroboros import config, loop_llm_call, routing_policy, serving_preferences

    seen = []
    monkeypatch.setattr(routing_policy, "lead_dispatch", lambda model, use_local, approval: seen.append(
        (model, use_local, approval)) or nullcontext())
    monkeypatch.setattr(serving_preferences, "work_route_state", lambda ctx: SimpleNamespace(choice=lambda model: None))
    monkeypatch.setattr(config, "get_runtime_mode", lambda: "advanced")
    ruled = SimpleNamespace(task_metadata={LEAD: {"source": "rules", "model": "acme/large", "use_local": False},
                                           REVISION: "r1", APPROVAL: LARGE_APPROVAL})
    with loop_llm_call._main_work_route_scope(ruled, "acme/large", False):
        pass
    with loop_llm_call._main_work_route_scope(None, "acme/large", False):  # no work frame: no work layer at all
        pass
    assert seen == [("acme/large", False, LARGE_APPROVAL)]


def _met(ctx, model, role="", use_local=False):
    """The typed refusal one send of this work meets at its rules, or None when it leaves."""
    from ouroboros.llm_attempt import RoutingRefusal

    try:
        with route_rules.lead_send(ctx, model, use_local, nullcontext(), role=role):
            return None
    except RoutingRefusal as refused:
        return refused


def test_a_send_meets_the_rules_by_what_happened_to_their_consent(world, monkeypatch):
    from ouroboros import llm_attempt, loop_llm_call, routing_policy

    monkeypatch.setattr(routing_policy, "lead_dispatch", lambda *_a: nullcontext(), raising=False)
    ctx, task, metadata = _work()
    route_rules.decide(ctx, task, metadata)  # the rules chose acme/large under r1
    sends = [("acme/large", ""), ("acme/configured-fallback", "fallback:1"), ("acme/large", "fallback:1")]
    assert [_met(ctx, *each) for each in sends] == [None] * 3  # a fallback of the lead's name is its own route
    world.revision = "r2"  # text-only change: the lead and its recipient stay the same
    assert [_met(ctx, *each) for each in sends] == [None] * 3
    # The consent the lead's send stood on is gone: the host's veto over every send of this work, in my human's words.
    lost = [(dict(recipient="replacement"), "routing rules changed"),
            (dict(recipient="confirmed-recipient", permitted=lambda route: route["model"] != "acme/large"), "routing rules changed"),
            (dict(permitted=None, policy=None, revision=""), "are off now"),  # ``policy: null`` takes their grants
            (dict(policy=POLICY, permitted=lambda route: False, state="recipient_unconfirmed"), "is not confirmed now"),
            (dict(state="unreadable"), "could not be read now")]
    for change, words in lost:
        for key, value in change.items():
            setattr(world, key, value)
        for each in sends:
            refused = _met(ctx, *each)
            assert refused.code == llm_attempt.ROUTING_WITHHELD and words in refused.presend_guidance, (change, each)
            assert loop_llm_call.classify_llm_exception(refused).kind == loop_llm_call.HOST_DISPATCH_WITHHELD
    # Another recipient the rules need is unconfirmed while the lead's own grant stands: the lead's own send goes on
    # it, and no other model of the round is asked.
    world.state, world.revision = "recipient_unconfirmed", "r1"
    world.permitted = None
    assert _met(ctx, *sends[0]) is None
    assert [_met(ctx, *each).code for each in sends[1:]] == [llm_attempt.ROUTING_WITHHELD] * 2
    # My human's switch on this send's own wait card stands over the rules, with its own recipient.
    from ouroboros import model_wait

    card = SimpleNamespace(overrides={"lead": {"model": "acme/switched", "use_local": False}})
    monkeypatch.setattr(model_wait, "current_model_wait", lambda: card)
    assert _met(ctx, "acme/switched") is None


def test_a_stop_decides_before_the_rules_refuse_a_send(world, monkeypatch):
    from ouroboros import llm_attempt

    class Stopped(Exception):
        pass

    def stopped():  # this work's Stop, as the send window reads it
        raise Stopped

    ctx, task, metadata = _work()
    route_rules.decide(ctx, task, metadata)
    world.state = "recipient_unconfirmed"
    monkeypatch.setattr(llm_attempt, "require_physical_dispatch_window", stopped)
    with pytest.raises(Stopped):
        _met(ctx, "acme/configured-fallback", "fallback:1")


def test_a_queue_wait_and_an_engines_gates_ask_the_rules_again_and_a_helper_keeps_its_own(world, monkeypatch):
    from ouroboros import llm_attempt, routing_policy
    from ouroboros.physical_attempt_context import queue_wait_admission

    class Refused(Exception):  # a server engine's own not-dispatched error, built from the problem
        def __init__(self, problem):
            super().__init__(problem["message"])
            self.code = problem["code"]

    monkeypatch.setattr(routing_policy, "lead_dispatch", lambda *_a: nullcontext(), raising=False)
    ctx, task, metadata = _work()
    route_rules.decide(ctx, task, metadata)
    with pytest.raises(llm_attempt.RoutingRefusal) as refused:
        with route_rules.lead_send(ctx, "acme/configured-fallback", False, nullcontext(), role="fallback:1"):
            route_rules.refuse_in_flight(Refused)  # the consent stands: nothing
            queue_wait_admission()()
            world.state = "recipient_unconfirmed"  # it falls while this send waits for its slot
            with route_rules.helper_send():  # a caption prepared for it keeps its own authorization
                assert queue_wait_admission() is None
                route_rules.refuse_in_flight(lambda problem: pytest.fail("a helper is not this send"))
            with pytest.raises(Refused) as gate:
                route_rules.refuse_in_flight(Refused)
            assert gate.value.code == llm_attempt.ROUTING_WITHHELD and "not confirmed now" in gate.value.presend_guidance
            queue_wait_admission()()
            pytest.fail("a send whose consent fell while it waited is not sent")
    assert refused.value.code == llm_attempt.ROUTING_WITHHELD


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("prepared_anew", [False, True])
def test_a_lead_whose_accounting_waited_asks_the_rules_again_with_its_slot_free(
        world, monkeypatch, asynchronous, prepared_anew):
    """Ledger contention after the lead's send was prepared is a wait too: its physical sender asks the rules again
    before anything leaves, though no slot was waited for, and so does a sender prepared anew after that wait. An edit
    that leaves the lead its approval still sends."""
    from ouroboros import _usage_wait, llm_attempt, model_concurrency, routing_policy

    monkeypatch.setattr(routing_policy, "lead_dispatch", lambda *_a: nullcontext(), raising=False)
    monkeypatch.setattr(model_concurrency, "_cap", lambda _local: 0)
    ctx, task, metadata = _work()
    route_rules.decide(ctx, task, metadata)  # the rules chose acme/large under r1
    route, sent = {"provider": "test", "base_url": "https://provider.invalid/v1", "api_key": "fake-secret"}, []

    def send():
        sent.append(True)

    async def send_async():
        send()

    def leave(**change):
        with route_rules.lead_send(ctx, "acme/large", False, nullcontext()):
            sender = model_concurrency.limit_physical_send(route, send_async if asynchronous else send)
            _usage_wait._note_presend_wait()
            for key, value in change.items():  # while its dispatch waited for the ledger
                setattr(world, key, value)
            if prepared_anew:  # another protocol, or its request sealed again: a new sender with nothing to wait for
                sender = model_concurrency.limit_physical_send(route, send_async if asynchronous else send)
            asyncio.run(sender()) if asynchronous else sender()

    leave()
    leave(revision="r2")
    assert len(sent) == 2
    for change, words in ((dict(recipient="replacement"), "routing rules changed"), (dict(policy=None), "are off now")):
        with pytest.raises(llm_attempt.RoutingRefusal) as refused:
            leave(**change)
        assert refused.value.code == llm_attempt.ROUTING_WITHHELD and words in refused.value.presend_guidance
        world.recipient, world.policy = "confirmed-recipient", POLICY
    assert len(sent) == 2, "nothing was sent"


def test_a_gate_refusal_wrapped_before_dispatch_leaves_as_the_refusal_it_was(world, monkeypatch):
    from ouroboros import llm_attempt, routing_policy
    from ouroboros.usage_accounting import PhysicalAttemptPreparationFailed

    class Refused(Exception):  # a gate's own not-dispatched error, built from the problem
        def __init__(self, problem):
            super().__init__(problem["message"])
            self.code = problem["code"]

    def prepared(cause):  # ``usage_accounting._pre_dispatch_failure``: the attempt's wrapper, the error its cause
        raise PhysicalAttemptPreparationFailed("physical candidate preparation failed", attempt_id="a-1") from cause

    monkeypatch.setattr(routing_policy, "lead_dispatch", lambda *_a: nullcontext(), raising=False)
    ctx, task, metadata = _work()
    route_rules.decide(ctx, task, metadata)
    with pytest.raises(llm_attempt.RoutingRefusal) as refused:
        with route_rules.lead_send(ctx, "acme/configured-fallback", False, nullcontext(), role="fallback:1"):
            world.state = "recipient_unconfirmed"  # it falls while the attempt is prepared
            try:
                route_rules.refuse_in_flight(Refused)
            except Refused as gate:
                prepared(gate)
    assert refused.value.code == llm_attempt.ROUTING_WITHHELD and "not confirmed now" in refused.value.presend_guidance
    assert isinstance(refused.value.__cause__, PhysicalAttemptPreparationFailed)
    world.state = None  # an ordinary failure the attempt wrapped stays its own
    with pytest.raises(PhysicalAttemptPreparationFailed) as kept:
        with route_rules.lead_send(ctx, "acme/configured-fallback", False, nullcontext(), role="fallback:1"):
            prepared(OSError("disk full"))
    assert isinstance(kept.value.__cause__, OSError)


def test_the_pinned_lead_that_meets_another_recipient_where_it_leaves_is_withheld(world, monkeypatch):
    from ouroboros import llm_attempt, routing_policy
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.remote_recipients import SEND_REFUSAL

    class EngineRefused(RuntimeError):  # ``routing_policy.admit_subscription_gateway``: another store, tunnel or source
        def __init__(self, role):
            super().__init__("remote scope unconfirmed")
            self.code, self.model_role = SEND_REFUSAL, role

    def meets(error, model="acme/large", role=""):
        with route_rules.lead_send(ctx, model, False, nullcontext(), role=role):
            raise error

    monkeypatch.setattr(routing_policy, "lead_dispatch", lambda *_a: nullcontext(), raising=False)
    ctx, task, metadata = _work()
    route_rules.decide(ctx, task, metadata)
    wrapped = RuntimeError("preparation failed")
    wrapped.__cause__ = EngineRefused("lead")  # a physical attempt's wrapper keeps it as its explicit cause
    for error in (ConnectionUnavailable("fiction", "changed"), EngineRefused("lead"), EngineRefused(""), wrapped):
        with pytest.raises(llm_attempt.RoutingRefusal) as refused:
            meets(error)
        assert refused.value.code == llm_attempt.ROUTING_WITHHELD and refused.value.__cause__ is error
        _assert_changed_recipient_guidance(refused.value.presend_guidance)
    # An ordinary fault, a helper's own refusal inside the send, and an unpinned send's refusal stay their own.
    for error, model, role in ((ConnectionUnavailable("fiction", "missing"), "acme/large", ""),
                               (EngineRefused("vision"), "acme/large", ""),
                               (ConnectionUnavailable("fiction", "changed"), "acme/configured-fallback", "fallback:1")):
        with pytest.raises(type(error)) as kept:
            meets(error, model, role)
        assert kept.value is error


def test_my_humans_model_act_frees_the_work_from_its_rules_and_an_ordinary_carrier_does_not(world):
    local = {"revision": "r1", "room": "", "local_only": True}
    ctx, _, metadata = _work(dict(local), lead={"source": "main"})  # Main's ordinary carrier: no act of theirs
    assert route_rules.here_only(ctx) and route_rules.keeps_local(ctx, "acme/cloud-fallback", False)
    route_rules.owner_chose(metadata)  # their set, keep or explicit Follow in this turn (``owner_model.apply_current``)
    assert INTENT not in metadata and not route_rules.here_only(ctx)
    ctx, _, metadata = _work({**local, "decided": "selected"}, lead={"source": "rules", **LOCAL})
    route_rules.owner_chose(metadata)
    assert metadata[INTENT] == {"revision": "r1", "room": "", "decided": "selected"}  # the decision's record stays
    assert not route_rules.keeps_local(ctx, "acme/cloud-fallback", False)


def _local_only_work():
    return _work({"revision": "r1", "room": "", "local_only": True}, lead={"source": "rules", **LOCAL})[0]


def test_a_shared_cloud_vision_slot_never_captions_for_local_only_work(world, monkeypatch):
    from ouroboros import model_wait, vision_routing

    chosen, slot = [], [("acme/vision", False)]
    monkeypatch.setattr(vision_routing, "choose_image_model", lambda explicit, automatic, refused=None: (
        chosen.append((list(explicit), list(automatic))) or ("picked", [])))
    monkeypatch.setattr(route_choice, "model_role_slot_override", lambda binding: slot[0])
    wait = SimpleNamespace(overrides={}, tool_context=_local_only_work())
    monkeypatch.setattr(model_wait, "current_model_wait", lambda: wait)
    assert vision_routing.resolve_vision_caption_model(SimpleNamespace(), None) == "" and chosen == []
    slot[0] = ("local-vision", True)  # a vision slot that runs here captions for it, and nothing automatic does
    assert vision_routing.resolve_vision_caption_model(SimpleNamespace(), None) == "picked"
    assert chosen == [([("local-vision", True)], [])]
    wait.overrides["vision"] = {"model": "acme/switched", "use_local": False}  # my human's switch on its own card
    assert vision_routing.resolve_vision_caption_model(SimpleNamespace(), None) == "picked"
    assert chosen[-1] == ([("acme/switched", False)], [])


def test_an_image_query_of_local_only_work_asks_no_model_off_this_computer(world, monkeypatch):
    from ouroboros import vision_routing
    from ouroboros.tools import vision

    chosen = []
    monkeypatch.setattr(vision_routing, "choose_image_model", lambda explicit, automatic, refused=None: (
        chosen.append((list(explicit), list(automatic))) or ("picked", [])))
    monkeypatch.setattr(vision, "current_model_wait", lambda: None)
    monkeypatch.setattr(route_choice, "model_role_slot_override", lambda binding: ("acme/vision", False))
    work, here = _local_only_work(), "this work's routing rules keep it on this computer"
    assert vision._vlm_route(None, ctx=work) == ("", [("acme/vision", here)])
    assert vision._vlm_route(None, "acme/other", ctx=work) == ("", [("acme/other", here)]) and chosen == []
    assert vision._vlm_route(None, "local-vision (local)", ctx=work) == ("picked", [])
    assert chosen == [(["local-vision (local)"], [])]


# --- the ordinary channels -------------------------------------------------------------------------------------------

ORDINARY = "openai::ordinary"
OPUS = "anthropic::claude-opus-5-5"
NEAR = {"model": "harbor.gguf", "use_local": True}  # the built-in local model the fixture configures
FAR = {"model": "openai-compatible@fiction::model", "use_local": False}
RULED = {"router": "tide:choose", "rules": "Short questions stay on this computer.", "evaluator": NEAR,
         "options": [{"id": "far", "name": "Far", **FAR}, {"id": "near", "name": "Near", **NEAR}],
         "default": "far", "reads": ["conversation"]}
CONNECTION = {"kind": "openai-compatible", "name": "fiction", "enabled": True,
              "base_url": "http://catalog.example.invalid/v1", "api_key": "fake-route-rules-fixture-key"}
CHOSEN_NEAR = {"status": "selected", "model": NEAR["model"], "reason": "a short question"}
LOCAL_RULED = {**RULED, "options": [{"id": "near", "name": "Near", **NEAR}], "default": "near"}  # all here


def _confirm(client, policy) -> dict:
    """Save routing rules through the Settings door, confirming the recipients it shows (no provider is asked)."""
    from ouroboros import routing_policy

    body = {"if_unchanged": routing_policy.settings_revision(), "policy": policy}
    reply = client.post("/api/model-routing", json=body)
    if reply.status_code == 409:
        reply = client.post("/api/model-routing", json={**body, "recipient_confirmation": {
            "fingerprint": reply.json()["recipients"]["fingerprint"]}})
    assert reply.status_code == 200, reply.text
    return reply.json()["model_routing"]


def _choose(client, body) -> dict:
    reply = client.post("/api/owner/chat-model", json=body)
    assert reply.status_code == 200, reply.text
    return reply.json()


@pytest.fixture
def ruled(isolated_runtime, monkeypatch):  # noqa: F811 -- the imported fixture, used by name
    from starlette.applications import Starlette
    from starlette.testclient import TestClient

    from ouroboros import extension_registry_state, extension_routing, projects_registry, work_sources
    from ouroboros.gateway.owner_effort import owner_composer_routes
    from supervisor import workers

    monkeypatch.setattr(workers, "WORKERS", {0: SimpleNamespace()})
    monkeypatch.setattr(workers, "_WORKER_POOL_DISABLED_REASON", "")
    monkeypatch.setattr(workers, "_worker_pool_execution_state",
                        lambda *_a, **_kw: {"available": True, "disabled_reason": "", "worker_count": 1})
    save_owner({"OUROBOROS_MODEL": ORDINARY, "LOCAL_MODEL_SOURCE": "example/harbor",
                "LOCAL_MODEL_FILENAME": NEAR["model"], "OUROBOROS_CONNECTIONS": [CONNECTION]})
    monkeypatch.setattr(extension_routing, "model_routers", lambda: [{
        "id": "tide:choose", "title": "Tide", "description": "Choose", "available": True, "reason": ""}])
    monkeypatch.setattr(extension_routing, "model_tools", lambda: [])
    monkeypatch.setattr(extension_registry_state, "live_publication", lambda name: {
        "generation": "tide-gen", "installation": "tide-test-install", "content_hash": "a" * 64,
        "runtime_identity": "", "skill_dir": "",
    } if name == "tide" else None)
    monkeypatch.setattr(extension_routing, "model_router_publication", lambda router: {
        "permissions": frozenset({"read_sources"}), "extension_generation": "tide-gen"} if router == "tide:choose" else None)
    app = Starlette(routes=owner_composer_routes())
    app.state.drive_root = isolated_runtime
    client = TestClient(app)
    saved = _confirm(client, RULED)
    projects_registry.create_project(isolated_runtime, "studio", origin="owner_ui")
    chosen = _choose(client, {"kind": "rules", "project_id": "studio", "routing_revision": saved["revision"]})
    state = SimpleNamespace(root=isolated_runtime, client=client, token=chosen["choice_token"], calls=[],
                            answer={"option": "near", "reason": "a short question"}, settings=saved["revision"])

    def dispatch(ctx, router, request, *, sources, deadline, publication):
        state.calls.append({"router": router, "request": request, "task_id": ctx.task_id,
                            "revision": ctx.task_metadata.get(REVISION)})
        return state.answer

    monkeypatch.setattr(extension_routing, "dispatch_model_router", dispatch)
    monkeypatch.setattr(work_sources, "open_work_sources", lambda task, *, ctx, reads: SimpleNamespace(
        request={"work": {"text": str(task.get("text") or task.get("objective") or "")}}))
    return state


def _worker_prepares(monkeypatch, root, task) -> tuple:
    """The worker's own entry up to its context build (its RUNNING record, the decision, the route it binds):
    ``(ctx, the metadata its route bound, None)``, or ``(None, None, the halt its turn ends with)``."""
    import pathlib
    import queue as thread_queue

    from ouroboros import agent as agent_module
    from ouroboros import provider_models
    from ouroboros.agent import Env, OuroborosAgent

    bound = []
    bind = route_choice.bind_task_route
    monkeypatch.setattr(route_choice, "bind_task_route", lambda ctx, metadata, **kw: bound.append(
        (ctx, dict(metadata))) or bind(ctx, metadata, **kw))

    class Built(Exception):
        pass

    def build(**_kwargs):
        raise Built

    monkeypatch.setattr(agent_module, "build_llm_messages", build)
    monkeypatch.setattr(provider_models, "model_has_credentials", lambda _model: True)
    monkeypatch.setattr(OuroborosAgent, "_log_worker_boot_once", lambda self: None)
    agent = OuroborosAgent(Env(repo_dir=pathlib.Path(__file__).resolve().parents[1], drive_root=root),
                           event_queue=thread_queue.Queue())
    monkeypatch.setattr(agent.llm, "chat", lambda **_kw: pytest.fail("no model call"))
    try:
        outcome = agent._prepare_task_context(task)
    except Built:
        [(ctx, metadata)] = [each for each in bound if hasattr(each[0], "task_id")]  # not the ordinary route's probe
        return ctx, metadata, None
    assert not [each for each in bound if hasattr(each[0], "task_id")]  # a halted turn binds no route
    return None, None, outcome[2]["model_routing_halt"]


def _main_rules_task(ruled, policy):
    from ouroboros.composer_cognition import new_work_choice
    from supervisor import worker_chat_lane

    settings = _confirm(ruled.client, policy)
    choice = _choose(ruled.client, {"scope": "main_chat", "kind": "rules", "routing_revision": settings["revision"]})
    text = "Plan the garden."
    accepted = new_work_choice(ruled.root, 1, text, None, choice["choice_token"])
    task = worker_chat_lane._seed_task(1, text, None, None, {"new_work": accepted})
    task["_conversation_prepare"] = {"quiet": False}
    worker_chat_lane.prepare_conversation_task(SimpleNamespace(), task, ruled.root)
    assert task["metadata"][LEAD] == {"source": "main"}
    return task


def _text_worker(monkeypatch, root):
    from pathlib import Path

    from ouroboros.agent import Env, OuroborosAgent

    monkeypatch.setattr(OuroborosAgent, "_log_worker_boot_once", lambda self: None)
    return OuroborosAgent(Env(repo_dir=Path(__file__).resolve().parents[1], drive_root=root))


@pytest.mark.parametrize("subscription", [False, True])
def test_first_fit_and_send_bind_the_settled_lead_and_recipient(ruled, monkeypatch, subscription):
    from ouroboros import claudexor_daemon, response_limits, routing_policy
    from ouroboros.capability_evidence import CapabilityEvidence
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY
    from ouroboros.utils import utc_now_iso

    ordinary = "claudexor::codex=ordinary"
    selected = "claudexor::codex=selected" if subscription else FAR["model"]
    save_owner({"OUROBOROS_MODEL": ordinary, MODEL_ACCOUNTS_KEY: {"main": "ordinary-account"},
                "LOCAL_MODEL_SOURCE": "example/harbor", "LOCAL_MODEL_FILENAME": NEAR["model"],
                "OUROBOROS_CONNECTIONS": [CONNECTION]})
    gateway = SimpleNamespace(store_identity="confirmed-store", list_model_sources=lambda **_: {"sources": [{"id": "codex"}]})

    @contextmanager
    def read_engine(**_):
        yield gateway

    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", read_engine)
    policy = {**RULED, "options": [{**RULED["options"][0], "model": selected}]}
    task = _main_rules_task(ruled, policy)
    task["_skip_post_task_synthesis"] = True  # this probe follows the ordinary reply only
    ruled.answer = {"option": "far", "reason": "Choose the responding model."}
    small, wide = 160_000, 650_000
    windows = {ordinary: small if subscription else wide, selected: wide if subscription else small}
    reads = []

    def metadata(_root, route, **_):
        reads.append((route["model"], route["model_role"]))
        return CapabilityEvidence(windows[route["model"]], "confirmed", "fixture", route["window_observation_fp"],
                                  model=route["model"], provider=route["provider"], ts=utc_now_iso())

    monkeypatch.setattr(response_limits, "probe_context_route", metadata)
    actor = _text_worker(monkeypatch, ruled.root)
    sends = []

    def provider(target, messages, *_request, model_role, model_account_override, **_):
        plan = actor.tools._ctx.context_fit_plan
        sends.append((plan.model, plan.window_tokens, model_role, model_account_override))
        if subscription:
            assert target["resolved_model"] == "selected"
            assert routing_policy.admit_subscription_gateway(gateway, selected, model_role)
        else:
            assert target["connection"] == "fiction" and target["base_url"] == CONNECTION["base_url"]
            assert target["follow_redirects"] is False  # the confirmed API recipient's guard ran
        assert any("Plan the garden." in str(row["content"]) for row in messages)
        return {"role": "assistant", "content": "Garden plan."}, {"prompt_tokens": 10, "completion_tokens": 3, "cost": 0}

    monkeypatch.setattr(actor.llm, "_chat_remote", provider)
    actor.handle_task(task)
    assert reads and set(reads) == {(selected, "lead")}
    assert sends == [(selected, windows[selected], "lead", "")]
    assert task_results.load_task_result(ruled.root, task["id"])["result"] == "Garden plan."


@pytest.mark.parametrize("kind", ["local", "consent"])
def test_a_routing_halt_delivers_free_facts_without_post_task_dispatch(ruled, monkeypatch, kind):
    from ouroboros import agent_task_pipeline, project_dialogue, routing_policy
    from ouroboros.gateway.owner_settings import _owner_update_settings

    task = _main_rules_task(ruled, LOCAL_RULED if kind == "local" else RULED)
    if kind == "local":
        _confirm(ruled.client, None)  # the accepted local-only work cannot use Main's cloud route
    else:
        _owner_update_settings(lambda current: {**current, "OUROBOROS_CONNECTIONS": [
            {**CONNECTION, "base_url": "http://replacement.example.invalid/v1"}]})
        assert routing_policy.active_profile()[0] == "recipient_unconfirmed"
    reason = "model_routing_local" if kind == "local" else "model_routing_unconfirmed"
    facts, append = [], project_dialogue.append_canonical_task_summary

    def record(*args, row, **kwargs):
        facts.append(row)
        return append(*args, row=row, **kwargs)

    monkeypatch.setattr(project_dialogue, "append_canonical_task_summary", record)
    monkeypatch.setattr(agent_task_pipeline, "_dispatch_root_post_task",
                        lambda *a, **k: pytest.fail("a refused start cannot dispatch synthesis"))
    actor = _text_worker(monkeypatch, ruled.root)
    monkeypatch.setattr(actor.llm, "chat", lambda **_: pytest.fail("a refused start has no answering model"))
    events = actor.handle_task(task)
    result = task_results.load_task_result(ruled.root, task["id"])
    assert result["reason_code"] == reason and result[route_rules.HALT_KEY]["kind"] == kind and ruled.calls == []
    assert [(row["summary_kind"], row["reason_code"]) for row in facts] == [("host_task_facts", reason)]
    [notice] = [event for event in events if event.get("terminal_origin") == "host_notice" and event["type"] == "send_message"]
    assert notice["progress_meta"]["notice"]["code"] == reason


def test_a_send_to_a_ruled_room_runs_on_the_chosen_lead_from_the_worker_through_a_continue(ruled, monkeypatch):
    from ouroboros import llm_attempt, projects_registry, routing_policy
    from ouroboros.agent_task_pipeline import _store_task_result
    from ouroboros.composer_cognition import new_work_choice
    from ouroboros.llm_attempt import ProviderPolicyRefusal
    from ouroboros.owner_continue import owner_sources
    from ouroboros.task_results import load_task_result
    from ouroboros.task_store import patch_document
    from supervisor import worker_chat_lane
    from supervisor.continuation_admission import _successor_task

    root = ruled.root
    room = projects_registry.get_project(root, "studio")
    revision = routing_policy.policy_revision()
    assigned = new_work_choice(root, room["chat_id"], "Plan the garden", None, ruled.token)
    assert assigned["routing_revision"] == revision and assigned["model_choice"]["kind"] == "rules"
    task = worker_chat_lane._seed_task(room["chat_id"], "Plan the garden", None, None,
                                       {"project_id": "studio", "new_work": assigned})
    task["project_id"], task["_conversation_prepare"] = "studio", {"quiet": False}
    worker_chat_lane.prepare_conversation_task(SimpleNamespace(), task, root)
    ordinary = {"source": "room", "model": ORDINARY, "use_local": False, "copied": True}
    assert task["metadata"][LEAD] == ordinary and task["metadata"][INTENT] == {"revision": revision, "room": "studio"}

    ctx, metadata, halt = _worker_prepares(monkeypatch, root, task)
    [call] = ruled.calls
    assert halt is None
    assert (call["router"], call["task_id"], call["revision"]) == ("tide:choose", task["id"], revision)
    assert call["request"]["model"] == {"name": NEAR["model"], "context_tokens": None}  # the router's model, here
    assert call["request"]["schema"] == "ouroboros.model_route/1" and call["request"]["work"] == {"text": "Plan the garden"}
    assert [(o["id"], o["available"]) for o in call["request"]["options"]] == [("far", True), ("near", True)]
    chosen = {"source": "rules", **NEAR}
    assert metadata[LEAD] == chosen and metadata[REVISION] == revision and ctx.model_routing_result == CHOSEN_NEAR
    approval = routing_policy.lead_approval(NEAR)
    assert approval and metadata[APPROVAL] == approval
    with route_rules.lead_send(ctx, NEAR["model"], True, nullcontext()):
        pass  # the chosen lead's recipient stands under the revision it was chosen under

    # A retry of the same work adopts the stored decision.
    again = dict(task["metadata"])
    retry = SimpleNamespace(task_id=task["id"], task_attempt=2, task_metadata=again, task_depth=0, drive_root=root)
    assert route_rules.decide(retry, task, again) is None
    assert len(ruled.calls) == 1 and again[LEAD] == chosen and retry.model_routing_result == CHOSEN_NEAR

    # The canonical final task keeps the decision, and a Continue of it starts on the same lead, never routed again.
    env = SimpleNamespace(drive_root=root, repo_dir=root, drive_path=lambda rel: root / rel)
    _store_task_result(env, task, "Done.", {"rounds": 1, "cost": 0}, {"tool_calls": [], "reasoning_notes": []})
    stored = load_task_result(root, task["id"])
    assert stored[route_rules.RESULT_KEY] == CHOSEN_NEAR and stored["metadata"][LEAD] == chosen
    successor = _successor_task(SimpleNamespace(DRIVE_ROOT=root), task["id"], stored,
                                {"successor_task_id": "next", "chat_id": room["chat_id"]}, {"cause": "context_overflow"},
                                owner_sources(root, stored, task["id"]), {})
    held = successor["metadata"]
    assert held[LEAD] == chosen and held[REVISION] == revision and route_rules.intent(held)["carried"] == CHOSEN_NEAR
    assert held[APPROVAL] == approval
    patch_document(root, "next", lambda _current: {"id": "next", "metadata": dict(held)})  # its RUNNING record
    follow = SimpleNamespace(task_id="next", task_attempt=1, task_metadata=dict(held), task_depth=0, drive_root=root)
    assert route_rules.decide(follow, successor, follow.task_metadata) is None
    assert len(ruled.calls) == 1 and follow.model_routing_result == CHOSEN_NEAR
    with route_rules.lead_send(follow, NEAR["model"], True, nullcontext()):
        pass

    # A text edit changes the router's revision, not the lead both attempts already had confirmed.
    _confirm(ruled.client, {**RULED, "rules": "Everything goes far."})
    assert routing_policy.policy_revision() != revision and routing_policy.lead_approval(NEAR) == approval
    for each in (ctx, follow):
        with route_rules.lead_send(each, NEAR["model"], True, nullcontext(), role="lead"):
            pass
    with route_rules.lead_send(ctx, NEAR["model"], True, nullcontext(), role="fallback:1"):
        pass
    # They turn the rules off: the consent the lead was chosen under is gone, the host's veto over every model of this
    # work, its fallbacks too, until my human chooses this work's model.
    _confirm(ruled.client, None)
    for role in ("", "fallback:1"):
        with pytest.raises(ProviderPolicyRefusal) as refused:
            with route_rules.lead_send(ctx, NEAR["model"], True, nullcontext(), role=role):
                pytest.fail("no model of this work is asked once its rules are off")
        assert refused.value.code == llm_attempt.ROUTING_WITHHELD and "are off now" in refused.value.presend_guidance


@pytest.mark.parametrize("after", ["revised", "off"])
def test_a_send_under_local_only_rules_stays_here_after_they_change(ruled, monkeypatch, after):
    from ouroboros import projects_registry
    from ouroboros.composer_cognition import new_work_choice
    from ouroboros.task_store import read_document
    from supervisor import worker_chat_lane

    root = ruled.root
    room = projects_registry.get_project(root, "studio")
    _confirm(ruled.client, LOCAL_RULED)  # every option runs on this computer
    assigned = new_work_choice(root, room["chat_id"], "Plan the garden", None, ruled.token)
    assert assigned["routing_local_only"] is True and assigned["routing_room"] == "studio"
    task = worker_chat_lane._seed_task(room["chat_id"], "Plan the garden", None, None,
                                       {"project_id": "studio", "new_work": assigned})
    task["project_id"], task["_conversation_prepare"] = "studio", {"quiet": False}
    worker_chat_lane.prepare_conversation_task(SimpleNamespace(), task, root)
    assert task["metadata"][INTENT]["local_only"] is True and task["metadata"][INTENT]["room"] == "studio"
    # My human changes the rules after this Send was accepted, before its worker starts: a cloud option, or none.
    _confirm(ruled.client, RULED if after == "revised" else None)
    _, _, halt = _worker_prepares(monkeypatch, root, task)
    assert halt["kind"] == "local" and ruled.calls == []  # neither the cloud ordinary nor the router for it
    stored = read_document(root, task["id"])
    assert stored[route_rules.LOCAL_KEY] is True and stored[route_rules.HALT_KEY]["kind"] == "local"
    assert stored["metadata"][LEAD] == {"source": "room", "model": ORDINARY, "use_local": False, "copied": True}
    text, usage = route_rules.halt_terminal(halt)
    assert usage["reason_code"] == "model_routing_local" and usage[route_rules.RESULT_KEY]["model"] == "" and text


def test_a_send_accepted_with_no_policy_does_not_adopt_a_new_router(ruled, monkeypatch):
    from ouroboros import projects_registry
    from ouroboros.composer_cognition import new_work_choice
    from ouroboros.task_store import read_document
    from supervisor import worker_chat_lane

    root = ruled.root
    room = projects_registry.get_project(root, "studio")
    _confirm(ruled.client, None)  # removing rules keeps the saved choice's ordinary carrier
    text = "Plan the garden"
    assigned = new_work_choice(root, room["chat_id"], text, None, ruled.token)
    assert assigned["routing_revision"] == "" and assigned["routing_policy_absent"] is True
    task = worker_chat_lane._seed_task(room["chat_id"], text, None, None,
                                       {"project_id": "studio", "new_work": assigned})
    task["project_id"], task["_conversation_prepare"] = "studio", {"quiet": False}
    worker_chat_lane.prepare_conversation_task(SimpleNamespace(), task, root)
    _confirm(ruled.client, LOCAL_RULED)  # future local-only rules do not retroactively bind this task
    assert route_rules.door_paths(task, "fetch") == [] and route_rules.door_paths(task, "warm") == []
    ctx, metadata, halt = _worker_prepares(monkeypatch, root, task)
    assert halt is None and not ruled.calls
    assert metadata[LEAD] == {"source": "room", "model": ORDINARY, "use_local": False, "copied": True}
    assert ctx.model_routing_result["reason"] == route_rules._WORDS["off_at_admission"]
    continued = route_rules.carried(read_document(root, task["id"]))[INTENT]
    assert continued["policy_absent"] is True and continued["carried"] == ctx.model_routing_result


def test_my_humans_card_choice_before_the_worker_stands_over_the_rules(ruled, monkeypatch):
    from ouroboros import owner_model, projects_registry
    from ouroboros.composer_cognition import new_work_choice
    from ouroboros.task_store import patch_document, read_document
    from supervisor import queue, worker_chat_lane

    root = ruled.root
    room = projects_registry.get_project(root, "studio")
    assigned = new_work_choice(root, room["chat_id"], "Plan the garden", None, ruled.token)
    task = worker_chat_lane._seed_task(room["chat_id"], "Plan the garden", None, None,
                                       {"project_id": "studio", "new_work": assigned})
    task["project_id"], task["_conversation_prepare"] = "studio", {"quiet": False}
    worker_chat_lane.prepare_conversation_task(SimpleNamespace(), task, root)
    assert INTENT in task["metadata"] and not task["metadata"][INTENT].get("decided")
    queue.PENDING.append(task)  # it waits for a worker, with its document
    patch_document(root, task["id"], lambda current: None if current else {
        "id": task["id"], "status": "pending", "metadata": dict(task["metadata"])})
    # My human picks this work's model on its card while it waits: their receipt and their lead, durable.
    request_id = "rq-near"
    receipt, _, _ = owner_model.admit(task["id"], {"action": "set", "request_id": request_id, **NEAR})
    assert receipt["ok"] is True and receipt["applied"] == "at_start"
    expected = {"source": "owner", **NEAR}
    stored = read_document(root, task["id"])
    assert stored["owner_model"]["receipts"][request_id] == receipt
    for carrier in (stored, task):  # the queue mirrors the committed removal of the undecided routing intent
        metadata = carrier["metadata"]
        assert {key: metadata[LEAD][key] for key in expected} == expected
        assert INTENT not in metadata
    ctx, metadata, halt = _worker_prepares(monkeypatch, root, task)
    assert halt is None and ruled.calls == []  # their choice came first: the router is never asked
    assert {key: metadata[LEAD][key] for key in expected} == expected
    assert INTENT not in metadata and getattr(ctx, "model_routing_result", None) is None
    stored = read_document(root, task["id"])
    assert route_rules.RESULT_KEY not in stored and route_rules.MARK_KEY not in stored


@pytest.mark.parametrize("where", ["new room", "Main", "its own ruled room"])
def test_a_start_from_ruled_work_hands_its_rules_to_that_work_alone(ruled, monkeypatch, where):
    import queue as thread_queue

    from ouroboros import config, routing_policy
    from ouroboros.task_store import patch_document
    from ouroboros.tools.control_routing import _start_task
    from supervisor import queue, workers

    root = ruled.root
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    monkeypatch.setattr("ouroboros.tools.control_events._wait_for_promotion_admission",
                        lambda *a, **kw: {"status": "scheduled"})
    monkeypatch.setattr(workers, "get_event_q", lambda: thread_queue.Queue())
    revision = routing_policy.policy_revision()
    events = []
    ctx = SimpleNamespace(pending_events=events, event_queue=None, current_chat_id=1, drive_root=root,
                          project_id="studio" if where == "its own ruled room" else "", task_id="ruled-turn",
                          task_metadata={"origin_suppressed": True, LEAD: {"source": "rules", **NEAR},
                                         INTENT: {"revision": revision, "room": "studio", "decided": "selected"},
                                         REVISION: revision})
    named = {"project_name": "Orchard Plans"} if where == "new room" else {}
    text = _start_task(ctx, "Sort the seeds", title="Seeds", workspace="none", **named)
    assert text.startswith("OK: task"), text
    assert ("routing rules choose that work's model" in text) is (where != "its own ruled room")
    [event] = events
    host = SimpleNamespace(enqueue_task=queue.enqueue_task, persist_queue_snapshot=lambda **kw: True,
                           load_state=lambda **kw: {"owner_chat_id": 1}, DRIVE_ROOT=root, REPO_DIR=config.REPO_DIR)
    assert queue.reserve_task_admission(event["task_id"], event["routing_token"], drive_root=root)["status"] == "reserved"
    assert workers.promote_chat_to_task(event, host)["status"] == "scheduled"
    started = queue.PENDING[-1]
    ordinary = {"source": "room", "model": ORDINARY, "use_local": False, "copied": True}
    if where == "new room":  # the room it registers copies only the ordinary choice; the rules are the work's alone
        assert started["project_id"] == "orchard-plans" and started["metadata"][LEAD] == ordinary
        assert started["metadata"][INTENT] == {"revision": revision, "room": "orchard-plans", "inherited": True}
        from ouroboros import projects_registry

        assert projects_registry.get_project(root, "orchard-plans")["model_choice"]["kind"] == "model"
    elif where == "Main":
        assert started["metadata"][LEAD] == {"source": "main"}
        assert started["metadata"][INTENT] == {"revision": revision, "room": "", "inherited": True}
    else:  # the room's own rules decide its work, as for any other work there
        assert started["metadata"][LEAD] == ordinary
        assert started["metadata"][INTENT] == {"revision": revision, "room": "studio"}
    patch_document(root, started["id"], lambda current: None if current else {
        "id": started["id"], "metadata": dict(started["metadata"])})
    held = dict(started["metadata"])
    run = SimpleNamespace(task_id=started["id"], task_attempt=1, task_metadata=held, task_depth=0, drive_root=root)
    assert route_rules.decide(run, started, held) is None
    assert held[LEAD] == {"source": "rules", **NEAR} and run.model_routing_result == CHOSEN_NEAR
    assert [call["task_id"] for call in ruled.calls] == [started["id"]]


def test_a_rooms_rules_bind_a_start_as_its_own_model_does(ruled, monkeypatch):
    import queue as thread_queue

    from ouroboros import config, projects_registry
    from ouroboros.tools.control_routing import _start_task
    from supervisor import queue, workers

    root = ruled.root
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    monkeypatch.setattr("ouroboros.tools.control_events._wait_for_promotion_admission",
                        lambda *a, **kw: {"status": "scheduled"})
    monkeypatch.setattr(workers, "get_event_q", lambda: thread_queue.Queue())
    host = SimpleNamespace(enqueue_task=queue.enqueue_task, persist_queue_snapshot=lambda **kw: True,
                           load_state=lambda **kw: {"owner_chat_id": 1}, DRIVE_ROOT=root, REPO_DIR=config.REPO_DIR)

    def start(project_id, cited=False):
        events = []
        ctx = SimpleNamespace(pending_events=events, event_queue=None, current_chat_id=1, drive_root=root,
                              project_id="", task_id="owner-turn", task_metadata={"origin_suppressed": True},
                              _owner_directives=[{"source": "initial_user", "content": "Use the other route."}])
        text = _start_task(ctx, "Do the work", title="Report", workspace="none", project_id=project_id, model=OPUS,
                           owner_words="Use the other route" if cited else "")
        return text, events

    text, events = start("studio")  # an uncited model does not displace my human's rules there
    assert "binds" in text and not events, (text, projects_registry.get_project(root, "studio"), events)
    text, events = start("studio", cited=True)
    assert text.startswith("OK: task"), text
    assert events[0]["metadata"][LEAD] == {"source": "owner_words", "cited": "Use the other route", "model": OPUS,
                                           "use_local": False}
    # Rules chosen in a room between a start and its admission bind it too.
    projects_registry.create_project(root, "beta", origin="owner_ui")
    text, events = start("beta")
    assert text.startswith("OK: task"), text
    _choose(ruled.client, {"kind": "rules", "project_id": "beta", "routing_revision": ruled.settings})
    assert queue.reserve_task_admission(events[0]["task_id"], events[0]["routing_token"],
                                        drive_root=root)["status"] == "reserved"
    outcome = workers.promote_chat_to_task(events[0], host)
    assert outcome["status"] == "needs_manual_target" and "binds" in outcome["detail"], outcome


@pytest.mark.parametrize("scheduled", [False, True])
def test_a_start_declared_own_never_inherits_routing_rules(ruled, monkeypatch, scheduled):
    from queue import Queue

    from ouroboros import config, routing_policy
    from ouroboros.consciousness_authority import is_declared_own
    from supervisor import queue, state, workers

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    monkeypatch.setattr("ouroboros.tools.control_events._wait_for_promotion_admission", lambda *a, **k: {"status": "scheduled"})
    monkeypatch.setattr(workers, "get_event_q", Queue)
    state.save_state({"bg_consciousness_enabled": True, "owner_chat_id": 1})
    revision, events = routing_policy.policy_revision(), []
    meta = {"origin_suppressed": True, LEAD: {"source": "rules", **NEAR}, INTENT: {"revision": revision, "room": "studio"}}
    if scheduled:
        meta["schedule_writer_kind"] = "owner"
    ctx = SimpleNamespace(pending_events=events, event_queue=None, current_chat_id=1, drive_root=ruled.root,
                          project_id="studio", task_id="ruled-turn", task_metadata=meta)
    room = {"project_id": "studio"} if scheduled else {"project_name": "Own Orchard"}
    text = control_routing._start_task(ctx, "Sort the seeds", title="Seeds", workspace="none", mine=True, **room)
    assert text.startswith("OK: task") and "routing rules choose" not in text, text
    [event] = events
    assert is_declared_own(event) and INTENT not in event.get("metadata", {})
    if not scheduled:  # the previous producer could carry the policy into an already-emitted own start
        event["metadata"] = {INTENT: {"revision": revision, "room": "own-orchard", "inherited": True}}
    host = SimpleNamespace(enqueue_task=queue.enqueue_task, persist_queue_snapshot=lambda **kw: True,
                           load_state=lambda **kw: {"owner_chat_id": 1}, DRIVE_ROOT=ruled.root, REPO_DIR=config.REPO_DIR)
    assert queue.reserve_task_admission(event["task_id"], event["routing_token"], drive_root=ruled.root)["status"] == "reserved"
    outcome = workers.promote_chat_to_task(event, host)
    assert outcome["status"] == "scheduled", outcome
    started = queue.PENDING[-1]
    assert is_declared_own(started["metadata"]) and INTENT not in started["metadata"]
