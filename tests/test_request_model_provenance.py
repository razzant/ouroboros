"""Who chose the model of a request, read from that request's whole built input.

The real round loop, fallback walk, wait card and adoption run over the scripted engine. Each physical upload is read
whole, beside what the work's slot chose and had published at that moment: a trial's words describe the trial and
publish nothing, and a request says no more about its chooser than the act behind it proves.
"""
from __future__ import annotations

import json
import re
import time
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest

from ouroboros import failure_classification, lead_fact, loop_llm_call, loop_transport, model_wait, owner_model, route_choice
from ouroboros.model_slots import MODEL_ACCOUNTS_KEY
from tests._native_model_testing import (  # noqa: F401 -- the shared scripted engine and its fixtures
    A, B, C, MODEL, ROUTE, SIBLING, THIRD, _BAD, _QUOTA, _failed, _reply, _says, _scripted_round,
    live_wait as live_wait, main_call as main_call, setup as setup)

CITED = {"source": "owner_words", "model": MODEL, "use_local": False, "cited": "take it"}
MINE = "chosen by me, citing my human's words: «take it»"
AUTO, CARD = "automatic fallback", "chosen by my human on the wait card"
# A step that keeps the work going, and an overload whose own Retry-After outlasts the round's other routes.
_GOES_ON = (_reply(dict(ROUTE), {"role": "assistant", "content": "", "tool_calls": [
    {"id": "call_1", "type": "function", "function": {"name": "nothing_here", "arguments": "{}"}}]}), "response_received")
_BUSY = _failed({"code": "provider_failed", "message": "Provider asked to wait.", "retryable": True, "context": {
    "httpStatus": 503, "failure": {"cause": "overload", "retryAfterMs": 120_000, "otherCleanAccountsAvailable": False}}})


def _told(payload):
    """Everything one request says about who chose a model, in reading order: its facts rows, its selection records
    (the act, then the primary) and its route facts (the primary)."""
    text = "\n".join(str(row.get("content")) for row in payload["messages"])
    facts = re.findall(r"\| model \S+?=([\w-]+)(?: — ([^|]*?))? \|", text)
    acts = re.findall(r"\[Fallback route\] At \S+ the host (.*?)\. The task's primary then was \S+ \(account: \S+\) "
                      r"\(role \w+(?:; (.*?))?\)\. The primary's payment", text)
    routes = re.findall(r"\[ROUTE FACTS\] This task's primary route is \S+ \(.*?\) via claudexor(?:; (.*?))?; \S+ \(role", text)
    said = json.dumps([facts, acts, routes], ensure_ascii=False)
    for words in ("chosen by", "automatic fallback", "citing my human", "this chat's model", "my human did not choose"):
        assert text.count(words) == said.count(words), (words, text)  # nothing else in the request names a chooser
    return facts, acts, routes


def _press(main_call, action, *, before=lambda: None):
    """The same card answered by ``action``: the scripted round itself only presses Switch."""
    *rest, decide, observed = main_call

    def pressed(body):
        before()
        return decide(body if action == "switch" else {
            **{key: body[key] for key in ("request_id", "decision_id", "revision")}, "action": action})

    return (*rest, pressed, observed)


def _round(main_call, monkeypatch, fallbacks, steps, *, lead=CITED, press="", before=lambda: None, to=SIBLING, **options):
    """The scripted round on ``lead``: the run, and for each upload its model, what it told, and the slot's own choice
    and published basis at that send."""
    _ctx, gateway, owner, *_ = main_call
    sends, upload, clock = [], gateway.upload_model_request, SimpleNamespace(passed=0.0)

    def watched(payload, **kwargs):
        slot, body = owner.tool_context, json.loads(payload)
        sends.append(SimpleNamespace(model=body["model"], account=body["account"].get("profileId"), told=_told(body),
                                     lead=deepcopy(slot._lead_last_sent),
                                     slot=(slot.route_choice.get("source"), slot._lead_last_sent["basis"])))
        return upload(payload, **kwargs)

    def bound(tools):
        tools._ctx.task_metadata["lead"] = lead
        route_choice.bind_task_route(tools._ctx, tools._ctx.task_metadata, presence=False)
        tools._ctx.context_fit_plan = replace(tools._ctx.context_fit_plan, model_role=route_choice.LEAD_ROLE)
        return deepcopy(steps)

    # Only a Retry-After's wait moves this clock: no real time passes and the delay outlasts every card.
    start = time.time()
    fake = SimpleNamespace(monotonic=lambda: clock.passed, time=lambda: start + clock.passed, sleep=lambda _seconds: None)
    for module in (loop_transport, failure_classification, loop_llm_call):
        monkeypatch.setattr(module, "time", fake)
    monkeypatch.setattr(gateway, "upload_model_request", watched)
    run = _scripted_round(_press(main_call, press, before=before) if press else main_call, monkeypatch, fallbacks, bound,
                          switch_to=to if press else None, served={A: "account-a", B: "account-b", C: "account-c"},
                          on_wait=lambda _place: setattr(clock, "passed", clock.passed + 130.0), **options)
    assert run.text == "done" and run.switched == ([202] if press else []), (run.text, run.sent, run.notes)
    return run, sends


def _selected(model, account, role="fallback:0", round_idx=1):
    return f"selected {model} (account: {account}) as the fallback (role {role}) while preparing this request in round {round_idx}"


def _switched(model, account):
    return f"prepared this request in round 1 on {model} (account: {account}) (role fallback:0), {CARD}"


@pytest.mark.parametrize("lead, words", [
    ({"source": "owner"}, "chosen by my human on this work's card"),
    (CITED, MINE),
    ({"source": "owner_press", "cited": "Take the big one"}, "chosen by me, citing my human's press: «Take the big one»"),
    ({"source": "mind"}, "chosen by me in Cyber Pro"),
    ({"source": "room"}, "this chat's model when the work started"),
    ({"source": "room", "copied": True}, "the initial model of this room; my human did not choose it here"),
    ({"source": "main"}, ""),
], ids=["card", "my-act-citing-words", "my-act-citing-a-press", "my-own-choice", "saved-room", "initial-room", "following-main"])
def test_a_request_names_its_primarys_chooser_no_further_than_the_act_proves(main_call, monkeypatch, lead, words):
    _run, [send] = _round(main_call, monkeypatch, [], {A: [_says("done")]}, lead={"model": MODEL, "use_local": False, **lead})
    assert send.told == ([(A, words)], [], []) and send.slot[1] == lead["source"]  # the published code keeps its source


def test_a_trial_is_told_as_automatic_before_its_answer_and_published_only_by_it(main_call, monkeypatch):
    _run, [first, trial, adopted] = _round(main_call, monkeypatch, [SIBLING], {A: [_BAD], B: [_GOES_ON, _says("done")]})
    record = [(_selected(SIBLING, "account-b"), MINE)]
    assert (first.told, first.slot) == (([(A, MINE)], [], []), ("owner_words", "owner_words"))
    assert (trial.told, trial.slot) == (([(A, MINE), (B, AUTO)], record, []), first.slot)
    # The same words describe the adopted route, so the next round repeats no line; only its route facts are new.
    assert (adopted.told, adopted.slot) == (([(A, MINE), (B, AUTO)], record, [MINE]), ("fallback", "fallback"))


def test_failed_trials_leave_no_words_in_the_primarys_next_request(main_call, monkeypatch):
    _run, [first, one, two, again] = _round(main_call, monkeypatch, [SIBLING, THIRD],
                                            {A: [_BUSY, _says("done")], B: [_BAD], C: [_BAD]})
    assert one.told == ([(A, MINE), (B, AUTO)], [(_selected(SIBLING, "account-b"), MINE)], [])
    assert two.told == ([(A, MINE), (C, AUTO)], [(_selected(THIRD, "account-c", "fallback:1"), MINE)], [])
    assert (again.model, again.told) == (A, first.told) and {send.slot for send in (first, one, two, again)} == {first.slot}


def test_an_automatic_return_names_the_primarys_own_chooser_and_writes_no_fallback_record(main_call, monkeypatch):
    _run, [_first, _trial, left, back, adopted, *_later] = _round(
        main_call, monkeypatch, [SIBLING], {A: [_BAD, _GOES_ON, _says("done")], B: [_GOES_ON, _BAD]})
    facts, acts, routes = left.told
    assert back.model == A and back.told == ([*facts, (A, MINE)], acts, routes) and back.slot == ("fallback", "fallback")
    assert adopted.told == back.told and adopted.slot == ("owner_words", "owner_words")


@pytest.mark.parametrize("press, to, account, after_walk", [
    ("retry", SIBLING, "account-b", False), ("retry", SIBLING, "account-d", False), ("retry", SIBLING, "account-b", True),
    ("switch", SIBLING, "account-b", False), ("switch", SIBLING, "account-d", False), ("switch", THIRD, "", True),
], ids=["retry", "retry-after-its-profile-moved", "retry-after-the-walk", "switch-to-the-same-route", "switch-to-another-profile",
        "switch-after-the-walk"])
def test_a_cards_switch_is_my_humans_choice_and_a_retry_stays_the_hosts(main_call, monkeypatch, press, to, account, after_walk):
    def profile_moves():
        if press == "retry" and account == "account-d":
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "fallback": [account, "account-c"]}))

    answers = {B: [_QUOTA], C: [_BAD] * after_walk}
    answers[to.partition("=")[2]] += [_GOES_ON, _says("done")]
    _run, sends = _round(main_call, monkeypatch, [SIBLING, THIRD] if after_walk else [SIBLING], {A: [_BAD], **answers},
                         press=press, before=profile_moves, to=to, switch_account=account)
    trial, sent, adopted = sends[1], *sends[-2:]
    assert trial.told == ([(A, MINE), (B, AUTO)], [(_selected(SIBLING, "account-b"), MINE)], [])
    model, words = to.partition("=")[2], CARD if press == "switch" else AUTO
    record = [((_switched if press == "switch" else _selected)(to, account or "Auto"), MINE)]
    assert (sent.model, sent.account, sent.told) == (model, account or None, ([(A, MINE), (model, words)], record, []))
    assert sent.slot[1] == "owner_words"  # not published before its own answer, whoever chose it
    assert adopted.told == (sent.told[0], record, [MINE])
    assert adopted.slot == (("wait_card", "owner") if press == "switch" else ("fallback", "fallback"))


def test_a_failed_switch_leaves_no_words_in_the_primarys_next_request(main_call, monkeypatch):
    _run, [first, _trial, sent, again] = _round(main_call, monkeypatch, [SIBLING], {A: [_BUSY, _says("done")], B: [_QUOTA, _BAD]},
                                                press="switch", switch_account="account-b")
    assert sent.told[0] == [(A, MINE), (B, CARD)] and (again.model, again.told, again.slot) == (A, first.told, first.slot)


def test_an_earlier_switch_never_signs_a_later_automatic_trial_of_its_route(main_call, monkeypatch):
    """The route my human once chose for the spare stays bound to it; the host's next selection of it is its own."""
    _run, sends = _round(main_call, monkeypatch, [SIBLING], {A: [_BAD, _GOES_ON, _BAD], B: [_QUOTA, _GOES_ON, _BAD, _says("done")]},
                         press="switch", switch_account="account-d")
    assert [(send.model, send.account) for send in sends[:7]] == [
        (A, None), (B, "account-b"), (B, "account-d"), (B, "account-d"), (A, None), (A, None), (B, "account-d")]
    facts, acts, _routes = sends[6].told
    assert facts == [(A, MINE), (B, CARD), (A, MINE), (B, AUTO)]
    assert acts == [(_switched(SIBLING, "account-d"), MINE), (_selected(SIBLING, "account-d", round_idx=3), MINE)]


@pytest.mark.parametrize("press, words", [("retry", MINE), ("switch", CARD)])
def test_a_card_on_the_primary_itself_changes_its_chooser_only_by_a_switch(main_call, monkeypatch, press, words):
    _run, [_first, sent, later] = _round(main_call, monkeypatch, [], {A: [_QUOTA, _GOES_ON, _says("done")]}, press=press, to=MODEL)
    assert sent.told[0][-1] == later.told[0][-1] == (A, words) and later.told[1:] == ([], [])
    if press == "switch":
        assert sent.lead == later.lead == {"model": MODEL, "use_local": False, "basis": "owner", "cause": "wait_card"}


def test_waiting_on_the_primary_keeps_the_fallback_during_the_switched_upload(main_call, monkeypatch):
    wait = deepcopy(_GOES_ON)
    wait[0]["message"]["tool_calls"][0]["function"] = {"name": "switch_model", "arguments": '{"primary":"wait"}'}
    _run, sends = _round(main_call, monkeypatch, [THIRD], {
        A: [_BAD, _QUOTA], C: [wait], B: [_GOES_ON, _says("done")]},
        press="switch", switch_account="account-b", accounts=("account-c",))
    assert [send.model for send in sends[:5]] == [A, C, A, B, B]
    first, _, returning, switched, accepted = sends[:5]
    assert returning.lead["basis"] == "fallback" and returning.lead["primary"] == first.lead
    target = {"model": SIBLING, "use_local": False, "basis": "wait_card"}
    assert switched.lead == {**returning.lead, "retry_target": target}
    assert switched.told[0][-1] == (B, CARD)
    assert accepted.lead["basis"] == "owner" and accepted.lead["cause"] == "wait_card"


def test_fallback_to_the_opening_binding_still_leaves_the_switched_primary(main_call, monkeypatch):
    # Same model and Auto as the opening lead. Only after the primary moves does this spare differ.
    main_call[2].overrides["fallback:0"] = {"model": MODEL, "use_local": False, "model_account_override": ""}
    _run, sends = _round(main_call, monkeypatch, [MODEL], {
        A: [_QUOTA, _GOES_ON, _says("done")], B: [_GOES_ON, _BAD]}, press="switch", switch_account="account-b")
    assert [send.model for send in sends[:5]] == [A, B, B, A, A]
    trial, adopted = sends[3:5]
    assert trial.told[0][-1] == (A, AUTO) and trial.lead["basis"] == "owner"
    fact = adopted.lead
    assert fact["basis"] == "fallback" and fact["role"] == "fallback:0" and fact["cause"] == "bad_request"
    assert fact["since"] and "cited" not in fact
    assert fact["primary"] == sends[0].lead
    assert fact["retry_target"] == {"model": SIBLING, "use_local": False, "basis": "wait_card"}


@pytest.mark.parametrize("press", ["switch", "retry"])
def test_an_acting_fallback_publishes_a_switch_before_the_reprepared_send(main_call, monkeypatch, press):
    from ouroboros import primary_route_observation as observation

    # A handover can produce more requests after "done". Sample at acceptance, before another
    # round can publish the new lead even if this response failed to do so.
    publications, record = [], observation.record_round_route_result

    def observed(call, role, *, accepted, own_call=None):
        record(call, role, accepted=accepted, own_call=own_call)
        if accepted and call.fallback_is_primary is None:
            publications.append(deepcopy(call.tools._ctx._lead_last_sent))

    monkeypatch.setattr(observation, "record_round_route_result", observed)
    _run, sends = _round(main_call, monkeypatch, [SIBLING], {
        A: [_BAD], B: [_GOES_ON, _QUOTA, _says("done")], C: [_says("done")]},
        press=press, to=THIRD, switch_account="account-c")
    assert [send.model for send in sends[:3]] == [A, B, B]
    resumed = next(send for send in sends[3:] if send.model in (B, C))
    fact = publications[0]
    assert fact == resumed.lead
    if press == "switch":
        assert resumed.model == C and resumed.told[0][-1] == (C, CARD)
        assert (fact["model"], fact["basis"], fact["cause"]) == (THIRD, "owner", "wait_card")
    else:
        assert resumed.model == B and resumed.told[0][-1] == (B, AUTO)
        assert fact["basis"] == "fallback" and fact["model"] == SIBLING


@pytest.mark.parametrize("replace_send", [True, False])
def test_standing_card_signs_only_the_tactical_send_it_replaces(main_call, monkeypatch, replace_send):
    from ouroboros import loop, usage_accounting
    from ouroboros.loop_model_call import _reprepare_waiting_main
    from ouroboros.tools.control_runtime import _switch_model

    call, _, waiter, *_ = main_call
    slot, direct = _cited_slot(main_call), "openai::tactical"
    slot.route_choice = route_choice.opening_choice(slot)
    held = waiter.overrides["lead"] = {"model": MODEL if replace_send else direct, "use_local": False,
                                       "model_account_override": ""}
    monkeypatch.setattr("ouroboros.llm.LLMClient.available_models", lambda _: [direct])
    physical = loop._physical_context_for_fit(loop._measure_round_main_fit(call, automatic_pass_used=False))
    assert _switch_model(slot, direct).startswith("OK")
    assert slot.active_model_override == direct
    call.active_model = slot.active_model = direct
    call.model_role = "lead"
    lead_fact.publish_lead(slot, role="lead")

    @model_wait.model_waitable()
    def send(self, **values):
        assert slot._lead_last_sent["model"] == values["model"]
        assert slot._lead_last_sent["cause"] == ("wait_card" if replace_send else "switch_model")
        return (values["model"], str(values["messages"])), {}

    with (usage_accounting.bind_physical_attempt_context(physical),
          waiter.register_reprepare("lead", lambda kw: _reprepare_waiting_main(call, kw, held_override=held),
                                    owner_model_wake=True)):
        (model, body), _ = send(call.llm, messages=call.messages, model=direct, model_role="lead", use_local=False)
    assert model == held["model"] and waiter.overrides["lead"] is held
    assert f"model {model} — {CARD if replace_send else 'chosen by me'}" in body
    assert slot.route_choice["source"] == "switch_model"
    assert lead_fact.attempt_source(slot.route_choice) == ("wait_card" if replace_send else "switch_model")


@pytest.mark.parametrize("stop_at", ["account", "fit", "held"])
def test_standing_card_choice_leaves_the_acting_model_intact_until_ready(main_call, monkeypatch, stop_at):
    from ouroboros import loop
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.loop_model_call import _reprepare_waiting_main

    call, _, waiter, *_ = main_call
    slot = _cited_slot(main_call)
    call.active_model = slot.active_model = "openai::tactical"
    slot.route_choice = choice = route_choice.explicit("switch_model")
    slot._lead_role = "main"
    role, pin = "lead", "account-a"
    held = waiter.overrides[role] = {"model": MODEL, "use_local": False, "model_account_override": pin}
    kwargs = {"model": MODEL, "model_role": role, "use_local": False}

    def refuse(error):
        def refuse_at(*args, **kwargs):
            raise error
        return refuse_at

    if stop_at == "account":
        error = ConnectionUnavailable("test", "disabled")
        monkeypatch.setattr("ouroboros.model_slots.task_model_binding", refuse(error))
    elif stop_at == "fit":
        error = RuntimeError("no immutable core")
        monkeypatch.setattr(loop, "_rebind_context_fit_plan", refuse(error))
    else:
        error = model_wait.ModelWaitInterrupted(route_choice.ROUTE_MOVED_WAKE, role=role)
        kwargs["model_account_override"] = pin
        call.accumulated_usage.update(execution_id="run", llm_call_refs=[{
            "round_id": "run:round:1", "model": MODEL, "requested_profile": pin,
            "failure_code": "provider_transient", "retry_after_until_ts": time.time() + 120}])
    with pytest.raises(type(error)):
        _reprepare_waiting_main(call, kwargs, held_override=held)
    assert slot.active_model == "openai::tactical" and slot.route_choice["source"] == choice["source"]
    if stop_at == "held":
        assert (slot.active_model_override, slot._switch_role) == (MODEL, role)
        assert lead_fact.attempt_source(slot.route_choice) == "wait_card"
    else:
        assert slot.route_choice == choice and slot._lead_role == "main"


@pytest.mark.parametrize("after_walk", [False, True], ids=["its-own-card", "card-after-the-walk"])
def test_a_switch_held_by_its_routes_own_retry_after_is_still_my_humans_choice(main_call, monkeypatch, after_walk):
    """The round takes the chosen route over and waits out the delay its provider set; the request sent then says who
    chose it, although a card after the walk handed it over before its choice reached the slot."""
    _run, sends = _round(main_call, monkeypatch, [SIBLING, THIRD] if after_walk else [SIBLING],
                         {A: [_BUSY, _GOES_ON, _says("done")], B: [_QUOTA], C: [_BAD]}, press="switch", to=MODEL)
    assert [send.model for send in sends] == [A, B, *[C] * after_walk, A, A]
    assert sends[-2].told[0][-1] == sends[-1].told[0][-1] == (A, CARD)


def test_a_return_to_a_switched_primary_keeps_the_card_choice_even_in_a_trial_checkpoint(main_call, monkeypatch):
    from ouroboros import loop_output_exhaustion, working_checkpoint

    saved, trial = [], loop_output_exhaustion.trial_call

    def checkpoint(call, leave):
        if call.fallback_is_primary and call.active_model == SIBLING:
            working_checkpoint.save_model_call(model_call=call, require_scope=True)
            saved.append(working_checkpoint.read_working(call.drive_root, call.task_id, 1)[1])
        return trial(call, leave)

    monkeypatch.setattr(loop_output_exhaustion, "trial_call", checkpoint)
    _run, sends = _round(main_call, monkeypatch, [THIRD], {
        A: [_QUOTA], B: [_GOES_ON, _BAD, _says("done")], C: [_BAD, _GOES_ON, _BAD]},
        press="switch", switch_account="account-b", accounts=("account-c",))
    assert [s.model for s in sends[:7]] == [A, C, B, B, C, C, B]
    slot = main_call[2].tool_context
    assert sends[6].told[0][-1] == (B, CARD)
    assert route_choice.restored_choice(slot, saved[-1]) == slot.route_choice == route_choice.explicit("wait_card")
    for fact, basis in ((sends[5].lead, "fallback"), (slot._lead_last_sent, "owner")):
        assert fact["basis"] == basis and "cited" not in fact
        assert fact["primary"] == {"model": MODEL, "use_local": False, "basis": "owner_words",
                                   "cited": {"text": "take it", "clipped": False}}
        assert fact["retry_target"] == {"model": SIBLING, "use_local": False, "basis": "wait_card"}


def test_switch_from_deferred_primary_to_held_acting_fallback_replaces_the_automatic_choice(main_call, monkeypatch):
    from ouroboros.owner_wait import continuation_state

    run, sends = _round(main_call, monkeypatch, [SIBLING, THIRD], {
        A: [_BAD, _QUOTA], B: [_GOES_ON, _BUSY, _GOES_ON, _says("done")], C: [_BAD]},
        press="switch", switch_account="account-b")
    assert run.waits and [s.model for s in sends[:7]] == [A, B, B, A, C, B, B]
    assert sends[2].told[0][-1] == (B, AUTO)
    assert sends[5].told[0][-1] == sends[6].told[0][-1] == (B, CARD)
    assert sends[6].lead["basis"] == "owner" and sends[6].lead["primary"]["model"] == MODEL
    slot = main_call[2].tool_context
    state = continuation_state(slot, [], {}, {}, 3, [], set())
    restored = route_choice.restored_choice(slot, json.loads(json.dumps({"route": state["route"]})))
    assert restored["source"] == "fallback" and lead_fact.attempt_source(restored) == "wait_card"


def _cited_slot(main_call):
    waiter = main_call[2]
    slot = waiter.tool_context
    slot.model_wait_context, slot.task_metadata = waiter, {"lead": CITED}
    route_choice.bind_task_route(slot, slot.task_metadata, presence=False)
    slot.primary_route = {"role": "lead", "model": MODEL, "use_local": False}
    return slot


@pytest.mark.parametrize("prior", ["owner_words", "wait_card"])
def test_a_held_automatic_trial_of_an_old_card_binding_is_still_automatic(main_call, monkeypatch, prior):
    from ouroboros.tools import control_models

    call, _, waiter, *_ = main_call
    slot, role = _cited_slot(main_call), "fallback:0"
    if prior == "wait_card":
        slot.task_metadata = {"lead": {"model": MODEL, "use_local": False, "source": "room"}}
        route_choice.bind_task_route(slot, slot.task_metadata, presence=False)
    slot.route_choice = route_choice.explicit(prior)
    old = waiter.overrides[role] = {"model": SIBLING, "use_local": False, "model_account_override": "account-d"}
    usage = {"execution_id": "run", "llm_call_refs": [{"round_id": "run:round:1", "model": SIBLING,
             "requested_profile": "account-d", "failure_code": "provider_transient", "retry_after_until_ts": time.time() + 120}]}
    trial = replace(call, model_role=role, active_model=SIBLING, fallback_is_primary=False,
                    fallback_held_override=old, accumulated_usage=usage)
    with pytest.raises(model_wait.ModelWaitInterrupted):
        failure_classification.replacement_account(trial, role, "account-d")
    assert (slot.active_model_override, slot._switch_role) == (SIBLING, role)
    assert slot.route_choice["source"] == prior  # no change to the policy before adoption
    assert lead_fact.model_fact_words(slot, SIBLING) == f"model {SIBLING} — {AUTO}"
    assert lead_fact.lead_fact(slot, model=SIBLING, role=role)["basis"] == "fallback"
    if prior == "wait_card":
        monkeypatch.setattr(control_models, "cyber_pro", lambda _: True)
        assert control_models.own_choice_refusal(slot)  # an unaccepted trial has not replaced the card's policy
        slot.active_model = SIBLING
        lead_fact.adopt_fallback(slot, False, {}, role, lead_fact.fallback_trial_choice(slot, trial))
        assert not control_models.own_choice_refusal(slot)


@pytest.mark.parametrize("deferred", [False, True])
def test_held_return_publishes_the_new_primary_card_target_before_retry_after(main_call, deferred):
    from ouroboros.llm_route_options import deferred_retry_account
    from ouroboros.loop_model_call import _reprepare_waiting_main

    call, _, waiter, *_ = main_call
    slot, role, pin = _cited_slot(main_call), "lead", "account-b"
    slot.active_model = THIRD
    lead_fact.adopt_fallback(slot, False, {"failure_code": "quota"}, "fallback:0")
    departure = slot._lead_last_sent
    owner_model.primary_action(slot, "wait")
    slot.active_model = MODEL
    picked = waiter.overrides[role] = {"model": SIBLING, "use_local": False, "model_account_override": pin}
    call.accumulated_usage.update(execution_id="run", llm_call_refs=[{
        "round_id": "run:round:1", "model": SIBLING, "requested_profile": pin,
        "failure_code": "provider_transient", "retry_after_until_ts": time.time() + 120}])
    with pytest.raises(model_wait.ModelWaitInterrupted):
        if deferred:
            recovery = failure_classification.RecoveryRoutes(call.accumulated_usage, 1)
            deferred_retry_account({"model_role": role, "task_metadata": slot.task_metadata}, call.context_fit_plan,
                                   waiter, picked, slot, call.llm, SIBLING, False, role, recovery,
                                   choice=lead_fact.walk_choice(slot, waiter, role, None, None))
        else:
            _reprepare_waiting_main(call, {**picked, "model_role": role})
    retry = {"model": SIBLING, "use_local": False, "basis": "wait_card"}
    assert slot._lead_last_sent == slot._lead_return_from == {**departure, "retry_target": retry}
    assert owner_model.primary_target(slot) == (SIBLING, False, role)
    assert slot.active_model_override == SIBLING and lead_fact.attempt_source(slot.route_choice) == "wait_card"


@pytest.mark.parametrize("action", ["return", "wait"])
def test_owner_return_names_the_binding_it_will_try_without_moving_the_citation(main_call, monkeypatch, action):
    slot = _cited_slot(main_call)
    slot.active_model, slot.route_choice, slot._lead_role = THIRD, route_choice.explicit("fallback"), "fallback:0"
    slot.model_wait_context.overrides["lead"] = {"model": SIBLING, "use_local": False}
    row = {"metadata": slot.task_metadata, "owner_model": {"action": action, "request_id": "back"}}
    monkeypatch.setattr(owner_model, "read_current", lambda _: row)
    projected = lead_fact.project_lead(lead_fact.lead_fact(slot), row)
    assert projected["pending"] == {"model": SIBLING, "use_local": False}
    assert projected["primary"]["model"] == MODEL and projected["primary"]["cited"]["text"] == "take it"
    assert owner_model.apply_current(slot) and slot.active_model_override == SIBLING
    assert SIBLING in slot._route_facts_pending and MODEL not in slot._route_facts_pending
