"""One ordinary request, not a timer: actual route loop, scripted subscription operations."""
import json
from types import SimpleNamespace

import pytest

from ouroboros import failure_classification, llm_probe, route_choice
from ouroboros import primary_route_observation as observation
from ouroboros.model_slots import MODEL_ACCOUNTS_KEY
from tests._native_model_testing import (
    _BAD,
    _LOST,
    _QUOTA,
    MODEL,
    ROUTE,
    SIBLING,
    SIBLING_C,
    THIRD,
    A,
    B,
    C,
    _reply,
    _run_sibling_loop,
    _says,
    _scripted_round,
    _sibling_main,
    result,
)
from tests._native_model_testing import live_wait as live_wait
from tests._native_model_testing import main_call as main_call
from tests._native_model_testing import setup as setup

OPTION = "OUROBOROS_RETURN_AFTER_OVERLOAD"


def test_saved_policy_wins_and_new_tasks_pick_up_the_save(tmp_path, monkeypatch):
    from ouroboros import config
    from ouroboros.settings_integrity import task_settings_scope, task_settings_snapshot

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setenv(OPTION, "true")

    def save(enabled):
        config.save_settings({OPTION: enabled})
        settings, env = config.load_settings(strict=True), {}
        config.apply_settings_to_env(settings, environ=env)
        return task_settings_snapshot(settings, env)

    owner = SimpleNamespace()
    before = save(False)
    after = save(True)
    with task_settings_scope(before):
        assert not observation._overload_enabled(owner)
    with task_settings_scope(after):
        assert observation._overload_enabled(owner)


def test_progress_does_not_authorize_a_return():
    from ouroboros import loop_output_exhaustion as recovery

    facts = {"finish_reason_present": True, "finish_reason": "commentary", "response_status": "completed"}
    owner = SimpleNamespace(_round_response_facts=facts)
    msg = {"role": "assistant", "content": "Still working"}
    receipt = {"model": SIBLING, "use_local": False, "requested_profile": ""}
    pending = recovery.fallback_answer(owner, msg, receipt)
    assert pending["awaiting_answer"]
    pending["spare"] = [SIBLING, False, ""]
    owner.route_choice = {"overload_return": pending}
    ctx = SimpleNamespace(tools=SimpleNamespace(_ctx=owner), accumulated_usage={"_last_llm_call_meta": receipt})
    recovery.trial_result(ctx, (msg, 0))
    assert pending["awaiting_answer"]
    facts["finish_reason"] = "stop"
    recovery.trial_result(ctx, (msg, 0))
    assert "awaiting_answer" not in pending


def _overload(ms=337000, *, cause="overload", generation="unknown", work=False):
    row = result(outcome="failed", problem={"code": "provider_failed", "retryable": False,
        "message": "Overloaded. Retry-After: 337", "context": {"vendorCode": "server_is_overloaded",
        "failure": {"cause": cause, "scope": "unknown", "generation": generation, "retryAfterMs": ms,
                    "otherCleanAccountsAvailable": False}}})
    row.update(message=None, usage={"output_tokens": 1} if work else dict.fromkeys(row["usage"]), cost=None)
    return row, "response_received"


@pytest.fixture
def clock(monkeypatch):
    tick = [0.0]
    fake = SimpleNamespace(time=lambda: 1800000000 + tick[0], monotonic=lambda: tick[0])
    monkeypatch.setattr(failure_classification, "time", fake)
    monkeypatch.setattr(observation, "time", fake)
    monkeypatch.setattr(llm_probe, "upstream_transport_reachable", lambda *a, **kw: {})
    monkeypatch.setenv(OPTION, "true")
    return tick


def _step(clock, at, *, arguments="{}"):
    def answer():
        clock[0] = at
        tool = {"id": f"tool-{at}", "type": "function", "function": {"name": "switch_model", "arguments": arguments}}
        return _reply(ROUTE, {"role": "assistant", "content": "", "tool_calls": [tool]}), "response_received"
    return answer


@pytest.mark.parametrize("delay", [337, 375])
def test_original_deadline_not_time_since_adoption(main_call, monkeypatch, clock, delay):
    run = _scripted_round(main_call, monkeypatch, [SIBLING], {
        A: [_overload(delay * 1000), _step(clock, delay + 1), _says("home")],
        B: [_step(clock, delay - .001), _step(clock, delay), _says("missed")]})
    assert run.models == [A, B, B, A, A], (run.models, run.usage.get("llm_call_refs"))
    assert run.text == "home" and not run.waits and not run.cards
    assert run.sent[3] == (A, "account-a")
    assert "Owner policy: try the same primary once" in str(run.uploads[2][0]["messages"])
    returned, = run.usage["primary_return_results"]
    assert returned["reason"] == "overload_return" and returned["status"] == "accepted_response"
    assert returned["retry_after_until_ts"] == 1800000000 + delay
    assert returned["refusal"] == run.usage["llm_call_refs"][0]["llm_call_id"]
    assert [row["tool_call_id"] for row in run.uploads[3][0]["messages"] if row.get("role") == "tool"
            and row["tool_call_id"].startswith("tool-")] == [f"tool-{delay - .001}", f"tool-{delay}"]


def test_failed_return_does_not_schedule_a_second_probe(main_call, monkeypatch, clock):
    run = _scripted_round(main_call, monkeypatch, [SIBLING], {
        A: [_overload(), _overload(), _says("unexpected")],
        B: [_step(clock, 400), _step(clock, 900), _says("stayed")]})
    assert run.models == [A, B, A, B, B] and run.text == "stayed"
    returned, = run.usage["primary_return_results"]
    assert returned["status"] == "no_accepted_response"
    assert [row["to_binding"][0] for row in run.usage["accepted_routes"]] == [SIBLING]


def test_spare_failure_does_not_cut_ahead_or_replace_the_original_delay(main_call, monkeypatch, clock):
    run = _scripted_round(main_call, monkeypatch, [SIBLING, MODEL, THIRD], {
        A: [_overload(), _step(clock, 338), _says("home")], B: [_step(clock, 100), _BAD], C: [_step(clock, 337), _says("missed")]},
        accounts=("account-b", "account-a", "account-c"))
    assert run.models == [A, B, B, C, A, A] and run.text == "home"
    assert len(run.usage["primary_return_results"]) == 1


@pytest.mark.parametrize("case", ["off", "server_error", "rate_limit", "started", "work", "manual"])
def test_only_a_clean_typed_primary_overload_arms_a_return(main_call, monkeypatch, clock, case):
    if case == "off":
        monkeypatch.delenv(OPTION)
    step = _step(clock, 400, arguments='{"primary":"return"}' if case == "manual" else '{}')
    failed = _overload(cause=case if case in ("rate_limit", "server_error") else "overload",
                       generation="started" if case == "started" else "unknown", work=case == "work")
    run = _scripted_round(main_call, monkeypatch, [SIBLING], {A: [failed, _says("back")], B: [step, _says("spare")]})
    if case == "manual":
        assert run.models == [A, B, A] and not run.usage["primary_return_results"][0].get("reason")
    else:
        assert run.models == [A, B, B] and not run.usage.get("primary_return_results")


@pytest.mark.parametrize("trial", ["refused", "lost"])
def test_spent_trial_cannot_open_another_generation(main_call, monkeypatch, clock, trial):
    run = _scripted_round(main_call, monkeypatch, [SIBLING], {
        A: [_overload(), _LOST if trial == "lost" else _overload(), _says("unexpected")],
        B: [_step(clock, 400), _BAD, _says("unexpected")]})
    assert run.models == ([A, B, A] if trial == "lost" else [A, B, A, B])
    assert not run.waits and "unexpected" not in run.text
    assert run.usage["primary_return_results"][0]["status"] == "no_accepted_response"
    if trial == "lost":
        assert run.source == "provider_outcome_unknown_no_resend"


def test_auto_never_pins_the_account_that_served_the_failed_request(main_call, monkeypatch, clock):
    def script(tools):
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"fallback": ["account-b"]}))
        return {A: [_overload(), _step(clock, 401), _says("home")], B: [_step(clock, 400), _says("missed")]}

    run = _scripted_round(main_call, monkeypatch, [SIBLING], script, served={A: "account-a"})
    assert run.sent == [(A, None), (B, "account-b"), (A, None), (A, None)]
    assert run.usage["primary_return_results"][0]["actual_binding"] == (MODEL, False, "")


@pytest.mark.parametrize("remote,partial", [(False, False), (True, False), (False, True)])
def test_live_pin_change_after_selection_prevents_trial_dispatch(main_call, monkeypatch, clock, remote, partial):
    bind = observation.record_primary_return_request

    def change(*args, **kwargs):
        bind(*args, **kwargs)
        if remote:
            monkeypatch.setenv("OUROBOROS_MODEL", "claudexor@build-box::codex=gpt-6")
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "new-pin", "fallback": ["account-b"]}))

    monkeypatch.setattr(observation, "record_primary_return_request", change)
    row, state = _cut()
    row["message"]["content"] = "spare fragment"
    run = _scripted_round(main_call, monkeypatch, [SIBLING], {
        A: [_overload(), _says("unexpected")], B: [_step(clock, 400), (row, state) if partial else _says("stayed")]})
    assert run.sent == [(A, "account-a"), (B, "account-b"), (B, "account-b")]
    assert run.usage["primary_return_results"][0]["status"] == "no_accepted_response"
    assert "actual_binding" not in run.usage["primary_return_results"][0]
    if partial:
        from ouroboros.observability import latest_llm_response_text

        assert latest_llm_response_text(main_call[0].drive_root, "task-one") == "spare fragment"
        assert not latest_llm_response_text(main_call[0].drive_root, "task-one", for_answer=True)


@pytest.mark.parametrize("before", [False, True, "saving", "no_mail"])
def test_owner_choice_during_refused_trial_gets_the_next_send(main_call, monkeypatch, clock, before):
    from ouroboros import owner_model
    from ouroboros.owner_mailbox import KIND_OWNER_MODEL, write_owner_message

    def switch():
        monkeypatch.setattr(owner_model, "read_current", lambda _: {"owner_model": {"action": "set", "request_id": "new"},
            "metadata": {"lead": {"model": THIRD, "use_local": False, "source": "owner"}}})
        if before != "no_mail":
            assert write_owner_message(main_call[0].drive_root, "owner_model", "task-one", msg_id="owner_model:new", kind=KIND_OWNER_MODEL)
        return _overload()

    if before == "saving":
        from ouroboros import working_checkpoint

        save = working_checkpoint.save_model_call

        def held(**kwargs):
            save(**kwargs)
            if kwargs.get("require_scope"):
                switch()

        monkeypatch.setattr(working_checkpoint, "save_model_call", held)
    elif before:
        original = observation.claim_return
        def claim(call, reservation):
            switch()
            return original(call, reservation)
        monkeypatch.setattr(observation, "claim_return", claim)

    run = _scripted_round(main_call, monkeypatch, [SIBLING], {A: [_overload(), switch],
        B: [_step(clock, 400), _says("unexpected")], C: [_says("selected")]}, served={C: "account-c"})
    expected = [A, B, C] if before else [A, B, A, C]
    assert run.models[:len(expected)] == expected and run.text == "selected" and B not in run.models[2:]


@pytest.mark.parametrize("when", ["refused", "lost", "reservation", "saving"])
def test_model_choice_in_the_spare_walk_precedes_the_next_send(main_call, monkeypatch, clock, when):
    from ouroboros import loop_output_exhaustion, owner_model, working_checkpoint
    from ouroboros.owner_mailbox import KIND_OWNER_MODEL, write_owner_message

    def switch():
        monkeypatch.setattr(owner_model, "read_current", lambda _: {"owner_model": {"action": "set", "request_id": "new"},
            "metadata": {"lead": {"model": "claudexor::codex=chosen", "use_local": False, "source": "owner"}}})
        assert write_owner_message(main_call[0].drive_root, "owner_model", "task-one", msg_id="owner_model:new", kind=KIND_OWNER_MODEL)
        return _LOST if when == "lost" else _BAD

    if when == "saving":
        original_save = loop_output_exhaustion._save
        frozen = []

        def held(call):
            original_save(call)
            if call.active_model == THIRD:
                frozen.append(working_checkpoint.read_working(main_call[0].drive_root, "task-one", 1)[1])
                switch()

        monkeypatch.setattr(loop_output_exhaustion, "_save", held)
    elif when == "reservation":
        original = loop_output_exhaustion._StepAttempts.__call__

        def claim(step, reservation):
            if step.target[0] == THIRD:
                switch()
            return original(step, reservation)

        monkeypatch.setattr(loop_output_exhaustion._StepAttempts, "__call__", claim)

    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD], {A: [_overload(), _overload()],
        B: [_step(clock, 400), _BAD if when in {"reservation", "saving"} else switch], C: [_says("unexpected")],
        "chosen": [_says("selected")]}, served={"chosen": "account-d"})
    assert run.models[:4] == [A, B, A, B] and C not in run.models
    if when == "lost":
        assert len(run.models) == 4 and run.source == "provider_outcome_unknown_no_resend"
    else:
        assert run.models[4] == "chosen" and run.text == "selected"
    if when == "saving":
        ctx, gateway, owner, events, *_ = main_call
        tools = _sibling_main(monkeypatch, ctx, owner, [SIBLING, THIRD])
        tools._ctx.task_attempt = 2
        saved, = frozen
        assert saved["route"]["active_model"] == SIBLING and saved["route"]["route_choice"]["overload_trial"]["spent"]
        saved["_working_handoff"] = {"source_task_id": "task-one", "from_attempt": 1, "boundary": "ready", "cause": "worker_crash"}
        monkeypatch.setattr("ouroboros.loop._load_working_recovery", lambda *_: saved)
        start = len(gateway.uploads)
        text, _, _, _ = _run_sibling_loop(ctx, tools, events)
        assert text == "selected" and gateway.uploads[start][0]["model"] == "chosen"


def test_checkpoint_retains_delay_not_permission_to_override_a_control(clock):
    from ouroboros.loop_llm_call import RESTORED_UNKNOWN_ROUND_KEY

    role = "consciousness"
    ctx = SimpleNamespace(primary_route={"model": MODEL, "role": role, "use_local": False}, task_metadata={},
                          context_fit_plan=SimpleNamespace(model_role="fallback:0"), route_choice=route_choice.following(role),
                          active_model=SIBLING, active_use_local=False)
    limit = SimpleNamespace(tools=SimpleNamespace(_ctx=ctx), accumulated_usage={}, active_model=SIBLING,
                            active_use_local=False, round_idx=2)
    failure = dict(model=MODEL, use_local=False, requested_profile="", failure_code="provider_transient", overload_role=role,
                   failure_cause="overload", failure_generation="unknown", llm_call_id="f", attempt_custody_state="settled",
                   retry_after_until_ts=1800000337, retry_after_sec=337)
    answer = dict(model=SIBLING, use_local=False, requested_profile="", llm_call_id="a")
    for changed in [dict(overload_role="fallback:1"), dict(failure_cause="quota"), dict(retry_after_until_ts=None),
                    dict(attempt_end_known=False), dict(failure_generation="started"), dict(requested_profile="other")]:
        choice = route_choice.explicit("fallback")
        observation.carry_overload_return(ctx, choice, {**failure, **changed}, "fallback:0", answer)
        assert "overload_return" not in choice
    choice = route_choice.explicit("fallback")
    observation.carry_overload_return(ctx, choice, failure, "fallback:0", answer)
    state = json.loads(json.dumps({"route": {"route_choice": choice}}))
    ctx.route_choice = route_choice.restored_choice(ctx, state)
    clock[0] = 400
    limit.accumulated_usage[RESTORED_UNKNOWN_ROUND_KEY] = {}
    assert not observation.request_due_return(limit, None)
    limit.accumulated_usage.clear()
    assert not observation.request_due_return(limit, object())
    assert observation.request_due_return(limit, None) and ctx.active_role_override == role
    assert not observation.request_due_return(limit, None)
    ctx.route_choice = route_choice.restored_choice(ctx, state)
    ctx.primary_route["model"] = THIRD
    assert not observation.request_due_return(limit, None) and "overload_return" not in ctx.route_choice


def _cut():
    row = _reply(ROUTE, {"role": "assistant", "content": ""})
    row.update(outcome="incomplete", problem={"code": "incomplete", "context": {"reason": "max_output_tokens"}})
    return row, "response_received"


@pytest.mark.parametrize("reason", [None, "other"])
def test_incomplete_trial_cannot_supply_tools_or_text(main_call, monkeypatch, clock, reason):
    from ouroboros.observability import latest_llm_response_text

    row, state = _cut()
    row["problem"]["context"] = {"reason": reason} if reason else {}
    row["message"]["content"] = "incomplete trial"
    if reason:
        row["message"]["tool_calls"] = [{"id": "no", "type": "function", "function": {
            "name": "switch_model", "arguments": '{"primary":"return"}'}}]
    run = _scripted_round(main_call, monkeypatch, [SIBLING], {
        A: [_overload(), (row, state), _says("unexpected")], B: [_step(clock, 400), _says("continued") if reason else _BAD]})
    assert run.models == [A, B, A, B]
    assert run.usage["primary_return_results"][0]["status"] == "no_accepted_response"
    assert "incomplete trial" not in str(run.uploads[-1][0]["messages"])
    if reason:
        assert run.text == "continued" and "NOT STARTED" in str(run.uploads[-1][0]["messages"])
    else:
        assert latest_llm_response_text(main_call[0].drive_root, "task-one") == "incomplete trial"
        assert not latest_llm_response_text(main_call[0].drive_root, "task-one", for_answer=True)


def test_warm_resume_after_dispatch_honors_the_original_claim(main_call, monkeypatch, clock):
    from ouroboros import budget_pause, loop_llm_call
    from ouroboros.model_wait import ModelWaitInterrupted

    resumed = []
    send = loop_llm_call._send_main_candidate

    def abandon(*args, **kwargs):
        reply = send(*args, **kwargs)
        if clock[0] == 401 and not resumed:
            interruption = ModelWaitInterrupted("owner_pause")
            interruption.receiver_abandoned = True
            raise interruption
        return reply

    monkeypatch.setattr(loop_llm_call, "_send_main_candidate", abandon)

    def warm(limit, **kwargs):
        if claim := limit.accumulated_usage.get("_return_claim"):
            resumed.append(claim)

    monkeypatch.setattr(budget_pause, "enter_owner_pause", warm)
    run = _scripted_round(main_call, monkeypatch, [SIBLING], {
        A: [_overload(), _step(clock, 401), _says("unexpected")], B: [_step(clock, 400), _says("unexpected")]})
    assert resumed and run.models == [A, B, A] and run.source == "provider_outcome_unknown_no_resend"
    assert run.usage["_pending_transport_outcome"]["physical_attempt_id"] == resumed[0]["attempt_id"]


def test_trial_cut_informs_the_spare_not_another_primary_request(main_call, monkeypatch, clock):
    run = _scripted_round(main_call, monkeypatch, [SIBLING], {
        A: [_overload(), _cut, _says("unexpected")], B: [_step(clock, 400), _says("continued")]})
    assert run.models == [A, B, A, B] and run.text == "continued"
    assert "length limit before any visible text" in str(run.uploads[-1][0]["messages"])


@pytest.mark.parametrize("during_trial", [False, True])
def test_cut_spare_with_whole_call_neither_arms_nor_answers_a_trial(main_call, monkeypatch, clock, during_trial):
    def partial():
        clock[0] = 400
        row, state = _cut()
        row["message"]["tool_calls"] = [{"id": "cut-spare", "type": "function", "function": {
            "name": "switch_model", "arguments": '{"primary":"return"}'}}]
        return row, state

    steps = [_step(clock, 400)] if during_trial else []
    run = _scripted_round(main_call, monkeypatch, [SIBLING], {
        A: [_overload(), _overload(), _says("unexpected")], B: [*steps, partial, _says("continued")]})
    if during_trial:
        assert run.models == [A, B, A, B] and run.text != "continued"
        assert run.usage["primary_return_results"][0]["status"] == "no_accepted_response"
    else:
        assert run.models == [A, B, B] and run.text == "continued" and not run.usage.get("primary_return_results")
        assert "NOT STARTED" in str(run.uploads[-1][0]["messages"])


@pytest.mark.parametrize("calls", [False, True])
def test_partial_trial_never_transfers_authorship_or_executes_calls(main_call, monkeypatch, clock, calls):
    row, state = _cut()
    row["message"]["content"] = "partial text from A"
    if calls:
        row["message"]["tool_calls"] = [{"id": "cut-call", "type": "function", "function": {
            "name": "switch_model", "arguments": '{"primary":"return"}'}}]
    run = _scripted_round(main_call, monkeypatch, [SIBLING], {
        A: [_overload(), (row, state), _says("unexpected")], B: [_step(clock, 400), _says("continued")]})
    assert run.models == [A, B, A, B] and run.text == "continued"
    assert run.usage["primary_return_results"][0]["status"] == "no_accepted_response"
    assert [r["to_binding"][0] for r in run.usage["accepted_routes"]] == [SIBLING]
    assert run.usage["rounds"] == 2  # both B replies, not the rejected A fragment
    sent = str(run.uploads[-1][0]["messages"])
    assert "partial reply was not accepted" in sent and ("cut-call" in sent) == calls
    assert "partial text from A" not in sent


@pytest.mark.parametrize("same_model", [True, False])
def test_refused_trial_keeps_spare_native_bytes_off_primary_and_on_spare(main_call, monkeypatch, clock, same_model):
    from ouroboros import config, llm_claudexor

    monkeypatch.setattr(llm_claudexor, "owned_engine_version", lambda: config.CLAUDEXOR_MODEL_TURN_STATE_MIN_VERSION)
    route = {**SIBLING_C, "model": A if same_model else B}
    live = {"route": route, "format": "codex.turn.v1", "payload": {"turnState": "spare-only-live"}}

    def spare():
        row, state = _step(clock, 400)()
        native = result()["message"]["nativeContinuation"]
        native["route"] = route
        native["payload"][0]["encrypted_content"] = "only-for-spare"
        row["message"]["nativeContinuation"] = native
        row["nativeContinuation"] = live
        return row, state

    steps = {A: [_overload(), spare, _overload(), _says("stayed")]} if same_model else {
        A: [_overload(), _overload()], B: [spare, _says("stayed")]}
    run = _scripted_round(main_call, monkeypatch, [MODEL if same_model else SIBLING], steps, accounts=("account-c",))
    assert run.sent == [(A, "account-a"), (route["model"], "account-c")] * 2
    assert run.uploads[2][0].get("nativeContinuation") is None
    assert run.uploads[3][0]["nativeContinuation"] == live
    assert "only-for-spare" not in str(run.uploads[2][0])
    assert "only-for-spare" in str(run.uploads[3][0])


def test_a_rejected_cut_cannot_supply_the_terminal_answer(main_call, monkeypatch, clock):
    from ouroboros.observability import latest_llm_response_text

    row, state = _cut()
    row["message"]["content"] = "rejected partial trial"
    run = _scripted_round(main_call, monkeypatch, [SIBLING], {
        A: [_overload(), (row, state)], B: [_step(clock, 400), _BAD]})
    assert run.models == [A, B, A, B]
    assert latest_llm_response_text(main_call[0].drive_root, "task-one") == "rejected partial trial"
    assert latest_llm_response_text(main_call[0].drive_root, "task-one", for_answer=True) == ""
    assert "rejected partial trial" not in run.text


def test_spent_return_with_only_fragments_cannot_finish_on_spare_progress(main_call, monkeypatch, clock):
    from ouroboros.agent_task_pipeline import _durable_terminal_status

    def spare():
        row, state = _step(clock, 400)()
        row["message"]["content"] = "Saved progress"
        return row, state

    row, state = _cut()
    row["message"]["content"] = "rejected fragment"
    run = _scripted_round(main_call, monkeypatch, [SIBLING], {A: [_overload(), (row, state)], B: [spare, (row, state)]})
    assert run.models == [A, B, A, B] and "Saved progress" in run.text and "rejected fragment" not in run.text
    assert _durable_terminal_status(None, {}, run.usage["execution_status"], existing={}, usage=run.usage) == "failed"
    assert run.usage.get("terminal_provider_cause") != "provider_outcome_unknown"


def test_spare_omissions_travel_with_the_saved_and_restored_schemas(main_call, monkeypatch, clock):
    from ouroboros import loop, working_checkpoint
    from ouroboros.tool_policy import adopt_route_omissions, route_omitted_purposes

    due, restore = loop.request_due_return, loop._restore_spare
    expected = {"held": "spare guidance"}
    restored = []

    def select(limit, episode):
        if due(limit, episode):
            adopt_route_omissions(limit.tools._ctx, expected, purposes=expected)
            return True
        return False

    def trial():
        state = working_checkpoint.read_working(main_call[0].drive_root, "task-one", 1)[1]
        assert state["route_left_out_tool_names"] == ["held"] and state["route_left_out_tool_purposes"] == expected
        return _overload()

    def leave(limit, *args, **kwargs):
        adopt_route_omissions(limit.tools._ctx, ["wrong"])
        restore(limit, *args, **kwargs)
        restored.append(route_omitted_purposes(limit.tools._ctx))

    monkeypatch.setattr(loop, "request_due_return", select)
    monkeypatch.setattr(loop, "_restore_spare", leave)
    run = _scripted_round(main_call, monkeypatch, [SIBLING], {
        A: [_overload(), trial], B: [_step(clock, 400), _says("continued")]})
    assert restored == [expected] and run.text == "continued"


def test_capability_change_is_visible_on_both_projections(main_call, monkeypatch, clock):
    from ouroboros import capability_breakage as cb

    def script(tools):
        tools._ctx._capability_breakage_told = {"facts": {}, "mcp": True}
        return {A: [_overload(), _overload()], B: [_step(clock, 400), _step(clock, 401), _says("stayed")]}

    monkeypatch.setattr(cb, "read_facts", lambda *a, **k: cb.Observed({"mcp:test": "connection changed"} if clock[0] else {}))
    run = _scripted_round(main_call, monkeypatch, [SIBLING], script)
    assert run.models == [A, B, A, B, B]
    assert [str(payload["messages"]).count("connection changed") for payload, _ in run.uploads] == [0, 0, 1, 1, 1]


def test_placement_is_visible_on_both_projections(main_call, monkeypatch, clock):
    from ouroboros import projects_registry

    monkeypatch.setattr(projects_registry, "project_binding_for_task", lambda *a, **k: {
        "placement_admission": True, "bound_at": "moved", "project_id": "new-room"} if clock[0] else {})
    monkeypatch.setattr(projects_registry, "get_project", lambda *a, **k: {"name": "New room"})
    run = _scripted_round(main_call, monkeypatch, [SIBLING], {
        A: [_overload(), _overload()], B: [_step(clock, 400), _says("stayed")]})
    assert run.models == [A, B, A, B]
    assert all(str(payload["messages"]).count("[PROJECT_PLACEMENT moved]") == 1 for payload, _ in run.uploads[2:])


@pytest.mark.parametrize("change", ["none", "words", "model", "yield"])
def test_cut_checkpoint_resumes_spare_walk_without_replaying_primary(main_call, monkeypatch, clock, change):
    from ouroboros import loop_output_exhaustion as recovery
    from ouroboros import owner_model, working_checkpoint

    saved = []
    write = working_checkpoint.save_model_call

    def watch(**kwargs):
        write(**kwargs)
        if not saved and getattr(kwargs.get("model_call"), "overload_trial", False):
            saved.append(working_checkpoint.read_working(main_call[0].drive_root, "task-one", 1)[1])

    def resumed_spare():
        claim = working_checkpoint.read_working(main_call[0].drive_root, "task-one", 2)[1]["usage"][recovery.KEY]
        assert claim["pending"] == "fallback" and claim["attempt_id"]
        return _says("continued")

    native = result()["message"]["nativeContinuation"]
    native["route"] = {**SIBLING_C, "credentialProfileId": "account-b"}

    def spare():
        row, state = _step(clock, 400)()
        row["message"]["nativeContinuation"] = native
        return row, state

    def script(tools):
        tools._ctx.task_model_override = None  # a follower must not rebind the spare's saved rows to Main
        return {A: [_overload(), _cut, _says("unexpected")], B: [spare, _says("continued"), resumed_spare],
                C: [_says("selected")]}

    monkeypatch.setattr(working_checkpoint, "save_model_call", watch)
    if change == "yield":
        from ouroboros import loop
        from ouroboros.model_wait import OWNER_WORDS_WAITING, ModelWaitInterrupted

        original = loop._call_round_model
        def interrupt(call):
            if call.output_recovery_fallback:
                monkeypatch.setattr(loop, "_call_round_model", original)
                raise ModelWaitInterrupted(OWNER_WORDS_WAITING)
            return original(call)
        monkeypatch.setattr(loop, "_call_round_model", interrupt)
    run = _scripted_round(main_call, monkeypatch, [SIBLING], script, served={C: "account-c"})
    assert run.models == [A, B, A, B] and "_return_claim" not in saved[0]["usage"]
    assert native in [r.get("nativeContinuation") for r in run.uploads[-1][0]["messages"]]
    assert "length limit before any visible text" in str(run.uploads[-1][0]["messages"])
    assert saved[0]["route"]["active_model"] == SIBLING
    assert saved[0]["route"]["route_choice"]["source"] == "fallback"
    ctx, gateway, owner, events, *_ = main_call
    tools = _sibling_main(monkeypatch, ctx, owner, [SIBLING])
    tools._ctx.task_model_override = None
    tools._ctx.task_attempt = 2
    saved[0]["_working_handoff"] = {"source_task_id": "task-one", "from_attempt": 1, "boundary": "ready", "cause": "worker_crash"}
    monkeypatch.setattr("ouroboros.loop._load_working_recovery", lambda *_: saved[0])
    if change == "words":
        revision = saved[0]["usage"][recovery.KEY]["owner_revision"] + 1
        monkeypatch.setattr(recovery, "_owner_revision", lambda _: revision)
    elif change == "model":
        monkeypatch.setattr(owner_model, "read_current", lambda _: {"owner_model": {"action": "set", "request_id": "change"},
            "metadata": {"lead": {"model": THIRD, "use_local": False, "source": "owner"}}})
    text, _, _, _ = _run_sibling_loop(ctx, tools, events)
    if change == "model":
        assert gateway.uploads[4][0]["model"] == C and text == "selected"
        return
    assert text == "continued" and [payload["model"] for payload, _ in gateway.uploads[4:]] == [B]
    assert native in [r.get("nativeContinuation") for r in gateway.uploads[-1][0]["messages"]]
    assert "length limit before any visible text" in str(gateway.uploads[-1][0]["messages"])


@pytest.mark.parametrize("after_refusal", [False, True])
def test_pause_before_trial_resumes_from_spare_history(main_call, monkeypatch, clock, after_refusal):
    from ouroboros import budget_pause, loop
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.memory_inventory import VIEW_TRACE_KEY
    from ouroboros.model_wait import ModelWaitInterrupted

    class Parked(BaseException):
        pass

    ctx, gateway, owner, events, *_ = main_call
    held = []
    initial = loop._call_round_model
    due = loop.request_due_return

    def select(limit, episode):
        if due(limit, episode):
            limit.tools._ctx.memory_view_facts = {"view": "spare"}
            limit.accumulated_usage["_context_test_fit"] = "spare"
            return True
        return False

    monkeypatch.setattr(loop, "request_due_return", select)
    entering = budget_pause.enter_owner_pause
    native = result()["message"]["nativeContinuation"]
    native["route"] = {**SIBLING_C, "credentialProfileId": "account-b"}

    def pause(call):
        if call.overload_trial:
            call.accumulated_usage["_context_test_fit"] = "primary"
            call.tools._ctx._execution_trace[VIEW_TRACE_KEY] = {"view": "primary"}
        if (call.output_recovery_fallback if after_refusal else call.overload_trial):
            monkeypatch.setattr(loop, "_call_round_model", initial)
            held.append(call.tools._ctx)
            raise ModelWaitInterrupted("owner_pause")
        return initial(call)

    def save(limit, *args, **kwargs):
        if not held:
            return entering(limit, *args, **kwargs)
        held.append(limit)
        raise Parked

    def spare():
        row, state = _step(clock, 400)()
        row["message"]["nativeContinuation"] = native
        return row, state

    monkeypatch.setattr(loop, "_call_round_model", pause)
    monkeypatch.setattr(budget_pause, "enter_owner_pause", save)
    monkeypatch.setattr(budget_pause, "observe_task_runs", lambda *a, **k: {
        "runs": [], "observed_at": 0.0, "custody_read": "ok", "coverage_basis": "test"})
    with pytest.raises(Parked):
        _scripted_round(main_call, monkeypatch, [SIBLING], {A: [_overload(), _overload()], B: [spare, _says("continued")]})
    inner, limit = held
    monkeypatch.setattr(budget_pause, "enter_owner_pause", entering)
    monkeypatch.setattr(budget_pause, "_hold_control_reason", lambda _: "")
    budget_pause.begin_dispatch_fence("task-one")
    try:
        paused = budget_pause._exact_continuation_row(limit, inner, pause_id="pause", rail=budget_pause.RAIL_OWNER_PAUSE,
            scope="root", reason_text="Owner pause", root_task_id="task-one", fault={},
            local=budget_pause.local_producer_observation(inner, timeout_sec=0.0))
    finally:
        budget_pause.end_dispatch_fence("task-one")
    saved = json.loads(read_actor_source_bytes(ctx.drive_root, "task-one", paused["source_ref"]))
    assert saved["route"]["active_model"] == SIBLING and "_return_claim" not in saved["usage"]
    assert saved["usage"]["_context_test_fit"] == "spare" and saved["trace"][VIEW_TRACE_KEY] == {"view": "spare"}
    assert ("overload_trial" if after_refusal else "overload_return") in saved["route"]["route_choice"]
    fresh = _sibling_main(monkeypatch, ctx, owner, [SIBLING])
    fresh._ctx.task_id = "task-one"
    budget_pause.set_budget_pause(ctx.drive_root, "task-one", {**paused, "state": budget_pause.STATE_RESUME_GRANTED,
        "grant": {"grant_id": "resume", "generation": 1, "paused_duration_sec": 1.0}})
    fresh._ctx.budget_pause_resume = {"pause_id": "pause", "pause_generation": paused["pause_generation"],
                                      "grant_id": "resume", "grant_generation": 1, "authority": "explicit_resume"}
    text, usage, _, _ = _run_sibling_loop(ctx, fresh, events)
    assert usage["budget_pause_resume"]["grant_id"] == "resume" and text == "continued"
    assert [payload["model"] for payload, _ in gateway.uploads] == [A, B, A, B]
    assert native in [r.get("nativeContinuation") for r in gateway.uploads[-1][0]["messages"]]


def test_cut_after_engine_edit_uses_the_binding_that_was_sent(main_call, monkeypatch, clock):
    from ouroboros import loop_output_exhaustion as recovery
    from ouroboros import working_checkpoint

    def moved():
        monkeypatch.setenv("OUROBOROS_MODEL", "claudexor@build-box::codex=gpt-6")
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "remote-pin", "fallback": ["account-b"]}))
        return _cut()

    def continued():
        record = working_checkpoint.read_working(main_call[0].drive_root, "task-one", 1)[1]["usage"][recovery.KEY]
        assert record["tried"][0] == [MODEL, False, "account-a"]
        return _says("continued")

    run = _scripted_round(main_call, monkeypatch, [SIBLING], {A: [_overload(), moved], B: [_step(clock, 400), continued]})
    assert run.models == [A, B, A, B] and run.text == "continued"


@pytest.mark.parametrize("lost", [True, False])
def test_unknown_or_quota_on_the_spare_does_not_buy_another_generation(main_call, monkeypatch, clock, lost):
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD] if lost else [SIBLING], {
        A: [_overload(), _overload(), _says("unexpected")], B: [_step(clock, 400), _LOST if lost else _QUOTA, _says("unexpected")],
        C: [_says("unexpected")]})
    assert [row[0]["model"] for row in run.uploads] == [A, B, A, B]
    assert not run.waits and not run.cards
    assert run.source == ("provider_outcome_unknown_no_resend" if lost else "resource_refusal_no_resend")


def test_no_answer_spare_does_not_discard_trial_exclusion(main_call, monkeypatch, clock):
    run = _scripted_round(main_call, monkeypatch, [SIBLING], {
        A: [_overload(), _overload(), _says("unexpected")], B: [_step(clock, 400), _cut, _cut, _says("unexpected")]})
    assert run.models == [A, B, A, B] and "unexpected" not in run.text


def test_spare_dispatch_uses_the_checked_binding_even_when_settings_move(main_call, monkeypatch, clock):
    from ouroboros import loop_output_exhaustion as recovery

    original = recovery._StepAttempts.__init__

    def move(self, ctx, record, step, target):
        original(self, ctx, record, step, target)
        if record.get("return_walk"):
            assert target == [MODEL, False, "account-b"]
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "fallback": ["account-a"]}))

    monkeypatch.setattr(recovery._StepAttempts, "__init__", move)
    before_reply = []

    def next_reply():
        before_reply.extend(e["lead"] for e in main_call[3].queue if e.get("type") == "work_lead")
        return _says("stayed")

    def script(tools):
        tools._ctx.event_queue = main_call[3]
        return {A: [_overload(), _step(clock, 400), _overload(), _step(clock, 401), next_reply]}

    run = _scripted_round(main_call, monkeypatch, [MODEL], script, accounts=("account-b",))
    assert run.sent == [(A, "account-a"), (A, "account-b")] * 2 + [(A, "account-a")] and run.text == "stayed"
    assert run.usage["accepted_routes"][-2]["to_binding"] == (MODEL, False, "account-b")
    assert before_reply[-1]["basis"] == "fallback"


def test_spent_primary_stays_excluded_after_in_flight_pin_change(main_call, monkeypatch, clock):
    def moved():
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "new-pin", "fallback": ["account-b", "account-a"]}))
        return _overload()

    run = _scripted_round(main_call, monkeypatch, [SIBLING, MODEL], {
        A: [_overload(), moved, _says("unexpected")], B: [_step(clock, 400), _BAD]}, accounts=("account-b", "account-a"))
    assert run.models == [A, B, A, B]


def test_trial_claim_is_durable_before_the_engine_receives_it(main_call, monkeypatch, clock):
    from ouroboros import working_checkpoint

    frozen = []

    def trial():
        saved = working_checkpoint.read_working(main_call[0].drive_root, "task-one", 1)[1]
        frozen.append(saved)
        return _step(clock, 401)()

    run = _scripted_round(main_call, monkeypatch, [SIBLING], {
        A: [_overload(), trial, _says("home")], B: [_step(clock, 400), _says("missed")]})
    assert run.models == [A, B, A, A] and "_return_claim" not in run.usage
    assert frozen[0]["route"]["active_model"] == SIBLING
    ctx, gateway, owner, events, *_ = main_call
    tools = _sibling_main(monkeypatch, ctx, owner, [SIBLING])
    monkeypatch.setattr("ouroboros.loop._load_working_recovery", lambda *_: frozen[0])
    from ouroboros.agent_task_pipeline import _durable_terminal_status
    from ouroboros.outcomes import derive_loop_outcome

    frozen[0]["messages"].insert(-1, {"role": "assistant", "content": "Saved progress: still working"})
    text, restored, _, trace = _run_sibling_loop(ctx, tools, events)
    status = derive_loop_outcome(text, restored, trace)["outcome_axes"]["execution"]["status"]
    assert _durable_terminal_status(None, {}, status, existing={}, usage=restored) == "failed"
    assert restored["terminal_provider_cause"] == "provider_outcome_unknown"
    assert len(gateway.uploads) == 4 and trace["forced_finalization"]["source"] == "provider_outcome_unknown_no_resend"
    assert restored["_pending_transport_outcome"]["physical_attempt_id"] == frozen[0]["usage"]["_return_claim"]["attempt_id"]
    monkeypatch.setattr("ouroboros.transport_custody.reservation_released", lambda record, task: task == "task-one")
    assert not observation.return_interrupted(frozen[0]["usage"], {})


@pytest.mark.parametrize("stage", ["primary", "alternative"])
def test_wrap_up_at_return_claim_is_not_a_cancellation(main_call, monkeypatch, clock, stage):
    from ouroboros import working_checkpoint
    from ouroboros.cancel_intents import STOP_POLICY_FINALIZE, request_cancel
    from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION
    from ouroboros.owner_mailbox import KIND_FINALIZE_NOW, write_owner_message
    from supervisor.owner_stop import owner_stop_control_id

    write = working_checkpoint._write
    attempts = []

    def interrupt(ctx, limit, boundary, **kwargs):
        usage = limit.accumulated_usage
        claim = usage.get("_return_claim") if stage == "primary" else usage.get("_output_exhaustion_recovery")
        if not attempts and claim and claim.get("attempt_id"):
            attempts.append(dict(claim))
            intent = request_cancel(ctx.drive_root, ctx.task_id, requested_stop_policy=STOP_POLICY_FINALIZE)
            write_owner_message(ctx.drive_root, REASON_OWNER_REQUESTED_FINALIZATION, ctx.task_id,
                                msg_id=owner_stop_control_id(intent), kind=KIND_FINALIZE_NOW)
            raise OSError("temporary write failure at claim")
        return write(ctx, limit, boundary, **kwargs)

    monkeypatch.setattr(working_checkpoint, "_write", interrupt)
    run = _scripted_round(main_call, monkeypatch, [SIBLING], {
        A: [_overload(), _overload(), _says("wrap")], B: [_step(clock, 400), _says("wrap")]})
    from ouroboros.transport_custody import reservation_released

    claim, = attempts
    assert reservation_released(claim, "task-one")
    assert run.usage["reason_code"] == REASON_OWNER_REQUESTED_FINALIZATION
    if stage == "primary":
        assert run.models == [A, B, B] and "[OWNER_STOP]" in str(run.uploads[-1][0]["messages"])
        assert run.text == "wrap"
    else:
        assert run.models == [A, B, A] and "wrap" not in run.text


@pytest.mark.parametrize("write_failure", [False, True, "switch", "wrap", "persistent"])
def test_ready_spare_round_cannot_become_a_return_after_restart(main_call, monkeypatch, clock, write_failure):
    from ouroboros import owner_model, working_checkpoint
    from ouroboros.cancel_intents import STOP_POLICY_FINALIZE, request_cancel
    from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION
    from ouroboros.owner_mailbox import KIND_FINALIZE_NOW, write_owner_message
    from supervisor.owner_stop import owner_stop_control_id

    ctx, gateway, owner, events, *_ = main_call
    frozen = []
    failed = []
    write = working_checkpoint._write

    def interrupt(tool_ctx, limit, boundary, **kwargs):
        if write_failure and (not failed or write_failure == "persistent") and boundary == "ready" and limit.round_idx == 2:
            prior = working_checkpoint.read_working(ctx.drive_root, "task-one", 1)[1]
            failed.append((prior["working"]["boundary"], len(gateway.uploads)))
            if write_failure == "switch":
                monkeypatch.setattr(owner_model, "read_current", lambda _: {"owner_model": {"action": "set", "request_id": "new"},
                    "metadata": {"lead": {"model": THIRD, "use_local": False, "source": "owner"}}})
            elif write_failure == "wrap":
                intent = request_cancel(ctx.drive_root, "task-one", requested_stop_policy=STOP_POLICY_FINALIZE)
                write_owner_message(ctx.drive_root, REASON_OWNER_REQUESTED_FINALIZATION, "task-one",
                                    msg_id=owner_stop_control_id(intent), kind=KIND_FINALIZE_NOW)
            raise OSError("temporary write failure")
        return write(tool_ctx, limit, boundary, **kwargs)

    monkeypatch.setattr(working_checkpoint, "_write", interrupt)

    def in_flight():
        frozen.append(working_checkpoint.read_working(ctx.drive_root, "task-one", 1)[1])
        return _says("original")

    steps = {A: [_overload(), _step(clock, 402), _says("home")],
             B: [_step(clock, 100), in_flight, _step(clock, 401), _says("missed")], C: [_step(clock, 200), _says("selected")]}
    if write_failure == "persistent":
        with pytest.raises(OSError, match="temporary write failure"):
            _scripted_round(main_call, monkeypatch, [SIBLING], steps)
        assert failed == [("post_batch", 2)] * 2 and len(gateway.uploads) == 2
        return
    run = _scripted_round(main_call, monkeypatch, [SIBLING], steps, served={C: "account-c"})
    if write_failure == "switch":
        assert run.models == [A, B, C, C] and run.text == "selected"
        return
    if write_failure == "wrap":
        assert run.usage["reason_code"] == REASON_OWNER_REQUESTED_FINALIZATION and len(run.models) <= 3
        return
    assert run.models == [A, B, B] and clock[0] == 100
    assert failed == ([("post_batch", 2)] if write_failure else [])
    saved, = frozen
    assert saved["working"]["boundary"] == "ready" and saved["round_idx"] == 2
    saved["_working_handoff"] = {"source_task_id": "task-one", "from_attempt": 1, "boundary": "ready", "cause": "worker_crash"}
    tools = _sibling_main(monkeypatch, ctx, owner, [SIBLING])
    tools._ctx.task_attempt = 2
    monkeypatch.setattr("ouroboros.loop._load_working_recovery", lambda *_: saved)
    clock[0] = 400
    text, usage, _, _ = _run_sibling_loop(ctx, tools, events)
    assert [payload["model"] for payload, _ in gateway.uploads[3:]] == [B, A, A]
    assert text == "home" and "tool-401" in str(gateway.uploads[4][0]["messages"])
    returned, = usage["primary_return_results"]
    assert returned["status"] == "accepted_response" and returned["retry_after_until_ts"] == 1800000337


def test_proved_release_rebuilds_trial_without_losing_spare_replay(main_call, monkeypatch, clock):
    from ouroboros import held_notes, working_checkpoint

    frozen = []
    capture = held_notes.continuation_capture

    def maps(plan, mode):
        # Distinguishable chapter lists on the two routes, using the real continuation encoder.
        facts = {"host_sections_addressed": [{"section_id": "body_map", "form": plan.model_role}]}
        return capture(SimpleNamespace(low_projection=SimpleNamespace(memory_facts=facts)), mode)

    monkeypatch.setattr(held_notes, "continuation_capture", maps)

    def spare():
        row, state = _step(clock, 400)()
        native = result()["message"]["nativeContinuation"]
        native["route"] = SIBLING_C
        native["payload"][0]["encrypted_content"] = "spare-replay"
        row["message"]["nativeContinuation"] = native
        return row, state

    def trial():
        frozen.append(working_checkpoint.read_working(main_call[0].drive_root, "task-one", 1)[1])
        return _overload()

    run = _scripted_round(main_call, monkeypatch, [SIBLING], {
        A: [_overload(), trial, _overload()], B: [spare, _says("stayed")]}, accounts=("account-c",))
    assert run.models == [A, B, A, B] and "spare-replay" in str(frozen[0]["messages"])
    assert frozen[0]["held_note_capture"]["book_maps"] == [{"section_id": "body_map", "form": "fallback:0"}]
    ctx, gateway, owner, events, *_ = main_call
    tools = _sibling_main(monkeypatch, ctx, owner, [SIBLING], accounts=("account-c",))
    tools._ctx.task_attempt = 2
    frozen[0]["_working_handoff"] = {"source_task_id": "task-one", "from_attempt": 1, "boundary": "ready", "cause": "worker_crash"}
    monkeypatch.setattr("ouroboros.loop._load_working_recovery", lambda *_: frozen[0])
    monkeypatch.setattr("ouroboros.transport_custody.reservation_released", lambda record, task: task == "task-one")
    text, _, _, _ = _run_sibling_loop(ctx, tools, events)
    assert text == "stayed" and [payload["model"] for payload, _ in gateway.uploads[4:]] == [A, B]
    assert "spare-replay" not in str(gateway.uploads[4][0]) and "spare-replay" in str(gateway.uploads[5][0])


@pytest.mark.parametrize("refused", [True, False])
def test_first_spare_cut_keeps_the_exclusion_until_a_whole_reply(main_call, monkeypatch, clock, refused):
    def partial():
        row, state = _cut()
        row["message"]["tool_calls"] = _step(clock, 100)()[0]["message"]["tool_calls"]
        return row, state

    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD], {
        A: [_overload(), _step(clock, 410), _says("home")], B: [partial, _BAD if refused else _step(clock, 400), _says("missed")],
        C: [_step(clock, 400), _says("missed")]})
    assert run.models == [A, B, B, *([C] if refused else []), A, A] and run.text == "home"
    assert run.usage["primary_return_results"][0]["retry_after_until_ts"] == 1800000337


def test_saved_refusal_does_not_invent_an_empty_reply(monkeypatch):
    from ouroboros import loop
    from ouroboros import loop_output_exhaustion as recovery

    ctx = SimpleNamespace(accumulated_usage={recovery.KEY: {"return_walk": "provider_transient"}}, messages=[], llm_trace={})
    monkeypatch.setattr(loop, "_live_delivery_candidate", lambda _: None)
    monkeypatch.setattr(loop, "_forced_fallback_result", lambda c, trace, text, *a, **k: (text, c.accumulated_usage, trace))
    text, usage, _ = recovery.finish(ctx, reason="deadline")
    assert "return to the primary" in text and "length-limited" not in text and usage["reason_code"] == "deadline"


@pytest.mark.parametrize("limit", [True, False])
def test_replacement_spare_needs_a_whole_reply_before_the_due_trial(main_call, monkeypatch, clock, limit):
    def partial():
        clock[0] = 400
        row, state = _cut()
        if not limit:
            row["problem"]["context"] = {}
            row["message"]["content"] = "incomplete replacement"
        row["message"]["tool_calls"] = [{"id": "replacement", "type": "function", "function": {
            "name": "switch_model", "arguments": '{"primary":"return"}'}}]
        return row, state

    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD], {
        A: [_overload(), _says("home")], B: [_step(clock, 100), _BAD], C: [partial, _step(clock, 401)]})
    # The returning author's first final still goes through the ordinary handover check.
    assert run.models == [A, B, B, C, C, A, A] and "NOT STARTED" in str(run.uploads[4][0]["messages"])
    assert "incomplete replacement" not in str(run.uploads[4][0]["messages"])
    if not limit:
        assert not run.usage["llm_call_refs"][3].get("usable_solve_response")
    returned, = run.usage["primary_return_results"]
    assert returned["status"] == "accepted_response" and returned["reason"] == "overload_return"


@pytest.mark.parametrize("delay,repeat,third", [(None, False, False), (337000, False, False),
                                               (None, True, False), (None, True, True), (None, "length", True),
                                               (None, "empty_first", True), (None, "empty_second", True),
                                               (None, "limit_first", True), (337000, "prose_first", True),
                                               (337000, "prose_second", True)])
def test_incomplete_first_spare_cannot_supply_a_solve_or_switch(main_call, monkeypatch, clock, delay, repeat, third):
    row, state = _cut()
    row["problem"]["context"] = {}
    row["message"].update(content="unfinished", tool_calls=_step(clock, 10, arguments='{"primary":"return"}')()[0]["message"]["tool_calls"])
    monkeypatch.setattr("ouroboros.loop._dispatch_tool_batch", lambda *a, **k: pytest.fail("rejected call reached dispatch"))

    def primary():
        return _says("unexpected") if any(p["model"] == B for p, _ in main_call[1].uploads) else _overload(delay)

    spare = [(row, state)]
    if repeat in ("empty_first", "empty_second"):
        from ouroboros import loop_output_exhaustion as recovery
        from ouroboros.context_budget import bound_host_row
        from ouroboros.loop_messages import CONTEXT_FACTS_NAME

        main_call[0].messages.extend([bound_host_row(CONTEXT_FACTS_NAME, "old " * 10000),
                                      bound_host_row(CONTEXT_FACTS_NAME, "current")])
        monkeypatch.setattr(recovery, "_smaller_request", lambda *a: pytest.fail("overload episode tried to reclaim"))
        spare.insert(0 if repeat == "empty_first" else 1, _cut)
    elif repeat in ("prose_first", "prose_second"):
        limited, _ = _cut()
        limited["message"]["content"] = "limited prose"
        spare.insert(0 if repeat == "prose_first" else 1, (limited, state))
    elif repeat in ("length", "limit_first"):
        limited, _ = _cut()
        limited["message"] = row["message"]
        spare.insert(0 if repeat == "limit_first" else 1, (limited, state))
        spare.append(_BAD)
    elif repeat:
        spare.append((row, state))
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD] if third else [SIBLING], {
        A: [primary], B: spare + [_says("finished")], C: [_says("alternative")]})
    # Without a date the existing transient burst can try the primary before the spare.
    first = run.models.index(B)
    assert first >= 1 and run.models == [A] * first + [B, B] + ([C] if third else [])
    rejected = run.usage["llm_call_refs"][first:first + (2 if repeat else 1)]
    assert len(rejected) == (2 if repeat else 1) and not any(ref.get("usable_solve_response") for ref in rejected)
    informed = str(run.uploads[first + 1][0]["messages"])
    assert "limited prose" not in informed and "limited prose" not in run.text
    if repeat not in ("empty_first", "prose_first"):
        assert "NOT STARTED" in informed
    assert not run.usage.get("primary_return_results")
    assert "during the return trial" not in informed
    if not repeat:
        assert run.text == "finished"
    elif third:
        assert run.text == "alternative"
    else:
        assert "unfinished" not in run.text


@pytest.mark.parametrize("mixed", [False, True])
def test_established_spare_keeps_ordinary_output_recovery_before_deadline(main_call, monkeypatch, clock, mixed):
    from ouroboros.context_budget import bound_host_row
    from ouroboros.loop_messages import CONTEXT_FACTS_NAME

    main_call[0].messages.extend([bound_host_row(CONTEXT_FACTS_NAME, "old " * 10000),
                                  bound_host_row(CONTEXT_FACTS_NAME, "current")])
    row, state = _cut()
    row["problem"]["context"] = {}
    row["message"]["content"] = "rejected mixed reply"
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD], {
        A: [_overload()], B: [_step(clock, 10), _cut, (row, state) if mixed else _cut, _says("smaller")],
        C: [_says("alternative")]})
    if mixed:
        # The new author's final may require confirmation on C; no extra send to A or B.
        assert run.models[:5] == [A, B, B, B, C] and set(run.models[4:]) == {C} and run.text == "alternative", (run.models, run.text)
        assert "rejected mixed reply" not in str(run.uploads[-1][0]["messages"])
        return
    assert run.models == [A, B, B, B, B] and run.text == "smaller"
    assert len(str(run.uploads[-1][0]["messages"])) < len(str(run.uploads[-2][0]["messages"]))


@pytest.mark.parametrize("nonlimit", [False, True])
def test_spare_overload_alone_preserves_ordinary_length_progress(main_call, monkeypatch, clock, nonlimit):
    limited, state = _cut()
    limited["message"]["content"] = "kept progress"
    if nonlimit:
        limited["problem"]["context"] = {}
        limited["message"]["tool_calls"] = _step(clock, 20, arguments='{"primary":"return"}')()[0]["message"]["tool_calls"]
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD], {
        A: [_BAD], B: [_step(clock, 10), _overload(None)], C: [(limited, state), _says("whole")]})
    assert run.models[-2:] == [C, C] and run.text == "whole"
    assert ("kept progress" in str(run.uploads[-1][0]["messages"])) is not nonlimit
    if nonlimit:
        first = run.models.index(C)
        assert not run.usage["llm_call_refs"][first].get("usable_solve_response")
        assert "NOT STARTED" in str(run.uploads[first + 1][0]["messages"])
    assert not run.usage.get("primary_return_results")


@pytest.mark.parametrize("visible", [False, True])
def test_spare_only_informed_cut_cannot_dispatch(main_call, monkeypatch, clock, visible):
    from ouroboros import loop

    first, state = _cut()
    if visible:
        first["message"]["content"] = "kept progress"
    row, _ = _cut()
    row["problem"]["context"] = {}
    row["message"].update(content="rejected informed call", tool_calls=_step(clock, 20, arguments='{"primary":"return"}')()[0]["message"]["tool_calls"])
    dispatch = loop._dispatch_tool_batch

    def trap(limit, tools, tool_calls, *args, **kwargs):
        assert "tool-20" not in str(tool_calls), "informed incomplete tool reached dispatch"
        return dispatch(limit, tools, tool_calls, *args, **kwargs)

    monkeypatch.setattr(loop, "_dispatch_tool_batch", trap)
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD], {
        A: [_BAD], B: [_step(clock, 10), _overload(None)], C: [(first, state), (row, state), _says("whole")]})
    informed = run.models.index(C) + 1
    assert run.models[informed] == C and not run.usage["llm_call_refs"][informed].get("usable_solve_response")
    assert "rejected informed call" not in run.text and not run.usage.get("primary_return_results")


def test_fallback_admission_is_fixed_before_pin_change(main_call, monkeypatch, clock):
    from ouroboros.observability import latest_llm_response_text

    def moved():
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "new-pin", "fallback": ["account-b"]}))
        row, state = _cut()
        row["message"]["content"] = "old pin fragment"
        return row, state

    run = _scripted_round(main_call, monkeypatch, [SIBLING], {A: [_overload()], B: [moved, _says("whole")]})
    assert run.models == [A, B, B] and run.text == "whole"
    assert not run.usage["llm_call_refs"][1].get("usable_solve_response")
    assert "old pin fragment" not in str(run.uploads[-1][0]["messages"])
    assert latest_llm_response_text(main_call[0].drive_root, "task-one", for_answer=True) == "whole"


def test_withheld_primary_does_not_buy_a_caption(main_call, monkeypatch, clock):
    from ouroboros import vision_routing as vr

    prepare, markers = vr.prepare_messages_for_send, []
    monkeypatch.setattr(vr, "prepare_caption_image", lambda block, *_: (
        "fixture-vision", vr._image_url_from_block(block), vr._image_digest(block), "", ""))
    monkeypatch.setattr(main_call[0].llm, "vision_query", lambda *a, **k: pytest.fail("speculative caption"))

    def project(messages, *, routing):
        if routing.model_role == "main" and clock[0] == 400:
            with monkeypatch.context() as mode:
                mode.setenv("OUROBOROS_IMAGE_INPUT_MODE", "caption")
                image = {"type": "image_url", "image_url": {"url": "https://fixture.invalid/fresh.png"}}
                view = prepare([*messages, {"role": "user", "content": [image]}], routing=routing)
            markers.append(view[-1])
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "new-pin", "fallback": ["account-b"]}))
            return view
        return prepare(messages, routing=routing)

    monkeypatch.setattr(vr, "prepare_messages_for_send", project)
    run = _scripted_round(main_call, monkeypatch, [SIBLING], {A: [_overload()], B: [_step(clock, 400), _says("stayed")]})
    assert "no new caption" in str(markers)
    assert run.models == [A, B, B] and run.text == "stayed"


@pytest.mark.parametrize("reason", ["content_filter", None, "max_output_tokens"])
def test_responses_spare_keeps_incomplete_evidence_out_of_salvage(main_call, monkeypatch, clock, reason):
    from ouroboros import openai_responses
    from ouroboros.observability import latest_llm_response_text

    ctx = main_call[0]
    chat = ctx.llm.chat
    # Keep the scripted sender's physical receipts; substitute the Responses adapter's
    # normalized message and terminal facts at the chat boundary, before persistence.
    replies = []

    def answer(**kwargs):
        msg, usage = chat(**kwargs)
        if kwargs["model"] != SIBLING:
            return msg, usage
        replies.append(kwargs["messages"][:])
        body = {"status": "incomplete", "incomplete_details": {"reason": reason}, "output": [
            {"type": "message", "content": [{"type": "output_text", "text": "spare fragment"}]}]}
        if len(replies) > 1:
            body.update(status="completed", output=[{"type": "message", "content": [{"type": "output_text", "text": "whole"}]}])
        completion, facts = openai_responses.completion_view(body)
        choice, = completion["choices"]
        return choice["message"], {**usage, **facts, "response_finish_reason": choice["finish_reason"]}

    monkeypatch.setattr(ctx.llm, "chat", answer)
    # End the outage at the non-redial terminal rather than waiting out its real clock.
    monkeypatch.setattr("ouroboros.loop._transport_wait_step", lambda *a, **k: False)
    run = _scripted_round(main_call, monkeypatch, [SIBLING], {A: [_overload(), _BAD], B: [_says("stub")]})
    assert replies
    if reason == "max_output_tokens":
        assert run.text == "whole" and "spare fragment" not in str(replies[1])
        assert "partial reply was not accepted" in str(replies[1])
    else:
        assert latest_llm_response_text(ctx.drive_root, "task-one") == "spare fragment"
        assert latest_llm_response_text(ctx.drive_root, "task-one", for_answer=True) == ""
        assert "spare fragment" not in run.text


@pytest.mark.parametrize("before_dispatch", [True, False])
def test_restored_unconfirmed_alternative_reports_its_own_attempt(main_call, monkeypatch, clock, before_dispatch):
    from ouroboros import loop_output_exhaustion as recovery, working_checkpoint

    ctx, gateway, owner, events, *_ = main_call
    frozen = []

    original = recovery._StepAttempts.__call__

    def claim(step, reservation):
        original(step, reservation)
        if before_dispatch:
            frozen.append(working_checkpoint.read_working(ctx.drive_root, "task-one", 1)[1])

    monkeypatch.setattr(recovery._StepAttempts, "__call__", claim)

    def alternative():
        if not before_dispatch:
            frozen.append(working_checkpoint.read_working(ctx.drive_root, "task-one", 1)[1])
        return _says("later")

    run = _scripted_round(main_call, monkeypatch, [SIBLING], {A: [_overload(), _overload()], B: [_step(clock, 400), alternative]})
    assert run.models == [A, B, A, B]
    saved, = frozen
    attempt = saved["usage"][recovery.KEY]["attempt_id"]
    saved["_working_handoff"] = {"source_task_id": "task-one", "from_attempt": 1, "boundary": "ready", "cause": "worker_crash"}
    tools = _sibling_main(monkeypatch, ctx, owner, [SIBLING])
    tools._ctx.task_attempt = 2
    monkeypatch.setattr("ouroboros.loop._load_working_recovery", lambda *_: saved)
    _, usage, _, trace = _run_sibling_loop(ctx, tools, events)
    assert len(gateway.uploads) == 4
    assert usage["terminal_provider_cause"] == "provider_outcome_unknown"
    assert usage["_pending_transport_outcome"]["physical_attempt_id"] == attempt
    assert "dispatch" in usage["terminal_provider_notice"].lower() and "unconfirmed" in usage["terminal_provider_notice"]
    assert trace["forced_finalization"]["source"] == "provider_outcome_unknown_no_resend"


def test_return_settles_against_sent_engine_even_after_main_moved(monkeypatch, clock):
    import queue

    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.model_slots import route_binding

    monkeypatch.setenv("OUROBOROS_MODEL", "claudexor@build-box::codex=gpt-6")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "remote-pin"}))
    with pytest.raises(ConnectionUnavailable):
        route_binding(MODEL, False, "main")  # live pin refuses a new dispatch to the old engine
    binding = (MODEL, False, "local-pin")
    owner = SimpleNamespace(primary_route={"model": MODEL, "role": "main", "use_local": False}, task_id="test",
                            task_metadata={}, event_queue=queue.Queue(), route_choice={"overload_trial": {"primary": list(binding)}},
                            _lead_return_from={"model": SIBLING}, _primary_return_requested={"reason": "overload_return",
                                                                                          "requested_binding": binding})
    ctx = SimpleNamespace(tools=SimpleNamespace(_ctx=owner), active_model=MODEL, active_use_local=False, accumulated_usage={})
    observation.record_round_route_result(ctx, "main", accepted=True, own_call={"model": MODEL, "use_local": False,
                                                                              "requested_profile": "local-pin"})
    assert ctx.accumulated_usage["primary_return_results"][0]["status"] == "accepted_response"
    assert owner.event_queue.get_nowait()["lead"]["model"] == MODEL and owner._lead_return_from is None


def test_pin_moved_during_accepted_trial_agrees_with_published_lead(main_call, monkeypatch, clock):
    def moved():
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "new-pin", "fallback": ["account-b"]}))
        return _step(clock, 401)()

    before_next_answer = []

    def home():
        before_next_answer.extend(e["lead"] for e in main_call[3].queue if e.get("type") == "work_lead")
        return _says("home")

    def script(tools):
        tools._ctx.event_queue = main_call[3]
        return {A: [_overload(), moved, home], B: [_step(clock, 400), _says("unexpected")]}

    run = _scripted_round(main_call, monkeypatch, [SIBLING], script)
    assert run.sent[2:] == [(A, "account-a"), (A, "new-pin")] and run.text == "home", run.sent
    returned, = run.usage["primary_return_results"]
    assert returned["actual_binding"] == (MODEL, False, "account-a") and returned["status"] == "accepted_response"
    leads = before_next_answer
    assert leads[-2]["basis"] == "fallback" and leads[-1]["model"] == MODEL and "primary" not in leads[-1]
