"""One ordinary request, not a timer: actual route loop, scripted subscription operations."""
import json
from types import SimpleNamespace

import pytest

from ouroboros import failure_classification, llm_probe, loop_trial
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

    before = save(False)
    after = save(True)
    with task_settings_scope(before):
        assert not loop_trial.enabled()
    with task_settings_scope(after):
        assert loop_trial.enabled()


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
    monkeypatch.setattr(loop_trial, "time", fake.time)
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
    assert "automatic return was enabled" in str(run.uploads[2][0]["messages"])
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


def test_second_refusal_holds_back_the_primary_without_rearming_it(main_call, monkeypatch, clock):
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD], {
        A: [_overload(), _overload(), _says("too early")],
        B: [_step(clock, 400), _step(clock, 401), _BAD], C: [_step(clock, 800), _says("third")]})
    assert run.models == [A, B, A, B, B, C, C] and run.text == "third"
    assert len(run.usage["primary_return_results"]) == 1


def test_delay_passed_during_a_failed_spare_call_requires_another_round(main_call, monkeypatch, clock):
    def crosses_deadline():
        clock[0] = 400
        return _BAD

    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD], {
        A: [_overload(), _step(clock, 402), _says("back")], B: [_step(clock, 10), crosses_deadline], C: [_step(clock, 401)]})
    # Give the returning author actual work, so an ordinary handover nudge is not another send.
    assert run.models == [A, B, B, C, A, A] and run.text == "back"
    returned, = run.usage["primary_return_results"]
    assert returned["status"] == "accepted_response" and "tool-401" in str(run.uploads[4][0]["messages"])


@pytest.mark.parametrize("case", ["off", "server_error", "rate_limit", "started", "work", "manual", "no_delay"])
def test_only_a_clean_typed_primary_overload_arms_a_return(main_call, monkeypatch, clock, case):
    if case == "off":
        monkeypatch.delenv(OPTION)
    step = _step(clock, 400, arguments='{"primary":"return"}' if case == "manual" else '{}')
    failed = _overload(ms=0 if case == "no_delay" else 337000, cause=case if case in ("rate_limit", "server_error") else "overload",
                       generation="started" if case == "started" else "unknown", work=case == "work")
    first = [failed] if case == "no_delay" else [failed, _says("back")]
    run = _scripted_round(main_call, monkeypatch, [SIBLING], {A: first, B: [step, _says("spare")]})
    if case == "no_delay":  # ordinary transient retries before the spare are not a return
        assert run.models[-2:] == [B, B] and set(run.models[:-2]) == {A} and not run.usage.get("primary_return_results")
    elif case == "manual":
        assert run.models == [A, B, A] and not run.usage["primary_return_results"][0].get("reason")
    else:
        assert run.models == [A, B, B] and not run.usage.get("primary_return_results")


def test_auto_never_pins_the_account_that_served_the_failed_request(main_call, monkeypatch, clock):
    from ouroboros import loop_model_call

    offered = []

    def check_letter(ctx, *, role, account):
        offered.append((ctx.round_idx, ctx.active_model))

    monkeypatch.setattr(loop_model_call, "take_letter_send", check_letter)

    def script(tools):
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"fallback": ["account-b"]}))
        return {A: [_overload(), _step(clock, 401), _says("home")], B: [_step(clock, 400), _says("missed")]}

    run = _scripted_round(main_call, monkeypatch, [SIBLING], script, served={A: "account-a"})
    assert run.sent == [(A, None), (B, "account-b"), (A, None), (A, None)]
    assert (2, MODEL) not in offered and (3, MODEL) in offered
    assert run.usage["primary_return_results"][0]["actual_binding"] == (MODEL, False, "")


def test_auto_spare_cannot_take_a_letter_pinned_to_the_spent_primary(main_call, monkeypatch, clock):
    from ouroboros import loop_model_call

    offered = []

    def take(ctx, **kwargs):
        if ctx.round_idx == 2:
            letter = SimpleNamespace(route={"credential_profile_id": "account-a"}, live_entry={})
            offered.append(letter)
            assert not loop_trial.holds_letter(ctx, SimpleNamespace(route={"credential_profile_id": "account-b"}, live_entry={}))
            return letter

    monkeypatch.setattr(loop_model_call, "take_letter_send", take)
    run = _scripted_round(main_call, monkeypatch, [MODEL], {
        A: [_overload(), _step(clock, 400), _LOST, _says("continued")]}, accounts=("",), served={A: "account-b"})
    assert run.sent == [(A, "account-a"), (A, None)] * 2 and run.text == "continued"
    assert len(offered) == 1


def _cut():
    row = _reply(ROUTE, {"role": "assistant", "content": ""})
    row.update(outcome="incomplete", problem={"code": "incomplete", "context": {"reason": "max_output_tokens"}})
    return row, "response_received"

def test_forced_closing_does_not_retry_nonlimit_claudexor_text(main_call, monkeypatch):
    from ouroboros import loop_llm_call

    monkeypatch.setenv(OPTION, 'false')
    ctx, gateway, *_ = main_call
    partial, state = _cut()
    partial['problem']['context'] = {}
    partial['message']['content'] = 'partial closing text'
    gateway.results = [partial, _says('unwanted repair')[0]]
    gateway.dispatch = [state, 'response_received']
    monkeypatch.setattr(loop_llm_call, '_sleep_within_deadline', lambda *_: True)
    facts = {}
    msg, _ = loop_llm_call.call_llm_with_retry(
        ctx.llm, ctx.messages, MODEL, ctx.tool_schemas, ctx.active_effort, ctx.max_retries,
        ctx.drive_logs, ctx.task_id, ctx.round_idx, ctx.event_queue, ctx.accumulated_usage,
        ctx.task_type, response_meta_out=facts, transport_reserve_sec=0.0, initial_messages=ctx.messages)
    assert len(gateway.uploads) == 1
    assert msg['content'] == 'partial closing text' and facts['finish_reason'] == 'incomplete'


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
    assert "partial reply was not accepted" in sent and "No tools were started" in sent
    assert "cut-call" not in sent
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


def test_trial_claim_is_durable_before_the_engine_receives_it(main_call, monkeypatch, clock):
    from ouroboros import working_checkpoint

    frozen = []

    def trial():
        saved = working_checkpoint.read_working(main_call[0].drive_root, "task-one", 1)[1]
        frozen.append(saved)
        return _step(clock, 401)()

    run = _scripted_round(main_call, monkeypatch, [SIBLING], {
        A: [_overload(), trial, _says("home")], B: [_step(clock, 400), _says("missed")]})
    assert run.models == [A, B, A, A] and "_overload_claim" not in run.usage
    assert frozen[0]["route"]["active_model"] == SIBLING
    ctx, gateway, owner, events, *_ = main_call
    tools = _sibling_main(monkeypatch, ctx, owner, [SIBLING])
    frozen[0]["_working_handoff"] = {"source_task_id": "task-one", "from_attempt": 1, "boundary": "ready", "cause": "worker_crash"}
    tools._ctx.task_attempt = 2
    monkeypatch.setattr("ouroboros.loop._load_working_recovery", lambda *_: frozen[0])
    from ouroboros.agent_task_pipeline import _durable_terminal_status
    from ouroboros.outcomes import derive_loop_outcome

    frozen[0]["messages"].insert(-1, {"role": "assistant", "content": "Saved progress: still working"})
    text, restored, _, trace = _run_sibling_loop(ctx, tools, events)
    status = derive_loop_outcome(text, restored, trace)["outcome_axes"]["execution"]["status"]
    assert _durable_terminal_status(None, {}, status, existing={}, usage=restored) == "failed"
    assert restored["terminal_provider_cause"] == "provider_outcome_unknown"
    assert len(gateway.uploads) == 4 and trace["forced_finalization"]["source"] == "provider_outcome_unknown_no_resend"


@pytest.mark.parametrize('trial', ['lost', 'quota', 'incomplete', 'refused'])
def test_spare_continues_after_one_unsuccessful_return(main_call, monkeypatch, clock, trial):
    row, state = _cut()
    row['problem']['context'] = {}
    row['message'].update(content='unfinished', tool_calls=_step(clock, 5, arguments='{"primary":"return"}')()[0]['message']['tool_calls'])
    failed = {'lost': _LOST, 'quota': _QUOTA, 'incomplete': (row, state), 'refused': _BAD}[trial]
    run = _scripted_round(main_call, monkeypatch, [SIBLING], {
        A: [_overload(), failed, _says('unexpected')], B: [_step(clock, 400), _says('continued')]})
    assert run.models == ([A, B, B] if trial == 'quota' else [A, B, A, B]), (run.models, run.notes)
    assert run.text == 'continued' and not run.waits and not run.cards
    assert len(run.uploads) == 4
    assert run.usage['primary_return_results'][0]['status'] == 'no_accepted_response'
    assert [r['to_binding'][0] for r in run.usage['accepted_routes']] == [SIBLING]
    messages = run.uploads[-1][0]['messages']
    assert 'unfinished' not in str([m for m in messages if m['role'] == 'assistant'])
    if trial == 'lost':
        previous = run.usage['transport_recovery']['previous_attempt']
        assert previous['physical_attempt_id'] == run.usage['llm_call_refs'][2]['physical_attempt_id']
        assert previous['physical_attempt_id'] in str(messages) and 'unreported cost remain unknown' in str(messages)
        assert run.usage['llm_call_refs'][-1]['physical_attempt_id'] != previous['physical_attempt_id']
        assert 'tool-400' in str(messages)


def test_lost_trial_does_not_authorize_an_incomplete_spare_tool(main_call, monkeypatch, clock):
    row, state = _cut()
    row["problem"]["context"] = {}
    row["message"] = _step(clock, 5, arguments='{"primary":"return"}')()[0]["message"]
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD], {
        A: [_overload(), _LOST, _says("unexpected")],
        B: [_step(clock, 400), (row, state), _says("continued")], C: [_says("alternative")]})
    assert run.models[:4] == [A, B, A, B] and A not in run.models[4:]
    assert run.text in {"continued", "alternative"}
    assert "tool-5" not in str(run.uploads[-1][0]["messages"])


@pytest.mark.parametrize('ordinary,finish,later,expected', [
    (True, 'length', '', 'visible progress'), (True, 'tool_calls', 'length', 'visible progress'),
    (True, 'tool_calls', '', 'complete answer'), (False, 'length', '', 'complete answer'),
])
def test_salvage_distinguishes_ordinary_cuts_from_forced_closing(tmp_path, ordinary, finish, later, expected):
    from ouroboros.llm_observability import record_main_response
    from ouroboros.observability import latest_llm_response_text

    msg = {'role': 'assistant', 'content': 'visible progress', 'tool_calls': [
        {'id': 'end', 'type': 'function', 'function': {'name': 'finish_task',
         'arguments': json.dumps({'action': 'finish', 'answer': 'complete answer'})}}]}
    record_main_response(tmp_path, task_id='task-one', llm_call_id='llm_case', msg=msg,
        usage={'response_finish_reason': finish}, accumulated_usage={}, call_ids={'round': 1},
        model=MODEL, display_model=MODEL, provider='claudexor', use_local=False, request_ref={},
        physical=None, host_route={}, model_account_override=None, ordinary_round=ordinary, later_output_limit=later)
    assert latest_llm_response_text(tmp_path, 'task-one') == expected


@pytest.mark.parametrize('limited', [True, False])
def test_rejected_spare_answer_is_not_salvage(main_call, monkeypatch, clock, limited):
    from ouroboros.observability import latest_llm_response_text

    row, state = _cut()
    if not limited:
        row['problem']['context'] = {}
    row['message']['tool_calls'] = [{'id': 'fragment', 'type': 'function', 'function': {
        'name': 'finish_task', 'arguments': json.dumps({'action': 'finish', 'answer': 'rejected spare answer'})}}]
    snapshots = []

    def after_cut():
        # A limit cut spends the round. Inspect salvage before the next answer could hide it.
        snapshots.append(latest_llm_response_text(main_call[0].drive_root, 'task-one'))
        return _says('continued')

    run = _scripted_round(main_call, monkeypatch, [SIBLING], {
        A: [_overload(), _LOST], B: [_step(clock, 400), (row, state), after_cut if limited else _BAD]},
        on_wait=lambda _: pytest.fail('must not redial the primary'))
    assert run.models[:4] == [A, B, A, B]
    if limited:
        assert run.text == 'continued' and len(snapshots) == 1
        assert 'NOT STARTED' in str(run.uploads[-1][0]['messages'])
    else:
        snapshots.append(latest_llm_response_text(main_call[0].drive_root, 'task-one'))
    assert 'rejected spare answer' not in snapshots[0]
    assert 'rejected spare answer' not in run.text


@pytest.mark.parametrize('third', [False, True])
def test_lost_trial_then_final_spare_refusal_cannot_spin(main_call, monkeypatch, clock, third):
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD] if third else [SIBLING], {
        A: [_overload(), _LOST, _says('unexpected')], B: [_step(clock, 400), _BAD], C: [_says('alternative')]},
        on_wait=lambda _: pytest.fail('must not wait to re-send the lost trial'))
    assert run.models[:4] == [A, B, A, B]
    if third:
        assert run.models[4:] and set(run.models[4:]) == {C} and run.text == 'alternative'
    else:
        assert len(run.models) == 4 and run.source == 'provider_outcome_unknown_no_resend'


def test_spent_primary_and_refused_spare_key_leave_no_route():
    from ouroboros import loop, loop_routes, route_health
    from ouroboros.llm import LLMClient
    from ouroboros.llm_routing import resolve_target
    from ouroboros.openrouter_cost import binding_for_target

    model = 'openrouter::vendor/spare'
    stamp = route_health._payer('s', binding_for_target(resolve_target(model, api_key_override='fixture')))
    loss = dict(round_id='work:round:2', physical_attempt_id='p', failure_code='provider_outcome_unknown', model=MODEL)
    refusal = dict(round_id='work:round:2', physical_attempt_id='s', model=model, failure_code='quota_exhausted',
                   status_code=403, refused_key=stamp, ts='2026-10-01')
    usage = dict(execution_id='work', llm_call_refs=[loss, refusal], _pending_transport_outcome=loss,
                 _overload_return=dict(primary=(MODEL, False, ''), spent=2, lost='p'))
    tools = SimpleNamespace(_ctx=SimpleNamespace())
    ctx = SimpleNamespace(tools=tools, round_idx=2, llm=LLMClient(api_key='fixture'), accumulated_usage=usage)
    assert loop._skip_acting_round_call(SimpleNamespace(wait_cause='provider_outcome_unknown'), ctx, tools,
                                        active_model=model, active_use_local=False, passive_move=False)
    assert loop_trial.exhausted_loss(ctx, model, [(MODEL, 'main', False, True)], None)
    loop_routes.note_owner_choice(usage, model, False, ts='2026-10-03')
    assert not loop_trial.exhausted_loss(ctx, model, [], None)


def test_spare_can_wait_out_its_own_overload_after_a_lost_trial(main_call, monkeypatch, clock):
    from ouroboros import loop_transport

    monkeypatch.setattr(loop_transport, "time", failure_classification.time)

    def wait(n):
        assert n < 3, "a permanent hold cannot turn into an endless wait"
        clock[0] += 400

    run = _scripted_round(main_call, monkeypatch, [SIBLING], {
        A: [_overload(), _LOST, _says("unexpected")],
        B: [_step(clock, 400), _overload(), _says("recovered")]}, on_wait=wait)
    assert run.models == [A, B, A, B, B] and run.text == "recovered" and run.waits
    assert run.usage["llm_call_refs"][2]["physical_attempt_id"] in str(run.uploads[-1][0]["messages"])


def test_rejoinable_trial_does_not_buy_a_new_generation(main_call, monkeypatch, clock):
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    # End the same-operation read here instead of waiting indefinitely for this fake engine.
    def unreadable(*args, **kwargs):
        raise ClaudexorUnavailable('http_404', 'operation not found', status_code=404)

    def interrupted():
        monkeypatch.setattr('ouroboros.loop_transport.managed_transport_continuation', lambda _: False)
        monkeypatch.setattr(main_call[1], 'get_model_operation', unreadable)
        main_call[1].pending = True
        return _says('in flight')

    run = _scripted_round(main_call, monkeypatch, [SIBLING], {
        A: [_overload(), interrupted], B: [_step(clock, 400), _says('unexpected')]},
        on_wait=lambda _: pytest.fail('operation is still readable'))
    assert run.models == [A, B, A] and run.source == 'provider_outcome_unknown_no_resend'
    assert run.usage['_pending_transport_outcome']['same_operation_recoverable']


@pytest.mark.parametrize('during', [False, True])
def test_pin_change_cancels_the_return(main_call, monkeypatch, clock, during):
    from ouroboros import working_checkpoint

    def change():
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({'main': 'new-pin', 'fallback': ['account-b']}))

    def spare():
        if not during:
            change()
        return _step(clock, 400)()

    save = working_checkpoint.save_model_call

    def save_and_change(**kwargs):
        save(**kwargs)
        if kwargs.get('acting_view'):
            change()

    monkeypatch.setattr(working_checkpoint, 'save_model_call', save_and_change)
    run = _scripted_round(main_call, monkeypatch, [SIBLING], {
        A: [_overload(), _says('unexpected')], B: [spare, _says('stayed')]})
    assert run.sent == [(A, 'account-a'), (B, 'account-b'), (B, 'account-b')]
    assert run.text == 'stayed'


@pytest.mark.parametrize('during', ['claim', 'refusal', 'alternative'])
def test_durable_model_choice_beats_the_next_dispatch_even_before_mail(main_call, monkeypatch, clock, during):
    from ouroboros import owner_model, working_checkpoint

    def switch():
        monkeypatch.setattr(owner_model, 'read_current', lambda _: {'owner_model': {'action': 'set', 'request_id': 'new'},
            'metadata': {'lead': {'model': THIRD, 'use_local': False, 'source': 'owner'}}})

    def failed():
        if during == 'refusal':
            switch()
        return _overload()

    save = working_checkpoint.save_model_call

    def save_and_choose(**kwargs):
        save(**kwargs)
        if kwargs.get('require_scope') and during == ('claim' if kwargs.get('acting_view') else 'alternative'):
            switch()

    monkeypatch.setattr(working_checkpoint, 'save_model_call', save_and_choose)
    run = _scripted_round(main_call, monkeypatch, [SIBLING], {
        A: [_overload(), failed], B: [_step(clock, 400), _says('unexpected')], C: [_says('selected')]}, served={C: 'account-c'})
    expected = [A, B, C] if during == 'claim' else [A, B, A, C]
    assert run.models[:len(expected)] == expected and run.text == 'selected' and B not in run.models[2:]


def test_ready_spare_round_cannot_become_a_trial_after_restart(main_call, monkeypatch, clock):
    from ouroboros import working_checkpoint

    ctx, gateway, owner, events, *_ = main_call
    frozen = []

    def in_flight():
        frozen.append(working_checkpoint.read_working(ctx.drive_root, 'task-one', 1)[1])
        return _says('original')

    run = _scripted_round(main_call, monkeypatch, [SIBLING], {
        A: [_overload(), _step(clock, 402), _says('home')], B: [_step(clock, 100), in_flight, _step(clock, 401), _says('missed')]})
    assert run.models == [A, B, B] and clock[0] == 100
    saved, = frozen
    assert saved['working']['boundary'] == 'ready' and saved['round_idx'] == 2
    saved['_working_handoff'] = {'source_task_id': 'task-one', 'from_attempt': 1, 'boundary': 'ready', 'cause': 'worker_crash'}
    tools = _sibling_main(monkeypatch, ctx, owner, [SIBLING])
    tools._ctx.task_attempt = 2
    monkeypatch.setattr('ouroboros.loop._load_working_recovery', lambda *_: saved)
    monkeypatch.setenv(OPTION, 'false')  # a new worker's setting is for new work only
    clock[0] = 400
    text, usage, _, _ = _run_sibling_loop(ctx, tools, events)
    assert [payload['model'] for payload, _ in gateway.uploads[3:]] == [B, A, A]
    assert text == 'home' and 'tool-401' in str(gateway.uploads[4][0]['messages'])
    returned, = usage['primary_return_results']
    assert returned['status'] == 'accepted_response' and returned['retry_after_until_ts'] == 1800000337
