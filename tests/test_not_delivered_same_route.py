"""The engine's not-delivered receipt repeats on its own route before configured routes are tried.

The receipt proves the complete request never reached the provider and generation never started ($0, released
custody). It takes the ordinary same-request bound that already repeats an overloaded route (``max_retries``
attempts, pauses 4 s then 8 s) before the configured-route walk and the free wait; never a cooldown, never a
second burst on ordinary episode redials. A freshly granted primary continuation after a lost answer is tested
with the native operation and ledger below. Typed Claudexor daemon-hop prepare failures share this bound, then wait
on their model instead of walking (``test_claudexor_engine_wait_first``).
Direct-API connects, undated pool refusals, local slot refusals and held paid repeats keep one attempt.
"""

from __future__ import annotations

import json
import time

import httpx
import pytest

import ouroboros.loop as loop_mod
import ouroboros.loop_transport as loop_transport
from ouroboros import usage_accounting as ua
from ouroboros.llm_claudexor import ClaudexorModelNotDispatched
from ouroboros.model_concurrency import ModelSlotTimeout
from ouroboros.loop import run_llm_loop
from ouroboros.loop_llm_call import (RETRY_WALL_EXHAUSTED_KEY, RESTORED_UNKNOWN_ROUND_KEY, TRANSPORT_WAIT_REDIAL_KEY,
                                     call_llm_with_retry, classify_llm_exception)
from ouroboros.tools.registry import ToolRegistry
from tests.test_loop_transport_wait import _counting_chain, _loop_kwargs, _read_network_wait_events, _typed_transport_exc
from tests._native_model_testing import (MODEL, ROUTE, _bounded_creates, _pool_quota, _reply, live_wait as live_wait,
                                         main_call as main_call, result, setup as setup)
from tests._usage_store_testing import ledger_rows


def _receipt(code: str = "transport_not_delivered", basis: str = "incomplete_upload", *,
             operation_id: str = "op-nd", provider: str = "claudexor") -> ClaudexorModelNotDispatched:
    """The engine's terminal not-started receipt as the transport raises it, with its released capture."""
    context = ({"stage": "fetch", "errorCode": "EPIPE", "generationStarted": False,
                "requestDelivery": {"state": "not_delivered", "basis": basis, "bodyBytes": 4_910_776,
                                    "handedOffBytes": 397_312, "responseReceived": False}}
               if code == "transport_not_delivered" else {})
    error = ClaudexorModelNotDispatched({"code": code, "message": "Controlled engine receipt.", "retryable": True,
                                         "context": context}, model_role="main", operation_id=operation_id)
    error.physical_attempt_capture = ua.PhysicalAttemptCapture(
        attempt_id="pa-nd", model="claudexor::codex=gpt-6-astra", provider=provider, state="released",
        candidate_measurement_kind="opaque")
    return error


def _prepare_failure(code="daemon_unreachable"):
    return _receipt(code=code, operation_id="")


def _untyped_daemon_failure():
    error = _typed_transport_exc(provider="claudexor")
    error.code, error.operation_id = "daemon_unreachable", ""
    return error


class _ScriptedLLM:
    """Fails ``fail_times`` sends with ``failure()``, then answers."""

    def __init__(self, fail_times: int, failure=_receipt):
        self.fail_times, self.failure, self.calls = fail_times, failure, 0

    def default_model(self):
        return "test-model"

    def chat(self, **_kwargs):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise self.failure()
        return {"role": "assistant", "content": "done"}, {"prompt_tokens": 1, "completion_tokens": 1}


@pytest.fixture
def slept(monkeypatch):
    """The same-request backoff's sleeps (``loop_llm_call`` sleeps through the shared ``time`` module)."""
    sleeps: list = []
    monkeypatch.setattr(time, "sleep", lambda sec: sleeps.append(sec))
    return sleeps


def _call(llm, tmp_path, usage, *, round_idx: int = 1):
    return call_llm_with_retry(llm, [{"role": "user", "content": "hi"}], "test-model", None, "low", 3,
                               tmp_path, "t-nd", round_idx, None, usage)


def test_receipt_classifies_as_the_released_transport_kind():
    classified = classify_llm_exception(_receipt())
    assert (classified.kind, classified.retry_same_request, classified.provider_code) == (
        "transport_unavailable", True, "transport_not_delivered")


def _jittered_ok(values, bases):
    return len(values) == len(bases) and all(0.75 * b <= v <= 1.25 * b for v, b in zip(values, bases))


@pytest.mark.parametrize("basis", ["incomplete_upload", "connect_failure"])
def test_not_delivered_repeats_on_its_route_within_the_overload_bound(tmp_path, slept, basis):
    llm = _ScriptedLLM(fail_times=99, failure=lambda: _receipt(basis=basis))
    usage: dict = {}
    msg, _cost = _call(llm, tmp_path, usage)
    assert msg is None
    assert llm.calls == 3 and _jittered_ok(slept, (4.0, 8.0))  # one attempt and two repeats, as overload is repeated
    assert usage["_last_llm_error_kind"] == "transport_unavailable"
    assert usage[RETRY_WALL_EXHAUSTED_KEY] is True  # now true: the route's own bound was spent
    rows = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    errors = [row for row in rows if row.get("type") == "llm_api_error"]
    assert [row["attempt"] for row in errors] == [1, 2, 3]
    assert all(row["retry_same_request"] and row["attempt_custody_state"] == "released" for row in errors)


@pytest.mark.parametrize("code", ["daemon_unreachable", "daemon_not_answering", "daemon_descriptor_changed"])
def test_typed_daemon_prepare_failure_repeats_within_same_route_bound(tmp_path, slept, code):
    llm = _ScriptedLLM(fail_times=99, failure=lambda: _prepare_failure(code))
    usage = {}
    _call(llm, tmp_path, usage)
    assert llm.calls == 3 and _jittered_ok(slept, (4.0, 8.0))
    assert usage["_last_llm_failure"]["operation_id"] == ""
    assert usage[RETRY_WALL_EXHAUSTED_KEY] is True


@pytest.mark.parametrize("failure", [
    lambda: _receipt("daemon_unreachable"),  # an accepted operation is not prepare
    lambda: _prepare_failure("arbitrary_daemon_error"),
    _untyped_daemon_failure,  # code, provider and empty operation alone are insufficient
])
def test_daemon_burst_requires_every_typed_fact(tmp_path, slept, failure):
    llm = _ScriptedLLM(fail_times=99, failure=failure)
    usage = {}
    _call(llm, tmp_path, usage)
    assert usage["_last_llm_error_kind"] == "transport_unavailable"
    assert llm.calls == 1 and slept == []


def test_local_slot_timeout_keeps_one_attempt(tmp_path, slept):
    def failure():
        error = ModelSlotTimeout("Capacity wait expired")
        error.physical_attempt_capture = _receipt().physical_attempt_capture
        return error

    llm = _ScriptedLLM(fail_times=99, failure=failure)
    usage = {}
    _call(llm, tmp_path, usage)
    assert usage["_last_llm_error_kind"] == "transport_unavailable"
    assert usage["_last_llm_failure"]["provider_code"] == "model_capacity_unavailable"
    assert llm.calls == 1 and slept == []


def test_a_repeat_that_answers_ends_the_burst(tmp_path, slept):
    llm = _ScriptedLLM(fail_times=1)
    msg, _cost = _call(llm, tmp_path, {})
    assert msg == {"role": "assistant", "content": "done"}
    assert llm.calls == 2 and _jittered_ok(slept, (4.0,))


def test_the_transient_knob_does_not_widen_the_burst(tmp_path, slept, monkeypatch):
    monkeypatch.setenv("OUROBOROS_TRANSIENT_RETRY_MAX", "12")
    llm = _ScriptedLLM(fail_times=99)
    _call(llm, tmp_path, {})
    assert llm.calls == 3 and _jittered_ok(slept, (4.0, 8.0))


@pytest.mark.parametrize(("failure", "held"), [
    pytest.param(_receipt, "episode_redial", id='_receipt-episode_redial'),
    pytest.param(_prepare_failure, "paid_repeat_record", id='_prepare_failure-paid_repeat_record'),
])
def test_an_open_wait_or_a_held_repeat_keeps_one_attempt(tmp_path, slept, held, failure):
    usage: dict = {"execution_id": "ex"}
    if held == "episode_redial":
        usage[TRANSPORT_WAIT_REDIAL_KEY] = True
    else:
        usage[RESTORED_UNKNOWN_ROUND_KEY] = {"round_id": "ex:round:1"}
    llm = _ScriptedLLM(fail_times=99, failure=failure)
    _call(llm, tmp_path, usage)
    assert llm.calls == 1 and slept == []
    assert RETRY_WALL_EXHAUSTED_KEY not in usage


@pytest.mark.parametrize("failure", [
    lambda: _receipt(code="credential_pool_exhausted"),  # an undated engine verdict: configured routes first
    _typed_transport_exc,  # a host connect failure: configured routes first (#1409 case 4)
])
def test_other_released_failures_keep_one_attempt(tmp_path, slept, failure):
    llm = _ScriptedLLM(fail_times=99, failure=failure)
    usage: dict = {}
    _call(llm, tmp_path, usage)
    assert usage["_last_llm_error_kind"] == "transport_unavailable"
    assert llm.calls == 1 and slept == []


@pytest.fixture
def loop_env(monkeypatch, slept):
    episode_sleeps: list = []
    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep",
                        lambda sec, _wake: (episode_sleeps.append(sec), False)[1])
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.delenv("USE_LOCAL_FALLBACK", raising=False)
    # No configured route unless a test sets one: bare pytest keeps an inherited owner value (conftest), and a spent
    # live-engine burst would then walk a real chain instead of entering the episode these tests measure.
    monkeypatch.delenv("OUROBOROS_MODEL_FALLBACKS", raising=False)
    yield episode_sleeps


@pytest.mark.parametrize("failure", [_receipt, _prepare_failure])
def test_a_recovered_repeat_never_dials_the_configured_route(tmp_path, monkeypatch, loop_env, slept, failure):
    chain, chain_calls = _counting_chain(answer_on=1)
    monkeypatch.setattr(loop_mod, "_run_cross_model_fallback_chain", chain)
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "other/model")
    llm = _ScriptedLLM(fail_times=2, failure=failure)
    result, _usage, _trace = run_llm_loop(
        **_loop_kwargs(tmp_path, ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path), [], llm=llm))
    assert result == "done"
    assert llm.calls == 3 and _jittered_ok(loop_env, (4.0, 8.0)) and slept == []  # the repeats' waits wake for owner words
    assert chain_calls["n"] == 0  # without the repeat the first receipt went straight to the paid route
    assert _read_network_wait_events(tmp_path) == []


@pytest.mark.parametrize("failure", [_receipt])
def test_a_spent_burst_walks_the_configured_route(tmp_path, monkeypatch, loop_env, slept, failure):
    # No cooldown follows: `transport_unavailable` stays outside `_COOLDOWN_ERROR_KINDS` (test_loop_transport_wait).
    # The engine's receipt proves it alive. A spent daemon prepare burst (`_prepare_failure`) walked here too until
    # the owner's wait-first (13.11): it now waits on its model (test_claudexor_engine_wait_first).
    chain, chain_calls = _counting_chain(answer_on=1)
    monkeypatch.setattr(loop_mod, "_run_cross_model_fallback_chain", chain)
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "other/model")
    llm = _ScriptedLLM(fail_times=99, failure=failure)
    result, _usage, _trace = run_llm_loop(
        **_loop_kwargs(tmp_path, ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path), [], llm=llm))
    assert result == "fallback-ok"
    assert llm.calls == 3 and chain_calls["n"] == 1


@pytest.mark.parametrize("ending, selected", [
    ("answered", MODEL),
    pytest.param("answered", MODEL.replace("::", "@default::", 1), id="owned-default-spelling"),
    *((ending, MODEL) for ending in ("exhausted", "missing_proof", "unknown_upload", "mixed_operations",
                                    "generation_conflict", "delivery_state_conflict", "response_conflict",
                                    "different_model", "conflicting_accounts")),
])
def test_lost_answer_continuation_repeats_only_proven_non_delivery_on_the_primary(setup, monkeypatch, loop_env, ending, selected):
    """The real round gate, engine adapter and ledger run; only provider I/O and the spare's answer are synthetic."""
    root, gateway, llm = setup
    logs = root / "logs"

    def refusal(code, outcome="failed", **context):
        value = result(outcome=outcome, problem={"code": code, "message": "EPIPE after upload started",
                                                "context": context, "retryable": code == "transport_not_delivered"})
        return {**value, "message": None, "usage": None, "cost": None}

    old = refusal("transport_unknown", "unknown")
    legacy = refusal("transport_not_delivered", proof="connection_not_written")
    delivery = {"state": "not_delivered", "responseReceived": False, "basis": "incomplete_upload",
                "bodyBytes": 4_910_776, "handedOffBytes": 397_312}
    unsent = refusal("transport_not_delivered", generationStarted=False, requestDelivery=delivery)
    reply = _reply(ROUTE, {"role": "assistant", "content": "primary answered"})
    cases = {
        "answered": ([legacy, unsent, reply], ["not_started", "not_started", "response_received"], ["released", "released", "settled"]),
        "exhausted": ([unsent] * 3, ["not_started"] * 3, ["released"] * 3),
        "missing_proof": ([unsent], ["not_started"], ["released"]),
        "unknown_upload": ([old], ["unknown"], ["unresolved"]),
        "mixed_operations": ([refusal("auth_changed"), unsent], ["not_started"] * 2, ["released"] * 2),
    }
    replies, dispatch, states = cases.get(ending, ([unsent], ["not_started"], ["released"]))
    gateway.results, gateway.dispatch = [old, *replies], ["unknown", *dispatch]
    _bounded_creates(monkeypatch, gateway, len(gateway.results))
    original_detail = gateway.detail

    def detail(index):
        row = original_detail(index)
        if ending == "missing_proof" and index == 1:
            row["response"] = {"state": "absent"}  # the label alone never proves this missing terminal result
        if index == 1 and ending == "delivery_state_conflict":
            row["problem"] = {**unsent["problem"], "context": {"requestDelivery": {**delivery, "state": "unknown"}}}
        if index == 1 and ending == "conflicting_accounts":
            row["dispatch"]["route"] = {**ROUTE, "credentialProfileId": "account-b"}
        if row["dispatch"]["state"] == "not_started" and gateway.results[index]["problem"]["code"] != "auth_changed":
            row["dispatch"]["startedAt"] = "2026-09-30T00:00:00Z"  # upload's clock is not proof generation ran
        return row

    if ending == "generation_conflict":
        unsent["problem"]["context"]["generationStarted"] = True
    elif ending == "response_conflict":
        delivery["responseReceived"] = True
    elif ending == "different_model":
        unsent["route"]["model"] = "different-model"
    monkeypatch.setattr(gateway, "detail", detail)
    observed = []

    def recovered(*args, **kwargs):
        observed.append(len(gateway.creates))
        return {"kind": "upstream_http", "status_code": 200}

    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", recovered)
    chain, chain_calls = _counting_chain(answer_on=1)
    monkeypatch.setattr(loop_mod, "_run_cross_model_fallback_chain", chain)
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "other/model")
    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "1")
    tools = ToolRegistry(repo_dir=root, drive_root=root)
    tools._ctx.task_model_override = selected
    kwargs = _loop_kwargs(logs, tools, [], llm=llm) | {"drive_root": root, "task_id": "task-one"}
    text, usage, _trace = run_llm_loop(**kwargs)

    answered = ending == "answered"
    assert (text, chain_calls["n"]) == (("primary answered", 0) if answered else ("fallback-ok", 1))
    assert observed == [1] and len(gateway.creates) == len(set(gateway.creates)) == len(states) + 1
    rows = [r for r in ledger_rows(root) if r["provider"] == "claudexor"]
    assert [r["state"] for r in rows] == ["unresolved", *states]
    assert {r["model"] for r in rows} == {MODEL}  # accounting uses the canonical owned-engine spelling
    assert len({r["attempt_id"] for r in rows}) == len(rows)
    assert "Transport recovery" not in json.dumps(gateway.uploads[0][0]["messages"])
    for payload, _key in gateway.uploads[1:]:
        notices = [str(m.get("content")) for m in payload["messages"] if "Transport recovery" in str(m.get("content"))]
        assert len(notices) == 1 and rows[0]["attempt_id"] in notices[0]
    assert usage["transport_recovery"]["old_outcome"] == "unknown"
    assert len([r for r in _read_network_wait_events(logs) if r["phase"] == "entered"]) == 1
    assert loop_env[0] == 4.0  # original episode backoff, followed by the ordinary inline waits only for proved releases
    assert _jittered_ok(loop_env[1:], (4.0, 8.0) if ending in {"answered", "exhausted"} else ())


@pytest.mark.parametrize("timing, before, after", [
    pytest.param("unchanged", "account-a", "account-a", id="pin-unchanged"),
    pytest.param("unchanged", "", "", id="auto-unchanged"),
    pytest.param("backoff", "account-a", "account-b", id="pin-moves-during-backoff"),
    pytest.param("backoff", "account-a", "", id="pin-clears-during-backoff"),
    pytest.param("backoff", "", "account-b", id="auto-pinned-during-backoff"),
    pytest.param("after_check", "account-a", "account-b", id="pin-moves-after-check"),
    pytest.param("after_check", "", "account-b", id="auto-pinned-after-check"),
    pytest.param("first_granted", "account-a", "account-b", id="pin-moves-before-first-granted-upload"),
    pytest.param("first_granted", "", "account-b", id="auto-pinned-before-first-granted-upload"),
])
def test_granted_repeat_binds_the_same_account_choice_through_settings_edits(setup, monkeypatch, loop_env, timing, before, after):
    """Drive saved Settings, the real recovery probe and the upload wire; a new pin may be used only after handover."""
    from datetime import datetime, timezone
    from ouroboros import config, llm_claudexor, loop_llm_call
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY
    from ouroboros.utils import atomic_write_json
    from tests._native_model_testing import ROUTE_B

    root, gateway, llm = setup
    settings = root / "settings.json"
    monkeypatch.setattr(config, "SETTINGS_PATH", settings)

    def save(pin):
        atomic_write_json(settings, {"OUROBOROS_MODEL": MODEL, "USE_LOCAL_MAIN": False,
                                    MODEL_ACCOUNTS_KEY: {"main": pin}, "OUROBOROS_MODEL_FALLBACKS": "other/model"})

    save(before)
    actual = after if timing == "backoff" else before
    route = ROUTE_B if actual == "account-b" else ROUTE
    old = result(outcome="unknown", problem={"code": "transport_unknown", "message": "Lost provider outcome."})
    released = result(outcome="failed", problem={"code": "transport_not_delivered", "message": "Upload was not delivered.",
                                                 "context": {"generationStarted": False}})
    first_granted = timing == "first_granted"
    failures = (old,) if first_granted else (old, released)
    gateway.results = [{**row, "message": None, "usage": None, "cost": None} for row in failures]
    gateway.results.append(_reply(route, {"role": "assistant", "content": "primary answered"}))
    gateway.dispatch = ["unknown"] + ([] if first_granted else ["not_started"]) + ["response_received"]
    _bounded_creates(monkeypatch, gateway, len(gateway.results))

    # Keep the real probe's comparison against the lost operation's profile. If it still owns the loop after the
    # move it must not falsely report the new profile as recovered. Bound the test if that leaves it waiting.
    probe_accounts = []

    def catalog(source, account, **_kwargs):
        assert account == "account-a" and len(gateway.creates) == 1
        probe_accounts.append(account)
        return {**ROUTE, "observedAt": datetime.now(timezone.utc).isoformat(), "provenance": "provider_http",
                "models": [{"id": ROUTE["model"]}]}

    monkeypatch.setattr(llm_claudexor, "model_catalog", catalog)

    def wait(sec, wake):
        loop_env.append(sec)
        assert len(loop_env) <= 2, "the old outage kept waiting after Settings moved"
        if timing == "backoff" and len(gateway.creates) == 2:
            save(after)
        return wake()

    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", wait)
    prepare = loop_llm_call._prepare_main_messages
    moved_before_first = []

    def prepare_then_save(*args, **kwargs):
        if first_granted and probe_accounts and len(gateway.uploads) == 1 and not moved_before_first:
            save(after)  # probe already returned; the new request has not reached the upload boundary
            moved_before_first.append(after)
        if timing == "after_check" and kwargs.get("fresh_attempt") and len(gateway.creates) == 2:
            save(after)  # later than the binding check, earlier than target/account resolution and upload
        return prepare(*args, **kwargs)

    monkeypatch.setattr(loop_llm_call, "_prepare_main_messages", prepare_then_save)
    chain, chain_calls = _counting_chain(answer_on=1)
    monkeypatch.setattr(loop_mod, "_run_cross_model_fallback_chain", chain)
    tools = ToolRegistry(repo_dir=root, drive_root=root)  # follow Main; no task pin that can hide the Settings change
    logs = root / "logs"
    kwargs = _loop_kwargs(logs, tools, [], llm=llm) | {"drive_root": root, "task_id": "task-one"}
    text, usage, _trace = run_llm_loop(**kwargs)

    assert (text, chain_calls["n"]) == ("primary answered", 0)
    assert len(gateway.creates) == len(set(gateway.creates)) == len(gateway.results)
    accounts = [payload["account"] for payload, _ in gateway.uploads]
    pins = (before, before) if first_granted else (before, before, actual)
    assert [(a["mode"], a.get("profileId", "")) for a in accounts] == [
        ("pin" if pin else "auto", pin) for pin in pins]
    assert moved_before_first == ([after] if first_granted else [])
    assert json.loads(settings.read_text())[MODEL_ACCOUNTS_KEY]["main"] == after
    rows = [r for r in ledger_rows(root) if r["provider"] == "claudexor"]
    assert [r["state"] for r in rows] == ["unresolved"] + ([] if first_granted else ["released"]) + ["settled"]
    assert usage["transport_recovery"]["old_outcome"] == "unknown"
    assert [r["detail"] for r in _read_network_wait_events(logs) if r["phase"] == "ended"] == (
        ["continuation_route_moved"] if timing == "backoff" else [])


@pytest.mark.parametrize("timing", ["before_send", "backoff"])
def test_granted_continuation_wakes_route_moved_when_main_moves_to_another_source_with_pin(
        setup, monkeypatch, loop_env, timing):
    """After a recovery probe succeeds on Codex, moving Main to Claude Code + a Claude pin must wake with
    ROUTE_MOVED_WAKE (never raise ConnectionUnavailable) and never dial Codex with Claude's pin."""
    from datetime import datetime, timezone
    from ouroboros import config, llm_claudexor
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY
    from ouroboros.utils import atomic_write_json

    CLAUDE_MODEL = "claudexor::claude=claude-opus-5-6"
    CLAUDE_ROUTE = {"source": "claude", "model": "claude-opus-5-6", "credentialProfileId": "claude-acct"}
    root, gateway, llm = setup
    settings = root / "settings.json"
    monkeypatch.setattr(config, "SETTINGS_PATH", settings)

    def save(model_id, pin):
        atomic_write_json(settings, {"OUROBOROS_MODEL": model_id, "USE_LOCAL_MAIN": False,
                                    MODEL_ACCOUNTS_KEY: {"main": pin}, "OUROBOROS_MODEL_FALLBACKS": ""})

    save(MODEL, "account-a")
    old = result(outcome="unknown", problem={"code": "transport_unknown", "message": "Lost provider outcome."})
    released = result(outcome="failed", problem={"code": "transport_not_delivered", "message": "Upload was not delivered.",
                                                 "context": {"generationStarted": False}})
    failures = (old,) if timing == "before_send" else (old, released)
    gateway.results = [{**row, "message": None, "usage": None, "cost": None} for row in failures]
    gateway.results.append(_reply(CLAUDE_ROUTE, {"role": "assistant", "content": "claude answered"}))
    gateway.dispatch = ["unknown"] + ([] if timing == "before_send" else ["not_started"]) + ["response_received"]
    _bounded_creates(monkeypatch, gateway, len(gateway.results))

    probed = []

    def catalog(source, account, **_kwargs):
        probed.append((source, account))
        active = CLAUDE_ROUTE if source == "claude" else ROUTE
        return {**active, "observedAt": datetime.now(timezone.utc).isoformat(), "provenance": "provider_http",
                "models": [{"id": active["model"]}]}

    monkeypatch.setattr(llm_claudexor, "model_catalog", catalog)
    orig_continue = loop_mod._continue_unknown_transport
    moved = []

    def continue_then_move(*args, **kwargs):
        granted = orig_continue(*args, **kwargs)
        if timing == "before_send" and granted and not moved:
            save(CLAUDE_MODEL, "claude-acct")
            moved.append(True)
        return granted

    monkeypatch.setattr(loop_mod, "_continue_unknown_transport", continue_then_move)

    def wait(sec, wake):
        loop_env.append(sec)
        assert len(loop_env) <= 3, "old outage kept waiting after Main moved to Claude"
        if timing == "backoff" and len(gateway.creates) == 2:
            save(CLAUDE_MODEL, "claude-acct")
        return wake()

    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", wait)
    monkeypatch.setattr(loop_mod, "_rebind_context_fit_plan", lambda plan, *_args, **_kwargs: (plan, "max"))
    tools = ToolRegistry(repo_dir=root, drive_root=root)
    logs = root / "logs"
    kwargs = _loop_kwargs(logs, tools, [], llm=llm) | {"drive_root": root, "task_id": "task-move"}
    text, usage, _trace = run_llm_loop(**kwargs)

    assert text == "claude answered"
    assert moved == ([True] if timing == "before_send" else [])
    if timing == "before_send":
        assert probed == [("codex", "account-a"), ("claude", "claude-acct")]
    uploads = [(p["source"], p["account"]) for p, _ in gateway.uploads]
    expected_codex = [("codex", {"mode": "pin", "profileId": "account-a"})] * (1 if timing == "before_send" else 2)
    assert uploads == [*expected_codex, ("claude", {"mode": "pin", "profileId": "claude-acct"})]
    assert usage["transport_recovery"]["old_outcome"] == "unknown"


@pytest.mark.parametrize("different", [
    {"model": "claudexor@other::codex=exact-model"},
    {"model": "claudexor::other-source=exact-model"},
    {"model": "claudexor::codex=exact-model (local)"},  # a literal model suffix on a known network route
    {"use_local": True}, {"role": "fallback:0"}, {"credential_profile_id": "account-b"},
])
def test_continuation_cannot_borrow_a_non_delivery_from_another_binding(setup, different):
    from ouroboros.failure_classification import PrimaryContinuationRetry

    _, gateway, client = setup
    failure = result(outcome="failed", problem={"code": "transport_not_delivered", "context": {"generationStarted": False}})
    gateway.results = [dict(failure, message=None, usage=None, cost=None)]
    gateway.dispatch = ["not_started"]
    with pytest.raises(ClaudexorModelNotDispatched) as caught:
        client.chat([{"role": "user", "content": "hi"}], MODEL, model_role="main", model_account_override="account-a")
    error = caught.value
    retry = PrimaryContinuationRetry(None, None, "main", (MODEL, False, "account-a"))
    error.model_role_route = {"role": "main", "model": MODEL.replace("::", "@default::", 1),
                              "use_local": False, "credential_profile_id": "account-a"}
    assert retry.matches(error)
    error.model_role_route.update(different)
    assert not retry.matches(error)


def _overload(route=ROUTE, **delay):
    """This account's typed 503, with no other clean account to take the request."""
    row = result(outcome="failed", route=route, problem={"code": "provider_failed", "message": "Server overloaded", "retryable": True,
        "context": {"httpStatus": 503, "failure": {"cause": "overload", "otherCleanAccountsAvailable": False, **delay}}})
    return {**row, "message": None, "usage": None, "cost": None}


def _account_moves_during_retry_after(setup, monkeypatch, chosen, *replies):
    """Account A loses its answer at t=0 and at t=4 asks for 120 s, so it is held to t=124; at t=79 Settings name ``chosen``.

    ``replies`` answer what is sent after that. ``case.in_wait`` runs in every later wait; ``case.run()`` drives the real
    loop, engine adapter and saved Settings, and returns its text and the accounts asked."""
    from datetime import datetime, timezone
    from types import SimpleNamespace

    from ouroboros import llm_claudexor
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY
    from tests._native_model_testing import ROUTE_B
    from tests._shared import saved_settings
    from tests.test_unknown_fallback_first import _redial_clock

    root, gateway, llm = setup
    case = SimpleNamespace(moved=[], sent_at=[], notes=[], in_wait=lambda: None)
    case.save = lambda pin: saved_settings(monkeypatch, root, OUROBOROS_MODEL_FALLBACKS="", OUROBOROS_MODEL=MODEL,
                                           USE_LOCAL_MAIN=False, **{MODEL_ACCOUNTS_KEY: {"main": pin}})
    case.save("account-a")
    old = result(outcome="unknown", problem={"code": "transport_unknown", "message": "Lost provider outcome."})
    gateway.results = [{**old, "message": None, "usage": None, "cost": None}, _overload(retryAfterMs=120_000), *replies]
    gateway.dispatch = ["unknown"] + ["response_received"] * (1 + len(replies))
    _bounded_creates(monkeypatch, gateway, len(gateway.results))

    def catalog(source, account, **_kwargs):
        binding = ROUTE_B if account == "account-b" else ROUTE
        return {**binding, "observedAt": datetime.fromtimestamp(loop_transport.time.time(), timezone.utc).isoformat(),
                "provenance": "provider_http", "models": [{"id": ROUTE["model"]}]}

    monkeypatch.setattr(llm_claudexor, "model_catalog", catalog)

    def during_sleep(now, seconds):
        if case.moved:
            case.in_wait()
        elif now <= 79 <= now + seconds:
            case.save(chosen)
            case.moved.append(79)
            return 79 - now
        return None

    _redial_clock(monkeypatch, llm, during_sleep=during_sleep)
    create = gateway.create_model_operation

    def physical_create(ref, **kw):
        case.sent_at.append(loop_transport.time.monotonic())
        return create(ref, **kw)

    monkeypatch.setattr(gateway, "create_model_operation", physical_create)

    def run():
        kwargs = _loop_kwargs(root / "logs", ToolRegistry(repo_dir=root, drive_root=root), case.notes, llm=llm)
        text, _, _ = run_llm_loop(**(kwargs | {"drive_root": root, "task_id": "task-one"}))
        return text, [(payload["account"]["mode"], payload["account"].get("profileId", "")) for payload, _key in gateway.uploads]

    case.run = run
    return case


@pytest.mark.parametrize("chosen, back, sent_at, accounts", [
    pytest.param("account-b", None, [0, 4, 79], ["account-a", "account-a", "account-b"], id="new-pin-goes-at-once"),
    pytest.param("account-b", "while-preparing", [0, 4, 79], ["account-a", "account-a", "account-b"], id="old-pin-back-while-preparing"),
    pytest.param("", "while-preparing", [0, 4, 79], ["account-a", "account-a", ""], id="auto-kept-while-preparing"),
    pytest.param("account-b", "before-the-check", [0, 4, 124], ["account-a", "account-a", "account-a"], id="old-pin-back-before-the-send"),
    pytest.param("account-b", "between-repeats", [0, 4, 79, 124], ["account-a", "account-a", "account-b", "account-a"],
                 id="old-pin-back-between-inline-repeats"),
])
def test_pin_change_releases_only_the_displaced_providers_retry_after(setup, monkeypatch, loop_env, chosen, back, sent_at, accounts):
    """The new account is asked at once, by value: a pin put back while its request is prepared belongs to a later one.
    Put back before the account is settled, or between two of the call's own repeats, it still waits out account A."""
    from ouroboros import loop_llm_call, loop_model_call
    from tests._native_model_testing import ROUTE_B

    answer = _reply(ROUTE_B if accounts[-1] == "account-b" else ROUTE, {"role": "assistant", "content": "answered"})
    refused = [_overload(ROUTE_B)] if back == "between-repeats" else []  # no delay of its own: the call repeats it inline
    case = _account_moves_during_retry_after(setup, monkeypatch, chosen, *refused, answer)
    returned = []

    def put_back():
        if case.moved and not returned:
            case.save("account-a")
            returned.append(loop_transport.time.monotonic())

    prepare, take = loop_llm_call._prepare_main_messages, loop_model_call.take_letter_send

    def preparing(*args, **kwargs):
        if back == "while-preparing" and "fresh_attempt" in kwargs:  # the send's own preparation, after its account check
            put_back()
        return prepare(*args, **kwargs)

    def dispatching(*args, **kwargs):  # the round's top let the new account through; its call has not started
        if back == "before-the-check":
            put_back()
        return take(*args, **kwargs)

    if back == "between-repeats":
        case.in_wait = lambda: put_back() if len(case.sent_at) == 3 else None
    monkeypatch.setattr(loop_llm_call, "_prepare_main_messages", preparing)
    monkeypatch.setattr(loop_model_call, "take_letter_send", dispatching)
    monkeypatch.setattr(loop_llm_call, "_retry_backoff_sec", lambda *_a: 4.0)
    text, asked = case.run()

    assert case.moved == [79] and returned == ([79] if back else [])
    assert case.sent_at == pytest.approx(sent_at)
    assert asked == [("pin" if pin else "auto", pin) for pin in accounts]
    assert text == "answered" and any("1 lost answer" in line for line in case.notes)


@pytest.mark.parametrize("chosen, pin, back, sent_at, accounts", [
    pytest.param("account-b", "account-b", False, [0, 4, 79], ["account-a", "account-a", "account-b"], id="replacement-goes-at-once"),
    pytest.param("account-b", "account-b", True, [0, 4, 124], ["account-a"] * 3, id="old-pin-back-before-the-replacement"),
    pytest.param("", "account-a", False, [0, 4, 79], ["account-a", "account-a", ""], id="letter-of-the-held-account-waits"),
])
def test_an_addressed_letter_never_asks_the_held_account_early(setup, monkeypatch, loop_env, chosen, pin, back, sent_at, accounts):
    """A letter goes on the account its call was served by, and the plain request that replaces a refused one on the
    round's. Neither reaches account A before t=124, and the ordinary request waits for neither."""
    from ouroboros import loop_model_call
    from ouroboros.extension_late_result import VERSION, LetterSend, _binding_path
    from tests._native_model_testing import ROUTE_B

    root = setup[0]
    ref = "late-result-" + "a" * 64
    binding = _binding_path(root, ref)
    binding.parent.mkdir(parents=True, exist_ok=True)
    binding.write_text(json.dumps({"version": VERSION, "deadline_at": ""}), encoding="utf-8")
    answer = _reply(ROUTE_B if accounts[-1] == "account-b" else ROUTE, {"role": "assistant", "content": "answered"})
    case = _account_moves_during_retry_after(setup, monkeypatch, chosen, answer)
    offered, admitted = [], []

    class Letter(LetterSend):
        def admit(self, *send):  # its captured route names no provider: its own admission refuses it before any upload
            admitted.append(loop_transport.time.monotonic())
            if back:
                case.save("account-a")
            return super().admit(*send)

    def take(ctx, *, role, account):
        if not case.moved or offered:
            return None
        offered.append(Letter(ctx, root, ref, {"credential_profile_id": pin}, live_entry={"text": "A late answer."}, frame="A late answer."))
        return offered[0]

    monkeypatch.setattr(loop_model_call, "take_letter_send", take)
    text, asked = case.run()

    assert len(offered) == 1 and admitted == ([] if pin == "account-a" else [79])
    assert case.sent_at == pytest.approx(sent_at)
    assert asked == [("pin" if account else "auto", account) for account in accounts]
    assert text == "answered" and any("1 lost answer" in line for line in case.notes)


def _claim_letter(letter, request, _candidate, reservation):
    from ouroboros.extension_late_result import VERSION, _binding_path

    letter.claim = {"attempt_id": reservation.attempt_id, "candidate_sha256": request.candidate_raw_sha256}
    binding = _binding_path(letter.root, letter.ref)
    binding.write_text(json.dumps({"version": VERSION, "send_claim": letter.claim}), encoding="utf-8")
    return True


@pytest.mark.parametrize("expiry, wait", [
    ("preparation-check", False), ("preparation-return", True), ("busy-at-recheck", True),
    ("before-reservation", True), ("before-reservation", False), ("after-claim", True), ("after-claim", False),
])
def test_expired_optional_letter_during_message_preparation_gives_way_to_plain_main(setup, monkeypatch, loop_env, expiry, wait):
    """A letter can expire before any send even when projection returns normally. Main prepares a plain request anew."""
    from contextlib import nullcontext
    from contextvars import ContextVar
    from datetime import datetime, timezone

    from ouroboros import deadline_utils, loop_llm_call, loop_model_call, model_wait, vision_routing
    from ouroboros.extension_late_result import VERSION, LetterSend, _binding_path, binding_for_report
    from ouroboros.llm_attempt import require_physical_dispatch_window
    from ouroboros.store import StoreBusy
    from ouroboros.task_results import write_task_result

    root, gateway, llm = setup
    gateway.results = [_reply(ROUTE, {"role": "assistant", "content": "plain Main answered"})]
    busy = expiry == "busy-at-recheck"
    _bounded_creates(monkeypatch, gateway, 0 if busy else 1)
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    tools = ToolRegistry(repo_dir=root, drive_root=root)
    tools._ctx.task_model_override = MODEL
    now = [float(int(time.time()))]
    cutoff = now[0] + 5
    monkeypatch.setattr(deadline_utils.time, "time", lambda: now[0])
    monkeypatch.setattr(deadline_utils, "utc_now", lambda: datetime.fromtimestamp(now[0], timezone.utc))
    ref = "late-result-" + "a" * 64
    binding = _binding_path(root, ref)
    binding.parent.mkdir(parents=True, exist_ok=True)
    binding.write_text(json.dumps({"version": VERSION, "deadline_at": datetime.fromtimestamp(cutoff, timezone.utc).isoformat()}),
                       encoding="utf-8")
    entry = {"text": "A staged late letter."}
    mail = tools._ctx._late_result_mail = {ref: entry}
    windows, finished_preparing = [], []
    caption = ua.PhysicalAttemptCapture(attempt_id="pa-vision-caption", model="vision-model",
                                        provider="claudexor", state="settled", candidate_measurement_kind="opaque")
    monkeypatch.setattr(ua, "_LAST_PHYSICAL_ATTEMPT", ContextVar("test_caption_capture", default=None))

    def prepare(rows, *, routing):
        if (left := model_wait.dispatch_deadline_remaining_sec()) is not None:
            windows.append(left)
            assert left == 5 and not ledger_rows(root) and not gateway.uploads
            if expiry == "before-reservation":
                # Vision receives its own receipt while preparing the send.
                ua.adopt_physical_attempt_capture(caption)
            if expiry not in {"before-reservation", "after-claim"}:
                now[0] = cutoff  # a catalog or attachment read used the letter's last five seconds
            if expiry == "preparation-check" or busy:
                try:
                    require_physical_dispatch_window()
                finally:
                    finished_preparing.append(True)
        return rows

    if busy:
        def fence():
            if finished_preparing:
                raise StoreBusy("launch authority is unreadable on the Main recheck", reason="unknown")
            return {}

        monkeypatch.setattr("ouroboros.owner_pause.scope_fence", fence)

    if expiry == "before-reservation":
        record_request = loop_llm_call.record_main_request

        def record_then_expire(*args, **kwargs):
            receipt = record_request(*args, **kwargs)
            if now[0] < cutoff:
                assert ua.last_physical_attempt_capture() is None and not ledger_rows(root) and not gateway.uploads
                assert {"role": "user", "content": entry["text"]} in kwargs["send_messages"]
                now[0] = cutoff  # recording finished; the live dispatch gate must still withhold the letter
            return receipt

        monkeypatch.setattr(loop_llm_call, "record_main_request", record_then_expire)

    if expiry == "after-claim":
        def claim_then_expire(letter, *send):
            _claim_letter(letter, *send)
            now[0] = cutoff
            return True

        monkeypatch.setattr(LetterSend, "admit", claim_then_expire)

    monkeypatch.setattr(vision_routing, "prepare_messages_for_send", prepare)
    monkeypatch.setattr(loop_model_call, "take_letter_send", lambda ctx, **_kw: LetterSend(
        ctx, root, ref, {}, live_entry=entry, frame=entry["text"]))
    kwargs = _loop_kwargs(root / "logs", tools, [], llm=llm)
    if expiry != "preparation-check":
        write_task_result(root, "task-one", "running")
    with (nullcontext() if not wait else model_wait.task_model_wait_scope(
            task={"id": "task-one", "_attempt": 1}, drive_root=root, event_queue=None, worker_slot_held=False)) as waiter:
        if waiter is not None:
            waiter.tool_context = tools._ctx
        if busy:
            with pytest.raises(model_wait.ModelWaitInterrupted) as ended:
                run_llm_loop(**(kwargs | {"drive_root": root, "task_id": "task-one"}))
            assert ended.value.control_reason == "owner_launch_authority_unavailable:unknown"
        else:
            text, _, _ = run_llm_loop(**(kwargs | {"drive_root": root, "task_id": "task-one"}))

    assert windows == [5]
    assert mail == {ref: entry}  # no model inclusion or delivery was credited to the letter
    assert not {"send_claim", "model_inclusion"}.intersection(binding_for_report(root, ref))
    if busy:
        assert not gateway.uploads and ledger_rows(root) == []
    else:
        assert text == "plain Main answered"
        [upload] = gateway.uploaded_bytes
        assert entry["text"].encode() not in upload
        assert [row["state"] for row in ledger_rows(root)] == (
            ["released", "settled"] if expiry == "after-claim" else ["settled"])


@pytest.mark.parametrize("pause", [True, False], ids=["owner-pause", "engine-not-dispatched"])
def test_interrupted_preparation_keeps_optional_letter_staged(setup, monkeypatch, pause):
    from types import SimpleNamespace

    from ouroboros import loop_llm_call, model_wait
    from ouroboros.extension_late_result import LetterSend

    root, gateway, llm = setup
    control = model_wait.ModelWaitInterrupted("owner_pause", role="main")
    error = control if pause else ClaudexorModelNotDispatched({
        "code": "daemon_not_answering", "message": "Engine still silent.", "retryable": True}, model_role="main")
    entry = {"text": "A staged late letter."}
    tool = SimpleNamespace(_late_result_mail={"letter": entry})
    letter = LetterSend(SimpleNamespace(tools=SimpleNamespace(_ctx=tool)), root, "letter", {},
                        live_entry=entry, frame=entry["text"])
    usage = {}

    def preparation(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(loop_llm_call, "_prepare_main_messages", preparation)
    monkeypatch.setattr(letter, "dispatch_deadline", lambda: None)
    _bounded_creates(monkeypatch, gateway, 0)

    def call():
        return call_llm_with_retry(llm, [{"role": "user", "content": "go"}], MODEL, None, "low", 1,
                                   root / "logs", "task-one", 1, None, usage, letter_send=letter)

    if pause:
        with pytest.raises(model_wait.ModelWaitInterrupted) as stopped:
            call()
        assert stopped.value is control
    else:
        assert call()[0] is None and usage["_last_llm_failure"]["provider_code"] == "daemon_not_answering"
    assert tool._late_result_mail == {"letter": entry} and letter.claim is None
    assert not ledger_rows(root) and not gateway.uploads


@pytest.mark.parametrize("reason, wait", [
    ("owner_pause", True), ("cancelled", True), ("owner_launch_authority_unavailable", True),
    ("deadline", True), ("deadline", False),
])
def test_a_released_optional_letter_stays_staged_without_retrying_past_control(setup, monkeypatch, reason, wait):
    from contextlib import nullcontext
    from datetime import datetime, timezone
    from types import SimpleNamespace

    from ouroboros import deadline_utils, model_wait
    from ouroboros.extension_late_result import VERSION, LetterSend, _binding_path, binding_for_report
    from ouroboros.store import StoreBusy
    from ouroboros.task_results import write_task_result

    root, gateway, llm = setup
    ref = "late-result-" + "a" * 64
    binding = _binding_path(root, ref)
    binding.parent.mkdir(parents=True, exist_ok=True)
    binding.write_text(json.dumps({"version": VERSION}), encoding="utf-8")
    entry = {"text": "A staged late letter."}
    tool = SimpleNamespace(_late_result_mail={ref: entry})
    letter = LetterSend(SimpleNamespace(tools=SimpleNamespace(_ctx=tool)), root, ref, {},
                        live_entry=entry, frame=entry["text"])
    admitted = []
    deadline = None
    if reason == "deadline":
        deadline = time.time() + 300
        monkeypatch.setattr(deadline_utils.time, "time", lambda: deadline if admitted else deadline - 300)
        monkeypatch.setattr(deadline_utils, "utc_now", lambda: datetime.fromtimestamp(time.time(), timezone.utc))

    def admit(request, candidate, reservation):
        _claim_letter(letter, request, candidate, reservation)
        admitted.append(reservation.attempt_id)  # the control arrives after the claim, before the upload
        return True

    def fence():
        if admitted and reason == "owner_launch_authority_unavailable":  # another writer's hold would be waited out
            raise StoreBusy("unable to check the letter send", reason="uninspectable")
        return {"state": "requested"} if admitted and reason == "owner_pause" else {}

    monkeypatch.setattr("ouroboros.owner_pause.scope_fence", fence)
    monkeypatch.setattr("ouroboros.cancel_intents.immediate_stop", lambda *_: (
        {"policy": "immediate"} if admitted and reason == "cancelled" else None))
    monkeypatch.setattr(letter, "admit", admit)
    _bounded_creates(monkeypatch, gateway, 0)
    write_task_result(root, "task-one", "running")
    with (model_wait.task_model_wait_scope(task={"id": "task-one", "_attempt": 1}, drive_root=root,
                                           event_queue=None, worker_slot_held=False) if wait else nullcontext()):
        with pytest.raises(model_wait.ModelWaitInterrupted) as ended:
            call_llm_with_retry(llm, [{"role": "user", "content": "go"}], MODEL, None, "low", 1,
                                root / "logs", "task-one", 1, None, {}, letter_send=letter, deadline_ts=deadline)

    assert ended.value.control_reason == reason and not gateway.uploads
    [row] = ledger_rows(root)
    assert admitted == [row["attempt_id"]] and row["state"] == "released"
    assert tool._late_result_mail == {ref: entry} and letter.claim is None
    assert not {"send_claim", "model_inclusion"}.intersection(binding_for_report(root, ref))


def test_unknown_optional_letter_send_keeps_its_claim_and_never_retries(setup, monkeypatch):
    from types import SimpleNamespace

    from ouroboros.extension_late_result import VERSION, LetterSend, _binding_path, binding_for_report

    root, gateway, llm = setup
    gateway.results, gateway.dispatch = [result(outcome="unknown")], ["unknown"]
    _bounded_creates(monkeypatch, gateway, 1)
    ref = "late-result-" + "a" * 64
    binding = _binding_path(root, ref)
    binding.parent.mkdir(parents=True, exist_ok=True)
    binding.write_text(json.dumps({"version": VERSION}), encoding="utf-8")
    entry = {"text": "A staged late letter."}
    tool = SimpleNamespace(_late_result_mail={ref: entry})
    letter = LetterSend(SimpleNamespace(tools=SimpleNamespace(_ctx=tool)), root, ref, {},
                        live_entry=entry, frame=entry["text"])
    monkeypatch.setattr(LetterSend, "admit", _claim_letter)
    usage = {}
    answer, _ = call_llm_with_retry(llm, [{"role": "user", "content": "go"}], MODEL, None, "low", 3,
                                    root / "logs", "task-one", 1, None, usage, letter_send=letter)
    assert answer is None and usage["_last_llm_error_kind"] == "provider_outcome_unknown"
    [row] = ledger_rows(root)
    assert row["state"] == "unresolved" and len(gateway.creates) == 1 and not tool._late_result_mail
    assert binding_for_report(root, ref)["send_claim"]["attempt_id"] == row["attempt_id"]


def _caption_with_receipt(monkeypatch, client):
    from ouroboros import vision_routing

    captions = []
    monkeypatch.setattr(vision_routing, "resolve_vision_caption_model", lambda *_args, **_kwargs: "fixture/vision")

    def caption(*args, **kwargs):
        reply = ua.execute_physical_attempt(
            ua.AttemptRequest(model="fixture/vision", provider="openai", reservation_usd=0.0, allow_live_fetch=False,
                              physical_context=ua.current_physical_attempt_context()),
            lambda: ("A blue circle", {"prompt_tokens": 2, "completion_tokens": 3, "cost": 0.01}),
            task_receiver=False, extractor=lambda reply: (reply[1], reply[1]["cost"], True))
        captions.append(ua.last_physical_attempt_capture())
        return reply

    monkeypatch.setattr(client, "vision_query", caption)
    return captions


def test_a_caption_before_local_size_refusal_does_not_spend_mains_fresh_facts(setup, monkeypatch):
    from types import SimpleNamespace

    from ouroboros import loop_model_call, vision_routing
    from tests.test_nano_local_exact import _local_lane, _nano

    root = setup[0]
    lane = _local_lane(root, monkeypatch)
    lane["count"] = lambda payload: 15_000  # the serving count leaves less than the 4,096 reply floor
    monkeypatch.setattr(vision_routing, "get_image_input_mode", lambda: "caption")
    captions = _caption_with_receipt(monkeypatch, lane["client"])
    rows = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}}]}]
    usage = {loop_model_call.FRESH_FACTS_KEY: "still unsent"}
    prior = ua.last_physical_attempt_capture()
    with loop_model_call._presend_context_fit(SimpleNamespace(accumulated_usage=usage)) as admit:
        answer, _ = call_llm_with_retry(lane["client"], rows, "local-model", None, "low", 1, root / "logs",
                                       "task-one", 1, None, usage, use_local=True, physical_context=_nano(16_384),
                                       physical_fit_predicate=admit)
    assert answer is None and not lane["sent"] and "A blue circle" in str(lane["measured"])
    assert usage[loop_model_call.REFUSED_CANDIDATE_KEY]["input_tokens"] == 15_000
    [vision] = ledger_rows(root)
    assert vision["state"] == "settled" and vision["attempt_id"] == captions[0].attempt_id and usage["cost"] == 0.01
    assert usage.get(loop_model_call.FRESH_FACTS_KEY) == "still unsent"
    assert ua.last_physical_attempt_capture() is prior


def test_pause_after_waiting_mains_caption_keeps_the_two_attempts_separate(main_call, monkeypatch):
    from ouroboros import model_wait, vision_routing
    from tests._shared import saved_settings

    ctx, gateway, waiter, *_ = main_call
    saved_settings(monkeypatch, ctx.drive_root, OUROBOROS_MODEL_FALLBACKS="")
    gateway.results, gateway.dispatch = [_pool_quota()], ["not_started"]
    _bounded_creates(monkeypatch, gateway, 1)
    ctx.messages[-1]["content"] = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}}]
    captions = _caption_with_receipt(monkeypatch, ctx.llm)
    prior = []

    def wait(_client, error, values):
        assert error.code == "subscription_window_exhausted"
        prior.append(ua.last_physical_attempt_capture())
        return values

    monkeypatch.setattr(waiter, "wait", wait)
    monkeypatch.setattr(vision_routing, "get_image_input_mode", lambda: "caption" if prior else "off")
    monkeypatch.setattr("ouroboros.owner_pause.scope_fence", lambda: {"state": "requested"} if captions else {})
    with pytest.raises(model_wait.ModelWaitInterrupted) as ended:
        loop_mod._call_round_model(ctx)
    assert ended.value.control_reason == "owner_pause"
    assert len(gateway.creates) == len(captions) == len(prior) == 1
    assert [(row["attempt_id"], row["state"]) for row in ledger_rows(ctx.drive_root)] == [
        (prior[0].attempt_id, "released"), (captions[0].attempt_id, "settled")]
    assert ctx.accumulated_usage["cost"] == 0.01
    assert ua.physical_attempt_capture_from_exception(ended.value) is prior[0]
    assert ua.current_physical_attempt_drive_root() == ctx.drive_root


def test_continuation_retry_respects_the_owner_deadline_and_control(monkeypatch):
    from types import SimpleNamespace
    from ouroboros.failure_classification import PrimaryContinuationRetry
    from ouroboros.model_wait import ModelWaitInterrupted

    episode = loop_transport.TransportWaitEpisode(started_monotonic=time.monotonic())
    control = []
    monkeypatch.setattr("ouroboros.model_wait.current_model_wait", lambda: SimpleNamespace(
        control_reason=lambda: "", pre_dispatch_pause=lambda: control[-1] if control else ""))
    retry = PrimaryContinuationRetry(episode, None, "main", (MODEL, False, ""))
    near = time.time() + loop_transport.get_finalization_grace_sec() + 2.0
    assert not retry.sleep(4.0, near, None, lambda *_a, **_kw: pytest.fail("wait beyond the owner deadline"))

    def wait(_delay, _deadline, *, wake_check):
        control.append("owner_pause")
        return not wake_check()

    with pytest.raises(ModelWaitInterrupted) as caught:
        retry.sleep(0.0, None, None, wait)
    assert caught.value.control_reason == "owner_pause"


def test_an_episode_redial_is_one_attempt_after_the_burst(tmp_path, loop_env, slept):
    llm = _ScriptedLLM(fail_times=4)
    result, _usage, _trace = run_llm_loop(
        **_loop_kwargs(tmp_path, ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path), [], llm=llm))
    assert result == "done"
    # The round's burst (three sends, waits of ~4 s and ~8 s), then the free wait: each redial is one send.
    assert slept == [] and _jittered_ok(loop_env[:2], (4.0, 8.0))
    assert llm.calls == 5 and len(loop_env) == 4
    assert [row["phase"] for row in _read_network_wait_events(tmp_path)] == ["entered", "waiting", "waiting", "recovered"]


@pytest.mark.parametrize("vendor_code", ["invalid_value", None], ids=["typed", "plain"])
def test_a_binding_move_after_a_granted_continuation_ends_the_old_episode_with_no_restored_custody(setup, monkeypatch, loop_env, vendor_code):
    """A loses its reply, the probe grants continuation, the upload fails before dispatch and Settings moves the pin; the new
    primary and the spare both answer HTTP 400. As before the denial work: the old episode ends on its moved route, and
    no restored custody turns the new refusal into an unknown outcome or a second wait (a round without a typed denial)."""
    from datetime import datetime, timezone
    from ouroboros import config, llm_claudexor
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY
    from ouroboros.utils import atomic_write_json

    root, gateway, llm = setup
    settings = root / "settings.json"
    monkeypatch.setattr(config, "SETTINGS_PATH", settings)

    def save(pin):
        atomic_write_json(settings, {"OUROBOROS_MODEL": MODEL, "USE_LOCAL_MAIN": False,
                                    MODEL_ACCOUNTS_KEY: {"main": pin}, "OUROBOROS_MODEL_FALLBACKS": "claudexor::codex=spare-model"})

    save("account-a")
    old = result(outcome="unknown", problem={"code": "transport_unknown", "message": "Lost provider outcome."})
    released = result(outcome="failed", problem={"code": "transport_not_delivered", "message": "Upload was not delivered.",
                                                "context": {"generationStarted": False}})
    bad = {"code": "invalid_request", "message": "Synthetic bad request.", "retryable": False,
           "context": {"httpStatus": 400, "vendorCode": "invalid_value"}}
    if not vendor_code:
        del bad["context"]["vendorCode"]  # a generic 400 must not buy a recap over the lost answer either
    gateway.results = [{**row, "message": None, "usage": None, "cost": None} for row in (old, released)]
    gateway.results += [result(outcome="failed", problem=bad)] * 2
    gateway.dispatch = ["unknown", "not_started", "response_received", "response_received"]
    _bounded_creates(monkeypatch, gateway, 4)
    monkeypatch.setattr(llm_claudexor, "model_catalog", lambda source, account, **_kw: {
        **ROUTE, "observedAt": datetime.now(timezone.utc).isoformat(), "provenance": "provider_http",
        "models": [{"id": "spare-model" if account is None else ROUTE["model"]}]})  # the spare has no pinned account

    def wait(sec, wake):
        loop_env.append(sec)
        assert len(loop_env) <= 2, "the old outage kept waiting after Settings moved"
        if len(gateway.creates) == 2:
            save("account-b")
        return wake()

    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", wait)
    monkeypatch.setattr(loop_mod, "_rebind_context_fit_plan", lambda plan, *_args, **_kwargs: (plan, "max"))  # the real chain keeps the plan
    tools = ToolRegistry(repo_dir=root, drive_root=root)  # follow Main; no task pin that can hide the Settings change
    logs = root / "logs"
    kwargs = _loop_kwargs(logs, tools, [], llm=llm) | {"drive_root": root, "task_id": "task-one"}
    text, usage, _trace = run_llm_loop(**kwargs)

    assert [payload["model"] for payload, _key in gateway.uploads] == [MODEL.split("=")[-1]] * 3 + ["spare-model"]
    assert [payload["account"].get("profileId") for payload, _key in gateway.uploads] == ["account-a", "account-a", "account-b", None]
    assert "bad request" not in text.lower() and not usage.get("_pending_transport_outcome") and not usage.get(RESTORED_UNKNOWN_ROUND_KEY)
    assert "1 lost answer; unreported cost remains unknown." in text
    assert usage.get("terminal_provider_cause") != "provider_outcome_unknown"
    assert len(gateway.creates) == 4
    events = _read_network_wait_events(logs)
    assert [r["phase"] for r in events if r["phase"] == "entered"] == ["entered"], events
    assert [r["detail"] for r in events if r["phase"] == "ended"] == ["continuation_route_moved"], events
    assert len(loop_env) == 2 and loop_env[0] == 4.0  # the old episode's backoff, then the released receipt's own repeat pause
    rows = [r for r in ledger_rows(root) if r["provider"] == "claudexor"]
    assert [r["state"] for r in rows] == ["unresolved", "released", "settled", "settled"]


@pytest.mark.parametrize("checked", ["account-b", ""], ids=["pin", "auto"])
def test_a_spares_account_edited_during_its_fit_cannot_redirect_that_send(setup, monkeypatch, loop_env, checked):
    """The walk checks the spare's account, then fits its view. A Settings edit between the two belongs to a later request."""
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY
    from tests._native_model_testing import ROUTE_B
    from tests._shared import saved_settings

    root, gateway, llm = setup

    def save(pin):
        saved_settings(monkeypatch, root, OUROBOROS_MODEL=MODEL, USE_LOCAL_MAIN=False, OUROBOROS_MODEL_FALLBACKS=MODEL,
                       **{MODEL_ACCOUNTS_KEY: {"main": "account-a", "fallback": [pin]}})

    save(checked)
    gateway.results = [result(outcome="failed", problem={"code": "invalid_request", "message": "Synthetic bad request.",
                                                         "retryable": False, "context": {"httpStatus": 400}}),
                       _reply(ROUTE_B, {"role": "assistant", "content": "spare answered"})]
    gateway.dispatch = ["response_received"] * 2
    _bounded_creates(monkeypatch, gateway, 2)
    edited = []

    def edit_during_fit(plan, *_args, model_role="", **_kwargs):
        if model_role == "fallback:0" and not edited:
            save("account-c")
            edited.append(len(gateway.uploads))
        return plan, "max"

    monkeypatch.setattr(loop_mod, "_rebind_context_fit_plan", edit_during_fit)
    tools = ToolRegistry(repo_dir=root, drive_root=root)  # follow Main; no task pin that can hide the Settings change
    kwargs = _loop_kwargs(root / "logs", tools, [], llm=llm) | {"drive_root": root, "task_id": "task-one"}
    text, _usage, _trace = run_llm_loop(**kwargs)

    assert edited == [1] and text == "spare answered" and len(gateway.creates) == 2
    assert [(payload["account"]["mode"], payload["account"].get("profileId", "")) for payload, _key in gateway.uploads] == [
        ("pin", "account-a"), ("pin" if checked else "auto", checked)]


def test_a_host_connect_failure_keeps_configured_routes_before_any_repeat(tmp_path, monkeypatch, loop_env, slept):
    chain, chain_calls = _counting_chain(answer_on=1)
    monkeypatch.setattr(loop_mod, "_run_cross_model_fallback_chain", chain)
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "other/model")
    llm = _ScriptedLLM(fail_times=99, failure=lambda: _typed_transport_exc(exc_cls=httpx.ConnectError))
    result, _usage, _trace = run_llm_loop(
        **_loop_kwargs(tmp_path, ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path), [], llm=llm))
    assert result == "fallback-ok"
    assert llm.calls == 1 and chain_calls["n"] == 1 and slept == []


@pytest.mark.parametrize("words", [True, False])
def test_owner_words_during_a_granted_repeat_ride_the_next_send(tmp_path, monkeypatch, loop_env, slept, words):
    """#2996 joins a Main follow-up to the running turn. Words that arrive while its request fails undelivered end the
    repeat's wait: the round start drains them and the next send on the same route carries them. Without them the
    granted repeat re-sends the request as built, after the same 4 s."""
    from ouroboros.owner_mailbox import write_owner_message

    waits: list = []
    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", lambda sec, wake: (waits.append(sec), wake())[1])
    chain, chain_calls = _counting_chain(answer_on=1)
    monkeypatch.setattr(loop_mod, "_run_cross_model_fallback_chain", chain)
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "other/model")
    sent: list = []

    class _Recording(_ScriptedLLM):
        def chat(self, **kwargs):
            sent.append(json.dumps(kwargs["messages"], ensure_ascii=False))
            if words and self.calls == 0:  # the owner writes while the first request is failing
                assert write_owner_message(tmp_path, "Any reply yet?", "t-wait", msg_id="m-follow-up")
            return super().chat(**kwargs)

    llm = _Recording(fail_times=1)
    result, _usage, _trace = run_llm_loop(
        **_loop_kwargs(tmp_path, ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path), [], llm=llm))
    assert result == "done" and llm.calls == 2 and chain_calls["n"] == 0  # same route, no configured route
    assert _jittered_ok(waits, (4.0,)) and slept == []  # the repeat's wait, woken at once only when words are waiting
    assert "Any reply yet?" not in sent[0]
    assert ("Any reply yet?" in sent[1]) is words
    rows = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["reason_code"] for row in rows if row.get("type") == "llm_not_dispatched"] == (
        ["owner_words_waiting"] if words else [])


def test_unread_input_a_yield_already_met_wakes_no_second_repeat(tmp_path, monkeypatch, slept):
    """A row the round-start drain leaves unread (a host-carried row under a sealed acceptance fence) must not turn
    every granted repeat into an immediate rebuild; new words still end the wait."""
    from ouroboros.model_wait import OWNER_WORDS_WAITING, ModelWaitInterrupted

    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", lambda _sec, wake: wake())
    llm, usage = _ScriptedLLM(fail_times=99), {}

    def call(unread):
        return call_llm_with_retry(llm, [{"role": "user", "content": "hi"}], "test-model", None, "low", 3,
                                   tmp_path, "t-nd", 1, None, usage, owner_input_check=lambda: unread)

    with pytest.raises(ModelWaitInterrupted) as yielded:
        call(["stuck"])
    assert yielded.value.control_reason == OWNER_WORDS_WAITING and llm.calls == 1
    assert call(["stuck"]) == (None, 0.0) and llm.calls == 4  # the same unread row: an ordinary burst
    with pytest.raises(ModelWaitInterrupted):
        call(["new", "stuck"])  # new words still end the wait
    assert llm.calls == 5 and call(["stuck"]) == (None, 0.0) and llm.calls == 8  # the met stuck row alone: a burst


@pytest.mark.parametrize("unread", [["m-1"], []])
def test_waiting_words_yield_even_when_the_deadline_refuses_the_repeat(tmp_path, monkeypatch, slept, unread):
    """Out of time for the 4 s repeat: waiting words still yield, so the round start reads them before its deadline rail
    refuses another send; without them the repeat stops as deadline-exhausted, as before."""
    from ouroboros.model_wait import ModelWaitInterrupted

    llm, usage = _ScriptedLLM(fail_times=99), {}
    try:
        call_llm_with_retry(llm, [{"role": "user", "content": "hi"}], "test-model", None, "low", 3, tmp_path, "t-nd", 1,
                            None, usage, deadline_ts=time.time() + 5, owner_input_check=lambda: unread)
        yielded = False
    except ModelWaitInterrupted:
        yielded = True
    assert (yielded, llm.calls, slept) == (bool(unread), 1, [])
    assert (RETRY_WALL_EXHAUSTED_KEY in usage) is not bool(unread)
