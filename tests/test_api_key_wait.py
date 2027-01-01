"""Ordinary solve rounds wait only on their own confirmed API key refusal."""

import asyncio
import json
import queue
from dataclasses import replace
from types import SimpleNamespace
from typing import NamedTuple

import httpx
import pytest

from ouroboros import config, loop, loop_llm_call, loop_transport, model_wait, owner_model, route_choice, task_pacing, usage_accounting
from ouroboros.llm import LLMClient
from ouroboros.remote_recipients import SEND_REFUSAL
from ouroboros.route_health import API_KEY_AUTH, API_KEY_BILLING, active_connection_refusal, api_key_refusal_reason
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.tools.registry import ToolRegistry
from tests._openrouter_wire import _socket_wire, chunk, sse
from tests._shared import saved_settings
from tests.system_e2e.harness import body_text


PRIMARY = "openai-compatible::primary"
FALLBACK = "openai-compatible::alternative"
TASK = "api-key-refusal-task"
PROMPT = "Answer this same task."
ANSWER = "answer from the provider"
NAMED = "openai-compatible@named::work-model"


class Post(NamedTuple):
    model: str
    origin: str
    purpose: str
    status: int | None
    streamed: bool


def _error(code, **fields):
    return {"error": {"code": code, "message": "Synthetic provider refusal", **fields}}


def _result(model, *, content=ANSWER, finish="stop", **extra):
    return {"id": "chat-test", "object": "chat.completion", "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                         "finish_reason": finish}], **extra}


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    def run(rows, *, fallback="", task_type="", explicit_model="", on_wait=None, wait_primary=False,
            stop_transport_recovery=False, exact=False, stream=False, named_profile="", on_post=None, real_wait=False,
            prepare_settings=None, place_work=False, real_fit=False, prior_switch="", switch_role="main",
            primary=PRIMARY, recorded=None):
        sent, waits = [], []

        def from_provider(request):
            if request.method != "POST":
                return httpx.Response(404)
            if request.url.host == "openrouter.ai":
                assert request.url.path == "/api/v1/chat/completions"
            else:
                assert request.url.path in ("/v1/chat/completions", "/compatible-mode/v1/chat/completions")
            body = json.loads(request.content)
            model, text = body["model"], body_text(body)
            assert PROMPT in text and body.get("tools"), "Unexpected non-solve POST"
            purpose = ("recap" if "[PROVIDER_UNAVAILABLE]" in text else
                       "unknown-outcome recovery" if "[Transport recovery]" in text else
                       "configured alternative" if "[Fallback route]" in text else "solve")
            streamed = bool(body.get("stream"))
            status, payload, *headers = rows.get(model, (200, _result(model)))
            sent.append(Post(model, request.url.host, purpose, status, streamed))
            if on_post is not None:
                on_post(request, sent[-1])
            if status is None:
                raise httpx.ReadError("Synthetic lost provider reply", request=request)
            if isinstance(payload, bytes):
                assert streamed and status == 200
                return httpx.Response(status, headers={"Content-Type": "text/event-stream"}, content=payload)
            if streamed and status == 200 and payload.get("choices"):
                choice = payload["choices"][0]
                data = sse(chunk(choice["message"], choice["finish_reason"], model=model),
                           {"id": "gen-test", "model": model, "object": "chat.completion.chunk",
                            "choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5}})
                return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=data)
            return httpx.Response(status, json=payload, headers=dict(*headers))

        wait = model_wait.TaskModelWait.wait

        def choose(owner, llm, error, values, *, after_fallback_walk=False):
            if on_wait is None and not real_wait:
                pytest.fail("an ordinary reply or unrelated failure opened a key wait")
            waits.append((model_wait.model_wait_reason(error, caller_reason=False), values["model"],
                          values["model_role"], error.physical_attempt_capture.attempt_id, after_fallback_walk, len(sent)))
            if real_wait:
                return wait(owner, llm, error, values, after_fallback_walk=after_fallback_walk)
            return on_wait(owner, values)

        _socket_wire(monkeypatch, from_provider)
        # Exercise the real non-SSE body path, distinct from an incomplete SSE stream.
        monkeypatch.setattr(loop_llm_call, "main_loop_wire_options", lambda model, **kwargs: {
            **task_pacing.main_loop_wire_options(model, **kwargs), "stream": stream})
        monkeypatch.setattr(model_wait.TaskModelWait, "wait", choose)
        if not real_fit:
            monkeypatch.setattr(loop, "_rebind_context_fit_plan", lambda plan, *_a, **_kw: (plan, "max"))
        monkeypatch.setattr(loop, "_server_web_allowed_by_task", lambda _ctx: False)
        monkeypatch.setattr(LLMClient, "_get_supported_parameters", lambda *_a, **_kw: None)
        if wait_primary:
            original = loop._initial_round_route

            def explicit_wait(ctx, *args):
                result = original(ctx, *args)
                owner_model.primary_action(ctx, "wait")
                return result

            monkeypatch.setattr(loop, "_initial_round_route", explicit_wait)
        if stop_transport_recovery:
            # Only stop the separate transport episode at its boundary; the wire outcome and configured walk are real.
            monkeypatch.setattr(loop, "_reconcile_transport_wait", lambda *_a, **_kw: None)
        monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
        monkeypatch.setattr(config, "DATA_DIR", tmp_path)
        path = saved_settings(
            monkeypatch, tmp_path, OUROBOROS_MODEL=primary, OUROBOROS_MODEL_FALLBACKS=fallback,
            OPENAI_COMPATIBLE_API_KEY="synthetic-key", OPENAI_COMPATIBLE_BASE_URL="https://model.invalid/v1",
            OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED=True, TOTAL_BUDGET=100,
            OUROBOROS_MANUAL_PRICING={FALLBACK: {"input": 2, "output": 10, "cache_read": 0.5, "cache_write": 3}},
            **({"OUROBOROS_CONTEXT_MODE": "low"} if real_fit else {}),
            OUROBOROS_CONNECTIONS=[{"kind": "openai-compatible", "name": "named", "label": "Named endpoint",
                                    "profile": named_profile,
                                    "base_url": ("https://maas.qwencloudapi.com/compatible-mode/v1"
                                                 if named_profile else "https://named.invalid/v1"),
                                    "api_key": "synthetic-named-key", "continue_unconfirmed": True}])
        if prepare_settings is not None:
            prepare_settings(path)
        task = {"id": TASK, "_attempt": 1, "drive_root": str(tmp_path),
                **({"_presence_turn": True} if task_type == "presence" else {}),
                **({"metadata": {"presence_binding_authority": {"binding_id": "test-place"}}} if place_work else {})}
        write_task_result(tmp_path, TASK, "running", **({"metadata": recorded} if recorded else {}))
        registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
        if real_fit:
            from tests._context_fit_fixtures import _plan

            registry._ctx.context_fit_plan = replace(_plan(preferred=config.get_context_mode()), model=PRIMARY,
                                                    provider="openai-compatible", model_role="main")
        if explicit_model:
            registry._ctx.task_metadata = {"lead": {"source": "owner_words", "model": explicit_model, "use_local": False}}
            route_choice.bind_task_route(registry._ctx, registry._ctx.task_metadata, presence=False)
        if exact:  # a configured child's exact route (subagent_bootstrap): it walks no configured fallback
            registry._ctx.exact_model_route = True
        with (usage_accounting.usage_scope(usage_accounting.UsageScope(drive_root=tmp_path, task_id=TASK, root_task_id=TASK)),
              model_wait.task_model_wait_scope(task=task, drive_root=tmp_path, event_queue=None, worker_slot_held=False,
                                              owner_control=lambda: "") as waiter):
            if place_work:
                assert waiter.place_bound and waiter.waits_allowed  # an independent Place work, not an inline turn
            waiter.tool_context = registry._ctx
            registry._ctx.model_wait_context = waiter
            if prior_switch:  # the already-applied override carried by a restored wait owner
                waiter.restore_continuation({"overrides": {switch_role: {
                    "model": prior_switch, "use_local": False, "model_account_override": ""}}}, started_at=None)
            text, usage, _trace = loop.run_llm_loop(
                messages=[{"role": "user", "content": PROMPT}], tools=registry, llm=LLMClient(),
                drive_logs=tmp_path / "logs", emit_progress=lambda *_a, **_kw: None,
                incoming_messages=queue.Queue(), task_id=TASK, task_type=task_type, drive_root=tmp_path)
        return sent, waits, text, usage
    return run


@pytest.fixture
def choose_wait_card(tmp_path, monkeypatch):
    """Pass a decision through the real row claim, mailbox and worker, with a test-owned task lookup."""
    from ouroboros.gateway import task_model_wait as card
    from supervisor import queue as supervisor_queue

    def arm(action, *, role="main", refusal=API_KEY_AUTH, **options):
        request_id = "test-choice"
        watch = route_choice.wait_watch_change
        sent = False

        def choose(waiter, state, **watch_options):
            nonlocal sent
            waiting, = (row for row in waiter.read_rows().values() if row["state"] == "waiting")
            assert (waiting["role"], waiting["refusal_code"]) == (role, refusal)
            assert not sent, "Unexpected second owner wait"
            sent = True
            status, answer = asyncio.run(card.answer_model_wait_decision(tmp_path, {
                "request_id": request_id, "decision_id": f"model_wait:{TASK}:{waiting['wait_id']}",
                "revision": waiting["revision"], "action": action, **options,
            }))
            assert status == 202, answer
            return watch(waiter, state, **watch_options)

        monkeypatch.setattr(card, "_live_task", lambda _id: {"id": TASK, "_attempt": 1})
        monkeypatch.setattr(supervisor_queue, "_task_drive_for_task", lambda *_args: tmp_path)
        monkeypatch.setattr(route_choice, "wait_watch_change", choose)
        return request_id

    return arm


@pytest.mark.parametrize("switch", [False, True], ids=["last-fallback", "after-deferred-switch"])
def test_place_denied_billing_has_no_recap_or_wait(scenario, choose_wait_card, tmp_path, switch):
    rows = {"primary": (401 if switch else 403, _error(401 if switch else 403)),
            "alternative": (403 if switch else 402, _error(403 if switch else 402)),
            "work-model": (402, _error(402))}
    if switch:
        request_id = choose_wait_card("switch", model=NAMED, use_local=False, credential_profile_id="")
    sent, waits, text, usage = scenario(rows, fallback=FALLBACK, place_work=True, real_wait=switch)
    assert sent == ([Post("primary", "model.invalid", "solve", 401, False),
                     Post("alternative", "model.invalid", "configured alternative", 403, False),
                     Post("work-model", "named.invalid", "solve", 402, False)] if switch else [
                     Post("primary", "model.invalid", "solve", 403, False),
                     Post("alternative", "model.invalid", "configured alternative", 402, False)])
    assert ANSWER not in text and usage["reason_code"] == "resource_refusal_no_resend"
    refusal = usage["resource_refusal"]
    assert (refusal["model"], refusal["reason"], refusal["owner_wait"]) == (
        NAMED if switch else FALLBACK, API_KEY_BILLING, "not_allowed")
    assert refusal["physical_attempt_id"] == usage["_last_llm_failure"]["physical_attempt_id"]
    assert len(waits) == int(switch)
    if switch:
        row, = load_task_result(tmp_path, TASK, strict=True)["model_waits"].values()
        assert (row["resolution"], row["applied_request_id"], waits[0][4:]) == ("model_switched", request_id, (True, 2))


@pytest.mark.parametrize("place, second_status", [(False, 403), (False, 401), (False, 402), (True, 401), (True, 402)],
                         ids=["untyped-forbidden", "auth", "billing", "place-auth", "place-billing"])
def test_wait_card_switch_clears_primary_hold_before_new_send(scenario, choose_wait_card, tmp_path, place, second_status):
    request_id = choose_wait_card("switch", model=NAMED, use_local=False, credential_profile_id="")
    sent, waits, text, usage = scenario({"primary": (401, _error(401)), "work-model": (second_status, _error(second_status))},
                                       fallback=FALLBACK, wait_primary=True, place_work=place, real_wait=True, real_fit=True)
    assert text == ANSWER and waits[0][4:] == (False, 1) and len(waits) == 1
    assert [(post.model, post.origin, post.status) for post in sent] == [
        ("primary", "model.invalid", 401), ("work-model", "named.invalid", second_status), ("alternative", "model.invalid", 200)]
    assert not usage.get("resource_refusal")
    row, = load_task_result(tmp_path, TASK, strict=True)["model_waits"].values()
    assert (row["resolution"], row["applied_request_id"]) == ("model_switched", request_id)


def test_place_defers_intermediate_auth_without_losing_it_to_earlier_billing(scenario, choose_wait_card, tmp_path):
    request_id = choose_wait_card("retry", role="fallback:0")
    rows = {"primary": (402, _error(402)), "alternative": (401, _error(401)), "work-model": (403, _error(403))}

    def recover(_request, post):
        if post.model == "alternative" and post.status == 401:
            rows.pop("alternative")

    sent, waits, text, usage = scenario(rows, fallback=f"{FALLBACK},{NAMED}", place_work=True,
                                       real_wait=True, on_post=recover)
    assert [(post.model, post.origin, post.status) for post in sent] == [
        ("primary", "model.invalid", 402), ("alternative", "model.invalid", 401),
        ("work-model", "named.invalid", 403), ("alternative", "model.invalid", 200)]
    failure, = (row for row in usage["llm_call_refs"] if row.get("model") == FALLBACK and row.get("status_code") == 401)
    assert waits == [(API_KEY_AUTH, FALLBACK, "fallback:0", failure["physical_attempt_id"], True, 3)]
    assert text == ANSWER and not usage.get("resource_refusal")
    card, = load_task_result(tmp_path, TASK, strict=True)["model_waits"].values()
    assert (card["state"], card["resolution"], card["applied_request_id"]) == ("resolved", "retry_requested", request_id)


@pytest.mark.parametrize("action", ["retry", "switch"])
def test_place_final_refusal_belongs_to_send_after_its_fallback_card(scenario, choose_wait_card, tmp_path, action):
    switched = action == "switch"
    request_id = choose_wait_card(action, role="fallback:0", **(
        {"model": NAMED, "use_local": False, "credential_profile_id": ""} if switched else {}))
    rows = {"primary": (402, _error(402)), "alternative": (401, _error(401)), "work-model": (402, _error(402))}
    resolution = "model_switched" if switched else "retry_requested"

    def check_at_wire(_request, post):
        if post.model == "alternative" and post.status == 401:
            rows["alternative"] = (402, _error(402))
        elif post.model != "primary":
            card, = load_task_result(tmp_path, TASK, strict=True)["model_waits"].values()
            assert (card["state"], card["resolution"], card["applied_request_id"]) == ("resolved", resolution, request_id)

    sent, waits, text, usage = scenario(rows, fallback=FALLBACK, place_work=True, real_wait=True, on_post=check_at_wire)
    assert [(post.model, post.origin, post.status) for post in sent] == [
        ("primary", "model.invalid", 402), ("alternative", "model.invalid", 401),
        ("work-model", "named.invalid", 402) if switched else ("alternative", "model.invalid", 402)]
    assert all(post.purpose != "recap" for post in sent)
    assert len(waits) == 1 and waits[0][:3] == (API_KEY_AUTH, FALLBACK, "fallback:0") and waits[0][4:] == (False, 2)
    assert ANSWER not in text and usage["reason_code"] == "resource_refusal_no_resend"
    refusal = usage["resource_refusal"]
    assert (refusal["model"], refusal["role"], refusal["reason"], refusal["owner_wait"]) == (
        NAMED if switched else FALLBACK, "fallback:0", API_KEY_BILLING, "not_allowed")
    assert refusal["physical_attempt_id"] == usage["_last_llm_failure"]["physical_attempt_id"] != waits[0][3]


@pytest.mark.parametrize("primary_status, deferred, action, final_status", [
    pytest.param(402, False, "switch", 403, id="live-switch"),
    pytest.param(402, True, "retry", 403, id="deferred-retry"),
    pytest.param(500, True, "switch", 403, id="spent-primary-switch"),
    pytest.param(500, True, "switch", 200, id="switch-answers"),
    pytest.param(402, False, "switch", None, id="switch-reply-lost"),
])
def test_fallback_card_send_owns_outcome(scenario, choose_wait_card, tmp_path, monkeypatch,
                                        primary_status, deferred, action, final_status):
    switched = action == "switch"
    request_id = choose_wait_card(action, role="fallback:0", **(
        {"model": NAMED, "use_local": False, "credential_profile_id": ""} if switched else {}))
    final_words = "This endpoint refused the request after the card choice"
    refused = (403, _error(403, message=final_words))
    rows = {"primary": (primary_status, _error(primary_status)), "alternative": (401, _error(401)),
            "second": (403, _error(403))}
    if switched and final_status != 200:
        rows["work-model"] = refused if final_status == 403 else (None, None)
    monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", lambda *_a, **_kw: True)

    def change_at_wire(_request, post):
        if not switched and post.model == "alternative" and post.status == 401:
            rows["alternative"] = refused

    primary_sends = 6 if primary_status == 500 else 1
    sent, waits, text, usage = scenario(rows, place_work=True, real_wait=True, on_post=change_at_wire,
                                       stop_transport_recovery=final_status is None,
                                       fallback=f"{FALLBACK},openai-compatible::second" if deferred else FALLBACK)
    expected = [("primary", "model.invalid", primary_status)] * primary_sends
    expected += [("alternative", "model.invalid", 401)]
    if deferred:
        expected += [("second", "model.invalid", 403)]
    expected += [("work-model", "named.invalid", final_status) if switched else ("alternative", "model.invalid", 403)]
    assert [(post.model, post.origin, post.status) for post in sent] == expected
    assert all(post.purpose != "recap" for post in sent)
    assert len(waits) == 1 and waits[0][:3] == (API_KEY_AUTH, FALLBACK, "fallback:0")
    assert waits[0][4:] == (deferred, len(expected) - 1)
    row, = load_task_result(tmp_path, TASK, strict=True)["model_waits"].values()
    assert (row["resolution"], row["applied_request_id"]) == (
        "model_switched" if switched else "retry_requested", request_id)
    assert not usage.get("resource_refusal")
    if final_status == 200:
        assert text == ANSWER and not usage.get(loop_llm_call.RETRY_WALL_EXHAUSTED_KEY)
        return
    if final_status is None:
        assert usage["terminal_provider_cause"] == "provider_outcome_unknown"
        assert usage["_pending_transport_outcome"]["model"] == NAMED and ANSWER not in text
        return
    failure = usage["_last_llm_failure"]
    assert (failure["model"], failure["status_code"]) == (NAMED if switched else FALLBACK, 403)
    assert failure["physical_attempt_id"] and failure["physical_attempt_id"] != waits[0][3]
    assert not failure.get("resource_refusal")
    assert usage["reason_code"] == "provider_unavailable" and usage["terminal_provider_cause"] == "access_refused"
    assert final_words in text and final_words in usage["terminal_provider_notice"]


@pytest.mark.parametrize("outage", [False, True], ids=["no-second-fallback", "an-undelivered-second"])
def test_an_answered_key_card_leaves_the_earlier_walk_behind(scenario, choose_wait_card, monkeypatch, outage):
    """The answer starts from the chosen route: neither the undelivered request nor the 401 before it opens a wait."""
    choose_wait_card("retry", role="fallback:0")
    rows = {"primary": (403, _error(403)), "alternative": (401, _error(401))}
    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", lambda *_a: pytest.fail("the old walk opened a wait"))

    def on_post(request, post):
        if post.model == "second":
            raise httpx.ConnectError("Synthetic refused connection", request=request)
        if post.status == 401:
            rows["alternative"] = (403, _error(403))

    sent, waits, _text, usage = scenario(rows, place_work=True, real_wait=True, on_post=on_post,
                                         fallback=f"{FALLBACK},openai-compatible::second" if outage else FALLBACK)
    asked = [post.model for post in sent if post.purpose != "recap"]
    assert asked[:2] == ["primary", "alternative"] and asked[-1] == "alternative" and len(waits) == 1
    assert asked.count("primary") == 1 and usage["reason_code"] == "provider_unavailable"
    assert ("second" in asked) is outage


@pytest.mark.parametrize("redial", [False, True], ids=["first-walk", "during-outage"])
def test_live_fallback_card_supersedes_earlier_network_failure(scenario, choose_wait_card, monkeypatch, redial):
    choose_wait_card("retry", role="fallback:1")
    rows = {"primary": (409, _error(409)), "second": (401, _error(401))}
    final_words = "The second fallback refused after Retry"
    pauses = []

    def pause(*_args):
        assert redial and not pauses, "stale network wait"
        pauses.append(True)
        return False

    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", pause)
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", lambda *_a, **_k: {})

    def on_post(request, post):
        if post.model == "alternative" or (redial and not pauses and post.model == "second"):
            raise httpx.ConnectError("Synthetic refused connection", request=request)
        if post.status == 401:
            rows["second"] = (403, _error(403, message=final_words))

    sent, waits, text, usage = scenario(rows, fallback=f"{FALLBACK},openai-compatible::second",
                                        real_wait=True, place_work=True, on_post=on_post)
    expected = ["primary"] + ["alternative", "second"] * (2 if redial else 1) + ["second"]
    assert [p.model for p in sent if p.purpose != "recap"] == expected
    assert len(waits) == 1 and not waits[0][4] and usage["reason_code"] == "provider_unavailable"
    if redial:
        assert all(p.purpose != "recap" for p in sent)
        assert usage["terminal_provider_cause"] == "access_refused"
        assert final_words in text and final_words in usage["terminal_provider_notice"]


@pytest.mark.parametrize("deferred", [False, True], ids=["live-card", "deferred-card"])
@pytest.mark.parametrize("grant, ending", [
    ("spent", "answer"), ("final", "answer"), ("later", "answer"), ("final", "removed"), ("final", "refused"),
])
def test_undelivered_card_retry_keeps_primary_limit(scenario, choose_wait_card, monkeypatch, deferred, grant, ending):
    """The Retry for B never left. Repeat B through another outage lap, without reviving C or resetting A."""
    from ouroboros.primary_route_observation import round_display_failure
    from tests._native_model_testing import _parked

    if not deferred:
        _parked(monkeypatch)  # carry the wait and its call rows through Pause serialization
    choose_wait_card("retry", role="fallback:0" if deferred else "fallback:1")
    status = 403 if grant == "final" else 409
    original, latest = "Primary refused the first request.", "Fallback refused after Retry."
    rows = {"primary": (status, _error(status, message=original))}
    walk = ["alternative", "second"] if deferred else ["second", "alternative"]
    lap = 0

    def pause(*_args):
        nonlocal lap
        lap += 1
        assert lap <= 3
        if lap == 1:
            rows["alternative"] = (401, _error(401))
        elif lap == 2 and ending == "removed":
            saved_settings(monkeypatch, None, OUROBOROS_MODEL_FALLBACKS="")
        elif lap == 2 and ending == "refused":
            rows["alternative"] = (403, _error(403, message=latest))
        return False

    def probe(*_args, **_kwargs):
        assert grant != "final"
        return {"kind": "upstream_http", "status_code": 200} if grant == "spent" or lap == 3 else {}

    def on_post(request, post):
        if post.model == "second" or (post.model == "alternative" and lap < 3 and post.status == 200):
            raise httpx.ConnectError("Synthetic refused connection", request=request)
        if post.status == 401:
            rows.pop("alternative")

    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", pause)
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", probe)
    sent, waits, text, usage = scenario(rows, fallback=",".join(f"openai-compatible::{name}" for name in walk),
                                       real_wait=True, place_work=True, on_post=on_post)
    expected = ["primary", *walk] + ["primary"] * (grant == "spent") + walk + ["alternative"]
    if ending != "removed":
        expected.append("alternative")
    if ending == "answer":
        expected += ["primary"] * (grant == "later") + ["alternative"]
    assert [post.model for post in sent] == expected
    assert len(waits) == 1 and waits[0][4] is deferred
    if ending == "answer":
        assert text == ANSWER
        return
    assert lap == 2 and usage["reason_code"] == "provider_unavailable"
    last = usage["llm_call_refs"][-1]
    assert last["model"] == FALLBACK and round_display_failure(usage, last["round"])["llm_call_id"] == last["llm_call_id"]
    mixed = ending == "removed" and not deferred  # the live call includes the 401 before Retry
    assert loop_transport.mixed_call(last) is mixed
    cause = "access_refused" if ending == "refused" else None if mixed else "request_not_sent"
    assert usage.get("terminal_provider_cause") == cause, text
    for notice in (text, usage["terminal_provider_notice"]):
        assert original not in notice and "openai-compatible::second" not in notice
        assert ("did not start generation" if ending == "removed" else latest) in notice
        if mixed:
            assert "may have a cost" in notice and "$0" not in notice


@pytest.mark.parametrize("route,status", [("primary", 400), ("primary", 503), ("alternative", 400), ("alternative", 503)])
def test_network_recovery_allows_one_physical_send(scenario, monkeypatch, route, status):
    """Count POSTs through the real stream repair and transient retry paths, including a new Retry-After."""
    rows = {"primary": (409, _error(409))}
    asked = []
    monkeypatch.setenv("OUROBOROS_FALLBACK_ATTEMPTS_PER_MODEL", "2")
    monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", lambda *_a, **_k: True)
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable",
                        lambda *_a, **_k: {"kind": "upstream_http", "status_code": 200} if route == "primary" else {})

    def on_post(request, post):
        asked.append(post.model)
        if len(asked) == 2:
            assert post.model == "alternative"
            raise httpx.ConnectError("Synthetic refused connection", request=request)

    def pause(*_args):
        assert asked == ["primary", "alternative"]
        rows["alternative"] = (409, _error(409))
        rows[route] = ((400, _error("unsupported_parameter", param="stream", message="Unsupported parameter: stream"))
                       if status == 400 else (503, _error(503), {"Retry-After": "120"} if route == "primary" else {}))
        return False

    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", pause)
    sent, _, _, usage = scenario(rows, fallback=FALLBACK, stream=True, on_post=on_post)
    assert sent[2].streamed and sent[2].status == status
    assert asked == ["primary", "alternative", route, "alternative" if route == "primary" else "primary"]
    assert usage["reason_code"] == "provider_unavailable"


@pytest.mark.parametrize("primary", [
    (200, _error("unsupported_parameter", param="other")), (400, _error(400, message="request body too large")),
], ids=["symbolic-parameter", "request-too-large"])
def test_network_recovery_respects_final_refusal(scenario, monkeypatch, primary):
    rows = {"primary": primary}
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", lambda *_a, **_k: pytest.fail("final refusal"))
    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", lambda *_a: False)
    asked = []

    def on_post(request, post):
        asked.append(post.model)
        if len(asked) == 2:
            raise httpx.ConnectError("Synthetic refused connection", request=request)

    _, _, text, usage = scenario(rows, fallback=FALLBACK, on_post=on_post)
    if primary[0] == 400:
        assert usage["llm_call_refs"][0]["failure_code"] == "request_too_large"
    assert asked == ["primary", "alternative", "alternative"] and text == ANSWER


@pytest.mark.parametrize("deferred", [False, True], ids=["live-card", "deferred-card"])
@pytest.mark.parametrize("target,due", [(PRIMARY, 124), ("openai-compatible@named::primary", 4)],
                         ids=["back-to-primary-waits", "another-connection-goes-at-once"])
def test_wait_card_switch_keeps_the_targets_own_retry_after(scenario, choose_wait_card, tmp_path, monkeypatch,
                                                            target, due, deferred):
    """A lost answer, then the primary's 503 with Retry-After 120: a Switch on the spare's key card back to that primary
    is applied, but sent only when the delay ends. The same model on another connection owes no delay."""
    from tests.test_unknown_fallback_first import _redial_clock

    request_id = choose_wait_card("switch", role="fallback:0", model=target, use_local=False, credential_profile_id="")
    probe, probes, sent_at = loop_transport.upstream_transport_reachable, [], []
    _redial_clock(monkeypatch, SimpleNamespace(chat=None))
    now = loop_transport.time.monotonic
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable",
                        lambda *args, **kw: probes.append(now()) or probe(*args, **kw))
    rows = {"primary": (None, None), "alternative": (401, _error(401)), "second": (403, _error(403))}

    def at_wire(_request, post):
        sent_at.append(now())
        if post.model == "primary" and post.status is None:
            rows["primary"] = (503, _error(503), {"Retry-After": "120"})
        elif post.model == "primary":
            rows.pop("primary", None)

    sent, waits, text, _usage = scenario(rows, real_wait=True, on_post=at_wire,
                                         fallback=f"{FALLBACK},openai-compatible::second" if deferred else FALLBACK)
    assert [(post.model, post.origin, post.status) for post in sent] == [
        ("primary", "model.invalid", None), ("primary", "model.invalid", 503), ("alternative", "model.invalid", 401),
        *[("second", "model.invalid", 403)] * deferred,
        ("primary", "model.invalid" if target == PRIMARY else "named.invalid", 200)]
    assert sent_at == pytest.approx([0, 4, 4, *[4] * deferred, due]) and probes == [4]
    assert len(waits) == 1 and waits[0][:3] == (API_KEY_AUTH, FALLBACK, "fallback:0") and waits[0][4:] == (deferred, 3 + deferred)
    card, = load_task_result(tmp_path, TASK, strict=True)["model_waits"].values()
    assert (card["resolution"], card["applied_request_id"]) == ("model_switched", request_id) and text == ANSWER


def test_saved_switch_of_a_spare_does_not_inherit_its_settings_models_retry_after(scenario, monkeypatch):
    """The work's own model is also the configured spare, and its 503 asks for 120 seconds. An earlier wait card had
    switched that spare to another connection's model: the walk sends there at once and asks the delayed one no more."""
    from ouroboros.failure_classification import retry_after_remaining
    from tests.test_unknown_fallback_first import _redial_clock

    rows, sent_at = {"alternative": (503, _error(503), {"Retry-After": "120"})}, []
    _redial_clock(monkeypatch, SimpleNamespace(chat=None))
    now = loop_transport.time.monotonic

    def at_wire(_request, post):
        sent_at.append(now())
        rows.pop(post.model, None)  # a second request of the delayed model would be answered, and so be seen here

    sent, waits, text, usage = scenario(rows, explicit_model=FALLBACK, fallback=FALLBACK, on_post=at_wire,
                                        prior_switch=NAMED, switch_role="fallback:0")
    assert [(post.model, post.origin, post.status) for post in sent] == [
        ("alternative", "model.invalid", 503), ("work-model", "named.invalid", 200)]
    refused, answered = usage["llm_call_refs"]
    assert refused["round_id"] == answered["round_id"] and retry_after_remaining(refused) == pytest.approx(120)
    assert sent_at == [0, 0] and not waits and text == ANSWER


@pytest.mark.parametrize("status", [401, 402], ids=["pending-auth", "place-billing"])
def test_fallback_output_limit_retires_earlier_key_refusal(scenario, status):
    rows = {"primary": (status, _error(status)), "alternative": (200, _result("alternative", content="", finish="length"))}
    informed = []

    def next_reply(request, post):
        if post.model == "alternative":
            rows.pop("alternative", None)
            informed.append("previous reply on its length limit" in body_text(json.loads(request.content)))

    sent, waits, text, usage = scenario(rows, place_work=status == 402, on_post=next_reply,
                                       fallback=f"{FALLBACK},{NAMED}")
    assert [(post.model, post.origin, post.status) for post in sent] == [
        ("primary", "model.invalid", status), ("alternative", "model.invalid", 200), ("alternative", "model.invalid", 200)]
    assert informed == [False, True] and not waits and not usage.get("resource_refusal") and text == ANSWER


def test_wait_card_retry_keeps_hold_with_a_prior_switch(scenario, choose_wait_card, tmp_path):
    request_id = choose_wait_card("retry")
    rows = {"work-model": (401, _error(401))}

    def recover_after_first_post(_request, post):
        if post.status == 401:
            rows.pop("work-model")
        else:
            assert model_wait.current_model_wait().tool_context.route_wait_on_primary

    sent, waits, text, _usage = scenario(rows, prior_switch=NAMED, fallback=FALLBACK, wait_primary=True,
                                        real_wait=True, on_post=recover_after_first_post)
    assert text == ANSWER and len(waits) == 1
    assert [(post.model, post.status) for post in sent] == [("work-model", 401), ("work-model", 200)]
    row, = load_task_result(tmp_path, TASK, strict=True)["model_waits"].values()
    assert (row["resolution"], row["applied_request_id"]) == ("retry_requested", request_id)


def test_permitted_fallback_settings_edit_wakes_its_own_key_wait(scenario, monkeypatch, tmp_path):
    watch, observed = route_choice.wait_watch_change, []

    def edit_and_poll(waiter, state, **watch_options):
        waiting, = waiter.read_rows().values()
        assert (waiting["role"], waiting["model"]) == ("fallback:0", FALLBACK)
        saved_settings(monkeypatch, None, OUROBOROS_MODEL_FALLBACKS=NAMED)
        changed = watch(waiter, state, **watch_options)
        observed.append(changed)
        if not changed[0]:
            waiter.owner_control = lambda: "cancelled"
        return changed

    monkeypatch.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0)
    monkeypatch.setattr(route_choice, "wait_watch_change", edit_and_poll)
    sent, waits, text, _usage = scenario({"primary": (400, _error("invalid_request_error")), "alternative": (401, _error(401))},
                                        fallback=FALLBACK, wait_primary=True, real_wait=True)
    assert observed == [(route_choice.ROUTE_MOVED_WAKE, None)] and text == ANSWER
    assert [(post.model, post.status) for post in sent] == [("primary", 400), ("alternative", 401), ("primary", 400), ("work-model", 200)]
    row, = load_task_result(tmp_path, TASK, strict=True)["model_waits"].values()
    assert len(waits) == 1 and waits[0][4:] == (False, 2) and row["resolution"] == route_choice.ROUTE_MOVED_WAKE


def test_persistent_fallback_switch_waits_for_its_choice_before_sending(scenario, monkeypatch, tmp_path):
    """The card's own save cannot restart Main while the switch letter is still undelivered."""
    from ouroboros import owner_mailbox
    from ouroboros.gateway import task_model_wait as card
    from supervisor import queue as supervisor_queue

    watch = route_choice.wait_watch_change
    request_id = "persistent-fallback-switch"
    press, replies, selected_posts = {}, [], []

    def persisted_routes():
        saved = json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))
        return saved["OUROBOROS_MODEL"], saved["OUROBOROS_MODEL_FALLBACKS"]

    def interleave(waiter, state, **watch_options):
        assert len(replies) < 2, "The exact repeat delivered the letter; the wait should apply it"
        waiting, = waiter.read_rows().values()
        assert (waiting["state"], waiting["role"], waiting["model"], waiting["refusal_code"]) == (
            "waiting", "fallback:0", FALLBACK, API_KEY_AUTH)
        assert waiting["refusal_words"] == "Synthetic provider refusal", "the card says the refusal itself, not only its kind"
        if not replies:
            assert persisted_routes() == (PRIMARY, FALLBACK)
            press.update(request_id=request_id, decision_id=f"model_wait:{TASK}:{waiting['wait_id']}",
                         revision=waiting["revision"], action="switch", model=NAMED,
                         use_local=False, credential_profile_id="", persist_role=True)
            # Keep the save/claim real, but leave this first mailbox write undelivered until the next poll.
            with monkeypatch.context() as undelivered:
                undelivered.setattr(owner_mailbox, "write_owner_message", lambda *_args, **_kwargs: False)
                status, reply = asyncio.run(card.answer_model_wait_decision(tmp_path, press))
            assert (status, reply.get("reason_code"), reply.get("saved"), reply.get("applied")) == (
                503, "mailbox_write_failed", True, False), reply
            assert persisted_routes() == (PRIMARY, NAMED)
        else:
            assert waiting["saved_request_id"] == waiting["pending_action"]["request_id"] == request_id
            assert not waiting.get("applied_request_id")
            assert not owner_mailbox.drain_owner_entries(tmp_path, TASK, set(), kinds={owner_mailbox.KIND_MODEL_WAIT})
            status, reply = asyncio.run(card.answer_model_wait_decision(tmp_path, press))
            assert (status, reply.get("duplicate"), reply.get("saved"), reply.get("applied")) == (200, True, True, False), reply
        replies.append(reply)
        change = watch(waiter, state, **watch_options)
        if len(replies) == 1:
            assert change == (route_choice.ROUTE_MOVED_WAKE, None), "The save must be visible to the passive watcher"
        return change

    def observe_post(request, post):
        if post.model == "work-model":
            row, = load_task_result(tmp_path, TASK, strict=True)["model_waits"].values()
            selected_posts.append((request.headers.get("authorization"), row["state"], row.get("resolution"),
                                   row.get("applied_request_id"), row.get("saved_request_id")))

    monkeypatch.setattr(card, "_live_task", lambda _id: {"id": TASK, "_attempt": 1})
    monkeypatch.setattr(supervisor_queue, "_task_drive_for_task", lambda *_args: tmp_path)
    monkeypatch.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0)
    monkeypatch.setattr(route_choice, "wait_watch_change", interleave)
    sent, waits, text, _usage = scenario({"primary": (400, _error("invalid_request_error")), "alternative": (401, _error(401))},
                                        fallback=FALLBACK, real_wait=True, on_post=observe_post)
    assert [(post.model, post.origin, post.status) for post in sent] == [
        ("primary", "model.invalid", 400), ("alternative", "model.invalid", 401), ("work-model", "named.invalid", 200)]
    assert len(waits) == 1 and waits[0][:3] == (API_KEY_AUTH, FALLBACK, "fallback:0") and waits[0][3] and waits[0][-1] == 2
    assert len(replies) == 2 and text == ANSWER
    assert selected_posts == [("Bearer synthetic-named-key", "resolved", "model_switched", request_id, request_id)]
    assert persisted_routes() == (PRIMARY, NAMED)


def test_partial_billing_on_permitted_fallback_keeps_its_own_failure(scenario, monkeypatch):
    from ouroboros import primary_route_observation

    original, failures = primary_route_observation.record_round_route_result, []

    def record(call, role, *, accepted, own_call):
        if call.active_model == FALLBACK:
            failures.append(call.accumulated_usage["_last_llm_failure"].copy())
        return original(call, role, accepted=accepted, own_call=own_call)

    monkeypatch.setattr(primary_route_observation, "record_round_route_result", record)
    body = _result("alternative", content="partial work", finish="error",
                   usage={"prompt_tokens": 10, "completion_tokens": 2}, **_error(402))
    sent, waits, text, usage = scenario({"primary": (400, _error("invalid_request_error")), "alternative": (200, body)},
                                        fallback=f"{FALLBACK},{NAMED}", wait_primary=True)
    assert not waits and text == ANSWER and not usage.get("resource_refusal")
    assert [(post.model, post.status) for post in sent] == [("primary", 400), ("alternative", 200), ("work-model", 200)]
    failure, = failures
    assert failure["failure_code"] == "provider_body_error" and failure["connection_refusal_unproven"] is True


@pytest.mark.parametrize("status, code, expected, deferred", [
    (401, 401, API_KEY_AUTH, False), (402, 402, API_KEY_BILLING, False),
    (200, 401, API_KEY_AUTH, False), (200, 402, API_KEY_BILLING, True),
])
def test_retries_the_confirmed_refusal_only_after_the_configured_walk(scenario, status, code, expected, deferred):
    rows = {"primary": (status, _error(code)), **({"alternative": (401, _error(401))} if deferred else {})}

    def retry(_owner, values):
        rows.pop("primary")  # the key is fixed only when the owner asks to try again
        return values

    sent, waits, text, usage = scenario(rows, fallback=FALLBACK if deferred else "", on_wait=retry)
    assert text == ANSWER
    assert sent == [Post("primary", "model.invalid", "solve", status, False),
                    *([Post("alternative", "model.invalid", "configured alternative", 401, False)] if deferred else []),
                    Post("primary", "model.invalid", "solve", 200, not deferred)]
    assert len(waits) == 1 and waits[0][:3] == (expected, PRIMARY, "main")
    assert waits[0][3] and waits[0][4:] == (deferred, len(sent) - 1)
    assert not usage.get("resource_refusal")


def test_a_healthy_fallback_does_not_open_the_primarys_wait(scenario):
    sent, waits, text, _usage = scenario({"primary": (401, _error(401))}, fallback=FALLBACK)
    assert not waits and sent == [Post("primary", "model.invalid", "solve", 401, False),
                                   Post("alternative", "model.invalid", "configured alternative", 200, False)]
    assert text == ANSWER


def test_switching_a_works_own_model_does_not_reenter_main(scenario):
    def switch(owner, values):
        owner.overrides["lead"] = {"model": FALLBACK, "use_local": False, "model_account_override": ""}
        return {**values, **owner.overrides["lead"]}

    sent, waits, text, _usage = scenario({"work-model": (401, _error(401))}, explicit_model=NAMED, on_wait=switch)
    assert sent == [Post("work-model", "named.invalid", "solve", 401, False),
                    Post("alternative", "model.invalid", "solve", 200, True)] and text == ANSWER
    assert len(waits) == 1 and waits[0][:3] == (API_KEY_AUTH, NAMED, "lead")


@pytest.mark.parametrize("carrier, code, reason", [
    pytest.param("body", "invalid_api_key", API_KEY_AUTH, id="unnumbered-auth"),
    pytest.param("body", "insufficient_quota", API_KEY_BILLING, id="unnumbered-billing"),
    pytest.param("http", "authentication_error", API_KEY_AUTH, id="http-400"),
    pytest.param("numbered-body", "invalid_api_key", API_KEY_AUTH, id="http-200-body-400"),
    pytest.param("sse", "authentication_error", API_KEY_AUTH, id="sse-400"),
])
def test_typed_refusal_reaches_wait_and_the_named_accounts_row(scenario, tmp_path, carrier, code, reason):
    from ouroboros import provider_connections as connections, route_health

    status, streamed = (400 if carrier == "http" else 200), carrier == "sse"
    refusal_status = None if carrier == "body" else 400
    body = _error(code) if refusal_status is None else _error(400, type=code)
    rows = {"work-model": (status, sse(body) if streamed else body)}
    accounts = [{"id": connections.connection_id("openai-compatible", name)} for name in ("", "named")]

    def retry(_owner, values):
        default, named = route_health.attach_connection_refusals(accounts, tmp_path)
        assert "refusal_episode" not in default
        episode = named["refusal_episode"]
        assert episode["connection_revision"] == route_health.live_connection_revision_key(NAMED)
        assert (episode["status_code"], episode["code"], episode["count"]) == (refusal_status, code, 1)
        rows.pop("work-model")
        return values

    sent, waits, text, _usage = scenario(rows, explicit_model=NAMED, on_wait=retry, stream=streamed)
    assert sent == [Post("work-model", "named.invalid", "solve", status, streamed),
                    Post("work-model", "named.invalid", "solve", 200, True)] and text == ANSWER
    assert len(waits) == 1 and waits[0][:3] == (reason, NAMED, "lead") and waits[0][4:] == (False, 1)
    assert route_health.attach_connection_refusals(accounts, tmp_path) == accounts


@pytest.mark.parametrize("body", [
    pytest.param(_error(400, type="invalid_request_error", param="fixture_field"), id="request-not-key"),
    pytest.param(_error(422, type="authentication_error"), id="contradictory-status"),
    pytest.param({**_error(400, type="invalid_api_key"), "usage": {"prompt_tokens": 10, "completion_tokens": 0}},
                 id="prior-work"),
])
def test_unproven_http_400_auth_does_not_open_an_accounts_episode(scenario, tmp_path, body):
    sent, waits, _text, _usage = scenario({"work-model": (400, body)}, explicit_model=NAMED, fallback=FALLBACK)
    assert not waits and sent[0] == Post("work-model", "named.invalid", "solve", 400, False)
    # A successful fallback on the default key cannot clear an episode in the named row.
    assert active_connection_refusal(tmp_path, "openai-compatible", "named") is None


@pytest.mark.parametrize("status, fields", [(401, {}), (403, {}), (403, {"type": "invalid_api_key"})],
                         ids=["unauthorized", "bare-forbidden", "typed-forbidden"])
def test_explicit_primary_wait_does_not_try_even_a_healthy_fallback(scenario, status, fields):
    rows = {"primary": (status, _error(status, **fields))}

    def retry(_owner, values):
        rows.pop("primary")
        return values

    sent, waits, text, _usage = scenario(rows, fallback=FALLBACK, wait_primary=True, on_wait=retry)
    assert sent == [Post("primary", "model.invalid", "solve", status, False),
                    Post("primary", "model.invalid", "solve", 200, True)] and text == ANSWER
    assert len(waits) == 1 and waits[0][4:] == (False, 1)


def test_an_exact_api_childs_explicit_primary_wait_keeps_its_own_refusal(scenario):
    rows = {"primary": (401, _error(401))}

    def retry(_owner, values):
        rows.pop("primary")
        return values

    sent, waits, text, _usage = scenario(rows, fallback=FALLBACK, wait_primary=True, exact=True, on_wait=retry)
    assert [(post.model, post.purpose, post.status) for post in sent] == [("primary", "solve", 401), ("primary", "solve", 200)]
    assert text == ANSWER and len(waits) == 1
    # Its exact route reads no API key of its own; the declared hold keeps the sign-in class, never a fallback.
    assert waits[0][:2] == ("", PRIMARY) and waits[0][4:] == (False, 1)


@pytest.mark.parametrize("fallback", ["", FALLBACK], ids=["no-fallback", "held-fallback"])
@pytest.mark.parametrize("status, body, exact, transport_reason", [
    pytest.param(401, _error(401), False, API_KEY_AUTH, id="key-auth"),
    pytest.param(401, _error(401), True, "", id="ordinary-auth-on-exact-route"),
    pytest.param(402, _error(402), False, API_KEY_BILLING, id="key-billing"),
    pytest.param(402, _error(402), True, "", id="caller-only-quota-on-exact-route"),
    pytest.param(400, _error("error", message="Your credit balance is too low"), False, "", id="caller-only-quota-from-byok"),
])
def test_place_primary_wait_keeps_auth_but_never_parks_on_billing(scenario, status, body, exact, transport_reason, fallback):
    rows = {"primary": (status, body)}

    def retry(_owner, values):
        rows.pop("primary")
        return values

    auth = status == 401
    sent, waits, text, usage = scenario(rows, place_work=True, exact=exact, wait_primary=True, fallback=fallback,
                                       on_wait=retry if auth else None)
    assert sent == [Post("primary", "model.invalid", "solve", status, False), *([
        Post("primary", "model.invalid", "solve", 200, True)] if auth else [])]
    if auth:
        assert text == ANSWER and len(waits) == 1 and waits[0][:3] == (transport_reason, PRIMARY, "main")
        assert waits[0][3] and waits[0][4:] == (False, 1)
    else:
        refusal = usage["resource_refusal"]
        assert not waits and ANSWER not in text
        assert (refusal["reason"], refusal["transport_reason"], refusal["owner_wait"]) == (
            transport_reason or "quota", transport_reason, "not_allowed")
        assert refusal["physical_attempt_id"] and refusal["temporary"] is True


@pytest.mark.parametrize("fallback_status", [403, 401], ids=["untyped-forbidden", "confirmed-auth"])
def test_a_permitted_fallback_does_not_borrow_the_primarys_held_reason(scenario, fallback_status):
    rows = {"primary": (400, _error("invalid_request_error")), "alternative": (fallback_status, _error(fallback_status))}

    def retry(_owner, values):
        rows.pop("alternative")
        return values

    auth = fallback_status == 401
    sent, waits, text, _usage = scenario(rows, fallback=FALLBACK, wait_primary=True, on_wait=retry if auth else None)
    assert sent[:2] == [Post("primary", "model.invalid", "solve", 400, False),
                       Post("alternative", "model.invalid", "configured alternative", fallback_status, False)]
    if auth:
        assert text == ANSWER and len(sent) == 3 and (sent[2].model, sent[2].status) == ("alternative", 200)
        assert len(waits) == 1 and waits[0][:3] == (API_KEY_AUTH, FALLBACK, "fallback:0") and waits[0][4:] == (False, 2)
    else:
        assert len(sent) == 2 and not waits and ANSWER not in text


@pytest.mark.parametrize("fallback", ["", FALLBACK], ids=["add-fallback", "replace-fallback"])
def test_editing_only_fallback_does_not_wake_a_held_place_primary(scenario, tmp_path, monkeypatch, fallback):
    from ouroboros.task_results import load_task_result

    watch, observed, posts = route_choice.wait_watch_change, [], []
    first = Post("primary", "model.invalid", "solve", 401, False)

    def record_post(_request, post):
        posts.append(post)
        assert posts == [first], "Editing only the fallback bought a new request"

    def edit_and_poll(waiter, state, **watch_options):
        saved_settings(monkeypatch, None, OUROBOROS_MODEL_FALLBACKS=NAMED)
        assert config.runtime_setting("OUROBOROS_MODEL_FALLBACKS") == NAMED
        waiting, = waiter.read_rows().values()
        assert (waiting["state"], waiting["model"], waiting["refusal_code"]) == ("waiting", PRIMARY, API_KEY_AUTH)
        observed.append(watch(waiter, state, **watch_options))
        if not observed[-1][0]:  # stop only while the call is still held
            waiter.owner_control = lambda: "cancelled"
        return observed[-1]

    monkeypatch.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0)
    monkeypatch.setattr(route_choice, "wait_watch_change", edit_and_poll)
    with pytest.raises(model_wait.ModelWaitInterrupted) as stop:
        scenario({"primary": (401, _error(401))}, fallback=fallback, wait_primary=True, place_work=True, real_wait=True,
                 on_post=record_post)
    assert stop.value.control_reason == "cancelled" and observed == [("", None)] and posts == [first]
    row, = load_task_result(tmp_path, TASK, strict=True)["model_waits"].values()
    assert (row["state"], row["resolution"]) == ("resolved", "cancelled")
    assert usage_accounting.usage_breakdown(tmp_path, task_id=TASK)["physical_calls"] == 1


def test_place_can_still_wait_if_its_last_allowed_alternative_is_removed_in_flight(scenario, monkeypatch):
    rows = {"primary": (401, _error(401))}

    def remove_fallback(_request, post):
        if post.status == 401:
            saved_settings(monkeypatch, None, OUROBOROS_MODEL_FALLBACKS="")

    def retry(_owner, values):
        rows.pop("primary")
        return values

    sent, waits, text, _usage = scenario(rows, fallback=FALLBACK, place_work=True, on_post=remove_fallback, on_wait=retry)
    assert sent == [Post("primary", "model.invalid", "solve", 401, False),
                    Post("primary", "model.invalid", "solve", 200, False)] and text == ANSWER
    assert len(waits) == 1 and waits[0][:3] == (API_KEY_AUTH, PRIMARY, "main") and waits[0][4:] == (True, 1)


def test_recv_key_refusal_cannot_park_over_an_unknown_fallback(scenario):
    sent, waits, text, usage = scenario({"primary": (401, _error(401)), "alternative": (None, None)},
                                       fallback=FALLBACK, stop_transport_recovery=True)
    assert sent == [Post("primary", "model.invalid", "solve", 401, False),
                    Post("alternative", "model.invalid", "configured alternative", None, False)]
    assert not waits and ANSWER not in text
    assert usage["_pending_transport_outcome"]["model"] == FALLBACK


def test_received_body_refusal_cannot_hide_an_earlier_unknown_physical_send(tmp_path, monkeypatch):
    from ouroboros.llm_observability import SendRefusals
    from ouroboros.transport_custody import track_physical_attempts

    saved_settings(monkeypatch, tmp_path, TOTAL_BUDGET=100)
    tracker = SendRefusals(None, tmp_path, None, {})
    request = usage_accounting.AttemptRequest(model=PRIMARY, provider="openai-compatible", reservation_usd=1.0,
                                              drive_root=tmp_path, task_id=TASK, root_task_id=TASK)

    def lost():
        raise httpx.ReadError("Synthetic lost provider reply")

    with track_physical_attempts(tracker), usage_accounting.usage_scope(
            usage_accounting.UsageScope(drive_root=tmp_path, task_id=TASK, root_task_id=TASK)):
        with pytest.raises(httpx.ReadError) as unreceived:
            usage_accounting.execute_physical_attempt(request, lost)
        usage_accounting.execute_physical_attempt(request, lambda: _error(401))
        caught = usage_accounting.last_physical_attempt_capture()
    assert unreceived.value.physical_attempt_capture.state == "unresolved"
    assert caught.attempt_id != unreceived.value.physical_attempt_capture.attempt_id
    only_refusal = SendRefusals(None, tmp_path, None, {})
    only_refusal.returned_body_refusal(caught, _error(401))
    usage = {"ledger_attempt_ids": [caught.attempt_id]}
    assert only_refusal.api_key_refusal(usage=usage) is not None
    assert tracker.api_key_refusal(usage=usage) is None


def test_body_refusal_from_named_key_is_not_usable_on_the_default_connection():
    from ouroboros.failure_classification import confirmed_api_key_refusal
    from ouroboros.route_health import ApiKeyBodyRefusal

    model = "anthropic::claude-fixture"
    named = "anthropic@named::claude-fixture"
    capture = usage_accounting.PhysicalAttemptCapture("refused-send", named, "anthropic", "settled", "canonical_json_v1")
    error = ApiKeyBodyRefusal.from_received(capture, _error(401))
    assert error is not None and confirmed_api_key_refusal(error, model=named, use_local=False) == API_KEY_AUTH
    assert not confirmed_api_key_refusal(error, model=model, use_local=False)


@pytest.mark.parametrize("status, codes, qwencloud, expected", [
    (429, ["insufficient_quota"], False, API_KEY_BILLING),  # a generic compatible key's billing code
    (429, ["insufficient_quota"], True, ""),  # the same code is QwenCloud's token rate (qwencloud.py)
    (400, ["Arrearage"], True, API_KEY_BILLING), (400, ["Arrearage"], False, ""),
    (None, ["invalid_api_key"], False, API_KEY_AUTH), (None, ["insufficient_quota"], False, API_KEY_BILLING),
    (None, ["server_error"], False, ""), (402, ["openrouter_in_flight_budget"], False, ""),
    (429, ["rate_limit_exceeded"], False, ""), (429, [], False, ""),
])
def test_key_reading_follows_the_failed_sends_own_binding(status, codes, qwencloud, expected):
    assert api_key_refusal_reason(status, codes, provider="openai-compatible", qwencloud=qwencloud) == expected


@pytest.mark.parametrize("body, qwencloud, expected", [
    (_error(429, type="insufficient_quota"), False, API_KEY_BILLING), (_error(429, type="insufficient_quota"), True, None),
    (_error(400, type="Arrearage"), True, API_KEY_BILLING), (_error(400, type="Arrearage"), False, None),
    (_error(402, type="Arrearage"), True, API_KEY_BILLING), (_error(402, type="Arrearage"), False, API_KEY_BILLING),
])
def test_a_returned_body_reads_by_its_own_sends_binding(tmp_path, body, qwencloud, expected):
    from ouroboros.failure_classification import confirmed_api_key_refusal
    from ouroboros.llm_observability import SendRefusals

    capture = usage_accounting.PhysicalAttemptCapture("refused-send", PRIMARY, "openai-compatible", "settled", "canonical_json_v1")
    tracker = SendRefusals(None, tmp_path, None, {})
    tracker.returned_body_refusal(capture, body)
    lane = {"code": body["error"]["code"], **({"qwencloud": True} if qwencloud else {})}  # the compatible lane's own stamp
    refusal = tracker.api_key_refusal(usage={"ledger_attempt_ids": [capture.attempt_id], "provider_error": lane})
    assert (refusal and confirmed_api_key_refusal(refusal, model=PRIMARY, use_local=False)) == expected
    if refusal:
        from ouroboros.loop_llm_call import classify_llm_exception

        # A deferred wait reaches the same diagnostic path as a raised status.
        refusal.task_resource_wait_reason = expected
        verdict = classify_llm_exception(refusal)
        assert (verdict.kind, verdict.retry_same_request, verdict.status_code) == ("quota_exhausted", False, lane["code"])
        assert verdict.provider_code == ("Arrearage" if qwencloud else "")


_USAGE_FRAME = {"id": "chat-test", "object": "chat.completion.chunk", "choices": [],
                "usage": {"prompt_tokens": 10, "completion_tokens": 0}}
_OUTPUT_FRAME = {"id": "chat-test", "object": "chat.completion.chunk",
                 "choices": [{"index": 0, "delta": {"content": "partial"}}]}


def test_a_held_place_cannot_wait_on_auth_after_partial_output(scenario):
    sent, waits, _text, usage = scenario({"primary": (200, sse(_OUTPUT_FRAME, _error(401)))}, fallback=FALLBACK,
                                        wait_primary=True, place_work=True, stream=True, stop_transport_recovery=True)
    assert sent == [Post("primary", "model.invalid", "solve", 200, True)] and not waits
    assert not usage.get("resource_refusal")


def _stream(*frames):
    data = b"".join(b"data: " + json.dumps(frame).encode() + b"\n\n" for frame in frames)
    return SimpleNamespace(headers={}, close=lambda: None, iter_bytes=lambda: iter([data]),
                           iter_content=lambda **_kwargs: iter([data]))


@pytest.mark.parametrize("first, held", [(_USAGE_FRAME, True), (_OUTPUT_FRAME, True), (_OUTPUT_FRAME, False)],
                         ids=["earlier-usage-held", "earlier-output-held", "earlier-output-auto"])
def test_partial_billing_stream_keeps_primary_choice_without_a_replay(scenario, tmp_path, first, held):
    frame = {**_error(402), "usage": {"prompt_tokens": 0, "completion_tokens": 0}}
    sent, waits, text, usage = scenario({"primary": (200, sse(first, frame))}, fallback=FALLBACK,
                                       wait_primary=held, stream=True)
    assert not waits
    assert sent == [Post("primary", "model.invalid", "solve", 200, True), *([] if held else [
        Post("alternative", "model.invalid", "configured alternative", 200, True)])]
    assert (text == ANSWER) is not held
    assert not usage.get("terminal_connection_refusal")
    assert active_connection_refusal(tmp_path, "openai-compatible") is None


@pytest.mark.parametrize("held", [True, False], ids=["held", "auto"])
@pytest.mark.parametrize("status, body, streamed, kind", [
    pytest.param(402, {**_error(402), "usage": {"prompt_tokens": 10, "completion_tokens": 0}}, False,
                 "quota_exhausted", id="raised-http-usage"),
    pytest.param(402, {**_error(402), "total_cost_usd": 0.01}, False, "quota_exhausted", id="raised-http-bill"),
    pytest.param(200, sse(_OUTPUT_FRAME, _error("invalid_api_key")), True, "auth_error", id="unnumbered-sse-auth"),
    pytest.param(400, {**_error(400, type="authentication_error"), "total_cost_usd": 0.01}, False,
                 "auth_error", id="http-400-auth-after-bill"),
    pytest.param(200, sse(_OUTPUT_FRAME, _error(400, type="authentication_error")), True,
                 "auth_error", id="sse-400-auth-after-output"),
])
def test_work_before_raised_access_refusal_blocks_replay_not_auto_fallback(scenario, tmp_path, held, status, body, streamed, kind):
    sent, waits, text, usage = scenario({"primary": (status, body)}, fallback=FALLBACK, wait_primary=held, stream=streamed)
    assert not waits and not usage.get("resource_refusal")
    assert sent == [Post("primary", "model.invalid", "solve", status, streamed), *([] if held else [
        Post("alternative", "model.invalid", "configured alternative", 200, streamed)])]
    assert (text == ANSWER) is not held
    if held:
        assert usage["_last_llm_failure"]["failure_code"] == kind
        assert usage["_last_llm_failure"]["connection_refusal_unproven"] is True
    assert not usage.get("terminal_connection_refusal")
    assert active_connection_refusal(tmp_path, "openai-compatible") is None


@pytest.mark.parametrize("metadata", [True, False], ids=["typed", "tos"])
@pytest.mark.parametrize("mode", ["held", "auto", "fallback-fails"])
def test_stream_policy_stop_never_opens_key_recovery_or_recaps_on_that_route(scenario, tmp_path, metadata, mode):
    _check_policy_stop(scenario, tmp_path, metadata, mode, "sse")


@pytest.mark.parametrize("metadata", [True, False], ids=["typed", "tos"])
@pytest.mark.parametrize("carrier", ["http-status", "http-body"])
@pytest.mark.parametrize("mode", ["held", "auto", "fallback-fails"])
def test_http_policy_stop_never_opens_key_recovery_or_recaps_on_that_route(scenario, tmp_path, metadata, mode, carrier):
    _check_policy_stop(scenario, tmp_path, metadata, mode, carrier)


def _check_policy_stop(scenario, tmp_path, metadata, mode, carrier):
    streamed = carrier == "sse"
    status = 403 if carrier == "http-status" else 200
    marker = "synthetic-private-policy-text"
    words = marker if metadata else f"Request prohibited due to a violation of provider terms of service: {marker}"
    frame = _error(403, message=words, type="authentication_error",
                   metadata={"error_type": "content_policy_violation"} if metadata else {})
    rows = {"primary": (status, sse(frame) if streamed else frame)}
    if mode == "fallback-fails":
        rows["alternative"] = (400, _error("invalid_request_error"))
    episodes_at_fallback = []

    def read_before_fallback(request, post):
        if post.model == "alternative":
            episodes_at_fallback.append(active_connection_refusal(tmp_path, "openai-compatible"))
            assert marker not in body_text(json.loads(request.content))

    sent, waits, text, usage = scenario(rows, fallback=FALLBACK, wait_primary=mode == "held", stream=streamed,
                                       on_post=read_before_fallback)
    assert not waits and not usage.get("resource_refusal") and not usage.get("terminal_connection_refusal")
    assert active_connection_refusal(tmp_path, "openai-compatible") is None
    assert [(post.model, post.status, post.streamed) for post in sent] == [("primary", status, streamed), *(
        [] if mode == "held" else [("alternative", 400 if mode == "fallback-fails" else 200, streamed)])]
    assert episodes_at_fallback == ([] if mode == "held" else [None])
    status_key = "provider_body_status_code" if carrier == "http-body" else "status_code"
    failure, = (row for row in usage["llm_call_refs"] if row.get(status_key) == 403)
    assert failure["failure_code"] == "content_filter"
    assert failure.get("stream_403_display_kind") == ("content_filter" if streamed else None)
    assert (text == ANSWER) is (mode == "auto")
    assert marker not in json.dumps([failure, text, usage.get("terminal_provider_notice")])
    if mode == "held":
        assert usage["terminal_provider_cause"] == "content_filter"
        if streamed:
            assert "The provider's content filter stopped this request." in usage["terminal_provider_notice"]
        else:
            assert "content filter" in usage["terminal_provider_notice"]


def test_primary_billing_stream_without_work_still_offers_one_retry(scenario):
    rows = {"primary": (200, sse(_error(402)))}

    def retry(_owner, values):
        rows.pop("primary")
        return values

    sent, waits, text, _usage = scenario(rows, fallback=FALLBACK, wait_primary=True, stream=True, on_wait=retry)
    assert sent == [Post("primary", "model.invalid", "solve", 200, True)] * 2 and text == ANSWER
    assert len(waits) == 1 and waits[0][:2] == (API_KEY_BILLING, PRIMARY) and waits[0][4:] == (False, 1)


@pytest.mark.parametrize("held", [True, False], ids=["held", "auto"])
def test_partial_billing_body_keeps_primary_choice_without_a_replay(scenario, tmp_path, held):
    body = _result("primary", content="partial work", finish="error",
                   usage={"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}, **_error(402))
    sent, waits, text, usage = scenario({"primary": (200, body)}, fallback=FALLBACK, wait_primary=held)
    assert not waits
    assert sent == [Post("primary", "model.invalid", "solve", 200, False), *([] if held else [
        Post("alternative", "model.invalid", "configured alternative", 200, False)])]
    assert (text == ANSWER) is not held
    assert not usage.get("terminal_connection_refusal")
    assert active_connection_refusal(tmp_path, "openai-compatible") is None


def test_ordinary_rate_limit_walks_after_inline_retries(scenario, monkeypatch):
    monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", lambda *_a, **_kw: True)
    sent, waits, text, _usage = scenario({"primary": (429, _error(429, type="rate_limit_error"))}, fallback=FALLBACK)
    assert not waits and text == ANSWER
    assert len(sent) >= 3 and sent[:-1] == [Post("primary", "model.invalid", "solve", 429, False)] * (len(sent) - 1)
    assert sent[-1] == Post("alternative", "model.invalid", "configured alternative", 200, False)


@pytest.mark.parametrize("status", [429, 200], ids=["raised", "returned"])
@pytest.mark.parametrize("qwen", [False, True], ids=["generic", "qwencloud"])
def test_same_quota_answer_reaches_health_and_wait_by_the_sent_profile(scenario, tmp_path, monkeypatch, status, qwen):
    rows = {"work-model": (status, _error(429, type="insufficient_quota"))}
    health = []
    monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", lambda *_a, **_kw: True)

    def after_send(_request, _post):
        if "work-model" in rows:
            rows.pop("work-model")  # recovery is possible, but only a true rate limit can retry by itself
        else:
            health.append(active_connection_refusal(tmp_path, "openai-compatible", "named"))

    sent, waits, text, _usage = scenario(rows, explicit_model=NAMED, named_profile="qwencloud" if qwen else "",
                                       on_post=after_send, on_wait=None if qwen else lambda _owner, values: values)
    assert len(sent) == 2 and {post.model for post in sent} == {"work-model"} and text == ANSWER
    assert len(health) == 1
    if qwen:
        assert not waits
        assert health[0] is None
    else:
        assert len(waits) == 1 and waits[0][:3] == (API_KEY_BILLING, NAMED, "lead")
        assert health[0]["status_code"] == 429 and health[0]["code"] == "insufficient_quota"


def _write_recorded_settings(document):
    from ouroboros import provider_connections as connections
    from ouroboros.utils import write_text_atomic

    path = config.SETTINGS_PATH
    before = json.loads(path.read_text("utf-8"))
    plan = connections.plan_connection_revisions(connections.settings_snapshot(), before, document)
    write_text_atomic(path, config.serialize_settings(document))
    connections.record_connection_revisions(document, plan["after"])


@pytest.mark.parametrize("status, replace_key", [(402, True), (403, True), (403, False)])
def test_key_limit_on_acting_route_after_fallback_retry(scenario, choose_wait_card, status, replace_key):
    choose_wait_card("retry", role="fallback:0")
    rows = {"primary": (status, _error(status, metadata={"limit_source": "openrouter_key_limit"})),
            "alternative": (401, _error(401))}
    sent_keys = []

    def save_key(path, key="original"):
        document = json.loads(path.read_text("utf-8"))
        document["OUROBOROS_CONNECTIONS"] = [{"kind": "openrouter", "name": "one", "api_key": key}]
        _write_recorded_settings(document)

    def posted(request, post):
        if post.model == "primary":
            sent_keys.append(request.headers["authorization"])
            rows.pop("primary", None)
        elif post.status == 401:
            rows["alternative"] = (403, _error(403))
        elif replace_key:
            save_key(config.SETTINGS_PATH, "replacement")

    sent, waits, text, usage = scenario(rows, primary="openrouter@one::primary", fallback=FALLBACK,
                                        place_work=True, real_wait=True, prepare_settings=save_key, on_post=posted)
    assert len(waits) == 1 and waits[0][0] == API_KEY_AUTH and not usage.get("resource_refusal")
    assert [post.status for post in sent[:3]] == [status, 401, 403]
    assert sent_keys == (["Bearer original", "Bearer replacement"] if replace_key else ["Bearer original"])
    assert (sent[-1].purpose == "recap") == (text == ANSWER) == replace_key


@pytest.mark.parametrize("edit", ["routing", "change-fallback", "add-fallback"])
def test_key_limit_wait_needs_a_new_key_to_retry_automatically(scenario, monkeypatch, edit):
    shared = edit != "routing"
    watch, edits, credentials = route_choice.wait_watch_change, [], []
    replies = {"primary": (200, _error(403, metadata={"limit_source": "openrouter_key_limit"}))}

    def prepare(path):
        document = json.loads(path.read_text("utf-8"))
        document["OUROBOROS_CONNECTIONS"] = [{"kind": "openrouter", "name": "one", "api_key": "original"}]
        _write_recorded_settings(document)

    def edit_and_poll(waiter, state, **kw):
        assert len(edits) < 2, "the new key should have woken the wait"
        document = json.loads(config.SETTINGS_PATH.read_text("utf-8"))
        row, = document["OUROBOROS_CONNECTIONS"]
        if shared and not edits:
            document["OUROBOROS_MODEL_FALLBACKS"] = "openrouter@one::other"
        elif not edits:
            row["provider_routing"] = {"ignore": ["small"]}
        else:
            row["api_key"] = "replacement"
        _write_recorded_settings(document)
        edits.append(watch(waiter, state, **kw))
        return edits[-1]

    def posted(request, post):
        credentials.append(request.headers["authorization"])
        replies.clear()

    monkeypatch.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0)
    monkeypatch.setattr(route_choice, "wait_watch_change", edit_and_poll)
    _, waits, text, _ = scenario(replies, primary="openrouter@one::primary", real_wait=True,
                                 fallback="openrouter@one::alternative" if edit == "change-fallback" else "",
                                 prepare_settings=prepare, on_post=posted)
    assert [wait[0] for wait in waits] == [API_KEY_BILLING] * (2 if shared else 1)
    wake = route_choice.ROUTE_MOVED_WAKE if shared else route_choice.CONNECTION_UPDATED_WAKE
    assert edits == [(wake, None)] * 2  # replacing a shared key changes the fallback too
    assert credentials == ["Bearer original", "Bearer replacement"] and text == ANSWER


@pytest.mark.parametrize("resume", ["repair", "retry", "switch", "owner"])
def test_key_wait_follows_main_across_aliases_of_the_refused_key(scenario, choose_wait_card, monkeypatch, tmp_path, resume):
    from ouroboros import llm_substitution
    from supervisor import queue as supervisor_queue

    first, second, chosen = "openrouter@one::first", "openrouter@two::second", "openrouter@two::chosen"
    notices = []
    monkeypatch.setattr(llm_substitution, "announce_api_connection_refusal",
                        lambda *args, **kw: notices.append(kw["model"]))
    watch, cards, posts = route_choice.wait_watch_change, [], []
    if resume in ("retry", "switch"):
        choose_wait_card(resume, refusal=API_KEY_BILLING, **(
            {"model": chosen, "use_local": False, "credential_profile_id": ""} if resume == "switch" else {}))
    choose = route_choice.wait_watch_change

    def prepare(path):
        document = json.loads(path.read_text("utf-8"))
        document["OUROBOROS_CONNECTIONS"] = [
            {"kind": "openrouter", "name": name, "api_key": "shared"} for name in ("one", "two")]
        _write_recorded_settings(document)

    def poll(waiter, state, **kw):
        card, = (row for row in waiter.read_rows().values() if row["state"] == "waiting")
        cards.append((card["model"], card["connection"], card["wait_id"]))
        assert len(cards) <= 3 and len(posts) == 1
        document = json.loads(config.SETTINGS_PATH.read_text("utf-8"))
        one, two = document["OUROBOROS_CONNECTIONS"]
        if len(cards) == 1:
            document["OUROBOROS_MODEL"] = second
        elif len(cards) == 2:
            assert (state["model"], *cards[-1][:2]) == (second, second, "openrouter@two")
            one["api_key"] = "retired"
        elif resume == "repair":
            two["api_key"] = "replacement"
        elif resume == "owner":
            monkeypatch.setattr(supervisor_queue, "RUNNING", {TASK: {"task": waiter.task, "attempt": 1}})
            monkeypatch.setattr(supervisor_queue, "DRIVE_ROOT", tmp_path)
            monkeypatch.setattr(supervisor_queue, "persist_queue_snapshot", lambda **kw: True)
            owner_model.request(TASK, {"action": "set", "request_id": "choose", "model": chosen})
            return watch(waiter, state, **kw)
        else:
            return choose(waiter, state, **kw)
        _write_recorded_settings(document)
        return watch(waiter, state, **kw)

    monkeypatch.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0)
    monkeypatch.setattr(route_choice, "wait_watch_change", poll)
    rows = {"first": (403, _error(403, metadata={"limit_source": "openrouter_key_limit"}))}
    _, waits, text, usage = scenario(rows, primary=first, real_wait=True, prepare_settings=prepare,
                                     on_post=lambda request, post: posts.append((post.model, request.headers["authorization"])))
    assert cards[0][:2] == (first, "openrouter@one") and cards[1] == cards[2]
    assert notices and set(notices) == {first}  # only the first connection received a refusal
    refusal, answer = usage["llm_call_refs"]
    assert refusal["model"] == first and refusal["refused_key"] and answer["usable_reply"]
    assert waits == [(API_KEY_BILLING, model, "main", refusal["physical_attempt_id"], True, 1) for model in (first, second)]
    target = "chosen" if resume in ("switch", "owner") else "second"
    assert posts == [("first", "Bearer shared"), (target, "Bearer replacement" if resume == "repair" else "Bearer shared")]
    assert text == ANSWER and not usage.get("resource_refusal")


@pytest.mark.parametrize("edit", ["repair", "routing"])
def test_key_wait_observes_alias_edit_before_card_entry(scenario, monkeypatch, edit):
    from ouroboros import llm_substitution

    first, second = "openrouter@one::first", "openrouter@two::second"
    entry, watch = route_choice.wait_watch_entry, route_choice.wait_watch_change
    cards, notices, posts = [], [], []

    def prepare(path):
        document = json.loads(path.read_text("utf-8"))
        document["OUROBOROS_CONNECTIONS"] = [
            {"kind": "openrouter", "name": name, "api_key": "shared"} for name in ("one", "two")]
        _write_recorded_settings(document)

    def enter(waiter, role, model, use_local, **kw):
        if model == second:  # the loop already matched the refused key, the new card has no baseline yet
            document = json.loads(config.SETTINGS_PATH.read_text("utf-8"))
            two = document["OUROBOROS_CONNECTIONS"][1]
            if edit == "repair":
                two["api_key"] = "replacement"
            else:
                two["provider_routing"] = {"ignore": ["small"]}
            _write_recorded_settings(document)
        return entry(waiter, role, model, use_local, **kw)

    def poll(waiter, state, **kw):
        card, = (row for row in waiter.read_rows().values() if row["state"] == "waiting")
        cards.append((card["model"], card["connection"]))
        if len(cards) == 1:
            document = json.loads(config.SETTINGS_PATH.read_text("utf-8"))
            _write_recorded_settings({**document, "OUROBOROS_MODEL": second})
        elif len(cards) == 3 and edit == "routing":
            document = json.loads(config.SETTINGS_PATH.read_text("utf-8"))
            document["OUROBOROS_CONNECTIONS"][1]["api_key"] = "replacement"
            _write_recorded_settings(document)
        elif len(cards) > 2:
            pytest.fail("the replacement key was already saved before this poll")
        return watch(waiter, state, **kw)

    monkeypatch.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0)
    monkeypatch.setattr(route_choice, "wait_watch_entry", enter)
    monkeypatch.setattr(route_choice, "wait_watch_change", poll)
    monkeypatch.setattr(llm_substitution, "announce_api_connection_refusal",
                        lambda *args, **kw: notices.append(kw["model"]))
    rows = {"first": (403, _error(403, metadata={"limit_source": "openrouter_key_limit"}))}
    _, waits, text, usage = scenario(rows, primary=first, real_wait=True, prepare_settings=prepare,
                                     on_post=lambda request, post: posts.append((post.model, request.headers["authorization"])))
    assert cards == [(first, "openrouter@one")] + [(second, "openrouter@two")] * (2 if edit == "routing" else 1)
    assert notices and set(notices) == {first}
    refusal, answer = usage["llm_call_refs"]
    assert refusal["model"] == first and refusal["refused_key"] and answer["model"] == second
    assert waits == [(API_KEY_BILLING, model, "main", refusal["physical_attempt_id"], True, 1) for model in (first, second)]
    assert posts == [("first", "Bearer shared"), ("second", "Bearer replacement")] and text == ANSWER


def test_lost_fallback_keeps_a_partial_key_refusal_until_the_owner_chooses(monkeypatch):
    from ouroboros import loop_routes, route_health
    from ouroboros.llm_routing import resolve_target
    from ouroboros.openrouter_cost import binding_for_target

    model = "openrouter::vendor/primary"
    stamp = route_health._payer("p", binding_for_target(resolve_target(model, api_key_override="fixture")))
    refusal = dict(round_id="work:round:1", physical_attempt_id="p", model=model, provider_body_error=True,
                   refused_key=stamp, ts="2026-10-01")
    lost = dict(round_id="work:round:1", model="lost", physical_attempt_id="q", failure_code="provider_outcome_unknown")
    usage = dict(execution_id="work", llm_call_refs=[refusal, lost])
    ctx = SimpleNamespace(round_idx=1, llm=LLMClient(api_key="fixture"), accumulated_usage=usage, active_model=model,
                          active_use_local=False, messages=[], drive_logs=None, task_id=TASK, emit_progress=None)
    episode, tools = SimpleNamespace(wait_cause="provider_outcome_unknown"), SimpleNamespace(_ctx=SimpleNamespace())
    monkeypatch.setattr(loop, "_continue_unknown_transport", lambda *a, **k: True)

    def skipped():
        return loop._skip_acting_round_call(episode, ctx, tools, active_model=model, active_use_local=False, passive_move=False)

    loop_routes.note_owner_choice(usage, model, False, ts="2026-10-02", kept=loop_routes.FOLLOWED_MOVES_KEY)
    assert skipped() and usage["_last_llm_error_kind"] == "quota_exhausted"
    loop_routes.note_owner_choice(usage, model, False, ts="2026-10-03")
    assert not skipped() and loop._recap_uses_refused_key(ctx)


@pytest.mark.parametrize("switch,chosen,row,expected", [
    (False, "first", "", ["priority", None]),
    (False, "first", "economy", ["priority", "flex"]),
    (False, "second", "economy", [None, "priority"]),
    (False, "legacy", "", [None, None]),
    (False, "legacy-raw", "", [None, None]),
    (True, "first", "", ["priority", None]),
    (True, "second", "", [None, "priority"]),
    (True, "legacy", "", [None, None]),
])
def test_work_fast_at_the_wire_after_a_refusal(scenario, choose_wait_card, monkeypatch, switch, chosen, row, expected):
    """The same provider, two payers. A fallback and a Switch both consult the original choice."""
    from ouroboros.provider_connections import live_connection_account, live_processing_revision

    first, second = "openai::primary", "openai@work::work-model"
    recorded = {"lead": {"source": "main"}, "processing": route_choice.processing_carrier("owner", "fast")}
    sent = []
    for key in ("OPENAI_API_KEY", "OUROBOROS_CONNECTIONS", "OPENAI_BASE_URL", "OPENAI_API_SURFACE",
                "OPENAI_ORG_ID", "OPENAI_PROJECT_ID"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "Authorization: Bearer ignored\naUtHoRiZaTiOn: Bearer duplicate\nX-Trace: kept")

    def prepare(path):
        _write_recorded_settings({**json.loads(path.read_text("utf-8")), "OPENAI_API_KEY": "fixture-first",
            "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {"fallback": [row]},
            "OUROBOROS_CONNECTIONS": [{"kind": "openai", "name": "work", "label": "Work", "api_key": "fixture-second"}]})
        if chosen != "legacy":
            model = second if chosen == "second" else first
            revision = live_connection_account(model) if chosen == "legacy-raw" else live_processing_revision(model)
            assert revision.startswith("api:")
            recorded["processing"] = route_choice.processing_carrier("owner", "fast", [model, False], connection=revision)

    if switch:
        choose_wait_card("switch", model=second, use_local=False, credential_profile_id="")
    posts, waits, text, _usage = scenario(
        {"primary": (401, _error(401))}, primary=first, fallback="" if switch else second,
        recorded=recorded, prepare_settings=prepare, wait_primary=switch, real_wait=switch,
        on_post=lambda request, _post: sent.append(request))
    assert text == ANSWER and len(waits) == int(switch)
    assert [post.model for post in posts] == ["primary", "work-model"]
    assert [json.loads(request.content).get("service_tier") for request in sent] == expected
    assert [request.headers.get_list("authorization") for request in sent] == [
        ["Bearer fixture-first"], ["Bearer fixture-second"]]
    assert all(request.headers["x-trace"] == "kept" for request in sent)


@pytest.mark.parametrize("change,origin,key", [
    ({"OPENAI_COMPATIBLE_API_KEY": "replacement-key"}, "model.invalid", "Bearer replacement-key"),
    ({"OPENAI_COMPATIBLE_BASE_URL": "https://moved.invalid/v1"}, "moved.invalid", "Bearer synthetic-key"),
], ids=["key", "endpoint"])
def test_a_connection_saved_while_the_granted_send_is_prepared_is_probed_before_it_is_used(
        scenario, monkeypatch, change, origin, key):
    """The first retry after a lost answer reaches only the connection its probe observed: one saved while the request is
    being prepared gets its own probe first, and nothing is posted in between."""
    from tests.test_unknown_fallback_first import _redial_clock

    probe, prepare = loop_transport.upstream_transport_reachable, loop_llm_call._prepare_main_messages
    steps, rows = [], {"primary": (None, None)}

    def probed(*args, **kw):
        steps.append("probe")
        return probe(*args, **kw)

    def prepared(*args, **kw):
        messages = prepare(*args, **kw)
        if steps[-1:] == ["probe"] and "saved" not in steps:  # the probe answered; the new request has not left yet
            _write_recorded_settings({**json.loads(config.SETTINGS_PATH.read_text("utf-8")), **change})
            steps.append("saved")
        return messages

    def at_wire(request, post):
        steps.append((post.origin, request.headers["authorization"]))
        rows.clear()

    _redial_clock(monkeypatch, SimpleNamespace(chat=None))
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", probed)
    monkeypatch.setattr(loop_llm_call, "_prepare_main_messages", prepared)
    sent, waits, text, _usage = scenario(rows, on_post=at_wire, prepare_settings=lambda path: _write_recorded_settings(
        json.loads(path.read_text("utf-8"))))
    assert steps == [("model.invalid", "Bearer synthetic-key"), "probe", "saved", "probe", (origin, key)]
    assert len(sent) == 2 and not waits and text == ANSWER


@pytest.mark.parametrize("fallback, rotate_primary, proof", [
    (FALLBACK, True, "recorded"), (NAMED, True, "recorded"), (NAMED, False, "recorded"),
    (NAMED, True, "absent"), (NAMED, True, "stale"),
], ids=["same-connection", "other-connection", "only-alternative-changed", "no-record", "other-document-record"])
def test_wait_after_slow_fallback_wakes_from_stale_key_without_blaming_its_replacement(
        scenario, tmp_path, monkeypatch, fallback, rotate_primary, proof):
    from dataclasses import asdict

    from ouroboros import llm_substitution, provider_connections as connections
    from ouroboros.task_results import load_task_result
    from ouroboros.utils import write_text_atomic

    alternative = "alternative" if fallback == FALLBACK else "work-model"
    rows = {"primary": (401, _error(401)), alternative: (401, _error(401))}
    notices, posts, retained = [], [], []
    witnessed = {}
    first_key = "synthetic-unrecorded-key" if proof == "stale" else "synthetic-key"
    woken = rotate_primary and proof == "recorded"

    def prepare(path):
        document = json.loads(path.read_text("utf-8"))
        if proof != "absent":
            _write_recorded_settings(document)
        if proof == "stale":
            write_text_atomic(path, config.serialize_settings({**document, "OPENAI_COMPATIBLE_API_KEY": first_key}))
        witnessed["before"] = connections.live_connection_account(PRIMARY)
        assert bool(witnessed["before"]) is (proof == "recorded")

    def rotate_during_fallback(request, post):
        posts.append((post.model, post.origin, post.purpose, request.headers["authorization"]))
        if post.model == alternative:
            document = json.loads(config.SETTINGS_PATH.read_text("utf-8"))
            if rotate_primary:
                document["OPENAI_COMPATIBLE_API_KEY"] = "replacement-key"
            else:
                document[connections.CONNECTIONS_KEY][0]["api_key"] = "replacement-alternative"
            _write_recorded_settings(document)
            witnessed["after"] = connections.live_connection_account(PRIMARY)
            assert witnessed["after"] and (witnessed["after"] != witnessed["before"]) is rotate_primary
            rows.pop("primary")

    entry, watch = route_choice.wait_watch_entry, route_choice.wait_watch_change

    def observe_entry(waiter, role, model, use_local, **options):
        retained.append(options["refused"].physical_attempt_capture)
        return entry(waiter, role, model, use_local, **options)

    def observe_wait(waiter, state, **watch_options):
        waiting, = waiter.read_rows().values()  # the real card was published before its first poll
        assert (waiting["state"], waiting["model"], waiting["refusal_code"]) == ("waiting", PRIMARY, API_KEY_AUTH)
        change = watch(waiter, state, **watch_options)
        assert change == (route_choice.CONNECTION_UPDATED_WAKE if woken else "", None)
        assert len(posts) == 2
        assert state["connection_entry"][0] == witnessed["before" if woken else "after"]
        failed, = retained
        assert failed.physical_context is None  # neither a Main fit nor a known helper window
        assert "connection_revision" not in asdict(failed)
        assert connections.connection_account_matches(failed.connection_revision, PRIMARY, False) is (proof == "recorded")
        if proof == "recorded":
            assert failed.connection_revision == witnessed["before"]
        active = active_connection_refusal(tmp_path, "openai-compatible")
        assert (active is not None) is (not rotate_primary)
        if not woken:
            waiter.owner_control = lambda: "cancelled"  # leave a genuine wait after proving it did not wake by itself
        return change

    monkeypatch.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0)
    monkeypatch.setattr(route_choice, "wait_watch_entry", observe_entry)
    monkeypatch.setattr(route_choice, "wait_watch_change", observe_wait)
    monkeypatch.setattr(llm_substitution, "_enqueue_owner_route_notice", lambda **notice: notices.append(notice))
    try:
        _sent, waits, text, _usage = scenario(rows, fallback=fallback, on_post=rotate_during_fallback,
                                            real_wait=True, prepare_settings=prepare)
    except model_wait.ModelWaitInterrupted as error:
        assert not woken and error.control_reason == "cancelled"
        assert error.physical_attempt_capture is retained[0]
        text = ""
    else:
        assert len(waits) == 1 and waits[0][:2] == (API_KEY_AUTH, PRIMARY) and waits[0][4:] == (True, 2)
    assert (text == ANSWER) is woken
    host, key = ("model.invalid", first_key) if fallback == FALLBACK else ("named.invalid", "synthetic-named-key")
    assert posts == [("primary", "model.invalid", "solve", f"Bearer {first_key}"),
                     (alternative, host, "configured alternative", f"Bearer {key}"),
                     *([("primary", "model.invalid", "solve", "Bearer replacement-key")] if woken else [])]
    row, = load_task_result(tmp_path, TASK, strict=True)["model_waits"].values()
    assert (row["state"], row["resolution"]) == ("resolved", route_choice.CONNECTION_UPDATED_WAKE if woken else "cancelled")
    if woken:
        assert not notices
    elif proof != "recorded":
        assert notices and all("refused this request (HTTP 401" in notice["text"] for notice in notices)


@pytest.mark.parametrize("sent_profile, saved_profile", [
    ("kimi-payg", None), ("kimi-payg", ""), ("", "kimi-payg"),
], ids=["metered-row-removed", "metered-replaced-with-ordinary", "ordinary-replaced-with-metered"])
def test_slow_fallback_wait_keeps_the_failed_sends_plan(scenario, tmp_path, monkeypatch, sent_profile, saved_profile):
    from dataclasses import asdict
    from urllib.parse import urlsplit

    from ouroboros.kimi_payg import BASE_URL
    from ouroboros.provider_connections import CONNECTIONS_KEY, live_connection_account, model_connection_profile

    rows = {model: (401, _error(401)) for model in ("work-model", "alternative")}
    origins = {"": "https://named.invalid/v1", "kimi-payg": BASE_URL}
    first_revision, posts, refused = [], [], []

    def configure(path):
        document = json.loads(path.read_text("utf-8"))
        document[CONNECTIONS_KEY][0].update(profile=sent_profile, base_url=origins[sent_profile])
        _write_recorded_settings(document)
        first_revision.append(live_connection_account(NAMED))
        assert first_revision[0]

    def edit_while_the_fallback_is_on_the_wire(request, post):
        posts.append((post, request.headers["authorization"]))
        if post.model == "alternative":
            document = json.loads(config.SETTINGS_PATH.read_text("utf-8"))
            if saved_profile is None:
                document[CONNECTIONS_KEY] = []
            else:
                document[CONNECTIONS_KEY][0].update(profile=saved_profile, base_url=origins[saved_profile],
                                                    api_key="replacement-key")
            _write_recorded_settings(document)
            rows.pop("work-model")

    entry, watch = route_choice.wait_watch_entry, route_choice.wait_watch_change

    def see_refused_send(waiter, role, model, use_local, **options):
        refused.append(options["refused"].physical_attempt_capture)
        return entry(waiter, role, model, use_local, **options)

    def see_published_wait(waiter, state, **options):
        row, = waiter.read_rows().values()
        capture, = refused
        assert (row["state"], row["model"], row["refusal_code"]) == ("waiting", NAMED, API_KEY_AUTH)
        assert row["connection"] == "openai-compatible@named" and row.get("connection_profile") == (sent_profile or None)
        assert model_connection_profile(NAMED) == (saved_profile or "")
        assert capture.connection_revision == first_revision[0] and capture.connection_profile == sent_profile
        assert not {"connection_revision", "connection_profile"} & asdict(capture).keys()
        change = watch(waiter, state, **options)
        assert change == (route_choice.CONNECTION_UPDATED_WAKE if saved_profile is not None else "", None)
        if saved_profile is None:
            waiter.owner_control = lambda: "cancelled"
        return change

    monkeypatch.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0)
    monkeypatch.setattr(route_choice, "wait_watch_entry", see_refused_send)
    monkeypatch.setattr(route_choice, "wait_watch_change", see_published_wait)
    try:
        _sent, waits, text, _usage = scenario(rows, fallback=FALLBACK, primary=NAMED, real_wait=True,
                                            prepare_settings=configure, on_post=edit_while_the_fallback_is_on_the_wire)
    except model_wait.ModelWaitInterrupted as error:
        assert saved_profile is None and error.control_reason == "cancelled"
        assert error.physical_attempt_capture is refused[0]
    else:
        assert saved_profile is not None and text == ANSWER
        assert waits == [(API_KEY_AUTH, NAMED, "main", refused[0].attempt_id, True, 2)]
    assert posts[:2] == [(Post("work-model", urlsplit(origins[sent_profile]).hostname, "solve", 401, False),
                          "Bearer synthetic-named-key"),
                         (Post("alternative", "model.invalid", "configured alternative", 401, False), "Bearer synthetic-key")]
    assert posts[2:] == ([] if saved_profile is None else [(
        Post("work-model", urlsplit(origins[saved_profile]).hostname, "solve", 200, False), "Bearer replacement-key")])
    row, = load_task_result(tmp_path, TASK, strict=True)["model_waits"].values()
    assert row["resolution"] == ("cancelled" if saved_profile is None else route_choice.CONNECTION_UPDATED_WAKE)
    assert row.get("connection_profile") == (sent_profile or None) and "connection_revision" not in row


@pytest.mark.parametrize("before, frame, expected", [
    ((), _error("invalid_api_key"), API_KEY_AUTH),
    ((), _error("insufficient_quota"), API_KEY_BILLING),
    ((), _error("server_error"), ""),
    ((), _error("error", message="The gateway suspects an invalid_api_key"), ""),
    ((), _error("invalid_api_key", metadata={"raw": 'data: {"choices":[{"delta":{"content":"partial"}}]}'}), ""),
    ((), _error("invalid_api_key", metadata={"reported": [{}] * 410}), ""),
    # The terminal frame's own zero counters overwrite the merged view; the earlier report still shows work.
    ((_USAGE_FRAME,), {**_error("invalid_api_key"), "usage": {"prompt_tokens": 0, "completion_tokens": 0}}, ""),
    ((_OUTPUT_FRAME,), _error("invalid_api_key"), ""),
    ((_OUTPUT_FRAME,), _error(402), ""),
], ids=["auth", "billing", "other-code", "text-only", "quoted-work", "partial-walk", "earlier-work", "after-output",
        "numeric-after-output"])
def test_an_unpriced_stream_frame_reads_as_its_own_attempts_key_refusal(tmp_path, monkeypatch, before, frame, expected):
    from ouroboros.failure_classification import confirmed_api_key_refusal, declared_wait_reason
    from ouroboros.llm_observability import SendRefusals
    from ouroboros.llm_stream import ProviderStreamError, consume_stream
    from ouroboros.transport_custody import track_physical_attempts

    saved_settings(monkeypatch, tmp_path, TOTAL_BUDGET=100)
    tracker = SendRefusals(None, tmp_path, None, {})
    request = usage_accounting.AttemptRequest(model=PRIMARY, provider="openai-compatible", reservation_usd=1.0,
                                              drive_root=tmp_path, task_id=TASK, root_task_id=TASK,
                                              connection_revision="sent-revision")
    with track_physical_attempts(tracker), usage_accounting.usage_scope(
            usage_accounting.UsageScope(drive_root=tmp_path, task_id=TASK, root_task_id=TASK)):
        with pytest.raises(ProviderStreamError) as raised:
            usage_accounting.execute_physical_attempt(request, lambda: consume_stream(_stream(*before, frame)))
    error = raised.value
    code = frame["error"]["code"]
    assert error.physical_attempt_capture.provider_status_code == (code if type(code) is int else 200)
    assert confirmed_api_key_refusal(error, model=PRIMARY, use_local=False) == expected
    episode = active_connection_refusal(tmp_path, "openai-compatible", current_revision="sent-revision")
    if expected:
        assert (episode["status_code"], episode["code"], episode["count"]) == (None, code, 1)
        assert active_connection_refusal(tmp_path, "openai-compatible", current_revision="replacement") is None
    else:
        assert episode is None
    if before:  # A declared Wait is not permission to resend after the stream did work either.
        assert not declared_wait_reason(error)
    if not before:  # no price arrived: the ledger keeps its bill open, yet the frame ended this very request
        assert error.physical_attempt_capture.state == "unresolved"
        assert tracker.api_key_refusal(error=error) is error


@pytest.mark.parametrize("provider, options, started, failure", [
    ("anthropic", {"native": True}, {"type": "message_start", "message": {
        "id": "msg-fixture", "content": [], "usage": {"input_tokens": 10, "output_tokens": 0}}},
     {"type": "error", "error": {"type": "authentication_error", "message": "Synthetic key refusal"}}),
    ("openai", {"responses": True}, {"type": "response.in_progress", "response": {
        "id": "resp-fixture", "status": "in_progress", "output": []}},
     {"type": "error", "code": "invalid_api_key", "message": "Synthetic key refusal"}),
], ids=["messages", "responses"])
@pytest.mark.parametrize("prior", [False, True], ids=["refused-before-work", "after-start"])
def test_native_stream_key_refusal_requires_no_earlier_work(tmp_path, monkeypatch, provider, options, started, failure, prior):
    from ouroboros.failure_classification import confirmed_api_key_refusal
    from ouroboros.llm_stream import ProviderStreamError, consume_stream

    saved_settings(monkeypatch, tmp_path, TOTAL_BUDGET=100)
    route = f"{provider}::fixture"
    request = usage_accounting.AttemptRequest(model=route, provider=provider, reservation_usd=1.0,
                                              drive_root=tmp_path, task_id=TASK, root_task_id=TASK,
                                              connection_revision="sent-revision")
    frames = (started, failure) if prior else (failure,)
    with usage_accounting.usage_scope(usage_accounting.UsageScope(drive_root=tmp_path, task_id=TASK, root_task_id=TASK)):
        with pytest.raises(ProviderStreamError) as raised:
            usage_accounting.execute_physical_attempt(request, lambda: consume_stream(_stream(*frames), **options))
    error = raised.value
    assert error.stream_receipt["model_output_received"] is False  # no text or items in either case
    assert confirmed_api_key_refusal(error, model=route, use_local=False) == ("" if prior else API_KEY_AUTH)
    episode = active_connection_refusal(tmp_path, provider, current_revision="sent-revision")
    if prior:
        assert episode is None
    else:
        assert (episode["status_code"], episode["code"], episode["count"]) == (
            None, "authentication_error" if provider == "anthropic" else "invalid_api_key", 1)


def test_key_error_frame_cannot_name_another_physical_attempt(tmp_path, monkeypatch):
    from ouroboros.llm_stream import ProviderStreamError, consume_stream

    def mismatched_frame():
        try:
            return consume_stream(_stream(_error("invalid_api_key")))
        except ProviderStreamError as error:
            error.stream_receipt["attempt_id"] = "other-attempt"
            raise

    saved_settings(monkeypatch, tmp_path, TOTAL_BUDGET=100)
    request = usage_accounting.AttemptRequest(model=PRIMARY, provider="openai-compatible", reservation_usd=1.0,
                                              drive_root=tmp_path, task_id=TASK, root_task_id=TASK,
                                              connection_revision="sent-revision")
    with pytest.raises(ProviderStreamError):
        usage_accounting.execute_physical_attempt(request, mismatched_frame)
    assert active_connection_refusal(tmp_path, "openai-compatible", current_revision="sent-revision") is None


def test_the_wait_watches_from_the_key_its_refused_send_used(tmp_path, monkeypatch):
    from ouroboros import llm_substitution, provider_connections, route_health
    from ouroboros.llm_stream import ProviderStreamError
    from ouroboros.route_choice import CONNECTION_UPDATED_WAKE, wait_watch_change, wait_watch_entry

    refused_key, saved_key = (f"api:openai-compatible#{digit * 32}" for digit in "ab")
    saved_settings(monkeypatch, tmp_path, OUROBOROS_MODEL=PRIMARY, OPENAI_COMPATIBLE_API_KEY="synthetic-key",
                   OPENAI_COMPATIBLE_BASE_URL="https://model.invalid/v1")
    live_key = [saved_key]
    for module in (provider_connections, route_health):  # the saved connection's current proven revision
        monkeypatch.setattr(module, "live_connection_account", lambda _model: live_key[0])
    monkeypatch.setattr(route_health, "utc_now_iso", lambda: "2026-01-02T01:01:01Z")
    route_health.record_connection_refusal(tmp_path, provider="openai-compatible", connection_revision=saved_key,
                                           status_code=403, words="The new revision reported this other refusal")
    notices = []
    monkeypatch.setattr(llm_substitution, "_enqueue_owner_route_notice", lambda **notice: notices.append(notice))
    waiter = SimpleNamespace(tool_context=None, canonical_root=tmp_path, task_id=TASK, task={}, event_queue=None)
    other_key = f"api:{provider_connections.api_connection_for_model(NAMED, False)}#{'a' * 32}"
    for account, woken in ((refused_key, True), (saved_key, False), (other_key, False), ("", False)):
        error = ProviderStreamError(_error("opaque-provider-detail", type="authentication_error"))
        error.physical_attempt_capture = usage_accounting.PhysicalAttemptCapture(
            "fixture", PRIMARY, "openai-compatible", "settled", "canonical_json_v1", connection_revision=account)
        entry = wait_watch_entry(waiter, "main", PRIMARY, False, refused=error)
        assert (wait_watch_change(waiter, entry)[0] == CONNECTION_UPDATED_WAKE) is woken
        route_health.announce_api_key_wait(waiter, error, PRIMARY, API_KEY_AUTH)
    current, mismatch, unbound = notices  # no notice on the stale, proven key
    assert "API key rejected: Synthetic provider refusal" in current["text"] and "other refusal" not in current["text"]
    assert "refused this request (API key rejected:" in unbound["text"]
    assert "opaque-provider-detail" not in unbound["text"] and "other refusal" not in unbound["text"]
    assert current["delivery_id"] != unbound["delivery_id"]
    assert mismatch["delivery_id"] == unbound["delivery_id"]
    live_key[0] = refused_key
    route_health.announce_api_key_wait(waiter, error, PRIMARY, API_KEY_AUTH)
    assert notices[-1]["delivery_id"] == unbound["delivery_id"]


@pytest.mark.parametrize("failure, cause", [
    ({"failure_code": "auth_error", "resource_refusal": API_KEY_AUTH}, API_KEY_AUTH),
    ({"failure_code": "quota_exhausted", "resource_refusal": API_KEY_BILLING}, API_KEY_BILLING),
    ({"failure_code": "auth_error", "resource_refusal": "auth"}, "auth_error"),  # a class without the key's own proof
    ({"failure_code": "quota_exhausted", "resource_refusal": ""}, "quota_exhausted"),
    ({"provider_code": SEND_REFUSAL, "resource_refusal": API_KEY_AUTH}, SEND_REFUSAL), ({}, "configured fallback"),
])
def test_fallback_cause_keeps_an_api_keys_own_refusal(failure, cause):
    from ouroboros.lead_fact import fallback_cause

    assert fallback_cause(failure) == cause


@pytest.mark.parametrize("status, error", [
    (403, _error(403)), (404, _error(404)),
    (403, _error(403, type="content_policy_violation")),
    (200, _error(402, metadata={"limit_source": "openrouter_in_flight_budget"})),
    (200, _result("primary", content="partial answer", finish="error", **_error(402))),
])
def test_other_refusals_remain_outside_key_wait(scenario, status, error):
    sent, waits, _text, _usage = scenario({"primary": (status, error)})
    assert sent and not waits


@pytest.mark.parametrize("held", [False, True], ids=["auto", "primary-wait"])
def test_inline_presence_keeps_typed_refusal_without_a_wait_or_forced_resend(scenario, held):
    sent, waits, _text, usage = scenario({"primary": (402, _error(402))}, task_type="presence", wait_primary=held)
    assert not waits and sent == [Post("primary", "model.invalid", "solve", 402, False)]
    assert usage["resource_refusal"]["transport_reason"] == API_KEY_BILLING
    assert usage["resource_refusal"]["temporary"] is True
    assert "unstarted_request" not in usage["resource_refusal"]


def test_healthy_reply_with_a_top_level_error_is_not_taken_as_a_rejected_key(scenario):
    body = _result("primary", **_error(401))
    sent, waits, text, _usage = scenario({"primary": (200, body)})
    assert text == ANSWER and not waits and sent == [Post("primary", "model.invalid", "solve", 200, False)]


@pytest.mark.parametrize("code, status", [(402, 402), ("insufficient_quota", None)])
def test_in_flight_budget_is_not_a_broken_connection_even_inside_the_body(tmp_path, code, status):
    from types import SimpleNamespace
    from ouroboros.route_health import observe_attempt_outcome

    received = _error(code, metadata={"limit_source": "openrouter_in_flight_budget"})
    reservation = SimpleNamespace(provider="openrouter", connection="default", drive_root=tmp_path,
                                  connection_revision="fixture", model="vendor/fixture")
    observe_attempt_outcome(reservation, accepted=False, payload=received, facts={"provider_status_code": 200})
    assert active_connection_refusal(tmp_path, "openrouter", current_revision="fixture") is None
    partial = _result("vendor/fixture", content="partial work", finish="error", **_error(code))
    observe_attempt_outcome(reservation, accepted=False, payload=partial, facts={"provider_status_code": 200})
    assert active_connection_refusal(tmp_path, "openrouter", current_revision="fixture") is None
    observe_attempt_outcome(reservation, accepted=False, payload=_error(
        "error", message="The gateway suspects insufficient_quota"), facts={"provider_status_code": 200})
    assert active_connection_refusal(tmp_path, "openrouter", current_revision="fixture") is None
    observe_attempt_outcome(reservation, accepted=False, payload=_error(code), facts={"provider_status_code": 200})
    clean = active_connection_refusal(tmp_path, "openrouter", current_revision="fixture")
    assert (clean["status_code"], clean["code"]) == (status, str(code))


def test_mind_layer_sheds_only_a_failed_pre_output_body():
    from ouroboros.serving_preferences import mind_layer_shed_kwargs

    target = {"_mind_routing_layer_active": "mind_work", "_owner_baseline_routing": {"allow_fallbacks": False}}
    request = {"extra_body": {"provider": {"ignore": ["fixture"]}}}
    clean_refusal = mind_layer_shed_kwargs(target, request, response=_error(402))
    assert clean_refusal[0]["extra_body"]["provider"] == target["_owner_baseline_routing"]
    assert mind_layer_shed_kwargs(target, request, response=_error(
        402, metadata={"limit_source": "openrouter_in_flight_budget"})) is None
    for finish in ("stop", "error"):
        assert mind_layer_shed_kwargs(target, request, response=_result("primary", finish=finish, **_error(402))) is None
