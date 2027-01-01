"""Light consumers reach real client preparation/accounting, with in-memory senders."""

import asyncio
import contextlib
import json
import os
import threading
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

# loop_llm_call and review_verdict_extraction load before any fixture replaces model_wait.monotonic_now, which
# modules they import bind at import.
from ouroboros import (
    deadline_utils,
    loop_llm_call,
    model_concurrency,
    model_wait,
    project_naming,
    review_verdict_extraction,
    safety,
    ui_translation,
    vision_routing,
)
from ouroboros import usage_accounting as ua
from ouroboros.llm import LLMClient
from ouroboros.llm_stream import AssembledResponse
from tests._safety_fixtures import supervisor as supervisor_fixture
from tests._usage_store_testing import ledger_rows

supervisor = supervisor_fixture
REAL_SAFETY_CALL = safety._safety_model_call  # the shared supervisor fixture fakes it; these checks need the real one


@pytest.fixture
def call_env(tmp_path, monkeypatch):
    from ouroboros import observability, pricing, request_wire_contract

    now, sends = [100.0], []
    clock = SimpleNamespace(time=lambda: now[0], monotonic=lambda: now[0],
                            sleep=lambda seconds: now.__setitem__(0, now[0] + seconds))
    # The old naming module had no clock import; keep the negative control runnable.
    monkeypatch.setattr(project_naming, "time", clock, raising=False)
    monkeypatch.setattr(ui_translation, "time", clock)
    monkeypatch.setattr(model_concurrency, "time", clock)
    monkeypatch.setattr(deadline_utils, "utc_now", lambda: datetime.fromtimestamp(now[0], timezone.utc))
    monkeypatch.setattr(model_wait, "monotonic_now", lambda slot=None: now[0])
    monkeypatch.setattr(project_naming, "_naming_timeout_sec", lambda: 10.0)
    monkeypatch.setattr(ui_translation, "_timeout_sec", lambda: 10.0)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    monkeypatch.setenv("OUROBOROS_PER_TASK_COST_USD", "100")
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "1")
    monkeypatch.setattr(request_wire_contract, "canonical_wire_evidence_root", lambda: tmp_path)
    monkeypatch.setattr(pricing, "estimate_cost_optional", lambda *a, **k: None)
    monkeypatch.setattr(ua, "_reservation_cost", lambda request: 1.0)
    monkeypatch.setattr(LLMClient, "_get_supported_parameters", lambda *a, **k: None)
    route = {"provider": "openai-compatible", "resolved_model": "unseen-light", "usage_model": "unseen-light",
             "base_url": "https://light.invalid/v1", "api_key": "fixture",
             "supports_openrouter_extensions": False, "supports_generation_cost": False}

    def send(**kwargs):
        sends.append(kwargs)
        return AssembledResponse({"id": "fixture-generation", "choices": [{
            "message": {"role": "assistant", "content": "Useful title"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.25}})

    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=send)))
    client = LLMClient()
    monkeypatch.setattr(client, "_resolve_remote_target", lambda model: route)
    monkeypatch.setattr(client, "_get_remote_client", lambda target: sdk)
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "openai-compatible::unseen-light")  # the Light slot: naming reads its pair
    monkeypatch.setattr(ui_translation, "_light_route", lambda: ("openai-compatible::unseen-light", False, True))
    return SimpleNamespace(root=tmp_path, now=now, sends=sends, client=client, sdk=sdk, route=route,
                           observability=observability)


def invoke(env, consumer):
    if consumer == "naming":  # no explicit lane: the Light slot's own pair decides it
        return project_naming.llm_project_name("Owner request", llm_client=env.client,
                                               drive_root=env.root, task_id="title-task")
    return ui_translation._call_light(env.root, [{"role": "user", "content": "Translate"}], client=env.client)[0]


def refused(env, consumer):
    if consumer == "naming":
        assert invoke(env, consumer) == ""
    else:
        with pytest.raises(Exception):
            invoke(env, consumer)


def spend_preparation(env, monkeypatch, until):
    original = env.observability.persist_physical_candidate

    def persist(*args, **kwargs):
        result = original(*args, **kwargs)
        env.now[0] = until
        return result

    monkeypatch.setattr(env.observability, "persist_physical_candidate", persist)


@pytest.mark.parametrize(("limiter", "consumer"), [(0, "naming"), (1, "translation")])
def test_preparation_expiry_prevents_a_physical_send(call_env, monkeypatch, consumer, limiter):
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", str(limiter))
    spend_preparation(call_env, monkeypatch, 111)
    refused(call_env, consumer)
    assert not call_env.sends
    assert [row["state"] for row in ledger_rows(call_env.root)] == ["released"]


@pytest.mark.parametrize("consumer", ["naming", "translation"])
def test_slot_wait_spends_the_same_deadline(call_env, monkeypatch, consumer):
    # Hold the actual per-route slot; its queue and expiry check remain production code. The caller's deadline is the
    # wait's only bound: the queue has no clock of its own.
    with model_concurrency.model_call_slot("unseen-light", route=call_env.route):
        refused(call_env, consumer)
    assert call_env.now[0] == pytest.approx(110)
    assert not call_env.sends
    assert ledger_rows(call_env.root)[-1]["state"] == "released"


@pytest.mark.parametrize(("spent", "consumer"), [(3, "naming"), (11, "translation")])
def test_recovery_has_remaining_allowance_and_never_renews_it(call_env, consumer, spent):
    original = call_env.sdk.chat.completions.create

    def reject_once(**kwargs):
        if not call_env.sends:
            call_env.sends.append(kwargs)
            call_env.now[0] += spent
            error = RuntimeError("reasoning_effort unsupported")
            error.status_code = 400
            error.body = {"error": {"type": "invalid_request_error", "message": str(error)}}
            raise error
        return original(**kwargs)

    call_env.sdk.chat.completions.create = reject_once
    if spent > 10:
        refused(call_env, consumer)
        assert len(call_env.sends) == 1
        assert [row["state"] for row in ledger_rows(call_env.root)] == ["unresolved"]
    else:
        assert invoke(call_env, consumer) == "Useful title"
        assert [send["timeout"] for send in call_env.sends] == [10, 7]
        assert [row["state"] for row in ledger_rows(call_env.root)] == ["unresolved", "settled"]
        assert ledger_rows(call_env.root)[-1]["cost_usd"] == 0.25


@pytest.mark.parametrize(("inherited", "consumer"), [
    ("none", "naming"),
    ("calendar", "translation"),
    ("execution", "naming"),
])
def test_earlier_inherited_bound_wins_and_unbounded_helpers_still_work(call_env, consumer, inherited):
    scopes = {"none": contextlib.nullcontext, "calendar": lambda: model_wait.calendar_scope(
        datetime.fromtimestamp(104, timezone.utc).isoformat()),
        "execution": lambda: model_wait.execution_deadline_scope(104)}
    with scopes[inherited]():
        assert invoke(call_env, consumer) == "Useful title"
    assert call_env.sends[0]["timeout"] == (10 if inherited == "none" else 4)
    row = ledger_rows(call_env.root)[-1]
    assert row["state"] == "settled" and row["cost_usd"] == 0.25
    assert row["category"] == ("project_naming" if consumer == "naming" else "ui_translation")


@pytest.mark.parametrize("delay,inline_bound", [(9, 8), (11, 20)])
def test_delayed_inline_worker_cannot_mint_a_new_window(call_env, monkeypatch, delay, inline_bound):
    real_to_thread = asyncio.to_thread

    async def delayed(function, *args, **kwargs):
        call_env.now[0] += delay
        return await real_to_thread(function, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", delayed)
    title = asyncio.run(project_naming.llm_project_name_async(
        "Owner request", timeout_sec=inline_bound, llm_client=call_env.client,
        use_local=False, drive_root=call_env.root, task_id="inline-title"))
    assert title == ""
    assert not call_env.sends


@pytest.mark.parametrize("outcome, expected", [
    ("title", "Useful title"), ("empty", ""), ("rejected", ""), ("gemini_parts", "Useful title"), ("thought_only", ""),
])
def test_inline_model_only_namer_dispatches_at_most_one_physical_request(call_env, outcome, expected):
    send = call_env.sdk.chat.completions.create

    def answer(**kwargs):
        response = send(**kwargs).model_dump()  # log the attempt before the synthetic provider returns
        if outcome == "rejected" and len(call_env.sends) == 1:
            error = RuntimeError("reasoning_effort unsupported")
            error.status_code = 400
            error.body = {"error": {"type": "invalid_request_error", "message": str(error)}}
            raise error
        if outcome == "empty":
            response["choices"][0]["message"]["content"] = '""'
        if outcome == "gemini_parts":  # untyped parts: the thought's own marker is all that tells it from the answer
            response["choices"][0]["message"]["content"] = [
                {"text": "Weighing the names first.", "thought": True}, {"text": "Useful title"}]
        if outcome == "thought_only":
            response["choices"][0]["message"]["content"] = [{"text": "Only a thought.", "thought": True}]
        return AssembledResponse(response)

    call_env.sdk.chat.completions.create = answer
    text = "Owner request\n\n" + "Name the north pier.\n" * 250 + "Use the south harbor's name.  "
    got = asyncio.run(project_naming.llm_project_name_async(
        text, timeout_sec=8, llm_client=call_env.client, use_local=False,
        drive_root=call_env.root, task_id="inline-title"))
    assert got == expected
    assert len(call_env.sends) == 1
    assert call_env.sends[0]["messages"][-1]["content"].split("Owner request:\n", 1)[1] == text


def test_delayed_background_namer_keeps_the_scheduling_deadline(call_env, monkeypatch):
    pending = []
    original = project_naming.llm_project_name

    def name(*args, **kwargs):
        return original(*args, llm_client=call_env.client, **kwargs)

    class Thread:
        def __init__(self, *, target, args, name, daemon):
            self.target, self.args, self.name = target, args, name

        def start(self):
            if self.name.startswith("namer-call-"):
                self.target(*self.args)
            else:
                pending.append(self)

        def join(self):
            pass

    monkeypatch.setattr(project_naming, "llm_project_name", name)
    monkeypatch.setattr(project_naming, "threading", SimpleNamespace(
        Thread=Thread, Event=threading.Event, Lock=threading.Lock))
    monkeypatch.setattr(project_naming, "_refresh_root_cost_after_naming", lambda *args: None)
    project_naming.spawn_turn_namer(call_env.root, "background-title", "Owner request")
    call_env.now[0] = 111
    pending[0].target(*pending[0].args)
    assert not call_env.sends


@pytest.fixture
def selected_light(call_env, monkeypatch):
    """A selected Light on a keyed provider, beside a credentialed slot the model could be swapped for.

    The real resolver replaces the fixture's fixed route; every native post is recorded and stopped (the openai-shaped
    sends are ``call_env.sends``). Returns the recorded posts and a switch that gives the Light its key."""
    import requests

    for key in ("OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(call_env.client, "_resolve_remote_target", LLMClient()._resolve_remote_target)
    monkeypatch.setenv("OUROBOROS_MODEL", "openai::fictional-main")
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "anthropic::fictional-light")
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "openai::fictional-fallback")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    posted = []

    def post(*args, **kwargs):
        posted.append(str(args[-1] if args else kwargs.get("url")))
        raise requests.ConnectionError("the test sends nothing")

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr(requests.Session, "post", lambda self, *args, **kwargs: post(*args, **kwargs))
    return posted, lambda: monkeypatch.setenv("ANTHROPIC_API_KEY", "fixture")


def _name_turn(call_env, monkeypatch):
    """The background card namer, its threads inline, over the real client."""
    original = project_naming.llm_project_name
    monkeypatch.setattr(project_naming, "llm_project_name",
                        lambda *args, **kwargs: original(*args, **{**kwargs, "llm_client": call_env.client}))

    class Thread:
        def __init__(self, *, target, args, name, daemon):
            self.target, self.args = target, args

        def start(self):
            self.target(*self.args)

        def join(self):
            pass

    monkeypatch.setattr(project_naming, "threading", SimpleNamespace(
        Thread=Thread, Event=threading.Event, Lock=threading.Lock))
    monkeypatch.setattr(project_naming, "_refresh_root_cost_after_naming", lambda *args: None)
    from ouroboros.task_results import STATUS_RUNNING, load_task_result, write_task_result

    write_task_result(call_env.root, "background-title", STATUS_RUNNING)
    project_naming.spawn_turn_namer(call_env.root, "background-title", "Owner request")
    return load_task_result(call_env.root, "background-title")


LONG_REQUEST = "Sketch the lighthouse.\n" + "A long brief about the north pier.\n" * 200


def _press_for(call_env, monkeypatch, client):
    """The gateway's Turn into project over ``client``: each ``press(replacement=None)`` is one press of the button,
    answering ``(status, payload)``; a replacement client takes over the naming model for the presses after it."""
    from ouroboros.task_results import write_task_result
    from tests._project_conversion_shared import _convert, _light_client, _origin

    holder = _light_client(monkeypatch, client)
    write_task_result(call_env.root, "converted", "completed", origin_message_ref=_origin(LONG_REQUEST, "converted"),
                      origin_message_text=LONG_REQUEST)

    def press(replacement=None):
        if replacement is not None:
            holder.client = replacement
        return _convert(call_env.root, task_id="converted")

    return press


def _route_settings():
    return {key: os.environ.get(key) for key in os.environ if key.startswith(("OUROBOROS_MODEL", "USE_LOCAL", "OPENAI", "ANTHROPIC"))}


@pytest.mark.parametrize("consumer", ["conversion", "turn-namer"])
def test_a_selected_light_without_its_key_sends_nothing_and_is_never_swapped(
        call_env, selected_light, monkeypatch, caplog, consumer):
    """The credentialed fallback is the model a separate credential pre-check used to put in Light's place, so the
    owner's text left for a provider Light never named. Now the selected route refuses before any send
    (``credential_refusal.CredentialMissing``): the conversion leaves the work in Main with its own 409, the card
    keeps its display name without model proof, and neither the key-less provider nor the fallback is asked."""
    from ouroboros.credential_refusal import CredentialMissing
    from ouroboros.project_placement import NAMING_REFUSALS
    from ouroboros.projects_registry import project_binding_for_task

    posted, _give_key = selected_light
    settings = _route_settings()
    with caplog.at_level("DEBUG", logger="ouroboros.project_naming"):
        if consumer == "conversion":
            status, payload = _press_for(call_env, monkeypatch, call_env.client)()
        else:
            card = _name_turn(call_env, monkeypatch)
    refusals = [record.exc_info[1] for record in caplog.records if record.exc_info]
    assert any(isinstance(error, CredentialMissing) and error.model == "fictional-light" for error in refusals), refusals
    assert not call_env.sends and posted == []
    assert settings == _route_settings(), "the refusal changes no setting"
    if consumer == "conversion":
        sentence = NAMING_REFUSALS["project_naming_route_unavailable"]
        assert (status, payload["reason_code"], payload["error"]) == (409, "project_naming_route_unavailable", sentence), payload
        assert sentence.endswith(".") and "<" not in sentence
        assert not {"fictional", "anthropic", "key", "http", "Traceback"} & set(sentence.replace(".", "").split())
        assert project_binding_for_task(call_env.root, "converted") is None
    else:  # the card keeps its ordinary display name; nothing claims a model coined it, and no new message exists
        assert card["suggested_name"] == "Owner request" and not card.get("model_coined_name")


def test_the_manual_retry_after_that_refusal_names_the_work_with_the_same_light_and_the_whole_request(
        call_env, selected_light, monkeypatch):
    from ouroboros.projects_registry import project_binding_for_task
    from tests._project_conversion_shared import _TitleClient

    posted, give_key = selected_light
    settings = _route_settings()
    press = _press_for(call_env, monkeypatch, call_env.client)
    status, payload = press()
    assert (status, payload["reason_code"]) == (409, "project_naming_route_unavailable"), payload
    assert project_binding_for_task(call_env.root, "converted") is None and posted == [] and not call_env.sends
    give_key()  # the owner fixes Light, then presses the same button again
    light = _TitleClient()  # synthetic: stands where the provider's reply would be
    status, payload = press(light)
    assert status == 200 and payload["project"]["name"] == "Harbor map", payload
    [call] = light.calls
    assert (call["model"], call["use_local"], call["model_role"]) == ("anthropic::fictional-light", False, "light")
    assert call["messages"][0]["content"].endswith(LONG_REQUEST), "the whole request, not a head"
    assert project_binding_for_task(call_env.root, "converted")["project_id"] == payload["project"]["id"]
    assert _route_settings() == {**settings, "ANTHROPIC_API_KEY": "fixture"}, "the owner's added key is the only change"


@pytest.mark.parametrize("consumer", ["conversion", "turn-namer"])
def test_the_same_light_with_its_key_reaches_its_own_provider_and_not_the_fallback(call_env, selected_light, monkeypatch, consumer):
    """The control that makes the refusal above mean something: the recorded post is what a send looks like here."""
    posted, give_key = selected_light
    give_key()
    if consumer == "conversion":
        _press_for(call_env, monkeypatch, call_env.client)()
    else:
        _name_turn(call_env, monkeypatch)
    assert len(posted) >= 1 and all(url.endswith("/v1/messages") for url in posted) and not call_env.sends


@pytest.mark.parametrize("light", ["openai-compatible::fictional-light", "gigachat::fictional-light"],
                         ids=["compatible-without-address", "gigachat-without-auth"])
def test_a_selected_light_without_its_address_or_auth_stays_in_main_and_builds_no_client(call_env, selected_light, monkeypatch, light):
    """Beside a direct OpenAI key (the fixture keeps one) the SDK would have taken a compatible Light without an
    address for OpenAI's own host, and a GigaChat Light without auth would have posted unauthenticated. Both refuse
    before an SDK client exists, as the selected route's own refusal: the 409 for it, the work still in Main."""
    import sys

    import openai
    from ouroboros.project_placement import NAMING_REFUSALS
    from ouroboros.projects_registry import project_binding_for_task

    posted, _give_key = selected_light
    built = []

    def forbid(*args, **kwargs):
        built.append(kwargs)
        raise AssertionError("a refused route built an SDK client")

    monkeypatch.setattr(openai, "OpenAI", forbid)
    monkeypatch.setattr(openai, "AsyncOpenAI", forbid)
    monkeypatch.setitem(sys.modules, "gigachat", SimpleNamespace(GigaChat=forbid))
    monkeypatch.setattr(call_env.client, "_get_remote_client", LLMClient()._get_remote_client)  # the real factory
    for key in ("OPENAI_BASE_URL", "OPENAI_COMPATIBLE_API_KEY", "OPENAI_COMPATIBLE_BASE_URL", "GIGACHAT_CREDENTIALS",
                "GIGACHAT_USER", "GIGACHAT_PASSWORD"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", light)
    status, payload = _press_for(call_env, monkeypatch, call_env.client)()
    assert (status, payload["reason_code"], payload["error"]) == (
        409, "project_naming_route_unavailable", NAMING_REFUSALS["project_naming_route_unavailable"]), payload
    assert built == [] and posted == [] and not call_env.sends
    assert project_binding_for_task(call_env.root, "converted") is None


def test_expired_translation_batch_requeues_without_spending_an_answer_attempt(call_env, monkeypatch):
    from ouroboros import i18n_memory as memory

    memory.update_memory(call_env.root, "ru", lambda doc: None, create=True)
    memory.record_missing(call_env.root, "ru", [{"key": "Settings", "context": {}}])
    spend_preparation(call_env, monkeypatch, 111)
    facts = ui_translation.translate_batch(call_env.root, "ru", client=call_env.client)
    assert facts["error"] and facts["requeued"] == 1 and facts["dropped"] == 0
    pending = dict(memory.take_pending(call_env.root, "ru", 10))
    assert set(pending) == {"Settings"} and not pending["Settings"].get("attempts")
    assert memory.load_memory(call_env.root, "ru")["refused"] == {}
    assert not call_env.sends


@pytest.mark.parametrize(("expired", "consumer"), [(False, "naming"), (True, "translation")])
def test_local_consumer_checks_preparation_deadline(call_env, monkeypatch, consumer, expired):
    from ouroboros import local_model

    original = call_env.sdk.chat.completions.create

    def local_send(**kwargs):
        response = original(**kwargs).model_dump()
        response["usage"]["cost"] = 0
        return AssembledResponse(response)

    call_env.sdk.chat.completions.create = local_send
    monkeypatch.setattr(local_model, "get_manager", lambda: SimpleNamespace(serving_context_evidence=lambda: {}))
    monkeypatch.setattr(call_env.client, "_get_local_client", lambda: call_env.sdk)
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "unseen-local")  # Light on its own local box: one pair, local lane
    monkeypatch.setenv("USE_LOCAL_LIGHT", "true")
    monkeypatch.setattr(ui_translation, "_light_route", lambda: ("unseen-local", True, True))
    if expired:
        spend_preparation(call_env, monkeypatch, 111)
        refused(call_env, consumer)
        assert not call_env.sends
    else:
        assert invoke(call_env, consumer) == "Useful title"
        assert len(call_env.sends) == 1
        assert ledger_rows(call_env.root)[-1]["cost_usd"] == 0


def light_lane(call_env, monkeypatch, lane):
    """Route both light consumers to ``lane``: its slot identity and the send timeouts it records."""
    from ouroboros import local_model
    from tests.test_local_gigachat_send_deadlines import gigachat_network

    if lane == "local":
        timeouts, original = [], call_env.sdk.chat.completions.create

        def local_send(**kwargs):
            timeouts.append(kwargs.get("timeout"))
            response = original(**kwargs).model_dump()
            response["usage"]["cost"] = 0
            return AssembledResponse(response)

        call_env.sdk.chat.completions.create = local_send
        monkeypatch.setattr(local_model, "get_manager", lambda: SimpleNamespace(serving_context_evidence=lambda: {}))
        monkeypatch.setattr(call_env.client, "_get_local_client", lambda: call_env.sdk)
        monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "unseen-local")
        monkeypatch.setenv("USE_LOCAL_LIGHT", "true")
        monkeypatch.setattr(ui_translation, "_light_route", lambda: ("unseen-local", True, True))
        return ("local-model", {"provider": "local"}), lambda: timeouts
    seen = gigachat_network(monkeypatch, call_env, content="Useful title")
    route = {"provider": "gigachat", "resolved_model": "GigaChat-2", "usage_model": "gigachat::GigaChat-2",
             "access_token": "token", "base_url": "https://giga.test/api/v1"}
    monkeypatch.setattr(call_env.client, "_resolve_remote_target", lambda model: dict(route))
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", route["usage_model"])
    monkeypatch.setattr(ui_translation, "_light_route", lambda: (route["usage_model"], False, True))
    return (route["usage_model"], route), lambda: [item.timeout["read"] for item in seen]


@pytest.mark.parametrize("consumer", ["naming", "translation"])
@pytest.mark.parametrize("lane", ["local", "gigachat"])
@pytest.mark.parametrize("expired", [False, True])
def test_local_and_gigachat_sends_get_the_window_left_after_preparation(call_env, monkeypatch, consumer, lane,
                                                                        expired):
    """Both lanes used to fix the 10 s socket before preparation and the slot wait (#572)."""
    _slot, timeouts = light_lane(call_env, monkeypatch, lane)
    spend_preparation(call_env, monkeypatch, 111 if expired else 103)
    if expired:
        refused(call_env, consumer)
        assert ledger_rows(call_env.root)[-1]["state"] == "released"
    else:
        assert invoke(call_env, consumer) == "Useful title"
        assert ledger_rows(call_env.root)[-1]["state"] == "settled"
    assert timeouts() == ([] if expired else [7])


@pytest.mark.parametrize("lane", ["local", "gigachat"])
def test_local_and_gigachat_sends_get_the_window_left_after_a_slot_wait(call_env, monkeypatch, lane):
    (model, route), timeouts = light_lane(call_env, monkeypatch, lane)
    with slot_held_until(call_env, monkeypatch, model, route, 103) as released:
        assert invoke(call_env, "naming") == "Useful title"
    assert timeouts() == [pytest.approx(110 - released[0])] and released[0] >= 103  # not the stale 10 s


@contextlib.contextmanager
def slot_held_until(call_env, monkeypatch, model, route, release_at):
    """Another sender holds the lane's real slot until ``release_at`` on the controlled clock."""
    held, released = contextlib.ExitStack(), []
    held.enter_context(model_concurrency.model_call_slot(model, route=route))

    def sleep(seconds):  # the queue's real poll
        call_env.now[0] += seconds
        if call_env.now[0] >= release_at and not released:
            released.append(call_env.now[0])
            held.close()

    monkeypatch.setattr(model_concurrency, "time", SimpleNamespace(
        time=lambda: call_env.now[0], monotonic=lambda: call_env.now[0], sleep=sleep))
    try:
        yield released
    finally:
        held.close()


def spend_until(call_env, monkeypatch, elapsed, until):
    """The window from 100 to ``until`` goes to preparation or to another sender's slot."""
    if elapsed == "preparation":
        spend_preparation(call_env, monkeypatch, until)
        return contextlib.nullcontext([until])
    return slot_held_until(call_env, monkeypatch, "unseen-light", call_env.route, until)


@pytest.mark.parametrize("expired", [False, True])
def test_managed_naming_checks_preparation_before_model_create(call_env, monkeypatch, expired):
    from ouroboros import llm_claudexor as transport
    from tests.test_llm_claudexor import Gateway, MODEL, result

    gateway = Gateway(results=[result(cash=0, knowledge="exact")])
    monkeypatch.setattr(transport, "ensure_owned_gateway", lambda **kwargs: gateway)
    monkeypatch.setattr(call_env.client, "_resolve_remote_target", LLMClient()._resolve_remote_target)
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", MODEL)
    monkeypatch.setattr(ui_translation, "_light_route", lambda: (MODEL, False, True))
    if expired:
        spend_preparation(call_env, monkeypatch, 111)
        refused(call_env, "naming")
        assert not gateway.creates
    else:
        assert invoke(call_env, "naming") == "Ответ 🐍"
        assert len(gateway.creates) == 1 and len(gateway.acks) == 1
        assert ledger_rows(call_env.root)[-1]["state"] == "settled"


TRANSLATION = json.dumps({"translations": [{"id": 0, "text": "Настройки"}]}, ensure_ascii=False)


def run_batch(call_env, monkeypatch):
    """One string the page could not translate goes through the real generator: its batch facts and broadcasts."""
    from ouroboros import i18n_memory as memory

    frames = []
    monkeypatch.setattr(ui_translation, "_broadcast", frames.append)
    memory.update_memory(call_env.root, "ru", lambda doc: None, create=True)
    memory.record_missing(call_env.root, "ru", [{"key": "Settings", "context": {"role": "button"}}])
    return ui_translation.translate_batch(call_env.root, "ru", client=call_env.client), frames


def translated_batch(call_env, monkeypatch, model):
    """The batch is written as a generated entry, broadcast once, nothing left waiting."""
    from ouroboros import i18n_memory as memory

    facts, frames = run_batch(call_env, monkeypatch)
    assert facts == {"taken": 1, "applied": 1, "requeued": 0, "dropped": 0, "error": ""}
    entry = memory.load_memory(call_env.root, "ru")["entries"]["Settings"]
    assert (entry["text"], entry["provenance"], entry["model"]) == ("Настройки", "generated", model)
    assert memory.pending_count(call_env.root, "ru") == 0 and [frame["applied"] for frame in frames] == [1]


def managed_gateway(call_env, monkeypatch, outcome="completed", problem=None, **message):
    """The managed Claudexor lane (a subscription model in the Light slot) answers the batch with ``TRANSLATION``,
    ending as the engine's ``outcome`` and ``problem`` say, with extra fields on the reply's ``message``."""
    from ouroboros import llm_claudexor as transport
    from tests.test_llm_claudexor import MODEL, Gateway, result

    answer = result(outcome=outcome, cash=0, knowledge="exact", problem=problem)
    answer["message"].pop("tool_calls")
    answer["message"].update(content=TRANSLATION, **message)
    gateway = Gateway(results=[answer])
    monkeypatch.setattr(transport, "ensure_owned_gateway", lambda **kwargs: gateway)
    monkeypatch.setattr(call_env.client, "_resolve_remote_target", LLMClient()._resolve_remote_target)
    monkeypatch.setattr(ui_translation, "_light_route", lambda: (MODEL, False, True))
    return gateway


def test_managed_translation_writes_its_batch_through_one_operation(call_env, monkeypatch):
    """A Light slot on a subscription model translates. The batch used to ask for a JSON mode this transport
    refuses before any operation (``unsupported_parameter``): every string stayed waiting, none was ready. The
    completed operation's message ends ``stop``, and its visible translation is kept."""
    from ouroboros import i18n_memory as memory
    from tests.test_llm_claudexor import MODEL

    gateway = managed_gateway(call_env, monkeypatch, finish_reason="stop")
    translated_batch(call_env, monkeypatch, MODEL)
    collected_once(call_env, gateway)
    payload = gateway.uploads[0][0]  # the bytes the engine received, as _request serialized them
    assert (payload["source"], payload["model"], payload["options"]["cacheKey"]) == (
        "codex", "exact-model", "ui_translation:ru")
    assert "response_format" not in payload and "responseFormat" not in payload["options"]
    # The engine received the generator's own request, whatever it says: target language, string and its context.
    batch = [{"id": 0, "text": "Settings", "plural": False, "context": {"role": "button"}}]
    assert [(message["role"], message["content"]) for message in payload["messages"]] == [
        ("system", ui_translation._profile_prefix(memory.load_memory(call_env.root, "ru"), "ru")),
        ("user", ui_translation._batch_request(batch))]
    row = ledger_rows(call_env.root)[-1]
    assert (row["category"], row["cost_usd"], row["cost_final"]) == ("ui_translation", 0, True)


@pytest.mark.parametrize(("reason", "message", "error"), [
    pytest.param("content_filter", {"finish_reason": "stop"}, "UnusableReplyError", id="incomplete"),
    pytest.param("max_output_tokens", {"finish_reason": "stop"}, "output_truncated", id="output_limit"),
])
def test_managed_translation_leaves_an_incomplete_operation_waiting(call_env, monkeypatch, reason, message, error):
    """The engine ended the operation ``incomplete`` on a batch that reads as complete, its nested message saying
    ``stop``: the operation's own fact stands. The output limit is the generator's own cut, a batch asked again
    smaller; for any other reason the reply is no final answer. Either way the string waits with no attempt spent,
    and the operation stays accounted."""
    from ouroboros import i18n_memory as memory

    problem = {"code": "response_incomplete", "message": "ended early", "context": {"reason": reason}}
    gateway = managed_gateway(call_env, monkeypatch, "incomplete", problem, **message)
    facts, frames = run_batch(call_env, monkeypatch)
    assert (facts["applied"], facts["requeued"], facts["dropped"]) == (0, 1, 0) and facts["error"].startswith(error)
    assert memory.load_memory(call_env.root, "ru")["entries"] == {} and not frames
    assert not dict(memory.take_pending(call_env.root, "ru", 10))["Settings"].get("attempts")
    collected_once(call_env, gateway)


@pytest.mark.parametrize("answer", [
    pytest.param(f"```json\n{TRANSLATION}\n```", id="fenced_text"),
    pytest.param([{"type": "reasoning", "text": TRANSLATION.replace("Настройки", "ЛОЖЬ")},
                  {"type": "text", "text": TRANSLATION}], id="typed_parts"),
    # A Gemini thought holding a valid answer of its own, then the real one split over a part without a type and an
    # ``output_text`` part (``tests/test_narration_display.py`` pins the thought-then-untyped shape for the loop).
    pytest.param([{"thought": True, "text": TRANSLATION.replace("Настройки", "ЛОЖЬ")},
                  {"text": TRANSLATION[: len(TRANSLATION) // 2]},
                  {"type": "output_text", "text": TRANSLATION[len(TRANSLATION) // 2:]}], id="gemini_parts"),
])
def test_portable_translation_asks_for_no_json_mode_and_reads_its_answer_from_text(call_env, monkeypatch, answer):
    """On a route that carries ``response_format`` the batch still sends none: the answer is read from the reply's
    text, whether the endpoint sends it as a string or as parts (typed, untyped or ``output_text``) the lane hands
    over as they came."""
    def endpoint(**kwargs):
        call_env.sends.append(kwargs)
        return AssembledResponse({"id": "fixture-generation", "choices": [{"finish_reason": "stop", "message": {
            "role": "assistant", "content": answer}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.25}})

    call_env.sdk.chat.completions.create = endpoint
    translated_batch(call_env, monkeypatch, "openai-compatible::unseen-light")
    assert len(call_env.sends) == 1 and "response_format" not in call_env.sends[0]
    assert [(row["state"], row["category"], row["cost_usd"]) for row in ledger_rows(call_env.root)] == [
        ("settled", "ui_translation", 0.25)]


def test_relative_socket_timeout_alone_still_creates_no_operation_deadline(call_env, monkeypatch):
    spend_preparation(call_env, monkeypatch, 111)
    with ua.usage_scope(ua.UsageScope(drive_root=call_env.root, task_id="bare", root_task_id="bare")):
        message, _ = call_env.client.chat([{"role": "user", "content": "hello"}],
                                        "openai-compatible::unseen-light", timeout=5)
    assert message["content"] == "Useful title" and len(call_env.sends) == 1
    assert call_env.sends[0]["timeout"] == 5


def at(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat()


def no_proxy_timeouts(monkeypatch, content="Useful title"):
    """The production no-proxy client with only its network transport in memory: each request's HTTP timeout."""
    import httpx

    from ouroboros import net_transport

    timeouts = []

    def respond(request):
        timeouts.append(request.extensions["timeout"])
        return httpx.Response(200, json={
            "id": "fixture-generation", "object": "chat.completion", "created": 1, "model": "unseen-light",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.25}})

    monkeypatch.setattr(net_transport, "remote_httpx_transport", lambda *a, **k: httpx.MockTransport(respond))
    return timeouts


def test_place_reply_safety_check_ends_by_the_task_deadline_safety_already_uses(call_env, monkeypatch, supervisor):
    """The reply check runs on the loop thread, outside any tool window. Safety already ends its slot wait and
    its retry at the task deadline; the send itself used to keep the whole safety timeout (#572)."""
    from ouroboros.config import get_safety_call_timeout_sec

    monkeypatch.setattr(supervisor.module, "_safety_model_call", REAL_SAFETY_CALL)
    monkeypatch.setattr(LLMClient, "_resolve_remote_target", lambda self, model: dict(call_env.route))
    monkeypatch.setattr(LLMClient, "_get_remote_client", lambda self, target: call_env.sdk)
    call_env.sdk.chat.completions.create = lambda **kwargs: call_env.sends.append(kwargs) or AssembledResponse({
        "id": "verdict", "choices": [{"message": {"role": "assistant", "content": '{"status":"SAFE","reason":"ok"}'},
                                      "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.01}})
    supervisor.ctx.task_metadata["deadline_at"] = at(120)
    spend_preparation(call_env, monkeypatch, 105)
    reply = {"text": "Here is the answer", "destination": "room", "place_id": "place"}
    assert supervisor.module.check_safety("place_reply", reply, ctx=supervisor.ctx) == (True, "")
    assert get_safety_call_timeout_sec() == 60 and [send["timeout"] for send in call_env.sends] == [15]


@pytest.mark.parametrize("elapsed", ["preparation", "slot"])
def test_verdict_extraction_keeps_its_finalization_reserve_after_preparation_or_a_slot_wait(
        call_env, monkeypatch, elapsed):
    """Extraction refuses inside deadline − grace and projects its timeout from it, once, before the send."""
    from ouroboros import review_verdict_extraction as extraction

    timeouts = no_proxy_timeouts(monkeypatch)
    monkeypatch.setattr("ouroboros.route_choice.following_route", lambda _role: ("openai-compatible::unseen-light", False))
    with ua.usage_scope(ua.UsageScope(drive_root=call_env.root, task_id="review", root_task_id="review")), \
            model_wait.calendar_scope(at(300)), \
            spend_until(call_env, monkeypatch, elapsed, 110) as started:  # review custody's raw request deadline
        extraction._extract_verdict_via_light_model("The change looks fine.", llm=call_env.client, deadline_at=at(300))
    # Projected at 100: 300 − 120 (grace) − 100 = 80 s; about 10 s later only 70 s of that window remain.
    assert [(timeout["read"], timeout["connect"]) for timeout in timeouts] == [(pytest.approx(180 - started[0]), 30)]
    assert started[0] >= 110 and ledger_rows(call_env.root)[-1]["state"] == "settled"


@pytest.mark.parametrize("elapsed", ["preparation", "slot"])
def test_vision_caption_keeps_its_reserve_after_image_preparation_or_a_slot_wait(call_env, monkeypatch, elapsed):
    """The caption refuses inside the loop deadline − grace and projects its timeout from it before preparing."""
    from ouroboros import vision_routing

    timeouts = no_proxy_timeouts(monkeypatch, content="A red square.")
    monkeypatch.setattr(deadline_utils, "time", SimpleNamespace(time=lambda: call_env.now[0]))  # epoch deadline_ts
    image = "data:image/png;base64,iVBORw0KGgo="
    monkeypatch.setattr(vision_routing, "prepare_caption_image", lambda *a: (
        "openai-compatible::unseen-light", image, "pixel-digest", "", ""))
    monkeypatch.setattr(vision_routing, "prepare_messages_for_send", lambda messages, **kwargs: messages)
    with ua.usage_scope(ua.UsageScope(drive_root=call_env.root, task_id="loop", root_task_id="loop")), \
            spend_until(call_env, monkeypatch, elapsed, 110) as started:
        caption, failure = vision_routing._caption_for_block(
            {"type": "image_url", "image_url": {"url": image}}, ctx=SimpleNamespace(deadline_ts=300.0),
            llm=call_env.client, accumulated_usage={})
    assert (caption, failure) == ("A red square.", "")
    # min(90, 300 − 120 − 100) = 80 s projected; about 10 s later the send has 70 s.
    assert [(timeout["read"], timeout["connect"]) for timeout in timeouts] == [(pytest.approx(180 - started[0]), 30)]
    assert started[0] >= 110


def light_extraction(call_env, monkeypatch, *, until, owner=True, cancel=False):
    """The review substrate's real verdict extraction, as a review inside a task calls it: its window is the
    review deadline less the grace, 300 − 120 = 180, and its preparation runs to ``until``."""
    from ouroboros import cancel_intents
    from ouroboros.task_results import write_task_result

    write_task_result(call_env.root, "review", "running", root_task_id="review")  # the owner's Pause authority
    timeouts = no_proxy_timeouts(monkeypatch, content="[]")
    monkeypatch.setattr("ouroboros.route_choice.following_route", lambda _role: ("openai-compatible::unseen-light", False))
    spend_preparation(call_env, monkeypatch, until)
    task = {"id": "review", "root_task_id": "review", "deadline_at": at(300)}
    waiter = (model_wait.task_model_wait_scope(task=task, drive_root=call_env.root, event_queue=None,
                                               worker_slot_held=False) if owner else contextlib.nullcontext())
    with ua.usage_scope(ua.UsageScope(drive_root=call_env.root, task_id="review", root_task_id="review")), waiter:
        if cancel:
            cancel_intents.request_cancel(call_env.root, "review", source="extraction-test")
        result = review_verdict_extraction.canonicalize_session_verdict(
            "The change looks fine; I found nothing to fix.", conformance_passed=False,
            llm=call_env.client, deadline_at=at(300))
    return result, timeouts


@pytest.mark.parametrize("owner", [True, False], ids=["wait_owner", "bare"])
def test_verdict_extraction_whose_window_ends_in_preparation_returns_its_own_deadline_result(call_env, monkeypatch,
                                                                                               owner):
    """Spent while it records its candidate, the extraction sends nothing and gives the deadline_exhausted result it
    already gives before admission; the review keeps its own unparsed text. A task's wait owner used to turn that
    refusal into the task's deadline control, and without one its reason was lost."""
    (_text, method, usage), timeouts = light_extraction(call_env, monkeypatch, until=181, owner=owner)
    assert (method, usage) == ("unparsed", {"model": "openai-compatible::unseen-light",
                                            "reason_code": "deadline_exhausted", "dispatch": "not_dispatched"})
    assert timeouts == [] and [row["state"] for row in ledger_rows(call_env.root)] == ["released"]


@pytest.mark.parametrize("until,cancel,reason", [(301, False, "deadline"), (110, True, "cancelled")],
                         ids=["task_deadline", "stop"])
def test_verdict_extraction_keeps_its_tasks_own_controls(call_env, monkeypatch, until, cancel, reason):
    with pytest.raises(model_wait.ModelWaitInterrupted) as interrupted:
        light_extraction(call_env, monkeypatch, until=until, cancel=cancel)
    assert interrupted.value.control_reason == reason


PIXEL = ("data:image/png;base64,"
         "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAAC0lEQVR4nGNgAAIAAAUAAXpeqz8AAAAASUVORK5CYII=")


@pytest.mark.parametrize("image", [True, False], ids=["captioned", "text_only"])
def test_a_send_time_caption_refused_at_its_window_ends_mains_round_as_mains_own_send_does(call_env, monkeypatch,
                                                                                          image):
    """The same cutoff refuses either physical request. If it is spent while preparing a caption, Main has no
    attempt of its own yet and returns the reserve outcome for finalization. The text-only control spends it
    after reserving Main's own physical request, so its typed interruption still reaches the caller."""
    from ouroboros.task_results import write_task_result

    write_task_result(call_env.root, "main", "running", root_task_id="main")  # the owner's Pause authority
    monkeypatch.setenv("OUROBOROS_IMAGE_INPUT_MODE", "caption")
    timeouts = no_proxy_timeouts(monkeypatch, content="A red square.")
    monkeypatch.setattr(deadline_utils, "time", SimpleNamespace(time=lambda: call_env.now[0]))  # epoch deadline_ts
    monkeypatch.setattr(vision_routing, "prepare_caption_image", lambda *a: (
        "openai-compatible::unseen-light", PIXEL, "pixel-digest", "", ""))
    spend_preparation(call_env, monkeypatch, 181)
    content = [{"type": "text", "text": "What is on the picture?"},
               *([{"type": "image_url", "image_url": {"url": PIXEL}}] if image else [])]
    task = {"id": "main", "root_task_id": "main", "deadline_at": at(300)}
    usage = {}
    end = contextlib.nullcontext() if image else pytest.raises(model_wait.ModelWaitInterrupted)
    with ua.usage_scope(ua.UsageScope(drive_root=call_env.root, task_id="main", root_task_id="main")), \
            model_wait.task_model_wait_scope(task=task, drive_root=call_env.root, event_queue=None,
                                             worker_slot_held=False), \
            end as interrupted:
        outcome = loop_llm_call.call_llm_with_retry(
            call_env.client, [{"role": "user", "content": content}], "openai-compatible::unseen-light", None,
            "medium", 1, call_env.root / "logs", "main", 1, None, usage, "task",
            deadline_ts=300.0, transport_reserve_sec=120.0)
    if image:
        assert outcome == (None, None)
        assert usage["reason_code"] == usage["_last_llm_error_kind"] == "deadline_exhausted"
    else:
        assert interrupted.value.control_reason == "deadline"
    assert (timeouts, call_env.sends) == ([], [])
    assert [row["state"] for row in ledger_rows(call_env.root)] == ["released"]


def accepted_operation(call_env, monkeypatch, *, done_at, lose="", stop_at=None):
    """The engine gateway alone: its operation, accepted at 100, runs on the controlled clock. Each read moves it on
    30 s and it finishes at ``done_at``; ``lose`` drops the create reply (the window ends meanwhile) or one read past
    the window; ``stop_at`` is when the owner presses Stop. Cancel requests record when they came."""
    from ouroboros import cancel_intents
    from ouroboros import llm_claudexor as transport
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from tests.test_llm_claudexor import Gateway, result

    gateway, lost = Gateway(results=[result(cash=0, knowledge="exact")]), []
    gateway.pending, gateway.cancelled_at = True, []
    create, read, cancel = gateway.create_model_operation, gateway.get_model_operation, gateway.cancel_model_operation

    def creating(*args, **kwargs):
        if lose == "create" and not lost:
            lost.append(call_env.now[0])
            call_env.now[0], gateway.lose_create = 190, True
        return create(*args, **kwargs)

    def reading(operation_id, **kwargs):
        call_env.now[0] += 30
        if stop_at is not None and call_env.now[0] >= stop_at:
            cancel_intents.request_cancel(call_env.root, call_env.task, source="accepted-operation-test")
        gateway.pending = call_env.now[0] < done_at
        if lose == "read" and not lost and call_env.now[0] > 180:
            lost.append(call_env.now[0])
            raise ClaudexorUnavailable("daemon_unreachable", "controlled lost read")
        return read(operation_id, **kwargs)

    def cancelling(operation_id, **kwargs):
        gateway.cancelled_at.append(call_env.now[0])
        return cancel(operation_id, **kwargs)

    gateway.create_model_operation, gateway.get_model_operation = creating, reading
    gateway.cancel_model_operation = cancelling
    monkeypatch.setattr(transport, "ensure_owned_gateway", lambda **kwargs: gateway)
    monkeypatch.setattr(transport.config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0.001)
    monkeypatch.setattr(call_env.client, "_resolve_remote_target", LLMClient()._resolve_remote_target)
    return gateway


@contextlib.contextmanager
def task_wait_owner(call_env, task_id):
    """The task's real wait owner, its deadline at 300, and its Stop/Pause authority on disk."""
    from ouroboros.task_results import write_task_result

    call_env.task = task_id
    write_task_result(call_env.root, task_id, "running", root_task_id=task_id)
    task = {"id": task_id, "root_task_id": task_id, "deadline_at": at(300)}
    with ua.usage_scope(ua.UsageScope(drive_root=call_env.root, task_id=task_id, root_task_id=task_id)), \
            model_wait.task_model_wait_scope(task=task, drive_root=call_env.root, event_queue=None,
                                             worker_slot_held=False):
        yield


def managed_caption(call_env, monkeypatch):
    """Main's preparation captions its image on a managed route; the caption's window is 300 − 120 = 180."""
    from tests.test_llm_claudexor import MODEL

    monkeypatch.setattr(deadline_utils, "time", SimpleNamespace(time=lambda: call_env.now[0]))  # epoch deadline_ts
    monkeypatch.setattr(vision_routing, "prepare_caption_image", lambda *a: (MODEL, PIXEL, "pixel-digest", "", ""))
    monkeypatch.setattr(vision_routing, "prepare_messages_for_send", lambda messages, **kwargs: messages)
    with task_wait_owner(call_env, "main"):
        return vision_routing._caption_for_block({"type": "image_url", "image_url": {"url": PIXEL}},
                                                 ctx=SimpleNamespace(deadline_ts=300.0), llm=call_env.client,
                                                 accumulated_usage={})


def collected_once(call_env, gateway):
    """One upload, one generation under one idempotency key, no cancel request, one ACK, one settled row."""
    assert gateway.cancels == [] and len(gateway.uploads) == 1 and len(gateway.accepted_operations) == 1
    assert set(gateway.creates) == {gateway.uploads[0][1]} and len(gateway.acks) == 1
    assert [row["state"] for row in ledger_rows(call_env.root)] == ["settled"]


@pytest.mark.parametrize("lose", ["", "create", "read"], ids=["running", "lost_create", "lost_read"])
def test_an_accepted_caption_outlives_its_own_window_on_the_same_operation(call_env, monkeypatch, lose):
    """Accepted at 100, the caption is still running when its window ends at 180 and finishes at 250, before the
    task's own deadline at 300. That window only admitted the send: the task's wait owner used to read it as a
    deadline and request the operation's cancellation. A lost create reply or read past 180 rejoins it too."""
    gateway = accepted_operation(call_env, monkeypatch, done_at=250, lose=lose)
    assert managed_caption(call_env, monkeypatch) == ("Ответ 🐍", "")
    collected_once(call_env, gateway)
    assert call_env.now[0] >= 250 and len(gateway.creates) == 1
    assert gateway.lookups == (gateway.creates if lose == "create" else [])


@pytest.mark.parametrize("done_at,stop_at,reason,cancelled_at", [
    (400, None, "deadline", None),  # no time remains for cancellation
    (400, 220, "cancelled", 220),  # the owner's Stop, after the caption's window ended
], ids=["task_deadline", "stop"])
def test_the_tasks_own_deadline_and_stop_end_the_wait_for_an_accepted_caption(call_env, monkeypatch, done_at, stop_at,
                                                                          reason, cancelled_at):
    gateway = accepted_operation(call_env, monkeypatch, done_at=done_at, stop_at=stop_at)
    with pytest.raises(model_wait.ModelWaitInterrupted) as interrupted:
        managed_caption(call_env, monkeypatch)
    assert interrupted.value.control_reason == reason
    assert gateway.cancelled_at == ([] if cancelled_at is None else [cancelled_at])
    assert gateway.cancels == ([] if cancelled_at is None else [("op-0", "host_cancelled")])
    assert len(gateway.creates) == 1 and gateway.acks == []


def test_a_caption_window_spent_before_its_create_still_sends_nothing(call_env, monkeypatch):
    """Preparation runs to 181: the same window refuses the first create, positively unsent, as before."""
    gateway = accepted_operation(call_env, monkeypatch, done_at=250)
    spend_preparation(call_env, monkeypatch, 181)
    with pytest.raises(model_wait.ModelWaitInterrupted) as interrupted:
        managed_caption(call_env, monkeypatch)
    assert interrupted.value.control_reason == "deadline"
    assert (gateway.uploads, gateway.creates, gateway.cancels) == ([], [], [])
    assert [row["state"] for row in ledger_rows(call_env.root)] == ["released"]


def test_an_accepted_verdict_extraction_outlives_its_own_window(call_env, monkeypatch):
    """The same class: the review deadline 300 less the 120 s grace admits the managed extraction at 100; it
    finishes at 250, before the review's own deadline, on its one operation."""
    from tests.test_llm_claudexor import MODEL

    gateway = accepted_operation(call_env, monkeypatch, done_at=250)
    monkeypatch.setattr("ouroboros.route_choice.following_route", lambda _role: (MODEL, False))
    with task_wait_owner(call_env, "review"):
        review_verdict_extraction.canonicalize_session_verdict(
            "The change looks fine; I found nothing to fix.", conformance_passed=False,
            llm=call_env.client, deadline_at=at(300))
    collected_once(call_env, gateway)


@pytest.mark.parametrize("bound", ["caller_deadline_ts", "caller_dispatch_deadline_ts"])
def test_only_a_callers_own_deadline_ends_the_wait_for_an_accepted_operation(call_env, monkeypatch, bound):
    """A hard deadline ends the wait without another POST. A send window lets the operation finish."""
    from tests.test_llm_claudexor import MODEL

    gateway = accepted_operation(call_env, monkeypatch, done_at=250)
    with task_wait_owner(call_env, "main"), contextlib.ExitStack() as stack:
        if bound == "caller_deadline_ts":
            interrupted = stack.enter_context(pytest.raises(model_wait.ModelWaitInterrupted))
        arguments = {"messages": [{"role": "user", "content": "hi"}], "model": MODEL, bound: 180.0}
        message, _usage = call_env.client.chat(**arguments)
    assert not gateway.cancelled_at and len(gateway.creates) == 1
    if bound == "caller_deadline_ts":
        assert interrupted.value.control_reason == "deadline" and gateway.acks == []
    else:
        assert message["content"] == "Ответ 🐍"
        collected_once(call_env, gateway)


def test_verdict_extraction_window_spent_between_admission_and_post(call_env, monkeypatch):
    from ouroboros import claudexor_credit_dispatch as credit
    from ouroboros.llm_attempt import _PhysicalSendNotStarted
    from tests.test_llm_claudexor import MODEL

    gateway = accepted_operation(call_env, monkeypatch, done_at=250)
    admit = credit.admit_raw_create

    failures, settle = [], ua._terminalize_failed_attempt

    def record(reservation, error, *args, **kwargs):
        failures.append(error)
        return settle(reservation, error, *args, **kwargs)

    def slow_admission(invocation):
        admit(invocation)
        call_env.now[0] = 181  # past the extraction cutoff, inside the task's finalization reserve

    monkeypatch.setattr(ua, "_terminalize_failed_attempt", record)
    monkeypatch.setattr(credit, "admit_raw_create", slow_admission)
    monkeypatch.setattr("ouroboros.route_choice.following_route", lambda _role: (MODEL, False))
    with task_wait_owner(call_env, "review"):
        _, method, usage = review_verdict_extraction.canonicalize_session_verdict(
            "The change looks fine.", conformance_passed=False, llm=call_env.client, deadline_at=at(300))
    assert not gateway.creates and [row["state"] for row in ledger_rows(call_env.root)] == ["released"]
    assert (method, usage) == ("unparsed", {"model": MODEL, "reason_code": "deadline_exhausted",
                                             "dispatch": "not_dispatched"})
    assert len(failures) == 1 and isinstance(failures[0], _PhysicalSendNotStarted)
