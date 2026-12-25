"""Host service calls ask no reasoning of the person's own model (council 28.11, decisions 2 and 4).

The measurement behind it (S18): on a local Qwen 3.5 9B the project-name call spent all 256 tokens reasoning,
returned no name and held the model's one slot 6.2 s while the person waited. On a model of the person's own (the
built-in one, or their own llama.cpp, vLLM, SGLang or Ollama server on a private or tailnet address) project naming,
UI translation and verdict extraction send effort ``none``; every other route keeps ``low``. The call
sites ask for ``SERVICE_EFFORT`` and the client chooses on the route each attempt finally takes (a Light override, a
retry after a model change). Safety and the memory draft are not changed here.

``none`` reaches each local wire in the form that server reads: on a compatible server ``reasoning_effort`` (llama.cpp)
with ``chat_template_kwargs.enable_thinking: false`` beside it (vLLM and SGLang with a Qwen template); on the built-in
server the switch alone, handed to whichever formatter is selected, counted and sent alike, and there Main's own work
sends it true at every other effort: Main on the built-in model reasons, and Gemma 4's template and the shipped
Qwen3.5-9B preset's do not reason unless told, while service calls keep the template's default; native Ollama's
``think: false`` (``tests/test_llm_ollama_wire.py``). Each explicit refusal of a field costs one retry with the form the
server takes, the attempt records the mode actually sent, evidence learned with the switch binds to that form, and a
timeout never resends. A one-send rail gets exactly one more send when a local server refuses part of none's form,
the host's own choice.

A project name that would wait in the named turn's own local slot (the built-in model, or a server whose local engine
stated its window) is not asked of the model: a standing name stays, else the request's first words name the turn
(``fallback_project_name``), never over a name already saved.

The refusal bodies are SYNTHETIC (the OpenAI unknown-argument wording, FastAPI validation bodies, Go and serde
decoder wording); nothing here reaches a model, a server or a socket.
"""

from __future__ import annotations

import asyncio
import copy
import json
import sys
import threading
import time
import types
from types import SimpleNamespace

import httpx
import openai
import pytest

from ouroboros.llm import LLMClient
from ouroboros.llm_openai_compatible import SERVICE_EFFORT
from tests import test_chat_effort_carriage as carriage
from tests._ollama import install_http as install_http
from tests.test_chat_effort_carriage import _chat
from tests.test_chat_effort_carriage import route as route
from tests.test_local_context_evidence import _lookahead_setup
from tests.test_local_context_evidence import manager as manager
from tests.test_transport_b_stream_deadlines import completion
from tests.test_transport_b_stream_deadlines import isolated as isolated

LAN = "http://192.168.1.20:8080/v1"
SWITCH = {"enable_thinking": False}
# Main's route per kind: (model, use_local, settings). The own server is a compatible connection on the home network.
MAIN = {
    "built-in": ("qwen3.5-9b-q8", True, {}),
    "own server": ("openai-compatible::qwen3.5-9b", False, {"OPENAI_COMPATIBLE_BASE_URL": LAN}),
    "cloud": ("openai/gpt-5.2", False, {"OPENROUTER_API_KEY": "fixture-not-live"}),
}
KINDS = [("built-in", "none"), ("own server", "none"), ("cloud", "low")]


def _main_on(monkeypatch, kind):
    """Main on ``kind``'s route and an empty Light slot, which follows Main's route; ``(model, use_local)``."""
    model, use_local, settings = MAIN[kind]
    monkeypatch.setenv("OUROBOROS_MODEL", model)
    monkeypatch.setenv("USE_LOCAL_MAIN", "true" if use_local else "false")
    for key in ("OUROBOROS_MODEL_LIGHT", "USE_LOCAL_LIGHT", "OPENAI_COMPATIBLE_BASE_URL", "OPENAI_COMPATIBLE_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    for key, value in settings.items():
        monkeypatch.setenv(key, value)
    return model, use_local


class _Light:
    """A Light client that answers every call with ``content`` and keeps what it was asked."""

    def __init__(self, content, usage=None):
        self.content, self.usage, self.calls = content, usage, []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        usage = {"response_finish_reason": "stop"} if self.usage is None else dict(self.usage)
        return {"role": "assistant", "content": self.content}, usage


# ---------------------------------------------------------------------------
# Which routes are the person's own model
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(("model", "use_local", "base_url", "effort"), [
    ("qwen3.5-9b-q8", True, "", "none"),
    ("openai-compatible::qwen3.5-9b", False, LAN, "none"),
    ("openai-compatible::qwen3.5:9b", False, "http://127.0.0.1:11434/v1", "none"),
    ("openai-compatible::qwen3.5-9b", False, "http://100.101.102.103:8000/v1", "none"),
    ("openai-compatible::qwen3.5-9b", False, "http://gpu-box.tail1234.ts.net:8000/v1", "none"),
    ("openai-compatible::qwen3.5-9b", False, "https://gateway.example/v1", "low"),
    ("openai/gpt-5.2", False, "", "low"),
    ("claudexor::codex=gpt-6.2-astra", False, "", "low"),
], ids=["built-in", "home-network-server", "ollama-on-this-computer", "tailnet-address", "tailnet-name",
        "compatible-cloud-gateway", "openrouter", "subscription-engine-on-loopback"])
def test_the_service_effort_is_none_on_the_persons_own_model_and_low_elsewhere(
        monkeypatch, model, use_local, base_url, effort):
    from ouroboros.llm_openai_compatible import local_endpoint, resolve_service_effort, service_call_effort

    monkeypatch.delenv("OPENAI_COMPATIBLE_API_KEY", raising=False)
    if base_url:
        monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", base_url)
    else:
        monkeypatch.delenv("OPENAI_COMPATIBLE_BASE_URL", raising=False)
    assert service_call_effort(model, use_local) == effort
    assert bool(local_endpoint(model, use_local)) is (effort == "none")
    assert resolve_service_effort(SERVICE_EFFORT, model, use_local) == effort
    assert resolve_service_effort("high", model, use_local) == "high"  # an explicit effort passes unchanged


def test_one_address_is_one_server_and_the_built_in_model_is_its_own():
    """The address names the server a call queues on: every built-in call shares the built-in one, and an own
    server's spelling is normalized as the wire evidence names an endpoint."""
    from ouroboros.llm_openai_compatible import local_endpoint
    from ouroboros.model_concurrency import built_in_route

    assert local_endpoint("main-model", True) == local_endpoint("light-model", True)
    assert local_endpoint("any", True) == built_in_route()["base_url"]


# ---------------------------------------------------------------------------
# The three service calls ask the service effort; the client chooses it on the route it sends on
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["built-in", "own server", "cloud"])
def test_project_naming_asks_the_service_effort(monkeypatch, kind):
    from ouroboros import project_naming

    _model, use_local = _main_on(monkeypatch, kind)
    light = _Light("Weekly totals")
    assert project_naming.llm_project_name("Build the weekly totals report", llm_client=light) == "Weekly totals"
    assert [(call["use_local"], call["reasoning_effort"]) for call in light.calls] == [(use_local, SERVICE_EFFORT)]


@pytest.mark.parametrize("kind", ["built-in", "own server", "cloud"])
def test_ui_translation_asks_the_service_effort(tmp_path, monkeypatch, kind):
    from ouroboros import ui_translation

    _model, use_local = _main_on(monkeypatch, kind)
    light = _Light('{"greeting": "Привет"}')
    ui_translation._call_light(tmp_path, [{"role": "user", "content": "Translate"}], client=light)
    assert [(call["use_local"], call["reasoning_effort"]) for call in light.calls] == [(use_local, SERVICE_EFFORT)]


@pytest.mark.parametrize("kind", ["built-in", "own server", "cloud"])
def test_verdict_extraction_asks_the_service_effort(monkeypatch, kind):
    from ouroboros.review_verdict_extraction import _extract_verdict_via_light_model

    _model, use_local = _main_on(monkeypatch, kind)
    light = _Light("[]")
    _extract_verdict_via_light_model("I read the change and the touched files; it is clean.", llm=light)
    assert [(call["use_local"], call["reasoning_effort"]) for call in light.calls] == [(use_local, SERVICE_EFFORT)]


# The private gateway of ``tests/test_chat_effort_carriage.py`` (127.0.0.1, admitted to /v1, naming no program) and
# its cloud gateway (https://vllm.invalid).
OWN_SERVER, CLOUD_GATEWAY = "ollama", "openai-compatible"


@pytest.mark.parametrize(("provider", "effort", "switch"), [(OWN_SERVER, "none", True), (CLOUD_GATEWAY, "low", False)],
                         ids=["own-server", "cloud-gateway"])
def test_the_client_chooses_the_service_effort_on_the_route_it_sends_on(isolated, route, provider, effort, switch):
    client, model, sent = route(provider)
    _chat(client, model, SERVICE_EFFORT)
    assert [(body["reasoning_effort"], body.get("chat_template_kwargs")) for body in sent] == [
        (effort, SWITCH if switch else None)]


@pytest.mark.parametrize("first_local", [True, False], ids=["built-in-to-cloud-gateway", "cloud-to-own-server"])
def test_a_light_override_takes_the_service_effort_of_its_own_route(isolated, route, monkeypatch, first_local):
    """A live owner choice for Light (a wait card's switch) moves the call; its effort moves with it."""
    from ouroboros import model_wait, review_verdict_extraction, task_results

    client, model, sent = route(CLOUD_GATEWAY if first_local else OWN_SERVER, no_proxy=True)
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "openai/gpt-5.2")
    monkeypatch.setenv("USE_LOCAL_LIGHT", "true" if first_local else "false")
    task_results.write_task_result(isolated, "stream-task", task_results.STATUS_RUNNING)
    with model_wait.task_model_wait_scope(task={"id": "stream-task"}, drive_root=isolated,
                                          event_queue=None, worker_slot_held=False) as owner:
        owner.overrides["light"] = {"model": model, "use_local": False, "model_account_override": None}
        review_verdict_extraction._extract_verdict_via_light_model("My review is clean.", llm=client)
    assert [body["reasoning_effort"] for body in sent] == ["low" if first_local else "none"]


def test_the_built_in_model_is_sent_its_switch_for_the_service_effort(monkeypatch, tmp_path):
    from ouroboros import llm_local, local_model, usage_accounting

    sent = []
    client = LLMClient(api_key="unused")
    monkeypatch.setattr(local_model, "get_manager", lambda: SimpleNamespace(serving_context_evidence=lambda: {}))
    monkeypatch.setattr(llm_local, "local_context_limits", lambda maximum, evidence=None: (0, maximum))
    monkeypatch.setattr(client, "_get_local_client", lambda: SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=lambda **payload: sent.append(payload) or SimpleNamespace(
            model_dump=lambda: {"choices": [{"message": {"role": "assistant", "content": "ok"},
                                             "finish_reason": "stop"}], "usage": {}})))))
    with usage_accounting.usage_scope(usage_accounting.UsageScope(drive_root=tmp_path, task_id="built-in-service")):
        _message, usage = client.chat(messages=[{"role": "user", "content": "Name this"}], model="local",
                                      use_local=True, reasoning_effort=SERVICE_EFFORT, max_tokens=32)
    assert sent[0]["extra_body"] == {"chat_template_kwargs": SWITCH} and usage["effort"]["requested"] == "none"


# ---------------------------------------------------------------------------
# ``none`` on the wire of the person's own server, and its recovery
# ---------------------------------------------------------------------------

UNRECOGNIZED = {"error": {"type": "invalid_request_error", "param": "chat_template_kwargs",
                          "message": "Unrecognized request argument supplied: chat_template_kwargs"}}
FORBIDDEN = {"detail": [{"type": "extra_forbidden", "loc": ["body", "chat_template_kwargs"],
                         "msg": "Extra inputs are not permitted", "input": SWITCH}]}


def _refusal(param, message=None, *, status=400, **error):
    return httpx.Response(status, json={"error": {
        "type": "invalid_request_error", "param": param,
        "message": message or f"Unrecognized request argument supplied: {param}", **error}})


def _serve(monkeypatch, decide, content="done"):
    """The own server answers each body with ``decide(body)``'s refusal, else with ``content``."""
    def answer(payload, _script):
        refused = decide(payload)
        if refused is not None:
            return refused
        reply = completion()
        reply["choices"][0]["message"]["content"] = content
        return httpx.Response(200, json=reply)

    monkeypatch.setattr(carriage, "_answer", answer)


def _forms(sent):
    return [(body.get("reasoning_effort"), body.get("chat_template_kwargs")) for body in sent]


@pytest.mark.parametrize(("provider", "effort", "switch"), [
    (OWN_SERVER, "none", True), (OWN_SERVER, "low", False), (CLOUD_GATEWAY, "none", False),
], ids=["own-server-none", "own-server-low", "cloud-gateway-none"])
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_none_carries_the_template_switch_beside_the_effort_only_to_a_local_server(
        isolated, route, provider, effort, switch, asynchronous):
    client, model, sent = route(provider, asynchronous=asynchronous)
    _message, usage = _chat(client, model, effort, asynchronous=asynchronous)
    assert len(sent) == 1 and sent[0]["reasoning_effort"] == effort  # llama.cpp's own field stays
    assert sent[0].get("chat_template_kwargs") == (SWITCH if switch else None)
    assert usage["effort"]["sent"] == {"reasoning_effort": effort,
                                       **({"extra_body.chat_template_kwargs": SWITCH} if switch else {})}


@pytest.mark.parametrize(("status", "body"), [(400, UNRECOGNIZED), (422, FORBIDDEN)],
                         ids=["unrecognized-argument", "extra-forbidden"])
def test_a_server_refusing_the_template_field_loses_it_once_and_the_attempt_says_what_was_sent(
        isolated, route, status, body):
    client, model, sent = route(OWN_SERVER, script=[httpx.Response(status, json=body)])
    message, usage = _chat(client, model, "none")
    assert message["content"] == "done"
    assert [("chat_template_kwargs" in each, each["reasoning_effort"]) for each in sent] == [
        (True, "none"), (False, "none")]
    assert usage["effort"]["sent"] == {"reasoning_effort": "none"}  # the mode actually applied
    assert '"extra_body.chat_template_kwargs"' in json.dumps(usage["request_wire"]["applied_actions"])
    # The exact route remembers: its next call starts without the field and pays no second refusal.
    again, _model, again_sent = route(OWN_SERVER)
    _chat(again, model, "none")
    assert len(again_sent) == 1 and "chat_template_kwargs" not in again_sent[0]


def test_a_timeout_is_never_a_reason_to_resend(isolated):
    """A ``none`` call that times out was sent once, its switch on it; nothing resends it in another form."""
    from ouroboros.request_wire_recovery import request_wire_call_scope

    target = {"provider": "openai-compatible", "resolved_model": "qwen3.5-9b",
              "usage_model": "openai-compatible/qwen3.5-9b", "base_url": LAN,
              "supports_openrouter_extensions": False, "supports_generation_cost": False}
    client = LLMClient(api_key="unused")
    kwargs = client._build_remote_kwargs(dict(target), [{"role": "user", "content": "Name this"}], "none", 64,
                                         "auto", None, None, skip_capability_fetch=True)
    sent = []

    def create(**candidate):
        candidate.pop("timeout", None)
        sent.append(copy.deepcopy(candidate))
        raise openai.APITimeoutError(request=httpx.Request("POST", f"{LAN}/chat/completions"))

    with request_wire_call_scope(), pytest.raises(Exception) as failed:
        client._create_chat_completion_with_retries(create, kwargs, target)
    chain, error = [], failed.value
    while error is not None:
        chain.append(type(error))
        error = error.__cause__ or error.__context__
    assert openai.APITimeoutError in chain
    assert len(sent) == 1 and sent[0]["extra_body"]["chat_template_kwargs"] == SWITCH


def _knows_neither(first):
    """A strict server that knows neither field of none's pair, refusing ``first`` before the other."""
    order = ("reasoning_effort", "chat_template_kwargs")
    order = order if first == "effort" else order[::-1]

    def decide(body):
        return next((_refusal(name) for name in order if name in body), None)
    return decide


def _refuses(field):
    return lambda body: _refusal(field) if field in body else None


def _floor_is_low(body):
    """A server allowing only low, medium and high, whose positive effort needs thinking left on."""
    if body.get("reasoning_effort") == "none":
        return _refusal("reasoning_effort", "Invalid value for reasoning_effort. Allowed values: low, medium, high",
                        value="none", allowed_values=["low", "medium", "high"])
    if body.get("reasoning_effort") and "chat_template_kwargs" in body:
        return _refusal("reasoning_effort", "The requested positive effort requires thinking")
    return None


@pytest.mark.parametrize("first", ["effort", "switch"])
@pytest.mark.parametrize("learned_by_main", [False, True], ids=["fresh", "after-main-learned"])
def test_a_server_that_knows_neither_field_is_reached_in_either_order(isolated, route, monkeypatch, first,
                                                                       learned_by_main):
    """Each refused field costs its one retry, the mode sent is recorded, and the route learns both drops; a Main
    turn's own learned drop of its effort never strands the service call."""
    _serve(monkeypatch, _knows_neither(first))
    if learned_by_main:
        client, model, sent = route(OWN_SERVER)
        _chat(client, model, "medium")
        assert _forms(sent) == [("medium", None), (None, None)]
    client, model, sent = route(OWN_SERVER)
    message, usage = _chat(client, model, "none")
    assert message["content"] == "done" and _forms(sent)[-1] == (None, None) and len(sent) == 3
    assert usage["effort"]["sent"] == {} and usage["request_wire"]["applied_effort"] == "provider_default"
    again, _model, again_sent = route(OWN_SERVER)
    _chat(again, model, "none")
    assert _forms(again_sent) == [(None, None)]  # both drops learned for this form of the route


@pytest.mark.parametrize("message", [
    'json: unknown field "chat_template_kwargs"',
    "unknown field `chat_template_kwargs`, expected one of `model`, `messages`, `max_tokens`, `temperature`, "
    "`reasoning_effort`",
], ids=["go", "serde"])
@pytest.mark.parametrize("typed", [True, False], ids=["typed-param", "no-param"])
def test_an_unknown_field_refusal_drops_exactly_the_field_it_names(isolated, route, monkeypatch, message, typed):
    def decide(body):
        if "chat_template_kwargs" in body:
            return httpx.Response(400, json={"error": {"message": message, "type": "invalid_request_error",
                                                       **({"param": "chat_template_kwargs"} if typed else {})}})
        return None

    _serve(monkeypatch, decide)
    client, model, sent = route(OWN_SERVER)
    _chat(client, model, "none", temperature=0.2)
    assert [(form, body.get("temperature")) for form, body in zip(_forms(sent), sent)] == [
        (("none", SWITCH), 0.2), (("none", None), 0.2)]  # serde lists other fields: only the named one goes


def test_a_pydantic_extra_forbidden_refusal_of_the_effort_drops_that_field(isolated, route, monkeypatch):
    """Pydantic echoes a refused field's input ("none"): that is no refusal of the value."""
    refused = {"detail": [{"type": "extra_forbidden", "loc": ["body", "reasoning_effort"],
                           "msg": "Extra inputs are not permitted", "input": "none"}]}
    _serve(monkeypatch, lambda body: httpx.Response(422, json=refused) if "reasoning_effort" in body else None)
    client, model, sent = route(OWN_SERVER)
    _chat(client, model, "none")
    assert _forms(sent) == [("none", SWITCH), (None, SWITCH)]


def test_a_refusal_of_the_pair_binds_to_that_form_and_leaves_safety_and_main_their_levels(
        isolated, route, monkeypatch):
    """A server taking each field alone but not both: the naming call learns to send the switch alone, and that
    evidence binds to the form with the switch, so Safety's ``low`` and Main's ``high`` still reach the server."""
    from ouroboros import project_naming, safety

    def decide(body):
        if "reasoning_effort" in body and "chat_template_kwargs" in body:
            return _refusal("reasoning_effort", "reasoning_effort is not supported together with chat_template_kwargs")
        return None

    _serve(monkeypatch, decide)
    client, model, sent = route(OWN_SERVER)
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", model)
    monkeypatch.setenv("USE_LOCAL_LIGHT", "false")
    assert project_naming.llm_project_name("Build the report", llm_client=client) == "done"
    assert _forms(sent) == [("none", SWITCH), (None, SWITCH)]
    start = len(sent)
    message, _usage = safety._safety_model_call(
        client=client, ctx=SimpleNamespace(drive_root=isolated), tool_name="read_file", light_model=model,
        use_local=False, call_type="safety_supervisor", system_prompt="Assess the operation.",
        user_prompt="Read the report.", on_usage=lambda usage: None)
    assert message["content"] == "done"
    assert _chat(client, model, "high", model_role="main")[0]["content"] == "done"
    assert _forms(sent[start:]) == [("low", None), ("high", None)]


def test_the_switch_left_alone_is_recorded_as_none_sent_and_replayed(isolated, route, monkeypatch):
    _serve(monkeypatch, _refuses("reasoning_effort"))
    for attempt in (1, 2):
        client, model, sent = route(OWN_SERVER)
        _message, usage = _chat(client, model, "none")
        assert _forms(sent)[-1] == (None, SWITCH) and len(sent) == (2 if attempt == 1 else 1)
        assert usage["effort"]["sent"] == {"extra_body.chat_template_kwargs": SWITCH}
        assert usage["request_wire"]["applied_effort"] == "none"  # the mode the switch applies, not a default


def test_a_server_whose_floor_is_low_gets_one_coherent_request_sent_and_replayed(isolated, route, monkeypatch):
    """A server allowing only low, medium and high: the retry asks ``low`` without the switch none derived, and so does
    every later call that replays the learned floor."""
    _serve(monkeypatch, _floor_is_low)
    client, model, sent = route(OWN_SERVER)
    _message, usage = _chat(client, model, "none")
    assert _forms(sent) == [("none", SWITCH), ("low", None)] and usage["effort"]["sent"] == {"reasoning_effort": "low"}
    again, _model, again_sent = route(OWN_SERVER)
    _chat(again, model, "none")
    assert _forms(again_sent) == [("low", None)]


@pytest.mark.parametrize("service", ["verdict", "conversion name"])
@pytest.mark.parametrize(("provider", "server", "answered", "forms"), [
    (OWN_SERVER, _refuses("chat_template_kwargs"), True, [("none", SWITCH), ("none", None)]),
    (OWN_SERVER, _refuses("reasoning_effort"), True, [("none", SWITCH), (None, SWITCH)]),
    (OWN_SERVER, _floor_is_low, True, [("none", SWITCH), ("low", None)]),
    (OWN_SERVER, _knows_neither("switch"), False, [("none", SWITCH), ("none", None)]),
    (OWN_SERVER, _knows_neither("effort"), False, [("none", SWITCH), (None, SWITCH)]),
    (CLOUD_GATEWAY, _refuses("reasoning_effort"), False, [("low", None)]),
], ids=["switch-refused", "effort-refused", "floor-low", "switch-then-effort", "effort-then-switch",
        "cloud-low-refused"])
def test_a_one_send_rail_gets_one_more_send_only_to_repair_nones_local_form(isolated, route, monkeypatch, service,
                                                                            provider, server, answered, forms):
    """Verdict extraction and a conversion's name may send once. Where the host sent none's local form (the effort with
    its template switch) and the server refused part of it, the repair is the host's and costs the rail exactly one
    more send; a second refusal ends it, and so does a refusal where the host sent its usual form (``low``)."""
    from ouroboros import project_naming, review_verdict_extraction

    expected = "[]" if service == "verdict" else "Weekly totals"
    _serve(monkeypatch, server, content=expected)
    client, model, sent = route(provider, no_proxy=service == "verdict")
    for key in ("OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT"):
        monkeypatch.setenv(key, model)
    for key in ("USE_LOCAL_MAIN", "USE_LOCAL_LIGHT"):
        monkeypatch.setenv(key, "false")
    # A name has seconds, and the first refusal saves what it taught before the second send: more than that on a busy disk.
    monkeypatch.setattr(project_naming, "_naming_timeout_sec", lambda: 300.0)
    monkeypatch.setattr(project_naming, "_naming_async_timeout_sec", lambda: 300.0)
    if service == "verdict":
        result = review_verdict_extraction._extract_verdict_via_light_model(
            "I read the code and found no defects.", llm=client)[0]
    else:
        result = asyncio.run(project_naming.llm_project_name_async("Build the weekly totals report", llm_client=client))
    assert _forms(sent) == forms
    assert (result == expected) is answered


# ---------------------------------------------------------------------------
# The built-in model: the switch is counted as it is sent
# ---------------------------------------------------------------------------

def _completion(content):
    return {"id": "local", "object": "chat.completion", "created": 0, "model": "local-model",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 42, "completion_tokens": 3, "total_tokens": 45}}


@pytest.mark.parametrize(("effort", "model_role", "work_role", "switch"), [
    ("none", "", "", {"enable_thinking": False}), ("low", "", "", None), ("low", "safety", "", None),
    ("high", "light", "", None), ("none", "main", "", {"enable_thinking": False}),
    ("low", "main", "", {"enable_thinking": True}), ("high", "lead", "", {"enable_thinking": True}),
    ("medium", "fallback:0", "main", {"enable_thinking": True}), ("none", "fallback:0", "lead", {"enable_thinking": False}),
    ("low", "fallback:0", "", None), ("medium", "fallback:1", "subagent:reader", None),
], ids=["none", "low-unnamed", "low-safety", "high-light", "none-main", "low-main", "high-lead", "medium-mains-fallback",
        "none-leads-fallback", "low-safetys-fallback", "medium-a-childs-fallback"])
@pytest.mark.parametrize("entry", ["chat", "chat_async"])
def test_the_built_in_model_counts_and_sends_one_template_switch(manager, monkeypatch, tmp_path, effort, model_role,
                                                                 work_role, switch, entry):
    """The count (``/extras/measure_chat``) and the generation the SDK sends carry the same switch, and the
    count's fingerprint names it: off for ``none``; on for any other effort of Main's own work, on its fallback rows
    too (the loop names the work a ``fallback:N`` send serves; Safety's own chain names none); for any other call no
    switch, the template's own default (Safety's 60 s and 2,000 tokens assume it). Both client entries alike (review
    gtc-r3, Fable F: ``chat_async`` passes ``work_role`` on as ``chat`` does)."""
    from ouroboros import usage_accounting
    from ouroboros.local_model_server import input_fingerprint

    session = _lookahead_setup(manager, monkeypatch, tmp_path, 8766, 8766)
    counted, wire = [], []

    def count(url, json, **_kwargs):
        counted.append(copy.deepcopy(json))
        return SimpleNamespace(status_code=200, json=lambda: {
            "supported": True, "input_is_exact": True, "input_tokens": 42, "context_window": 16384,
            "process_id": 123, "native_input_sha256": input_fingerprint(json)})

    def respond(request):
        wire.append(json.loads(request.content))
        return httpx.Response(200, json=_completion("Weekly totals"))

    session.post.side_effect = count
    sdk = openai.OpenAI(api_key="local", base_url="http://127.0.0.1:8766/v1", max_retries=0,
                        http_client=httpx.Client(transport=httpx.MockTransport(respond)))
    client = LLMClient(api_key="unused")
    monkeypatch.setattr(client, "_get_local_client", lambda: sdk)
    request = dict(messages=[{"role": "user", "content": "Name this"}], model="local", use_local=True,
                   reasoning_effort=effort, max_tokens=64, model_role=model_role,
                   **({"work_role": work_role} if work_role else {}))
    with usage_accounting.usage_scope(usage_accounting.UsageScope(drive_root=tmp_path, task_id="built-in-switch")):
        message, usage = (asyncio.run(client.chat_async(**request)) if entry == "chat_async"
                          else client.chat(**request))
    sdk.close()
    assert message["content"] == "Weekly totals" and len(counted) == len(wire) == 1
    assert (counted[0].get("extra_body") or {}).get("chat_template_kwargs") == switch  # the counted candidate
    assert wire[0].get("chat_template_kwargs") == switch  # the SDK puts it at the top of the sent body
    assert input_fingerprint(counted[0]) == input_fingerprint(wire[0])
    assert usage["effort"]["sent"] == ({"extra_body.chat_template_kwargs": switch} if switch else {})


@pytest.mark.parametrize("effort", ["none", "minimal", "low", "medium", "high", "xhigh", "max", None])
def test_mains_own_work_on_the_built_in_model_is_told_to_reason_at_every_effort_but_none(effort):
    """Gemma 4's template reasons only when told (``enable_thinking | default(false)``), and so does the shipped
    Qwen3.5-9B preset's; llama.cpp's own server tells every template true unless asked otherwise (b12421 ``chat.h``).
    So Main's own work on the built-in server is told at every effort; every other call keeps ``none``'s switch alone,
    its default the template's own, as on the person's own server."""
    from ouroboros.llm_local import carry_template_effort

    main, other = {}, {}
    carry_template_effort(main, effort, keeps_reasoning=True)
    carry_template_effort(other, effort)
    assert main == {"extra_body": {"chat_template_kwargs": {"enable_thinking": effort != "none"}}}
    assert other == ({"extra_body": {"chat_template_kwargs": SWITCH}} if effort == "none" else {})


def test_a_budget_lookahead_prices_the_switch_its_send_will_carry(monkeypatch):
    """Main's lookahead (``task_pacing``) prepares the candidate with its role, a fallback row's with the role whose
    work it serves, so its price is of the switch Main's send carries; a service role's lookahead carries none."""
    from ouroboros import task_pacing

    seen = []

    class Lane:
        def _prepared_local_candidate(self, *args, model_role="", **kwargs):
            seen.append(model_role)
            raise RuntimeError("stop here")

    for role, work in (("main", ""), ("safety", ""), ("fallback:0", "main"), ("fallback:0", "")):
        with pytest.raises(RuntimeError, match="stop here"):
            task_pacing.prospective_wrapup_attempt_request(
                llm=Lane(), messages=[{"role": "user", "content": "hi"}], model="local", reasoning_effort="high",
                use_local=True, model_role=role, **({"work_role": work} if work else {}))
    assert seen == ["main", "safety", "main", "fallback:0"]


@pytest.mark.parametrize(("metadata", "role", "work"), [
    ({}, "fallback:0", "main"),  # a root's fallback row serves Main's own work
    ({"lead": {"source": "owner", "model": "x", "use_local": False}}, "fallback:1", "lead"),  # this work's model
    ({"model_role": "consciousness"}, "fallback:0", "consciousness"),  # a Consciousness wake's row stays its own
    ({"configured_subagent": {"selected_subagent_id": "reader", "route": {"kind": "api_model"}}}, "fallback:0",
     "subagent:reader"),
    ({}, "main", None), ({}, "safety", None),  # no fallback row: the send's own role, nothing more to name
], ids=["root", "lead", "consciousness", "configured-child", "main", "safety"])
def test_the_loops_send_options_name_the_work_a_fallback_row_serves(metadata, role, work):
    """The one seam the round's call, its wrap-up and the lookahead ask a send's options from
    (``model_slots.send_processing_options``) names a ``fallback:N`` row's work by the work's own binding, so Main's
    own work keeps its template switch on the built-in model as a fallback; the loop's rows of other work, and Safety's
    chain, which asks no options here, stay their own."""
    from ouroboros.model_slots import send_processing_options

    options = send_processing_options(metadata, "local", True, role)
    assert options.get("work_role") == work


def test_a_fallback_rows_options_reach_the_call_and_the_wrap_up_alike(monkeypatch):
    """The loop's call takes the options whole (``loop_llm_call.call_llm_with_retry``), as the wrap-up's lookahead
    and forced send take ``task_pacing.wrapup_model_options``: a Main root acting on a fallback row names Main."""
    import inspect

    from ouroboros import task_pacing
    from ouroboros.loop_llm_call import call_llm_with_retry

    assert "work_role" in inspect.signature(call_llm_with_retry).parameters
    assert "work_role" in inspect.signature(task_pacing.prospective_wrapup_attempt_request).parameters
    owner = SimpleNamespace(task_metadata={}, context_fit_plan=SimpleNamespace(model_role="fallback:0"),
                            model_turn_state=None)
    ctx = SimpleNamespace(tools=SimpleNamespace(_ctx=owner), model_role="", active_model="local",
                          active_use_local=True)
    options = task_pacing.wrapup_model_options(ctx)
    assert (options["model_role"], options["work_role"]) == ("fallback:0", "main")


def test_the_input_fingerprint_names_the_template_switch_in_either_carrier():
    from ouroboros.local_model_server import input_fingerprint

    plain = {"model": "local-model", "messages": [{"role": "user", "content": "Name this"}], "tools": None}
    candidate = {**plain, "extra_body": {"chat_template_kwargs": SWITCH}}  # the host's SDK candidate
    body = {**plain, "chat_template_kwargs": SWITCH}  # the body the server receives
    assert input_fingerprint(candidate) == input_fingerprint(body) != input_fingerprint(plain)
    assert input_fingerprint({**plain, "chat_template_kwargs": {}}) == input_fingerprint(plain)


def _vendor_modules(monkeypatch, Formatter):
    """Stand-ins for llama-cpp-python 0.3.38's chat formats: a ``Jinja2ChatFormatter`` class and the generic factory
    that builds every formatter's handler, whose extra keywords reach the formatter."""
    def build(chat_formatter):
        def chat_completion_handler(*, messages, **kwargs):
            return chat_formatter(messages=messages, **kwargs)
        return chat_completion_handler

    package, module = types.ModuleType("llama_cpp"), types.ModuleType("llama_cpp.llama_chat_format")
    module.Jinja2ChatFormatter, module.chat_formatter_to_chat_completion_handler = Formatter, build
    package.llama_chat_format = module
    monkeypatch.setitem(sys.modules, "llama_cpp", package)
    monkeypatch.setitem(sys.modules, "llama_cpp.llama_chat_format", module)
    return package, module


@pytest.fixture
def vendor_formatter(monkeypatch):
    """The stand-in formats with the owned server's patches installed, before any handler is built."""
    from ouroboros import local_model_server

    rendered = []

    class Formatter:
        def __call__(self, *, messages, **kwargs):
            if kwargs.get("tools") is not local_model_server._CONTROL_TOOLS:  # a formatter's control renders
                rendered.append({key: value for key, value in kwargs.items() if key == "enable_thinking"})
            return "prompt"

    _package, module = _vendor_modules(monkeypatch, Formatter)
    local_model_server.install_served_formatter_call()
    return SimpleNamespace(Formatter=Formatter, module=module, rendered=rendered)


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/extras/measure_chat"])
def test_the_owned_server_hands_a_requests_template_switch_to_the_formatter(vendor_formatter, path):
    """The vendor request model ignores fields it does not declare and ``Llama.create_chat_completion`` takes none
    of its own (0.3.38), so the owned server reads ``chat_template_kwargs`` from the body and binds it while that
    request is served, across the vendor's worker thread; the body reaches the vendor unchanged."""
    from starlette.applications import Starlette
    from starlette.concurrency import run_in_threadpool
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    from ouroboros.local_model_server import with_template_arguments

    received = []
    handler = vendor_formatter.module.chat_formatter_to_chat_completion_handler(vendor_formatter.Formatter())

    async def vendor(request):  # the vendor route: reads its own body, generates in a worker thread
        received.append(json.loads(await request.body() or b"null"))
        await run_in_threadpool(handler, messages=[])
        return JSONResponse({})

    app = with_template_arguments(Starlette(routes=[Route(path, vendor, methods=["GET", "POST"])]))
    payloads = [{"model": "local-model", "messages": [], "chat_template_kwargs": SWITCH},
                {"model": "local-model", "messages": [], "extra_body": {"chat_template_kwargs": SWITCH}},
                {"model": "local-model", "messages": []}]

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local") as client:
            for payload in payloads:
                assert (await client.post(path, json=payload)).status_code == 200
            assert (await client.get(path)).status_code == 200

    asyncio.run(run())
    assert vendor_formatter.rendered == [SWITCH, SWITCH, {}, {}]
    assert received == [*payloads, None]
    handler(messages=[])
    assert vendor_formatter.rendered[-1] == {}  # bound only while its request is served


def test_the_formatter_is_patched_once_and_a_callers_own_arguments_pass_through(vendor_formatter):
    from ouroboros import local_model_server

    first, factory = vendor_formatter.Formatter.__call__, vendor_formatter.module.chat_formatter_to_chat_completion_handler
    local_model_server.install_served_formatter_call()
    assert vendor_formatter.Formatter.__call__ is first
    assert vendor_formatter.module.chat_formatter_to_chat_completion_handler is factory
    factory(vendor_formatter.Formatter())(messages=[], enable_thinking=True)  # a count passes its payload's own
    assert vendor_formatter.rendered == [{"enable_thinking": True}]


def test_whichever_formatter_is_selected_takes_the_requests_switch_over_the_models_default(vendor_formatter):
    """0.3.38 builds a GGUF template's handler and an ``hf-tokenizer-config`` one with the same factory, and hands a
    model's own ``chat_template_kwargs`` to the handler as keywords: the request's switch reaches either formatter
    and outranks that default, at count and at generation alike."""
    from starlette.applications import Starlette
    from starlette.concurrency import run_in_threadpool
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    from ouroboros.local_model_server import with_template_arguments

    seen = []

    def tokenizer_config_format(*, messages, **kwargs):  # a plain function that renders its keywords
        seen.append(kwargs.get("enable_thinking"))
        return "prompt"

    build = vendor_formatter.module.chat_formatter_to_chat_completion_handler
    handlers = [build(tokenizer_config_format), build(vendor_formatter.Formatter())]

    async def generate(request):  # the model's own default, as 0.3.38's server/model.py hands it on
        for handler in handlers:
            await run_in_threadpool(handler, messages=[], enable_thinking=True)
        return JSONResponse({})

    app = with_template_arguments(Starlette(routes=[Route("/v1/chat/completions", generate, methods=["POST"])]))

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local") as client:
            for payload in ({"chat_template_kwargs": SWITCH}, {}):
                assert (await client.post("/v1/chat/completions", json={"model": "m", **payload})).status_code == 200

    asyncio.run(run())
    assert seen == [False, True]
    assert vendor_formatter.rendered == [SWITCH, {"enable_thinking": True}]


def test_main_serves_an_app_that_carries_template_arguments(monkeypatch):
    """``main`` builds the vendor's app through its own ``create_app``, wrapped by the carrier (Opus A1, PR-S3 r1)."""
    from starlette.applications import Starlette

    from ouroboros import local_model_server

    class Formatter:
        def __call__(self, *, messages, **kwargs):
            return messages

    built = []
    package, _module = _vendor_modules(monkeypatch, Formatter)
    server_package, server_main = types.ModuleType("llama_cpp.server"), types.ModuleType("llama_cpp.server.__main__")
    server_package.app = types.SimpleNamespace(_llama_proxy=None)
    server_main.create_app = lambda *a, **k: Starlette()
    server_main.main = lambda: built.append(server_main.create_app())  # the vendor's CLI builds its app this way
    package.server, server_package.__main__ = server_package, server_main
    monkeypatch.setitem(sys.modules, "llama_cpp.server", server_package)
    monkeypatch.setitem(sys.modules, "llama_cpp.server.__main__", server_main)
    monkeypatch.setattr(local_model_server, "with_measurement_route", lambda app, **_kw: app)  # needs the real vendor
    local_model_server.main()
    [app] = built
    assert local_model_server.TemplateArgumentsCarrier in [middleware.cls for middleware in app.user_middleware]


def test_the_qwen_template_closes_its_think_block_on_the_carried_switch():
    """The Qwen 3.5 GGUF template (fixture from llama.cpp b12421) rendered through the owned server's call: the
    switch closes the think block before the answer; without it the template opens one."""
    jinja2 = pytest.importorskip("jinja2")  # a dev dependency; the app's own commit gate may lack it
    from pathlib import Path

    from jinja2.sandbox import ImmutableSandboxedEnvironment

    from ouroboros.local_model_server import served_formatter_call

    template = (Path(__file__).parent / "fixtures" / "local_reasoning"
                / "llama-b12421-qwen35-9b-chat-template.jinja").read_text(encoding="utf-8")
    compiled = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(template)
    assert jinja2  # the import is the guard

    def render(_self, *, messages, **kwargs):
        return compiled.render(messages=messages, add_generation_prompt=True, **kwargs)

    call = served_formatter_call(render)
    messages = [{"role": "user", "content": "Name this project"}]
    assert call(None, messages=messages, **SWITCH).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert call(None, messages=messages).endswith("<|im_start|>assistant\n<think>\n")


# ---------------------------------------------------------------------------
# A project name that would wait in the turn's own local slot is not asked of the model
# ---------------------------------------------------------------------------

def _settled(task_id):
    for _ in range(500):
        if not any(thread.name in (f"namer-{task_id}", f"namer-call-{task_id}") for thread in threading.enumerate()):
            return
        time.sleep(0.01)
    pytest.fail(f"the namer of {task_id} did not settle")


def _asked_through(monkeypatch, light):
    """Every naming call reaches ``light`` as its client (never by rebinding ``ouroboros.llm.LLMClient``)."""
    from ouroboros import project_naming

    namer = project_naming.llm_project_name
    monkeypatch.setattr(project_naming, "llm_project_name",
                        lambda *args, **kwargs: namer(*args, **{**kwargs, "llm_client": light}))


def _engine_stated(monkeypatch, tmp_path, model, *, acknowledged=False):
    """A local engine stated its own window for ``model``'s route, as a window read records it (``server_metadata``);
    ``acknowledged`` adds the owner's own window for that route on top."""
    from ouroboros import capability_evidence as ce
    from ouroboros.llm_routing import resolve_target

    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)
    route = resolve_target(model)["capability_route"]
    fp = ce.route_fingerprint(provider=route["provider"], model=route["model"], base_url=route["base_url"])
    ce._store_evidence(tmp_path, "probes", fp, ce.CapabilityEvidence(
        80000, ce.STATUS_CONFIRMED, ce.SOURCE_SERVER_METADATA, fp, route["model"], route["provider"],
        ts=ce.utc_now_iso()).to_json())
    if acknowledged:
        ce.record_owner_ack(tmp_path, provider=route["provider"], base_url=route["base_url"], model=route["model"],
                            window_tokens=64000)


@pytest.mark.parametrize(("kind", "acknowledged"), [("built-in", False), ("own server", False), ("own server", True)],
                         ids=["built-in", "own-server", "own-server-window-acknowledged"])
def test_a_turn_whose_light_shares_its_local_slot_is_named_without_a_model_call(tmp_path, monkeypatch, kind,
                                                                               acknowledged):
    from ouroboros import project_naming
    from ouroboros import task_results as results

    model, _use_local = _main_on(monkeypatch, kind)  # an empty Light follows Main onto its slot
    if kind == "own server":  # llama.cpp, vLLM or Ollama stated its window there, under the owner's own if any
        _engine_stated(monkeypatch, tmp_path, model, acknowledged=acknowledged)
    light = _Light("Coined title")
    _asked_through(monkeypatch, light)
    results.write_task_result(tmp_path, "turn", results.STATUS_RUNNING)
    named, request = [], "Build the weekly totals report from the shop exports"
    project_naming.spawn_turn_namer(tmp_path, "turn", request, broadcast=named.append)
    _settled("turn")
    stored = results.load_task_result(tmp_path, "turn")
    assert light.calls == []
    assert stored["suggested_name"] == project_naming.fallback_project_name(request)
    assert not stored.get("model_coined_name")
    assert named == [{"type": "task_named", "task_id": "turn", "suggested_name": stored["suggested_name"]}]


def test_a_gateway_on_a_private_address_keeps_its_naming_call(tmp_path, monkeypatch):
    """No local engine stated a window there (a gateway forwarding to a cloud model): no model slot is shared."""
    from ouroboros import capability_evidence as ce
    from ouroboros import project_naming
    from ouroboros import task_results as results

    _main_on(monkeypatch, "own server")
    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)
    light = _Light("Weekly totals")
    _asked_through(monkeypatch, light)
    results.write_task_result(tmp_path, "gateway", results.STATUS_RUNNING)
    project_naming.spawn_turn_namer(tmp_path, "gateway", "Build the weekly totals report")
    _settled("gateway")
    assert [(call["use_local"], call["reasoning_effort"]) for call in light.calls] == [(False, SERVICE_EFFORT)]
    assert results.load_task_result(tmp_path, "gateway")["model_coined_name"] == "Weekly totals"


@pytest.mark.parametrize("light_runs_here", [False, True], ids=["light-forwarded-to-the-cloud", "light-local-too"])
def test_a_light_model_ollama_forwards_to_the_cloud_keeps_its_naming_call(tmp_path, monkeypatch, light_runs_here):
    """Review r6 (М1): Main and Light on one Ollama address, each model by its own ``/api/show`` record. A Light model
    Ollama forwards to the cloud computes nowhere near the turn's engine and shares no queue with it, so its naming
    call is made; a Light model that runs there too would wait behind the turn, so the name is coined without a model
    call, as before."""
    from ouroboros import capability_evidence as ce
    from ouroboros import project_naming
    from ouroboros import task_results as results
    from ouroboros.llm_ollama_policy import native_target_key
    from ouroboros.llm_routing import resolve_target

    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)
    main, light_model = "openai-compatible::qwen3.5:9b", "openai-compatible::deepseek-v3.1:671b-cloud"
    monkeypatch.delenv("OPENAI_COMPATIBLE_API_KEY", raising=False)
    for key, value in {"OUROBOROS_MODEL": main, "USE_LOCAL_MAIN": "false", "OUROBOROS_MODEL_LIGHT": light_model,
                       "USE_LOCAL_LIGHT": "false", "OPENAI_COMPATIBLE_BASE_URL": "http://127.0.0.1:11434/v1"}.items():
        monkeypatch.setenv(key, value)
    for model, local in ((main, True), (light_model, light_runs_here)):
        ce._store_evidence(tmp_path, "native_protocols", native_target_key(resolve_target(model)),
                           {"protocol": "ollama", "version": "0.40.16", "local_model": local})
    light = _Light("Weekly totals")
    _asked_through(monkeypatch, light)
    results.write_task_result(tmp_path, "ollama", results.STATUS_RUNNING)
    request = "Build the weekly totals report"
    project_naming.spawn_turn_namer(tmp_path, "ollama", request)
    _settled("ollama")
    stored = results.load_task_result(tmp_path, "ollama")
    if light_runs_here:
        assert light.calls == [] and stored["suggested_name"] == project_naming.fallback_project_name(request)
    else:
        assert [call["model"] for call in light.calls] == [light_model]
        assert stored["model_coined_name"] == "Weekly totals"


@pytest.mark.parametrize("light_kind, shared", [("same Ollama without /v1", True), ("cloud model there", False)])
def test_the_naming_check_and_the_model_queue_read_one_identity(monkeypatch, light_kind, shared):
    """Review r6 (Astra, with М1): naming and the model queue decide "shares the slot" by one identity, the queue's own
    key of a local engine (``model_concurrency.engine_address``). One Ollama spelled with and without ``/v1`` is one
    queue, so the naming call waits there and is skipped; a Light model the same Ollama forwards to the cloud is in no
    engine's queue, so its call is kept. The queue says the same of both pairs."""
    from ouroboros import llm_routing, model_concurrency as mc, project_naming

    local = {"provider": "openai-compatible", "api_key": "", "keyless": True,
             "ollama_record": {"protocol": "ollama", "local_model": True}}
    turn = {**local, "base_url": "http://127.0.0.1:11434/v1", "resolved_model": "main",
            "usage_model": "openai-compatible::main"}
    light = ({**local, "base_url": "http://localhost:11434", "resolved_model": "light",
              "usage_model": "openai-compatible::light"} if light_kind == "same Ollama without /v1" else
             {**turn, "resolved_model": "light", "usage_model": "openai-compatible::light",
              "ollama_record": {"protocol": "ollama", "local_model": False}})
    monkeypatch.setattr(llm_routing, "resolve_target", lambda model: turn if model == "main" else light)
    assert project_naming._light_shares_turn_slot(("light", False), {"model": "main", "use_local": False}) is shared
    assert (mc._route_digest("light", False, light) == mc._route_digest("main", False, turn)) is shared


def test_a_standing_name_stays_and_no_thread_starts(tmp_path, monkeypatch):
    from ouroboros import project_naming
    from ouroboros import task_results as results

    _main_on(monkeypatch, "built-in")
    light = _Light("Coined title")
    _asked_through(monkeypatch, light)
    results.write_task_result(tmp_path, "named", results.STATUS_RUNNING, suggested_name="Weekly totals")
    named = []
    project_naming.spawn_turn_namer(tmp_path, "named", "Build the weekly totals report", broadcast=named.append,
                                    fallback_candidates=("Weekly totals",))
    assert not any(thread.name.startswith("namer-") and thread.name.endswith("-named")
                   for thread in threading.enumerate())  # decided before any thread
    _settled("named")
    assert (light.calls, named) == ([], [])
    assert results.load_task_result(tmp_path, "named")["suggested_name"] == "Weekly totals"


def test_a_fallback_never_overwrites_a_name_already_saved(tmp_path, monkeypatch):
    """A resumed turn's own object may carry no name while its record holds a coined one: the fallback leaves it."""
    from ouroboros import project_naming
    from ouroboros import task_results as results

    _main_on(monkeypatch, "built-in")
    monkeypatch.setattr(project_naming, "llm_project_name", lambda *a, **k: pytest.fail("no model on a shared slot"))
    results.write_task_result(tmp_path, "resumed", results.STATUS_RUNNING,
                              suggested_name="Weekly totals", model_coined_name="Weekly totals")
    named = []
    project_naming.spawn_turn_namer(tmp_path, "resumed", "Rebuild the report from the latest exports",
                                    broadcast=named.append, fallback_candidates=("",))
    _settled("resumed")
    stored = results.load_task_result(tmp_path, "resumed")
    assert (stored["suggested_name"], stored.get("model_coined_name"), named) == ("Weekly totals", "Weekly totals", [])


def test_a_light_model_on_another_server_keeps_its_call(tmp_path, monkeypatch):
    from ouroboros import project_naming
    from ouroboros import task_results as results

    _main_on(monkeypatch, "built-in")
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "openai-compatible::qwen3.5-2b")  # its own box unchecked
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "http://192.168.1.30:8080/v1")
    light = _Light("Weekly totals")
    _asked_through(monkeypatch, light)
    results.write_task_result(tmp_path, "other", results.STATUS_RUNNING)
    project_naming.spawn_turn_namer(tmp_path, "other", "Build the weekly totals report")
    _settled("other")
    assert [(call["model"], call["use_local"], call["reasoning_effort"]) for call in light.calls] == [
        ("openai-compatible::qwen3.5-2b", False, SERVICE_EFFORT)]
    assert results.load_task_result(tmp_path, "other")["model_coined_name"] == "Weekly totals"


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "[::1]"])
def test_loopback_names_of_one_server_are_one_slot(tmp_path, monkeypatch, host):
    """Main on the built-in model at port 8766, Light on a compatible connection to that same port by another name."""
    from ouroboros import project_naming
    from ouroboros import task_results as results

    monkeypatch.setenv("LOCAL_MODEL_PORT", "8766")
    _main_on(monkeypatch, "built-in")
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "openai-compatible::custom-gguf")
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", f"http://{host}:8766/v1")
    light = _Light("Coined title")
    _asked_through(monkeypatch, light)
    results.write_task_result(tmp_path, "alias", results.STATUS_RUNNING)
    request = "Build the weekly report from the exports"
    project_naming.spawn_turn_namer(tmp_path, "alias", request)
    _settled("alias")
    assert light.calls == []
    assert results.load_task_result(tmp_path, "alias")["suggested_name"] == project_naming.fallback_project_name(request)


def test_the_naming_call_uses_the_light_binding_its_slot_check_read(tmp_path, monkeypatch):
    """A Settings save between the check and the thread does not move the call onto the slot the check cleared."""
    from ouroboros import project_naming
    from ouroboros import task_results as results

    _main_on(monkeypatch, "built-in")
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "openai-compatible::qwen")
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", LAN)
    light = _Light("Model title")
    _asked_through(monkeypatch, light)
    results.write_task_result(tmp_path, "slot-check", results.STATUS_RUNNING)
    held, real_thread = [], threading.Thread

    def schedule(*args, **kwargs):
        thread = real_thread(*args, **kwargs)
        if kwargs.get("name") != "namer-slot-check":
            return thread
        held.append(thread)
        return SimpleNamespace(start=lambda: None)

    with monkeypatch.context() as scheduling:
        scheduling.setattr(project_naming.threading, "Thread", schedule)
        project_naming.spawn_turn_namer(tmp_path, "slot-check", "Build the weekly report")
    monkeypatch.setenv("USE_LOCAL_LIGHT", "true")  # Light moves onto the built-in model, Main's slot
    held[0].start()
    held[0].join(timeout=5)
    assert [(call["model"], call["use_local"]) for call in light.calls] == [("openai-compatible::qwen", False)]


def test_the_send_reuses_the_producers_one_scoped_selection(tmp_path, monkeypatch):
    """The skip decision and the send's binding answer one scoped reading: the route is selected once, in
    the producer, and the worker thread reuses that whole binding (model, lane, account) without selecting
    again from whatever the document says when it runs. Nothing here reaches a model, a server or a socket."""
    from ouroboros import project_naming
    from ouroboros import task_results as results

    _main_on(monkeypatch, "cloud")
    readings = []
    real_route = project_naming._light_naming_route

    def one_reading(explicit_local, read=None):
        readings.append(explicit_local)
        return real_route(explicit_local, read)

    monkeypatch.setattr(project_naming, "_light_naming_route", one_reading)
    light = _Light("Model title")
    _asked_through(monkeypatch, light)
    results.write_task_result(tmp_path, "one-selection", results.STATUS_RUNNING)
    project_naming.spawn_turn_namer(tmp_path, "one-selection", "Build the weekly report")
    _settled("one-selection")
    assert readings == [None]  # the producer's one reading; the worker thread selected nothing
    assert [(call["model"], call["use_local"], call["model_account_override"]) for call in light.calls] == [
        ("openai/gpt-5.2", False, "")]
    assert results.load_task_result(tmp_path, "one-selection")["model_coined_name"] == "Model title"


def test_the_slot_check_reads_the_scope_the_binding_came_from(tmp_path, monkeypatch):
    """The skip decision answers the scope's one pinned reading, not a fresh take after it."""
    from ouroboros import project_naming, route_choice
    from ouroboros import task_results as results

    _main_on(monkeypatch, "built-in")
    monkeypatch.setenv("USE_LOCAL_LIGHT", "true")
    pinned_at_check = []
    real_check = project_naming._light_shares_turn_slot

    def witnessed(light, turn_lead):
        pinned_at_check.append(route_choice.pinned_route_environ() is not None)
        return real_check(light, turn_lead)

    monkeypatch.setattr(project_naming, "_light_shares_turn_slot", witnessed)
    monkeypatch.setattr(project_naming, "llm_project_name", lambda *a, **k: pytest.fail("no model on a shared slot"))
    results.write_task_result(tmp_path, "scoped", results.STATUS_RUNNING)
    project_naming.spawn_turn_namer(tmp_path, "scoped", "Build the weekly report")
    _settled("scoped")
    assert pinned_at_check == [True]


@pytest.mark.parametrize(("main", "turn", "asked"), [
    ("cloud", ("qwen3.5-9b-q8", True), []),
    ("built-in", ("openai/gpt-5.2", False), [(True, SERVICE_EFFORT)]),
], ids=["local-choice-under-a-cloud-main", "cloud-choice-under-a-local-main"])
def test_the_slot_compared_is_the_one_the_turn_itself_runs_on(tmp_path, monkeypatch, main, turn, asked):
    """A Main chat that chose a model of its own runs there whatever Main is configured to (its ``lead``). A turn on
    the built-in model shares it with a Light that runs there too, even under a cloud Main; a turn that chose a cloud
    model leaves the built-in model to Light, whose call stays (its effort chosen on Light's route: none)."""
    from ouroboros import project_naming
    from ouroboros import task_results as results

    _main_on(monkeypatch, main)
    monkeypatch.setenv("USE_LOCAL_LIGHT", "true")  # an empty Light on the built-in model, under either Main
    light = _Light("Weekly totals")
    _asked_through(monkeypatch, light)
    results.write_task_result(tmp_path, "chosen", results.STATUS_RUNNING)
    request = "Build the weekly totals report"
    project_naming.spawn_turn_namer(tmp_path, "chosen", request,
                                    turn_lead={"source": "room", "model": turn[0], "use_local": turn[1]})
    _settled("chosen")
    assert [(call["use_local"], call["reasoning_effort"]) for call in light.calls] == asked
    stored = results.load_task_result(tmp_path, "chosen")
    assert stored["suggested_name"] == ("Weekly totals" if asked else project_naming.fallback_project_name(request))


@pytest.mark.parametrize("entry", ["chat", "chat_async"])
def test_a_positional_caller_keeps_every_parameter_in_its_place(monkeypatch, tmp_path, entry):
    """Review gtc-r3, Astra: ``work_role`` follows every parameter the client's entries had, so a caller passing them
    by position (``chat_async``'s ``response_format`` last among them) binds them as before, and the built-in lane
    answers."""
    import inspect

    from ouroboros import llm_local, local_model, usage_accounting

    client = LLMClient(api_key="unused")
    monkeypatch.setattr(local_model, "get_manager", lambda: SimpleNamespace(serving_context_evidence=lambda **_: {}))
    monkeypatch.setattr(llm_local, "local_context_limits", lambda maximum, evidence=None: (0, maximum))
    monkeypatch.setattr(client, "_get_local_client", lambda: SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=lambda **_payload: SimpleNamespace(model_dump=lambda: _completion("OK"))))))
    parameters = inspect.signature(getattr(LLMClient, entry)).parameters
    names = [name for name in parameters if name != "self"]
    given = {"messages": [{"role": "user", "content": "hi"}], "model": "local", "use_local": True, "max_tokens": 32,
             "response_format": {"type": "json_object"}}
    # The entry's parameters as they stood before ``work_role``, every one by position (keyword-only ones never are).
    positional = [given.get(name, parameters[name].default) for name in names
                  if name != "work_role" and parameters[name].kind is not parameters[name].KEYWORD_ONLY]
    call = getattr(client, entry)
    with usage_accounting.usage_scope(usage_accounting.UsageScope(drive_root=tmp_path, task_id="positional")):
        reply = asyncio.run(call(*positional)) if entry == "chat_async" else call(*positional)
    assert reply[0]["content"] == "OK"
    assert [name for name in names if parameters[name].kind is not parameters[name].KEYWORD_ONLY][-1] == "work_role"
