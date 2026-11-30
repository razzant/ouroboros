"""Host service calls ask no reasoning of the person's own model (council 28.11, decisions 2 and 4).

The measurement behind it (S18): on a local Qwen 3.5 9B the project-name call spent all 256 tokens reasoning,
returned no name and held the model's one slot 6.2 s while the person waited. On a model of the person's own (the
built-in one, or their own llama.cpp, vLLM, SGLang or Ollama server on a private or tailnet address) project naming,
UI translation, semantic dedup and verdict extraction send effort ``none``; every other route keeps ``low``. Safety and
the memory draft are not changed here.

``none`` reaches each local wire in the form that server reads: ``reasoning_effort`` (llama.cpp) with
``chat_template_kwargs.enable_thinking: false`` beside it (vLLM and SGLang with a Qwen template), native Ollama's
``think: false`` (``tests/test_llm_ollama_wire.py``), and the built-in server's template, counted and sent alike. A
server that refuses the template field loses it once and the attempt records what was sent; a timeout never resends.
A project name that would wait in Main's own local slot is not asked of the model: a standing name stays, else the
request's first words name the turn (``fallback_project_name``).

The refusal bodies are SYNTHETIC (the OpenAI unknown-argument wording and a FastAPI validation body); nothing here
reaches a model, a server or a socket.
"""

from __future__ import annotations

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
from tests._ollama import install_http as install_http
from tests.test_chat_effort_carriage import _chat
from tests.test_chat_effort_carriage import route as route
from tests.test_local_context_evidence import _lookahead_setup
from tests.test_local_context_evidence import manager as manager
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
    from ouroboros.llm_openai_compatible import local_endpoint, service_call_effort

    monkeypatch.delenv("OPENAI_COMPATIBLE_API_KEY", raising=False)
    if base_url:
        monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", base_url)
    else:
        monkeypatch.delenv("OPENAI_COMPATIBLE_BASE_URL", raising=False)
    assert service_call_effort(model, use_local) == effort
    assert bool(local_endpoint(model, use_local)) is (effort == "none")


def test_one_address_is_one_server_and_the_built_in_model_is_its_own():
    """The address names the server a call queues on: every built-in call shares the built-in one, and an own
    server's spelling is normalized as the wire evidence names an endpoint."""
    from ouroboros.llm_openai_compatible import local_endpoint
    from ouroboros.model_concurrency import built_in_route

    assert local_endpoint("main-model", True) == local_endpoint("light-model", True)
    assert local_endpoint("any", True) == built_in_route()["base_url"]


# ---------------------------------------------------------------------------
# The four service calls ask the route's service effort
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(("kind", "effort"), KINDS)
def test_project_naming_asks_the_routes_service_effort(monkeypatch, kind, effort):
    from ouroboros import project_naming

    _model, use_local = _main_on(monkeypatch, kind)
    light = _Light("Weekly totals")
    assert project_naming.llm_project_name("Build the weekly totals report", llm_client=light) == "Weekly totals"
    assert [(call["use_local"], call["reasoning_effort"]) for call in light.calls] == [(use_local, effort)]


@pytest.mark.parametrize(("kind", "effort"), KINDS)
def test_ui_translation_asks_the_routes_service_effort(tmp_path, monkeypatch, kind, effort):
    from ouroboros import ui_translation

    _model, use_local = _main_on(monkeypatch, kind)
    light = _Light('{"greeting": "Привет"}')
    ui_translation._call_light(tmp_path, [{"role": "user", "content": "Translate"}], client=light)
    assert [(call["use_local"], call["reasoning_effort"]) for call in light.calls] == [(use_local, effort)]


@pytest.mark.parametrize(("kind", "effort"), KINDS)
def test_semantic_dedup_defaults_to_the_routes_service_effort_and_keeps_an_explicit_one(monkeypatch, kind, effort):
    import ouroboros.llm as llm_module
    from ouroboros.semantic_dedup import find_semantic_duplicate_id

    _main_on(monkeypatch, kind)
    light = _Light('{"duplicate_id": null, "confidence": "high", "reason": "new"}', usage={})
    monkeypatch.setattr(llm_module, "LLMClient", lambda: light)
    candidates = [{"id": "obl-1", "text": "the old item"}]
    find_semantic_duplicate_id("a new item", candidates, subject="items", call_type="dedup")
    find_semantic_duplicate_id("a new item", candidates, subject="items", call_type="dedup", reasoning_effort="high")
    assert [call["reasoning_effort"] for call in light.calls] == [effort, "high"]


@pytest.mark.parametrize(("kind", "effort"), KINDS)
def test_verdict_extraction_asks_the_routes_service_effort(monkeypatch, kind, effort):
    from ouroboros.review_verdict_extraction import _extract_verdict_via_light_model

    _model, use_local = _main_on(monkeypatch, kind)
    light = _Light("[]")
    _extract_verdict_via_light_model("I read the change and the touched files; it is clean.", llm=light)
    assert [(call["use_local"], call["reasoning_effort"]) for call in light.calls] == [(use_local, effort)]


# ---------------------------------------------------------------------------
# ``none`` on the wire of the person's own server
# ---------------------------------------------------------------------------

# The private gateway of ``tests/test_chat_effort_carriage.py`` (127.0.0.1, admitted to /v1, naming no program) and
# its cloud gateway (https://vllm.invalid).
OWN_SERVER, CLOUD_GATEWAY = "ollama", "openai-compatible"
UNRECOGNIZED = {"error": {"type": "invalid_request_error", "param": "chat_template_kwargs",
                          "message": "Unrecognized request argument supplied: chat_template_kwargs"}}
FORBIDDEN = {"detail": [{"type": "extra_forbidden", "loc": ["body", "chat_template_kwargs"],
                         "msg": "Extra inputs are not permitted", "input": SWITCH}]}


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


# ---------------------------------------------------------------------------
# The built-in model: the switch is counted as it is sent
# ---------------------------------------------------------------------------

def _completion(content):
    return {"id": "local", "object": "chat.completion", "created": 0, "model": "local-model",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 42, "completion_tokens": 3, "total_tokens": 45}}


@pytest.mark.parametrize("effort", ["none", "low"])
def test_the_built_in_model_counts_and_sends_one_template_switch(manager, monkeypatch, tmp_path, effort):
    """The count (``/extras/measure_chat``) and the generation the SDK sends carry the same switch, and the
    count's fingerprint names it; another effort keeps the template's own default on both."""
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
    with usage_accounting.usage_scope(usage_accounting.UsageScope(drive_root=tmp_path, task_id="built-in-switch")):
        message, usage = client.chat(messages=[{"role": "user", "content": "Name this"}], model="local",
                                     use_local=True, reasoning_effort=effort, max_tokens=64)
    sdk.close()
    switch = SWITCH if effort == "none" else None
    assert message["content"] == "Weekly totals" and len(counted) == len(wire) == 1
    assert (counted[0].get("extra_body") or {}).get("chat_template_kwargs") == switch  # the counted candidate
    assert wire[0].get("chat_template_kwargs") == switch  # the SDK puts it at the top of the sent body
    assert input_fingerprint(counted[0]) == input_fingerprint(wire[0])
    assert usage["effort"]["sent"] == ({"extra_body.chat_template_kwargs": switch} if switch else {})


def test_the_input_fingerprint_names_the_template_switch_in_either_carrier():
    from ouroboros.local_model_server import input_fingerprint

    plain = {"model": "local-model", "messages": [{"role": "user", "content": "Name this"}], "tools": None}
    candidate = {**plain, "extra_body": {"chat_template_kwargs": SWITCH}}  # the host's SDK candidate
    body = {**plain, "chat_template_kwargs": SWITCH}  # the body the server receives
    assert input_fingerprint(candidate) == input_fingerprint(body) != input_fingerprint(plain)
    assert input_fingerprint({**plain, "chat_template_kwargs": {}}) == input_fingerprint(plain)


@pytest.fixture
def vendor_formatter(monkeypatch):
    """A stand-in for llama-cpp-python's ``Jinja2ChatFormatter`` with the owned server's call installed on it."""
    from ouroboros import local_model_server

    rendered = []

    class Formatter:
        def __call__(self, *, messages, **kwargs):
            rendered.append(kwargs)
            return "prompt"

    package, module = types.ModuleType("llama_cpp"), types.ModuleType("llama_cpp.llama_chat_format")
    module.Jinja2ChatFormatter, package.llama_chat_format = Formatter, module
    monkeypatch.setitem(sys.modules, "llama_cpp", package)
    monkeypatch.setitem(sys.modules, "llama_cpp.llama_chat_format", module)
    local_model_server.install_served_formatter_call()
    return SimpleNamespace(Formatter=Formatter, rendered=rendered)


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/extras/measure_chat"])
def test_the_owned_server_hands_a_requests_template_switch_to_the_formatter(vendor_formatter, path):
    """The vendor request model ignores fields it does not declare and ``Llama.create_chat_completion`` takes none
    of its own (0.3.38), so the owned server reads ``chat_template_kwargs`` from the body and binds it while that
    request is served, across the vendor's worker thread; the body reaches the vendor unchanged."""
    import asyncio

    from starlette.applications import Starlette
    from starlette.concurrency import run_in_threadpool
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    from ouroboros.local_model_server import with_template_arguments

    received = []

    async def vendor(request):  # the vendor route: reads its own body, generates in a worker thread
        received.append(json.loads(await request.body() or b"null"))
        await run_in_threadpool(vendor_formatter.Formatter(), messages=[])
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
    vendor_formatter.Formatter()(messages=[])
    assert vendor_formatter.rendered[-1] == {}  # bound only while its request is served


def test_the_formatter_is_patched_once_and_a_callers_own_arguments_pass_through(vendor_formatter):
    from ouroboros import local_model_server

    first = vendor_formatter.Formatter.__call__
    local_model_server.install_served_formatter_call()
    assert vendor_formatter.Formatter.__call__ is first
    vendor_formatter.Formatter()(messages=[], enable_thinking=True)  # the count passes its payload's own
    assert vendor_formatter.rendered == [{"enable_thinking": True}]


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
# A project name that would wait in Main's own local slot is not asked of the model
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


@pytest.mark.parametrize("kind", ["built-in", "own server"])
def test_a_turn_whose_light_shares_mains_local_slot_is_named_without_a_model_call(tmp_path, monkeypatch, kind):
    from ouroboros import project_naming
    from ouroboros import task_results as results

    _main_on(monkeypatch, kind)  # an empty Light follows Main onto its slot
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


def test_a_light_model_on_another_server_keeps_its_call_without_reasoning(tmp_path, monkeypatch):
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
        ("openai-compatible::qwen3.5-2b", False, "none")]
    assert results.load_task_result(tmp_path, "other")["model_coined_name"] == "Weekly totals"


@pytest.mark.parametrize(("main", "turn", "asked"), [
    ("cloud", ("qwen3.5-9b-q8", True), []),
    ("built-in", ("openai/gpt-5.2", False), [(True, "none")]),
], ids=["local-choice-under-a-cloud-main", "cloud-choice-under-a-local-main"])
def test_the_slot_compared_is_the_one_the_turn_itself_runs_on(tmp_path, monkeypatch, main, turn, asked):
    """A Main chat that chose a model of its own runs there whatever Main is configured to (its ``lead``). A turn on
    the built-in model shares it with a Light that runs there too, even under a cloud Main; a turn that chose a cloud
    model leaves the built-in model to Light, whose call stays, without reasoning."""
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
