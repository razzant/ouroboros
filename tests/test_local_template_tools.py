"""What a local server states of its chat template and tools, and the one send that changes by it (S5, part A).

llama.cpp's own ``/props`` (read by a send's admission anyway), native Ollama's ``/api/show`` and the built-in model's
prompt rendered with and without the catalogue each say whether a template takes the tools; unknown stays as today
everywhere. Only native Ollama may change a request: an ``auto`` catalogue is withheld when the caller allows a
conversation without it (one per-call boolean, off by default) and this send's own fresh ``/api/show`` says the model
runs here and takes no tools; llama.cpp and the built-in model keep the catalogue on the wire. A tool call answering a
withheld catalogue is not run. Settings › Models shows each statement, and the chat is told once per route and served
model. Nothing here decides by a model's name or an error's prose (an explicit ``:cloud`` tag is Ollama's own routing
syntax); servers are transport fakes (no sockets, no models)."""
from __future__ import annotations

import copy
import hashlib
import json
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import capability_evidence as ce, local_model, local_role_order, send_clock as sc, usage_accounting as ua
from ouroboros.llm import LLMClient
from ouroboros.local_model_server import input_fingerprint
from ouroboros.server_window import wanted_ids
from tests._ollama import TOOLS, OllamaHTTP, _chat_completion, _compatible_target, chat, completed
from tests._ollama import install_http as install_http  # noqa: F401 - fixture
from tests.test_llm_local_role_order import EXCHANGE, OLLAMA, POLICY, SETTINGS, V1, _saved_route, _seen
from tests.test_llm_local_role_order import _offline_and_unlearned  # noqa: F401 - autouse: no pricing, no verdicts
from tests.test_nano_local_exact import _nano
from tests.test_physical_candidate_capture import _Response, _scope, data_root as _data_root

data_root = _data_root
ROWS = [{"role": "system", "content": "You are Ouroboros."}, {"role": "user", "content": "Сколько будет 17 × 23?"}]
WANTED = wanted_ids("openai-compatible::mock-model")
CAPS = {"supports_object_arguments": True, "supports_parallel_tool_calls": False, "supports_preserve_reasoning": False,
        "supports_string_content": True, "supports_system_role": True, "supports_typed_content": False}


def _props(tools=False, calls=None, **changes):
    """A llama.cpp ``/props`` document of this route's model (the recorded b12421 shape), ``tools``/``calls`` its
    template's pair; ``changes`` replace or drop (None) any top-level key or caps key named ``caps.<key>``."""
    caps = {**CAPS, "supports_tools": tools, "supports_tool_calls": tools if calls is None else calls}
    doc = {"default_generation_settings": {"n_ctx": 8192}, "total_slots": 1, "model_alias": "mock-model",
           "model_path": "/models/fixture-q8.gguf", "build_info": "b12421-75fd7f9ec", "chat_template": "{{ x }}",
           "chat_template_caps": caps}
    for key, value in changes.items():
        holder, name = (caps, key[5:]) if key.startswith("caps.") else (doc, key)
        if value is None:
            holder.pop(name, None)
        else:
            holder[name] = value
    return doc


# llama.cpp: a statement only under the structural marks, and only about this model.

@pytest.mark.parametrize("doc,expected", [
    (_props(), False),
    (_props(tools=True), True),
    (_props(tools=True, calls=False), True),  # any verified pair that is no longer false/false clears a statement
    (_props(tools=False, calls=True), True),
    (_props(**{"caps.supports_object_arguments": None}), None),  # b7813–b8226: the generic fallback put tools in itself
    (_props(chat_template_tool_use="{{ tools }}"), None),  # b8388–b9784 read the default template, a request the variant
    (_props(**{"caps.supports_tools": None}), None),
    (_props(**{"caps.supports_tools": "false"}), None),
    (_props(**{"caps.supports_tool_calls": 0}), None),
    (_props(chat_template_caps=None), None),  # b7812 and older publish no map
], ids=["b9785+ false/false", "both true", "one true", "the other true", "b8226 shape", "two variants",
        "a missing flag", "a string", "a number", "no map"])
def test_props_state_a_template_without_tools_only_under_the_structural_marks(doc, expected):
    from ouroboros.server_window import props_tools

    tools, identity = props_tools(doc, WANTED)
    assert tools is expected and identity


@pytest.mark.parametrize("alias", ["", None, "router", "another-model", "openai-compatible::another"])
def test_props_about_another_or_no_model_state_nothing(alias):
    """A router's root, a reused port or an empty alias: no statement and no identity to clear one by."""
    from ouroboros.server_window import props_tools

    assert props_tools(_props(model_alias=alias), WANTED) == (None, "")
    assert props_tools(_props(model_alias="mock-model:latest"), WANTED)[0] is False  # the route's own name, tagged
    assert props_tools(_props(), WANTED)[1] != props_tools(_props(model_path="/models/other.gguf"), WANTED)[1]


def _llama_cpp(install_http, monkeypatch, props):  # noqa: F811
    """A llama.cpp server for the saved /v1 route answering ``props()``: its listing says ``["completion"]`` of every
    model, as llama.cpp's does. ``(posts, paths)``."""
    posts, paths = [], []

    def server(request):
        paths.append((request.method, request.url.path))
        if request.method == "POST" and request.url.path.endswith("/chat/completions"):
            posts.append(json.loads(request.content))
            return _chat_completion("ok")
        if request.method == "GET" and request.url.path == "/props":
            return httpx.Response(200, json=props())
        if request.method == "GET" and request.url.path == "/v1/models":
            return httpx.Response(200, json={"object": "list", "data": [
                {"id": "mock-model", "object": "model", "capabilities": ["completion"], "meta": {"n_ctx": 8192}}]})
        return httpx.Response(404, json={"error": {"code": 404, "message": "File Not Found", "type": "not_found_error"}})

    install_http(server)
    _compatible_target(monkeypatch, V1)
    return posts, paths


def _told(usages):
    """What one chat says of these answers' route facts, in order (``loop_transport``)."""
    from ouroboros.loop_transport import emit_route_notice, take_route_facts

    said, accumulated = [], {}
    for usage in usages:
        take_route_facts(usage, accumulated)
        emit_route_notice(accumulated, lambda words: said.append(words) or True)
    return said


def _send(rows=ROWS, **options):
    with sc.main_send_scope(POLICY, []):
        return LLMClient().chat(copy.deepcopy(rows), "openai-compatible::mock-model", reasoning_effort="high",
                                max_tokens=64, no_proxy=True, **{"tools": TOOLS, **options})[1]


def test_a_llama_cpp_statement_comes_from_the_admission_read_and_is_told_once(install_http, monkeypatch,
                                                                              data_root):  # noqa: F811
    """The admission read of a real send already fetches ``/props``: a template stated without tools is kept for the
    route (one GET per send, no other read) while the catalogue stays on the wire, and the chat is told once, after an
    answered send that offered tools; another file under the alias is told again. A listing's ``["completion"]`` is
    never read, a send without tools says nothing, a Settings Test keeps nothing, and any verified pair that is no
    longer false/false clears the statement."""
    from ouroboros import llm_ollama, llm_routing

    current = {"doc": _props(tools=True)}
    posts, paths = _llama_cpp(install_http, monkeypatch, lambda: current["doc"])
    route = _saved_route()
    _send()
    assert local_role_order.route_notes(route) == [] and posts[-1]["tools"]  # stated tools; the listing says nothing
    current["doc"] = _props()
    first, second = _send(), _send()
    assert _seen(local_role_order.route_notes(route)) == [("tools", "server", "server")]
    assert all(post["tools"] for post in posts) and len(posts) == 3
    assert paths.count(("GET", "/props")) == 3, "the send's own admission read, nothing else"
    assert first["route_caution_key"].startswith("template:") and first["route_caution_key"] == second["route_caution_key"]
    assert "reports that the chat template of mock-model does not include tool definitions" in first["route_caution"]
    assert _told([first, second]) == ["🌐 " + first["route_caution"]] and _told([second]) == []
    assert "route_caution" not in _send(tools=None)
    current["doc"] = _props(model_path="/models/another-q4.gguf")
    assert _told([_send()]) and _seen(local_role_order.route_notes(route)) == [("tools", "server", "server")]

    probe = {**llm_routing.resolve_target(SETTINGS["OUROBOROS_MODEL"], settings=SETTINGS), "settings_test": True}
    current["doc"] = _props(tools=True, calls=False)
    assert llm_ollama.is_ollama(probe, no_proxy=True, before_send=True) is False
    assert _seen(local_role_order.route_notes(route)) == [("tools", "server", "server")], "a Test keeps nothing"
    _send()
    assert local_role_order.route_notes(route) == []


def test_a_statement_read_again_after_the_queue_wait_replaces_the_one_to_be_told(install_http, monkeypatch,
                                                                                  data_root):  # noqa: F811
    """Astra (S5 r1, 8): ``/props`` read before the wait states no tools, read again after it states tools: the
    answered send carries no caution of the earlier statement."""
    state = {"doc": _props()}
    posts, paths = _llama_cpp(install_http, monkeypatch, lambda: state["doc"])
    _queued(monkeypatch, lambda: state.update(doc=_props(tools=True)))
    usage = _send()
    assert paths.count(("GET", "/props")) >= 2 and posts[0]["tools"] and "route_caution" not in usage


def test_a_wait_can_also_bring_a_new_template_caution(install_http, monkeypatch, data_root):  # noqa: F811
    """The opposite transition rules out simply discarding the first warning whenever a send waits."""
    state = {"tools": True}
    posts, paths = _llama_cpp(install_http, monkeypatch, lambda: _props(**state))

    def replace_template():
        assert ("GET", "/props") in paths and not posts
        state["tools"] = False

    _queued(monkeypatch, replace_template)
    usage = _send()
    [post] = posts
    assert post["tools"] and "does not include tool definitions" in usage["route_caution"]
    assert _seen(local_role_order.route_notes(_saved_route())) == [("tools", "server", "server")]


@pytest.mark.parametrize("after", ["another file and build", "LM Studio"])
def test_a_statement_read_before_the_queue_wait_says_nothing_of_the_server_after_it(install_http, monkeypatch,
                                                                                   data_root, after):  # noqa: F811
    """Astra (S5 r2, 4; r3, 3.5): the read before the wait states no tools; after it the address serves another file
    and build whose old-format document states nothing, or LM Studio: the answered send carries no "conversation
    only" words of the earlier read, no read is added, and Settings › Models no longer shows that statement."""
    changed, paths = [], []
    old_format = {**_props(tools=True), "model_path": "/models/two.gguf", "build_info": "older",
                  "chat_template_caps": {"supports_tools": True, "supports_tool_calls": True}}

    def server(request):
        paths.append((request.method, request.url.path))
        if request.method == "POST" and request.url.path.endswith("/chat/completions"):
            return _chat_completion("ok")
        if request.url.path == "/props" and (not changed or after != "LM Studio"):
            return httpx.Response(200, json=old_format if changed else _props())
        if request.url.path == "/api/v0/models" and changed:
            return httpx.Response(200, json={"data": [{"id": "mock-model", "state": "loaded",
                                                       "max_context_length": 8192}]})
        return httpx.Response(404, json={"error": {"code": 404, "message": "File Not Found", "type": "not_found_error"}})

    install_http(server)
    _compatible_target(monkeypatch, V1)
    _queued(monkeypatch, lambda: changed.append(True))
    usage = _send()
    assert ("POST", "/v1/chat/completions") in paths and "route_caution" not in usage
    assert paths.count(("GET", "/props")) == 2
    assert local_role_order.route_notes(_saved_route()) == [], "the statement belonged to the server replaced"


def test_a_check_after_the_queue_wait_that_reads_another_llama_cpp_tells_nothing_of_the_first(
        install_http, monkeypatch, data_root):  # noqa: F811
    """Astra (S5 r3, 3.4): the admission read llama.cpp A, whose template states no tools; while the send waited,
    another caller saw native Ollama at the address, so the send's check after the wait reads the address again and
    finds llama.cpp B with tools. B's tool call comes back without A's "conversation only" words."""
    from ouroboros import llm_ollama

    phase, native = ["A"], OllamaHTTP()
    reads, sends = [], []

    def server(request):
        if phase[0] == "ollama":
            return native(request)
        if request.url.path == "/props":
            reads.append(phase[0])
            return httpx.Response(200, json=_props(tools=phase[0] == "B", model_path=f"/models/{phase[0]}.gguf"))
        if request.url.path == "/v1/chat/completions":
            assert reads and reads[-1] == "B"
            sends.append((phase[0], request.method))
            assert json.loads(request.content)["tools"]
            reply = _chat_completion("ok").json()
            reply["choices"][0] = {"index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None, "tool_calls": [
                    {"id": "step", "type": "function", "function": {"name": "get_value", "arguments": "{}"}}]}}
            return httpx.Response(200, json=reply)
        return httpx.Response(404, json={"error": "not found"})

    install_http(server)
    target = _compatible_target(monkeypatch, V1)

    def meanwhile():  # an independent caller identified native Ollama at the shared address during the wait
        assert reads and reads[0] == "A" and not sends
        phase[0] = "ollama"
        assert llm_ollama.is_ollama(dict(target), no_proxy=True, before_send=True)
        phase[0] = "B"
    _queued(monkeypatch, meanwhile)
    usage = _send()
    assert sends == [("B", "POST")]
    assert "route_caution" not in usage and local_role_order.route_notes(_saved_route()) == []


def test_native_ollama_found_at_a_llama_cpp_address_retires_its_statement(install_http, monkeypatch,
                                                                         data_root):  # noqa: F811
    """Astra (S5 r4, 7): llama.cpp stated its template takes no tools; native Ollama with a tool-capable model now
    serves the same address. Its sends carry the catalogue and the tool call comes back, and Settings › Models no
    longer shows llama.cpp's statement: a program found by the direct path removes it as another program's read does."""
    native, phase = _Ollama(["completion", "tools"]), ["llama.cpp"]
    native.reply = lambda _body: completed(message={"role": "assistant", "content": "", "tool_calls": [
        {"function": {"name": "get_value", "arguments": {"name": "x"}}}]})

    def server(request):
        if phase[0] == "ollama":
            return native(request)
        if request.url.path == "/props":
            return httpx.Response(200, json=_props())
        if request.url.path == "/v1/chat/completions":
            return _chat_completion("plain")
        return httpx.Response(404, json={"error": "not found"})

    install_http(server)
    _compatible_target(monkeypatch, V1)
    _send()
    assert [note["source"] for note in local_role_order.route_notes(_saved_route())] == ["server"]
    phase[0] = "ollama"
    for _ in range(2):
        _send()
    assert native.posts and all(post.get("tools") for post in native.posts)
    assert "server" not in [note.get("source") for note in local_role_order.route_notes(_saved_route())]


def test_a_late_removal_of_a_statement_keeps_a_newer_refusal(monkeypatch, data_root):  # noqa: F811
    """Astra (S5 r4, 8): a read that found another program saw llama.cpp's statement before a nested send replaced it by
    the refusal it met; that read's late removal leaves the refusal in Settings › Models (compared under the lock)."""
    target = _compatible_target(monkeypatch, V1)
    local_role_order.note_props(target, _props())
    served = {**target, "ollama_record": None}
    earlier = local_role_order._facts(local_role_order.fact_key(local_role_order._route_of(served)))
    local_role_order._keep_fact(served, "tools")  # the nested send: its admission retired the statement, then
    local_role_order._keep_fact(served, "tools", {"source": local_role_order.REFUSAL})  # the server refused the catalogue
    with monkeypatch.context() as late:
        late.setattr(local_role_order, "_facts", lambda *_a, **_kw: earlier)  # the late read's own earlier view
        local_role_order.note_props(target, None)
    assert [note["source"] for note in local_role_order.route_notes(_saved_route())] == ["refusal"]


def test_a_forced_finals_lookahead_keeps_no_fact_and_the_admitted_send_does(install_http, monkeypatch,
                                                                             data_root):  # noqa: F811
    """Astra (S5 r1, 10): pricing a forced final's copy reads the same admission as its send but writes no dated fact
    (it may never be sent); the real send's admission keeps it."""
    from ouroboros import task_pacing

    posts, _paths = _llama_cpp(install_http, monkeypatch, _props)
    task_pacing.prospective_wrapup_attempt_request(llm=LLMClient(), messages=copy.deepcopy(ROWS),
                                                   model="openai-compatible::mock-model", tools=TOOLS,
                                                   reasoning_effort="high")
    assert not posts and local_role_order.route_notes(_saved_route()) == []
    _send()
    assert _seen(local_role_order.route_notes(_saved_route())) == [("tools", "server", "server")]


def test_a_statement_is_never_overwritten_by_a_refusal_and_upgrades_one(data_root):  # noqa: F811
    """A refusal fact is replaced by a server's statement; a later refusal leaves a statement or a measurement held."""
    from tests.test_llm_local_role_order import LOCAL_ROUTE, TOOLLESS, _answered

    refused = _answered(500, TOOLLESS)
    sent = {"messages": [{"role": "user", "content": "task"}, *EXCHANGE]}
    local_role_order.exchange_refused(LOCAL_ROUTE, refused, sent)
    route = LOCAL_ROUTE["capability_route"]
    assert _seen(local_role_order.route_notes(route)) == [("tools", "server", "refusal")]
    local_role_order.note_props({**LOCAL_ROUTE, "resolved_model": "fixture"}, _props(model_alias="fixture"))
    assert _seen(local_role_order.route_notes(route)) == [("tools", "server", "server")]
    local_role_order.exchange_refused(LOCAL_ROUTE, _answered(500, TOOLLESS), sent)
    assert _seen(local_role_order.route_notes(route)) == [("tools", "server", "server")]


# Native Ollama: its own statement, read fresh by the send that withholds.

ARCH = {"general.architecture": "fixture", "fixture.context_length": 131072}


class _Ollama(OllamaHTTP):
    """Native Ollama whose ``/api/show`` states ``capabilities`` for a local file (``model_info`` its architecture)
    and the manifest it selected; ``show_status`` answers a failing read."""

    def __init__(self, capabilities, reply=None, **shown):
        super().__init__(reply=reply)
        self.shown = {"model_info": dict(ARCH), "capabilities": list(capabilities),
                      "manifests": [{"digest": "sha256:selected", "selected": True}], **shown}
        self.show_status = 200

    def __call__(self, request):
        if request.method == "POST" and request.url.path == "/api/show":
            self.shows.append(json.loads(request.content))
            if self.show_status != 200:
                return httpx.Response(self.show_status, json={"error": "busy"})
            return httpx.Response(200, json=copy.deepcopy(self.shown))
        return super().__call__(request)


@pytest.mark.parametrize("shown,model,expected", [
    ({"model_info": ARCH, "capabilities": ["completion", "tools"]}, "m", True),
    ({"model_info": ARCH, "capabilities": ["completion"]}, "m", False),
    ({"model_info": ARCH, "capabilities": ["completion", "vision", "thinking"]}, "m:4b", False),
    ({"capabilities": ["completion"]}, "m", None),  # no file of its own stated
    ({"model_info": ARCH, "capabilities": []}, "m", None),
    ({"model_info": ARCH}, "m", None),
    ({"model_info": ARCH, "capabilities": "completion"}, "m", None),
    ({"model_info": ARCH, "capabilities": ["completion", ""]}, "m", None),
    ({"model_info": ARCH, "capabilities": ["completion", 1]}, "m", None),
    ({"model_info": ARCH, "capabilities": ["embedding"]}, "m", None),
    ({"model_info": ARCH, "capabilities": ["completion"], "remote_host": "https://ollama.com:443"}, "m", None),
    ({"model_info": ARCH, "capabilities": ["completion"], "remote_model": "m"}, "m", None),
    ({"model_info": ARCH, "capabilities": ["completion"]}, "m:cloud", None),  # Ollama forwards it to its cloud
    ({"model_info": ARCH, "capabilities": ["completion"]}, "m:120b-cloud", None),
], ids=["tools", "chat only", "chat, vision, thinking", "no file", "empty", "no list", "not a list", "an empty name",
        "a number", "embeddings", "cloud proxy host", "cloud proxy model", "explicit cloud", "explicit cloud tag"])
def test_ollama_states_no_tools_only_for_a_chat_model_that_runs_here(shown, model, expected):
    from ouroboros.llm_ollama_policy import tools_from_show

    assert tools_from_show(shown, model) is expected


@pytest.mark.parametrize("shown,model,local", [
    ({"model_info": ARCH, "capabilities": ["completion", "tools"]}, "m:4b", True),
    ({"model_info": ARCH, "capabilities": ["completion"]}, "m", True),
    ({"capabilities": ["completion"]}, "m", False),  # no file of its own stated
    ({"model_info": ARCH, "capabilities": ["embedding"]}, "m", False),
    ({"model_info": ARCH, "capabilities": ["completion"], "remote_host": "https://ollama.com:443"}, "m", False),
    ({"model_info": ARCH, "capabilities": ["completion"], "remote_model": "m"}, "m", False),
    ({"model_info": ARCH, "capabilities": ["completion"]}, "m:cloud", False),
    ({"model_info": ARCH, "capabilities": ["completion"]}, "m:120b-cloud", False),
], ids=["chat with tools", "chat only", "no file", "embeddings", "cloud proxy host", "cloud proxy model", "explicit cloud",
        "explicit cloud tag"])
def test_the_native_record_says_whether_its_model_runs_on_this_server(shown, model, local):
    """``llm_ollama._model_record``'s ``local_model``, by the same reading as the tools statement
    (``llm_ollama_policy.local_chat_model``): what makes a native route a local engine whether its model is loaded or
    not (``model_concurrency.stated_local_engine``). A record kept without ``/api/show`` (a model Ollama lacks) names none."""
    from ouroboros import llm_ollama

    assert llm_ollama._model_record(shown, "sha256:d", "0.40.16", model)["local_model"] is local
    assert "local_model" not in llm_ollama._model_record(None, "sha256:d", "0.40.16", model)


def test_the_statement_names_the_manifest_show_selected_never_the_loaded_runner():
    from ouroboros.llm_ollama_policy import shown_manifest

    assert shown_manifest({"manifests": [{"digest": "sha256:a"}, {"digest": "sha256:b", "selected": True}]}) == "sha256:b"
    assert shown_manifest({"manifests": [{"digest": "sha256:a", "selected": True},
                                         {"digest": "sha256:b", "selected": True}]}) == ""
    assert shown_manifest({"manifests": "sha256:a"}) == shown_manifest({}) == ""


@pytest.mark.parametrize("stream", [False, True])
def test_the_catalogue_is_withheld_only_with_the_callers_leave_and_a_statement_of_now(install_http, stream):  # noqa: F811
    """Off by default (today's request), on with the caller's leave and this tag's own statement: the request goes
    without ``tools`` and is otherwise the same bytes, messages with earlier calls and results included; the call
    record and the words name it. Tools a model states it takes, or an unknown statement, go as today."""
    history = [*ROWS, *EXCHANGE, {"role": "user", "content": "And now?"}]
    server = install_http(_Ollama(["completion"]))
    _, today = chat(messages=copy.deepcopy(history), tools=TOOLS, stream=stream)
    message, usage = chat(messages=copy.deepcopy(history), tools=TOOLS, stream=stream, tools_optional=True)
    plain, withheld = server.posts
    assert plain["tools"] and "tools" not in withheld and message["content"] == "391"
    assert {**withheld, "tools": plain["tools"]} == plain, "the messages, the effort and the options as they were"
    assert "tools_withheld" not in today.get("wire_layout", {}) and "route_caution" not in today
    assert usage["wire_layout"]["tools_withheld"] == {"source": "ollama", "model": "mock-model",
                                                      "digest": "sha256:selected", "tool_history": True}
    assert usage["route_caution"].startswith("Ollama at http://127.0.0.1:11434 reports that mock-model supports chat "
                                             "without tools, so Ouroboros sent this turn without tools.")
    assert usage["route_caution"].endswith(" This template may skip earlier tool calls and their results.")
    assert "skip earlier" not in chat(tools=TOOLS, tools_optional=True)[1]["route_caution"]
    for capabilities in (["completion", "tools"], ["embedding"], []):
        server.shown["capabilities"] = capabilities
        chat(tools=TOOLS, tools_optional=True)
        assert server.posts[-1]["tools"], capabilities


def test_a_required_choice_still_refuses_and_none_sends_no_catalogue_as_before(install_http):  # noqa: F811
    from ouroboros.llm_ollama_wire import OllamaUnsupportedRequest

    server = install_http(_Ollama(["completion"]))
    for choice in ("required", {"type": "function", "function": {"name": "get_value"}}):
        with pytest.raises(OllamaUnsupportedRequest, match="forced tool_choice"):
            chat(tools=TOOLS, tool_choice=choice, tools_optional=True)
    _, usage = chat(tools=TOOLS, tool_choice="none", tools_optional=True)
    assert len(server.posts) == 1 and "tools" not in server.posts[0]
    assert "tools_withheld" not in usage.get("wire_layout", {}) and "route_caution" not in usage


def test_a_tag_pulled_again_is_read_before_anything_is_withheld(install_http, monkeypatch, data_root):  # noqa: F811
    """A record saying no tools never spares a send this tag's ``/api/show``: pulled again with tools while
    ``/api/ps`` still names the old runner, the catalogue goes. The record learns it at once, and a record kept
    before tools were read is read once more too. A tool-capable record keeps today's reads (the reverse race is
    today's refusal until the record refreshes)."""
    server = install_http(_Ollama(["completion"]))
    _compatible_target(monkeypatch, OLLAMA)
    _send(tools_optional=True)
    assert "tools" not in server.posts[-1]
    reads = len(server.shows)
    server.shown["capabilities"] = ["completion", "tools"]  # ollama pull: the tag selects another manifest now
    _send(tools_optional=True)
    assert server.posts[-1]["tools"] and len(server.shows) == reads + 1
    _send(tools_optional=True)
    assert len(server.shows) == reads + 1, "a fresh tool-capable record is read as today"
    root = ce.canonical_evidence_root()
    with ce._store_transaction(root):
        data = ce._load(root)
        [identity] = data["native_protocols"]
        data["native_protocols"][identity].pop("tools")  # a record from before this change
        ce._save(root, data)
    _send(tools_optional=True)
    assert len(server.shows) == reads + 2 and ce._read(root)["native_protocols"][identity]["tools"] is True


def test_a_tag_that_now_selects_a_cloud_model_is_no_local_engine_for_the_send_that_read_it(
        install_http, monkeypatch, data_root):  # noqa: F811
    """The tag of a loaded local model now selects a cloud manifest (``remote_host``, ``remote_model``) while
    ``/api/ps`` still names the old runner. The send's own ``/api/show`` says so, and its record stops naming the route
    a local engine at once (``model_concurrency.stated_local_engine``): that very send takes no default queue and
    arms no cut (``model_concurrency``), and the saved record says the same to the next one."""
    from ouroboros import model_concurrency as mc
    from ouroboros.model_concurrency import stated_local_engine

    engines, local_engine = [], mc._local_engine
    monkeypatch.setattr(mc, "_local_engine", lambda use_local, route: engines.append(local_engine(use_local, route))
                        or engines[-1])
    server = install_http(_Ollama(["completion"]))
    target = _compatible_target(monkeypatch, OLLAMA)
    _send(tools_optional=True)
    assert engines and all(engines) and stated_local_engine(dict(target))  # read at its queue and at its send
    server.shown.update(remote_host="https://ollama.com:443", remote_model="mock-model",
                        manifests=[{"digest": "sha256:cloud", "selected": True}])
    reads, engines[:] = len(server.shows), []
    _send(tools_optional=True)
    record = next(iter(ce._read(ce.canonical_evidence_root())["native_protocols"].values()))
    assert len(server.shows) == reads + 1 and (record["digest"], record["selected"], record["local_model"]) == (
        "sha256:test-model", "sha256:cloud", False)  # this send's own read; /api/ps names the old runner still
    assert record["cloud_proxy"] is True and "remote_host" not in record and "remote_model" not in record
    assert engines and not any(engines) and not stated_local_engine(dict(target))


def test_a_send_whose_own_read_finds_a_cloud_model_is_no_local_engine_even_when_its_record_is_not_saved(
        install_http, monkeypatch, data_root):  # noqa: F811
    """Review r6 (Astra): the send's own ``/api/show`` now finds a cloud model, but saving the record loses (another
    writer, a busy store), so the stored row still names a local model. This send is no local engine's all the same:
    its own answer, not the saved row, decides its queue and its cut (``model_concurrency.stated_local_engine``)."""
    from ouroboros import model_concurrency as mc

    engines, local_engine = [], mc._local_engine
    monkeypatch.setattr(mc, "_local_engine", lambda use_local, route: engines.append(local_engine(use_local, route))
                        or engines[-1])
    server = install_http(_Ollama(["completion"]))
    _compatible_target(monkeypatch, OLLAMA)
    _send(tools_optional=True)
    assert engines and all(engines)
    server.shown.update(remote_host="https://ollama.com:443", remote_model="mock-model",
                        manifests=[{"digest": "sha256:cloud", "selected": True}])
    store = ce._store_evidence
    monkeypatch.setattr(ce, "_store_evidence", lambda root, kind, *args, **kwargs: (
        False if kind == "native_protocols" else store(root, kind, *args, **kwargs)))
    engines[:] = []
    _send(tools_optional=True)
    record = next(iter(ce._read(ce.canonical_evidence_root())["native_protocols"].values()))
    assert record["local_model"] is True  # the save lost: the stored row still names the local model
    assert engines and not any(engines)


def test_a_record_kept_before_it_said_where_its_model_runs_is_read_again_by_the_next_send(
        install_http, monkeypatch, data_root):  # noqa: F811
    """Review r6 (Opus F2): a native record saved before ``local_model`` existed names no local engine
    (``model_concurrency.stated_local_engine``). While its model stays loaded (the same runner and version, the record
    younger than a day) no send would read ``/api/show`` again, so the route would keep neither its queue nor its
    yield: such a record is not current, and the next send reads the tag once and the record learns it."""
    from ouroboros import model_concurrency as mc

    server = install_http(_Ollama(["completion"]))
    target = _compatible_target(monkeypatch, OLLAMA)
    _send()
    root = ce.canonical_evidence_root()
    with ce._store_transaction(root):
        data = ce._load(root)
        [identity] = data["native_protocols"]
        data["native_protocols"][identity].pop("local_model")  # a record from before this change
        ce._save(root, data)
    assert not mc.stated_local_engine(dict(target))
    reads = len(server.shows)
    _send()
    assert len(server.shows) == reads + 1 and ce._read(root)["native_protocols"][identity]["local_model"] is True
    assert mc.stated_local_engine(dict(target))
    _send()
    assert len(server.shows) == reads + 1, "a current record is read as today"


def test_a_sleep_keeps_no_start_on_a_server_whose_send_decides_its_catalogue(install_http, monkeypatch,
                                                                           data_root):  # noqa: F811
    """Review r7 (Astra): the work's model took tools and its answered request carried the catalogue. While the work
    slept, the tag was pulled again as a model that takes none, with the same window, and Ollama let the runner go.
    The return within 55 minutes, on the same route and account, restores the same contracts, but a compatible server
    at a private address decides at the send, by its own reads, whether Ollama takes it and whether the catalogue goes
    (``transcript_prefix.sender_identity``): no start is kept, and the first send goes without the catalogue, as its
    record says. The same list at a public address keeps its start."""
    from ouroboros import continuation_tools, start_lease, transcript_prefix as prefix
    from ouroboros.window_learning import RouteSchemas

    route, record = "openai-compatible::mock-model", {"memory_facts": {}, "reports": {}, "roster": None,
                                                      "skills": [None, []], "reach": None}
    for name, stub in (("broken_by", lambda *_a, **_kw: ""), ("return_changes", lambda *_a: []),
                       ("_as_sent", lambda *_a: "the answered start"), ("_same_account", lambda *_a: True)):
        monkeypatch.setattr(start_lease, name, stub)  # everything but the tool list is as it was

    def answered(address):  # the slot after an answer on this route made its measured candidate the base
        _compatible_target(monkeypatch, address)
        slot = SimpleNamespace(task_contract={})
        prefix.attempt_prefix_fact(slot, ROWS, TOOLS, route, use_local=False)
        setattr(slot, prefix.ROUTE_SENDS_ATTR, {route: {"sender": getattr(slot, prefix.PENDING_ROUTE_ATTR)["sender"]}})
        return slot

    def returned(slot):  # the same contracts restored, on the account that answered them
        kept = start_lease.rebind_kept(
            slot, {start_lease.LEASE_KEY: record}, ROWS, [], SimpleNamespace(core=None), mode="max", route=route,
            trial=lambda mode: continuation_tools.RestoredTools(RouteSchemas(TOOLS, []), same=True),
            bind=lambda view, rows: ("the answered start", "max"), use_local=False)
        return getattr(slot, prefix.START_LEASE_ATTR), kept is not None

    server = install_http(_Ollama(["completion", "tools"]))
    slot = answered(OLLAMA)
    assert "tools_withheld" not in _send(tools_optional=True).get("wire_layout", {}) and server.posts[-1]["tools"]
    server.shown["capabilities"], server.loaded = ["completion"], False  # pulled again; the runner was let go
    assert returned(slot) == ("tools", False)
    usage = _send(tools_optional=True)
    assert "tools" not in server.posts[-1] and usage["wire_layout"]["tools_withheld"]["model"] == "mock-model"
    assert returned(answered("https://compatible.example/v1")) == ("kept", True)


@pytest.mark.parametrize("status", [500, 503])
def test_a_failed_extra_read_sends_the_catalogue_and_a_required_read_still_holds_the_send(
        install_http, monkeypatch, data_root, status):  # noqa: F811
    """The read made only because a fresh record says no tools is best effort: failed, the record's window and
    thinking mode stand and the catalogue goes. A read the record itself needs fails closed as today."""
    from ouroboros.llm_ollama_wire import OllamaRouteUnsettledError

    server = install_http(_Ollama(["completion"]))
    _compatible_target(monkeypatch, OLLAMA)
    _send(tools_optional=True)
    server.show_status = status
    _send(tools_optional=True)
    assert server.posts[-1]["tools"] and len(server.posts) == 2
    root = ce.canonical_evidence_root()
    with ce._store_transaction(root):
        data = ce._load(root)
        for record in data["native_protocols"].values():
            record["shown_at"] = "2000-01-01T00:00:00+00:00"  # past its term: today's contract reads it again
        ce._save(root, data)
    with pytest.raises(OllamaRouteUnsettledError, match="metadata"):
        _send(tools_optional=True)
    assert len(server.posts) == 2, "nothing sent"


def test_a_statement_that_changes_during_the_queue_wait_holds_the_prepared_request(install_http,
                                                                                   monkeypatch):  # noqa: F811
    from ouroboros.llm_ollama_wire import OllamaRouteUnsettledError
    from ouroboros.transport_custody import single_physical_send

    server = install_http(_Ollama(["completion"]))
    _queued(monkeypatch, lambda: server.shown.update(capabilities=["completion", "tools"]))
    with single_physical_send(lambda _reservation: None), pytest.raises(OllamaRouteUnsettledError, match="tool support changed"):
        chat(tools=TOOLS, tools_optional=True)
    assert server.posts == []


def _queued(monkeypatch, during):
    """Simulate only slot acquisition. The real dispatcher must recheck the server on every attempt."""
    from contextlib import nullcontext

    from ouroboros import model_concurrency

    def waited_slot(*args, **kwargs):
        during()
        return nullcontext((True, None))  # waited, no additional slot-specific deadline check

    monkeypatch.setattr(model_concurrency, "model_call_slot", waited_slot)
    monkeypatch.setattr(model_concurrency, "model_call_slot_async", waited_slot)


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("replacement", ["chat-only", "tools", "unknown", "changed-twice"])
def test_rebuilding_a_withheld_copy_after_a_tag_change(install_http, monkeypatch, data_root,  # noqa: F811
                                                        asynchronous, replacement):
    """The old runner remains in /ps; only the tag selected by /show can decide the replacement copy."""
    from ouroboros.llm_ollama_wire import OllamaRouteUnsettledError
    from tests._usage_store_testing import attempt_rows_in_start_order

    def reply(body):
        if server.shown["capabilities"] == ["completion"] and body.get("tools"):
            return httpx.Response(400, json={"error": "mock-model does not support tools"})
        return completed()

    server = install_http(_Ollama(["completion"], reply=reply, template_source="go_template"))
    target = _native_route(monkeypatch)
    waited = []

    def repull():
        waited.append(True)
        if len(waited) == 1 or replacement == "changed-twice":
            server.shown["manifests"][0]["digest"] = f"sha256:replacement-{len(waited)}"
            if replacement != "changed-twice":
                server.shown["capabilities"] = {"chat-only": ["completion"], "tools": ["completion", "tools"],
                                                "unknown": []}[replacement]

    _queued(monkeypatch, repull)
    args = dict(target=target, tools=TOOLS, tools_optional=True, asynchronous=asynchronous)
    with ua.usage_scope(_scope(data_root)):
        if replacement == "changed-twice":
            with pytest.raises(OllamaRouteUnsettledError, match="tool support changed"):
                chat(**args)
            assert not server.posts
        else:
            message, usage = chat(**args)
            [post] = server.posts
            assert message["content"] == "391"
            assert bool(post.get("tools")) is (replacement != "chat-only")
            withheld = usage.get("wire_layout", {}).get("tools_withheld")
            assert (withheld or {}).get("digest") == ("sha256:replacement-1" if replacement == "chat-only" else None)
    assert len(waited) == 2
    assert [row["state"] for row in attempt_rows_in_start_order(data_root)] == [
        "released", "released" if replacement == "changed-twice" else "settled"]


@pytest.mark.parametrize("tag, ending, asynchronous", [
    pytest.param(tag, ending, asynchronous, id=f"{tag}-{ending}-{'async' if asynchronous else 'sync'}")
    for tag, ending in (
        ("same-tag", "stands"), ("supports-tools", "stands"), ("same-tag", "unwaited"), ("supports-tools", "unwaited"),
        ("same-tag", "withdrawn-waiting"), ("same-tag", "withdrawn-reading"), ("supports-tools", "withdrawn-reading"),
        ("busy-once", "stands"), ("busy-once", "withdrawn-reading"), ("supports-tools", "withdrawn-rebuilding"),
        ("supports-tools", "withdrawn-rebuilt"), ("same-tag", "stopped"), ("same-tag", "cancelled"))
    for asynchronous in (False, True) if asynchronous or ending != "cancelled"])
def test_after_its_last_tag_read_a_waited_copy_goes_on_only_by_its_callers_word(
        install_http, monkeypatch, data_root, tag, ending, asynchronous):  # noqa: F811
    """A copy without its catalogue reads its tag once more after its queue admitted it. When its call has waited, the
    caller is asked again before anything follows that read: its one repeat for a busy server, the chat of an unchanged
    tag, or each read and the chat of the copy built anew for a changed one. A Stop or a cancellation that comes with
    that word holds the chat as well. Nothing sent, the attempt is given back. A call that did not wait is asked
    nothing."""
    import asyncio

    from ouroboros import _usage_wait, model_wait
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted
    from ouroboros.physical_attempt_context import LinkedRowsWithheld, with_queue_wait_admission
    from tests._usage_store_testing import attempt_rows_in_start_order

    server = install_http(_Ollama(["completion"], template_source="go_template"))
    target = _native_route(monkeypatch)
    prepared, confirmed, rebuilt = 3, 4, 7  # the requests made once each of these reads its tag
    withdrawn_at = {"withdrawn-reading": confirmed, "withdrawn-rebuilding": confirmed + 1, "withdrawn-rebuilt": rebuilt}
    paths, asked, gone, stopped, caller = [], [], [], [], []
    mark, control = ua.mark_dispatched, model_wait.dispatch_control_reason

    def serve(request):
        paths.append(request.url.path)
        if asynchronous and not caller:
            caller.append(asyncio.current_task())
        if tag == "supports-tools" and len(paths) == confirmed:
            server.shown["capabilities"] = ["completion", "tools"]
        if len(paths) == withdrawn_at.get(ending):
            gone.append(True)
        if tag == "busy-once" and len(paths) == confirmed:
            return httpx.Response(503, json={"error": "busy"})
        return server(request)

    def dispatched(*args, **kwargs):
        if ending != "unwaited" and len(paths) == prepared:
            _usage_wait._note_presend_wait()  # as on contention, without a real wait or competing writer
            gone.extend([True] * (ending == "withdrawn-waiting"))
        return mark(*args, **kwargs)

    def admission():
        asked.append(len(paths))
        if gone or ending == "unwaited":
            raise LinkedRowsWithheld("withdrawn")
        if ending == "stopped" and len(paths) == confirmed:
            stopped.append(True)
        if ending == "cancelled" and len(paths) == confirmed:
            caller[0].get_loop().call_soon_threadsafe(caller[0].cancel)
            assert _usage_wait._CANCEL.get().wait(5), "the caller left while its word was still open"

    install_http(serve)
    monkeypatch.setattr(ua, "mark_dispatched", dispatched)
    monkeypatch.setattr(model_wait, "dispatch_control_reason",
                        lambda *args, **kwargs: "cancelled" if stopped else control(*args, **kwargs))
    goes_on = ending in ("stands", "unwaited")
    with ua.usage_scope(_scope(data_root)), with_queue_wait_admission(admission):
        args = dict(target=target, tools=TOOLS, tools_optional=True, asynchronous=asynchronous)
        if goes_on:
            assert chat(**args)[0]["content"] == "391"
        else:
            with pytest.raises({"stopped": PhysicalDispatchInterrupted, "cancelled": asyncio.CancelledError}.get(
                    ending, LinkedRowsWithheld)):
                chat(**args)
    reads = ["/api/version", "/api/ps", "/api/show"]
    before_chat = [*reads, "/api/show", *{"supports-tools": reads, "busy-once": ["/api/show"]}.get(tag, [])]
    rows = attempt_rows_in_start_order(data_root)
    if goes_on:
        assert paths == [*before_chat, "/api/chat", "/api/ps"]
        assert [bool(post.get("tools")) for post in server.posts] == [tag == "supports-tools"]
        assert [row["state"] for row in rows] == ["released"] * (tag == "supports-tools") + ["settled"]
        assert set(asked) == (set(range(prepared, len(before_chat) + 1)) if ending == "stands" else set())
    else:
        held = withdrawn_at.get(ending, prepared if ending == "withdrawn-waiting" else confirmed)
        assert paths == before_chat[:held] and asked[-1] == held, "nothing is read or sent past the word that held it"
        reason = {"stopped": "_PhysicalSendNotStarted", "cancelled": "PresendReadCancelled"}.get(
            ending, "_WithheldCatalogueExpired" if tag == "supports-tools" else "LinkedRowsWithheld")
        assert [(row["state"], row["reason"]) for row in rows] == [("released", f"before_dispatch_failed:{reason}")]


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("tag", ["healthy", "same-tag", "supports-tools", "still-unavailable", "strict", "leave-revoked",
                                 "recovers-to-tools", "recovers-to-chat"])
def test_final_ollama_show_recovers_once_before_any_chat_post(install_http, monkeypatch, data_root,  # noqa: F811
                                                            asynchronous, tag):
    """After a lost confirmation and reread, the rebuild must use its own fresh evidence in either direction."""
    from contextlib import nullcontext

    from ouroboros.llm_ollama_wire import OllamaRouteUnsettledError
    from ouroboros.transport_custody import single_physical_send
    from tests._usage_store_testing import attempt_rows_in_start_order

    def reply(body):
        if server.shown["capabilities"] == ["completion"] and body.get("tools"):
            return httpx.Response(400, json={"error": "registry.ollama.ai/library/mock-model:latest does not support tools"})
        return completed()

    server = _Ollama(["completion"], reply=reply, template_source="go_template")
    first_show, leave, failures = None, True, []

    def serve(request):
        nonlocal leave
        if request.url.path == "/api/show" and first_show is not None:
            ordinal = len(server.shows) - first_show + 1
            if tag != "healthy" and (ordinal == 2 or tag == "still-unavailable" and ordinal > 2
                                     or tag in ("recovers-to-tools", "recovers-to-chat") and ordinal == 3):
                # Read one prepares the copy, read two is the confirmation. Fault this response, not the function.
                server.shows.append(json.loads(request.content))
                failures.append(ordinal)
                assert not server.posts
                if tag == "supports-tools" or tag == "recovers-to-tools" and ordinal == 3:
                    server.shown.update(capabilities=["completion", "tools"],
                                        manifests=[{"selected": True, "digest": "sha256:new"}])
                elif tag == "leave-revoked":
                    leave = False
                return httpx.Response(503, json={"error": "busy"})
        return server(request)

    install_http(serve)
    target = _native_route(monkeypatch)
    first_show = len(server.shows)
    args = dict(target=target, tools=TOOLS, tools_optional=lambda: leave, asynchronous=asynchronous)
    scope = single_physical_send(lambda _reservation: None) if tag == "strict" else nullcontext()
    with ua.usage_scope(_scope(data_root)), scope:
        if tag in ("strict", "leave-revoked"):
            with pytest.raises(OllamaRouteUnsettledError, match="tool support changed|A route changed"):
                chat(**args)
            assert not server.posts and len(server.shows) - first_show == 2
        elif tag == "still-unavailable":
            with pytest.raises(httpx.HTTPStatusError) as refused:
                chat(**args)
            assert refused.value.response.status_code == 400
            [post] = server.posts
            assert post["tools"] and failures == [2, 3, 4]  # the last read prepares the one full copy
        else:
            message, usage = chat(**args)
            [post] = server.posts
            supports_tools = tag in ("supports-tools", "recovers-to-tools")
            assert message["content"] == "391" and bool(post.get("tools")) is supports_tools
            assert bool(usage.get("wire_layout", {}).get("tools_withheld")) is not supports_tools
            assert len(server.shows) - first_show == {"healthy": 2, "same-tag": 3, "supports-tools": 4,
                                                       "recovers-to-tools": 4, "recovers-to-chat": 5}[tag]
            if tag in ("recovers-to-tools", "recovers-to-chat"):
                assert failures == [2, 3]
    states = [row["state"] for row in attempt_rows_in_start_order(data_root)]
    if tag == "still-unavailable":
        assert len(states) == 2 and states[0] == "released"  # don't infer the billed outcome of the 400
    else:
        assert states == {"healthy": ["settled"], "same-tag": ["settled"], "supports-tools": ["released", "settled"],
                          "strict": ["released"], "leave-revoked": ["released"],
                          "recovers-to-tools": ["released", "settled"], "recovers-to-chat": ["released", "settled"]}[tag]


def test_a_call_without_a_leave_makes_no_extra_read_and_sends_as_today(install_http, monkeypatch,
                                                                       data_root):  # noqa: F811
    """The extra ``/api/show`` can change only a call that may go without its catalogue: without that leave a fresh
    record that says no tools is read as today. A tag pulled to a thinking manifest adds no ``think`` the target would
    not send; a record kept before tools were read whose save would be busy holds no send; a re-read after the queue
    wait that fails holds no send."""
    server = install_http(_Ollama(["completion"]))
    _compatible_target(monkeypatch, OLLAMA)
    _send(tools=None)
    reads = len(server.shows)
    server.shown.update(capabilities=["completion", "tools", "thinking"],
                        manifests=[{"digest": "sha256:other", "selected": True}])
    _send()
    assert len(server.shows) == reads and server.posts[-1]["tools"] and "think" not in server.posts[-1]
    root = ce.canonical_evidence_root()
    with ce._store_transaction(root):
        data = ce._load(root)
        for record in data["native_protocols"].values():
            record.pop("tools"), record.pop("selected")  # a record from before this change
        ce._save(root, data)
    saved = ce._store_evidence
    monkeypatch.setattr(ce, "_store_evidence", lambda root, namespace, *args, **kwargs: namespace != "native_protocols"
                        and saved(root, namespace, *args, **kwargs))
    _send(tools=None)
    _queued(monkeypatch, lambda: setattr(server, "show_status", 503))
    _send(tools=None)
    assert len(server.posts) == 4 and len(server.shows) == reads + 1  # queue-only locality refresh, not a tools read


@pytest.mark.parametrize("form", ["no catalogue", "tool_choice none", "auto"])
def test_the_extra_read_changes_only_the_tools_and_only_where_it_can_change_the_request(install_http, monkeypatch,
                                                                                      data_root, form):  # noqa: F811
    """Astra (S5 r2, 2): the record says 16384 and no tools; the tag moves to a manifest whose ``/api/show`` states
    tools with an empty ``model_info``. A call that can withhold nothing makes no extra read; the ``auto`` one reads
    it, sends its catalogue and keeps the record's window (``num_ctx`` 4096) instead of ending before its POST."""
    from ouroboros import llm_ollama
    server = install_http(_Ollama(["completion"], model_info={"general.architecture": "sample",
                                                              "sample.context_length": 16384}))

    def send(tools, choice="auto", **options):
        target = _compatible_target(monkeypatch, OLLAMA)
        assert llm_ollama.is_ollama(target, no_proxy=True, before_send=True)
        return chat(target=target, tools=tools, tool_choice=choice, window=4096, **options)

    send(None)
    reads = len(server.shows)
    server.shown = {"capabilities": ["completion", "tools"], "model_info": {}, "details": {"format": "safetensors"},
                    "manifests": [{"selected": True, "digest": "sha256:B"}]}
    message, _usage = send(None if form == "no catalogue" else TOOLS, "none" if form == "tool_choice none" else "auto",
                           tools_optional=True)
    assert message["content"] and server.posts[-1]["options"]["num_ctx"] == 4096
    assert len(server.shows) == reads + (form == "auto") and bool(server.posts[-1].get("tools")) is (form == "auto")


def test_the_extra_read_adds_no_think_to_a_call_without_a_catalogue(install_http, monkeypatch,
                                                                    data_root):  # noqa: F811
    """Astra (S5 r2, 2): a tag moved to a manifest with tools and thinking; a leave on a call without a catalogue reads
    nothing more and sends no ``think`` the target would not send."""
    from ouroboros import llm_ollama
    server = install_http(_Ollama(["completion"]))

    def send(**options):
        target = _compatible_target(monkeypatch, OLLAMA)
        assert llm_ollama.is_ollama(target, no_proxy=True, before_send=True)
        return chat(target=target, tools=None, reasoning_effort="high", **options)

    send()
    reads = len(server.shows)
    server.shown.update(capabilities=["completion", "tools", "thinking"],
                        manifests=[{"digest": "sha256:other", "selected": True}])
    send(tools_optional=True)
    assert len(server.posts) == 2 and len(server.shows) == reads and "think" not in server.posts[-1]


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("named", [False, True], ids=["no digest", "selected digest"])
def test_the_optional_read_uses_the_replacement_tag_policy(install_http, monkeypatch, asynchronous, named):
    """A complete /show of the tag sets wire policy, even if /ps names the old load and /show names no digest."""
    server = install_http(_Ollama(["completion"], template_source="gguf_chat_template"))
    target = _native_route(monkeypatch)
    assert target["ollama_record"]["digest"] != target["ollama_record"]["selected"]
    original_digest = target["ollama_record"]["digest"]
    server.shown.update(model_info={**ARCH, "fixture.context_length": 98_304},
                        capabilities=["completion", "tools", "thinking"], template_source="go_template")
    selected = "sha256:replacement" if named else ""
    if named:
        server.shown["manifests"] = [{"digest": selected, "selected": True}]
    else:
        del server.shown["manifests"]
    reads = len(server.shows)
    message, usage = chat(target=target, tools=TOOLS, tools_optional=True, window=200_000, asynchronous=asynchronous)
    [post] = server.posts
    assert message["content"] == "391" and len(server.shows) == reads + 1
    assert post["tools"] and post["think"] == "high" and post["options"]["num_ctx"] == 98_304
    assert usage["ollama_context"]["loaded"] == 98_304
    record = _native_route(monkeypatch)["ollama_record"]
    assert record["digest"] == original_digest and record["selected"] == selected
    assert (record["maximum"], record["thinking_mode"], record["template_source"]) == (98_304, "legacy", "go_template")


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("cloud_show", [
    {"remote_host": "https://example.invalid", "capabilities": ["completion", "tools"]},
    {"remote_model": "mock-cloud"},
], ids=["host with capabilities", "model alone"])
def test_an_optional_read_of_a_cloud_tag_cannot_borrow_the_old_manual_window(
        install_http, monkeypatch, asynchronous, cloud_show):
    from ouroboros.llm_ollama_wire import OllamaRouteUnsettledError

    server = install_http(_Ollama(["completion", "thinking"], template_source="gguf_chat_template"))
    target = _native_route(monkeypatch)
    old = target["ollama_record"]
    assert server.loaded and old["local_model"] is True and old["maximum"] == 131_072
    server.shown = cloud_show
    reads = len(server.shows)
    with pytest.raises(OllamaRouteUnsettledError, match="did not state .* context maximum") as caught:
        chat(target=target, tools=TOOLS, tools_optional=True, window=4096, asynchronous=asynchronous)
    assert caught.value.code == "ollama_window_unavailable"
    assert not server.posts and len(server.shows) == reads + 1
    record = _native_route(monkeypatch)["ollama_record"]
    assert record["digest"] == old["digest"] and record["local_model"] is False
    assert (record["maximum"], record["selected"], record["thinking_mode"]) == (0, "", None)
    assert "template_source" not in record


def _native_route(monkeypatch):
    """The saved route as a send's admission leaves it, the record kept for it loaded (``is_ollama``)."""
    from ouroboros import llm_ollama

    target = _compatible_target(monkeypatch, OLLAMA)
    assert llm_ollama.is_ollama(target, no_proxy=True, before_send=True)
    return target


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("model", ["pulled again with tools", "still without tools"])
def test_removing_the_last_fallback_during_ps_requires_its_own_tag_read(install_http, monkeypatch, data_root,
                                                                       model, asynchronous):  # noqa: F811
    """Read the live leave after /ps, through both LLMClient entry points, never the now-stale loaded runner."""
    import asyncio

    without = model == "still without tools"
    server = _Ollama(["completion"], reply=lambda body: httpx.Response(400, json={
        "error": "registry.ollama.ai/library/mock-model:latest does not support tools"})
        if without and body.get("tools") else completed())
    armed, leave = False, False

    def handle(request):
        nonlocal leave
        if armed and request.url.path == "/api/ps":
            leave = True
            if not without:
                server.shown["capabilities"] = ["completion", "tools"]
        return server(request)

    install_http(handle)
    _native_route(monkeypatch)
    reads = len(server.shows)
    armed = True
    client = LLMClient()
    args = dict(model=SETTINGS["OUROBOROS_MODEL"], messages=copy.deepcopy(ROWS), tools=TOOLS,
                tools_optional=lambda: leave, no_proxy=True)
    message, _ = asyncio.run(client.chat_async(**args)) if asynchronous else client.chat(**args)
    [post] = server.posts
    assert message["content"] == "391" and bool(post.get("tools")) is not without
    assert len(server.shows) == reads + (2 if without else 1)  # an actually withheld copy also checks immediately before POST


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("had_fallback", [False, True], ids=["unchanged-leave", "late-leave"])
@pytest.mark.parametrize("repulled", [False, True])
def test_the_alternating_copy_after_a_500_reads_its_own_tag(install_http, monkeypatch, data_root,
                                                          asynchronous, had_fallback, repulled):  # noqa: F811
    """The first /api/chat actually refuses before output; each new wire copy must earn its own omission."""
    history, leave, reads_at_refusal = [*ROWS, *EXCHANGE, {"role": "user", "content": "And now?"}], not had_fallback, []

    def reply(body):
        nonlocal leave
        if len(server.posts) == 1:
            reads_at_refusal.append(len(server.shows))
            leave = True
            if repulled:
                server.shown.update(capabilities=["completion", "tools"], manifests=[{"selected": True, "digest": "new"}])
            return httpx.Response(500, json={"error": "read manifest: input/output error"})
        if not repulled and body.get("tools"):
            return httpx.Response(400, json={"error": "mock-model does not support tools"})
        return completed()

    server = install_http(_Ollama(["completion"], reply=reply, template_source="gguf_chat_template"))
    message, _ = chat(target=_native_route(monkeypatch), messages=copy.deepcopy(history), tools=TOOLS,
                      tools_optional=lambda: leave, asynchronous=asynchronous)
    first, second = server.posts
    assert message["content"] == "391" and first["messages"] != second["messages"]
    assert [bool(post.get("tools")) for post in (first, second)] == [had_fallback, repulled]
    assert len(server.shows) - reads_at_refusal[0] == (1 if repulled else 2)


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("moment", ["while its statement waits for the store", "before its statement"])
def test_a_leave_withdrawn_before_the_post_holds_a_request_without_its_catalogue(install_http, monkeypatch, data_root,
                                                                                moment, asynchronous):  # noqa: F811
    """No Fallback was set and this send's own /api/show said no tools, so the request was built without its
    catalogue; the owner saves a Fallback while the send's load statement waits for the evidence store, or before it
    is written. The leave is read again after that statement, last before the POST: nothing goes, and a request held
    before its statement writes none."""
    from ouroboros import llm_attempt, llm_ollama
    from ouroboros.llm_ollama_wire import OllamaRouteUnsettledError

    server, leave, written = install_http(_Ollama(["completion"])), [True], []
    record_window, waiting = llm_ollama.record_window, moment.startswith("while")

    def statement(target, window, **kwargs):
        written.append(window)
        if waiting:
            leave[0] = False  # the owner saves a Fallback while another writer holds the store
        return record_window(target, window, **kwargs)

    def saved_first(execute):
        def dispatched(request, send, before_dispatch):
            if not waiting:
                leave[0] = False  # the owner saves a Fallback before the send's dispatch
            return execute(request, send, before_dispatch)
        return dispatched
    monkeypatch.setattr(llm_ollama, "record_window", statement)
    for name in ("_execute_candidate", "_execute_candidate_async"):
        monkeypatch.setattr(llm_attempt, name, saved_first(getattr(llm_attempt, name)))
    with pytest.raises(OllamaRouteUnsettledError, match="route changed while waiting"):
        chat(tools=TOOLS, tools_optional=lambda: leave[0], asynchronous=asynchronous)
    assert server.posts == [] and len(written) == (1 if waiting else 0)


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_a_successful_rollback_journal_reservation_commit_can_outlive_a_tag(install_http, monkeypatch, data_root,
                                                                         asynchronous):  # noqa: F811
    """A real SQLite reader pins COMMIT without surfacing a retry. PENDING (blocking a new reader) orders the pull."""
    import sqlite3
    import time
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import closing
    from pathlib import Path

    from ouroboros import _usage_wait, platform_layer, store, usage_store
    from ouroboros.request_wire_contract import physical_candidate_bytes
    from tests._store_journal_shared import use_journal
    from tests._usage_store_testing import attempt_rows_in_start_order

    use_journal(monkeypatch, "PERSIST")
    monkeypatch.setattr(platform_layer, "kernel_file_locks_enforced", lambda _path, **_kwargs: True)
    usage_store.migrate_from_journal(data_root)
    assert usage_store.store_tier(data_root, wait_sec=0, migrate=False) == store.TIER_ENFORCED
    path = data_root / usage_store.STORE_REL
    at_post = []

    def reply(_body):
        at_post.append([(row["attempt_id"], row["state"]) for row in attempt_rows_in_start_order(data_root)])
        return completed()

    server = install_http(_Ollama(["completion"], reply=reply))
    target = _native_route(monkeypatch)
    reserve, reservations = ua.reserve_attempt, []

    def reserved(request):
        before = _usage_wait.presend_wait_generation()
        receipt = reserve(request)
        reservations.append((_usage_wait.presend_wait_generation() - before, receipt.attempt_id))
        return receipt

    monkeypatch.setattr(ua, "reserve_attempt", reserved)

    def send():
        with ua.usage_scope(_scope(data_root)):
            return chat(target=target, tools=TOOLS, tools_optional=True, asynchronous=asynchronous)

    with closing(sqlite3.connect(path, isolation_level=None)) as reader, \
            closing(sqlite3.connect(path, timeout=0, isolation_level=None)) as observer, ThreadPoolExecutor(1) as pool:
        assert reader.execute("PRAGMA journal_mode").fetchone()[0] != "wal"
        reader.execute("BEGIN")
        reader.execute("SELECT count(*) FROM attempts").fetchone()  # real SQLite SHARED lock
        response = pool.submit(send)
        try:
            until = time.monotonic() + 8
            while True:
                try:
                    observer.execute("SELECT count(*) FROM attempts").fetchone()
                except sqlite3.OperationalError as error:
                    assert store.busy(error) and not reservations and not server.posts and not response.done()
                    server.shown.update(capabilities=["completion", "tools"])
                    break
                assert time.monotonic() < until and not response.done(), "reservation COMMIT never took the PENDING lock"
                time.sleep(0.01)
        finally:
            reader.rollback()
        message, _ = response.result(timeout=10)

    blocked, answered = attempt_rows_in_start_order(data_root)
    assert reservations == [(0, blocked["attempt_id"]), (0, answered["attempt_id"])]
    assert (blocked["state"], answered["state"]) == ("released", "settled")
    assert at_post == [[(blocked["attempt_id"], "released"), (answered["attempt_id"], "dispatched")]]
    for row in (blocked, answered):
        ref = row["candidate_manifest_ref"]
        raw = Path(ref["path"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == ref["sha256"]
        manifest = json.loads(raw)
        assert (manifest["call_id"], manifest["candidate_raw_sha256"]) == (row["attempt_id"], row["candidate_raw_sha256"])
    assert blocked["candidate_raw_sha256"] != answered["candidate_raw_sha256"]
    assert message["content"] == "391" and len(server.posts) == 1 and server.posts[0]["tools"]
    assert answered["candidate_raw_sha256"] == hashlib.sha256(physical_candidate_bytes(server.posts[0])).hexdigest()


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("stage", ["load-thread", "load-sidecar", "manifest-thread", "extra-read-busy"])
def test_a_withheld_catalogue_is_rechecked_if_an_evidence_write_waited(install_http, monkeypatch, data_root,
                                                                     stage, asynchronous):  # noqa: F811
    """Keep /api/ps on the old runner. Change the tag only once the real capability lock is contended."""
    import time
    from threading import Event, Thread
    from ouroboros import llm_ollama, net_transport, platform_layer
    from ouroboros.utils import json_update_lock

    server, cuts = _Ollama(["completion"]), []
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "1")

    def serve(request):
        if request.url.path == "/api/chat":
            cuts.append(net_transport._SEND_CUT.get())
        elif request.url.path == "/api/show":
            assert net_transport._SEND_CUT.get() is None
        return server(request)

    install_http(serve)
    target = _native_route(monkeypatch)
    reads = len(server.shows)
    chat(target=target, tools=TOOLS, tools_optional=True, asynchronous=asynchronous)
    assert len(server.shows) == reads + 2 and "tools" not in server.posts[-1] and cuts[-1] is not None
    server.posts.clear()

    lock, root = ce._STORE_LOCK, ce.canonical_evidence_root()
    holding, seeking, changed = Event(), Event(), Event()
    sidecar = stage == "load-sidecar"

    class ObservedLock:
        def acquire(self, blocking=True):
            if lock.acquire(False):
                return True
            seeking.set()
            return blocking and lock.acquire()

        def __enter__(self):
            self.acquire()

        def __exit__(self, *_exc):
            self.release()

        release = staticmethod(lock.release)

    def witnessed_sleep(delay):
        seeking.set()
        assert changed.wait(4)
        time.sleep(delay)

    if sidecar:
        monkeypatch.setattr(platform_layer, "time", SimpleNamespace(**{**vars(time), "sleep": witnessed_sleep}))
    else:
        monkeypatch.setattr(ce, "_STORE_LOCK", ObservedLock())

    def holder():
        with json_update_lock(ce._store_path(root)) if sidecar else lock:
            holding.set()
            if seeking.wait(3):
                if stage == "extra-read-busy":
                    server.show_status = 503
                elif sidecar:  # a cloud proxy still serving the old runner in /api/ps
                    server.shown.update(remote_host="https://ollama.com:443", remote_model="mock-model")
                else:
                    server.shown["capabilities"] = ["completion", "tools"]
                server.shown["manifests"][0]["digest"] = "sha256:replacement"
                changed.set()

    thread = Thread(target=holder)
    boundary = "_remember" if stage == "manifest-thread" else "_send_load_sequence"
    original = getattr(llm_ollama, boundary)

    def during(*args, **kwargs):
        if thread.ident is None:
            thread.start()
            assert holding.wait(4)
        return original(*args, **kwargs)

    def send():
        return chat(target=_native_route(monkeypatch), tools=TOOLS, tools_optional=True, asynchronous=asynchronous)

    if stage == "manifest-thread":  # a first negative /api/show which actually needs to publish
        server.shown["manifests"][0]["digest"] = "sha256:before-wait"
    with monkeypatch.context() as armed:
        armed.setattr(llm_ollama, boundary, during)
        try:
            assert send()[0]["content"] == "391"
        finally:
            if thread.ident is not None:
                thread.join(5)
    assert changed.is_set() and not thread.is_alive()
    # Two reads for the warm-up, then preparation, final confirmation and one rebuild read.
    # Only extra-read-busy gets one additional confirmation read after HTTP 503.
    assert len(server.shows) == reads + (6 if stage == "extra-read-busy" else 5)
    assert len(server.posts) == 1 and server.posts[0]["tools"]
    if sidecar or stage == "extra-read-busy":
        assert cuts[-1] is None


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("ending", ["revoked", "answered", "already loaded", "no closing read", "lost wire",
                                    "rival", "same size rival", "400 loaded", "400 not loaded"])
def test_an_explicit_new_window_is_not_a_load_until_observed(install_http, monkeypatch, data_root,
                                                           ending, asynchronous):  # noqa: F811
    from ouroboros import llm_attempt, llm_ollama
    from ouroboros.llm_ollama_wire import OllamaRouteUnsettledError

    wanted, requested, rival = 32_768, 90_000, 65_536
    old = wanted if ending == "already loaded" else 16_384
    server = _Ollama(["completion"], model_info={"general.architecture": "sample", "sample.context_length": wanted})
    leave = [True]
    server.window = old
    install_http(server)
    root = ce.canonical_evidence_root()
    key = llm_ollama._identity(_compatible_target(monkeypatch, OLLAMA))
    scope = key.removeprefix("ollama:")
    assert llm_ollama.record_window(_native_route(monkeypatch), old) == 1

    def snapshot():
        data = ce._read(root)
        return data["main_windows"][scope], data["probes"][key]

    before = copy.deepcopy(snapshot())
    other_write = []

    def reply(body):
        assert body["options"]["num_ctx"] == wanted and "tools" not in body
        if ending == "already loaded":
            assert snapshot()[1]["detail"] == f"Ollama /api/ps (requested {requested})"
        else:
            assert snapshot() == before, "selecting num_ctx has not published it"
        if ending == "rival":
            assert llm_ollama.record_window(_native_route(monkeypatch), rival) == 2
        if ending == "same size rival":
            # Unlike a changed total, a refreshed receipt with a different intent shares the original sequence.
            assert llm_ollama.record_window(_native_route(monkeypatch), old, requested=old) == 1
            other_write.append(copy.deepcopy(snapshot()))
        if ending == "lost wire":
            raise httpx.ReadError("reply lost after POST")
        if ending.startswith("400"):
            if ending == "400 not loaded":
                server.window = old
            return httpx.Response(400, json={"error": "request (90068 tokens) exceeds the available context size (32768 tokens)"})
        return completed()

    server.reply = reply
    install_http(lambda request: httpx.Response(503) if ending == "no closing read" and server.posts
                 and request.url.path == "/api/ps" else server(request))

    def revoked(execute):
        def dispatch(request, send, before_dispatch):
            leave[0] = False
            return execute(request, send, before_dispatch)
        return dispatch

    def send():
        return chat(target=_native_route(monkeypatch), tools=TOOLS, tools_optional=lambda: leave[0], window=requested,
                    asynchronous=asynchronous)

    order = None
    if ending == "revoked":
        for name in ("_execute_candidate", "_execute_candidate_async"):
            monkeypatch.setattr(llm_attempt, name, revoked(getattr(llm_attempt, name)))
        with pytest.raises(OllamaRouteUnsettledError, match="route changed while waiting"):
            send()
        assert server.posts == []
    elif ending.startswith("400"):
        with pytest.raises(httpx.HTTPStatusError) as refused:
            send()
        order = refused.value.ollama_load_statement[1]
        assert refused.value.nominal_context_window == (wanted if ending == "400 loaded" else old)
    elif ending == "lost wire":
        from ouroboros.loop_llm_call import classify_llm_exception
        from tests._usage_store_testing import attempt_rows_in_start_order

        with ua.usage_scope(_scope(data_root)), pytest.raises(httpx.ReadError) as interrupted:
            send()
        assert len(server.posts) == 1 and classify_llm_exception(interrupted.value).kind == "provider_outcome_unknown"
        [attempt] = attempt_rows_in_start_order(data_root)
        assert attempt["state"] == "unresolved"
    else:
        message, usage = send()
        assert message["content"] == "391" and len(server.posts) == 1
        order = usage["ollama_load_statement"][1]
        assert usage["ollama_context"]["loaded"] == (None if ending == "no closing read" else wanted)
    loaded = ending in {"answered", "400 loaded"}
    assert order == (1 if ending == "already loaded" else 2 if loaded else None)
    frontier, probe = snapshot()
    if loaded or ending == "rival":
        [read] = frontier["reads"]
        assert read["tokens"] == probe["window_tokens"] == (rival if ending == "rival" else wanted)
        assert read["sequence"] == probe["window_sequence"] == 2
        assert probe["detail"] == ("Ollama /api/ps" if ending == "rival" else f"Ollama /api/ps (requested {requested})")
    elif ending == "already loaded":
        assert probe["window_tokens"] == wanted and probe["detail"] == f"Ollama /api/ps (requested {requested})"
    elif ending == "same size rival":
        assert [(frontier, probe)] == other_write
    else:
        assert (frontier, probe) == before


def test_a_slot_wait_keeps_one_final_negative_read(install_http, monkeypatch, data_root):  # noqa: F811
    """On an admitted, loaded runner, only the prepared copy and the final boundary read the unchanged tag."""
    server, paths = _Ollama(["completion"]), []

    def handle(request):
        paths.append(request.url.path)
        return server(request)

    install_http(handle)
    _native_route(monkeypatch)
    assert paths == ["/api/version", "/api/ps", "/api/show"]  # cold discovery is its own read
    paths.clear()
    _queued(monkeypatch, lambda: paths.append("slot released"))
    message, _ = LLMClient().chat(ROWS, SETTINGS["OUROBOROS_MODEL"], tools=TOOLS, tools_optional=True, no_proxy=True)
    assert paths == ["/api/version", "/api/ps", "/api/show", "slot released", "/api/version", "/api/ps",
                     "/api/show", "/api/chat", "/api/ps"]  # final /show after waiting and rechecking the runner
    assert message["content"] == "391" and len(server.posts) == 1 and "tools" not in server.posts[0]


@pytest.mark.parametrize("entry", ["chat", "chat_async"])
def test_a_positional_caller_of_the_client_never_gives_the_leave(monkeypatch, install_http, data_root,
                                                                 entry):  # noqa: F811
    """Every parameter the client's entries had before this change, ``work_role`` last, bound by position: a role
    there never lands on the leave, so the catalogue goes to a model whose ``/api/show`` says it takes no tools."""
    import asyncio
    import inspect

    server = install_http(_Ollama(["completion"]))
    _compatible_target(monkeypatch, OLLAMA)
    method = getattr(LLMClient(), entry)
    given = {"messages": copy.deepcopy(ROWS), "model": "openai-compatible::mock-model", "tools": TOOLS,
             "no_proxy": True, "max_tokens": 32, "work_role": "main"}
    parameters = inspect.signature(method).parameters
    assert parameters["tools_optional"].kind is inspect.Parameter.KEYWORD_ONLY
    slots = [p for p in parameters.values() if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    assert slots[-1].name == "work_role"
    positional = [given.get(p.name, p.default) for p in slots]
    reply = asyncio.run(method(*positional)) if entry == "chat_async" else method(*positional)
    assert reply[0]["content"] and server.posts[-1]["tools"]


@pytest.mark.parametrize("stream", [False, True])
def test_a_tool_call_to_a_withheld_catalogue_is_not_run_and_its_usage_is_kept(install_http, tmp_path,
                                                                             stream):  # noqa: F811
    """Only a request this rule withheld from: its answer's tool call is an unusable reply (not a refusal before
    generation), with the counters the server sent kept for the attempt. A request that carried the catalogue, or
    one its caller sent without (``none``), gets the call as today."""
    from ouroboros.llm_stream import RejectedProviderStream
    from ouroboros.loop_llm_call import classify_llm_exception
    from tests._usage_store_testing import attempt_rows_in_start_order

    call = {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_value",
                                                                            "arguments": {"name": "x"}}}]}
    install_http(_Ollama(["completion"], reply=completed(message=call, prompt_eval_count=31, eval_count=7)))
    with ua.usage_scope(ua.UsageScope(drive_root=tmp_path, task_id="withheld", root_task_id="withheld")), \
            pytest.raises(RejectedProviderStream) as caught:
        chat(tools=TOOLS, stream=stream, tools_optional=True)
    said = classify_llm_exception(caught.value)
    assert (said.kind, said.retry_same_request) == ("provider_error", False)
    assert caught.value.stream_receipt["complete"] and caught.value.stream_usage["prompt_tokens"] == 31
    [row] = attempt_rows_in_start_order(tmp_path)
    assert (row["state"], row["prompt_tokens"], row["completion_tokens"]) == ("settled", 31, 7)
    for options in ({}, {"tool_choice": "none", "tools_optional": True}):
        message, _ = chat(tools=TOOLS, stream=stream, **options)
        assert message["tool_calls"][0]["function"]["name"] == "get_value", options


def test_an_explicit_cloud_route_keeps_its_catalogue(install_http):  # noqa: F811
    server = install_http(_Ollama(["completion"]))
    _, usage = chat(target={**_ollama_target(), "resolved_model": "mock-model:cloud"}, tools=TOOLS, tools_optional=True)
    assert server.posts[-1]["tools"] and "tools_withheld" not in usage.get("wire_layout", {})


def _ollama_target():
    from tests._ollama import TARGET

    return dict(TARGET)


def test_models_shows_ollamas_statement_from_the_record_the_send_reads(install_http, monkeypatch,
                                                                       data_root):  # noqa: F811
    """The line is a projection of the native record (no copy, no network): Ollama's statement, dated by its record,
    in place of a refusal the route also holds; nothing once the record says tools. A display fact seeded false never
    withholds a catalogue the model's own statement keeps."""
    from ouroboros.response_limits import response_limit_preview

    server = install_http(_Ollama(["completion"]))
    _compatible_target(monkeypatch, OLLAMA)
    settings = {**SETTINGS, "OPENAI_COMPATIBLE_BASE_URL": OLLAMA}
    route = {**_saved_route(), "base_url": OLLAMA}
    local_role_order._keep_fact({"provider": "openai-compatible", "base_url": OLLAMA, "ollama_record": {"protocol": "ollama"},
                            "capability_route": {"provider": "openai-compatible", "base_url": OLLAMA,
                                                 "model": "openai-compatible::mock-model"}}, "tools", {"source": "refusal"})
    assert _seen(local_role_order.route_notes(route)) == [("tools", "ollama", "refusal")]
    _send(tools_optional=True)
    assert "tools" not in server.posts[-1]
    reads = len(server.shows) + len(server.gets)
    notes = response_limit_preview(ce.canonical_evidence_root(), route, settings=settings)["route_notes"]
    assert [(note["fact"], note["path"], note["source"]) for note in notes] == [("tools", "ollama", "ollama")]
    assert len(server.shows) + len(server.gets) == reads, "the preview reads no network"
    server.shown["capabilities"] = ["completion", "tools"]
    _send(tools_optional=True)
    assert server.posts[-1]["tools"]
    notes = response_limit_preview(ce.canonical_evidence_root(), route, settings=settings)["route_notes"]
    assert [(note["fact"], note["source"]) for note in notes] == [("tools", "refusal")]  # the refusal stands, as it was



@pytest.mark.parametrize("before", ["another manifest without tools", "a record kept before tools were read"])
def test_a_new_manifests_statement_is_dated_the_day_it_was_read(install_http, monkeypatch, data_root,  # noqa: F811
                                                                before):
    """Astra (S5 r3, 3.6), with a controlled clock: yesterday's read kept the window record (manifest A without tools,
    or a record of a client that kept no tools statement); today the send's extra read finds manifest B without tools.
    The window keeps its own freshness, and Settings › Models dates B's statement today, not by A's read."""
    from datetime import datetime, timedelta, timezone

    from ouroboros import utils
    from ouroboros.response_limits import response_limit_preview

    server = install_http(_Ollama(["completion"]))
    _compatible_target(monkeypatch, OLLAMA)
    settings, route = {**SETTINGS, "OPENAI_COMPATIBLE_BASE_URL": OLLAMA}, {**_saved_route(), "base_url": OLLAMA}
    yesterday = (datetime.now(timezone.utc) - timedelta(hours=23)).isoformat()
    with monkeypatch.context() as clock:
        clock.setattr(utils, "utc_now_iso", lambda: yesterday)
        _send(tools_optional=True)
    root = ce.canonical_evidence_root()
    if before.startswith("a record"):
        with ce._store_transaction(root):
            saved = ce._load(root)
            for key in ("tools", "selected"):
                next(iter(saved["native_protocols"].values())).pop(key, None)
            assert ce._save(root, saved)
    server.shown["manifests"] = [{"digest": "sha256:manifest-b", "selected": True}]
    _send(tools_optional=True)
    record = next(iter((ce._read(root).get("native_protocols") or {}).values()))
    [note] = response_limit_preview(root, route, settings=settings)["route_notes"]
    assert "tools" not in server.posts[-1] and record["selected"] == "sha256:manifest-b"
    assert record["shown_at"] == yesterday and note["seen"] != yesterday and note["seen"][:10] == utils.utc_now_iso()[:10]



def test_two_reads_of_one_new_manifest_that_state_the_same_facts_both_converse(install_http, monkeypatch,
                                                                                 data_root):  # noqa: F811
    """Astra (S5 r4, 10): a tool-less tag selects a new manifest; a second chat reads it too and publishes the same
    statement first, a moment earlier. The first chat's publication finds the same facts with another date and adopts
    the saved row: both converse without the catalogue, as with one read."""
    from ouroboros import llm_ollama

    server = install_http(_Ollama(["completion"], reply=lambda body: httpx.Response(400, json={
        "error": "registry.ollama.ai/library/mock-model:latest does not support tools"}) if body.get("tools") else completed()))
    _compatible_target(monkeypatch, OLLAMA)
    _send(tools_optional=True)
    server.shown["manifests"] = [{"digest": "sha256:manifest-b", "selected": True}]
    remember, nested = llm_ollama._remember, []

    def publish(target, row):
        if row.get("selected") == "sha256:manifest-b" and not nested:
            nested.append("started")
            nested.append(_send(tools_optional=True))  # the other chat's read publishes first
        return remember(target, row)
    monkeypatch.setattr(llm_ollama, "_remember", publish)
    server.posts.clear()
    _send(tools_optional=True)
    record = next(iter((ce._read(ce.canonical_evidence_root()).get("native_protocols") or {}).values()))
    assert nested and len(server.posts) == 2 and not any(post.get("tools") for post in server.posts)
    assert record["selected"] == "sha256:manifest-b" and record["tools"] is False


def test_a_tag_removed_and_restored_converses_again(install_http, monkeypatch, data_root):  # noqa: F811
    """Astra (S5 r3, 3.7): a tool-less tag converses, is removed (Ollama's own 404 for the model, while ``/api/ps``
    still names the old runner), and is restored: the 404 keeps the confirmed window and leaves the tools statement due
    for its next read, so the restored tag is read again and converses, as in r2."""
    server, removed = _Ollama(["completion"]), []

    def transport(request):
        if removed and request.url.path in ("/api/show", "/api/chat"):
            return httpx.Response(404, json={"error": "model 'mock-model' not found"})
        return server(request)
    install_http(transport)
    _compatible_target(monkeypatch, OLLAMA)
    _send(tools_optional=True)
    removed.append(True)
    with pytest.raises(Exception):  # the tag is gone: Ollama's 404 ends the send
        _send(tools_optional=True)
    record = next(iter((ce._read(ce.canonical_evidence_root()).get("native_protocols") or {}).values()))
    assert record.get("maximum") and "tools" not in record, record
    removed.clear()
    _send(tools_optional=True)
    assert "tools" not in server.posts[-1]


# The built-in model: one control render, the catalogue always sent.

def _rendering(data_root, monkeypatch, render):  # noqa: F811
    """The built-in model whose formatter renders ``render(messages, tools)`` (its exact count states that text's
    SHA-256 and its length as tokens) serving one file; ``(client, sent, counted, process)``."""
    sent, counted, process = [], [], {"id": 123}
    monkeypatch.setenv("LOCAL_MODEL_PORT", "1")
    evidence = lambda **_kw: {"context_window": 65_536, "confirmed": True, "process_id": process["id"],  # noqa: E731
                              "source": "published_server_arguments", "port": 1}

    def measure(payload, **_kw):
        counted.append(copy.deepcopy(payload))
        text = render(payload["messages"], payload.get("tools"))
        return {"supported": True, "input_is_exact": True, "input_tokens": len(text), "context_window": 65_536,
                "process_id": process["id"], "native_input_sha256": input_fingerprint(payload),
                "output_limit_enforced": True, "reasoning_included_in_limit": True,
                "tokenizer_template_provenance": {"rendered_prompt_sha256": hashlib.sha256(text.encode()).hexdigest()}}

    def create(**candidate):
        sent.append(copy.deepcopy(candidate))
        return _Response(text="local")

    manager = SimpleNamespace(serving_context_evidence=evidence, measure_prepared_input=measure,
                              serving_artifact=lambda: {"model_path": "/models/fixture.gguf", "port": 1})
    monkeypatch.setattr(local_model, "get_manager", lambda: manager)
    client = LLMClient(api_key="unused")
    monkeypatch.setattr(client, "_get_local_client", lambda: SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=create))))
    return client, sent, counted, process


def _local(client, data_root, rows=ROWS, tools=TOOLS):  # noqa: F811
    with ua.usage_scope(_scope(data_root)), ua.bind_physical_attempt_context(_nano(65_536)), \
            sc.main_send_scope(POLICY, []):
        return client._chat_local(copy.deepcopy(rows), tools, max_tokens=4096, tool_choice="auto")[1]


def _texts(messages):
    return "".join(str(row.get("content") or "") for row in messages)


def _no_tools(messages, tools):
    return _texts(messages)


def _same_length(messages, tools):
    return _texts(messages) + ("T" * 16 if tools else "U" * 16)  # the catalogue changes bytes, never the length


def _after_a_user_turn(messages, tools):
    return _texts(messages) + (json.dumps(tools) if tools and messages[-1]["role"] == "user" else "")


@pytest.fixture
def renders_forgotten():
    """No control render from another test: each file and process is measured here."""
    from ouroboros import llm_local

    llm_local._RENDERS.clear()
    yield
    llm_local._RENDERS.clear()


def test_a_built_in_template_that_leaves_the_tools_out_is_measured_once_and_told_once(monkeypatch, data_root,
                                                                                      renders_forgotten):  # noqa: F811
    """One control render of an ordinary request without every tool key the request carried, once per file and
    process: the same rendered prompt keeps ``count`` for the file and tells the chat once, with words that name the
    request it checked; the catalogue goes on the wire every time. A new serving process checks again."""
    client, sent, counted, process = _rendering(data_root, monkeypatch, _no_tools)
    first = _local(client, data_root)
    assert len(counted) == 2 and not {"tools", "tool_choice", "functions", "function_call"} & set(counted[1])
    assert counted[1]["messages"] == counted[0]["messages"] and all(candidate["tools"] for candidate in sent)
    assert _seen(local_role_order.route_notes({"provider": "local", "use_local": True})) == [("tools", "built_in", "count")]
    assert first["route_caution"] == ("Adding tools did not change the prompt for the request Ouroboros checked with this "
                                      "model file. For tasks that need tools, choose a file with a tool-capable chat "
                                      "template.")
    second = _local(client, data_root)
    assert len(counted) == 3 and second["route_caution_key"] == first["route_caution_key"]
    assert _told([first, second]) == ["🌐 " + first["route_caution"]] and _told([second]) == []
    process["id"] = 456
    _local(client, data_root)
    assert len(counted) == 5, "another serving process measures again"


@pytest.mark.parametrize("render", [_same_length, _after_a_user_turn], ids=["equal length, other bytes", "by role"])
def test_a_built_in_template_that_shows_the_tools_keeps_no_fact(monkeypatch, data_root, render,
                                                               renders_forgotten):  # noqa: F811
    """Equal lengths with other bytes, or tools printed only after the person's turn: the request it checks (the
    person's turn last) renders differently, so the file keeps no fact and the chat hears nothing; a ``count`` held
    from before goes. The catalogue is on the wire either way."""
    client, sent, counted, _ = _rendering(data_root, monkeypatch, render)
    local_role_order._keep_fact({"provider": "local", "use_local": True}, "tools", {"source": "count"})
    usage = _local(client, data_root)
    assert len(counted) == 2 and "route_caution" not in usage and sent[-1]["tools"]
    assert local_role_order.route_notes({"provider": "local", "use_local": True}) == []


def test_the_built_in_check_waits_for_an_ordinary_request_and_never_runs_from_the_lookahead(
        monkeypatch, data_root, renders_forgotten):  # noqa: F811
    """A round after tool results (or the price of the next one) is not the request the check measures: it waits for
    the person's turn with no earlier call; a failed control count says nothing."""
    client, _, counted, _ = _rendering(data_root, monkeypatch, _no_tools)
    _local(client, data_root, rows=[*ROWS, *EXCHANGE])
    assert len(counted) == 1
    with ua.usage_scope(_scope(data_root)), ua.bind_physical_attempt_context(_nano(65_536)):
        client._prepared_local_candidate(copy.deepcopy(ROWS), TOOLS, 4096, "auto", None, "high")
    assert len(counted) == 2, "the lookahead counts once, never a control"
    measure = local_model.get_manager().measure_prepared_input
    monkeypatch.setattr(local_model.get_manager(), "measure_prepared_input",
                        lambda payload, **kw: measure(payload, **kw) if payload.get("tools") else {"supported": False})
    usage = _local(client, data_root)
    assert "route_caution" not in usage and local_role_order.route_notes({"provider": "local", "use_local": True}) == []
