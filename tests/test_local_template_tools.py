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

    def server(request):
        if phase[0] == "ollama":
            return native(request)
        if request.url.path == "/props":
            return httpx.Response(200, json=_props(tools=phase[0] == "B", model_path=f"/models/{phase[0]}.gguf"))
        if request.url.path == "/v1/chat/completions":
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
        phase[0] = "ollama"
        assert llm_ollama.is_ollama(dict(target), no_proxy=True, before_send=True)
        phase[0] = "B"
    _queued(monkeypatch, meanwhile)
    usage = _send()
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
    from ouroboros import model_concurrency
    from ouroboros.llm_ollama_wire import OllamaRouteUnsettledError

    server = install_http(_Ollama(["completion"]))

    def after_a_wait(route, send, *, after_wait=None):
        def dispatch():
            server.shown["capabilities"] = ["completion", "tools"]  # pulled again while the request waited
            after_wait()
            return send()
        return dispatch

    monkeypatch.setattr(model_concurrency, "limit_physical_send", after_a_wait)
    with pytest.raises(OllamaRouteUnsettledError, match="changed while waiting"):
        chat(tools=TOOLS, tools_optional=True)
    assert server.posts == []


def _queued(monkeypatch, during):
    """The physical send waits in the queue; ``during`` runs before the wait's re-read (``after_wait``)."""
    from ouroboros import model_concurrency

    def after_a_wait(route, send, *, after_wait=None):
        def dispatch():
            during()
            after_wait()
            return send()
        return dispatch

    monkeypatch.setattr(model_concurrency, "limit_physical_send", after_a_wait)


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
    assert len(server.posts) == 4 and len(server.shows) == reads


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


def test_a_failed_re_read_after_the_queue_wait_counts_as_unchanged(install_http, monkeypatch,
                                                                   data_root):  # noqa: F811
    """With the leave, the prepared request without its catalogue goes when the wait's re-read fails: no answer of now
    says otherwise, and holding it would cost a send."""
    server = install_http(_Ollama(["completion"]))
    _compatible_target(monkeypatch, OLLAMA)
    _send(tools_optional=True)
    _queued(monkeypatch, lambda: setattr(server, "show_status", 503))
    _send(tools_optional=True)
    assert len(server.posts) == 2 and "tools" not in server.posts[-1]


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
    positional = [given.get(name, parameter.default) for name, parameter in inspect.signature(method).parameters.items()
                  if name != "tools_optional"]  # the entry as it stood on the development branch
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
