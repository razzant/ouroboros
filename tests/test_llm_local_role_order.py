"""The turn order a strict chat template accepts, on the person's own model (``local_role_order``).

Strict templates (Mistral Small 3.2 at bartowski, the 2512 GGUFs of Ministral 3, Devstral 2 and Small 4, Mistral
Nemo) raise "conversation roles must alternate" when Main sends its task and the host clock line as two user turns,
or a user turn right after tool results: llama.cpp, vLLM, Ollama on a GGUF's Jinja template and llama-cpp-python
refuse such a request before generation, so Main on such a model failed on its first turn. Each local lane's server
here applies a real or a short synthetic strict template and refuses as such a server does: exactly one refusal per
route, then every send of two turns (facts, clock lines, the notice, the person's words mid-task with an image) is
taken, and every rendering holds the system text, the tool catalogue, every tool result and every user line, the
person's words inside ``[INST]``. Accepting templates are sent the ordinary copy and no second request.
"""
from __future__ import annotations

import copy
import json
import pathlib
import random
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import local_model, local_role_order, send_clock as sc, usage_accounting as ua
from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, OWNER_WORDS_KIND, bound_host_row
from ouroboros.context_view_facts import CONTEXT_FACTS_NAME
from ouroboros.llm import LLMClient
from ouroboros.llm_messages import (
    ALTERNATING_TURNS_KEY, TURN_BRIDGE, TURN_SEPARATOR, alternating_turns, own_lane_image_marker,
    split_local_system_prefix,
)
from ouroboros.local_model_server import input_fingerprint
from tests._ollama import LlamaCppHTTP, OllamaHTTP, TOOLS, _chat_completion, _compatible_target, completed
from tests._ollama import install_http as install_http  # noqa: F401 - fixture
from tests.test_llm_local_stable_prefix import SAID, STRICT, TEMPLATE, _turns
from tests.test_nano_local_exact import _nano
from tests.test_physical_candidate_capture import _Response, _scope, data_root as _data_root

data_root = _data_root
POLICY = sc.SendClockPolicy("Europe/Moscow")
CALLS = [{"id": "a1b2c3d4e", "type": "function", "function": {"name": "get_value", "arguments": '{"name": "x"}'}},
         {"id": "b2c3d4e5f", "type": "function", "function": {"name": "get_value", "arguments": '{"name": "y"}'}}]
WORDS = "[Message from my human]: Сравни с этой картинкой."
IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,QQ=="}}
V1, OLLAMA = "http://127.0.0.1:18080/v1", "http://127.0.0.1:11434/v1"

# Strict templates written here: no vendored copy (Gemma 3's licence), only the classes they stand for. Both count user
# turns and answers without calls, skipping tool results and turns of calls, as the Mistral family's do.
_TEXT = """{%- macro text(content) -%}{%- if content is string -%}{{ content }}{%- else -%}{%- for part in content -%}
{%- if part.type == 'text' -%}{{ part.text }}{%- else -%}[IMG]{%- endif -%}{%- endfor -%}{%- endif -%}{%- endmacro -%}
{%- set turns = messages[1:] if messages[0].role == 'system' else messages -%}
{%- set ns = namespace(index=0) -%}
{%- for m in turns if m.role == 'user' or (m.role == 'assistant' and not m.tool_calls) -%}
{%- if (m.role == 'user') != (ns.index % 2 == 0) -%}{{ raise_exception('conversation roles must alternate') }}{%- endif -%}
{%- set ns.index = ns.index + 1 -%}
{%- endfor -%}
"""
_TURNS = """{%- if m.role == 'assistant' -%}{{ text(m.content or '') }}{%- for call in m.tool_calls or [] -%}
[TOOL_CALLS]{{ call.function.name }}[ARGS]{{ call.function.arguments|tojson }}{%- endfor -%}{{ eos_token }}
{%- elif m.role == 'tool' -%}[TOOL_RESULTS]{{ m.content }}[/TOOL_RESULTS]
{%- elif m.role != 'user' -%}{{ raise_exception('unknown role') }}{%- endif -%}"""
# Ministral 3's class: the catalogue after the system prompt, so a round can extend the last request byte for byte.
ALTERNATE = _TEXT + """{{- bos_token -}}[SYSTEM_PROMPT]{{ text(messages[0].content) }}[/SYSTEM_PROMPT]
{%- if tools -%}[AVAILABLE_TOOLS]{{ tools|tojson }}[/AVAILABLE_TOOLS]{%- endif -%}
{%- for m in turns -%}{%- if m.role == 'user' -%}[INST]{{ text(m.content) }}[/INST]{%- endif -%}""" + _TURNS + """
{%- endfor -%}"""
# Mistral Nemo's class: the system prompt and the catalogue only inside a final user turn.
NEMO = _TEXT + """{{- bos_token -}}{%- for m in turns -%}{%- if m.role == 'user' and loop.last -%}
{%- if tools -%}[AVAILABLE_TOOLS]{{ tools|tojson }}[/AVAILABLE_TOOLS]{%- endif -%}
[INST]{{ text(messages[0].content) }}{{ "\\n\\n" }}{{ text(m.content) }}[/INST]
{%- elif m.role == 'user' -%}[INST]{{ text(m.content) }}[/INST]{%- endif -%}""" + _TURNS + """
{%- endfor -%}"""


@pytest.fixture(autouse=True)
def _offline_and_unlearned(monkeypatch):
    """No network for pricing, and no verdict from another test: each route learns here."""
    monkeypatch.setattr(LLMClient, "_SUPPORTED_PARAMS_FETCHED", True, raising=False)
    monkeypatch.setattr("ouroboros.pricing._fetch_live_rows", lambda *_a, **_kw: {})
    local_role_order._verdicts.clear()
    yield
    local_role_order._verdicts.clear()


def _renderer(source):
    """``(TemplateError, render)``: ``render(messages, tools)`` as llama.cpp prepares them for a GGUF template (a
    call's JSON arguments as an object, a list of parts as it is), a native Ollama row's images after its text."""
    jinja2 = pytest.importorskip("jinja2")  # a dev dependency; the app's own commit gate may lack it
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    environment.globals.update(raise_exception=raise_exception, strftime_now=lambda _form: "2026-12-02")
    template = environment.from_string(source if isinstance(source, str) else source.read_text(encoding="utf-8"))

    def prepared(row):
        if row.get("images"):
            row = {**row, "content": [*([{"type": "text", "text": row["content"]}] if row["content"] else []),
                                      *({"type": "image_url", "image_url": {"url": image}} for image in row["images"])]}
        if row.get("tool_calls"):
            row = {**row, "tool_calls": [{**call, "function": {**call["function"], "arguments": json.loads(
                call["function"]["arguments"])}} if isinstance(call["function"].get("arguments"), str) else call
                for call in row["tool_calls"]]}
        return row

    def render(messages, tools):
        return template.render(messages=[prepared(row) for row in messages], tools=tools,
                               add_generation_prompt=True, bos_token="<s>", eos_token="</s>")

    return jinja2.exceptions.TemplateError, render


class _V1:
    """A llama.cpp-like /v1 server that applies a chat template to each request, refusing as llama.cpp does."""

    def __init__(self, source, status):
        self.error, self.render = _renderer(source)
        self.status, self.answers, self.llama = status, [], LlamaCppHTTP()

    def __call__(self, request):
        if request.method != "POST" or request.url.path != "/v1/chat/completions":
            return self.llama(request)
        body = json.loads(request.content)
        try:
            shown = self.render(body["messages"], body.get("tools"))
        except self.error as error:
            self.answers.append((body, str(error), self.status))
            return httpx.Response(self.status, json={"error": {"code": self.status, "message": str(error),
                                                               "type": "server_error"}})
        self.answers.append((body, shown, 200))
        return _chat_completion("from llama.cpp")


def _native(source, status):
    """Native Ollama serving a GGUF's Jinja template: ``(server, answers)``."""
    error, render = _renderer(source)
    answers = []

    def reply(body):
        try:
            shown = render(body["messages"], body.get("tools"))
        except error as refusal:
            answers.append((body, str(refusal), status))
            return httpx.Response(status, json={"error": str(refusal)})
        answers.append((body, shown, 200))
        return completed()

    return OllamaHTTP(reply=reply, template_source="gguf_chat_template"), answers


def _built_in(data_root, monkeypatch, source):
    """The built-in model whose formatter applies the template: its exact count (``/extras/measure_chat``) fails in
    the formatter as llama-cpp-python's does, and so would its send. ``(client, answers, counts)``."""
    error, render = _renderer(source)
    answers, counts = [], []
    monkeypatch.setenv("LOCAL_MODEL_PORT", "1")
    evidence = lambda **_kw: {"context_window": 65_536, "confirmed": True, "process_id": 123,  # noqa: E731
                              "source": "published_server_arguments", "port": 1}

    def measure(payload, **_kw):
        try:
            shown = render(payload["messages"], payload.get("tools"))
        except error as refusal:
            counts.append(None)
            return {"supported": False, "input_is_exact": False, "input_tokens": None,
                    "reason": f"formatter_measurement_failed:{type(refusal).__name__}"}
        counts.append(len(shown) // 4)
        return {"supported": True, "input_is_exact": True, "input_tokens": len(shown) // 4, "context_window": 65_536,
                "process_id": 123, "native_input_sha256": input_fingerprint(payload), "output_limit_enforced": True,
                "reasoning_included_in_limit": True}

    def create(**candidate):
        shown = render(candidate["messages"], candidate.get("tools"))  # a refused copy raises, as the server would
        answers.append((copy.deepcopy(candidate), shown, 200))
        return _Response(text="local")

    monkeypatch.setattr(local_model, "get_manager", lambda: SimpleNamespace(
        serving_context_evidence=evidence, measure_prepared_input=measure))
    client = LLMClient(api_key="unused")
    monkeypatch.setattr(client, "_get_local_client", lambda: SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=create))))
    return client, answers, counts


def _steps(turn):
    """A turn's requests after its first: each the model's call with its result, then what reached the transcript
    before the next request (the round's facts; the person's words with an image after the second call)."""
    facts = [bound_host_row(CONTEXT_FACTS_NAME, f"[Host fact; not owner words]\nTurn {turn}, round {n}: {n} read.")
             for n in (1, 2)]
    words = {"role": "user", HOST_CONTEXT_KIND_KEY: OWNER_WORDS_KIND, "content": [{"type": "text", "text": WORDS}, IMAGE]}
    return [([{"role": "assistant", "content": "", "tool_calls": [CALLS[0]]},
              {"role": "tool", "tool_call_id": CALLS[0]["id"], "name": "get_value", "content": "42"}], [facts[0]]),
            ([{"role": "assistant", "content": "", "tool_calls": [CALLS[1]]},
              {"role": "tool", "tool_call_id": CALLS[1]["id"], "name": "get_value", "content": "43"}], [words, facts[1]])]


def _two_turns(send, starts):
    """Main's two turns, each a first request and two tool rounds (the person's words with an image arriving after the
    second call), sent through ``send(rows)`` under Main's clock: its consumed line becomes the typed canonical row
    as Main keeps it, and the transcript is sealed as the loop seals it, before fresh facts (the newest tool result
    carries the cache mark). Per send: ``(turn, the request's canonical rows, the line it carried, usage)``."""
    from ouroboros.context_fit import seal_task_transcript

    sends = []
    for turn, start in enumerate(starts):
        canonical = copy.deepcopy(start)
        seal_task_transcript(canonical)
        for answered, later in (*_steps(turn), (None, None)):
            rows = copy.deepcopy(canonical)
            with sc.main_send_scope(POLICY, canonical) as clock:
                usage = send(rows)
            assert canonical[-1] == bound_host_row(sc.CLOCK_ROW_NAME, clock.notes[-1])  # the answered line, typed
            sends.append((turn, rows, clock.notes[-1], usage))
            if answered is not None:
                canonical.extend(answered)
                seal_task_transcript(canonical)
                canonical.extend(later)
    return sends


def _lanes(monkeypatch, install_http, data_root, source, status, starts):  # noqa: F811
    """Every local lane's two turns against a server applying ``source``: ``{lane: (sends, answers[, counts])}``,
    ``answers`` each request the server saw with its status, ``counts`` the built-in model's exact counts."""
    client, out = LLMClient(), {}
    for lane, base_url in (("llama.cpp /v1", V1), ("Ollama /api/chat", OLLAMA)):
        if lane == "llama.cpp /v1":
            server = _V1(source, status)
            answers = server.answers
        else:
            server, answers = _native(source, status)
        install_http(server)
        _compatible_target(monkeypatch, base_url)
        out[lane] = (_two_turns(lambda rows: client.chat(rows, "openai-compatible::mock-model", tools=TOOLS,
                                                         reasoning_effort="high", max_tokens=64, no_proxy=True)[1],
                                starts), answers)
    built_in, answers, counts = _built_in(data_root, monkeypatch, source)

    def local(rows):
        with ua.usage_scope(_scope(data_root)), ua.bind_physical_attempt_context(_nano(65_536)):
            return built_in._chat_local(rows, TOOLS, max_tokens=4096, tool_choice="auto")[1]

    out["built-in"] = (_two_turns(local, starts), answers, counts)
    return out


def _shown_lines(rows, note):
    """Every user line a request carries: the task's words, each later user row's text, every clock line."""
    lines = [note]
    for row in rows[2:]:
        if row.get("role") == "user":
            content = row["content"]
            lines.extend([content] if isinstance(content, str) else [part["text"] for part in content
                                                                     if part.get("type") == "text"])
    return lines


def _inside_inst(shown, text):
    head = shown[:shown.index(text)]
    return head.rfind("[INST]") > max(head.rfind("[/INST]"), head.rfind("[TOOL_RESULTS]"))


@pytest.mark.parametrize("source,status", [(STRICT, 400), (ALTERNATE, 500), (NEMO, 400)],
                         ids=["Mistral Small 3.2", "alternate or raise", "system in the last user turn"])
def test_a_strict_template_takes_two_turns_on_every_local_lane_after_one_refusal(
        tmp_path, monkeypatch, install_http, data_root, source, status):  # noqa: F811
    """One refusal per route (two where the template refuses with 500: a 5xx alone is no verdict until met again),
    then every send is taken: the /v1 and native servers refuse the first request (its task and clock line two user
    turns) before generation and take the same call's alternating copy, a verdict the route's later sends and the
    second turn use at once; the built-in model's formatter refuses the first count and counts the
    alternating copy, which is sent. Every rendering holds the system text, the catalogue, every tool result and every
    user line, the person's words inside ``[INST]`` with their image after them, never inside a tool result; a
    template that prints the system prompt only inside a final user turn prints it in every send. (The real Nemo
    2407 template prints ``content`` as a string: llama.cpp flattens a list of text parts into it joined by "\n", so
    a joined turn's separator part gains a line feed on each side there; the synthetic one renders the parts.)"""
    starts = _turns(tmp_path, monkeypatch)
    kept = [[block["text"] for block in split_local_system_prefix(start)[0][0]["content"]] for start in starts]
    for lane, (sends, answers, *counts) in _lanes(monkeypatch, install_http, data_root, source, status, starts).items():
        if lane == "built-in":
            assert counts[0][0] is None and None not in counts[0][1:] and len(counts[0]) == len(sends) + 1, lane
            assert [answer[2] for answer in answers] == [200] * len(sends), lane
        else:
            expected = [status] + [200] * len(sends)
            if status >= 500:  # met again, a 5xx makes the verdict: the second send is refused once more
                expected.insert(2, status)
            assert [answer[2] for answer in answers] == expected, lane
        taken = [answer for answer in answers if answer[2] == 200]
        for (turn, rows, note, usage), (body, shown, _status) in zip(sends, taken, strict=True):
            assert isinstance(usage["wire_layout"][ALTERNATING_TURNS_KEY], dict), lane
            assert all(text in shown for text in kept[turn]) and SAID[turn] in shown, lane
            assert '"name": "get_value"' in shown.partition("[AVAILABLE_TOOLS]")[2], lane
            assert all(line in shown for line in _shown_lines(rows, note)), lane
            results = [row["content"] for row in rows if row.get("role") == "tool"]
            assert all(f"{result}[/TOOL_RESULTS]" in shown for result in results), lane
            if WORDS in shown:
                assert _inside_inst(shown, WORDS) and shown.count(WORDS) == 1, lane
                marker = own_lane_image_marker("local llama.cpp") if lane == "built-in" else "[IMG]"
                assert shown.partition(WORDS)[2].lstrip("\n").startswith(marker), lane
            if source is NEMO:
                assert shown.rpartition("[INST]")[2].startswith(body["messages"][0]["content"]), lane
        assert [WORDS in shown for _body, shown, _status in taken] == [False, False, True] * 2, lane


@pytest.mark.parametrize("source,catalogue", [(ALTERNATE, False), (STRICT, True)],
                         ids=["catalogue after the system prompt", "catalogue at the last user turn"])
def test_a_round_on_the_alternating_copy_extends_the_last_request(tmp_path, monkeypatch, install_http, data_root,
                                                                  source, catalogue):  # noqa: F811
    """Where the template keeps the catalogue after the system prompt, each round's rendering starts with the last
    request's, byte for byte: the clock line answered stays where it was sent, and the new round follows a bridge.
    Mistral Small 3.2 prints its catalogue before the last user turn, so it moves each round (as its library copies in
    Ollama already make it): without it the rest extends. The system prompt inside a final user turn (Nemo) moves too."""
    def without_catalogue(text):
        head, found, rest = text.partition("[AVAILABLE_TOOLS]")
        return head + rest.partition("[/AVAILABLE_TOOLS]")[2] if found and catalogue else text

    starts = _turns(tmp_path, monkeypatch)
    for lane, (sends, answers, *_counts) in _lanes(monkeypatch, install_http, data_root, source, 400, starts).items():
        taken = [without_catalogue(shown) for _body, shown, status in answers if status == 200]
        for turn in (0, 1):
            first, second, third = taken[3 * turn:3 * turn + 3]
            assert second.startswith(first) and third.startswith(second), lane
            assert second[len(first):].startswith("[TOOL_CALLS]get_value"), lane


def test_the_qwen35_template_is_sent_the_ordinary_copy_once_on_every_local_lane(tmp_path, monkeypatch, install_http,
                                                                               data_root):  # noqa: F811
    """An accepting template takes the ordinary copy: no refusal, no second request, no alternating fact, and each
    request ends with its clock line as a user turn of its own after the task's, as before this change."""
    starts = _turns(tmp_path, monkeypatch)
    for lane, (sends, answers, *counts) in _lanes(monkeypatch, install_http, data_root, TEMPLATE, 400, starts).items():
        assert [answer[2] for answer in answers] == [200] * len(sends), lane
        assert not local_role_order._verdicts and (lane != "built-in" or None not in counts[0]), lane
        for (_turn, _rows, note, usage), (body, _shown, _status) in zip(sends, answers, strict=True):
            assert ALTERNATING_TURNS_KEY not in (usage.get("wire_layout") or {}), lane
            assert body["messages"][-1] == {"role": "user", "content": note}, lane
            assert TURN_BRIDGE not in body["messages"], lane


def _strict_v1(install_http, monkeypatch, refusal, base_url=V1):  # noqa: F811
    """A /v1 server answering every chat request with ``refusal(n)`` (``(status, body)`` or None to take it)."""
    posts = []

    def server(request):
        if request.method == "POST" and request.url.path.endswith("/chat/completions"):
            posts.append(json.loads(request.content))
            answer = refusal(len(posts))
            return httpx.Response(answer[0], json=answer[1]) if answer else _chat_completion("ok")
        return LlamaCppHTTP()(request)

    install_http(server)
    _compatible_target(monkeypatch, base_url)
    return posts


def _first_request(tmp_path, monkeypatch):
    return _turns(tmp_path, monkeypatch)[0]


def _main_send(rows, **options):
    with sc.main_send_scope(POLICY, []):
        return LLMClient().chat(copy.deepcopy(rows), "openai-compatible::mock-model", tools=TOOLS,
                                reasoning_effort="high", max_tokens=64, no_proxy=True, **options)


ROLES = {"error": {"code": 400, "message": "After the optional system message, conversation roles must alternate "
                                          "user/assistant/user/assistant/...", "type": "invalid_request_error"}}
SIZE = {"error": {"code": 400, "message": "request (90000 tokens) exceeds the available context size (8192 tokens), "
                                         "try increasing it", "type": "exceed_context_size_error",
                  "n_prompt_tokens": 90000, "n_ctx": 8192}}
REPLY = json.loads((pathlib.Path(__file__).parent / "fixtures" / "size_refusals" / "bodies" /  # vLLM: a reply too large
                    "vllm-0.11.2-max_tokens-alone.body.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", ["size", "reply over the window", "401", "public address", "no such shape",
                                  "every copy refused", "the alternating copy past the window"])
def test_only_a_refusal_before_generation_of_the_refused_shape_earns_one_more_send(
        tmp_path, monkeypatch, install_http, data_root, case):  # noqa: F811
    """A size refusal (the request's, or its reply's alone), an auth refusal and a public gateway's refusal send
    nothing more, nor a request that holds no turn order a strict template refuses (no clock: one user turn). When
    the alternating copy is refused too, the first refusal goes out and the route learns nothing; when that copy is
    past the window, its size refusal goes out, the one a smaller request answers."""
    import openai

    from ouroboros.llm_attempt import is_size_refusal

    rows = _first_request(tmp_path, monkeypatch)
    answer = {"size": (400, SIZE), "reply over the window": (400, REPLY), "public address": (400, ROLES),
              "401": (401, {"error": {"code": 401, "message": "unauthorized"}}), "no such shape": (400, ROLES)}.get(case)
    refusals = {"every copy refused": lambda n: (400 + 100 * (n > 1), {"error": {"code": 400 + 100 * (n > 1),
                                                                               "message": f"refusal {n}"}}),
                "the alternating copy past the window": lambda n: (400, ROLES if n == 1 else SIZE)}
    posts = _strict_v1(install_http, monkeypatch, (lambda n: answer) if answer else refusals[case],
                       base_url="https://compat.invalid/v1" if case == "public address" else V1)
    with pytest.raises(openai.APIStatusError) as refused:
        if case == "no such shape":
            with sc.MainSendClock(None).bound():
                LLMClient().chat(copy.deepcopy(rows), "openai-compatible::mock-model", tools=TOOLS,
                                 reasoning_effort="high", max_tokens=64, no_proxy=True)
        else:
            _main_send(rows)
    assert len(posts) == (1 if answer else 2)
    assert refused.value.status_code == (401 if case == "401" else 400) and not local_role_order._verdicts
    assert is_size_refusal(refused.value) is (case in {"size", "the alternating copy past the window"})
    assert (refused.value.body == REPLY) is (case == "reply over the window")
    if case == "every copy refused":
        assert "refusal 1" in str(refused.value) and "refusal 2" in str(refused.value.__cause__)
        assert [post["messages"][-1]["role"] for post in posts] == ["user", "user"]
        assert len([row for row in posts[0]["messages"] if row["role"] == "user"]) == 2
        assert len([row for row in posts[1]["messages"] if row["role"] == "user"]) == 1


def test_a_one_send_rail_still_reaches_the_alternating_copy_and_never_a_third(tmp_path, monkeypatch, install_http,
                                                                              data_root):  # noqa: F811
    """A caller bound to one send (a verdict extraction, a name) gets the alternating copy as the host's own repair
    (``grant_host_repair_send``), once per bound: a second refusal sends nothing more and goes out as itself."""
    import openai

    rows = _first_request(tmp_path, monkeypatch)
    posts = _strict_v1(install_http, monkeypatch, lambda n: (400, ROLES) if n == 1 else None)
    with ua.physical_attempt_limit(1):
        message, usage = _main_send(rows)
    assert message["content"] == "ok" and len(posts) == 2 and isinstance(usage["wire_layout"][ALTERNATING_TURNS_KEY], dict)
    local_role_order._verdicts.clear()
    posts = _strict_v1(install_http, monkeypatch, lambda n: (400, ROLES))
    with ua.physical_attempt_limit(1), pytest.raises(openai.BadRequestError):
        _main_send(rows)
    assert len(posts) == 2



@pytest.mark.parametrize("case", ["both copies refused", "no such shape"])
def test_the_built_in_model_sends_the_alternating_copy_only_on_its_own_count(tmp_path, monkeypatch, data_root, case):  # noqa: F811
    """The built-in model decides by its exact counts before sending: when its formatter refuses the alternating copy
    too, or the refused copy has no turn order the alternating copy changes (no clock line), the ordinary copy is
    sent as before, its own refusal goes out, and the route learns nothing."""
    rows = _first_request(tmp_path, monkeypatch)
    client, answers, counts = _built_in(data_root, monkeypatch, """{{ raise_exception('refused') }}""")
    with ua.usage_scope(_scope(data_root)), ua.bind_physical_attempt_context(_nano(65_536)), (
            sc.main_send_scope(POLICY, []) if case == "both copies refused" else sc.MainSendClock(None).bound()):
        with pytest.raises(Exception, match="refused"):
            client._chat_local(copy.deepcopy(rows), TOOLS, max_tokens=4096, tool_choice="auto")
    assert counts == ([None, None] if case == "both copies refused" else [None]) and not answers
    assert not local_role_order._verdicts

class _Refused(Exception):
    def __init__(self, status):
        super().__init__(f"HTTP {status}")
        self.status_code = status


def test_the_repair_send_is_claimed_once_per_bound():
    """The host's repair widens a bound once: a bound whose repair send is spent has none for a second refusal."""
    target = {"provider": "openai-compatible", "base_url": V1, "resolved_model": "m"}
    sent = {"messages": [{"role": "user", "content": "task"}, {"role": "user", "content": "clock"}]}
    refusal = _Refused(400)
    with ua.physical_attempt_limit(1):
        ua._claim_physical_dispatch("caller")
        assert local_role_order.role_order_refused(target, sent, refusal)
        ua._claim_physical_dispatch("repair")
        assert not local_role_order.role_order_refused(target, sent, refusal)
    assert local_role_order.role_order_refused(target, sent, refusal)  # unbounded: no rail to keep


def test_a_refusal_before_generation_is_read_from_its_status_and_stream_facts_never_its_words():
    """Statuses that name another cause (auth, payment, a timeout, a rate limit, a gateway) and a size refusal are no
    template's; a stream's own error frame is one only before any output, an ended stream never."""
    from ouroboros.llm_stream import IncompleteProviderStream, ProviderStreamError

    def stream_error(received, code=None):
        error = ProviderStreamError({"error": {"message": "anything", **({"code": code} if code else {})}})
        error.stream_receipt = {"model_output_received": received}
        return error

    import openai

    def answered(status, body):
        request = httpx.Request("POST", V1 + "/chat/completions")
        response = httpx.Response(status, json=body, request=request)
        return openai.APIStatusError(json.dumps(body), response=response, body=body)

    refused = local_role_order.refused_before_generation
    for status in (400, 422, 500):
        assert refused(_Refused(status)) and refused(answered(status, ROLES)), status
    for status in (401, 402, 403, 404, 408, 409, 413, 425, 429, 502, 503, 504, 200):
        assert not refused(_Refused(status)) and not refused(answered(status, ROLES)), status
    assert not refused(answered(400, SIZE)) and not refused(answered(400, REPLY)) and not refused(RuntimeError("x"))
    assert refused(stream_error(False)) and refused(stream_error(False, 500))
    assert not refused(stream_error(True)) and not refused(stream_error(False, 429))
    ended = IncompleteProviderStream("eof")
    ended.stream_receipt = {"model_output_received": False}
    assert not refused(ended)


def test_a_verdict_is_kept_for_its_route_a_bounded_time():
    """Keyed by provider, address, model and serving instance: a reader that names fewer parts (the estimator) reads
    the route by those; another instance's verdict goes, and none outlives its lifetime."""
    import time

    built_in = {"provider": "local", "local_dispatch_base_url": "http://127.0.0.1:1/v1", "resolved_model": "local-model",
                "window_instance_id": "123"}
    local_role_order.remember_alternating(built_in)
    assert local_role_order.alternating_route(built_in)
    assert local_role_order.alternating_route({"provider": "local", "base_url": ""})  # the estimator's target
    assert not local_role_order.alternating_route({**built_in, "window_instance_id": "456"})
    assert not local_role_order.alternating_route({**built_in, "resolved_model": "another"})
    assert not local_role_order.alternating_route({"provider": "openai-compatible", "base_url": V1})
    local_role_order.remember_alternating({**built_in, "window_instance_id": "456"})
    key = ("local", "http://127.0.0.1:1/v1", "local-model", "456")
    assert list(local_role_order._verdicts) == [key]
    assert time.monotonic() + local_role_order._VERDICT_TTL_SEC - 5 < local_role_order._verdicts[key]
    local_role_order._verdicts[key] = time.monotonic() - 1  # its lifetime over
    assert not local_role_order.alternating_route({**built_in, "window_instance_id": "456"})


def _random_history(rng):
    """A request as Main makes one: its task, then rounds of a call turn with one or two results, the host's receipts
    after the batch, and what reached the transcript before the next request (facts, the person's words, an image,
    always the answered clock line): strings, parts, calls and receipts in every order Main writes them."""
    rows = [{"role": "system", "content": "S"}, {"role": "user", "content": "task"}]
    for index in range(rng.randint(0, 6)):
        calls = [{"id": f"c{index}{n:07d}", "type": "function", "function": {"name": "f", "arguments": "{}"}}
                 for n in range(rng.randint(1, 2))]
        rows += [{"role": "assistant", "content": "", "tool_calls": calls},
                 *({"role": "tool", "tool_call_id": call["id"], "content": f"result {call['id']}"} for call in calls)]
        rows += [{"role": "assistant", "content": f"receipt {index}.{n}"} for n in range(rng.choice([0, 0, 1, 2]))]
        rows += [rng.choice([{"role": "user", "content": f"facts {index}.{n}"},
                             {"role": "user", "content": [{"type": "text", "text": f"look {index}.{n}"}, dict(IMAGE)]}])
                 for n in range(rng.randint(0, 2))]
        rows.append({"role": "user", "content": f"clock {index}"})
    return rows


def _alternates(rows):
    """A strict template's own check (Mistral Small 3.2's, in Python): after the system message, user turns and
    answers without calls alternate from a user turn; tool results and turns of calls are skipped."""
    turns = [row["role"] for row in rows[1:] if row["role"] == "user" or row["role"] == "assistant"
             and not row.get("tool_calls")]
    return all(turn == ("user", "assistant")[index % 2] for index, turn in enumerate(turns))


def _texts(rows):
    return [part for row in rows for part in ([row["content"]] if isinstance(row["content"], str) else
                                              [p.get("text", "[IMG]") for p in row["content"]])]


def test_the_projection_keeps_every_text_once_and_alternates_for_three_hundred_transcripts():
    """Over 300 seeded requests the copy: passes a strict template's check (the original fails it whenever the copy
    differs); keeps each text once, in order, joined only by the separator or after a one-space bridge; keeps calls
    and results untouched; is a fixed point; never changes its input; and the copy of an answered request is the
    start of the next one's."""
    rng = random.Random(4691)
    for _ in range(300):
        rows = _random_history(rng)
        before = copy.deepcopy(rows)
        sent, fact = alternating_turns(rows)
        assert rows == before and alternating_turns(sent)[0] is sent
        assert _alternates(sent) and (sent is rows or not _alternates(rows))
        joined = "".join(_texts(sent)).replace(TURN_SEPARATOR, "").replace(" ", "")
        assert joined == "".join(_texts(rows)).replace(" ", "")
        assert [row for row in sent if row["role"] == "tool" or row.get("tool_calls")] == [
            row for row in rows if row["role"] == "tool" or row.get("tool_calls")]
        assert [sent[index] for index in fact["bridges"]] == [TURN_BRIDGE] * len(fact["bridges"])
        answered = [*rows, {"role": "assistant", "content": "", "tool_calls": [CALLS[0]]},
                    {"role": "tool", "tool_call_id": CALLS[0]["id"], "content": "r"}, {"role": "user", "content": "u"}]
        assert alternating_turns(answered)[0][:len(sent)] == sent


# --- The first review wave on #4770 (r2): physical sends, the repair contract, the copy and its readers ---------------

def _send(rows, *, asynchronous=False, stream=False, max_tokens=64):
    """Main's send of ``rows`` under its clock, through ``chat`` or ``chat_async``."""
    import asyncio

    client, args = LLMClient(), (copy.deepcopy(rows), "openai-compatible::mock-model")
    options = dict(tools=TOOLS, reasoning_effort="high", max_tokens=max_tokens, no_proxy=True, stream=stream)
    with sc.main_send_scope(POLICY, []):
        return asyncio.run(client.chat_async(*args, **options)) if asynchronous else client.chat(*args, **options)


def _v1_replies(install_http, monkeypatch, reply):  # noqa: F811
    """A /v1 server answering each chat request with ``reply(n)`` (an ``httpx.Response``, or None to take it)."""
    posts = []

    def server(request):
        if request.method == "POST" and request.url.path.endswith("/chat/completions"):
            posts.append(json.loads(request.content))
            return reply(len(posts)) or _chat_completion("ok")
        return LlamaCppHTTP()(request)

    install_http(server)
    _compatible_target(monkeypatch, V1)
    return posts


def _sse(*frames):
    return httpx.Response(200, content="".join(f"data: {json.dumps(frame)}\n\n" for frame in frames).encode(),
                          headers={"Content-Type": "text/event-stream"})


def _status_of(error):
    return getattr(error, "status_code", None) or getattr(getattr(error, "response", None), "status_code", None)


def _users(body):
    return sum(row["role"] == "user" for row in body["messages"])


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("scope", ["letter", "timeout repeat"])
@pytest.mark.parametrize("lane", ["/v1", "native Ollama"])
def test_a_one_send_scope_sends_once_and_its_refusal_is_the_servers(tmp_path, monkeypatch, install_http, data_root,
                                                                    lane, scope, asynchronous):  # noqa: F811
    """A strict one-send scope (a late result's letter, a timeout repeat, a restored round's Resume:
    ``transport_custody.single_physical_send``) gets no second send on either lane that repairs after a refusal: a
    strict route without a live verdict fails with its server's own refusal, as before this change, never with the
    scope's accounting refusal; the route learns nothing (disclosed, not built: a later fix may renew the verdict)."""
    from ouroboros.transport_custody import single_physical_send

    rows = _first_request(tmp_path, monkeypatch)
    if lane == "/v1":
        posts = _strict_v1(install_http, monkeypatch, lambda n: (400, ROLES))
    else:
        server, posts = _native(STRICT, 400)
        install_http(server)
        _compatible_target(monkeypatch, OLLAMA)
    claims = []

    def claim(reservation):
        claims.append(reservation)
        if scope == "timeout repeat" and len(claims) > 1:
            raise ua.PhysicalAttemptPreconditionFailed("timeout repeat already dispatched")

    with single_physical_send(claim), pytest.raises(Exception) as refused:
        _send(rows, asynchronous=asynchronous)
    assert len(posts) == 1 and len(claims) == 1 and not local_role_order._verdicts
    assert not isinstance(refused.value, ua.UsageAccountingError) and _status_of(refused.value) == 400


def test_the_built_in_model_in_a_one_send_scope_sends_once_the_copy_its_counts_admit(tmp_path, monkeypatch, data_root):  # noqa: F811
    """The built-in model chooses before it sends, by its exact counts, so a one-send scope changes nothing there: one
    send, of the copy its formatter counts (the alternating one on a strict template)."""
    from ouroboros.transport_custody import single_physical_send

    rows = _first_request(tmp_path, monkeypatch)
    client, answers, counts = _built_in(data_root, monkeypatch, STRICT)
    with single_physical_send(lambda _reservation: None), ua.usage_scope(_scope(data_root)), \
            ua.bind_physical_attempt_context(_nano(65_536)), sc.main_send_scope(POLICY, []):
        _message, usage = client._chat_local(copy.deepcopy(rows), TOOLS, max_tokens=4096, tool_choice="auto")
    assert len(answers) == 1 and counts[0] is None and counts[1] is not None
    assert isinstance(usage["wire_layout"][ALTERNATING_TURNS_KEY], dict)


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("second", ["refusal", "size"])
def test_an_error_body_on_the_alternating_send_is_a_second_refusal(tmp_path, monkeypatch, install_http, data_root,
                                                                   second, asynchronous):  # noqa: F811
    """An HTTP 200 whose body is an error, answering the alternating copy, is that copy's refusal: no verdict, no
    alternating fact, and the first refusal goes out as it would have; a body that states a size goes out itself (a
    smaller request answers it). The route's next call is sent the ordinary copy."""
    import openai

    from ouroboros.llm_attempt import is_size_refusal

    rows = _first_request(tmp_path, monkeypatch)
    body = {"refusal": {"error": {"code": 400, "message": "still refused", "type": "invalid_request_error"}},
            "size": SIZE}[second]
    posts = _v1_replies(install_http, monkeypatch, lambda n: httpx.Response(400, json=ROLES) if n == 1 else
                        httpx.Response(200, json=body) if n == 2 else None)
    with pytest.raises(Exception) as refused:
        _send(rows, asynchronous=asynchronous)
    assert len(posts) == 2 and not local_role_order._verdicts
    if second == "size":
        assert is_size_refusal(refused.value, any_status=True)
    else:
        assert isinstance(refused.value, openai.BadRequestError) and "roles must alternate" in str(refused.value)
    _send(rows, asynchronous=asynchronous)
    assert len(posts) == 3 and _users(posts[2]) == _users(posts[0])


@pytest.mark.parametrize("case", ["a 500 whose usage counts output", "a usage frame with output before the error frame",
                                  "a call in a 500 body", "the reply budget named by error.param",
                                  "a typed rate limit in a 200 stream", "405", "407", "415", "501"])
def test_a_refusal_that_shows_generation_or_names_another_cause_earns_no_second_send(
        tmp_path, monkeypatch, install_http, data_root, case):  # noqa: F811
    """No repair when the refused attempt shows generation (its usage counts output, a stream reported usage with
    output before its error frame, its body carries a call) or its structured fields name another cause (the reply
    budget by ``error.param``, a typed rate limit even in an HTTP 200 stream frame), nor for statuses that name no
    template (405, 407, 415, 501). Read from structured fields only, never from the error's words."""
    rows = _first_request(tmp_path, monkeypatch)
    usage = {"prompt_tokens": 31, "completion_tokens": 4, "total_tokens": 35}
    cap = json.loads((pathlib.Path(__file__).parent / "fixtures" / "size_refusals" / "bodies" /
                      "ctl-max-tokens-cap.body.json").read_text(encoding="utf-8"))
    cap["error"]["param"] = "max_tokens"
    call = {"id": "call_1", "type": "function", "function": {"name": "get_value", "arguments": "{}"}}
    reply = {
        "a 500 whose usage counts output": lambda: httpx.Response(500, json={
            "error": {"code": 500, "message": "stub"}, "usage": usage}),
        "a usage frame with output before the error frame": lambda: _sse(
            {"id": "gen1", "object": "chat.completion.chunk", "choices": [], "usage": usage},
            {"error": {"code": 500, "message": "stub"}}),
        "a call in a 500 body": lambda: httpx.Response(500, json={
            "error": {"code": 500, "message": "stub"}, "choices": [{"index": 0, "message": {"tool_calls": [call]}}]}),
        "the reply budget named by error.param": lambda: httpx.Response(400, json=cap),
        "a typed rate limit in a 200 stream": lambda: _sse({"error": {"type": "rate_limit_error", "message": "stub"}}),
    }.get(case) or (lambda: httpx.Response(int(case), json={"error": {"code": int(case), "message": "stub"}}))
    posts = _v1_replies(install_http, monkeypatch, lambda n: reply())
    with pytest.raises(Exception):
        _send(rows, stream="frame" in case or "stream" in case,
              max_tokens=100_000 if "budget" in case else 64)
    assert len(posts) == 1 and not local_role_order._verdicts


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_a_second_send_that_began_its_answer_surfaces_its_own_failure(tmp_path, monkeypatch, install_http, data_root,
                                                                      asynchronous):  # noqa: F811
    """When the alternating copy's send began its answer and was cut off, that attempt's own failure goes out (its
    receipt: output received, an outcome no same-request retry may repeat), never the first refusal; the first stays
    primary only after a second refusal confirmed before generation."""
    from ouroboros.loop_llm_call import classify_llm_exception

    rows = _first_request(tmp_path, monkeypatch)
    chunk = {"id": "gen-a", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": "partial"}}]}
    posts = _v1_replies(install_http, monkeypatch, lambda n: httpx.Response(
        500, json={"error": {"code": 500, "message": "template failed"}}) if n == 1 else _sse(chunk))
    with pytest.raises(Exception) as caught:
        _send(rows, asynchronous=asynchronous, stream=True)
    assert len(posts) == 2 and not local_role_order._verdicts
    assert (getattr(caught.value, "stream_receipt", None) or {}).get("model_output_received") is True
    assert classify_llm_exception(caught.value).retry_same_request is False


@pytest.mark.parametrize("lane", ["/v1", "native Ollama"])
def test_a_5xx_teaches_the_route_only_when_it_meets_it_again(tmp_path, monkeypatch, install_http, data_root, lane):  # noqa: F811
    """A 4xx refusal before generation answered by the alternating copy is a verdict at once; a 5xx or a stream's
    error frame is no proof alone (Ollama and llama.cpp answer 500 for a runner's crash too): its call is sent the
    alternating copy, so the round is not lost, but only the same answer met again within the verdict's term makes
    the verdict. An accepting route after one transient 500 is sent the ordinary copy again on its next call; a
    template that refuses with 500 costs one cheap refusal per verdict term."""
    rows = _first_request(tmp_path, monkeypatch)
    for strict in (False, True):
        local_role_order._verdicts.clear()
        local_role_order._marks.clear()
        if lane == "/v1":
            server = _V1(ALTERNATE, 500) if strict else None
            posts = server.answers if strict else _v1_replies(install_http, monkeypatch, lambda n: httpx.Response(
                500, json={"error": {"code": 500, "message": "runner stopped", "type": "server_error"}}) if n == 1 else None)
            if strict:
                install_http(server)
                _compatible_target(monkeypatch, V1)
        else:
            if strict:
                server, posts = _native(ALTERNATE, 500)
            else:
                posts = []
                server = OllamaHTTP(reply=lambda body: posts.append(body) or (httpx.Response(
                    500, json={"error": "model runner has unexpectedly stopped"}) if len(posts) == 1 else completed()),
                    template_source="gguf_chat_template")
            install_http(server)
            _compatible_target(monkeypatch, OLLAMA)
        sent = []
        for _call in range(3 if strict else 2):
            before = len(posts)
            _send(rows)
            sent.append(len(posts) - before)
        assert sent == ([2, 2, 1] if strict else [2, 1]), (lane, strict, sent)
        assert bool(local_role_order._verdicts) is strict


def test_calls_sharing_one_bound_share_its_one_repair(install_http, monkeypatch, data_root):  # noqa: F811
    """The host's repair widens a caller's bound once, however many coroutines share it: two calls in one
    ``physical_attempt_limit(2)`` against a strict server make three sends between them, not four."""
    import asyncio

    posts = _strict_v1(install_http, monkeypatch, lambda n: (400, ROLES))

    async def call(label):
        with sc.main_send_scope(POLICY, []):
            return await LLMClient().chat_async([{"role": "user", "content": label}], "openai-compatible::mock-model",
                                                tools=TOOLS, max_tokens=64, reasoning_effort="high", no_proxy=True)

    async def both():
        with ua.physical_attempt_limit(2):
            await asyncio.gather(call("first"), call("second"), return_exceptions=True)
            state = ua._PHYSICAL_LIMIT.get()
            return state.maximum, state.used

    assert asyncio.run(both()) == (3, 3) and len(posts) == 3


def test_the_role_order_repair_keeps_a_wire_repair_already_made(tmp_path, monkeypatch, install_http, data_root):  # noqa: F811
    """A server that refuses the schema's cache mark and then the turn order takes the request with both repairs; the
    alternating copy is bound to the wire source with the repair already applied, so the call learns the mark's
    removal and the next call (alternating at once) never sends the refused mark again: four requests in all."""
    from ouroboros import request_wire_contract as wire
    from tests.test_compatible_cache_hints import TOOL_MARKER, _learned

    monkeypatch.setattr(wire, "canonical_wire_evidence_root", lambda: tmp_path)
    seen = []

    def server(request):
        if request.method != "POST" or not request.url.path.endswith("/chat/completions"):
            return LlamaCppHTTP()(request)
        body = json.loads(request.content)
        marked, adjacent = any("cache_control" in tool for tool in body.get("tools") or []), _users(body) > 1
        seen.append((marked, adjacent))
        return (httpx.Response(400, json=TOOL_MARKER if marked else ROLES) if marked or adjacent
                else _chat_completion("ok"))

    install_http(server)
    _compatible_target(monkeypatch, V1)
    learned = []
    for _call in range(2):
        with ua.usage_scope(ua.UsageScope(drive_root=tmp_path / "task", task_id="role-order")):
            _send([{"role": "user", "content": "task"}])
        learned.append(_learned(tmp_path))
    assert learned[0] == ["tools.cache_control"] and len(seen) == 4 and seen[-1] == (False, False)


def test_native_ollama_offers_no_repair_on_a_go_template(monkeypatch, install_http, data_root):  # noqa: F811
    """Ollama states the template it chose (``/api/show`` ``template_source``): a Go template joins turns itself, so
    only the GGUF-template path is offered the alternating copy; a refused Go-template request goes out as before."""
    server = OllamaHTTP(reply=lambda body: httpx.Response(500, json={"error": "runtime failure"}),
                        template_source="go_template")
    install_http(server)
    _compatible_target(monkeypatch, OLLAMA)
    with pytest.raises(Exception):
        _send([{"role": "user", "content": "task"}])
    assert len(server.posts) == 1 and not local_role_order._verdicts


def test_a_rebuilt_ollama_tag_does_not_inherit_the_old_builds_verdict(monkeypatch, install_http, data_root):  # noqa: F811
    """The native route's key names the build Ollama serves (the model digest of its record): a strict build's verdict
    stays with it, and the accepting build pulled under the same tag is sent the ordinary copy."""
    digest = ["old"]

    def reply(body):
        if digest[0] == "old" and _users(body) > 1:
            return httpx.Response(400, json={"error": "conversation roles must alternate"})
        return completed()

    class Rebuilt(OllamaHTTP):
        def __call__(self, request):
            answer = super().__call__(request)
            if request.url.path == "/api/ps":
                document = answer.json()
                document["models"][0]["digest"] = "sha256:" + digest[0]
                return httpx.Response(200, json=document)
            return answer

    server = Rebuilt(reply=reply, template_source="gguf_chat_template")
    install_http(server)
    _compatible_target(monkeypatch, OLLAMA)
    _send([{"role": "user", "content": "task"}])
    assert len(server.posts) == 2 and local_role_order._verdicts
    digest[0] = "new"
    _send([{"role": "user", "content": "task"}])
    assert len(server.posts) == 3 and _users(server.posts[-1]) == 2


def test_the_built_in_model_chooses_by_the_counts_of_one_instance(monkeypatch, data_root):  # noqa: F811
    """Both counts and the verdict bind to the one serving instance they were made on: when the process answering the
    count changes between them, the new one's ordinary copy is counted before choosing, and an accepting new process
    is sent the ordinary copy with no verdict."""
    monkeypatch.setenv("LOCAL_MODEL_PORT", "1")
    pid, counts, answers = [101], [], []

    def evidence(**_kw):
        return {"confirmed": True, "context_window": 65_536, "source": "published_server_arguments",
                "process_id": pid[0], "port": 1}

    def measure(payload, **_kw):
        instance = pid[0]
        counts.append((instance, sum(row["role"] == "user" for row in payload["messages"])))
        common = {"context_window": 65_536, "process_id": instance, "native_input_sha256": input_fingerprint(payload)}
        if instance == 101:
            pid[0] = 202  # the answer is bound to 101; the next reading finds a new process
            return {**common, "supported": False, "input_is_exact": False,
                    "reason": "formatter_measurement_failed:TemplateError"}
        return {**common, "supported": True, "input_is_exact": True, "input_tokens": 10, "output_limit_enforced": True,
                "reasoning_included_in_limit": True}

    monkeypatch.setattr(local_model, "get_manager", lambda: SimpleNamespace(serving_context_evidence=evidence,
                                                                            measure_prepared_input=measure))
    client = LLMClient(api_key="unused")

    def create(**body):
        answers.append((pid[0], sum(row["role"] == "user" for row in body["messages"])))
        return _Response()

    monkeypatch.setattr(client, "_get_local_client", lambda: SimpleNamespace(
        base_url="http://127.0.0.1:1/v1", chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    for _call in range(2):
        with ua.usage_scope(_scope(data_root)), ua.bind_physical_attempt_context(_nano(65_536)), \
                sc.main_send_scope(POLICY, []):
            client._chat_local([{"role": "user", "content": "hello"}], None, max_tokens=64, tool_choice="auto")
    assert not local_role_order._verdicts and [users for _pid, users in answers] == [2, 2]


def test_the_persons_quote_of_a_clock_line_survives_a_retry(monkeypatch, install_http, data_root):  # noqa: F811
    """The host takes its clock line only from the copy it put it in: the person's words that quote a clock line,
    byte for byte the one the first attempt carried, survive the alternating copy's rebuild, its own line after."""
    import datetime

    when = datetime.datetime(2026, 12, 3, 9, 12, 1, tzinfo=datetime.timezone.utc)
    now = [when]
    monkeypatch.setattr(sc, "_now", lambda: now[0])
    quoted = "Explain this line" + TURN_SEPARATOR + sc.render_clock_note(POLICY, when)

    def reply(n):
        if n == 1:
            now[0] += datetime.timedelta(seconds=1)
            return httpx.Response(400, json=ROLES)
        return None

    posts = _v1_replies(install_http, monkeypatch, reply)
    _send([{"role": "user", "content": quoted}])
    sent = posts[1]["messages"][0]["content"]
    assert sent.startswith(quoted + TURN_SEPARATOR) and sent.endswith(sc.render_clock_note(POLICY, now[0]))


def test_joined_answers_keep_their_retained_reasoning_in_order(tmp_path, monkeypatch, install_http, data_root):  # noqa: F811
    """Two adjacent answers without calls become one turn with the reasoning each retained, in order, in the
    route's own field (``reasoning_content`` on /v1): a host receipt beside an answer never drops the answer's."""
    rows = [{"role": "user", "content": "start"}, {"role": "assistant", "content": "receipt", "reasoning_content": "one"},
            {"role": "assistant", "content": "answer", "reasoning_content": "two"}, {"role": "user", "content": "next"}]
    posts = _strict_v1(install_http, monkeypatch, lambda n: (400, ROLES) if n == 1 else None)
    _send(rows)
    answers = [row for row in posts[1]["messages"] if row["role"] == "assistant"]
    assert len(answers) == 1 and answers[0]["content"] == "receipt" + TURN_SEPARATOR + "answer"
    assert answers[0]["reasoning_content"].index("one") < answers[0]["reasoning_content"].index("two")


def test_an_answered_turn_keeps_its_bytes_from_the_first_repair_to_the_verdict_sends(
        monkeypatch, install_http, data_root):  # noqa: F811
    """The turns are joined at one stage of the send copy, for the first repair and for the sends of the verdict
    alike, so the turns already answered are sent byte for byte the same (text, text, then text with an image)."""
    from ouroboros.context_fit import seal_task_transcript

    server = _V1(STRICT, 400)
    install_http(server)
    _compatible_target(monkeypatch, V1)
    rows = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "first"},
            {"role": "user", "content": "second"}, {"role": "user", "content": [{"type": "text", "text": "photo"}, IMAGE]}]
    for call in range(2):
        seal_task_transcript(rows, min_prefix_tokens=0)
        with sc.main_send_scope(POLICY, rows):
            LLMClient().chat(copy.deepcopy(rows), "openai-compatible::mock-model", tools=TOOLS,
                             reasoning_effort="high", max_tokens=64, no_proxy=True)
        if call == 0:
            rows.extend([{"role": "assistant", "content": "ok"}, {"role": "user", "content": "after"}])
    def unmarked(row):  # the transcript's seal moves to the newest row each round, as on the ordinary copy
        return {**row, "content": [{k: v for k, v in part.items() if k != "cache_control"} for part in row["content"]]}

    taken = [body for body, _shown, status in server.answers if status == 200]
    assert len(taken) == 2 and unmarked(taken[0]["messages"][1]) == unmarked(taken[1]["messages"][1])


def test_the_trace_locates_no_row_at_a_turn_the_copy_joined(monkeypatch):
    """Bytes alone never place a row: two earlier user rows joined into one turn read exactly like the person's later
    words, yet the trace locates those words only at their own place, never at the joined turn."""
    from ouroboros.context_assembly_trace import bind_contribution_input, verified_contributions
    from ouroboros.llm_messages import project_wire_messages
    from ouroboros.llm_openai_compatible import project_route_system
    from ouroboros.physical_attempt_context import PhysicalAttemptContext

    target = {"provider": "openai-compatible", "base_url": V1, "resolved_model": "strict"}
    rows = [{"role": "user", "content": "A"}, {"role": "user", "content": "B"}, {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "A" + TURN_SEPARATOR + "B", HOST_CONTEXT_KIND_KEY: OWNER_WORDS_KIND},
            {"role": "user", "content": "tail"}]
    fit = PhysicalAttemptContext("owner_max", "max", "cold_estimate", "", "", None, None, False, False)
    fit = bind_contribution_input(fit, {"messages": rows}, rows, SimpleNamespace())
    sent, fact = alternating_turns(project_wire_messages(project_route_system(target, rows)))
    assert fact["joined"] == [0, 2] and sent[0]["content"] == rows[3]["content"]  # the joined turn reads like the words
    owner = next(entry for entry in verified_contributions(
        {"messages": sent}, fit.contribution_input, joined=[*fact["joined"], *fact["bridges"]])["entries"]
        if entry["family"] == "protected_input")
    assert owner["status"] == "position_unverified" and "path" not in owner


def test_the_estimate_reads_the_verdict_of_its_own_model():
    """The estimator names the model (and instance) it prices when it knows them: a strict model's verdict at an
    address prices that model's alternating copy, never another model's ordinary one."""
    from ouroboros.context_measurement import estimate_context_prompt_tokens as estimate
    from ouroboros.llm_openai_compatible import project_route_system

    route = {"provider": "openai-compatible", "base_url": V1}
    rows = [{"role": "user", "content": "task"}, {"role": "user", "content": "clock"}]
    local_role_order.remember_alternating({**route, "resolved_model": "strict"})
    priced = {}
    for model in ("strict", "accepting"):
        sent = project_route_system({**route, "resolved_model": model}, rows)
        sent = alternating_turns(sent)[0] if model == "strict" else sent
        priced[model] = estimate(rows, **route, route={**route, "resolved_model": model})
        assert priced[model] == estimate(sent), model
    assert priced["strict"] != priced["accepting"]


def test_the_native_estimate_counts_the_native_copy(monkeypatch):
    """On native Ollama the estimator prices the native lane's own copy (each image beside its text, the bridge
    between two such rows on a strict route), as that lane sends it."""
    from ouroboros.context_measurement import estimate_context_prompt_tokens as estimate
    from ouroboros.llm_ollama_wire import image_context, payload_for

    route = {"provider": "openai-compatible", "base_url": OLLAMA}
    target = {**route, "resolved_model": "m", "ollama_record": {"protocol": "ollama", "template_source": "gguf_chat_template"}}
    images = ["data:image/png;base64,QQ==", "data:image/png;base64,Qg=="]
    rows = [{"role": "user", "content": [{"type": "text", "text": f"look {n}"}, {"type": "image_url", "image_url": {"url": url}}]}
            for n, url in enumerate(images)]
    for strict in (False, True):
        if strict:
            local_role_order.remember_alternating(target)
        urls = []
        body = payload_for(dict(target), rows, None, "high", 64, "auto", None, stream=False, response_format=None,
                           window=0, image_urls=urls)
        assert estimate(rows, **route, route=target) == estimate(image_context(body, urls)["messages"]), strict


def test_a_forced_final_admits_the_alternating_copy_without_a_live_verdict(monkeypatch, tmp_path, install_http):  # noqa: F811
    """The forced final's admission binds the clock-free copy up to the turn order a strict template accepts, so a
    lookahead priced without a verdict admits that copy's send: one refusal, then the alternating copy, no drift."""
    import queue

    from ouroboros import loop_forced_finalization as forced, task_pacing
    from ouroboros.context_view_facts import CONTEXT_FACTS_NAME as FACTS
    from ouroboros.loop_llm_call import call_llm_with_retry
    from tests.test_send_clock import MOSCOW, _forced_predicate
    from tests.test_wrapup_real_send_parity import _TOOLS

    call = {"id": "a1b2c3d4e", "type": "function", "function": {"name": "probe", "arguments": "{}"}}
    rows = [{"role": "system", "content": "policy"}, {"role": "user", "content": "wrap up"},
            bound_host_row(sc.CLOCK_ROW_NAME, "[Host clock at this request: 2026-09-26T14:00:05Z UTC]"),
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "a1b2c3d4e", "name": "probe", "content": "42"},
            bound_host_row(FACTS, "[Host fact; not owner words]\nRound 1: one read.")]
    server = _V1(STRICT, 400)

    def streaming(request):
        from tests._openai_sse import streamed_reply

        answer = server(request)
        if (request.method == "POST" and request.url.path == "/v1/chat/completions" and answer.status_code == 200
                and json.loads(request.content).get("stream")):
            return streamed_reply()
        return answer

    install_http(streaming)
    _compatible_target(monkeypatch, V1)
    client, model = LLMClient(api_key="unused"), "openai-compatible::mock-model"
    (tmp_path / "logs").mkdir()
    with ua.usage_scope(ua.UsageScope(drive_root=tmp_path, task_id="forced", root_task_id="forced")):
        with sc.MainSendClock(MOSCOW).bound():
            admitted = task_pacing.prospective_wrapup_attempt_request(
                llm=client, messages=copy.deepcopy(rows), model=model, reasoning_effort="high", tools=_TOOLS)
        message, _cost = call_llm_with_retry(client, copy.deepcopy(rows), model, _TOOLS, "high", 1, tmp_path / "logs",
                                             "forced", 1, queue.Queue(), {}, initial_messages=copy.deepcopy(rows),
                                             send_clock_policy=MOSCOW,
                                             candidate_predicate=_forced_predicate(forced, admitted))
    assert [status for _body, _shown, status in server.answers] == [400, 200] and message is not None


@pytest.mark.parametrize("lane", ["/v1", "native Ollama"])
def test_the_repair_and_its_verdict_reach_the_async_lanes(tmp_path, monkeypatch, install_http, data_root, lane):  # noqa: F811
    """``chat_async`` repairs as ``chat`` does (``_create_chat_completion_with_retries_async``,
    ``chat_ollama_async`` with ``alternating_sent_async``): one refusal, the alternating copy taken in the same call,
    the verdict, and the next call sent that copy at once."""
    rows = _first_request(tmp_path, monkeypatch)
    if lane == "/v1":
        server = _V1(STRICT, 400)
        answers = server.answers
    else:
        server, answers = _native(STRICT, 400)
    install_http(server)
    _compatible_target(monkeypatch, V1 if lane == "/v1" else OLLAMA)
    for _call in range(2):
        _message, usage = _send(rows, asynchronous=True)
        assert isinstance(usage["wire_layout"][ALTERNATING_TURNS_KEY], dict)
    assert [status for _body, _shown, status in answers] == [400, 200, 200] and local_role_order._verdicts
