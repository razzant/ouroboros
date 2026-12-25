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

from ouroboros import local_model, local_request_pages, local_role_order, send_clock as sc, usage_accounting as ua
from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, OWNER_WORDS_KIND, bound_host_row
from ouroboros.context_view_facts import CONTEXT_FACTS_NAME
from ouroboros.llm import LLMClient
from ouroboros.llm_messages import (
    ALTERNATING_TURNS_KEY, TURN_BRIDGE, TURN_SEPARATOR, alternating_turns, own_lane_image_marker,
    split_local_system_prefix,
)
from ouroboros.local_model_server import TEMPLATE_REFUSED, input_fingerprint
from tests._ollama import LlamaCppHTTP, OllamaHTTP, TOOLS, _chat_completion, _compatible_target, completed
from tests._ollama import install_http as install_http  # noqa: F401 - fixture
from tests._native_model_testing import live_wait, main_call, setup  # noqa: F401 - fixtures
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
    """No network for pricing, and a record store of this test's own: no route's record reaches another test, nor one
    another module's sends left in the process."""
    monkeypatch.setattr(LLMClient, "_SUPPORTED_PARAMS_FETCHED", True, raising=False)
    monkeypatch.setattr("ouroboros.pricing._fetch_live_rows", lambda *_a, **_kw: {})
    monkeypatch.setattr(local_role_order, "_records", {})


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
    monkeypatch.setattr(client, "_get_local_client", lambda: SimpleNamespace(  # the SDK's address keys the record
        base_url="http://127.0.0.1:1/v1", chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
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
    """One refusal per route (two where the template refuses with 500: a 5xx alone leaves a provisional record until met again),
    then every send is taken: the /v1 and native servers refuse the first request (its task and clock line two user
    turns) before generation and take the same call's alternating copy, a record the route's later sends and the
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
            if status >= 500:  # met again, a 5xx confirms the record: the second send is refused once more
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
    request ends with its clock line: a paged first round's at the end of the turn's message after the separator
    (``local_request_pages``), every other request's as a user turn of its own after the task's."""
    starts = _turns(tmp_path, monkeypatch)
    for lane, (sends, answers, *counts) in _lanes(monkeypatch, install_http, data_root, TEMPLATE, 400, starts).items():
        assert [answer[2] for answer in answers] == [200] * len(sends), lane
        assert not local_role_order._records and (lane != "built-in" or None not in counts[0]), lane
        for (_turn, _rows, note, usage), (body, _shown, _status) in zip(sends, answers, strict=True):
            assert ALTERNATING_TURNS_KEY not in (usage.get("wire_layout") or {}), lane
            last, fact = body["messages"][-1], (usage.get("wire_layout") or {}).get("notice") or {}
            if fact.get("joined_tail"):
                text = last["content"] if isinstance(last["content"], str) else "".join(
                    part.get("text", "") for part in last["content"])
                assert last["role"] == "user" and text.endswith(TURN_SEPARATOR + note), lane
            else:
                assert last == {"role": "user", "content": note}, lane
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
        if case == "no such shape":  # no clock and no pages (``local_request_pages``): the one notice is one user turn
            with sc.MainSendClock(None).bound(), monkeypatch.context() as one:
                one.setattr(local_request_pages, "pages_allowed", lambda _strict: False)
                LLMClient().chat(copy.deepcopy(rows), "openai-compatible::mock-model", tools=TOOLS,
                                 reasoning_effort="high", max_tokens=64, no_proxy=True)
        else:
            _main_send(rows)
    assert len(posts) == (1 if answer else 2)
    assert refused.value.status_code == (401 if case == "401" else 400) and not local_role_order._records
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
    local_role_order._records.clear()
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
    if case == "no such shape":  # no clock and no pages (``local_request_pages``): the one notice is one user turn
        monkeypatch.setattr(local_request_pages, "pages_allowed", lambda _strict: False)
    client, answers, counts = _built_in(data_root, monkeypatch, """{{ raise_exception('refused') }}""")
    with ua.usage_scope(_scope(data_root)), ua.bind_physical_attempt_context(_nano(65_536)), (
            sc.main_send_scope(POLICY, []) if case == "both copies refused" else sc.MainSendClock(None).bound()):
        with pytest.raises(Exception, match="refused"):
            client._chat_local(copy.deepcopy(rows), TOOLS, max_tokens=4096, tool_choice="auto")
    assert counts == ([None, None] if case == "both copies refused" else [None]) and not answers
    assert not local_role_order._records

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


def test_the_record_is_one_exact_route_with_two_states_and_a_ten_minute_term(monkeypatch):
    """The record (council S4, P): keyed by the handler, the normalized address and the route's exact model, each
    named. A typed 4xx answered by the alternating copy, or the built-in model's two counts, confirm at once; a 5xx
    or a stream's error frame leaves a provisional record that ordinary calls do not read and a one-send scope does;
    a second such pair confirms it, its own ten minutes from then, never renewed by use; an accepted ordinary send
    whose turns the alternation would change deletes it, one that is already alternating proves nothing."""
    import time

    from ouroboros import transport_custody
    from ouroboros.llm_messages import ALTERNATING_TURNS_KEY
    from ouroboros.llm_stream import ProviderStreamError

    route = {"provider": "openai-compatible", "base_url": V1 + "/", "resolved_model": "strict"}
    ok = {"choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]}
    rows = {"messages": [{"role": "user", "content": "task"}, {"role": "user", "content": "clock"}]}
    read, remember, accepted = (local_role_order.alternating_route, local_role_order.remember_alternating,
                                local_role_order.ordinary_accepted)
    one_send = [False]
    monkeypatch.setattr(transport_custody, "single_physical_send_active", lambda: one_send[0])
    frame = ProviderStreamError({"error": {"message": "anything", "code": 400}})

    remember(route, "/v1", _Refused(400))  # a typed 4xx: confirmed at once
    assert read(route, "/v1") and read({**route, "base_url": V1}, "/v1")  # the address normalized
    for other in ({**route, "resolved_model": "accepting"}, {**route, "base_url": "http://127.0.0.1:1/v1"}):
        assert not read(other, "/v1")
    assert not read(route, "ollama/chat") and not read(route, "local")  # another handler at the same address
    remember({**route, "resolved_model": ""}, "/v1", _Refused(400))
    assert len(local_role_order._records) == 1  # an unnamed part: no record
    accepted(route, "/v1", {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]}, ok)
    accepted({**route, "wire_layout": {ALTERNATING_TURNS_KEY: {}}}, "/v1", rows, ok)
    accepted(route, "/v1", rows, {"error": {"message": "x"}})
    assert read(route, "/v1")  # an unchanged turn order, an alternating copy and an error body prove nothing
    accepted(route, "/v1", rows, ok)
    assert not local_role_order._records

    for refusal in (_Refused(500), frame):  # a 5xx, or a stream's error frame whatever code it names
        local_role_order._records.clear()
        remember(route, "/v1", refusal)
        assert not read(route, "/v1") and local_role_order._records  # provisional: an ordinary call does not read it
        one_send[0] = True
        assert read(route, "/v1")  # where no repair send can follow it is read
        one_send[0] = False
        remember(route, "/v1", refusal)  # a second independent pair
        assert read(route, "/v1")
    key = next(iter(local_role_order._records))
    expiry = local_role_order._records[key][0]
    assert time.monotonic() + local_role_order._TERM_SEC - 5 < expiry and read(route, "/v1")
    assert local_role_order._records[key][0] == expiry  # use never renews it
    local_role_order._records[key] = (time.monotonic() - 1, True)  # its term over
    assert not read(route, "/v1") and not local_role_order._records


@pytest.mark.parametrize("lane", ["/v1", "native Ollama"])
def test_an_accepting_route_after_a_crash_answers_the_ordinary_copy_and_forgets(tmp_path, monkeypatch, install_http,
                                                                                 data_root, lane):  # noqa: F811
    """An accepting template whose runner crashed once (500, then the alternating copy taken): the provisional record
    does not steer the next call, whose accepted ordinary send deletes it, so a second crash starts again from
    nothing instead of confirming. Astra's sequence (users, status): (2, 500), (1, 200), (2, 200), (2, 500),
    (1, 200), (2, 200)."""
    rows = [{"role": "user", "content": "task"}]
    crash = (1, 4)
    if lane == "/v1":
        posts = _v1_replies(install_http, monkeypatch, lambda n: httpx.Response(
            500, json={"error": {"code": 500, "message": "runner stopped", "type": "server_error"}}) if n in crash else None)
        statuses = []
    else:
        posts = []
        server = OllamaHTTP(reply=lambda body: posts.append(body) or (httpx.Response(
            500, json={"error": "model runner has unexpectedly stopped"}) if len(posts) in crash else completed()),
            template_source="gguf_chat_template")
        install_http(server)
        _compatible_target(monkeypatch, OLLAMA)
    for _call in range(4):
        _send(rows)
    statuses = [500 if n + 1 in crash else 200 for n in range(len(posts))]
    assert [(_users(body), status) for body, status in zip(posts, statuses)] == [
        (2, 500), (1, 200), (2, 200), (2, 500), (1, 200), (2, 200)], lane
    assert not local_role_order._records


@pytest.mark.parametrize("lane", ["/v1", "native Ollama"])
def test_a_provisional_record_is_read_in_a_one_send_scope(tmp_path, monkeypatch, install_http, data_root, lane):  # noqa: F811
    """A 500 template's first pair leaves a provisional record; a one-send scope (a letter, a timeout repeat) that
    follows sends the alternating copy at once, its one send answered, while an ordinary call still tries the
    ordinary copy first."""
    from ouroboros.transport_custody import single_physical_send

    rows = _first_request(tmp_path, monkeypatch)
    if lane == "/v1":
        server = _V1(ALTERNATE, 500)
        posts = server.answers
    else:
        server, posts = _native(ALTERNATE, 500)
    install_http(server)
    _compatible_target(monkeypatch, V1 if lane == "/v1" else OLLAMA)
    _send(rows)
    assert [status for *_rest, status in posts] == [500, 200]
    with single_physical_send(lambda _reservation: None):
        _send(rows)
    assert [status for *_rest, status in posts] == [500, 200, 200], lane


def test_a_named_go_template_neither_repairs_nor_reads_a_record(monkeypatch, install_http, data_root):  # noqa: F811
    """Ollama names the template it chose (``/api/show`` ``template_source``): on a Go template neither the repair
    nor a record of the same route applies (a record the route left before its template changed included); an
    unnamed source is no such name."""
    from ouroboros.llm_ollama_wire import names_go_template

    server = OllamaHTTP(reply=lambda body: httpx.Response(500, json={"error": "runtime failure"}),
                        template_source="go_template")
    install_http(server)
    target = _compatible_target(monkeypatch, OLLAMA)
    local_role_order.remember_alternating({**target, "resolved_model": "mock-model"}, "ollama/chat", _Refused(400))
    with pytest.raises(Exception):
        _send([{"role": "user", "content": "task"}, {"role": "user", "content": "more"}])
    assert len(server.posts) == 1 and _users(server.posts[0]) == 3  # the ordinary copy, once
    assert names_go_template({"ollama_record": {"template_source": "go_template"}})
    assert not names_go_template({"ollama_record": {}}) and not names_go_template({})


@pytest.mark.parametrize("change", ["learned", "ended"])
def test_no_estimate_and_no_start_walk_reads_the_record(tmp_path, monkeypatch, change):
    """The estimator prices the ordinary copy and never reads the record (council S4, 5 of 5): a record alive leaves
    every estimate as it was, and one learned or ended while the start walk runs, between its frame and its
    projection, changes nothing and raises nothing."""
    from ouroboros import context, context_fit
    from ouroboros.context_measurement import estimate_context_prompt_tokens as estimate
    from tests._context_fit_fixtures import _TASK
    from tests._memory_view_context import world

    route = {"provider": "openai-compatible", "base_url": V1, "resolved_model": "mock-model"}
    rows = [{"role": "user", "content": "task"}, {"role": "user", "content": "clock"}]
    ordinary = estimate(rows, TOOLS, provider="openai-compatible", base_url=V1)
    local_role_order.remember_alternating(route, "/v1", _Refused(400))
    assert estimate(rows, TOOLS, provider="openai-compatible", base_url=V1) == ordinary
    env, memory, _rooms = world(tmp_path)
    core = context._capture_context_core(env, memory, dict(_TASK), None, None)
    evidence = SimpleNamespace(route_fp="r", status="asserted", stale=False, window_tokens=500_000)
    resolved = {"model": "mock-model", "provider": "openai-compatible", "base_url": V1, "_resolved_target": dict(route)}

    def plan():
        return context._build_context_fit_plan(env, core, dict(_TASK), preferred_mode="max",
                                               route_resolver=lambda *_a, **_kw: (resolved, evidence))

    with_record = plan().projected_tokens_with_tools("max", TOOLS)
    if change == "learned":
        local_role_order._records.clear()
    ratio = context_fit._route_calibration_ratio

    def between(*args, **kwargs):  # the frame has sized the request; the projection has not read it yet
        if change == "learned":
            local_role_order.remember_alternating(route, "/v1", _Refused(400))
        else:
            local_role_order._records.clear()
        return ratio(*args, **kwargs)

    monkeypatch.setattr(context_fit, "_route_calibration_ratio", between)
    assert plan().projected_tokens_with_tools("max", TOOLS) == with_record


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
    """A strict one-send scope (a late result's letter, a timeout repeat: ``transport_custody.single_physical_send``)
    gets no second send on either lane that repairs after a refusal: a strict route without a live record fails with
    its server's own refusal, as before this change, never with the scope's accounting refusal; the route learns
    nothing (disclosed, #4774; an old round's Resume sends the alternating copy first,
    ``test_legacy_resume_strict_template``)."""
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
    assert len(posts) == 1 and len(claims) == 1 and not local_role_order._records
    assert not isinstance(refused.value, ua.UsageAccountingError) and _status_of(refused.value) == 400


def test_a_gateway_that_refuses_a_schema_mark_answers_a_one_send_scope(tmp_path, monkeypatch, install_http,
                                                                       data_root):  # noqa: F811
    """A private gateway that refuses ``tools.cache_control`` answered the list form of these rows with one POST (three
    system marks and a marked tool result fill the four slots, so no schema is marked); its string form (#4691) keeps
    the result's slot, so a one-send scope is still answered by one POST, never a schema mark it refuses (Astra,
    council S4 r1, ``forced-cache.log``)."""
    from tests.test_compatible_cache_hints import TOOL_MARKER
    from ouroboros.transport_custody import single_physical_send

    posts = []

    def server(request):
        if request.method != "POST" or not request.url.path.endswith("/chat/completions"):
            return LlamaCppHTTP()(request)
        posts.append(any("cache_control" in tool for tool in json.loads(request.content)["tools"]))
        return httpx.Response(400, json=TOOL_MARKER) if posts[-1] else _chat_completion("ok")

    install_http(server)
    _compatible_target(monkeypatch, V1)
    mark = {"type": "ephemeral"}
    rows = [{"role": "system", "content": [{"type": "text", "text": str(i), "cache_control": dict(mark)} for i in range(3)]},
            {"role": "user", "content": "task"}, {"role": "assistant", "content": "", "tool_calls": [CALLS[0]]},
            {"role": "tool", "tool_call_id": CALLS[0]["id"], "content": "42", "cache_control": dict(mark)}]
    with ua.usage_scope(_scope(data_root)), single_physical_send(lambda _reservation: None):
        message, _usage = _send(rows)
    assert posts == [False] and message["content"] == "ok"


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
    """An HTTP 200 whose body is an error, answering the alternating copy, is that copy's refusal: no record, no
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
    assert len(posts) == 2 and not local_role_order._records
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
    assert len(posts) == 1 and not local_role_order._records


@pytest.mark.parametrize("second", ["no code", "a code that is a word", "code 200", "four output tokens"])
def test_an_error_body_without_a_status_lets_the_first_refusal_out_unless_it_carries_output(
        tmp_path, monkeypatch, install_http, data_root, second):  # noqa: F811
    """An HTTP 200 answering the alternating copy whose error body names no integer status is that copy's refusal in
    another form: the first refusal goes out with its own receipt. The same body with output goes out itself, with
    the receipt of the send that produced it and typed as no same-request retry (Astra, r2 C7)."""
    import openai

    from ouroboros.loop_llm_call import classify_llm_exception
    from tests.test_physical_candidate_capture import _final_rows

    rows = _first_request(tmp_path, monkeypatch)
    error = {"type": "invalid_request_error", "message": "second refusal",
             **({"a code that is a word": {"code": "invalid_request_error"}, "code 200": {"code": 200}}.get(second, {}))}
    body = {"error": error, **({"usage": {"prompt_tokens": 20, "completion_tokens": 4, "total_tokens": 24}}
                               if second == "four output tokens" else {})}
    posts = _v1_replies(install_http, monkeypatch, lambda n: httpx.Response(400, json=ROLES) if n == 1 else
                        httpx.Response(200, json=body))
    with ua.usage_scope(_scope(data_root)), pytest.raises(Exception) as caught:
        _send(rows)
    attempts = [row["attempt_id"] for row in _final_rows(data_root)]
    capture = getattr(caught.value, "physical_attempt_capture", None)
    assert len(posts) == len(attempts) == 2 and not local_role_order._records
    if second == "four output tokens":
        assert "second refusal" in str(caught.value) and capture.attempt_id == attempts[1]
        assert classify_llm_exception(caught.value).retry_same_request is False
    else:
        assert isinstance(caught.value, openai.BadRequestError) and "roles must alternate" in str(caught.value)
        assert capture.attempt_id == attempts[0] and "second refusal" in str(caught.value.__cause__)


@pytest.mark.parametrize("case", ["error.param is a path", "a 429 inside an HTTP 400", "a 503 status_code inside"])
def test_structured_error_fields_name_their_cause_and_never_raise_their_own_error(
        tmp_path, monkeypatch, install_http, data_root, case):  # noqa: F811
    """``error.param`` that is not a string is no reply budget and raises no ``TypeError``: the refusal is a template's
    and gets its repair; an integer ``code`` or ``status_code`` inside the error object that names another cause (a
    rate limit, an unavailable server) earns no second send (Astra, r2 major 6)."""
    import openai

    rows = _first_request(tmp_path, monkeypatch)
    error = {"error.param is a path": {"code": 400, "type": "invalid_request_error", "param": ["messages", 1, "role"],
                                       "message": "stub"},
             "a 429 inside an HTTP 400": {"code": 429, "message": "stub"},
             "a 503 status_code inside": {"status_code": 503, "message": "stub"}}[case]
    posts = _strict_v1(install_http, monkeypatch, lambda n: (400, {"error": error}))
    with pytest.raises(openai.APIStatusError) as refused:
        _send(rows)
    assert len(posts) == (2 if case.startswith("error.param") else 1) and _status_of(refused.value) == 400


def test_a_refusal_whose_usage_counts_only_the_prompt_gets_its_repair(tmp_path, monkeypatch, install_http,
                                                                      data_root):  # noqa: F811
    """A strict template's refusal whose usage counts the prompt and no output (llama.cpp answers so: prompt_tokens
    100, completion_tokens 0) showed no generation: the alternating copy is sent and the template prints the system
    text and the person's words (Astra, r2 M5, Mistral Small 3.2's template)."""
    error, render = _renderer(STRICT)
    rows = [{"role": "system", "content": "SYSTEM-R2"}, {"role": "user", "content": "OWNER-R2"}]
    shown = []

    def answer(n):
        try:
            shown.append(render(posts[n - 1]["messages"], posts[n - 1].get("tools")))
        except error as refusal:
            return httpx.Response(400, json={"error": {"code": 400, "type": "invalid_request_error",
                                                       "message": str(refusal)},
                                             "usage": {"prompt_tokens": 100, "completion_tokens": 0,
                                                       "total_tokens": 100}})
        return None

    posts = _v1_replies(install_http, monkeypatch, answer)
    message, _usage = _send(rows)
    assert len(posts) == 2 and message["content"] == "ok"
    assert "SYSTEM-R2" in shown[0] and "OWNER-R2" in shown[0]


@pytest.mark.parametrize("facts", ["content", "thinking", "a call", "eval_count", "prompt_eval_count alone"])
def test_native_ollamas_own_output_facts_in_an_error_body_are_generation(monkeypatch, install_http, data_root,
                                                                         tmp_path, facts):  # noqa: F811
    """Native Ollama names its output in its own fields: a non-empty ``message.content``, ``thinking`` or
    ``tool_calls``, or a positive ``eval_count`` in an error body show the answer began, so no second send; a body
    that counts only the prompt (``prompt_eval_count``) gets the repair (Astra, r2 C3)."""
    rows = _first_request(tmp_path, monkeypatch)
    said = {"content": {"message": {"role": "assistant", "content": "partial"}},
            "thinking": {"message": {"role": "assistant", "content": "", "thinking": "so"}},
            "a call": {"message": {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "get_value", "arguments": {}}}]}},
            "eval_count": {"eval_count": 4}, "prompt_eval_count alone": {"prompt_eval_count": 25}}[facts]
    server = OllamaHTTP(template_source="gguf_chat_template", reply=lambda body: completed() if len(server.posts) > 1
                        else httpx.Response(500, json={"error": "runtime failure", **said}))
    install_http(server)
    _compatible_target(monkeypatch, OLLAMA)
    if facts == "prompt_eval_count alone":
        _send(rows)
    else:
        with pytest.raises(Exception):
            _send(rows)
    assert len(server.posts) == (2 if facts == "prompt_eval_count alone" else 1)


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
    assert len(posts) == 2 and not local_role_order._records
    assert (getattr(caught.value, "stream_receipt", None) or {}).get("model_output_received") is True
    assert classify_llm_exception(caught.value).retry_same_request is False


@pytest.mark.parametrize("lane", ["/v1", "native Ollama"])
def test_a_5xx_teaches_the_route_only_when_it_meets_it_again(tmp_path, monkeypatch, install_http, data_root, lane):  # noqa: F811
    """A 4xx refusal before generation answered by the alternating copy confirms the record at once; a 5xx or a
    stream's error frame is no proof alone (Ollama and llama.cpp answer 500 for a runner's crash too): its call is
    sent the alternating copy, so the round is not lost, and the record stays provisional until a second such pair
    confirms it. An accepting route after one transient 500 is sent the ordinary copy again on its next call (whose
    success deletes the record); a template that refuses with 500 costs two cheap refusals per record term."""
    rows = _first_request(tmp_path, monkeypatch)
    for strict in (False, True):
        local_role_order._records.clear()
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
        assert bool(local_role_order._records) is strict


@pytest.mark.parametrize("asynchronous", [False, True])
def test_calls_sharing_one_bound_share_its_one_repair(install_http, monkeypatch, data_root, asynchronous):  # noqa: F811
    """The host's repair widens a caller's bound once, however many threads or coroutines share it: two calls in one
    ``physical_attempt_limit(2)`` against a strict server make three sends between them, not four."""
    import asyncio

    posts = _strict_v1(install_http, monkeypatch, lambda n: (400, ROLES))

    async def call(label):
        client, asked = LLMClient(), dict(messages=[{"role": "user", "content": label}], tools=TOOLS, max_tokens=64,
                                          model="openai-compatible::mock-model", reasoning_effort="high", no_proxy=True)
        with sc.main_send_scope(POLICY, []):
            return await (client.chat_async(**asked) if asynchronous else asyncio.to_thread(client.chat, **asked))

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


def test_the_built_in_model_chooses_by_the_counts_of_one_instance(monkeypatch, data_root):  # noqa: F811
    """Both counts and the record bind to the one serving instance they were made on: when the process answering the
    count changes between them, the new one's ordinary copy is counted before choosing, and an accepting new process
    is sent the ordinary copy and keeps no record."""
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
    assert not local_role_order._records and [users for _pid, users in answers] == [2, 2]


def test_the_built_in_model_binds_its_counts_to_the_process_that_answered_them(monkeypatch, data_root):  # noqa: F811
    """The process that really answered a count (its own ``process_id``), not the serving process read before it,
    binds the two counts: 101 refused the ordinary copy and 202 counted the alternating one, so the ordinary copy is
    counted again on 202, which takes it, and it is sent once with no record (Astra, council S4 round 2)."""
    import requests

    monkeypatch.setenv("LOCAL_MODEL_PORT", "1")
    instance, counts, sent = [101], [], []

    def identity(**_kw):
        return {"confirmed": True, "context_window": 65_536, "source": "published_server_arguments",
                "process_id": instance[0], "port": 1}

    class Meter:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def post(self, url, *, json, **_kw):
            pid = instance[0]
            counts.append((pid, sum(row["role"] == "user" for row in json["messages"])))
            result = {"process_id": pid, "context_window": 65_536, "native_input_sha256": input_fingerprint(json)}
            if pid == 101:
                result.update(supported=False, input_is_exact=False, reason="formatter_measurement_failed:TemplateError")
            else:
                result.update(supported=True, input_is_exact=True, input_tokens=10, output_limit_enforced=True,
                              reasoning_included_in_limit=True)
            return SimpleNamespace(status_code=200, json=lambda: result)

    manager = SimpleNamespace(serving_context_evidence=identity)
    measure = local_model.LocalModelManager.measure_prepared_input

    def measure_after_snapshot(payload, **kw):
        if len(counts) == 1:
            instance[0] = 202  # the serving process changes after the first count's identity read
        with monkeypatch.context() as scoped:
            scoped.setattr(requests, "Session", Meter)
            return measure(manager, payload, **kw)

    manager.measure_prepared_input = measure_after_snapshot
    monkeypatch.setattr(local_model, "get_manager", lambda: manager)
    client = LLMClient(api_key="unused")

    def create(**payload):
        sent.append((instance[0], sum(row["role"] == "user" for row in payload["messages"])))
        return _Response()

    monkeypatch.setattr(client, "_get_local_client", lambda: SimpleNamespace(
        base_url="http://127.0.0.1:1/v1", chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    with ua.usage_scope(_scope(data_root)), ua.bind_physical_attempt_context(_nano(65_536)), \
            sc.main_send_scope(POLICY, []):
        client._chat_local([{"role": "user", "content": "task"}], None, max_tokens=64, tool_choice="auto")
    assert sent == [(202, 2)] and not local_role_order._records


@pytest.mark.parametrize("lane", ["/v1", "native Ollama", "built-in"])
def test_the_persons_quote_of_a_clock_line_survives_a_retry(monkeypatch, install_http, data_root, lane):  # noqa: F811
    """A builder that has just made a copy from the messages stamps its line without taking a look-alike suffix from
    the last row (``send_clock.stamp_clock_note``'s ``fresh_source``): the person's words that quote a clock line,
    byte for byte the one the first attempt carried, survive the alternating copy on every lane, its own line after."""
    import datetime

    when = datetime.datetime(2026, 12, 3, 9, 12, 1, tzinfo=datetime.timezone.utc)
    ticks = iter(range(1000))
    monkeypatch.setattr(sc, "_now", lambda: when + datetime.timedelta(seconds=next(ticks)))
    quoted = "Explain this line" + TURN_SEPARATOR + sc.render_clock_note(POLICY, when)
    rows = [{"role": "system", "content": "SYS"}, {"role": "user", "content": quoted}]
    if lane == "built-in":
        client, answers, _counts = _built_in(data_root, monkeypatch, STRICT)
        with ua.usage_scope(_scope(data_root)), ua.bind_physical_attempt_context(_nano(65_536)), \
                sc.main_send_scope(POLICY, []) as clock:
            client._chat_local(copy.deepcopy(rows), None, max_tokens=64, tool_choice="auto")
    else:
        server, answers = (_V1(STRICT, 400), None) if lane == "/v1" else _native(STRICT, 400)
        answers = server.answers if answers is None else answers
        install_http(server)
        _compatible_target(monkeypatch, V1 if lane == "/v1" else OLLAMA)
        with sc.main_send_scope(POLICY, []) as clock:
            LLMClient().chat(copy.deepcopy(rows), "openai-compatible::mock-model", max_tokens=64, no_proxy=True)
    [taken] = [body for body, _shown, status in answers if status == 200]
    last = [row for row in taken["messages"] if row["role"] == "user"][-1]["content"]
    assert last == quoted + TURN_SEPARATOR + clock.notes[-1] and clock.notes[-1] != clock.notes[0], lane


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


def test_an_answered_turn_keeps_its_bytes_from_the_first_repair_to_the_records_sends(
        monkeypatch, install_http, data_root):  # noqa: F811
    """The turns are joined at one stage of the send copy, for the first repair and for the sends a record
    chooses alike, so the turns already answered are sent byte for byte the same (text, text, then text with an image)."""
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


def test_a_forced_final_admits_the_alternating_copy_without_a_live_record(monkeypatch, tmp_path, install_http):  # noqa: F811
    """The forced final's admission binds the clock-free copy up to the turn order a strict template accepts, so a
    lookahead priced without a record admits that copy's send: one refusal, then the alternating copy, no drift."""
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


_A, _B = {"type": "text", "text": "A"}, {"type": "text", "text": "B"}
_CAPTION = {"type": "text", "text": "[image: photo1.png; original: /artifacts/photo1.png]"}
_PHOTO_TURNS = {  # the two sources whose native ordinary rows are one, and the host's own photo forms (``context.py``)
    "A, B and the image in one turn": [[_A, _B, IMAGE]],
    "A, then B with the image": [[_A], [_B, IMAGE]],
    "one photo as context.py builds it": [[{"type": "text", "text": "wrap up"}, _CAPTION, IMAGE]],
    "two photos as context.py builds it": [[{"type": "text", "text": "wrap up"}, _CAPTION, IMAGE,
                                            {"type": "text", "text": "[image: photo2.png; original: /artifacts/photo2.png]"},
                                            IMAGE]],
    "a photo with its retained original": [[{"type": "text", "text": "wrap up"},
                                            {"type": "text", "text": "Original: /uploads/views/inline.image"}, IMAGE]],
}


@pytest.mark.parametrize("source,drift", [(source, None) for source in _PHOTO_TURNS] + [
    ("A, B and the image in one turn", "caption"), ("A, then B with the image", "image bytes"),
    ("one photo as context.py builds it", "confirmed record")])
def test_a_forced_final_with_an_image_on_native_ollama_admits_either_turn_order(monkeypatch, tmp_path, install_http,
                                                                                source, drift):  # noqa: F811
    """On native Ollama with an image the alternating copy pairs each image with the text before it, so two sources
    whose ordinary rows are one (one turn A, B, image; two turns A, then B with the image) differ in that copy: the
    lookahead builds both forms from the source and admits either, so a strict template's refusal is followed by the
    alternating copy, also for the host's own photo forms. A caption or the image's bytes changed after admission
    stop before any POST; with a confirmed record both the lookahead and the send build the alternating copy."""
    import queue

    from ouroboros import loop_forced_finalization as forced, task_pacing
    from ouroboros.loop_llm_call import call_llm_with_retry
    from tests.test_send_clock import MOSCOW, _forced_predicate
    from tests.test_wrapup_real_send_parity import _TOOLS

    server, answers = _native(STRICT, 400)
    install_http(server)
    _compatible_target(monkeypatch, OLLAMA)
    client, model = LLMClient(api_key="unused"), "openai-compatible::mock-model"
    (tmp_path / "logs").mkdir()
    rows = [{"role": "system", "content": "policy"}, {"role": "user", "content": "wrap up"},
            *({"role": "user", "content": copy.deepcopy(parts)} for parts in _PHOTO_TURNS[source])]

    def forced_final():
        with sc.MainSendClock(MOSCOW).bound():
            admitted = task_pacing.prospective_wrapup_attempt_request(
                llm=client, messages=copy.deepcopy(rows), model=model, reasoning_effort="high", tools=_TOOLS)
        if drift == "caption":
            rows[-1]["content"][1]["text"] = "OTHER"
        elif drift == "image bytes":
            rows[-1]["content"][-1] = {"type": "image_url", "image_url": {"url": "data:image/png;base64,Qg=="}}
        admit, seen = _forced_predicate(forced, admitted), []
        try:
            message, _cost = call_llm_with_retry(
                client, copy.deepcopy(rows), model, _TOOLS, "high", 1, tmp_path / "logs", "forced", 1, queue.Queue(),
                {}, initial_messages=copy.deepcopy(rows), send_clock_policy=MOSCOW,
                candidate_predicate=lambda actual: seen.append(actual) or admit(actual))
            return admitted, seen, "ok" if message is not None else "no message"
        except Exception as error:  # noqa: BLE001
            return admitted, seen, type(error).__name__

    with ua.usage_scope(ua.UsageScope(drive_root=tmp_path, task_id="forced", root_task_id="forced")):
        admitted, seen, outcome = forced_final()
        if drift in ("caption", "image bytes"):
            assert outcome == "PhysicalAttemptPreconditionFailed" and not answers
            return
        assert outcome == "ok" and [status for _body, _shown, status in answers] == [400, 200]
        other = getattr(admitted, "alternate_clock_free_sha256", None)
        assert [request.candidate_clock_free_sha256 for request in seen] == [admitted.candidate_clock_free_sha256, other]
        assert other not in (None, admitted.candidate_clock_free_sha256)
        if drift == "confirmed record":
            assert local_role_order._records
            admitted, seen, outcome = forced_final()
    if drift == "confirmed record":  # one send, the alternating copy the lookahead built first
        assert outcome == "ok" and [status for _body, _shown, status in answers] == [400, 200, 200]
        assert [request.candidate_clock_free_sha256 for request in seen] == [admitted.candidate_clock_free_sha256]
        assert _users(answers[2][0]) == _users(answers[1][0]) < _users(answers[0][0])


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("lane", ["/v1", "native Ollama"])
def test_the_repair_and_its_record_reach_the_async_lanes(tmp_path, monkeypatch, install_http,  # noqa: F811
                                                         data_root, lane, asynchronous):  # noqa: F811
    """``chat_async`` repairs as ``chat`` does (``_create_chat_completion_with_retries_async``,
    ``chat_ollama_async`` with ``alternating_sent_async``): one refusal, the alternating copy taken in the same call,
    the record, and the next call sent that copy at once."""
    rows = _first_request(tmp_path, monkeypatch)
    if lane == "/v1":
        server = _V1(STRICT, 400)
        answers = server.answers
    else:
        server, answers = _native(STRICT, 400)
    install_http(server)
    _compatible_target(monkeypatch, V1 if lane == "/v1" else OLLAMA)
    for _call in range(2):
        _message, usage = _send(rows, asynchronous=asynchronous)
        assert isinstance(usage["wire_layout"][ALTERNATING_TURNS_KEY], dict)
    assert [status for _body, _shown, status in answers] == [400, 200, 200] and local_role_order._records


class _Letter:
    """A live letter's own contract (``loop_llm_call``'s ``letter_send``): one claim, its frame a row of the copy,
    retired unless provably unsent."""
    route: dict = {}
    frame = "[Local reply to a request from task x]\nthe reply"

    def __init__(self):
        self.admitted, self.settled = 0, []

    def dispatch_deadline(self):
        return None

    def admit(self, request, candidate, reservation):
        self.admitted += 1
        return self.admitted == 1

    def settle(self, capture):
        self.settled.append(getattr(capture, "state", None))
        return getattr(capture, "state", None) == "released"

    def observe(self, capture, usage):
        return True


@pytest.mark.parametrize("warm", [False, True], ids=["cold", "confirmed record"])
@pytest.mark.parametrize("status", [400, 500])
@pytest.mark.parametrize("lane", ["/v1", "native Ollama"])
def test_a_letter_round_on_a_strict_route_does_not_end_the_task(tmp_path, monkeypatch, install_http, data_root,
                                                                 lane, status, warm):  # noqa: F811
    """A late result's letter rides one send (``transport_custody.single_physical_send``). On a cold strict route
    that send is refused and the scope has no repair: the refusal is marked (``role_order_unrepaired``), the round
    counts one retry, and its plain request goes without the letter (never attached twice; its copy stays in the
    room) and is repaired as any call: ``[refusal, refusal, ok]``, the task goes on (Opus, council S4). With a
    confirmed record the letter's one send is the alternating copy at once, its text in the accepted body."""
    import queue

    import ouroboros.request_wire_contract as wire
    from ouroboros import loop_llm_call

    monkeypatch.setattr(wire, "canonical_wire_evidence_root", lambda: tmp_path / "wire")
    monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", lambda *_a, **_kw: True)
    error, render = _renderer(STRICT)
    posts = []

    def taken(body):
        try:
            render(body["messages"], body.get("tools"))
        except error:
            posts.append((status, False))
            return False
        posts.append((200, "the reply" in json.dumps(body["messages"], ensure_ascii=False)))
        return True

    def compatible(request):
        from tests._openai_sse import streamed_reply

        if request.method == "POST" and request.url.path.endswith("/chat/completions"):
            body = json.loads(request.content)
            if not taken(body):
                return httpx.Response(status, json={"error": {"code": status, "message": "roles", "type": "server_error"}})
            return streamed_reply() if body.get("stream") else _chat_completion("ok")
        return LlamaCppHTTP()(request)

    install_http(compatible if lane == "/v1" else OllamaHTTP(reply=lambda body: completed(
        message={"role": "assistant", "content": "ok"}) if taken(body) else httpx.Response(
        status, json={"error": "roles"}), template_source="gguf_chat_template"))
    target = _compatible_target(monkeypatch, V1 if lane == "/v1" else OLLAMA)
    if warm:
        local_role_order.remember_alternating(target, "/v1" if lane == "/v1" else "ollama/chat", _Refused(400))
    root = tmp_path / "run"
    (root / "logs").mkdir(parents=True)
    rows = [{"role": "system", "content": "policy"}, {"role": "user", "content": "task"},
            {"role": "assistant", "content": "ok"}, {"role": "user", "content": "go on"}]
    letter = _Letter()
    with ua.usage_scope(ua.UsageScope(drive_root=root, task_id="t", root_task_id="t")):
        message, _cost = loop_llm_call.call_llm_with_retry(
            LLMClient(api_key="unused"), rows, "openai-compatible::mock-model", copy.deepcopy(TOOLS), "high", 3,
            root / "logs", "t", 4, queue.Queue(), {}, send_clock_policy=POLICY, letter_send=letter)
    assert message is not None and message.get("content"), (lane, status, warm)
    if warm:
        assert posts == [(200, True)] and letter.admitted == 1
    else:
        assert posts == [(status, False), (status, False), (200, False)] and letter.admitted == 1


@pytest.mark.parametrize("learned", [False, True], ids=["in one call", "field repair learned before"])
def test_a_message_mark_repair_and_the_turn_order_repair_meet_under_mains_clock(tmp_path, monkeypatch, install_http,
                                                                                 data_root, learned):  # noqa: F811
    """Neon R2-2 (council S4): a server that refuses a message's cache mark and then the turn order. The field
    repair reads the one-part list back as a string, so two physical forms differ by it alone; the clock refresh
    stamps the bound source and its physical twin with one line in place, re-deriving no physical form
    (``request_wire_receipts.rebind_clock_candidate``), and every case answers: in one call (the mark, the turn
    order, then the alternating copy) and with the field repair learned on an earlier call."""
    from ouroboros import request_wire_contract as wire

    monkeypatch.setattr(wire, "canonical_wire_evidence_root", lambda: tmp_path / "wire")
    seen = []
    marked_error = {"error": {"message": "messages[0].content[0].cache_control: Extra inputs are not permitted",
                              "param": "messages.0.content.0.cache_control"}}

    def server(request):
        if request.method != "POST" or not request.url.path.endswith("/chat/completions"):
            return LlamaCppHTTP()(request)
        body = json.loads(request.content)
        marked = "cache_control" in json.dumps(body["messages"])
        seen.append((marked, _users(body)))
        if marked:
            return httpx.Response(400, json=marked_error)
        return httpx.Response(400, json=ROLES) if _users(body) > 1 else _chat_completion("ok")

    install_http(server)
    _compatible_target(monkeypatch, V1)
    rows = [{"role": "user", "content": [{"type": "text", "text": "task", "cache_control": {"type": "ephemeral"}}]}]
    if learned:
        with ua.usage_scope(ua.UsageScope(drive_root=tmp_path / "first", task_id="first")):
            LLMClient().chat(copy.deepcopy(rows), "openai-compatible::mock-model", tools=TOOLS, max_tokens=64,
                             no_proxy=True)  # no Main clock: the field repair is learned
        local_role_order._records.clear()
        seen.clear()
    with ua.usage_scope(ua.UsageScope(drive_root=tmp_path / "main", task_id="main")):
        _send(rows)
    assert seen[-1] == (False, 1) and (False, 2) in seen, seen
    assert seen == ([(False, 2), (False, 1)] if learned else [(True, 2), (False, 2), (False, 1)]), seen


def test_a_tool_mark_repair_then_the_turn_order_on_four_calls(tmp_path, monkeypatch, install_http, data_root):  # noqa: F811
    """Fable's scenario (council S4): a strict server that also refuses a tool schema's cache mark. The first call
    sends three copies (the mark, the turn order, the alternating copy taken) and learns the field repair; the
    record then makes every later call's first copy the alternating one, sent once without the mark."""
    from ouroboros import request_wire_contract as wire
    from tests.test_compatible_cache_hints import TOOL_MARKER, _learned

    monkeypatch.setattr(wire, "canonical_wire_evidence_root", lambda: tmp_path)
    seen = []

    def server(request):
        if request.method != "POST" or not request.url.path.endswith("/chat/completions"):
            return LlamaCppHTTP()(request)
        body = json.loads(request.content)
        marked = any("cache_control" in tool for tool in body.get("tools") or [])
        seen.append((marked, _users(body)))
        if marked:
            return httpx.Response(400, json=TOOL_MARKER)
        return httpx.Response(400, json=ROLES) if _users(body) > 1 else _chat_completion("ok")

    install_http(server)
    _compatible_target(monkeypatch, V1)
    sends, learned = [], []
    for _call in range(4):
        before = len(seen)
        with ua.usage_scope(ua.UsageScope(drive_root=tmp_path / "task", task_id="probe")):
            _send([{"role": "user", "content": "task"}])
        sends.append(len(seen) - before)
        learned.append(_learned(tmp_path))
    assert sends == [3, 1, 1, 1] and all(learned) and seen[-1] == (False, 1), (sends, seen)


# --- The third review wave on #4770 (r4): Astra's r3 probes and the seats' notes ----------------------------------


@pytest.mark.parametrize("usage,repaired", [
    ({"prompt_tokens": 10, "completion_tokens": 0, "reasoning_tokens": 4}, False),
    ({"prompt_tokens": 10, "completion_tokens": 0, "completion_tokens_details": {"reasoning_tokens": 4}}, False),
    ({"reasoning_tokens": 0, "completion_tokens_details": {"reasoning_tokens": 4}}, False),
    ({"completion_tokens_details": {"reasoning_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 4}}, False),
    ({"is_byok": True, "cost_details": {"upstream_inference_cost": 0.19}}, False),
    ({"cost": 0.19, "total_cost_usd": 0.23}, False),
    ({"prompt_tokens": 10, "completion_tokens": 0}, True),
], ids=["reasoning tokens", "reasoning in its details", "a zero above a positive detail",
        "a zero detail beside a positive one", "an upstream BYOK price", "two prices that disagree",
        "input alone"])
def test_counted_reasoning_or_a_declared_cost_is_output_and_earns_no_second_send(
        tmp_path, monkeypatch, install_http, data_root, usage, repaired):  # noqa: F811
    """A refused first answer whose usage counts reasoning (any positive count, top level or in either details
    mapping, whichever a report would show: Astra, r4 section 2, ``errors-head.log:4``), an upstream BYOK price, or two positive prices that disagree
    (``_usage_response._refusal_price``) shows the model worked: no second send, as the target sends once; usage that
    counts input alone still gets the repair (Astra, r3 A1, ``edge-head-final.log:4``)."""
    rows = _first_request(tmp_path, monkeypatch)
    posts = _v1_replies(install_http, monkeypatch, lambda n: httpx.Response(
        500, json={"error": {"code": 500, "message": "worker stopped"}, "usage": usage}) if n == 1 else None)
    if repaired:
        message, _usage = _send(rows)
        assert len(posts) == 2 and message["content"] == "ok"
    else:
        with pytest.raises(Exception) as refused:
            _send(rows)
        assert len(posts) == 1 and _status_of(refused.value) == 500 and not local_role_order._records


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_an_answer_that_finished_with_an_error_is_no_success_of_the_alternating_copy(
        tmp_path, monkeypatch, install_http, data_root, asynchronous):  # noqa: F811
    """An HTTP 200 answering the alternating copy whose choice finished with ``error`` (no top-level error object) is
    no success (``_usage_response.failed_chat_completion``, as Main reads it): no record, and since it carries partial
    output it goes out as the second send's failure with that send's receipt and no same-request repeat; the route's
    next call is sent the ordinary copy (Astra, r3 A3, ``edge-head-final.log:7``, ``followup.log:4``)."""
    from ouroboros.loop_llm_call import classify_llm_exception
    from tests.test_physical_candidate_capture import _final_rows

    rows = _first_request(tmp_path, monkeypatch)
    partial = _chat_completion("partial result").json()
    partial["choices"][0]["finish_reason"] = "error"
    posts = _v1_replies(install_http, monkeypatch, lambda n: httpx.Response(400, json=ROLES) if n == 1 else
                        httpx.Response(200, json=partial) if n == 2 else None)
    with ua.usage_scope(_scope(data_root)), pytest.raises(Exception) as caught:
        _send(rows, asynchronous=asynchronous)
    attempts = [row["attempt_id"] for row in _final_rows(data_root)]
    assert len(posts) == len(attempts) == 2 and not local_role_order._records
    assert caught.value.physical_attempt_capture.attempt_id == attempts[1]
    assert classify_llm_exception(caught.value).retry_same_request is False
    _send(rows, asynchronous=asynchronous)
    assert len(posts) == 3 and _users(posts[2]) == _users(posts[0])


def test_a_provisional_write_never_replaces_a_confirmed_record_and_a_confirmed_one_keeps_its_term(
        monkeypatch, install_http, data_root):  # noqa: F811
    """The record's transition is one locked step: a 5xx repair that read no record, paused, and wrote after a 4xx
    repair of the same route confirmed it, leaves the record confirmed, and the next call sends once (Astra, r3 A5,
    ``edge-head-final.log:17``: her pause stands where the read was); a later provisional pair on a confirmed record
    keeps its term (no renewal)."""
    import sys
    import threading

    read, release, record = threading.Event(), threading.Event(), local_role_order._record

    def paused(key):
        value = record(key)
        if sys._getframe(1).f_code.co_name == "remember_alternating" and threading.current_thread().name == "weak":
            read.set()
            assert release.wait(12)
        return value

    monkeypatch.setattr(local_role_order, "_record", paused)
    posts = _v1_replies(install_http, monkeypatch, lambda n: httpx.Response(
        500 if "one" in str(posts[-1]["messages"][0]["content"]) else 400, json=ROLES) if _users(posts[-1]) > 1 else None)
    weak = threading.Thread(target=lambda: _send([{"role": "user", "content": "one"}]), name="weak")
    weak.start()
    try:
        while weak.is_alive() and not read.wait(0.05):  # the old step paused between its read and its write
            pass
        _send([{"role": "user", "content": "two"}])
    finally:
        release.set()
        weak.join(12)
    assert not weak.is_alive() and [confirmed for _expiry, confirmed in local_role_order._records.values()] == [True]
    before = len(posts)
    _send([{"role": "user", "content": "three"}])
    assert len(posts) - before == 1
    (key, (expiry, _confirmed)), = local_role_order._records.items()
    target = {"local_dispatch_base_url": key[1], "resolved_model": key[2]}
    local_role_order.remember_alternating(target, key[0], _Refused(500))
    assert local_role_order._records[key] == (expiry, True)


def test_a_route_without_a_record_costs_no_alternation_and_a_write_drops_expired_records(
        monkeypatch, install_http, data_root):  # noqa: F811
    """An accepted ordinary send on a route that has no record (a public address, twelve other routes' records expired)
    builds no alternating copy: ``ordinary_accepted`` checks the exact key first; the next write of a record drops the
    expired ones (Astra, r3 A9, ``followup.log:6``; Neon N-2)."""
    from types import SimpleNamespace

    clock = [1000.0]
    monkeypatch.setattr(local_role_order, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    for index in range(12):
        local_role_order.remember_alternating({"base_url": V1, "resolved_model": f"test-{index}"}, "/v1")
    clock[0] += 601
    walks, alternating = [], local_role_order.alternating_turns
    monkeypatch.setattr(local_role_order, "alternating_turns", lambda rows: walks.append(len(rows)) or alternating(rows))
    install_http(lambda request: _chat_completion("public answer") if request.url.path.endswith("/chat/completions")
                 else LlamaCppHTTP()(request))
    _compatible_target(monkeypatch, "https://compat.invalid/v1")
    with ua.usage_scope(_scope(data_root)):
        message, _usage = _send([{"role": "user", "content": "one"}, {"role": "user", "content": "two"}])
    assert message["content"] == "public answer" and walks == []
    local_role_order.remember_alternating({"base_url": V1, "resolved_model": "fresh"}, "/v1")
    assert [key[2] for key in local_role_order._records] == ["fresh"]


@pytest.mark.parametrize("source,posts", [("", 2), (None, 2), ("go_template", 1)], ids=["empty", "missing", "a Go one"])
def test_an_empty_template_source_is_no_name_and_gets_the_repair(monkeypatch, install_http, data_root, source,
                                                                 posts):  # noqa: F811
    """Native Ollama's ``template_source`` that is an empty string names nothing, as a missing one: a strict model's
    refusal gets its repair; only a non-empty name other than the GGUF one closes it (Astra, r3 A8,
    ``edge-head-final.log:16``)."""
    class Shown(OllamaHTTP):
        def __call__(self, request):
            answer = super().__call__(request)
            if request.url.path == "/api/show" and source is not None:
                return httpx.Response(200, json={**answer.json(), "template_source": source})
            return answer

    server = Shown(reply=lambda body: httpx.Response(400, json={"error": "refused roles"}) if _users(body) > 1
                   else completed())
    install_http(server)
    _compatible_target(monkeypatch, OLLAMA)
    if posts == 2:
        _send([{"role": "user", "content": "task"}])
    else:
        with pytest.raises(Exception):
            _send([{"role": "user", "content": "task"}])
    assert len(server.posts) == posts


@pytest.mark.parametrize("drift", [False, True], ids=["strict server", "a changed name after admission"])
def test_a_named_participant_is_never_joined_away_and_a_changed_name_stops_the_forced_final(
        monkeypatch, tmp_path, install_http, drift):  # noqa: F811
    """Two adjacent user turns are joined only when neither names a participant the join would lose (or both name the
    same one): ``owner_A``'s turn keeps its own row behind a bridge, so the alternating send still names it; the forced
    final's clock-free identity then sees a changed name again, and ``owner_B`` after admission stops before the first
    POST, as on the target (Astra, r3 A6, ``admission-head.log:6``, ``admission-base.log:8``)."""
    import queue

    from ouroboros import loop_forced_finalization as forced, task_pacing
    from ouroboros.loop_llm_call import call_llm_with_retry
    from tests._openai_sse import streamed_reply
    from tests.test_send_clock import MOSCOW, _forced_predicate
    from tests.test_wrapup_real_send_parity import _TOOLS

    named = {"role": "user", "content": "Owner words", "name": "owner_A"}
    assert alternating_turns([{"role": "user", "content": "a"}, named])[0] == [
        {"role": "user", "content": "a"}, TURN_BRIDGE, named]
    seen = []

    def server(request):
        if request.method != "POST" or request.url.path != "/v1/chat/completions":
            return LlamaCppHTTP()(request)
        body = json.loads(request.content)
        accept = drift or _users(body) == 1 or any(row == TURN_BRIDGE for row in body["messages"])
        seen.append((200 if accept else 400, [row["name"] for row in body["messages"] if row.get("name")]))
        return streamed_reply() if accept else httpx.Response(400, json=ROLES)

    install_http(server)
    _compatible_target(monkeypatch, V1)
    rows = [{"role": "system", "content": "policy"}, {"role": "user", "content": "wrap up"}, dict(named)]
    client, model = LLMClient(api_key="unused"), "openai-compatible::mock-model"
    (tmp_path / "logs").mkdir()
    with ua.usage_scope(ua.UsageScope(drive_root=tmp_path, task_id="forced", root_task_id="forced")):
        with sc.MainSendClock(MOSCOW).bound():
            admitted = task_pacing.prospective_wrapup_attempt_request(
                llm=client, messages=copy.deepcopy(rows), model=model, reasoning_effort="high", tools=_TOOLS)
        if drift:
            rows[-1]["name"] = "owner_B"
        call = lambda: call_llm_with_retry(  # noqa: E731
            client, copy.deepcopy(rows), model, _TOOLS, "high", 1, tmp_path / "logs", "forced", 1, queue.Queue(), {},
            initial_messages=copy.deepcopy(rows), send_clock_policy=MOSCOW,
            candidate_predicate=_forced_predicate(forced, admitted))
        if drift:
            with pytest.raises(ua.PhysicalAttemptPreconditionFailed):
                call()
        else:
            message, _cost = call()
            assert message is not None
    assert seen == ([] if drift else [(400, ["owner_A"]), (200, ["owner_A"])]), seen


@pytest.mark.parametrize("status", [None, "400"], ids=["no status", "a status that is a word"])
def test_a_status_that_is_no_integer_is_no_refusal_and_raises_no_type_error(status):
    """An error body read as a refusal (``response_body_error``) whose status is missing or no integer is compared
    only after an integer check: no refusal of the template, never a ``TypeError`` (Opus N1, Fable, r3)."""
    error = RuntimeError("stub")
    error.status_code, error.response_body_error = status, True
    assert local_role_order.refused_before_generation(error) is False


@pytest.mark.parametrize("case", ["NDJSON frame with output", "one JSON document with output", "a 429 inside the frame",
                                  "a bare error frame"])
def test_native_ollamas_error_frame_keeps_its_cause_and_its_output(monkeypatch, install_http, data_root, case):  # noqa: F811
    """An HTTP 200 native Ollama frame with an error keeps what it carried: beside ``message.content`` and a positive
    ``eval_count`` (one JSON document or NDJSON) the answer began, and an ``error.code`` of another cause (429) names
    it; neither earns a second send, as the target ended the call at that frame. A bare error frame, before any
    output, still gets the repair (Astra, r3 A2, ``edge-head-final.log:8``)."""
    frame = {"a 429 inside the frame": {"error": {"code": 429, "message": "quota"}},
             "a bare error frame": {"error": "worker stopped"}}.get(case) or {
        "error": "worker stopped", "message": {"role": "assistant", "content": "I already answered"}, "eval_count": 4}
    stream = case.startswith("NDJSON")

    def reply(_body):
        if len(server.posts) > 1:
            return completed(message={"role": "assistant", "content": "second"})
        if stream:
            return httpx.Response(200, content=(json.dumps(frame) + "\n").encode(),
                                  headers={"content-type": "application/x-ndjson"})
        return httpx.Response(200, json=frame)

    server = OllamaHTTP(reply=reply, template_source="gguf_chat_template")
    install_http(server)
    _compatible_target(monkeypatch, OLLAMA)
    rows = [{"role": "user", "content": "task"}]
    with ua.usage_scope(_scope(data_root)):
        if case == "a bare error frame":
            message, _usage = _send(rows, stream=stream)
            assert message["content"] == "second" and len(server.posts) == 2
            return
        with pytest.raises(Exception):
            _send(rows, stream=stream)
    assert len(server.posts) == 1 and not local_role_order._records


@pytest.mark.parametrize("drift", [False, True], ids=["cold", "changed words after admission"])
@pytest.mark.parametrize("lane", ["/v1", "native Ollama"])
def test_a_childs_forced_final_without_a_clock_admits_the_alternating_copy(monkeypatch, tmp_path, install_http, lane,
                                                                            drift):  # noqa: F811
    """A child's forced final carries no clock line, yet on a cold strict route its admission accepts the alternating
    form of the admitted source, as Main's does: one refusal, then that copy, answered; changed words after admission
    still stop before the first POST (Astra, r3 A7, ``admission-head.log:4``, ``child-control.log:4``)."""
    import queue

    from ouroboros import loop_forced_finalization as forced, task_pacing
    from ouroboros.loop_llm_call import call_llm_with_retry
    from tests._openai_sse import streamed_reply
    from tests.test_send_clock import _forced_predicate
    from tests.test_wrapup_real_send_parity import _TOOLS

    statuses = []

    def answer(body):
        accept = _users(body) == 1
        statuses.append(200 if accept else 400)
        if lane == "/v1":
            return streamed_reply() if accept else httpx.Response(400, json=ROLES)
        return completed(message={"role": "assistant", "content": "ok"}) if accept else httpx.Response(
            400, json={"error": "conversation roles must alternate"})

    if lane == "/v1":
        install_http(lambda request: answer(json.loads(request.content)) if request.method == "POST"
                     and request.url.path == "/v1/chat/completions" else LlamaCppHTTP()(request))
    else:
        install_http(OllamaHTTP(reply=answer, template_source="gguf_chat_template"))
    _compatible_target(monkeypatch, V1 if lane == "/v1" else OLLAMA)
    rows = [{"role": "system", "content": "policy"}, {"role": "user", "content": "wrap up"},
            {"role": "user", "content": "the parent's words"}]
    client, model = LLMClient(api_key="unused"), "openai-compatible::mock-model"
    (tmp_path / "logs").mkdir()
    with ua.usage_scope(ua.UsageScope(drive_root=tmp_path, task_id="child", root_task_id="child")):
        admitted = task_pacing.prospective_wrapup_attempt_request(
            llm=client, messages=copy.deepcopy(rows), model=model, reasoning_effort="high", tools=_TOOLS)
        if drift:
            rows[-1]["content"] = "other words"
        call = lambda: call_llm_with_retry(  # noqa: E731
            client, copy.deepcopy(rows), model, _TOOLS, "high", 1, tmp_path / "logs", "child", 1, queue.Queue(), {},
            initial_messages=copy.deepcopy(rows), send_clock_policy=None,
            candidate_predicate=_forced_predicate(forced, admitted))
        if drift:
            with pytest.raises(ua.PhysicalAttemptPreconditionFailed):
                call()
        else:
            message, _cost = call()
            assert message is not None and message.get("content")
    assert statuses == ([] if drift else [400, 200]), statuses


def _png(pixel):
    import base64
    import struct
    import zlib

    def chunk(tag, data):
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", zlib.crc32(tag + data))
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack("!IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(b"\x00" + bytes(pixel))) + chunk(b"IEND", b""))
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}


def _text(value):
    return {"type": "text", "text": value}


_MOVES = {  # Astra r4, test_astra_r4_roles.py ``variants``: (admitted source, the rows sent after admission)
    "the photo moved to the next user turn": (
        [[_text("First caption"), _text(TURN_SEPARATOR), _png((0, 255, 0))], [_text("Second caption")]],
        [[_text("First caption")], [_png((0, 255, 0)), _text(TURN_SEPARATOR), _text("Second caption")]]),
    "changed words": ([[_text("Keep all words")]], [[_text("Different words")]]),
    "changed pixels": ([[_text("Description"), _png((0, 255, 0))]], [[_text("Description"), _png((255, 0, 0))]]),
}


@pytest.mark.parametrize("move", list(_MOVES))
@pytest.mark.parametrize("actor", ["main", "child"])
def test_a_forced_final_admits_only_the_exact_body_of_either_form_of_its_source(monkeypatch, tmp_path, install_http,
                                                                                 actor, move):  # noqa: F811
    """The forced final's admission compares the exact clock-free body with the two forms of the one admitted source
    (ordinary and alternating), never an order-blind reduction of it: a photo moved to another user turn renders after
    the second user marker of a real template, so it stops before any POST at Main and at a child, as changed words
    and changed pixels do (Astra, r4 section 2, ``photos-head.log:4``; the target stops it at both)."""
    import queue

    from ouroboros import loop_forced_finalization as forced, task_pacing
    from ouroboros.loop_llm_call import call_llm_with_retry
    from tests._openai_sse import streamed_reply
    from tests.test_send_clock import MOSCOW, _forced_predicate
    from tests.test_wrapup_real_send_parity import _TOOLS

    posts = []
    install_http(lambda request: (posts.append(request) or streamed_reply()) if request.method == "POST"
                 and request.url.path == "/v1/chat/completions" else LlamaCppHTTP()(request))
    _compatible_target(monkeypatch, V1)
    before, after = ([{"role": "system", "content": "policy"},
                      *({"role": "user", "content": parts} for parts in turns)] for turns in _MOVES[move])
    policy = MOSCOW if actor == "main" else None
    client, model = LLMClient(api_key="unused"), "openai-compatible::mock-model"
    (tmp_path / "logs").mkdir()
    with ua.usage_scope(ua.UsageScope(drive_root=tmp_path, task_id=actor, root_task_id=actor)):
        with sc.MainSendClock(policy).bound():
            admitted = task_pacing.prospective_wrapup_attempt_request(
                llm=client, messages=copy.deepcopy(before), model=model, reasoning_effort="high", tools=_TOOLS)
        with pytest.raises(ua.PhysicalAttemptPreconditionFailed):
            call_llm_with_retry(client, copy.deepcopy(after), model, _TOOLS, "high", 1, tmp_path / "logs", actor, 1,
                                queue.Queue(), {}, initial_messages=copy.deepcopy(after), send_clock_policy=policy,
                                candidate_predicate=_forced_predicate(forced, admitted))
    assert posts == []


@pytest.mark.parametrize("case", ["a 500 frame with output", "a 408 frame with output", "a 500 frame with output on the repair",
                                  "a quiet 429 frame"])
def test_a_native_error_frame_that_carries_output_is_a_started_answer_mains_loop_never_repeats(
        monkeypatch, install_http, data_root, tmp_path, case):  # noqa: F811
    """An HTTP 200 native Ollama frame with an integer error code beside ``message.content`` and a positive
    ``eval_count`` began its answer: its receipt says so before the repeat is classified, so the call ends as a
    started answer (``provider_outcome_unknown``, no same-request repeat) and Main's outer loop sends no second copy,
    as with a separate earlier output frame and as on the target; a frame without output keeps the adapter's status
    (Astra, r4 section 2, ``errors-head.log:10``, ``native-outer-wire.log:5,15``)."""
    import queue

    from ouroboros import loop_llm_call as loop
    from tests.test_wrapup_real_send_parity import _TOOLS

    code = {"a 408 frame with output": 408, "a quiet 429 frame": 429}.get(case, 500)
    frame = {"error": {"code": code, "message": "runner interrupted"}}
    if case != "a quiet 429 frame":
        frame.update(message={"role": "assistant", "content": "answer already began"}, eval_count=4)
    on_repair = case.endswith("on the repair")

    def reply(_body):
        if on_repair and len(server.posts) == 1:
            return httpx.Response(400, json={"error": "conversation roles must alternate"})
        if len(server.posts) > 1 + on_repair:
            return completed(message={"role": "assistant", "content": "replacement"})
        return httpx.Response(200, content=(json.dumps(frame) + "\n").encode(),
                              headers={"content-type": "application/x-ndjson"})

    server = OllamaHTTP(reply=reply, template_source="gguf_chat_template")
    install_http(server)
    _compatible_target(monkeypatch, OLLAMA)
    monkeypatch.setattr(loop, "_retry_backoff_sec", lambda *_args: 0)
    rows = [{"role": "system", "content": "Policy"}, {"role": "user", "content": "Task"}]
    (tmp_path / "logs").mkdir()
    usage = {}
    with ua.usage_scope(_scope(data_root)):
        if case == "a quiet 429 frame":
            with pytest.raises(Exception) as caught:
                _send(rows, stream=True)
            assert getattr(caught.value, "status_code", None) == 429 and len(server.posts) == 1
            return
        message, _cost = loop.call_llm_with_retry(
            LLMClient(api_key="unused"), copy.deepcopy(rows), "openai-compatible::mock-model", _TOOLS, "high", 2,
            tmp_path / "logs", "review", 1, queue.Queue(), usage, initial_messages=copy.deepcopy(rows),
            send_clock_policy=sc.SendClockPolicy())
    assert message is None and len(server.posts) == 1 + on_repair, len(server.posts)
    assert (usage.get("_last_llm_error_kind"), usage.get("_last_llm_retry_same_request")) == (
        "provider_outcome_unknown", False)


@pytest.mark.parametrize("case", ["a count, then a 500 frame", "a count, then a string error",
                                  "a count, a zero count, then the error", "input only, then the error"])
def test_a_positive_output_count_in_an_earlier_frame_is_a_started_answer(
        monkeypatch, install_http, data_root, tmp_path, case):  # noqa: F811
    """A frame with ``done=false`` and a positive ``eval_count`` but no text, thinking or tool call began the answer:
    a later separate error frame (a nested 500, a plain string error, or a zero count in between) still ends the call
    as a started answer, one POST with no same-request repeat and no record written, at the adapter and in Main's
    loop under one physical attempt; a frame that counted only input keeps its repair (Astra, r5 section 2,
    ``test_astra_r5_frames.py:17``, ``frames-head.log:14``, ``following-head.log:4``)."""
    import queue

    from ouroboros import loop_llm_call as loop
    from tests.test_wrapup_real_send_parity import _TOOLS

    empty = {"role": "assistant", "content": "", "thinking": "", "tool_calls": []}
    prior = {"done": False, "message": empty, "prompt_eval_count": 11, "eval_count": 0 if "input" in case else 4}
    zero = [{"done": False, "message": empty, "eval_count": 0}] if "zero" in case else []
    error = {"error": "runner interrupted"} if "string" in case else {"error": {"code": 500, "message": "interrupted"}}
    frames = b"".join(json.dumps(frame).encode() + b"\n" for frame in [prior, *zero, error])
    first = [0]

    def reply(_body):
        if len(server.posts) == first[0] + 1:
            return httpx.Response(200, content=frames, headers={"content-type": "application/x-ndjson"})
        return completed(message={"role": "assistant", "content": "replacement"})

    server = OllamaHTTP(reply=reply, template_source="gguf_chat_template")
    install_http(server)
    _compatible_target(monkeypatch, OLLAMA)
    monkeypatch.setattr(loop, "_retry_backoff_sec", lambda *_args: 0)
    rows = [{"role": "system", "content": "Policy"}, {"role": "user", "content": "Task"}]
    (tmp_path / "logs").mkdir()
    usage = {}
    with ua.usage_scope(_scope(data_root)):
        if "input" in case:
            assert _send(rows, stream=True)[0]["content"] == "replacement" and len(server.posts) == 2
            return
        with pytest.raises(Exception) as caught:
            _send(rows, stream=True)
        verdict = loop.classify_llm_exception(caught.value)
        assert (getattr(caught.value, "stream_receipt", {}) or {}).get("model_output_received") is True
        assert (verdict.kind, verdict.retry_same_request, len(server.posts)) == ("provider_outcome_unknown", False, 1)
        assert not local_role_order._records
        first[0] = len(server.posts)
        with ua.physical_attempt_limit(1):
            message, _cost = loop.call_llm_with_retry(
                LLMClient(api_key="unused"), copy.deepcopy(rows), "openai-compatible::mock-model", _TOOLS, "high", 2,
                tmp_path / "logs", "review", 1, queue.Queue(), usage, initial_messages=copy.deepcopy(rows),
                send_clock_policy=sc.SendClockPolicy())
    assert message is None and len(server.posts) == first[0] + 1 and not local_role_order._records
    assert (usage.get("_last_llm_error_kind"), usage.get("_last_llm_retry_same_request")) == (
        "provider_outcome_unknown", False)


@pytest.mark.parametrize("case", ["a count, then the stream ends", "a count, a zero count, then the stream ends",
                                  "text, then the stream ends", "a count, then a string error"])
def test_a_stream_ending_after_only_an_output_count_keeps_mains_recovery(
        monkeypatch, install_http, data_root, tmp_path, case):  # noqa: F811
    """A stream that ends with no ``done:true`` and no error frame after only a positive ``eval_count`` received
    output (its receipt says so and the same request is not repeated) but holds no partial reply to keep: Main's
    transport recovery still checks the route and asks anew, and the task gets its answer, as on the development
    branch. Text before the break, or a server's own error frame after the count, retains the started answer as
    before (Astra, r6 section 2, ``test_astra_r6_recovery.py:21``, ``recovery-final-tree.log:4``)."""
    from ouroboros import loop_llm_call as loop, loop_transport as transport
    from ouroboros.loop import run_llm_loop
    from ouroboros.tools.registry import ToolRegistry
    from tests.test_loop_transport_wait import _loop_kwargs

    empty = {"role": "assistant", "content": "", "thinking": "", "tool_calls": []}
    prior = ({"done": False, "message": {**empty, "content": "Part"}} if "text" in case else
             {"done": False, "message": empty, "prompt_eval_count": 11, "eval_count": 4})
    zero = [{"done": False, "message": empty, "eval_count": 0}] if "zero" in case else []
    error = [{"error": "runner interrupted"}] if "error" in case else []
    frames = b"".join(json.dumps(frame).encode() + b"\n" for frame in [prior, *zero, *error])
    first, recovers = [0], "count" in case and "error" not in case

    def reply(_body):
        if len(server.posts) == first[0] + 1:
            return httpx.Response(200, content=frames, headers={"content-type": "application/x-ndjson"})
        return completed(message={"role": "assistant", "content": "recovered"})

    server = OllamaHTTP(reply=reply, template_source="gguf_chat_template")
    install_http(server)
    _compatible_target(monkeypatch, OLLAMA)
    rows = [{"role": "system", "content": "Policy"}, {"role": "user", "content": "Task"}]
    with ua.usage_scope(_scope(data_root)):
        with pytest.raises(Exception) as caught:
            _send(rows, stream=True)
        verdict = loop.classify_llm_exception(caught.value)
        assert (getattr(caught.value, "stream_receipt", {}) or {}).get("model_output_received") is True
        assert bool(getattr(caught.value, "retain_partial_reply", False)) is not recovers
        assert (verdict.kind, verdict.retry_same_request, len(server.posts)) == ("provider_outcome_unknown", False, 1)
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "1")
    monkeypatch.setattr(transport, "interruptible_wait_sleep", lambda seconds, wake: False)
    monkeypatch.setattr(transport, "upstream_transport_reachable",
                        lambda *args, **kwargs: {"kind": "upstream_http", "status_code": 200})
    client = LLMClient(api_key="unused")
    monkeypatch.setattr(client, "default_model", lambda: "openai-compatible::mock-model")
    options = _loop_kwargs(tmp_path, ToolRegistry(repo_dir=data_root, drive_root=data_root), [], llm=client)
    options["messages"] = copy.deepcopy(rows)
    first[0] = len(server.posts)
    with ua.usage_scope(_scope(data_root)):
        result, _usage, _trace = run_llm_loop(**options)
    assert (result == "recovered", len(server.posts) - first[0]) == ((True, 2) if recovers else (False, 1))


@pytest.mark.parametrize("change", ["none", "the alternating copy's joined turns"])
@pytest.mark.parametrize("actor", ["main", "child"])
def test_a_named_go_template_admits_one_form_in_the_forced_final(monkeypatch, tmp_path, install_http, data_root,
                                                                  actor, change):  # noqa: F811
    """On native Ollama a named Go template joins turns itself and this lane never builds the alternating copy there:
    the forced final's lookahead admits only the ordinary form, so two user turns joined into one between lookahead and
    send read as drift and the canonical rows are re-read, at Main and at a child, as on the target (Astra, r5
    section 2, ``test_astra_r5_go.py:18``, ``go-head.log:4``, ``go-base.log:6``)."""
    from ouroboros import loop_forced_finalization as forced, task_pacing
    from tests.test_send_clock import _forced_ctx
    from tests.test_wrapup_real_send_parity import _TOOLS

    server = OllamaHTTP(reply=completed(message={"role": "assistant", "content": "ok"}), template_source="go_template")
    install_http(server)
    _compatible_target(monkeypatch, OLLAMA)
    rows = [{"role": "system", "content": "STABLE_SYSTEM"}, {"role": "user", "content": "FIRST"},
            {"role": "user", "content": "SECOND"}]
    sent = rows if change == "none" else [rows[0], {"role": "user", "content": "FIRST" + TURN_SEPARATOR + "SECOND"}]
    ctx, _ = _forced_ctx(LLMClient(api_key="unused"), tmp_path, "openai-compatible::mock-model")
    ctx.drive_logs.mkdir()
    ctx.drive_root, ctx.messages, ctx.tool_schemas = data_root, copy.deepcopy(rows), _TOOLS
    ctx.tools._ctx.task_metadata = {"delegation_role": "subagent"} if actor == "child" else {}
    with ua.usage_scope(_scope(data_root)):
        look, _prepared = task_pacing.prepared_wrapup_candidate(ctx, copy.deepcopy(rows), allow_server_web_search=False)
        assert forced._send_admitted_forced_candidate(ctx, copy.deepcopy(sent), look, "review") == "ok"
    events = []
    while not ctx.event_queue.empty():
        events.append(ctx.event_queue.get_nowait())
    users = [[row["content"] for row in post["messages"] if row["role"] == "user"
              and "Host clock at this" not in row["content"]] for post in server.posts]
    assert not getattr(look, "alternate_clock_free_sha256", None)
    assert users == [["FIRST", "SECOND"]]
    assert any("forced_candidate_drift" in str(event) for event in events) is (change != "none")


# What Settings › Models shows about such a route (``route_notes``), and a template that takes no tool exchange: S5.

SETTINGS = {"OUROBOROS_MODEL": "openai-compatible::mock-model", "OPENAI_COMPATIBLE_BASE_URL": V1,
            "OPENAI_COMPATIBLE_API_KEY": "test-only"}  # what ``_compatible_target`` saves for the /v1 lane
# A template without a tool role refuses any tool row, in any turn order (lmstudio's Mistral Small 3.2 copy says so).
TOOLLESS = {"error": {"code": 500, "message": "Only user, system and assistant roles are supported!",
                      "type": "server_error"}}
TYPED = {"error": {**TOOLLESS["error"], "code": 400, "type": "invalid_request_error"}}  # the same refusal as a 4xx
ANSWERED = {"choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]}
EXCHANGE = [{"role": "assistant", "content": "", "tool_calls": [CALLS[0]]},
            {"role": "tool", "tool_call_id": CALLS[0]["id"], "name": "get_value", "content": "42"}]


def _saved_route():
    """The saved /v1 route as the Models preview resolves it (``gateway.settings._active_main_route``)."""
    from ouroboros.gateway.settings import _active_main_route

    return _active_main_route(SETTINGS)


def _seen(notes):
    from ouroboros.deadline_utils import parse_deadline_ts

    return [(note["fact"], note["path"], note.get("source")) for note in notes
            if parse_deadline_ts(note["seen"]) is not None]


def test_the_models_preview_and_the_send_name_one_route(monkeypatch):
    """The send's route (``capability_route``) and the route the Models preview resolves from the same settings have
    one key; another model or address is another route, and the built-in model is named by the file it serves."""
    from ouroboros import local_model

    target = _compatible_target(monkeypatch, V1)
    route = _saved_route()
    key = local_role_order.fact_key(target["capability_route"])
    assert key and key == local_role_order.fact_key(route)
    assert local_role_order.fact_key({**route, "model": "openai-compatible::another"}) != key
    assert local_role_order.fact_key({**route, "base_url": "http://127.0.0.1:9/v1"}) != key
    served = {"model_path": "/models/one.gguf", "port": 1}
    monkeypatch.setattr(local_model, "get_manager", lambda: SimpleNamespace(serving_artifact=lambda: dict(served)))
    built_in = local_role_order.fact_key({"provider": "local", "use_local": True, "model": "any remote label"})
    assert built_in and built_in == local_role_order.fact_key({"provider": "local"})
    served["model_path"] = "/models/two.gguf"
    assert local_role_order.fact_key({"provider": "local"}) not in {"", built_in}


def test_a_rebuilt_route_keeps_a_dated_fact_until_its_ordinary_request_is_taken(tmp_path, monkeypatch, install_http,
                                                                                data_root):  # noqa: F811
    """The alternating copy's success leaves the saved route a dated fact (``turns``) that outlives the route's
    record and a restart (a file, read again); an ordinary copy of the shape a strict template refuses, taken by the
    route later, clears it; one without that shape proves nothing and leaves it. No send reads it."""
    rows = _first_request(tmp_path, monkeypatch)
    _strict_v1(install_http, monkeypatch, lambda n: (400, ROLES) if n == 1 else None)
    route = _saved_route()
    _main_send(rows)
    notes = local_role_order.route_notes(route)
    assert _seen(notes) == [("turns", "server", None)]
    local_role_order._records.clear()  # the ten minutes passed, or the app restarted
    assert local_role_order.route_notes(route) == notes
    assert local_role_order.route_notes({**route, "model": "openai-compatible::another"}) == []
    posts = _strict_v1(install_http, monkeypatch, lambda n: None)  # the person served a template that takes it
    with sc.MainSendClock(None).bound(), monkeypatch.context() as one:  # no clock, no pages: one user turn
        one.setattr(local_request_pages, "pages_allowed", lambda _strict: False)
        LLMClient().chat(copy.deepcopy(rows), "openai-compatible::mock-model", tools=TOOLS, reasoning_effort="high",
                         max_tokens=64, no_proxy=True)
    assert len(posts) == 1 and local_role_order.route_notes(route) == notes  # one user turn: no proof either way
    _main_send(rows)
    assert len(posts) == 2 and local_role_order.route_notes(route) == [] and not local_role_order._records


def test_a_rebuilt_route_keeps_its_fact_only_where_its_record_is_confirmed(tmp_path, monkeypatch, install_http,
                                                                            data_root):  # noqa: F811
    """The dated fact is written at the record's confirming transitions alone (``remember_alternating``): a 5xx the
    alternating copy answered once leaves a provisional record and no fact; the same pair met again within its term
    confirms the record, and the fact is written then. The fact never reads the record."""
    rows = _first_request(tmp_path, monkeypatch)
    refused = {"error": {"code": 500, "message": "conversation roles must alternate", "type": "server_error"}}
    posts = _strict_v1(install_http, monkeypatch, lambda n: (500, refused) if n in (1, 3) else None)
    route = _saved_route()
    _main_send(rows)
    assert len(posts) == 2 and local_role_order.route_notes(route) == []
    assert [confirmed for _expiry, confirmed in local_role_order._records.values()] == [False]
    _main_send(rows)
    assert len(posts) == 4 and _seen(local_role_order.route_notes(route)) == [("turns", "server", None)]
    assert [confirmed for _expiry, confirmed in local_role_order._records.values()] == [True]


@pytest.mark.parametrize("case", ["a tool exchange", "a tool exchange, 5xx", "no tool exchange", "an image",
                                  "the copy past the window"])
def test_a_tool_exchange_refused_in_both_copies_is_typed_and_kept(tmp_path, monkeypatch, install_http, data_root,
                                                                  case):  # noqa: F811
    """Both copies refused with a typed 4xx before generation while they carry a tool call and its result in text
    only: the server's own first refusal goes out typed (``tool_exchange_refused``: not repeated, its words), and the
    route keeps a dated ``tools`` fact a later taken exchange clears. A 5xx pair is ambiguous (a runner's crash answers
    alike): it keeps its class and repeats, typed only where the call ends with it (``loop_llm_call``). Without a tool
    exchange, with an image in the copy, or with the second refusal past the window, nothing is typed or kept and the
    refusal goes out as before."""
    import openai

    from ouroboros.loop_llm_call import classify_llm_exception

    rows = _first_request(tmp_path, monkeypatch) + (EXCHANGE if case != "no tool exchange" else [])
    if case == "an image":
        rows.append({"role": "user", "content": [{"type": "text", "text": WORDS}, IMAGE]})
    posts = _strict_v1(install_http, monkeypatch, lambda n: (400, SIZE) if case == "the copy past the window" and n > 1
                       else (400, TYPED) if case == "a tool exchange" else (500, TOOLLESS))
    with pytest.raises(openai.APIStatusError) as refused:
        _main_send(rows)
    typed = case == "a tool exchange"
    assert len(posts) == 2 and bool(getattr(refused.value, "tool_exchange_refused", False)) is typed
    assert _seen(local_role_order.route_notes(_saved_route())) == ([("tools", "server", "refusal")] if typed else [])
    said = classify_llm_exception(refused.value)
    if typed:
        assert (said.kind, said.retry_same_request, said.provider_code) == ("bad_request", False, "tool_exchange_refused")
        assert refused.value.status_code == 400 and "Only user" in str(refused.value)  # the server's own answer
        _strict_v1(install_http, monkeypatch, lambda n: None)  # a build whose template takes the exchange
        _main_send(rows)
        assert local_role_order.route_notes(_saved_route()) == []
    else:
        assert said.provider_code != "tool_exchange_refused"
        assert callable(getattr(refused.value, "tool_exchange_settle", None)) is (case == "a tool exchange, 5xx")
        past = case == "the copy past the window"  # a 500 no cause names is repeated as before; a size refusal is not
        assert (said.kind, said.retry_same_request) == (("context_overflow", False) if past else ("provider_transient", True))


def test_native_ollama_types_a_refused_tool_exchange_and_names_its_kind_of_server(tmp_path, monkeypatch, install_http,
                                                                                    data_root):  # noqa: F811
    """Native Ollama serving a GGUF's Jinja template without a tool role refuses both copies once they carry a tool
    call and its result: the refusal goes out typed, the route keeps ``tools`` named by its kind of server (Ollama's
    own step differs: a model or tag whose capabilities include tools), and a later taken exchange clears it."""
    from ouroboros.loop_llm_call import classify_llm_exception

    takes = []

    def reply(body):
        if not takes and any(row.get("role") == "tool" for row in body["messages"]):
            return httpx.Response(500, json={"error": TOOLLESS["error"]["message"]})
        return completed()

    server = OllamaHTTP(reply=reply, template_source="gguf_chat_template")
    install_http(server)
    _compatible_target(monkeypatch, OLLAMA)
    route = {**_saved_route(), "base_url": OLLAMA}
    rows = _first_request(tmp_path, monkeypatch) + EXCHANGE
    with pytest.raises(Exception) as refused:
        _main_send(rows)
    assert len(server.posts) == 2 and not getattr(refused.value, "tool_exchange_refused", False)
    assert classify_llm_exception(refused.value).retry_same_request and local_role_order.route_notes(route) == []
    refused.value.tool_exchange_settle()  # the call ended with it standing (``loop_llm_call``)
    assert _seen(local_role_order.route_notes(route)) == [("tools", "ollama", "refusal")]
    takes.append(True)
    _main_send(rows)
    assert len(server.posts) == 3 and local_role_order.route_notes(route) == []


@pytest.mark.parametrize("answer", [
    {"error": {"code": 429, "message": "busy", "type": "server_error"}},
    {"id": "x", "object": "chat.completion", "created": 1, "model": "mock-model",
     "choices": [{"index": 0, "finish_reason": "error", "message": {"role": "assistant", "content": ""}}]},
], ids=["an error body", "an error finish"])
def test_an_http_200_that_carries_an_error_clears_no_fact(tmp_path, monkeypatch, install_http, data_root,
                                                          answer):  # noqa: F811
    """Only an answer the body-error check accepts disproves a route's facts (``note_accepted``, as
    ``ordinary_accepted``): an HTTP 200 whose body is an error, or whose finish is ``error``, read nothing."""
    rows = _first_request(tmp_path, monkeypatch)
    _strict_v1(install_http, monkeypatch, lambda n: (400, TYPED))
    with pytest.raises(Exception):
        _main_send(rows + EXCHANGE)  # both copies refused: the ``tools`` fact
    _strict_v1(install_http, monkeypatch, lambda n: (400, ROLES) if n == 1 else None)
    _main_send(rows)  # the alternating copy taken: the ``turns`` fact
    held = sorted(_seen(local_role_order.route_notes(_saved_route())))
    assert held == [("tools", "server", "refusal"), ("turns", "server", None)]
    local_role_order._records.clear()  # the ordinary copy goes first again
    posts = _strict_v1(install_http, monkeypatch, lambda n: (200, answer))
    try:
        _main_send(rows + EXCHANGE)
    except Exception:
        pass
    assert posts and posts[0]["tools"] and sorted(_seen(local_role_order.route_notes(_saved_route()))) == held


def _call_with_retry(tmp_path, data_root, rows):  # noqa: F811
    """The round's own call with its retries (``loop_llm_call.call_llm_with_retry``): its answer and usage."""
    import queue

    from ouroboros import loop_llm_call

    (tmp_path / "logs").mkdir(exist_ok=True)
    usage = {}
    with ua.usage_scope(ua.UsageScope(drive_root=data_root, task_id="t", root_task_id="t")):
        message, _ = loop_llm_call.call_llm_with_retry(
            LLMClient(api_key="unused"), copy.deepcopy(rows), "openai-compatible::mock-model", TOOLS, "high", 3,
            tmp_path / "logs", "t", 1, queue.Queue(), usage, send_clock_policy=POLICY)
    return message, usage


def test_two_transient_5xx_of_a_tool_exchange_are_repeated_as_before(tmp_path, monkeypatch, install_http,
                                                                     data_root):  # noqa: F811
    """A request carrying a tool exchange meets 500, 500, then the runner answers: the call repeats as on the
    development branch and gets its answer by the third POST; nothing is typed and no ``tools`` fact is kept."""
    from ouroboros import loop_llm_call

    monkeypatch.setattr(loop_llm_call, "_retry_backoff_sec", lambda *_args: 0)
    from tests._openai_sse import streamed_reply

    crash, posts = {"error": {"code": 500, "type": "server_error", "message": "server runner has stopped"}}, []

    def server(request):
        if request.method == "POST" and request.url.path.endswith("/chat/completions"):
            posts.append(json.loads(request.content))
            return httpx.Response(500, json=crash) if len(posts) <= 2 else streamed_reply()
        return LlamaCppHTTP()(request)

    install_http(server)
    _compatible_target(monkeypatch, V1)
    message, usage = _call_with_retry(tmp_path, data_root, _first_request(tmp_path, monkeypatch) + EXCHANGE)
    assert len(posts) == 3 and posts[-1]["stream"] and message["content"]
    assert usage.get("_last_llm_provider_code") != "tool_exchange_refused"
    assert local_role_order.route_notes(_saved_route()) == []


def test_a_route_that_keeps_refusing_a_tool_exchange_ends_in_its_words_once(tmp_path, monkeypatch, install_http,
                                                                            data_root):  # noqa: F811
    """The same 5xx pair standing at the call's end: its class and repeats as before, then the turn's words and the
    route's ``tools`` fact, once."""
    from ouroboros import loop_llm_call
    from ouroboros.loop_transport import provider_recovery_hint

    monkeypatch.setattr(loop_llm_call, "_retry_backoff_sec", lambda *_args: 0)
    posts = _strict_v1(install_http, monkeypatch, lambda n: (500, TOOLLESS))
    message, usage = _call_with_retry(tmp_path, data_root, _first_request(tmp_path, monkeypatch) + EXCHANGE)
    assert message is None and len(posts) > 2 and len(posts) % 2 == 0, "repeated as before, each time in both copies"
    assert usage["_last_llm_error_kind"] == "provider_transient"
    assert usage["_last_llm_provider_code"] == "tool_exchange_refused"
    assert provider_recovery_hint(usage) == local_role_order.TOOL_EXCHANGE_WORDS
    assert _seen(local_role_order.route_notes(_saved_route())) == [("tools", "server", "refusal")]


@pytest.mark.parametrize("later", [None, 401])
@pytest.mark.parametrize("status", [400, 500])
def test_a_turn_ended_by_a_refused_tool_exchange_quotes_the_server_and_then_explains(
        tmp_path, monkeypatch, install_http, data_root, status, later):  # noqa: F811
    """Astra (S5 r2, 3): a whole turn on a strict real template that refuses the conversation with its tool exchange
    until the call ends: the reply and the terminal notice quote the server and then give the same explanation for
    the final 5xx as for the 400; a later different cause (a 401 on the last sends) keeps its own words."""
    import queue

    from ouroboros import loop, loop_llm_call
    from ouroboros.tools.registry import ToolRegistry

    server = _V1(STRICT, status)
    install_http(lambda request: (httpx.Response(later, json={"error": {"code": later, "message": "Invalid API key",
                                                                        "type": "authentication_error"}})
                                  if later and request.url.path == "/v1/chat/completions" and len(server.answers) >= 2
                                  else server(request)))
    _compatible_target(monkeypatch, V1)
    monkeypatch.setenv("OUROBOROS_MODEL", "openai-compatible::mock-model")
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "")
    monkeypatch.setattr(loop_llm_call, "_retry_backoff_sec", lambda *_args: 0)
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    registry._ctx.is_direct_chat = registry._ctx.exact_model_route = True
    registry._ctx.task_model_override = "openai-compatible::mock-model"
    call = {"id": "work-1", "type": "function", "function": {"name": "get_value", "arguments": "{}"}}
    rows = [{"role": "system", "content": "System"}, {"role": "user", "content": "First"},
            {"role": "user", "content": "Continue"}, {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "work-1", "name": "get_value", "content": "42"}]
    with ua.usage_scope(ua.UsageScope(drive_root=data_root, task_id="t", root_task_id="t", global_limit_usd=100)):
        answer, usage, _trace = loop.run_llm_loop(rows, registry, LLMClient(api_key="unused"), tmp_path,
                                                  lambda *_a, **_kw: None, queue.Queue(), task_id="t",
                                                  drive_root=tmp_path, event_queue=queue.Queue())
    said, words = server.answers[0][1], local_role_order.TOOL_EXCHANGE_WORDS.strip()
    for text in (answer, usage.get("terminal_provider_notice", "")):
        if later:
            assert words not in text and "Invalid API key" in text
        else:
            assert said in text and words in text and text.index(said) < text.index(words), text


PAIRED = """{{ bos_token }}{{ tools|tojson }}
{%- for m in messages if m.role == 'system' %}{{ m.content }}{% endfor -%}
{%- for pair in messages|rejectattr('role','equalto','system')|batch(2) %}
Question: {{ (pair|selectattr('role','equalto','user')|first).content }}
Answer: {% if pair|length == 2 %}{{ (pair|selectattr('role','equalto','assistant')|first).content }}{% endif %}
{% endfor %}"""  # Astra's (S5 r4, 5): two user turns side by side leave a pair without a question
XMLATTR = """{%- for t in tools or [] -%}<tool name="{{ t.function.name }}"{{ t.function.parameters.properties|xmlattr }} />
{%- endfor -%}{% for m in messages %}{{ m.role }} {{ m.content }}{% endfor %}"""  # Astra's (r4, 6): a filter's ValueError
REFUSING = """{% for m in messages %}{% if m.role == 'tool' %}{{ raise_exception('Only user, system and assistant roles are
supported!') }}{% endif %}{{ m.role }} {{ m.content }}{% endfor %}"""


@pytest.mark.parametrize("failing", ["the tokenizer, for a while", "the render, for a while", "the template, in both copies",
                                     "the ordinary form, not the alternating one", "a filter's ValueError"])
def test_on_the_built_in_model_only_the_formatters_own_refusal_is_typed(tmp_path, monkeypatch, data_root,
                                                                       failing):  # noqa: F811
    """Astra (S5 r2, 5; r3, 3.2; r4, 5 and 6), through the real ``measure_chat_input`` and real Jinja2 rendered as
    llama-cpp-python 0.3.38's ``Jinja2ChatFormatter`` renders (its own ``raise_exception`` passed to the template): a
    tokenizer, or the render itself, failing for a while (a ``MemoryError`` on both counts and the first send) keeps a
    send error's ordinary handling (``[500, 200]``, as the development branch); an ordinary form the template cannot
    render whose alternating form renders is sent alternating (#4770, as the development branch); a ``ValueError`` that
    is not the template's raise (``xmlattr`` on a parameter name with a space) is not typed; a template that calls its
    own ``raise_exception`` on both renderings is the refusal and is typed at once."""
    import queue
    import sys
    from types import ModuleType

    import openai

    from ouroboros import local_model_server, loop_llm_call

    def adapter(chat_formatter):  # the closure shape of llama-cpp-python's generic handler
        def handler(**kwargs):
            return chat_formatter(**kwargs)
        return handler

    form, package = ModuleType("llama_cpp.llama_chat_format"), ModuleType("llama_cpp")
    form.chat_formatter_to_chat_completion_handler = adapter
    package.__version__, package.llama_chat_format = "fixture", form
    monkeypatch.setitem(sys.modules, "llama_cpp", package)
    monkeypatch.setitem(sys.modules, form.__name__, form)
    pressure, source = [True], {"the template,": REFUSING, "the ordinary": PAIRED, "a filter's": XMLATTR}.get(
        " ".join(failing.split()[:2]))
    sandbox = source and pytest.importorskip("jinja2.sandbox")  # the Jinja cases only; the two others need none
    template = source and sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(source)

    def formatter(**kwargs):
        def raise_exception(message):  # llama_chat_format.py:267, the callback the template itself calls
            raise ValueError(message)
        if template is not None:
            return SimpleNamespace(prompt=template.render(messages=kwargs["messages"], tools=kwargs.get("tools"),
                                                          bos_token="<s>", raise_exception=raise_exception), added_special=True)
        if pressure[0] and failing.startswith("the render"):
            raise MemoryError("temporary allocation failure while joining the rendered prompt")
        return SimpleNamespace(prompt=json.dumps([kwargs.get("tools"), kwargs["messages"]]), added_special=True)

    def tokenize(_text, **_kw):
        if pressure[0] and failing.startswith("the tokenizer"):
            raise MemoryError("temporary allocation failure in tokenizer")
        return [1, 2, 3]

    model = SimpleNamespace(chat_handler=None, chat_format="example", _chat_handlers={"example": adapter(formatter)},
                            n_ctx=lambda: 65536, tokenize=tokenize)
    evidence = lambda **_kw: {"context_window": 65536, "confirmed": True, "process_id": 123,  # noqa: E731
                              "source": "published_server_arguments", "port": 1}
    monkeypatch.setenv("LOCAL_MODEL_PORT", "1")
    monkeypatch.setattr(local_model, "get_manager", lambda: SimpleNamespace(
        serving_context_evidence=evidence, serving_artifact=lambda: {"model_path": "/models/fixture.gguf", "port": 1},
        measure_prepared_input=lambda payload, **_kw: {**local_model_server.measure_chat_input(model, payload),
                                                       "process_id": 123}))
    posts = []

    def create(**payload):
        try:
            tokenize(formatter(messages=payload["messages"], tools=payload.get("tools")).prompt)
        except Exception as error:  # the server answers any formatter failure with a 500
            pressure[0] = False
            posts.append(500)
            response = httpx.Response(500, json={"error": {"code": 500, "message": str(error), "type": "server_error"}},
                                      request=httpx.Request("POST", "http://127.0.0.1:1/v1/chat/completions"))
            raise openai.InternalServerError(str(error), response=response, body=response.json()) from None
        posts.append(200)
        return _Response(text="recovered")

    client = LLMClient(api_key="unused")
    monkeypatch.setattr(client, "_get_local_client", lambda: SimpleNamespace(
        base_url="http://127.0.0.1:1/v1", chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    monkeypatch.setattr(loop_llm_call, "_retry_backoff_sec", lambda *_args: 0)
    (tmp_path / "logs").mkdir()
    usage, rows = {}, [{"role": "system", "content": "System"}, {"role": "user", "content": "First"}, *EXCHANGE]
    schemas = copy.deepcopy(TOOLS)
    if failing.startswith("the ordinary"):
        rows[2:] = [{"role": "user", "content": "Continue"}]
    if failing.startswith("a filter"):
        schemas[0]["function"]["parameters"] = {"type": "object", "properties": {"output path": {"type": "string"}}}
    with ua.usage_scope(_scope(data_root)):
        message, _cost = loop_llm_call.call_llm_with_retry(
            client, rows, "local-model", schemas, "high", 3, tmp_path / "logs", "t", 1, queue.Queue(), usage,
            use_local=True, send_clock_policy=POLICY, physical_context=_nano(65536), attempt_cap=2)
    if failing.endswith("for a while"):
        assert posts == [500, 200] and message["content"] == "recovered"
    elif failing.startswith("the ordinary"):
        assert posts == [200] and message["content"] == "recovered"
    elif failing.startswith("a filter"):
        assert posts == [500, 500] and message is None and usage.get("_last_llm_provider_code") != "tool_exchange_refused"
    else:
        assert posts == [500] and message is None and usage["_last_llm_provider_code"] == "tool_exchange_refused"


def _answered(status, body, base_url=V1):
    """The SDK's error for a server's own answer ``status`` with ``body``."""
    import openai

    request = httpx.Request("POST", base_url + "/chat/completions")
    return openai.APIStatusError(json.dumps(body), response=httpx.Response(status, json=body, request=request), body=body)


def _built_in_by(data_root, monkeypatch, refuses):  # noqa: F811
    """The built-in model whose formatter refuses what ``refuses(messages)`` names, at its count and at its send
    (a 500, as its server answers a formatter's exception), serving one file. ``(client, sent)``."""
    from ouroboros.local_model_server import input_fingerprint as fingerprint

    sent = []
    monkeypatch.setenv("LOCAL_MODEL_PORT", "1")
    evidence = lambda **_kw: {"context_window": 65_536, "confirmed": True, "process_id": 123,  # noqa: E731
                              "source": "published_server_arguments", "port": 1}

    def measure(payload, **_kw):
        if refuses(payload["messages"]):  # the template's own raise, as ``measure_chat_input`` names it
            return {"supported": False, "input_is_exact": False, "input_tokens": None, "reason": TEMPLATE_REFUSED}
        return {"supported": True, "input_is_exact": True, "input_tokens": 100, "context_window": 65_536,
                "process_id": 123, "native_input_sha256": fingerprint(payload), "output_limit_enforced": True,
                "reasoning_included_in_limit": True}

    def create(**candidate):
        if refuses(candidate["messages"]):
            raise _answered(500, TOOLLESS, "http://127.0.0.1:1/v1")
        sent.append(copy.deepcopy(candidate))
        return _Response(text="local")

    monkeypatch.setattr(local_model, "get_manager", lambda: SimpleNamespace(
        serving_context_evidence=evidence, measure_prepared_input=measure,
        serving_artifact=lambda: {"model_path": "/models/fixture.gguf", "port": 1}))
    client = LLMClient(api_key="unused")
    monkeypatch.setattr(client, "_get_local_client", lambda: SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=create))))
    return client, sent


def _tool_row(messages):
    return any(row.get("role") == "tool" for row in messages)


def _users_in_a_row(messages):
    roles = [row["role"] for row in messages if row["role"] == "user" or row["role"] == "assistant"
             and not row.get("tool_calls")]
    return any(a == b == "user" for a, b in zip(roles, roles[1:]))


@pytest.mark.parametrize("case", ["no tool role", "strict turn order"])
def test_the_built_in_model_types_a_refusal_only_after_both_its_counts_refused(tmp_path, monkeypatch, data_root, case):  # noqa: F811
    """The built-in model's formatter refused both counts and then the send, which carried a tool call and its result:
    the send's own refusal goes out typed and the file keeps the ``tools`` fact. A formatter that only refuses the turn
    order counts the alternating copy, which is sent: nothing is typed and the file keeps the ``turns`` fact."""
    import openai

    refuses = _tool_row if case == "no tool role" else _users_in_a_row
    client, sent = _built_in_by(data_root, monkeypatch, refuses)
    rows = _first_request(tmp_path, monkeypatch) + EXCHANGE
    with ua.usage_scope(_scope(data_root)), ua.bind_physical_attempt_context(_nano(65_536)), \
            sc.main_send_scope(POLICY, []):
        if case == "no tool role":
            with pytest.raises(openai.APIStatusError) as refused:
                client._chat_local(copy.deepcopy(rows), TOOLS, max_tokens=4096, tool_choice="auto")
            assert refused.value.tool_exchange_refused is True and not sent
        else:
            client._chat_local(copy.deepcopy(rows), TOOLS, max_tokens=4096, tool_choice="auto")
            assert len(sent) == 1 and not _users_in_a_row(sent[0]["messages"])
    facts = _seen(local_role_order.route_notes({"provider": "local", "use_local": True}))
    assert facts == ([("tools", "built_in", "refusal")] if case == "no tool role" else [("turns", "built_in", None)])


def test_the_display_facts_stay_bounded(data_root):  # noqa: F811
    """One row per route: the newest 64 are kept, and a row whose facts are past the GC retention is neither shown nor
    kept past the namespace's next write."""
    from ouroboros import capability_evidence as ce

    targets = [{"provider": "openai-compatible", "base_url": V1, "capability_route": {
        "provider": "openai-compatible", "model": f"openai-compatible::m{n}", "base_url": V1}} for n in range(70)]
    for target in targets:
        local_role_order._keep_fact(target, "turns", {})
    rows = ce._read(data_root)[local_role_order.ROUTE_FACTS]
    keys = [local_role_order.fact_key(target["capability_route"]) for target in targets]
    assert list(rows) == keys[-64:]
    old = keys[-1]
    with ce._store_transaction(data_root):
        data = ce._load(data_root)
        data[local_role_order.ROUTE_FACTS][old]["turns"]["seen"] = "2000-01-01T00:00:00+00:00"
        ce._save(data_root, data)
    assert local_role_order.route_notes(targets[-1]["capability_route"]) == []
    local_role_order._keep_fact(targets[0], "turns", {})
    assert old not in ce._read(data_root)[local_role_order.ROUTE_FACTS]


# The council's round-1 corrections (C6): clearing follows the fact's source, no rewrite of a fresh identical fact.

LOCAL_ROUTE = {"provider": "openai-compatible", "base_url": V1, "capability_route": {
    "provider": "openai-compatible", "model": "openai-compatible::fixture", "base_url": V1}}


@pytest.mark.parametrize("source", ["refusal", "server", "count"])
def test_an_answered_tool_exchange_clears_only_a_fact_a_refusal_made(data_root, source):  # noqa: F811
    """A `tools` fact a refusal made is disproved by the route answering a copy that carries the catalogue and a tool
    exchange; one a server statement or a measurement made is not (a template that drops the catalogue answers such a
    copy too): only its own kind of evidence or another served identity changes it. A copy whose catalogue was
    withheld proves nothing of the template either way."""
    local_role_order._keep_fact(LOCAL_ROUTE, "tools", {"source": source})
    route = LOCAL_ROUTE["capability_route"]
    assert _seen(local_role_order.route_notes(route)) == [("tools", "server", source)]
    rows = [{"role": "user", "content": "task"}, *EXCHANGE, {"role": "user", "content": "clock"}]
    local_role_order.note_accepted(LOCAL_ROUTE, {"messages": rows}, ANSWERED)
    assert _seen(local_role_order.route_notes(route)) == [("tools", "server", source)]
    local_role_order.note_accepted(LOCAL_ROUTE, {"messages": rows, "tools": TOOLS}, ANSWERED)
    assert _seen(local_role_order.route_notes(route)) == ([] if source == "refusal" else [("tools", "server", source)])


def test_a_weaker_kind_of_evidence_never_erases_a_stronger_one_written_meanwhile(data_root, monkeypatch):  # noqa: F811
    """Astra (S5 r1, 18): a task decides from its read that an answered exchange clears a ``tools`` fact a refusal
    made; another writes the server's own statement before that write takes the lock. The statement stays: the source
    is compared again under the same lock."""
    route = LOCAL_ROUTE["capability_route"]
    local_role_order._keep_fact(LOCAL_ROUTE, "tools", {"source": "refusal"})
    original = local_role_order._keep_fact

    def meanwhile(target, fact, value=None, **only):
        if fact == "tools" and value is None:
            original(target, fact, {"source": "server", "identity": "newer-file"})
        return original(target, fact, value, **only)

    monkeypatch.setattr(local_role_order, "_keep_fact", meanwhile)
    rows = [{"role": "user", "content": "task"}, *EXCHANGE, {"role": "user", "content": "clock"}]
    local_role_order.note_accepted(LOCAL_ROUTE, {"messages": rows, "tools": TOOLS}, ANSWERED)
    assert _seen(local_role_order.route_notes(route)) == [("tools", "server", "server")]


def test_an_identical_fresh_fact_takes_no_lock_and_keeps_its_date(data_root, monkeypatch):  # noqa: F811
    """Seeing the same fact again (same kind of server, same source) while its date is fresh writes nothing and takes
    no lock; a changed source, or the same fact past the refresh bound, is written."""
    from ouroboros import capability_evidence as ce

    taken, store = [], ce._store_transaction
    monkeypatch.setattr(ce, "_store_transaction", lambda root: (taken.append(root), store(root))[1])
    route = LOCAL_ROUTE["capability_route"]
    local_role_order._keep_fact(LOCAL_ROUTE, "tools", {"source": "refusal"})
    first = local_role_order.route_notes(route)
    local_role_order._keep_fact(LOCAL_ROUTE, "tools", {"source": "refusal"})
    assert len(taken) == 1 and local_role_order.route_notes(route) == first
    local_role_order._keep_fact(LOCAL_ROUTE, "tools", {"source": "server"})
    assert len(taken) == 2 and _seen(local_role_order.route_notes(route)) == [("tools", "server", "server")]
    from datetime import datetime, timedelta, timezone

    older = (datetime.now(timezone.utc) - timedelta(hours=13)).isoformat()  # past the 12-hour refresh, inside retention
    with store(data_root):
        data = ce._load(data_root)
        data[local_role_order.ROUTE_FACTS][local_role_order.fact_key(route)]["tools"]["seen"] = older
        ce._save(data_root, data)
    local_role_order._keep_fact(LOCAL_ROUTE, "tools", {"source": "server"})
    assert len(taken) == 3 and local_role_order.route_notes(route)[0]["seen"] > older


@pytest.mark.parametrize("status", [500, 400, 422])
def test_a_refused_tool_exchange_keeps_its_words_when_the_fallback_then_does_not_fit(main_call, monkeypatch,  # noqa: F811
                                                                                     install_http, status):
    """Astra (S5 r3, 3.3; r4, 9): Main is a local template that answers the conversation with its tool exchange, in both
    copies, with a 500 until the call ends, or with a 400 or 422; the Fallback is then skipped because the request does
    not fit its window. The reply and the terminal notice still quote the server and then explain, read from the
    deciding call's own record."""
    from dataclasses import replace

    from ouroboros.context_view_facts import FALLBACK_PRESEND_SIZE_KEY
    from tests._native_model_testing import _bounded_creates, _capacity_main, _run_denial_loop

    ctx, gateway, owner, events, *_ = main_call
    tools = _capacity_main(monkeypatch, ctx, owner, fallback_window=150_000)
    local = "openai-compatible::mock-model"
    for key, value in (("OUROBOROS_MODEL", local), ("OPENAI_COMPATIBLE_BASE_URL", V1),
                       ("OPENAI_COMPATIBLE_API_KEY", "fixture-only")):
        monkeypatch.setenv(key, value)
    ctx.context_fit_plan = replace(ctx.context_fit_plan, model=local, provider="openai-compatible", model_route={})
    tools._ctx.context_fit_plan, tools._ctx.task_model_override = ctx.context_fit_plan, local
    ctx.messages[:] = [*ctx.context_fit_plan.messages_for("max"), *copy.deepcopy(EXCHANGE)]
    _bounded_creates(monkeypatch, gateway, 0)
    server = install_http(_V1("{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant') }}",
                              status))  # both copies refused, as a template that reads no tool exchange in either
    text, usage, _trace = _run_denial_loop(ctx, tools, events)
    assert server.answers and (usage.get(FALLBACK_PRESEND_SIZE_KEY) or {}).get("skipped"), "the Fallback did not fit"
    said, words = server.answers[-1][1], local_role_order.TOOL_EXCHANGE_WORDS.strip()
    for shown in (text, usage.get("terminal_provider_notice", "")):
        assert said in shown and words in shown and shown.index(said) < shown.index(words), shown
