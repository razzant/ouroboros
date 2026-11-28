"""A local server reads the start of Main's request from its cache on the next turn.

llama.cpp and Ollama restore a hybrid model's state (Qwen3.5) only from checkpoints taken at message
boundaries. Main's leading system message used to end with the changing block (room, clock, task id,
counters), so every turn re-read the whole request (S18: 51-56 thousand tokens, 43-56 s on a 9B).
On a local route the send copy (``llm_messages.split_local_system_prefix``) is ONE system message of the
declared stable blocks and the changing block's head (``STABLE_HEAD_KEY``), then ONE ``[SYSTEM NOTICE]``
user message with the rest, verbatim, before the task; cloud routes keep their bytes. The real request
of two turns is built by ``context.build_llm_messages`` and sent through each local lane's own sender.
"""
from __future__ import annotations

import copy
import json
import pathlib
from types import SimpleNamespace

import pytest

from ouroboros.llm import LLMClient
from ouroboros.llm_messages import (
    HOST_CONTEXT_NOTICE_LOCAL, STABLE_HEAD_KEY, STABLE_PREFIX_BLOCKS_KEY, split_leading_system_prefix,
    split_local_system_prefix,
)
from tests._ollama import LlamaCppHTTP, OllamaHTTP, TOOLS, _compatible_target, install_http as install_http
from tests.test_nano_local_exact import _local_lane, _nano
from tests.test_physical_candidate_capture import _scope, data_root as _data_root

data_root = _data_root
TEMPLATE = pathlib.Path(__file__).parent / "fixtures" / "local_reasoning" / "llama-b12421-qwen35-9b-chat-template.jinja"
NOTICE = "[SYSTEM NOTICE]\n" + HOST_CONTEXT_NOTICE_LOCAL + "\n\n"
SAID = ("Привет!", "Сколько будет 17×23? Ответь одним числом.")


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    """pytest is not a worker: keep capability discovery and pricing off the network."""
    monkeypatch.setattr(LLMClient, "_SUPPORTED_PARAMS_FETCHED", True, raising=False)
    monkeypatch.setattr("ouroboros.pricing._fetch_live_rows", lambda *_a, **_kw: {})


def _turns(tmp_path, monkeypatch):
    """Two real Main requests of one installation: what a turn changes (clock, task id, room, a counter) differs."""
    from ouroboros import context
    from tests._memory_inventory_shared import append, msg
    from tests.test_cache_optimization import _make_env_and_memory

    env, memory = _make_env_and_memory(tmp_path)
    monkeypatch.setattr(context, "build_health_invariants", lambda *_a, **_kw: "")
    monkeypatch.setattr(context, "_record_memory_view", lambda *_a, **_kw: {})
    monkeypatch.setattr("ouroboros.context_runtime_facts.disk_view", lambda *_a, **_kw: {})
    monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", "max")
    evidence = SimpleNamespace(route_fp="local-prefix", status="asserted", stale=False, window_tokens=1_000_000)
    turns = []
    for number, (when, said) in enumerate(zip(("2026-11-28T18:47:40Z", "2026-11-28T18:52:10Z"), SAID), start=1):
        append(memory.drive_root / "logs" / "chat.jsonl", msg(when.replace("Z", "+00:00"), said,
                                                               client_message_id=f"m{number}"))
        monkeypatch.setattr(context, "utc_now_iso", lambda when=when: when)
        monkeypatch.setattr(context, "_queue_context_fact", lambda _task, number=number: {"note": f"{number} queued."})
        task = {"id": f"turn-{number}", "type": "task", "chat_id": 1, "text": said}
        messages, _ = context.build_llm_messages(env, memory, task, tool_schemas=TOOLS, route_resolver=lambda *_a, **_kw: (
            {"model": "fixture", "provider": "test"}, evidence))
        turns.append(messages)
    return turns


def _text(content):
    return content if isinstance(content, str) else "".join(block["text"] for block in content)


def _assert_local_layout(canonical, wire, said):
    """One system message first; the notice next; everything the canonical system said, in order, verbatim."""
    roles = [row["role"] for row in wire]
    assert roles.count("system") == 1 and roles[:2] == ["system", "user"], roles
    stable = [block["text"] for block in canonical[0]["content"][:canonical[0][STABLE_PREFIX_BLOCKS_KEY]]]
    changing = canonical[0]["content"][-1]
    head = changing["text"][:changing[STABLE_HEAD_KEY]["chars"]]
    system, notice = _text(wire[0]["content"]), _text(wire[1]["content"])
    position = 0
    for text in (*stable, head):
        position = system.index(text, position) + len(text)
    assert system.endswith(head) and notice == NOTICE + changing["text"][len(head):]
    assert notice[len(NOTICE):].startswith("## This room (")
    assert said in _text(wire[-1]["content"]) and wire[-1]["role"] == "user"


def test_two_turns_keep_the_leading_system_byte_identical_on_every_local_lane(tmp_path, monkeypatch, install_http,
                                                                               data_root):
    """A turn's clock, task id, room and counter change only what follows the leading system message:
    on base the changing block sat inside it and every turn sent a different ``messages[0]``."""
    turns = _turns(tmp_path, monkeypatch)
    canonical = [rows[0]["content"][-1]["text"] for rows in turns]
    assert canonical[0] != canonical[1] and SAID[1] in canonical[1].partition("## This room (")[2]
    assert "turn-2" in canonical[1] and "2 queued." in canonical[1] and "18:52:10" in canonical[1]

    llama = LlamaCppHTTP()
    bodies = []

    def server(request):
        if request.method == "POST" and request.url.path == "/v1/chat/completions":
            bodies.append(json.loads(request.content))
        return llama(request)

    install_http(server)
    _compatible_target(monkeypatch, "http://127.0.0.1:18080/v1")
    client = LLMClient()
    usages = [client.chat(copy.deepcopy(rows), "openai-compatible::mock-model", tools=TOOLS, reasoning_effort="high",
                          max_tokens=64, no_proxy=True)[1] for rows in turns]

    ollama = OllamaHTTP()
    install_http(ollama)
    _compatible_target(monkeypatch, "http://127.0.0.1:11434/v1")
    for rows in turns:
        client.chat(copy.deepcopy(rows), "openai-compatible::mock-model", tools=TOOLS, reasoning_effort="high",
                    max_tokens=64, no_proxy=True)

    lane = _local_lane(data_root, monkeypatch)
    from ouroboros import send_clock as sc, usage_accounting as ua
    for rows in turns:
        with ua.usage_scope(_scope(data_root)), ua.bind_physical_attempt_context(_nano(16_384)), \
                sc.MainSendClock(None).bound():
            lane["client"]._chat_local(copy.deepcopy(rows), None, max_tokens=4096, tool_choice="auto")

    lanes = (("llama.cpp /v1", [body["messages"] for body in bodies]),
             ("Ollama /api/chat", [body["messages"] for body in ollama.posts]),
             ("built-in", [body["messages"] for body in lane["sent"]]))
    for name, wires in lanes:
        assert len(wires) == 2, name
        first, second = (json.dumps(wire[0], ensure_ascii=False, sort_keys=True) for wire in wires)
        assert first == second, f"{name}: messages[0] changed between turns"
    for name, wires in lanes:
        for rows, wire, said in zip(turns, wires, SAID):
            _assert_local_layout(rows, wire, said)
        assert wires[0][1] != wires[1][1], name  # the room and facts moved, they did not vanish
    assert [usage["wire_layout"] for usage in usages] == [{"local_stable_prefix": True, "moved_blocks": 1}] * 2


def test_cloud_routes_send_the_bytes_they_sent_before_the_head_declaration(tmp_path, monkeypatch, subtests):
    """The only canonical change is the changing block's ``STABLE_HEAD_KEY``; no cloud payload may depend on it,
    and a compatible connection to a public host is not a local server."""
    from ouroboros.llm_claudexor import _request

    rows = _turns(tmp_path, monkeypatch)[1]
    assert STABLE_HEAD_KEY in rows[0]["content"][-1]
    plain = copy.deepcopy(rows)
    plain[0]["content"][-1].pop(STABLE_HEAD_KEY)
    routes = [("openai/gpt-6-sol", {"OPENROUTER_API_KEY": "unused"}),
              ("anthropic/claude-opus-5", {"OPENROUTER_API_KEY": "unused"}),
              ("google/gemini-3.8-flash", {"OPENROUTER_API_KEY": "unused"}),
              ("openai::gpt-6-sol", {"OPENAI_API_KEY": "unused"}),
              ("anthropic::claude-opus-5", {"ANTHROPIC_API_KEY": "unused"}),
              ("deepseek::deepseek-v4", {"DEEPSEEK_API_KEY": "unused"}),
              ("openai-compatible::qwen", {"OPENAI_COMPATIBLE_API_KEY": "unused",
                                           "OPENAI_COMPATIBLE_BASE_URL": "https://compat.invalid/v1"})]
    for model, environment in routes:
        with subtests.test(model=model), monkeypatch.context() as patched:
            for key, value in environment.items():
                patched.setenv(key, value)
            client = LLMClient(api_key="unused")
            built = [client._build_remote_candidate(client._resolve_remote_target(model), copy.deepcopy(messages),
                                                    "high", 512, "auto", None, TOOLS, skip_capability_fetch=True)
                     for messages in (rows, plain)]
            assert json.dumps(built[0], sort_keys=True, default=str) == json.dumps(built[1], sort_keys=True, default=str)
            assert HOST_CONTEXT_NOTICE_LOCAL not in json.dumps(built[0], ensure_ascii=False)
            assert STABLE_HEAD_KEY not in json.dumps(built[0], ensure_ascii=False)
    codex = [_request({"source": "codex", "resolved_model": "gpt-6"}, copy.deepcopy(messages), TOOLS, {})
             for messages in (rows, plain)]
    assert codex[0] == codex[1] and HOST_CONTEXT_NOTICE_LOCAL not in json.dumps(codex[0], ensure_ascii=False)


def test_the_qwen35_template_renders_both_turns_alike_up_to_the_first_user_message(tmp_path, monkeypatch):
    """The stand's own GGUF template (llama.cpp b12421, Qwen3.5-9B): the projection renders without an exception
    and two turns share every token before the first user message, where the server checkpoints; the
    canonical layout diverges inside the system message, and the OpenAI split's second system item is refused."""
    jinja2 = pytest.importorskip("jinja2")
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    environment.globals["raise_exception"] = raise_exception
    template = environment.from_string(TEMPLATE.read_text(encoding="utf-8"))

    def render(messages):
        return template.render(messages=messages, tools=TOOLS, add_generation_prompt=True)

    turns = _turns(tmp_path, monkeypatch)
    projected = [render(split_local_system_prefix(rows)[0]) for rows in turns]
    user = "<|im_start|>user\n"
    first = projected[0].index(user)
    assert first == projected[1].index(user)
    assert projected[0][:first + len(user + NOTICE)] == projected[1][:first + len(user + NOTICE)]
    assert projected[0][first:].startswith(user + NOTICE + "## This room (")
    assert SAID[1] in projected[1][projected[1].rindex(user):]

    canonical = [render(rows) for rows in turns]
    shared = next(i for i, (a, b) in enumerate(zip(*canonical)) if a != b)
    assert shared < canonical[0].index(user), "the canonical layout diverges before any checkpoint"
    with pytest.raises(jinja2.exceptions.TemplateError, match="System message must be at the beginning"):
        render(split_leading_system_prefix(turns[0])[0])


def test_the_built_in_model_counts_the_copy_it_sends(tmp_path, monkeypatch, data_root):
    """The exact count (``/extras/measure_chat``) and the send read one projected candidate, clock line included."""
    from ouroboros import send_clock as sc, usage_accounting as ua

    rows = _turns(tmp_path, monkeypatch)[0]
    lane = _local_lane(data_root, monkeypatch)
    clock = sc.MainSendClock(sc.SendClockPolicy("UTC"))
    with ua.usage_scope(_scope(data_root)), ua.bind_physical_attempt_context(_nano(16_384)), clock.bound():
        lane["client"]._chat_local(copy.deepcopy(rows), None, max_tokens=4096, tool_choice="auto")
    [measured], [sent] = lane["measured"], lane["sent"]
    assert measured["messages"] == sent["messages"]
    _assert_local_layout(rows, sent["messages"][:-1], SAID[0])
    assert sent["messages"][-1] == {"role": "user", "content": clock.notes[0]}


def test_the_projection_leaves_every_other_shape_alone():
    """Undeclared, string or single-block systems and a second leading system pass unchanged; without a declared
    head the whole changing block moves; a whitespace head is not a head."""
    stable = {"type": "text", "text": "governance", "cache_control": {"type": "ephemeral"}}
    task = {"role": "user", "content": "task"}

    def declared(changing):
        return [{"role": "system", "content": [stable, changing], STABLE_PREFIX_BLOCKS_KEY: 1}, task]

    for shape in ([{"role": "system", "content": [stable, {"type": "text", "text": "room"}]}, task],
                  [{"role": "system", "content": "governance\n\nroom", STABLE_PREFIX_BLOCKS_KEY: 1}, task],
                  [{"role": "system", "content": [stable], STABLE_PREFIX_BLOCKS_KEY: 1}, task],
                  [*declared({"type": "text", "text": "room"})[:1], {"role": "system", "content": "more"}, task],
                  declared({"type": "text", "text": "  \n"})):
        before = copy.deepcopy(shape)
        assert split_local_system_prefix(shape) == (shape, 0) and shape == before
    whole = split_local_system_prefix(declared({"type": "text", "text": "## This room\n\nrow"}))[0]
    assert whole == [{"role": "system", "content": [stable]}, {"role": "user", "content": NOTICE + "## This room\n\nrow"},
                     task]
    blank = {"type": "text", "text": "  \n\n## This room", STABLE_HEAD_KEY: {"chars": 3}}
    assert split_local_system_prefix(declared(blank))[0][1]["content"] == NOTICE + blank["text"]
    changing = {"type": "text", "text": "maps\n\n## This room", STABLE_HEAD_KEY: {"chars": 6}}
    split = split_local_system_prefix(declared(changing))[0]
    assert split[0]["content"] == [stable, {"type": "text", "text": "maps\n\n"}]
    assert split[1]["content"] == NOTICE + "## This room" and split[2] == task
    from ouroboros.section_floor import reheaded  # a yielded head (a book map's step) keeps its boundary true

    narrowed = reheaded(changing, "maps", "map index, shorter")
    assert narrowed["text"] == "map index, shorter\n\n## This room" and changing["text"] == "maps\n\n## This room"
    assert split_local_system_prefix(declared(narrowed))[0][0]["content"][-1]["text"] == "map index, shorter\n\n"
