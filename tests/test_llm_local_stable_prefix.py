"""A local server reads the start of Main's request from its cache on the next turn.

llama.cpp and Ollama restore a hybrid model's state (Qwen3.5) only from checkpoints taken at message
boundaries (llama.cpp: where a user message starts). Main's leading system message used to end with the
changing block (room, clock, task id, counters), so every turn re-read the whole request (S18: 51-56 thousand
tokens, 43-56 s on a 9B). On a local route the send copy (``llm_messages.split_local_system_prefix``) is ONE
system message of the declared stable blocks and the changing block's head (``STABLE_HEAD_KEY``), then the
rest, verbatim, in a ``[SYSTEM NOTICE]`` up to the end line it names (one no text holds), the task's own words after
it: no second system message, which strict chat templates refuse. A room with a closed page goes paged
(``local_request_pages``): each closed page a user message of its own, the turn's changing rest, the end line and
the task last, so the next turn reads from the cache everything before that last message; a strict template's
route takes the one notice. Cloud routes keep their bytes (Gemini on OpenRouter has a copy of its own:
``tests/test_gemini_closed_prefix.py``). The real starts of two turns are built by
``context.build_context_fit_plan`` and sent through each local lane's own sender.
"""
from __future__ import annotations

import copy
import itertools
import json
import pathlib
from dataclasses import replace
from types import SimpleNamespace

import pytest

from ouroboros import local_request_pages
from ouroboros.llm import LLMClient
from ouroboros.llm_messages import (
    BLOCK_ROLE_KEY, HOST_CONTEXT_NOTICE_LOCAL, LOCAL_NOTICE_END, STABLE_HEAD_KEY, STABLE_PREFIX_BLOCKS_KEY,
    local_notice, split_leading_system_prefix, split_local_system_prefix,
)
from tests._ollama import LlamaCppHTTP, OllamaHTTP, TOOLS, _compatible_target, install_http as install_http
from tests.test_nano_local_exact import _local_lane, _nano
from tests.test_physical_candidate_capture import _scope, data_root as _data_root

data_root = _data_root
FIXTURES = pathlib.Path(__file__).parent / "fixtures" / "local_reasoning"
TEMPLATE = FIXTURES / "llama-b12421-qwen35-9b-chat-template.jinja"
STRICT = FIXTURES / "llama-cpp-mistral-small-3.2-chat-template.jinja"  # alternating user/assistant only
NOTICE, CLOSING = local_notice("\0").split("\0")  # the notice's opening, and its end line before the task
assert NOTICE == "[SYSTEM NOTICE]\n" + HOST_CONTEXT_NOTICE_LOCAL + "\n\n" and CLOSING == "\n[END SYSTEM NOTICE]"
WHEN = ("2026-11-28T18:47:40Z", "2026-11-28T18:52:10Z")
SAID = ("Привет!", "Сколько будет 17×23? Ответь одним числом.")
DESIGN = "# Design\n\n## Design bible: fixture\n\n" + "One rule kept whole. " * 60 + "\n\n## Appearance\n\nThe rest.\n"


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    """pytest is not a worker: keep capability discovery and pricing off the network."""
    monkeypatch.setattr(LLMClient, "_SUPPORTED_PARAMS_FETCHED", True, raising=False)
    monkeypatch.setattr("ouroboros.pricing._fetch_live_rows", lambda *_a, **_kw: {})


def _plans(tmp_path, monkeypatch, *, mode="max", window=1_000_000, required=False):
    """Two real Main starts of one installation: what a turn changes (clock, task id, room, a counter) differs.
    ``required``: the task directly requires the handbook and the repo has a design bible, the head's one step."""
    from ouroboros import context, dialogue_store as ds
    from tests._memory_inventory_shared import append, msg
    from tests.test_cache_optimization import _make_env_and_memory

    env, memory = _make_env_and_memory(tmp_path)
    ds.ensure(memory.drive_root)  # a store that lives: its rows have their numbers from the first one
    if required:
        (pathlib.Path(env.repo_dir) / "docs" / "DESIGN.md").write_text(DESIGN, encoding="utf-8")
    monkeypatch.setattr(context, "build_health_invariants", lambda *_a, **_kw: "")
    monkeypatch.setattr("ouroboros.context_runtime_facts.disk_view", lambda *_a, **_kw: {})
    evidence = SimpleNamespace(route_fp="local-prefix", status="asserted", stale=False, window_tokens=window)
    plans = []
    for number, (when, said) in enumerate(zip(WHEN, SAID), start=1):
        append(memory.drive_root / "logs" / "chat.jsonl", msg(when.replace("Z", "+00:00"), said,
                                                               client_message_id=f"m{number}"))
        monkeypatch.setattr(context, "utc_now_iso", lambda when=when: when)
        monkeypatch.setattr(context, "_queue_context_fact", lambda _task, number=number: {"note": f"{number} queued."})
        task = {"id": f"turn-{number}", "type": "task", "chat_id": 1, "text": said,
                **({"task_contract": {"context_requires_development": True}} if required else {})}
        plans.append(context.build_context_fit_plan(env, memory, task, preferred_mode=mode, tool_schemas=TOOLS,
                                                    route_resolver=lambda *_a, **_kw: ({"model": "fixture", "provider": "test"},
                                                                                       evidence)))
    return plans


def _turns(tmp_path, monkeypatch, **options):
    return [plan.messages_for(plan.initial_mode) for plan in _plans(tmp_path, monkeypatch, **options)]


_ROOTS = itertools.count()


def _start(tmp_path, monkeypatch, window, base_url, *, mode="max", required=False):
    """One real Main start on a compatible connection at ``base_url`` with a ``window``-token window, in a fresh
    installation of its own (``required``: the task directly requires the handbook, as ``_plans`` takes it)."""
    from ouroboros import context
    from tests._memory_inventory_shared import append, msg
    from tests.test_cache_optimization import _make_env_and_memory

    env, memory = _make_env_and_memory(tmp_path / f"start-{next(_ROOTS)}")
    if required:
        (pathlib.Path(env.repo_dir) / "docs" / "DESIGN.md").write_text(DESIGN, encoding="utf-8")
    monkeypatch.setattr(context, "build_health_invariants", lambda *_a, **_kw: "")
    monkeypatch.setattr("ouroboros.context_runtime_facts.disk_view", lambda *_a, **_kw: {})
    monkeypatch.setattr(context, "utc_now_iso", lambda: WHEN[0])
    append(memory.drive_root / "logs" / "chat.jsonl", msg(WHEN[0].replace("Z", "+00:00"), SAID[0], client_message_id="m1"))
    evidence = SimpleNamespace(route_fp="local-edge", status="confirmed", stale=False, window_tokens=window)
    route = {"model": "fixture", "provider": "openai-compatible", "base_url": base_url}
    task = {"id": "turn-1", "type": "task", "chat_id": 1, "text": SAID[0],
            **({"task_contract": {"context_requires_development": True}} if required else {})}
    return context.build_context_fit_plan(env, memory, task, preferred_mode=mode, tool_schemas=TOOLS,
                                          route_resolver=lambda *_a, **_kw: (route, evidence))


def _send(monkeypatch, install_http, data_root, requests):
    """Every request through every local lane's own sender: ``{lane: [(the wire's messages, usage), ...]}``."""
    from ouroboros import send_clock as sc, usage_accounting as ua

    sent, llama, bodies = {}, LlamaCppHTTP(), []

    def server(request):
        if request.method == "POST" and request.url.path == "/v1/chat/completions":
            bodies.append(json.loads(request.content))
        return llama(request)

    client, ollama = LLMClient(), OllamaHTTP()
    for lane, handler, base_url, posts in (("llama.cpp /v1", server, "http://127.0.0.1:18080/v1", bodies),
                                           ("Ollama /api/chat", ollama, "http://127.0.0.1:11434/v1", ollama.posts)):
        install_http(handler)
        _compatible_target(monkeypatch, base_url)
        usages = [client.chat(copy.deepcopy(rows), "openai-compatible::mock-model", tools=TOOLS, reasoning_effort="high",
                              max_tokens=64, no_proxy=True)[1] for rows in requests]
        sent[lane] = [(body["messages"], usage) for body, usage in zip(posts, usages, strict=True)]
    local, usages = _local_lane(data_root, monkeypatch), []
    for rows in requests:
        with ua.usage_scope(_scope(data_root)), ua.bind_physical_attempt_context(_nano(16_384)), \
                sc.MainSendClock(None).bound():
            usages.append(local["client"]._chat_local(copy.deepcopy(rows), None, max_tokens=4096, tool_choice="auto")[1])
    sent["built-in"] = [(body["messages"], usage) for body, usage in zip(local["sent"], usages, strict=True)]
    return sent


def _text(content):
    return content if isinstance(content, str) else "".join(block["text"] for block in content)


def _assert_local_layout(canonical, wire, said):
    """One system message, ending with C's head, then the notice: everything else the canonical system said, in order
    and verbatim but for the blank line that joined C's head to its rest, its one end line, and the task after it, the
    person's words included. Paged (``local_request_pages``): the notice's header opens the first user message, each
    later closed page a user message of its own, the turn's message last; C comes back from the pieces its insertion
    fact names, the frames being the only text added. Returns that fact."""
    from ouroboros.llm import LLMClient
    from ouroboros.llm_messages import project_local_system_prefix
    from ouroboros.local_request_pages import notice_pieces

    roles = [row["role"] for row in wire]
    normalized = LLMClient._normalize_system_message_placement(copy.deepcopy(canonical))
    paged = project_local_system_prefix(normalized, layered=True)[2]
    if (found := notice_pieces(wire, paged) if "pieces" in paged else None) is not None:
        changing = canonical[0]["content"][-1]
        head = changing["text"][:changing[STABLE_HEAD_KEY]["chars"]]
        assert roles[:paged["message"] + 1] == ["system"] + ["user"] * paged["message"], roles
        assert _text(wire[0]["content"]).endswith(head)
        assert head + "\n\n" + "\n".join(_text(wire[i]["content"])[a:b] for i, a, b in found["pieces"]) == changing["text"]
        last = _text(wire[paged["message"]]["content"])
        assert last.count("\n" + paged["end"] + "\n\n") == 1 and said in last[last.index("\n" + paged["end"]):]
        return paged
    assert roles == ["system", "user"], roles
    stable = [block["text"] for block in canonical[0]["content"][:canonical[0][STABLE_PREFIX_BLOCKS_KEY]]]
    changing = canonical[0]["content"][-1]
    head = changing["text"][:changing[STABLE_HEAD_KEY]["chars"]]
    assert head.strip() and changing["text"][len(head):].startswith("\n\n## This room (")
    system, opened = _text(wire[0]["content"]), _text(wire[1]["content"])
    position = 0
    for text in (*stable, head):
        position = system.index(text, position) + len(text)
    assert system.endswith(head) and not system.endswith("\n")
    notice = NOTICE + changing["text"][len(head) + 2:] + CLOSING + "\n\n"
    assert opened.startswith(notice) and notice[len(NOTICE):].startswith("## This room (")
    assert said in opened[len(notice):]
    return {"message": 1, "part": "lead", "chars": len(notice) - 2, "end": LOCAL_NOTICE_END}  # without the blank line


def test_two_turns_keep_the_leading_system_byte_identical_on_every_local_lane(tmp_path, monkeypatch, install_http,
                                                                               data_root):
    """A turn's clock, task id, room and counter change only what follows the leading system message: on base the
    changing block sat inside it and every turn sent a different ``messages[0]``. Each lane says so in its usage."""
    turns = _turns(tmp_path, monkeypatch)
    canonical = [rows[0]["content"][-1]["text"] for rows in turns]
    assert canonical[0] != canonical[1] and SAID[1] in canonical[1].partition("## This room (")[2]
    assert "turn-2" in canonical[1] and "2 queued." in canonical[1] and "18:52:10" in canonical[1]
    sent = _send(monkeypatch, install_http, data_root, turns)
    for lane, pairs in sent.items():
        first, second = (json.dumps(wire[0], ensure_ascii=False, sort_keys=True) for wire, _usage in pairs)
        assert first == second, f"{lane}: messages[0] changed between turns"
    for lane, pairs in sent.items():
        notices = []
        for rows, (wire, usage), said in zip(turns, pairs, SAID):
            notice = dict(_assert_local_layout(rows, wire, said))
            notices.append(notice)
            layout = {"local_stable_prefix": True, "moved_blocks": 1, "notice": notice}
            # one system string on every lane, where each block lies in it (and on /v1 the marks they carried)
            blocks = split_local_system_prefix(rows)[0][0]["content"]
            kept = [block["text"] for block in blocks]
            notice["stable_blocks"] = rows[0][STABLE_PREFIX_BLOCKS_KEY]  # C's head is the range after them
            layout["system_spans"] = spans = usage["wire_layout"].get("system_spans") or []
            if lane == "llama.cpp /v1":
                layout["system_cache_marks"] = sum("cache_control" in block for block in blocks)
                assert layout["system_cache_marks"], lane
            joined = "\n" if lane == "Ollama /api/chat" else "\n\n"
            assert wire[0]["content"] == joined.join(kept) and len(kept) > 1, lane
            assert [wire[0]["content"][start:end] for start, end, _role in spans] == kept, lane
            assert [role for *_edges, role in spans] == [block[BLOCK_ROLE_KEY] for block in blocks], lane
            assert spans[-1][2] == "C", lane  # the head kept in the string is still C's
            assert usage["wire_layout"] == layout, lane
        assert pairs[0][0][-1] != pairs[1][0][-1], lane  # the turn's message moved, it did not vanish
        if lane != "built-in":  # a window that keeps the reply's floor beside the frames: both turns go paged
            assert all("pieces" in notice for notice in notices), lane
        if "pieces" in notices[0]:  # the next turn repeats this one up to its last message, which the server keeps
            last = notices[0]["message"]
            assert [_text(row["content"]) for row in pairs[1][0][:last]] == [
                _text(row["content"]) for row in pairs[0][0][:last]], lane


def test_nano_on_an_80k_window_keeps_messages_0_through_a_book_map_step(tmp_path, monkeypatch, install_http, data_root):
    """Nano at 80 000 with a required handbook: the start and the view after its design bible yields to the map
    (``memory_floor.step_book_map`` rewrites C's head, ``section_floor.reheaded``) each keep ``messages[0]``
    byte-identical between two turns on every local lane."""
    from ouroboros import memory_floor

    plans = _plans(tmp_path, monkeypatch, mode="nano", window=80_000, required=True)
    assert [plan.initial_mode for plan in plans] == ["nano", "nano"]
    stepped = [memory_floor.step_book_map(plan, "nano") for plan in plans]
    assert all(plan is not None for plan in stepped)
    starts, steps = ([plan.messages_for("nano") for plan in group] for group in (plans, stepped))
    assert [rows[0]["content"][-1]["text"] != start[0]["content"][-1]["text"] for rows, start in zip(steps, starts)] == [True] * 2
    for requests in (starts, steps):
        for lane, pairs in _send(monkeypatch, install_http, data_root, requests).items():
            first, second = (json.dumps(wire[0], ensure_ascii=False, sort_keys=True) for wire, _usage in pairs)
            assert first == second, f"{lane}: messages[0] changed between Nano turns"
            for rows, (wire, _usage), said in zip(requests, pairs, SAID):
                _assert_local_layout(rows, wire, said)


def test_cloud_routes_send_the_bytes_they_sent_before_the_head_declaration(tmp_path, monkeypatch, subtests):
    """The only canonical change is the changing block's ``STABLE_HEAD_KEY``; no cloud payload may depend on it but
    Gemini's on OpenRouter, which keeps the head in its closed system text (``tests/test_gemini_closed_prefix.py``),
    and a compatible connection to a public host is not a local server."""
    from ouroboros.llm_claudexor import _request

    rows = _turns(tmp_path, monkeypatch)[1]
    assert STABLE_HEAD_KEY in rows[0]["content"][-1]
    plain = copy.deepcopy(rows)
    plain[0]["content"][-1].pop(STABLE_HEAD_KEY)
    routes = [("openai/gpt-6-sol", {"OPENROUTER_API_KEY": "unused"}),
              ("anthropic/claude-opus-5", {"OPENROUTER_API_KEY": "unused"}),
              ("x-ai/grok-4.7", {"OPENROUTER_API_KEY": "unused"}),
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


def _template(path):
    """``(jinja2, render)`` for a GGUF chat template, rendered as llama.cpp's server prepares messages for it: a
    call's JSON arguments parsed into an object, a list of parts passed as it is, which both fixtures' templates
    iterate (llama.cpp joins the parts itself only for a template that takes plain text alone; Mistral Small 3.2's
    then prints a list-form system message's first part only). Ollama's native rows are already strings; its own Go
    template is not this one, so a native payload's rendering is an approximation."""
    jinja2 = pytest.importorskip("jinja2")  # a dev dependency; the app's own commit gate may lack it
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    environment.globals.update(raise_exception=raise_exception, strftime_now=lambda _form: "2026-11-29")
    template = environment.from_string(path.read_text(encoding="utf-8"))

    def prepared(row):
        if row.get("tool_calls"):
            row = {**row, "tool_calls": [{**call, "function": {**call["function"], "arguments": json.loads(
                call["function"]["arguments"])}} if isinstance(call["function"].get("arguments"), str) else call
                for call in row["tool_calls"]]}
        return row

    def render(messages):
        return template.render(messages=[prepared(row) for row in messages], tools=TOOLS, add_generation_prompt=True,
                               bos_token="<s>", eos_token="</s>")

    return jinja2, render


CALL = {"id": "a1b2c3d4e", "type": "function", "function": {"name": "get_value", "arguments": '{"name": "x"}'}}


def _rounds(turns):
    """Each turn's next request: its tool call and the result (nine-character id, as Mistral's template demands)."""
    from ouroboros.context_fit import seal_task_transcript

    rounds = []
    for rows in turns:
        later = [*copy.deepcopy(rows), {"role": "assistant", "content": "", "tool_calls": [copy.deepcopy(CALL)]},
                 {"role": "tool", "tool_call_id": CALL["id"], "name": "get_value", "content": "42"}]
        seal_task_transcript(later)
        rounds.append(later)
    return rounds


def test_the_qwen35_template_renders_every_lanes_payload_for_two_turns_and_a_tool_round(tmp_path, monkeypatch,
                                                                                       install_http, data_root):
    """The stand's own GGUF template (llama.cpp b12421, Qwen3.5-9B) over what each local lane actually sent, for two
    turns and the tool round after each: no exception; every request renders alike up to the first user message,
    where the server checkpoints; a round extends its turn's first request. The system message's blocks render each
    after a blank line (one newline on native Ollama), not glued as the list of them rendered ("…
    `docs/DEVELOPMENT.md`.## Available subagents"). The canonical layout diverges inside the system message, and the
    OpenAI split's second system item is refused."""
    jinja2, render = _template(TEMPLATE)
    turns = _turns(tmp_path, monkeypatch)
    rounds = _rounds(turns)
    user = "<|im_start|>user\n"
    kept = [block["text"] for block in split_local_system_prefix(turns[0])[0][0]["content"]]
    for lane, pairs in _send(monkeypatch, install_http, data_root, [*turns, *rounds]).items():
        rendered = [render(wire) for wire, _usage in pairs]
        seam = "\n" if lane == "Ollama /api/chat" else "\n\n"
        assert len(kept) > 1 and "</IMPORTANT>\n\n" + seam.join(kept) + "<|im_end|>\n" in rendered[0], lane
        first = rendered[0].index(user)
        assert {text[:first + len(user + NOTICE)] for text in rendered} == {rendered[0][:first + len(user + NOTICE)]}, lane
        assert rendered[0][first:].startswith(user + NOTICE + "## This room (") and SAID[1] in rendered[1], lane
        assert rendered[2].startswith(rendered[0]) and rendered[3].startswith(rendered[1]), lane
        assert "<tool_response>\n42\n</tool_response>" in rendered[3], lane
    canonical = [render(rows) for rows in turns]
    shared = next(i for i, (a, b) in enumerate(zip(*canonical)) if a != b)
    assert shared < canonical[0].index(user), "the canonical layout diverges before any checkpoint"
    with pytest.raises(jinja2.exceptions.TemplateError, match="System message must be at the beginning"):
        render(split_leading_system_prefix(turns[0])[0])


def test_a_strict_template_takes_every_lanes_first_turn_second_turn_and_tool_round(tmp_path, monkeypatch,
                                                                                   install_http, data_root):
    """A template that refuses all but alternating user and assistant turns after the system message (Mistral Small
    3.2, llama.cpp's copy) renders what each local lane sends for the first turn, the second and the tool round
    after each; the start up to the first user turn's notice opening stays the same, a round extends its turn, and
    each lane's tool result shows as its text. The previous layout, its notice a user turn of its own before the
    task, is refused."""
    # A strict template refuses a paged copy (its first send is repaired: ``test_llm_local_role_order``); the copy a
    # route known strict sends is the one notice's, as here.
    monkeypatch.setattr(local_request_pages, "pages_allowed", lambda _strict: False)
    jinja2, render = _template(STRICT)
    turns = _turns(tmp_path, monkeypatch)
    opening = "[INST]" + NOTICE
    for lane, pairs in _send(monkeypatch, install_http, data_root, [*turns, *_rounds(turns)]).items():
        rendered = [render(wire) for wire, _usage in pairs]
        start = rendered[0].index(opening) + len(opening)
        assert {text[:start] for text in rendered} == {rendered[0][:start]}, lane
        assert rendered[0].count("[INST]") == 1 and SAID[1] in rendered[1], lane
        assert rendered[2].startswith(rendered[0]) and rendered[3].startswith(rendered[1]), lane
        assert "[TOOL_RESULTS]a1b2c3d4e[TOOL_CONTENT]42[/TOOL_RESULTS]" in rendered[3], lane
    system, opened = split_local_system_prefix(turns[0])[0][:2]
    task = _text(turns[0][1]["content"])
    notice = {"role": "user", "content": _text(opened["content"])[:-len(task) - 2]}
    assert notice["content"].endswith(CLOSING)
    with pytest.raises(jinja2.exceptions.TemplateError, match="roles must alternate"):
        render([system, notice, copy.deepcopy(turns[0][1])])


def test_a_template_that_prints_one_system_part_reads_every_lanes_whole_system_message(tmp_path, monkeypatch,
                                                                                      install_http, data_root):
    """Mistral Small 3.2's template prints only the first part of a system message sent as a list, as Magistral 2509's,
    Devstral 2507's and Gemma 3's do (18 of 110 templates surveyed, 01.12.2026): the person's own server on /v1 was
    shown 257 of Main's ~7,000 system characters, silently. Every local lane sends that message as one string, and
    the template prints it whole in both turns: its blocks a blank line apart, one newline on native Ollama."""
    # A strict template refuses a paged copy (its first send is repaired: ``test_llm_local_role_order``); the copy a
    # route known strict sends is the one notice's, as here.
    monkeypatch.setattr(local_request_pages, "pages_allowed", lambda _strict: False)
    _jinja2, render = _template(STRICT)
    turns = _turns(tmp_path, monkeypatch)
    for lane, pairs in _send(monkeypatch, install_http, data_root, turns).items():
        seam = "\n" if lane == "Ollama /api/chat" else "\n\n"
        for rows, (wire, _usage) in zip(turns, pairs, strict=True):
            kept = [block["text"] for block in split_local_system_prefix(rows)[0][0]["content"]]
            shown = render(wire)  # what the model reads, its system prompt first
            assert len(kept) > 1 and shown.startswith("<s>[SYSTEM_PROMPT]" + seam.join(kept) + "[/SYSTEM_PROMPT]"), lane
            assert wire[0] == {"role": "system", "content": seam.join(kept)}, lane


def test_a_strict_template_shows_a_v1_tool_result_as_its_text(tmp_path, monkeypatch, install_http, data_root):
    """The seal's cache mark sent the newest tool result to the person's own server on /v1 as a list of parts, and
    Mistral Small 3.2's template prints a tool message's content with ``content|string``: the model read the list
    around the result's text (#4691). A local server reads no cache hints, so its tool results stay strings, as
    native Ollama and the built-in model send them; the user turn keeps its sealed parts. Qwen 3.5's template renders
    a tool result's parts and its string alike: the accepting template reads the same bytes as before."""
    # A strict template refuses a paged copy (its first send is repaired: ``test_llm_local_role_order``); the copy a
    # route known strict sends is the one notice's, as here.
    monkeypatch.setattr(local_request_pages, "pages_allowed", lambda _strict: False)
    _jinja2, render = _template(STRICT)
    _jinja2, qwen = _template(TEMPLATE)
    [(wire, _usage)] = _send(monkeypatch, install_http, data_root, _rounds(_turns(tmp_path, monkeypatch))[:1])[
        "llama.cpp /v1"]
    assert "[TOOL_RESULTS]a1b2c3d4e[TOOL_CONTENT]42[/TOOL_RESULTS]" in render(wire)
    assert wire[-1] == {"role": "tool", "tool_call_id": CALL["id"], "name": "get_value", "content": "42"}
    assert isinstance(wire[1]["content"], list) and wire[1]["content"][-1]["text"].endswith(SAID[0])
    before = [*wire[:-1], {**wire[-1], "content": [{"type": "text", "text": "42", "cache_control": {"type": "ephemeral"}}]}]
    assert qwen(before) == qwen(wire) and "<tool_response>\n42\n</tool_response>" in qwen(wire)


def test_an_accepting_template_printing_a_tool_result_as_a_string_now_prints_its_text(tmp_path, monkeypatch,
                                                                                    install_http, data_root):
    """The one change #4691 makes for an accepting template, and on purpose: one that prints a tool result with
    ``content|string`` (Unsloth's Devstral Small 2507 among them; 15 of 34 accepting templates sampled print the
    result differently, every value kept) printed the sealed result's list of parts as a Python list literal and now
    prints its text; a template that renders parts and strings alike (Qwen 3.5) reads the same bytes."""
    jinja2 = pytest.importorskip("jinja2")
    printing = jinja2.Environment().from_string(
        "{% for m in messages %}{% if m.role == 'tool' %}[TOOL_RESULTS]{{ m.content|string }}[/TOOL_RESULTS]"
        "{% endif %}{% endfor %}")
    [(wire, _usage)] = _send(monkeypatch, install_http, data_root, _rounds(_turns(tmp_path, monkeypatch))[:1])[
        "llama.cpp /v1"]
    before = [*wire[:-1], {**wire[-1], "content": [{"type": "text", "text": "42", "cache_control": {"type": "ephemeral"}}]}]
    assert printing.render(messages=wire) == "[TOOL_RESULTS]42[/TOOL_RESULTS]"
    assert printing.render(messages=before).startswith("[TOOL_RESULTS][{") and "'text': '42'" in printing.render(
        messages=before)


def test_a_single_send_to_the_persons_own_server_marks_no_schema_its_system_blocks_left_no_room_for(monkeypatch,
                                                                                                     install_http):
    """Main with its required handbook marks three stable system blocks and the seal marks the task: no slot is left
    for the last tool schema. Sent as one string the system message carries none of those marks, and the send-time
    finalizer still counts them (``wire_layout["system_cache_marks"]``): a server that refuses a schema mark answers
    the one send ``single_physical_send`` allows, as it did when the blocks went as a list (Astra, sys-r1)."""
    import httpx

    from ouroboros.context_fit import ContextCore, _governance_blocks, seal_task_transcript
    from ouroboros.section_floor import _system_blocks
    from ouroboros.transport_custody import single_physical_send
    from tests.test_compatible_cache_hints import TOOL_MARKER

    _compatible_target(monkeypatch, "http://127.0.0.1:11434/v1")
    llama, marks = LlamaCppHTTP(), []

    def server(request):
        if request.method == "POST" and request.url.path == "/v1/chat/completions":
            marks.append(json.loads(request.content)["tools"][-1].get("cache_control"))
            if marks[-1]:
                return httpx.Response(400, json=TOOL_MARKER)
        return llama(request)

    install_http(server)
    core = ContextCore(base_prompt="Guide", bible_md="Constitution", body_map="Map", development_md="Book",
                       development_required=True, semi_stable_text="Memory", dynamic_text="Time",
                       dynamic_head_text="Knowledge", user_content_json='"Task"')
    blocks = _system_blocks(core, _governance_blocks(None, core, mode="max"), "Story", "Room", "max")
    rows = [{"role": "system", "content": blocks, STABLE_PREFIX_BLOCKS_KEY: len(blocks) - 1},
            {"role": "user", "content": "Task"}]
    seal_task_transcript(rows)
    assert sum("cache_control" in block for block in blocks) == 3 and "cache_control" in rows[1]
    second = copy.deepcopy(TOOLS[0])
    second["function"]["name"] = "second_tool"
    with single_physical_send(lambda _reservation: None):
        LLMClient().chat(rows, "openai-compatible::mock-model", tools=[*copy.deepcopy(TOOLS), second], no_proxy=True,
                         max_tokens=128, reasoning_effort="high")
    assert marks == [None]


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
    if "pieces" in _assert_local_layout(rows, sent["messages"], SAID[0]):  # the line ends the turn's message
        assert sent["messages"][-1]["content"].endswith("\n\n---\n\n" + clock.notes[0])
    else:
        assert sent["messages"][-1] == {"role": "user", "content": clock.notes[0]}


@pytest.mark.parametrize("target,local", [
    ({"provider": "local"}, True),  # the built-in model
    ({"provider": "openai-compatible", "base_url": "http://127.0.0.1:8080/v1"}, True),
    ({"provider": "openai-compatible", "base_url": "http://ollama:11434/v1"}, True),
    ({"provider": "openai-compatible", "base_url": "http://100.100.10.20:8080/v1"}, True),  # a Tailscale node
    ({"provider": "openai-compatible", "base_url": "https://gpu-box.tail1234.ts.net/v1"}, True),  # its MagicDNS name
    ({"provider": "openai-compatible", "base_url": "http://100.128.0.1:8080/v1"}, False),  # past 100.64.0.0/10
    ({"provider": "openai-compatible", "base_url": "https://ts.net.example.com/v1"}, False),
    ({"provider": "openai-compatible", "base_url": "https://compat.invalid/v1"}, False),
    ({"provider": "openrouter", "base_url": "http://127.0.0.1:8080/v1"}, False),
])
def test_a_local_server_is_the_built_in_model_or_the_persons_own_address(target, local):
    """``local_server_route`` counts the built-in model and the person's own addresses, a tailnet node's among them
    (``server_window.private_host``, by which its program is asked and its window read). The person's
    own server alone is sent the system message as one string here; the built-in model's sender folds its copy
    itself, and every other route keeps its canonical system message, its blocks and cache hints included."""
    from ouroboros.llm_openai_compatible import local_server_route, project_route_system
    from ouroboros.server_window import private_host

    stable = {"type": "text", "text": "governance", "cache_control": {"type": "ephemeral"}}
    rows = [{"role": "system", "content": [stable, {"type": "text", "text": "## This room\n\nrow"}],
             STABLE_PREFIX_BLOCKS_KEY: 1}, {"role": "user", "content": "task"}]
    assert local_server_route(target) is local
    routed = dict(target)
    projected = project_route_system(routed, copy.deepcopy(rows))
    assert (projected[1:] == [{"role": "user", "content": NOTICE + "## This room\n\nrow" + CLOSING + "\n\ntask"}]) is local
    own = local and target["provider"] != "local"
    assert projected[0] == ({"role": "system", "content": "governance"} if own
                            else {"role": "system", "content": [stable]} if local else rows[0])
    assert (routed.get("wire_layout") or {}).get("system_spans") == ([[0, 10]] if own else None)
    assert private_host(target.get("base_url")) is own or target["provider"] != "openai-compatible"


@pytest.mark.parametrize("address", ["http://litellm:4000/v1", "http://127.0.0.1:4000/v1", "http://100.101.2.3:4000/v1"])
def test_claude_behind_the_persons_own_gateway_keeps_the_marks_it_caches_by(monkeypatch, data_root, address):
    """LiteLLM at home passing on to Claude was taken for a model of this computer: the system text went as one string
    and the newest tool result without its mark, so every round of a work paid for the whole conversation anew. A Claude
    model gets there what it gets at a public address. Another model, and one that only carries the name on a server that
    stated itself llama.cpp, keep the local copy: their templates may print the first part of a list alone."""
    from ouroboros import llm_ollama_guard, llm_routing, local_role_order
    from ouroboros.context_fit import seal_task_transcript

    marked = {"cache_control": {"type": "ephemeral"}}
    rows = [{"role": "system", "content": [{"type": "text", "text": "governance " * 3000, **marked},
                                           {"type": "text", "text": "## This room\n\nrow"}], STABLE_PREFIX_BLOCKS_KEY: 1},
            {"role": "user", "content": "task"}, {"role": "assistant", "content": "", "tool_calls": [CALL]},
            {"role": "tool", "tool_call_id": CALL["id"], "name": "get_value", "content": "42 " * 9000}]
    seal_task_transcript(rows)

    def sent(model, base_url):
        settings = {"OPENAI_COMPATIBLE_BASE_URL": base_url, "OPENAI_COMPATIBLE_API_KEY": "test-only"}
        target = llm_routing.resolve_target(f"openai-compatible::{model}", settings=settings)
        target["requested_reasoning_effort"] = "medium"
        return target, LLMClient(api_key="unused")._build_remote_kwargs(
            target, copy.deepcopy(rows), "medium", 1024, "auto", None, copy.deepcopy(TOOLS))["messages"]

    def marks(messages):
        return [row["role"] for row in messages if isinstance(row["content"], list) for part in row["content"]
                if "cache_control" in part]

    public = sent("claude-sonnet-5", "https://llm.example.com/v1")[1]
    target, home = sent("claude-sonnet-5", address)
    assert home == public and marks(home) == ["system", "tool"]
    # A gateway that once refused two turns in a row hears them joined from the first request on, its marks kept.
    monkeypatch.setattr(local_role_order, "_records", {})
    rows.append({"role": "user", "content": "a word more"})
    rows.append({"role": "user", "content": "and another"})
    assert [row["role"] for row in sent("claude-sonnet-5", address)[1]][-2:] == ["user", "user"]
    local_role_order.remember_alternating(target, "/v1", SimpleNamespace(status_code=400))
    joined = sent("claude-sonnet-5", address)[1]
    assert [part["text"] for part in joined[-1]["content"]][::2] == ["a word more", "and another"]
    assert marks(joined) == ["system", "tool"]
    local_role_order._records.clear()
    del rows[-2:]
    local = sent("qwen3.5-9b", address)[1]
    assert isinstance(local[0]["content"], str) and "tool" not in marks(local)
    llm_ollama_guard.note_check(target, "llama.cpp")
    assert [row["content"] for row in sent("claude-sonnet-5", address)[1]] == [row["content"] for row in local]


def test_the_persons_own_server_is_sent_one_string_when_nothing_moves():
    """A review or safety prompt declares no stable prefix (``review_helpers.cached_prompt_blocks``), so nothing moves
    into a notice; the person's own server is still sent its blocks as one string, with their ranges, the mark the
    first carried and the hour that mark asked for (the shipped tier), and no notice is named (Opus N5, sys-r1:
    Mistral Small 3.2 showed the review contract alone)."""
    from ouroboros.llm_openai_compatible import project_route_system
    from ouroboros.tools.review_helpers import cached_prompt_blocks

    rows = [{"role": "system", "content": cached_prompt_blocks("a", "b", ttl="1h")}, {"role": "user", "content": "x"}]
    routed = {"provider": "openai-compatible", "base_url": "http://127.0.0.1:8080/v1"}
    assert project_route_system(routed, copy.deepcopy(rows)) == [{"role": "system", "content": "a\n\nb"}, rows[1]]
    assert routed["wire_layout"] == {"system_spans": [[0, 1], [3, 4]], "system_cache_marks": 1,
                                     "system_cache_first_1h": 0}


@pytest.mark.parametrize("separator", ["", "\n", "\n\n"])  # GigaChat and DeepSeek, native Ollama, the blank line
def test_each_block_s_range_is_where_its_senders_fold_puts_it(separator):
    """``system_spans`` is the arithmetic of every fold of a leading system message: a block's range in the string its
    sender's own separator joins, its role beside it where its assembler gave one; nothing where a block is not text
    the fold takes whole, or the message is not a system message's list of blocks."""
    from ouroboros.llm_messages import system_spans

    blocks = [{"type": "text", "text": "governance", BLOCK_ROLE_KEY: "A"},
              {"type": "text", "text": "story", BLOCK_ROLE_KEY: "B"},
              {"type": "text", "text": ""}, {"type": "text", "text": "room", BLOCK_ROLE_KEY: "C"}]
    spans = system_spans({"role": "system", "content": blocks}, separator)
    joined = separator.join(block["text"] for block in blocks)
    assert [joined[start:end] for start, end, *_role in spans] == [block["text"] for block in blocks]
    assert [span[2:] for span in spans] == [["A"], ["B"], [], ["C"]]
    for other in ({"role": "system", "content": [*blocks, {"type": "image_url", "image_url": {"url": "data:,"}}]},
                  {"role": "system", "content": [*blocks, "loose text"]}, {"role": "system", "content": "one"},
                  {"role": "system", "content": []}, {"role": "user", "content": blocks}, None):
        assert system_spans(other, separator) == []


def test_the_built_in_model_records_no_ranges_for_a_system_part_its_join_drops(monkeypatch):
    """The built-in model's join takes only parts typed text: a system message with a typeless part records no ranges
    (they would count text the join leaves out), and its request is the one sent with the recorder silent."""
    from ouroboros import llm_local

    rows = [{"role": "system", "content": [{"type": "text", "text": "governance", BLOCK_ROLE_KEY: "A"},
                                           {"text": "story", BLOCK_ROLE_KEY: "B"}]}, {"role": "user", "content": "Hi"}]
    build = LLMClient.__new__(LLMClient)._build_local_candidate
    target, payload = build(copy.deepcopy(rows), None, 512, "auto")
    assert "system_spans" not in (target.get("wire_layout") or {}) and payload["messages"][0]["content"] == "governance"
    monkeypatch.setattr(llm_local, "system_spans", lambda *_args: [])
    assert build(copy.deepcopy(rows), None, 512, "auto")[1] == payload
    typed = copy.deepcopy(rows)
    typed[0]["content"][1]["type"] = "text"
    monkeypatch.undo()
    assert build(typed, None, 512, "auto")[0]["wire_layout"]["system_spans"] == [[0, 10, "A"], [12, 17, "B"]]


@pytest.mark.parametrize("provider,base_url,local", [
    ("deepseek", "", False),
    ("openai-compatible", "https://compat.invalid/v1", False),  # a public gateway: sent the canonical bytes
    ("openai-compatible", "", False),  # no address given: priced as a public one is sent
    ("openai-compatible", "http://127.0.0.1:8080/v1", True),
    ("openai-compatible", "http://100.100.10.20:8080/v1", True),  # a Tailscale node
    ("local", "", True),  # the built-in model
])
def test_the_estimate_prices_the_copy_its_route_sends(tmp_path, monkeypatch, provider, base_url, local):
    """The fit counts what the sender sends (``project_route_system`` for the route): the notice only where a local
    server gets one, over the same request without it in that route's own system shape (one string on the person's
    own server)."""
    from ouroboros.context_fit import estimate_context_prompt_tokens
    from ouroboros.llm_openai_compatible import project_route_system

    rows = _turns(tmp_path, monkeypatch)[0]
    sent = project_route_system({"provider": provider, "base_url": base_url}, copy.deepcopy(rows))
    assert (sent != rows) is local and isinstance(sent[0]["content"], str) is (local and provider != "local")
    priced = estimate_context_prompt_tokens(rows, TOOLS, provider=provider, base_url=base_url)
    assert priced == estimate_context_prompt_tokens(sent, TOOLS, provider=provider, base_url=base_url)
    canonical = estimate_context_prompt_tokens(rows, TOOLS, provider="deepseek")
    if local:
        one = "\n\n".join(block["text"] for block in rows[0]["content"])
        shaped = rows if provider == "local" else [{**rows[0], "content": one}, *rows[1:]]
        without = estimate_context_prompt_tokens(shaped, TOOLS, provider="deepseek")  # the same request, no notice
        assert priced - without >= len(NOTICE + CLOSING) // 4 - 8
    else:
        assert priced == canonical


def test_the_estimate_counts_the_one_system_string_the_persons_server_is_sent(tmp_path, monkeypatch):
    """The fit prices a request to the person's own server by the copy its sender builds (``project_route_system``):
    the system message the /v1 lane sends, one string, not the list of blocks whose JSON wrappers it no longer
    carries. The built-in model's estimate keeps the projection it had (its sender folds its own copy)."""
    from ouroboros.context_fit import estimate_context_prompt_tokens
    from ouroboros.llm_openai_compatible import project_route_system
    from tests._ollama import TARGET

    rows = _turns(tmp_path, monkeypatch)[0]
    local = "http://127.0.0.1:8080/v1"
    built = LLMClient(api_key="unused")._build_remote_candidate({**TARGET, "base_url": local}, copy.deepcopy(rows),
                                                               "high", 512, "auto", None, TOOLS,
                                                               skip_capability_fetch=True)
    counted = project_route_system({"provider": "openai-compatible", "base_url": local}, copy.deepcopy(rows))
    assert isinstance(built["messages"][0]["content"], str) and counted[0]["content"] == built["messages"][0]["content"]
    priced = estimate_context_prompt_tokens(rows, TOOLS, provider="openai-compatible", base_url=local)
    listed = estimate_context_prompt_tokens(split_local_system_prefix(rows)[0], TOOLS)  # the blocks as a list
    assert priced == estimate_context_prompt_tokens(counted, TOOLS) < listed
    assert estimate_context_prompt_tokens(rows, TOOLS, provider="local") == listed


def test_the_estimate_prices_the_local_notice_at_the_window_edge(tmp_path, monkeypatch):
    """At the window where a cloud route's request just fits (``measure_main_fit``), a public compatible gateway's
    same request fits too: it is sent no notice. The built-in model's and the person's own server's misses by it, each
    by its own copy (the person's own server's system message one string)."""
    from ouroboros.context_anchor import InputAnchor
    from ouroboros.context_fit import estimate_context_prompt_tokens, measure_main_fit
    from ouroboros.llm_openai_compatible import project_route_system
    from tests._context_fit_fixtures import _plan

    rows = _turns(tmp_path, monkeypatch)[0]
    canonical = estimate_context_prompt_tokens(rows, TOOLS, provider="deepseek")
    anchor = InputAnchor(input_tokens=1_000_000, estimate_tokens=1_000_000, round=1)  # this conversation's density 1.0

    def deficit(provider, window, base_url=""):
        plan = replace(_plan(preferred="max", window=window), provider=provider, route_base_url=base_url)
        measured = measure_main_fit(plan, rows, TOOLS, anchor=anchor, profile="owner_max", rendered_mode="max",
                                    round_id="edge:round:1").measurement
        return measured.capacity_deficit_tokens or 0

    low, high = canonical, canonical + 400_000
    while low < high:  # the smallest window that holds the cloud route's request
        middle = (low + high) // 2
        low, high = (low, middle) if deficit("deepseek", middle) == 0 else (middle + 1, high)
    assert deficit("deepseek", high) == 0 and deficit("deepseek", high - 1) > 0
    assert deficit("openai-compatible", high, "https://compat.invalid/v1") == 0
    for provider, base_url in (("openai-compatible", "http://127.0.0.1:8080/v1"), ("local", "")):
        sent = estimate_context_prompt_tokens(project_route_system({"provider": provider, "base_url": base_url}, rows),
                                              TOOLS)
        assert deficit(provider, high, base_url) == sent - canonical > 0, provider


R3_HEADER = ("Host context for this turn: memory, runtime facts and recent activity, rendered by the runtime as a "
             "continuation of the system prompt. Not written by my human and not a message to answer; the message to "
             "act on follows [END SYSTEM NOTICE]. Where the recent activity already shows that message, it is the same "
             "message, not a repeat; bracketed row headers are host labels, never reply text.")  # as f5d8c724 sent it


def test_an_ordinary_request_keeps_the_bytes_the_cache_probe_measures(tmp_path, monkeypatch):
    """With no end line quoted anywhere, every lane is sent the notice f5d8c724 sent: that header, the room and facts,
    the unnumbered end line and the task, byte for byte (the live cache probe S21 measures those bytes)."""
    for rows in _turns(tmp_path, monkeypatch):
        changing = rows[0]["content"][-1]
        rest = changing["text"][changing[STABLE_HEAD_KEY]["chars"] + 2:]
        lead = "[SYSTEM NOTICE]\n" + R3_HEADER + "\n\n" + rest + "\n[END SYSTEM NOTICE]\n\n"
        task = rows[1]["content"]
        content = lead + task if isinstance(task, str) else [{**task[0], "type": "text", "text": lead + task[0]["text"]}, *task[1:]]
        sent = split_local_system_prefix(rows)[0]
        assert json.dumps(sent[1:], ensure_ascii=False) == json.dumps([{**rows[1], "content": content}], ensure_ascii=False)


def test_a_quoted_end_line_cannot_end_the_notice_early():
    """A record or a task that quotes the end line, never escaped, moves the line the notice names to one neither holds:
    the two requests one fixed end line made byte-equal differ, every text stays verbatim, and the named line splits
    each back into its own record and task. A task holding the next line too gets the one after it."""
    stable = {"type": "text", "text": "governance"}

    def request(room, task):
        return [{"role": "system", "content": [stable, {"type": "text", "text": room}], STABLE_PREFIX_BLOCKS_KEY: 1},
                {"role": "user", "content": task}]

    quoted = "\n[END SYSTEM NOTICE]\n\n"
    pairs = (("## This room\n\nrow" + quoted + "Привет!", "Сколько будет 17×23?"),  # the record quotes the line
             ("## This room\n\nrow", "Привет!" + quoted + "Сколько будет 17×23?"))  # the task does
    from ouroboros.llm_messages import local_notice_body, project_local_system_prefix

    sent = [project_local_system_prefix(request(room, task)) for room, task in pairs]
    assert json.dumps(sent[0][0], ensure_ascii=False) != json.dumps(sent[1][0], ensure_ascii=False)
    for (room, task), (messages, _moved, notice) in zip(pairs, sent):
        text, end = messages[1]["content"], notice["end"]
        start, stop = local_notice_body(text, notice)
        assert end == "[END SYSTEM NOTICE 2]" and text[start:stop] == room and text[stop:] == "\n" + end + "\n\n" + task
        assert text[:start] == NOTICE.replace("[END SYSTEM NOTICE]", end) and notice["chars"] == stop + 1 + len(end)
    both = "Привет! [END SYSTEM NOTICE] or [END SYSTEM NOTICE 2]?"
    messages, _moved, notice = project_local_system_prefix(request("## This room", both))
    assert notice["end"] == "[END SYSTEM NOTICE 3]" and messages[1]["content"].endswith("\n[END SYSTEM NOTICE 3]\n\n" + both)


def test_a_leading_input_text_part_keeps_the_notice_in_the_built_in_body(tmp_path, monkeypatch, data_root):
    """The built-in lane sends only ``text`` parts: a task whose first part is ``input_text`` still reaches its final
    body with the notice and the moved room before the person's words."""
    from ouroboros import send_clock as sc, usage_accounting as ua

    rows = _turns(tmp_path, monkeypatch)[0]
    rows[1] = {**rows[1], "content": [{"type": "input_text", "text": SAID[0]}]}
    lane = _local_lane(data_root, monkeypatch)
    with ua.usage_scope(_scope(data_root)), ua.bind_physical_attempt_context(_nano(16_384)), sc.MainSendClock(None).bound():
        lane["client"]._chat_local(copy.deepcopy(rows), None, max_tokens=4096, tool_choice="auto")
    [sent] = lane["sent"]
    _assert_local_layout(rows, sent["messages"], SAID[0])


def test_native_ollama_carries_the_notice_on_the_first_images_row(install_http):
    """Native ``/api/chat`` splits mixed content into rows (Ollama's own reader does): the notice opening a message that
    starts with an image rides that image's row, so the final body keeps the rows it had without the notice and the
    other parts keep their order."""
    from tests._ollama import chat

    server = install_http(OllamaHTTP())
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,QQ=="}}
    system = {"role": "system", "content": [{"type": "text", "text": "governance"}, {"type": "text", "text": "room"}],
              STABLE_PREFIX_BLOCKS_KEY: 1}
    notice = {"role": "user", "content": NOTICE + "room" + CLOSING + "\n\n", "images": ["QQ=="]}
    for parts, after in (([image], []), ([image, {"type": "text", "text": "What is it?"}, image],
                                         [{"role": "user", "content": "What is it?"},
                                          {"role": "user", "content": "", "images": ["QQ=="]}])):
        chat(messages=[copy.deepcopy(system), {"role": "user", "content": parts}])
        assert server.posts[-1]["messages"] == [{"role": "system", "content": "governance"}, notice, *after]


def test_an_image_then_input_text_keeps_every_part_on_every_local_lane(install_http):
    """A first user turn of an image, then ``input_text``: the notice leads as a part of its own and every local lane
    keeps the person's words, as plain ``text`` (a local lane keeps no ``input_text``). /v1 sends the parts in order,
    native Ollama the notice on the image's row and the words on their own, the built-in model one string with one
    blank line between the notice, the image's marker and the words."""
    from ouroboros.llm_messages import own_lane_image_marker
    from ouroboros.llm_openai_compatible import project_route_system
    from tests._ollama import chat

    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,QQ=="}}
    rows = [{"role": "system", "content": [{"type": "text", "text": "governance"}, {"type": "text", "text": "room"}],
             STABLE_PREFIX_BLOCKS_KEY: 1}, {"role": "user", "content": [image, {"type": "input_text", "text": "Describe it."}]}]
    notice = local_notice("room")
    target = {"provider": "openai-compatible", "base_url": "http://127.0.0.1:8080/v1"}
    assert project_route_system(target, copy.deepcopy(rows))[1]["content"] == [
        {"type": "text", "text": notice + "\n\n"}, image, {"type": "text", "text": "Describe it."}]
    server = install_http(OllamaHTTP())
    chat(messages=copy.deepcopy(rows))
    assert server.posts[-1]["messages"][1:] == [{"role": "user", "content": notice + "\n\n", "images": ["QQ=="]},
                                                 {"role": "user", "content": "Describe it."}]
    built = LLMClient.__new__(LLMClient)._build_local_candidate(copy.deepcopy(rows), None, 512, "auto")[1]
    assert built["messages"][1]["content"] == "\n\n".join((notice, own_lane_image_marker("local llama.cpp"), "Describe it."))


_IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,QQ=="}}


@pytest.mark.parametrize("content,after", [
    ("Hi", "Hi"),
    ([{"type": "text", "text": "Look"}, _IMAGE], "Look\n\n{marker}"),
    ([_IMAGE, {"type": "text", "text": "What is on it?"}], "{marker}\n\nWhat is on it?"),
    ([{**_IMAGE, "_caption": "a red sign"}], "{marker}"),
    ([{"type": "text", "text": ""}, {"type": "text", "text": "Hi"}], "\n\nHi"),
    ([{"type": "text", "text": ""}, _IMAGE], "\n\n{marker}"),
])
def test_the_built_in_model_sends_the_persons_turn_one_blank_line_after_the_notice(content, after):
    """The built-in model folds the first user turn into one string: the notice, one blank line, then the turn exactly
    as that lane sends it when nothing moved. A notice leading as a part of its own (``"own"``, before an image) adds
    no blank line of its own (ef0d63a6 sent two); a person's empty first text part (``"lead"``) keeps the blank line
    its fold gives it, the bytes ef0d63a6 sent (15bec27a dropped it)."""
    from ouroboros.llm_messages import own_lane_image_marker

    build = LLMClient.__new__(LLMClient)._build_local_candidate
    rows = [{"role": "system", "content": [{"type": "text", "text": "governance"}, {"type": "text", "text": "room"}],
             STABLE_PREFIX_BLOCKS_KEY: 1}, {"role": "user", "content": copy.deepcopy(content)}]
    plain = build([{"role": "system", "content": "governance"}, {"role": "user", "content": copy.deepcopy(content)}],
                  None, 512, "auto")[1]["messages"][1]["content"]
    sent = build(rows, None, 512, "auto")[1]["messages"][1]["content"]
    assert sent == local_notice("room") + "\n\n" + after.format(marker=own_lane_image_marker("local llama.cpp")) == (
        local_notice("room") + "\n\n" + plain)


@pytest.mark.parametrize("lane", ["OpenAI split", "/v1", "Ollama"])
def test_a_reused_target_keeps_no_earlier_builds_shape(lane):
    """Each send copy stamps its own shape on the per-call target (``wire_layout``). Built again where nothing moves, a
    reused target keeps none of an earlier build's, so the attempt it records names no notice
    (``llm_attempt._attempt_request``): the OpenAI-family split, a person's own server on /v1 and native Ollama. The
    attempt carries where /v1's or Ollama's one system string holds its blocks only from the build that folded them."""
    from ouroboros.llm_attempt import _attempt_request
    from ouroboros.llm_messages import project_declared_system_prefix
    from ouroboros.llm_ollama import _prepare
    from ouroboros.llm_openai_compatible import project_route_system
    from tests._ollama import TARGET

    blocks = [{"type": "text", "text": "governance"}, {"type": "text", "text": "room"}]
    declared = [{"role": "system", "content": blocks, STABLE_PREFIX_BLOCKS_KEY: 1}, {"role": "user", "content": "Hi"}]
    plain = [{"role": "system", "content": "governance"}, {"role": "user", "content": "Hi"}]
    target = {"OpenAI split": {"provider": "openai", "resolved_model": "gpt-x"},
              "/v1": {**TARGET, "base_url": "http://127.0.0.1:8080/v1"}, "Ollama": dict(TARGET)}[lane]
    for rows, moved in ((declared, True), (plain, False)):
        if lane == "OpenAI split":
            project_declared_system_prefix(target, copy.deepcopy(rows))
            assert target.get("wire_layout") == ({"system_prefix_split": True, "moved_blocks": 1} if moved else None)
            continue
        if lane == "/v1":
            sent = project_route_system(target, copy.deepcopy(rows))
            request = _attempt_request(target, {"model": "mock-model", "messages": sent, "max_tokens": 64})
        else:
            request = _prepare(target, copy.deepcopy(rows), None, "high", 64, "auto", None, False, None)[1]
        sealed = request.sealed_layout or {}
        assert ("wire_layout" in target, "local_notice" in sealed) == (moved, moved)
        assert sealed.get("system_spans") == ([[0, 10]] if moved and lane != "OpenAI split" else None)


def test_a_target_moved_from_a_local_server_to_a_public_gateway_keeps_no_local_shape():
    """Neon r6 advisory: a target built for the person's own server, then sent to a public gateway speaking the same
    API (neither a local server nor the OpenAI family), keeps none of the local build's notice (``wire_layout``)."""
    from ouroboros.llm_openai_compatible import project_route_system
    from tests._ollama import TARGET

    blocks = [{"type": "text", "text": "governance"}, {"type": "text", "text": "room"}]
    declared = [{"role": "system", "content": blocks, STABLE_PREFIX_BLOCKS_KEY: 1}, {"role": "user", "content": "Hi"}]
    target = {**TARGET, "base_url": "http://127.0.0.1:8080/v1"}
    project_route_system(target, copy.deepcopy(declared))
    assert target["wire_layout"]["local_stable_prefix"] is True
    target["base_url"] = "https://compat.invalid/v1"
    project_route_system(target, copy.deepcopy(declared))
    assert "wire_layout" not in target


@pytest.mark.parametrize("view", ["start", "rebound", "book map step", "selected view"])
def test_every_view_count_prices_the_notice_its_route_is_sent(tmp_path, monkeypatch, view):
    """A plan's view is counted as its own route sends it: on the person's own server the start's projections
    (``estimated_tokens``, ``calibrated_tokens``, ``cap_info["context_fit"]``), a rebound projection
    (``reproject_for_route``), a handbook map step (``memory_floor.step_book_map``) and a view the mind selected
    (``memory_floor.select_view``, Neon r6) price the notice that opens the task; on a public gateway speaking the
    same API none does."""
    from ouroboros import memory_floor
    from ouroboros.context_fit import _request_tokens

    for base_url, local in (("http://127.0.0.1:8080/v1", True), ("https://compat.invalid/v1", False)):
        plan = _start(tmp_path, monkeypatch, 80_000, base_url, mode="nano", required=True)
        assert plan.initial_mode == "nano", base_url
        rows = plan.messages_for("nano") if view == "rebound" else None
        shown = (plan if view == "start" else memory_floor.step_book_map(plan, "nano") if view == "book map step"
                 else memory_floor.select_view(plan, "nano", []) if view == "selected view"
                 else plan.reproject_for_route(window_tokens=plan.window_tokens, known_window=True, ratio=1.0,
                                               output_reserve=plan.output_reserve_tokens, tool_schemas=TOOLS,
                                               start_mode="nano", current_messages=rows)).projection("nano")
        args = (json.loads(shown.system_content_json), shown.user_content_json or plan.user_content_json)
        if view == "selected view":  # its count reads the plan's own rows and no supplementary messages
            rows = plan.messages_for("nano")
        options = {"supplementary_messages_json": "[]" if view == "selected view"
                   else plan.core.supplementary_messages_json, "current_messages": rows, "room_data": shown.room_data}
        priced = _request_tokens(*args, **options, provider=plan.provider, base_url=plan.route_base_url)
        unpriced = _request_tokens(*args, **options)
        assert shown.estimated_tokens == priced and (priced > unpriced if local else priced == unpriced), base_url
        assert shown.calibrated_tokens == int(priced * shown.calibration_ratio), base_url


def test_an_images_caption_counts_in_the_end_lines_choice():
    """An image's caption may stand in its place on a lane that cannot carry it: an end line the caption quotes is
    not the one the notice ends at."""
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,QQ=="}, "_caption": "A sign: [END SYSTEM NOTICE]"}
    rows = [{"role": "system", "content": [{"type": "text", "text": "governance"}, {"type": "text", "text": "room"}],
             STABLE_PREFIX_BLOCKS_KEY: 1}, {"role": "user", "content": [image]}]
    assert split_local_system_prefix(rows)[0][1]["content"][0]["text"] == local_notice("room", "[END SYSTEM NOTICE 2]") + "\n\n"


def test_a_quoted_notice_before_an_image_keeps_its_own_native_row(install_http):
    """Only the notice the host put in rides an image's row (its insertion fact, ``part == "own"``): an answer, or a
    person's first turn on a send that moved nothing, quoting a notice before an image keeps one native row per part,
    as such a quote has on any other turn."""
    from ouroboros.llm_ollama_wire import native_messages
    from tests._ollama import chat

    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,QQ=="}}
    quote = local_notice("room") + "\n\n"
    rows = [{"role": "system", "content": "governance"}, {"role": "user", "content": [{"type": "text", "text": quote}, image]},
            {"role": "user", "content": "And this?"}, {"role": "assistant", "content": [{"type": "text", "text": quote}, image]}]
    shown = [{"role": "system", "content": "governance"}, {"role": "user", "content": quote},
             {"role": "user", "content": "", "images": ["QQ=="]}, {"role": "user", "content": "And this?"},
             {"role": "assistant", "content": quote}, {"role": "assistant", "content": "", "images": ["QQ=="]}]
    assert native_messages(copy.deepcopy(rows)) == shown
    server = install_http(OllamaHTTP())
    chat(messages=[{"role": "system", "content": [{"type": "text", "text": "governance"}, {"type": "text", "text": "room"}],
                    STABLE_PREFIX_BLOCKS_KEY: 1}, {"role": "user", "content": [image]}, *copy.deepcopy(rows[2:])])
    assert server.posts[-1]["messages"] == [
        {"role": "system", "content": "governance"}, {"role": "user", "content": quote, "images": ["QQ=="]}, *shown[3:]]


def test_the_tool_aware_projection_prices_the_plans_own_route_unless_told_another(tmp_path, monkeypatch):
    """``projected_tokens_with_tools`` without a provider prices this plan's own route at its own address: on a
    person's own server, the send that carries the notice, as the start prices it."""
    from ouroboros.context_fit import estimate_context_prompt_tokens

    local = "http://127.0.0.1:8080/v1"
    plan = _start(tmp_path, monkeypatch, 400_000, local)
    rows, ratio = plan.messages_for("max"), plan.projection("max").calibration_ratio
    sent = int(estimate_context_prompt_tokens(rows, TOOLS, provider="openai-compatible", base_url=local) * ratio)
    assert plan.provider == "openai-compatible" and plan.route_base_url == local
    assert plan.projected_tokens_with_tools("max", TOOLS) == plan.projected_tokens_with_tools(
        "max", TOOLS, provider=plan.provider) == sent != int(estimate_context_prompt_tokens(rows, TOOLS) * ratio)


def test_the_plan_prices_a_local_servers_notice_at_the_window_edge(tmp_path, monkeypatch):
    """At the smallest window where a public compatible gateway starts in Max, the person's own server starts lower: its
    send carries the notice. The plan's tool-aware projection prices that send at the plan's own address, so it
    promises no Max the start refuses."""
    from ouroboros.context_fit import estimate_context_prompt_tokens

    public, local = "https://compat.invalid/v1", "http://127.0.0.1:8080/v1"
    low, high = 20_000, 400_000
    while low < high:  # the smallest window that starts the public gateway's request in Max
        middle = (low + high) // 2
        low, high = (low, middle) if _start(tmp_path, monkeypatch, middle, public).initial_mode == "max" else (middle + 1, high)
    plan = _start(tmp_path, monkeypatch, high, local)
    assert _start(tmp_path, monkeypatch, high - 1, public).initial_mode != "max" and plan.initial_mode != "max"
    rows, ratio = plan.messages_for("max"), plan.projection("max").calibration_ratio
    sent = int(estimate_context_prompt_tokens(rows, TOOLS, provider="openai-compatible", base_url=local) * ratio)
    assert plan.projected_tokens_with_tools("max", TOOLS, provider="openai-compatible") == sent > int(
        estimate_context_prompt_tokens(rows, TOOLS, provider="openai-compatible", base_url=public) * ratio)


def test_the_projection_leaves_every_other_shape_alone():
    """Undeclared, string or single-block systems and a second leading system pass unchanged; without a declared
    head the whole changing block moves; a whitespace head is not a head; an emptied head leaves nothing apart."""
    from ouroboros.section_floor import reheaded

    stable = {"type": "text", "text": "governance", "cache_control": {"type": "ephemeral"}}
    task = {"role": "user", "content": "task"}

    def opened(text):
        return {"role": "user", "content": NOTICE + text + CLOSING + "\n\ntask"}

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
    assert whole == [{"role": "system", "content": [stable]}, opened("## This room\n\nrow")]
    blank = {"type": "text", "text": "  \n\n## This room", STABLE_HEAD_KEY: {"chars": 3}}
    assert split_local_system_prefix(declared(blank))[0][1:] == [opened(blank["text"])]
    changing = {"type": "text", "text": "maps\n\n## This room", STABLE_HEAD_KEY: {"chars": 4}}
    split = split_local_system_prefix(declared(changing))[0]
    assert split[0]["content"] == [stable, {"type": "text", "text": "maps"}]
    assert split[1:] == [opened("## This room")]
    narrowed = reheaded(changing, "maps", "map index, shorter")  # a yielded head (a book map's step)
    assert narrowed == {"type": "text", "text": "map index, shorter\n\n## This room", STABLE_HEAD_KEY: {"chars": 18}}
    assert split_local_system_prefix(declared(narrowed))[0][0]["content"][-1]["text"] == "map index, shorter"
    emptied = reheaded(changing, "maps", "")
    assert emptied == {"type": "text", "text": "## This room"} and changing["text"] == "maps\n\n## This room"
    assert split_local_system_prefix(declared(emptied))[0] == [{"role": "system", "content": [stable]}, opened("## This room")]
    assert STABLE_HEAD_KEY not in reheaded({"type": "text", "text": "maps", STABLE_HEAD_KEY: {"chars": 4}}, "maps", "m")


def test_the_notice_opens_the_task_in_its_own_shape():
    """The person's message keeps its shape and parts after the notice: a string stays a string, a leading text part
    takes the notice, an image first gets a text part before it; the task's own keys stay. With no user message right
    after the system one the notice is a user message of its own, so a turn after the system one is always a user
    one. The canonical rows are never changed."""
    stable = {"type": "text", "text": "governance"}
    system = {"role": "system", "content": [stable, {"type": "text", "text": "room"}], STABLE_PREFIX_BLOCKS_KEY: 1}
    notice = NOTICE + "room" + CLOSING
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    shapes = [
        ({"role": "user", "content": [{"type": "text", "text": "look", "cache_control": {"type": "ephemeral"}}, image],
          "cache_control": {"type": "ephemeral"}},
         [{"type": "text", "text": notice + "\n\nlook", "cache_control": {"type": "ephemeral"}}, image]),
        ({"role": "user", "content": [image, {"type": "text", "text": "what is it?"}]},
         [{"type": "text", "text": notice + "\n\n"}, image, {"type": "text", "text": "what is it?"}]),
        ({"role": "user", "content": None}, notice + "\n\n"),
    ]
    for task, content in shapes:
        rows = [copy.deepcopy(system), task]
        before = copy.deepcopy(rows)
        sent, moved = split_local_system_prefix(rows)
        assert moved == 1 and rows == before
        assert sent == [{"role": "system", "content": [stable]}, {**task, "content": content}]
    answer = {"role": "assistant", "content": "earlier"}
    for rest in ([answer], []):
        assert split_local_system_prefix([copy.deepcopy(system), *rest])[0] == [
            {"role": "system", "content": [stable]}, {"role": "user", "content": notice}, *rest]


def test_the_first_rounds_clock_line_ends_the_turns_message_as_the_next_round_puts_its_kept_row(
        tmp_path, monkeypatch, install_http, data_root):
    """Paged (``local_request_pages``): on every local lane the first round's clock line ends the turn's message, after
    each lane's own conversions (a sealed copy's text block, the built-in model's strings, native Ollama's rows), and
    the next round's projection glues the kept row there: that round repeats the first one's messages up to the turn's
    message byte for byte, its own clock line a row of its own at the end."""
    from ouroboros import send_clock as sc, usage_accounting as ua
    from ouroboros.context_budget import bound_host_row
    from ouroboros.llm_messages import TURN_SEPARATOR

    rows = _turns(tmp_path, monkeypatch)[0]
    call = {"role": "assistant", "content": "", "tool_calls": [copy.deepcopy(CALL)]}
    result = {"role": "tool", "tool_call_id": CALL["id"], "name": "get_value", "content": "42"}
    llama, client, ollama, bodies = LlamaCppHTTP(), LLMClient(), OllamaHTTP(), []

    def server(request):
        if request.method == "POST" and request.url.path == "/v1/chat/completions":
            bodies.append(json.loads(request.content))
        return llama(request)

    def rounds(send, posts):
        """The first round and the next, each sent under its own clock line."""
        with sc.MainSendClock(sc.SendClockPolicy("UTC")).bound():
            first = send(copy.deepcopy(rows))
        wire = posts[-1]["messages"]
        note = _text(wire[-1]["content"]).rsplit(TURN_SEPARATOR, 1)[-1]
        assert note.startswith(sc.CLOCK_NOTE_PREFIX), _text(wire[-1]["content"])[-200:]
        later = [*copy.deepcopy(rows), bound_host_row(sc.CLOCK_ROW_NAME, note), call, result]
        with sc.MainSendClock(sc.SendClockPolicy("UTC")).bound():
            send(later)
        return first, wire, posts[-1]["messages"]

    for lane, handler, base_url, posts in (("llama.cpp /v1", server, "http://127.0.0.1:18080/v1", bodies),
                                           ("Ollama /api/chat", ollama, "http://127.0.0.1:11434/v1", ollama.posts)):
        install_http(handler)
        _compatible_target(monkeypatch, base_url)
        usage, one, two = rounds(lambda request: client.chat(request, "openai-compatible::mock-model", tools=TOOLS,
                                                              reasoning_effort="high", max_tokens=64,
                                                              no_proxy=True)[1], posts)
        last = usage["wire_layout"]["notice"]["message"]
        assert [_text(row["content"]) for row in two[:last + 1]] == [_text(row["content"]) for row in one], lane
        assert _text(two[-1]["content"]).startswith(sc.CLOCK_NOTE_PREFIX) and two[-1]["role"] == "user", lane
    local = _local_lane(data_root, monkeypatch)
    local["window"] = 262_144  # a window that holds the frames beside the reply's floor

    def built_in(request):
        with ua.usage_scope(_scope(data_root)), ua.bind_physical_attempt_context(_nano(262_144)):
            return local["client"]._chat_local(request, None, max_tokens=4096, tool_choice="auto")[1]

    usage, one, two = rounds(built_in, local["sent"])
    last = usage["wire_layout"]["notice"]["message"]
    assert [row["content"] for row in two[:last + 1]] == [row["content"] for row in one], "built-in"
    assert local["sent"][-2]["extra_body"]["ouroboros_turn_start"] == last == local["sent"][-1]["extra_body"][
        "ouroboros_turn_start"]
