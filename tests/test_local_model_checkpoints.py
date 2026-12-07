"""The built-in model's partial-state checkpoints (``ouroboros.local_model_checkpoints``), offline and model-free.

In the order they are run: the boundaries on Qwen3.5's real template with the installed llama-cpp-python, the count
route's contract, the reply's fields through the vendor's own FastAPI route, and the reuse itself on a stand-in
``Llama`` whose memory behaves as a hybrid model's does (a recurrent part that cannot be trimmed back, attention
cells that can). The first three need the real library and are skipped without it; the stand-in needs none."""

import ctypes
import inspect
import itertools
import json
import pathlib
import struct
import sys
import weakref
from types import ModuleType, SimpleNamespace

import pytest

from ouroboros import local_model_checkpoints as checkpoints
from ouroboros import local_model_server
from ouroboros._usage_response import cache_read_count, malformed_token_counts

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "local_reasoning" / "llama-b12421-qwen35-9b-chat-template.jinja"
OPENING = "<|im_start|>assistant\n<think>\n"
TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Read.", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}}}}}]
EOG = 7
try:  # the vendor keeps the evaluated tokens in a numpy array: the stand-in does too where numpy is installed
    import numpy
except ImportError:
    numpy = None
_STATE = struct.Struct("<qq")


class _Memory:
    """A context's memory: attention cells by position and, in a hybrid model, a recurrent state that only moves
    forward. ``kv_cache_seq_rm`` answers as ``llama_memory_hybrid::seq_rm`` does: no trim into the recurrent part."""

    def __init__(self, hybrid: bool, state_size: int = 64):
        self.hybrid, self.state_size = hybrid, state_size
        self.cells, self.state = [], (-1, 17)
        self.decoded = self.saves = self.restores = self.clears = 0
        self.refuse_restore = self.refuse_trim = self.refuse_save = False

    def kv_cache_seq_rm(self, seq_id, p0, p1):
        assert seq_id == -1 and p1 == -1  # the vendor's own spelling of "this sequence, from p0 on"
        if self.refuse_trim and 0 < p0 < len(self.cells):
            return False
        if self.hybrid:
            if 0 < p0 <= self.state[0]:
                return False
            if p0 == 0:
                self.state = (-1, 17)
        del self.cells[p0:]
        return True

    def clear(self):
        self.cells, self.state = [], (-1, 17)
        self.clears += 1

    def decode(self, tokens, n_past):
        if len(self.cells) != n_past or (self.hybrid and self.state[0] != n_past - 1):
            raise RuntimeError("decode on a memory that does not end where the batch starts")
        for token in tokens:
            position, value = self.state
            self.cells.append((token * 31 + len(self.cells)) % 9973)
            self.state = (position + 1, (value * 1103515245 + token + 12345) % 2 ** 31)
        self.decoded += len(tokens)

    def sample(self) -> int:
        cells = sum(cell * (index + 1) for index, cell in enumerate(self.cells))
        return (cells ^ (self.state[1] if self.hybrid else 0)) % 1000


class FakeLlama:
    """``Llama`` as far as a chat needs it, with 0.3.38's control flow in ``generate`` and ``_create_completion``:
    the window check and the vendor cache before ``generate``, the prefix match, the trim, the reset."""

    def __init__(self, hybrid: bool = True, n_ctx: int = 4096, state_size: int = 64):
        self._is_hybrid, self._is_recurrent, self.cache = hybrid, False, None
        self._ctx = self.ctx = _Memory(hybrid, state_size)
        self.input_ids = [0] * n_ctx if numpy is None else numpy.zeros(n_ctx, dtype=numpy.intc)
        self._n_ctx, self.n_tokens, self._requires_eval = n_ctx, 0, True
        self._model, self.context_params = SimpleNamespace(vocab=None), SimpleNamespace(embeddings=False)
        self.verbose, self.chat_handler, self.chat_format, self._chat_handlers = False, None, "fixture", {}
        self.resets, self.prompts, self.closed = 0, [], 0

    @property
    def _input_ids(self):
        return self.input_ids[:self.n_tokens]

    def tokenize(self, text, add_bos=True, special=False):
        assert not add_bos and special
        return list(text)

    def reset(self):
        self.n_tokens, self._requires_eval = 0, True
        self.resets += 1
        if self._is_hybrid or self._is_recurrent:
            self._ctx.clear()

    def eval(self, tokens):
        tokens = list(tokens)
        self._ctx.kv_cache_seq_rm(-1, self.n_tokens, -1)
        self._ctx.decode(tokens, self.n_tokens)
        self.input_ids[self.n_tokens:self.n_tokens + len(tokens)] = tokens
        self.n_tokens += len(tokens)
        self._requires_eval = False

    def generate(self, tokens, reset=True, **_sampling):
        tokens = list(tokens)
        if reset and self.n_tokens > 0:
            longest = checkpoints.common_prefix([int(token) for token in self._input_ids], tokens)
            consumed = longest == len(tokens)
            if self.n_tokens == len(tokens) and consumed and not self._requires_eval:
                reset, tokens, reuse = False, [], 0
            else:
                reuse = longest - 1 if consumed else longest
            if reuse > 0 and self._ctx.kv_cache_seq_rm(-1, reuse, -1):
                reset, tokens, self.n_tokens, self._requires_eval = False, tokens[reuse:], reuse, True
        if reset:
            self.reset()
        try:
            while True:
                self.eval(tokens)
                token = self._ctx.sample()
                yield token
                tokens = [token]
        finally:
            self.closed += 1

    def embed(self, text):
        if self.context_params.embeddings is False:  # the vendor's own refusal, before it touches the memory
            raise RuntimeError("Llama model must be created with embedding=True to call this method")
        self._ctx.clear()
        self.reset()
        return [0.0]

    def _create_completion(self, prompt, stream, max_tokens):
        if len(prompt) >= self._n_ctx:
            raise ValueError(f"Requested tokens ({len(prompt)}) exceed context window of {self._n_ctx}")
        self.prompts.append(list(prompt))
        base = {"id": "cmpl-fixture", "object": "text_completion", "created": 1, "model": "fixture"}
        written, finish = [], "length"
        for token in self.generate(prompt):
            if token == EOG:
                finish = "stop"
                break
            written.append(token)
            if stream:
                yield {**base, "choices": [{"text": f"{token} ", "index": 0, "logprobs": None, "finish_reason": None}]}
            if len(written) >= max_tokens:
                break
        if stream:
            yield {**base, "choices": [{"text": "", "index": 0, "logprobs": None, "finish_reason": finish}]}
            return
        yield {**base, "choices": [{"text": " ".join(map(str, written)), "index": 0, "logprobs": None,
                                    "finish_reason": finish}],
               "usage": {"prompt_tokens": len(prompt), "completion_tokens": len(written),
                         "total_tokens": len(prompt) + len(written)}}

    def create_completion(self, prompt, stream=False, max_tokens=16, **_sampling):
        chunks = self._create_completion(list(prompt), stream, max_tokens or 6)
        return chunks if stream else next(chunks)

    def create_chat_completion(self, **kwargs):
        return self._chat_handlers[self.chat_format](llama=self, **kwargs)


def _partial_state_functions(target) -> None:
    def size(ctx, seq_id, flags):
        assert seq_id == 0 and flags == 1
        return ctx.state_size if ctx.hybrid else 8  # a plain transformer's partial state is its header

    def get(ctx, destination, size, seq_id, flags):
        assert seq_id == 0 and flags == 1 and size == ctx.state_size
        if ctx.refuse_save:  # the library's answer to an error
            return 0
        ctypes.memmove(destination, _STATE.pack(*ctx.state).ljust(size, b"\0"), size)
        ctx.saves += 1
        return size

    def put(ctx, source, size, seq_id, flags):
        assert seq_id == 0 and flags == 1
        position, value = _STATE.unpack(bytes(source[:_STATE.size]))
        if ctx.refuse_restore:  # half read: the position moved, the state is not the saved one
            ctx.state = (position, 0)
            return size - 1
        ctx.state = (position, value)
        ctx.restores += 1
        return size

    target.llama_state_seq_get_size_ext, target.llama_state_seq_get_data_ext = size, get
    target.llama_state_seq_set_data_ext = put


class FakeFormatter:
    """A Jinja formatter's contract: the generation switch is the formatter's field (a render keyword of that name
    is a ``TypeError``, as in the vendor's), a conversation without a user query is refused, as Qwen's refuses it."""

    clock = None  # an iterator makes every render differ, as a template reading the time does

    def __init__(self, template, eos_token, bos_token, add_generation_prompt=True, stop_token_ids=None):
        self.template, self.eos_token, self.bos_token = template, eos_token, bos_token
        self.add_generation_prompt, self.stop_token_ids = add_generation_prompt, stop_token_ids

    def __call__(self, *, messages, functions=None, function_call=None, tools=None, tool_choice=None, **kwargs):
        if "add_generation_prompt" in kwargs:
            raise TypeError("render() got multiple values for keyword argument 'add_generation_prompt'")
        if not any(message["role"] == "user" for message in messages):
            raise ValueError("No user query found in messages.")
        text = f"[{len(tools or [])} tools]" + "".join(
            f"<{message['role']}>{str(message.get('content') or '').strip()}</>" for message in messages)
        if self.clock is not None:
            text += f"<clock {next(self.clock)}>"
        if self.add_generation_prompt:
            text += "<assistant><think>" + ("</think>" if kwargs.get("enable_thinking") is False else "")
        return SimpleNamespace(prompt=text, added_special=True, stop=None, stopping_criteria=None)


def _fake_vendor_handler(chat_formatter):
    def chat_completion_handler(*, llama, messages, functions=None, function_call=None, tools=None, tool_choice=None,
                                stream=False, max_tokens=None, **kwargs):
        result = chat_formatter(messages=messages, functions=functions, function_call=function_call, tools=tools,
                                tool_choice=tool_choice, **kwargs)
        prompt = llama.tokenize(result.prompt.encode("utf-8"), add_bos=not result.added_special, special=True)
        done = llama.create_completion(prompt=prompt, stream=stream, max_tokens=max_tokens)
        if not stream:
            return {"id": "chat" + done["id"], "object": "chat.completion", "created": 1, "model": "fixture",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": done["choices"][0]["text"]},
                                 "finish_reason": done["choices"][0]["finish_reason"]}], "usage": done["usage"]}
        return ({"id": "chat" + chunk["id"], "object": "chat.completion.chunk", "created": 1, "model": "fixture",
                 "choices": [{"index": 0, "delta": {"content": chunk["choices"][0]["text"]},
                              "finish_reason": chunk["choices"][0]["finish_reason"]}]} for chunk in done)

    return chat_completion_handler


@pytest.fixture
def stand_in(monkeypatch):
    """A ``llama_cpp`` that is only the stand-in: its ``Llama`` patched as ``main`` patches the vendor's. Returns
    ``chat`` serves one request through the model's own ``create_chat_completion``, as the server does."""
    module = ModuleType("llama_cpp")
    module.LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY = 1
    module.llama_perf_context_reset = lambda ctx: None
    module.llama_vocab_is_eog = lambda vocab, token: token == EOG
    module.llama_chat_format = SimpleNamespace(
        Jinja2ChatFormatter=FakeFormatter, chat_formatter_to_chat_completion_handler=_fake_vendor_handler,
        get_chat_completion_handler=lambda name: None)
    _partial_state_functions(module)

    class Llama(FakeLlama):
        pass

    module.Llama = Llama
    monkeypatch.setitem(sys.modules, "llama_cpp", module)
    monkeypatch.delenv(checkpoints.CACHE_MAX_MIB_ENV, raising=False)
    checkpoints.install_hybrid_checkpoints()
    local_model_server.install_checkpointed_chat()
    formatter = FakeFormatter("fixture", "</s>", "<s>")

    def chat(llama, messages, *, stream=False, arguments=None, formatter=formatter, **request):
        if getattr(llama, "formatter", None) is not formatter:  # the handler the library builds from the formatter
            llama.formatter = formatter
            llama._chat_handlers = {"fixture": _fake_vendor_handler(
                local_model_server.formatter_with_request_arguments(formatter))}
        with local_model_server._bound_template_arguments(arguments or {}):
            return llama.create_chat_completion(messages=messages, stream=stream, **request)

    return SimpleNamespace(module=module, Llama=Llama, chat=chat, formatter=formatter)


def _conversation(user: str, *rest) -> list:
    return [{"role": "system", "content": "You are the built-in model. " * 4}, {"role": "user", "content": user},
            *rest]


def _text(reply) -> str:
    return reply["choices"][0]["message"]["content"]


def _cached(reply):
    return cache_read_count(reply["usage"])


# 1. The formatter and the boundaries, on Qwen3.5's own template with the installed library.


@pytest.fixture
def served(monkeypatch):
    """The installed library patched as ``main`` patches it, restored after the test."""
    llama = pytest.importorskip("llama_cpp")
    chat_format = llama.llama_chat_format
    monkeypatch.setattr(chat_format.Jinja2ChatFormatter, "__call__", chat_format.Jinja2ChatFormatter.__call__)
    monkeypatch.setattr(chat_format, "chat_formatter_to_chat_completion_handler",
                        chat_format.chat_formatter_to_chat_completion_handler)
    monkeypatch.setattr(llama.Llama, "generate", llama.Llama.generate)
    monkeypatch.setattr(llama.Llama, "create_chat_completion", llama.Llama.create_chat_completion)
    monkeypatch.delenv(checkpoints.CACHE_MAX_MIB_ENV, raising=False)
    local_model_server.install_served_formatter_call()
    checkpoints.install_hybrid_checkpoints()
    local_model_server.install_checkpointed_chat()
    formatter = chat_format.Jinja2ChatFormatter(FIXTURE.read_text(encoding="utf-8"), "<|im_end|>", "<|endoftext|>")
    handler = chat_format.chat_formatter_to_chat_completion_handler(formatter)
    return SimpleNamespace(llama=llama, formatter=formatter, handler=handler,
                           chat_formatter=inspect.getclosurevars(handler).nonlocals["chat_formatter"])


class _Bytes:
    """A tokenizer of one token a byte: a boundary in tokens is a boundary in the prompt's bytes."""
    resets = 0

    def tokenize(self, text, add_bos, special):
        assert not add_bos and special
        return list(text)

    def reset(self):
        self.resets += 1


def _plan(served, messages, arguments=None, **request):
    request = {"functions": None, "function_call": None, "tools": None, "tool_choice": None, **request}
    with local_model_server._bound_template_arguments(arguments or {}):
        plan = checkpoints.plan_boundaries(_Bytes(), served.chat_formatter, messages, arguments or {}, None, **request)
        prompt = served.chat_formatter(messages=messages, **request).prompt.encode("utf-8")
    assert plan.prompt == list(prompt)
    return plan, {role: (prompt[:at].decode("utf-8"), prompt[at:].decode("utf-8")) for role, at in plan.bps.items()}


@pytest.mark.parametrize("user", ["How many apples?", "\u2060starts as the first probe does", "  \u2061 and the other",
                                  [{"type": "text", "text": "in parts"}]])
def test_the_boundaries_of_qwen35s_own_template_are_the_first_user_text_and_the_replys_opening(served, user):
    messages = [{"role": "system", "content": "You are Ouroboros."}, {"role": "user", "content": user}]
    for request in ({}, {"tools": TOOLS}):
        plan, cut = _plan(served, messages, **request)
        assert set(plan.bps) == {"H0", "G"}  # neither "No user query found" nor a second ``add_generation_prompt``
        before, after = cut["H0"]
        assert before.endswith("You are Ouroboros.<|im_end|>\n<|im_start|>user\n")
        assert after.endswith("<|im_end|>\n" + OPENING) and after.count("<|im_start|>") == 1
        assert ("read_file" in before) is bool(request)
        assert cut["G"][1] == OPENING and cut["G"][0].endswith("<|im_end|>\n")
    closed, cut = _plan(served, messages, {"enable_thinking": False})
    assert cut["G"][1] == "<|im_start|>assistant\n<think>\n\n</think>\n\n" and cut["H0"][0].endswith("user\n")


def test_a_tool_round_keeps_the_first_boundary_and_moves_the_replys_opening(served):
    first = [{"role": "system", "content": "You are Ouroboros."}, {"role": "user", "content": "Read /x."}]
    call = {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {
        "name": "read_file", "arguments": json.dumps({"path": "/x"})}}]}
    second = [*first, call, {"role": "tool", "tool_call_id": "call_1", "content": "the file"}]
    one, cut_one = _plan(served, first, tools=TOOLS)
    two, cut_two = _plan(served, second, tools=TOOLS)
    assert one.bps["H0"] == two.bps["H0"] and one.epoch[1:] == two.epoch[1:]
    assert two.prompt[:one.bps["G"]] == one.prompt[:one.bps["G"]]  # the round before is a beginning of this one
    assert two.bps["G"] > one.bps["G"] and cut_two["G"][1] == OPENING and "/x" in cut_two["G"][0]
    assert _plan(served, first)[0].epoch[1:] != one.epoch[1:]  # other tools: another family of prompts


def test_a_template_that_refuses_one_boundarys_render_loses_that_boundary_alone(served):
    """A render the template refuses leaves its boundary out; the other stays and nothing is reset."""
    formatter = type(served.formatter)(
        "{% if messages[1].content.startswith('\u2060') %}{{ raise_exception('no probes here') }}{% endif %}"
        "{% for message in messages %}<{{ message.role }}>{{ message.content }}</>{% endfor %}"
        "{% if add_generation_prompt %}<assistant>{% endif %}", "</s>", "<s>")
    wrapped = local_model_server.formatter_with_request_arguments(formatter)
    model = _Bytes()
    plan = checkpoints.plan_boundaries(model, wrapped, [{"role": "system", "content": "s"},
                                                        {"role": "user", "content": "u"}])
    assert plan.bps == {"G": len("<system>s</><user>u</>")} and model.resets == 0
    no_system = checkpoints.plan_boundaries(model, served.chat_formatter, [
        {"role": "user", "content": "no system message in front"}])
    assert set(no_system.bps) == {"G"}  # ``H0`` is the boundary behind a system message
    with pytest.raises(ValueError, match="No user query"):  # the whole render's own refusal stays the request's
        checkpoints.plan_boundaries(model, served.chat_formatter, [{"role": "system", "content": "s"}])


# 2. The count route's contract.


def test_the_count_stays_exact_and_runs_no_model_with_both_patches_installed(served):
    """``measure_chat_input`` knows the generic handler by its code and reads ``chat_formatter`` from its closure:
    the handler stays the one the library builds, its formatter carries the request's template arguments, and a
    count touches neither decoder nor states."""
    def never(*args, **kwargs):
        pytest.fail("a count must not generate, evaluate or touch a saved state")

    model = SimpleNamespace(
        chat_handler=None, chat_format="qwen", _chat_handlers={"qwen": served.handler}, n_ctx=lambda: 80000,
        tokenize=lambda text, *, add_bos, special: list(text), create_completion=never, generate=never, eval=never,
        reset=never, cache=None, _is_hybrid=True, _ctx=SimpleNamespace(kv_cache_seq_rm=never))
    payload = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], "tools": TOOLS,
               "chat_template_kwargs": {"enable_thinking": False}}
    result = local_model_server.measure_chat_input(model, payload)
    assert result["supported"] is True and result["input_is_exact"] is True and result["reason"] is None
    assert result["think_opened"] is False  # the request's own template argument reached the counted render
    assert local_model_server.measure_chat_input(model, {**payload, "chat_template_kwargs": {}})["think_opened"]
    assert not hasattr(model, checkpoints._CACHE_ATTRIBUTE)
    assert served.handler.__module__ == "llama_cpp.llama_chat_format"  # the library's own handler object
    assert local_model_server.served_chat_formatter(model) is served.chat_formatter
    assert getattr(served.llama.Llama.generate, "_ouroboros_checkpoints", False)
    assert getattr(served.llama.Llama.create_chat_completion, "_ouroboros_checkpoints", False)


def test_the_vendor_checks_the_window_and_its_cache_before_it_generates(served):
    """The states are put back inside ``generate``, so after these checks; recheck on a vendor upgrade."""
    embed = inspect.getsource(served.llama.Llama.embed.__wrapped__ if hasattr(
        served.llama.Llama.embed, "__wrapped__") else served.llama.Llama.embed)
    assert 0 < embed.index("must be created with embedding=True") < embed.index("kv_cache_clear")
    source = inspect.getsource(served.llama.Llama._create_completion)
    assert 0 < source.index("exceed context window") < source.index("if self.cache:") < source.index("self.generate(")
    vendor = inspect.getsource(served.llama.Llama.generate.__wrapped__)
    assert "self._ctx.kv_cache_seq_rm(-1, reuse_prefix, -1)" in vendor  # the trim a boundary turns into a no-op


# 3. The reply's fields as HTTP serializes them.


@pytest.fixture
def http(served, monkeypatch):
    """The vendor's own chat route over a stand-in model whose handler the owned factory built."""
    fastapi = pytest.importorskip("fastapi")
    server = pytest.importorskip("llama_cpp.server.app")
    from starlette.testclient import TestClient

    holder = SimpleNamespace()
    _partial_state_functions(holder)
    for name, function in vars(holder).items():
        monkeypatch.setattr(served.llama, name, function)
    monkeypatch.setattr(served.llama, "llama_perf_context_reset", lambda ctx: None)
    monkeypatch.setattr(served.llama, "llama_vocab_is_eog", lambda vocab, token: token == EOG)
    class Llama(FakeLlama):
        def create_chat_completion(self, **kwargs):  # the vendor's own method, as the stream route calls it
            return served.llama.Llama.create_chat_completion(self, **kwargs)

    checkpoints.install_hybrid_checkpoints(Llama)
    model = Llama()
    model._chat_handlers = {"fixture": served.handler}
    proxy = type("Proxy", (), {"_current_model": model, "__call__": lambda self, _name: model})()
    monkeypatch.setattr(server, "_llama_proxy", proxy)
    monkeypatch.setattr(server, "_server_settings", SimpleNamespace(api_key=None, interrupt_requests=False))

    [route] = [route for route in server.router.routes if getattr(route, "path", None) == "/v1/chat/completions"]
    for name in ("response_model", "response_field"):  # the vendor's one router: as it was, afterwards
        monkeypatch.setattr(route, name, getattr(route, name))

    def client(passthrough=True):
        if passthrough:
            local_model_server.drop_chat_response_model()  # before the app exists, as ``main`` does
        app = fastapi.FastAPI()
        app.include_router(server.router)
        app = local_model_server.with_measurement_route(app)
        return TestClient(local_model_server.with_template_arguments(app))

    return SimpleNamespace(client=client, model=model)


def _body(user: str, **more) -> dict:
    return {"model": "local-model", "max_tokens": 5, "messages": [
        {"role": "system", "content": "You are Ouroboros."}, {"role": "user", "content": user}], **more}


def test_the_serialized_reply_and_the_last_stream_chunk_carry_the_cached_tokens_the_host_reads(http):
    with http.client() as client:
        first = client.post("/v1/chat/completions", json=_body("one"))
        assert first.status_code == 200, first.text
        usage = json.loads(first.text)["usage"]
        assert usage["prompt_tokens_details"] == {"cached_tokens": 0} and cache_read_count(usage) == 0
        second_reply = client.post("/v1/chat/completions", json=_body("two"))
        second = json.loads(second_reply.text)["usage"]
        kept = len("<|im_start|>system\nYou are Ouroboros.<|im_end|>\n<|im_start|>user\n")
        assert second["prompt_tokens_details"] == {"cached_tokens": kept}
        assert cache_read_count(second) == kept and not malformed_token_counts(second)
        assert second["prompt_tokens"] > kept and second["completion_tokens"] > 0
        stats = client.get("/extras/cache_stats").json()
        assert stats["cache_n"] == kept and stats["prompt_n"] == second["prompt_tokens"] - kept
        assert stats["reason"] == "slot:H0" and set(stats["slots"]) == {"H0", "G"}
        assert stats["bytes"] == 128 + 4 * sum(stats["slots"].values())
        assert stats["id"] == json.loads(second_reply.text)["id"]  # whose numbers these are
        assert set(stats) == {"process_id", "id", "cache_n", "prompt_n", "prompt_ms", "save_ms", "restore_ms",
                              "tokenize_ms", "reason", "slots", "bytes"}

        stream = client.post("/v1/chat/completions", json=_body("three", stream=True))
        assert stream.status_code == 200, stream.text
        events = [line[len("data: "):] for line in stream.text.splitlines() if line.startswith("data: ")]
        assert events[-1] == "[DONE]"
        chunks = [json.loads(event) for event in events[:-1]]
        last = chunks[-1]
        assert last["choices"] == [] and last["object"] == "chat.completion.chunk"
        assert (last["id"], last["model"], last["created"]) == tuple(chunks[0][key] for key in ("id", "model", "created"))
        assert last["usage"]["prompt_tokens_details"] == {"cached_tokens": kept}
        assert cache_read_count(last["usage"]) == kept and not malformed_token_counts(last["usage"])
        written = sum(1 for chunk in chunks[:-1] if chunk["choices"][0]["delta"].get("content"))
        assert last["usage"]["completion_tokens"] == written > 0
        assert last["usage"]["total_tokens"] == last["usage"]["prompt_tokens"] + written
        assert all("usage" not in chunk and "timings" not in chunk for chunk in chunks[:-1])
        assert "timings" not in json.loads(first.text)
        assert client.get("/extras/cache_stats").json()["id"] == last["id"]


def test_the_vendors_own_response_model_would_drop_the_field(http):
    """Why ``drop_chat_response_model``: without it FastAPI serializes through the vendor's declared model, which
    names no ``prompt_tokens_details``."""
    with http.client(passthrough=False) as client:
        usage = json.loads(client.post("/v1/chat/completions", json=_body("one")).text)["usage"]
    assert "prompt_tokens_details" not in usage and cache_read_count(usage) is None


# 4. The reuse itself, on the stand-in hybrid model.


def test_a_warm_call_answers_as_a_cold_one_and_reads_only_what_changed(stand_in):
    first, second = _conversation("How many apples are in the basket?"), _conversation("And how many pears?")
    round_two = [*second, {"role": "assistant", "content": "I look."}, {"role": "tool", "content": "three pears"}]
    cold = {}
    for name, messages in (("second", second), ("round_two", round_two)):
        model = stand_in.Llama()
        cold[name] = stand_in.chat(model, messages, tools=TOOLS)
        assert _cached(cold[name]) == 0 and model.ctx.decoded >= len(model.prompts[-1])

    warm = stand_in.Llama()
    one = stand_in.chat(warm, first, tools=TOOLS)
    cache = getattr(warm, checkpoints._CACHE_ATTRIBUTE)
    boundary = cache.slots["H0"].n_tokens
    assert _cached(one) == 0 and cache.valid_slots().keys() == {"H0", "G"} and cache.last["reason"] == "cold"
    assert bytes(warm.prompts[-1][:boundary]).decode().endswith("<user>")

    before, resets = warm.ctx.decoded, warm.resets
    two = stand_in.chat(warm, second, tools=TOOLS)
    assert _text(two) == _text(cold["second"]) and two["usage"]["prompt_tokens"] == len(warm.prompts[-1])
    assert _cached(two) == boundary and cache.last["reason"] == "slot:H0" and warm.resets == resets
    assert warm.ctx.decoded - before < len(warm.prompts[-1]) - boundary + 8  # the rest of the prompt and the reply
    opening = cache.slots["G"].n_tokens
    assert bytes(warm.prompts[-1][opening:]).decode() == "<assistant><think>"

    before = warm.ctx.decoded
    three = stand_in.chat(warm, round_two, tools=TOOLS)
    assert _text(three) == _text(cold["round_two"]) and _cached(three) == opening
    assert cache.last["reason"] == "slot:G" and cache.last["cache_n"] == opening
    assert cache.last["prompt_n"] == len(warm.prompts[-1]) - opening and warm.resets == resets
    assert warm.ctx.decoded - before < len(warm.prompts[-1]) - opening + 8
    assert cache.bytes == 128 + 4 * (boundary + cache.slots["G"].n_tokens)  # two buffers and their token ids
    assert warm.ctx.saves == 2 + 1 + 1  # H0 and G, then G twice more: in place


def test_a_state_is_put_back_only_behind_a_beginning_of_the_live_sequence(stand_in):
    """Freshness: after another conversation was read, the states of the first are gone even though their tokens
    are a beginning of the next prompt; nothing saved in front of another sequence is ever put back."""
    model = stand_in.Llama()
    stand_in.chat(model, _conversation("first"))
    cache = getattr(model, checkpoints._CACHE_ATTRIBUTE)
    other = [{"role": "system", "content": "Another system message."}, {"role": "user", "content": "x"}]
    stand_in.chat(model, other)
    assert cache.last["reason"] == "no_hit" and cache.slots["H0"].ids.tolist() == model.prompts[-1][
        :cache.slots["H0"].n_tokens]
    back = stand_in.chat(model, _conversation("second"))
    assert _cached(back) == 0 and cache.last["reason"] == "no_hit"
    assert _text(back) == _text(stand_in.chat(stand_in.Llama(), _conversation("second")))


def _planned(model, tokens, bps):
    """One generation of ``tokens`` under a hand-made plan, as a chat whose prompt has these boundaries."""
    plan = checkpoints.CheckpointPlan(prompt=list(tokens), bps=dict(bps), epoch=("fixture",))
    checkpoints.cache_for(model).pending = plan
    return model.create_completion(tokens, max_tokens=4)["choices"][0]["text"], plan


def test_a_state_left_behind_by_an_older_prompt_is_dropped_before_the_live_sequence_grows_past_it(stand_in):
    """The state saved at 12 tokens of prompt A stays in memory when the next prompt has no boundary there. Prompt
    B leaves A after 5 tokens and the model reads on past 12: from then on the 12 tokens in front of that state are
    not the live ones, and a prompt C that starts as B does must never get A's state back."""
    first = list(range(100, 120))
    second = first[:5] + list(range(200, 220))
    third = second[:13] + list(range(300, 310))
    model = stand_in.Llama()
    _planned(model, first, {"H0": 5, "G": 12})
    cache = getattr(model, checkpoints._CACHE_ATTRIBUTE)
    assert cache.valid_slots() == {"H0": 5, "G": 12}
    _text_b, plan = _planned(model, second, {"H0": 5})
    assert plan.restored == 5 and cache.valid_slots() == {"H0": 5}
    text, plan = _planned(model, third, {"H0": 5})
    assert plan.restored == 5 and plan.stats["reason"] == "slot:H0"
    assert text == stand_in.Llama().create_completion(third, max_tokens=4)["choices"][0]["text"]


@pytest.mark.parametrize("foreign", ["completion", "embedding"])
def test_a_foreign_call_between_two_chats_drops_the_states(stand_in, foreign):
    """A completion that is not a chat leaves a live sequence the states were not saved in front of: they are
    dropped, the completion's own text is the vendor's, and the next chat does not put the first one's state back,
    however long their common beginning. An embedding calls no ``generate`` and ends in an empty sequence, which
    no state stands behind."""
    model = stand_in.Llama()
    stand_in.chat(model, _conversation("first"))
    cache = getattr(model, checkpoints._CACHE_ATTRIBUTE)
    boundary = cache.slots["H0"].n_tokens
    assert cache.valid_slots().keys() == {"H0", "G"}
    if foreign == "completion":  # its prompt starts as the chats do, through the first boundary and five tokens more
        prompt = model.prompts[-1][:boundary + 5] + [1, 2, 3]
        text = model.create_completion(prompt, max_tokens=3)["choices"][0]["text"]
        assert text and text == stand_in.Llama().create_completion(prompt, max_tokens=3)["choices"][0]["text"]
        assert cache.valid_slots() == {} and cache.last["reason"] == "foreign_eval"
    else:  # a chat-only context refuses an embedding before it touches the memory: the states still serve
        with pytest.raises(RuntimeError, match="embedding=True"):
            model.embed("text")
        after = stand_in.chat(model, _conversation("third"))
        assert _cached(after) == boundary and cache.last["reason"] == "slot:H0"
        assert _text(after) == _text(stand_in.chat(stand_in.Llama(), _conversation("third")))
        return
    restores = model.ctx.restores
    after = stand_in.chat(model, _conversation("third"))
    assert _cached(after) == 0 and model.ctx.restores == restores and cache.last["reason"] == "no_hit"
    assert _text(after) == _text(stand_in.chat(stand_in.Llama(), _conversation("third")))
    assert cache.valid_slots().keys() == {"H0", "G"}  # and it saved its own


def test_a_prompt_the_vendor_rendered_differently_is_read_whole(stand_in):
    """A template that reads the clock renders the vendor's prompt apart from the plan's: no state goes back, the
    reply reports no cached count (none was established), and it is the reply a cold model gives that prompt."""
    clocked = FakeFormatter("clock", "</s>", "<s>")
    clocked.clock = itertools.count()
    model = stand_in.Llama()
    stand_in.chat(model, _conversation("first"))
    cache = getattr(model, checkpoints._CACHE_ATTRIBUTE)
    reply = stand_in.chat(model, _conversation("second"), formatter=clocked)
    assert "prompt_tokens_details" not in reply["usage"] and cache.last["reason"] == "render_mismatch"
    assert cache.valid_slots() == {} and model.ctx.restores == 0
    cold = stand_in.Llama()
    assert _text(reply) == cold.create_completion(model.prompts[-1], max_tokens=6)["choices"][0]["text"]


def test_a_prompt_past_the_window_is_refused_by_the_vendor_before_any_state_moves(stand_in):
    model = stand_in.Llama(n_ctx=400)
    stand_in.chat(model, _conversation("first"))
    cache = getattr(model, checkpoints._CACHE_ATTRIBUTE)
    decoded, kept, live = model.ctx.decoded, cache.valid_slots(), model.n_tokens
    with pytest.raises(ValueError, match="exceed context window of 400"):
        stand_in.chat(model, _conversation("too long " * 60))
    assert (model.ctx.decoded, cache.valid_slots(), model.n_tokens) == (decoded, kept, live)
    assert model.ctx.restores == 0 and cache.pending is None
    assert _cached(stand_in.chat(model, _conversation("second"))) == kept["H0"]  # and the states still serve


def test_a_plain_transformer_keeps_the_vendors_own_trim_and_no_states(stand_in):
    """Applicability is the model's kind, not the size of its partial state (8 bytes of header here)."""
    model = stand_in.Llama(hybrid=False)
    assert stand_in.module.llama_state_seq_get_size_ext(model.ctx, 0, 1) == 8
    one = stand_in.chat(model, _conversation("first"))
    before = model.ctx.decoded
    two = stand_in.chat(model, _conversation("second"))
    assert "prompt_tokens_details" not in one["usage"] and "prompt_tokens_details" not in two["usage"]
    assert model.ctx.saves == model.ctx.restores == 0 and model.resets == 1
    assert model.ctx.decoded - before < len(model.prompts[-1]) // 2  # the vendor trimmed to the common beginning
    assert not getattr(model, checkpoints._CACHE_ATTRIBUTE).slots
    assert _text(two) == _text(stand_in.chat(stand_in.Llama(hybrid=False), _conversation("second")))
    chunks = list(stand_in.chat(model, _conversation("third"), stream=True))
    assert all(chunk["choices"] and "usage" not in chunk for chunk in chunks)  # the vendor's stream, unchanged


@pytest.mark.parametrize("off", ["library_0_3_19", "limit_zero", "vendor_cache", "embeddings"])
def test_a_library_without_partial_states_a_zero_limit_or_a_vendor_cache_reads_whole(stand_in, monkeypatch, off):
    if off == "library_0_3_19":
        for name in ("llama_state_seq_get_size_ext", "llama_state_seq_get_data_ext", "llama_state_seq_set_data_ext"):
            monkeypatch.delattr(stand_in.module, name)
    elif off == "limit_zero":
        monkeypatch.setenv(checkpoints.CACHE_MAX_MIB_ENV, "0")
    model = stand_in.Llama()
    if off == "vendor_cache":
        model.cache = object()
    if off == "embeddings":  # a context that serves embeddings: they clear the memory without passing ``generate``
        model.context_params.embeddings = True
    stand_in.chat(model, _conversation("first"))
    before = model.ctx.decoded
    reply = stand_in.chat(model, _conversation("second"))
    assert "prompt_tokens_details" not in reply["usage"] and model.ctx.saves == model.ctx.restores == 0
    assert model.ctx.decoded - before >= len(model.prompts[-1])  # the hybrid model's whole read, as before
    cold = stand_in.Llama()
    cold.cache, cold.context_params = model.cache, model.context_params
    assert _text(reply) == _text(stand_in.chat(cold, _conversation("second")))


def test_the_launch_environment_names_the_limit():
    assert checkpoints.with_cache_limit({"PATH": "/usr/bin"}) == {
        "PATH": "/usr/bin", checkpoints.CACHE_MAX_MIB_ENV: "160"}
    for given, read in (("0", 0), ("64", 64), (" 32 ", 32), ("-5", 0), ("a lot", 160), ("", 160)):
        assert checkpoints.cache_max_mib({checkpoints.CACHE_MAX_MIB_ENV: given}) == read
        assert checkpoints.with_cache_limit({checkpoints.CACHE_MAX_MIB_ENV: given})[
            checkpoints.CACHE_MAX_MIB_ENV] == str(read)


def test_short_of_memory_the_states_shrink_to_one_then_none_and_the_reply_stays(stand_in, monkeypatch):
    expected = _text(stand_in.chat(stand_in.Llama(), _conversation("second")))
    refusals = iter([True])  # the first buffer cannot be had; the next can

    def allocate(size):
        if next(refusals, False):
            raise MemoryError
        return bytearray(size)

    monkeypatch.setattr(checkpoints, "_allocate", allocate)
    model = stand_in.Llama()
    stand_in.chat(model, _conversation("first"))
    cache = getattr(model, checkpoints._CACHE_ATTRIBUTE)
    assert cache.roles == ["G"] and cache.valid_slots().keys() == {"G"}
    assert cache.bytes == 64 + 4 * cache.slots["G"].n_tokens
    reply = stand_in.chat(model, _conversation("second"))
    assert _text(reply) == expected and cache.last["reason"] == "no_hit" and _cached(reply) == 0

    def never(size):
        raise MemoryError

    monkeypatch.setattr(checkpoints, "_allocate", never)
    model = stand_in.Llama()
    stand_in.chat(model, _conversation("first"))
    cache = getattr(model, checkpoints._CACHE_ATTRIBUTE)
    assert cache.roles == [] and cache.slots == {} and cache.bytes == 0
    reply = stand_in.chat(model, _conversation("second"))  # no states any more: the vendor's own reply
    assert _text(reply) == expected and "prompt_tokens_details" not in reply["usage"]

    monkeypatch.setattr(checkpoints, "_allocate", bytearray)  # the limit itself: two states of 0.75 MiB under 1 MiB
    monkeypatch.setenv(checkpoints.CACHE_MAX_MIB_ENV, "1")
    model = stand_in.Llama(state_size=768 * 1024)
    stand_in.chat(model, _conversation("first"))
    cache = getattr(model, checkpoints._CACHE_ATTRIBUTE)
    assert cache.roles == ["G"] and 768 * 1024 < cache.bytes <= cache.max_bytes
    assert _text(stand_in.chat(model, _conversation("second"))) == expected


def test_the_limit_holds_while_a_state_is_replaced_or_given_up(stand_in, monkeypatch):
    """The owner's limit is on every moment, counted on the buffers that are really alive: one of another size is
    allocated only after the one it replaces is freed, and a state given up for it is freed at once, also the one
    this very request was put back from. On sizes alone, no model."""
    class Buffer(bytearray):  # its life can be watched
        pass

    monkeypatch.setenv(checkpoints.CACHE_MAX_MIB_ENV, "1")
    model = stand_in.Llama(state_size=400 * 1024)
    made, alive = [], []

    def allocate(size):
        buffer = Buffer(size)
        made.append(weakref.ref(buffer))
        alive.append(sum(len(held) for ref in made if (held := ref()) is not None))
        return buffer

    monkeypatch.setattr(checkpoints, "_allocate", allocate)
    stand_in.chat(model, _conversation("first"))
    cache = getattr(model, checkpoints._CACHE_ATTRIBUTE)
    assert cache.roles == ["H0", "G"] and alive == [400 * 1024, 800 * 1024]
    model.ctx.state_size = 500 * 1024  # the next state of ``G`` is larger: 400 + 400 + 500 would pass the limit
    reply = stand_in.chat(model, _conversation("second"))
    assert cache.roles == ["H0", "G"] and alive[2:] == [900 * 1024] and cache.bytes <= cache.max_bytes
    assert _cached(reply) == cache.slots["H0"].n_tokens
    assert sum(len(slot.ids) * 4 + len(slot.buf) for slot in cache.slots.values()) == cache.bytes
    model.ctx.state_size = 800 * 1024  # no room beside ``H0``, which this request is put back from: it is given up
    reply = stand_in.chat(model, _conversation("third"))
    assert cache.roles == ["G"] and alive[3:] == [800 * 1024] and _cached(reply) > 0
    assert 800 * 1024 < cache.bytes <= cache.max_bytes


def test_a_state_that_does_not_go_back_whole_costs_a_full_read_not_an_error(stand_in):
    model = stand_in.Llama()
    stand_in.chat(model, _conversation("first"))
    cache = getattr(model, checkpoints._CACHE_ATTRIBUTE)
    model.ctx.refuse_restore = True
    reply = stand_in.chat(model, _conversation("second"))
    assert _cached(reply) == 0 and cache.last["reason"] == "restore_failed"
    assert _text(reply) == _text(stand_in.chat(stand_in.Llama(), _conversation("second")))
    model.ctx.refuse_restore = False
    assert _cached(stand_in.chat(model, _conversation("third"))) == cache.slots["H0"].n_tokens  # saved anew


def test_a_state_the_library_did_not_write_whole_is_never_published(stand_in):
    model = stand_in.Llama()
    model.ctx.refuse_save = True
    stand_in.chat(model, _conversation("first"))
    cache = getattr(model, checkpoints._CACHE_ATTRIBUTE)
    assert cache.valid_slots() == {} and all(not slot.ids for slot in cache.slots.values())
    reply = stand_in.chat(model, _conversation("second"))
    assert _cached(reply) == 0 and model.ctx.restores == 0
    assert _text(reply) == _text(stand_in.chat(stand_in.Llama(), _conversation("second")))


def test_a_trim_the_memory_refuses_costs_a_full_read_not_an_error(stand_in):
    """``Llama.eval`` ignores what the trim answers and decodes on: the answer is checked where the state goes back."""
    model = stand_in.Llama()
    stand_in.chat(model, _conversation("first"))
    cache = getattr(model, checkpoints._CACHE_ATTRIBUTE)
    model.ctx.refuse_trim = True
    reply = stand_in.chat(model, _conversation("second"))
    assert _cached(reply) == 0 and cache.last["reason"] == "restore_failed" and model.resets == 1
    assert _text(reply) == _text(stand_in.chat(stand_in.Llama(), _conversation("second")))


def test_a_stream_closed_after_its_first_chunk_leaves_nothing_bound_and_the_next_call_right(stand_in):
    model = stand_in.Llama()
    stream = stand_in.chat(model, _conversation("first"), stream=True, max_tokens=6)
    cache = getattr(model, checkpoints._CACHE_ATTRIBUTE)
    assert cache.pending is not None  # the generation has not started: its plan waits on the model's cache
    first = next(stream)
    assert first["choices"][0]["delta"]["content"] and model.closed == 0 and cache.pending is None
    stream.close()
    assert model.closed == 1 and cache.last["reason"] == "cold"
    assert cache.valid_slots().keys() == {"H0", "G"}
    chunks = list(stand_in.chat(model, _conversation("second"), stream=True, max_tokens=6))
    usage = chunks[-1]["usage"]
    assert chunks[-1]["choices"] == [] and cache_read_count(usage) == cache.slots["H0"].n_tokens
    text = "".join(chunk["choices"][0]["delta"]["content"] for chunk in chunks[:-1]).strip()
    assert text == _text(stand_in.chat(stand_in.Llama(), _conversation("second"), max_tokens=6))
    assert usage["completion_tokens"] == len(text.split())
    never_started = stand_in.chat(model, _conversation("third"), stream=True)
    never_started.close()  # a stream no one read: its plan still waits, and is no other prompt's
    foreign = [5, 6, 7, 8, 9]
    text = model.create_completion(foreign, max_tokens=3)["choices"][0]["text"]
    assert text == stand_in.Llama().create_completion(foreign, max_tokens=3)["choices"][0]["text"]
    assert cache.pending is None and cache.valid_slots() == {} and model.ctx.restores == 1
