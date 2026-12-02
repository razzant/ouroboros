"""The owned llama-cpp-python server: an input-measurement route, a replayed tool call rendered with object
arguments first and with the JSON text the OpenAI wire carries only if the template fails on them
(``served_formatter_call``), a request's own template arguments handed to the template (``TemplateArgumentsCarrier``),
and the environment its managed launch starts with (last-position logits only)."""

import contextlib
import contextvars
import hashlib
import inspect
import json
import os
from collections.abc import Mapping
from typing import Any

# The template arguments of the request being served (``TemplateArgumentsCarrier``); never mutated, only read.
_TEMPLATE_ARGUMENTS: contextvars.ContextVar = contextvars.ContextVar("ouroboros_template_arguments", default={})


def template_arguments(payload: Any) -> dict:
    """The chat template's own arguments a request carries in ``chat_template_kwargs``, the field vLLM, SGLang and
    llama.cpp read: in ``extra_body`` while the host's SDK candidate holds them there, at the top of the body the
    server receives. Anything but an object carries none."""
    if not isinstance(payload, Mapping):
        return {}
    extra = payload.get("extra_body")
    value = (extra["chat_template_kwargs"] if isinstance(extra, Mapping) and "chat_template_kwargs" in extra
             else payload.get("chat_template_kwargs"))
    return dict(value) if isinstance(value, Mapping) else {}


def input_fingerprint(payload: dict) -> str:
    """The native formatter's complete input, independent of generation length: the template's own arguments
    (``template_arguments``) are part of it whenever a request carries any."""
    keys = ("model", "messages", "functions", "function_call", "tools", "tool_choice")
    value = {key: payload.get(key) for key in keys}
    if arguments := template_arguments(payload):
        value["chat_template_kwargs"] = arguments
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()



class ReplayedArguments(dict):
    """A replayed call's arguments as the object their JSON text encodes, printing as that text: a template that
    iterates, indexes, tests or ``tojson``-encodes them gets the mapping, and one that interpolates them
    (``{{ function.arguments }}``) prints the very JSON the OpenAI wire carried, as it did before objects went first."""

    def __init__(self, mapping: dict, text: str):
        super().__init__(mapping)
        self.text = text

    def __str__(self) -> str:
        return self.text


def object_tool_arguments(messages: Any) -> Any:
    """Messages whose replayed tool-call arguments are objects (``ReplayedArguments``) instead of the JSON text the
    OpenAI wire carries.

    Hugging Face chat templates may iterate a call's arguments (``tool_call.arguments|items`` in Qwen3.5 and later);
    on text that fails, so the second round of every tool task would. Text that is not a JSON object stays."""
    if not isinstance(messages, list):
        return messages
    converted = []
    for message in messages:
        calls = message.get("tool_calls") if isinstance(message, dict) else None
        if isinstance(calls, list):
            fixed = []
            for call in calls:
                function = call.get("function") if isinstance(call, dict) else None
                arguments = function.get("arguments") if isinstance(function, dict) else None
                if isinstance(arguments, str):
                    try:
                        parsed = json.loads(arguments)
                    except (ValueError, RecursionError):  # nesting past the decoder's depth stays text
                        parsed = None
                    if isinstance(parsed, dict):
                        call = {**call, "function": {**function, "arguments": ReplayedArguments(parsed, arguments)}}
                fixed.append(call)
            message = {**message, "tool_calls": fixed}
        converted.append(message)
    return converted


@contextlib.contextmanager
def _bound_template_arguments(arguments: dict):
    token = _TEMPLATE_ARGUMENTS.set(arguments)
    try:
        yield
    finally:
        _TEMPLATE_ARGUMENTS.reset(token)


def formatter_with_request_arguments(chat_formatter):
    """``chat_formatter`` called with the served request's template arguments (``TemplateArgumentsCarrier``) over the
    ones it is given: the request's own value wins over a model's ``chat_template_kwargs`` default, which 0.3.38 hands
    its handler as keywords (``server/model.py``). Count and generation reach the selected handler's formatter through
    this one call, so a count is of what generation renders."""
    def call(**kwargs):
        return chat_formatter(**{**kwargs, **_TEMPLATE_ARGUMENTS.get()})

    call.__wrapped__ = chat_formatter
    return call


def served_formatter_call(render):
    """The Jinja formatter call this server makes, measurement's too: a replayed call's arguments go to the template
    as the object their JSON text encodes (``object_tool_arguments``), and as the text only if it fails on the object.

    A template may iterate the arguments (``tool_call.arguments|items``, Qwen3.5 and later), failing on text or, as
    the shipped Qwen3.5-9B and Qwen3.6-35B-A3B presets' do, quietly dropping them, or print text in a notation its
    model never wrote: Gemma 4's unsloth template writes ``call:read_file{"path": "/x"}`` where the model wrote
    ``call:read_file{path:<|"|>/x<|"|>}`` (council TC, 2026-12-02). llama.cpp's own server hands a template that reads
    arguments the object (b12421 ``common/chat.cpp`` ``func_args_not_string``). The object prints as its JSON text
    (``ReplayedArguments``), so a template that interpolates the arguments renders what it rendered before; one that
    takes only the text (functionary v3.2's) gets it once its object render fails. Limit, the template's own: Gemma
    4's writes call-argument keys bare at every depth (``format_argument(…, escape_keys=False)``), so a key the model
    had to quote (one holding ``:``, ``,``, ``{`` or ``}``) comes back unquoted on the next turn; llama.cpp's own server
    renders that history the same way, and the call itself ran with the key as written."""
    def call(self, *, messages, **kwargs):
        objects = object_tool_arguments(messages)
        if objects == messages:
            return render(self, messages=messages, **kwargs)
        try:
            return render(self, messages=objects, **kwargs)
        except Exception:
            return render(self, messages=messages, **kwargs)

    call._ouroboros_served_call = True
    return call


class TemplateArgumentsCarrier:
    """ASGI middleware binding each POST's ``chat_template_kwargs`` (``template_arguments``) while it is served.

    llama-cpp-python 0.3.38 hands a template none of a request's own fields: its request model
    (``server/types.py`` ``CreateChatCompletionRequest``) ignores fields it does not declare, and
    ``Llama.create_chat_completion`` (``llama.py``) takes none beyond its own. So the body is read here and replayed
    to the vendor unchanged, and the selected handler's formatter adds what is bound
    (``formatter_with_request_arguments``): anyio's worker thread, where the vendor generates, runs in a copy of this
    context. Recheck on a vendor upgrade."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http" or scope.get("method") != "POST":
            return await self.app(scope, receive, send)
        received = []
        while True:
            message = await receive()
            received.append(message)
            if message.get("type") != "http.request" or not message.get("more_body"):
                break
        body = b"".join(message.get("body", b"") for message in received)
        try:
            arguments = template_arguments(json.loads(body)) if b"chat_template_kwargs" in body else {}
        except ValueError:
            arguments = {}  # the vendor answers a malformed body itself

        async def replay():
            return received.pop(0) if received else await receive()

        with _bound_template_arguments(arguments):
            await self.app(scope, replay, send)


def with_template_arguments(app):
    """``app`` with each request's template arguments carried to its formatter (``TemplateArgumentsCarrier``)."""
    app.add_middleware(TemplateArgumentsCarrier)
    return app


def with_last_position_logits(environ: Mapping[str, str]) -> dict:
    """The managed launch's child environment: ``LOGITS_ALL=false`` added unless it configures that choice.

    llama-cpp-python 0.3.38 (``server/settings.py``, ``server/__main__.py``, ``llama.py``) defaults the server's
    ``logits_all`` to true. ``Llama`` then sizes a float32 array of window x vocabulary (80,000 x 248,320 for
    Qwen3.5 at ``--n_ctx 80000``: about 79.5 GB of address space by computation) and copies every evaluated token's
    row into it (about 48.7 GB for a 49k-token input; a run on Apple Silicon on 2026-11-28 went into swap).
    Sampling reads the native last-position logits either way; only ``logprobs`` reads the array, so with false
    the vendor refuses a ``logprobs`` request with its own error. Ouroboros never asks the built-in server for
    logprobs.

    A model setting the command line omits comes from the environment, its name in any letter case.
    ``local_model.start_server`` passes no ``--logits_all``, ``--draft_model`` or ``--config_file``, so this
    environment alone decides: an operator's ``LOGITS_ALL`` stays in force (``true`` restores logprobs at that memory
    cost), and a ``DRAFT_MODEL`` (decoded with every position's logits, the array still sized by ``logits_all``) or a
    non-empty ``CONFIG_FILE`` (read by its exact name; it owns every model setting, and the vendor reads an empty one
    as none) keeps the vendor default. ``main`` adds nothing, so a direct vendor command line keeps its own choices.
    Recheck on a vendor upgrade: a renamed setting would bring the array back unnoticed.
    """
    named = {str(key).lower() for key in environ}
    if named & {"logits_all", "draft_model"} or environ.get("CONFIG_FILE"):
        return dict(environ)
    return {**environ, "LOGITS_ALL": "false"}


def install_served_formatter_call() -> None:
    """Patch this server process once, before any model loads: the Jinja formatter renders replayed tool arguments as
    objects first (``served_formatter_call``), and every handler built from a formatter after this (a GGUF template,
    ``hf-tokenizer-config``) hands that formatter the served request's template arguments
    (``formatter_with_request_arguments``). The formats the vendor registers at import read no template arguments, at
    count or at generation."""
    from llama_cpp import llama_chat_format

    formatter = llama_chat_format.Jinja2ChatFormatter
    if not getattr(formatter.__call__, "_ouroboros_served_call", False):
        formatter.__call__ = served_formatter_call(formatter.__call__)
    build = llama_chat_format.chat_formatter_to_chat_completion_handler
    if not getattr(build, "_ouroboros_served_call", False):
        def handler_with_request_arguments(chat_formatter):
            return build(formatter_with_request_arguments(chat_formatter))

        handler_with_request_arguments._ouroboros_served_call = True
        llama_chat_format.chat_formatter_to_chat_completion_handler = handler_with_request_arguments

def measure_chat_input(model: Any, payload: dict) -> dict:
    """Render through the selected provider formatter without running inference.

    Only the provider's generic single-completion adapter establishes this
    proof. Custom/multimodal/multiple-generation handlers continue to serve
    ordinary requests but do not acquire a false count or output guarantee.
    """
    import llama_cpp
    from llama_cpp import llama_chat_format

    result = {"supported": False, "input_is_exact": False, "input_tokens": None,
              "context_window": int(model.n_ctx()), "process_id": os.getpid(),
              "native_input_sha256": input_fingerprint(payload),
              "output_limit_enforced": False, "reasoning_included_in_limit": None,
              "reason": "selected_formatter_not_measurable"}
    handler = (model.chat_handler or model._chat_handlers.get(model.chat_format)
               or llama_chat_format.get_chat_completion_handler(model.chat_format))
    generic = llama_chat_format.chat_formatter_to_chat_completion_handler(lambda **kwargs: None)
    if getattr(handler, "__code__", None) is not generic.__code__:
        return result
    formatter = inspect.getclosurevars(handler).nonlocals.get("chat_formatter")
    if not callable(formatter):
        return result
    try:
        with _bound_template_arguments(template_arguments(payload)):  # the one channel generation's formatter reads too
            formatted = formatter(**{key: payload.get(key) for key in
                ("messages", "functions", "function_call", "tools", "tool_choice")})
        tokens = model.tokenize(formatted.prompt.encode("utf-8"),
                                add_bos=not formatted.added_special, special=True)
    except Exception as error:
        return {**result, "reason": f"formatter_measurement_failed:{type(error).__name__}"}
    return {**result, "supported": True, "input_is_exact": True, "input_tokens": len(tokens),
            "output_limit_enforced": True, "reasoning_included_in_limit": True, "reason": None,
            "tokenizer_template_provenance": {
                "source": "serving_llama_formatter", "library_version": llama_cpp.__version__,
                "chat_format": str(model.chat_format or ""),
                "formatter": type(getattr(formatter, "__wrapped__", formatter)).__name__,
                "rendered_prompt_sha256": hashlib.sha256(formatted.prompt.encode("utf-8")).hexdigest(),
            }}


def with_measurement_route(app):
    """Reuse the server's authentication, model proxy and inference exclusion lock."""
    from fastapi import Depends
    from llama_cpp.server import app as server_app
    from llama_cpp.server.types import CreateChatCompletionRequest

    async def measurement_model():
        # The outer lock tells a live stream to stop. This read must only wait
        # on the existing inference lock, never signal cancellation to a peer.
        async with server_app.llama_inner_lock:
            yield server_app._llama_proxy

    @app.post("/extras/measure_chat", dependencies=[Depends(server_app.authenticate)])
    async def measure(body: CreateChatCompletionRequest, proxy=Depends(measurement_model)):
        # The vendor model drops the template's own arguments; the count takes them as the carrier bound them.
        counted = {**body.model_dump(), "chat_template_kwargs": _TEMPLATE_ARGUMENTS.get()}
        return measure_chat_input(proxy(body.model), counted)

    return app


def main():
    """Use the vendor's CLI/configuration/uvicorn lifecycle without a second server."""
    from llama_cpp.server import __main__ as server

    install_served_formatter_call()
    create_app = server.create_app
    server.create_app = lambda *args, **kwargs: with_template_arguments(
        with_measurement_route(create_app(*args, **kwargs)))
    try:
        server.main()
    finally:
        server.create_app = create_app


if __name__ == "__main__":
    main()
