"""The owned llama-cpp-python server: an input-measurement route, a replayed tool call rendered with object
arguments when a model's chat template fails on the JSON text the OpenAI wire carries (Qwen3.8's does) or prints that
text without the arguments (Qwen3.5's, #4775), and always for a call the built-in Gemma 4 reader read, a request's own
template arguments handed to the template
(``TemplateArgumentsCarrier``), a request its own request model refuses answered 422 without its input
(``install_validation_refusal``), the environment its managed launch starts with (last-position logits only, streams
never cut for a waiting request), and a hybrid model's saved states, so a chat call reads again only what changed (``local_model_checkpoints``; the reply's
``usage.prompt_tokens_details.cached_tokens`` and ``GET /extras/cache_stats`` say how much it kept), and a request whose
client has gone stops before its next batch instead of reading and writing for no one
(``install_abandoned_request_stop``)."""

import asyncio
import contextlib
import contextvars
import hashlib
import inspect
import json
import os
import re
import stat
import threading
import traceback
from collections.abc import Mapping
from typing import Any

from ouroboros import local_model_checkpoints
from ouroboros.local_reply_grammar import gemma4_tail, is_gemma4_call_id

LOCAL_WIRE_MODEL = "local-model"
LOCAL_WIRE_API_KEY = "local"  # The built-in client's placeholder, not a discovered credential.
MEASURE_CHAT_PATH = "/extras/measure_chat"
MEASURE_LOADED_CHAT_PATH = "/extras/measure_loaded_chat"
CACHE_STATS_PATH = "/extras/cache_stats"
COUNT_TEXT_PATH = "/extras/count_text"
COUNT_TEXT_MAX_TEXTS = 32  # one batch of changed Nano sections and their candidate forms
COUNT_TEXT_MAX_CHARS = 4_000_000
COUNT_TEXT_BUSY = "text_count_busy"  # the optional count found the engine's inference lock taken
TEMPLATE_REFUSED = "formatter_measurement_failed:raise_exception"  # ``measure_chat_input``: the template's own raise

# The template arguments of the request being served (``TemplateArgumentsCarrier``); never mutated, only read.
_TEMPLATE_ARGUMENTS: contextvars.ContextVar = contextvars.ContextVar("ouroboros_template_arguments", default={})
# The sender's last user message of a paged request (``llm_local``, ``local_request_pages``): the message whose start
# the model's next turn shares, where a saved state stands (``local_model_checkpoints``'s ``T``); read only.
TURN_START_FIELD = "ouroboros_turn_start"
_TURN_START: contextvars.ContextVar = contextvars.ContextVar("ouroboros_turn_start", default=None)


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


def text_fingerprint(texts) -> str:
    """The exact texts one count call was asked about, in their order: no request shape, no generation."""
    return hashlib.sha256(json.dumps(list(texts), ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def _local_file_identity(path):
    s = os.stat(path)
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns) if s.st_ino and stat.S_ISREG(s.st_mode) else None


def calibration_artifact(settings):
    """Capture the weights file's revision *before* loading; only the ordinary native GGUF lane qualifies."""
    try:
        path = settings.model
        if (not path.lower().endswith(".gguf") or re.search(r"-\d+-of-\d+\.gguf$", path, re.I)
                or any(getattr(settings, name, None) for name in
                       ("hf_model_repo_id", "hf_pretrained_model_name_or_path", "kv_overrides", "chat_template_kwargs"))):
            return None
        stamp = _local_file_identity(path)
        return (path, stamp) if stamp else None
    except (AttributeError, OSError, ValueError, TypeError):
        return None


def calibration_identity(artifact, model):
    """A conservative revision of the loaded vocabulary and actual Jinja template, without reading GGUF weights."""
    if not artifact or model is None:
        return ""
    import llama_cpp

    path, stamp = artifact
    try:
        if _local_file_identity(path) != stamp or not os.path.samefile(path, model.model_path):
            return ""
        formatter = served_chat_formatter(model)
        formatter = getattr(formatter, "__wrapped__", formatter)
        if type(formatter) is not llama_cpp.llama_chat_format.Jinja2ChatFormatter:
            return ""
        return calibration_key(stamp, model.chat_format, formatter.template, formatter.bos_token, formatter.eos_token)
    except (AttributeError, OSError, ValueError, TypeError, RuntimeError, KeyError):
        return ""


def calibration_key(stamp, chat_format, template, bos, eos):
    """The same file/renderer revision can be witnessed by both the serving loader and a local vocabulary reader."""
    import jinja2
    import llama_cpp

    native = _local_file_identity(llama_cpp.llama_cpp._lib._name)
    if native is None or stamp is None:
        return ""
    value = ("native-gguf-jinja-v1", stamp, native, llama_cpp.__version__, jinja2.__version__,
             chat_format, template, bos, eos)
    return hashlib.sha256(json.dumps(value, ensure_ascii=False).encode("utf-8")).hexdigest()


def read_calibration_identity(manager, instance):
    """Return the bound loader identity, or an empty string when it cannot be verified."""
    return read_calibration_observation(manager, instance)[0]


def read_calibration_observation(manager, instance) -> tuple[str, bool]:
    """Read the loader key without waiting on inference; separately report a witnessed different process."""
    import requests
    from ouroboros.local_model import local_dispatch_port

    port = local_dispatch_port()

    def bound(evidence):
        return (evidence.get("confirmed") is True and str(evidence.get("process_id")) == instance
                and evidence.get("port") == port)

    def different_process(pid):
        return type(pid) is int and pid > 0 and str(pid) != instance

    evidence = manager.serving_context_evidence(bind_endpoint=True)
    if not bound(evidence):
        return "", evidence.get("confirmed") is True and different_process(evidence.get("process_id"))
    try:
        with requests.Session() as session:
            session.trust_env = False
            resp = session.get(f"http://127.0.0.1:{port}{MEASURE_CHAT_PATH}",
                               headers={"Authorization": f"Bearer {LOCAL_WIRE_API_KEY}"},
                               timeout=0.25, allow_redirects=False)
        row = resp.json() if resp.status_code == 200 else {}
        if isinstance(row, dict):
            pid = row.get("process_id")
            if different_process(pid):
                return "", True
            key = row.get("calibration_identity")
            if isinstance(key, str) and re.fullmatch(r"[0-9a-f]{64}", key) and str(pid) == instance:
                evidence = manager.serving_context_evidence(bind_endpoint=True)
                if bound(evidence):
                    return key, False
    except (requests.RequestException, ValueError):
        pass  # unsupported or expired observation: no durable price to reuse
    return "", evidence.get("confirmed") is True and different_process(evidence.get("process_id"))


def count_text_batches(texts):
    """The calls one count of ``texts`` makes: each within this server's own limits, in the order asked.

    A caller prices a request's sections by their contributions, so it passes each fragment alone; the server's
    limits stay per call, and a caller with more fragments is answered in several calls instead of one oversized
    one. A single text over the character limit is a batch of one, which the server refuses as it refuses any
    oversized call: a text is never cut in pieces, which would count something else.
    """
    batch, size = [], 0
    for text in texts:
        if batch and (len(batch) >= COUNT_TEXT_MAX_TEXTS or size + len(text) > COUNT_TEXT_MAX_CHARS):
            yield batch
            batch, size = [], 0
        batch.append(text)
        size += len(text)
    if batch:
        yield batch


def text_count_refusal(texts, reason: str) -> dict:
    """What a count answers when it counted nothing and read no model: the shape ``count_text_tokens`` refuses
    with, bound to this process and to the texts asked about."""
    return {"supported": False, "input_is_exact": False, "counts": None, "context_window": None,
            "process_id": os.getpid(), "native_input_sha256": text_fingerprint(texts), "reason": reason}


def count_text_tokens(model: Any, texts) -> dict:
    """Each text's own token count under the loaded model's vocabulary: no chat template, no formatter, no generation.

    The caller prices a request's sections by their contributions: each fragment alone (``"\\n\\n" + text``), counted
    once in one batch of at most ``COUNT_TEXT_MAX_TEXTS`` texts and ``COUNT_TEXT_MAX_CHARS`` characters. What a
    fragment's boundary and the request's own wrapper cost stays in the envelope, which the whole-wire count of the
    request fixes; this count never renders that request.
    """
    result = {"supported": False, "input_is_exact": False, "counts": None, "context_window": int(model.n_ctx()),
              "process_id": os.getpid(), "native_input_sha256": text_fingerprint(texts), "reason": "text_count_refused"}
    if not texts or len(texts) > COUNT_TEXT_MAX_TEXTS or sum(len(text) for text in texts) > COUNT_TEXT_MAX_CHARS:
        return result
    try:
        counts = [len(model.tokenize(text.encode("utf-8"), add_bos=False, special=True)) for text in texts]
    except Exception as error:
        return {**result, "reason": f"text_count_failed:{type(error).__name__}"}
    return {**result, "supported": True, "input_is_exact": True, "counts": counts, "reason": None}


def request_text_counts(manager: Any, texts, *, expected_port=None) -> dict:
    """Bounded read-only loopback to the same owned server: every text counted with its loaded model's own vocabulary.

    One call per batch the server accepts (``count_text_batches``), so the server's limits stay per call and a
    caller with more fragments is answered in several calls, each under its own inference lock, never in one
    oversized call. The evidence a count of a request is bound to (``measure_prepared_input``) binds every call and
    the answer. A typed refusal of one batch (``COUNT_TEXT_BUSY`` above all: a generation holds the engine) ends the
    count with that refusal at once: this optional count never waits behind a generation. Loss of the scoped lead's
    approval before any batch withholds that batch and discards the partial count.
    """
    from ouroboros.local_model import local_dispatch_port
    from ouroboros.routing_policy import guard_local_target

    texts = list(texts)
    evidence = manager.serving_context_evidence(bind_endpoint=True)
    unknown = {"supported": False, "input_is_exact": False, "counts": None, "reason": "measurement_unavailable"}
    published = evidence.get("source") == "published_server_arguments"
    if not evidence["confirmed"] or not (published or getattr(manager, "_measurement_route", False)):
        return unknown
    expected_pid, port = evidence["process_id"], evidence.get("port")
    try:
        if port is None or port != (local_dispatch_port() if expected_port is None else expected_port):
            return {**unknown, "reason": "measurement_endpoint_mismatch"}
        import requests

        if not texts:  # nothing to ask about: the server's own refusal for an empty call, without a call
            return {**unknown, "reason": "text_count_refused", "native_input_sha256": text_fingerprint(texts)}
        first, counts = None, []
        with requests.Session() as session:
            session.trust_env = False  # Owned loopback must not use an external proxy.
            for batch in count_text_batches(texts):
                guard_local_target(f"http://127.0.0.1:{port}/v1", recheck_lead=True)
                response = session.post(f"http://127.0.0.1:{port}{COUNT_TEXT_PATH}", json={"texts": batch},
                                        timeout=5.0, allow_redirects=False)
                if response.status_code != 200:
                    return unknown
                answer = response.json()
                if not (isinstance(answer, dict) and answer.get("process_id") == expected_pid
                        and answer.get("native_input_sha256") == text_fingerprint(batch)
                        and (first is None or answer.get("calibration_identity") == first.get("calibration_identity"))):
                    return {**unknown, "reason": "measurement_route_changed"}
                if not (answer.get("supported") and answer.get("input_is_exact")):
                    # Nothing was counted: the server's own refusal, bound to every text asked about, and no
                    # further call is made behind it.
                    return {**answer, "supported": False, "input_is_exact": False, "counts": None,
                            "native_input_sha256": text_fingerprint(texts)}
                if answer.get("context_window") != evidence.get("context_window"):
                    return {**unknown, "reason": "measurement_route_changed"}
                values = answer.get("counts")
                if not (isinstance(values, list) and len(values) == len(batch)
                        and all(type(count) is int and count >= 0 for count in values)):
                    return {**unknown, "reason": "text_count_failed:malformed_counts"}
                first = first or answer
                counts.extend(values)
        current = manager.serving_context_evidence(bind_endpoint=True)
        if (not current.get("confirmed")
                or any(current.get(key) != evidence.get(key) for key in ("source", "process_id", "port", "context_window"))):
            return {**unknown, "reason": "measurement_route_changed"}
        return {**first, "counts": counts, "native_input_sha256": text_fingerprint(texts)}
    except Exception as error:
        return {**unknown, "reason": f"measurement_unavailable:{type(error).__name__}"}



class ReplayedArguments(dict):
    """A replayed call's arguments as the object their JSON text encodes, printing as that text: a template that
    iterates, indexes, tests or ``tojson``-encodes them gets the mapping, one that interpolates them
    (``{{ function.arguments }}``) prints the JSON the OpenAI wire carried, and dot access reaches the mapping's keys
    (``{{ function.arguments.text }}`` an argument named ``text``): the text sits in a private slot."""

    __slots__ = ("__text",)

    def __init__(self, mapping: dict, text: str):
        super().__init__(mapping)
        self.__text = text

    def __str__(self) -> str:
        return self.__text


def object_tool_arguments(messages: Any, *, read_as_gemma4: bool = False, every: bool = False) -> Any:
    """Messages whose replayed tool-call arguments are objects instead of the JSON text the OpenAI wire carries.

    Hugging Face chat templates may iterate a call's arguments (``tool_call.arguments|items`` in Qwen3.5 and later);
    on text that fails, so the second round of every tool task would. Text that is not a JSON object stays.
    ``read_as_gemma4`` converts only the calls the built-in Gemma 4 reader read (the ids it issues,
    ``local_reply_grammar.is_gemma4_call_id``), or with ``every`` all calls, into ``ReplayedArguments``; with
    ``every`` a call without arguments not read by that reader stays ``"{}"``: ``if arguments`` keeps it, an empty
    object would hide the whole call."""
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
                if isinstance(arguments, str) and (not read_as_gemma4 or every or is_gemma4_call_id(call.get("id"))):
                    try:
                        parsed = json.loads(arguments)
                    except (ValueError, RecursionError):  # nesting past the decoder's depth stays text
                        parsed = None
                    if isinstance(parsed, dict) and (not every or parsed or is_gemma4_call_id(call.get("id"))):
                        value = ReplayedArguments(parsed, arguments) if read_as_gemma4 else parsed
                        call = {**call, "function": {**function, "arguments": value}}
                fixed.append(call)
            message = {**message, "tool_calls": fixed}
        converted.append(message)
    return converted


@contextlib.contextmanager
def _bound_template_arguments(arguments: dict, turn_start: Any = None):
    tokens = _TEMPLATE_ARGUMENTS.set(arguments), _TURN_START.set(turn_start)
    try:
        yield
    finally:
        _TURN_START.reset(tokens[1])
        _TEMPLATE_ARGUMENTS.reset(tokens[0])


def turn_start(payload: Any) -> Any:
    """The paged request's last user message its sender names (``TURN_START_FIELD``): a whole number of 2 or more, at
    the top of the body the server receives or in ``extra_body`` while the host's candidate holds it; else None."""
    extra = payload.get("extra_body") if isinstance(payload, Mapping) else None
    value = (extra if isinstance(extra, Mapping) and TURN_START_FIELD in extra else payload if isinstance(
        payload, Mapping) else {}).get(TURN_START_FIELD)
    return value if type(value) is int and value >= 2 else None


def formatter_with_request_arguments(chat_formatter):
    """``chat_formatter`` called with the served request's template arguments (``TemplateArgumentsCarrier``) over the
    ones it is given: the request's own value wins over a model's ``chat_template_kwargs`` default, which 0.3.38 hands
    its handler as keywords (``server/model.py``). Count and generation reach the selected handler's formatter through
    this one call, so a count is of what generation renders."""
    def call(**kwargs):
        return chat_formatter(**{**kwargs, **_TEMPLATE_ARGUMENTS.get()})

    call.__wrapped__ = chat_formatter
    return call


_CONTROL_VALUE = "ouroborosReplayControl3f9c"  # letters and digits only: nothing a template escapes
_CONTROL = [{"role": "user", "content": "control"}, {"role": "assistant", "content": "", "tool_calls": [
    {"id": "call_control_0", "type": "function", "function": {"name": "control", "arguments": json.dumps(
        {"control": _CONTROL_VALUE})}}]}, {"role": "tool", "tool_call_id": "call_control_0", "content": "ok"}]
_CONTROL_TOOLS = [{"type": "function", "function": {"name": "control", "description": "Control.", "parameters": {
    "type": "object", "properties": {"control": {"type": "string"}}}}}]


def _shows_control(render, formatter, messages) -> bool | None:
    try:  # rendered as a tool task's request is: its function declared, no request's template arguments
        rendered = render(formatter, messages=messages, tools=_CONTROL_TOOLS)
    except Exception:
        return None  # a template that fails on the text keeps the retry it had
    return _CONTROL_VALUE in str(getattr(rendered, "prompt", rendered))


def _text_drops_arguments(render, formatter) -> bool:
    """Whether this template prints a replayed call's arguments only as an object (Qwen3.5's and Qwen3.6's print a
    text's as ``<function=…>`` with no parameter, #4775): the control value missing from the text render and present
    in the object render, decided once per formatter and kept on it. The server's ``llama_inner_lock``, held over
    every count and generation, is the scope of "once"; a formatter called concurrently outside it may decide twice,
    alike."""
    known = getattr(formatter, "_ouroboros_text_drops_arguments", None)
    if known is None:
        known = _shows_control(render, formatter, _CONTROL) is False and bool(_shows_control(
            render, formatter, object_tool_arguments(_CONTROL, read_as_gemma4=True, every=True)))
        with contextlib.suppress(AttributeError, TypeError):
            formatter._ouroboros_text_drops_arguments = known
    return known


def served_formatter_call(render):
    """The Jinja formatter call this server makes: messages rendered as given and, only if the template fails on them,
    again with object arguments: a template that prints the text keeps it, one that needs a mapping gets one
    (measurement too). A template that prints a call's arguments only as an object (``_text_drops_arguments``) gets
    every call with arguments first as its object (``ReplayedArguments``), as the text only if it fails on that.

    A call the built-in Gemma 4 reader read goes first as its object (``ReplayedArguments``): Gemma 4's template writes
    an object in the notation its model wrote (``call:read_file{path:<|"|>/x<|"|>}``), so the next prompt continues
    the last, and the JSON text in one it never wrote (``call:read_file{"path": "/x"}``). The reader admits only keys
    that template prints back as themselves (``local_reply_grammar``). A template that cannot take the object gets
    such a call as text, as every other call."""
    def call(self, *, messages, **kwargs):
        read = object_tool_arguments(messages, read_as_gemma4=True, every=_text_drops_arguments(render, self))
        if read != messages:
            try:
                return render(self, messages=read, **kwargs)
            except Exception:
                pass  # the text below, as for every other call
        try:
            return render(self, messages=messages, **kwargs)
        except Exception:
            objects = object_tool_arguments(messages)
            if objects == messages:
                raise
            return render(self, messages=objects, **kwargs)

    call._ouroboros_served_call = True
    return call


class TemplateArgumentsCarrier:
    """ASGI middleware binding each POST's ``chat_template_kwargs`` (``template_arguments``) and its sender's last
    user message of a paged request (``turn_start``) while it is served, and whether its client is still there.

    llama-cpp-python 0.3.38 hands a template none of a request's own fields: its request model
    (``server/types.py`` ``CreateChatCompletionRequest``) ignores fields it does not declare, and
    ``Llama.create_chat_completion`` (``llama.py``) takes none beyond its own. So the body is read here and replayed
    to the vendor unchanged, and the selected handler's formatter adds what is bound
    (``formatter_with_request_arguments``): anyio's worker thread, where the vendor generates, runs in a copy of this
    context. The vendor generates a request that is not a stream to its end whoever is still waiting for it
    (``server/app.py``: ``run_in_threadpool(llama.create_chat_completion)``, a disconnect is checked once, before),
    and a stream checks only between the chunks of its reply: the carrier, having read the body, keeps the server's
    next message, the client's ``http.disconnect``, and marks the request (``install_abandoned_request_stop``).
    Recheck on a vendor upgrade."""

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
            payload = json.loads(body) if b"chat_template_kwargs" in body or TURN_START_FIELD.encode() in body else {}
        except ValueError:
            payload = {}  # the vendor answers a malformed body itself

        # The one reader of ``receive`` from here on: the server's next message after the body is the client's
        # ``http.disconnect``. It sets the request's event, which ``Llama.eval`` checks before every batch
        # (``install_abandoned_request_stop``), and the vendor reads it through ``replay`` as it would directly.
        gone, left, last = threading.Event(), asyncio.get_running_loop().create_future(), received[-1]

        async def watch():
            message = last  # the body's last message: a disconnect already, or the end of the body
            while message.get("type") != "http.disconnect":
                message = await receive()
            gone.set()
            if not left.done():
                left.set_result(message)

        watcher = asyncio.ensure_future(watch())

        async def replay():
            return received.pop(0) if received else await asyncio.shield(left)

        token = local_model_checkpoints.CLIENT_GONE.set(gone)
        try:
            with _bound_template_arguments(template_arguments(payload), turn_start(payload)):
                await self.app(scope, replay, send)
        finally:
            local_model_checkpoints.CLIENT_GONE.reset(token)
            watcher.cancel()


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


def with_whole_streams(environ: Mapping[str, str]) -> dict:
    """The managed launch's child environment: ``INTERRUPT_REQUESTS=false`` added unless it configures that choice.

    llama-cpp-python 0.3.38 (``server/settings.py`` ``interrupt_requests``, default true; ``server/app.py``
    ``get_event_publisher``) ends a stream with its ``[DONE]`` mid-reply whenever another request waits for the model:
    a reply cut short that reads as whole, the owner's included, cut for a count or a background call. Which request
    waits is the host's queue's matter (``model_concurrency``), and a request whose client left stops by itself
    (``install_abandoned_request_stop``). The rules of ``with_last_position_logits``: an operator's
    ``INTERRUPT_REQUESTS`` in any letter case stays, and a non-empty ``CONFIG_FILE`` owns every server setting."""
    if "interrupt_requests" in {str(key).lower() for key in environ} or environ.get("CONFIG_FILE"):
        return dict(environ)
    return {**environ, "INTERRUPT_REQUESTS": "false"}


def install_served_formatter_call() -> None:
    """Patch this server process once, before any model loads: the Jinja formatter renders replayed tool arguments as
    text first and retries a failed render with objects, or, where its template's text render drops them, objects
    first (``served_formatter_call``), and every handler built from a formatter after this (a GGUF template,
    ``hf-tokenizer-config``) hands that formatter the served request's template arguments
    (``formatter_with_request_arguments``). The formats the vendor registers at import read no template arguments, at
    count or at generation. The handler stays the one the library builds: ``served_chat_formatter`` knows it by its
    code."""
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

def install_validation_refusal() -> None:
    """Patch this server process once: a request its own request model refuses (FastAPI's ``RequestValidationError`` or
    a pydantic ``ValidationError``) is answered 422 ``invalid_request_error``, as the count route answers one, not with
    the 500 llama-cpp-python 0.3.38 makes of every exception it does not recognize (``server/errors.py``), which the
    loop retries as an outage. The words name each refused field by its location, words and type (``errors()``), never
    its input: the vendor's text quotes whole rows, tool arguments included, into ``events.jsonl``, and a row's words
    ("maximum context length is 80128 tokens") would read as a size refusal, since 422 is one of
    ``context_budget.SIZE_REFUSAL_STATUSES`` and the built-in lane reads size words at any status. A generation whose
    client has gone (``install_abandoned_request_stop``) is answered 499 before the vendor's wrapper prints its trace.
    An answer the vendor gives itself other than its 500, every other error, and a vendor without this wrapper stay
    the vendor's."""
    try:
        from fastapi.exceptions import RequestValidationError
        from llama_cpp.server.errors import RouteErrorHandler
        from pydantic import ValidationError
    except ImportError:
        return
    vendor = RouteErrorHandler.error_message_wrapper
    if getattr(vendor, "_ouroboros_validation_refusal", False):
        return

    def error_message_wrapper(self, error, body=None):
        if isinstance(error, local_model_checkpoints.GenerationAbandoned):  # its client left: nothing to trace
            return 499, {"message": str(error), "type": "client_closed_request", "param": None, "code": None}
        status, answer = vendor(self, error=error, body=body)
        if status != 500 or not isinstance(error, (RequestValidationError, ValidationError)):
            return status, answer
        rows = list(error.errors())
        words = "; ".join(f"{'.'.join(map(str, row.get('loc') or ()))}: {row.get('msg')} ({row.get('type')})"
                          for row in rows)
        return 422, {"message": f"{len(rows)} validation errors: {words}", "type": "invalid_request_error",
                     "param": None, "code": None}

    error_message_wrapper._ouroboros_validation_refusal = True
    RouteErrorHandler.error_message_wrapper = error_message_wrapper


def install_abandoned_request_stop(llama_class: Any = None) -> None:
    """Patch this server process once: a request whose client has gone stops before its next batch.

    The one model computes one request at a time under the server's inference lock; a request no one waits for any
    more (its sender gave the model to the owner's turn, its process ended, a Stop or a deadline closed its
    connection) held that lock until its last token, and the next request waited behind it for its whole read and
    reply. ``Llama.eval`` reads the tokens it is given in the vendor's own ``n_batch`` slices
    and, before each, checks the request's event (``TemplateArgumentsCarrier``); set, it raises
    ``local_model_checkpoints.GenerationAbandoned``. Generated tokens pass ``eval`` one at a time, so a reply stops
    at its next token. The memory, ``n_tokens`` and ``input_ids`` stay as the last complete slice left them, and the
    saved states stay valid. The route answers that error 499 with no trace printed (``install_validation_refusal``).
    A request served outside the carrier (a direct vendor launch, a test's call) evaluates exactly as the vendor
    does."""
    llama_class = llama_class or getattr(local_model_checkpoints._native(), "Llama", None)
    vendor = getattr(llama_class, "eval", None)
    if vendor is None or getattr(vendor, "_ouroboros_abandon_check", False):
        return  # installed already, or a vendor without the class: its own evaluation stays

    def eval(self, tokens):
        if local_model_checkpoints.CLIENT_GONE.get() is None:
            return vendor(self, tokens)
        step = max(1, int(getattr(self, "n_batch", 0) or len(tokens) or 1))
        for start in range(0, len(tokens), step):
            local_model_checkpoints.stop_if_client_gone()
            vendor(self, tokens[start:start + step])

    eval._ouroboros_abandon_check = True
    eval.__wrapped__ = vendor
    llama_class.eval = eval


def _chat_handler(model, chat_format):
    # Match Llama.create_chat_completion's handler precedence without calling it.
    return (model.chat_handler or model._chat_handlers.get(model.chat_format)
            or chat_format.get_chat_completion_handler(model.chat_format))


def served_chat_formatter(model: Any):
    """The formatter of ``model``'s selected chat handler when that is the library's generic single-completion
    handler (known by its code; its formatter read from its closure), else none: a custom, multimodal or
    multiple-generation handler is never called to guess what it renders."""
    from llama_cpp import llama_chat_format

    handler = _chat_handler(model, llama_chat_format)
    generic = llama_chat_format.chat_formatter_to_chat_completion_handler(lambda **kwargs: None)
    if getattr(handler, "__code__", None) is not generic.__code__:
        return None
    formatter = inspect.getclosurevars(handler).nonlocals.get("chat_formatter")
    return formatter if callable(formatter) else None


def _until_abandoned(chunks):
    """A stream's chunks, ending where its generation stopped because its client left
    (``local_model_checkpoints.GenerationAbandoned``). llama-cpp-python 0.3.38 generates a stream inside its event
    publisher (``server/app.py`` ``get_event_publisher``), where that error would print an "Exception in ASGI
    application" trace for a request no one waits for; ended, its last frame goes to no one."""
    try:
        yield from chunks
    except local_model_checkpoints.GenerationAbandoned:
        return


def install_checkpointed_chat(llama_class: Any = None) -> None:
    """Patch this server process once: ``Llama.create_chat_completion`` serves a request of the generic handler
    through its model's saved states (``local_model_checkpoints.serve_chat``), with the template arguments and the
    formatter inputs that handler renders with. The handler itself is not wrapped or replaced; any other handler,
    and a call that names its messages by position, is the vendor's alone. Every stream ends quietly where its client
    left (``_until_abandoned``)."""
    if llama_class is None:
        import llama_cpp

        llama_class = getattr(llama_cpp, "Llama", None)
    vendor = getattr(llama_class, "create_chat_completion", None)
    if vendor is None or getattr(vendor, "_ouroboros_checkpoints", False):
        return  # installed already, or a vendor without the method: its own chat stays

    def create_chat_completion(self, *args, **kwargs):
        try:
            formatter = None if args else served_chat_formatter(self)
        except Exception:
            formatter = None
        if formatter is None:
            reply = vendor(self, *args, **kwargs)
        else:
            reply = local_model_checkpoints.serve_chat(
                lambda: vendor(self, **kwargs), formatter, _TEMPLATE_ARGUMENTS.get(), llama=self,
                messages=kwargs.get("messages"), stream=bool(kwargs.get("stream")), turn_start=_TURN_START.get(),
                request={name: kwargs.get(name) for name in ("functions", "function_call", "tools", "tool_choice")})
        return _until_abandoned(reply) if kwargs.get("stream") and not isinstance(reply, Mapping) else reply

    create_chat_completion._ouroboros_checkpoints = True
    create_chat_completion.__wrapped__ = vendor
    llama_class.create_chat_completion = create_chat_completion


def measure_chat_input(model: Any, payload: dict, *, formatter=None) -> dict:
    """Render through the selected provider formatter without running inference.

    Only the provider's generic single-completion adapter establishes this
    proof. Custom/multimodal/multiple-generation handlers continue to serve
    ordinary requests but do not acquire a false count or output guarantee.
    """
    import llama_cpp

    result = {"supported": False, "input_is_exact": False, "input_tokens": None,
              "context_window": int(model.n_ctx()), "process_id": os.getpid(),
              "native_input_sha256": input_fingerprint(payload),
              "output_limit_enforced": False, "reasoning_included_in_limit": None,
              "reason": "selected_formatter_not_measurable"}
    formatter = served_chat_formatter(model) if formatter is None else formatter
    if formatter is None:
        return result
    try:
        with _bound_template_arguments(template_arguments(payload)):  # the one channel generation's formatter reads too
            formatted = formatter(**{key: payload.get(key) for key in
                ("messages", "functions", "function_call", "tools", "tool_choice")})
        tokens = model.tokenize(formatted.prompt.encode("utf-8"),
                                add_bos=not formatted.added_special, special=True)
    except Exception as error:  # any failure: the alternating copy is counted too (``llm_local``); the refusal is
        # only an error raised in the formatter's own ``raise_exception``, the callback the template called (its frame)
        own = list(traceback.walk_tb(error.__traceback__))[-1][0].f_code.co_name == "raise_exception"  # not by type
        return {**result, "reason": TEMPLATE_REFUSED if own else f"formatter_measurement_failed:{type(error).__name__}"}
    return {**result, "supported": True, "input_is_exact": True, "input_tokens": len(tokens),
            "output_limit_enforced": True, "reasoning_included_in_limit": True, "reason": None,
            # Whether the prompt ended as Gemma 4's own templates end one, and how (``local_reply_grammar``): a fixed
            # tail of template markers, never the prompt's own text.
            "gemma4_tail": gemma4_tail(formatted.prompt),
            # Whether the template opened the reply's thought: the reply starts inside it (Qwen3.5 and later with
            # reasoning on; ``llm_local.counted_think_opened``).
            "think_opened": formatted.prompt.rstrip(" \t\r\n").endswith("<think>"),
            "tokenizer_template_provenance": {
                "source": "serving_llama_formatter", "library_version": llama_cpp.__version__,
                "chat_format": str(model.chat_format or ""),
                "formatter": type(getattr(formatter, "__wrapped__", formatter)).__name__,
                "rendered_prompt_sha256": hashlib.sha256(formatted.prompt.encode("utf-8")).hexdigest(),
            }}


def loaded_chat_status(proxy: Any) -> str:
    """Observe the loaded selection on the audited llama-cpp-python 0.3.19 and 0.3.38.

    An exact request alias wins; an unmatched name chooses the first configured
    default even with several aliases. Calling the proxy could load a different
    model. This is readiness metadata, not an inference test.
    """
    import llama_cpp

    if getattr(llama_cpp, "__version__", None) not in ("0.3.19", "0.3.38") or proxy is None:
        return "unavailable"
    try:
        selected = LOCAL_WIRE_MODEL if LOCAL_WIRE_MODEL in proxy else proxy._default_model_alias
        model = proxy._current_model
        if not isinstance(selected, str) or not selected:
            return "unavailable"
        if model is None or proxy._current_model_alias != selected:
            return "selected_model_not_loaded"
        vocab_only, embeddings = model.model_params.vocab_only, model.context_params.embeddings
        native, context = model._model.model, model._ctx.ctx
        if type(vocab_only) is not bool or type(embeddings) is not bool or not native or not context:
            return "unavailable"
        if vocab_only:
            return "no_weights"
        decoder = llama_cpp.llama_model_has_decoder(native)
        if decoder is False:
            return "no_decoder"
        pooling = llama_cpp.llama_pooling_type(context)
        if type(pooling) is not int:
            return "unavailable"
        if embeddings or pooling != llama_cpp.LLAMA_POOLING_TYPE_NONE:
            return "embedding_or_pooling_mode"  # No positive chat evidence; not a claim that dual use is impossible.
        if decoder is True and callable(_chat_handler(model, llama_cpp.llama_chat_format)):
            return "ready"
    except (AttributeError, RuntimeError, TypeError, ValueError, KeyError):
        pass  # The loaded objects did not supply the audited metadata contract.
    return "unavailable"


def with_measurement_route(app, *, calibration="", calibrated_model=None, vocab_recipe=None):
    """Reuse the server's authentication, model proxy and inference exclusion lock."""
    from anyio import WouldBlock
    from fastapi import Depends
    from pydantic import BaseModel
    from llama_cpp.server import app as server_app
    from llama_cpp.server.types import CreateChatCompletionRequest

    class CountTextRequest(BaseModel):
        texts: list[str]

    def current_calibration():
        if calibrated_model is not None and getattr(server_app._llama_proxy, "_current_model", None) is not calibrated_model:
            return ""
        return calibration

    @app.get(MEASURE_CHAT_PATH, dependencies=[Depends(server_app.authenticate)], include_in_schema=False)
    async def readiness():
        # Never wait behind a live stream or take the outer lock that asks it to stop.
        lock = server_app.llama_inner_lock
        try:
            lock.acquire_nowait()
        except WouldBlock:
            status = "unavailable"
        else:
            try:
                status = loaded_chat_status(server_app._llama_proxy)
            finally:
                lock.release()
        return {"process_id": os.getpid(), "model": LOCAL_WIRE_MODEL, "chat_readiness": status,
                "calibration_identity": current_calibration()}

    @app.get(CACHE_STATS_PATH, dependencies=[Depends(server_app.authenticate)], include_in_schema=False)
    async def cache_stats():
        # The last chat request's reuse, read behind a running generation (the inner lock), never interrupting it.
        async with server_app.llama_inner_lock:
            model = getattr(server_app._llama_proxy, "_current_model", None)
            return {"process_id": os.getpid(), **local_model_checkpoints.cache_stats(model)}

    @app.post(MEASURE_CHAT_PATH, dependencies=[Depends(server_app.authenticate)])
    async def measure(body: CreateChatCompletionRequest):
        # The vendor model drops the template's own arguments; the count takes them as the carrier bound them.
        counted = {**body.model_dump(), "chat_template_kwargs": _TEMPLATE_ARGUMENTS.get()}
        async with server_app.llama_inner_lock:
            return {**measure_chat_input(server_app._llama_proxy(body.model), counted), "calibration_identity": calibration}

    @app.post(MEASURE_LOADED_CHAT_PATH, dependencies=[Depends(server_app.authenticate)])
    async def measure_loaded(body: CreateChatCompletionRequest):
        # A distinct path makes an old companion refuse instead of ignoring a flag and taking the legacy path.
        proof = {"process_id": os.getpid(), "loaded_only": True}
        lock = server_app.llama_inner_lock
        try:
            lock.acquire_nowait()
        except WouldBlock:
            return {**proof, "reason": "count_busy"}
        try:
            proxy = server_app._llama_proxy
            status = loaded_chat_status(proxy) if body.model == LOCAL_WIRE_MODEL else "selected_model_not_loaded"
            if status != "ready":
                return {**proof, "reason": "selected_formatter_unverified" if status == "unavailable" else status}
            from ouroboros.nano_budget_reference import MIXED

            model = proxy._current_model
            counted = {**body.model_dump(), "chat_template_kwargs": _TEMPLATE_ARGUMENTS.get()}
            exact = measure_chat_input(model, counted)
            sample = len(model.tokenize(MIXED.encode(), add_bos=False, special=False)) if exact["input_is_exact"] else None
            key = current_calibration()
            if key and vocab_recipe is not None:
                proof["vocab_recipe"] = vocab_recipe
            return {**exact, **proof, "reference_text_tokens": sample, "calibration_identity": key}
        finally:
            lock.release()

    @app.post(COUNT_TEXT_PATH, dependencies=[Depends(server_app.authenticate)])
    async def count_text(body: CountTextRequest):
        # The optional planning count: the vocabulary's own count of each text, and nothing else. It never waits
        # behind a generation (its caller has a five-second deadline and a start to keep), never takes the outer
        # lock that asks a stream to stop, and never selects a model while the engine is busy. The mandatory count
        # of a request (``measure``) keeps waiting for the inference lock.
        lock = server_app.llama_inner_lock
        texts = list(body.texts)
        try:
            lock.acquire_nowait()
        except WouldBlock:
            return {**text_count_refusal(texts, COUNT_TEXT_BUSY), "calibration_identity": calibration}
        try:
            return {**count_text_tokens(server_app._llama_proxy(LOCAL_WIRE_MODEL), texts),
                    "calibration_identity": calibration}
        finally:
            lock.release()

    return app


def name_cached_tokens_in_usage() -> None:
    """The vendor's own usage type names one more field, the optional ``prompt_tokens_details.cached_tokens`` a
    reply of the saved states carries. Its chat route declares a response model built from that type, and FastAPI
    serializes through it: the field must be named before the vendor's server module builds its routes, and the
    model then goes on converting, filtering and describing the rest of the reply."""
    try:
        from llama_cpp import llama_types
        from typing_extensions import NotRequired, TypedDict

        details = TypedDict("PromptTokensDetails", {"cached_tokens": int})
        llama_types.CompletionUsage.__annotations__.setdefault("prompt_tokens_details", NotRequired[details])
    except (ImportError, AttributeError):
        pass  # a vendor without that type answers as it does


def owned_create_app(create_app):
    """The vendor's ``create_app`` with this server's own routes, the served vocabulary's identity included.

    ``model_settings`` is the vendor's own keyword (``server/__main__.py``): one ordinary native GGUF setting gives
    the loaded vocabulary and template their ``calibration_identity``. A non-empty ``CONFIG_FILE`` owns every model
    setting and has no identity to reuse. An empty one is the launch helpers' "no config file"
    (``with_last_position_logits``), so the wrapper treats it as none; llama-cpp-python 0.3.38's own ``create_app``
    refuses an empty one before this wrapper's answer is used, so the rule matters only for a vendor that accepts it.
    """
    def owned_app(*args, **kwargs):
        from llama_cpp.server import app as server_app

        selected = kwargs.get("model_settings") or ()
        artifact = calibration_artifact(selected[0]) if len(selected) == 1 and not os.environ.get("CONFIG_FILE") else None
        app = create_app(*args, **kwargs)
        model = getattr(getattr(server_app, "_llama_proxy", None), "_current_model", None)
        calibration = calibration_identity(artifact, model)
        recipe = None
        if calibration:
            formatter = served_chat_formatter(model)
            formatter = getattr(formatter, "__wrapped__", formatter)
            # The one reproducible native renderer; the serving counter handles templates consulting the clock.
            if formatter.add_generation_prompt is True and "strftime_now" not in formatter.template:
                recipe = dict(template=formatter.template, bos_token=formatter.bos_token, eos_token=formatter.eos_token)
        return with_template_arguments(with_measurement_route(app, calibration=calibration, vocab_recipe=recipe,
                                                             calibrated_model=model if recipe is not None else None))

    return owned_app


def main():
    """Use the vendor's CLI/configuration/uvicorn lifecycle without a second server."""
    name_cached_tokens_in_usage()  # before the vendor's server module is imported: it builds its routes there
    from llama_cpp.server import __main__ as server

    install_served_formatter_call()
    local_model_checkpoints.install_hybrid_checkpoints()
    install_checkpointed_chat()
    install_validation_refusal()
    install_abandoned_request_stop()
    create_app = server.create_app
    owned_app = owned_create_app(create_app)
    server.create_app = owned_app
    try:
        server.main()
    finally:
        server.create_app = create_app


if __name__ == "__main__":
    main()
