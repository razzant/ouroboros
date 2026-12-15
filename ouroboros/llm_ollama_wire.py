"""Lossless supported chat shapes at Ollama's native JSON/NDJSON boundary.

Remote media and unsupported blocks fail before dispatch: fetching arbitrary URLs
or quietly dropping an attachment would change the caller's input contract.
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
import copy
import json
import re
import uuid

import httpx

from ouroboros.llm_stream import (
    IncompleteProviderStream, ProviderStreamError, RejectedProviderStream, _tool_call_problem, retain_stream,
)
from ouroboros.transport_custody import ProviderNotDispatched


def _version_number(doc):
    version = (doc or {}).get("version")
    if isinstance(version, str) and re.fullmatch(r"\d+\.\d+\.\d+(?:-[\w.-]+)?(?:\+[\w.-]+)?", version):
        return version
    return ""


# Wire fact (External facts, docs/development/02-naming-and-boundaries.md): the lower bound 0.12.6 comes
# from ollama/ollama#12582, the release whose /api/chat takes truncate:false and shift:false (sent by us).
# The dated link, api/types.go at v0.40.16 (https://github.com/ollama/ollama/blob/v0.40.16/api/types.go),
# read 2026-11-18, is documentation of the wire shape: not a new live observation and not proof for the
# exact server. Separately, a reply's prompt_eval_cached_count is read and validated when present
# (llm_ollama_wire.Reply._terminal_usage) but proves nothing about input being kept.
# Re-check: a native send refreshes version and /api/ps; _load_window re-reads /api/show when the version
# or digest changed, the digest is unconfirmed or the record is stale. Stale support risks silent input
# loss or a wrong window/reasoning mode; stale absence can refuse a working server.
GUARD_SINCE = "0.12.6"  # the first release whose /api/chat takes truncate:false and shift:false


def _supports_guard(version):
    release, since = (tuple(map(int, re.match(r"\d+\.\d+\.\d+", text)[0].split("."))) for text in (version, GUARD_SINCE))
    return release > since or release == since and "-" not in version.partition("+")[0]


def update_to(version):
    """The release an Ollama version read must reach for that guard: '' when it has it, or is no version."""
    return "" if not _version_number({"version": version}) or _supports_guard(version) else GUARD_SINCE


# Only the native /api/chat boundary types these protocol errors. Generic
# OpenAI-compatible prose is still classified solely by context_budget.
_NATIVE_CONTEXT_ERROR = re.compile(
    r"request \(\d+ tokens\) exceeds the available context size \(\d+ tokens\), try increasing it"
    r"|the prompt is longer than the context length currently available to the model"
    r"(?:; shorten the prompt, adjust the context length in settings, or use a model with a longer context length)?")


def native_error_body(body):
    """Type native Ollama's exact size verdict; leave other bodies and words intact.

    No numeric extraction here: provider_answer reads the normalized body and
    size_refusal extracts counts only after upstream recognizes its type.
    """
    message = body.get("error") if isinstance(body, dict) else None
    if isinstance(message, str) and _NATIVE_CONTEXT_ERROR.fullmatch(message):
        return {**body, "error": {"code": 400, "type": "ollama_context_length_exceeded", "message": message}}
    return body


class OllamaIntegrityError(ValueError):
    """A native protocol value could not be used.

    ``retryable`` is read by ``loop_llm_call.classify_llm_exception``: the same
    request to the same server gives the same verdict, so only the classes whose
    cause can change by itself (a busy store, a transient discovery read, the
    nondeterministic length of a generation) ask for a repeat."""
    code, kind, retryable = "ollama_invalid_response", "provider_error", False


class OllamaRouteUnsettledError(OllamaIntegrityError, ProviderNotDispatched):
    """Discovery or its durable record could not finish; nothing was sent to /v1."""
    code, kind, retryable = "ollama_route_unsettled", "provider_transient", True


class OllamaUnsupportedRequest(OllamaIntegrityError, ProviderNotDispatched):
    """A request shape the native API cannot carry without losing part of it."""
    code, kind = "ollama_unsupported_request", "bad_request"


TEXT_JOIN = "\n"  # what a native row's text parts are joined with (``_content_rows``); a tool result's go without one


def _content_rows(role, content, image_urls, notice_part=False, paired=False):
    """``notice_part``: the host put a local notice as this content's own leading part (its insertion fact).
    ``paired``: the copy a strict template accepts (``llm_messages.alternating_turns`` then bridges its rows), where
    each image row carries the text before it, which Ollama's renderer prints before the image, as one string never
    could (``image_context`` binds every image to its own row)."""
    if content is None or isinstance(content, str):
        return [{"role": role, "content": content or ""}]
    if not isinstance(content, list):
        raise OllamaUnsupportedRequest("Unsupported Ollama message content")
    parts = []
    for block in content:
        kind = block.get("type") if isinstance(block, dict) else None
        if kind == "text" and isinstance(block.get("text"), str):
            parts.append({"role": role, "content": block["text"]})
        elif kind == "image_url":
            source = block.get("image_url")
            url = source.get("url") if isinstance(source, dict) else source
            if not isinstance(url, str) or not url.startswith("data:image/") or ";base64," not in url:
                raise OllamaUnsupportedRequest("Ollama native chat requires inline base64 images")
            image_urls.append(url)
            parts.append({"role": role, "content": "", "images": [url.split(";base64,", 1)[1]]})
        else:
            raise OllamaUnsupportedRequest(f"Unsupported Ollama message block: {kind}")
    # Ollama's own compatible reader splits mixed content into same-role messages:
    # one image array next to concatenated text cannot say which caption belongs where.
    if any("images" in part for part in parts):
        if paired:
            rows, texts = [], []
            for part in parts:
                if "images" in part:
                    rows.append({**part, "content": "\n".join(texts)})
                    texts = []
                else:
                    texts.append(part["content"])
            return [*rows, *([{"role": role, "content": "\n".join(texts)}] if texts else [])]
        if notice_part and len(parts) > 1 and "images" in parts[1] and not parts[1]["content"]:
            # The host's local notice before the person's first image (``llm_messages._opened_by_notice``) rides
            # that image's row, so it adds no row of its own and the other parts keep their rows and order.
            return [{**parts[1], "content": parts[0]["content"]}, *parts[2:]]
        return parts
    separator = "" if role == "tool" else TEXT_JOIN
    return [{"role": role, "content": separator.join(part["content"] for part in parts)}]


def native_messages(messages, image_urls=None, *, notice=None, paired=False, notes=None):
    """``notice``: the local projection's insertion fact (``llm_messages.project_local_system_prefix``), the one
    witness of a notice the host put in; a message quoting one is the person's text. ``paired``: as ``_content_rows``.
    ``notes``: a list given the positions of the native rows that stand for a capsule (``llm_messages.note_row``)."""
    from ouroboros.llm_messages import (
        _decode_strict_json, _strict_json_value_ok, normalize_tool_call_arguments_object, note_row,
        project_wire_messages,
    )

    result, names = [], {}
    if image_urls is None:
        image_urls = []
    own = notice.get("message") if isinstance(notice, dict) and notice.get("part") == "own" else None
    projected = project_wire_messages(messages)
    n_projected = len(projected)
    for index, message in enumerate(projected):
        parts = _content_rows(message["role"], message.get("content"), image_urls, notice_part=index == own,
                              paired=paired)
        row = parts[-1]
        if message.get("reasoning"):
            row["thinking"] = message["reasoning"]
        if message.get("tool_calls"):
            paired_counts = {}
            cursor = index + 1
            while cursor < n_projected:
                later = projected[cursor]
                if later.get("role") == "assistant":
                    break
                if later.get("role") == "tool" and later.get("tool_call_id"):
                    tid = later["tool_call_id"]
                    paired_counts[tid] = paired_counts.get(tid, 0) + 1
                cursor += 1
            call_id_counts = {}
            for call in message["tool_calls"]:
                cid = call.get("id")
                call_id_counts[cid] = call_id_counts.get(cid, 0) + 1
            row["tool_calls"] = []
            for call in message["tool_calls"]:
                function = copy.deepcopy(call["function"])
                args = function.get("arguments", {})
                cid = call.get("id")
                if cid and paired_counts.get(cid) == 1 and call_id_counts.get(cid) == 1:
                    function["arguments"] = normalize_tool_call_arguments_object(args)
                else:
                    if isinstance(args, str):
                        ok, parsed = _decode_strict_json(args)
                        if not ok:
                            raise OllamaUnsupportedRequest("Ollama tool arguments must be valid JSON")
                        if not isinstance(parsed, dict):
                            raise OllamaUnsupportedRequest("Ollama tool arguments must be a JSON object")
                        function["arguments"] = parsed
                    elif isinstance(args, dict):
                        if not _strict_json_value_ok(args):
                            raise OllamaUnsupportedRequest("Ollama tool arguments must be valid JSON")
                        function["arguments"] = args
                    else:
                        raise OllamaUnsupportedRequest("Ollama tool arguments must be a JSON object")
                row["tool_calls"].append({"id": call["id"], "function": function})
                names[call["id"]] = function["name"]
        if message["role"] == "tool":
            name = message.get("tool_name") or message.get("name") or names.get(message.get("tool_call_id"))
            if not name:
                raise OllamaUnsupportedRequest("Ollama tool result has no matching call name")
            for part in parts:
                part["tool_name"] = name
                if message.get("tool_call_id"):
                    part["tool_call_id"] = message["tool_call_id"]
        if notes is not None and note_row(messages[index]):
            notes.extend(range(len(result), len(result) + len(parts)))
        result.extend(parts)
    return result


def ollama_exposure(candidate):
    """Native thinking is the canonical reasoning field after translation; never rewrite the send."""
    from ouroboros.model_send_seal import counted_wire_exposure

    rows = [{**row, "reasoning": row["thinking"]} if "thinking" in row else row for row in candidate["messages"]]
    return counted_wire_exposure({"messages": rows})


def image_context(payload, urls):
    """Put the exact source URLs back on the final image rows for sizing and refusal attribution."""
    if not urls:
        return None
    rows = list(payload["messages"])
    positions = (i for i, row in enumerate(rows) if "images" in row)
    for i, url in zip(positions, urls, strict=True):
        row = dict(rows[i])
        if row.pop("images") != [url.split(";base64,", 1)[1]]:
            raise OllamaIntegrityError("Ollama image changed during request preparation")
        parts = [{"type": "text", "text": row["content"]}] if row["content"] else []
        row["content"] = [*parts, {"type": "image_url", "image_url": {"url": url}}]
        rows[i] = row
    return {**payload, "messages": rows}


GGUF_TEMPLATE = "gguf_chat_template"  # the record's ``template_source`` on the one path a turn order is refused


def names_go_template(target):
    """Whether the route's record names a template source other than a GGUF's Jinja one (a Go template joins turns
    itself): no repair and no record read there. An unnamed source (Ollama before ``/api/show`` named it, a record
    saved before, an empty name) is no such name."""
    source = (target.get("ollama_record") or {}).get("template_source")
    return bool(source) and source != GGUF_TEMPLATE


def native_copy(target, messages, image_urls=None, alternating=None, paged=False):
    """``(projected messages, native rows)`` this lane sends for ``messages``: the local system projection (its
    insertion fact on ``target``'s ``wire_layout``), each row native and, where the route's record asks (or
    ``alternating``), each image paired with the text before it and the turns alternating, the fact beside
    (``local_role_order``). ``paged``: the paged form (``local_request_pages``) where neither that order nor a Go
    template (which takes no checkpoint at a message's start) stands against it."""
    from ouroboros.llm_messages import (
        ALTERNATING_TURNS_KEY, NOTE_ROWS_KEY, STABLE_PREFIX_BLOCKS_KEY, alternating_turns, project_local_system_prefix,
        system_spans,
    )
    from ouroboros.local_request_pages import pages_allowed
    from ouroboros.local_role_order import alternating_route

    go = names_go_template(target)
    strict = alternating if alternating is not None else not go and alternating_route(target, "ollama/chat")
    declared = (messages[0] if messages and isinstance(messages[0], dict) else {}).get(STABLE_PREFIX_BLOCKS_KEY)
    # a local server: its cache resumes at message boundaries
    messages, moved, notice = project_local_system_prefix(messages, layered=paged and not go and pages_allowed(strict))
    target.pop("wire_layout", None)  # a reused target keeps no earlier build's notice
    layout = {"local_stable_prefix": True, "moved_blocks": moved, "notice": notice} if moved else {}
    if spans := system_spans(messages[0] if messages else None, TEXT_JOIN):  # its system row, before roles go
        layout["system_spans"] = spans
        if notice is not None:  # C's head, if any, is the range after the stable blocks
            notice["stable_blocks"] = int(declared)
    if layout:  # the per-call target carries the shape into usage (``llm_ollama._result``)
        target["wire_layout"] = layout
    found = []
    rows = native_messages(messages, image_urls, notice=notice, paired=strict, notes=found)
    notes = [index - len(rows) for index in found]  # counted from the end, as ``llm_messages.note_rows``
    if notes:  # each a string of its own on any copy of these rows (``alternating_turns``)
        target["wire_layout"] = {**(target.get("wire_layout") or {}), NOTE_ROWS_KEY: notes}
    if strict:
        rows, fact = alternating_turns(rows, notes)
        target["wire_layout"] = {**(target.get("wire_layout") or {}), ALTERNATING_TURNS_KEY: fact}
    return messages, rows


def payload_for(target, messages, tools, reasoning_effort, max_tokens, tool_choice, temperature,
                *, stream, response_format, window, image_urls=None, alternating=None, tools_optional=False,
                defer_reply=False):
    """``alternating``: send the copy a strict template accepts (a Jinja template Ollama took from a GGUF refused the
    ordinary one, ``local_role_order``); None asks the route's record. Go templates join turns themselves.

    ``tools_optional``: the caller takes a conversation without its catalogue on this call (one boolean, the caller's
    own reading of its round; off unless it says so). Then an ``auto`` catalogue goes out of the request when this
    send's own ``/api/show`` states the model runs here and takes no tools (``ollama_tools``,
    ``llm_ollama._load_window``), never by a stored display fact: ``wire_layout.tools_withheld`` names the tag, the
    manifest that ``show`` selected (``""`` unknown) and whether the messages carry earlier tool calls or results,
    which the template may print or skip without the catalogue; a tool call in the answer is not run (``Reply``).
    Without the leave the catalogue goes as before and Ollama refuses it: the refusal carries the words that the
    model's turns go to the Fallback models (``tools_refused``, ``llm_ollama._stamp_refusal``), told once per route.
    The messages, the effort and the reply format are as they were; a required or named choice is refused before as
    always, and ``none`` sends no catalogue as before."""
    from ouroboros.llm_attempt import bound_reply_allowance, pages_fit
    from ouroboros.local_role_order import NO_WALK, OLLAMA, REFUSED, ROUTED, template_caution, tool_rows
    from ouroboros.openai_chat_dispatch import sanitize_function_tools
    source, start = messages, len(image_urls or ())
    messages, rows = native_copy(target, source, image_urls, alternating, paged=True)
    sent = tools if tools and tool_choice != "none" and not (
        tools_optional and target.get("ollama_tools") is False) else []
    if "pieces" in ((target.get("wire_layout") or {}).get("notice") or {}) and not pages_fit(
            target, {"messages": messages, "tools": sent, "max_tokens": max_tokens}):  # the catalogue it will carry
        if image_urls is not None:
            del image_urls[start:]  # the one notice's copy collects its images again
        messages, rows = native_copy(target, source, image_urls, alternating)
    logical = {"model": target["resolved_model"], "messages": messages, "max_tokens": max_tokens}
    if tools and tool_choice != "none":
        if tool_choice != "auto":
            raise OllamaUnsupportedRequest("Ollama native chat does not support forced tool_choice")
        if tools_optional and target.get("ollama_tools") is False:
            target["wire_layout"] = {**(target.get("wire_layout") or {}), "tools_withheld": {
                "source": OLLAMA, "model": target["resolved_model"], "digest": target.get("ollama_selected") or "",
                "tool_history": tool_rows(messages)}}
        else:
            logical["tools"] = sanitize_function_tools(tools, description_normalizer=lambda value: str(value or ""))
            if target.get("ollama_tools") is False:  # Ollama refuses it; the caller's other routes take the round
                target["tools_refused"] = template_caution(REFUSED if NO_WALK.get() else ROUTED, target,
                                                           target.get("ollama_selected") or target["resolved_model"])
    if not defer_reply:  # only raised Main limits wait for the clock-stamped native copy
        logical = bound_reply_allowance(target, logical)
    payload = {"model": logical["model"], "messages": rows, "stream": bool(stream),
               "truncate": False, "shift": False, "options": {"num_predict": logical["max_tokens"]}}
    if window:
        payload["options"]["num_ctx"] = window
    if target.get("ollama_keep_alive"):  # the owner's choice; each chat starts Ollama's unload timer anew
        payload["keep_alive"] = target["ollama_keep_alive"]
    if temperature is not None:
        payload["options"]["temperature"] = temperature
    mode = target.get("ollama_thinking_mode")
    if reasoning_effort == "none":
        payload["think"] = False
    elif reasoning_effort and mode:
        # v0.40.16 openai.ThinkingFromReasoningEffort. A descriptor may name its own levels.
        legacy = {"minimal": "low", "xhigh": "max", "ultra": "max"}.get(reasoning_effort, reasoning_effort)
        known_level = legacy in {"low", "medium", "high", "max"}
        if mode == "legacy":
            if not known_level:
                raise OllamaUnsupportedRequest(f"Unsupported Ollama reasoning effort: {reasoning_effort}")
            payload["think"] = legacy
        else:
            payload["think"] = True if mode == "boolean" and known_level else reasoning_effort
    if "tools" in logical:
        payload["tools"] = logical["tools"]
    if response_format is not None:
        kind = response_format.get("type") if isinstance(response_format, dict) else None
        if kind == "json_object":
            payload["format"] = "json"
        elif kind == "json_schema":
            spec = response_format.get("json_schema")
            if not isinstance(spec, dict) or not isinstance(spec.get("schema"), dict):
                raise OllamaUnsupportedRequest("Ollama json_schema requires a schema object")
            payload["format"] = spec["schema"]
        elif kind != "text":
            raise OllamaUnsupportedRequest("Unsupported Ollama response_format")
    return payload


class Reply:
    """Accumulate native frames; a missing terminal receipt is never a success. ``withheld``: the request's catalogue
    was withheld (``payload_for``), so a tool call in its answer is a reply no handler may run: the complete answer
    and its usage are kept, and it goes out as an unusable reply (``RejectedProviderStream``)."""
    def __init__(self, *, withheld=False):
        self.text, self.thinking, self.calls = [], [], []
        self.final = self.usage = None
        self.counted = False  # a positive eval_count in any frame of this request
        self.assembled = None  # the settled reply; set only with its retained receipt
        self.withheld = withheld

    @contextmanager
    def stream(self, *, ndjson=True):
        """Keep received bytes even on a socket error between two native frames."""
        from ouroboros.usage_accounting import last_physical_attempt_capture
        raw = bytearray()
        start = 0

        def feed(chunk):
            nonlocal start
            search = len(raw)
            raw.extend(chunk)
            if not ndjson:
                return False  # one JSON document, possibly pretty-printed
            while (end := raw.find(b"\n", search)) >= 0:
                line = raw[start:end]
                start = search = end + 1
                if line.strip():
                    self.add_line(line)
                    if self.final is not None:
                        return True
            return False

        capture = last_physical_attempt_capture()
        facts = {"attempt_id": str(getattr(capture, "attempt_id", "") or "")}
        reset = False
        try:
            try:
                yield feed
            except httpx.RequestError:
                reset = True
                # A reset can follow a complete last object without its optional final newline.
                # Parse any tail once. A partial frame or missing done still holds the attempt.
                if self.final is None and start == len(raw):
                    raise
            if self.final is None and start < len(raw):
                line = raw[start:]
                if line.strip():
                    try:
                        frame = json.loads(line)
                    except ValueError as exc:
                        raise IncompleteProviderStream("Ollama response ended within a JSON object") from exc
                    start = len(raw)
                    self.add(frame)
            if self.final is None:
                raise IncompleteProviderStream("Ollama response ended without done:true")
            self.assembled = self.response()
        except BaseException as exc:
            if not raw and isinstance(exc, httpx.HTTPError):
                raise  # the transport or HTTP refusal owns the outcome before a reply body
            if isinstance(exc, asyncio.CancelledError) and self._settle_buffered_terminal(raw, start, facts):
                raise  # the paid answer is settled and retained; the cancellation still reaches its caller
            has_partial = any(self.text) or any(self.thinking) or bool(self.calls)
            received = has_partial or self.counted
            unfinished = self.final is None and bool(raw[start:].strip()) and not isinstance(exc, ProviderStreamError)
            error = exc
            if self.final is not None and isinstance(exc, OllamaIntegrityError):
                error = RejectedProviderStream(str(exc), usage=self.usage)
            elif self.final is None and (isinstance(exc, httpx.RequestError)
                    or received and isinstance(exc, (OllamaIntegrityError, ProviderStreamError))):
                error = IncompleteProviderStream("Ollama stream ended before a valid terminal frame")
            # A count alone began the answer (the receipt) but leaves nothing to keep: only the server's own error
            # after it ends the call as a started answer; a silent end leaves the caller's transport recovery open.
            counted_error = self.counted and isinstance(exc, (OllamaIntegrityError, ProviderStreamError))
            if (has_partial or unfinished or counted_error) and isinstance(error, IncompleteProviderStream):
                error.retain_partial_reply = True
            partial = {"content": "".join(self.text), "thinking": "".join(self.thinking), "tool_calls": self.calls}
            retain_stream(raw, partial, {**facts, "complete": self.final is not None,
                          "model_output_received": received or unfinished}, error)
            if error is not exc:
                raise error from exc
            raise
        if not ndjson and not reset:
            return  # Ordinary JSON already settles through the physical attempt.
        self._retain_terminal(raw, facts)

    def _retain_terminal(self, raw, facts):
        receipt = retain_stream(raw, self.assembled, {**facts, "complete": True})
        self.assembled["_stream_receipt"] = receipt
        if receipt.get("manifest_ref"):
            self.assembled["usage"]["cost_evidence"] = {"stream_receipt": receipt["manifest_ref"]}

    def _settle_buffered_terminal(self, raw, start, facts) -> bool:
        """Settle a complete terminal reply that a caller cancellation overtook.

        A Pause/Stop can land after the terminal bytes were buffered but before
        the transport reported EOF (nonstream) or while the response was closing
        (NDJSON). When the buffer holds one complete, valid terminal reply, the
        original attempt keeps exactly that paid answer and its usage, retained
        under this attempt's receipt; a partial byte prefix or an invalid
        terminal stays under unknown-outcome custody. No network read happens
        here, so the caller's cancellation is never delayed."""
        try:
            if self.final is None:
                tail = raw[start:]
                frame = json.loads(tail) if tail.strip() else None
                if not (isinstance(frame, dict) and frame.get("done") is True):
                    return False  # genuinely partial: the attempt stays uncertain
                self.add(frame)
            self.assembled = self.response()
        except Exception:
            self.assembled = None
            return False
        self._retain_terminal(raw, facts)
        return True

    def add_line(self, line):
        try:
            frame = json.loads(line)
        except ValueError as error:
            raise OllamaIntegrityError("Ollama sent invalid NDJSON; no complete response could be read") from error
        self.add(frame)

    def add(self, frame):
        if not isinstance(frame, dict):
            raise OllamaIntegrityError("Ollama response frame must be a JSON object")
        if self.final is not None:
            raise OllamaIntegrityError("Ollama sent data after its terminal frame")
        count = frame.get("eval_count")  # a positive output count in any frame began the answer, until the request ends
        self.counted = self.counted or (type(count) is int and count > 0)
        if frame.get("error"):
            normalized = native_error_body(frame)
            if normalized is frame:  # the frame's own fields stay (its output, an error object's code)
                inner = frame["error"] if isinstance(frame["error"], dict) else {}
                normalized = {**frame, "error": {"message": str(frame["error"]), "type": "ollama_stream_error", **inner}}
            said = frame.get("message")
            if isinstance(said, dict):  # output in this frame began the answer, as an earlier frame's does (``received``)
                self.text.append(said.get("content") if isinstance(said.get("content"), str) else "")
                self.thinking.append(said.get("thinking") if isinstance(said.get("thinking"), str) else "")
                self.calls.extend(said.get("tool_calls") if isinstance(said.get("tool_calls"), list) else [])
            error = ProviderStreamError(normalized)
            error.adapter_typed_body = True  # its code and type are this adapter's reading of the frame's words
            raise error
        if frame.get("done") is True:
            self.final = frame
            self._terminal_usage(frame)
        message = frame.get("message", {})
        if not isinstance(message, dict):
            raise OllamaIntegrityError("Ollama message is not an object")
        text, thinking, calls = message.get("content", ""), message.get("thinking", ""), message.get("tool_calls", [])
        if not isinstance(text, str) or not isinstance(thinking, str) or not isinstance(calls, list):
            raise OllamaIntegrityError("Ollama message has invalid content, thinking or tool calls")
        self.text.append(text)
        self.thinking.append(thinking)
        self.calls.extend(calls)
    def _terminal_usage(self, frame):
        def count(key):
            value = frame.get(key)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise OllamaIntegrityError(f"Ollama omitted or invalidated {key}")
            return value

        prompt, output = count("prompt_eval_count"), count("eval_count")
        self.usage = {"prompt_tokens": prompt, "completion_tokens": output, "total_tokens": prompt + output}
        if "prompt_eval_cached_count" in frame:
            cached = count("prompt_eval_cached_count")
            if cached > prompt:
                raise OllamaIntegrityError("Ollama cache count exceeds its total input count")
            self.usage["prompt_tokens_details"] = {"cached_tokens": cached}

    def response(self):
        if self.final is None:
            raise OllamaIntegrityError("Ollama connection ended without a complete response")
        message = {"role": "assistant", "content": "".join(self.text)}
        if any(self.thinking):
            message["reasoning"] = "".join(self.thinking)
        if self.calls and self.withheld:
            raise OllamaIntegrityError("Ollama answered with a tool call a request without its tools could not offer")
        if self.calls:
            message["tool_calls"] = []
            for call in self.calls:
                function = call.get("function") if isinstance(call, dict) else None
                if not isinstance(function, dict) or not isinstance(function.get("arguments"), dict):
                    raise OllamaIntegrityError("Ollama returned invalid tool arguments")
                identity = call.get("id", "")
                normalized = {"id": identity if identity != "" else "call_" + uuid.uuid4().hex,
                              "type": "function", "function": {
                                  **function, "arguments": json.dumps(function["arguments"], ensure_ascii=False)}}
                if problem := _tool_call_problem(normalized):
                    raise OllamaIntegrityError(f"Ollama tool call: {problem}")
                message["tool_calls"].append(normalized)
        reason = self.final.get("done_reason")
        if reason not in ("stop", "length"):
            raise OllamaIntegrityError(f"Ollama chat has no valid finish reason: {reason!r}")
        finish = "tool_calls" if reason == "stop" and self.calls else reason
        return {"model": self.final.get("model"), "choices": [{"message": message, "finish_reason": finish}],
                "done_reason": reason, "usage": self.usage}
