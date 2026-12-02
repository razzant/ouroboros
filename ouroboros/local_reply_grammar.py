"""The built-in model's reply grammar: the tool calls and leading reasoning its model writes as text.

The built-in server's generic Jinja handler (llama-cpp-python 0.3.38 ``llama_chat_format.py``) returns what the model
generated as the reply's content: it parses no call and separates no reasoning. The built-in lane reads that text here
(``llm_local._chat_local``), and Setup's Test reads its reply through the same entry
(``LLMClient._parse_tool_calls_from_content``, ``local_model_probe``). The person's own server parses its model's
replies itself, from tokens its text may no longer hold, so its text is never read here.

Two grammars, each known by its own markers, which do not overlap; no model name, family or template chooses (BIBLE
P5: a wire protocol is read in code):

- Qwen: ``<tool_call>`` blocks holding a JSON object (Qwen3 and earlier) or ``<function=NAME><parameter=KEY>…``
  (Qwen3.5 and later), reasoning in ``<think>`` (``llm_local._split_leading_reasoning``);
- Gemma 4: ``<|tool_call>call:NAME{key:value,…}<tool_call|>`` in its own value notation, reasoning in a thought
  channel ``<|channel>thought…<channel|>``.

One admission rule for both, as llama.cpp's parsers have it (b12421 ``common/parsers/gemma4.cpp``,
``qwen3-coder.cpp``): leading reasoning, then words, then whole call blocks of one grammar from the reply's first call
marker to its end; every name declared in this request; arguments an object. Anything else stays the reply's text: a
marker quoted in prose, two grammars in one reply, a broken or cut call, an undeclared name. One residual: a reply that
ends in a whole, declared call quoted without code formatting is that call.

History keeps the calls function-shaped (``tool_calls``; reasoning in the portable ``reasoning`` no send carries), and
the template renders them again (``local_model_server.served_formatter_call``). Words before the calls go where the
format's template has a place for them: Qwen's renders an assistant's content before its calls, so they stay
``content``; Gemma 4's renders content after the tool responses, closing the turn, so they live in the display
projection (``DISPLAY_KEY``) alone.
"""

from __future__ import annotations

import json
import logging
import math
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from ouroboros.llm_local import _split_leading_reasoning
from ouroboros.llm_messages import DISPLAY_KEY

# The moved warnings keep the logger identity they were emitted under.
log = logging.getLogger("ouroboros.llm")

Calls = List[Tuple[str, Any]]


# --- Qwen -------------------------------------------------------------------------------------------------------------

def _declared_types(schema: Any) -> Set[str]:
    """The JSON types a parameter schema allows, through ``anyOf``/``oneOf`` branches too."""
    if not isinstance(schema, dict):
        return set()
    kinds = schema.get("type")
    found = {kinds} if isinstance(kinds, str) else {
        kind for kind in (kinds if isinstance(kinds, (list, tuple)) else ()) if isinstance(kind, str)}
    for key in ("anyOf", "oneOf"):
        branches = schema.get(key)
        for branch in branches if isinstance(branches, (list, tuple)) else ():
            found |= _declared_types(branch)
    return found


def _xml_tool_argument(value: str, schema: Any) -> Any:
    """One ``<parameter>`` value typed as the tool declares it: the template writes strings raw, other values as
    JSON. A value a string may hold stays text; an undeclared one stays text unless it is a JSON object or array."""
    kinds = _declared_types(schema)
    if "string" in kinds:
        return value
    if "boolean" in kinds and value.strip() in ("True", "False"):
        return value.strip() == "True"
    try:
        parsed = json.loads(value)
    except ValueError:
        return value
    if not kinds and not isinstance(parsed, (dict, list)):
        return value
    return parsed


def _tool_call_bodies(text: str) -> Optional[List[str]]:
    """The bodies of a reply that is nothing but ``<tool_call>`` blocks, else None. A JSON body is read by the JSON
    decoder, so a string argument may itself contain ``</tool_call>``."""
    decoder, bodies, i, n = json.JSONDecoder(), [], 0, len(text)
    while True:
        while i < n and text[i].isspace():
            i += 1
        if i == n:
            return bodies or None
        if not text.startswith("<tool_call>", i):
            return None
        i += len("<tool_call>")
        while i < n and text[i].isspace():
            i += 1
        end = None
        if text.startswith("{", i):
            try:
                end = decoder.raw_decode(text, i)[1]
            except ValueError:
                end = None  # a double-brace or malformed object: its own reader decides below
        if end is None:
            end = text.find("</tool_call>", i)
            if end < 0:
                return None
        body, j = text[i:end], end
        while j < n and text[j].isspace():
            j += 1
        if not text.startswith("</tool_call>", j):
            return None
        bodies.append(body.strip())
        i = j + len("</tool_call>")


def _parse_tool_call_block(body: str, tool_schemas: Optional[Dict[str, Any]]) -> Tuple[str, Dict[str, Any]]:
    """``(name, arguments)`` of one ``<tool_call>`` body: a JSON object (Qwen3 and earlier) or a
    ``<function=NAME><parameter=KEY>VALUE</parameter>…</function>`` block (Qwen3.5 and later)."""
    if body.startswith("{"):
        try:
            obj = json.loads(body)
        except json.JSONDecodeError:
            if body.startswith("{{") and body.endswith("}}"):
                obj = json.loads(body[1:-1])
            else:
                raise
        if not isinstance(obj, dict):
            raise ValueError("tool_call payload must be an object")
        return str(obj.get("name", "")).strip(), obj.get("arguments", {})
    function = re.fullmatch(r"<function=([^>\s]+)>(.*?)</function>", body, re.DOTALL)
    if not function:
        raise ValueError("tool_call is neither a JSON object nor a <function=...> block")
    parameter = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.DOTALL)
    if parameter.sub("", function.group(2)).strip():
        raise ValueError("text outside <parameter> blocks")
    name = function.group(1).strip()
    schema = (tool_schemas or {}).get(name) if isinstance(tool_schemas, dict) else None
    properties = schema.get("properties") if isinstance(schema, dict) else None
    properties = properties if isinstance(properties, dict) else {}
    return name, {key: _xml_tool_argument(value, properties.get(key))
                  for key, value in parameter.findall(function.group(2))}


def strip_reasoning_wrappers(text: str) -> Tuple[str, str]:
    """Strip leading think/reasoning wrappers before the first <tool_call> only."""
    reasoning_parts: list = []
    # The same leading split the plain-answer path uses (``llm_local``): reasoning the template opened in the
    # prompt arrives only closed (Qwen3.5 and later), and may itself mention a <tool_call>.
    text, leading = _split_leading_reasoning(text)
    if leading:
        reasoning_parts.append(leading)
    # Split at first <tool_call> so we never touch JSON inside tool payloads.
    tool_call_start = re.search(r"<tool_call\b", text, re.IGNORECASE)
    if tool_call_start:
        prefix = text[: tool_call_start.start()]
        suffix = text[tool_call_start.start():]
    else:
        prefix = text
        suffix = ""

    def _extract(tag: str, s: str) -> str:
        pattern = re.compile(
            r"<" + re.escape(tag) + r">(.*?)</" + re.escape(tag) + r">",
            re.DOTALL | re.IGNORECASE,
        )
        inner_texts = pattern.findall(s)
        reasoning_parts.extend(p.strip() for p in inner_texts if p.strip())
        return pattern.sub("", s)

    cleaned_prefix = _extract("think", prefix)
    cleaned_prefix = _extract("reasoning", cleaned_prefix)

    combined = (cleaned_prefix.strip() + ("\n" if cleaned_prefix.strip() and suffix else "") + suffix).strip()
    return combined, "\n\n".join(reasoning_parts)


def _qwen_reply(content: str, tool_schemas: Optional[Dict[str, Any]]) -> Optional[Tuple[str, str, Calls]]:
    """``(reasoning, words, calls)`` of a reply whose ``<tool_call>`` blocks run from its first one to its end, else
    None; a run whose body is malformed raises."""
    cleaned, reasoning = strip_reasoning_wrappers(content.strip())
    start = cleaned.find("<tool_call>")
    bodies = _tool_call_bodies(cleaned[start:]) if start >= 0 else None
    if not bodies:
        return None
    return reasoning, cleaned[:start].strip(), [_parse_tool_call_block(body, tool_schemas) for body in bodies]


# --- Gemma 4 ----------------------------------------------------------------------------------------------------------
# The shapes: chat_template.jinja of the Gemma 4 GGUFs (tests/fixtures/local_reasoning/, its calls :239-263, values
# :118-149, generation prompt :380-388) and llama.cpp b12421's reader of them (common/parsers/gemma4.cpp).
#
# External facts this reader stands on, read 2026-12-02 from GGUF headers (unsloth, ggml-org, google qat and
# lmstudio-community gemma-4-12B-it Q4 builds), llama.cpp b12421 and llama-cpp-python 0.3.38 / 0.3.34 sources, with no
# live generation (council TC r1: reviews/tc-r1-{opus,fable,astra}):
# - the call, string and channel markers (<|tool_call>, <tool_call|>, <|"|>, <|channel>, <channel|>, and
#   <|tool_response>) are USER_DEFINED tokens, which the vendor's detokenize(special=False) prints, while <|turn> and
#   <turn|> are CONTROL tokens it drops (llama.cpp conversion/gemma.py renders them "so that the chat parser can read
#   them");
# - <|tool_response> ends generation (src/llama-vocab.cpp's end-of-generation list, "gemma4") before it joins the
#   text, so a reply ends at its last <tool_call|>;
# - the built-in runtime installs the newest llama-cpp-python (local_model.py); 0.3.38's generic handler parses no
#   call (llama_chat_format.py).
# Stale support: a build whose markers are CONTROL tokens prints none of them, so its calls stay text and Setup's Test
# says tool calling failed. Stale absence: a vendor that parses the calls itself returns tool_calls, and the lane then
# reads nothing here. Recheck both on a vendor upgrade and with the first recorded Gemma 4 reply from the stand.

GEMMA4_CALL, GEMMA4_CALL_END, GEMMA4_STRING = "<|tool_call>", "<tool_call|>", '<|"|>'
GEMMA4_OPEN, GEMMA4_CLOSE = "<|channel>", "<channel|>"
_GEMMA4_THOUGHT = GEMMA4_OPEN + "thought"
_SPACE = re.compile(r"[ \t\r\n]*")
_NAME = re.compile(r"[^{\s<]+")
_BARE_KEY = re.compile(r"[^:}]+")
_NUMBER = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?")
_EMPTY_THOUGHT_REST = re.compile(r"\s*<channel\|>")


def _skip_head(text: str, pos: int, end: int) -> int:
    """``pos`` past the whitespace and the empty channels Gemma 4 writes before its words (llama.cpp's
    ``consume_empty_channels``): bare openers, lone closers, empty thoughts."""
    while pos < end:
        if text[pos].isspace():
            pos += 1
        elif text.startswith(GEMMA4_CLOSE, pos, end):
            pos += len(GEMMA4_CLOSE)
        elif text.startswith(_GEMMA4_THOUGHT, pos, end):
            empty = _EMPTY_THOUGHT_REST.match(text, pos + len(_GEMMA4_THOUGHT), end)
            if not empty:
                return pos
            pos = empty.end()
        elif text.startswith(GEMMA4_OPEN, pos, end):
            pos += len(GEMMA4_OPEN)
        else:
            return pos
    return pos


def _skip_tail(text: str, start: int, end: int) -> int:
    """``end`` before the whitespace and the empty channels Gemma 4 may write after its words: an empty thought, a
    bare opener, a lone closer (llama.cpp test-chat.cpp's edge cases)."""
    while end > start:
        if text[end - 1].isspace():
            end -= 1
        elif text.endswith(GEMMA4_CLOSE, start, end):
            inner = end - len(GEMMA4_CLOSE)
            while inner > start and text[inner - 1].isspace():
                inner -= 1
            end = (inner - len(_GEMMA4_THOUGHT) if text.endswith(_GEMMA4_THOUGHT, start, inner)
                   else end - len(GEMMA4_CLOSE))
        elif text.endswith(GEMMA4_OPEN, start, end):
            end -= len(GEMMA4_OPEN)
        else:
            return end
    return end


def _gemma4_reasoning(text: str, end: int, call_follows: bool) -> Optional[Tuple[str, str]]:
    """``(reasoning, words)`` of ``text[:end]``, the part of a Gemma 4 reply before its calls (all of a reply without
    them), or None when a thought it opens never closes and no call follows (the reply then stays whole).

    A thought comes three ways (gemma4.cpp:306-345): opened by the reply, opened by the prompt, or left open before a
    call (llama.cpp #32231). After a tool response with reasoning on, the template ends the prompt inside a thought,
    so the reply's first channel marker is the closer that ends it; a lone closer with no words after it is instead
    the stray token Gemma 4 writes after an answer. Residual: an answer that names the closer before any opener gives
    its words before it to that thought (shown as reasoning, kept whole)."""
    thoughts, pos = [], 0
    close, opened = text.find(GEMMA4_CLOSE, 0, end), text.find(GEMMA4_OPEN, 0, end)
    if close >= 0 and (opened < 0 or close < opened):
        after = close + len(GEMMA4_CLOSE)
        tail = _skip_tail(text, after, end)
        if call_follows or _skip_head(text, after, tail) < tail:
            thoughts, pos = [text[:close]], after
    while True:
        pos = _skip_head(text, pos, end)
        if not text.startswith(_GEMMA4_THOUGHT, pos, end):
            break
        body = pos + len(_GEMMA4_THOUGHT)
        close = text.find(GEMMA4_CLOSE, body, end)
        if close < 0 and not call_follows:
            return None
        thoughts.append(text[body:close if close >= 0 else end])
        pos = close + len(GEMMA4_CLOSE) if close >= 0 else end
    reasoning = "\n\n".join(part for part in (thought.strip() for thought in thoughts) if part)
    return reasoning, text[pos:_skip_tail(text, pos, end)]


def _gemma4_value(text: str, i: int) -> Tuple[Any, int]:
    """One value of Gemma 4's notation at ``i`` and the index after it: a string between ``<|"|>`` delimiters (nothing
    inside is escaped), an object, an array, or a JSON number, ``true``, ``false``, ``null``."""
    if text.startswith(GEMMA4_STRING, i):
        close = text.find(GEMMA4_STRING, i + len(GEMMA4_STRING))
        if close < 0:
            raise ValueError("string not closed")
        return text[i + len(GEMMA4_STRING):close], close + len(GEMMA4_STRING)
    if text.startswith("{", i):
        return _gemma4_object(text, i)
    if text.startswith("[", i):
        items, i = [], _SPACE.match(text, i + 1).end()
        if text.startswith("]", i):
            return items, i + 1
        while True:
            item, i = _gemma4_value(text, i)
            items.append(item)
            i = _SPACE.match(text, i).end()
            if text.startswith("]", i):
                return items, i + 1
            if not text.startswith(",", i):
                raise ValueError(f"array item ends at {i}")
            i = _SPACE.match(text, i + 1).end()
    for word, value in (("true", True), ("false", False), ("null", None)):
        if text.startswith(word, i):
            return value, i + len(word)
    number = _NUMBER.match(text, i)
    value = json.loads(number.group(0)) if number else None
    if not number or (isinstance(value, float) and not math.isfinite(value)):
        raise ValueError(f"no value at {i}")
    return value, number.end()


def _gemma4_object(text: str, i: int) -> Tuple[Dict[str, Any], int]:
    """The object at ``text[i] == "{"``: keys bare as the template writes them or quoted (``<|"|>``, ``"``, ``'``) as
    the model sometimes does (gemma4.cpp:35-41); a key given twice makes the writing unreadable."""
    out: Dict[str, Any] = {}
    i = _SPACE.match(text, i + 1).end()
    if text.startswith("}", i):
        return out, i + 1
    while True:
        for quote in (GEMMA4_STRING, '"', "'"):
            if text.startswith(quote, i):
                close = text.find(quote, i + len(quote))
                if close < 0 or (close == i + len(quote) and quote != GEMMA4_STRING):
                    raise ValueError(f"key at {i}")
                key, i = text[i + len(quote):close], close + len(quote)
                break
        else:
            bare = _BARE_KEY.match(text, i)
            if not bare:
                raise ValueError(f"key at {i}")
            key, i = bare.group(0).strip(), bare.end()
        if not text.startswith(":", i) or key in out:
            raise ValueError(f"key {key!r} at {i}")
        out[key], i = _gemma4_value(text, _SPACE.match(text, i + 1).end())
        i = _SPACE.match(text, i).end()
        if text.startswith("}", i):
            return out, i + 1
        if not text.startswith(",", i):
            raise ValueError(f"object member ends at {i}")
        i = _SPACE.match(text, i + 1).end()


def _gemma4_reply(content: str, _tool_schemas: Any) -> Optional[Tuple[str, str, Calls]]:
    """``(reasoning, words, calls)`` of a reply with a Gemma 4 call marker, its calls running from the first marker to
    the reply's end, else None; a run that is not whole calls raises. The notation types its own values."""
    i = start = content.find(GEMMA4_CALL)
    if start < 0:
        return None
    calls: Calls = []
    while i < len(content):
        if not content.startswith(GEMMA4_CALL + "call:", i):
            raise ValueError(f"no call at {i}")
        name = _NAME.match(content, i + len(GEMMA4_CALL + "call:"))
        if not name or not content.startswith("{", name.end()):
            raise ValueError(f"no call name and arguments at {i}")
        arguments, i = _gemma4_object(content, name.end())
        if not content.startswith(GEMMA4_CALL_END, i):
            raise ValueError(f"call not closed at {i}")
        calls.append((name.group(0), arguments))
        i = _SPACE.match(content, i + len(GEMMA4_CALL_END)).end()
    reasoning, words = _gemma4_reasoning(content, start, call_follows=True)
    return reasoning, words, calls


# --- The entry --------------------------------------------------------------------------------------------------------

# Each grammar's reader, and whether its template renders an assistant's words before its calls.
_GRAMMARS = ((_qwen_reply, True), (_gemma4_reply, False))
_CALL_MARKERS = ("<tool_call>", GEMMA4_CALL)  # words before a call run hold no grammar's call opener


def read_tool_calls(msg: Dict[str, Any], allowed_tool_names: Optional[Set[str]] = None,
                    tool_schemas: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """``msg`` with the calls its text holds as ``tool_calls``, or ``msg`` itself when the admission rule (module
    docstring) admits none. ``tool_schemas`` (tool name -> its JSON parameters schema) types Qwen's XML values."""
    content = str(msg.get("content", "") or "")
    if not content.strip():
        return msg
    try:
        for read, words_in_content in _GRAMMARS:
            reply = read(content, tool_schemas)
            if reply is not None:
                break
        else:
            return msg
    except (ValueError, TypeError, AttributeError, RecursionError) as exc:
        log.warning("Rejected a local tool call: %s (%s)", content[:200], exc)
        return msg
    reasoning, words, calls = reply
    allowed = {name for name in (allowed_tool_names or ()) if name}
    refusal = next((reason for reason, refused in (
        ("another grammar's call marker before the calls", any(marker in words for marker in _CALL_MARKERS)),
        ("a tool this request did not declare", any(name not in allowed for name, _ in calls)),
        ("tool_call arguments must be an object", any(not isinstance(args, dict) for _, args in calls)),
    ) if refused), "")
    if refusal:
        log.warning("Rejected a local tool call: %s (%s)", content[:200], refusal)
        return msg
    msg = dict(msg)
    msg["tool_calls"] = [{"id": f"call_local_{i}", "type": "function",
                          "function": {"name": name, "arguments": json.dumps(args)}}
                         for i, (name, args) in enumerate(calls)]
    # The calls are the reply; its reasoning is the model's, kept for progress in the portable ``reasoning`` that
    # the outbound scrubber drops.
    msg["content"] = (words or None) if words_in_content else None
    if words and not words_in_content:
        msg[DISPLAY_KEY] = {"text": words, "reasoning": reasoning}
    if reasoning:
        msg["reasoning"] = reasoning
    log.info("Parsed %d local tool call(s) from text output", len(calls))
    return msg


def read_answer(text: str) -> Tuple[str, str]:
    """``(answer, reasoning)`` of a plain reply on the built-in lane: the leading reasoning of the grammar its first
    reasoning marker names, Gemma 4's thought channel (with the empty channels it writes beside its words) or Qwen's
    ``<think>`` (``llm_local._split_leading_reasoning``). A reply with neither is returned whole."""
    qwen = re.search(r"</?think>", text, re.IGNORECASE)
    gemma = min((at for at in (text.find(GEMMA4_OPEN), text.find(GEMMA4_CLOSE)) if at >= 0), default=-1)
    if gemma < 0 or (qwen is not None and qwen.start() < gemma):
        return _split_leading_reasoning(text)
    read = _gemma4_reasoning(text, len(text), call_follows=False)
    if read is None or (not read[0] and read[1] == text.strip()):
        return text, ""
    return read[1], read[0]
