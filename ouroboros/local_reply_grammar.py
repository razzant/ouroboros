"""The built-in model's Gemma 4 replies: tool calls and a leading thought, read from the text its server returns.

The built-in server's generic Jinja handler (llama-cpp-python 0.3.38 ``llama_chat_format.py``) returns what the model
generated as the reply's content: it parses no call and separates no reasoning. Qwen's ``<tool_call>`` blocks and
``<think>`` reasoning are read where they always were (``LLMClient._parse_tool_calls_from_content``,
``llm_local._split_leading_reasoning``). This module reads only a reply that is Gemma 4's from its first token: the
reply, continued from what the rendered prompt already wrote of it (``opened_thought``), starts with a Gemma 4 marker,
``<|channel>`` or ``<|tool_call>``. No model name, family or template chooses (BIBLE P5: a wire protocol is read in
code); every other reply is read as it was before, a Qwen template's reply among them: it continues the ``<think>`` its
prompt wrote.

Such a reply is read in its template's order: a thought, then calls; the answer comes after the tool responses (the
Gemma 4 template in ``tests/fixtures/local_reasoning/``, :232-263, :322-349). Its leading thought channels
``<|channel>thought…<channel|>`` are reasoning, and a thought never closed is all reasoning: the reply ended inside it.
The rest is calls only when it is nothing but whole calls ``<|tool_call>call:NAME{…}<tool_call|>`` of tools the
request declared and did not forbid, each read to its end, every key one the template prints back bare as itself.
Anything else is the reply's text, verbatim: words before, between or after calls, an undeclared tool, a cut call, a
quoted example.

History keeps the calls function-shaped, under ids that name this reader (``GEMMA4_CALL_ID``): the built-in server
hands their arguments to the template as objects, so the next prompt carries them in the notation the model wrote
(``local_model_server.served_formatter_call``). The thought does not go back: the template renders a past thought only
after the last user turn, and every loop round ends in a user row (the round's facts).
"""

from __future__ import annotations

import json
import logging
import math
import re
from typing import Any, Dict, List, Optional, Set, Tuple

# The moved warnings keep the logger identity they were emitted under.
log = logging.getLogger("ouroboros.llm")

# The shapes: chat_template.jinja of the Gemma 4 GGUFs (tests/fixtures/local_reasoning/, its calls :239-263, values
# :118-149, generation prompt :380-388) and llama.cpp b12421's reader of them (common/parsers/gemma4.cpp).
#
# External facts this reader stands on, read 2026-12-02 from GGUF headers (unsloth, ggml-org, google qat and
# lmstudio-community gemma-4-12B-it Q4 builds), llama.cpp b12421 and llama-cpp-python 0.3.38 / 0.3.34 sources, with no
# live generation:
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
GEMMA4_THOUGHT = GEMMA4_OPEN + "thought\n"  # how the template opens a thought (:236) and may end a prompt (:386-388)
# What a template's generation prompt may already write of the reply: Gemma 4's thought, left open after a tool
# response with reasoning on, and a Qwen template's ``<think>``, opened with reasoning on or written empty with it off
# (the shipped presets' templates in tests/fixtures/local_reasoning/, their generation prompts).
PREFILLS = (GEMMA4_THOUGHT, "<think>\n", "<think>\n\n</think>\n\n")
GEMMA4_CALL_ID = "call_gemma4_"  # the ids this reader gives its calls (``is_gemma4_call_id``)
_OWN_CALL_ID = re.compile(re.escape(GEMMA4_CALL_ID) + r"[0-9]+")
_LABEL = GEMMA4_OPEN + "thought"
_SPACE = re.compile(r"[ \t\r\n]*")
_NAME = re.compile(r"[^{\s<]+")
_BARE_KEY = re.compile(r"[^:}]+")
_NUMBER = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?")
# What a key cannot hold for the template, which prints every key bare (``format_argument(…, escape_keys=False)``,
# :248), to print it as one key that reads back as itself: the notation's own structure and its string delimiter.
_STRUCTURE = (":", ",", "{", "}", "[", "]", GEMMA4_STRING)


def opened_thought(prompt: str) -> str:
    """The thought a rendered prompt ends with (``PREFILLS``: open, or Qwen's written empty), else ``""``: the reply
    continues it. The built-in server's count reports it (``local_model_server.measure_chat_input``)."""
    return next((prefill for prefill in PREFILLS if prompt.endswith(prefill)), "")


def is_gemma4_call_id(value: Any) -> bool:
    """Whether ``value`` is an id this reader issues, ``GEMMA4_CALL_ID`` and the call's index as the whole string; the
    built-in server renders the arguments of those calls as objects (``local_model_server.object_tool_arguments``)."""
    return isinstance(value, str) and _OWN_CALL_ID.fullmatch(value) is not None


def _joined(*parts: str) -> str:
    return "\n\n".join(part.strip() for part in parts if part.strip())


def _skip_tail(text: str, start: int, end: int) -> int:
    """``end`` before the whitespace and the empty channels Gemma 4 may write after its calls: an empty thought, a
    bare opener, a lone closer (llama.cpp test-chat.cpp's edge cases)."""
    while end > start:
        if text[end - 1].isspace():
            end -= 1
        elif text.endswith(GEMMA4_CLOSE, start, end):
            inner = end - len(GEMMA4_CLOSE)
            while inner > start and text[inner - 1].isspace():
                inner -= 1
            end = inner - len(_LABEL) if text.endswith(_LABEL, start, inner) else end - len(GEMMA4_CLOSE)
        elif text.endswith(GEMMA4_OPEN, start, end):
            end -= len(GEMMA4_OPEN)
        else:
            return end
    return end


def _bare(key: str) -> bool:
    """Whether the template prints ``key`` bare so that it reads back as that key: no structure in it
    (``_STRUCTURE``), no whitespace at its edges, no quote opening it."""
    return bool(key) and key == key.strip() and key[0] not in "\"'" and not any(mark in key for mark in _STRUCTURE)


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
    the model sometimes does (gemma4.cpp:35-41). A key given twice, or one the template cannot print back as itself
    (``_bare``: its replay would name other keys), makes the writing unreadable; so does whitespace at a bare key's
    edges, which the template never prints and which could be the name's own. Around values and before a quoted key
    whitespace is formatting."""
    out: Dict[str, Any] = {}
    start = i + 1
    i = _SPACE.match(text, start).end()
    if text.startswith("}", i):
        return out, i + 1
    while True:
        for quote in (GEMMA4_STRING, '"', "'"):
            if text.startswith(quote, i):
                close = text.find(quote, i + len(quote))
                if close < 0:
                    raise ValueError(f"key at {i}")
                key, i = text[i + len(quote):close], close + len(quote)
                break
        else:
            bare = _BARE_KEY.match(text, i)
            if not bare or i > start or bare.group(0) != bare.group(0).rstrip():
                raise ValueError(f"bare key at {start} with whitespace at its edge, or none")
            key, i = bare.group(0), bare.end()
        if not text.startswith(":", i) or key in out or not _bare(key):
            raise ValueError(f"key {key!r} at {i}")
        out[key], i = _gemma4_value(text, _SPACE.match(text, i + 1).end())
        i = _SPACE.match(text, i).end()
        if text.startswith("}", i):
            return out, i + 1
        if not text.startswith(",", i):
            raise ValueError(f"object member ends at {i}")
        start = i + 1
        i = _SPACE.match(text, start).end()


def _gemma4_call_at(text: str, i: int) -> Tuple[str, Dict[str, Any], int]:
    """``(name, arguments, end)`` of the whole call ``<|tool_call>call:NAME{…}<tool_call|>`` at ``i``; raises if there
    is none."""
    if not text.startswith(GEMMA4_CALL + "call:", i):
        raise ValueError(f"no call at {i}")
    name = _NAME.match(text, i + len(GEMMA4_CALL + "call:"))
    if not name or not text.startswith("{", name.end()):
        raise ValueError(f"no call name and arguments at {i}")
    arguments, i = _gemma4_object(text, name.end())
    if not text.startswith(GEMMA4_CALL_END, i):
        raise ValueError(f"call not closed at {i}")
    return name.group(0), arguments, i + len(GEMMA4_CALL_END)


def _whole_calls(text: str, declared: Set[str]) -> List[Tuple[str, Dict[str, Any]]]:
    """The calls ``text`` is made of: whole, declared, with only whitespace between them and the empty channels the
    runtime may leave after the last (``_skip_tail``); raises on anything else."""
    calls: List[Tuple[str, Dict[str, Any]]] = []
    i, end = 0, _skip_tail(text, 0, len(text))
    while i < end:
        name, arguments, i = _gemma4_call_at(text, i)
        if name not in declared:
            raise ValueError(f"a call of {name!r}, which this request did not declare")
        calls.append((name, arguments))
        i = _SPACE.match(text, i, end).end()
    return calls


def read_gemma4_reply(msg: Dict[str, Any], tools: Any, *, opened: str = "",
                      tool_choice: Any = None) -> Optional[Dict[str, Any]]:
    """``msg`` read as a Gemma 4 reply (module docstring), or None when it is not one: it carries calls already, its
    content is not text, or that text, continued from ``opened`` (``opened_thought``), does not start with a Gemma 4
    marker. ``tools`` are the request's declared tools; ``tool_choice`` ``none`` forbids every call."""
    content = msg.get("content")
    if msg.get("tool_calls") or not isinstance(content, str):
        return None
    reply = opened + content
    pos = len(reply) - len(reply.lstrip())
    if not reply.startswith((GEMMA4_OPEN, GEMMA4_CALL), pos):
        return None
    thoughts: List[str] = []
    while reply.startswith(_LABEL, pos):
        close = reply.find(GEMMA4_CLOSE, pos)
        thoughts.append(reply[pos + len(_LABEL):close if close >= 0 else len(reply)])
        if close < 0:  # the reply ended inside its thought: all of it is reasoning
            reasoning = _joined(*thoughts)
            return {**msg, "content": "", **({"reasoning_content": reasoning} if reasoning else {})}
        pos = _SPACE.match(reply, close + len(GEMMA4_CLOSE)).end()
    reasoning, rest = _joined(*thoughts), reply[pos:].strip()
    calls: List[Tuple[str, Dict[str, Any]]] = []
    if rest.startswith(GEMMA4_CALL) and tool_choice != "none":
        functions = [tool.get("function") for tool in tools or () if isinstance(tool, dict)]
        declared = {str(function.get("name") or "").strip() for function in functions if isinstance(function, dict)}
        try:
            calls = _whole_calls(rest, declared - {""})
        except (ValueError, RecursionError) as exc:
            log.warning("A local Gemma 4 reply stays text: %s (%s)", rest[:200], exc)
    if not calls:
        return {**msg, "content": rest, **({"reasoning_content": reasoning} if reasoning else {})}
    log.info("Parsed %d local Gemma 4 tool call(s) from text output", len(calls))
    # The calls are the reply; its thought is the model's, kept for progress in the portable ``reasoning`` that the
    # outbound scrubber drops (as a Qwen call's).
    return {**msg, "content": None, **({"reasoning": reasoning} if reasoning else {}),
            "tool_calls": [{"id": f"{GEMMA4_CALL_ID}{index}", "type": "function",
                            "function": {"name": name, "arguments": json.dumps(arguments)}}
                           for index, (name, arguments) in enumerate(calls)]}
