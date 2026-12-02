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

Reasoning is read only where the grammar puts it: at the head of the reply, or where the prompt opened it (the lane
says so: ``thought_open``). A marker named later, in prose, in code or in an argument, is the reply's text.

One admission rule for both, as llama.cpp's parsers have it (b12421 ``common/parsers/gemma4.cpp``,
``qwen3-coder.cpp``): leading reasoning, then words, then whole call blocks of one grammar from the first call marker
after the reasoning to the reply's end; every name declared in this request; arguments an object. Anything else stays
the reply's text: calls standing in Markdown that quotes them (a blockquote, an indented or fenced code block), a whole
call of the other grammar before them, a broken or cut call, an undeclared name. The other grammar's marker merely
named in the words is words. One residual: a reply that ends in a whole, declared call quoted without any Markdown is
that call.

History keeps the calls function-shaped (``tool_calls``; reasoning in the portable ``reasoning`` no send carries), and
the template renders them again (``local_model_server.served_formatter_call``). Words before the calls go where the
format's template has a place for them: Qwen's renders an assistant's content before its calls, so they stay
``content``; Gemma 4's renders content after the tool responses, closing the turn, so they live in the display
projection (``DISPLAY_KEY``) alone. The thought does not go back either: Gemma 4's and Qwen 3.5's templates render a
past thought only after the last user turn, and every loop round ends in a user row (the round's facts), so carrying
it would change no prompt there; the vendor's request model drops the field besides. Its tokens are evaluated again
on the next round, a short tail after the cached prefix.
"""

from __future__ import annotations

import bisect
import json
import logging
import math
import re
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from ouroboros.llm_local import _code_spans, _split_leading_reasoning
from ouroboros.llm_messages import DISPLAY_KEY

# The moved warnings keep the logger identity they were emitted under.
log = logging.getLogger("ouroboros.llm")

Calls = List[Tuple[str, Any]]
# A reader's finding: reasoning, words, calls, the raw text right before the first call (its Markdown context) and
# the text before the calls that no reasoning the reply itself opened holds (where a call of the other grammar shows).
Reply = Tuple[str, str, Calls, str, str]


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


_WRAPPER = re.compile(r"\s*<(think|reasoning)>(.*?)</\1>", re.DOTALL | re.IGNORECASE)


def strip_reasoning_wrappers(text: str) -> Tuple[str, str]:
    """``(rest, reasoning)``: the reasoning that leads a Qwen reply. First the leading split the plain-answer path uses
    (``llm_local._split_leading_reasoning``: reasoning the template opened in the prompt arrives only closed, Qwen3.5
    and later, and may itself mention a <tool_call>), then the chain of whole ``<think>``/``<reasoning>`` blocks right
    after it (Qwen3 and earlier may write several). A wrapper after the first word is the reply's own text, as an
    example of the tags is; the chain is read once from the head, never searched for further on."""
    text, leading = _split_leading_reasoning(text)
    parts, pos = ([leading] if leading else []), 0
    while (wrapper := _WRAPPER.match(text, pos)) is not None:
        if wrapper.group(2).strip():
            parts.append(wrapper.group(2).strip())
        pos = wrapper.end()
    return text[pos:].strip(), "\n\n".join(parts)


def _joined(*parts: str) -> str:
    return "\n\n".join(part.strip() for part in parts if part.strip())


def _qwen_reply(content: str, tool_schemas: Optional[Dict[str, Any]], _thought_open: bool) -> Optional[Reply]:
    """The finding (``Reply``) of a reply whose ``<tool_call>`` blocks run from the first one after its reasoning to
    its end, else None; a run whose body is malformed raises. Reasoning a call cut short is reasoning too: an opener at
    the head that never closed, or a closer right before the calls (the template opened it, and
    ``_split_leading_reasoning`` reads only a closer on a line of its own)."""
    rest, reasoning = strip_reasoning_wrappers(content)
    start = rest.find("<tool_call>")
    bodies = _tool_call_bodies(rest[start:]) if start >= 0 else None
    if not bodies:
        return None
    before = rest[:start]
    words = before.strip()
    if words[:7].lower() == "<think>":
        reasoning, words = _joined(reasoning, words[7:]), ""
    elif words[-8:].lower() == "</think>" and "<think>" not in words.lower():
        reasoning, words = _joined(reasoning, words[:-8]), ""
    # Reasoning the reply opened itself is its own channel; reasoning only closed may hold anything.
    unopened = "" if content.lstrip()[:7].lower() in ("<think>", "<reason") else reasoning
    return (reasoning, words, [_parse_tool_call_block(body, tool_schemas) for body in bodies], before,
            unopened + "\n" + before)


def _holds_qwen_call(text: str) -> bool:
    """Whether ``text`` holds a whole ``<tool_call>`` block, not a mere mention of its marker."""
    at = text.find("<tool_call>")
    while at >= 0:
        close = text.find("</tool_call>", at)
        if close < 0:
            return False
        bodies = _tool_call_bodies(text[at:close + len("</tool_call>")])
        try:
            if bodies and _parse_tool_call_block(bodies[0], None)[0]:
                return True
        except (ValueError, TypeError, AttributeError, RecursionError):
            pass
        at = text.find("<tool_call>", at + 1)
    return False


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
    """``end`` before the whitespace and the empty channels Gemma 4 may write after its words or its calls: an empty
    thought, a bare opener, a lone closer (llama.cpp test-chat.cpp's edge cases)."""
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


def _outside_code(text: str, marker: str, pos: int, end: int, spans: List[Tuple[int, int]], ends: List[int]) -> int:
    """The index of the first ``marker`` in ``text[pos:end]`` outside a closed code span (``spans`` in order, ``ends``
    their ends; ``llm_local._code_spans``), or -1. A search goes forward only, past each span it meets."""
    at = text.find(marker, pos, end)
    while at >= 0:
        k = bisect.bisect_right(ends, at)
        if not (k < len(spans) and spans[k][0] <= at):
            return at
        at = text.find(marker, spans[k][1], end)
    return -1


def _gemma4_thoughts(text: str, end: int, thought_open: bool) -> Optional[Tuple[str, int]]:
    """``(reasoning, pos)``: the thought channels that lead ``text[:end]``, a Gemma 4 reply, and the index after them,
    or None when one never ends there. A thought leads where the grammar puts one: opened by the prompt
    (``thought_open``: after a tool response with reasoning on the template ends the prompt inside one, so the reply
    starts within it, :386-388) or opened by the reply at its head (bare openers and empty channels before it are
    noise Gemma writes). It ends at its closer, or where a call starts (llama.cpp #32231); a marker inside code is the
    thought's own words. Nothing later is a thought."""
    spans = _code_spans(text[:end])
    ends = [stop for _start, stop in spans]
    call = _outside_code(text, GEMMA4_CALL, 0, end, spans, ends)
    thoughts: List[str] = []

    def ended(body: int) -> Optional[int]:  # where the thought whose words start at ``body`` ends, else None
        close = _outside_code(text, GEMMA4_CLOSE, body, end if call < 0 else call, spans, ends)
        return close if close >= 0 else (call if call >= body else None)

    pos = 0
    if thought_open:
        pos = ended(0)
        if pos is None:
            return None
        thoughts.append(text[:pos])
        if pos == call:
            return _joined(*thoughts), pos
        pos += len(GEMMA4_CLOSE)
    while True:
        pos = _skip_head(text, pos, end)
        if not text.startswith(_GEMMA4_THOUGHT, pos, end):
            return _joined(*thoughts), pos
        body = pos + len(_GEMMA4_THOUGHT)
        pos = ended(body)
        if pos is None:
            return None
        thoughts.append(text[body:pos])
        if pos == call:
            return _joined(*thoughts), pos
        pos += len(GEMMA4_CLOSE)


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


def _gemma4_reply(content: str, _tool_schemas: Any, thought_open: bool) -> Optional[Reply]:
    """The finding (``Reply``) of a reply whose calls run from the first Gemma 4 call marker after its leading thought
    to its end (empty channels after them are noise), else None; a run that is not whole calls raises. The notation
    types its own values."""
    read = _gemma4_thoughts(content, len(content), thought_open) if GEMMA4_CALL in content else None
    start = content.find(GEMMA4_CALL, read[1]) if read is not None else -1
    if start < 0:
        return None
    reasoning, pos = read
    calls, i, end = [], start, _skip_tail(content, start, len(content))
    while i < end:
        name, arguments, i = _gemma4_call_at(content, i)
        calls.append((name, arguments))
        i = _SPACE.match(content, i, end).end()
    before = content[pos:start]
    words = content[_skip_head(content, pos, start):_skip_tail(content, pos, start)].strip()
    return reasoning, words, calls, before, before


def _holds_gemma4_call(text: str) -> bool:
    """Whether ``text`` holds a whole Gemma 4 call, not a mere mention of its marker."""
    at = text.find(GEMMA4_CALL)
    while at >= 0:
        try:
            _gemma4_call_at(text, at)
            return True
        except (ValueError, RecursionError):
            at = text.find(GEMMA4_CALL, at + 1)
    return False


# --- The entry --------------------------------------------------------------------------------------------------------

_FENCE = re.compile(r"[ \t]{0,3}(`{3,}|~{3,})")


def _quoted(before: str) -> bool:
    """Whether a call marker right after ``before`` (the words, as written) stands in Markdown that quotes it: on a
    blockquote line, an indented code line, or inside a fence still open."""
    line = before[before.rfind("\n") + 1:]
    if re.fullmatch(r"[ \t]*(?:>[ \t]*)+", line) or re.fullmatch(r"(?: {4}|\t)[ \t]*", line):
        return True
    fence = ""
    for row in before.split("\n"):
        opener = _FENCE.match(row)
        if not fence:
            fence = opener.group(1) if opener else ""
        elif opener and opener.group(1)[0] == fence[0] and len(opener.group(1)) >= len(fence) \
                and not row[opener.end():].strip():
            fence = ""
    return bool(fence)


# Each grammar's reader, whether its template renders an assistant's words before its calls, and how a whole call of
# the other grammar is known.
_GRAMMARS: Tuple[Tuple[Callable[[str, Any, bool], Optional[Reply]], bool, Callable[[str], bool]], ...] = (
    (_qwen_reply, True, _holds_gemma4_call), (_gemma4_reply, False, _holds_qwen_call))


def read_tool_calls(msg: Dict[str, Any], allowed_tool_names: Optional[Set[str]] = None,
                    tool_schemas: Optional[Dict[str, Any]] = None, *, thought_open: bool = False) -> Dict[str, Any]:
    """``msg`` with the calls its text holds as ``tool_calls``, or ``msg`` itself when the admission rule (module
    docstring) admits none. ``tool_schemas`` (tool name -> its JSON parameters schema) types Qwen's XML values;
    ``thought_open`` says the prompt ended inside a Gemma 4 thought."""
    content = str(msg.get("content", "") or "")
    if not content.strip():
        return msg
    try:
        for read, words_in_content, holds_other_call in _GRAMMARS:
            reply = read(content, tool_schemas, thought_open)
            if reply is not None:
                break
        else:
            return msg
    except (ValueError, TypeError, AttributeError, RecursionError) as exc:
        log.warning("Rejected a local tool call: %s (%s)", content[:200], exc)
        return msg
    reasoning, words, calls, before, unopened = reply
    allowed = {name for name in (allowed_tool_names or ()) if name}
    refusal = next((reason for reason, refused in (
        ("the calls stand in Markdown that quotes them", bool(words) and _quoted(before)),
        ("a whole call of the other grammar before the calls", holds_other_call(unopened)),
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


def read_answer(text: str, *, thought_open: bool = False) -> Tuple[str, str]:
    """``(answer, reasoning)`` of a plain reply on the built-in lane, its reasoning read only where the grammar puts it.
    A reply that opens a Gemma 4 thought at its head, or one the prompt opened (``thought_open``) when Qwen's
    ``</think>`` does not end its reasoning first, is read as Gemma 4's (the empty channels it writes beside its words
    go too); any other is Qwen's (``llm_local._split_leading_reasoning``), whose trailing stray Gemma 4 channel closer
    goes as llama.cpp drops it. A reply with no reasoning there is returned whole."""
    opened = text.lstrip().startswith(GEMMA4_OPEN)
    if not opened:
        answer, reasoning = _split_leading_reasoning(text)
        if answer != text or not thought_open:
            if answer != text:
                return answer, reasoning
            trimmed = text[:_skip_tail(text, 0, len(text))]
            return (text, "") if trimmed == text.rstrip() else (trimmed.strip(), "")
    read = _gemma4_thoughts(text, len(text), thought_open and not opened)
    if read is None:
        return text, ""
    reasoning, pos = read
    answer = text[pos:_skip_tail(text, pos, len(text))].strip()
    return (text, "") if not reasoning and answer == text.strip() else (answer, reasoning)
