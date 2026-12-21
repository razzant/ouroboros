"""The built-in model's replies: tool calls and thoughts, read from the text its server returns, by two grammars.

The built-in server's generic Jinja handler (llama-cpp-python 0.3.38 ``llama_chat_format.py``) returns what the model
generated as the reply's content: it parses no call and separates no reasoning. ``read_qwen_reply`` reads Qwen's
``<think>`` thought and the ``<tool_call>`` blocks a reply ends with (``LLMClient._parse_tool_calls_from_content``
admits them; a plain answer's thought is ``llm_local._split_leading_reasoning``'s).

The rest of this module reads only a reply that is Gemma 4's from its first token: its
rendered prompt ended as Gemma 4's own templates end a generation prompt (``gemma4_tail``, which the built-in server's
exact count reports): then the reply, continued from the thought that tail may leave open, is this reader's alone,
and what it admits no call in is text, never read again as Qwen's. Where no exact count exists, a first Gemma 4 marker,
``<|channel>`` or ``<|tool_call>``, outside a Markdown code line decides. No model name, family or
template chooses (BIBLE P5: a wire protocol is read in code, and the prompt's bytes are that wire); every other reply is
the Qwen reader's.

Such a reply is read in its template's order: a thought, then calls; the answer comes after the tool responses (the
Gemma 4 template in ``tests/fixtures/local_reasoning/``, :232-263, :322-349). Its leading thought channels
``<|channel>thought…<channel|>`` are reasoning (a bare ``<|channel>`` right before one is dropped, as llama.cpp drops
it), and a thought never closed is all reasoning: the reply ended inside it.
The rest is calls only when it is nothing but whole calls ``<|tool_call>call:NAME{…}<tool_call|>`` of tools the
request declared (or, in the text loop's own request, any its registry may admit) and did not forbid, each read to its
end, every key one the template prints back bare as itself. Anything else is the reply's text, verbatim: words before,
between or after calls, another tool, a cut call, a quoted or indented example (a later call too), a thought or call
in a Markdown code block after a real thought.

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
from bisect import bisect
from typing import Any, Dict, List, NamedTuple, Optional, Set, Tuple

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
# - the built-in runtime installs llama-cpp-python 0.3.38 (local_model_launch.py); its generic handler parses no
#   call (llama_chat_format.py).
# Stale support: a build whose markers are CONTROL tokens prints none of them, so its calls stay text and Setup's Test
# says tool calling failed. Stale absence: a vendor that parses the calls itself returns tool_calls, and the lane then
# reads nothing here. Recheck both on a vendor upgrade and with the first recorded Gemma 4 reply from the stand.

GEMMA4_CALL, GEMMA4_CALL_END, GEMMA4_STRING = "<|tool_call>", "<tool_call|>", '<|"|>'
GEMMA4_OPEN, GEMMA4_CLOSE = "<|channel>", "<channel|>"
GEMMA4_THOUGHT = GEMMA4_OPEN + "thought\n"  # how the template opens a thought (:236) and may end a prompt (:386-388)
# How Gemma 4's own templates end a generation prompt (both copies in tests/fixtures/local_reasoning/, the unsloth one
# :380-388, llama.cpp's copy of Google's :340-347), as exact bytes: the model's turn opened, with reasoning on, or with
# the empty thought it writes with reasoning off; after a tool response, that response's end, or the turn the call's
# words closed, each with the thought the unsloth copy leaves open there with reasoning on.
GEMMA4_TAILS = ("<|turn>model\n", "<|turn>model\n<|channel>thought\n<channel|>", "<tool_response|>",
                "<tool_response|>" + GEMMA4_THOUGHT, "<turn|>\n", "<turn|>\n" + GEMMA4_THOUGHT)
GEMMA4_CALL_ID = "call_gemma4_"  # the ids this reader gives its calls (``is_gemma4_call_id``)
_OWN_CALL_ID = re.compile(re.escape(GEMMA4_CALL_ID) + r"[0-9]+")
_LABEL = GEMMA4_OPEN + "thought"
# Bare openers right before a thought label, which llama.cpp's grammar drops there (gemma4.cpp:344-345; its vector
# test-chat.cpp:3378 is a reply that starts so).
_BARE_OPENERS = re.compile("(?:" + re.escape(GEMMA4_OPEN) + "(?!thought))*")
_SPACE = re.compile(r"[ \t\r\n]*")
_NAME = re.compile(r"[^{\s<]+")
_BARE_KEY = re.compile(r"[^:}]+")
_NUMBER = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?")
# What a key cannot hold for the template, which prints every key bare (``format_argument(…, escape_keys=False)``,
# :248), to print it as one key that reads back as itself: the notation's own structure and its string delimiter.
_STRUCTURE = (":", ",", "{", "}", "[", "]", GEMMA4_STRING)


def gemma4_tail(prompt: str) -> str:
    """Which of ``GEMMA4_TAILS`` a rendered prompt ends with, else ``""`` (another template's prompt). The built-in
    server's count reports it (``local_model_server.measure_chat_input``); a tail ending in ``GEMMA4_THOUGHT`` leaves
    the reply inside that thought."""
    return next((tail for tail in GEMMA4_TAILS if prompt.endswith(tail)), "")


def is_gemma4_call_id(value: Any) -> bool:
    """Whether ``value`` is an id this reader issues, ``GEMMA4_CALL_ID`` and the call's index as the whole string; the
    built-in server renders the arguments of those calls as objects (``local_model_server.object_tool_arguments``)."""
    return isinstance(value, str) and _OWN_CALL_ID.fullmatch(value) is not None


def _joined(*parts: str) -> str:
    return "\n\n".join(part.strip() for part in parts if part.strip())


# The one line model of the call readers, the chat's own (Marked turns ``\r\n`` and a lone ``\r`` into ``\n`` before it
# lexes: web/modules/chat_markdown.js ``protectLatexDelimiters``): these end a line and nothing else does.
LINE_END = re.compile(r"\r\n?|\n")


def code_indent(line: str) -> bool:
    """Whether ``line`` starts indented as Markdown code: a tab or four spaces in its leading run of spaces and tabs.
    Only U+0020 and the tab indent; any other blank character (U+00A0) is the line's text, as in Marked."""
    lead = line[:len(line) - len(line.lstrip(" \t"))]
    return "\t" in lead or lead.count(" ") >= 4


def _code_line(text: str, at: int, start: int) -> bool:
    """Whether the marker at ``at`` stands as a Markdown code line (``code_indent``), its line starting after the last
    line end (``LINE_END``) in ``text[start:at]``, the blank gap before it, or at ``start`` where the gap holds none
    (the visible text's start, after a thought)."""
    gap = text[start:at]
    return code_indent(gap[max(gap.rfind("\n"), gap.rfind("\r")) + 1:])


# What a Qwen reply is scanned for: a fence line, OPEN (lower case only: ``<TOOL_CALL>`` is text) and the think and
# reasoning tags (any case).
_OPEN = r"<tool_call>\s*(?=\{|<function=)"
_LINE = r"(?<![^\r\n]) {0,3}"  # a line's start (``LINE_END``) and what may stand before a fence's marker
_FENCE_MARK = re.compile(_LINE + r"(?P<mark>`{3,}|~{3,})")
_TAG = re.compile(_OPEN + r"|</?(?i:think|reasoning)>")
_TOKEN = re.compile(_FENCE_MARK.pattern + r"(?P<rest>[^\r\n]*)|" + _TAG.pattern)
_CALL = re.compile(_OPEN)
# The XML block's grammar (``_xml_block``): its name and parameter keys as ``llm._parse_tool_call_block`` reads them.
_XML_NAME = re.compile(r"<function=[^>\s]+>")
_XML_PART = re.compile(r"\s*(?:<parameter=[^>\s]+>|(</function>)\s*</tool_call>)")
_XML_VALUE_TOKEN = re.compile(r"(?P<close></parameter>)|" + _OPEN)
_XML_EDGE = re.compile(r"</tool_call>|" + _OPEN)  # a broken block cannot borrow a later call's close
_THOUGHT_END = re.compile("</think>", re.IGNORECASE)
_JSON_PUNCT = re.compile(r'["\\<{}\[\]\x00-\x1f]')
_WS = re.compile(r"\s*")
_TICKS = re.compile("``*")  # One or more, with a literal prefix so search can skip straight to the first backtick.


class _Frame(NamedTuple):
    body_end: Optional[int]  # None for a broken block, including one with an outer close
    end: int  # after the outer close, or where the scan can resume
    closed: bool
    overlaps: Optional[int] = None  # a competing OPEN before this XML value had its own end
    has_xml_parameters: bool = False  # a whole XML frame that read at least one parameter to its own end


class _Item(NamedTuple):
    kind: str  # ``call`` (a whole Envelope), ``broken`` (an OPEN without one) or a think/reasoning tag, lower case
    start: int
    end: int
    frame: Optional[_Frame] = None


def _json_end(s: str, i: int, *, in_xml_value: bool = False) -> Tuple[Optional[int], int, bool]:
    """End of the balanced JSON value, resume offset, and whether an XML value would borrow its string's syntax.
    A raw control in a string, a ``<`` outside one or a wrong closer breaks the read. When probing a possible JSON
    call in an XML value, stop as soon as an XML boundary appears in a string: the XML reader must not spend it.
    A standalone JSON call reads those strings as data, as before. One stack, no recursion."""
    stack, quoted = [], False
    while m := _JSON_PUNCT.search(s, i):
        c, i = m[0], m.end()
        if quoted:
            if c < " ":
                return None, i, False
            if in_xml_value and c == "<" and (xml := _XML_VALUE_TOKEN.match(s, m.start())):
                if xml["close"] or s[xml.end()] != "{":
                    return None, m.start(), True
            quoted = c != '"'
            # Even a malformed JSON escape cannot hide a literal XML delimiter from the XML decoder.
            if c == "\\" and i < len(s) and s[i] >= " " and (not in_xml_value or s[i] != "<"):
                i += 1
        elif c == '"':
            quoted = True
        elif c == "<":
            return None, m.start(), False
        elif c in "{[":
            stack.append("}" if c == "{" else "]")
        elif c in "}]":
            if not stack or c != stack.pop():
                return None, i, False
            if not stack:
                return i, i, False
    return None, len(s), False


def _tick_runs(s: str, start: int, end: int) -> Dict[int, List[int]]:
    """The backtick runs of one line, ``s[start:end]``: length -> where each starts."""
    runs: Dict[int, List[int]] = {}
    for run in _TICKS.finditer(s, start, end):
        runs.setdefault(len(run[0]), []).append(run.start())
    return runs


def _code_from(s: str, at: int, before: int, runs: Dict[int, List[int]]) -> Optional[Tuple[int, int]]:
    """The first inline code that opens in ``s[at:before]`` of the line of ``runs`` (``_tick_runs``): a run of backticks
    and the next one of the same length; a run without such a partner is literal text."""
    while run := _TICKS.search(s, at, before):
        same = runs[len(run[0])]
        partner = bisect(same, run.start())
        if partner < len(same):
            return run.start(), same[partner] + len(run[0])
        at = run.end()
    return None


def inline_code(text: str, start: int, end: int) -> List[Tuple[int, int]]:
    """``(start, end)`` of the inline code of one line, ``text[start:end]``, in order (``_code_from``)."""
    spans, runs = [], _tick_runs(text, start, end)
    while span := _code_from(text, start, end, runs):
        spans.append(span)
        start = span[1]
    return spans


def _broken_xml(s: str, at: int, before: int, *, overlaps: Optional[int] = None) -> _Frame:
    """A bare close can mark a broken envelope for the scanner; it never clears an unfinished value's claim.
    Without one, leave the fragment visible from ``at``: a real thought end can stand there before the next call."""
    edge = _XML_EDGE.search(s, at, before)
    if edge and edge[0] == "</tool_call>":
        return _Frame(None, edge.end(), True, overlaps)
    return _Frame(None, at, False, overlaps)


def _xml_value_edge(s: str, at: int) -> Tuple[Optional[int], Optional[int]]:
    """The value's own end, or an OPEN still claimed by an unfinished value. A JSON example can belong to a whole
    XML value, but its strings cannot provide the XML boundary. The probe advances to the first unquoted ``<`` or
    the end of the JSON value without revisiting its contents."""
    competing = None
    while edge := _XML_VALUE_TOKEN.search(s, at):
        if edge["close"]:
            return edge.end(), None
        competing = edge.start()
        if s[edge.end()] != "{":
            return None, competing
        _, at, overlaps = _json_end(s, edge.end(), in_xml_value=True)
        if overlaps:
            return None, competing
    return None, competing


def _xml_block(s: str, i: int) -> _Frame:
    """Read the XML block whose ``<function=`` stands at ``s[i]`` by ``llm._parse_tool_call_block``'s grammar:
    ``<function=NAME>``, then ``<parameter=KEY>VALUE</parameter>`` with only whitespace around each,
    ``</function>``, whitespace, ``</tool_call>``. A value runs to its first ``</parameter>``, with bare
    ``</tool_call>``, JSON examples and thought tags as data. A competing OPEN cuts it short (``_xml_value_edge``);
    recovery leaves the thought reader a chance to separate it, without borrowing the next block's closing tags."""
    name = _XML_NAME.match(s, i)
    at = name.end() if name else i
    while name and (part := _XML_PART.match(s, at)):
        if part[1]:
            return _Frame(part.end(1), part.end(), True, has_xml_parameters=at > name.end())
        end, overlaps = _xml_value_edge(s, part.end())
        if end is None:
            return _broken_xml(s, part.end(), overlaps if overlaps is not None else len(s), overlaps=overlaps)
        at = end
    return _broken_xml(s, at, len(s))


def _call_frame(s: str, i: int) -> _Frame:
    """The Envelope whose OPEN ends at ``i``: XML (``_xml_block``) or a balanced JSON value (``_json_end``) followed
    by ``</tool_call>``. A closed but broken XML block is opaque to the thought scanner, not a usable call."""
    if s[i] != "{":
        return _xml_block(s, i)
    end, i, _ = _json_end(s, i)
    close = end if end is None else _WS.match(s, end).end()
    if close is None or not s.startswith("</tool_call>", close):
        return _Frame(None, i, False)
    return _Frame(end, close + len("</tool_call>"), True)


def _last_calls(s: str) -> List[_Item]:
    """The Envelopes that end the reply, with nothing but whitespace between them and behind the last."""
    run: List[_Item] = []
    i = 0
    while m := _CALL.search(s, i):
        frame = _call_frame(s, m.end())
        i = frame.end
        if frame.closed:
            run = [] if run and s[run[-1].end:m.start()].strip() else run
            run.append(_Item("call" if frame.body_end is not None else "broken", m.start(), i, frame))
    return run if run and not s[run[-1].end:].strip() else []


def _half_block(s: str, mark: re.Match, call: _Item) -> bool:
    """Whether ``call`` holds half a code block of the kind ``mark`` opened, the end of that fence. A block has two
    marker lines and two runs of marks; a file may open one behind a list's number or name the marker in a sentence,
    which upsets one of the two counts. So with a ``</think>`` between the fence and the call, the fence being one the
    thought left open, both must be odd; with none, one is enough."""
    odd = [len(re.compile(at + mark["mark"][0] + "{3,}").findall(s, call.start, call.end)) % 2 for at in (_LINE, "")]
    return all(odd) if _THOUGHT_END.search(s, mark.end(), call.start) else any(odd)


def _scan_items(s: str) -> List[_Item]:
    """The reply's tokens in order, disjoint. The Envelopes that end it (``_last_calls``) come first: no quote starts
    before them and ends in them. One exception: where a fence left open before them finds its end in the first and that
    one holds half a code block (``_half_block``), it is no call but what the fence shows, cut short, with its closing
    tags in the words. In the rest, whatever starts first owns all it covers.

    Quoted text holds no token: a fence that closes (three or more backticks, none behind them on that line, or tildes
    open it; the first line of at least as many of the same and nothing else closes it) and inline code
    (``inline_code``). A fence left open quotes nothing. A closed Envelope (``_call_frame``) owns its tags and fence
    lines even when broken. After an unclosed fragment, scanning resumes where its grammar broke. The time grows
    with the reply's length; only marker lines of ever other lengths that never close add one search to the end each."""
    last = _last_calls(s)
    stop = last[0].start if last else len(s)
    out, i, left_open = [], 0, {}
    at, eol, runs = 0, -1, {}  # the line being read: how far its inline code is read, its end, its backticks
    # Without a possible fence, every token starts with '<'. Skip the line-start assertion at every other character.
    token = _TOKEN if "```" in s or "~~~" in s else _TAG
    while m := token.search(s, i, stop):
        if token is _TOKEN and (mark := m["mark"]):
            opens = len(mark) < left_open.get(mark[0], len(s)) and not (mark[0] == "`" and "`" in m["rest"])
            closing = re.compile(_LINE + mark[0] + "{%d,}" % len(mark) + r"\s*?(?=[\r\n]|\Z)") if opens else None
            close = closing.search(s, m.end(), stop) if closing else None
            if (opens and not close and last and (end := closing.search(s, last[0].start, last[0].end))
                    and _half_block(s, m, last[0])):
                close, last, stop = end, [], len(s)  # what follows the sample is read as any text
            if opens and not close:
                left_open[mark[0]] = len(mark)  # no later fence of so many marks closes either
            i = close.end() if close else m.end("mark")
            continue
        start, i = m.span()
        if start > eol:
            at = max(s.rfind("\n", at, start) + 1, s.rfind("\r", at, start) + 1, at)
            eol = line_end.start() if (line_end := LINE_END.search(s, start, stop)) else stop
            runs = _tick_runs(s, at, eol)
        while (code := _code_from(s, at, start, runs)) and code[1] <= start:
            at = code[1]
        if code:
            i = at = code[1]
            continue
        at = start
        if not m[0].startswith("<tool_call>"):
            out.append(_Item(m[0].casefold(), start, i))
            continue
        frame = _call_frame(s, i)
        out.append(_Item("call" if frame.body_end is not None else "broken", start, frame.end, frame))
        i, at = frame.end, frame.end if frame.closed else at
    return out + last


def _tool_call_bodies(text: str, i: int) -> Tuple[Optional[List[str]], int]:
    """``(bodies, stop)`` of the adjacent Envelopes (``_call_frame``). A broken closed member invalidates the whole
    batch; an unclosed fragment ends it where scanning can resume. A later call indented as Markdown on its own
    line is text (``_code_line``)."""
    bodies: List[str] = []
    broken = False
    while True:
        gap, i = i, _WS.match(text, i).end()
        opening = _CALL.match(text, i)
        if not opening or ((bodies or broken) and LINE_END.search(text, gap, i) and _code_line(text, i, gap)):
            return (None if broken else bodies), i
        frame = _call_frame(text, opening.end())
        if not frame.closed:
            return None, frame.end
        if frame.body_end is None:
            broken = True
        else:
            bodies.append(text[opening.end():frame.body_end])
        i = frame.end


def _text_lines(s: str) -> Dict[int, int]:
    """First visible character -> end of the visible text, of each line of ``s`` that is neither blank nor indented as
    Markdown code (``code_indent``: four spaces or a tab); lines end as the chat's do (``LINE_END``)."""
    lines, start = {}, 0
    while True:
        line_end = LINE_END.search(s, start)
        line = s[start:line_end.start() if line_end else len(s)]
        if line.strip() and not code_indent(line):
            lines[start + len(line) - len(line.lstrip())] = start + len(line.rstrip())
        if line_end is None:
            return lines
        start = line_end.end()


def _tail_shares_xml_value(s: str, items: List[_Item], first: int, gaps: List[int]) -> bool:
    """Check for an unfinished XML value claiming a later OPEN, walking recognised thoughts and items backwards.
    A thought's end separates its drafts. Words separate batches, but only a whole XML frame with a parameter
    in an earlier batch can settle a claim to its opening or earlier. JSON and bare outer closes cannot do so."""
    start, prior, pair = items[first].start, -1, len(gaps) - 1
    separated = False
    for i in range(first - 1, -1, -1):
        item = items[i]
        while pair and item.start < gaps[pair - 1]:
            pair -= 2
        if item.start < gaps[pair]:
            if not pair:
                break
            continue  # this draft is inside a recognised pair, not among the words before it
        if frame := item.frame:
            if frame.closed and not separated:
                separated = bool(s[item.end:start].strip())
                start = item.start
            if separated and prior < 0 and frame.has_xml_parameters:
                prior = item.start
            if frame.overlaps is not None and frame.overlaps > prior:
                return True
    return False


def read_qwen_reply(s: str, opened: Optional[bool]) -> Optional[Tuple[List[Tuple[int, int]], List[int], List[str]]]:
    """``(thoughts, gaps, bodies)`` of a Qwen reply that ends with whole calls, else None: the spans of its reasoning,
    the bounds of its words (the thought's end or 0, then each pair taken out of them, then where the calls start) and
    the calls' bodies.

    The calls are the whole blocks that END the reply. What the text before them quotes, in inline code or in a fence
    that closes there, is text (``_scan_items``). Of the rest, the thought ends at the last ``</think>`` alone on its
    line before the calls; a reply whose first visible character is ``<think>`` (``<reasoning>`` too unless ``opened``
    is True) wrote its own thought, which may also end inside a line: at its first closing tag that ends one or has
    another tag right behind it, else at its first, and one never closed keeps all text. A think/reasoning pair that
    opens a line of the words, or stands right behind a closing tag, leaves the words for the reasoning; one never
    closed keeps all text; any other tag, and a call, inside a line is the words' own. Nothing runs by halves: a broken
    call in the final batch or behind the thought, or a whole call left among the words, keeps all text. Where the
    template opened the thought (``opened`` True) and the reply never closed it, all before the final batch is that
    thought, the calls it drafted there too. A batch claimed by an unfinished XML value stays text. The recognised
    end of each thought separates its drafts; between batches, a claim needs a whole XML frame with a parameter
    before the final batch (``_tail_shares_xml_value``).

    What this still misreads is pinned as the ``limit-`` rows of ``tests/test_local_tool_parsing.py::ONE_RULE``. An
    example call that ends the reply is read where its quote is not seen: in a fence left open, in a list item's fence,
    behind a quote that runs across lines. A wrong call is read where a line in an unfinished XML value looks like the
    thought's end before another XML OPEN, or a fenced sample showing a thought's end borrows closing tags before a
    call. An XML value cannot hold ``</parameter>`` or an XML OPEN. If either appears in a possible JSON call's string,
    no XML call can take it as its own boundary (``_xml_value_edge``)."""
    lines, ts = _text_lines(s), _scan_items(s)
    own = bool(ts) and ts[0].start in lines and not s[:ts[0].start].strip() and (
        ts[0].kind == "<think>" or (ts[0].kind == "<reasoning>" and opened is not True))
    wanted = ts[0].kind.replace("<", "</") if own else "</think>"
    closing = {k for k, t in enumerate(ts) if t.kind == wanted and lines.get(t.start) == t.end}  # alone on their line
    if own and (tags := [k for k, t in enumerate(ts) if t.kind == wanted]):
        ends, starts = set(lines.values()), {t.start for t in ts}
        closing.add(next((k for k in tags if ts[k].end in ends or _WS.match(s, ts[k].end).end() in starts), tags[0]))
    i, after, fresh, pair, left, thoughts, gaps = min(closing, default=0), 0, _WS.match(s).end(), None, False, [], [0]
    while i < len(ts):
        tok, i = ts[i], i + 1
        if pair:  # inside a later pair: only its closing tag counts
            if tok.kind == pair.kind.replace("<", "</"):
                thoughts.append((pair.end, tok.start))
                gaps += [pair.start, tok.end]
                after, fresh, pair = tok.end, _WS.match(s, tok.end).end(), None
        elif i - 1 in closing:
            after, fresh, left = tok.end, _WS.match(s, tok.end).end(), False
            thoughts, gaps = [(ts[0].end if own else 0, tok.start)], [tok.end]
        elif tok.start not in lines and (tok.start != fresh or _code_line(s, tok.start, after)):
            continue  # inside a line, or indented as code: the words' own
        elif tok.kind in ("<think>", "<reasoning>"):
            pair = tok
        elif tok.kind in ("call", "broken"):
            drafts = opened is True and not gaps[0]  # still inside the template's own thought
            bodies, stop = _tool_call_bodies(s, tok.start)
            if stop == len(s):
                if bodies is None or (left and not drafts) or _tail_shares_xml_value(s, ts, i - 1, gaps):
                    return None
                return thoughts, gaps + [tok.start], bodies
            run = i - 1
            while i < len(ts) and ts[i].start < stop:
                i += 1
            if not drafts and any(t.kind == "broken" for t in ts[run:i]):
                return None
            left = True
    return None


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


def _whole_calls(text: str, i: int, end: int, declared: Optional[Set[str]]) -> List[Tuple[str, Dict[str, Any]]]:
    """The calls ``text[i:end]`` is made of: whole, of tools in ``declared`` (any where it is None), with only
    whitespace between them, a call that starts a new line (``LINE_END``) not indented there as Markdown code
    (``_code_line``); raises on anything else. llama.cpp's Gemma 4 vectors end a batch with
    its last ``<tool_call|>`` (test-chat.cpp 3156-3353)."""
    calls: List[Tuple[str, Dict[str, Any]]] = []
    while i < end:
        name, arguments, after = _gemma4_call_at(text, i)
        if declared is not None and name not in declared:
            raise ValueError(f"a call of {name!r}, which this request did not declare")
        calls.append((name, arguments))
        i = _SPACE.match(text, after, end).end()
        if i < end and LINE_END.search(text, after, i) and _code_line(text, i, after):
            raise ValueError(f"a call at {i} indented as Markdown code")
    return calls


def named_tool_choice(tool_choice: Any) -> Optional[str]:
    """The one function a ``tool_choice`` object names (``{"type": "function", "function": {"name": NAME}}``), else
    None: the only tool such a request lets either reader read a call of."""
    function = tool_choice.get("function") if isinstance(tool_choice, dict) else None
    name = function.get("name") if isinstance(function, dict) else None
    return (name.strip() or None) if isinstance(name, str) else None


def read_gemma4_reply(msg: Dict[str, Any], tools: Any, *, tail: Optional[str] = None,
                      tool_choice: Any = None, allow_undeclared: bool = False) -> Optional[Dict[str, Any]]:
    """``msg`` read as a Gemma 4 reply (module docstring), or None when it is not one: it carries calls already, its
    content is not text, its prompt's exact count says another template's prompt (``tail``: ``gemma4_tail``, None where
    no exact count exists), or, with no exact count, its text does not start with a Gemma 4 marker outside a Markdown
    code line. Behind a Gemma 4 tail the reply is this reader's alone: what it admits no call in is text, as written.
    ``tools`` are the request's declared tools (with none declared no call is read); ``tool_choice`` ``none`` forbids
    every call and one naming a function (``named_tool_choice``) every other; ``allow_undeclared`` (the text loop's own request, whose registry admits or
    refuses each name: ``llm_local._chat_local``) lets a request that declares tools read a call of any other."""
    content = msg.get("content")
    if msg.get("tool_calls") or not isinstance(content, str) or (tail is not None and tail not in GEMMA4_TAILS):
        return None
    opened = GEMMA4_THOUGHT if tail and tail.endswith(GEMMA4_THOUGHT) else ""
    reply = opened + content
    pos = _SPACE.match(reply).end()
    if not reply.startswith((GEMMA4_OPEN, GEMMA4_CALL), pos) or _code_line(reply, pos, 0):
        return None if tail is None else dict(msg)  # behind a Gemma 4 tail the reply is this reader's: text, as written
    thoughts: List[str] = []
    start = 0  # where the visible text starts: after the last leading thought
    while not _code_line(reply, pos, start):  # a thought in a Markdown code block is an example: the text's
        label = _BARE_OPENERS.match(reply, pos).end()  # bare openers right before a thought are dropped
        if not reply.startswith(_LABEL, label):
            break
        close = reply.find(GEMMA4_CLOSE, label)
        thoughts.append(reply[label + len(_LABEL):close if close >= 0 else len(reply)])
        if close < 0:  # the reply ended inside its thought: all of it is reasoning
            reasoning = _joined(*thoughts)
            return {**msg, "content": "", **({"reasoning_content": reasoning} if reasoning else {})}
        start = close + len(GEMMA4_CLOSE)
        pos = _SPACE.match(reply, start).end()
    reasoning, end = _joined(*thoughts), len(reply.rstrip(" \t\r\n"))
    calls: List[Tuple[str, Dict[str, Any]]] = []
    if reply.startswith(GEMMA4_CALL, pos) and tool_choice != "none" and not _code_line(reply, pos, start):
        functions = [tool.get("function") for tool in tools or () if isinstance(tool, dict)]
        declared = {str(function.get("name") or "").strip() for function in functions if isinstance(function, dict)}
        named, declared = named_tool_choice(tool_choice), declared - {""}
        try:
            calls = _whole_calls(reply, pos, end, {named} if named and declared else None
                                 if allow_undeclared and declared else declared)
        except (ValueError, RecursionError) as exc:
            log.warning("A local Gemma 4 reply stays text: %s (%s)", reply[pos:pos + 200], exc)
    if not calls:  # the reply's own text after its thought, as written (``start`` is past ``opened``)
        return {**msg, "content": reply[start:], **({"reasoning_content": reasoning} if reasoning else {})}
    log.info("Parsed %d local Gemma 4 tool call(s) from text output", len(calls))
    # The calls are the reply; its thought is the model's, kept for progress in the portable ``reasoning`` that the
    # outbound scrubber drops (as a Qwen call's).
    return {**msg, "content": None, **({"reasoning": reasoning} if reasoning else {}),
            "tool_calls": [{"id": f"{GEMMA4_CALL_ID}{index}", "type": "function",
                            "function": {"name": name, "arguments": json.dumps(arguments)}}
                           for index, (name, arguments) in enumerate(calls)]}
