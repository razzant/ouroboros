"""The local llama.cpp lane and its context limit.

Our local lane carries no images, has a small window, and costs nothing. It never cuts a
request to fit: an exact shortfall measured on the serving instance, or the server's own
refusal, is the typed size refusal (``LocalContextTooLargeError``) the common refusal path
recovers from, so BIBLE's principle bodies and every other section reach the model whole or
not at all.
"""


from __future__ import annotations

import logging
import re
from collections import OrderedDict, deque
from itertools import chain
from contextlib import nullcontext
from threading import Lock
from typing import Any, Dict, Iterator, List, Optional, Tuple

from ouroboros._usage_response import _bounded_response_metadata_label, preserve_round_finish, sdk_choice_has_finish_reason
from ouroboros.deadline_utils import physical_dispatch_timeout
from ouroboros.model_concurrency import limit_physical_send, measurement_slot

from ouroboros.context_budget import LocalContextTooLargeError  # the typed overflow lives with the overflow vocabulary
from ouroboros.llm_messages import (
    ALTERNATING_TURNS_KEY, DISPLAY_KEY, alternating_turns, normalize_replayed_tool_call_arguments,
    project_local_system_prefix, strip_empty_sdk_fields,
)
from ouroboros.local_role_order import (
    COUNT, alternating_route, exchange_refused, fact_key, note_accepted, note_render, ordinary_accepted,
    remember_alternating, template_caution, tool_rows,
)
from ouroboros.llm_stream import LATER_OUTPUT_LIMIT_USAGE_KEY
from ouroboros.local_model_server import TEMPLATE_REFUSED
from ouroboros.local_reply_grammar import LINE_END, code_indent, named_tool_choice, read_gemma4_reply
from ouroboros.llm_attempt import (
    _attempt_request,
    _candidate_before_dispatch,
    _exact_local_measurement,
    _execute_candidate,
    _finalized_physical_candidate,
    is_size_refusal,
)
from ouroboros.usage_accounting import UsageAccountingError
from ouroboros.transport_custody import outcome_unknown_on_chain

# The moved warnings keep the logger identity they were emitted under.
log = logging.getLogger("ouroboros.llm")


def local_context_limits(max_tokens: int, evidence: Optional[Dict[str, Any]] = None) -> Tuple[int, int]:
    """Confirmed serving window (0 if unknown) and output cap for caller preflight.

    ``evidence`` lets a caller supply facts already bound to the endpoint it sends to;
    omitted, the manager's own serving evidence is read."""
    ctx_len = 0
    local_max = min(max_tokens, 2048)
    try:
        if evidence is None:
            from ouroboros.local_model import get_manager
            evidence = get_manager().serving_context_evidence() or {}
        if evidence.get("confirmed") is True:
            ctx_len = max(0, int(evidence.get("context_window") or 0))
        if ctx_len > 0:
            local_max = min(max_tokens, max(256, ctx_len // 4))
    except Exception:
        pass
    return ctx_len, local_max


# The model roles whose calls are Main's own work (``model_slots``: Main's slot; ``route_choice.LEAD_ROLE``: this work's
# model); a fallback row of that work arrives under it (``work_role``, ``model_slots.send_processing_options``). Main
# on the built-in model reasons; every other call keeps its template's default.
MAIN_WORK_ROLES = frozenset({"main", "lead"})


def carry_template_effort(payload: Dict[str, Any], effort: Optional[str], *, keeps_reasoning: bool = False) -> None:
    """Add a local chat template's reasoning switch beside any effort field. ``none`` sends ``enable_thinking: false``:
    Qwen-family templates reason unless told not to, and vLLM and SGLang hear it only in ``chat_template_kwargs``
    (llama.cpp reads both; a server refusing the field loses it once, ``request_wire_contract.NESTED_TEMPLATE_FIELD``).
    Any other effort keeps the template's own default.

    ``keeps_reasoning`` is Main's own work on the built-in server (``MAIN_WORK_ROLES``; ``local_model_server`` hands
    the field to its formatter): there every effort but ``none`` sends true, as llama.cpp's own server tells a template
    that reads it (b12421 ``tools/server/server-context.cpp`` 1704-1716, ``common/chat.cpp`` 1077). The GGUF's template
    may default to off, so Main would never reason: Gemma 4's (``enable_thinking | default(false)``) and the shipped
    Qwen3.5-9B preset's (unsloth, revision 3885219b: only an explicit true opens ``<think>``). Service calls (Safety,
    memory drafts, naming, translation) keep the template's default."""
    off = str(effort or "").strip().lower() == "none"
    if off or keeps_reasoning:
        payload.setdefault("extra_body", {})["chat_template_kwargs"] = {"enable_thinking": not off}


def counted_gemma4_tail(target: Dict[str, Any], payload: Dict[str, Any]) -> Optional[str]:
    """What the exact count of ``payload`` says its rendered prompt ended with (``local_reply_grammar.gemma4_tail``:
    one of Gemma 4's tails, or "" for another template's prompt), or None where no exact count of it exists (another
    server, a server process started before this field, a count that failed or measured another input)."""
    tail = _exact_local_measurement(target, payload).get("gemma4_tail")
    return tail if isinstance(tail, str) else None


def counted_think_opened(target: Dict[str, Any], payload: Dict[str, Any]) -> Optional[bool]:
    """Whether the exact count of ``payload`` says its rendered prompt ended with ``<think>`` opened, so the reply starts
    inside that thought (``local_model_server.measure_chat_input``), or None where no exact count of it says so (as for
    ``counted_gemma4_tail``)."""
    opened = _exact_local_measurement(target, payload).get("think_opened")
    return opened if isinstance(opened, bool) else None


def _endpoint_port(base_url: Optional[str]) -> Optional[int]:
    """The port an OpenAI-compatible base URL names, or None when it spells none."""
    try:
        from urllib.parse import urlparse
        return urlparse(str(base_url or "")).port
    except Exception:
        return None


#: Per served file and serving process: whether adding a request's tools left the built-in model's rendered prompt
#: as it was (``_rendered_without_tools``); ``None`` unknown, or claimed by the first send still counting.
_RENDERS: "OrderedDict[Tuple[str, str], Optional[bool]]" = OrderedDict()
_RENDERS_LOCK = Lock()
_TOOL_KEYS = ("tools", "tool_choice", "functions", "function_call")


def _rendered_sha(evidence: Any) -> str:
    """The rendered prompt's SHA-256 an exact count of the built-in server states, else ``""``."""
    sha = ((evidence.get("tokenizer_template_provenance") or {}).get("rendered_prompt_sha256")
           if isinstance(evidence, dict) and evidence.get("input_is_exact") else None)
    return sha if isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha) else ""


def _rendered_without_tools(target: Dict[str, Any], candidate: Dict[str, Any]) -> None:
    """Whether the built-in model's chat template takes the catalogue: once per served file and process, at the first
    queued measured send of an ordinary text request that offers one (the person's turn last, ``tool_choice`` auto, no
    earlier tool call or result: a template may print the tools only after some roles), the request is counted again
    without its tool keys (all of ``_TOOL_KEYS``, never ``tools=[]``). Two exact counts of one instance with one
    rendered prompt (``rendered_prompt_sha256``) mean adding the tools left that request's prompt as it was
    (``local_role_order.note_render``); a failed half, another instance or an opaque handler say nothing. The catalogue
    is sent either way. Each later send of that file and process that offers tools carries what the chat is told once
    (``template_caution``, the words naming the request it checked)."""
    from ouroboros.local_model import get_manager

    measured = target.get("local_input_measurement") or {}
    first, messages = _rendered_sha(measured), candidate.get("messages") or []
    key = (fact_key(target), str(measured.get("process_id") or ""))
    if not (candidate.get("tools") and first and all(key)):
        return
    with _RENDERS_LOCK:
        claimed = (key not in _RENDERS and candidate.get("tool_choice") == "auto" and bool(messages)
                   and isinstance(messages[-1], dict) and messages[-1].get("role") == "user" and not tool_rows(messages))
        if claimed:
            _RENDERS[key] = None  # a concurrent first send does not count it twice
            while len(_RENDERS) > 16:
                _RENDERS.popitem(last=False)
    if claimed:
        control = {name: value for name, value in candidate.items() if name not in _TOOL_KEYS}
        base_url = target.get("local_dispatch_base_url")
        port = _endpoint_port(base_url) if base_url else None
        measure_input = getattr(get_manager(), "measure_prepared_input", None)
        try:
            evidence = (measure_input(control, **({"expected_port": port} if port is not None else {}))
                        if callable(measure_input) and (port is not None or not base_url) else None)
        except Exception:
            evidence = None
        second = _rendered_sha(evidence)
        same = (second == first and evidence.get("input_tokens") == measured.get("input_tokens")
                if second and str(evidence.get("process_id") or "") == key[1] else None)
        with _RENDERS_LOCK:
            _RENDERS[key] = same
        note_render(target, same)
    if _RENDERS.get(key):
        target["template_caution"] = template_caution(COUNT, target)


def _split_leading_reasoning(text: str) -> Tuple[str, str]:
    """``(answer, reasoning)`` of a reply whose reasoning comes first; a reply without one is returned whole.

    Two shapes reach this lane: ``<think>…</think>`` the model writes itself (Qwen3), and reasoning that is only
    closed, because the chat template already opened ``<think>`` in the prompt (Qwen3.5 and later). Reasoning ends at
    the first ``</think>`` outside code: anywhere after the reply's own opening tag (small models write
    ``<think>brief</think>Answer``), on a line of its own when the template opened it, and then only if no opening tag
    outside code comes first. A reply with no closing tag outside code is returned whole. One pass: code spans are
    read once and met with the tags in order.

    Known limits (review 8): in the template-opened shape, reasoning that names ``<think>`` in plain prose, or a closing
    tag on a line with other text (``done.</think>``), leaves the whole reply as the answer; reasoning with an unclosed
    fence pairs it with a fence of the answer, hiding the closing line; an answer without reasoning whose indented code
    block holds a lone ``</think>`` line loses its beginning."""
    stripped = text.lstrip()
    opened = stripped[:7].lower() == "<think>"
    if not opened and stripped.startswith("<tool_call>"):
        return text, ""  # a reply that opens with a call has no reasoning before it; its arguments are not reasoning
    if "</think>" not in stripped.lower():
        return text, ""  # nothing closes reasoning: the reply is the answer (and its code is never scanned)
    spans, span = _code_spans(stripped), 0
    breaks, line, bounds = [m.start() for m in re.finditer("\n", stripped)], 0, None
    for tag in re.finditer(r"</?think>", stripped, re.IGNORECASE):
        while span < len(spans) and spans[span][1] <= tag.start():
            span += 1
        if (opened and tag.start() == 0) or (span < len(spans) and spans[span][0] <= tag.start()):
            continue  # the reply's own opening tag, or a tag quoted in code
        closing = tag.group(0)[1] == "/"
        if opened:
            if closing:
                return stripped[tag.end():].strip(), stripped[7:tag.start()].strip()
            continue
        if not closing:
            return text, ""
        while line < len(breaks) and breaks[line] < tag.start():
            line, bounds = line + 1, None
        if bounds is None:  # this line's first and last visible characters, read once per line
            first = breaks[line - 1] + 1 if line else 0
            last = breaks[line] if line < len(breaks) else len(stripped)
            visible = re.search(r"\S", stripped[first:last])
            bounds = (first, last, first + visible.start(), first + len(stripped[first:last].rstrip()))
        if bounds[2] == tag.start() and bounds[3] == tag.end():
            return stripped[bounds[1]:].strip(), stripped[:bounds[0]].strip()
    return text, ""


def stamp_display(msg: Dict[str, Any]) -> Dict[str, Any]:
    """Stamp a tool-call reply's display projection (``DISPLAY_KEY``): its leading reasoning apart from its visible
    text.

    History keeps the bytes the server sent (llama.cpp #24890); progress and salvage read the projection and parse no
    grammar. A reply with its own reasoning field is the server's and is left as it came."""
    content = msg.get("content")
    if (msg.get("tool_calls") and isinstance(content, str)
            and not any(msg.get(key) for key in ("reasoning_content", "reasoning", "reasoning_details"))):
        visible, reasoning = _split_leading_reasoning(content)
        if visible != content:
            msg[DISPLAY_KEY] = {"text": visible, "reasoning": reasoning}
    return msg


def split_message_reasoning(message: Dict[str, Any]) -> None:
    """Separate leading reasoning on compatible/native text replies using the local reader."""
    if message.get("tool_calls"):
        stamp_display(message)
        return
    if (not isinstance(message.get("content"), str)
            or any(message.get(key) for key in ("reasoning_content", "reasoning", "reasoning_details"))):
        return
    answer, reasoning = _split_leading_reasoning(message["content"])
    if answer != message["content"]:
        message["content"] = answer
        if reasoning:
            message["reasoning"] = reasoning


_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})")  # a fence's marker: up to three spaces before it, never a tab (CommonMark)
_BACKTICKS = re.compile(r"`+")
_THINK_TAG = re.compile(r"<(/?)think>", re.IGNORECASE)


def _inline_code(text: str, start: int, end: int, ranges: List[Tuple[int, int]]) -> None:
    """Add to ``ranges`` the inline code of the paragraph ``text[start:end]``: each run of backticks to the next run of
    the same length, across its lines, as the chat shows it (``web/modules/chat_markdown.js`` ``INLINE_CODE``); a run
    with no such partner is literal text. Linear, as ``_code_spans`` pairs a line's."""
    runs = list(_BACKTICKS.finditer(text, start, end))
    later: Dict[int, deque] = {}
    for index, run in enumerate(runs):
        later.setdefault(run.end() - run.start(), deque()).append(index)
    index = 0
    while index < len(runs):
        partners = later[runs[index].end() - runs[index].start()]
        while partners and partners[0] <= index:
            partners.popleft()
        if partners:
            close = partners.popleft()
            ranges.append((runs[index].start(), runs[close].end()))
            index = close + 1
        else:
            index += 1


def code_ranges(text: str) -> List[Tuple[int, int]]:
    """``(start, end)`` of the Markdown code in a reply, in order and in linear time: the one model the call reader's
    scans share (where the thought ends, which think tags are the model's, where a call opens a line).

    A fenced block runs from its marker line, three or more backticks (no backtick after them on that line) or tildes
    behind at most three spaces, to a closing line of at least as many of the same behind at most three spaces, or to
    the end of ``text`` where none closes it. Outside fences, a line indented four spaces or by a tab is a code line
    (``local_reply_grammar.code_indent``). The other lines up to a blank one form a paragraph, whose inline code runs
    between matching backtick runs, across its lines (``_inline_code``). Lines end as the chat's do
    (``local_reply_grammar.LINE_END``). ``_code_spans`` stays the plain answer's."""
    ranges: List[Tuple[int, int]] = []
    fence, fence_start, offset, paragraph = "", 0, 0, -1
    for line_end in chain(LINE_END.finditer(text), (None,)):
        end = line_end.start() if line_end else len(text)
        line = text[offset:end]
        marker = _FENCE.match(line)
        if fence:
            if marker and marker.group(1)[0] == fence[0] and len(marker.group(1)) >= len(fence) \
                    and not line[marker.end():].strip():
                ranges.append((fence_start, end))
                fence = ""
        else:
            opens = marker is not None and not (marker.group(1)[0] == "`" and "`" in line[marker.end():])
            code_line = bool(line.strip()) and code_indent(line)
            if opens or code_line or not line.strip():
                if paragraph >= 0:
                    _inline_code(text, paragraph, offset, ranges)
                    paragraph = -1
                if opens:
                    fence, fence_start = marker.group(1), offset
                elif code_line:
                    ranges.append((offset, end))
            elif paragraph < 0:
                paragraph = offset
        offset = line_end.end() if line_end else end
    if paragraph >= 0:
        _inline_code(text, paragraph, len(text), ranges)
    if fence:
        ranges.append((fence_start, len(text)))
    return ranges


def outside_code(text: str, pattern: "re.Pattern[str]") -> Iterator[Tuple["re.Match[str]", int, int]]:
    """``(match, first, last)`` for the matches of ``pattern`` in ``text`` that start outside its Markdown code
    (``code_ranges``), in order: ``first`` and ``last`` bound the visible characters of the line the match starts on
    (``local_reply_grammar.LINE_END`` ends a line), found once per line, so one pass serves any number of matches on a
    line."""
    ranges: Optional[List[Tuple[int, int]]] = None
    at, line_start, line_end, following, first, last = 0, 0, -1, 0, 0, 0
    for match in pattern.finditer(text):
        if ranges is None:
            ranges = code_ranges(text)
        while at < len(ranges) and ranges[at][1] <= match.start():
            at += 1
        if at < len(ranges) and ranges[at][0] <= match.start():
            continue
        if line_end < match.start():
            while line_end < match.start():
                line_start, ending = following, LINE_END.search(text, following)
                line_end, following = (ending.start(), ending.end()) if ending else (len(text), len(text))
            line = text[line_start:line_end]
            first, last = line_start + len(line) - len(line.lstrip()), line_start + len(line.rstrip())
        yield match, first, last


def leading_thought(text: str) -> Optional[Tuple[str, int]]:
    """``(reasoning, start)`` of a reply whose thought comes first and is closed, the visible reply being
    ``text[start:]`` as written, or None where no thought closes; for the reader of a reply's calls.

    The two shapes of ``_split_leading_reasoning``, found on the raw text with every tag in Markdown code stepped over
    (``code_ranges``). A reply whose first visible character opens ``<think>`` outside code wrote its own thought: the
    first ``</think>`` closes it. Any other thought is one the template opened: a ``</think>`` alone on its line closes
    it, and only if no opening tag comes first. So a closing tag in a fence the thought never closed, in inline code or
    on a code-indented line closes nothing, an opening tag indented as code opens nothing, and a thought may start
    with any words, ``<tool_call>`` among them."""
    lead, own = len(text) - len(text.lstrip()), None
    for tag, first, last in outside_code(text, _THINK_TAG):
        if own is not None:
            if tag.group(1):
                return text[own.end():tag.start()].strip(), tag.end()
        elif not tag.group(1):
            if tag.start() != lead:
                return None
            own = tag
        elif first == tag.start() and last == tag.end():
            return text[:first].strip(), tag.end()
    return None


def _code_spans(text: str) -> List[Tuple[int, int]]:
    """``(start, end)`` of closed fenced blocks and one-line inline code spans, in order and in linear time.

    An inline span opens at a backtick run and closes at the next run of the same length on its line; a run without
    such a partner is literal text."""
    spans: List[Tuple[int, int]] = []
    fence, fence_start, offset = "", 0, 0
    for line in text.splitlines(keepends=True):
        opener = re.match(r"[ \t]{0,3}(`{3,}|~{3,})", line)
        if fence:
            if opener and opener.group(1)[0] == fence[0] and len(opener.group(1)) >= len(fence) \
                    and not line[opener.end():].strip():
                spans.append((fence_start, offset + len(line)))
                fence = ""
        elif opener:
            fence, fence_start = opener.group(1), offset
        else:
            runs = list(re.finditer(r"`+", line))
            later: Dict[int, deque] = {}
            for index, run in enumerate(runs):
                later.setdefault(len(run.group(0)), deque()).append(index)
            index = 0
            while index < len(runs):
                partners = later[len(runs[index].group(0))]
                while partners and partners[0] <= index:
                    partners.popleft()
                if partners:
                    close = partners.popleft()
                    spans.append((offset + runs[index].start(), offset + runs[close].end()))
                    index = close + 1
                else:
                    index += 1
        offset += len(line)
    return spans


class _LocalLaneMixin:
    """The local chat request."""

    def _build_local_candidate(
        self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]],
        max_tokens: int, tool_choice: str, timeout: Optional[float] = None,
        processing_preference: Optional[str] = None,
        base_url: Optional[str] = None, alternating: Optional[bool] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Prepare the complete local payload for sizing and actual dispatch.

        ``base_url`` names the endpoint the SDK will actually reach. When given, the
        candidate's serving facts are bound to that endpoint: a count from a manager
        listening elsewhere stays uncertain rather than describing another server.
        ``alternating``: the folded copy whose turns a strict template accepts
        (``llm_messages.alternating_turns``); None asks the route's record (``local_role_order``)."""
        messages, moved, notice = project_local_system_prefix(self._normalize_system_message_placement(messages))  # before the count
        clean_messages = normalize_replayed_tool_call_arguments(
            self._strip_openrouter_roundtrip_metadata(
                self._copy_messages_with_cache_policy(
                    messages, allow_message_cache_control=False, flatten_tool_content_blocks=True,
                )
            )
        )
        # Our llama.cpp lane is launched without a vision handler: keep base64 out
        # of the text prompt and name the lane, never the model.
        clean_messages = self._replace_image_blocks_with_placeholder(clean_messages, "local llama.cpp")
        from ouroboros.local_model import get_manager
        from ouroboros.local_model_server import LOCAL_WIRE_MODEL

        manager = get_manager()
        expected_port = _endpoint_port(base_url)
        if base_url:
            evidence = manager.serving_context_evidence(bind_endpoint=True) or {}
            if expected_port is None or evidence.get("port") != expected_port:
                evidence = {}
        else:
            evidence = manager.serving_context_evidence() or {}
        _ctx_len, local_max = local_context_limits(max_tokens, evidence)
        for index, msg in enumerate(clean_messages):
            content = msg.get("content")
            if msg.get("role") == "assistant":  # a row an older history kept with the SDK's nulls goes without them
                strip_empty_sdk_fields(msg)
                if content is None:
                    msg["content"] = ""
            if isinstance(content, list):
                texts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
                if (notice and index == notice["message"] and notice.get("part") == "own" and len(texts) > 1
                        and len(texts[0]) == notice["chars"] + 2):
                    texts[0] = texts[0][:-2]  # the notice's own part: the join below puts its blank line
                msg["content"] = "\n\n".join(texts)
        clean_tools = None
        if tools:
            clean_tools = [{k: v for k, v in t.items() if k != "cache_control"} for t in tools]
        kwargs: Dict[str, Any] = {"model": LOCAL_WIRE_MODEL, "messages": clean_messages, "max_tokens": local_max}
        if clean_tools:
            kwargs["tools"] = clean_tools
            kwargs["tool_choice"] = tool_choice
        if timeout and timeout > 0:
            kwargs["timeout"] = float(timeout)

        from ouroboros.model_slots import resolve_processing_preference
        preference = resolve_processing_preference(override=processing_preference)
        target = {"provider": "local", "resolved_model": LOCAL_WIRE_MODEL, "usage_model": LOCAL_WIRE_MODEL,
                  "processing_preference": preference, "context_window_tokens": evidence.get("context_window"),
                  "context_window_confirmed": evidence.get("confirmed") is True,
                  "window_instance_id": str(evidence.get("process_id") or "")}
        if base_url:
            target["local_dispatch_base_url"] = str(base_url)
        layout = {"local_stable_prefix": True, "moved_blocks": moved, "notice": notice} if moved else {}
        if alternating_route(target, "local") if alternating is None else alternating:
            kwargs["messages"], layout[ALTERNATING_TURNS_KEY] = alternating_turns(clean_messages)
        if layout:
            target["wire_layout"] = layout
        return target, kwargs

    def _finalize_local_candidate(self, target: Dict[str, Any], payload: Dict[str, Any],
                                  *, measure: bool = True) -> Dict[str, Any]:
        """Measure on the serving instance, then bind the output allowance before send.

        This explicit stage may perform bounded, non-generating loopback I/O. The payload
        builder and shared context arithmetic remain pure. An instance that cannot count
        the candidate leaves the estimate in force; an exact shortfall is the typed refusal
        with this candidate's own facts (``llm_attempt.bound_reply_allowance``).

        A caller decides ``measure`` from ``model_concurrency.measurement_slot``, which admits this count
        before its connection opens: ``False`` is the once-only form's busy slot, where the count is advice
        and the provider-clean candidate keeps its estimate with no connection at all.
        """
        from ouroboros.local_model import get_manager

        # Bind the provider-clean physical payload before measuring. Host-only
        # metadata must not affect the measured input or candidate hash.
        candidate = _finalized_physical_candidate(target, payload, "chat.completions")
        if not measure:
            return candidate
        measure_input = getattr(get_manager(), "measure_prepared_input", None)
        endpoint_port = _endpoint_port(target.get("local_dispatch_base_url")) if target.get("local_dispatch_base_url") else None
        if target.get("local_dispatch_base_url") and endpoint_port is None:
            return candidate
        # The count must keep the actual SDK port.
        evidence = (measure_input(candidate, expected_port=endpoint_port)
                    if callable(measure_input) and endpoint_port is not None
                    else measure_input(candidate) if callable(measure_input) else None)
        if isinstance(evidence, dict) and evidence.get("process_id"):  # the process that really answered this count
            target["local_count_process_id"] = str(evidence["process_id"])
        if not (isinstance(evidence, dict) and evidence.get("supported")):
            target["local_input_unmeasured"] = str(evidence.get("reason") or "") if isinstance(evidence, dict) else ""
            return candidate
        target["local_input_measurement"] = evidence
        pid = str(evidence.get("process_id") or "")
        if (target.get("local_dispatch_base_url") and target.get("context_window_confirmed")
                and pid and pid == target.get("window_instance_id")):
            target["dispatch_account"] = f"local-instance:{pid}"
        # Rebuild from the original prepared source so the exact measured
        # input and output cap are sealed together.
        return _finalized_physical_candidate(target, payload, "chat.completions")

    def _prepared_local_candidate(self, messages, tools, max_tokens, tool_choice, processing_preference, reasoning_effort,
                                  *, queued=False, base_url=None, held=False, alternating=None, model_role=""):
        """The measured, sealed request shared by the built-in sender and its budget lookahead.

        ``queued`` is the sender's own preparation: its count is a request to the built-in server that waits on
        the inference lock like a generation, so it takes the server's slot first and opens no connection before it
        (``model_concurrency.measurement_slot``). The lookahead tries that slot once instead: while a generation
        holds it no connection opens and the candidate keeps its estimate, so a price that is advice never stands
        in line behind the work it prices. ``held``: the caller already holds that slot for this count
        (``context_measurement._instance_count``), which is never tried again. ``alternating``: None is a sender's
        choice of copy (the route's record, then the copy the formatter takes: ``local_role_order``); a count that is
        no send names its copy (False: the ordinary one an estimate prices) and gets that copy's count alone, the
        record neither read nor written. The template switch is counted and sent alike (``carry_template_effort``;
        ``local_model_server`` hands it to the formatter): off for ``none``, on for any other effort of Main's own
        work (``model_role`` in ``MAIN_WORK_ROLES``), the template's own default otherwise."""
        from ouroboros.send_clock import alternating_layout, stamp_clock_note

        if base_url is None and not queued:
            # The lookahead owns no SDK client: snapshot the built-in route URL from one port read, so the
            # target, its count and the queue admission below name the endpoint the lane dispatches to.
            from ouroboros.local_model import local_dispatch_port
            from ouroboros.model_concurrency import built_in_route

            base_url = built_in_route(local_dispatch_port())["base_url"]

        def prepared(alternating=None):
            target, payload = self._build_local_candidate(messages, tools, max_tokens, tool_choice,
                                                          processing_preference=processing_preference,
                                                          base_url=base_url, alternating=alternating)
            target["requested_reasoning_effort"] = reasoning_effort
            carry_template_effort(payload, reasoning_effort, keeps_reasoning=model_role in MAIN_WORK_ROLES)
            return target, payload

        def counted_by(counted):
            return counted.get("local_count_process_id") or counted.get("window_instance_id")

        target, payload = prepared(alternating)
        # The clock line is sealed after the wait, and a count the server's one slot declined opens no connection.
        with nullcontext(True) if held else measurement_slot(target, wait=queued) as admitted:
            candidate = self._finalize_local_candidate(
                target, stamp_clock_note(payload, alternating=alternating_layout(target), fresh_source=True),
                measure=admitted)
            if alternating is not None:  # the copy its caller named, counted alone: no other copy, no record
                return target, candidate
            # A formatter that refused the counted copy, whose turns a strict template refuses side by side: the
            # copy whose turns alternate is counted too, and sent when that count holds (``local_role_order``).
            if (admitted and str(target.get("local_input_unmeasured") or "").startswith("formatter_measurement_failed")
                    and alternating_turns(candidate["messages"])[0] is not candidate["messages"]):
                strict_target, strict = prepared(alternating=True)
                strict = self._finalize_local_candidate(strict_target, stamp_clock_note(strict, alternating=True,
                                                                                         fresh_source=True))
                if counted_by(strict_target) != counted_by(target):
                    # Another process answered the second count: both counts and the record bind to one
                    # instance, so its own ordinary copy is counted before the choice.
                    target, payload = prepared(alternating=False)
                    candidate = self._finalize_local_candidate(
                        target, stamp_clock_note(payload, alternating=alternating_layout(target), fresh_source=True))
                    if counted_by(strict_target) != counted_by(target) or not str(
                            target.get("local_input_unmeasured") or "").startswith("formatter_measurement_failed"):
                        return target, candidate
                if strict_target.get("local_input_measurement"):
                    remember_alternating(strict_target, "local")
                    target, candidate = strict_target, strict
                else:
                    target["local_counts_refused"] = all(  # both copies: the template's own raise (``_chat_local``)
                        t.get("local_input_unmeasured") == TEMPLATE_REFUSED for t in (target, strict_target))
            if queued and admitted:  # the sender's own count, never the lookahead's
                _rendered_without_tools(target, candidate)
            return target, candidate

    def _chat_local(
        self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]],
        max_tokens: int, tool_choice: str, timeout: Optional[float] = None,
        processing_preference: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        model_role: str = "",
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Send exactly the previously prepared complete local candidate."""
        client = self._get_local_client()
        # The queue, the measurement and the generation must name the endpoint this SDK actually
        # reaches: the client is snapshotted once, so its base_url is the address every later
        # env read must not silently replace.
        client_base_url = getattr(client, "base_url", None)
        local_target, candidate = self._prepared_local_candidate(
            messages, tools, max_tokens, tool_choice, processing_preference, reasoning_effort,
            queued=True, base_url=str(client_base_url) if client_base_url else None, model_role=model_role)
        # The SDK timeout is transport-only and is narrowed again after the slot wait.
        transport_timeout = float(timeout) if timeout and timeout > 0 else getattr(client, "timeout", None)
        clean_tools = candidate.get("tools")
        # ONE physical attempt per call. Re-sending here spent the caller's
        # physical-attempt budget without the caller authorising it, so a
        # transient local failure now surfaces to the single retry policy that
        # owns the decision (``loop_llm_call.call_llm_with_retry``), which counts
        # the attempts it authorises.
        try:
            request = _attempt_request(local_target, candidate, source="llm.local")
            before = _candidate_before_dispatch(candidate, request)

            def check_instance(reservation):
                measured = local_target.get("local_input_measurement") or {}
                if measured.get("supported"):
                    from ouroboros.local_model import get_manager
                    from ouroboros.usage_accounting import PhysicalAttemptPreparationFailed

                    current = get_manager().serving_context_evidence()
                    if (current.get("process_id") != measured.get("process_id") or not current.get("confirmed")
                            or current.get("context_window") != measured.get("context_window")):
                        raise PhysicalAttemptPreparationFailed("The measured local model instance changed before dispatch")
                return before(reservation)

            def send():
                timeout = physical_dispatch_timeout(transport_timeout)
                return client.chat.completions.create(**candidate, **({"timeout": timeout} if timeout is not None else {}))

            resp = _execute_candidate(request, limit_physical_send(local_target, send), check_instance)
        except UsageAccountingError:
            raise
        except Exception as exc:
            err = str(exc)
            if is_size_refusal(exc, any_status=True):
                raise LocalContextTooLargeError(err) from exc
            if local_target.get("local_counts_refused"):  # the tool exchange, if it carried one (``local_role_order``)
                exchange_refused(local_target, exc, candidate)
            # Exception-owned capture proves this attempt; prior ContextVar may be unrelated.
            if outcome_unknown_on_chain(exc):
                raise  # Outer custody owns an unknown physical outcome.
            log.warning("Local model request failed: %s", exc)
            raise
        note_accepted(local_target, candidate, resp)  # the copy answered disproves the route's display facts

        resp_dict = resp.model_dump()
        usage = dict(resp_dict.get("usage") or {})
        for host_key in ("stream_receipt", "response_finish_reason", LATER_OUTPUT_LIMIT_USAGE_KEY, "wire_layout", "reported_model"):
            usage.pop(host_key, None)  # host-owned facts (the choice's own finish below), never a usage extension
        from ouroboros.local_model_server import LOCAL_WIRE_MODEL

        # llama-cpp-python 0.3.34 (server/app.py -> llama_chat_format.py -> llama.py) can echo the wire alias
        # supplied by the built-in client's request. It names no loaded model; keep other valid reply labels.
        reported = _bounded_response_metadata_label(resp_dict.get("model"))
        if reported is not None and reported != LOCAL_WIRE_MODEL:
            usage["reported_model"] = reported
        choices = resp_dict.get("choices") or [{}]
        # The SDK's own nulls never reach history, whichever reader reads the reply (a copy: the dump stays as it came).
        msg = strip_empty_sdk_fields(dict((choices[0] if choices else {}).get("message") or {}))

        # A Gemma 4 reply is read whole (``local_reply_grammar``): behind a prompt its exact count says ended as Gemma
        # 4's own templates end one, by that reader alone (no call admitted: text), or, without such a count, by its
        # first marker. Any other reply by the Qwen reader. One name policy for both: a request with no tools, or one
        # that forbids them (``tool_choice`` none, as llama.cpp's parsers take it), reads no call from the text; one
        # naming a function reads only it; the text loop's own request (its marked schemas, read from ``tools`` as
        # given: ``clean_tools`` are plain rows) reads a call of any tool, which its registry then admits, refuses or
        # calls unknown, the catalog's schema typing its values; any other (a direct call, voice) only its own tools.
        from ouroboros.tools.tool_discovery import local_catalog_schema_lookup

        tail = counted_gemma4_tail(local_target, candidate)
        choice = candidate.get("tool_choice")
        named = named_tool_choice(choice)
        catalog = None if named else local_catalog_schema_lookup(tools)
        gemma4 = read_gemma4_reply(msg, clean_tools, tail=tail, tool_choice=choice, allow_undeclared=catalog is not None)
        if gemma4 is not None:
            msg = gemma4
        elif not msg.get("tool_calls") and msg.get("content") and clean_tools and choice != "none":
            functions = [t.get("function") or {} for t in clean_tools if isinstance(t, dict)]
            schemas = {str(f.get("name", "")).strip(): f.get("parameters") for f in functions}
            msg = self._parse_tool_calls_from_content(
                msg, {named} if named else None if catalog is not None else set(schemas), schemas,
                schema_lookup=catalog, think_opened=counted_think_opened(local_target, candidate))
        msg = stamp_display(dict(msg))
        if gemma4 is None and not msg.get("tool_calls") and msg.get("content") and not msg.get("reasoning_content"):
            # A plain answer's leading reasoning is the model's own, not the reply: keep it beside the answer. An empty
            # reasoning block goes too, so its bare tags never reach the owner.
            content = str(msg["content"])
            answer, reasoning = _split_leading_reasoning(content)
            if answer != content:
                msg = {**msg, "content": answer, **({"reasoning_content": reasoning} if reasoning else {})}

        usage["cost"] = 0.0
        usage["cost_final"] = True
        # CPL6-F1: the same usage provenance every remote lane stamps — the
        # ledger row already carried provider=local, but a consumer reading the
        # returned usage alone could not attribute the call.
        usage["provider"] = "local"
        usage["resolved_model"] = LOCAL_WIRE_MODEL
        if isinstance(local_target.get("wire_layout"), dict):  # the shape this candidate took (``_build_local_candidate``)
            usage["wire_layout"] = dict(local_target["wire_layout"])
        if clean_tools and local_target.get("template_caution"):  # said once per file (``_rendered_without_tools``)
            usage["route_caution"], usage["route_caution_key"] = local_target["template_caution"]
        # The provider's own cut marker: consolidation refuses a truncated
        # summary by usage.response_finish_reason on every lane, this one too.
        first_choice = choices[0] if choices and isinstance(choices[0], dict) else {}
        finish_reason = first_choice.get("finish_reason")
        if isinstance(finish_reason, str) and finish_reason.strip():
            usage["response_finish_reason"] = finish_reason.strip()[:64]
        preserve_round_finish(usage, msg, value=finish_reason, present="finish_reason" in first_choice and (
            sdk_choice_has_finish_reason(resp, finish_reason)))
        from ouroboros.llm_attempt import attach_processing_receipt

        ordinary_accepted(local_target, "local", candidate, resp_dict)  # after a real generation, never a count
        attach_processing_receipt(local_target, usage)
        return msg, usage
