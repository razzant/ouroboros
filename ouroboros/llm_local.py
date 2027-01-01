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
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from threading import Lock
from typing import Any, Dict, List, Optional, Tuple

from ouroboros._usage_response import _bounded_response_metadata_label, preserve_round_finish, sdk_choice_has_finish_reason
from ouroboros.deadline_utils import physical_dispatch_timeout
from ouroboros.model_concurrency import limit_physical_send, measurement_slot

from ouroboros.context_budget import LocalContextTooLargeError  # the typed overflow lives with the overflow vocabulary
from ouroboros.credit_admission_evidence import drop_host_facts
from ouroboros.llm_messages import (
    ALTERNATING_TURNS_KEY, DISPLAY_KEY, NOTE_ROWS_KEY, STABLE_PREFIX_BLOCKS_KEY, alternating_turns, note_rows,
    normalize_replayed_tool_call_arguments, project_local_system_prefix, strip_empty_sdk_fields, system_spans,
)
from ouroboros.local_role_order import (
    COUNT, alternating_route, exchange_refused, fact_key, note_accepted, note_render, ordinary_accepted,
    remember_alternating, template_caution, tool_rows,
)
from ouroboros.llm_stream import LATER_OUTPUT_LIMIT_USAGE_KEY
from ouroboros.local_model_server import TEMPLATE_REFUSED
from ouroboros.local_reply_grammar import inline_code, named_tool_choice, read_gemma4_reply
from ouroboros.llm_attempt import (
    _attempt_request,
    _candidate_before_dispatch,
    _exact_local_measurement,
    _execute_candidate,
    _finalized_physical_candidate,
    is_size_refusal,
    pages_fit,
)
from ouroboros.usage_accounting import PhysicalAttemptPreconditionFailed, UsageAccountingError
from ouroboros.transport_custody import outcome_unknown_on_chain

# The moved warnings keep the logger identity they were emitted under.
log = logging.getLogger("ouroboros.llm")


class StartViewYield(PhysicalAttemptPreconditionFailed):
    """The queued count needs the next view before this unsent start can dispatch."""

    def __init__(self, view, price):
        super().__init__("The local Nano start needs another form before dispatch")
        self.view, self.price = view, price


@contextmanager
def local_start_send(plan, canonical, captions):
    from ouroboros.local_index_form import capture_start_price
    from ouroboros.vision_routing import retain_start_captions

    with (capture_start_price(plan, canonical) as prices,
          retain_start_captions(captions if getattr(plan(), "start_index_forms", None) is not None else None)):
        yield prices


def _queued_start_guard(source):
    """Decide against the exact wire count in the sender's slot, while this Main round is still unsent."""
    from ouroboros.context_budget import NANO_MEMORY_RESERVE_TOKENS, nano_work_reserve_tokens
    from ouroboros.local_index_form import _calibration_key, _reserve_total, start_price_for
    from ouroboros.local_model_server import template_arguments
    from ouroboros.usage_accounting import (POSITIVE_PHYSICAL_ATTEMPT_STATES, current_physical_attempt_context,
                                            last_physical_attempt_capture)

    context = current_physical_attempt_context()
    if getattr(context, "rendered_mode", "") != "nano":
        return None
    prior = last_physical_attempt_capture()
    if (getattr(prior, "state", None) in POSITIVE_PHYSICAL_ATTEMPT_STATES
            and getattr(prior.physical_context, "round_id", None) == context.round_id):
        return None
    if (price := start_price_for(source)) is None:
        return None
    offer = price.design

    def check(target, candidate, *, overflow=False):
        if overflow:
            if price.next_index and (step := price.next_index()):
                raise StartViewYield(*step)
            return
        if offer is None:
            return
        measured = _exact_local_measurement(target, candidate)
        window = min(offer.window, measured.get("context_window") or offer.window)
        total = measured.get("input_tokens")
        if total is None or total + offer.reserve > window:
            raise StartViewYield(offer.outline, offer.outline_price)
        calibration = measured.get("calibration_identity", "")
        comparable = price.calibration and price.calibration == _calibration_key(calibration, template_arguments(candidate))
        credits = {name: price.parts[name][2] if comparable else None for name in offer.credits}

        def fits():
            memory = sum(n or 0 for name, n in credits.items() if name != "work")
            return _reserve_total(total, offer.reserve, NANO_MEMORY_RESERVE_TOKENS, nano_work_reserve_tokens(window),
                                  memory, credits.get("work") or 0) <= window

        if not fits():
            missing = [name for name, count in credits.items() if count is None]
            if missing and (values := local_text_token_counts(["\n\n" + price.parts[k][0] for k in missing],
                    instance=str(measured.get("process_id") or ""), calibration=calibration,
                    held_port=_endpoint_port(target.get("local_dispatch_base_url")))) is not None:
                credits.update(zip(missing, values))
            if not fits():
                raise StartViewYield(offer.outline, offer.outline_price)

    return check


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


def work_of_the_mind(role: str) -> bool:
    """Whether a call under ``role`` is the mind's own work: Main's, this work's model (``route_choice.LEAD_ROLE``), a
    wake-up's, a helper's or a reviewer's. It reasons on the built-in model; a service call (Safety, memory drafts,
    naming, translation) keeps its template's default. A fallback row of such work arrives under the work's role
    (``work_role``, ``model_slots.send_processing_options``)."""
    return role in {"main", "lead", "consciousness"} or role.startswith(("subagent:", "reviewer:"))


def carry_template_effort(payload: Dict[str, Any], effort: Optional[str], *, keeps_reasoning: bool = False) -> None:
    """Add a local chat template's reasoning switch beside any effort field. ``none`` sends ``enable_thinking: false``:
    Qwen-family templates reason unless told not to, and vLLM and SGLang hear it only in ``chat_template_kwargs``
    (llama.cpp reads both; a server refusing the field loses it once, ``request_wire_contract.NESTED_TEMPLATE_FIELD``).
    Any other effort keeps the template's own default.

    ``keeps_reasoning`` is the mind's own work on the built-in server (``work_of_the_mind``; ``local_model_server`` hands
    the field to its formatter): there every effort but ``none`` sends true, as llama.cpp's own server tells a template
    that reads it (b12421 ``tools/server/server-context.cpp`` 1704-1716, ``common/chat.cpp`` 1077). The GGUF's template
    may default to off, so it would never reason: Gemma 4's (``enable_thinking | default(false)``) and the shipped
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


def local_calibration_identity(instance: str) -> str:
    from ouroboros.local_model import get_manager
    from ouroboros.local_model_server import read_calibration_identity

    manager = get_manager()
    return read_calibration_identity(manager, instance) if hasattr(manager, "serving_context_evidence") else ""


def local_text_token_counts(texts: List[str], *, instance: str = "", calibration: str = "",
                            held_port: Optional[int] = None, local_lead: Optional[Tuple[str, str]] = None) -> Optional[List[int]]:
    """The running owned local server's own vocabulary count of each text, in one bounded call, or None.

    No chat template, no formatter, no generation: ``LocalModelManager.count_text_tokens`` asks the loaded
    model for each text's tokens. A busy or disabled host measurement slot skips this planning call without
    waiting, and so does an engine whose inference lock a generation holds (the server answers that at once,
    ``COUNT_TEXT_BUSY``). An unsupported count or a changed instance also leaves None; any unpriced form uses
    the existing estimate and exact wire guard, which may need an extra count. Every count binds these texts
    (``text_fingerprint``). ``held_port`` belongs to the dispatcher's already admitted exact count and recipient scope.
    A ruled opening instead carries ``local_lead``, checked in the new slot before the transport sends fragment text.
    """
    from ouroboros.local_model import get_manager
    from ouroboros.local_model_server import text_fingerprint
    from ouroboros.model_concurrency import _attempt_measurement_slot, _chosen_cap, built_in_route
    from ouroboros.routing_policy import lead_dispatch

    if not texts or not all(isinstance(text, str) for text in texts):
        return None
    held = None
    port = held_port
    if held_port is None:
        cap, queue = _chosen_cap(), built_in_route()
        if local_lead is not None and (port := _endpoint_port(queue["base_url"])) is None:
            return None
        held = _attempt_measurement_slot(queue["usage_model"], queue) if cap is None or cap > 0 else None
        if held is None:  # busy, or no queue at all: a generation may hold the server
            return None
    try:
        recipient = lead_dispatch(local_lead[0], True, local_lead[1]) if local_lead is not None else nullcontext()
        with recipient:
            counter = getattr(get_manager(), "count_text_tokens", None)
            options = {"expected_port": port} if port is not None else {}
            measured = counter(texts, **options) if callable(counter) else None
    except Exception:
        measured = None
    finally:
        if held is not None:
            held.close()
    counts = measured.get("counts") if isinstance(measured, dict) else None
    if not (isinstance(measured, dict) and measured.get("supported") and measured.get("input_is_exact")
            and (not instance or str(measured.get("process_id") or "") == instance)
            and (not calibration or measured.get("calibration_identity") == calibration)
            and measured.get("native_input_sha256") == text_fingerprint(texts)
            and isinstance(counts, list) and len(counts) == len(texts)
            and all(type(count) is int and count >= 0 for count in counts)):
        return None
    return list(counts)


def count_local_text_tokens(text: str) -> Optional[int]:
    """``local_text_token_counts`` of one text."""
    counts = local_text_token_counts([text])
    return counts[0] if counts else None


def _endpoint_port(base_url: Optional[str]) -> Optional[int]:
    """The port an OpenAI-compatible base URL names, or None when it spells none."""
    try:
        from urllib.parse import urlparse
        return urlparse(str(base_url or "")).port
    except Exception:
        return None


def _serving_evidence(base_url: Optional[str]) -> Dict[str, Any]:
    """The built-in server's serving evidence as a send to ``base_url`` meets it: bound to the port that URL names (a
    window confirmed on another port describes another server: none here); with no URL, the manager's own."""
    from ouroboros.local_model import get_manager

    manager = get_manager()
    if not base_url:
        return manager.serving_context_evidence() or {}
    evidence = manager.serving_context_evidence(bind_endpoint=True) or {}
    port = _endpoint_port(base_url)
    return evidence if port is not None and evidence.get("port") == port else {}


def _observe_serving_launch(target, send):
    """Bracket the queued generation with its prepared launch, independently of the exact input count."""
    if not (scope := target.get("density_scope")):
        return send, None
    from ouroboros._usage_response import usage_from_response
    from ouroboros.density_identity import owned_scope
    from ouroboros.llm_attempt import require_physical_dispatch_window

    base_url = target["local_dispatch_base_url"]
    confirmed_reply = None

    def still_serving():
        try:
            return owned_scope(_serving_evidence(base_url)) == scope
        except (OSError, ValueError):
            return False  # an optional observation cannot refuse a send or discard its reply

    def dispatch():
        nonlocal confirmed_reply
        bound = still_serving()
        require_physical_dispatch_window()  # the caller's checks still hold after this read, inside the slot
        reply = send()
        confirmed_reply = reply if bound and still_serving() else None
        return reply

    def extract(reply):
        usage, cost, final = usage_from_response(reply, provider="local")
        usage["_density_route_confirmed"] = reply is not None and reply is confirmed_reply
        return usage, cost, final

    return dispatch, extract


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
    from ouroboros.routing_policy import guard_local_target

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
            guard_local_target(base_url)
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


def _code_spans(text: str) -> List[Tuple[int, int]]:
    """``(start, end)`` of closed fenced blocks and one-line inline code spans, in order.

    Inline code is ``local_reply_grammar.inline_code``'s, line by line."""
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
            spans.extend(inline_code(text, offset, offset + len(line)))
        offset += len(line)
    return spans


_PART_JOIN = "\n\n"  # the blank line a message's text parts are joined with for the built-in model


class _LocalLaneMixin:
    """The local chat request."""

    def _build_local_candidate(
        self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]],
        max_tokens: int, tool_choice: str, timeout: Optional[float] = None,
        processing_preference: Optional[str] = None,
        base_url: Optional[str] = None, alternating: Optional[bool] = None, paged: bool = False,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Prepare the complete local payload for sizing and actual dispatch.

        ``base_url`` names the endpoint the SDK will actually reach. When given, the
        candidate's serving facts are bound to that endpoint: a count from a manager
        listening elsewhere stays uncertain rather than describing another server.
        ``alternating``: the folded copy whose turns a strict template accepts
        (``llm_messages.alternating_turns``); None asks the route's record (``local_role_order``).
        ``paged``: a send's (or its lookahead's) paged form (``local_request_pages``) where the send may take it
        (``pages_allowed``) and the admission's own check passes it (``pages_fit``); its sender names the last
        message to the server (``TURN_START_FIELD``), whose start the model's next turn shares
        (``local_model_checkpoints``). Every count and fit prices the one notice."""
        from ouroboros.density_identity import owned_scope
        from ouroboros.local_model_server import LOCAL_WIRE_MODEL, TURN_START_FIELD
        from ouroboros.local_request_pages import pages_allowed
        from ouroboros.model_slots import resolve_processing_preference

        evidence = _serving_evidence(base_url)
        _ctx_len, local_max = local_context_limits(max_tokens, evidence)
        preference = resolve_processing_preference(override=processing_preference)
        owned_url = f"http://127.0.0.1:{evidence.get('port')}/v1"
        target = {"provider": "local", "resolved_model": LOCAL_WIRE_MODEL, "usage_model": LOCAL_WIRE_MODEL,
                  "processing_preference": preference, "context_window_tokens": evidence.get("context_window"),
                  "context_window_confirmed": evidence.get("confirmed") is True,
                  "density_scope": owned_scope(evidence) if str(base_url or "").rstrip("/") == owned_url else "",
                  "window_instance_id": str(evidence.get("process_id") or "")}
        if base_url:
            target["local_dispatch_base_url"] = str(base_url)
        strict = alternating_route(target, "local") if alternating is None else alternating
        clean_tools = [{k: v for k, v in t.items() if k != "cache_control"} for t in tools] if tools else None

        def projected(layered: bool):
            projected, moved, notice = project_local_system_prefix(normalized, layered=layered)  # before the count
            # Ranges before the copy strips the roles, only for the shape the join below takes whole: every block typed text.
            head = projected[0].get("content") if projected and isinstance(projected[0], dict) else None
            whole = isinstance(head, list) and all(isinstance(b, dict) and b.get("type") == "text" for b in head)
            spans = system_spans(projected[0], _PART_JOIN) if whole else []
            notes = note_rows(projected)  # before the copy strips a capsule's marker
            clean = normalize_replayed_tool_call_arguments(self._strip_openrouter_roundtrip_metadata(
                self._copy_messages_with_cache_policy(
                    projected, allow_message_cache_control=False, flatten_tool_content_blocks=True)))
            # Our llama.cpp lane is launched without a vision handler: keep base64 out
            # of the text prompt and name the lane, never the model.
            # A picture row's parts are where the join below puts them (#6598): before the marker replaces the pixels.
            pictures = {index for index, msg in enumerate(clean) if isinstance(msg.get("content"), list)
                        and any(isinstance(b, dict) and (str(b.get("type") or "") in ("image_url", "image")
                                                         or b.get("_evicted_image"))
                                for b in msg["content"])}
            clean = self._replace_image_blocks_with_placeholder(clean, "local llama.cpp")
            picture_parts: Dict[int, List[List[int]]] = {}
            for index, msg in enumerate(clean):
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
                    if index in pictures:  # each part's own range in the one string, as ``system_spans`` does for a system
                        parts, start = [], 0
                        for text in texts:
                            parts.append([start, start + len(text)])
                            start += len(text) + len(_PART_JOIN)
                        picture_parts[index] = parts
                    msg["content"] = _PART_JOIN.join(texts)
            return clean, moved, notice, spans, notes, picture_parts

        normalized = self._normalize_system_message_placement(messages)
        declared = (normalized[0] if normalized and isinstance(normalized[0], dict) else {}).get(STABLE_PREFIX_BLOCKS_KEY)
        clean_messages, moved, notice, spans, notes, picture_parts = projected(paged and pages_allowed(strict))
        if "pieces" in (notice or {}) and not pages_fit(  # the whole ceiling beside it: its exact count has no slack
                target, {"messages": clean_messages, "tools": clean_tools or [], "max_tokens": local_max}, whole=True):
            clean_messages, moved, notice, spans, notes, picture_parts = projected(False)
        kwargs: Dict[str, Any] = {"model": LOCAL_WIRE_MODEL, "messages": clean_messages, "max_tokens": local_max}
        if clean_tools:
            kwargs["tools"] = clean_tools
            kwargs["tool_choice"] = tool_choice
        if timeout and timeout > 0:
            kwargs["timeout"] = float(timeout)
        if "pieces" in (notice or {}):
            kwargs.setdefault("extra_body", {})[TURN_START_FIELD] = notice["message"]
        layout = {"local_stable_prefix": True, "moved_blocks": moved, "notice": notice} if moved else {}
        if spans:  # where the join put each system block; C's head, if any, the range after the stable ones
            layout["system_spans"] = spans
            if notice is not None:
                notice["stable_blocks"] = int(declared)
        if notes:  # each a string of its own on any copy of these rows (``alternating_turns``)
            layout[NOTE_ROWS_KEY] = notes
        if strict:
            kwargs["messages"], layout[ALTERNATING_TURNS_KEY] = alternating_turns(clean_messages, notes)
            if picture_parts:  # a row this copy joined or bridged past holds no range of its own anymore (#6598)
                by_row = {id(clean_messages[index]): parts for index, parts in picture_parts.items()}
                picture_parts = {index: by_row[id(row)] for index, row in enumerate(kwargs["messages"])
                                 if id(row) in by_row}
        if picture_parts:  # where the join put each part of a picture row; the proof reads each by its own range (#6598)
            layout["picture_spans"] = picture_parts
        if layout:
            target["wire_layout"] = layout
        return target, kwargs

    def _finalize_local_candidate(self, target: Dict[str, Any], payload: Dict[str, Any],
                                  *, measure: bool = True, check=None) -> Dict[str, Any]:
        """Measure on the serving instance, then bind the output allowance before send.

        This explicit stage may perform bounded, non-generating loopback I/O. The payload
        builder and shared context arithmetic remain pure. An instance that cannot count
        the candidate leaves the estimate in force; an exact shortfall is the typed refusal
        with this candidate's own facts (``llm_attempt.bound_reply_allowance``).

        A caller decides ``measure`` from ``model_concurrency.measurement_slot``, which admits this count
        before its connection opens: ``False`` is the once-only form's busy slot, where the count is advice,
        or a server with no window confirmed at the send's endpoint, which is sent no count
        (``_prepared_local_candidate``); the provider-clean candidate keeps its estimate with no connection at all.
        """
        from ouroboros.local_model import get_manager

        # Bind the provider-clean physical payload before measuring. Host-only
        # metadata must not affect the measured input or candidate hash.
        candidate = _finalized_physical_candidate(target, payload, "chat.completions")
        if not measure:
            return candidate
        from ouroboros.routing_policy import guard_local_target

        # A count contains the same text as a generation. Its own measurement slot may have waited too.
        guard_local_target(target.get("local_dispatch_base_url"))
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
        if check:
            check(target, candidate)
        try:
            return _finalized_physical_candidate(target, payload, "chat.completions")
        except LocalContextTooLargeError as refused:
            if check and refused.refused_candidate:
                check(target, candidate, overflow=True)
            raise

    def _prepared_local_candidate(self, messages, tools, max_tokens, tool_choice, processing_preference, reasoning_effort,
                                  *, queued=False, base_url=None, held=False, alternating=None, model_role="",
                                  paged=False):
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
        ``local_model_server`` hands it to the formatter): off for ``none``, on for any other effort of the mind's
        own work (``work_of_the_mind``), the template's own default otherwise. ``paged``: the send and
        its lookahead take the paged form where it goes (``_build_local_candidate``); a count prices the one notice."""
        from ouroboros.send_clock import alternating_layout, joined_tail_layout, stamp_clock_note

        if base_url is None and not queued:
            # The lookahead owns no SDK client: snapshot the built-in route URL from one port read, so the
            # target, its count and the queue admission below name the endpoint the lane dispatches to.
            from ouroboros.local_model import local_dispatch_port
            from ouroboros.model_concurrency import built_in_route

            base_url = built_in_route(local_dispatch_port())["base_url"]

        def prepared(alternating=None, paged=paged):
            target, payload = self._build_local_candidate(messages, tools, max_tokens, tool_choice,
                                                          processing_preference=processing_preference,
                                                          base_url=base_url, alternating=alternating, paged=paged)
            target["requested_reasoning_effort"] = reasoning_effort
            carry_template_effort(payload, reasoning_effort, keeps_reasoning=work_of_the_mind(model_role))
            return target, payload

        def counted_by(counted):
            return counted.get("local_count_process_id") or counted.get("window_instance_id")

        def stamped(target, payload):  # the line where this copy's form puts it (``send_clock.stamp_clock_note``)
            return stamp_clock_note(payload, alternating=alternating_layout(target), joined=joined_tail_layout(target),
                                    fresh_source=True)

        check = _queued_start_guard(messages) if queued else None

        def finalized(alternating, measure=True, built=None):
            target, payload = built or prepared(alternating)
            options = {"check": check} if check else {}
            try:
                return target, self._finalize_local_candidate(target, stamped(target, payload), measure=measure, **options)
            except (LocalContextTooLargeError, StartViewYield):
                if "pieces" not in ((target.get("wire_layout") or {}).get("notice") or {}):
                    raise
                # The exact count left the paged copy's frames no room beside the whole reply ceiling, or the reply
                # none at all: the one notice, counted again in the same slot, so no frame takes reply room and a
                # refusal's facts carry none, before any memory is changed (``local_request_pages``).
                target, payload = prepared(alternating, paged=False)
                return target, self._finalize_local_candidate(target, stamped(target, payload), measure=measure, **options)

        def unconfirmed():  # no window confirmed now on the endpoint this send names (``_serving_evidence``)
            return _serving_evidence(base_url).get("confirmed") is not True

        built = prepared(alternating)
        # The clock line is sealed after the wait, and a count the server's one slot declined opens no connection. A
        # server with no confirmed window at that endpoint is sent no count (``measure_prepared_input``), so none takes
        # the slot: one left with no request lets a waiting background call take the engine before this send. A server
        # start can cross the build's read and the sealing too (a count reads the window after its sealing), so an
        # unconfirmed window is read again at the admission and, after a sealing with no count, once more: confirmed
        # then, the request takes the slot and is sealed again with its count.
        if not held and built[0].get("context_window_confirmed") is not True and unconfirmed():
            unmeasured_target, payload = built
            estimated = unmeasured_target, self._finalize_local_candidate(unmeasured_target, stamped(unmeasured_target, payload), measure=False)
            if unconfirmed():
                if check:
                    check(*estimated)
                return estimated
        slot = nullcontext(True) if held else measurement_slot(built[0], wait=queued)
        with slot as admitted:
            target, candidate = finalized(alternating, admitted, built)
            if alternating is not None:  # the copy its caller named, counted alone: no other copy, no record
                return target, candidate
            # A formatter that refused the counted copy, whose turns a strict template refuses side by side: the
            # copy whose turns alternate is counted too, and sent when that count holds (``local_role_order``).
            if (admitted and str(target.get("local_input_unmeasured") or "").startswith("formatter_measurement_failed")
                    and alternating_turns(candidate["messages"])[0] is not candidate["messages"]):
                strict_target, strict = prepared(alternating=True)
                strict = self._finalize_local_candidate(strict_target, stamp_clock_note(
                    strict, alternating=alternating_layout(strict_target), fresh_source=True), **({"check": check} if check else {}))
                if counted_by(strict_target) != counted_by(target):
                    # Another process answered the second count: both counts and the record bind to one
                    # instance, so its own ordinary copy is counted before the choice.
                    target, candidate = finalized(False)
                    if counted_by(strict_target) != counted_by(target) or not str(
                            target.get("local_input_unmeasured") or "").startswith("formatter_measurement_failed"):
                        return target, candidate
                if strict_target.get("local_input_measurement"):
                    remember_alternating(strict_target, "local")
                    target, candidate = strict_target, strict
                else:
                    target["local_counts_refused"] = all(  # both copies: the template's own raise (``_chat_local``)
                        t.get("local_input_unmeasured") == TEMPLATE_REFUSED for t in (target, strict_target))
            if check and not _exact_local_measurement(target, candidate):
                check(target, candidate)  # no confirmed reserve price after trying the sender's supported layouts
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
        from ouroboros.routing_policy import guard_local_target

        client = self._get_local_client()
        # The queue, the measurement and the generation must name the endpoint this SDK actually
        # reaches: the client is snapshotted once, so its base_url is the address every later
        # env read must not silently replace.
        client_base_url = getattr(client, "base_url", None)
        local_target, candidate = self._prepared_local_candidate(
            messages, tools, max_tokens, tool_choice, processing_preference, reasoning_effort,
            queued=True, base_url=str(client_base_url) if client_base_url else None, model_role=model_role, paged=True)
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
            try:  # Evidence for the next start's price, never a precondition of this send: an observer that
                # fails on a form it cannot read (a block without its text, a layout it does not know) is
                # skipped, and the send below is checked and made as it would be without it.
                from ouroboros.local_index_form import observe_candidate

                observe_candidate(request, candidate, local_target.get("wire_layout"), source=messages, calibration=(
                    local_target.get("local_input_measurement") or {}).get("calibration_identity", ""))
            except Exception as exc:
                log.debug("Local start price observation skipped: %s: %s", type(exc).__name__, exc)
            before = _candidate_before_dispatch(candidate, request)

            def check_instance(reservation):
                guard_local_target(client_base_url)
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
                guard_local_target(client_base_url)
                timeout = physical_dispatch_timeout(transport_timeout)
                return client.chat.completions.create(**candidate, **({"timeout": timeout} if timeout is not None else {}))

            dispatch, extract = _observe_serving_launch(local_target, send)
            settlement = {"extractor": extract} if extract is not None else {}
            resp = _execute_candidate(request, limit_physical_send(local_target, dispatch), check_instance, **settlement)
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
        drop_host_facts(usage)
        for host_key in ("stream_receipt", "response_finish_reason", LATER_OUTPUT_LIMIT_USAGE_KEY, "wire_layout",
                         "reported_model", "_density_route_confirmed"):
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
