"""Measurement of a sealed Main request in its route's units and working room.

Captured-context projection stays in context_fit. This leaf owns the shared wire
estimate and the resulting round facts, deficits and reply allowance. The public
context_fit names stay available.
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import InitVar, asdict, dataclass, field, replace
from functools import cache
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Literal, Optional, Tuple

from ouroboros.context_timing import calibration, counted
from ouroboros.local_index_form import text_content
from ouroboros.utils import estimate_tokens

if TYPE_CHECKING:
    from ouroboros.context_anchor import InputAnchor
    from ouroboros.context_fit import ContextFitPlan
    from ouroboros.context_window import WindowLimit, WindowRecord
    from ouroboros.memory_view import FloorLevel
    from ouroboros.physical_attempt_context import PhysicalAttemptContext

ContextProfile = Literal["owner_max", "owner_low", "owner_nano", "task_local_low", "task_local_nano"]
MeasurementBasis = Literal["fresh_route_usage", "fresh_model_usage", "refused_input", "cold_estimate"]
#: A view receipt's estimator tokens of the start note a directly required handbook brings (``context_fit``).
BOOK_NOTE_KEY = "required_book_note_tokens"
FIRST_CONTACT_START = {True: "first_contact", "maps": "first_contact_maps"}  # not a physical mode cause
log = logging.getLogger(__name__)


def _request_tail(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return messages[1:] if messages and messages[0].get("role") == "system" else messages


def _request_rows(system_content: List[Dict[str, Any]], user_content_json: str, supplementary_messages_json: str = "[]",
                  current_messages: Optional[List[Dict[str, Any]]] = None, *, room_data: str = "") -> List[Dict[str, Any]]:
    tail = (_request_tail(current_messages) if current_messages is not None else
            [{"role": "user", "content": json.loads(user_content_json)}, *json.loads(supplementary_messages_json)])
    from ouroboros.llm_messages import STABLE_PREFIX_BLOCKS_KEY as declared  # as the send declares it: a local lane splits
    from ouroboros.section_floor import with_program_history

    return [{"role": "system", "content": system_content, declared: max(1, len(system_content) - 1)}, *with_program_history(tail, room_data)]


def _request_tokens(system_content: List[Dict[str, Any]], user_content_json: str, *,
                    supplementary_messages_json: str = "[]", current_messages: Optional[List[Dict[str, Any]]] = None,
                    chars: bool = False, tools: Optional[List[Dict[str, Any]]] = None, provider: str = "",
                    reasoning_effort: str = "", room_data: str = "", base_url: str = "", api_surface: str = "") -> int:
    """The request estimator's one count of this view: its messages and, given ``tools``, their schemas."""
    return estimate_context_prompt_tokens(_request_rows(system_content, user_content_json, supplementary_messages_json,
                                                        current_messages, room_data=room_data), tools, provider=provider,
                                          reasoning_effort=reasoning_effort, chars=chars, base_url=base_url, api_surface=api_surface)


class MinimumViewUnfit(ValueError):
    """A start cannot fit this route. The offline report uses the refused frame, not a trial render."""
    physical = True  # False: the request itself fits the window, only the start work room beside it does not
    retry_limit_tokens: Optional[int] = None  # total estimated on this route's input; not necessarily editable
    retry_window_setting = ""  # main_window, local_context, ollama_window, or estimate only
    other_limit: Optional[WindowLimit] = None  # the other limit, which binds first once that one is raised

    def __init__(self, message: str, *, fixed_tokens: int, memory_tokens: int,
                 reserve_tokens: int, window_tokens: int, ratio: float, work_room_tokens: int = 0,
                 required_book_tokens: int = 0, ordinary_view_fits: bool = False, memory_measured: bool = True,
                 parts: Iterable[Tuple[str, int]] = (), book_bound: Optional[Tuple[int, Optional[WindowLimit], int]] = None,
                 mode: str = "", level: Optional[FloorLevel] = None, schemas=(), host_sections=(), countable: bool = False):
        self.memory_measured, self.parts = memory_measured, tuple(parts)
        self.mode, self.level = mode, level
        self.schemas, self.host_sections = tuple(schemas), tuple(host_sections)
        self.countable = countable  # this very input fits beside my human's messages by count (``memory_forms.last_forms``)
        self.book_bound = book_bound  # input available, its binding limit and charged reserve, only for a cold book refusal
        self.raw_input_tokens = fixed_tokens + memory_tokens
        self.measurement_density = ratio
        self.fixed_input_tokens = math.ceil(fixed_tokens * ratio)
        self.estimated_input_tokens = math.ceil(self.raw_input_tokens * ratio)
        self.memory_view_tokens = self.estimated_input_tokens - self.fixed_input_tokens
        self.response_reserve_tokens = reserve_tokens
        self.window_tokens = window_tokens
        self.deficit_tokens = max(0, self.estimated_input_tokens + reserve_tokens - window_tokens)
        self.work_room_tokens = work_room_tokens
        self.work_room_deficit_tokens = max(0, self.fixed_input_tokens + reserve_tokens + work_room_tokens - window_tokens)
        self.ordinary_view_fits = ordinary_view_fits  # A cold return priced the book alone.
        self.required_book_tokens = math.ceil(required_book_tokens * ratio)
        super().__init__(f"{message}: fixed input={self.fixed_input_tokens}, memory view={self.memory_view_tokens if memory_measured else 'not measured'}, "
                         f"reply/working reserve={reserve_tokens}, window={window_tokens}, "
                         f"deficit={self.deficit_tokens}, work room={work_room_tokens}, "
                         f"fixed/work-room deficit={self.work_room_deficit_tokens} tokens"
                         + (f", required handbook={self.required_book_tokens}" if required_book_tokens else ""))


def _wire_measure(core, governance, sections, form, user, current, *, provider, effort, sized, overhead, required, tool_frames,
                  snapshot, base_url="", api_surface="", schema_reference=None):
    """Price a walk by deltas; a mode decision with a required handbook compares the complete rendered requests.

    A walk prices each selected program line with the room beside the one data envelope it reserves; a complete
    request draws that room as the system part and program data a send carries, once per fit (``ViewFit.model_parts``)."""
    from ouroboros.memory_floor import program_history_head
    from ouroboros.memory_view import json_chars
    from ouroboros.section_floor import _system_blocks

    full = {m: {part.section_id: part.full_text for part in parts} for m, parts in sections.items()}
    shapes, escaped = {}, cache(json_chars)
    head = program_history_head(snapshot)  # the envelope alone: its lines are already the room's
    wire = dict(provider=provider, reasoning_effort=effort, base_url=base_url, api_surface=api_surface)
    if schema_reference is not None:
        wire["schema_reference"] = schema_reference

    def rows_for(mode, system, data):
        rows = _request_rows(system, user, core.supplementary_messages_json, current, room_data=data)
        return [*rows, *tool_frames(mode)[1]] if tool_frames else rows

    def measure(mode, sent, addressed, story=0, room=0):
        # Max and Low carry the same Body Map and connections: one shape unless a caller's frames differ by mode.
        key = (mode if tool_frames or mode == "nano" else "max", sent.chosen, bool(story), bool(room))
        if key not in shapes:  # one letter per nonempty text holds the wire separators and blocks
            rows = rows_for(mode, _system_blocks(core, governance[form[mode]], "s" if story else "",
                                                "r" if room else "", mode=mode, addressed={}), head)
            schemas = list(sent.schemas)
            whole = sized[2] if sized is not None and sized[:2] == (rows, schemas) else None
            if whole is None:
                counted("request_forms")
                whole = estimate_context_prompt_tokens(rows, schemas, chars=True, **wire)
            shapes[key] = whole - bool(story) - bool(room)
        forms = sum(escaped(short) - escaped(full[mode][name]) for name, short in addressed.items())
        return max(1, (shapes[key] + forms + story + room + 3) // 4) + overhead

    def complete_price(mode, sent, forms, fit):
        if required is None:
            return measure(mode, sent, forms, fit.story_chars, fit.room_chars)
        whole_core, whole_governance = required
        room, data = fit.model_parts(whole_core.opening_program_address) if fit.level is not None else ("", "")
        system = _system_blocks(whole_core, whole_governance[form[mode]], fit.story, room, mode, forms)
        return overhead + estimate_context_prompt_tokens(rows_for(mode, system, data), list(sent.schemas), **wire)

    return measure, complete_price


def main_context_profile(plan: Any, rendered_mode: str) -> ContextProfile:
    """Only the effective preferred mode receives its target; a window rescue inherits none."""
    preferred = str(getattr(plan, "preferred_mode", ""))
    if rendered_mode == "nano":
        return "owner_nano" if preferred == "nano" else "task_local_nano"
    if rendered_mode == "low":
        return "owner_low" if preferred == "low" else "task_local_low"
    return "owner_max"


def _compact_json(value: Any) -> str:
    """The request estimator's one serialization (``estimate_context_prompt_tokens``): compact, keys sorted."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def resolved_api_surface(route: Any) -> str:
    """The API of the already resolved dispatch target, not an inference from model or account names."""
    target = route.get("_resolved_target") or {}
    from ouroboros.llm_ollama_policy import saved_native_ollama
    return str(target.get("api_surface") or "") or ("ollama/chat" if saved_native_ollama(target) else "")


def _custom_ladder(provider: str, reasoning_effort: str, api_surface: str = "") -> bool:
    """Direct OpenAI Chat may try its custom ladder; Responses never uses that codec."""
    from ouroboros.provider_models import OPENAI_API_SURFACES

    return (str(provider or "").strip().lower() == "openai"
            and OPENAI_API_SURFACES.get(api_surface, api_surface) in {"", OPENAI_API_SURFACES["chat_completions"]}
            and str(reasoning_effort or "").strip().lower() not in {"", "none"})


def effort_lengthens_request(provider: str, before: str, after: str, *, api_surface: str = "") -> bool:
    """Whether a send's move from effort ``before`` to ``after`` can lengthen the request a fit priced: only opening
    the custom ladder adds a shape beside the canonical one (``_request_shapes``); any other move keeps or drops it."""
    return _custom_ladder(provider, after, api_surface) and not _custom_ladder(provider, before, api_surface)


def _request_shapes(messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]], provider: str,
                    reasoning_effort: str, *, declarations_only: bool = False, api_surface: str = "",
                    schema_reference=None) -> Tuple[Tuple[Any, Any], ...]:
    """Every ``(messages, tools)`` shape this route may send: direct OpenAI reasoning adds its custom ladder.
    Other routes read canonical data without borrowing the public helper's owned deep copies."""
    if _custom_ladder(provider, reasoning_effort, api_surface):
        from ouroboros.openai_chat_dispatch import direct_openai_context_projections
        from ouroboros.tools.tool_discovery import schema_reader_for

        return direct_openai_context_projections(
            messages, tools, provider=provider, reasoning_effort=reasoning_effort, declarations_only=declarations_only,
            schema_reader=None if declarations_only else (schema_reference or schema_reader_for)(tools))
    return ((messages, [dict(item) for item in tools or []]),)


def tool_schema_tokens(tools: Optional[List[Dict[str, Any]]], *, provider: str = "", reasoning_effort: str = "",
                       api_surface: str = "") -> int:
    """chars/4 estimate of the TOOL-SCHEMA segment of a prompt: the ``tools`` member as the request estimator
    serializes it, in its longest shape for this provider and effort (``_request_shapes``).

    One seam for every consumer that has to account for the schemas: they are sent
    on the wire beside ``messages``, so any measure built from the transcript alone
    silently omits them (~148K chars / ~37K tokens on the submarine traces — enough
    to make an emergency-compaction trigger fire a whole tool envelope late). The
    density witness calibrates the compact count (``MAIN_DENSITY_BASIS``); separator
    spaces priced the same schemas about 3% above it (15.11.2026).
    """
    if not tools:
        return 0
    shapes = _request_shapes([], tools, provider, reasoning_effort, declarations_only=True, api_surface=api_surface)
    return max(estimate_tokens(_compact_json(shape)) for _rows, shape in shapes)


def payload_prompt_rows(prompt_payload: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    """A physical request's input as estimator rows: Chat/Messages ``messages`` or Responses ``input`` items
    (a bare string input is one user row), a top-level ``system``/``instructions`` leading; None without either."""
    rows = prompt_payload.get("messages")
    if not isinstance(rows, list):
        rows = prompt_payload.get("input")
        rows = [{"role": "user", "content": rows}] if isinstance(rows, str) else rows
    if not isinstance(rows, list):
        return None
    system = prompt_payload.get("system") or prompt_payload.get("instructions")
    return [{"role": "system", "content": system}, *rows] if isinstance(system, (str, list)) and system else list(rows)


def bounded_prompt_tokens_for_payload(prompt_payload: Dict[str, Any], fallback_chars: int) -> int:
    """The density witness's basis (``capability_evidence.MAIN_DENSITY_BASIS``): the
    fit estimator's own token count for a request payload (``payload_prompt_rows``
    + tools, images at the proxy, a top-level ``system`` — the Messages API's separate
    field — counted as a leading system message), or ``fallback_chars // 4``
    when there is no input list. Kept beside the estimator so the two can
    never diverge; ``estimate_message_chars`` dropped tool_call objects and made
    density ~1.4x high on the tool-heavy shape, and an uncounted ``system``
    over-sized the direct-Anthropic reply by its whole length (measure_main_fit
    and the send finalizer multiply THIS quantity)."""
    try:
        rows = payload_prompt_rows(prompt_payload)
        if rows is not None:
            return int(estimate_context_prompt_tokens(
                rows, prompt_payload.get("tools") or prompt_payload.get("functions")))
    except Exception:
        pass
    return max(0, int(fallback_chars) // 4)


def messages_carry_native_images(messages: Any) -> bool:
    """Whether a message carries an image part the proxy bounds instead of pricing."""
    for message in messages or []:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list) and any(
            isinstance(part, dict) and str(part.get("type") or "") in {"image", "image_url"}
            for part in content
        ):
            return True
    return False


def cold_start_witness(root: Any, route_fp: str, model: str, view_kind: str, local: Any = None,
                       sendable: Optional[int] = None, *, observed=None) -> Optional[Tuple[str, str, int, float, str]]:
    """A cold local start's private count of what it sends: ``(route_fp, view_kind, size, density, effort)``, or None.

    Only a fresh ordinary start in the owner's Nano mode takes one (owner 15.11 and 28.11: the minimum Nano view is
    priced by an exact count on this computer; chars/4 under-counts Cyrillic, code and JSON). Every other start plans
    as the development branch does (r36b, four reviewers of four): a Max or Low start (a count of a dense uncut
    request priced, and lowered, a folded view of another make-up), a restored one (``ContextCore.held_note_resume``,
    the mark of a cold return, held notes or none: it sends its saved dialogue, which a fresh sample cannot measure)
    and an own wake (it plans on the density its route has accumulated, else its model's estimate; owner 02.12;
    Astra r19: a sample's density priced the wake's whole request of another make-up).
    ``local`` is a start's ``(route, forms, usable)``: ``forms.rows(mode, texts)`` renders its uncut request in a
    mode (``texts``: the story and room the memory view stands in, one-letter markers without), ``forms.schemas(mode)``
    its tools, ``forms.core`` its capture, ``forms.preferred`` and ``forms.effort`` its mode and effort; ``sendable``
    the size the start's density then multiplies. With no fresh witness at that size the instance counts, once and
    without generating, the Nano request with its story and room up to ``sendable``. The count is this start's own fact, kept on
    ``forms.cold_sample`` and carried by its plan to its first send while that is the request it measured
    (``own_count``: its route and effort); no other start reads it (council 04.12, four of four: r31-r34 found a
    count of a request the send did not carry reaching a second start through the shared store). Only a send's own
    count is filed (``context_anchor``). Nothing is asked for a request with images (the server counts their
    placeholders), for one too small to be recorded or too small for the resolver to compare with ``sendable``, or
    while the server's slot is busy or an owner's limit of zero or less leaves no queue to wait in: then, as where
    the server cannot count, the start stays cold, as before. The sample it renders and counts is advice beside the
    build, whose walk renders the same story and room again by design: its work stands in the build's receipt as
    calibration (``context_timing.calibration``), never read there as work done again (``context_health``)."""
    route, forms, usable = local or ({}, None, None)  # same owner Nano as the wire room and rescued start
    if (str((route or {}).get("provider") or "") != "local" or view_kind == "own_wake"
            or forms.preferred != "nano" or forms.core.held_note_resume is not None):
        return None
    try:
        with calibration():
            return _count_cold_start(root, route_fp, model, view_kind, forms, usable, sendable, observed=observed)
    except Exception:  # a count is advice: the start keeps its estimate
        return None


def own_count(sample: Any, route_fp: Any, effort: Any) -> Any:
    """``sample``, a start's private count (``cold_start_witness``), where a request is the one it measured, on
    ``route_fp`` at ``effort``; else None, and a rebind that leaves either drops it for good (r36b, four of four)."""
    return sample if sample and (sample[0], sample[4]) == (route_fp, effort) else None


def start_density(root: Any, route_fp: str, model: Any, view_kind: Any, size: Optional[int],
                  sample: Any = None, effort: Any = "", *, tokenizer=None, witnesses=None) -> Tuple[float, str]:
    """A request's density at ``size``: the comparable witness ``capability_evidence.resolve_main_token_density``
    reads for this route and view, else its start's own private count where it is that request's (``own_count``),
    for this view at a comparable size, else that resolver's cold estimate."""
    from ouroboros.capability_evidence import resolve_main_token_density

    observed = resolve_main_token_density(root, route_fp, model, estimate_tokens=size, view_kind=view_kind,
                                          **({"tokenizer": tokenizer} if tokenizer is not None else {}),
                                          **({"witnesses": witnesses} if witnesses is not None else {}))
    if (observed[1] == "cold_estimate" and (own := own_count(sample, route_fp, effort)) and own[1] == view_kind
            and size and size / 2 <= own[2] <= size * 2):
        return float(own[3]), "fresh_route_usage"
    return observed


def route_calibration_ratio(drive_root, route_fp, model, estimate_tokens=None, *, view_kind="", local=None,
                            sample=None, effort="", tokenizer=None) -> float:
    """Fresh comparable-input exact-route/model witness. A cold owned Nano start may count its own input first."""
    from ouroboros.capability_evidence import canonical_evidence_root

    try:
        root = drive_root if drive_root is not None else canonical_evidence_root()
        observed = start_density(root, route_fp, model, view_kind, estimate_tokens, sample, effort, tokenizer=tokenizer)
        if observed[1] != "cold_estimate":
            return observed[0]
        cold = cold_start_witness(root, route_fp, model, view_kind, local, estimate_tokens, observed=observed)
        own = own_count(cold, route_fp, effort)
        return float(own[3]) if own and own[1] == view_kind and estimate_tokens / 2 <= own[2] <= estimate_tokens * 2 else observed[0]
    except Exception:
        log.debug("Fresh route token calibration unavailable", exc_info=True)
        return 1.0


def _count_cold_start(root, route_fp, model, view_kind, forms, usable, sendable, *, observed=None):
    from ouroboros.capability_evidence import _TOKEN_DENSITY_MIN_CHARS, _density_of

    if not route_fp or not sendable or sendable * 4 < _TOKEN_DENSITY_MIN_CHARS:
        return None  # an observation this small is never recorded, so every start would ask again
    known = getattr(forms, "cold_sample", None)
    tokenizer = getattr(forms, "density_scope", "")
    if (observed or start_density(root, route_fp, model, view_kind, sendable, known, forms.effort,
                                  tokenizer=tokenizer))[1] != "cold_estimate":
        return known  # warm at the size the start consumes
    if own_count(known, route_fp, forms.effort) and known[1] == view_kind and sendable / 2 <= known[2] <= sendable * 2:
        return known  # the same start already counted this comparable input
    shown = []

    def sample():  # rendered once the slot is held (Astra r13): a busy server's start renders no story or room for it
        shown.append(_cold_start_sample(forms, usable, sendable) or (None, None, 0, {}))
        rows, schemas, chars, _texts = shown[0]
        if rows is None or messages_carry_native_images(rows) or chars < _TOKEN_DENSITY_MIN_CHARS:
            return None
        if not sendable / 2 <= (chars + 3) // 4 <= sendable * 2:
            return None  # a count the resolver could not compare at ``sendable`` would be asked for on every start
        return rows, schemas

    exact = _start_instance_count(sample, None, forms)  # its schemas are the sample's, rendered with it
    size = (shown[0][2] + 3) // 4 if exact > 0 else 0
    if exact > 0 and (density := _density_of(size * 4, exact)) > 0:
        forms.cold_sample = (route_fp, view_kind, size, density, forms.effort)
        forms.cold_parts = (exact, size, shown[0][1], shown[0][3])
        return forms.cold_sample
    return None


def _cold_start_sample(forms, usable, sendable):
    """The owner-Nano sample's rows, schemas, estimated characters and priced texts, with memory up to ``sendable``.
    None when ``usable`` does not hold it even without memory."""
    schemas = forms.schemas("nano")
    frame = estimate_context_prompt_tokens(forms.rows("nano", ("", "")), schemas, provider="local",
                                           reasoning_effort=forms.effort, chars=True)
    if usable is not None and (frame + 3) // 4 > usable:
        return None
    story, room = "", ""
    budget = int(sendable) * 4 - frame
    if budget > 0 and (snapshot := getattr(forms.core, "memory_view", None)) is not None:
        from ouroboros.memory_view import render_room, render_story

        room = render_room(snapshot)[:budget]  # the marks and the room first, then the story
        story = render_story(snapshot)[:max(0, budget - len(room))]
    rows = forms.rows("nano", (story, room))
    chars = estimate_context_prompt_tokens(rows, schemas, provider="local", reasoning_effort=forms.effort, chars=True)
    return rows, schemas, chars, {"story": story, "room": room, "work": text_content(forms.core.user_content_json)}


def start_local_lead(start) -> Optional[Tuple[str, str]]:
    """The saved approval for both templated and fragment counts of a ruled local opening."""
    from ouroboros.route_rules import APPROVAL_KEY, _ruled

    metadata = getattr(start, "task_metadata", None)
    if (lead := _ruled(metadata)) and lead["use_local"]:
        return lead["model"], str(metadata.get(APPROVAL_KEY) or "")
    return None


def _start_instance_count(rows, schemas, start, **options) -> int:
    """Opening counts carry the same recipient approval as the ruled local lead's first send."""
    if (local_lead := start_local_lead(start)) is not None:
        if local_lead[0] != getattr(start, "count_model", None):
            return 0
        options["local_lead"] = local_lead
    return _instance_count(rows, schemas, effort=getattr(start, "effort", ""),
                           role=getattr(start, "model_role", "main"), **options)


def _instance_count(rows, schemas=None, *, effort: str = "", role: str = "main", instance: str = "",
                    clock_policy: Any = None, calibrate: bool = True, with_window: bool = False, observation=None,
                    local_lead: Optional[Tuple[str, str]] = None) -> Any:
    """The serving instance's exact count of these rows, or 0. ``rows`` may instead render them (None: nothing to
    count), or ``(rows, schemas)`` where no ``schemas`` are given, once the slot is held, so nothing is rendered for a
    count that cannot open; the count goes to the port of the slot it holds (Astra r13). The helper price a count
    outside a Main attempt binds stays in its own context copy (``llm_helper_window._PRICED``); the server's slot, an
    owner's finite one or the one it computes with none chosen, is tried once before anything is rendered, never
    waited for, and held through the count (Astra r12), and an owner's limit of zero or less has no queue to try, so
    no count opens beside a generation and its timeout. The count prepares and seals its own candidate as a send
    does, at the start's ``effort``, so effort ``none``'s template switch is counted as it is sent (Astra r14: 71 808
    planned, 71 810 sent on Qwen's template), and as the ``role`` of the work it sends (``model_slots.served_work_role``;
    Astra r30: a local subagent counted with Main's switch): the lane's estimates of it stand in the build's work
    receipt as calibration (``context_timing.calibration``). The candidate is the ordinary copy, by name
    (``alternating=False``): an estimate prices that copy and is no sender, so it neither reads nor writes a strict
    route's record (``local_role_order``: the three senders alone, council S4), and turns a strict template refuses
    leave no count. A renewal counts a Main view at its ``clock_policy``, uncalibrated; ``with_window`` adds the window.
    Where ``instance`` is given, only that serving instance's answer counts — the measured ``process_id``, a refusal's
    ``counting_instance`` — so another instance's count is none, and the pair's window is 0 with it. A ruled opening
    count pins its saved approval inside the slot; the local candidate guards the actual launch before measuring."""
    import contextvars
    from contextlib import nullcontext

    from ouroboros.context_budget import LocalContextTooLargeError
    from ouroboros.llm import LLMClient
    from ouroboros.loop_llm_call import MAIN_LOOP_MAX_TOKENS
    from ouroboros.model_concurrency import _attempt_measurement_slot, _chosen_cap, built_in_route
    from ouroboros.send_clock import MainSendClock

    def answer(facts, window="context_window"):  # the exact count; ``with_window``, beside the window that counted it
        counted = int(facts.get("input_tokens") or 0)
        if observation is not None and counted:
            counted_by = str(facts.get("counting_instance") or "")
            pid = str(facts.get("process_id") or "") if window == "context_window" else (
                counted_by.removeprefix("local-instance:") if counted_by.startswith("local-instance:") else "")
            observation.update(instance=pid, window=facts.get(window), schemas=schemas)
        return (counted, int(facts.get(window) or 0) if counted else 0) if with_window else counted

    def count(sent, schemas):  # a planning count stamps no clock line of a Main call; a Main view's count, its own
        recipient = nullcontext()
        if local_lead is not None:
            from ouroboros.routing_policy import lead_dispatch

            model, approval = local_lead
            recipient = lead_dispatch(model, True, approval)
        with recipient, (calibration() if calibrate else nullcontext()), MainSendClock(clock_policy).bound():
            target, _candidate = LLMClient()._prepared_local_candidate(
                sent, schemas, MAIN_LOOP_MAX_TOKENS, "auto", None, effort, held=True, base_url=queue["base_url"],
                alternating=False, model_role=role)  # the ordinary copy by name; the work's switch, as sent
        measured = target.get("local_input_measurement") or {}
        return answer(measured if measured.get("input_is_exact") and (
            not instance or str(measured.get("process_id") or "") == instance) else {})

    cap, queue = _chosen_cap(), built_in_route()  # the queue its generations stand in
    held = _attempt_measurement_slot(queue["usage_model"], queue) if queue and (cap is None or cap > 0) else None
    if held is None:  # busy, or no queue at all: a generation may hold the server
        return answer({})
    try:
        sent = rows() if callable(rows) else rows
        if schemas is None and sent is not None:  # a renderer that knows its schemas once it rendered
            sent, schemas = sent
        return answer({}) if sent is None else contextvars.copy_context().run(count, sent, schemas)
    except LocalContextTooLargeError as refused:  # an uncut request over the window was still counted exactly
        facts = refused.refused_candidate or {}
        return answer(facts if not instance or facts.get("counting_instance") == f"local-instance:{instance}" else {},
                      "context_window_tokens")
    finally:
        held.close()


def exact_whole_start_count(initial, start, instance: str) -> int:
    """Count the intact offer before a missing section price may send the walk to its minimum."""
    contents, mode = initial
    system, _facts, data = contents[mode]
    rows = _request_rows(system, start.core.user_content_json, start.core.supplementary_messages_json, room_data=data)
    if messages_carry_native_images(rows):
        return 0
    try:
        return _start_instance_count(rows, start.schemas(mode), start, instance=instance)
    except Exception:  # advice, as for the other start counts
        return 0


def exact_view_count(view, schemas, start: Any, *, instance: str = "") -> int:
    """Exact count of the minimum or zero, before the round adds its own lines. ``view`` renders rows only
    once its count can open: a busy slot or no queue walks nothing. ``start`` (the start's request forms) holds the one
    such count a start asks: the same rows again reuse it, other rows are not counted. Images, a busy slot, a server
    that cannot count, or a count that raises (advice, as ``cold_start_witness``'s) leave the refusal standing; the
    view's own error is the start's, as before."""
    asked, shown, failed = getattr(start, "exact_view", None), [], []
    if asked is not None:  # the start's one count: the same rows again reuse it
        if getattr(start, "exact_view_instance", "") != instance or view() != asked[0]:
            return 0
    else:
        def rows():
            try:
                shown.append(view())
            except Exception as error:  # raised again below, outside the count's advice
                failed.append(error)
                return None
            return None if messages_carry_native_images(shown[0]) else shown[0]

        evidence = {} if getattr(start, "observe_exact_view", False) else None
        try:
            counted = _start_instance_count(rows, schemas, start, **({"instance": instance} if instance else {}),
                                            **({"observation": evidence} if evidence is not None else {}))
        except Exception:  # a count is advice: the refusal stands
            counted = 0
        if failed:
            raise failed[0]
        if not shown:
            return 0
        asked = start.exact_view = (shown[0], counted)
        start.exact_view_instance, start.exact_view_evidence = instance, evidence
    return asked[1]


def exact_view_fits(view, schemas, usable: Optional[int], start: Any) -> bool:
    """The counted minimum fits up to and including the usable input, before round facts."""
    return usable is not None and 0 < exact_view_count(view, schemas, start) <= usable


def _bounded_prompt_rows(rows):
    """Normalize estimator rows without consulting a provider or touching the source."""
    from ouroboros.anthropic_native_custody import context_custody_proxy, custody_private_key
    from ouroboros.context_budget import IMAGE_BLOCK_CHAR_EQUIVALENT
    from ouroboros.tools.vision_media import media_token_proxy

    def project(value: Any, *, part: bool = False, envelope: bool = False) -> Any:
        if isinstance(value, list):
            return [project(item, part=part, envelope=envelope) for item in value]
        if not isinstance(value, dict):
            return value
        private = {key: item for key, item in value.items() if custody_private_key(key)}
        if private:
            value = {**{key: item for key, item in value.items() if key not in private},
                     **context_custody_proxy(private)}
        media = value.get("inlineData")
        if part and (value.get("type") in ("image", "image_url", "input_image")
                     or isinstance(media, dict) and str(media.get("mimeType") or "").startswith("image/")):
            return {"type": value.get("type") or "image", "image_token_proxy": "#" * IMAGE_BLOCK_CHAR_EQUIVALENT}
        if part and (tokens := media_token_proxy(value)):  # inline original, not text
            return {"type": value["type"], "media_token_proxy": "#" * (4 * tokens)}
        # Only descend through known Chat/realtime envelopes; arguments and other JSON stay opaque.
        row = dict(value)
        row.pop("_context_capsule", None)
        # A provider's sealed setup may carry a Chat-shaped messages envelope
        # rather than events. Only recognize that envelope at the input boundary.
        if envelope and "role" not in row and isinstance(row.get("messages"), list):
            row["messages"] = project(row["messages"])
        if row.get("type") == "function_call_output" and isinstance(row.get("output"), list):
            row["output"] = project(row["output"], part=True)
        for key in ("content", "parts", "events", "item", "clientContent", "turns"):
            child = row.get(key)
            if isinstance(child, list) or key in ("item", "clientContent") and isinstance(child, dict):
                row[key] = project(child, part=key in ("content", "parts"))
        return row

    return project(rows, envelope=True)


def _prompt_estimator_shapes(messages, tools, *, provider="", reasoning_effort="", base_url="", api_surface="",
                             schema_reference=None):
    """The canonical row positions and the route's whole estimator candidates."""
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, HOST_TEXT_SHA_KEY, ROW_ONLY_HOST_KEYS
    from ouroboros.review_history_view import REVIEW_HISTORY_MESSAGE_KEY, REVIEW_CONTEXT_INDEX_KEY
    from ouroboros.tool_result_record import TOOL_RESULT_RECORD_KEY

    from ouroboros.llm_messages import DISPLAY_KEY, ECHO_OWNER_KEY, HOST_ONLY_MESSAGE_KEYS, STABLE_PREFIX_BLOCKS_KEY
    from ouroboros.reasoning_artifacts import project_wire_reasoning

    # Price the echoed text before hiding its host-only producer stamp.
    hidden = {HOST_CONTEXT_KIND_KEY, HOST_TEXT_SHA_KEY, *ROW_ONLY_HOST_KEYS, REVIEW_HISTORY_MESSAGE_KEY, REVIEW_CONTEXT_INDEX_KEY,
              TOOL_RESULT_RECORD_KEY, STABLE_PREFIX_BLOCKS_KEY, DISPLAY_KEY, ECHO_OWNER_KEY}

    def visible(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        projected = (project_wire_reasoning(m, provider=provider, api_surface=api_surface) for m in rows)
        cleaned = [{k: v for k, v in m.items() if k not in hidden} for m in projected]
        return [{**message, "content": [
            {key: value for key, value in block.items() if key not in HOST_ONLY_MESSAGE_KEYS}
            if isinstance(block, dict) else block for block in message["content"]]}
            if isinstance(message.get("content"), list) else message for message in cleaned]

    canonical = visible(messages)
    shapes = _request_shapes(canonical, tools, provider, reasoning_effort, api_surface=api_surface,
                             schema_reference=schema_reference)
    if sends_local_copy(provider, base_url):  # from the declarations visible() drops
        from ouroboros.llm_openai_compatible import project_route_system

        local = project_route_system({"provider": provider, "base_url": base_url}, messages)
        shapes = ((visible(local), shapes[0][1]),) if local is not messages else shapes
    return canonical, shapes


def estimate_context_prompt_tokens(
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    *,
    provider: str = "",
    reasoning_effort: str = "",
    chars: bool = False,
    base_url: str = "",
    api_surface: str = "",
    schema_reference=None,
) -> int:
    """Estimate the complete inspectable context shape with bounded images (``chars``: its JSON characters).

    A local server (``llm_openai_compatible.local_server_route`` of ``provider`` and ``base_url``, the sender's
    own predicate) is sent a declared leading system message as one system message and a notice opening the task,
    that system message as one string on the person's own server (``llm_openai_compatible.project_route_system``,
    the sender's own copy), and is priced so; any other route, a compatible one whose address is not given included,
    is priced on its canonical rows, without the short host rows OpenAI's family and Gemini get around them."""
    def serialized(projected_messages: Any, projected_tools: Any) -> str:
        text = _compact_json({"messages": _bounded_prompt_rows(projected_messages), "tools": projected_tools})
        counted("request_serializations", key=hash(text))
        return text

    _, shapes = _prompt_estimator_shapes(messages, tools, provider=provider, reasoning_effort=reasoning_effort,
                                        base_url=base_url, api_surface=api_surface, schema_reference=schema_reference)
    longest = max(len(serialized(*shape)) for shape in shapes)
    return longest if chars else max(1, (longest + 3) // 4)


def _prompt_row_chars(row):
    """Canonical producer weights and the whole row's characters in the compact JSON."""
    if row.get("role") == "system" and isinstance(row.get("content"), list) and row["content"]:
        blocks = tuple(len(_compact_json(block)) for block in row["content"])
        return blocks, len(_compact_json({**row, "content": []})) + sum(blocks) + len(blocks) - 1
    chars = len(_compact_json(row))
    return (chars,), chars


def producer_prompt_chars(messages, tools, **route):
    """Canonical row/block weights, message-body budget, declarations and total for one estimate.

    Uses the same bounded representation and longest *whole* route shape as the fit estimate;
    declarations come from that shape, not the maximum declarations of a different one. The
    message-body budget excludes the outer array and its commas. Row/block framing, including
    any route-added material without an attributable slot, is accounted for by the caller.
    """
    canonical, shapes = _prompt_estimator_shapes(messages, tools, **route)
    canonical_sizes = [_prompt_row_chars(row) for row in _bounded_prompt_rows(canonical)]
    canonical_body = sum(size for _weights, size in canonical_sizes)

    def dimensions(shape):
        rows, declarations = shape
        punctuation = 2 + max(0, len(rows) - 1)  # the messages array's brackets and commas
        body = canonical_body if rows is canonical else len(_compact_json(_bounded_prompt_rows(rows))) - punctuation
        schemas = len(_compact_json(declarations))
        return body + punctuation + schemas, body, schemas if declarations else 0

    members, body, schemas = max(map(dimensions, shapes), key=lambda size: size[0])
    framing = len(_compact_json({"messages": [], "tools": []})) - 4  # exclude both empty array values
    return [weights for weights, _size in canonical_sizes], body, schemas, members + framing


def reconcile_prompt_parts(parts, body, schemas, total, density):
    """Attribute shares of one estimate, never charge a separate prompt envelope for a part."""
    # Transformations can shrink canonical rows or add unmapped material. Bound the former
    # proportionately; leave the latter and all common framing unassigned to transcript owners.
    weight = sum(chars for _kind, _name, _rows, chars in parts)
    apportioned = min(weight, body)
    pieces = [("tool schemas", "tool schemas", (), schemas)]
    before, through = 0, 0
    for kind, name, rows, chars in parts:
        through += chars
        share = through * apportioned // weight if weight else 0
        pieces.append((kind, name, rows, share - before))
        before = share
    frame = "request framing and unattributed projection"
    pieces.append((frame, frame, (), total - schemas - apportioned))
    # Apply the whole estimator's char→token rounding and density to cumulative positions;
    # adjacent differences telescope even when many small parts carry fractions of a token.
    previous, through, priced = 0, 0, []
    for kind, name, rows, chars in pieces:
        through += chars
        tokens = math.ceil(((through + 3) // 4) * density)
        priced.append((kind, name, rows, tokens - previous))
        previous = tokens
    return priced


def sends_local_copy(provider: str, base_url: str) -> bool:
    """Whether a request on this route goes out as a local server's copy (``llm_openai_compatible.local_server_route``):
    the estimator counts that copy, and a start walk keyed on it walks again only where it changes (#4620)."""
    from ouroboros.llm_openai_compatible import local_server_route

    return local_server_route({"provider": provider, "base_url": base_url})


class UncapturedStartToolShape(RuntimeError):
    """A fresh start walk (``context_input_selection.start_view``) requires a tool price input the task never
    observed."""


def start_schema_observer(schemas):
    """Record only the reference reads the text estimator actually makes; never use them to send or execute."""
    from ouroboros.tools.tool_discovery import schema_reader_for

    if schema_reader_for(schemas) is None:
        return None, {}
    observations = {}

    def for_tools(tools):
        reader = schema_reader_for(tools)
        if reader is None:
            return None

        def read(names):
            available = reader(names)
            observations.setdefault(tuple(sorted(names)), set()).add(tuple(sorted(available)))
            return available

        return read

    return for_tools, observations


@dataclass(frozen=True)
class StartToolPrice:
    """Evidence of the tool inputs a start priced, for its names (``ContextFitPlan.start_schema_names``) and a fresh
    start walk of its frame (``context_input_selection.start_view``); not a reusable catalog or a grant."""

    route: tuple[str, str, str]
    frames: tuple[tuple[bool, tuple[tuple[str, ...], tuple[str, ...]]], ...]
    references: Optional[tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]]

    @classmethod
    def observed(cls, route, api_surface, frames, observer, observations):
        return cls((str(route["model"] or ""), str(route["provider"] or ""), api_surface), tuple(frames.items()),
                   tuple(sorted((query, next(iter(answers))) for query, answers in observations.items()
                                if len(answers) == 1)) if observer else None)

    def matches(self, plan) -> bool:
        return self.route == (plan.model, plan.provider, plan.route_api_surface)


def counterfactual_start_shape(plan):
    """Price a fresh start of this plan's frame with the observed tool inputs, without consulting current tool
    availability."""
    from ouroboros.provider_models import tool_schema_limit

    schemas = json.loads(plan.start_tool_schemas_json)
    api_surface = getattr(plan, "route_api_surface", "")
    shape = {"ratio": float(plan.max_projection.calibration_ratio), "tool_schemas": schemas, "api_surface": api_surface,
             "standing_pins": getattr(plan, "start_standing_pins", None)}
    price = getattr(plan, "start_tool_price", None)
    same = price is not None and price.matches(plan)
    if price is None or price.references is not None:
        shape["schema_reference"] = captured_schema_reference((price.references or ()) if same else ())

    limit = tool_schema_limit(plan.model, use_local=plan.provider == "local")
    if (plan.start_nano_base is None and not plan.core.held_note_resume
            and ((price and price.frames) or (not same and limit is not None and len(schemas or ()) > limit))):
        shape["tool_frames"] = captured_tool_frames(schemas, dict(price.frames) if same else {})
    return shape


def captured_schema_reference(references):
    """Replay only the schema lookups priced by the original walk."""
    answers = dict(references)

    def read(names):
        if (key := tuple(sorted(names))) not in answers:
            raise UncapturedStartToolShape("the tool schema reference price was not captured")
        return set(answers[key])

    return lambda _tools: read


def captured_tool_frames(schemas, modes):
    """Replay capped tool lists with their own notice, without calling the live catalogue."""
    by_name = {row["function"]["name"]: row for row in schemas or ()}

    @cache
    def frame(nano):
        if nano not in modes:
            raise UncapturedStartToolShape("the tool ceiling frame for this route and mode was not captured")
        names, notices = modes[nano]
        return [by_name[name] for name in names], [{"role": "user", "content": text} for text in notices]

    return lambda mode: frame(mode == "nano")


def _frame_choices(tool_schemas, *, resident, nano_base, low_tools, nano_tools, tool_frames,
                   window_record, window_tokens, admitted, preferred, output_reserve, working_reserve_tokens,
                   standing_pins=None, charge_tool_schemas=True):
    """Resolve the frame's tool names and window. Price schema bytes only if this request can carry them."""
    from ouroboros.context_budget import context_mode_limits
    from ouroboros.tool_policy import passthrough_tool_schemas, select_tool_schemas

    names = [schema["function"]["name"] for schema in tool_schemas or []] if resident else nano_base

    @cache
    def tools_for(mode):
        if tool_frames:
            return passthrough_tool_schemas(tool_frames(mode)[0])
        alternative = nano_tools if mode == "nano" else low_tools if mode == "low" else None
        if alternative is not None:
            return passthrough_tool_schemas(alternative() if callable(alternative) else alternative)
        return select_tool_schemas(tool_schemas or [], context_mode=mode, schema_names=names,
                                   standing=resident or nano_base is None, standing_pins=standing_pins)

    @cache
    def limits(mode):
        target, reserve = context_mode_limits(mode, preferred, output_reserve,
                                             working_reserve_tokens=working_reserve_tokens)
        record = replace(window_record, reserve=reserve) if window_record else None
        window = ((record.admitted_equivalent if admitted else record.total_equivalent)
                  if record and record.usable is not None else window_tokens)
        return target, reserve, window, record

    if charge_tool_schemas:
        return tools_for, limits

    @cache
    def without_schema_bytes(mode):
        return replace(tools_for(mode), schemas=())  # keep chosen names for the memory reader's paths

    return without_schema_bytes, limits


def required_book_addition(plan: Any, mode: str) -> int:
    """What this task's directly required handbook adds to ``mode``'s view of ``plan``, its start note included
    (estimator tokens; 0 without a captured core). The window charges it; no target, memory or transcript narrowing
    is sized by it. A first request that cannot go out with it yields only maps for it (``section_floor.yield_for_book``)."""
    core = getattr(plan, "core", None)
    return 0 if core is None else core.required_book_tokens() + int(
        (plan.projection(mode).memory_facts or {}).get(BOOK_NOTE_KEY) or 0)


def _ordinary_rows(rows, placement):
    """Estimator copy: remove only the renderer's block and span from its leading system row."""
    from ouroboros.llm_messages import STABLE_PREFIX_BLOCKS_KEY

    system = placement.ordinary_system(rows[0]["content"])
    leading = {**rows[0], "content": system}
    if STABLE_PREFIX_BLOCKS_KEY in leading:
        leading[STABLE_PREFIX_BLOCKS_KEY] = max(1, len(system) - 1)
    return [leading, *rows[1:]]


def measured_book_placement(plan, mode, rows):
    """The coordinates belong to one rendered leading row, never to a matching user string.

    A caller may measure preview/engine rows rather than the plan's declared text
    transcript. Do not apply another layout's indices to those rows.
    """
    project = getattr(plan, "projection", None)
    shown = project(mode) if project is not None else None
    placement = getattr(shown, "book_placement", None)
    if placement is None or not rows or rows[0].get("role") != "system":
        return None
    if rows[0].get("content") != shown.system_message()["content"]:
        return None
    return placement


def rebind_request_sizes(plan, shown, mode, rows, tools, *, measured_input_tokens, reasoning_effort):
    """Ordinary input, signed preparation offset, legacy separate book debit (raw units)."""
    shape = dict(provider=plan.provider, reasoning_effort=reasoning_effort, base_url=plan.route_base_url,
                 api_surface=getattr(plan, "route_api_surface", ""))
    placement = shown.book_placement
    if placement is None or measured_input_tokens is not None:
        full = estimate_context_prompt_tokens(rows, tools, **shape)
    overhead = int(measured_input_tokens) - full if measured_input_tokens is not None else 0
    if placement is None:
        return full + overhead, overhead, required_book_addition(plan, mode)
    ordinary = estimate_context_prompt_tokens(_ordinary_rows(rows, placement), tools, **shape)
    return ordinary + overhead, overhead, 0


@dataclass(frozen=True)
class MainFitMeasurement:
    route_fp: str
    round_id: str
    profile: ContextProfile
    rendered_mode: Literal["max", "low", "nano"]
    # Anchored: the accepted input carried to this transcript, U + (P' - P) * U / B (``InputAnchor.measure``);
    # otherwise raw_input_tokens at measurement_density (a refusal's, a fresh witness's or cold; 1 on an estimator window).
    estimated_input_tokens: int
    response_reserve_tokens: int  # the mode's reply floor, raised by any declared working reserve
    target_total_tokens: Optional[int]
    capacity_total_tokens: Optional[int]
    measurement_basis: MeasurementBasis
    measurement_density: float
    target_deficit_tokens: Optional[int]
    capacity_deficit_tokens: Optional[int]
    reclaim_goal_tokens: int
    # Low-water margin the goal carries ABOVE the deficit (0 without a deficit):
    # the pass is deficit-triggered but sized to land below the boundary.
    low_water_margin_tokens: int = 0
    raw_input_tokens: int = 0  # P': the fit estimator's count of this transcript (images at the proxy), no density
    # The reply allowance Main PLANS for this candidate (``context_budget.reply_allowance_tokens``);
    # the send finalizer computes the sent value on the sealed candidate with the same rule.
    reply_allowance_tokens: int = 0
    # Provenance of the estimate (``InputAnchor``): the provider-reported input of the last request this
    # model accepted in this conversation and its round, or None before this task has an anchor.
    anchor_input_tokens: Optional[int] = None
    anchor_round: Optional[int] = None
    anchor_rewritten: bool = False
    # Accepted input is a lower bound; a measured retention limit remains independent.
    accepted_input_tokens: Optional[int] = None
    window_reading_tokens: Optional[int] = None
    view_kind: str = ""
    window_witness_bound: bool = False
    window_observation_fp: str = ""
    window: Dict[str, Any] = field(default_factory=dict)
    # What a directly required handbook adds to this candidate, its start note included (density applied): it
    # counts against the window, while nothing automatic narrows or shrinks for it and no owner target sizes it.
    required_book_tokens: int = 0
    preferred_mode: str = ""  # the plan's owner mode at this measurement
    mode_cause: str = ""  # why ``rendered_mode`` is lower than it (``mode_cause``); "" when it is not
    # Low's missed target: the start's request with no memory at all, reply reserve included (``floor.no_memory_tokens``).
    no_memory_tokens: Optional[int] = None
    window_boundary_tokens: Optional[int] = None
    requested_load_window: Optional[int] = None
    target_input_tokens: Optional[int] = None
    window_record: InitVar[Optional[WindowRecord]] = None  # carried only to the actual admission predicate

    reprojection_anchor: InitVar[Optional[InputAnchor]] = None  # only if this round used it to price the input

    def __post_init__(self, window_record, reprojection_anchor):
        if window_record is not None:
            object.__setattr__(self, "window_record", window_record)
        if reprojection_anchor is not None:
            object.__setattr__(self, "reprojection_anchor", reprojection_anchor)

    @property
    def raised_reply_tokens(self) -> int:
        """The planned reply when a proven ceiling raised it past the reserve (the round asks for it there), else 0."""
        from ouroboros.context_budget import MAIN_REPLY_RESERVE_TOKENS

        return self.reply_allowance_tokens if self.reply_allowance_tokens > MAIN_REPLY_RESERVE_TOKENS else 0

    @property
    def probes_reply_reservation(self) -> bool:
        """This request goes out inside the reply reservation of a stated total nothing has proved, measured on a
        request this route answered: only the favourable reading (``WindowRecord.admitted``) admits it, so the
        provider's size refusal of it is that reading's answer, whatever its words (owner 30.09: the host sends once
        and records the provider's answer). A proved total and an input limit have no such band."""
        usable, admitted = self.window.get("usable"), self.window.get("admitted")
        return bool(self.anchor_input_tokens is not None and usable is not None and admitted is not None
                    and usable < self.estimated_input_tokens <= admitted)

    @property
    def reprojection_input_tokens(self) -> Optional[int]:
        """Carry the exact prepared estimate for either view, never a float inverse of rounded usage."""
        anchor = self.reprojection_anchor
        return anchor.view_terms(self.raw_input_tokens)[1] if anchor is not None else None


@dataclass(frozen=True)
class MainFitDisposition:
    measurement: MainFitMeasurement
    action: Literal["send", "send_target_miss"]
    automatic_pass_used: bool
    predicted_capacity_miss: bool


def reclaim_low_water_margin(
    target_total_tokens: Optional[int], capacity_total_tokens: Optional[int],
) -> int:
    """Tokens a reclaim pass lands BELOW the binding boundary: ceil(boundary / divisor).

    The boundary is the smaller known positive one of owner target T and route
    capacity W; 0 when neither is known. The divisor is read at call time so
    the SSOT constant stays the one place to change it.
    """
    from ouroboros.context_budget import RECLAIM_LOW_WATER_DIVISOR

    known = [int(value) for value in (target_total_tokens, capacity_total_tokens)
             if value is not None and int(value) > 0]
    return int(math.ceil(min(known) / RECLAIM_LOW_WATER_DIVISOR)) if known else 0


def room_fact(measurement, components, *, source="", memory=""):
    """Passive measured room, before this facts row; usable by either actor driver."""
    from ouroboros.context_budget import bound_host_row
    from ouroboros.context_view_facts import largest_parts_text
    window = measurement['capacity_total_tokens']
    reserve, used = measurement['response_reserve_tokens'], measurement['estimated_input_tokens']
    free = window - reserve - used if window is not None else 'unknown'
    memory = f" | {memory} |" if memory else ""
    largest = largest_parts_text(components)
    return bound_host_row('ouroboros_context_facts', (
        f"[CONTEXT_FACTS] Fresh view before this facts row: window {window if window is not None else 'unknown'}; "
        f"reply/working reserve {reserve}; input ~{used}; free ~{free}. Largest residents: {largest}.{memory}{source}"))


def measure_main_fit(
    plan: ContextFitPlan,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]],
    *,
    profile: ContextProfile,
    rendered_mode: Literal["max", "low", "nano"],
    round_id: str,
    automatic_pass_used: bool = False,
    reasoning_effort: str = "",
    anchor: Optional[InputAnchor] = None,
    accepted_input_tokens: Optional[int] = None,
    refused_density: Optional[float] = None,
) -> MainFitDisposition:
    """Measure one sealed Main candidate against owner target T and route W.

    The estimate is this conversation's own: ``anchor`` (``context_anchor.main_input_anchor``) carries the last
    accepted request's input forward (``InputAnchor.measure``); while a size refusal's passes, and a renewal after
    them, size that refusal, its own ``refused_density`` (``context_anchor.refused_request_density``, never
    recorded) does instead. Without either, a fresh exact-route witness
    of comparable input size calibrates it; absent that, it stays cold. Estimator windows
    always use the raw estimate. Acceptance raises a disproved stated limit,
    never a measured retention limit. The deficits,
    the reclaim goal (deficit + ``reclaim_low_water_margin``) and the reply allowance are facts for
    the round and recovery. A known window with no tool-result room starts the same refusal
    passes before sending (owner revision, 20 October 2026); an unknown window never does.
    Owner-selected Low's 250K target is input-only (``min(250K, usable)`` when the window is known,
    else 250K) and purely economic (never sets an automatic reclaim goal). Nano's target and
    physical capacity count the mode's reply floor or larger working reserve; the reply the
    candidate actually gets is ``reply_allowance_tokens``. Recorded target facts compare the whole
    candidate; reclaim goal, reply and tool delivery size without a directly required handbook.
    """
    from ouroboros.capability_evidence import is_known
    from ouroboros.context_anchor import admission_price
    from ouroboros.context_budget import (
        OWNER_LOW_TARGET_TOKENS, OWNER_NANO_TARGET_TOKENS, context_mode_limits, main_reply_ceiling, main_reply_may_grow,
        reply_allowance_tokens,
    )

    shape = dict(provider=plan.provider, reasoning_effort=reasoning_effort,
                 base_url=getattr(plan, "route_base_url", ""), api_surface=getattr(plan, "route_api_surface", ""))
    raw_input = estimate_context_prompt_tokens(messages, tools, **shape)
    price, density, basis, used = admission_price(plan, raw_input, anchor=anchor, refused_density=refused_density,
                                                  reasoning_effort=reasoning_effort)
    anchored = used is not None
    estimated_input = price(raw_input)
    ceiling = int(plan.output_reserve_tokens or 0)
    nano = profile.endswith("_nano")
    reserve_args = ({"working_reserve_tokens": plan.working_reserve_tokens}
                    if plan.working_reserve_tokens is not None else {})
    reserve = context_mode_limits("nano" if nano else "max", plan.preferred_mode, ceiling, **reserve_args)[1]
    total = estimated_input + reserve
    target = (OWNER_NANO_TARGET_TOKENS if profile == "owner_nano"
              else OWNER_LOW_TARGET_TOKENS if profile == "owner_low" else None)
    from ouroboros.context_window import resolve_window

    reading = int(plan.window_tokens or 0) if is_known(plan, require_fresh=True) else None
    current = resolve_window(plan, reserve, bound=plan.window_witness_bound,
                             accepted_input_tokens=accepted_input_tokens)
    # A round measures a request that exists: its capacity is the admitted line (``WindowRecord.admitted``) in the
    # frame of consumers which subtract R, so the check, tool delivery, the passes and the facts line read one number.
    capacity = current.admitted_equivalent if current.admitted is not None else None
    if capacity is None:
        reading = None
    placement = measured_book_placement(plan, rendered_mode, messages)
    if placement is None:
        raw_book = required_book_addition(plan, rendered_mode)
        book = math.ceil(raw_book * density)
    else:
        ordinary = estimate_context_prompt_tokens(_ordinary_rows(messages, placement), tools, **shape)
        raw_book = raw_input - ordinary
        book = estimated_input - price(ordinary)
    # A directly required handbook keeps the reply the same candidate without it gets (Nano's is the only elastic one):
    # a known window holds both or its deficit says so; nothing here shrinks for the book (owner 1.11.2026).
    # Past the reserve the reply is planned only on the plan's own proof (``main_reply_ceiling``), as the send asks.
    hinted = bool(getattr(plan, "first_contact", "") and getattr(plan, "first_contact_normal", None) is not None)
    proof = current.output.tokens if current.output is not None and current.output.source != "legacy_owner_ceiling" and (
        main_reply_may_grow(required_book_tokens=book, hinted_start=hinted, measurement_basis=basis, nano=nano)) else 0
    from ouroboros.context_budget import NATIVE_REPLY_PROVIDERS

    raised = main_reply_ceiling(ceiling, proof, current.total is not None, owner=plan.provider not in NATIVE_REPLY_PROVIDERS
                                and current.output is not None and current.output.source == "owner_ack")
    if raised > ceiling and plan.provider == "local":  # the local send keeps a quarter of its serving window
        from ouroboros.llm_local import local_context_limits
        raised = max(ceiling, local_context_limits(raised)[1])
    reply = reply_allowance_tokens(caller_max_tokens=raised,
        nano=nano, owner_nano=profile == "owner_nano", input_tokens=estimated_input - book,
        raw_input_tokens=raw_input - raw_book, window_tokens=capacity, window_record=current,
        cold_estimate=(basis == "cold_estimate"))
    target_input = (min(OWNER_LOW_TARGET_TOKENS, current.usable) if current.usable is not None else OWNER_LOW_TARGET_TOKENS
                    ) if profile == "owner_low" else None
    target_deficit = (max(0, estimated_input - target_input) if target_input is not None
                      else max(0, total - target) if target is not None else None)
    physical_input = current.input_room(reply if book else 0, under_way=True)
    capacity_deficit = max(0, estimated_input - physical_input) if physical_input is not None else None
    economic_deficit = None if target_deficit is None or profile == "owner_low" else max(0, target_deficit - book)
    ordinary_capacity_deficit = None if capacity is None else max(0, total - book - capacity)
    deficit = max([v for v in (economic_deficit, ordinary_capacity_deficit) if v is not None] or [0])
    margin = reclaim_low_water_margin(target, current.boundary) if deficit > 0 else 0
    goal = deficit + margin
    from ouroboros.context_view_facts import window_projection
    measurement = MainFitMeasurement(
        reprojection_anchor=anchor if anchored else None,
        window=window_projection(current, under_way=True),
        view_kind=plan.view_kind,
        requested_load_window=getattr(plan, "requested_load_window", None),
        target_input_tokens=target_input,
        route_fp=str(plan.route_fp or ""),
        round_id=str(round_id or ""),
        profile=profile,
        rendered_mode=rendered_mode,
        estimated_input_tokens=estimated_input,
        response_reserve_tokens=reserve,
        target_total_tokens=target,
        capacity_total_tokens=capacity,
        measurement_basis=basis,
        measurement_density=density,
        target_deficit_tokens=target_deficit,
        capacity_deficit_tokens=capacity_deficit,
        reclaim_goal_tokens=goal,
        low_water_margin_tokens=margin,
        raw_input_tokens=raw_input,
        reply_allowance_tokens=reply,
        anchor_input_tokens=anchor.input_tokens if anchor is not None else None,
        anchor_round=anchor.round if anchor is not None else None,
        anchor_rewritten=bool(anchor is not None and anchor.rewritten),
        accepted_input_tokens=accepted_input_tokens,
        window_reading_tokens=reading,
        window_witness_bound=plan.window_witness_bound,
        window_observation_fp=current.route_fp,
        required_book_tokens=book, preferred_mode=str(plan.preferred_mode or ""), mode_cause=mode_cause(plan, rendered_mode),
        no_memory_tokens=_no_memory_tokens(plan, rendered_mode), window_boundary_tokens=current.boundary, window_record=current,
    )
    action: Literal["send", "send_target_miss"] = (
        "send_target_miss" if target_deficit and target_deficit > 0 else "send")
    return MainFitDisposition(
        measurement=measurement,
        action=action,
        automatic_pass_used=bool(automatic_pass_used),
        predicted_capacity_miss=bool(capacity_deficit and capacity_deficit > 0),
    )


def _no_memory_tokens(plan: Any, rendered_mode: str) -> Optional[int]:
    """The start's own receipt of a missed Low target: what the request took with no memory (``memory_floor``)."""
    projection = getattr(plan, "projection", None)
    if not callable(projection):
        return None
    value = ((getattr(projection(rendered_mode), "memory_facts", None) or {}).get("floor") or {}).get("no_memory_tokens")
    return int(value) if isinstance(value, int) and not isinstance(value, bool) else None


def measure_main_context_view(plan, messages, schemas, mode, effort, round_id, usage=None) -> dict:
    """Measure an authored candidate without changing Main's dispatch policy.

    Predictions inform the next ordinary reclaim/send; neither capacity nor
    economy estimates veto a useful authored view. No route probe or model runs.
    ``usage`` (the task's) supplies this conversation's own anchor; a candidate
    view is a rewrite, so its estimate is labelled as one.
    """
    from ouroboros.context_anchor import main_input_anchor
    from ouroboros.loop_llm_call import MAIN_LOOP_MAX_TOKENS

    if plan is None:
        return {"accepted": True, "strict_bound_proven": False,
                "estimated_input_tokens": estimate_context_prompt_tokens(messages, schemas, reasoning_effort=effort),
                "response_reserve_tokens": MAIN_LOOP_MAX_TOKENS, "capacity_total_tokens": None,
                "measurement_basis": "cold_estimate", "reason": "main_route_capacity_unknown"}
    anchor, accepted = main_input_anchor(usage, plan)
    disposition = measure_main_fit(
        plan, messages, schemas, profile=main_context_profile(plan, mode),
        rendered_mode=mode, round_id=round_id, reasoning_effort=effort,
        anchor=anchor, accepted_input_tokens=accepted,
    )
    return {"accepted": True, "strict_bound_proven": False,
            "predicted_capacity_miss": disposition.predicted_capacity_miss,
            **asdict(disposition.measurement)}


def mode_cause(plan: Any, rendered_mode: str) -> str:
    """Why a candidate renders below the plan's owner mode, from the plan's own facts: ``""`` when it does not; the
    start's own mode carries the start's cause (``ContextFitPlan.start``, ``memory_floor.start_cause``: ``memory``,
    ``request``, ``route`` or ``window``), which no reprojection or route rebind replaces. A first-send fold
    or an unmeasured Max is not a physical reason; a first send its connection's recorded refusal lowered is ``window``. Any other lower mode, or a start lowered by no mode switch,
    is ``after_start`` (taken by the task after its start). A restored task whose start
    was not carried (``context_fit.UNKNOWN_START``) names no cause: ``""`` beside a lower mode is unknown."""
    from ouroboros.memory_floor import start_cause

    if rendered_mode == str(getattr(plan, "preferred_mode", "") or "") or not hasattr(plan, "projection"):
        return ""
    started, cause = getattr(plan, "start", None) or ("", "")
    if started == "unknown":  # a restore whose continuation did not carry the start: why it is lower is unknown
        return ""
    if not started:  # a plan no start fit built: its current selection and that projection's facts
        started = str(getattr(plan, "initial_mode", "") or "")
        cause = start_cause(plan.projection(started).memory_facts) if started else ""
    if rendered_mode == started and cause in FIRST_CONTACT_START.values():
        return "window" if cause == FIRST_CONTACT_START["maps"] else ""  # lowered by a recorded refusal: Max did not fit
    cause = "" if cause == "unmeasured" else cause
    return cause if rendered_mode == started and cause else "after_start"


def _physical_context_for_fit(disposition: MainFitDisposition, plan: Any = None) -> PhysicalAttemptContext:
    """Carry the measured candidate's facts to the physical attempt; dispatch still binds the actual scope, and an
    OpenAI plan's API, the one this measurement priced, is compared with the actual send in ``loop_routes.first_contact_guard``."""
    from ouroboros.provider_models import OPENAI_API_SURFACES
    from ouroboros.usage_accounting import PhysicalAttemptContext

    measurement = disposition.measurement
    surface = getattr(plan, "route_api_surface", "") or "chat_completions"  # never chosen: the Chat it always ran
    projection_for = getattr(plan, "projection", None)
    projection = projection_for(measurement.rendered_mode) if callable(projection_for) else None
    return PhysicalAttemptContext(
        view_kind=measurement.view_kind,
        profile=measurement.profile,
        rendered_mode=measurement.rendered_mode,
        measurement_basis=measurement.measurement_basis,
        route_fp=measurement.route_fp,
        round_id=measurement.round_id,
        target_total_tokens=measurement.target_total_tokens,
        capacity_total_tokens=measurement.capacity_total_tokens,
        context_target_miss=disposition.action == "send_target_miss",
        automatic_pass_used=disposition.automatic_pass_used,
        measurement_density=measurement.measurement_density,
        response_reserve_tokens=measurement.response_reserve_tokens,
        window_witness_bound=getattr(measurement, "window_witness_bound", False),
        window_observation_fp=measurement.window_observation_fp,
        requested_load_window=getattr(measurement, "requested_load_window", None),
        target_input_tokens=getattr(measurement, "target_input_tokens", None),
        required_book_tokens=measurement.required_book_tokens, preferred_mode=measurement.preferred_mode,
        mode_cause=measurement.mode_cause, no_memory_tokens=measurement.no_memory_tokens,
        window_boundary_tokens=measurement.window_boundary_tokens,
        window_record=getattr(measurement, "window_record", None),
        base_prompt_source=getattr(getattr(plan, "core", None), "base_prompt_source", None),
        bible_source=getattr(getattr(plan, "core", None), "bible_source", None),
        assembly_witnesses=getattr(projection, "assembly_witnesses", ()),
        first_contact_plan=((plan.first_contact, plan.first_contact_normal is not None)
                            if getattr(plan, "first_contact", "") else None),
        planned_api_surface=(OPENAI_API_SURFACES.get(surface, surface)
                             if str(getattr(plan, "provider", "") or "") == "openai" else ""),
    )
