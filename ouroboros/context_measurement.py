"""Measurement of a sealed Main request in its route's units and working room.

Captured-context projection stays in context_fit. This leaf owns the shared wire
estimate and the resulting round facts, deficits and reply allowance. The public
context_fit names stay available.
"""
from __future__ import annotations

import json
import math
from dataclasses import InitVar, dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Tuple

from ouroboros.context_timing import calibration, counted
from ouroboros.utils import estimate_tokens

if TYPE_CHECKING:
    from ouroboros.context_anchor import InputAnchor
    from ouroboros.context_fit import ContextFitPlan
    from ouroboros.context_window import WindowRecord
    from ouroboros.physical_attempt_context import PhysicalAttemptContext

ContextProfile = Literal["owner_max", "owner_low", "owner_nano", "task_local_low", "task_local_nano"]
MeasurementBasis = Literal["fresh_route_usage", "fresh_model_usage", "refused_input", "cold_estimate"]
#: A view receipt's estimator tokens of the start note a directly required handbook brings (``context_fit``).
BOOK_NOTE_KEY = "required_book_note_tokens"
FIRST_CONTACT_START = {True: "first_contact", "maps": "first_contact_maps"}  # not a physical mode cause


def _compact_json(value: Any) -> str:
    """The request estimator's one serialization (``estimate_context_prompt_tokens``): compact, keys sorted."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _custom_ladder(provider: str, reasoning_effort: str) -> bool:
    """Whether a send on ``provider`` at ``reasoning_effort`` may take direct OpenAI reasoning's custom ladder."""
    return (str(provider or "").strip().lower() == "openai"
            and str(reasoning_effort or "").strip().lower() not in {"", "none"})


def effort_lengthens_request(provider: str, before: str, after: str) -> bool:
    """Whether a send's move from effort ``before`` to ``after`` can lengthen the request a fit priced: only opening
    the custom ladder adds a shape beside the canonical one (``_request_shapes``); any other move keeps or drops it."""
    return _custom_ladder(provider, after) and not _custom_ladder(provider, before)


def _request_shapes(messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]], provider: str,
                    reasoning_effort: str) -> Tuple[Tuple[Any, Any], ...]:
    """Every ``(messages, tools)`` shape this route may send: direct OpenAI reasoning adds its custom ladder.
    Other routes read canonical data without borrowing the public helper's owned deep copies."""
    if _custom_ladder(provider, reasoning_effort):
        from ouroboros.openai_chat_dispatch import direct_openai_context_projections

        return direct_openai_context_projections(messages, tools, provider=provider, reasoning_effort=reasoning_effort)
    return ((messages, [dict(item) for item in tools or []]),)


def tool_schema_tokens(tools: Optional[List[Dict[str, Any]]], *, provider: str = "", reasoning_effort: str = "") -> int:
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
    return max(estimate_tokens(_compact_json(shape)) for _rows, shape in _request_shapes([], tools, provider, reasoning_effort))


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


#: The built-in lane's usage model (``llm_local``): the bucket its settled witnesses take (``observe_token_density``).
#: A local route still carries the configured cloud model's name, whose bucket a review or Claudexor Main reads.
LOCAL_DENSITY_MODEL = "local-model"
#: The views whose density this branch leaves exactly as the development branch reads and files it (owner 02.12, Astra
#: r19-r21): an own wake. No local-lane bucket (``density_model``), no cold sample (``cold_start_witness``) and no
#: local-route exclusion (``capability_evidence._main_density_witnesses``): its witnesses go under the configured
#: model's name, and are read there by route, then by that model's bucket, then its family estimate.
TARGET_DENSITY_VIEWS = frozenset({"own_wake"})


def density_model(provider: Any, model: Any, view_kind: Any = "") -> str:
    """The witness bucket a route's density is recorded and resolved in: the local lane's own, else the model's; a
    ``TARGET_DENSITY_VIEWS`` view's is always the model's (Astra r20: a cold local wake under a Claude name priced
    its start at 1.0 and sent nothing where 4 / 2.7 sends the pointer; r21: one filed in the lane's was lost)."""
    local = str(provider or "") == "local" and view_kind not in TARGET_DENSITY_VIEWS
    return LOCAL_DENSITY_MODEL if local else str(model or "")


def local_twin_fps(model: Any) -> frozenset:
    """The fingerprints a local Main serving under ``model``'s name, or under the configured Main's, has, as
    ``_active_main_route`` builds that route: provider ``local``, the name, its capability endpoint, no options. An
    older release filed their density in that name's bucket; the lane's own row beside one may be gone (r6). Each name
    bare and with its " (local)" suffix, with its endpoint and without one (another connection setting since)."""
    from ouroboros.capability_evidence import route_fingerprint
    from ouroboros.provider_models import capability_base_url
    from ouroboros.settings_integrity import runtime_setting

    try:
        configured = str(runtime_setting("OUROBOROS_MODEL", "") or "").strip()
    except Exception:  # an unreadable settings view: the asked name's alone
        configured = ""
    fps = set()
    for name in {str(model or "").strip(), configured} - {""}:
        for spelled in (name.removesuffix(" (local)"), name.removesuffix(" (local)") + " (local)"):
            try:
                endpoints = {"", capability_base_url(spelled)}
            except Exception:  # an unreadable connection: the fingerprint without an endpoint
                endpoints = {""}
            fps |= {route_fingerprint(provider="local", base_url=url, model=spelled) for url in endpoints}
    return frozenset(fps)


def local_route_fps(store: Dict[str, Any], model_id: Any) -> frozenset:
    """Local routes' fingerprints: those the built-in lane's own bucket holds and a local Main's under ``model_id``'s
    or the configured name (``local_twin_fps``). Their rows that an older release filed under the configured cloud or
    Claudexor model's name measured the local tokenizer, never that model's, with or without the lane's row beside."""
    entry = store.get(LOCAL_DENSITY_MODEL)
    return local_twin_fps(model_id) | frozenset(str(pair.get("route_fp")) for pair in (
        entry.get("pairs") or [] if isinstance(entry, dict) else []) if isinstance(pair, dict) and pair.get("route_fp"))


def cold_start_witness(root: Any, route_fp: str, model: str, view_kind: str, local: Any = None,
                       sendable: Optional[int] = None) -> str:
    """The witness bucket a start resolves ``route_fp`` in, after a cold local start's one count of what it sends.

    ``local`` is a start's ``(route, forms, usable)``: ``forms.rows(mode, texts)`` renders its uncut request in a
    mode (``texts``: the story and room the memory view stands in, one-letter markers without), ``forms.schemas(mode)``
    its tools, ``forms.core`` its capture, ``forms.preferred`` and ``forms.effort`` its mode and effort; ``sendable``
    the size the start's density then multiplies. A local route's density is the built-in lane's own, never the
    configured cloud model's. With no fresh witness at that size the instance counts, once and without generating
    (a busy slot or a server that cannot count leaves the start cold, as before), the frame the walk will send: the
    preferred mode, or the next lower one whose request without memory the window holds, with its story and room up
    to ``sendable`` (chars/4 under-counts Cyrillic, code and JSON; owner 15.11 and 28.11: the minimum Nano view is
    priced by an exact count on this computer). The count becomes the route's ordinary witness at that size. Nothing
    is asked for a request with images (the server counts their placeholders), for one too small to be recorded or
    too small for the resolver to compare with ``sendable``, or while the server's slot is busy or an owner's
    limit of zero or less leaves no queue to wait in. The sample it renders and counts is advice beside the build,
    whose walk renders the same story and room again by design: its work stands in the build's receipt as
    calibration (``context_timing.calibration``), never read there as work done again (``context_health``). An own
    wake asks nothing: it plans on the density its route has accumulated, else its model's estimate (``density_model``;
    owner 02.12; Astra r19: a sample's density priced the wake's whole request of another make-up)."""
    route, forms, usable = local or ({}, None, None)
    if str((route or {}).get("provider") or "") != "local" or view_kind in TARGET_DENSITY_VIEWS:
        return density_model((route or {}).get("provider"), model, view_kind)
    try:
        with calibration():
            _count_cold_start(root, route_fp, view_kind, forms, usable, sendable)
    except Exception:  # a count is advice: the start keeps its estimate
        pass
    return LOCAL_DENSITY_MODEL


def _count_cold_start(root, route_fp, view_kind, forms, usable, sendable) -> None:
    from ouroboros.capability_evidence import (
        _TOKEN_DENSITY_MIN_CHARS, LOCAL_START_SOURCE, MAIN_DENSITY_BASIS, record_token_density,
        resolve_main_token_density,
    )

    if not route_fp or forms is None or not sendable or sendable * 4 < _TOKEN_DENSITY_MIN_CHARS:
        return  # an observation this small is never recorded, so every start would ask again
    resolved = resolve_main_token_density(root, route_fp, LOCAL_DENSITY_MODEL, estimate_tokens=sendable,
                                          view_kind=view_kind)
    if resolved[1] != "cold_estimate":
        return  # warm at the size the start consumes
    shown = []

    def sample():  # rendered once the slot is held (Astra r13): a busy server's start renders no story or room for it
        shown.append(_cold_start_sample(forms, usable, sendable) or (None, None, 0))
        rows, schemas, chars = shown[0]
        if rows is None or messages_carry_native_images(rows) or chars < _TOKEN_DENSITY_MIN_CHARS:
            return None
        if not sendable / 2 <= (chars + 3) // 4 <= sendable * 2:
            return None  # a witness the resolver could not compare at ``sendable`` would be asked for on every start
        return rows, schemas

    exact = _instance_count(sample, None, effort=forms.effort)  # its schemas are the sample's, rendered with it
    if exact > 0:  # ``covers``: an older witness of another size keeps no newer one out
        record_token_density(root, LOCAL_DENSITY_MODEL, prompt_chars=(shown[0][2] + 3) // 4 * 4, prompt_tokens=exact,
                             source=LOCAL_START_SOURCE, route_fp=route_fp, basis=MAIN_DENSITY_BASIS,
                             view_kind=view_kind, covers=int(sendable))


def _cold_start_sample(forms, usable, sendable):
    """``(rows, schemas, chars)``: the highest mode from the preferred whose request without memory ``usable`` holds
    (a book it cannot send is never counted), its story and room rendered up to ``sendable``; None when none fits."""
    modes = ("max", "low", "nano")
    for mode in modes[modes.index(forms.preferred) if forms.preferred in modes else 0:]:
        schemas = forms.schemas(mode)
        frame = estimate_context_prompt_tokens(forms.rows(mode, ("", "")), schemas, provider="local",
                                               reasoning_effort=forms.effort, chars=True)
        if usable is None or (frame + 3) // 4 <= usable:
            break
    else:
        return None
    story, room = "", ""
    budget = int(sendable) * 4 - frame
    if budget > 0 and getattr(forms.core, "memory_view_json", ""):
        from ouroboros.memory_view import render_room, render_story, snapshot_from_json

        snapshot = snapshot_from_json(forms.core.memory_view_json)
        room = render_room(snapshot)[:budget]  # the marks and the room first, then the story
        story = render_story(snapshot)[:max(0, budget - len(room))]
    rows = forms.rows(mode, (story, room))
    return rows, schemas, estimate_context_prompt_tokens(rows, schemas, provider="local",
                                                         reasoning_effort=forms.effort, chars=True)


def _instance_count(rows, schemas=None, *, effort: str = "") -> int:
    """The serving instance's exact count of these rows, or 0. ``rows`` may instead render them (None: nothing to
    count), or ``(rows, schemas)`` where no ``schemas`` are given, once the slot is held, so nothing is rendered for a
    count that cannot open; the count goes to the port of the slot it holds (Astra r13). The helper price a count
    outside a Main attempt binds stays in its own context copy (``llm_helper_window._PRICED``); the server's slot, an
    owner's finite one or the one it computes with none chosen, is tried once before anything is rendered, never
    waited for, and held through the count (Astra r12), and an owner's limit of zero or less has no queue to try, so
    no count opens beside a generation and its timeout. The count prepares and seals its own candidate as a send
    does, at the start's ``effort``, so effort ``none``'s template switch is counted as it is sent (Astra r14: 71 808
    planned, 71 810 sent on Qwen's template): the lane's estimates of it stand in the build's work receipt as
    calibration (``context_timing.calibration``)."""
    import contextvars

    from ouroboros.context_budget import LocalContextTooLargeError
    from ouroboros.llm import LLMClient
    from ouroboros.loop_llm_call import MAIN_LOOP_MAX_TOKENS
    from ouroboros.model_concurrency import _attempt_measurement_slot, _chosen_cap, built_in_route
    from ouroboros.send_clock import MainSendClock

    def count(sent, schemas) -> int:
        with calibration(), MainSendClock(None).bound():  # a planning count stamps no clock line of a Main call
            target, _candidate = LLMClient()._prepared_local_candidate(sent, schemas, MAIN_LOOP_MAX_TOKENS, "auto",
                                                                       None, effort, held=True, base_url=queue["base_url"])
        measured = target.get("local_input_measurement") or {}
        return int(measured.get("input_tokens") or 0) if measured.get("input_is_exact") else 0

    cap, queue = _chosen_cap(), built_in_route()  # the queue its generations stand in
    held = _attempt_measurement_slot(queue["usage_model"], queue) if cap is None or cap > 0 else None
    if held is None:  # busy, or no queue at all: a generation may hold the server
        return 0
    try:
        sent = rows() if callable(rows) else rows
        if schemas is None and sent is not None:  # a renderer that knows its schemas once it rendered
            sent, schemas = sent
        return 0 if sent is None else contextvars.copy_context().run(count, sent, schemas)
    except LocalContextTooLargeError as refused:  # an uncut request over the window was still counted exactly
        return int((refused.refused_candidate or {}).get("input_tokens") or 0)
    finally:
        if held is not None:
            held.close()


def exact_view_fits(view, schemas, usable: Optional[int], start: Any) -> bool:
    """Whether the serving instance's exact count of a minimum view an estimate refused (``rescued_start``) is within
    ``usable``, before the round's own lines its send adds and counts. ``view`` renders that view's request rows only
    once its count can open: a busy slot or no queue walks nothing. ``start`` (the start's request forms) holds the one
    such count a start asks: the same rows again reuse it, other rows are not counted. Images, a busy slot, a server
    that cannot count, or a count that raises (advice, as ``cold_start_witness``'s) leave the refusal standing; the
    view's own error is the start's, as before."""
    asked, shown, failed = getattr(start, "exact_view", None), [], []
    if usable is None:
        return False
    if asked is not None:  # the start's one count: the same rows again reuse it
        if view() != asked[0]:
            return False
    else:
        def rows():
            try:
                shown.append(view())
            except Exception as error:  # raised again below, outside the count's advice
                failed.append(error)
                return None
            return None if messages_carry_native_images(shown[0]) else shown[0]

        try:
            counted = _instance_count(rows, schemas, effort=getattr(start, "effort", ""))  # the send's effort (r15)
        except Exception:  # a count is advice: the refusal stands
            counted = 0
        if failed:
            raise failed[0]
        if not shown:
            return False
        asked = start.exact_view = (shown[0], counted)
    return 0 < asked[1] <= usable  # the one rule, the first count's and its reuse alike (Opus r12, A2)


def estimate_context_prompt_tokens(
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    *,
    provider: str = "",
    reasoning_effort: str = "",
    chars: bool = False,
    base_url: str = "",
) -> int:
    """Estimate the complete inspectable context shape with bounded images (``chars``: its JSON characters).

    A local server (``llm_openai_compatible.local_server_route`` of ``provider`` and ``base_url``, the sender's
    own predicate) is sent a declared leading system message as one system message and a notice opening the task,
    that system message as one string on the person's own server (``llm_openai_compatible.project_route_system``,
    the sender's own copy), and is priced so; any other route, a compatible one whose address is not given
    included, is priced as it is sent, without the notice."""
    from ouroboros.anthropic_native_custody import (
        context_custody_proxy,
        custody_private_key,
    )
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, HOST_TEXT_SHA_KEY, ROW_ONLY_HOST_KEYS, IMAGE_BLOCK_CHAR_EQUIVALENT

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
        # Descend through chat content and the two realtime event envelopes. Function arguments,
        # tool schemas and other JSON are opaque even when their keys resemble an image block.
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

    from ouroboros.review_history_view import REVIEW_HISTORY_MESSAGE_KEY, REVIEW_CONTEXT_INDEX_KEY
    from ouroboros.tool_result_record import TOOL_RESULT_RECORD_KEY

    from ouroboros.llm_messages import DISPLAY_KEY, HOST_ONLY_MESSAGE_KEYS, STABLE_PREFIX_BLOCKS_KEY

    # These top-level host receipts remain canonical but are absent from sends (the leading system message's stable
    # block count included: every send copy pops it, so the density witness never counted it).
    # Do not strip same-named keys inside native payloads or user/tool arguments.
    hidden = {HOST_CONTEXT_KIND_KEY, HOST_TEXT_SHA_KEY, *ROW_ONLY_HOST_KEYS, REVIEW_HISTORY_MESSAGE_KEY, REVIEW_CONTEXT_INDEX_KEY,
              TOOL_RESULT_RECORD_KEY, STABLE_PREFIX_BLOCKS_KEY, DISPLAY_KEY}

    def visible(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        rows = [{key: value for key, value in message.items() if key not in hidden} for message in rows]
        return [{**message, "content": [
            {key: value for key, value in block.items() if key not in HOST_ONLY_MESSAGE_KEYS}
            if isinstance(block, dict) else block for block in message["content"]]}
            if isinstance(message.get("content"), list) else message for message in rows]

    def serialized(projected_messages: Any, projected_tools: Any) -> str:
        text = _compact_json({"messages": project(projected_messages, envelope=True), "tools": projected_tools})
        counted("request_serializations", key=hash(text))
        return text

    shapes = _request_shapes(visible(messages), tools, provider, reasoning_effort)
    if sends_local_copy(provider, base_url):  # from the declarations visible() drops
        from ouroboros.llm_openai_compatible import project_route_system

        local = project_route_system({"provider": provider, "base_url": base_url}, messages)
        shapes = ((visible(local), shapes[0][1]),) if local is not messages else shapes
    longest = max(len(serialized(*shape)) for shape in shapes)
    return longest if chars else max(1, (longest + 3) // 4)


def sends_local_copy(provider: str, base_url: str) -> bool:
    """Whether a request on this route goes out as a local server's copy (``llm_openai_compatible.local_server_route``):
    the estimator counts that copy, and a start walk keyed on it walks again only where it changes (#4620)."""
    from ouroboros.llm_openai_compatible import local_server_route

    return local_server_route({"provider": provider, "base_url": base_url})


def required_book_addition(plan: Any, mode: str) -> int:
    """What this task's directly required handbook adds to ``mode``'s view of ``plan``, its start note included
    (estimator tokens; 0 without a captured core). The window charges it; no target, memory or transcript narrowing
    is sized by it. A first request that cannot go out with it yields only maps for it (``memory_floor.yield_for_book``)."""
    core = getattr(plan, "core", None)
    return 0 if core is None else core.required_book_tokens() + int(
        (plan.projection(mode).memory_facts or {}).get(BOOK_NOTE_KEY) or 0)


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
    window_record: InitVar[Optional[WindowRecord]] = None  # carried only to the actual admission predicate

    def __post_init__(self, window_record):
        if window_record is not None:
            object.__setattr__(self, "window_record", window_record)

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
        """Carry the anchored input into the floor's estimator units, rounding conservatively.

        Unanchored, refused-density and estimator-window measurements already price the
        transcript directly; they need no preparation offset at reprojection.
        """
        if self.anchor_input_tokens is None or self.measurement_basis != "fresh_route_usage":
            return None
        return math.ceil(self.estimated_input_tokens / self.measurement_density)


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
    Both deficits count the mode's reply floor or the route's larger working reserve; the reply the
    candidate will actually get is ``reply_allowance_tokens``. The recorded target facts compare the
    whole candidate; the reclaim goal, the reply and tool delivery are sized without a directly required
    handbook (``required_book_addition``), which only the capacity deficit charges, beside that reply.
    """
    from ouroboros.capability_evidence import canonical_evidence_root, is_known, resolve_main_token_density
    from ouroboros.context_budget import (
        OWNER_LOW_TARGET_TOKENS, OWNER_NANO_TARGET_TOKENS, context_mode_limits, main_reply_ceiling, main_reply_may_grow,
        reply_allowance_tokens,
    )

    raw_input = int(estimate_context_prompt_tokens(messages, tools, provider=plan.provider, reasoning_effort=reasoning_effort,
                                                   base_url=getattr(plan, "route_base_url", "")))
    anchored = anchor is not None and plan.window_basis != "estimator" and not refused_density
    density, basis = ((1.0, "cold_estimate") if plan.window_basis == "estimator" else
                      (float(refused_density), "refused_input") if refused_density else
                     (float(anchor.density), "fresh_route_usage") if anchor is not None else
                      resolve_main_token_density(canonical_evidence_root(), plan.route_fp,
                                                 density_model(plan.provider, plan.model, plan.view_kind),
                                                 estimate_tokens=raw_input, view_kind=plan.view_kind))
    # The anchor carries its accepted U: a send's image preparation stays counted, never priced twice.
    estimated_input = anchor.measure(raw_input) if anchored else int(math.ceil(raw_input * density))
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
    raw_book = required_book_addition(plan, rendered_mode)
    book = math.ceil(raw_book * density)
    # A directly required handbook keeps the reply the same candidate without it gets (Nano's is the only elastic one):
    # a known window holds both or its deficit says so; nothing here shrinks for the book (owner 1.11.2026).
    # Past the reserve the reply is planned only on the plan's own proof (``main_reply_ceiling``), as the send asks.
    hinted = bool(getattr(plan, "first_contact", "") and getattr(plan, "first_contact_normal", None) is not None)
    proof = current.output.tokens if current.output is not None and current.output.source != "legacy_owner_ceiling" and (
        main_reply_may_grow(required_book_tokens=book, hinted_start=hinted, measurement_basis=basis, nano=nano)) else 0
    raised = main_reply_ceiling(ceiling, proof, current.total is not None)
    if raised > ceiling and plan.provider == "local":  # the local send keeps a quarter of its serving window
        from ouroboros.llm_local import local_context_limits
        raised = max(ceiling, local_context_limits(raised)[1])
    reply = reply_allowance_tokens(caller_max_tokens=raised,
        nano=nano, owner_nano=profile == "owner_nano", input_tokens=estimated_input - book,
        raw_input_tokens=raw_input - raw_book, window_tokens=capacity, window_record=current,
        cold_estimate=(basis == "cold_estimate"))
    target_deficit = max(0, total - target) if target is not None else None
    physical_input = current.input_room(reply if book else 0, under_way=True)
    capacity_deficit = max(0, estimated_input - physical_input) if physical_input is not None else None
    economic_deficit = None if target_deficit is None else max(0, target_deficit - book)
    ordinary_capacity_deficit = None if capacity is None else max(0, total - book - capacity)
    deficit = max(
        [value for value in (economic_deficit, ordinary_capacity_deficit) if value is not None]
        or [0]
    )
    margin = reclaim_low_water_margin(target, current.boundary) if deficit > 0 else 0
    goal = deficit + margin
    from ouroboros.context_view_facts import window_projection
    measurement = MainFitMeasurement(
        window=window_projection(current, under_way=True),
        view_kind=plan.view_kind,
        requested_load_window=getattr(plan, "requested_load_window", None),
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
    """Carry the measured candidate's facts to the physical attempt; dispatch still binds the actual scope."""
    from ouroboros.usage_accounting import PhysicalAttemptContext

    measurement = disposition.measurement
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
        required_book_tokens=measurement.required_book_tokens, preferred_mode=measurement.preferred_mode,
        mode_cause=measurement.mode_cause, no_memory_tokens=measurement.no_memory_tokens,
        window_boundary_tokens=measurement.window_boundary_tokens,
        window_record=getattr(measurement, "window_record", None),
        base_prompt_source=getattr(getattr(plan, "core", None), "base_prompt_source", None),
        bible_source=getattr(getattr(plan, "core", None), "bible_source", None),
        assembly_witnesses=getattr(projection, "assembly_witnesses", ()),
        first_contact_plan=((plan.first_contact, plan.first_contact_normal is not None)
                            if getattr(plan, "first_contact", "") else None),
    )
