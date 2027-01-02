"""Task-local context-fit projections for the ordinary Main model path.

This module is deliberately data-only around the existing context builder and
capability-evidence SSOT.  It does not own routing, provider retries, or global
context-mode state; callers supply the captured context core and exact-route
resolver so ``ouroboros.context`` remains the public compatibility surface. It owns
only the handle of the fit's own route question (``RouteQuestion``), asked beside the build.
"""

from __future__ import annotations

import contextvars
import json
import logging
import math
import threading
from dataclasses import dataclass, field, replace
from functools import cache, partial
from types import SimpleNamespace
from typing import Any, Iterable, Callable, Dict, List, Mapping, Optional, Tuple

from ouroboros.context_measurement import (
    measure_main_fit as measure_main_fit, reclaim_low_water_margin as reclaim_low_water_margin,
    bounded_prompt_tokens_for_payload as bounded_prompt_tokens_for_payload, sends_local_copy,
    effort_lengthens_request as effort_lengthens_request, estimate_context_prompt_tokens as estimate_context_prompt_tokens,
    messages_carry_native_images as messages_carry_native_images, payload_prompt_rows as payload_prompt_rows,
    tool_schema_tokens as tool_schema_tokens, FIRST_CONTACT_START as FIRST_CONTACT_START, _custom_ladder,
    _frame_choices as _frame_choices, resolved_api_surface, route_calibration_ratio as _route_calibration_ratio, own_count as own_count,
    StartToolPrice, start_local_lead, start_schema_observer, counterfactual_start_shape as counterfactual_start_shape,
    BOOK_NOTE_KEY, rebind_request_sizes, _physical_context_for_fit as _physical_context_for_fit,
    MinimumViewUnfit as MinimumViewUnfit, _request_rows as _request_rows,
    _request_tail as _request_tail, _request_tokens as _request_tokens, _wire_measure,
)

from ouroboros.context_layout import reference_doc_sections, whole_development_book
from ouroboros.recorded_text import display_content, recorded_json
from ouroboros.section_floor import (HostSection, RequiredBookPlacement, capture_sections, _governance_blocks as _section_governance, _system_blocks,
    capture_system_projection, kept_view, predicted_section, projection_fields, redrawn, render_governance, rendered_texts,
    lowered_maps, replay_book_maps, retained_once, section_views, with_program_history, yield_for_book)
from ouroboros.reference_books import ReferenceBook
from ouroboros import context_budget, density_identity
from ouroboros.chronicle_store import DELEGATED_FOCUS_ROLES
from ouroboros.context_window import WindowRecord, resolve_window, route_observation_scope
from ouroboros.response_limits import preparation_limit
from ouroboros.start_frames import TOOL_FRAMES, _prefer_first_contact, framed, lighter_start
from ouroboros.window_learning import asked_low, fresh_route_tool_frames, holds_low_start, started_in_nano
from ouroboros.context_timing import adopt, another_pass, apart, counted, timed, timed_section

log = logging.getLogger(__name__)

_Schemas = Optional[List[Dict[str, Any]] | Callable[[], List[Dict[str, Any]]]]
_ToolFrames = Optional[Callable[[str], Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]]]
DENSITY_VIEW_KINDS = {"consciousness": "own_wake", "presence": "focus", "integrator": "owner_turn"}  # role -> witness view


def ordinary_text_start(core, view_kind, nano_base):
    return core.held_note_resume is None and view_kind != "own_wake" and nano_base is None


def extract_plain_text_from_content(content: Any) -> str:
    """Text of a string or multipart message content, for transcript sealing.

    The one extractor lives in ``loop_messages``. Read at CALL time: ``loop_messages``
    imports ``ouroboros.llm`` at module top and the LLM lanes import this module, so
    a top-level import here would be an import cycle.
    """
    from ouroboros.loop_messages import _extract_plain_text_from_content

    return _extract_plain_text_from_content(content)


@dataclass(frozen=True)
class ContextFitProjection:
    """One deterministic Low/Max rendering of a shared immutable context core."""

    mode: str
    system_content_json: str
    estimated_tokens: int
    calibrated_tokens: int
    calibration_ratio: float
    user_content_json: Optional[str] = None
    # The memory view's fact of this projection (``memory_floor.view_receipt``): role,
    # room, floor steps and boundaries, block sizes; empty without a view.
    memory_facts: Mapping[str, Any] = field(default_factory=dict)
    assembly_witnesses: tuple = ()  # host side only; never a message field
    # A route rebind may measure the actual shortened transcript, not the initial tail.
    continuation_messages_json: Optional[str] = None
    room_data: str = ""
    book_placement: Optional[RequiredBookPlacement] = None  # renderer coordinates, not sent

    def system_message(self) -> Dict[str, Any]:
        from ouroboros.llm_messages import STABLE_PREFIX_BLOCKS_KEY

        # Keep every nonempty stable block before the changing tail in the leading
        # system group: common governance A', optional handbook D, identity/story B.
        # Codex reuses another conversation's prefix at whole-item boundaries; B in
        # a notice loses that reuse. Count independently of cache markers, which
        # Codex strips. Only C (knowledge, rooms, runtime facts) becomes the notice.
        content = json.loads(self.system_content_json)
        if isinstance(content, list):
            content = [block for block in content[:-1] if str(block.get("text") or "").strip()] + content[-1:]
        stable = max(1, len(content) - 1) if isinstance(content, list) else 1
        return {"role": "system", "content": content, STABLE_PREFIX_BLOCKS_KEY: stable}

    def rows_of(self, rows: Optional[List[Dict[str, Any]]]) -> Optional[List[Dict[str, Any]]]:
        """``rows`` as they follow this view: what completes another start leaves with it (``start_lease.KeptStart``)."""
        return rows and [row for row in rows if context_budget.START_BOUND_KEY not in row]


@dataclass(frozen=True)
class ContextFitPlan:
    """Task-local Main fit from one immutable capture; no global mode or review authority."""

    core_sha256: str
    preferred_mode: str
    initial_mode: str
    model: str
    provider: str
    route_fp: str
    status: str
    stale: bool
    window_tokens: int
    output_reserve_tokens: int
    user_content_json: str
    max_projection: ContextFitProjection
    low_projection: ContextFitProjection
    model_role: str = "main"
    model_route: Dict[str, Any] = field(default_factory=dict)
    evidence_source: str = ""
    nano_projection: Optional[ContextFitProjection] = None
    core: Optional["ContextCore"] = None  # the capture a new route re-renders the memory view from
    working_reserve_tokens: Optional[int] = None  # route working room, independent of the reply allowance
    window_basis: str = ""  # provider/estimator for a declared conversation window; empty for ordinary text
    view_kind: str = ""
    window_record: Optional[WindowRecord] = None
    window_witness_bound: bool = True
    route_base_url: str = ""
    density_scope: str = ""
    account_pin: str = ""  # the profile the role pins ("": Auto, where an answer naming no route names no account)
    account_pin_bound: bool = True  # False only when a route mapping explicitly omitted account_pin
    account_pin_unverified: bool = False  # True when previewed under unreadable StoreBusy (never authorized Auto)
    account_pin_provisional: bool = False  # True when sized from an unsettled StoreBusy provisional pin
    window_evidence: Tuple[str, str] = ("", "")  # the start's ``capability_evidence.window_evidence``, for its receipt
    start_tool_schemas_json: Optional[str] = None  # the captured catalog before selecting a mode; None: not captured
    start_tool_price: Optional[StartToolPrice] = None
    start_nano_base: Optional[Tuple[str, ...]] = None  # a live call's own Nano tools, priced by its start
    cold_sample: Optional[Tuple[str, str, int, float, str]] = None  # this start's own count (``cold_start_witness``)
    start_reasoning_effort: str = ""  # effort this frame was priced with (rebinds, ``start_view``); ``start`` keeps history
    # The start fit's own mode and cause (physical, or a first-contact preference): every reprojection and
    # route rebind keeps it while ``initial_mode`` follows the current selection. ("", ""): not a built start;
    # ``UNKNOWN_START``: a restored task whose continuation did not carry its start (``restored_start``).
    start: Tuple[str, str] = ("", "")
    # A fresh direct chat's start-hint scope as its fit read it ("": not such a plan, e.g. a root, wake or restore),
    # and the ordinary projections a hint replaced (three modes, selection and start), until a dispatch of the hinted
    # view (``loop_routes._FirstContactHint``) or a rebind to another scope (``loop_routes.first_contact_route``).
    first_contact: str = ""
    first_contact_normal: Optional[Tuple[ContextFitProjection, ContextFitProjection, ContextFitProjection,
                                         str, Tuple[str, str]]] = field(default=None, compare=False)

    def first_contact_spent(self) -> "ContextFitPlan":
        """After its first physical send a hint answers to that send's own outcome; no ordinary form stays to restore."""
        return replace(self, first_contact_normal=None) if self.first_contact_normal is not None else self

    def ordinary_first_contact(self) -> "ContextFitPlan":
        """The view this plan would have sent without the start hint (another scope dispatches it)."""
        if self.first_contact_normal is None:
            return self
        max_projection, low_projection, nano_projection, initial_mode, start = self.first_contact_normal
        return replace(self, max_projection=max_projection, low_projection=low_projection, nano_projection=nano_projection,
                       initial_mode=initial_mode, start=start, first_contact_normal=None)

    low_start: Optional[bool] = None  # this route holds a Low start of this work, or the no that took it to Nano (``window_learning.asked_low``)
    low_room: Optional[int] = None  # in a Nano nobody chose: the room for Low it had then (``window_learning.in_nano``)
    requested_load_window: Optional[int] = None  # the selected physical load, including Auto (0)
    route_api_surface: str = ""
    start_standing_pins: Optional[Tuple[str, ...]] = None  # install pins captured at start time
    tool_frame: str = ""  # what of the tools' texts stepped aside for my memory in a small window (``start_frames.TOOL_FRAMES``)
    # A local Nano start's own priced forms (``local_index_form.StartPrice``), carried to the
    # send that accepts this view; None where no such start priced them.
    start_index_forms: Optional[Any] = field(default=None, compare=False)

    def start_schema_names(self, mode: str) -> Optional[Tuple[str, ...]]:
        """The schema names the start priced, selected for ``mode`` as the start selected them (a live call's own
        Nano base, else the standing work set); None when the start priced none or was not captured."""
        from ouroboros.tool_policy import select_tool_schemas

        if (price := self.start_tool_price) is not None and price.frames:
            frame = dict(price.frames).get(mode == "nano") if price.matches(self) else None
            return frame[0] if frame is not None else None
        start, base = json.loads(self.start_tool_schemas_json or "null"), self.start_nano_base
        return None if start is None else select_tool_schemas(
            start, context_mode=mode, schema_names=base, standing=base is None, standing_pins=self.start_standing_pins).chosen

    def reproject_for_route(self, *, window_tokens: int, known_window: bool, ratio: float, output_reserve: int,
                            tool_schemas: Optional[List[Dict[str, Any]]], start_mode: Optional[str] = None,
                            current_messages: Optional[List[Dict[str, Any]]] = None,
                            refused_tokens: int = 0, select_mode: Optional[str] = None,
                            measured_input_tokens: Optional[int] = None, start_work: bool = False, input_anchor: Any = None,
                            slack_tokens: int = 0, room_if_narrowed: bool = False,
                            admitted: bool = False, reasoning_effort: str = "",
                            restoring_held: bool = False, telling_floor: bool = False, tellings_only: bool = False,
                            choose_level: Optional[Callable] = None, last_forms: bool = False,
                            books_must_save: bool = False, books_rung: bool = False,
                            nano_tools: _Schemas = None, low_tools: _Schemas = None,
                            tool_frames: _ToolFrames = None, unsent_start: bool = False, long_to_nano: bool = False,
                            anew: bool = False, to_nano: bool = False) -> "ContextFitPlan":
        """Fit shown bytes; the prepared envelope's raw estimate includes its signed size difference.

        ``context_measurement.measure_main_fit`` counts this candidate's messages and tools for its provider and
        reasoning effort, excluding the reply. Withholding an image can shrink the prepared input.
        A requested saving alone does not establish pressure on held owner words or notes (``last_forms``: words by count, last of all).
        ``choose_level``: my forms at a restore (``FormReplay``): its walk or held note refit prices each cut with them.
        ``slack_tokens`` asks room beyond the measured or refused excess: memory and ordinary host forms may pay it,
        a whole-or-outline section never (``memory_floor._host_steps``).
        ``admitted``: the plan's own window is read at ``WindowRecord.admitted``, the line this work's own requests go
        out at (Main's rebind, restore, retry in a lower mode and memory pass); without it at ``usable``, as a start
        is sized (voice; a work's first start is ``_build_context_fit_plan``).
        ``room_if_narrowed`` (Main's rebind): a view that must narrow for the window is written again anyway, so with
        its excess it asks a wall's slack (``REFUSAL_PASSES``), one eighth, which memory detail and ordinary host
        forms pay; a whole-or-outline section pays the measured excess alone. ``telling_floor`` tries my tellings before
        the Body Map's parts (from Max: the Low frame) or deeper forms, against the measured saving including slack, in every mode; ``tellings_only`` stops memory there, in the frame and with the Body Map as shown (#4321). A view that fits is never
        touched, at a restore and on a place that holds no copy of it too: nothing is taken on the guess that the
        work will reach its wall (owner, 30 Sep 2026). ``start_work`` is a first send's own room and Max decision (voice).
        ``books_rung``: a refusal's books rung, whose Low frame carries the Body Map at its parts and addresses (all
        that rung has to give); any other selected Low leaves the Map to that frame's own test. ``books_must_save``:
        the measured rung, which also rejects a frame that does not shrink the same held view.
        ``low_tools`` and ``nano_tools`` are the caller's alternative schema sets, read lazily. A ``tool_frames``
        caller supplies each mode's fitted schemas and their notice rows together; only it adopts the selected pair.
        ``unsent_start``: no request was read yet (``loop_round_limits.start_unread``); start policy still applies.
        A running text work (``admitted``) nobody put in Nano steps there only where no Low start of it fits (``low_start``); for its length
        in a wrap-up (``long_to_nano``), or whatever is estimated, in a round's last step (``to_nano``). ``anew``: walked as a start is.
        """
        ratio = 1.0 if self.window_basis == "estimator" else ratio
        contents, start, held_cost, rebound_price, low_start = {}, start_mode or self.preferred_mode, None, [], None
        # A start kept from before a sleep (``start_lease.KeptStart``) that is sent again holds the same rooms forward
        # as when it first went out: the optional-excerpt boundary must not move between the two sends.
        resent_start, refit = kept_view(self)[1] is not None, anew
        reserve = context_budget.context_mode_limits(start, self.preferred_mode, output_reserve,
                                                     working_reserve_tokens=self.working_reserve_tokens)[1]
        # The plan's own window, named in either of its frames (a start's, or the admitted one a round measures in);
        # any other number is a different physical route frame the caller supplied, and stands as given.
        own = resolve_window(self, reserve, bound=self.window_witness_bound) if known_window else None
        if own is not None and (own.usable is None or window_tokens not in (
                self.window_tokens, own.total_equivalent, own.admitted_equivalent)):
            own = None
        record, frame = self.window_record, window_tokens  # one that knows no window stays: its scope keys this work's counts
        record = own if record and (known_window or record.usable is not None) else record
        if own is not None:  # the plan keeps the start's frame: input limits keep their bound when the reserve changes
            frame, window_tokens = own.admitted_equivalent if admitted else own.total_equivalent, own.total_equivalent
        if current_messages is None and (retained := self.projection(start).continuation_messages_json) is not None:
            current_messages = [self.projection(start).system_message(), *json.loads(retained)]
        current_messages = current_messages and self.projection(start).rows_of(current_messages)
        tail_json = (json.dumps(_request_tail(current_messages), ensure_ascii=False, sort_keys=True)
                     if current_messages is not None else None)
        if self.core is not None:
            from ouroboros import memory_floor
            from ouroboros.held_notes import HeldNoteSection
            from ouroboros.tool_policy import select_tool_schemas

            if admitted and known_window and self.preferred_mode != "nano" and not (long_to_nano or to_nano):
                low_start = cache(lambda: self.low_start if self.low_start is not None else holds_low_start(self, own, window_tokens, ratio=ratio,
                    output_reserve=output_reserve, tool_schemas=tool_schemas, low_tools=low_tools, tool_frames=tool_frames, reasoning_effort=reasoning_effort))
            shown = self.projection(start)
            schemas, extra = tool_frames(start) if tool_frames else (tool_schemas or [], [])
            names = [schema["function"]["name"] for schema in schemas]
            sent = select_tool_schemas(schemas, context_mode=start, schema_names=names).schemas
            rows = _request_rows(json.loads(shown.system_content_json), shown.user_content_json or self.user_content_json,
                                 self.core.supplementary_messages_json, current_messages, room_data=shown.room_data)
            ordinary, overhead, legacy_book = rebind_request_sizes(
                self, shown, start, [*rows, *extra] if extra else rows, list(sent),
                measured_input_tokens=measured_input_tokens, reasoning_effort=reasoning_effort)
            price = input_anchor.measure_prepared(ordinary) if input_anchor is not None else math.ceil(ordinary * ratio)
            request = price + reserve - math.ceil(legacy_book * ratio)
            room = math.ceil((own.boundary if own else window_tokens) / context_budget.RECLAIM_LOW_WATER_DIVISOR
                             ) if known_window and window_tokens else 0
            request += room if start_work else 0
            measured, units = (request - frame if known_window and frame else 0), max(ratio, 0.01)
            if room_if_narrowed and measured > 0:  # narrowing writes the start anyway: a wall's slack with it
                refused_tokens, slack_tokens = max(int(refused_tokens or 0), measured), max(slack_tokens, room)
            excess, deficit = max(measured, int(refused_tokens or 0)), max(measured, int(refused_tokens or 0) + slack_tokens)
            walk = deficit > 0 or bool(select_mode) or to_nano
            if (restoring_held or not walk) and any(isinstance(part, HeldNoteSection) for part in self.core.dynamic_sections):
                held_cost = _held_request_cost(self.core, start, list(sent), current_messages,
                    provider=self.provider, reasoning_effort=reasoning_effort, base_url=self.route_base_url, api_surface=self.route_api_surface)
                # The cold build priced the saved request. Restore can add rows or adopt current schemas before sending.
                refit = refit or restoring_held and (held_cost != shown.memory_facts.get("held_note_request_tokens") or ratio != shown.calibration_ratio)
            if walk or refit:
                sent_plan = self  # what a rejected trial below leaves in place
                self, ordinary, excess, deficit = redrawn(self, start, current_messages, ordinary, excess, deficit, units)
                snapshot = None if refit else self.core.memory_view
                contents, start = _view_projections(
                    self.core, {form: _governance_blocks(None, self.core, mode=form) for form in ("max", "low")},
                    self.user_content_json, preferred=self.preferred_mode, start=start_mode, select=select_mode,
                    tool_schemas=tool_schemas, working_reserve_tokens=self.working_reserve_tokens,
                    window_tokens=frame, known_window=known_window, output_reserve=output_reserve, ratio=ratio,
                    window_record=own, admitted=admitted,  # each mode's frame is read off the window (its reserve differs)
                    envelope_overhead_tokens=overhead, provider=self.provider, reasoning_effort=reasoning_effort,
                    start_work=start_work, base_url=self.route_base_url, api_surface=self.route_api_surface,
                    resident=True, current_messages=self.projection(start).rows_of(current_messages),  # actual running tail, enable_tools included
                    kept=None if refit else {mode: memory_floor.kept_level(snapshot, self.projection(mode).memory_facts) if snapshot else None
                          for mode in memory_floor.MODES},
                    kept_sections=None if refit else {mode: self.projection(mode).memory_facts.get("host_sections_addressed", ())
                                   for mode in memory_floor.MODES},
                    saving=None if refit else {start: math.ceil(deficit / units)},
                    slack=0 if refit else math.ceil(deficit / units) - math.ceil(excess / units),
                    books_must_save=books_must_save, books_rung=books_rung or books_must_save,
                    nano_tools=nano_tools, low_tools=low_tools, tool_frames=tool_frames, choose_level=choose_level,
                    running_limit=(ordinary - legacy_book - math.ceil(deficit / units)
                                   if telling_floor and deficit > 0 and not refit else None), unsent_start=unsent_start,
                    ordinary_start=(unsent_start or resent_start) and not start_work and ordinary_text_start(
                        self.core, self.view_kind, self.start_nano_base),
                    tellings_only=tellings_only, last_forms=last_forms,
                    carried_price=self.start_index_forms, priced_index_forms=rebound_price,
                    start_limit=preparation_limit(self.model, self.provider == "local") if refit and not known_window else 0,
                    low_start=low_start, to_nano=to_nano)
                held_cost = contents[start][1].get("held_note_request_tokens") if contents else None
                if books_must_save and not contents:  # a rejected trial does not select a mode or publish a view
                    self = sent_plan
                    select_mode = None

        def narrowed(projection: ContextFitProjection) -> bool:
            # Unchanged levels keep their bytes unless pressure requires a different receipt; equal counts
            # from another level never keep a view's budget provenance.
            old, new = (dict(facts.get("floor") or {}) for facts in (projection.memory_facts or {},
                                                                     contents[projection.mode][1] or {}))
            return (any(old.get(key) != new.get(key) for key in ("forms_version", "steps", "runs", "by_budget", "target_tokens", "mode_switch"))
                    or projection.memory_facts.get("host_sections_addressed")
                    != contents[projection.mode][1].get("host_sections_addressed")
                    # Under measured pressure, a shorter receipt can pay the excess without another floor step.
                    or ((deficit > 0 or refit) and projection.mode == start
                        and (json.loads(projection.system_content_json) != contents[projection.mode][0]
                             or projection.room_data != contents[projection.mode][2])))

        def project(projection: Optional[ContextFitProjection]) -> Optional[ContextFitProjection]:
            if projection is not None and projection.mode in contents and narrowed(projection):
                system, facts, data = contents[projection.mode]
                number = (projection.memory_facts.get("floor") or {}).get("no_memory_tokens")  # so does Low's miss (3A)
                if number is not None and isinstance(facts.get("floor"), dict):
                    facts = {**facts, "floor": {**facts["floor"], "no_memory_tokens": number}}
                projection = replace(projection, system_content_json=json.dumps(system, ensure_ascii=False, sort_keys=True),
                                     **projection_fields(system, facts | {key: projection.memory_facts[key]
                                         for key in ("max_room", "first_contact_preference", memory_floor.SENT_POINTER_KEY) if key in projection.memory_facts}),
                                     continuation_messages_json=tail_json, room_data=data,
                                     estimated_tokens=_request_tokens(system, projection.user_content_json or self.user_content_json,
                                         supplementary_messages_json=self.core.supplementary_messages_json,
                                         current_messages=projection.rows_of(current_messages), room_data=data,
                                         provider=self.provider, base_url=self.route_base_url, api_surface=self.route_api_surface))
            elif projection is not None and current_messages is not None:
                projection = replace(projection, continuation_messages_json=tail_json,
                    estimated_tokens=_request_tokens(json.loads(projection.system_content_json),
                        projection.user_content_json or self.user_content_json, current_messages=projection.rows_of(current_messages),
                        room_data=projection.room_data, provider=self.provider, base_url=self.route_base_url, api_surface=self.route_api_surface))
            if projection is not None and projection.mode == start and held_cost is not None:
                projection = replace(projection, memory_facts={**projection.memory_facts,
                                                               "held_note_request_tokens": held_cost})
            calibrated = int(int(projection.estimated_tokens or 0) * ratio) if projection is not None else 0
            return projection and replace(projection, calibrated_tokens=calibrated, calibration_ratio=ratio)

        return replace(self, initial_mode=start if contents else select_mode or start, window_tokens=window_tokens,
                       **asked_low(self, low_start, start if contents else "", own, ratio),
                       window_record=record,
                       output_reserve_tokens=output_reserve,
                       max_projection=project(self.max_projection), low_projection=project(self.low_projection),
                       nano_projection=project(self.nano_projection),
                       start_index_forms=rebound_price[0] if rebound_price else self.start_index_forms)

    def projection(self, mode: str) -> ContextFitProjection:
        if str(mode or "").lower() == "nano" and self.nano_projection is not None:
            return self.nano_projection
        return self.low_projection if str(mode or "").lower() == "low" else self.max_projection

    def messages_for(self, mode: str) -> List[Dict[str, Any]]:
        projection = self.projection(mode)
        tail = json.loads(projection.continuation_messages_json) if projection.continuation_messages_json is not None else [
            {"role": "user", "content": json.loads(projection.user_content_json or self.user_content_json)},
            *json.loads(self.core.supplementary_messages_json if self.core is not None else "[]"),
        ]
        return [projection.system_message(), *with_program_history(projection.rows_of(tail), projection.room_data)]

    def reproject_transcript(
        self,
        messages: List[Dict[str, Any]],
        mode: str,
    ) -> List[Dict[str, Any]]:
        """Replace the captured memory frame, not its dialogue/tool tail."""
        if not messages:
            return self.messages_for(mode)
        projection = self.projection(mode)
        return [projection.system_message(),
                *with_program_history(projection.rows_of(_request_tail(messages)), projection.room_data)]

    def projected_tokens_with_tools(
        self,
        mode: str,
        tools: Optional[List[Dict[str, Any]]],
        *,
        provider: str = "",
        reasoning_effort: str = "",
    ) -> int:
        """Calibrated physical prompt projection after schemas are available: the estimator's one count of this mode's messages
        and ``tools`` in their longest shape for ``provider`` (unnamed: this plan's own; its own at its address) and ``reasoning_effort``."""
        return int(estimate_context_prompt_tokens(self.messages_for(mode), tools, provider=provider or self.provider, reasoning_effort=reasoning_effort,
                    base_url=self.route_base_url if provider in ("", self.provider) else "",
                    api_surface=self.route_api_surface if provider in ("", self.provider) else "") * self.projection(mode).calibration_ratio)

@dataclass(frozen=True)
class ContextCore:
    """Single captured context source rendered into deterministic projections."""

    base_prompt: str
    bible_md: str
    # The resident Body Map as every mode and focus carries it (``reference_books.body_map``), and below
    # ``body_map_parts``, what stands in its place before a frame's limit takes memory below a telling ("" when it
    # has no shorter form). ``development_md`` is the composed handbook: sent only as this task's own requirement.
    body_map: str
    development_md: str
    semi_stable_text: str
    dynamic_text: str
    user_content_json: str
    body_map_parts: str = ""
    reference_books: Tuple[ReferenceBook, ...] = ()  # the sources the Map was rendered from, for its receipts
    # A delegated child or a declared-input focus (``context._capture_context_core``): never an integrating view.
    delegated_focus: bool = False
    reference_book_errors: Tuple[str, ...] = ()
    # Knowledge (overview, index, project journal) leading the changing block.
    dynamic_head_text: str = ""
    # The captured memory view, the one instance this plan's readers share (``memory_view_job.canonical_view``);
    # each projection renders it for its own mode and window. None: no memory view was captured.
    memory_view: Optional[Any] = field(default=None, hash=False)
    # That capture's journal boundary (``MemoryViewSnapshot.chronicle_sequence``), beside the view and not hashed.
    memory_view_sequence: Optional[int] = None
    supplementary_messages_json: str = "[]"
    opening_program_address: str = ""  # the same canonical note already has the assignment's data role
    semi_stable_sections: Tuple[HostSection, ...] = ()
    dynamic_head_sections: Tuple[HostSection, ...] = ()
    dynamic_sections: Tuple[HostSection, ...] = ()
    section_root: str = ""
    section_task_id: str = ""
    # The connections map (``tool_connections.connection_views``): the Low/Max text, then the Nano text.
    connections: Tuple[str, str] = ("", "")
    # This task's own direct requirement of the whole handbook (``development_required``).
    development_required: bool = False
    # Repo-relative path, raw digest, normalized character count and digest.
    base_prompt_source: Optional[Tuple[str, str, int, str]] = None
    bible_source: Optional[Tuple[str, str, int, str]] = None
    initial_attachment_facts: Mapping[str, Any] = field(default_factory=dict, compare=False)
    held_note_resume: Optional[Mapping[str, Any]] = None
    raw_opening: Any = field(default=None, compare=False)  # original beside escaped prose for the owner corpus

    @classmethod
    def captured(cls, *, stable, head, dynamic, opening, supplements, **facts):
        """Freeze each displayed section once, before fitting or fingerprinting any form."""
        stable = capture_sections(stable, prefix="stable")
        head = capture_sections(head, prefix="head")
        dynamic = capture_sections(dynamic, prefix="dynamic")
        shown = display_content(opening)
        rows = [{**row, "content": display_content(row["content"])} for row in supplements]
        return cls(**facts, semi_stable_sections=stable, dynamic_head_sections=head, dynamic_sections=dynamic,
                   semi_stable_text="\n\n".join(stable), dynamic_head_text="\n\n".join(head), dynamic_text="\n\n".join(dynamic),
                   user_content_json=recorded_json(shown, sort_keys=True),
                   supplementary_messages_json=recorded_json(rows, sort_keys=True),
                   raw_opening=opening if shown != opening else None)

    def required_book_tokens(self) -> int:
        """What the directly required handbook adds to the ordinary view, the same in every mode.

        The window charges it; owner targets, memory or transcript narrowing and rescues are sized without it.
        Only a first request that cannot go out with it yields for it (``section_floor.yield_for_book``). A missing
        source adds nothing: the capture discloses the gap instead of a partial book.
        """
        if not self.development_required or not self.development_md.strip():
            return 0
        # Characters as the request estimate counts them: its own system item (comma included); the estimate is
        # chars/4 over the whole request.
        item = len(json.dumps({"text": whole_development_book(self.development_md), "type": "text"}, ensure_ascii=False,
                              sort_keys=True, separators=(",", ":"))) + 1
        return max(0, (item + 3) // 4)


def _governance_blocks(env: Any, core: ContextCore, *, mode: str) -> Tuple[Any, ...]:
    return _section_governance(env, core, mode=mode, reference_docs=reference_doc_sections)


def seal_task_transcript(messages: List[Dict[str, Any]], min_prefix_tokens: int = 2048) -> None:
    """Mark ONE stable message-side boundary for provider prompt caching.

    The boundary is the newest user or tool row with text, so no tool result
    waits outside it (#596) and a tool-free stretch advances it too (#1186).
    Assistant turns, replayed native content included, never carry it; an
    empty or opaque tool result is skipped (``logical_tool_result_text``). The
    loop seals before fresh facts, clock and answer; a size-refused round's retry
    is marked anew (``seal_refused_retry``). Until that prefix is worth a breakpoint
    the task message is the anchor: without it everything after the SYSTEM markers
    -- the mutable context block and the task contract -- is re-sent uncached
    every round, the short-lived nanny and leaf shape. A message without text
    is never marked: Anthropic rejects a marker on an empty text block.

    The mark is host-only, a message-level ``cache_control``: the send copies
    of marker-carrying routes render it on the row's last non-empty text block
    and every other copy drops it, so canonical content, host-row bindings and
    a marker-free route's bytes never change. Anthropic builders may add a
    system-tail endpoint in a spare slot (llm_messages); the payload finalizer
    owns the breakpoint cap and TTL. The old in-place seal is undone without another
    shape change: a text-only tool list flattens to its exact text, as every
    seal has done, and a block-list task message only loses its markers.
    """
    from ouroboros.tool_result_record import logical_tool_result_text

    for msg in messages:
        msg.pop("cache_control", None)  # this function's previous boundary
        content = msg.get("content")
        if msg.get("role") == "tool" and isinstance(content, list) and (
                plain := logical_tool_result_text(content)) is not None:
            msg["content"] = plain
    first_user = next((m for m in messages if m.get("role") == "user"), None)
    if isinstance(first_user, dict) and isinstance(first_user.get("content"), list):
        for block in first_user["content"]:
            if isinstance(block, dict):
                block.pop("cache_control", None)

    def has_text(message: Optional[Dict[str, Any]]) -> bool:
        if not isinstance(message, dict) or message.get("role") not in {"user", "tool"}:
            return False
        content = message.get("content")
        if message["role"] == "tool":
            return bool((logical_tool_result_text(content) or "").strip())
        if isinstance(content, str):
            return bool(content.strip())
        return isinstance(content, list) and any(
            isinstance(block, dict) and block.get("type") == "text" and str(block.get("text") or "").strip()
            for block in content)

    index = next((i for i in range(len(messages) - 1, -1, -1) if has_text(messages[i])), None)
    boundary = messages[index] if index is not None else None
    if boundary is not None and boundary is not first_user and sum(
            len(extract_plain_text_from_content(m.get("content", ""))) for m in messages[:index + 1]
    ) // 4 < min_prefix_tokens:  # rough 4-chars-per-token estimate
        boundary = first_user  # not yet a worthwhile rolling boundary: the task message anchors
    if has_text(boundary):
        boundary["cache_control"] = {"type": "ephemeral"}


def _context_route(task: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Resolve the same effective settings and account identity on success or failure. A pin of another source sizes as
    Auto (``lead_fact.named_route_binding``): the send that would carry it refuses, never the view prepared for it."""
    from ouroboros.llm_attempt import ConnectionUnavailable

    try:
        return _bound_context_route(task)
    except ConnectionUnavailable:
        from ouroboros.compatible_profiles import settings_pin
        return _bound_context_route({**task, "credential_profile_id": settings_pin("", None, unresolved_hold=True)})


def _bound_context_route(task: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from ouroboros.capability_evidence import model_account_options
    from ouroboros.config import runtime_settings
    from ouroboros.gateway.settings import _active_main_route
    from ouroboros.route_choice import box_checked, task_lead
    from ouroboros.server_runtime import apply_runtime_provider_defaults

    settings, _changed, _keys = apply_runtime_provider_defaults(runtime_settings())
    carried = None if task.get("model") else task_lead(task.get("task_metadata", task.get("metadata")))  # sized from its first plan
    model = str((carried or task).get("model") or "").strip()
    local_override = carried["use_local"] if carried else task.get("use_local_model")
    if local_override is None and not model:  # Main's own route: its box is the lane its send takes
        local_override = box_checked(settings.get("USE_LOCAL_MAIN"))
    route = _active_main_route(settings, model_override=model,
                               use_local_override=None if local_override is None else bool(local_override))
    from ouroboros.model_slots import prepared_model_binding
    role, account = prepared_model_binding(task, send_route=(route["model"], route["use_local"]), settings=settings)
    route.update(model_role=role, options={})
    if route["provider"] == "claudexor":
        named = partial(model_account_options, route["model"], role=role, settings=settings, credential_profile_id=account)
        route.update(options=named(model_route=task.get("model_route")), account_pin=str(named()["credential_profile_id"]),
                     account_pin_unverified=bool(getattr(account, "unresolved_hold", False)),
                     account_pin_provisional=bool(getattr(account, "unsettled_provisional", False)))
    from ouroboros.response_limits import bind_context_route
    bind_context_route(route, settings)
    from ouroboros.server_window import bind_native_load
    bind_native_load(route, task.get("load_window_binding") or {}, settings, role)
    return route, settings


def resolve_context_fit_route(
    task: Dict[str, Any],
    *,
    allow_fetch: bool,
) -> Tuple[Dict[str, Any], Any]:
    """Resolve capacity from effective settings and exact account evidence.

    Auto discovery is advertised preparation evidence, not proof of the account
    that will serve the next operation. The caller replaces ``model_route`` from
    actual operation receipts when it rebinds. A manual role window is an owner
    sizing assertion only; it neither changes the provider nor writes a scope ack.
    """
    from ouroboros.response_limits import apply_context_role_window, probe_context_route
    from ouroboros.config import DATA_DIR

    route, settings = _context_route(task)
    # The account a restore's send will prefer (``model_route_preferred``) is looked up, never asked as a pin: without
    # its fresh record the question stays the route's own (Auto, or the role's pin). An account observed serving (a
    # receipt) is read as that account, its fingerprint checked.
    carried = (route["provider"] == "claudexor" and bool(route["options"].get("account_fingerprint"))
               and bool(task.get("model_route_preferred")))
    evidence = probe_context_route(
        DATA_DIR, route, task=task, allow_fetch=allow_fetch,
        **({"ask": {"source_id": route["options"]["source_id"], "credential_profile_id": route["account_pin"]}} if carried else {}))
    if route["provider"] == "claudexor" and getattr(evidence, "account_fingerprint", ""):  # the account receipts name
        route["options"] = {**route["options"], **{key: getattr(evidence, key) for key in (
            "source_id", "credential_profile_id", "account_fingerprint")}}
        route["window_observation_fp"] = route_observation_scope(route, settings, target=route.get("_resolved_target"))
    return route, apply_context_role_window(evidence, route, settings)


def _route_key(task: Dict[str, Any]) -> Optional[str]:
    """The Claudexor route and role declaration the early answer sizes, or None on a lane without this question."""
    try:
        route, settings = _context_route(task)
        if route.get("provider") == "claudexor":
            from ouroboros.response_limits import role_window_declaration

            route["density_scope"] = density_identity.target_scope(route.pop("_resolved_target", None) or {})
            route["role_window"] = role_window_declaration(route["model"], route["model_role"],
                                                          use_local=route["use_local"], settings=settings)
            return json.dumps(route, sort_keys=True, default=str)
    except Exception:
        pass
    return None


class RouteQuestion:
    """The fit's route question, asked when the build starts and answered beside it (W2 H4, owner 12.11.2026).

    The same question through the same resolver (``context._context_fit_route``) and the same evidence, in a thread
    running in a copy of the starting context, where the account that just failed is only read. It counts its work in
    a window of its own (``context_timing.apart``), adopted by the build's receipt when the fit takes its answer; a
    voided question's work is not. One handle per build: the fit takes its answer only for the route it asked about
    (``_route_key``, compared before and after the wait), so a changed route asks its own question, and it waits on it
    as on its own read, with no timer.
    ``early`` names an answer taken from it, which ``build_context_fit_plan`` asks ``again`` at the usual point when
    using it would show less memory than the selected view, or none (``narrowed_by_window``, a refused start).
    """

    def __init__(self, task: Dict[str, Any], resolver: Optional[Callable[..., Tuple[Dict[str, Any], Any]]] = None,
                 *, route_fields: Optional[Dict[str, Any]] = None):
        from ouroboros import context

        # A cold start previews its next send without rewriting the original task. Keep
        # that projection on every read, including the horizon guard's repeat.
        self.route_fields = dict(route_fields or {})
        task = {**task, **self.route_fields}
        self.resolver, self.early, self.work = resolver or context._context_fit_route, False, {}
        self.key, self.asked_key, self.answer, self.error = _route_key(task), None, None, None
        self.asked = threading.Event()
        if self.key is None:
            self.asked.set()
            return
        copied = contextvars.copy_context()
        threading.Thread(target=copied.run, args=(self._ask, dict(task)), name="fit-route-question", daemon=True).start()

    def _ask(self, task: Dict[str, Any]) -> None:
        try:
            with apart() as self.work:  # its counts join the build's receipt only when the fit takes this answer
                self.asked_key = _route_key(task)
                self.answer = self.resolver(task, allow_fetch=True)
        except Exception as error:  # the fit meets it where it would have met its own failed read
            self.error = error
        finally:
            self.asked.set()

    def __call__(self, task: Dict[str, Any], *, allow_fetch: bool) -> Tuple[Dict[str, Any], Any]:
        task = {**task, **self.route_fields}
        key, self.key, self.early = self.key, None, False  # used once: any later call asks its own question
        if allow_fetch and key is not None and _route_key(task) == key:
            timed("fit.route_wait", self.asked.wait)
            if self.asked_key == key and _route_key(task) == key:  # a route changed during the wait asks its own
                self.early = True
                adopt(self.work)
                if self.error is not None:
                    raise self.error
                return self.answer
        return timed("fit.route", self.resolver, {**task, "route_start_read": True}, allow_fetch=allow_fetch)

    def peek(self) -> Optional[Tuple[Dict[str, Any], Any]]:
        """The answer already arrived for the asked route, else None: never waits, consumes the key or adopts work."""
        return self.answer if self.key is not None and self.asked.is_set() and self.error is None and self.asked_key == self.key else None

    def again(self, task: Dict[str, Any], *, failed: bool = False) -> Tuple[Dict[str, Any], Any]:
        """The same question at the fit's usual point (the horizon guard, or a start whose route named no window). When
        the early answer came from a read that failed, or the fit names its first answer failed (``failed``), the
        question is read anew: the failure that read wrote in this build answers nothing here."""
        task = {**task, **self.route_fields}
        early, self.early = self.answer, False
        failed = failed or isinstance(early, tuple) and len(early) == 2 and getattr(early[1], "read", "") == "failed"
        return timed("fit.route", self.resolver, {**task, "route_read_again": True} if failed else task, allow_fetch=True)


def narrowed_by_window(contents: Mapping[str, Tuple[Any, Mapping[str, Any], str]], mode: str, preferred: str,
                       state: Any, delivered: Mapping[str, Any]) -> bool:
    """Whether a start shows less memory than the selected view because of its window: a mode below the owner's, a
    rescued input, host forms or any step of the walk the window took, collapsed task lines (F1) included. Cuts the
    owner's own mode budget took are no narrowing of the window's, but only while that budget is below the window: a
    window at or below the mode's target sets the start bound itself. Under the budget only the window's own steps count:
    the physical fold of this room's uncovered owner rows (F7, needing ordinary memory above the budget) and a host form
    without ``start_room``, which the budget's steps carry (``memory_floor._host_steps``). An unknown window narrows nothing."""
    if not state.known_window:
        return False
    if delivered or mode != preferred:
        return True
    facts = contents[mode][1] or {}
    floor = facts.get("floor") or {}
    target = context_budget.context_mode_limits(preferred, preferred, state.output_reserve)[0]
    budget = (floor.get("budget_allowance_tokens") is not None if "budget_allowance_tokens" in floor else
              context_budget.target_bounds_start(target, state.window_record.total_equivalent, state.output_reserve,
                                                 margin_count=2, input_only=preferred == "low"))
    steps = floor.get("steps") or {}
    cut = any(steps.values())
    owners = budget and not (floor.get("ordinary_unfit") and steps.get("F7"))  # no physical fold: the budget cut alone
    host = facts.get("host_sections_addressed") or ()
    return (bool(cut and not (floor.get("by_budget") and owners))
            or any(not budget or not row.get("start_room") or row.get("held_note_form") for row in host))


def _failed_route_evidence(task: Dict[str, Any]) -> Tuple[Dict[str, Any], Any]:
    from ouroboros.capability_evidence import route_fingerprint

    route, _settings = _context_route(task)
    evidence = SimpleNamespace(
        route_fp=route_fingerprint(
            provider=route["provider"],
            base_url=route["base_url"],
            model=route["model"],
            options=route["options"] or None,
        ),
        status="failed",
        stale=True,
        window_tokens=0,
    )
    return route, evidence


def main_output_reserve_tokens(*, use_local: bool, evidence=None, serving_window=None) -> int:
    """Predict the existing send cap; a trial may supply its changed serving buffer without another read."""
    from ouroboros.loop_llm_call import MAIN_LOOP_MAX_TOKENS

    requested = MAIN_LOOP_MAX_TOKENS
    if use_local:
        from ouroboros.llm_local import local_context_limits
        window = None if serving_window is None else {"confirmed": True, "context_window": serving_window}
        requested = local_context_limits(requested, window)[1]
    from ouroboros.response_limits import ResponseLimit
    return ResponseLimit(**(getattr(evidence, "response_limit", {}) or {})).ceiling(requested)


def route_window(route: Dict[str, Any], evidence: Any, preferred: str) -> Tuple[int, Any, str, bool, WindowRecord]:
    """One route answer's ``(output reserve, working reserve, window basis, bound, window record)`` for every frame."""
    # Keep the fit projection tied to the physical dispatch contract instead of duplicating its output reservation.
    output_reserve = main_output_reserve_tokens(use_local=bool(route.get("use_local")), evidence=evidence)
    route_facts = getattr(evidence, "route_facts", {}) or {}
    working_reserve = route_facts.get("working_reserve_tokens")
    reserve = context_budget.context_mode_limits(preferred, preferred, output_reserve,
                                                working_reserve_tokens=working_reserve)[1]
    scope = route.get("window_observation_fp", evidence.route_fp)
    bound = bool(scope) and (route.get("provider") != "claudexor" or bool((route.get("options") or {}).get("account_fingerprint")))
    return output_reserve, working_reserve, str(route_facts.get("basis") or ""), bound, resolve_window(
        evidence, reserve, bound=bound, observation_fp=scope, load=(route.get("_resolved_target") or {}).get("requested_load_window"))


def _final_view(shown, snapshot, core, mode, room_fact, *, fixed, ratio, window, reserve, output_reserve, window_record,
                start_room, require_admission, work, optional_map, cold_return=False, schemas=(), host_sections=()):
    """Draw the selected room as system text and program data; then add the required handbook.

    A start yields for it (``optional_map``) or names its refusal. Local senders count the sealed request exactly.
    """
    from ouroboros import memory_floor as floor

    story, facts = shown.story, shown.facts
    book = core.required_book_tokens()
    room, room_data, note, unfit, book_note_chars = floor.fit_required_book(shown, book=book, fixed=fixed, ratio=ratio, reserve=reserve,
        output_reserve=output_reserve, window=window, window_record=window_record, mode=mode, work=work() if book else 0,
        lowered=bool(room_fact) and mode == "low", note_window=start_room, admit=require_admission,
        optional_map=optional_map, opening_address=core.opening_program_address, cold_return=cold_return)
    if unfit is not None and (window_record is None or window_record.usable is not None):  # a preparation limit refuses nothing
        raise MinimumViewUnfit("This task's directly required handbook cannot fit beside its ordinary view",
            window_tokens=window, ratio=ratio, required_book_tokens=book, ordinary_view_fits=not cold_return,
            mode=mode, level=shown.level, schemas=schemas, host_sections=host_sections, **unfit)
    if note:
        facts = {**facts, BOOK_NOTE_KEY: note}
    if book and room_fact:
        room_fact = {**room_fact, "book_required": True}
    receipt = floor.view_receipt(snapshot, story, room, floor.with_max_room(
        facts, room_fact, mode, required_book=math.ceil(book * ratio)), room_data=room_data) if snapshot else {}
    return story, room, room_data, receipt, book_note_chars


def _integrating(core: ContextCore, role: Any) -> bool:
    """A view of a focus that integrates (BIBLE P1): no delegated capture, no delegated child's or nanny's ``role``."""
    return not core.delegated_focus and role not in DELEGATED_FOCUS_ROLES


def _mode_host_receipts(selected: str, form_mode: str, rows: Iterable[Mapping[str, Any]],
                        low_maps: Iterable[Mapping[str, Any]], book_maps: Iterable[str]) -> list:
    if form_mode != "low":
        return [row for row in rows if not row.get("held_note_form") and row.get("section_id") not in book_maps]
    if selected == "max":  # Max carries the Body Map whole, a delegated focus's Max too
        return [row for row in rows if row.get("section_id") not in book_maps]
    seen = {row.get("section_id") for row in rows}  # below Max a Map already at its parts stays there
    return [*rows, *(row for row in low_maps if row.get("section_id") not in seen)]


def _fit_host_frame(core, sections, available, prior, schemas, *, selected, preferred, provider, target, reserve, window,
                    boundary, ratio, levels, known_window, frame_view, measure, told, owed, goal, asked, slack,
                    before, story_before, room_before, snapshot, held_heads, low_form, replay, fresh, start, running,
                    retain, tellings_only, ordinary_start, required_book, index_forms, cold_parts, user_content_json):
    """Select one mode's host forms; price each step beside the same memory walk and route frame."""
    from ouroboros import memory_floor as floor
    from ouroboros.local_index_form import text_content, view_texts

    allowances = partial(floor.floor_allowances, window_tokens=window if known_window else None,
        output_reserve_tokens=reserve, target_tokens=target if fresh else None,
        calibration_ratio=ratio, work_room_levels=levels, boundary_tokens=boundary, target_input_only=selected == "low")
    host_allowances = allowances(non_memory_tokens=0)
    least_level, index_deferred = None, False
    def start_price(forms, shown, *, partial=False):
        if index_forms is None or selected != "nano":
            return None
        if index_forms.prices is None:
            initial = section_views(available, prior)
            views = (frame_view(initial, level=before), frame_view(initial, shortest=True),
                     frame_view(initial, telling_only=True)) if snapshot else (floor.NO_VIEW,)
            index_forms.measure(available, list(schemas),
                [(initial, view_texts(v, user_content_json, core)) for v in views],
                measure(initial, story_before, room_before), cold_parts)
        return index_forms.price(available, forms, view_texts(shown, user_content_json, core),
                                 measure(forms, shown.story_chars, shown.room_chars), partial=partial)

    def shortest(forms, physical):  # what a start sends once its own walk took each form before uncovered owner rows
        nonlocal least_level
        shown = least_level and frame_view(forms, level=least_level)
        price = shown and measure(forms, shown.story_chars, shown.room_chars)
        if price is None or price > physical:  # no walk yet, or its level no longer fits beside these host forms
            shown = frame_view(forms, shortest=True)
            least_level = shown.level
            price = measure(forms, shown.story_chars, shown.room_chars)
        return price
    host_saving = owed(measure(section_views(sections, prior))) if asked else 0
    optional_local = ordinary_start and provider == "local" and selected == preferred == "nano" and known_window and not required_book
    nano_reserves = ((window, reserve, context_budget.NANO_MEMORY_RESERVE_TOKENS, context_budget.nano_work_reserve_tokens(window),
                      floor.view_tokens(text_content(user_content_json))) if optional_local else None)

    def index_fits(forms, physical):
        nonlocal index_deferred
        shown = frame_view(forms, shortest=True)
        decision = (False if index_forms.index_form(forms) in index_forms.refused_index_forms else
                    index_forms.index_fits(start_price(forms, shown), math.floor(physical * ratio)))
        if decision is None:
            # If even the cheaper shape's estimate is over, prepare the exact minimum rail. The estimate
            # only asks for a count; it cannot take the index or the work away from this whole offer.
            outlines = index_forms.index_outlines(available)
            index_forms.unpriced_overflow |= measure({**outlines, **forms}, shown.story_chars, shown.room_chars) > physical
            decision = True
        index_deferred |= decision is True
        return decision

    def optional(forms, level=None, reserves=None):
        told_view = lambda: frame_view(forms, telling_only=not running, telling_floor=running,
                                         request_limit=goal, level=level) if snapshot else floor.NO_VIEW
        if optional_local and index_forms is not None:
            return floor.NANO_RESERVES_ROOM  # the mandatory frame walks without spending anything on optional DESIGN
        return floor.optional_excerpt_fits(goal if running else host_allowances[
            'window' if start and not optional_local else 'physical'],
            0 if running else owed(measure(forms)) - slack, (story_before, room_before),
            lambda *memory: measure(forms, *memory), told_view, reserves=reserves, ratio=ratio)

    receipts, _ = floor._host_steps(available, prior,  # every frame starts from what was shown
        optional_reserves=nano_reserves, prefer_map=optional_local, optional_fits=optional,
        index_check=index_fits if index_forms is not None and snapshot is not None and selected == "nano" else None,
        measure=lambda addressed: measure(addressed, story_before, room_before),
        shortest=shortest if snapshot and fresh else None,  # a held view was sent: it keeps its steps
        told=told if snapshot and known_window else None,
        # Held heads yield last, to the window alone (voice setup is a start even with a prepared view).
        held_least=shortest if held_heads and snapshot and known_window and low_form and not replay else None,
        held_bound=host_allowances["window" if start else "physical"],
        window=window if known_window else None, reserve=reserve, ratio=ratio, saving=host_saving,
        slack=max(slack, slack + host_saving - asked) if running else slack,  # a trial's growth buys no host outline
        root=core.section_root, task_id=core.section_task_id, bare=lambda forms: measure(forms),
        allowance=host_allowances["margin" if start else "physical"],
        budget_mode=selected if fresh and host_allowances["budget"] is not None else None,
        window_bound=host_allowances["window"], retain=retain,  # the window's own start bound, whatever target frames the start
        optional_walk=frame_view if snapshot else None, map_held=tellings_only,  # a numberless first pass yields no Map
        # The Map: whole while every memory item of this frame stands at a telling or better beside it (BIBLE P1).
        maps_told=floor.map_test(told, selected, host_allowances["budget"], start=start, walk=lambda forms: frame_view(
            forms, telling_floor=tellings_only, saving=owed(measure(forms))) if snapshot else floor.NO_VIEW))
    fixed = measure(section_views(sections, receipts))
    return fixed, allowances(non_memory_tokens=fixed), receipts, start_price, index_deferred


def _view_projections(core: ContextCore, governance: Mapping[str, Tuple[Any, ...]], user_content_json: str, *, preferred: str,
                      tool_schemas: Optional[List[Dict[str, Any]]], window_tokens: int, known_window: bool, output_reserve: int,
                      ratio: float, start: Optional[str] = None, resident: bool = False,
                      current_messages: Optional[List[Dict[str, Any]]] = None, refuse_by_estimate: bool = True,
                      kept: Optional[Mapping[str, Any]] = None, saving: Optional[Mapping[str, int]] = None,
                      select: Optional[str] = None, kept_sections: Optional[Mapping[str, Iterable[Mapping]]] = None,
                      working_reserve_tokens: Optional[int] = None, window_record: Optional[WindowRecord] = None, work_room_levels: int = 1,
                      envelope_overhead_tokens: int = 0, start_work: bool = False, slack: int = 0, retain: Any = None,
                      admitted: bool = False, provider: str = "", reasoning_effort: str = "", base_url: str = "", api_surface: str = "",
                      sized: Optional[Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]] = None,
                      nano_base: Optional[Tuple[str, ...]] = None, start_saving: int = 0,
                      running_limit: Optional[int] = None, books_must_save: bool = False, books_rung: bool = False,
                      nano_tools: _Schemas = None, low_tools: _Schemas = None, tool_frames: _ToolFrames = None,
                      unsent_start: bool = False, ordinary_start: bool = False, tellings_only: bool = False,
                      choose_level: Optional[Callable] = None, last_forms: bool = False,
                      schema_reference=None, standing_pins: Optional[Tuple[str, ...]] = None,
                      charge_tool_schemas: bool = True, index_forms=None,
                      priced_index_forms: Optional[List[Any]] = None, cold_parts=None, carried_price=None, start_limit: int = 0,
                      low_start: Optional[Callable[[], bool]] = None, to_nano: bool = False) -> Tuple[Dict[str, Tuple[List[Dict[str, Any]], Dict, str]], str]:
    """Fit memory once for all Map forms. Charge required DEVELOPMENT at wire admission, after fitting the ordinary view.
    ``retain`` overrides section capture; ``nano_base`` names standing tools; ``resident`` keeps the given names.
    ``charge_tool_schemas`` prices their wire bytes. ``admitted`` selects the running window rather than the start's.
    ``sized`` reuses (rows, schemas, characters) for the same provider/effort; ``unsent_start`` yields for a required book.
    ``start_limit`` (``response_limits.preparation_limit``) frames a view whose route states no window: it refuses nothing."""
    from ouroboros import memory_floor as floor
    from ouroboros.held_notes import HeldNoteSection, can_replay_frame, frame_key, head_steps
    from ouroboros.local_index_form import offer_design, view_texts
    from ouroboros.memory_view import room_chars, story_chars

    mode, shown_mode = select or start or preferred, start or preferred
    window_tokens, known_window = (start_limit, True) if start_limit else (window_tokens, known_window)
    recount = running_limit is not None and kept is not None and not start_work  # a sent view's measured recount
    running = recount and mode == preferred == "max"  # it began in my human's Max, a delegated focus's too
    whole_core, whole_governance = core, governance
    if core.development_required:
        core = replace(core, development_required=False)
        governance = {name: _governance_blocks(None, core, mode=name) for name in governance}
    form = {m: "low" if core.delegated_focus or m == "nano" else m for m in floor.MODES}  # held notes and receipts
    shape = {m: "low" if m == "nano" else m for m in floor.MODES}  # governance: the Body Map steps only below Max
    snapshot = core.memory_view
    levels = snapshot.spec.work_room_levels if snapshot else work_room_levels
    held_heads = any(isinstance(part, HeldNoteSection) for part in core.dynamic_sections)
    cold_resume, saved = core.held_note_resume is not None, core.held_note_resume or {}
    saved_rows = {row["section_id"]: row for row in saved.get("receipts", ())}
    tools_for, limits = _frame_choices(tool_schemas, resident=resident, nano_base=nano_base, low_tools=low_tools,
        nano_tools=nano_tools, tool_frames=tool_frames, window_record=window_record, window_tokens=window_tokens,
        admitted=admitted, preferred=preferred, output_reserve=output_reserve, working_reserve_tokens=working_reserve_tokens,
        standing_pins=standing_pins, charge_tool_schemas=charge_tool_schemas)
    sections = {m: (*core.semi_stable_sections, *core.dynamic_sections, *core.dynamic_head_sections,
                    *(governance[shape[m]][0] if not isinstance(governance[shape[m]][0], str) else ())) for m in form}
    can_yield_maps = ((kept is None and not cold_resume) or start_work or unsent_start) and _integrating(core, snapshot.spec.role if snapshot else None)
    book_maps = replay_book_maps(sections["low"], saved if kept is None else {}, core, retain=retain)
    low_maps = book_maps if kept is None else [r for r in (kept_sections or {}).get("low", ()) if r.get("section_id") in floor.BOOK_MAPS]
    saved_frame = saved.get("frame") if len(book_maps) == len(saved.get("book_maps", ())) else None  # a list now detailed: refit
    previous = tuple((kept_sections or {}).get(shown_mode, ()))
    room_fact = None  # the start's Max room, named by a view lowered from Max

    held = (kept or {}).get(shown_mode) or floor.inherited_level(snapshot)  # a start's: whole, or a child's parent's
    whole_memory = (story_chars(snapshot, floor.inherited_level(snapshot)), room_chars(snapshot)) if snapshot and held_heads else (0, 0)
    before = choose_level(snapshot, held) if snapshot and choose_level is not None else held
    story_before, room_before = (story_chars(snapshot, before), room_chars(snapshot, before)) if snapshot else (0, 0)

    measure, complete_price = _wire_measure(core, governance, sections, shape, user_content_json, current_messages,
        provider=provider, effort=reasoning_effort, sized=sized, overhead=envelope_overhead_tokens, tool_frames=tool_frames, api_surface=api_surface, schema_reference=schema_reference,
        required=(whole_core, whole_governance) if whole_core.development_required else None, snapshot=snapshot, base_url=base_url)

    def request_cost(selected, sent):
        return measure(selected, sent, {}, *whole_memory) - envelope_overhead_tokens

    def restores_frame(selected, sent, reserve):
        if kept is not None or not (held_heads and saved_frame and selected == saved_frame[0]):
            return False
        current = frame_key(selected, preferred, window_tokens if known_window and not start_limit else 0, window_record,
                            reserve, ratio, request_cost(selected, sent))
        return can_replay_frame(core, saved_frame, current, saved_rows)

    if not (select or start) and saved_frame and saved_frame[0] in floor.MODES:
        restored_mode = saved_frame[0]
        _, reserve, _, _ = limits(restored_mode)
        if restores_frame(restored_mode, tools_for(restored_mode), reserve):
            mode = restored_mode
    asked = (saving or {}).get(shown_mode, 0)  # the shown request's saving, in estimator tokens
    original_fixed = measure(shown_mode, tools_for(shown_mode), section_views(sections[shown_mode], previous))
    _, original_reserve, original_window, _ = limits(shown_mode)
    original_input = original_window - original_reserve

    def credit(window, reserve):
        # Compare admissible input, not the reply reserves: an input-only cap gives no credit.
        return math.floor((window - reserve - original_input) / max(ratio, 0.01)) if known_window else 0

    def owed(fixed, window, reserve):
        return max(0, asked - (original_fixed - fixed) - credit(window, reserve))

    def running_goal(window, reserve):
        return running_limit + credit(window, reserve) if recount else None

    def view(selected, sent, addressed, window, boundary, fixed=None, **walk):  # one frame's memory beside host forms
        fixed = measure(selected, sent, addressed) if fixed is None else fixed
        return floor.render_view_for_mode(snapshot, mode=selected, owner_mode=preferred, window_tokens=window, **walk,
            known_window=known_window, output_reserve=output_reserve, ratio=ratio, non_memory_tokens=fixed,
            # The Max room as the receipt settles it (``with_max_room`` decides its cause), so the floor note of a
            # start memory lowered names what holds the room.
            lowered_from=preferred if selected != preferred else None, start_work=start_work,
            max_room=floor.with_max_room({}, room_fact, selected).get("max_room") or first_contact,
            tool_names=None if tool_schemas is None else sent.chosen, working_reserve_tokens=working_reserve_tokens,
            stated_window_tokens=0 if start_limit else stated.get(selected),  # the note names the window as stated, never the admitted frame
            boundary_tokens=boundary, measure_text=lambda *memory: measure(selected, sent, addressed, *memory) - fixed,
            report_nano_miss=held_heads, prices=prices, choose_level=choose_level)  # my forms on every frame it prices

    stated: Dict[str, Optional[int]] = {}  # each walked mode's window in the start's frame (``frame`` fills it)
    prices: Dict[Any, Any] = {}  # this fit's memo of what its walks price per level, dropped with the fit

    map_parts = partial(lowered_maps, sections["low"], core, retain=retain)  # the Map at its parts and addresses
    # A start walked in Low with a refusal's rung is a refused first send's frame (``_prefer_first_contact``): its note says so.
    first_contact = floor.FIRST_CONTACT_ROOM if books_rung and kept is None and mode != preferred else None
    def books_save(level, window, boundary):
        # Only the frame changes: the Map at its parts. A new memory/host concession may not disguise a switch that costs tokens.
        def price(selected, maps):
            sent = tools_for(selected)
            forms = section_views(sections[selected], _mode_host_receipts(selected, form[selected], previous, maps, floor.BOOK_MAPS))
            same = view(selected, sent, forms, window, boundary, kept=held, level=level) if snapshot else floor.NO_VIEW
            return complete_price(selected, sent, forms, same)
        return price("low", map_parts(low_maps, retain=predicted_section)) < price("max", low_maps)

    if books_must_save and not books_save(held, window_tokens, window_record.boundary if window_record else None):
        return {}, shown_mode
    low_maps = map_parts(low_maps) if books_rung else low_maps  # all that rung has to give; first contact prepares it too

    def telling_fits(selected, sent, window, boundary, reserve, forms, start_room=kept is None, budget=None):
        shown = view(selected, sent, forms, window, boundary, level=floor.telling_level(snapshot)) if snapshot else floor.NO_VIEW
        work = math.ceil(min(boundary or window, window) / context_budget.RECLAIM_LOW_WATER_DIVISOR) * levels if start_room else 0
        price = measure(selected, sent, forms, shown.story_chars, shown.room_chars)  # an unknown window bounds nothing
        return (not known_window or math.ceil(price * ratio) + reserve + work <= window) and (budget is None or price <= budget)

    price_nano, index_deferred = None, False

    def frame(selected):
        nonlocal price_nano, index_deferred
        prior = _mode_host_receipts(selected, form[selected], previous, low_maps, floor.BOOK_MAPS)
        available = sections[selected]
        sent = tools_for(selected)
        target, reserve, window, record = limits(selected)
        replay = restores_frame(selected, sent, reserve)
        if replay:
            prior = _mode_host_receipts(selected, form[selected], saved_rows.values(), low_maps, floor.BOOK_MAPS)
            if "knowledge_index" not in saved_rows:
                available = tuple(part for part in available if part.section_id != "knowledge_index")
        stated[selected] = record.total_equivalent if record and record.usable is not None else None
        boundary = record.boundary if record else None
        fixed, allowances, receipts, price, keep_index = _fit_host_frame(core, sections[selected], available, prior, sent.schemas,
            selected=selected, preferred=preferred, provider=provider, target=target, reserve=reserve, window=window,
            boundary=boundary, ratio=ratio, levels=levels, known_window=known_window, snapshot=snapshot, before=before,
            story_before=story_before, room_before=room_before, held_heads=held_heads, low_form=form[selected] == "low",
            frame_view=partial(view, selected, sent, window=window, boundary=boundary, kept=None if kept is None else held),
            measure=partial(measure, selected, sent), owed=lambda price: owed(price, window, reserve),
            told=partial(telling_fits, selected, sent, window, boundary, reserve), goal=running_goal(window, reserve),
            asked=asked, slack=slack, replay=replay, fresh=kept is None, start=kept is None or start_work, running=running,
            retain=retain, tellings_only=tellings_only, ordinary_start=ordinary_start, required_book=whole_core.development_required,
            index_forms=index_forms, cold_parts=cold_parts, user_content_json=user_content_json)
        if selected == "nano":
            price_nano, index_deferred = price, keep_index
        return sent, fixed, reserve, window, boundary, allowances, receipts

    def index_kept():
        return mode == "nano" and index_deferred

    def estimate_refuses():
        return refuse_by_estimate and not start_limit and kept is None and not cold_resume and current_messages is None and not index_kept()

    sent, fixed, reserve, window, boundary, allowances, receipts = timed(f"fit.frame_{mode}", frame, mode)
    def work():
        return context_budget.request_context_budget(window_tokens=window, output_reserve_tokens=reserve, non_memory_tokens=0,
            target_tokens=limits(mode)[0], margin_count=levels, boundary_tokens=boundary, target_input_only=mode == "low")["working_margin_tokens"]

    if (kept is None or start_work) and mode == "max":
        forms = section_views(sections[mode], receipts)
        def memory_price(level):
            shown = view(mode, sent, forms, window, boundary, level=level) if snapshot else floor.NO_VIEW
            return shown, measure(mode, sent, forms, shown.story_chars, shown.room_chars)
        room_fact = floor.max_start_room(snapshot, rendered_texts(core, forms), render_governance(governance[shape[mode]], forms),
            fixed=fixed, ratio=ratio, forms=forms, window=window, reserve=reserve, work=work(), allowances=allowances,
            schemas=tool_schema_tokens(list(sent.schemas), provider=provider, reasoning_effort=reasoning_effort, api_surface=api_surface),
            memory_price=memory_price, stated=not start_limit)
    running_max_lost = (not (running or tellings_only) and mode == "max" and form[mode] == "max" and known_window and snapshot
                        and kept is not None and not start_work and held_heads and not telling_fits(
                            mode, sent, window, boundary, reserve, section_views(sections[mode], receipts), False))
    if (room_fact and floor.max_room_lost(room_fact)) or running_max_lost:
        # Low for the window: a start's frame tests the Map itself; a sent view past my tellings takes its parts (BIBLE P1).
        mode, low_maps = "low", map_parts(low_maps) if running_max_lost else low_maps
        sent, fixed, reserve, window, boundary, allowances, receipts = timed(f"fit.frame_{mode}", frame, mode)

    def render(forms=None, *, level=None, telling_floor=tellings_only, by_count=False):
        if not snapshot:
            return floor.NO_VIEW
        forms = section_views(sections[mode], receipts) if forms is None else forms
        price = measure(mode, sent, forms)
        return view(mode, sent, forms, window, boundary, saving=owed(price, window, reserve), fixed=price,
                    kept=None if kept is None else held, level=level, final=max(0, owed(price, window, reserve) - slack) if by_count else None,
                    start_saving=start_saving, telling_floor=telling_floor, request_limit=running_goal(window, reserve) if running or telling_floor else None)

    def spare(fit, forms):
        return window - reserve - math.ceil(measure(mode, sent, forms, fit.story_chars, fit.room_chars) * ratio)

    def wire_room(fit):
        forms = section_views(sections[mode], receipts)
        return context_budget.wire_frame_room(measure(mode, sent, forms, fit.story_chars, fit.room_chars), complete_price(mode, sent, forms, fit),
            mode=mode, preferred=preferred, reserve=reserve, window=window, record=limits(mode)[3], admitted=admitted,
            output_reserve=output_reserve, ratio=ratio)

    def overflows(fit=floor.NO_VIEW):  # this frame overfills the known window, and not by the work's length alone (``low_start``: a Low start fits it)
        memory = floor.tokens_of(fit.story_chars) + floor.tokens_of(fit.room_chars)
        return to_nano and mode != "nano" or known_window and (spare(fit, section_views(sections[mode], receipts)) if running or held_heads else
            window - reserve - math.ceil((fixed + memory) * ratio)) < 0 and not (mode == "low" and low_start is not None and low_start())

    def misses_running_goal(fit):
        forms = section_views(sections[mode], receipts)
        return overflows(fit) or measure(mode, sent, forms, fit.story_chars, fit.room_chars) > running_goal(window, reserve)

    def recounted():  # in every mode and focus: my tellings first, then the Map's parts, then memory below a telling
        nonlocal mode, low_maps, sent, fixed, reserve, window, boundary, allowances, receipts
        tried = render(telling_floor=True)
        if misses_running_goal(tried) and (books_save(tried.level, window, boundary) if mode == "max" else len(
                map_parts(low_maps, retain=predicted_section)) > len(low_maps)):  # the Map can still step and save here
            mode, low_maps = "low" if mode == "max" else mode, map_parts(low_maps)
            sent, fixed, reserve, window, boundary, allowances, receipts = timed(f"fit.frame_{mode}", frame, mode)
            tried = render(telling_floor=True)  # from the held level, not from the discarded trial's tellings
        # An unsent trial cannot pin cuts: the unrestricted walk may give some back after a later saving.
        return render() if misses_running_goal(tried) else tried

    shown_maps, running_shown = low_maps, recounted() if recount else None
    # Step down on the frame's own price, without drawing it whole. Nano is the last physical rescue, mid-run only where no Low start fits; a numberless refusal's first pass keeps the frame shown (#4321).
    last = stays = None
    while True:
        # A held view stays where Nano can buy no room. Without heads this is decided before drawing Nano (a cold Nano too; the walk an exact count prices draws it).
        stays = (last is not None and not (held_heads or whole_core.development_required)
                 and window - reserve <= last[3] - last[2] and fixed >= last[1])
        shown = floor.NO_VIEW if not tellings_only and (stays or (mode != "nano" or estimate_refuses() and not held_heads) and overflows()) else running_shown or (recounted() if recount else render())
        if mode == "nano" or tellings_only or not overflows(shown):
            break
        lower = "low" if mode == "max" and (not running or low_start is not None and low_start()) else "nano"
        # A live trial still has to reselect tools and measure its chosen wire reserve.
        if lower == "nano" and kept is not None and admitted:
            prior_view = (running_shown or render()) if shown is floor.NO_VIEW else shown
            last = (sent, fixed, reserve, window, boundary, allowances, receipts, prior_view, wire_room(prior_view), mode)
        mode, running_shown, low_maps = lower, None, shown_maps  # that frame's own Map
        sent, fixed, reserve, window, boundary, allowances, receipts = timed(f"fit.frame_{mode}", frame, mode)
    if held_heads and mode == "nano" and not index_kept() and overflows(shown) and not tellings_only:
        if head_steps(sections[mode], receipts, form="reader",
                                  fits=lambda forms: spare(render(forms, level=shown.level), forms) >= 0):
            fixed = measure(mode, sent, section_views(sections[mode], receipts))
            walked = render()
            shown = render(level=shown.level) if overflows(walked) else walked
    if last_forms and mode == "nano" and shown is not floor.NO_VIEW:  # after everything else, the heads' readers too
        shown = render(by_count=True)
    compare_wire = held_heads or running or whole_core.development_required or nano_tools is not None or tool_frames is not None
    if last is not None and (stays or compare_wire and wire_room(shown) <= last[-2]):
        sent, fixed, reserve, window, boundary, allowances, receipts, shown, _, mode = last
    if estimate_refuses() and overflows(shown):  # local wire admission decides a held index; cold restore reconciles its tools
        core_alone = overflows()  # then a Nano frame without held heads rendered no memory (the loop's cold skip)
        from ouroboros.context_view_facts import refusal_parts  # names what the refused request holds
        raise MinimumViewUnfit("Core, assignment, resident control tools and work room cannot fit" if core_alone
                               else "Protected owner words and the minimum view cannot fit the usable input",
                               fixed_tokens=fixed, memory_tokens=floor.tokens_of(shown.story_chars) + floor.tokens_of(shown.room_chars),
                               reserve_tokens=reserve, window_tokens=window, ratio=ratio, memory_measured=held_heads or not core_alone,
                               mode=mode, level=shown.level, schemas=sent.schemas, host_sections=receipts, countable=not (core_alone or overflows(render(by_count=True))),
                               work_room_tokens=work() if core_alone else 0, parts=refusal_parts(core, sections[mode], receipts, sent.schemas, shown, user_content_json, mode=mode, provider=provider, reasoning_effort=reasoning_effort, api_surface=api_surface))
    def optional_map():  # the required handbook's next yield: optional maps, then an unread Low start's Body Map
        receipts[:] = yield_for_book(sections[mode], receipts, core, retain=retain, maps=can_yield_maps and mode == "low") or receipts
        return measure(mode, sent, section_views(sections[mode], receipts))
    def final_view():
        return _final_view(shown, snapshot, whole_core, mode, room_fact, fixed=fixed, ratio=ratio,
            window=window, reserve=reserve, output_reserve=output_reserve, work=work, window_record=limits(mode)[3], optional_map=optional_map,
            start_room=known_window and (kept is None or start_work), cold_return=cold_resume, schemas=sent.schemas,
            host_sections=receipts, require_admission=kept is None and known_window and current_messages is None and provider != "local")
    try:
        story, room, room_data, receipt, book_note_chars = final_view()
    except MinimumViewUnfit:
        # The ordinary walk above charged no handbook, so a Max (or Low) frame that holds the
        # ordinary view can still refuse the required book while a lowered frame, whose Body Map
        # may step to its parts, holds the same book. Refusing here would make admission
        # non-monotonic in the window: a smaller window lowers to Low and starts, a larger one
        # stays in Max and refuses. A fresh start therefore steps down for the book alone,
        # re-fitting each lower frame, until a frame holds it or none does (#4352).
        if not (whole_core.development_required and kept is None and current_messages is None
                and provider != "local" and not cold_resume and select is None) or mode == "nano":
            raise
        lowered = {"max": "low", "low": "nano"}.get(mode)
        while lowered is not None:
            mode, running_shown, low_maps = lowered, None, shown_maps
            sent, fixed, reserve, window, boundary, allowances, receipts = timed(f"fit.frame_{mode}", frame, mode)
            shown = render()
            try:
                story, room, room_data, receipt, book_note_chars = final_view()
                break
            except MinimumViewUnfit:
                lowered = {"low": "nano"}.get(mode)
                if lowered is None:
                    raise
    counted("view_texts_kept", 2 if snapshot else 0)  # the story and the room text this fit delivers
    whole = shown.level is None or floor.mv.story_is_whole(shown.level)  # the delivered level's own fact: no render
    def capture(m, rows):
        facts = {**receipt, "held_note_request_tokens": request_cost(mode, sent)} if held_heads and m == mode else receipt
        system, observation = capture_system_projection(whole_core, whole_governance[shape[m]], story, room, m,
            section_views(sections[m], rows), rows, whole, shown=shown,
            facts={**facts, "host_sections_addressed": rows} if rows else facts, book_note_chars=book_note_chars)
        return system, observation, room_data
    contents = {m: capture(m, _mode_host_receipts(m, form[m], receipts, low_maps, floor.BOOK_MAPS)) for m in floor.MODES}
    if priced_index_forms is not None:
        actual = None
        if index_forms is not None and price_nano is not None and refuse_by_estimate:
            contents[mode], actual = offer_design(sections[mode], receipts, contents[mode], shown, price_nano,
                partial(capture, mode), index_forms, window=window, reserve=reserve, retain=retain)
        elif price_nano is not None:
            actual = price_nano(section_views(sections[mode], receipts), shown)
        elif carried_price is not None and provider == "local" and mode == "nano":
            addressed = section_views(sections[mode], receipts)
            user, schemas = user_content_json, list(sent.schemas)
            # Match the original planning basis (no round rows), now with the actual recovery projection.
            estimate = _request_tokens(contents[mode][0], user, supplementary_messages_json=core.supplementary_messages_json,
                                       tools=schemas, provider=provider, room_data=room_data,
                                       reasoning_effort=reasoning_effort, base_url=base_url, api_surface=api_surface)
            actual = carried_price.with_view(core, sections[mode], addressed, view_texts(shown, user, core), estimate, schemas)
        priced_index_forms[:] = [] if actual is None else [actual]
    return contents, mode


def _whole_request(core, governance, mode, current_messages=None, texts=None):
    """Uncut selected request for a route's comparable density witness, before any floor step: the request with
    one-letter memory texts (``texts``: the story and room to stand there instead) and the characters the whole
    story (a child's at its parent's level, where its start begins) and room add beyond those letters."""
    from ouroboros.memory_view import room_chars, story_chars
    from ouroboros.memory_floor import inherited_level, program_history_head

    snapshot = core.memory_view
    story, room = (story_chars(snapshot, inherited_level(snapshot)), room_chars(snapshot)) if snapshot else (0, 0)
    form = "low" if mode == "nano" else mode  # the governance a frame carries: the Body Map steps only below Max
    blocks = governance[form] if governance is not None else _governance_blocks(None, core, mode=form)
    messages = _request_rows(_system_blocks(core, blocks, *(texts or ("s" if story else "", "r" if room else "")), mode),
                             core.user_content_json, core.supplementary_messages_json, current_messages,
                             room_data=program_history_head(snapshot))
    return messages, story + room - bool(story) - bool(room)


def _held_request_cost(core, mode, schemas, current_messages, *, provider, reasoning_effort, base_url="", api_surface=""):
    """Price the uncut ordinary view even when a fitting rebind keeps the shown system row."""
    if core.development_required:
        core = replace(core, development_required=False)
    rows, memory = _whole_request(core, None, mode, current_messages)
    size = estimate_context_prompt_tokens(rows, schemas, provider=provider, reasoning_effort=reasoning_effort, chars=True, base_url=base_url, api_surface=api_surface)
    return (size + memory + 3) // 4


# ``memory_floor.start_cause``; ``unmeasured``: a Max start whose route named no window, never a held Max (F1 #10)
START_CAUSES = ("", "memory", "request", "route", "window", "unmeasured", *FIRST_CONTACT_START.values())
UNKNOWN_START = ("unknown", "")  # a restored task's start its continuation did not carry: never the restore's fit


def carried_start(carried: Any) -> Tuple[str, str]:
    """A continuation's stored start (``owner_wait.continuation_state``) as ``ContextFitPlan.start``: the task's own
    (mode, cause), or ``UNKNOWN_START`` when it is missing, malformed or already unknown (a source written before
    the start was carried); nothing is read to recover it."""
    if (isinstance(carried, (list, tuple)) and len(carried) == 2 and carried[0] in ("max", "low", "nano")
            and carried[1] in START_CAUSES):
        return str(carried[0]), str(carried[1])
    return UNKNOWN_START


def restored_start(plan: Any, carried: Any) -> Any:
    """``plan`` holding a continuation's carried start (``carried_start``) and no cold count: a cold restore's new fit is this
    process's capture, never the task's start, so an uncarried one stays unknown through every later checkpoint and rebind."""
    return replace(plan, start=carried_start(carried), cold_sample=None) if isinstance(plan, ContextFitPlan) else plan


@timed_section("fit")
def build_context_fit_plan(
    env: Any,
    core: ContextCore,
    task: Dict[str, Any],
    *,
    preferred_mode: str,
    route_resolver: Callable[..., Tuple[Dict[str, Any], Any]],
    tool_schemas: Optional[List[Dict[str, Any]]] = None,
    reasoning_effort: str = "",
    nano_base: Optional[Tuple[str, ...]] = None,
    tool_registry: Any = None,
) -> ContextFitPlan:
    """The start a task sends: the ordinary one, or in a small window the lighter one my tellings need
    (``start_frames.lighter_start``), built on the route answer the first one read. A restored work takes the frame of
    tools it was saved with. ``nano_base``: a live call's own Nano tools (``_view_projections``)."""
    def built(tool_frame: str, settled: Any = None) -> Tuple[ContextFitPlan, SimpleNamespace]:
        view, schemas = framed(core, tool_schemas, tool_frame, tool_registry, task) if tool_frame else (core, tool_schemas)
        plan, state = _fitted_start(env, view, task, preferred_mode=preferred_mode, route_resolver=route_resolver,
                                    tool_schemas=schemas, reasoning_effort=reasoning_effort, nano_base=nano_base,
                                    tool_registry=tool_registry, settled=settled)
        return replace(plan, tool_frame=tool_frame), state

    saved = (core.held_note_resume or {}).get("tool_frame") if tool_registry is not None else None
    with retained_once():
        plan, state = built(saved if saved in TOOL_FRAMES else "")  # another version may have saved a frame I do not know
        return lighter_start(plan, tool_schemas, tool_registry, lambda frame: built(frame, state)[0])


def _fitted_start(
    env: Any,
    core: ContextCore,
    task: Dict[str, Any],
    *,
    preferred_mode: str,
    route_resolver: Callable[..., Tuple[Dict[str, Any], Any]],
    tool_schemas: Optional[List[Dict[str, Any]]],
    reasoning_effort: str,
    nano_base: Optional[Tuple[str, ...]],
    tool_registry: Any,
    settled: Optional[SimpleNamespace],
) -> Tuple[ContextFitPlan, SimpleNamespace]:
    """Capture route facts, choose the frame and fit one start view, measured in the shape the route's provider and the
    first send's ``reasoning_effort`` give the request (``context_measurement._request_shapes``). Returned with what it
    read of the route; ``settled``, that state of an earlier build, gives the answer and the window without asking again."""
    requested = str(preferred_mode or "").strip().lower()
    preferred = requested if requested in {"low", "max", "nano"} else "max"

    meta = task.get("task_metadata") if isinstance(task.get("task_metadata"), dict) else {}
    user_content = json.loads(core.user_content_json)
    governance = {form: _governance_blocks(env, core, mode=form) for form in ("max", "low")}
    from ouroboros.capability_evidence import evidence_model_route, window_evidence
    from ouroboros.memory_view import start_room, view_role
    from ouroboros.model_slots import served_work_role
    from ouroboros.tool_policy import configured_standing_tools, select_tool_schemas
    from ouroboros.tools.tool_discovery import restore_text_schema_source
    view_task = {**task, "metadata": task.get("metadata") or meta}
    role = view_role(view_task)
    view_kind = DENSITY_VIEW_KINDS.get(role, role)
    # Select density before the single start walk, comparing the whole captured request at the size that can be sent.
    current_messages = (restored := core.held_note_resume or {}).get("messages")
    fresh_chat = (bool(task.get("_is_direct_chat")) and view_kind == "owner_turn" and preferred in {"max", "low"}
                  and not restored and not getattr(route_resolver, "route_fields", None) and nano_base is None)
    if (saved_schemas := restored.get("tool_schemas")) is not None:
        tool_schemas = restore_text_schema_source(tool_schemas, saved_schemas)
        nano_base = tuple(schema["function"]["name"] for schema in tool_schemas)
    rows, memory_chars = _whole_request(core, governance, preferred, current_messages)
    forms = SimpleNamespace(core=core, preferred=preferred, effort=reasoning_effort,
                            task_metadata=task.get("task_metadata", task.get("metadata")),
                            rows=lambda mode, texts: _whole_request(core, governance, mode, current_messages, texts)[0],
                            schemas=lambda mode: list(select_tool_schemas(tool_schemas or [], context_mode=mode, schema_names=nano_base, standing=nano_base is None).schemas))
    schemas = forms.schemas(preferred)
    counted("request_forms")
    levels, sized = start_room(view_task, role), {}
    ordinary_start = ordinary_text_start(core, view_kind, nano_base)
    observer, schema_reads = start_schema_observer(tool_schemas)
    observe = {"schema_reference": observer} if observer is not None else {}
    index_priced: List[Any] = []  # the priced index forms of the walk whose contents this plan returns

    from ouroboros.llm_ollama import OllamaUpgradeRequired

    def answer(ask: Callable[[], Tuple[Dict[str, Any], Any]]) -> Tuple[Dict[str, Any], Any]:
        try:  # a child probes its own route too: its parent's warm evidence is no fact about it
            return ask()
        except OllamaUpgradeRequired:
            raise
        except Exception:
            log.debug("Context-fit route evidence unavailable; preserving Max", exc_info=True)
            # A cold start asks about its next send; the original task may name another route.
            return _failed_route_evidence({**task, **getattr(route_resolver, "route_fields", {})})

    def frame(route: Dict[str, Any], evidence: Any) -> SimpleNamespace:
        """What the start walk reads of one route answer: reserves, the window record, the density and the request's shape."""
        window = settled.window if settled else route_window(route, evidence, preferred)  # every trial fits the same one
        output_reserve, working_reserve, window_basis, bound, window_record = window
        if (tokenizer := density_identity.route_scope(route, evidence)) != getattr(forms, "density_scope", tokenizer):
            forms.cold_sample = forms.cold_parts = None
        forms.density_scope, forms.count_model = tokenizer, route["model"]
        forms.model_role = served_work_role(forms.task_metadata, route.get("model_role") or "main")
        provider, base_url = str(route.get("provider") or ""), str(route.get("base_url") or "")
        api, priced = resolved_api_surface(route), {}
        frames = (fresh_route_tool_frames(tool_registry, rows, tool_schemas, route, priced=priced)
                  if not restored and nano_base is None else None)
        offered, notice = frames(preferred) if frames else (schemas, [])
        composed = [*rows, *notice] if notice else rows
        key = (provider, base_url, api, tuple(s["function"]["name"] for s in offered) if frames else (), tuple(n["content"] for n in notice))
        if key not in sized:  # one count per actual request shape even when the route answers twice
            sized[key] = estimate_context_prompt_tokens(composed, offered, provider=provider,
                                         reasoning_effort=reasoning_effort, chars=True, base_url=base_url, api_surface=api, **observe)
        start_limit = 0 if window_record.usable is not None else preparation_limit(route["model"], bool(route.get("use_local")))
        sendable = density_identity.sendable_estimate((sized[key] + memory_chars + 3) // 4, window_record.usable or start_limit, route["model"])
        ratio = 1.0 if window_basis == "estimator" else _route_calibration_ratio(None, str(evidence.route_fp or ""),
            str(route["model"] or ""), sendable, view_kind=view_kind, local=(route, forms, window_record.usable),
            effort=reasoning_effort, tokenizer=tokenizer)
        limits = tuple((limit.tokens, limit.kind) if limit else None for limit in (window_record.input, window_record.total))
        return SimpleNamespace(route=route, evidence=evidence, output_reserve=output_reserve, working_reserve=working_reserve,
                               window_basis=window_basis, bound=bound, window_record=window_record, ratio=ratio, density_scope=tokenizer,
                               known_window=window_record.usable is not None, start_limit=start_limit, cold_sample=getattr(forms, "cold_sample", None),
                               cold_parts=getattr(forms, "cold_parts", None), window=window,
                               sized=(composed, offered, sized[key]), tool_frames=frames, api_surface=api, priced=priced,
                               walked=(limits, window_record.admitted_floor, output_reserve, working_reserve, ratio, tokenizer,
                                       _custom_ladder(provider, reasoning_effort, api), key[3:],
                                       sends_local_copy(provider, base_url), provider == "local"))

    def project(state, user_content_json, *, priced=index_priced, **options):  # a retry's trial keeps no price (None)
        provider, base_url = str(state.route.get("provider") or ""), str(state.route.get("base_url") or "")
        try:
            return _view_projections(core, governance, user_content_json,
                preferred=preferred, tool_schemas=tool_schemas, window_tokens=state.window_record.total_equivalent,
                known_window=state.known_window, start_limit=state.start_limit, output_reserve=state.output_reserve, window_record=state.window_record,
                working_reserve_tokens=state.working_reserve, provider=provider, reasoning_effort=reasoning_effort,
                sized=state.sized, tool_frames=state.tool_frames, base_url=base_url, api_surface=state.api_surface, nano_base=nano_base, current_messages=current_messages,
                ratio=state.ratio, work_room_levels=levels, priced_index_forms=priced,
                ordinary_start=ordinary_start,
                cold_parts=state.cold_parts if own_count(state.cold_sample, str(state.evidence.route_fp or ""), reasoning_effort) else None,
                **(observe | options))
        except MinimumViewUnfit as unfit:  # the refusal names its serving program and window in effect
            from ouroboros.context_view_facts import refusal_route
            unfit.alternate_start_input = user_content_json != core.user_content_json
            raise refusal_route(unfit, state.route, replace(state.window_record, reserve=unfit.response_reserve_tokens))

    def walk(state, final=True):
        from ouroboros.context_input_selection import fit_start_input
        from ouroboros.local_index_form import StartIndexForms

        new_prices = partial(StartIndexForms.for_start, core, provider=state.route.get("provider") if ordinary_start else "",
            known_window=state.known_window, kept=None, route_fp=str(state.evidence.route_fp or ""),
            model=str(state.route.get("model") or ""), view_kind=view_kind, preferred=preferred,
            instance=getattr(state.window_record.total, "instance_id", ""), reasoning_effort=reasoning_effort,
            model_role=forms.model_role, local_lead=start_local_lead(forms))
        whole_prices = new_prices()
        whole_refusal = None

        def fit(text, **options):
            # The exact minimum is walked inside its full-count slot. Reuse the whole input's batch there;
            # a different assignment (the pointer) needs its own prices, not an estimate borrowed from it.
            nonlocal whole_refusal
            whole = text == core.user_content_json
            try:
                return project(state, text, index_forms=whole_prices if whole else new_prices(), **options)
            except MinimumViewUnfit as refused:
                if whole and whole_refusal is None:
                    whole_refusal = refused  # the unchanged input Retry will offer first, not the later pointer's price
                raise

        local = (forms, state.window_record.usable) if state.route.get("provider") == "local" else None
        forms.observe_exact_view = bool(local and (getattr(state.window_record.total, "instance_id", "")
            or getattr(state.evidence, "server_window", {}).get("instance_id")))
        try:
            return fit_start_input(env, task, core, preferred, fit, local=local,
                                   probe_prices=None if state.tool_frames else whole_prices, accepted_prices=index_priced)
        except MinimumViewUnfit as unfit:
            if final and ordinary_start and whole_refusal is not None and not core.development_required:
                from ouroboros.context_start_advice import advise
                advise(unfit, state, forms, max(1, (state.sized[2] + memory_chars + 3) // 4), view_kind, tool_schemas,
                       StartToolPrice.observed(state.route, state.api_surface, state.priced, observer, schema_reads),
                       lambda trial, **options: project(trial, core.user_content_json, priced=None, **options),
                       whole_refusal=whole_refusal, task=task, env=env, registry=tool_registry, local_reply=partial(
                           main_output_reserve_tokens, use_local=True, evidence=state.evidence))
            raise

    early = settled is None and isinstance(route_resolver, RouteQuestion)  # it times its own wait (``fit.route_wait``) and read
    state = frame(*(settled.route, settled.evidence) if settled else answer(lambda: route_resolver(task, allow_fetch=True) if early else timed(
        "fit.route", route_resolver, task, allow_fetch=True)))
    refused = None
    try:
        contents, initial_mode, delivered = walk(state, not (early and route_resolver.early))
    except MinimumViewUnfit as unfit:  # the early answer's window cannot hold the core: the usual point decides
        if not (early and route_resolver.early):
            raise
        refused, contents, initial_mode, delivered = unfit, {}, "", {}
    guard = early and route_resolver.early and (refused or narrowed_by_window(contents, initial_mode, preferred, state, delivered))
    if guard or not state.known_window:
        # Horizon guard (W2 H4): an answer asked beside the build that would show less than the selected view, or none, is
        # asked again here, at the usual point, and that answer is used (its refusal is final); a walk that reads the same
        # frame is not repeated unless it was refused. A start whose route named no window asks it once more before its first
        # send (F1 #10): that answer is used, a window then known walked like any answer, one that read the route without a
        # window (an account, a reply limit) too; only a failed one (``status`` failed, as a raised ask is) keeps the first; no
        # window is guessed. A first answer whose read failed, live or as the probe's ten-minute failure record, forces a new
        # probe. Without a failed read, the resolver's cache policy still applies.
        failed = not state.known_window and "failed" in (getattr(state.evidence, "status", ""),
                                                         getattr(state.evidence, "read", ""))
        with another_pass():  # a repeat by design, not work done again (``context_health`` names only the latter)
            late = frame(*answer(lambda: route_resolver.again(task, failed=failed) if early else timed(
                "fit.route", route_resolver, {**task, "route_read_again": True} if failed else task, allow_fetch=True)))
            if guard or late.known_window or getattr(late.evidence, "status", "") != "failed":
                if refused is not None or late.walked != state.walked:
                    contents, initial_mode, delivered = walk(late)
                elif late.route["model"] == state.route["model"]:
                    late.priced.update(state.priced)
                state = late
    route, evidence, window_record, known_window = state.route, state.evidence, state.window_record, state.known_window
    # Only the ordinary walk can trigger the guard; the soft hint reads the final binding, even when no rewalk was needed.
    normal, first_contact = None, ""
    if fresh_chat and not delivered and not _custom_ladder(str(route.get("provider") or ""), reasoning_effort, state.api_surface):
        from ouroboros.context_input_selection import opening_owner_turn
        from ouroboros.context_window import first_contact_limits, first_contact_route_scope

        first_contact, cap = first_contact_route_scope(route)
        target = route.get("_resolved_target")
        if (first_contact and schemas and core.memory_view is not None and cap == state.output_reserve
                and (limits := first_contact_limits(target, cap, scope=first_contact))[2] and opening_owner_turn(env, core.memory_view, task)):
            ordinary = contents, initial_mode
            chosen = _prefer_first_contact(core, preferred, ordinary, lambda **options: project(state, core.user_content_json, **options),
                                           target, tool_schemas, limits, state.tool_frames)
            if chosen is not ordinary:
                normal = ordinary
                contents, initial_mode = chosen
    output_reserve, working_reserve, window_basis = state.output_reserve, state.working_reserve, state.window_basis
    ratio, bound = state.ratio, state.bound
    estimates = {}  # projections that read alike are one form of the request
    tail_json = (json.dumps(_request_tail(current_messages), ensure_ascii=False, sort_keys=True)
                 if current_messages is not None else None)

    @timed_section("fit.projections")
    def _projection(mode: str, source=None) -> ContextFitProjection:
        system_content, memory_facts, data = (contents if source is None else source)[mode]
        system_content_json = json.dumps(system_content, ensure_ascii=False, sort_keys=True)
        user_projection = delivered.get(mode)
        form = (system_content_json, user_projection, data)
        if form not in estimates:
            counted("request_forms")
            estimates[form] = _request_tokens(system_content, user_projection or core.user_content_json,
                                              supplementary_messages_json=core.supplementary_messages_json,
                                              current_messages=current_messages, room_data=data,
                                              provider=str(route.get("provider") or ""),
                                              base_url=str(route.get("base_url") or ""), api_surface=state.api_surface)
        estimated = estimates[form]
        return ContextFitProjection(
            mode=mode,
            system_content_json=system_content_json,
            estimated_tokens=estimated,
            calibrated_tokens=int(estimated * ratio),
            calibration_ratio=ratio,
            user_content_json=user_projection,
            **projection_fields(system_content, memory_facts),
            continuation_messages_json=tail_json, room_data=data,
        )

    max_projection, low_projection, nano_projection = (_projection(mode) for mode in ("max", "low", "nano"))
    from ouroboros.memory_floor import start_cause

    def started(source, mode: str) -> Tuple[str, str]:
        facts = source[mode][1]
        # A further advisory fold in a physically lowered view did not lower it; a refused first send's Low is its own cause.
        physical = start_cause(facts) if mode != preferred and facts.get("first_contact_preference") != "maps" else ""
        return mode, physical or FIRST_CONTACT_START.get(facts.get("first_contact_preference"), "") or (
            "unmeasured" if mode == "max" and not known_window else "")

    normal_start = (*(_projection(mode, normal[0]) for mode in ("max", "low", "nano")), normal[1], started(*normal)
                    ) if normal is not None else None

    from ouroboros.memory_view_job import core_fingerprint

    core_payload = {
        "base_prompt": core.base_prompt,
        "bible_md": core.bible_md,
        "body_map": core.body_map,
        "body_map_parts": core.body_map_parts,
        **({"development_md": core.development_md} if core.development_required else {}),
        "semi_stable_text": core.semi_stable_text,
        "host_sections": [part.__getnewargs__()
                          for part in (*core.semi_stable_sections, *core.dynamic_head_sections, *core.dynamic_sections)],
        "dynamic_head_text": core.dynamic_head_text,
        "dynamic_text": core.dynamic_text,
        **({"connections": list(core.connections)} if any(core.connections) else {}),
        **({"supplementary_messages": supplements} if (supplements := json.loads(core.supplementary_messages_json)) else {}),
        "user_content": user_content,
        **({"raw_opening": core.raw_opening} if core.raw_opening is not None else {}),
        **({"development_required": True} if core.development_required else {}),
        "delegated_focus": core.delegated_focus,
        "reference_book_errors": core.reference_book_errors,
        "reference_sources": [(book.book_id, source.source_path, source.sha256)
                              for book in core.reference_books for source in (book.entrypoint, *book.chapters)],
    }
    return ContextFitPlan(
        view_kind=view_kind, cold_sample=state.cold_sample,  # carried to this start's first send
        core_sha256=core_fingerprint(core_payload, core.memory_view),
        preferred_mode=preferred,
        initial_mode=initial_mode,
        model=str(route["model"] or ""),
        provider=str(route["provider"] or ""),
        route_fp=str(evidence.route_fp or ""),
        density_scope=state.density_scope,
        status="confirmed" if known_window else str(evidence.status or ""),
        stale=False if known_window else bool(evidence.stale),
        window_tokens=window_record.total_equivalent,
        output_reserve_tokens=output_reserve,
        working_reserve_tokens=working_reserve,
        window_basis=window_basis,
        user_content_json=core.user_content_json,
        max_projection=max_projection,
        low_projection=low_projection,
        nano_projection=nano_projection,
        model_role=str(route.get("model_role") or "main"),
        model_route=evidence_model_route(evidence, route["model"]) if route["provider"] == "claudexor" else {},
        evidence_source=window_record.source, window_record=window_record, window_witness_bound=bound,
        route_base_url=str(route.get("base_url") or ""), account_pin=str(route.get("account_pin") or ""), account_pin_bound=("account_pin" in route), account_pin_unverified=bool(route.get("account_pin_unverified", False)), account_pin_provisional=bool(route.get("account_pin_provisional", False)),
        route_api_surface=state.api_surface,
        window_evidence=window_evidence(evidence, window_record),
        requested_load_window=window_record.load,  # the load its record was resolved for, never another scope's
        core=core, start_tool_schemas_json=json.dumps(tool_schemas, ensure_ascii=False, sort_keys=True),
        start_tool_price=StartToolPrice.observed(route, state.api_surface, state.priced, observer, schema_reads),
        start_nano_base=nano_base, start_standing_pins=configured_standing_tools(), start_reasoning_effort=reasoning_effort,
        start=started(contents, initial_mode), first_contact=first_contact,
        **(started_in_nano(window_record, output_reserve, state.ratio) if initial_mode == "nano" != preferred else {}),
        first_contact_normal=normal_start,
        start_index_forms=index_priced[0] if index_priced else None,
    ), state
