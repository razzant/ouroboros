"""The round boundary's route handover: live roles and explicit primary choices.

Owns the shared sanitize/fit rebind for a normal round and a post-mail owner act.
Binding and lead publication use the same boundary at both points. A tool-budget
tail binds the retained route without consuming overrides or publishing a fresh lead;
a drained owner act reapplies the durable primary before this round's call.
Call dispatch and fallback attempts remain in loop_model_call; a fresh chat's start
hint is armed, restored and spent at the seams below, which every route rebind and
round call reaches, and so is my human's Max I asked back (``take_max``). Whether a call's send may go without its
tool catalogue, and what its fit then prices, is decided here, read wherever it is used (``catalogue_optional``,
``priced_schemas``; no copy kept).
"""
from __future__ import annotations

import contextlib
import contextvars
import logging
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Dict, Iterator, List, Optional, Tuple

from ouroboros.llm import LLMClient, normalize_reasoning_effort
from ouroboros.tools.registry import ToolRegistry

log = logging.getLogger(__name__)


def _loop():
    """Resolve the shared route hooks through their existing loop bindings."""
    from ouroboros import loop

    return loop


def fallback_candidates(tool_ctx: Any, active_model: str, active_use_local: bool, acting_role: str,
                      waiter: Any) -> List[Tuple[str, str, bool, bool]]:
    """Configured routes other than the acting binding: ``(model, role, use_local, is_primary)``.

    The task's primary binding comes first whenever another route is acting (a failing
    adopted fallback may return to it; the owner never duplicates Main in the chain), then
    the ordered chain. Identity is the complete binding a send would use, the task's own pin included
    (``primary_route_observation._prepared_binding``: a lead's account), so a chain entry with the acting model on
    another account is a real alternative and one on the same account is not. Work under a lead Auto wrote
    (``auto_route.auto_lead``: judged or not) keeps only the rows ``keeps_fallback`` allows: no priced API, no unnamed
    account of a pinned source.
    """
    from ouroboros.auto_route import auto_lead, keeps_fallback
    from ouroboros.config import fallback_candidate_targets, runtime_setting
    from ouroboros.primary_route_observation import _prepared_binding

    chain_local = runtime_setting("USE_LOCAL_FALLBACK", "").lower() in ("true", "1")
    primary = getattr(tool_ctx, "primary_route", None)
    rows = ([(primary["model"], primary["role"], bool(primary["use_local"]), True)]
            if isinstance(primary, dict) and primary.get("model") else [])
    rows += [(target.model_id, f"fallback:{index}", chain_local, False)
             for index, target in enumerate(fallback_candidate_targets(preserve_slots=True))]
    if lead := auto_lead(getattr(tool_ctx, "task_metadata", None)):
        rows = [row for row in rows if row[3] or keeps_fallback(lead, *row[:3])]
    role = acting_role or (primary["role"] if rows and rows[0][3] and rows[0][0] == active_model else "main")
    seen, candidates = {_prepared_binding(tool_ctx, active_model, active_use_local, role, waiter)}, []
    for model, row_role, use_local, is_primary in rows:
        binding = _prepared_binding(tool_ctx, model, use_local, row_role, waiter)
        if binding not in seen:
            seen.add(binding)
            candidates.append((model, row_role, use_local, is_primary))
    return candidates


def working_messages_on_model_switch(messages: List[Dict[str, Any]], old_model: str, model: str, *,
                                     source_target: tuple | None = None, trial: bool = False) -> List[Dict[str, Any]]:
    """Adopt the sanitized history, retaining only the local marks of its discarded native replies."""
    from ouroboros.context_renewal import preserve_native_fold_holds

    return preserve_native_fold_holds(messages, LLMClient.sanitize_reasoning_on_model_switch(messages, old_model, model),
                                      source_target=source_target, trial=trial)


def pending_runtime_route(ctx: Any, model: str, use_local: bool, effort: str) -> tuple:
    """Read the next ordinary call's one-shot choices without consuming them."""
    local = getattr(ctx, "active_use_local_override", None)
    return (getattr(ctx, "active_model_override", None) or model,
            use_local if local is None else local,
            normalize_reasoning_effort(getattr(ctx, "active_effort_override", None), default=effort))


def bind_round_route(tools: ToolRegistry, messages: List[Dict[str, Any]], route: tuple,
                     plan: Any, mode: str, preferred: str, tool_schemas: List[Dict[str, Any]], *,
                     llm: Any = None, pending_tool_budget: bool = False) -> tuple:
    """Bind the round's model/locality/effort and context mode; publish only a fresh route.

    Both round entry and owner mail use this boundary. Tool tails keep their route
    and pending tool overrides until a new call, unless owner mail explicitly moves it.
    """
    from ouroboros.lead_fact import publish_lead

    ctx = tools._ctx
    if not pending_tool_budget:
        from ouroboros.auto_route import kept_effort

        # An effort Auto recommended belongs to the model it chose: a fallback or a switch runs on its own.
        route = (*route[:2], kept_effort(ctx, pending_runtime_route(ctx, *route)[0], route[2],
                                         asked=bool(getattr(ctx, "active_effort_override", None))))
        model, local, effort, plan, mode = _apply_round_route_overrides(
            ctx, tools, messages, route, plan, mode, preferred, tool_schemas, llm=llm)
        effort = kept_effort(ctx, model, effort)  # an owner's model act is read inside
    else:
        model, local, effort = route
    ctx.active_model, ctx.active_use_local, ctx.active_effort = model, local, effort
    ctx.active_context_mode = mode
    if not pending_tool_budget:
        ctx.context_fit_plan = plan
        ctx._restored_context_model_role = None  # ordinary handover ends the saved actor
        ctx._restored_native_load_window = None
        publish_lead(ctx)
    return model, local, effort, plan, mode


def after_mail(limit: Any, plan: Any, mode: str, preferred: str, controls: dict) -> tuple:
    """Reapply a drained owner act before this very call, using the normal fit handover."""
    route = limit.active_model, limit.active_use_local, limit.active_effort
    if not controls.get("owner_model"):
        return *route, plan, mode
    model, local, effort, plan, mode = bind_round_route(
        limit.tools, limit.messages, route, plan, mode, preferred, limit.tool_schemas, llm=limit.llm)
    limit.active_model, limit.active_use_local, limit.active_effort = model, local, effort
    return model, local, effort, plan, mode


def request_fit_current(plan: Any, model: str, use_local: bool, effort: Optional[str] = None, *,
                        previous_effort: str = "") -> bool:
    """Can a prepared fit still price the next send's API and effort?"""
    from ouroboros.context_fit import effort_lengthens_request

    provider = str(getattr(plan, "provider", "") or "")
    surface = getattr(plan, "route_api_surface", "")
    if provider == "openai" and not use_local:
        from ouroboros.llm_attempt import ConnectionUnavailable
        from ouroboros.provider_models import OPENAI_API_SURFACES
        from ouroboros.response_limits import dispatch_target

        try:
            target = dispatch_target(model)
        except ConnectionUnavailable:
            pass  # Dispatch owns the typed refusal; there is no executable API to price.
        else:
            if target["provider"] != provider:  # A different transport cannot use this OpenAI fit.
                return False
            if OPENAI_API_SURFACES[target["api_surface"]] != OPENAI_API_SURFACES.get(surface or "chat_completions", surface):
                return False
    return effort is None or not effort_lengthens_request(
        provider, getattr(plan, "start_reasoning_effort", previous_effort), effort, api_surface=surface)


def _apply_round_route_overrides(ctx: Any, tools: ToolRegistry, messages: List[Dict[str, Any]], route: tuple,
                                 context_fit_plan: Any, active_context_mode: str, preferred_mode: str,
                                 tool_schemas: List[Dict[str, Any]], llm: Any = None) -> tuple:
    """Apply the round boundary's route: a following route's current role binding, then one-shot
    ``switch_model`` choices.

    ``route`` is ``(model, use_local, effort)``. A symbolic primary return also names
    the primary's role, so the rebound fit plan, account and processing binding are the
    primary's own (Auto stays Auto: no observed account becomes a pin); effort intent is
    untouched. The rebind fits the view in the effort this round sends, a switch's new one
    with its new model; an effort alone rebinds only where it can lengthen the request.
    Returns ``(model, use_local, effort, plan, mode)``.
    """
    from ouroboros import route_choice

    selected = getattr(tools._ctx, "_authored_memory_plan", None)
    if selected is not None and selected.core_sha256 == getattr(context_fit_plan, "core_sha256", None):
        context_fit_plan, tools._ctx._authored_memory_plan = selected, None
    previous = route[:2]
    current = route_choice.round_route(ctx, llm, previous)  # a Settings change reaches a following route here
    if current is not None:
        ctx.active_model_override, ctx.active_use_local_override = current
        if not getattr(ctx, "active_role_override", None):  # the mind's own return says why; this is the host's
            route_choice.note_settings_change(ctx, previous[0], current[0], route_choice.follows(ctx.route_choice))
            ctx._pending_handover_reason = "settings_change"
    model, use_local, effort = _loop()._apply_runtime_overrides(ctx, *route)
    role, ctx.active_role_override = getattr(ctx, "active_role_override", None), None
    # An ordinary switch to a server engine sends in the role it was judged in (``control_runtime``), never a held
    # fallback's; unlike a return it records no request and keeps the route's own account.
    switched, ctx._switch_role = (None if role else getattr(ctx, "_switch_role", None)), None
    if role and getattr(ctx, "primary_route", None) and not getattr(ctx, "_owner_model_primary_changed", False):
        from ouroboros.primary_route_observation import record_primary_return_request
        record_primary_return_request(ctx, model, use_local, role)
    if model != previous[0]:
        # Price the destination's sanitized wire, not reasoning it cannot replay.
        messages[:] = working_messages_on_model_switch(
            messages, previous[0], model, source_target=(getattr(ctx, "drive_root", None), getattr(ctx, "task_id", "")))
    if ((model, use_local) != previous or role or switched
            or not request_fit_current(context_fit_plan, model, use_local, effort, previous_effort=route[2])):
        context_fit_plan, active_context_mode = _loop()._rebind_context_fit_plan(
            context_fit_plan, tools, messages, model=model, use_local=use_local, preferred_mode=preferred_mode,
            start_mode=active_context_mode, tool_schemas=tool_schemas, reasoning_effort=effort,
            **({"model_role": role, "model_route": {}} if role else {"model_role": switched} if switched else {}))
    if request_id := getattr(ctx, "_owner_model_request_id", None):
        ctx._owner_model_applied_id, ctx._owner_model_request_id = request_id, None
        ctx._owner_model_primary_changed = False
    return model, use_local, effort, context_fit_plan, active_context_mode


def _unsent_ordinary(plan: Any, tool_ctx: Any, messages: List[Dict[str, Any]]) -> Any:
    """``plan``'s ordinary form in place of its unsent start hint. An armed hint means no request of this work has
    gone, so the facts row its preparation minted for the hinted view (``loop_messages.append_context_facts``: its
    kind, text-bound hash and the line it records) never left either: it goes, and the next preparation mints its own.
    No sent history or owner/control row is touched."""
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, host_row_intact
    from ouroboros.context_view_facts import CONTEXT_FACTS_NAME

    usage = getattr(tool_ctx, "_accumulated_usage", None) or {}
    if line := usage.pop("_context_facts_line", None):
        messages[:] = [row for row in messages if not (row.get(HOST_CONTEXT_KIND_KEY) == CONTEXT_FACTS_NAME
                                                      and host_row_intact(row) and row.get("content") == line)]
        usage.pop("_context_facts_key", None)
    return plan.ordinary_first_contact()


def ordinary_view(plan: Any, tool_ctx: Any, messages: List[Dict[str, Any]]) -> Any:
    """``_unsent_ordinary`` applied where no route rebind follows (a send seam's rebound, a wrap-up): the view row of
    ``messages`` replaced, the task context holding the ordinary plan and its view facts."""
    from ouroboros.loop_model_call import _adopt_view_facts
    from ouroboros.transcript_prefix import rewrite_view

    plan = _unsent_ordinary(plan, tool_ctx, messages)
    messages[:] = plan.reproject_transcript(messages, plan.initial_mode)
    rewrite_view(tool_ctx, getattr(tool_ctx, "task_id", ""), "first_contact_rebound")
    tool_ctx.context_fit_plan, tool_ctx.active_context_mode, tool_ctx.messages = plan, plan.initial_mode, messages
    _adopt_view_facts(tool_ctx, plan, plan.initial_mode)
    return plan


def first_contact_route(plan: Any, start_mode: Optional[str], route: Dict[str, Any], tool_ctx: Any,
                        messages: List[Dict[str, Any]]) -> Tuple[Any, Optional[str]]:
    """The shared route rebind's start-hint seam (``loop_model_call._rebind_context_fit_plan``: a round's handover, a
    walk candidate, a wait's reprepare, the resend after an owner wait, a forced rail's route). An unsent hint stays
    armed while ``route`` still resolves to the scope its fit read, the send seam deciding a key, cap or dialect that
    moves later (``first_contact_guard``); a moved or unresolved route starts from the ordinary form
    (``_unsent_ordinary``), which the rebind then fits and shows. A sent view stays; either way the next observation
    must now bind the new plan's own route, not the original hint's."""
    if not getattr(plan, "first_contact", ""):
        return plan, start_mode
    from dataclasses import replace
    from ouroboros.context_window import first_contact_route_scope

    scope, _cap = first_contact_route_scope(route)
    if scope == plan.first_contact:
        return plan, start_mode
    if plan.first_contact_normal is not None:
        plan = _unsent_ordinary(plan, tool_ctx, messages)
        start_mode = plan.initial_mode
    return replace(plan, first_contact=scope), start_mode


class _FirstContactHint:
    """One round call's physical seam for the start hint, Max trial and direct OpenAI API shape.

    It hears the call's dispatches (``physical_attempt_context.observe_dispatch``): the plan keeps its ordinary form
    until one of this call's attempts with the hinted view is dispatched (a reservation, a send refused before its
    bytes or another call's capture is no send), then keeps none (``ContextFitPlan.first_contact_spent``); an
    identity-bound release of the last such attempt arms it again. Until a send, ``hint(admit)`` refuses a hinted
    candidate the send seam signed for another scope (``context_window.first_contact_rebound``); ``refused`` keeps
    that verdict of the last candidate checked (an adapter may check several in one attempt of the call, or none),
    and only where this call's own refusal reaches ``first_contact_guard`` does ``rebound`` name it for the caller's
    ordinary resend in its place, at ``position``: that attempt's own place in its call (``loop_llm_call`` counts the
    attempts, not the checks), whose limits and pauses the resend keeps; after one, a later attempt keeps the view it
    showed. A Max this call prepared on my ask (``take_max``) has another contract: every physical attempt carrying it
    is checked at its send seam (``max_unfit``), a dispatch not proven gives the next one no exemption, and a refused
    one this call reports (``rebound``) is replaced by its Low fold. Only when the call ends does a dispatch of the
    candidate that seam admitted (``max_heard``), unless an identity-bound release of that same attempt proves it
    unsent, make it the work's view, whatever a later check said; else it leaves (``left``), my ask waiting. The call's
    last such dispatch of its own candidates decides (``went``): a Max a wait's new request replaced stays where that
    replacement never went."""

    def __init__(self, ctx: Any) -> None:
        # API mismatch has priority over view refusal: after a reprice the same view may be admissible.
        self.ctx, self.rebound, self.sent, self.spent, self.left = ctx, False, set(), None, False
        self.refused, self.position = False, 0  # the last check's verdict; the refused attempt's place in its call
        self.api_moved: tuple[str, str] | None = None  # priced API, then the API authorized by the sender
        self.measured_send_started = False
        self.max_wishes_sent: dict[str, object] = {}  # a reprepare replaces the trial, not this call's prior sends
        self.admitted: dict = {}  # candidate hashes, with their own provisional Low retirement if any
        self.went: dict = {}  # their dispatches no release disproved, in order: the Max trial each carried, else None
        self.low_went: dict = {}  # Low retirement snapshots under their own physical attempt IDs
        self.released_low: set = set()
        self.replacement_max: Optional[UnsentMax] = None
        self.prior_max: Optional[UnsentMax] = None  # the Max that went before this Low replacement
        self.processing_replacement: Optional[tuple] = None

    def __call__(self, admit: Any, *, start_hint: bool = True) -> Any:
        def guarded(request: Any) -> Any:
            from ouroboros.context_window import first_contact_rebound

            # The sender has already resolved and authorized this direct OpenAI target. Its private receipt
            # binding names the actual API; we need neither its key nor another Settings read to compare it.
            priced = getattr(request.physical_context, "planned_api_surface", "")
            actual = (getattr(request, "provider_receipt_binding", None) or {}).get("api_surface") if priced else None
            self.api_moved = (priced, actual) if actual and actual != priced and request.provider == "openai" else None
            self.refused = not self.api_moved and (
                (start_hint and not self.sent and first_contact_rebound(request.physical_context))
                or max_unfit(self.ctx, request))
            self.replacement_max = None
            last = (next(reversed(self.went.values()), None)
                    if self.refused and getattr(self.ctx, "unsent_max", None) is not None else None)
            if last is not None or self.prior_max is not None:
                from ouroboros.tools.compact_context import bound_for

                bound = bound_for(request)
                if bound and last is not None and bound == last.sent:
                    self.replacement_max = last  # the refused candidate still named the recipient of the Max that went
                if bound and self.prior_max is not None and bound != self.prior_max.sent:
                    self.prior_max = None  # a known different binding keeps its own preparation even if unsent
            accepted = False if self.api_moved or self.refused else admit(request)
            if accepted is not False and (sha := getattr(request, "candidate_raw_sha256", None)):
                self.admitted[sha] = None
            return accepted
        guarded.start_room = self.start_room  # a Max asked back takes no pages (``local_request_pages``)
        return guarded

    def start_room(self) -> Optional[int]:
        """The work's room the send seam keeps beside the whole reply for a Max this call prepared on my ask
        (``max_unfit``), None without one: such a send to a local server goes as its one notice
        (``local_request_pages.pages_allowed``), so page frames never keep out a Max it would bring back."""
        unsent = getattr(self.ctx, "unsent_max", None)
        return None if unsent is None else int(unsent.work or 0)

    def for_low(self, predicate: Any, trial: Optional[UnsentMax]) -> Any:
        """Bind retirement to this preparation's admitted Low bytes, not the last candidate checked by this call."""
        if isinstance(predicate, partial) and predicate.func == self._admit_low:
            predicate = predicate.args[0]  # a reprepare replaces its old report but keeps the same admission checks
        reports = tuple(trial.reprepared_low_retired) if trial is not None else ()
        if not reports:
            return predicate
        low = partial(self._admit_low, predicate, (trial, reports))
        low.start_room = self.start_room
        return low

    def _admit_low(self, predicate: Any, retirement: tuple, request: Any) -> Any:
        accepted = predicate(request) if predicate is not None else True
        if (accepted is not False and getattr(request.physical_context, "rendered_mode", None) == "low"
                and (sha := request.candidate_raw_sha256) in self.admitted):
            self.admitted[sha] = retirement
        return accepted

    def report_low_retirements(self, abandoned: Any = None) -> None:
        """Report live retirements at exit; the owner of an abandoned send can only append late evidence."""
        from ouroboros.transcript_prefix import count_reasoning_retirement

        ctx, usage = self.ctx, self.ctx.accumulated_usage
        current = usage.get("_reasoning_retired_round")  # the view selected on exit, possibly a subsequent Max
        pending = getattr(abandoned, "ledger_attempt_ids", ())
        late = []
        for attempt_id, (trial, reports) in self.low_went.copy().items():
            sent = set(map(id, reports))
            for report in trial.reprepared_low_retired[:]:
                if id(report) in sent:
                    fact, record, checkpoint = report
                    if attempt_id in pending:
                        late.append((attempt_id, checkpoint))
                    else:
                        count_reasoning_retirement(ctx.tools._ctx, fact, current or record, checkpoint, usage=usage, context=ctx)
            trial.reprepared_low_retired[:] = [report for report in trial.reprepared_low_retired if id(report) not in sent]
        if current is None:
            usage.pop("_reasoning_retired_round", None)
        if late:
            from ouroboros.loop_messages import _emit_checkpoint_event

            logs = ctx.drive_logs
            emit = partial(_emit_checkpoint_event, ctx.event_queue, ctx.task_id, logs() if callable(logs) else logs)

            def report_confirmed(attempt_id):
                for expected, checkpoint in late:
                    if expected == attempt_id:
                        emit({**checkpoint, "physical_attempt_id": attempt_id, "settled_after_its_call": True})

            abandoned.after_confirmed_send(report_confirmed)

    def repeated_move(self, refitted_api: str, *, role: str, ordinary: bool) -> Exception:
        """Only a fresh move during a correctly refitted, unsent ordinary call gives the round back to its loop."""
        from ouroboros.model_wait import ModelWaitInterrupted
        from ouroboros.route_choice import ROUTE_MOVED_WAKE
        from ouroboros.usage_accounting import PhysicalAttemptPreconditionFailed

        if ordinary and self.api_moved and self.api_moved[0] == refitted_api:
            return ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
        return PhysicalAttemptPreconditionFailed("the OpenAI API changed again before its refit request was sent")

    def heard(self, capture: Any) -> None:
        from dataclasses import replace
        from ouroboros.loop_llm_call import MAX_ASK_ATTEMPTS_KEY
        from ouroboros.physical_attempt_context import OBSERVED

        physical = getattr(capture, "physical_context", None)
        if self.ctx is not None:
            trial, heard_max = getattr(self.ctx, "unsent_max", None), max_heard(self.ctx, capture)
            if getattr(capture, "state", "") == "released":
                if capture.attempt_id in self.went and getattr(physical, "rendered_mode", None) == "low":
                    self.released_low.add(capture.attempt_id)
                self.max_wishes_sent.pop(capture.attempt_id, None)
                self.went.pop(capture.attempt_id, None)
                self.low_went.pop(capture.attempt_id, None)
            elif heard_max:  # it carries my Max ask, as a timeout repeat granted over it records
                self.max_wishes_sent[capture.attempt_id] = getattr(self.ctx.tools._ctx, "_max_wish", None)
                usage = self.ctx.accumulated_usage
                usage.setdefault(MAX_ASK_ATTEMPTS_KEY, {})[capture.attempt_id] = capture.candidate_raw_sha256
            sha = getattr(capture, "candidate_raw_sha256", None)
            if capture.state in OBSERVED and (heard_max or sha in self.admitted):
                self.went.setdefault(capture.attempt_id, trial if heard_max else None)
                if (getattr(physical, "rendered_mode", None) == "low" and (report := self.admitted.get(sha)) is not None):
                    self.low_went.setdefault(capture.attempt_id, report)
        if self.ctx is not None and getattr(physical, "planned_api_surface", "") and capture.state in OBSERVED:
            self.measured_send_started = True  # never restart an already-dispatched transport retry budget
        if self.ctx is None or not (getattr(physical, "first_contact_plan", None) or ("", False))[1]:
            return  # a call already returned, or no candidate a hint shaped: a helper's, an ordinary view's
        ctx, plan = self.ctx, self.ctx.context_fit_plan
        if capture.state in OBSERVED:
            self.sent.add(capture.attempt_id)
            if getattr(plan, "first_contact_normal", None) is not None:
                self.spent = (plan.first_contact_spent(), plan.first_contact_normal)
                ctx.context_fit_plan = ctx.tools._ctx.context_fit_plan = self.spent[0]
        elif capture.state == "released" and capture.attempt_id in self.sent:
            self.sent.discard(capture.attempt_id)
            if not self.sent and self.spent is not None and plan is self.spent[0]:  # proven unsent: armed again
                ctx.context_fit_plan = ctx.tools._ctx.context_fit_plan = replace(plan, first_contact_normal=self.spent[1])


@contextlib.contextmanager
def first_contact_guard(ctx: Any, *, replacing: Optional[Tuple[_FirstContactHint, dict]] = None) -> Iterator[_FirstContactHint]:
    """One round call's start-hint seam (``_FirstContactHint``): its own refused send is swallowed for its ordinary
    resend. Its same-recipient Low replacement carries the dispatch observations, not the refused send's permissions.
    One another layer handled (Claudexor's capability retry raises its own error) ends the call as it is."""
    from ouroboros.llm_claudexor import replacing_processing_repair
    from ouroboros.loop_messages import _unsent_facts_row
    from ouroboros.llm_substitution import seeking_continuation
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.physical_attempt_context import observe_dispatch
    from ouroboros.usage_accounting import PhysicalAttemptPreconditionFailed

    hint, abandoned = _FirstContactHint(ctx), None
    if replacing is not None:
        previous, notice = replacing
        hint.went = previous.went
        hint.prior_max = previous.replacement_max
        low_plan = ctx.context_fit_plan
        observed = ctx.accumulated_usage.get("_model_route")
        at = _unsent_facts_row(ctx.messages, ctx.accumulated_usage, ctx.round_idx)
        facts = ctx.messages[at] if at is not None else None
    with (observe_dispatch(hint.heard), seeking_continuation(lambda: _sought(ctx)),
          replacing_processing_repair(previous.processing_replacement if replacing is not None else None)):
        try:
            yield hint
        except PhysicalAttemptPreconditionFailed as exc:
            if not (hint.api_moved or hint.refused) or (hint.api_moved and hint.measured_send_started):
                raise
            hint.rebound = not hint.api_moved  # a stale shape is not a refusal of the Max or start-hint view itself
            hint.position = int(getattr(exc, "attempt_position", 0) or 0)
            if hint.rebound and hint.replacement_max is not None:
                hint.processing_replacement = getattr(exc, "processing_replacement", None)
        except ModelWaitInterrupted as exc:
            if getattr(exc, "receiver_abandoned", False):
                abandoned = exc
            raise
        else:
            hint.api_moved = None  # any refusal handled inside the sender is not an outer rebind
        finally:
            hint.left = not hint.rebound and leave_max(ctx, ended=True)  # the call ended: a Max it never sent leaves
            last = None if hint.rebound else next(reversed(hint.went.values()), None)
            if replacing is not None and last is previous.replacement_max:
                # A route reprepare belongs to that route. The prior Max is history, never a new route's input plan.
                from ouroboros.usage_accounting import last_physical_attempt_capture

                ended = last_physical_attempt_capture()
                released_low = getattr(ended, "attempt_id", None) in hint.released_low
                if (last is hint.prior_max and not hint.api_moved and ctx.context_fit_plan is low_plan
                        and (released_low or ctx.accumulated_usage.get("_model_route") == observed)):
                    if released_low:  # an engine's no-start may name a route that never read the replacement
                        if observed is None:
                            ctx.accumulated_usage.pop("_model_route", None)
                        else:
                            ctx.accumulated_usage["_model_route"] = observed
                    last.reprepared_low_rows.extend(row for row in (notice, facts) if row is not None)
                else:
                    last = None
            if last is not None and last.kept:  # nothing went in place of the Max that did (``_resume_max``)
                hint.left = _resume_max(ctx, last)
            if hint.low_went:
                hint.report_low_retirements(abandoned)
            if hint.max_wishes_sent:
                slot = ctx.tools._ctx
                wish = getattr(slot, "_max_wish", None)
                if wish is not None and any(wish is sent for sent in hint.max_wishes_sent.values()):
                    slot._max_wish = None  # a prior Max went, even if the replacement did not
            hint.ctx = None  # a sender's late outcome, heard in its own thread, changes no later plan


def _sought(ctx: Any) -> str:
    """The row a Max this call prepared seeks in each send's final messages: the binding a Claudexor answer named
    (``compact_context.answered_recipient``), else ""."""
    sent = list(getattr(getattr(ctx, "unsent_max", None), "sent", None) or ())
    return str(sent[3]) if sent[:1] == ["claudexor"] else ""


def adopt_ordinary_first_contact(ctx: Any, disposition: Any) -> Any:
    """The rebound send's replacement, measured again for its own send: the Low fold an unsent Max stood beside
    (``leave_max``, refused there), else the same captured core's ordinary view (``ordinary_view``)."""
    if getattr(ctx, "unsent_max", None) is not None:
        leave_max(ctx, rebound=True)
    else:
        ctx.context_fit_plan = ordinary_view(ctx.context_fit_plan, ctx.tools._ctx, ctx.messages)
        ctx.active_context_mode = ctx.context_fit_plan.initial_mode
    return _loop()._measure_round_main_fit(ctx, automatic_pass_used=bool(getattr(disposition, "automatic_pass_used", False)))


def refit_unsent_api(ctx: Any, disposition: Any) -> Any:
    """Remeasure the unsent round on the currently authorized connection, without carrying its old target."""
    ctx.context_fit_plan, ctx.active_context_mode = _loop()._rebind_context_fit_plan(
        ctx.context_fit_plan, ctx.tools, ctx.messages, model=ctx.active_model, use_local=ctx.active_use_local,
        start_mode=ctx.active_context_mode, tool_schemas=ctx.tool_schemas, reasoning_effort=ctx.active_effort,
        model_role=ctx.model_role, publish=getattr(ctx, "fallback_source", None) is None)
    return _loop()._measure_round_main_fit(ctx, automatic_pass_used=bool(getattr(disposition, "automatic_pass_used", False)))


# My human's Max I ask back (#3343): the window's first lowering stays as it is; once I can act, I choose between that
# Max and the room my fold freed. ``compact_context``'s ``mode:max`` leaves one compact wish on the task context
# (``_max_wish``: the recipient of the send whose view I saw, carried through every continuation), at once when asked
# alone and with a fold only where the boundary applied it (``settle_max_ask``); the next request decides it once
# (``take_max``; the round limit's last one too, ``final_send``), each attempt carrying it is checked (``max_unfit``),
# and at the call's end a send no release disproves keeps it (``max_heard``, ``_keep_max``).
_TOLD = "[Context mode] My human's Max, which I asked back with compact_context mode:max,"
_STAYS = "It stays Low, temporarily, for the window."
# The forced rail's request in flight and its reason (``final_request``): only the round limit's decides my ask.
_FINAL_REASON: contextvars.ContextVar[str] = contextvars.ContextVar("ouroboros_final_request", default="")


@dataclass
class UnsentMax:
    """My human's Max a call prepared on my ask and has not sent: the Low fold it stands beside, the recipient it was
    asked on (``compact_context.bound_for``) and the work's room its start frame kept (window tokens); then the last
    candidate its send seam admitted (``max_unfit``) or why it refused one, and the attempts that dispatched an admitted
    candidate with no release proving them unsent (``dispatched``: the ledger's commitment, its outcome maybe unknown;
    one proven unsent leaves it). The trial is its own until it goes or stays (``_went_max``, ``_keep_max``): its copies
    of the Low rows whose signed reasoning its new system row unbinds (``copies``: each beside its Low row), the rows it
    adds (``rows``: its notice and every facts row written while it stands), its retirement (``retired``: the fact, the
    round's record and Logs checkpoint, the round's record before it) and the slot's rewrite stamps before its own
    (``stamps``: scoped stamps and seams, ``transcript_prefix``), which a candidate's ledger row names as its origins.
    One that went and left for a request a wait prepares anew keeps its plan, stamps and round retirement record
    (``kept``). A Low prepared in its place, early or after a new trial's refusal, keeps its notice, facts and reasoning
    copies provisional until it goes. Its retirement reports (``reprepared_low_retired``) bind to that preparation's
    admitted candidate and its own unreleased dispatch (``_FirstContactHint.for_low``)."""
    low: Any
    mode: str
    sent: list
    work: int
    admitted: str = ""
    why: str = ""
    refused_forms: Tuple[str, ...] = ()
    dispatched: set = field(default_factory=set)
    copies: list = field(default_factory=list)
    rows: list = field(default_factory=list)
    retired: Optional[tuple] = None
    stamps: tuple = (None, None)
    kept: tuple = ()
    reprepared_low_rows: list = field(default_factory=list)
    reprepared_low_copies: list = field(default_factory=list)
    reprepared_low_retired: list = field(default_factory=list)

    def copy_low_reasoning(self, ctx: Any) -> None:
        """Retirement for the replacement must not mutate the rows the sent Max can restore. Its facts row states it as
        the request is prepared; its report (fact, round record, Logs checkpoint) waits for the call's end. Only the
        Low's own dispatch may publish it (``_FirstContactHint``); otherwise ``_resume_max`` restores the old view."""
        from ouroboros.transcript_prefix import reasoning_retirement, retire_unbound_reasoning

        copies, slot, usage = _own_rows(ctx.messages), ctx.tools._ctx, ctx.accumulated_usage
        if copies is not ctx.messages:
            self.reprepared_low_copies.extend((copy, row) for copy, row in zip(copies, ctx.messages) if copy is not row)
            ctx.messages[:] = copies
        if fact := retire_unbound_reasoning(slot, ctx.messages, ctx.tool_schemas):
            current, checkpoint = reasoning_retirement(slot, fact, ctx.messages, round_idx=ctx.round_idx, usage=usage)
            usage["_reasoning_retired_round"] = current
            self.reprepared_low_retired.append((fact, current, checkpoint))


def settle_max_ask(tool_ctx: Any, pending: Any, messages: list) -> list:
    """A Max I asked back beside a fold (``compact_context``) stands only where this boundary applied that fold or found
    nothing to change in it; else a host line says so and the Low stays. A fold the boundary has not taken (still
    queued) keeps its ask."""
    wish = pending.get("max_return") if isinstance(pending, dict) else None
    if wish is None or getattr(tool_ctx, "_pending_compaction", None) is pending:
        return messages
    status = str((getattr(tool_ctx, "_context_view_receipt", None) or {}).get("status") or "unknown")
    if status in ("applied", "no_op"):
        tool_ctx._max_wish = wish
    else:
        _loop()._append_or_merge_user_message(messages, f"{_TOLD} is not asked: the fold it came with was not "
                                              f"applied ({status}). {_STAYS}")
    return messages


def asked_max(ctx: Any) -> Optional[Dict[str, Any]]:
    """My ask waiting for this request's decision (``take_max``): none while a fallback acts for my route or a Max this
    call prepared still waits for its send."""
    wish = getattr(ctx.tools._ctx, "_max_wish", None)
    return wish if (isinstance(wish, dict) and getattr(ctx, "fallback_source", None) is None
                    and getattr(ctx, "unsent_max", None) is None) else None


@contextlib.contextmanager
def final_request(reason: str) -> Iterator[None]:
    """One request of the forced rail for ``reason`` (``loop_forced_finalization._forced_final_answer``), around that
    send alone: only the round limit's decides a Max I asked back (``final_send``); a budget lookahead or its resend,
    another rail's request and a path that sends nothing never reach it."""
    token = _FINAL_REASON.set(str(reason or ""))
    try:
        yield
    finally:
        _FINAL_REASON.reset(token)


def final_send(ctx: Any, physical: Any, send: Any, *, refitted_api: str = "", replacing_max: bool = False) -> Any:
    """The forced rail's send (``loop_forced_finalization._call_forced_model_once``). On the round limit's own request
    (``final_request``) a Max I asked back is decided as on any request of mine, the forced instruction among the rows
    measured and the reply priced as its own wire binds it (``take_max``); taken, its rows say so (``_final_max_facts``)
    and it goes only through its send seam (``first_contact_guard``: the recipient and window it was asked for); refused
    there, or by the engine before any dispatch for a continuation it does not accept (``_held_continuation``), its Low
    goes once in that attempt's place in its call, never under a timeout's repeat: this rail's ordinary last request, on
    the plan that Low had, its rows as they go (the host line why among them) and its tools measured. Where the engine
    refused, no continuation of that source goes with it, so whichever account its own operation is given takes it; the
    refused operation's account and window are no fact of that one. An ask beside a fold queued in my last tool turn is
    not taken: the round limit ends the work before the boundary that applies a fold
    (``loop._run_round_compaction`` follows the limit's check), and a host line says so; the rail and its reason stay.
    Its money is any request's: the ledger admits a send by known spend, whatever its size. A folded Low I could ask no
    Max from (``_unnamed_low``) goes as it was and, refused by the engine the same way, once more as that Low does, its
    second refusal this rail's own. Where I asked back Max, a measured OpenAI send refits a moved API even if its view
    stays Low. Stop, Pause and an unknown outcome reach the caller unchanged, an unsent trial leaving its ask waiting."""
    from types import SimpleNamespace

    tool_ctx = getattr(getattr(ctx, "tools", None), "_ctx", None) if _FINAL_REASON.get() == "round_limit" else None
    queued = getattr(tool_ctx, "_pending_compaction", None)
    unapplied = isinstance(queued, dict) and queued.pop("max_return", None) is not None  # answered here, never later
    if unapplied:
        _loop()._append_or_merge_user_message(ctx.messages, f"{_TOLD} is not taken: the round limit ends the work before "
                                              f"the tool boundary that would apply the fold it came with. {_STAYS}")
    asked = unapplied or getattr(tool_ctx, "_max_wish", None)
    shaped = bool((asked or replacing_max) and getattr(physical, "planned_api_surface", ""))
    folded_auto = not (asked or replacing_max) and _unnamed_low(tool_ctx, physical, ctx.messages)
    if physical is None or not (asked or folded_auto or shaped):
        return send(physical)
    # The rail's own reporting seams (``_went_max`` counts a retirement with them). Its route is the acting one its round
    # bound, an adopted fallback's too, never a walk's trial, so it names no ``fallback_source``: on another route than
    # the view I saw, the send seam refuses my Max by its recipient (``max_unfit``), as it does in any round.
    view = SimpleNamespace(
        tools=ctx.tools, messages=ctx.messages, tool_schemas=getattr(ctx, "tool_schemas", None),
        active_model=ctx.active_model, active_use_local=ctx.active_use_local, active_effort=ctx.active_effort,
        round_idx=ctx.round_idx, accumulated_usage=ctx.accumulated_usage, context_fit_plan=tool_ctx.context_fit_plan,
        active_context_mode=tool_ctx.active_context_mode, fallback_source=None, unsent_max=None,
        model_role=getattr(ctx, "model_role", ""),  # ``llm``: its fit reads the route's record (``priced_schemas``)
        **{name: getattr(ctx, name, None) for name in ("task_id", "drive_logs", "event_queue", "emit_progress", "llm")})
    if unapplied:  # the request as it now goes, its host line counted
        physical = _physical_of(ctx, view, _loop()._measure_round_main_fit(view, automatic_pass_used=False))
    from ouroboros.loop_llm_call import TIMEOUT_REPEAT_KEY
    from ouroboros.model_wait import ModelWaitInterrupted

    if folded_auto:  # the folded Low: this one send is bound, the one that may follow it is not
        with _held_continuation(ctx, view) as held:
            try:
                return send(physical)
            except ModelWaitInterrupted as error:
                if "source" not in held or TIMEOUT_REPEAT_KEY in ctx.accumulated_usage:
                    raise
                position = int(getattr(error, "attempt_position", 0) or 0)
        return _resend_low(ctx, view, send, held, position)
    measured = None
    if asked_max(view) is not None:
        # This sender never raises its reply, and its wire lowers the call's ceiling to the cap its route's plan holds (a
        # local server's share of its window, a model's own maximum), as its send seam counts it.
        measured = take_max(view, _loop()._measure_round_main_fit(view, automatic_pass_used=False),
                            reply=view.context_fit_plan.output_reserve_tokens)
        physical = _physical_of(ctx, view, measured)
    if view.unsent_max is None and not shaped:
        return send(physical)
    result = None, None  # a refusal its seam swallows returns nothing: its Low goes below
    with first_contact_guard(view) as hint, _held_continuation(ctx, view) as held:
        if view.unsent_max is not None:
            _final_max_facts(ctx, view)
            measured = _loop()._measure_round_main_fit(view, automatic_pass_used=False)
            physical = _physical_of(ctx, view, measured)
        try:
            result = send(physical, physical_fit_predicate=hint(lambda _request: True, start_hint=view.unsent_max is not None))
        except ModelWaitInterrupted as error:  # an unbound reprepare: only the engine's refusal of this Max is its Low's
            if "source" not in held or view.unsent_max is None or view.unsent_max.dispatched:
                raise
            view.unsent_max.why = "the engine refused it before any dispatch: it did not accept a continuation it carried"
            hint.rebound, hint.position = True, int(getattr(error, "attempt_position", 0) or 0)
    if hint.api_moved:  # this shape, not the Max request, was refused before send; its wish still stands
        if TIMEOUT_REPEAT_KEY in ctx.accumulated_usage:
            return result
        if refitted_api:
            raise hint.repeated_move(refitted_api, role=view.model_role, ordinary=False)
        measured = refit_unsent_api(view, measured)
        from functools import partial

        return final_send(ctx, _physical_of(ctx, view, measured), partial(send, first_attempt=hint.position),
                          refitted_api=hint.api_moved[1], replacing_max=True)
    if not hint.rebound:
        return result
    leave_max(view, rebound=True)  # its Low without the trial's rows, a host line why
    if TIMEOUT_REPEAT_KEY in ctx.accumulated_usage:
        return None, None
    if shaped:  # the replacement Low may also see the API move after its own fit
        from functools import partial

        low = _loop()._measure_round_main_fit(view, automatic_pass_used=False)
        return final_send(ctx, _physical_of(ctx, view, low), partial(send, first_attempt=hint.position),
                          refitted_api=refitted_api, replacing_max=True)
    return _resend_low(ctx, view, send, held, hint.position)


def _unnamed_low(tool_ctx: Any, physical: Any, rows: List[Dict[str, Any]]) -> bool:
    """Whether the round limit's request is a Low the window took from my human's Max where a fold of mine stands among
    its rows and the view I saw, sent in that Low, lacks only a recipient (``compact_context._max_recipient``): no Max
    could be asked from it."""
    if tool_ctx is None or getattr(physical, "profile", "") != "task_local_low":
        return False
    from ouroboros.tools.compact_context import _max_recipient, view_notes

    observed = getattr(tool_ctx, "_last_context_observation", None) or {}
    return ("recipient" in observed and _max_recipient(observed, getattr(tool_ctx, "context_fit_plan", None),
                                                       getattr(tool_ctx, "active_context_mode", "") or "max")[2]
            and bool(view_notes(rows, own=True)))


def _resend_low(ctx: Any, view: Any, send: Any, held: dict, position: int) -> Any:
    """The round limit's Low, counted as it goes, once in the refused attempt's place: what the engine refused
    (``_held_continuation``) leaves before it is counted."""
    if "source" in held:
        from ouroboros.llm_messages import drop_source_native_messages

        dropped, changed = drop_source_native_messages(ctx.messages, source=held["source"])
        if changed is not None:
            ctx.messages[:] = dropped
    return send(_physical_of(ctx, view, _loop()._measure_round_main_fit(view, automatic_pass_used=False)),
                first_attempt=position)


@contextlib.contextmanager
def _held_continuation(ctx: Any, view: Any) -> Iterator[dict]:
    """Around the round limit's own send, which has no reprepare of its own: a Max asked on a Claudexor answer, pinned or
    Auto (``_sought``), or a Low on plain Auto (``_unnamed_low``). Where the engine refused it before any dispatch for
    its continuations (``llm_claudexor._unstarted_repair``: ``invalid_continuation``, the receipt that the operation of
    that very attempt, a Max's the one carrying the candidate its seam admitted, did not start, that attempt released),
    the source of those continuations is kept (``"source"``) for a Low to go once in its place without them
    (``_resend_low``); the send ends exactly as without this binding. Any other reprepare, of a pinned Low too, keeps
    nothing; a budget wrap-up or another rail never reaches here."""
    import sys
    from ouroboros import task_pacing
    from ouroboros.model_wait import ModelWaitInterrupted, current_model_wait
    from ouroboros.usage_accounting import current_physical_attempt_context

    held, waiter, low = {}, current_model_wait(), getattr(view, "unsent_max", None) is None
    if waiter is None:  # the adapter's own interruption then carries its cause; nothing is kept
        yield held
        return
    role = str(task_pacing.wrapup_model_options(ctx).get("model_role") or "main")  # as the forced send names it

    def hold(kwargs: dict) -> dict:  # ``ModelWait.reprepare`` without a binding, inside the adapter's refusal handler
        if current_physical_attempt_context() is None:
            return kwargs
        observed, error = dict(kwargs.get("_model_observed_route") or {}), sys.exc_info()[1]
        capture, unsent = getattr(error, "physical_attempt_capture", None), getattr(view, "unsent_max", None)
        own = (getattr(getattr(capture, "physical_context", None), "dispatch_account", "") == "auto" if low else
               _sought(view) and unsent.admitted
               and getattr(capture, "candidate_raw_sha256", None) == unsent.admitted)
        interrupted = ModelWaitInterrupted("model_wait_reprepare_required", role=role)
        if (own and observed.pop("_native_reset", False) and getattr(error, "no_start_operation", "")
                and getattr(error, "code", "") == "invalid_continuation" and getattr(capture, "state", "") == "released"):
            held["source"] = str(observed.get("source") or "")
            interrupted.held_native_continuation = True
        raise interrupted

    with waiter.register_reprepare(role, hold):
        yield held


def _final_max_facts(ctx: Any, view: Any) -> None:
    """The round limit's request carrying a Max I asked back, as any request of mine goes: the retirement of signed
    reasoning its trial made (``take_max``) told in a facts line, then a facts row that this request is my human's Max,
    the last mode it states. Earlier rows stay true of their own requests; both are the trial's own rows
    (``UnsentMax.rows``: ``leave_max``). A Max taken had a known window: its mode is plain ``max``."""
    from ouroboros.context_budget import bound_host_row
    from ouroboros.loop_messages import CONTEXT_FACTS_HEADER, CONTEXT_FACTS_NAME
    from ouroboros.transcript_prefix import append_reasoning_retirement_fact

    before = len(ctx.messages)
    append_reasoning_retirement_fact(ctx.accumulated_usage, ctx.round_idx, ctx.messages)
    ctx.messages.append(bound_host_row(CONTEXT_FACTS_NAME, f"{CONTEXT_FACTS_HEADER} round {ctx.round_idx} | "
                                       "mode max | my human's Max I asked back goes in this request"))
    view.unsent_max.rows += ctx.messages[before:]


def _physical_of(ctx: Any, view: Any, measured: Any) -> Any:
    """The forced send's physical context for ``measured`` in ``view``'s plan, as ``_forced_physical_context`` binds
    the plan it measures."""
    from ouroboros.context_fit import _physical_context_for_fit
    from ouroboros.transcript_prefix import with_attempt_prefix

    return with_attempt_prefix(_physical_context_for_fit(measured, view.context_fit_plan), ctx.accumulated_usage, ctx,
                               ctx.messages)


def _own_rows(rows: list, *, retired: bool = False) -> list:
    """``rows`` with its own copy of each row carrying prefix-bound reasoning (``retired``: their signed blocks removed,
    as a pricing trial omits them), else ``rows`` itself: the rows given never change."""
    from copy import deepcopy
    from ouroboros.reasoning_artifacts import prefix_bound_reasoning, retire_prefix_bound_reasoning

    own = [deepcopy(row) if prefix_bound_reasoning(row) else row for row in rows]
    for row in own if retired else ():
        retire_prefix_bound_reasoning(row)  # a row without such reasoning is untouched
    return rows if all(mine is row for mine, row in zip(own, rows)) else own


def take_max(ctx: Any, disposition: Any, *, reply: Optional[int] = None) -> Any:
    """The one decision on a Max I asked back, at the acting route's next request (a walk's trial decides nothing),
    on that very request: a start's own frame of my human's Max (``_max_frame``) with the memory forms I chose, as this
    round measures it on the trial's own rows, must leave the work's room beside the whole reply reserve (``reply``: what
    this sender's wire binds, else the round's). The trial is built on copies: each Low row whose signed reasoning its
    new system row unbinds stands as the trial's own copy, retired where this request departs from the last recorded
    send (``transcript_prefix.retire_unbound_reasoning``), the Low rows keeping theirs. Where Max holds, this call
    carries it, its Low fold beside it (``UnsentMax``) until a send, that retirement told in this request's facts and
    counted only once it went (``_went_max``); else the request stays in that Low as it was, its room free, and a host
    line says why. Returns the request's measure, measured again where the request changed."""
    from ouroboros.tools.compact_context import max_return_refusal
    from ouroboros.transcript_prefix import (ORIGINS_ATTR, SCOPED_SANCTION_ATTR, reasoning_retirement,
                                             retire_unbound_reasoning, rewrite_view)

    tool_ctx, wish = ctx.tools._ctx, asked_max(ctx)
    if wish is None:
        return disposition
    plan, mode, rows, usage = ctx.context_fit_plan, ctx.active_context_mode, list(ctx.messages), ctx.accumulated_usage
    if mode == "max":  # already there: nothing is taken and nothing is said
        tool_ctx._max_wish = None
        return disposition
    why, frame = max_return_refusal(plan, mode), None
    window_low = not why  # a Low the window took from my human's Max, not my human's own Low or Nano
    if window_low:
        try:
            frame, why = _max_frame(ctx, disposition)
        except Exception as exc:  # an optional choice never costs the round its request: Low stays and says why
            log.warning("Max could not be fitted to this request", exc_info=True)
            why = f"its fit failed ({type(exc).__name__})"
    if frame is not None:
        from ouroboros.primary_route_observation import WAITS

        promoted, work, absent, waiting = frame
        trial = UnsentMax(plan, mode, list(wish.get("sent") or ()), work, refused_forms=tuple(absent))
        view = promoted.reproject_transcript(rows, "max")
        ctx.messages[:] = _own_rows(view)
        trial.copies = [(copy, row) for copy, row in zip(ctx.messages, view) if copy is not row]
        ctx.context_fit_plan, ctx.active_context_mode = promoted, "max"
        fact = retire_unbound_reasoning(tool_ctx, ctx.messages, ctx.tool_schemas)  # the trial's copies alone
        if absent or waiting:
            _loop()._append_or_merge_user_message(ctx.messages, f"{_TOLD} carries the memory forms I chose except these, "
                                                  "which this capture does not take: "
                                                  f"{', '.join([*absent, *(form + WAITS for form in waiting)])}.")
            trial.rows.append(ctx.messages[-1])  # without a slot, this helper always appends its own row
        measured = _loop()._measure_round_main_fit(ctx, automatic_pass_used=False)
        why = _room_short(measured, work, provider=str(getattr(plan, "provider", "") or ""), reply=reply)
        if not why:
            ctx.unsent_max = trial
            trial.stamps = tuple(getattr(tool_ctx, name, None) for name in (SCOPED_SANCTION_ATTR, ORIGINS_ATTR))
            rewrite_view(tool_ctx, getattr(tool_ctx, "task_id", ""), "max_return")  # the system row it rebuilds
            if fact is not None:  # this request's facts tell it; the round's record before it comes back if it leaves
                trial.retired = (fact, *reasoning_retirement(tool_ctx, fact, ctx.messages, round_idx=ctx.round_idx,
                                                             usage=usage), usage.get("_reasoning_retired_round"))
                usage["_reasoning_retired_round"] = trial.retired[1]
            return measured
        ctx.context_fit_plan, ctx.active_context_mode = plan, mode
        ctx.messages[:] = rows
    tool_ctx._max_wish = None
    _loop()._append_or_merge_user_message(ctx.messages, f"{_TOLD} is not taken on this request: {why}."
                                          + (f" {_STAYS}" if window_low else ""))
    return _loop()._measure_round_main_fit(ctx, automatic_pass_used=False)


def _room_short(measured: Any, work: int, *, provider: str = "", reply: Optional[int] = None) -> str:
    """Why a Max this round measures leaves too little ("" where it leaves enough): its request as this round counts it
    (``estimated_input_tokens``: this conversation's anchor carries what its last send added to the transcript it was
    prepared from, else the estimator's count at the round's density), beside the whole reply this request asks and the
    work's room (``llm_attempt.main_context_fit_refusal`` at the start line). The reply asked is ``reply`` where the
    sender names what its wire binds (the round limit's forced send), else the round's raised reply, held where the send
    holds it (``context_budget.max_return_reply``); it is charged only where
    the final candidate declares it on the wire: Claudexor's ``max_completion_tokens`` is a logical reserve, not an
    engine payload field, so preparation charges it no more than the send does. A size this route refused is no bound
    here: its cause may have been one row that this request no longer carries (the facts line names it)."""
    from ouroboros.context_budget import max_return_reply

    fit = getattr(measured, "measurement", None)
    record = getattr(fit, "window_record", None)
    asked = max_return_reply(fit.raised_reply_tokens if reply is None else reply,
                             getattr(getattr(record, "total", None), "tokens", None), fit.estimated_input_tokens + work)
    reply = fit.response_reserve_tokens
    original = record
    if provider == "claudexor":
        from ouroboros.llm_substitution import account_bounded_window

        record = account_bounded_window(record, getattr(fit, "window_observation_fp", ""))
        if record is None:
            return "no fresh confirmed window for the account I asked on"
    else:
        reply = max(reply, asked)
    room = None if record is None else record.input_room(reply)
    if room is None:
        return "no known window measured it"
    short = fit.estimated_input_tokens + work - room
    if short > 0 and record is not original and room < original.input_room(reply):
        return f"it needs {short:,} more tokens than the account's confirmed window leaves beside the reply and the work's room"
    return "" if short <= 0 else (f"with the memory forms I chose it needs {short:,} tokens more than the window "
                                  "leaves beside the whole reply reserve and the work's room")


def _short(room: Any) -> str:
    """Why a start's own frame of Max did not hold, in its own measure (``memory_floor.lowered_need``)."""
    if not isinstance(room, dict) or "window" not in room:
        return "no known window says whether Max holds on this route"
    from ouroboros.memory_floor import lowered_need

    cause, need = lowered_need(room)
    return (f"by the host's estimate it needs {need:,} with the body map whole, the work's room and the whole reply "
            f"reserve (cause: {cause}), and the window holds {room['window']:,}")


def _max_frame(ctx: Any, disposition: Any, *, priced_rows: Optional[list] = None) -> Tuple[Any, str]:
    """``((the plan in Max, the work's room, the forms this capture lacks, the ranges that wait), "")``, else
    ``(None, why)``: a start's own frame of my human's Max (BIBLE P1, the start fitter ``context_fit._view_projections``:
    the Body Map whole, the work's room, the whole reply reserve) on this very request at the round's own measure of it,
    with the memory forms I chose applied again in my order (``_view_forms``; each applied once already, a commitment's
    beside my note) on every level the frame prices, so its walk shortens other memory for them (``FormReplay``): a
    list whose parts a level does not hold yet waits there, a range waits beside words of my human it would newly take
    in, and only an address this capture lacks is one it cannot take. A capture that cannot read my memory now refuses
    none. The start's facts stay the start's and the Low fold is left as it is: what only the window cut comes back,
    and nothing I chose does; the caller counts the whole request before it decides (``_room_short``)."""
    import json
    from dataclasses import replace
    from ouroboros import context_fit as cf
    from ouroboros.llm_substitution import account_bounded_window
    from ouroboros.primary_route_observation import form_replay
    from ouroboros.section_floor import own_view, projection_fields

    # Drawn as any form of mine is (``own_view``): a start sent again after a sleep stands aside for this process's
    # capture with its own marks, and the row that completed that start is no row of this one (``rows_of``).
    plan, measured = own_view(ctx.context_fit_plan), getattr(disposition, "measurement", None)
    record = getattr(measured, "window_record", None)
    if record is None or record.usable is None:
        return None, "no known window says whether Max holds on this route"
    account_limited = False
    if plan.provider == "claudexor":
        account_frame = account_bounded_window(record, getattr(measured, "window_observation_fp", ""))
        if account_frame is None:
            return None, "no fresh confirmed window for the account I asked on"
        account_limited = account_frame.usable < record.usable
        record = account_frame
    rows = plan.max_projection.rows_of(ctx.messages if priced_rows is None else priced_rows)
    # A walk that charges signatures it cannot replay may fit Max only by needlessly shortening memory.
    # Try pricing without those blocks first, but credit them only if this very frame unbinds them all.
    if priced_rows is None and (priced := _own_rows(rows, retired=True)) is not rows:
        trial, _ = _max_frame(ctx, disposition, priced_rows=priced)
        if trial is not None:
            from ouroboros.reasoning_artifacts import prefix_bound_reasoning
            from ouroboros.transcript_prefix import departure

            candidate = trial[0].reproject_transcript(rows, "max")
            found = departure(ctx.tools._ctx, candidate, ctx.tool_schemas)
            if found is not None and not any(map(prefix_bound_reasoning, candidate[:found[0]])):
                return trial, ""
    core = plan.core if plan.core.held_note_resume is None else replace(plan.core, held_note_resume=None)
    ratio = float(measured.measurement_density or 1.0)
    overhead = (0 if measured.reprojection_input_tokens is None
                else measured.reprojection_input_tokens - measured.raw_input_tokens)
    replay = form_replay(ctx.tools._ctx)  # one capture: each level's replay once, for price and render alike
    contents, mode = cf._view_projections(
        core, {form: cf._governance_blocks(None, core, mode=form) for form in ("max", "low")}, plan.user_content_json,
        preferred=plan.preferred_mode, start="max", start_work=True, resident=True, tool_schemas=ctx.tool_schemas,
        current_messages=rows, window_tokens=record.total_equivalent, known_window=True, window_record=record,
        output_reserve=plan.output_reserve_tokens, working_reserve_tokens=plan.working_reserve_tokens, ratio=ratio,
        envelope_overhead_tokens=overhead, provider=plan.provider, reasoning_effort=ctx.active_effort,
        base_url=plan.route_base_url, api_surface=getattr(plan, "route_api_surface", ""), choose_level=replay,
        charge_tool_schemas=priced_schemas(ctx) is not None)
    room = (contents["max"][1] or {}).get("max_room")  # the Max frame's own fact, also where the start walk stepped down
    if mode != "max":  # the start's own frame already lowered: its contents are Low's story, never a Max to label
        return None, ("the account's confirmed window is tighter: " if account_limited else "") + _short(room)
    system, facts, data = contents["max"]
    shown = plan.max_projection
    tokens = cf._request_tokens(system, plan.user_content_json, current_messages=rows, room_data=data,
                                provider=plan.provider, base_url=plan.route_base_url,
                                reasoning_effort=ctx.active_effort, api_surface=getattr(plan, "route_api_surface", ""))
    start = {key: shown.memory_facts[key] for key in ("max_room", "first_contact_preference") if key in shown.memory_facts}
    promoted = replace(plan, initial_mode="max", max_projection=replace(
        shown, system_content_json=json.dumps(system, ensure_ascii=False, sort_keys=True), room_data=data,
        continuation_messages_json=json.dumps(cf._request_tail(ctx.messages), ensure_ascii=False, sort_keys=True),
        estimated_tokens=tokens, calibrated_tokens=int(tokens * ratio), calibration_ratio=ratio,
        **projection_fields(system, {**facts, **start})))
    # Every form I chose stands on the trial Max, its walk shortening other memory for them; the caller counts the
    # whole request once (``take_max`` / ``_room_short``). An existing form is never refused for its price: an expansion
    # I addressed stays mine even where it leaves no room — then the whole ask stays Low, my selection untouched.
    absent, waiting = (list(replay.absent), replay.waiting(facts)) if replay is not None else ([], [])
    return (promoted, int((room or {}).get("work") or 0), absent, waiting), ""


def max_unfit(ctx: Any, request: Any) -> bool:
    """The send seam of a Max this call prepared (``take_max``), on every physical attempt carrying it: its final
    candidate must go to the recipient it was asked on, as this very request resolved it (``compact_context.bound_for``:
    provider, model, the account the send names and the opaque binding of its physical target; on Claudexor, pinned or
    Auto, the row the answer I saw left, carried in its final messages, and that account's window) and, counted as the
    send counts it (an exact local count, else the estimator's count of these bytes at their measured density), still
    leave the work's room and the whole reply reserve in the window (``llm_attempt.main_context_fit_refusal`` at the
    start line). An earlier attempt's dispatch, proven or not, exempts no later one, and a size this route refused before
    bounds nothing here: its cause may have been one row this request no longer carries. True, the reason kept for the
    Low fold that goes once in that attempt's place (``leave_max``), where it may not."""
    unsent, physical = getattr(ctx, "unsent_max", None), getattr(request, "physical_context", None)
    if unsent is None or getattr(physical, "rendered_mode", "") != "max":
        return False
    from ouroboros.tools.compact_context import bound_for

    bound = bound_for(request)
    unsent.why = (
        "nothing proved it would reach the connection and account I asked on" if not bound else
        "the request was not measured in the asking account's window" if (request.provider == "claudexor"
             and bound[:-1] == unsent.sent[:-1] and bound[-1] != unsent.sent[-1]) else
        "it was not bound for the connection and account I asked on" if bound != unsent.sent else
        "no known window measured it" if physical.capacity_total_tokens is None and not request.context_window_tokens_exact else
        _max_send_short(request, unsent.work))
    unsent.admitted = "" if unsent.why else str(request.candidate_raw_sha256 or "")
    return bool(unsent.why)


def _max_send_short(request: Any, work: int) -> str:
    """Recheck fresh account evidence and the final wire count, without changing the ordinary request's record."""
    from dataclasses import replace
    from ouroboros.llm_attempt import main_context_fit_refusal, main_context_response_reserve
    from ouroboros.llm_substitution import account_bounded_window

    window = "the window"
    if request.provider == "claudexor":
        physical = request.physical_context
        record = getattr(physical, "window_record", None)
        account_frame = account_bounded_window(record, physical.window_observation_fp)
        if account_frame is None:
            return "no fresh confirmed window for the account I asked on"
        reserve = main_context_response_reserve(request)
        if account_frame.input_room(reserve) < record.input_room(reserve):
            window = "the account's confirmed window"
            request = replace(request, physical_context=replace(physical, window_record=account_frame))
    over = main_context_fit_refusal(request, start_room=work)
    return (f"as it went out it needed {-int(over['free_tokens']):,} tokens more than {window} leaves beside the whole "
            "reply reserve and the work's room" if over is not None else "")


def max_heard(ctx: Any, capture: Any) -> bool:
    """A ledger fact of a candidate the send seam admitted for a Max this call prepared (``max_unfit``): its dispatch,
    the host's commitment to send it, stands from then on (``UnsentMax.dispatched``); an identity-bound release of that
    same attempt proves it unsent, so it never counts as a send. True where the capture was such a fact."""
    from ouroboros.physical_attempt_context import OBSERVED

    unsent, state = getattr(ctx, "unsent_max", None), getattr(capture, "state", "")
    if unsent is not None and state == "released" and capture.attempt_id in unsent.dispatched:
        unsent.dispatched.discard(capture.attempt_id)
        return True
    if (unsent is not None and unsent.admitted and state in OBSERVED
            and getattr(capture, "candidate_raw_sha256", None) == unsent.admitted):
        unsent.dispatched.add(capture.attempt_id)
        return True
    return False


def _went_max(ctx: Any, unsent: UnsentMax) -> None:
    """What a Max that went changes (a dispatch of an admitted candidate no release disproved), whether it stays or its
    call goes on without it: the forms its notice named are retired, and its retirement of signed reasoning is counted as
    a send's is (``transcript_prefix.count_reasoning_retirement``), once however often one call prepared it."""
    from ouroboros.transcript_prefix import _break_identity, count_reasoning_retirement

    tool_ctx = ctx.tools._ctx
    if unsent.refused_forms:
        tool_ctx._view_forms = [form for form in tool_ctx._view_forms if form not in unsent.refused_forms]
    if unsent.retired is not None and getattr(tool_ctx, "_reasoning_retirement_break", None) != _break_identity(
            unsent.retired[2]):
        count_reasoning_retirement(tool_ctx, *unsent.retired[:3], usage=ctx.accumulated_usage, context=ctx)


def _keep_max(ctx: Any, parked: Optional[UnsentMax] = None) -> None:
    """A Max whose call ended with a dispatch of an admitted candidate no release disproved: it is the work's view from
    then on and the ask is answered, whatever that request's outcome; an unknown one gives no second decision, and the
    work's later requests go as ordinary ones do. One ``parked`` (``_resume_max``) already counted what it changed."""
    from ouroboros.loop_model_call import _adopt_view_facts

    unsent, tool_ctx, ctx.unsent_max = parked or ctx.unsent_max, ctx.tools._ctx, None
    if parked is None:
        _went_max(ctx, unsent)
    tool_ctx._max_wish, tool_ctx.context_fit_plan, tool_ctx.active_context_mode = None, ctx.context_fit_plan, "max"
    tool_ctx.messages = ctx.messages
    _adopt_view_facts(tool_ctx, ctx.context_fit_plan, "max")


def _resume_max(ctx: Any, unsent: UnsentMax) -> bool:
    """The last send proves the view, not a preparation: a Max that went and left for a request a wait prepared anew
    (``leave_max``), when that call ended with nothing dispatched in its place (the replacement stopped, failed or was
    released). Its plan, its copies of the Low rows, its stamps and its round record come back over the rows as they now
    stand (a row added since stays, the request's system row is the Max's again; its own rows never left), and it is the
    work's view without counting its retirement again (``_keep_max``). False: nothing is left."""
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, HOST_TEXT_SHA_KEY
    from ouroboros.context_view_facts import CONTEXT_FACTS_NAME, FRESH_FACTS_KEY
    from ouroboros.transcript_prefix import ORIGINS_ATTR, SCOPED_SANCTION_ATTR

    plan, stamps, retirement = unsent.kept
    ahead = {id(row): copy for copy, row in unsent.copies}
    for copy, row in unsent.reprepared_low_copies:
        ahead[id(copy)] = ahead.get(id(row), row)
    candidates = {id(row) for row in unsent.reprepared_low_rows}
    usage = ctx.accumulated_usage
    for row in ctx.messages:
        if id(row) not in candidates or row.get(HOST_CONTEXT_KIND_KEY) != CONTEXT_FACTS_NAME:
            continue
        if usage.get(FRESH_FACTS_KEY) == row.get(HOST_TEXT_SHA_KEY):
            usage.pop(FRESH_FACTS_KEY, None)
        if usage.get("_context_facts_line") == row.get("content"):
            for key in ("_context_facts_line", "_context_facts_key", "_context_facts_round"):
                usage.pop(key, None)
    ctx.messages[:] = plan.reproject_transcript(
        [ahead.get(id(row), row) for row in ctx.messages if id(row) not in candidates], "max")
    ctx.context_fit_plan, ctx.active_context_mode = plan, "max"
    for name, stamp in zip((SCOPED_SANCTION_ATTR, ORIGINS_ATTR), stamps):
        setattr(ctx.tools._ctx, name, stamp)
    if retirement is None:
        usage.pop("_reasoning_retired_round", None)
    else:
        usage["_reasoning_retired_round"] = retirement
    _keep_max(ctx, unsent)
    return False


def leave_max(ctx: Any, *, rebound: bool = False, ended: bool = False) -> bool:
    """A Max this call prepared leaves: its Low fold back in the view with the Low rows, the round's retirement record and
    the rewrite stamps as they were (the cache observations it dropped stay dropped, a reservation conservative until a
    send observes them). Where nothing of it went, admitted or not, its own rows leave too, so no later request states a
    Max that never left. Where an attempt of this call carried it (``dispatched``: refused once received, or not known)
    those rows are that request's history and stay (``_went_max``); the next request borrows nothing of that attempt, its
    account and window checked anew. Refused at its send seam on an attempt this call itself reports (``rebound``:
    ``adopt_ordinary_first_contact``, ``final_send``), a host line says so and the ask is answered, that Low going once in
    the refused attempt's place; else (the call ended unsent, a layer below handled a refusal itself, or a wait prepares
    its request anew) the ask waits, unsaid, for the work's next request; one that went before such a wait comes back
    where that call ends with nothing dispatched in its place (``kept``, ``_resume_max``). Where the call ended
    (``ended``), one that went stays the work's view instead, whatever a later check said (``_keep_max``): False,
    nothing left."""
    unsent = getattr(ctx, "unsent_max", None)
    if unsent is None:
        return False
    if ended and unsent.dispatched:
        _keep_max(ctx)
        return False
    from ouroboros.context_budget import HOST_TEXT_SHA_KEY
    from ouroboros.context_view_facts import FRESH_FACTS_KEY
    from ouroboros.transcript_prefix import ORIGINS_ATTR, SCOPED_SANCTION_ATTR

    usage, tool_ctx, ctx.unsent_max = ctx.accumulated_usage, ctx.tools._ctx, None
    if unsent.dispatched and not ended:  # reprepare or rebound: what went may yet stay (``_resume_max``)
        unsent.kept = (ctx.context_fit_plan, tuple(getattr(tool_ctx, name, None)
                                                  for name in (SCOPED_SANCTION_ATTR, ORIGINS_ATTR)),
                       usage.get("_reasoning_retired_round"))
    ctx.context_fit_plan, ctx.active_context_mode = unsent.low, unsent.mode
    back, own = {id(copy): row for copy, row in unsent.copies}, set()
    if unsent.dispatched:
        _went_max(ctx, unsent)
    else:
        own = {id(row) for row in unsent.rows}
        if usage.get(FRESH_FACTS_KEY) in [row.get(HOST_TEXT_SHA_KEY) for row in unsent.rows]:
            usage.pop(FRESH_FACTS_KEY, None)  # the facts row it marks leaves
    ctx.messages[:] = unsent.low.reproject_transcript(
        [back.get(id(row), row) for row in ctx.messages if id(row) not in own], unsent.mode)
    for name, stamp in zip((SCOPED_SANCTION_ATTR, ORIGINS_ATTR), unsent.stamps):
        setattr(tool_ctx, name, stamp)  # the Low's ledger rows name their own seams, never the trial's rebuild
    if unsent.retired is not None:  # the round's record before the trial: a later facts row tells only what was so
        if unsent.retired[3] is None:
            usage.pop("_reasoning_retired_round", None)
        else:
            usage["_reasoning_retired_round"] = unsent.retired[3]
    if rebound:
        tool_ctx._max_wish = None
        _loop()._append_or_merge_user_message(ctx.messages, f"{_TOLD} did not go on this attempt: {unsent.why}. {_STAYS}")
    return True


def catalogue_optional(ctx: Any, role: Optional[str] = None) -> bool:
    """Whether this call's send may go without its tool catalogue (``tools_optional``): only when no other configured
    route could take the round once this route refuses the request (owner, 04.12: what works today keeps working;
    a model that takes no tools converses instead of failing every message). It is the round's own walk admission
    for a refused request (``loop_model_call._fallback_route_follows`` with ``refused``, as
    ``loop_transport.fallback_chain_allowed`` reads a ``bad_request``); a walk's candidate holds the routes after it
    (``walk_rest``, set where the walk prepares it); a forced rail's one call (its acting ``role``,
    ``task_pacing.wrapup_model_options``) reads the round's routes alike. Never kept: each physical attempt and the fit
    or lookahead that prices it read it here, from the route on ``ctx`` and the routes then left for the round."""
    from ouroboros.loop_model_call import _fallback_route_follows, _route_follows, output_recovery

    rest = getattr(ctx, "walk_rest", None)  # a walk's candidate: the walk's rows after it, tried bindings no route
    tried = (ctx.accumulated_usage.get(output_recovery.KEY) or {}).get("tried", ()) if rest and getattr(
        ctx, "output_recovery_fallback", False) else ()
    return not (_fallback_route_follows(ctx, refused=True, role=role) if rest is None else _route_follows(rest, tried))


def priced_schemas(ctx: Any, role: Optional[str] = None) -> Any:
    """The catalogue a fit estimate prices for this call's send (``context_measurement.measure_main_fit``): none where
    the send may go without it (``catalogue_optional``; ``role``: a forced rail's acting role) and the route's saved
    native Ollama record states its model takes no tools (``llm_ollama_policy.held_without_tools``), as that send
    then withholds it; otherwise ``tool_schemas`` as sent. An unresolved route prices its catalogue, and only a route
    whose record says no tools asks for the call's value."""
    schemas = getattr(ctx, "tool_schemas", None)
    if not schemas or getattr(ctx, "active_use_local", False):
        return schemas
    from ouroboros.llm_ollama_policy import held_without_tools

    try:
        held = held_without_tools(ctx.llm._resolve_remote_target(ctx.active_model))
    except Exception:
        return schemas
    return None if held and catalogue_optional(ctx, role) else schemas
