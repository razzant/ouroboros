"""LLM tool loop: call model, execute tools, repeat until final response."""

from __future__ import annotations

from ouroboros.config import runtime_setting  # noqa: F401 -- the loop module keeps its historical import surface for the L-B leaves

import functools  # noqa: F401 -- the loop module keeps its historical import surface for the L-B leaves
from ouroboros.owner_model import apply_current
import queue
import pathlib
import time  # noqa: F401 -- the loop module keeps its historical import surface for the L-B leaves
from dataclasses import dataclass, field, replace  # noqa: F401 -- the loop module keeps its historical import surface for the L-B leaves
from typing import Any, Callable, Dict, List, Optional, Tuple

import logging

from ouroboros.llm import LLMClient, normalize_reasoning_effort, add_usage  # noqa: F401 -- the loop module keeps its historical import surface for the L-B leaves
from ouroboros import task_pacing  # noqa: F401 -- the loop module keeps its historical import surface for the L-B leaves
from ouroboros.config import adaptive_quorum, get_context_mode, get_light_model, get_task_review_mode, resolve_effort  # noqa: F401 -- the loop module keeps its historical import surface for the L-B leaves
from ouroboros.review_cycles import REASON_REVIEW_CYCLES_EXHAUSTED  # noqa: F401 -- the loop module keeps its historical import surface for the L-B leaves
from ouroboros.outcomes import REASON_DELIVERY_CONTROL_DEGRADED, REASON_OWNER_REQUESTED_FINALIZATION, RESULT_INFRA_FAILED, extract_final_answer, reviewable_effect_projection, turn_has_reviewable_effects  # noqa: F401 -- the loop module keeps its historical import surface for the L-B leaves
from ouroboros.observability import new_execution_id  # noqa: F401 -- the loop module keeps its historical import surface for the L-B leaves
from ouroboros.observability import task_timing_scope, timed_phase
from ouroboros.context_timing import measured_sections, section_spans
from ouroboros.llm_observability import round_starts, round_window, standard_retry_marker, work_attempt
from ouroboros.tool_policy import CAPABILITY_OMISSION_HEADER, format_capability_omissions, initial_tool_schemas  # noqa: F401 -- the loop module keeps its historical import surface for the L-B leaves
from ouroboros.tools.registry import ToolRegistry
from ouroboros.llm_claudexor import ModelTurnState
from ouroboros.model_wait import OWNER_WORDS_WAITING, ModelWaitInterrupted, pause_control_kind
from ouroboros.loop_completion_schema import (append_ordinary_tool_reply, drain_before_completion, hold_selection_for_context,
                                              owe_revision, refused_door_end, resolve_completion_selection)
from ouroboros._usage_wait import receiver_abandonable
from ouroboros.held_note_relay import revalidate_restored
from ouroboros.reply_source import append_opening_reply
from ouroboros.chat_chain import written_out
from ouroboros import loop_output_exhaustion as output_recovery, unsent_fallback_wait, working_checkpoint
from ouroboros.context import build_user_content  # noqa: F401 -- the loop module keeps its historical import surface for the L-B leaves
from ouroboros.context_compaction import compact_tool_history_llm, context_reclaim_transcript_sha256  # noqa: F401 -- the loop module keeps its historical import surface for the L-B leaves
from ouroboros.deadline_utils import parse_deadline_ts, utc_now  # noqa: F401 -- the loop module keeps its historical import surface for the L-B leaves
from ouroboros.utils import estimate_tokens, sanitize_tool_result_for_log, truncate_review_artifact  # noqa: F401 -- the loop module keeps its historical import surface for the L-B leaves
from ouroboros.usage_accounting import (
    BillingAuthorityUnavailable,
    BudgetExceeded,
    ControlAuthorityUnavailable,
    PhysicalAttemptContext,  # noqa: F401 -- the loop module keeps its historical import surface for the L-B leaves
    PhysicalAttemptPreconditionFailed,  # noqa: F401 -- the loop module keeps its historical import surface for the L-B leaves
    invalidate_task_cache_splits,
    last_physical_attempt_capture,  # noqa: F401 -- the loop module keeps its historical import surface for the L-B leaves
)
from ouroboros.task_finalization import TERMINAL_ORIGIN_HOST_NOTICE, TERMINAL_ORIGIN_HOST_SALVAGE, TERMINAL_ORIGIN_MODEL_FINAL  # noqa: F401 -- historical import surface for the L-B leaves
from supervisor.owner_stop import (
    _mark_owner_stop_control_drained,  # noqa: F401 -- the loop module keeps its historical import surface for the L-B leaves
    _narrow_round_deadline,  # noqa: F401 -- the loop module keeps its historical import surface for the L-B leaves
    _owner_stop_control_is_current,  # noqa: F401 -- the loop module keeps its historical import surface for the L-B leaves
    _owner_stop_window_elapsed,  # noqa: F401 -- the loop module keeps its historical import surface for the L-B leaves
)

from ouroboros.loop_tool_execution import (
    StatefulToolExecutor,
    handle_tool_calls,
    prune_reclaim_trace_refs,  # noqa: F401 -- the loop module keeps its historical import surface for the L-B leaves
    reclaim_trace_refs,  # noqa: F401 -- the loop module keeps its historical import surface for the L-B leaves
)
from ouroboros.loop_llm_call import TIMEOUT_REPEAT_KEY, RESTORED_UNKNOWN_ROUND_KEY, call_llm_with_retry, emit_llm_usage_event, forced_response_is_incomplete, forced_response_parts, provider_no_call_source  # noqa: F401 -- the loop module keeps its historical import surface for the L-B leaves
from ouroboros.loop_llm_call import HOST_DISPATCH_WITHHELD, TRANSPORT_WAIT_REDIAL_KEY, timeout_repeat_blocked  # noqa: F401
from ouroboros.failure_classification import (avoid_profiles_scoped, carry_round_wait, held_acting_refusal, interrupted_retry_after,
                                              pace_round_loss, save_round_wait, stamp_transport_wait_redial_flags)
from ouroboros.transport_custody import legacy_resume_held, legacy_transport_round, prepare_legacy_round, round_provider_outcome_unknown
from ouroboros.primary_route_observation import ROUND_REFUSALS_KEY, round_failure_words, terminal_display_cause
from ouroboros.preflight_receipts import canonical_data_root
from ouroboros.context_anchor import CONTEXT_REFUSAL_ROUND_KEY
from ouroboros.context_renewal import notes_as_input
from ouroboros.window_learning import NANO_STEP_KEY, last_step, note_bound_route, unbound_route
from ouroboros.openai_chat_dispatch import CUSTOM_RECEIPTS_USAGE_KEY
from ouroboros.transcript_prefix import count_history_change, observe_send as _observe_transcript_send, settle_rewrite_reread
from ouroboros.transcript_prefix import retire_main_reasoning as _retire_main_reasoning  # noqa: F401 -- shared send boundary
from ouroboros.delegate_hold import (
    close_hold as _delegate_hold_close,
    latch_after_unknown as _delegate_hold_latch,
    round_top as _delegate_hold_round_top,
)
from ouroboros.model_concurrency import capacity_refusal
from ouroboros.loop_transport import (
    continue_unknown_transport as _continue_unknown_transport, engine_unanswered,
    TransportWaitEpisode,  # noqa: F401 -- the loop module keeps its historical import surface for the L-B leaves
    end_episode_budget as _end_episode_budget,  # noqa: F401 -- the loop module keeps its historical import surface for the L-B leaves
    PRIMARY_REFUSAL_KINDS,
    fallback_chain_allowed as _fallback_chain_allowed,  # noqa: F401 -- resolved by loop_model_call._recover_failed_round at call time
    finalize_now_transport_terminal as _finalize_now_transport_terminal,  # noqa: F401 -- the loop module keeps its historical import surface for the L-B leaves
    last_assistant_text as _last_assistant_text,
    provider_failure_hint,
    provider_terminal_fallback_text as _provider_terminal_fallback_text,
    reconcile_transport_wait as _reconcile_transport_wait,  # noqa: F401 -- resolved by loop_model_call._recover_failed_round at call time
    task_deadline_epoch as _task_deadline_epoch,  # noqa: F401 -- the loop module keeps its historical import surface for the L-B leaves
    settle_wait_mark, transport_wait_step as _transport_wait_step,
)
from ouroboros.pricing import estimate_cost_optional  # noqa: F401 -- the loop module keeps its historical import surface for the L-B leaves
from ouroboros.budget_pause import load_budget_pause, resume_paused_loop
from ouroboros.owner_wait import load_owner_wait, park_for_left_review, resume_native_loop, wait_after_tools
from ouroboros.owner_wait_store import wait_for_store
from ouroboros.native_task_wait import deliver_owed as deliver_owed_task_wait
from ouroboros.presence_continuation import (
    conversation_lost as _presence_conversation_lost,
    lost_conversation_terminal as _presence_lost_terminal,
)

log = logging.getLogger(__name__)


def _retain_received_answer(content, limit_ctx, tools, repair_step=None, *, chosen=False) -> bool:
    """Keep a whole prose answer as the task's candidate (``chosen``: the one its consumer already selected), saved at
    its ``candidate`` boundary (``loop_delivery._prepare_delivery_candidate``) and resumed as one
    (``resume_candidate``): before its diagram repair is sent (``repair_step``: retained only once saved, and a
    resumed candidate shows what that repair recorded and never sends it again), and before the control or refusal
    the repair met takes its own rail. A resumed Pause or a lost worker delivers it without asking its author again, a
    forced rail retains it, a Stop keeps it unsent (#4927). False when nothing was retained."""
    from ouroboros.finalization_timing import finalization_child_scope
    from ouroboros.loop_delivery import _prepare_delivery_candidate
    try:
        with finalization_child_scope():
            retained, _ = _prepare_delivery_candidate(content, tools, limit_ctx, limit_ctx.llm_trace, explicit=chosen,
                                                      resumed=False, repair_step=repair_step)
    except Exception:
        log.warning("The received answer was not retained before its control", exc_info=True)
        return False
    return retained and getattr(tools._ctx, "_delivery_candidate", None) is not None


def _first_display(content, limit_ctx, tools, emit_progress, *, chosen=False, author=None):
    """New visible words as first shown (#4927): their optional diagram repair is bought only once they are kept and
    saved (``_retain_received_answer``; ``chosen``: a finish answer its consumer selected), else they go as written.
    An answer with a recorded author (``mermaid_repair.authoring_route``) can be repaired only on that send as it
    went. An earlier selection without that proof (``author={}``) is checked without guessing a send or replay row.
    A control or refusal met meanwhile takes its own rail with the answer kept as the repair's row left it; the answer
    is kept first, saved naming that row (``mermaid_repair.pending_locator``), so a row that cannot be read then never
    loses it nor displaces what was met first: its resume reads the row (a returned Pause at once, an error the loop's
    own). An answer one-shot facts returned that these words displace is shown first only while controls read open:
    after the check, or once a held Pause returns (a Stop, a forced rail or a cold park leaves it unshown). A finish a
    place's own focus turn keeps as its record buys no repair (``unposted_record``). Returns ``(True, words, kept)`` to
    go on (``kept``: the candidate already holds these words, with the evidence binding of their receipt; None: they
    stay unspoken, unchecked), or ``(False, result, False)``: that rail's result (None: the next round asks)."""
    from ouroboros.delivery_facts import answer_quiet, noted, show_repaired, show_replaced_answer, unposted_record
    from ouroboros.mermaid_repair import authoring_step, delivered_text, written_by
    if answer_quiet(tools, explicit=chosen):
        return True, content, None  # words that stay unspoken: no diagram work at all
    ctx, kept = tools._ctx, []
    step = authoring_step(ctx) if author is None else author["step"] if written_by(author) else None
    prior = getattr(ctx, "_delivery_candidate", None)
    was_noted = noted(prior)

    def keep_first():  # chosen new visible bytes whose original is durably kept: only then is the repair sent
        if _retain_received_answer(content, limit_ctx, tools, step, chosen=chosen):
            kept.append(True)
        return bool(kept)

    def displaced():  # what ``_no_tool_final_answer`` shows for a replacement made here (none: nothing), controls open
        show_replaced_answer(prior, was_noted, getattr(ctx, "_delivery_candidate", None), emit_progress,
                             limit_ctx.llm_trace)
    try:
        shown = delivered_text(ctx, content, field="answer", step=step, author=author,
                               before_send=lambda: not unposted_record(tools) and keep_first())
    except Exception as met:  # the received answer is kept first, saved naming its repair's row (unsaved: as before)
        retained = bool(kept) or keep_first() or chosen or _retain_received_answer(content, limit_ctx, tools)

        def show():  # these words as that row left them; unreadable: the store's error
            show_repaired(tools, limit_ctx.llm_trace, delivered_text(ctx, content, field="answer", step=step,
                                                                      replay=True, author=author))
        unread = False
        if retained:
            limit_ctx.resume_candidate = True  # its control's park resumes it as the kept candidate
            try:
                show()
            except Exception:  # what was met first keeps its rail; a resume reads the row its saved locator names
                log.warning("The kept answer's repair row was unreadable before its rail", exc_info=True)
                unread = True
        if not isinstance(met, ModelWaitInterrupted):
            raise  # money, authority and the store's errors: the loop's own handlers
        if (controlled := _handle_model_wait_control(limit_ctx, met)) is not None:  # the repair's, not its author's
            text, usage, forced = controlled
            return False, (text, usage, _merge_finalization_trace(limit_ctx.llm_trace, forced)), False
        if not retained:  # a held or warm Pause returned with nothing kept: the next round asks
            return False, None, False
        if unread:
            show()  # the Pause returned: that row read now, its error the loop's own
        displaced()  # it returned: the retained answer goes as resumed
        return False, _finalize_loop_candidate(None, limit_ctx, tools, emit_progress, resume_candidate=True), False
    if kept:  # the kept answer, as its repair left it: the same candidate, named by these bytes
        show_repaired(tools, limit_ctx.llm_trace, shown)
    displaced()  # also after a save that failed: that replacement too leaves the next rail no prior to show
    return True, shown, bool(kept)


def _held_display(content, limit_ctx, tools):
    """New prose while a held answer's selection is owed: it is shown as progress and offered by its digest
    (``hold_completion_response``), so its diagrams are checked, and a rejected one corrected once, before both; the
    words shown, offered and selectable are one prepared text (#4927). That correction is sent only once the words
    as written are so held and saved as a spent round's (``post_batch``, ``pause_round``: an interim update's), and
    so are they when a control closes while diagrams that parse are checked, or their row cannot be read, before
    that rail: a Pause, refusal or lost worker resumes at the next round with them offered as that repair's row left
    them (``delivery_facts.settle_repair``), asking their author nothing again, and the kept answer keeps its
    version and binding, also when it holds the same words. A Stop leaves them unsent; a Wrap up or deadline
    delivers the kept answer on its own rail, never them as this round's. Once a held Pause returns, that
    provisional pair leaves where it stands (rows a control appended stay) with what its hold set, and the caller
    holds the prepared words as before, corrected ones saved held first. A private control body or quiet words go as
    written. A control takes its rail (a returned Pause reads the row); a refusal or the store's error propagates.
    Returns as ``_first_display``."""
    from ouroboros.delivery_facts import answer_quiet, note_checked, private_control_body
    from ouroboros.loop_delivery import hold_completion_response
    from ouroboros.mermaid_repair import authoring_step, delivered_text, pending_locator
    ctx, messages, trace, pairs = tools._ctx, limit_ctx.messages, limit_ctx.llm_trace, []
    raw, step = _extract_plain_text_from_content(content), authoring_step(ctx)
    if answer_quiet(tools) or private_control_body(tools, raw):
        return True, content, None
    flags = [(ctx, "_completion_held_sha256"), (ctx, "_completion_pair_appended"), (ctx, "_completion_pair_private"),
             (ctx, "_completion_held_file_receipt"),
             (ctx, "_delivery_control_required"), (ctx._delivery_candidate, "control_episode_seen"),
             (limit_ctx, "budget_tail"), (limit_ctx, "spent_round"), (ctx, "_delivery_repair"), (ctx, "_display_checked")]
    before, published = [getattr(owner, name, None) for owner, name in flags], trace.get("delivery_candidate")

    def hold(text):  # held and offered as the caller holds them, saved for the next round: True once saved
        at = len(messages)
        hold_completion_response(text, tools, limit_ctx, trace, response_start=at)
        pairs.append((at, messages[at:]))
        limit_ctx.budget_tail, limit_ctx.spent_round = "no_tool", True  # the words as written owe their repair's row:
        ctx._delivery_repair = (pending_locator(ctx, step, ctx._completion_held_sha256, held=True) if text == raw
                                else None)
        if text != raw:  # corrected words: this emission's one repair is spent, a proof their offering keeps
            note_checked(ctx, text, held=True)
        return working_checkpoint.save_or_log(limit_ctx, "post_batch")

    def drop():  # the pair leaves where it still stands
        at, rows = pairs.pop()
        if len(messages) >= at + len(rows) and all(row is mine for row, mine in zip(messages[at:], rows)):
            del messages[at:at + len(rows)]
    try:
        shown = delivered_text(ctx, raw, field="answer", step=step, before_send=lambda: hold(raw))
    except Exception as met:  # words not yet held (diagrams that parse, a row unread) are held first, then its rail
        if not pairs:
            hold(raw)
        if not isinstance(met, ModelWaitInterrupted):
            raise  # money, authority and the store's errors: the loop's own handlers
        if (controlled := _handle_model_wait_control(limit_ctx, met)) is not None:
            text, usage, forced = controlled
            return False, (text, usage, _merge_finalization_trace(trace, forced)), False
        shown = delivered_text(ctx, raw, field="answer", step=step, replay=True)
    if pairs:
        drop()
        if shown != raw:  # what a lost worker restores until the caller's own hold is the prepared text
            hold(shown)
            drop()
        for (owner, name), value in zip(flags, before):
            setattr(owner, name, value)
        if published is None:
            trace.pop("delivery_candidate", None)
        else:
            trace["delivery_candidate"] = published
    return True, content if shown == raw else shown, False


def _finalize_loop_candidate(content, limit_ctx, tools, emit_progress, *, after_tools=False, assistant_message=None,
                             resume_candidate=False):
    """One completion request owner, with ordinary first/direct prose compatibility."""
    from ouroboros.loop_delivery import hold_completion_response, observe_completion_hold
    if assistant_message is not None and (unfinished := output_recovery.unfinished_reply(limit_ctx, assistant_message)) is not False:
        return unfinished  # a typed cut or tool-call finish: never selected, consumed or parked as an answer
    ctx = tools._ctx
    content = written_out(ctx, content)  # here first: nothing has kept, reviewed or bound the answer's bytes yet
    if resume_candidate:
        content = ctx._delivery_candidate.full_text
    if resume_candidate and (ctx._delivery_candidate.finalization_control == "owner_revision_required"
                             or ctx._delivery_candidate.overtaken or _owner_generation_changed(ctx)):
        _release_for_owner_followup(ctx, limit_ctx.llm_trace)
        if getattr(ctx, "_completion_selected", None) is not None:  # its finish, whose diagram repair was cut, goes with it
            hold_selection_for_context(tools, limit_ctx, origin="resume", words=("owner_input_changed",))
            return None
        if ctx._delivery_candidate.finalization_control != "owner_revision_required":  # else its author was told
            owe_revision(tools, limit_ctx, limit_ctx.llm_trace)
        observe_completion_hold(tools, limit_ctx, "resume", "owner_input_changed")
        return None
    from ouroboros.delivery_facts import note_checked, offer_checked
    from ouroboros.loop_delivery import selection_required
    kept = beside = None  # a kept answer's repaired bytes keep its evidence binding (``_prepare_delivery_candidate``)
    # ``shown``: this call's words as first shown with their diagrams checked, a proof their own offers keep below
    shown = content if resume_candidate and offer_checked(ctx, ctx._delivery_candidate) else None
    if (not resume_candidate and not after_tools and getattr(ctx, "_completion_request", None) is None
            and getattr(ctx, "_completion_selected", None) is None):
        beside = selection_required(tools)  # held prose, shown and offered beside the kept answer it leaves as it was
        go_on, content, kept = (_held_display(content, limit_ctx, tools) if beside
                                else _first_display(content, limit_ctx, tools, emit_progress))
        if not go_on:
            return content
        shown = None if kept is None else content
    if (selected := resolve_completion_selection(tools, limit_ctx, content, emit_progress=emit_progress)) is None:
        return None
    origin = "resume" if resume_candidate else "selection" if selected else "prose"
    # A park records its hold; after tools, no selection ends only at a final schedule refusal.
    if not selected and (after_tools or park_for_left_review(tools, limit_ctx, content, emit_progress, origin)):
        return refused_door_end(tools, limit_ctx, after_tools=True) if after_tools else None
    if selected:  # what came since its own request, the round top's drain held (``drain_before_completion``)
        content = ctx._delivery_candidate.full_text
        chosen, shown = ctx._completion_selected, content if offer_checked(ctx, ctx._delivery_candidate) else None
        author = chosen.get("_drafted_by", chosen.get("_answer_route"))
        if (not resume_candidate and chosen.get("action") == "finish" and not chosen.get("wake_silent")
                and shown is None):  # words a finish chose that this offering never showed checked: new ones (a
            # literal, a reply_later's prose), or words kept unspoken; its own checked offer goes again
            go_on, content, picked = _first_display(content, limit_ctx, tools, emit_progress, chosen=True, author=author)
            if not go_on:
                return content
            shown = None if picked is None else content
    response_start = len(limit_ctx.messages)
    ctx._completion_pair_appended = False
    result = _no_tool_final_answer(
        content, limit_ctx, limit_ctx.llm_trace, tools, limit_ctx.incoming_messages,
        limit_ctx.owner_msg_seen, emit_progress, explicit_candidate=selected, resume_candidate=resume_candidate,
        kept_candidate=bool(kept),
    )
    if result is None:
        if ctx._completion_pair_appended and not selected and not ctx._completion_pair_private:
            _emit_round_progress(content, {"content": content}, emit_progress, limit_ctx.llm_trace)
        ctx._completion_selected = None
        ctx._presence_completion = None
        candidate = getattr(ctx, "_delivery_candidate", None)
        plain_followup = candidate is not None and candidate.owes_no_selection
        if not plain_followup and candidate is not None:
            candidate.control_episode_seen = True
            ctx._delivery_control_required = True
        if not plain_followup:
            # The resolver already supplied the exact assistant+host pair on a held prose round.
            if not ctx._completion_pair_appended:
                hold_completion_response(content, tools, limit_ctx, limit_ctx.llm_trace, kept=True,
                                         response_start=response_start, selected=selected)
        if assistant_message is not None and not selected:
            # Enrich only this round's complete held row; earlier equal answers keep their own continuation.
            for row in limit_ctx.messages[response_start:]:
                if row == {"role": "assistant", "content": content}:
                    row.update(output_recovery.kept_assistant_fields(assistant_message))
    note_checked(ctx, content, checked=shown is not None, kept=not beside, held=ctx._completion_pair_appended)
    return result


def _finish_tool_tail(limit_ctx, tools, emit_progress, *budget):
    """A completed batch's tail. A finish it selected (or a restored one, still staged) is ready work: it meets the
    candidate's fresh evidence, then only money that is actually gone, then its own gates, and returns without the
    budget tail buying a wrap-up or a pause over it; held, the full budget decision precedes the next send. Any other
    batch keeps the budget decision first and has nothing to finalize."""
    staged = getattr(tools._ctx, "_completion_request", None)
    if not (getattr(tools._ctx, "_completion_selected", None) or isinstance(staged, dict) and not staged.get("reply_later")):
        return (_finish_tool_round_budget(limit_ctx, *budget)
                or _finalize_loop_candidate(None, limit_ctx, tools, emit_progress, after_tools=True))
    _prepare_post_tool_budget_context(tools, limit_ctx, limit_ctx.llm_trace, *budget[2:])
    return (_finish_tool_round_budget(limit_ctx, *budget, context_prepared=True, ready_finish=True)
            or _finalize_loop_candidate(None, limit_ctx, tools, emit_progress, after_tools=True)
            or _finish_tool_round_budget(limit_ctx, *budget, context_prepared=True))


def _dispatch_tool_batch(limit: _RoundLimitContext, tools: ToolRegistry, tool_calls: list,
                         executor: StatefulToolExecutor, transport_wait: Any, ended_by: Any = None) -> None:
    """Run the batch (``ended_by``: a control met before it closes it unstarted); a typed park keeps its closed
    results, and a warm return rejoins the tail."""
    try:
        handle_tool_calls(
            tool_calls, tools, limit.drive_logs, limit.task_id, executor,
            limit.messages, limit.llm_trace, limit.emit_progress, tool_schemas=limit.tool_schemas,
            fit_candidate=functools.partial(_measure_tool_result_batch, tools._ctx, next_send=limit, trial_money={},
                round_id=f"{limit.accumulated_usage.setdefault('execution_id', new_execution_id())}:round:{limit.round_idx}"),
            **({"ended_by": ended_by} if ended_by is not None else {}))  # an ordinary batch's call stays as it was
    except (BudgetExceeded, BillingAuthorityUnavailable, ControlAuthorityUnavailable, ModelWaitInterrupted) as error:
        pause = "money" if isinstance(error, BudgetExceeded) else pause_control_kind(error)
        if pause in ("money", "authority"):  # it may wait for what still runs: a death there keeps the closed results
            working_checkpoint.save_or_log(limit, "post_batch")
        if not pause or not isinstance(error, ModelWaitInterrupted):
            raise
        # Call IDs are closed. Save this batch on the selected rail, never retry
        # a tool's work as if Main were still before its own model send.
        _handle_model_wait_control(limit, error, transport_episode=transport_wait, post_batch=True)


# D18a: `context_fit` owns the transcript seal; re-exported here because the
# historical `from ouroboros.loop import seal_task_transcript` import surface
# and `_loop().seal_task_transcript(...)` in loop_model_call.py address it here.
from ouroboros.context_fit import messages_carry_native_images, seal_task_transcript  # noqa: F401
from ouroboros.nanny_pacing import (
    _nanny_metered_since_delegate_activity,  # noqa: F401 -- the loop module keeps its historical import surface for the L-B leaves
    _note_nanny_delegate_activity,
)


def _setup_dynamic_tools(tools_registry, tool_schemas, messages, context_mode="max", gateway=False):
    """Bind the one discovery implementation to this loop's resident schema list.

    The tools a task starts without schemas for are named by the connections map in the
    system view (``tool_connections``), not by a per-task notice. The omissions and the dated breaks
    of servers and skills form the work's one capability notice, written once (``capability_breakage``);
    later changes reach the round tail, never this row.
    """
    from ouroboros.capability_breakage import write_start_notice
    from ouroboros.tools.tool_discovery import bind_resident_schemas

    enabled_extra = bind_resident_schemas(tools_registry, tool_schemas, gateway=gateway)  # MCP via call_mcp_tool where resident
    tools_registry._ctx._actor_loaded_tool_names = enabled_extra  # a route's schema ceiling keeps these
    write_start_notice(tools_registry, messages)
    return tool_schemas, enabled_extra


def _recap_uses_refused_key(ctx: _RoundLimitContext) -> bool:
    from ouroboros.route_health import refused_key_in_round

    return bool(refused_key_in_round(ctx.accumulated_usage, ctx.round_idx, ctx.active_model, ctx.active_use_local, getattr(ctx, "llm", None)))


def _provider_unavailable_result(
    ctx: _RoundLimitContext, *, error_kind: str = "provider_unavailable",
    wait_cause: str = "", waited_sec: float = 0.0,
    control_reason: str = "",
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """Salvage provider failure without an unsafe retry. ``wait_cause`` is the
    transport-wait episode's latched cause (survives later overwrites of the
    mutable ``_last_llm_error_kind``); ``waited_sec`` keeps the terminal text
    honest for a zero wait."""
    from ouroboros.context_view_facts import FALLBACK_PRESEND_SIZE_KEY, size_refusal_cause
    from ouroboros.transport_custody import restore_round_loss

    kind = str(error_kind or "")
    # Terminal precedence is decided here alone (the text helper takes both flags as given): saved evidence of an
    # unresolved request (no usable reply since) outranks the wait terminal, which outranks the overflow salvage.
    record = legacy_transport_round(ctx.accumulated_usage) is not None
    # Pending custody outranks later failures; its unknown cost survives every wait. A refusal the round itself ended on
    # keeps its own cause beside the lost answers' count.
    lost = restore_round_loss(ctx.accumulated_usage, ctx.round_idx,
                              own_end=not (wait_cause or control_reason or kind == HOST_DISPATCH_WITHHELD))
    unknown_outcome = round_provider_outcome_unknown(ctx.accumulated_usage)
    fallback_wait = wait_cause == unsent_fallback_wait.CAUSE  # its end buys no summary; its words are the model's own error
    is_transport_wait = fallback_wait or wait_cause == "transport_unavailable" or wait_cause in PRIMARY_REFUSAL_KINDS
    # A spent timeout repeat ran no size recovery: the no-call rail below owns its terminal.
    is_context_overflow = (kind == "context_overflow" and not (record or is_transport_wait)
                           and not ctx.accumulated_usage.get("resource_refusal") and TIMEOUT_REPEAT_KEY not in ctx.accumulated_usage)
    is_deadline_exhausted = "deadline_exhausted" in (kind, ctx.accumulated_usage.get("_last_llm_error_kind"),
                                                   ctx.accumulated_usage.get("reason_code"))
    from ouroboros.loop_transport import received_server_refusal
    walk = ctx.accumulated_usage.get(FALLBACK_PRESEND_SIZE_KEY) or {}
    received_fault = not (unknown_outcome or is_deadline_exhausted or control_reason) and (
        received_server_refusal(ctx.accumulated_usage) or (walk.get("trailing_skip")
            and (walk.get("reached") or {}).get("failure_code") not in {None, "context_overflow"}))
    show_overflow = is_context_overflow and not received_fault
    llm_trace = getattr(ctx, "llm_trace", None)
    llm_trace = llm_trace if isinstance(llm_trace, dict) else {}

    def host_text(usage=ctx.accumulated_usage):  # the host's own words for this ending
        return _provider_terminal_fallback_text(
            usage, round_idx=ctx.round_idx, is_context_overflow=show_overflow,
            is_transport_wait=is_transport_wait and (not fallback_wait or engine_unanswered(usage)),
            waited_sec=waited_sec, is_deadline_exhausted=is_deadline_exhausted, control_reason=control_reason,
            wait_cause=wait_cause)

    def with_terminal_notice(text, usage, trace):
        # Host presentation is separate from the byte-exact model/salvage result.
        # Use the final usage facts: a forced call can itself end unresolved.
        if str(usage.get("reason_code") or "") not in {"", "deadline_local"}:
            usage["terminal_provider_notice"] = notice = host_text(usage)
            usage.pop("terminal_provider_cause", None)
            cause = terminal_display_cause(usage, ctx.round_idx)
            if cause in {"provider_outcome_unknown", "unattributed_403"}:
                usage["terminal_provider_cause"] = cause
            elif is_transport_wait and (capacity_refusal(usage) or engine_unanswered(usage)):
                usage["terminal_provider_cause"] = "local_capacity" if capacity_refusal(usage) else "local_engine"
            elif (cause and not (show_overflow or is_deadline_exhausted or control_reason)
                  and (cause == "request_not_sent" or not usage.get("resource_refusal"))):
                usage["terminal_provider_cause"] = cause
            if (not salvaged and text == fallback != notice and usage.get("terminal_origin") == TERMINAL_ORIGIN_HOST_NOTICE
                    and (usage.get("terminal_provider_cause") or round_failure_words(usage, ctx.round_idx))):
                text = notice  # a refusal round's host words, composed before a forced call that itself failed: now its facts too
                if (published := _publish_model_forced_candidate(ctx, trace, text, str(usage["reason_code"]))) is not None:
                    trace.get("forced_finalization", {}).update(candidate_sha256=published.content_sha256, candidate_revision=published.revision)
            if usage.get("reason_code") == "context_capacity" and (
                    usage.get("terminal_origin") == TERMINAL_ORIGIN_HOST_SALVAGE or
                    (usage.get("terminal_origin") == TERMINAL_ORIGIN_HOST_NOTICE and text == notice)):
                from ouroboros.context_view_facts import required_book_cause, required_book_row

                usage["terminal_provider_cause"] = cause = required_book_cause(usage, ctx.round_idx)
                usage["host_notice_row"] = required_book_row(notice, cause)
            if not show_overflow and not is_deadline_exhausted and not control_reason and not unknown_outcome:
                from ouroboros.llm_substitution import announce_api_connection_refusal
                from ouroboros.loop_transport import deciding_failure
                from ouroboros.route_health import terminal_connection_refusal_fact

                owner_ctx = getattr(ctx.tools, "_ctx", None)
                root = getattr(owner_ctx, "budget_drive_root", None) or getattr(ctx, "drive_root", None)
                active_local = bool(getattr(ctx, "active_use_local", False))
                deciding = deciding_failure(usage)
                failed_model = str(deciding.get("model") or getattr(ctx, "active_model", "") or "")
                emitted = False
                refusal_fact = None
                if failed_model:
                    deciding_fail = {**deciding, "use_local": deciding.get("use_local", active_local)}
                    refusal_fact = terminal_connection_refusal_fact(root, failed_model, deciding_fail)
                    emitted = announce_api_connection_refusal(
                        root, model=failed_model, failure=deciding_fail,
                        event_queue=getattr(ctx, "event_queue", None),
                        task_id=str(getattr(ctx, "task_id", "") or ""),
                    )
                if not emitted and isinstance(acting := usage.get("_acting_route_failure"), dict):
                    acting_model = str(acting.get("model") or "")
                    if acting_model and acting_model != failed_model:
                        acting_fail = {**acting, "use_local": acting.get("use_local", active_local)}
                        refusal_fact = refusal_fact or terminal_connection_refusal_fact(root, acting_model, acting_fail)
                        announce_api_connection_refusal(
                            root, model=acting_model, failure=acting_fail,
                            event_queue=getattr(ctx, "event_queue", None),
                            task_id=str(getattr(ctx, "task_id", "") or ""),
                        )
                if refusal_fact:
                    usage["terminal_connection_refusal"] = refusal_fact
        usage.pop(ROUND_REFUSALS_KEY, None)  # the round ended: its record of content refusals goes with it
        return text, usage, trace

    from ouroboros.failure_classification import PRIMARY_ACCESS_WAIT_REASONS

    key_limit = _recap_uses_refused_key(ctx)
    no_call, wall = provider_no_call_source(ctx.accumulated_usage, is_deadline_exhausted,
                                           compare_output_limit=not is_deadline_exhausted, recap_round=ctx.round_idx,
                                           refused_key_cleared=not key_limit)
    kept_primary = kind in PRIMARY_ACCESS_WAIT_REASONS and getattr(getattr(ctx.tools, "_ctx", None), "route_wait_on_primary", False)
    if not no_call and (lost or key_limit or kept_primary):
        no_call = "same_route_refusal_no_resend"
    quota = (no_call == "resource_refusal_no_resend"
             and ctx.accumulated_usage["resource_refusal"].get("transport_reason") == "quota")
    quota_terminal = ((quota or key_limit and not unknown_outcome)
                      and not (is_transport_wait and not record or is_deadline_exhausted or control_reason))
    candidate = _live_delivery_candidate(ctx)
    if candidate is not None:
        salvaged = candidate.full_text
    elif quota_terminal:
        from ouroboros.outcomes import selected_final_answer

        # Retained progress is evidence for Continue, not an already selected answer.
        salvaged = selected_final_answer("", llm_trace)
    else:
        salvaged = _last_assistant_text(ctx.messages)
    if not quota_terminal and candidate is None and not salvaged and ctx.drive_root is not None:
        try:
            from ouroboros.observability import latest_llm_response_text
            salvaged = latest_llm_response_text(pathlib.Path(ctx.drive_root), ctx.task_id) or ""
        except Exception:
            log.debug("latest_llm_response_text salvage failed", exc_info=True)
    fallback = salvaged or host_text()
    if is_context_overflow:
        reason = size_refusal_cause(ctx.accumulated_usage) if show_overflow else "provider_unavailable"
        # Stamped before composing, as every rail is: the composer may end it on the owner's Stop now.
        ctx.accumulated_usage.update(
            execution_status=RESULT_INFRA_FAILED,
            reason_code=reason,
            _last_llm_error_kind="context_overflow",
        )
        text, usage, llm_trace = _forced_fallback_result(
            ctx, llm_trace, fallback, "context_overflow" if show_overflow else reason,
            source="context_overflow_local_salvage" if show_overflow else "received_server_fault_no_resend", host_words=not salvaged,
        )
        return with_terminal_notice(text, usage, llm_trace)
    if is_transport_wait and not record:
        # No-resend terminal over dead egress.
        ctx.accumulated_usage.update(execution_status=RESULT_INFRA_FAILED, reason_code="provider_unavailable")
        text, usage, llm_trace = _forced_fallback_result(
            ctx, llm_trace, fallback, reason_code="provider_unavailable", host_words=not salvaged,
            source="provider_outcome_unknown_no_resend" if unknown_outcome else f"{wait_cause}_no_resend",
        )
        if usage.get("reason_code") == "provider_unavailable":
            usage["execution_status"] = RESULT_INFRA_FAILED
        return with_terminal_notice(text, usage, llm_trace)
    from ouroboros.llm_substitution import UnrepairedRequestParameter

    if no_call:
        if no_call == "resource_refusal_no_resend":
            from ouroboros.budget_pause import pending_tool_call_ids

            refusal = ctx.accumulated_usage["resource_refusal"]
            refusal.pop("round", None)
            if not (candidate or salvaged or unknown_outcome or is_deadline_exhausted or control_reason
                    or RESTORED_UNKNOWN_ROUND_KEY in ctx.accumulated_usage or pending_tool_call_ids(ctx.messages)):
                refusal["round"] = ctx.round_idx
        terminal_reason = ("resource_refusal_no_resend" if no_call == "resource_refusal_no_resend"
                           else "provider_unavailable")
        if record and not is_transport_wait:
            if is_deadline_exhausted:
                terminal_reason = "deadline_exhausted"
            elif ctx.accumulated_usage.get("reason_code") == "context_overflow":
                terminal_reason = size_refusal_cause(ctx.accumulated_usage)
        if wall or no_call == "same_route_refusal_no_resend":
            _finalize_forced_services(ctx, llm_trace)
            _drain_forced_owner_directives(ctx, llm_trace)
        if record or lost or ctx.accumulated_usage.get("execution_status") is not None:  # an exact Pause drops the stamp, not the loss
            ctx.accumulated_usage.update(execution_status=RESULT_INFRA_FAILED, reason_code=terminal_reason)
        text, usage, llm_trace = _forced_fallback_result(
            ctx, llm_trace, fallback, reason_code=terminal_reason,
            source=no_call, provider_terminal=wall, host_words=not salvaged,
        )
        return with_terminal_notice(text, usage, llm_trace)
    # The round's failure as observed: a content refusal by its kind, else the provider's own sentence with its
    # speaker or the host's class; never an outage the host did not establish.
    met = round_failure_words(ctx.accumulated_usage, ctx.round_idx) or provider_failure_hint(ctx.accumulated_usage)
    prompt = (
        "[DEADLINE] Primary model work reached the owner deadline. Produce the best final answer now from verified work and state what remains undone."
        if is_deadline_exhausted else
        f"[PROVIDER_UNAVAILABLE] No route returned a usable response.{met} The task is being INTERRUPTED, not "
        "completed. Summarize the verified work so far and state plainly what remains undone."
    )
    try:
        text, usage, llm_trace = _forced_final_answer(
            ctx, prompt=prompt,  # a deadline's own line: an answer it finds overtaken stands quoted under it
            fallback_text=host_text() if is_deadline_exhausted and candidate is not None else fallback,
            reason_code="deadline_local" if is_deadline_exhausted else "provider_unavailable",
            provider_terminal=not is_deadline_exhausted,
            fallback_host_words=None if is_deadline_exhausted else not salvaged,
        )
    except UnrepairedRequestParameter as refusal:
        ctx.accumulated_usage.update(execution_status=RESULT_INFRA_FAILED, reason_code="provider_unavailable",
                                     _acting_route_failure=refusal.failure)
        text, usage, llm_trace = _forced_fallback_result(
            ctx, llm_trace, fallback, reason_code="provider_unavailable", source="same_route_refusal_no_resend",
            host_words=not salvaged,
        )
    if not is_deadline_exhausted and usage.get("reason_code") == "provider_unavailable":
        usage["execution_status"] = RESULT_INFRA_FAILED
    return with_terminal_notice(text, usage, llm_trace)


def _timeout_repeat_handover(limit_ctx: Any, transport_wait: Any, llm_trace: Dict[str, Any]) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """A fenced round ends on the no-call provider terminal, with no configured route, wait, renewal or summary call:
    a configured API child's timeout repeat that did not answer (#1886; the parent that chose the actor decides), or a
    saved round whose old request is unresolved and whose Resume send is spent or was never granted. An outage episode
    this round was redialing closes with its own durable row."""
    if transport_wait is not None:
        _end_episode_budget(transport_wait, limit_ctx.drive_logs, limit_ctx.task_id, limit_ctx.active_model,
                            detail="timeout_repeat_spent" if TIMEOUT_REPEAT_KEY in limit_ctx.accumulated_usage else "legacy_resume_held")
    text, usage, forced_trace = _handle_provider_unavailable(
        limit_ctx, error_kind=str(limit_ctx.accumulated_usage.get("_last_llm_error_kind") or "provider_unavailable"))
    _merge_finalization_trace(llm_trace, forced_trace)
    return text, usage, llm_trace


def _output_exhausted_notice(facts: Any) -> str:
    """The one host fact the next ordinary round reads after a reply that ended on its
    output limit before any visible text or tool call; no retry, no provider terminal.

    Names only what that attempt's own records carry (``_usage_response.output_exhaustion_facts``):
    the allowance its receipt shows was sent and the reasoning tokens its provider reported.
    Byte-stable apart from those numbers; how to continue stays Ouroboros's decision (BIBLE P5).
    """
    facts = facts if isinstance(facts, dict) else {}
    sent, reasoning = facts.get("sent_allowance_tokens"), facts.get("reasoning_tokens")
    return ("[SYSTEM NOTICE]\nThe provider ended your previous reply on its length limit before any "
            "visible text or tool call; nothing from it was kept."
            + (f" The reply allowance sent was {sent} tokens." if sent else "")
            + (f" The provider reported {reasoning} reasoning tokens for it." if reasoning is not None else "")
            + " Decide how to continue: a smaller step, a tool, or an honest final report.")


def _apply_runtime_overrides(
    ctx: Any,
    active_model: str,
    active_use_local: bool,
    active_effort: str,
) -> Tuple[str, bool, str]:
    """Apply one-shot per-round model/locality/effort overrides from tool ctx."""
    from ouroboros.loop_routes import pending_runtime_route

    route = pending_runtime_route(ctx, active_model, active_use_local, active_effort)
    if ctx.active_model_override:
        ctx.active_model_override = None
    if getattr(ctx, "active_use_local_override", None) is not None:
        ctx.active_use_local_override = None
    if ctx.active_effort_override:
        ctx.active_effort_override = None
    return route


def carried_inline_round_cap(task_metadata: Dict[str, Any]) -> Optional[int]:
    """The inline cap a Presence turn really carries: a retained pre-Places turn's recorded positive
    integer. A Place carries none, so absence stays ``None``; a present malformed value (zero, a
    negative, a bool, text, a fraction) is a typo that takes the finite legacy 10, never "no bound"."""
    raw = task_metadata.get("inline_max_rounds")
    if raw is None:
        return None
    return raw if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 1 else 10


def _resolve_loop_max_rounds(ctx: Any = None) -> Optional[int]:
    """The round limit that binds first: the configured total (``None`` = no limit) and the inline
    cap a retained pre-Places Presence turn carries (``carried_inline_round_cap``; a Place carries
    none). ``None`` means no round limit at all."""
    from ouroboros.config import get_max_rounds

    inline = getattr(ctx, "inline_max_rounds", None)
    bounds = [int(b) for b in (get_max_rounds(), inline) if b is not None]
    return min(bounds) if bounds else None


def _record_transcript_prefix(ctx, messages, round_idx, accumulated_usage,
                              event_queue, task_id, drive_logs, tool_schemas, answer=None) -> None:
    """Observe the usable Main source after fallback/reclaim, before its reply (``answer``, beside the route of the
    operation that produced it: the recipient a Claudexor view went to, ``compact_context.answered_recipient``).

    This boundary captures canonical authored-view exposure; physical provider
    projections stay in request artifacts. Within one execution, whole-request
    prefixes enable cache reuse (#906). Every break, actual overflow reprojections
    included, is counted in ``prompt_prefix_breaks``; a seam's
    ``transcript_prefix.sanction_rewrite`` names its origin, never exempts it. Never gated.
    """
    from ouroboros.attachment_access import note_answered_request, note_exposed_exchanges
    from ouroboros.memory_reading import note_view
    from ouroboros.tools.compact_context import record_context_view
    from ouroboros.tools.vision_media import settle_media_seen

    note_answered_request(ctx, messages, accumulated_usage)  # the owner files' pixels and media it carried
    settle_media_seen(accumulated_usage, ctx, messages)  # what this answer read of each original, before observing it
    # Before the view replaces it: a restored slot's baseline is its context observation.
    fact = _observe_transcript_send(ctx, messages, round_idx=round_idx, tools=tool_schemas, usage=accumulated_usage)
    record_context_view(ctx, messages, tool_schemas, physical_capture=getattr(ctx, "_usable_main_capture", None),
                        answer=(answer, accumulated_usage.get("_model_route")))
    note_exposed_exchanges(ctx, accumulated_usage)  # the owner files' tool reads its accepted exposure carried
    note_view(ctx, accumulated_usage, messages)  # what this accepted request delivered whole (``memory_reading``)
    from ouroboros.held_note_relay import credit_sent

    credit_sent(ctx, messages)  # the linked sources' rows it carried are this work's from now (``held_note_relay``)
    from ouroboros.own_time_seed import spend_offer  # the same usable answer's physical request spends a one-time fact

    spend_offer(ctx, getattr(ctx, "_usable_main_capture", None))
    from ouroboros.context_input_selection import capture_historical_inputs

    capture_historical_inputs(ctx)
    if fact:
        _emit_checkpoint_event(event_queue, task_id, drive_logs, fact)
        count_history_change(accumulated_usage, fact, drive_root=canonical_data_root(ctx), task_id=task_id)
    settle_rewrite_reread(accumulated_usage)  # this answer's own count measures the change its request carried


def _record_answered_request(tools, messages, round_idx, accumulated_usage, event_queue, task_id, drive_logs,
                             tool_schemas, answer) -> Tuple[Any, str]:
    """Record an answered request once, as it went, then bind the next one to the account that answered.

    Only the answer names an Auto rotation, and its rebind rewrites the view, the tools, the plan and the mode in place:
    done first, it would record the next request's view as the one read. A Low that stays Low keeps its way back to Max,
    its recipient named on the answering account's own plan; a view whose mode moved names none. A fallback's answer
    comes here adopted, still as it went. Returns the next request's plan and mode.

    An account pinned in Settings while the request was out may belong to another source than the route that answered:
    the view is prepared as on Auto (``context_fit._context_route``), and the next send meets that account's check.
    """
    from ouroboros.model_wait import current_model_wait
    from ouroboros.tools.compact_context import answered_recipient, max_return_refusal, rebound_view_sha256

    ctx = tools._ctx
    _record_transcript_prefix(ctx, messages, round_idx, accumulated_usage, event_queue, task_id, drive_logs,
                              tool_schemas, answer=answer)
    plan, sent_mode = ctx.context_fit_plan, ctx.active_context_mode
    if (route := unbound_route(ctx, accumulated_usage, plan)) is None:
        return plan, sent_mode
    role = str(getattr(plan, "model_role", "") or "main")
    choice = (getattr(current_model_wait(), "overrides", None) or {}).get(role) or {}  # a wait card's account
    plan, mode = _rebind_context_fit_plan(
        plan, tools, messages, model=ctx.active_model, use_local=ctx.active_use_local, start_mode=sent_mode,
        tool_schemas=tool_schemas, model_role=role, model_route=route,
        credential_profile_id=choice.get("model_account_override"))
    note_bound_route(ctx, accumulated_usage, plan)
    seen = getattr(ctx, "_last_context_observation", None) or {}
    if mode == sent_mode and "recipient" in seen:
        seen["recipient"] = [] if max_return_refusal(plan, mode) else answered_recipient(
            getattr(ctx, "_usable_main_capture", None), (answer, route), plan)
    if seen.get("messages"):  # a fold of that view still binds, to its rows under the frame this rebind gave them
        seen["rebound_view_sha256"] = rebound_view_sha256(seen["messages"], messages)
    return plan, mode


def _measure_tool_result_batch(ctx, messages, schemas, *, round_id, next_send=None, trial_money=None):
    """Measure on the adopted route, including a same-round fallback or rebind. For Main's own batch or a woken wait's
    result (``next_send``: the round before that send) ``send_tail`` prices, when asked, the rows the send adds after
    ``messages``; not on GigaChat, whose adapter re-encodes each result's text
    (``llm_gigachat._gigachat_function_result``) where this canonical count does not follow it."""
    plan = getattr(ctx, "context_fit_plan", None)
    fit = _measure_main_context_view(
        plan, messages, schemas, getattr(ctx, "active_context_mode", "max"),
        getattr(ctx, "active_effort", "medium"), round_id, usage=getattr(ctx, "_accumulated_usage", None))
    if next_send is not None and getattr(plan, "provider", "") != "gigachat":
        fit["send_tail"] = functools.partial(_next_send_tail, next_send, messages, fit["estimated_input_tokens"], trial_money)
    return fit


def _next_send_tail(limit: _RoundLimitContext, messages: list, measured: int, trial_money=None,
                    pending_calls: int = 0) -> Optional[tuple[int, float]]:
    """Tokens the next round's send adds after ``messages`` (``measured`` here): their seal and that round's facts row
    from its one producer, measured as that round measures (``loop_round_limits._measure_trial_candidate``), the row of
    running works that changed meanwhile, and the clock line the send stamps. An anchor already includes that line in
    its accepted input; without one the send prices the entire stamped candidate at its density. None when these rows
    cannot be priced: unknown is not zero.
    Return the increment and the density used to price the batch beside it. The final send check still decides."""
    import copy
    import math
    from types import SimpleNamespace

    from ouroboros.loop_round_limits import _measure_trial_candidate
    from ouroboros.peer_roster import maybe_append_roster_note
    from ouroboros.send_clock import pending_clock_row_tokens

    try:
        slot = limit.tools._ctx
        plan = getattr(slot, "context_fit_plan", None)
        if plan is None:
            return None
        trial = SimpleNamespace(**{**vars(limit), "context_fit_plan": plan, "active_model": getattr(plan, "model", ""),
                                   "active_context_mode": getattr(slot, "active_context_mode", "max"),
                                   "round_idx": limit.round_idx + 1, "refused_density": None,
                                   "fallback_trial": None, "unsent_max": None, "_pending_trace_calls": pending_calls,
                                   "_batch_money_usage": trial_money if trial_money is not None else {}})
        memo = trial._batch_money_usage  # this batch's own: one look at the running works prices all its candidates
        if "_works_row" not in memo:
            rows = list(messages)
            if not isinstance(getattr(slot, "_pending_compaction", None), dict):  # a fold holds that row back one round
                maybe_append_roster_note(copy.copy(slot), rows, limit.drive_root)  # a copy: priced is not told
            memo["_works_row"] = rows[len(messages):]
        sent = _measure_trial_candidate(trial, [*messages, *memo["_works_row"]])
        if sent is None:
            return None
        cost = sent.measurement
        if cost.reprojection_anchor is not None:
            added = cost.estimated_input_tokens - measured
        else:
            clock = pending_clock_row_tokens(getattr(slot, "task_metadata", None), task_type=limit.task_type)
            added = math.ceil((cost.raw_input_tokens + clock) * cost.measurement_density) - measured
    except Exception:  # an unpriced send grows no page and is left no room; the batch is delivered all the same
        log.debug("the next send's rows are not priced for this batch", exc_info=True)
        return None
    return added, cost.measurement_density


def _reset_turn_state(ctx: Any) -> None:
    """Clear the per-turn state this turn owns; nothing durable is touched."""
    from ouroboros.review_waiting import begin_review_wait

    begin_review_wait(ctx)
    # A reused context cannot acknowledge a previous turn's unsaved mail.
    # Its durable mailbox will deliver those entries to the next real consumer.
    ctx._pending_content_acks, ctx._restore_accepted_owner_mail = [], False
    ctx._last_returned_wait_id, ctx._received_owner_grant, ctx._waiting_questions = None, None, {}
    ctx._restored_owner_revision, ctx._restored_owner_inputs, ctx._restored_held_read_pending = None, None, False
    ctx._presence_completion, ctx._presence_completion_accepted, ctx._update_quiz_post_answer = None, False, None
    ctx._presence_forced_declaration = ctx._presence_forced_pending = ctx._forced_completion = ctx._forced_attachment_access = None
    ctx._completion_request = ctx._completion_selected = ctx._completion_observation = None
    ctx._completion_conflict, ctx._completion_held_sha256, ctx._acceptance_pending_review_choice = False, "", ""
    ctx._completion_held_file_receipt = ctx._answer_file_receipt = None  # what an answer's writer received of the files
    ctx._result_review_pending, ctx._result_review_shown, ctx._result_review_refused = "", [], {}  # this turn's result review step
    ctx._result_review_request_asked = []
    ctx._owner_reply_revision = ctx._answered_reply_rows = None  # no reply of an earlier turn answers this turn's rows
    ctx._delivery_candidate, ctx._delivery_candidate_revision, ctx._delivery_control_required = None, 0, False
    ctx._selected_answer_context = ctx._recovered_tool_draft = ctx._delivery_author = None  # its writer too
    ctx._delivery_evidence_revision, ctx._delivery_evidence_fingerprint = 0, ""
    ctx.model_turn_state, ctx._authoring_handover, ctx._pending_handover_reason = ModelTurnState(), None, None
    ctx._answer_binding = None  # the first answer of a turn binds its plan anew (``window_learning.unbound_route``)
    ctx.route_wait_on_primary, ctx.active_role_override, ctx._switch_role, ctx._route_facts_pending = False, None, None, ""
    ctx._round_prep_since = None  # an earlier turn's batch end starts no round of this one (``round_window``)
    ctx._primary_route_observation, ctx._accepted_route_binding, ctx._primary_return_requested = None, None, None
    ctx._lead_last_sent = ctx._lead_episode = ctx._lead_return_from = None
    ctx._lead_cause, ctx._lead_role = "", None
    ctx._owner_model_applied_id = ctx._owner_model_request_id = ctx._owner_processing_applied_id = None
    ctx._owner_model_primary_changed = False
    ctx._primary_view = None  # a return resumes only the view this turn left (primary_route_observation.held_primary_view)
    ctx._accepted_model_route = None
    ctx._pending_task_wait = None  # nor owes an earlier turn's native task wait (``native_task_wait``)
    ctx._child_resumes_before_sleep = {}  # belongs to the live turn, never to a restored grant
    ctx._pre_delivery_noticed = ctx._red_check_noticed = False  # each notice part is told once per turn (a continuation restores its own)
    ctx._pre_delivery_ask_shown = ""


def _resume_continuation(tools: Any, carriers: tuple, messages: list, trace: dict, usage: dict, seen: set,
                         route: tuple, cost_ceiling: Any, budget_remaining_usd: Optional[float],
                         *, retry_mail_root: Optional[pathlib.Path] = None) -> tuple:
    """Restore whichever saved continuation this start carries (at most one); then the start has entered.

    Returns ``(*route, round_idx, cost_ceiling, pending_tool_budget,
    pending_no_tool_budget, free_redial)``: a cold owner wait rejoins its tool
    tail; an exact pause, or its Resume handover, its saved budget tail; a
    working checkpoint its tool tail after a batch, the next round's no-tool
    tail after a spent continuing round (``post_batch`` + ``no_tool``), else the
    same logical round (#1563). A moved Presence turn's saved work first takes its
    (``presence_carrier.reenter``), and reads the facts since its park once restored.
    """
    from ouroboros.presence_carrier import reenter

    with measured_sections():  # restore, route rebind and tools: the first round's receipt names their spans
        carried, (saved, saved_pause, saved_working) = reenter(tools._ctx), carriers
        if saved:
            resumed = (*resume_native_loop(tools, saved, messages, trace, usage, seen), cost_ceiling, True, False, False)
        elif saved_pause:
            resumed = resume_paused_loop(tools, saved_pause, messages, trace, usage, seen,
                                         budget_remaining_usd=budget_remaining_usd)
            no_tool = saved_pause.get("resume_point", {}).get("budget_tail") == "no_tool"
            resumed = (*resumed, _resolve_task_cost_ceiling(tools._ctx, budget_remaining_usd), not no_tool, no_tool, no_tool)
        elif saved_working:
            *resumed, tool_tail = working_checkpoint.resume_from_working(tools, saved_working, messages, trace, usage, seen)
            boundary = (saved_working.get("working") or {}).get("boundary")
            resumed = (*resumed, _resolve_task_cost_ceiling(tools._ctx, budget_remaining_usd), tool_tail,
                       not tool_tail and boundary in {working_checkpoint.RESUMED, "post_batch"}, not tool_tail and boundary != "post_batch")
        else:
            resumed = (*route, cost_ceiling, False, False, False)
            apply_current(tools._ctx)
            if carried is None and retry_mail_root is not None:
                from ouroboros.loop_messages import restore_acknowledged_task_mail
                restore_acknowledged_task_mail(tools._ctx, retry_mail_root, messages, seen)
        if carried is not None:
            carried.reentered(tools._ctx, messages, answer_ready=bool(saved_working) and boundary == "candidate")
        revalidate_restored(tools._ctx, messages)  # before any send: held-note source rows no accepted request carried
        if saved or saved_pause or saved_working:  # a transcript saved before its opening's Reply source rode in it
            append_opening_reply(messages, tools._ctx)
            from supervisor.update_quiz_turn import append_post_answer_context

            append_post_answer_context(tools._ctx, messages)
            for name in ("_completion_request", "_completion_selected"):
                request = getattr(tools._ctx, name, None)
                if isinstance(request, dict) and "answer" in request and not request.get("_answer_route"):
                    # A recovered legacy literal is not this process's fresh emission.
                    setattr(tools._ctx, name, {**request, "_answer_route": {}})
        from ouroboros.subagent_bootstrap import append_startup_receipt
        append_startup_receipt(tools._ctx, messages, getattr(tools._ctx, "_configured_startup_wake", ""), seen)
        from ouroboros.headless import reopen_capture_at_entry  # entered: an earlier capture becomes history
        reopen_capture_at_entry(canonical_data_root(tools._ctx), str(getattr(tools._ctx, "task_id", "") or ""))
        tools._ctx._round_prologue = section_spans()
    return resumed


def load_saved_wake(ctx, load, *, task=None):
    """Restore the opening at entry. The loop rechecks the exact grant before consuming it."""
    from ouroboros.consciousness_wake import WAKE_CONTINUITY_KEY, WAKE_OBSERVATION_KEY, read_wake_return, restore_wake
    from ouroboros.owner_wait import governing_continuation
    from ouroboros.store import StoreError

    if task is not None:
        task["metadata"].pop(WAKE_OBSERVATION_KEY, None)
        task["metadata"].pop(WAKE_CONTINUITY_KEY, None)
    try:
        saved = read_wake_return(lambda: load(ctx))
        if task is not None:
            restore_wake(task, ctx.drive_root, saved)
        return saved
    except (OSError, ValueError, StoreError) as exc:
        if task is None or governing_continuation(task) == "exact_pause":
            from supervisor.exact_resume_publication import record_failed_wake_return

            exc._wake_pause_read_failed = True
            record_failed_wake_return(ctx)
        raise


def _reload_wait_or_pause(ctx):
    """Recheck the live handoff after the context build, before consuming a wait or grant."""
    from ouroboros.consciousness_authority import is_own_clock_wake

    clock = is_own_clock_wake(getattr(ctx, "task_metadata", None))
    if clock and getattr(ctx, "owner_wait_resume", None):
        from ouroboros.consciousness_wake import read_wake_return

        return read_wake_return(lambda: load_owner_wait(ctx)), {}
    if saved := load_owner_wait(ctx):
        return saved, {}
    if clock and getattr(ctx, "budget_pause_resume", None):
        from ouroboros.llm_attempt import PhysicalDispatchInterrupted

        try:
            return {}, load_saved_wake(ctx, load_budget_pause)
        except PhysicalDispatchInterrupted as exc:
            # A control ended the wait before consumption. Keep its reason and leave the grant to recovery.
            exc._wake_pause_read_failed = True
            raise
    return {}, wait_for_store(ctx, lambda: load_budget_pause(ctx))


def _load_working_recovery(ctx: Any, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Load this start's frozen checkpoint; disclose unusable sources without changing retry eligibility. The source it
    replaces retires once restored (``run_llm_loop``), never before."""
    from ouroboros.working_checkpoint import load_recovery

    kept, ctx._start_recovery = getattr(ctx, "_start_recovery", None) or {}, None  # this worker's read before the build
    try:
        state = load_recovery(ctx)
        if not state and getattr(ctx, "working_recovery", None) is not None:
            raise ValueError("working recovery locator is unusable")
        return state
    except ModelWaitInterrupted:
        raise
    except Exception as exc:
        log.warning("Working recovery source unusable for %s", getattr(ctx, "task_id", ""), exc_info=True)
        if kept.get("_working_handoff") and kept["_working_handoff"] == getattr(ctx, "working_recovery", None):
            return kept  # verified then, from the same source: a read that fails now takes nothing from it
        ctx.working_recovery = None  # a lost source still precedes this start
        from ouroboros.external_runs import ANY_MAY_STILL_RUN  # this door can name no run of the lost work
        messages.append({"role": "user", "content": (
            "[SYSTEM NOTICE]\nThis task was interrupted and its saved working state could not be restored "
            f"({type(exc).__name__}). It starts again from the original request. Earlier tool calls may have had "
            "their effects already: files, git, services or custody may show what happened. A delegated run of that work "
            f"may still be going: {ANY_MAY_STILL_RUN}.")})
        return {}


def _note_low_start(ctx: Any, plan: Any, mode: str, task_id: str, event_queue: Any) -> None:
    """The owner's one Main line per open Low period of each cause (``context_view_facts.low_start_episode``), owed
    through the terminal outbox under one id per task attempt; none while that period is open or when Max returns.
    Never raises."""
    from ouroboros.context_view_facts import low_start_episode

    try:
        if (root := canonical_data_root(ctx)) is not None:
            from supervisor.schedule_notes import owner_chat_id
            from supervisor.terminal_delivery import ENQUEUE_UNAVAILABLE, enqueue_terminal_delivery_outcome

            attempt = getattr(ctx, "task_attempt", None) or 1
            low_start_episode(root, plan, mode, task_id, lambda text, meta: enqueue_terminal_delivery_outcome(root, {
                "type": "send_message", "chat_id": owner_chat_id(root), "task_id": "", "text": text, "role": "system",
                "system_type": "low_start_notice", "delivery_id": f"low_start:{task_id}:{attempt}",
                "progress_meta": meta},
                event_queue=event_queue) != ENQUEUE_UNAVAILABLE)
    except Exception:
        log.warning("The Low-start line of task %s was not queued", task_id, exc_info=True)


def _transport_wait_after_yield(episode: Any, error: Any, ctx: _RoundLimitContext) -> Any:
    """A binding move ends only the released continuation, not an unknown operation's custody. So does the round's own
    typed Codex denial (owner, 15.12): the round waits for, probes and redials nothing after it, and the wait a control
    interrupt ended is not carried into the next probe. Its unknown attempt stays recorded and outstanding; a plain
    binding move restores none (the released continuation settled it, as before). An answer lost in the very pass the
    control cut keeps its pause, unless the owner's words or another route ask for the next request now."""
    from ouroboros.loop_routes import declined_in_round

    usage = ctx.accumulated_usage
    unsent_fallback_wait.interrupted(episode, error)
    moved = episode is not None and episode is getattr(error, "released_continuation_episode", None)
    declined = declined_in_round(usage, ctx.round_idx)
    denied = episode is not None and declined
    if moved or denied:
        if denied and episode.outcome_custody and not usage.get("_pending_transport_outcome"):
            usage["_pending_transport_outcome"] = dict(episode.outcome_custody)  # the attempt's facts stay outstanding
        _end_episode_budget(episode, ctx.drive_logs, ctx.task_id, ctx.active_model,
                            detail="continuation_route_moved" if moved else "denial_round")
        return None  # Its old route cannot own the next probe or repeat.
    if declined or getattr(error, "control_reason", "") in {"owner_model", OWNER_WORDS_WAITING, "route_moved"}:
        return None if getattr(episode, "ended_detail", "") else episode
    return pace_round_loss(ctx, episode)


def _wait_to_park(ctx: _RoundLimitContext, error: Any, episode: Any) -> Any:
    """An exact Pause parks the round from inside its own routing: the lap it owes is armed and saved beside the usage
    before that call, so the Resume neither sends early nor starts the pause over."""
    if pause_control_kind(error):
        episode = _transport_wait_after_yield(episode, error, ctx)
        save_round_wait(ctx, episode)
    return episode


def _wait_for_round_redial(ctx: _RoundLimitContext, episode: Any, *, mailbox_read_failed: bool = False) -> bool:
    if mailbox_read_failed and episode.mailbox_peek.rearm_after_failed_drain():
        return True  # retry delivery once before the clock can dispatch, leaving both retry timers intact
    return _transport_wait_step(episode, tools=ctx.tools, drive_root=ctx.drive_root, drive_logs=ctx.drive_logs,
                                task_id=ctx.task_id, model=ctx.active_model, emit_progress=ctx.emit_progress,
                                incoming_messages=ctx.incoming_messages, owner_msg_seen=ctx.owner_msg_seen,
                                error_kind=str(ctx.accumulated_usage.get("_last_llm_error_kind") or ""), round_idx=ctx.round_idx,
                                llm=ctx.llm)


def _forced_end(ctx: _RoundLimitContext, terminal: tuple) -> tuple:
    """A rail's own terminal as the loop returns it: its trace beside everything the loop traced."""
    text, usage, forced_trace = terminal
    return text, usage, _merge_finalization_trace(ctx.llm_trace, forced_trace)


def _end_round_with_provider_failure(ctx: _RoundLimitContext, episode: Any) -> tuple:
    # Admission can close a retry after the wait itself let it through. A wait that ended already said why.
    if (reason := ctx.accumulated_usage.get("_transport_wait_closed")) and not getattr(episode, "ended_detail", ""):
        _end_episode_budget(episode, ctx.drive_logs, ctx.task_id, ctx.active_model, detail="work_finished")
        ctx.emit_progress(reason.strip(), incident=None)
    return _forced_end(ctx, _handle_provider_unavailable(
        ctx, error_kind=str(ctx.accumulated_usage.get("_last_llm_error_kind") or "provider_unavailable"),
        wait_cause=episode.wait_cause if episode else "", waited_sec=episode.waited_sec if episode else 0.0))


def _seal_decision_input(limit: _RoundLimitContext, messages: list, *, opening: bool) -> None:
    """After compaction, bind the transcript the model, recovery and acceptance will all see."""
    ctx = limit.tools._ctx
    ctx.messages = limit.messages = messages  # provider-death finalization salvages the compacted transcript
    notes_as_input(limit)  # a note saved before notes returned as host rows
    if opening:
        from supervisor.update_quiz_turn import append_post_answer_context

        append_post_answer_context(ctx, messages)
    seal_task_transcript(messages)
    working_checkpoint.save_ready(limit)  # then the content mail it holds is ACKed


def _skip_acting_round_call(transport_wait: Any, limit_ctx: _RoundLimitContext, tools: ToolRegistry, *,
                            active_model: str, active_use_local: bool, passive_move: bool) -> bool:
    """Skip the acting call on a held refusal or uncontinued unknown transport, clearing stale deferral residue."""
    ctx, usage = tools._ctx, limit_ctx.accumulated_usage
    held = (unsent_fallback_wait.held_model(transport_wait, limit_ctx, tools, active_model, active_use_local)
            or held_acting_refusal(transport_wait, ctx, usage, active_model, limit_ctx.round_idx, passive_move=passive_move))
    if not held and (passive_move or transport_wait is not None):
        from ouroboros.loop_routes import _overruled, model_identity
        from ouroboros.route_health import refused_key_in_round
        held = refused_key_in_round(usage, limit_ctx.round_idx, active_model, active_use_local, limit_ctx.llm)
        if held and _overruled(usage, model_identity(active_model, active_use_local), held):
            held = {}  # an explicit choice applies to this solve only, never an automatic recap
    if not held and not (transport_wait is not None and transport_wait.wait_cause == "provider_outcome_unknown"
                         and not _continue_unknown_transport(transport_wait, llm=limit_ctx.llm, tools=tools, messages=limit_ctx.messages,
                             accumulated_usage=usage, drive_logs=limit_ctx.drive_logs, task_id=limit_ctx.task_id,
                             model=active_model, use_local=active_use_local, emit_progress=limit_ctx.emit_progress)):
        return False
    pending = getattr(ctx, "_deferred_resource_refusal", None)
    if held.get("refused_key") and pending and pending.fact.get("physical_attempt_id") == held.get("physical_attempt_id"):
        # The refusal and its capture belong to the original send. Watch and retry the current alias of that key.
        from ouroboros.model_slots import apply_wait_rebind, task_model_role

        receiver, error, values, wakes = pending._retained
        role = task_model_role({"task_metadata": ctx.task_metadata}, context_fit_plan=ctx.context_fit_plan)
        if (values["model"], pending.role) != (active_model, role):
            rebound = apply_wait_rebind({**values, "model_role": role}, (active_model, active_use_local, ""))
            pending.role, pending._retained = role, (receiver, error, rebound, wakes)
    else:
        ctx._deferred_resource_refusal = None
    usage.pop(RESOURCE_REFUSAL_KEY, None)
    if held:
        usage.update(_last_llm_failure=held, _last_llm_error_kind=held.get("failure_code") or "quota_exhausted")
    return True


def _passive_move_after_yield(error: Any, passive_move: bool) -> bool:
    reason = getattr(error, "control_reason", "")
    return reason == "route_moved" or (passive_move and reason in {"owner_launch_authority_unavailable", "owner_model"})


@avoid_profiles_scoped
@task_timing_scope(reuse=True)
def run_llm_loop(
    messages: List[Dict[str, Any]], tools: ToolRegistry, llm: LLMClient,
    drive_logs: pathlib.Path, emit_progress: Callable[..., None], incoming_messages: queue.Queue,
    task_type: str = "", task_id: str = "",
    budget_remaining_usd: Optional[float] = None,
    event_queue: Optional[queue.Queue] = None,
    initial_effort: str = "medium",
    drive_root: Optional[pathlib.Path] = None,
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """Run the tool loop."""
    ctx = tools._ctx
    _reset_turn_state(ctx)
    append_opening_reply(messages, ctx, _initialize_owner_directives(ctx, messages))  # beside the opening words
    (active_model, active_effort, active_use_local, _preferred_context_mode, active_context_mode,
     context_fit_plan) = _initial_round_route(ctx, llm, initial_effort)
    from ouroboros.memory_occasion import start_trace

    llm_trace: Dict[str, Any] = {"reasoning_notes": [], "tool_calls": [], **start_trace(ctx)}
    accumulated_usage: Dict[str, Any] = {"_task_attempt": getattr(ctx, "task_attempt", None)}
    ctx._accumulated_usage = ctx.model_turn_state.usage = accumulated_usage
    ctx._reasoning_retirement_progress = emit_progress
    invalidate_task_cache_splits(task_id or getattr(ctx, "task_id", ""))  # rebuilt attempt = new prefix
    saved, saved_pause = _reload_wait_or_pause(ctx)
    saved_working = _load_working_recovery(ctx, messages) if not (saved or saved_pause) else {}
    continuation = saved or saved_pause or saved_working
    if not continuation:
        accumulated_usage["initial_model_request"] = {"model": active_model, "use_local": active_use_local}
        _emit_physical_mode(event_queue, task_id, drive_logs, context_fit_plan, active_context_mode)
        if active_context_mode != "nano":  # that one has its own line, after its first answer (``window_learning.note_nano``)
            _note_low_start(ctx, context_fit_plan, active_context_mode, task_id or str(getattr(ctx, "task_id", "") or ""), event_queue)
    cost_ceiling = _resolve_task_cost_ceiling(ctx, budget_remaining_usd)
    if cost_ceiling.root_cap_usd is not None:
        # Resumed/late-started members see tree spend before their first pacing surface.
        _loop_tree_accounting(refresh=True, max_age_sec=0.0)
    tool_schemas = continuation["tool_schemas"] if continuation else initial_tool_schemas(tools, context_mode=active_context_mode)
    tool_schemas, _enabled_extra_tools = _setup_dynamic_tools(tools, tool_schemas, messages, context_mode=active_context_mode, gateway=True)
    retry_mail_root = drive_root if task_type == "task" and task_id and task_id == getattr(ctx, "task_id", None) else None
    ctx.event_queue, ctx.task_id, ctx.messages = event_queue, task_id, messages
    ctx._loop_incoming_messages = incoming_messages  # what the root seal and a waiting send peek at
    stateful_executor = StatefulToolExecutor()
    exit_ctx = _LoopExitContext(tools, drive_root, task_id, event_queue, drive_logs, accumulated_usage, llm_trace,
                                ctx, getattr(ctx, "_execution_trace", None))
    _owner_msg_seen: set = set()
    MAX_ROUNDS = _resolve_loop_max_rounds(ctx)
    round_idx, free_redial, transport_wait, passive_route_moved = 0, False, None, False
    limit_ctx: Optional[_RoundLimitContext] = None
    ctx._execution_trace, ctx._standard_retry_mark = llm_trace, standard_retry_marker(
        accumulated_usage, event_queue, task_id, work_attempt(ctx, task_id), drive_root=canonical_data_root(ctx))

    def round_limits(index):
        return _finalize_limit_ctx(_RoundLimitContext(
            messages, llm, active_model, active_effort, 3, drive_logs, task_id, index, event_queue,  # max_retries for every route
            accumulated_usage, task_type, active_use_local, MAX_ROUNDS, drive_root=drive_root, emit_progress=emit_progress,
            incoming_messages=incoming_messages, owner_msg_seen=_owner_msg_seen, tool_schemas=tool_schemas), tools, llm_trace)

    try:
        (active_model, active_effort, active_use_local, active_context_mode, round_idx, context_fit_plan, cost_ceiling,
         pending_tool_budget, pending_no_tool_budget, free_redial) = _resume_continuation(
            tools, (saved, saved_pause, saved_working), messages, llm_trace, accumulated_usage, _owner_msg_seen,
            (active_model, active_effort, active_use_local, active_context_mode, round_idx, context_fit_plan),
            cost_ceiling, budget_remaining_usd, retry_mail_root=retry_mail_root)
        if continuation:  # its saved attempt's Standard retry, which a new attempt never takes
            ctx._standard_retry_mark.resume()
        pending_candidate = resume_delivery_candidate(tools, saved_working or saved_pause, tool_schemas)
        restored = saved_working  # retired once the first round read what its owed diagram repair left (settle_repair)
        candidate_tail = ((continuation.get("resume_point") or continuation.get("working") or {}).get("budget_tail")
                          if pending_candidate else None)
        while True:
            if not (free_redial or pending_tool_budget or pending_candidate):
                for key in ("_quota_round", NANO_STEP_KEY): accumulated_usage.pop(key, None)
                round_idx += 1  # Only a new round counts; a transport wait or retained tail does not.
                passive_route_moved = False
            free_redial = False
            prepare_legacy_round(accumulated_usage, round_idx)

            ctx = tools._ctx
            (active_model, active_use_local, active_effort, context_fit_plan,
             active_context_mode) = bind_round_route(
                tools, messages, (active_model, active_use_local, active_effort), context_fit_plan,
                active_context_mode, _preferred_context_mode, tool_schemas, llm=llm, pending_tool_budget=pending_tool_budget)

            limit_ctx = round_limits(round_idx)
            limit_ctx.resume_candidate = pending_candidate
            limit_ctx.budget_tail = ((candidate_tail if pending_candidate else None)
                                     or ("tool" if pending_tool_budget else "no_tool"))
            restored = settle_repair(tools, limit_ctx, restored)
            if lost := _presence_conversation_lost(ctx):
                # A Presence author stopped while it had yielded its conversation (#1536).
                return _forced_end(limit_ctx, _presence_lost_terminal(limit_ctx, lost))
            if MAX_ROUNDS is not None and round_idx > MAX_ROUNDS:
                # Live hold: a paid [ROUND_LIMIT] dial would be a resend (no wake receipt) — no-call unknown terminal.
                if _delegate_hold_close(tools, drive_logs=drive_logs, task_id=task_id,
                    detail="round_limit") == "active":
                    accumulated_usage["_last_llm_error_kind"] = "provider_outcome_unknown"
                    return _forced_end(limit_ctx, _handle_provider_unavailable(limit_ctx, error_kind="provider_outcome_unknown"))
                return _forced_end(limit_ctx, _handle_round_limit(limit_ctx))

            transport_wait, saved_pause = carry_round_wait(limit_ctx, transport_wait, saved_pause), {}  # before a rail can park
            # Tuple, not a sum: an APPENDED short owner message must also read as new input (final-pair fable F1).
            _pre_drain_sig, _pre_owner_rev = transcript_growth_signature(messages), owner_input_revision(ctx)
            _controls = drain_before_completion(tools, limit_ctx, pending_candidate=pending_candidate, drain=_drain_incoming_messages)
            if _controls.get("agent_note"):
                pending_candidate = False  # a ready answer is context, not consideration of new mail
            active_model, active_use_local, active_effort, context_fit_plan, active_context_mode = after_mail(
                limit_ctx, context_fit_plan, active_context_mode, _preferred_context_mode, _controls)
            if _controls.get("owner_carried_addressed") or _controls.get("place_event") or owner_input_revision(ctx) != _pre_owner_rev:
                passive_route_moved = False
            _held = _delegate_hold_round_top(tools, limit_ctx, _controls, emit_progress, new_input=transcript_growth_signature(messages) != _pre_drain_sig)
            if _held in ("park", "redrain"):  # no model call: the next top drains first (a parked hold's wake too)
                free_redial = True
                continue
            if isinstance(_held, tuple):  # the unknown no-resend terminal: zero provider calls
                return _held
            # An ask, Hurry, waking place or moved route can end the lap, never the same binding's Retry-After.
            transport_wait = interrupted_retry_after(limit_ctx, transport_wait, _controls)
            _early_final = _maybe_early_finalize(
                limit_ctx, tools, _controls, transport_episode=transport_wait, cost_ceiling=cost_ceiling)
            if _early_final is not None:
                return _forced_end(limit_ctx, _early_final)
            cost_ceiling = _resolve_task_cost_ceiling(ctx, budget_remaining_usd)  # a warm Resume may lift it (#2566)

            if pending_candidate or pending_tool_budget:
                tail_result = (
                    _finalize_loop_candidate(None, limit_ctx, tools, emit_progress, resume_candidate=True)
                    if pending_candidate else
                    _finish_tool_tail(limit_ctx, tools, emit_progress, budget_remaining_usd, cost_ceiling,
                                      active_model, active_use_local, active_effort)
                )
                if tail_result is not None:
                    return tail_result
                pending_no_tool_budget = pending_no_tool_budget or pending_candidate
                pending_candidate = pending_tool_budget = False
                continue

            if pending_no_tool_budget:
                pending_no_tool_budget = False
                if (budget_result := _finish_no_tool_round_budget(limit_ctx, budget_remaining_usd, cost_ceiling)) is not None:
                    return budget_result

            if (refused := refused_door_end(tools, limit_ctx)) is not None:
                return refused
            if transport_wait is not None and transport_wait.redial_at is not None:
                if not _wait_for_round_redial(limit_ctx, transport_wait, mailbox_read_failed=_controls.get("mailbox_read_failed", False)):
                    return _end_round_with_provider_failure(limit_ctx, transport_wait)
                if transport_wait.redial_at is not None:
                    free_redial = True  # another pending owner signal; drain again before dispatch
                    continue
                if transport_wait.inline:
                    transport_wait = None  # the ordinary round goes on
                    settle_wait_mark(ctx, transport_wait)
            model_call, passive_move = None, False  # this round's call, once it starts: a yield before it keeps the loop's own state
            try:
                if timeout_repeat_blocked(accumulated_usage) or legacy_resume_held(accumulated_usage, task_id, round_idx):
                    return _timeout_repeat_handover(limit_ctx, transport_wait, llm_trace)
                passive_move, passive_route_moved = passive_route_moved, False
                if _skip_acting_round_call(transport_wait, limit_ctx, tools,
                        active_model=active_model, active_use_local=active_use_local, passive_move=passive_move):
                    msg, cost = None, 0.0  # revisit configured alternatives without resending the skipped route
                else:
                    deliver_owed_task_wait(limit_ctx)  # a woken native task wait answers in this very request
                    _inject_round_checkpoints(
                        round_idx=round_idx, messages=messages, accumulated_usage=accumulated_usage, tools=tools,
                        event_queue=event_queue, task_id=task_id, drive_logs=drive_logs,
                        budget_remaining_usd=budget_remaining_usd, cost_ceiling=cost_ceiling, active_use_local=active_use_local,
                        llm_trace=llm_trace)

                    messages = _run_round_compaction(messages, _CompactionRoundContext(
                            tools=tools, drive_root=drive_root, drive_logs=drive_logs,
                            task_id=task_id, round_idx=round_idx, event_queue=event_queue,
                            emit_progress=emit_progress, tool_schemas=tool_schemas))
                    _seal_decision_input(limit_ctx, messages, opening=round_idx == 1 and not continuation)

                    model_call = _RoundModelCallContext(
                        llm=llm, messages=messages, tools=tools, context_fit_plan=context_fit_plan,
                        active_model=active_model, tool_schemas=tool_schemas,
                        active_effort=active_effort, max_retries=limit_ctx.max_retries,
                        drive_logs=drive_logs, task_id=task_id, round_idx=round_idx,
                        event_queue=event_queue, accumulated_usage=accumulated_usage, task_type=task_type,
                        active_use_local=active_use_local, active_context_mode=active_context_mode,
                        drive_root=drive_root, emit_progress=emit_progress)
                    model_call.transport_continuation = stamp_transport_wait_redial_flags(accumulated_usage, transport_wait, PRIMARY_REFUSAL_KINDS)
                    unsent_fallback_wait.claim_model_retry(transport_wait, model_call)
                    with round_window(ctx), receiver_abandonable(), working_checkpoint.model_call_scope(limit_ctx):
                        msg, cost, active_context_mode = _call_round_model(model_call)
                    active_model, active_use_local = model_call.active_model, model_call.active_use_local
                    context_fit_plan = model_call.context_fit_plan
                if msg is None and accumulated_usage.get("_transport_wait_closed"):
                    return _end_round_with_provider_failure(limit_ctx, transport_wait)
                if msg is None and _delegate_hold_latch(
                        tools, error_kind=str(accumulated_usage.get("_last_llm_error_kind") or ""), drive_logs=drive_logs,
                        task_id=task_id, emit_progress=emit_progress, transport_episode=transport_wait):
                    transport_wait = None  # The leaf wake owns resumption, without a provider probe.
                    continue
                limit_ctx.active_model, limit_ctx.active_use_local = active_model, active_use_local
                if msg is None and (TIMEOUT_REPEAT_KEY in accumulated_usage or legacy_resume_held(accumulated_usage, task_id, round_idx)):
                    return _timeout_repeat_handover(limit_ctx, transport_wait, llm_trace)
                # Configured routes before any wait but a primary's first lost answer; an active episode owns its outcome.
                # Fallbacks and an owner-wait resend are author calls too, receipted in their own window.
                # Their physical sender retains any late answer after this wait leaves.
                with round_window(), receiver_abandonable(), working_checkpoint.model_call_scope(limit_ctx):
                    (msg, active_model, active_use_local, context_fit_plan, active_context_mode,
                     transport_wait) = _recover_failed_round(
                        limit_ctx, tools, msg, transport_wait, context_fit_plan=context_fit_plan,
                        active_context_mode=active_context_mode, emit_progress=emit_progress, **({"passive_move": True} if passive_move else {}))
            except ModelWaitInterrupted as error:
                transport_wait = _wait_to_park(limit_ctx, error, transport_wait)
                controlled = _handle_model_wait_control(limit_ctx, error, transport_episode=transport_wait)
                if controlled is not None:
                    return _forced_end(limit_ctx, controlled)
                if model_call is not None:  # the redial starts from what the yielded call applied (wait card, view, low)
                    active_model, active_use_local = model_call.active_model, model_call.active_use_local
                    context_fit_plan, active_context_mode = model_call.context_fit_plan, model_call.active_context_mode
                transport_wait, free_redial = _transport_wait_after_yield(transport_wait, error, limit_ctx), True
                passive_route_moved = _passive_move_after_yield(error, passive_move)
                continue
            finally:  # an answer, a leaf's hold, a moved route: whatever closed the wait, its mark goes with it
                settle_wait_mark(ctx, transport_wait)
            # A wait-card switch can change the route within this very call.
            # Delivery/finalization in the same round must use that applied route.
            limit_ctx.active_model = ctx.active_model = active_model
            limit_ctx.active_use_local = ctx.active_use_local = active_use_local
            ctx.context_fit_plan, ctx.active_context_mode = context_fit_plan, active_context_mode
            ctx._current_llm_call_meta = dict(accumulated_usage.get("_last_llm_call_meta") or {})  # after a recovered route too
            if msg is None and (output_step := output_recovery.next_step(accumulated_usage)):
                if output_step == "finish":
                    return output_recovery.finish(limit_ctx)
                # The episode owner persisted the facts with its informed allowance.
                pending_no_tool_budget = True  # an unfinished no-tool round keeps the same budget tail (#1223)
                continue
            if msg is None and transport_wait is not None:
                if _wait_for_round_redial(limit_ctx, transport_wait):
                    free_redial = True
                    continue
                return _end_round_with_provider_failure(limit_ctx, transport_wait)
            from ouroboros.context_renewal import renew_after_refusal
            if msg is None and (last_step(limit_ctx, tools) or renew_after_refusal(limit_ctx, tools) or (
                    free_redial := model_call is not None and project_start_input(model_call, last=True))):  # owner Q1=A: the same task in a fresh view
                context_fit_plan, active_context_mode = ctx.context_fit_plan, ctx.active_context_mode  # or, last and redialled in this same round, an unread start's exact pointer: the view walked for it (a renewal keeps its plan)
                free_redial = free_redial or CONTEXT_REFUSAL_ROUND_KEY not in accumulated_usage  # a renewal spent the latch on an unread Nano start's cut, or the round's last step: this very round
                continue
            if msg is None:
                return _end_round_with_provider_failure(limit_ctx, transport_wait)

            context_fit_plan, active_context_mode = _record_answered_request(
                tools, messages, round_idx, accumulated_usage, event_queue, task_id, drive_logs, tool_schemas, msg)
            tools._ctx._request_wire_custom_receipts = accumulated_usage.pop(CUSTOM_RECEIPTS_USAGE_KEY, ())
            msg, tool_calls = output_recovery.admit_calls(tools._ctx, msg, drive_logs)  # its raw record stays as received
            content = msg.get("content")
            output_recovery.latch_final_marker(limit_ctx, msg)  # a commentary or a cut is never the answer to fall back on
            # Every metered response counts as nanny progress; its delegate verb requests
            # anchor here, before the batch's saves or a park (a cold tail replays none).
            _note_nanny_delegate_activity(tools._ctx, round_idx, accumulated_usage, tool_calls, tools=tools)
            if not tool_calls:
                if ctx._recovered_tool_draft and _last_assistant_text([{"role": "assistant", **msg}]):
                    ctx._recovered_tool_draft = None  # newer prose supersedes the tool-round draft
                final_result = (None if (kept := output_recovery.intermediate_reply(limit_ctx, msg, emit_progress)) is True
                                else kept or _finalize_loop_candidate(content, limit_ctx, tools, emit_progress, assistant_message=msg))
                if final_result is None:
                    # Unfinished, intermediate (commentary) or a cut batch that started nothing: the loop keeps spending
                    # on the SAME budget tail a tool round does. A ready answer returns above and buys no extra wrap-up.
                    pending_no_tool_budget = True
                    continue
                return final_result

            append_ordinary_tool_reply(ctx, messages, msg)
            limit_ctx.budget_tail = "tool"
            working_checkpoint.save_before_effects(limit_ctx)  # no tool starts over an unsaved batch
            show_round(limit_ctx, content, msg, emit_progress, transport_wait=transport_wait, emit=_emit_round_progress,
                       batch=functools.partial(_dispatch_tool_batch, limit_ctx, tools, tool_calls, stateful_executor,
                                               transport_wait))  # a control its optional repair met: the batch unstarted
            round_starts(ctx)  # the next round's preparation starts at this batch's end
            working_checkpoint.save_or_log(limit_ctx, "post_batch")  # BEFORE any owner-wait park
            stopped = finish_completed_stop(tools, limit_ctx, emit_progress, budget_remaining_usd, cost_ceiling)
            if stopped is not None:
                return stopped
            wait_after_tools(ctx, messages, llm_trace, accumulated_usage,
                             round_idx, tool_schemas, _owner_msg_seen)
            # Every completed batch rejoins one control/budget tail, warm or cold.
            pending_tool_budget = True
    except (BudgetExceeded, BillingAuthorityUnavailable, ControlAuthorityUnavailable) as exc:  # only the first is money
        money = isinstance(exc, BudgetExceeded)
        _delegate_hold_close(tools, drive_logs=drive_logs, task_id=task_id, detail="budget" if money else "authority")
        handle = _handle_budget_exceeded if money else _handle_authority_unavailable
        try:
            return handle(exc, exit_ctx, limit_ctx=limit_ctx, episode=transport_wait)
        except ModelWaitInterrupted as interrupted:  # a refused-dispatch HOLD ended by control: the sibling clause below never sees it
            return _loop_exit_after_exception(interrupted, limit_ctx, exit_ctx, llm_trace, transport_wait)
    except Exception as exc:
        if limit_ctx is None and saved and isinstance(exc, ModelWaitInterrupted):
            limit_ctx = round_limits(saved["round_idx"])  # a hard stop during the restored park precedes round setup
        return _loop_exit_after_exception(exc, limit_ctx, exit_ctx, llm_trace, transport_wait)
    finally:
        from ouroboros.delegate_custody_reconcile import defer_loop_exit_audit

        with timed_phase("cleanup"), defer_loop_exit_audit(accumulated_usage):
            working_checkpoint.save_terminal(limit_ctx)  # a returned result's drained mail: saved, then ACKed
            _delegate_hold_close(tools, drive_logs=drive_logs, task_id=task_id, detail="loop_exit")
            settle_wait_mark(tools._ctx, None, leaving=True)
            _cleanup_loop_resources(stateful_executor, exit_ctx)

# Cohesive leaves own the implementations below. Keep the full re-export
# surface: production callers and tests address these historical loop bindings,
# and sibling leaves resolve their call-time handles through this module.
from ouroboros.loop_messages import (  # noqa: E402, F401 -- intentional public re-exports
    _emit_checkpoint_event,
    _extract_plain_text_from_content,
    _append_or_merge_user_message,
    _evict_stale_image_blocks,
    _append_or_merge_user_content,
    _owner_marked_content,
    _record_owner_directive,
    _initialize_owner_directives,
    _visible_round_text,
    _emit_round_progress,
    owner_input_revision,
    show_round,
    transcript_growth_signature,
)
from ouroboros.loop_messages import (  # noqa: E402, F401 -- intentional public re-exports
    _latch_final_answer_marker,
    _handle_text_response,
)
from ouroboros.delivery_seal import (  # noqa: E402, F401 -- intentional public re-exports
    FenceOutcome,
    _begin_task_acceptance_fence,
    _end_task_acceptance_fence,
    _owner_generation_changed,
    _release_for_owner_followup,
)
from ouroboros.loop_round_limits import (  # noqa: E402, F401 -- intentional public re-exports
    _CompactionRoundContext,
    _drain_incoming_messages,
    _context_overflow_retries,
    _run_round_compaction,
    _RoundLimitContext,
    _handle_round_limit,
    _handle_forced_finalization,
    _handle_owner_stop_finalization,
    _handle_provider_unavailable,
    _handle_model_wait_control,
    _loop_exit_after_exception,
    _maybe_deadline_local_finalize,
    _maybe_early_finalize,
    _finalize_limit_ctx,
)
from ouroboros.loop_nudges import (  # noqa: E402, F401 -- intentional public re-exports
    _skill_names_touched_by_trace,
    _skill_finalization_message,
    _plan_gate_decision,
    _plan_gate_reminder,
    _plan_gate_disclosure,
    _maybe_inject_time_budget_milestone,
    _maybe_inject_cost_budget_milestone,
    _inject_round_checkpoints,
    _forced_delegation_note,
    _maybe_inject_finalization_nudges,
    _claim_pre_delivery_notice,
    _answer_protocol_active,
)
from ouroboros.loop_model_call import (  # noqa: E402, F401 -- intentional public re-exports
    RESOURCE_REFUSAL_KEY,
    _adopt_fallback_route,
    _recover_failed_round,
    _snapshot_context_fit_usage,
    _restore_context_fit_usage,
    _run_cross_model_fallback_chain,
    _rebind_context_fit_plan,
    _emit_physical_mode,
    _RoundModelCallContext,
    _context_fit_round_id,
    _main_context_profile,
    _remember_main_fit,
    _measure_round_main_fit,
    _measure_main_context_view,
    _physical_context_for_fit,
    _dispatch_round_model,
    _reproject_actual_overflow_low,
    _failed_capture_is_comparable,
    _strict_context_shrink_predicate,
    _emit_overflow_retry_skipped,
    _call_round_model,
)
from ouroboros.loop_budget import (  # noqa: E402, F401 -- intentional public re-exports
    _server_web_allowed_by_task,
    _finish_no_tool_round_budget,
    _finish_tool_round_budget,
    _check_budget_limits,
    _resolve_task_cost_ceiling,
    _wrapup_global_remaining,
    _TREE_ACCOUNTING_MAX_STALE_SEC,
    _loop_tree_accounting,
    _soft_land_exhausted_ceiling,
    _LoopExitContext,
    _handle_budget_exceeded,
    _handle_authority_unavailable,
    _cleanup_loop_resources,
    _service_identity_projection,
    _finalize_task_services,
    _prepare_post_tool_budget_context,
)
from ouroboros.loop_delivery import (  # noqa: E402, F401 -- intentional public re-exports
    resume_delivery_candidate,
    finish_completed_stop,
    DeliveryCandidate,
    _swarm_handoff_attempt,
    _compute_subagent_handoff,
    _delivery_evidence_state,
    _unaccepted_delivery_binding,
    _publish_delivery_candidate,
    _replace_delivery_candidate,
    _ensure_explicit_acceptance_binding,
    _forced_unaccepted_binding,
    _live_delivery_candidate,
    _current_delivery_candidate,
    _degrade_retained_delivery_candidate,
    _merge_finalization_trace,
    _delivery_control_prompt,
    _delivery_replace_required,
    _arm_delivery_control,
    _hold_delivery_for_skill_action,
    _parse_delivery_control_object,
    _parse_delivery_control_body,
    _classify_parsed_delivery_control,
    _resolve_forced_delivery_control_body,
    _resolve_delivery_control,
    _DELIVERY_HOLD_CONTROLS,
    _SKILL_ACTION_HOLD_CONTROL,
    _compose_delivery_suffix,
    _no_tool_final_answer,
)
from ouroboros.loop_forced_finalization import (  # noqa: E402, F401 -- intentional public re-exports
    _load_direct_child_results,
    _direct_child_results,
    _child_disposition_state,
    _project_child_result_dispositions,
    _record_forced_finalization,
    _forced_orphan_note,
    _claimed_child_dispositions,
    _undecided_children_listing,
    _enforce_plan_gate,
    _finalize_forced_services,
    _disclose_service_finalization,
    _drain_forced_owner_directives,
    _call_forced_model_once,
    _publish_model_forced_candidate,
    _publish_stale_forced_candidate,
    _forced_fallback_result,
    _resolve_forced_delivery_control,
    _forced_final_answer,
    _FORCED_BEST_EFFORT_TAIL,
    _prepare_forced_prompt,
)

from ouroboros.loop_routes import _apply_round_route_overrides, final_request  # noqa: E402, F401 -- loop facade
from ouroboros.loop_routes import bind_round_route, after_mail
from ouroboros.delivery_facts import settle_repair  # noqa: E402 -- a restored owed repair's row, read first
from ouroboros.context_input_selection import project_start_input
from ouroboros.route_choice import initial_round_route as _initial_round_route
