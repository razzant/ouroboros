"""Same-task owner waiting at a completed-tool boundary.

The queue owns admission and active worker capacity. This module preserves the
native continuation through the existing source store. Pooled workers wait on
their command queue; direct actors use the same mailbox and task controls without
holding pooled capacity. A warm wake continues the original stack and browser;
a confirmed planned-restart handoff can load a cold continuation. A validated
model sleep may also transfer to the existing exact budget-pause owner on stop;
its owner-wait state becomes ``retained`` and explicit Resume is required.
Quiz/review waits keep their existing authority. Source bytes outlive grants.

An optional bound (``escalate(max_wait_minutes=N)``) rides the checkpoint as an
ABSOLUTE stamp (``wait_deadline_at``), so a planned restart resumes the same
bound instead of starting it over. Both callbacks report a typed wake cause
(``answer``, ``owner_text``, ``hurry``, ``mail:<task_id>``, ``timeout`` or
``control:<reason>``; ``control:owner_pause`` wakes a warm wait so the owner's
Pause reaches its boundary without a model round). Stop, cancel, deadline and absolute ceiling are checked
first; a timeout is not an answer and creates no new wait state, and a hurry
is a request to finish sooner, never an answer.
"""

from __future__ import annotations

import json
import logging
import pathlib
import queue
import time
import uuid
from dataclasses import asdict
from typing import Any

from ouroboros.artifacts import read_actor_source_bytes, store_actor_source_bytes
from ouroboros.delegate_output import read_coverage, restore_read_coverage
from ouroboros.native_task_wait import cursors_json
from ouroboros.transcript_prefix import OBSERVER_STATE_ATTRS, route_key, sanction_rewrite
from ouroboros.observability import without_finalization_timing
from ouroboros.owner_held_state import capture_held_rows, restore_held_rows
from ouroboros.owner_mailbox import OwnerMailboxPeek
from ouroboros.serving_preferences import restore_work_route_checkpoint, work_route_checkpoint
from ouroboros.task_results import _TRULY_TERMINAL_STATUSES, load_task_result
from ouroboros.utils import utc_now_iso
from ouroboros.task_store import patch_document
from ouroboros.transport_custody import legacy_transport_round, restore_transport_round

# ``tools.review_result``'s facts of what its delivery step already showed (findings, a changed request asked
# about, a refusal), each JSON at its owner; carried by value, never decided here.
_RESULT_REVIEW_SHOWN = ("_result_review_shown", "_result_review_request_asked", "_result_review_refused",
                        "_result_review_revision_asked")
# Saved and restored across a resume: exposure gating compaction, ``mark_anchors``, Max wish, forms, breakage told.
_CONTEXT_OBSERVATION_KEYS = ("_last_context_observation", "_inspected_context_view", "_pending_compaction",
                             "_max_wish", "_view_forms", "_historical_author_inputs", "_pending_owner_dialogue",
                             "_mark_changes_since", *OBSERVER_STATE_ATTRS, "_capability_breakage_told", "_held_note_relay",
                             "_update_quiz_post_answer", "_attachment_files", "_attachment_observed")
log = logging.getLogger(__name__)


def classify_wake(entries: list[dict], quiz_id: str, *, peer_question_id: str = "") -> str:
    """The typed cause of a wake; a wake is never an answer by default.

    Closed vocabulary (TZ-2 B2): ``answer`` (this card, or the sender's answer
    letter to this wait's peer question), ``owner_text`` (the owner's own words,
    or an answer to another card), ``hurry`` (the owner's typed acceleration
    control: a request to finish sooner, never an answer), ``mail:<task_id>``
    (task mail, naming its sender; ``mail:unknown`` when it names none),
    ``unknown`` (nothing observed); the callers add ``timeout`` and
    ``control:<reason>``.
    Precedence: control, this wait's answer, owner words, hurry, mail.
    """
    from ouroboros.owner_mailbox import (
        KIND_CARD_INPUT, KIND_FINALIZE_NOW, KIND_HURRY, KIND_OWNER_PAUSE, KIND_OWNER_TEXT, KIND_QUIZ_ANSWER,
        KIND_QUIZ_CLOSED, KIND_TASK_MESSAGE, KIND_OWNER_MODEL, passive_mail, place_arrival_wake, tier_only,
    )
    from ouroboros.peer_letters import peer_question_id as _peer_qid, peer_reply_matches

    peer_qid = peer_question_id or _peer_qid(quiz_id)
    entries = [row for row in entries if not (tier_only(row) or passive_mail(row))]
    kinds = [str(row.get("kind") or KIND_OWNER_TEXT) for row in entries]
    if KIND_FINALIZE_NOW in kinds:
        return "control:finalize_now"
    if KIND_OWNER_PAUSE in kinds:
        return "control:owner_pause"
    # This card's answer (``quiz_answer:{asker}:{quiz}`` / ``quiz_answer:{quiz}``) or this peer question's reply.
    answers = [str(row.get("msg_id") or "") for kind, row in zip(kinds, entries) if kind == KIND_QUIZ_ANSWER]
    if quiz_id and not peer_qid and any(msg_id.startswith("quiz_answer:") and msg_id.rsplit(":", 1)[-1] == quiz_id
                                        for msg_id in answers):
        return "answer"
    if peer_reply_matches(entries, peer_qid):
        return "answer"
    if quiz_id and not peer_qid and any(kind == KIND_QUIZ_CLOSED and row.get("msg_id") == f"quiz_closed:{quiz_id}"
                                        for kind, row in zip(kinds, entries)):
        return "question_closed"
    if any(kind in {KIND_OWNER_TEXT, KIND_QUIZ_ANSWER, KIND_CARD_INPUT} or row.get("work_reply") is True
           for kind, row in zip(kinds, entries)):
        return "owner_text"
    if KIND_HURRY in kinds:
        return "hurry"
    if KIND_OWNER_MODEL in kinds:
        return "model"
    for kind, row in zip(kinds, entries):
        if kind == KIND_TASK_MESSAGE and place_arrival_wake(row) is not False:  # the first waking mail
            source = str(row.get("source_task_id") or "").strip()
            return f"mail:{source}" if source else "mail:unknown"
    return "mail:unknown" if entries else "unknown"


def _wait_entries(ctx: Any, read_status: dict | None = None) -> list[dict]:
    """Observe on a private seen-set; only the loop may ACK or deliver; ``read_status`` learns if the read was whole."""
    from ouroboros.owner_mailbox import drain_owner_entries

    return drain_owner_entries(
        pathlib.Path(ctx.drive_root), ctx.task_id,
        set(getattr(ctx, "_loop_mailbox_seen_ids", None) or ()), ctx.task_attempt or 1, _read_status=read_status,
    )


def _fresh_wake(ctx: Any, quiz_id: str, outcome: str, *, peer_question_id: str = "") -> str:
    """An owner answer can land while a pooled wait is awaiting capacity.

    Owner authority (this card's answer, owner words, a control) and the sender's
    answer letter to this wait's peer question replace the reason the resume was
    requested with; anything else replaces only ``unknown``, so a bound that ended
    the wait keeps saying so. A peer question has no card that could close.
    """
    from ouroboros.peer_letters import peer_question_id as _peer_qid

    peer_qid = peer_question_id or _peer_qid(quiz_id)
    try:
        observed = classify_wake(_wait_entries(ctx), quiz_id, peer_question_id=peer_qid)
    except Exception:
        if outcome == "unknown":
            raise  # A failed refresh cannot establish a wake on its own.
        log.warning("Wake refresh unreadable for %s; retaining %s", ctx.task_id, outcome, exc_info=True)
        return outcome
    if observed in {"answer", "owner_text", "control:finalize_now", "control:owner_pause"}:
        return observed
    if not peer_qid and _question_closed(ctx, {"quiz_id": quiz_id}):
        return "question_closed"
    return observed if outcome == "unknown" else outcome


class OwnerWaitSuperseded(ValueError):
    """A compare-and-set lost: the wait row changed identity or state since its read."""


def set_owner_wait(root: Any, task_id: str, wait: Any,
                   expected_wait_id: str | None = None, *, expected_state: str | None = None) -> dict:
    """Update only the existing continuation projection, preserving siblings.

    A callable ``wait`` derives the new row from the CURRENT one inside this same write: a
    transition (``resumed``) never drops what another writer recorded on that wait meanwhile."""
    from ouroboros.task_results import (
        require_writable_task_result_schema,
        stamp_task_result_schema,
    )

    written: dict = {}

    def update(current: dict) -> dict:
        require_writable_task_result_schema(current)
        if not current.get("status") or current.get("task_id") != task_id:
            raise ValueError("owner wait requires its lifecycle owner's task result")
        if current.get("status") in _TRULY_TERMINAL_STATUSES:
            raise ValueError("a terminal task cannot continue owner waiting")
        old = current.get("owner_wait") or {}
        if expected_wait_id is not None and old.get("wait_id") != expected_wait_id:
            raise OwnerWaitSuperseded("owner wait identity changed")
        if expected_state is not None and old.get("state") != expected_state:
            raise OwnerWaitSuperseded("owner wait state changed")
        written.clear()
        written.update(wait(dict(old)) if callable(wait) else wait)
        return stamp_task_result_schema({**current, "owner_wait": dict(written)})

    patch_document(root, task_id, update)
    return dict(written)


def _wait_bound_fields(ctx: Any) -> dict:
    """The optional bound, as an ABSOLUTE instant plus the minutes it named.

    Absent unless a bound was requested: an unbounded wait must not carry a
    field that reads as one. The stamp (not a remaining count) is what lets a
    planned restart resume the SAME bound instead of granting it again.
    """
    deadline = str(getattr(ctx, "_owner_wait_deadline_at", "") or "")
    if not deadline:
        return {}
    return {"wait_deadline_at": deadline,
            "wait_max_minutes": int(getattr(ctx, "_owner_wait_max_minutes", 0) or 0)}



def continuation_state(ctx: Any, messages: list, trace: dict, usage: dict,
                       round_idx: int, tool_schemas: list, seen: set, *, context_view: tuple | None = None) -> dict:
    """The loop's exact continuation values, never Python handles.

    ONE serializer for every same-ID continuation (owner wait, review park,
    budget pause): the carried fields are the loop's cognition — transcript,
    trace, usage, route, delivery candidate, admission-seal and owner-source
    identities, owner directives — so a second serializer could only drift from this one.
    """
    from ouroboros.context_window import native_load_window_binding
    from ouroboros.continuation_tools import capture_schema_choices
    from ouroboros.model_slots import acting_model_role

    role = acting_model_role(ctx)
    plan = getattr(ctx, "context_fit_plan", None)
    load_window = (native_load_window_binding(plan) if getattr(plan, "model", None) == getattr(ctx, "active_model", None)
                   and getattr(plan, "model_role", None) == role else getattr(ctx, "_restored_native_load_window", None))
    if context_view is not None:
        # Pricing a forced call that never sent must not become the next ordinary call's view.
        # Keep current dialogue/tool results, projected from the pre-price plan's retained sources;
        # only this saved copy changes. The live forced call (legacy soft landing) keeps its own fit.
        from copy import copy

        ctx = copy(ctx)
        ctx.context_fit_plan, ctx.active_context_mode = plan, mode = context_view
        messages = plan.reproject_transcript(messages, mode)
    candidate = asdict(value) if (value := getattr(ctx, "_delivery_candidate", None)) is not None else None
    receipt = candidate.pop("file_receipt", None) if candidate else None
    cost_ceiling = getattr(ctx, "_cost_ceiling", None)
    model_wait = getattr(ctx, "model_wait_context", None)
    model_state = model_wait.continuation_state() if model_wait is not None else {}
    from ouroboros.compatible_profiles import serialize_carried_excluded_pins; from ouroboros.context_fit import UNKNOWN_START
    from ouroboros.delegate_resume import without_answer_projection  # a continuation states no exit's projection
    from ouroboros.held_notes import continuation_capture
    from ouroboros.settings_integrity import captured_cognition
    from ouroboros.start_lease import lease_record

    return without_answer_projection({
        "task_id": ctx.task_id, "task_attempt": int(getattr(ctx, "task_attempt", None) or 1),
        "started_at": getattr(ctx, "task_started_at", None),
        # A successor of this source records its attempt before worker handoff;
        # an absent legacy dispatch mark can only belong to the original run.
        "retained_work_dispatch_protocol": 1,
        "messages": messages, "trace": trace,
        **continuation_capture(plan, getattr(ctx, "active_context_mode", None)),
        **lease_record(ctx, plan),
        # Live timing and a prospective attachment projection belong to the originating process.
        "usage": without_finalization_timing({key: value for key, value in usage.items() if key != "_media_projection"}),
        "cost_ceiling": asdict(cost_ceiling) if cost_ceiling is not None else None,
        "model_wait": model_state, **({"carried_excluded_pins": cep} if (cep := serialize_carried_excluded_pins(ctx)) else {}),
        "cognition": captured_cognition(),
        "nanny_activity": {key: getattr(ctx, key, None) for key in (
            "_nanny_metered_progress", "_nanny_delegate_baseline",
        )},
        "context_model_role": role,
        **({"load_window_binding": load_window} if load_window else {}),
        # An armed hint has not gone out; its chosen form proves no start (``context_fit.restored_start``).
        "context_start": list(UNKNOWN_START if getattr(plan, "first_contact_normal", None) is not None
                              else getattr(plan, "start", None) or ("", "")),
        "context_observations": {key: value for key in _CONTEXT_OBSERVATION_KEYS
                                 if (value := getattr(ctx, key, None)) is not None},
        "round_idx": round_idx, "tool_schemas": tool_schemas, "tool_frame": getattr(plan, "tool_frame", ""),
        **capture_schema_choices(ctx),
        "seen": sorted(seen), "owner_directives": getattr(ctx, "_owner_directives", []), "owner_evidence": list(getattr(ctx, "_owner_evidence", None) or ()),
        "sleep_interaction_seen": dict(getattr(ctx, "_sleep_interaction_seen", None) or {}),
        "shown_wakes": dict(getattr(ctx, "_shown_wakes", None) or {}),  # each run's last wake shown whole, its ACK saved or not
        "held_dependencies_seen": dict(getattr(ctx, "_held_dependencies_seen", None) or {}),
        "held_dependencies_order": dict(getattr(ctx, "_held_dependencies_order", None) or {}),
        "held_dependency_sources": dict(getattr(ctx, "_held_dependency_sources", None) or {}),
        "wake_sources": dict(getattr(ctx, "_wake_sources", None) or {}),
        "read_coverage": read_coverage(str(ctx.task_id)),  # what of those sources was already delivered
        # An armed or woken native task wait owes its result to the next request (``native_task_wait``),
        # read against the beacon cursors the actor was shown.
        "pending_task_wait": getattr(ctx, "_pending_task_wait", None) or None,
        "wait_attention_cursors": cursors_json(getattr(ctx, "_wait_attention_cursors", None)),
        **capture_held_rows(ctx),
        "open_relays": dict(getattr(ctx, "_open_relays", None) or {}),
        # An unreadable record leaves an unsettled seed (``owner_held_state``).
        "held_state_seed": None if (seed := getattr(ctx, "_held_state_seed", None)) is None else sorted(seed),
        # Own queued acts: a resumed turn tells what became of each once too, and may still reply about the works they
        # name (finish_task / send_user_message about_work); restore guards the task identity for that.
        "unconfirmed_routing_acts": list(getattr(ctx, "unconfirmed_routing_acts", None) or []),
        "restart": {
            "request": dict(getattr(ctx, "pending_restart_request", None) or {}),
            "reason": getattr(ctx, "pending_restart_reason", None),
            "evolution": bool(getattr(ctx, "pending_restart_is_evolution", False)),
        },
        "route": {**{key: getattr(ctx, key, None) for key in (
            "active_model", "active_effort", "active_use_local", "active_context_mode",
            "active_model_override", "active_effort_override", "active_use_local_override",
            "active_role_override", "_switch_role", "route_wait_on_primary", "primary_route", "_route_facts_pending",
            "route_choice", "_pending_handover_reason",  # a host switch may still be waiting for its first reply
            "_lead_episode", "_lead_cause", "_lead_return_from", "_lead_role",  # one departure fact, including an unaccepted return
            "_owner_model_applied_id",  # only a completed handover survives a checkpoint
            "_owner_processing_applied_id",  # a tier act the mind was already told of
        )}, "work_route_options": work_route_checkpoint(ctx)},
        "delivery_candidate": candidate,
        **({"delivery_candidate_file_receipt": receipt} if receipt is not None else {}),  # old constructor
        "delivery": {key: getattr(ctx, key, None) for key in (
            "_delivery_candidate_revision", "_delivery_control_required", "_delivery_author",  # who wrote its bytes
            "_delivery_evidence_revision", "_delivery_evidence_fingerprint", "_restored_owner_revision",
            "_delivery_effective_criteria", "_completion_held_file_receipt",
            "_acceptance_ack_source_sha256", "_completion_request", "_completion_conflict", "_completion_selected",
            "_completion_observation", "_completion_held_sha256", "_completion_riding_send", "_presence_completion",
            "_presence_completion_owner_revision",
            "_place_message_calls", "_records_only_noted", "_restored_send_unknown", "_message_address_unknown", "_place_words_told",
            "_presence_forced_declaration", "_presence_forced_pending", "_presence_completion_accepted",
            "_presence_selection_seq", "_presence_released", "_presence_delivered", "_presence_covered",
            "_swarm_handoff_attempt", "_task_acceptance_sealed_fence_token", "_task_acceptance_sealed_fence_generation",
            "_owner_reply_revision", "_answered_reply_rows", "_owner_message_sent", "_main_message_sent", "_main_message_sent_latest", "_pre_delivery_noticed", "_pre_delivery_ask_shown",
            "_red_check_noticed", "_subagent_handoff_shown", "_delivery_repair", "_display_checked", "_display_repaired",
        ) if getattr(ctx, key, None) is not None},
        # The block keeps its stored name; the task-acceptance flags it once carried are gone
        # (a pre-fold continuation still has them: ``restore_continuation_state`` ignores them).
        "acceptance": {
            # The validated wait/finish choice outlives its consumed selection; turn
            # start resets it, so only the current choice rides.
            "_acceptance_pending_review_choice": str(getattr(ctx, "_acceptance_pending_review_choice", "") or ""),
            # A left commit/change review wait, by value; its owner token says whether a
            # restored copy still has live custody in the resuming process.
            "_left_review_wait": dict(w) if isinstance(w := getattr(ctx, "_left_review_wait", None), dict) else None,
            # What the result review already put before the mind, as its owner keeps it (JSON); a review
            # still running is read again from its ledger, never carried.
            **{key: getattr(ctx, key) for key in _RESULT_REVIEW_SHOWN if getattr(ctx, key, None)},
        },
    })


def store_continuation_source(ctx: Any, state: dict, source_id: str) -> dict:
    """Persist one continuation state through the existing actor source store."""
    root = pathlib.Path(ctx.budget_drive_root or ctx.drive_root)
    return store_actor_source_bytes(root, ctx.task_id, category="context_checkpoints", source_id=source_id,
                                    data=json.dumps(state, ensure_ascii=False).encode("utf-8", "backslashreplace"), extension="json")


REASON_OWNER_PAUSE_WARM = "owner_pause"


def _resume_point(round_idx: int, pending: list[str], *, selected: bool, budget_tail: str,
                  abandoned: tuple[str, ...] | list[str] = ()) -> dict:
    return {"round_idx": int(round_idx),
            "phase": "partial_tool_batch_unknown" if pending else "candidate" if selected else "boundary",
            "unanswered_tool_call_ids": list(pending), "unanswered_policy": "not_re_executed_execution_unknown",
            "abandoned_model_attempts": list(abandoned), "budget_tail": budget_tail}


def pause_resume_point(limit_ctx: Any, ctx: Any, *, delivery_candidate: bool = False) -> dict:
    """Capture the phase once, whether the pause keeps its stack or releases it."""
    from ouroboros.budget_pause import pending_tool_call_ids
    from ouroboros.loop_output_exhaustion import pause_round
    return _resume_point(
        pause_round(limit_ctx), pending_tool_call_ids(limit_ctx.messages),
        selected=bool(delivery_candidate or getattr(limit_ctx, "resume_candidate", False)),
        budget_tail=getattr(limit_ctx, "budget_tail", "tool"),
        abandoned=list(getattr(ctx, "_abandoned_model_attempts", None) or []),
    )


def working_resume_point(state: dict) -> dict:
    """Derive the same pause program counter from an expanded working-checkpoint state."""
    working = state["working"]
    round_idx = int(state.get("round_idx") or 0) + int(working.get("boundary") == "post_batch" and working.get("budget_tail") == "no_tool")
    return {**_resume_point(round_idx, list(working.get("pending_tool_call_ids") or []),
                            selected=working.get("boundary") == "candidate", budget_tail=str(working.get("budget_tail") or "tool")),
            "recovered_from_working": {"boundary": working.get("boundary"), "seq": working.get("seq")}}


def checkpoint_owner_wait(ctx: Any, messages: list, trace: dict, usage: dict,
                          round_idx: int, tool_schemas: list, seen: set,
                          *, review_binding: str = "", pause: dict | None = None) -> dict:
    """Capture only the live loop's continuation values, never Python handles.

    ``pause`` names the owner Pause a member parks WARM under (its fence id and
    generation, the critics it detached from): reason ``owner_pause``, woken by
    that fence's release, never by ordinary mail. A letter root's ``ask_sender``
    wait (``peer-question:<id>``) parks as ``owner`` with ``peer_question`` and no
    card: its sender's answer letter is its answer.
    """
    wait_id = uuid.uuid4().hex
    sleep = getattr(ctx, "_model_sleep", None) if not (review_binding or pause) else None
    requested = "" if (sleep or pause or review_binding) else str(getattr(ctx, "_owner_wait_requested", "") or "")
    peer_qid = requested.removeprefix("peer-question:") if requested.startswith("peer-question:") else ""
    peer_raw = getattr(ctx, "_peer_question_wait", None) if peer_qid else None
    peer_question = ({"question_id": peer_qid,
                      "sender": str((peer_raw or {}).get("sender")
                                    or ((getattr(ctx, "task_metadata", None) or {}).get("peer_letter") or {}).get("sender_label")
                                    or "")} if peer_qid else None)
    reason = REASON_OWNER_PAUSE_WARM if pause else "review" if review_binding else "sleep" if sleep else "owner"
    quiz_id = "" if (sleep or pause or peer_question) else requested
    bound = {} if pause else _wait_bound_fields(ctx)
    state = {
        **continuation_state(ctx, messages, trace, usage, round_idx, tool_schemas, seen),
        "wait_id": wait_id, "quiz_id": quiz_id,
        **bound,
        "reason": reason, **({"sleep": dict(sleep)} if sleep else {}),
        **({"peer_question": dict(peer_question)} if peer_question else {}),
        **({"owner_pause": dict(pause)} if pause else {}),
        "review_binding": review_binding,
    }
    source = store_continuation_source(ctx, state, "owner-wait-" + wait_id)
    model_state = state.get("model_wait") or {}
    return {
        "wait_id": wait_id, "quiz_id": quiz_id,
        **bound,
        # A model sleep uses model_sleep's source and question readiness contract.
        "reason": reason, **({"sleep": dict(sleep),
                                "sleep_started_at": float(getattr(ctx, "_model_sleep_started", 0) or time.time())}
                               if sleep else {}),
        **({"peer_question": dict(peer_question)} if peer_question else {}),
        **({"owner_pause": dict(pause)} if pause else {}),
        "review_binding": review_binding,
        # Date this wait independently of task lifetime; the stamp survives restart.
        # A review-bound park is dated by its review operation instead.
        **({} if review_binding else {"parked_at": utc_now_iso()}),
        "source_ref": source, "task_attempt": int(ctx.task_attempt or 1),
        "execution_drive_root": str(ctx.drive_root),
        "started_at": getattr(ctx, "task_started_at", None),
        "model_wait_quota_clock": model_state.get("quota_clock", {}),
        # The SAME two carriers every finite-lifetime reader subtracts: the quota
        # union above and the budget-paused interval (#1196, F5). Without it the
        # row's own lifetime check would count a pause as execution.
        **({"budget_paused_sec": model_state["budget_paused_sec"]}
           if "budget_paused_sec" in model_state else {}),
    }


def saved_sleep_checkpoint(root: Any, task_id: str, attempt: int | None = None) -> tuple[dict, dict]:
    """Validate an exact warm-sleep source before shutdown promises retention."""
    row = load_task_result(root, task_id, strict=True) or {}
    wait = row.get("owner_wait") or {}
    if (row.get("status") in _TRULY_TERMINAL_STATUSES or wait.get("state") != "waiting"
            or wait.get("reason") != "sleep" or not wait.get("source_ref")
            or not isinstance(wait.get("sleep"), dict) or not wait["sleep"].get("sleep_id")
            or wait["sleep"].get("mode") != "warm"):
        return {}, {}
    state = json.loads(read_actor_source_bytes(root, task_id, wait["source_ref"]))
    if (state.get("task_id") != task_id or not wait.get("wait_id")
            or state.get("wait_id") != wait["wait_id"] or state.get("reason") != "sleep"
            or state.get("sleep") != wait["sleep"]
            or int(state.get("task_attempt") or 0) != int(wait.get("task_attempt") or 0)
            or not wait.get("task_attempt")
            or attempt is not None and int(wait["task_attempt"]) != int(attempt)):
        return {}, {}
    return wait, state


def governing_continuation(task: dict) -> str:
    """Name the ONE carrier the loop resumes: owner wait, then exact pause, then saved work.

    The loop loads the first present carrier and never falls back when it fails,
    so admission validates that carrier alone. A later carrier legitimately
    retains the earlier saved-work locator; a valid newer one never reads it, and
    an invalid one never falls back to it. Falsy wait/pause fields are absent;
    working recovery is selected by presence, even with an unusable locator.
    """
    if task.get("_owner_wait_resume"):
        return "owner_wait"
    if task.get("_budget_pause_resume"):
        return "exact_pause"
    return "working" if "_working_recovery" in task else ""


def fresh_input(task: dict) -> bool:
    """The task's own first attempt: no governing continuation, retry or reissue of another task."""
    return not (governing_continuation(task) or int(task.get("_attempt") or 1) != 1
                or task.get("original_task_id") or task.get("timeout_retry_from"))


def load_owner_wait(ctx: Any, handoff: dict | None = None) -> dict:
    """Resolve a selected handoff; a stale snapshot cannot revive a spent wait."""
    handoff = handoff or getattr(ctx, "owner_wait_resume", None)
    if not handoff:
        return {}
    root = pathlib.Path(ctx.budget_drive_root or ctx.drive_root)
    row = load_task_result(root, ctx.task_id, strict=True) or {}
    current = row.get("owner_wait") or {}
    if (row.get("status") in _TRULY_TERMINAL_STATUSES
            or current.get("state") != "waiting"
            or current.get("wait_id") != handoff.get("wait_id")
            or not handoff.get("restart_transaction_id")):
        raise ValueError("owner wait continuation is not an active planned-restart handoff")
    state = json.loads(read_actor_source_bytes(root, ctx.task_id, current["source_ref"]))
    if (state.get("task_id") != ctx.task_id
            or state.get("wait_id") != current.get("wait_id")
            or state.get("task_attempt") != int(ctx.task_attempt or 1)):
        raise ValueError("owner wait continuation identity mismatch")
    from ouroboros.task_pacing import restore_cost_ceiling

    # The start's own authority, never the saved number alone (#1128).
    ctx._cost_ceiling = restore_cost_ceiling(ctx, state.get("cost_ceiling"))
    return state


def restore_owner_wait_allowed(root: Any, task: dict, *, strict: bool = False, expiring: bool = False, naming: bool = False,
                               boot_look=None, protect_delegates: bool = False, reselect: bool = False) -> bool:
    """An acknowledged restart and current wait authorize return; a held choice needs a separate Resume.

    A boot uses its own receipt; live admission obeys later Restart. Strict reads preserve faults, expiry
    waives only the explicit deadline, and run protection requires a door that keeps runs."""
    from ouroboros.cancel_intents import has_active_intent
    from ouroboros.deadline_utils import parse_deadline_ts, utc_now
    from ouroboros.delegate_recovery import owner_restart_in_progress
    from ouroboros.delegate_restart_records import RestartLook, receiver_revoked
    from ouroboros.owner_wait_restart import native_wait_source, same_native_wait
    from ouroboros.config import resolve_task_execution_timeout_sec
    from ouroboros.model_wait import execution_elapsed_seconds

    if (not isinstance(handoff := task.get("_owner_wait_resume"), dict)
            or (protect_delegates and handoff.get("without_delegates"))
            or (not naming and boot_look is None and owner_restart_in_progress(root))
            or (boot_look is not None and receiver_revoked())):
        return False
    root = pathlib.Path(root)
    task_id = str(task.get("id") or "")
    row = load_task_result(root, task_id, strict=True) or {}
    wait = row.get("owner_wait") or {}
    if (row.get("status") in _TRULY_TERMINAL_STATUSES
            or wait.get("state") != "waiting" or wait.get("wait_id") != handoff.get("wait_id")):
        return False
    if has_active_intent(root, task_id, strict=True):
        return False
    deadline = parse_deadline_ts(task.get("deadline_at") or (task.get("task_contract") or {}).get("deadline_at"))
    if deadline is not None and deadline <= utc_now() and not expiring:
        return False
    started = float(handoff.get("started_at") or wait.get("started_at") or 0)
    ceiling = resolve_task_execution_timeout_sec(task)  # None = no execution bound to have outlived
    # ONE shared clock (``model_wait.execution_elapsed_seconds``): wall time minus
    # the quota union minus the budget-paused carrier. A task that was paused and
    # then parked in an owner wait must not have that paused time charged to its
    # finite lifetime by this reader alone (#1196, F5).
    paused = wait.get("budget_paused_sec")  # a durable zero wins over the legacy handoff clock
    executed = execution_elapsed_seconds(
        {"task": task, "started_at": started,
         "model_wait_quota_clock": wait.get("model_wait_quota_clock") or {},
         "budget_paused_sec": (handoff.get("budget_paused_sec") or 0.0) if paused is None else paused}, time.time())
    if started and ceiling is not None and executed >= ceiling:
        return False
    # Independent controls apply even when restart/replay evidence is unreadable.
    look = boot_look if boot_look is not None else RestartLook(root)
    try:
        source = native_wait_source(look, handoff, task_id, naming=naming, reselect=reselect)
        if not source or protect_delegates and source.get("door") == "owner_restart":
            return False
    except (OSError, ValueError):
        if strict or naming:
            raise
        return False
    if (reselect or handoff.get("resume_only_from")) and (not same_native_wait(handoff, wait)
            or wait.get("task_attempt") != task.get("_attempt", 1)):
        return False  # a retained choice cannot name another source or episode
    read_actor_source_bytes(root, task_id, wait["source_ref"])
    return True


def worker_owner_wait(wid: int, in_q: Any, out_q: Any, ctx: Any,
                      checkpoint: dict) -> str:
    """Keep this stack until the pool grants capacity. Mail and the wait's own
    bound request Resume only after park; hard controls also end a pre-ACK wait.
    A request grants nothing: current cancellation and writer gates still bind.
    """
    import os

    from ouroboros.deadline_utils import parse_deadline_ts, utc_now
    from ouroboros.budget_pause import _hold_control_reason

    identity = {"type": "owner_wait", "worker_id": wid, "pid": os.getpid(),
                "task_id": ctx.task_id, "task_attempt": int(ctx.task_attempt or 1),
                "wait_id": checkpoint["wait_id"]}
    # Drain the deferred prefix before the park; ambiguous child choices do not replay.
    from ouroboros.tools.control_events import drain_pending_events
    drain_pending_events(ctx, lambda event: out_q.put({**event, "worker_id": wid}))
    out_q.put({**identity, "phase": "park", "checkpoint": checkpoint})
    peek = OwnerMailboxPeek()
    # The bound's absolute instant; None = an unbounded wait.
    deadline = parse_deadline_ts((checkpoint or {}).get("wait_deadline_at"))
    parked = resume_requested = False
    outcome = "unknown"
    from ouroboros import custody_owed

    while True:
        try:
            command = in_q.get(timeout=1.0)
        except queue.Empty:
            command = None
        if isinstance(command, dict) and command.get("type") == "owner_wait":
            if all(command.get(key) == identity[key] for key in ("task_id", "task_attempt", "wait_id")):
                phase = command.get("phase")
                if phase == "parked":
                    parked = True
                elif phase == "resume_granted":
                    peer_qid = str(((checkpoint or {}).get("peer_question") or {}).get("question_id") or "")
                    if checkpoint.get("reason") != REASON_OWNER_PAUSE_WARM:  # the Pause's own wake cause stands
                        outcome = _fresh_wake(ctx, str(checkpoint.get("quiz_id") or ""), outcome, peer_question_id=peer_qid)
                    root = pathlib.Path(ctx.budget_drive_root or ctx.drive_root)
                    wait = (load_task_result(root, ctx.task_id, strict=True) or {}).get("owner_wait") or {}
                    if wait.get("wait_id") == checkpoint["wait_id"] and wait.get("state") == "resumed":
                        set_owner_wait(root, ctx.task_id, {**wait, "resume_reason": outcome}, wait["wait_id"])
                    return outcome
                elif phase == "refused":
                    raise RuntimeError(str(command.get("reason") or "owner wait refused"))
        if custody_owed.pending():  # this park's own poll services what the worker owes (its wake lands here too)
            custody_owed.drain()
        if not parked and (reason := _hold_control_reason(ctx)):
            from ouroboros.model_wait import ModelWaitInterrupted

            raise ModelWaitInterrupted(reason)
        if parked and not resume_requested:
            woke = _sleep_wake(ctx, checkpoint)
            if woke is not None:
                if woke:  # a sleep's own selected source (or the owner) is ready
                    outcome = woke
                    out_q.put({**identity, "phase": "resume", "resume_reason": outcome})
                    resume_requested = True
            elif checkpoint.get("reason") == REASON_OWNER_PAUSE_WARM:
                woke = _owner_pause_wake(ctx, checkpoint)
                if woke:  # the fence opened, or a stop control arrived
                    outcome = woke
                    out_q.put({**identity, "phase": "resume", "resume_reason": outcome})
                    resume_requested = True
            elif peek.pending(
                    pathlib.Path(ctx.drive_root), ctx.task_id,
                    set(getattr(ctx, "_loop_mailbox_seen_ids", set())), ctx.task_attempt or 1):
                peer_qid = str(((checkpoint or {}).get("peer_question") or {}).get("question_id") or "")
                outcome = classify_wake(_wait_entries(ctx), str(checkpoint.get("quiz_id") or ""), peer_question_id=peer_qid)
                out_q.put({**identity, "phase": "resume", "resume_reason": outcome})
                resume_requested = True
            elif deadline is not None and utc_now() >= deadline:
                outcome = "timeout"
                out_q.put({**identity, "phase": "resume", "resume_reason": outcome})
                resume_requested = True


_CLOSURE_READS: dict = {}  # (task_id, quiz_id) -> (task record signature, closed)


def _question_closed(ctx: Any, checkpoint: dict) -> bool:
    """Only this addressed canonical question can release its paired wait.

    Closure requests the ordinary capacity grant. It grants no owner authority
    and does not mutate the waiting projection before the supervisor's grant.
    A Pause or sleep park carries no quiz id. The parked poll re-reads the
    record only when its store signature (``write_seq``, ``updated_at``) changed.
    """
    quiz_id = str((checkpoint or {}).get("quiz_id") or "")
    if not quiz_id or quiz_id.startswith("peer-question:") or checkpoint.get("review_binding") or checkpoint.get("sleep"):
        return False
    from ouroboros.owner_quiz import quiz_states
    from ouroboros.store import StoreError
    from ouroboros.task_store import signature

    root = pathlib.Path(ctx.budget_drive_root or ctx.drive_root)
    key = (str(ctx.task_id), quiz_id)
    try:
        stamp = signature(root, ctx.task_id)
    except StoreError:
        stamp = None
    cached = _CLOSURE_READS.get(key)
    if stamp is not None and cached is not None and cached[0] == stamp:
        return cached[1]
    closed = (quiz_states(root, ctx.task_id).get(quiz_id) or {}).get("state") == "closed"
    if len(_CLOSURE_READS) >= 256:
        _CLOSURE_READS.clear()
    if stamp is not None:
        _CLOSURE_READS[key] = (stamp, closed)
    return closed


def _sleep_wake(ctx: Any, checkpoint: dict) -> str | None:
    """``None`` for an owner/review wait (any mail wakes it; ``review_settled`` once a left
    review's wave settled) unless its own question was explicitly closed; for a model sleep, the
    reason its selected sources give NOW (``""`` = keep sleeping), read from the
    canonical records on every poll — the recheck after the park that closes the
    race with an event landing between the tool's check and the park."""
    chosen = (checkpoint or {}).get("sleep")
    if not isinstance(chosen, dict):
        # A left review's park also ends at its wave's settlement, notice written or not.
        left = getattr(ctx, "_left_review_wait", None)
        binding = (checkpoint or {}).get("review_binding")
        if binding and isinstance(left, dict) and left.get("binding") == binding:
            from ouroboros.review_waiting import wake_reason
            reason = wake_reason(ctx, left)
            if reason:
                return "helper_result" if reason.startswith(("task:", "run:")) else reason
            return str(left.get("wake_reason") or "review_settled") if left.get("done") else ""
        return "question_closed" if _question_closed(ctx, checkpoint) else None
    from ouroboros.model_sleep import wake_reason
    from ouroboros.store import acquisition_budget

    wait_id = checkpoint.get("wait_id") or id(chosen)
    try:
        with acquisition_budget(0):  # store contention is retried by the next poll, never waited on
            reason = wake_reason(ctx, chosen)
        ctx._sleep_read_failures = None
        return reason
    except Exception:
        previous = getattr(ctx, "_sleep_read_failures", None)
        count = previous[1] + 1 if previous and previous[0] == wait_id else 1
        ctx._sleep_read_failures = (wait_id, count)
        log.warning("Sleep readiness unreadable for %s; still sleeping (consecutive failures: %d)",
                    ctx.task_id, count, exc_info=count == 1)
        return ""


def _owner_pause_wake(ctx: Any, checkpoint: dict) -> str:
    """What ends a WARM owner-Pause park, read on every poll: the root fence's
    release (or this member's explicit selection) for ``control:owner_resume``,
    or the task's own ending controls (Stop/cancel, Panic, deadline, lifetime),
    exactly the ones that end a cold pause's hold. The owner's words, a Wrap up
    and task mail wait for Resume, as every paused member's do. An unreadable
    fence keeps the park: unknown authority never wakes a paused task."""
    from ouroboros.budget_pause import _hold_control_reason
    from ouroboros.owner_pause import member_fence

    try:
        fence = member_fence(ctx)
    except Exception:
        fence = {"state": "unknown"}
    if not fence:
        return "control:owner_resume"
    control = _hold_control_reason(ctx)
    return f"control:{control}" if control else ""


def park_owner_pause_warm(limit_ctx: Any, ctx: Any, *, fence: dict, detached: list,
                         delivery_candidate: bool = False) -> str:
    """Park the SAME author stack warm under the owner's Pause (full variant, 2026-10-08).

    The member whose launched reviewers the Pause lets finish keeps its worker:
    the exact continuation is stored through the one serializer, the pool
    lends the worker's capacity (``worker_owner_wait``) or the direct actor
    holds its stack (``direct_owner_wait``), and the fence's release returns
    the same stack with a notice naming the reviews that kept running. Nothing
    is cancelled, bought or re-dispatched here. Returns the wake cause.
    """
    callback = getattr(ctx, "owner_wait_callback", None)
    review = getattr(ctx, "review_wait_callback", None)
    if not callable(callback) and callable(review):
        # A moved Presence author parks through its qualified review wait (#2566): its own effects settle, then it
        # lends the conversation and waits in its carrier's pooled wait; the generic capability stays closed.
        callback = lambda wait_ctx, checkpoint: review(wait_ctx, checkpoint, limit_ctx.messages)  # noqa: E731
    if not callable(callback):
        raise RuntimeError("owner pause warm park has no worker continuation owner")
    messages, trace = limit_ctx.messages, limit_ctx.llm_trace if isinstance(limit_ctx.llm_trace, dict) else {}
    usage_for_state = {key: value for key, value in limit_ctx.accumulated_usage.items()
                       if key not in ("execution_status", "reason_code", "_best_effort_extracted",
                                      "budget_pause_hold", "_llm_round_started")}
    from ouroboros.external_runs import STOP_POLICY_TASK_OWNED, episode_fields, observe_task_runs

    try:  # the member's OWN runs stop exactly as at a cold Pause; its reviewers' runs are spared
        from ouroboros import delegate_custody as custody

        external = observe_task_runs(custody.custody_root(ctx), str(ctx.task_id),
                                     reason="owner_pause_warm_park", stop_policy=STOP_POLICY_TASK_OWNED)
    except Exception as exc:
        external = {"runs": [], "custody_read": "failed", "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
    pause = {"fence_id": str(fence.get("fence_id") or ""), "generation": int(fence.get("generation") or 0),
             "root_task_id": str(fence.get("root_task_id") or ""), "detached_reviews": list(detached),
             "resume_point": pause_resume_point(limit_ctx, ctx, delivery_candidate=delivery_candidate),
             "external_runs": external, **episode_fields({}, external, starts=True), "parked_at": utc_now_iso()}
    from ouroboros import model_sleep

    # Reuse the live paused interval and fold it into the same cumulative carrier
    # once, including capacity reacquisition. Reviewer owners keep their own clocks.
    model_sleep.begin(ctx)
    try:
        from ouroboros.loop_output_exhaustion import pause_round
        checkpoint = checkpoint_owner_wait(ctx, messages, trace, usage_for_state, pause_round(limit_ctx),
                                           list(limit_ctx.tool_schemas or []),
                                           set(limit_ctx.owner_msg_seen or ()), pause=pause)
        checkpoint["sleep_started_at"] = ctx._model_sleep_started
        outcome = str(callback(ctx, checkpoint) or "")
    finally:
        model_sleep.end(ctx)
    if outcome == "control:owner_resume":
        messages.append(owner_pause_resume_notice(ctx, checkpoint, outcome))
    model_sleep.announce_resumed(ctx, outcome)
    return outcome


def consume_warm_resume(ctx: Any, messages: list | None = None) -> bool:
    """Spend this member's explicit Resume where its stack actually continues; an allowance it lifts is said in ``messages``.

    Under the root's launch lock: an open fence carrying the root's warm
    ``resume_grant`` gets ``consumed_at`` (once — a second reader finds it
    spent); an owner-selected member of a closed fence spends its selection.
    Any other open fence (a cold root's own consumption released it) needs
    nothing. A fence closed again by a newer Pause returns False: the stack
    parks again. A write failure raises; the caller holds and retries.

    A member that continues reads the stop it inherited from its root again,
    as its cold restore would (``task_pacing.restore_cost_ceiling``: one read
    of the root's row): the owner's own Resume of a moved Presence root moved
    its whole tree off the producer allowance (#2566), whichever path woke
    this member; its own explicit limit stays as it was.
    """
    from ouroboros.owner_pause import _member_coordinates, fence_closed, launch_lock, read_fence, set_fence_state
    from ouroboros.task_pacing import CostCeiling, restore_cost_ceiling

    root_drive, root_task_id, task_id = _member_coordinates(ctx)
    with launch_lock(root_drive, root_task_id):
        fence = read_fence(root_drive, root_task_id)
        stamp = {"consumed_at": utc_now_iso(), "consumed_by": task_id,
                 "task_attempt": int(getattr(ctx, "task_attempt", 1) or 1)}
        if fence_closed(fence) or ((fence.get("resume_grant") or {}).get("tree_only") and task_id != root_task_id):
            selected = dict(fence.get("selected_members") or {})
            mine = selected.get(task_id)
            if not isinstance(mine, dict):
                return False
            if not mine.get("consumed_at"):
                selected[task_id] = {**mine, **stamp}
                set_fence_state(root_drive, root_task_id, fence_id=str(fence.get("fence_id") or ""),
                                state=str(fence.get("state") or ""), expected_state=str(fence.get("state") or ""),
                                selected_members=selected)
        else:
            grant = fence.get("resume_grant") if isinstance(fence.get("resume_grant"), dict) else {}
            if (grant.get("warm") and task_id == root_task_id and not grant.get("consumed_at")
                    and not grant.get("revoked_at")):
                set_fence_state(root_drive, root_task_id, fence_id=str(fence.get("fence_id") or ""),
                                state=str(fence.get("state") or ""), expected_state=str(fence.get("state") or ""),
                                resume_grant={**grant, **stamp})
                if grant.get("producer_allowance_lifted"):  # the owner's own Resume of a moved Presence turn (#2566)
                    from ouroboros.presence_carrier import allowance_lift_line, lift_live_allowance
                    known = allowance_lift_line(ctx)
                    lift_live_allowance(ctx, grant["producer_allowance_lifted"])
                    if messages is not None and not known and (line := allowance_lift_line(ctx)):
                        messages.append({"role": "user", "content": "[SYSTEM NOTICE]" + line})
    held = getattr(ctx, "_cost_ceiling", None)
    if task_id != root_task_id and isinstance(held, CostCeiling):
        ctx._cost_ceiling = restore_cost_ceiling(ctx, asdict(held))
    return True


def owner_pause_resume_notice(ctx: Any, checkpoint: dict, outcome: str, *, cold: bool = False) -> dict:
    """The host frame a warm-parked member reads when the owner's Pause ends.

    States only what this process knows about each review it detached from:
    still ``running``, ``closed`` here (its workers settled and published), or
    ``unknown``. Re-calling the same review with an unchanged subject rejoins
    or replays that attempt in this process; nothing is sent again by itself.
    """
    from ouroboros.review_pause import review_operation_state

    pause = checkpoint.get("owner_pause") if isinstance(checkpoint.get("owner_pause"), dict) else {}
    if cold:
        return {"role": "user", "content": (
            "[SYSTEM NOTICE]\nThe application stopped while this Pause was warm. "
            "Detached review operations recorded at the pause: "
            + json.dumps(pause.get("detached_reviews") or [], ensure_ascii=False)
            + ". Their former process-local state is not current liveness or a verdict: what came back stands in the "
            "original review records, and an unknown paid outcome is not permission to dispatch it again.")}
    lines = []
    for item in pause.get("detached_reviews") or []:
        if not isinstance(item, dict):
            continue
        state = review_operation_state(str(item.get("owner_id") or ""))
        lines.append(f"- {item.get('surface') or 'review'} operation {item.get('owner_id')}: {state}")
    reviews = ("Reviewers launched before the Pause kept running:\n" + "\n".join(lines) + "\nYour review tool returned a pending "
               "result for them. Calling the same review again with an unchanged subject rejoins or replays that attempt in "
               "this process without a new dispatch; a changed subject is a new review. Nothing was committed, applied or "
               "published after the Pause, and a reviewer whose state is unknown was not resent. " if lines else "")
    from ouroboros.external_runs import paused_runs_notice
    from ouroboros.pause_notices import COUNTERS_STAND, EFFECTS_STAND, FILES_MAY_DIFFER

    runs = paused_runs_notice(ctx, _parked_owner_pause(ctx, checkpoint, pause))
    abandoned = list(getattr(ctx, "_abandoned_model_attempts", None) or [])
    ctx._abandoned_model_attempts = []
    late = (f"The Pause interrupted {len(abandoned)} model request(s) already sent ({', '.join(abandoned)}): "
            "the provider may still have finished and charged them; any late answer was recorded but NOT used "
            "and its tools were not run. " if abandoned else "")
    return {"role": "user", "content": (
        f"[SYSTEM NOTICE]\nThis task was paused and has now been resumed. {reviews}What became of the delegated runs "
        f"this Pause stopped or observed (current custody; engine facts are evidence, never a grant):\n{runs}\n"
        f"{late}Nothing you asked for after the Pause ran. {COUNTERS_STAND} {EFFECTS_STAND} {FILES_MAY_DIFFER}")}


def _parked_owner_pause(ctx: Any, checkpoint: dict, pause: dict) -> dict:
    """This park's ``owner_pause`` with the participants its settle tick recorded since (same wait
    only); a park without a whole list stays partial (``external_runs.episode_fields``)."""
    from ouroboros.external_runs import PARTIAL_KEY, episode_fields

    try:
        wait = (load_task_result(pathlib.Path(ctx.budget_drive_root or ctx.drive_root), ctx.task_id, strict=True)
                or {}).get("owner_wait") or {}
    except Exception:
        return pause  # the park's own list stands; the notice still reads current custody
    later = (wait.get("owner_pause") or {}) if wait.get("wait_id") == checkpoint.get("wait_id") else {}
    merged = {**pause, **episode_fields(pause, {"runs": later.get("episode_runs")})}
    return {**merged, PARTIAL_KEY: True} if later.get(PARTIAL_KEY) is True else merged


def _admit_direct_continuation_wake(task_id: str, wait: dict, root: pathlib.Path) -> bool:
    """Clear park mark under the repo-writer gate lock; re-park if admission is closed."""
    from supervisor import workers
    from supervisor.active_activity import get_direct_activity_registry

    registry = get_direct_activity_registry()
    with workers._repo_writer_gate_lock:
        registry.clear_parked(task_id)
        if workers.repo_writer_admission_closed():
            registry.mark_parked(task_id, wait, drive_root=root)
            return False
        return True


def direct_owner_wait(ctx: Any, checkpoint: dict) -> str:
    """Retain a registered chat actor's stack; it holds no pooled capacity.

    The existing mailbox still owns input and its loop still owns delivery.
    TaskModelWait supplies the same Stop/deadline clocks as native model calls;
    this owner wait does not enter a quota pause or grant cold restart authority.
    An optional bound releases the loop only AFTER those controls are consulted,
    so Stop, the task deadline and the absolute ceiling keep precedence.
    """
    from ouroboros.deadline_utils import parse_deadline_ts, utc_now
    from supervisor.active_activity import get_direct_activity_registry

    control = ctx.model_wait_context
    root = pathlib.Path(ctx.budget_drive_root or ctx.drive_root)
    if getattr(ctx, "event_queue", None) is None:  # Presence can keep events for its final flush
        from ouroboros.presence_owner_contact import flush_owner_events
        flush_owner_events(root, ctx.pending_events)
    else:
        from ouroboros.tools.control_events import drain_pending_events
        drain_pending_events(ctx, lambda event: ctx.event_queue.put(dict(event)))
    wait = set_owner_wait(root, ctx.task_id, {**checkpoint, "state": "waiting", "is_direct_chat": True})
    get_direct_activity_registry().mark_parked(ctx.task_id, wait, drive_root=root)
    peek = OwnerMailboxPeek(waking_only=True)  # an inline author still hears place arrivals here
    deadline = parse_deadline_ts((checkpoint or {}).get("wait_deadline_at"))  # None = unbounded
    outcome = "unknown"
    warm_pause = checkpoint.get("reason") == REASON_OWNER_PAUSE_WARM
    control_reason = ""
    try:
        while True:
            control_reason = str(control.control_reason() or "")
            if control_reason:
                if control_reason not in {"finalize_requested", "finalize_now"}:
                    break
                if _admit_direct_continuation_wake(ctx.task_id, wait, root):
                    break
                time.sleep(0.05)
                continue
            woke = _sleep_wake(ctx, checkpoint)
            if woke:
                if _admit_direct_continuation_wake(ctx.task_id, wait, root):
                    outcome = woke
                    break
                time.sleep(0.05)
                continue
            if warm_pause:
                woke = _owner_pause_wake(ctx, checkpoint)
                if woke:
                    if (woke.startswith("control:")
                            and woke not in {"control:owner_resume", "control:owner_pause",
                                             "control:finalize_requested", "control:finalize_now"}):
                        outcome = woke
                        break
                    if _admit_direct_continuation_wake(ctx.task_id, wait, root):
                        outcome = woke
                        break
                    time.sleep(0.05)
                    continue
            elif woke is None and peek.pending(
                    pathlib.Path(ctx.drive_root), ctx.task_id,
                    set(getattr(ctx, "_loop_mailbox_seen_ids", set())), ctx.task_attempt or 1):
                if _admit_direct_continuation_wake(ctx.task_id, wait, root):
                    break
                time.sleep(0.05)
                continue
            if deadline is not None and utc_now() >= deadline:
                if _admit_direct_continuation_wake(ctx.task_id, wait, root):
                    outcome = "timeout"
                    break
                time.sleep(0.05)
                continue
            time.sleep(1.0)
    finally:
        get_direct_activity_registry().clear_parked(ctx.task_id)
    if not control_reason:
        # Every continuation exit above was already admitted (or is terminal); a late
        # control only joins it. Re-checking admission here could re-park a stack that
        # is already resuming and hide it from the update drain (#2191).
        control_reason = str(control.control_reason() or "")
    peer_qid = str(((checkpoint or {}).get("peer_question") or {}).get("question_id") or "")
    outcome = (f"control:{control_reason}" if control_reason else outcome if warm_pause else
               _fresh_wake(ctx, str(checkpoint.get("quiz_id") or ""), outcome, peer_question_id=peer_qid))
    # The current same wait, in one write: a settle tick's facts recorded meanwhile stay (#1562).
    set_owner_wait(root, ctx.task_id, lambda current: {**current, "state": "resumed", "resume_reason": outcome},
                   wait["wait_id"])
    if not outcome.startswith("control:"):
        announce_wait_ended(root, ctx.task_id, str(checkpoint.get("quiz_id") or ""),
                            int(getattr(ctx, "current_chat_id", 0) or 0))
    return outcome


def announce_wait_ended(root: Any, task_id: str, quiz_id: str, chat_id: int) -> None:
    """A bound closed and the turn resumed: the card's projection and the live card both
    stop saying "waiting" while the question stays answerable. The direct lane calls it
    here; the pool's supervisor grant calls the same two seams (best effort, never raises).
    A peer question has no card, so it has nothing to say here."""
    if not quiz_id or quiz_id.startswith("peer-question:"):
        return
    try:
        from ouroboros.owner_quiz import mark_wait_ended, quiz_states
        from ouroboros.presence_owner_contact import private_main_contact

        changed = mark_wait_ended(root, task_id, quiz_id)
        block = quiz_states(root, task_id).get(quiz_id) or {}
        chat_id = int(block.get("publication_chat_id", 1 if private_main_contact(block, task_id) else chat_id))
    except Exception:
        log.debug("owner-wait end not recorded on quiz %s", quiz_id, exc_info=True)
        return
    if not changed:  # an answered card must never be broadcast as open
        return
    try:
        from supervisor.message_bus import get_bridge

        get_bridge().send_quiz_state(quiz_id, task_id, "open", chat_id=chat_id, wait_for_answer=False)
    except Exception:
        log.debug("owner-wait end not broadcast for quiz %s", quiz_id, exc_info=True)


def owner_wait_ended_notice(checkpoint: dict, block: dict | None, reason: str = "timeout",
                            *, woke_by: str = "") -> dict:
    """Host frame for a wait that ended without THIS question being answered.

    ``reason`` is ``timeout`` (the bound closed) or ``not_answered`` (something
    else woke the task — task mail, an owner hurry request, another model for
    this work, unconfirmed input — and ``woke_by`` names it). A host notice,
    never owner-marked content: the model must not read it as something the
    owner said. Facts only; what to do next is the mind's. ``block`` is the
    question's record: its card stays open and the assumption recorded with it
    is quoted; ``None``, a record that could not be read, claims neither.
    Without an assumption silence is explicitly NOT consent.
    """
    if reason not in {"timeout", "not_answered"}:
        raise ValueError(f"unknown owner wait end reason: {reason!r}")
    minutes = int((checkpoint or {}).get("wait_max_minutes") or 0)
    window = f"within {minutes} minutes" if minutes > 0 else "within the requested window"
    ended = f"No owner answer arrived {window}." if reason == "timeout" else (
        f"The wait on question {(checkpoint or {}).get('quiz_id')} ended after {woke_by or 'unconfirmed input'}, "
        "not a confirmed owner answer.")
    stated = str((block or {}).get("assumption") or "").strip()
    stands = ("The question's record could not be read, so whether it is still open, and whether you stated an assumption "
              "with it, is unknown; no answer is not consent." if block is None else
              "The question stays open: a later answer reaches you as an ordinary owner message." + (
                  "" if reason != "timeout" else f" The assumption you stated with it: «{stated}»." if stated else
                  " No assumption was recorded; no answer is not consent."))
    return {"role": "user", "content": f"[SYSTEM NOTICE]\n{ended} {stands}"}


def _wake_description(outcome: str, entries: list[dict]) -> str:
    """What woke the task, for the notice: a hurry is named as what it is."""
    if outcome == "hurry":
        return "an owner hurry request (a request to finish sooner, not an answer)"
    if outcome == "model":
        return "a decision about this work's model"
    sources = sorted({str(row.get("source_task_id") or row.get("kind") or "mail") for row in entries})
    return f"task mail from {', '.join(sources)}" if sources else "unconfirmed input"


def _rendered_owner_authority(entries: list[dict]) -> bool:
    """Whether something drained reaches the transcript AS owner authority (the
    owner's words, a quiz answer, a principal task's message) and so explains
    the wake by itself. A hurry is owner authority too, but it is applied
    structurally and never rendered — the notice must name it."""
    from ouroboros.loop_messages import owner_authority_kinds
    from ouroboros.owner_mailbox import KIND_FINALIZE_NOW, KIND_HURRY, KIND_OWNER_MODEL

    return any(kind not in {KIND_FINALIZE_NOW, KIND_HURRY, KIND_OWNER_MODEL} for kind in owner_authority_kinds(entries))


def append_wake_notice(ctx: Any, checkpoint: dict, outcome: Any, messages: list) -> None:
    """Explain a non-answer wake to the model, warm and cold alike.

    Only a wake that answered nothing gets a notice: this card's answer or the
    owner's words reach the transcript through the ordinary drain, and a
    control reason is acted on by the loop. An answer may have landed after
    the wake but before this round — never claim silence then. A review park
    is not an owner question and gets no notice.
    """
    outcome = str(outcome or "")
    if checkpoint.get("reason") == REASON_OWNER_PAUSE_WARM:
        return  # ``park_owner_pause_warm`` writes the Resume notice itself
    if checkpoint.get("review_binding") and (outcome in {"helper_result", "review_result", "timeout"} or outcome.startswith("run_question:")):
        from ouroboros.review_waiting import append_helper_notice
        append_helper_notice(ctx, messages)
    from ouroboros.peer_letters import peer_question_id, peer_wait_notice

    if checkpoint.get("reason") == "peer" or peer_question_id(checkpoint):
        root = pathlib.Path(ctx.budget_drive_root or ctx.drive_root)
        entries = _wait_entries(ctx) if outcome not in {"answer", "timeout", ""} and not outcome.startswith("control:") else []
        woke = "the wait window closing" if outcome == "timeout" else _wake_description(outcome, entries)
        if outcome and (notice := peer_wait_notice(root, ctx.task_id, checkpoint, outcome, woke)):
            messages.append(notice)
        return
    if checkpoint.get("review_binding") or not (
            outcome in {"timeout", "hurry", "model", "unknown", "question_closed"} or outcome.startswith("mail")):
        return
    from ouroboros.owner_quiz import quiz_states

    root = pathlib.Path(ctx.budget_drive_root or ctx.drive_root)
    try:
        record = quiz_states(root, ctx.task_id, strict=True).get(str(checkpoint.get("quiz_id") or "")) or {}
    except Exception:
        log.warning("Question record of %s unreadable at its wait's end", ctx.task_id, exc_info=True)
        record = None
    block = record or {}
    if block.get("state") == "answered":
        return
    if block.get("state") == "closed":
        if block.get("closed_actor") == "owner" and any(
                row.get("kind") == "quiz_closed" for row in _wait_entries(ctx)):
            return  # The typed closure frame reaches the ordinary mailbox drain.
        actor = "the owner" if block.get("closed_actor") == "owner" else f"task {block.get('closed_by_task_id')}"
        messages.append({"role": "user", "content": (
            f"[SYSTEM NOTICE]\nQuestion {checkpoint.get('quiz_id')} was explicitly closed "
            f"by {actor}: {block.get('closed_reason')}. "
            "Its paired wait has ended without an owner answer. Closure is not owner approval.")})
        return
    if outcome == "timeout":
        messages.append(owner_wait_ended_notice(checkpoint, record, "timeout"))
        return
    entries = _wait_entries(ctx)
    if _rendered_owner_authority(entries):
        return  # the owner's or a principal's words explain the wake themselves
    messages.append(owner_wait_ended_notice(checkpoint, record, "not_answered",
                                            woke_by=_wake_description(outcome, entries)))


def wait_after_tools(ctx: Any, messages: list, trace: dict, usage: dict,
                     round_idx: int, tool_schemas: list, seen: set,
                     *, review_binding: str = "") -> None:
    """Yield only after complete tool results; no model polling or terminal path."""
    if not getattr(ctx, "_owner_wait_requested", "") and not review_binding:
        return
    from ouroboros.model_detach import preserve_owner_question
    preserve_owner_question(ctx, messages)
    sleep = getattr(ctx, "_model_sleep", None)
    if isinstance(sleep, dict) and sleep.get("mode") == "cold" and not review_binding:
        # A cold sleep ends this process at the next round boundary
        # (``budget_pause.enter_cold_sleep``), not in a warm park here.
        ctx._owner_wait_requested, ctx._owner_wait_deadline_at, ctx._peer_question_wait = "", "", None
        return
    callback = getattr(ctx, "owner_wait_callback", None)
    # Presence validates its own review/private question at this narrow seam;
    # the callback grants no sleep, detach, owner Pause or budget-pause capability.
    review_callback = getattr(ctx, "review_wait_callback", None)
    if not callable(callback) and not callable(review_callback):
        raise RuntimeError("required owner wait has no worker continuation owner")
    from ouroboros import model_sleep

    if not review_binding and model_sleep.withdraw_for_new_holds(ctx, messages) and not ctx._owner_wait_requested:
        return  # a stop begun since arming reaches the mind before the park; the same request then sleeps
    checkpoint = checkpoint_owner_wait(ctx, messages, trace, usage, round_idx, tool_schemas, seen,
                                       review_binding=review_binding)
    from ouroboros.working_checkpoint import flush_content_acks

    flush_content_acks(ctx)  # its stored source holds what they acknowledge, as a cold park's does
    if not callable(callback):
        outcome = review_callback(ctx, checkpoint, messages)
        append_wake_notice(ctx, checkpoint, outcome, messages)
    elif sleep := checkpoint.get("sleep"):
        model_sleep.begin(ctx)
        checkpoint["sleep_started_at"] = ctx._model_sleep_started
        try:
            outcome = callback(ctx, checkpoint)
        finally:
            slept = model_sleep.end(ctx)  # through capacity reacquisition: the task runs again now
        messages.append(model_sleep.wake_notice(sleep, str(outcome or ""), slept, ctx=ctx))
        model_sleep.append_question_notice(ctx, str(outcome or ""), messages)
        ctx._model_sleep = None
    else:
        outcome = callback(ctx, checkpoint)
        append_wake_notice(ctx, checkpoint, outcome, messages)
    ctx._owner_wait_requested, ctx._owner_wait_deadline_at, ctx._owner_wait_max_minutes = "", "", 0
    ctx._peer_question_wait = None
    if callable(callback):
        model_sleep.announce_resumed(ctx, outcome)  # the same attempt prepares again, with no new start


def park_for_left_review(tools: Any, limit_ctx: Any, content: Any, emit_progress: Any,
                         origin: str = "prose") -> bool:
    """Plain prose with no completion choice while a commit/change review the author left
    for an addressed message is still its intention: the prose stays in the transcript as
    narration and the same wait resumes on the review park, with no model call until the
    settlement (``_sleep_wake``) or another addressed event. A notice written but not yet read
    gets one round, and one that could not be written is said inline; a wait restored from
    another process holds no live custody here, so the author gets one round with that fact
    instead of a park nothing would end. A new commit or review_change act, an explicit
    completion, a new turn or a read notice ends it. Each case that holds the prose records
    its ``left_review_wait`` hold itself (``origin`` from the caller); a park before it waits."""
    from ouroboros.review_pause import PROCESS_TOKEN

    def held(case: str) -> bool:
        from ouroboros.loop_delivery import observe_completion_hold

        observe_completion_hold(tools, limit_ctx, origin, "left_review_wait", case)
        return True

    ctx = tools._ctx
    wait = getattr(ctx, "_left_review_wait", None)
    if not isinstance(wait, dict):
        return False
    restored = wait.get("owner") != PROCESS_TOKEN
    if str(wait.get("msg_id") or "") in limit_ctx.owner_msg_seen:
        ctx._review_wait_selection = dict(wait)
        ctx._left_review_wait = None
        return False  # its notice was read: that wave is over
    from ouroboros.loop_messages import _emit_round_progress

    if str(content or "").strip():
        limit_ctx.messages.append({"role": "assistant", "content": str(content)})
        _emit_round_progress(content, {"content": content}, emit_progress, limit_ctx.llm_trace)
    if restored:
        from ouroboros.review_pause import left_review_custody_note

        ctx._left_review_wait = None
        limit_ctx.messages.append({"role": "user", "content": left_review_custody_note(wait)})
        return held("custody_restored")
    parked = not wait.get("done")
    if parked:
        from ouroboros.review_waiting import wake_reason
        if reason := wake_reason(ctx, wait):
            append_wake_notice(ctx, {"review_binding": wait.get("binding")},
                               "helper_result" if reason.startswith(("task:", "run:")) else reason, limit_ctx.messages)
            return held("wake_notice")
        held("parked")  # before the wait: the hold is readable while it lasts and after a wait that ended it
        wait_after_tools(ctx, limit_ctx.messages, limit_ctx.llm_trace, limit_ctx.accumulated_usage,
                         limit_ctx.round_idx, limit_ctx.tool_schemas, limit_ctx.owner_msg_seen,
                         review_binding=str(wait.get("binding") or ""))
    if wait.get("done") and not wait.get("noticed"):  # settled, but its notice could not be written
        ctx._left_review_wait = None
        if wait.get("notice"):
            limit_ctx.messages.append({"role": "user", "content": str(wait["notice"])})
    return True if parked else held("settled")


def restore_continuation_state(tools: Any, state: dict, messages: list, trace: dict,
                               usage: dict, seen: set, *, context_source_task_id: str | None = None) -> None:
    """Restore saved cognition onto the live loop objects for every continuation.
    Only frozen working recovery can bind another exposure source task, granting no other authority.
    Python handles (browser, executors, services) are not restored and stay invalidated."""
    from ouroboros.continuation_tools import restore_schema_choices
    from ouroboros.loop_delivery import FRESH_ANSWER_CONTROLS, DeliveryCandidate, owed_repair
    from ouroboros.primary_route_observation import ROUND_REFUSALS_KEY  # a round's refusal record: this process's only
    from ouroboros.context_view_facts import FRESH_FACTS_KEY  # so is a facts row's freshness: a cold return keeps the row
    from ouroboros.model_wait import adopt_handoff_clock, budget_paused_seconds
    from ouroboros.settings_integrity import restore_cognition
    from ouroboros.context_source_view import restore_context_exposure
    from ouroboros.delegate_resume import without_answer_projection

    ctx, state = tools._ctx, without_answer_projection(state)  # an older snapshot's stamped projection retires too
    restore_cognition(state.get("cognition"))
    # Missing old observations are unknown, not this new process's startup seed.
    # None is the known fresh state; an empty mark has no historical anchor.
    for key in ("_nanny_metered_progress", "_nanny_delegate_baseline"):
        setattr(ctx, key, (state.get("nanny_activity") or {}).get(key, {}))
    for key, value in (state.get("context_observations") or {}).items():
        if key in _CONTEXT_OBSERVATION_KEYS:
            setattr(ctx, key, value)
    messages[:] = state["messages"]
    restore_context_exposure(ctx, messages, source_task_id=context_source_task_id)
    restore_schema_choices(ctx, state)
    trace.update(state["trace"])
    usage.update({key: value for key, value in state["usage"].items()
                  if key not in (ROUND_REFUSALS_KEY, FRESH_FACTS_KEY, "_media_projection")})
    restore_transport_round(usage)  # suppress the obsolete retry flag for rollback readers
    seen.update(state["seen"])
    ctx._loop_mailbox_seen_ids = seen
    ctx._sleep_interaction_seen = dict(state.get("sleep_interaction_seen") or {})
    # A legacy state without this map shows each current hold once more before its wait arms.
    ctx._held_dependencies_seen = dict(state.get("held_dependencies_seen") or {})
    # Each record's place: an older source read whole later never replaces a newer one (``model_sleep._record_holds``).
    ctx._held_dependencies_order = dict(state.get("held_dependencies_order") or {})
    # A shortened hold view's exact source stays readable to completion (``model_sleep.credit_hold_source``).
    ctx._held_dependency_sources = dict(state.get("held_dependency_sources") or {})
    ctx._wake_sources = dict(state.get("wake_sources") or {})  # refs survive, with what of them was delivered
    restore_read_coverage(str(ctx.task_id), state.get("read_coverage"))
    ctx._pending_task_wait = dict(state.get("pending_task_wait") or {}) or None  # a legacy state owes none
    ctx._wait_attention_cursors = cursors_json(state.get("wait_attention_cursors"))
    ctx._owner_directives, ctx._owner_evidence = state["owner_directives"], list(state.get("owner_evidence") or ())
    ctx._open_relays = dict(state.get("open_relays") or {})
    restore_held_rows(ctx, state)
    # The works a reply may name survive only this same task's continuation: a successor (a different task id, e.g.
    # working_checkpoint's idle retry) borrows no reply authority. ``confirmed_reply_works``: a wait saved before the
    # acts themselves carried it.
    same = str(state.get("task_id") or "") == str(ctx.task_id)
    ctx.unconfirmed_routing_acts = [{key: value for key, value in act.items() if same or key != "about_work"}
                                    for act in state.get("unconfirmed_routing_acts") or [] if isinstance(act, dict)]
    if same:
        ctx.unconfirmed_routing_acts += [{"about_work": work, "told": True} for work in state.get("confirmed_reply_works") or ()
                                         if isinstance(work, str) and work]
    ctx._shown_wakes = dict(state.get("shown_wakes") or {}) if same else {}  # for ``delegate_hold``; a legacy state names none
    restart = state.get("restart") or {}
    request = restart.get("request") or {}
    # Cold Resume keeps the Restart obligation only for its exact requester and attempt.
    if (request.get("task_id"), request.get("task_attempt")) == (
            ctx.task_id, int(getattr(ctx, "task_attempt", None) or 1)):
        ctx.pending_restart_request = dict(request)
        ctx.pending_restart_reason = restart.get("reason")
        ctx.pending_restart_is_evolution = bool(restart.get("evolution"))
    # Match the agent's native handoff clock; a budget grant overrides it separately.
    ctx._budget_paused_sec = budget_paused_seconds(adopt_handoff_clock(
        state.get("model_wait") or {}, getattr(ctx, "owner_wait_resume", None)))
    # A pre-fold continuation's ``acceptance`` block also carries the deleted task-acceptance
    # flags (``_task_acceptance_pending`` and friends); they are not restored. A source older than the
    # result review's shown facts cannot say what was shown: those findings are shown once more.
    review = {key: value for key, value in state["acceptance"].items()
              if key in {"_acceptance_pending_review_choice", "_left_review_wait", *_RESULT_REVIEW_SHOWN}}
    for key, value in {**restore_work_route_checkpoint(ctx, state["route"]), **state["delivery"], **review}.items():
        setattr(ctx, key, value)
    from ouroboros.compatible_profiles import restore_route_exclusions; restore_route_exclusions(ctx, state)
    from ouroboros.loop_nudges import restore_authoring_handover
    from ouroboros.task_finalization import schedule_report_ctx

    restore_authoring_handover(ctx, state, trace, usage)
    schedule_report = schedule_report_ctx(ctx)
    if not schedule_report:
        from ouroboros.place_reply import restore_send_facts

        restore_send_facts(ctx, trace, messages)
    if schedule_report:
        # Pre-upgrade rows had no wake_silent/quiet facts. The geometry is enough to keep the report a record.
        for name in ("_completion_request", "_completion_selected"):
            request = getattr(ctx, name, None)
            if isinstance(request, dict) and request.get("source") == "presence_finish":
                request["wake_silent"] = True
        completion = getattr(ctx, "_presence_completion", None)
        if isinstance(completion, dict):
            completion["quiet"] = True
            if completion.get("outcome") in {"message", "deferred"}:
                completion["outcome"] = "silent"
    if "_completion_request" in state["delivery"] and "_completion_conflict" not in state["delivery"]:
        ctx._completion_conflict = None  # saved before this fact rode beside its request: unknown, not "no conflict"
    from ouroboros.route_choice import restored_choice

    ctx.route_choice = restored_choice(ctx, state)  # a saved choice, else the legacy classification (D5)
    ctx._route_binding = None  # the first round compares to the restored acting route (route_choice.round_route)
    from ouroboros.owner_model import restore_current

    applied = restore_current(ctx, messages)
    # Only a newer durable owner act moves the saved actor; pending tool choices belong to the next ordinary call.
    ctx._restored_context_model_role = (ctx.active_role_override if applied else state.get("context_model_role")) or ""
    ctx._restored_native_load_window = _saved_native_load_window(ctx, state)
    candidate = state.get("delivery_candidate")
    ctx._delivery_candidate = DeliveryCandidate(**{key: value for key, value in candidate.items()
        if key in DeliveryCandidate.__dataclass_fields__}) if candidate else None
    ctx._delivery_repair = owed_repair(state, ctx._delivery_candidate)  # only its writer's own row, for these bytes
    if (value := ctx._delivery_candidate) is not None:
        value.file_receipt = state.get("delivery_candidate_file_receipt", value.file_receipt)
        if schedule_report:
            value.quiet = True  # a pre-upgrade report, selected or not, stays a record on every place state
        if value.control_episode_seen or value.finalization_control not in {"candidate", *FRESH_ANSWER_CONTROLS}:
            ctx._delivery_control_required = True
            value.control_episode_seen = True


def _conversation_account(ctx: Any, messages: list, role: str, account: Any) -> dict:
    """The exact account a resumed turn's next send names (``llm_substitution.send_account``) on the engine it reaches
    (``llm_routing``'s ``connection``: a plan built on another engine names none of its accounts): the last answer of
    this model in the restored messages, else the account its plan was built on; ``{}`` on another transport or none."""
    from ouroboros.provider_models import claudexor_engine, parse_claudexor_model, provider_for_model

    model = str(getattr(ctx, "active_model", "") or "")
    try:
        if provider_for_model(model, use_local=bool(getattr(ctx, "active_use_local", False))) != "claudexor":
            return {}
        source, native = parse_claudexor_model(model)
    except ValueError:
        return {}
    from ouroboros.llm_claudexor import cache_key_for_model
    from ouroboros.llm_substitution import send_account
    from ouroboros.model_slots import kept_route_binding

    target = {"source": source, "resolved_model": native, "usage_model": model, "connection": claudexor_engine(model, use_local=False)}
    override = str(account) if account is not None else (kept_route_binding(model, False, role) or ("", False, ""))[2]
    return send_account(target, messages, {
        "model_role": role, "model_account_override": override, "cache_affinity": cache_key_for_model(model)},
        plan=getattr(ctx, "context_fit_plan", None))[1]


def _saved_native_load_window(ctx: Any, state: dict):
    binding = state.get("load_window_binding")
    return binding if isinstance(binding, dict) and state.get("task_id") == getattr(ctx, "task_id", None) else None


def _continuation_fit_route(ctx: Any, state: dict, messages: list, *, initial_effort: str | None = None) -> tuple:
    """Preview the next ordinary send through the existing route owners, on private copies.

    Start restores the saved choice; rebind already has it. Both read newer owner acts
    and following slots as the loop does, then pending tool choices. Nothing acknowledges
    an act, consumes an override, changes an account pin or moves the saved budget tail.
    """
    from copy import deepcopy
    from types import SimpleNamespace
    from ouroboros import owner_model, route_choice
    from ouroboros.compatible_profiles import isolate_preview_exclusions, resolve_carried_wrapup_account; from ouroboros.loop_routes import pending_runtime_route
    from ouroboros.model_slots import prepared_model_binding

    preview = SimpleNamespace(**vars(ctx), _route_preview=True)
    if initial_effort is not None:
        preview.__dict__.update(deepcopy(state.get("route") or {}))
    preview.task_metadata, preview.primary_route = deepcopy(getattr(ctx, "task_metadata", {}) or {}), deepcopy(getattr(preview, "primary_route", None))
    waiter = getattr(ctx, "model_wait_context", None)
    preview.model_wait_context = SimpleNamespace(overrides=deepcopy(getattr(waiter, "overrides", {}) or {}))
    if initial_effort is not None:
        preview.route_choice, preview._route_binding, preview._restored_context_model_role = route_choice.restored_choice(preview, state), None, str(state.get("context_model_role") or "")
    isolate_preview_exclusions(preview, ctx, state); owner_model.restore_current(preview)
    acting = preview.active_model, preview.active_use_local
    if current := route_choice.round_route(preview, None, acting):
        preview.active_model_override, preview.active_use_local_override = current
    preview.active_model, preview.active_use_local, effort = pending_runtime_route(preview, *acting,
        str(getattr(preview, "active_effort", None) or initial_effort or ""))
    role, account = prepared_model_binding(
        {"model_role": (getattr(preview, "active_role_override", None) or getattr(preview, "_switch_role", None)
                        or state.get("context_model_role")),
         "task_metadata": preview.task_metadata}, context_fit_plan=getattr(preview, "context_fit_plan", None),
        overrides=preview.model_wait_context.overrides, send_route=(preview.active_model, preview.active_use_local))
    account = resolve_carried_wrapup_account(preview, role, (preview.active_model, bool(preview.active_use_local)), account, preview.model_wait_context.overrides)
    load_window = _saved_native_load_window(ctx, state)
    return {"model": preview.active_model, "use_local_model": preview.active_use_local,
            "model_role": role, "task_metadata": preview.task_metadata, "credential_profile_id": account,
            **({"load_window_binding": load_window} if load_window else {}),
            "model_route": _conversation_account(preview, messages, role, account), "model_route_preferred": True}, effort


def context_start_route(ctx: Any, task: dict, state: dict, initial_effort: str, *, resolver: Any = None) -> tuple:
    """The first fit asks about the route the restored loop will send, without changing its task."""
    from ouroboros.context_fit import RouteQuestion

    if resolver is not None:  # realtime owns its route question and forbids cold recovery
        return resolver, initial_effort
    if not state:
        return RouteQuestion(task), initial_effort
    route, effort = _continuation_fit_route(ctx, state, state["messages"], initial_effort=initial_effort)
    return RouteQuestion(task, route_fields=route), effort


def _restores_unsent_pause(state: dict) -> bool:
    """True only when an exact live pause proved zero physical dispatches: missing answers or working checkpoints stay
    unknown, never an unread start."""
    pause = state.get("_pause_row")
    if not isinstance(pause, dict) or type(pause.get("physical_calls")) is not int or pause["physical_calls"] != 0:
        return False
    point = pause.get("resume_point") or {}
    observations = state.get("context_observations") or {}
    usage = state.get("usage") or {}
    return not (point.get("recovered_from_working") or point.get("abandoned_model_attempts")
                or observations.get("_last_context_observation") or observations.get("_main_send_observations")
                or usage.get("_pending_transport_outcome") or legacy_transport_round(usage) is not None
                or usage.get("_prefix_answers")
                or any(isinstance(row, dict) and row.get("role") == "assistant"
                       for row in (state.get("messages") or ())))


def rebind_restored_route(tools: Any, state: dict, messages: list) -> tuple:
    """Rebind the restored route's context-fit plan; returns ``(plan, mode)``.

    The actor's captured owner choice survives restart, separately from the physically achieved mode. Legacy sources
    without that choice keep the previous fallback. Today's tool list is chosen first, with the tools this work loaded
    and those its history calls, and one fit prices the list that goes out. A chosen cold sleep that ends in time sends
    its answered start again (``start_lease``); every other return shows the start this process captured, with the
    Runtime facts of now (#4789). The plan binds the conversation's account (``_conversation_account``): its fresh
    record answers without a question to the engine; without one the route's own question is asked once, and a later
    fit of the same return keeps that answer. Dates are read anew; an unusable record's account is asked about."""
    from ouroboros.loop import _rebind_context_fit_plan, get_context_mode
    from ouroboros.loop_model_call import publish_rebound_view
    from ouroboros.held_notes import CAPTURE_KEY
    from ouroboros.memory_floor import MODES
    from functools import cache
    from ouroboros.continuation_tools import reconcile_restored_tools, restore_omissions
    from ouroboros.provider_models import tool_schema_limit
    from ouroboros.context_fit import restored_start
    from ouroboros.context_timing import timed
    from ouroboros.loop_round_limits import COLD_RETURN_ATTR
    from ouroboros.primary_route_observation import restored_selection
    from ouroboros.start_lease import rebind_kept

    ctx = tools._ctx
    ctx.context_fit_plan = restored_start(ctx.context_fit_plan, state.get("context_start"))  # before every rebind
    setattr(ctx, COLD_RETURN_ATTR, not _restores_unsent_pause(state))  # unread only on a pause proven never sent
    selected, effort = _continuation_fit_route(ctx, state, messages)
    owner, ran = get_context_mode(), getattr(ctx, "active_context_mode", None)
    restore_mode = ran if owner in MODES and ran in MODES[MODES.index(owner):] else None
    route = dict(model=selected["model"],
        use_local=selected["use_local_model"], preferred_mode=owner, reasoning_effort=effort,
        model_role=selected["model_role"], model_route=selected["model_route"], credential_profile_id=selected["credential_profile_id"],
        **({"load_window_binding": selected["load_window_binding"]} if "load_window_binding" in selected else {}),
        route_is_preference=True,
    )
    from ouroboros.context_sections import refresh_runtime_for_resume
    frozen, sent, shown = state["tool_schemas"], list(messages), messages[0] if messages else None
    basis, _ = refresh_runtime_for_resume(ctx, messages, ctx.context_fit_plan)
    added, start = restore_omissions(tools), restore_mode or owner
    basis = restored_selection(ctx, basis, added)  # my forms on the refreshed capture; a kept start tells it too
    source, limit = [*messages, *added], tool_schema_limit(route["model"], use_local=route["use_local"])

    @cache
    def trial(mode):
        return timed("restore.tools", reconcile_restored_tools, tools, state, source, mode,
                     saved_mode=ran, model=route["model"], limit=limit)

    def bind(view, rows, restoring_held=False):  # once the route has answered, a second fit asks it nothing
        bound = _rebind_context_fit_plan(view, tools, rows, start_mode=restore_mode, publish=False, schema_trials=trial,
                                         tool_schemas=trial(start).fitted.schemas, restoring_held=restoring_held, **route)
        route["model_route"] = getattr(bound[0], "model_route", None) or route["model_route"]
        return bound

    kept = rebind_kept(ctx, state, sent, added, basis, mode=restore_mode, trial=trial, bind=bind,
                       route=route_key(route["model"], route["use_local"]), use_local=route["use_local"])
    preview = list(source)
    plan, mode, preview = kept or (*bind(basis, preview, bool((state.get(CAPTURE_KEY) or {}).get("entries"))), preview)
    trial(mode).adopt(tools, frozen, preview)
    messages[:] = preview
    if plan is not None:
        publish_rebound_view(tools, plan, mode, messages, frozen, restore_mode, shown, kept=kept is not None)
    if messages and messages[0] != shown:  # captured again by this process: the row names that, not a route change
        sanction_rewrite(ctx, "continuation_restored", scope="system")
    return plan, mode


def resume_native_loop(tools: Any, state: dict, messages: list, trace: dict,
                       usage: dict, seen: set) -> tuple:
    """Restore the selected cold continuation and await its ordinary input grant."""
    from ouroboros.review_pause import wake_restored_left_review
    from ouroboros.model_wait import native_sleep_started_at
    from ouroboros import model_sleep

    ctx = tools._ctx
    restore_continuation_state(tools, state, messages, trace, usage, seen)
    cold_checkpoint = ctx.owner_wait_resume
    wake_restored_left_review(ctx)  # departed review custody is disclosed and wakes its author
    started = native_sleep_started_at(cold_checkpoint)
    if started is not None:
        model_sleep.begin(ctx, started_at=started)
    try:
        callback, review = getattr(ctx, "owner_wait_callback", None), getattr(ctx, "review_wait_callback", None)
        if not callable(callback) and not callable(review):
            raise RuntimeError("required owner wait has no worker continuation owner")
        # A moved Presence author restores its qualified review or question park through that same seam (#2566).
        outcome = callback(ctx, cold_checkpoint) if callable(callback) else review(ctx, cold_checkpoint, messages)
    finally:
        if started is not None:
            model_sleep.end(ctx)
    model_sleep.announce_resumed(ctx, outcome)
    ctx.owner_wait_resume = None
    plan, mode = rebind_restored_route(tools, state, messages)
    from ouroboros.pause_notices import EFFECTS_STAND, FILES_MAY_DIFFER, TOOLS_ENDED

    messages.append({"role": "user", "content": (
        "[SYSTEM NOTICE]\nThis task continued from its saved owner wait in a new process. "
        f"{EFFECTS_STAND} {TOOLS_ENDED} {FILES_MAY_DIFFER}")})
    left = getattr(ctx, "_left_review_wait", None)
    if isinstance(left, dict) and left.get("done") and not left.get("noticed") and left.get("notice"):
        messages.append({"role": "user", "content": str(left["notice"])})
        ctx._left_review_wait = None
    # The same absolute bound and wake semantics survive a cold return.
    if (cold_checkpoint or {}).get("reason") == "sleep":
        messages.append(model_sleep.wake_notice(cold_checkpoint.get("sleep") or {}, str(outcome or ""),
                                                max(0.0, time.time() - started) if started is not None else None, ctx=ctx))
        model_sleep.append_question_notice(ctx, str(outcome or ""), messages, sleep=cold_checkpoint.get("sleep"))
    else:
        append_wake_notice(ctx, cold_checkpoint or {}, outcome, messages)
    return (ctx.active_model, ctx.active_effort, ctx.active_use_local,
            mode, state["round_idx"], plan)


def prepare_owner_wait_handoffs(root: Any, running: dict, transaction_id: str, *,
                                include_sleep: bool = True, direct: Any = None) -> set[str]:
    """Prepare returning waits; owner-Pause keeps its own retention.

    Planned restarts and updates may return a sleeper to its existing wait.
    Manual Restart excludes sleep: it stays held until explicit Resume.
    """
    from ouroboros.owner_wait_restart import same_native_wait

    selected = set()
    reasons = {"owner", "review", "sleep"} if include_sleep else {"owner", "review"}
    if direct is None:
        try:
            from supervisor.workers import direct_chat_turns

            direct = direct_chat_turns()
        except Exception:
            direct = ()
    candidates = [
        *((str(task_id or ""), (meta or {}).get("task") or {}) for task_id, meta in (running or {}).items()),
        *((str((task or {}).get("id") or ""), task if isinstance(task, dict) else {}) for task in (direct or ())),
    ]
    for task_id, task in candidates:
        if not task_id or task_id in selected:
            continue
        try:
            wait = (load_task_result(root, task_id, strict=True) or {}).get("owner_wait")
            if (not isinstance(wait, dict) or wait.get("state") != "waiting"
                    or wait.get("reason") not in reasons or not wait.get("source_ref")):
                continue
            read_actor_source_bytes(root, task_id, wait["source_ref"])
        except (OSError, ValueError, TypeError, RuntimeError, KeyError):
            log.warning("Restart handoff of %s could not verify its wait source", task_id, exc_info=True)
            continue
        prior = task.get("_owner_wait_resume") or {}
        task["_owner_wait_resume"] = {**wait, "restart_transaction_id": transaction_id}
        if prior.get("without_delegates") and same_native_wait(prior, wait):
            task["_owner_wait_resume"]["without_delegates"] = True
        selected.add(task_id)
    return selected
