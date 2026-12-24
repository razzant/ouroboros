"""How a work ended, decided once for every owner surface and for the mind.

``error``: its result was checked and not accepted. ``cut``: it ended before a result by a cause outside it (a
provider, an internal error, a limit, an empty answer, a lost messenger turn, a helper that never started). ``stop``: a
person, or its own author, ended it. ``warn``, ``done`` and ``working`` are what they say. A cut and a stop are one
display phase, ``cancelled`` (``project_dialogue.outcome_phase``: Stopped); the cause beside the word tells them apart,
so a cut never loses it. Read over NORMALIZED axes; the browser twin is ``log_events.js`` ``taskOutcome`` and
web/tests/fixtures/outcome_phase_parity.json pins both.
"""

from __future__ import annotations

from typing import Any, Dict

DISPLAY_PHASE = {"stop": "cancelled", "cut": "cancelled"}  # every other ending is its own display phase
FELL_SHORT = frozenset({"error", "cut"})  # no accepted result, and nobody's decision to stop: its cause is owed


def outcome_ending(result: Dict[str, Any], event: Dict[str, Any]) -> str:
    """The one classification of a record: ``working``, ``done``, ``warn``, ``error``, ``cut`` or ``stop``."""
    from ouroboros.outcomes import (REASON_OWNER_REQUESTED_FINALIZATION, current_custody_debt, normalize_outcome_axes,
                                    objective_warned)
    from ouroboros.post_task_checkpoint import post_task_synthesis_is_open
    from ouroboros.task_status import FINAL_STATUSES
    from ouroboros.working_checkpoint import delivered_answer_cause
    from supervisor.owner_stop import owner_stop_ending

    record = {**event, **{key: value for key, value in result.items() if value not in (None, "")}}
    sources = [s.get("outcome_axes") for s in (event, result) if isinstance(s.get("outcome_axes"), dict)]
    record["outcome_axes"] = {k: v for source in sources for k, v in source.items() if isinstance(v, dict)}
    axes = normalize_outcome_axes(record)
    axis = {k: str(v.get("status") or "").lower() for k, v in axes.items() if isinstance(v, dict)}
    status = str(record.get("task_terminal_status") or record.get("status") or "").strip().lower()
    checkpoint = record.get("root_phase_checkpoint")
    synthesis = checkpoint.get("post_task_synthesis") if isinstance(checkpoint, dict) else ""
    if not (status in {"done", "cancel_requested"} or (status in FINAL_STATUSES and not (
            status == "completed" and post_task_synthesis_is_open(synthesis)))):
        return "working"
    lifecycle, execution, objective, review = (axis.get(key) for key in ("lifecycle", "execution", "objective", "review"))
    lifecycle = lifecycle or status
    command, ending = owner_stop_ending(record)  # Stop now is Stopped whatever it kept
    if lifecycle in {"cancelled", "cancel_requested"} or command == "stop_now":
        return "stop"
    judged = axes.get("objective") or {}
    author_stopped = (judged.get("source"), judged.get("reason")) == ("task_completion", "author_stop")
    author_finished = objective == "pass" and judged.get("source") == "author_acceptance"
    if (objective == "fail" and not author_stopped) or (review == "fail" and not author_finished):
        return "error"
    delivered = bool(delivered_answer_cause(record))  # only the lifecycle and infrastructure legs yield to it
    if execution == "failed" or (not delivered and (lifecycle == "failed" or execution == "infra_failed")):
        return "stop" if ending else "cut"  # its own reason is a person's Wrap up or Stop that got no answer
    if author_stopped:
        return "stop"
    if {axis.get("artifacts"), str(record.get("artifact_status") or "").lower()} & {"failed", "missing"}:
        return "warn"  # the answer stands; the files it left did not all survive
    if str(record.get("reason_code") or "") == REASON_OWNER_REQUESTED_FINALIZATION:
        return "done"
    debt = current_custody_debt(result, event)  # the current list, never a stamp (#1583)
    if (lifecycle == "rejected_duplicate" or objective_warned(judged, debt)
            or execution in {"degraded", "best_effort"} or objective in {"degraded", "best_effort"}
            or review == "degraded" or (author_finished and review in {"fail", "awaiting"})):
        return "warn"  # an author's acceptance without the reviewers' approval is always flagged (owner, 8 Nov 2026)
    return "done"


def stopped_by(row: Dict[str, Any]) -> str:
    """Who ended a stored work that reads Stopped, for the mind, whose lines say it beside the word: alone the word could
    sound like my human's wish to leave the work. ``""`` for every other ending."""
    from ouroboros.owner_continue import HARD_LIMIT_REASON_CODES, OWNER_STOP_SOURCES, TECHNICAL_REASON_CODES
    from ouroboros.task_finalization import owner_ended, typed_cause

    ending = outcome_ending(row, {})
    if ending not in DISPLAY_PHASE:
        return ""
    source = (row.get("cancel_origin") if isinstance(row.get("cancel_origin"), dict) else {}).get("source")
    if source == "cascade_descendant":  # a helper of a stopped tree: who stopped that tree is its root's fact
        return "with the work it belongs to"
    # A provider that never answered their Wrap up included; a recorded source outranks the code any stop of a turn shares.
    if (not source or source in OWNER_STOP_SOURCES) and owner_ended(row):
        return "by my human"
    axes = row.get("outcome_axes") if isinstance(row.get("outcome_axes"), dict) else {}
    if ending == "stop" and source:
        return f"cancelled by {source}"
    if ending == "stop" and (axes.get("objective") or {}).get("reason") == "author_stop":
        return "by its own author"
    if ending == "cut" or typed_cause(row) in TECHNICAL_REASON_CODES | HARD_LIMIT_REASON_CODES:
        return "cut off, nobody stopped it"  # a limit that ended it as cancelled, too
    return "who stopped it is not recorded"


def accepted_wrap_up(row: Dict[str, Any]) -> Dict[str, Any]:
    """What a saved chat row keeps of my human's Wrap up accepted while a provider was silent: the control on the forced
    rail's record, the one sign of their press (``task_finalization.ended_by`` reads it alike), never the run's trace."""
    from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION

    refs = row.get("trace_refs") if isinstance(row.get("trace_refs"), dict) else {}
    forced = refs.get("forced_finalization") if isinstance(refs.get("forced_finalization"), dict) else {}
    pressed = forced.get("control_reason") == REASON_OWNER_REQUESTED_FINALIZATION
    return {"trace_refs": {"forced_finalization": {"control_reason": forced["control_reason"]}}} if pressed else {}


def told_outcome(row: Dict[str, Any]) -> str:
    """A stored work's outcome word as the mind reads it: the card's own, with who ended it beside Stopped."""
    from ouroboros.project_dialogue import OUTCOME_PHASE_HEADLINE

    if row.get("status") == "interrupted":
        return "Interrupted"
    ending = outcome_ending(row, {})
    word, who = OUTCOME_PHASE_HEADLINE[DISPLAY_PHASE.get(ending, ending)], stopped_by(row)
    return f"{word} ({who})" if who else word


def recorded_phase(row: Dict[str, Any]) -> str:
    """The display phase a saved chat row published, read by this rule: before it ``error`` also named work that was cut
    off and a delivered answer whose files were lost, and the row's own recorded facts say which. A row whose facts
    cannot say keeps its published word; nothing stored changes."""
    notice = row.get("completion_notice") if isinstance(row.get("completion_notice"), dict) else {}
    phase = str(row.get("outcome_phase") or notice.get("phase") or "")
    if phase != "error":
        return phase
    ending = outcome_ending(row, {})
    today = DISPLAY_PHASE.get(ending, ending)
    return today if today in {"cancelled", "warn"} else phase


def recorded_notice(row: Dict[str, Any]) -> Dict[str, Any]:
    """The ``completion_notice`` a saved ending row shows, its phase read by today's rule (``recorded_phase``); a cut-off
    that stated no cause says so, never a bare Stopped. A row older than the stated cause keeps its own text."""
    from ouroboros.project_dialogue import TASK_CAUSE_PHRASES

    notice = dict(row["completion_notice"])
    if not notice.get("phase"):
        return notice
    notice["phase"] = recorded_phase(row)
    if notice["phase"] == "cancelled" and notice.get("cause") == "" and outcome_ending(row, {}) == "cut":
        notice["cause"] = TASK_CAUSE_PHRASES["cause_unrecorded"]
    return notice
