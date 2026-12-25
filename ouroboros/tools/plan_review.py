"""``plan_task`` — one tool, three effects over the task's plan record (DESIGN §2).

* WRITE: any of ``goal`` / ``done_when`` / ``affected_paths`` / ``plan`` records
  revision N+1 — free, nobody is called, omitted fields carry over, identical content
  creates no revision. ``affected_paths`` is REQUIRED on the first revision (``[]`` =
  the work changes no files; owner 9=A); the body flag is computed at write.
* ASK: ``ask="council"`` or ``ask=[participant ids]`` is the ONLY paid act; it sends
  the current revision (the one this call wrote, or the latest) to exactly the named
  participants (``plan_ask``); before any revision it is a reading of the request
  (``revision: None``), whose replies never move an objection. Replies that earlier asks
  already have are collected first ($0, observing only: no start is decided). Answers settle
  into the record and wake the mailbox while the process that sent the ask lives; a body
  plan's first ask outside Cyber Pro names a counted reviewer and a reason when it narrows
  the pool.
* READ: no arguments → the free state: the current revision, every participant's open
  objections (``not_adjudicated`` flagged), who last saw which revision, the latest
  contributions and the pending asks; pending seats whose producer finished while
  nobody listened are collected first, and one that cannot be is named. This addressed
  read can resolve the original start after its sender's proven return or exit, without
  sending it again. Each ask lists the evidence it attached (whole or in part) apart from
  what it did not, each locator with every recorded reason (``plan_record.ask_evidence``);
  an older ask's unrecorded field reads as not recorded.

Every refusal — a schema error, an old-form call (``spec``, ``review_disposition``,
``author_action``, …: a typed $0 refusal naming the new form, no shim), a missing first
``affected_paths``, an unknown participant, the budget or deadline rail — writes nothing
of its own and engages no gate; an ask no route could take keeps the revision it carried and
its typed attempt. There is no cycle counter, no verdict, no quorum and no fingerprint
routing; the only hold is the finalization gate's (``owner_hurry.plan_gate_decision``
over ``plan_record.gate_projection``).
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Mapping, Optional

from ouroboros import plan_record
from ouroboros.config import (
    get_finalization_grace_sec,
    get_llm_transport_read_timeout_sec,
    get_task_abs_ceiling_sec,
)
from ouroboros.review_continuation import CONTINUE_SEATS_SCHEMA
from ouroboros.review_execution_projection import plan_reply_name
from ouroboros.tools import plan_ask, plan_packet
from ouroboros.tools.plan_review_runtime import REVIEWER_EFFORT_SCHEMA as _REVIEWER_EFFORT_SCHEMA
from ouroboros.tools.registry import ToolContext, ToolEntry
from ouroboros.tools.tool_result import TOOL_CODE_SPECS, ToolResult, _publish_tool_result
from ouroboros.utils import utc_now_iso

log = logging.getLogger(__name__)

WRITE_FIELDS = ("goal", "done_when", "affected_paths", "plan")
ASK_FIELDS = ("ask", "message", "attach", "reviewer_effort", "reason")
# The retired engine's arguments: a typed $0 refusal names the new form (no shim).
RETIRED_FIELDS = frozenset({"spec", "review_disposition", "author_action", "author_disposition", "confirm_fresh_panel",
                            "review_fingerprint", "items", "acceptance_claims", "evidence", "in_scope", "non_goals",
                            "invariants", "decisions", "deferred", "affected_resources"})


def _plan_task_tool_timeout_sec() -> Optional[float]:
    """The outer settlement envelope of one call (never a cognition cutoff): an
    ``agent_session`` participant inherits the task's lifetime, an API participant one
    transport read plus one finalization grace, and the entry covers either plus one grace.
    ``None`` without a lifetime: a session seat then has no window, so neither does the
    entry; the call's drain observes the owner's controls and a deadline still clamps it."""
    lifetime = get_task_abs_ceiling_sec()
    if lifetime is None:
        return None
    return (max(float(get_llm_transport_read_timeout_sec() + get_finalization_grace_sec()), float(lifetime))
            + get_finalization_grace_sec())


_DONE_WHEN_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object", "additionalProperties": False,
        "properties": {
            "id": {"type": "string", "description": "Your stable name for this outcome (minted claim_N when absent); link verify_and_record receipts via criterion_id."},
            "claim": {"type": "string", "description": "The observable outcome acceptance will judge — what is true when the work is done — or a method my human fixed for this work, never a method of my own choosing."},
            "support": {"type": "string", "description": "How it will be shown, in your words: a command and its expected output, a screenshot and what it must show, a judgment and by whom, the owner confirming."},
            "surface": {"type": "string", "description": "Optional: the interface or place where the claim is observed."},
        },
        "required": ["claim"],
    },
    "description": ("What acceptance will judge, in the acceptance claim grammar (id / claim / support). "
                    "The LATEST revision's done_when binds acceptance; ingress claims from the task's own contract win over it."),
}

_SCHEMA = {
    "name": "plan_task",
    "description": (
        (
            'Record a plan or consult a council for code, research, deliverables, computer use or action in the '
            'world. WRITE (free): goal, done_when, affected_paths and/or plan create a revision. Omitted fields '
            'carry forward. Identical content changes nothing. First revision requires affected_paths ([] for no '
            'changed files). A body path makes it a body plan and gives participants the constitutional pack. '
            "ASK (the only paid act): ask='council' sends the current revision to the review pool (Main alone "
            'when no reviewer is marked), ask=[ids] to exactly those participants — pool seats or any enabled '
            "catalog row (unticked advisers are heard, not counted); a body plan's first ask outside Cyber Pro "
            'requires a ticked reviewer and a reason when narrowed; Cyber Pro is free. Later asks use the named '
            "rows. Asked before any revision, an ask is a reading: participants receive my human's words, the "
            'objective with its author, the room and my message — no plan — and say how they read the request; '
            'nothing they raise then holds, and the first reading of declared body work is seated like a body '
            "plan's first ask. Participants answer in parallel the first time and see each other's answers on "
            'later asks; each receives the plan or its delta, the council so far, its own open objections, your '
            'message and your attachments. While the sending process lives, each answer reaches you at your next '
            'step, and one mailbox frame when every counted participant settles, answered or not; after a restart '
            'READ or the next ask collects ready replies free; a pending ask holds no ending; a reply after the task '
            'ends is kept in its plan record and shows as late feedback in this room when the room is known. READ '
            '(no arguments, free) shows the '
            'current revision, every open objection with who raised it, who saw which revision, the latest '
            'contributions and the pending asks. An objection stands until the participant who raised it '
            'withdraws it (ask that participant again after you revise or argue); nobody votes and there is no '
            'verdict. An open objection is disclosed in your final answer; nothing holds it.'
        )
    ),
    "parameters": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "goal": {"type": "string", "description": "Your reading of the original aim. What would change for whom?"},
            "done_when": _DONE_WHEN_SCHEMA,
            "affected_paths": {
                "type": "array", "items": {"type": "string"},
                "description": ("The FILES the work will CHANGE — paths relative to the subject workspace root, absolute, or "
                                "file://; [] when it changes no files. Required on the first revision. The only field read as paths."),
            },
            "plan": {"type": "string", "description": ("Prose: your reading of the ask and the bar, the approach, constraints, "
                                                        "expensive-to-reverse decisions with their alternatives, risks.")},
            "ask": {
                "anyOf": [{"type": "string", "enum": ["council"]}, {"type": "array", "items": {"type": "string"}, "minItems": 1}],
                "description": ("Whom to ask now: 'council' = the review pool; or participant ids (pool seat ids, catalog row ids/handles). "
                                "Named recipients only — nothing is sent unless you ask. Before any revision, they read the request."),
            },
            "reason": {"type": "string", "description": "Why these reviewers: required outside Cyber Pro when a first ask about your own code names fewer than all ticked reviewers; later asks name any enabled rows. Advisers are heard, not counted."},
            "message": {"type": "string", "description": "What you want from the asked participants now (what changed, what you decided and why, what to look at)."},
            "attach": {"type": "array", "items": {"type": "string"},
                       "description": ("Evidence locators for the asked participants: a file path (relative to the subject "
                                       "root, absolute or file://), task:<id> for a task's saved result (a helper's included), "
                                       "or chat:<id>; any of them may end in ::lines=A-B (1-based), ::bytes=A-B (0-based), "
                                       "::tail=N (last N bytes), or for a .py file ::symbol=Name (dotted when nested), ranges "
                                       "inclusive. URLs are listed, never fetched. Files attach as read_file may read them, "
                                       "your own task_drive/artifact_store included, other runtime data never. Each item and "
                                       "the ask are bounded; the ask's result and every read list what attached and each "
                                       "locator cut or not attached, with its reason.")},
            "reviewer_effort": {**_REVIEWER_EFFORT_SCHEMA, "description": "Optional panel strength for THIS ask (Auto rows, clamped into the owner's effort range)."},
            "continue_seats": {**CONTINUE_SEATS_SCHEMA, "description": (
                "Alone: continue stopped session participants of an EARLIER ask, each named as the read's continuable "
                "offer gives it; the same ask, revision and thread, never a new ask. " + CONTINUE_SEATS_SCHEMA["description"])},
        },
        "required": [],
    },
}


def get_tools():
    return [ToolEntry(name="plan_task", schema=_SCHEMA, handler=_handle_plan_task, timeout_sec=_plan_task_tool_timeout_sec())]


def collect_legacy_contributions(ctx: Any, legacy: Mapping[str, Any], *, state_root: Any, task_id: str) -> Dict[str, Any]:
    """03 D7 (option A): the earlier schema's wave still owed at upgrade is read through the same
    recorded-actor collector as the organ's seats, so an answer paid before the upgrade reaches the
    author as read-only HISTORY — never approval of the current revision, never an objection or a
    claim, never written back into the v2 state, never re-sent. Returns the legacy projection with
    ``legacy_contributions`` and ``legacy_wave_collection`` added and its disclosed pending ask
    settled in memory once nothing of that wave is still on its way."""
    wave = legacy.get("pending_wave") if isinstance(legacy, Mapping) else None
    out: Dict[str, Any] = dict(legacy or {})
    if not isinstance(wave, Mapping) or not wave.get("actors"):
        return out
    from ouroboros.review_operation import collect_recorded_review_actor

    contributions, owed, unknown, failed = [], [], [], []
    for row in wave["actors"]:
        seat = str(row.get("slot_id") or "")
        actor = collect_recorded_review_actor(state_root, task_id=task_id, surface="plan_review", row=dict(row),
                                              retry_key=str(wave.get("retry_key") or ""), usage_ctx=ctx)
        state = str(actor.get("operation_state") or "")
        if state == "custody_lost":
            unknown.append(seat)
        elif state in ("in_flight", "pending_dispatch") or actor.get("late_result_pending"):
            owed.append(seat)
        elif str(actor.get("status") or "") == "ok" and str(actor.get("raw_text") or ""):
            contributions.append({"seat_id": seat, "model": str(actor.get("model") or row.get("model") or ""),
                                  "operation_id": str(actor.get("operation_id") or ""), "text": str(actor.get("raw_text"))})
        else:
            failed.append(seat)
    out["legacy_contributions"] = contributions
    out["legacy_wave_collection"] = {"fingerprint": str(wave.get("fingerprint") or ""), "owed": owed, "unknown": unknown, "failed": failed}
    if not owed:  # nothing of that wave is still on its way: the disclosed pending ask settles — in memory only
        label = f"legacy wave {str(wave.get('fingerprint') or '')[:12] or '?'}"
        out["pending_asks"] = [a for a in legacy.get("pending_asks") or [] if a != label]
    return out


def _collect_owed_replies(ctx: ToolContext, record: Dict[str, Any], deferred: set, *, state_root: Any, task_id: str,
                          decide_claim: bool = False) -> tuple[Dict[str, Any], List[str], List[str], List[str]]:
    """Link at $0 the replies earlier asks already have, in one pass of the shared collector
    (``plan_ask.collect_pending``: nothing is sent; a seat that cannot be read or linked now stays owed and hides no
    other seat's reply). An ask only observes; ``decide_claim`` is the bare read's. Returns the record they settled
    into, the seats that settled, those that could not, and the settled ones whose ledger write is still owed, now or
    again, each named with its ask."""
    owed, failures = list(plan_record.owed_participants(record)), {}
    if not owed:
        return plan_ask.settlement_view(record, deferred), [], [], []
    record = plan_ask.collect_pending(ctx, record, state_root=state_root, task_id=task_id, deferred=deferred,
                                      failures=failures, decide_claim=decide_claim)
    # Match all owed seats in one pass. As in _own_ask, an ask number alone can name a different dispatch.
    wanted = {(ask["ask_id"], str(ask.get("record_id") or "")) for ask, _ in owed}
    rows = {}
    for ask in record.get("asks") or ():
        key = (ask["ask_id"], str(ask.get("record_id") or ""))
        if key in wanted:
            for row in ask.get("participants") or ():
                rows.setdefault((*key, row["seat_id"]), row)
    settled, gaps, unrecorded = [], [], []
    for ask, seat in owed:
        ask_id, seat_id = ask["ask_id"], seat["seat_id"]
        name, failure = f"{seat_id} in ask {ask_id}", failures.get((ask_id, seat_id))
        now = rows.get((ask_id, str(ask.get("record_id") or ""), seat_id), seat)
        if seat["status"] != "pending":  # its outcome already stood; this pass owed only the ledger write
            unrecorded += [f"{name} ({failure})"] if failure else []
        elif now["status"] != "pending":
            settled.append(f"{name} ({'not sent' if now['status'] == 'not_dispatched' else now['status']})")
            unrecorded += [name] if now.get("ledger_owed") else []  # linked, though the ledger refused it just now
        elif failure:
            gaps.append(f"{name} ({failure})")
    return plan_ask.settlement_view(record, deferred), settled, gaps, unrecorded


def _collection_gaps(gaps: List[str], unrecorded: List[str]) -> List[str]:
    lines = [f"Could not be read or linked now: {'; '.join(gaps)}. Still pending; plan_task() tries again at $0."] if gaps else []
    return lines + ([f"Still owed to the review ledger: {'; '.join(unrecorded)}. The plan keeps these outcomes; plan_task() "
                     "repeats only that write, at $0."] if unrecorded else [])


# ------------------------------------------------------------------ refusals

def _refuse(ctx: ToolContext, code: str, text: str, meta: Optional[Dict[str, Any]] = None) -> str:
    return _publish_tool_result(ctx, ToolResult(status=TOOL_CODE_SPECS[code].status, code=code, text=text, meta=dict(meta or {})))


# An ask refused once earlier replies were collected: those links stay, so it speaks for its own revision and ask alone.
_NOT_ASKED = "No new revision or ask was recorded and nobody was called."


def _arg_error(ctx: ToolContext, text: str) -> str:
    return _refuse(ctx, "TOOL_ARG_ERROR", "ERROR: PLAN_ARGS_INVALID: " + text + " Nothing was written and nobody was called.")


def _retired_form_refusal(ctx: ToolContext, keys: List[str]) -> str:
    return _refuse(ctx, "TOOL_ARG_ERROR", (
        "ERROR: PLAN_FORM_RETIRED: " + ", ".join(sorted(keys)) + " belong to the retired plan_task form (spec / "
        "review_disposition / author_action). The tool now has three effects: WRITE a revision with goal, done_when "
        "[{id, claim, support}], affected_paths ([] for no files; required on the first revision) and plan prose; ASK "
        "with ask='council' or ask=[participant ids] plus message/attach/reviewer_effort; READ with no arguments. "
        "Nothing was written and nobody was called."))


def _validate_write(params: Mapping[str, Any]) -> Optional[str]:
    for key in ("goal", "plan", "message", "reason"):
        if params.get(key) is not None and not isinstance(params[key], str):
            return f"{key} must be text."
    for key in ("affected_paths", "attach"):
        value = params.get(key)
        if value is not None and (not isinstance(value, list) or any(not isinstance(item, str) for item in value)):
            return f"{key} must be an array of strings."
    done_when = params.get("done_when")
    if done_when is not None:
        if not isinstance(done_when, list):
            return "done_when must be an array of {id, claim, support} objects."
        for index, row in enumerate(done_when):
            if not isinstance(row, Mapping) or not str(row.get("claim") or "").strip():
                return f"done_when[{index}] must be an object with a non-empty claim."
            if set(row) - {"id", "claim", "support", "surface"}:
                return f"done_when[{index}] carries unknown keys {sorted(set(row) - {'id', 'claim', 'support', 'surface'})}."
    ask = params.get("ask")
    if ask is not None and ask != "council" and (not isinstance(ask, list) or not ask
                                                or any(not isinstance(item, str) or not item.strip() for item in ask)):
        return "ask must be 'council' or a non-empty array of participant ids."
    effort = params.get("reviewer_effort")
    if effort not in (None, "") and str(effort) not in _REVIEWER_EFFORT_SCHEMA["enum"]:
        return f"reviewer_effort is not on the effort scale {list(_REVIEWER_EFFORT_SCHEMA['enum'])}."
    return None


# ------------------------------------------------------------------ handler

def _handle_plan_task(ctx: ToolContext, **params) -> str:
    given = {key: value for key, value in params.items() if value is not None}
    retired = sorted(key for key in given if key in RETIRED_FIELDS)
    if retired:
        return _retired_form_refusal(ctx, retired)
    unknown = sorted(key for key in given if key not in WRITE_FIELDS and key not in ASK_FIELDS and key != "continue_seats")
    if unknown:
        return _arg_error(ctx, f"unknown fields {unknown}.")
    if "continue_seats" in given and len(given) > 1:
        return _arg_error(ctx, "continue_seats stands alone: it continues stopped participants of an earlier ask.")
    error = _validate_write(given)
    if error:
        return _arg_error(ctx, error)
    writes = any(key in given for key in WRITE_FIELDS)
    asks = given.get("ask") is not None
    if not writes and not asks and any(key in given for key in ("message", "attach", "reviewer_effort", "reason")):
        return _arg_error(ctx, "message, attach, reviewer_effort and reason travel with an ask (ask='council' or ask=[ids]).")
    try:
        state_root, task_id = plan_ask.state_location(ctx)
    except ValueError as exc:
        return _refuse(ctx, "TOOL_ERROR", f"ERROR: {exc}. Nothing was written.")
    try:
        record = plan_record.load_plan_record(state_root, task_id)
    except plan_record.PlanRecordInvalid as exc:
        return _refuse(ctx, "TOOL_ERROR", f"ERROR: PLAN_RECORD_UNREADABLE: {exc}. Nothing was written; the recorded plan state stands.")
    if "continue_seats" in given:
        return _continue(ctx, record, given["continue_seats"], state_root=state_root, task_id=task_id)
    legacy, legacy_error = plan_record.legacy_facts(state_root, task_id)
    latest = plan_record.latest_revision(record)
    revision_fields: Optional[Dict[str, Any]] = None
    body, body_note = False, ""
    if writes:
        if latest is None and given.get("affected_paths") is None:
            return _refuse(ctx, "TOOL_ARG_ERROR", (
                "ERROR: PLAN_FIRST_REVISION_NEEDS_AFFECTED_PATHS: the first revision must declare affected_paths — the files "
                "the work will change, as their own list; send [] when it changes no files. Nothing was written and nobody was called."))
        revision_fields = plan_record.compose_revision(
            latest, goal=given.get("goal"), plan=given.get("plan"), done_when=given.get("done_when"),
            affected_paths=given.get("affected_paths"))
        try:
            system_root, active_root = plan_ask.planning_roots(ctx)
        except ValueError as exc:
            return _refuse(ctx, "TOOL_ERROR", f"ERROR: PLAN_SUBJECT_ROOT_INVALID: {exc}. Nothing was written.")
        body, body_note = plan_ask.plan_is_body(ctx, revision_fields["affected_paths"], system_root=system_root, active_root=active_root)
    notes: List[str] = []
    deferred: set = set()
    prepared = None
    if asks:
        # What earlier asks already have decides who is free to be asked, which threads continue and what the
        # participants read of each other, so it joins the record before any of that is prepared.
        owed = any(plan_record.owed_participants(record))
        record, settled, gaps, unrecorded = _collect_owed_replies(ctx, record, deferred, state_root=state_root, task_id=task_id)
        notes += ([f"Settled before this ask, at $0: {', '.join(settled)}."] if settled else []) + _collection_gaps(gaps, unrecorded)
        latest = plan_record.latest_revision(record)
        # Before any revision the ask is a reading of the request: no plan travels (``revision=None``).
        candidate = dict(latest) if latest is not None else None
        if revision_fields is not None and (latest is None or latest.get("content_sha256") != revision_fields["content_sha256"]):
            candidate = dict(revision_fields, n=(int(latest.get("n") or 0) if latest else 0) + 1, body=body, body_note=body_note,
                             ts=utc_now_iso())
        try:
            prepared = plan_ask.prepare_ask(
                ctx, record=record, revision=candidate, ask=given["ask"], message=str(given.get("message") or ""),
                attach=list(given.get("attach") or []), reviewer_effort=str(given.get("reviewer_effort") or ""),
                reason=str(given.get("reason") or ""),
                state_root=state_root, task_id=task_id, legacy=legacy)
        except plan_ask.PlanAskRefused as exc:
            if owed:
                exc.text = " ".join([exc.text.replace("Nothing was written.", _NOT_ASKED), *notes])
            if exc.attempt is None:
                return _refuse(ctx, exc.code, exc.text)
            return _refuse_unroutable(ctx, exc, revision_fields=revision_fields, body=body, body_note=body_note,
                                      state_root=state_root, task_id=task_id)
        except Exception as exc:
            log.error("plan_task ask preparation failed: %s", exc, exc_info=True)
            return _refuse(ctx, "TOOL_ERROR", " ".join([f"ERROR: PLAN_ASK_FAILED: {exc}. {_NOT_ASKED}", *notes]))
    created = False
    if revision_fields is not None:
        try:
            record, latest, created = plan_record.append_revision(state_root, task_id, revision_fields, body=body, body_note=body_note)
        except (plan_record.PlanRecordInvalid, OSError, ValueError) as exc:
            unsent = ["The new ask was not recorded and nobody was called."] if asks else []
            return _refuse(ctx, "TOOL_ERROR", " ".join([f"ERROR: PLAN_RECORD_WRITE_FAILED: {exc}.", *unsent, *notes]))
        if created:
            plan_ask._progress(ctx, f"📐 Plan: revision {latest.get('n')} recorded" + (" (body plan)" if body else "") + ".")
            notes.append(f"Revision {latest.get('n')} recorded" + (f" — {body_note}" if body_note else "") + ".")
        else:
            notes.append(f"Identical content: revision {latest.get('n')} stands, nothing new was recorded.")
        plan_ask._reference(ctx, task_id, record, state_root)
    effect = "write+ask" if (writes and asks) else "ask" if asks else "write" if writes else "read"
    ask_record = ""
    if prepared is not None:
        record, ask_record = plan_ask.dispatch_ask(ctx, prepared, revision=latest, state_root=state_root, task_id=task_id,
                                                   deferred=deferred)
        record = plan_ask.settlement_view(record, deferred)
        notes.append(_ask_summary(prepared, record, ask_record))
    if effect == "read":
        record, _settled, gaps, unrecorded = _collect_owed_replies(ctx, record, deferred, state_root=state_root, task_id=task_id,
                                                                   decide_claim=True)
        try:
            legacy = collect_legacy_contributions(ctx, legacy, state_root=state_root, task_id=task_id)
        except Exception as exc:
            log.warning("plan_task read: the earlier plan review's wave could not be collected", exc_info=True)
            gaps.append(f"the earlier plan review's wave ({type(exc).__name__})")
        notes += _collection_gaps(gaps, unrecorded)
    return _publish(ctx, record, effect=effect, notes=notes, legacy=legacy, legacy_error=legacy_error,
                    ask_id=prepared.ask_id if prepared is not None else None, ask_record=ask_record)


def _continue(ctx: ToolContext, record: Mapping[str, Any], selections: Any, *, state_root: Any, task_id: str) -> str:
    """The explicit continuation of stopped session participants inside their own ask (``plan_ask.continue_participants``)."""
    from ouroboros.review_continuation import ContinuationRefused

    try:
        outcome = plan_ask.continue_participants(ctx, record, selections, state_root=state_root, task_id=task_id)
    except ContinuationRefused as exc:  # refused before any choice, or recorded with nothing sent (its repeat sends it)
        # A recorded choice names its ask's address, as a continuation does: whether a chosen seat was carried toward a
        # send is that ask's plan record's to prove at the finish (task_finalization), never this refusal's words.
        return _refuse(ctx, "TOOL_ERROR" if exc.recorded else "TOOL_ARG_ERROR",
                       f"ERROR: PLAN_CONTINUATION_{'UNSENT' if exc.recorded else 'REFUSED'}: "
                       + json.dumps(exc.payload(), ensure_ascii=False, default=str) + " " + exc.consequence(),
                       meta={**getattr(exc, "plan_ask", {}), "operation_outcome": "unknown"} if exc.recorded else None)
    except (plan_record.PlanRecordInvalid, ValueError, OSError):
        log.warning("plan continuation evidence unavailable", exc_info=True)
        return _refuse(ctx, "TOOL_ERROR", "ERROR: PLAN_CONTINUATION_FAILED: the recorded continuation could not be read. "
                       "Read plan_task before deciding on another ask.")
    ask_id, ask_record = outcome["ask_id"], outcome["record_id"]
    by_seat = {p["seat_id"]: p for p in _own_ask(outcome["record"], ask_id, ask_record).get("participants") or ()}
    unknown, awaiting, refused, held, deferred, live = [], [], [], [], [], []
    for item in outcome["continued"]:
        participant = by_seat.get(item["seat_id"], {})
        if participant.get("operation_id") != item["operation_id"]:
            participant = next((p for p in participant.get("prior_operations") or ()
                                if p.get("operation_id") == item["operation_id"]), {})
        if participant.get("status") == "not_dispatched" and participant.get("continuation_return_lost"):
            refused.append(item["seat_id"])  # a definite refusal is not necessarily a POST never attempted
        elif participant.get("status") == "failed" and (
                (participant.get("failure_details") or {}).get("claim_resolution") or {}
        ).get("status") in {"refused", "turn_sealed"}:
            refused.append(item["seat_id"])
        elif item["window_spent"] or item["not_sent"]:
            continue
        elif not participant or (participant.get("status") == "pending" and participant.get("unresolved")):
            unknown.append(item["seat_id"])
        elif participant.get("settlement_deferred"):
            deferred.append(item["seat_id"])
        elif plan_record.recorded_send_hold(participant):
            held.append(item["seat_id"])
        elif plan_record.awaits_dispatch(participant):
            awaiting.append(item["seat_id"])
        elif participant.get("status") == "not_dispatched":
            refused.append(item["seat_id"])
        elif participant.get("status") == "pending":
            live.append(item["seat_id"])
    names = ", ".join(f"{item['seat_id']} as {item['operation_id']}" + (" (rejoined)" if item["rejoined"] else "")
                      for item in outcome["continued"] if not (item["window_spent"] or item["not_sent"]
                                                               or item["seat_id"] in unknown + awaiting + refused + held + deferred))
    spent = ", ".join(item["seat_id"] for item in outcome["continued"] if item["window_spent"])
    unsent = ", ".join(item["seat_id"] for item in outcome["continued"] if item["not_sent"] and item["seat_id"] not in refused)
    notes = [f"Continued in ask {ask_id}: {names}. Same ask, revision and seat."] if names else []
    if live:
        notes.append(f"Started, reply not collected yet: {', '.join(live)}. Read plan_task() for the reply.")
    if deferred:
        notes.append(_deferred_summary(deferred))
    notes += [f"Not sent in ask {outcome['ask_id']}: {spent}. The original review window ended first; no reply will arrive."] if spent else []
    notes += [f"Not sent in ask {outcome['ask_id']}: {unsent}. Its start was recorded by a call that never sent it; continue it "
              "again from the offer below to start it within what remains of the original window."] if unsent else []
    if refused:
        notes.append(f"No reviewer started in ask {ask_id}: {', '.join(refused)}. See the recorded refusal below.")
    if held:
        notes.append(f"Recorded hold before sending in ask {ask_id}: {', '.join(held)}. See the same choice below.")
    for seats, action in ((awaiting, "Awaiting dispatch confirmation"), (unknown, "Continuation outcome unknown")):
        if seats:
            notes.append(f"{action} in ask {ask_id}: {', '.join(seats)}. Read plan_task to collect any reply; "
                         "a new ask to these participants may pay twice.")
    return _publish(ctx, outcome["record"], effect="continue", notes=notes, ask_id=ask_id, ask_record=ask_record,
                    operation_unknown=bool(unknown or awaiting or held))  # a recorded hold does not prove a later handoff


def _refuse_unroutable(ctx: ToolContext, exc: Any, *, revision_fields: Optional[Dict[str, Any]], body: bool, body_note: str,
                       state_root: Any, task_id: str) -> str:
    """The one refusal that leaves a fact: the mind asked and NO named route could take the
    ask. The revision the call carried is recorded first (the plan exists), then the typed
    attempt (nobody called, nothing held; before any revision, the reading's attempt)."""
    written = ""
    revision = plan_record.latest_revision(plan_record.load_plan_record(state_root, task_id))
    try:
        if revision_fields is not None:
            record, revision, created = plan_record.append_revision(state_root, task_id, revision_fields, body=body, body_note=body_note)
            written = f" Revision {revision.get('n')} {'was recorded' if created else 'stands (identical content)'}."
            if created:
                plan_ask._progress(ctx, f"📐 Plan: revision {revision.get('n')} recorded" + (" (body plan)" if body else "") + ".")
        record = plan_record.append_attempt(state_root, task_id, {**exc.attempt, "revision": (revision or {}).get("n")})
    except (plan_record.PlanRecordInvalid, OSError, ValueError) as err:
        return _refuse(ctx, "TOOL_ERROR", f"ERROR: PLAN_RECORD_WRITE_FAILED: {err}. {exc.text}{written}")
    plan_ask._progress(ctx, f"📐 Plan: ask on {plan_record.ask_subject((revision or {}).get('n'))} reached nobody — "
                            + "; ".join(f"{sid}: {why}" for sid, why in (exc.attempt.get("not_sendable") or {}).items()) + ".")
    plan_ask._reference(ctx, task_id, record, state_root)
    return _refuse(ctx, exc.code, exc.text + written + " The attempt is on the plan record (asked, no route): a planning "
                   "obligation reads it as attempted — disclosed in your final answer, not held. Ask again when a route is available.")


def _own_ask(record: Mapping[str, Any], ask_id: str, record_id: str) -> Dict[str, Any]:
    """The row of the ask this call dispatched or continued: its number AND its ledger record id. After a lost record a
    later ask reuses the number (``plan_record.same_dispatch``); a row matching the number alone is another dispatch."""
    return next((row for row in record.get("asks") or () if row.get("ask_id") == ask_id
                 and str(row.get("record_id") or "") == record_id), {})


def _deferred_summary(seats: List[str]) -> str:
    return (f"Returned; Plan settlement deferred: {', '.join(seats)}. "
            "Read plan_task() to collect the saved outcome at $0; do not send it again.")


def _ask_summary(prepared: Any, record: Mapping[str, Any], record_id: str) -> str:
    ask = _own_ask(record, prepared.ask_id, record_id)
    if not ask:
        return (f"Ask {prepared.ask_id}: dispatch outcome unknown — the plan record no longer holds it (ledger record {record_id}), "
                f"so its replies cannot be shown here; any ask {prepared.ask_id} below is another dispatch. A new ask may pay twice.")
    rows = ask.get("participants") or []
    awaiting = [p["seat_id"] for p in rows if plan_record.awaits_dispatch(p) and not plan_record.recorded_send_hold(p)]
    sent = [p for p in rows if p.get("dispatched") and not (plan_record.awaits_dispatch(p) or p.get("unresolved"))]
    skipped = [p for p in rows if p.get("status") == "not_dispatched"]
    heading = "sent to " if sent and all(p.get("status") in {"answered", "unparseable"} for p in sent) else "participants: "
    lines = [f"Ask {prepared.ask_id} on {plan_record.ask_subject(ask.get('revision'))}: {heading}"
             + (", ".join(plan_reply_name(p) + (" [added by you — its objections never hold]" if not p.get("owner_marked") else "")
                          + (" [continued]" if p.get("continued") else "") for p in sent) or "no confirmed sends")
             + ("; not sent: " + "; ".join(f"{plan_reply_name(p)} — {p.get('not_dispatched_reason') or p.get('error') or 'not sendable'}"
                                             for p in skipped) if skipped else "")
             + "."]
    evidence = plan_record.ask_evidence(ask)
    if evidence["items"]:
        counts, total = evidence["counts"], len(evidence["items"])
        lines.append("Evidence prepared for the participants: " + ", ".join(
            [f"{counts['whole']} of {total} attached whole"] + [f"{counts[state]} {words}" for state, words in (
                ("part", "in part"), ("attached_unknown", "attached, completeness not recorded"),
                ("not_attached", "not attached"), ("unknown", "not recorded")) if counts[state]])
            + "; the ask below lists each locator and every reason.")
    unknown = [p for p in rows if p.get("status") == "pending" and p.get("unresolved")]
    running = [p["seat_id"] for p in sent if p.get("status") == "pending" and not p.get("settlement_deferred")]
    if deferred := [p["seat_id"] for p in rows if p.get("settlement_deferred")]:
        lines.append(_deferred_summary(deferred))
    if unknown:
        lines.append(f"Dispatch outcome unknown for {', '.join(p['seat_id'] for p in unknown)} ({unknown[0].get('error')}): "
                     "a reply may still arrive through custody; a new ask to them may pay twice.")
    if awaiting:
        lines.append(f"Awaiting dispatch confirmation: {', '.join(awaiting)}.")
    if running:
        lines.append(f"Started, reply not collected yet: {', '.join(running)}.")
    if awaiting or running:
        lines.append("While this process lives, answers reach you at your next step; after a restart plan_task() or the next "
                     "ask collects them free; a pending ask holds no ending; a reply after the task ends is kept in its plan "
                     "record and shows as late feedback in this room when the room is known.")
    return "\n".join(lines)


# ------------------------------------------------------------------ rendering

def _decision(ctx: ToolContext, record: Mapping[str, Any], legacy: Optional[Mapping[str, Any]] = None, *,
              unreadable: bool = False) -> Dict[str, Any]:
    from ouroboros.tools.review_helpers import cyber_review_authority

    return plan_record.gate_projection(record, cyber_pro=cyber_review_authority(), legacy=legacy, unreadable=unreadable)


def _render_done_when(rows: List[Mapping[str, Any]]) -> str:
    if not rows:
        return "  (none stated yet)"
    return "\n".join(f"  - {r.get('id')}: {r.get('claim')}" + (f" — shown by: {r.get('support')}" if r.get("support") else "")
                     for r in rows)


_NO_REVISION = ("No plan revision is recorded. Ask the council to read the request, or write a plan: goal, done_when, "
                "affected_paths ([] for no files), plan.")


def _room_facts(participant: Mapping[str, Any]) -> str:
    """What the own room reached this seat, each fact apart: rows delivered inline, what file reads covered of the
    exact snapshot. Neither says what it understood, and 0 file characters never means it saw no room. The rows were
    counted before any send: a seat never sent was delivered none, and a pending outcome says the delivery may not have
    gone. A stored row with no provenance or measured status (an older projector's paged brief or blank 0 of N) measured
    nothing of the room."""
    inline, read, facts = participant.get("room_delivery"), participant.get("room_read_coverage"), []
    if isinstance(inline, Mapping) and participant.get("status") != "not_dispatched":
        facts.append(f"{inline.get('conversation_inline_rows', 0)} of {inline.get('conversation_rows', 0)} conversation rows inline"
                     + (", counted for a delivery that may not have been sent"
                        if participant.get("status") == "pending" else ""))
    if isinstance(read, Mapping) and read.get("provenance") and read.get("status") in {"complete", "incomplete"}:
        facts.append(f"file reads covered {read.get('covered_chars', 0)} of {read.get('complete_chars', 0)} chars ({read['provenance']})")
    return f" [room: {'; '.join(facts)}]" if facts else ""


def _books_facts(participant: Mapping[str, Any]) -> str:
    """The parts of the reference books chosen for this plan that this seat's window had no room for."""
    lacking = participant.get("books_left_out")
    return f" [did not get, for room: {'; '.join(lacking)}]" if lacking else ""


_EVIDENCE_GROUPS = ((("whole", "part", "attached_unknown"), "evidence attached (prepared for the participants)"),
                    (("not_attached",), "evidence not attached"),
                    (("unknown",), "evidence declared, whether it attached not recorded"))


def _evidence_lines(ask: Mapping[str, Any]) -> List[str]:
    """One ask's evidence under it (``plan_record.ask_evidence``): what attached, whole or in part, apart from what
    did not, each locator with every reason recorded for it (a cut, a repeat or a history gap stays beside content
    that attached). A field an older ask did not record reads as not recorded, never as nothing."""
    evidence = plan_record.ask_evidence(ask)
    items, recorded = evidence["items"], evidence["recorded"]
    if not items:
        return [] if recorded["attach"] or (recorded["attached"] and recorded["omissions"]) else ["  evidence: not recorded for this ask"]

    def named(item: Mapping[str, Any]) -> str:
        facts = ({"part": ["in part"], "attached_unknown": ["completeness not recorded"]}.get(item["state"], [])) + (
            [f"source {item['bytes']} bytes"] if item.get("bytes") is not None else []) + list(item["reasons"])
        return str(item["locator"]) + (f" ({'; '.join(facts)})" if facts else "")

    lines = [f"  {label}: " + "; ".join(named(item) for item in items if item["state"] in states)
             for states, label in _EVIDENCE_GROUPS if any(item["state"] in states for item in items)]
    if not recorded["omissions"]:
        lines.append("  evidence cuts and absences: not recorded for this ask")
    hint = plan_packet.omission_hint(ask.get("omissions") or [])
    return lines + ([f"  {hint}"] if hint else [])


def render_record(record: Mapping[str, Any], decision: Mapping[str, Any], legacy: Optional[Mapping[str, Any]] = None,
                  legacy_error: Optional[Mapping[str, str]] = None) -> str:
    """The read view as text: current revision (a reading's asks before it), council, open objections, gate facts."""
    view = plan_record.read_view(record, legacy)
    revision = view.get("revision")
    if revision is None and not view["asks"] and not view.get("attempts"):
        imported = [o for o in (decision.get("open_objections") or []) if o.get("legacy")]
        lead = _NO_REVISION
        if imported:
            lead += ("\n\nImported from this task's previous plan review (still open until their raisers withdraw them):\n- "
                     + "\n- ".join(f"{o['seat_id']} / {o['id']}: {o.get('text')}" for o in imported))
        return lead
    if revision is None:  # the council was asked to read the request before any plan
        lines = [_NO_REVISION, ""]
    else:
        lines = [f"# Plan — revision {revision.get('n')} of {view['revisions']}"
                 + (" (body plan: " + str(revision.get("body_note") or "changes Ouroboros's own body") + ")" if revision.get("body") else "")]
        lines += [f"goal: {revision.get('goal') or '(none)'}", "done_when:", _render_done_when(revision.get("done_when") or []),
                  f"affected_paths: {json.dumps(revision.get('affected_paths') or [], ensure_ascii=False)}",
                  "plan:", (str(revision.get("plan") or "").strip() or "(no prose)")
                  + ("" if revision.get("plan_inline", True) else "  [prose moved to its exact source: " + str((revision.get("text_ref") or {}).get("path") or "") + "]"),
                  ""]
    lines.append("## Council")
    if not view["asks"] and revision is not None:
        lines.append("No ask yet — nobody has seen this plan. plan_task(ask='council', message=...) sends it.")
    for ask, stored in zip(view["asks"], record.get("asks") or []):
        parts = []
        for p in ask["participants"]:
            tag = p["status"] + (f" (not taken — {'; '.join(p['ignored_items'])})" if p.get("ignored_items") else "")
            if p["status"] == "not_dispatched":
                tag = f"not sent — {p.get('not_dispatched_reason') or 'not sendable'}"
            elif p["status"] == "failed":
                tag = plan_packet.failure_tag(p)
            elif p["status"] == "unparseable":
                tag = "unparseable" + (f" — {p.get('parse_error')}" if p.get("parse_error") else "")
            elif p["status"] == "pending" and p.get("unresolved"):
                tag = ("pending — outcome unknown" + (f" ({p['error']})" if p.get("error") else "")
                       + "; a reply may still arrive, and a new ask to it may pay twice")
            elif p.get(plan_record.HELD_BEFORE_SEND):
                cause, prior = p.get("failure_code"), p.get("repeats_choice")
                choice = ("plan_task(continue_seats=" + json.dumps([{"seat_id": p["seat_id"], "operation_id": prior}]) + ")"
                          if prior else "the same continue_seats selection")
                tag = ("pending — earlier attempt held before sending" + (f" ({cause})" if cause else "")
                       + f"; if still held, repeat {choice} once allowed.")
            elif p.get("awaits_dispatch"):
                tag = "pending — dispatch not confirmed" + (f" ({p['error']})" if p.get("error") else "")
            elif p.get("settlement_deferred"):
                tag = "returned — settlement deferred; plan_task() collects at $0"
            elif p["status"] == "pending":  # its run is known; the collector does not say which of the two it met
                tag = "pending — started; no finished reply read yet: still working, or its engine could not be read"
            tag += (p.get("earlier_report_hint") or "") + ("; the work under review wrote to it meanwhile" if p.get("author_wrote_to_it") else "")
            parts.append(f"{plan_reply_name(p)}{'' if p.get('owner_marked') else ' [added]'}: {tag}{_room_facts(p)}{_books_facts(p)}")
        lines.append(f"- ask {ask['ask_id']} on {plan_record.ask_subject(ask['revision'])}"
                     + (f" — «{ask['message']}»" if ask.get("message") else "") + ": " + "; ".join(parts))
        lines.extend(_evidence_lines(stored))
        if ask["revision"] is None:  # a reading's listed objections are advice: they never enter the fold
            points = [f"{p.get('seat_id')}/{item.get('id')}: {item.get('text')}" for p in stored.get("participants") or []
                      if isinstance(p.get("reply"), dict) for item in p["reply"].get("objections") or []]
            if points:
                lines.append("  listed as objections in this reading — advice, never a standing objection: " + "; ".join(points))
    for attempt in view.get("attempts") or []:  # asks no route could take: nobody was called, nothing holds
        lines.append(f"- attempt at {attempt.get('ts')} on {plan_record.ask_subject(attempt.get('revision'))}: no route — "
                     + "; ".join(f"{sid}: {why}" for sid, why in (attempt.get("not_sendable") or {}).items()) + " (nobody was called)")
    seen = [f"{sid}: {'saw' if v['last_seen_ask'] == v['last_answered_ask'] else 'was offered'} {plan_record.ask_subject(v['last_seen_revision'])}"
            + (f", last answered in ask {v['last_answered_ask']}" if v["last_answered_ask"] else ", never answered")
            for sid, v in view["participants"].items() if v.get("last_seen_ask")]
    if seen:
        lines.append("participant history: " + "; ".join(seen))
    lines.append("")
    lines.append("## Open objections")
    open_rows = decision.get("open_objections") or []
    if not open_rows:
        lines.append("none")
    for row in open_rows:
        flags = ["owner-marked reviewer" if row.get("owner_marked") else "added participant"]
        if row.get("not_adjudicated"):
            flags.append("NOT ADJUDICATED in its raiser's last reply")
        if row.get("legacy"):
            flags.append("imported from the previous plan review")
        lines.append(f"- {row['seat_id']} / {row['id']} (ask {row.get('ask_id')}, {plan_record.ask_subject(row.get('revision'))}) "
                     f"[{'; '.join(flags)}]: {row.get('text')}")
    lines.append("Only the participant who raised an objection can withdraw it: ask it again (ask=[its id]) after you revise or answer it.")
    withdrawn = view.get("withdrawn") or []
    if withdrawn:
        lines.append("withdrawn: " + "; ".join(f"{w['seat_id']}/{w['id']} in ask {w['withdrawn_in']} — {w.get('why') or ''}" for w in withdrawn))
    if view.get("unknown_withdrawals"):
        lines.append("ignored withdrawals of objections the seat never raised: "
                     + "; ".join(f"{w['seat_id']}/{w['id']} in ask {w['ask_id']}" for w in view["unknown_withdrawals"]))
    contributions = [(sid, v) for sid, v in view["participants"].items() if v["latest_prose"] or not v["prose_inline"]]
    if contributions:
        lines.append("")
        lines.append("## Latest contributions")
        for sid, v in contributions:
            prose = v["latest_prose"]
            if not v["prose_inline"]:  # the index moved it out: its address, never a read of it
                path = ((v["reply_ref"] or {}).get("ref") or {}).get("path")
                prose = f"[ask {v['last_answered_ask']}: prose moved " + (
                    f"to its exact source: read_file(root='artifact_store', path='{path}')]" if path else "out; no source was retained]")
            lines.append(f"### {sid}\n{prose}")
    legacy_rows = (legacy or {}).get("legacy_contributions") or []
    if legacy_rows:  # read-only history from the earlier plan review's wave: never approval of this revision
        from ouroboros.utils import truncate_review_artifact

        lines.append("")
        lines.append("## Legacy contributions (history; not approval of the current revision)")
        for row in legacy_rows:
            lines.append(f"### {row['seat_id']} ({row.get('model') or '?'}) — answered the earlier plan review; read back from its retained source\n"
                         + truncate_review_artifact(str(row.get("text") or ""), limit=6000))
    collection = (legacy or {}).get("legacy_wave_collection") or {}
    if collection.get("owed") or collection.get("unknown") or collection.get("failed"):
        lines.append("")
        lines.append("legacy wave " + str(collection.get("fingerprint") or "")[:12] + ": "
                     + "; ".join(f"{name}: {', '.join(collection[name])}" for name in ("owed", "unknown", "failed") if collection.get(name)))
    lines.append("")
    lines.append("## Gate")
    status = str(decision.get("status") or "")
    if status == "unreadable":  # the same fact the finalization gate reads (I-17): engaged, not absent
        lines.append("HELD: this task's earlier plan-review state cannot be read"
                     + (f" ({(legacy_error or {}).get('error')})" if (legacy_error or {}).get("error") else "")
                     + ", so the gate holds until it can; finish_task(action='stop') ends honestly with unfinished work.")
    elif status == "objections_open":
        lines.append("Open objections are disclosed in your final answer; nothing holds it.")
    elif status == "awaiting":
        lines.append(f"Plan replies not yet linked for ask(s) {', '.join(decision.get('pending_asks') or view['pending_asks'])}; silence never holds."
                     + (f" The dispatch outcome of ask(s) {', '.join(decision['unknown_outcome'])} is unknown: the substrate held the "
                        "seats when the host lost track, so a reply may still arrive and a new ask to them may pay twice."
                        if decision.get("unknown_outcome") else ""))
    else:
        lines.append("Nothing holds your final answer.")
    return "\n".join(lines)


def _publish(ctx: ToolContext, record: Mapping[str, Any], *, effect: str, notes: List[str],
             legacy: Optional[Dict[str, Any]] = None, legacy_error: Optional[Dict[str, str]] = None,
             ask_id: str | None = None, ask_record: str = "", operation_unknown: bool | None = None) -> str:
    state_root, task_id = plan_ask.state_location(ctx)
    if legacy is None:
        legacy, legacy_error = plan_record.legacy_facts(state_root, task_id)
    legacy_error = dict(legacy_error or {})
    # An earlier-schema state that cannot be read holds the finalization gate (owner_hurry._plan_facts);
    # the tool's read says the same, never "nothing holds".
    decision = _decision(ctx, record, legacy, unreadable=legacy_error.get("source") == "plan_review_state")
    text = ("\n".join(notes) + "\n\n" if notes else "") + render_record(record, decision, legacy, legacy_error)
    checked = plan_ask.continuation_offers(ctx, state_root, task_id, record)
    if offers := checked["continuable_seats"]:  # a stopped session participant continues only by explicit choice
        text += ("\n\nContinuable stopped participants (plan_task(continue_seats=[{seat_id, operation_id}])): "
                 + json.dumps(offers, ensure_ascii=False, default=str))
    if gaps := checked["continuation_unavailable"]:
        text += "\n\nReviewer continuation unavailable: " + json.dumps(gaps, ensure_ascii=False, default=str)
    latest = plan_record.latest_revision(record)
    meta = {
        "plan_effect": effect,
        "plan_revision": int(latest.get("n") or 0) if latest else 0,
        "plan_open_objections": len(decision.get("open_objections") or []),
        "plan_pending_asks": len(decision.get("pending_asks") or []),
    }
    if deferred := sum(bool(p.get("settlement_deferred")) for a in record.get("asks") or () for p in a.get("participants") or ()):
        meta["plan_settlement_deferred"] = deferred  # a known physical return and an unlinked reply are different facts
    if ask_id is not None:
        ask = _own_ask(record, ask_id, ask_record)
        # A rejoined choice concerns only its selected operations, not other seats of the same ask.
        if operation_unknown is None:
            operation_unknown = not ask or any(plan_record.awaits_dispatch(p) or (p.get("status") == "pending" and p.get("unresolved"))
                                               for p in ask.get("participants") or ())
        # The ask's ledger record id, made before it was recorded and sent: the small address under which the plan
        # record at the finish proves an unknown outcome (task_finalization), never a copied list of operations. It is
        # this call's own pair, never a later ask's reusing the number: with its row gone the outcome stays unknown.
        meta.update(plan_ask_id=ask_id, plan_ask_record=ask_record,
                    operation_outcome="unknown" if not ask or operation_unknown else "completed")
    return _publish_tool_result(ctx, ToolResult(status="ok", code="OK", text=text, meta=meta))


# The retired form reaches the handler through the registry's hidden-legacy seam so the
# refusal can name the new form; the model-visible schema never lists these keys.
setattr(_handle_plan_task, "_hidden_legacy_params", tuple(sorted(RETIRED_FIELDS)))
