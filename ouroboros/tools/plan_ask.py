"""The paid act of ``plan_task``: one ask to the council over the plan record.

Composition (ARCHITECTURE §6.5): the council uses the review pool (Main for a valid empty pool). Outside Cyber Pro a
body plan's first ask needs a counted seat and a reason to narrow. Named enabled non-pool rows advise; their
objections never hold. Scheduled children are not catalog rows. Each participant receives its own host-built
delivery (``plan_packet``; what it is told is selected by ``plan_delivery``): the
stable part, the objective with its author, the owner's verbatim words and room
snapshot, the plan whole or as the delta since the revision it last answered about
(before any revision no plan: a reading of the request, whose replies move no
objection), everything said in the council since the ask it last answered in plus the
peer replies to earlier asks missing from that delivery, its own open
objections, the mind's message, the attachments. Continuation is per participant: a
packet seat continues its own exact transcript, a session seat the thread chosen before
its delivery is built (``next_turn_thread``), and "last answered" counts in that
conversation alone; a changed roster elsewhere resets nobody.

Dispatch goes through the existing review substrate (``run_plan_review_slots``)
with release at the dispatch barrier; replies settle into the plan record from the
custody hook (``settle_released_reply``), the exact texts and costs into one
review-ledger record per ask (``plan_intention_ledger``: ``surface="intention"``, a
narrow adapter that never asks the change/coupling reducer for a verdict), and the
last settlement wakes the task mailbox. A seat whose process died before settling is
recovered later from its retained operation (``collect_pending``), never resent. Every
refusal before the dispatch writes nothing and engages no gate, except an ask that NO
named route could take: it leaves a typed attempt fact (nobody called, nothing held) so
the record reads "asked, but no route" instead of "never asked".
"""

from __future__ import annotations

import copy
import json
import logging
import pathlib
from dataclasses import asdict, dataclass, field, is_dataclass, replace
from typing import Any, Callable, Dict, List, Mapping, Optional

from ouroboros import plan_record
from ouroboros.plan_intention_ledger import (
    LedgerRevisionRefused,
    PlanReplySourceUnavailable,
    can_recover_initial_refusal,
    continuation_offers,
    held_choice_handoff,
    lost_continuation_facts,
    plan_roster_rows,
    producer_answer,
    recorded_answer,
    recorded_intention_seats,
    recorded_refusal_facts,
    settle_ledger_seat,
    settle_owed_seat,
    write_intention_record,
)
from ouroboros.review_execution_projection import plan_reply_name, requested_slot_tier
from ouroboros.review_wave import review_task_context
from ouroboros.tools import plan_body_pack, plan_delivery, plan_packet
from ouroboros.tools.plan_review_runtime import (
    PLAN_CALL_READ_ERRORS,
    PLAN_REVIEW_MAX_TOKENS,
    PLAN_REVIEW_SLOT_TIMEOUT_SEC,
    _governance_text,
    _plan_row_from_actor,
    _session_task_text,
    checkpoint_participant,
    collect_plan_participant,
    effective_plan_slots,
    packet_input_limits,
    plan_deadline_skip,
    plan_fanout_inputs,
    plan_participant_observation,
    plan_payload_roots,
    plan_review_slots,
    plan_wave_budget_gate,
    run_plan_review_slots,
    slot_is_session,
    slot_retrieves,
)
from ouroboros.utils import utc_now_iso

log = logging.getLogger(__name__)


class PlanAskRefused(Exception):
    """A typed $0 refusal; ``code`` is a tool-result code, ``attempt`` the one fact (asked, no route) the handler records."""

    def __init__(self, code: str, text: str, attempt: Optional[Dict[str, Any]] = None):
        super().__init__(text)
        self.attempt = attempt
        self.code, self.text = code, text


@dataclass
class Participant:
    slot: Any
    owner_marked: bool
    host_added: bool = False

    @property
    def seat_id(self) -> str:
        return str(self.slot.slot_id)


# ------------------------------------------------------------------ roots and body

def planning_roots(ctx: Any) -> tuple[pathlib.Path, pathlib.Path]:
    """``(system_root, active_root)``; a ValueError is the caller's typed refusal. ``review_repo_dirs_for``
    with the task's own folder first: a task's explicit workspace or its room's selected folder (as
    ``active_repo_dir_for`` resolves it) stays the subject when ``prepare_self_change`` binds a separate
    candidate: relative paths, attachments and retrieving seats keep reading it, an unavailable one is
    refused, never replaced, and the candidate's checkout is not required; native seats READ the candidate
    beside it at the address ``prepare_ask`` freezes in the request (``policy["native_candidate_root"]``,
    #2431). Without such a folder a bound candidate is the subject."""
    from ouroboros.review_substrate import review_repo_dirs_for

    return review_repo_dirs_for(ctx, task_folder_first=True)


def state_location(ctx: Any) -> tuple[pathlib.Path, str]:
    root = pathlib.Path(str(getattr(ctx, "budget_drive_root", "") or ctx.drive_root))
    task_id = str(getattr(ctx, "task_id", "") or "").strip()
    if not task_id:
        raise ValueError("PLAN_TASK_ID_REQUIRED: a plan record belongs to a real task")
    return root, task_id


def _declared_body_repository(ctx: Any, paths: List[str], base: pathlib.Path, *, inside: Optional[pathlib.Path], skip: set,
                              seen: set, probe_cache: dict, payload_roots: list, system_root: pathlib.Path) -> Optional[pathlib.Path]:
    """The first declared path's own Git repository the body predicate recognizes. Relative locators resolve against
    ``base``; with ``inside``, path and repository lie under it; each is judged once (``seen``), never one in ``skip``."""
    from ouroboros.review_body_fact import BODY_TRUE, body_fact, repository_root
    from ouroboros.tools.plan_evidence import _split_selector
    from ouroboros.tools.plan_spec import _is_path_locator, _resolve_locator_path, resolve_constitutional

    for locator in (str(raw or "").strip() for raw in paths):
        resolved = _resolve_locator_path(_split_selector(locator)[0], base)[0] if _is_path_locator(locator) else None
        if resolved is None or (inside is not None and not resolved.is_relative_to(inside)):
            continue
        own = repository_root(resolved, probe_cache=probe_cache)
        if own is None or own in skip or own in seen or (inside is not None and not own.is_relative_to(inside)):
            continue
        if resolve_constitutional(active_root=base, system_repo_root=own, affected_paths=[str(resolved)], evidence=(),
                                  payload_roots=payload_roots)[0]:  # an exempt skill payload stays data
            seen.add(own)
            if body_fact(own, system_repo=system_root, data_dir=ctx.drive_root).body == BODY_TRUE:
                return own
    return None


def plan_is_body(ctx: Any, affected_paths: List[str], *, system_root: pathlib.Path, active_root: pathlib.Path) -> tuple[bool, str]:
    """Body plan = the declared paths change the installed body (``resolve_constitutional``) or a
    recognized body copy (``review_body_fact``): the active root or a bound candidate in any spelling,
    a repository nested in either, or a declared path's own repository wherever it lies (#2918); or
    own-body research the task declared (``context_requires_self_body_docs`` with a recognized body source)."""
    from ouroboros import body_candidate
    from ouroboros.review_body_fact import BODY_TRUE, body_fact
    from ouroboros.tools import plan_spec

    payload_roots = plan_payload_roots(ctx, list(affected_paths))
    constitutional, note = plan_spec.resolve_constitutional(
        active_root=active_root, system_repo_root=system_root, affected_paths=affected_paths, evidence=(), payload_roots=payload_roots)
    if constitutional:
        return True, note
    copies = [pathlib.Path(active_root)]
    if body_candidate.is_bound(ctx):
        copies.append(pathlib.Path(body_candidate.descriptor(ctx)["path"]).resolve(strict=False))
    judging = dict(seen=set(), probe_cache={}, payload_roots=payload_roots, system_root=system_root)  # this call only
    for root in dict.fromkeys(copies):
        if not affected_paths or root == pathlib.Path(system_root):
            continue
        under_root, _ = plan_spec.resolve_constitutional(
            active_root=active_root, system_repo_root=root, affected_paths=affected_paths, evidence=(), payload_roots=payload_roots)
        if under_root and body_fact(root, system_repo=system_root, data_dir=ctx.drive_root).body == BODY_TRUE:
            return True, f"body: the declared paths change a recognized copy of Ouroboros's own body ({root})"
        # A workspace can hold a separately cloned repository: Git, never the folder, names each declared path's own.
        inside = root.resolve(strict=False)
        nested = _declared_body_repository(ctx, affected_paths, root, inside=inside, skip={inside}, **judging)
        if nested is not None:
            return True, f"body: the declared paths change a recognized nested copy of Ouroboros's own body ({nested})"
    # Then wherever a path lies (a sibling worktree or clone, #2918): its own repository decides, no root or read moves.
    judged = {pathlib.Path(path).resolve(strict=False) for path in (*copies, system_root)}
    own = _declared_body_repository(ctx, affected_paths, pathlib.Path(active_root), inside=None, skip=judged, **judging)
    if own is not None:
        return True, f"body: the declared paths change a recognized copy of Ouroboros's own body ({own})"
    if not affected_paths:
        from ouroboros.context_input_selection import _explicit_self_body_docs_flag
        from ouroboros.context_layout import task_design_source

        metadata = getattr(ctx, "task_metadata", {})
        task = dict(metadata) if isinstance(metadata, Mapping) else {}
        task["task_contract"] = getattr(ctx, "task_contract", {})
        if _explicit_self_body_docs_flag(task) is True and task_design_source(ctx, task) is not None:
            return True, "body: own-body research the task declared (context_requires_self_body_docs) with a recognized body source"
    return False, note


# ------------------------------------------------------------------ participants

def _pool_slots(reviewer_effort: str) -> List[Any]:
    try:
        return list(plan_review_slots(default_effort=str(reviewer_effort or "")))
    except ValueError as exc:
        raise PlanAskRefused("CAPABILITY_UNAVAILABLE",
                             f"ERROR: PLAN_ASK_REVIEW_POOL_INVALID: the review pool cannot be read — {exc}. "
                             "Fix the Reviewer rows on the Agents tab in Settings. Nothing was written.") from exc


def resolve_participants(ask: Any, *, first_body_ask: bool, reviewer_effort: str = "",
                         reason: str = "") -> tuple[List[Participant], Dict[str, Any]]:
    """Use the shared composer; the first own-body ask keeps the counted floor."""
    from ouroboros.reviewer_slot_config import PanelCompositionError, compose_review_panel

    try:
        panel = compose_review_panel(() if ask == "council" else ask, reason,
            surface="plan_first" if first_body_ask else "plan", pool=_pool_slots(reviewer_effort),
            reviewer_effort=reviewer_effort)
    except PanelCompositionError as exc:
        detail = str(exc).replace("REVIEWER_UNKNOWN:", "PARTICIPANT_UNKNOWN:", 1)
        raise PlanAskRefused("TOOL_ARG_ERROR", f"ERROR: PLAN_{detail} Nothing was written.") from exc
    return ([Participant(replace(seat.slot, role_hint="plan reviewer", timeout_sec=PLAN_REVIEW_SLOT_TIMEOUT_SEC,
                                max_tokens=PLAN_REVIEW_MAX_TOKENS, default_temperature=0.2), owner_marked=not seat.additional)
             for seat in panel.seats], panel.facts)


def first_body_ask(record: Mapping[str, Any], revision: Optional[Mapping[str, Any]], *, body: bool = False) -> bool:
    """The first ask about a body intention, counted apart for readings and revisions: the
    first ask about a body revision, and the first reading of declared body work (``revision=None``
    with the task's own ``body`` fact). A reading never spends the revision's first ask; a later
    reading names its participants like any later ask."""
    if not (revision.get("body") if revision is not None else body):
        return False
    for ask in record.get("asks") or []:
        if revision is None:  # an earlier first reading of the body spent the reading's own floor
            if ask.get("revision") is None and ask.get("body_first_ask"):
                return False
            continue
        earlier = plan_record.revision_by_number(record, ask.get("revision"))
        if earlier is not None and earlier.get("body"):
            return False
    return True


# ------------------------------------------------------------------ delivery

def _evidence_deny_paths(ctx: Any) -> list[str]:
    """Paths evidence may never attach: the live settings file and every runtime data root (``runtime_data_roots``:
    the execution, canonical and configured drives), beneath which only the caller's own task stores attach."""
    from ouroboros import config as _config
    from ouroboros.tools.core_secret_paths import runtime_data_roots

    values = (getattr(_config, "SETTINGS_PATH", ""), *runtime_data_roots(ctx))
    return [str(value).strip() for value in values if str(value or "").strip()]


def _readable_roots(ctx: Any, system_root: pathlib.Path, active_root: pathlib.Path) -> List[pathlib.Path]:
    roots = [pathlib.Path(active_root), pathlib.Path(system_root)]
    try:
        from ouroboros.tool_access import profile_readable_root_paths

        roots.extend(path for _label, path in profile_readable_root_paths(ctx, operation="read"))
    except Exception:
        log.debug("readable roots unavailable; attachments resolve against the active and system roots", exc_info=True)
    return list(dict.fromkeys(roots))


def attachment_manifest(ctx: Any, attach: List[str], *, state_root: pathlib.Path, task_id: str,
                        system_root: pathlib.Path, active_root: pathlib.Path) -> Dict[str, Any]:
    """The attached evidence, bounded, every absence named (``plan_evidence``), resolved against the task's readable
    roots, every file through ``read_file``'s read admission (its own task stores too); an attached file keeps the
    scope it attached beside the plan record: the whole file behind a cut head, a selection's own bytes."""
    from ouroboros.tools import plan_evidence
    from ouroboros.tools.plan_dialogue import plan_chat_reader

    manifest = plan_evidence.resolve_evidence(
        list(attach or []), active_root=active_root, allowed_roots=_readable_roots(ctx, system_root, active_root),
        resolve_task=plan_evidence.task_evidence_reader(state_root), deny_paths=_evidence_deny_paths(ctx),
        own_stores=plan_evidence.own_task_stores(ctx), admit=plan_evidence.evidence_read_admission(ctx, system_root),
        retain=plan_evidence.own_source_retention(state_root, task_id),
        resolve_chat=plan_chat_reader(state_root, task_id, ctx=ctx))
    manifest["declared"] = list(attach or [])
    return manifest


def _task_objective(ctx: Any) -> str:
    contract = getattr(ctx, "task_contract", {})
    metadata = getattr(ctx, "task_metadata", {})
    if not isinstance(contract, dict) or not contract:
        contract = metadata.get("task_contract") if isinstance(metadata, dict) else {}
    contract = contract if isinstance(contract, dict) else {}
    objective = str(contract.get("objective") or contract.get("description") or "")
    context = str(contract.get("context") or "").strip()
    if context:
        objective += f"\n\nContract context: {context}"
    return objective


@dataclass(frozen=True)
class StablePrompts:
    """The stable part of one ask's deliveries: one checklist and, for a body plan, one governance capture."""

    checklist: str
    pack: Optional[plan_body_pack.BodyPack] = None

    def _with(self, governance: str = "") -> str:
        return plan_packet.build_stable_prompt(checklist_section=self.checklist, governance=governance)

    def packet(self, room: Optional[int] = None) -> str:
        """A packet seat's; within ``room`` characters the pack's chosen texts give way, each by name."""
        return self._with(self.pack.texts(None if room is None else room - len(self._with()) - 1) if self.pack else "")

    def retrieving(self) -> str:
        return self._with(self.pack.reads() if self.pack else "")

    def work_engine(self, placed: Mapping[str, str]) -> str:
        """A session seat's on a managed work engine: it reads the copies ``placed`` maps. While one is not placed (a
        preview, a failed copy) the texts stay inline, which its transport pages, and no file of the serving checkout is
        named for reading."""
        if self.pack is None:
            return self._with()
        ready = all(placed.get(name) for name in self.pack.books())
        return self._with(self.pack.reads(placed) if ready else self.pack.texts(managed=True))


def stable_prompts(*, body: bool, system_root: pathlib.Path, affected_paths: Any = ()) -> StablePrompts:
    """What every delivery of one ask shares; the declared ``affected_paths`` choose what a body plan's pack holds."""
    from ouroboros.tools.review_checklist import load_checklist_section

    try:
        checklist = load_checklist_section("Plan Review Checklist")
    except Exception as exc:
        log.warning("Could not load the Plan Review Checklist section: %s", exc)
        checklist = ""
    return StablePrompts(checklist, plan_body_pack.body_governance(system_root, _governance_text, affected_paths) if body else None)


def _message_text(message: Mapping[str, Any]) -> str:
    content = message.get("content")
    return content if isinstance(content, str) else "".join(str(block.get("text") or "") for block in content or [])


def _prior_transcript(state_root: pathlib.Path, task_id: str, participant_row: Mapping[str, Any]) -> Optional[List[Dict[str, Any]]]:
    """A packet seat's exact prior request messages plus its answer, from the sources the
    ask's ledger record retained; ``None`` when they cannot be read (a fresh send, disclosed)."""
    from ouroboros.review_ledger import read_source

    try:
        messages = json.loads(read_source(state_root, task_id, participant_row["delivery_ref"]).decode("utf-8"))
        answer = read_source(state_root, task_id, participant_row["reply_ref"]).decode("utf-8")
    except (KeyError, TypeError, ValueError, OSError):
        return None
    if not isinstance(messages, list) or not messages:
        return None
    return [*messages, {"role": "assistant", "content": answer}]


def participant_content(ctx: Any, record: Mapping[str, Any], revision: Optional[Mapping[str, Any]], participant: Participant, *,
                        message: str, manifest: Mapping[str, Any], dialogue_section: str,
                        legacy: Optional[Mapping[str, Any]] = None, state_root: Any = None, task_id: str = "",
                        objective_author: str = "", snapshot_section: str = "", managed_preview: bool = False,
                        conversation: Optional[str] = None) -> tuple[str, tuple[int, int]]:
    """One participant's user content and its room seams (``plan_packet.participant_layout``): whole plan the first
    time, the delta since the revision it last answered about afterwards (none before any revision: a reading of the
    request); the council since its last answer; its own open objections (an imported legacy one included: its
    raiser must see what holds the task); message; attachments. First and last are counted in the ``conversation``
    its turn goes on, when given (``plan_delivery.last_answer_row``)."""
    seat_id = participant.seat_id
    last_ask, _row = plan_delivery.last_answer_row(record, seat_id, conversation)
    first_time = last_ask is None
    hydrate = state_root is not None and bool(task_id)
    delta = None
    if not first_time and revision is not None:
        seen = plan_record.revision_by_number(record, last_ask.get("revision"))
        if seen is not None and hydrate:
            seen = plan_delivery.delivered_revision(state_root, task_id, seen)
        delta = plan_record.revision_delta(seen, revision) if seen is not None else None
        if delta is not None and seen.get("plan_unavailable"):
            delta["plan_previous_unavailable"] = seen["plan_unavailable"]
    own = [o for o in plan_record.open_objections(record, legacy) if o.get("seat_id") == seat_id]
    # The council since the ask it last answered in, preceded by earlier asks' replies that delivery did not hold.
    council = [*plan_delivery.late_peer_replies(record, seat_id, last_ask), *plan_delivery.asks_since(record, seat_id, last_ask)]
    if hydrate:
        council = plan_delivery.delivered_asks(state_root, task_id, council)
    cross_talk = plan_packet.render_cross_talk(council, seat_id=seat_id)
    evidence_section = plan_packet.render_evidence(manifest, delivery=plan_packet.evidence_delivery(participant.slot),
                                                   managed_preview=managed_preview)
    return plan_packet.participant_layout(
        objective=_task_objective(ctx), owner_words=str(manifest.get("owner_words") or ""),
        dialogue_section=dialogue_section, revision=revision, delta=delta, cross_talk=cross_talk,
        own_objections=own, message=message, evidence_section=evidence_section, first_time=first_time,
        objective_author=objective_author, snapshot_section=snapshot_section)


# ------------------------------------------------------------------ prepare

@dataclass
class PreparedAsk:
    ask_id: str
    retry_key: str
    participants: List[Participant]
    callable: List[Any]
    not_sendable: Dict[str, str]
    system_prompt: str
    session_prompt: str
    contents: Dict[str, str]
    session_tasks: Dict[str, str]
    delivery: Dict[str, Any]
    session_threads: Dict[str, str]
    continued: Dict[str, bool]
    manifest: Dict[str, Any]
    message: str
    attach: List[str]
    reviewer_effort: str
    body: bool
    body_first_ask: bool
    system_root: pathlib.Path
    active_root: pathlib.Path
    new_replies: List[str]
    panel: Dict[str, Any] = field(default_factory=dict)
    books_left_out: Dict[str, List[str]] = field(default_factory=dict)  # by packet seat: what its window had no room for
    thread_gaps: Dict[str, Dict[str, str]] = field(default_factory=dict)  # why a seat's last thread is not its next one


def prepare_ask(ctx: Any, *, record: Mapping[str, Any], revision: Optional[Mapping[str, Any]], ask: Any, message: str,
                attach: List[str], reviewer_effort: str, state_root: pathlib.Path, task_id: str,
                legacy: Optional[Mapping[str, Any]] = None, reason: str = "", place_copies: bool = True) -> PreparedAsk:
    """Everything that can refuse, before anything is written: participants, the deadline rail, each
    participant's delivery, fit and lane health, the budget admission (``legacy``: the imported v2 state).
    ``revision=None`` is a reading of the request before any plan: no paths are declared, so its body
    fact is the task's own declaration (``plan_is_body`` with no paths). Under a managed deployment the
    sources a session seat reads by file are copied where the work engine reads them only once the ask is
    admitted, for the session seats it sends, whose deliveries are then fitted to those copies; the others'
    stay as admitted. ``place_copies=False`` (a preview that sends nothing) places none."""
    from ouroboros import body_candidate
    from ouroboros.delegate_custody import custody_root
    from ouroboros.owner_words import objective_author_text
    from ouroboros.review_checking import next_turn_thread
    from ouroboros.tools.plan_dialogue import (
        RoomReading, attach_own_dialogue, dialogue_slot_inputs, render_dialogue, seat_line, session_copies, session_input_limits)
    from ouroboros.tools.review_helpers import review_wave_binding_fence

    system_root, active_root = planning_roots(ctx)
    body = (bool(revision.get("body")) if revision is not None
            else plan_is_body(ctx, [], system_root=system_root, active_root=active_root)[0])
    body_first = first_body_ask(record, revision, body=body)
    participants, panel = resolve_participants(ask, first_body_ask=body_first, reviewer_effort=reviewer_effort, reason=reason)
    if not participants:
        raise PlanAskRefused("CAPABILITY_UNAVAILABLE", "ERROR: PLAN_ASK_EMPTY: no participant could be named. Nothing was written.")
    deadline = plan_deadline_skip(ctx)
    if deadline:
        plan_deadline_skip(ctx, emit=True)
        raise PlanAskRefused("CAPABILITY_UNAVAILABLE", "ERROR: PLAN_ASK_SKIPPED_DEADLINE: " + deadline + " Nothing was written.")
    ask_id = plan_record.next_ask_id(record)
    retry_key = f"plan_ask:{task_id}:{ask_id}"
    slots = effective_plan_slots([p.slot for p in participants])
    by_seat = {str(s.slot_id): s for s in slots}
    for participant in participants:
        participant.slot = by_seat.get(participant.seat_id, participant.slot)
    manifest = attachment_manifest(ctx, attach, state_root=state_root, task_id=task_id, system_root=system_root, active_root=active_root)
    manifest = attach_own_dialogue(ctx, state_root, manifest, f"plan-ask-{task_id}-{ask_id}", persist=True)
    try:
        from ouroboros import work_domain

        # Managed: a session seat reads copies placed where the work engine runs, once the ask is admitted (below).
        managed = any(slot_is_session(s) for s in slots) and work_domain.managed()
        prompts = stable_prompts(body=body, system_root=system_root, affected_paths=(revision or {}).get("affected_paths"))
    except plan_body_pack.PlanPacketError as exc:
        raise PlanAskRefused("TOOL_ERROR", f"ERROR: PLAN_ASK_PACK_INCOMPLETE: {exc}. Nothing was written.") from exc
    contents, seams, session_tasks, slot_messages, continued = {}, {}, {}, {}, {}
    packet_sizing: Dict[str, Any] = {}
    session_prompt, caps, books_left_out = prompts.retrieving(), packet_input_limits(slots) if body else {}, {}
    merged: Dict[str, Any] = {"slot_messages": {}, "slot_session_tasks": {}, "slot_prompt_chars": {}, "dialogue_delivery": {},
                              "continuation_restarted": {}, "request_policy": {}}
    author = objective_author_text(ctx)  # one typed fact per task: byte-stable across its asks (the cached prefix)
    limits = session_input_limits(slots)
    # One choice of thread for each hosted seat, made before its delivery, so that it is told what that thread lacks. The row
    # of a seat the ask sends records the choice, and its turn runs there or is refused.
    choices = {p.seat_id: next_turn_thread(custody_root(ctx), task_id, "plan_review", p.slot,
                                           plan_delivery.last_answer_row(record, p.seat_id)[1])
               for p in participants if slot_is_session(p.slot)}

    def standing(sid: str) -> str:
        """A packet seat's stable part, in what its own window leaves beside this ask's content. Earlier asks take nothing
        from it: a continued seat whose transcript no longer fits beside it goes out fresh, with the whole pack."""
        return prompts.packet(4 * int(caps[sid]) - len(contents[sid]) - len(seat_line(sid)) if sid in caps else None)

    def deliver(seats: List[Participant], manifest: Mapping[str, Any], room: Any, frame: str, *, admitting: bool = True) -> None:
        # One reading of the room serves every seat. The deliveries are built without its rows: each seat's own fit puts
        # the newest rows it can hold before the plan, at the seams its assembly recorded, and the capture facts after
        # the plan name what it left out.
        # A preview and a real ask use the same unplaced sources for admission. Only the send refits.
        dialogue_section, snapshot_section = render_dialogue(manifest, room=room, keep=0)
        for participant in seats:
            sid = participant.seat_id
            conversation = choices[sid][0] if sid in choices else "api_chat"  # an API seat goes on from its API answers
            contents[sid], seams[sid] = participant_content(
                ctx, record, revision, participant, message=message, manifest=manifest, dialogue_section=dialogue_section,
                legacy=legacy, state_root=state_root, task_id=task_id, objective_author=author,
                snapshot_section=snapshot_section, managed_preview=managed and admitting, conversation=conversation)
            session_tasks[sid] = _session_task_text(frame if slot_is_session(participant.slot) else session_prompt,
                                                    contents[sid], str(active_root))
            _ask, prior = plan_delivery.last_answer_row(record, sid, conversation)
            if prior is not None and not slot_retrieves(participant.slot):
                transcript = _prior_transcript(state_root, task_id, prior)
                if transcript is not None:
                    # The stable prompt is the host's standing frame, not the seat's words: a seat
                    # continued from an earlier ask carries the CURRENT one, so the governance pack
                    # reaches it the moment the plan becomes a body plan (DESIGN §3, Q4=A).
                    if transcript and str(transcript[0].get("role") or "") == "system":
                        transcript = [{"role": "system", "content": standing(sid)}, *transcript[1:]]
                    slot_messages[sid] = [*transcript, {"role": "user", "content": contents[sid]}]
                    continued[sid] = True
            one = dialogue_slot_inputs(
                [participant.slot], system_prompt="" if slot_retrieves(participant.slot) else standing(sid),
                user_content=contents[sid], session_task=session_tasks[sid],
                manifest=manifest, slot_messages={sid: slot_messages[sid]} if sid in slot_messages else {},
                native_mandatory_chars=len(session_prompt) + (prompts.pack.reading_chars if prompts.pack else 0) + len(contents[sid]),
                data_root=state_root,
                session_root=str(active_root), task_id=task_id, session_limits={sid: limits[sid]} if sid in limits else {},
                output_contract=plan_packet.PLAN_REPLY_CONTRACT, room=room, seams=seams[sid])
            for key in ("slot_messages", "slot_session_tasks", "slot_prompt_chars", "dialogue_delivery", "continuation_restarted"):
                merged[key].update(one.get(key) or {})
            if sid in caps and (lacking := prompts.pack.left_out(_message_text((one["slot_messages"][sid] or [{}])[0]))):
                books_left_out[sid] = lacking
            if admitting:  # the request every seat was admitted with
                packet_sizing.update(one["packet_sizing"])
                merged["request_policy"] = one.get("request_policy") or merged["request_policy"]

    room = RoomReading(manifest["own_dialogue"], managed=managed)
    deliver(participants, manifest, room, prompts.work_engine({}) if managed else session_prompt)
    bound = pathlib.Path(body_candidate.descriptor(ctx)["path"]).resolve(strict=False) if body_candidate.is_bound(ctx) else None
    if bound is not None and bound != pathlib.Path(active_root):  # native seats read it from the request, not the live binding
        merged["request_policy"]["native_candidate_root"] = str(bound)
    if refs := [row["ref"] for row in manifest["attached"] if row.get("ref")]:
        merged["request_policy"]["plan_attachment_sources"] = {"root": str(state_root), "refs": refs}
    for sid in merged["continuation_restarted"]:
        continued.pop(sid, None)
    fanout = plan_fanout_inputs(slots, prompt_chars=max([len(session_prompt) + len(c) for c in contents.values()] or [0]),
                                slot_prompt_chars=merged["slot_prompt_chars"], packet_sizing=packet_sizing)
    reading = plan_delivery.reading_seats(record, participants)  # a writable seat still reading an earlier ask
    callable_slots = [slot for slot in fanout.get("callable_slots") or [] if str(slot.slot_id) not in reading]
    not_sendable = {str(row.get("slot_id") or ""): str(row.get("error") or "not sendable")
                    for row in [*fanout.get("health_skip_rows", []), *fanout.get("oversize_rows", [])]}
    not_sendable.update(reading)
    if not callable_slots:
        raise PlanAskRefused("CAPABILITY_UNAVAILABLE",
                             "ERROR: PLAN_ASK_NOTHING_SENDABLE: no named participant can take this plan — "
                             + "; ".join(f"{sid}: {why}" for sid, why in not_sendable.items()) + ". Nobody was called.",
                             attempt={"kind": "no_route", "ask": copy.deepcopy(ask), "participants": [p.seat_id for p in participants],
                                      "not_sendable": dict(not_sendable)})
    admission = plan_wave_budget_gate(ctx, callable_slots, merged["slot_prompt_chars"], len(session_prompt))
    if admission is not None:
        fence, remedy = review_wave_binding_fence(admission)
        auth = admission.get("reason") == "billing_authority_unavailable"
        est = f"; estimated API cost ~${admission['estimated_wave_usd']}" if admission.get("estimated_wave_usd") is not None else ""
        detail = fence if auth else f"known spend has reached the {fence} (remaining ${admission.get('remaining_usd')}{est})"
        raise PlanAskRefused("CAPABILITY_UNAVAILABLE", f"ERROR: {'PLAN_ASK_BILLING_AUTHORITY_UNAVAILABLE' if auth else 'PLAN_ASK_SKIPPED_BUDGET'}: "
                             f"the ask was declined before dispatch — {detail}. To continue, {remedy}. Nothing was written.")
    readers = {str(slot.slot_id) for slot in callable_slots if slot_is_session(slot)}
    session_threads = {sid: thread for sid, (thread, _gap) in choices.items() if thread and sid in readers}
    continued.update(dict.fromkeys(session_threads, True))
    if managed and place_copies and readers:  # only the seats the admitted ask sends, then fitted to what was placed
        manifest, books = session_copies(state_root, task_id, manifest, str(active_root),
                                         [slot for slot in callable_slots if str(slot.slot_id) in readers],
                                         prompts.pack.books() if prompts.pack else {})
        deliver([p for p in participants if p.seat_id in readers], manifest, room.located(manifest["own_dialogue"]),
                prompts.work_engine(books), admitting=False)
    return PreparedAsk(
        ask_id=ask_id, retry_key=retry_key, participants=participants, callable=callable_slots, not_sendable=not_sendable,
        system_prompt=prompts.packet(0), session_prompt=session_prompt, contents=contents, session_tasks=session_tasks,
        delivery=merged, session_threads=session_threads, continued=continued, manifest=manifest, message=message,
        attach=list(attach or []), reviewer_effort=str(reviewer_effort or ""), body=body, body_first_ask=body_first,
        books_left_out=books_left_out,
        system_root=system_root, active_root=active_root, new_replies=plan_delivery.new_replies(record), panel=panel,
        thread_gaps={sid: gap for sid, (_thread, gap) in choices.items() if gap and sid in readers})


# ------------------------------------------------------------------ dispatch

def run_plan_coroutine(coro: Any) -> Any:
    """An interrupted handler leaves without joining the council it started."""
    from ouroboros.review_wave import run_review_coroutine

    return run_review_coroutine(coro)


def frozen_seat(slot: Any, *, usage: Any = None) -> Dict[str, Any]:
    route = getattr(slot, "route", "api_chat")
    return {
        "slot_id": str(getattr(slot, "slot_id", "") or ""), "model": str(getattr(slot, "model", "") or ""),
        "effort": str(getattr(slot, "effort", "") or ""), "route": str(getattr(route, "value", route) or "api_chat"),
        "session_target": str(getattr(slot, "session_target", "") or ""),
        "session_profile": str(getattr(slot, "session_profile", "") or ""),
        "delivery": "native" if getattr(slot, "native_retrieval", False) else (
            "session" if str(getattr(route, "value", route)) == "agent_session" else "packet"),
        "subagent_id": str(getattr(slot, "subagent_id", "") or ""), "use_local": bool(getattr(slot, "use_local", False)),
        "processing_preference": requested_slot_tier(slot, usage),
        "session_access": str(getattr(slot, "session_access", "") or ""),
    }


def reply_facts_from_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    """Settle a seat from its observed receipts and reply, or keep its typed gap owed."""
    facts = plan_participant_observation(row)
    if facts.get("status") == "pending":  # the saved outcome did not read; there is no reply to interpret
        return facts
    state = str(row.get("operation_state") or "settled")
    facts["unresolved"] = False  # a settled row resolves an earlier unknown outcome; the pending branch below may re-raise it
    if state == "not_dispatched":
        # A typed $0 refusal before the paid boundary (a spent window, a dead route, the deadline before
        # the first send): the seat never reached a reviewer, so the dispatch flag the barrier wrote is
        # withdrawn here — the one conversion both the barrier rows and a late settlement pass through.
        facts.update(status="not_dispatched", not_dispatched_reason=str(row.get("error") or "not dispatched"), dispatched=False)
    elif row.get("late_result_pending") or state in {"pending_dispatch", "in_flight", "custody_lost"}:
        facts.update(status="pending", unresolved=state == "custody_lost")
    elif row.get("error"):
        facts.update(status="failed")
    else:
        from ouroboros.review_verdict_extraction import session_parsing_text

        reply, parse_error = plan_record.parse_reply(session_parsing_text(
            str(row.get("text") or ""), row.get("ask_answer_framed") is True))
        if reply is None:
            facts.update(status="unparseable", parse_error=parse_error)
        else:
            facts.update(status="answered", reply={**reply, "prose_inline": True}, answered_at=utc_now_iso())
    return facts


def _reference(ctx: Any, task_id: str, record: Mapping[str, Any], state_root: pathlib.Path) -> None:
    from ouroboros.tools.plan_review_references import _emit_review_reference

    try:
        if str(getattr(ctx, "task_id", "") or "") == str(task_id):
            from ouroboros.review_history_view import queue_review_history_context

            queue_review_history_context(ctx, family="plan")
        _emit_review_reference(ctx, task_id, record, surface="plan_review", state_root=state_root)
    except Exception:
        log.debug("plan record reference emission failed", exc_info=True)


def _progress(ctx: Any, text: str) -> None:
    try:
        ctx.emit_progress_fn(text)
    except Exception:
        log.debug("plan progress line failed", exc_info=True)


def _settlement_deferred(ctx: Any, seat_id: str, exc: Exception) -> None:
    from ouroboros.store import StoreBusy

    reason = "a busy store" if isinstance(exc, StoreBusy) else "an unavailable reply source"
    _progress(ctx, f"📐 Plan: {reason} prevented settling {seat_id} in the plan record. "
                   "Read plan_task() to check its saved outcome at $0. Do not send it again.")


def settlement_view(record: Dict[str, Any], deferred: set) -> Dict[str, Any]:
    """Carry what this call observed even if its Plan write and pending echo both failed."""
    if not deferred:
        return record
    asks = []
    for ask in record.get("asks") or ():
        seats = []
        for seat in ask.get("participants") or ():
            key = (ask.get("retry_key"), seat.get("seat_id"), seat.get("operation_id"))
            seats.append({**seat, "settlement_deferred": True, "unresolved": False}
                         if key in deferred and seat.get("status") == "pending" else seat)
        asks.append({**ask, "participants": seats})
    return {**record, "asks": asks}


def dispatch_ask(ctx: Any, prepared: PreparedAsk, *, revision: Optional[Mapping[str, Any]], state_root: pathlib.Path,
                 task_id: str, deferred: set) -> tuple[Dict[str, Any], str]:
    """Record the ask, send it, record the dispatch barrier. Returns the plan record and the ask's ledger record id,
    the receipt's address of this dispatch however the number reads later. ``revision=None``
    is a reading of the request: the ask row and its ledger record name no revision."""
    from ouroboros import review_ledger as ledger
    from ouroboros.observability import new_call_id
    from ouroboros.review_operation import controller_identity
    from ouroboros.store import StoreBusy, StoreError
    from ouroboros.tools.plan_review_runtime import plan_reviewer_config_fingerprint

    number = (revision or {}).get("n")
    record_id = ledger.new_record_id()
    # This dispatch's own address before its ledger record, ask row and send: after a lost plan record a later ask
    # reuses the number, never the record (#4928).
    prepared = replace(prepared, retry_key=f"{prepared.retry_key}:{record_id}")
    base_facts = {str(s.slot_id): {"status": "pending", **({"checkpoint_required": True} if slot_is_session(s) else {})}
                  for s in prepared.callable}
    # An API seat's operation is addressed in its ask row before the send (#3794): a reply that returns at the barrier
    # stays collectable at $0 when neither its settlement nor its pending echo can be written. The address alone proves
    # neither a start nor a loss while the ask's dispatcher may live (``collect_plan_participant``).
    reserved = {str(s.slot_id): new_call_id(f"review_plan_review_{s.slot_id}") for s in prepared.callable if not slot_is_session(s)}
    session = any(f.get("checkpoint_required") for f in base_facts.values())
    controller = controller_identity() if session or reserved else None
    for sid, why in prepared.not_sendable.items():
        base_facts[sid] = {"status": "not_dispatched", "not_dispatched_reason": why, "operation_state": "not_dispatched"}
    delivery_refs = write_intention_record(ctx, prepared, base_facts, record_id=record_id, state_root=state_root, task_id=task_id,
                                           revision=revision)
    participants = {}
    for participant in prepared.participants:
        sid, slot = participant.seat_id, frozen_seat(participant.slot)
        participants[sid] = {
            "seat_id": sid, "model": slot["model"], "request_model": slot["model"], "route": slot["route"],
            "retrieves": bool(slot_retrieves(participant.slot)), "owner_marked": bool(participant.owner_marked),
            "host_added": bool(participant.host_added), "dispatched": sid in base_facts and base_facts[sid]["status"] == "pending",
            "continued": bool(prepared.continued.get(sid)), "continued_thread": prepared.session_threads.get(sid, ""),
            **({"thread_gap": prepared.thread_gaps[sid]} if sid in prepared.thread_gaps else {}), "slot": slot,
            "delivery_ref": delivery_refs.get(sid), **base_facts[sid],
            **({"operation_id": reserved[sid], "operation_state": "pending_dispatch"} if sid in reserved else {}),
            **(_room_delivery(prepared.delivery.get("dialogue_delivery", {}).get(sid)) if base_facts[sid]["status"] == "pending" else {}),
            **({"books_left_out": prepared.books_left_out[sid]} if prepared.books_left_out.get(sid) else {}),
        }
    dispatched_ask = {
        "ask_id": prepared.ask_id, "ts": utc_now_iso(), "revision": number, "message": prepared.message,
        "attach": list(prepared.attach), "attached": [{**{k: a.get(k) for k in ("locator", "sha256", "bytes")},
                                                       **{key: a[key] for key in ("ref", "exact_ref") if a.get(key)}}
                                                      for a in prepared.manifest.get("attached") or []],
        "omissions": list(prepared.manifest.get("omissions") or []), "reviewer_effort": prepared.reviewer_effort,
        "body_first_ask": bool(prepared.body_first_ask), "panel": prepared.panel, "reason": prepared.panel.get("reason", ""),
        **_dialogue_carrier(prepared.manifest),
        "host_added": [p.seat_id for p in prepared.participants if p.host_added], "new_replies": prepared.new_replies,
        "participants": list(participants.values()), "record_id": record_id, "retry_key": prepared.retry_key,
        **({"dispatch_controller": controller} if controller is not None else {}),
    }
    record = plan_record.append_ask(state_root, task_id, dispatched_ask)

    ask_id, retry_key = prepared.ask_id, prepared.retry_key

    def bind_invocation(seat_id: str, operation_id: str, token: str, prompt_paged: bool = False) -> None:
        checkpoint_participant(state_root, task_id, ask_id, seat_id, operation_id, token,
                               retry_key=retry_key, prompt_paged=prompt_paged)
        # The barrier can see this producer's answer after the Plan row has been replaced.
        participants[seat_id]["operation_id"] = operation_id

    _reference(ctx, task_id, record, state_root)
    sent = [str(s.slot_id) for s in prepared.callable]
    _progress(ctx, f"📐 Plan: ask {prepared.ask_id} on {plan_record.ask_subject(number)} — sending to {len(sent)} participant"
                   f"{'' if len(sent) == 1 else 's'}" + (f", {len(prepared.not_sendable)} not sent" if prepared.not_sendable else "")
                   + ((", body plan" if revision is not None else ", Ouroboros's own body") if prepared.body else "") + "…")
    first = str(prepared.callable[0].slot_id)
    try:
        rows = run_plan_coroutine(run_plan_review_slots(
            review_task_context(ctx), list(prepared.callable), system_prompt=prepared.system_prompt, user_content=prepared.contents.get(first, ""),
            session_task=prepared.session_tasks.get(first, ""), session_root=str(prepared.active_root),
            output_contract=plan_packet.PLAN_REPLY_CONTRACT, slot_messages=prepared.delivery["slot_messages"],
            slot_session_tasks=prepared.delivery["slot_session_tasks"], request_policy=prepared.delivery["request_policy"],
            session_threads=prepared.session_threads, retry_key=prepared.retry_key,
            release_at_dispatch=not (session and getattr(ctx, "_plan_wait_for_seats", False)),
            reserved_operations=reserved,
            # only a session seat sends through a write-ahead invocation; an API seat runs under its reserved address
            **({"bind_pending_invocation": bind_invocation} if session else {}),
            reconciliation_identity={"subject_hash": prepared.retry_key, "roster_hash": plan_reviewer_config_fingerprint(prepared.callable),
                                     "epoch": prepared.retry_key, "health_epoch": [], "plan_ask_id": prepared.ask_id,
                                     "plan_record_id": record_id, "plan_revision": number}))
    except Exception as exc:
        log.error("plan ask %s dispatch failed: %s", prepared.ask_id, exc, exc_info=True)
        # The substrate already held every sent seat: an exception after the hand-off is UNKNOWN —
        # never proof that no send happened or that nothing was paid. The seats stay pending and
        # unresolved (a reply that still arrives settles them through the custody hook), the barrier's
        # dispatched fact stands, and the mind is told a new ask may pay twice. Missing state is never
        # cleaned into "nobody reached".
        unknown = {"status": "pending", "unresolved": True, "error": f"dispatch outcome unknown: {exc}"}
        for sid in sent:
            record = plan_record.update_participant(state_root, task_id, ask_id=prepared.ask_id, seat_id=sid, facts=unknown,
                                                    retry_key=prepared.retry_key)
            settle_ledger_seat(state_root, task_id, record_id, sid, unknown)
        _progress(ctx, f"📐 Plan: ask {prepared.ask_id} — dispatch outcome unknown ({type(exc).__name__}); the {len(sent)} offered "
                       f"participant{'' if len(sent) == 1 else 's'} stay pending, a reply may still arrive; a new ask may pay twice.")
        _reference(ctx, task_id, record, state_root)
        return record, record_id
    for row in rows:
        sid = str(row.get("slot_id") or "")
        facts = reply_facts_from_row(row)
        if facts.get("status") != "pending":
            try:
                record = record_reply(ctx, state_root=state_root, task_id=task_id, ask_id=prepared.ask_id, seat_id=sid,
                                      row=row, retry_key=prepared.retry_key, ledger_record_id=record_id, barrier_snapshot=record,
                                      original_assignment=(dispatched_ask, participants.get(sid)))
                continue
            except (StoreBusy, PlanReplySourceUnavailable) as exc:
                if facts["status"] != "not_dispatched":
                    facts = {**plan_participant_observation(row), "status": "pending",
                             "settlement_deferred": True, "unresolved": False}
                    deferred.add((prepared.retry_key, sid, facts.get("operation_id")))
                _settlement_deferred(ctx, sid, exc)
        if _ask_and_participant(record, prepared.ask_id, "", prepared.retry_key)[0] is None:
            continue
        # Retry a refused link as refused; an actual release is echoed as pending and cannot undo a settled answer.
        try:
            record = plan_record.update_participant(state_root, task_id, ask_id=prepared.ask_id, seat_id=sid, facts=facts,
                                                    retry_key=prepared.retry_key)
        except (OSError, StoreError, plan_record.PlanRecordInvalid) as exc:
            if facts["status"] == "not_dispatched" and (isinstance(exc, StoreBusy) or isinstance(exc.__cause__, StoreBusy)):
                continue  # collect the refusal from the ledger, even without a session operation address
            if (not facts.get("operation_id") or
                    (isinstance(exc, plan_record.PlanRecordInvalid) and not isinstance(exc.__cause__, StoreError))):
                raise
            # The barrier released this seat to custody; a failed progress write is not failed dispatch.
            log.warning("plan ask %s: could not record pending progress for %s", prepared.ask_id, sid, exc_info=True)
            _progress(ctx, f"📐 Plan: {sid}'s dispatch progress could not be recorded ({type(exc).__name__}); "
                           "the original ask is still pending. Collect it with plan_task(); do not send it again.")
            continue
    if _ask_and_participant(record, prepared.ask_id, "", prepared.retry_key)[0] is not None:
        _reference(ctx, task_id, record, state_root)
    return record, record_id


# ------------------------------------------------------------------ settlement

def _room_delivery(facts: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Rows prepared inline at the barrier. ``participant_patch`` accounts for whole-prompt paging at dispatch;
    whether it went and what the seat read of the file are separate facts."""
    keys = ("conversation_rows", "conversation_inline_rows", "other_rows")
    return {"room_delivery": {key: int(facts.get(key) or 0) for key in keys}} if facts and facts.get("snapshot_lines") else {}


def _dialogue_carrier(manifest: Mapping[str, Any]) -> Dict[str, Any]:
    """The ask row's carrier of the own-room snapshot every participant saw: the exact source
    the ``chat:<id>@<sha256>`` locator in their delivery resolves to (``plan_chat_reader``) and
    the source closure keeps through promotion and cleanup."""
    own = manifest.get("own_dialogue") if isinstance(manifest.get("own_dialogue"), Mapping) else {}
    ref = own.get("source_ref") if isinstance(own.get("source_ref"), Mapping) else None
    if not ref or not own.get("sha256"):
        return {}
    return {"dialogue_ref": {"chat_id": own.get("chat_id"), "sha256": str(own.get("sha256")), "ref": dict(ref)}}


def _actor_row(actor: Any, slot: Any) -> Dict[str, Any]:
    raw = asdict(actor) if is_dataclass(actor) else dict(actor if isinstance(actor, Mapping) else getattr(actor, "__dict__", {}))
    return _plan_row_from_actor(raw, slot)


def _ask_and_participant(record: Mapping[str, Any], ask_id: str, seat_id: str,
                         retry_key: str = "") -> tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    ask = next((a for a in record.get("asks") or [] if str(a.get("ask_id") or "") == ask_id), None)
    if ask is None or not plan_record.same_dispatch(ask, retry_key):
        return None, None
    return ask, next((p for p in ask.get("participants") or [] if str(p.get("seat_id") or "") == seat_id), None)


def _announce_reply(ctx: Any, participant: Mapping[str, Any], facts: Mapping[str, Any]) -> None:
    who = plan_reply_name(participant, facts)
    status = str(facts.get("status") or "")
    if status == "answered":
        reply = facts.get("reply") or {}
        n_obj, n_with, lost = len(reply.get("objections") or []), len(reply.get("withdrawn") or []), plan_record.not_taken(reply)
        _progress(ctx, f"📐 Plan: {who} answered — {n_obj} objection{'' if n_obj == 1 else 's'}"
                       + (f", {n_with} withdrawn" if n_with else "")
                       + (f"; not taken — {'; '.join(lost)}" if lost else "") + ".")
    elif status == "unparseable":  # the earlier report's reader is the plan record's (plan_task), not this line
        _progress(ctx, f"📐 Plan: {who} answered, but the reply could not be read as the reply object; nothing changed.")
    elif status == "failed":  # typed facts, never the raw provider error with its retry coach
        _progress(ctx, f"📐 Plan: {who} didn't answer: {plan_packet.failure_tag({**participant, **facts})}.")
    elif status == "not_dispatched":
        _progress(ctx, f"📐 Plan: {who} was not sent the plan.")


def record_reply(ctx: Any, *, state_root: pathlib.Path, task_id: str, ask_id: str, seat_id: str, row: Mapping[str, Any],
                 retry_key: str = "", ledger_record_id: str = "",
                 barrier_snapshot: Optional[Dict[str, Any]] = None,
                 original_assignment: Optional[tuple[Mapping[str, Any], Optional[Mapping[str, Any]]]] = None,
                 observed_participant: Optional[Mapping[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Settle the original ledger before linking its reply in Plan. A ledger that refuses the revision withholds no
    reply: the linked row owes it (``ledger_owed``) to a free collection. Once the barrier sees displacement, keep
    that snapshot for the rest of its returned replies. A displaced callback has no Plan row to publish."""
    from ouroboros import late_review_marks as late
    from ouroboros.review_seat_outcome import UNREAD_OUTCOME, raise_review_read_contention
    from ouroboros.store import StoreBusy

    facts = reply_facts_from_row(row)
    # A delivery or read gap describes the seat used by the collector, not the row reloaded below.
    expected = observed_participant if facts["status"] == "pending" and (
        facts.get("delivery_only") or facts.get("failure_code") == UNREAD_OUTCOME) else None
    record = barrier_snapshot
    # A definite barrier refusal has no reply to stage. Settle its addressed ledger before touching SQLite;
    # the Plan write checks the dispatch again under lock. Even a busy read cannot swallow the refusal.
    if record is None or (facts["status"] != "not_dispatched" and _ask_and_participant(record, ask_id, "", retry_key)[0] is not None):
        record = plan_record.load_plan_record(state_root, task_id)
    ask, participant = _ask_and_participant(record, ask_id, seat_id, retry_key)
    target = ledger_record_id or str((ask or {}).get("record_id") or "")
    if target and participant is not None and participant == expected and facts.get("delivery_only") and "cost" in facts:
        # The two writes can succeed separately. A still-pending read retries the ledger even if Plan is current.
        settle_ledger_seat(state_root, task_id, target, seat_id, facts, producer_assignment=(ask, participant))
    if participant is not None and not plan_record.participant_patch(participant, facts):
        return record  # unchanged custody loss is an observation, not another task write
    reply_ref = refused = None
    masked = facts["status"] in {"answered", "unparseable"} and _producer_masks_reply(row)
    response = row.get("response_ref") or {}
    if facts["status"] in {"answered", "unparseable"} and "plan_original" in response:
        assignment = (ask, participant) if participant is not None else original_assignment
        if assignment is None or assignment[1] is None:
            return record if barrier_snapshot is not None else None
        try:
            operation = row.get("operation_id")
            if (not target or assignment[0].get("record_id") != target or not operation
                    or operation != assignment[1].get("operation_id") or response.get("call_id") != f"{operation}_response"):
                raise ValueError("Original Plan reply belongs to another operation")
            source, raw = producer_answer(state_root, task_id, target, seat_id, operation, row)
        except (OSError, ValueError, *PLAN_CALL_READ_ERRORS) as exc:
            if participant is None and barrier_snapshot is None:
                log.warning("displaced plan ask %s: its original reply is unavailable for %s", ask_id, seat_id, exc_info=True)
                return None  # no current ask can collect or announce this gap
            raise_review_read_contention(exc)
            raise_review_read_contention(exc.__cause__)
            raise PlanReplySourceUnavailable("the original Plan reply is unreadable") from exc
        facts = reply_facts_from_row({**row, "text": raw})
        reply_ref, refused = settle_ledger_seat(state_root, task_id, target, seat_id, facts, reply_ref=source,
                                                producer_assignment=assignment)
    elif masked and response.get("producer_projection"):
        if participant is None:
            return record if barrier_snapshot is not None else None
        reply_ref, facts = _original_reply(state_root, task_id, ask, participant, row)
    elif target and facts["status"] != "pending":
        reply_ref, refused = settle_ledger_seat(state_root, task_id, target, seat_id, facts,
                                                raw_text=str(row.get("text") or ""), masked_producer=masked)
    if participant is None:
        return record if barrier_snapshot is not None else None

    if reply_ref:
        facts["reply_ref"] = reply_ref
    if refused is not None or participant.get("ledger_owed"):
        facts["ledger_owed"] = refused is not None
    duty, accepted = None, False
    reply = _late_reply_record(task_id, ask, participant, facts, reply_ref) if reply_ref and participant["status"] == "pending" else None
    placement = late.plan_reply_placement(state_root, task_id) if reply else None

    def stage(txn, current):
        nonlocal duty, accepted
        accepted = True
        duty = late.stage_plan_reply(txn, current, reply, placement)

    try:
        record = plan_record.update_participant(state_root, task_id, ask_id=ask_id, seat_id=seat_id, facts=facts,
                                                retry_key=retry_key, on_reply=stage if reply else None, expected=expected)
    except plan_record.PlanRecordInvalid as exc:
        if not isinstance(busy := exc.__cause__, StoreBusy):
            raise
    else:
        busy = None
    if busy is not None:
        raise busy  # the original operation may already be settled in the ledger; retry only this link
    if _ask_and_participant(record, ask_id, seat_id, retry_key)[0] is None:
        return record if barrier_snapshot is not None else None  # write observed displacement; do not reread
    if duty is not None:
        late.finish_plan_reply(state_root, *duty)
    if ctx is not None:
        if not reply or accepted:  # no second announcement when the locked Plan write lost the race
            _announce_reply(ctx, participant, facts)
        _reference(ctx, task_id, record, state_root)
    return record


def _producer_masks_reply(row: Mapping[str, Any]) -> bool:
    ref = row.get("response_ref") or {}
    return ref.get("full_payload_redacted", True) and any(
        rule.get("path") == "$.message.content" for rule in (ref.get("redaction") or {}).get("rules", ()) if isinstance(rule, dict))


def _original_reply(root, task_id, ask, participant, row):
    from ouroboros.review_seat_outcome import raise_review_read_contention

    # This is a negative/positive decision about one masked seat, not a wave snapshot. The unmasked
    # writer may have just settled this operation. Never turn the redacted projection into new advice.
    try:
        if row["operation_id"] == participant.get("operation_id"):
            saved = recorded_intention_seats(root, task_id, ask).get(participant["seat_id"], {})
            if answer := recorded_answer(root, task_id, participant, saved):
                ref, raw = answer
                # The source read also binds this ledger seat to the same operation; carry its exact
                # classification together with the amount. A weaker saved price cannot eclipse a newer bill.
                price = {"cost": saved.get("usd"), "cost_kind": "measured", "cost_incomplete": False} if (
                    saved.get("cost_kind") == "measured" and saved.get("usd") is not None) else {}
                facts = reply_facts_from_row({**row, **price, "text": raw})
                if (saved.get("receipts") or {}).get("prompt_paged") is True:
                    facts["prompt_paged"] = True
                if saved["status"] != "responded" or facts["status"] == "answered":
                    return ref, facts
    except (OSError, ValueError, *PLAN_CALL_READ_ERRORS) as exc:
        raise_review_read_contention(exc)
        raise_review_read_contention(exc.__cause__)
        raise PlanReplySourceUnavailable("the original masked reply is unreadable") from exc
    raise PlanReplySourceUnavailable("the producer retained a masked copy but the original reply is not available")


def _late_reply_record(task_id: str, ask: Mapping[str, Any], participant: Mapping[str, Any],
                       facts: Mapping[str, Any], reply_ref: Mapping[str, Any]) -> Optional[dict]:
    """The advice and exact source. The publication owner supplies the delivery fact."""
    source = reply_ref.get("ref")
    if not isinstance(source, Mapping):
        return
    who, seat = plan_reply_name(participant, facts), str(participant.get("seat_id") or "")
    reply = facts.get("reply") or {}
    lines = [f"Plan council reply from {who} to ask {ask.get('ask_id')} on "
             f"{plan_record.ask_subject(ask.get('revision'), plan=True)}"]
    if facts.get("status") != "answered":
        lines.append("Its reply could not be read as the reply object; the full text is in its retained source.")
    if earlier := plan_record.earlier_report_hint(facts).strip():
        lines.append(earlier)
    lines += [f"Prose: {' '.join(str(reply['prose']).split())}"] if str(reply.get("prose") or "").strip() else []
    lines += [f"- objection {o.get('id')}: {' '.join(str(o.get('text') or '').split())}" for o in reply.get("objections") or []]
    lines += [f"- not taken: {i['key']} ({i['reason']})" for i in reply.get("ignored") or [] if i.get("index") == "all"]
    return {
        "surface": "plan_review", "task_id": task_id, "publication_id": f"plan-late:{ask.get('ask_id')}:{seat}"
        + (f":{facts['operation_id']}" if participant.get("superseded_operation_ids") else ""),
        "lines": lines,
        "settled_at": str(facts.get("answered_at") or ""), "source_ref": {**source, "task_id": str(reply_ref.get("task_id") or task_id)},
        "subject": {"ask_id": str(ask.get("ask_id") or ""), "seat_id": seat, "plan_revision": ask.get("revision"),
                    "record_id": str(ask.get("record_id") or "")}}


def _released_assignment(request: Any, slot: Any, task_id: str, row: Mapping[str, Any],
                         ask_id: str, record_id: str, dispatch: str, *,
                         usage: Any = None) -> Optional[tuple[dict, dict]]:
    """Use the released producer's frozen dispatch, never a replacement Plan or today's roster."""
    from ouroboros.review_dispatch import recorded_binding_conflicts, review_operation_binding

    operation, binding = row["operation_id"], row["recovery_binding"]
    if (not record_id or not dispatch or not operation or not binding or slot is None
            or (request.task_id, slot.slot_id) != (task_id, row["slot_id"])
            or recorded_binding_conflicts(binding, review_operation_binding(request, slot, operation))):
        return None
    return ({"ask_id": ask_id, "record_id": record_id, "revision": request.reconciliation_identity.get("plan_revision"),
             "retry_key": dispatch}, {"seat_id": row["slot_id"], "slot": frozen_seat(slot, usage=usage),
                                      "operation_id": operation})


def settle_released_reply(usage_ctx: Any, *, request: Any, task_id: str, actor: Any, settled_wave: Dict[str, str],
                          roster_size: int = 0, slot: Any = None, settled_actors: Optional[Mapping[str, Any]] = None) -> None:
    """The custody hook for a plan seat released at the dispatch barrier: settle it into
    the record, and when its counted participants finish wake the task mailbox once. The hook that
    composes the frame first absorbs, from custody's own copies (``settled_actors``), every
    seat whose record write has not landed — a sibling's hook still running, or a write lost
    to a store failure — at $0, never a send; what it still cannot record the frame names as
    settled in custody, never as still owed. A request without a plan ask id is an
    earlier-schema (v2) wave: its result stays in the operation's custody as history. The request's own
    dispatch (its ``retry_key`` and the ledger record captured at the send) addresses the ask and its frame:
    a callback of an ask whose number a later ask now holds writes nothing there."""
    from ouroboros.review_continuation import PREFIX
    from ouroboros.review_records import actor_held_before_send

    if str(getattr(request, "surface", "") or "") != "plan_review":
        return
    identity = dict(getattr(request, "reconciliation_identity", {}) or {})
    ask_id = str(identity.get("plan_ask_id") or "")
    if not ask_id:
        return
    dispatch = str(getattr(request, "retry_key", "") or "")
    record_id = str(identity.get("plan_record_id") or "")
    frame_id = ":".join(filter(None, (ask_id, record_id)))
    if usage_ctx is None or not getattr(usage_ctx, "drive_root", None):
        return
    seat_id = str(getattr(actor, "slot_id", "") or "")
    try:
        state_root, _ = state_location(usage_ctx)
    except Exception:
        log.warning("plan ask %s: no state root to settle %s into", ask_id, seat_id, exc_info=True)
        return

    def settle(ctx, sid, producer, seat_slot, target):
        row = _actor_row(producer, seat_slot)
        usage = producer.get("usage") if isinstance(producer, Mapping) else getattr(producer, "usage", None)
        assignment = (_released_assignment(request, seat_slot, task_id, row, ask_id, record_id, dispatch, usage=usage)
                      if row["slot_id"] == sid and "plan_original" in row["response_ref"] else None)
        return record_reply(ctx, state_root=state_root, task_id=task_id, ask_id=ask_id, seat_id=sid,
                            row=row, retry_key=dispatch, ledger_record_id=target, original_assignment=assignment)

    record = None
    try:
        record = settle(usage_ctx, seat_id, actor, slot, record_id)
    except Exception as exc:  # the reply is safe in custody; the owner hears it, nothing is lost silently
        log.warning("plan ask %s: reply of %s could not be settled", ask_id, seat_id, exc_info=True)
        _progress(usage_ctx, f"📐 Plan: {seat_id}'s outcome reached custody, but the plan record could not take it "
                             f"({type(exc).__name__}); read plan_task() at $0.")
    else:
        if record is None:
            return  # known loss or displacement must never reach the unreadable-store fallback
    participants: List[Mapping[str, Any]] = []
    objections: List[Mapping[str, Any]] = []
    completed = None
    operations, runs = {}, {}
    for sid, held in (settled_actors or {}).items():
        if not isinstance(held, Mapping):
            continue
        producer = held.get("actor")
        operations[sid] = str(getattr(producer, "operation_id", "") or "")
        runs[sid] = str((getattr(producer, "usage", None) or {}).get("delegated_run_id") or "")
        if actor_held_before_send(producer):
            settled_wave[sid] = plan_record.HELD_BEFORE_SEND  # its worker ended, but the exact choice can still send
    continuing = any(op.startswith(PREFIX) for op in (*operations.values(), str(getattr(actor, "operation_id", "") or "")))
    try:
        # The saved reply locates sibling copies. Only the current locked claim authorizes a continuation frame.
        if record is None or not continuing:  # older waves retain their read before the legacy mailbox fallback
            record = plan_record.load_plan_record(state_root, task_id)
        ask, _ = _ask_and_participant(record, ask_id, "", dispatch)
        if dispatch and ask is None:
            return  # a known lost or displaced ask never reaches the unreadable-store fallback
        for participant in list((ask or {}).get("participants") or []):
            sid = str(participant.get("seat_id") or "")
            held = (settled_actors or {}).get(sid)
            if not isinstance(held, Mapping):
                continue
            if (participant.get("operation_id") not in (None, "", operations[sid])
                    or not plan_record.observes_bound_run(participant, runs[sid])):
                settled_wave.pop(sid, None)
                continue
            if participant.get("status") != "pending" or participant.get("unresolved"):
                continue
            try:  # $0: custody's copy of a seat the record has not taken yet (its own hook announces it when it lands)
                if settle(None, sid, held.get("actor"), held.get("slot"), record_id or str((ask or {}).get("record_id") or "")) is None:
                    return  # a lost or displaced ask observed while writing a sibling never reaches the fallback
            except Exception:
                log.warning("plan ask %s: custody's copy of %s could not be recorded", ask_id, sid, exc_info=True)
        completed = plan_record.claim_ask_completion(state_root, task_id, ask_id, settled_wave, retry_key=dispatch,
                                                     operations=operations, runs=runs)
        if completed is None:
            return
        ask, _ = _ask_and_participant(completed, ask_id, "", dispatch)
        participants = (ask or {}).get("participants") or []
        for participant in participants:
            sid = str(participant.get("seat_id") or "")
            if not plan_record.observes_bound_run(participant, runs.get(sid)):
                settled_wave.pop(sid, None)  # a still-live adviser can also have a stale unbound outcome
        objections = plan_record.open_objections(completed)
    except Exception:
        log.warning("plan ask %s: the record could not be read for the settled frame", ask_id, exc_info=True)
        if completed is None and continuing:
            _progress(usage_ctx, f"📐 Plan: completion of {ask_id} was not confirmed; read plan_task() at $0.")
            return  # a continuation needs the current claim and its own frame identity
        if not settled_wave or not all(settled_wave.values()) or plan_record.HELD_BEFORE_SEND in settled_wave.values():
            return  # without standing, a held seat cannot be assumed to be an adviser
    from ouroboros.owner_mailbox import write_task_message

    delivered = False
    try:
        # A completion after an explicit continuation is its own frame, never the earlier one's; a number reused after
        # a lost record never repeats an earlier, possibly acknowledged, frame (an earlier-schema request keeps its id).
        continued = sorted(str(p.get("operation_id") or "") for p in participants if p.get("superseded_operation_ids"))
        handoffs = {sid: held_choice_handoff(state_root, task_id, seat)
                    for sid, seat in plan_packet.frame_send_holds(participants, settled_wave).items()}
        frame = plan_packet.settled_frame(ask_id, participants, objections, custody=settled_wave, hold_handoffs=handoffs)
        delivered = write_task_message(pathlib.Path(str(usage_ctx.drive_root)), frame,
                                       task_id, source_task_id=task_id, provenance="system", once=True,
                                       msg_id=f"plan-complete:{task_id}:{frame_id}" + "".join(f":{op}" for op in continued))
    except Exception:
        log.warning("plan ask %s settled-wave frame failed for %s", ask_id, task_id, exc_info=True)
    finally:
        if not delivered and completed is not None:
            try:
                plan_record.release_ask_completion(state_root, task_id, ask_id, retry_key=dispatch,
                                                   claimed_operations=[p.get("operation_id") for p in participants])
            except Exception:
                log.warning("plan ask %s: undelivered completion claim could not be released", ask_id, exc_info=True)


def continue_participants(ctx: Any, record: Mapping[str, Any], selections: Any, *, state_root: pathlib.Path,
                          task_id: str) -> Dict[str, Any]:
    """Continue chosen stopped session participants of ONE earlier ask: the same ask, revision and seat.

    The ask's ledger record holds the choice (``review_continuation.arm``), the participant reopens under the
    successor operation, and this call sends the recorded body as a new turn of the participant's own thread
    (``continueFrom`` never applies to a thread turn), released at the dispatch barrier: the reply settles
    through the custody hook into the same ask. No ``prepare_ask``, no new ask id, no new paid wave."""
    import time

    from ouroboros import review_ledger as ledger
    from ouroboros.delegate_custody import custody_root
    from ouroboros.review_continuation import ContinuationRefused, Roster, arm, await_bound_plan_publication, parse_selections

    chosen, found = parse_selections(selections), {}
    for ask in record.get("asks") or []:
        for participant in ask.get("participants") or []:
            ops = {str(participant.get("operation_id") or ""), *(str(op) for op in participant.get("superseded_operation_ids") or [])}
            found.update({seat: (ask, participant) for seat, op in chosen if seat == participant.get("seat_id") and op in ops})
    if len(found) != len(chosen) or len({str(ask.get("ask_id")) for ask, _ in found.values()}) != 1:
        offers = continuation_offers(ctx, state_root, task_id, record)
        refused = ContinuationRefused("unknown_seat", "each choice names a participant operation of one earlier ask",
                                      offers["continuable_seats"])
        refused.unavailable = offers["continuation_unavailable"]
        raise refused
    ask = next(iter(found.values()))[0]
    ask_id, record_id, retry_key = str(ask["ask_id"]), str(ask.get("record_id") or ""), str(ask.get("retry_key") or "")
    held = ledger.load_record(state_root, record_id) if record_id else None
    if not held:
        raise ContinuationRefused("ledger_unavailable", f"ask {ask_id} has no review ledger record to hold the choice")

    def carried(seat: str) -> Dict[str, Any]:
        _, participant = _ask_and_participant(plan_record.load_plan_record(state_root, task_id), ask_id, seat)
        return dict(participant or {})

    def transition(seat: str, decision: Dict[str, Any], build: Any) -> Dict[str, Any]:
        """The participant CAS is ``plan_record.reopen_participant`` (the plan record's own lock)."""
        built = build(carried(seat))
        facts = {key: value for key, value in built.items()
                 if key in ("operation_id", "operation_state", "pending_invocation_id", "late_result_pending", "recovery_binding",
                            "superseded_operation_ids", "failure_code", "reported_cause", "not_dispatched_reason")}
        facts["status"] = "not_dispatched" if built.get("operation_state") == "not_dispatched" else "pending"
        if facts["status"] == "not_dispatched" and built.get("cost_kind") == "measured":
            facts.update(cost=built["cost_usd"], cost_kind=built["cost_kind"])
        record = plan_record.reopen_participant(state_root, task_id, ask_id=ask_id, seat_id=seat,
                                                supersedes=str(decision["supersedes"]), facts=facts)
        return dict(_ask_and_participant(record, ask_id, seat)[1] or {})

    # The successor shares retry addresses and notifications, never the author's current commit wave.
    task = review_task_context(ctx)
    custody = custody_root(task)
    roster = Roster(task_id=task_id, retry_key=retry_key, rows=plan_roster_rows(ask), transition=transition, carried=carried)
    try:
        outcome = arm(task, held, roster, selections, drive=state_root, custody=custody)
    except ContinuationRefused as exc:  # a recorded choice is this ask's: its record answers for every seat it chose
        exc.plan_ask = {"plan_ask_id": ask_id, "plan_ask_record": record_id}
        raise
    from ouroboros.llm import LLMClient
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted
    from ouroboros.review_custody import _attempt_key
    from ouroboros.review_execution import ReviewRouteUnavailable
    from ouroboros.review_operation import controller_identity, recorded_review_assignment
    from ouroboros.review_session_custody import lookup_recorded_continuation_start
    from ouroboros.review_substrate import run_review_request
    from ouroboros.store import StoreBusy

    decided = {str(row.get("seat_id") or ""): row for row in outcome["record"].get("rows") or []}
    deferred = set()

    def save_observation(seat, row):
        try:
            record_reply(ctx, state_root=state_root, task_id=task_id, ask_id=ask_id, seat_id=seat, row=row,
                         retry_key=retry_key, ledger_record_id=record_id)
        except (StoreBusy, PlanReplySourceUnavailable) as exc:
            if reply_facts_from_row(row)["status"] not in {"pending", "not_dispatched"}:
                deferred.add((retry_key, seat, row.get("operation_id")))
            _settlement_deferred(ctx, seat, exc)

    for item in outcome["continued"]:
        seat, operation = item["seat_id"], item["operation_id"]
        participant = carried(seat)
        if (participant.get("status"), participant.get("operation_id")) != ("pending", operation) or participant.get("continuation_return_lost"):
            continue  # the ordinary read can still collect a lost return; this repeat does not POST it
        decision = next(entry for entry in decided[seat]["continuations"] if entry["operation_id"] == operation)
        token, lookup = decision["invocation_id"], participant.get("unresolved")
        if lookup and (not plan_record.unbound_choice(participant) or participant.get("pending_invocation_id") != token):
            continue  # this choice carries no exact unknown start that we can look up
        request, slot = recorded_review_assignment(custody, task_id=task_id, surface="plan_review",
                                                   row={"operation_id": operation, "slot_id": seat}, retry_key=retry_key)
        if lookup:
            run_id, observed = lookup_recorded_continuation_start(
                custody, request, slot, {**participant, "slot_id": seat}, token, attach_only=True,
                decide_plan_claim=item["rejoined"], usage_ctx=task)
            if not run_id:
                if (observed.usage or {}).get("engine_claim") in {"refused", "unsent"}:
                    save_observation(seat, _actor_row(observed, slot))
                continue  # a miss or a confirmed refusal never enters the sender
        else:  # an accepted send the row never learned of is collected under its own sender's name, never this call's
            start = {} if item["start_recorded_now"] or participant.get("delegated_run_id") else (
                plan_record.read_choice_start(custody, task_id, participant))
            run_id = start.get("run_id") if start.get("state") == "started" else ""
        if run_id:
            bound = plan_record.update_participant(
                state_root, task_id, ask_id=ask_id, seat_id=seat, retry_key=retry_key, expected=participant,
                facts={"operation_id": operation, "delivery_only": True, "delegated_run_id": run_id})
            _, participant = _ask_and_participant(bound, ask_id, seat, retry_key)
            if not participant or (participant.get("status"), participant.get("operation_id"),
                                   participant.get("delegated_run_id")) != ("pending", operation, run_id):
                continue  # the compare-and-set lost to a newer observation; never replace its result
        run_id = participant.get("delegated_run_id")
        if run_id:
            if not await_bound_plan_publication(task, request, slot, participant, str(decision.get("window_end") or "")):
                continue
            # Collect a ready reply immediately; a still-bound live run keeps the normal released-worker delivery.
            observed = collect_pending(ctx, plan_record.load_plan_record(state_root, task_id), state_root=state_root,
                                       task_id=task_id, deferred=deferred, operations={operation})
            _, latest = _ask_and_participant(observed, ask_id, seat, retry_key)
            if (retry_key, seat, operation) in deferred or not latest or (
                    latest.get("status"), latest.get("operation_id"), latest.get("delegated_run_id"),
                    latest.get("pending_invocation_id")) != ("pending", operation, run_id, token):
                continue
        else:  # named before the send, as an initial seat's checkpoint does: its kept final is read once this sender is proven gone
            sender = controller_identity()
            claimed = plan_record.update_participant(
                state_root, task_id, ask_id=ask_id, seat_id=seat, retry_key=retry_key, expected=participant,
                facts={"operation_id": operation, "review_controller": sender})
            _, participant = _ask_and_participant(claimed, ask_id, seat, retry_key)
            if not participant or participant.get("review_controller") != sender:
                continue  # the compare-and-set lost to a newer observation; nothing is sent over it
        request = replace(request, reconcile_only=True, drain_deadline=time.monotonic())
        task._review_pending_invocations[_attempt_key(request, slot)] = {
            "pending_invocation_id": token, "operation_id": operation,
            **({"observe_bound_run_id": run_id} if run_id else {}),
        }
        try:
            result = run_review_request(request, slots=[slot], drive_root=pathlib.Path(task.drive_root), llm=LLMClient(), usage_ctx=task)
        except (ContinuationRefused, PhysicalDispatchInterrupted):
            raise  # keep the control/refusal path distinct from a lost response
        except (OSError, RuntimeError, ValueError) as exc:
            if run_id:
                log.warning("plan ask %s: observation of %s remains owed", ask_id, run_id, exc_info=True)
                continue  # a failed read is not another start failure
            if isinstance(exc, ReviewRouteUnavailable) and exc.held_before_send and not getattr(exc, "delegated_start_attempted", False):
                raise  # a proven-unsent Pause hold can still be released
            log.warning("plan ask %s: continuation of %s lost its dispatch return", ask_id, seat, exc_info=True)
            facts = lost_continuation_facts(custody, request, seat, operation, decision["invocation_id"])
            if isinstance(exc, ReviewRouteUnavailable) and exc.code:
                facts["failure_code"] = exc.code
            if facts["status"] != "pending":
                facts["ledger_owed"] = True  # in the refusal's own write: a crash before the ledger takes it leaves the debt visible
            now = plan_record.update_participant(state_root, task_id, ask_id=ask_id, seat_id=seat, facts=facts, retry_key=retry_key)
            _, saved = _ask_and_participant(now, ask_id, seat, retry_key)
            if saved and saved.get("continuation_return_lost") and (saved.get("status"), saved.get("operation_id")) == (facts["status"], operation):
                if facts["status"] == "pending":
                    settle_ledger_seat(state_root, task_id, record_id, seat, facts)  # keeps an already settled ledger seat
                else:  # ``settle_owed_seat``; a ledger that does not take it now is asked again by the next free read
                    collect_pending(ctx, now, state_root=state_root, task_id=task_id, operations={operation})
            continue
        for actor in result.actors:
            save_observation(seat, _actor_row(actor, slot))
    return {"record": settlement_view(plan_record.load_plan_record(state_root, task_id), deferred),
            "continued": outcome["continued"], "ask_id": ask_id,
            "record_id": record_id}


def collect_pending(ctx: Any, record: Mapping[str, Any], *, state_root: pathlib.Path, task_id: str,
                    unattended: bool = False, on_unavailable: Optional[Callable[[Exception], None]] = None,
                    deferred: Optional[set] = None, operations=None, on_external_pending=None,
                    decide_claim: bool = False, failures: Optional[Dict[tuple, str]] = None,
                    stop: Optional[Callable[[], bool]] = None) -> Dict[str, Any]:
    """Settle, at $0, every pending seat whose answer already exists, and repeat the ledger revision a settled one
    still owes (``settle_owed_seat``: its reply stands, nothing is read again) — through the shared
    recorded-actor collector (``review_operation.collect_recorded_review_actor``, the skill
    review's precedent): the live join with the worker that still owns the seat, the settled
    cache, the retained producer outcome, an attach-only read of a delegated run whose worker
    is gone, and the controller check (a live controller in another process is deferred to).
    Never a new send. A recorded refusal can settle its original assignment. Without such a receipt,
    a missing checkpoint proves no send only for a session requiring one, after its dispatcher dies.
    Other lost custody stays pending and unresolved (03, D6). Source errors leave the seat pending, not its
    siblings. Contention keeps the after-end pass due; other source errors rest after examination.
    Only that unattended pass leaves Settings' last execution unchanged. Only the addressed author's
    tool call may seek a decision on an original start; sender proof and controls still apply.
    With ``failures`` (the author's ask and read) no seat's failure ends the pass: it is kept there by ask
    and seat id as the exception's type, and in the log whole. ``stop`` is asked before each seat, inside its
    reading and after one that settled nothing: the interrupted seat and the later ones stay pending, told to
    ``on_unavailable``. An engine process that left one seat's opening unanswered is not waited for again in this
    pass: a later seat settles from its own kept final or stays pending."""
    from ouroboros import store
    from ouroboros.review_pause import _ask_stop, _StopAsked
    from ouroboros.review_seat_outcome import raise_review_read_contention

    current = dict(record)
    own_read = decide_claim and not unattended and getattr(ctx, "task_id", None) == task_id
    collector = review_task_context(ctx) if ctx is not None else None
    ledger_seats, silent = {}, {}
    for ask, participant in list(plan_record.owed_participants(record)):
        if operations is not None and participant.get("operation_id") not in operations:
            continue
        ask_id, retry_key, seat_id = ask["ask_id"], str(ask.get("retry_key") or ""), participant["seat_id"]
        returned = False
        try:
            _ask_stop(stop)
            if participant["status"] != "pending":
                current = settle_owed_seat(state_root, task_id, ask, participant)
                continue
            row, observed = collect_plan_participant(
                state_root, task_id, ask, participant, usage_ctx=collector, unattended=unattended,
                on_external_pending=on_external_pending,
                decide_claim=own_read and not participant.get("superseded_operation_ids"), stop=stop, silent=silent)
            status = "pending" if row is None else reply_facts_from_row(row)["status"]
            if status == "pending":
                _ask_stop(stop)  # it may have come while this read waited in vain: the seat stays as it was
            returned = deferred is not None and status not in {"pending", "not_dispatched"}
            needs_refusal = row is None or row.get("delivery_only") or row.get("operation_state") == "custody_lost" or (
                row.get("failure_code") == "plan_dispatch_controller_lost_before_checkpoint")
            refusal = {}
            if needs_refusal and observed and can_recover_initial_refusal(observed):
                try:
                    if ask_id not in ledger_seats:
                        ledger_seats[ask_id] = recorded_intention_seats(state_root, task_id, ask)
                    refusal = recorded_refusal_facts(observed, ledger_seats[ask_id].get(seat_id, {}))
                except (OSError, ValueError) as exc:
                    raise_review_read_contention(exc)
                    raise_review_read_contention(exc.__cause__)
            if refusal:
                settled = plan_record.update_participant(state_root, task_id, ask_id=ask_id, seat_id=seat_id,
                                                        facts=refusal, retry_key=retry_key, expected=observed)
            else:
                settled = None if row is None else record_reply(
                    ctx, state_root=state_root, task_id=task_id, ask_id=ask_id, seat_id=seat_id, row=row,
                    retry_key=retry_key, ledger_record_id=str(ask.get("record_id") or ""), observed_participant=observed)
        except _StopAsked as exc:
            if on_unavailable is None:
                raise
            on_unavailable(exc)
            break  # what settled before it stays settled
        except Exception as exc:
            if isinstance(exc, plan_record.PlanRecordInvalid) and isinstance(exc.__cause__, store.StoreBusy):
                exc = exc.__cause__
            if failures is None and not isinstance(exc, (store.StoreBusy, PlanReplySourceUnavailable, LedgerRevisionRefused)):
                raise
            if returned:
                deferred.add((retry_key, seat_id, row.get("operation_id")))
            if failures is not None:
                log.warning("plan ask %s: %s could not be read or linked now", ask_id, seat_id, exc_info=True)
                failures[ask_id, seat_id] = type(exc).__name__
            if on_unavailable is not None:
                on_unavailable(exc)
            elif isinstance(exc, PlanReplySourceUnavailable):
                _settlement_deferred(ctx, seat_id, exc)
            continue
        if settled is not None:
            current = settled
    return current


def attach_late_reply(state_root: Any, event: Mapping[str, Any]) -> int:
    """The supervisor's late-result hook: settle the one operation the event names into
    its plan record; an earlier-schema (v2) operation stays history in its custody."""
    if str(event.get("surface") or "") != "plan_review":
        return 0
    from ouroboros.observability import read_call_payload

    task_id, operation = str(event.get("task_id") or ""), str(event.get("operation_id") or "")
    if not task_id or not operation:
        return 0
    root = pathlib.Path(str(state_root))
    try:
        _manifest, prompt, _refs = read_call_payload(root, task_id=task_id, call_id=f"{operation}_prompt")
        identity = prompt["request"]["reconciliation_identity"]
    except (OSError, ValueError, KeyError, TypeError, *PLAN_CALL_READ_ERRORS):
        return 0
    if not isinstance(identity, Mapping) or not identity.get("plan_ask_id"):
        return 0
    record = plan_record.load_plan_record(root, task_id)
    before = {(a.get("ask_id"), p.get("seat_id")): p.get("status") for a in record.get("asks") or [] for p in a.get("participants") or []}
    after = collect_pending(None, record, state_root=root, task_id=task_id)
    return sum(1 for a in after.get("asks") or [] for p in a.get("participants") or []
               if before.get((a.get("ask_id"), p.get("seat_id"))) == "pending" and p.get("status") != "pending")
