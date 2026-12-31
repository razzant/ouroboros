"""Bounded facts one owner turn is allowed to address.

Projections only: which root tasks a chat can steer, what a project's last
result says about where its work lives, what the Main lane can see, and how a
chat maps to a project. Nothing here delivers a message or picks a target —
that judgment belongs to the decision turn (BIBLE P5).

Main's manifest lists each project's registry ``working_dir`` and addresses of
the last 20 spoken rows; the memory view holds their text. Project rooms and Main read recent root results and live roots as
bounded typed projections, never raw result text; a project's last result is
found through the registry row's ``last_task_result_id`` pointer (stamped by
roots only), with a bounded scan as fallback. Every such result reference, the
pointer and both windows, also says how its work ended (``_ended_work_facts``):
an author stop's open Continue is a fact the next focus reads, not one it must
dig for, and ``continue_task`` is among the valid actions it may choose. These
facts ride where the decision lane is built (``server_owner_routing``: a Project
room's turn; a Main turn when the install has Projects, a live root or any root's
record, or when one of them cannot be read) and in a wake's Main facts. Main's
manifest is the same with Projects or without (owner decision, 21.11.2026): it
stays while it names a Project, a live root or a root's result, or says the results
could not be read; only an install with none of them, such as a new one, gets none.
"""

from __future__ import annotations

import pathlib
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Dict, Optional

from ouroboros.server_process import log
from ouroboros.store import acquisition_budget


@dataclass(frozen=True)
class RootSnapshot:
    """One owner message's addressable roots, read once and handed on by value.

    ``pairs`` are ``(manifest row, chat ids it belongs to)``: the unsettled RUNNING and PENDING
    roots in queue order, then the live direct turns. ``gap`` names a read that failed: the
    roots are then unknown, which the routing metadata says, never an empty room.
    """

    pairs: tuple = ()
    gap: str = ""

    def rows(self, chat_id: Optional[int] = None) -> list:
        """Copies of the rows one chat (``None``: any) may address; a reading direct turn
        replaces its own queue row."""
        wanted, out, seen = None if chat_id is None else int(chat_id or 0), [], set()
        for row, chats in self.pairs:
            tid = row["task_id"]
            if row.get("direct_chat") and tid in seen and row.get("room_reader"):
                out, seen = [kept for kept in out if kept["task_id"] != tid], seen - {tid}
            if tid in seen or (wanted is not None and wanted not in chats):
                continue
            out.append(dict(row))
            if not row.get("direct_chat"):
                seen.add(tid)
        return out


def _task_chats(chat_id: Any, binding: Optional[dict]) -> frozenset:
    """Keep the original chat and the direct binding's room (0 if absent). A damaged binding raises."""
    from ouroboros.store_binding_rows import binding_chat

    chats = {binding_chat(binding, strict=True)}
    try:
        chats.add(int(chat_id or 0))
    except (TypeError, ValueError):
        pass
    return frozenset(chats)


def _late_input_author(task: Dict[str, Any]) -> Dict[str, str]:
    """``{"late_input_of": author}`` for a head a late answer, or a press on a finished author's
    card, started (typed provenance), else empty."""
    from ouroboros.card_store import late_press_ref
    from ouroboros.owner_quiz import late_answer_ref

    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    ref = late_answer_ref(metadata.get("late_answer")) or late_press_ref(metadata.get("card_press"))
    return {"late_input_of": ref["task_id"]} if ref else {}


def _active_direct_roots(ctx: Any) -> list:
    """All addressable native actors, without constructing agents or queue state."""
    from ouroboros.lead_fact import lead_fields
    from supervisor.active_activity import get_direct_activity_registry
    from supervisor.workers import direct_chat_turn

    roots = []
    for entry in get_direct_activity_registry().actors():
        lock = getattr(entry.actor, "_owner_message_admission_lock", None)
        if lock is None:
            continue
        with lock:
            turn = direct_chat_turn(entry.activity_id)
            if turn is not None:
                from ouroboros.room_reader import is_reading
                reader = is_reading(ctx.DRIVE_ROOT, turn["id"], turn, running=True)
                roots.append({
                    "task_id": turn["id"], "status": "running",
                    "title": _clip_marked(turn.get("title"), 120),
                    "objective": _clip_marked(turn.get("text"), 600),
                    "project_id": turn["project_id"], "chat_id": turn["chat_id"],
                    "started_at": turn["_started_at"], "steerable": True, "direct_chat": True, "room_reader": reader,
                    **_late_input_author(turn), **lead_fields(entry.lead, turn),
                })
    return roots


def admitted_project_roots(ctx: Any, project_ids: set[str]) -> list:
    """Candidates with an admitted Project when the common root snapshot is unreadable.

    Neither a room number nor an unavailable binding admits a work. The door still decides
    which candidates read and rechecks the facts it needs before delivery.
    """
    from supervisor.active_activity import get_direct_activity_registry
    from supervisor.workers import direct_chat_turn

    rows = [{**task, "task_id": tid, "status": status} for tid, task, status in [
        *((str(tid), entry.get("task") if isinstance(entry.get("task"), dict) else entry, "running")
          for tid, entry in list((getattr(ctx, "RUNNING", None) or {}).items()) if isinstance(entry, dict)),
        *((str(task.get("id") or ""), task, "pending")
          for task in list(getattr(ctx, "PENDING", None) or ()) if isinstance(task, dict))]
        if tid and task.get("delegation_role") != "subagent" and str(task.get("project_id") or "") in project_ids]
    for entry in get_direct_activity_registry().actors():
        if (lock := getattr(entry.actor, "_owner_message_admission_lock", None)) is not None:
            with lock:
                turn = direct_chat_turn(entry.activity_id)
            if turn and str(turn.get("project_id") or "") in project_ids:
                rows.append({**turn, "task_id": turn["id"], "status": "running", "direct_chat": True})
    return rows


def _root_rooms(root: Any, candidates: list[tuple[dict, Any]]) -> RootSnapshot:
    """Place queue rows, direct turns and accepting Presence authors from one strict read.

    Candidates keep each original chat beside the manifest row. Local Presence authors answer under
    their admission lock, other processes by their durable intake fact. An unreadable Presence status
    matters only once the binding proves a move.
    """
    from ouroboros.conversation_lease import author_intake_accepting, author_intake_open, resolved_presence_turns
    from ouroboros.lead_fact import lead_fields
    from ouroboros.room_reader import is_reading
    from ouroboros.store_binding_rows import binding_in
    from ouroboros.store_bindings import slim_rows

    def key(row: dict) -> str:
        return str(row["task_id"] or "").strip()

    keys = {key(row) for row, _ in candidates}
    presence = []
    for fact in resolved_presence_turns(root)["roots"]:
        accepts = author_intake_open if fact["local"] else author_intake_accepting
        if accepts(root, fact["task_id"]):
            presence.append(fact)
            keys.add(key(fact))

    keys.discard("")
    bindings = slim_rows(root, keys, strict=True) if keys else {}
    pairs = [(row, _task_chats(chat_id, binding_in(bindings, key(row), strict=True)))
             for row, chat_id in candidates]
    for fact in presence:
        task_id, row = fact["task_id"], fact["row"]
        binding = binding_in(bindings, key(fact), strict=True)
        if binding is None:
            continue
        if fact["state"] == "unreadable":
            raise OSError(f"live author {task_id}: {fact['error']}")
        if fact["state"] == "running":
            moved = {"task_id": task_id, "status": "running", "project_id": binding["project_id"],
                     "title": _clip_marked(row.get("suggested_name") or row.get("title"), 120),
                     "objective": "", "chat_id": row.get("chat_id"), "started_at": row.get("started_at"),
                     "steerable": True, "inline_presence": True, **lead_fields(row.get("lead"), row),
                     "room_reader": is_reading(root, task_id, row, running=True)}
            pairs.append((moved, _task_chats(moved["chat_id"], binding)))
    return RootSnapshot(tuple(pairs))


def addressable_roots(ctx: Any) -> RootSnapshot:
    """The roots one owner message may address, without choosing a target (``RootSnapshot``).

    One typed read gives every queued root's status and own drive without decoding its result. A root
    its actor's drive reports settled is left out (a split root's child drive: copyback can
    lag): RUNNING can mean only paid post-work remains, and a terminal result cannot drain a
    new owner or peer message, so it is never suggested as steerable. The running roots'
    owner-Pause fences are read in one statement per store and handed to each reader check.
    A carried Presence turn's lane row is its place's conversation, never a steerable root (#2604):
    a moved author, in this process or the lane carrier's, is addressed through ``_root_rooms``
    (``steer_task`` still offers another process's author nothing: ``presence_author_elsewhere``).
    """
    try:
        from ouroboros.lead_fact import lead_fields
        from ouroboros.room_reader import is_reading
        from ouroboros.store_hot_facts import snapshot as hot_facts
        from ouroboros.task_carrier import execution_kind
        from ouroboros.task_status import SETTLED_STATUSES
        from ouroboros.task_store import task_drive_status

        queued = [*((tid, {**(row.get("task") if isinstance(row.get("task"), dict) else row),
                          "lead": row.get("lead"), "_lead_request_id": row.get("_lead_request_id")}, "running",
                     row.get("started_at")) for tid, row in list(getattr(ctx, "RUNNING", {}).items())
                    if isinstance(row, dict)),
                  *((row.get("id"), row, "pending", row.get("queued_at"))
                    for row in list(getattr(ctx, "PENDING", []) or []) if isinstance(row, dict))]
        roots = [(str(tid or "").strip(), task, status, started) for tid, task, status, started in queued
                 if str(tid or "").strip() and isinstance(task, dict) and task.get("delegation_role") != "subagent"
                 and execution_kind(task) != "presence"]
        canonical = pathlib.Path(ctx.DRIVE_ROOT) if roots else None  # no root, no store read
        stored = task_drive_status(canonical, [root[0] for root in roots])
        drives = [pathlib.Path(str(task.get("child_drive_root") or task.get("drive_root") or "").strip()
                               or stored.get(tid, ("", ""))[1] or canonical) for tid, task, *_ in roots]
        statuses = {(canonical, tid): fact[0] for tid, fact in stored.items()}
        for drive in set(drives) - {canonical}:
            ids = [root[0] for root, actor in zip(roots, drives) if actor == drive]
            statuses.update(((drive, tid), fact[0]) for tid, fact in task_drive_status(drive, ids).items())
        live = [(root, drive) for root, drive in zip(roots, drives)
                if statuses.get((drive, root[0]), "") not in SETTLED_STATUSES]
        candidates = []
        # The owner closes the canonical fence before publishing the queue latch, even for a split actor.
        with hot_facts([(task.get("budget_drive_root") or canonical, str(task.get("root_task_id") or tid))
                        for (tid, task, status, _at), _drive in live if status == "running"]):
            for (tid, task, status, started_at), drive in live:
                objective = str(task.get("objective") or task.get("description") or task.get("text") or "").strip()
                reader = is_reading(drive, tid, task, running=status == "running", canonical=task.get("budget_drive_root") or canonical,
                                    fences=getattr(ctx, "BUDGET_ROOT_FENCES", None), drain_ended=False)
                candidates.append(({
                    "task_id": tid,
                    "status": status,
                    "title": _clip_marked(task.get("title"), 120),
                    "objective": _clip_marked(objective, 600),
                    "project_id": str(task.get("project_id") or ""),
                    "started_at": started_at,
                    "steerable": True, "room_reader": reader, **_late_input_author(task),
                    **lead_fields(task.get("lead"), task, queued=status == "pending"),
                }, task.get("chat_id")))
            candidates.extend((row, row.get("chat_id")) for row in _active_direct_roots(ctx))
            return _root_rooms(ctx.DRIVE_ROOT, candidates)
    except Exception as exc:
        log.warning("Addressable roots are unavailable to this routing read", exc_info=True)
        return RootSnapshot(gap=type(exc).__name__)


def _addressable_root_tasks(ctx: Any, chat_id: Optional[int] = None) -> list:
    """Compact RUNNING+PENDING owner-root manifest of one chat (``None``: every chat)."""
    return addressable_roots(ctx).rows(chat_id)


def _clip_marked(value: str, limit: int) -> str:
    """Clip a routing/recognition string but NEVER silently: an explicit omission
    marker keeps a decision-context field honest (no silent ``[:N]`` truncation of a
    cognitive/routing artifact — DEVELOPMENT.md). The marker + the full task_id keep
    enough signal for the agent to disambiguate the steer target."""
    s = str(value or "").strip()
    if len(s) <= limit:
        return s
    return s[:limit] + f" …[+{len(s) - limit} chars omitted]"


def _chat_running_tasks(ctx: Any, chat_id: int) -> list:
    """Structural snapshot of the owner's RUNNING root tasks in THIS chat (id +
    objective + recency). The decision turn reads this from runtime context to
    pick a tell_task target by its own judgment — code only exposes the state,
    it never auto-chooses (BIBLE P5). Direct native roots are included;
    delegated subagents are not owner roots."""
    return [row for row in _addressable_root_tasks(ctx, chat_id) if row.get("status") == "running"]


STOP_REASON_LABEL = "the stopping author's own account, not an owner instruction"
_REFERENCE_KEYS = ("task_id", "status", "title", "authority_source", "outcome", "stopped_by", "cause", "cancelled_by", "earlier_stop",
                   "ended_at", "continuation_offer", "stop_reason", "read_error")


def _ended_work_facts(row: Dict[str, Any], task_id: str) -> Dict[str, Any]:
    """How this result's work ended, as the consciousness wake reads it (``consciousness_wake``'s terminal line):
    the card's word and who ended a Stopped one, the recorded cause, the terminal time, the Continue offer
    (``owner_continue.offer_view``, the one projection ``get_task_result``'s short views share) and an author stop's
    own reason verbatim, labelled as that author's account. Computed on the LOADED row, whose stop the stripped
    projection no longer holds; a row these facts cannot be read from is unknown, never ``author_finished``."""
    try:
        from ouroboros.outcome_ending import stopped_by
        from ouroboros.outcomes import normalize_outcome_axes
        from ouroboros.owner_continue import offer_view
        from ouroboros.project_dialogue import OUTCOME_PHASE_HEADLINE, outcome_phase
        from ouroboros.review_records import recorded_stop_rationale
        from ouroboros.task_finalization import typed_cause
        from ouroboros.terminal_time import terminal_time_fact

        ended = {**row, "root_phase_checkpoint": {}}  # an open post-task synthesis is not how the work ended
        facts: Dict[str, Any] = {
            "outcome": "Interrupted" if row.get("status") == "interrupted" else OUTCOME_PHASE_HEADLINE[outcome_phase(ended, {})],
            "cause": typed_cause(row), "ended_at": terminal_time_fact(row).get("occurred_at")}
        origin = row.get("cancel_origin") if isinstance(row.get("cancel_origin"), dict) else {}
        if row.get("status") == "cancelled":
            execution = normalize_outcome_axes(row)["execution"]
            earlier = execution.get("earlier_stop")
            policy = execution.get("cancel_policy_reason")
            if origin:
                from supervisor.owner_stop import owner_stop_ending

                # Old rows kept an earlier cause in reason_code. A reason of this very Stop is not earlier.
                if not earlier and facts["cause"] not in ("", "cancelled") and not any(owner_stop_ending(row)):
                    earlier = facts["cause"]
                facts.update(cause="cancelled", **({"cancelled_by": str(origin["source"])} if origin.get("source") else {}))
            elif policy == "evolution_disabled_in_light_mode":
                facts["cause"] = policy  # display only: offer_view still consumes the untouched result
            elif earlier == facts["cause"] and execution.get("reason_code") == "cancelled":
                facts["cause"] = "cancelled"  # current cancellation, source unknown
            if isinstance(earlier, str) and earlier:
                facts["earlier_stop"] = earlier
        offer = offer_view(row, task_id)
        if offer is not None:
            facts["continuation_offer"] = offer
        who = stopped_by(ended)
        if who:
            facts["stopped_by"] = who
        reason = recorded_stop_rationale(row)
        if reason:
            facts["stop_reason"] = {"verbatim": reason, "label": STOP_REASON_LABEL}
        return facts
    except Exception as exc:  # a malformed row's gap, named
        log.debug("ended-work facts unreadable for %s", task_id, exc_info=True)
        return {"outcome": "unknown", "continuation_offer": "unknown", "read_error": type(exc).__name__}


def _result_reader(task_id: str, human_label: str) -> Dict[str, Any]:
    return {"kind": "task_result", "task_id": task_id, "human_label": human_label, "tool": "get_task_result",
            "arguments": {"task_id": task_id, "include_authority": True}}


def _unreadable_result(task_id: str, exc: BaseException) -> Dict[str, Any]:
    """A listed root whose row could not be read now: its id, its reader and unknown facts, never a guess."""
    return {"task_id": task_id, "status": "unknown", "title": "", "authority_source": _result_reader(task_id, task_id),
            "outcome": "unknown", "continuation_offer": "unknown", "read_error": type(exc).__name__}


def _task_result_ground_truth(row: Dict[str, Any]) -> Dict[str, Any]:
    """Bounded typed projection of one task result for a routing/promote turn:
    identity, outcome (``_ended_work_facts`` beside the lifecycle ``status``), and
    WHERE THE WORK LIVES (workspace facts + artifact refs).
    Never raw result text — a router turn that reconstructs prior work from chat
    memory instead of these facts invents false premises (the saga's "continue"
    promotion rebuilt a finished game from scratch)."""
    bundle = row.get("artifact_bundle") if isinstance(row.get("artifact_bundle"), dict) else {}
    artifacts = bundle.get("artifacts") if isinstance(bundle.get("artifacts"), list) else []
    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    preflight = meta.get("workspace_preflight") if isinstance(meta.get("workspace_preflight"), dict) else {}
    git = preflight.get("git") if isinstance(preflight.get("git"), dict) else {}
    task_id = str(row.get("task_id") or row.get("id") or "")
    human_label = _clip_marked(
        row.get("title") or row.get("objective") or row.get("description") or task_id, 120,
    )
    out = {
        "task_id": task_id,
        "status": str(row.get("status") or ""),
        "title": _clip_marked(row.get("title"), 120),
        "objective": _clip_marked(row.get("objective") or row.get("description"), 300),
        "project_id": str(row.get("project_id") or ""),
        "reason_code": str(row.get("reason_code") or ""),
        "workspace_root": str(row.get("workspace_root") or ""),
        "workspace_mode": str(row.get("workspace_mode") or ""),
        "artifact_status": str(bundle.get("status") or row.get("artifact_status") or ""),
        "artifact_refs": [
            str(item.get("path") or item.get("name") or "")
            for item in artifacts[:8] if isinstance(item, dict)
        ],
        "authority_source": _result_reader(task_id, human_label),
        **_ended_work_facts(row, task_id),
    }
    if isinstance(row.get("promotion_admission"), dict):
        from ouroboros.promotion_intent import promotion_intent_notice
        out.update(promotion_admission=dict(row["promotion_admission"]),
                   promotion_intent_available=bool(row.get("promotion_intent")),
                   admission_notice=promotion_intent_notice(task_id, row))
    if git:
        out["workspace_git_at_start"] = {
            "head": str(git.get("head") or ""),
            "branch": str(git.get("branch") or ""),
            "dirty": git.get("dirty"),
        }
    origin = row.get("cancel_origin") if isinstance(row.get("cancel_origin"), dict) else {}
    if origin:
        # WHY this result stopped, in the three scalars a continuation decision
        # needs; the full origin (actor, request id, observation) stays in the row.
        out["cancel_origin"] = {
            key: str(origin.get(key) or "")
            for key in ("reason", "source", "requested_at") if origin.get(key)
        }
    return out


def _result_reference(facts: Dict[str, Any]) -> Dict[str, Any]:
    """A historical result's identity, exact reader and how its work ended, without its evidence body."""
    return {key: facts[key] for key in _REFERENCE_KEYS if key in facts}


def _is_child_result(facts: Dict[str, Any]) -> bool:
    """A result that is NOT an owner root: it has a parent, or the subagent role.

    ONE predicate for every reader of that fact - the pointer stamp that only a
    root moves and the promote receipt, which continues a named child with its
    root disclosed; the manifest window that skips children (owner decision batch
    3, answer 6b=A) selects by the same fact over typed columns in the store
    (``task_store.ROOT_RESULT_WHERE``). Reads a memoized fact row or a full result row.
    """
    return bool(str(facts.get("parent_task_id") or "").strip()) or str(
        facts.get("delegation_role") or "") == "subagent"


def _awaiting_project(root, row: dict) -> bool:
    """The admitted Project alone proves no placement. A previous writer may have replaced the phase."""
    phase = row.get("root_phase_checkpoint")
    if not isinstance(phase, dict):
        # Older orphan repair could record the split ending before copy-back supplied its phase.
        child = row.get("child_drive_root") or row.get("drive_root")
        if not child or child == str(root) or row.get("status") not in ("completed", "failed"):
            return False
        from ouroboros.task_custody import copied_child_drive

        if copied_child_drive(row) is not None:
            return False
    elif "project_result" in phase:
        placed = phase["project_result"]
        return not isinstance(placed, dict) or placed.get("project_id") != row.get("project_id")
    from ouroboros.obligations import PROJECT_LETTERS
    from ouroboros.store import StoreError, open_store

    try:
        with open_store(root, write=False, wait_sec=0) as txn:
            letters = txn.get_row(PROJECT_LETTERS, row["task_id"])
            if letters is None:
                # Copy-back may have placed the result elsewhere and paid the debt since we read the body.
                return txn.row(row["task_id"], "project_id") != row.get("project_id")
    except StoreError:
        return True
    return (letters.get("placement") or {}).get("project_id") != row.get("project_id")


def _recent_root_results(ctx: Any, project_id: str = "") -> tuple:
    """``(rows, omissions)``: the newest ROOT results a routing turn may continue,
    optionally narrowed to ONE project.

    The one producer behind both routing manifests - Main offers every lane's
    roots, a project room offers its own. Only the owner's ROOT results are
    offered (owner decision batch 3, answer 6b=A): a swarm wave's children are the
    newest results of ANY kind, so they evicted the owner's own roots from this
    window - which is how a root the same actor had just read stopped being
    offerable. Owner-message intake runs on the supervisor loop, so the store
    selects only the rows the window can offer (``newest_root_ids``): typed columns,
    bodies decoded only for the rows shown. The two omissions stay separate and
    truthful: a project room counts its own roots and children over its own index;
    Main's scope is the whole store, so its window proves only whether more roots
    exist (``0`` or ``None``, not counted) and leaves its children uncounted, like
    the dialogue rows it does not visit.
    """
    from ouroboros.runtime_limits import get_routing_manifest_result_rows
    from ouroboros.store import StoreError
    from ouroboros.task_results import load_task_result
    from ouroboros.task_store import newest_root_ids, project_result_counts

    cap = get_routing_manifest_result_rows()
    try:
        ids = newest_root_ids(ctx.DRIVE_ROOT, cap + 1, project_id=project_id)
        counted = project_result_counts(ctx.DRIVE_ROOT, project_id) if project_id else None
    except StoreError as exc:
        return [], {"final_results": None, "final_results_error": f"result_store_unreadable: {exc}", "children": None}
    finals, store_failure = [], None
    for task_id in ids[:cap]:
        if store_failure is not None:  # the store failed once: no further read waits on it
            finals.append(_unreadable_result(task_id, store_failure))
            continue
        try:
            row = load_task_result(ctx.DRIVE_ROOT, task_id)
        except StoreError as exc:  # the store itself (busy, migrating, lost): this row and the rest are unknown
            store_failure = exc
            finals.append(_unreadable_result(task_id, exc))
            continue
        except Exception as exc:  # this row alone: its reference's named gap, never the window's
            finals.append(_unreadable_result(task_id, exc))
            continue
        if row is not None and (not project_id or (row.get("project_id") == project_id and not _awaiting_project(ctx.DRIVE_ROOT, row))):
            finals.append(_task_result_ground_truth(row))
    roots, children = counted if counted is not None else (None, None)
    return finals, {
        # Kept meaning: results cut by the row cap. Skipped children are a DIFFERENT
        # omission, never folded in here.
        "final_results": max(0, roots - len(finals)) if roots is not None else (0 if len(ids) <= cap else None),
        "final_results_error": "",
        "children": children,
    }


def _root_results_exist(ctx: Any) -> bool:
    """Whether the store holds any root's record, live or ended: one row of the root index
    (``newest_root_ids``), read without waiting on contention, since owner-message intake runs on
    the supervisor loop. A new install's store holds none. A busy or unreadable store is unknown
    and answers yes, like an unreadable Projects list: the turn is admitted for the manifest's
    own read, which then says what it could not read, or finds the store empty."""
    from ouroboros.store import StoreBusy, acquisition_budget
    from ouroboros.task_store import newest_root_ids

    try:
        with acquisition_budget(0):
            return bool(newest_root_ids(ctx.DRIVE_ROOT, 1))
    except StoreBusy:  # contention: the manifest's own read may still wait, as beside Projects
        return True
    except Exception:
        log.warning("Unable to inspect root results for owner routing", exc_info=True)
        return True


def _cancel_state_facts(ctx: Any, task_id: str) -> Dict[str, Any]:
    """The durable cancel intent standing over one LIVE root, or ``{}``: the typed
    public projection (``cancel_state``/``cancel_reason``/``stop_policy``), never a
    body. A settled result carries its own ``cancel_origin`` instead."""
    if not task_id:
        return {}
    try:
        from ouroboros.cancel_intents import cancel_state_fields

        return cancel_state_fields(ctx.DRIVE_ROOT, task_id)
    except Exception:
        log.debug("cancel state unreadable for %s", task_id, exc_info=True)
        return {}


def _project_routing_manifest(ctx: Any, project_id: str, roots: Optional[RootSnapshot] = None) -> Dict[str, Any]:
    """The room's bounded HINT for a "continue this work" decision: the project's
    recent ROOT results and the roots still live in it, each with the small typed
    facts that separate the two choices - a settled root is promote's predecessor,
    a live one is ``tell_task``.

    A hint, never the door: promote's predicate admits any settled result, listed
    or not, of any project (ch. 10), so this window may be bounded without
    deciding what the room can continue. Until it existed a room saw exactly ONE
    candidate, the registry pointer, so a room whose pointer had moved could not
    name its own interrupted root at all.
    """
    finals, omissions = _recent_root_results(ctx, project_id)
    roots = roots if roots is not None else addressable_roots(ctx)
    active = [
        {**row, **_cancel_state_facts(ctx, str(row.get("task_id") or ""))}
        for row in roots.rows()
        if str(row.get("project_id") or "") == project_id
    ]
    return {
        "final_results": [_result_reference(row) for row in finals],
        "active_roots": active[:40],
        "omissions": {**omissions, "active_roots": None if roots.gap else max(0, len(active) - 40)},
    }


def _not_a_root_result(row: Dict[str, Any]) -> bool:
    """A row that is never "the project's last result": a child's result, or a
    promote's emitted stub (an admission still pending, no result at all)."""
    from ouroboros.routing_wait import is_emitted_admission_stub

    return _is_child_result(row) or is_emitted_admission_stub(row)


def _latest_project_task_result(ctx: Any, project_id: str) -> Optional[Dict[str, Any]]:
    """One pointed root, otherwise the newest usable one by (ts, id) in this Project's index.
    A missing result can still be in flight. Repair only a missing pointer or proven child/stub
    and only if the writer still sees the same value.
    """
    from ouroboros.projects_registry import get_project, update_project
    from ouroboros.task_results import load_task_result
    from ouroboros.task_store import newest_root_ids

    if not project_id:
        return None
    try:
        pointer = str((get_project(ctx.DRIVE_ROOT, project_id, dialogue_facts=False) or {}).get(
            "last_task_result_id") or "").strip()
    except Exception:
        pointer = ""
    observed = pointer
    if pointer:
        pointed = load_task_result(ctx.DRIVE_ROOT, pointer)
        if isinstance(pointed, dict) and str(pointed.get("project_id") or "") == project_id:
            if _not_a_root_result(pointed):
                pointer = ""  # a child or stub can be repaired
            elif not _awaiting_project(ctx.DRIVE_ROOT, pointed):
                return pointed
        log.debug(
            "project last-task-result pointer for %r is stale (%s); "
            "falling back to the bounded scan", project_id, pointer,
        )

    # Grow the indexed prefix only past unusable entries. A healthy first hit reads one id.
    examined, limit, row = set(), 1, None
    while row is None:
        ids = newest_root_ids(ctx.DRIVE_ROOT, limit=limit, project_id=project_id)
        for task_id in ids:
            if task_id in examined:  # a move may have changed the prefix since the previous read
                continue
            examined.add(task_id)
            candidate = load_task_result(ctx.DRIVE_ROOT, task_id)
            if (candidate and candidate.get("project_id") == project_id and not _not_a_root_result(candidate)
                    and not _awaiting_project(ctx.DRIVE_ROOT, candidate)):
                row = candidate
                break
        if len(ids) < limit:
            break
        limit *= 2
    if row is not None and not pointer and row.get("status") not in ("requested", "scheduled", "running", "cancel_requested"):
        try:
            update_project(ctx.DRIVE_ROOT, project_id, expected_result_id=observed,
                           last_task_result_id=str(row.get("task_id") or row.get("id") or ""))
        except Exception:
            log.debug("project last-task-result pointer write-back failed", exc_info=True)
    return row


def _recent_routing_dialogue(root: pathlib.Path, dialogue_rows: list, gaps: set) -> None:
    """Project the history part independently of Main's routing facts.

    A reader names a room that shows the row by the rule memory_read uses (``chat_chain.room_keys``): a work
    moved from Main keeps its ``row:1@…`` address while its Project shows it. ``chat_id`` stays the written chat.
    A row no room shows (A2A) is read there, and that reader says it did not return the row. While a segment
    imports or failed, the room rule may be unable to read a Reply's saved target (``room_membership.reply_target``):
    keep that row's written chat and the reader before the rule, and name the gap rather than assuming a projection.
    """
    from ouroboros import dialogue_store as ds
    from ouroboros.chat_chain import _row_chat_id, row_address, format_address
    from ouroboros.projects_registry import RoomResolver, list_reserved_projects
    from ouroboros.room_membership import row_rooms

    upper = before = ds.stream_end(root, "chat")
    rows = []
    while before and len(rows) < 20:
        page = ds.newest(root, "chat", before=before, limit=20)
        if not page:
            before = 0
            break
        rows.extend(entry for entry in reversed(page) if str(entry.row.get("text") or "").strip())
        before = page[0].seq
    coverage = ds.range_coverage(root, "chat", lower=rows[19].seq if len(rows) >= 20 else 0, upper=upper)
    if not coverage["imported"]:
        gaps.add("a segment could not be imported" if coverage["mismatch"] else "history is still importing")
    if coverage["gaps"]:
        gaps.add("recorded invalid intervals")
    rows = [entry.row for entry in reversed(rows[:20])]
    reserved, rule = {int(project["chat_id"]) for project in list_reserved_projects(root)}, RoomResolver(root)
    # The rows' task lineages in one read a generation (``RoomResolver.warm``), not one read per task.
    rule.warm({str(row.get(key) or "") for row in rows for key in ("task_id", "parent_task_id", "root_task_id")} - {""})
    for row in rows:
        text = str(row.get("text") or "").strip()
        if text:
            written, address = _row_chat_id(row), format_address(row_address(row))
            try:
                shown = row_rooms(written, row, reserved, rule)
            except ds.StoreError as exc:  # importing or failed (``require_imported``) in a stream the rule reads
                held = [c for c in (ds.range_coverage(root, stream) for stream in ds.STREAMS) if not c["imported"]]
                if not held or type(exc) not in (ds.StoreError, ds.HistoryGap, ds.StoreMigrating):
                    raise
                gaps.update("a segment could not be imported" if c["mismatch"] else "history is still importing"
                            for c in held)
                shown = frozenset()
            room = written if written in shown or not shown else min(shown)
            dialogue_rows.append({
                "ts": str(row.get("ts") or ""),
                "direction": str(row.get("direction") or ""),
                "chat_id": row.get("chat_id", 1),
                "chars": len(text),
                "reader": {"tool": "memory_read", "arguments": {"room_id": str(room), "rows": True,
                                                                "from": address, "to": address}},
                "task_id": str(row.get("task_id") or ""),
                "client_message_id": str(row.get("client_message_id") or ""),
            })


def _routing_projects(root, *, foreground: bool) -> tuple[list[dict], int | None, bool]:
    """The gate and manifest share even a failed read. Unknown size still calls for a decision."""
    from ouroboros.project_routing_reads import routing_window
    from ouroboros.store import StoreError

    try:
        return routing_window(root, foreground=foreground)
    except Exception as exc:
        if isinstance(exc, StoreError) and not foreground:
            raise
        log.warning("Unable to inspect Projects for owner routing", exc_info=True)
        return [], None, False


def _main_routing_manifest(ctx: Any, roots: Optional[RootSnapshot] = None, *, foreground: bool = False,
                           project_window: tuple | None = None) -> Dict[str, Any]:
    """Routing identities and exact readers; the memory view owns spoken rows."""
    from ouroboros.store import StoreBusy, StoreMigrating

    root = pathlib.Path(ctx.DRIVE_ROOT)
    dialogue_rows, gaps = [], set()
    if project_window is None:
        project_window = _routing_projects(root, foreground=foreground)
    active_projects, total_active, activity_unavailable = project_window
    if activity_unavailable:
        gaps.add("Project dialogue activity unavailable at foreground intake; using registry order")
    projects = [{
        "project_id": str(row.get("id") or ""),
        "name": _clip_marked(row.get("name"), 120),
        "chat_id": int(row.get("chat_id") or 0),
        "lifecycle": str(row.get("lifecycle") or "active"),
        # Registry-canonical working folder: the router turn's ground truth for
        # where a project's work lives (Q8-A).
        "working_dir": str(row.get("working_dir") or ""),
    } for row in active_projects]
    snapshot = roots if roots is not None else addressable_roots(ctx)
    roots = snapshot.rows()
    finals, result_omissions = _recent_root_results(ctx)

    try:
        # Either the writer's slot or a retained retry can be committing; even an empty slot cannot make this wait safe.
        with acquisition_budget(0) if foreground else nullcontext():
            if total_active is None:
                gaps.add("Project reservations unavailable; recent dialogue rooms unknown")
            else:
                _recent_routing_dialogue(root, dialogue_rows, gaps)
    except (StoreBusy, StoreMigrating):
        if not foreground:
            raise
        gaps.add("recent dialogue unavailable at foreground intake")
    return {
        **({"error": "routing_manifest_unavailable"} if total_active is None else {}),
        "projects": projects,
        "root_tasks": roots[:40],
        "final_results": [_result_reference(row) for row in finals],
        "recent_canonical_dialogue": dialogue_rows,
        "omissions": {
            "projects": None if total_active is None else total_active - len(projects),
            "root_tasks": None if snapshot.gap else max(0, len(roots) - 40),
            **result_omissions,
            # A bounded read cannot count bytes/rows it deliberately did not
            # visit. The exact historical messages remain available by id.
            "dialogue_rows": None,
            "dialogue_source": "chat_history (state/dialog.sqlite)",
            "dialogue_gaps": sorted(gaps),
        },
    }


# What a turn is told when my human sent its words as new work. Nothing here proves who chose the room's model.
NEW_WORK_RULE = ("My human sent these words as new work. This turn answers them. Its initial model assignment came "
                 "from the room's saved choice. No running work was addressed. Tell one only where the words plainly "
                 "continue its task.")


def _decision_turn_metadata(ctx: Any, chat_id: int, client_message_id: str, task_metadata: Any,
                            roots: Optional[RootSnapshot] = None, *, decided_project_id: Optional[str] = None,
                            foreground: bool = False, project_window: tuple | None = None) -> Any:
    """Enrich a chat turn's metadata with the structural facts the decision turn
    needs: the RUNNING tasks in THIS chat (so it can tell_task the right one
    instead of spawning a duplicate) and the originating message id (for idempotent
    steer delivery). P5-clean: surfaces state only; the agent picks the target by
    judgment among answer / tell_task / start_task / move_to_project / continue_task.
    ``roots``: the message's one ``addressable_roots`` snapshot, read here when not
    handed down. Built where the decision lane is (``server_owner_routing``: a Project
    room; Main when the install has Projects, a live root or any root's record, or when
    one of them cannot be read) and for a wake (``main_lane_routing_metadata``); Main's
    manifest stays while it names a Project, a live root or a root's result, or an
    unreadable result store, the same with Projects or without."""
    md = dict(task_metadata) if isinstance(task_metadata, dict) else {}
    roots = roots if roots is not None else addressable_roots(ctx)
    addressable_here = roots.rows(chat_id)
    running_here = [row for row in addressable_here if row.get("status") == "running"]
    project_id = decided_project_id if decided_project_id is not None else (
        str(md.get("project_id") or "").strip() or _project_id_for_registered_chat(ctx, chat_id))
    is_main_lane = not bool(project_id)
    try:
        # Every non-Project owner transport is the Main lane.  External transports
        # commonly use a real provider chat id rather than Web's numeric ``1``;
        # keying this decision to ``chat_id == 1`` made their canonical router see
        # neither Projects nor globally addressable roots.
        main_manifest = _main_routing_manifest(
            ctx, roots, foreground=foreground, project_window=project_window) if is_main_lane else {}
        if main_manifest and not (
            main_manifest.get("error") or main_manifest.get("projects") or main_manifest.get("root_tasks")
            or main_manifest.get("final_results")
            or (main_manifest.get("omissions") or {}).get("final_results_error")
        ):
            main_manifest = {}
    except Exception:
        log.warning("Unable to build Main routing manifest", exc_info=True)
        main_manifest = {"error": "routing_manifest_unavailable"} if is_main_lane else {}
    if not addressable_here and not client_message_id and not main_manifest and not roots.gap:
        return md
    if addressable_here:
        md["current_chat"] = {
            "chat_id": int(chat_id or 0),
            "running_tasks": running_here,
            "addressable_root_tasks": addressable_here,
        }
    if main_manifest:
        md["main_routing_manifest"] = main_manifest
    if project_id:
        # Name the thread's latest result and its exact reader; prior workspace
        # and outcome evidence remains in that result instead of riding inline.
        try:
            row = _latest_project_task_result(ctx, project_id)
            if row is not None:
                md["project_last_task_result"] = _result_reference(_task_result_ground_truth(row))
        except Exception:
            log.debug("project last-task-result projection failed", exc_info=True)
        try:
            md["project_routing_manifest"] = _project_routing_manifest(ctx, project_id, roots)
        except Exception:
            log.warning("Unable to build the project routing manifest", exc_info=True)
    if client_message_id:
        md["client_message_id"] = client_message_id
    from ouroboros.chat_annotations import receipt_source_room, routing_source_address
    from ouroboros.chat_references import TURN_ADDRESS
    from ouroboros.routing_wait import message_routing_acts, routing_contract_for_turn

    ref = md.get("origin_message_ref")
    source_room = receipt_source_room(ref, client_message_id, chat_id)
    routing_contract = routing_contract_for_turn(
        source_lane="main" if is_main_lane else "project",
        source_chat_id=source_room if client_message_id else None, live_roots_gap=roots.gap)
    if fallback := md.pop("work_reply_fallback", None):
        from ouroboros.work_reply import FALLBACK_RULE

        routing_contract["work_reply"] = {"rule": FALLBACK_RULE, **fallback}
    from ouroboros.route_choice import new_work_carriers

    if new_work_carriers(md.get("new_work")):  # its acceptance's answer; the seed turns it into the turn's carriers
        routing_contract["new_work"] = {"rule": NEW_WORK_RULE}
    gaps = []
    try:
        address = routing_source_address(ref, source_room, client_message_id)
        with acquisition_budget(0) if foreground else nullcontext():
            acts = ([] if md.get("origin_suppressed") or (not address and md.get(TURN_ADDRESS)) else
                    message_routing_acts(pathlib.Path(ctx.DRIVE_ROOT), [(source_room, client_message_id, address)],
                                         placement_gaps=gaps))
    except Exception:
        log.debug("message routing receipts unreadable at turn start", exc_info=True)
        gaps.append({"kind": "routing_receipts_unavailable"})
        acts = []
    if foreground and gaps:
        # A legacy act may be unreadable even when an explicitly addressed act was found.
        routing_contract["message_routing_acts_unavailable"] = "routing receipts unreadable at foreground intake"
    if acts:
        # DISCLOSURE, not a gate (owner decision B5=A): one owner message became a
        # task and was then steered into three more live roots, each paying its own
        # review wave, because the deciding turn was never told a receipt already
        # existed. The choice stays with the model - no host ban on a second root.
        routing_contract["message_routing_receipt"] = acts[-1]
        if len(acts) > 1:
            # The latest row hides earlier acts on the same message (a promote, then
            # a steer): each act keeps its own receipt, read, never inferred.
            routing_contract["message_routing_acts"] = sorted(acts, key=lambda act: act["ts"])
            routing_contract["message_routing_acts_note"] = (
                "Recorded routing acts already taken for THIS owner message, oldest first. "
                "Each receipt identifies the work and its recorded outcome.")
    md["routing_contract"] = routing_contract
    return md


def main_lane_routing_metadata(ctx: Any, chat_id: int) -> Dict[str, Any]:
    """The Main-lane routing facts for a turn NOBODY typed (a consciousness wake-up).

    Exactly what an owner turn in the same chat is handed — the Main routing manifest
    and this chat's addressable roots — minus what is bound to an owner message (there
    is none). One seam over the owner path, so a wake can never drift from what the
    host shows an owner turn: the manifest is the hint both decide from, while the
    door judges the named result itself, listed or not.
    """
    facts = _decision_turn_metadata(ctx, int(chat_id or 0), "", {})
    return dict(facts) if isinstance(facts, dict) else {}


def _scoped_task_metadata(project_id: str, task_metadata: Any) -> Any:
    """Bind a chat frame's task_metadata to the thread's project via chat_id (the
    SSOT). A registered project chat scopes to its OWN project, overriding any
    client-supplied project_id; a non-project chat DROPS an untrusted client
    project_id (work placement uses durable binding, never a raw ws frame).
    Prevents a stale/malformed frame (chat_id A + project_id
    B) from rendering in A while loading/writing project B's memory."""
    if project_id:
        return {**(task_metadata or {}), "project_id": project_id}
    if task_metadata and task_metadata.get("project_id"):
        return {k: v for k, v in task_metadata.items() if k != "project_id"}
    return task_metadata


def _owner_binding_chat_id(ctx: Any, chat_id: int, is_external_transport: bool) -> int:
    """The owner's canonical chat for owner-targeted notices (restart, supervisor
    death, consciousness). External transports bind to their own chat; a WEB owner
    always binds to MAIN (1), never a project panel — so if the first post-reset
    web message lands in a project room, owner notices still reach main."""
    if not is_external_transport and _project_id_for_registered_chat(ctx, chat_id):
        return 1
    try:
        return int(chat_id or 0)
    except (TypeError, ValueError):
        return 0


def _project_id_for_registered_chat(ctx: Any, chat_id: int) -> str:
    """Return the registered project id for a project chat_id, else ``""``.

    NOT an isolation gate (full project awareness, v6.32.0): the one mind sees
    EVERY human message in its own Main context, project rooms included. This just
    classifies a chat as a project thread so the message is scoped to that project
    (task_metadata.project_id) and routed to its panel. This active-only lookup is
    paired with ``_reserved_project_for_chat`` for deleting/tombstoned IDs, so a
    reserved chat cannot be resurrected through ordinary routing.
    """
    try:
        from ouroboros.project_routing_reads import active_project_id_for_chat

        return active_project_id_for_chat(ctx.DRIVE_ROOT, int(chat_id or 0))
    except Exception:
        log.debug("Project chat_id lookup failed", exc_info=True)
    return ""


def _reserved_project_for_chat(ctx: Any, chat_id: int) -> Dict[str, Any]:
    """Resolve a logical room; the caller handles proven physical ingress separately."""
    from ouroboros.contracts.chat_id_policy import is_project_chat_id
    from ouroboros.project_admission import reserved_project_for_chat

    cid = int(chat_id or 0)
    return reserved_project_for_chat(ctx.DRIVE_ROOT, cid) if is_project_chat_id(cid) else {}
