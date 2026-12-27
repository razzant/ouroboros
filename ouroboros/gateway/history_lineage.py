"""The helpers a room's newest page would lose, and every team on it whole.

A page keeps the newest rows about helpers. One that works in silence, or that ended before the others went on
talking, can have all its rows below the page while its task's card stands on it: after a reload that card did not
know the helper at all. The stored lineage does, so the page gives each one evidence row (``task_evidence``,
CLIENT_CONTRACT "Rows that are not messages") with who it is, its last words until it is done and its ending, and ``window.teams``, the
exact members of every team in the order they were created.

This costs two reads of the main store however many helpers there are: typed lineage facts, then one batch of display
views. A helper has a store of its own, and reading what it holds (``TaskReads.effective``) would open one more store
per helper, so a row here says what the main store knows: an ending not copied there yet reads unfinished, never Done,
and the state speaks for the helper meanwhile. The rows join the page after its cursor is made. Inside it a quiet
helper that ends would refuse the next read of arrivals (``task_settled``) and send the whole page again.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ouroboros.outcomes import normalize_outcome_axes
from ouroboros.project_completion_facts import recorded_attempt
from ouroboros.project_dialogue import outcome_phase
from ouroboros.store import StoreError
from ouroboros.subagent_messages import last_words, subagent_message_meta
from ouroboros.task_results import STATUS_COMPLETED, STATUS_FAILED, STATUS_REJECTED_DUPLICATE, STATUS_REQUESTED
from ouroboros.task_store import task_facts

log = logging.getLogger(__name__)

_WHO = ("subagent_task_id", "subagent_role", "model", "executor_route", "requested_executor_route", "effort_level")
# With its axes, what the word and the cause of any ending but a plain Done are read from, as a full row states them
# (``same_attempt_ending``): from the status alone the page would call a result its reviewers refused Done.
_WHY = ("terminal_origin", "finalization_recovery", "delegated_runs_unreconciled")


def quiet_helpers(reads: Any, rooms: Any, room: int, parents: Iterable[str], shown: Iterable[str],
                  limit: int) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, List[str]]]]:
    """``(rows, teams)``: one evidence row for each helper of ``parents`` (the page's tasks that live in this ``room``)
    and of those helpers in turn that has no row among ``shown``, and the members of every team by parent id. A helper
    comes only under a parent the page holds, so its card is never left without the one it belongs in (#496).

    Past ``limit`` rows the helpers that have not ended come first, then the newest; ``teams`` names them all. A read
    that fails leaves the page partial, like any other row it could not read, and ``teams`` absent (None): a reader
    then counts what it holds."""
    from ouroboros.task_status import FINAL_STATUSES

    try:
        parents, shown = set(parents), set(shown)
        if not parents:
            return [], {}
        trees = parents | {rooms.lineage(task_id).get("root_task_id") or task_id for task_id in parents}
        facts = task_facts(reads.root, where="root_task_id IN (SELECT value FROM json_each(?))",
                           params=(json.dumps(sorted(trees)),))
        helpers = _under(parents, facts, rooms, room)
        quiet = sorted(helpers.keys() - shown, key=lambda task_id: (facts[task_id]["ts"], task_id), reverse=True)
        quiet.sort(key=lambda task_id: facts[task_id]["status"] in FINAL_STATUSES)
        chosen, placed = set(), parents | shown
        for task_id in quiet:  # a helper of a quiet lead brings the lead's own row, or neither comes
            chain = [task_id]
            while (lead := helpers[chain[-1]]) not in placed:
                chain.append(lead)
            if len(chosen.union(chain)) <= limit:
                chosen.update(chain)
                placed.update(chain)
        views = reads.views((helpers.keys() & shown) | chosen)
        real = [task_id for task_id in helpers if not _refused(facts[task_id], views.get(task_id))]
        # A start copies the time of the helper's own row over its first one: by ``ts`` those still waiting came first.
        real.sort(key=lambda task_id: (str(views.get(task_id, {}).get("created_at") or facts[task_id]["ts"]), task_id))
        teams: Dict[str, List[str]] = {}
        for task_id in real:
            teams.setdefault(helpers[task_id], []).append(task_id)
        rows = [_row(task_id, facts[task_id], views.get(task_id) or {}) for task_id in real if task_id in chosen]
        return rows, teams
    except StoreError:
        log.debug("Helpers of a history page unread: the store cannot answer now", exc_info=True)
    except Exception:  # not a passing refusal: it would leave every newest page partial, so the log says it
        log.warning("Helpers of a history page unread", exc_info=True)
    reads.projection_failed = True
    return [], None


def _under(parents: set, facts: Dict[str, Dict[str, Any]], rooms: Any, room: int) -> Dict[str, str]:
    """Each helper reached from ``parents`` one real link at a time, with its parent. A request the supervisor has not
    taken, or answered with an earlier one, is no helper, and one bound to another room has its card there."""
    children: Dict[str, List[str]] = {}
    for task_id, row in facts.items():
        if row["delegation_role"] == "subagent" and row["status"] not in (STATUS_REQUESTED, STATUS_REJECTED_DUPLICATE):
            children.setdefault(row["parent_task_id"], []).append(task_id)
    found: Dict[str, str] = {}
    frontier = sorted(parents)
    while frontier:
        parent = frontier.pop()
        for task_id in children.pop(parent, ()):  # taken once: a cycle ends here
            if task_id != parent and rooms.binding_chat(task_id) in (0, room):
                found[task_id] = parent
                frontier.append(task_id)
    return found


def _refused(facts: Dict[str, Any], view: Optional[Dict[str, Any]]) -> bool:
    """A failed row that no admission accepted and no attempt ran: a refusal is a line of its parent's card, never a
    helper (``control_delegation.durable_direct_child_count`` reads the same stored fact)."""
    if facts["status"] != STATUS_FAILED or view is None:
        return False
    admission = view.get("delegation_admission")
    accepted = isinstance(admission, dict) and admission.get("status") == "accepted"
    return not accepted and recorded_attempt(view) is None


def _row(task_id: str, facts: Dict[str, Any], view: Dict[str, Any]) -> Dict[str, Any]:
    """One helper's evidence row; an empty field is left out, and a view that did not decode says only who it is."""
    from ouroboros.task_status import FINAL_STATUSES

    who = subagent_message_meta({**view, "delegation_role": "subagent"}, task_id=task_id)
    row: Dict[str, Any] = {"task_id": task_id, "ts": "", "role": "system", "system_type": "task_evidence", "text": "",
                           "is_progress": False, "narration": False, "delegation_role": "subagent",
                           "parent_task_id": facts["parent_task_id"], "root_task_id": facts["root_task_id"],
                           **{key: who[key] for key in _WHO if who.get(key)}}
    if (attempt := recorded_attempt({**view, "task_id": task_id})) is not None:
        row["task_attempt"] = attempt
    status = str(view.get("status") or "")
    phase = outcome_phase(view, {}) if status in FINAL_STATUSES else "working"
    if phase not in ("done", "warn"):  # one that is done has a report, which its last progress can contradict
        row.update(last_words(view, view.get("started_at")))
    if phase == "working":  # not ended, or its answer is not in the main store yet
        return {**row, "task_phase": "unfinished"}
    row.update(task_terminal_status=status, outcome_phase=phase, outcome_final=True)
    if view.get("reason_code"):
        row["reason_code"] = str(view["reason_code"])
    if view.get("cancel_origin"):
        row["cancel_origin"] = view["cancel_origin"]
    if (status, phase) != (STATUS_COMPLETED, "done"):
        row.update(outcome_axes=normalize_outcome_axes(view), **{key: view[key] for key in _WHY if view.get(key)})
        execution = view.get("model_execution")
        if isinstance(execution, dict) and execution.get("resource_refusal"):  # which limit refused it, as its cause says
            row["model_execution"] = execution
    return row
