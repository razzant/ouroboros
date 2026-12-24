"""Host-listed independent roots, as a worker reads them (owner decision 6C/6=A).

A task may message any active independent root the host lists -- pooled,
Swarm, project or headless (``chat_id`` 0) roots included -- and the list is
read from the supervisor's own durable projection, never rebuilt by the
worker: every root, the owner's conversation turns included, is a row of
``state/queue_snapshot.json`` (the same file the cancel and scheduling receipts
already read, dated by ``task_status.queue_snapshot_observation``).  No roster
service, cache or timer: each read is one small JSON read.

Beside id, title, room and queue status a row carries only facts the host
already recorded, each absent when unrecorded: the suggested name, the start,
the typed origin (``dialogue_provenance.run_origin``: provenance, never
authority), the waits the root's durable result names -- each dated by its OWN
start, never the task's, and named by what its record says it is (an owner
answer, a review, model access, the model's own sleep with its recorded mode
and wake sources, the owner's Pause with the author it declared, a monetary
pause; an unrecognized reason stays ``unknown`` with that reason) -- for a root
that waits, its ``tails`` (what of its tree still runs, typed and worded as the
owner's card says it, ``gateway/work_status.py``) -- for a queued root another
tree keeps out of its folder's lane, that holder, the lane, the folder and its Project as its
published queue row says (``lane_wait``, ``dispatch_choice.lane_waits``) -- and the dated authored
focus of any root that has not settled.  The task result is read per row; the
open delegated runs are one custody read per roster.  A source a row's read could not
open is named on that row (``unavailable``): the facts it holds are unknown at
that read, never absent, and its queue facts stay.

The 40-row cap is presentation only -- the addressability gate consults every
row -- and the cut is disclosed in the note. The first note is full, or says only what
a head's list of running works in view lacks; attributed row changes follow, without copying every
unchanged root. If that visible base is lost, the next note supplies the full snapshot.
Notes append as ``[System task message]`` TAIL rows, never rewriting sent rows.
"""

from __future__ import annotations

import json
import logging
import pathlib
from typing import Any, Dict, List, Optional

from ouroboros.context_budget import bound_host_row
from ouroboros.dialogue_provenance import is_presence_task, presence_caller_binding
from ouroboros.focus import compact_focus, focus_fingerprint
from ouroboros.live_works import HEAD_INTRO, head_base, head_works
from ouroboros.task_status import SETTLED_STATUSES, _load_queue_snapshot, queue_snapshot_observation
from ouroboros.task_carrier import execution_kind
from ouroboros.task_results import load_task_results

log = logging.getLogger(__name__)

#: How many rows the transcript note shows; the gate reads all of them.
ROSTER_NOTE_CAP = 40
# The first line of every roster note; `_latest_roster_note` finds a note by it.
ROSTER_NOTE_HEADER = "[System task message]\n[INDEPENDENT_ROOTS]"
ROSTER_SNAPSHOT_NAME = "ouroboros_roster_snapshot"
ROSTER_UPDATE_NAME = "ouroboros_roster_update"


def iso_from_epoch(value: Any) -> str:
    """An epoch stamp as ISO-8601 UTC; ``""`` for absent, zero or malformed."""
    from datetime import datetime, timezone

    if isinstance(value, bool):
        return ""
    try:
        stamp = float(value)
        return datetime.fromtimestamp(stamp, timezone.utc).isoformat() if stamp > 0 else ""
    except (TypeError, ValueError, OverflowError, OSError):
        return ""


def _iso_text(value: Any) -> str:
    """A recorded ISO timestamp as written; ``""`` unless it parses."""
    from datetime import datetime

    text = str(value or "").strip() if isinstance(value, str) else ""
    try:
        datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return ""
    return text


# The typed markers ``dialogue_provenance.run_origin`` records that say how a
# root began.  Provenance only: none of them grants authority to a reader.
_ORIGIN_KEYS = ("owner_ingress", "initiator", "source", "task_type", "schedule_id", "origin_task_id")
_ORIGIN_CARRIERS = ("metadata", "source", "origin_message_ref", "type")


def _clean_origin(value: Any) -> Dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    origin: Dict[str, Any] = {}
    for key in _ORIGIN_KEYS:
        item = value.get(key)
        if (isinstance(item, bool) if key == "owner_ingress"
                else isinstance(item, str) and item.strip() and len(item) <= 200):
            origin[key] = item
    return origin


def typed_origin(record: Any) -> Dict[str, Any]:
    """The host-recorded typed origin of a task record; ``{}`` when it names none."""
    from ouroboros.dialogue_provenance import run_origin

    if not isinstance(record, dict) or not any(record.get(key) for key in _ORIGIN_CARRIERS):
        return {}
    return _clean_origin(run_origin(record))


def _same_attempt(recorded: Any, current: Any) -> bool:
    """A wait belongs to the listed attempt unless both attempts are known and differ."""
    try:
        return recorded in (None, "") or current in (None, "") or int(recorded) == int(current)
    except (TypeError, ValueError):
        return False


def _recorded_reason(record: Dict[str, Any]) -> str:
    """The ``reason`` a wait record states, as text; ``""`` when it states none."""
    reason = record.get("reason")
    return "" if reason is None else str(reason).strip()


def _sleep_facts(sleep: Any) -> Dict[str, Any]:
    """A sleep's recorded mode and wake sources: names and ids only, never pins.

    ``model_sleep.selectors`` already bounds each list, so nothing is cut here.
    Its named tasks are one list (``model_sleep.named_tasks``: an older row's
    senders read in). A service is named by its own name; its pinned start
    (pid, pgid) is execution custody, not a wake condition.
    """
    from ouroboros.model_sleep import named_tasks

    if not isinstance(sleep, dict):
        return {}
    facts: Dict[str, Any] = {}
    if str(sleep.get("mode") or "").strip():
        facts["mode"] = str(sleep["mode"]).strip()
    if _iso_text(sleep.get("wake_at")):
        facts["wake_at"] = _iso_text(sleep.get("wake_at"))
    for key, listed in (("tasks", named_tasks(sleep)), ("runs", sleep.get("runs"))):
        ids = [item.strip() for item in listed or [] if isinstance(item, str) and item.strip()]
        if ids:
            facts[key] = ids
    services = [str(pin["name"]) for pin in sleep.get("services") or []
                if isinstance(pin, dict) and str(pin.get("name") or "").strip()]
    if services:
        facts["services"] = services
    if sleep.get("any_mail") is True:
        facts["any_mail"] = True
    return facts


def _owner_wait_fact(wait: Dict[str, Any]) -> Dict[str, Any]:
    """Name an owner-wait record by what it records (``owner_wait.checkpoint_owner_wait``).

    A review binding or ``reason=review`` is a review; ``sleep`` is the model's
    own sleep; ``owner`` is a question to the owner. A record without a reason
    predates the field: its quiz id is then the positive evidence of an owner
    question, and with neither it is ``unknown``. Any other stated reason is
    ``unknown`` too, keeping the reason -- a quiz id never overrides it.
    """
    reason = _recorded_reason(wait)
    has_quiz = bool(str(wait.get("quiz_id") or "").strip())
    if str(wait.get("review_binding") or "").strip() or reason == "review":
        kind = "review"
    elif reason in ("sleep", "owner"):
        kind = reason
    else:
        kind = "owner" if not reason and has_quiz else "unknown"
    fact: Dict[str, Any] = {"kind": kind, "since": _iso_text(wait.get("parked_at")) or None}
    if kind == "sleep":
        # Its bound IS the wake time the sleep records; nothing waits for an answer.
        fact.update(_sleep_facts(wait.get("sleep")))
        return fact
    if kind == "unknown" and reason:
        fact["reason"] = reason
    if kind != "review" and has_quiz:
        fact["quiz_id"] = str(wait["quiz_id"])
    if _iso_text(wait.get("wait_deadline_at")):
        fact["until"] = _iso_text(wait.get("wait_deadline_at"))
    return fact


from ouroboros.work_stop_view import pause_by_text as _pause_by


def _pause_fact(pause: Dict[str, Any], fence: Any) -> Dict[str, Any]:
    """Project the recorded sleep, owner Pause, monetary rail or technical cause.
    Older rows without a reason use the legacy money rail; unfamiliar stated reasons stay unknown."""
    from ouroboros.work_stop import reason_policy, stop_presentation
    reason = _recorded_reason(pause)
    view = stop_presentation({"_budget_pause": {**pause, "reason": reason or "budget"}}, {"owner": fence or {}})
    cause = view["stop"].get("cause")
    kind = ("sleep" if reason_policy(reason)["cause"] == "wait" else
            {"pause": "owner_pause", "money": "budget", "authority": "authority"}.get(cause, "unknown"))
    fact: Dict[str, Any] = {"kind": kind, "state": str(pause["state"])}
    if kind == "authority" and pause.get("cause"):
        fact["cause"] = pause["cause"]
    if kind == "sleep":
        fact.update(_sleep_facts(pause.get("sleep")))
        if str(pause.get("retained_owner_wait_id") or "").strip():
            # A warm sleep a stop saved: its stack ended with that process, and an
            # explicit Resume precedes any automatic wake (``restart_retention``).
            fact["retained"] = True
    elif kind == "owner_pause":
        if by := _pause_by(fence):
            fact["by"] = by
        if str(pause.get("settlement") or "").strip():
            fact["settlement"] = str(pause["settlement"])
    else:
        if kind == "unknown":
            fact["reason"] = reason
        fact["rail"] = str(pause.get("rail") or "")
    fact["since"] = iso_from_epoch(pause.get("paused_at")) or iso_from_epoch(pause.get("pausing_since")) or None
    return fact


def _waiting_facts(stored: Dict[str, Any], attempt: Any) -> List[Dict[str, Any]]:
    """What the durable result records this root as waiting on, dated by each wait.

    Separate from the queue status: an owner wait, a warm sleep or a model
    wait keeps its row ``running``, an exact pause keeps it ``pending``.
    ``since`` is the wait's OWN recorded start and ``None`` when the record has
    none (a wait written before it was stamped) -- never the task's start.
    """
    from ouroboros.budget_pause import LIVE_PAUSE_STATES, saved_budget_pause

    facts: List[Dict[str, Any]] = []
    wait = stored.get("owner_wait")
    if isinstance(wait, dict) and wait.get("state") == "waiting" and _same_attempt(wait.get("task_attempt"), attempt):
        facts.append(_owner_wait_fact(wait))
    waits = stored.get("model_waits")
    for wait_id in sorted(waits) if isinstance(waits, dict) else []:
        row = waits[wait_id]
        if isinstance(row, dict) and row.get("state") == "waiting" and _same_attempt(row.get("task_attempt"), attempt):
            fact = {"kind": "model", "since": _iso_text(row.get("started_at")) or None,
                    "reason": str(row.get("reason") or ""), "role": str(row.get("role") or "")}
            if _iso_text(row.get("reset_at")):
                fact["reset_at"] = _iso_text(row.get("reset_at"))
            facts.append(fact)
    pause = saved_budget_pause(stored)
    if (isinstance(pause, dict) and pause.get("state") in LIVE_PAUSE_STATES
            and _same_attempt(pause.get("task_attempt"), attempt)):
        facts.append(_pause_fact(pause, stored.get("owner_pause")))
    return facts


def _queue_hold_facts(task: Dict[str, Any], stored: Dict[str, Any], waiting: List[Dict[str, Any]],
                      view: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """The owner's current stop and words, including tree precedence and release authority."""
    if view is None:
        from ouroboros.work_stop import stop_presentation
        view = stop_presentation({**stored, **task}, {"owner": stored.get("owner_pause") or {}})
    stop, entry = view["stop"], view["reason"]
    if not stop and not view["refusal"] and entry["code"] != "earlier_work_unconfirmed":
        return []
    kind = {"pause": "owner_pause", "money": "budget", "authority": "authority"}.get(stop.get("cause"), "hold")
    prior = next((fact for fact in waiting if fact.get("kind") == kind), {})
    waiting[:] = [fact for fact in waiting if fact.get("kind") not in {"owner_pause", "budget", "authority", "hold", "unknown"}]
    fact = {**prior, "kind": kind, "reason": entry["code"], "text": entry["text"],
            "release": view["release"], "since": (_iso_text(entry.get("since")) or iso_from_epoch(entry.get("since"))
                                                  or prior.get("since")),
            **({"refusal": view["refusal"]} if view["refusal"] else {})}
    if kind == "authority" and (cause := (task.get("_budget_pause") or {}).get("cause")):
        fact["cause"] = cause
    if kind == "owner_pause":
        fact["state"] = str(stop.get("state") or "")
        if by := _pause_by(stop):
            fact["by"] = by
    predecessor = ((task.get("metadata") or {}).get("continuation") or {}).get("predecessor_task_id")
    if view["waiting"] and predecessor:
        fact["tasks"] = [str(predecessor)]
    return [fact]


def _roster_stop_record(task: dict, stored: dict, attempt: Any) -> dict:
    """The roster lists current holds, not the old pause now queued to continue.

    Only a row that offers a Resume door can carry a false one: a sleep (and an
    unsettled writer hold) is ``release: none`` — it never asks the owner for a
    Resume, and a sleep stays the sleep until its own grant is consumed, so
    hiding its row here would hide a real wait instead of a false request.
    """
    from ouroboros.owner_wait import governing_continuation
    from ouroboros.work_stop import reason_policy
    from supervisor.task_admission import _exact_resume_granted

    pause = stored.get("budget_pause")
    if (not isinstance(pause, dict) or type(attempt) is not int or attempt < 1
            or not pause.get("pause_id")
            or governing_continuation(task) != "exact_pause" or not _exact_resume_granted(task, None, existing=stored)):
        return stored
    if reason_policy(_recorded_reason(pause)).get("release") == "none":
        return stored  # a true wait (a sleep, an unsettled writer): no Resume door, no false request
    handoff, grant = task["_budget_pause_resume"], pause["grant"]
    # The one-shot IDs bind older handoffs too. Any recorded attempt or generation must agree.
    for record, key in ((task, "_attempt"), (stored, "task_attempt"), (pause, "task_attempt"), (handoff, "task_attempt")):
        if key in record and (type(record[key]) is not int or record[key] != attempt):
            return stored
    for record, key, stamp in ((pause, "pause_generation", "pause_generation"), (grant, "generation", "grant_generation")):
        if key in record and stamp in handoff and record[key] != handoff[stamp]:
            return stored
    if "source_ref" in handoff and "source_ref" in pause and handoff["source_ref"] != pause["source_ref"]:
        return stored
    return {key: value for key, value in stored.items() if key != "budget_pause"}


def _live_trees(root: pathlib.Path, snapshot: Dict[str, Any], gaps: Optional[List[str]] = None,
                ) -> Dict[str, Dict[str, Any]]:
    """What each task tree holds beyond its root, by the tree's root id: the queue's helper rows, its live
    ``members`` for executor-observation matching (without opening a separate tree), the open delegated runs
    (``work_projection._open_runs``) and ``starts`` -- every open (invocation, lookup_only) pair this same read
    saw, recorded on each tree the read knows. Listing and display are separate questions (#3428): a tree is
    LISTED only while a helper row or an open run reaches it, never for a start alone; a root's own row
    answers its start set without opening any door. A read that could not decode every row flags each tree
    ``starts_partial``: possibly short, never a complete list. Never raises; unreadable custody is named in ``gaps``."""
    from supervisor.owner_pause_control import warm_paused_member

    trees: Dict[str, Dict[str, Any]] = {}
    members: Dict[str, set] = {}

    def tree(root_id: str) -> Dict[str, Any]:
        return trees.setdefault(root_id, {"running": [], "pending": 0, "runs": []})

    for status_key in ("running", "pending"):
        for row in snapshot.get(status_key) or []:
            task = row.get("task") if isinstance(row, dict) else None
            if not isinstance(task, dict):
                continue
            task_id = str(row.get("id") or task.get("id") or "")
            root_id = str(task.get("root_task_id") or "").strip()
            # A row that states no root is its own tree's root (``task_results.resolve_task_lineage``).
            own = root_id or str(task.get("original_task_id") or task_id)
            if task_id:
                members.setdefault(own, set()).add(task_id)
            if root_id and root_id != task_id:
                # A member parked warm under its root's Pause holds its worker, but its stack waits.
                if status_key == "running" and not warm_paused_member(row):
                    tree(root_id)["running"].append(task_id)
                else:
                    tree(root_id)["pending"] += 1
            elif own:
                # The root's own row keeps no listing open -- its own row is the door -- but this read answers
                # for that tree's start set too, so `_tree_tails` says what ONE snapshot saw (#3428).
                tree(own)
    try:
        from ouroboros.delegate_custody_current import open_work_custody
        from ouroboros.gateway.work_projection import _open_runs  # D01->D11 is lazy-only

        state, starts, unreadable = open_work_custody(root)
        for root_id, runs in _open_runs(root, state).items():
            entry = tree(root_id)
            entry["runs"].extend(runs)
            entry["members"] = members.get(root_id, ())
        # A start, accepted or not, is a fact on its task and lists no tree: it attaches only to a tree this read
        # already holds. What is DISPLAYED beside such an entry is every open (invocation, lookup_only) pair it saw
        # -- a request that binds between the roster's reads keeps its unconfirmed form instead of falling out
        # of both, and a tree the read answered needs no second read to say so.
        for root_id, invocations in starts.items():
            entry = trees.get(root_id)
            if entry is not None:
                entry["starts"] = list(invocations)
        for entry in trees.values():
            entry.setdefault("starts", [])
        if unreadable:
            # A row this read could not decode belongs to an unknown tree: every start set it listed may be
            # short. That is an incompleteness the tails name on their row, never an empty list read as absence.
            for entry in trees.values():
                entry["starts_partial"] = True
            if gaps is not None:
                gaps.append("delegated_custody_unavailable")
    except Exception:
        log.debug("Live trees: delegated custody unreadable", exc_info=True)
        if gaps is not None:
            gaps.append("delegated_custody_unavailable")
    return trees


def _handoff_reader(root: Any, roots: Any):
    """``model_handoffs`` of one tree for ``_tree_tails``, over ONE read of every named tree's unanswered model sends
    (``trees_model_requests``: the only states a tail names, the paused display's own read), made when the first tree
    asks and never before. A tree that read did not name, and every tree when that read fails as a whole, reads its
    own as before: one failure never hides another tree's tail. One tree's own read walks its whole attempt history,
    so a roster of N waiting trees asked N such walks."""
    named, sent, tried = {str(tree) for tree in roots}, {}, []

    def of(root_id: str) -> List[Dict[str, Any]]:
        from ouroboros.owner_pause import trees_model_requests
        from supervisor.continuation_admission import model_handoffs

        if not tried:
            tried.append(True)
            try:
                sent.update(trees_model_requests(root, named | {root_id}))
            except Exception:
                log.debug("Roster: the shared read of unanswered model sends failed; each tree reads its own", exc_info=True)
        return model_handoffs(root, root_id, **({"attempts": sent[root_id]} if root_id in sent else {}))
    return of


def _tree_tails(root: Any, tree: Optional[Dict[str, Any]], fence: Any, root_task_id: str = "", *,
                unavailable: Any = None, handoffs: Any = None) -> List[Dict[str, Any]]:
    """The card and roster share the typed run, its member's observation (plus what the body's dated record last saw,
    in past words, for a worker with no observer) and the words for each tail. Unbound starts come from the tree's
    own ``_live_trees`` custody read whenever that read built the entry -- one coherent snapshot -- and fall back to
    a fresh read with gap disclosure only when ``starts`` was not recorded. ``handoffs``: a roster's shared
    ``_handoff_reader``; without one the tree reads its own model handoffs."""
    from ouroboros.gateway import work_status as ws  # D01->D11 is lazy-only
    from ouroboros.gateway.work_projection import (
        _typed_unbound, observe_member_runs, unbound_run_tails, unconfirmed_stops,
    )
    from ouroboros.task_results import load_task_result

    tree = tree or {"running": [], "runs": []}
    fence = fence if isinstance(fence, dict) and fence.get("state") in {"requested", "paused"} else {}
    parked = {str(task) for task in fence.get("parked_members") or ()}
    runs = []
    observed = {}
    for entry in tree["runs"]:
        try:
            owner = load_task_result(pathlib.Path(root), str(entry.task_id)) if entry.task_id else None
        except Exception:
            owner = None  # an unreadable owner proves no failure: the observation below still speaks
        stops = unconfirmed_stops(root, str(entry.task_id), owner) if entry.task_id else None
        kind, state = ws.run_tail(getattr(entry, "source", ""), owner,
                                  stop_unknown=stops is None or str(entry.run_id) in stops,
                                  start_state=getattr(entry, "resume_start_state", None))
        run = {"run_id": str(entry.run_id), "kind": kind, "state": state}
        runs.append(run)
        if kind == "run" and str(entry.task_id or "") in tree.get("members", ()):
            observed[(str(entry.task_id), str(entry.run_id), str(getattr(entry, "invocation_id", "") or ""))] = run
    if observed:
        observe_member_runs(root, observed, recorded=True)
    from supervisor.continuation_admission import model_handoffs
    root_task_id = root_task_id or str(fence.get("root_task_id") or "")
    entries = tree.get("starts")
    if fence and root_task_id:
        if entries is None:
            # No start set was recorded for this entry by the read that made it: only a fresh read knows.
            starts, gap = unbound_run_tails(root, root_task_id)
            runs.extend(starts)
            if gap and unavailable is not None:
                unavailable["unbound_starts"] = gap
        else:
            # Both forms come from ONE custody read (``_live_trees``): beside a paused tree every open form
            # stands, exactly the card's pending set (``work_projection._project``), and a request that binds
            # after the snapshot still names the run nobody can confirm rather than nothing (#3428).
            runs.extend(_typed_unbound(invocation) for invocation, _lookup_only in entries)
    elif entries:
        # A listed tree's accepted lookup-only starts (#3428), named by the custody read: runs nobody can
        # confirm until the request binds, exactly as the work projection says them.
        runs.extend(_typed_unbound(invocation) for invocation, lookup_only in entries if lookup_only)
    if entries is not None and tree.get("starts_partial") and unavailable is not None:
        # The recorded set may be short: a row this read could not decode belongs to an unknown tree. That is
        # said on the row, never read as an empty list -- including where the short set extended nothing.
        unavailable["unbound_starts"] = "custody_rows_undecodable"
    tails = ws.work_tails([task for task in tree["running"] if task not in parked], runs,
                          reviewing=fence.get("state") == "paused" and bool(fence.get("finishing_reviews")))
    return tails + (ws.model_tails((handoffs or (lambda tree_id: model_handoffs(root, tree_id)))(root_task_id))
                    if root_task_id else [])


def _presence_task(task: Dict[str, Any]) -> bool:
    """A Presence turn by its seed mark or its stored provenance (a runner-started author has no mark)."""
    m = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    return bool(task.get("_presence_turn") or task.get("source") == "presence" or isinstance(m.get("presence"), dict))


def _compact_root(task_id: str, task: Dict[str, Any], *, status: str,
                  canonical_root: Optional[pathlib.Path] = None,
                  queue_row: Optional[Dict[str, Any]] = None,
                  trees: Optional[Dict[str, Dict[str, Any]]] = None,
                  results: Optional[Dict[str, Any]] = None, handoffs: Any = None) -> Dict[str, Any]:
    """One roster row; ``results``: every listed root's stored result from ONE read (``load_task_results``);
    ``handoffs``: the roster's ``_handoff_reader``."""
    row = {
        "task_id": task_id,
        "title": str(task.get("title") or "").strip(),
        "chat_id": task.get("chat_id"),
        "project_id": str(task.get("project_id") or ""),
        "status": status,
        "drive_root": str(task.get("child_drive_root") or task.get("drive_root") or ""),
        # The owner's live conversation wherever it runs: not a Presence turn, not a turn handed to the pool.
        "direct_chat": bool(execution_kind(task) == "direct" and not _presence_task(task)),
    }
    queue_row = queue_row if isinstance(queue_row, dict) else {}
    # Focus is durably written before the supervisor projection event.  Read
    # that carrier here as well, so a lost/queued event cannot make the live
    # catalogue silently stale.  The event remains a latency optimisation,
    # never the sole publication path.
    focus = compact_focus(task.get("focus"))
    stored: Dict[str, Any] = {}
    if canonical_root is not None:
        try:
            loaded = (results or {}).get(task_id)
            failure = (results or {}).get("_unavailable") or (loaded.get("_refused") if isinstance(loaded, dict) else None)
            if failure is not None:
                raise failure
            stored = loaded if isinstance(loaded, dict) else {}
            if stored.get("status"):
                if str(stored.get("status")) in SETTLED_STATUSES:
                    # The queue snapshot lags the durable result: a root that
                    # already settled has no LIVE focus, whatever the stale
                    # projection row still carries.
                    focus = None
                else:
                    # Waiting (owner question, model quota, budget pause) is
                    # still this root's active work: its dated focus stays.
                    stored_focus = compact_focus(stored.get("focus"))
                    if stored_focus is not None and stored_focus.get("author_task_id") == task_id:
                        focus = stored_focus
        except Exception as exc:
            row["unavailable"] = {"task_result": type(exc).__name__}
            stored = {}
    if focus is not None and focus.get("author_task_id") == task_id:
        row["focus"] = focus
    # Host facts the records already hold -- each only when recorded.
    if not row["title"] and str(stored.get("title") or "").strip():
        row["title"] = str(stored["title"]).strip()
    suggested = str(stored.get("suggested_name") or task.get("suggested_name") or "").strip()
    if suggested and suggested != row["title"]:
        row["suggested_name"] = suggested
    started = (iso_from_epoch(queue_row.get("started_at")) or _iso_text(task.get("started_at"))
               or _iso_text(stored.get("started_at")))
    if started:
        row["started_at"] = started
    carriers = {key: stored[key] for key in _ORIGIN_CARRIERS if stored.get(key)}
    origin = _clean_origin(task.get("origin")) or typed_origin({**task, **carriers})
    if origin:
        row["origin"] = origin
    # A settled root waits on nothing, whatever a lagging snapshot still lists.
    settled = str(stored.get("status") or "") in SETTLED_STATUSES
    from ouroboros.live_works import root_present_fields
    present = root_present_fields(canonical_root, task_id, task, stored, settled=settled)
    if "unavailable" in present:
        row.setdefault("unavailable", {}).update(present.pop("unavailable"))
    row.update(present)
    attempt = queue_row.get("attempt") or task.get("_attempt")
    stop_record = _roster_stop_record(task, stored, attempt) if status == "pending" else stored
    from ouroboros.work_stop import stop_presentation
    view = stop_presentation({**stop_record, **task}, {"owner": stored.get("owner_pause") or {}})
    waiting = [] if settled else _waiting_facts(stop_record, attempt)
    if not settled:
        waiting += _queue_hold_facts(task, stop_record, waiting, view=view)
    # Who keeps its lane, as the queue published it beside the row (the chooser's own gates decided it is the cause).
    if not settled and isinstance(queue_row.get("lane_wait"), dict):
        row["lane_wait"] = dict(queue_row["lane_wait"])
    if view["stop"] or view["refusal"]:
        row.update(stop=view["stop"], release=view["release"], refusal=view["refusal"])
    if waiting:
        row["waiting"] = waiting
        # Only a waiting root lists its tails; a failed read leaves the other tails intact.
        unavailable = row.get("unavailable", {})
        tails = _tree_tails(canonical_root, (trees or {}).get(task_id), stored.get("owner_pause"), task_id, unavailable=unavailable,
                            handoffs=handoffs)
        if tails:
            row["tails"] = tails
        if unavailable:
            row["unavailable"] = unavailable
    return row


def independent_roots(drive_root: pathlib.Path) -> Dict[str, Any]:
    """Every host-listed active independent root, compact (id, title, room, status).

    Rows come from the queue snapshot (running, then pending), inline moved authors from the Presence census.
    Subagents (a parent or the subagent role) are not independent roots. ``incomplete`` combines missing/unreadable/stale
    snapshots, incomplete Presence observations, unreadable bindings and delegated custody. Never raises.
    """
    root = pathlib.Path(drive_root)
    snapshot = _load_queue_snapshot(root)
    observation = queue_snapshot_observation(snapshot)
    gaps: List[str] = []
    trees = _live_trees(root, snapshot, gaps)
    listed: List[tuple] = []  # (task_id, task, status, queue_row), in roster order
    seen: set[str] = set()
    if not (snapshot.get("_snapshot_missing") or snapshot.get("_snapshot_invalid")):
        for status_key in ("running", "pending"):
            for row in snapshot.get(status_key) or []:
                if not isinstance(row, dict):
                    continue
                task = row.get("task") if isinstance(row.get("task"), dict) else {}
                task_id = str(row.get("id") or task.get("id") or "").strip()
                # A carried Presence turn's lane row is its place's (the census below lists it once moved); the
                # saved work of a moved turn the queue keeps or the pool continues is a root like any queued one.
                carried = (execution_kind(task) == "presence"
                           and (task.get("_execution_owner") or {}).get("lane") == "conversation")
                if (
                    not task_id or task_id in seen or carried
                    or str(task.get("parent_task_id") or "").strip()
                    or str(task.get("delegation_role") or "") == "subagent"
                ):
                    continue
                seen.add(task_id)
                listed.append((task_id, task, status_key, row))
    from ouroboros.conversation_lease import resolved_presence_turns
    from ouroboros.store_bindings import one_read

    # Live Presence authors moved to a Project join the ONE read of every listed root's result (B10 L3).
    presence = resolved_presence_turns(root)
    moved = [fact["task_id"] for fact in presence["roots"] if fact["state"] == "running" and fact["task_id"] not in seen]
    results = load_task_results(root, [task_id for task_id, *_rest in listed] + moved)
    handoffs = _handoff_reader(root, {*(task_id for task_id, *_rest in listed), *moved})  # the rows this list draws
    with one_read():  # every listed root's room from one read of the bindings, never one per root
        rows: List[Dict[str, Any]] = [
            _compact_root(task_id, task, status=status, canonical_root=root, queue_row=queue_row, trees=trees, results=results,
                          handoffs=handoffs)
            for task_id, task, status, queue_row in listed]
        rows += _moved_presence_roots(root, presence, seen, trees, gaps, results=results, handoffs=handoffs)
    return {
        "roots": rows,
        "presence_turns": presence["roots"],
        "incomplete": not bool(observation.get("fresh")) or bool(gaps) or any(row.get("unavailable") for row in rows),
        "queue_snapshot": observation,
    }


def _moved_presence_roots(root: pathlib.Path, presence: Dict[str, Any], seen: set, trees: Dict[str, Any],
                          gaps: List[str], *, results: Optional[Dict[str, Any]] = None,
                          handoffs: Any = None) -> List[Dict[str, Any]]:
    """Live inline Presence authors a move bound to a Project, wherever they run (``resolved_presence_turns``):
    Project works addressed like any root. An unmoved turn stays its place's, never a roster row."""
    from ouroboros.projects_registry import project_id_for_task

    if not presence["complete"]:
        gaps.append("presence_observation_incomplete")
    rows = []
    for fact in presence["roots"]:
        task_id = fact["task_id"]
        if task_id in seen or fact["state"] != "running":
            continue
        try:
            moved = project_id_for_task(root, task_id, strict=True)
        except Exception:
            gaps.append("presence_binding_unreadable")
            continue
        if moved:
            seen.add(task_id)
            rows.append({**_compact_root(task_id, fact["row"], status="running", canonical_root=root, trees=trees,
                                         results=results, handoffs=handoffs),
                         "inline_presence": True})
    return rows


def unlisted_live_work(drive_root: pathlib.Path, listed: set) -> List[Dict[str, Any]]:
    """Live work whose own root is not a listed root: helpers that outlived their ended lead (the queue's running
    and waiting counts), and what of the tree still runs as the owner's card types it (``tails``: helpers its
    Pause has not parked, external runs, review work, runs nobody can confirm). Facts only, never a tell_task
    target (``independent_roots`` stays the address book). Never raises; an unreadable source yields no rows (the
    roster discloses freshness)."""
    from ouroboros.projects_registry import project_binding_for_task
    from ouroboros.task_results import load_task_result
    from ouroboros.work_stop import stop_presentation

    root = pathlib.Path(drive_root)
    try:
        snapshot = _load_queue_snapshot(root)
    except Exception:
        log.debug("Unlisted live work: queue snapshot unreadable", exc_info=True)
        snapshot = {}
    rows = []
    live = _live_trees(root, snapshot)
    handoffs = _handoff_reader(root, live.keys() - set(listed))  # one read for every unlisted tree, when one asks
    for root_id, tree in sorted(live.items()):
        if root_id in listed:
            continue
        if not (tree["running"] or tree["pending"] or tree["runs"]):
            # An entry this read made only to ANSWER the tree's start set (the root's own row) keeps no work of
            # its own running: no phantom row (#3428).
            continue
        unavailable = {}
        try:
            stored = load_task_result(root, root_id, strict=True) or {}
        except Exception as exc:
            stored, unavailable = {}, {"task_result": type(exc).__name__}
        try:  # a moved root's tree lives in its Project, whatever room its own row still names
            binding = project_binding_for_task(root, root_id, strict=True) or {}
        except Exception as exc:
            binding, unavailable = {}, {**unavailable, "project": type(exc).__name__}
        view = stop_presentation({**stored, "id": root_id}, {"owner": stored.get("owner_pause") or {}})
        rows.append({"work_id": root_id, "title": str(stored.get("suggested_name") or stored.get("title") or ""),
                     "room": {"chat_id": binding.get("project_chat_id") or stored.get("chat_id"),
                              "project_id": str(binding.get("project_id") or stored.get("project_id") or "")},
                     **({"waiting": waiting} if (waiting := _queue_hold_facts({"id": root_id}, stored, [], view=view)) else {}),
                     **({"stop": view["stop"], "release": view["release"], "refusal": view["refusal"]}
                        if view["stop"] or view["refusal"] else {}),
                     "root_status": str(stored.get("status") or "unknown"), "helpers_running": len(tree["running"]),
                     "helpers_waiting": tree["pending"], "tails": _tree_tails(root, tree, stored.get("owner_pause"), root_id, unavailable=unavailable,
                                                                                  handoffs=handoffs),
                     **({"unavailable": unavailable} if unavailable else {})})
    return rows


def host_listed_independent_root(drive_root: pathlib.Path, task_id: str) -> Optional[Dict[str, Any]]:
    """The roster row for ``task_id``, or None when the host lists no such root."""
    wanted = str(task_id or "").strip()
    if not wanted:
        return None
    try:
        roster = independent_roots(drive_root)
        for row in roster.get("roots") or []:
            if row["task_id"] != wanted:
                continue
            # Freshness is an observation disclosed by the roster, not a new
            # addressability gate.  The existing host-listed target predicate
            # remains authoritative for exact-live messaging.
            return {**row, "projection_observation": {
                "queue_snapshot": roster.get("queue_snapshot"),
                "incomplete": bool(roster.get("incomplete")),
            }}
        return None
    except Exception:
        return None


def independent_message_target(
    drive_root: pathlib.Path, task_id: str, effective: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Existing listed roots, or an exact source-bound inline Presence mailbox.

    Presence stays outside the owner-addressable roster. Its retained RUNNING
    record admits a peer write, not a claim that another process is alive or has
    read it; the shared execution observation travels with the write receipt.
    A moved author is listed (``_moved_presence_roots``) yet answers as this same mailbox.
    """
    listed = host_listed_independent_root(drive_root, task_id)
    if listed is not None and not listed.get("inline_presence"):
        return listed
    from ouroboros.dialogue_provenance import presence_record_binding, presence_target_record

    record = presence_target_record(drive_root, task_id) or {}
    metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    observation = effective.get("execution_observation") or {}
    if (record.get("_is_direct_chat") is not True or record.get("source") != "presence"
            or str(record.get("task_id") or "") != task_id
            or str(effective.get("task_id") or "") != task_id
            or str(record.get("status") or "") != "running"
            or not presence_record_binding(record) or not metadata.get("presence_event_identity")
            or not isinstance(observation, dict) or observation.get("kind") != "presence"
            or observation.get("state") not in {"active", "unknown"}):
        return None
    return {"task_id": task_id, "target_kind": "inline_presence",
            "execution_observation": dict(observation)}


def _facts_fingerprint(row: Dict[str, Any]) -> str:
    """Recorded names, start, origin, waits and tails, and the sources this read could not open: absolute
    values, so a heartbeat never churns them while a gap that moves to another row does."""
    facts = {key: row[key] for key in ("suggested_name", "started_at", "origin", "waiting", "tails", "open_questions",
                                     "project_admission_hold", "lane_wait", "recorded_status", "project_name",
                                     "unavailable", "stop", "release", "refusal")
             if row.get(key)}
    return json.dumps(facts, ensure_ascii=False, sort_keys=True, separators=(",", ":")) if facts else ""


def roster_fingerprint(roster: Dict[str, Any], *, exclude: str = "") -> tuple:
    rows = tuple(sorted(
        (row["task_id"], row["title"], str(row.get("chat_id")), row["project_id"], row["status"],
         bool(row.get("direct_chat")), row.get("drive_root", ""), focus_fingerprint(row.get("focus")),
         _facts_fingerprint(row))
        for row in roster.get("roots") or [] if row["task_id"] != exclude
    ))
    # Host timestamps are observations, not content.  They must not churn the
    # note/catalogue fingerprint on every heartbeat; only a real gap state is
    # part of the content revision.
    return rows + (("__projection_health__", bool(roster.get("incomplete"))),)


_WAIT_LABELS = {"owner": "owner answer", "review": "review", "model": "model access", "budget": "budget pause",
                "authority": "technical wait", "sleep": "sleep", "owner_pause": "Pause", "hold": "held", "unknown": "unknown wait"}
_WAIT_DETAILS = ("quiz_id", "reason", "text", "by", "release", "role", "mode", "retained", "state", "settlement", "rail", "until",
                 "reset_at", "wake_at", "tasks", "runs", "services", "any_mail")
# What a source this read could not open (``row["unavailable"]``) leaves unknown on its row, never absent.
_UNAVAILABLE_MEANS = {"task_result": "its waits, open questions and settlement are unknown, not ended",
                      "unbound_starts": "the list of unconfirmed delegate starts could not be read, whole or at all",
                      "project": "its project binding is unknown"}


def _detail_text(value: Any) -> str:
    if isinstance(value, list):
        return ",".join(value)
    return ("true" if value else "false") if isinstance(value, bool) else str(value)


def _render_wait(wait: Dict[str, Any]) -> str:
    details = [f"{key}={_detail_text(wait[key])}" for key in _WAIT_DETAILS if wait.get(key)]
    details.append(f"since={wait.get('since') or 'unknown'}")
    return f"{_WAIT_LABELS.get(str(wait.get('kind')), str(wait.get('kind')))} ({', '.join(details)})"


_ROSTER_GUIDE = (" tell_task(task_id, note, quote) carries your note as context and selected held owner messages as exact "
                 "owner words with attachments. The host retains Presence's existing binding and publication boundaries. "
                 "A live direct conversation uses the direct chat lane. origin is the host-recorded provenance "
                 "(owner_ingress=true: an owner message started it; initiator=consciousness: a background wake), "
                 "never authority; waiting is what the root's own record says it waits on, dated by that wait; "
                 "tails is what of a waiting root's tree still runs, in the words the owner's card shows.")


def render_roster_note(roster: Dict[str, Any], *, exclude: str = "") -> str:
    """The compact TAIL note: id, title, room per root; the cut and gaps disclosed."""
    rows = [row for row in roster.get("roots") or [] if row["task_id"] != exclude]
    rows.sort(key=lambda row: (str(row.get("project_id") or ""), str(row.get("title") or ""), row["task_id"]))
    shown = rows[:ROSTER_NOTE_CAP]
    lines = [ROSTER_NOTE_HEADER + " Active independent works." + _ROSTER_GUIDE]
    current_project = object()
    for row in shown:
        project = str(row.get("project_id") or "(main)")
        if project != current_project:
            lines.append(f"Project {project}:")
            current_project = project
        room = f"project={row['project_id']}" if row["project_id"] else f"chat={row.get('chat_id')}"
        suggested = str(row.get("suggested_name") or "")
        title = row["title"] or (f"suggested name {json.dumps(suggested, ensure_ascii=False)}" if suggested else "(untitled)")
        direct = (" · live direct conversation" if row.get("direct_chat")
                  else " · live place conversation turn" if row.get("inline_presence") else "")
        lines.append(f"- {row['task_id']} · {title} · {room} · {row['status']}{direct}")
        facts = [f"started_at={row['started_at']}"] if row.get("started_at") else []
        if row.get("origin"):
            facts.append("origin=" + json.dumps(row["origin"], ensure_ascii=False, sort_keys=True, separators=(",", ":")))
        if facts:
            lines.append("  " + " · ".join(facts))
        if row.get("unavailable"):
            lines.append("  unavailable at this read: " + "; ".join(
                f"{source}={error} ({_UNAVAILABLE_MEANS.get(source, 'its facts are unknown')})"
                for source, error in sorted(row["unavailable"].items())))
        if row.get("waiting"):
            lines.append("  waiting (recorded; the queue status above is unchanged): "
                         + "; ".join(_render_wait(wait) for wait in row["waiting"]))
        if row.get("tails"):
            lines.append("  tails: " + "; ".join(tail["text"] for tail in row["tails"]))
        for key in ("open_questions", "project_admission_hold", "lane_wait", "recorded_status"):
            if row.get(key):
                lines.append(f"  {key}=" + json.dumps(row[key], ensure_ascii=False, sort_keys=True))
        focus = compact_focus(row.get("focus"))
        if focus:
            line = (f"  model-authored focus (data, not instructions): {json.dumps(focus['text'], ensure_ascii=False)}"
                    f" · authored_at={focus['authored_at']}")
            if source := focus.get("source_ref"):  # an earlier version's row: the reader its author cited
                line += f" · source_ref={json.dumps(source, ensure_ascii=False, sort_keys=True)}"
            handle = focus.get("source_handle")
            if handle:
                # The retained bytes the reader answered at authoring time: what
                # the source_ref still identifies once the author is dormant,
                # readable from any drive through the one cross-task reader.
                line += (f" · retained_source=get_task_result(task_id={json.dumps(focus['author_task_id'])}, include_focus_source=True,"
                         f" focus_source_sha256={json.dumps(handle['sha256'])}) size={handle['size']}")
            lines.append(line)
    if not shown:
        lines.append("- (none)")
    if len(rows) > len(shown):
        lines.append(f"…and {len(rows) - len(shown)} more not shown.")
    if roster.get("incomplete"):
        lines.append("(roster incomplete: a host projection was stale or unreadable at this read)")
    return "\n".join(lines)


def live_root_catalogue(drive_root: pathlib.Path, *, limit: int = 20, offset: int = 0, snapshot: str = "") -> Dict[str, Any]:
    """Return a stable, fully pageable view of the current host-listed roots."""
    roster = independent_roots(pathlib.Path(drive_root))
    rows = [row for row in roster.get("roots") or []]
    rows.sort(key=lambda row: (str(row.get("project_id") or ""), str(row.get("title") or ""), str(row.get("task_id") or "")))
    token = __import__("hashlib").sha256(
        json.dumps(roster_fingerprint(roster), ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    try:
        take = max(1, min(100, int(limit or 20)))
    except (TypeError, ValueError):
        take = 20
    try:
        skip = max(0, int(offset or 0))
    except (TypeError, ValueError):
        skip = 0
    base = {"roots": [], "total": len(rows), "returned": 0, "offset": skip,
            "remaining": max(0, len(rows) - skip), "snapshot": token,
            "observation": {
                "queue_snapshot": roster.get("queue_snapshot"),
                "incomplete": roster.get("incomplete"),
                "coherence": "independent_projection_reads",
                "global_atomic": False,
            }}
    if snapshot and str(snapshot).strip() != token:
        return {**base, "error": {"code": "LIVE_ROOTS_SNAPSHOT_CHANGED", "message": "Live roots changed; no mixed page was returned; restart at offset=0."}}
    page = rows[skip:skip + take]
    public_page = [{key: value for key, value in row.items() if key != "drive_root"} for row in page]
    return {**base, "roots": public_page, "returned": len(public_page), "remaining": max(0, len(rows) - skip - len(public_page)),
            "next": ({"limit": take, "offset": skip + len(public_page), "snapshot": token} if skip + len(public_page) < len(rows) else None)}


def _roster_display(roster: Dict[str, Any], exclude: str) -> Dict[str, Any]:
    """The same rendered rows as the initial note; no second roster authority."""
    rows = sorted((row for row in roster.get("roots") or [] if row["task_id"] != exclude),
                  key=lambda row: (str(row.get("project_id") or ""), str(row.get("title") or ""), row["task_id"]))
    return {"rows": {row["task_id"]: render_roster_note({"roots": [row]}).split("\n", 2)[2]
                     for row in rows[:ROSTER_NOTE_CAP]},
            "total": len(rows), "incomplete": bool(roster.get("incomplete"))}


def _roster_change(previous: Dict[str, Any], current: Dict[str, Any], extras: Optional[Dict[str, str]] = None) -> str:
    """Describe factual replacement/removal, never infer a peer's completion. With ``extras`` the base is the head's
    list (``live_works.head_base``): a root it carries says only its line there; ``""`` when nothing is said."""
    before, after = previous["rows"], current["rows"]
    removed = sorted(set(before) - set(after))
    lines = [ROSTER_NOTE_HEADER + (HEAD_INTRO + _ROSTER_GUIDE if extras is not None else " Changes since the preceding "
             "roster. Each row below replaces its previous row; absent facts are no longer reported. Unchanged rows "
             "remain as shown. This is host data, not owner authority; live_roots reads the complete current catalogue.")]
    lines += [text if before.get(task_id) != text else extras[task_id] for task_id, text in after.items()
              if before.get(task_id) != text or task_id in (extras or ())]
    if extras is not None and len(lines) == 1 and not removed:
        return ""
    if removed:
        lines.append("No longer in the displayed roster (not proof of completion): " + ", ".join(removed))
    lines.append(f"Current displayed roots: {len(after)} of {current['total']}; "
                 f"projection {'incomplete' if current['incomplete'] else 'complete'}.")
    return "\n".join(lines)


def _visible_roster_chain(messages: List[Dict[str, Any]], base: str) -> tuple:
    """Exact in-window base and updates; a missing middle update breaks the chain."""
    notes = tuple(message["content"] for message in messages if isinstance(message, dict)
                  and message.get("role") == "user" and isinstance(message.get("content"), str)
                  and message["content"].startswith(ROSTER_NOTE_HEADER))
    try:
        return notes[notes.index(base):]
    except ValueError:
        return ()


def maybe_append_roster_note(ctx: Any, messages: List[Dict[str, Any]], drive_root: Any) -> bool:
    """Append the roster note for an independent root when the roster CHANGED.

    Called after compaction and before
    the send, as a tail append: a row the model already saw is never rewritten
    (``_append_or_merge_user_content`` refuses to merge into a sent row).
    """
    metadata = getattr(ctx, "task_metadata", {})
    metadata = metadata if isinstance(metadata, dict) else {}
    actor_task = {"metadata": metadata, "_presence_turn": bool(getattr(ctx, "_presence_turn", False)),
                  "_presence_origin": getattr(ctx, "_presence_origin", None)}
    if (str(metadata.get("parent_task_id") or "").strip()
            or str(metadata.get("delegation_role") or "") == "subagent"
            or is_presence_task(actor_task) or presence_caller_binding(ctx) is not None):
        return False
    task_id = str(getattr(ctx, "task_id", "") or "")
    canonical = pathlib.Path(str(
        metadata.get("budget_drive_root") or getattr(ctx, "budget_drive_root", "") or drive_root or ""
    ) or ".")
    try:
        roster = independent_roots(canonical)
    except Exception:
        return False
    current_note = render_roster_note(roster, exclude=task_id)
    current = _roster_display(roster, task_id)
    latest = _latest_roster_note(messages)
    prior = getattr(ctx, "_peer_roster_display", None)
    # Only the LATEST roster representation in the transcript counts: after
    # roster A → B → A the old A row must not suppress the fresh A tail, or the
    # model keeps reading B.  A note may stand alone or have been merged into an
    # unsent owner row (string or text blocks); either form is one representation.
    if latest == current_note:
        ctx._peer_roster_display = {"value": current, "base": current_note, "last": current_note,
                                   "chain": _visible_roster_chain(messages, current_note)}
        return False
    # A delta is usable only while its exact full base AND every update remain
    # visible. A reclaimed link cannot be supplied by a process-local cache.
    base_visible = (isinstance(prior, dict) and bool(prior.get("chain"))
                    and _visible_roster_chain(messages, prior["base"]) == prior["chain"]
                    and prior.get("head") in (None, (head_works(messages) or ("",))[0]))
    if base_visible and latest == prior.get("last"):
        if prior["value"] == current:
            return False
        changed_note = _roster_change(prior["value"], current)
        if len(changed_note) < len(current_note):
            current_note = changed_note
        else:
            prior = None  # A complete small snapshot is cheaper than its delta.
    else:
        prior = None
        # No note in view: the head's list of running works is the base while it stays in view (``live_works``).
        if not latest and (head := head_base(messages, roster, task_id, current["rows"])):
            note = _roster_change({"rows": head[1]}, current, head[2])
            if not note:
                return False  # every root stands in the head as it is now: nothing is said twice
            if len(note) < len(current_note):
                current_note, prior = note, {"base": note, "head": head[0]}
    # A standalone host row remains identifiable after history reclaim. Never
    # merge it with unsent owner text: that loses its representation boundary.
    messages.append(bound_host_row(ROSTER_UPDATE_NAME if prior is not None else ROSTER_SNAPSHOT_NAME, current_note))
    base = prior["base"] if prior is not None else current_note
    ctx._peer_roster_display = {"value": current, "last": current_note, "base": base,
                               "chain": _visible_roster_chain(messages, base), "head": (prior or {}).get("head")}
    return True


def _latest_roster_note(messages: List[Dict[str, Any]]) -> str:
    """The most recent [INDEPENDENT_ROOTS] note text present in the transcript, or ''."""
    for message in reversed(messages):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, list):
            content = "\n".join(str(block.get("text") or "") for block in content
                                if isinstance(block, dict) and block.get("type") == "text")
        text = str(content or "")
        start = text.find(ROSTER_NOTE_HEADER)
        if start < 0:
            continue
        # A merged row carries the note as its tail (or whole body); take from the
        # header to the end and compare that exact representation.
        return text[start:].rstrip("\n")
    return ""


def durable_descendant_of(drive_root: pathlib.Path, task_id: str, task: Dict[str, Any], ancestor_id: str, *,
                          max_hops: int = 64) -> bool:
    """Follow the durable parent chain; shared-root labels are not ancestry proof
    (the descendant half of ``forward_to_worker``'s addressability)."""

    from ouroboros.task_status import load_effective_task_result

    current_id = str(task_id or "")
    current = task if isinstance(task, dict) else {}
    seen = {current_id}
    for _hop in range(max_hops):
        parent_id = str(current.get("parent_task_id") or "").strip()
        if not parent_id:
            return False
        if parent_id == ancestor_id:
            return True
        if parent_id in seen:
            return False
        seen.add(parent_id)
        current = load_effective_task_result(drive_root, parent_id)
        if not current:
            return False
        current_id = parent_id
    return False

def peer_relation_to(status_drive_root: pathlib.Path, current_task_id: str, metadata: Dict[str, Any], tid: str,
                     data: Dict[str, Any]) -> str:
    """``parent`` / ``sibling`` / ``tree`` when ``tid`` is the caller's parent,
    shares its parent, or shares its durable tree root (the blackboard's own
    ``root_task_id`` scope: a cousin, an uncle, the root itself, a predecessor's
    child reached by a continuation root), else ``""``. The caller's own lineage
    comes from its task metadata, falling back to its durable result; a caller
    with no parent is a root and its own tree. A recipient with no root carrier
    and no parent is its own root (a direct-chat root); a missing sibling root
    is never inferred, and a recipient in another root is never a peer even
    when the parent ids coincide. Shared-root labels grant context, never
    ancestry: relay and steering keep ``durable_descendant_of``."""
    from ouroboros.task_status import load_effective_task_result

    if tid == current_task_id:
        return ""
    caller_parent = str(metadata.get("parent_task_id") or "").strip()
    caller_root = str(metadata.get("root_task_id") or "").strip()
    if not caller_parent or not caller_root:
        own = load_effective_task_result(status_drive_root, current_task_id) or {}
        caller_parent = caller_parent or str(own.get("parent_task_id") or "").strip()
        caller_root = caller_root or str(own.get("root_task_id") or "").strip()
    if not caller_root and not caller_parent:
        caller_root = current_task_id
    if not caller_root:
        return ""
    recipient_parent = str(data.get("parent_task_id") or "").strip()
    recipient_root = str(data.get("root_task_id") or "").strip()
    if not recipient_root and not recipient_parent:
        recipient_root = tid
    if recipient_root != caller_root:
        return ""
    if caller_parent and tid == caller_parent:
        return "parent"
    if caller_parent and recipient_parent == caller_parent:
        return "sibling"
    return "tree"


def peer_contribution_admission(status_drive_root: pathlib.Path, current_task_id: str, metadata: Dict[str, Any],
                                tid: str, data: Dict[str, Any], *, relayed_from: str = "") -> tuple:
    """``(relation, refusal)`` for a ``forward_to_worker`` recipient that is not
    the caller's descendant (serial addressed turns, peer contributions).

    ``relation`` is a ``PEER_RELATION_LABELS`` key (``parent``/``sibling``/``tree``)
    when the recipient is a peer inside the caller's tree and the write may proceed. ``refusal`` is a typed ``ToolResult``
    when it IS a peer but relay was asked (an ancestor-only act), or its
    cancellation is pending, or that state cannot be read: a peer holds no
    authority over the recipient, so it never writes blind — the fail-soft
    ``cancel_pending`` read the tool already made answers "no cancel" for an
    unreadable carrier, and ancestor steering and independent roots keep that
    path. ``("", None)`` means the recipient is no peer at all.
    """
    from ouroboros.cancel_intents import cancel_pending
    from ouroboros.owner_mailbox import PEER_RELATION_LABELS
    from ouroboros.tools.tool_result import ToolResult

    relation = peer_relation_to(status_drive_root, current_task_id, metadata, tid, data)
    if not relation:
        return "", None
    if relayed_from:
        return "", ToolResult(status="blocked", code="LEGACY_BLOCKED", text=(
            f"⚠️ TASK_FORBIDDEN: a relayed message reaches only your own descendants; "
            f"task {tid} is {PEER_RELATION_LABELS[relation]['receipt']} — relay is an ancestor-only act."))
    try:
        pending = cancel_pending(status_drive_root, tid, strict=True)
    except Exception:
        log.debug("peer contribution: strict cancel-state read failed for %s", tid, exc_info=True)
        return "", ToolResult(status="unavailable", code="LEGACY_UNAVAILABLE", text=(
            f"⚠️ TASK_CANCEL_STATE_UNAVAILABLE: task {tid}'s cancellation state could not be "
            "read, so this peer contribution was NOT written; retry once it is readable."))
    if pending:
        return "", ToolResult(status="blocked", code="LEGACY_BLOCKED", text=(
            f"⚠️ TASK_CANCEL_PENDING: task {tid} has a pending cancellation — the supervisor "
            "is tearing it down; the message was NOT delivered."))
    return relation, None
