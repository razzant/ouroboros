"""A task's delegated runs under one pause policy: observe, stop its own, or stop all.

The ONE observer body behind the loop-side pause, the supervisor-side Resume
grant, the owner Pause's settle tick and the writer census (owner Q8; owner
2026-10-07 fork 1 = A). A FRESH custody read, never a pause row's saved
summary; stops go through the verified cancel seam and their outcomes are
recorded per run. ``requested`` and ``unknown`` are not death: the run stays
under the task's custody and no second writer may start over it.
"""

from __future__ import annotations

import json
import logging
import pathlib
import time
from typing import Any, Dict, List, Optional

from ouroboros.delegate_registration_policy import independent_review_without_apply, review_owned_source

log = logging.getLogger(__name__)

# The one duty a return states: on the line of the run it is about, only while nobody confirmed that run's end, and on
# every line that cannot say which run that is.
NO_SECOND_WRITER = "never start a second writer over it"
MAY_STILL_RUN = f"it may still be running; {NO_SECOND_WRITER}"
ANY_MAY_STILL_RUN = "never start a second writer over a run whose end is not confirmed"

# External-run stop outcomes as recorded on the pause row (independent facts,
# never collapsed into one boolean).
EXTERNAL_RUNNING = "running"
EXTERNAL_STOP_REQUESTED = "stop_requested"
EXTERNAL_STOP_CONFIRMED = "stop_confirmed"
EXTERNAL_STOP_UNKNOWN = "stop_unknown"

# The three stop policies one observer translates (owner 2026-10-07 fork 1 = A):
# observe every run; stop the task's OWN runs and let its already-started
# critics finish (the owner's Pause, its settle tick and its Resume); stop all
# (the budget rail). No harness name, surface table or timer decides it: a run
# is a critic only by its recorded custody ``source``
# (``delegate_registration_policy.review_owned_source``).
STOP_POLICY_OBSERVE = "observe_only"
STOP_POLICY_TASK_OWNED = "stop_task_owned"
STOP_POLICY_ALL = "stop_all"
STOP_POLICIES = frozenset({STOP_POLICY_OBSERVE, STOP_POLICY_TASK_OWNED, STOP_POLICY_ALL})


def observe_task_runs(root: Any, task_id: str, *, reason: str = "budget_resume_uncovered_cost",
                      read_error: str = "", request_stop: bool = True,
                      pause_tree: str = "", stop_policy: Optional[str] = None,
                      prior: Optional[Dict[str, Any]] = None,
                      returning: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The ONE observer body behind the loop-side pause and the supervisor-side grant.

    A FRESH custody read for ``task_id`` on ``root`` (never a pause row's saved
    summary), requesting a stop for every run the policy names — pre-terminal
    subscription cost coverage cannot be proved from the ledger (owner Q8), so
    its remaining cost is uncovered/unknown while it runs — and recording the
    typed outcome through the verified cancel seam. ``requested`` and
    ``unknown`` are NOT death: the run stays under this task's custody and no
    second writer may be started over it. An unreadable custody store
    (``read_error`` from the caller, or the replay failing here) is a typed
    ``custody_read=failed`` observation, never an empty (clean-looking) list.

    ``stop_policy`` is the one translator: ``observe_only`` reports every open
    run ``running``; ``stop_task_owned`` (the owner's Pause, owner 2026-10-07
    fork 1 = A) cancels the task's own runs with their work retained by the
    engine and OBSERVES its already-started critics (``review_owned=True``
    rows, never cancelled); ``stop_all`` (the budget rail) cancels every run.
    ``request_stop`` is the historical boolean spelling of the two extremes.
    ``prior`` is this same pause's earlier observation: a run whose stop it
    already issued is only re-READ (terminal or absent confirms it), never
    cancelled again — a repeated control is neither proof nor progress.
    ``returning`` is the queued row an explicit Resume would give its own open runs back to: they are proved from the
    very rows this read found (``sleep_custody.observe_warm_return``), never from a second one.
    """
    if stop_policy is None:
        stop_policy = STOP_POLICY_ALL if request_stop else STOP_POLICY_OBSERVE
    if stop_policy not in STOP_POLICIES:
        raise ValueError(f"unknown stop policy: {stop_policy!r}")
    runs: List[Any] = []
    pending_rows: List[Dict[str, Any]] = []
    if not read_error:
        try:
            from ouroboros import delegate_custody as custody

            mine = str(task_id or "")
            # ONE store read feeds both projections: a START_REQUESTED that becomes
            # STARTED between two reads must land in one of them (Astra 6fe5 #1).
            # The store answers or raises; a raise is UNKNOWN custody, never "no
            # open runs" (Astra run-a882315dbcd7 #2).
            from ouroboros.delegate_custody_current import task_snapshot
            from ouroboros.delegate_invocation import decision_facts
            from ouroboros.delegate_resume import address

            view = task_snapshot(pathlib.Path(root), mine)
            runs = [run for run in view["runs"].values() if not getattr(run, "settled", True)]
            pending = view["pending"]
            # A START_REQUESTED whose response was lost has no run id yet but may
            # be a live remote writer: unknown custody, never absence (#3).
            # Every projected row also carries the custody facts a purpose-bound
            # reader may filter on: the registering ``source`` and whether the
            # row is an independent review without candidate-apply possibility
            # (``delegate_registration_policy``). The census itself never filters.
            pending_rows = [{"run_id": "", "invocation_id": str(row.get("invocation_id") or ""), "task_id": mine,
                             **({"ordinary_start": start} if (start := address(row)) else {}), **decision_facts(row),
                             "route": str(row.get("route") or ""),
                             "cost_coverage": "unproven_preterminal", "stop_policy": "reconcile_first",
                             "review_owned": review_owned_source(row.get("source")),
                             "source": str(row.get("source") or ""),
                             "independent_review": independent_review_without_apply(row),
                             "state": EXTERNAL_STOP_UNKNOWN, "stop_outcome": "pending_invocation_unbound",
                             "detail": ""} for row in pending]
        except Exception as exc:
            log.warning("External custody rows unreadable for %s", task_id, exc_info=True)
            read_error = f"{type(exc).__name__}: {str(exc)[:200]}"
    if read_error:
        # Held as UNKNOWN on the pause row: the grant re-reads custody and
        # refuses while it stays unreadable (never "no runs").
        return {"runs": [], "observed_at": time.time(), "custody_read": "failed",
                "error": read_error, "coverage_basis": "custody_unreadable"}
    if not runs:
        if pending_rows:
            return {"runs": pending_rows, "observed_at": time.time(), "custody_read": "ok",
                    "coverage_basis": "pending_invocations_unbound"}
        return {"runs": [], "observed_at": time.time(), "custody_read": "ok", "coverage_basis": "no_open_runs"}

    from ouroboros.delegate_custody import TERMINAL_STATES

    def accepted_activity(run: Any) -> str:
        first = getattr(run, "resume_start_state", None)
        return (getattr(run, "terminal_state", "") or first) if first is not None else ""

    def _row(run: Any, **fields: Any) -> Dict[str, Any]:
        state = accepted_activity(run)
        activity = ({"state": "terminal", "stop_outcome": "awaiting_collection"} if state in TERMINAL_STATES else
                    {"state": EXTERNAL_STOP_UNKNOWN, "stop_outcome": "accepted_activity_unknown"} if state == "unknown" else {})
        return {"run_id": str(getattr(run, "run_id", "") or ""), "task_id": str(task_id),
                "invocation_id": str(getattr(run, "invocation_id", "") or ""),
                "terminal_state": str(getattr(run, "terminal_state", "") or ""),
                "terminal_source": getattr(run, "terminal_source", {}) or {},
                "interaction_source": getattr(run, "interaction_source", {}) or {},
                "pending_interaction_ids": getattr(run, "pending_interaction_ids", []) or [],
                "output_complete": bool(getattr(run, "output_complete", False)),
                "patch_captured": bool(getattr(run, "patch_captured", False)),
                "ledger_recorded": bool(getattr(run, "ledger_recorded", False)),
                "route": str(getattr(run, "route", "") or getattr(run, "route_id", "") or ""),
                "cost_coverage": "unproven_preterminal", "stop_policy": "observe_only",
                "review_owned": review_owned_source(getattr(run, "source", "")),
                "source": str(getattr(run, "source", "") or ""),
                "independent_review": independent_review_without_apply(run),
                "state": EXTERNAL_RUNNING, "stop_outcome": "", "detail": "", **activity, **fields}

    if stop_policy == STOP_POLICY_TASK_OWNED:
        # All Pause consumers (cold, warm, recovered and ended) share this policy edge.
        # Older run rows may omit their tree. The addressed task still carries its lineage.
        from ouroboros.owner_pause import fence_closed, read_fence
        from ouroboros.task_results import load_task_result
        try:
            tree = pause_tree or str((load_task_result(root, mine, strict=True) or {}).get("root_task_id") or mine)
            fence = read_fence(root, tree)
            if fence_closed(fence) and fence.get("observe_only"):
                stop_policy = STOP_POLICY_OBSERVE
        except Exception as exc:
            return {"runs": [], "custody_read": "failed", "error": str(exc), "observed_at": time.time(),
                    "coverage_basis": "pause_authority_unreadable"}
    if stop_policy == STOP_POLICY_OBSERVE:
        observed = {"runs": [_row(run) for run in runs] + pending_rows, "observed_at": time.time(),
                    "custody_read": "ok", "coverage_basis": "observed_without_stop_request"}
        try:
            from ouroboros.sleep_custody import observe_return, observe_warm_return
            body = observe_return(root, str(task_id), observed)
            if not body and returning is not None:
                body = observe_warm_return(root, returning, observed, runs)
            if body:
                observed["body_custody"] = body
        except Exception:
            log.debug("Return body observation unavailable for %s", task_id, exc_info=True)
        return observed
    stopping = [run for run in runs if accepted_activity(run) not in TERMINAL_STATES
                and (stop_policy == STOP_POLICY_ALL or not review_owned_source(getattr(run, "source", "")))]
    # The owner's exception: an already-started critic finishes the same check
    # separately; it is observed beside the task's own stopped runs, never cancelled.
    rows = [_row(run) for run in runs if run not in stopping]
    issued = {str(row.get("run_id") or "") for row in ((prior or {}).get("runs") or [])
              if isinstance(row, dict) and row.get("stop_policy") == "request_stop"
              and not str(row.get("stop_outcome") or "").startswith("not_issued")}
    from ouroboros.delegate_custody_reconcile import note_remote_stop_intent

    for run in stopping:
        if run.run_id not in issued:
            note_remote_stop_intent(run)
    gateway = None
    if stopping:
        try:
            from ouroboros.gateways.claudexor import ClaudexorGateway

            gateway = ClaudexorGateway()
            gateway.handshake()
        except Exception as exc:
            log.warning("Budget pause cannot reach the harness gateway to request stops: %s", exc)
            gateway = None
    from ouroboros.execution_domain import EngineClients

    engines = EngineClients(lambda: gateway, attach=False)  # each run's stop goes to the engine it runs on (``execution_domain``)
    try:
        from ouroboros import delegate_custody as custody

        for run in stopping:
            row = _row(run, stop_policy="request_stop", review_owned=False)
            run_id = row["run_id"]
            engine = engines.reach(run)
            if engine is None:
                row.update(state=EXTERNAL_STOP_UNKNOWN, stop_outcome=(
                    "requested_unverified_gateway_unavailable" if run_id in issued
                    else "not_issued_gateway_unavailable"))
            else:
                try:
                    result = (_reread_requested_stop(root, engine, run) if run_id in issued
                              else custody.cancel_and_verify(pathlib.Path(root), engine, run, reason))
                    outcome = str(result.get("outcome") or "")
                    row.update(stop_outcome="not_issued" if result.get("control_owed") else outcome,
                               detail=str(result.get("detail") or ""))
                    if outcome == custody.CANCEL_CONFIRMED:
                        row["state"] = EXTERNAL_STOP_CONFIRMED
                    elif outcome == getattr(custody, "CANCEL_REQUESTED", "requested"):
                        row["state"] = EXTERNAL_STOP_REQUESTED
                    else:
                        row["state"] = EXTERNAL_STOP_UNKNOWN
                except Exception as exc:
                    row.update(state=EXTERNAL_STOP_UNKNOWN, stop_outcome=f"error:{type(exc).__name__}",
                               detail=str(exc)[:300])
            rows.append(row)
    finally:
        engines.drop()
        if gateway is not None:
            try:
                gateway.close()
            except Exception:
                log.debug("Gateway close after pause stop requests failed", exc_info=True)
    # Open runs still get their stop requests; unbound invocations ride beside them.
    return {"runs": rows + pending_rows, "observed_at": time.time(), "custody_read": "ok",
            "coverage_basis": "preterminal_subscription_coverage_unprovable"}


def _reread_requested_stop(root: Any, gateway: Any, run: Any) -> Dict[str, Any]:
    """Re-READ a run whose stop this pause already issued: no second control.

    Only a terminal read-back (settled through the existing custody writer) or
    the owning daemon store answering it has no such run confirms the stop; anything else
    keeps the earlier ``requested`` fact, and an unreachable read is unknown.
    """
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_resume import recovered_cancel_detail, recovered_cancel_store, stop_read_run
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    recovered = getattr(run, "resume_start_state", None) is not None
    if recovered and not recovered_cancel_store(gateway, run, for_stop=True):
        return {"outcome": "unverified", "detail": "The run's owning store was not verified."}
    try:
        detail = stop_read_run(gateway, run.run_id)
    except ClaudexorUnavailable as exc:
        if custody.daemon_says_absent(exc, gateway=gateway, run=run):
            custody.close_absent_run(pathlib.Path(root), gateway, run, "get_run_absent", absence=exc)
            return {"outcome": custody.CANCEL_CONFIRMED, "detail": "absent"}
        return {"outcome": "unverified", "detail": f"{exc.code}: {exc}"}
    if (custody.names_another_run(detail, run.run_id)
            or recovered and not recovered_cancel_detail(gateway, run, detail, for_stop=True)):
        return {"outcome": "unverified", "detail": "read-back belongs to another run"}
    if custody.is_terminal(detail):
        custody.settle_run(pathlib.Path(root), gateway, run, detail)
        return {"outcome": custody.CANCEL_CONFIRMED, "detail": "terminal"}
    prior = getattr(run, "_recovered_cancel", "")
    if prior and prior != custody.CANCEL_REQUESTED:
        return {"outcome": custody.CANCEL_FAILED if prior == custody.CANCEL_FAILED else "unverified",
                "detail": "The earlier cancellation is unconfirmed. The run is still open."}
    return {"outcome": custody.CANCEL_REQUESTED, "detail": "stop requested earlier; run not terminal yet"}


def task_owned_runs_open(external: Dict[str, Any]) -> bool:
    """Whether an observation still holds work the owner's Pause must see stopped.

    Unreadable custody is open. A run the Pause spares (``review_owned``) is
    never counted; every other run counts until its stop is CONFIRMED —
    ``requested`` and ``unknown`` keep the member unsettled and its Resume refused.
    """
    if (external or {}).get("custody_read") != "ok":
        return True
    return any(isinstance(run, dict) and not run.get("review_owned")
               and str(run.get("state") or "") != EXTERNAL_STOP_CONFIRMED
               for run in (external or {}).get("runs") or [])


def tree_owned_custody(root: Any, tree: str, *, bound_only: bool = False, transaction=None) -> set:
    """The tasks of ``tree`` holding ordinary delegated work that may still execute: a bound run custody has not
    settled (a cascade Stop's search, ``delegate_custody_reconcile.tree_open_runs``) or, unless ``bound_only``, a start
    with no run bound yet, which that search cannot see. A review panel's is never named. One read; unreadable
    raises."""
    from ouroboros.delegate_custody_current import tree_closure

    closure = tree_closure(root, str(tree), transaction=transaction)
    runs = {run.task_id for run in closure["unfinished"].values() if not run.settled and not run.review_owned}
    starts = () if bound_only else (str(row.get("task_id") or "") for row in closure["pending"]
                                    if not review_owned_source(row.get("source")))
    return {*runs, *starts} - {""}


# --- one owner Pause's participants (#1562) ----------------------------------------------
# The census above is liveness: it decides Resume, and a settled run leaves it for good. The
# owner's Pause also keeps, on its own pause row or warm wait and under that record's existing
# compare-and-set, every run or unbound start its observations named, with the stop it chose,
# so its Resume can say what became of each. A new Pause starts its own list. A list begun on a
# record its Pause had already observed without one (an older body, a dead worker's stops) or
# grown from an unreadable custody read is ``episode_runs_partial``: its gap stays stated.
_PARTICIPANT_KEYS = ("run_id", "invocation_id", "route", "review_owned")
_DETAILED = 8  # participants described in full; the rest are named with their reader
PARTIAL_KEY = "episode_runs_partial"
PARTIAL_LINE = ("- this Pause's participant list is partial: a run it stopped that settled before the list "
                "began is not named here")


def episode_runs(prior: Any, observation: Any) -> List[Dict[str, Any]]:
    """The participants after one more observation (or participant list) of the same Pause.

    Never fewer: a start seen unbound and later bound is one row (its invocation id), and
    a stop this Pause chose keeps its latest outcome, which an observe-only read never erases.
    """
    rows = [dict(row) for row in (prior if isinstance(prior, list) else []) if isinstance(row, dict)]
    for run in ((observation or {}).get("runs") or []) if isinstance(observation, dict) else []:
        run_id = str(run.get("run_id") or "") if isinstance(run, dict) else ""
        invocation = str(run.get("invocation_id") or "") if isinstance(run, dict) else ""
        if not (run_id or invocation):
            continue
        row = next((row for row in rows if (run_id and row.get("run_id") == run_id)
                    or (invocation and row.get("invocation_id") == invocation)), None)
        if row is None:
            rows.append(row := {})
        row.update({key: run[key] for key in _PARTICIPANT_KEYS if run.get(key) not in (None, "")})
        if run.get("stop_policy") == "request_stop" or run.get("stop_requested"):
            row.update(stop_requested=True, stop_outcome=str(run.get("stop_outcome") or row.get("stop_outcome") or ""))
    return rows


def episode_fields(record: Any, observation: Any, *, starts: bool = False) -> Dict[str, Any]:
    """The participant fields a writer stores on ``record`` (a pause row or warm ``owner_pause``)
    after one more observation. ``starts``: this observation begins the Pause's list (its park, or
    its first look at a record it never observed); a record without a list is otherwise one the
    Pause observed before it was kept, so the result is partial, never whole."""
    record = record if isinstance(record, dict) else {}
    prior = record.get("episode_runs")
    partial = (record.get(PARTIAL_KEY) is True or (not isinstance(prior, list) and not starts)
               or (isinstance(observation, dict) and observation.get("custody_read") not in (None, "ok")))
    return {"episode_runs": episode_runs(prior, observation), **({PARTIAL_KEY: True} if partial else {})}


# --- what an owner Pause's ended members left running (#2669) ------------------------------
# A member that ended parks nowhere: no pause row or warm wait of its own will ever take this stop, and writing one
# onto its terminal row would invent a pause it never entered. The root's fence keeps one record per such member,
# shaped like a warm ``owner_pause``. Only the facts a later look reads back and a Resume names: every launch gate
# reads this fence.
ENDED_MEMBER_RUNS = "ended_member_runs"
_ENDED_RUN_FACTS = ("run_id", "invocation_id", "route", "review_owned", "state", "stop_policy", "stop_outcome")


def member_stop_record(row: Any, fence_id: str) -> Dict[str, Any]:
    """What a member's own park recorded under this same Pause (its pause row or warm ``owner_pause``): a member that
    ends after parking hands over the stops it issued and its participants. ``{}`` for any other Pause's record."""
    row = row if isinstance(row, dict) else {}
    cold = row.get("budget_pause") if isinstance(row.get("budget_pause"), dict) else {}
    wait = row.get("owner_wait") if isinstance(row.get("owner_wait"), dict) else {}
    warm = wait.get("owner_pause") if isinstance(wait.get("owner_pause"), dict) else {}
    for record, own in ((cold, cold.get("owner_fence_id")), (warm, warm.get("fence_id"))):
        if fence_id and own == fence_id and isinstance(record.get("external_runs"), dict):
            return record
    return {}


def ended_member_record(record: Any, observation: Dict[str, Any]) -> Dict[str, Any]:
    """One ended member's record after one more observation; a list without a beginning stays partial."""
    runs = [{key: run[key] for key in _ENDED_RUN_FACTS if run.get(key) not in (None, "")}
            for run in observation.get("runs") or [] if isinstance(run, dict)]
    return {"external_runs": {"runs": runs, "observed_at": observation.get("observed_at"),
                              "custody_read": observation.get("custody_read"),
                              "coverage_basis": observation.get("coverage_basis")},
            **episode_fields(record, observation, starts=not record)}


def _ended_member_lines(ctx: Any, root: Any, record: Any) -> str:
    """The root actor's lines for the runs its Pause reached on members already ended, read from current custody.
    Each names its starter; nothing there is offered as this task's own (``episode_disclosure``'s ``reader``)."""
    from ouroboros.owner_pause import _member_coordinates, read_fence, root_actor

    drive, tree, reader = _member_coordinates(ctx)
    record = record if isinstance(record, dict) else {}
    try:
        fence = read_fence(drive or root, tree)
        kept = fence.get(ENDED_MEMBER_RUNS) if isinstance(fence.get(ENDED_MEMBER_RUNS), dict) else {}
        named = str(record.get("owner_fence_id") or record.get("fence_id") or "")
        if not kept or (named and named != fence.get("fence_id")) or not root_actor(drive or root, tree, reader):
            return ""
    except Exception as exc:
        return (f"- this Pause's record of its ended members is unreadable ({type(exc).__name__}): "
                f"what became of the runs they left is UNKNOWN; {ANY_MAY_STILL_RUN}")
    members = {member: item for member, item in kept.items() if isinstance(item, dict) and item.get("episode_runs")}
    lines = [PARTIAL_LINE] if any(item.get(PARTIAL_KEY) is True for item in members.values()) else []
    lines += [episode_disclosure(root, member, item["episode_runs"], reader=reader)
              for member, item in sorted(members.items())]
    return "\n".join(lines)


def owner_pause_runs(ctx: Any, record: Any, observation: Any = None) -> str:
    """The participant lines of the owner Pause ``record`` belongs to: its own row (reason
    ``owner``) or a record the Pause kept its list on (a sleep or technical pause whose runs it
    stopped). ``""`` for any other pause, whose own disclosure stands unchanged."""
    from ouroboros.owner_pause import REASON_OWNER

    record = record if isinstance(record, dict) else {}
    if record.get("reason") != REASON_OWNER and not isinstance(record.get("episode_runs"), list):
        return ""
    return paused_runs_notice(ctx, record, observation)


def paused_runs_notice(ctx: Any, record: Any, observation: Any = None) -> str:
    """A Resume's lines for one owner Pause record (a cold row or a warm ``owner_pause``).

    A record without a whole list (written before lists were kept, or ``episode_runs_partial``)
    says so: runs that settled before its list began are named nowhere here, a gap, not their absence."""
    recorded = isinstance(record, dict) and isinstance(record.get("episode_runs"), list)
    participants = episode_runs(record.get("episode_runs") if recorded else None, observation)
    gap = "" if recorded and record.get(PARTIAL_KEY) is not True else PARTIAL_LINE + "\n"
    try:
        from ouroboros.delegate_custody import custody_root

        root = custody_root(ctx)
    except Exception as exc:
        return (f"{gap}- custody root unresolvable ({type(exc).__name__}): what became of "
                + (", ".join(_name(row) for row in participants) or "this Pause's runs") + f" is UNKNOWN; {ANY_MAY_STILL_RUN}")
    ended = _ended_member_lines(ctx, root, record)
    own = "" if ended and not participants else episode_disclosure(
        root, str(getattr(ctx, "task_id", "") or ""), participants)
    return gap + "\n".join(part for part in (own, ended) if part)


def episode_disclosure(root: Any, task_id: str, participants: Any, *, reader: str = "") -> str:
    """What became of one Pause's participants, from current custody (settled included) and
    each run's locally verified retained terminal source. No engine call or paid round; nothing
    here continues, replaces or grants anything: engine facts are evidence, not authorization.
    ``task_id`` started them; another ``reader`` (a root over its ended member) is told so, and only its doors."""
    rows = [row for row in participants if isinstance(row, dict)] if isinstance(participants, list) else []
    if not rows:
        return "- none named"
    reader = reader or str(task_id)
    each = ('delegate_wait(run_id="...") reads each run' if reader == str(task_id)
            else f'get_task_result("{task_id}") reads them')
    try:
        from ouroboros.delegate_custody_current import task_snapshot

        view = task_snapshot(pathlib.Path(root), str(task_id))
    except Exception as exc:
        return (f"- custody unreadable now ({type(exc).__name__}): what became of "
                + ", ".join(_name(row) for row in rows) + f" is UNKNOWN; {each}; {ANY_MAY_STILL_RUN}")
    pending = {str(item.get("invocation_id") or ""): item for item in view["pending"] if isinstance(item, dict)}
    lines = [_participant_line(root, task_id, row, view["runs"], pending, reader) for row in rows[:_DETAILED]]
    if len(rows) > _DETAILED:
        lines.append(f"- {len(rows) - _DETAILED} more, not detailed here: "
                     + ", ".join(_name(row) for row in rows[_DETAILED:]) + f"; {each}; {ANY_MAY_STILL_RUN}")
    return "\n".join(lines)


def _name(row: Dict[str, Any]) -> str:
    return f"run {row['run_id']}" if row.get("run_id") else f"start {row.get('invocation_id') or '?'}"


def passed_reviews_notice(observation: Any) -> str:
    """What a sleep's return names of the independent reviews its Resume did not wait for
    (``budget_resume._resume_custody_refusal``): open when the Resume was granted, never a writer of this work.
    ``""`` for none. The words speak of that grant's observation, which this return does not read again; a row
    the observation tried to stop carries that attempt's recorded outcome word, sent or not."""
    rows = [row for row in (observation or {}).get("runs") or [] if isinstance(row, dict)
            and row.get("independent_review") is True and str(row.get("state") or "") != EXTERNAL_STOP_CONFIRMED]
    named = ", ".join(_name(row) + (f" (stop outcome: {row.get('stop_outcome') or 'unrecorded'})"
                                    if row.get("stop_policy") == "request_stop" else "") for row in rows)
    return (f"[SYSTEM NOTICE]\nThis return was granted without waiting for {named}: independent review that cannot "
            "change this work. Its outcome and cost were unresolved at that grant.") if rows else ""


def returned_runs_notice(observation: Any, *, receipt: Any = None) -> str:
    """A sleep's return to its author's own runs: with the body's cold ``receipt``, every run it kept; without it,
    those an explicit Resume proved for a sleep saved only as its worker stopped (``sleep_custody.observe_warm_return``;
    a review that cannot change the work is not among them). ``""`` for any other return."""
    observation, author = observation or {}, "You remain their author and may inspect, answer, message or cancel them"
    if receipt:
        return (f"[SYSTEM NOTICE]\nThe body retained your exact external runs while you slept. {author}; "
                f"{ANY_MAY_STILL_RUN}. Retained output is not consumed or accepted. Current observations: "
                + json.dumps(observation.get("runs") or [], ensure_ascii=False))
    if not observation.get("body_custody"):
        return ""
    own = [row for row in observation["runs"] if row.get("independent_review") is not True]
    return ("[SYSTEM NOTICE]\nThis Resume returned you to your own delegated runs and started none of them again. "
            f"{author}. The stop that saved this sleep may already have asked one to end: that request stands, so it "
            "may end at any moment. Retained output is not consumed or accepted. As this Resume observed them:"
            + held_run_lines({"runs": own}))


def held_run_lines(observation: Dict[str, Any]) -> str:
    """A return's list of the delegated runs its task holds, each line on a new one: a start without a run id by its
    invocation; a review that cannot change the work said as that; any other run without a confirmed end as a writer to
    keep clear of. "none" only of a custody that was read."""
    lines = ""
    for row in (row for row in observation.get("runs") or [] if isinstance(row, dict)):
        state, outcome = str(row.get("state") or ""), str(row.get("stop_outcome") or "")
        ended = state == EXTERNAL_RUNNING and str(row.get("terminal_state") or "")  # its engine terminal was observed
        observed = outcome == "awaiting_collection" or ended and row.get("terminal_source")
        kept = row.get("output_complete") or row.get("review_owned")  # collected, or its panel's to collect
        lines += (f"\n- {_name(row)}: " + (f"ended ({ended})" if ended else state)
                  + (("" if kept else "; its output awaits collection") if observed else
                     f" (stop outcome: {outcome})" if outcome else "")
                  + ("; independent review that cannot change this work" if row.get("independent_review") is True else
                     "" if ended or state in {EXTERNAL_STOP_CONFIRMED, "terminal"} else
                     f"; {NO_SECOND_WRITER if state == EXTERNAL_RUNNING else MAY_STILL_RUN}"))
    if observation.get("custody_read", "ok" if "runs" in observation else "failed") != "ok":
        lines += f"\n- custody could not be read, so another run of this work may still be going: {ANY_MAY_STILL_RUN}"
    return lines or "\n- none"


def _participant_line(root: Any, task_id: str, row: Dict[str, Any], runs: Dict[str, Any], pending: dict,
                      reader: str) -> str:
    from ouroboros.delegate_custody import TERMINAL_STATES
    from ouroboros.delegate_custody_current import collection_pending

    run_id, invocation = str(row.get("run_id") or ""), str(row.get("invocation_id") or "")
    run = runs.get(run_id) if run_id else next(
        (entry for entry in runs.values() if invocation and entry.invocation_id == invocation), None)
    review = bool(row.get("review_owned") or getattr(run, "review_owned", False))
    may_run = "it may still be running" if independent_review_without_apply(run or pending.get(invocation) or {}) else MAY_STILL_RUN
    route = str(row.get("route") or getattr(run, "route_id", "") or "")
    foreign = reader != str(task_id)  # a run its ended starter left: live control and its session stay that starter's
    facts = [f"- {_name({'run_id': getattr(run, 'run_id', '') or run_id, 'invocation_id': invocation})}"
             + (f" ({route})" if route else "") + (f", started by ended task {task_id}" if foreign else "") + ": " + (
                 "a review panel's run: its panel owns it and it finishes separately; this Pause did not stop it"
                 if review else f"this Pause requested its stop (stop outcome: {row.get('stop_outcome') or 'unrecorded'})"
                 if row.get("stop_requested") else "this Pause did not request its stop")]
    if run is None:
        if decision := (pending.get(invocation, {}).get("resume_decisions") or {}).get(reader):
            from ouroboros.delegate_resume import risk_words
            writes = may_run == MAY_STILL_RUN and not decision.get("successor_of")  # that one asked for reads alone
            return "; ".join([*facts, *([NO_SECOND_WRITER] if writes else []), risk_words(decision)])
        facts.append((f"no run is bound to start {invocation} yet: its start outcome is UNKNOWN; {may_run}"
                      + ("" if foreign else f'; delegate_start(retry_of="{invocation}") retrieves it without starting another'))
                     if invocation and invocation in pending else
                     f"custody holds no row for it now: its fate is UNKNOWN; {may_run}")
        return "; ".join(facts)
    inspection = (f'get_task_result("{task_id}")' if foreign
                  else f'delegate_wait(run_id="{run.run_id}")')
    if not run.terminal_state and getattr(run, "resume_start_state", None) in TERMINAL_STATES:
        facts.append(f"the start lookup observed {run.resume_start_state}; its terminal output awaits collection")
    elif not run.terminal_state:
        facts.append(f"custody closed it without a recorded engine terminal: what became of its work is UNKNOWN; {may_run}"
                     if run.settled else
                     f"no engine terminal observed yet: {may_run}")
    else:
        facts.append(f"engine terminal: {run.terminal_state}" + (f" ({run.terminal_reason})" if run.terminal_reason else ""))
        if row.get("stop_requested") and run.terminal_state == "succeeded":
            facts.append("it finished on its own; the stop did not end it")
        facts += _retained_terminal(root, task_id, run, inspection)
        facts.append(f"output retained ({'complete' if run.output_complete else 'partial'}, "
                     f"{'read' if run.output_consumed else 'not read yet'})" if run.output_artifact
                     else f"output not collected yet: {inspection} shows what remains"
                     if collection_pending(run) else "no retained output recorded")
        if run.patch_captured or run.patch_disposed in ("applied", "rejected"):  # a lost result was never captured
            facts.append(("patch captured, " if run.patch_captured else "no patch captured, ")
                         + (str(run.patch_disposed) or "awaiting apply or reject") + _decided_by(run, reader))
        if run.superseded_by:
            facts.append(f"already continued by run {run.superseded_by}")
        elif run.patch_apply_pending:
            facts.append("an apply of its patch is ambiguous: inspect it before anything else")
        elif foreign and not review:
            facts.append("continuing its session stays with its starter or a confirmed retry: delegate_start refuses "
                         "any other task; a top-level task may decide its patch "
                         f'(integrate_delegated_patch(run_id="{run.run_id}")) or start a new run')
        elif not review:
            facts.append(f'it may be continued: delegate_start(subagent_id=..., continue_from="{run.run_id}") '
                         "(a configured session omits subagent_id)")
    if not review:
        facts.append(f"inspect: {inspection}")
    return "; ".join(facts)


def _decided_by(run: Any, task_id: str) -> str:
    """Who recorded an apply or reject (#1651), from current custody; a row reduced before the
    disposer was projected says so instead of naming anyone."""
    if run.patch_disposed not in ("applied", "rejected"):
        return ""
    by = run.patch_disposed_by
    return ((" as lost (its private copy was gone with no usable capture)" if run.patch_result_lost else "")
            + (" by this task" if by and by == task_id else f" by task {by}" if by else " (disposer not recorded)"))


def _retained_terminal(root: Any, task_id: str, run: Any, inspection: str) -> List[str]:
    """The engine's own continuation facts from the run's retained terminal source, verified locally."""
    ref = run.terminal_source if isinstance(run.terminal_source, dict) else {}
    if not ref:
        return ["its terminal source was not retained: whether its session can be reused is unknown"]
    try:
        from ouroboros.artifacts import read_actor_source_bytes
        from ouroboros.delegate_continuation import terminal_continuity
        from ouroboros.delegate_custody_usage import summary_of

        detail = json.loads(read_actor_source_bytes(root, str(ref.get("task_id") or task_id), ref))
        facts = terminal_continuity(run.run_id, summary_of(detail if isinstance(detail, dict) else {}))
    except Exception as exc:
        return [f"its retained terminal source failed local verification ({type(exc).__name__}): "
                f"{inspection} shows what remains"]
    lines = [("engine resumable facts: " + json.dumps(facts["resumable"], ensure_ascii=False, sort_keys=True))
             if facts.get("resumable") else "the engine reported no resumable block: whether its session can be reused is unknown"]
    continuity = list(facts.get("continuity") or [])
    if len(continuity) > 3:
        lines.append(f"{len(continuity) - 3} earlier continued tries: {inspection} shows every try")
    return lines + continuity[-3:]
