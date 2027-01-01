"""The model's own sleep: warm or cold, woken by what it chose, or at a time it chose.

A wait whose mode the mind does not name sleeps (``request_default_sleep``, owner Q2=A):
cold once nothing live keeps its process, else warm with what kept it named; an explicit
``in_slot`` keeps the bounded slot wait, and warm/cold stay the model's choice, never a
duration threshold. It names readable tasks (a named task's letter, its end or the host's
notice about it wakes it; ``named_tasks``), own run terminals, own service exits (warm only)
and/or a wake time, any number of each. Without selectors, any addressed mail wakes it.
A named task's record gone after arming wakes the sleep as ``task_wait:unknown:<id>``: the
task wait's own unknown wake, reported lost, never a missing id left out and a silent sleep.
Owner words/controls and typed descendant escalations bypass the selection; mail from
tasks it did not name waits.
A sleeping ``wait_task``/``wait_tasks`` adds its descriptor (``task_wait``,
``native_task_wait``): its all/any mode decides the task terminal over the effective
result its answer reads, a selected child's unseen attention beacon wakes it too and
a selected source lost after arming wakes it as unknown. A sleeping ``delegate_wait``
adds ``run_wait`` (``delegate_supervision``): the task's cancel or spent deadline and a
direct child's attention or terminal wake it too.
A place arrival's typed ``place_arrival.wake`` decides for itself (``owner_mailbox.place_arrival_wake``):
``True`` wakes its author past any selector, ``False`` never wakes, not even any mail; without it, mail.
New questions from any ordinary run THIS author owns also wake it, never a
foreign run or reviewer custody. Exact question sources reach its transcript;
exposure is remembered per run/interaction only after delivery, never an answer.
Legacy continuations without exposure memory may show a pending question once
again; they do not reconstruct it from the latest run's supervision ACK.

Readiness is read from the CANONICAL records every time — the mailbox file,
the task results, the custody rows, the live service registry (execution facts
of the start that was selected) — never from a cursor or a sender-side
latch, so an event that lands between the first check and the park is seen by
the first check after it: the sequence is check → install the wait → recheck.
A failed source read cannot hide another ready source or the chosen time.
If nothing is ready, an explicit source's original error reaches the caller
(pollers keep sleeping; arming raises). Pollers and implicit question reads
(open custody rows only) never wait on store contention; arming still does.
Unavailable implicit observations are logged, not new prerequisites.
A terminal counts once as the stable fact that the task settled (its effective
result: files captured, a retry followed), never as a later enrichment of its result. Readiness while the task cannot
run (no capacity, a lease, money, an owner Pause or a Restart hold) stays
recorded; readiness is never permission to bypass those.

Warm sleep parks the SAME stack through the existing owner wait: a pooled
worker lends its capacity and keeps its folder's lane; a direct turn keeps its
actor. The sleep interval is not execution: it is folded into the one
paused-interval carrier every finite-lifetime reader subtracts (live while
parked), so overlapping exclusions count once and prior elapsed time is kept.
An explicit calendar ``deadline_at`` never moves.
"""

from __future__ import annotations

import contextlib
import datetime
import logging
import pathlib
import time
import uuid
from collections.abc import Mapping
from typing import Any, Dict, Iterator, List

log = logging.getLogger(__name__)

MODE_IN_SLOT = "in_slot"
MODE_WARM = "warm"
MODE_COLD = "cold"
MODES = (MODE_IN_SLOT, MODE_WARM, MODE_COLD)


def _ids(value: Any, name: str) -> List[str]:
    """The selected ids, each once; any number of them (no selection cap: a wait on many runs or
    tasks is the mind's choice)."""
    if value in (None, ""):
        return []
    if not isinstance(value, list) or any(not isinstance(item, str) or not item.strip() for item in value):
        raise ValueError(f"{name} must be a list of ids")
    return list(dict.fromkeys(item.strip() for item in value))


def _wake_at(wake_at: Any, wake_after_sec: Any) -> str:
    """An absolute UTC ISO stamp, or ``""`` for no time wake."""
    from ouroboros.deadline_utils import parse_deadline_ts

    if wake_at not in (None, "") and wake_after_sec not in (None, ""):
        raise ValueError("give wake_at or wake_after_sec, not both")
    if wake_after_sec not in (None, ""):
        seconds = int(wake_after_sec)
        if seconds <= 0:
            raise ValueError("wake_after_sec must be positive")
        stamp = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=seconds)
        return stamp.isoformat()
    if wake_at in (None, ""):
        return ""
    parsed = parse_deadline_ts(str(wake_at))
    if parsed is None:
        raise ValueError("wake_at must be an ISO-8601 time with a timezone")
    return parsed.isoformat()


def _canonical_root(ctx: Any) -> pathlib.Path:
    return pathlib.Path(getattr(ctx, "budget_drive_root", None) or ctx.drive_root)


def named_tasks(sleep: Any) -> List[str]:
    """The tasks a sleep names, each once: its ``tasks``, then the ``senders`` a sleep saved before one list read
    into the same set. Every reader of a saved sleep reads its named tasks here."""
    sleep = sleep if isinstance(sleep, Mapping) else {}
    return [str(task) for task in dict.fromkeys([*(sleep.get("tasks") or ()), *(sleep.get("senders") or ())]) if task]


# What a sleep waits for, said once for the mind (its arming answer, a writer's receipt) and the owner (the work line,
# ``gateway.work_status``): one short clause per kind of its selection, in this order and joined by "or" after
# "Sleeping until", its chosen time last. A named task's letter and end are one clause; a task wait says its own
# terminal rule; a sleep that chose only a time also wakes on any message and says so. A record that saved no selection
# keeps STOP_TEXT's "until it is woken". Browser twin: web/modules/work_status.js SLEEP_CLAUSES (the web fixture pins both).
SLEEP_CLAUSES = {
    "task_or_writes": "“{name}” writes or finishes",
    "tasks_or_writes": ("the task it chose writes or finishes", "one of {count} tasks writes or finishes"),
    "task": "“{name}” finishes",
    "tasks": ("the task it chose finishes", "one of {count} tasks finishes"),
    "all_tasks": "all {count} tasks it chose finish",
    "runs": ("its external run finishes", "one of {count} external runs finishes"),
    "service": "a service it started stops",
    "reviewer": "a reviewer answers",
    "mail": "a message arrives",
    "time": "{time}",
}


def sleep_wake(sleep: Any, names: Mapping[str, str]) -> List[Dict[str, Any]]:
    """The clauses a saved sleep is said by, ``{kind, name|count|at}`` per kind it chose; ``[]`` when it saved none.

    Its named tasks (``named_tasks``) are said once, named only by ``names`` (the work line passes the census's own
    names, never an id): a task it cannot name, or several, read as a count. A task wait (``task_wait``) wakes on its
    own all/any terminal rule and, besides, on any message."""
    sleep = sleep if isinstance(sleep, Mapping) else {}
    tasks, wake, waited = named_tasks(sleep), [], isinstance(sleep.get("task_wait"), Mapping)
    name = names.get(tasks[0]) if len(tasks) == 1 else ""
    if len(tasks) > 1 and waited and sleep["task_wait"].get("mode") == "all_terminal":
        wake.append({"kind": "all_tasks", "count": len(tasks)})
    elif tasks:
        one, many = ("task", "tasks") if waited else ("task_or_writes", "tasks_or_writes")
        wake.append({"kind": one, "name": name} if name else {"kind": many, "count": len(tasks)})
    for key, kind in (("runs", "runs"), ("services", "service"), ("reviewer_slots", "reviewer")):
        if sleep.get(key):
            wake.append({"kind": kind, "count": len(sleep["runs"])} if kind == "runs" else {"kind": kind})
    if sleep.get("any_mail") is True:
        wake.append({"kind": "mail"})
    if sleep.get("wake_at"):
        wake.append({"kind": "time", "at": str(sleep["wake_at"])})
    return wake


def sleep_text(wake: List[Dict[str, Any]], mark: Any = str) -> str:
    """``wake`` (``sleep_wake``) in one sentence, "Sleeping until …", ``""`` for none. ``mark`` sets a name inside its
    clause: the mind reads a task's id as it is; the work line sets a census name apart in its own direction."""
    def said(clause: Dict[str, Any]) -> str:
        phrase = SLEEP_CLAUSES[clause["kind"]]
        phrase = (phrase[0] if clause["count"] == 1 else phrase[1]) if isinstance(phrase, tuple) else phrase
        return phrase.format(name=mark(clause.get("name")), count=clause.get("count"), time=clause.get("at"))

    return "Sleeping until " + " or ".join(map(said, wake)) if wake else ""


def letter_waits(recipient: Any, writer: str) -> str:
    """A writer's receipt (``tools.core_task_mail._forward_to_worker``): the sentence saying that this letter waits
    for its recipient's wake, ``""`` when the recipient is not asleep in its own model sleep or the letter wakes it.

    Read from the recipient's effective record the writer already loaded, no further read: a warm sleep's selection
    rides its waiting ``owner_wait``, a cold one's its paused ``budget_pause``. A letter wakes a sleep that takes any
    mail or names the writer (owner words and a descendant's typed escalation never come this way)."""
    from ouroboros.model_detach import is_detach

    row = recipient if isinstance(recipient, Mapping) else {}
    wait, pause = row.get("owner_wait"), row.get("budget_pause")
    sleep = (wait.get("sleep") if isinstance(wait, Mapping) and wait.get("reason") == "sleep"
             and wait.get("state") == "waiting" and not wait.get("wait_ended_at") else
             pause.get("sleep") if isinstance(pause, Mapping) and pause.get("reason") == "sleep"
             and pause.get("state") == "paused" else None)
    if (not isinstance(sleep, Mapping) or is_detach(sleep) or sleep.get("any_mail") is True
            or str(writer or "") in named_tasks(sleep)):
        return ""
    said = sleep_text(sleep_wake(sleep, {task: task for task in named_tasks(sleep)})).removeprefix("Sleeping until ")
    return (f" Task {row.get('task_id') or ''} is asleep" + (f" until {said}" if said else "")
            + "; this message waits until it wakes.")


def selectors(ctx: Any, *, senders: Any = None, tasks: Any = None, runs: Any = None, services: Any = None,
              wake_at: Any = None, wake_after_sec: Any = None, reviewers: Any = None, selected_runs: list | None = None,
              keep_awake: Any = None) -> Dict[str, Any]:
    """Validate the selected sources; ``ValueError`` names the first bad one.

    Named tasks must be tasks this installation knows (a readable result): ``tasks``, with an older call's
    ``senders`` read into the same list, each checked once; runs must be delegated runs THIS task owns (its
    custody rows); services must be this task's own, pinned to their current start. ``selected_runs``
    receives checked custody, not part of the sleep. ``keep_awake`` False is kept with a wake time alone: until it
    comes this computer may fall asleep (``supervisor/unfinished_work.py``).
    """
    from ouroboros.task_results import load_task_result, validate_task_id

    chosen = {"tasks": list(dict.fromkeys(_ids(tasks, "tasks") + _ids(senders, "senders"))), "runs": _ids(runs, "runs"),
              "wake_at": _wake_at(wake_at, wake_after_sec)}
    if chosen["tasks"]:  # the root is read only when a task id needs checking
        root = _canonical_root(ctx)
        for task_id in chosen["tasks"]:
            validate_task_id(task_id)
            if not load_task_result(root, task_id, strict=True):
                raise ValueError(f"tasks: task {task_id} is unknown")
    if chosen["runs"]:
        owned = _owned_runs(ctx)
        missing = [run_id for run_id in chosen["runs"] if run_id not in owned]
        if missing:
            raise ValueError(f"runs: {', '.join(missing)} are not delegated runs of this task")
        if selected_runs is not None:
            selected_runs.extend(owned[run_id] for run_id in chosen["runs"])
    if chosen["wake_at"] and keep_awake is False:
        chosen["keep_awake"] = False
    pins = _service_pins(ctx, _ids(services, "services"))
    if pins:  # absent otherwise: a sleep without services keeps its existing shape
        chosen["services"] = pins
    chosen["any_mail"] = not (chosen["tasks"] or chosen["runs"] or pins)
    if reviewers is not None:
        chosen.update(reviewer_slots=_ids(reviewers, "reviewers"), reviewers=[])
        chosen["any_mail"] = chosen["any_mail"] and not chosen["reviewer_slots"]
    return chosen


# What pins ONE start of a service: its ``task_id:name`` id is the lookup key a
# stop/start reuses, so the start time and process identity (pid/pgid on the host,
# the backend pid on an executor) tell a replacement apart.
_SERVICE_IDENTITY = ("service_id", "started_at", "pid", "pgid", "backend_pid")


def _service_pins(ctx: Any, names: List[str]) -> List[Dict[str, Any]]:
    from ouroboros.tools import services as registry

    pins = []
    for name in names:
        facts = registry.service_execution_facts(registry._service_key(ctx, name))
        if facts is None:
            raise ValueError(f"services: {name} is not a service of this task")
        pins.append({"name": name, **{key: facts[key] for key in _SERVICE_IDENTITY if key in facts}})
    return pins


def _service_wake(pin: Dict[str, Any]) -> str:
    """``""`` while the pinned start runs; its exit, else ``unknown`` — never success by absence.

    Execution facts only (no readiness work). A record this process no longer holds
    (stopped, replaced by a new start, a registry a Restart did not carry) or cannot
    read is ``unknown``, as is a present record whose backend probe was inconclusive:
    the woken model judges it; nothing counts or times a retry.
    """
    name = str(pin.get("name") or "")
    try:
        from ouroboros.tools.services import service_execution_facts

        facts = service_execution_facts(str(pin.get("service_id") or ""))
    except Exception:
        log.warning("Service %s execution facts unreadable; waking as unknown", name, exc_info=True)
        facts = None
    if not facts or any(facts.get(key) != pin[key] for key in _SERVICE_IDENTITY if key in pin):
        return f"service:{name}:unknown"
    if facts.get("state") == "running":
        return ""
    if facts.get("state") == "exited":
        code = facts.get("returncode")
        return f"service:{name}:exited:{'unknown' if code is None else code}"
    return f"service:{name}:unknown"


def _owned_runs(ctx: Any, held_only: bool = False) -> dict:
    """This task's custody rows: every one for a selected terminal (it may already be
    settled), only the indexed open (``held``) ones for implicit question attention."""
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_custody_current import HELD, runs

    task_id = str(ctx.task_id)
    where, params = ("task_id=? AND state=?", (task_id, HELD)) if held_only else ("task_id=?", (task_id,))
    return {run.run_id: run for run in runs(pathlib.Path(custody.custody_root(ctx)), where, params).values()
            if run.task_id == task_id}


def _pending_question(run: Any) -> bool:
    from ouroboros.delegate_custody import TERMINAL_STATES

    return bool(run is not None and not run.review_owned and not run.settled and run.terminal_state not in
                TERMINAL_STATES and run.pending_interaction_ids and run.interaction_source)


def _question_runs(ctx: Any) -> dict | None:
    """Implicit attention is opportunistic, never a new arm-time prerequisite. ``None``: it could not be read now."""
    from ouroboros.store import acquisition_budget

    try:
        with acquisition_budget(0):
            return _owned_runs(ctx, held_only=True)
    except Exception:
        log.debug("Sleep question observations unavailable for %s", ctx.task_id, exc_info=True)
        return None


def question_sources(ctx: Any, runs: Any = None) -> list:
    """Unseen own questions accompany a return even when another source woke it."""
    from ouroboros.sleep_custody import seen_interactions

    seen = seen_interactions(ctx)
    return [{"run_id": rid, "pending_interaction_ids": list(run.pending_interaction_ids),
             "interaction_source": dict(run.interaction_source)}
            for rid, run in ((_question_runs(ctx) or {}) if runs is None else runs).items()
            if _pending_question(run) and set(run.pending_interaction_ids) - set(seen.get(rid) or ())]


def append_question_notice(ctx: Any, reason: str, messages: list, shown: Any = (), granted: Any = None,
                           sleep: Any = None) -> None:
    """Expose the retained source on every return path, then remember notification only.

    ``shown`` rows already reached this transcript (the cold custody census): their refs
    count as delivered, so only questions beyond them are repeated, and the question
    that woke the author could not be re-read when neither they nor a fresh read
    show it pending. A failed fresh read marks nothing it did not show. ``granted`` is
    the observation an explicit Resume or an applied update returned its own runs on: when a control took
    this turn or that read failed, its questions are said as of then, never as current ones.
    ``sleep`` is the saved sleep a new process returns from. An unknown-provider hold's own
    (``delegate_hold``) leaves its question unseen: that process knows of no park, so only an
    unseen question makes the hold send the round that can answer it.
    """
    import json
    from types import SimpleNamespace
    from ouroboros.sleep_custody import record_question_notice

    record_question_notice(ctx, shown)
    runs, as_of = None if reason.startswith("control:") else _question_runs(ctx), ""
    if runs is None:
        granted = granted or {}
        runs = {row["run_id"]: SimpleNamespace(**{**row, "settled": False})
                for row in granted.get("runs") or [] if row.get("run_id")}
        as_of = (f" as of {_utc(granted.get('observed_at')) or 'an unrecorded time'} (this return's own check; not "
                 "read again since, so a question may have lapsed)")
    questions = question_sources(ctx, runs)
    waking = reason[13:] if reason.startswith("run_question:") else ""
    delivered = {str(row.get("run_id") or "") for row in shown if isinstance(row, dict)
                 and row.get("interaction_source") and row.get("pending_interaction_ids")}
    if questions:
        messages.append({"role": "user", "content": f"[SYSTEM NOTICE]\nDelegated question observation{as_of}: "
                         + json.dumps(questions, ensure_ascii=False)
                         + "\nNothing answered a question shown here. Its interaction_source holds it whole, "
                         "delegate_answer settles it, escalate passes it up, and delegate_wait may sleep past it until "
                         "something new."})
        if not ((sleep or {}).get("run_wait") or {}).get("hold"):
            record_question_notice(ctx, questions)
    elif waking and waking not in delivered and not _pending_question(runs.get(waking)):
        messages.append({"role": "user", "content": "[SYSTEM NOTICE]\nThe question that woke you could not "
                         "be re-read now. Nothing was acknowledged; inspect " + waking + "."})


def acknowledge_question_delivery(ctx: Any, text: str) -> None:
    """A complete ready-result view reached the transcript, not merely its producer."""
    import json
    from ouroboros.sleep_custody import record_question_notice

    try:
        result, _end = json.JSONDecoder().raw_decode(text)
    except (ValueError, TypeError):
        return
    if isinstance(result, dict) and isinstance(result.get("questions"), list):
        record_question_notice(ctx, result["questions"])


HOLD_NOTICE = "held_dependency_notice"  # tool-result meta flag: the result shows holds; its complete view names them


def unshown_holds(ctx: Any, rows: Dict[str, Any]) -> list:
    """The current stops of selected unsettled tasks (``rows``: id -> effective result) this actor has not been
    shown as they are now, each with the Project hold beside it that promises no start by itself (a fact apart,
    ``HOLD_LABELS``; alone where no stop stands; none once its ending is recorded), then any a call of this tool
    batch returned and the batch has not delivered yet (``from_earlier_call``). A stop keeps its own ``identity``; a
    row a hold is in also carries the key it is deduplicated by (``observation_key``). Read only where a wait is
    chosen and at its park: never a wake source, so a re-armed wait is never woken by a stop it already saw, and one
    that begins after the park wakes nothing."""
    from ouroboros.task_carrier import reader_dispatch
    from ouroboros.project_admission import HOLD_LABELS, hold_after_resume
    from ouroboros.task_status import SETTLED_STATUSES
    from ouroboros.work_stop import stop_for_reader

    seen, reader, shown = getattr(ctx, "_held_dependencies_seen", None) or {}, str(getattr(ctx, "task_id", "") or ""), {}
    dispatch = reader_dispatch(ctx)
    for task_id, data in rows.items():
        stop, hold = (data.get(key) if isinstance(data, dict) and isinstance(data.get(key), dict) else {}
                      for key in ("current_stop", "project_admission_hold"))
        hold = ({**hold, "explanation": hold_after_resume(hold).strip()}
                if hold.get("reason") in HOLD_LABELS and "ending" not in hold else {})  # an ending is its result's
        key = "|".join(filter(None, (str(stop.get("identity") or ""), hold and "project:" + hold["reason"] + (
            ":stale" if hold.get("queue_freshness") else ""))))
        if key and str(data.get("status") or "").lower() not in SETTLED_STATUSES and seen.get(task_id) != key:
            shown[task_id] = {"task_id": task_id, **stop_for_reader(stop, data, reader, reader_dispatch=dispatch),
                              **({"project_admission_hold": hold, "observation_key": key} if hold else {})}
    for row in getattr(ctx, "_held_dependencies_pending", None) or ():
        shown.setdefault(str(row.get("task_id") or ""), {**row, "from_earlier_call": True})
    return [row for task_id, row in shown.items() if task_id]


SLEEP_WITHDRAWN = " The sleep an earlier call of this batch armed is withdrawn."


def _withdraw_sleep(ctx: Any) -> bool:
    """Disarm a sleep an earlier call of this batch armed (a background handoff waits on nothing and stays)."""
    from ouroboros.model_detach import is_detach

    sleep = getattr(ctx, "_model_sleep", None)
    if not isinstance(sleep, dict) or is_detach(sleep):
        return False
    if getattr(ctx, "_owner_wait_requested", "") == "sleep:" + str(sleep.get("sleep_id") or ""):
        ctx._owner_wait_requested, ctx._owner_wait_deadline_at = "", ""
    ctx._model_sleep = None
    return True


def hold_notice(ctx: Any, holds: list) -> tuple:
    """Returned holds stay pending until this batch is delivered; the meta flag lets that delivery record them.

    Every wait that returns holds (a sleep request, ``wait_task``, ``wait_tasks``, the in-slot mail wait)
    withdraws a sleep an earlier call of this batch armed: the mind sees the hold before any wait parks.
    Returns the meta and the words that say a sleep was withdrawn."""
    ctx._held_dependencies_pending = [dict(row) for row in holds]
    sleep = getattr(ctx, "_model_sleep", None)
    armed = (isinstance(sleep, dict)
             and getattr(ctx, "_owner_wait_requested", "") == "sleep:" + str(sleep.get("sleep_id") or ""))
    return {HOLD_NOTICE: True}, SLEEP_WITHDRAWN if armed and _withdraw_sleep(ctx) else ""


def _place(value: Any) -> int:
    return value if type(value) is int else 0  # absent (a state saved before places) or malformed: the oldest


def _next_order(ctx: Any) -> int:
    """The place of a hold view arriving now in this actor's own order of arrivals: after every place its records
    and pending sources keep. A count of this actor's deliveries, never a time or a hash of what they showed."""
    sources = (getattr(ctx, "_held_dependency_sources", None) or {}).values()
    return 1 + max([0, *map(_place, (getattr(ctx, "_held_dependencies_order", None) or {}).values()),
                    *(_place(ref.get("order")) for ref in sources if isinstance(ref, dict))])


def _record_holds(ctx: Any, rows: Any, order: int | None = None) -> None:
    """Record what a delivered view showed of each task at that view's place (``order``; arriving now: the newest).
    A task keeps what the newest view showing it showed: a source read whole keeps the place its shortened view
    arrived at, so it never replaces a later view's or park notice's record, and its other tasks still count."""
    order = _next_order(ctx) if order is None else order
    seen = dict(getattr(ctx, "_held_dependencies_seen", None) or {})
    places = dict(getattr(ctx, "_held_dependencies_order", None) or {})
    for row in rows or ():  # a stop's own identity, or the key of a row a Project hold is in (``unshown_holds``)
        key = isinstance(row, dict) and str(row.get("observation_key") or row.get("identity") or "")
        if key and row.get("task_id") and _place(places.get(str(row["task_id"]))) <= order:
            seen[str(row["task_id"])], places[str(row["task_id"])] = key, order
    ctx._held_dependencies_seen, ctx._held_dependencies_order = seen, places


def acknowledge_hold_delivery(ctx: Any, text: str, order: int | None = None) -> None:
    """A complete view of a result that showed holds reached the transcript: the same wait may now arm on them.

    Their identities are read from that view, as ``acknowledge_question_delivery`` reads questions, so the
    bounded meta stays one flag at any supported wait-set size: ``wait_task``'s ``[HELD_DEPENDENCY]`` block,
    else the ``held`` rows of a JSON result or of its ``early_return``. ``order`` is a retained source's place."""
    import json

    text, decoder, block = str(text or ""), json.JSONDecoder(), "[HELD_DEPENDENCY]\n"
    start = text.find(block)
    try:
        shown = decoder.raw_decode(text, start + len(block))[0] if start >= 0 else decoder.raw_decode(text)[0]
    except ValueError:
        return
    if isinstance(shown, dict):
        early = shown.get("early_return") if isinstance(shown.get("early_return"), dict) else {}
        shown = shown.get("held", early.get("held"))
    _record_holds(ctx, shown if isinstance(shown, list) else (), order)


def credit_hold_source(ctx: Any, row: Dict[str, Any], view: Dict[str, Any]) -> None:
    """A result that showed holds but reached the transcript shortened keeps its complete text as an exact
    source (``view['result_source_ref']``). Its holds count as shown once what was delivered of that one source
    covers every character (``delegate_output.credit_exact_source``: the shortened view's own head and tail, then
    ``read_file`` windows of that very file at its exact bytes; another file credits nothing, whatever its text
    claims). The holds are then read from the retained source itself and recorded at the place its shortened view
    arrived (``order``, ``_record_holds``): a task a later view or park notice showed keeps that newer record.

    ``row`` is the executed call and ``view`` its delivered view. A pending source leaves only once read whole:
    a later wait may select other tasks, so no later view stands in for it, and its few hundred bytes sit beside
    the shortened view the transcript already keeps. Each is the file its view named, by path and bytes: two calls
    that returned the same text keep two files, each completed only by what was delivered of it, at its own place.
    Pending sources and the records' places ride the continuation; the ledger is this process's, so a restarted
    worker proves its coverage again by reading."""
    from ouroboros.delegate_output import credit_exact_source

    published = (row.get("result_meta") or {}).get("tool_result_meta") or {}
    sources, key = dict(getattr(ctx, "_held_dependency_sources", None) or {}), None
    if published.get(HOLD_NOTICE):
        ref = view.get("result_source_ref")
        if not isinstance(ref, dict) or not ref.get("sha256"):
            return  # no exact source was kept: nothing can complete this view, so the next wait shows it again
        key = f"{ref.get('path')}|{ref['sha256']}"
        sources[key] = {**ref, "order": _next_order(ctx)}
        ctx._held_dependency_sources = sources
    elif not isinstance(published.get("read_view"), dict):
        return
    done = credit_exact_source(ctx, row, view, sources, "held", key)
    if done:
        key, ref, content = done
        acknowledge_hold_delivery(ctx, content, _place(ref.get("order")))
        ctx._held_dependency_sources = {other: value for other, value in (
            getattr(ctx, "_held_dependency_sources", None) or {}).items() if other != key}


def withdraw_for_new_holds(ctx: Any, messages: list) -> bool:
    """At the actual park of an armed sleep (warm ``owner_wait.wait_after_tools``, cold ``enter_cold_sleep``):
    one addressed read of each named task. A stop this actor was not shown, begun since arming
    (a later call of the batch, another process), withdraws the sleep and reaches the mind as one complete
    notice that records it, so the same request then sleeps. No wake source: a stop that begins after the
    park wakes nothing. A failed read is logged and that task parks unrefreshed, as before."""
    from ouroboros.model_detach import is_detach
    from ouroboros.task_status import load_effective_task_result

    sleep, rows = getattr(ctx, "_model_sleep", None), {}
    if not isinstance(sleep, dict) or is_detach(sleep):
        return False
    for task_id in named_tasks(sleep):
        try:
            rows[task_id] = load_effective_task_result(_canonical_root(ctx), task_id, materialize_artifacts=False)
        except Exception:
            log.warning("Held-dependency refresh of %s unreadable before %s parks", task_id, ctx.task_id, exc_info=True)
    holds = unshown_holds(ctx, rows)
    if not holds:
        return False
    import json

    _withdraw_sleep(ctx)
    messages.append({"role": "user", "content": (
        f"[SYSTEM NOTICE]\nYour {sleep.get('mode') or MODE_WARM} sleep was not taken: since it was armed, a current "
        "stop or a Project hold holds a task it waits for.\n[HELD_DEPENDENCY]\n"
        + json.dumps(holds, ensure_ascii=False, indent=2)
        + "\n[/HELD_DEPENDENCY]\n" + HOLD_NOTE)})
    _record_holds(ctx, holds)
    return True


HOLD_NOTE = ("A task this wait depends on is held by a current stop, or its control could not be read, or a lasting "
             "Project hold keeps it from starting by itself (its project_admission_hold explains how to go on; one read "
             "from an old queue snapshot says so and asks nothing). A Project only unreadable for now is checked again "
             "by itself and is never shown here. What is shown is shown once and reaches no terminal state while that "
             "stop or hold stands. Waiting for its release stays "
             "your choice: the same request waits, or arms its sleep, while what is shown stays the same. Nothing "
             "was resumed or acknowledged. A door named here is a request that the supervisor still checks.")
IN_SLOT_HOLD_NOTE = ("An earlier call of this batch returned a held dependency that has not reached you yet, so this "
                     "wait returned at once without waiting. Read it first; the same wait then waits as before.")


def terminal_readiness(ctx: Any, chosen: Dict[str, Any], seen: Any = (), *, ordinary_only: bool = False,
                       task_results: Any = None, review_entries: Any = (), lost: Any = None) -> list:
    """Peek selected terminal facts only: no mailbox materialization or acknowledgement.

    A named task has ended once its effective result settled, as ``wait_task`` reads it: its files captured, a
    retry followed. The one indexed status read answers for live ids; an id that column calls final or
    ``interrupted`` (and not yet delivered) is confirmed through ``task_status.load_effective_task_result``, so a
    capture still running or a retry still owed keeps it unready, and one id's failed read hides no other. A
    native task wait passes the effective rows its own answer reads (``task_results``). ``lost`` (a dict the
    caller passes to receive ids) takes, on a saved sleep's indexed read alone (``sleep_id``), the named ids the
    store does not hold: their record is gone, so the sleep reports them lost (``wake_reason``), never waits for
    them by leaving the missing ids out. A bare readiness probe parks nothing and keeps its old answer."""
    from ouroboros.delegate_custody import TERMINAL_STATES
    from ouroboros.task_results import STATUS_INTERRUPTED
    from ouroboros.task_status import SETTLED_STATUSES, load_effective_task_result
    from ouroboros.task_store import task_versions

    ready, errors, delivered, named = [], [], set(seen), named_tasks(chosen)
    try:
        versions = ({tid: (None, (task_results.get(tid) or {}).get("status"), None) for tid in chosen.get("tasks", ())}
                    if task_results is not None else task_versions(_canonical_root(ctx), named) if named else {})
        if lost is not None and task_results is None and chosen.get("sleep_id"):
            # A saved sleep's named tasks are read by this index alone: an id it does not hold has no record to
            # wake the sleep, so the id is reported lost. A bare probe (arming's own check, a review or delegate
            # read) parks nothing: it keeps its old answer, ids the store does not hold left out of the peek.
            for task_id in named:
                if task_id not in versions:
                    lost[task_id] = "source_missing"
        for task_id, (_, status, _) in versions.items():
            status, identity = str(status or "").strip().lower(), f"task:{task_id}"
            if identity in delivered:
                continue
            if task_results is None and (status in SETTLED_STATUSES or status == STATUS_INTERRUPTED):
                try:
                    status = str(load_effective_task_result(_canonical_root(ctx), task_id, materialize_artifacts=False)
                                 .get("status") or "").strip().lower()
                except Exception as exc:
                    errors.append(exc)
                    continue
            if status in SETTLED_STATUSES:
                ready.append({"id": identity, "reason": f"{identity}:{status}"})
        if (chosen.get("task_wait") or {}).get("mode") == "all_terminal" and len(ready) < len(chosen.get("tasks") or ()):
            ready = []  # a native all_terminal wait wakes once every selected task settled
    except Exception as exc:
        errors.append(exc)
    try:
        if chosen.get("reviewers"):
            from ouroboros.review_waiting import review_terminals
            ready.extend(review_terminals(ctx, chosen, delivered, review_entries))
    except Exception as exc:
        errors.append(exc)
    try:
        owned = _owned_runs(ctx) if chosen.get("runs") else {}
        for run_id in chosen.get("runs") or ():
            run, identity = owned.get(run_id), f"run:{run_id}"
            if (run is not None and (not ordinary_only or not run.review_owned) and identity not in delivered
                    and (run.terminal_state in TERMINAL_STATES or run.settled)):
                ready.append({"id": identity, "reason": identity, "state": run.terminal_state or "settled"})
    except Exception as exc:
        errors.append(exc)
    if not ready and errors:
        raise errors[0]
    return ready


def wake_reason(ctx: Any, chosen: Dict[str, Any], *, seen: Any = (), review_entries: Any = (),
                wake_fact: Dict[str, Any] | None = None, mailbox_read: Dict[str, bool] | None = None,
                beacon_io: List[OSError] | None = None) -> str:
    """Why the sleep is ready now (``""`` = not yet). Owner input is never filtered. ``mailbox_read``, when given,
    receives ``complete``: whether the mailbox read was whole (``owner_mailbox.drain_owner_entries``).
    At arming, ``beacon_io`` defers only a beacon I/O fault until the existing dependency hold can be considered."""
    from ouroboros.deadline_utils import parse_deadline_ts, utc_now
    from ouroboros.owner_mailbox import (KIND_CARD_INPUT, KIND_OWNER_TEXT, KIND_QUIZ_ANSWER, KIND_QUIZ_CLOSED,
                                         KIND_TASK_MESSAGE, passive_mail, place_arrival_wake, tier_only)
    from ouroboros.owner_wait import _wait_entries
    first_error = None
    if wake_fact is not None:
        wake_fact.clear()

    def read_source(read, *args, attention=False, **kwargs):
        # Sources are alternatives, not prerequisites for each other. Retain
        # the original exception for the existing caller if none is ready.
        nonlocal first_error
        try:
            return read(*args, **kwargs)
        except Exception as exc:
            if attention and beacon_io is not None and isinstance(exc, OSError):
                beacon_io.append(exc)
                log.debug("Child attention ledger unreadable for %s", ctx.task_id, exc_info=True)
            elif first_error is None:
                first_error = exc
                log.debug("Sleep readiness source unreadable for %s", ctx.task_id, exc_info=True)
            return None

    asked = {} if mailbox_read is None else {"read_status": mailbox_read}  # only a reader that tells unknown apart
    entries, named = read_source(_wait_entries, ctx, **asked) or (), named_tasks(chosen)
    # A later control/owner input outranks an earlier ordinary message.
    owner_kinds = {KIND_OWNER_TEXT, KIND_QUIZ_ANSWER, KIND_QUIZ_CLOSED, KIND_CARD_INPUT}
    for entry in sorted(entries, key=lambda row: 2 if row.get("kind") == KIND_TASK_MESSAGE
                        else 1 if row.get("kind", KIND_OWNER_TEXT) in owner_kinds else 0):
        kind = str(entry.get("kind") or KIND_OWNER_TEXT)
        if kind in owner_kinds or entry.get("work_reply") is True:
            return "owner_text"
        if tier_only(entry) or passive_mail(entry):
            continue  # the next round's drain applies it to the next call; it ends no sleep
        if kind != KIND_TASK_MESSAGE:
            return f"control:{kind}"  # finalize_now, hurry, owner_pause, ... always wake
        source = str(entry.get("source_task_id") or "")
        place_wake = place_arrival_wake(entry)  # the host's typed fact; without one, ordinary mail
        if place_wake is not None:
            if place_wake:
                return f"mail:{source or 'unknown'}"  # its author's wake, whatever it selected
            continue  # context only: unread, the next drain delivers it
        attention = entry.get("work_attention")
        attention = attention if isinstance(attention, dict) else {}
        if (entry.get("provenance") == "system"
                and attention.get("kind") in {"silence", "deadline_expired", "child_resume_refused", "act_refused"}
                and attention.get("task_id") == source and attention.get("episode_id")
                and attention.get("waiting_for_task_id") in named):
            return f"work_attention:{source}"
        if (entry.get("provenance") == "descendant_task" or chosen.get("any_mail")
                or source in named and entry.get("provenance") != "system"):  # a named task's own letter: host mail
            return f"mail:{source or 'unknown'}"  # about it wakes as its end or the typed notice above, never as a letter
    from ouroboros.sleep_custody import seen_interactions

    # Questions need their responsible author, even when it selected another
    # branch. Reviewer custody belongs to its panel, never to this sleeper.
    interactions = seen_interactions(ctx)
    for run_id, run in (_question_runs(ctx) or {}).items():
        shown = set(interactions.get(run_id) or ()) | set((chosen.get("interaction_seen") or {}).get(run_id) or ())
        if _pending_question(run) and set(run.pending_interaction_ids) - shown:
            return f"run_question:{run_id}"
    native, effective, lost = isinstance(chosen.get("task_wait"), dict), {}, {}
    if native:  # a sleeping task wait's terminal is the effective one its own answer reads
        from ouroboros.native_task_wait import observe

        tasks = chosen.get("tasks") or ()
        rows, lost, contended = read_source(observe, ctx, tasks) or ({}, dict.fromkeys(tasks, "source_unreadable"), None)
        first_error = first_error or contended
        effective = {"task_results": rows}
    # ``lost`` gathers the ids nothing proves now: a native wait's unreadable sources (``observe``) or, on an
    # ordinary sleep's indexed read, the named ids whose record is gone (``terminal_readiness``). Both wake as
    # unknown below, once nothing else is ready — a lost source never hides a ready fact, and never a silent sleep.
    ready = read_source(terminal_readiness, ctx, chosen, seen, review_entries=review_entries, lost=lost, **effective)
    if ready:
        if wake_fact is not None:
            wake_fact.update(actor_id=ready[0].get("actor_id", ready[0]["id"]))
        return ready[0]["reason"]
    if named:
        from ouroboros.native_task_wait import child_attention

        wait = chosen["task_wait"] if native else chosen
        if page := read_source(child_attention, ctx, named, tree=wait.get("tree_root_id") if native else "",
                               rows=effective.get("task_results"), saved=wait.get("beacon_cursors"), attention=True):
            return "beacon:" + page["beacons"][0]["task_id"]
    if isinstance(chosen.get("run_wait"), dict):  # a sleep on runs: a cancel, the deadline, a direct child
        from ouroboros.delegate_supervision import run_wait_reason

        if extra := read_source(run_wait_reason, ctx, chosen.get("runs"), chosen.get("beacon_cursors")):
            return extra
    for pin in chosen.get("services") or ():
        observed = _service_wake(pin)  # already returns an unknown wake on a read failure
        if observed:
            return observed
    wake_at = parse_deadline_ts(chosen.get("wake_at") or "")
    if wake_at is not None and utc_now() >= wake_at and f"time:{chosen.get('wake_at')}" not in seen:
        return "timeout"
    if lost:  # nothing else is ready: a lost selected source wakes as unknown, never a silent sleep
        return f"task_wait:unknown:{next(iter(lost))}"
    if first_error is not None:
        raise first_error
    return ""


def _message_beacon(ctx, chosen, reason):
    """A task wait delivers its own envelope. A message sleep owes the host fact in its answer or wake notice, also
    beside a named end: the helper's next request may have ended it before the parent heard of the loss."""
    if ctx is not None and reason.startswith(("beacon:", "task:")) and not chosen.get("task_wait"):
        from ouroboros.native_task_wait import child_attention

        try:
            page = child_attention(ctx, named_tasks(chosen), saved=chosen.get("beacon_cursors"), consume=True)
            return {"early_return": page} if page else {}
        except Exception:
            log.warning("Could not re-read %s for %s", reason, ctx.task_id, exc_info=True)
            return {"beacon_read_failed": True}  # nothing counts as shown
    return {}


def cold_blockers(ctx: Any, *, chosen: Dict[str, Any] | None = None, allow_transfer: bool = False,
                  transferred: Any = (), gaps: List[Dict[str, str]] | None = None) -> List[Dict[str, str]]:
    """What this task still runs that a COLD sleep would leave unwatched.

    Only exact bound ordinary external runs can be handed to the body. Local producers, reviewers without
    an outcome, services and unknown starts still keep the actor. A queued or running
    member of its tree never does: a sleep is this actor's wait, the member's own actor
    watches its custody and a writing one keeps its tree's folder lane (``project_lease.lane_holders``).
    An ended member's open custody, which no queued row carries to that lane, still holds a
    root (its retry too) that holds a folder's lane (the one whose cold sleep releases it), never a helper.
    Arming may propose a transfer; release needs its exact accepted pairs.
    ``gaps`` receives the damaged rows the tree census tied to no tree: named, never a blocker, and
    only once its custody and model-request links were read; until then such a row holds.
    """
    from ouroboros.budget_pause import observe_task_runs
    from ouroboros import delegate_custody as custody

    from ouroboros.model_detach import is_detach

    chosen = chosen if chosen is not None else (getattr(ctx, "_model_sleep", None) or {})
    detach = is_detach(chosen)  # a detach transfers its exact bound runs to the body like any cold sleep
    blockers: List[Dict[str, str]] = []
    from ouroboros.tools import services

    with services._LOCK:
        records = [record for record in services._SERVICES.values() if record.task_id == str(ctx.task_id)]
    blockers.extend({"kind": "service", "name": record.name} for record in records
                    if record.proc.poll() is None)
    # Only this actor's accepted external obligations transfer. An ended member's retained custody
    # matters only to a root that holds a folder's lane: its cold sleep is the one that releases it,
    # and no queued row of its tree carries that custody to the lane. A helper's (or a folderless
    # root's) sleep releases no lane: a sibling's leftover run is that sibling's.
    from ouroboros.owner_pause import (tree_member_results, tree_model_custody, current_tool_operation,
                                       _member_coordinates)
    from ouroboros.delegate_custody_current import tree_task_ids
    from ouroboros.task_status import SETTLED_STATUSES

    from ouroboros.task_results import resolve_ctx_lineage

    root = _canonical_root(ctx)
    tree_id = _member_coordinates(ctx)[1]
    lane = resolve_ctx_lineage(ctx)["is_root_task"] and bool(_own_lane_folder(ctx))  # a root's retry is a root
    members, links_known = {str(ctx.task_id)}, True  # a row is unlinked only once every link source answered
    try:
        members.update(tree_task_ids(root, tree_id) if lane else ())  # the store answers or raises: unreadable holds
    except Exception as exc:
        links_known = False
        blockers.append({"kind": "tree_custody_unreadable", "detail": str(exc)[:200]})
    linked = set(members)
    try:  # the root's open model requests tie their tasks here, as Continue's census reads them
        if lane:
            model_members, _ = tree_model_custody(root, tree_id, include_handoffs=False)
            linked.update(model_members)
    except Exception as exc:
        links_known = False
        blockers.append({"kind": "attempt_custody_unreadable", "detail": str(exc)[:200]})
    member_rows = {}
    try:  # each source answers alone: a failed body census leaves the custody members observed below
        census = tree_member_results(root, tree_id, linked=linked)
        member_rows = census.members
        for task_id, fact in census.unresolved.items():
            if not lane and task_id != str(ctx.task_id):
                continue
            if fact["linked"] or not links_known:  # its record is unknown; its runs and processes are still read by id
                members.add(task_id)
                blockers.append({"kind": "member_record_unreadable", "detail": f"{task_id}: {fact['reason']}"})
            elif gaps is not None:
                gaps.append({"task_id": task_id, "reason": fact["reason"]})
        for task_id, row in census.members.items():
            own = task_id == str(ctx.task_id)
            if not own and (not lane or row.get("status") not in SETTLED_STATUSES):
                members.discard(task_id)  # live: its own actor watches it, the tree's queued rows keep the lane
                continue
            members.add(task_id)
            own_sleep = ""
            if own:  # the in-flight call arming this very sleep (a native task or run wait too) is no custody
                sleep_tools = (("continue_in_background",) if detach
                               else ("await_messages", "wait_task", "wait_tasks", "delegate_wait"))
                own_sleep = next((operation for tool in sleep_tools
                                  if (operation := current_tool_operation(ctx, tool))), "")
            from ouroboros.tool_custody import retained_tool_custody
            # This task's own held call is named by its tool and operation, any other custody by its member.
            blockers.extend({"kind": "member_custody", "detail": detail} for detail in dict.fromkeys(
                f"{held['tool']} {held['operation_id']}" if own and held["kind"] == "tool_handoff" else task_id
                for held in retained_tool_custody(root, task_id, row, excluding=own_sleep)))
    except Exception as exc:
        blockers.append({"kind": "tree_custody_unreadable", "detail": str(exc)[:200]})
    try:
        for member in members - {str(ctx.task_id)}:
            observed = observe_task_runs(root, member, request_stop=False)
            if observed.get("custody_read") != "ok" or observed.get("runs"):
                blockers.append({"kind": "member_custody", "detail": member})
        from ouroboros.tool_custody import task_process_blockers
        blockers.extend(task_process_blockers(root, members))
        from ouroboros.launch_custody import unconfirmed_process_blocker, unsettled_rows
        for record, state in unsettled_rows(root, members, member_rows=member_rows):
            blockers.append({"kind": "owned_process", "detail": str(record.get("pid"))} if state == "live" else
                            unconfirmed_process_blocker(record, state))
    except Exception as exc:
        blockers.append({"kind": "tree_custody_unreadable", "detail": str(exc)[:200]})
    # The fence of a cold sleep refuses every request not sent yet. Each of these records what it hands on before it
    # ends: a tool call its external start, its reviewers or the background review of a skill, that review its
    # reviewers, a reviewer its external start. Read after the calls above and in this order, no handover is missed.
    from ouroboros.review_operation import drain_local_review_attempts
    from ouroboros.skill_lifecycle_queue import task_review_deliveries

    blockers.extend({"kind": "skill_review", "name": name} for name in task_review_deliveries(str(ctx.task_id)))
    reviews = drain_local_review_attempts(str(ctx.task_id), timeout_sec=0)
    blockers.extend({"kind": "review_unsettled", "detail": row["operation_id"]} for row in reviews["unsettled"])
    if reviews["registry"] != "ok":
        blockers.append({"kind": "review_registry", "detail": reviews["registry"]})
    external: List[Dict[str, str]] = []  # read last, reported first
    try:
        observed = observe_task_runs(custody.custody_root(ctx), str(ctx.task_id), reason="cold_sleep_check",
                                     request_stop=False)
    except Exception as exc:
        observed = {"custody_read": "failed", "error": str(exc), "runs": []}
    if observed.get("custody_read") != "ok":
        external.append({"kind": "custody_unreadable", "detail": str(observed.get("error") or "")})
    allowed = {tuple(pair) for pair in transferred}
    if allow_transfer:
        try:
            from ouroboros.sleep_custody import transferable_pairs
            allowed.update(tuple(pair) for pair in transferable_pairs(custody.custody_root(ctx), str(ctx.task_id)))
        except Exception:
            pass  # the authoritative census below keeps unknown/untransferable work
    external.extend({"kind": "delegated_run", "run_id": str(run.get("run_id") or ""),
                     "invocation_id": str(run.get("invocation_id") or "")}
                    for run in observed.get("runs") or [] if isinstance(run, dict)
                    and (str(run.get("run_id") or ""), str(run.get("invocation_id") or "")) not in allowed)
    return external + blockers


def _cold_blocker_label(blocker, *, show_pid=False) -> str:
    pid = blocker.get("pid") if show_pid else None
    label = (blocker.get("run_id") or blocker.get("invocation_id") or blocker.get("name")
             or pid or blocker.get("detail") or "")
    return f"{blocker['kind']} {label}".strip()


def _cold_blocker_text(blockers, *, gaps=False) -> str:
    detail = "; ".join(_cold_blocker_label(b, show_pid=True) for b in blockers)
    if gaps:
        return detail
    if any(b["kind"] in {"process_exit_unconfirmed", "process_custody_unreadable"} for b in blockers):
        return detail + ". Sleep warm or wait for exit confirmation"
    return detail + ". Sleep warm, wait for them, or stop them first"


class ColdSleepBlocked(ValueError):
    def __init__(self, blockers):
        self.blockers = blockers
        super().__init__("a cold sleep would leave this task's own work unwatched: " + _cold_blocker_text(blockers))


def _named_rows(ctx: Any, chosen: Dict[str, Any]) -> tuple:
    """``(rows, unread, ended)`` at arming: each named task's effective row, read once for its end and its holds (the
    first failed read kept for the holds check), and the named tasks that already ended (settled, the end
    ``terminal_readiness`` wakes on), by id and status. A native task wait keeps its own all/any rule: none ended."""
    from ouroboros.task_status import SETTLED_STATUSES, load_effective_task_result

    rows, unread = {}, None
    for task_id in named_tasks(chosen):
        try:
            rows[task_id] = load_effective_task_result(_canonical_root(ctx), task_id, materialize_artifacts=False)
        except Exception as exc:
            unread = unread or exc
    ended = [] if isinstance(chosen.get("task_wait"), dict) else [
        {"task_id": task_id, "status": status} for task_id, row in rows.items()
        if (status := str((row or {}).get("status") or "").strip().lower()) in SETTLED_STATUSES]
    return rows, unread, ended


def _own_lane_folder(ctx: Any) -> str:
    """The folder whose lane this root's tree holds, as its own row records it (``project_lease.lane_folder``): its
    recorded folder, or the serving checkout an explicit ``system_repo`` intent edits in place; ``""`` for none."""
    from ouroboros.project_lease import lane_folder, note_serving_body

    note_serving_body(getattr(ctx, "serving_repo_dir", None) or getattr(ctx, "repo_dir", None))
    return lane_folder({"workspace_root": str(getattr(ctx, "workspace_root", "") or ""),
                        "workspace_mode": str(getattr(ctx, "workspace_mode", "") or ""),
                        "metadata": getattr(ctx, "task_metadata", None) or {}})


def _written_folders(ctx: Any, chosen: Dict[str, Any]) -> List[str]:
    """The folders this task's own delegated runs may still write (``project_lease.writer_rows``), by its custody now.
    A run the sleep names is left out, since its end wakes it. Custody that cannot be read names none: it never refuses
    a warm sleep, and a cold one's blockers say it."""
    from ouroboros.delegate_custody_current import task_snapshot
    from ouroboros.project_lease import writer_rows

    try:
        custody = task_snapshot(_canonical_root(ctx), str(ctx.task_id))
    except Exception:
        log.debug("Delegated writers of %s unreadable as its sleep arms", ctx.task_id, exc_info=True)
        return []
    runs = {run_id: run for run_id, run in custody["runs"].items() if run_id not in (chosen.get("runs") or ())}
    return [row["workspace_root"] for row in writer_rows(runs, custody["pending"])]


def _cold_sleep_words(ctx: Any, chosen: Dict[str, Any]) -> str:
    """What a cold sleep without accepted custody gives up with its process, said in every arming answer
    (``gives_up``): a root's folder's turn (``_own_lane_folder``), a root's retry included, as its lineage tells a
    root (``task_results.resolve_ctx_lineage``), only where its process holds one: a turn on the conversation lane
    holds no folder lane (``execution_owner``, as the warm rule reads it); a helper whose sleep names nothing and set
    no clock is closed if its work ends while it sleeps (``supervisor.ended_work_helpers``, the same lineage test), its
    saved words and files kept."""
    from ouroboros.task_carrier import LANE_CONVERSATION, execution_owner
    from ouroboros.task_results import resolve_ctx_lineage

    lineage = resolve_ctx_lineage(ctx)
    if not lineage["is_root_task"]:
        if not lineage["parent_task_id"] or chosen.get("wake_at") or any(
                chosen.get(key) for key in ("tasks", "senders", "runs", "services", "reviewer_slots")):
            return ""
        return ("If your work ends while you sleep, you are closed with it and your saved words and files are kept; "
                "name your parent's task or set a wake time to be woken instead.")
    folder = "" if execution_owner(ctx).get("lane") == LANE_CONVERSATION else _own_lane_folder(ctx)
    return (f"The turn in your folder {folder} goes with this process unless a writing helper of yours still runs or a "
            "delegated run of yours still writes there: another work may write there before you wake (commit first, or "
            "sleep warm to keep it).") if folder else ""


#: What an arming answer adds to its reason when there is any; each waiting tool's answer carries them.
ARMED_FACTS = ("kept_process", "membership_gaps", "gives_up", "process_memory")


def process_memory() -> Dict[str, str]:
    """What this process holds as its warm sleep is armed: one measured fact under the name of its measure
    (``update_generation_facts._rss``), no advice and no limit; {} where none is observed or the reading fails. The
    answer reaches the mind after that sleep, and the process alone is measured, not what it started."""
    try:
        from ouroboros.update_generation_facts import _rss

        size, measure = _rss()
        what = {"footprint": "physical footprint at arming", "current": "resident size at arming",
                "peak": "its lifetime peak: the size at arming is not observed here"}.get(measure)
        return {"process_memory": f"{size / 2 ** 20:.0f} MiB ({what})"} if what and size else {}
    except Exception:
        return {}


def request_sleep(ctx: Any, chosen: Dict[str, Any], mode: str) -> Dict[str, Any]:
    """Check, then arm the sleep: warm parks after this tool batch
    (``wait_after_tools``), cold at the next round boundary (``enter_cold_sleep``).

    Already ready (selected mail unread, a selected terminal reached, the time
    passed, owner input waiting): answered at once, nothing parks. A named task
    that already ended is told in the answer (``ended``) and left out of the
    saved sleep, which arms on what can still happen (its unread letter still
    answers at once); when nothing else named is left (a wake time is only a
    safety net beside them) its end answers at once, as the effective result read
    it, so an answer never lists as ended a task its sleep still waits on. A
    cold sleep without accepted custody says what it gives up with its process
    (``gives_up``, ``_cold_sleep_words``). A named task held by a current stop this actor was not shown
    yet, or a hold an earlier call of this batch returned, is answered the same way
    (``dependency_held``; its caller's ``hold_notice`` withdraws a sleep this
    batch armed): the mind sees it before any park; the same request then arms. A cold request proposes
    transfer of exact bound external work; other live writers and services
    refuse it because their process-local owner would end.
    """
    if mode == MODE_COLD and chosen.get("services"):
        raise ValueError("services wake only a warm sleep: a cold sleep ends the process that holds them")
    from ouroboros.model_detach import is_detach

    detach = is_detach(chosen)
    rows, unread, ended = ({}, None, []) if detach else _named_rows(ctx, chosen)
    told, seen, armed = ({"ended": ended} if ended else {}), (), chosen
    over = {row["task_id"] for row in ended}
    live = [task_id for task_id in named_tasks(chosen) if task_id not in over]
    rest = live or any(chosen.get(key) for key in ("runs", "services", "reviewer_slots"))  # a wake time is a net only
    if ended and rest:
        seen = [f"task:{row['task_id']}" for row in ended]  # told now: its end wakes no sleep, its letter still does
        armed = {**{key: value for key, value in chosen.items() if key != "senders"}, "tasks": live}
    beacon_io: List[OSError] = []
    ready = wake_reason(ctx, chosen, seen=seen, beacon_io=beacon_io)
    if beacon_io:
        told["beacon_read_failed"] = True
    if ended and not rest and not ready:  # nothing named is left: the end the effective result read answers now
        ready = f"task:{ended[0]['task_id']}:{ended[0]['status']}"
    if ready and (not detach or ready.startswith("control:")):
        questions = [] if ready.startswith("control:") else question_sources(ctx)
        told.update(_message_beacon(ctx, chosen, ready))
        return {"reason": "ready", "woke_by": ready, "slept": False, "mode": mode,
                **({"questions": questions} if questions else {}), **told}
    if not detach:
        if unread is not None:
            raise unread
        holds = unshown_holds(ctx, rows)
        if holds:
            return {"reason": "dependency_held", "slept": False, "mode": mode, "held": holds, "note": HOLD_NOTE, **told}
    if beacon_io:
        raise beacon_io[0]  # an unread beacon source alone does not establish that the wait can park
    chosen = armed
    if (live and not chosen.get("task_wait") or chosen.get("run_wait")) and getattr(ctx, "_wait_attention_cursors", None):
        from ouroboros.native_task_wait import cursors_json

        chosen = {**chosen, "beacon_cursors": cursors_json(ctx._wait_attention_cursors)}
    from ouroboros.sleep_custody import custody_project, transferable_pairs
    from ouroboros.task_carrier import LANE_CONVERSATION, execution_owner, inline_execution
    retains_lane = mode == MODE_WARM and execution_owner(ctx).get("lane") != LANE_CONVERSATION  # a turn holds none
    if mode == MODE_COLD:  # accepted custody of work with a Project keeps the lane until it wakes (``sleep_custody``);
        try:  # writing members keep it only while they live
            retains_lane = bool(custody_project(ctx) and transferable_pairs(_canonical_root(ctx), str(ctx.task_id)))
        except Exception:
            retains_lane = False  # cold_blockers reports the actual unavailable custody
    own, written = "", _written_folders(ctx, chosen) if live else []  # a delegated writer keeps its folder by itself
    if retains_lane:
        # The tree holds its root's folder lane (``project_lease.lane_folder``), whatever room waits for it: a root's
        # own, a helper's or a retry's root's as the queue lists it. A root that records none keeps no lane: unless a
        # run of its own writes somewhere nothing below is read, so a busy store cannot refuse its sleep.
        from ouroboros.task_results import resolve_ctx_lineage

        own = _own_lane_folder(ctx) if resolve_ctx_lineage(ctx)["is_root_task"] else None  # a root's retry is a root
        retains_lane = own != ""
    if retains_lane or written:
        from ouroboros.native_task_wait import lane_rows, tree_folder_waits
        from ouroboros.owner_pause import _member_coordinates

        tree_id = _member_coordinates(ctx)[1]
        # Who answers for each named task (a queued retry for its original) is the work that needs the lane: one
        # reader for a task wait and an ordinary sleep, as their end is one effective result.
        selected_rows = lane_rows(ctx, named_tasks(chosen))
        queued = {selected: str(row.get("task_id") or selected) for selected, row in selected_rows.items()
                  if row.get("status") in {"requested", "scheduled"} and str(row.get("root_task_id") or selected) != tree_id}
        folder, waits = tree_folder_waits(ctx, tree_id, own, queued.values(), written) if queued else ("", {})
        if folder and any(folder in waits.get(answer, ()) for answer in queued.values()):  # each folder it waits for
            if folder in written:
                raise ValueError(f"a delegated run of yours still writes in {folder}, which the selected queued work "
                                 "waits for, so it cannot start before that run ends: wait for the run first, or name "
                                 "it beside the task in await_messages(runs)")
            raise ValueError(f"this sleep keeps the lane of your folder {folder}, which the selected queued work waits "
                             "for, so it cannot start while you wait for it here: wait on another source or end this "
                             "turn; a cold sleep releases the lane unless your bound external runs or live writing "
                             "members keep it")
    gaps: List[Dict[str, str]] = []
    if mode == MODE_COLD:
        blockers = cold_blockers(ctx, chosen=chosen, allow_transfer=True, gaps=gaps)
        if blockers:
            raise ColdSleepBlocked(blockers)
    from ouroboros.pause_notices import gap_fact, gap_words

    unwatched = gap_fact(gaps)  # damaged rows no link ties to this tree: armed beside, never waited for
    given_up = _cold_sleep_words(ctx, chosen) if mode == MODE_COLD and not retains_lane else ""
    sleep_id = uuid.uuid4().hex
    ctx._owner_wait_requested = f"sleep:{sleep_id}"
    ctx._model_sleep = {"sleep_id": sleep_id, "mode": mode, **chosen}
    ctx._owner_wait_deadline_at = chosen.get("wake_at") or ""
    said = sleep_text(sleep_wake(chosen, {task: task for task in named_tasks(chosen)}))  # the work line's clauses
    return {"reason": "sleep_armed", "sleep_id": sleep_id, "mode": mode, "slept": False,
            "note": "The sleep begins after this tool batch completes; you wake at the next round with the reason. "
                    + (said or "Sleeping until it is woken")
                    + "; owner input and a new question from your own executors always wake you."
                    + (" The named tasks under ended had already ended: read their results; this sleep does not "
                       "wait for them." if ended else "")
                    + gap_words(unwatched, "This cold sleep does not watch"),
            **({"gives_up": given_up} if given_up else {}), **({"membership_gaps": unwatched} if unwatched else {}),
            # A turn on a thread of the server holds no process of its own: that size is not its sleep's.
            **(process_memory() if mode == MODE_WARM and not inline_execution(ctx) else {}), **told}


def request_default_sleep(ctx: Any, chosen: Dict[str, Any]) -> Dict[str, Any]:
    """A wait whose mode the mind did not name (owner Q2=A): the process is released once everything
    it holds is exactly saved (cold); what cannot be handed over keeps it (warm), and the receipt names
    that (``kept_process``). Services and a conversation turn (no project seat to release) sleep warm.
    The answer is ``request_sleep``'s, with the mode taken."""
    from ouroboros.task_carrier import LANE_CONVERSATION, execution_owner

    kept: List[Dict[str, str]] = []
    if getattr(ctx, "_child_resumes_before_sleep", None):
        kept = [{"kind": "child Resume", "detail": "selection answers are still held by this process"}]
    elif not chosen.get("services") and execution_owner(ctx).get("lane") != LANE_CONVERSATION:
        try:
            return request_sleep(ctx, chosen, MODE_COLD)
        except ColdSleepBlocked as exc:
            kept = exc.blockers
    named = [_cold_blocker_label(b) for b in kept]
    try:
        outcome = request_sleep(ctx, chosen, MODE_WARM)
    except ValueError as exc:
        if not named:
            raise
        raise ValueError(f"warm sleep refused: {exc}. Cold sleep blocked by {'; '.join(named)}") from exc
    if named and outcome.get("reason") == "sleep_armed":
        outcome.update(kept_process=named, note=outcome["note"] + " Your process stays (warm) for: "
                       + "; ".join(named) + ".")
    return outcome


def begin(ctx: Any, *, started_at: float | None = None) -> None:
    """Open a sleep, or restore its known wall start onto this process's monotonic clock."""
    now = time.time()
    started = now if started_at is None else started_at
    waiter = getattr(ctx, "model_wait_context", None)
    if waiter is not None:
        waiter.sleep_started_monotonic = time.monotonic() - max(0.0, now - started)
    ctx._model_sleep_started = started
    from ouroboros.swarm_wait_facts import sleep_started
    sleep_started(ctx, started)


def end(ctx: Any) -> float:
    """The task runs again: fold the slept wall time into the ONE paused carrier."""
    started = float(getattr(ctx, "_model_sleep_started", 0.0) or 0.0)
    slept = max(0.0, time.time() - started) if started else 0.0
    ctx._model_sleep_started = 0.0
    ctx._budget_paused_sec = float(getattr(ctx, "_budget_paused_sec", 0.0) or 0.0) + slept
    waiter = getattr(ctx, "model_wait_context", None)
    if waiter is not None:
        waiter.sleep_started_monotonic = None
        waiter.budget_paused_sec = float(waiter.budget_paused_sec or 0.0) + slept
    return slept


IN_SLOT_WAIT_KIND = "in_slot_wait"


def announce_resumed(ctx: Any, outcome: Any = "") -> None:
    """The task's own stack runs again after a wait: re-announce it as its start does.

    A warm resume continues the same attempt, so no new start tells a chat
    transport that preparation goes on (DESIGN §9, Telegram typing). A stopping
    control resumes nothing; the owner's Resume of a warm Pause does. Best effort:
    a lost frame costs one missed cue, never the wait.
    """
    from ouroboros.utils import utc_now_iso

    reason, queue = str(outcome or ""), getattr(ctx, "event_queue", None)
    from ouroboros.swarm_wait_facts import sleep_woke
    sleep_woke(ctx, reason)
    task_id = str(getattr(ctx, "task_id", "") or "")
    if queue is None or not task_id or (reason.startswith("control:") and reason != "control:owner_resume"):
        return
    try:
        queue.put({"type": "typing_start", "task_id": task_id, "chat_id": getattr(ctx, "current_chat_id", None),
                   "phase": "thinking", "ts": utc_now_iso()})
    except Exception:
        log.debug("resume announce failed for %s", task_id, exc_info=True)


def _slot_event(ctx: Any, key: str, phase: str, kind: str = IN_SLOT_WAIT_KIND, **facts: Any) -> None:
    from ouroboros.utils import emit_cognitive_operation_event

    emit_cognitive_operation_event(
        getattr(ctx, "event_queue", None), task_id=str(getattr(ctx, "task_id", "") or ""),
        operation_id=f"{IN_SLOT_WAIT_KIND}:{key}", phase=phase, kind=kind,
        task_attempt=getattr(ctx, "task_attempt", None), **facts)


def declare_in_slot_wait(ctx: Any, key: str, until_ts: float, *, task_ids=(), kind: str = IN_SLOT_WAIT_KIND,
                         model_request: Dict[str, Any] | None = None) -> None:
    """Hold the slot for mail, tasks, a delegate or a review. The same key renews it.
    A direct turn reads the local mark, a pooled task the RUNNING lease. Both expire even if the end event is lost.
    Only what the key names may be preparing a reply (gateway/reply_preparation.py). A connection_wait or
    consent_wait for the task's own model also suppresses silence alerts but keeps its place among the acting
    (pool_admission), so an outage starts no more work. The lease carries model_request to readers of that task.
    """
    waits = getattr(ctx, "_in_slot_waits", None)
    if not isinstance(waits, dict):
        waits = {}
        try:
            ctx._in_slot_waits = waits
        except Exception:  # a context that cannot carry the mark still waits; only the cue misses it
            log.debug("in-slot wait mark unavailable for %s", getattr(ctx, "task_id", ""), exc_info=True)
    waits[key] = float(until_ts)
    _slot_event(ctx, key, "started", kind, lease_until=float(until_ts), wait_for_tasks=list(task_ids),
                **({"model_request": model_request} if model_request else {}))


def end_in_slot_wait(ctx: Any, key: str, *, announce: bool = True) -> None:
    """The slot wait ``key`` returned: retract its mark and lease, and re-announce the task that goes on."""
    waits = getattr(ctx, "_in_slot_waits", None)
    if isinstance(waits, dict):
        waits.pop(key, None)
    _slot_event(ctx, key, "finished")
    if announce:
        announce_resumed(ctx)


@contextlib.contextmanager
def in_slot_wait(ctx: Any, window_sec: float, target: str = "mail", *, task_ids=()) -> Iterator[None]:
    """``declare_in_slot_wait`` for one bounded window (plus a short teardown margin)."""
    key = f"{target}:{uuid.uuid4().hex}"
    declare_in_slot_wait(ctx, key, time.time() + max(0.0, float(window_sec)) + 5.0, task_ids=task_ids)
    try:
        yield
    finally:
        end_in_slot_wait(ctx, key)


def resumer_words(by: Any) -> str:
    """An explicit Resume named from its grant's ``by`` (``budget_resume``); '' when it names nobody."""
    actor = str(by.get("actor") or "") if isinstance(by, dict) else ""
    if actor == "owner":
        return "an explicit Resume by your human"
    if actor == "host":  # its own act, in its own words (``control_actor.host_control``)
        return str(by.get("text") or "")
    if actor != "ouroboros":
        return ""
    reason = " ".join(str(by.get("text") or "").split())  # whole: a resumer's reason is never cut
    return ("an explicit Resume by Ouroboros" + (f" (task {by['task_id']})" if by.get("task_id") else "")
            + (f', saying "{reason}"' if reason else ""))


def _utc(stamp: Any) -> str:
    try:
        return (datetime.datetime.fromtimestamp(float(stamp), datetime.timezone.utc).isoformat(timespec="seconds")
                if stamp and not isinstance(stamp, bool) else "")
    except (TypeError, ValueError, OverflowError, OSError):
        return ""


def _wake_times(ready_at: Any, granted_at: Any, started_at: Any) -> str:
    """A cold return's times, each said only when known (an epoch time, never invented): when its wake became ready,
    when it was granted and when the work started, with the wait for a turn after readiness named apart."""
    ready, granted, started = _utc(ready_at), _utc(granted_at), _utc(started_at)
    wake = " and ".join(filter(None, (ready and f"became ready at {ready}", granted and f"was granted at {granted}")))
    turn = (f": you waited {max(0.0, float(started_at) - float(ready_at)):.0f}s for your turn after the wake was ready"
            if ready and started else "")
    return (f"The wake {wake}. " if wake else "") + (f"Your work started at {started}{turn}. " if started else "")


def wake_notice(chosen: Dict[str, Any], outcome: str, slept: float | None, by: Any = None, *, ctx: Any = None,
                ready_at: Any = None, granted_at: Any = None, started_at: Any = None) -> Dict[str, Any]:
    """Host facts for the woken model: what woke it — a fact, never a verdict.

    ``slept`` is ``None`` when no sleep start was recorded: no duration is claimed. ``by`` is the declared actor of
    the Resume grant that ended a cold sleep (``budget_resume``); it names that Resume instead of an unnamed control.
    A cold return passes the epoch times its wake became ready (the sleep-wake pass's observation), was granted and
    started the work (the grant's consumption), and its caller measures ``slept`` to readiness when that is known:
    the time spent waiting for a turn after it is said apart (``_wake_times``). A warm wake passes none."""
    from ouroboros.pause_notices import FILES_MAY_DIFFER, TOOLS_ENDED

    native = isinstance(chosen.get("task_wait") or chosen.get("run_wait"), dict)  # its result: a host notice
    what = "the wake time you chose" if outcome == "timeout" else ""
    if not what:
        if outcome.startswith("task:"):
            _prefix, task_id, status = (outcome.split(":", 2) + ["", ""])[:3]
            what = (f"task {task_id} reaching {status}" + (" for the task wait you chose" if native else
                    "; get_task_result holds its result") + "; settled is not success")
        elif outcome.startswith("beacon:"):
            what = f"an attention beacon from task {outcome[7:]}"
        elif outcome.startswith("task_wait:unknown:"):
            what = (f"task {outcome[18:]}{' of the task wait you chose' if native else ' you named'} having no "
                    f"readable record{' or queue row' if native else ''}; its state is unknown, not success")
        elif outcome.startswith("run:"):
            what = f"delegated run {outcome[4:]} reaching an engine terminal state; its outcome may still wait to be collected"
        elif outcome.startswith("run_question:"):
            what = f"delegated run {outcome[13:]} requesting input; it waits for the answer to its retained question"
        elif outcome.startswith("service:"):
            _prefix, name, state, code = (outcome.split(":", 3) + ["", "", ""])[:4]
            code = f"return code {code}" if code != "unknown" else "a return code this backend does not observe"
            what = (f"service {name} exiting with {code}; an exit is a fact, not a verdict"
                    if state == "exited" else
                    f"the selected start of service {name} becoming unobservable (stopped, replaced by a new start, "
                    "lost to a restart, or an inconclusive backend probe) — its outcome is unknown, not success")
        elif outcome.startswith("mail:"):
            what = f"mail from {outcome[5:]}"
        elif outcome.startswith("coordination:"):
            what = f"direct child {outcome[13:]} needing you (its attention beacon or terminal)"
        elif outcome.startswith("control:") or outcome == "owner_text":
            what = "the owner's message or control"
        else:
            what = outcome or "an unconfirmed input"
    if (resumer := resumer_words(by)) and (not outcome or outcome.startswith("control:")):
        what = resumer
    extra = ""
    if beacon := _message_beacon(ctx, chosen, outcome):
        import json

        page = json.dumps(beacon.get("early_return") or beacon, ensure_ascii=False, indent=2)
        extra = f"\n[CHILD_BEACONS]\n{page}\n[/CHILD_BEACONS]"
    return {"role": "user", "content": (
        "[SYSTEM NOTICE]\nYou slept" + ("" if slept is None else f" {slept:.0f}s")
        + f" ({chosen.get('mode') or 'warm'}) and were woken by {what}. " + _wake_times(ready_at, granted_at, started_at)
        + "Mail you did not select stayed unread and reaches you now with everything else pending. "
        + ("The wait's current result follows in a separate notice. " if native else "")
        + "The sleep did not count as execution time; an explicit deadline did not move."
        + (f" {TOOLS_ENDED} {FILES_MAY_DIFFER}" if chosen.get("mode") == "cold" else "") + extra)}


def enter_cold_sleep(limit_ctx: Any) -> None:
    """At an armed cold sleep, save the loop on the exact-pause carrier; only its chosen sources wake it.

    Observe the original child choices before writing a newer park. Bound runs
    need exact body acceptance; other writers/services block the park without
    ending any helper. Report the blockers and keep the model awake.
    """
    from ouroboros.budget_pause import request_pause, RAIL_MODEL_SLEEP
    from ouroboros.model_detach import is_detach, pool_available
    from ouroboros.tools.control_events import child_resume_sleep_gaps
    ctx = getattr(getattr(limit_ctx, "tools", None), "_ctx", None)
    sleep = getattr(ctx, "_model_sleep", None)
    if not isinstance(sleep, dict) or sleep.get("mode") != MODE_COLD:
        return
    blockers = cold_blockers(ctx, allow_transfer=True)
    detach = is_detach(sleep)
    if detach and not pool_available().get("available"):
        blockers.append({"kind": "worker_pool_unavailable"})
    if gaps := ([] if blockers or detach else child_resume_sleep_gaps(ctx)):
        blockers = [{"kind": "child Resume", "detail": "; ".join(gaps)}]
    if blockers:
        if getattr(ctx, "_owner_wait_requested", "") == "sleep:" + str(sleep.get("sleep_id") or ""):
            ctx._owner_wait_requested, ctx._owner_wait_deadline_at = "", ""
        ctx._model_sleep = None
        limit_ctx.messages.append({"role": "user", "content": (
            "[SYSTEM NOTICE]\nYour cold sleep was not taken: " + _cold_blocker_text(blockers, gaps=gaps) + ".")})
        return
    if withdraw_for_new_holds(ctx, limit_ctx.messages):
        return  # a newly seen hold reaches the mind before the park
    request_pause(limit_ctx, rail=RAIL_MODEL_SLEEP, scope="task", reason_text="The model chose a cold sleep.")
    if getattr(ctx, "_owner_wait_requested", "") == "sleep:" + str(sleep.get("sleep_id") or ""):
        ctx._owner_wait_requested, ctx._owner_wait_deadline_at = "", ""
    ctx._model_sleep = None  # no continuation owner: the ordinary loop continues awake
