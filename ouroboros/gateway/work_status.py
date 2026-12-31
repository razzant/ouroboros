"""One work, one status: the pure classification behind ``/api/state`` ``works``.

A work is one request — the owner's or Ouroboros's own — together with every
Continue episode and every live member (helper tasks, delegated runs still working,
answer upkeep still in flight). The census (``gateway/state.py``) keeps its
frozen per-root rows; this module groups the same facts into works and gives
each work one state: an activity word from a closed set, typed reasons with one
English sentence each, its tails, whose turn it is, and what can release it.
Every surface and Ouroboros's own context read the result; none derives a word
of its own.

The word and its reason describe one subject. While the current episode lives,
the word is the episode's own state and its reason the episode's; what still runs
beside it (helpers, external runs, review work beside an episode that does not
execute, runs nobody can confirm) is a typed ``tails`` list, said as a second fact and never promoted into
the word: a paused episode whose review still finishes reads Paused with
"Review work finishing", not Working. ``live`` says whether anything actually
executes, which the room's mark shows. Only an ended episode, or a Continue held
for its earlier attempt, takes its word from what still runs.

The vocabulary splits by what releases a state. ``paused`` stays until someone
presses Resume, and its reason says who or what stopped it: the author a Pause
declared (the owner's press, Ouroboros's own sentence), the app stopping, the
spending limit, a technical problem; a Pause that declared nobody names nobody.
``waiting`` continues when what it waits for happens: helpers of an earlier
attempt finishing, a model becoming available, the owner's sign-in or answer.
A Continue's wait over a recorded unknown outcome of its earlier attempt also
offers Resume, which only asks its door to check that outcome.
A sleep whose chosen helper a stop holds does not: a ``held`` tail says so.
``turn`` names what waits for the owner; ``release`` says who can move it.

No I/O, no clocks, no thresholds: the server adapter (``work_projection``) and
the worker-side roster supply the observations; equal inputs give equal works.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional

from ouroboros.model_sleep import SLEEP_CLAUSES, named_tasks, sleep_text, sleep_wake
from ouroboros.pause_notices import AUTHORITY_WAIT_TEXTS
from ouroboros.project_admission import ENDING_LABEL, HOLD_LABELS
from ouroboros.project_placement import PROJECT_FOLDER_WAIT_LABEL
from ouroboros.subagent_messages import last_words
from ouroboros.work_stop import STOP_TEXT, activity_stop_view, control_identity, door_holders, last_resume, writer_wait

ACTIVITY_ORDER = ("working", "queued", "waiting", "paused", "unknown")
TRANSITIONS = ("none", "finalizing", "pausing")

# One owner sentence per reason code (the TASK_CAUSE_PHRASES discipline): keyed on the code
# only, a code with no sentence stays raw, and the raw code stays typed beside it.
REASON_TEXT = {
    **STOP_TEXT,
    "model_handoff": "a model request has no recorded result",
    "earlier_attempt_finishing": ("Continue starts when the subagent of the earlier attempt finishes",
                                  "Continue starts when {count} subagents of the earlier attempt finish"),
    "earlier_runs_finishing": ("Continue starts when the external run of the earlier attempt finishes",
                               "Continue starts when {count} external runs of the earlier attempt finish"),
    # Its earlier attempt's work settled, and the host's own start was refused for another reason (``last_resume``).
    "start_refused": "Continue tries to start again by itself",
    "helpers_running": ("1 subagent still working", "{count} subagents still working"),
    "delegated_running": ("1 external run still working", "{count} external runs still working"),
    "owner_answer": "Waiting for your answer",
    "no_progress": "No recorded progress",
    "model_access": "The model needs you: sign in or restore access",
    "model_wait": "Waiting for the model to become available",
    "project_admission": "Waiting for Project verification",
    "queued": "",  # no recorded cause: never claim one (a free worker); ``queued_reason`` names a recorded one
    "review_work_finishing": "Review work finishing",
    "external_runs_unconfirmed": ("1 external run may still be running", "{count} external runs may still be running"),
    "external_runs_open": ("1 external run is open", "{count} external runs are open"),
    # A dated record's last word on a run no current observation answered (a worker's roster): past words only.
    "external_runs_last_working": ("1 external run last observed working",
                                   "{count} external runs last observed working"),
    "external_runs_last_waiting": ("1 external run last observed waiting",
                                   "{count} external runs last observed waiting"),
    # A sleeping episode's chosen helpers a stop holds, by who releases them (classify_member's release).
    "awaited_helpers_mind": ("1 subagent it waits for is paused until Ouroboros resumes it",
                             "{count} subagents it waits for are paused until Ouroboros resumes them"),
    "awaited_helpers_owner": ("1 subagent it waits for is paused until you resume it",
                              "{count} subagents it waits for are paused until you resume them"),
    "awaited_helpers_paused": ("1 subagent it waits for is paused", "{count} subagents it waits for are paused"),
    # A turn's start step before its own Main call (census ``turn_phase``, supervisor.active_activity.TURN_PHASES).
    "turn_admitted": "Setting up the turn",
    "turn_started": "Starting the turn",
    "turn_context_building": "Building context",
    "turn_context_built": "Context ready",
    # A live inline turn's recorded Stop, until its next stop check (the census work fact ``cancel_pending``).
    "stop_requested": "Stop requested: it ends at its next step",
}
PEER_ANSWER, PEER_ANSWER_FROM = "Waiting for the linked Ouroboros's answer", "Waiting for {name}'s answer"
_TURN_STEPS = ("admitted", "started", "context_building", "context_built")
_CALL_STEPS = ("requested", "dispatched")  # its Main call started (supervisor.active_activity.CALL_PHASES)


def isolated(name: Any) -> str:
    """A work's name inside a sentence, set apart in its own direction (U+2068 first-strong isolate … U+2069): a title
    in another script or direction never breaks the sentence around it. Browser twin: work_status.js ``isolated``."""
    return f"\u2068{name}\u2069"


def sleep_reason(sleep: Any, names: Mapping[str, str], **base: Any) -> Dict[str, Any]:
    """The ``sleeping`` reason saying what this sleep waits for (``wake``: ``model_sleep.sleep_wake``'s clauses, each
    chosen task named only by the census row the projection already holds, ``names``, never by its id), its time as
    the instant it was given."""
    entry = {**reason("sleeping"), **base}
    wake = sleep_wake(sleep, names)
    if wake:
        entry.update(text=sleep_text(wake, isolated), wake=wake)
    return entry


# A queued root another tree keeps out of its folder's lane now (``dispatch_choice.lane_waits``),
# said by that work's name. Browser twin: work_status.js reasonText (the web fixture pins both).
QUEUED_BEHIND = "behind “{name}”"
CHECKOUT_WAIT = "Waiting for Ouroboros to run from its source checkout"


def queued_reason(wait: Any, names: Mapping[str, str], *, checkout: bool = False) -> Dict[str, Any]:
    """The ``queued`` reason. When the queue says which tree keeps this row out of its lane now and the list names
    that tree's work (``names``: tree id to the work's shown name), it says so by that name, with ``behind`` (its id,
    lane and, for a folder, the path) for the details; otherwise no cause, never a free worker, a position or a time.
    ``checkout``: an Evolution cycle no worker of this Python package takes (``waits_for_checkout``)."""
    if checkout:
        return {"code": "evolution_packaged_body", "text": CHECKOUT_WAIT}
    entry = reason("queued")
    wait = wait if isinstance(wait, Mapping) else {}
    holder, lane = str(wait.get("task_id") or ""), str(wait.get("lane") or "")
    name = names.get(holder, "") if holder else ""
    if name:
        folder = str(wait.get("folder") or "")
        entry.update(text=QUEUED_BEHIND.format(name=isolated(name)),
                     behind={"task_id": holder, "lane": lane, "name": name, **({"folder": folder} if folder else {})})
    return entry


def reason(code: str, *, count: Optional[int] = None, ids: Iterable[str] = (), since: Any = None) -> Dict[str, Any]:
    """One typed reason with its English sentence; an unknown code keeps its raw text."""
    phrase = REASON_TEXT.get(code)
    if isinstance(phrase, tuple):
        text = phrase[0] if count == 1 else phrase[1].format(count=count)
    else:
        text = phrase if phrase is not None else code
    row: Dict[str, Any] = {"code": code, "text": text}
    if count is not None:
        row["count"] = count
    ids = [str(item) for item in ids if item]
    if ids:
        row["ids"] = ids
    if since:
        row["since"] = since
    return row


def _peer_wait(wait: Any) -> bool:
    return isinstance(wait, Mapping) and (
        isinstance(wait.get("peer_question"), Mapping)
        or wait.get("reason") == "peer"
        or str(wait.get("quiz_id") or "").startswith("peer-question:"))


def _owner_wait(row: Mapping[str, Any]) -> str:
    """``owner_wait`` while a question positively waits for the owner, ``unknown`` on a gap, else ``''``.

    The census rule the cards apply (task_phase_chip.activityWaitPhase), on the server."""
    question = row.get("owner_wait") if isinstance(row.get("owner_wait"), dict) else row.get("required_question")
    question = question if isinstance(question, dict) else None
    if question:
        if _peer_wait(question):
            return ""
        state = question.get("quiz_state") or question.get("state")
        if (question.get("owner_wait_state") == "resumed" or question.get("wait_ended_at")
                or state in {"answered", "expired_terminal", "superseded", "closed"}):
            return ""
        if question.get("owner_wait_state") == "waiting" or question.get("wait_for_answer") is True \
                or question.get("state") == "waiting":
            return "owner_wait"
        return "unknown"
    return "unknown" if row.get("required_question_unavailable") else ""


def _current_waits(row: Mapping[str, Any]) -> List[tuple]:
    attempt = int(row.get("task_attempt") or 1)
    waits = row.get("model_waits") if isinstance(row.get("model_waits"), dict) else {}
    return [(key, wait) for key, wait in waits.items()
            if isinstance(wait, dict) and wait.get("state") == "waiting" and wait.get("task_attempt") == attempt]


def _start_step(row: Mapping[str, Any]) -> str:
    """The start step a turn stands at before its own Main call, else ''. An inline executor's row says it by
    its census phase (``preparing``); a conversation-lane row's phase says only whether a carrier holds it
    (``conversation_lane.lane_turn_rows``) and a pooled member's only that a worker runs it (``carrier``, from
    ``gateway.state``), so a row its worker holds says it by its frame-fed ``turn_phase`` until a call of its
    own is observed."""
    step = str(row.get("turn_phase") or "")
    if step not in _TURN_STEPS:
        return ""
    if row.get("phase") == "preparing":
        return step
    carried = row.get("phase") == "working" and row.get("carrier") == "worker"
    return step if carried and not isinstance(row.get("model_activity"), dict) else ""


def _call(row: Mapping[str, Any]) -> str:
    """The exact-call word a working member is in (the cards' modelActivityPresentation); a direct turn
    whose own call start precedes its census phase's move says the word that move gives, never more."""
    phase = row.get("phase")
    if phase == "preparing":
        return "working" if row.get("turn_phase") in _CALL_STEPS else "preparing"
    activity = row.get("model_activity") if isinstance(row.get("model_activity"), dict) else {}
    operation = activity.get("phase")
    if operation in {"dispatching", "awaiting_response"}:
        return "sending"
    if operation == "preparing":
        return "preparing"
    if phase == "thinking":
        return "thinking"
    return "preparing" if _start_step(row) else "working"


def earlier_starts(task_id: str, raw: Mapping[str, Any]) -> bool:
    """A Continue's writer wait records only unconfirmed starts of its predecessor or starts it carried.

    Read reconciliation's saved blockers only. The addressed Resume verifies lineage and read-only access afresh
    (``delegate_resume.predecessor_starts``); a predecessor's decision is evidence of carriage, not approval here.
    """
    hold = raw.get("hold") if isinstance(raw.get("hold"), dict) else {}
    edge = raw.get("continuation") if isinstance(raw.get("continuation"), Mapping) else {}
    predecessor, blockers = str(hold.get("predecessor_task_id") or ""), hold.get("blockers")

    def unconfirmed(entry: Any) -> bool:
        start = entry.get("ordinary_start") if isinstance(entry, dict) else None
        if (not isinstance(start, dict) or entry.get("kind") != "delegated_run" or entry.get("run_id")
                or entry.get("stop_outcome") != "pending_invocation_unbound" or not start.get("invocation_id")
                or start.get("invocation_id") != entry.get("invocation_id") or not start.get("task_id")
                or start.get("task_id") != entry.get("task_id")):
            return False
        tree, decisions = start.get("root_task_id"), entry.get("resume_decisions")
        prior = decisions.get(predecessor) if isinstance(decisions, dict) else None
        return bool(tree and (tree == predecessor or isinstance(prior, dict)
                              and (prior.get("successor_of"), prior.get("creation")) == (tree, "lookup_only")))

    return bool(task_id and predecessor and writer_wait({"_budget_pause_hold": hold}) and hold.get("root_task_id") == task_id
                and edge.get("predecessor_task_id") == predecessor and str(raw.get("root_task_id") or task_id) == task_id
                and not raw.get("parent_task_id") and isinstance(blockers, list) and blockers
                and all(map(unconfirmed, blockers)))


_RUNNING_PHASES = {"working", "thinking", "preparing", "finalizing"}
_ACTIVE_PHASES = _RUNNING_PHASES | {"queued"}


def classify_member(row: Mapping[str, Any], raw: Optional[Mapping[str, Any]] = None,
                    names: Optional[Mapping[str, str]] = None,
                    works: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """Classify one census row (``decision_owners`` shape) with the raw facts the census drops.

    ``raw`` carries the queue row's hold and pause records, the declared author of the tree's Pause
    (``pause_by``, ``control_actor.pause_author``), the members that Pause already parked and the task's
    own identity facts (see ``work_projection``), ``running`` when the queue runs it, its current worker ``owner_wait``,
    ``connection_wait`` while its requests cannot reach its model (``consent_wait``: only the owner's word, in its card),
    ``sent_review`` while a review it sent from a warm park still runs, ``cancel_pending`` while a live inline
    turn's recorded Stop waits for its next stop check, the latest ``resume_attempt``, and ``tail_unknown`` while only
    what nobody can confirm holds an answered root's requested Pause; ``names`` are the census rows' work names, which
    a sleep says what it waits for by (``sleep_reason``); ``works`` names each tree's work as the list shows it, which
    a queued root says the work it stands behind by (``queued_reason``, from the census's ``lane_wait``). Returns the member's own state only; ``live`` says whether
    the member itself executes now: under a settling Pause only a running member the Pause has not parked does, never
    a queued one or one that already saved its place. A held member's refused attempt about the control holding it
    now is ``last_resume``: dated history beside the reason, never one, except the host's own start of a Continue
    whose earlier work settled: that refusal, not the wait, is then why it has not started."""
    raw, names = raw or {}, names or {}
    task_id = str(row.get("activity_id") or "")
    phase = str(row.get("phase") or "unknown")
    state: Dict[str, Any] = {"task_id": task_id, "activity": "unknown", "transition": "none", "call": "",
                             "reasons": [], "turn": [], "release": "self", "confirmed": True, "live": False}
    if type(attempt := raw.get("queue_attempt")) is int and attempt >= 0:
        state["queue_attempt"] = attempt
    if type(attempt := raw.get("task_attempt")) is int and attempt >= 0:  # its physical one, and its Standard retry
        state.update({"task_attempt": attempt, **({"standard_retry": True} if raw.get("standard_retry") is True else {})})
    if phase == "unknown":
        state["confirmed"] = False
        return state
    hold = row.get("project_admission_hold")
    project_reason = reason("project_admission") if isinstance(hold, dict) and hold else None
    if project_reason and hold.get("label"):
        project_reason["text"] = str(hold["label"])
    if phase in {"budget_paused", "budget_pausing"}:
        view = activity_stop_view(dict(row), dict(raw))
        state["stop"], state["refusal"] = view["stop"], view["refusal"]
        point = raw["_budget_pause"] if view["waiting"] and isinstance(raw.get("_budget_pause"), Mapping) else None
        state["reasons"].append(sleep_reason((point or {}).get("sleep"), names, **view["reason"])
                                if view["reason"]["code"] == "sleeping" else view["reason"])
        state["resumable"] = view["resumable"]
        if attempt := last_resume(raw.get("resume_attempt"), control_identity(view, raw.get("hold"))):
            state["last_resume"] = attempt
            if view["waiting"] and attempt["by"]["actor"] == "host":
                state["reasons"] = [reason("start_refused", since=attempt["at"])]
        if project_reason:
            # A writer's exit alone cannot start this Continue. The earlier helpers remain visible as tails.
            ahead = view["waiting"] and (state["reasons"][0]["code"] == "earlier_work_unconfirmed"
                                         or hold.get("reason") in HOLD_LABELS or hold.get("ending"))
            state["reasons"].insert(0 if ahead else len(state["reasons"]), project_reason)
        state["activity"] = "waiting" if view["waiting"] else "paused"
        if point is not None:
            state["waits_on"] = named_tasks(point.get("sleep"))  # its saved tasks: a held one is said
        # Which episodes may ask for its release (internal: ``awaited_tails`` names no releaser for another).
        state["door_holders"] = sorted(door_holders({"id": task_id, **{key: row.get(key) or raw.get(key)
                                                                      for key in ("root_task_id", "parent_task_id")}}))
        state["release"] = ("owner" if view["release"] == "owner" else "mind" if view["resumable"]
                            else "self" if view["waiting"] else "none")
        if phase == "budget_pausing" and not view["waiting"] and raw.get("running", row.get("live")) \
                and task_id not in set(raw.get("parked") or ()):
            state.update(activity="working", transition="pausing", live=True)
        if raw.get("tail_unknown"):
            # An answered root whose requested Pause only what nobody can confirm holds (``gateway/state.py``): its
            # word is unknown, never running nor a settled Pause; Resume refuses until that tail ends.
            state.update(activity="unknown", release="none", resumable=False)
        state["sent_review"] = bool(raw.get("sent_review"))
        state["reviews_finishing"] = bool(row.get("finishing_reviews") or state["sent_review"])
        state["model_handoffs"] = list(raw.get("model_handoffs") or ())
        if _owner_actions({**row, "stop": view["stop"], "refusal": view["refusal"]})[1]:
            state["turn"].append({"kind": "action", "task_id": task_id, "code": view["reason"]["code"]})
        if raw.get("execution_transport") is not None:  # a stopped call has ended; it never resumes
            state.update(release="none", turn=[], resumable=False)
        # A Continue still waiting over unconfirmed starts of its predecessor may be asked to check them (``check``): a
        # request to its Resume door, which releases nothing here; `controls_for` offers it when nothing outranks it.
        if (offer := row.get("close_expired")) or raw.get("deadline_expired"):  # withheld Close: Stop, never Resume
            state.update(release="none", turn=[], resumable=False, **({"close_expired": offer} if offer else {}))
            state["reasons"].insert(0, {"code": "deadline_expired", "text": "Deadline expired"})
        elif raw.get("execution_transport") is None and state["activity"] == "waiting" and state["reasons"][0]["code"] == "earlier_work_unconfirmed" \
                and earlier_starts(task_id, raw):
            state["check"] = True
        if state["resumable"] and (returns := view["stop"].get("returns_on")):
            state["returns_on"] = returns
        return state
    if phase not in _ACTIVE_PHASES:
        state["confirmed"] = False
        return state
    human = sorted(_owner_actions(row)[0]) if isinstance(row.get("model_waits"), dict) and row["model_waits"] else []
    if human:
        state["release"] = "owner"
        state["turn"].extend({"kind": "action", "task_id": task_id, "wait_id": key, "code": "model_access"}
                             for key in human)
    wait = _owner_wait(row)
    if wait == "owner_wait":
        question = row.get("owner_wait") if isinstance(row.get("owner_wait"), dict) else row.get("required_question")
        quiz = str((question or {}).get("quiz_id") or "")
        state.update(activity="waiting", release="owner")
        state["reasons"].append(reason("owner_answer"))
        state["turn"].insert(0, {"kind": "question", "task_id": task_id, **({"quiz_id": quiz} if quiz else {})})
        return state
    if wait == "unknown":
        state["confirmed"] = False
        return state
    # A warm sleeper keeps its worker and frozen census phase, but executes nothing.
    # A current Pause above wins; an ended or older attempt's wait proves no sleep.
    waiting = raw.get("owner_wait")
    if isinstance(waiting, dict) and waiting.get("state") == "waiting" and waiting.get("reason") == "sleep" \
            and waiting.get("task_attempt") == int(row.get("task_attempt") or 1) \
            and isinstance(waiting.get("sleep"), dict) and waiting["sleep"].get("mode") == "warm":
        state["activity"] = "waiting"
        state["reasons"].append(sleep_reason(waiting["sleep"], names))
        state["waits_on"] = named_tasks(waiting["sleep"])
        return state
    # A peer-question wait executes nothing either; its own census row says so when no worker answers (only there).
    peer = waiting if isinstance(waiting, Mapping) else row.get("owner_wait")
    if _peer_wait(peer) and peer.get("state") == "waiting" \
            and peer.get("task_attempt") == int(row.get("task_attempt") or 1):
        pq = peer.get("peer_question") if isinstance(peer.get("peer_question"), Mapping) else {}
        sender = str(pq.get("sender") or "").strip()
        text = PEER_ANSWER_FROM.format(name=sender) if sender else PEER_ANSWER
        state["activity"] = "waiting"
        state["reasons"].append({"code": "peer_answer", "text": text})
        return state
    waits = _current_waits(row)
    # Its requests cannot reach the model (``loop_transport``): it redials by itself, and Wrap up or Hurry wakes it.
    state["redials"] = raw.get("connection_wait") == "connection_wait" and not waits
    if waits or state["redials"]:
        state["activity"] = "waiting"
        state["reasons"].append(reason("model_access", ids=human) if human
                                else reason("model_wait", ids=[key for key, _ in waits]))
        if phase == "finalizing":
            state["transition"] = "finalizing"
        return state
    if project_reason:
        state["activity"] = "waiting"
        state["reasons"].append(project_reason)
        return state
    if phase == "queued":
        state["activity"] = "queued"
        state["reasons"].append(queued_reason(raw.get("lane_wait"), works or {}, checkout=raw.get("checkout_wait") is True))
        return state
    if phase == "finalizing":
        state.update(activity="working", transition="finalizing", live=True)
        return state
    if phase in {"working", "thinking", "preparing"}:
        state.update(activity="working", call=_call(row), live=True)
        # The owner's recorded Stop leads: a working work, a silent one above all, may not reach the step that ends
        # it soon. The dated silence follows (owner 09.11, Q2 A) until the work's own progress ends the episode, a
        # fact for whoever waits, never a stop or a mark; then where its turn started.
        if raw.get("cancel_pending"):
            state["reasons"].append(reason("stop_requested"))
        silence = raw.get("silence_attention")
        if isinstance(silence, Mapping) and silence.get("state") == "pending_attention" and silence.get("last_progress_at"):
            state["reasons"].append(reason("no_progress", since=silence["last_progress_at"]))
        if step := _start_step(row):
            state["reasons"].append(reason(f"turn_{step}"))
        return state
    state["confirmed"] = False
    return state


def member_with_words(row: Mapping[str, Any], raw: Mapping[str, Any], names: Mapping[str, str],
                      works: Mapping[str, str]) -> Dict[str, Any]:
    """``classify_member``, and for a helper what its own card needs: its doors (``helper_controls``), what it said last
    (``subagent_messages.last_words``) and when its running attempt began, facts its census row already holds. A root
    has them on its work and its own census row, and a member this read cannot confirm has none. A row that is not
    running carries the time it was queued there, which starts no attempt: nothing then tells whether a
    retry's stored words are its own or the attempt's before it, so it says none."""
    state = classify_member(row, raw, names, works)
    if not state["confirmed"] or not row.get("parent_task_id"):
        return state
    started = row.get("started_at") if raw.get("running") or raw.get("owner_pause_warm") else None
    said = last_words(row, started) if started or int(row.get("task_attempt") or 1) <= 1 else {}
    return {**state, **said, **({"started_at": started} if started else {}), "controls": helper_controls(state, row, raw)}


def _can_wrap_up(member: Mapping[str, Any], row: Mapping[str, Any]) -> bool:
    """Whether a live member can still be asked to finish: it works, or it sleeps warm or redials, and the asking
    wakes it."""
    codes = {entry.get("code") for entry in member.get("reasons") or ()}
    return str(row.get("phase") or "") in _RUNNING_PHASES and (
        (member["activity"] == "working" and member.get("transition") in {"none", "finalizing"})
        or (member["activity"] == "waiting" and ("sleeping" in codes or bool(member.get("redials")))))


def helper_controls(member: Mapping[str, Any], row: Mapping[str, Any], raw: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """What a confirmed unfinished helper's own doors take, queued, waiting and paused ones included: Stop, which ends
    its helpers with it, and Wrap up. Hurry and Pause refuse a helper."""
    target = member["task_id"]
    if raw.get("nothing_to_stop"):
        return []
    return [*([{"action": "wrap_up", "target": target}] if _can_wrap_up(member, row) else []),
            {"action": "stop", "target": target, "scope": "cascade"}]


def controls_for(current: Optional[Mapping[str, Any]], current_row: Optional[Mapping[str, Any]], *,
                 earlier_live: Iterable[str] = (), live_roots: Iterable[str] = (),
                 presence_turn: bool = False, earlier_check: bool = False) -> List[Dict[str, Any]]:
    """The actions the work's doors accept for its present state, each on its exact target.

    ``current``/``current_row`` are the live current episode's classified state and census row (None when the
    episode ended); ``earlier_live`` the earlier episode roots that still own live members; ``live_roots`` every
    episode root to stop, current first; ``earlier_check``: the caller found nothing that outranks a waiting
    Continue's Resume check (``earlier_starts``). The doors stay the authority: a refusal they still return is shown."""
    earlier = [str(task_id) for task_id in earlier_live if task_id]
    roots = [str(task_id) for task_id in live_roots if task_id]
    controls: List[Dict[str, Any]] = []
    # A live inline Presence turn's doors are Stop (#2012) and, once moved to a Project as text (``presence_pause``),
    # Pause while it works and Resume while it is paused (#2566); Hurry and Wrap up have none for it, nor for its saved
    # work (``presence_turn``). Before its first durable write (``cancelable`` False) no door has a row to reach.
    presence = current_row is not None and current_row.get("kind") == "presence"
    if current is not None and current_row is not None and (not presence or current_row.get("presence_pause")):
        target = str(current.get("task_id") or "")
        phase = str(current_row.get("phase") or "")
        codes = {entry.get("code") for entry in current.get("reasons") or ()}
        # A live root, managed or a direct turn, and an answered root's upkeep: the hurry, stop and Pause doors
        # take them all; the Pause ends that upkeep at once. A warm sleep and a redial keep both: either control wakes them.
        if not (presence or presence_turn) and _can_wrap_up(current, current_row):
            controls += [{"action": "wrap_up", "target": target}, {"action": "hurry", "target": target}]
        # A Pause still settling keeps its Pause: the door coalesces a repeat, which retries an uncertain reply. A work
        # that will go on by itself with the next month's money can be told not to.
        if current.get("transition") in {"none", "finalizing", "pausing"} \
                and current["activity"] in {"working", "queued", "waiting"} \
                and "earlier_work_unconfirmed" not in codes and phase != "budget_paused" \
                or current.get("returns_on"):
            controls.append({"action": "pause", "target": target})
        if (current["activity"] == "paused" and current.get("resumable")) or (earlier_check and current.get("check")):
            controls.append({"action": "resume", "target": target})
    stoppable = current is not None and not (presence and current_row.get("cancelable") is False)
    for task_id in [*([str(current.get("task_id"))] if stoppable else []), *roots]:
        if task_id and task_id not in {entry["target"] for entry in controls if entry["action"] == "stop"}:
            controls.append({"action": "stop", "target": task_id, "scope": "cascade"})
    for task_id in earlier:
        controls.append({"action": "stop_earlier", "target": task_id, "scope": "cascade"})
    return controls


def _owner_actions(row: Mapping[str, Any]) -> tuple:
    from ouroboros.gateway.main_decisions import owner_actions

    return owner_actions(dict(row))


def _rank(activity: str) -> int:
    return ACTIVITY_ORDER.index(activity) if activity in ACTIVITY_ORDER else len(ACTIVITY_ORDER)


def _outcome(row: Mapping[str, Any]) -> str:
    axes = row.get("outcome_axes") if isinstance(row.get("outcome_axes"), dict) else {}
    lifecycle = axes.get("lifecycle") if isinstance(axes.get("lifecycle"), dict) else {}
    return str(lifecycle.get("status") or row.get("status") or "")


def shown_outcome(row: Mapping[str, Any]) -> str:
    """The settled word a work says beside ``Finalizing…``, in lifecycle terms but by its card's own fold
    (``outcome_phase``): ``cancelled`` for work that was stopped or cut off, ``failed`` only for a result that was
    checked and not accepted, else ``completed``, an answer delivered before its finalization was cut included."""
    status = _outcome(row)
    if status in {"completed", "failed"}:
        from ouroboros.project_dialogue import outcome_phase

        phase = outcome_phase({**row, "root_phase_checkpoint": {}}, {})
        return {"cancelled": "cancelled", "error": "failed", "working": status}.get(phase, "completed")
    return status


def mark_of(activity: str, confirmed: bool, *, live: bool = False, unknown: bool = False) -> str:
    """The shape a work or a room shows on every surface (docs/DESIGN.md "Status marks"): what the work does, never
    whose move it is (that is ``turn``). ``live`` (something actually executes) moves the mark whatever the word; an
    execution nobody can confirm draws a ring while nothing else moves. Work that is observed running keeps moving
    even in an incomplete read."""
    if live:
        return "moving"
    if unknown:
        return "ring"
    if activity == "working":
        return "moving"
    if not confirmed:
        return "ring"
    return {"queued": "still", "waiting": "still", "paused": "pause", "idle": "none"}.get(activity, "ring")


# Tail kinds: what still runs beside (or after) the current episode, each said by one REASON_TEXT sentence.
RUN_KINDS = ("run", "review")
TAIL_STATES = ("live", "unknown", "open")
# An unknown run's ``seen``: what a dated record last saw of its work (``delegate_feed.recorded_activity``: True
# working, False waiting), said in past words while the run stays unknown (``observe_member_runs``).
SEEN_TAILS = {True: "external_runs_last_working", False: "external_runs_last_waiting"}
# A run whose own task ended this way may outlive it unobserved: its liveness is unconfirmed, not running.
_FAILED_OWNER = frozenset({"failed", "cancelled"})


def run_tail(source: Any, owner: Optional[Mapping[str, Any]], *, stop_unknown: bool = False, start_state=None) -> tuple:
    """How one open delegated run is said beside its work, ``(kind, state)``: the one typing the server's work
    projection and Ouroboros's own roster share. A review-owned ``source`` is review work; a run nobody can confirm
    is one whose own task (``owner``, its stored result) ended failed or cancelled, or whose stop that task's live
    Pause could not confirm (``stop_unknown``, ``external_runs.EXTERNAL_STOP_UNKNOWN``); every other open run is
    live. Facts the readers already hold, never a new probe."""
    from ouroboros.delegate_registration_policy import review_owned_source

    if review_owned_source(source):
        return "review", "live"
    if stop_unknown or start_state == "unknown":
        return "run", "unknown"
    return "run", "live" if start_state in {"queued", "running"} or _outcome(owner or {}) not in _FAILED_OWNER else "unknown"


def _tail(kind: str, code: str, ids: List[str], *, state: str = "live", count: Optional[int] = None) -> Dict[str, Any]:
    entry = reason(code, count=len(ids) if count is None else count, ids=ids)
    entry.update(kind=kind, state=state)
    if code == "review_work_finishing":
        entry.pop("count", None)  # the fence names reviewed tasks, never a reviewer count
    return entry


def work_tails(helper_ids: List[str], runs: Iterable[Mapping[str, Any]], *, reviewing: bool = False,
               named: Iterable[str] = ()) -> List[Dict[str, Any]]:
    """What still runs beside an episode, in the order and words every reader says it: working helpers, live
    external runs, review work, runs a dated record last saw working or waiting (``SEEN_TAILS``), unconfirmed
    runs, then open runs whose executor is waiting. A current member and its work read the same state for each
    run. ``named`` holds the kinds the episode's own sentence says."""
    runs = [run for run in runs if run.get("kind") in RUN_KINDS and run.get("state") in TAIL_STATES]
    live = [str(run["run_id"]) for run in runs if run["kind"] == "run" and run["state"] == "live"]
    reviews = [str(run["run_id"]) for run in runs if run["kind"] == "review" and run["state"] == "live"]
    unknown = [str(run["run_id"]) for run in runs if run["state"] == "unknown" and run.get("seen") not in SEEN_TAILS]
    inactive = [str(run["run_id"]) for run in runs if run["kind"] == "run" and run["state"] == "open"]
    tails: List[Dict[str, Any]] = []
    if helper_ids and "helper" not in named:
        tails.append(_tail("helper", "helpers_running", list(helper_ids)))
    if live and "run" not in named:
        tails.append(_tail("run", "delegated_running", live))
    if reviewing or reviews:
        tails.append(_tail("review", "review_work_finishing", reviews))
    for seen, code in SEEN_TAILS.items():
        if past := [str(run["run_id"]) for run in runs if run["state"] == "unknown" and run.get("seen") is seen]:
            tails.append(_tail("run", code, past, state="unknown"))
    if unknown:
        tails.append(_tail("run", "external_runs_unconfirmed", unknown, state="unknown"))
    if inactive:
        tails.append(_tail("run", "external_runs_open", inactive, state="open"))
    return tails


def awaited_tails(current: Optional[Mapping[str, Any]], paused_helpers: Mapping[str, Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """The helpers a sleeping task chose to wait for (its saved selection, never every paused member) that a
    stop holds: they finish only after their own Resume, so the sleep does not end by itself. One ``held`` tail
    per classified release, named only when it is true here: Ouroboros for a mind release only when this
    episode holds the helper's request door (its root or parent), else no releaser at all (a Continue's
    predecessor's helper, or one that goes on by itself with the month's money). The episode keeps its word, its controls and its turn."""
    holder = (current or {}).get("task_id")
    selected: Dict[str, List[str]] = {"mind": [], "owner": [], "paused": []}
    for task_id in (current or {}).get("waits_on") or ():
        member = paused_helpers.get(task_id)
        if member is None:
            continue
        release = member["release"]
        can_name = release == "owner" or (release == "mind" and holder in (member.get("door_holders") or ())
                                          and not member.get("returns_on"))
        selected[release if can_name else "paused"].append(task_id)
    return [_tail("helper", f"awaited_helpers_{release}", ids, state="held")
            for release, ids in selected.items() if ids]


def model_tails(blockers: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    attempts = sorted({str(b["attempt_id"]) for b in blockers if b.get("kind") == "model_handoff"
                       and not b.get("review_owned") and b.get("attempt_id")})
    return [_tail("model", "model_handoff", attempts, state="unknown")] if attempts else []


def _runs_beside(member: Optional[Mapping[str, Any]], runs: List[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    # A running task's review belongs to its current step. A review can finish beside a wait or Pause.
    if member is not None and member.get("live") and member["transition"] != "pausing":
        return [run for run in runs if run["kind"] != "review"]
    return runs


def _member_state(member: Mapping[str, Any], runs: List[Mapping[str, Any]],
                  handoffs: Iterable[Mapping[str, Any]], awaited: List[Dict[str, Any]]) -> Dict[str, Any]:
    """This supervisor's own state, with only the concurrent work attributable to it."""
    state = {key: member[key] for key in ("activity", "transition", "call", "live", "release", "confirmed", "turn")}
    tails = work_tails([], _runs_beside(member, runs), reviewing=bool(member.get("sent_review")))
    tails += awaited + model_tails(handoffs)
    return {**state, "because": member["reasons"], "tails": tails,
            "mark": mark_of(member["activity"], member["confirmed"], live=member["live"]),
            **({"close_expired": member["close_expired"]} if member.get("close_expired") else {}),
             **{key: member[key] for key in ("queue_attempt", "task_attempt", "standard_retry", "last_line", "last_line_at",
                                             "started_at", "controls") if key in member},
             **{key: member[key] for key in ("last_resume", "returns_on") if member.get(key)}}


def _expired(member: Mapping[str, Any]) -> bool:
    return (member.get("reasons") or [{}])[0].get("code") == "deadline_expired"


def roll_up_work(work_id: str, members: List[Dict[str, Any]], *, episode: Mapping[str, Any],
                 name: str = "", room: Any = None, focus: Any = None, runs: Iterable[Mapping[str, Any]] = (),
                 outcome: str = "", gaps: Iterable[Dict[str, Any]] = ()) -> Dict[str, Any]:
    """One work from its classified members and its open delegated runs.

    ``episode`` is the current episode: ``{task_id, live, state?}`` — ``state`` is its own classified
    member when the episode root is live; an ended episode carries only its outcome. Helpers of any
    episode are the other members. ``runs`` are the work's unsettled delegated runs as
    ``{run_id, task_id?, kind: run|review, state: live|open|unknown}``. A current member's ordinary run
    carries its executor's observed activity. An unbound start has no member owner."""
    gaps = list(gaps)
    current = episode.get("state") if isinstance(episode.get("state"), dict) else None
    runs = [run for run in runs if run.get("kind") in RUN_KINDS and run.get("state") in TAIL_STATES]
    runs_by_task: Dict[str, List[Mapping[str, Any]]] = {}
    for run in runs:
        if task_id := run.get("task_id"):
            runs_by_task.setdefault(task_id, []).append(run)
    # Each paused member can report the whole tree's open model sends. The attempt names its own task.
    handoffs_by_task: Dict[str, List[Mapping[str, Any]]] = {}
    for member in members:
        for blocker in member.get("model_handoffs") or ():
            handoffs_by_task.setdefault(blocker.get("task_id") or "", []).append(blocker)
    runs = _runs_beside(current, runs)
    helpers = [member for member in members if member is not current]
    # Each sleeper looks up only its selected dependencies, not the whole tree.
    paused_helpers = {member["task_id"]: member for member in helpers if member["activity"] == "paused"}
    working_helpers = [member for member in helpers if member["activity"] == "working" and member["live"]]
    helper_ids = [member["task_id"] for member in working_helpers]
    live_runs = [str(run["run_id"]) for run in runs if run["kind"] == "run" and run["state"] == "live"]
    review_runs = [str(run["run_id"]) for run in runs if run["kind"] == "review" and run["state"] == "live"]
    unknown_runs = [str(run["run_id"]) for run in runs if run["state"] == "unknown"]
    reviewing = bool(review_runs) or any(member.get("reviews_finishing") for member in members)
    turn = [item for member in members for item in member["turn"]]
    held = current is not None and any(entry.get("code") == "earlier_work_unconfirmed" for entry in current["reasons"])
    named = set()  # tails a held Continue already names in its own sentence
    speaker = current  # the member whose reason the work says carries its dated Resume attempt beside it
    if held and (helper_ids or live_runs) and current["reasons"][0]["code"] != "project_admission":
        # A Continue held for its earlier attempt says what it waits for: those helpers or runs (owner's 17.10 words).
        sentence = (reason("earlier_attempt_finishing", count=len(helper_ids), ids=helper_ids) if helper_ids
                    else reason("earlier_runs_finishing", count=len(live_runs)))
        reasons = [sentence if entry.get("code") == "earlier_work_unconfirmed" else entry for entry in current["reasons"]]
        activity, transition, call, release = "working", "none", "", "self"
        named = {"helper", "run"}
    elif current is not None:
        # The live episode speaks: its word, its reason; what runs beside it is a tail, never its word.
        reasons = list(current["reasons"])
        activity, transition, call, release = current["activity"], current["transition"], current["call"], current["release"]
    elif working_helpers or live_runs or reviewing:
        # The episode ended: what still runs is all there is.
        reasons, activity, release = [], "working", "self"
        transitions = {member["transition"] for member in working_helpers}
        transition = "finalizing" if transitions == {"finalizing"} else (
            "pausing" if "pausing" in transitions and "none" not in transitions and not live_runs else "none")
        calls = {member["call"] for member in working_helpers if member["call"]}
        call = calls.pop() if len(calls) == 1 and not live_runs else ""
    elif members:
        # Among equal words a resumable paused helper speaks before an expired one: the work says Deadline expired
        # only when every paused member's deadline has passed, in whatever order the members arrive.
        lead = speaker = min(members, key=lambda member: (_rank(member["activity"]), _expired(member)))
        reasons = list(lead["reasons"])
        activity, transition, call, release = lead["activity"], lead["transition"], lead["call"], lead["release"]
    else:
        # Only runs nobody can confirm remain: the work stays listed (its Stop reaches them), its word unconfirmed.
        reasons, activity, transition, call, release = [], "unknown", "none", "", "none"
    awaiting = awaited_tails(current, paused_helpers)
    tails = work_tails(helper_ids, runs, reviewing=reviewing, named=named) + awaiting
    tails += model_tails(b for blockers in handoffs_by_task.values() for b in blockers)
    episode_live = bool(current is not None and current.get("live"))
    live = episode_live or bool(working_helpers or live_runs or reviewing)
    if turn:
        release = "owner"
    work: Dict[str, Any] = {
        "work_id": work_id, "room": room, "name": name,
        "episode": {"task_id": str(episode.get("task_id") or work_id), "live": bool(current is not None)},
        "activity": activity, "transition": transition, "call": call,
        "because": reasons, "tails": tails, "live": live, "turn": turn, "release": release,
        **({"stop": current.get("stop", {}), "refusal": current.get("refusal", {})} if current else {}),
        **({"last_resume": speaker["last_resume"]} if speaker is not None and speaker.get("last_resume") else {}),
        "members": {"ids": [member["task_id"] for member in members], "states": {
            member["task_id"]: _member_state(member, runs_by_task.get(member["task_id"], []),
                                             handoffs_by_task.get(member["task_id"], ()),
                                             awaiting if member is current else awaited_tails(member, paused_helpers))
            for member in members}},
        "confirmed": all(member["confirmed"] for member in members) and not gaps,
    }
    # The work's own mark follows its episode (the Paused mark lights when the tasks are parked; what they let
    # finish, or a run nobody can confirm, is the line beside it); an ended episode's mark follows what still runs.
    # The room's mark moves while anything in it runs (roll_up_room).
    work["mark"] = mark_of(activity, work["confirmed"], live=episode_live if current is not None else live,
                           unknown=current is None and bool(unknown_runs) and not live)
    if outcome:
        work["outcome"] = outcome
    if isinstance(focus, dict) and str(focus.get("text") or "").strip():
        work["focus"] = {"text": str(focus["text"]), "at": focus.get("at") or focus.get("authored_at")}
    if gaps:
        work["gaps"] = gaps
    return work


def place_questions(works: List[Dict[str, Any]], questions: Iterable[Mapping[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """Put every current question that waits for the owner (``main_decisions.question_waits``, the rule Main's
    pill counts by) where its room shows it. A Project's question belongs to
    the Project's room and Main's own to Main; a question whose task is a member of a work of that room joins the
    work's ``turn`` (its row and card lead to it) as an ``open_question``, unless the member's own wait already put
    it there as the ``question`` its task waits for. An open question is the owner's turn and never the work's word:
    the work keeps its activity, its reason and its ``release`` (one that goes on with an assumption goes on by
    itself). Returns the questions no work of their room holds (their task ended, or works elsewhere), by room, for
    ``roll_up_room``."""
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
    from ouroboros.gateway.main_decisions import question_waits

    holders: Dict[tuple, Dict[str, Any]] = {}
    for work in works:
        for task_id in (work.get("members") or {}).get("ids") or ():
            holders.setdefault((str(work.get("room") or 0), str(task_id)), work)
    waiting = [row for row in questions or () if str(row.get("task_id") or "") and question_waits(row)]
    # A member's own wait can name its question without the quiz: with exactly one open question of that task, the
    # wait is that question and takes its address; with several, each stands beside it with its own.
    unanswered: Dict[tuple, List[str]] = {}
    for row in waiting:
        if row.get("quiz_state") == "open" and row.get("quiz_id"):
            key = (_question_room(row, WEB_UI_CHAT_ID), str(row["task_id"]))
            unanswered.setdefault(key, []).append(str(row["quiz_id"]))
    loose: Dict[str, List[Dict[str, Any]]] = {}
    for row in waiting:
        task_id, quiz_id = str(row.get("task_id") or ""), str(row.get("quiz_id") or "")
        room = _question_room(row, WEB_UI_CHAT_ID)
        item = {"kind": "open_question", "task_id": task_id, **({"quiz_id": quiz_id} if quiz_id else {})}
        if row.get("quiz_state") not in {"open", "expired_terminal"}:
            item["code"] = "delivery_unknown"  # answered: only its unknown delivery waits (``question_waits``)
        work = holders.get((room, task_id))
        held = loose.setdefault(room, []) if work is None else work["turn"]
        if unanswered.get((room, task_id)) == [quiz_id]:
            for entry in held:
                if entry.get("kind") == "question" and entry.get("task_id") == task_id and not entry.get("quiz_id"):
                    entry["quiz_id"] = quiz_id
        # The same question is said once; an item that names no quiz never stands for an exact one.
        if not any(entry.get("kind") in {"question", "open_question"} and entry.get("task_id") == task_id
                   and entry.get("quiz_id") == (quiz_id or None) for entry in held):
            held.append(item)
    return {room: items for room, items in loose.items() if items}


def settle_actions(member: Dict[str, Any], room: str, verdicts: Mapping[str, Mapping[str, Any]],
                   moved: Dict[str, List[Dict[str, Any]]], unconfirmed: List[str]) -> None:
    """Place one member's owner actions (its ``turn`` items of kind ``action``) by the measurement that decided them
    (``main_decisions_snapshot``'s ``verdicts``: the one address and availability its ``main_attention`` carries).

    ``room`` is the work's room as ``rooms`` keys it. An action the measurement offers at that room stays in the
    member's turn; one it offers at another (the strict rule found the nearest binding the census's provisional
    address skipped) leaves it for that room (``moved``); one it could not prove is no offer anywhere
    (``unconfirmed`` names its task), and one it never considered or left to another room's own work keeps the census's
    word. Only ``action`` items are placed: a question's address is its own (``place_questions``)."""
    from ouroboros.gateway.main_decisions import ELSEWHERE, OFFERED

    kept = []
    for item in member["turn"]:
        verdict = verdicts.get(str(item.get("task_id") or "")) if item.get("kind") == "action" else None
        state = (verdict or {}).get("state")
        if state in (None, ELSEWHERE):
            kept.append(item)
        elif state != OFFERED or not (item["wait_id"] in verdict["waits"] if item.get("wait_id") else verdict["resume"]):
            unconfirmed.append(str(item["task_id"]))
        elif str(verdict["room"]) == room:
            kept.append(item)
        else:
            moved.setdefault(str(verdict["room"]), []).append(item)
    member["turn"] = kept


def place_actions(loose: Dict[str, List[Dict[str, Any]]], moved: Mapping[str, List[Dict[str, Any]]]
                  ) -> Dict[str, List[Dict[str, Any]]]:
    """Add the owner actions a measurement placed in a room that is not their work's to that room's own turn items,
    beside its questions no work holds (``place_questions``): the room is the owner's turn there, and no work of it
    carries what waits. One action is said once."""
    for room, items in moved.items():
        held = loose.setdefault(room, [])
        for item in items:
            if not any(entry.get("kind") == "action" and entry.get("task_id") == item.get("task_id")
                       and entry.get("wait_id") == item.get("wait_id") for entry in held):
                held.append(item)
    return loose


def _question_room(row: Mapping[str, Any], main_chat: Any) -> str:
    """The room a current question belongs to: its Project's, else Main's."""
    return str(row.get("project_chat_id") if row.get("project_id") else main_chat)


def roll_up_room(works: List[Mapping[str, Any]], *, complete: bool = True,
                 questions: Iterable[Mapping[str, Any]] = ()) -> Dict[str, Any]:
    """One room from its works: the most active work speaks; whose turn it is never replaces it. The mark moves
    while anything in the room actually runs, a paused work's finishing review included: in a room, motion wins and
    each work's row says the rest. ``questions`` are the room's own that no work of it holds (``place_questions``):
    they are the owner's turn there too, also in a room at rest."""
    questions = [dict(item) for item in questions]
    if not works:
        activity = "idle" if complete else "unknown"
        return {"activity": activity, "transition": "none", "call": "", "turn": questions, "amber": bool(questions),
                "mark": "none" if complete else "ring", "confirmed": complete, "works": []}
    known = [work["activity"] for work in works if work["activity"] != "unknown"]
    activity = min(known, key=_rank) if known else "unknown"
    working = [work for work in works if work["activity"] == "working"]
    transition = "none"
    if working and all(work["transition"] == "finalizing" for work in working):
        transition = "finalizing"
    elif working and all(work["transition"] in {"pausing", "finalizing"} for work in working) \
            and any(work["transition"] == "pausing" for work in working):
        transition = "pausing"
    calls = {work["call"] for work in working if work.get("call")}
    turn = [{"work_id": work["work_id"], **item} for work in works for item in work["turn"]] + questions
    confirmed = complete and all(work["confirmed"] for work in works)
    live = any(work.get("live") for work in works)
    unknown = any(tail.get("state") == "unknown" for work in works for tail in work.get("tails") or ())
    expires = activity == "paused" and all((work.get("because") or [{}])[0].get("code") == "deadline_expired"
                                            for work in works if work.get("activity") == "paused")
    return {"activity": activity, "transition": transition, "call": calls.pop() if len(calls) == 1 else "",
            "turn": turn, "amber": bool(turn), "mark": mark_of(activity, confirmed, live=live, unknown=unknown),
            **({"deadline_expired": True} if confirmed and expires else {}),
            "confirmed": confirmed, "works": [work["work_id"] for work in works]}


def _same_question(one: Mapping[str, Any], other: Mapping[str, Any]) -> bool:
    """The same task's question, by its quiz id when both name one."""
    quizzes = (one.get("quiz_id"), other.get("quiz_id"))
    return one.get("task_id") == other.get("task_id") and (None in quizzes or quizzes[0] == quizzes[1])


def roll_up_summary(rooms: Mapping[Any, Mapping[str, Any]], works: List[Mapping[str, Any]],
                    *, complete: bool = True) -> Dict[str, Any]:
    """The tray's one line: counts by activity, how many wait for the owner, and confirmation."""
    counts = {activity: 0 for activity in ACTIVITY_ORDER}
    for work in works:
        counts[work["activity"] if work["activity"] in counts else "unknown"] += 1
    # What waits for the owner: each work with a turn once, and each question no work holds (``place_questions``)
    # unless a counted work already carries it (a private Presence question is asked in Main while its work stands
    # in its Project): one question is counted once, though both rooms show it.
    carried = [item for work in works for item in work["turn"] if item.get("kind") in {"question", "open_question"}]
    standalone = [item for room in rooms.values() for item in room.get("turn") or () if not item.get("work_id")]
    loose = sum(1 for item in standalone if item.get("kind") != "action"
                and not any(_same_question(item, held) for held in carried))
    # An owner action a measurement placed in another room than its work's stands there with no work of that room; its
    # work is counted once whichever rooms hold its actions (the work's own turn, or that helper's action elsewhere).
    owner_of = {str(task): work["work_id"] for work in works for task in (work.get("members") or {}).get("ids") or ()}
    acting = {owner_of.get(str(item.get("task_id")), f"task:{item.get('task_id')}")
              for item in standalone if item.get("kind") == "action"} - {work["work_id"] for work in works if work["turn"]}
    return {"counts": counts, "turn": sum(bool(work["turn"]) for work in works) + len(acting) + loose,
            "confirmed": complete and all(room.get("confirmed", True) for room in rooms.values())}


# A text surface's one word for a work: the cards' chip words (web/modules/work_status.js ``activityWord``, without
# its call sub-words), so Telegram says Paused, Waiting or Queued as the window does and keeps no table. The chip's
# catalogue key rides beside it: a translation reads the same ``code:task.chip.*`` entry the window does.
ACTIVITY_WORDS = {"working": "Working", "finalizing": "Finalizing…", "pausing": "Pausing…", "queued": "Queued",
                  "waiting": "Waiting", "question": "Waiting for your answer", "paused": "Paused",
                  "unknown": "Activity unconfirmed"}
ACTIVITY_CHIP_KEYS = {"working": "task.chip.working", "finalizing": "task.chip.finalizing",
                      "pausing": "task.chip.pausing", "queued": "task.chip.queued", "waiting": "task.chip.waiting",
                      "question": "task.chip.waiting_for_answer", "paused": "task.chip.paused",
                      "unknown": "task.chip.activity_unconfirmed"}


# Sentences several of which share one catalogue code in the window (a Project hold's labels,
# ``project_admission.project_hold_fact``; a peer without a name): told apart by their exact text.
_SHARED_CODE_TEXTS = {"project_admission": ("Waiting for Project verification", "Waiting for task scope verification",
                                            *HOLD_LABELS.values(), ENDING_LABEL, PROJECT_FOLDER_WAIT_LABEL),
                      "peer_answer": (PEER_ANSWER,)}


def _clause_parts(wake: Mapping[str, Any]) -> Any:
    """One wake clause (``model_sleep.SLEEP_CLAUSES``) as ``_reason_parts`` says it; the chosen time is a value, not words."""
    kind, phrase = wake["kind"], SLEEP_CLAUSES[wake["kind"]]
    if kind == "time":
        return wake["at"]
    if isinstance(phrase, tuple):
        phrase = phrase[0] if wake["count"] == 1 else phrase[1]
    params = {"name": isolated(wake.get("name"))} if "{name}" in phrase else {"count": wake.get("count")}
    return ({"text": phrase, "params": params} if "{" in phrase
            else {"text": phrase, "code": "work.sleep." + {"tasks": "task", "runs": "run"}.get(kind, kind)})


def _reason_parts(first: Mapping[str, Any]) -> Dict[str, Any]:
    """How a reason is said in another language: ``text`` (the English to translate), its catalogue ``code`` in the
    window, and the ``params`` put back locally, each a value or another such part. ``shared``: other sentences have
    that code too, so it is never written for this one. ``{}``: these parts do not rebuild the server's exact sentence."""
    code, text, count = str(first.get("code") or ""), str(first.get("text") or ""), first.get("count")
    phrase = REASON_TEXT.get(code)
    if code == "sleeping" and first.get("wake"):
        try:
            wake = first["wake"]
            if text == sleep_text(wake, isolated):
                what, *rest = map(_clause_parts, wake)
                for clause in rest:
                    what = {"text": "{a} or {b}", "params": {"a": what, "b": clause}}
                return {"text": "Sleeping until {what}", "params": {"what": what}}
        except (KeyError, TypeError):  # a clause of another version: the sentence stays whole
            pass
        return {}
    if code == "queued" and isinstance(first.get("behind"), Mapping):
        name = isolated(first["behind"].get("name"))
        return {"text": QUEUED_BEHIND, "params": {"name": name}} if text == QUEUED_BEHIND.format(name=name) else {}
    if text in _SHARED_CODE_TEXTS.get(code, ()):
        return {"text": text, "code": f"work.because.{code}", "shared": True}
    head, tail = PEER_ANSWER_FROM.split("{name}")
    if code == "peer_answer" and text.startswith(head) and text.endswith(tail) and text[len(head):-len(tail)]:
        return {"text": PEER_ANSWER_FROM, "params": {"name": text[len(head):-len(tail)]}}
    if isinstance(phrase, tuple) and type(count) is int and count != 1:
        return {"text": phrase[1], "params": {"count": count}} if text == phrase[1].format(count=count) else {}
    if text and text == (phrase[0] if isinstance(phrase, tuple) else phrase):
        return {"text": text, "code": f"work.because.{code}"}
    if code == "deadline_expired" and text == "Deadline expired":
        return {"text": text, "code": "task.status.deadline_expired"}
    return {"text": text} if code == "technical_pause" and text in AUTHORITY_WAIT_TEXTS else {}  # the window's text key


def said_works(state: Any) -> Optional[List[Dict[str, Any]]]:
    """The works of an ``/api/state`` body as a text surface lists them, in the server's order: ``name``, ``state``
    (an ACTIVITY_WORDS key), ``word``, its catalogue ``chip_key``, ``reason`` (its first reason's sentence, ``""`` when
    none), that sentence's own catalogue ``reason_code`` and its ``reason_parts`` (``_reason_parts``). ``None`` when the
    body is missing or its projection incomplete: said as unknown, never as an empty queue."""
    works = state.get("works") if isinstance(state, Mapping) else None
    if not isinstance(works, list) or state.get("works_complete") is not True:
        return None
    said = []
    for work in works:
        if not isinstance(work, Mapping):
            continue
        key = str(work.get("activity") or "")
        if key == "working" and work.get("transition") in ("finalizing", "pausing"):
            key = str(work["transition"])
        elif key == "waiting" and any(isinstance(item, Mapping) and item.get("kind") == "question"
                                      for item in work.get("turn") or ()):
            key = "question"
        key = key if key in ACTIVITY_WORDS else "unknown"
        reasons = [row for row in work.get("because") or () if isinstance(row, Mapping) and row.get("text")]
        first = reasons[0] if reasons else {}
        # Never the word again (the card's ``workLine``): an answer wait's own reason, compared by its code.
        if (key == "question" and first.get("code") == "owner_answer") or first.get("text") == ACTIVITY_WORDS[key]:
            first = {}
        parts = _reason_parts(first)
        if not parts and first.get("code") in ("paused_by_owner", "paused_by_mind", "paused_unattributed", "technical_pause"):
            first = reason(first["code"])  # a reworded Pause may hold someone's words: its own short sentence only
            parts = _reason_parts(first)
        own = not parts.get("shared") and parts.get("code") == f"work.because.{first.get('code')}"
        said.append({"name": str(work.get("name") or ""), "state": key, "word": ACTIVITY_WORDS[key],
                     "chip_key": ACTIVITY_CHIP_KEYS[key], "reason": str(first.get("text") or ""),
                     "reason_code": first["code"] if own else "",
                     "reason_parts": parts, "place_turn": work.get("place_turn") is True})
    return said
