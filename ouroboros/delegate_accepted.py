"""The accepted work behind one recorded delegated start, read without creating any (#3138).

A start whose POST answer was lost may have been accepted. Claudexor answers that question through
two declared, noncreating reads that take the start's own recorded body and wire key (the invocation
id): ``POST /v2/runs/lookup`` for a run start and ``POST /v2/threads/:id/turns/lookup`` for a thread
turn, whose body is the projection the append sent (``review_thread_continuity.thread_turn_request``).
``locate`` negotiates that route from the serving engine's catalog, sends exactly that request to the
engine the invocation recorded and validates the engine's union:

- ``found``: the accepted command (job id; run id or null; command state, terminal ones included; the
  failure facts the job recorded as ``handle.problem``, kept whole);
- ``turn_only``: an accepted thread turn with no retained command (run id or null; its enqueue error);
- ``not_found``: this store's current partition holds no matching binding.

A start on a remote engine is never read by its recorded body (that engine accepted the copy staged on its host): its
own store answers by the start's task group and run folder instead (``remote_stops.locate_started``), in this union.

Everything else is a typed gap: an engine that does not declare the route (``unsupported``, an old
route's bare 404 and a build without durable turn reads, 501, too), a transport fault, a 503 or an
answer missing its store identity (``unavailable``), a
typed 4xx such as a request/key conflict, a missing project or thread, or a continuation predecessor no
longer retained, 410 (``refused``), and a binding in a store other than the recorded admitting one
(``store_mismatch``). No outcome of a read proves that the original POST created nothing, and none authorizes a
POST: a miss leaves the start pending and its outcome unknown; a refusal or a foreign store forbids any
replay, other misses leave it to ``delegate_pending.replay_store_unproven``. A positive binding names
the store that accepted the work, its own receipt (``storeId``); a handshake never does.

``bind_started`` is where the STARTED writers of one invocation converge (the start's own receipt, a
review seat's, every read here: explicit retry, sweep, a seat's rejoin, a start or replay whose POST the
engine answered with an error, ``accepted_after_refusal``): under the actor decision lock a
later writer adopts the run its invocation already holds, whichever engine name (job or run id) the
first writer knew it by, so one accepted command keeps one custody and cost row. ``recover`` reads and
binds; observation, settlement and any stop stay with their existing owners. What a read, custody or a remote
refusal's own answer already established of an accepted command's end is worded once, for every answer that names it
(``known_end``: that answer's own words first, an equal end recorded here not again). An engine answer names a command
(a POST's receipt, an accepted-start read: admitted; an error: admitted only where it confirms that, else reported);
custody holds a binding (``binding``), the one address every operation takes. Where that binding is not shown to be
that command, or this start's own, every answer tells both apart, each by its own id, store and known end, never one's
for the other's (``held_apart``, ``apart_note``): the start's first answer as the binding's own decision read it, never
from a later read, and one given after it (a crash successor's, a continuing nanny's, a retry's) by that same rule from
what is saved alone (``saved_facts``: never a request body, never the engine). A command no binding answers for keeps
its answer's words and no local address.
Once a caller has proved that nobody is left to send a start, the engine may be asked for more than a read:
``decide_unclaimed`` has it refuse one it does not know, creating nothing. Only that, an engine's refusal to read a
request larger than any release reads, or the start's own record that no sender entered it closes a start here.
Nothing here lifts a Pause, sends a model request, applies a patch or repeats a review.
"""
from __future__ import annotations

import copy
import json
import logging
from typing import Any, Callable, Dict, NamedTuple, Optional, Tuple

log = logging.getLogger(__name__)

RUN_LOOKUP = ("POST", "/v2/runs/lookup")
TURN_LOOKUP = ("POST", "/v2/threads/:id/turns/lookup")
_HANDLE_FACTS = ("jobId", "runId", "state", "runDir", "taskId", "threadId", "turnId", "problem", "deadline")
# The engine's ``ControlRunState``: a found job's ``state`` is one of these or the answer is malformed.
RUN_STATES = frozenset({"queued", "running", "succeeded", "failed", "cancelled", "interrupted"})
# ``recover`` reasons that keep a start pending with no replay at all: work the engine accepted that
# custody cannot bind now (a runless turn, an unavailable decision), an answer from a store this start is
# not for, or a typed refusal to read it (the same body's create would be refused alike, a definite failure
# retiring a start that may have been accepted). Any other miss keeps the send rule (``replay_store_unproven``).
NO_REPLAY = frozenset({"accepted_turn_without_run", "accepted_start_unbound", "accepted_start_store_mismatch",
                       "accepted_start_refused"})
TOO_LARGE = "request_too_large"  # the ``refusal_code`` of an HTTP 413: the engine's body reader refused it unread


class Lookup(NamedTuple):
    """One validated lookup answer. ``run_id`` is the engine name custody binds: a found command's run id,
    else its job id (the engine addresses a run by either); a retained turn's run id; else ""."""

    outcome: str
    store_id: str = ""
    run_id: str = ""
    state: str = ""
    facts: Optional[Dict[str, Any]] = None
    detail: str = ""

    @property
    def bindable(self) -> bool:
        return self.outcome in ("found", "turn_only") and bool(self.run_id)


class Bound(NamedTuple):
    custody: Any  # the run custody now holding the invocation; None when nothing could be bound
    durable: bool  # its STARTED row is durable
    adopted: bool  # an earlier writer had bound the invocation: this call bound no other run


def _field(container: Dict[str, Any], key: str, *, nullable: bool = False) -> Optional[str]:
    """A required field of the strict union: its nonempty string, "" for an explicit null where the schema
    allows one, ``None`` (malformed) when it is missing, null where none is allowed, or not a string."""
    if key not in container:
        return None
    value = container[key]
    if value is None:
        return "" if nullable else None
    return value if isinstance(value, str) and value else None


def locate(gateway: Any, record: Dict[str, Any]) -> Lookup:
    """Read the accepted work behind ``record`` (an invocation record with its resolved ``request``)."""
    from ouroboros.delegate_engine_claims import opted_in
    from ouroboros.execution_domain import is_peer_ref, recorded_ref
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    if opted_in(record):
        return Lookup("unavailable", detail="a claimed start needs its own engine receipt, not a partition lookup")
    body, key = record.get("request"), str(record.get("invocation_id") or "")
    if not isinstance(body, dict) or not body or not key:
        return Lookup("unavailable", detail="the recorded request or its invocation key is unavailable")
    if is_peer_ref(recorded_ref(record)) or is_peer_ref(getattr(gateway, "engine_ref", None)):
        return _locate_peer(gateway, key)
    thread_id = str(body.get("_thread_id") or "")
    if getattr(gateway, "stages_workspace", False) and not thread_id:
        # A remote engine accepted the copy staged on its host, never this body: its own store is read instead.
        from ouroboros.remote_stops import locate_started

        return locate_started(gateway, record)
    method, path = TURN_LOOKUP if thread_id else RUN_LOOKUP
    try:
        catalog = gateway.operations() if callable(getattr(gateway, "operations", None)) else []
    except ClaudexorUnavailable as exc:
        return Lookup("unavailable", detail=f"the engine catalog was not read: {exc.code}")
    if not any(isinstance(row, dict) and row.get("method") == method and row.get("path") == path
               for row in catalog or ()):
        return Lookup("unsupported", detail=f"the serving engine does not declare {method} {path}")
    try:
        if thread_id:
            from ouroboros.review_thread_continuity import thread_turn_request

            answer = gateway.lookup_thread_turn(thread_id, thread_turn_request(body), idempotency_key=key)
        else:
            answer = gateway.lookup_run(dict(body), idempotency_key=key)
    except ClaudexorUnavailable as exc:
        status = int(getattr(exc, "status_code", 0) or 0)
        outcome = ("unsupported" if status == 501 or (status == 404 and exc.code == "http_404") else
                   "refused" if 400 <= status < 500 else "unavailable")
        return Lookup(outcome, detail=f"{exc.code}: {exc}"[:500], facts={"refusal_code": TOO_LARGE} if status == 413 else None)
    return _validated(answer, record, thread_id, getattr(gateway, "engine_ref", None))


def _locate_peer(gateway: Any, letter_id: str) -> Lookup:
    """Non-creating read of a peer letter (``GET /api/letters/{id}``): the receiver answers it while its side is
    paused, while a Pause of my own place for the link leaves it ``unavailable`` here (only a Stop's read crosses it)."""
    from ouroboros.delegate_custody_usage import summary_of
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    try:
        detail = gateway.get_run(letter_id)
    except ClaudexorUnavailable as exc:
        status = int(getattr(exc, "status_code", 0) or 0)
        named_refusal = str(getattr(exc, "refusal_code", "") or "")
        if status == 404 and (named_refusal or exc.code) == "letter_not_found":
            return Lookup("not_found")
        if named_refusal and 400 <= status < 500:
            return Lookup("refused", detail=f"{exc.code}: {exc}"[:500], facts={"refusal_code": named_refusal})
        return Lookup("unavailable", detail=f"{exc.code}: {exc}"[:500])
    state = str(summary_of(detail).get("state") or "")
    if not isinstance(detail, dict) or str(detail.get("runId") or "") != letter_id or state not in RUN_STATES:
        return Lookup("unavailable", detail="malformed peer letter lookup answer")
    return Lookup("found", run_id=letter_id, state=state, facts={"letterId": letter_id, "state": state})


def _validated(answer: Any, record: Dict[str, Any], thread_id: str, engine: Any) -> Lookup:
    def malformed(what: str) -> Lookup:
        return Lookup("unavailable", detail=f"malformed lookup answer: {what}")

    if not isinstance(answer, dict) or answer.get("status") not in ("found", "turn_only", "not_found"):
        return malformed("no known status")
    store = answer.get("storeId")
    if not isinstance(store, str) or not store:
        return Lookup("unavailable", detail="the lookup answer names no store, so it speaks for none")
    admitted = str(record.get("daemon_store_id") or "")
    proven = str(engine.get("store") or "") if isinstance(engine, dict) else ""
    if (admitted and admitted != store) or (proven and proven != store):
        return Lookup("store_mismatch", store_id=store,
                      detail=f"store {store} answered, but this start belongs to store {admitted or proven}")
    if answer["status"] == "not_found":
        if any(answer.get(key) for key in ("handle", "runId", "jobId", "turnId")):
            return malformed("not_found beside the work it names")
        return Lookup("not_found", store_id=store)
    if answer["status"] == "turn_only":
        turn, thread, run = _field(answer, "turnId"), _field(answer, "threadId"), _field(answer, "runId", nullable=True)
        if not turn or not thread or run is None or thread != thread_id:  # a run start has no turn to answer
            return malformed("turn_only without the asked thread, its turn and a run id or explicit null")
        facts = {"threadId": thread, "turnId": turn, "runId": run or None,
                 "enqueueError": copy.deepcopy(answer.get("enqueueError"))}
        return Lookup("turn_only", store_id=store, run_id=run, facts=facts)
    handle = answer.get("handle")
    if not isinstance(handle, dict):
        return malformed("found without a handle")
    job, run, state = _field(handle, "jobId"), _field(handle, "runId", nullable=True), handle.get("state")
    if not job or run is None or not isinstance(state, str) or state not in RUN_STATES or (
            thread_id and handle.get("threadId") not in (None, thread_id)):
        return malformed("found without a job id, a run id or explicit null, and a known command state")
    facts = {key: copy.deepcopy(handle[key]) for key in _HANDLE_FACTS if key in handle}  # ``problem``: the job's own
    return Lookup("found", store_id=store, run_id=run or job, state=state, facts=facts)


def bind_started(drive_root: Any, entry: Any, *, shape: Optional[Dict[str, Any]] = None,
                 exclusive: bool = False, observed_state: str = "", accepted_only: bool = False,
                 held_out: Optional[Dict[str, Any]] = None, propagate_contention: bool = False) -> Bound:
    """Write ``entry``'s STARTED row unless its invocation already holds a run.

    Under the actor decision lock (no network inside it) the invocation's record decides: a run it
    already holds is adopted. A recovery (``exclusive``) then writes nothing, the earlier row being the
    start's own or an equal recovery; the start's own receipt instead records its facts on that run's
    row (an idempotent STARTED of the same run merges, first-wins), so it keeps one row whichever name
    it was answered with. No STARTED is published outside that lock, where it could rival a recovery
    holding it: when the lock or the record cannot be read, a recovery binds nothing, and the start's
    own receipt keeps its live run in this process only, as a STARTED whose publication failed
    (``started_uncustodied`` with its retry token); the invocation stays pending for a read to bind once,
    and that run's money waits for the bound row (``deferred_money``).
    ``accepted_only`` lets Stop republish its known physical handle only under the recorded decision.
    An opted-in collector gets typed contention, not a false negative about the accepted run.
    ``held_out``, when given, receives the binding this decision adopts as it read it (``binding``), which a caller
    compares with its own answer (``held_apart``) without reading again; it stays empty while none is adopted.
    """
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_custody_current import run as current_run
    from ouroboros.delegate_registration_policy import bind_registration_owner

    invocation_id, task_id = str(getattr(entry, "invocation_id", "") or ""), str(getattr(entry, "task_id", "") or "")
    if invocation_id and not task_id and entry.project_id:
        try:
            prior = custody.invocation_record(drive_root, invocation_id) or {}
            bind_registration_owner(drive_root, entry, prior)
        except Exception:
            log.warning("Cannot bind the registration of %s", invocation_id, exc_info=True)
            custody.record_started(drive_root, entry, shape=shape, publish=False)
            return Bound(entry, False, False)
    if not invocation_id or not task_id:
        return Bound(entry, bool(custody.record_started(drive_root, entry, shape=shape)), False)
    decided = False
    try:
        with custody.actor_decision_lock(drive_root, task_id):
            prior = custody.invocation_record(drive_root, invocation_id) or {}
            held = str(prior.get("run_id") or "") if prior.get("state") == "started" else ""
            existing = current_run(drive_root, held) if held else None
            decided = True
            if accepted_only and (not prior.get("resume_decisions") or (not held and prior.get("state") != "pending")):
                return Bound(None, False, False)
            if prior and (prior.get("task_id") != task_id
                          or (prior.get("root_task_id") or task_id) != (entry.root_task_id or task_id)
                          or existing and (existing.task_id != task_id or existing.invocation_id != invocation_id)):
                return Bound(None if exclusive else entry, False, False)
            if held_out is not None and held:  # every return below with a held run adopts it
                held_out.update(binding(held, existing, prior))
            if held and existing is None:
                entry = copy.copy(entry)
                entry.run_id = held
                return Bound(None if exclusive else entry, False, True)
            if prior.get("resume_decisions"):
                from ouroboros.delegate_resume import observe_bound_state

                if existing is not None:
                    if observe_bound_state(drive_root, existing, observed_state) is False:
                        return Bound(existing, False, True)
                else:
                    shape = {**(shape or {}), "resume_start_state": observed_state if observed_state in RUN_STATES else "unknown",
                             "root_task_id": prior.get("root_task_id") or task_id}
            if existing is not None and exclusive:
                return Bound(existing, True, True)
            if existing is not None:  # the caller's object stays as it was: a copy takes the held run's name
                entry = copy.copy(entry)
                entry.run_id = existing.run_id
                entry.daemon_store_id = existing.daemon_store_id or entry.daemon_store_id
                entry.project_owned = existing.project_owned and entry.project_owned
                entry.project_resolution = existing.project_resolution
            if not entry.project_resolution:
                decided = False  # an owner that cannot be bound publishes nothing; the invocation stays pending
                bind_registration_owner(drive_root, entry, prior)
                decided = True
            written = custody.record_started(drive_root, entry, shape=shape, propagate_contention=propagate_contention)
            return Bound(entry, bool(written), existing is not None)
    except Exception as exc:
        if decided:
            raise  # the decision was taken and its write failed loudly: never write it twice
        if propagate_contention:
            from ouroboros.store import StoreBusy

            if isinstance(exc, StoreBusy) and exc.reason == "contention":
                raise
            if isinstance(exc, custody.ActorDecisionLockUnavailable) and exc.reason == "contention":
                raise StoreBusy(str(exc), reason="contention") from exc
        log.warning("STARTED of %s not published: its invocation record or decision lock is unavailable",
                    invocation_id, exc_info=True)
    if exclusive:
        return Bound(None, False, False)
    custody.record_started(drive_root, entry, shape=shape, publish=False)  # this process's handle, no rival row
    return Bound(entry, False, False)


def deferred_money(drive_root: Any, entry: Any) -> Dict[str, str]:
    """Why ``entry``'s money waits for its invocation's STARTED row; ``{}`` when it is recorded now.

    An invocation's money is recorded once, on its one durable STARTED row. A run known only in this
    process (its STARTED unpublished: a failed emit, a lock ``bind_started`` could not take) records
    none under its own name while that binding is missing, pending or unreadable, since a read may still
    bind the accepted work under its other engine name, nor once it is bound under that other name: the
    bound row's settlement (body observer, sweep) records it. The handle and its terminal answer stay
    as they were. A durable row, a legacy run without invocation, or a binding of this very name records.
    """
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_custody_current import run as current_run

    invocation_id, run_id = str(getattr(entry, "invocation_id", "") or ""), str(getattr(entry, "run_id", "") or "")
    if not invocation_id or not run_id:
        return {}
    try:
        held_entry = current_run(drive_root, run_id)
        if held_entry is not None:
            if held_entry.task_id != entry.task_id or held_entry.invocation_id != invocation_id:
                return {"deferred": "custody_owner_mismatch"}
            if not getattr(held_entry, "_pending_stop_binding", False):
                return {}
        record = custody.invocation_record(drive_root, invocation_id) or {}
    except Exception:
        log.debug("Binding of %s unreadable: its money waits for its STARTED row", invocation_id, exc_info=True)
        record = {}
    held = str(record.get("run_id") or "") if record.get("state") == "started" else ""
    if held == run_id:
        return {} if record.get("task_id") == entry.task_id else {"deferred": "custody_owner_mismatch"}
    return ({"deferred": "invocation_held_elsewhere", "held_by": held} if held
            else {"deferred": "custody_publication_unconfirmed"})


def recover(drive_root: Any, gateway: Any, record: Dict[str, Any], *,
            facts: Optional[Dict[str, Any]] = None, located: Optional[Lookup] = None,
            propagate_contention: bool = False) -> Tuple[Any, Dict[str, Any]]:
    """Read the accepted work behind one pending invocation and bind it once; nothing is POSTed.

    ``record`` carries the resolved ``request`` and the ``invocation_id``. Returns ``(custody, receipt)``:
    the custody now holding the invocation's run (bound here, or adopted from an earlier writer) or
    ``None`` with the typed reason the start stays pending and unknown. A runless retained turn is named
    with its thread, turn and recorded enqueue error and stays unknown: custody has no state that would
    record it as a definite failure or as a run. ``facts`` ride a STARTED row this read writes. A binding another
    writer made first answers as its own; when it is not shown to be the command this read found, both are named
    apart (``held_apart``) and that read's store, detail, state and problem stay off its id.
    """
    from ouroboros.delegate_custody_reconcile import _mark_root_cost, recovered_custody

    located = locate(gateway, record) if located is None else located  # ``located``: a start claim's settlement
    receipt: Dict[str, Any] = {"invocation_id": str(record.get("invocation_id") or ""),
                               "task_id": str(record.get("task_id") or ""), "lookup": located.outcome,
                               **({"store_id": located.store_id} if located.store_id else {}),
                               **({"lookup_detail": located.detail} if located.detail else {})}
    if not located.bindable:
        reason = "accepted_turn_without_run" if located.outcome == "turn_only" else f"accepted_start_{located.outcome}"
        turn = ({"thread_id": located.facts["threadId"], "turn_id": located.facts["turnId"],
                 "enqueue_error": located.facts["enqueueError"]} if located.outcome == "turn_only" else {})
        refusal = ({"refusal_code": located.facts["refusal_code"]}
                   if located.outcome == "refused" and isinstance(located.facts, dict)
                   and located.facts.get("refusal_code") else {})
        return None, {**receipt, "action": "invocation_retained", "reason": reason, **turn, **refusal}
    entry, shape = recovered_custody(drive_root, gateway, record, located.run_id, located.store_id)
    # The validated command state rides the binding's own row (``delegate_invocation.bound_facts``), never a terminal.
    shape.update(facts or {}, accepted_start_lookup=located.outcome, **(
        {"accepted_start_state": located.state} if located.state else {}))
    seen: Dict[str, Any] = {}  # the binding another writer made first, as this decision read it
    bound = bind_started(drive_root, entry, shape=shape, exclusive=True, observed_state=located.state,
                         held_out=seen, propagate_contention=propagate_contention)
    held, staged = bound.custody, getattr(gateway, "stages_workspace", False)
    if held is not None and (bound.durable or bound.adopted) and staged:
        from ouroboros.remote_stops import grant_found  # its permission follows the found run: no second POST

        grant_found(gateway, receipt["invocation_id"], held.run_id)
    if held is None or not (bound.durable or bound.adopted):
        from ouroboros.delegate_unsent_start import keep_acceptance

        keep_acceptance(drive_root, gateway, entry, located.outcome)
        return None, {**receipt, "action": "invocation_retained", "reason": "accepted_start_unbound"}
    if not bound.adopted:
        _mark_root_cost(drive_root, held)
    # The same command under its other name keeps this read's facts; any other is named apart. A remote read's state,
    # and the name it is told by first, are the ones its start's refusal gave the job it found by that name
    # (``accepted_after_refusal``); the name its store lists it by stays beside it, never in its place.
    job = str(record.get("accepted_job") or "")
    apart = held_apart(seen, {"state": record.get("accepted_state"), "jobId": job or located.run_id,
                              **(located.facts or {}), **({"alias": located.run_id} if job else {}),
                              "storeId": located.store_id}, keyed=not staged)
    problem = (located.facts or {}).get("problem")  # a failure the accepted job recorded: its outcome, kept whole
    found = {} if apart or not bound.durable else {**({"state": located.state} if located.state else {}),
                                                   **({"problem": problem} if isinstance(problem, dict) else {})}
    action = "accepted_start_adopted" if bound.adopted else "accepted_start_bound"
    return held, {**{key: value for key, value in receipt.items() if not (apart and key in ("store_id", "lookup_detail"))},
                  "action": action, "run_id": held.run_id, **found, **apart,
                  **({} if bound.durable else {"reason": "start_state_not_recorded"})}


def _refuses_request(exc: Any) -> bool:
    """Whether an engine's refusal is of this very request, for what it says or names, and so would be given again. One of
    the caller or of the moment (401, 403, 408, 429 and any other), or one the engine calls retryable, is not."""
    return exc.status_code in (400, 404, 409, 410, 413, 422) and (
        (getattr(exc, "problem", None) or {}).get("retryable") is not True)


def decide_unclaimed(drive_root: Any, gateway: Any, record: Dict[str, Any], read: Dict[str, Any],
                     still: Optional[Callable[[], bool]] = None, **proof: Any) -> Tuple[Any, Dict[str, Any]]:
    """Have the engine decide an UNCLAIMED start its lookup (READ) left unknown, for a caller that proved nobody is left to
    send it (#5843): ``(custody, receipt)``, READ's own where nothing can be decided here.

    "Not found" is true only now: the request may still be on its way. So the claim that plain create never had is issued
    from its own body and key, which starts nothing, and settled at once. Refused, this store holds no work of the start
    and refuses that request too, should it still arrive while the refusal is kept (30 days unless configured). That closes
    the start, and nobody here sends it again; its cost stays unknown, for the store may have forgotten a run that ended.
    Accepted after all, the claim names the run. The controls, and STILL, the caller's own proof, are asked before the claim
    and again right before the decision, which cannot be taken back; PROOF, the facts of it, goes on the closing row. Only
    the store the start was recorded for can say so, and only of a thread's turn or a run in a scope of its own: a registered
    folder is looked up by its path, which another project may have taken since.

    A request over ``ENGINE_POST_BODY_BYTES`` that the engine refuses to read was never accepted: each release has had that
    one bound, for a create and a lookup alike. Neither rule holds for a remote engine, which was sent a staged copy, not
    this body."""
    from ouroboros import delegate_engine_claims as claims
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.review_session_preparation import ENGINE_POST_BODY_BYTES, _post_body
    from ouroboros.review_thread_continuity import thread_turn_request

    if getattr(gateway, "stages_workspace", False):
        return None, read
    wire, thread, store = claims.wire, str(record["request"].get("_thread_id") or ""), claims._recorded_store(record)
    body = thread_turn_request(record["request"]) if thread else dict(record["request"])
    if read.get("refusal_code") == TOO_LARGE and len(_post_body(body)) > ENGINE_POST_BODY_BYTES:
        return None, close_unclaimed(drive_root, gateway, record, "engine_" + TOO_LARGE, status_code=413,
                                     basis="no engine release reads a request this large")
    scope = body.get("scope") or {}
    if (read["reason"] != "accepted_start_not_found" or not store or read.get("store_id") != store
            or not (thread or scope.get("kind") != "project" or scope.get("ephemeral") is True) or not wire.served(gateway)):
        return None, read
    key, held = str(record["invocation_id"]), (None, {**read, "reason": "engine_claim_control_held"})

    def permitted() -> bool:
        return claims._may_seal(drive_root, record, None) and (still is None or still())

    if not permitted():
        return held
    try:
        issued = wire.issue(gateway, wire.TURN if thread else wire.RUN, thread or None, body, key)
    except ClaudexorUnavailable as exc:
        return None, {**read, "lookup_detail": f"{exc.code}: {exc}"[:500],
                      "reason": "engine_claim_issue_refused" if _refuses_request(exc) else "engine_claim_unsettled"}
    claim = {name: issued[name] for name in claims._TUPLE}
    if not permitted():
        return held
    decision = claims._decided(gateway, claim, key) if claim["store_id"] == store else None
    receipt = {**claim, **(decision or {})}
    if receipt.get("status") in claims._CLOSED:
        return None, close_unclaimed(drive_root, gateway, record, f"engine_claim_{receipt['status']}", receipt,
                                     basis="a claim issued for this start after the engine did not know it", **proof)
    if receipt.get("status") in claims._NO_HANDLE:
        return None, {**read, "reason": "accepted_start_unbound", "claim_resolution": claims.resolution(receipt)}
    if receipt.get("status") != "accepted":
        return None, {**read, "reason": "engine_claim_unsettled"}
    if (looked := claims._looked(gateway, claim, decision)).bindable:
        return recover(drive_root, gateway, record, located=looked)
    # The store took the start, and such a handle binds nothing: the caller is told of that acceptance alone.
    return None, {**read, "reason": "engine_claim_malformed_handle", "lookup_detail": looked.detail,
                  "claim_resolution": {"status": "accepted", "decided_at": receipt["decided_at"], "cost_kind": "unknown"}}


def close_unclaimed(drive_root: Any, gateway: Any, record: Dict[str, Any], reason: str, receipt: Optional[Dict[str, Any]] = None,
                    *, unsent: bool = False, wait: bool = True, **proof: Any) -> Dict[str, Any]:
    """Write the end of a start that has no claim, only while it is pending and no run names it (``delegate_engine_claims.
    admits`` asks both again for a RECEIPT) and, with UNSENT, only while no sender entered it; one still unsent is never
    closed on an engine's decision, which would say less than its own record does. Any other may have been sent, even more
    than once (``start_sent``): what the engine says of its key and body holds for every send."""
    from ouroboros import delegate_custody as custody
    from ouroboros import delegate_engine_claims as claims
    from ouroboros.delegate_invocation import snapshot, start_is_unsent

    key, task = str(record["invocation_id"]), str(record["task_id"])
    try:
        with custody.actor_decision_lock(drive_root, task, wait=wait):
            held, bound = snapshot(drive_root, [key])[key]
            written = (not bound and (held or {}).get("state") == "pending" and start_is_unsent(held) is unsent
                       and custody.emit(drive_root, custody.START_FAILED, {
                           **claims.closing_facts(gateway, key, reason, held["request"]), **({} if unsent else {"start_sent": True}),
                           **({claims.RECEIPT: receipt} if receipt else {}), **proof}))
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        log.warning("The closure of start %s was not recorded", key, exc_info=True)
        written = False
    return {"invocation_id": key, "task_id": task, **({"action": "invocation_closed", "reason": reason} if written else
                                                      {"action": "invocation_retained", "reason": "engine_claim_close_not_recorded"}),
            **({"claim_resolution": claims.resolution(receipt)} if receipt else {})}


def accepted_after_refusal(drive_root: Any, gateway: Any, invocation_id: str,
                           error: BaseException, *, bound: bool = False,
                           source_observation: Optional[Dict[str, Any]] = None) -> Tuple[Any, Dict[str, Any]]:
    """Read the work behind a start whose POST the engine answered with an error and no run; bind it once.

    An HTTP answer to an entered POST generally proves no non-admission (the gateway types a non-JSON body
    ``http_<status>``; an accepted command can end before execution and answer its start 400). ``START_UNSENT``
    belongs strictly to a fresh start whose request is proven unsent. Here the still-pending invocation is read
    first (``recover``): a found command is bound for its existing observation, capture and settlement. Every
    other answer (not found, unsupported, refused, another store, a record no longer pending) binds nothing,
    sends nothing and removes nothing; only a verified allowlisted producer's direct ``POST /v2/runs`` 409
    ``continuation_superseded`` on a fresh ordinary continuation may then settle durably as a sent
    pre-admission refusal (``delegate_continuation.settle_pre_admission_continuation_rejection``, ``start_sent=True``,
    never ``START_UNSENT`` and never retiring snapshots or owned registrations) once this read returns same-store
    ``not_found``. A transport fault, no answer at all, is left to the start's existing readers.
    Returns ``(custody or None, receipt)``; the receipt and a new STARTED keep the create error as ``start_refusal``.
    A validated already-consumed claim carries no create error or new body measurement. The run's terminal stays
    its own outcome. ``source_observation`` enriches only a newly bound STARTED, not the replay request.
    ``bound``: the start answering its own caller (``tools/delegate_integration.accepted_refused_start``) also
    reports a binding another reader made before this error arrived (a sweep's) on the store the attempt recorded:
    the custody ``attempt_binding`` reads for it and what that reader's validated lookup recorded with it
    (``accepted_start_state``), nothing sent or read from the engine; other callers leave that binding to its own
    readers. With ``bound``, a POST whose reply was lost (no answer: ``_bound_before_lost_reply``) is answered from
    such a binding alone, never by a read. A binding of this invocation that custody holds in a store nothing ties to
    this attempt rides the receipt as ``bound_elsewhere``, a separate fact: the start stays pending and unknown. A
    remote refusal's own job rides beside whichever binding is not shown to be it (``held_apart``), as accepted only
    where that answer confirms it as ``remote_deadline.start_refusal`` takes it (a ``run_deadline_expired`` naming a
    job of this very store), else as the error reports it (``start_reported``); otherwise, beside the binding shown to
    be it or none at all, alone (``start_admitted``: its id, store and state as the answer named them, never the error's
    other words), once that answer confirms it in a terminal state, whatever the read then bound, missed or failed on,
    so the first answer says it (``known_end``, ``apart_note``)."""
    refusal = {"code": str(getattr(error, "code", "") or type(error).__name__),
               "status": int(getattr(error, "status_code", 0) or 0)}
    claimed = bool(getattr(error, "engine_claim", ""))
    exact = getattr(error, "claim_lookup", None)
    create_skipped = claimed and exact is not None and getattr(error, "claim_create_skipped", False)
    refusal_facts = {} if create_skipped else {"start_refusal": refusal}
    receipt: Dict[str, Any] = {"invocation_id": str(invocation_id or ""), "lookup": "not_read", **refusal_facts}
    if claimed and bound and exact is None:
        held, seen = _bound_before_lost_reply(drive_root, invocation_id, receipt)
        if refusal["status"]:
            seen.pop("start_reply", None)
            seen["start_refusal"] = refusal
        return held, seen  # absent STARTED is no authority for the legacy lookup path
    if not invocation_id or (not refusal["status"] and exact is None):
        return _bound_before_lost_reply(drive_root, invocation_id, receipt) if invocation_id and bound else (
            None, receipt)
    from ouroboros import delegate_custody as custody

    named: Dict[str, Any] = {}
    answer: Dict[str, Any] = {}  # the command a remote refusal names; a keyed engine's is found by its key
    ended: Dict[str, Any] = {}  # that command as its answer named it, where the answer proves its end
    if getattr(gateway, "stages_workspace", False):  # a remote start: the job its own answer named is the one confirmed
        from ouroboros.remote_deadline import accepted_job

        store = str(getattr(gateway, "store_identity", "") or "")
        job, state, relation = accepted_job(error, store)
        if relation == "foreign":  # another store's job: nothing of it is read or bound here
            return None, {**receipt, "lookup": "store_mismatch", "reason": "accepted_start_store_mismatch"}
        confirmed = refusal["code"] == "run_deadline_expired" and relation == "ours"
        answer = {"jobId": job, "state": state, "storeId": store if relation == "ours" else "",
                  "reported": not confirmed}
        named = {"accepted_job": job, "accepted_state": state} if job else {}
        ended = named_command(answer) if confirmed and state in custody.TERMINAL_STATES else {}
    try:
        record = custody.invocation_record(drive_root, invocation_id) or {}
        if record.get("state") != "pending":  # a STARTED another reader bound, or no record: its own readers decide
            from ouroboros.delegate_invocation import bound_facts

            held, apart = attempt_binding(drive_root, invocation_id, record, answer) if bound else (None, {})
            read = {**receipt, "reason": f"invocation_{record.get('state') or 'unrecorded'}", **apart, **(
                {"action": "accepted_start_adopted", "run_id": held.run_id, "store_id": held.daemon_store_id,
                 **bound_facts(record)} if held else {})}
        else:
            if source_observation and claimed and exact is not None and not create_skipped:
                record = {**record, "work_order_source_request": {
                    **(record.get("work_order_source_request") or {}), **source_observation}}
            held, read = recover(drive_root, gateway, {**record, "invocation_id": invocation_id, **named},
                                 facts=refusal_facts, **({"located": exact} if claimed else {}))
    except Exception:  # a read that failed outright binds nothing; the start stays as unknown as before it
        log.warning("Accepted-start read behind the refused start of %s failed", invocation_id, exc_info=True)
        held, read = None, {**receipt, "lookup": "failed"}
    # What the answer proved of its own command rides every receipt, whatever the read bound, adopted, missed or failed
    # on, unless a binding told apart already names that command (``held_apart``): beside a binding not told apart it is
    # that binding's command (``locate_started``), and beside none it has no local address (``apart_note``).
    return held, {**read, **refusal_facts, **({} if "start_admitted" in read else ended)}


def _bound_before_lost_reply(drive_root: Any, invocation_id: str, receipt: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
    """A start whose POST got no answer at all (its reply lost, no HTTP status): nothing proves what the engine
    did, so no read is made. Only custody may already prove it (``attempt_binding``), and that binding answers, with
    what is recorded of its end. Without such a binding, ``(None, receipt)``: the start stays pending and its outcome
    unknown, the receipt naming a binding custody holds elsewhere (``bound_elsewhere``) as a separate fact."""
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_invocation import bound_facts

    try:
        record = custody.invocation_record(drive_root, invocation_id) or {}
    except Exception:  # unreadable custody proves no binding: the outcome stays unknown
        log.debug("The invocation record of %s is unreadable after its lost reply", invocation_id, exc_info=True)
        return None, receipt
    held, elsewhere = attempt_binding(drive_root, invocation_id, record)
    if held is None:
        return None, {**receipt, **elsewhere}
    return held, {"invocation_id": invocation_id, "lookup": "not_read", "start_reply": "lost",
                  "store_id": held.daemon_store_id, "reason": "invocation_started",
                  "action": "accepted_start_adopted", "run_id": held.run_id, **bound_facts(record)}


def attempt_binding(drive_root: Any, invocation_id: str, record: Dict[str, Any],
                    answer: Any = None) -> Tuple[Any, Dict[str, Any]]:
    """The binding custody proves for this start's own attempt, which alone may answer it without a read: a reader
    bound this same invocation of the same task (``bound_custody``) on the store the attempt recorded when it was
    sent (``_of_attempt``), as ``(custody, {})``. The start's own answer, an HTTP error or none, makes no
    binding on another store, or one with no recorded store to compare, this attempt's: such a binding is
    ``(None, {"bound_elsewhere": its handle, store and recorded end})``, a separate known fact that answers
    nothing of this attempt, whose outcome, money and authority it leaves as they were; ``(None, {})`` without one.
    Either carries both apart when the binding is not shown to be the command a remote refusal named (``answer``)."""
    held = bound_custody(drive_root, invocation_id, record)
    if held is None:
        return None, {}
    own, apart = _of_attempt(binding(held.run_id, held, record), record, answer or {})
    from ouroboros.delegate_engine_claims import opted_in
    from ouroboros.execution_domain import recorded_ref

    if own and opted_in(record) and recorded_ref(held) != recorded_ref(record):
        return None, {**named_command(answer), "bound_elsewhere": binding(held.run_id, held, record)}
    return (held if own else None), apart


def _of_attempt(found: Dict[str, Any], request: Dict[str, Any], answer: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    """Whether the binding ``found`` is in the store this start's own attempt recorded when it was sent (``request``'s
    ``handshake_store_id``), and what its answers tell apart from it: the command a remote refusal named that it is not
    shown to be (``held_apart``), or, in no such store, that binding itself beside whatever that refusal named. The
    start's own answer (``attempt_binding``, where only ``True`` adopts) and every later one (``saved_facts``) take this
    one rule, so no later words own a binding the start's own answer would not."""
    store = str(request.get("handshake_store_id") or "")
    if store and found.get("store_id") == store:
        return True, held_apart(found, answer, keyed=False)
    return False, {**named_command(answer), "bound_elsewhere": found}


def bound_custody(drive_root: Any, invocation_id: str, record: Dict[str, Any]) -> Any:
    """The run custody holds for an invocation a reader already bound (its ``record`` is ``started``), by one
    addressed read: that same invocation of the record's task, else ``None`` (unbound, another's or unreadable)."""
    from ouroboros.delegate_custody_current import run as current_run

    if record.get("state") != "started" or not record.get("run_id"):
        return None
    try:
        held = current_run(drive_root, str(record["run_id"]))
    except Exception:
        log.debug("The custody bound for %s is unreadable", invocation_id, exc_info=True)
        return None
    return held if held is not None and held.invocation_id == invocation_id and held.task_id == record.get(
        "task_id") else None


def recorded_end(held: Any, record: Any = None) -> Dict[str, Any]:
    """What is already recorded of how the work custody holds ended: the engine terminal custody observed and kept
    (``held``'s ``terminal_state``, its outcome collected once ``settled``; ``held`` a run's custody or its stored
    facts) and the ended state the read that bound it validated (``record``'s ``accepted_start_state``: the
    invocation's record, or a receipt that carries it); ``{}`` while none names an end, so a queued or running state
    is never reported as one."""
    from ouroboros.delegate_custody import TERMINAL_STATES

    state = str(_fact(held, "terminal_state") or "")
    bound = str(record.get("accepted_start_state") or "") if isinstance(record, dict) else ""
    return {**({"terminal_state": state, "settled": bool(_fact(held, "settled"))} if state in TERMINAL_STATES else {}),
            **({"accepted_start_state": bound} if bound in TERMINAL_STATES else {})}


def _fact(held: Any, key: str) -> Any:
    """One fact of a run custody holds, from its custody or from its stored facts."""
    return held.get(key) if isinstance(held, dict) else getattr(held, key, None)


def binding(run_id: str, row: Any, record: Any) -> Dict[str, Any]:
    """Custody's binding of one invocation as one read saw it: its run id, its own row's store ("" when that row records
    none) and recorded end (``recorded_end``), or ``row: unread`` when no row was read."""
    return {"run_id": run_id, **({"row": "unread"} if row is None else {
        "store_id": str(_fact(row, "daemon_store_id") or ""), **recorded_end(row, record)})}


def saved_start(drive_root: Any, invocation_id: str, run_id: str) -> Dict[str, Any]:
    """``saved_facts`` of the work custody binds for one invocation under ``run_id``, in one store read of that
    invocation's existing metadata (``delegate_invocation.snapshot``: its record and bound runs, never its request
    body); ``{}`` when that is not its binding or the read fails, which claims nothing."""
    from ouroboros.delegate_invocation import snapshot

    if not invocation_id:
        return {}
    try:
        record, runs = snapshot(drive_root, [invocation_id])[invocation_id]
    except Exception:  # unreadable custody records nothing: its end stays unknown
        log.debug("What is saved of invocation %s is unreadable", invocation_id, exc_info=True)
        return {}
    if not isinstance(record, dict) or record.get("state") != "started" or record.get("run_id") != run_id:
        return {}
    return saved_facts(invocation_id, runs.get(run_id), record)


def saved_facts(invocation_id: str, row: Any, record: Dict[str, Any]) -> Dict[str, Any]:
    """What is saved of one bound start, for every answer given after its own: how its work is recorded to have ended
    (``recorded_end`` of the binding's stored facts ``row``) and what tells that binding apart from the start, by the
    rule the start itself answers by (``_of_attempt``). A binding the start's own receipt made needs no other word
    (``window_started_at``: only a read that bound it later carries one); a peer letter's id is its own key. A read's
    binding of a remote start stands beside what that start's refused answer named, as its permission keeps it
    (``remote_stops.kept_answer``), and, shown to be the command that answer confirmed, keeps the end it proved
    (``named_command``) as the start's own answer does (``accepted_after_refusal``); a permission that cannot be read
    leaves what the POST did unknown, so the binding is told alone, never as the command the engine accepted. Every
    answer repeats the start metadata its request record kept: preparation gap and submitted reasoning choice or
    ordinary replacement (``recorded_start_metadata``)."""
    from ouroboros.delegate_custody import TERMINAL_STATES
    from ouroboros.execution_domain import is_peer_ref, is_remote_ref, recorded_ref
    from ouroboros.helper_receipt import recorded_start_metadata

    request = record.get("request") if isinstance(record.get("request"), dict) else {}
    end = {**recorded_end(row or {}, record), **recorded_start_metadata(request)}
    ref = recorded_ref(request)
    if not isinstance(row, dict) or row.get("window_started_at") is None or is_peer_ref(ref):
        return end
    answer: Any = {}
    if is_remote_ref(ref):
        from ouroboros.remote_stops import kept_answer

        answer = kept_answer(invocation_id, ref)
    found = binding(str(record.get("run_id") or ""), row, record)
    apart = {"bound_elsewhere": found} if answer is None else _of_attempt(found, request, answer)[1]
    return {**end, **(apart or (named_command(answer) if answer.get("state") in TERMINAL_STATES else {}))}


# What an engine answer says of a command (accepted for this start, or only reported by an error that does not confirm
# it) and custody's binding not shown to be it.
APART = ("start_admitted", "start_reported", "bound_elsewhere")


def named_command(answer: Dict[str, Any]) -> Dict[str, Any]:
    """The command an engine answer names (``answer``: ``runId``, ``jobId``, ``alias``, ``state``, ``storeId``), as that
    answer named it and nothing it did not: ``start_reported`` where the answer itself does not confirm that the engine
    accepted it (``reported``: an error's), else ``start_admitted``; ``{}`` when it names none."""
    said = {"run_id": str(answer.get("runId") or answer.get("jobId") or answer.get("alias") or ""),
            "store_id": str(answer.get("storeId") or ""), "state": str(answer.get("state") or "")}
    return {"start_reported" if answer.get("reported") else "start_admitted": {
        key: value for key, value in said.items() if value}} if said["run_id"] else {}


def held_apart(bound: Dict[str, Any], answer: Dict[str, Any], *, keyed: bool = True) -> Dict[str, Any]:
    """``{}`` when custody's binding of an invocation (``bound``: a ``binding``, as the decision that adopted it read
    it) is shown to be the command an engine answer for one of its starts names (``answer``: ``runId``, ``jobId``,
    ``alias``, ``state``, ``storeId``), or when there is no binding or no name to compare. Two named stores that differ
    are two commands, whatever their ids; otherwise a name of the answer's shows it, and so does one named store where
    the engine finds a start by its key (``keyed``: one key admits one command per store, so its job and run id there
    are one command's), not where it lists the start's group (a remote engine's, whose members only names tell). A row
    that was not read shows nothing, nor does an error that only reports what it names (``reported``), whatever id or
    store it gives: the binding keeps its own address and end, the report its own words and state. Else both, apart
    (``APART``): that command as the answer named it (``named_command``) and custody's binding (``bound_elsewhere``),
    whose run id every operation still takes."""
    names = [name for key in ("runId", "jobId", "alias") if (name := str(answer.get(key) or ""))]
    held, store, named_in = bound.get("run_id"), bound.get("store_id"), str(answer.get("storeId") or "")
    if not held or not names:
        return {}
    two_stores, one_store = bool(store and named_in) and store != named_in, bool(store) and store == named_in
    if (store is not None and not two_stores and not answer.get("reported")
            and (held in names or (keyed and one_store))):
        return {}
    return {**named_command(answer), "bound_elsewhere": dict(bound)}


def custody_lead(durable: bool, held: Any = None, run_id: str = "") -> str:
    """The first words of a start's own answer whose STARTED row did not land: the handle this process keeps of its
    own run, which it can still wait on or cancel; or, when the decision adopted a binding of ``run_id`` whose row it
    could not read (``held``, ``bind_started``'s ``held_out``), that no local address is held and nothing is sent in
    its place. "" for a durable row."""
    if durable:
        return ""
    if isinstance(held, dict) and held.get("run_id") == run_id and held.get("row") == "unread":
        return ("CUSTODY IS NOT DURABLE: no row of the binding custody's record names for this invocation could be "
                "read, so neither custody nor this process holds a local address to wait on, cancel or settle what "
                "the engine accepted; nothing is sent again.\n")
    return ("CUSTODY IS NOT DURABLE: the engine accepted this start, but its custody row could not be written, "
            "so nothing outside this worker can wait on, cancel or settle it. Do not walk away "
            "from it — finish it or delegate_cancel it in this session.\n")


def wait_words(run_id: Any) -> str:
    """How every answer says to collect an accepted command's outcome by the id custody holds it under."""
    return (f"Use delegate_wait(run_id={json.dumps(str(run_id or ''))}) to collect its outcome; if collection is still "
            "pending, the call may wait.")


def ended_note(recorded: Any, run_id: str) -> str:
    """The first words of a start's own answer, as one line: its engine answer's command and custody's other binding,
    apart (``apart_note``), else how custody already records the work it accepted ended (``known_end`` of
    ``recorded``, a ``recorded_end``), with how to collect that outcome by ``run_id``; "" while neither is so, so an
    ordinary start says nothing of either."""
    if said := apart_note(recorded):
        return f"{said}\n"
    said = known_end(None, recorded)
    return f"{said} {wait_words(run_id)}\n" if said else ""


def apart_note(facts: Any) -> str:
    """The words for what an engine answer says of the command it names for a start and for custody's binding of its
    invocation wherever they are not one bound command: that binding (``bound_elsewhere``) beside the command named
    (``held_apart``), beside a POST nothing here ties to it, or the command named itself held apart from this attempt
    (``attempt_binding``); or, with no binding and no ``run_id`` in ``facts``, a command whose end its answer proved
    (``start_admitted`` alone, ``accepted_after_refusal``) and that no local handle addresses. "" otherwise: a bound
    command's own receipt says its end itself (``known_end``). Each keeps what is known of it, by its own id and store:
    whether the answer confirms the command or an error only reports it (``named_command``) and the state it gave; then
    the end known of the binding (its own, or its adopter's beside it in ``facts``) unless it is that command's same end
    again, and that delegate_wait addresses that binding by the run_id custody holds, which promises no check of the
    store that answers. Two named stores that differ are two commands, and this receipt gives the one custody lacks no
    separate address to wait on; its own id in that same named store is the command an answer confirms (an error's
    report never is); otherwise whether they are one stays open, and a binding whose row was not read promises no local
    address."""
    facts = facts if isinstance(facts, dict) else {}
    admitted, reported, other = (facts[key] if isinstance(facts.get(key), dict) else {} for key in APART)
    named = admitted or reported
    if not other and (facts.get("run_id") or not known_end(None, {"start_admitted": admitted})):
        return ""
    store, named_in = (str(part.get("store_id") or "") for part in (other, named))
    command = json.dumps(str(named.get("run_id") or "")) + (f" in store {json.dumps(named_in)}" if named_in else "") + (
        f" ({named['state']})" if named.get("state") else "")
    if admitted:
        said = f"The engine names {command} as the command it accepted for this start"
    elif reported:
        said = (f"The error that answered this start names {command}, which alone does not confirm that the engine "
                "accepted that command")
    else:
        said = "What this start's POST did is not known here"
    ours = json.dumps(str(other.get("run_id") or ""))
    held = f"custody holds this invocation under run_id {ours} " + (
        f"in store {json.dumps(store)}" if store else "with no store recorded") + " (bound_elsewhere)"
    reach, told = f"delegate_wait(run_id={ours}) addresses the saved binding.", ""
    if not other:  # then only an end its own answer proved (``known_end``) and no run_id held
        held = "its local handle is not established, so delegate_wait and delegate_cancel have no run_id for it"
        reach = ""
    elif other.get("row") == "unread":
        held = (f"custody's record names run_id {ours} for this invocation (bound_elsewhere), but no row of that "
                "binding was read here, so nothing shows whether it is the command named")
        reach = "No local address is confirmed for delegate_wait or delegate_cancel."
    elif not named:
        held += ", and nothing here shows that it is that POST's work"
    elif store and named_in and store != named_in:
        held += ", another store, so another command"
        reach = (f"delegate_wait(run_id={ours}) addresses the saved binding; this receipt gives the command in store "
                 f"{json.dumps(named_in)} no separate address to wait on.")
    elif admitted and store and store == named_in and other.get("run_id") == named.get("run_id"):  # confirmed there
        held, told = f"{held}, that same command", str(named.get("state") or "")
    else:
        held += ", and nothing here shows whether that is the command named"
    end = known_end(None, {**facts, **other}, whose=ours, told=told) if other else ""
    return " ".join(filter(None, (f"{said}; {held}.", end, reach)))


def known_end(read: Any, recorded: Any = None, where: str = "", whose: str = "", told: str = "") -> str:
    """The words for what is already known of how the work accepted for one start ended, before its outcome is
    read: the end the start's own answer proved of the command it named (``recorded``'s ``start_admitted`` with no
    binding told apart from it, ``accepted_after_refusal``), by that answer's own id and store, which no end recorded
    here hides or stands in for; then the state this answer's own engine read observed (``read``, a lookup receipt,
    with the failure its job recorded, ``<where>lookup.problem``; else a crash successor's exact read of it in its own
    store, ``recorded``'s ``observed_state``), else what is recorded (``recorded_end``): custody's terminal, then the
    state the read that bound it saw, unless it is the end already told of that same command (the answer's, or
    ``told``, given beside it elsewhere in the same receipt); "" while none names an end, so a queued, running or
    unnamed state claims none and nothing says that a run began. ``whose``: the quoted id that end is told by, where an
    answer names another command beside it."""
    from ouroboros.delegate_custody import TERMINAL_STATES

    read, recorded = (value if isinstance(value, dict) else {} for value in (read, recorded))
    command, answered = (f"run_id {whose}" if whose else "the command it accepted"), ""
    named = recorded.get("start_admitted")  # never a command told apart from custody's binding (``apart_note``)
    if (isinstance(named, dict) and not isinstance(recorded.get("bound_elsewhere"), dict) and named.get("store_id")
            and (ended := str(named.get("state") or "")) in TERMINAL_STATES):
        answered, told = (f"When the engine answered this start, it named {json.dumps(str(named.get('run_id') or ''))} "
                          f"in store {json.dumps(str(named['store_id']))} as the command it accepted and said it had "
                          f"already ended ({ended})."), ended
    if (state := str(read.get("state") or "")) in TERMINAL_STATES:
        local = f"When the engine was read, {command} had already ended ({state})." + (
            f" {where}lookup.problem is the failure its job recorded." if isinstance(read.get("problem"), dict) else "")
    elif (state := str(recorded.get("observed_state") or "")) in TERMINAL_STATES:
        local = f"When the engine was read, {command} had already ended ({state})."
    elif (state := str(recorded.get("terminal_state") or "")) in TERMINAL_STATES:
        local = f"Custody records that {command if whose else 'it'} had already ended ({state})."
    elif (state := str(recorded.get("accepted_start_state") or "")) in TERMINAL_STATES:
        local = f"When the engine was read to bind it, {command} had already ended ({state})."
    else:
        local = ""
    return " ".join(filter(None, (answered, "" if state == told else local)))


def prove_job_run_alias(
    drive_root: Any,
    gateway: Any,
    job_id: str,
    canonical_run_id: str,
    *,
    store_id: str,
    engine_ref: Optional[Dict[str, Any]] = None,
    exclude_invocation_id: str = "",
) -> bool:
    """Confirm via noncreating lookup that ``job_id`` is the durable predecessor bound to
    ``canonical_run_id`` in ``store_id``.

    Pinned Claudexor canonicalizes ``continueFrom=<jobId>`` to the predecessor's ``runId`` before
    pre-admission checks, while custody keeps the ``jobId`` when a queued start was bound before
    its run existed. Only an exact same-store ``locate`` lookup of the predecessor's landed durable
    invocation proves that link — never ID shape, a missing record, or ``GET /v2/runs/:id`` 200
    (which does not promise ``storeId``)."""
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_custody_current import run as current_run
    from ouroboros.execution_domain import is_work_ref, recorded_ref, same_engine

    job, canonical, expected_store = str(job_id or ""), str(canonical_run_id or ""), str(store_id or "")
    if (not job or job != job.strip() or not canonical or canonical != canonical.strip()
            or job == canonical or not expected_store or expected_store != expected_store.strip()):
        return False
    expected_ref = recorded_ref(engine_ref or {})
    if (str(getattr(gateway, "store_identity", "") or "") != expected_store
            or not same_engine(gateway, {"engine_ref": expected_ref})):
        return False
    try:
        if custody.custody_log_unreadable(drive_root):
            return False
        prior = current_run(drive_root, job)
    except Exception:
        log.debug("Predecessor custody unreadable while checking alias %s -> %s", job, canonical, exc_info=True)
        return False
    if (prior is None or prior.run_id != job or prior.review_owned
            or prior.terminal_state not in custody.TERMINAL_STATES
            or prior.daemon_store_id != expected_store or not same_engine(gateway, prior)):
        return False
    prior_ref = recorded_ref(prior)
    if is_work_ref(prior_ref) != is_work_ref(expected_ref) or (is_work_ref(expected_ref) and prior_ref != expected_ref):
        return False
    prior_iid = str(prior.invocation_id or "").strip()
    if not prior_iid or prior_iid == str(exclude_invocation_id or ""):
        return False
    try:
        record = custody.invocation_record(drive_root, prior_iid)
    except Exception:
        log.debug("Predecessor invocation %s unreadable while checking alias %s -> %s", prior_iid, job, canonical, exc_info=True)
        return False
    if (not isinstance(record, dict) or record.get("state") != "started"
            or str(record.get("run_id") or "") != job
            or str(record.get("task_id") or "") != prior.task_id
            or custody.review_owned_source(record.get("source"))):
        return False
    rec_store = str(record.get("daemon_store_id") or "")
    if rec_store and rec_store != expected_store:
        return False
    rec_ref = recorded_ref(record)
    if is_work_ref(rec_ref) != is_work_ref(expected_ref) or (is_work_ref(expected_ref) and rec_ref != expected_ref):
        return False
    body = record.get("request")
    if not isinstance(body, dict) or not body:
        return False
    thread_id = str(body.get("_thread_id") or "")
    if (body.get("_use_thread") and not thread_id) or (thread_id and thread_id != str(prior.thread_id or "")):
        return False
    located = locate(gateway, {**record, "invocation_id": prior_iid, "daemon_store_id": expected_store})
    if located.outcome != "found" or located.store_id != expected_store:
        return False
    facts = located.facts if isinstance(located.facts, dict) else {}
    return facts.get("jobId") == job and facts.get("runId") == canonical


def predecessor_alias_custody_valid(
    txn: Any,
    job_id: str,
    canonical_run_id: str,
    *,
    store_id: str,
    engine_ref: Optional[Dict[str, Any]] = None,
    exclude_invocation_id: str = "",
) -> bool:
    """Atomic write-txn check for an aliased pre-admission rejection (zero CAS I/O): ``job_id``
    remains a durable non-review terminal run bound to ``store_id`` on the same engine with its
    own invocation, and ``canonical_run_id`` is not bound to the rejected continuation."""
    from ouroboros import delegate_custody as custody
    from ouroboros.execution_domain import is_work_ref, recorded_ref

    pred_row = txn.custody_row(job_id)
    if not isinstance(pred_row, dict) or custody.review_owned_source(pred_row.get("source")):
        return False
    pred_iid = str(pred_row.get("invocation_id") or "")
    pred_ref, expected_ref = recorded_ref(pred_row), recorded_ref(engine_ref or {})
    if (not pred_iid or pred_iid == str(exclude_invocation_id or "")
            or str(pred_row.get("daemon_store_id") or "") != str(store_id or "")
            or str(pred_row.get("terminal_state") or "") not in custody.TERMINAL_STATES
            or is_work_ref(pred_ref) != is_work_ref(expected_ref)
            or (is_work_ref(expected_ref) and pred_ref != expected_ref)):
        return False
    canon_row = txn.custody_row(canonical_run_id)
    return not (isinstance(canon_row, dict) and str(canon_row.get("invocation_id") or "") == str(exclude_invocation_id or ""))


__all__ = ["APART", "Bound", "Lookup", "NO_REPLAY", "RUN_LOOKUP", "RUN_STATES", "TURN_LOOKUP",
           "accepted_after_refusal", "apart_note", "bind_started", "binding", "bound_custody", "close_unclaimed", "custody_lead",
           "decide_unclaimed", "deferred_money", "ended_note", "held_apart", "known_end", "locate", "named_command",
           "predecessor_alias_custody_valid", "prove_job_run_alias", "recorded_end", "recover", "saved_facts",
           "saved_start", "wait_words"]
