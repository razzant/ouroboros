"""Usage and terminal-state projections for delegated runs and review seats."""

from __future__ import annotations

import hashlib
import json
import logging
import pathlib
import time
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
# Standard library only: scripts/safe_test.py imports this chain without site-packages.
from typing import Any, Callable, Dict, Iterable, Literal, Optional, Tuple, TypedDict

from ouroboros._usage_response import provider_cost_value
from ouroboros.credit_admission_evidence import (
    HOST_USAGE_FIELDS, OPERATION, captured_create_refusal, create_refusal_fields, failure_fields, host_refused_create,
    of_attempt_execution, raw_fields,
)

log = logging.getLogger(__name__)


class _CostCustodyRequired(TypedDict):
    status: Literal["available", "unavailable"]
    open_run_ids: list[str]
    unrecorded_run_ids: list[str]
    pending_invocation_ids: list[str]


class CostCustody(_CostCustodyRequired, total=False):
    """Execution coverage for the amount's scope; never another monetary store.

    ``unrecorded_run_ids`` names every run without a matching receipt. Its subset
    ``closed_unrecorded_run_ids`` names those whose custody already closed (settled or
    closed absent): no collector writes for them, so their cost is unknown, not pending.
    ``closed_unpriced_invocation_ids`` names exact start closures with no run but
    an unknown cost. Neither fact keeps accounting open.
    """

    closed_unrecorded_run_ids: list[str]
    closed_unpriced_invocation_ids: list[str]


def unavailable_cost_custody() -> CostCustody:
    """A failed coverage read is unknown, even when no run identity is readable."""
    return {"status": "unavailable", "open_run_ids": [], "unrecorded_run_ids": [], "closed_unrecorded_run_ids": [],
            "pending_invocation_ids": []}


def _project_lock_path(drive_root, project_id, engine):
    from ouroboros.execution_domain import registration_engine

    route, _store = registration_engine(engine)
    key = str(project_id or "")
    if route is not None:
        key = f"{route}\0{key}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
    return pathlib.Path(drive_root) / "state" / "delegate_project_retirements" / f"{digest}.lock"


def _take_project_lock(path, timeout, **facts):
    """``facts``: ``metadata`` (the holder's stamp, its ``pid=`` first) and ``outcome`` (why none was taken)."""
    from ouroboros.platform_layer import acquire_exclusive_file_lock

    return acquire_exclusive_file_lock(path, timeout_sec=timeout, stale_sec=120.0, owner_aware_stale=True, **facts)


class LockRefused(OSError):
    """A registration lock the system refused (no contention): nothing ran under it, and it is never busy."""


def _operation(frame) -> str:
    """The function that entered the lock, past ``contextlib``'s frames and the typed-entry helper
    (``delegate_workspace_hold.acquired``): the holder's name when none is given."""
    while frame is not None and (frame.f_code.co_filename.endswith("contextlib.py")
                                 or frame.f_code.co_name in ("acquired", "registration_lock_acquired")):
        frame = frame.f_back
    return frame.f_code.co_name if frame is not None else "unnamed"


def _holder(lock_path) -> str:
    """Who holds ``lock_path`` as its stamp says (``op=`` and ``pid=``), "" when it says nothing readable."""
    try:
        fields = dict(field.split("=", 1) for field in lock_path.read_text("utf-8", "replace").split() if "=" in field)
    except OSError:
        return ""
    return " ".join(f"{key} {fields[key]}" for key in ("op", "pid") if fields.get(key))


def _require_project_lock(path, timeout, *, purpose, **facts):
    """Normalize just acquisition, including OS errors before the platform helper can report its outcome."""
    outcome: Dict[str, Any] = {}
    try:
        fd = _take_project_lock(path, timeout, outcome=outcome, **facts)
    except OSError as exc:
        raise LockRefused(exc.errno or 0, f"{purpose} lock could not be taken: {exc.strerror or str(exc)}") from exc
    if fd is not None:
        return fd
    reason = outcome.get("reason") or "unknown"
    if reason != "contention":
        raise LockRefused(outcome.get("errno") or 0, f"{purpose} lock could not be taken: {reason}")
    holder = _holder(path)
    raise TimeoutError(f"{purpose} lock is unavailable" + (f" (held by {holder})" if holder else ""))


REGISTRATION_LOCK_SEC = 20.0  # what a registration lock is waited for when nobody names a wait
_OWN_WAIT: ContextVar[Optional[Callable[[], float]]] = ContextVar("registration_lock_wait", default=None)


@contextmanager
def registration_wait(left: Callable[[], float]):
    """Inside it a lock whose caller names no wait is waited for ``left()`` seconds, never less than usual."""
    token = _OWN_WAIT.set(left)
    try:
        yield
    finally:
        _OWN_WAIT.reset(token)


@contextmanager
def project_retirement_lock(drive_root: Any, project_id: str, *, engine=None, timeout_sec=None, operation=""):
    """Cross-process lock for one project's settlement/retirement decision. Its file names the operation holding it
    (``operation``, else the function that entered it), so a busy refusal names its holder; only contention is busy
    (``TimeoutError``); a lock the system refuses is ``LockRefused``, never a busy registration."""
    import os
    import sys

    from ouroboros.platform_layer import release_exclusive_file_lock

    lock_path = _project_lock_path(drive_root, project_id, engine)
    name = "".join(ch if ch.isalnum() or ch in "_-." else "_" for ch in (operation or _operation(sys._getframe(1))))
    if timeout_sec is None:
        timeout_sec = max(REGISTRATION_LOCK_SEC, left() if (left := _OWN_WAIT.get()) else 0.0)
    fd = _require_project_lock(lock_path, timeout_sec, purpose="project retirement",
                               metadata=f"pid={os.getpid()} ts={time.time()} op={name}\n")
    try:
        yield
    finally:
        release_exclusive_file_lock(lock_path, fd)


@contextmanager
def registration_lock_acquired(lock):
    """False only for contention entering the lock; a timeout in the decision or send is not a no-send receipt."""
    with ExitStack() as held:
        try:
            held.enter_context(lock)
        except TimeoutError:
            yield False
        else:
            yield True


def _preparation_store(engine):
    from ouroboros.execution_domain import registration_engine

    store = registration_engine(engine)[1]
    return hashlib.sha256(store.encode("utf-8")).hexdigest()[:24] if store else "unbound"


@contextmanager
def project_preparation(drive, project_id, engine, invocation_id):
    """A process-held use, installed while the project lock (or, for the start creating the registration, the
    route's workspace lock that its retirers also read it under) is held; it is not a START. Each preparation owns its
    own mark (a nonce beside the start's digest): two of one start never release each other's."""
    import uuid

    from ouroboros.platform_layer import release_exclusive_file_lock

    folder = _project_lock_path(drive, project_id, engine).with_suffix(".preparing")
    token = hashlib.sha256(invocation_id.encode("utf-8")).hexdigest()[:24]
    path = folder / f"{_preparation_store(engine)}-{token}-{uuid.uuid4().hex[:16]}.lock"
    fd = _require_project_lock(path, 0, purpose="registration preparation")
    try:
        yield
    finally:
        release_exclusive_file_lock(path, fd)
        # Remove an empty bucket under both locks that admit entries (project, then workspace; busy: left).
        from ouroboros.delegate_workspace_hold import FOLDER

        try:
            with (project_retirement_lock(drive, project_id, engine=engine, timeout_sec=0),
                  project_retirement_lock(drive, FOLDER, engine=engine, timeout_sec=0)):
                folder.rmdir()
        except OSError:
            pass


def project_preparing(drive, project_id, engine):
    """Called under the project and workspace locks. A live or unreadable holder keeps only this registration."""
    from ouroboros.platform_layer import release_exclusive_file_lock

    folder = _project_lock_path(drive, project_id, engine).with_suffix(".preparing")
    store = _preparation_store(engine)
    try:
        paths = tuple(folder.iterdir())
    except FileNotFoundError:
        return False
    for path in paths:
        if path.suffix != ".lock" or (store != "unbound" and path.name.split("-", 1)[0] not in (store, "unbound")):
            continue
        fd = _take_project_lock(path, 0)  # acquire after the preparer released or was proven dead
        if fd is None:
            return True
        release_exclusive_file_lock(path, fd)
    try:
        folder.rmdir()
    except OSError:
        pass
    return False


def summary_of(detail: Dict[str, Any]) -> Dict[str, Any]:
    return detail.get("summary") if isinstance(detail.get("summary"), dict) else {}


def run_names(detail: Dict[str, Any]) -> frozenset[str]:
    """Both names the engine gives this detail's run: its run id and the job id backing it.

    A start answered before its run bound (HTTP 202) hands the host only the job id, and the
    engine addresses a run by either name (control-api ``findRun``), so a held run id is one
    of these exactly. Empty when the detail names no run.
    """
    summary = summary_of(detail)
    run = summary.get("runId") or summary.get("id") or detail.get("runId")
    return frozenset(str(name) for name in (run, summary.get("jobId")) if name)


def names_another_run(detail: Dict[str, Any], run_id: Any) -> bool:
    """The detail names a run, and ``run_id`` is neither of its names."""
    names = run_names(detail)
    return bool(names) and str(run_id or "") not in names


def held_run_names(detail: Dict[str, Any], run_id: Any) -> frozenset[str]:
    """The names the held run may carry in evidence beside this detail (telemetry, turns,
    continuity rows): ``run_id`` and, only when the detail is of that run, its two names."""
    held = str(run_id or "")
    return frozenset({held}) if names_another_run(detail, held) else frozenset({held, *run_names(detail)})


def _states_no_charge(attempt: Any) -> bool:
    """No cash named, or a zero the engine calls ``exact`` or leaves as its accumulator's start (``unknown``)."""
    cost = attempt.get("usageCost") if isinstance(attempt, dict) else None
    if not isinstance(cost, dict):
        return cost is None
    amount, knowledge = cost.get("cashUsd"), cost.get("cashKnowledge")
    if amount is None:
        return knowledge in (None, "unknown")
    return type(amount) in (int, float) and amount == 0 and knowledge in ("exact", "unknown")


def names_paid_service(attempts: Any) -> bool:
    """An attempt selected a credit or ran on a paid basis: its missing amount is a missing bill, not plan work."""
    for attempt in attempts if isinstance(attempts, list) else ():
        if isinstance(attempt, dict):
            basis = attempt.get("processingCostBasis")
            if attempt.get("creditAdmissions") or isinstance(basis, dict) and basis.get("kind") in ("cash", "paid_credits"):
                return True
    return False


def disclosed_cost(summary: Dict[str, Any], *, attempt_execution: Any = None, budget: Any = None) -> Dict[str, Any]:
    """Known cash, estimation and missing cash are separate facts.

    An exact attempt plus an unpriced attempt is a known subtotal, never an
    estimated total or an upper bound. The total is open when the engine says so
    (``budget.cashKnowledge`` of ``unknown``, whatever its source or the run's state)
    or when an attempt carries an amount of unknown meaning (``unknownUsd``) and its
    own cash is not ``exact``: no summary amount is cash then, and attempts state at most a positive subtotal.
    A positive amount beside an attempt's own ``unknown`` is such a known part; a zero there is the accumulator's start.
    With no part known it is ``cost_unsettled``, unless the engine marks every attempt included work and leaves none of
    its amounts unexplained; so is an amount these attempts name or the summary adds that cannot be read as cash.
    A reply without these fields is read as before they existed.
    """
    unknown = isinstance(budget, dict) and budget.get("cashKnowledge") == "unknown"
    partial = included = False
    unreadable = summary.get("spendUsd") is not None
    if isinstance(attempt_execution, list) and attempt_execution:
        cash, priced, estimated, included = 0.0, False, False, True
        unreadable |= not all(map(_states_no_charge, attempt_execution))
        for attempt in attempt_execution:
            attempt = attempt if isinstance(attempt, dict) else {}
            cost, basis = (value if isinstance(value, dict) else {} for value in (
                attempt.get("usageCost"), attempt.get("processingCostBasis")))
            amount = provider_cost_value(cost.get("cashUsd"))
            knowledge = cost.get("cashKnowledge")
            in_plan = basis.get("kind") == "included"
            unexplained = (provider_cost_value(cost.get("unknownUsd")) or 0) > 0
            included &= in_plan and not unexplained
            # Exact cash already leaves that amount out, whichever speed label the attempt carries.
            unknown |= unexplained and knowledge != "exact"
            stated = amount is not None and knowledge in {"exact", "estimated"}
            partial |= not stated
            if stated or (amount and knowledge == "unknown"):
                cash += amount
                priced = True
                estimated |= knowledge == "estimated"
        cash = provider_cost_value(cash) if priced and (cash or not unknown) else None
        partial, estimated = partial or unknown, estimated and cash is not None
    else:
        cash = None if unknown else provider_cost_value(summary.get("spendUsd"))
        estimated = cash is not None and summary.get("spendEstimated") is True
    return {"cost_usd": cash, "cost_estimated": estimated, "cost_partial": partial,
            "cost_final": cash is not None and not estimated and not partial,
            **({"cost_unsettled": True} if cash is None and (unreadable or unknown and not included) else {})}


def books_run(receipt: Any, entry: Any) -> bool:
    """Whether a ledger row is this custody entry's own settled session: its ID names the run, not who paid for it."""
    return (receipt is not None and receipt.get("kind") == "subscription_session" and receipt.get("state") == "settled"
            and receipt.get("task_id") == entry.task_id
            and receipt.get("root_task_id") == (entry.root_task_id or entry.task_id))


def _recorded_session_costs(root: Any, entries: Iterable[Any], *, allow_stale: bool = True) -> Dict[str, Dict[str, Any]]:
    """``disclosed_cost``'s facts as one ledger's rows state them, by run ID; a run without a row is absent.

    A replay never rewrites that row, so whoever presents a booked run states it, not a later reading. A missing or
    another install's root and a ledger that cannot be read raise: the row may state another amount than the engine or
    custody names. A row of another owner (``books_run``) leaves the cost unknown. ``cost_included`` is the row's own
    word that its missing amount is plan work, by the seat query's rule (``UsageStore.review_seat_costs``)."""
    from ouroboros import usage_store
    from ouroboros.install_identity import check_store_root

    root = pathlib.Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"usage ledger root is missing: {root}")
    check_store_root(root, write=False)  # a copied custody row can name another install's ledger; opening creates files
    owners = {session_attempt_id(entry.run_id): entry for entry in entries}
    if not owners or not any((root / place).exists() for place in (usage_store.STORE_REL, usage_store.LEDGER_REL)):
        return {}  # no ledger was ever kept here, so it has no row
    with usage_store.read(root, allow_stale=allow_stale) as txn:
        rows = usage_store.decode_attempts(txn.attempt_rows(
            "attempt_id IN (SELECT value FROM json_each(?))", (json.dumps(list(owners)),)))
    costs = {}
    for row in rows:
        entry, price = owners[row["attempt_id"]], _settled_receipt_price(row)
        costs[entry.run_id] = {**disclosed_cost({}), "cost_partial": True} if not books_run(row, entry) else {
            "cost_usd": price["cost"], "cost_estimated": price["cost_estimated"],
            "cost_partial": row.get("cost_partial") is True, "cost_final": price["cost_final"],
            **({"credit_selection_observed": True} if any(of_attempt_execution(row.get("attempt_execution"))) else {}),
            **({"cost_unsettled": True} if row.get("cost_unsettled") else {}),
            **({"cost_included": True} if _settled_plan_work(row) else {})}
    return costs


def recorded_session_cost(root: Any, entry: Any, *, allow_stale: bool = True) -> Optional[Dict[str, Any]]:
    """One booked run's facts, from the ledger its custody names or ``root``; ``None`` only when there is no such row."""
    return _recorded_session_costs(entry.ledger_root or root, [entry], allow_stale=allow_stale).get(entry.run_id)


def stated_session_costs(root: Any, entries: Iterable[Any]) -> Dict[str, Dict[str, Any]]:
    """The same facts for a reader that must answer now, each ledger read once: a run whose ledger cannot be read is
    unknown money (``cost_unread``), never the engine's or custody's figure in its place."""
    places: Dict[str, list] = {}
    for entry in entries:
        places.setdefault(str(entry.ledger_root or root), []).append(entry)
    costs: Dict[str, Dict[str, Any]] = {}
    for place, booked in places.items():
        try:
            costs.update(_recorded_session_costs(place, booked))
        except Exception:
            log.debug("Booked session costs unavailable at %s", place, exc_info=True)
            costs.update({entry.run_id: {**disclosed_cost({}), "cost_partial": True, "cost_unread": True} for entry in booked})
    return costs


def disclosed_spend(summary: Dict[str, Any], *, attempt_execution: Any = None) -> Tuple[Optional[float], bool]:
    """Compatibility pair: the second value withholds finality for partial cash too."""
    facts = disclosed_cost(summary, attempt_execution=attempt_execution)
    return facts["cost_usd"], facts["cost_usd"] is not None and not facts["cost_final"]


def model_identity_delta(requested: str, applied: str) -> Dict[str, Any]:
    """The one record of a delegated session that names its model differently from the request (a review
    seat's and a delegate run's): the engine writes its own alias, so the note says what was not compared."""
    return {"kind": "capability_delta", "requested": f"model {requested}", "effective": f"model {applied}",
            "reason": "session_route_resolves_its_own_model",
            "note": "The engine names the model it ran by its own alias; the names differ, capabilities were "
                    "not compared. A disclosure, not a failure."}


# Each selector request's four records (``session_model_delta``): its reason code and note, by what the selector names.
_SELECTOR_DELTAS = {
    "family": {
        "request_differs": ("family_request_differs", "The final attempt asked for another model, not this family; "
                            "its model is not credited to the family. A disclosure, not a failure."),
        "request_unknown": ("family_request_not_recorded", "The final attempt did not record what it asked for, so "
                            "whether it ran this family was not checked. A disclosure, not a failure."),
        "sent_unknown": ("family_member_not_recorded", "The engine did not record which listed member of the family "
                         "it sent, so whether this model is one of them was not checked. A disclosure, not a failure."),
        "sent_differs": ("family_member_differs", "The engine recorded sending this member of the family and the "
                         "session named a different model; why (an alias, a substitution) was not established. "
                         "A disclosure, not a failure."),
    },
    "context": {
        "request_differs": ("context_request_differs", "The final attempt asked for another model, not this context "
                            "window; its model is not credited to the window. A disclosure, not a failure."),
        "request_unknown": ("context_request_not_recorded", "The final attempt did not record what it asked for, so "
                            "whether it ran this context window was not checked. A disclosure, not a failure."),
        "sent_unknown": ("context_native_not_recorded", "The engine did not record the model id it sent for this "
                         "context window, so whether this model is that one was not checked. A disclosure, not a "
                         "failure."),
        "sent_differs": ("context_native_differs", "The session reported a different label from the model id sent. "
                         "It may be a display name. The requested window could not be verified from the label alone."),
    },
}


def session_model_delta(requested: str, attempt: Dict[str, Any] | None, *,
                        exact: bool = False, harness: str = "") -> Dict[str, Any] | None:
    """The one model identity record of a delegated session (a review seat's, a delegate run's): the request
    against this run's final ``attempt`` (``final_attempt_facts``). A native request compares the observed model,
    normalized unless ``exact`` (the delegate run's literal reading). A ``family/<key>`` selector is never compared
    with an observation: the engine chose a member, so the member it recorded sending
    (``claudexor_identity.submitted_model_argument``) is compared with the observed model or, where the engine
    validated it for this attempt, that label's catalog id, and only for an attempt whose own ``requested_model`` is
    the selector (a fallback names its own). A ``context/<window>/<model>`` offer on the requested ``harness``
    (never a fallback's; elsewhere it is an ordinary id) is read the same way, the native
    id the engine recorded sending standing for the member; no label is mapped to a window. The selector, what was
    sent and the raw observed label stay three separate facts; an unrecorded one stays unknown, never assumed."""
    from ouroboros.provider_models import normalize_model_identity
    from ouroboros.route_spec import is_engine_model_selector, is_model_family_selector

    attempt = attempt if isinstance(attempt, dict) else {}
    applied = str(attempt.get("model") or "")
    same = (lambda a, b: a == b) if exact else (lambda a, b: normalize_model_identity(a) == normalize_model_identity(b))
    if not is_engine_model_selector(harness, requested):
        return model_identity_delta(requested, applied) if requested and applied and not same(requested, applied) else None
    if not applied:
        return None
    words = _SELECTOR_DELTAS["family" if is_model_family_selector(requested) else "context"]

    def record(case: str, *, sent: str = "", asked: str = "") -> Dict[str, Any]:
        return {"kind": "capability_delta", "requested": f"model {requested}",
                **({"submitted": f"model {sent}"} if sent else {}), "effective": f"model {applied}",
                **({"attempt_requested": f"model {asked}"} if asked else {}),
                "reason": words[case][0], "note": words[case][1]}
    asked = attempt.get("requested_model")
    if asked != requested:  # a fallback asked for another model; its agreement proves nothing about the selector
        return record("request_differs", asked=asked) if isinstance(asked, str) and asked else record("request_unknown")
    member = str(attempt.get("submitted_model") or "")
    if not member:
        return record("sent_unknown")
    match = attempt.get("observed_model_catalog_match")
    observed = str(match.get("id") or "") if isinstance(match, dict) else ""
    if same(member, observed or applied):
        return None
    return record("sent_differs", sent=member)


def session_attempt_id(session_id: str) -> str:
    """The existing one-shot ledger identity, also used by coverage readers."""
    return "session-" + hashlib.sha256(str(session_id or "").strip().encode("utf-8")).hexdigest()[:24]


def cost_snapshot(root, *, task_id="", root_task_id="", custody_root=None, allow_stale=False, review_wave_id="",
                  store_failures=None):
    """Observe custody BEFORE money, over addressed indexes; never replay history.

    Canonical custody and an explicitly bound execution store may differ. A
    missing/unreadable side is a coverage gap, not an empty set. This is not an
    atomic fence against a new invocation starting after this observation. The
    receipt sweep can collect typed current-store failures apart from coverage.
    """
    from ouroboros import store
    from ouroboros.delegate_custody_current import task_snapshot
    from ouroboros.runtime_limits import USAGE_DISPLAY_LOCK_TIMEOUT_SEC

    snapshot = {"runs": {}, "pending": [], "closed_unpriced": [], "status": "available"}
    if not (task_id or root_task_id):
        return snapshot
    roots = {pathlib.Path(root).resolve(), pathlib.Path(custody_root or root).resolve()}
    deadline = time.monotonic() + USAGE_DISPLAY_LOCK_TIMEOUT_SEC if allow_stale else None
    for address in sorted(roots):
        try:
            view = task_snapshot(address, task_id, root_task_id=root_task_id, include_closed_cost=True,
                                 **({"review_wave_id": review_wave_id} if review_wave_id else {}),
                                 wait_sec=max(0.0, deadline - time.monotonic()) if deadline is not None else store.STORE_WAIT_SEC)
            for rid, entry in view["runs"].items():
                if rid in snapshot["runs"] and vars(entry) != vars(snapshot["runs"][rid]):
                    snapshot["status"] = "unavailable"  # conflicting custody cannot close money
                snapshot["runs"][rid] = entry
            snapshot["pending"].extend(view["pending"])
            snapshot["closed_unpriced"].extend(view.get("closed_unpriced", ()))
        except Exception as exc:
            if store_failures is not None and isinstance(exc, store.StoreError):
                store_failures.append(exc)
            if isinstance(exc, store.StoreBusy):
                log.debug("Cost custody busy for %s/%s", root_task_id, task_id)
            else:
                log.warning("Cost custody unavailable for %s/%s", root_task_id, task_id, exc_info=True)
            snapshot["status"] = "unavailable"
    return snapshot


def cost_coverage(snapshot, txn, root, *, review_wave=None) -> dict:
    """Join fresh ledger receipts and amounts in the SAME ledger transaction.

    Counts/dollars stay ledger-owned. Even SETTLED/LEDGER_RECORDED is only a
    custody claim until its actual one-shot receipt belongs to this scope.
    Cleanup holds (patches, output, project retirement) are not monetary holds.
    A settled run without that receipt is ``closed_unrecorded``: its custody is over
    (SETTLED or CLOSED_ABSENT, whatever ``ledger_recorded`` claims) and no collection
    follows, so no money will arrive. An unsettled run, terminal or not, may still
    be collected and stays unrecorded only.
    """
    from ouroboros.delegate_custody import TERMINAL_STATES
    from ouroboros.execution_domain import is_peer_ref
    from ouroboros.usage_store import decode_attempts

    root = pathlib.Path(root).resolve()
    ledger_roots = {"": root}
    missing = set()
    ids = {rid: session_attempt_id(rid) for rid, entry in snapshot["runs"].items() if not is_peer_ref(entry.engine_ref)}
    receipts = {row["attempt_id"]: row for row in decode_attempts(txn.attempt_rows(
        "attempt_id IN (SELECT value FROM json_each(?))", (json.dumps(list(ids.values())),)))} if ids else {}
    for rid, entry in sorted(snapshot["runs"].items()):
        if is_peer_ref(entry.engine_ref):
            continue  # paid and booked on the receiving Ouroboros, never on the sender's ledger or caps
        address = str(entry.ledger_root or "")
        if address not in ledger_roots:
            ledger_roots[address] = pathlib.Path(address).resolve()
        receipt = receipts.get(ids[rid])
        matching = (books_run(receipt, entry) and ledger_roots[address] == root
                    and (review_wave is None or (receipt.get("review_skill"), receipt.get("review_wave_id")) == review_wave))
        if not matching:
            missing.add(rid)
    return {**snapshot, "unrecorded": missing,
            "closed_unrecorded": {rid for rid in missing if snapshot["runs"][rid].settled},
            "open": {rid for rid, entry in snapshot["runs"].items()
                     if not is_peer_ref(entry.engine_ref)
                     and not entry.settled and entry.terminal_state not in TERMINAL_STATES}}


def with_cost_coverage(summary, joined, *, task_id="", root_task_id=""):
    """Project the already joined facts onto one bucket without rereading receipts."""
    from ouroboros.execution_domain import is_peer_ref

    def selected(task, tree):
        return (not task_id or task == task_id) and (not root_task_id or (tree or task) == root_task_id)

    runs = {rid for rid, entry in joined["runs"].items() if selected(entry.task_id, entry.root_task_id)}
    coverage: CostCustody = {
        "status": joined["status"], "open_run_ids": sorted(runs & joined["open"]),
        "unrecorded_run_ids": sorted(runs & joined["unrecorded"]),
        "closed_unrecorded_run_ids": sorted(runs & joined["closed_unrecorded"]),
        "pending_invocation_ids": sorted({str(p["invocation_id"]) for p in joined["pending"]
                                          if not is_peer_ref(p.get("engine_ref"))
                                          and selected(p.get("task_id"), p.get("root_task_id"))}),
    }
    if closed := {iid for iid, task, tree in joined.get("closed_unpriced", ()) if selected(task, tree)}:
        coverage["closed_unpriced_invocation_ids"] = sorted(closed)
    result = {**summary, "cost_custody": coverage}
    if cost_coverage_open(result):
        result["cost_final"] = False
    return result


def project_cost_breakdown(summary, joined):
    """A closure without a ledger row still belongs to its task and tree cost views."""
    from ouroboros._usage_rows import _breakdown_bucket, _with_integrity

    result = with_cost_coverage(summary, joined)
    gaps = joined.get("closed_unpriced", ())
    for name, key, owners in (("by_task", "task_id", {task for _, task, _ in gaps}),
                              ("by_root", "root_task_id", {tree or task for _, task, tree in gaps})):
        buckets = result[name]
        result[name] = {owner: with_cost_coverage(
            buckets[owner] if owner in buckets else _with_integrity(_breakdown_bucket(()), bool(summary.get("integrity_degraded"))),
            joined, **{key: owner}) for owner in dict.fromkeys((*buckets, *sorted(owners - {""})))}
    return result


def cost_coverage_open(summary) -> bool:
    """Coverage leaves the amount incomplete: unreadable, live, uncollected or closed without a receipt."""
    coverage = summary.get("cost_custody") or {}
    return bool(coverage.get("status", "available") != "available"
                or coverage.get("open_run_ids") or coverage.get("unrecorded_run_ids")
                or coverage.get("pending_invocation_ids") or coverage.get("closed_unpriced_invocation_ids"))


def cost_coverage_pending(summary) -> bool:
    """Coverage may still bring money: as ``cost_coverage_open`` minus runs closed without a receipt."""
    coverage = summary.get("cost_custody") or {}
    closed = set(coverage.get("closed_unrecorded_run_ids") or ())
    return bool(coverage.get("status", "available") != "available"
                or coverage.get("open_run_ids") or set(coverage.get("unrecorded_run_ids") or ()) - closed
                or coverage.get("pending_invocation_ids"))


def disclosed_tokens(raw: Any) -> Optional[int]:
    """A reported token count, or ``None`` when the harness reported nothing.

    The control schema keeps token counts null until a harness reports them;
    converting absence to zero would erase that distinction.
    """
    if raw is None:
        return None
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        return None


def disclosed_input_split(raw: Any) -> Optional[Dict[str, Any]]:
    """A harness's normalized input split (total, cache read, cache write), complete or ``None``: each count a
    nonnegative integer or null, never repaired from partial evidence."""
    keys = ("total_tokens", "cache_read_tokens", "cache_write_tokens")
    if not isinstance(raw, dict) or set(raw) != set(keys):
        return None
    normalized: Dict[str, Any] = {}
    for key in keys:
        value = raw[key]
        if value is None:
            normalized[key] = None
        elif isinstance(value, bool) or not isinstance(value, int) or value < 0:
            return None
        else:
            normalized[key] = value
    return normalized


def is_terminal(detail: Dict[str, Any], terminal_states: frozenset[str]) -> bool:
    return str(summary_of(detail).get("state") or "") in terminal_states


# ---- reviewer usage observation (sessions and physical extraction sends stay separate) ----

_EMITTED_SESSION_USAGE: Dict[str, float] = {}  # delegated run id -> first llm_usage emission


def session_usage_once(run_id: str) -> bool:
    """One llm_usage row per delegated run, across executors (process-local)."""
    key = str(run_id or "")
    if key in _EMITTED_SESSION_USAGE:
        return False
    if key:
        _EMITTED_SESSION_USAGE.clear() if len(_EMITTED_SESSION_USAGE) >= 256 else None
        _EMITTED_SESSION_USAGE[key] = time.monotonic()
    return True


def observe_session_usage(observer: Any, usage: Dict[str, Any]) -> None:
    """A continued reviewer emits each run, never its chain total as the last run."""
    for part in usage.get("session_usage_events") or [usage]:
        if session_usage_once(part.get("delegated_run_id", "")):
            observe_review_usage(observer, part)


def observe_review_usage(
    observer: Any, usage: Optional[Dict[str, Any]], *, known: Optional[Dict[str, Any]] = None,
) -> Dict[str, Optional[Dict[str, Any]]]:
    """Hand one row per physical send to the reviewer usage observer.

    An earlier attempt a later reply names is its own ledger fact, so its event states only
    what its own receipt holds, route and price alike, never the reply's: the seat's
    already-recorded fact when ``known`` carries one (``ReviewAttemptCosts._observed``),
    otherwise the ledger row read through the same indexed ``_review_attempt_rows`` the seat
    projects. The read is returned, so that projection reuses it instead of repeating it and
    keeps every id for custody and pricing. A receipt read as a hold that never left the
    host (``_proven_unsent``) presents no send. A single ordinary exact receipt keeps the
    zero-read path — an empty earlier set never opens the store — and an unread receipt
    stays unpriced rather than stating an unknown this module did not observe; its route
    is stated absent (``_receipt_route``), never borrowed.
    """
    if observer is None:
        return {}
    row = dict(usage or {})
    attempt_ids = [str(value) for value in (row.get("ledger_attempt_ids") or []) if value]
    earlier_ids = attempt_ids[:-1]
    recorded = known or {}
    receipts = {**{key: recorded[key] for key in earlier_ids if recorded.get(key)},
                **_review_attempt_rows([key for key in earlier_ids if not recorded.get(key)])}
    for attempt_id in earlier_ids:
        receipt = receipts.get(attempt_id)
        if receipt is not None and _proven_unsent(receipt, attempt_id):
            continue
        observer({
            **_receipt_route(receipt), "ledger_attempt_ids": [attempt_id],
            **({} if receipt is None else _settled_receipt_price(receipt)),
        })
    if attempt_ids:
        row["ledger_attempt_ids"] = attempt_ids[-1:]
    observer(row)
    return receipts


def _review_attempt_rows(attempt_ids: list[str]) -> Dict[str, Optional[Dict[str, Any]]]:
    """Read only these physical ids in the current review's billing scope."""
    from ouroboros import usage_store
    from ouroboros.usage_accounting import _drive_root, current_usage_scope

    if attempt_ids:
        try:
            scope = current_usage_scope()
            with usage_store.read(_drive_root(getattr(scope, "drive_root", None)), allow_stale=True) as txn:
                return {attempt_id: txn.attempt(attempt_id) for attempt_id in attempt_ids}
        except Exception:
            log.debug("failed to resolve review attempt states", exc_info=True)
    return dict.fromkeys(attempt_ids)


def _receipt_cash(row: Dict[str, Any]) -> Any:
    """A settled receipt row's price, in either shape this module holds one.

    A row read from the ledger carries the ledger's own private column; the fact
    ``ReviewAttemptCosts.observe`` already accounted from an ordinary exact receipt
    carries the same amount under the usage projection's own name, so no store-shaped
    row is fabricated here just to borrow the ledger's spelling.
    """
    return row.get("cost_usd") if "cost_usd" in row else row.get("cost")


def _receipt_route(receipt: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The route one attempt's own receipt names, in the usage projection's vocabulary.

    A ledger row names its model ``model``; the fact ``ReviewAttemptCosts.observe`` accounted
    keeps its reply's own ``resolved_model``. Both keys are always stated, and ``None`` is
    this attempt's route explicitly absent (an unread receipt names none): the usage emitter
    keeps that unknown instead of the seat's configured model, the reply's route or another
    attempt's.
    """
    row = receipt or {}
    model = row.get("model") if "model" in row else row.get("resolved_model")
    return {"resolved_model": str(model) if model else None,
            "provider": str(row["provider"]) if row.get("provider") else None}


def _unsent_states() -> frozenset:
    """The ledger's own states of a hold that never left the host (reserved, released)."""
    from ouroboros.usage_accounting import PHYSICAL_ATTEMPT_STATES, POSITIVE_PHYSICAL_ATTEMPT_STATES

    return PHYSICAL_ATTEMPT_STATES - POSITIVE_PHYSICAL_ATTEMPT_STATES


def _proven_unsent(receipt: Dict[str, Any], attempt_id: str) -> bool:
    """An unsent hold or exact host veto is not a generation, even if the release is still owed."""
    return receipt.get("state") in _unsent_states() or host_refused_create(receipt, attempt_id)


def any_send_went(rows: Dict[str, Optional[Dict[str, Any]]]) -> bool:
    """Whether the rows ``observe_failed_review_send`` read prove that one of the call's attempts went out, the last one
    or an earlier one. An unread row proves nothing."""
    from ouroboros.usage_accounting import POSITIVE_PHYSICAL_ATTEMPT_STATES

    return any(row and row.get("state") in POSITIVE_PHYSICAL_ATTEMPT_STATES and not _proven_unsent(row, attempt_id)
               for attempt_id, row in rows.items())


def _settled_receipt_price(receipt: Dict[str, Any]) -> Dict[str, Any]:
    """One read receipt row's price, in the usage projection's own vocabulary.

    Shared by a prior physical attempt's event and a failed send's event, so the two
    lanes cannot fork: a settled row states its exact cash (a reported zero included),
    any other read state states an explicit unknown, and an estimate keeps its mark.
    """
    cash = provider_cost_value(_receipt_cash(receipt)) if receipt.get("state") == "settled" else None
    return {"cost": cash,
            "cost_final": cash is not None and receipt.get("cost_final") is True
            and receipt.get("cost_partial") is not True,
            "cost_estimated": cash is not None and _review_receipt_estimated(receipt)}


def _settled_plan_work(row: Dict[str, Any]) -> bool:
    """A settled session or Claudexor call whose missing amount is plan work, as ``UsageStore.review_seat_costs`` says it."""
    return (row.get("state") == "settled" and row.get("settle_reason") != "abandoned" and _receipt_cash(row) is None
            and (row.get("provider") == "claudexor" or row.get("kind") == "subscription_session")
            and not (row.get("cost_unsettled") or row.get("credit_admissions")
                     or names_paid_service(row.get("attempt_execution"))))


def _review_receipt_estimated(row: Dict[str, Any]) -> bool:
    """For a priced row, keep an exact subtotal distinct from an estimate."""
    return row.get("cost_final") is not True and not (
        row.get("cost_partial") is True and row.get("cost_estimated") is False)


def observe_failed_review_send(observer: Any, exc: BaseException) -> Dict[str, Optional[Dict[str, Any]]]:
    """Emit the failed send's physical events; share the same read with its seat's money projection."""
    from ouroboros._usage_response import UnusableReplyError
    from ouroboros.usage_accounting import PHYSICAL_ATTEMPT_STATES, POSITIVE_PHYSICAL_ATTEMPT_STATES

    capture = getattr(exc, "physical_attempt_capture", None)
    attempt_ids = dict.fromkeys(str(value) for ids in (
        getattr(exc, "ledger_attempt_ids", None),
        exc.usage.get("ledger_attempt_ids") if isinstance(exc, UnusableReplyError) else None,
    ) for value in ids or () if value)
    capture_id = str(getattr(capture, "attempt_id", "") or "")
    if capture_id:
        attempt_ids[capture_id] = None
    rows = _review_attempt_rows(list(attempt_ids))
    capture_state = str(getattr(capture, "state", "") or "")
    local_refusal = captured_create_refusal(exc)
    any_read = any(row is not None for row in rows.values())
    for attempt_id, receipt in rows.items():
        row = receipt or {}
        state = str(row.get("state") or (capture_state if attempt_id == capture_id else ""))
        if attempt_id == capture_id and local_refusal and "physical_failure" not in row:
            row = rows[attempt_id] = {"provider": "claudexor", **row, "state": state,
                                    "physical_failure": {"stage": "raised_exception", **create_refusal_fields(exc, capture_id)}}
        if _proven_unsent(row, attempt_id):
            continue
        if state not in POSITIVE_PHYSICAL_ATTEMPT_STATES and not (
            not any_read and attempt_id != capture_id
        ):
            continue
        if attempt_id == capture_id:  # share this exact route with its event and seat, never with another id
            row = rows[attempt_id] = {**failure_fields(exc, capture_id), **row, "state": state, **{
                key: row.get(key) or getattr(capture, key, None) for key in ("model", "provider")}}
            if receipt is None and not _retained_included_failure(exc, row):
                row["cost_partial"] = True  # the capture alone does not report a bill or prove included use
        usage = {**_receipt_route(row), "ledger_attempt_ids": [attempt_id]}
        if receipt is not None:
            usage.update(_settled_receipt_price(receipt))
        observe_review_usage(observer, usage)
    # Preserve the physical fact, but never infer money from an unread row.
    if capture_state in PHYSICAL_ATTEMPT_STATES and capture_id and rows[capture_id] is None:
        rows[capture_id] = {"state": capture_state}
    return rows


def _retained_included_failure(error: BaseException, row: Dict[str, Any]) -> bool:
    """An exact settled engine reply may survive on the exception even when the ledger read is busy."""
    usage = getattr(error, "usage", None)
    cx = usage.get("claudexor") if isinstance(usage, dict) else None
    op = getattr(error, "operation_id", "")
    return (row.get("state") == "settled" and row.get("provider") == "claudexor"
            and bool(op) and isinstance(cx, dict) and cx.get("operation_id") == op
            and "cost" in usage and usage["cost"] is None
            and not any(usage.get(key) for key in ("cost_partial", "cost_invalid", "cost_estimated"))
            and not raw_fields(row, op))


class ReviewAttemptCosts:
    """Project an API review seat's settled spend once per physical id, not once per answer."""

    def __init__(self) -> None:
        self._observed: Dict[str, Optional[Dict[str, Any]]] = {}
        self._unread: dict[str, None] = {}
        self._returned_reply = False
        self._credit_selected = False
        self._last_failed_route: Optional[Dict[str, Any]] = None

    def observe(self, usage: Optional[Dict[str, Any]], observer: Any) -> None:
        from ouroboros.usage_accounting import POSITIVE_PHYSICAL_ATTEMPT_STATES, last_physical_attempt_capture

        self._returned_reply = True
        self._last_failed_route = None  # a subsequent returned reply supersedes an earlier transport failure
        reply = usage or {}
        ids = [str(value) for value in reply.get("ledger_attempt_ids") or () if value]
        for attempt_id in ids:
            if attempt_id not in self._observed:
                self._observed[attempt_id] = None
                self._unread[attempt_id] = None
        capture = last_physical_attempt_capture()
        if (ids and capture is not None and capture.attempt_id == ids[-1] and getattr(capture, "provider", None) == "claudexor"
                and capture.state in POSITIVE_PHYSICAL_ATTEMPT_STATES):
            self._credit_selected |= bool(raw_fields(reply, reply.get(OPERATION)))
        # Exact ordinary receipts already pass through settle_attempt. Read back only prices not
        # accounted for by that receipt (internal resends, nonfinal and unreadable settlement);
        # the accounted fact stays in this module's own row vocabulary, not the store's, and
        # keeps the route its own reply stated for an event a later reply may ask of it.
        if (ids and capture is not None and capture.attempt_id == ids[-1] and capture.state == "settled"
                and reply.get("cost_final") is True and not any(reply.get(key) for key in (
                    "cost_partial", "cost_estimated", "cost_invalid"))
                and (cash := provider_cost_value(reply.get("cost"))) is not None):
            self._observed[ids[-1]] = {"state": "settled", "cost": cash, "cost_final": True, **{
                key: reply[key] for key in ("resolved_model", "provider") if reply.get(key)}}
            self._unread.pop(ids[-1], None)
        # The events below price the earlier attempts from what this seat already recorded
        # or read once; the projection shares that same result instead of repeating it.
        for attempt_id, receipt in observe_review_usage(observer, usage, known=self._observed).items():
            self._observed[attempt_id] = receipt
            self._unread.pop(attempt_id, None)

    def failed(self, rows: Optional[Dict[str, Optional[Dict[str, Any]]]]) -> None:
        from ouroboros.usage_accounting import POSITIVE_PHYSICAL_ATTEMPT_STATES

        for attempt_id, row in (rows or {}).items():
            self._unread.pop(attempt_id, None)
            previous = self._observed.get(attempt_id)
            if not previous or (row is not None and not _settled_receipt_price(previous)["cost_final"]):
                self._observed[attempt_id] = row  # a late failure/gap cannot erase this attempt's exact price
            if row and row.get("state") in POSITIVE_PHYSICAL_ATTEMPT_STATES and not _proven_unsent(row, attempt_id):
                self._last_failed_route = _receipt_route(row)

    def project(self, usage: Dict[str, Any], *, failed: bool = False) -> Dict[str, Any]:
        from ouroboros._usage_money import amount, exact_money
        from ouroboros.usage_accounting import POSITIVE_PHYSICAL_ATTEMPT_STATES

        if not self._observed:
            return usage  # uninstrumented legacy replies keep their existing usage grammar
        self._observed.update(_review_attempt_rows(list(self._unread)))
        self._unread.clear()
        amounts = []
        states = set()
        partial = estimated = unsent = False
        credit_selected = self._credit_selected
        for attempt_id, receipt in self._observed.items():
            row = receipt or {}
            if _proven_unsent(row, attempt_id):
                unsent = True
                partial |= row.get("state") == "reserved"  # an ordinary open reservation still leaves a gap
                continue
            state = row.get("state")
            states.add(state)
            credit = (state in POSITIVE_PHYSICAL_ATTEMPT_STATES and row.get("provider") == "claudexor"
                      and bool(raw_fields(row, row.get(OPERATION))))
            credit_selected |= credit
            stated = _receipt_cash(row)
            cash = amount(stated) if state == "settled" else None
            # Keep the same non-cash case as UsageStore.review_seat_costs. A malformed stated amount,
            # an unpaid bill and an ordinary settled subscription without cash are different facts.
            included = _settled_plan_work(row) and not credit
            partial |= (row.get("settle_reason") == "abandoned" or row.get("cost_invalid") is True
                        or not included and (cash is None or row.get("cost_partial") is True))
            if cash is not None:
                amounts.append(cash)
                estimated |= _review_receipt_estimated(row)
        with exact_money():
            subtotal = float(sum(amounts)) if amounts else None
        projected = dict(usage)
        for key in HOST_USAGE_FIELDS:
            projected.pop(key, None)  # only the addressed attempt fold may attest a physical selection
        projected.pop("cost_invalid", None)  # the ledger, not the last reply's price, is the projection's source
        projected.update(ledger_attempt_ids=list(self._observed), cost=subtotal, cost_partial=partial,
                         cost_estimated=estimated, cost_final=subtotal is not None and not (partial or estimated))
        if credit_selected:
            projected["credit_selection_observed"] = True
        # Billing IDs can include holds that never left the host. Disambiguate only
        # those receipts; an ordinary returned reply keeps its existing projection.
        if unsent:
            projected["physical_dispatch_observed"] = self._returned_reply or bool(states & POSITIVE_PHYSICAL_ATTEMPT_STATES)
        if failed and self._last_failed_route is not None:
            projected.update(self._last_failed_route, physical_dispatch_observed=True)
        return projected
