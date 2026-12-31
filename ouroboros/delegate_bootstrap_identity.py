"""Durable identity and saved inputs of the work order's first assignment start."""
from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ouroboros import delegate_custody as custody
from ouroboros.utils import atomic_write_json

_BINDING = ("selected_subagent_id", "config_fingerprint", "work_order_fingerprint", "authority_fingerprint")


def assignment_inputs(saved: dict, options: dict) -> dict:
    """Defaults for the first start only; an explicit selection (including []) replaces that default."""
    from ouroboros.delegate_documents import first_start_selection

    inputs = first_start_selection(saved) if options.get("attachment_paths") is None else {}
    if options.get("attachment_import") is not None:  # keep the saved paths, not the saved import decision or key
        inputs.pop("attachment_import", None)
        inputs.pop("_document_intent", None)
    if options.get("input_files") is None and saved.get("prepared_input_files"):
        inputs["_prepared_inputs"] = list(saved["prepared_input_files"])
    return inputs


def _path(drive: Any, task_id: str) -> Path:
    return Path(drive) / "state" / "delegate_bootstrap" / f"{task_id}.json"


def read_identity(drive: Any, task_id: str) -> dict:
    try:
        row = json.loads(_path(drive, task_id).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(row, dict) or row.get("schema") != 1 or not row.get("invocation_id"):
        raise ValueError("initial invocation identity unreadable")
    return row


def assigned(identity: dict, task_id: str, request: Any) -> bool:
    """Whether the request starts the very assignment this saved identity opened, first or again."""
    return (isinstance(request, dict) and request.get("task_id") == task_id
            and not request.get("continuation_of") and request.get("independent_start") is not True
            and not custody.review_owned_source(request.get("source"))
            and all(request.get(key) == identity.get(key) for key in _BINDING))


def identifies(identity: dict, task_id: str, request: Any) -> bool:
    """Whether this saved identity is the request's own: the work order's first start, no other start of its task."""
    return assigned(identity, task_id, request) and request.get("invocation_id") == identity["invocation_id"]


def _assignment_refusal(task_id: str, identity: dict, fate: dict, runs: dict) -> dict:
    from ouroboros.delegate_engine_claims import recorded_run_refusal

    return recorded_run_refusal(fate) if not runs and identifies(identity, task_id, fate.get("request")) else {}


def _assignment_invocation(drive: Any, task_id: str, assignment: dict, *, exclude: str = "",
                           recorded_fingerprint: str = "") -> dict:
    """Find an accepted or pending start of this assignment, not another job with the same text."""
    from ouroboros.delegate_custody_current import task_snapshot

    fingerprints = {value for value in (recorded_fingerprint, assignment.get("work_order_fingerprint"),
                                       assignment.get("legacy_work_order_fingerprint")) if value}
    if not fingerprints:
        return {}
    view = task_snapshot(drive, task_id)
    candidates = [vars(run) for run in view["runs"].values()
                  if not run.review_owned and run.request_event.get("independent_start") is not True]
    candidates += [item for item in view["pending"] if item.get("independent_start") is not True
                   and not custody.review_owned_source(item.get("source"))]
    return next((item for item in candidates if item.get("invocation_id") and item["invocation_id"] != exclude
                 and not item.get("continuation_of") and item.get("work_order_fingerprint") in fingerprints
                 and all(str(item.get(key) or "") == str(assignment.get(key) or "")
                         for key in ("selected_subagent_id", "config_fingerprint"))), {})


def claim_initial_invocation(drive: Any, task_id: str, request: dict, *, after_refusal: str = "",
                             assignment: dict | None = None) -> dict:
    """Compare and replace a refused initial pointer only for the explicit start that read it, under the actor lock."""
    prior = read_identity(drive, task_id)
    if after_refusal and not prior:
        return {"reason": "initial_invocation_unknown", "detail": "The initial invocation is missing; reconcile custody."}
    if prior:
        current = prior["invocation_id"]
        if not (after_refusal and current == after_refusal and current != request["invocation_id"]):
            return {"reason": "initial_start_already_claimed", "invocation_id": current,
                    "detail": "The initial invocation already has custody; reconcile that identity."}
        from ouroboros.delegate_invocation import snapshot

        fate, runs = snapshot(drive, [current])[current]
        if not _assignment_refusal(task_id, prior, fate or {}, runs):
            return {"reason": "initial_invocation_unknown", "invocation_id": current,
                    "detail": "The recorded refusal no longer proves no start; reconcile custody."}
        if other := _assignment_invocation(drive, task_id, assignment or request, exclude=current,
                                           recorded_fingerprint=prior.get("work_order_fingerprint", "")):
            return {"reason": "initial_start_already_claimed", "invocation_id": other["invocation_id"],
                    "detail": "Another start of this assignment already has custody; reconcile it or start without the saved defaults."}
    row = {"schema": 1, "invocation_id": request["invocation_id"], **{key: request.get(key, "") for key in _BINDING}}
    path = _path(drive, task_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, row)
    return {}


def record_initial_start(drive: Any, task_id: str, request: dict, *, after_refusal: str,
                         assignment: dict | None) -> tuple[bool, dict]:
    """Fence both writes with the caller's actor lock; undo a replacement only on proven nonpublication."""
    prior = read_identity(drive, task_id) if after_refusal else {}
    if refusal := claim_initial_invocation(drive, task_id, request, after_refusal=after_refusal, assignment=assignment):
        return False, refusal
    if not prior:
        return custody.record_start_requested(drive, **request), {}

    may_have_written = False

    @contextmanager
    def request_write_scope():
        nonlocal may_have_written
        earlier = may_have_written
        may_have_written = True  # A false return or lost acknowledgment can follow a commit.

        def unwritten():
            nonlocal may_have_written
            may_have_written = earlier

        yield unwritten

    try:
        return custody.record_start_requested(drive, request_write_scope=request_write_scope, **request), {}
    finally:
        if not may_have_written:
            atomic_write_json(_path(drive, task_id), prior)


def initial_receipt(ctx: Any, bootstrap: dict) -> dict:
    """A restart observes a claimed bootstrap; it never creates or replays a POST. Its invocation's state, run and
    what is saved of that run's start (``delegate_accepted.saved_facts``) come from one read of the invocation's
    metadata (``delegate_invocation.snapshot``), never its request body."""
    try:
        drive, task_id = custody.custody_root(ctx), str(ctx.task_id)
    except AttributeError:
        return {}  # a context without a data root has no durable custody to observe
    with custody.actor_decision_lock(drive, task_id):
        if custody.custody_log_unreadable(drive):
            raise ValueError("bootstrap custody unreadable")
        row = read_identity(drive, task_id)
        marked = bool(row)
        if not row:
            # Legacy and some model-issued assignment starts have no marker.
            row = _assignment_invocation(drive, task_id, bootstrap)
        if not row:
            return {}
        from ouroboros.delegate_accepted import saved_facts
        from ouroboros.delegate_invocation import snapshot
        from ouroboros.helper_receipt import recorded_start_metadata

        identity = str(row["invocation_id"])
        fate, runs = snapshot(drive, [identity])[identity]
        fate = fate or {}
        refusal = _assignment_refusal(task_id, row, fate, runs) if marked else {}
        # Keep the addressed refusal as evidence, separate from eligibility to reuse the assignment inputs.
        other = _assignment_invocation(drive, task_id, bootstrap, exclude=identity,
                                       recorded_fingerprint=row.get("work_order_fingerprint", "")) if refusal else {}
        bootstrap["assignment_inputs_held_by"] = other.get("invocation_id", "")
        held = str(fate.get("run_id") or "") if fate.get("state") == "started" else ""
        bootstrap["initial_invocation_id"] = identity
        bootstrap["exact_start_pending"] = False
        return {"status": "initial_invocation_recorded", "invocation_id": identity,
                "invocation_state": str(fate.get("state") or "unknown"),
                "run_id": str(fate.get("run_id") or ""), "physical_start": "not_repeated",
                **({"retry_of": identity} if fate.get("state") == "pending" else {}),
                **({"claim_resolution": refusal} if refusal else {}),
                # An unbound start reports only its compact request metadata, never an accepted or observed mode.
                **(saved_facts(identity, runs.get(held), fate) if held else recorded_start_metadata(fate.get("request")))}
