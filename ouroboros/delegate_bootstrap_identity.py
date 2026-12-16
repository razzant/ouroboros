"""Durable identity and saved inputs of the work order's first assignment start."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ouroboros import delegate_custody as custody
from ouroboros.utils import atomic_write_json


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


def claim_initial_invocation(drive: Any, task_id: str, request: dict) -> dict:
    """Fence bootstrap and model-issued first Persistent starts under the actor lock before START_REQUESTED."""
    prior = read_identity(drive, task_id)
    if prior:
        return {"reason": "initial_start_already_claimed", "invocation_id": prior["invocation_id"],
                "detail": "The initial invocation already has custody; reconcile that identity."}
    row = {"schema": 1, "invocation_id": request["invocation_id"], **{key: request.get(key, "") for key in (
        "selected_subagent_id", "config_fingerprint", "work_order_fingerprint", "authority_fingerprint")}}
    path = _path(drive, task_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, row)
    return {}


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
        if not row:
            # Legacy and some model-issued assignment starts have no marker.
            # Independent starts and continuations can have the same fingerprint.
            from ouroboros.delegate_custody_current import task_snapshot

            view = task_snapshot(drive, task_id)
            candidates = [vars(run) for run in view["runs"].values()
                          if not run.review_owned and run.request_event.get("independent_start") is not True]
            candidates += [item for item in view["pending"] if item.get("independent_start") is not True
                           and not custody.review_owned_source(item.get("source"))]
            fingerprints = {str(value) for key in ("work_order_fingerprint", "legacy_work_order_fingerprint")
                            if (value := bootstrap.get(key))}
            row = next((item for item in candidates if item.get("invocation_id") and not item.get("continuation_of")
                        and str(item.get("work_order_fingerprint") or "") in fingerprints and all(
                            str(item.get(key) or "") == str(bootstrap.get(key) or "")
                            for key in ("selected_subagent_id", "config_fingerprint"))), {})
        if not row:
            return {}
        from ouroboros.delegate_accepted import saved_facts
        from ouroboros.delegate_invocation import snapshot
        from ouroboros.helper_receipt import recorded_start_metadata

        identity = str(row["invocation_id"])
        fate, runs = snapshot(drive, [identity])[identity]
        fate = fate or {}
        held = str(fate.get("run_id") or "") if fate.get("state") == "started" else ""
        bootstrap["initial_invocation_id"] = identity
        bootstrap["exact_start_pending"] = False
        return {"status": "initial_invocation_recorded", "invocation_id": identity,
                "invocation_state": str(fate.get("state") or "unknown"),
                "run_id": str(fate.get("run_id") or ""), "physical_start": "not_repeated",
                **({"retry_of": identity} if fate.get("state") == "pending" else {}),
                # An unbound start reports only its compact request metadata, never an accepted or observed mode.
                **(saved_facts(identity, runs.get(held), fate) if held else recorded_start_metadata(fate.get("request")))}
