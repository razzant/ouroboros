#!/usr/bin/env python3
"""Inspect selected physical attempts; explicitly fetch and/or apply exact prices.

Source invocation: python scripts/reconcile_openrouter_cost.py --attempt-id ID
Repeat --attempt-id to select more rows. --fetch permits one bounded metadata GET
per distinct ID with no retained price; --apply separately permits accounting.
Neither flag implies the other. No flags means no network or monetary writes.
Legacy endpoint confirmation only applies with --fetch and one --attempt-id.
An existing usage.sqlite is required; this command never scans or imports history.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _saved_settings() -> dict:
    """One verified document with its launch inputs and list choices, without mirrors or migrations."""
    from ouroboros import config
    from ouroboros.settings_integrity import process_settings_environ, read_settings_json_strict, settings_read_environ

    raw = read_settings_json_strict(config.SETTINGS_PATH, behind_writer=True)
    with settings_read_environ(process_settings_environ()):
        return config.settings_of_document(raw, present=raw is not None)


def _target(settings: dict) -> dict:
    """The built-in OpenRouter connection's target."""
    from ouroboros.llm_routing import resolve_target

    return resolve_target("openrouter::", settings)


def _target_for(row: dict) -> dict:
    """Select the saved matching key and route; a legacy route must be unambiguous."""
    from ouroboros import openrouter_cost as cost
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.llm_routing import resolve_target
    from ouroboros.provider_connections import connection_routes, connection_rows, find_row
    from ouroboros.provider_models import CONNECTIONS_KEY

    settings = _saved_settings()
    try:
        builtin = _target(settings)
    except ConnectionUnavailable:  # the owner turned the built-in key off: keyless, so its GET is never sent
        builtin = {"provider": "openrouter", "base_url": "", "api_key": ""}
    binding = cost.generation_binding(row) or {}
    wanted = {key: binding.get(key) for key in ("endpoint", "credential_sha256")}
    legacy = bool(binding) and not binding["endpoint"].endswith("/")
    candidates = {}

    def bought_with(target: dict, saved: object) -> dict | None:
        """``target`` when its key bought the row. An older receipt fingerprinted that key as it was saved."""
        spellings = [target]
        key = target["api_key"]
        if key and isinstance(saved, str) and saved != key and saved.strip() == key:
            spellings.append({**target, "api_key": saved})
        for spelled in spellings:
            if cost.binding_for_target(spelled) == wanted:
                return spelled
            if legacy and (recipient := cost.legacy_lookup_recipient(row, spelled)):
                candidates[recipient] = spelled
        return None

    if found := bought_with(builtin, settings.get("OPENROUTER_API_KEY")):
        return found
    rows = connection_rows(settings.get(CONNECTIONS_KEY))
    for route in connection_routes(rows):
        if route.kind != "openrouter" or not route.connection:
            continue
        try:
            target = resolve_target(f"openrouter@{route.connection}::", settings)
        except ConnectionUnavailable:
            continue  # A turned-off or unknown key stays unsent.
        if target["connection"] != route.connection:
            continue
        added = find_row(rows, route.kind, route.connection)
        if found := bought_with(target, added.get("api_key")):
            return found
    if legacy:
        return next(iter(candidates.values())) if len(candidates) == 1 else {}
    return builtin


def _custody(root: Path, row: dict) -> str | None:
    """Reuse maintenance's owner/review/post-work limits, never reopen an answer."""
    from ouroboros.post_task_checkpoint import post_task_synthesis_is_open
    from ouroboros.review_operation import task_has_live_review_operation
    from ouroboros.task_status import SETTLED_STATUSES, task_has_live_queue_ownership
    from supervisor import queue
    from supervisor.task_ownership import TaskOwnershipRead

    task_id = str(row.get("task_id") or "")
    if row.get("non_task_operation") is True:
        # Review attribution survives completion. Only an actual operation
        # still holding custody prevents a price-only correction, including
        # one whose author has already published a terminal task result.
        # system:<source> names an accounting scope, not a task-result ID;
        # the real probe producer deliberately uses it without a task owner.
        if task_id and not task_id.startswith("system:") and task_has_live_review_operation(root, task_id):
            return "review_unsettled"
        return None if row.get("state") in {"settled", "unresolved"} else "physical_owner_unsettled"
    if not task_id:
        return "owner_unavailable"
    reads = TaskOwnershipRead(root)
    task = reads.load(task_id)
    if task.get("status") not in SETTLED_STATUSES:
        return "owner_unsettled"
    if queue.INITIALIZED and Path(queue.DRIVE_ROOT).resolve() == root:
        live = queue.task_has_live_ownership(task_id, ownership=reads)
    else:
        # A standalone command has no supervisor maps. Read the selected
        # root's current snapshot; missing/stale observations retain custody.
        # Every live focus, a direct turn included, is a row of that snapshot (the retired direct-roots
        # fragment is read by nothing). Absence cannot prove all live stacks ended, nor prevent later admission.
        live = (task_has_live_queue_ownership(root, task_id)
                or task_has_live_review_operation(root, task_id, result_loader=reads.load))
    if live or not reads.unchanged((task_id,)):
        return "owner_unsettled"
    if post_task_synthesis_is_open((task.get("root_phase_checkpoint") or {}).get("post_task_synthesis")):
        return "post_task_work_open"
    return None


def reconcile_selected(root: Path, attempt_ids: list[str], *, fetch: bool = False, apply: bool = False,
                       confirmed_legacy_recipient: str | None = None) -> list[dict]:
    """Addressed inspect → retained source → optional GET → optional CAS application."""
    from ouroboros import openrouter_cost as cost, usage_store

    single = len(attempt_ids) == 1
    if confirmed_legacy_recipient is not None and (not single or not fetch):
        raise ValueError("legacy_confirmation_requires_one_attempt_and_fetch")
    root = root.resolve()
    outcomes = []
    for attempt_id in dict.fromkeys(attempt_ids):
        outcome = {"attempt_id": attempt_id}
        try:
            if not (root / usage_store.STORE_REL).is_file():
                outcomes.append({**outcome, "status": "store_unavailable"})
                continue
            # Even if another process exports/removes the store after the
            # existence check, inspection must never initialize/import history.
            with usage_store.hold(root, write=False, migrate=False) as txn:
                row = txn.attempt(attempt_id)
            if row is None:
                outcomes.append({**outcome, "status": "attempt_not_found"})
                continue
            outcome.update(state=row["state"], cost_usd=row.get("cost_usd"),
                           cost_final=row.get("cost_final"), revision=row["revision"])
            if row.get("provider") != "openrouter" or row.get("kind", "attempt") != "attempt":
                outcomes.append({**outcome, "status": "ineligible"})
                continue
            receipt = cost.read_retained_receipt(root, row)
            outcome["receipt_available"] = receipt is not None
            binding = cost.generation_binding(row)
            legacy = bool(binding) and not binding["endpoint"].endswith("/")
            eligible = row["state"] in {"dispatched", "unresolved", "settled"}
            if not fetch and not apply:
                if single and legacy and receipt is None and row.get("cost_final") is not True and eligible:
                    if not _custody(root, row) and (recipient := cost.legacy_lookup_recipient(row, _target_for(row))):
                        outcome["legacy_endpoint_candidate"] = recipient
                outcomes.append({**outcome, "status": "inspect", "binding_available": binding is not None,
                                 "receipt_cost_usd": receipt.get("cost_usd") if receipt else None})
                continue
            blocked = _custody(root, row)
            if blocked:
                outcomes.append({**outcome, "status": blocked})
                continue
            if not eligible:
                outcomes.append({**outcome, "status": "ineligible"})
                continue
            if receipt is None and fetch:
                if row.get("cost_final") is True:
                    outcomes.append({**outcome, "status": "already_final"})
                    continue
                if legacy and not single:
                    outcomes.append({**outcome, "status": "legacy_endpoint_unverified"})
                    continue
                receipt = cost.fetch_generation_receipt(root, row, _target_for(row),
                                                        confirmed_legacy_recipient=confirmed_legacy_recipient)
            if receipt is None:
                outcomes.append({**outcome, "status": "receipt_unavailable"})
                continue
            if receipt.get("status") != "price":
                outcomes.append({**outcome, **{key: receipt[key] for key in (
                    "status", "status_code", "retry_after", "legacy_endpoint_candidate") if key in receipt}})
                continue
            outcome.update(receipt_available=True, receipt_cost_usd=receipt["cost_usd"])
            if apply:
                # Reobserve owner custody after network I/O; monetary races are
                # decided separately under the accounting owner's row revision.
                blocked = _custody(root, row)
                result = ({"status": blocked} if blocked else cost.apply_retained_receipt(
                    root, attempt_id, receipt, expected_revision=row["revision"]))
                outcome["status"] = result["status"]
                if result.get("reason"):
                    outcome["reason"] = result["reason"]
                if result.get("row") is not None:
                    outcome["previous_cost_usd"] = outcome["cost_usd"]
                    outcome["previous_state"] = outcome["state"]
                    outcome.update({key: result["row"].get(key) for key in ("state", "cost_usd", "cost_final", "revision")})
            else:
                outcome["status"] = "retained"
            outcomes.append(outcome)
        except Exception as exc:
            # Do not print provider bodies, keys, or exception strings containing them.
            outcomes.append({**outcome, "status": "error", "error_type": type(exc).__name__})
    return outcomes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt-id", action="append", required=True, help="exact physical attempt; repeatable")
    parser.add_argument("--data-root", type=Path, help="existing data root; defaults to OUROBOROS_DATA_DIR")
    parser.add_argument("--fetch", action="store_true", help="permit one bounded generation GET per selected ID")
    parser.add_argument("--apply", action="store_true", help="apply retained exact receipts through accounting")
    parser.add_argument("--confirm-legacy-endpoint", action="append", metavar="URL",
                        help="confirm the exact previewed legacy GET address for a single attempt with --fetch")
    args = parser.parse_args(argv)
    confirmation = args.confirm_legacy_endpoint
    if confirmation is not None and (len(confirmation) != 1 or len(args.attempt_id) != 1 or not args.fetch):
        parser.error("--confirm-legacy-endpoint must be supplied once with one --attempt-id and --fetch")
    from ouroboros import config

    outcomes = reconcile_selected(args.data_root or config.DATA_DIR, args.attempt_id, fetch=args.fetch, apply=args.apply,
                                  confirmed_legacy_recipient=confirmation[0] if confirmation else None)
    print(json.dumps({"fetch": args.fetch, "apply": args.apply, "outcomes": outcomes}, sort_keys=True))
    return 0 if all(row["status"] in {"inspect", "retained", "applied", "duplicate", "already_final"}
                    for row in outcomes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
