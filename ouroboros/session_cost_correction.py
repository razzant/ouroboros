"""Correct named sessions that were booked at an engine estimate, and restate stored reports of a booked session.

The only edit of settled session money (docs/USAGE_STORE.md §9): an estimate becomes unknown, never another amount.
The caller names every row; nothing here searches for rows, opens an engine or rewrites custody.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
from decimal import Decimal
from typing import Any, Dict, List, Mapping, Optional

from ouroboros._usage_money import amount, exact_money, render_cash
from ouroboros.usage_ledger import (
    _SHA256_RE, UsageAccountingError, UsageExportInProgress, corrected_session_row, estimate_correction_refusal,
)
from ouroboros.utils import utc_now_iso

_ROW_TEXTS = ("attempt_id", "run_id", "task_id", "expected_ts_last")
_REPORTED = ("subscription_cost_usd", "subscription_cost_estimated", "subscription_cost_partial", "subscription_cost_unread")


def _listed(value: Any) -> Optional[Decimal]:
    return amount(value) if isinstance(value, (str, int, Decimal)) and not isinstance(value, bool) else None


def _manifest(raw: bytes, expected_count: int) -> tuple[List[Dict[str, Any]], Dict[str, Any], str]:
    """The listed rows, what every correction records of the list, and why the list itself is refused."""
    from ouroboros.delegate_custody_usage import session_attempt_id

    try:
        manifest = json.loads(raw, parse_float=Decimal)
    except ValueError:
        return [], {}, "manifest_unreadable"
    rows = manifest.get("rows") if isinstance(manifest, dict) else None
    if not isinstance(rows, list) or not rows or not all(isinstance(row, dict) for row in rows):
        return [], {}, "manifest_unreadable"
    choice = manifest.get("owner_choice")
    if not isinstance(choice, str) or not choice.strip():
        return [], {}, "owner_choice_missing"
    if len(rows) != expected_count:
        return [], {}, "count_mismatch"
    for row in rows:
        source = row.get("evidence")
        if (not all(isinstance(row.get(key), str) and row[key] for key in _ROW_TEXTS)
                or type(row.get("expected_revision")) is not int or not _listed(row.get("original_cost_usd"))
                or not isinstance(source, dict) or not isinstance(source.get("path"), str) or not source["path"]
                or not _SHA256_RE.fullmatch(str(source.get("sha256") or ""))):
            return [], {}, "manifest_row_invalid"
        if row.get("corrected_cost_usd", 0) is not None or row.get("cost_final") is not False:
            return [], {}, "only_unknown_is_allowed"
        if row["attempt_id"] != session_attempt_id(row["run_id"]):
            return [], {}, "run_mismatch"
    if len({row["attempt_id"] for row in rows}) != len(rows):
        return [], {}, "duplicate_row"
    with exact_money():
        total = sum(_listed(row["original_cost_usd"]) for row in rows)
    if total != _listed(manifest.get("total_original_cost_usd")):
        return [], {}, "total_mismatch"
    return rows, {"owner_choice": choice, "manifest_sha256": hashlib.sha256(raw).hexdigest()}, ""


def _judge(listed: Mapping[str, Any], row: Optional[Mapping[str, Any]]) -> tuple[str, str]:
    """One listed row against its ledger row: ``would_apply``, ``already_applied`` or ``refused`` with the reason."""
    if row is None:
        return "refused", "row_missing"
    applied = row.get("cost_correction")
    before = applied["original"] if applied else row
    refusal = "" if applied else estimate_correction_refusal(row)
    for reason, differs in (
            (refusal, bool(refusal)),
            ("run_mismatch", row.get("session_id_sha256") != hashlib.sha256(listed["run_id"].encode()).hexdigest()),
            ("task_mismatch", row.get("task_id") != listed["task_id"]),
            ("amount_mismatch", amount(before.get("cost_usd")) != _listed(listed["original_cost_usd"])),
            ("revision_mismatch", before.get("revision") != listed["expected_revision"]),
            ("time_mismatch", row.get("ts") != listed["expected_ts_last"]),
            ("evidence_mismatch", bool(applied) and applied["evidence"] != listed["evidence"])):
        if differs:
            return "refused", reason
    return ("already_applied" if applied else "would_apply"), ""


def correct_estimated_sessions(root: pathlib.Path | str, manifest: bytes, *, expected_count: int,
                               apply: bool = False) -> Dict[str, Any]:
    """Make the listed estimates unknown in one transaction, or change nothing.

    Every row, the count and the exact total are judged before the first write; one refusal, or a list only partly
    applied or already applied from another list, refuses it whole. An exception leaves the transaction and nothing is written."""
    from ouroboros import usage_store

    listed, record, refusal = _manifest(manifest, expected_count)
    if not refusal and not (pathlib.Path(root) / usage_store.STORE_REL).is_file():
        refusal = "usage_store_missing"
    if refusal:
        return {"status": "refused", "reason": refusal, "rows": []}
    try:
        return _correct(root, listed, record, apply)
    except UsageExportInProgress:
        return {"status": "refused", "reason": "usage_export_in_progress", "rows": []}


def _whole_ledger(view: Any) -> Dict[str, Any]:
    """All the money of the ledger, whatever limit is in force: a correction reaches sessions of any month."""
    return render_cash(view.bucket("global").cash)


def _correct(root: pathlib.Path | str, listed: List[Dict[str, Any]], record: Dict[str, Any], apply: bool) -> Dict[str, Any]:
    from ouroboros import usage_store
    from ouroboros.usage_admission import row_accounting_stash

    with usage_store.hold(root, write=apply, migrate=False, inspect_only=not apply) as view:
        current = {row["attempt_id"]: view.attempt(row["attempt_id"]) for row in listed}
        rows = []
        for row in listed:
            status, reason = _judge(row, current[row["attempt_id"]])
            rows.append({"attempt_id": row["attempt_id"], "status": status, **({"reason": reason} if reason else {})})
        found = {row["status"] for row in rows}
        result = {"status": found.pop() if len(found) == 1 else "refused", "rows": rows, "ledger": _whole_ledger(view)}
        if result["status"] == "refused":
            result["reason"] = "row_refused" if any("reason" in row for row in rows) else "partly_applied"
        elif result["status"] == "already_applied" and any(
                row["cost_correction"]["manifest_sha256"] != record["manifest_sha256"] for row in current.values()):
            result.update(status="refused", reason="applied_from_another_list")  # not a repeat: another choice or list
        if not apply or result["status"] != "would_apply":
            return result
        record["corrected_at"] = utc_now_iso()
        for row in listed:
            previous = current[row["attempt_id"]]
            view.write(corrected_session_row(previous, {**record, "evidence": row["evidence"]}), previous)
        for previous in current.values():
            row_accounting_stash(view, previous)()
        return {**result, "status": "applied", "rows": [{**row, "status": "applied"} for row in rows],
                "ledger_before": result["ledger"], "ledger": _whole_ledger(view)}


def _restated(result: Mapping[str, Any], evidence: Mapping[str, Any], costs: Mapping[str, Any]) -> Dict[str, Any]:
    """The stored fields of ``result`` that state another cost than the ledger does; empty when none does."""
    from ouroboros.owner_stop_receipt import FIELD, restate_run_costs

    fields: Dict[str, Any] = {}
    envelope = result.get("subagent_envelope")
    stored = envelope.get("execution_evidence") if isinstance(envelope, Mapping) else None
    if isinstance(stored, Mapping) and evidence and any(stored.get(key) != evidence.get(key) for key in _REPORTED):
        fields["subagent_envelope"] = {**envelope, "execution_evidence": {
            **{key: value for key, value in stored.items() if key not in _REPORTED},
            **{key: evidence[key] for key in _REPORTED if key in evidence}}}
    audit = result.get("delegate_terminal_reconciliation")
    if isinstance(audit, Mapping) and (receipt := restate_run_costs(audit.get(FIELD), costs)) != audit.get(FIELD):
        fields["delegate_terminal_reconciliation"] = {**audit, FIELD: receipt}
    return fields


def restate_stored_session_costs(root: Any, task_id: str, current: Optional[Mapping[str, Any]] = None) -> bool:
    """Bring a settled result's own copies of booked session costs to the ledger rows; False while those are unread.

    A result keeps two: its delegated-execution evidence and, on a root, Wrap up's receipt."""
    from ouroboros.delegate_custody_current import runs as custody_runs
    from ouroboros.delegate_custody_usage import stated_session_costs
    from ouroboros.delegate_evidence import task_execution_evidence
    from ouroboros.owner_stop_receipt import FIELD, booked_run_ids
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.task_status import SETTLED_STATUSES

    if current is None:
        current = load_task_result(root, task_id, strict=True) or {}
    envelope, audit = current.get("subagent_envelope"), current.get("delegate_terminal_reconciliation")
    stored = envelope.get("execution_evidence") if isinstance(envelope, Mapping) else None
    evidence: Dict[str, Any] = {}
    if isinstance(stored, Mapping) and stored.get("delegated_runs_settled"):
        evidence = task_execution_evidence(root, task_id, report_store_failure=True)
        if evidence.get("subscription_cost_unread"):
            return False
    runs = booked_run_ids(audit.get(FIELD)) if isinstance(audit, Mapping) else []
    costs = stated_session_costs(root, custody_runs(
        root, "run_id IN (SELECT value FROM json_each(?))", (json.dumps(runs),)).values()) if runs else {}
    if any(cost.get("cost_unread") for cost in costs.values()):
        return False
    if not _restated(current, evidence, costs):
        return True

    def project(latest: Dict[str, Any], _patch: Dict[str, Any]) -> Dict[str, Any]:
        if latest.get("status") not in SETTLED_STATUSES:
            raise UsageAccountingError("session cost restatement lost terminal task ownership")
        return {"status": latest["status"], **_restated(latest, evidence, costs)}

    write_task_result(root, task_id, current["status"], strict_existing_dict=True, _field_projector=project)
    return True
