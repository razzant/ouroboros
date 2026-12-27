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
# A stored copy of these changes with a cost debt or while it says it is unread, never otherwise.
_REPORTED = ("subscription_cost_usd", "subscription_cost_estimated", "subscription_cost_partial", "subscription_cost_unread")
_COUNTED = "delegated_runs_settled"  # moves only with the cost read for it: another count is a settlement nobody read


def _stored_evidence(result: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
    envelope = result.get("subagent_envelope")
    stored = envelope.get("execution_evidence") if isinstance(envelope, Mapping) else None
    return stored if isinstance(stored, Mapping) else None


def _cost_of(evidence: Mapping[str, Any]) -> Dict[str, Any]:
    return {key: evidence[key] for key in _REPORTED if key in evidence}


def _reading_of(evidence: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """The cost EVIDENCE states and the settled runs it was read for."""
    return {**_cost_of(evidence), _COUNTED: evidence.get(_COUNTED) or 0} if evidence is not None else {_COUNTED: 0}


def _with_reading_of(evidence: Mapping[str, Any], other: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    return {**{key: value for key, value in evidence.items() if key not in _REPORTED}, **_reading_of(other)}


def awaits_cost_reading(result: Mapping[str, Any]) -> bool:
    """Whether a terminal RESULT says its cost is unread: the receipt that brings the next refresh must stay."""
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES

    return result.get("status") in _TRULY_TERMINAL_STATUSES and bool(
        (_stored_evidence(result) or {}).get("subscription_cost_unread"))


def refreshed_evidence(root: Any, task_id: str, result: Mapping[str, Any], debt: str, *,
                       report_store_failure: bool = False) -> tuple[Dict[str, Any], Any]:
    """What an evidence refresh may write over RESULT, and the field projector of that write.

    DEBT is what became of the task's cost debt. ``none``: RESULT's own cost stays, a corrected ``None`` included, and
    no ledger is read unless it says unread, counts other settled runs than custody, or is still due its first evidence
    block: no payment stated that settlement (an import, an earlier release). ``owed``: its cost and settled count stay
    for the payment to restate; an unread ledger still says so. ``paid``: the ledger answers. A reading restated while
    the refresh ran is a later one, a correction's included, and stays too; one that says unread or counts fewer runs
    takes the refresh's, if the refresh read the ledger. One that counts more runs than the refresh saw in custody
    keeps its whole block: the refresh's other counters and substrate are the older ones."""
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_terminal import _stored_evidence_stale
    from ouroboros.task_results import load_task_result

    seen = load_task_result(root, task_id) or {} if debt == "paid" else result
    stored = _stored_evidence(seen)
    before = _reading_of(stored)
    read = debt == "paid" or (debt == "none" and bool(before.get("subscription_cost_unread")))

    def evidence(kept: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
        return custody.task_execution_evidence(root, task_id, report_store_failure=report_store_failure, kept_cost=kept)

    live = evidence(_cost_of(before) if debt == "none" and not read else None)
    if debt == "none" and not read and (
            _stored_evidence_stale(result, live) if stored is None else live[_COUNTED] != before[_COUNTED]):
        live, read = evidence(None), True
    observed = live[_COUNTED]  # custody's own count; an owed cost puts the stored one in its place below
    if debt == "owed" and not live.get("subscription_cost_unread"):
        live = _with_reading_of(live, stored)

    def project(latest: Mapping[str, Any], patch: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        stated, envelope = _stored_evidence(latest), patch["subagent_envelope"]
        reading = _reading_of(stated)
        if reading != before and reading[_COUNTED] > observed:
            return None
        if reading == before or (read and (
                reading.get("subscription_cost_unread") or live[_COUNTED] > reading[_COUNTED])):  # settlements only add up
            return patch
        return {**patch, "subagent_envelope": {
            **envelope, "execution_evidence": _with_reading_of(envelope["execution_evidence"], stated)}}

    return live, project


def _state_first_evidence(root: Any, task_id: str, result: Mapping[str, Any]) -> bool:
    """State the first evidence block a terminal RESULT is still due; False while its money may not be acknowledged.

    A payment has no copy to restate then, yet another writer may hold the block from an earlier ledger reading. With
    this one in place first, that writer finds a cost stated since and leaves it. False too, and nothing is written,
    when a block landed after RESULT was read: it may be the earlier reading, a copy the next payment restates."""
    from ouroboros.delegate_terminal import _rewrite_execution_evidence, _stored_evidence_stale
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES

    status = result.get("status")
    if (_stored_evidence(result) is not None or not result.get("actual_substrate")  # without one no block is ever due
            or status not in _TRULY_TERMINAL_STATUSES):  # a refresh states no cost on an interrupted attempt
        return True
    live, projected = refreshed_evidence(root, task_id, result, "none", report_store_failure=True)
    if live.get("evidence_read_failed") or live.get("subscription_cost_unread"):
        return False
    if not _stored_evidence_stale(result, live):
        return True
    stated = False

    def project(latest: Mapping[str, Any], patch: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        nonlocal stated
        stated = _stored_evidence(latest) is None and latest.get("status") == status
        return projected(latest, patch) if stated else None

    _rewrite_execution_evidence(root, task_id, result, live, project)
    return stated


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
    stored = _stored_evidence(result)
    if stored is not None and evidence and any(stored.get(key) != evidence.get(key) for key in (*_REPORTED, _COUNTED)):
        fields["subagent_envelope"] = {
            **result["subagent_envelope"], "execution_evidence": _with_reading_of(stored, evidence)}
    audit = result.get("delegate_terminal_reconciliation")
    if isinstance(audit, Mapping) and (receipt := restate_run_costs(audit.get(FIELD), costs)) != audit.get(FIELD):
        fields["delegate_terminal_reconciliation"] = {**audit, FIELD: receipt}
    return fields


def restate_stored_session_costs(root: Any, task_id: str, current: Optional[Mapping[str, Any]] = None) -> bool:
    """Bring a settled result's own copies of booked session costs to the ledger rows; False while those are unread.

    A result keeps two: its delegated-execution evidence and, on a root, Wrap up's receipt. False too, and nothing
    is written, when another writer restated either after CURRENT was read: a correction may be newer than this reading.
    Both payers, the ledger's cost pass and the custody refresh, acknowledge only a True: a first block still due is
    stated here before either does, for afterwards no debt is left to correct an earlier reading that lands late."""
    from ouroboros.delegate_custody_current import runs as custody_runs
    from ouroboros.delegate_custody_usage import stated_session_costs
    from ouroboros.delegate_evidence import task_execution_evidence
    from ouroboros.owner_stop_receipt import FIELD, booked_run_ids
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.task_status import SETTLED_STATUSES

    if current is None:
        current = load_task_result(root, task_id, strict=True) or {}
    stored, audit = _stored_evidence(current), current.get("delegate_terminal_reconciliation")
    evidence: Dict[str, Any] = {}
    if stored is not None:
        evidence = task_execution_evidence(root, task_id, report_store_failure=True)
        if evidence.get("subscription_cost_unread"):
            return False
        # A copy that counts no settled run yet takes the cost as well: paying the debt ends every later ledger read.
        if not (evidence[_COUNTED] or stored.get(_COUNTED)):
            evidence = {}
    runs = booked_run_ids(audit.get(FIELD)) if isinstance(audit, Mapping) else []
    costs = stated_session_costs(root, custody_runs(
        root, "run_id IN (SELECT value FROM json_each(?))", (json.dumps(runs),)).values()) if runs else {}
    if any(cost.get("cost_unread") for cost in costs.values()):
        return False
    if not _restated(current, evidence, costs):
        return _state_first_evidence(root, task_id, current)

    def copies(result: Mapping[str, Any]) -> tuple:
        receipt = result.get("delegate_terminal_reconciliation")
        return _reading_of(_stored_evidence(result)), receipt.get(FIELD) if isinstance(receipt, Mapping) else None

    overtaken = False

    def project(latest: Dict[str, Any], _patch: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        nonlocal overtaken
        if latest.get("status") not in SETTLED_STATUSES:
            raise UsageAccountingError("session cost restatement lost terminal task ownership")
        fields = _restated(latest, evidence, costs)
        overtaken = bool(fields) and copies(latest) != copies(current)
        return None if overtaken else {"status": latest["status"], **fields}

    write_task_result(root, task_id, current["status"], strict_existing_dict=True, _field_projector=project)
    return not overtaken and _state_first_evidence(root, task_id, current)
