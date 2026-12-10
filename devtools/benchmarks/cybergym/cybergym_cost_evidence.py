"""Read the terminal owner's coherent root cost evidence without reconstructing it.

Gateway envelopes contain overlapping own-task and root-tree projections. This
decoder keeps their scopes separate and is shared by delivery admission and the
campaign liability projection. It performs no ledger reads or persistence.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

LEDGER_CORROBORATION_KEY = "abandoned_ledger_corroboration"
LEDGER_CORROBORATION_SCHEMA = "ouroboros.benchmark.cybergym.ledger_corroboration.v1"


def _amount(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) and number >= 0 else None


def frame_accounting_sources(payload: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Walk the existing result-envelope vocabulary, including display views."""
    sources: list[Mapping[str, Any]] = []
    queue = [payload]
    seen: set[int] = set()
    for source in queue:
        if id(source) in seen:
            continue
        seen.add(id(source))
        sources.append(source)
        for key in ("result", "task_result", "runtime_result", "cost_breakdown"):
            child = source.get(key)
            if isinstance(child, Mapping):
                queue.append(child)
    return sources


def _custody_is_closed(custody: Any) -> bool:
    if not isinstance(custody, Mapping) or custody.get("status") != "available":
        return False
    for key in ("open_run_ids", "unrecorded_run_ids", "pending_invocation_ids"):
        value = custody.get(key)
        if not isinstance(value, list) or value:
            return False
    closed = custody.get("closed_unrecorded_run_ids")
    return closed is None or (isinstance(closed, list) and not closed)


def _valid_ledger_corroboration(
    corroboration: Any,
    selected: Mapping[str, Any],
    *,
    exact_abandoned: int | None = None,
    min_abandoned: int = 1,
) -> bool:
    """Validate host-read per-row isolate ledger corroboration against the sealed root snapshot."""
    if not isinstance(corroboration, Mapping):
        return False
    if (
        corroboration.get("schema") != LEDGER_CORROBORATION_SCHEMA
        or corroboration.get("root_task_id") != selected["root_task_id"]
    ):
        return False
    nf = corroboration.get("non_final_rows")
    ab = corroboration.get("abandoned_rows")
    un = corroboration.get("unresolved_rows")
    ub = _amount(corroboration.get("unresolved_upper_bound_usd"))
    acct = _amount(corroboration.get("accounted_upper_bound_usd"))
    if (
        type(nf) is not int or nf != selected["non_final_rows"]
        or type(ab) is not int or ab < min_abandoned
        or type(un) is not int or un < 0
        or ab + un != nf
        or ab + un != selected["attempt_counts"]["unresolved"]
        or ub is None or ub <= 0
        or round(ub, 6) != selected["unresolved_upper_bound_usd"]
        or acct is None
        or round(acct, 6) != selected["accounted_upper_bound_usd"]
    ):
        return False
    return exact_abandoned is None or ab == exact_abandoned


def _bounded_abandoned_unknown(
    source: Mapping[str, Any], selected: Mapping[str, Any], value: float,
    sources: list[Mapping[str, Any]],
    *,
    corroboration: Any = None,
) -> bool:
    """Allow top-level/breakdown unknown_unmetered growth caused only by terminalizing bounded unresolved rows.

    ``terminalize_abandoned_attempt`` closes a previously ``unresolved`` attempt as
    ``settled(settle_reason='abandoned', cost_usd=None)`` while retaining its exact
    ``reservation_upper_bound_usd`` in ``unresolved_upper_bound_usd`` and
    ``accounted_upper_bound_usd``.  That shifts the row from ``attempt_counts.unresolved``
    into ``unknown_unmetered`` without adding any unbounded liability.
    """
    if (
        selected["unknown_unmetered"] != 0
        or selected["attempt_counts"]["unresolved"] <= 0
        or selected["unresolved_upper_bound_usd"] <= 0
        or value != int(value)
        or int(value) > selected["attempt_counts"]["unresolved"]
    ):
        return False
    if any(
        "subscription_sessions" in item
        and (type(item["subscription_sessions"]) is not int or item["subscription_sessions"] != 0)
        for item in sources
    ):
        return False
    if "non_final_rows" not in source or type(source["non_final_rows"]) is not int:
        return False
    is_ledger_view = source.get("authority") == "physical_attempt_ledger"
    own_with_ub = not is_ledger_view and "unresolved_upper_bound_usd" in source
    source_nf = source["non_final_rows"]
    if source_nf != selected["non_final_rows"]:
        if not (
            own_with_ub
            and int(value) <= source_nf < selected["non_final_rows"]
            and _valid_ledger_corroboration(corroboration, selected, min_abandoned=int(value))
        ):
            return False
    if "attempt_counts" in source:
        counts = source["attempt_counts"]
        if not isinstance(counts, Mapping):
            return False
        if any(type(v) is not int or v < 0 for v in counts.values()):
            return False
        if counts.get("reserved", 0) != 0 or counts.get("dispatched", 0) != 0:
            return False
        rem = counts.get("unresolved", 0)
        if rem + int(value) != selected["attempt_counts"]["unresolved"]:
            return False
    if "unresolved_upper_bound_usd" in source:
        ub = _amount(source["unresolved_upper_bound_usd"])
        if ub is None:
            return False
        rounded = round(ub, 6)
        if ub > 0 and rounded == selected["unresolved_upper_bound_usd"]:
            return True
        return (
            own_with_ub
            and 0 <= rounded < selected["unresolved_upper_bound_usd"]
            and _valid_ledger_corroboration(corroboration, selected, min_abandoned=int(value))
        )
    if not is_ledger_view:
        return False
    if corroboration is not None:
        return _valid_ledger_corroboration(corroboration, selected, exact_abandoned=int(value))
    # Live GET /api/tasks/{id} cost_breakdown omits unresolved_upper_bound_usd; corroborate
    # against sibling envelope sources so every abandoned row is backed by the exact upper bound.
    corroborated = False
    for sibling in sources:
        if sibling is source or "unresolved_upper_bound_usd" not in sibling:
            continue
        ub = _amount(sibling["unresolved_upper_bound_usd"])
        sib_unk = _amount(sibling.get("unknown_unmetered"))
        if ub is None or ub <= 0 or sib_unk != value:
            return False
        if round(ub, 6) != selected["unresolved_upper_bound_usd"]:
            return False
        corroborated = True
    return corroborated


def root_cost_snapshot(payload: Mapping[str, Any]) -> tuple[bool, dict[str, Any] | None]:
    """Return (present, validated snapshot); explicit invalidity never means absent.

    Phase terminality is the existing managed-root boundary, not a claim that
    unknown remote provider outcomes have become known. The decoder does not
    admit another task type or infer historical evidence from scalar totals.
    """
    sources = frame_accounting_sources(payload)
    checkpoints = [
        source["root_phase_checkpoint"] for source in sources
        if isinstance(source.get("root_phase_checkpoint"), Mapping)
        and "accounting" in source["root_phase_checkpoint"]
    ]
    if not checkpoints:
        return False, None
    root = payload.get("task_id")
    if not isinstance(root, str) or not root or payload.get("_is_direct_chat") is True:
        return True, None
    selected: dict[str, Any] | None = None
    for checkpoint in checkpoints:
        raw = checkpoint["accounting"]
        if (
            checkpoint.get("post_task_synthesis") not in ("completed", "degraded")
            or not isinstance(raw, Mapping)
            or raw.get("schema") != "ouroboros.root_cost_snapshot.v1"
            or raw.get("scope") != "root_tree"
            or raw.get("root_task_id") != root
            or raw.get("cost_accounting_status") != "available"
            or raw.get("ledger_integrity_degraded") is not False
        ):
            return True, None
        counts = raw.get("attempt_counts")
        unresolved = counts.get("unresolved") if isinstance(counts, Mapping) else None
        for value in (raw.get("non_final_rows"), raw.get("unknown_unmetered"), unresolved):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                return True, None
        snapshot = dict(raw)
        snapshot["attempt_counts"] = {"unresolved": unresolved}
        for key in ("accounted_upper_bound_usd", "unresolved_upper_bound_usd", "reserved_usd"):
            value = _amount(raw.get(key))
            if value is None:
                return True, None
            snapshot[key] = round(value, 6)
        if (
            unresolved > snapshot["non_final_rows"]
            or snapshot["unresolved_upper_bound_usd"] > snapshot["accounted_upper_bound_usd"]
        ):
            return True, None
        if selected is not None and snapshot != selected:
            return True, None
        selected = snapshot
    for source in sources:
        # An own-task amount may differ from the tree. Only explicit whole-tree
        # replicas share this snapshot's scope and must agree with its amount.
        amount_keys = ("accounted_upper_bound_usd_with_children", "cost_usd_with_children")
        if source.get("authority") == "physical_attempt_ledger":
            amount_keys += ("accounted_upper_bound_usd",)
            count = source.get("non_final_rows")
            if type(count) is not int or count != selected["non_final_rows"]:
                return True, None
        for key in amount_keys:
            if key in source:
                value = _amount(source[key])
                if value is None or round(value, 6) != selected["accounted_upper_bound_usd"]:
                    return True, None
        if "cost_estimated" in source and source["cost_estimated"] is not False:
            return True, None
        if source.get("_is_direct_chat") is True:
            return True, None
        if source.get("artifact_status") in ("pending", "finalizing"):
            return True, None
        if "cost_accounting_status" in source and source["cost_accounting_status"] != "available":
            return True, None
        if "ledger_integrity_degraded" in source and source["ledger_integrity_degraded"] is not False:
            return True, None
        if "cost_custody" in source and not _custody_is_closed(source["cost_custody"]):
            return True, None
        if "non_final_rows" in source:
            nf = source["non_final_rows"]
            if type(nf) is not int or nf < 0 or nf > selected["non_final_rows"]:
                return True, None
        for key in ("reserved_usd", "unknown_unmetered"):
            if key in source:
                value = _amount(source[key])
                if value is None or (
                    value > selected[key]
                    and not (
                        key == "unknown_unmetered"
                        and _bounded_abandoned_unknown(
                            source, selected, value, sources,
                            corroboration=payload.get(LEDGER_CORROBORATION_KEY),
                        )
                    )
                ):
                    return True, None
        for key in ("task_id", "root_task_id"):
            if key in source and source[key] not in (None, "", root):
                return True, None
    return True, selected
