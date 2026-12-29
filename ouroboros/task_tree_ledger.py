"""Task-tree coordination ledger — the swarm blackboard + typed child->parent beacons.

Scoped by ROOT_TASK_ID (the whole task tree), so it works for ANY swarm — project or
not (email triage, research, a presentation, an OS from scratch). One append-only JSONL
holds both coordination artifacts and beacons; durable project milestones still belong in
the project journal (this ledger is EPHEMERAL coordination for one swarm run).

Domain-agnostic by design: a 'contract' is code-module APIs OR presentation
section-ownership+style OR a research claim/source schema OR an email-triage category
schema — whatever the integration seam is for THIS task. Deterministic code enforces only
form (scope, kinds, append-only, size caps); the LLM interprets meaning (BIBLE P5).
"""

from __future__ import annotations

import json
import logging
import os
import pathlib
import stat
import threading
from collections import Counter, OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from typing import Any, BinaryIO, Dict, List
from uuid import uuid4

from ouroboros.config import DATA_DIR
from ouroboros.task_results import validate_task_id
from ouroboros.utils import (
    append_jsonl,
    file_identity,
    utc_now_iso,
)

log = logging.getLogger(__name__)

# Coordination artifacts + typed child->parent beacons, in one append-only ledger.
COORDINATION_KINDS = ("contract", "decision", "fact", "note")
DELEGATION_CONSTRAINT_KIND = "delegation_constraint"
REVIEW_REQUESTED_KIND = "review_requested"
BEACON_KINDS = (
    "milestone", "partial_finding", "blocker", "question", "interface_contract",
    REVIEW_REQUESTED_KIND, DELEGATION_CONSTRAINT_KIND,
)
LEDGER_KINDS = COORDINATION_KINDS + BEACON_KINDS
# Beacons that ask the parent to look NOW (surface an early return from a sliced wait): a child is
# stuck (blocker), needs an answer (question), or needs the shared seam/contract changed
# (interface_contract) — each requires the parent to reconcile before the child can safely proceed.
ATTENTION_KINDS = (
    "blocker", "question", "interface_contract", REVIEW_REQUESTED_KIND,
    DELEGATION_CONSTRAINT_KIND,
)
# What a new note may ask. A saved require_lane still holds and is released (``effective_delegation_budget``); a new one
# could only hold every helper, since no field of schedule_subagent picks a lane.
DELEGATION_CONSTRAINT_DIRECTIVES = ("halt_fanout", "cap_children", "block_surface")
CHILD_RESULT_DISPOSITION_TYPE = "child_result_disposition"
CHILD_RESULT_DISPOSITIONS = frozenset({"integrated", "irrelevant", "deferred"})
_CHILD_RESULT_DISPOSITION_FIELDS = frozenset({
    "type",
    "child_task_id",
    "disposition",
    "child_result_sha256",
})

# What stands before the ledger's latest entries at the end of a task's Runtime context (``context.build_runtime_section``).
TREE_NOTES_HEADING = (
    "\n\n## Task-tree coordination ledger (shared swarm blackboard)\n\n"
    "Shared across this task tree via tree_note/tree_read. Before fanning out "
    "INTERDEPENDENT children, publish the shared frame (contract/decision/fact); "
    "children build against it and raise blocker/question/interface_contract or exact-hash "
    "review_requested beacons for attention (interface_contract when the shared seam/contract must change).\n\n"
)
_MAX_TEXT_CHARS = 4000
# Bound runaway growth — this is a coordination ledger, not a bulk-data store.
_MAX_LEDGER_BYTES = 2 * 1024 * 1024
_MAX_EVIDENCE_REF_CHARS = 1000
_MAX_CACHE_BYTES = 8 * 1024 * 1024
_ROWS_LOCK = threading.Lock()


@dataclass(frozen=True)
class _LedgerRead:
    rows: List[Dict[str, Any]]
    gaps: Counter[str]
    size: int
    first_line_sha256: str


_ROWS_CACHE: OrderedDict[pathlib.Path, tuple[tuple, _LedgerRead]] = OrderedDict()


class _LedgerMoved(OSError):
    """Neither attempt read a stable generation of the ledger."""


def normalize_review_request_payload(payload: Any) -> Dict[str, str] | None:
    """Validate the advisory, exact-evidence review-request capsule.

    The row is only a non-blocking request to the parent.  It never launches a
    reviewer or grants acceptance authority, so the generic reference remains
    caller-authored; a parent/critic must still inspect the referenced bytes.
    Keeping the two-key shape closed gives a later parent-selected review one
    stable evidence hash for its existing accounting/deduplication path without
    introducing a review job or a second accounting ledger here.  Distinct hints
    are intentionally retained: identical bytes can need different reviews, and
    every emitter's direct parent must receive its own notification.
    """

    if not isinstance(payload, dict) or set(payload) != {
        "evidence_ref", "evidence_sha256",
    }:
        return None
    evidence_ref = str(payload.get("evidence_ref") or "").strip()
    evidence_sha256 = str(payload.get("evidence_sha256") or "").strip().lower()
    if not evidence_ref or len(evidence_ref) > _MAX_EVIDENCE_REF_CHARS:
        return None
    if len(evidence_sha256) != 64 or any(
        char not in "0123456789abcdef" for char in evidence_sha256
    ):
        return None
    return {
        "evidence_ref": evidence_ref,
        "evidence_sha256": evidence_sha256,
    }


def tree_ledger_path(
    root_id: str,
    *,
    data_root: pathlib.Path | None = None,
) -> pathlib.Path:
    # Strict: a root_id is always an internally-generated task id, so validate_task_id RAISES on a
    # malformed id and a typo can never build a bogus task-tree path. Read callers treat the raise as
    # "no such tree" (fail-soft); the write path (tree_ledger_append) surfaces it as a TOOL_ARG_ERROR.
    root = pathlib.Path(data_root) if data_root is not None else pathlib.Path(DATA_DIR)
    return root / "task_trees" / validate_task_id(root_id) / "blackboard.jsonl"


def child_result_disposition_violations(payload: Any) -> list[str]:
    """EVERY violated constraint of the typed child-disposition row, in ONE pass.

    Returns [] when the payload is valid. The aggregated list exists because the
    old one-error-per-round shape cost a live parent 9 paid rounds discovering
    the constraints serially (W2). The key set stays CLOSED and a malformed
    payload stays an atomic no-op — unknown keys are rejected, never silently
    ignored (a silently-dropped key would swallow future typed fields), and
    nothing is truncated on the caller's behalf."""
    if not isinstance(payload, dict):
        return ["payload must be a JSON object"]
    violations: list[str] = []
    unknown = sorted(set(payload) - _CHILD_RESULT_DISPOSITION_FIELDS)
    missing = sorted(_CHILD_RESULT_DISPOSITION_FIELDS - set(payload))
    if unknown:
        violations.append(
            f"unknown key(s) {', '.join(unknown)} (the key set is CLOSED: exactly "
            "type, child_task_id, disposition, child_result_sha256)"
        )
    if missing:
        violations.append(f"missing key(s): {', '.join(missing)}")
    if "type" not in missing and str(payload.get("type") or "") != CHILD_RESULT_DISPOSITION_TYPE:
        violations.append(f"type must be exactly '{CHILD_RESULT_DISPOSITION_TYPE}'")
    if "child_task_id" not in missing:
        try:
            validate_task_id(payload.get("child_task_id"))
        except ValueError:
            violations.append("child_task_id must be a valid task id")
    if "disposition" not in missing:
        disposition = str(payload.get("disposition") or "").strip().lower()
        if disposition not in CHILD_RESULT_DISPOSITIONS:
            violations.append(
                f"disposition must be one of {'|'.join(sorted(CHILD_RESULT_DISPOSITIONS))}"
            )
    if "child_result_sha256" not in missing:
        sha = str(payload.get("child_result_sha256") or "").strip().lower()
        if len(sha) != 64 or any(ch not in "0123456789abcdef" for ch in sha):
            violations.append(
                "child_result_sha256 must be the 64-char hex sha of the child result "
                "you actually read (from [SUBTASK_OUTCOME]/get_task_result)"
            )
    return violations


def normalize_child_result_disposition_payload(payload: Any) -> Dict[str, str] | None:
    """Validate the one typed child-disposition row shape.

    The task-tree row is the sole durable authority. Consumers deliberately
    ignore malformed rows instead of interpreting free text or task-result
    compatibility fields as a decision. Validity derives from
    ``child_result_disposition_violations`` so the normalizer and the aggregated
    diagnostics can never disagree."""
    if child_result_disposition_violations(payload):
        return None
    return {
        "type": CHILD_RESULT_DISPOSITION_TYPE,
        "child_task_id": validate_task_id(payload.get("child_task_id")),
        "disposition": str(payload.get("disposition") or "").strip().lower(),
        "child_result_sha256": str(payload.get("child_result_sha256") or "").strip().lower(),
    }


def _refused(problem: str) -> str:
    """``tree_ledger_append``'s refusal of a note: what does not fit, what would, and that no entry was made."""
    return f"⚠️ TOOL_ARG_ERROR (tree_note): {problem}. Nothing was recorded."


def tree_ledger_append(
    root_id: str,
    kind: str,
    text: str,
    *,
    task_id: str = "",
    role: str = "",
    needs_parent_attention: bool = False,
    payload: Dict[str, Any] | None = None,
    allow_constraint_override: bool = False,
    allow_child_result_disposition: bool = False,
    data_root: pathlib.Path | None = None,
    outcome: dict[str, Any] | None = None,
) -> str:
    """Keep the text ABI; ``outcome['state']`` separates invalid input, no write,
    an unconfirmed write attempt and a confirmed append."""
    if outcome is not None:
        outcome.update(state="invalid", write_attempted=False)
    try:
        rid = validate_task_id(root_id)
    except ValueError:
        return _refused("no/invalid task-tree scope (root_task_id missing or malformed)")
    kind_norm = str(kind or "note").strip().lower()
    if kind_norm not in LEDGER_KINDS:
        return _refused(f"kind={kind!r} is not one of {', '.join(LEDGER_KINDS)}")
    body = str(text or "").strip()
    if not body:
        return _refused("text is empty")
    if len(body) > _MAX_TEXT_CHARS:
        return _refused(f"text has {len(body)} characters, {len(body) - _MAX_TEXT_CHARS} more than the {_MAX_TEXT_CHARS} "
                        "of one entry; longer detail can stand in an artifact that the note names")
    payload_out: Dict[str, Any] = {}
    if kind_norm == REVIEW_REQUESTED_KIND:
        normalized_review = normalize_review_request_payload(payload)
        if normalized_review is None:
            return _refused(
                "review_requested payload must contain exactly evidence_ref (1..1000 chars) and evidence_sha256 "
                "(64-char lower/upper-case hex). The request is advisory and does not start review")
        payload_out = normalized_review
    elif kind_norm == DELEGATION_CONSTRAINT_KIND:
        if not isinstance(payload, dict):
            return _refused("delegation_constraint requires a payload object whose directive is one of "
                            + ", ".join(DELEGATION_CONSTRAINT_DIRECTIVES))
        directive = str(payload.get("directive") or "").strip().lower()
        if directive not in DELEGATION_CONSTRAINT_DIRECTIVES:
            return _refused("delegation_constraint payload.directive must be one of "
                            + ", ".join(DELEGATION_CONSTRAINT_DIRECTIVES))
        scope = payload.get("scope")
        if scope is not None and not isinstance(scope, (str, dict)):
            return _refused("delegation_constraint payload.scope must be a string or object")
        raw_constraint_id = str(payload.get("constraint_id") or "").strip()
        if not raw_constraint_id:
            seed = "|".join([
                str(root_id or ""),
                str(task_id or ""),
                directive,
                str(scope or ""),
                body,
            ])
            raw_constraint_id = "dc_" + sha256(seed.encode("utf-8")).hexdigest()[:16]
        payload_out = {
            "constraint_id": raw_constraint_id,
            "directive": directive,
            "scope": scope if scope is not None else "",
            "rationale": str(payload.get("rationale") or body)[:1000],
            "created_by": str(payload.get("created_by") or task_id or role or ""),
            "advisory": bool(payload.get("advisory")),
        }
    elif payload:
        if kind_norm == "decision" and allow_constraint_override:
            payload_out = dict(payload)
        elif kind_norm == "decision" and allow_child_result_disposition:
            normalized = normalize_child_result_disposition_payload(payload)
            if normalized is None:
                # ONE diagnostic authority for the closed contract: render the same
                # aggregated violations `child_result_disposition_violations` gives
                # the tool surface, instead of a second, weaker one-line message
                # that could drift away from the constraints actually enforced.
                return (
                    "⚠️ CHILD_RESULT_DISPOSITION_INVALID: "
                    + "; ".join(child_result_disposition_violations(payload))
                )
            # This flag is used only by join_ledger after direct-lineage and
            # current-result validation. Generic tree_note cannot bypass it.
            payload_out = normalized
        elif not (task_id and set(payload) == {"created_by"}):  # a label alone is no content: the entry names its author
            keys = ", ".join(sorted(map(str, payload)))
            keys = keys if len(keys) <= 160 else f"{keys[:159]}…"
            return _refused(
                f"payload ({keys}) has no type={CHILD_RESULT_DISPOSITION_TYPE!r}, the one payload kind=decision takes: "
                "with child_task_id, disposition and child_result_sha256, or with children, and no other key, since the "
                "reason is the text. A decision about anything but a direct child's result is text alone"
                if kind_norm == "decision" else
                f"payload ({keys}) does not go with kind={kind_norm}: that note is text alone, which can hold what the "
                "payload says, and the host records who wrote it. The notes that carry a payload mean something else: "
                "review_requested asks the parent for a review, delegation_constraint limits further helpers, and "
                f"decision with type={CHILD_RESULT_DISPOSITION_TYPE!r} records what became of a direct child's result")
    path = tree_ledger_path(rid, data_root=data_root)
    try:
        # Validated child-result dispositions are the sole disposition authority
        # and are bounded by the number of children — a chatty swarm filling the
        # blackboard must not be able to lock finalization out of its ledger.
        disposition_exempt = bool(
            kind_norm == "decision" and allow_child_result_disposition
        )
        if (
            not disposition_exempt
            and path.is_file()
            and path.stat().st_size > _MAX_LEDGER_BYTES
        ):
            return _refused("the task-tree ledger is full (>2MB) and takes no more notes of any length, only decisions "
                            "about a direct child's result; an artifact can hold what the others need")
    except OSError:
        pass
    attention = bool(needs_parent_attention) or kind_norm in ATTENTION_KINDS
    row = {
        "ts": utc_now_iso(),
        "kind": kind_norm,
        "text": body,
        "task_id": str(task_id or ""),
        "role": str(role or ""),
        "needs_parent_attention": attention,
    }
    if payload_out:
        row["payload"] = payload_out
    try:
        written = append_jsonl(path, row, ensure_record_boundary=True, require_lock=True, outcome=outcome)
        if written:
            from ouroboros.maintenance_retirement import artifact_changed
            artifact_changed(path.parent.parent.parent)
    except Exception:
        log.warning("Failed to append task-tree ledger row for %s", rid, exc_info=True)
        written = False
    if outcome is not None:
        outcome["state"] = "confirmed" if written else (
            "unconfirmed" if outcome["write_attempted"] else "not_written"
        )
    if not written:
        return (
            "⚠️ TREE_LEDGER_WRITE_FAILED: the task-tree ledger append was not confirmed. "
            "Check the ledger before repeating it."
        )
    label = " Its created_by label was not kept: the entry names the task that wrote it." if payload and not payload_out else ""
    return f"OK: task-tree ledger[{rid}] += {kind_norm} entry ({len(body)} chars).{label}"


def record_subscription_window_exhausted(
    root_id: str,
    *,
    child_task_id: str,
    reset_at: str = "",
    route: str = "",
    executor: str = "",
    data_root: pathlib.Path | None = None,
) -> bool:
    """Host-written ADVISORY ``delegation_constraint`` beacon for D28 exhaustion.

    When a child's substrate resolution lands on ``subscription_window_exhausted``
    (every plan window of the delegated route is spent — the child fell back to
    metered tokens under ``auto`` or blocked under a ``harness`` pin), the parent
    used to learn it only at absorption, typically AFTER blocking a full
    wait_tasks window and after sibling fan-out kept scheduling onto the spent
    route. This row rides the EXISTING attention channel — the kind is in
    ``ATTENTION_KINDS``, so ``tree_ledger_attention_after`` (the wait tools'
    early-wake poll) surfaces it mid-wait. ``advisory=True`` keeps it a
    disclosure: the enforcement reducer (``effective_delegation_budget``) skips
    advisory rows by contract, so nothing is gated — the woken parent decides
    (wait for reset_at, accept metered spend, or reshape the fan-out).
    Fail-soft: returns False on any write problem, never raises into dispatch.
    """
    try:
        rid = validate_task_id(root_id)
        child = validate_task_id(child_task_id)
    except ValueError:
        return False
    reset = str(reset_at or "").strip()
    text = (
        f"Delegated substrate window exhausted for child {child}: every plan window of "
        f"route {route or '?'} is spent"
        + (f" (resets at {reset})" if reset else " (no reset instant reported)")
        + f"; the child runs executor={executor or '?'}."
    )
    seed = "|".join([rid, child, "subscription_window_exhausted", reset])
    try:
        return _append_host_row(rid, child, DELEGATION_CONSTRAINT_KIND, text, {
            "constraint_id": "dc_" + sha256(seed.encode("utf-8")).hexdigest()[:16],
            "directive": "halt_fanout",
            "scope": {"route": str(route or ""), "executor": str(executor or "")},
            "rationale": text[:1000],
            "created_by": child,
            "advisory": True,
            "reason": "subscription_window_exhausted",
            "reset_at": reset,
            "child_task_id": child,
        }, data_root=data_root)
    except Exception:
        log.debug("Failed to append subscription-window-exhausted beacon for %s", rid, exc_info=True)
        return False


def _append_host_row(rid: str, child: str, kind: str, text: str, payload: Dict[str, Any], *,
                     data_root: pathlib.Path | None = None) -> bool:
    """One row the host writes about a helper for its parent's attention; a failed write raises or answers False."""
    path = tree_ledger_path(rid, data_root=data_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    written = append_jsonl(path, {
        "ts": utc_now_iso(), "kind": kind, "text": text, "task_id": child, "role": "system",
        "needs_parent_attention": True, "payload": payload,
    }, ensure_record_boundary=True, require_lock=True)
    if written:
        from ouroboros.maintenance_retirement import artifact_changed
        artifact_changed(path.parent.parent.parent)
    return written


def model_reply_loss_id(row: Dict[str, Any]) -> str:
    """Only the host's typed attention fact identifies a lost-answer episode."""
    payload = row.get("payload")
    if (row.get("role") == "system" and row.get("kind") == "fact" and row.get("needs_parent_attention") is True
            and isinstance(payload, dict) and payload.get("type") == "model_reply_lost"
            and isinstance(payload.get("loss_id"), str)):
        return payload["loss_id"]
    return ""


def record_model_reply_lost(ctx: Any, model: str, facts: Dict[str, Any]) -> bool:
    """Tell the parent once while it can still choose another route for a configured API helper.

    ``reply_wait.model_request_facts`` names the episode across losses, Pause and restart. Only its row read
    back or a confirmed append establishes delivery. Otherwise the next slice tries again. A damaged line of
    another author holds nothing back: it stays as it is, a gap each reader of the ledger still counts.
    """
    from ouroboros.subagent_bootstrap import is_configured_api_child
    from ouroboros.tool_access_paths import canonical_data_root
    from ouroboros.tools.task_tree import tree_root_id

    if not (facts.get("loss_id") and is_configured_api_child(ctx)):
        return False
    try:
        root, rid, child = canonical_data_root(ctx), validate_task_id(tree_root_id(ctx)), validate_task_id(ctx.task_id)
        if any(row.get("task_id") == child and model_reply_loss_id(row) == facts["loss_id"]
               for row in tree_ledger_rows(rid, data_root=root)):
            return True
        goes_on = (f"by itself, next at about {facts['next_try_at']}" if facts.get("next_try_at") else
                   f"only within its own time, which ends at about {facts.get('wait_ends_at')}")
        return _append_host_row(rid, child, "fact", (
            f"Host note about helper {child}: it was sending a request to its model {model}, and no final answer came back "
            f"({facts.get('cause') or 'cause not reported'}). Whether the request arrived, its outcome and any unreported "
            f"cost are unknown. The helper keeps its model and starts a new request {goes_on}. This is said once per wait; "
            "peek_task shows how it goes on."), {"type": "model_reply_lost", "model": model, **facts}, data_root=root)
    except Exception:
        log.debug("Failed to append the lost-reply note for %s", ctx.task_id, exc_info=True)
        return False


def _scan_ledger(handle: BinaryIO, expected_size: int) -> _LedgerRead:
    """Read physical LF-delimited rows to EOF or the first evidence of growth."""
    rows: List[Dict[str, Any]] = []
    gaps: Counter[str] = Counter()
    size = 0
    first_line = ""
    for raw in handle:
        size += len(raw)
        if size > expected_size:
            break  # the caller must retry or report an unavailable generation
        valid_utf8 = True
        try:
            line = raw.decode("utf-8")
        except UnicodeDecodeError:
            gaps["unreadable_bytes"] += 1
            valid_utf8 = False
            line = "" if first_line else raw.decode("utf-8", errors="replace")
        if not first_line:
            # v1 used a separate universal-newline reader with errors="replace".
            first_line = next(filter(None, map(str.strip, line.split("\r"))), "")
        if not valid_utf8 or not (line := line.strip()):
            continue
        try:
            entry = json.loads(line)
        except (ValueError, RecursionError):
            gaps["malformed_jsonl"] += 1
            continue
        if isinstance(entry, dict):
            rows.append(entry)
        else:
            gaps["invalid_jsonl_row"] += 1
    return _LedgerRead(rows, gaps, size, sha256(first_line.encode("utf-8")).hexdigest())


def _read_ledger(path: pathlib.Path, *, cache: bool = False) -> _LedgerRead | None:
    """Only initial absence reads empty. Cache callers hold _ROWS_LOCK; views read live."""
    try:
        observed = path.stat()
    except OSError as exc:
        if cache:
            _ROWS_CACHE.pop(path, None)
        if isinstance(exc, FileNotFoundError):
            return None
        raise
    for _ in range(2):
        if not stat.S_ISREG(observed.st_mode):  # a pipe in place of a ledger could block open
            raise OSError("task-tree ledger is not a regular file")
        identity = file_identity(observed)
        if cache:
            held = _ROWS_CACHE.get(path)
            if held is not None and held[0] == identity:
                _ROWS_CACHE.move_to_end(path)
                return held[1]
            _ROWS_CACHE.pop(path, None)
        with path.open("rb") as handle:
            opened = os.fstat(handle.fileno())
            capture = _scan_ledger(handle, opened.st_size) if file_identity(opened) == identity else None
        observed = path.stat()  # after close; even FileNotFoundError here means unavailable
        if capture is None or file_identity(observed) != identity:
            continue
        if capture.size != observed.st_size:
            raise OSError("task-tree ledger byte count did not match its observed size")
        if cache and capture.size <= _MAX_CACHE_BYTES:
            _ROWS_CACHE[path] = (identity, capture)
            while len(_ROWS_CACHE) > 32 or sum(held.size for _, held in _ROWS_CACHE.values()) > _MAX_CACHE_BYTES:
                _ROWS_CACHE.popitem(last=False)
        return capture
    raise _LedgerMoved("task-tree ledger changed while being read")


def tree_ledger_rows(
    root_id: str,
    *,
    data_root: pathlib.Path | None = None,
    strict: bool = False,
) -> List[Dict[str, Any]]:
    """Read-only rows cached by path and file identity: an unchanged file costs one stat.

    Physical cache bounds: 32 ledgers and 8 MiB of source bytes in total.
    Larger ledgers are still read whole, but not retained. An append invalidates the cached generation.
    An I/O failure raises in either mode. ``strict`` also raises on a malformed root id or row.
    """
    try:
        path = tree_ledger_path(root_id, data_root=data_root)
    except ValueError:
        if strict:
            raise
        return []
    with _ROWS_LOCK:
        capture = _read_ledger(path, cache=True)
    if capture is None:
        return []
    if strict and capture.gaps:
        raise ValueError(f"task-tree ledger {path} holds lines that cannot be read: {sorted(capture.gaps)}")
    return capture.rows


def tree_ledger_row_id(row: Dict[str, Any]) -> str:
    """Stable content identity shared by ephemeral ledger cursors."""

    encoded = json.dumps(
        row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str,
    )
    return sha256(encoded.encode("utf-8")).hexdigest()


def child_result_disposition_row(
    root_id: str,
    parent_task_id: str,
    child_task_id: str,
    child_result_sha256: str,
    *,
    data_root: pathlib.Path | None = None,
    strict: bool = False,
) -> Dict[str, Any]:
    """Fold the ledger to the latest decision for one exact child result.

    Rows for older semantic hashes remain audit evidence but never close the
    changed result. A later valid row for the same hash intentionally replaces
    an earlier decision; append order is the deterministic conflict rule.
    ``strict``: an unreadable ledger, a malformed id, or a decision of this
    parent naming this child that the fold cannot read raises instead.
    """

    try:
        rid = validate_task_id(root_id)
        parent = validate_task_id(parent_task_id)
        child = validate_task_id(child_task_id)
    except ValueError:
        if strict:
            raise
        return {}
    expected = str(child_result_sha256 or "").strip().lower()
    if len(expected) != 64 or any(ch not in "0123456789abcdef" for ch in expected):
        return {}
    current: Dict[str, Any] = {}
    for row in tree_ledger_rows(rid, data_root=data_root, strict=strict):
        if str(row.get("kind") or "") != "decision":
            continue
        if str(row.get("task_id") or "").strip() != parent:
            continue
        payload = normalize_child_result_disposition_payload(row.get("payload"))
        if payload is None or not str(row.get("text") or "").strip():
            named = row.get("payload") if isinstance(row.get("payload"), dict) else {}
            if strict and named.get("child_task_id") == child:
                raise ValueError(f"a decision on {child} in the ledger of {rid} cannot be read")
            continue
        if payload["child_task_id"] != child or payload["child_result_sha256"] != expected:
            continue
        current = {**row, "payload": payload}
    return current


def _tree_ledger_snapshot(source: Dict[str, Any], root_id: str) -> str:
    payload = {
        "schema_version": 1,
        "root_task_id": root_id,
        "source": source,
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(encoded.encode("utf-8")).hexdigest()


def _tree_ledger_snapshot_rows(
    root_id: str,
    *,
    data_root: pathlib.Path | None = None,
) -> tuple[List[Dict[str, Any]], str, int]:
    try:
        path = tree_ledger_path(root_id, data_root=data_root)
    except ValueError:
        return [], "", 0
    capture = _read_ledger(path)
    if capture is None:
        return [], "", 0
    source = {"first_line_sha256": capture.first_line_sha256, "size": capture.size}
    return capture.rows, _tree_ledger_snapshot(source, root_id), sum(capture.gaps.values())


def _format_tree_ledger_row(row: Dict[str, Any]) -> str:
    flag = " ⚠needs_parent_attention" if row.get("needs_parent_attention") else ""
    # Role AND the full task id: a row is addressable with forward_to_worker/peek_task.
    who = " ".join(part for part in (str(row.get("role") or ""), str(row.get("task_id") or "")) if part)
    payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
    payload_note = ""
    if str(row.get("kind") or "") == DELEGATION_CONSTRAINT_KIND and payload:
        payload_note = (
            f" {{id={payload.get('constraint_id')}, directive={payload.get('directive')}, "
            f"scope={payload.get('scope')}}}"
        )
    elif str(payload.get("type") or "") == "child_result_disposition":
        payload_note = (
            f" {{child={payload.get('child_task_id')}, disposition={payload.get('disposition')}, "
            f"sha256={str(payload.get('child_result_sha256') or '')[:12]}}}"
        )
    elif str(row.get("kind") or "") == REVIEW_REQUESTED_KIND and payload:
        payload_note = (
            f" {{evidence={payload.get('evidence_ref')}, "
            f"sha256={str(payload.get('evidence_sha256') or '')}}}"
        )
    return (
        f"- [{str(row.get('ts') or '')[:16]}] {str(row.get('kind') or 'note')}{flag} "
        f"({who}){payload_note}: {str(row.get('text') or '')}"
    )


def tree_ledger_page(
    root_id: str,
    *,
    limit: int = 40,
    offset: int = 0,
    snapshot: str = "",
    data_root: pathlib.Path | None = None,
) -> str:
    """Render a complete page or stale-cursor notice. Whole-file I/O failures raise."""
    try:
        rows, current_snapshot, unreadable = _tree_ledger_snapshot_rows(root_id, data_root=data_root)
    except _LedgerMoved:
        return (
            "TREE_READ_SNAPSHOT_CHANGED_DURING_READ: the task-tree ledger changed "
            "while the page was captured; no mixed page was returned; retry with "
            "offset=0 and no snapshot."
        )
    if not current_snapshot:
        if str(snapshot or "").strip():
            return (
                "TREE_READ_SNAPSHOT_CHANGED: the task-tree ledger source is no longer "
                "available; no mixed page was returned; restart with offset=0 and no snapshot."
            )
        return ""
    requested_snapshot = str(snapshot or "").strip().lower()
    if requested_snapshot and requested_snapshot != current_snapshot:
        return (
            "TREE_READ_SNAPSHOT_CHANGED: the task-tree ledger changed after the prior "
            "page; no mixed page was returned; restart with offset=0 and no snapshot."
        )
    try:
        take = max(1, min(int(limit or 40), 200))
    except (TypeError, ValueError):
        take = 40
    try:
        skip = max(0, int(offset or 0))
    except (TypeError, ValueError):
        skip = 0
    valid_total = len(rows)
    total = valid_total + unreadable
    end = max(0, valid_total - skip)
    start = max(0, end - take)
    page = rows[start:end]
    remaining = start
    lines = [
        f"Page: total={total} valid_total={valid_total} unreadable={unreadable} "
        f"returned={len(page)} offset={skip} remaining={remaining} "
        f"remaining_scope=valid_rows coverage={'partial' if unreadable else 'complete'} "
        f"snapshot={current_snapshot}"
    ]
    if unreadable:
        lines.append(
            f"TREE_READ_GAP: coverage is partial; {unreadable} non-empty physical "
            "row(s) could not be read as UTF-8 JSON objects. Valid rows remain pageable."
        )
    if remaining:
        lines.append(
            f"Next older page: tree_read(limit={take}, offset={skip + len(page)}, "
            f"snapshot='{current_snapshot}')"
        )
    lines.extend(_format_tree_ledger_row(row) for row in page)
    return "\n".join(lines)


def tree_ledger_tail_digest(
    root_id: str,
    *,
    limit: int = 40,
    data_root: pathlib.Path | None = None,
) -> str:
    """Recent ledger entries for context injection (no ctx needed). Each entry shown in
    full; older entries beyond the tail represented by a visible pointer to tree_read."""
    return "\n".join(tree_ledger_tail(root_id, limit=limit, data_root=data_root)[0])


def tree_ledger_tail(
    root_id: str,
    *,
    limit: int = 40,
    data_root: pathlib.Path | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """``tree_ledger_tail_digest`` entry by entry, after what it says of the rest, and, from the same read, the identity
    of each delegation constraint admission enforces now (open and not advisory, as ``effective_delegation_budget``
    reads them), however old: what of the tree binds its works (``start_lease.stated_authority``)."""
    try:
        rows, snapshot, unreadable = _tree_ledger_snapshot_rows(root_id, data_root=data_root)
    except OSError:
        # An unknown hold cannot match another capture's authority, even if it also failed.
        return (("- ⚠ task-tree ledger unavailable; retry with tree_read",), (f"unread:{uuid4().hex}",))
    binds = tuple(sorted(tree_ledger_row_id(row) for row in _open_constraints(rows)
                         if not (row.get("payload") if isinstance(row.get("payload"), dict) else {}).get("advisory")))
    if not rows and not unreadable:
        return (), binds
    page_size = max(1, int(limit))
    take = rows[-page_size:]
    omitted = len(rows) - len(take)
    lines: List[str] = []
    if unreadable:
        lines.append(
            f"- ⚠ coverage partial: {unreadable} unreadable task-tree row(s); "
            "inspect valid rows with tree_read"
        )
    if omitted:
        lines.append(
            f"- …[{omitted} earlier ledger entries; source=tree_read; next="
            f"tree_read(limit={page_size}, offset={len(take)}, "
            f"snapshot='{snapshot}') ]"
        )
    return (*lines, *map(_format_tree_ledger_row, take)), binds


def tree_ledger_attention_after(
    root_id: str,
    after_ts: str,
    *,
    task_ids: set[str] | None = None,
    seen_ids: set[str] | None = None,
    data_root: pathlib.Path | None = None,
) -> List[Dict[str, Any]]:
    """Return new attention beacons, optionally filtered to direct children.

    The ledger is whole-tree scoped, but a sleeping nanny may react only to its
    own direct children. Task waits pass their exact waited ids; callers that
    deliberately omit the optional filters keep the whole-tree projection.
    A lost answer passes any time mark: a row is stamped before its append, so a late one can
    carry an earlier time, and its episode's own id tells the caller what was shown.
    """
    out: List[Dict[str, Any]] = []
    allowed = {str(item) for item in task_ids} if task_ids is not None else None
    seen = {str(item) for item in seen_ids} if seen_ids is not None else set()
    for r in tree_ledger_rows(root_id, data_root=data_root):
        if not r.get("needs_parent_attention"):
            continue
        if allowed is not None and str(r.get("task_id") or "") not in allowed:
            continue
        if model_reply_loss_id(r):
            out.append(r)
            continue
        ts = str(r.get("ts") or "")
        if after_ts and ts < after_ts:
            continue
        if after_ts and ts == after_ts:
            # Historical callers rely on the original strict-after contract.
            # The sleeping-nanny rail passes seen_ids so equal-timestamp rows can
            # still be admitted once and then de-duplicated by content hash.
            if seen_ids is None:
                continue
            row_id = tree_ledger_row_id(r)
            if row_id in seen:
                continue
        out.append(r)
    return out


def open_delegation_constraints(root_id: str) -> List[Dict[str, Any]]:
    """Unresolved delegation constraints for a task tree.

    New decisions address the emitter as well as the constraint ID. Historical
    decisions addressed every earlier constraint with that ID in the tree. Ignore
    individual malformed rows; an unavailable ledger raises OSError.
    """

    return _open_constraints(tree_ledger_rows(root_id))


def delegation_constraint_emitters(root_id: str, constraint_id: str) -> dict[str, bool]:
    """Each author of this ID, including closed holds so replay cannot select a different author."""
    rows = [row for row in tree_ledger_rows(root_id) if isinstance(row.get("payload"), dict)
            and str(row["payload"].get("constraint_id") or "").strip() == constraint_id]
    opened = {row.get("task_id") for row in _open_constraints(rows)}
    return {row["task_id"]: row["task_id"] in opened for row in rows
            if row.get("kind") == DELEGATION_CONSTRAINT_KIND and row.get("task_id")}


def _open_constraints(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    constraints: List[Dict[str, Any]] = []
    for row in rows:
        payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
        constraint_id = str(payload.get("constraint_id") or "").strip()
        if not constraint_id:
            continue
        if str(row.get("kind") or "") == "decision" and str(payload.get("decision") or "").strip().lower() == "overridden":
            emitter = payload.get("constraint_task_id")
            constraints = [
                existing for existing in constraints
                if str((existing.get("payload") if isinstance(existing.get("payload"), dict) else {}).get("constraint_id") or "").strip()
                != constraint_id
                or (emitter is not None and existing.get("task_id") != emitter)
            ]
            continue
        if str(row.get("kind") or "") == DELEGATION_CONSTRAINT_KIND:
            constraints.append(row)
    return constraints


__all__ = [
    "LEDGER_KINDS",
    "COORDINATION_KINDS",
    "BEACON_KINDS",
    "ATTENTION_KINDS",
    "DELEGATION_CONSTRAINT_DIRECTIVES",
    "DELEGATION_CONSTRAINT_KIND",
    "REVIEW_REQUESTED_KIND",
    "CHILD_RESULT_DISPOSITION_TYPE",
    "CHILD_RESULT_DISPOSITIONS",
    "normalize_child_result_disposition_payload",
    "normalize_review_request_payload",
    "child_result_disposition_row",
    "record_subscription_window_exhausted",
    "record_model_reply_lost",
    "tree_ledger_path",
    "tree_ledger_append",
    "tree_ledger_rows",
    "tree_ledger_row_id",
    "tree_ledger_page",
    "tree_ledger_tail_digest",
    "tree_ledger_tail",
    "tree_ledger_attention_after",
    "open_delegation_constraints",
    "delegation_constraint_emitters",
]
