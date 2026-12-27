"""Addressed current obligations, maintained by the transitions that owe them.

The derived sets are a pure function of the result documents: every write of a
document recomputes its flag columns in ``tasks`` from ``result_memberships`` in
the same transaction, so membership can neither lag nor outlive the transition
that owes it. The owner-held sets (``custody_open``, closing custody receipts of
``delegated_runs``, ``pending_drives`` rows a pool handoff publishes, the receipt
sets, ``unknowns``, witnesses) are rows of the ``obligations`` table. ``members``
reads both halves in one transaction; no set is a file any more (the importer
reads the old set files once, the exporter writes them back for an older body).
Each set is owed to, and retired by, its own owner; no reader derives a global
settlement from them.

A periodic duty passes over its members through ``DutyRest``: a member it cannot
progress now gets a typed outcome in the ``duty_rest`` record set, and the next pass
selects it without reading its body until one of the recorded inputs changes.
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any, Iterable
from uuid import uuid4

from ouroboros import store
from ouroboros.cancel_retry_lineage import discharged_retry_latch, retry_latch_candidate
from ouroboros.store import StoreError

BOOT_SETS = ("nonterminal", "synthesis", "terminal_projection", "delegated_runs",
             "promotions", "custody_open", "pending_drives", "upgrade_notices", "unknowns",
             "pause_notices", "pause_notice_receipts", "owner_questions")
REST_SET = "duty_rest"  # the typed outcomes of ``DutyRest``: kept facts of a duty's pass, never debt
COST_ARRIVALS = "cost_projection_arrivals"
SAFETY_FLAGS = "safety_flags"  # a work's Safety flags its folders refused (``safety_records._keep``); rows that all leave
# An earlier body's history of a registration's folder: nothing reads it, an export and an import leave it empty.
RETIRED_SETS = ("custody_registration_uses", "historical_registration_windows")
# A note saved before it is sent (its whole event, ``control_events.send_act``), and the letter a refused or unknown note
# or start, or a skill's undelivered message, owes its sender (``supervisor.steering``); every row leaves: landed, or handed over.
SENT_NOTES = "sent_notes"
ObligationsUnavailable = store.StoreError  # the sets are rows: unavailable exactly when the store is
_FACT_COLUMNS = ("task_id", "headless_child_drive_root", "child_drive_root", "drive_root")
RESULT_READ_GAP = "result-read"
ABSENT_GAP_TASK = object()  # opt-in observation, never a signed document
# Older result_rows writers kept the exception class under task:<id>. Unknown shapes
# (including a future producer's reason) are never reclassified as read failures.
_LEGACY_RESULT_READ_REASONS = frozenset({
    "result_missing", "OSError", "FileNotFoundError", "PermissionError", "NotADirectoryError",
    "ValueError", "JSONDecodeError", "UnicodeDecodeError", "CaptureTypeError", "TaskResultSetAside",
    "StoreError", "StoreBusy", "StoreLost", "StoreMigrating", "StoreRetired", "StoreForeign",
})


def task_written(txn, task_id, columns=None, *, current=None, document=None):
    """Publish duty inputs in the task writer's transaction, its terminal write among them (``terminal_written``).
    ``current`` and ``document`` are the store's pristine and new documents when ``Txn.store_task``
    holds both: the retirement half reads an unfinished work's write for the saved state it moved past."""
    from ouroboros.store_hot_facts import note_written
    note_written(columns)  # a control fact's writer moves the dispatcher's kept C2 admissions (dispatch_choice)
    if columns is None:
        row = txn.conn.execute("SELECT status, write_seq, updated_at, plan_collection_pending, drive_retention_at "
                               "FROM tasks WHERE task_id=?", (task_id,)).fetchone()
        columns = dict(row) if row is not None else {}
    terminal_written(txn, task_id, columns.get("status"))
    if columns and txn.conn.execute("SELECT 1 FROM obligations WHERE set_name=? AND id=? "
                        "AND json_type(facts, '$.signature')='null'",
                        (REST_SET, "cost_projection:" + task_id)).fetchone():
        txn.set_meta(COST_ARRIVALS, int(txn.meta(COST_ARRIVALS) or 0) + 1)
        txn.delete_row(REST_SET, "cost_projection:" + task_id)  # later live writes are no longer arrivals
    from ouroboros.plan_collection_job import task_written as plan_written
    plan_written(txn, task_id, columns)
    from ouroboros.maintenance_retirement import task_written as retirement_written
    retirement_written(txn, task_id, columns, current=current, document=document)


def terminal_written(txn, task_id, status):
    """The terminal-write counter moves on a closing or closed row's write (STATUS settled), never on a live
    task's, and stamps the row's ``terminal_seq`` with its new value, so a pass keyed on the counter reads only
    the rows written since (``task_store.terminal_writes_since``). A task's write (``task_written``) is one; a
    closed row's review flag cleared in place (``task_store.reclassify_review_collection``) is another."""
    from ouroboros.task_status import SETTLED_STATUSES
    if status in SETTLED_STATUSES:
        txn.set_meta(store.TERMINAL_WRITES, count := int(txn.meta(store.TERMINAL_WRITES) or 0) + 1)
        txn.conn.execute("UPDATE tasks SET terminal_seq=? WHERE task_id=?", (count, task_id))


def review_collection_pending(row: dict) -> bool:
    """The ``tasks.review_collection_pending`` column's predicate, kept with the store schema: the
    task holds an open review operation pointer (a malformed one counts). Its agent-session reader may
    hold a retained handle's absolute path, and the maintenance pass removes the pointer once its controller
    is proven dead (``review_operation.retire_dead_review_pointers``). What the retired task acceptance
    left (closed pointers, panels, ``acceptance-late:`` receipts) is history, never open work."""
    operations = row.get("review_operations", {})
    if operations is None:
        operations = {}
    if not isinstance(operations, dict):
        return True
    for entry in operations.values():
        if not isinstance(entry, dict):
            return True
        if not entry.get("control_only") and entry.get("state") in {"preparing", "retained", "dispatched"}:
            return True
    return False


def _check_name(name: str) -> str:
    if not name or Path(name).name != name:
        raise ValueError("an obligation set name must be a filename stem")
    return name


def _discharged_retry_ids(txn: store.Txn, records) -> set[str]:
    """Read bodies only for possible latches, once for the whole batch in the same snapshot."""
    from ouroboros.task_results import STATUS_CANCEL_REQUESTED, STATUS_INTERRUPTED, validate_task_id

    candidates = {}
    for row in records:
        successor = row["superseded_by"]
        if retry_latch_candidate(row["status"], successor, row["retry_task_id"]) and isinstance(successor, str):
            try:  # a malformed link stays undischarged and costs no body read
                if validate_task_id(successor) == successor:
                    candidates[row["task_id"]] = successor
            except ValueError:
                continue
    if not candidates:
        return set()
    # Keep the addressed IDs on the outer loop regardless of table statistics or batch size.
    return {row[0] for row in txn.conn.execute(
        "SELECT b.task_id FROM json_each(?) AS candidate "
        "CROSS JOIN task_bodies AS b ON b.task_id=CAST(candidate.key AS TEXT) "
        "WHERE CASE WHEN json_valid(b.body) THEN json_extract(b.body,'$.task_id')=b.task_id "
        "AND json_extract(b.body,'$.status')=? "
        "AND json_type(b.body,'$.superseded_by')='text' "
        "AND json_extract(b.body,'$.superseded_by')=CAST(candidate.value AS TEXT) "
        "AND json_type(b.body,'$.retry_task_id')='text' "
        "AND json_extract(b.body,'$.retry_task_id')=CAST(candidate.value AS TEXT) "  # the reciprocal edge, exactly
        "AND json_extract(b.body,'$.status_reconciled_from')=? END",
        (json.dumps(candidates), STATUS_INTERRUPTED, STATUS_CANCEL_REQUESTED))}


def members_in(txn: store.Txn, name: str, *, explicit: dict[str, dict] | None = None,
               exporting: bool = False) -> dict[str, dict]:
    """One set inside an open transaction: the owner-held rows, plus the members the flag
    and status columns derive with their facts from the typed columns (a held row of a
    flagged task keeps its own facts under the derived ones: the closing receipts of
    ``delegated_runs`` survive until the backfill acknowledges them). A caller comparing held
    rows separately can pass its explicit snapshot from this same transaction."""
    if name in RETIRED_SETS:
        return {}  # its rows wait for their remover (``subagent_metrics.RETIRED``)
    rows = dict(txn.set_rows(_check_name(name)) if explicit is None else explicit)
    columns = ",".join(_FACT_COLUMNS)
    if name in store.FLAG_COLUMNS:
        where = f"{store.FLAG_COLUMNS[name]}=1"
    elif name == "nonterminal":
        # The few live tasks among the whole history: ``unlikely`` keeps the read on the status index, which the
        # maintenance child's ANALYZE statistics would otherwise trade for a walk of every task in task_id order
        # (any SQLite, by the table's shape: tests/test_store_capture_readers.py).
        where = "unlikely(status IN ('running', 'interrupted'))"
        columns += ",status,superseded_by,retry_task_id"
    else:
        return rows
    records = txn.conn.execute(f"SELECT {columns} FROM tasks WHERE {where} ORDER BY task_id")
    discharged = set()
    if name == "nonterminal":
        records = records.fetchall()
        discharged = _discharged_retry_ids(txn, records)
    for record in records:
        if record["task_id"] in discharged:
            continue
        facts = {key: record[key] for key in _FACT_COLUMNS if record[key]}
        if exporting and name == "pending_drives" and record["task_id"] not in rows:
            facts["discovery_only"] = True  # the old body still gets the candidate, but not a new handoff on re-import
        rows[record["task_id"]] = {**rows.get(record["task_id"], {}), **facts}
    return rows


def owner_held_rows(name: str, rows: dict[str, dict]) -> dict[str, dict]:
    """The rows of a set file an import may hold as owner-held rows: a derived set's members
    come only from the typed columns (``nonterminal`` and the flag columns), so its file rows
    import nothing; ``delegated_runs`` keeps its closing receipts, ``pending_drives`` the rows a
    pool handoff published (both retire by their own owner); every other set is owner-held."""
    if name == "delegated_runs":
        return {identity: facts for identity, facts in rows.items() if isinstance(facts, dict)
                and (facts.get("closed_runs") or facts.get("cost_revision"))}
    if name == "nonterminal" or (name in store.FLAG_COLUMNS and name != "pending_drives"):
        return {}
    return rows


def members(root: Any, name: str) -> dict[str, dict]:
    """Return an independent snapshot; no migration or historical fallback."""
    with store.open_store(root, write=False) as txn:
        return members_in(txn, name)


def add(root: Any, name: str, identity: str, facts: dict | None = None) -> None:
    """Publish (or update) an addressed owner-held obligation before its dependent effect."""
    with store.open_store(root, write=True) as txn:
        txn.put_row(_check_name(name), str(identity), dict(facts or {}))


def remove(root: Any, name: str, identity: str) -> None:
    """Retire an owner-held row after discharge (a derived member retires with its document)."""
    with store.open_store(root, write=True) as txn:
        txn.delete_row(_check_name(name), str(identity))


def gap_task(identity: str, facts: dict, owner: str, legacy_reasons) -> str:
    """Recognize one producer's current key or its own reason on the ambiguous legacy key."""
    if not isinstance(facts, dict):
        return ""
    tid, reason = facts.get("task_id"), facts.get("reason")
    if isinstance(tid, str) and tid and (identity == f"{owner}:{tid}" or (
            identity == f"task:{tid}" and isinstance(reason, str) and reason in legacy_reasons)):
        return tid
    return ""


def record_gap(root: Any, identity: str, *, stable_for: tuple | None = None, **facts) -> None:
    """Publish a fresh claim against the result observed by its owner."""
    with store.open_store(root, write=True) as txn:
        record_gap_in(txn, identity, stable_for=stable_for, **facts)


def record_gap_in(txn: store.Txn, identity: str, *, stable_for: tuple | None = None, **facts) -> None:
    """Use the writer's transaction when it owns additional claim or result preconditions."""
    if stable_for is not None:
        from ouroboros.task_store import signature

        if signature(txn.root, facts["task_id"], txn=txn) != stable_for:
            return  # the witness is no longer current
        facts["result_signature"] = list(stable_for)
        previous = txn.get_row("unknowns", identity) or {}
        claim = previous.pop("claim", None)
        if claim and store.machine_json(previous) == store.machine_json(facts):
            return
    put_gap(txn, identity, facts)


def put_gap(txn: store.Txn, identity: str, facts: dict) -> dict:
    """A fresh failure is a new claim even if its diagnostic facts are identical."""
    stamped = {**facts, "claim": uuid4().hex}
    txn.put_row("unknowns", identity, stamped)
    return stamped


def gap_holds(txn: store.Txn, identity: str, observed: dict | None) -> bool:
    """Compare stored JSON facts without treating true as 1 or false as 0."""
    return store.machine_json(txn.get_row("unknowns", identity)) == store.machine_json(observed)


def retire_gaps(root: Any, proofs: list) -> int:
    """Retire only both the observed claim and the signed document that discharges it."""
    if not proofs:
        return 0
    from ouroboros.task_store import signature

    removed = 0
    with store.open_store(root, write=True) as txn:
        for identity, facts, stamp in proofs:
            if (stamp is not None and gap_holds(txn, identity, facts)
                    and signature(root, facts["task_id"], txn=txn) == stamp):
                txn.delete_row("unknowns", identity)
                removed += 1
    return removed


def retire_workspace_admission_gaps(root: Any, proofs: list, *, absent_phases: tuple) -> None:
    """Discharge claims selected by the preparation owner, allowing absence only for its admitted/uncertain phases."""
    from ouroboros.store_import import OCCUPIED
    from ouroboros.task_store import signature

    def nonce(value):
        return isinstance(value, str) and len(value) == 32 and all(c in "0123456789abcdef" for c in value)

    retire_gaps(root, [proof for proof in proofs if proof[2] is not ABSENT_GAP_TASK])
    # The old task:<id> writer carried the preparation nonce, but not a separate claim nonce.
    absent = [(identity, facts) for identity, facts, stamp in proofs if stamp is ABSENT_GAP_TASK
              and facts.get("phase") in absent_phases and nonce(facts.get("preparation_token"))
              and ((identity == f"workspace-admission:{facts['task_id']}" and nonce(facts.get("claim")))
                   or (identity == f"task:{facts['task_id']}"
                       and facts.keys() == {"task_id", "reason", "phase", "preparation_token"}))]
    if not absent:
        return
    with store.open_store(root, write=True) as txn:
        occupied = txn.meta(OCCUPIED)
        if occupied is not None and not isinstance(occupied, dict):
            raise StoreError("task result occupied identities are unreadable")
        for identity, facts in absent:
            tid = facts["task_id"]
            if (tid not in (occupied or {}) and gap_holds(txn, identity, facts)
                    and signature(root, tid, txn=txn) is None and txn.body_text(tid) is None):
                txn.delete_row("unknowns", identity)


def read_gap_task(root: Any, task_id: str, *, distinguish_absence: bool = False) -> tuple:
    """A strict, schema-admitted snapshot. An index with no readable body is never absence."""
    from ouroboros.task_result_schema import task_result_schema_refusal
    from ouroboros.task_results import load_task_result, validate_task_id

    try:
        if distinguish_absence and validate_task_id(task_id) != task_id:
            return None, None
        row, stamp = load_task_result(root, task_id, strict=True, signed=True)
    except (OSError, ValueError, StoreError):
        return None, None
    if distinguish_absence and row is None and stamp is None:
        return None, ABSENT_GAP_TASK
    return (row, stamp) if not task_result_schema_refusal(row) else (None, None)


def recover_result_gaps(root: Any, gaps: dict) -> int:
    """Recheck even a task no longer in the source set; absence and corruption settle no read."""
    proofs = []
    for identity, facts in gaps.items():
        tid = gap_task(identity, facts, RESULT_READ_GAP, _LEGACY_RESULT_READ_REASONS)
        if tid and (stamp := read_gap_task(root, tid)[1]) is not None:
            proofs.append((identity, facts, stamp))
    return retire_gaps(root, proofs)


def result_memberships(row: dict) -> set[str]:
    """The result-owning writers share these predicates, including direct patches."""
    names = set()
    if row.get("status") in {"running", "interrupted"} and not discharged_retry_latch(row):
        names.add("nonterminal")
    checkpoint = row.get("root_phase_checkpoint")
    checkpoint = checkpoint if isinstance(checkpoint, dict) else {}
    if checkpoint.get("post_task_synthesis"):
        from ouroboros.post_task_checkpoint import post_task_synthesis_is_open
        if post_task_synthesis_is_open(checkpoint["post_task_synthesis"]):
            names.add("synthesis")
    if (row.get("canonical_terminal_projection_origin") == "terminal_transition"
            or isinstance(row.get("canonical_terminal_projection_ready"), dict)):
        from ouroboros.terminal_projection import terminal_projection_owed
        if terminal_projection_owed(str(row.get("task_id") or ""), row):
            names.update(("synthesis", "terminal_projection"))
    if row.get("delegated_runs_unreconciled"):
        names.add("delegated_runs")
    if row.get("child_ref_promotion"):
        from ouroboros.observability import _has_pending_ref_promotion
        if _has_pending_ref_promotion(row["child_ref_promotion"]):
            names.add("promotions")
    if row.get("pause_notices"):
        names.add("pause_notices")
    quizzes = row.get("owner_quiz")
    if isinstance(quizzes, dict):
        from ouroboros.owner_quiz import quiz_needs_retention
        if any(quiz_needs_retention(block, (str(row.get("task_id") or ""), qid)) for qid, block in quizzes.items()):
            names.add("owner_questions")
    if row.get("payload_release"):
        from ouroboros.payload_release_state import flagged
        if flagged(row):  # an open owner's choice, a decided move or a held staging (Storage -> Free)
            names.add("payload_offers")
    return names


def result_facts(row: dict) -> dict:
    return {key: row[key] for key in _FACT_COLUMNS if row.get(key)}


def pending_drive(root: Path, task_id: str, document: dict) -> bool | None:
    """None preserves a writer's membership; import has no previous membership."""
    from ouroboros.headless import terminal_task_files_ready
    from ouroboros.task_status import SETTLED_STATUSES

    status = document.get("status")
    if status in {"running", "interrupted"}:
        return not discharged_retry_latch(document) or _has_retry_drive_source(root, task_id, document)
    if status in SETTLED_STATUSES:
        try:
            return not terminal_task_files_ready(root, {**document, "id": task_id}, document)
        except Exception:
            return True  # unknown readiness keeps the drive pending
    return None


def _has_retry_drive_source(root, task_id, document):
    """Retiring a false cancel latch is not proof of adoption of a physical drive."""
    from ouroboros.confined_files import physical_path
    from ouroboros.task_custody import child_drive_candidates, own_child_drives
    from ouroboros.workspace_capture_result import restored_store_spellings

    try:
        spellings = restored_store_spellings(root)
        return (any(physical_path(spellings, path) != spellings[0] for path in child_drive_candidates(document))
                or bool(own_child_drives(root, task_id, strict=True, spellings=spellings)))
    except (OSError, ValueError, RuntimeError):
        return True  # an unknown source still needs custody; explicit handoff rows are separate


def pending_drive_rule(txn: store.Txn, current: dict, updated: dict) -> bool:
    """A status outside the drive lifecycle keeps its previous membership."""
    task_id = str(updated.get("task_id") or current.get("task_id") or "")
    pending = pending_drive(Path(txn.root), task_id, updated)
    return bool(txn.row(task_id, "pending_drive")) if pending is None else pending


def drive_started(root: Any, task: dict) -> None:
    """Pool handoff: publish before the child can write anything or die."""
    tid = str(task.get("id") or task.get("task_id") or "")
    if tid:
        # The worker uses drive_root or the pool root, not the intended fork or a copied-back locator.
        handoff = task.get("_phase_generation")
        placement = {"execution_drive_root": str(task.get("drive_root") or root), "handoff": handoff} if handoff else {}
        add(root, "pending_drives", tid, {**result_facts(task), "task_id": tid, **placement})


def explicit_capture_debt(debt: dict | None) -> bool:
    """Only a recorded handoff or first write may supersede a historical fallback."""
    debt = debt or {}
    return debt.get("capture_started") is True or bool(debt.get("handoff") and debt.get("execution_drive_root"))


def capture_gap_keeps_debt(debt: dict | None) -> bool:
    """Legacy result facts came from import/export and from real handoffs.

    They cannot authorize a new capture, but a historical gap cannot pay them either.
    Only positively derived rows (including old directory-discovery rows) retire on a gap.
    """
    return debt is not None and (explicit_capture_debt(debt) or not (
        debt.get("discovery_only") is True or (
            set(debt) <= {*_FACT_COLUMNS, "drives"} and isinstance(debt.get("drives"), list))))


def capture_gap_owes_debt(row: dict, debt: dict | None) -> bool:
    from ouroboros.headless_status import CAPTURE_GAP_RETIRED_SOURCE

    return (capture_gap_keeps_debt(debt) and row.get("status") in {"completed", "failed"}
            and row.get("artifact_status") == "missing"
            and (row.get("workspace_capture_gap") == CAPTURE_GAP_RETIRED_SOURCE
                 or any(item.get("kind") == "workspace_capture_history" for item in row.get("artifacts") or [])))


def drive_capture_started(txn: store.Txn, task_id: str, row: dict) -> bool:
    """Keep a real capture owed and say whether an earlier write might have left bytes."""
    from ouroboros.terminal_time import task_attempt_witness

    debt = txn.get_row("pending_drives", task_id)
    if debt is not None and debt.get("capture_started") is True:
        return True
    txn.put_row("pending_drives", task_id, {**(debt if debt is not None else result_facts(row)),
        "task_id": task_id, "capture_started": True, "capture_attempt": task_attempt_witness(row),
        **({"capture_only": True} if debt is None else {})})
    return False


def drive_finished(root: Any, task: dict, row: dict | None = None, *, recheck: bool = False,
                   expected_debt: dict | None = None) -> bool:
    """Retire a terminal receipt; boot compares the selected explicit debt independently of the task body."""
    from ouroboros.headless import terminal_task_files_ready
    from ouroboros.task_results import load_task_result
    from ouroboros.task_status import SETTLED_STATUSES

    tid = str(task.get("id") or task.get("task_id") or "")
    try:
        row = row if row is not None else load_task_result(root, tid, strict=True)
    except (OSError, ValueError, StoreError):
        return False  # an unreadable result keeps the drive pending: recovery decides later
    if row and row.get("status") in SETTLED_STATUSES and terminal_task_files_ready(Path(root), task, row):
        with store.open_store(root, write=True) as txn:
            debt = txn.get_row("pending_drives", tid)
            if capture_gap_owes_debt(row, debt):
                return False  # a historical gap pays neither a separate handoff nor ambiguous old facts
            if recheck:
                from ouroboros.headless import _startup_capture_state, _same_startup_capture_owner

                live = txn.load(tid) or {}
                if (not _same_startup_capture_owner(row, live)
                        or _startup_capture_state(row) != _startup_capture_state(live)
                        or debt != expected_debt):
                    return False
            txn.delete_row("pending_drives", tid)
            txn.conn.execute("UPDATE tasks SET pending_drive=0 WHERE task_id=?", (tid,))
        return True
    return False


def result_rows(root: Any, name: str, *, exclude=(), ids: Iterable[str] | None = None):
    """Read only addressed candidates (``ids``: a pass's own selection of NAME's members), their
    documents in ONE read (``task_results.admitted_results``); a member that read leaves out (absent,
    refused) or a batch the store could not answer whole is read on its own, strictly, so unreadable
    members remain repair gaps exactly as before and one damaged body never hides the others."""
    import logging
    from ouroboros.task_results import admitted_results, load_task_result
    wanted = [tid for tid in (members(root, name) if ids is None else ids) if tid not in exclude]
    try:
        batch = admitted_results(root, wanted)
    except Exception:  # the batch proves nothing about any one member: each is read on its own below
        batch = {}
    for tid in wanted:
        try:
            row = batch.get(tid) or load_task_result(root, tid, strict=True)
        except (OSError, ValueError, StoreError) as exc:
            record_gap(root, f"{RESULT_READ_GAP}:{tid}", task_id=tid, reason=type(exc).__name__)
            logging.getLogger(__name__).warning("Obligation %s/%s is unreadable", name, tid)
        else:
            if row:
                yield row
            else:
                record_gap(root, f"{RESULT_READ_GAP}:{tid}", task_id=tid, reason="result_missing")


def _instant(value: Any) -> datetime.datetime | None:
    try:
        stamp = datetime.datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=datetime.timezone.utc)


class DutyRest:
    """One pass of a periodic duty over its addressed members, with durable rests.

    A member the duty cannot progress now gets a typed outcome (``wait``) in the record set
    ``duty_rest``, id ``<duty>:<task_id>``: what it waits on, with the inputs whose change could
    let it progress -- the task row's signature (``write_seq``, ``updated_at``: every write of the
    task moves it, so a new fact on the task always counts), the stamps of external inputs the
    duty names, and an existing persisted retry instant (``due_at``). While they all hold, the
    next pass selects the member without reading its body and writes nothing; the first change
    puts it back exactly once. A rest never retires the debt: the member stays in its set and
    every other reader still sees it; no attempt count or elapsed time decides anything here.
    ``candidates`` maps each member to its own input stamps (or ``name`` reads a set's members);
    ``wake`` names outcomes this pass examines anyway (work a restart re-establishes in memory).
    """

    def __init__(self, root: Any, duty: str, candidates: dict | None = None, *, name: str = "",
                 inputs: dict | None = None, now: str | None = None, wake: Iterable[str] = (),
                 partial: bool = False) -> None:
        from ouroboros.utils import utc_now_iso

        self.root, self.duty, self.inputs = Path(root), _check_name(duty), dict(inputs or {})
        prefix = self.duty + ":"
        self.candidates = {str(tid): dict(facts or {}) for tid, facts in (candidates or {}).items()}
        self.signatures: dict[str, list | None] = {}
        self.marks: dict[str, dict] = {}
        self.readable = False
        try:
            with store.open_store(self.root, write=False) as txn:
                if name:
                    self.candidates = {str(tid): {} for tid in members_in(txn, name)}
                self.signatures = {record["task_id"]: [record["write_seq"], record["updated_at"]] for record in
                                   txn.conn.execute("SELECT task_id, write_seq, updated_at FROM tasks WHERE task_id IN "
                                                    "(SELECT value FROM json_each(?))", (json.dumps(sorted(self.candidates)),))}
                # A partial pass owns only its addressed members; other rests stay untouched.
                where, params = ("id IN (SELECT value FROM json_each(?))",
                                 (json.dumps([prefix + tid for tid in self.candidates]),)) if partial else (
                                     "id>=? AND id<?", (prefix, self.duty + ";"))
                self.marks = {record["id"][len(prefix):]: json.loads(record["facts"]) for record in txn.conn.execute(
                    "SELECT id, facts FROM obligations WHERE set_name=? AND " + where, (REST_SET, *params))}
                self.readable = True
        except StoreError:
            if name:
                raise  # the set's members are unknown: the duty cannot pass
            self.signatures, self.marks = {}, {}  # unknown rests prove nothing: every candidate is examined
        now_at, wake = _instant(now or utc_now_iso()), set(wake)
        self.resting = {tid: mark for tid, mark in self.marks.items()
                        if tid in self.candidates and self._holds(tid, mark, now_at, wake)}
        self.examine = [tid for tid in self.candidates if tid not in self.resting]
        self._outcomes: dict[str, dict] = {}

    def _holds(self, tid: str, mark: dict, now_at: datetime.datetime | None, wake: set) -> bool:
        current = {**self.inputs, **self.candidates[tid]}
        due = _instant(mark.get("due_at")) if mark.get("due_at") else None
        return (self.readable and mark.get("signature") == self.signatures.get(tid) and not wake & set(mark.get("waits_on") or ())
                and all(current.get(key) == value for key, value in (mark.get("inputs") or {}).items())
                and (not mark.get("due_at") or (due is not None and now_at is not None and due > now_at)))

    def wait(self, task_id: str, *waits_on: str, due_at: str | None = None, inputs: Iterable[str] = (),
             report: dict | None = None, absent: bool = False) -> None:
        """TASK_ID, examined this pass, cannot progress until what it WAITS_ON changes; ``inputs``
        names the pass's external stamps the outcome depends on (a member's own always count);
        ``report`` is what the duty states while it rests. ``absent`` requires a successful
        read that found no row, never a failed/unavailable read."""
        tid = str(task_id)
        if (not self.readable or tid not in self.candidates or not waits_on
                or (self.signatures.get(tid) is None) != absent):
            return
        stamps = {**{key: self.inputs[key] for key in inputs if key in self.inputs}, **self.candidates[tid]}
        self._outcomes[tid] = {"task_id": tid, "signature": self.signatures.get(tid), "waits_on": sorted(set(waits_on)),
                               **({"inputs": stamps} if stamps else {}), **({"due_at": str(due_at)} if due_at else {}),
                               **({"report": dict(report)} if report else {})}

    def commit(self, *, confirm: Iterable[str] = ()) -> int | None:
        """Write the pass's new outcomes and drop the rests of members that left, in one write
        transaction; an outcome whose task was written after its selection is not recorded (that
        write already puts the member back). Nothing new: nothing is written. A rest is never
        authority, so a store that cannot take it leaves the members to the next pass.
        ``confirm`` revalidates selected signatures and returns the absent-owner arrival marker
        for a process input latch; a racing write or unreadable store returns None."""
        import logging

        outcomes = {tid: facts for tid, facts in self._outcomes.items() if self.marks.get(tid) != facts}
        departed = [tid for tid in self.marks if tid not in self.candidates]
        confirm = tuple(confirm)
        if not outcomes and not departed and not confirm:
            return
        try:
            with store.open_store(self.root, write=bool(outcomes or departed)) as txn:
                valid = self.readable
                signatures = {row["task_id"]: [row["write_seq"], row["updated_at"]] for row in txn.conn.execute(
                    "SELECT task_id, write_seq, updated_at FROM tasks WHERE task_id IN (SELECT value FROM json_each(?))",
                    (json.dumps(sorted(set(confirm) | set(outcomes))),))}
                for tid in confirm:
                    valid = valid and signatures.get(tid) == self.signatures.get(tid)
                for tid in departed:
                    txn.delete_row(REST_SET, f"{self.duty}:{tid}")
                for tid, facts in outcomes.items():
                    if signatures.get(tid) == facts["signature"]:
                        txn.put_row(REST_SET, f"{self.duty}:{tid}", facts)
                    else:
                        valid = False
                return int(txn.meta(COST_ARRIVALS) or 0) if valid else None
        except StoreError:
            logging.getLogger(__name__).debug("Duty %s rests not recorded this pass", self.duty, exc_info=True)
