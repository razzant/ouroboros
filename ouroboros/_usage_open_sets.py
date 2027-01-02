"""Indexed selections for money recovery, custody and projection debt."""
from __future__ import annotations

import json
import logging
import sqlite3
from typing import Callable

from ouroboros._usage_rows import REVIEW_CUSTODY_KEYS
from ouroboros.credit_admission_evidence import HOST_REFUSAL, host_refused_create
from ouroboros.store_capture import Captured, capture

log = logging.getLogger(__name__)

ACTIVE = "state IN ('reserved','dispatched','unresolved')"
AWAITING_ANSWER = "state IN ('dispatched','unresolved')"
OPEN = f"({ACTIVE} OR (state='settled' AND settle_reason='abandoned'))"
BOUND_RECEIVER = "COALESCE(local_answer_consumer_id, '') <> '' AND task_attempt IS NOT NULL"
# `validate_task_id` rejects the `:` in system scopes. A NULL typed ID can still name a legacy task in extra.
_TASK_RESULT_SCOPE = "COALESCE(task_id, '') NOT GLOB 'system:*'"
# Zero is only the lookup bucket for an untyped PID; the full row still supplies the witness.
RECEIVER_PID_KEY = "COALESCE(local_answer_owner_pid, 0)"
# An abandoned row can still name a bound receiver, with a legacy PID in extra.
# Unbound senders need a PID and an open send; a typed system scope cannot record their retirement.
RECEIVERS = (f"{OPEN} AND (({AWAITING_ANSWER} AND local_answer_owner_pid IS NOT NULL AND {_TASK_RESULT_SCOPE})"
             f" OR ({BOUND_RECEIVER}))")
ABANDONED_ENGINE = "state='settled' AND settle_reason='abandoned' AND provider='claudexor'"
WORKING = f"{OPEN} AND ({ACTIVE} OR provider='claudexor')"
REMOTE = f"{WORKING} AND provider='claudexor'"
_NOT_REVIEW = " AND ".join(f"COALESCE({column}, '') = ''" for column in REVIEW_CUSTODY_KEYS)
# Terminal recovery needs a task result.
_DUTY_ROWS = f"COALESCE(kind, 'attempt') = 'attempt' AND {_NOT_REVIEW} AND {_TASK_RESULT_SCOPE}"
_CLOSED_OUTCOMES = ("terminal", "operation_gone")
# A malformed legacy JSON value is never evidence that the operation ended.
_CLOSED_FACT = ("CASE WHEN json_valid(extra) THEN "
                f"COALESCE(json_extract(extra, '$.recovery.outcome'), '') IN {_CLOSED_OUTCOMES} ELSE 0 END")
RECOVERABLE = f"{WORKING} AND {_DUTY_ROWS} AND ({ACTIVE} OR NOT ({_CLOSED_FACT}))"

# Seek past rows outside the cost duty without excluding them from remote stops.
# SQLite maintains typed exclusions; older writers invalidate the hint by advancing revision.
CLOSED_REVISION = "cost_recovery_closed_revision"
_COST_CLOSED = (f"CASE WHEN NOT ({_DUTY_ROWS}) OR ({ABANDONED_ENGINE} AND {CLOSED_REVISION}=revision)"
                " THEN 1 ELSE 0 END")

ROOT_INDEX = "attempts_open_root"
HANDOFF_ROOT_INDEX = "attempts_open_handoff_root"
RECEIVER_PID_INDEX = "attempts_open_receiver"
RECEIVER_ROOT_INDEX = "attempts_open_receiver_root"
WORKING_INDEX = "attempts_open_working_v2"
WORKING_DDL = (f"CREATE INDEX {WORKING_INDEX} ON attempts({_COST_CLOSED}, provider, seq, task_id, attempt_id)"
               f" WHERE {WORKING}")
PROJECTION_TASK_INDEX = "attempts_projection_task"
PROJECTION_ROOT_INDEX = "attempts_projection_root"
# Projection debt also uses imported aggregates, and a wave alone is not review custody.
_PROJECTION_ROWS = f"COALESCE(kind, 'attempt') IN ('attempt', 'usage_baseline_group') AND {_NOT_REVIEW}"
_CORRECTED_SESSION = "kind='subscription_session' AND revision>1"
_PROJECTION_KEYS = (
    (PROJECTION_TASK_INDEX, "task_id", _PROJECTION_ROWS),
    # A same-ID attempt is already found by task. A NULL task can still owe its root.
    (PROJECTION_ROOT_INDEX, "root_task_id", f"{_PROJECTION_ROWS} AND root_task_id IS NOT task_id"),
    # Custody owes an ordinary session's refresh; only a corrected one has a second revision.
    ("attempts_corrected_task", "task_id", _CORRECTED_SESSION),
    ("attempts_corrected_root", "root_task_id", _CORRECTED_SESSION),
)
INDEXES = {name: f"CREATE INDEX IF NOT EXISTS {name} ON attempts({keys}) WHERE {predicate}"
           for name, keys, predicate in (
               (ROOT_INDEX, "root_task_id, task_id", OPEN),
               (HANDOFF_ROOT_INDEX, "root_task_id", AWAITING_ANSWER),
               (RECEIVER_PID_INDEX, RECEIVER_PID_KEY, f"{RECEIVERS} AND {BOUND_RECEIVER}"),
               (RECEIVER_ROOT_INDEX, "root_task_id", RECEIVERS),
               *_PROJECTION_KEYS)}


def decode_selected(captured: Captured, decode: Callable, *, unreadable: set[str] | None):
    """Decode a selected set through the store's codec; ordinary reads must remain complete.
    A recovery caller may collect unreadable JSON row ids and keep the work owed without exposing the payload.
    """
    rows = []
    for record in captured.rows(key=lambda record: record["seq"]):
        try:
            rows.append(decode(record))
        except json.JSONDecodeError:
            if unreadable is None:
                raise
            unreadable.add(record["attempt_id"])
    return rows


def indexed_model_evidence(row):
    failure = row.get("physical_failure")
    return row.get("interruption_cause") or isinstance(failure, dict) and HOST_REFUSAL in failure


def index_interruption(txn, row):
    """The same addressed pass finds a local release or an interrupted operation outside the task index."""
    if (row.get("provider") == "claudexor" and indexed_model_evidence(row)
            and (str(row.get("task_id")).startswith("system:") or any(row.get(k) for k in REVIEW_CUSTODY_KEYS))):
        due = expired_model_call(row) or host_refused_create(row, row["attempt_id"])
        txn.set_meta("expired_model:" + row["attempt_id"], True if due else None)


def seed_interruptions(txn, stop_requested):
    """Keep good entries on a partial upgrade, retrying at boot until every open row was readable."""
    if txn.meta("expired_models_indexed"):
        return "present"
    sql = (f"SELECT attempt_id FROM attempts INDEXED BY attempts_open WHERE {OPEN} AND {AWAITING_ANSWER} "
           f"AND provider='claudexor' AND NOT ({_TASK_RESULT_SCOPE} AND {_NOT_REVIEW})")
    complete = True
    for key, in txn.conn.execute(sql):
        if stop_requested and stop_requested():
            raise sqlite3.OperationalError("index build stopped")
        try:
            row = txn.attempt(key)
        except json.JSONDecodeError:
            log.warning("Invalid extra JSON for usage attempt %r. Interruption index incomplete.", key)
            complete = False
            continue
        index_interruption(txn, row)
    if not complete:
        return "partial"
    txn.set_meta("expired_models_indexed", True)
    return "created"


def expired_model_call(row) -> bool:
    """The sender stopped waiting for this operation, even if its task continues.

    Only the interrupted Vision child can leave a dispatched checkpoint. For an ordinary sender
    wait for its unresolved transition. Old timeout rows predate the explicit cancellation handoff.
    """
    from ouroboros.usage_ledger import WAIT_INTERRUPTION_CAUSES

    cause = row.get("interruption_cause")
    if (cause not in WAIT_INTERRUPTION_CAUSES or row.get("provider") != "claudexor"
            or row.get("category") == "image_generation" or row.get("kind", "attempt") != "attempt"):
        return False
    if row.get("state") == "unresolved":
        failure = row.get("physical_failure")
        if isinstance(failure, dict) and "cancel_pending" in failure:
            return failure["cancel_pending"] is True
        return cause == "host_timeout"
    proof = row.get("local_answer_owner_proof")
    return (row.get("state") == "dispatched" and "physical_failure" not in row
            and isinstance(proof, dict) and proof.get("vision_child") is True
            and bool(proof.get("pid")) and proof["pid"] == row.get("local_answer_owner_pid"))


def index_clause(conn, name: str) -> str:
    """Address the purpose-built index, or keep the same read on a pre-upgrade store."""
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='index' AND name=?", (name,)).fetchone():
        return f" INDEXED BY {name}"
    return ""


def dirty_owners(conn, *, since: int | None) -> list[tuple[str, int]]:
    """Seek a projection witness for each dirty owner, retaining debt on a miss."""
    witness = " OR ".join(
        f"EXISTS (SELECT 1 FROM attempts{index_clause(conn, name)} WHERE {key}=d.owner_id AND {predicate})"
        for name, key, predicate in _PROJECTION_KEYS
    )
    changed = "revision > ? AND " if since is not None else ""
    order = "revision, owner_id" if since is not None else "owner_id"
    return [(row["owner_id"], row["revision"]) for row in conn.execute(
        f"SELECT owner_id, revision FROM dirty_owners AS d WHERE {changed}({witness}) ORDER BY {order}",
        (since,) if since is not None else (),
    )]


def working_select(conn, selection: str, *, remote: bool = False) -> str:
    predicate = REMOTE if remote else RECOVERABLE
    index = index_clause(conn, WORKING_INDEX)
    if index:
        # Both index partitions are still visible to Stop, which seeks on provider.
        predicate += f" AND ({_COST_CLOSED})" + (" IN (0,1)" if remote else "=0")
    return f"SELECT {selection} FROM attempts{index} WHERE {predicate}"


def handoff_select(conn, selection: str) -> str:
    """Seek sent open rows by root; pre-upgrade stores use the same selection through the original index."""
    index = index_clause(conn, HANDOFF_ROOT_INDEX)
    where = AWAITING_ANSWER if index else f"{OPEN} AND {AWAITING_ANSWER}"
    return (f"SELECT {selection} FROM attempts{index or ' INDEXED BY attempts_open'} WHERE {where} "
            "AND root_task_id IN (SELECT value FROM json_each(?))")


def has_closed_fact(recovery) -> bool:
    return isinstance(recovery, dict) and recovery.get("outcome") in _CLOSED_OUTCOMES


def closed_assignment(conn, recovery) -> str:
    """An optional assignment for a writer that also advances the row revision."""
    if has_closed_fact(recovery) and index_clause(conn, WORKING_INDEX):
        return f", {CLOSED_REVISION}=revision+1"
    return ""


def create_read_index(conn, ddl: str, stop_requested: Callable[[], bool] | None = None) -> None:
    """Make the missing index's CREATE interruptible inside its boot write transaction."""
    if stop_requested is not None:
        if stop_requested():
            raise sqlite3.OperationalError("index build stopped")
        # Each callback reacquires the GIL while dialogue and other boot work run.
        conn.set_progress_handler(stop_requested, 100_000)
    try:
        conn.execute(ddl)
        if stop_requested is not None and stop_requested():
            raise sqlite3.OperationalError("index build stopped")  # Small DDL may not reach a VM callback.
    except sqlite3.OperationalError as exc:
        # Interrupted DDL can already have rolled back the transaction.
        if not conn.in_transaction:
            exc.rollback_confirmed = True
        raise
    finally:
        if stop_requested is not None:
            conn.set_progress_handler(None, 0)


def upgrade_working_index(conn, stop_requested: Callable[[], bool] | None = None) -> str:
    """Under the boot write transaction, derive only from open engine rows.

    A rollback writer's revisions still read exactly. On return, refresh those
    rows through the existing index before the first maintenance pass.
    """
    current = index_clause(conn, WORKING_INDEX)
    if not current and not any(info[1] == CLOSED_REVISION for info in conn.execute("PRAGMA table_info(attempts)")):
        conn.execute(f"ALTER TABLE attempts ADD COLUMN {CLOSED_REVISION} INTEGER")
    # To bootstrap on a pre-index store, seek only abandoned settlements. On
    # later boots the surviving index skips revisions already projected.
    source = current or " INDEXED BY attempts_open"
    pending = f" AND ({_COST_CLOSED})=0" if current else ""
    conn.execute(f"UPDATE attempts{source} SET {CLOSED_REVISION}=revision WHERE {WORKING} AND {ABANDONED_ENGINE} "
                 f"AND {_DUTY_ROWS} AND ({_CLOSED_FACT}){pending}")
    if not current:
        create_read_index(conn, WORKING_DDL, stop_requested)
    return "present" if current else "created"


def task_key(task_id, extra) -> str:
    """Match the full row reader's task identity when its string column couldn't carry a legacy literal."""
    return str((json.loads(extra).get("task_id") if extra is not None else task_id) or "")


def linked_tasks(conn, root_task_id: str) -> Captured:
    """One seek per distinct open member, not one read per abandoned attempt.

    Without the optional index, one range scan is cheaper than unindexed seeks.
    Only a NULL typed column needs its legacy payload, which may hold an unusual ID.
    """
    index = index_clause(conn, ROOT_INDEX)
    rows = f"FROM attempts{index} WHERE root_task_id=?1 AND {OPEN}"
    if index:
        next_id = f"SELECT min(task_id) {rows} AND task_id<>''"
        sql = (f"WITH RECURSIVE linked(task_id) AS ({next_id} UNION ALL "
               f"SELECT ({next_id} AND task_id>linked.task_id) FROM linked WHERE task_id IS NOT NULL) "
               "SELECT task_id, NULL AS legacy_task FROM linked WHERE task_id IS NOT NULL")
    else:
        sql = f"SELECT DISTINCT task_id, NULL AS legacy_task {rows} AND task_id<>''"
    sql += f" UNION ALL SELECT task_id, extra {rows} AND task_id IS NULL"
    return capture(conn, sql, (root_task_id,), ("task_id", "legacy_task"))
