"""Access paths over open money rows. None decides settlement or execution custody."""
from __future__ import annotations

import json

from ouroboros._usage_rows import REVIEW_CUSTODY_KEYS
from ouroboros.store_capture import Captured, capture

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
INDEXES = {name: f"CREATE INDEX IF NOT EXISTS {name} ON attempts({keys}) WHERE {predicate}"
           for name, keys, predicate in (
               (ROOT_INDEX, "root_task_id, task_id", OPEN),
               (HANDOFF_ROOT_INDEX, "root_task_id", AWAITING_ANSWER),
               (RECEIVER_PID_INDEX, RECEIVER_PID_KEY, f"{RECEIVERS} AND {BOUND_RECEIVER}"),
               (RECEIVER_ROOT_INDEX, "root_task_id", RECEIVERS))}


def index_clause(conn, name: str) -> str:
    """Address the purpose-built index, or keep the same read on a pre-upgrade store."""
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='index' AND name=?", (name,)).fetchone():
        return f" INDEXED BY {name}"
    return ""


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


def upgrade_working_index(conn) -> str:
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
        conn.execute(WORKING_DDL)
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
