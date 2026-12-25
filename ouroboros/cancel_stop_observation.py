"""Fresh addressed Stop observations for an in-flight tool, without opening derived task bodies."""
from __future__ import annotations

from contextlib import ExitStack

from ouroboros import cancel_intents as intents_owner, store
from ouroboros.store_hot_facts import VERSION, own_document, statuses
from ouroboros.task_results import STATUS_CANCELLED, STATUS_CANCEL_REQUESTED, validate_task_id


def _stop_row(txn: store.Txn, task_id: str, *, modern: bool) -> tuple | None:
    """Status, parent and row validity from the writer's own snapshot. Only an underived row needs its body."""
    tid = validate_task_id(task_id)
    columns = ("status", "parent_task_id")
    row = txn.row(tid, *columns, "control_valid") if modern else txn.row(tid, *columns)
    if row is None or (modern and row[2] is not None):
        return row
    document, _ = own_document(tid, txn.body_text(tid))
    if document is None:
        return row[0], "", False
    status = document.get("status")
    return row[0], str(document.get("parent_task_id") or "").strip(), isinstance(status, str) and bool(status.strip())


def _status_reason(status: str | Exception | None) -> str:
    if status is None or isinstance(status, Exception):
        return "stop_unreadable"
    return "task_cancelled" if status == STATUS_CANCELLED else ""


def live_stop_reason(root, task_id: str, *, tree_root_id: str) -> str:
    """One active projection followed by at most one current-store lease on the derived path.

    No reader holds a projection lock or keeps a verdict between polls. Read task status after the
    projection: an intent already retired by settlement cannot hide the cancelled status it left.
    A real legacy latch goes to the existing reciprocal-retry proof, outside this read transaction.
    """
    task_id = validate_task_id(task_id)
    intents, unseen = intents_owner.read_active_intents(root)
    exact = intents.get(task_id)
    if exact is not None and intents_owner.stop_policy(exact) == intents_owner.STOP_POLICY_IMMEDIATE:
        return "cancelled"

    with ExitStack() as readers:
        txn, modern = None, False

        def read(tid):
            nonlocal txn, modern
            if txn is None:
                txn = readers.enter_context(store.open_store(root, write=False))
                modern = int(txn.meta("schema_version") or VERSION) >= VERSION
            return _stop_row(txn, tid, modern=modern)

        # A Stop at the bound root needs no store access. If the cascade walk needs
        # our own parent, reuse that row for the status check in this same snapshot.
        own = None

        def parent_of(tid):
            nonlocal own
            row = read(tid)
            if row is None or not row[2]:
                raise intents_owner.CancelIntentLineageIndeterminate(f"the lineage row of {tid} is unreadable")
            if tid == task_id:
                own = row
            return str(row[1] or "").strip()

        if intents_owner.ancestor_stop_pending(task_id, tree_root_id, intents, unseen, parent_of):
            return "cancelled"
        if own is None:
            own = read(task_id)
        if exact is not None or own is None or own[0] != STATUS_CANCEL_REQUESTED:
            return _status_reason(own[0] if own is not None and own[2] else None)

    if intents_owner.immediate_stop_pending(root, task_id, tree_root_id=tree_root_id):
        return "cancelled"
    return _status_reason(statuses(root, (task_id,))[task_id])
