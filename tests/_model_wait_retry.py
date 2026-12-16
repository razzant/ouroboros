"""Press Retry on a published wait without replacing its worker-side reader."""


def waiting_model_wait(waiter, *, slot_id=""):
    rows = [row for row in waiter.read_rows().values()
            if row.get("model_wait_owner_id", "") == waiter.owner_id
            and row.get("task_attempt") == waiter.attempt and row.get("state") == "waiting"
            and (row.get("review_operation") or {}).get("slot_id", "") == slot_id]
    assert len(rows) <= 1, rows
    return rows[0] if rows else None


def retry_model_wait(waiter, *, slot_id=""):
    from ouroboros.gateway.task_model_wait import _decide

    row = waiting_model_wait(waiter, slot_id=slot_id)
    assert row is not None, "Retry needs the owner's published wait"
    wait_id = row["wait_id"]
    response = _decide(waiter.canonical_root, {
        "decision_id": f"model_wait:{waiter.task_id}:{wait_id}",
        "action": "retry", "revision": row["revision"], "request_id": "retry-test",
    })
    assert response.status_code == 202, response.body
    return wait_id


def assert_model_wait_retried(waiter, wait_id):
    row = waiter.read_rows()[wait_id]
    assert (row["state"], row["resolution"], row["applied_request_id"]) == (
        "resolved", "retry_requested", "retry-test")
    assert "pending_action" not in row
