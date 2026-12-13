"""Outcome observation keeps terminal facts honest and never republishes quiet words."""
import copy
import datetime

import pytest

from ouroboros import task_results
from ouroboros.store import StoreBusy
from ouroboros.task_results import write_task_result
from supervisor import queue_schedules as store, schedule_occurrence as occurrence, schedule_view
from tests.test_schedule_occurrence import q, _row, _rows  # noqa: F401


def history(host, task_id="last", **extra):
    row = {"id": "s1", "enabled": False, "trigger": {"type": "once", "run_at": "2099-01-01T00:00:00+00:00"},
           "completed_at": "2099-01-01T00:00:00+00:00", "last_task_id": task_id, "task": {"text": "Check"}, **extra}
    store._write_scheduled_tasks({"tasks": [row]}, host.root)
    return row


@pytest.mark.parametrize("status,silent,notice,summary,sent,quiet,line", [
    ("failed", False, "", "", False, False, "Own final line"),
    ("cancelled", False, "", "", False, False, "Own final line"),
    ("rejected_duplicate", False, "", "", False, False, "Own final line"),
], ids=["failed", "cancelled", "duplicate"])
def test_settled_outcomes_are_strictly_read_off_lock_on_disabled_consumed_rows(q, monkeypatch, status, silent, notice, summary, sent, quiet, line):  # noqa: F811
    history(q)
    write_task_result(q.root, "last", status, result="Private first line\nOwn final line", wake_silent=silent,
                      terminal_host_notice=notice, _terminal_observed=True,
                      **{k: v for k, v in (("wake_summary", summary), ("owner_message_sent", sent)) if v})
    reader, reads = task_results.load_task_result, []
    def read(root, tid, **kw):
        reads.append((tid, kw, q.queue._queue_lock._is_owned()))
        return reader(root, tid, **kw)
    monkeypatch.setattr(task_results, "load_task_result", read)
    q.queue.check_scheduled_tasks()
    outcome = _rows(q)["s1"]["last_outcome"]
    assert outcome == {"task_id": "last", "state": status, "quiet": quiet, "notice": bool(notice),
                       "ended_at": outcome["ended_at"], "line": line, "chat_id": None, "report_only": False}
    assert outcome["ended_at"] and reads == [("last", {"strict": True, "signed": True}, False)]
    path = q.root / "state/scheduled_tasks.json"
    before = path.read_bytes(), path.stat().st_mtime_ns
    q.queue.init(q.root)  # a process restart needs no in-memory cache to remember the result
    q.queue.check_scheduled_tasks()
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before and len(reads) == 1


@pytest.mark.parametrize("report_only", [True, False])
def test_old_excerpt_waits_for_classification_then_reuses_the_settled_runs_facts(q, monkeypatch, report_only):  # noqa: F811
    from tests.test_schedule_report_door import run_metadata, ceiling

    old_excerpt = "Earlier run's recorded words."
    history(q, task={"text": "Check", "chat_id": 1}, last_outcome={
        "task_id": "last", "state": "completed", "line": old_excerpt, "quiet": report_only})
    now = datetime.datetime.now(datetime.timezone.utc)
    fields = {"metadata": run_metadata(), "task_contract": {"capability_ceiling": ceiling()}} if report_only else {}
    write_task_result(q.root, "last", "completed", result=old_excerpt, chat_id=4477, **fields)
    real, reads = task_results.load_task_result, []

    def unavailable(*args, **kwargs):
        reads.append("busy")
        raise StoreBusy("result not yet readable")

    monkeypatch.setattr(task_results, "load_task_result", unavailable)
    q.queue.check_scheduled_tasks()
    view = schedule_view.decorate(_rows(q)["s1"], now)
    assert view["outcome"]["state"] == "completed" and view["outcome"]["line"] == ""
    assert view["last_outcome"]["line"] == "" and "chat_id" not in view["outcome"]

    def read(*args, **kwargs):
        reads.append("settled")
        return real(*args, **kwargs)

    monkeypatch.setattr(task_results, "load_task_result", read)
    q.queue.check_scheduled_tasks()
    q.queue.check_scheduled_tasks()
    outcome = schedule_view.decorate(_rows(q)["s1"], now)["outcome"]
    assert outcome["line"] == ("" if report_only else old_excerpt)
    assert outcome["chat_id"] == 4477 and outcome["report_only"] is report_only
    assert reads == ["busy", "settled"]


def test_template_edits_and_active_reenable_classify_from_settled_result_without_idle_reads(q, monkeypatch):  # noqa: F811
    from ouroboros import store as raw_store
    from tests.test_schedule_report_door import run_metadata, ceiling

    now = datetime.datetime.now(datetime.timezone.utc)
    secret = "Private pre-upgrade schedule words."
    history(q, enabled=False, completed_at="", trigger={"type": "cron", "expr": "0 0 * * *"},
            next_run_at="2099-01-01T00:00:00+00:00",
            task={"text": "Legacy check", "chat_id": 1, "metadata": run_metadata(),
                  "task_contract": {"capability_ceiling": ceiling()}},
            last_outcome={"task_id": "last", "state": "completed", "line": secret, "chat_id": 0, "quiet": True})
    edited = q.queue.upsert_scheduled_task({
        **_rows(q)["s1"], "enabled": False, "task": {"text": "Plain modern edit", "chat_id": 1},
    })
    assert "presence" not in edited["task"].get("metadata", {}) and "task_contract" not in edited["task"]
    before_verify = schedule_view.decorate(_rows(q)["s1"], now)
    assert before_verify["outcome"]["line"] == "" and "chat_id" not in before_verify["outcome"]
    q.queue.check_scheduled_tasks()  # missing settled result keeps unclassified privacy intact
    assert "report_only" not in _rows(q)["s1"]["last_outcome"]
    assert schedule_view.decorate(_rows(q)["s1"], now)["outcome"]["line"] == ""

    # Idle disabled cron without actionable pending display data does zero store work;
    # once re-enabled, busy/changed defer and a single off-lock settled read verifies chat_id=0.
    history(q, enabled=False, completed_at="", trigger={"type": "cron", "expr": "0 0 * * *"},
            next_run_at="2099-01-01T00:00:00+00:00", task={"text": "Plain modern edit", "chat_id": 1},
            last_outcome={"task_id": "last", "state": "completed", "line": "", "quiet": True})
    write_task_result(q.root, "last", "completed", result=secret, chat_id=0,
                      metadata=run_metadata(), task_contract={"capability_ceiling": {"schema_version": 1}})
    path = q.root / "state/scheduled_tasks.json"
    before = path.read_bytes(), path.stat().st_mtime_ns
    monkeypatch.setattr(raw_store.Txn, "body_text",
                        lambda *_a, **_k: pytest.fail("idle disabled cron must not read store"))
    q.queue.check_scheduled_tasks()
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    monkeypatch.undo()

    q.queue.upsert_scheduled_task({**_rows(q)["s1"], "enabled": True, "task": {"text": "Plain modern edit", "chat_id": 1}})
    active_before = _rows(q)["s1"]
    real_load, calls = task_results.load_task_result, []

    def busy(*_a, **_kw):
        calls.append(("busy", q.queue._queue_lock._is_owned()))
        raise StoreBusy("busy")

    monkeypatch.setattr(task_results, "load_task_result", busy)
    q.queue.check_scheduled_tasks()
    assert calls == [("busy", False)] and _rows(q)["s1"] == active_before

    def changed(root, tid, **kw):
        calls.append(("changed", q.queue._queue_lock._is_owned()))
        res = real_load(root, tid, **kw)
        if tid == "last" and kw.get("signed") and sum(k == "changed" for k, _ in calls) == 1:
            write_task_result(root, "last", "completed", result=secret, chat_id=0,
                              metadata=run_metadata(), task_contract={"capability_ceiling": {"schema_version": 1}})
        return res

    monkeypatch.setattr(task_results, "load_task_result", changed)
    q.queue.check_scheduled_tasks()
    assert calls == [("busy", False), ("changed", False)] and _rows(q)["s1"] == active_before

    def settled(root, tid, **kw):
        calls.append(("settled", q.queue._queue_lock._is_owned()))
        return real_load(root, tid, **kw)

    monkeypatch.setattr(task_results, "load_task_result", settled)
    q.queue.check_scheduled_tasks()
    assert calls == [("busy", False), ("changed", False), ("settled", False)]
    classified = schedule_view.decorate(_rows(q)["s1"], now)["outcome"]
    assert classified["report_only"] is True and classified["line"] == "" and classified["chat_id"] == 0


_FAILED_RUN = {"audit_status": "ok", "open_run_ids": [], "pending_invocation_ids": [], "undisposed_patch_run_ids": [],
               "terminal_runs": [{"run_id": "run-7c1", "state": "failed", "model": "leaf-m"}]}
_FAILED_LINE = "Confirmed delegated terminal receipts: run-7c1: failed on leaf-m."


@pytest.mark.parametrize("audit,notice,line", [
    (_FAILED_RUN, "", _FAILED_LINE),  # the failed run itself, never an empty custody category
    (_FAILED_RUN, "Host cause.\nSecond detail.", "Host cause."),
    ({**_FAILED_RUN, "terminal_runs": [], "open_run_ids": ["run-a"], "undisposed_patch_run_ids": ["run-b"]}, "",
     "Open delegated execution: run-a."),
], ids=["custody-only", "host-cause-first", "first-debt"])
def test_a_host_notice_gives_the_schedule_its_first_meaningful_line(q, audit, notice, line):  # noqa: F811
    history(q)
    write_task_result(q.root, "last", "failed", result="Private first line\nOwn final line",
                      terminal_host_notice=notice, _terminal_observed=True,
                      **({"delegate_terminal_reconciliation": audit} if audit else {}))
    q.queue.check_scheduled_tasks()
    outcome = _rows(q)["s1"]["last_outcome"]
    assert outcome["notice"] is True and outcome["line"] == line


@pytest.mark.parametrize("initial", ["interrupted", "missing", "error"])
def test_unobserved_results_retry_under_the_same_id(q, monkeypatch, initial):  # noqa: F811
    history(q)
    if initial not in {"missing", "error"}:
        write_task_result(q.root, "last", initial, result="Not final")
    reader = task_results.load_task_result
    if initial == "error":
        def unreadable(*a, **kw):
            raise OSError("read unavailable")
        monkeypatch.setattr(task_results, "load_task_result", unreadable)
    q.queue.check_scheduled_tasks()
    assert "last_outcome" not in _rows(q)["s1"]
    monkeypatch.setattr(task_results, "load_task_result", reader)
    write_task_result(q.root, "last", "completed", result="Settled")
    q.queue.check_scheduled_tasks()
    assert _rows(q)["s1"]["last_outcome"]["line"] == "Settled"
    assert _rows(q)["s1"]["last_outcome"]["ended_at"] is None  # updated_at is not a finish time


def test_result_observed_for_an_old_task_cannot_overwrite_a_new_last_run(q, monkeypatch):  # noqa: F811
    history(q)
    write_task_result(q.root, "last", "completed", result="Old")
    reader = task_results.load_task_result
    def read(root, tid, **kw):
        result = reader(root, tid, **kw)
        data = store.load_schedule_store(root)
        data["tasks"][0]["last_task_id"] = "new"
        store._write_scheduled_tasks(data, root)
        return result
    monkeypatch.setattr(task_results, "load_task_result", read)
    q.queue.check_scheduled_tasks()
    assert _rows(q)["s1"]["last_task_id"] == "new" and "last_outcome" not in _rows(q)["s1"]
    monkeypatch.setattr(task_results, "load_task_result", reader)
    write_task_result(q.root, "new", "completed", result="New")
    q.queue.check_scheduled_tasks()
    assert _rows(q)["s1"]["last_outcome"]["line"] == "New"


def test_disabled_history_publishes_only_the_current_terminal_revision(q, monkeypatch):  # noqa: F811
    from tests.test_schedule_receipt_reads import _after_receipt

    history(q)
    write_task_result(q.root, "last", "completed", result="Old preview")
    seen = _after_receipt(monkeypatch, "last", lambda: write_task_result(
        q.root, "last", "completed", wake_summary="Updated preview"))
    q.queue.check_scheduled_tasks()
    assert seen and "last_outcome" not in _rows(q)["s1"]
    q.queue.check_scheduled_tasks()
    assert _rows(q)["s1"]["last_outcome"]["line"] == "Updated preview"


@pytest.mark.parametrize(("enabled", "failure"), [
    pytest.param(False, "changed", id="disabled-one-changed"),
    pytest.param(False, "batch-busy", id="disabled-batch-busy"),
    pytest.param(True, "changed", id="future-enabled-one-changed"),
    pytest.param(True, "batch-busy", id="future-enabled-batch-busy"),
    pytest.param(True, "inventory-busy", id="future-enabled-inventory-busy"),
    pytest.param(True, "inventory-uninspectable", id="future-enabled-inventory-uninspectable"),
    pytest.param(True, "inventory-error", id="future-enabled-inventory-error"),
])
def test_historical_outcomes_use_one_batch_without_retaining_bodies(q, monkeypatch, enabled, failure):  # noqa: F811
    import weakref

    from ouroboros import store as sqlite_store, task_store
    from ouroboros.runtime_limits import BODY_MAINTENANCE_INTERVAL_SEC
    from supervisor import schedule_time
    from tests.test_schedule_responsiveness import automatic_pass, seed_history

    seed_history(q, count=4)
    if enabled:
        data = store.load_schedule_store(q.root)
        for row in data["tasks"]:
            row.update(enabled=True, next_run_at="2099-01-01T00:00:00+00:00")
        store._write_scheduled_tasks(data, q.root)
    reader, verify = task_results.load_task_result, task_store.signatures
    signature, task_versions = task_store.signature, task_store.task_versions
    bodies, probes, singles, body_reads, inventories = {}, [], [], [], []
    warm = False

    class Body(dict):
        pass

    def observe(root, tid, **kw):
        body_reads.append(tid)
        assert not q.queue._queue_lock._is_owned(), "historical body decoded under Q"
        result, stamp = reader(root, tid, **kw)
        if tid == "old-0" and not bodies and not warm:
            write_task_result(root, tid, "completed", wake_summary="Later result")
        body = Body(result)
        bodies[tid] = weakref.ref(body)
        return body, stamp

    def signatures(root, tids):
        assert q.queue._queue_lock._is_owned() and sqlite_store.bounded_wait(1) == 0
        probes.append(set(tids))
        assert bodies and not any(ref() is not None for ref in bodies.values()), "historical bodies survived projection"
        if failure == "batch-busy":
            raise StoreBusy("fixture: batch signature read busy", reason="contention")
        return verify(root, tids)

    def one_signature(root, tid, **kwargs):
        if q.queue._queue_lock._is_owned():
            singles.append(tid)
        return signature(root, tid, **kwargs)

    def versions(root, tids):
        assert not q.queue._queue_lock._is_owned(), "history classification under Q"
        inventories.append(set(tids))
        if failure == "inventory-busy":
            raise StoreBusy("fixture: only the initial classification is busy", reason="contention")
        if failure == "inventory-uninspectable":
            raise StoreBusy("fixture: the inventory header could not be read", reason="uninspectable")
        if failure == "inventory-error":
            raise sqlite_store.StoreError("fixture: classification unavailable; addressed reads still work")
        return task_versions(root, tids)

    with monkeypatch.context() as patch:
        patch.setattr(task_results, "load_task_result", observe)
        patch.setattr(task_store, "signatures", signatures)
        patch.setattr(task_store, "signature", one_signature)
        patch.setattr(task_store, "task_versions", versions)
        automatic_pass()
    historical_ids = {f"old-{i}" for i in range(4)}
    assert not singles and probes == inventories == [historical_ids]
    assert sorted(body_reads) == sorted(historical_ids)
    present = {sid for sid, row in _rows(q).items() if row.get("last_outcome")}
    assert present == (set() if failure == "batch-busy" else {"cron-1", "cron-2", "cron-3"})
    automatic_pass()
    assert _rows(q)["cron-0"]["last_outcome"]["line"] == "Later result"
    cached = _rows(q)
    warm = True
    probes.clear()
    bodies.clear()
    body_reads.clear()
    inventories.clear()
    with monkeypatch.context() as patch:
        patch.setattr(task_results, "load_task_result", observe)
        patch.setattr(task_store, "signatures", signatures)
        patch.setattr(task_store, "signature", one_signature)
        patch.setattr(task_store, "task_versions", versions)
        automatic_pass()
    # A failed inventory must not infer binding status from cached display data.
    recovered = failure in {"inventory-uninspectable", "inventory-error"}
    assert sorted(body_reads) == (sorted(historical_ids) if recovered else [])
    assert not singles and not probes
    assert not any(ref() is not None for ref in bodies.values())
    assert inventories == [historical_ids]
    assert not q.pending and _rows(q) == cached
    if failure.startswith("inventory-"):
        at = schedule_time._WAKES[str(q.root)]["at"]
        assert not schedule_time.pass_due(q.root, at)
        assert schedule_time.pass_due(q.root, at + BODY_MAINTENANCE_INTERVAL_SEC)


@pytest.mark.parametrize("failure", ["contention", "other-store-error", "unsigned"])
def test_future_cron_binding_recovers_after_inventory_error(q, monkeypatch, failure):  # noqa: F811
    from ouroboros import task_store
    from ouroboros.store import StoreError
    from tests.test_schedule_responsiveness import automatic_pass

    _row(q, cron=True, intent={"kind": "system_repo"})
    automatic_pass()
    [task] = q.pending
    tid = task["id"]
    data = store.load_schedule_store(q.root)
    [row] = data["tasks"]
    assert row["last_task_id"] == tid
    row.pop("occurrence")  # accepted legacy binding, without an occurrence on the schedule row
    row.update(next_run_at="2099-01-01T00:00:00+00:00", last_outcome={"task_id": tid, "report_only": False})
    store._write_scheduled_tasks(data, q.root)
    _row(q, "healthy", intent={"kind": "system_repo"})
    receipt = task_results.load_task_result(q.root, tid)["schedule_admission"]
    frozen = copy.deepcopy(receipt["task"])
    frozen["metadata"]["followup_relation"] = {"kind": "unknown"}
    task["metadata"]["followup_relation"] = {"kind": "unknown"}
    write_task_result(q.root, tid, "scheduled", metadata=frozen["metadata"],
                      schedule_admission={**receipt, "task": frozen})

    def unavailable(root, tids):
        assert set(tids) == {tid}
        if failure == "contention":
            raise StoreBusy("fixture: the inventory is busy", reason="contention")
        raise StoreError("fixture: non-contention inventory error")

    reader = task_results.load_task_result

    def without_signature(root, task_id, **kw):
        result = reader(root, task_id, **kw)
        if task_id == tid and kw.get("signed"):
            return result[0], None
        return result

    with monkeypatch.context() as patch:
        patch.setattr(task_store, "task_versions", unavailable)
        if failure == "unsigned":
            patch.setattr(task_results, "load_task_result", without_signature)
        automatic_pass()
    assert [p["metadata"]["schedule_id"] for p in q.pending] == ["s1", "healthy"]
    assert _rows(q)["s1"] == row
    expected = row["followup_relation"] if failure == "other-store-error" else {"kind": "unknown"}
    assert task["metadata"]["followup_relation"] == expected
    assert task_results.load_task_result(q.root, tid)["schedule_admission"]["task"]["metadata"] == task["metadata"]

    automatic_pass()
    saved = task_results.load_task_result(q.root, tid)["schedule_admission"]
    assert saved["token"] == receipt["token"] and saved["task"]["id"] == tid
    assert saved["task"]["metadata"] == task["metadata"]
    assert task["metadata"]["followup_relation"] == row["followup_relation"]
    assert len(q.pending) == 2 and q.pending[0]["id"] == tid


@pytest.mark.parametrize("signed", [True, False], ids=["signed", "unsigned"])
def test_recovered_preview_cannot_erase_a_shared_occurrence_receipt(q, monkeypatch, signed):  # noqa: F811
    from ouroboros import task_store
    from tests.test_schedule_responsiveness import automatic_pass

    _row(q, intent={"kind": "system_repo"})
    automatic_pass()
    tid = q.pending.pop()["id"]
    data = store.load_schedule_store(q.root)
    [owner] = data["tasks"]
    assert owner["occurrence"]["task_id"] == tid
    write_task_result(q.root, tid, "completed", result="Finished once")
    data["tasks"].append({"id": "future", "enabled": True, "last_task_id": tid,
                          "next_run_at": "2099-01-01T00:00:00+00:00",
                          "followup_relation": {"kind": "independent"},
                          "previous_run_open": {"task_id": tid, "since": "then"},
                          "trigger": {"type": "cron", "expr": "* * * * *"}})
    store._write_scheduled_tasks(data, q.root)

    def unavailable(root, tids):
        assert set(tids) == {tid}
        raise StoreBusy("fixture: only the inventory read is unavailable", reason="uninspectable")

    repair, bindings = occurrence.repair_followup_binding, []

    def see_binding(record, **kwargs):
        bindings.append(record["id"])
        return repair(record, **kwargs)

    reader = task_results.load_task_result

    def read(root, task_id, **kw):
        result = reader(root, task_id, **kw)
        return (result[0], None) if not signed and task_id == tid and kw.get("signed") else result

    monkeypatch.setattr(task_store, "task_versions", unavailable)
    monkeypatch.setattr(occurrence, "repair_followup_binding", see_binding)
    monkeypatch.setattr(task_results, "load_task_result", read)
    automatic_pass()
    rows = _rows(q)
    assert not q.pending and "previous_run_open" not in rows["future"]
    if signed:
        assert bindings == ["s1"]  # the alias owes only a preview; s1 still owes reconciliation
        assert "occurrence" not in rows["s1"]
        assert rows["future"]["last_outcome"]["line"] == "Finished once"
    else:
        assert bindings == ["s1", "future"]  # an unsigned terminal body cannot retire either binding
        assert rows["s1"]["occurrence"] == owner["occurrence"]
        assert "last_outcome" not in rows["future"]


@pytest.mark.parametrize("summary", ["", "Проверка завершена.\n42 строки в /tmp/result.csv. Следующий шаг за владельцем."])
def test_due_previous_run_fact_is_set_once_then_cleared(q, summary):  # noqa: F811
    _row(q, intent={"kind": "system_repo"}, cron=True)
    q.queue.check_scheduled_tasks()
    [task] = q.pending
    assert occurrence.record_dispatch_possible(task)
    data = store.load_schedule_store(q.root)
    data["tasks"][0]["next_run_at"] = "2099-01-01T00:00:00+00:00"
    store._write_scheduled_tasks(data, q.root)
    q.queue.check_scheduled_tasks()  # settle admission, but the next cron point is still future
    assert "previous_run_open" not in _rows(q)["s1"]
    data = store.load_schedule_store(q.root)
    data["tasks"][0]["next_run_at"] = "2000-01-01T00:00:00+00:00"
    store._write_scheduled_tasks(data, q.root)
    q.queue.check_scheduled_tasks()
    fact = _rows(q)["s1"]["previous_run_open"]
    assert fact["task_id"] == task["id"] and fact["since"]
    q.queue.check_scheduled_tasks()
    assert _rows(q)["s1"]["previous_run_open"] == fact and len(q.pending) == 1
    q.pending.clear()
    write_task_result(q.root, task["id"], "completed", result="Previous result", wake_summary=summary)
    q.queue.check_scheduled_tasks()
    row = _rows(q)["s1"]
    assert "previous_run_open" not in row
    [next_task] = q.pending
    timing = next_task["metadata"]["schedule_occurrence"]
    assert timing["previous_task_id"] == task["id"]
    assert timing["previous"]["line"] == (summary or "Previous result") and timing["previous"]["state"] == "completed"


@pytest.mark.parametrize("cached_id", ["previous", "older"])
def test_new_claim_copies_only_its_previous_runs_outcome(q, cached_id):  # noqa: F811
    _row(q, intent={"kind": "system_repo"})
    data = store.load_schedule_store(q.root)
    row = data["tasks"][0]
    row["last_task_id"] = "previous"
    row["last_outcome"] = {"task_id": cached_id, "state": "completed", "quiet": True, "line": ""}
    store._write_scheduled_tasks(data, q.root)
    q.queue.check_scheduled_tasks()
    [task] = q.pending
    fact = task["metadata"]["schedule_occurrence"]
    assert fact["previous_task_id"] == "previous"
    assert fact["previous"] == (row["last_outcome"] if cached_id == "previous" else {
        "task_id": "previous", "state": "pending_observation"})
    frozen = copy.deepcopy(task)
    # A republish claim carries its schedule row beside the frozen task (occurrence.view).
    prepared = occurrence._prepare(occurrence.view(_rows(q)["s1"], frozen))
    assert prepared["task"] == frozen and "hold" not in prepared


def test_related_followup_outcome_is_observed_even_when_policy_is_ineligible(q):  # noqa: F811
    history(q, source="task_followup", followup_relation={"kind": "related"},
            followup_origin={"task_id": "missing-origin", "root_task_id": "missing-origin"})
    write_task_result(q.root, "last", "completed", result="Own result" * 30)
    q.queue.check_scheduled_tasks()
    assert _rows(q)["s1"]["last_outcome"]["line"] == ("Own result" * 30)[:160]


def test_outcome_and_liveness_are_host_fields_and_not_fingerprint_fields(q):  # noqa: F811
    _row(q, intent={"kind": "system_repo"})
    row = _rows(q)["s1"]
    forged = {"last_outcome": {"task_id": "fake", "state": "completed"}, "previous_run_open": {"task_id": "fake"}}
    saved = q.queue.upsert_scheduled_task({**row, **forged})
    assert all(key not in saved for key in forged)
    assert occurrence.fingerprint(row) == occurrence.fingerprint({**row, **forged})


@pytest.mark.parametrize("due", [False, True])
def test_previous_run_fact_tracks_that_task_even_if_another_run_is_queued(q, due):  # noqa: F811
    history(q, previous_run_open={"task_id": "last", "since": "then"}, **({
        "enabled": True, "completed_at": "", "trigger": {"type": "once", "run_at": "2000-01-01T00:00:00+00:00"},
    } if due else {}))
    q.pending.extend([{"id": "last"}, {"id": "new", "metadata": {"schedule_id": "s1"}}])
    q.queue.check_scheduled_tasks()
    assert _rows(q)["s1"]["previous_run_open"]["task_id"] == "last"
    q.pending.pop(0)
    q.queue.check_scheduled_tasks()
    assert "previous_run_open" not in _rows(q)["s1"]


def test_unknown_queue_state_cannot_claim_a_live_previous_run(q, monkeypatch):  # noqa: F811
    _row(q, intent={"kind": "system_repo"})
    data = store.load_schedule_store(q.root)
    data["tasks"][0]["last_task_id"] = "previous"
    store._write_scheduled_tasks(data, q.root)
    monkeypatch.setattr(store, "_schedule_running_or_queued", lambda *a, **kw: None)
    q.queue.check_scheduled_tasks()
    assert "previous_run_open" not in _rows(q)["s1"] and not q.pending
    monkeypatch.setattr(store, "_schedule_running_or_queued", lambda *a, **kw: True)
    q.queue.check_scheduled_tasks()
    assert _rows(q)["s1"]["previous_run_open"]["task_id"] == "previous" and not q.pending
