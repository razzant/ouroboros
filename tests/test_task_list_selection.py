"""HTTP filtered pages pay for their page and effective overlays, not settled bodies."""

import contextlib
import json

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros import store, store_hot_facts, task_store
from ouroboros.gateway import tasks
from ouroboros.task_results import write_task_result
from tests._dialogue import healthy_main_fixture as healthy_main_fixture  # noqa: F401
from tests._store_shared import seed_result


def client_for(root):
    app = Starlette(routes=[Route("/api/tasks", tasks.api_tasks_list),
                           Route("/api/tasks/{task_id}", tasks.api_task_get)])
    app.state.drive_root = root
    return TestClient(app)


@contextlib.contextmanager
def observed_bodies(root, monkeypatch):
    """Observe SQLite materializing body bytes, including JSON1 projections.

    A Python decode spy misses a SELECT json_remove(body, ...). This synthetic
    view puts the probe below either query shape, on the actual body column.
    HTTP uses a different thread/connection, so register on every connection.
    """
    reads = []
    execute = store._StoreConnection.execute

    def body(task_id, text):
        reads.append((task_id, len(text)))
        return text

    def observed(conn, *args, **kwargs):
        conn.create_function("observed_body", 2, body)
        return execute(conn, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(store._StoreConnection, "execute", observed)
        with store.open_store(root, write=True) as txn:
            txn.conn.execute("ALTER TABLE task_bodies RENAME TO fixture_bodies")
            txn.conn.execute("CREATE VIEW task_bodies AS SELECT task_id, "
                             "observed_body(task_id, body) AS body FROM fixture_bodies")
        try:
            yield reads
        finally:
            with store.open_store(root, write=True) as txn:
                txn.conn.execute("DROP VIEW task_bodies")
                txn.conn.execute("ALTER TABLE fixture_bodies RENAME TO task_bodies")


@pytest.mark.scale
def test_filtered_http_page_reads_only_selected_stable_bodies(tmp_path, monkeypatch):
    measurements = []
    for count, body_size in ((20, 2048), (200, 24000)):
        root = tmp_path / str(count)
        for index in range(count):
            seed_result(root, f"task-{index:04}", {"status": "completed", "result": "answer",
                "ts": f"2026-01-01T00:{index // 60:02}:{index % 60:02}Z", "trace_refs": ["x" * body_size],
                "future_envelope": {"nested": ["keep", {"unknown": True}]}})
        expected = [f"task-{count - 1:04}", f"task-{count - 2:04}"]
        with client_for(root) as client, observed_bodies(root, monkeypatch) as reads:
            for _ in range(2):
                reads.clear()
                response = client.get("/api/tasks?status=completed&limit=2")
                assert response.status_code == 200
                rows = response.json()["tasks"]
                assert [row["task_id"] for row in rows] == expected
                assert sorted(tid for tid, _ in reads) == sorted(expected)
                assert all(row["result"] == "answer" and row["future_envelope"] == {
                    "nested": ["keep", {"unknown": True}]} for row in rows)
                assert all("trace_refs" not in row for row in rows)
                measurements.append({"history": count, "body_size": body_size,
                                     "body_reads": len(reads), "body_chars": sum(size for _, size in reads)})
    print("FILTERED_PAGE_READS", json.dumps(measurements, sort_keys=True))


def test_workspace_terminal_pending_is_in_running_http_list(tmp_path):
    seed_result(tmp_path, "pending", {"status": "completed", "workspace_root": str(tmp_path / "workspace"),
                "artifact_status": "pending", "result": "code ready", "ts": "2026-01-01T00:00:01Z"})
    with client_for(tmp_path) as client:
        for artifact_status, expected in (("pending", "running"), ("ready", "completed"),
                                          ("finalizing", "running"), ("failed", "completed")):
            write_task_result(tmp_path, "pending", "completed", artifact_status=artifact_status)
            detail = client.get("/api/tasks/pending")
            listed = client.get(f"/api/tasks?status={expected}&limit=2")
            assert detail.status_code == listed.status_code == 200
            assert detail.json()["status"] == expected
            assert [row["task_id"] for row in listed.json()["tasks"]] == ["pending"]
            assert listed.json()["tasks"][0]["artifact_status"] == detail.json()["artifact_status"]


def test_failed_wake_pause_matches_its_detail_and_queue_marker_without_rewriting_the_grant(tmp_path):
    from ouroboros.budget_pause import RESUME_POLICY, exact_pause_marker
    from ouroboros.pause_notices import SAFETY_RECORD_UNWRITABLE, authority_envelope, authority_wait_text
    from ouroboros.work_stop import stop_presentation

    grant = {"grant_id": "g", "revoked_at": 2, "return_refusal": "saved_work_unverified"}
    pause = {"state": "paused", "reason": "authority", "pause_id": "p", "task_attempt": 1,
             "grant": grant, "auto_resume": False, "resume_policy": RESUME_POLICY}
    cases = {"automatic": ("dispatch_fence_invalid", "saved_work_unverified"),
             "manual": (SAFETY_RECORD_UNWRITABLE, SAFETY_RECORD_UNWRITABLE)}
    for tid, (cause, _) in cases.items():
        seed_result(tmp_path, tid, {"status": "scheduled", "budget_pause": {**pause, **authority_envelope(cause)}})
    with client_for(tmp_path) as client:
        listed = {row["task_id"]: row["budget_pause"] for row in client.get("/api/tasks").json()["tasks"]}
        for tid, (cause, expected) in cases.items():
            detail = client.get(f"/api/tasks/{tid}").json()["budget_pause"]
            stored = task_store.read_document(tmp_path, tid)["budget_pause"]
            assert stored == {**pause, **authority_envelope(cause)}
            assert detail["grant"] == grant and "grant" not in listed[tid]
            assert detail["resume_policy"] == RESUME_POLICY
            marker = exact_pause_marker(stored)
            for shown in (listed[tid], detail, marker):
                assert shown["cause"] == expected and shown["auto_resume"] is False
            if cause == SAFETY_RECORD_UNWRITABLE:
                for source in ({"budget_pause": stored}, {"_budget_pause": marker}):
                    assert stop_presentation(source)["reason"]["text"] == authority_wait_text(cause)


def test_effective_global_order_envelope_and_repeated_copyback(tmp_path):
    from ouroboros.gateway.task_list_projection import compact_list_row

    root, child = tmp_path / "root", tmp_path / "child"
    for tid, ts in (("tie-a", "2026-01-02"), ("tie-b", "2026-01-02"), ("older", "2026-01-01")):
        seed_result(root, tid, {"status": "completed", "ts": ts, "result": tid,
                               "new_key": {"keep": [1, 2]}, "loop_outcome": {"usage": {"total_rounds": 6}}})
    seed_result(root, "child-copy", {"status": "scheduled", "ts": "2025-01-01",
                                     "metadata": {"child_drive_root": str(child)}})
    seed_result(child, "child-copy", {"status": "completed", "ts": "2026-01-04", "result": "child answer",
                                      "swarm_receipt": {"revision": 2, "selected_waits": [{"to": "peer"}]}})
    task_store.patch_document(root, "older", lambda row: {**row, "swarm_receipt": {"revision": 3}})
    seed_result(root, "retry", {"status": "interrupted", "ts": "2025-01-01", "retry_task_id": "older",
                                "swarm_receipt": {"revision": 1}})
    seed_result(root, "failed-parent", {"status": "failed", "ts": "2026-01-03", "child_drive_root": str(child),
                                       "result": "parent failure"})
    seed_result(child, "failed-parent", {"status": "running", "ts": "2026-01-05", "result": "stale mirror"})
    with client_for(root) as client:
        for stage in range(3):
            all_rows = client.get("/api/tasks?status=completed,failed&limit=0").json()["tasks"]
            # The full public projection followed by compaction is the compatibility oracle, not the fast path.
            expected = [tasks.short_gist(compact_list_row(tasks.public_task_result(tasks.effective_task_result(
                root, row, materialize_artifacts=False)))) for row in task_store.list_documents(root)]
            expected = sorted((row for row in expected if row["status"] in {"completed", "failed"}),
                              key=lambda row: str(row.get("ts") or ""), reverse=True)
            assert all_rows == expected
            for limit in (1, 2, 4):
                assert client.get(f"/api/tasks?status=completed,failed&limit={limit}").json()["tasks"] == expected[:limit]
            if stage == 0:
                assert all_rows[0]["result"] == "child answer"
                assert all_rows[0]["swarm_receipt"] == {"summary_only": True, "detail_task_id": "child-copy", "revision": 2}
                assert client.get("/api/tasks/child-copy").json()["swarm_receipt"]["selected_waits"] == [{"to": "peer"}]
                assert all_rows[1]["result"] == "parent failure"
                retry = next(row for row in all_rows if row.get("supersedes_task_id") == "retry")
                assert retry["swarm_receipt"] == {"summary_only": True, "detail_task_id": "older", "revision": 3}
                assert client.get("/api/tasks/older").json()["swarm_receipt"] == {"revision": 3}
                write_task_result(child, "child-copy", "completed", ts="2026-01-06", result="late child answer",
                                  _refresh_swarm_receipt=False)
            elif stage == 1:
                # Copy-back changes the writer's selection fact and retains the response envelope.
                task_store.patch_document(root, "child-copy", lambda row: {
                    **row, "status": "completed", "ts": "2026-01-06", "metadata": {}, "result": "copied answer"})


def test_live_queue_unknown_and_cancellation_still_use_effective_reader(tmp_path):
    from ouroboros.cancel_intents import request_cancel

    seed_result(tmp_path, "live", {"status": "running", "ts": "2026-01-01", "result": "working",
                                  "swarm_receipt": {"state": "provisional", "revision": 1}})
    seed_result(tmp_path, "old-latch", {"status": "cancel_requested", "ts": "2026-01-01"})
    seed_result(tmp_path, "unknown", {"status": "future_status", "ts": "2026-01-01"})
    request_cancel(tmp_path, "live", reason="fixture", source="fixture")
    with client_for(tmp_path) as client:
        rows = client.get("/api/tasks?status=running,cancel_requested,future_status&limit=0").json()["tasks"]
        indexed = {row["task_id"]: row for row in rows}
        assert indexed["live"]["status"] == "running"
        assert indexed["live"]["cancel_state"] == "pending"
        assert indexed["live"]["swarm_receipt"] == {"summary_only": True, "detail_task_id": "live",
                                                    "state": "provisional", "revision": 1}
        assert indexed["live"]["queue_reconciliation_warning"] == "queue snapshot missing or invalid"
        assert indexed["old-latch"]["cancel_state"] == "pending"
        assert indexed["unknown"]["status"] == "future_status"


def test_legacy_selection_is_read_only_then_maintenance_and_old_writer_rederive(tmp_path, monkeypatch):
    for index in range(20):
        seed_result(tmp_path, f"task-{index:02}", {"status": "completed", "ts": f"2026-01-{index + 1:02}"})
    with store.open_store(tmp_path, write=True) as txn:
        txn.conn.execute("UPDATE tasks SET list_stable=NULL")
    before = task_store.inventory(tmp_path)
    with client_for(tmp_path) as client, observed_bodies(tmp_path, monkeypatch) as reads:
        assert len(client.get("/api/tasks?status=completed&limit=2").json()["tasks"]) == 2
        assert len(reads) == 20
    assert task_store.inventory(tmp_path) == before
    with store.open_store(tmp_path, write=False) as txn:
        assert txn.conn.execute("SELECT count(*) FROM tasks WHERE list_stable IS NULL").fetchone()[0] == 20
    assert store_hot_facts.run_hot_facts(tmp_path)["state"] == "done"
    assert task_store.inventory(tmp_path) == before
    with client_for(tmp_path) as client, observed_bodies(tmp_path, monkeypatch) as reads:
        client.get("/api/tasks?status=completed&limit=2")
        assert len(reads) == 2
    # A genuine old-column REPLACE must not keep the prior stable bit.
    with store.open_store(tmp_path, write=True) as txn:
        doc = txn.load("task-00")
        doc.update(workspace_root=str(tmp_path / "workspace"), artifact_status="pending")
        columns = {key: value for key, value in store.typed_columns(doc).items() if key != "list_stable"}
        columns["write_seq"] = txn.row("task-00", "write_seq") + 1
        txn.conn.execute("UPDATE task_bodies SET body=? WHERE task_id=?", (store.encode_document(doc), "task-00"))
        names = ("task_id", *columns)
        txn.conn.execute(f"INSERT OR REPLACE INTO tasks ({','.join(names)}) VALUES ({','.join('?' * len(names))})",
                         ("task-00", *columns.values()))
        assert txn.row("task-00", "list_stable") is None
    with client_for(tmp_path) as client:
        assert [row["task_id"] for row in client.get("/api/tasks?status=running&limit=2").json()["tasks"]] == ["task-00"]
    assert store_hot_facts.run_hot_facts(tmp_path)["state"] == "done"
    with store.open_store(tmp_path, write=False) as txn:
        assert txn.row("task-00", "list_stable") == 0


def test_ended_children_do_not_make_every_filtered_list_read_their_bodies(tmp_path, monkeypatch):
    """Every ended child names the drive it worked in. Held uncertain for that, all of them were read whole by any list
    with a status: 23,000 rows and 11 GB for "what is running", and the server grew to 67 GB."""
    from ouroboros import maintenance

    root, drives = tmp_path / "root", tmp_path / "drives"
    for index in range(20):
        tid, drive = f"child-{index:02}", drives / f"child-{index:02}"
        row = {"status": "completed", "ts": f"2026-01-{index + 1:02}", "result": "host's answer", "task_attempt": 1}
        seed_result(drive, tid, {**row, "status": "failed", "ts": "2026-02-01"})  # what a drive says later moves nothing
        seed_result(root, tid, {**row, "child_drive_root": str(drive)})
    seed_result(root, "live", {"status": "running", "ts": "2026-01-01"})
    seed_result(root, "saving", {"status": "completed", "ts": "2026-01-01", "artifact_status": "pending",
                                 "workspace_root": str(tmp_path / "workspace"), "child_drive_root": str(drives / "child-00")})

    def reads_of(client, reads, query):
        reads.clear()
        rows = client.get(f"/api/tasks?{query}").json()["tasks"]
        return [(row["task_id"], row["status"]) for row in rows], {tid for tid, _size in reads}

    def expect_only_the_page():
        with client_for(root) as client, observed_bodies(root, monkeypatch) as reads:
            rows, read = reads_of(client, reads, "status=running&limit=0")
            assert sorted(rows) == [("live", "running"), ("saving", "running")] and read == {"live", "saving"}
            rows, read = reads_of(client, reads, "status=completed&limit=2")
            assert rows == [("child-19", "completed"), ("child-18", "completed")]
            assert read == {"child-19", "child-18", "live", "saving"}
            assert client.get("/api/tasks/child-19").json()["status"] == "completed", "the task's own page says the same"

    expect_only_the_page()
    # A store an earlier rule wrote: one pass of the maintenance child settles it, and rests.
    with store.open_store(root, write=True) as txn:
        txn.conn.execute("UPDATE tasks SET list_stable=0")
    before = task_store.inventory(root)
    monkeypatch.setattr(task_store, "_PAGE", 4)
    with client_for(root) as client:  # until then a list still reads them all, four in memory at a time
        assert [row["task_id"] for row in client.get("/api/tasks?status=completed&limit=6").json()["tasks"]] == [
            f"child-{index}" for index in range(19, 13, -1)]
        assert len(client.get("/api/tasks?status=completed&limit=0").json()["tasks"]) == 20
    assert "list_order" in maintenance.due(root)
    looks = iter([False])
    monkeypatch.setattr(task_store, "_PAGE", 32)  # the pass takes a quarter: eight rows, "saving" among the first
    assert task_store.settle_list_order(root, lambda: next(looks, True)) == {"state": "pending", "items": 7}
    assert maintenance.run_job(root, "list_order") == {"state": "done", "items": 13}
    assert task_store.inventory(root) == before and "list_order" not in maintenance.due(root)
    expect_only_the_page()


@pytest.mark.parametrize("attempt", [1, 2], ids=["the same attempt", "another attempt"])
def test_a_drive_does_not_reopen_an_ended_row_for_a_workspace_only_it_names(tmp_path, attempt):
    """The list answers from the row, the task's page from the row and its drive: they say the same."""
    root, drive = tmp_path / "root", tmp_path / "drive"
    row = {"status": "completed", "ts": "2026-01-01", "result": "answer", "task_attempt": 1}
    place = {"workspace_root": str(tmp_path / "workspace"), "artifact_status": "pending"}
    seed_result(drive, "child", {**row, "task_attempt": attempt, **place, "metadata": place})
    seed_result(root, "child", {**row, "child_drive_root": str(drive)})
    with store.open_store(root, write=False) as txn:
        assert txn.row("child", "list_stable") == 1
    with client_for(root) as client:
        assert client.get("/api/tasks/child").json()["status"] == "completed"
        assert [r["task_id"] for r in client.get("/api/tasks?status=completed&limit=5").json()["tasks"]] == ["child"]
        assert client.get("/api/tasks?status=running&limit=5").json()["tasks"] == []


def test_queue_only_and_unfiltered_keep_bounded_paths(tmp_path, monkeypatch):
    for index in range(20):
        seed_result(tmp_path, str(index), {"status": "completed", "ts": f"2026-01-{index + 1:02}"})
    with client_for(tmp_path) as client, observed_bodies(tmp_path, monkeypatch) as reads:
        assert client.get("/api/tasks?queue_only=1&status=completed").json()["tasks"] == []
        assert not reads
        rows = client.get("/api/tasks?limit=2").json()["tasks"]
        assert [row["task_id"] for row in rows] == ["19", "18"]
        assert len(reads) == 2


def test_schema_eight_get_is_read_only_and_upgrade_reads_no_bodies(tmp_path, monkeypatch):
    from ouroboros.store_import import upgrade_current_schema

    for index in range(20):
        seed_result(tmp_path, str(index), {"status": "completed", "ts": f"2026-01-{index + 1:02}"})
    # Actual old shape: no selection column/index, existing control facts intact.
    with store.open_store(tmp_path, write=True) as txn:
        txn.conn.execute("DROP INDEX tasks_list_stable")
        txn.conn.execute("DROP INDEX tasks_underived_hot")
        txn.conn.execute("ALTER TABLE tasks DROP COLUMN list_stable")
        predicate = store_hot_facts.TASK_UNDERIVED.replace(" OR list_stable IS NULL", "")
        txn.conn.execute(f"CREATE INDEX tasks_underived_hot ON tasks(task_id) WHERE {predicate}")
        txn.conn.execute("UPDATE meta SET value='8' WHERE key='schema_version'")
    before = task_store.inventory(tmp_path)
    with client_for(tmp_path) as client, observed_bodies(tmp_path, monkeypatch) as reads:
        assert len(client.get("/api/tasks?status=completed&limit=2").json()["tasks"]) == 2
        assert len(reads) == 20
        reads.clear()
        assert store_hot_facts.read(tmp_path, "0")["status"] == "completed"
        assert not reads
    assert task_store.inventory(tmp_path) == before
    with store.open_store(tmp_path, write=False) as txn:
        assert txn.meta("schema_version") == 8
        assert "list_stable" not in {row["name"] for row in txn.conn.execute("PRAGMA table_info(tasks)")}
    with observed_bodies(tmp_path, monkeypatch) as reads:
        upgrade_current_schema(tmp_path)
        assert not reads
        assert store_hot_facts.read(tmp_path, "0")["status"] == "completed"
        assert not reads  # a pending list backfill does not invalidate control facts
    with store.open_store(tmp_path, write=False) as txn:
        assert txn.meta("schema_version") == store.SCHEMA_VERSION
        assert txn.meta("job:" + store_hot_facts.JOB)["state"] == "pending"
    assert store_hot_facts.run_hot_facts(tmp_path)["state"] == "done"
    with client_for(tmp_path) as client, observed_bodies(tmp_path, monkeypatch) as reads:
        assert len(client.get("/api/tasks?status=completed&limit=2").json()["tasks"]) == 2
        assert len(reads) == 2


def test_a_list_row_drops_the_schedule_text_copy_and_leaves_the_document_whole(tmp_path):
    """The schedule text a run holds is detail (``GET /api/tasks/{id}``, Continue); a list row carries neither it nor
    the owner words it rides beside."""
    from ouroboros.gateway.task_list_projection import compact_list_row

    text = [{"source": "schedule_text", "content": "Keep the first release out."}]
    row = {"id": "t", "status": "completed", "delegation_role": "subagent", "parent_task_id": "parent",
           "governing_schedule_text": text, "metadata": {"label": "nightly", "governing_schedule_text": text,
                                                        "governing_owner_words": [text]}}
    assert compact_list_row(row)["metadata"] == {"label": "nightly"}
    assert "governing_schedule_text" not in compact_list_row(row)
    seed_result(tmp_path, "t", row)
    projected = json.loads(task_store.display_documents(tmp_path, ["t"])["t"])
    assert "governing_schedule_text" not in projected and "governing_schedule_text" not in projected["metadata"]
    assert projected["metadata"]["label"] == "nightly"
    with client_for(tmp_path) as client:
        response = client.get("/api/tasks/t")
        assert response.status_code == 200, response.text
        detail = response.json()
    assert detail["governing_schedule_text"] == detail["metadata"]["governing_schedule_text"] == text


def test_a_letter_reply_is_shallow_in_the_task_list_and_whole_in_the_record_and_detail(
        tmp_path, monkeypatch, healthy_main):
    """The task list keeps a shallow reference; the turn and its session child keep all words in detail."""
    from ouroboros import peer_letter_reply as peer
    from ouroboros.chat_references import ingress_reply, stored_reply
    from ouroboros.owner_relay import owner_row_address
    from ouroboros.reply_source import captured_selection
    from ouroboros.task_results import load_task_result
    from ouroboros.tools import control
    from ouroboros.utils import utc_now_iso
    from tests._helper_owner_words_shared import _root, _schedule, _session_row, _settings
    from tests._peer_letter_reply import _row, _selection
    from tests._shared import saved_settings, write_queue_document

    TAIL = "synthetic-letter-tail"
    WORDS = "Synthetic answer, first line.\n" + "More synthetic words.\n" * 200 + TAIL
    card = _row(tmp_path, state="done", reply="given", answer=WORDS)
    delivered = ingress_reply(tmp_path, _selection(card, "answer"), web_chat_id=1)
    assert peer.captured(delivered)["words"] == WORDS
    # The turn that answers it keeps the accepted reference in its metadata.
    seed_result(tmp_path, "reply-turn", {"status": "completed", "ts": "2026-12-21T10:12:00+00:00",
                                         "metadata": {"reply_reference": delivered}})
    # A session child of work holding that Reply, as a real schedule records it and as its start copies it on.
    owner = {"chat_id": 1, "direction": "in", "source": "web", "ts": "2026-12-21T10:12:00+00:00",
             "text": "Check that.", "client_message_id": "reply-answer", "reply_to": stored_reply(delivered)}
    owner["_owner_reply_target"] = captured_selection(tmp_path, owner, delivered)
    ctx = _root(tmp_path, metadata={}, owner_said=False)
    ctx._held_owner_messages = {owner_row_address(owner): owner}
    # A session child also needs what ``root_context`` gives its parent: an active route and saved settings.
    ctx.active_model, ctx.active_effort, ctx.active_use_local = "openai::parent", "xhigh", False
    settings = _settings(_session_row())
    monkeypatch.setattr(control, "load_settings", lambda: settings)
    saved_settings(monkeypatch, tmp_path, **settings)
    monkeypatch.setenv("OUROBOROS_MAX_SUBAGENT_DEPTH", "4")
    event, stored, payload = _schedule(ctx, subagent_id="session-builder")
    child, views = event["task_id"], stored["work_order_reply_views"]
    [(address, view)] = views.items()
    assert address == delivered["address"] and view[peer.CAPTURE]["words"] == WORDS
    seed_result(tmp_path, child, {**stored, "metadata": payload["metadata"]})
    write_queue_document(tmp_path / "state/queue_snapshot.json", {
        "ts": utc_now_iso(), "pending": [{"id": child, "task": payload}], "running": []})

    with client_for(tmp_path) as client:
        listed = client.get("/api/tasks")
        turn = client.get("/api/tasks/reply-turn").json()
        detail = client.get(f"/api/tasks/{child}").json()

    assert listed.status_code == 200 and TAIL not in listed.text
    rows = {row["task_id"]: row for row in listed.json()["tasks"]}
    assert rows["reply-turn"]["metadata"]["reply_reference"] == stored_reply(delivered)
    assert rows[child]["work_order_reply_views"] == {address: stored_reply(view)}
    assert rows[child]["metadata"]["work_order_reply_views"] == {address: stored_reply(view)}
    assert [row["id"] for row in listed.json()["queue"]["pending"]] == [child]
    assert turn["metadata"]["reply_reference"] == delivered
    assert load_task_result(tmp_path, "reply-turn")["metadata"]["reply_reference"] == delivered
    assert detail["work_order_reply_views"] == detail["metadata"]["work_order_reply_views"] == views
