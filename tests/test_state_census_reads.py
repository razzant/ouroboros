"""The ``/api/state`` census reads a task body only where a fact lives nowhere else, and only once per change.

The work projection re-reads only a stored result whose row signature moved since the last projection; the
room history's current-work question reads hot rows only (its one fact, the post-task phase, is a hot column).
"""
import pytest

from ouroboros import store, task_results, task_store
from ouroboros.gateway import state as gateway_state, work_projection as wp
from tests._budget_pause_exact_helpers import _install_queue
from tests.test_hot_facts import _task


@pytest.fixture(autouse=True)
def _fresh_results():
    wp._RESULTS.clear()
    yield
    wp._RESULTS.clear()


def _seed_open_run(root):
    with store.open_store(root, write=True) as txn:
        _task(txn, "episode-1", status="completed", title="The episode")
        _task(txn, "worker-1", status="running", root_task_id="episode-1", parent_task_id="episode-1")
        txn.put_custody("run-1", {"run_id": "run-1", "task_id": "worker-1", "root_task_id": "episode-1",
                                  "source": "delegated_subagent"}, state="held")


def _loads(monkeypatch):
    calls, real = [], task_results.load_task_result

    def counted(root, task_id, *args, **kwargs):
        calls.append(task_id)
        return real(root, task_id, *args, **kwargs)

    monkeypatch.setattr(task_results, "load_task_result", counted)
    return calls


def test_an_unmoved_result_is_not_read_again_by_the_next_projection(tmp_path, monkeypatch):
    _seed_open_run(tmp_path)
    loads = _loads(monkeypatch)
    first = wp.works_snapshot(tmp_path, [], {})
    assert sorted(set(loads)) == ["episode-1", "worker-1"]
    assert [work["work_id"] for work in first["works"]] == ["episode-1"]
    loads.clear()
    second = wp.works_snapshot(tmp_path, [], {})
    assert loads == [], "an unchanged row was read again"
    assert second == first
    with store.open_store(tmp_path, write=True) as txn:  # one document moves
        _task(txn, "episode-1", status="completed", title="Renamed episode")
    third = wp.works_snapshot(tmp_path, [], {})
    assert loads == ["episode-1"], "only the moved document is read again"
    assert third["works"][0]["name"] == "Renamed episode"


def test_a_vanished_result_is_not_served_from_the_last_projection(tmp_path, monkeypatch):
    _seed_open_run(tmp_path)
    wp.works_snapshot(tmp_path, [], {})
    with store.open_store(tmp_path, write=True) as txn:
        txn.delete_task("episode-1")
    loads = _loads(monkeypatch)
    wp.works_snapshot(tmp_path, [], {})
    assert "episode-1" in loads, "a row without a signature is read, never taken from memory"


def test_the_tree_census_has_one_call_site(tmp_path, monkeypatch):
    from supervisor import continuation_admission

    seen = []
    monkeypatch.setattr(continuation_admission, "trees_model_handoffs",
                        lambda root, ids: seen.append(ids) or {task_id: [] for task_id in ids})
    obs = wp._Observations(tmp_path)
    assert obs.model_handoffs("paused-root") == [] and obs.model_handoffs("paused-root") == []
    assert seen == [["paused-root"]], "one census per root per projection, through the display seam"


def test_every_paused_root_shares_one_read_of_open_attempts(tmp_path, monkeypatch):
    from ouroboros import owner_pause

    batched, single = [], []
    monkeypatch.setattr(owner_pause, "trees_model_requests",
                        lambda root, ids, **kw: batched.append(sorted(ids)) or {str(i): [] for i in ids})
    monkeypatch.setattr(owner_pause, "tree_model_custody", lambda root, task_id: single.append(task_id) or (set(), []))
    owners = [{"activity_id": f"paused-{n}", "phase": "budget_paused", "kind": "managed_task"} for n in range(3)]
    owners.append({"activity_id": "running-1", "phase": "running", "kind": "managed_task"})
    wp._project(tmp_path, owners, {}, True, wp._Observations(tmp_path), {})
    assert batched == [["paused-0", "paused-1", "paused-2"]], "one read answers every paused root"
    assert single == [], "no paused root reads its open attempts alone"


def test_the_room_history_current_work_question_reads_no_task_body(tmp_path, monkeypatch):
    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    with store.open_store(tmp_path, write=True) as txn:
        _task(txn, "asking", chat_id=7)
        _task(txn, "answered", chat_id=7, root_phase_checkpoint={"post_task_synthesis": "running"})
    workers.PENDING[:] = [{"id": "asking", "chat_id": 7}]
    workers.RUNNING["answered"] = {"task": {"id": "answered", "chat_id": 7}, "attempt": 1, "started_at": 1}
    monkeypatch.setattr("ouroboros.post_task_checkpoint.post_task_model_waits", lambda _root: [])
    bodies, real = [], task_store.read_document
    monkeypatch.setattr(task_store, "read_document", lambda *a, **k: bodies.append(a[1]) or real(*a, **k))
    gateway_state._FINALIZING_MEMO.clear()
    current = gateway_state.current_work_in_room(tmp_path, {}, lambda chat_id, _row: chat_id == 7)
    assert current == ["asking"], "the answered root with open late work is not current conversation"
    assert bodies == [], "the post-task phase is a hot column: no body is read for it"


def test_hot_facts_answer_the_phase_and_wait_without_a_body(tmp_path, monkeypatch):
    with store.open_store(tmp_path, write=True) as txn:
        _task(txn, "waiting", owner_wait={"state": "waiting", "reason": "owner_pause", "quiz_id": "q"},
              root_phase_checkpoint={"post_task_synthesis": "running"})
    bodies, real = [], task_store.read_document
    monkeypatch.setattr(task_store, "read_document", lambda *a, **k: bodies.append(a[1]) or real(*a, **k))
    facts = gateway_state._task_hot_facts(tmp_path, "waiting")
    assert facts == {"status": "running", "late_phase": "running", "finalizing": True,
                     "owner_wait": {"state": "waiting", "reason": "owner_pause"}}
    assert gateway_state._task_hot_facts(tmp_path, "absent") == {}
    assert bodies == []
    full = gateway_state._task_activity_facts(tmp_path, "waiting")
    assert (full["finalizing"], full["late_phase"]) == (True, "running")
    assert full["owner_wait"]["quiz_id"] == "q", "the waited quiz's id lives in the body alone"


def test_a_paused_root_review_questions_share_one_stored_read(tmp_path, monkeypatch):
    from ouroboros import review_operation

    with store.open_store(tmp_path, write=True) as txn:
        _task(txn, "paused-root", status="completed")
    asked = []
    monkeypatch.setattr(review_operation, "task_has_live_review_operation",
                        lambda root, task_id, sent_only=False, result_loader=None, **_: asked.append(
                            (task_id, sent_only, bool(result_loader(task_id)))) or False)
    loads = _loads(monkeypatch)
    reviews = wp.tree_review_reads(tmp_path, "paused-root")
    assert reviews() is False and reviews(sent_only=True) is False and reviews() is False
    assert asked == [("paused-root", False, True), ("paused-root", True, True)], "each question once, at the seam"
    assert loads == ["paused-root"], "both questions over one stored read"


def _owners(root, rows, *, phase="budget_paused"):
    owners = [{"activity_id": task, "phase": phase, "kind": "managed_task", "chat_id": 1, **fields}
              for task, fields in rows.items()]
    with store.open_store(root, write=True) as txn:
        for row in owners:
            _task(txn, row["activity_id"], title=row["activity_id"],
                  **{k: row[k] for k in ("chat_id", "root_task_id", "parent_task_id", "project_id") if k in row})
    return owners


def _seed_attempts(root, *rows):
    from ouroboros import usage_store

    # Retained usage rows, not new dispatches under a paused tree.
    with usage_store.hold(root) as txn:
        txn.conn.executemany(
            "INSERT INTO attempts (attempt_id, seq, seq_first, revision, task_id, root_task_id, state, extra) "
            "VALUES (?, ?, ?, 1, ?, ?, ?, ?)",
            ((f"send-{task}", n, n, task, tree, state, extra) for n, (task, tree, state, extra) in enumerate(rows, 1)),
        )


def _model_tail_ids(consumer_row):
    return [attempt for tail in consumer_row["tails"] if tail["kind"] == "model" for attempt in tail["ids"]]


def test_paused_cards_share_one_read_for_three_spellings_of_the_primary_payer(tmp_path, monkeypatch):
    from pathlib import Path

    from ouroboros import usage_store

    owners = _owners(tmp_path, {"exact": {}, "alias": {}, "implicit": {}})
    _seed_attempts(tmp_path, ("exact", "exact", "dispatched", "{}"), ("alias", "alias", "unresolved", "{}"),
                   ("implicit", "implicit", "dispatched", "{}"))
    (tmp_path / "alias").mkdir()
    reads, read = [], usage_store.read
    monkeypatch.setattr(usage_store, "read", lambda root, **kw: reads.append(Path(root).resolve()) or read(root, **kw))

    snapshot = wp.works_snapshot(tmp_path, owners, {
        "exact": {"budget_drive_root": str(tmp_path)}, "alias": {"budget_drive_root": tmp_path / "alias" / ".."},
    })
    assert {w["work_id"]: _model_tail_ids(w) for w in snapshot["works"]} == {
        "exact": ["send-exact"], "alias": ["send-alias"], "implicit": ["send-implicit"],
    }
    assert reads == [tmp_path.resolve()]


def test_members_of_one_paused_tree_keep_their_independent_payer_reads(tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    child = {"parent_task_id": "root", "root_task_id": "root"}
    owners = _owners(tmp_path, {"root": {}, "child": child})
    _owners(other, {"root": {}})
    _seed_attempts(tmp_path, ("child", "root", "dispatched", "{}"))
    _seed_attempts(other, ("root", "root", "dispatched", "{}"))

    work, = wp.works_snapshot(tmp_path, owners, {"root": {"budget_drive_root": str(other)}})["works"]
    assert work["work_id"] == "root"
    assert {task: _model_tail_ids(member) for task, member in work["members"]["states"].items()} == {
        "root": ["send-root"], "child": ["send-child"],
    }


@pytest.mark.parametrize("broken_extra", ["{", "[]"], ids=["malformed-json", "wrong-json-shape"])
def test_a_damaged_send_leaves_the_healthy_tree_observable(tmp_path, broken_extra):
    from ouroboros.gateway.work_status import model_tails
    from ouroboros.owner_pause import ModelHandoffDataError, trees_model_requests
    from supervisor.tree_census import trees_model_handoffs

    _owners(tmp_path, {"healthy": {}, "broken": {}, "empty": {}})
    _seed_attempts(tmp_path, ("healthy", "healthy", "dispatched", "{}"), ("broken", "broken", "dispatched", broken_extra),
                   ("empty", "empty", "reserved", "{}"))
    with pytest.raises(ModelHandoffDataError) as batch:
        trees_model_requests(tmp_path, ["healthy", "broken"], allow_stale=True)
    assert not batch.value.revision_covered, "a failed batch does not identify its malformed row's root"
    answers = trees_model_handoffs(tmp_path, ["healthy", "broken", "empty"])
    assert [tail["ids"] for tail in model_tails(answers["healthy"])] == [["send-healthy"]]
    assert [row["kind"] for row in answers["broken"]] == ["attempt_custody_unreadable"]
    assert answers["broken"][0]["revision_covered"] is True, "a stored row that cannot decode is proved, once alone"
    assert answers["empty"] == []


@pytest.mark.parametrize("message, code, lost, split", [
    ("string or blob too big", None, False, True),
    ("string or blob too big", 18, False, True),  # SQLITE_TOOBIG (also on Python without the named constant)
    ("string or blob too big", 18, True, False),
    ("LIKE or GLOB pattern too complex", 18, False, True),  # the same code, another cause
    ("integer overflow", 1, False, False),  # SQLITE_ERROR
], ids=["length-by-message", "length-by-code", "lost-transaction", "another-length-cause", "other-data-error"])
def test_only_a_proved_stored_row_covers_its_revision_for_the_display(tmp_path, monkeypatch, message, code, lost, split):
    """Capture failure never covers a revision. A selective size failure still splits to recover its sibling."""
    import sqlite3

    from ouroboros import usage_store
    from ouroboros.gateway.work_status import model_tails
    from supervisor.tree_census import trees_model_handoffs

    _owners(tmp_path, {"broken": {}, "healthy": {}})
    _seed_attempts(tmp_path, ("healthy", "healthy", "dispatched", "{}"), ("broken", "broken", "dispatched", "{}"))
    selections, select = [], usage_store.Txn.handoff_attempt_rows

    def refusing(txn, selected):
        selections.append(tuple(selected))
        if "broken" in selected:
            if lost:
                txn.conn.rollback()
            exc = sqlite3.DataError(message)
            if code is not None:
                exc.sqlite_errorcode = code
            raise exc
        return select(txn, selected)

    monkeypatch.setattr(usage_store.Txn, "handoff_attempt_rows", refusing)
    answers = trees_model_handoffs(tmp_path, ["broken", "healthy"])
    assert selections == [("broken", "healthy")] + ([("broken",), ("healthy",)] if split else [])
    if split:
        assert [tail["ids"] for tail in model_tails(answers["healthy"])] == [["send-healthy"]]
    else:
        assert [row["kind"] for row in answers["healthy"]] == ["attempt_custody_unreadable"]
    broken, = answers["broken"]
    assert broken["kind"] == "attempt_custody_unreadable" and "revision_covered" not in broken


def test_a_busy_payer_store_is_not_retried_for_each_tree(tmp_path, monkeypatch):
    from ouroboros import usage_store
    from ouroboros.runtime_limits import USAGE_DISPLAY_LOCK_TIMEOUT_SEC
    from ouroboros.store_access import bounded_wait
    from ouroboros.usage_ledger import UsageLockUnavailable
    from supervisor.tree_census import trees_model_handoffs

    reads, calls = [], []

    def busy(root, **kwargs):
        reads.append((root, bounded_wait(10)))
        calls.append(kwargs)
        raise UsageLockUnavailable("synthetic contention", reason="contention")

    monkeypatch.setattr(usage_store, "read", busy)
    roots = ["first", "second", "third"]
    answers = trees_model_handoffs(tmp_path, roots)
    assert {tree: [row["kind"] for row in rows] for tree, rows in answers.items()} == {
        tree: ["attempt_custody_unreadable"] for tree in roots
    }
    (root, wait), = reads
    assert root == tmp_path and 0 <= wait <= USAGE_DISPLAY_LOCK_TIMEOUT_SEC
    assert calls == [{"allow_stale": True}], "the display seam never runs the lifecycle import itself"
    assert bounded_wait(10) == 10, "display must not leave a short budget on a later strict read"


def test_a_payer_with_a_pending_import_is_unknown_beside_a_healthy_payer(tmp_path):
    """History that awaits the lifecycle import is not imported from a display: that payer's trees are
    unknown, another payer's answered, and the pending history is left for the import."""
    import json

    from ouroboros import usage_store

    healthy, pending = tmp_path / "healthy", tmp_path / "pending"
    owners = _owners(healthy, {"sent": {}, "quiet": {}, "legacy": {}})
    _seed_attempts(healthy, ("sent", "sent", "dispatched", "{}"))
    (pending / "logs").mkdir(parents=True)
    history = pending / "logs" / "events.jsonl"
    history.write_text(json.dumps({"type": "llm_usage", "task_id": "legacy", "root_task_id": "legacy",
                                    "cost": 0.125, "provider": "openai", "prompt_tokens": 7}) + "\n")
    before = history.read_bytes()
    body = wp.works_snapshot(healthy, owners, {"legacy": {"model_payer_root": str(pending)}})
    assert {w["work_id"]: _model_tail_ids(w) for w in body["works"]} == {
        "sent": ["send-sent"], "quiet": [], "legacy": []}
    assert not body["works_complete"] and body["works_gaps"] == [
        {"reason": "attempt_custody_unreadable", "task_id": "legacy"}]
    assert history.read_bytes() == before and not (pending / usage_store.STORE_REL).exists()


def test_member_custody_of_a_sent_request_shares_the_display_deadline(tmp_path, monkeypatch):
    """Real contention: time spent acquiring a tree's revision is unavailable to its next member-store read."""
    from contextlib import closing
    from types import SimpleNamespace

    from ouroboros import store_access
    from ouroboros.runtime_limits import USAGE_DISPLAY_LOCK_TIMEOUT_SEC
    from supervisor import tree_census
    from tests._store_journal_shared import exclusive_hold

    _owners(tmp_path, {"sent": {}, "other": {}, "quiet": {}})
    _seed_attempts(tmp_path, ("sent", "sent", "dispatched", "{}"), ("other", "other", "unresolved", "{}"))
    clock, member, grants = None, None, {}
    spent = USAGE_DISPLAY_LOCK_TIMEOUT_SEC / 2
    deadline, bounded = store.acquisition_deadline, store.bounded_wait
    facts, revision = tree_census.writer_facts, tree_census.read_revision

    def start_clock(seconds):
        nonlocal clock
        end = deadline(seconds)
        if clock is None:  # keep the virtual sampling clock on the deadline's own epoch
            clock = end - seconds
        return end

    def member_facts(root, tree, **kwargs):
        nonlocal member
        member = tree
        try:
            return facts(root, tree, **kwargs)
        finally:
            member = None

    def read_revision(*args):
        nonlocal clock
        try:
            return revision(*args)
        finally:
            clock += spent  # advance only after the actual acquisition attempt

    def sampled(seconds):
        granted = bounded(seconds)
        if member is not None and seconds == store.STORE_WAIT_SEC:
            grants.setdefault(member, []).append(granted)
        return granted

    with closing(exclusive_hold(tmp_path / "state/current.sqlite")) as lock:
        with monkeypatch.context() as patch:
            patch.setattr(store_access, "time", SimpleNamespace(monotonic=lambda: clock), raising=False)
            patch.setattr(store, "acquisition_deadline", start_clock)
            patch.setattr(store, "bounded_wait", sampled)
            patch.setattr(tree_census, "writer_facts", member_facts)
            patch.setattr(tree_census, "read_revision", read_revision)
            answers = tree_census.trees_model_handoffs(tmp_path, ["sent", "other", "quiet"])
            assert store_access.bounded_wait(10) == 10, "no short budget outlives the display read"
        lock.rollback()
    assert answers["quiet"] == []
    for tree in ("sent", "other"):
        assert [row["kind"] for row in answers[tree]] == ["attempt_custody_unreadable"]
    assert list(grants) == ["sent", "other"]
    first, second, body, *_ = grants["sent"]
    assert (first, second, body, grants["other"][0]) == pytest.approx((
        USAGE_DISPLAY_LOCK_TIMEOUT_SEC, spent, spent, spent))
    recovered = tree_census.trees_model_handoffs(tmp_path, ["sent", "other"])
    assert [recovered[tree][0]["attempt_id"] for tree in ("sent", "other")] == ["send-sent", "send-other"]
    assert all("revision_covered" not in row for rows in answers.values() for row in rows)


def test_a_busy_split_keeps_completed_selections_and_recovers_on_the_next_read(tmp_path, monkeypatch):
    from ouroboros import usage_store
    from ouroboros.gateway.work_status import model_tails
    from ouroboros.usage_ledger import UsageLockUnavailable
    from supervisor.tree_census import trees_model_handoffs

    roots = ["healthy", "empty", "broken", "unobserved"]
    _owners(tmp_path, dict.fromkeys(roots, {}))
    _seed_attempts(tmp_path, ("healthy", "healthy", "dispatched", "{}"), ("empty", "empty", "reserved", "{}"),
                   ("broken", "broken", "dispatched", "[1]"), ("unobserved", "unobserved", "dispatched", "{}"))
    selections, select = [], usage_store.Txn.handoff_attempt_rows
    fail_split = True

    def observe(txn, selected):
        selections.append(tuple(selected))
        if fail_split and set(selected) == {"broken", "unobserved"}:
            raise UsageLockUnavailable("synthetic contention after first split", reason="contention")
        return select(txn, selected)

    monkeypatch.setattr(usage_store.Txn, "handoff_attempt_rows", observe)
    partial = trees_model_handoffs(tmp_path, roots)
    assert selections == [tuple(sorted(roots)), ("empty", "healthy"), ("broken", "unobserved")]
    assert [row["ids"] for row in model_tails(partial["healthy"])] == [["send-healthy"]]
    assert partial["empty"] == []
    assert all([row["kind"] for row in partial[root]] == ["attempt_custody_unreadable"]
               for root in ("broken", "unobserved"))

    assert all("revision_covered" not in partial[root][0] for root in ("broken", "unobserved"))
    fail_split = False
    recovered = trees_model_handoffs(tmp_path, roots)
    assert [row["ids"] for row in model_tails(recovered["unobserved"])] == [["send-unobserved"]]
    assert [row["kind"] for row in recovered["broken"]] == ["attempt_custody_unreadable"]
    assert recovered["broken"][0]["revision_covered"] is True
    assert recovered["healthy"] == partial["healthy"] and recovered["empty"] == []


def test_conversion_room_sets_are_lazy_shared_and_fail_closed(tmp_path, monkeypatch):
    from ouroboros import place_arrivals, projects_registry

    owners = _owners(tmp_path, {
        "main": {}, "project": {"chat_id": 10, "project_id": "p"}, "presence": {"chat_id": 11, "kind": "presence"},
        "owner-dm": {"chat_id": 12}, "reserved": {"chat_id": 13}, "place": {"chat_id": 14},
    }, phase="running")
    reads = []
    monkeypatch.setattr(projects_registry, "list_reserved_projects",
                        lambda root, **kw: reads.append("projects") or [{"chat_id": 13}])
    unavailable = False

    def place_rooms(root):
        reads.append("places")
        if unavailable:
            raise OSError("place registry unavailable")
        return {14}

    monkeypatch.setattr(place_arrivals, "place_room_chats", place_rooms)

    def offers(selection):
        return {w["work_id"]: w["convertible_to_project"] for w in wp.works_snapshot(tmp_path, selection, {})["works"]}

    known = {"main": True, "project": False, "presence": False}
    assert offers(owners[:3]) == known and reads == []
    assert offers(owners) == {**known, "owner-dm": True, "reserved": False, "place": False}
    assert reads == ["projects", "places"]
    reads.clear()
    unavailable = True
    assert offers(owners) == {**known, "owner-dm": False, "reserved": False, "place": False}
    assert reads == ["projects", "places"]
