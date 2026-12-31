"""The ``/api/state`` census reads a task body only where a fact lives nowhere else, and only once per change.

The work projection re-reads only a stored result whose row signature moved since the last projection; the
room history's current-work question reads hot rows only (its one fact, the post-task phase, is a hot column).
"""
import pytest

from ouroboros import store, task_results, task_store
from ouroboros.gateway import state as gateway_state, work_projection as wp
from tests._budget_pause_exact_helpers import _install_queue
from tests._state_publication import _get, _payload, serving_gateway  # noqa: F401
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


def test_an_idless_neighbor_keeps_proven_actor_labels_and_strict_action_gaps(serving, monkeypatch):
    import json

    from ouroboros import project_admission, project_pages, projects_registry as registry, store_bindings
    from ouroboros.gateway import state_publication as publication
    from supervisor.active_activity import get_direct_activity_registry

    root, workers = serving.root, serving.workers
    direct = get_direct_activity_registry()
    beyond = registry.create_project(root, "beyond-room", name="Beyond room")
    outer = registry.create_project(root, "outer-room", name="Outer room")

    task_results.write_task_result(root, "moved-outer", "running", chat_id=1, root_task_id="moved-outer",
                                   delegation_role="root")
    task_results.write_task_result(root, "held-helper", "running", chat_id=1, parent_task_id="moved-outer",
                                   root_task_id="moved-outer", delegation_role="subagent")
    registry.bind_task_to_project(root, "moved-outer", outer["id"], origin={"absent": "system"})
    workers.RUNNING["moved-outer"] = {
        "task": {"id": "moved-outer", "chat_id": 1, "root_task_id": "moved-outer", "delegation_role": "root",
                 "budget_drive_root": str(root)},
        "attempt": 1, "started_at": 1.0,
    }
    workers.PENDING.append({
        "id": "held-helper", "chat_id": 1, "budget_drive_root": str(root), "parent_task_id": "moved-outer",
        "root_task_id": "moved-outer", "delegation_role": "subagent",
        "_budget_pause_hold": {"reason": "owner_restart_hold", "selected": False, "dispatchable": False},
    })
    direct.register("born-outer", outer["chat_id"], project_id=outer["id"], kind="direct_chat", phase="working")

    task_results.write_task_result(root, "moved-beyond", "running", chat_id=1, root_task_id="moved-beyond",
                                   delegation_role="root")
    registry.bind_task_to_project(root, "moved-beyond", beyond["id"], origin={"absent": "system"})
    workers.RUNNING["moved-beyond"] = {
        "task": {"id": "moved-beyond", "chat_id": 1, "root_task_id": "moved-beyond", "delegation_role": "root",
                 "budget_drive_root": str(root)},
        "attempt": 1, "started_at": 2.0,
    }
    task_results.write_task_result(root, "born-beyond", "running", chat_id=beyond["chat_id"],
                                   project_id=beyond["id"], root_task_id="born-beyond", delegation_role="root")
    workers.PENDING.append({
        "id": "born-beyond", "chat_id": beyond["chat_id"], "project_id": beyond["id"],
        "root_task_id": "born-beyond", "budget_drive_root": str(root), "_attempt": 1,
        "_budget_pause": {"status": "paused_before_dispatch", "reason": "budget", "replay_safe": True,
                          "auto_resume": False},
    })
    for index, (tid, address) in enumerate((("main-lease", {"chat_id": 1}),
                                            ("unaddressed", {}),
                                            ("mismatched", {"chat_id": 9})), 3):
        task_results.write_task_result(root, tid, "running", project_id=outer["id"], root_task_id=tid, **address)
        workers.RUNNING[tid] = {"task": {"id": tid, "project_id": outer["id"], "root_task_id": tid, **address},
                                "attempt": 1, "started_at": float(index)}

    path = registry._registry_path(root)
    document = json.loads(path.read_text(encoding="utf-8"))
    by_id = {row["id"]: row for row in document["projects"]}
    by_id["beyond-room"]["created_at"] = by_id["beyond-room"]["last_active_at"] = "2026-01-01T00:00:00Z"
    by_id["outer-room"]["created_at"] = by_id["outer-room"]["last_active_at"] = "2026-01-03T00:00:00Z"
    template = by_id["outer-room"]
    document["projects"].extend(
        {**template, "id": (pid := f"recent-{i:02d}"), "name": f"Recent {i:02d}",
         "chat_id": registry.project_chat_id(pid), "routing_incarnation": f"inc-{i:02d}",
         "created_at": f"2026-01-02T00:{i:02d}:00Z", "last_active_at": f"2026-01-02T00:{i:02d}:00Z"}
        for i in range(49)
    )
    document["projects"].append({"chat_id": 999, "name": "Neighbor without id"})
    path.write_text(json.dumps(document), encoding="utf-8")

    class _CountedProjects(list):
        def __init__(self, rows):
            super().__init__(rows)
            self.iterations = 0

        def __iter__(self):
            self.iterations += 1
            return super().__iter__()

    parses, project_lists, unexpected_calls = [], [], []
    real_snapshot = project_admission._registry_snapshot
    real_display = project_admission.display_registry_snapshot

    def counted_snapshot(*args, **kwargs):
        parses.append(bool(kwargs.get("require_known_absence")))
        return real_snapshot(*args, **kwargs)

    def counted_display(*args, **kwargs):
        snap = real_display(*args, **kwargs)
        if not (kwargs.get("sidebar") is True and kwargs.get("prove_absence") is True
                and kwargs.get("require_readable") is True):
            return snap
        wrapped = _CountedProjects(snap["projects"])
        project_lists.append(wrapped)
        return {**snap, "projects": wrapped}

    def unexpected(*_args, **_kwargs):
        unexpected_calls.append(1)
        raise AssertionError("extra registry or bindings traversal on /api/state")

    monkeypatch.setattr(project_admission, "_registry_snapshot", counted_snapshot)
    monkeypatch.setattr(project_admission, "display_registry_snapshot", counted_display)
    monkeypatch.setattr(registry, "display_registry_snapshot", counted_display)
    monkeypatch.setattr(registry, "project_thread_name", unexpected)

    with monkeypatch.context() as aborted:
        aborted.setattr(project_pages, "_room_snapshot", lambda *_a, **_k: (_ for _ in ()).throw(OSError("clock lost")))
        unverified = {row["activity_id"]: row["project_name"]
                      for row in _payload(_get(serving.app, b"view=compact"))["active_chat_activities"]}
    assert (unverified["moved-outer"], unverified["born-outer"],
            unverified["moved-beyond"], unverified["born-beyond"]) == ("outer-room", "", "beyond-room", "")
    parses.clear()
    project_lists.clear()

    with monkeypatch.context() as compact_only:
        for module, names in ((registry, ("all_task_project_bindings", "list_sidebar_projects", "readable_rooms",
                                          "projects_summary")),
                              (store_bindings, ("projection", "display")),
                              (publication, ("wire_bindings", "map_revision"))):
            for name in names:
                compact_only.setattr(module, name, unexpected)
        compact = _payload(_get(serving.app, b"view=compact"))
    assert unexpected_calls == []
    assert parses == [True, False], "only Main decisions' strict check and project_page's one display read"
    assert [rows.iterations for rows in project_lists] == [1], "snapshot['projects'] is walked once, inside _candidates"

    full = _payload(_get(serving.app))
    assert unexpected_calls == [] and all(rows.iterations == 1 for rows in project_lists)
    for body in (compact, full):
        listed = {row["id"]: row["name"] for row in body["projects"]}
        assert len(body["projects"]) == 50
        assert listed["outer-room"] == "Outer room" and "beyond-room" not in listed
        actors = {row["activity_id"]: row for row in body["active_chat_activities"]}
        assert (actors["moved-outer"]["chat_id"], actors["moved-outer"]["project_id"],
                actors["moved-outer"]["project_name"]) == (outer["chat_id"], "outer-room", "Outer room")
        assert (actors["born-outer"]["chat_id"], actors["born-outer"]["project_id"],
                actors["born-outer"]["project_name"]) == (outer["chat_id"], "outer-room", "Outer room")
        assert (actors["moved-beyond"]["chat_id"], actors["moved-beyond"]["project_id"],
                actors["moved-beyond"]["project_name"]) == (beyond["chat_id"], "beyond-room", "Beyond room")
        assert (actors["born-beyond"]["chat_id"], actors["born-beyond"]["project_id"],
                actors["born-beyond"]["project_name"]) == (beyond["chat_id"], "beyond-room", "Beyond room")
        assert (actors["main-lease"]["chat_id"], actors["main-lease"]["project_id"],
                actors["main-lease"]["project_name"]) == (1, "outer-room", "")
        assert (actors["unaddressed"]["chat_id"], actors["unaddressed"]["project_id"],
                actors["unaddressed"]["project_name"]) == (0, "outer-room", "")
        assert (actors["mismatched"]["chat_id"], actors["mismatched"]["project_id"],
                actors["mismatched"]["project_name"]) == (9, "outer-room", "")
        assert body["main_attention"] == [] and body["main_attention_complete"] is False
        assert {"reason": "project_registry_unavailable"} in body["main_attention_gaps"]
        assert {"reason": "owner_action_unconfirmed", "task_id": "held-helper"} in body["works_gaps"]
        assert {"reason": "owner_action_unconfirmed", "task_id": "born-beyond"} in body["works_gaps"]
        assert body["rooms"][str(outer["chat_id"])]["amber"] is False
        assert body["rooms"][str(beyond["chat_id"])]["amber"] is False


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


def test_the_sends_retirements_are_one_read_under_the_display_deadline(tmp_path, monkeypatch):
    """Real contention: the time the send read spent is unavailable to the one read of every send's retirement."""
    from contextlib import closing
    from types import SimpleNamespace

    from ouroboros import owner_pause, store_access
    from ouroboros.runtime_limits import USAGE_DISPLAY_LOCK_TIMEOUT_SEC
    from supervisor import tree_census
    from tests._store_journal_shared import exclusive_hold

    _owners(tmp_path, {"sent": {}, "other": {}, "quiet": {}})
    _seed_attempts(tmp_path, ("sent", "sent", "dispatched", "{}"), ("other", "other", "unresolved", "{}"))
    clock, grants = None, []
    spent = USAGE_DISPLAY_LOCK_TIMEOUT_SEC / 2
    deadline, bounded, sends = store.acquisition_deadline, store.bounded_wait, owner_pause.trees_model_requests

    def start_clock(seconds):
        nonlocal clock
        end = deadline(seconds)
        if clock is None:  # keep the virtual sampling clock on the deadline's own epoch
            clock = end - seconds
        return end

    def read_sends(*args, **kwargs):
        nonlocal clock
        try:
            return sends(*args, **kwargs)
        finally:
            clock += spent
            grants.clear()

    def sampled(seconds):
        granted = bounded(seconds)
        if seconds == store.STORE_WAIT_SEC:
            grants.append(granted)
        return granted

    with closing(exclusive_hold(tmp_path / "state/current.sqlite")) as lock:
        with monkeypatch.context() as patch:
            patch.setattr(store_access, "time", SimpleNamespace(monotonic=lambda: clock), raising=False)
            patch.setattr(store, "acquisition_deadline", start_clock)
            patch.setattr(store, "bounded_wait", sampled)
            patch.setattr(owner_pause, "trees_model_requests", read_sends)
            answers = tree_census.trees_model_handoffs(tmp_path, ["sent", "other", "quiet"])
            assert store_access.bounded_wait(10) == 10, "no short budget outlives the display read"
        lock.rollback()
    assert answers["quiet"] == [], "a tree that sent nothing needs no second read"
    for tree in ("sent", "other"):
        assert [row["kind"] for row in answers[tree]] == ["attempt_custody_unreadable"]
    assert grants == pytest.approx([spent]), "one acquisition for both trees"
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
    from ouroboros import projects_registry

    owners = _owners(tmp_path, {
        "main": {}, "project": {"chat_id": 10, "project_id": "p"}, "presence": {"chat_id": 11, "kind": "presence"},
        "place": {"chat_id": (1 << 40) + 14}, "owner-dm": {"chat_id": 12}, "reserved": {"chat_id": 13},
    }, phase="running")
    reads, unavailable = [], False

    def reserved(root, chats, **kw):
        asked = frozenset(chats)
        reads.append(asked)
        if unavailable:
            raise OSError("project registry unavailable")
        return {13: {"chat_id": 13}} if 13 in asked else {}

    def unexpected_full_scan(*args, **kwargs):
        raise AssertionError("conversion rooms must use batched by_chats, not a full registry scan")

    monkeypatch.setattr(projects_registry, "by_chats", reserved)
    monkeypatch.setattr(projects_registry, "list_reserved_projects", unexpected_full_scan)

    def offers(selection):
        snapshot = wp.works_snapshot(tmp_path, selection, {})
        return {w["work_id"]: w["convertible_to_project"] for w in snapshot["works"]}, snapshot["works_complete"]

    known = {"main": True, "project": False, "presence": False, "place": False}
    assert offers(owners[:4]) == (known, True) and reads == [], "a place room is told by its number, with no read"
    assert offers(owners) == ({**known, "owner-dm": True, "reserved": False}, True)
    assert len(reads) == 1 and {12, 13} <= reads[0] and 10 not in reads[0]
    reads.clear()
    unavailable = True
    assert offers(owners) == ({**known, "owner-dm": False, "reserved": False}, False)
    assert len(reads) == 1 and {12, 13} <= reads[0] and 10 not in reads[0]


@pytest.mark.parametrize("bound_root", [True, False])
def test_damaged_nearest_binding_stops_room_inheritance(tmp_path, monkeypatch, bound_root):
    """Neither a durable root nor its copied queue address can fill a hole in a nearer move."""
    from tests._bindings import save_bindings

    _, _, workers = _install_queue(tmp_path, monkeypatch)
    moves = {"parent": {"project_id": "outer", "project_chat_id": 10}} if bound_root else {}
    for tid, parent in (("parent", ""), ("child", "parent"), ("leaf", "child"), ("sibling", "parent")):
        row = {"chat_id": 1, "root_task_id": "parent"}
        if parent:
            row.update(parent_task_id=parent, delegation_role="subagent")
        elif not bound_root:
            row.update(chat_id=10, project_id="outer")
        task_results.write_task_result(tmp_path, tid, "running", **row)
        workers.RUNNING[tid] = {"task": {"id": tid, "_attempt": 1, **row}, "attempt": 1, "started_at": 1.0}
    for move in (None, {"task_id": "wrong", "project_id": "near", "project_chat_id": 20},
                 {"project_id": "near", "project_chat_id": 20}):
        save_bindings(tmp_path, {"bindings": {**moves, "child": move}})
        availability, owners = {"complete": True}, []
        census = gateway_state._chat_activities_snapshot_safe(
            tmp_path, wp.WorkBindings(tmp_path), direct_turns=[], availability=availability,
            decision_owners=owners, question_details=False)
        assert [r["activity_id"] for r in census] == ["parent"]
        rooms = {r["activity_id"]: (r["chat_id"], r["project_id"]) for r in owners}
        intact = bool(move and "task_id" not in move)
        assert rooms["parent"] == rooms["sibling"] == (10, "outer")
        assert rooms["child"] == rooms["leaf"] == ((20, "near") if intact else (1, ""))
        assert availability["complete"] is intact


def test_only_the_first_needed_unread_binding_stops_inheritance(tmp_path, monkeypatch):
    from tests._bindings import save_bindings
    from tests._state_publication import fail_actor_selection

    save_bindings(tmp_path, {"bindings": {"parent": {"project_id": "outer", "project_chat_id": 10},
                                          "child": {"project_id": "near", "project_chat_id": 20}}})
    bindings = wp.WorkBindings(tmp_path)
    bindings.include(("parent", "child"))
    fail_actor_selection(monkeypatch, "missing")
    row = {"chat_id": 1, "parent_task_id": "missing", "root_task_id": "parent"}
    assert wp.durable_binding({"parent_task_id": "parent"}, "missing", bindings) is None
    assert wp.durable_binding(row, "leaf", bindings) is None
    assert wp._bound_room(row, "child", bindings)["chat_id"] == 20
    assert bindings.unplaced == {"missing", "leaf"}
