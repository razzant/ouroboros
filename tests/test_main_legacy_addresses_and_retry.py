"""Legacy question addresses bind only from positive history evidence; a wait with no automatic
route keeps Main's real retry."""
import json
import time
from types import SimpleNamespace

import pytest

from ouroboros import obligations, model_wait, startup_migrations as migrations
from ouroboros.gateway.main_decisions import main_decisions_snapshot
from ouroboros.memory import Memory
from ouroboros.owner_quiz import quiz_states
from ouroboros.utils import append_jsonl
from tests.test_main_decisions import older_body_ask, project_task
from tests.test_model_wait import _action_for, live_wait as wait_fixture
from tests.test_llm_claudexor import setup as gateway_fixture
from tests.test_quota_rotation_fallback import MODEL, ROUTE_B, _history, _vendor_quota, _waits, result

setup, live_wait = gateway_fixture, wait_fixture


def _legacy(root, *ids):
    project = project_task(root)
    for qid in ids:
        older_body_ask(root, "task", qid, chat_id=1)
    return project


def _published(root, qid, chat_id):
    append_jsonl(root / "logs/chat.jsonl", {"direction": "out", "type": "quiz",
                 "task_id": "task", "chat_id": chat_id, "quiz": {"quiz_id": qid}})


def test_mixed_history_keeps_unique_publications_and_specific_unknowns(tmp_path, monkeypatch):
    project = _legacy(tmp_path, "known", "conflict", "missing")
    for qid, chat_id in [("known", project["chat_id"]), ("known", project["chat_id"]),
                         ("conflict", project["chat_id"]), ("conflict", 1)]:
        _published(tmp_path, qid, chat_id)
    append_jsonl(tmp_path / "logs/chat.jsonl", {"direction": "out", "type": "quiz", "quiz": "malformed"})
    (tmp_path / "memory").mkdir(exist_ok=True)
    (tmp_path / "memory/dialogue_blocks.json").write_text(json.dumps([
        {"gap_id": "older-unrelated-consolidation", "content": "[MEMORY GAP]"}]))
    assert migrations.prepare_startup_state(tmp_path)["question_publications"] == {"bound": 1, "unknown": 2}
    blocks = quiz_states(tmp_path, "task")
    assert blocks["known"]["publication_chat_id"] == project["chat_id"]
    assert blocks["known"]["chat_id"] == 1 and blocks["known"]["publication_evidence"] == "history"
    assert all("publication_chat_id" not in blocks[qid] for qid in ("conflict", "missing"))
    unknowns = obligations.members(tmp_path, "unknowns")
    assert unknowns["question:task:conflict"]["reason"] == "publication_address_ambiguous"
    assert unknowns["question:task:missing"]["reason"] == "publication_address_missing"
    assert {gap["kind"] for gap in unknowns["question:task:missing"]["history_gaps"]} == {
        "durable_consolidation_gap", "consolidation_cursor_missing"}
    snapshot = main_decisions_snapshot(tmp_path, [], {})
    assert [row["quiz_id"] for row in snapshot["current_questions"]] == ["known"]
    assert {gap["quiz_id"] for gap in snapshot["current_questions_gaps"]} == {"conflict", "missing"}
    monkeypatch.setattr(Memory, "read_chat_generations", lambda *_a, **_kw: pytest.fail("permanent gap replay"))
    assert migrations.prepare_startup_state(tmp_path)["question_publications"] == {}
    assert main_decisions_snapshot(tmp_path, [], {}) == snapshot


@pytest.mark.parametrize("failure", ["unstable", "unreadable", "exception"])
def test_transient_history_repairs_in_maintenance_and_clears_only_its_unknown(tmp_path, monkeypatch, failure):
    project = _legacy(tmp_path, "older")
    _published(tmp_path, "older", project["chat_id"])
    original = Memory.read_chat_generations
    reads = []

    def unavailable(self, **kwargs):
        reads.append(1)
        if failure == "exception":
            raise OSError("temporarily unreadable")
        rows, coverage = original(self, **kwargs)
        if failure == "unstable":
            return rows, {**coverage, "snapshot_stable": False}
        return [], {**coverage, "gaps": [{"kind": "generation_unreadable"}]}

    monkeypatch.setattr(Memory, "read_chat_generations", unavailable)
    migrations.prepare_startup_state(tmp_path)
    assert "publication_chat_id" not in quiz_states(tmp_path, "task")["older"]
    assert migrations.watermarks(tmp_path)["question_publication_retry"] == {"attempts": 1, "state": "pending"}
    for _ in range(3):
        assert not main_decisions_snapshot(tmp_path, [], {})["current_questions_complete"]
    assert reads == [1], "GET never repairs or scans history"
    obligations.add(tmp_path, "unknowns", "unrelated", {"reason": "retained uncertainty"})
    monkeypatch.setattr(Memory, "read_chat_generations", original)
    assert migrations.prepare_startup_state(tmp_path)["question_publications"] == {}
    from ouroboros.store_import import run_legacy_reconcile
    assert run_legacy_reconcile(tmp_path)["question_publications"] == {"bound": 1, "unknown": 0}
    assert quiz_states(tmp_path, "task")["older"]["publication_chat_id"] == project["chat_id"]
    unknowns = obligations.members(tmp_path, "unknowns")
    assert "question:task:older" not in unknowns and "unrelated" in unknowns
    assert migrations.watermarks(tmp_path)["question_publication_retry"] is None
    monkeypatch.setattr(Memory, "read_chat_generations", lambda *_a, **_kw: pytest.fail("repeat scan"))
    assert migrations.prepare_startup_state(tmp_path)["question_publications"] == {}


def test_persistent_unreadable_history_stops_boot_replay_until_explicit_rebuild(tmp_path, monkeypatch):
    project = _legacy(tmp_path, "older")
    _published(tmp_path, "older", project["chat_id"])
    original = Memory.read_chat_generations
    monkeypatch.setattr(Memory, "read_chat_generations", lambda *_a, **_kw: (
        [], {"snapshot_stable": True, "gaps": [{"kind": "generation_unreadable"}]}))
    assert migrations.prepare_startup_state(tmp_path)["question_publications"] == {"bound": 0, "unknown": 1}
    assert migrations.prepare_startup_state(tmp_path)["question_publications"] == {}
    from ouroboros.store_import import run_legacy_reconcile
    assert run_legacy_reconcile(tmp_path)["question_publications"] == {"bound": 0, "unknown": 1}
    assert migrations.watermarks(tmp_path)["question_publication_retry"] == {"attempts": 2, "state": "rebuild_required"}
    monkeypatch.setattr(Memory, "read_chat_generations", lambda *_a, **_kw: pytest.fail("unbounded boot replay"))
    assert migrations.prepare_startup_state(tmp_path)["question_publications"] == {}
    assert not main_decisions_snapshot(tmp_path, [], {})["current_questions_complete"]
    monkeypatch.setattr(Memory, "read_chat_generations", original)
    migrations.prepare_startup_state(tmp_path, rebuild=True)
    assert quiz_states(tmp_path, "task")["older"]["publication_chat_id"] == project["chat_id"]


@pytest.mark.parametrize("legacy_reconcile", [False, True])
def test_read_failure_during_question_import_keeps_claim_then_addressed_recovery_binds(tmp_path, monkeypatch, legacy_reconcile):
    from ouroboros import dialogue_store
    from tests._store_shared import unreadable_result

    project = _legacy(tmp_path, "address", "unanswered")
    migrations.prepare_startup_state(tmp_path)
    held = obligations.members(tmp_path, "unknowns")
    switch = unreadable_result(monkeypatch, "task", root=tmp_path)
    migrations.migrate_question_publications(tmp_path, legacy=legacy_reconcile, rebuild=not legacy_reconcile)
    after = obligations.members(tmp_path, "unknowns")
    assert {key: after[key] for key in held} == held  # an unreadable document never means absent questions
    assert "question-document:task" in after
    switch["on"] = False
    dialogue_store.append(tmp_path, "chat", {"type": "quiz", "direction": "out", "task_id": "task",
        "chat_id": project["chat_id"], "quiz": {"quiz_id": "address"}})
    monkeypatch.setattr(Memory, "read_chat_generations", lambda *_a, **_kw: pytest.fail("history scanned on boot"))
    from ouroboros import server_maintenance
    monkeypatch.setattr(server_maintenance, "_startup_live_task_ids", lambda *_a, **_kw: {"task"})
    report = server_maintenance._run_startup_task_recovery(tmp_path, tmp_path, skip_live_data=False, prior_worker_pids=set())
    assert not report["errors"]
    assert quiz_states(tmp_path, "task")["address"]["publication_chat_id"] == project["chat_id"]
    assert set(obligations.members(tmp_path, "unknowns")) == {"question:task:unanswered"}
    assert "task" in obligations.members(tmp_path, "owner_questions")


@pytest.mark.parametrize("rebuild", [False, True])
def test_unreadable_question_document_alone_gets_one_maintenance_retry(tmp_path, monkeypatch, rebuild):
    from ouroboros import maintenance_jobs
    from ouroboros.store_import import run_legacy_reconcile
    from tests._store_shared import unreadable_result

    migrations.prepare_startup_state(tmp_path)
    _legacy(tmp_path, "only-ask")  # no earlier per-question verdict
    unreadable_result(monkeypatch, "task", root=tmp_path)
    migrations.migrate_question_publications(tmp_path, legacy=not rebuild, rebuild=rebuild)
    assert set(obligations.members(tmp_path, "unknowns")) == {"question-document:task"}
    assert migrations.watermarks(tmp_path)["question_publication_retry"] == {"attempts": 1, "state": "pending"}
    migrations.prepare_startup_state(tmp_path)
    assert maintenance_jobs.job(tmp_path, "legacy_reconcile")["state"] == "pending"
    assert run_legacy_reconcile(tmp_path)["state"] == "done"
    assert migrations.watermarks(tmp_path)["question_publication_retry"] == {"attempts": 2, "state": "rebuild_required"}
    migrations.prepare_startup_state(tmp_path)
    assert maintenance_jobs.job(tmp_path, "legacy_reconcile")["state"] == "done"
    assert set(obligations.members(tmp_path, "unknowns")) == {"question-document:task"}


@pytest.mark.parametrize("skipped", [None, b"{unreadable old row\n", b"[]\n"],
                         ids=["intact-history", "malformed-row", "non-object-row"])
def test_document_recovery_resolves_to_exact_question_holds_on_ordinary_boot(tmp_path, monkeypatch, skipped):
    from ouroboros import dialogue_import, dialogue_store, server_maintenance
    from ouroboros.store_import import run_legacy_reconcile
    from tests._store_shared import unreadable_result

    migrations.prepare_startup_state(tmp_path)
    project = _legacy(tmp_path, "known", "ambiguous", "unanswered")
    failure = unreadable_result(monkeypatch, "task", root=tmp_path)
    migrations.migrate_question_publications(tmp_path, legacy=True)
    assert set(obligations.members(tmp_path, "unknowns")) == {"question-document:task"}
    failure["on"] = False
    for qid, chat_id in [("known", project["chat_id"]), ("ambiguous", project["chat_id"]), ("ambiguous", 1)]:
        dialogue_store.append(tmp_path, "chat", {"type": "quiz", "direction": "out", "task_id": "task",
            "chat_id": chat_id, "quiz": {"quiz_id": qid}})
    if skipped:
        # Add legacy history only after the fresh root has a Project registry.
        archive = tmp_path / "archive"
        archive.mkdir(exist_ok=True)
        (archive / "chat_20261001T000000.jsonl").write_bytes(skipped)
        dialogue_import.run_dialogue_import(tmp_path)
        coverage = dialogue_store.range_coverage(tmp_path, "chat")
        assert coverage["imported"] and coverage["gaps"] == 1
    obligations.add(tmp_path, "unknowns", "other", {"task_id": "task", "reason": "unrelated"})
    full_reader = Memory.read_chat_generations
    monkeypatch.setattr(Memory, "read_chat_generations", lambda *_a, **_k: pytest.fail("history scanned on boot"))
    monkeypatch.setattr(server_maintenance, "_startup_live_task_ids", lambda *_a, **_kw: {"task"})
    first_holds = None
    for _ in range(2):
        report = server_maintenance._run_startup_task_recovery(tmp_path, tmp_path,
                                                              skip_live_data=False, prior_worker_pids=set())
        assert not report["errors"] and "task" in report["unresolved"]
        held = obligations.members(tmp_path, "unknowns")
        blocks = quiz_states(tmp_path, "task")
        if skipped:
            assert set(held) == {"other", *(f"question:task:{qid}" for qid in blocks)}
            for key in held.keys() - {"other"}:
                assert held[key]["reason"] == "publication_history_unavailable"
                assert held[key]["history_gaps"] == [{"kind": "indexed_rows_skipped", "count": 1}]
            assert all("publication_chat_id" not in block for block in blocks.values())
        else:
            assert {key: row["reason"] for key, row in held.items()} == {
                "other": "unrelated", "question:task:ambiguous": "publication_address_ambiguous",
                "question:task:unanswered": "publication_address_missing"}
            assert blocks["known"]["publication_chat_id"] == project["chat_id"]
            assert all("publication_chat_id" not in blocks[qid] for qid in ("ambiguous", "unanswered"))
        assert not any(blocks[qid].get("delivery") for qid in ("known", "ambiguous", "unanswered"))
        assert first_holds is None or first_holds == held  # stable claims are not republished
        first_holds = held
    assert migrations.prepare_startup_state(tmp_path)["question_publications"] == {}  # schedules the pending retry
    monkeypatch.setattr(Memory, "read_chat_generations", full_reader)
    report = run_legacy_reconcile(tmp_path)
    assert report["state"] == "done"
    blocks = quiz_states(tmp_path, "task")
    if skipped:
        assert report["question_publications"] == {"bound": 0, "unknown": 3}
        assert all("publication_chat_id" not in block for block in blocks.values())
        kind = "jsonl_non_object" if skipped == b"[]\n" else "jsonl_malformed"
        for qid in blocks:
            hold = obligations.members(tmp_path, "unknowns")[f"question:task:{qid}"]
            assert hold["reason"] == "publication_history_unavailable"
            assert [gap["kind"] for gap in hold["history_gaps"]] == [kind]
    else:
        assert blocks["known"]["publication_chat_id"] == project["chat_id"]


def test_moving_chat_during_addressed_boot_leaves_the_previous_claim(tmp_path, monkeypatch):
    from ouroboros import dialogue_store, server_maintenance

    project = _legacy(tmp_path, "address")
    migrations.prepare_startup_state(tmp_path)
    held = obligations.members(tmp_path, "unknowns")
    assert held["question:task:address"]["reason"] == "publication_address_missing"
    dialogue_store.append(tmp_path, "chat", {"type": "quiz", "direction": "out", "task_id": "task",
        "chat_id": project["chat_id"], "quiz": {"quiz_id": "address"}})
    probes = dialogue_store.iter_probes

    def moving(root, stream, *a, **kw):
        yield from probes(root, stream, *a, **kw)
        dialogue_store.append(root, stream, {"direction": "out", "type": "message", "chat_id": 1,
                                             "task_id": "another-task", "text": "Unrelated reply"})

    monkeypatch.setattr(Memory, "read_chat_generations", lambda *_a, **_kw: pytest.fail("history scanned on boot"))
    monkeypatch.setattr(server_maintenance, "_startup_live_task_ids", lambda *_a, **_kw: {"task"})
    with monkeypatch.context() as fault:
        fault.setattr(dialogue_store, "iter_probes", moving)
        report = server_maintenance._run_startup_task_recovery(tmp_path, tmp_path, skip_live_data=False, prior_worker_pids=set())
    assert not report["errors"] and obligations.members(tmp_path, "unknowns") == held
    assert "publication_chat_id" not in quiz_states(tmp_path, "task")["address"]
    report = server_maintenance._run_startup_task_recovery(tmp_path, tmp_path, skip_live_data=False, prior_worker_pids=set())
    assert not report["errors"] and obligations.members(tmp_path, "unknowns") == {}
    assert quiz_states(tmp_path, "task")["address"]["publication_chat_id"] == project["chat_id"]


@pytest.mark.parametrize("unrelated_rows", [50, 500])
def test_addressed_boot_only_decodes_quizzes_for_the_asker(tmp_path, monkeypatch, unrelated_rows):
    from ouroboros import dialogue_store, server_maintenance

    project = _legacy(tmp_path, "unknown-address")
    migrations.prepare_startup_state(tmp_path)
    held = obligations.members(tmp_path, "unknowns")
    key = "question:task:unknown-address"
    assert held[key]["reason"] == "publication_address_missing"
    for i in range(unrelated_rows):
        dialogue_store.append(tmp_path, "chat", {"type": "message", "direction": "out", "task_id": "task",
                              "chat_id": project["chat_id"], "text": f"An unrelated reply {i}"})
    dialogue_store.append(tmp_path, "chat", {"type": "quiz", "direction": "out", "task_id": "task",
                          "chat_id": project["chat_id"], "quiz": {"quiz_id": "another-quiz"}})
    decoded = []
    probe = dialogue_store._probed  # the body capture passed here has already selected its row coordinates

    def observe(chosen, pages):
        decoded.extend(chosen)
        return probe(chosen, pages)

    monkeypatch.setattr(dialogue_store, "_probed", observe)
    monkeypatch.setattr(Memory, "read_chat_generations", lambda *_a, **_kw: pytest.fail("history scanned on boot"))
    monkeypatch.setattr(server_maintenance, "_startup_live_task_ids", lambda *_a, **_kw: {"task"})
    for _ in range(2):
        decoded.clear()
        report = server_maintenance._run_startup_task_recovery(tmp_path, tmp_path, skip_live_data=False, prior_worker_pids=set())
        assert "task" in report["script_blockers"] and not report["errors"]
        assert obligations.members(tmp_path, "unknowns") == held
        assert len(decoded) == 1


def test_question_recovery_keeps_replacement_claim_and_pending_closure(tmp_path, monkeypatch):
    from ouroboros import dialogue_store, owner_quiz

    _legacy(tmp_path, "replaced", "closing")
    migrations.prepare_startup_state(tmp_path)
    held = obligations.members(tmp_path, "unknowns")
    owner_quiz.record_asked(tmp_path, "task", quiz_id="native", question="Pending", options=["Yes"])
    assert owner_quiz.record_closed(tmp_path, "task", quiz_id="native", reason="Withdrawn", actor_task_id="task")["ok"]
    assert owner_quiz.record_closed(tmp_path, "task", quiz_id="closing", reason="Withdrawn", actor_task_id="task")["ok"]
    owner_quiz.record_quiz_delivery_failure(tmp_path, "task", "closing", "publication_address_unknown")

    def delayed(quizzes):
        quizzes["closing"]["delivery"]["publication_pending"] = True
        return True

    owner_quiz._mutate_projection(tmp_path, "task", delayed)  # closure still owns publication, even with a stale verdict
    saved = quiz_states(tmp_path, "task")
    key = "question:task:replaced"
    obligations.record_gap(tmp_path, key, task_id="task", quiz_id="replaced", reason="new_owner")
    replacement = obligations.members(tmp_path, "unknowns")[key]
    dialogue_store.append(tmp_path, "chat", {"type": "quiz", "direction": "out", "task_id": "task",
        "chat_id": 1, "quiz": {"quiz_id": "replaced"}})
    assert not migrations.recheck_question_gaps(tmp_path, held, closures_only=True)
    # Even a read proving the current address cannot remove a later claim; it remains its owner's to assess.
    assert migrations.recheck_question_gaps(tmp_path, held) == 0
    actual = quiz_states(tmp_path, "task")
    assert actual["replaced"]["publication_chat_id"] == 1
    assert {qid: actual[qid] for qid in ("native", "closing")} == {qid: saved[qid] for qid in ("native", "closing")}
    assert obligations.members(tmp_path, "unknowns") == {**held, key: replacement}


@pytest.mark.parametrize("change", [{"question": "A different current block"}, {"chat_id": True}],
                         ids=["different-question", "equal-in-python-but-not-in-json"])
def test_question_replacement_after_history_read_cannot_take_the_old_binding(tmp_path, monkeypatch, change):
    from ouroboros import dialogue_store, owner_quiz

    _legacy(tmp_path, "address")
    migrations.prepare_startup_state(tmp_path)
    held = obligations.members(tmp_path, "unknowns")
    dialogue_store.append(tmp_path, "chat", {"type": "quiz", "direction": "out", "task_id": "task",
        "chat_id": 1, "quiz": {"quiz_id": "address"}})
    original = migrations._legacy_question_publications

    def replaced(root, needed, **kwargs):
        proof = original(root, needed, **kwargs)
        assert proof[0] == {("task", "address"): 1}

        def replace(quizzes):
            quizzes["address"].update(change)
            return True

        owner_quiz._mutate_projection(root, "task", replace)
        return proof

    monkeypatch.setattr(migrations, "_legacy_question_publications", replaced)
    assert migrations.recheck_question_gaps(tmp_path, held) == 0
    block = quiz_states(tmp_path, "task")["address"]
    assert all(block[key] is value if type(value) is bool else block[key] == value for key, value in change.items())
    assert "publication_chat_id" not in block
    assert obligations.members(tmp_path, "unknowns") == held


@pytest.mark.parametrize("arrives_during_read", [False, True], ids=["damaged-map", "racing-sibling"])
def test_question_binding_keeps_opaque_sibling_and_document_hold(tmp_path, monkeypatch, arrives_during_read):
    from ouroboros import dialogue_store, server_maintenance
    from ouroboros.task_store import patch_document, read_document

    _legacy(tmp_path, "address")
    migrations.prepare_startup_state(tmp_path)
    dialogue_store.append(tmp_path, "chat", {"type": "quiz", "direction": "out", "task_id": "task",
                          "chat_id": 1, "quiz": {"quiz_id": "address"}})
    # The reconciler already owes the whole document; binding a readable neighbor must not erase the reason.
    obligations.record_gap(tmp_path, "question-document:task", task_id="task", reason="question_document_unreadable")
    held = obligations.members(tmp_path, "unknowns")["question-document:task"]
    opaque = ["opaque", False, 0]

    def damage():
        patch_document(tmp_path, "task", lambda row: {**row, "owner_quiz": {**row["owner_quiz"], "damaged": opaque}})

    if not arrives_during_read:
        damage()
    else:
        original = migrations._legacy_question_publications

        def with_race(root, needed, **kwargs):
            result = original(root, needed, **kwargs)
            if result[0]:
                damage()
            return result

        monkeypatch.setattr(migrations, "_legacy_question_publications", with_race)

    monkeypatch.setattr(server_maintenance, "_startup_live_task_ids", lambda *_a, **_kw: {"task"})
    for _ in range(2):
        report = server_maintenance._run_startup_task_recovery(tmp_path, tmp_path,
                                                              skip_live_data=False, prior_worker_pids=set())
        quizzes = read_document(tmp_path, "task")["owner_quiz"]
        assert quizzes["address"]["publication_chat_id"] == 1 and quizzes["damaged"] == opaque
        assert "task" in report["script_blockers"]
        assert obligations.members(tmp_path, "unknowns") == {"question-document:task": held}


@pytest.mark.parametrize("alternate", [False, True])
def test_no_reset_wait_exposes_main_retry_until_an_automatic_route_can_resume(live_wait, monkeypatch, alternate):
    root, gateway, client, _owner, events, decide = live_wait
    project = project_task(root, task_id="task-one")
    gateway.results = [_vendor_quota(reset=False), _vendor_quota(reset=False), result(route=ROUTE_B) if alternate else result()]
    gateway.dispatch = ["response_received"] * 3
    clock = SimpleNamespace(now=time.monotonic())
    seen = []

    def activity():
        waits = _waits(events)
        return {"activity_id": "task-one", "project_id": project["id"], "phase": "working",
                "task_attempt": 1, "model_waits": {waits[-1]["wait_id"]: waits[-1]}}

    def sleep(seconds):
        clock.now += seconds
        assert len(gateway.accepted_operations) == 2, "metadata checking never resends the refused operation"
        [attention] = main_decisions_snapshot(root, [activity()], {})["main_attention"]
        [wait] = attention["model_waits"].values()
        assert wait["requires_owner_action"] is True and wait["auto_continue"] is True
        if not alternate:
            assert decide(_action_for({**wait, "task_id": "task-one"}, "retry")).status_code == 202

    def catalog(*_a, **_kw):
        account = "account-b" if alternate and seen else "account-a"
        seen.append(account)
        return {"source": "codex", "credentialProfileId": account, "models": [{"id": "exact-model"}]}

    monkeypatch.setattr(model_wait, "time", SimpleNamespace(monotonic=lambda: clock.now, time=time.time, sleep=sleep))
    monkeypatch.setattr(client, "claudexor_model_catalog", catalog)
    client.chat(_history(), MODEL, model_role="main", cache_affinity="affinity")
    assert _waits(events)[-1]["resolution"] == ("resource_available" if alternate else "retry_requested")
    assert _waits(events)[-1]["requires_owner_action"] is False
    assert main_decisions_snapshot(root, [activity()], {})["main_attention"] == []
    assert seen == (["account-a", "account-b"] if alternate else ["account-a"])
    assert len(gateway.accepted_operations) == 3
