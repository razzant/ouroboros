"""Apply's saved late turn uses the receiver's verified interval reader and existing queue custody."""

from types import SimpleNamespace

import pytest

from ouroboros import delegate_restart_records as records, server_process, store_switch
from supervisor import git_ops, restart_retention, update_merge, update_quiz_turn as quiz, worker_chat_lane
from supervisor.events_budget import budget_hold_fact
from tests._restart_saved_work_helpers import _ack, _stop_and_boot, enqueue, runtime as runtime

COMMIT = "d" * 40
RETURN = "aa" * 16
READER_LINE = f'QUIZ_READER = "{quiz.QUIZ_READER}"'.encode("ascii")


@pytest.mark.parametrize("reader", [b"old", READER_LINE, None])
def test_replace_names_quiz_only_for_the_exact_receiver(runtime, monkeypatch, reader):
    from ouroboros.answer_facts import OWNER_PRESS
    from ouroboros.owner_words import FIELD, governing_words_for_schedule

    enqueue(runtime, "ordinary")
    before = enqueue(runtime, "quiz-before", metadata={quiz.WINDOW: 17})
    continued = enqueue(runtime, "quiz-continue", metadata={"continuation": {"owner_sources": {"original": {
        quiz.AFTER_ANSWER: [{"content": "Do not send the earlier draft"}]}}}})
    approval = {"source": OWNER_PRESS, "source_task_id": "requester", "quiz_id": "q1", "content": "Yes",
        "ts": "2026-12-16T08:00:00Z", "reply_to": {"address": "quiz q1 of task requester",
        "author": "Ouroboros, task requester", "text": "Send the draft?"}}
    correction = {"source": quiz.AFTER_ANSWER, "source_task_id": "requester", "after_quiz": "q1",
        "content": "Do not send the earlier draft", "row_sha256": "b" * 64,
        "ts": "2026-12-16T08:01:00Z", "msg_id": "fixture-row"}
    child_words = governing_words_for_schedule(SimpleNamespace(task_id="requester", task_metadata={},
        _owner_directives=[{**approval, quiz.AFTER_ANSWER: [correction]}]))
    assert any(word.get(quiz.AFTER_ANSWER) == [correction] for word in child_words[FIELD])
    child = enqueue(runtime, "quiz-child", metadata=child_words)
    ordinary_words = governing_words_for_schedule(SimpleNamespace(task_id="requester", task_metadata={},
        _owner_directives=[approval]))
    ordinary_child = enqueue(runtime, "ordinary-child", metadata=ordinary_words)
    restart_retention.prepare_restart_returns(runtime.root, {}, runtime.queue.PENDING,
                                               transaction_id=RETURN, quiz_reader=False)
    after = enqueue(runtime, "quiz-after", metadata={quiz.WINDOW: 18})
    assert quiz._name_late_row(runtime.root, after, RETURN) is None
    restart_retention.name_late_returns(runtime.root, RETURN)
    ordinary_ids = {"ordinary", ordinary_child["id"]}
    restricted_ids = {before["id"], after["id"], continued["id"], child["id"]}
    assert set(records.RestartLook(runtime.root).decision()["queue_ids"]) == ordinary_ids
    assert not budget_hold_fact(before) and not budget_hold_fact(after)

    monkeypatch.setattr(runtime.workers, "_repo_writer_return_id", RETURN)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", runtime.root)
    monkeypatch.setattr(git_ops, "REPO_DIR", runtime.root)
    probes = []

    def target_file(repo, commit, rel):
        probes.append((repo, commit, rel))
        if reader is None:
            raise store_switch.TargetReadError("target unreadable")
        return reader

    monkeypatch.setattr(store_switch, "target_file_bytes", target_file)
    quiz.bind_apply_quiz_reader(COMMIT)
    assert probes == [(runtime.root, COMMIT, "supervisor/update_quiz_turn.py")]
    selected = records.RestartLook(runtime.root).decision()
    assert selected[quiz.QUIZ_READER] is (reader == READER_LINE)
    assert set(selected["queue_ids"]) == ordinary_ids | (restricted_ids if reader == READER_LINE else set())

    _ack(runtime.root, RETURN)
    monkeypatch.setattr(runtime.workers, "WORKERS", {})
    _stop_and_boot(runtime.queue, runtime.workers)
    rows = {row["id"]: row for row in runtime.queue.PENDING}
    assert set(rows) == ordinary_ids | restricted_ids
    assert {tid for tid, row in rows.items() if budget_hold_fact(row)} == (
        restricted_ids if reader != READER_LINE else set())


def test_same_generation_abort_needs_no_restore_grant(runtime, monkeypatch):
    monkeypatch.setattr(runtime.workers, "_repo_writer_return_id", "")
    monkeypatch.setattr(runtime.workers, "_repo_writer_gate_reason", "")
    monkeypatch.setattr(update_merge, "active_update_tx", lambda: {})
    runtime.workers.close_repo_writer_admission("managed_update:replace_recovery", RETURN)
    row = enqueue(runtime, "saved-quiz", metadata={quiz.WINDOW: 17})
    restart_retention.prepare_restart_returns(runtime.root, {}, [row], transaction_id=RETURN, quiz_reader=False)
    assert row["id"] not in records.RestartLook(runtime.root).decision()["queue_ids"]
    assert runtime.workers.open_repo_writer_admission_after_update_abort("managed_update:replace_recovery")
    [pending] = [entry for entry in runtime.queue.PENDING if entry["id"] == row["id"]]
    assert not budget_hold_fact(pending) and pending["admitted_dispatch"] == "none"


@pytest.mark.parametrize("before_cut", [True, False], ids=["cut-names", "receipt-extends"])
def test_compatible_apply_names_receipt_released_on_either_side_of_final_cut(runtime, monkeypatch, before_cut):
    pending = runtime.queue.PENDING
    restart_retention.prepare_restart_returns(runtime.root, {}, [], transaction_id=RETURN, quiz_reader=False)
    monkeypatch.setattr(runtime.workers, "_repo_writer_return_id", RETURN)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", runtime.root)
    monkeypatch.setattr(quiz, "target_reads_quiz_interval", lambda repo, commit: commit == COMMIT)
    select = restart_retention.prepare_restart_returns

    if before_cut:
        row = enqueue(runtime, "quiz-race", metadata={quiz.WINDOW: 17})
        assert quiz._name_late_row(runtime.root, row, RETURN) is None
    else:
        def before_publish(root, running, cut, **kwargs):
            if isinstance(cut, runtime.queue.QueueReturnCut):
                assert pending == [] and cut == []
                row = enqueue(runtime, "quiz-race", metadata={quiz.WINDOW: 17})
                assert quiz._name_late_row(root, row, RETURN) is True
            return select(root, running, cut, **kwargs)

        monkeypatch.setattr(restart_retention, "prepare_restart_returns", before_publish)

    quiz.bind_apply_quiz_reader(COMMIT)
    assert [row["id"] for row in pending] == ["quiz-race"]
    assert records.RestartLook(runtime.root).decision()["queue_ids"] == ["quiz-race"]


@pytest.mark.parametrize("supported", [False, True], ids=["older", "compatible"])
def test_active_deferred_seed_is_held_for_older_boot(runtime, monkeypatch, supported):
    from ouroboros.task_results import load_task_result, write_task_result
    from supervisor import restart_returns, task_admission

    active = runtime.workers.RUNNING
    row = enqueue(runtime, "active-quiz", chat_id=1, metadata={quiz.WINDOW: 17}, _is_direct_chat=True, _attempt=1)
    row["admitted_dispatch"] = "possible"
    write_task_result(runtime.root, row["id"], "running", task_attempt=1,
                      admitted_dispatch="possible", admitted_dispatch_attempt=1)
    earlier = load_task_result(runtime.root, row["id"], strict=True)
    runtime.queue.PENDING.remove(row)
    active.clear()
    active[row["id"]] = {"task": row, "attempt": 1, "worker_id": 9}
    monkeypatch.setattr(task_admission, "seed_returnable", lambda root, task, attempt: task is row and attempt == 1)
    decision = restart_retention.prepare_restart_returns(runtime.root, active, [], transaction_id=RETURN,
        owner_wait_ids=(), delegate_ids=[row["id"]], quiz_reader=supported)
    ids = {row["id"]} if supported else set()
    assert decision == ids
    receipt = records.RestartLook(runtime.root).decision()
    assert set(receipt["return_ids"]) == set(receipt["task_ids"]) == ids
    if not supported:
        # Mere worker identity is no exit proof. Only the confirmed-dead slot with this exact task
        # leaves an ordinary pending D5 seed, which the old receiver can hold without reading WINDOW.
        retain = restart_retention.retain_saved_running
        pending = runtime.queue.PENDING
        assert not retain(active, [], runtime.root, pending=pending, dead_workers={(9, "other")})
        assert not pending and active[row["id"]]["task"] is row
        assert retain(active, [], runtime.root, pending=pending, dead_workers={(9, row["id"])}) == [row["id"]]
        assert not active and pending[0][task_admission.SEED_RETURN]["from_attempt"] == 1
        assert pending[0]["_attempt"] == 2 and pending[0]["metadata"] == row["metadata"]
        assert pending[0]["admitted_dispatch"] == "none" and not budget_hold_fact(pending[0])
        assert row["admitted_dispatch"] == "possible"
        assert load_task_result(runtime.root, row["id"], strict=True) == earlier
        assert task_admission.prestart_returned_unsent(pending[0], earlier)["seed_return"] is True
        # A legacy snapshot reader's ordinary, unselected pending route needs no D5 code to hold it.
        monkeypatch.setattr(task_admission, "prestart_returned_unsent", lambda *_a, **_kw: {})
        _ack(runtime.root, RETURN)
        monkeypatch.setattr(runtime.workers, "WORKERS", {})
        _stop_and_boot(runtime.queue, runtime.workers)
        [held] = [item for item in runtime.queue.PENDING if item["id"] == row["id"]]
        assert budget_hold_fact(held)["reason"] == "saved_work_hold" and held["_attempt"] == 2
        # Another closed door still cannot select the already held queue row.
        next_id = "bb" * 16
        assert not restart_retention.prepare_restart_returns(runtime.root, {}, [held], transaction_id=next_id,
                                                             quiz_reader=True)
        assert row["id"] not in restart_returns.returned_ids(records.RestartLook(runtime.root).decision())


def test_d5_successor_does_not_clear_existing_dispatch_refusal():
    from supervisor.events_budget import hold_budget_row
    from supervisor.restart_returns import queued_stopped_seed
    from ouroboros.work_stop import continuation_refusal

    task = {"id": "quiz", "admitted_dispatch": "possible"}
    hold_budget_row(task, reason="dispatch_outcome_unknown", extra={"refusal_basis": "dispatch_unconfirmed"})
    successor = queued_stopped_seed(task, {}, {"source_task_id": "quiz", "from_attempt": 1})
    assert successor["admitted_dispatch"] == "possible"
    assert continuation_refusal(task) == continuation_refusal(successor)


@pytest.mark.parametrize("receiver", [None, READER_LINE, b"old", b"deferred-switch"])
def test_manual_restart_checks_actual_checkout_before_grace(runtime, monkeypatch, receiver):
    from ouroboros import body_adoption

    def no_adoption_probe(*_):
        pytest.fail("manual Restart does not run the candidate Git reader")

    monkeypatch.setattr(body_adoption, "candidate_file_state", no_adoption_probe)
    restart, root = runtime.restart, runtime.root
    source = root / "supervisor/update_quiz_turn.py"
    source.parent.mkdir(exist_ok=True)
    source.write_bytes(READER_LINE)  # the serving tree deliberately is compatible
    if receiver == b"deferred-switch":
        (root / store_switch.INTENT_REL).write_text('{}', encoding="utf-8")
    events = []

    def checkout(**_kw):
        events.append("checkout")
        if receiver is None:
            source.unlink()
        elif receiver != b"deferred-switch":
            source.write_bytes(receiver)
        return True, ""

    def checked(drive, repo):
        assert events == ["checkout"]
        events.append("reader")
        return reads(drive, repo)

    def stops(_ctx):
        assert restart._LAST_RETURN_TX["quiz_reader"] is (receiver == READER_LINE)
        events.append("stop")
        return []

    from contextlib import nullcontext

    reads = quiz.checkout_reads_quiz_interval
    monkeypatch.setattr(restart, "DATA_DIR", root)
    monkeypatch.setattr(restart, "_LAST_RETURN_TX", {"id": ""})
    monkeypatch.setattr(restart, "_OWNER_STOP_BEGAN", SimpleNamespace(set=lambda: None))
    monkeypatch.setattr(restart, "capture_history_handoff", nullcontext)
    monkeypatch.setattr(restart, "_safe_restart_serialized", lambda fn, **kw: fn(**kw))
    monkeypatch.setattr(restart, "_stop_owned_work", stops)
    monkeypatch.setattr(restart, "_request_restart_exit", lambda **_: events.append("exit"))
    monkeypatch.setattr(quiz, "checkout_reads_quiz_interval", checked)
    assert restart._perform_owner_restart(SimpleNamespace(REPO_DIR=root, safe_restart=checkout)) == (True, "")
    assert events == ["checkout", "reader", "stop", "exit"]


@pytest.mark.parametrize(("candidate", "expected"), [(("none", None), True), (("untouched", None), True),
    (("changed", READER_LINE), True), (("changed", b"old"), False), (("unknown", None), False)])
def test_planned_restart_checks_bound_candidate_before_teardown(runtime, monkeypatch, candidate, expected):
    from ouroboros import body_adoption, server_control

    root, probes = runtime.root, []
    marker = root / "supervisor/update_quiz_turn.py"
    marker.parent.mkdir()
    marker.write_bytes(READER_LINE)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", root)
    monkeypatch.setattr(git_ops, "REPO_DIR", root)
    monkeypatch.setattr(runtime.workers, "_repo_writer_return_id", "")
    monkeypatch.setattr(update_merge, "read_update_tx_strict", lambda: ("absent", {}))
    monkeypatch.setattr(server_control, "panic_termination_requested", lambda: False)

    def candidate_file(drive, path):
        probes.append((drive, path))
        return candidate

    monkeypatch.setattr(body_adoption, "candidate_file_state", candidate_file)
    assert quiz.planned_update_quiz_return() == ("", expected)
    assert probes == [(root, "supervisor/update_quiz_turn.py")]
    monkeypatch.setattr(server_control, "panic_termination_requested", lambda: True)
    assert quiz.planned_update_quiz_return() == ("", False)
    assert len(probes) == 1


@pytest.mark.parametrize("fault", [OSError("temporary read failure"), FileNotFoundError("temporary ENOENT")])
def test_planned_restart_cannot_assume_checkout_after_handoff_read_error(runtime, monkeypatch, fault):
    import builtins

    from ouroboros import body_adoption, body_switch, server_control

    root = runtime.root
    marker = root / "supervisor/update_quiz_turn.py"
    marker.parent.mkdir()
    marker.write_bytes(READER_LINE)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", root)
    monkeypatch.setattr(git_ops, "REPO_DIR", root)
    monkeypatch.setattr(runtime.workers, "_repo_writer_return_id", "")
    monkeypatch.setattr(update_merge, "read_update_tx_strict", lambda: ("absent", {}))
    monkeypatch.setattr(server_control, "panic_termination_requested", lambda: False)
    assert quiz.planned_update_quiz_return() == ("", True)  # confirmed absence

    directory = body_adoption.helper_dir(root)
    directory.mkdir(parents=True)
    handoff = {"phase": "authorized", "restart_bound": True, "cand": COMMIT, "repo_dir": str(root),
               "switch": [{"path": "supervisor/update_quiz_turn.py"}]}
    body_switch.write_handoff(str(directory), handoff)
    path = directory / body_switch.HANDOFF_NAME
    before, original_open, git_reads = path.read_bytes(), builtins.open, []
    attempts = 0

    def read_once(file, *args, **kwargs):
        nonlocal attempts
        if file == str(path):
            attempts += 1
            if attempts == 1:
                raise fault
        return original_open(file, *args, **kwargs)

    def git_read(cmd, **kwargs):
        git_reads.append(cmd)
        assert kwargs["env"]["GIT_NO_LAZY_FETCH"] == "1"
        return 0, b"older body", b""

    monkeypatch.setattr(builtins, "open", read_once)
    monkeypatch.setattr(git_ops, "_run_git_process_bounded", git_read)
    assert quiz.planned_update_quiz_return() == ("", False)
    assert (attempts, git_reads) == (1, [])  # not the same result as absence, and no retry or arming
    assert quiz.planned_update_quiz_return() == ("", False)  # now the real (incompatible) candidate can be read
    assert attempts == 2 and git_reads == [["git", "show", f"{COMMIT}:supervisor/update_quiz_turn.py"]]
    assert path.read_bytes() == before


@pytest.mark.parametrize("case", ["assisted", "recovered-assist", "wrong-resolver", "landed", "future", "foreign-tree", "manual-restore"])
def test_verified_update_windows_choose_the_apply_admission_door(runtime, monkeypatch, case):
    """Start at the accepted ingress seed; exercise the real lane choice, without sending or launching."""
    worker, restart = runtime.workers, runtime.restart
    monkeypatch.setattr(worker, "_repo_writer_return_id", RETURN if case == "assisted" else "")
    monkeypatch.setattr(worker, "_repo_writer_gate_reason", "managed_update:manual_rollback" if case == "manual-restore" else "")
    monkeypatch.setattr(worker, "repo_writer_admission_closed", lambda: worker.repo_writer_admission_fact()[0])
    assisted = case in {"assisted", "recovered-assist", "wrong-resolver"}
    monkeypatch.setattr(restart, "_AGENT_RESTART", {"status": "ready", "request_id": "new-return",
        "task_id": "other" if case == "wrong-resolver" else "resolver"} if assisted else {})
    reads, saved, words, notices = [], [], [], []

    def marker():
        reads.append("marker")
        return ("future" if case == "future" else "valid"), {
            "phase": "pending_boot_smoke", "attempt_id": "apply", "merge_commit": COMMIT,
            "task_id": "resolver" if assisted else "", "pre_restart_smoke": "passed"}

    monkeypatch.setattr(update_merge, "read_update_tx_strict", marker)
    monkeypatch.setattr(server_process, "server_source_baseline", lambda: "other" if assisted or case == "foreign-tree" else COMMIT)
    monkeypatch.setattr(worker_chat_lane, "_seed_task", lambda *a: {"id": "owner-quiz", "chat_id": 1, "metadata": {}})
    monkeypatch.setattr(worker_chat_lane, "_deferred_quiz_source", lambda meta: True)
    monkeypatch.setattr(worker_chat_lane, "_stamp_admitted_choice", lambda *a: None)
    monkeypatch.setattr(worker_chat_lane, "open_owner_intake", lambda *a: "")
    monkeypatch.setattr(worker, "send_with_budget", lambda *a, **k: notices.append(k.get("system_type")))
    monkeypatch.setattr(quiz, "defer_quiz_turn", lambda root, row, return_id: saved.append((row["id"], return_id)))
    monkeypatch.setattr(worker_chat_lane, "_defer_chat_for_restart", lambda row, *a: words.append((row["id"], a[-1])))
    assert worker_chat_lane.admit_owner_turn(1, "A choice") is None
    expected = {"assisted": RETURN, "recovered-assist": "new-return", "landed": None}
    if case in expected:
        assert saved == [("owner-quiz", expected[case])] and not words and not notices
    else:  # nothing proves this window is that Apply's: the answer waits as ordinary words, under no return of it
        assert not saved and words == [("owner-quiz", "")] and not notices
    assert reads == ([] if case in {"assisted", "manual-restore"} else ["marker"])


def test_deferred_quiz_contract_reads_prepared_turn(tmp_path, monkeypatch):
    from ouroboros import artifacts, owner_quiz, route_choice, settings_integrity
    from ouroboros.contracts.task_contract import attach_task_contract

    attachment = {"status": "staged", "relpath": "attachments/answer.txt", "label": "answer.txt"}
    row = {"id": "quiz-seed", "text": "Option 1", "chat_id": 1, "metadata": {
        "late_answer": {"quiz_id": "question"}, quiz.WINDOW: 9, "chat_attachment_uploads": ["upload"]}}
    attach_task_contract(row)
    assert row["task_contract"]["objective"] == "Option 1"
    monkeypatch.setattr(owner_quiz, "late_answer_model_text", lambda *_: "Original question\nOption 1")
    monkeypatch.setattr(route_choice, "capture_lead", lambda *a: None)
    monkeypatch.setattr(settings_integrity, "record_subagents_admission", lambda *a: None)
    monkeypatch.setattr(artifacts, "stage_task_attachments", lambda *a: [attachment])
    monkeypatch.setattr(artifacts, "attachment_manifest_projection", lambda *a: {"attachment_manifest": [attachment]})
    worker_chat_lane.prepare_conversation_task(SimpleNamespace(), row, tmp_path)
    assert row["task_contract"]["objective"].startswith("Original question\nOption 1")
    assert row["task_contract"]["attachment_manifest"][0]["relpath"] == "attachments/answer.txt"
    assert row["metadata"]["task_contract"] == row["task_contract"]
