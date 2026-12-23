"""Admission witnesses for a recorded late answer refused its first carrier by Apply."""

from copy import deepcopy
from threading import Event
from types import SimpleNamespace

import pytest

from ouroboros import project_admission, server_process
from ouroboros.projects_registry import create_project, project_binding_for_task, update_project
from ouroboros.workspace_admission import room_chat_lens_dir, room_lens_applies
from supervisor import task_admission, update_merge, update_quiz_turn as quiz, worker_chat_lane as lane
from tests._restart_saved_work_helpers import runtime as runtime


@pytest.mark.parametrize("case", ["smoking", "waiting-for-cut", "stale-proof", "dead-generation", "unproved",
                                   "future-marker", "foreign-request", "wrong-gate", "closed-cut"])
def test_recovered_apply_without_a_ready_restart_uses_only_this_generations_proof(runtime, monkeypatch, case):
    worker = runtime.workers
    monkeypatch.setattr(worker, "_repo_writer_return_id", "")
    monkeypatch.setattr(worker, "_repo_writer_gate_reason", "managed_update:manual_rollback" if case == "wrong-gate" else "")
    monkeypatch.setattr(server_process, "server_source_baseline", lambda: "a" * 40)
    tx = {"attempt_id": "apply", "task_id": "resolver", "phase": "pending_boot_smoke",
          "merge_commit": "b" * 40, "pre_restart_smoke": "passed" if case == "waiting-for-cut" else "pending"}
    stop = Event()
    monkeypatch.setattr(update_merge, "_server_assisted_authority", None)
    update_merge.set_assisted_admission_generation(serving=True, body_stop=stop)
    if case != "unproved":
        update_merge._authorize_assisted_admission({**tx, "attempt_id": "old-apply"} if case == "stale-proof" else tx)
    if case == "dead-generation":
        stop.set()
    if case in {"waiting-for-cut", "foreign-request"}:
        monkeypatch.setattr(runtime.restart, "_AGENT_RESTART", {"status": "accepted", "request_id": "to-be-ready",
                            "task_id": "other" if case == "foreign-request" else tx["task_id"]})
    if case == "closed-cut":
        monkeypatch.setitem(runtime.queue.RETURNS_NAMED, "door", "owner_restart")

    observed = []

    def marker():
        observed.append("tx")
        return ("future" if case == "future-marker" else "valid"), tx

    def defer(root, task, return_id):
        assert not runtime.queue._queue_lock._is_owned()
        assert root == runtime.root and return_id is None
        observed.append("defer")

    def not_started(root, task):
        assert not runtime.queue._queue_lock._is_owned()
        observed.append("not-started")

    monkeypatch.setattr(update_merge, "read_update_tx_strict", marker)
    monkeypatch.setattr(lane, "_deferred_quiz_source", lambda metadata: True)
    monkeypatch.setattr(lane, "_stamp_admitted_choice", lambda *a: None)
    monkeypatch.setattr(lane, "open_owner_intake", lambda *a: "")
    monkeypatch.setattr(worker, "send_with_budget", lambda *a, **k: observed.append(k["system_type"]))
    monkeypatch.setattr(quiz, "defer_quiz_turn", defer)
    monkeypatch.setattr(quiz, "_notice", not_started)
    monkeypatch.setattr(lane, "_defer_chat_for_restart", lambda task, *a: observed.append(("ordinary words", a[-1])))

    assert lane.admit_owner_turn(1, "This is the recorded answer") is None
    if case in {"smoking", "waiting-for-cut"}:
        assert observed == ["tx", "defer"]
    elif case == "closed-cut":
        assert observed == ["not-started"]
    else:  # not this generation's proof: the answer waits as ordinary words, under no return of that Apply
        assert observed == [*([] if case == "wrong-gate" else ["tx"]), ("ordinary words", "")]


@pytest.fixture
def recorded_project_answer(runtime, monkeypatch, tmp_path_factory):
    root = runtime.root
    # runtime.root is the data drive. Use separate pytest-owned workspace folders.
    old = tmp_path_factory.mktemp("original").resolve()
    pid = "deferred-quiz-project"
    other = tmp_path_factory.mktemp("later-folder").resolve()
    monkeypatch.setattr(quiz, "_opening", lambda *_: SimpleNamespace(seq=37, row={"client_message_id": "answer"}))
    monkeypatch.setattr(quiz, "_owner_phone_rooms", lambda *_: {})
    monkeypatch.setattr(runtime.workers, "send_with_budget", lambda *a, **k: None)
    return root, pid, old, other


@pytest.mark.parametrize("folder", ["empty", "room-folder", "explicit-folderless", "protected-room-folder"])
def test_deferred_project_row_keeps_its_original_basis_through_hold_and_first_preparation(
        runtime, monkeypatch, recorded_project_answer, folder):
    root, pid, old, other = recorded_project_answer
    if folder == "protected-room-folder":
        # An older registry row may still name a folder inside the data drive.
        old = root / "legacy-folder"
        old.mkdir()
    selected = "" if folder == "empty" else str(old)
    project = create_project(root, pid, working_dir=selected)
    metadata = {"project_id": pid}
    if folder == "explicit-folderless":
        metadata["resource_intent"] = {"kind": "explicit_none"}
    task = lane._seed_task(project["chat_id"], "Record this choice", None, None, metadata)
    quiz.defer_quiz_turn(root, task, None)
    [row] = runtime.queue.PENDING
    admitted = deepcopy(row["_project_admission"])
    assert admitted["frozen"] is True and not admitted.get("legacy_basis")
    assert project_admission.admitted_folder(admitted, pid) == selected
    assert not project_binding_for_task(root, row["id"], strict=True)  # attachments still await first preparation

    update_project(root, pid, working_dir=str(other))
    row["_project_admission_restore_hold"] = {"reason": "project_routing_fence_lookup_failed"}
    with monkeypatch.context() as unavailable:
        def unreadable(*args, **kwargs):
            raise OSError("registry temporarily unavailable")

        unavailable.setattr(project_admission, "_strict_admission_snapshot", unreadable)
        task_admission.revalidate_project_holds()
        assert row["_project_admission_restore_hold"]["reason"] == "project_routing_fence_lookup_failed"
    task_admission.revalidate_project_holds()
    assert "_project_admission_restore_hold" not in row and row["_project_admission"] == admitted

    lane.prepare_conversation_task(SimpleNamespace(), row, root)
    assert row["_project_admission"] == admitted
    assert project_binding_for_task(root, row["id"], strict=True)["project_id"] == pid
    assert room_chat_lens_dir(root, pid) == (str(other), "")
    directory, note = room_chat_lens_dir(root, pid, basis=row["_project_admission"])
    if folder == "protected-room-folder":
        assert directory == "" and "overlaps the Ouroboros data drive" in note
    else:
        assert (directory, note) == (selected, "")
    assert room_lens_applies(row) is (folder != "explicit-folderless")


@pytest.mark.parametrize("case", ["different-room", "rebind-before-append", "missing-room"])
def test_project_capture_cannot_supply_another_rooms_or_a_rebound_folders_authority(
        runtime, monkeypatch, recorded_project_answer, case):
    root, pid, old, other = recorded_project_answer
    registered = create_project(root, pid, working_dir=str(old))
    chat_id = registered["chat_id"]
    if case == "different-room":
        chat_id = create_project(root, "neighbor")["chat_id"]
    if case == "missing-room":
        pid = "not-registered"
    enqueue = runtime.queue.enqueue_with_admission_receipt
    observed = []

    def raced_enqueue(task, **kwargs):
        assert not runtime.queue._queue_lock._is_owned()
        if case == "rebind-before-append":
            update_project(root, pid, working_dir=str(other))
        result = enqueue(task, **kwargs)
        observed.append(result.get("_admission_blocked"))
        return result

    monkeypatch.setattr(runtime.queue, "enqueue_with_admission_receipt", raced_enqueue)
    task = lane._seed_task(chat_id, "Record this choice", None, None, {"project_id": pid})
    quiz.defer_quiz_turn(root, task, None)
    assert runtime.queue.PENDING == []
    assert observed == (["project_routing_fence_changed"] if case == "rebind-before-append" else [])
    assert not project_binding_for_task(root, task["id"], strict=True)


@pytest.mark.parametrize("verified", [True, False], ids=["verified-opening", "mismatched-opening"])
def test_project_refusal_quotes_only_the_verified_answer(tmp_path, monkeypatch, verified):
    from ouroboros.chat_chain import format_address
    from ouroboros.owner_quiz import reconcile_terminal, record_answered, record_asked, record_publication
    from ouroboros.owner_relay import owner_row_source
    from supervisor import message_bus, queue
    from tests._dialogue import chat_rows, confirm_first_use

    confirm_first_use(tmp_path)
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"owner_id": 1, "session_id": "project-refusal"})
    bridge = message_bus.LocalChatBridge()
    monkeypatch.setattr(message_bus, "get_bridge", lambda: bridge)
    monkeypatch.setattr(bridge, "send_message", lambda *a, **k: (True, ""))
    monkeypatch.setattr(queue, "enqueue_with_admission_receipt", lambda *a, **k: pytest.fail("nothing may be queued"))
    monkeypatch.setattr("ouroboros.server_control.panic_termination_requested", lambda: False)
    room = create_project(tmp_path, "reports")["chat_id"]
    record_asked(tmp_path, "asker", quiz_id="choice", question="Draft a report?", options=["Yes"], chat_id=room)
    record_publication(tmp_path, "asker", "choice", room)
    reconcile_terminal(tmp_path, "asker")
    accepted = record_answered(tmp_path, "asker", quiz_id="choice", option_index=0, request_id="press", allow_expired=True)
    assert accepted["ok"]
    late = {"task_id": "asker", "quiz_id": "choice", "answer_snapshot": {"task_id": "asker", "quiz": accepted["block"]}}
    row, _ = message_bus.accept_local_message(bridge, tmp_path, "1. Yes", chat_id=room, user_id=1, source="web",
        client_message_id="quiz_late_answer:asker:choice", task_metadata={"late_answer": late})
    origin, _ = owner_row_source(row)
    task = {"id": "waiting", "chat_id": room, "project_id": "missing", "metadata": {"late_answer": late},
            "origin_message_ref": origin if verified else {**origin, "row_sha256": "0" * 64}}

    quiz.defer_quiz_turn(tmp_path, task, None)

    [notice] = [row for row in chat_rows(tmp_path) if row.get("type") == "task_not_started"]
    assert notice["chat_id"] == room and notice["direction"] == "system"
    expected = "Your answer was saved, but the task was not queued. You can write your current instructions in the chat."
    assert notice["text"] == expected
    assert notice["notice"] == {"code": "task_not_started", "template": expected, "values": {}}
    assert quiz.WINDOW not in task["metadata"]
    assert {"about_work_task_id", "task_terminal_status"}.isdisjoint(notice)
    if verified:
        assert notice["reply_to"]["address"] == format_address(origin)
    else:
        assert "reply_to" not in notice


@pytest.mark.parametrize("return_id,named,uncertain,expected", [
    (None, False, False, "Your task is saved and can start once this update finishes."),
    ("apply", True, False, "Your task is queued for after the update."),
    ("apply", False, False, "Your task is saved. After the update, check whether it needs Resume."),
    ("apply", None, False, "Your task is saved. After the update, check whether it needs Resume. "
                           "Do not resume it on an older version."),
    ("apply", False, True, "Your answer was saved. It’s unclear whether the task was queued. "
                           "Check its status after the update."),
])
def test_queue_notice_keeps_the_ack_and_carries_the_exact_english_template(
        tmp_path, monkeypatch, return_id, named, uncertain, expected):
    from ouroboros import host_notice
    from supervisor import queue, workers

    sends = []
    origin = {"chat_id": 1, "client_message_id": "answer", "ts": "2026-01-01T00:00:00Z", "text_sha256": "0" * 64}
    task = {"id": "waiting", "chat_id": 1, "metadata": {"client_message_id": "answer"}, "origin_message_ref": origin}
    monkeypatch.setattr(quiz, "_opening", lambda *_: SimpleNamespace(seq=37, row={"client_message_id": "answer"}))
    monkeypatch.setattr(quiz, "_owner_phone_rooms", lambda *_: {})
    monkeypatch.setattr(quiz, "_name_late_row", lambda *_: named)
    monkeypatch.setattr("ouroboros.server_control.panic_termination_requested", lambda: False)
    monkeypatch.setattr(queue, "enqueue_with_admission_receipt",
                        lambda seed, **kw: {"id": seed["id"], "_admission_uncertain": uncertain})
    monkeypatch.setattr(workers, "send_with_budget", lambda *args, **kw: sends.append((args, kw)))

    quiz.defer_quiz_turn(tmp_path, task, return_id)

    [(args, send)] = sends
    assert args == (1, expected)
    kind = "task_start_unconfirmed" if uncertain else "restart_notice"
    stamp = {"code": kind, "template": expected, "values": {}}
    saved_fields = {} if uncertain else {"about_work_task_id": "waiting", "row_client_message_id": "update-quiz-queued:waiting"}
    assert send == {"task_id": "waiting", "role": "system", "system_type": kind, "require_write": not uncertain,
                    "local_only": False, "progress_meta": {"client_message_id": "answer", "origin_message_ref": origin,
                                                            "notice": stamp, **saved_fields}}
    if uncertain:
        # This receipt is standalone; two separate occurrences must not collapse in room or wake views.
        row = {"text": expected, "type": kind, "task_id": "waiting", "notice": stamp}
        assert host_notice.standalone_host_row(row, {"kind": "host"})
        assert not host_notice.is_coalescible_machine_notice(row, {"kind": "host"})
