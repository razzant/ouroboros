"""Already accepted corrections reach their real readers during a name-tier progress commit."""

import json
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from hashlib import sha256
from queue import Queue
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient

from ouroboros import dialogue_retry, dialogue_store, store
from ouroboros.chat_chain import format_address, row_address
from ouroboros.conversation_lease import open_author_intake
from ouroboros.gateway.host_service import create_host_service_app
from ouroboros.owner_mailbox import KIND_OWNER_TEXT, _mailbox_path
from ouroboros.owner_relay import owner_row_source
from ouroboros.project_registry_recovery import initialize_new_root
from ouroboros.task_results import write_task_result
from supervisor import message_bus, queue
from tests._host_service_shared import _seed_token
from tests.test_project_routing_v664 import _ctx


@pytest.fixture
def readers(tmp_path, monkeypatch):
    initialize_new_root(tmp_path)
    # Current-store bootstrap refreshes the shared filesystem probe cache.
    # Set the dialogue's mount tier at selection time, leaving its lock real.
    probed_tier = dialogue_store.probed_tier
    monkeypatch.setattr(dialogue_store, "probed_tier",
                        lambda root: store.TIER_NAME if root == tmp_path else probed_tier(root))
    dialogue_store.create(tmp_path)
    assert dialogue_store.header_tier(tmp_path) == store.TIER_NAME
    bridge = message_bus.LocalChatBridge()
    running = {}
    for chat_id, task_id in ((1, "web-reader"), (42, "telegram-reader")):
        task = {"id": task_id, "chat_id": chat_id, "root_task_id": task_id, "delegation_role": "root",
                "_is_direct_chat": True, "_execution_owner": {"kind": "direct", "lane": "conversation"},
                "metadata": {"origin_suppressed": True}, "drive_root": str(tmp_path)}
        running[task_id] = {"task": task, "lane": "conversation", "attempt": 1}
        write_task_result(tmp_path, task_id, "running", chat_id=chat_id, root_task_id=task_id, delegation_role="root")
        assert open_author_intake(tmp_path, task_id, f"owner:{chat_id}", attempt=1)
    ctx = _ctx(tmp_path, running=running, direct=lambda *_a, **_k: pytest.fail("a second turn opened"))
    state = {"owner_id": 1, "owner_chat_id": 1, "owner_external_id": 42, "owner_external_chat_id": 42}
    ctx.load_state = lambda: dict(state)
    ctx.update_state = lambda apply: apply(state) or dict(state)
    for name, value in {"DATA_DIR": tmp_path, "_BRIDGE": bridge, "load_state": ctx.load_state}.items():
        monkeypatch.setattr(message_bus, name, value)
    for name, value in {"DRIVE_ROOT": tmp_path, "RUNNING": ctx.RUNNING, "ACCEPTANCE_FENCES": {},
                        "BUDGET_ROOT_FENCES": {}}.items():
        monkeypatch.setattr(queue, name, value)
    return bridge, ctx


def _mail(root, task_id):
    path = _mailbox_path(root, task_id)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


@contextmanager
def _hold_progress_commit(ctx, monkeypatch, *, retry=False):
    """The real name-tier lock remains held through the consumer assertions, not just an occupied slot flag."""
    root = ctx.DRIVE_ROOT
    commit_started, release = threading.Event(), threading.Event()
    insert, commit = dialogue_store.insert_row, store.commit
    progress_conn = None
    row = {"chat_id": 1, "direction": "out", "task_id": "web-reader",
           "text": "A progress step", "ts": "2026-01-01T00:00:00+00:00"}

    def observe_insert(conn, stream, seq, record, *args, **kwargs):
        nonlocal progress_conn
        insert(conn, stream, seq, record, *args, **kwargs)
        if stream == "progress" and record == row:
            progress_conn = conn

    def hold_commit(conn):
        nonlocal progress_conn
        if conn is progress_conn:
            # The cold cutover check also commits; only hold the transaction that inserted our step.
            progress_conn = None
            assert conn.in_transaction
            commit_started.set()
            assert release.wait(5), "the reader did not get its corrections before the actual COMMIT"
        return commit(conn)

    def append_step():
        return dialogue_retry.drain(wait_sec=0) if retry else dialogue_store.append_progress(root, row)

    with monkeypatch.context() as held, ThreadPoolExecutor(max_workers=1) as pool:
        held.setattr(dialogue_store, "insert_row", observe_insert)
        held.setattr(store, "commit", hold_commit)
        held.setattr(ctx, "progress_writer", SimpleNamespace(pending=not retry), raising=False)
        if retry:
            # The Telegram fixture already recorded the helper card that the owner replied to.
            before = dialogue_store.stream_end(root, "progress")
            for name, value in {"_rows": OrderedDict(), "_bytes": 0, "_in_flight": None, "_wake": None,
                                "_counts": dict.fromkeys(dialogue_retry._counts, 0), "_retry_after": 0.0}.items():
                held.setattr(dialogue_retry, name, value)
            assert dialogue_retry.retain_progress(root, row) > 0
        step = pool.submit(append_step)

        def assert_still_held():
            assert not step.done(), "the writer already left the gate; the reader was not tested under contention"
            if retry:
                assert not ctx.progress_writer.pending and dialogue_retry.pending_across(
                    frozenset({dialogue_retry.dialogue_root(root).key}), frozenset({"web-reader"}), in_flight_only=True)
            with pytest.raises(store.StoreBusy) as blocked, dialogue_store.transaction(
                    root, write=False, wait_sec=0, existing_only=True):
                pytest.fail("the genuine dialogue name lock should exclude this reader")
            assert (blocked.value.store_phase, blocked.value.lock_name, blocked.value.reason) == (
                "acquire", dialogue_store.LOCK_NAME, "contention")

        try:
            if not commit_started.wait(5):
                if step.done():
                    step.result()  # surface an early writer failure instead of a bare event timeout
                pytest.fail("the writer never reached COMMIT for the progress row")
            assert_still_held()
            yield assert_still_held
            assert_still_held()
        finally:
            release.set()
        result = step.result(timeout=5)
        if retry:
            assert result == 1
            written, = dialogue_store.iter_rows(root, "progress", lower=before)
            assert written.seq == before and written.row["text"] == row["text"]
        else:
            assert result.row["text"] == row["text"]


@contextmanager
def _dialogue_lock_waits(monkeypatch):
    """The timeout of every dialogue name-lock acquisition this thread makes, at the contended lock itself: a wait of
    any length behind the held commit shows here, where a wall-clock bound only sees one longer than itself."""
    waits, name_lock, reader = [], store.name_lock, threading.get_ident()

    def observed(root, filename, *, timeout_sec, **kwargs):
        if filename == dialogue_store.LOCK_NAME and threading.get_ident() == reader:
            waits.append(timeout_sec)
        return name_lock(root, filename, timeout_sec=timeout_sec, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(store, "name_lock", observed)
        yield waits


def _worker_input(root, task_id, chat_id):
    """Read the same drain that feeds the next round, with an already running reader's initialized held maps."""
    from ouroboros.loop_round_limits import _drain_incoming_messages

    worker = SimpleNamespace(drive_root=root, current_chat_id=chat_id, task_id=task_id, task_metadata={},
                             _owner_directives=[], _held_owner_messages={}, _open_relays={})
    messages = []
    controls = _drain_incoming_messages(messages, Queue(), root, task_id, None, set(), owner_ctx=worker)
    return worker, messages, controls


@pytest.mark.parametrize("held", (True, False), ids=("name_lock_held", "history_readable"))
def test_accepted_telegram_and_web_corrections_reach_mailboxes_before_progress_commit(readers, monkeypatch, held):
    import server
    from ouroboros import chat_annotations

    bridge, ctx = readers
    root = ctx.DRIVE_ROOT
    write_task_result(root, "web-helper", "running", chat_id=1, root_task_id="web-reader",
                      parent_task_id="web-reader", delegation_role="subagent")
    frames = []
    bridge._broadcast_fn = frames.append
    from supervisor.message_ingress import AcceptedIngressRow

    enqueue = bridge.enqueue_local_message
    handed = []

    def check_handoff(text, **message):
        row, ref = message["accepted_source_row"], message["accepted_source_ref"]
        chat_id, client_id = message["chat_id"], message["client_message_id"]
        assert isinstance(row, AcceptedIngressRow) and row.root == root.resolve()
        assert owner_row_source(row)[0] == ref
        assert dialogue_store.dispatch_facts(root, chat_id, client_id)["state"] == "dispatched"
        handed.append((chat_id, client_id))
        return enqueue(text, **message)

    monkeypatch.setattr(bridge, "enqueue_local_message", check_handoff)
    telegram_id = "tg:123:42:50"
    transport = {"kind": "telegram", "conversation_id": "42", "bot_id": "123", "owner_message_id": 50}
    telegram_origin = message_bus.log_chat("in", 42, 42, "Original request", source="skill:telegram")
    telegram_reply = format_address(row_address(telegram_origin))
    _seed_token(root, skill="telegram", permissions=["inject_chat"], bundled=True)
    attachment = root / "state" / "skills" / "telegram" / "shot.txt"
    attachment.write_bytes(b"Keep this cut.\n")
    request = {"chat_id": 42, "user_id": 42, "client_message_id": telegram_id, "text": "Keep the new shot", "transport": transport,
               "reply_to": telegram_reply, "attachments": [{"path": str(attachment)}],
               "accepted_source_row": {"text": "not the request"}, "accepted_source_ref": {"chat_id": 1}}
    client = TestClient(create_host_service_app(root, bridge_getter=lambda: bridge))
    headers = {"X-Skill-Token": "token"}
    response = client.post("/chat/inject", json=request, headers=headers)
    assert response.status_code == 202, response.text
    assert client.post("/chat/inject", json=request, headers=headers).json()["rejoined"] is True

    web_origin = message_bus.log_chat("out", 1, 0, "Try the wide shot first.", source="web")
    web_reply = format_address(row_address(web_origin))
    web_meta = {"reply_to": web_reply, "reply_excerpt": {"text": "wide shot", "start_utf16": 8}}
    bridge.handle_web_message("Keep this framing", client_message_id="web-first", task_metadata=web_meta)
    bridge.handle_web_message("Leave the ending alone", client_message_id="web-second")
    bridge.handle_web_message("Keep this framing", client_message_id="web-first", task_metadata=web_meta)
    assert dialogue_store.header_tier(root) == store.TIER_NAME
    deliveries = ((42, telegram_id), (1, "web-first"), (1, "web-second"))
    assert tuple(handed) == deliveries
    sources = {key: owner_row_source(dialogue_store.accepted_row(root, *key).row)[0] for key in deliveries}
    # The first receipt moves its journal over the compaction threshold. Its append must win even while
    # the compacting reader cannot establish coverage. The following corrections must not wait for it.
    monkeypatch.setattr(chat_annotations, "_COMPACT_AT_BYTES", 1)
    checkpoint = root / "logs" / chat_annotations._COMPACTION_NAME

    with (_hold_progress_commit(ctx, monkeypatch) if held else nullcontext()) as assert_still_held:
        server._process_bridge_updates(bridge, 0, ctx, timeout=0)
        if assert_still_held:
            assert_still_held()
        assert not bridge.has_pending_inbox()
        telegram, = _mail(root, "telegram-reader")
        assert telegram["msg_id"] == f"{telegram_id}:telegram-reader"
        assert telegram["text"].startswith("Keep the new shot")
        assert telegram["reply_reference"]["address"] == telegram_reply
        assert telegram["attachment_manifest"][0]["sha256"] == sha256(attachment.read_bytes()).hexdigest()
        first, second = [row for row in _mail(root, "web-reader") if row["kind"] == KIND_OWNER_TEXT]
        assert (first["client_message_id"], second["client_message_id"]) == ("web-first", "web-second")
        assert first["reply_reference"]["text"] == web_origin["text"]
        first_copy, second_copy = _mail(root, "web-helper")
        assert first_copy["owner_rows"][0]["_owner_reply_target"]["text"] == web_origin["text"]
        assert second_copy["owner_rows"][0]["text"] == "Leave the ending alone"

        worker, messages, _ = _worker_input(root, "web-reader", 1)
        assert worker.last_owner_delivery["source_row_address"] == format_address(sources[1, "web-second"])
        assert set(worker._held_owner_messages) == {format_address(sources[key]) for key in deliveries[1:]}
        correction, following = worker._owner_directives
        assert correction["row_sha256"] == sources[1, "web-first"]["row_sha256"]
        assert following["row_sha256"] == sources[1, "web-second"]["row_sha256"]
        assert correction["reply_to"]["address"] == web_reply
        assert correction["reply_to"]["text"] == web_origin["text"]
        wire = "\n".join(str(row["content"]) for row in messages)
        assert all(term in wire for term in (web_reply, web_origin["text"], 'citation only] "wide shot"',
                                             "Keep this framing", "Leave the ending alone"))
        if assert_still_held:
            assert_still_held()  # Web's consumer did not let the next reader run after the write timed out.
            assert "these facts could not be read (StoreBusy)" in wire
            assert not checkpoint.exists()
        telegram_worker, telegram_messages, _ = _worker_input(root, "telegram-reader", 42)
        assert telegram_worker.last_owner_delivery["source_row_address"] == format_address(sources[42, telegram_id])
        telegram_wire = "\n".join(str(row["content"]) for row in telegram_messages)
        assert "Keep the new shot" in telegram_wire and "shot.txt" in telegram_wire
        directive, = telegram_worker._owner_directives
        assert directive["reply_to"]["address"] == telegram_reply
        unavailable = f"Reply source unavailable at {telegram_reply}"
        if held:  # an ordinary whole Reply did not capture its source on submission
            assert unavailable in telegram_wire and telegram_origin["text"] not in telegram_wire
        else:
            assert f" at {telegram_reply}]\n{telegram_origin['text']}" in telegram_wire
            assert unavailable not in telegram_wire

    for chat_id, client_id in deliveries:
        saved = dialogue_store.accepted_row(root, chat_id, client_id).row
        ack, = [frame for frame in frames if frame.get("client_message_id") == client_id
                and frame.get("annotation_type") == "routing_ack"]
        assert ack["status"] == "delivered" and ack["source_row_address"] == format_address(row_address(saved))
        assert dialogue_store.dispatch_facts(root, chat_id, client_id)["state"] == "completed"
    assert chat_annotations.append_chat_annotation(root, "next-annotation", action="test", status="test")
    assert checkpoint.exists(), "later append can compact once the progress write has released its lock"
    durable = chat_annotations.addressed_chat_annotations(root)
    assert all(durable[chat, mid, format_address(sources[chat, mid])]["status"] == "delivered"
               for chat, mid in deliveries)


def test_the_starter_places_open_session_frames_at_round_top_without_waiting_for_the_progress_commit(
        readers, monkeypatch):
    """AK1: the round-top placement into a session this run holds open rereads the optional Reply source of a
    whole-message Reply under a zero acquisition wait. A stalled progress commit must not hold the starter's
    round top out for the busy timeout: there the source reads as unavailable (the frame's ``unread`` marker and
    the existing completing protocol deliver it once a later read stands), while the frame writes live in the
    uncontended store. The review's named chain is the projection (``projected_reply`` → ``session_target`` →
    ``chat_references.reply_target`` → ``chat_chain.resolve_row``), pinned here at both levels: the drain with
    ``place_live_runs`` and a real open run, and the projection itself."""
    from ouroboros.delegate_custody import custody_root
    from ouroboros.delegate_message_store import projected_reply
    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.owner_relay import SOURCE_AVAILABLE, owner_quote

    bridge, ctx = readers
    root = ctx.DRIVE_ROOT
    telegram_id = "tg:123:42:51"
    transport = {"kind": "telegram", "conversation_id": "42", "bot_id": "123", "owner_message_id": 51}
    telegram_origin = message_bus.log_chat("in", 42, 42, "Original request", source="skill:telegram")
    telegram_reply = format_address(row_address(telegram_origin))
    _seed_token(root, skill="telegram", permissions=["inject_chat"], bundled=True)
    request = {"chat_id": 42, "user_id": 42, "client_message_id": telegram_id, "text": "Keep the new shot",
               "transport": transport, "reply_to": telegram_reply}  # a whole-message Reply, no captured author
    client = TestClient(create_host_service_app(root, bridge_getter=lambda: bridge))
    assert client.post("/chat/inject", json=request, headers={"X-Skill-Token": "token"}).status_code == 202
    import server

    server._process_bridge_updates(bridge, 0, ctx, timeout=0)
    worker = SimpleNamespace(drive_root=root, current_chat_id=42, task_id="telegram-reader", task_metadata={},
                             _owner_directives=[], _held_owner_messages={}, _open_relays={})
    with store.open_store(custody_root(worker), write=True) as txn:  # a session this run holds open
        txn.put_custody("run-open", {"run_id": "run-open", "task_id": "telegram-reader",
                                     "root_task_id": "telegram-reader"}, state="held")

    with _hold_progress_commit(ctx, monkeypatch) as assert_still_held, _dialogue_lock_waits(monkeypatch) as waits:
        messages = []
        _drain_incoming_messages(messages, Queue(), root, "telegram-reader", None, set(),
                                 owner_ctx=worker, place_live_runs=True)
        assert waits and set(waits) == {0}, f"the round-top placement waited behind the progress commit: {waits}"
        assert_still_held()  # the placement read no state the writer had not yet released
        assert "Keep the new shot" in "".join(str(row.get("content") or "") for row in messages)
        address, held_row = next(iter(worker._held_owner_messages.items()))
        shown = projected_reply(owner_quote(root, held_row, address=address), root).get("projected_reply") or {}
        assert shown[SOURCE_AVAILABLE] is False  # the busy dialogue reads as unavailable, never as a wait
    shown = projected_reply(owner_quote(root, worker._held_owner_messages[address], address=address),
                            root).get("projected_reply") or {}
    assert shown[SOURCE_AVAILABLE] is True and shown.get("text") == "Original request"  # a free lock reads as before


@pytest.mark.parametrize("case", ["wrong_sender", "unproved_row"])
def test_wrong_acceptance_does_not_enter_mail_and_an_exact_source_still_resolves(readers, case):
    import server

    bridge, ctx = readers
    root = ctx.DRIVE_ROOT
    bridge.handle_web_message("Keep the wide shot", client_message_id="correction")
    update, = bridge.get_updates(0, timeout=0)
    message = update["message"]
    exact = message["accepted_source_ref"]
    if case == "wrong_sender":
        message["from"] = {"id": 999}
    else:
        row = {**message["accepted_source_row"], "sender_label": "not on the saved row"}
        row.pop(dialogue_store.ROW_SHA_KEY, None)
        message.update(accepted_source_row=row, accepted_source_ref=owner_row_source(row)[0])
    bridge.requeue_updates([update])
    with pytest.raises(ValueError, match="accepted source does not match"):
        server._process_bridge_updates(bridge, 0, ctx, timeout=0)
    assert _mail(root, "web-reader") == []
    bridge.enqueue_local_message("Keep the wide shot", client_message_id="correction", accepted_source_ref=exact)
    server._process_bridge_updates(bridge, 0, ctx, timeout=0)
    letter, = _mail(root, "web-reader")
    assert letter["text"] == "Keep the wide shot" and letter["origin_message_ref"] == exact
    assert "origin_message_row" not in letter  # legacy/ref-only mail still resolves from the canonical store
    worker, _, _ = _worker_input(root, "web-reader", 1)
    assert worker.last_owner_delivery["source_row_address"] == format_address(exact)


@pytest.mark.parametrize("case", ["connector", "file_only", "late_answer", "late_file_only", "agent_note"])
def test_named_nonordinary_ingress_reaches_its_live_reader_during_progress(readers, monkeypatch, case):
    import server
    from ouroboros.gateway import agent_note, task_decision

    bridge, ctx = readers
    root = ctx.DRIVE_ROOT
    frames = []
    bridge._broadcast_fn = frames.append
    if case in {"connector", "file_only"}:
        chat_id, task_id, message_id = 42, "telegram-reader", "other-connector:1"
        text = "Keep shot B from the connector." if case == "connector" else ""
        _seed_token(root, skill="example_inbox", permissions=["inject_chat"])
        body = {"chat_id": chat_id, "user_id": 19, "client_message_id": message_id, "text": text}
        if case == "file_only":
            path = root / "state" / "skills" / "example_inbox" / "s2.txt"
            path.write_text("The shot list.", encoding="utf-8")
            body["attachments"] = [{"path": str(path)}]
        response = TestClient(create_host_service_app(root, bridge_getter=lambda: bridge)).post(
            "/chat/inject", headers={"X-Skill-Token": "token"}, json=body)
        assert response.status_code == 202, response.text
    elif case in {"late_answer", "late_file_only"}:
        chat_id, task_id, message_id = 42, "telegram-reader", "quiz_late_answer:former-author:which-shot"
        text, files = "Use the second shot, please.", []
        if case == "late_file_only":
            from ouroboros.chat_uploads import store_upload

            text = ""
            _, ref = store_upload(b"Keep the second shot.\n", "shot-list.txt", data_dir=root)
            files = [ref]
        prior = ctx.RUNNING[task_id]["task"]["metadata"]
        prior["late_answer"] = {"task_id": "former-author", "quiz_id": "first-card"}
        accepted = task_decision._forward_late_quiz_answer(
            root, "former-author", "which-shot", {"quiz_id": "which-shot", "state": "answered",
                "publication_chat_id": chat_id, "publication_evidence": "pre_exposure",
                "question": "Which shot belongs in the cut?", "options": ["First", "Second"],
                "comment": text, "attachments": files, "answered_after_terminal": True}, source="skill:telegram")
        assert accepted == (True, "")
    else:
        chat_id, task_id, message_id = 1, "web-reader", "agent-note:example-build"
        text = "  The other cut is ready.\n"
        body = {"text": text, "idempotency_key": "example-build", "author": {"kind": "agent", "label": "Build agent"}}
        words, author = agent_note.note_request(body)
        assert agent_note._receipt(bridge, root, words, author, body)["delivery"] == "queued"

    stored = dialogue_store.accepted_row(root, chat_id, message_id).row
    address = format_address(row_address(stored))
    with _hold_progress_commit(ctx, monkeypatch) as assert_still_held:
        server._process_bridge_updates(bridge, 0, ctx, timeout=0)
        assert not bridge.has_pending_inbox()
        worker, messages, controls = _worker_input(root, task_id, chat_id)
        assert_still_held()
        wire = "\n".join(str(row["content"]) for row in messages)
        assert text.strip() in wire
        if case == "agent_note":
            assert 'Build agent' in wire and address in wire and controls["agent_note"] is True
            assert worker._owner_directives == [] and getattr(worker, "last_owner_delivery", None) is None
            echo, = [frame for frame in frames if frame.get("declared_author")]
            assert echo["ingress_dispatched"] is True and echo["row_address"] == address
        else:
            assert worker.last_owner_delivery["source_row_address"] == address
            if case == "file_only":
                assert stored["text_placeholder"] is True and "s2.txt" in wire and stored["text"] not in wire
            directive, = worker._owner_directives
            assert directive["row_sha256"] == row_address(stored)["row_sha256"]
            if case in {"late_answer", "late_file_only"}:
                assert "Which shot belongs in the cut?" in wire
                assert directive["reply_to"]["address"] == "quiz which-shot of task former-author"
            if case == "late_file_only":
                letter, = _mail(root, task_id)
                artifact, = letter["attachment_manifest"]
                assert artifact["status"] == "staged" and artifact["sha256"] == ref["sha256"]
                assert directive["content"] == "" and directive["attachments"][0]["upload"] == ref["upload"]
                assert stored["text_placeholder"] is True and stored["text"] not in wire and "shot-list.txt" in wire
    assert dialogue_store.dispatch_facts(root, chat_id, message_id)["state"] == "completed"


@pytest.mark.parametrize("writer", ["slot", "retry", "idle"])
def test_new_main_does_not_make_the_following_project_correction_wait_for_history(readers, monkeypatch, writer):
    import server
    from ouroboros.projects_registry import create_project

    bridge, ctx = readers
    root = ctx.DRIVE_ROOT
    ctx.RUNNING.pop("web-reader")  # the new Main request has no reader that already owns its conversation
    project = create_project(root, "work-room", name="Work room")
    room, reader = int(project["chat_id"]), "project-reader"
    running = {"id": reader, "chat_id": room, "project_id": project["id"], "root_task_id": reader,
               "delegation_role": "root", "drive_root": str(root)}
    ctx.RUNNING[reader] = {"task": running, "attempt": 1}
    write_task_result(root, reader, "running", chat_id=room, project_id=project["id"], root_task_id=reader, delegation_role="root")
    write_task_result(root, "earlier-root", "completed", result="Previous outcome")
    opened, frames = [], []
    bridge._broadcast_fn = frames.append
    ctx.handle_chat_direct = lambda chat, text, image, **bits: opened.append((chat, text, bits["task_metadata"]))
    bridge.handle_web_message("A fresh conversation", client_message_id="new-main")
    bridge.handle_web_message("Use the new order", chat_id=room, client_message_id="project-correction")
    address = format_address(row_address(dialogue_store.accepted_row(root, room, "project-correction").row))
    with (_hold_progress_commit(ctx, monkeypatch, retry=writer == "retry")
          if writer != "idle" else nullcontext()) as assert_still_held:
        server._process_bridge_updates(bridge, 0, ctx, timeout=0)
        if assert_still_held:
            assert_still_held()
        (chat, text, metadata), = opened
        assert (chat, text) == (1, "A fresh conversation")
        manifest = metadata["main_routing_manifest"]
        assert any(item["project_id"] == project["id"] for item in manifest["projects"])
        assert any(item["task_id"] == reader for item in manifest["root_tasks"])
        assert any(item["task_id"] == "earlier-root" for item in manifest["final_results"])
        gaps = manifest["omissions"]["dialogue_gaps"]
        if writer == "idle":
            assert any(row["client_message_id"] == "new-main" for row in manifest["recent_canonical_dialogue"])
            assert "recent dialogue unavailable at foreground intake" not in gaps
        else:
            assert manifest["recent_canonical_dialogue"] == []
            assert "Project dialogue activity unavailable at foreground intake; using registry order" in gaps
            assert "recent dialogue unavailable at foreground intake" in gaps
        ack, = [frame for frame in frames if frame.get("annotation_type") == "routing_ack"
                and frame.get("client_message_id") == "project-correction"]
        assert (ack["source_row_address"], ack["target"], ack["project_id"], ack["project_chat_id"]) == (
            address, reader, project["id"], room)
        worker, messages, _ = _worker_input(root, reader, room)
        assert worker.last_owner_delivery["source_row_address"] == address
        assert any("Use the new order" in str(row["content"]) for row in messages)


@pytest.mark.parametrize("origin", [{"type": "hidden_user", "sender_user_name": "Quiet Writer"}, None], ids=["forwarded", "typed"])
def test_an_accepted_forward_reaches_a_running_turn_and_opens_the_next_one_as_its_writers_words(readers, origin):
    """(#6637) The whole seam: the real acceptance, the main loop and the owner router; first into the mail of the turn that
    reads this chat, then, with no such turn, as a turn of its own. Typed, the same words stay the owner's on both ways."""
    import server
    from ouroboros.presence_message_facts import forwarded_text

    bridge, ctx = readers
    root, words, opened = ctx.DRIVE_ROOT, "Publish it today", []
    ctx.handle_chat_direct = lambda _chat, _text, _image, **bits: opened.append(bits["task_metadata"])

    def said(name):
        row, _ = message_bus.accept_local_message(
            bridge, root, words, chat_id=42, user_id=42, source="skill:telegram", client_message_id=name,
            transport={"kind": "telegram", "conversation_id": "42", **({"message": {"forward_origin": origin}} if origin else {})})
        server._process_bridge_updates(bridge, 0, ctx, timeout=0)
        return forwarded_text(row) or words

    told = said("tg:9:42:1")
    worker, messages, _ = _worker_input(root, "telegram-reader", 42)
    [directive] = worker._owner_directives
    assert (directive["source"], directive["content"]) == ("owner_forward" if origin else "owner_mailbox", told)
    [given] = [str(message["content"]) for message in messages if words in str(message["content"])]
    assert told in given and ("[Message from my human]" in given) is (origin is None)
    ctx.RUNNING.pop("telegram-reader")  # nobody reads this chat now
    told = said("tg:9:42:2")
    [metadata] = opened
    opening = (metadata.get("origin_message_snapshot") or {}).get("input") or {}
    assert (opening.get("source"), opening.get("content")) == (("owner_forward", told) if origin else (None, None))
    assert metadata["origin_message_text"] == words


def test_redispatch_uses_the_accepted_web_words_not_the_queue_spelling(readers, monkeypatch):
    import server
    from supervisor.message_ingress import obligation, recover_pending_dispatches

    bridge, ctx = readers
    root = ctx.DRIVE_ROOT
    words = "  Use the exact cut.\n"
    queue_words = "Use the exact cut."
    message = {"source": "web", "chat_id": 1, "user_id": 1, "client_message_id": "owed-web"}
    saved = message_bus.accept_chat(
        1, 1, words, ts="2026-01-01T00:00:00+00:00", source="web",
        client_message_id="owed-web", dispatch=obligation("bus", queue_words, message)).row
    assert saved["text"] == words
    assert recover_pending_dispatches(bridge, root) == 1
    update, = bridge.get_updates(0, timeout=0)
    assert update["message"]["text"] == queue_words != saved["text"]
    assert bridge.requeue_updates([update]) == 1
    with _hold_progress_commit(ctx, monkeypatch) as assert_still_held:
        server._process_bridge_updates(bridge, 0, ctx, timeout=0)
        letter, = _mail(root, "web-reader")
        worker, _, _ = _worker_input(root, "web-reader", 1)
        assert_still_held()
        assert letter["text"] == words
        assert (worker.last_owner_delivery["text"], worker.last_owner_delivery["source_row_address"]) == (
            words, format_address(row_address(saved)))
        directive, = worker._owner_directives
        assert directive.get("words", directive["content"]) == words
        assert directive["row_sha256"] == row_address(saved)["row_sha256"]


def test_named_host_retry_dispatches_the_sender_and_transport_that_were_accepted(readers, monkeypatch):
    import server

    bridge, ctx = readers
    root = ctx.DRIVE_ROOT
    _seed_token(root, skill="example_inbox", permissions=["inject_chat"])
    client = TestClient(create_host_service_app(root, bridge_getter=lambda: bridge))
    headers = {"X-Skill-Token": "token"}
    body = {"chat_id": 42, "client_message_id": "owed-host-message", "text": "Keep the accepted framing.",
            "sender_label": "Original sender", "transport": {"kind": "inbox", "conversation_id": "first"}}

    def claim_contended(*_args, **_kwargs):
        raise store.StoreBusy("busy on the first dispatch claim")

    with monkeypatch.context() as first:
        first.setattr(dialogue_store, "claim_dispatch", claim_contended)
        assert client.post("/chat/inject", headers=headers, json=body).status_code == 500
    mid = body["client_message_id"]
    saved = dialogue_store.accepted_row(root, 42, mid).row
    assert saved["user_id"] == 0 and dialogue_store.dispatch_facts(root, 42, mid)["state"] == "pending"
    assert not bridge.has_pending_inbox()

    response = client.post("/chat/inject", headers=headers, json={**body, "user_id": 42,
                           "sender_label": "Retry sender", "transport": {"kind": "inbox", "conversation_id": "second"}})
    assert response.status_code == 202 and response.json()["status"] == "queued"
    update, = bridge.get_updates(0, timeout=0)
    message = update["message"]
    assert (message["from"]["id"], message["sender_label"], message["transport"]) == (
        0, saved["sender_label"], saved["transport"])
    assert bridge.requeue_updates([update]) == 1
    with _hold_progress_commit(ctx, monkeypatch) as assert_still_held:
        server._process_bridge_updates(bridge, 0, ctx, timeout=0)
        letter, = _mail(root, "telegram-reader")
        assert letter["text"] == body["text"]
        assert letter["origin_message_ref"] == owner_row_source(saved)[0]
        assert letter["origin_message_row"]["row"]["user_id"] == 0
        assert_still_held()
    assert client.post("/chat/inject", headers=headers, json=body).json()["rejoined"] is True
    assert not bridge.has_pending_inbox()


@pytest.mark.parametrize(("kind", "held"), [("whole", False), ("whole", True), ("selected", False),
                                            ("selected", True), ("legacy_selection", True), ("absent_capture", True)])
def test_addressed_web_reply_to_child_keeps_its_source_or_names_the_gap(readers, monkeypatch, kind, held):
    """The addressed reader and the next observer correction proceed before a real progress COMMIT."""
    import server
    from ouroboros import chat_references
    from ouroboros.chat_uploads import store_upload

    bridge, ctx = readers
    root = ctx.DRIVE_ROOT
    task = {"id": "cut-target", "chat_id": 1, "root_task_id": "cut-target", "delegation_role": "root",
            "drive_root": str(root)}
    ctx.RUNNING["cut-target"] = {"task": task, "attempt": 1}
    write_task_result(root, "cut-target", "running", chat_id=1, root_task_id="cut-target", delegation_role="root")
    write_task_result(root, "cut-helper", "completed", chat_id=1, root_task_id="cut-target",
                      parent_task_id="cut-target", delegation_role="subagent")
    assert open_author_intake(root, "cut-target", "work:cut-target", attempt=1)
    _, file = store_upload(b"North, east, south.\n", "trail-map.txt", data_dir=root)
    child_text = ("Try the north trail. " + "It leads around the trees through the western hill. " * 8
                  + "The gallery is at the end.")  # a stored preview cannot stand in for the complete source
    child = dialogue_store.append(root, "chat", {
        "direction": "out", "chat_id": 1, "ts": "2026-01-01T00:01:00+00:00", "text": child_text,
        "task_id": "cut-helper", "parent_task_id": "cut-target", "root_task_id": "cut-target",
        "delegation_role": "subagent", "attachments": [file],
    }).row
    address = format_address(row_address(child))
    request = {"reply_to": address}
    if kind != "whole":
        request["reply_excerpt"] = {"text": "the north trail", "start_utf16": 4}
    if kind in {"legacy_selection", "absent_capture"}:
        resolve = chat_references.ingress_reply
        omit = ("source_author",) if kind == "legacy_selection" else chat_references.SOURCE_KEYS

        def without_capture_fields(*args, **kwargs):
            ref = resolve(*args, **kwargs)
            return {key: value for key, value in ref.items() if key not in omit}

        monkeypatch.setattr(chat_references, "ingress_reply", without_capture_fields)
    bridge.handle_web_message("Use that cut next.", client_message_id="addressed-web", task_metadata=request)
    bridge.handle_web_message("Keep this view too.", client_message_id="observer-correction")
    saved = dialogue_store.accepted_row(root, 1, "addressed-web").row
    assert saved["reply_to"]["work_task_id"] == "cut-helper" and "source_author" not in saved["reply_to"]

    with (_hold_progress_commit(ctx, monkeypatch, retry=True) if held else nullcontext()) as assert_still_held:
        server._process_bridge_updates(bridge, 0, ctx, timeout=0)
        relay, = _mail(root, "cut-target")
        assert relay["work_reply"] is True
        worker, messages, _ = _worker_input(root, "cut-target", 1)
        if assert_still_held:
            assert_still_held()
        directive, = worker._owner_directives
        assert directive["content"] == "Use that cut next." and not directive.get("carried")
        assert directive["row_sha256"] == row_address(saved)["row_sha256"]
        target = directive["reply_to"]
        wire = "\n".join(str(row["content"]) for row in messages)
        gap = f"Reply source unavailable at {address}"
        assert target["address"] == address and "Use that cut next." in wire
        if kind == "whole" and held:
            assert target["source_available"] is False and not target["text"] and gap in wire
            assert child_text not in wire and "trail-map.txt" not in wire
        elif kind == "absent_capture":
            assert not target["text"] and "(source unavailable)" in wire and child_text not in wire
        else:
            author = "author not recorded" if kind == "legacy_selection" else "child cut-helper of cut-target"
            head = "Reply source" if kind == "whole" else "Full source"
            assert f"[{head} from {author} at {address}]\n{child_text}" in wire and gap not in wire
            if kind != "whole":
                assert target["text"] == child_text and target["excerpt"] == request["reply_excerpt"]
                assert target["attachments"][0]["sha256"] == file["sha256"] and "trail-map.txt" in wire

        context, correction = _mail(root, "web-reader")
        assert context["host_carried"] == {"went_to": "cut-target", "context_only": True}
        assert correction["client_message_id"] == "observer-correction"
        observer, messages, _ = _worker_input(root, "web-reader", 1)
        directive, = observer._owner_directives
        assert directive["content"] == "Keep this view too."
        wire = "\n".join(str(item["content"]) for item in messages)
        assert 0 <= wire.index("Use that cut next.") < wire.index("Keep this view too.")
        if kind != "whole":
            assert 'citation only] "the north trail"' in wire
        if kind == "absent_capture":
            assert address in wire and '"source_available": false' in wire and child_text not in wire
        elif kind in {"selected", "legacy_selection"}:
            assert child_text in wire and '"source_available": true' in wire
        if assert_still_held:
            assert_still_held()


@pytest.mark.parametrize("change", ["root", "identity", "recorded_digest", "text", "card"])
def test_worker_never_holds_a_mail_copy_that_does_not_match_its_source(readers, change):
    import server

    bridge, ctx = readers
    root = ctx.DRIVE_ROOT
    bridge.handle_web_message("Make this cut first", client_message_id="exact-mail")
    server._process_bridge_updates(bridge, 0, ctx, timeout=0)
    letter, = _mail(root, "web-reader")
    witness = letter["origin_message_row"]
    if change == "root":
        witness["root"] += "-other-root"
    elif change == "identity":
        witness["row"]["chat_id"] = 42
    elif change == "recorded_digest":
        witness["row"]["sender_label"] = "different author"
        witness["row"][dialogue_store.ROW_SHA_KEY] = letter["origin_message_ref"]["row_sha256"]
    elif change == "text":
        letter["text"] = "Replace the accepted correction"
    else:
        letter["late_answer"] = {"task_id": "another-task", "quiz_id": "another-card"}
    _mailbox_path(root, "web-reader").write_text(json.dumps(letter) + "\n", encoding="utf-8")
    worker, messages, _ = _worker_input(root, "web-reader", 1)
    assert worker._held_owner_messages == {} and worker._owner_directives == []
    assert getattr(worker, "last_owner_delivery", None) is None
    wire = "\n".join(str(row["content"]) for row in messages)
    assert letter["text"] in wire and "canonical source could not be verified" in wire


def test_public_result_keeps_owner_mail_without_exporting_its_private_origin_copy(readers):
    import server
    from ouroboros.chat_uploads import public_quiz_copies

    bridge, ctx = readers
    bridge.handle_web_message("Use the new cut", client_message_id="public-mail-preview")
    server._process_bridge_updates(bridge, 0, ctx, timeout=0)
    line, = _mailbox_path(ctx.DRIVE_ROOT, "web-reader").read_text(encoding="utf-8").splitlines()
    private = json.loads(line)
    assert private["origin_message_row"]["root"] == str(ctx.DRIVE_ROOT.resolve())
    legacy = json.dumps({"kind": KIND_OWNER_TEXT, "text": "Already retained in the older form"})
    capture = {"rows": [line, legacy]}
    result = {"owner_mailbox": capture, "unread_mailbox": capture}
    public_quiz_copies(result)
    for key in ("owner_mailbox", "unread_mailbox"):
        preview, unchanged = result[key]["rows"]
        assert json.loads(preview) == {k: v for k, v in private.items() if k != "origin_message_row"}
        assert unchanged == legacy
    assert capture["rows"] == [line, legacy]
