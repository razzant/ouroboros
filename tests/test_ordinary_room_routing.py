"""Behavioral tests for ordinary non-Reply owner room routing and mailbox isolation."""

from __future__ import annotations

import copy
import queue
import types
from collections import OrderedDict

import pytest

import server
from ouroboros import (
    artifacts, chat_uploads, config, conversation_lease, dialogue_store, headless, loop_round_limits,
    owner_mailbox, owner_relay, project_admission, project_placement, project_registry_recovery,
    projects_registry, store, store_bindings, task_custody, task_results, utils,
)
from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID, project_chat_id
from ouroboros.contracts.task_contract import attach_task_contract
from supervisor import (
    conversation_lane, log_addressing, message_bus, queue as queue_mod, queue_timeouts,
    state as state_mod, worker_chat_lane, worker_promotion, workers,
)

TELEGRAM_BOT_ID = 777000


@pytest.fixture
def env(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    settings_path = root / "settings.json"
    settings_path.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(settings_path))
    monkeypatch.delenv("OUROBOROS_SETTINGS_SHA256", raising=False)
    shared_chat = project_chat_id("harbor")
    assert shared_chat > WEB_UI_CHAT_ID
    for name in ("state", "locks"):
        (root / name).mkdir(parents=True, exist_ok=True)

    bridge, running, pending, opened, seen = message_bus.LocalChatBridge(), {}, [], [], {}
    offset, seq, admit = 0, 0, False
    ctx = types.SimpleNamespace(
        DRIVE_ROOT=root, RUNNING=running, PENDING=pending, WORKERS={}, BUDGET_ROOT_FENCES={},
        load_state=lambda: state_mod.load_state(drive_root=root), send_with_budget=None,
        update_state=lambda fn, **kw: state_mod.update_state(fn, drive_root=root, **kw),
        consciousness=types.SimpleNamespace(inject_observation=lambda _t: None),
        get_chat_agent=lambda: types.SimpleNamespace(_busy=False),
        persist_queue_snapshot=lambda **_k: True, sort_pending=lambda: None, append_jsonl=utils.append_jsonl,
    )
    for mod, patches in (
        (config, {"DATA_DIR": root, "SETTINGS_PATH": settings_path}),
        (chat_uploads, {"_PENDING": OrderedDict()}),
        (store_bindings, {"_HELD": {}}),
        (projects_registry, {"_TASK_LINEAGE": {}, "_ROOM_ANSWERS": {}, "_THREAD_LENS_CACHE": {}}),
        (state_mod, {"DRIVE_ROOT": root, "STATE_PATH": root / "state/state.json",
                     "STATE_LAST_GOOD_PATH": root / "state/state.last_good.json", "STATE_LOCK_PATH": root / "locks/state.lock"}),
        (message_bus, {"DATA_DIR": root, "_BRIDGE": bridge, "_DIALOGUE_ROOT": None, "load_state": ctx.load_state}),
        (queue_mod, {"DRIVE_ROOT": root, "RUNNING": running, "PENDING": pending, "ACCEPTANCE_FENCES": {},
                     "BUDGET_ROOT_FENCES": ctx.BUDGET_ROOT_FENCES, "persist_queue_snapshot": ctx.persist_queue_snapshot}),
        (workers, {"DRIVE_ROOT": root, "RUNNING": running, "PENDING": pending, "WORKERS": ctx.WORKERS}),
    ):
        for attr, val in patches.items():
            monkeypatch.setattr(mod, attr, val)

    state_mod.save_state(state_mod.ensure_state_defaults({
        "owner_id": WEB_UI_CHAT_ID, "owner_chat_id": WEB_UI_CHAT_ID, "owner_external_id": shared_chat,
        "owner_external_chat_id": shared_chat, "evolution_mode_enabled": False,
        "evolution_owner_stopped": False, "bg_consciousness_enabled": False,
    }), drive_root=root)
    project_registry_recovery.initialize_new_root(root)
    dialogue_store.create(root)
    harbor = projects_registry.create_project(root, "harbor", name="Harbor", settings={})
    beacon = projects_registry.create_project(root, "beacon", name="Beacon", settings={})
    beacon_chat = int(beacon["chat_id"])
    assert int(harbor["chat_id"]) == shared_chat and beacon_chat != shared_chat

    def room_chat(room):
        return WEB_UI_CHAT_ID if room == "web_main" else (beacon_chat if room == "beacon" else shared_chat)

    def handle_chat_direct(chat_id, text, image_data=None, task_constraint=None,
                           task_metadata=None, realtime_turn=None, admission_author=None):
        meta_in = dict(task_metadata or {})
        rec = {"chat_id": int(chat_id), "text": str(text or ""), "project_id": str(meta_in.get("project_id") or ""), "task_metadata": meta_in}
        opened.append(rec)
        if not admit:
            return None
        task = worker_chat_lane._seed_task(int(chat_id), str(text or ""), image_data, task_constraint, meta_in, admission_author)
        task["drive_root"] = str(root)
        meta = conversation_lane.admit_turn(task, chat_id=int(chat_id), reply_expected=True, standalone_host=True,
                                            client_message_id=worker_chat_lane._client_message_id(meta_in))
        row_task = meta["task"]
        tid, pid = str(row_task["id"]), str(row_task.get("project_id") or "").strip()
        meta["worker_id"] = f"worker-{tid}"
        if pid:
            basis = project_admission.direct_turn_basis(root, pid)
            origin = worker_promotion._origin_from_mapping(meta_in, absent="mid_task_no_origin")
            projects_registry.bind_task_to_project(root, tid, pid, int(chat_id), origin=origin, admission_basis=basis)
            row_task["_project_admission"] = basis
        else:
            assert worker_chat_lane.open_owner_intake(row_task, root) == f"owner:{int(chat_id)}"
        task_results.write_task_result(root, tid, "running", **task_results.initial_card(row_task))
        rec["task_id"] = tid
        return meta

    def send(room, text, *, attachment=None):
        nonlocal offset, seq
        seq += 1
        chat_id, meta = room_chat(room), None
        if attachment is not None:
            _, ref = chat_uploads.store_upload(attachment[1], attachment[0], data_dir=root, pending=(room != "telegram"))
            meta = {"chat_attachments": [ref], "chat_attachment_uploads": chat_uploads.staging_specs([ref], root)}
        if room == "telegram":
            transport = {"kind": "telegram", "conversation_id": str(chat_id), "bot_id": str(TELEGRAM_BOT_ID), "owner_message_id": seq}
            _, rejoined = message_bus.accept_local_message(
                bridge, root, text, chat_id=chat_id, user_id=chat_id, source="skill:telegram",
                client_message_id=f"tg:{TELEGRAM_BOT_ID}:{chat_id}:{seq}", transport=transport,
                **({"task_metadata": meta} if meta else {}),
            )
            assert rejoined is False
        else:
            bridge.handle_web_message(text, client_message_id=f"web-{seq}", chat_id=chat_id,
                                      project_id=(room if room in ("harbor", "beacon") else ""), task_metadata=meta)
        offset = server._process_bridge_updates(bridge, offset, ctx, timeout=0)

    def start(room, text="open"):
        nonlocal admit
        prior, admit = len(opened), True
        try:
            send(room, text)
        finally:
            admit = False
        assert len(opened) == prior + 1
        started, expected_pid = opened.pop(), (room if room in ("harbor", "beacon") else "")
        assert started["chat_id"] == room_chat(room) and started["project_id"] == expected_pid
        assert projects_registry.project_id_for_task(root, started["task_id"], strict=True) == expected_pid
        return started["task_id"]

    def start_pooled(project_id, text="open pooled"):
        basis = projects_registry.project_scope_admission(root, project_id=project_id, workspace_root="")
        pid = basis["project_id"]
        chat_id = log_addressing.ingress_chat_id(None, root, pid, source="api_task", project_basis=basis)
        assert pid == project_id and chat_id == room_chat(project_id)
        tid = task_results.new_task_id()
        child_drive = headless.prepare_task_drive(root, tid, "forked", project_id=pid)
        assert child_drive is not None and child_drive != root
        metadata = {
            "task_id": tid, "parent_task_id": "", "root_task_id": tid, "delegation_role": "root",
            "actor_id": "cli", "work_kind": "owner", "source": "api_task",
            "client_surface": {"channel": "api_task"}, "objective_author": {"kind": "task_api"},
            "resource_intent": {"kind": "explicit_none", "project_id": pid},
            "child_drive_root": str(child_drive), "budget_drive_root": str(root),
        }
        task = attach_task_contract({
            "id": tid, "type": "task", "chat_id": chat_id, "title": text, "suggested_name": text,
            "text": text, "description": text, "depth": 0, "parent_task_id": None, "root_task_id": tid,
            "actor_id": "cli", "delegation_role": "root", "workspace_root": "", "workspace_mode": "",
            "memory_mode": "shared", "project_id": pid,
            "_project_admission": {k: v for k, v in basis.items() if k != "workspace_claims"},
            "metadata": metadata, "drive_root": str(child_drive),
            "child_drive_root": str(child_drive), "budget_drive_root": str(root),
        })
        running[tid] = {
            "task": task, "worker_id": f"worker-{tid}", "started_at": 1.0,
            "last_heartbeat_at": 1.0, "last_progress_at": 1.0, "budget_paused_sec": 0.0,
            "soft_sent": False, "attempt": 1, "phase_generation": "",
        }
        card = task_results.initial_card(task)
        task_results.write_task_result(child_drive, tid, "running", **card)
        task_results.write_task_result(root, tid, "running", **card)
        assert conversation_lease.open_root_intake(child_drive, task) is True
        assert projects_registry.project_id_for_task(root, tid, strict=True) == ""
        return tid

    def move(tid, project_id):
        running_meta, before = running[tid], copy.deepcopy(running[tid]["task"])
        outcome = worker_promotion.ensure_project_scope(
            {"type": "ensure_project_scope", "task_id": tid, "project_id": project_id,
             "_project_admission": project_placement.placement_basis(root, tid, project_id)},
            ctx,
        )
        assert outcome["status"] == "delivered" and outcome["project_id"] == project_id
        assert projects_registry.project_id_for_task(root, tid, strict=True) == project_id
        assert projects_registry.project_chat_for_task(root, tid, strict=True) == project_chat_id(project_id)
        assert running[tid] is running_meta and running_meta["task"] == before

    def task_drive(tid):
        return queue_timeouts._task_drive_for_task(running[tid]["task"], tid, canonical=root)

    def mail(tid):
        return owner_mailbox.drain_owner_entries(task_drive(tid), tid, include_acknowledged=True)

    def drain(tid):
        task, drive = running[tid]["task"], task_drive(tid)
        worker = types.SimpleNamespace(
            drive_root=drive, budget_drive_root=str(task.get("budget_drive_root") or root),
            current_chat_id=int(task["chat_id"]), task_id=tid,
            task_metadata=dict(task.get("metadata") or {}),
            _owner_directives=[], _held_owner_messages={}, _open_relays={},
        )
        controls = loop_round_limits._drain_incoming_messages([], queue.Queue(), drive, tid, None, seen.setdefault(tid, set()), owner_ctx=worker)
        return [d.get("words", d["content"]) for d in worker._owner_directives], bool(controls.get("asks_this_work"))

    def staged_files(tid):
        folder = artifacts.task_artifact_dir_path(task_drive(tid), tid) / "attachments"
        return sorted(p for p in folder.iterdir() if p.is_file()) if folder.is_dir() else []

    ctx.handle_chat_direct = handle_chat_direct
    try:
        yield types.SimpleNamespace(
            root=root, ctx=ctx, shared_chat=shared_chat, opened=opened, room_chat=room_chat,
            send=send, start=start, start_pooled=start_pooled, move=move, task_drive=task_drive,
            mail=mail, drain=drain, staged_files=staged_files,
        )
    finally:
        store.close_connections_under(root)


@pytest.mark.parametrize("room", ("harbor", "telegram"))
def test_legitimate_reader_alone(env, room):
    tid = env.start(room, f"open {room}")
    env.send(room, f"follow up {room}")
    assert env.opened == []
    assert [(e["kind"], e["text"]) for e in env.mail(tid)] == [(owner_mailbox.KIND_OWNER_TEXT, f"follow up {room}")]
    assert env.drain(tid) == ([f"follow up {room}"], True)


@pytest.mark.parametrize(("running_room", "sent_room", "expected_project"), (("telegram", "harbor", "harbor"), ("harbor", "telegram", "")))
def test_wrong_reader_alone_same_number(env, running_room, sent_room, expected_project):
    tid = env.start(running_room, f"open {running_room}")
    env.send(sent_room, f"unrelated {sent_room}")
    assert env.mail(tid) == [] and env.drain(tid) == ([], False)
    assert [(o["chat_id"], o["project_id"], o["text"]) for o in env.opened] == [(env.shared_chat, expected_project, f"unrelated {sent_room}")]


def test_both_same_number_readers_route_only_to_matching_room(env):
    proj, tg = env.start("harbor", "harbor work"), env.start("telegram", "personal notes")
    env.send("harbor", "pin harbor digest")
    assert env.opened == [] and env.mail(tg) == []
    assert [(e["kind"], e["text"]) for e in env.mail(proj)] == [(owner_mailbox.KIND_OWNER_TEXT, "pin harbor digest")]
    assert env.drain(proj) == (["pin harbor digest"], True) and env.drain(tg) == ([], False)

    env.send("telegram", "buy train tickets")
    assert env.opened == [] and len(env.mail(proj)) == 1
    assert [(e["kind"], e["text"]) for e in env.mail(tg)] == [(owner_mailbox.KIND_OWNER_TEXT, "buy train tickets")]
    assert env.drain(proj) == ([], False) and env.drain(tg) == (["buy train tickets"], True)


def test_two_real_project_readers_plus_telegram_nonreader(env):
    proj_a, proj_b = env.start("harbor", "harbor alpha"), env.start("web_main", "main moved to harbor")
    env.move(proj_b, "harbor")
    tg = env.start("telegram", "personal reading")

    env.send("harbor", "sync harbor schema")
    assert [(o["chat_id"], o["project_id"]) for o in env.opened] == [(env.shared_chat, "harbor")]
    assert [e["kind"] for e in env.mail(proj_a)] == [owner_relay.KIND_RELAY]
    assert [e["kind"] for e in env.mail(proj_b)] == [owner_relay.KIND_RELAY]
    assert env.mail(tg) == []

    env.opened.clear()
    env.send("telegram", "add two novels")
    assert env.opened == [] and [e["kind"] for e in env.mail(proj_a)] == [owner_relay.KIND_RELAY]
    assert [e["kind"] for e in env.mail(proj_b)] == [owner_relay.KIND_RELAY]
    assert [(e["kind"], e["text"]) for e in env.mail(tg)] == [(owner_mailbox.KIND_OWNER_TEXT, "add two novels")]


@pytest.mark.parametrize(
    ("kind", "room", "target", "timing", "moved"),
    (
        *(
            ("main", room, target, timing, bool(target))
            for room, target in (("telegram", "harbor"), ("telegram", "beacon"), ("telegram", ""),
                                 ("web_main", "harbor"), ("web_main", ""))
            for timing in ("during_staging", "before_append")
        ),
        ("pooled_project", "harbor", "beacon", "during_staging", True),
        ("pooled_project", "harbor", "", "during_staging", False),
    ),
)
def test_unbound_main_or_pooled_project_move_during_staging_or_before_append_and_controls(
    env, monkeypatch, kind, room, target, timing, moved,
):
    assert not (kind == "pooled_project" and timing != "during_staging")
    tid = env.start_pooled(room, f"open pooled {room}") if kind == "pooled_project" else env.start(room, f"open {room}")
    chat_id, hooked, expected_pid = env.room_chat(room), [], (room if kind == "pooled_project" else "")
    assert (env.task_drive(tid) != env.root) is (kind == "pooled_project")
    mod, attr = (artifacts, "stage_task_attachments") if timing == "during_staging" else (task_custody, "task_mail_lock")
    real_fn = getattr(mod, attr)

    def fire(task_id):
        if str(task_id) == tid and not hooked:
            hooked.append(len(env.staged_files(tid)))
            if moved:
                env.move(tid, target)

    def wrapped(drive_root, task_id, *args, **kwargs):
        if timing == "before_append":
            fire(task_id)
        result = real_fn(drive_root, task_id, *args, **kwargs)
        if timing == "during_staging":
            fire(task_id)
        return result

    monkeypatch.setattr(mod, attr, wrapped)
    text = f"followup {kind} {room} {timing} {moved}"
    env.send(room, text, attachment=("note.txt", b"room attachment\n"))
    assert hooked == [1]

    if moved:
        assert projects_registry.project_id_for_task(env.root, tid, strict=True) == target
        assert projects_registry.project_chat_for_task(env.root, tid, strict=True) == env.room_chat(target)
        assert env.ctx.RUNNING[tid]["task"]["chat_id"] == chat_id
        assert (env.ctx.RUNNING[tid]["task"].get("project_id") or "") == expected_pid
        assert env.mail(tid) == [] and env.staged_files(tid) == [] and env.drain(tid) == ([], False)
        assert [(o["chat_id"], o["project_id"], o["text"]) for o in env.opened] == [(chat_id, expected_pid, text)]
        assert env.opened[0]["task_metadata"].get("chat_attachment_uploads")
        if kind == "pooled_project":
            assert env.ctx.RUNNING[tid]["task"]["_project_admission"]["project_id"] == room
            assert owner_mailbox.drain_owner_entries(env.root, tid, include_acknowledged=True) == []
            env.opened.clear()
            fresh = env.start("harbor", "fresh harbor turn")
            env.send("harbor", "harbor words after move")
            assert env.opened == [] and env.mail(tid) == [] and env.drain(tid) == ([], False)
            assert owner_mailbox.drain_owner_entries(env.root, tid, include_acknowledged=True) == []
            assert [(e["kind"], e["text"]) for e in env.mail(fresh)] == [(owner_mailbox.KIND_OWNER_TEXT, "harbor words after move")]
            assert env.drain(fresh) == (["harbor words after move"], True)
        elif room == "telegram" and target == "beacon":
            env.opened.clear()
            env.send("harbor", "harbor probe")
            assert env.mail(tid) == [] and [(o["project_id"], o["text"]) for o in env.opened] == [("harbor", "harbor probe")]
    else:
        assert projects_registry.project_id_for_task(env.root, tid, strict=True) == ""
        assert (env.ctx.RUNNING[tid]["task"].get("project_id") or "") == expected_pid
        assert env.opened == [] and len(env.staged_files(tid)) == 1
        if kind == "pooled_project":
            assert owner_mailbox.drain_owner_entries(env.root, tid, include_acknowledged=True) == []
        entries = env.mail(tid)
        assert len(entries) == 1 and entries[0]["kind"] == owner_mailbox.KIND_OWNER_TEXT
        assert entries[0]["origin_message_row"]["row"]["text"] == text and entries[0].get("attachment_manifest")
        assert env.drain(tid) == ([entries[0]["text"]], True)


@pytest.mark.parametrize("move_reader", [True, False])
def test_a_move_committed_during_the_last_intake_read_precedes_mail(env, monkeypatch, move_reader):
    from concurrent.futures import ThreadPoolExecutor

    tid = env.start("web_main")
    moved = tid if move_reader else "another-work"
    write, accepting = owner_mailbox.write_owner_message, conversation_lease.author_intake_accepting
    observed = []

    def during_intake(*args, **kwargs):
        result = accepting(*args, **kwargs)
        if args[1] == tid and not observed:
            observed.append(result)
            # A different writer takes no lock on this mailbox and leaves RUNNING unchanged.
            with ThreadPoolExecutor(max_workers=1) as writer:
                writer.submit(projects_registry.bind_task_to_project, env.root, moved, "harbor",
                              env.room_chat("harbor"), origin={"absent": "system"}).result(timeout=5)
        return result

    def inside_write(*args, **kwargs):
        with monkeypatch.context() as patch:
            patch.setattr(conversation_lease, "author_intake_accepting", during_intake)
            return write(*args, **kwargs)

    monkeypatch.setattr(owner_mailbox, "write_owner_message", inside_write)
    env.send("web_main", "same thread", attachment=("edit.txt", b"correction"))
    assert observed == [True] and projects_registry.project_id_for_task(env.root, moved, strict=True) == "harbor"
    assert [row["text"] for row in env.opened] == (["same thread"] if move_reader else [])
    assert len(env.mail(tid)) == len(env.staged_files(tid)) == int(not move_reader)


def test_local_membership_in_a_foreground_turn_cannot_wait_for_a_store(env, monkeypatch):
    from ouroboros import room_reader, server_routing_context as routing, store_access

    env.start("harbor")
    roots = routing.addressable_roots(env.ctx)
    waits = []
    real = room_reader.ordinary_bindings

    def observe(*args, **kwargs):
        waits.append(store_access.bounded_wait(10))
        return real(*args, **kwargs)

    monkeypatch.setattr(room_reader, "ordinary_bindings", observe)
    for foreground in (False, True):
        routing._decision_turn_metadata(env.ctx, env.room_chat("harbor"), "probe", {}, roots,
                                        decided_project_id="harbor", foreground=foreground)
    assert waits == [10, 0]


def test_a_live_rival_with_no_address_also_leaves_a_gap_in_room_hints(env):
    from ouroboros import server_owner_routing as routing

    chat = env.room_chat("harbor")
    tid = env.start("harbor")
    env.ctx.RUNNING["other"] = {"task": {"id": "other"}}
    roots = routing.addressable_roots(env.ctx)
    assert not routing._route_project_chat_to_running_task(env.ctx, chat, "more", "m", roots=roots)
    hints = routing._decision_turn_metadata(env.ctx, chat, "m", {}, roots, decided_project_id="harbor")
    assert hints["routing_contract"]["live_roots_unavailable"] == "RoomMembershipUnconfirmed"
    assert [r["task_id"] for r in hints["project_routing_manifest"]["active_roots"]] == [tid]
    assert hints["project_routing_manifest"]["omissions"]["active_roots"] is None

    env.ctx.RUNNING["other"]["task"]["chat_id"] = 0  # a known hidden address
    roots = routing.addressable_roots(env.ctx)
    hints = routing._decision_turn_metadata(env.ctx, chat, "m", {}, roots, decided_project_id="harbor")
    assert not hints["routing_contract"].get("live_roots_unavailable")
    assert hints["project_routing_manifest"]["omissions"]["active_roots"] == 0
    assert routing._route_project_chat_to_running_task(env.ctx, chat, "more", "m", roots=roots) == tid


def test_upfront_reader_checks_share_a_short_wait_but_writes_never_wait(env, monkeypatch):
    from ouroboros import server_owner_routing as routing, store_access
    from ouroboros._usage_wait import ACQUISITION_SLICE_SEC

    tid = env.start("harbor")
    chat = env.room_chat("harbor")
    roots = routing.addressable_roots(env.ctx)
    waits = []
    real, bound = routing._reading, routing.ordinary_bindings

    def reading(*args, **kwargs):
        waits.append(store_access.bounded_wait(10))
        return real(*args, **kwargs)

    def bindings(*args, **kwargs):
        waits.append(store_access.bounded_wait(10))
        return bound(*args, **kwargs)

    monkeypatch.setattr(routing, "_reading", reading)
    monkeypatch.setattr(routing, "ordinary_bindings", bindings)
    assert routing._deliver_to_reader(env.ctx, roots.rows(chat)[0], "second answer", "late",
                                      task_metadata={}, image_data=None) == tid
    assert 0 < waits[0] <= ACQUISITION_SLICE_SEC and waits[1] == 0
    waits.clear()
    assert routing._route_project_chat_to_running_task(env.ctx, chat, "follow up", "more", roots=roots) == tid
    assert 0 < waits[0] <= ACQUISITION_SLICE_SEC and waits[1] == 0
    waits.clear()
    row = dialogue_store.append(env.ctx.DRIVE_ROOT, "chat", {
        "direction": "in", "chat_id": chat, "client_message_id": "next", "source": "web",
        "text": "For this room.", "ts": "2026-12-30T10:15:00+00:00"}).row
    routing._carry_project_room_context(env.ctx, chat, "harbor", chat, "next", roots, "",
                                        source_ref=owner_relay.owner_row_source(row)[0], accepted_row=row)
    assert 0 < waits[0] <= ACQUISITION_SLICE_SEC and waits[1:] == [0]
