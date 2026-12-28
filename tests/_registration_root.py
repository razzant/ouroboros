"""The registration axis P, independent of history, task, dialogue and open-row counts.

One real creation supplies the writer's fields. Publish once for all P, including the
same recent prefix and the same old addresses. No project folders for quiet rooms.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import patch

from ouroboros.contracts.chat_id_policy import project_chat_id

BASE = 64
TARGET, OTHER, WAITING, ADMIT = "a-target", "a-other", "a-waiting", "a-admit"
OLD_NAME, NEW_NAME = "Old decision", "New decision"
ASKER, QUIZ = "old-author", "format"
MARKERS = {1: "MainTail", project_chat_id(TARGET): "TargetTail", project_chat_id(OTHER): "OtherTail"}
CLIENT_IDS = {chat: f"seed-{chat}" for chat in MARKERS}
_FIXED = (TARGET, OTHER, ADMIT, WAITING)
_RECENT = tuple(f"recent-{i:02d}" for i in range(BASE - len(_FIXED)))
_OLD = "2020-01-01T00:00:00.000000+00:00"
_CLOSURE = {"at": "2022-01-01T00:00:00+00:00", "by": "owner", "note": "Filed"}


def _rows(template, size, axis, chats, reserved, folders):
    from ouroboros.project_closure import apply_closed

    def project(pid, when, closed=False):
        chat = project_chat_id(pid)
        assert chat not in chats and chat not in reserved
        chats.add(chat)
        row = dict(template, id=pid, chat_id=chat, created_at=when, last_active_at=when,
                   working_dir=str(folders / pid),
                   routing_incarnation=f"{chat:032x}", name=OLD_NAME if pid == WAITING else f"Room · {pid}")
        if pid == WAITING:
            row["last_task_result_id"] = ASKER
        if closed:
            changed = apply_closed(row, _CLOSURE)
            assert changed
        return row

    # Reserve both ends before growing the middle. The addressed rows lie beyond either recent window.
    tail = [project(pid, _OLD, pid == WAITING) for pid in _FIXED]
    rows = [project(pid, "2024-01-01T00:00:00+00:00") for pid in _RECENT]
    skipped = 0
    while len(rows) + len(tail) < size:
        pid = f"quiet-{len(rows) + skipped:08d}"
        chat = project_chat_id(pid)
        if chat in chats or chat in reserved:
            skipped += 1
            continue
        rows.append(project(pid, "2021-01-01T00:00:00+00:00", axis == "closed"))
    return rows + tail, skipped


def seed(root: Path, size: int, axis: str):
    from ouroboros import dialogue_store as ds, memory_inventory, owner_quiz as quiz
    from ouroboros import project_registry_recovery as recovery, projects_registry as registry
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.task_results import write_task_result
    from tests._dialogue import import_all
    from tests._scale_root import FOREIGN_CHATS

    assert size >= BASE and axis in ("open", "closed")
    folders = root.parent / "folders"
    for pid in (TARGET, ADMIT):
        (folders / pid).mkdir(parents=True)
    first = registry.create_project(root, TARGET, name="Room " + TARGET, origin="owner_ui", settings={},
                                    working_dir=str(folders / TARGET))
    assert first["created"]
    del first["created"]
    # A first admission reopens its room. Ask while open and publish the closure afterwards.
    registry.create_project(root, WAITING, name=OLD_NAME, origin="owner_ui", settings={})
    with patch.object(quiz, "utc_now_iso", return_value=_OLD):
        chat = project_chat_id(WAITING)
        write_task_result(root, ASKER, "running", chat_id=chat, project_id=WAITING, root_task_id=ASKER, ts=_OLD)
        registry.bind_task_to_project(root, ASKER, WAITING, chat, origin={"absent": "system"})
        quiz.record_asked(root, ASKER, quiz_id=QUIZ, question="Which format?", options=["Grid", "List"], chat_id=chat)
        quiz.record_publication(root, ASKER, QUIZ, chat)
        quiz.mark_published(root, ASKER, QUIZ)
        write_task_result(root, ASKER, "completed", result="Filed", ts=_OLD)
        quiz.reconcile_terminal(root, ASKER)

    chats = set()
    rows, skipped = _rows(first, size, axis, chats, set(FOREIGN_CHATS), folders)
    registry._save(root, {"projects": rows})
    del rows
    path = recovery.registry_path(root)
    raw = path.read_bytes()
    manifest = dict(size=size, axis=axis, skipped_collisions=skipped, registry_bytes=len(raw),
                    registry_chars=len(raw.decode("utf-8")), sha256=hashlib.sha256(raw).hexdigest())
    del raw
    # Verify the *published* membership and closure, including the other end of the file.
    actual = registry.list_projects(root, strict=True, dialogue_facts=False)
    assert len(actual) == size == len(chats) and {p["chat_id"] for p in actual} == chats
    assert set(_FIXED + _RECENT).issubset(p["id"] for p in actual)
    closed = 0
    for row in actual:
        pid = row["id"]
        assert first.keys() <= row.keys() and row["routing_incarnation"] == f"{row['chat_id']:032x}"
        assert row["chat_id"] == project_chat_id(pid) and row["lifecycle"] == registry.PROJECT_ACTIVE
        assert row["working_dir"] == str(folders / pid)
        assert row.get("last_task_result_id") == (ASKER if pid == WAITING else None)
        expected = pid == WAITING or (pid.startswith("quiet-") and axis == "closed")
        assert (row.get("closed") == _CLOSURE if expected else "closed" not in row)
        assert row.get("closures", 0) == int(expected)
        closed += int(expected)
    assert closed == 1 + (size - BASE if axis == "closed" else 0)
    assert [row["id"] for row in actual[:50]] == list(reversed(_RECENT))[:50]
    del actual
    manifest.update(open=size - closed, closed=closed)

    import_all(root)
    assert ChronicleStore(root).ensure_activated()["kind"] == "activation"
    for chat, marker in MARKERS.items():
        ds.append(root, "chat", dict(chat_id=chat, text=marker, direction="in", source="web", user_id=1,
                                     ts="2023-01-01T00:00:00+00:00", client_message_id=CLIENT_IDS[chat]))
    assert memory_inventory.fill_tail(root, lambda: False)["state"] == "done"
    return manifest, chats


def check_question(snapshot, name):
    assert snapshot["current_questions_complete"] and not snapshot["current_questions_gaps"]
    assert len(snapshot["current_questions"]) == 1
    question, = snapshot["current_questions"]
    expected = dict(task_id=ASKER, quiz_id=QUIZ, quiz_state="expired_terminal", project_id=WAITING,
                    project_name=name, project_chat_id=project_chat_id(WAITING), question="Which format?",
                    options=["Grid", "List"])
    assert expected.items() <= question.items(), question


def check_memory(rooms):
    for chat, marker in MARKERS.items():
        digest = hashlib.sha256(marker.encode()).hexdigest()
        # These web rows have neither a Reply target nor a binding to another room.
        found = {room for room, rows in rooms.items() for _, meta, _ in rows if meta.get("text_sha256") == digest}
        assert found == {str(chat)}, (marker, found)
