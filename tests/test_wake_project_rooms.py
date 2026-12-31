"""A wake's one registry read, physical messages and effective work rooms."""
import json
from pathlib import Path

import pytest

from ouroboros import consciousness_wake as wake, dialogue_store, store, store_bindings
from ouroboros.chat_chain import format_address, row_address
from ouroboros.owner_relay import owner_row_source
from tests._bindings import _traced, heal_bindings, save_bindings
from tests._consciousness_wake_shared import T0, _iso, _write
from tests._dialogue import chat_rows, confirm_first_use


def _registry(root, *rows):
    path = root / "state" / "projects.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"projects": rows}), encoding="utf-8")
    return path


def _observe(root, prior=None):
    return wake.observe_wake(root, since=T0 - 3600, now=T0, boundary=prior)


def _opening(root, task, *, chat=1, source="web", reply=None, parent=""):
    dialogue_store.append(root, "chat", {
        "direction": "in", "chat_id": chat, "source": source, "ingress_accepted": True, "user_id": 1,
        "ts": _iso(T0 - 100), "client_message_id": f"tg:{chat}:{task}" if source == "skill:telegram" else task,
        "text": "Opening " + task, **({"reply_to": reply} if reply else {}),
        **({"task_id": parent} if parent else {})})
    row = chat_rows(root)[-1]
    ref = owner_row_source(row)[0]
    _write(root, task, status="failed", reason_code="provider_unavailable", _is_direct_chat=True,
           ts=_iso(T0 - 90), updated_at=_iso(T0 - 50), chat_id=chat, origin_message_ref=ref,
           metadata={"origin_message_ref": ref, "work_kind": "owner"})
    return format_address(row_address(row))


@pytest.mark.parametrize("case", ["empty", "missing", "lost", "torn", "closed", "open"])
def test_one_physical_read_including_standing_and_opening_failures(tmp_path, monkeypatch, case):
    confirm_first_use(tmp_path)
    path = _registry(tmp_path)
    if case in ("lost", "missing"):
        path.unlink()
        if case == "missing":
            path.with_name("projects.json.committed").unlink(missing_ok=True)
    elif case == "torn":
        path.write_text("[", encoding="utf-8")
    elif case == "closed":
        _registry(tmp_path, {"id": "archive", "chat_id": 2, "closed": {}})
    elif case == "open":
        _registry(tmp_path, {"id": "audit", "chat_id": 777})
    if case in ("torn", "lost", "open"):
        _opening(tmp_path, "one")
        _opening(tmp_path, "two")
    calls, real = [], Path.open

    def counted(file, *a, **kw):
        if file == path:
            calls.append(file)
        return real(file, *a, **kw)

    monkeypatch.setattr(Path, "open", counted)
    observation = _observe(tmp_path)
    assert calls == [path]
    if case in ("torn", "lost"):
        assert sum("opening row of " in gap for gap in observation.gaps) == 2
        assert any("fallen_work unreadable" in gap for gap in observation.gaps)
    elif case == "open":
        assert observation.counts()["interrupted_main_turn"] == 2
    else:
        assert not observation.events and not observation.standing


def test_a_bad_identity_preserves_healthy_facts_but_main_needs_the_whole_primary(tmp_path):
    confirm_first_use(tmp_path)
    healthy = {"id": "audit", "name": "Desk review", "chat_id": 2}
    _registry(tmp_path, healthy, {"id": "broken", "chat_id": False})
    _write(tmp_path, "work", project_id="audit", status="failed", reason_code="provider_unavailable",
           ts=_iso(T0 - 20), updated_at=_iso(T0 - 10))
    address = _opening(tmp_path, "phone", chat=2, source="skill:telegram")
    first = _observe(tmp_path)
    assert "in project Desk review" in first.standing[0].lines[0]
    assert any("opening row of phone unreadable" in gap for gap in first.gaps)
    assert any("incomplete" in gap for gap in first.gaps)
    assert not first.counts().get("interrupted_main_turn")
    message, = (row for row in map(json.loads, first.source_bytes().splitlines()) if row["kind"] == "owner_message")
    assert "Desk review" not in message["line"] and "Opening phone" in message["line"]
    _registry(tmp_path, healthy)
    retry = _observe(tmp_path, first.boundary)
    assert [(kind, offset) for kind, offset, _ in retry.events] == [("interrupted_main_turn", None)]
    assert address in retry.events[0][2]
    assert not _observe(tmp_path, retry.boundary).events


def test_a_missing_primary_with_only_binding_evidence_cannot_prove_main(tmp_path, monkeypatch):
    from ouroboros import project_admission

    calls, check = [], project_admission.could_be_first_registry
    monkeypatch.setattr(project_admission, "could_be_first_registry", lambda root: calls.append(root) or check(root))
    assert not _observe(tmp_path).gaps and calls == [tmp_path]
    save_bindings(tmp_path, {"bindings": {"earlier": {"project_id": "desk", "project_chat_id": 777}}})
    calls.clear()
    assert "fallen_work unreadable: FileNotFoundError" in _observe(tmp_path).gaps
    assert calls == [tmp_path]
    address = _opening(tmp_path, "turn")
    assert not (tmp_path / "state" / "projects.json").exists()
    assert not (tmp_path / "state" / "projects.json.committed").exists()
    calls.clear()
    before = _observe(tmp_path)
    assert "fallen_work unreadable: FileNotFoundError" in before.gaps and calls == [tmp_path]
    assert any("opening row of turn unreadable (FileNotFoundError)" in gap for gap in before.gaps)
    assert not before.counts().get("interrupted_main_turn")
    _registry(tmp_path, {"id": "desk", "chat_id": 777})
    after = _observe(tmp_path, before.boundary)
    assert after.counts()["interrupted_main_turn"] == 1 and address in after.full_text()
    assert calls == [tmp_path]


def test_main_openings_and_reply_targets_need_only_their_own_links(tmp_path, monkeypatch):
    confirm_first_use(tmp_path)
    # The history still has an identity when the Project cannot launch work.
    _registry(tmp_path, {"id": "desk", "chat_id": 777, "closed": {}, "working_dir": []})
    _write(tmp_path, "child", status="running", parent_task_id="root")
    save_bindings(tmp_path, {"bindings": {"root": {"project_id": "desk", "project_chat_id": 777},
                                          "other": None}})
    moved_address = _opening(tmp_path, "bound", parent="child")
    address = _opening(tmp_path, "plain", reply={"work_task_id": "child"})
    monkeypatch.setattr(store_bindings, "projection", lambda *_: pytest.fail("whole map for a Main opening"))
    seen = _observe(tmp_path)
    # Both turns were admitted in Main. Only the second opening still reads there.
    lines = [line for kind, _, line in seen.events if kind == "interrupted_main_turn"]
    assert len(lines) == 2
    assert any("(bound)" in line and "its row does not read in Main" in line and moved_address not in line
               for line in lines)
    assert any("(plain)" in line and address in line for line in lines)
    assert not any("opening row of" in gap for gap in seen.gaps)


def test_a_reply_to_an_unscoped_task_cannot_borrow_a_legacy_main_reservation(tmp_path):
    _registry(tmp_path, {"id": "legacy", "chat_id": 1, "working_dir": []}, {"id": "desk", "chat_id": 777})
    _write(tmp_path, "target", status="running", chat_id=1, _project_scope_none=True)
    save_bindings(tmp_path, {"bindings": {"placed": {"project_id": "legacy", "project_chat_id": 1}}})
    _opening(tmp_path, "unplaced", chat=777, reply={"target_home": "work", "task_id": "target"})
    address = _opening(tmp_path, "bound", chat=777, reply={"address": "task:placed"})
    seen = _observe(tmp_path)
    [line] = [line for kind, _, line in seen.events if kind == "interrupted_main_turn"]
    assert "(bound)" in line and address in line
    assert not any("opening row of" in gap for gap in seen.gaps)


def test_a_short_window_selects_only_the_names_and_slim_bindings_it_uses(tmp_path, monkeypatch):
    from ouroboros import project_admission

    _registry(tmp_path, {"id": "current", "chat_id": 2, "name": "This room", "closed": {}},
              *({"id": f"archive-{i}", "chat_id": 1000 + i, "closed": {}} for i in range(40)))
    _write(tmp_path, "done", status="completed", updated_at=_iso(T0 - 20))
    save_bindings(tmp_path, {"bindings": {
        "other": {"project_id": "archive-1", "project_chat_id": 1001},
        "done": {"project_id": "current", "project_chat_id": 2, "source_text": "Retained opening"}}})
    selected, rows = [], store_bindings.slim_rows_in
    displayed, display = [], project_admission.display_row

    def capture(txn, task_ids):
        ids = set(task_ids)
        captured = rows(txn, ids)
        selected.append((captured.texts, ids))
        return captured

    def name(raw, **kw):
        displayed.append(raw["id"])
        return display(raw, **kw)

    monkeypatch.setattr(store_bindings, "projection", lambda *_: pytest.fail("whole map for closed rooms"))
    monkeypatch.setattr(store_bindings, "slim_rows_in", capture)
    monkeypatch.setattr(project_admission, "display_row", name)
    statements = _traced(monkeypatch)
    first = _observe(tmp_path)
    assert "in project This room" in first.full_text() and "Retained opening" not in first.full_text()
    assert selected == [(False, {"done"})] and set(displayed) <= {"current"}
    selected.clear()
    displayed.clear()
    assert not _observe(tmp_path, first.boundary).events
    assert not selected and not displayed
    assert not any("binding_texts" in sql for sql in statements)


def test_only_rendered_events_select_addresses_including_a_late_bootstrap_announcement(tmp_path, monkeypatch):
    _registry(tmp_path, {"id": "desk", "name": "Desk review", "chat_id": 2, "closed": {}},
              {"id": "unused", "chat_id": 777, "closed": {}}, {"id": "other", "chat_id": 777, "closed": {}})
    _write(tmp_path, "done", status="completed", ts=_iso(T0 - 9000), updated_at=_iso(T0 - 9000),
           project_id="old", wake_summary="My report.")
    save_bindings(tmp_path, {"bindings": {"done": {"project_id": "desk", "project_chat_id": 2}}})
    announcement = {"direction": "system", "type": "task_summary", "task_id": "done",
                    "chat_id": 777, "project_id": "unused", "text": "Announcement", "ts": _iso(T0 - 40)}
    dialogue_store.append(tmp_path, "chat", announcement)
    selected, read = [], store_bindings.slim_rows_in

    def capture(txn, task_ids):
        selected.append(set(task_ids))
        return read(txn, selected[-1])

    monkeypatch.setattr(store_bindings, "slim_rows_in", capture)
    first = _observe(tmp_path)
    (kind, offset, line), = first.events
    assert kind == "task_terminal" and offset is not None and not first.gaps
    assert "in project Desk review" in line and "My report." in line and "unused" not in line
    assert selected == [{"done"}]
    for row in (announcement, {"direction": "out", "text": "Already sent"},
                {"direction": "system", "type": "task_error", "task_id": "runner", "text": "Stopped"},
                {"direction": "in", "source": "skill:telegram", "client_message_id": "tg:55:777:1", "text": "Hello"},
                {**announcement, "summary_kind": "host_task_facts", "task_id": "held", "chat_id": 1,
                 "presence_recovery": {"turn_ref": "held"}}):
        dialogue_store.append(tmp_path, "chat", {"ts": _iso(T0 - 30), "chat_id": 777, **row})
    selected.clear()
    next_wake = _observe(tmp_path, first.boundary)
    assert [kind for kind, _, _ in next_wake.events] == ["task_error", "owner_message", "presence_observation"]
    assert "Telegram [chat_id=777]" in next_wake.events[1][2]
    assert not next_wake.gaps and not selected
    assert not _observe(tmp_path, next_wake.boundary).events


@pytest.mark.parametrize("conflict", [{"id": "other", "chat_id": 777}, {"id": "desk", "chat_id": 2},
                                      {"id": "Bad id", "chat_id": 777}, {"id": "desk", "chat_id": False}])
def test_a_conflicted_physical_room_never_asks_a_place_for_its_name(tmp_path, monkeypatch, conflict):
    _registry(tmp_path, {"id": "desk", "name": "Private name", "chat_id": 777}, conflict)
    dialogue_store.append(tmp_path, "chat", {"direction": "system", "chat_id": 777, "text": "Host notice",
                          "ts": _iso(T0 - 10)})
    monkeypatch.setattr(dialogue_store, "latest_inbound_transport", lambda *_: pytest.fail("looked up a Place"))
    seen = _observe(tmp_path)
    [(kind, _, line)] = seen.events
    assert kind == "host_notice" and "Ambiguous room [chat_id=777]" in line
    assert "Private name" not in line and "project names incomplete: ambiguous reservation" in seen.gaps


def test_a_damaged_binding_defers_only_its_own_terminal(tmp_path):
    _registry(tmp_path, {"id": "desk", "chat_id": 777, "name": "Desk review"})
    for task in ("missing", "known"):
        _write(tmp_path, task, status="completed", project_id="stale", updated_at=_iso(T0 - 10),
               owner_quiz={"q": {"state": "closed", "closed_at": _iso(T0 - 5)}})
    good = {"project_id": "desk", "project_chat_id": 777}
    save_bindings(tmp_path, {"bindings": {"missing": None, "known": good}})
    seen = _observe(tmp_path)
    assert "stale" not in seen.full_text() and "Desk review" in seen.full_text()
    assert any("project binding of missing unreadable" in gap for gap in seen.gaps)
    assert seen.counts()["card_state"] == 2
    save_bindings(tmp_path, {"bindings": {"missing": good, "known": good}})
    retry = _observe(tmp_path, seen.boundary)
    (kind, _, line), = retry.events
    assert kind == "task_terminal" and "missing" in line and "Desk review" in line
    assert not _observe(tmp_path, retry.boundary).events


def test_binding_outage_never_reuses_the_display_cache_or_the_results_old_room(tmp_path):
    _registry(tmp_path, {"id": "desk", "chat_id": 2, "name": "Desk review"})
    _write(tmp_path, "work", status="completed", project_id="old", updated_at=_iso(T0 - 10))
    save_bindings(tmp_path, {"bindings": {"work": {"project_id": "desk", "project_chat_id": 2}}})
    held = store_bindings.projection(tmp_path)
    with store.open_store(tmp_path, write=True) as txn:
        txn.set_meta(store_bindings.IMPORT, {"state": "failed", "error": "unreadable"})
    assert store_bindings.last_known(tmp_path) is held
    first = _observe(tmp_path)
    assert "in project old" not in first.full_text() and "Desk review" not in first.full_text()
    assert any("project binding of work unreadable" in gap for gap in first.gaps)
    heal_bindings(tmp_path)
    assert "Desk review" in _observe(tmp_path, first.boundary).full_text()


@pytest.mark.parametrize("handoff", [False, True])
def test_pending_binding_import_withholds_standing_and_retries_the_terminal(tmp_path, handoff):
    _registry(tmp_path, {"id": "old", "chat_id": 2, "name": "Before"},
              {"id": "desk", "chat_id": 777, "name": "Desk review"})
    _write(tmp_path, "prior", status="failed", project_id="old", ts=_iso(T0 - 90), updated_at=_iso(T0 - 80))
    legacy = store_bindings.legacy_path(tmp_path)
    data = {"_schema_version": 1, "bindings": {}}
    if handoff:  # A previous import already committed. The older body gets a nonempty export.
        data["bindings"]["prior"] = {"project_id": "old", "project_chat_id": 2}
        legacy.write_text(json.dumps(data), encoding="utf-8")
        assert store_bindings.import_legacy(tmp_path)["inserted"] == 1
    first = _observe(tmp_path)  # warm the map before the file changes without advancing SQLite's revision
    assert "task prior" in first.standing[0].lines[0]
    _write(tmp_path, "moved", status="failed", project_id="old", ts=_iso(T0 - 60), updated_at=_iso(T0 - 50),
           wake_summary="Known result")
    dialogue_store.append(tmp_path, "chat", {"direction": "system", "type": "task_summary", "task_id": "hint",
                          "chat_id": 1, "project_id": "old", "text": "Done", "ts": _iso(T0 - 10)})
    if handoff:
        assert store_bindings.export_for_older_body(tmp_path)["status"] == "completed"
    data["bindings"]["moved"] = {"project_id": "desk", "project_chat_id": 777, "source_text": "Opening"}
    legacy.write_text(json.dumps(data), encoding="utf-8")

    pending = wake.observe_wake(tmp_path, boundary=first.boundary, since=T0 - 3600, now=T0, safety_mask=str)
    assert not pending.standing and "fallen_work unreadable: StoreMigrating" in pending.gaps
    assert "Known result" in pending.full_text() and "Before" not in pending.full_text()
    assert 'unverified project in announcement: "old"' in pending.full_text()
    assert [row["origin"]["project"] for kind, row in pending.safety_rows if kind == "task_terminal"] == [
        "room unknown", "room unknown"]

    with store.importing(tmp_path):
        with store.service_thread():
            assert store_bindings.import_legacy(tmp_path)["inserted"] == 1
        publishing = _observe(tmp_path, pending.boundary)  # file gone, store still being handed over
        assert not publishing.standing and "Desk review" not in publishing.full_text()
    restored = _observe(tmp_path, publishing.boundary)
    (kind, _, line), = restored.events
    assert kind == "task_terminal" and "task moved" in line and "in project Desk review" in line
    moved, prior = restored.standing[0].lines
    assert "task moved" in moved and "in project Desk review" in moved
    assert "task prior" in prior and "in project Before" in prior
    assert not _observe(tmp_path, restored.boundary).events


@pytest.mark.parametrize("race_again", [False, True])
def test_a_move_during_the_first_wake_has_one_room_and_one_terminal(tmp_path, monkeypatch, race_again):
    _registry(tmp_path, {"id": "desk", "chat_id": 777, "name": "Desk review"})
    _opening(tmp_path, "turn")
    moved = {"turn": {"project_id": "desk", "project_chat_id": 777, "placement_admission": {"project_id": "desk"}}}
    reads, read = [], store_bindings.projection
    addressed, borrow = [], store_bindings.slim_rows_in

    def moving(root):
        rows = read(root)
        reads.append(rows)
        if len(reads) == 1:
            save_bindings(root, {"bindings": moved})
        elif race_again:
            save_bindings(root, {"bindings": {**moved, "other": {"project_id": "elsewhere"}}})
        return rows

    def capture(txn, task_ids):
        addressed.append(set(task_ids))
        return borrow(txn, addressed[-1])

    with monkeypatch.context() as patch:
        patch.setattr(store_bindings, "projection", moving)
        patch.setattr(store_bindings, "slim_rows_in", capture)
        seen = wake.observe_wake(tmp_path, since=T0 - 3600, now=T0, boundary=None, safety_mask=str)
    assert len(reads) == 2 and addressed == ([{"turn"}] if race_again else [])
    assert [kind for kind, _, _ in seen.events] == ["owner_message", "interrupted_project_turn"]
    assert '(turn) in "Desk review"' in seen.events[-1][2]
    assert seen.safety_rows[1][1]["origin"]["project"] == "room 777"
    if race_again:
        assert "fallen_work unreadable: StoreBusy" in seen.gaps and not seen.standing
    else:
        assert not seen.gaps and "line above" in seen.standing[0].lines[0]
        assert "in project room 777," in seen.safety_rows[-1][1]["text"]
    stable = _observe(tmp_path)
    assert seen.events == stable.events and seen.boundary == stable.boundary
    again = _observe(tmp_path, seen.boundary)
    assert not again.events and not again.gaps
    assert "in project Desk review," in again.standing[0].lines[0] and "line above" not in again.full_text()


def test_a_chat_only_announcement_keeps_the_project_it_records(tmp_path):
    _registry(tmp_path, {"id": "desk", "chat_id": 777, "name": "Desk review"})
    dialogue_store.append(tmp_path, "chat", {"direction": "system", "type": "task_summary", "task_id": "prior",
                          "chat_id": 1, "project_id": "desk", "text": "Done", "ts": _iso(T0 - 10)})
    seen = wake.observe_wake(tmp_path, since=T0 - 100, now=T0, boundary=None, safety_mask=str)
    assert "in project Desk review" in seen.full_text()
    assert seen.safety_rows[0][1]["origin"] == {"room": 1, "project": "room 777"}


def test_only_a_proven_missing_result_can_take_its_project_from_chat(tmp_path, monkeypatch):
    from ouroboros import store_import

    _registry(tmp_path, {"id": "desk", "chat_id": 777, "name": "Desk review", "closed": {}})
    _write(tmp_path, "broken", status="running")
    with store.open_store(tmp_path, write=True) as txn:
        txn.conn.execute("DELETE FROM task_bodies WHERE task_id='broken'")
        txn.set_meta(store_import.OCCUPIED, {"refused": "task_id_mismatch"})
    for tid in ("broken", "refused", "absent"):
        dialogue_store.append(tmp_path, "chat", {"direction": "system", "type": "task_summary", "task_id": tid,
                              "chat_id": 1, "project_id": "desk", "ts": _iso(T0 - 10), "outcome": "Done"})
    statements = _traced(monkeypatch)
    seen = wake.observe_wake(tmp_path, since=T0 - 100, now=T0, boundary=None, safety_mask=str)
    assert [r["origin"]["project"] for _, r in seen.safety_rows] == ["room unknown", "room unknown", "room 777"]
    assert seen.full_text().count('unverified project in announcement: "desk"') == 2
    assert seen.full_text().count("in project Desk review") == 1
    assert all(any(tid in gap for gap in seen.gaps) for tid in ("broken", "refused"))
    assert sum("'occupied'" in sql for sql in statements) == 1
    statements.clear()
    _observe(tmp_path, seen.boundary)
    assert not any("'occupied'" in sql for sql in statements)
    with store.open_store(tmp_path, write=True) as txn:
        txn.conn.execute("UPDATE meta SET value='{' WHERE key=?", (store_import.OCCUPIED,))
    unknown = wake.observe_wake(tmp_path, since=T0 - 100, now=T0, boundary=None, safety_mask=str)
    assert any("task identity check unreadable" in gap for gap in unknown.gaps)
    assert [r["origin"]["project"] for _, r in unknown.safety_rows] == ["room unknown"] * 3
