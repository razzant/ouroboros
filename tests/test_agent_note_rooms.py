"""An agent note's room, retry key and return address, on fictional Projects with no network or live installation.

The sibling tests/test_agent_note_authorship.py owns the author reading; tests/test_agent_note_routing.py where a note
goes once the bridge hands it over; tests/test_agent_notes.py the receipt.
"""
from __future__ import annotations

import json
import pathlib

import pytest

from ouroboros import cli, dialogue_store, project_facts, project_folders
from ouroboros.gateway import agent_note
from ouroboros.projects_registry import create_project, update_project
from supervisor import message_bus

NOTE = {"text": "The comparison is ready.", "author": {"kind": "agent", "label": "Codex (0a1b2c3d)"}}


def _projects(tmp_path):
    drive = tmp_path / "data"
    drive.mkdir()
    work = tmp_path / "work"
    for folder in ("repo/sub/deep", "repo-two", "shared", "other"):
        (work / folder).mkdir(parents=True)
    rooms = {
        "repo": create_project(drive, "repo", name="Repo", working_dir=str(work / "repo")),
        "sub": create_project(drive, "sub", name="Sub", working_dir=str(work / "repo" / "sub")),
        "two": create_project(drive, "two", name="Two", working_dir=str(work / "repo-two")),
        "shared-a": create_project(drive, "shared-a", working_dir=str(work / "shared")),
        "shared-b": create_project(drive, "shared-b", working_dir=str(work / "shared")),
        "loose": create_project(drive, "loose", name="No folder"),
    }
    return drive, work, rooms


def _bridge(tmp_path, monkeypatch, drive):
    monkeypatch.setattr(message_bus, "DATA_DIR", drive)
    bridge = message_bus.LocalChatBridge()
    bridge._broadcast_fn = lambda frame: None
    return bridge


def test_note_request_checks_targets_key_and_origin(tmp_path):
    agent_note.note_request({**NOTE, "workspace_path": str(tmp_path), "idempotency_key": "peer-reply:dag-1",
                             "origin": {"program": "codex", "session_id": "0a1b", "hop": "1"}})
    for extra in ({"project_id": "a", "chat_id": 5}, {"chat_id": "5"}, {"chat_id": 0}, {"project_id": " "},
                  {"workspace_path": "relative/dir"}, {"idempotency_key": "has space"}, {"idempotency_key": "x" * 129},
                  {"origin": {"program": 1}}, {"origin": {"unknown": "x"}}, {"origin": {"hop": "123"}},
                  {"origin": {"hop": ""}}, {"origin": {"hop": "ab"}}, {"origin": {"hop": "-1"}},
                  {"origin": {"hop": "\u0663"}}, {"workspace_path": f"{tmp_path}\0b"},
                  {"origin": "codex"}, {"cmd": "words"}):
        with pytest.raises(ValueError):
            agent_note.note_request({**NOTE, **extra})


def test_workspace_resolves_to_the_deepest_project_on_whole_components(tmp_path):
    drive, work, rooms = _projects(tmp_path)
    find = lambda path: project_facts.open_project_for_folder(drive, str(path))  # noqa: E731
    exact = find(work / "repo")
    assert exact["status"] == "exact" and exact["project"]["id"] == "repo"
    deeper = find(work / "repo" / "sub" / "deep")
    assert deeper["status"] == "ancestor" and deeper["project"]["id"] == "sub"
    assert find(work / "repo-two")["project"]["id"] == "two"  # "repo" is no prefix of "repo-two"
    tie = find(work / "shared")
    assert tie["status"] == "ambiguous" and tie["project"] is None
    assert sorted(c["project_id"] for c in tie["candidates"]) == ["shared-a", "shared-b"]
    assert find(work / "other")["status"] == "no_match"
    update_project(drive, "sub", closed={"at": "2026-12-11T00:00:00Z", "by": "owner", "note": "done"})
    assert find(work / "repo" / "sub" / "deep")["project"]["id"] == "repo"  # a closed room is no landing place
    with pytest.raises(ValueError):
        find("relative")


def test_note_and_terminal_use_one_registry_read_each_without_room_activity_or_bindings(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from ouroboros import project_admission, store_bindings

    drive, work, rooms = _projects(tmp_path)
    closed = {"at": "2026-12-11T00:00:00Z", "by": "owner", "note": "done"}
    update_project(drive, "sub", closed=closed)
    rooms["two"] = update_project(drive, "two", working_dir=str(work / "other"), closed=closed)
    read = Mock(wraps=project_admission.read_document)
    monkeypatch.setattr(project_admission, "read_document", read)

    def unexpected(*args, **kwargs):
        pytest.fail("an intact Project registry alone answers a folder query")

    monkeypatch.setattr(dialogue_store, "transaction", unexpected)
    monkeypatch.setattr(store_bindings, "projection", unexpected)
    monkeypatch.setattr(store_bindings, "evidence", unexpected)
    path = str(work / "shared")
    assert agent_note._resolve_target(drive, {"workspace_path": path}) == (1, None, {
        "resolved": "main_ambiguous", "candidates": [
            {"project_id": pid, "name": pid, "chat_id": rooms[pid]["chat_id"], "working_dir": path}
            for pid in ("shared-a", "shared-b")]})
    read.assert_called_once()

    def lookup(folder):
        read.reset_mock()
        result = project_folders.resolve_folder(drive, str(folder))
        read.assert_called_once()
        return result

    def match(status, *ids):
        return {"status": status, "candidates": [
            {key: rooms[pid][key] for key in ("id", "name", "chat_id", "working_dir", "routing_generation")}
            for pid in ids]}

    assert lookup(path) == {"found": match("ambiguous", "shared-a", "shared-b"), "closed_match": None,
                            "complete": True}
    assert lookup(work / "repo" / "sub") == {"found": match("ancestor", "repo"), "closed_match": None,
                                             "complete": True}
    assert lookup(work / "other") == {"found": match("no_match"), "closed_match": match("exact", "two"),
                                      "complete": True}
    assert lookup(work / "repo-two") == {"found": match("no_match"), "closed_match": match("no_match"),
                                         "complete": True}


def test_redirected_folder_joins_the_nearest_tie_in_both_readers(tmp_path):
    drive, work, _ = _projects(tmp_path)
    path, other = work / "repo" / "sub", work / "repo-two"
    assert project_folders.resolve_folder(drive, str(path))["found"]["status"] == "exact"
    other.rmdir()
    try:
        other.symlink_to(path, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"directory symlinks unavailable: {exc}")
    note = project_facts.open_project_for_folder(drive, str(path))
    terminal = project_folders.resolve_folder(drive, str(path))["found"]
    assert note["status"] == terminal["status"] == "ambiguous"
    assert [row["project_id"] for row in note["candidates"]] == ["sub", "two"]
    assert [row["id"] for row in terminal["candidates"]] == ["sub", "two"]


def test_ascent_through_unsearchable_directory_is_not_a_match(tmp_path, monkeypatch):
    import os

    if os.name != "posix":
        pytest.skip("POSIX parent traversal")
    drive, work, _ = _projects(tmp_path.resolve())
    denied = work / "closed"
    denied.mkdir()
    read = pathlib.Path.lstat

    def inspect(path):
        if path == denied / "..":
            raise PermissionError("cannot ascend")
        return read(path)

    monkeypatch.setattr(pathlib.Path, "lstat", inspect)
    path = denied / ".." / "repo"
    with pytest.raises(agent_note.NoteTargetError) as error:
        agent_note._resolve_target(drive, {"workspace_path": str(path)})
    assert error.value.status == 503


def test_missing_ascent_joins_a_tie_but_a_file_cannot_be_traversed(tmp_path):
    import os

    if os.name != "posix":
        pytest.skip("POSIX resolves parent components during traversal")
    drive, work, _ = _projects(tmp_path)
    gap, repo = work / "gone", work / "repo"
    indirect = gap / ".." / "repo"
    update_project(drive, "two", working_dir=str(indirect))

    for path in (repo, indirect):
        note = project_facts.open_project_for_folder(drive, str(path))
        terminal = project_folders.resolve_folder(drive, str(path))["found"]
        assert note["status"] == terminal["status"] == "ambiguous"
        assert [row["id"] for row in terminal["candidates"]] == ["repo", "two"]

    gap.touch()
    assert agent_note._resolve_target(drive, {"workspace_path": str(repo)})[1] == "repo"
    assert project_folders.resolve_folder(drive, str(repo))["found"]["status"] == "exact"
    for path in (gap, gap / "child", indirect):
        for lookup in (project_folders.resolve_folder, project_facts.open_project_for_folder):
            with pytest.raises(project_folders.NotAFolder):
                lookup(drive, str(path))
        with pytest.raises(agent_note.NoteTargetError) as refused:
            agent_note._resolve_target(drive, {"workspace_path": str(path)})
        assert (refused.value.status, refused.value.reason_code) == (400, "workspace_unusable")

    gap.unlink()
    loop = work / "loop"
    update_project(drive, "two", working_dir=str(gap / ".." / "loop" / ".." / "repo"))
    loop.symlink_to(loop)
    with pytest.raises(agent_note.NoteTargetError) as unknown:
        agent_note._resolve_target(drive, {"workspace_path": str(repo)})
    assert unknown.value.status == 503


def test_stale_registration_below_a_file_does_not_block_other_rooms(tmp_path):
    drive, work, _ = _projects(tmp_path)
    parent = work / "repo"
    parent.rename(work / "moved")
    parent.touch()  # the registered repo/sub now fails with ENOTDIR
    path = str(work / "repo-two")
    assert agent_note._resolve_target(drive, {"workspace_path": path})[1] == "two"
    assert [row["id"] for row in project_folders.resolve_folder(drive, path)["found"]["candidates"]] == ["two"]

    closed = {"at": "2026-12-11T00:00:00Z", "by": "owner", "note": "done"}
    for pid in ("sub", "two"):
        update_project(drive, pid, closed=closed)
    result = project_folders.resolve_folder(drive, path)
    assert result["found"]["status"] == "no_match"
    assert [row["id"] for row in result["closed_match"]["candidates"]] == ["two"]


@pytest.mark.parametrize("gap", ["parent", "neighbour", "link-loop"])
def test_unknown_folder_identity_cannot_redirect_or_save_a_note(tmp_path, monkeypatch, gap):
    """An unreadable parent can hide the nearest room. A neighbouring registration can be an alias."""
    import os

    drive, work, _ = _projects(tmp_path.resolve())
    bridge = _bridge(tmp_path, monkeypatch, drive)
    target = work / "repo" / "sub" / "deep" / "child"
    target.mkdir()
    neighbour = work / "repo-two"
    if gap == "link-loop":
        neighbour.rmdir()
        try:
            neighbour.symlink_to(neighbour, target_is_directory=True)
        except OSError as exc:
            pytest.skip(f"directory symlinks unavailable: {exc}")
    else:
        blocked = target.parent if gap == "parent" else neighbour
        stat = os.stat

        def denied(path, *args, **kwargs):
            if str(path) == str(blocked):
                raise PermissionError("identity unavailable")
            return stat(path, *args, **kwargs)

        monkeypatch.setattr(os, "stat", denied)
    paths = (target,) if gap == "parent" else (target, work / "other")
    for path in paths:
        body = {**NOTE, "workspace_path": str(path), "idempotency_key": "note-gap"}
        with pytest.raises(agent_note.NoteTargetError) as unread:
            agent_note._accept_routed(bridge, drive, *agent_note.note_request(body), body)
        assert (unread.value.status, unread.value.reason_code) == (503, "projects_unreadable")
    assert _rooms_holding(drive, "agent-note:note-gap") == []


def test_folder_candidates_distinguish_first_use_from_a_registry_without_active_folders(tmp_path):
    query = project_folders.FolderQuery(str(tmp_path), include_closed=True)
    assert project_folders.folder_candidates(tmp_path, query) == ([], False)
    registry = tmp_path / "state" / "projects.json"
    registry.parent.mkdir(exist_ok=True)
    retired = [{"id": state, "lifecycle": state, "working_dir": query.path} for state in ("deleting", "tombstoned")]
    registry.write_text(json.dumps({"projects": [*retired, {"id": "loose"}]}), encoding="utf-8")
    assert project_folders.folder_candidates(tmp_path, query) == ([], True)


def test_one_folder_spelled_two_ways_is_one_place_and_a_folder_that_is_gone_is_read_by_its_name(tmp_path):
    """Where letter case is ignored (macOS, Windows), an agent working through another spelling of a Project's folder
    reaches that Project's room, and two rooms on one folder stay a tie; a folder that no longer exists is still
    matched by its name."""
    drive, work, _ = _projects(tmp_path)
    find = lambda path: project_facts.open_project_for_folder(drive, str(path))  # noqa: E731
    (work / "gone").mkdir()
    create_project(drive, "gone", working_dir=str(work / "gone"))
    (work / "gone").rmdir()
    assert find(work / "gone" / "later")["project"]["id"] == "gone"
    if not (work / "REPO").exists():
        pytest.skip("this filesystem tells letter case apart, so those spellings are two folders")
    deeper = find(work / "REPO" / "SUB" / "deep")
    assert deeper["status"] == "ancestor" and deeper["project"]["id"] == "sub"
    assert find(work / "Repo")["status"] == "exact"
    create_project(drive, "sub-again", working_dir=str(work / "Repo" / "SUB"))
    assert find(work / "repo" / "sub" / "deep")["status"] == "ambiguous"


def test_explicit_targets_refuse_unknown_and_closed_rooms(tmp_path):
    drive, work, rooms = _projects(tmp_path)
    resolve = lambda body: agent_note._resolve_target(drive, body)  # noqa: E731
    assert resolve({}) == (1, None, {"resolved": "main_default"})
    assert resolve({"chat_id": 1}) == (1, None, {"resolved": "explicit_chat"})
    assert resolve({"project_id": "repo"})[:2] == (rooms["repo"]["chat_id"], "repo")
    assert resolve({"chat_id": rooms["two"]["chat_id"]})[:2] == (rooms["two"]["chat_id"], "two")
    assert resolve({"workspace_path": str(work / "other")}) == (1, None, {"resolved": "main_no_match"})
    chat, project, routing = resolve({"workspace_path": str(work / "shared")})
    assert (chat, project, routing["resolved"]) == (1, None, "main_ambiguous") and len(routing["candidates"]) == 2
    for spelled in ("nowhere", "shared/a", "Repo"):  # the last two would clean into a room nobody named
        with pytest.raises(agent_note.NoteTargetError) as missing:
            resolve({"project_id": spelled})
        assert missing.value.status == 404 and missing.value.reason_code == "project_not_found"
    update_project(drive, "two", closed={"at": "2026-12-11T00:00:00Z", "by": "owner", "note": "done"})
    for body in ({"project_id": "two"}, {"chat_id": rooms["two"]["chat_id"]}):
        with pytest.raises(agent_note.NoteTargetError) as closed:
            resolve(body)
        assert closed.value.status == 409 and closed.value.reason_code == "project_closed"


def test_a_work_request_keeps_the_exact_folder_where_a_note_takes_the_closest_open_one(tmp_path):
    from ouroboros.project_admission import project_scope_admission

    drive, work, _ = _projects(tmp_path)
    deep = str(work / "repo" / "sub" / "deep")
    assert project_facts.open_project_for_folder(drive, deep)["project"]["id"] == "sub"
    own = project_scope_admission(drive, workspace_root=deep)  # /api/tasks: no Project above adopts this work
    assert own["project_id"].startswith("proj_") and own["workspace_claims"]["owners"] == []
    assert project_scope_admission(drive, workspace_root=str(work / "repo" / "sub"))["project_id"] == "sub"


@pytest.mark.parametrize("damage", ["registry_lost", "one_row_malformed"])
def test_projects_that_cannot_be_read_refuse_a_note_and_never_send_it_to_main(tmp_path, monkeypatch, damage):
    drive, work, rooms = _projects(tmp_path)
    bridge = _bridge(tmp_path, monkeypatch, drive)
    registry = drive / "state" / "projects.json"
    targets = [{"workspace_path": str(work / "other")}]
    if damage == "registry_lost":
        registry.unlink()
        targets += [{"project_id": "two"}, {"chat_id": rooms["two"]["chat_id"]}]
    else:  # this folder may belong to the very row that cannot be read
        saved = json.loads(registry.read_text(encoding="utf-8"))
        next(row for row in saved["projects"] if row["id"] == "loose")["working_dir"] = 7
        registry.write_text(json.dumps(saved), encoding="utf-8")
        assert agent_note._resolve_target(drive, {"project_id": "two"})[1] == "two"  # a healthy named room answers
    with pytest.raises(FileNotFoundError if damage == "registry_lost" else ValueError):
        project_folders.resolve_folder(drive, str(work / "repo"))
    for target in targets:
        body = {**NOTE, **target, "idempotency_key": "note-unread"}
        text, author = agent_note.note_request(body)
        with pytest.raises(agent_note.NoteTargetError) as unread:
            agent_note._accept_routed(bridge, drive, text, author, body)
        assert (unread.value.status, unread.value.reason_code) == (503, "projects_unreadable")
    assert _rooms_holding(drive, "agent-note:note-unread") == []  # nothing saved: the same key may be sent again


def test_every_refusal_of_a_note_is_a_declared_answer_of_its_endpoint():
    from ouroboros.gateway.endpoint_index import HTTP_SHAPES

    shapes = {code: shape for part in HTTP_SHAPES["POST /api/command"].responses.split()
              for codes, shape in [part.split(":")] for code in codes.split(",")}
    assert all("CommandRefusal" in shapes[code] for code in ("400", "404", "409", "503"))
    assert "AgentNoteResponse" in shapes["200"]


def test_note_lands_in_the_project_room_with_its_return_address_and_one_retry(tmp_path, monkeypatch):
    from ouroboros.dialogue_provenance import agent_note_text, owner_speech, row_author

    drive, work, rooms = _projects(tmp_path)
    bridge = _bridge(tmp_path, monkeypatch, drive)
    origin = {"program": "codex", "session_id": "0a1b2c3d-0000", "correlation_id": "dag-0123456789ab",
              "workspace_path": str(work / "repo" / "sub" / "deep"), "hop": "1"}
    body = {**NOTE, "workspace_path": origin["workspace_path"], "idempotency_key": "peer-reply:dag-0123456789ab",
            "origin": origin}
    text, author = agent_note.note_request(body)
    row, rejoined, chat, project, routing = agent_note._accept_routed(bridge, drive, text, author, body)
    assert (chat, project, routing, rejoined) == (rooms["sub"]["chat_id"], "sub", {"resolved": "workspace_ancestor"},
                                                  False)
    assert row["chat_id"] == chat and row["agent_note_origin"] == origin and "agent_note_routing" not in row
    assert agent_note_text(row) == NOTE["text"] and not owner_speech(row, row_author(row))
    from ouroboros.dialogue_provenance import dialogue_text
    read_back = dialogue_text(row)  # the history reader sees the claim as data, not as the note's words
    assert read_back.startswith(NOTE["text"]) and "return address the sender declared, not verified" in read_back
    assert '"session_id": "0a1b2c3d-0000"' in read_back
    from ouroboros.gateway.history import _collect_chat_rows
    shown, _ = _collect_chat_rows(drive / "logs" / "chat.jsonl", drive / "archive", 30, lambda *_: True, {},
                                  selected_entries=[row])
    assert [r.get("agent_note_origin") for r in shown] == [origin] and shown[0]["text"] == NOTE["text"]
    again, rejoined, *_ = agent_note._accept_routed(bridge, drive, text, author, body)
    assert rejoined is True and again["client_message_id"] == row["client_message_id"] == "agent-note:" + body[
        "idempotency_key"]


def test_unresolved_folder_note_keeps_its_candidates_in_main(tmp_path, monkeypatch):
    drive, work, _ = _projects(tmp_path)
    bridge = _bridge(tmp_path, monkeypatch, drive)
    body = {**NOTE, "workspace_path": str(work / "shared")}
    text, author = agent_note.note_request(body)
    row, _, chat, project, routing = agent_note._accept_routed(bridge, drive, text, author, body)
    assert (chat, project) == (1, None) and row["chat_id"] == 1
    assert row["agent_note_routing"]["resolved"] == "main_ambiguous" and "agent_note_origin" not in row
    from ouroboros.dialogue_provenance import agent_note_heading, dialogue_text
    from ouroboros.server_owner_routing import _agent_note

    assert "these open Projects tie for its folder: " in dialogue_text(row) and "shared-a" in dialogue_text(row)
    note = _agent_note({"declared_author": author, "task_metadata": {"agent_note_routing": row["agent_note_routing"]}}, {})
    heading = agent_note_heading(author, origin=note["origin"])  # the reader learns why it is in Main
    assert "these open Projects tie for its folder: " in heading
    assert "shared-a (shared-a)" in heading and "shared-b (shared-b)" in heading
    assert "_tied" not in heading and "return address" not in heading  # the host's tie is no sender claim


def test_a_keyed_retry_keeps_its_row_after_the_project_closes_and_never_changes_origin(tmp_path, monkeypatch):
    drive, work, rooms = _projects(tmp_path)
    bridge = _bridge(tmp_path, monkeypatch, drive)
    origin = {"program": "codex", "session_id": "0a1b", "correlation_id": "dag-0123456789ab", "hop": "1"}
    body = {**NOTE, "project_id": "two", "idempotency_key": "peer-reply:dag-0123456789ab", "origin": origin}
    text, author = agent_note.note_request(body)
    row, *_ = agent_note._accept_routed(bridge, drive, text, author, body)
    with pytest.raises(agent_note.NoteTargetError) as other:  # nothing is written
        agent_note._accept_routed(bridge, drive, text, author, {**body, "origin": {**origin, "hop": "2"}})
    assert (other.value.status, other.value.reason_code) == (409, "idempotency_conflict")
    update_project(drive, "two", closed={"at": "2026-12-11T00:00:00Z", "by": "owner", "note": "done"})
    again, rejoined, chat, project, routing = agent_note._accept_routed(bridge, drive, text, author, body)
    assert rejoined is True and again["client_message_id"] == row["client_message_id"]
    assert (chat, project, routing) == (rooms["two"]["chat_id"], "two", {"resolved": "rejoined"})
    with pytest.raises(agent_note.NoteTargetError) as closed:  # a new note to the closed room is still refused
        agent_note._accept_routed(bridge, drive, text, author, {**body, "idempotency_key": "peer-reply:dag-0000000000ff"})
    assert closed.value.status == 409


@pytest.mark.parametrize("change", ["close", "deeper", "main_then_project"])
def test_a_keyed_folder_note_stays_pinned_to_its_first_room_across_registry_changes(tmp_path, monkeypatch, change):
    drive, work, rooms = _projects(tmp_path)
    bridge = _bridge(tmp_path, monkeypatch, drive)
    origin = {"program": "cursor", "session_id": "0a1b", "correlation_id": "dag-00000000000a", "hop": "1"}
    folder = work / ("other" if change == "main_then_project" else "repo" / pathlib.Path("sub/deep"))
    body = {**NOTE, "workspace_path": str(folder), "idempotency_key": "note-1", "origin": origin}
    text, author = agent_note.note_request(body)
    row, _, first_chat, *_ = agent_note._accept_routed(bridge, drive, text, author, body)
    if change == "close":
        update_project(drive, "sub", closed={"at": "2026-12-11T00:00:00Z", "by": "owner", "note": "done"})
    elif change == "deeper":
        create_project(drive, "deep", name="Deep", working_dir=str(work / "repo" / "sub" / "deep"))
    else:
        create_project(drive, "other", name="Other", working_dir=str(work / "other"))
    again, rejoined, chat, *_ = agent_note._accept_routed(bridge, drive, text, author, body)
    assert rejoined is True and chat == first_chat and again["client_message_id"] == row["client_message_id"]
    with pytest.raises(agent_note.NoteTargetError) as other:  # another origin under the key: a conflict, no new row
        agent_note._accept_routed(bridge, drive, text, author, {**body, "origin": {**origin, "hop": "2"}})
    assert other.value.reason_code == "idempotency_conflict"


def _rooms_holding(drive, message_id):
    return [found.row["chat_id"] for found in dialogue_store.rows_by_client_id(drive, message_id)]


def test_a_keyed_retry_rejoins_through_the_ingress_after_a_folder_rebind_and_refuses_other_words(tmp_path, monkeypatch):
    drive, work, rooms = _projects(tmp_path)
    bridge = _bridge(tmp_path, monkeypatch, drive)
    origin = {"program": "codex", "session_id": "0a1b", "correlation_id": "dag-00000000000b", "hop": "1"}
    body = {**NOTE, "workspace_path": str(work / "repo" / "sub" / "deep"), "idempotency_key": "note-rebind",
            "origin": origin}
    text, author = agent_note.note_request(body)
    row, _, first_chat, *_ = agent_note._accept_routed(bridge, drive, text, author, body)
    assert first_chat == rooms["sub"]["chat_id"]
    update_project(drive, "sub", working_dir=str(work / "other"))  # the folder now leads to "repo" alone
    again, deduped, chat, project, routing = agent_note._accept_routed(bridge, drive, text, author, body)
    assert (deduped, chat, project, routing) == (True, first_chat, "sub", {"resolved": "rejoined"})
    assert again["client_message_id"] == row["client_message_id"]
    assert _rooms_holding(drive, row["client_message_id"]) == [first_chat]
    changed = {**body, "text": "Another result."}
    with pytest.raises(agent_note.NoteTargetError) as words:  # other words under the key: no second row
        agent_note._accept_routed(bridge, drive, agent_note.note_request(changed)[0], author, changed)
    assert (words.value.status, words.value.reason_code) == (409, "idempotency_conflict")
    other_author = agent_note.note_request({**body, "author": {"kind": "agent", "label": "Cursor (9f8e7d6c)"}})[1]
    with pytest.raises(agent_note.NoteTargetError) as who:
        agent_note._accept_routed(bridge, drive, text, other_author, body)
    assert who.value.reason_code == "idempotency_conflict"
    assert _rooms_holding(drive, row["client_message_id"]) == [first_chat]


def test_a_keyed_retry_repeats_its_words_and_its_label_character_for_character(tmp_path, monkeypatch):
    drive, _, rooms = _projects(tmp_path)
    bridge = _bridge(tmp_path, monkeypatch, drive)

    def send(body):
        return agent_note._accept_routed(bridge, drive, *agent_note.note_request(body), body)

    def refused(body):
        with pytest.raises(agent_note.NoteTargetError) as conflict:
            send(body)
        return conflict.value.status, conflict.value.reason_code

    plain, spelled = NOTE["author"]["label"], "Codex\n (0a1b2c3d) "  # both are shown as the plain one
    for key, label, other in (("note-plain", plain, spelled), ("note-spelled", spelled, plain)):
        body = {**NOTE, "project_id": "two", "idempotency_key": key, "author": {"kind": "agent", "label": label}}
        row, rejoined, *_ = send(body)
        assert rejoined is False and row["declared_author"]["label"] == plain and plain in row["sender_label"]
        assert ("agent_note_label_sha256" in row) is (label != plain)
        assert json.dumps(spelled)[1:-1] not in json.dumps(row)  # the row keeps the clean label and a digest
        for changed in ({"text": NOTE["text"] + "\n"}, {"text": NOTE["text"].replace(" ", "  ", 1)},
                        {"author": {"kind": "agent", "label": other}}):
            assert refused({**body, **changed}) == (409, "idempotency_conflict")
        assert send(body)[1] is True
        assert _rooms_holding(drive, f"agent-note:{key}") == [rooms["two"]["chat_id"]]


def test_a_retry_says_queued_only_when_its_handoff_is_known(tmp_path, monkeypatch):
    drive, _, rooms = _projects(tmp_path)
    bridge = _bridge(tmp_path, monkeypatch, drive)

    def receipt(key):
        body = {**NOTE, "project_id": "two", "idempotency_key": key}
        answer = agent_note._receipt(bridge, drive, *agent_note.note_request(body), body)
        assert answer["accepted"] is True and answer["chat_id"] == rooms["two"]["chat_id"]
        return answer["deduped"], answer["delivery"]

    assert [receipt("note-handed"), receipt("note-handed")] == [(False, "queued"), (True, "queued")]
    with monkeypatch.context() as crash:  # the acceptor dies inside the handoff it had already recorded as taken
        crash.setattr(bridge, "enqueue_local_message", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("died")))
        with pytest.raises(RuntimeError):
            receipt("note-cut")
    assert dialogue_store.dispatch_state(drive, rooms["two"]["chat_id"], "agent-note:note-cut") == "dispatched"
    waiting = bridge._inbox.qsize()
    assert [receipt("note-cut"), receipt("note-cut")] == [(True, "unconfirmed")] * 2
    assert bridge._inbox.qsize() == waiting  # a retry learns the state; it never delivers a second time


def test_a_retry_takes_an_owed_dispatch_once_and_a_key_in_two_rooms_is_a_conflict(tmp_path, monkeypatch):
    from supervisor import message_ingress

    drive, _, rooms = _projects(tmp_path)
    bridge = _bridge(tmp_path, monkeypatch, drive)
    handed = []
    monkeypatch.setattr(bridge, "enqueue_local_message", lambda text, **kw: handed.append(kw["client_message_id"]))
    body = {**NOTE, "project_id": "two", "idempotency_key": "note-owed"}
    text, author = agent_note.note_request(body)
    message_id, room = "agent-note:note-owed", rooms["two"]["chat_id"]
    with monkeypatch.context() as crash:  # the acceptor dies between the commit and the handoff
        crash.setattr(message_ingress, "hand_over", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("died")))
        with pytest.raises(RuntimeError):
            agent_note._accept_routed(bridge, drive, text, author, body)
    assert dialogue_store.dispatch_state(drive, room, message_id) == "pending" and handed == []
    row, deduped, chat, project, routing = agent_note._accept_routed(  # the retry is routed elsewhere now
        bridge, drive, text, author, {**body, "project_id": "repo"})
    assert (deduped, chat, project, routing, handed) == (True, room, "two", {"resolved": "rejoined"}, [message_id])
    assert agent_note._accept_routed(bridge, drive, text, author, body)[1] is True and handed == [message_id]
    assert _rooms_holding(drive, message_id) == [room]
    message_ingress.accept_local_message(  # an older host's state: the same key in a second room
        bridge, drive, text, author=author, chat_id=rooms["repo"]["chat_id"], user_id=0, source="web",
        client_message_id=message_id, task_metadata={})
    with pytest.raises(agent_note.NoteTargetError) as both:
        agent_note._accept_routed(bridge, drive, text, author, body)
    assert (both.value.status, both.value.reason_code) == (409, "idempotency_conflict")


def test_a_same_room_retry_with_another_origin_is_refused_under_the_lock_before_an_owed_dispatch(tmp_path, monkeypatch):
    from supervisor import message_ingress

    drive, _, rooms = _projects(tmp_path)
    bridge = _bridge(tmp_path, monkeypatch, drive)
    handed = []
    monkeypatch.setattr(bridge, "enqueue_local_message", lambda text, **kw: handed.append(
        (kw["client_message_id"], (kw.get("task_metadata") or {}).get("agent_note_origin"))))
    origin = {"program": "codex", "session_id": "0a1b", "correlation_id": "dag-00000000000c", "hop": "1"}
    body = {**NOTE, "project_id": "two", "idempotency_key": "note-origin", "origin": origin}
    text, author = agent_note.note_request(body)
    message_id, room = "agent-note:note-origin", rooms["two"]["chat_id"]
    with monkeypatch.context() as crash:  # the first acceptor dies with the dispatch still owed
        crash.setattr(message_ingress, "hand_over", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("died")))
        with pytest.raises(RuntimeError):
            agent_note._accept_routed(bridge, drive, text, author, body)
    monkeypatch.setattr(agent_note, "_landing", lambda root, message_id: None)  # both routing lookups missed it
    other = {**body, "origin": {**origin, "session_id": "9f8e"}}
    with pytest.raises(agent_note.NoteTargetError) as conflict:  # same room, words and author; another origin
        agent_note._accept_routed(bridge, drive, text, author, other)
    assert (conflict.value.status, conflict.value.reason_code) == (409, "idempotency_conflict")
    assert dialogue_store.dispatch_state(drive, room, message_id) == "pending" and handed == []
    row, deduped, chat, *_ = agent_note._accept_routed(bridge, drive, text, author, body)
    assert (deduped, chat, handed) == (True, room, [(message_id, origin)]) and row["agent_note_origin"] == origin


def test_a_first_landing_rechecks_every_room_under_the_ingress_lock(tmp_path, monkeypatch):
    drive, _, rooms = _projects(tmp_path)
    bridge = _bridge(tmp_path, monkeypatch, drive)
    body = {**NOTE, "project_id": "two", "idempotency_key": "note-race"}
    text, author = agent_note.note_request(body)
    first, *_ = agent_note._accept_routed(bridge, drive, text, author, body)
    real, looks = agent_note._landing, []

    def stale_first(root, message_id):  # the routing lookup misses the row another retry just landed
        looks.append(message_id)
        return None if len(looks) == 1 else real(root, message_id)
    monkeypatch.setattr(agent_note, "_landing", stale_first)
    row, deduped, chat, _, routing = agent_note._accept_routed(bridge, drive, text, author,
                                                               {**body, "project_id": "repo"})
    assert (deduped, chat, routing) == (True, rooms["two"]["chat_id"], {"resolved": "rejoined"}) and len(looks) == 2
    assert row["client_message_id"] == first["client_message_id"]
    assert _rooms_holding(drive, first["client_message_id"]) == [rooms["two"]["chat_id"]]


class _Client:
    def __init__(self):
        self.posts = []

    def request(self, method, path, body=None, **kwargs):
        self.posts.append(body)
        return {"status": "ok", "accepted": True, "row_address": "row:1@t#abc", "author": {"kind": "agent"}}


def _send(monkeypatch, words):
    client = _Client()
    monkeypatch.setattr(cli, "_client", lambda args: client)
    monkeypatch.setattr(cli, "_print_json", lambda data: None)
    args = cli.build_parser().parse_args(["chat", "send", *words])
    assert args.func(args) == 0 and len(client.posts) == 1
    return client.posts[0]


def test_cli_note_carries_room_key_and_return_address(monkeypatch, tmp_path):
    body = _send(monkeypatch, ["--from-agent", "Codex (0a1b2c3d)", "--workspace", str(tmp_path),
                               "--idempotency-key", "k-1", "--origin-program", "codex", "--origin-session=0a1b",
                               "--correlation-id", "dag-1", "--origin-hop", "2", "--", "ready", "--project", "x"])
    assert body == {"text": "ready --project x", "author": {"kind": "agent", "label": "Codex (0a1b2c3d)"},
                    "workspace_path": str(tmp_path), "idempotency_key": "k-1",
                    "origin": {"program": "codex", "session_id": "0a1b", "correlation_id": "dag-1", "hop": "2"}}
    assert _send(monkeypatch, ["hello", "--from-agent", "Bot", "--project", "repo"])["project_id"] == "repo"


def test_cli_note_keeps_parent_traversal_for_the_server(tmp_path, monkeypatch):
    import os

    if os.name != "posix":
        pytest.skip("POSIX parent traversal")
    drive, work, _ = _projects(tmp_path)
    (work / "door").symlink_to(work / "repo" / "sub")
    path = work / "door" / ".."
    body = _send(monkeypatch, ["--from-agent", "Bot", "--workspace", str(path), "--", "ready"])
    assert body["workspace_path"] == str(path)
    assert agent_note._resolve_target(drive, body)[1] == "repo"


def test_cli_room_flags_without_an_agent_never_send_owner_words(monkeypatch):
    for words in (["--project", "repo", "hello"], ["hello", "--workspace", "/tmp"],
                  ["--from-agent", "A", "--project", "a", "--project", "b", "--", "t"],
                  ["--from-agent", "A", "hello", "--project"]):
        with pytest.raises(cli.CLIError):
            _send(monkeypatch, words)


def test_cli_note_text_comes_whole_from_stdin_or_a_utf8_file(monkeypatch, tmp_path):
    """The Windows return recipe sends the words on standard input (``--text-file -``), so neither a shell nor
    ``cmd.exe`` parses them: a PowerShell pipe's byte-order mark is dropped, every other character stays."""
    import io
    import os
    from types import SimpleNamespace

    words = "Готово: «R&D» 100% $HOME `x` 'q' \"w\" ^ | <a>\r\nвторая строка\n"
    monkeypatch.setattr(cli.sys, "stdin", SimpleNamespace(buffer=io.BytesIO(b"\xef\xbb\xbf" + words.encode("utf-8"))))
    body = _send(monkeypatch, ["--from-agent", "Codex (0a1b2c3d)", "--workspace", ".", "--correlation-id", "dag-1",
                               "--text-file", "-"])
    assert body == {"text": words, "author": {"kind": "agent", "label": "Codex (0a1b2c3d)"},
                    "workspace_path": os.path.abspath("."), "origin": {"correlation_id": "dag-1"}}
    note = tmp_path / "scratch" / "note.txt"  # the agent's own scratch folder, never the person's workspace
    note.parent.mkdir()
    note.write_bytes(words.encode("utf-8"))
    assert _send(monkeypatch, ["--from-agent", "Bot", f"--text-file={note}"])["text"] == words
    (tmp_path / "latin.txt").write_bytes("café".encode("latin-1"))
    for wrong in (["--text-file", str(note), "--", "more words"], ["--text-file", str(tmp_path / "missing.txt")],
                  ["--text-file", str(tmp_path / "latin.txt")], ["--text-file", str(note), "--text-file", "-"]):
        with pytest.raises(cli.CLIError):  # raised before any request: nothing was sent
            _send(monkeypatch, ["--from-agent", "Bot", *wrong])


def test_the_declared_return_address_reaches_the_model_on_both_reader_paths():
    """A note's full origin rides its routing note to a running reader's mail and to the turn it opens; the label
    stays a name (two chats' short ids can share their first characters, as two live Codex threads did)."""
    from types import SimpleNamespace

    from ouroboros.context import build_user_content
    from ouroboros.dialogue_provenance import recorded_author
    from ouroboros.owner_mailbox import PROVENANCE_AGENT_NOTE, deliver_task_message
    from ouroboros.server_owner_routing import _agent_note

    author = recorded_author("Codex (01a265df)")
    seen = []
    for tail in ("a", "b"):
        origin = {"program": "codex", "session_id": f"01a265df-0000-4000-8000-00000000000{tail}",
                  "correlation_id": "dag-0123456789ab"}
        note = _agent_note({"declared_author": author, "task_metadata": {"agent_note_origin": origin}}, {})
        assert note["origin"] == origin
        mail = []
        deliver_task_message({"provenance": PROVENANCE_AGENT_NOTE, "source_task_id": "", "text": "Green.",
                              "msg_id": "m", "agent_note": note}, "reader", SimpleNamespace(put_nowait=lambda e: None),
                             mail.append)
        opened = build_user_content({"type": "task", "text": "Green.", "metadata": {}, "admission_author": note})
        opened = opened if isinstance(opened, str) else str(opened)
        for text in (mail[0], opened):
            assert f'"session_id": "{origin["session_id"]}"' in text and "return address the sender declared" in text
            assert "not my human's words" in text
        seen.append(mail[0])
    assert seen[0] != seen[1]
    assert "return address" not in _agent_note_heading_without_origin()


def test_a_continue_of_a_note_opened_task_keeps_its_declared_return_address(monkeypatch, tmp_path):
    """The third reader: a Continue restates the opening note under the same heading, origin included."""
    import ouroboros.chat_chain as chat_chain
    from ouroboros import owner_continue
    from ouroboros.dialogue_provenance import recorded_author

    author = recorded_author("Codex (01a265df)")
    origin = {"program": "codex", "session_id": "01a265df-0000-4000-8000-00000000000b"}
    row = {"direction": "in", "role": "system", "system_type": "agent_note_received", "text": "Program message received.",
           "agent_note_text": "Green.", "declared_author": author}
    monkeypatch.setattr(chat_chain, "resolve_row", lambda root, address: (row, True))
    result = {"admission_author": {"author": author, "row_address": "row:1@t#abc", "origin": origin}}
    gaps = []
    opening = owner_continue._agent_note_opening(tmp_path, result, "t1", gaps)
    assert not gaps and opening["origin"] == origin and owner_continue.valid_agent_note(opening)
    old = owner_continue._agent_note_opening(tmp_path, {"admission_author": {"author": author, "row_address": "row:1@t#abc"}},
                                            "t0", gaps)
    assert "origin" not in old  # a note without one keeps the earlier opening shape


def _agent_note_heading_without_origin():
    from ouroboros.dialogue_provenance import agent_note_heading, recorded_author

    return agent_note_heading(recorded_author("Codex (01a265df)"), address="row:1@t#abc")
