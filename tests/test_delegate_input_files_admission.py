"""A scheduled ``input_files`` selection reaches what each child actually receives (#2593).

The parent's real ``schedule_subagent`` event goes through supervisor admission, the durable
queue snapshot and its restore; the worker's own copy of that payload then composes a native
child's real first input and context and reads through the real registry, or drives a session
child's real bootstrap into the engine double. Only the engine and the worker process boundary
(a JSON copy) are synthetic: the saved row alone proved nothing in the original gap.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import shutil
import sys

import pytest

from ouroboros import delegate_custody as custody
from tests.test_delegate_documents_admission import chain  # noqa: F401
from tests.test_doc_context import _make_env_and_memory
from tests.test_scheduled_effort_intent import _admit, _restore, runtime  # noqa: F401
from tests._delegated_transport_shared import _owned_gateway_uses_each_test_transport  # noqa: F401

BRIEF, BINARY = b"parent brief\n", b"\xff\x00binary\n"
SELECTION = [{"root": "task_drive", "path": "brief.md"}, {"root": "task_drive", "path": "fixture.bin"}]


def _parent_files(rt):
    drive = rt.drive / "task_drives" / "parent"
    drive.mkdir(parents=True, exist_ok=True)
    (drive / "brief.md").write_bytes(BRIEF)
    (drive / "fixture.bin").write_bytes(BINARY)
    return drive


def _api_row(monkeypatch):
    from tests._shared import configure_test_subagent

    return configure_test_subagent(monkeypatch, kind="api_model", target="openai/effort-fixture-model")


def _schedule(chain, sid, **params):  # noqa: F811
    from ouroboros.tools.control_scheduling import _schedule_task

    _rt, parent, _engine, _sid = chain
    parent.pending_events.clear() if hasattr(parent.pending_events, "clear") else None
    reply = _schedule_task(parent, subagent_id=sid, objective="Compare the inputs", expected_output="A comparison",
                           **{"memory_mode": "empty", **params})
    assert len(parent.pending_events) == 1, reply
    return reply, parent.pending_events[0]


def _child_context(rt, payload):
    """The tool context the worker gives this child, from its own copy of the payload (``agent.py``)."""
    from ouroboros.contracts.task_constraint import TaskConstraint
    from ouroboros.project_facts import resolve_project_id
    from ouroboros.tools.registry import ToolContext

    child = ToolContext(repo_dir=rt.repo, drive_root=pathlib.Path(payload.get("child_drive_root") or payload["drive_root"]),
                        task_constraint=TaskConstraint(mode="local_readonly_subagent"),
                        task_contract=payload.get("task_contract") or {})  # as agent.py builds it
    child.task_id, child.project_id = payload["id"], resolve_project_id(payload)
    child.workspace_root = (pathlib.Path(payload["workspace_root"]).resolve(strict=False)
                            if payload.get("workspace_root") else None)
    child.workspace_mode = str(payload.get("workspace_mode") or "")
    child.task_metadata = {**payload["metadata"], **{key: payload[key] for key in (
        "root_task_id", "parent_task_id", "drive_root", "child_drive_root", "budget_drive_root") if payload.get(key)}}
    return child


def _session_first_start(chain, monkeypatch, payload):  # noqa: F811
    """The worker's first start of the admitted child, from its own copy of the payload."""
    from ouroboros import claudexor_daemon
    from ouroboros.subagent_bootstrap import bootstrap_before_context
    from tests.test_delegate_documents import _HARNESS

    rt, _parent, engine, _sid = chain
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda: engine)  # admission never touched it
    custody._CUSTODY.clear()  # a fresh worker process
    child = _child_context(rt, payload)
    return child, bootstrap_before_context(child, payload, _HARNESS)


def _native_read(rt, payload, monkeypatch, **arguments):
    from ouroboros import safety
    from ouroboros.tools.registry import ToolRegistry

    monkeypatch.setattr(safety, "check_safety", lambda *_a, **_k: (True, ""))
    child = _child_context(rt, payload)
    registry = ToolRegistry(repo_dir=rt.repo, drive_root=child.drive_root)
    registry.set_context(child)
    return registry.execute("read_file", arguments)


def _first_input(tmp_path, payload):
    """A native child's composed first input and dynamic context, as its worker composes them."""
    from ouroboros import context

    env, memory = _make_env_and_memory(tmp_path / "first-input")
    core = context._capture_context_core(env, memory, payload, None, None)
    return json.loads(core.user_content_json), core.dynamic_text


def _text_of(content):
    return content if isinstance(content, str) else "\n".join(str(block.get("text") or "") for block in content)


@pytest.mark.parametrize(("sources", "memory_mode"), [("shared", "forked"), ("declared", "empty")])
def test_a_native_child_receives_and_reads_the_retained_copies_through_the_real_chain(
        chain, monkeypatch, tmp_path, memory_mode, sources):  # noqa: F811
    from ouroboros.artifacts import collect_task_artifact_records
    from ouroboros.task_results import load_task_result

    rt, _parent, _engine, _sid = chain
    drive = _parent_files(rt)
    reply, event = _schedule(chain, _api_row(monkeypatch), memory_mode=memory_mode, input_sources=sources,
                             input_files=SELECTION)
    assert event["configured_subagent"]["route"]["kind"] == "api_model"
    rows = event["prepared_input_files"]
    assert [row["status"] for row in rows] == ["prepared", "prepared"]
    assert f"prepared: inputs: 2 files, {len(BRIEF) + len(BINARY)} bytes, retained before queueing (prepared is not read)" in reply
    home = rt.drive / "task_results" / "artifacts" / "parent" / "source_handles" / "delegated_readonly_inputs"
    assert all(pathlib.Path(row["local"]).parents[3] == home / f"scheduled-{event['task_id']}" for row in rows)

    task = _admit(rt, event)
    assert task["prepared_input_files"] == task["metadata"]["prepared_input_files"] == rows
    assert load_task_result(rt.drive, task["id"])["prepared_input_files"] == rows
    payload = _restore(rt)  # the durable snapshot, restored, as the worker's own copy
    assert payload["prepared_input_files"] == payload["metadata"]["prepared_input_files"] == rows

    # The original changes and its drive retires: the child still names and reads what was selected.
    (drive / "brief.md").write_bytes(b"edited after queueing\n")
    shutil.rmtree(drive)
    content, dynamic = _first_input(tmp_path, payload)
    first = _text_of(content)
    assert "[SELECTED INPUT FILES]" in first and "read_file(path=<its absolute path below>)" in first
    assert first.index("[EXPECTED_OUTPUT]") < first.index("[SELECTED INPUT FILES]") < first.index("[HANDOFF CONTRACT]")
    for row in rows:  # each in the child's own words: its task drive is not the parent's
        assert (f"- task_drive:{row['source']} (selected as task_drive:{row['path']}) -> {row['local']} "
                f"(sha256 {row['sha256']}, {row['size']} bytes)") in first
    assert ("explicitly selected input files (input_files)" in dynamic) is (sources == "declared")
    text = _native_read(rt, payload, monkeypatch, path=rows[0]["local"])
    assert "parent brief" in text and "edited" not in text, text
    # The block's statement about binary bytes is the reader's actual behavior.
    assert "READ_FILE_ERROR" in _native_read(rt, payload, monkeypatch, path=rows[1]["local"])
    assert pathlib.Path(rows[1]["local"]).read_bytes() == BINARY
    # Retained inputs are never offered as anyone's deliverable.
    for task_id in ("parent", task["id"]):
        assert not [row for row in collect_task_artifact_records(rt.drive, task_id)
                    if "delegated_readonly_inputs" in row["path"]]


@pytest.mark.parametrize("folderless,project_id", [(False, ""), (True, ""), (True, "prj-inputs")],
                         ids=["repository", "folderless", "folderless-project"])
def test_a_session_childs_selection_crosses_admission_snapshot_and_bootstrap_to_the_sender(
        chain, monkeypatch, folderless, project_id):  # noqa: F811
    rt, parent, engine, sid = chain
    drive = _parent_files(rt)
    if folderless:
        parent.project_id = project_id
        parent.task_metadata["resource_intent"] = {"kind": "explicit_none"}
    reply, event = _schedule(chain, sid, input_sources="declared", input_files=SELECTION[:1])
    if folderless:
        assert "folder: none, folderless selected files (scope or checking copy: known after start)" in reply
        assert "Selected input_files replace automatic folderless lineage copies" in reply
        assert "outside the session's folder" not in reply, "a folderless start restages the copies inside its scope"
    else:
        assert "folder: inherited repository/folder (scope or checking copy: known after start)" in reply
        assert "1 retained input copy lies outside the session's folder; reading it is not confirmed" in reply
    assert "supervisor access: profile=" in reply and "supervisor read roots are not a leaf-access guarantee" in reply
    assert "native/nanny tools are not automatically leaf session tools" in reply
    assert "Prompt-only paths are not prepared" in reply
    assert "(prepared is not read)" in reply
    [row] = event["prepared_input_files"]
    digest = hashlib.sha256(BRIEF).hexdigest()
    assert row["sha256"] == digest
    task = _admit(rt, event)
    assert "[SELECTED INPUT FILES]" in task["text"] and row["local"] in task["text"], "the nanny can read them too"
    from ouroboros.task_results import load_task_result

    # The scheduling choice the result's receipt line reads: on the stored row through admission, in no work order.
    assert load_task_result(rt.drive, task["id"])["scheduled_folderless"] is folderless
    assert "scheduled_folderless" not in event and "scheduled_folderless" not in task
    if folderless:
        assert event.get("resource_intent") == {"kind": "explicit_none"}
        assert task["metadata"].get("resource_intent") == {"kind": "explicit_none"}
        assert load_task_result(rt.drive, task["id"])["resource_intent"] == {"kind": "explicit_none"}
    payload = _restore(rt)
    assert payload["prepared_input_files"] == [row]
    (drive / "brief.md").write_bytes(b"edited after queueing\n")

    if folderless:
        from ouroboros import delegate_readonly_inputs as inputs

        def unexpected_lineage(_base):
            raise AssertionError("prepared selection must skip automatic lineage enumeration")
            yield

        monkeypatch.setattr(inputs, "_input_files", unexpected_lineage)

    child, wake = _session_first_start(chain, monkeypatch, payload)
    receipt = json.loads(wake)
    assert receipt["status"] == "configured_session_started", receipt
    (_, _, body), = engine.of("run")
    assert body["prompt"] == child._configured_actor_bootstrap["canonical_work_order"]
    assert "SELECTED INPUT FILES" in body["prompt"]
    assert f"- task_drive:{row['source']} (selected as task_drive:brief.md) (sha256 {digest}" in body["prompt"]
    assert "edited" not in body["prompt"]
    [started] = receipt["startup"]["input_files"]
    assert started["retained"] == row["local"] and started["source"] == row["source"] and started["sha256"] == digest
    assert started["local"] in body["instructions"] and "Preparation is not a read" in body["instructions"]
    assert pathlib.Path(started["local"]).read_bytes() == BRIEF
    if folderless:
        scope = pathlib.Path(body["scope"]["root"])
        assert started["carrier"] == "scope" and scope in pathlib.Path(started["local"]).parents
        manifest = json.loads((scope / "inputs.json").read_text(encoding="utf-8"))
        assert sum(item["sha256"] == digest for item in manifest) == 1, "one copy of the bytes, no lineage recopy"
        assert not [item for item in manifest if "delegated_readonly_inputs" in item["source"]]
        assert [item for item in manifest if "selected_path" not in item] == [], "the selection replaced lineage"
        if sys.platform == "darwin":  # #2945: the first start clones the retained copy into its scope, not rewritten
            from ouroboros.artifact_storage import _may_share

            assert _may_share(pathlib.Path(started["retained"])) is True and _may_share(pathlib.Path(started["local"])) is True
    else:
        assert body["scope"]["root"] == str(rt.repo) and "execution" not in body, "the repository stays scope and cwd"
        assert started["carrier"] == "outside_scope_path" and started["local"] == row["local"], "no second copy"
    request, = [item for item in custody._iter_rows(custody.event_log_path(rt.drive))
                if item.get("type") == custody.START_REQUESTED and item.get("task_id") == payload["id"]]
    assert request["input_files"] == receipt["startup"]["input_files"]


@pytest.mark.parametrize("edge, relay, proof", [
    ("after-words", False, "exact"), ("after-words", True, "exact"),
    ("after-cut", False, "exact"), ("after-cut", True, "exact"),
    ("after-cut", False, "missing-cut"), ("after-cut", False, "bad-cut"),
    ("after-cut", False, "missing-digest"), ("after-cut", False, "bad-digest"),
])
def test_first_session_start_filters_only_opening_attachments(chain, monkeypatch, edge, relay, proof):  # noqa: F811
    """The first START gives the actual late bytes only with proof, independently of its frozen owner words."""
    from ouroboros import dialogue_store, held_note_sources, owner_words, subagent_runtime
    from ouroboros.artifacts import stage_task_attachments, task_artifact_dir_path
    from ouroboros.chat_uploads import store_upload, upload_specs
    from ouroboros.owner_held_state import ATTACHMENT_SELECTION_UPPER
    from ouroboros.owner_mailbox import write_owner_message
    from ouroboros.owner_relay import owner_quote, owner_row_address, owner_row_source, write_relay
    from ouroboros.project_dialogue import owner_message_entry
    from ouroboros.server_owner_routing import _stage_mailbox_attachments
    from ouroboros.tools import delegate
    from ouroboros.utils import utc_now_iso
    from tests._delegate_documents_shared import BRIEF as DOCUMENT_BRIEF

    rt, parent, engine, sid = chain
    parent.task_metadata["resource_intent"] = {"kind": "explicit_none"}
    clip = rt.drive.parent / "owner-files" / "opening.mp4"
    clip.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")
    [video] = stage_task_attachments(rt.drive, parent.task_id, [str(clip)])
    assert (video["status"], video["mime"]) == ("staged", "video/mp4"), video
    parent_manifest = parent.task_metadata["task_contract"]["attachment_manifest"]
    parent_manifest.append({**video, "ordinal": len(parent_manifest)})
    timestamp = utc_now_iso()

    def append_upload(name, data, chat):
        _, upload = store_upload(data, name, data_dir=rt.drive)
        return dialogue_store.append(rt.drive, "chat", {"chat_id": chat, "direction": "in",
            "source": "web", "text": f"Read {name}.", "ts": timestamp, "client_message_id": name,
            "attachments": [upload]})

    def deliver_to_parent(row, data, *, proof="exact"):
        source_ref, text = owner_row_source(row)
        # The source row and staged bytes still exist: matching text, name or client id is not exact proof.
        if proof == "missing-digest":
            del source_ref["row_sha256"]
        elif proof == "bad-digest":
            source_ref["row_sha256"] = "0" * 64
        client_id = row["client_message_id"]
        note, [staged], _ = _stage_mailbox_attachments(rt.supervisor, rt.drive, parent.task_id, {
            "chat_attachment_uploads": upload_specs(row, rt.drive),
        })
        assert staged["status"] == "staged" and staged["relpath"] == f"attachments/{row['attachments'][0]['upload']}"
        assert write_owner_message(rt.drive, text + note, parent.task_id, msg_id=f"deliver:{client_id}",
                                   client_message_id=client_id, origin_message_ref=source_ref,
                                   attachment_manifest=[staged])
        assert pathlib.Path(staged["abs_path"]).read_bytes() == data
        return source_ref, staged

    older_bytes = b"Before scheduling; delivered again afterward.\n"
    late_bytes = b"A new file in an addressed follow-up.\n"
    older_source = append_upload("older-note.txt", older_bytes, 1)  # Mail can reach a work from another room.
    monkeypatch.setattr(owner_words, "_room_of", lambda *_args: parent.current_chat_id)
    module, reader = ((owner_words, "governing_words_for_schedule") if edge == "after-words"
                      else (held_note_sources, "chat_upper"))
    original = getattr(module, reader)
    ingress = []

    def inject_after_read(*args, **kwargs):
        snapshot = original(*args, **kwargs)
        if not ingress:
            ingress.append(append_upload("late-note.txt", late_bytes, parent.current_chat_id).row)
        return snapshot

    monkeypatch.setattr(module, reader, inject_after_read)
    reply, event = _schedule(chain, sid, access="readonly", input_sources="shared",
                             inherited_attachment_paths=["attachments/brief.md"])
    assert "inherited copies: 1 file," in reply and "input_files: none selected" in reply
    assert "inputs: none selected" not in reply
    monkeypatch.setattr(module, reader, original)
    [row] = ingress
    _admit(rt, event)
    payload = _restore(rt)
    [opening] = payload["task_contract"]["attachment_manifest"]
    assert opening["relpath"] == "attachments/brief.md"

    # Both mailbox deliveries arrive after scheduling, with the same chat timestamp.
    # The pre-schedule source was not held or visible to the scheduler's room read.
    # Only its original chat coordinate can exclude it.
    replay = dialogue_store.append(rt.drive, "chat", older_source.row)
    assert replay.duplicate and replay.seq == older_source.seq
    older_ref, _ = deliver_to_parent(replay.row, older_bytes)
    late_ref, _ = owner_row_source(row)
    _, staged = deliver_to_parent(row, late_bytes, proof=proof)
    metadata = payload["metadata"]
    cut = metadata[ATTACHMENT_SELECTION_UPPER]
    assert owner_message_entry(rt.drive, older_ref).seq < cut <= owner_message_entry(rt.drive, late_ref).seq
    assert (row["text"] in [words["text"] for words in metadata[owner_words.ROOM_FIELD]]) == (edge == "after-cut")
    if proof == "missing-cut":
        del metadata[ATTACHMENT_SELECTION_UPPER]
    elif proof == "bad-cut":
        metadata[ATTACHMENT_SELECTION_UPPER] = str(cut)
    child_drive = pathlib.Path(payload.get("child_drive_root") or payload["drive_root"])
    if relay:
        address = owner_row_address(row)
        assert write_relay(child_drive, payload["id"], relay_id=f"carry:{address}", note="",
                           quotes=[owner_quote(rt.drive, row, address=address)], chat_id=parent.current_chat_id,
                           teller_task_id=parent.task_id, canonical_root=rt.drive, host_carried={"went_to": ""})[1]
    child_attachments = task_artifact_dir_path(child_drive, payload["id"]) / "attachments"
    assert {path.name for path in child_attachments.iterdir()} == {"brief.md"}

    # The worker starts the selected actor before its nanny builds or drains its view.
    monkeypatch.setattr(delegate, "prepare_delegate_start_actor", subagent_runtime.prepare_delegate_start_actor)
    _, wake = _session_first_start(chain, monkeypatch, payload)
    assert json.loads(wake)["status"] == "configured_session_started", wake
    (_, _, body), = engine.of("run")  # the real gateway's POST /v2/runs body
    assert body["access"] == "readonly" and "READONLY INPUTS:" in body["instructions"]
    assert (row["text"] in body["prompt"]) is (edge == "after-cut")
    assert "attachments" not in body and not engine.of("import")
    scope = pathlib.Path(body["scope"]["root"])
    assert pathlib.Path(video["abs_path"]).read_bytes() == clip.read_bytes()
    assert not (child_attachments / clip.name).exists() and not list(scope.rglob(clip.name))
    manifest = json.loads((scope / "inputs.json").read_text(encoding="utf-8"))
    copied = [row for row in manifest if pathlib.Path(row["source"]).parent.name == "attachments"]
    expected = {"brief.md": DOCUMENT_BRIEF}
    if proof == "exact":
        expected[pathlib.PurePosixPath(staged["relpath"]).name] = late_bytes
    assert len(copied) == len(expected)
    assert {pathlib.Path(row["source"]).name: (scope / row["local"]).read_bytes() for row in copied} == expected


@pytest.mark.parametrize("changed", [False, True], ids=["exact-copy", "changed-copy"])
def test_folderless_first_start_copies_only_staged_late_direct_web_replies(chain, monkeypatch, changed):  # noqa: F811
    """An already drained direct Reply supplies the exact parent bytes; late teller/passive or early mail does not."""
    from ouroboros import dialogue_store, subagent_runtime, work_reply
    from ouroboros.artifacts import _safe_attachment_name, task_artifact_dir_path
    from ouroboros.chat_uploads import claim_refs, store_upload
    from ouroboros.conversation_lease import open_author_intake
    from ouroboros.owner_held_state import ATTACHMENT_SELECTION_UPPER
    from ouroboros.owner_relay import owner_quote, owner_row_source, stage_quoted, write_relay
    from ouroboros.project_dialogue import owner_message_entry
    from ouroboros.task_results import write_task_result
    from ouroboros.tools import delegate
    from tests._delegate_documents_shared import BRIEF as DOCUMENT_BRIEF
    from tests._helper_owner_words_shared import _drain

    rt, parent, engine, sid = chain
    parent.current_chat_id = 1
    parent.task_metadata["resource_intent"] = {"kind": "explicit_none"}
    reply = {"address": "task:parent", "work_task_id": "parent"}

    def append(name, data):
        _, upload = store_upload(data, name, data_dir=rt.drive)
        claim_refs([upload], rt.drive)
        return dialogue_store.append(rt.drive, "chat", {"chat_id": 1, "direction": "in", "source": "web",
            "ts": "2026-10-01T00:00:00Z", "text": f"Read {name}.", "client_message_id": name,
            "reply_to": reply, "attachments": [upload]})

    old = append("old.txt", b"Old source replayed after the cut.")
    _, event = _schedule(chain, sid, access="readonly", input_sources="shared",
                         inherited_attachment_paths=["attachments/brief.md"])
    _admit(rt, event)
    payload = _restore(rt)
    parent_row = {"id": parent.task_id, "chat_id": 1, "delegation_role": "root", "root_task_id": parent.task_id}
    write_task_result(rt.drive, parent.task_id, "running", chat_id=1, delegation_role="root", root_task_id=parent.task_id)
    monkeypatch.setitem(rt.queue.RUNNING, parent.task_id, {"task": parent_row, "attempt": 1})
    assert open_author_intake(rt.drive, parent.task_id, "work:parent", attempt=1)

    def deliver(row):
        received = work_reply.route_work_reply(rt.supervisor, reply, owner_row_source(row)[0], row)
        assert (received.outcome, received.target) == ("delivered", parent.task_id), received

    late_bytes = b"A post-schedule file sent in a direct Reply."
    late = append("figures (Q4).txt", late_bytes)
    replay = dialogue_store.append(rt.drive, "chat", old.row)
    assert replay.duplicate and replay.seq == old.seq
    cut = payload["metadata"][ATTACHMENT_SELECTION_UPPER]
    assert owner_message_entry(rt.drive, owner_row_source(old.row)[0]).seq < cut <= late.seq
    deliver(replay.row)
    deliver(late.row)
    passive = append("passive.txt", b"A passive copy.").row
    teller = append("teller.txt", b"A note from another work.").row
    for role, row in (("passive", passive), ("teller", teller)):
        assert write_relay(rt.drive, parent.task_id, relay_id=role, note="Evidence", quotes=[owner_quote(rt.drive, row)],
                           chat_id=1, teller_task_id="" if role == "passive" else "teller",
                           canonical_root=rt.drive,
                           host_carried={"went_to": "other", "context_only": True} if role == "passive" else None)[1]
    # The same bytes have a physical parent copy; a passive relay still supplies no file to this start.
    assert stage_quoted(parent, {"relay_canonical_root": str(rt.drive)}, passive)[0]["status"] == "staged"
    messages, _ = _drain(parent)
    assert any("Read figures (Q4).txt." in _text_of(message["content"])
               and "[Host attachment delivery]" in _text_of(message["content"]) for message in messages)
    # After the drain this accepted direct Reply has an upload but no staged copy on the parent.
    unread = append("unread.txt", b"Accepted, not drained.").row
    deliver(unread)

    def basename(row):
        return _safe_attachment_name(row["attachments"][0]["upload"])

    base = task_artifact_dir_path(rt.drive, parent.task_id) / "attachments"
    assert all((base / basename(row)).is_file() for row in (old.row, late.row, passive, teller))
    assert not (base / basename(unread)).exists()
    assert (base / basename(late.row)).read_bytes() == late_bytes
    if changed:
        (base / basename(late.row)).write_bytes(b"X" * len(late_bytes))  # same size, different digest

    monkeypatch.setattr(delegate, "prepare_delegate_start_actor", subagent_runtime.prepare_delegate_start_actor)
    child, wake = _session_first_start(chain, monkeypatch, payload)
    if changed:
        assert not engine.of("run") and not engine.of("import"), wake
        assert child._configured_startup_refusal["reason"] == "readonly_inputs_unavailable"
        return
    assert json.loads(wake)["status"] == "configured_session_started", wake
    (_, _, body), = engine.of("run")
    assert "attachments" not in body and not engine.of("import")
    scope = pathlib.Path(body["scope"]["root"])
    manifest = json.loads((scope / "inputs.json").read_text(encoding="utf-8"))
    copied = [item for item in manifest if pathlib.Path(item["source"]).parent.name == "attachments"]
    assert len(copied) == 2
    assert {pathlib.Path(item["source"]).name: (scope / item["local"]).read_bytes() for item in copied} == {
        "brief.md": DOCUMENT_BRIEF, basename(late.row): late_bytes,
    }


@pytest.mark.parametrize("shape, readable", [("pre_update", True), ("pre_update", False),
                                             ("words_only_view", False), ("current", False),
                                             ("issued_named", True), ("issued_legacy", True)])
def test_a_saved_whole_reply_has_the_right_author_in_the_first_engine_request(
        chain, monkeypatch, shape, readable):  # noqa: F811
    from ouroboros import chat_chain, dialogue_store, reply_source, subagent_runtime
    from ouroboros.chat_references import reply_target
    from ouroboros.delegate_pending import request_body
    from ouroboros.delegated_owner_projection import AUTHORED_SOURCE
    from ouroboros.loop_messages import _record_owner_directive
    from ouroboros.owner_words import FIELD, REPLY_TARGET, task_governing_words
    from ouroboros.subagent_work_order import compile_external_work_order, work_order_source_projection
    from ouroboros.tools import delegate

    rt, parent, engine, sid = chain
    issued = shape.startswith("issued_")
    words, approval, preview = "Draft: sample the western orchard.", "Yes, use this draft.", "Unverified preview"
    source = dialogue_store.append(rt.drive, "chat", {"chat_id": 7, "direction": "out", "text": words,
        "ts": "2026-11-01T00:00:00Z", "task_id": "lead", "delegation_role": "subagent"}).row
    address = chat_chain.format_address(chat_chain.row_address(source))
    target = reply_target(rt.drive, {"address": address}, with_source=True)
    assert target["author"] == "child lead" and target["text"] == words
    target[AUTHORED_SOURCE].pop("author")  # the pre-update producer bound the words only
    target["author"] = preview
    _record_owner_directive(parent, source="owner_mailbox", content=approval,
                            msg_id="old-approval", reply_to=target)
    with monkeypatch.context() as patch:
        if shape == "pre_update" or issued:
            patch.setattr(reply_source, "capture_work_order_reply_views", lambda *_args: {})
        elif shape == "words_only_view":
            patch.setattr(reply_source, "capture_work_order_reply_views", lambda *_args: {
                reply_source.WORK_ORDER_REPLY_VIEWS: {address: {"text": words, "author": preview,
                    AUTHORED_SOURCE: target[AUTHORED_SOURCE], "source_available": True}}})
        _, event = _schedule(chain, sid, access="readonly")
    _admit(rt, event)
    payload = _restore(rt)
    raw, = [row for row in task_governing_words(payload)[0] if row["source"] == REPLY_TARGET]
    assert raw["text"] == words and raw["author"] == preview and "author" not in raw[AUTHORED_SOURCE]
    assert payload["metadata"][FIELD]
    saved = compile_external_work_order(payload)
    assert (preview in saved) == (shape != "current")
    resolve = chat_chain.resolve_row

    def read(root, at, **kwargs):
        if at == address and not readable:
            return None, {"status": "row_missing"}
        return resolve(root, at, **kwargs)

    # This suite's generic transport fixture sets its own actor; here the scheduled actor must bind the order.
    monkeypatch.setattr(delegate, "prepare_delegate_start_actor", subagent_runtime.prepare_delegate_start_actor)
    monkeypatch.setattr(chat_chain, "resolve_row", read)
    frozen = json.dumps(payload, sort_keys=True)
    with monkeypatch.context() as patch:
        if issued:  # the old sender issued exactly the canonical order, then lost its reply
            patch.setattr(reply_source, "refresh_compiled_reply_rows", lambda _ctx, rows, _views, **_kw: rows)
            patch.setattr(reply_source, "session_reply_rows", lambda rows, *_args, **_kw: rows)
            if shape == "issued_legacy":
                engine.store_identity = ""  # the older identity-less engine admits a keyed replay
            engine.faults.append(("run", "lose"))
        _child, wake = _session_first_start(chain, monkeypatch, payload)
    assert wake, list(custody._iter_rows(custody.event_log_path(rt.drive)))
    expected_wake = "configured_session_startup_fault" if issued else "configured_session_started"
    assert json.loads(wake)["status"] == expected_wake, wake
    (_, invocation, body), = engine.of("run")
    sent = body["prompt"] + "\n" + body["instructions"]
    author = "child lead" if readable or shape == "current" else "author not recorded"
    author = preview if issued else author
    stamp = f"[{author}: the message my human replied to, not my human's words · {address}]"
    assert f"{stamp}\n{words}" in body["prompt"] and (preview in sent) == issued, sent
    assert sent.count(words) == sent.count(approval) == 1
    assert (body["prompt"] == saved) == (shape == "current" or issued)
    observed = custody.invocation_record(rt.drive, invocation)
    assert observed["work_order_fingerprint"] == hashlib.sha256(saved.encode()).hexdigest()
    archive, reason = work_order_source_projection(payload, 0, len(saved), identity_drive=rt.drive)
    assert not reason and archive["text"] == saved and json.dumps(payload, sort_keys=True) == frozen
    # Even when a reply was emitted with a different reading, reopening bootstrap can't repeat it.
    child, restored = _session_first_start(chain, monkeypatch, payload)
    restored_start = json.loads(restored)["startup"]
    assert restored_start["physical_start"] == "not_repeated"
    assert len(engine.of("run")) == 1
    if issued:
        from ouroboros.subagent_runtime import delegate_start_entry

        assert restored_start["retry_of"] == invocation
        retry = json.loads(delegate_start_entry(child, retry_of=invocation).text)
        if shape == "issued_legacy":
            assert retry["status"] == "started" and retry["idempotent_recovery"] is True, retry
            assert engine.of("run") == [("run", invocation, body)] * 2 and len(engine.runs) == 1
        else:
            assert retry["reason"] == "invocation_store_unproven", retry
            pending = custody.invocation_record(rt.drive, invocation)
            assert pending["state"] == "pending" and len(engine.of("run")) == 1
            assert request_body(rt.drive, pending) == request_body(rt.drive, observed)


@pytest.mark.parametrize("case, reverse", [
    ("saved_words", False), ("saved_words", True), ("resolved", False),
    ("unproved", False), ("conflict", False), ("conflict", True),
    ("unavailable_view", False), ("word_only_view", False), ("proved_author", False),
])
def test_a_first_engine_request_selects_proved_reply_words_across_saved_carriers(
        chain, monkeypatch, case, reverse):  # noqa: F811
    from ouroboros import chat_chain, dialogue_store, owner_words, reply_source, subagent_runtime
    from ouroboros.chat_references import resolve_reply
    from ouroboros.delegated_owner_projection import AUTHORED_SOURCE
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.subagent_work_order import compile_external_work_order, work_order_source_projection
    from ouroboros.tools import delegate

    rt, parent, engine, sid = chain
    parent.project_id = "orchard"
    room = int(create_project(rt.drive, parent.project_id, name="Orchard")["chat_id"])
    bind_task_to_project(rt.drive, parent.task_id, parent.project_id, room, origin={"absent": "system"})
    parent.current_chat_id = room
    words, approval = "Draft: sample the western orchard.\nWrite down each tree.", "Yes, follow this draft."
    draft = dialogue_store.append(rt.drive, "chat", {"chat_id": room, "direction": "out", "text": words,
        "ts": "2026-11-01T00:00:00Z", "task_id": "lead", "delegation_role": "subagent"}).row
    address = chat_chain.format_address(chat_chain.row_address(draft))
    owner = dialogue_store.append(rt.drive, "chat", {"chat_id": room, "direction": "in", "source": "web",
        "text": approval, "ts": "2026-11-01T01:00:00Z", "client_message_id": "approve-draft",
        "reply_to": resolve_reply(rt.drive, address)}).row
    parent._held_owner_messages = {chat_chain.format_address(chat_chain.row_address(owner)): owner}

    # Reproduce the old scheduler: the tree carries the held row's address without a store read;
    # the Project room reader in the same scheduling action records the exact words with a word-only proof.
    reply_target = owner_words.reply_target

    def legacy_read(*args, **kwargs):
        result = reply_target(*args, **kwargs)
        if proof := result.get(AUTHORED_SOURCE):
            proof.pop("author", None)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(owner_words, "reply_target", legacy_read)
        patch.setattr(reply_source, "capture_work_order_reply_views", lambda *_args: {})
        _, event = _schedule(chain, sid, access="readonly")
    _admit(rt, event)
    payload = _restore(rt)
    meta = payload["metadata"]
    target, = [row for row in meta[owner_words.FIELD] if row["source"] == owner_words.REPLY_TARGET]
    room_target, = [row for row in meta[owner_words.ROOM_FIELD] if row["source"] == owner_words.REPLY_TARGET]
    assert target["ref"] == room_target["ref"] == address
    assert target["text"] == "" and AUTHORED_SOURCE not in target
    assert room_target["text"] == words and room_target[AUTHORED_SOURCE] == {
        "chars": len(words), "row_sha256": chat_chain.row_address(draft)["row_sha256"],
        "sha256": hashlib.sha256(words.encode()).hexdigest(),
    }
    if case == "unproved":
        room_target[AUTHORED_SOURCE]["sha256"] = "0" * 64
    if case == "conflict":
        other = "Different historical words."
        target.update(text=other, authored_source={**room_target[AUTHORED_SOURCE], "chars": len(other),
                                                  "sha256": hashlib.sha256(other.encode()).hexdigest()})
    if reverse:  # change precedence without changing the carrier's authority or the address
        first, second = ({key: row[key] for key in ("text", "author", AUTHORED_SOURCE) if key in row}
                         for row in (target, room_target))
        for row, sibling in ((target, second), (room_target, first)):
            row.pop(AUTHORED_SOURCE, None)
            row.update(sibling)
    if case == "unavailable_view":
        meta[reply_source.WORK_ORDER_REPLY_VIEWS] = {address: {"text": "", "source_available": False,
                                                              "author": "author not recorded"}}
    if case == "word_only_view":
        meta[reply_source.WORK_ORDER_REPLY_VIEWS] = {address: {"text": words, "source_available": True,
            "author": "Unproved caption", AUTHORED_SOURCE: room_target.pop(AUTHORED_SOURCE)}}
    if case == "proved_author":
        room_target[AUTHORED_SOURCE]["author"] = "child lead"

    saved = compile_external_work_order(payload)
    if case == "saved_words":
        assert (words in saved) is reverse  # the historical renderer still uses the first carrier verbatim
    saved_payload = json.dumps(payload, sort_keys=True)
    resolve = chat_chain.resolve_row

    def read(root, at, **kwargs):
        if at == address and case != "resolved":
            return None, {"status": "row_missing"}
        return resolve(root, at, **kwargs)

    monkeypatch.setattr(delegate, "prepare_delegate_start_actor", subagent_runtime.prepare_delegate_start_actor)
    monkeypatch.setattr(chat_chain, "resolve_row", read)
    _, wake = _session_first_start(chain, monkeypatch, payload)
    assert json.loads(wake)["status"] == "configured_session_started", wake
    (_, invocation, request), = engine.of("run")
    author = "child lead" if case in ("resolved", "proved_author") else "author not recorded"
    body = owner_words.UNREAD_TARGET if case in ("unproved", "conflict") else words
    assert f"[{author}: the message my human replied to, not my human's words · {address}]\n{body}" in request["prompt"]
    sent = request["prompt"] + "\n" + request["instructions"]
    assert sent.count(words) == int(body == words) and "Different historical words." not in sent
    assert sent.count(approval) == 1 and sent.count(owner_words.UNREAD_TARGET) == int(body == owner_words.UNREAD_TARGET)
    assert "Unproved caption" not in sent
    observed = custody.invocation_record(rt.drive, invocation)
    assert any(frame.startswith("reply:") for frame in observed["start_owner_evidence"]["frames"]) is (case == "resolved")
    assert observed["work_order_fingerprint"] == hashlib.sha256(saved.encode()).hexdigest()
    archive, reason = work_order_source_projection(payload, 0, len(saved), identity_drive=rt.drive)
    assert not reason and archive["text"] == saved and json.dumps(payload, sort_keys=True) == saved_payload
    _, restored = _session_first_start(chain, monkeypatch, payload)
    assert json.loads(restored)["startup"]["physical_start"] == "not_repeated" and len(engine.of("run")) == 1


def test_a_session_workspace_root_preserves_explicit_resource_and_leaf_scope(chain, monkeypatch):  # noqa: F811
    rt, parent, engine, sid = chain
    parent.task_metadata["resource_intent"] = {"kind": "explicit_none"}
    _parent_files(rt)
    reply, event = _schedule(chain, sid, input_sources="declared", workspace_root=str(rt.repo),
                             input_files=SELECTION[:1])
    from ouroboros.task_results import load_task_result
    requested = load_task_result(rt.drive, event["task_id"])
    assert requested["status"] == "requested"
    assert requested["resource_intent"] == event["resource_intent"]
    assert f"folder: workspace_root={rt.repo}, one directory" in reply
    assert "Prompt-only paths are not prepared" in reply
    assert "supervisor read roots are not a leaf-access guarantee" in reply
    assert event["resource_intent"] == {"kind": "explicit_resource", "root": str(rt.repo)}
    [row] = event["prepared_input_files"]
    task = _admit(rt, event)
    assert task["metadata"]["resource_intent"] == event["resource_intent"]
    payload = _restore(rt)
    child, wake = _session_first_start(chain, monkeypatch, payload)
    receipt = json.loads(wake)
    assert receipt["status"] == "configured_session_started", receipt
    (_, _, body), = engine.of("run")
    assert body["scope"]["root"] == str(rt.repo)
    [started] = receipt["startup"]["input_files"]
    assert started["carrier"] == "outside_scope_path" and started["local"] == row["local"]
    assert child.workspace_root == pathlib.Path(rt.repo).resolve()


@pytest.mark.parametrize("ranged", [False, True], ids=["file", "range"])
def test_a_tampered_retained_copy_refuses_the_first_start(chain, monkeypatch, ranged):  # noqa: F811
    from tests.test_delegate_input_files import _range_fixture

    rt, _parent, engine, sid = chain
    _parent_files(rt)
    selection = SELECTION[:1]
    if ranged:
        _range_fixture(rt.repo / "nested")
        selection = [{"git_range": {"repository": "nested", "base": "before", "head": "after"}}]
    _reply, event = _schedule(chain, sid, input_files=selection)
    _admit(rt, event)
    payload = _restore(rt)
    target = next(row for row in event["prepared_input_files"] if not ranged or row["path"] == "range.patch")
    pathlib.Path(target["local"]).write_bytes(b"tampered\n")
    child, wake = _session_first_start(chain, monkeypatch, payload)
    assert engine.of("run") == [] and not wake, wake  # a zero-spend terminal, its typed reason kept for the parent
    refusal = child._configured_startup_refusal
    assert refusal["reason"] == "input_files_unavailable", refusal
    assert [(row["path"], row["status"]) for row in refusal["input_files"] if row["status"] == "changed"] == [
        (target["path"], "changed")]


def test_losing_resource_intent_reproduces_a_folderless_leaf_scope_mismatch(chain, monkeypatch):  # noqa: F811
    """Negative control at the real bootstrap: saved input bytes alone did not prove the scope."""
    from ouroboros import subagents

    rt, parent, engine, sid = chain
    _parent_files(rt)
    parent.task_metadata["resource_intent"] = {"kind": "explicit_none"}
    parent.project_id = ""
    monkeypatch.setattr(subagents, "SUBAGENT_INTENT_FIELDS",
                        tuple(key for key in subagents.SUBAGENT_INTENT_FIELDS if key != "resource_intent"))
    reply, event = _schedule(chain, sid, input_sources="declared", input_files=SELECTION[:1])
    assert "folder: none, folderless" in reply
    task = _admit(rt, event)
    assert not task["metadata"].get("resource_intent")
    _, wake = _session_first_start(chain, monkeypatch, _restore(rt))
    (_, _, body), = engine.of("run")
    assert body["scope"]["root"] == str(rt.repo), "the missing intent silently changes the scope"
    assert json.loads(wake)["startup"]["input_files"][0]["carrier"] == "outside_scope_path"


def test_prose_only_worktrees_are_not_selected_or_claimed_prepared(chain, monkeypatch):  # noqa: F811
    rt, parent, engine, sid = chain
    parent.project_id = ""
    parent.task_metadata["resource_intent"] = {"kind": "explicit_none"}
    drive = _parent_files(rt)
    worktrees = [rt.repo.parent / f"external-{n}" for n in range(3)]
    for root in worktrees:
        root.mkdir()
        (root / "source.md").write_text("not a selected source", encoding="utf-8")
    reply, event = _schedule(chain, sid, context="Inspect these worktrees: " + ", ".join(map(str, worktrees)))
    assert "Prompt-only paths are not prepared" in reply
    assert "prepared_input_files" not in event
    _admit(rt, event)
    _, wake = _session_first_start(chain, monkeypatch, _restore(rt))
    assert json.loads(wake)["status"] == "configured_session_started"
    (_, _, body), = engine.of("run")
    manifest = json.loads((pathlib.Path(body["scope"]["root"]) / "inputs.json").read_text(encoding="utf-8"))
    assert any(item["source"] == str(drive / "brief.md") for item in manifest)
    assert not any(str(root) in item["source"] for item in manifest for root in worktrees)


def test_without_the_intent_registry_entry_the_selection_never_reaches_a_child(chain, monkeypatch, tmp_path):  # noqa: F811
    """Negative control: the registry is the one carrier. The producer's own row still holds the
    selection, which is exactly what let a saved-row test pass over the lost payload."""
    from ouroboros import subagents
    from ouroboros.task_results import load_task_result

    rt, _parent, _engine, _sid = chain
    _parent_files(rt)
    monkeypatch.setattr(subagents, "SUBAGENT_INTENT_FIELDS",
                        tuple(key for key in subagents.SUBAGENT_INTENT_FIELDS if key != "prepared_input_files"))
    _reply, event = _schedule(chain, _api_row(monkeypatch), input_files=SELECTION[:1])
    requested = load_task_result(rt.drive, event["task_id"])
    task = _admit(rt, event)
    assert "prepared_input_files" not in task and "prepared_input_files" not in task["metadata"]
    assert "SELECTED INPUT FILES" not in task["text"]
    payload = _restore(rt)
    assert "prepared_input_files" not in payload
    assert "[SELECTED INPUT FILES]" not in _text_of(_first_input(tmp_path, payload)[0])
    assert requested["prepared_input_files"] == event["prepared_input_files"]


@pytest.mark.parametrize("consumer", ["api", "session"])
def test_an_explicit_empty_selection_reports_an_empty_receipt_and_changes_nothing_else(
        chain, monkeypatch, tmp_path, consumer):  # noqa: F811
    from ouroboros.subagent_work_order import compile_external_work_order

    rt, _parent, engine, sid = chain
    sid = _api_row(monkeypatch) if consumer == "api" else sid
    omitted_reply, omitted = _schedule(chain, sid)
    assert "input_files" not in omitted_reply and "prepared_input_files" not in omitted
    empty_reply, empty = _schedule(chain, sid, input_files=[])
    assert "inputs: none selected ([]), retained before queueing (prepared is not read)" in empty_reply
    assert empty["prepared_input_files"] == []
    null_reply, null = _schedule(chain, sid, input_files=None)  # a harness's spelling of omission
    assert "input_files" not in null_reply and "prepared_input_files" not in null
    assert not (rt.drive / "task_results" / "artifacts" / "parent" / "source_handles" / "delegated_readonly_inputs").exists()
    task = _admit(rt, empty)
    assert task["prepared_input_files"] == [] and "SELECTED INPUT FILES" not in task["text"]
    assert "SELECTED INPUT FILES" not in compile_external_work_order(task)
    payload = _restore(rt)
    assert payload["prepared_input_files"] == []
    assert "SELECTED INPUT FILES" not in _text_of(_first_input(tmp_path, payload)[0])
    if consumer == "session":
        receipt = json.loads(_session_first_start(chain, monkeypatch, payload)[1])
        assert receipt["status"] == "configured_session_started", receipt
        (_, _, body), = engine.of("run")
        assert "SELECTED INPUT FILES" not in body["prompt"] + body["instructions"]
        assert "input_files" not in receipt["startup"], "nothing was selected for this start to prepare"


def test_a_parent_on_its_own_drive_retains_canonically_and_its_child_still_reads(chain, monkeypatch):  # noqa: F811
    """A forked or empty parent's execution drive settles and goes; the retained bytes are canonical."""
    from ouroboros.delegate_readonly_inputs import schedule_selected_inputs
    from ouroboros.headless import task_state_dir
    from ouroboros.tools.registry import ToolContext

    rt, _parent, _engine, _sid = chain
    isolated = task_state_dir(rt.drive, "middle") / "data"
    source = isolated / "task_drives" / "middle" / "brief.md"
    source.parent.mkdir(parents=True)
    source.write_bytes(BRIEF)
    middle = ToolContext(repo_dir=rt.repo, drive_root=isolated, task_id="middle", task_metadata={
        "root_task_id": "parent", "parent_task_id": "parent", "budget_drive_root": str(rt.drive)})
    [row] = schedule_selected_inputs(middle, SELECTION[:1], "leaf")
    assert pathlib.Path(row["local"]).is_relative_to(rt.drive / "task_results" / "artifacts" / "middle")
    shutil.rmtree(isolated)
    payload = {"id": "leaf", "metadata": {}, "root_task_id": "parent", "parent_task_id": "middle",
               "drive_root": str(rt.drive), "budget_drive_root": str(rt.drive)}
    assert "parent brief" in _native_read(rt, payload, monkeypatch, path=row["local"])


@pytest.mark.parametrize("fixed_runtime_root", [False, True], ids=["inferred", "fixed-runtime-data"])
def test_inherited_presence_input_matches_the_receiving_childs_scope(chain, monkeypatch, fixed_runtime_root):  # noqa: F811
    """A detached drive keeps its dispatch coordinates; copies of admitted sources keep their exact read grant."""
    from ouroboros.presence_authority import PresenceArgumentBinding
    from ouroboros.tools.control_scheduling import _schedule_task
    from ouroboros.tools.registry import ToolRegistry
    from tests.test_delegate_input_files import _presence

    rt, parent, _engine, _sid = chain
    drive = _parent_files(rt)
    (rt.drive / "elsewhere.md").write_bytes(b"ungranted runtime data\n")
    sid = _api_row(monkeypatch)
    if fixed_runtime_root:
        _presence(parent, ("runtime_data", drive.relative_to(rt.drive).as_posix()), read_bindings=(
            PresenceArgumentBinding(("root",), "static", static_value="runtime_data"),))
        selection = [{"root": "runtime_data", "path": str(drive / row["path"])} for row in SELECTION]
        _, event = _schedule(chain, sid)
        _admit(rt, event)
        assert "PRESENCE_RESOURCE_BLOCKED" in _native_read(rt, _restore(rt), monkeypatch, **selection[0])
        registry = ToolRegistry(repo_dir=rt.repo, drive_root=rt.drive)
        registry.set_context(parent)
        assert "parent brief" in registry.execute("read_file", selection[0])
        parent.pending_events.clear()
        denied = _schedule_task(parent, subagent_id=sid, objective="Read", expected_output="Summary",
                                memory_mode="empty", input_files=selection)
        assert '"status": "denied"' in denied and "PRESENCE_RESOURCE_BLOCKED" in denied, denied
        assert not parent.pending_events
        return

    _presence(parent, ("task_drive", "."))
    refused = _schedule_task(parent, subagent_id=sid, objective="Read", expected_output="Summary",
                             memory_mode="empty", input_files=[{"root": "runtime_data", "path": "elsewhere.md"}])
    assert "PRESENCE_RESOURCE_BLOCKED" in refused and not parent.pending_events, refused
    _reply, event = _schedule(chain, sid, input_files=SELECTION)
    rows = event["prepared_input_files"]
    _admit(rt, event)
    payload = _restore(rt)
    assert payload["task_contract"]["capability_ceiling"] == parent.task_contract["capability_ceiling"], "inherited"
    assert "parent brief" in _native_read(rt, payload, monkeypatch, root="task_drive", path=str(drive / "brief.md"))
    (drive / "brief.md").write_bytes(b"edited after queueing\n")
    text = _native_read(rt, payload, monkeypatch, path=rows[0]["local"])
    assert "parent brief" in text and "PRESENCE" not in text, text
    manifest = pathlib.Path(rows[0]["local"]).parents[3] / "inputs.json"  # same store, not a handed copy
    assert "PRESENCE_RESOURCE_BLOCKED" in _native_read(rt, payload, monkeypatch, path=str(manifest))
    assert "PRESENCE_RESOURCE_BLOCKED" in _native_read(rt, payload, monkeypatch, root="runtime_data", path="elsewhere.md")
    pathlib.Path(rows[0]["local"]).write_bytes(b"tampered\n")  # a copy whose bytes no longer match is not admitted
    assert "PRESENCE_RESOURCE_BLOCKED" in _native_read(rt, payload, monkeypatch, path=rows[0]["local"])


@pytest.mark.parametrize("consumer", ["session", "api"])
@pytest.mark.parametrize("staged", [False, True], ids=["commit-ref", "index"])
def test_frozen_range_reaches_the_reader_after_refs_move(chain, monkeypatch, tmp_path, consumer, staged):  # noqa: F811
    import os
    import subprocess

    from ouroboros.headless import task_state_dir
    from ouroboros.tools.registry import ToolRegistry
    from tests.test_delegate_input_files import _expected_range, _range_fixture, _unescape_range

    rt, parent, engine, sid = chain
    repo = rt.repo / "source"
    commits, trees = _range_fixture(repo)
    if staged:
        subprocess.run(["git", "read-tree", commits["head"]], cwd=repo, check=True)
        parent.drive_root = task_state_dir(rt.drive, parent.task_id) / "data"
        parent.drive_root.mkdir(parents=True, exist_ok=True)
        parent.task_metadata["budget_drive_root"] = str(rt.drive)
    literal = "readme[1]"
    expected = _expected_range(repo, commits, literal)
    multiline = staged and os.name == "posix"
    child_folder = rt.repo / ("child\nwrapped" if multiline else "child")
    child_folder.mkdir()
    spec = {"root": "system_repo", "repository": "source", "base": "before",
            "head": "[staged]" if staged else "after", "path": literal}
    reply, event = _schedule(chain, _api_row(monkeypatch) if consumer == "api" else sid,
                             workspace_root=str(child_folder), input_sources="declared", input_files=[{"git_range": spec}])
    requested, = [line for line in reply.splitlines() if line.startswith("requested: ")]
    display_folder = repr(str(child_folder)) if multiline else str(child_folder)
    assert f"folder: workspace_root={display_folder}" in requested, reply
    assert event["workspace_root"] == str(child_folder), event
    span = f"{commits['base']}..staged index {trees['head']}" if staged else f"{commits['base']}..{commits['head']}"
    receipt = f"system_repo:{repo} {span}" if staged else f"{commits['base'][:12]}..{commits['head'][:12]}"
    assert (f"range {receipt} {literal}: 1 changed file, "
            f"patch {len(expected)} bytes, retained before queueing (prepared is not read)") in reply
    if staged:
        subprocess.run(["git", "read-tree", commits["base"]], cwd=repo, check=True)
    else:
        subprocess.run(["git", "update-ref", "refs/heads/after", commits["base"]], cwd=repo, check=True)
    if staged:
        # Use the address the scheduling caller actually gets, in the caller's original tool context.
        marker = "map read_file(path="
        assert marker in reply, reply
        tail = reply.split(marker, 1)[1]
        location, end = json.JSONDecoder().raw_decode(tail)
        assert tail[end:].startswith(")") and pathlib.Path(location).is_absolute(), tail
        registry = ToolRegistry(repo_dir=rt.repo, drive_root=parent.drive_root)
        registry.set_context(parent)
        readback = registry.execute("read_file", {"path": location})
        entries = json.loads("\n".join(line.split("\t", 1)[1] for line in readback.splitlines()[1:]))
        selected = event["prepared_input_files"]
        assert [(row["selected_path"], row["git_range"], row["sha256"], row["size"]) for row in entries] == [
            (row["path"], row["git_range"], row["sha256"], row["size"]) for row in selected]
        assert entries[0]["git_range"]["head"] == trees["head"]
        assert entries[0]["git_range"]["kinds"]["head"] == "staged_index"
        canonical = rt.drive / "task_results" / "artifacts" / parent.task_id
        relative = pathlib.Path(location).relative_to(canonical.resolve()).as_posix()
        miss = registry.execute("read_file", {"root": "artifact_store", "path": relative})
        assert "NOT_FOUND" in miss, miss
    _admit(rt, event)
    payload = _restore(rt)
    if consumer == "session":
        _, wake = _session_first_start(chain, monkeypatch, payload)
        rows = json.loads(wake)["startup"]["input_files"]
        (_, _, body), = engine.of("run")
        assert body["scope"]["root"] == str(child_folder)
        assert all(row["local"] in body["instructions"] for row in rows)
        assert all(row["source"] == str(repo) for row in rows)
        assert span in body["instructions"] and span in body["prompt"]
    else:
        rows = payload["prepared_input_files"]
        first = _text_of(_first_input(tmp_path, payload)[0])
        assert all(row["local"] in first for row in rows) and span in first
    paths = {row["path"]: row["local"] for row in rows}
    if consumer == "api":
        def read_text(name):
            rendered = _native_read(rt, payload, monkeypatch, path=paths[name])
            return "".join(line.split("\t", 1)[1] for line in rendered.splitlines(keepends=True)[1:])

        manifest = json.loads(read_text("range.json"))
        view = manifest["patch"]["text_view"]
        assert view["encoding"] == "utf8-byte-escapes-v1"
        recovered = _unescape_range(read_text(view["name"]))
    else:
        manifest = json.loads(pathlib.Path(paths["range.json"]).read_bytes())
        recovered = pathlib.Path(paths["range.patch"]).read_bytes()
    assert manifest["commits"] == (dict(commits, head=None) if staged else commits)
    assert manifest["trees"] == trees and manifest["changes"] == [{"path": literal, "status": "M"}]
    assert manifest["requested"] == spec
    if staged:
        assert all(row["git_range"]["head"] == trees["head"] for row in rows)
        assert manifest["kinds"] == {"base": "commit", "head": "staged_index"}
    assert recovered == expected and manifest["patch"]["sha256"] == hashlib.sha256(expected).hexdigest()
    # c50-5: a retained range.json that no longer matches its recorded digest gives no count: unknown, never 0.
    from ouroboros.helper_receipt import inputs_text

    retained = next(row for row in event["prepared_input_files"] if row["path"] == "range.json")
    assert "1 changed file" in inputs_text(event["prepared_input_files"])
    original = pathlib.Path(retained["retained"]).read_bytes()
    pathlib.Path(retained["retained"]).write_bytes(original.split(b"\n", 1)[0] + b"\n")
    assert "changed files unknown" in inputs_text(event["prepared_input_files"])


def test_historic_entry_with_static_user_files_root_uses_normal_dispatch(chain):  # noqa: F811
    from ouroboros.delegate_readonly_inputs import admit_selected_source, selected_read_binding
    from ouroboros.presence_authority import PresenceArgumentBinding
    from tests.test_delegate_input_files import _presence

    rt, parent, _, _ = chain
    entry = (rt.repo / "note.txt").resolve()
    entry.write_bytes(b"fixture note\n")
    _presence(parent, ("active_workspace", "note.txt"), read_bindings=(
        PresenceArgumentBinding(("root",), "static", static_value="user_files"),))
    # The normal read dispatcher routes a user_files spelling inside the active workspace back to it.
    binding = selected_read_binding(parent, {"root": "active_workspace", "path": str(entry)},
                                    exact=entry, historic=True)
    assert binding.root == "active_workspace" and binding.target_path == entry
    admit_selected_source(parent, binding, entry=entry)


@pytest.mark.parametrize("replacement", [[], [{"root": "system_repo", "path": "own.txt"}]], ids=["empty", "file"])
@pytest.mark.parametrize("ranged", [False, True], ids=["ordinary-source", "range-source"])
def test_first_start_override_after_unrun_keeps_original_out_of_effective_inputs(chain, monkeypatch, replacement, ranged):  # noqa: F811
    from ouroboros import subagent_runtime
    from ouroboros.subagent_work_order import ORIGINAL_INPUTS_FACT, work_order_fingerprint
    from ouroboros.tools import delegate
    from tests.test_delegate_input_files import _range_fixture

    rt, _, engine, sid = chain
    # Keep the real configured actor: the shared transport fixture substitutes a row without its work-order flag.
    monkeypatch.setattr(delegate, "prepare_delegate_start_actor", subagent_runtime.prepare_delegate_start_actor)
    if ranged:
        _range_fixture(rt.repo / "source")
    (rt.repo / "own.txt").write_bytes(b"replacement input\n")  # LF on every platform: the copy is compared as bytes
    _parent_files(rt)
    original = [{"git_range": {"repository": "source", "base": "before", "head": "after"}}] if ranged else SELECTION[:1]
    _, event = _schedule(chain, sid, access="readonly", attachment_paths=["attachments/brief.md"], input_files=original)
    task = _admit(rt, event)
    payload = _restore(rt)
    assert event[ORIGINAL_INPUTS_FACT] is task[ORIGINAL_INPUTS_FACT] is payload[ORIGINAL_INPUTS_FACT] is True
    engine.faults = [("import", "lose")]
    child, wake = _session_first_start(chain, monkeypatch, payload)
    assert wake and not engine.of("run")
    assert child._configured_actor_bootstrap["work_order_fingerprint"] == work_order_fingerprint(payload)
    started = json.loads(subagent_runtime.delegate_start_entry(child, "", input_files=replacement).text)
    assert started["status"] == "started", started
    (_, _, body), = engine.of("run")
    assert "Original schedule-time selection" in body["prompt"]
    assert all(row["local"] not in body["instructions"] for row in event["prepared_input_files"])
    assert "replaces the original schedule-time selection" in body["instructions"]
    rows = started["input_files"]
    if replacement:
        row, = rows
        assert row["path"] == "own.txt" and row["local"] in body["instructions"]
        assert pathlib.Path(row["local"]).read_bytes() == b"replacement input\n"
    else:
        assert not rows and "effective explicit selection is empty" in body["instructions"]


def test_selected_inputs_section_bytes_are_frozen_for_legacy_and_original_only_orders():
    """The exact text a work order carries for its selection joins its fingerprint after an Update:
    a record without the fact keeps its recorded bytes; one with it names the original selection."""
    import hashlib

    from ouroboros.subagent_work_order import ORIGINAL_INPUTS_FACT, _selected_input_files, work_order_fingerprint

    rows = [{"root": "active_workspace", "path": "a.txt", "sha256": "a" * 64, "size": 3},
            {"root": "system_repo", "path": "range.patch", "source": "/r", "sha256": "d" * 64, "size": 9,
             "git_range": {"base": "b" * 40, "head": "c" * 40, "path": "src"}}]
    legacy, original = {"prepared_input_files": rows}, {"prepared_input_files": rows, ORIGINAL_INPUTS_FACT: True}
    digest = lambda task: hashlib.sha256(_selected_input_files(task).encode()).hexdigest()  # noqa: E731
    assert digest(legacy) == "c1120a8b61287f6920705554859c9b9f14fc449fbbeade6842e1d9536200c374"
    assert digest(original) == "60ae6656380b0f1ec1da523314ba93cd2a9f28b5d9f002e33310f37f6458e11d"
    assert digest({"prepared_input_files": rows, "metadata": {ORIGINAL_INPUTS_FACT: True}}) == digest(original)
    assert _selected_input_files(original).startswith("Original schedule-time selection (input_files).")
    task = {"id": "kid", "objective": "Read", "expected_output": "Findings", **legacy}
    assert work_order_fingerprint(task) != work_order_fingerprint({**task, ORIGINAL_INPUTS_FACT: True})
