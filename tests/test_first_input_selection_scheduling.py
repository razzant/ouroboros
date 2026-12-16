"""Selected inputs survive the real scheduling consumers without changing ordinary children."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros.contracts.task_contract import build_task_contract, task_input_sources
from ouroboros.tools import control
from ouroboros.tools.control_scheduling import _build_child_subagent_contract
from ouroboros.tools.registry import ToolRegistry
from supervisor.task_dispatch import build_scheduled_task_payload
from tests._store_shared import read_result


def _settings(kind="api_model"):
    target = "openai/test-model" if kind == "api_model" else "codex=gpt-5.6-sol"
    return {"OUROBOROS_SUBAGENTS": {"enabled": True, "items": [{
        "subagent_id": "scout", "recommended_use": "Inspect declared evidence.",
        "route": {"kind": kind, "target_id": target}, "effort": "high",
    }]}}


@pytest.fixture
def registry(tmp_path, monkeypatch):
    import ouroboros.safety as safety

    monkeypatch.setattr(control, "load_settings", _settings)
    monkeypatch.setattr(safety, "check_safety", lambda *_args, **_kwargs: (True, ""))
    monkeypatch.setenv("OUROBOROS_MAX_SUBAGENT_DEPTH", "4")
    registry = ToolRegistry(repo_dir=tmp_path / "repo", drive_root=tmp_path / "data")
    registry._ctx.task_id = "parent"
    registry._ctx.pending_events = []
    registry._ctx.task_contract = build_task_contract({"task_contract": {
        "context": "PREVIOUS_CASE_CONTEXT", "notes": "PREVIOUS_CASE_NOTES",
        "review_notes": "PREVIOUS_CASE_REVIEW", "disabled_tools": ["web_search"],
        "predecessor_authority": {
            "task_id": "previous", "result": "PREVIOUS_CASE_RESULT", "authority_sha256": "a" * 64,
            "task_contract": {"context": "never use native/API fallback",
                              "constraints": "L1 asks L2 to spawn L3"},
            "verification_receipts": [{"evidence": "PREVIOUS_CASE_RECEIPT"}],
            "source": {"kind": "task_result", "task_id": "previous", "projection": "authority",
                       "read": {"tool": "get_task_result", "arguments": {
                           "task_id": "previous", "include_authority": True}}},
        },
        "resource_policy": {"allowed_origins": ["https://example.test:443"]},
        "deadline_at": "2099-01-01T00:00:00Z",
        "delegation_budget": {"intent_note": "May delegate within the assigned authority."},
    }})
    return registry


def _schedule(registry, **options):
    return registry.execute_result("schedule_subagent", {
        "subagent_id": "scout", "objective": "Assess the declared evidence.",
        "expected_output": "First position and sources.", **options,
    })


@pytest.mark.parametrize("kind", ["api_model", "agent_session"])
def test_file_arriving_between_schedule_and_first_view_is_still_delivered(registry, monkeypatch, kind):
    import queue

    from ouroboros import owner_words
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.owner_relay import owner_quote, task_words_text
    from ouroboros.loop_round_limits import _drain_incoming_messages
    from tests._owner_relay_shared import _carried_entry, _helper, _nanny_owner_input, _nanny_owner_view

    monkeypatch.setattr(control, "load_settings", lambda: _settings(kind))
    canonical = registry._ctx.drive_root
    before = _nanny_owner_input(canonical, b"old", "before.txt")
    live = list(before[2])
    monkeypatch.setattr(owner_words, "_live_words", lambda *a, **kw: (copy.deepcopy(live), []))
    result = _schedule(registry, inherited_attachment_paths=[])
    assert result.status == "ok", result.text
    event = registry._ctx.pending_events[-1]
    task = build_scheduled_task_payload({**event, "tid": event["task_id"], "parent_id": "parent", "desc": event["objective"]})
    drive, tid = Path(task["drive_root"]), task["id"]
    ctx = _helper(drive, tid)
    ctx.task_metadata.update(task["metadata"])
    ctx.task_contract = build_task_contract(task)
    after = _nanny_owner_input(canonical, b"new", "after.txt")
    live.extend(after[2])  # same displayed reference, distinct physical rows
    for row, address, _, _ in (before, after):
        assert _carried_entry(canonical, drive, tid, owner_quote(canonical, row, address=address))[1]
    rendered = []
    task_words_text(canonical, task, stage=True, rendered=rendered, source_metadata={})
    assert {r['row_sha256'] for r in rendered} == {r['row_sha256'] for r in live}
    messages = [_nanny_owner_view(ctx, rendered), {"role": "user", "content": "Read the evidence."}]
    if kind == "agent_session":
        ctx._configured_subagent_route_kind = kind
    else:
        ctx._historical_author_inputs = {"task_id": tid, "anchors": [{
            "position": "first", "status": "captured", "physical_source_status": "observed_projection",
            "source_ref": "context_checkpoints/first", "helper_owner_rows": {r["row_sha256"]: "context" for r in rendered},
        }]}
    _drain_incoming_messages(messages, queue.Queue(), drive, tid, None, set(), owner_ctx=ctx)
    copies = task_artifact_dir_path(drive, tid) / "attachments"
    assert not (copies / before[3]["upload"]).exists()
    assert (copies / after[3]["upload"]).read_bytes() == b"new"


def test_public_selector_is_optional_and_closed(registry):
    schema = registry.get_schema_by_name("schedule_subagent")["function"]["parameters"]
    assert schema["properties"]["input_sources"]["enum"] == ["shared", "declared"]
    assert "input_sources" not in schema.get("required", [])


def _stage_inputs(registry, tmp_path):
    from ouroboros.artifacts import attachment_manifest_projection, stage_task_attachments

    names = ("one.txt", "two.txt")
    for name in names:
        (tmp_path / name).write_text(name, encoding="utf-8")
    ctx = registry._ctx
    rows = stage_task_attachments(ctx.drive_root, ctx.task_id, [
        {"path": str(tmp_path / name), "label": name} for name in names
    ])
    assert all(row["status"] == "staged" for row in rows), rows
    ctx.task_contract.update(attachment_manifest_projection(ctx.drive_root, ctx.task_id, rows))
    return rows


@pytest.mark.parametrize("kind, indices, workspace", [
    ("api_model", None, False), ("api_model", [], False), ("agent_session", [], False),
    ("agent_session", [1], False), ("agent_session", [1], True),
])
def test_shared_attachment_copies(registry, tmp_path, monkeypatch, kind, indices, workspace):
    from ouroboros.artifacts import resolve_attachment_manifest, task_artifact_dir_path
    from ouroboros.chat_uploads import store_upload
    from ouroboros.delegate_readonly_inputs import prepare_readonly_inputs
    from ouroboros import owner_words
    from ouroboros.context import _capture_context_core
    from ouroboros.memory import Memory
    from ouroboros.tools.core_file_tools import _read_file
    from ouroboros.tools.registry import ToolContext
    from tests._context_shared import _make_health_env

    monkeypatch.setattr(control, "load_settings", lambda: _settings(kind))
    rows = _stage_inputs(registry, tmp_path)
    paths = [rows[index]["relpath"] for index in indices] if indices is not None else None
    if paths == []:
        registry._ctx.task_contract["attachment_manifest_ref"] = {"path": "unavailable.json"}
    options = {"inherited_attachment_paths": paths} if paths is not None else {}
    if workspace:
        folder = tmp_path / "workspace"
        folder.mkdir()
        registry._ctx.workspace_root = str(folder)
    else:
        registry._ctx.task_metadata = {"resource_intent": {"kind": "explicit_none"}}
    result = _schedule(registry, **options)
    assert result.status == "ok", result.text
    event = registry._ctx.pending_events[-1]
    task = build_scheduled_task_payload({
        **event, "tid": event["task_id"], "parent_id": "parent", "desc": event["objective"],
    })
    contract = build_task_contract(task)
    drive, tid = Path(task["drive_root"]), task["id"]
    copies = resolve_attachment_manifest(drive, tid, contract)
    expected = [row["relpath"] for row in rows] if paths is None else paths
    assert [row["relpath"] for row in copies] == expected
    assert [Path(row["abs_path"]).read_bytes() for row in copies] == [
        Path(row["abs_path"]).read_bytes() for row in rows if row["relpath"] in expected
    ]
    assert task_input_sources(task) == "shared"
    assert contract["context"] == "PREVIOUS_CASE_CONTEXT"
    assert drive != registry._ctx.drive_root
    if paths is None:
        assert "inherited_attachment_paths" not in contract
        return

    assert contract["inherited_attachment_paths"] == paths
    canonical = registry._ctx.drive_root
    _, upload = store_upload(b"birth-only", "room.txt", data_dir=canonical)
    monkeypatch.setattr(owner_words, "_live_words", lambda *_args, **_kwargs: ([{
        "text": "Owner words stay whole.", "carrier": "marked", "source": "marked_message",
        "ref": "marked-row", "task_id": "parent", "ts": "2026-01-01", "attachments": [upload],
    }], []))
    env = _make_health_env(drive)
    ctx = ToolContext(repo_dir=env.repo_dir, drive_root=drive, task_id=tid,
                      task_metadata=task["metadata"], task_contract=contract)
    ctx.workspace_root = task["workspace_root"]
    ctx.budget_drive_root = canonical
    core = _capture_context_core(env, Memory(drive, env.repo_dir), task, None, ctx)
    assert "Owner words stay whole." in core.memory_view.owner_words
    store = task_artifact_dir_path(drive, tid)
    assert sorted(file.name for file in (store / "attachments").glob("*")) == [
        Path(path).name for path in expected
    ]
    native = json.loads(core.user_content_json)
    assert all(row["relpath"] not in str(native) for row in rows if row["relpath"] not in expected)
    assert all(path in str(native) for path in expected)
    if paths == []:
        assert not (store / "attachments").exists()
    if kind == "agent_session":
        ordinary = task_artifact_dir_path(canonical, "parent") / "ordinary.txt"
        ordinary.write_bytes(b"unchanged lineage evidence")
        prepared = prepare_readonly_inputs(ctx, "selected-copy")
        if workspace:
            assert ctx.workspace_root == str(folder)
            assert not prepared.scope_root and prepared.lineage is None
            [copy] = copies
            assert "two.txt" in _read_file(ctx, path=copy["relpath"], root="artifact_store")
            assert list(folder.iterdir()) == []
            return
        scope = Path(prepared.scope_root)
        manifest = json.loads((scope / "inputs.json").read_text(encoding="utf-8"))
        attachments = [row for row in manifest if Path(row["source"]).parent.name == "attachments"]
        assert [row["source"] for row in attachments] == [row["abs_path"] for row in copies]
        assert [(scope / row["local"]).read_bytes() for row in attachments] == [b"two.txt"] * len(paths)
        [evidence] = [row for row in manifest if row["source"] == str(ordinary)]
        assert (scope / evidence["local"]).read_bytes() == b"unchanged lineage evidence"


@pytest.mark.parametrize("case, expected", [
    ("unknown", "attachment_path_unknown"), ("duplicate", "distinct relpaths"),
    ("traversal", "exact 'attachments/<name>'"), ("changed", "sha256"),
    ("renamed", "selected attachment paths changed during copying"),
    ("declared", "requires shared"), ("import_outside", "must be a subset"),
])
def test_invalid_shared_attachment_selection_refuses_without_queueing(
        registry, tmp_path, case, expected):
    left, right = _stage_inputs(registry, tmp_path)
    path = left["relpath"]
    paths, extra = [path], {}
    if case == "unknown":
        paths = ["attachments/unknown.txt"]
    elif case == "duplicate":
        paths = [path, path]
    elif case == "traversal":
        paths = ["attachments/.."]
    elif case == "changed":
        paths.append(right["relpath"])
        Path(right["abs_path"]).write_bytes(b"new.txt")
    elif case == "renamed":
        # A retained manifest whose basename would need sanitizing cannot promise this exact path.
        [entry, _] = registry._ctx.task_contract["attachment_manifest"]
        original = Path(entry["abs_path"])
        entry["abs_path"] = str(original.rename(original.with_name("legacy name.txt")))
        entry["relpath"] = "attachments/legacy name.txt"
        paths = [entry["relpath"]]
    elif case == "declared":
        extra = {"input_sources": "declared"}
    else:
        extra = {"attachment_paths": [right["relpath"]]}
    result = _schedule(registry, inherited_attachment_paths=paths, **extra)
    assert result.status == "error" and expected in result.text, result.text
    assert registry._ctx.pending_events == []
    assert not list((registry._ctx.drive_root / "task_results").glob("*.json"))


def test_a_selected_image_reaches_native_input_without_other_files(registry, tmp_path):
    from PIL import Image

    from ouroboros.artifacts import stage_task_attachments
    from ouroboros.context import _first_user_content
    from ouroboros.owner_mailbox import write_owner_message

    ctx = registry._ctx
    _stage_inputs(registry, tmp_path)
    image = tmp_path / "pixel.png"
    Image.new("RGB", (1, 1), "red").save(image)
    rows = stage_task_attachments(ctx.drive_root, ctx.task_id, [{"path": str(image)}])
    assert rows[0]["is_image"]
    assert write_owner_message(ctx.drive_root, "A photo.", ctx.task_id, attachment_manifest=rows)
    result = _schedule(registry, inherited_attachment_paths=[rows[0]["relpath"]])
    assert result.status == "ok", result.text
    event = ctx.pending_events[-1]
    content = _first_user_content({**event, "id": event["task_id"]}, SimpleNamespace(drive_root=ctx.drive_root))
    assert sum(block["type"] == "image_url" for block in content) == 1
    assert "one.txt" not in str(content) and "two.txt" not in str(content)


def test_shared_copy_selector_excludes_quiz_answer_attachments(registry, tmp_path):
    from ouroboros.artifacts import stage_task_attachments
    from ouroboros.owner_mailbox import KIND_QUIZ_ANSWER, write_owner_message

    ctx = registry._ctx
    source = tmp_path / "quiz-answer.txt"
    source.write_text("Evidence for this answer.")
    rows = stage_task_attachments(ctx.drive_root, ctx.task_id, [str(source)])
    assert write_owner_message(ctx.drive_root, "An answer.", ctx.task_id,
                               kind=KIND_QUIZ_ANSWER, attachment_manifest=rows)
    result = _schedule(registry, inherited_attachment_paths=[rows[0]["relpath"]])
    assert result.status == "error" and "attachment_path_unknown" in result.text
    assert ctx.pending_events == []


@pytest.mark.parametrize("context", ["COMMON_FACTS: specimen A has two marks.", ""])
def test_declared_child_excludes_prior_carriers_keeps_authority_and_restarts(
        registry, monkeypatch, context):
    import ouroboros.tools.control_scheduling as scheduling

    monkeypatch.setattr(scheduling, "_materialize_child_attachment_manifest",
                        lambda *_args, **_kwargs: pytest.fail("inherited inputs were materialized"))
    registry._ctx.task_contract["attachment_manifest"] = [{
        "status": "staged", "label": "PREVIOUS_CASE_ATTACHMENT", "ordinal": 0,
    }]
    registry._ctx.task_contract["attachment_manifest_ref"] = {
        "root": "artifact_store", "path": "PREVIOUS_CASE_ATTACHMENT_MANIFEST",
    }
    before = copy.deepcopy(registry._ctx.task_contract)
    result = _schedule(registry, input_sources="declared", context=context)
    assert (result.status, result.code) == ("ok", "OK"), result.text
    event = registry._ctx.pending_events[-1]
    selected = event["task_contract"]
    assert selected["input_sources"] == "declared"
    assert selected["context"] == context
    assert selected["attachment_manifest"] == []
    assert "attachment_manifest_ref" not in selected
    assert not {"notes", "review_notes"} & selected.keys()
    assert "PREVIOUS_CASE" not in json.dumps(selected)
    predecessor = selected["predecessor_authority"]
    assert predecessor["source"] == before["predecessor_authority"]["source"]
    assert predecessor["task_id"] == "previous"
    assert predecessor["authority_sha256"] == "a" * 64
    assert set(predecessor["omitted_fields"]) == {"result", "task_contract", "verification_receipts"}
    assert predecessor["omitted_fields"]["result"] == len("PREVIOUS_CASE_RESULT")
    assert predecessor["omitted_fields"]["verification_receipts"] > 0
    from ouroboros.tool_access import lineage_task_ids

    lineage = {"parent_task_id": "parent", "root_task_id": "root"}
    before_access = SimpleNamespace(task_id="child", task_contract=before, task_metadata=lineage)
    after_access = SimpleNamespace(task_id="child", task_contract=selected, task_metadata=lineage)
    assert lineage_task_ids(before_access) == lineage_task_ids(after_access) == (
        "child", "parent", "root", "previous")
    for key in ("disabled_tools", "resource_policy", "deadline_at", "allowed_resources", "budget_profile"):
        assert selected[key] == before[key]
    assert selected["delegation_budget"]["intent_note"] == before["delegation_budget"]["intent_note"]
    assert registry._ctx.task_contract == before
    assert event["configured_subagent"]["effort"] == "high"
    assert event["requested_executor"] == "native"
    assert "effective_model_lane" not in event and "model" not in event

    saved = read_result(registry._ctx.drive_root, event["task_id"])
    assert saved["task_contract"] == selected
    task = build_scheduled_task_payload({
        **event, "tid": event["task_id"], "parent_id": "parent",
        "task_context": context, "desc": event["objective"],
    })
    assert task_input_sources(task) == "declared"
    assert task["metadata"]["task_contract"] == selected
    assert build_task_contract(json.loads(json.dumps(task)))["input_sources"] == "declared"
    assert build_task_contract({"metadata": task["metadata"]})["input_sources"] == "declared"


@pytest.mark.parametrize("options", [{}, {"input_sources": "shared"}])
def test_ordinary_child_keeps_parent_context_notes_and_attachment_route(registry, monkeypatch, options):
    import ouroboros.tools.control_scheduling as scheduling
    from ouroboros.task_results import write_task_result

    before = copy.deepcopy(registry._ctx.task_contract)
    previous = before["predecessor_authority"]
    write_task_result(registry._ctx.drive_root, "previous", "completed",
                      result=previous["result"], task_contract=previous["task_contract"])
    calls = []
    def inherit(parent, *_args, **_kwargs):
        calls.append(parent)
        return {"attachment_manifest": []}, ""
    monkeypatch.setattr(scheduling, "_materialize_child_attachment_manifest", inherit)
    result = _schedule(registry, context="CHILD_REFERENCE", **options)
    assert result.status == "ok", result.text
    assert len(calls) == 1 and calls[0] == registry._ctx.task_contract
    event = registry._ctx.pending_events[-1]
    contract = event["task_contract"]
    assert contract["context"] == "PREVIOUS_CASE_CONTEXT"
    assert contract["notes"] == "PREVIOUS_CASE_NOTES"
    assert contract["review_notes"] == "PREVIOUS_CASE_REVIEW"
    brief = contract["predecessor_authority"]
    assert brief["source"] == previous["source"]
    assert brief["authority_sha256"] == previous["authority_sha256"]
    for key in ("result", "task_contract", "verification_receipts"):
        assert key not in brief and brief["omitted_fields"][key] > 0
    assert registry._ctx.task_contract == before
    saved = json.loads(control._get_task_result(registry._ctx, brief["task_id"],
                                                include_authority=True))["authority"]
    assert saved["result"] == previous["result"]
    assert saved["task_contract"]["context"] == previous["task_contract"]["context"]
    assert saved["task_contract"]["constraints"] == previous["task_contract"]["constraints"]
    assert "PREVIOUS_CASE_RECEIPT" not in json.dumps(contract)
    assert event["context"] == "CHILD_REFERENCE"
    assert ("input_sources" in contract) == bool(options)


def test_declared_selection_inherits_to_nested_children(registry):
    registry._ctx.task_contract["input_sources"] = "declared"
    registry._ctx.task_metadata = {"task_contract": registry._ctx.task_contract}
    registry._ctx.task_depth = 1
    result = _schedule(registry, context="EXPLICIT_NESTED_FACTS")
    assert result.status == "ok", result.text
    contract = registry._ctx.pending_events[-1]["task_contract"]
    assert contract["input_sources"] == "declared"
    assert contract["context"] == "EXPLICIT_NESTED_FACTS"
    assert "PREVIOUS_CASE" not in json.dumps(contract)


def test_selected_contract_survives_existing_queue_snapshot(registry, tmp_path):
    from supervisor import queue as task_queue

    result = _schedule(registry, input_sources="declared", context="COMMON_FACTS")
    assert result.status == "ok", result.text
    event = registry._ctx.pending_events[-1]
    task = build_scheduled_task_payload({
        **event, "tid": event["task_id"], "parent_id": "parent",
        "task_context": event["context"], "desc": event["objective"],
    })
    pending, running = [task], {}
    task_queue.init(tmp_path / "queue-data")
    task_queue.init_queue_refs(pending, running, {"value": 0})
    assert task_queue.persist_queue_snapshot(reason="first-input-regression") is True
    pending.clear()
    assert task_queue.restore_pending_from_snapshot() == 1
    assert pending[0]["task_contract"] == task["task_contract"]
    assert task_input_sources(pending[0]) == "declared"
    assert build_task_contract(pending[0])["context"] == "COMMON_FACTS"


@pytest.mark.parametrize("selection", [None, "DECLARED", {}])
def test_malformed_selection_has_typed_reason_without_creating_child(registry, selection):
    result = _schedule(registry, input_sources=selection)
    assert (result.status, result.code) == ("error", "TOOL_ARG_ERROR")
    assert result.meta["reason"] == "INPUT_SOURCE_SELECTION_INVALID"
    assert registry._ctx.pending_events == []
    # The launch fence may create its lock parent; a refusal creates no child result.
    assert not list((registry._ctx.drive_root / "task_results").glob("*.json"))


def test_declared_parent_cannot_request_shared_descendant(registry):
    registry._ctx.task_contract["input_sources"] = "declared"
    result = _schedule(registry, input_sources="shared")
    assert (result.status, result.code) == ("error", "TOOL_ARG_ERROR")
    assert result.meta["reason"] == "INPUT_SOURCE_SELECTION_WIDENING"
    assert registry._ctx.pending_events == []


def test_session_route_accepts_declared_with_the_same_selected_contract(registry, monkeypatch):
    """A configured-session child (nanny plus leaf) takes the same selection an API child
    does: the selected contract is stored, inherited inputs are not materialized, and the
    child dispatches to the harness executor. No route is refused for its kind."""
    import ouroboros.tools.control_scheduling as scheduling

    monkeypatch.setattr(control, "load_settings", lambda: _settings("agent_session"))
    monkeypatch.setattr(scheduling, "_materialize_child_attachment_manifest",
                        lambda *_args, **_kwargs: pytest.fail("inherited inputs were materialized"))
    result = _schedule(registry, input_sources="declared", context="COMMON_FACTS")
    assert (result.status, result.code) == ("ok", "OK"), result.text
    event = registry._ctx.pending_events[-1]
    assert event["requested_executor"] == "harness"
    assert event["configured_subagent"]["route"]["kind"] == "agent_session"
    selected = event["task_contract"]
    assert selected["input_sources"] == "declared" and selected["context"] == "COMMON_FACTS"
    assert selected["attachment_manifest"] == []
    assert "PREVIOUS_CASE" not in json.dumps(selected)
    assert "INPUT_SOURCE_SELECTION_UNSUPPORTED" not in result.text


def test_contract_selection_is_additive_strict_and_has_consistent_precedence():
    ordinary = build_task_contract({"objective": "Work"})
    assert "input_sources" not in ordinary
    assert task_input_sources({"task_contract": ordinary}) == "shared"
    for carrier in (
        {"input_sources": "declared"},
        {"task_contract": {"input_sources": "declared"}},
        {"metadata": {"task_contract": {"input_sources": "declared"}}},
    ):
        assert task_input_sources(carrier) == "declared"
        assert build_task_contract(carrier)["input_sources"] == "declared"
    task = {"task_contract": {"input_sources": "declared"},
            "metadata": {"task_contract": {"input_sources": "shared"}}}
    assert task_input_sources(task) == build_task_contract(task)["input_sources"] == "declared"
    for invalid in (None, "", {}, "unknown"):
        with pytest.raises(ValueError, match="input_sources"):
            build_task_contract({"task_contract": {"input_sources": invalid}})
        with pytest.raises(ValueError, match="input_sources"):
            task_input_sources({"task_contract": {"input_sources": invalid}})


def test_child_builder_cannot_drop_inherited_selection():
    selected = _build_child_subagent_contract({
        "parent_contract": {"input_sources": "declared", "context": "PRIOR_CASE"},
        "context": "AUTHORED_COMMON_FACTS",
    })
    assert selected["input_sources"] == "declared"
    assert selected["context"] == "AUTHORED_COMMON_FACTS"
    with pytest.raises(ValueError, match="cannot widen"):
        _build_child_subagent_contract({
            "parent_contract": selected, "input_sources": "shared",
        })
