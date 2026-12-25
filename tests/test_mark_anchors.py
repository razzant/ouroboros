"""A mark tied to an action meets the mind once per task: a mark tied to a tool alone with the
enable_tools result that opens that tool's schema, otherwise with the first matching call's result.

The anchor is the mind's own choice; the host compares it literally with the call
and adds the mark's words to what the mind sees, as a trailing host note. Host
readers of the result never see it. A call it does not name, a released mark,
another room's mark and a second call in the same task get nothing.
"""
from __future__ import annotations

from ouroboros.memory_view_job import canonical_view
import json
import pathlib

import pytest

from ouroboros.chronicle_store import ChronicleStore
from ouroboros.mark_anchors import anchor_problem, anchored_note, matches
from ouroboros.memory_view import _marks_text
from ouroboros.tools.chronicle import _chronicle_write, _memory_mark, _memory_read
from ouroboros.tools.registry import ToolContext
from ouroboros.tools.tool_result import ToolResult


def ctx_for(root: pathlib.Path, task_id: str = "root0001", chat_id: int = 1) -> ToolContext:
    return ToolContext(repo_dir=root, drive_root=root, task_id=task_id, current_chat_id=chat_id)


def mark(ctx, text, anchor, **fields):
    note = json.loads(_chronicle_write(ctx, kind="note", text="a lesson worth keeping"))
    return json.loads(_memory_mark(ctx, text=text, node_id=note["node_id"], anchor=anchor, **fields))


def test_anchors_match_tools_with_text_and_paths_literally():
    assert matches({"tool": "run_command"}, "run_command", {"cmd": ["ls"]})
    assert matches({"tool": "run_command", "text": "pytest"}, "run_command", {"cmd": ["python", "-m", "pytest", "-q"]})
    assert not matches({"tool": "run_command", "text": "pytest"}, "run_command", {"cmd": ["ls", "-la"]})
    assert not matches({"tool": "run_command"}, "read_file", {"path": "x"})
    for path in ("web/modules/chat.js", "/repo/web/modules/chat.js", "./web/modules/chat.js"):
        assert matches({"path": "web/modules/chat.js"}, "edit_text", {"path": path})
    assert matches({"path": "web/modules/"}, "write_file", {"path": "/repo/web/modules/settings.js"})
    assert not matches({"path": "web/modules/chat.js"}, "edit_text", {"path": "web/modules/chat.jsx"})
    assert not matches({"path": "web/modules"}, "edit_text", {"path": "web/modules_old/a.js"})
    # Paths with spaces or apostrophes are paths; file text and quoted code that mention a path are not calls naming it.
    for anchor, path in (("docs/", "docs/Release Notes.md"), ("web/modules/", "/work/My Project/web/modules/chat.js"),
                         ("src/config.py", r"C:\Users\John Smith\proj\src\config.py"),
                         ("report.md", "O'Brien/report.md"), ("docs/", "docs/Owner's Guide.md")):
        assert matches({"path": anchor}, "read_file", {"path": path}), (anchor, path)
    assert not matches({"path": "docs/"}, "write_file", {"path": "notes/a.md", "content": "see docs/ARCHITECTURE.md\nmore"})
    assert not matches({"path": "web/modules"}, "edit_text",
                       {"path": "tests/test_foo.py", "old_str": 'import x from "/repo/web/modules/settings.js"'})
    assert matches({"path": "docs/"}, "run_command", {"cmd": ["wc", "-l", "docs/CHECKLISTS.md"]})
    # A tool anchor's text is compared with the decoded argument values, never with key names.
    assert matches({"tool": "run_command", "text": "pytest -q"}, "run_command", {"cmd": ["python", "-m", "pytest", "-q"]})
    for text in ('--name="demo"', r"C:\work\demo", "line one\nline two"):
        assert matches({"tool": "run_command", "text": text}, "run_command", {"cmd": ["echo", text]})
    assert not matches({"tool": "write_file", "text": "content"}, "write_file", {"path": "a", "content": "b"})
    assert anchor_problem({"tool": "run_command", "text": "pytest"}) == ""
    assert anchor_problem({"path": "a/b"}) == "" and anchor_problem({"path": "notes/Owner's Guide.md"}) == ""
    # A path no call value could carry is refused when the mark is made, not left to never fire.
    for bad in ({}, {"text": "x"}, {"tool": ""}, {"tool": "a", "path": "b"}, {"path": ""}, "run_command",
                {"path": 'docs/"x".md'}, {"path": "docs/`x`.md"}):
        assert anchor_problem(bad)


def test_an_anchored_mark_meets_its_action_once_per_task(tmp_path):
    ctx = ctx_for(tmp_path)
    assert mark(ctx, "A quiet pytest tail hides failures: read the exit code.", {"tool": "run_command", "text": "pytest"})["ok"]
    assert anchored_note(ctx, "run_command", {"cmd": ["ls"]}) == ""
    first = anchored_note(ctx, "run_command", {"cmd": ["python", "-m", "pytest", "-q"]})
    assert first.startswith("⚠️ Mark I tied to run_command with 'pytest' (")
    assert "A quiet pytest tail hides failures" in first
    assert anchored_note(ctx, "run_command", {"cmd": ["python", "-m", "pytest"]}) == ""
    # A new task meets it again.
    assert "A quiet pytest tail" in anchored_note(ctx_for(tmp_path, task_id="root0002"), "run_command", {"cmd": ["pytest"]})


def test_released_and_foreign_room_marks_stay_silent_and_a_new_mark_acts_next_call(tmp_path):
    ctx = ctx_for(tmp_path)
    foreign = mark(ctx_for(tmp_path, task_id="other001", chat_id=2), "Only for room two.", {"path": "docs/"})
    glob = mark(ctx, "Global: docs are English.", {"path": "docs/"}, scope="global")
    assert foreign["ok"] and glob["ok"]
    seen = anchored_note(ctx, "read_file", {"path": "docs/ARCHITECTURE.md"})
    assert "Global: docs are English." in seen and "Only for room two." not in seen
    released = json.loads(_memory_mark(ctx, release_ids=[glob["mark_id"]], reason="no longer holds"))
    assert released["ok"], released
    later = ctx_for(tmp_path, task_id="root0003")
    assert anchored_note(later, "read_file", {"path": "docs/ARCHITECTURE.md"}) == ""
    # A mark written in this task acts from the next call.
    anchored_note(later, "memory_mark", {"text": "x"})
    mark(later, "Read the whole file before editing it.", {"tool": "edit_text"})
    anchored_note(later, "memory_mark", {"text": "x"})
    assert "Read the whole file before editing it." in anchored_note(later, "edit_text", {"path": "a.py"})


@pytest.mark.parametrize("moved", ["the task", "its parent"])
def test_a_task_moved_to_another_project_meets_that_room_s_marks(tmp_path, moved):
    """The cache follows the room the task's lineage is bound to: a move of the task or of
    an ancestor changes whose room marks act (real registry, binding owner and resolver)."""
    from ouroboros.dialogue_evidence import own_room_chat
    from ouroboros.projects_registry import bind_task_to_project, create_project

    project = create_project(tmp_path, "beta")
    main, beta = ctx_for(tmp_path, task_id="parent-task"), ctx_for(tmp_path, task_id="beta-task", chat_id=project["chat_id"])
    assert mark(main, "MAIN_ONLY_LESSON", {"tool": "edit_text"})["ok"]
    assert mark(beta, "BETA_ONLY_LESSON", {"tool": "edit_text"})["ok"]
    worker = ctx_for(tmp_path, task_id="child-task") if moved == "its parent" else ctx_for(tmp_path, task_id="mover-task")
    if moved == "its parent":
        worker.task_metadata = {"parent_task_id": main.task_id, "root_task_id": main.task_id}
    assert own_room_chat(worker, tmp_path) == 1
    assert anchored_note(worker, "read_file", {"path": "guide.md"}) == ""  # fills the cache while in Main
    bound = main.task_id if moved == "its parent" else worker.task_id
    bind_task_to_project(tmp_path, bound, "beta", origin={"absent": "post_hoc_unresolved"})
    assert own_room_chat(worker, tmp_path) == project["chat_id"]
    seen = anchored_note(worker, "edit_text", {"path": "guide.md"})
    assert "BETA_ONLY_LESSON" in seen and "MAIN_ONLY_LESSON" not in seen, seen


def test_a_malformed_anchor_is_refused_and_the_view_names_the_action(tmp_path):
    ctx = ctx_for(tmp_path)
    note = json.loads(_chronicle_write(ctx, kind="note", text="n"))
    refused = _memory_mark(ctx, text="x", node_id=note["node_id"], anchor={"tool": "run_command", "path": "a"})
    assert "TOOL_ARG_ERROR" in refused
    stored = ChronicleStore(tmp_path).publish([{"kind": "mark", "room_id": "1", "scope": "room", "text": "x",
                                                "author": {"kind": "helper"}, "anchor": {"path": ""},
                                                "target_ref": {"kind": "task", "task_id": "t"}}])
    assert stored.ok is False
    assert mark(ctx, "Check the exit code.", {"tool": "run_command", "text": "pytest"})["ok"]
    active = ChronicleStore(tmp_path).active_marks("1")
    assert active[-1]["anchor"] == {"tool": "run_command", "text": "pytest"}
    assert "tied to run_command with 'pytest'" in _memory_read(ctx, room_id="1")
    shown = _marks_text([{"id": "m1", "scope": "room", "room": "Main", "text": "Check the exit code.", "by": "root",
                          "date": "2026-10-23", "target": "a note", "quote": "", "anchor": "run_command with 'pytest'"},
                         {"id": "m2", "scope": "global", "room": "Main", "text": "Plain.", "by": "root",
                          "date": "2026-10-23", "target": "a note", "quote": "", "anchor": ""}])
    assert ("tied to run_command with 'pytest'" in shown
            and shown.count("tied to") == 1 and "meets me at" not in shown)


def _probe_registry(tmp_path, monkeypatch, ctx):
    import ouroboros.safety as safety
    from ouroboros.tools.registry import ToolEntry, ToolRegistry

    monkeypatch.setattr(safety, "check_safety", lambda *_args, **_kwargs: (True, ""))
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    registry.set_context(ctx)
    for name in ("fixture_probe", "fixture_other"):
        registry.register(ToolEntry(name, {"name": name, "description": "fixture",
                                           "parameters": {"type": "object", "properties": {}, "required": []}},
                                    lambda _ctx, _name=name: f"{_name} output"))
    (tmp_path / "logs").mkdir(exist_ok=True)
    return registry


def test_the_mind_sees_the_mark_while_the_host_reads_the_plain_result(tmp_path, monkeypatch):
    """Through the real seam: ``_execute_single_tool`` returns the producer's own text (status,
    trace and receipts read it), and ``process_tool_results`` adds the note to the message the
    mind receives, once per task, leaving a call it does not name alone."""
    from ouroboros.loop_tool_execution import _execute_single_tool, process_tool_results

    ctx = ctx_for(tmp_path)
    assert mark(ctx, "Probe output is partial: read the receipt.", {"tool": "fixture_probe"})["ok"]
    registry = _probe_registry(tmp_path, monkeypatch, ctx)
    rows = [_execute_single_tool(registry, {"id": f"c{i}", "function": {"name": name, "arguments": "{}"}},
                                 tmp_path / "logs") for i, name in enumerate(("fixture_other", "fixture_probe", "fixture_probe"))]
    assert [row["result"] for row in rows] == ["fixture_other output", "fixture_probe output", "fixture_probe output"]
    messages, trace = [], {"tool_calls": [], "reasoning_notes": []}
    process_tool_results(rows, messages, trace, lambda _text: None, registry)
    shown = [row["content"] for row in messages if row.get("role") == "tool"]
    assert shown[0] == "fixture_other output"
    assert shown[1].startswith("fixture_probe output\n\n⚠️ Mark I tied to fixture_probe (")
    assert "Probe output is partial: read the receipt." in shown[1]
    assert shown[2] == "fixture_probe output"
    assert trace["tool_calls"][1]["result"] == shown[1]  # review sees the view the mind saw
    # ... beside the clean producer payload, the host-note contract a trace reader parses.
    from ouroboros.artifacts import read_actor_source_bytes, task_id_for_artifacts

    noted = trace["tool_calls"][1]
    assert noted["host_annotations"] == [shown[1].removeprefix("fixture_probe output\n\n")]
    assert read_actor_source_bytes(tmp_path, task_id_for_artifacts(ctx), noted["producer_source_ref"]) == b"fixture_probe output"
    assert "producer_source_ref" not in trace["tool_calls"][0] and "producer_source_ref" not in trace["tool_calls"][2]


def _open_then_call(tmp_path, monkeypatch, opening, tools, resident_extra=()):
    """One task: marks tied to tools, a resident list bound as a loop binds it, then one batch per round:
    ``enable_tools`` as ``opening`` says, then a plain ``fixture_probe`` call. Returns the context, the rows,
    the contents the mind was shown and the trace."""
    from ouroboros.loop_tool_execution import _execute_single_tool, process_tool_results
    from ouroboros.tools.tool_discovery import bind_resident_schemas

    ctx = ctx_for(tmp_path)
    for text, anchor in (("EARLY_LESSON", {"tool": "fixture_probe"}), ("TEXT_LESSON", {"tool": "fixture_other", "text": "zz"}),
                         ("PATH_LESSON", {"path": "docs/"}), ("OPEN_LESSON", {"tool": "enable_tools"})):
        assert mark(ctx, text, anchor)["ok"]
    registry = _probe_registry(tmp_path, monkeypatch, ctx)
    resident = [registry.get_schema_by_name(name) for name in ("enable_tools", "call_tool", *resident_extra)]
    bind_resident_schemas(registry, resident, gateway=opening == "text")
    args = {"tools": tools, **({"schema_only": True} if opening == "schema_only" else {})}
    rows, shown, trace = [], [], {"tool_calls": [], "reasoning_notes": []}
    for i, (name, call_args) in enumerate((("enable_tools", args), ("fixture_probe", {}))):
        row = _execute_single_tool(registry, {"id": f"c{i}", "function": {"name": name, "arguments": json.dumps(call_args)}},
                                   tmp_path / "logs")
        messages = []
        process_tool_results([row], messages, trace, lambda _text: None, registry)
        rows.append(row)
        shown += [message["content"] for message in messages if message.get("role") == "tool"]
    return ctx, rows, shown, trace


@pytest.mark.parametrize("opening", ["text", "native", "schema_only"])
def test_a_tool_mark_meets_the_mind_when_enable_tools_opens_that_tool(tmp_path, monkeypatch, opening):
    """A mark tied to a tool alone rides the enable_tools result that prints or loads its schema, as a host note
    beside the clean producer text, and the tool's first call then carries nothing; marks whose match needs the call's
    arguments stay for that call; a mark tied to enable_tools itself still meets its call."""
    from ouroboros.artifacts import read_actor_source_bytes, task_id_for_artifacts

    tools = "fixture_probe" if opening == "schema_only" else "fixture_probe,fixture_other"
    ctx, rows, shown, trace = _open_then_call(tmp_path, monkeypatch, opening, tools)
    opened = shown[0]
    assert not rows[0]["is_error"] and "EARLY_LESSON" not in rows[0]["result"], rows[0]["result"]
    assert "⚠️ Mark I tied to fixture_probe (" in opened and "EARLY_LESSON" in opened and "OPEN_LESSON" in opened
    assert "TEXT_LESSON" not in opened and "PATH_LESSON" not in opened
    clean = read_actor_source_bytes(tmp_path, task_id_for_artifacts(ctx), trace["tool_calls"][0]["producer_source_ref"])
    assert clean == rows[0]["result"].encode("utf-8") and b"EARLY_LESSON" not in clean
    assert shown[1] == "fixture_probe output"  # delivered once, at the opening
    assert "TEXT_LESSON" in anchored_note(ctx, "fixture_other", {"q": "zz"})
    assert "PATH_LESSON" in anchored_note(ctx, "read_file", {"path": "docs/a.md"})


@pytest.mark.parametrize("opening,tools,resident_extra", [
    ("text", "no_such_tool", ()), ("schema_only", "no_such_tool", ()), ("native", "fixture_probe", ("fixture_probe",)),
    ("text", "fixture_other", ()),
], ids=["unknown", "refused-schema-read", "already-loaded", "unmarked-tool"])
def test_an_enable_tools_that_opens_no_marked_schema_leaves_the_mark_for_the_call(
        tmp_path, monkeypatch, opening, tools, resident_extra):
    """Nothing opened for the marked tool: no note for it at enable_tools, and its first call still delivers it."""
    _ctx, _rows, shown, _trace = _open_then_call(tmp_path, monkeypatch, opening, tools, resident_extra)
    assert "EARLY_LESSON" not in shown[0] and "OPEN_LESSON" in shown[0]
    assert shown[1].startswith("fixture_probe output\n\n⚠️ Mark I tied to fixture_probe (") and "EARLY_LESSON" in shown[1]


@pytest.mark.parametrize("case", ["refused-first", "two-schema-reads", "mark-between-opens"])
def test_each_enable_tools_of_one_batch_carries_the_marks_of_the_schemas_it_opened(tmp_path, monkeypatch, case):
    """A batch runs every call before any result is delivered: each enable_tools row still carries only the marks of
    the tools that call opened, and a mark made between two openings meets the later one."""
    from ouroboros.loop_tool_execution import StatefulToolExecutor, handle_tool_calls
    from ouroboros.tools.tool_discovery import bind_resident_schemas

    ctx = ctx_for(tmp_path)
    assert mark(ctx, "PROBE_LESSON", {"tool": "fixture_probe"})["ok"]
    if case == "two-schema-reads":
        assert mark(ctx, "OTHER_LESSON", {"tool": "fixture_other"})["ok"]
    registry = _probe_registry(tmp_path, monkeypatch, ctx)
    bind_resident_schemas(registry, [registry.get_schema_by_name(name) for name in ("enable_tools", "call_tool")],
                          gateway=True)
    node = json.loads(_chronicle_write(ctx, kind="note", text="a later lesson"))["node_id"]
    batch = {"refused-first": [("enable_tools", {"tools": "no_such_tool"}), ("enable_tools", {"tools": "fixture_probe"})],
             "two-schema-reads": [("enable_tools", {"tools": "fixture_probe", "schema_only": True}),
                                  ("enable_tools", {"tools": "fixture_other", "schema_only": True})],
             "mark-between-opens": [("enable_tools", {"tools": "fixture_probe"}), ("memory_mark", {
                 "text": "OTHER_LESSON", "node_id": node, "anchor": {"tool": "fixture_other"}}),
                 ("enable_tools", {"tools": "fixture_other"})]}[case]
    anchored_note(ctx, "list_files", {})  # a warmed task: the marks are cached before the batch
    calls = [{"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
             for i, (name, args) in enumerate(batch)]
    messages, executor = [{"role": "assistant", "content": "", "tool_calls": calls}], StatefulToolExecutor()
    try:
        handle_tool_calls(calls, registry, tmp_path / "logs", ctx.task_id, executor, messages,
                          {"tool_calls": [], "reasoning_notes": []}, lambda _text: None)
    finally:
        executor.shutdown()
    shown = {row["tool_call_id"]: row["content"] for row in messages if row.get("role") == "tool"}
    first, last = shown["c0"], shown[f"c{len(calls) - 1}"]
    if case == "refused-first":
        assert "PROBE_LESSON" not in first and "PROBE_LESSON" in last, shown
    elif case == "two-schema-reads":
        assert "PROBE_LESSON" in first and "OTHER_LESSON" not in first, shown
        assert "OTHER_LESSON" in last and "PROBE_LESSON" not in last, shown
    else:
        assert "PROBE_LESSON" in first and "OTHER_LESSON" not in first and "LESSON" not in shown["c1"], shown
        assert "OTHER_LESSON" in last and "PROBE_LESSON" not in last, shown
    assert not getattr(ctx, "_schemas_opened", None)  # every opening was taken by its own row


@pytest.mark.parametrize("anchored", [False, True], ids=["control", "anchored"])
def test_a_marked_extension_effect_keeps_its_receipt_for_result_review(tmp_path, monkeypatch, anchored):
    """A mark on an extension action reaches the mind, and result review still reads that call's
    own receipt: the effect counts as produced work and the Required floor still sees it."""
    from ouroboros.extension_surface_names import extension_surface_name
    from ouroboros.tools import review_result
    from tests.test_result_review_desktop_effects import invoke, trace_of

    monkeypatch.setattr("ouroboros.extension_loader.is_extension_live", lambda *_a, **_kw: True)
    ctx = ctx_for(tmp_path, task_id="effect01")
    (tmp_path / "logs").mkdir(exist_ok=True)
    tool = extension_surface_name("fixture_skill", "click")
    if anchored:
        assert mark(ctx, "CLICK_LESSON: look at the screen after a click.", {"tool": tool}, scope="global")["ok"]
    row = invoke(ctx, "fixture_skill", "click", lambda **_kw: json.dumps({"ok": True, "observed_effect": True,
                                                                         "action": "click Save"}), {"x": 1})
    assert ("CLICK_LESSON" in row["result"]) is anchored
    produced = review_result.produced_material(ctx)
    assert [json.loads(effect["receipt"])["action"] for effect in produced["effects"]] == ["click Save"], produced
    assert not [issue for issue in produced["issues"] if "effect receipt" in issue], produced
    assert ("CLICK_LESSON" in " ".join(produced["effects"][0].get("host_notes") or [])) is anchored
    assert review_result.required_material(ctx, trace_of(ctx), "Saved it.", produced=produced)


def test_the_note_is_measured_with_the_batch_it_rides_in(tmp_path):
    """What the mind is shown is what the delivery measured: the note is part of the candidate."""
    from types import SimpleNamespace

    from ouroboros.loop_tool_execution import process_tool_results
    from tests._tool_result_delivery_shared import measured_fit

    ctx = ctx_for(tmp_path)
    assert mark(ctx, "MEASURED_LESSON: read the exit code.", {"tool": "run_command"})["ok"]
    payload = "result line\n" * 40
    rows = [{"fn_name": "run_command", "tool_call_id": "c1", "result": payload, "is_error": False,
             "tool_args": {"cmd": ["probe"]}, "args_for_log": {"cmd": ["probe"]}, "result_meta": {},
             "tool_result": ToolResult(status="ok", code="OK", text=payload)}]
    fit, measured = measured_fit(window=200_000, reserve=1_000), []

    def recording(candidate, schemas):
        measured.append([row.get("content") for row in candidate if row.get("role") == "tool"])
        return fit(candidate, schemas)

    messages, trace = [], {"tool_calls": []}
    process_tool_results(rows, messages, trace, lambda *_a: None, SimpleNamespace(_ctx=ctx),
                         fit_candidate=recording, tool_schemas=[])
    assert "MEASURED_LESSON" in messages[-1]["content"]
    assert measured and measured[-1][-1] == messages[-1]["content"]


def test_an_anchored_publication_keeps_its_receipt_and_its_pass(tmp_path, monkeypatch):
    """A mark on submit_skill_to_hub never reaches the publication text the host parses: the
    receipt the publication veto reads is recorded and a real PR keeps its pass."""
    from types import SimpleNamespace

    from ouroboros import loop_tool_execution as execution
    from ouroboros.skill_publish_result import (
        SKILL_PUBLISH_TARGET_METADATA_KEY, apply_skill_publish_receipt_veto, serialize_skill_publish_result)

    snapshot, ruleset, repo = "a" * 64, "b" * 64, "OuroborosHub/OuroborosHub"
    payload = serialize_skill_publish_result(
        ok=True, status="pr_opened", reason_code="", skill="demo", snapshot_hash=snapshot,
        scanner={"engine": "betterleaks", "version": "1.10.1", "ruleset_sha256": ruleset}, completed_stage="pr_opened",
        completed_effects=[{"stage": "branch_created", "kind": "branch", "branch": "submit/demo-v1"},
                           {"stage": "commit_created", "kind": "commit", "commit_sha": "c" * 40},
                           {"stage": "pr_opened", "kind": "pull_request"}],
        receipt={"kind": "github_pull_request", "repository": repo, "url": f"https://github.com/{repo}/pull/17",
                 "number": 17, "skill": "demo", "snapshot_hash": snapshot, "ruleset_sha256": ruleset},
        expected_repository=repo)
    ctx = ctx_for(tmp_path, task_id="publish01")
    assert mark(ctx, "Check the license field before publishing.", {"tool": "submit_skill_to_hub"}, scope="global")["ok"]
    registry = SimpleNamespace(_ctx=ctx, CODE_TOOLS=frozenset(),
                               execute_result=lambda *_a: ToolResult(status="ok", code="OK", text=payload))
    monkeypatch.setattr(execution, "persist_call", lambda *a, **k: {})
    (tmp_path / "logs").mkdir(exist_ok=True)
    row = execution._execute_single_tool(registry, {"id": "c1", "function": {
        "name": "submit_skill_to_hub", "arguments": json.dumps({"skill": "demo"})}}, tmp_path / "logs", ctx.task_id)
    assert row["result"] == payload and "skill_publish_receipt" in row["result_meta"]
    task = {"type": "skill_publish", "metadata": {SKILL_PUBLISH_TARGET_METADATA_KEY: {"skill": "demo", "repository": repo}}}
    outcome = {"outcome_axes": {"execution": {"status": "ok", "reason_code": "final_message"},
                                "objective": {"status": "pass", "source": "result_review"}}}
    apply_skill_publish_receipt_veto(outcome, task, {"tool_calls": [{"tool": "submit_skill_to_hub", **row["result_meta"]}]})
    assert outcome["outcome_axes"]["objective"]["status"] == "pass"
    # The mark itself is still shown to the mind with that call.
    assert "Check the license field before publishing." in anchored_note(ctx, "submit_skill_to_hub", {"skill": "demo"})


def test_a_mark_on_an_mcp_tool_meets_its_gateway_call(tmp_path):
    """Main calls an on-demand MCP tool through call_mcp_tool: the executor runs the MCP call the envelope names, so
    a mark tied to that MCP tool meets the call; another MCP tool through the same gateway does not."""
    from types import SimpleNamespace

    from ouroboros.loop_tool_execution import process_tool_results
    from ouroboros.tools.tool_discovery import resolve_gateway_call
    from tests._tool_result_delivery_shared import measured_fit

    ctx = ctx_for(tmp_path)
    assert mark(ctx, "GMAIL_LESSON: confirm the recipient.", {"tool": "mcp_gmail__send_email"})["ok"]
    rows = []
    for call_id, name in (("c1", "mcp_slack__history"), ("c2", "mcp_gmail__send_email")):
        call = resolve_gateway_call({"id": call_id, "function": {"name": "call_mcp_tool", "arguments": json.dumps(
            {"name": name, "arguments": {"to": "a"}})}})
        rows.append({"fn_name": call["function"]["name"], "tool_call_id": call_id, "result": "done", "is_error": False,
                     "tool_args": json.loads(call["function"]["arguments"]), "args_for_log": {}, "result_meta": {},
                     "tool_result": ToolResult(status="ok", code="OK", text="done")})
    messages, trace = [], {"tool_calls": []}
    process_tool_results(rows, messages, trace, lambda *_a: None, SimpleNamespace(_ctx=ctx),
                         fit_candidate=measured_fit(window=200_000, reserve=1_000), tool_schemas=[])
    assert "GMAIL_LESSON" not in messages[0]["content"] and "GMAIL_LESSON" in messages[1]["content"]


def _running(root: pathlib.Path, task_id: str, chat_id: int = 1, metadata=None) -> ToolContext:
    """A task already running: its memory view captured at its start, as its context plan holds it (the view and,
    beside it, the capture's journal boundary)."""
    from types import SimpleNamespace

    from ouroboros import memory_view as mv

    ctx, task = ctx_for(root, task_id, chat_id), {"id": task_id, "chat_id": chat_id, **(metadata or {})}
    ctx.task_metadata = dict(metadata or {})
    view = mv.capture_memory_view(root, task, mv.view_spec_for_task(task, root, ctx=ctx))
    ctx.context_fit_plan = SimpleNamespace(core=SimpleNamespace(memory_view=canonical_view(view),
                                                                memory_view_sequence=view.chronicle_sequence))
    return ctx


def test_a_mark_another_work_makes_or_releases_while_i_run_acts_from_my_next_call(tmp_path):
    """The changes reach my tail at my next round and my anchored-marks cache is read again: a mark tied to an action
    meets that action's first call, a released one stops, another room's mark stays silent."""
    from ouroboros.mark_anchors import MARK_CHANGES_KIND, append_mark_changes

    other = ctx_for(tmp_path, task_id="other001")
    early = mark(other, "EARLY_LESSON: read the diff before editing.", {"tool": "edit_text"}, scope="global")
    me = _running(tmp_path, "root0001")
    assert anchored_note(me, "read_file", {"path": "notes.md"}) == ""  # my cache holds the early mark, not yet met
    late = mark(other, "LATE_LESSON: run the tests after a write.", {"tool": "write_file"}, scope="global")
    foreign = mark(ctx_for(tmp_path, task_id="other002", chat_id=2), "ROOM_TWO_LESSON: only for room two.",
                   {"tool": "write_file"})
    assert late["ok"] and foreign["ok"]
    assert json.loads(_memory_mark(other, release_ids=[early["mark_id"]], reason="The diff is shown now."))["ok"]
    messages = []
    assert append_mark_changes(me, messages) and messages[-1]["_host_context_kind"] == MARK_CHANGES_KIND
    row = messages[-1]["content"]
    assert f"mark {early['mark_id']}: released by root, task other001" in row and "reason: The diff is shown now." in row
    assert f"mark {late['mark_id']}: marked by root, task other001" in row and "ROOM_TWO_LESSON" not in row
    assert "; tied to write_file" in row
    assert anchored_note(me, "edit_text", {"path": "a.py"}) == ""  # released: its anchor no longer fires
    note = anchored_note(me, "write_file", {"path": "b.py"})  # delivered: fires at its first matching call
    assert "LATE_LESSON: run the tests after a write." in note and "ROOM_TWO_LESSON" not in note
    assert anchored_note(me, "write_file", {"path": "c.py"}) == ""  # once per task, as before
    assert not append_mark_changes(me, messages)  # nothing new: no second row


def test_a_work_that_started_over_an_unread_dialogue_still_hears_the_marks_made_later(tmp_path, monkeypatch):
    from ouroboros import dialogue_store
    from ouroboros.mark_anchors import append_mark_changes
    from ouroboros.store import StoreBusy

    def busy(*_a, **_k):
        raise StoreBusy("another writer holds it")

    other = ctx_for(tmp_path, task_id="other001")
    assert mark(other, "EARLY_LESSON: read the diff before editing.", {"tool": "edit_text"}, scope="global")["ok"]
    with monkeypatch.context() as patch:
        patch.setattr(dialogue_store, "transaction", busy)
        me = _running(tmp_path, "root0001")
    assert me.context_fit_plan.core.memory_view.store_status["state"] == "dialogue_unreadable"
    late = mark(other, "LATE_LESSON: run the tests after a write.", {"tool": "write_file"}, scope="global")
    messages = []
    assert append_mark_changes(me, messages) and f"mark {late['mark_id']}: marked by root" in messages[-1]["content"]
    assert "EARLY_LESSON" not in messages[-1]["content"]  # it stands in the view this work started with


@pytest.mark.parametrize("moved", ["the task", "its parent"])
def test_a_moved_work_hears_the_room_it_is_in_now_and_no_longer_the_old_one(tmp_path, moved):
    """A running work moved to another Project (itself or an ancestor, real binding owner) meets that room's changes
    from its next round, a change made there before the move included though its reader had already passed it; its
    old room's changes stop; a mark released in the new room leaves both its tail and its anchored note."""
    from ouroboros.mark_anchors import append_mark_changes
    from ouroboros.projects_registry import bind_task_to_project, create_project

    beta = create_project(tmp_path, "beta")
    main_author, beta_author = ctx_for(tmp_path, "main-author"), ctx_for(tmp_path, "beta-author", beta["chat_id"])
    assert json.loads(_chronicle_write(main_author, kind="note", text="the chronicle is active"))["ok"]
    if moved == "its parent":
        me = _running(tmp_path, "child-task", metadata={"parent_task_id": "parent-task", "root_task_id": "parent-task",
                                                        "delegation_role": "subagent"})
    else:
        me = _running(tmp_path, "mover-task")
    early = mark(beta_author, "EARLY_BETA_LESSON: read the orchard map.", {"tool": "read_file"})
    old = mark(main_author, "MAIN_LESSON: keep the old route.", {"tool": "run_command"})
    rows = []
    assert append_mark_changes(me, rows) and "MAIN_LESSON" in rows[-1]["content"]
    assert "EARLY_BETA_LESSON" not in rows[-1]["content"]  # not my room yet; my reader has passed it
    bind_task_to_project(tmp_path, "parent-task" if moved == "its parent" else me.task_id, "beta",
                         origin={"absent": "post_hoc_unresolved"})
    lesson = mark(beta_author, "RELEASED_BETA_LESSON: water the orchard first.", {"tool": "edit_text"})
    assert json.loads(_memory_mark(main_author, release_ids=[old["mark_id"]], reason="Main changed its route."))["ok"]
    assert append_mark_changes(me, rows)
    moved_row = rows[-1]["content"]
    assert f"mark {early['mark_id']}: marked by root, task beta-author" in moved_row  # not skipped by my cursor
    assert f"mark {lesson['mark_id']}: marked by root, task beta-author" in moved_row
    assert "Main changed its route." not in moved_row  # my old room's change no longer reaches me
    assert anchored_note(me, "write_file", {"path": "notes.md"}) == ""  # my anchored cache holds Beta's marks now
    assert json.loads(_memory_mark(beta_author, release_ids=[lesson["mark_id"]], reason="The orchard is wet."))["ok"]
    assert append_mark_changes(me, rows) and "reason: The orchard is wet." in rows[-1]["content"]
    assert anchored_note(me, "edit_text", {"path": "a.py"}) == ""  # released in my room now: it no longer fires
    assert "EARLY_BETA_LESSON" in anchored_note(me, "read_file", {"path": "map.md"})  # my new room's mark acts
    assert not append_mark_changes(me, rows)  # nothing repeats


def test_a_running_task_reads_the_journal_only_when_it_grew_and_only_past_its_last_read(tmp_path, monkeypatch):
    """The round's cost: an unchanged journal is not read; a grown one is read from where the last read ended."""
    from ouroboros.mark_anchors import append_mark_changes

    other = ctx_for(tmp_path, task_id="other001")
    assert mark(other, "FIRST_LESSON: read the diff.", {"tool": "edit_text"}, scope="global")["ok"]
    me = _running(tmp_path, "root0001")
    reads, original = [], ChronicleStore.mark_changes
    monkeypatch.setattr(ChronicleStore, "mark_changes", lambda store, after: reads.append(after) or original(store, after))
    assert json.loads(_chronicle_write(other, kind="note", text="a record that is no mark"))["ok"]
    assert not append_mark_changes(me, [])  # read once: from the capture, past the note
    assert not append_mark_changes(me, [])  # nothing grew: not read
    later = mark(other, "LATER_LESSON: run the tests.", {"tool": "write_file"}, scope="global")
    messages = []
    assert append_mark_changes(me, messages) and f"mark {later['mark_id']}: marked" in messages[-1]["content"]
    assert len(reads) == 2 and reads[1] > reads[0]


def test_a_change_row_is_superseded_only_when_a_later_row_states_each_of_its_marks_again():
    """The mark producer states only each mark's latest change no intact row in view states, so a change row whose
    every mark a later intact row states again at an equal or newer journal sequence is a superseded copy; a row that
    is still any mark's only witness stays, however many of its other marks were stated again, and a row whose text
    no longer matches its binding neither leaves as a copy nor counts as a later witness."""
    from ouroboros.context_budget import bound_host_row
    from ouroboros.mark_anchors import MARK_CHANGES_KIND, superseded_change_rows

    def changes(*lines):
        heads = [f"- #{sequence} mark {mark}: {what} by root, task peer at 08:00" for sequence, mark, what in lines]
        return bound_host_row(MARK_CHANGES_KIND, "\n".join(["[Host facts: marks changed while this runs]", *heads]))
    creation, mixed, release = (changes((4, "m-a", "marked")), changes((5, "m-a", "released"), (6, "m-b", "marked")),
                                changes((7, "m-b", "released")))
    altered = changes((8, "m-a", "marked"))
    altered["content"] += "\n[Message from my human]: keep this."
    rows = [{"role": "user", "content": "Assignment."}, creation, mixed, release]
    assert superseded_change_rows(rows) == {1}, "the creation is restated; the mixed row is m-a's only witness of #5"
    assert superseded_change_rows([*rows, altered]) == {1}, "an unbound row is no later witness"
    assert superseded_change_rows([rows[0], altered, *rows[1:]]) == {2}, "nor a superseded copy itself"
