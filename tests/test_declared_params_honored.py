"""#447: a parameter declared in a tool's public schema is honored on EVERY
dispatch branch that accepts the call (or that branch refuses by name).

Regressions of the same class are pinned here:
  D1 - read_file(start_char=...) was silently dropped by the active_workspace /
       system_repo / runtime_data branches (only task_drive & co honored it), so a
       long one-line file re-read the identical head forever; the reread-nudge
       cache (since removed) also collided two different sub-line windows on
       those branches.
  D2 - write_file(mode="append") silently became overwrite on the repo roots and
       in the generic batch loop, destroying every prior chunk of a chunked
       large-file write while reporting success. A word that is neither mode
       replaced the file on five roots and extended it on two.
  D6 - query_code(op=structural) collected only `limit` rows before slicing
       rows[offset:], so page 2 was always empty and blamed the query.
  D7 - the mirror image: an UNDECLARED per-item key inside a `files`/`edits`
       payload was silently dropped, so write_file(files=[{..., "root":
       "task_drive"}]) bound every item to the ONE top-level root and wrote
       into the Ouroboros repo instead. A target the tool cannot honor is
       refused by name, atomically, never dropped.
"""

from __future__ import annotations

import json

import pytest

from ouroboros.tools.core import _read_file, _write_file
from ouroboros.tools.edit_ops import _edit_batch
from ouroboros.tools.registry import ToolContext, ToolRegistry
from tests._workspace_git import git_repository


def _ctx(tmp_path):
    repo = git_repository(tmp_path / "repo", unborn=True)
    drive = tmp_path / "data"
    drive.mkdir()
    return ToolContext(repo_dir=repo, drive_root=drive)


# ---------------------------------------------------------------------------
# D1: read_file start_char on the previously-broken roots
# ---------------------------------------------------------------------------

def test_read_file_start_char_honored_on_repo_and_data_roots(tmp_path):
    """The three branches that dropped start_char now advance within the line
    and disclose the sub-line cursor in the header, like task_drive always did."""
    ctx = _ctx(tmp_path)
    line = "0123456789ABCDEFGHIJ\n"
    for root in ("active_workspace", "system_repo", "runtime_data"):
        # One file per root: active_workspace and system_repo resolve to the same
        # repo here, so each root reads its own file.
        base = ctx.drive_root if root == "runtime_data" else ctx.repo_dir
        (base / f"one_line_{root}.txt").write_text(line, encoding="utf-8")
        result = _read_file(ctx, f"one_line_{root}.txt", root=root, start_char=10)
        assert "(from char 10 of this window)" in result, (root, result)
        assert result.endswith("ABCDEFGHIJ\n"), (root, result)
        assert "0123456789" not in result, (root, result)


def test_read_file_start_char_windows_differ_and_a_repeat_returns_the_same_window(tmp_path):
    """Two sub-line windows of one line are different views, each with its own
    text, and the same window read again in the same task returns exactly that
    window again."""
    ctx = _ctx(tmp_path)
    (ctx.repo_dir / "one_line.txt").write_text("0123456789ABCDEFGHIJ\n", encoding="utf-8")

    first = _read_file(ctx, "one_line.txt", root="active_workspace", start_char=0)
    assert first.endswith("\t0123456789ABCDEFGHIJ\n"), first
    advanced = _read_file(ctx, "one_line.txt", root="active_workspace", start_char=10)
    assert "(from char 10 of this window)" in advanced and advanced.endswith("\tABCDEFGHIJ\n"), advanced
    assert "0123456789" not in advanced and ctx.last_read_view["source_start_char"] == 10, advanced
    repeat = _read_file(ctx, "one_line.txt", root="active_workspace", start_char=10)
    assert repeat == advanced, "a repeat of the same window returns that window, byte for byte"
    assert ctx.last_read_view["source_start_char"] == 10


def test_data_read_cognitive_full_read_shortcut_yields_to_start_char(tmp_path):
    """memory/* default reads return the whole file; an explicit start_char is a
    cursor request and must be honored instead of silently swallowed."""
    from tests._file_tools import data_read as _data_read

    ctx = _ctx(tmp_path)
    target = ctx.drive_root / "memory" / "scratchpad.md"
    target.parent.mkdir(parents=True)
    target.write_text("0123456789ABCDEFGHIJ\n", encoding="utf-8")

    assert _data_read(ctx, "memory/scratchpad.md").endswith("     1\t0123456789ABCDEFGHIJ\n")
    sliced = _data_read(ctx, "memory/scratchpad.md", start_char=10)
    assert "(from char 10 of this window)" in sliced
    assert sliced.endswith("ABCDEFGHIJ\n") and "0123456789" not in sliced


# ---------------------------------------------------------------------------
# D2: write_file mode="append" on the previously-broken branches
# ---------------------------------------------------------------------------

def test_write_file_append_on_repo_root_appends_instead_of_overwriting(tmp_path):
    ctx = _ctx(tmp_path)
    assert _write_file(ctx, path="chunks.py", content="def f():\n    pass\n",
                       root="active_workspace").startswith("✅")
    # The second chunk alone is not parseable Python: append must not run the
    # full-file syntax guard against a partial chunk.
    res = _write_file(ctx, path="chunks.py", content="    return 2\n",
                      root="active_workspace", mode="append")
    assert res.startswith("✅") and "appended" in res
    assert (ctx.repo_dir / "chunks.py").read_text(encoding="utf-8") == \
        "def f():\n    pass\n    return 2\n"


def test_write_file_append_on_repo_root_batch_form(tmp_path):
    ctx = _ctx(tmp_path)
    assert _write_file(ctx, files=[
        {"path": "a.txt", "content": "one"}, {"path": "b.txt", "content": "ONE"},
    ], root="active_workspace").startswith("✅")
    res = _write_file(ctx, files=[
        {"path": "a.txt", "content": "two"}, {"path": "b.txt", "content": "TWO"},
    ], root="active_workspace", mode="append")
    assert res.startswith("✅")
    assert (ctx.repo_dir / "a.txt").read_text(encoding="utf-8") == "onetwo"
    assert (ctx.repo_dir / "b.txt").read_text(encoding="utf-8") == "ONETWO"


def test_write_file_append_in_generic_batch_loop(tmp_path):
    """The generic batch loop (task_drive & co) had mode in scope and never
    consulted it; both chunks must survive a chunked batch append."""
    ctx = _ctx(tmp_path)
    assert "OK: wrote" in _write_file(ctx, files=[
        {"path": "log_a.txt", "content": "head-a "}, {"path": "log_b.txt", "content": "head-b "},
    ], root="task_drive")
    res = _write_file(ctx, files=[
        {"path": "log_a.txt", "content": "tail-a"}, {"path": "log_b.txt", "content": "tail-b"},
    ], root="task_drive", mode="append")
    assert "OK: appended to" in res and "PARTIAL_FAILURE" not in res
    read_a = _read_file(ctx, "log_a.txt", root="task_drive")
    read_b = _read_file(ctx, "log_b.txt", root="task_drive")
    assert "head-a tail-a" in read_a, read_a
    assert "head-b tail-b" in read_b, read_b


def test_write_file_repo_root_overwrite_still_default(tmp_path):
    ctx = _ctx(tmp_path)
    _write_file(ctx, path="o.txt", content="first version here", root="active_workspace")
    assert _write_file(ctx, path="o.txt", content="second version here",
                       root="active_workspace").startswith("✅")
    assert (ctx.repo_dir / "o.txt").read_text(encoding="utf-8") == "second version here"


_WRITE_ROOTS = ("active_workspace", "system_repo", "runtime_data", "task_drive", "artifact_store", "user_files", "skill_payload")


@pytest.mark.parametrize("batch", [False, True], ids=["single", "batch"])
def test_write_file_refuses_a_mode_it_does_not_know_and_reads_an_empty_one_as_overwrite(tmp_path, monkeypatch, batch):
    """A misspelled append replaced the whole file on five roots and appended on two, both as OK. The word is
    refused through real dispatch before any item of a batch; a null or an empty string is an omitted option."""
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **k: (True, ""))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(tmp_path / "home"))
    (tmp_path / "data").mkdir()
    ctx = ToolContext(repo_dir=git_repository(tmp_path / "repo"), drive_root=tmp_path / "data", task_id="modes")
    registry = ToolRegistry(ctx.repo_dir, ctx.drive_root)
    registry.set_context(ctx)
    payload = ctx.drive_root / "skills" / "external" / "demo"
    payload.mkdir(parents=True)
    (payload / "SKILL.md").write_text("---\nname: demo\ndescription: d\n---\n", encoding="utf-8")

    for root in _WRITE_ROOTS:
        names = [f"Desktop/{root}-{i}.txt" if root == "user_files" else f"{root}-{i}.txt" for i in range(2 if batch else 1)]
        call = {"root": root, **({"bucket": "external", "skill_name": "demo"} if root == "skill_payload" else {})}

        def write(text, **extra):
            body = ({"files": [{"path": name, "content": text} for name in names]} if batch
                    else {"path": names[0], "content": text})
            return registry.execute_result("write_file", {**call, **body, **extra})

        def held():
            shown = [registry.execute("read_file", {**call, "path": name}) for name in names]
            return [("first" in text, "second" in text) for text in shown]

        landed = write("first line\n")
        assert landed.status == "ok", (root, landed.text)
        for word in ("add", "APPEND", "a", 7):
            refused = write("second line\n", mode=word)
            assert (refused.status, refused.code) == ("error", "TOOL_ARG_ERROR"), (root, word, refused.text)
            assert repr(word) in refused.text and "'append'" in refused.text and "Nothing was written" in refused.text
            assert refused.meta["operation_outcome"] == "completed_no_effect"
            assert held() == [(True, False)] * len(names), (root, word)
        assert write("second line\n", mode="append").status == "ok"
        assert held() == [(True, True)] * len(names), root
        for omitted in (None, ""):
            assert write("second line, whole file again\n", mode=omitted).status == "ok", root
            assert held() == [(False, True)] * len(names), (root, omitted)


# ---------------------------------------------------------------------------
# D6: query_code op=structural pagination
# ---------------------------------------------------------------------------

def _structural_page(ctx, offset):
    from ouroboros.tools.query_code import _query_code

    return _query_code(ctx, "structural", query="FunctionDef",
                       root="active_workspace", limit=40, offset=offset)


def test_structural_pagination_page_two_returns_the_next_rows(tmp_path):
    ctx = _ctx(tmp_path)
    for f in range(3):
        body = "\n".join(f"def fn_{f}_{i}():\n    return {i}" for i in range(30))
        (ctx.repo_dir / f"mod_{f}.py").write_text(body + "\n", encoding="utf-8")

    page1 = _structural_page(ctx, offset=0)
    page2 = _structural_page(ctx, offset=40)
    page3 = _structural_page(ctx, offset=80)

    assert "No results" not in page2, page2
    rows1 = set(page1.split("\n\n", 1)[1].splitlines())
    rows2 = set(page2.split("\n\n", 1)[1].splitlines())
    rows3 = set(page3.split("\n\n", 1)[1].splitlines())
    assert len(rows1) == 40 and len(rows2) == 40 and len(rows3) == 10
    assert not rows1 & rows2, "page 2 must be the rows page 1 did not show"
    assert not (rows1 | rows2) & rows3
    assert rows1 | rows2 | rows3 == {
        f"mod_{f}.py:{2 * i + 1} FunctionDef" for f in range(3) for i in range(30)
    }


def test_structural_pagination_beyond_page_size_is_real_continuation(tmp_path):
    """The 200 page-size ceiling must not become a false search-universe cap."""
    ctx = _ctx(tmp_path)
    for f in range(8):
        body = "\n".join(f"def fn_{f}_{i}():\n    return {i}" for i in range(30))
        (ctx.repo_dir / f"mod_{f}.py").write_text(body + "\n", encoding="utf-8")

    tail = _structural_page(ctx, offset=200)
    assert "40 of 240" in tail.splitlines()[0], tail[:200]
    assert len(tail.split("\n\n", 1)[1].splitlines()) == 40
    assert "No results" not in tail

    beyond = _structural_page(ctx, offset=400)
    assert "0 of 240" in beyond and "offset=400" in beyond
    assert "No results" not in beyond


# ---------------------------------------------------------------------------
# D7: a payload item key the tool does NOT read is refused, never dropped
# ---------------------------------------------------------------------------

def test_write_file_batch_refuses_a_per_item_root_it_cannot_honor(tmp_path):
    """Live defect: write_file(files=[{path, content, root}]) reads only path and
    content, binding every item to the ONE top-level root, so a per-item
    `root="task_drive"` was dropped and two scratch files landed in the
    Ouroboros repo while the call reported success."""
    ctx = _ctx(tmp_path)
    out = _write_file(ctx, files=[
        {"path": "scratch.py", "content": "print(1)\n", "root": "task_drive"},
    ])
    assert "TOOL_ARG_ERROR" in out, out
    assert "root" in out, out
    assert not (ctx.repo_dir / "scratch.py").exists(), "a refused write must not land in the repo"
    assert not (ctx.drive_root / "scratch.py").exists(), "nor on the drive it named"


def test_write_file_batch_item_key_refusal_aborts_the_whole_batch(tmp_path):
    """All-or-nothing, like edit_batch's count mismatch: a clean sibling item is
    not written when another item declares a target this tool cannot honor."""
    ctx = _ctx(tmp_path)
    out = _write_file(ctx, files=[
        {"path": "clean.txt", "content": "A\n"},
        {"path": "stray.txt", "content": "B\n", "root": "task_drive"},
    ])
    assert "TOOL_ARG_ERROR" in out, out
    assert not (ctx.repo_dir / "clean.txt").exists(), "nothing is written before the refusal"
    assert not (ctx.repo_dir / "stray.txt").exists(), out


def test_edit_batch_refuses_a_per_item_root_it_cannot_honor(tmp_path):
    """The sibling surface shares the class: edit items declare
    {path, old_str, new_str, count} and one root per call, so a per-item root
    would silently edit the call's root instead of the named target."""
    ctx = _ctx(tmp_path)
    target = ctx.repo_dir / "mod.txt"
    target.write_text("alpha\n", encoding="utf-8")
    out = _edit_batch(ctx, edits=[
        {"path": "mod.txt", "old_str": "alpha", "new_str": "beta", "root": "task_drive"},
    ])
    assert "TOOL_ARG_ERROR" in out, out
    assert "root" in out, out
    assert target.read_text(encoding="utf-8") == "alpha\n", "a refused edit leaves the file untouched"


def test_published_item_schemas_are_derived_from_the_one_declaration():
    """The published schema is DERIVED from the same declaration the guard reads,
    so the two cannot drift: agreeing key sets are not enough, because a literal
    schema beside the constant is a second definition that can silently diverge."""
    from ouroboros.tools.core import _WRITE_FILE_ITEM_KEYS, _WRITE_FILE_ITEM_PROPERTIES
    from ouroboros.tools.core import get_tools as core_tools
    from ouroboros.tools.edit_ops import _EDIT_BATCH_ITEM_KEYS, _EDIT_BATCH_ITEM_PROPERTIES, _EDIT_BATCH_ITEM_REQUIRED
    from ouroboros.tools.edit_ops import get_tools as edit_tools

    for tools, tool_name, payload_key, declared, allowed, required in (
        (core_tools(), "write_file", "files",
         _WRITE_FILE_ITEM_PROPERTIES, _WRITE_FILE_ITEM_KEYS, _WRITE_FILE_ITEM_KEYS),
        (edit_tools(), "edit_batch", "edits",
         _EDIT_BATCH_ITEM_PROPERTIES, _EDIT_BATCH_ITEM_KEYS, _EDIT_BATCH_ITEM_REQUIRED),
    ):
        entry = next(e for e in tools if e.name == tool_name)
        item_shape = entry.schema["parameters"]["properties"][payload_key]["items"]
        # Whole-property equality, not just the key set: a type or description that
        # drifts from the declaration is the same silent-divergence class.
        assert item_shape["properties"] == declared, tool_name
        # Extras must reach value-aware feedback: schema-level refusal would
        # reject harmless repeats before the tool could accept and disclose them.
        assert item_shape.get("additionalProperties") is not False, tool_name
        assert tuple(allowed) == tuple(declared), tool_name
        assert item_shape["required"] == list(required), tool_name
        assert set(required) <= set(allowed), tool_name


def test_published_item_schema_is_a_copy_the_caller_cannot_corrupt():
    """get_tools() hands out schemas that other layers narrow in place (the acting
    subagent rewrites `root`), so the item properties must be a copy: sharing the
    module declaration would let one caller's edit rewrite the guard's vocabulary."""
    from ouroboros.tools.core import _WRITE_FILE_ITEM_PROPERTIES
    from ouroboros.tools.core import get_tools as core_tools

    def item_properties():
        entry = next(e for e in core_tools() if e.name == "write_file")
        return entry.schema["parameters"]["properties"]["files"]["items"]["properties"]

    mutated = item_properties()
    mutated["root"] = {"type": "string"}
    mutated["path"]["type"] = "corrupted"

    assert "root" not in _WRITE_FILE_ITEM_PROPERTIES
    assert _WRITE_FILE_ITEM_PROPERTIES["path"] == {"type": "string"}
    assert item_properties() == {"path": {"type": "string"}, "content": {"type": "string"}}


def test_non_dict_batch_item_refuses_the_whole_call_on_every_root(tmp_path):
    """Same class as the per-item root, on the item's own shape rather than its
    keys: a `files` entry that is not an object was silently DROPPED by the
    runtime_data and generic loops while its siblings reported success (the repo
    lane refused with its own separate code). One pre-write guard now refuses the
    whole call, by name, identically on every root — nothing is written anywhere."""
    ctx = _ctx(tmp_path)
    ctx.task_id = "batch-argument-test"
    for root in ("runtime_data", "task_drive", "active_workspace", "artifact_store"):
        out = _write_file(ctx, files=[
            {"path": "kept.txt", "content": "A\n"},
            "not-an-object",
        ], root=root)
        assert "TOOL_ARG_ERROR" in out, (root, out)
        assert "file 2='not-an-object': not an object" in out, (root, out)
        assert "OK: wrote" not in out and "✅" not in out, (root, out)
    # The clean sibling never landed on the two roots whose base path is known here.
    assert not (ctx.repo_dir / "kept.txt").exists()
    assert not (ctx.drive_root / "kept.txt").exists()


@pytest.mark.parametrize("root", ["active_workspace", "user_files", "skill_payload"])
def test_declared_batch_items_keep_write_and_append_on_every_root(tmp_path, monkeypatch, root):
    ctx = _ctx(tmp_path)
    ctx.task_id = "batch-argument-test"
    owner_home = tmp_path / "owner"
    owner_home.mkdir()
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(owner_home))
    selectors = {}
    if root == "skill_payload":
        from tests._skill_review_shared import _build_script_skill as _build_skill

        _build_skill(ctx.drive_root / "skills" / "external", "alpha")
        selectors = {"bucket": "external", "skill_name": "alpha"}
    for mode, contents in [("overwrite", ("hello ", "first ")), ("append", ("мир", "second"))]:
        result = _write_file(ctx, files=[
            {"path": "a.txt", "content": contents[0], "root": root, "mode": mode},
            {"path": "b.txt", "content": contents[1]},
        ], root=root, mode=mode, **selectors)
        assert "TOOL_ARG_ERROR" not in result and "PARTIAL_FAILURE" not in result, result
        assert result.startswith(("✅", "OK: wrote", "OK: appended")), result
        assert f"file 1.root={root!r} ignored" in result
        assert f"file 1.mode={mode!r} ignored" in result
    assert "hello мир" in _read_file(ctx, "a.txt", root=root, **selectors)
    assert "first second" in _read_file(ctx, "b.txt", root=root, **selectors)


def test_declared_edit_batch_items_keep_count_and_sequential_edits(tmp_path):
    ctx = _ctx(tmp_path)
    target = ctx.repo_dir / "edit.txt"
    target.write_text("alpha alpha\n", encoding="utf-8")
    result = _edit_batch(ctx, edits=[
        {"path": "edit.txt", "old_str": "alpha", "new_str": "beta", "count": 2,
         "root": "active_workspace", "optional": None},
        {"path": "edit.txt", "old_str": "beta beta", "new_str": "done"},
    ])
    assert result.startswith("✅ edit_batch applied 2 edit(s)"), result
    assert target.read_text(encoding="utf-8") == "done\n"
    assert "edit 1.root='active_workspace' ignored" in result
    assert "edit 1.optional=None ignored" in result


@pytest.mark.parametrize("tool", ["write_file", "edit_batch"])
def test_batch_feedback_reports_every_problem_once_before_any_effect(tmp_path, monkeypatch, tool):
    ctx = _ctx(tmp_path)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry.set_context(ctx)
    target = ctx.repo_dir / "batch.txt"
    target.write_text("before\n", encoding="utf-8")
    item = ({"path": "batch.txt", "content": "after\n"} if tool == "write_file"
            else {"path": "batch.txt", "old_str": "before", "new_str": "after"})
    key = "files" if tool == "write_file" else "edits"
    result = registry.execute_result(tool, {key: [item, {**item, "root": "task_drive"}, 42,
                                                 {**item, "unread_option": "requested"}]})
    assert result.status == "error" and result.code == "TOOL_ARG_ERROR", result
    assert result.text.count("TOOL_ARG_ERROR") == 1
    for fragment in ("2.root='task_drive'", "3=42", "4.unread_option='requested'",
                     "separate call", "remove unread_option", "Nothing was written"):
        assert fragment in result.text
    assert target.read_text(encoding="utf-8") == "before\n"
    result = registry.execute_result(tool, {key: [{**item, "root": "active_workspace", "extra": ""}]})
    assert result.status == "ok", result
    assert "ignored" in result.text
    assert target.read_text(encoding="utf-8") == "after\n"


def test_write_file_registry_refuses_json_string_batch_once_and_keeps_list_valid(tmp_path, monkeypatch):
    from ouroboros import safety

    ctx = _ctx(tmp_path)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    monkeypatch.setattr(safety, "check_safety", lambda *_args, **_kwargs: (True, ""))
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry.set_context(ctx)
    files = [{"path": "batch.txt", "content": "x" * 5000}]
    result = registry.execute_result("write_file", {"root": "runtime_data", "files": json.dumps(files)})
    assert result.text.count("TOOL_ARG_ERROR") == 1
    assert result.status == "error"
    assert not (ctx.drive_root / "batch.txt").exists()
    assert not (ctx.repo_dir / "batch.txt").exists()

    result = registry.execute_result("write_file", {"root": "runtime_data", "files": files})
    assert result.status == "ok", result.text
    assert (ctx.drive_root / "batch.txt").read_text(encoding="utf-8") == files[0]["content"]


def test_harmless_item_note_preserves_inner_write_refusal(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry.set_context(ctx)
    result = registry.execute_result("write_file", {"files": [{
        "path": "bad.py", "content": "def broken(:", "root": "active_workspace",
    }]})
    assert result.status == "blocked" and result.code == "LEGACY_BLOCKED", result
    assert result.meta["operation_outcome"] == "completed_no_effect"
    assert "WRITE_BLOCKED_SYNTAX" in result.text and "ignored" in result.text
    assert not (ctx.repo_dir / "bad.py").exists()


def test_write_file_rejects_omitted_content_but_allows_explicit_empty_string(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry.set_context(ctx)

    omitted = registry.execute_result("write_file", {"path": "empty.txt"})
    assert omitted.status == "error" and omitted.code == "TOOL_ARG_ERROR", omitted
    assert "missing `content`" in omitted.text
    assert not (ctx.repo_dir / "empty.txt").exists()

    (ctx.repo_dir / "keep.txt").write_text("existing\n", encoding="utf-8")
    empty_batch = registry.execute_result("write_file", {"path": "keep.txt", "files": []})
    assert empty_batch.status == "error" and empty_batch.code == "TOOL_ARG_ERROR", empty_batch
    assert (ctx.repo_dir / "keep.txt").read_text(encoding="utf-8") == "existing\n"

    # In a batch the item without its content emptied the file it named, as OK.
    lacking = registry.execute_result("write_file", {"files": [{"path": "new.txt", "content": "n\n"}, {"path": "keep.txt"}]})
    assert lacking.status == "error" and lacking.code == "TOOL_ARG_ERROR", lacking
    assert "file 2 has no content" in lacking.text and not (ctx.repo_dir / "new.txt").exists()
    assert (ctx.repo_dir / "keep.txt").read_text(encoding="utf-8") == "existing\n"

    explicit = registry.execute_result("write_file", {"path": "empty.txt", "content": ""})
    assert explicit.status == "ok", explicit
    assert (ctx.repo_dir / "empty.txt").read_text(encoding="utf-8") == ""


def test_finish_task_summary_without_answer_explains_answer_field(tmp_path):
    from types import SimpleNamespace
    from ouroboros.tools.control_runtime import checked_completion_request, completion_request

    req, err = checked_completion_request(None, {"action": "finish", "wake_summary": "All done."})
    assert req is None and "select exactly one of answer and answer_sha256" in err and "summary" in err
    child_ctx = SimpleNamespace(task_id="child-1", parent_task_id="root-1", task_metadata={"parent_task_id": "root-1"})
    c_req, c_err = completion_request(child_ctx, {"action": "finish", "summary": "Child gist."})
    assert c_req is None and "select exactly one of answer and answer_sha256" in c_err and "summary" in c_err
    ok_req, ok_err = checked_completion_request(None, {"action": "finish", "answer": "All done."})
    assert ok_err == "" and ok_req is not None and ok_req["answer"] == "All done."
