"""Forked identity consumers follow the reader emitted by the real registry."""
from __future__ import annotations

import ast
import hashlib
import re

import pytest

from ouroboros.tools.core_file_tools import delivered_source_prefix
from ouroboros.tools.registry import ToolContext, ToolRegistry


@pytest.fixture
def identity(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    root, fork, repo = (tmp_path / name for name in ("data", "fork", "repo"))
    for base in (root, fork, repo):
        (base / "memory").mkdir(parents=True)
    monkeypatch.setattr("ouroboros.config.DATA_DIR", root)
    canonical = root / "memory/identity.md"
    local = fork / "memory/identity.md"
    canonical.write_bytes(b"Canonical identity with independent current commitments.\r\n" * 3)
    local.write_bytes(b"Execution-drive identity from an earlier snapshot.\r\n" * 3)

    def registry():
        ctx = ToolContext(repo_dir=repo, drive_root=fork, task_id="identity-reader",
                          budget_drive_root=str(root), task_metadata={"budget_drive_root": str(root)})
        reg = ToolRegistry(repo_dir=repo, drive_root=fork)
        reg.set_context(ctx)
        return ctx, reg

    return canonical, local, registry


def _recipe(text):
    line = next((line for line in text.splitlines() if line.startswith("read_file(")), "")
    assert line, text
    expr = ast.parse(line.split(" (reader address,", 1)[0], mode="eval").body
    return {kw.arg: ast.literal_eval(kw.value) for kw in expr.keywords}


def _revision(text):
    return re.search(r"(?:^|\s)revision=([0-9a-f]{64})", text).group(1)


def test_fork_reader_recipe_write_readback_second_write(identity):
    canonical, local, registry = identity
    original = local.read_bytes()
    ctx, reg = registry()
    first = reg.execute("read_file", {"root": "runtime_data", "path": "memory/identity.md"})
    assert "identity_source=execution_drive" in first, first
    assert _revision(first) == hashlib.sha256(original).hexdigest()
    current = reg.execute("read_file", _recipe(first))
    assert "identity_source=canonical" in current, current
    assert delivered_source_prefix(ctx.last_read_view, current, len(current)) == canonical.read_text()
    assert reg.execute("read_file", _recipe(first)) == current, "a repeat keeps the revision, note and body exactly"
    updated = "I evolve the commitments I just read, keeping a continuous identity. " * 3
    saved = reg.execute("update_identity", {"content": updated, "expected_revision": _revision(current)})
    assert saved.startswith("OK:"), saved
    # A restored actor has no previous read cache; only the returned recipe is needed.
    restored, reg = registry()
    readback = reg.execute("read_file", _recipe(saved))
    assert updated == delivered_source_prefix(restored.last_read_view, readback, len(readback))
    second = reg.execute("update_identity", {"content": updated + "Next commitment.",
                                            "expected_revision": _revision(readback)})
    assert second.startswith("OK:"), second
    assert canonical.read_text() == updated + "Next commitment."
    assert local.read_bytes() == original


def test_conflict_emits_reader_without_overwriting_concurrent_identity(identity):
    canonical, local, registry = identity
    _, reg = registry()
    first = reg.execute("read_file", {"root": "runtime_data", "path": str(canonical)})
    concurrent = "Another focus has revised this shared identity with a new commitment. " * 3
    canonical.write_text(concurrent)
    refused = reg.execute("update_identity", {"content": "My proposed identity. " * 5,
                                              "expected_revision": _revision(first)})
    assert "revision_conflict" in refused and canonical.read_text() == concurrent
    fresh = reg.execute("read_file", _recipe(refused))
    assert concurrent in fresh and _revision(fresh) == hashlib.sha256(canonical.read_bytes()).hexdigest()
    assert "Execution-drive" in local.read_text()


def test_empty_missing_denied_and_unreadable_identity_keep_their_meaning(identity, monkeypatch):
    canonical, _, registry = identity
    ctx, reg = registry()
    canonical.write_bytes(b"")
    empty = reg.execute("read_file", {"root": "runtime_data", "path": str(canonical)})
    assert _revision(empty) == hashlib.sha256(b"").hexdigest()
    assert reg.execute("update_identity", {"content": "An initialized identity. " * 4,
                                           "expected_revision": _revision(empty)}).startswith("OK:")
    canonical.unlink()
    missing = reg.execute("read_file", {"root": "runtime_data", "path": str(canonical)})
    assert "DATA_NOT_YET_CREATED" in missing and "revision=" not in missing and ctx.last_read_view is None
    canonical.write_text("Private identity. " * 5)
    ctx.task_contract = {"resource_policy": {"protected_artifacts": [
        {"id": "identity", "paths": [str(canonical)], "allow": ["execute"]}]}}
    denied = reg.execute("read_file", {"root": "runtime_data", "path": str(canonical)})
    assert "RESOURCE_POLICY_BLOCKED" in denied and "Private identity" not in denied
    ctx.task_contract = {}
    from ouroboros import store
    original_read = store.read_file_bytes

    def read(path, **kwargs):  # the tool reads through work_domain.read_bytes, which passes limit=
        if path == canonical:
            raise PermissionError("fixture unreadable identity")
        return original_read(path, **kwargs)

    monkeypatch.setattr(store, "read_file_bytes", read)
    unreadable = reg.execute_result("read_file", {"root": "runtime_data", "path": str(canonical)})
    assert unreadable.status == "error" and "fixture unreadable identity" in unreadable.text
    assert "revision=" not in unreadable.text and ctx.last_read_view is None


def test_missing_fork_file_does_not_imply_missing_shared_identity(identity):
    canonical, local, registry = identity
    local.unlink()
    ctx, reg = registry()
    missing = reg.execute("read_file", {"root": "runtime_data", "path": "memory/identity.md"})
    assert "DATA_NOT_YET_CREATED" in missing and "revision=" not in missing
    assert "identity_source=execution_drive" in missing and ctx.last_read_view is None
    current = reg.execute("read_file", _recipe(missing))
    assert delivered_source_prefix(ctx.last_read_view, current, len(current)) == canonical.read_text()


def test_emitted_identity_reader_grants_no_permission(identity):
    canonical, _, registry = identity
    ctx, reg = registry()
    local = reg.execute("read_file", {"root": "runtime_data", "path": "memory/identity.md"})
    reader = _recipe(local)
    ctx.task_contract = {"resource_policy": {"protected_artifacts": [
        {"id": "identity", "paths": [str(canonical)], "allow": ["execute"]}]}}
    denied = reg.execute("read_file", reader)
    assert "RESOURCE_POLICY_BLOCKED" in denied and "Canonical identity" not in denied
    ctx.task_contract = {"disabled_tools": ["read_file"]}
    assert "RESOURCE_CONSTRAINT_BLOCKED" in reg.execute("read_file", reader)


def test_initial_identity_section_is_one_text_and_each_actors_runtime_reader_opens_the_bytes_it_loaded(identity):
    """#3231: the resident section names its reader by role, one text on both drives; each actor's Runtime context
    spells the reader it had (relative on the canonical drive, absolute on a fork), in its whole and its addressed
    form alike, and that reader opens the canonical bytes; the resource policy still refuses it."""
    import json
    from types import SimpleNamespace

    from ouroboros.context import build_memory_sections, build_runtime_section
    from ouroboros.memory import Memory

    canonical, local, registry = identity
    root = canonical.parent.parent
    fork_ctx, fork_reg = registry()
    home_ctx = ToolContext(repo_dir=fork_ctx.repo_dir, drive_root=root, task_id="identity-reader")
    home_reg = ToolRegistry(repo_dir=fork_ctx.repo_dir, drive_root=root)
    home_reg.set_context(home_ctx)
    sections = [build_memory_sections(Memory(drive_root=root), partition="stable", ctx=ctx, runtime_reader=True)[0]
                for ctx in (home_ctx, fork_ctx)]
    assert sections[0] == sections[1] and "Canonical identity" in sections[0] and str(local) not in sections[0]
    assert "`canonical_readers.identity` in the Runtime context" in sections[0] and "read_file(" not in sections[0]
    # A text with no Runtime context beside it keeps the reader itself, and it opens the canonical bytes.
    inline = build_memory_sections(Memory(drive_root=root), partition="stable", ctx=fork_ctx)[0]
    assert "identity_source=canonical" in fork_reg.execute("read_file", _recipe(inline.replace("Source reader: ", "")))
    readers = []
    for ctx, reg in ((home_ctx, home_reg), (fork_ctx, fork_reg)):
        env = SimpleNamespace(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root, budget_drive_root=root)
        task = {"id": "identity-reader", "budget_drive_root": str(root)}
        # Only a text the capture showed by role gets a reader: none named, none written (a declared work, a child's
        # deep review); the identity named, its reader alone.
        assert '"canonical_readers"' not in str(build_runtime_section(env, task, ctx=ctx))
        runtime = build_runtime_section(env, task, ctx=ctx, canonical_readers=("identity",))
        whole, folded = (json.JSONDecoder().raw_decode(text.split("\n\n", 1)[1])[0]["canonical_readers"]
                         for text in (str(runtime), runtime.operative_view))
        assert folded == whole and list(whole) == ["identity"], "an addressed Runtime context must still show it"
        reader = whole["identity"]
        readers.append(_recipe(reader))
        current = reg.execute("read_file", readers[-1])
        assert "identity_source=canonical" in current and "Execution-drive identity" not in current, current
        assert delivered_source_prefix(ctx.last_read_view, current, len(current)) == canonical.read_text()
    assert readers == [{"root": "runtime_data", "path": "memory/identity.md"},
                       {"root": "runtime_data", "path": str(canonical.resolve())}]
    fork_ctx.task_contract = {"resource_policy": {"protected_artifacts": [
        {"id": "identity", "paths": [str(canonical)], "allow": ["execute"]}]}}
    assert "RESOURCE_POLICY_BLOCKED" in fork_reg.execute("read_file", readers[1])


def test_the_resident_identity_shows_its_exact_bytes_and_their_revision(tmp_path):
    """One byte capture: a CRLF identity is shown as stored, and the revision under it is the sha256 of those bytes,
    the expected_revision update_identity takes without a read."""
    from ouroboros.context import build_memory_sections
    from ouroboros.memory import Memory
    from ouroboros.tools.control_runtime import _update_identity

    raw = "# Я\r\n\r\nOne continuous self.\r\n".encode("utf-8")
    (tmp_path / "memory").mkdir()
    (tmp_path / "memory" / "identity.md").write_bytes(raw)
    section = str(build_memory_sections(Memory(drive_root=tmp_path), partition="stable")[0])
    revision = hashlib.sha256(raw).hexdigest()
    assert raw.decode("utf-8") in section and section.endswith(f"\r\n\nRevision of this identity: {revision}.\n")
    assert "read current bytes" not in section and "update_identity's expected_revision" in section
    ctx = ToolContext(repo_dir=tmp_path / "repo", drive_root=tmp_path, task_id="t")
    reply = _update_identity(ctx, mode="edit", old_str="One", content="An unbroken", expected_revision=revision)
    assert reply.startswith("OK:"), reply


def test_the_folded_map_names_line_ranges_of_the_canonical_file_and_its_reader_opens_them_on_each_drive(identity):
    """#3231: the map rides each work's changing block, so its folded view spells the reader as the actor reads the
    canonical file (relative at home, absolute on a fork): a fork's copy with other lines never answers the ranges
    the headings name, and the version reader opens the same revision."""
    import re as _re

    from ouroboros.context import build_memory_sections
    from ouroboros.memory import Memory

    canonical, local, registry = identity
    root, fork = canonical.parent.parent, local.parent.parent
    (root / "memory/WORLD.md").write_text(
        "# My World\n\n## Hosts\n- canonical host fact\n\n## Places\n- canonical place\n")
    (fork / "memory/WORLD.md").write_text("# My World\n\n- an older fork line\n- another\n## Hosts\n- fork copy\n")
    fork_ctx, fork_reg = registry()
    home_ctx = ToolContext(repo_dir=fork_ctx.repo_dir, drive_root=root, task_id="identity-reader")
    home_reg = ToolRegistry(repo_dir=fork_ctx.repo_dir, drive_root=root)
    home_reg.set_context(home_ctx)
    paths = []
    for ctx, reg in ((home_ctx, home_reg), (fork_ctx, fork_reg)):
        world = build_memory_sections(Memory(drive_root=root), partition="stable", ctx=ctx)[1]
        folded = world.operative_view
        first, last = map(int, _re.search(r"- Hosts — lines (\d+)-(\d+)", folded).groups())
        shown = folded.split("Its line ranges read with ", 1)[1].rsplit("; the whole map, before an edit: ", 1)[0]
        assert shown.endswith(span := "start_line=A, max_lines=N)"), shown
        arguments = _recipe(shown[:-len(span)] + f"start_line={first}, max_lines={last - first + 1})")
        paths.append(arguments["path"])
        lines = reg.execute("read_file", arguments)  # the shown call itself, its placeholders the heading's range
        assert "canonical host fact" in lines and "fork copy" not in lines, lines
        version = _re.search(r"version='([0-9a-f]{64})'", folded).group(1)
        whole = reg.execute("memory_read", {"source": "world", "version": version})
        assert "canonical place" in whole and "older fork line" not in whole, whole
    assert paths == ["memory/WORLD.md", str((root / "memory/WORLD.md").resolve())]
