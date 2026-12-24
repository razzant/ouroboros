"""Candidate intake and lifecycle state checks with disposable, local payloads."""

import ctypes
import json
import os
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import config, confined_files, skill_candidate, work_domain
from ouroboros.contracts.skill_payload_policy import (
    SKILL_PAYLOAD_CONTROL_DIRNAMES,
    is_skill_control_plane_path,
    is_skill_owner_state_alias,
    is_skill_owner_state_target,
    skill_activation_journal_dir,
)
from ouroboros.skill_source_install import SkillInstallError
from ouroboros.tool_access import resource_root_path
from ouroboros.tools.core_file_tools import _read_file
from ouroboros.tools.skill_preflight import _handle_skill_preflight
from ouroboros.tools.tool_context import ToolContext
from tests._extension_loader_shared import _clear_loader_state  # noqa: F401 (autoload fixture)
from tests._file_tools import data_read
from tests._skill_candidate_activation_shared import (
    NAME, SEATS, _activate, _journal, _observe, _receipt, _review, _unwind_during_landing,
    _world,  # noqa: F401 (pytest fixture registration)
)


def _package(path, version=1):
    path.mkdir(parents=True, exist_ok=True)
    (path / "SKILL.md").write_text(
        f"---\nname: fixture\ndescription: Test fixture\nversion: '{version}.0'\n"
        "type: instruction\n---\n\nA fixture.\n", encoding="utf-8")
    return path


@pytest.fixture
def local(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    drive, project, body, home = root / "data", root / "work" / "workspace", root / "body", root / "home"
    for leaf in (drive / "state", drive / "logs", project, body, home):
        leaf.mkdir(parents=True)
    monkeypatch.setattr(config, "DATA_DIR", drive)
    monkeypatch.setattr(config, "get_runtime_mode", lambda: "cyber_pro")
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(home))
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", "")
    ctx = ToolContext(repo_dir=body, drive_root=drive, workspace_root=project,
                      workspace_mode="external_workspace", task_id="candidate-intake")
    installed = _package(drive / "skills" / "external" / "fixture")
    candidate = _package(project / "replacement", version=2)
    return SimpleNamespace(root=root, ctx=ctx, drive=drive, project=project, installed=installed,
                           candidate=candidate, selector={"root": "active_workspace", "path": "replacement"})


@pytest.mark.skipif(not confined_files.POSIX_CONFINED, reason="managed work domains use a POSIX host")
def test_candidate_walk_starts_above_the_managed_workspace(local, monkeypatch):
    mapping = local.project.parent
    monkeypatch.setattr(work_domain, "_domain", lambda: SimpleNamespace(work_roots=((str(mapping), "/work"),)))
    original, opened = skill_candidate.confined_directory, []

    def record(root, parts=(), **kwargs):
        opened.append((Path(root), tuple(parts)))
        return original(root, parts, **kwargs)

    monkeypatch.setattr(skill_candidate, "confined_directory", record)
    with skill_candidate.prepare_candidate(local.ctx, "fixture", local.selector) as prepared:
        assert (prepared.skill.skill_dir / "SKILL.md").read_bytes() == (local.candidate / "SKILL.md").read_bytes()
    assert [row for row in opened if row[0].is_relative_to(mapping)] == [
        (mapping, ("workspace", "replacement")), (mapping, ("workspace", "replacement"))]

    source = skill_candidate.bind_candidate_source(local.ctx, local.selector)
    # A repointed workspace is not an administrator-selected mapping root.
    local.project.rename(mapping / "moved")
    os.symlink(mapping / "moved", local.project, target_is_directory=True)
    with pytest.raises(SkillInstallError) as refused:
        skill_candidate.bind_candidate_source(local.ctx, local.selector)
    assert refused.value.code == "candidate_access"
    with pytest.raises(SkillInstallError):
        with skill_candidate.prepare_candidate(local.ctx, "fixture", local.selector, _source_binding=source):
            pytest.fail("candidate directory must be rechecked at capture")


@pytest.mark.parametrize("root", ["task_drive", "artifact_store", "user_files"])
def test_candidate_uses_selected_roots_without_losing_read_policy(local, monkeypatch, root):
    monkeypatch.setattr(config, "get_runtime_mode", lambda: "pro")
    candidate = _package(resource_root_path(local.ctx, root) / "staged", version=2)
    file = candidate / "content.txt"
    file.write_text("a fixture", encoding="utf-8")
    selector = {"root": root, "path": "staged"}
    with skill_candidate.prepare_candidate(local.ctx, "fixture", selector) as prepared:
        assert (prepared.skill.skill_dir / file.name).read_text(encoding="utf-8") == "a fixture"
    local.ctx.task_metadata["task_contract"] = {"resource_policy": {"protected_artifacts": [
        {"id": "fixture", "role": "black_box_reference", "paths": [str(file)]}]}}
    with pytest.raises(SkillInstallError) as refused:
        with skill_candidate.prepare_candidate(local.ctx, "fixture", selector):
            pytest.fail("candidate capture must honor the selected root's read policy")
    assert refused.value.code == "candidate_access"


@pytest.mark.parametrize("operation", ["copy", "hash", "static_introspection"])
def test_candidate_checks_all_read_effects_before_opening_members(local, monkeypatch, operation):
    folder = local.candidate / "nested"
    folder.mkdir()
    member = folder / "content.txt"
    member.write_text("ordinary content", encoding="utf-8")
    # The raw reader may inspect a sibling to decide whether this is a SQLite WAL index.
    sibling = folder / "content.txt-shm"
    sibling.touch()
    directory_type = confined_files.ConfinedDirectory
    entries, reader, opened = directory_type.entries, directory_type.open_for_read, []

    def record(self, name):
        opened.append(name)
        return reader(self, name)

    monkeypatch.setattr(directory_type, "entries", lambda self, **kwargs: sorted(entries(self, **kwargs), reverse=True))
    monkeypatch.setattr(directory_type, "open_for_read", record)
    artifact = {"id": "fixture", "paths": [str(member)], "deny": ["write", "delete"]}
    local.ctx.task_metadata["task_contract"] = {"resource_policy": {"protected_artifacts": [artifact]}}
    with skill_candidate.prepare_candidate(local.ctx, "fixture", local.selector) as prepared:
        assert (prepared.skill.skill_dir / "nested" / member.name).read_bytes() == member.read_bytes()
    opened.clear()
    artifact["deny"] = [operation]
    with pytest.raises(SkillInstallError) as refused:
        with skill_candidate.prepare_candidate(local.ctx, "fixture", local.selector):
            pytest.fail("capture performed a forbidden operation")
    assert refused.value.code == "candidate_access"
    assert f"operation {operation!r}" in str(refused.value)
    assert {member.name, sibling.name}.isdisjoint(opened)


def _declare_artifact(ctx, path, operation):
    ctx.task_metadata["task_contract"] = {"resource_policy": {"protected_artifacts": [
        {"id": "fixture-policy", "paths": [str(path)], "deny": [operation]}]}}


@pytest.mark.parametrize(("operation", "path"), [
    ("read_bytes", "."), ("copy", ".."), ("hash", "nested/notes.txt"), ("static_introspection", "nested"),
    ("hash", "SKILL.md"),  # the same path with the installed skill as its binding base
])
def test_installed_candidate_policy_refuses_before_review_hash_or_dispatch(local, monkeypatch, operation, path):
    from ouroboros import skill_review, tool_access

    monkeypatch.setattr(config, "get_runtime_mode", lambda: "pro")
    nested = local.installed / "nested"
    nested.mkdir()
    (nested / "notes.txt").write_text("ordinary content", encoding="utf-8")
    _declare_artifact(local.ctx, path if path == "SKILL.md" else local.installed / path, operation)
    monkeypatch.setattr(tool_access, "load_bound_skill",
                        lambda *_a: pytest.fail("protected installed payload reached the loader"))
    monkeypatch.setattr(skill_review, "review_skill",
                        lambda *_a, **_kw: pytest.fail("protected review reached dispatch"))
    result = skill_review.review_candidate_tool(local.ctx, "fixture", local.selector)
    assert "candidate_access" in result and f"operation {operation!r}" in result


@pytest.mark.parametrize("operation", ["write", "delete"])
def test_installed_candidate_policy_allows_review_but_refuses_activation(world, monkeypatch, operation):
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "pro")
    protected = world.live / "plugin.py"
    _declare_artifact(world.writer._ctx, protected, operation)
    before = protected.read_bytes()
    ref = _review(world, monkeypatch)

    result = _activate(world, ref)
    assert result.status == "blocked" and result.code == "ACCESS_BLOCKED", result
    assert f"operation {operation!r}" in result.text
    assert len(world.sent) == len(SEATS) and _observe(world) == "v1"
    assert protected.read_bytes() == before and not (world.live.parent / ".rollback").exists()
    assert not (world.drive / "state" / "skill_activations" / f"{NAME}.json").exists()

    # A protected sibling is outside this replacement's footprint.
    sibling = world.live.with_name(f"{NAME}-other") / protected.name
    sibling.parent.mkdir()
    sibling.write_bytes(b"private sibling")
    _declare_artifact(world.writer._ctx, sibling, operation)
    receipt = _receipt(_activate(world, ref))
    assert receipt["candidate_hash"] == ref["content_hash"] and receipt["record_id"] == ref["record_id"]
    assert protected.read_bytes() == (world.source / protected.name).read_bytes()
    assert Path(receipt["previous_kept"], protected.name).read_bytes() == before
    assert sibling.read_bytes() == b"private sibling" and len(world.sent) == len(SEATS)


@pytest.mark.parametrize(("tree", "operation"), [("target", "write"), ("aside", "delete"), ("staged", "hash")])
def test_installed_candidate_policy_refuses_before_interrupted_recovery(world, monkeypatch, tree, operation):
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "pro")
    ref = _review(world, monkeypatch)
    journal = _unwind_during_landing(world, ref, monkeypatch)
    assert not world.live.exists()
    protected = Path(journal[tree]) / "plugin.py"
    _declare_artifact(world.writer._ctx, protected, operation)
    result = _activate(world, ref)
    assert result.status == "blocked" and result.code == "ACCESS_BLOCKED", result
    assert f"operation {operation!r}" in result.text
    assert _journal(world) == journal and not world.live.exists()
    assert (Path(journal["aside"]) / protected.name).is_file() and (Path(journal["staged"]) / protected.name).is_file()
    assert len(world.sent) == len(SEATS)


@pytest.mark.parametrize(("inside", "operation"), [("", "write"), ("", "delete"), ("plugin.py", "delete")])
def test_installed_candidate_policy_covers_the_retained_backup_before_unloading(world, monkeypatch, inside, operation):
    # Completion keeps the displaced folder as .rollback/<name>.previous, replacing what already stands
    # there (keep_previous_payload). The same subtree policy guards that actual backup before unloading,
    # a file inside it included, so a protected retained copy stops the landing before anything moves.
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "pro")
    ref = _review(world, monkeypatch)
    backup = world.live.parent / ".rollback" / f"{NAME}.previous"
    _declare_artifact(world.writer._ctx, backup / inside if inside else backup, operation)
    result = _activate(world, ref)
    assert result.status == "blocked" and result.code == "ACCESS_BLOCKED", result
    assert f"operation {operation!r}" in result.text
    assert _observe(world) == "v1" and not (world.live.parent / ".rollback").exists()
    assert not (world.drive / "state" / "skill_activations" / f"{NAME}.json").exists()
    assert len(world.sent) == len(SEATS)


@pytest.mark.parametrize("operation", ["write", "delete"])
def test_backup_policy_leaves_other_names_retained_folders_alone(world, monkeypatch, operation):
    # A retained folder of another skill beside the backup stays outside this replacement's footprint:
    # protecting it neither blocks the activation nor touches its bytes, while this name's own displaced
    # installation still lands as the reviewed .rollback/<name>.previous.
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "pro")
    before = (world.live / "plugin.py").read_bytes()
    ref = _review(world, monkeypatch)
    other = world.live.parent / ".rollback" / f"{NAME}-other.previous"
    other.mkdir(parents=True)
    (other / "plugin.py").write_bytes(b"another skill's retained copy")
    _declare_artifact(world.writer._ctx, other / "plugin.py", operation)
    receipt = _receipt(_activate(world, ref))
    assert receipt["candidate_hash"] == ref["content_hash"] and receipt["record_id"] == ref["record_id"]
    assert (world.live / "plugin.py").read_bytes() == (world.source / "plugin.py").read_bytes()
    assert Path(receipt["previous_kept"]) == world.live.parent / ".rollback" / f"{NAME}.previous"
    assert Path(receipt["previous_kept"], "plugin.py").read_bytes() == before
    assert (other / "plugin.py").read_bytes() == b"another skill's retained copy"
    assert len(world.sent) == len(SEATS)


def test_candidate_capture_shares_one_release_read_per_pass(local, monkeypatch):
    # A pass over one source reads the owner's releases once (state=) instead of once per member;
    # a separate capture observes them freshly again.
    from ouroboros import payload_release_state

    monkeypatch.setattr(config, "get_runtime_mode", lambda: "pro")
    package = _package(resource_root_path(local.ctx, "artifact_store") / "staged", version=2)
    (package / "content.txt").write_text("a fixture", encoding="utf-8")
    nested = package / "part"
    nested.mkdir()
    (nested / "notes.txt").write_text("ordinary content", encoding="utf-8")
    selector = {"root": "artifact_store", "path": "staged"}
    reads, read = [], payload_release_state.read_release_state

    def shared(root, task_id):
        reads.append((str(root), str(task_id)))
        return read(root, task_id)

    monkeypatch.setattr(payload_release_state, "read_release_state", shared)
    with skill_candidate.prepare_candidate(local.ctx, "fixture", selector):
        pass  # the binding proof and the capture each read once; the four members never re-read
    assert len(reads) == 2 and len(set(reads)) == 1
    with skill_candidate.prepare_candidate(local.ctx, "fixture", selector):
        pass
    assert len(reads) == 4 and len(set(reads)) == 1


@pytest.mark.parametrize("ordinary_only,mode,cap", [
    (True, "cyber_pro", ""), (False, "pro", ""), (False, "cyber_pro", "pro"),
])
def test_activation_rechecks_current_native_policy(local, monkeypatch, ordinary_only, mode, cap):
    disguised = local.candidate / "fixture.txt"
    disguised.write_bytes(b"\x7fELF fixture header only")
    with skill_candidate.prepare_candidate(local.ctx, "fixture", local.selector, activating=True) as prepared:
        assert (prepared.skill.skill_dir / disguised.name).read_bytes() == disguised.read_bytes()
    monkeypatch.setattr(config, "get_runtime_mode", lambda: mode)
    local.ctx.task_metadata["runtime_mode_cap"] = cap
    with pytest.raises(SkillInstallError) as refused:
        with skill_candidate.prepare_candidate(local.ctx, "fixture", local.selector, activating=True,
                                               ordinary_only=ordinary_only):
            pytest.fail("current mode must decide native admission")
    assert refused.value.code == "candidate_native_executable"
    assert sorted(path.name for path in local.installed.iterdir()) == ["SKILL.md"]
    disguised.unlink()
    (local.candidate / "readme.dll").write_text("text only", encoding="utf-8")
    with skill_candidate.prepare_candidate(local.ctx, "fixture", local.selector, activating=True,
                                           ordinary_only=ordinary_only):
        pass  # admission is a content rule, not a suffix rule


def test_installed_git_scan_excludes_only_cache_subtrees(local, monkeypatch):
    monkeypatch.setattr(skill_candidate, "_MAX_INSTALLED_ENTRIES", 9)
    for folder in SKILL_PAYLOAD_CONTROL_DIRNAMES:
        cache = local.installed / folder
        cache.mkdir()
        for i in range(10):
            (cache / f"file{i}").touch()
    with skill_candidate.prepare_candidate(local.ctx, "fixture", local.selector):
        pass
    nested = local.installed / "part"
    nested.mkdir()
    (nested / ".git").touch()
    with pytest.raises(SkillInstallError) as refused:
        with skill_candidate.prepare_candidate(local.ctx, "fixture", local.selector):
            pytest.fail("the installed package contains real Git metadata")
    assert refused.value.code == "candidate_target_git"
    (nested / ".git").unlink()
    (local.candidate / "node_modules").mkdir()
    with pytest.raises(SkillInstallError) as refused:
        with skill_candidate.prepare_candidate(local.ctx, "fixture", local.selector):
            pytest.fail("candidate capture must not skip installed-cache exclusions")
    assert refused.value.code == "candidate_invalid"


def _instruction_manifest(version="3.0"):
    return (f"---\nname: fixture\ndescription: Variant fixture\nversion: '{version}'\n"
            "type: instruction\n---\n\nA fixture.\n")


def _staged(local, name, *files):
    package = local.project / name
    package.mkdir()
    for file, text in files:
        (package / file).write_text(text, encoding="utf-8")
    return package, {"root": "active_workspace", "path": name}


@pytest.mark.parametrize("first", ["SKILL.md", "skill.md"])
def test_staged_manifest_pair_is_refused_as_ambiguous(local, first):
    # R4: on a case-insensitive stage the loader reads skill.md while the old case-sensitive
    # intake bound skill.json for admission. Two manifest-shaped files stay ambiguous under
    # any spelling, exactly like the exact-name pair.
    package, selector = _staged(local, "manifest-pair", (first, _instruction_manifest()),
                                ("skill.json", json.dumps({"name": "fixture", "description": "Other manifest",
                                                           "version": "3.0", "type": "instruction"})))
    assert (package / first).is_file() and (package / "skill.json").is_file()
    with pytest.raises(SkillInstallError) as refused:
        with skill_candidate.prepare_candidate(local.ctx, "fixture", selector):
            pytest.fail("a package with two manifest files was admitted")
    assert refused.value.code == "candidate_invalid"


def test_manifest_disk_name_refuses_two_spellings_of_one_manifest_name(local):
    # Only a case-sensitive stage can capture two spellings of one manifest name; the
    # selection refuses that ambiguity wherever it runs.
    with pytest.raises(SkillInstallError) as refused:
        skill_candidate._manifest_disk_name(local.candidate, {"SKILL.md": b"", "Skill.md": b""})
    assert refused.value.code == "candidate_invalid"


def test_manifest_probe_hit_outside_the_capture_is_a_change(local):
    # A probe resolving a manifest the capture did not record means the stage changed
    # after capture; bind nothing.
    package = local.project / "late-manifest"
    package.mkdir()
    (package / "SKILL.md").write_text(_instruction_manifest(), encoding="utf-8")
    (package / "skill.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SkillInstallError) as refused:
        skill_candidate._manifest_disk_name(package, {"skill.json": b""})
    assert refused.value.code == "candidate_changed"


def test_sole_skill_json_manifest_candidate_is_admitted(local):
    _, selector = _staged(local, "json-only", ("skill.json", json.dumps(
        {"name": "fixture", "description": "JSON fixture", "version": "2.0", "type": "instruction"})))
    with skill_candidate.prepare_candidate(local.ctx, "fixture", selector) as prepared:
        assert prepared.skill.manifest_file == "skill.json"
        assert prepared.skill.manifest.name == "fixture"


def test_sole_case_variant_manifest_follows_the_loader_probe(local):
    # The admitted manifest is exactly the file the loader reads on this stage's own
    # filesystem: a variant spelling is admitted under its disk name where the loader's
    # probe resolves it, and refused as unreadable where it does not.
    text = _instruction_manifest()
    package, selector = _staged(local, "variant-only", ("skill.md", text))
    if (package / "SKILL.md").is_file():  # the loader's own first probe, as preflight runs it
        with skill_candidate.prepare_candidate(local.ctx, "fixture", selector) as prepared:
            assert prepared.skill.manifest_file == "skill.md"
            assert (prepared.skill.skill_dir / "skill.md").read_text(encoding="utf-8") == text
    else:
        with pytest.raises(SkillInstallError) as refused:
            with skill_candidate.prepare_candidate(local.ctx, "fixture", selector):
                pytest.fail("a manifest the loader cannot read was admitted")
        assert refused.value.code == "candidate_invalid"


def test_rollback_layout_accepts_only_checked_root_extras(local):
    child = local.candidate / "part"
    child.mkdir()
    with skill_candidate.prepare_candidate(local.ctx, "fixture", local.selector) as prepared:
        layout = prepared.layout
    (local.candidate / ".clawhub.json").touch()
    kwargs = {"recovery_caches": frozenset(), "recovery_root_entries": {".clawhub.json"}}
    assert skill_candidate.matches_candidate_layout(local.candidate, layout, **kwargs)
    (child / ".clawhub.json").touch()
    assert not skill_candidate.matches_candidate_layout(local.candidate, layout, **kwargs)


def test_recovery_entry_limit_only_counts_reviewed_payload(local, monkeypatch):
    monkeypatch.setattr(skill_candidate, "_MAX_ENTRIES", 3)
    (local.candidate / "extra.txt").touch()
    (local.candidate / "empty").mkdir()
    with skill_candidate.prepare_candidate(local.ctx, "fixture", local.selector) as prepared:
        layout = prepared.layout
    marker = local.candidate / ".clawhub.json"
    marker.touch()
    kwargs = {"recovery_caches": frozenset(), "recovery_root_entries": {marker.name}}
    assert skill_candidate.matches_candidate_layout(local.candidate, layout, **kwargs)
    (local.candidate / "over-limit.txt").touch()
    assert not skill_candidate.matches_candidate_layout(local.candidate, layout, **kwargs)
    marker.unlink()
    with pytest.raises(SkillInstallError) as refused:
        with skill_candidate.prepare_candidate(local.ctx, "fixture", local.selector):
            pytest.fail("unreviewed entries cannot use the host's allowance")
    assert refused.value.code == "candidate_too_large"


def test_verified_recovery_cache_does_not_count_at_depth_limit(local, monkeypatch):
    monkeypatch.setattr(skill_candidate, "_MAX_DEPTH", 1)
    leaf = local.candidate / "leaf"
    leaf.mkdir()
    with skill_candidate.prepare_candidate(local.ctx, "fixture", local.selector) as prepared:
        layout = prepared.layout
    (leaf / "__pycache__").mkdir()
    assert skill_candidate.matches_candidate_layout(local.candidate, layout, recovery_caches={"__pycache__"})
    assert not skill_candidate.matches_candidate_layout(local.candidate, layout, recovery_caches=frozenset())


def test_preflight_validates_entry_before_static_readers(local, monkeypatch):
    path = local.candidate
    outside = path.with_name("other.py")
    outside.write_text("pass\n", encoding="utf-8")
    original, read = Path.read_text, []

    def record(self, *args, **kwargs):
        if self.resolve() == outside:
            read.append(self)
            raise AssertionError("not part of the selected package")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", record)

    def run(entry):
        manifest = {"name": "fixture", "description": "Test fixture", "version": "2.0", "type": "extension",
                    "entry": entry}
        (path / "SKILL.md").write_text(json.dumps(manifest), encoding="utf-8")
        return json.loads(_handle_skill_preflight(local.ctx, "fixture", paths=["SKILL.md"],
                                                  _loaded=SimpleNamespace(skill_dir=path)))

    for invalid in (str(outside), "../other.py"):
        report = run(invalid)
        assert not report["ok"]
        assert any(f["item"] == "manifest_entry_exists" and not f["ok"] for f in report["manifest"])
        assert report["permissions"] == [] and read == []
    payload_entry = path / "sub" / "plugin.py"
    payload_entry.parent.mkdir()
    payload_entry.write_text("def register(api):\n    api.get_settings(['fixture'])\n"
                             "    api.register_ui_tab(render={})\n", encoding="utf-8")
    good = run("sub/plugin.py")
    assert any(f["item"] == "manifest_entry_exists" and f["ok"] for f in good["manifest"])
    assert any(f["permission"] == "read_settings" and not f["ok"] for f in good["permissions"])
    assert any(f["item"] == "widget_schema" and f["source"].startswith("sub/plugin.py:") for f in good["widgets"])


def test_nt_directory_entry_hints_mention_reparse_without_descending():
    api = object.__new__(confined_files._Win32Files)

    class Status(ctypes.Structure):
        _fields_ = [("Information", ctypes.c_size_t)]

    def record(name, attributes, last):
        raw = name.encode("utf-16-le")
        aligned = (64 + len(raw) + 7) // 8 * 8
        out = bytearray(aligned)
        struct.pack_into("<I", out, 0, 0 if last else aligned)
        struct.pack_into("<II", out, 56, attributes, len(raw))
        out[64:64 + len(raw)] = raw
        return out

    ordinary, reparse = api.ATTRIBUTE_DIRECTORY, api.ATTRIBUTE_REPARSE_POINT
    rows = bytes(record("folder", ordinary, False) + record("alias", ordinary | reparse, True))

    def query(_handle, _event, _apc, _context, io, buffer, _size, _klass, _single, _name, restart):
        if not restart:
            return ctypes.c_int32(0x80000006).value
        ctypes.memmove(buffer, rows, len(rows))
        io._obj.Information = len(rows)
        return 0

    api._ctypes, api._io_status, api._nt_query = ctypes, Status, query
    api.require_plain = lambda *_args, **_kwargs: None
    assert api.entries(1) == [("folder", True)]
    assert api.entries(1, include_links=True) == [("folder", True), ("alias", False)]


def test_activation_journal_directory_is_reserved(local):
    folder = skill_activation_journal_dir(local.drive)
    assert is_skill_owner_state_target(folder, local.drive)
    assert is_skill_owner_state_target(folder / ".fixture.json.tmp.example", local.drive)
    assert is_skill_control_plane_path(folder / "fixture.json", local.drive)
    assert not is_skill_owner_state_target(local.drive / "memory" / "fixture.json", local.drive)


def test_activation_journal_hardlink_uses_shared_owner_state_policy(local):
    from ouroboros.gateway import files

    folder = skill_activation_journal_dir(local.drive)
    folder.mkdir()
    journal = folder / "fixture.json"
    journal.write_text("{}", encoding="utf-8")
    alias = local.drive / "draft.json"
    try:
        os.link(journal, alias)
    except OSError:
        pytest.skip("hardlinks are not supported on this filesystem")
    assert is_skill_owner_state_alias(alias, local.drive)
    assert is_skill_control_plane_path(alias, local.drive)
    assert files._is_owner_only_file(alias)


def test_generic_state_read_only_exempts_the_review_projection(local, monkeypatch):
    monkeypatch.setattr(config, "get_runtime_mode", lambda: "pro")
    projection = local.drive / "state" / "skills" / "review" / "review.json"
    journal = skill_activation_journal_dir(local.drive) / "review.json"
    for file, text in ((projection, '"projection_fixture"'), (journal, '"journal_fixture"')):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf-8")
    for read in (data_read, lambda ctx, path: _read_file(ctx, path, root="runtime_data")):
        assert '"projection_fixture"' in read(local.ctx, projection.relative_to(local.drive).as_posix())
        denied = read(local.ctx, journal.relative_to(local.drive).as_posix())
        assert "DATA_READ_BLOCKED" in denied and '"journal_fixture"' not in denied


@pytest.mark.parametrize(("link", "root"), [(os.link, "runtime_data"), (os.symlink, "runtime_data"),
                                          (os.link, "active_workspace")])
def test_review_projection_exception_does_not_follow_journal_aliases(local, monkeypatch, link, root):
    monkeypatch.setattr(config, "get_runtime_mode", lambda: "pro")
    journal = skill_activation_journal_dir(local.drive) / "fixture.json"
    journal.parent.mkdir()
    journal.write_text('"journal_fixture"', encoding="utf-8")
    base = local.drive if root == "runtime_data" else local.project
    alias = base / ("state/skills/fixture/review.json" if root == "runtime_data" else "ordinary.json")
    alias.parent.mkdir(parents=True, exist_ok=True)
    try:
        link(journal, alias)
    except (OSError, NotImplementedError):
        pytest.skip("link creation is unavailable on this filesystem")
    denied = _read_file(local.ctx, alias.relative_to(base).as_posix(), root=root)
    assert "DATA_READ_BLOCKED" in denied and '"journal_fixture"' not in denied
