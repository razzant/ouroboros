"""Golden capability tests — product promises exercised from zero, so a silent capability
regression turns a test red. Flagship: light can CREATE a new external skill from scratch (no
pre-mkdir payload), the exact behavior the f705b37 blanket is_dir gate regressed."""

import pytest

from ouroboros.contracts.skill_payload_policy import decide_payload_short_form
from tests._safety_fixtures import offline_safety_model_reply  # noqa: F401 - pytest fixture


def test_light_creates_new_external_skill_from_scratch(tmp_path):
    """A NEW external skill is created by writing its SKILL.md/skill.json manifest even though the
    payload directory does not exist yet (the authoring signal). A non-manifest file into a missing
    payload still errors (typo guard); an existing payload edits normally. Red on f705b37."""
    drive_root = tmp_path / "data"
    repo_dir = tmp_path / "repo"
    drive_root.mkdir(parents=True)
    repo_dir.mkdir(parents=True)

    # 1. CREATE: payload does NOT exist, the write IS the manifest -> allowed (constraint, no error).
    for manifest in ("SKILL.md", "skill.json"):
        decision = decide_payload_short_form(
            bucket="external", skill_name="weather", path_text=manifest,
            repo_dir=repo_dir, drive_root=drive_root,
        )
        assert decision.error == "", f"writing {manifest} into a fresh payload must create, not error"
        assert decision.constraint is not None and decision.constraint.mode == "skill_repair"

    # 2. TYPO GUARD: payload does NOT exist, the write is a non-manifest file -> still errors.
    typo = decide_payload_short_form(
        bucket="external", skill_name="weather", path_text="plugin.py",
        repo_dir=repo_dir, drive_root=drive_root,
    )
    assert "skill payload not found" in (typo.error or "")
    assert typo.constraint is None

    # 3. EDIT: an EXISTING payload edits normally, any filename.
    (drive_root / "skills" / "external" / "weather").mkdir(parents=True)
    edit = decide_payload_short_form(
        bucket="external", skill_name="weather", path_text="plugin.py",
        repo_dir=repo_dir, drive_root=drive_root,
    )
    assert edit.error == "" and edit.constraint is not None

    # 4. MARKETPLACE buckets are INSTALLED, not authored from scratch: a manifest into a missing
    #    clawhub/ouroboroshub payload still errors (only `external` is the agent-authoring bucket).
    for marketplace in ("clawhub", "ouroboroshub"):
        market = decide_payload_short_form(
            bucket=marketplace, skill_name="fromhub", path_text="SKILL.md",
            repo_dir=repo_dir, drive_root=drive_root,
        )
        assert "skill payload not found" in (market.error or ""), f"{marketplace} create must error"
        assert market.constraint is None


def test_skill_create_signal_only_fires_for_root_manifest():
    """The CREATE carve-out must be tight: only the manifest at the payload ROOT is an authoring
    signal — a nested or absolute path ending in SKILL.md is NOT, so it cannot smuggle a write into
    data/skills/<bucket>/<skill>/nested/ on a missing payload."""
    from ouroboros.contracts.skill_payload_policy import _is_skill_create_signal

    assert _is_skill_create_signal("SKILL.md") is True
    assert _is_skill_create_signal("skill.json") is True
    assert _is_skill_create_signal("./SKILL.md") is True
    assert _is_skill_create_signal("nested/SKILL.md") is False
    assert _is_skill_create_signal("/etc/SKILL.md") is False
    assert _is_skill_create_signal("plugin.py") is False
    assert _is_skill_create_signal("") is False


def test_short_form_create_marks_new_skill_self_authored(tmp_path, monkeypatch, safety_model_reply):
    """End-to-end: creating a new external skill via the bucket+skill_name short-form (SKILL.md into
    a non-existent payload) succeeds AND marks it self-authored. The short-form synthesizes a
    skill_repair constraint, so provenance marking must NOT be suppressed for a genuine create
    (target/marker absent) — only for repair of an existing skill."""
    from ouroboros import config
    from ouroboros.tools.registry import ToolContext, ToolRegistry

    repo_dir = tmp_path / "repo"
    drive_root = tmp_path / "drive"
    repo_dir.mkdir()
    drive_root.mkdir()
    # the self-authored marker keys off the GLOBAL config DATA_DIR — align it with this drive.
    monkeypatch.setattr(config, "DATA_DIR", str(drive_root))
    ctx = ToolContext(repo_dir=repo_dir, drive_root=drive_root)
    registry = ToolRegistry(repo_dir=repo_dir, drive_root=drive_root)
    registry._ctx = ctx

    result = registry.execute("write_file", {
        "root": "skill_payload", "bucket": "external", "skill_name": "fresh",
        "path": "SKILL.md", "content": "---\nname: fresh\n---\nA fresh skill.\n",
    })

    assert "OK" in result and "ERROR" not in result and "BLOCKED" not in result, result
    payload = drive_root / "skills" / "external" / "fresh"
    assert (payload / "SKILL.md").exists(), "the manifest must be created"
    assert (payload / ".self_authored.json").exists(), "a newly created external skill must be marked self-authored"


def test_runtime_data_explicit_path_applies_manifest_first_typo_guard(tmp_path, monkeypatch):
    """The explicit runtime_data skills/<bucket>/<skill>/... write path applies the SAME manifest-first
    typo guard as the bucket/skill_name short-form (SSOT is_skill_create_typo). Closes the
    write_file(root=runtime_data, path=skills/external/new/plugin.py) bypass the cumulative review found:
    a non-manifest into a MISSING external payload is a typo (error, nothing mkdir'd); the root manifest
    of a NEW external skill creates; an EXISTING payload writes any filename; a missing marketplace
    payload errors (install, don't author)."""
    from ouroboros import config
    from ouroboros.tools.registry import ToolContext, ToolRegistry

    repo_dir = tmp_path / "repo"
    drive_root = tmp_path / "drive"
    repo_dir.mkdir()
    drive_root.mkdir()
    monkeypatch.setattr(config, "DATA_DIR", str(drive_root))
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **k: (True, ""))
    ctx = ToolContext(repo_dir=repo_dir, drive_root=drive_root)
    registry = ToolRegistry(repo_dir=repo_dir, drive_root=drive_root)
    registry._ctx = ctx

    def _write(path, content):
        return registry.execute("write_file", {"root": "runtime_data", "path": path, "content": content})

    # 1. TYPO: a non-manifest into a MISSING external payload is blocked; nothing is mkdir'd.
    typo = _write("skills/external/newskill/plugin.py", "code")
    assert "DATA_WRITE_BLOCKED" in typo and "skill payload not found" in typo, typo
    assert not (drive_root / "skills" / "external" / "newskill").exists(), "a typo must not mkdir a payload"

    # 2. CREATE: the root manifest of a NEW external skill is the authoring signal -> allowed.
    created = _write("skills/external/newskill/SKILL.md", "---\nname: newskill\n---\nNew.\n")
    assert "ERROR" not in created and "BLOCKED" not in created, created
    assert (drive_root / "skills" / "external" / "newskill" / "SKILL.md").is_file()

    # 3. EDIT: an EXISTING payload accepts any filename (the guard only fires for a MISSING payload).
    edit = _write("skills/external/newskill/plugin.py", "code")
    assert "ERROR" not in edit and "BLOCKED" not in edit, edit
    assert (drive_root / "skills" / "external" / "newskill" / "plugin.py").is_file()

    # 4. MARKETPLACE: a missing clawhub/ouroboroshub payload is installed, never authored -> error.
    market = _write("skills/clawhub/fromhub/SKILL.md", "# hub")
    assert "DATA_WRITE_BLOCKED" in market and "skill payload not found" in market, market

    # 5. NORMALIZED-PREFIX BYPASS: a redundant drive-root prefix must NOT smuggle past the guard —
    #    the binder resolves it to skills/..., and the guard reads the resolved target (not the raw
    #    path), so the typo is still caught and nothing is mkdir'd.
    drive_prefix = str(drive_root).lstrip("/")
    sneaky = _write(f"{drive_prefix}/skills/external/sneaky/plugin.py", "code")
    assert "DATA_WRITE_BLOCKED" in sneaky and "skill payload not found" in sneaky, sneaky
    assert not (drive_root / "skills" / "external" / "sneaky").exists(), "normalized-prefix typo must not mkdir a payload"


@pytest.mark.parametrize("mode", ["advanced", "cyber_pro"])
@pytest.mark.parametrize("tool", ["write_file", "apply_patch"])
def test_one_call_begins_a_skill_and_a_misspelled_name_begins_none(tmp_path, monkeypatch, tool, mode):
    """A patch judges every target before its first write, so the file beside a new manifest looked like a typo into a
    missing payload and the whole patch was refused. The question belongs to the call: does it begin this skill? On
    Cyber Pro it is no refusal: the call runs and says that what it began is no skill yet."""
    from ouroboros.skill_loader import is_self_authored_skill_dir
    from ouroboros.tools.registry import ToolContext, ToolRegistry

    drive = tmp_path / "drive"
    drive.mkdir()
    (tmp_path / "repo").mkdir()
    monkeypatch.setattr("ouroboros.config.DATA_DIR", drive)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", mode)
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **k: (True, ""))
    registry = ToolRegistry(repo_dir=tmp_path / "repo", drive_root=drive)
    registry.set_context(ToolContext(repo_dir=tmp_path / "repo", drive_root=drive, task_id="t1"))

    def write(skill, bodies):
        files = [{"path": f"skills/external/{skill}/{name}", "content": body} for name, body in bodies.items()]
        if tool == "write_file":
            return registry.execute(tool, {"root": "runtime_data", "files": files})
        return registry.execute(tool, {"root": "runtime_data", "patch": "".join(
            f"*** Add File: {file['path']}\n" + "".join(f"+{line}\n" for line in file["content"].splitlines()) for file in files)})

    manifest = "---\nname: brandnew\ndescription: d\n---\nNew.\n"
    created = write("brandnew", {"main.py": "print(1)\n", "SKILL.md": manifest})  # in any order
    payload = drive / "skills" / "external" / "brandnew"
    assert (payload / "main.py").read_text(encoding="utf-8") == "print(1)\n", created
    assert (payload / "SKILL.md").read_text(encoding="utf-8") == manifest
    assert is_self_authored_skill_dir(payload, drive_root=drive)

    def refuses(*args, **kwargs):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as full:  # the record failed, the manifest stands: a retry must not be told otherwise
        full.setattr("ouroboros.tools.core.record_self_authored_skill", refuses)
        full.setattr("ouroboros.tools.edit_ops.record_self_authored_skill", refuses)
        said = write("unrecorded", {"SKILL.md": manifest})
    assert "SKILL.md WAS written but its authorship record failed" in said, said
    assert (drive / "skills" / "external" / "unrecorded" / "SKILL.md").read_text(encoding="utf-8") == manifest

    missed = write("brandnwe", {"main.py": "print(2)\n"})
    begun = (drive / "skills" / "external" / "brandnwe" / "main.py").exists()
    if mode == "cyber_pro":
        assert begun and "skills/external/brandnwe did not exist: this call began a folder there" in missed, missed
    else:
        assert not begun and "skill payload not found" in missed and "Nothing was written" in missed, missed
