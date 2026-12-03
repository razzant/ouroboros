"""Post-Reset landing decisions with inert instructions and intercepted lifecycle effects."""

import json
from types import SimpleNamespace

import pytest

from ouroboros import skill_builtin, skill_install_record as record_store, skill_source_install as installer
from ouroboros import skill_starter
from ouroboros.marketplace import install as registry
from ouroboros.skill_install_record import read_install_record
from tests._shared import _finish_reset
from tests._skill_source_fixtures import write_skill


def _release(monkeypatch, tmp_path, kind, trust="review"):
    source = write_skill(tmp_path / "repo" / "skills", "example")
    row = {"id": kind, "kind": kind, "name": kind, "trust": trust}
    if kind == "hub":
        row.update(url="https://example.invalid/fixture", part="official")
    item = {"id": kind + "/example", "name": "example", "version": "1.0.0",
            "digest": installer.tree_release_digest(source, bucket=installer.BUCKETS[kind])}
    monkeypatch.setattr(installer, "find_item", lambda *_a, **_k: (row, item, {}))
    monkeypatch.setattr(installer, "entry_payload_dir", lambda *_a, **_k: source)
    monkeypatch.setattr("ouroboros.deployment_extensions.install_refusal", lambda *_: "")
    return row, item, source


@pytest.mark.parametrize("trust", ["review", "trusted"])
@pytest.mark.parametrize("retained", ["matching", "different", "renamed"])
def test_native_seed_after_reset_uses_verified_release_and_new_basis(tmp_path, monkeypatch, trust, retained):
    drive = tmp_path / "profile"
    row, item, source = _release(monkeypatch, tmp_path, "builtin", trust)
    target = write_skill(drive / "skills/native", "example")
    (target / ".seed-origin").write_text("source=builtin\n", encoding="utf-8")
    env = target / ".ouroboros_env"
    env.mkdir()
    if retained == "different":
        (target / "note.txt").write_text("a local note", encoding="utf-8")
    if retained == "renamed":
        (target / "SKILL.md").rename(target / "notes.md")
    reset_id = _finish_reset(drive)
    def seed():
        if retained != "renamed":
            skill = SimpleNamespace(location="native", name=target.name, skill_dir=target,
                                    manifest=SimpleNamespace(version="1.0.0"))
            skill_builtin.record_converted_builtin(drive, skill, [], seed_dir=source.parent)

    monkeypatch.setattr("ouroboros.launcher_bootstrap.ensure_data_skills_seeded", seed)
    monkeypatch.setattr(installer, "settle_pending_updates_at_startup", lambda *_: None)
    assert skill_starter.skills_startup(drive, {}, provider_ready=False) == "fresh"
    converted = read_install_record(drive, target.name)
    if retained == "matching":
        # The kept bytes are exactly the bundled release: the app's own copy under today's built-in trust.
        from ouroboros.settings_integrity import skill_settings

        assert converted["converted_from"] == ".seed-origin"
        assert converted["basis"] == skill_builtin.builtin_trust(skill_settings(strict=True))  # the strict read
        assert converted["release"]["digest"] == converted["base_digest"] == item["digest"]
        assert not converted["turn_on_when_ready"] and "modified" not in converted and converted["official"]
        assert skill_builtin._changed_since_install(drive, target.name, target) is False
    elif retained == "different":
        assert converted["converted_from"] == ".seed-origin" and converted["basis"] == "review"
        assert not converted["turn_on_when_ready"] and not converted["release"]["digest"] and converted["modified"]
    accepted = []
    monkeypatch.setattr(installer, "accept_and_turn_on", lambda _d, name, **_k: accepted.append(name) or {})
    def install():
        # A matching built-in is adopted on the default path too; a changed one is refused even on an explicit tick.
        return installer.install_item(drive, item["id"], rows=[row], starter_reset_id=reset_id,
                                      starter_adopt=retained != "matching")

    if retained != "matching":
        with pytest.raises(installer.SkillInstallError) as refusal:
            install()
        assert refusal.value.code == "name_taken" and not accepted
        assert env.is_dir() and read_install_record(drive, target.name) == converted
        assert (target / ("note.txt" if retained == "different" else "notes.md")).is_file()
        return
    dropped = []
    monkeypatch.setattr("ouroboros.work_skill_payloads.drop_work_environment", lambda *args: dropped.append(args))
    result = install()
    record = read_install_record(drive, target.name)
    assert dropped == [("example", item["digest"])], "only the adopted release's own work environment"
    assert not env.exists() and record["starter_reset_id"] == reset_id and record["turn_on_when_ready"]
    assert record["basis"] == trust and record["release"]["digest"] == item["digest"]
    assert "converted_from" not in record
    assert bool(result.get("needs_review")) == (trust == "review")
    assert accepted == (["example"] if trust == "trusted" else [])


@pytest.mark.parametrize("kind", ["hub", "builtin"])
def test_default_can_finish_only_its_published_directory(tmp_path, monkeypatch, kind):
    drive = tmp_path / "profile"
    (drive / "skills").mkdir(parents=True)
    row, item, source = _release(monkeypatch, tmp_path, kind)
    monkeypatch.setattr(installer, "accept_and_turn_on", lambda *_a, **_k: pytest.fail("unexpected acceptance"))
    original = installer.write_install_record
    def interrupted(*_args):
        raise OSError("fixture record is temporarily unavailable")

    monkeypatch.setattr(installer, "write_install_record", interrupted)
    def install():
        return installer.install_item(drive, item["id"], rows=[row], starter_reset_id="reset")

    with pytest.raises(installer.SkillInstallError) as pending:
        install()
    assert pending.value.code == "landing_pending"
    target = drive / "skills" / installer.BUCKETS[kind] / "example"
    own = target.rename(target.with_name(".previous-fixture"))
    other = write_skill(target.parent, target.name)
    with pytest.raises(installer.SkillInstallError) as conflict:
        install()
    assert conflict.value.code == "name_taken"
    assert (other / "SKILL.md").read_bytes() == (source / "SKILL.md").read_bytes()
    assert read_install_record(drive, "example") is None
    other.rename(other.with_name(".other-fixture"))
    own.rename(target)
    monkeypatch.setattr(installer, "write_install_record", original)
    assert install()["needs_review"] and read_install_record(drive, "example")["starter_reset_id"] == "reset"


def test_registry_starter_declines_the_resolved_folder_before_repair(tmp_path, monkeypatch):
    bucket = tmp_path / "clawhub"
    (bucket / "resolved").mkdir(parents=True)
    cleanup = []
    staged = SimpleNamespace(staging_dir=tmp_path / "empty", has_plugin_manifest=False,
                             cleanup=lambda: cleanup.append(True))
    adapter = SimpleNamespace(ok=True, sanitized_name="original", target_dirname="original",
                              provenance={"install_specs": {"auto": []}})
    monkeypatch.setattr(registry, "_clawhub_skills_root", lambda *_: bucket)
    monkeypatch.setattr(registry, "_registry_info", lambda *_a, **_k: SimpleNamespace(is_plugin=False, latest_version="1"))
    monkeypatch.setattr(registry, "_registry_download", lambda *_a, **_k: SimpleNamespace(content=b"", sha256="x"))
    monkeypatch.setattr(registry, "_stage_archive", lambda *_a, **_k: staged)
    monkeypatch.setattr(registry, "adapt_openclaw_skill", lambda *_a, **_k: adapter)
    monkeypatch.setattr(registry, "dedupe_marketplace_skill_name", lambda *_a, **_k: "resolved")
    monkeypatch.setattr(registry, "_rewrite_staged_identity", lambda *_: "")
    monkeypatch.setattr(registry, "read_deps_state", lambda *_: pytest.fail("occupied target reached repair"))
    monkeypatch.setattr(registry, "snapshot_payload_state", lambda *a, **kw: pytest.fail("occupied target reached publication"))
    result = registry.install_skill(tmp_path, tmp_path, slug="example", auto_review=False,
                                    registry_url="http://127.0.0.1", install_record={"starter_reset_id": "reset"})
    assert result.error_code == "name_taken" and result.sanitized_name == "resolved" and cleanup == [True]


def test_registry_retry_checks_the_selected_row_and_recorded_origin(tmp_path, monkeypatch):
    row = {"kind": "registry", "id": "catalog", "url": "http://127.0.0.1/first", "name": "catalog", "trust": "review"}
    item = {"id": "catalog/example", "name": "", "registry_slug": "example"}
    record = {"source": dict(row), "entry": "example", "starter_reset_id": "reset"}
    scans = []
    monkeypatch.setattr(installer, "find_item", lambda *_a, **_k: (row, item, {}))
    monkeypatch.setattr(installer, "installed_index", lambda *_: scans.append(True) or {
        "example": {"record": record, "locations": ["clawhub"]}})
    monkeypatch.setattr("ouroboros.marketplace.provenance.read_provenance",
                        lambda *_: {"registry_url": "http://127.0.0.1/first"})
    assert "own_landing" not in installer.plan_install(tmp_path, item["id"]) and not scans
    assert installer.plan_install(tmp_path, item["id"], starter_reset_id="reset")["own_landing"] == record
    row["url"] = "http://127.0.0.1/second"
    assert "own_landing" not in installer.plan_install(tmp_path, item["id"], starter_reset_id="reset")
    row.update(id="second", url="http://127.0.0.1/first")
    assert "own_landing" not in installer.plan_install(tmp_path, item["id"], starter_reset_id="reset")


def test_an_unread_policy_defers_the_reset_conversion_and_writes_no_trust(tmp_path, monkeypatch):
    """A kept built-in holding exactly its bundled bytes takes the built-in trust read strictly: an unreadable
    settings document raises (the identity conversion keeps no receipt then, so it runs again at the next start)
    and writes no record; once the document reads, the record carries that read's trust."""
    from ouroboros import settings_integrity

    drive = tmp_path / "profile"
    source = write_skill(tmp_path / "repo" / "skills", "example")
    target = write_skill(drive / "skills/native", "example")
    (target / ".seed-origin").write_text("source=builtin\n", encoding="utf-8")
    _finish_reset(drive)
    document = {"readable": False}

    def strict_read(*_a, strict=False, **_k):
        if strict and not document["readable"]:
            raise settings_integrity.SettingsDocumentUnknown("fixture: the document cannot be read")
        return {"OUROBOROS_TRUST_NATIVE_SEEDED_SKILLS": "false"}

    monkeypatch.setattr(settings_integrity, "skill_settings", strict_read)
    skill = SimpleNamespace(location="native", name="example", skill_dir=target,
                            manifest=SimpleNamespace(version="1.0.0"))
    with pytest.raises(settings_integrity.SettingsDocumentUnknown):
        skill_builtin.record_converted_builtin(drive, skill, [], seed_dir=source.parent)
    assert read_install_record(drive, "example") is None
    document["readable"] = True
    assert skill_builtin.record_converted_builtin(drive, skill, [], seed_dir=source.parent)
    assert read_install_record(drive, "example")["basis"] == skill_builtin.builtin_trust(
        {"OUROBOROS_TRUST_NATIVE_SEEDED_SKILLS": "false"}) == "review"


def test_bundled_bytecode_is_skipped_only_on_the_bundled_side(tmp_path):
    """W3-6: what a built-in landing never copies from the app's bundled tree (Python's ``__pycache__`` and a loose
    ``*.pyc``) is outside the bundled release, which is then the landed copy's; a retry's comparison skips it on the
    bundled side alone. A kept copy holding either is refused, and outside the built-in bucket the bundled side is
    strict too. Without bytecode the bundled release is the ordinary digest."""
    import shutil

    bundled = write_skill(tmp_path / "app" / "skills", "example")
    kept = write_skill(tmp_path / "profile" / "skills" / "native", "example")
    (kept / ".seed-origin").write_text("source=builtin\n", encoding="utf-8")
    digest = installer.tree_release_digest(bundled)
    assert skill_builtin.bundled_release_digest(bundled) == digest
    (bundled / "__pycache__").mkdir()
    (bundled / "__pycache__" / "helper.cpython-310.pyc").write_bytes(b"inert bytecode fixture")
    (bundled / "loose.pyc").write_bytes(b"inert bytecode fixture")
    assert installer.tree_release_digest(bundled) != digest, "the ordinary digest of a folder still counts it"
    assert skill_builtin.bundled_release_digest(bundled) == digest
    landed = tmp_path / "landed" / "example"
    shutil.copytree(bundled, landed, ignore=skill_builtin.SHIPPED_IGNORE)
    assert sorted(path.name for path in landed.iterdir()) == ["SKILL.md"]
    assert installer.tree_release_digest(landed, bucket="native") == digest
    assert installer._matches_retained_release(bundled, kept, digest, bucket="native")
    assert skill_builtin.bundled_release_match(bundled, kept) == digest
    assert not installer._same_plain_tree(bundled, kept, bucket="ouroboroshub")
    for extra in ("loose.pyc", "__pycache__/helper.cpython-310.pyc"):
        (kept / extra).parent.mkdir(exist_ok=True)
        (kept / extra).write_bytes(b"inert bytecode fixture")
        assert not installer._matches_retained_release(bundled, kept, digest, bucket="native")
        assert skill_builtin.bundled_release_match(bundled, kept) == ""
        (kept / extra).unlink()


def test_a_bundled_release_never_leaves_a_declared_file_out_of_its_digest(tmp_path):
    """W3-6: a manifest entry or script naming a file a built-in landing would not copy refuses the bundled release
    instead of hashing it without that file; the predicate is the landing's own ignore rule on every path part."""
    bundled = write_skill(tmp_path / "app" / "skills", "example")
    (bundled / "lib").mkdir()
    (bundled / "lib" / "helper.pyc").write_bytes(b"inert bytecode fixture")
    for entry, scripts in (("lib/helper.pyc", []), ("", [{"name": "__pycache__/run.cpython-310.pyc"}])):
        with pytest.raises(ValueError, match="does not copy"):
            skill_builtin.bundled_release_digest(bundled, SimpleNamespace(entry=entry, scripts=scripts))
    assert [skill_builtin.not_shipped(rel) for rel in (
        "lib/helper.pyc", "__pycache__/x.py", "a.pyc/b.py", "lib/helper.py", "scripts/run.py")] == [
        True, True, True, False, False]


def test_the_builtin_catalog_offers_the_release_its_landing_copies(tmp_path):
    """W3-6: the bundled catalog reads each built-in over the files its landing copies, so bytecode in the app's tree
    leaves the offered and endorsed release as it is without it."""
    from ouroboros import skill_source_catalog as catalog

    bundled = write_skill(tmp_path / "app" / "skills", "example")
    digest = installer.tree_release_digest(bundled)
    (bundled / "__pycache__").mkdir()
    (bundled / "__pycache__" / "helper.cpython-310.pyc").write_bytes(b"inert bytecode fixture")
    (bundled / "loose.pyc").write_bytes(b"inert bytecode fixture")
    snapshot = catalog.builtin_snapshot(tmp_path / "app")
    entry = next(item for item in snapshot["entries"] if item["name"] == "example")
    assert entry["digest"] == digest == snapshot["official"]["example"]["digest"]


def test_a_review_retry_of_a_builtin_landing_ignores_the_bundles_import_cache(tmp_path, monkeypatch):
    """W3-6 pin: a reviewed built-in this Reset landed, then retried once the app's bundled tree holds Python's
    import cache and a loose ``*.pyc``, resumes its own landing: nothing lands again, the record stays and the review
    still waits. A first landing from that tree publishes the same release without the bytecode."""
    drive = tmp_path / "profile"
    (drive / "skills").mkdir(parents=True)
    row, item, source = _release(monkeypatch, tmp_path, "builtin")
    monkeypatch.setattr(installer, "accept_and_turn_on", lambda *_a, **_k: pytest.fail("a reviewed source is not accepted"))
    monkeypatch.setattr("ouroboros.skill_review_runner.review_job_recorded", lambda *_a: False)

    def install():
        return installer.install_item(drive, item["id"], rows=[row], starter_reset_id="reset")

    first = install()
    target = drive / "skills" / "native" / "example"
    landed = read_install_record(drive, "example")
    assert first["needs_review"] and landed["starter_reset_id"] == "reset" and not (target / "__pycache__").exists()
    cache = source / "__pycache__"
    cache.mkdir()
    (cache / "example.cpython-310.pyc").write_bytes(b"inert bytecode fixture")
    (source / "loose.pyc").write_bytes(b"inert bytecode fixture")
    assert skill_builtin.bundled_release_digest(source) == item["digest"]
    assert installer.plan_install(drive, item["id"], rows=[row], starter_reset_id="reset")["own_landing"] == landed
    retried = install()
    assert retried["needs_review"] and retried["digest"] == item["digest"]
    assert read_install_record(drive, "example") == landed
    assert not (target / "__pycache__").exists() and not (target / "loose.pyc").exists()
    fresh = tmp_path / "fresh"
    (fresh / "skills").mkdir(parents=True)
    published = installer.install_item(fresh, item["id"], rows=[row], starter_reset_id="reset")
    assert published["needs_review"] and published["digest"] == item["digest"]
    assert sorted(path.name for path in (fresh / "skills" / "native" / "example").iterdir()) == [
        ".seed-origin", "SKILL.md"]


def test_an_adoption_drops_only_its_own_releases_dependency_build_in_the_work_domain(tmp_path, monkeypatch):
    """W3-11 on a stand-in work domain (plain folders under the test's own directory, no container): adopting a kept
    copy removes the dependency build of that release's work copy alone; its payload, other work files and other
    releases' copies stay, and without a managed domain or a release nothing is touched."""
    import pathlib
    import shutil

    from ouroboros import work_skill_payloads as payloads

    staging, removed, domain = tmp_path / "staging", [], payloads.work_domain
    monkeypatch.setattr(domain, "managed", lambda: True)
    monkeypatch.setattr(domain, "staging_path", lambda *parts: str(staging.joinpath(*parts)))
    monkeypatch.setattr(domain, "is_dir", lambda path: pathlib.Path(path).is_dir())
    monkeypatch.setattr(domain, "entries", lambda path: sorted(
        (entry.name, "dir" if entry.is_dir() else "file") for entry in pathlib.Path(path).iterdir()))
    monkeypatch.setattr(domain, "remove_tree", lambda path, **_k: removed.append(pathlib.Path(path).name)
                        or shutil.rmtree(path))
    adopted, other = "a" * 64, "b" * 64
    for release in (adopted, other):
        home = staging / "skills" / "example" / release
        (home / ".ouroboros_env" / "lib").mkdir(parents=True)
        (home / "SKILL.md").write_text("inert payload", encoding="utf-8")
        (home / "notes.txt").write_text("an unrelated work file", encoding="utf-8")
    home = staging / "skills" / "example" / adopted
    (home / "node_modules").mkdir()
    payloads.drop_work_environment("example", adopted)
    assert sorted(removed) == [".ouroboros_env", "node_modules"]
    assert (home / "SKILL.md").is_file() and (home / "notes.txt").is_file()
    assert (staging / "skills" / "example" / other / ".ouroboros_env" / "lib").is_dir()
    payloads.drop_work_environment("example", "")
    monkeypatch.setattr(domain, "managed", lambda: False)
    payloads.drop_work_environment("example", other)
    assert len(removed) == 2, "nothing more was removed"
    assert (staging / "skills" / "example" / other / ".ouroboros_env").is_dir()


def test_a_hidden_kept_builtin_is_never_reseeded_over(tmp_path, monkeypatch):
    """W3-9: a copy a Reset kept that no conversion proved (discovery skipped it: no record) stays on a version
    re-seed and on a release of a removed built-in; an ordinary unrecorded copy keeps the launcher's re-seed."""
    bundled = write_skill(tmp_path / "app" / "skills", "example", "2.0.0")
    kept = write_skill(tmp_path / "profile" / "skills" / "native", "example", "1.0.0")
    (kept / ".seed-origin").write_text("source=builtin\n", encoding="utf-8")
    drive = kept.parents[2]
    reseeded = []
    monkeypatch.setattr(skill_builtin, "install_builtin_skill", lambda name, **_k: reseeded.append(name) or {"ok": True})
    assert skill_builtin._changed_since_install(drive, "example", kept) is None
    assert skill_builtin.reseed_changed_builtins(drive, seed_dir=bundled.parent) == 1 and reseeded == ["example"]
    reseeded.clear()
    skill_starter.write_marker(drive, reset_id="fixture-reset", state="fresh")
    assert skill_builtin._changed_since_install(drive, "example", kept) is True
    assert skill_builtin.reseed_changed_builtins(drive, seed_dir=bundled.parent) == 0 and not reseeded
    assert (kept / "SKILL.md").is_file()


def test_registry_starter_publication_resumes_only_its_own_folder(tmp_path, monkeypatch):
    """W3-3: a stop after the registry folder was published, before its provenance and record, leaves a journal;
    only this choice's retry finishes exactly that folder."""
    from ouroboros.marketplace.provenance import read_provenance

    drive = tmp_path / "profile"
    bucket = drive / "skills" / installer.REGISTRY_BUCKET
    staging = write_skill(bucket / ".staging", "resolved")
    row = {"kind": "registry", "id": "catalog", "url": "http://127.0.0.1/first", "name": "catalog", "trust": "review"}
    item = {"id": "catalog/example", "name": "", "registry_slug": "example"}
    record = {"source": {"id": "catalog", "kind": "registry", "name": "catalog"}, "entry": "example",
              "release": {"version": "1", "digest": "f" * 64}, "basis": "review", "official": False,
              "installed_by": "owner", "turn_on_when_ready": True, "starter_reset_id": "reset"}
    provenance = {"registry_url": "http://127.0.0.1/first", "version": "1"}
    target = bucket / "resolved"
    record_store.journal_starter_publication(drive, staging, target, record, provenance=provenance)
    staging.rename(target)  # the exclusive publication landed; the process stopped before provenance and record
    monkeypatch.setattr(installer, "find_item", lambda *_a, **_k: (row, item, {}))
    assert "registry_landing" not in installer.plan_install(drive, item["id"], starter_reset_id="other")
    plan = installer.plan_install(drive, item["id"], starter_reset_id="reset")
    assert plan["name"] == "resolved" and plan["registry_landing"]["record"] == record
    original = (target / "SKILL.md").read_bytes()
    (target / "SKILL.md").unlink()  # someone else's manifest now: the folder is no longer what was published
    (target / "SKILL.md").write_bytes(original)
    assert "registry_landing" not in installer.plan_install(drive, item["id"], starter_reset_id="reset")
    with pytest.raises(installer.SkillInstallError) as changed:
        installer._finish_registry_publication(drive, "resolved", plan["registry_landing"])
    assert changed.value.code == "name_taken"
    assert read_install_record(drive, "resolved") is None and read_provenance(drive, "resolved") is None


def test_registry_starter_publication_finishes_with_provenance_and_record(tmp_path, monkeypatch):
    from ouroboros.marketplace.provenance import read_provenance

    drive = tmp_path / "profile"
    bucket = drive / "skills" / installer.REGISTRY_BUCKET
    staging = write_skill(bucket / ".staging", "resolved")
    record = {"source": {"id": "catalog", "kind": "registry", "name": "catalog"}, "entry": "example",
              "release": {"version": "1", "digest": "f" * 64}, "basis": "review", "official": False,
              "installed_by": "owner", "turn_on_when_ready": True, "starter_reset_id": "reset"}
    target = bucket / "resolved"
    record_store.journal_starter_publication(drive, staging, target, record,
                                          provenance={"registry_url": "http://127.0.0.1/first", "version": "1"})
    staging.rename(target)
    claim = record_store.published_starter_claim(drive, target)
    written = installer._finish_registry_publication(drive, "resolved", claim)
    assert written["starter_reset_id"] == "reset" and read_install_record(drive, "resolved")["entry"] == "example"
    assert read_provenance(drive, "resolved")["registry_url"] == "http://127.0.0.1/first"
    journal, pin = record_store.starter_landing_paths(drive, target)
    assert not journal.exists() and not pin.exists() and (target / "SKILL.md").is_file()


def test_a_starter_record_is_written_only_while_its_folder_is_still_its_own(tmp_path):
    """W3-3: the published claim is read again right before the provenance and right before the install record,
    on the first registry landing and on a resumed one alike: a folder that is no longer this landing's gets
    neither, and nothing is rolled back."""
    from ouroboros.marketplace.provenance import read_provenance

    drive = tmp_path / "profile"
    bucket = drive / "skills" / installer.REGISTRY_BUCKET
    staging = write_skill(bucket / ".staging", "resolved")
    record = {"source": {"id": "catalog", "kind": "registry", "name": "catalog"}, "entry": "example",
              "release": {"version": "1", "digest": "f" * 64}, "basis": "review", "official": False,
              "installed_by": "owner", "turn_on_when_ready": True, "starter_reset_id": "reset"}
    target = bucket / "resolved"
    record_store.journal_starter_publication(drive, staging, target, record,
                                          provenance={"registry_url": "http://127.0.0.1/first", "version": "1"})
    staging.rename(target)
    assert record_store.own_publication(drive, target, record)
    assert not record_store.own_publication(drive, target, {**record, "entry": "another"})
    original = (target / "SKILL.md").read_bytes()
    (target / "SKILL.md").unlink()
    (target / "SKILL.md").write_bytes(original)  # another manifest now: no longer the published folder
    assert not record_store.own_publication(drive, target, record)
    with pytest.raises(installer.SkillInstallError) as changed:
        installer._finish_starter_landing(drive, target, record)
    assert changed.value.code == "name_taken"
    held = registry._record_landed(drive, "resolved", target, {"registry_url": "http://127.0.0.1/first"}, record,
                                   starter=True)
    assert held == "name_taken" and read_install_record(drive, "resolved") is None
    assert read_provenance(drive, "resolved") is None and (target / "SKILL.md").read_bytes() == original


def test_an_owner_uninstall_retires_the_resets_unsettled_item_and_its_bound_card(tmp_path, monkeypatch):
    """W4-5, W4-11: an uninstall confirmed after Finish is newer than the Reset's list. Its unsettled item for that
    skill is skipped, including on a retry after a run in flight wrote it back as pending; the connection card bound
    to the removed installation is retired with its code, a card still waiting for its own install keeps waiting; an
    explicit install afterwards is the owner's own and lands."""
    drive = tmp_path / "profile"
    row, item, source = _release(monkeypatch, tmp_path, "builtin")
    reset_id = _finish_reset(drive)
    monkeypatch.setattr(installer, "accept_and_turn_on", lambda *_a, **_k: {})
    monkeypatch.setattr("ouroboros.deployment_extensions.change_refusal", lambda *_a: "")
    assert installer.install_item(drive, item["id"], rows=[row], starter_reset_id=reset_id)["name"] == "example"
    code = "A" * 32
    bound = {"skill": "example", "reset_id": reset_id, "post": "waiting", "code": code, "installation": "fixture",
             "release": item["digest"], "at": "t"}
    waiting = {"skill": "telegram", "reset_id": reset_id, "post": "pending", "code": code, "release": "r", "at": "t"}
    skill_starter.update_marker(drive, lambda m: {
        "state": "pending", "origin": "onboarding", "requested": [item["id"]], "reset_reselect": True,
        "resolve_default": False, "connections": [bound, waiting],
        "results": {item["id"]: {"status": "pending", "code": "review_handoff", "name": "example"}}})
    assert installer.uninstall_installed(drive, "example")["ok"]
    marker = skill_starter.read_marker(drive)
    assert marker["results"][item["id"]]["code"] == "owner_uninstalled"
    assert marker["withdrawn"] == {item["id"]: {"name": "example", "reset_id": reset_id}}
    retired, kept = marker["connections"]
    assert retired["post"] == "failed: the owner uninstalled the skill" and "code" not in retired
    assert kept == waiting
    skill_starter.update_marker(drive, lambda m: {"state": "pending", "results": {
        item["id"]: {"status": "pending", "code": "review_handoff", "name": "example"}}})  # a run in flight wrote it
    assert skill_starter.read_marker(drive)["results"][item["id"]]["code"] == "owner_uninstalled"
    monkeypatch.setattr(skill_starter, "_current_settings", lambda: {"OUROBOROS_SKILL_SOURCES": json.dumps([row])})
    monkeypatch.setattr(skill_starter, "_install_one", lambda *_a, **_k: pytest.fail("the uninstall stands"))
    marker = skill_starter.run_starter(drive, None, origin="onboarding", expected_reset_id=reset_id)
    assert marker["results"][item["id"]]["code"] == "owner_uninstalled" and marker["state"] == "done"
    assert installer.install_item(drive, item["id"], rows=[row], repo_dir=source.parent.parent)["name"] == "example"
    assert read_install_record(drive, "example")["entry"] == "example"


def test_an_uninstall_queued_before_the_starter_job_withdraws_its_choice_inside_the_lane(tmp_path, monkeypatch):
    """W4-5: the uninstall and the starter's install share the lifecycle lane. An uninstall queued first finishes
    first; the install job then reads the withdrawn choice inside the lane and installs nothing. The choice is named
    by the removed record's source and entry, also when its folder is named otherwise and before the run saved the
    item's first outcome; a run in flight saving its own pending copy keeps it settled. A finished list records
    nothing, and another Reset keeps none of the previous Reset's facts. Inert: the lane and the installer are
    stubs, nothing is fetched or removed."""
    drive = tmp_path / "profile"
    reset_id = _finish_reset(drive)
    item_id, other = "catalog/example", "catalog/other"
    skill_starter.update_marker(drive, lambda m: {"state": "running", "origin": "onboarding", "results": {},
                                                  "requested": [item_id, other], "reset_reselect": True,
                                                  "resolve_default": False})
    order = []

    def lane(_drive, kind, _target, runner, **_kw):
        order.append("uninstall")  # queued before the starter's job: it runs first
        skill_starter.after_owner_uninstall(drive, "example-folder", {"source": {"id": "catalog"}, "entry": "example"})
        order.append(kind)
        return runner()

    monkeypatch.setattr(installer, "run_in_lane", lane)
    monkeypatch.setattr(installer, "install_item", lambda *_a, **_k: pytest.fail("the uninstall stands"))
    outcome = skill_starter._install_one(drive, item_id, [], None, reset_id)
    assert order == ["uninstall", "install"]
    assert outcome["status"] == "skipped" and outcome["code"] == "owner_uninstalled"
    fact = {"name": "example-folder", "reset_id": reset_id}
    assert skill_starter.read_marker(drive)["withdrawn"] == {item_id: fact}
    saved = skill_starter._write_marker(drive, expected_reset_id=reset_id, results={
        item_id: {"status": "pending", "code": "fetch_failed"}, other: {"status": "pending", "code": "fetch_failed"}})
    assert saved["results"][item_id]["code"] == "owner_uninstalled" and saved["results"][other]["status"] == "pending"

    skill_starter.update_marker(drive, lambda m: {"state": "done"})
    skill_starter.after_owner_uninstall(drive, "other", {"source": {"id": "catalog"}, "entry": "other"})
    assert skill_starter.read_marker(drive)["withdrawn"] == {item_id: fact}  # a finished list notes nothing

    skill_starter.update_marker(drive, lambda m: {"reset_id": "next", "state": "running", "results": {}})
    assert skill_starter._withdrawn_choice(skill_starter.read_marker(drive), item_id) == ""
    skill_starter.after_owner_uninstall(drive, "other", {"source": {"id": "catalog"}, "entry": "other"})
    assert skill_starter.read_marker(drive)["withdrawn"] == {other: {"name": "other", "reset_id": "next"}}


def test_a_choice_no_source_resolved_at_finish_is_never_installed_automatically(tmp_path, monkeypatch):
    """W4-7: an id whose source no row named at Finish is bound as unresolved; a source added later under that id
    installs nothing on its own. A known source keeps the identity it had, so an offline one can still retry."""
    from ouroboros.skill_sources import load_sources

    drive = tmp_path / "profile"
    reset_id = _finish_reset(drive)
    selection = json.loads(skill_starter.reset_selection_for_completion(
        drive, {}, ["ghost/example", "builtin/example"], settings={}))
    assert selection["sources"]["ghost"] == {"key": "", "part": "", "unresolved": True}
    assert selection["sources"]["builtin"]["key"] and "unresolved" not in selection["sources"]["builtin"]
    ghost = {"id": "ghost", "kind": "git", "name": "Ghost", "url": "https://example.invalid/ghost.git", "ref": "main",
             "trust": "review", "confirmed": True}
    monkeypatch.setattr(skill_starter, "_current_settings", lambda: {"OUROBOROS_SKILL_SOURCES": json.dumps([ghost])})
    monkeypatch.setattr(installer, "run_in_lane", lambda _d, _k, _i, job, **_kw: job())
    monkeypatch.setattr(installer, "install_item", lambda *_a, **_k: pytest.fail("never from a source added later"))
    skill_starter.update_marker(drive, lambda m: {"state": "running", "origin": "onboarding", "reset_reselect": True,
                                                  "requested": ["ghost/example"],
                                                  "selected_sources": selection["sources"]})
    rows = load_sources(skill_starter._current_settings())
    outcome = skill_starter._install_one(drive, "ghost/example", rows, None, reset_id)
    assert (outcome["status"], outcome["code"]) == ("failed", "source_unresolved")


def test_startup_conversion_defers_a_registry_publication_its_journal_still_owns(tmp_path):
    """W4-8: a stop after the registry starter's provenance and before its record leaves a ClawHub sidecar and the
    journal. Startup conversion leaves that folder to its recovery, which writes the exact record; a sidecar-era
    folder with no journal converts as before."""
    from ouroboros.marketplace.provenance import write_provenance

    drive = tmp_path / "profile"
    bucket = drive / "skills" / installer.REGISTRY_BUCKET
    staging = write_skill(bucket / ".staging", "resolved")
    (staging / ".clawhub.json").write_text('{"slug": "example"}', encoding="utf-8")
    record = {"source": {"id": "catalog", "kind": "registry", "name": "catalog"}, "entry": "example",
              "release": {"version": "1", "digest": "f" * 64}, "basis": "review", "official": False,
              "installed_by": "owner", "turn_on_when_ready": True, "starter_reset_id": "reset"}
    provenance = {"source": "clawhub", "slug": "example", "registry_url": "http://127.0.0.1/first", "version": "1"}
    target = bucket / "resolved"
    record_store.journal_starter_publication(drive, staging, target, record, provenance=provenance)
    staging.rename(target)
    write_provenance(drive, "resolved", provenance)  # stopped here, before the install record
    report = record_store.convert_legacy_records(drive, rows=[])
    assert report["deferred"] == ["resolved"] and read_install_record(drive, "resolved") is None
    written = installer._finish_registry_publication(
        drive, "resolved", record_store.published_starter_claim(drive, target))
    assert written["entry"] == "example" and written["starter_reset_id"] == "reset" and "legacy" not in written
    older = write_skill(bucket, "older")
    (older / ".clawhub.json").write_text('{"slug": "older"}', encoding="utf-8")
    write_provenance(drive, "older", {"source": "clawhub", "slug": "older", "version": "0"})
    assert record_store.convert_legacy_records(drive, rows=[])["converted"] == ["older"]


def test_a_reset_landing_resumes_its_own_release_after_the_catalog_moved_on(tmp_path, monkeypatch):
    """W5-5: a stop after a review-required landing (its record written, or only its publication journal) and before
    its review was recorded resumes that one local payload when the catalog offers a newer release meanwhile: it is
    checked against the release it recorded and handed to review; the newer release stays for Update. A payload that
    is no longer that release is left as it is. Inert: the catalog read is a stub and nothing is fetched."""
    drive = tmp_path / "profile"
    row, item, _source = _release(monkeypatch, tmp_path, "hub")
    reset_id = _finish_reset(drive)
    first = installer.install_item(drive, item["id"], rows=[row], starter_reset_id=reset_id)
    assert first["needs_review"] and first["digest"] == item["digest"]
    landed = read_install_record(drive, "example")
    newer = {**item, "version": "2.0.0", "digest": "f" * 64}
    monkeypatch.setattr(installer, "find_item", lambda *_a, **_k: (row, newer, {}))
    resumed = installer.install_item(drive, item["id"], rows=[row], starter_reset_id=reset_id)
    assert (resumed["name"], resumed["digest"], resumed["needs_review"]) == ("example", item["digest"], True)
    assert read_install_record(drive, "example") == landed

    # A stop right after the publication, before its record: the journal's own record is finished, at its release.
    target = drive / "skills" / installer.BUCKETS["hub"] / "example"
    record_store.install_record_path(drive, "example").unlink()
    staging = target.parent / ".staging" / "example-again"
    staging.parent.mkdir(parents=True, exist_ok=True)
    target.rename(staging)
    record_store.journal_starter_publication(drive, staging, target, landed)
    staging.rename(target)
    finished = installer.install_item(drive, item["id"], rows=[row], starter_reset_id=reset_id)
    assert (finished["digest"], finished["needs_review"]) == (item["digest"], True)
    assert read_install_record(drive, "example")["release"] == landed["release"]

    (target / "SKILL.md").write_text("---\nname: example\ndescription: changed\nversion: 1.0.0\ntype: instruction\n"
                                     "---\nOther words.\n", encoding="utf-8")
    with pytest.raises(installer.SkillInstallError) as changed:
        installer.install_item(drive, item["id"], rows=[row], starter_reset_id=reset_id)
    assert changed.value.code == "name_taken"


def test_a_source_finish_did_not_bind_is_classified_before_any_refresh(tmp_path, monkeypatch):
    """W5-6: an unresolved id, or a known id another source now holds, is settled from the views Finish bound before
    any source is refreshed: the replacement repository is never read. Inert: refresh and install are stubs."""
    drive = tmp_path / "profile"
    reset_id = _finish_reset(drive)
    known = {"id": "known", "kind": "git", "name": "Known", "url": "https://example.invalid/known.git", "ref": "main",
             "trust": "review", "confirmed": True}
    selection = json.loads(skill_starter.reset_selection_for_completion(
        drive, {}, ["ghost/example", "known/example"],
        settings={"OUROBOROS_SKILL_SOURCES": json.dumps([known])}))
    ghost = {**known, "id": "ghost", "url": "https://example.invalid/ghost.git"}
    moved = {**known, "url": "https://example.invalid/another.git"}
    monkeypatch.setattr(skill_starter, "_current_settings",
                        lambda: {"OUROBOROS_SKILL_SOURCES": json.dumps([ghost, moved])})
    monkeypatch.setattr("ouroboros.skill_source_catalog.refresh_source", lambda *_a, **_k: pytest.fail("not read"))
    monkeypatch.setattr(skill_starter, "_install_one", lambda *_a, **_k: pytest.fail("never installed"))
    skill_starter.update_marker(drive, lambda m: {"state": "running", "origin": "onboarding", "reset_reselect": True,
                                                  "requested": ["ghost/example", "known/example"], "results": {},
                                                  "resolve_default": False, "selected_sources": selection["sources"]})
    marker = skill_starter.run_starter(drive, None, origin="onboarding", expected_reset_id=reset_id)
    assert {item: result["code"] for item, result in marker["results"].items()} == {
        "ghost/example": "source_unresolved", "known/example": "source_changed"}
    assert marker["state"] == "done"


def test_an_uninstall_withdraws_the_same_repository_s_item_in_another_view_only(tmp_path, monkeypatch):
    """W5-10, W5-13: a converted Hub record names Community where the choice names Official of the same repository:
    one destination, one ``source_key``, so its uninstall withdraws that choice; a namesake from another repository
    stays chosen. Under resolved defaults the record's own default item is withdrawn before it is even listed."""
    drive = tmp_path / "profile"
    reset_id = _finish_reset(drive)
    url = "https://example.invalid/hub"
    rows = [{"id": "ouroboros", "kind": "hub", "name": "Hub", "url": url, "part": "official", "trust": "trusted"},
            {"id": "community", "kind": "hub", "name": "Hub", "url": url, "part": "community", "trust": "review"},
            {"id": "elsewhere", "kind": "hub", "name": "Other", "url": "https://example.invalid/other",
             "part": "official", "trust": "review"}]
    monkeypatch.setattr(skill_starter, "_current_settings", lambda: {"OUROBOROS_SKILL_SOURCES": json.dumps(rows)})
    converted = {"source": {"id": "community", "kind": "hub", "url": url, "part": "community"}, "entry": "example",
                 "converted_from": ".ouroboroshub.json"}
    skill_starter.update_marker(drive, lambda m: {"state": "pending", "results": {}, "resolve_default": False,
                                                  "requested": ["ouroboros/example", "elsewhere/example"]})
    skill_starter.after_owner_uninstall(drive, "example", converted)
    marker = skill_starter.read_marker(drive)
    assert set(marker["withdrawn"]) == {"ouroboros/example"}
    assert marker["withdrawn"]["ouroboros/example"] == {"name": "example", "reset_id": reset_id}

    skill_starter.update_marker(drive, lambda m: {"requested": [], "results": {}, "withdrawn": {},
                                                  "resolve_default": True})
    official = {"source": {"id": "ouroboros", "kind": "hub", "url": url, "part": "official"}, "entry": "example"}
    skill_starter.after_owner_uninstall(drive, "example", official)
    assert set(skill_starter.read_marker(drive)["withdrawn"]) == {"ouroboros/example"}


def test_the_durable_uninstall_mark_withdraws_a_choice_the_marker_never_noted(tmp_path, monkeypatch):
    """W5-11: the one remover's durable mark keeps this Reset's id with the removed record's item and view key, so a
    choice committed while the marker was still fresh (its note skipped), or a stop before the marker's note, is
    not installed again; a mark of another Reset says nothing. Inert: the install itself is a stub."""
    from ouroboros.skill_uninstall_state import starter_uninstall_recorded, write_uninstall_tombstone
    from ouroboros.skill_sources import source_key

    drive = tmp_path / "profile"
    reset_id = _finish_reset(drive)
    row = {"id": "ouroboros", "kind": "hub", "name": "Hub", "url": "https://example.invalid/hub", "part": "official",
           "trust": "review"}
    removed = {"source": {**row, "part": "community", "id": "community"}, "entry": "example"}
    monkeypatch.setattr(skill_starter, "_current_settings", lambda: {"OUROBOROS_SKILL_SOURCES": json.dumps([row])})
    write_uninstall_tombstone(drive, "example", source="community", removed=removed)
    assert not skill_starter.read_marker(drive).get("withdrawn")  # the offer is still fresh: the marker notes nothing
    assert starter_uninstall_recorded(drive, "community/example", reset_id, None)
    assert starter_uninstall_recorded(drive, "ouroboros/example", reset_id, source_key(row))
    assert not starter_uninstall_recorded(drive, "ouroboros/example", "another-reset", source_key(row))
    assert not starter_uninstall_recorded(drive, "elsewhere/example", reset_id, "git:another")

    monkeypatch.setattr(installer, "run_in_lane", lambda _d, _k, _i, job, **_kw: job())
    monkeypatch.setattr(installer, "install_item", lambda *_a, **_k: pytest.fail("the uninstall stands"))
    skill_starter.update_marker(drive, lambda m: {"state": "running", "origin": "onboarding", "results": {},
                                                  "requested": ["ouroboros/example"], "reset_reselect": True,
                                                  "resolve_default": False})
    outcome = skill_starter._install_one(drive, "ouroboros/example", [row], None, reset_id)
    assert (outcome["status"], outcome["code"]) == ("skipped", "owner_uninstalled")


def test_a_registry_folder_the_owner_uninstalled_is_refused_by_its_writer_at_the_final_folder(tmp_path, monkeypatch):
    """W5-11 r3: a registry entry names no folder (``name`` ''); its writer decides the folder only after the download
    (``_resolve_install_target``, here moved off the owner's own namesake). The uninstall mark of that final bucket
    and folder refuses this Reset's choice inside the writer before its first landing step, and the caller gets
    ``owner_uninstalled`` with its reason. The owner's own install and another Reset's choice pass on to landing;
    the namesake stays as it is. Inert: synthetic metadata and an empty staging folder; network, archive, grants and
    acceptance are stubs, and the landing step stops the run."""
    from ouroboros.marketplace.provenance import read_provenance
    from ouroboros.skill_uninstall_state import write_uninstall_tombstone

    drive = tmp_path / "profile"
    reset_id = _finish_reset(drive)
    (drive / "skills").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(skill_starter, "_current_settings", lambda: {})
    namesake = write_skill(tmp_path / "checkout", "example")  # the owner's own folder: the writer dodges its name
    kept = (namesake / "SKILL.md").read_bytes()
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(tmp_path / "checkout"))
    final = "example-clawhub"
    write_uninstall_tombstone(drive, final, source="clawhub", removed=None, bucket="clawhub")
    row = {"id": "catalog", "kind": "registry", "name": "catalog", "url": "http://127.0.0.1", "trust": "review"}
    item = {"id": "catalog/owner/slug", "name": "", "registry_slug": "owner/slug"}
    staging, cleanups, landed = tmp_path / "staging", [], []
    staging.mkdir()

    class Landed(Exception):
        pass

    def landing(adapter, *_a, **_k):  # the writer's first landing step, after every refusal
        landed.append(adapter.sanitized_name)
        raise Landed()

    monkeypatch.setattr(installer, "find_item", lambda *_a, **_k: (row, item, {}))
    monkeypatch.setattr("ouroboros.deployment_extensions.install_refusal", lambda *_: "")
    monkeypatch.setattr(registry, "_registry_info",
                        lambda *_a, **_k: SimpleNamespace(is_plugin=False, latest_version="1.0.0"))
    monkeypatch.setattr(registry, "_registry_download", lambda *_a, **_k: SimpleNamespace(content=b"", sha256="x"))
    monkeypatch.setattr(registry, "_stage_archive", lambda *_a, **_k: SimpleNamespace(
        staging_dir=staging, has_plugin_manifest=False, cleanup=lambda: cleanups.append(True)))
    monkeypatch.setattr(registry, "adapt_openclaw_skill", lambda *_a, **_k: SimpleNamespace(
        ok=True, blockers=[], sanitized_name="example", target_dirname="example",
        provenance={"install_specs": {"auto": []}}))
    monkeypatch.setattr(registry, "_registry_install_provenance", landing)
    monkeypatch.setattr("ouroboros.skill_loader.save_skill_grants", lambda *_a, **_k: pytest.fail("no grant"))
    monkeypatch.setattr(installer, "accept_and_turn_on", lambda *_a, **_k: pytest.fail("nothing is accepted"))

    with pytest.raises(installer.SkillInstallError) as refused:
        installer.install_item(drive, item["id"], rows=[row], starter_reset_id=reset_id)
    assert refused.value.code == "owner_uninstalled" and "uninstalled" in str(refused.value)
    assert landed == [] and cleanups == [True], "refused in the writer before its first landing step"
    assert not (drive / "skills" / "clawhub" / final).exists() and read_install_record(drive, final) is None
    assert not read_provenance(drive, final) and (namesake / "SKILL.md").read_bytes() == kept

    for kwargs in ({}, {"starter_reset_id": "another-reset"}):  # the owner's own install; another Reset's list
        with pytest.raises(Landed):
            installer.install_item(drive, item["id"], rows=[row], **kwargs)
    assert landed == [final, final], "both pass the check on to the landing of that same final folder"


@pytest.mark.parametrize("kind", ["hub", "builtin"])
def test_a_folder_named_by_its_entry_is_checked_before_its_landing(tmp_path, monkeypatch, kind):
    """W5-11 r3: a Hub, Git or built-in entry is its folder, so the landing checks the uninstall mark of that bucket
    and folder before anything lands; this also covers a removal without an install record. The owner's own install
    and another Reset's choice still land. Inert: the release is a local fixture and landing is a stub."""
    from ouroboros.skill_uninstall_state import write_uninstall_tombstone

    drive = tmp_path / "profile"
    reset_id = _finish_reset(drive)
    (drive / "skills").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(skill_starter, "_current_settings", lambda: {})
    row, item, _source = _release(monkeypatch, tmp_path, kind)
    write_uninstall_tombstone(drive, "example", source=kind, removed=None, bucket=installer.BUCKETS[kind])

    class Landed(Exception):
        pass

    monkeypatch.setattr(installer, "_land_release", lambda *_a, **_k: (_ for _ in ()).throw(Landed()))
    with pytest.raises(installer.SkillInstallError) as refused:
        installer.install_item(drive, item["id"], rows=[row], starter_reset_id=reset_id)
    assert refused.value.code == "owner_uninstalled"
    assert not (drive / "skills" / installer.BUCKETS[kind] / "example").exists()
    for kwargs in ({}, {"starter_reset_id": "another-reset"}):  # the owner's own install; another Reset's list
        with pytest.raises(Landed):
            installer.install_item(drive, item["id"], rows=[row], **kwargs)
