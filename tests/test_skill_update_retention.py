"""Reviewed updates retain a durable return path through the ordinary lifecycle."""
from __future__ import annotations

import json
import os
import pathlib
import stat
import threading
from types import SimpleNamespace

import pytest

from ouroboros import skill_source_install as installer
from ouroboros.skill_install_record import read_install_record
from ouroboros.skill_loader import SkillReviewState, find_skill, load_enabled, save_enabled, save_review_state, skill_state_dir
from ouroboros.skill_review import SkillReviewOutcome
from ouroboros.skill_review_runner import run_skill_review_lifecycle_blocking
from ouroboros.skill_source_catalog import tree_release_digest
from tests._extension_loader_shared import extension_tool_answer, version_plugin
from tests.test_skill_install_checks import registry_release, release  # noqa: F401  (fixtures)


def _pending(release):  # noqa: F811
    drive, folder, row, item = release
    row["trust"] = "trusted"
    installer.install_item(drive, item["id"])
    save_enabled(drive, "demo", True, actor="owner_ui")
    old = find_skill(drive, "demo")
    save_review_state(drive, "demo", SkillReviewState(status="clean", content_hash=old.content_hash))
    saved = {name: (skill_state_dir(drive, "demo") / name).read_bytes()
             for name in ("review.json", "grants.json", "install.json")}
    row["trust"] = "review"
    manifest = folder / "SKILL.md"
    manifest.write_text(manifest.read_text(encoding="utf-8").replace("1.0.0", "2.0.0"), encoding="utf-8")
    item.update(version="2.0.0", digest=tree_release_digest(folder))
    result = installer.run_in_lane(drive, "update", "demo", lambda: installer.update_installed(
        drive, "demo", mode="replace", rows=[row]))
    assert result["needs_review"]
    return old.content_hash, saved


def _review(drive, status):
    def impl(ctx, name):
        skill = find_skill(drive, name)
        findings = ([{"item": "skill_preflight", "verdict": "FAIL", "model": "deterministic_preflight"}]
                    if status == "pending" else [])
        save_review_state(drive, name, SkillReviewState(status=status, content_hash=skill.content_hash, findings=findings))
        return SkillReviewOutcome(skill_name=name, status=status, content_hash=skill.content_hash, findings=findings)
    return run_skill_review_lifecycle_blocking(SimpleNamespace(drive_root=drive, repo_dir=drive.parent, messages=[]),
                                              "demo", review_impl=impl, repo_path="")


@pytest.mark.parametrize("status,reason", [("blockers", "review_blockers"), ("pending", "preflight_failed")])
def test_failed_review_restores_previous_payload_state_and_execution(release, status, reason):  # noqa: F811
    drive, _folder, _row, item = release
    previous, saved = _pending(release)
    record = read_install_record(drive, "demo")
    assert record["pending_update"]["from_digest"] == previous
    assert record["pending_update"]["digest"] == item["digest"]
    assert not find_skill(drive, "demo").review.gate_for(item["digest"])["executable_review"]
    _review(drive, status)
    restored = find_skill(drive, "demo")
    assert restored.content_hash == previous and load_enabled(drive, "demo")
    assert restored.review.gate_for(previous)["executable_review"]
    record = read_install_record(drive, "demo")
    assert record["update_rejected"]["reason"] == reason
    assert record["update_rejected"]["digest"] == item["digest"] and record["update_rejected"]["version"] == "2.0.0"
    assert "pending_update" not in record
    for filename in ("review.json", "grants.json"):
        assert (skill_state_dir(drive, "demo") / filename).read_bytes() == saved[filename]
    assert record["release"] == json.loads(saved["install.json"])["release"]


def test_clean_review_keeps_new_release_and_drops_durable_state(release):  # noqa: F811
    drive, _folder, _row, item = release
    _pending(release)
    assert (skill_state_dir(drive, "demo") / "update_backup.json").is_file()
    _review(drive, "clean")
    assert find_skill(drive, "demo").content_hash == item["digest"]
    assert "pending_update" not in read_install_record(drive, "demo")
    assert not (skill_state_dir(drive, "demo") / "update_backup.json").exists()


def test_startup_restores_interrupted_update_and_leaves_running_review(release, monkeypatch):  # noqa: F811
    import os
    from ouroboros.utils import utc_now_iso

    drive, _folder, _row, item = release
    previous, _ = _pending(release)
    job = skill_state_dir(drive, "demo") / "review_job.json"
    job.write_text(json.dumps({"status": "running", "pid": os.getpid(), "last_heartbeat_at": utc_now_iso()}), encoding="utf-8")
    installer.settle_pending_updates_at_startup(drive)
    assert find_skill(drive, "demo").content_hash == item["digest"]
    job.write_text(json.dumps({"status": "interrupted"}), encoding="utf-8")
    installer.settle_pending_updates_at_startup(drive)
    assert find_skill(drive, "demo").content_hash == previous
    assert read_install_record(drive, "demo")["update_rejected"]["reason"] == "review_unfinished"


@pytest.mark.parametrize("kind", ["hub", "git", "builtin", "registry"])
@pytest.mark.parametrize("cut", ["before_swap", "between_moves", "after_swap"])
@pytest.mark.parametrize("same_release", [False, True], ids=["new-release", "same-release"])
def test_startup_restores_landing_before_new_install_record(request, tmp_path, monkeypatch, kind, cut, same_release):
    from ouroboros.marketplace import fetcher, install as storage

    if kind == "registry":
        drive, _storage, registry = request.getfixturevalue("registry_release")
        if not same_release:
            registry["latest"] = "2.0.0"
        rows = None
    else:
        drive, folder, row, item = request.getfixturevalue("release")
        row.update(kind=kind, trust="trusted")
        if kind == "builtin":
            folder.parent.rename(tmp_path / "skills")
            folder = tmp_path / "skills" / "demo"
            monkeypatch.setattr("ouroboros.config.REPO_DIR", tmp_path)
        installer.install_item(drive, item["id"])
        row["trust"] = "review"
        if not same_release:
            manifest = folder / "SKILL.md"
            manifest.write_text(manifest.read_text(encoding="utf-8").replace("1.0.0", "2.0.0"), encoding="utf-8")
            item.update(version="2.0.0", digest=tree_release_digest(folder))
        rows = [row]

    previous = read_install_record(drive, "demo")
    old = find_skill(drive, "demo")
    save_review_state(drive, "demo", SkillReviewState(status="clean", content_hash=old.content_hash))
    save_enabled(drive, "demo", True, actor="owner_ui")
    env_marker = old.skill_dir / ".ouroboros_env" / "ready.txt"
    env_marker.parent.mkdir()
    env_marker.write_text("previous dependencies", encoding="utf-8")
    state = skill_state_dir(drive, "demo")
    saved_review = (state / "review.json").read_bytes()
    land = fetcher.land_staged_tree

    class InterruptedLanding(BaseException):
        """A crash bypasses ordinary Exception rollback handlers."""

    def interrupt(staging, target, *, replacement_suffix):
        assert (state / "update_backup.json").is_file()
        if cut == "between_moves":
            target.rename(target.with_name(f"{target.name}.{replacement_suffix}"))
        elif cut == "after_swap":
            land(staging, target, replacement_suffix=replacement_suffix)
        raise InterruptedLanding()

    with monkeypatch.context() as patch:
        patch.setattr(fetcher, "land_staged_tree", interrupt)
        patch.setattr(storage, "land_staged_tree", interrupt)
        with pytest.raises(InterruptedLanding):
            installer.update_installed(drive, "demo", mode="replace", rows=rows)
    assert read_install_record(drive, "demo") == previous
    pending = json.loads((state / "update_backup.json").read_text(encoding="utf-8"))["pending_update"]
    assert (old.skill_dir / "SKILL.md").exists() == (cut != "between_moves")
    if cut == "after_swap":
        assert find_skill(drive, "demo").content_hash == pending["digest"]
        assert not env_marker.exists()

    installer.settle_pending_updates_at_startup(drive)
    assert find_skill(drive, "demo").content_hash == old.content_hash
    assert env_marker.read_text(encoding="utf-8") == "previous dependencies"
    assert (state / "review.json").read_bytes() == saved_review
    assert load_enabled(drive, "demo")
    restored = read_install_record(drive, "demo")
    assert restored["source"] == previous["source"] and restored["release"] == previous["release"]
    assert "pending_update" not in restored
    assert restored["update_rejected"]["reason"] == "review_unfinished"
    assert restored["update_rejected"]["digest"] == pending["digest"]
    assert not (state / "update_backup.json").exists()


def test_review_exception_restores_previous_without_waiting_for_restart(release):  # noqa: F811
    drive, _folder, _row, _item = release
    previous, _ = _pending(release)
    def fail(*a):
        raise RuntimeError("review interrupted")
    with pytest.raises(RuntimeError, match="review interrupted"):
        run_skill_review_lifecycle_blocking(SimpleNamespace(drive_root=drive, repo_dir=drive.parent, messages=[]),
                                           "demo", review_impl=fail, repo_path="")
    assert find_skill(drive, "demo").content_hash == previous
    assert read_install_record(drive, "demo")["update_rejected"]["reason"] == "review_unfinished"


@pytest.mark.parametrize("edited", [False, True])
def test_owner_skip_during_review_keeps_new_bytes(release, edited):  # noqa: F811
    from ouroboros.skill_lifecycle_actions import run_skill_action
    from ouroboros.skill_lifecycle_queue import lend_lifecycle_lane
    from ouroboros.skill_review import _persist_projection

    drive, _folder, _row, item = release
    previous, _ = _pending(release)
    waiting, finish = threading.Event(), threading.Event()
    errors, outcomes = [], []
    def slow_review(ctx, name):
        reviewed = find_skill(drive, name)
        with lend_lifecycle_lane():
            waiting.set()
            assert finish.wait(60)
        outcome = SkillReviewOutcome(skill_name=name, status="blockers", content_hash=item["digest"])
        _persist_projection(ctx, reviewed, drive, outcome)
        return outcome
    ctx = SimpleNamespace(drive_root=drive, repo_dir=drive.parent, messages=[])
    def run():
        try:
            outcomes.append(run_skill_review_lifecycle_blocking(ctx, "demo", review_impl=slow_review, repo_path=""))
        except Exception as exc:
            errors.append(exc)
    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert waiting.wait(60)
        from ouroboros.skill_review_runner import read_review_job

        live = read_review_job(drive, "demo")
        refused = run_skill_action(ctx, "demo", "attest", expected_content_hash=previous,
                                   _owner_actor="owner_ui", repo_path="")
        assert refused["status_code"] == 409
        assert read_review_job(drive, "demo")["job_id"] == live["job_id"]
        assert find_skill(drive, "demo").content_hash == item["digest"]
        assert read_install_record(drive, "demo")["pending_update"]["digest"] == item["digest"]
        if edited:
            (find_skill(drive, "demo").skill_dir / "owner.txt").write_text("owner edit", encoding="utf-8")
        accepted = find_skill(drive, "demo").content_hash
        result = run_skill_action(ctx, "demo", "attest", expected_content_hash=accepted,
                                  _owner_actor="owner_ui", repo_path="")
        assert result["ok"], result
        assert "pending_update" not in read_install_record(drive, "demo")
        accepted_review = (skill_state_dir(drive, "demo") / "review.json").read_bytes()
    finally:
        finish.set()
        thread.join(60)
    assert not thread.is_alive() and not errors
    assert outcomes[0]["status"] == "pending" and "not persisted" in outcomes[0]["error"]
    assert (skill_state_dir(drive, "demo") / "review.json").read_bytes() == accepted_review
    assert find_skill(drive, "demo").content_hash == accepted
    assert find_skill(drive, "demo").review.gate_for(accepted)["executable_review"]


def test_partial_restore_retains_evidence_and_never_replaces_payload_twice(release, monkeypatch):  # noqa: F811
    from ouroboros.marketplace import install as storage

    drive, _folder, _row, _item = release
    previous, _ = _pending(release)
    real_restore = storage.restore_lifecycle_state
    with monkeypatch.context() as patch:
        patch.setattr(storage, "restore_lifecycle_state", lambda *a: ["injected state write failure"])
        installer.settle_pending_updates_at_startup(drive)
    payload = find_skill(drive, "demo").skill_dir
    assert find_skill(drive, "demo").content_hash == previous
    (payload / "owner.txt").write_text("edit after partial restore", encoding="utf-8")
    assert (skill_state_dir(drive, "demo") / "update_backup.json").exists()
    assert storage.restore_lifecycle_state is real_restore
    installer.settle_pending_updates_at_startup(drive)
    assert (payload / "owner.txt").read_text(encoding="utf-8") == "edit after partial restore"
    assert read_install_record(drive, "demo")["update_rejected"]["reason"] == "review_unfinished"


def test_uninstall_pending_update_cannot_resurrect_on_startup(release):  # noqa: F811

    drive, _folder, _row, _item = release
    _pending(release)
    assert installer.uninstall_installed(drive, "demo")["ok"]
    installer.settle_pending_updates_at_startup(drive)
    assert find_skill(drive, "demo") is None
    assert not (skill_state_dir(drive, "demo") / "update_backup.json").exists()


@pytest.mark.parametrize("same_bytes", [False, True])
def test_replacing_pending_update_with_other_source_survives_old_settlement(release, same_bytes):  # noqa: F811
    drive, folder, row, item = release
    _pending(release)
    pending_digest = item["digest"]
    row.update(id="other", name="Other", url="https://example.invalid/other")
    item["id"] = "other/demo"
    if not same_bytes:
        (folder / "other.txt").write_text("replacement from another source", encoding="utf-8")
        item["digest"] = tree_release_digest(folder)
    replacement = installer.run_in_lane(drive, "install", "demo", lambda: installer.install_item(
        drive, item["id"], replace=True))
    assert replacement["ok"] and replacement["replaced"]
    # The replacing transaction owns supersession, even when the bytes coincide.
    assert not (skill_state_dir(drive, "demo") / "update_backup.json").exists()
    assert installer.settle_pending_update(drive, "demo", expected_digest=pending_digest)["status"] == "none"
    installer.settle_pending_updates_at_startup(drive)
    assert find_skill(drive, "demo").content_hash == item["digest"]
    record = read_install_record(drive, "demo")
    assert record["source"]["id"] == "other"
    assert "update_rejected" not in record


@pytest.mark.parametrize("replacement", ["different_release", "same_release", "uninstalled"])
def test_stale_snapshot_is_discarded_without_restoring_newer_state(release, replacement):  # noqa: F811
    from ouroboros.skill_install_record import clear_install_record, write_install_record

    drive, _folder, _row, item = release
    _pending(release)
    payload = find_skill(drive, "demo").skill_dir
    record = read_install_record(drive, "demo")
    record.pop("pending_update")
    record["source"] = {"id": "other", "kind": "hub", "name": "Other"}
    if replacement == "different_release":
        (payload / "other.txt").write_text("newer install", encoding="utf-8")
        record["release"]["digest"] = tree_release_digest(payload)
    write_install_record(drive, "demo", record)
    if replacement == "uninstalled":
        import shutil
        shutil.rmtree(payload)
        clear_install_record(drive, "demo")
    expected = read_install_record(drive, "demo")
    assert installer.settle_pending_update(drive, "demo", expected_digest=item["digest"]) == {"status": "superseded"}
    installer.settle_pending_updates_at_startup(drive)
    assert read_install_record(drive, "demo") == expected
    if replacement == "uninstalled":
        assert find_skill(drive, "demo") is None
    else:
        assert find_skill(drive, "demo").content_hash == record["release"]["digest"]
    assert not (skill_state_dir(drive, "demo") / "update_backup.json").exists()


def test_old_completion_leaves_newer_pending_snapshot_intact(release):  # noqa: F811
    drive, _folder, _row, item = release
    old_digest, _ = _pending(release)
    backup = skill_state_dir(drive, "demo") / "update_backup.json"
    saved = backup.read_bytes()
    assert installer.settle_pending_update(drive, "demo", expected_digest=old_digest) == {"status": "superseded"}
    assert backup.read_bytes() == saved
    assert read_install_record(drive, "demo")["pending_update"]["digest"] == item["digest"]


def test_registry_adapter_does_not_import_source_orchestration():
    import ast
    from ouroboros.marketplace import install as storage

    tree = ast.parse(pathlib.Path(storage.__file__).read_text(encoding="utf-8"))
    assert not [node for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
                and node.module == "ouroboros.skill_source_install"]


@pytest.mark.parametrize("field", ["target_dir", "backup_dir"])
def test_update_restore_ignores_mismatched_paths_and_keeps_evidence(release, tmp_path, caplog, field):  # noqa: F811
    from ouroboros.skill_install_record import discard_update_snapshot, restore_update_snapshot

    drive, _folder, _row, item = release
    _pending(release)
    backup_file = skill_state_dir(drive, "demo") / "update_backup.json"
    data = json.loads(backup_file.read_text(encoding="utf-8"))
    kept_payload = pathlib.Path(data["backup_dir"])
    unrelated = tmp_path / "elsewhere" / pathlib.Path(data[field]).name
    unrelated.mkdir(parents=True)
    marker = unrelated / "keep.txt"
    marker.write_text("unrelated files", encoding="utf-8")
    data[field] = str(unrelated)
    backup_file.write_text(json.dumps(data), encoding="utf-8")
    evidence = backup_file.read_bytes()
    assert not restore_update_snapshot(drive, "demo", "review_unfinished")
    discard_update_snapshot(drive, "demo")
    assert marker.read_text(encoding="utf-8") == "unrelated files"
    assert kept_payload.is_dir() and backup_file.read_bytes() == evidence
    assert find_skill(drive, "demo").content_hash == item["digest"]
    assert "paths do not match" in caplog.text


@pytest.mark.parametrize("failure", ["source_land", "builtin_copy", "builtin_digest"])
def test_update_landing_failure_restores_with_landing_reason(release, tmp_path, monkeypatch, failure):  # noqa: F811
    drive, folder, row, item = release
    if failure.startswith("builtin"):
        folder.parent.rename(tmp_path / "skills")
        folder = tmp_path / "skills" / "demo"
        row["kind"] = "builtin"
        monkeypatch.setattr("ouroboros.config.REPO_DIR", tmp_path)
    previous, _ = _pending((drive, folder, row, item))
    installer.settle_pending_update(drive, "demo", force=True)
    def fail(*args, **kwargs):
        raise OSError("injected landing failure")
    if failure.startswith("builtin"):
        monkeypatch.setattr("ouroboros.skill_builtin.install_builtin_skill", lambda *a, **kw: {
            "ok": False, "code": "copy_failed" if failure == "builtin_copy" else "digest_mismatch",
            "error": "injected landing failure"})
    elif failure == "source_record":
        monkeypatch.setattr(installer, "write_install_record", fail)
    else:
        monkeypatch.setattr("ouroboros.marketplace.fetcher.land_staged_tree", fail)
    with pytest.raises((OSError, installer.SkillInstallError), match="injected landing failure"):
        installer.update_installed(drive, "demo", mode="replace", rows=[row])
    assert find_skill(drive, "demo").content_hash == previous
    assert read_install_record(drive, "demo")["update_rejected"]["reason"] == "landing_failed"
    assert not (skill_state_dir(drive, "demo") / "update_backup.json").exists()


@pytest.mark.parametrize("failure", ["land", "record", "dependencies"])
def test_registry_landing_failure_restores_with_landing_reason(registry_release, monkeypatch, failure):  # noqa: F811
    drive, storage, registry = registry_release
    previous = read_install_record(drive, "demo")
    registry["latest"] = "2.0.0"
    def fail(*args, **kwargs):
        raise OSError("injected registry failure")
    if failure == "dependencies":
        adapt = storage.adapt_openclaw_skill
        def with_deps(*args, **kwargs):
            result = adapt(*args, **kwargs)
            result.provenance["install_specs"]["auto"] = [{"kind": "pip", "package": "demo"}]
            return result
        monkeypatch.setattr(storage, "adapt_openclaw_skill", with_deps)
        monkeypatch.setattr("ouroboros.marketplace.isolated_deps.install_isolated_dependencies", fail)
    elif failure == "record":
        from ouroboros.skill_install_record import write_install_record
        def write(drive, name, record):
            if record["release"]["version"] == "2.0.0":
                fail()
            return write_install_record(drive, name, record)
        monkeypatch.setattr("ouroboros.skill_install_record.write_install_record", write)
    else:
        monkeypatch.setattr(storage, "_land_staged_into_data_plane", fail)
    result = storage.update_skill(drive, drive.parent, sanitized_name="demo")
    assert not result.ok and "injected registry failure" in result.error
    assert find_skill(drive, "demo").content_hash == previous["release"]["digest"]
    assert read_install_record(drive, "demo")["update_rejected"]["reason"] == "landing_failed"


def test_dependency_failure_after_review_restores_with_landing_reason(release, monkeypatch):  # noqa: F811
    drive, _folder, _row, _item = release
    previous, _ = _pending(release)
    monkeypatch.setattr("ouroboros.skill_dependencies.ensure_skill_dependencies",
                        lambda *a, **kw: ("failed", "injected dependency failure"))
    result = _review(drive, "clean")
    assert result["deps_status"] == "failed"
    assert find_skill(drive, "demo").content_hash == previous
    assert read_install_record(drive, "demo")["update_rejected"]["reason"] == "landing_failed"


def test_startup_returns_before_slow_update_settlement_finishes(tmp_path, monkeypatch):
    from ouroboros.skill_starter import at_startup

    entered, release_settle, finished, returned = (threading.Event() for _ in range(4))
    errors = []
    def slow_settle(drive):
        entered.set()
        try:
            assert release_settle.wait(60)
        finally:
            finished.set()
    monkeypatch.setattr(installer, "settle_pending_updates_at_startup", slow_settle)
    def startup():
        try:
            assert at_startup(tmp_path, {}, provider_ready=False) == ""
            returned.set()
        except Exception as exc:
            errors.append(exc)
    caller = threading.Thread(target=startup)
    caller.start()
    try:
        assert entered.wait(30)
        assert returned.wait(5), "startup waited for the restore instead of scheduling it"
        assert not finished.is_set()
    finally:
        release_settle.set()
        caller.join(60)
        assert finished.wait(30)
    assert not caller.is_alive() and not errors


@pytest.mark.parametrize("trust,auto_review", [("review", False), ("trusted", False), ("review", True)])
def test_registry_update_uses_new_trust_and_retains_review_rollback(tmp_path, monkeypatch, trust, auto_review):
    from ouroboros.marketplace.clawhub import ClawHubSkillSummary
    from tests.test_marketplace_api import _patch_clawhub_install_pipeline

    drive = tmp_path / "data"
    row = {"id": "registry", "name": "Registry", "kind": "registry", "url": "http://127.0.0.1:38481/api/v1",
           "trust": "trusted" if trust == "review" else "review", "confirmed": True}
    monkeypatch.setenv("OUROBOROS_SKILL_SOURCES", json.dumps([row]))
    monkeypatch.setenv("OUROBOROS_REVIEW_ENFORCEMENT", "blocking")
    monkeypatch.setattr("ouroboros.config.SETTINGS_PATH", drive / "settings.json")
    monkeypatch.delenv("OUROBOROS_SKILLS_REPO_PATH", raising=False)
    storage = _patch_clawhub_install_pipeline(monkeypatch, tmp_path, auto_specs=[])
    first = storage.install_skill(drive, tmp_path, slug="demo", auto_review=False, registry_url=row["url"])
    assert first.ok
    old = find_skill(drive, "demo")
    save_review_state(drive, "demo", SkillReviewState(status="clean", content_hash=old.content_hash))
    previous = read_install_record(drive, "demo")
    monkeypatch.setattr(storage, "_registry_info", lambda slug, *, registry_url=None: ClawHubSkillSummary(
        slug=slug, latest_version="2.0.0"))
    original_stage = storage._stage_archive
    def stage(*args, **kwargs):
        staged = original_stage(*args, **kwargs)
        manifest = staged.staging_dir / "SKILL.md"
        manifest.write_text(manifest.read_text(encoding="utf-8").replace("1.0.0", "2.0.0"), encoding="utf-8")
        return staged
    monkeypatch.setattr(storage, "_stage_archive", stage)
    row["trust"] = trust
    monkeypatch.setenv("OUROBOROS_SKILL_SOURCES", json.dumps([row]))
    if auto_review:
        def blockers(drive, repo, name):
            skill = find_skill(drive, name)
            save_review_state(drive, name, SkillReviewState(status="blockers", content_hash=skill.content_hash))
            return "blockers", [], ""
        monkeypatch.setattr(storage, "_run_skill_review", blockers)
        result = installer.run_in_lane(drive, "update", "demo", lambda: storage.update_skill(
            drive, tmp_path, sanitized_name="demo"))
        assert result.ok and result.review_status == "blockers"
        assert find_skill(drive, "demo").content_hash == old.content_hash
        assert read_install_record(drive, "demo")["update_rejected"]["reason"] == "review_blockers"
        return
    result = installer.update_installed(drive, "demo", mode="replace", local_digest=old.content_hash)
    record = read_install_record(drive, "demo")
    assert result["basis"] == record["basis"] == trust
    if trust == "trusted":
        assert result["acceptance"]["accepted"] and not result.get("needs_review")
        assert "pending_update" not in record
    else:
        assert result["needs_review"] and "acceptance" not in result
        assert record["pending_update"]["from_digest"] == old.content_hash
        _review(drive, "blockers")
        assert find_skill(drive, "demo").content_hash == old.content_hash
        restored = read_install_record(drive, "demo")
        assert restored["release"] == previous["release"]
        assert restored["update_rejected"]["reason"] == "review_blockers"


def test_a_direct_registry_install_records_its_actual_origin_not_an_unrelated_row(tmp_path, monkeypatch):
    from ouroboros.marketplace.provenance import read_provenance
    from ouroboros.skill_sources import effective_registry_url
    from tests.test_marketplace_api import _patch_clawhub_install_pipeline

    drive = tmp_path / "data"
    other = {"id": "other", "name": "Other", "kind": "registry", "url": "http://127.0.0.1:38482/api/v1",
             "trust": "trusted", "confirmed": True}
    monkeypatch.setenv("OUROBOROS_SKILL_SOURCES", json.dumps([other]))
    monkeypatch.setattr("ouroboros.config.SETTINGS_PATH", drive / "settings.json")
    monkeypatch.delenv("OUROBOROS_SKILLS_REPO_PATH", raising=False)
    storage = _patch_clawhub_install_pipeline(monkeypatch, tmp_path, auto_specs=[])
    assert storage.install_skill(drive, tmp_path, slug="demo", auto_review=False).ok
    record = read_install_record(drive, "demo")
    origin = effective_registry_url(None)
    assert record["basis"] == "review" and record["source"].get("id") != "other"
    assert record["source"]["url"] == origin and read_provenance(drive, "demo")["registry_url"] == origin


# --- Rollback copies keep links as links; a failed landing returns the payload, then its runtime ---

_EXTENSION = ("---\nname: demo\ndescription: demo does things\nversion: 1.0.0\ntype: extension\n"
              "entry: plugin.py\npermissions: [\"tool\"]\n---\nAbout it.\n")
_PLUGIN = "def register(api):\n    api.register_tool('ping', lambda ctx: 'pong', description='ping', schema={})\n"
# Unverified on native Windows: creating links needs the symlink privilege there, and junctions differ.
_POSIX_LINKS = pytest.mark.skipif(os.name == "nt", reason="native Windows link copying is unverified")


@pytest.fixture
def extension_runtime(monkeypatch):
    from tests._shared import clean_extension_runtime_state

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    clean_extension_runtime_state()
    yield
    clean_extension_runtime_state()


def _installed(request, tmp_path, monkeypatch, kind, basis="trusted"):
    """``demo`` installed from ``kind`` and the owner's Update that replaces it on ``basis``."""
    if kind == "registry":
        drive, _storage, registry = request.getfixturevalue("registry_release")
        monkeypatch.setenv("OUROBOROS_SKILL_SOURCES", json.dumps([{
            "id": "clawhub", "name": "ClawHub", "kind": "registry", "trust": basis, "confirmed": True}]))
        registry["latest"] = "2.0.0"
        return drive, lambda: installer.update_installed(drive, "demo", mode="replace")
    drive, folder, row, item = request.getfixturevalue("release")
    row.update(kind=kind, trust="trusted")
    if kind == "builtin":
        folder.parent.rename(tmp_path / "skills")
        folder = tmp_path / "skills" / "demo"
        monkeypatch.setattr("ouroboros.config.REPO_DIR", tmp_path)
    installer.install_item(drive, item["id"])
    row["trust"] = basis
    manifest = folder / "SKILL.md"
    manifest.write_text(manifest.read_text(encoding="utf-8").replace("1.0.0", "2.0.0"), encoding="utf-8")
    item.update(version="2.0.0", digest=tree_release_digest(folder))
    return drive, lambda: installer.update_installed(drive, "demo", mode="replace", rows=[row])


def _old_environment(skill_dir, outside, *, moved, outside_link=False):
    """A generated environment whose absolute interpreter link names the app's former (dangling) or
    current location, with relative aliases and package bytes, plus links the user made."""
    outside.mkdir(parents=True, exist_ok=True)
    venv = skill_dir / ".ouroboros_env" / "python"
    (venv / "bin").mkdir(parents=True)
    (venv / "lib").mkdir()
    (venv / "pyvenv.cfg").write_text("home = /Applications/Former.app/python/bin\nversion = 3.10.20\n", encoding="utf-8")
    (venv / "lib" / "dep.py").write_text("VALUE = 'package bytes'\n", encoding="utf-8")
    interpreter = outside / ("former-app" if moved else "current-app") / "python3"
    if not moved:
        interpreter.parent.mkdir(parents=True)
        interpreter.write_bytes(b"interpreter bytes")
    (venv / "bin" / "python3").symlink_to(interpreter)
    (venv / "bin" / "python").symlink_to("python3")
    (venv / "bin" / "python3.10").symlink_to("python3")
    (skill_dir / "README.md").symlink_to("SKILL.md")
    if outside_link:  # an extension may not link outside its own tree (extension_import_staging)
        (outside / "notes.txt").write_text("the user's file", encoding="utf-8")
        (skill_dir / "notes").symlink_to(outside / "notes.txt")


def _tree(root):
    """Every entry below ``root`` as it stands: a link by its text, a file by its bytes."""
    facts = {}
    for directory, dirs, files in os.walk(root):
        for name in dirs + files:
            path = pathlib.Path(directory, name)
            mode = path.lstat().st_mode
            facts[path.relative_to(root).as_posix()] = (
                ("link", os.readlink(path)) if stat.S_ISLNK(mode)
                else ("file", path.read_bytes()) if stat.S_ISREG(mode) else (stat.S_IFMT(mode),))
    return facts


def _extension(drive, skill_dir, *, enabled):
    """The installed payload as a reviewed extension the owner turned on (loaded) or off."""
    from ouroboros.config import load_settings
    from ouroboros.extension_loader import is_extension_live, reconcile_extension

    (skill_dir / "SKILL.md").write_text(_EXTENSION, encoding="utf-8")
    (skill_dir / "plugin.py").write_text(_PLUGIN, encoding="utf-8")
    save_review_state(drive, "demo", SkillReviewState(status="clean", content_hash=find_skill(drive, "demo").content_hash))
    save_enabled(drive, "demo", enabled, actor="owner_ui")
    reconcile_extension("demo", drive, load_settings)
    assert is_extension_live("demo", drive) is enabled


@_POSIX_LINKS
@pytest.mark.parametrize(("moved", "kind"), [
    pytest.param(True, "hub", id='moved-app-hub'),
    pytest.param(True, "registry", id='moved-app-registry'),
    pytest.param(False, "builtin", id='current-app-builtin'),
])
def test_update_keeps_the_previous_payload_with_its_links(request, tmp_path, monkeypatch, kind, moved):
    drive, update = _installed(request, tmp_path, monkeypatch, kind)
    payload = find_skill(drive, "demo").skill_dir
    _old_environment(payload, tmp_path / "outside", moved=moved, outside_link=True)
    before = _tree(payload)
    assert update()["ok"]
    previous = payload.parent / ".rollback" / "demo.previous"
    # Each link keeps its text: no target bytes copied, no dangling link refused or repaired.
    assert _tree(previous) == before
    assert sorted(path.name for path in previous.parent.iterdir()) == ["demo.previous"]


@_POSIX_LINKS
@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="a named pipe is what makes the copy fail here (POSIX)")
@pytest.mark.parametrize(("state", "kind"), [
    ("live", "builtin"),
    ("owner_off_meanwhile", "hub"),
    ("off", "registry"),
])
def test_failed_snapshot_changes_nothing_and_reloads_a_live_extension(request, tmp_path, monkeypatch, extension_runtime,
                                                                      kind, state):
    from ouroboros.extension_loader import is_extension_live
    from ouroboros.marketplace import install as storage

    drive, update = _installed(request, tmp_path, monkeypatch, kind)
    payload = find_skill(drive, "demo").skill_dir
    _old_environment(payload, tmp_path / "outside", moved=True)
    _extension(drive, payload, enabled=state != "off")
    os.mkfifo(payload / ".ouroboros_env" / "companion.fifo")  # copytree refuses special files
    if state == "owner_off_meanwhile":
        snapshot_state = storage.snapshot_lifecycle_state
        def owner_turns_off(*args):
            save_enabled(drive, "demo", False, actor="owner_ui")  # after the unload, before the reconcile
            return snapshot_state(*args)
        monkeypatch.setattr(storage, "snapshot_lifecycle_state", owner_turns_off)
    before, record = _tree(payload), read_install_record(drive, "demo")
    with pytest.raises((OSError, installer.SkillInstallError), match="named pipe"):
        update()
    assert _tree(payload) == before
    assert not list((payload.parent / ".rollback").iterdir())  # no incomplete copy is kept
    assert not list((payload.parent / ".staging").glob("*"))
    assert read_install_record(drive, "demo") == record
    assert not (skill_state_dir(drive, "demo") / "update_backup.json").exists()
    assert load_enabled(drive, "demo") is (state == "live")
    assert is_extension_live("demo", drive) is (state == "live")


@_POSIX_LINKS
@pytest.mark.parametrize(("basis", "kind"), [("trusted", "builtin"), ("review", "hub"), ("review", "registry")])
def test_failed_landing_restores_links_and_the_live_extension(request, tmp_path, monkeypatch, extension_runtime,
                                                              kind, basis):
    from ouroboros.extension_loader import is_extension_live
    from ouroboros.skill_install_record import write_install_record

    drive, update = _installed(request, tmp_path, monkeypatch, kind, basis)
    payload = find_skill(drive, "demo").skill_dir
    _old_environment(payload, tmp_path / "outside", moved=False)  # a dereferencing copy restores files
    _extension(drive, payload, enabled=True)
    before, review = _tree(payload), (skill_state_dir(drive, "demo") / "review.json").read_bytes()
    def write(drive_root, name, record):
        if record["release"]["version"] == "2.0.0":
            raise OSError("injected landing failure")
        return write_install_record(drive_root, name, record)
    monkeypatch.setattr(installer, "write_install_record", write)
    monkeypatch.setattr("ouroboros.skill_install_record.write_install_record", write)
    with pytest.raises((OSError, installer.SkillInstallError), match="injected landing failure"):
        update()
    assert _tree(payload) == before
    assert (skill_state_dir(drive, "demo") / "review.json").read_bytes() == review
    assert load_enabled(drive, "demo") and is_extension_live("demo", drive)
    assert (read_install_record(drive, "demo").get("update_rejected") or {}).get("reason") == (
        "landing_failed" if basis == "review" else None)
    assert not (skill_state_dir(drive, "demo") / "update_backup.json").exists()


# --- A landing that succeeds returns the runtime as well: the built-in and registry landings ---

@pytest.mark.parametrize("kind", ["builtin", "registry"])
def test_an_accepted_update_reloads_an_extension_the_owner_turned_on(request, tmp_path, monkeypatch, extension_runtime,
                                                                      kind):
    """The install never asked to turn on (a registry install's default); the owner's own Enable did."""
    from ouroboros.skill_lifecycle_actions import run_skill_action
    from ouroboros.tools.registry import ToolContext

    def extension(folder, version):  # PluginAPI 2.0: a trusted acceptance admits no other extension
        (folder / "SKILL.md").write_text(_EXTENSION.replace("1.0.0", version).replace(
            "entry: plugin.py\n", 'entry: plugin.py\nplugin_api: "2.0"\n'), encoding="utf-8")
        (folder / "plugin.py").write_text(version_plugin(version), encoding="utf-8")
        return folder

    if kind == "registry":
        drive, storage, registry = request.getfixturevalue("registry_release")
        monkeypatch.setenv("OUROBOROS_SKILL_SOURCES", json.dumps([{
            "id": "clawhub", "name": "ClawHub", "kind": "registry", "trust": "trusted", "confirmed": True}]))
        stage = storage._stage_archive

        def stage_extension(*args, **kwargs):
            staged = stage(*args, **kwargs)
            extension(staged.staging_dir, kwargs["version"])
            return staged

        monkeypatch.setattr(storage, "_stage_archive", stage_extension)

        def update(version):
            registry["latest"] = version
            return installer.update_installed(drive, "demo", mode="replace")

        update("1.5.0")  # the first extension release replaces the fixture's instruction install
    else:
        drive, folder, row, item = request.getfixturevalue("release")
        row.update(kind="builtin", trust="trusted")
        folder.parent.rename(tmp_path / "skills")  # the app checkout's skills/ is the built-in source
        folder = tmp_path / "skills" / "demo"
        monkeypatch.setattr("ouroboros.config.REPO_DIR", tmp_path)

        def update(version):
            item.update(version=version, digest=tree_release_digest(extension(folder, version)))
            return installer.update_installed(drive, "demo", mode="replace", rows=[row])

        item.update(version="1.5.0", digest=tree_release_digest(extension(folder, "1.5.0")))
        installer.install_item(drive, item["id"], turn_on_when_ready=False)
    assert read_install_record(drive, "demo")["turn_on_when_ready"] is False
    assert run_skill_action(ToolContext(repo_dir=drive, drive_root=drive), "demo", "enable",
                            _owner_actor="owner_ui")["enabled"]
    assert extension_tool_answer(drive, "demo") == "1.5.0"
    acceptance = update("2.0.0")["acceptance"]
    assert extension_tool_answer(drive, "demo") == "2.0.0", acceptance
    assert acceptance["turn_on"] == "not_requested" and acceptance["extension_action"] == "extension_loaded"
    assert load_enabled(drive, "demo") and read_install_record(drive, "demo")["turn_on_when_ready"] is False


@pytest.mark.parametrize("replaced_again", [False, True])
def test_install_review_waits_for_previous_revision(release, monkeypatch, replaced_again):  # noqa: F811
    from ouroboros import skill_review_runner as runner
    from ouroboros.utils import utc_now_iso

    drive, _, _, item = release
    old_digest, _ = _pending(release)
    digest = item["digest"]
    path = runner.review_job_state_path(drive, "demo")
    first = {"job_id": "review-A", "pid": os.getppid(), "status": "running",
             "content_hash": old_digest, "last_heartbeat_at": utc_now_iso()}
    runner._write_review_job(path, first)
    waiting, release_reply = threading.Event(), threading.Event()
    reviewed = []

    def panel(ctx, name):
        skill = find_skill(drive, name)
        reviewed.append(skill.content_hash)
        save_review_state(drive, name, SkillReviewState(status="clean", content_hash=skill.content_hash))
        return SkillReviewOutcome(skill_name=name, status="clean", content_hash=skill.content_hash)

    def observe(*args, **kwargs):
        result = run_skill_review_lifecycle_blocking(*args, review_impl=panel, **kwargs)
        if result.get("busy_content_hash"):
            waiting.set()
            assert release_reply.wait(10)
        return result

    monkeypatch.setattr(runner, "run_skill_review_lifecycle_blocking", observe)
    installer.start_review(drive, "demo", ctx=SimpleNamespace(drive_root=drive, repo_dir=drive.parent, task_id="B"))
    try:
        assert waiting.wait(10)
        starter = next(t for t in threading.enumerate() if t.name == "skill-install-review-demo")
        if replaced_again:
            (find_skill(drive, "demo").skill_dir / "edit.txt").write_text("C", encoding="utf-8")
        runner._write_review_job(path, {**first, "status": "completed"})
    finally:
        release_reply.set()
    starter.join(10)
    assert not starter.is_alive()
    assert reviewed == ([] if replaced_again else [digest])
    if replaced_again:
        assert not (skill_state_dir(drive, "demo") / "update_backup.json").exists()
        assert "pending_update" not in read_install_record(drive, "demo")
        installer.settle_pending_updates_at_startup(drive)
        assert (find_skill(drive, "demo").skill_dir / "edit.txt").read_text() == "C"
    else:
        assert "pending_update" not in read_install_record(drive, "demo")


@pytest.mark.parametrize("verdict", ["clean", "blockers"])
def test_a_continuation_of_the_previous_revision_leaves_the_update_to_its_own_review(release, monkeypatch,  # noqa: F811
                                                                                    verdict):
    """A's record finishes while B is installed and B's own review waits for the lane: B, its pending update
    and the rollback backup stay until B's review decides."""
    from ouroboros import skill_review_runner as runner

    drive, _, _, item = release
    old_digest, _ = _pending(release)
    digest, backup = item["digest"], skill_state_dir(drive, "demo") / "update_backup.json"
    continuing, finish_continuation, waiting = threading.Event(), threading.Event(), threading.Event()
    seen_by_own_review, finished = [], {}

    def continuation(ctx, name):  # the stopped seat of A's record answers; no reviewer is dispatched here
        continuing.set()
        assert finish_continuation.wait(10)
        return SkillReviewOutcome(skill_name=name, status="clean", content_hash=old_digest, record_id="record-A")

    def own_review(ctx, name):
        skill = find_skill(drive, name)
        seen_by_own_review.append((skill.content_hash, read_install_record(drive, name)["pending_update"]["digest"],
                                   backup.is_file()))
        save_review_state(drive, name, SkillReviewState(status=verdict, content_hash=skill.content_hash))
        return SkillReviewOutcome(skill_name=name, status=verdict, content_hash=skill.content_hash)

    def observe(*args, **kwargs):  # B's install-triggered review, started by the real starter
        result = run_skill_review_lifecycle_blocking(*args, review_impl=own_review, **kwargs)
        if result.get("busy_content_hash"):
            waiting.set()
        return result

    def continue_record_a():
        finished["result"] = run_skill_review_lifecycle_blocking(
            SimpleNamespace(drive_root=drive, repo_dir=drive.parent, messages=[]), "demo", review_impl=continuation,
            repo_path="", requested_reference={"content_hash": old_digest, "record_id": "record-A"})

    worker = threading.Thread(target=continue_record_a, name="continue-record-a")
    worker.start()
    starter = None
    try:
        assert continuing.wait(10)
        monkeypatch.setattr(runner, "run_skill_review_lifecycle_blocking", observe)
        installer.start_review(drive, "demo", ctx=SimpleNamespace(drive_root=drive, repo_dir=drive.parent, task_id="B"))
        assert waiting.wait(10)  # B's review waits for the lane the continuation holds
        starter = next(t for t in threading.enumerate() if t.name == "skill-install-review-demo")
    finally:
        finish_continuation.set()
    worker.join(10)
    starter.join(15)
    assert not worker.is_alive() and not starter.is_alive()
    assert finished["result"]["content_hash"] == old_digest
    assert seen_by_own_review == [(digest, digest, True)], read_install_record(drive, "demo").get("update_rejected")
    record = read_install_record(drive, "demo")
    assert "pending_update" not in record and not backup.exists()
    if verdict == "clean":
        assert find_skill(drive, "demo").content_hash == digest and not record.get("update_rejected")
    else:
        assert find_skill(drive, "demo").content_hash == old_digest
        assert record["update_rejected"]["reason"] == "review_blockers" and record["update_rejected"]["digest"] == digest


def test_startup_spares_repair_even_if_queued_review_never_resumes(release):  # noqa: F811
    drive, _, _, _ = release
    _pending(release)
    skill = find_skill(drive, "demo")
    edit = skill.skill_dir / "edit.txt"
    edit.write_text("local repair", encoding="utf-8")
    installer.settle_pending_updates_at_startup(drive)
    assert edit.read_text() == "local repair"
    assert "pending_update" not in read_install_record(drive, "demo")
    assert not (skill_state_dir(drive, "demo") / "update_backup.json").exists()


def test_superseded_review_only_discards_its_own_replaced_files(release):  # noqa: F811
    drive, _, _, _ = release
    _pending(release)
    pending = read_install_record(drive, "demo")["pending_update"]
    backup = skill_state_dir(drive, "demo") / "update_backup.json"
    original = backup.read_bytes()
    installer.settle_pending_update(drive, "demo", expected_digest=pending["digest"], replaced_update=pending)
    assert backup.read_bytes() == original and read_install_record(drive, "demo")["pending_update"] == pending
    (find_skill(drive, "demo").skill_dir / "edit.txt").write_text("local repair", encoding="utf-8")
    installer.settle_pending_update(drive, "demo", expected_digest=pending["digest"],
                                    replaced_update={**pending, "requested_at": "another request"})
    assert backup.read_bytes() == original and read_install_record(drive, "demo")["pending_update"] == pending


def test_install_starter_holds_worker_through_fallback_settlement(release, monkeypatch):  # noqa: F811
    from ouroboros import skill_review_runner as runner
    from supervisor.worker_process import local_work_settled

    drive, _, _, _ = release
    _pending(release)
    reviewing, finish_review = threading.Event(), threading.Event()
    settling, finish_settling = threading.Event(), threading.Event()

    def refused(*args, **kwargs):
        reviewing.set()
        assert finish_review.wait(10)
        return {}

    def fallback(*args, **kwargs):
        settling.set()
        assert finish_settling.wait(10)

    monkeypatch.setattr(runner, "run_skill_review_lifecycle_blocking", refused)
    monkeypatch.setattr(installer, "settle_pending_update", fallback)
    installer.start_review(drive, "demo")
    try:
        assert reviewing.wait(10)
        starter = next(t for t in threading.enumerate() if t.name == "skill-install-review-demo")
        during_review = local_work_settled()
        finish_review.set()
        assert settling.wait(10)
        during_settlement = local_work_settled()
    finally:
        finish_review.set()
        finish_settling.set()
    starter.join(10)
    assert not during_review and not during_settlement
    assert not starter.is_alive() and local_work_settled()
