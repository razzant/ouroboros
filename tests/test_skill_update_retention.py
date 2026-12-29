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

# The installer's own thread writes on after its review, for more than ten seconds on a busy disk (#6268): its end is
# awaited at that thread, and the guard only ends a hang. A review the test holds must not give up first: the installer
# reads an expired hold as a failed review and rolls the update back.
HANG_GUARD_SEC, HOLD_SEC = 240, 600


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
            assert finish.wait(HOLD_SEC)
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
    """The registry adapter and the uninstall state sit below the source installer: neither imports it, even lazily
    (``reconcile_after_aborted_change`` lives in the uninstall state for that reason)."""
    from ouroboros.test_selection import direct_imports

    repo = pathlib.Path(__file__).resolve().parents[1]
    upward = {}
    for lower in ("ouroboros/marketplace/install.py", "ouroboros/skill_uninstall_state.py"):
        imports = direct_imports((repo / lower).read_text(encoding="utf-8"), lower)
        found = sorted(name for name in imports if name == "ouroboros.skill_source_install"
                       or name.startswith("ouroboros.skill_source_install."))
        if found:
            upward[lower] = found
    assert not upward, f"lower modules import the source installer: {upward}"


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
        assert returned.wait(30), "startup waited for the restore instead of scheduling it"
        assert not finished.is_set()
    finally:
        release_settle.set()
        caller.join(60)
        assert finished.wait(30)
    assert not caller.is_alive() and not errors


@pytest.mark.parametrize("trust,auto_review", [("review", False), ("trusted", False), ("review", True)])
def test_registry_update_uses_new_trust_and_retains_review_rollback(tmp_path, monkeypatch, trust, auto_review):
    from ouroboros.marketplace.clawhub import ClawHubSkillSummary
    from tests._clawhub_install import _patch_clawhub_install_pipeline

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
    from tests._clawhub_install import _patch_clawhub_install_pipeline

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


@pytest.mark.parametrize("enabled", [True, False], ids=("on", "off_meanwhile"))
def test_a_removal_refused_at_the_last_look_loads_the_extension_again(release, monkeypatch,  # noqa: F811
                                                                    extension_runtime, enabled):
    """A connection made during unload stops removal. Reconcile after releasing its lock, respecting a new Off."""
    from ouroboros import extension_loader, skill_uninstall_state as removal

    drive, _folder, row, item = release
    row["trust"] = "trusted"
    installer.install_item(drive, item["id"])
    payload = find_skill(drive, "demo").skill_dir
    _extension(drive, payload, enabled=True)
    assert extension_tool_answer(drive, "demo", "ping") == "pong"
    before, record = _tree(payload), read_install_record(drive, "demo")
    state = skill_state_dir(drive, "demo")
    monkeypatch.setenv("CLAUDEXOR_OPERATOR_HOME", str(drive.parent))
    monkeypatch.setattr(removal, "SKILL_OUTSIDE_SETTINGS", {"demo": {"test": ("connection.json",)}})
    monkeypatch.setattr(removal, "_CONNECTION_WAIT_SEC", 0.2)
    unload, reconcile = extension_loader.unload_extension, extension_loader.reconcile_extension
    reconciled = []

    def connect_during_unload(name):
        unload(name)
        assert not extension_loader.is_extension_live(name, drive) and extension_tool_answer(drive, name, "ping") is None
        if not enabled:
            save_enabled(drive, name, False, actor="owner_ui")
        (drive.parent / "connection.json").write_text(json.dumps([str(state / "hook.py")]), encoding="utf-8")

    def reconcile_after_the_look(name, *args, **kwargs):
        assert (state / removal.CONNECTION_LOCK).is_file()
        with removal.connections_held(drive, name) as places:  # a busy lock would name the lock, not the settings
            assert places == ["~/connection.json"]
        result = reconcile(name, *args, **kwargs)
        reconciled.append(name)  # even for Off, a swallowed exception must fail the test
        return result

    monkeypatch.setattr(extension_loader, "unload_extension", connect_during_unload)
    monkeypatch.setattr(extension_loader, "reconcile_extension", reconcile_after_the_look)
    with pytest.raises(installer.SkillInstallError) as refused:
        installer.uninstall_installed(drive, "demo", explicit=True)
    assert refused.value.code == "still_connected" and refused.value.status == 409
    assert "~/connection.json" in str(refused.value) and reconciled == ["demo"]
    assert _tree(payload) == before and read_install_record(drive, "demo") == record
    assert not (state / removal.UNINSTALL_TOMBSTONE_FILENAME).exists()
    assert load_enabled(drive, "demo") is enabled and extension_loader.is_extension_live("demo", drive) is enabled
    assert extension_tool_answer(drive, "demo", "ping") == ("pong" if enabled else None)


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
            assert release_reply.wait(HOLD_SEC)
        return result

    monkeypatch.setattr(runner, "run_skill_review_lifecycle_blocking", observe)
    starter = installer.start_review(drive, "demo", ctx=SimpleNamespace(drive_root=drive, repo_dir=drive.parent,
                                                                        task_id="B"))
    try:
        assert waiting.wait(HANG_GUARD_SEC)
        if replaced_again:
            (find_skill(drive, "demo").skill_dir / "edit.txt").write_text("C", encoding="utf-8")
        runner._write_review_job(path, {**first, "status": "completed"})
    finally:
        release_reply.set()
        starter.join(HANG_GUARD_SEC)
    assert not starter.is_alive()
    assert reviewed == ([] if replaced_again else [digest])
    if replaced_again:  # nothing admitted the edit: the previous release runs again and the edit is kept aside
        record = read_install_record(drive, "demo")
        assert not (skill_state_dir(drive, "demo") / "update_backup.json").exists() and "pending_update" not in record
        assert find_skill(drive, "demo").content_hash == old_digest
        assert (drive / record["update_rejected"]["changed_files"] / "edit.txt").read_text() == "C"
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
        assert finish_continuation.wait(HOLD_SEC)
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
        assert continuing.wait(HANG_GUARD_SEC)
        monkeypatch.setattr(runner, "run_skill_review_lifecycle_blocking", observe)
        starter = installer.start_review(drive, "demo", ctx=SimpleNamespace(drive_root=drive, repo_dir=drive.parent,
                                                                            task_id="B"))
        assert waiting.wait(HANG_GUARD_SEC) and starter.is_alive()  # B waits for the lane the continuation holds
    finally:
        finish_continuation.set()
        worker.join(HANG_GUARD_SEC)
        if starter is not None:
            starter.join(HANG_GUARD_SEC)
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


def _edit(skill_dir, change="edited"):
    """Change a landed update's files: a nested binary file, an executable one and, by ``change``, its manifest."""
    (skill_dir / "notes").mkdir()
    (skill_dir / "notes" / "blob.bin").write_bytes(bytes(range(256)))
    (skill_dir / "tool.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    (skill_dir / "tool.sh").chmod(0o750)
    if change == "unparsable-manifest":
        (skill_dir / "SKILL.md").write_bytes(b"---\nname: [unclosed\n\xff\xfe\n")
    elif change == "absent-manifest":
        (skill_dir / "SKILL.md").unlink()
    return _tree(skill_dir)


def _assert_previous_runs_and_edit_is_kept(drive, previous, saved, edited):
    record, skill = read_install_record(drive, "demo"), find_skill(drive, "demo")
    assert skill.content_hash == previous and skill.review.gate_for(previous)["executable_review"]
    for filename in ("review.json", "grants.json"):
        assert (skill_state_dir(drive, "demo") / filename).read_bytes() == saved[filename]
    assert record["release"] == json.loads(saved["install.json"])["release"] and "pending_update" not in record
    assert not (skill_state_dir(drive, "demo") / "update_backup.json").exists()
    kept = list(skill.skill_dir.parent.glob(".rollback/demo.changed-*"))
    assert kept == [drive / record["update_rejected"]["changed_files"]] and _tree(kept[0]) == edited
    assert os.name == "nt" or stat.S_IMODE((kept[0] / "tool.sh").stat().st_mode) == 0o750


@pytest.mark.parametrize("end", ["clean", "blockers", "error"])
@pytest.mark.parametrize("change", ["edited", "unparsable-manifest"])
def test_review_end_returns_the_previous_release_and_keeps_files_changed_during_it(release, change, end):  # noqa: F811
    drive, _, _, item = release
    previous, saved = _pending(release)
    edited = {}

    def panel(ctx, name):
        skill = find_skill(drive, name)
        save_review_state(drive, name, SkillReviewState(status=end if end != "error" else "pending",
                                                        content_hash=skill.content_hash))
        edited.update(_edit(skill.skill_dir, change))
        if end == "error":
            raise RuntimeError("reviewer unavailable")
        return SkillReviewOutcome(skill_name=name, status=end, content_hash=item["digest"])

    try:
        run_skill_review_lifecycle_blocking(SimpleNamespace(drive_root=drive, repo_dir=drive.parent, messages=[]),
                                            "demo", review_impl=panel, repo_path="")
    except RuntimeError:
        assert end == "error"
    _assert_previous_runs_and_edit_is_kept(drive, previous, saved, edited)
    assert load_enabled(drive, "demo")


@pytest.mark.parametrize("settlement", ["startup", "replacement"])
@pytest.mark.parametrize("change", ["edited", "unparsable-manifest", "absent-manifest", "admitted-repair"])
def test_startup_and_replacement_keep_only_an_admitted_repair_installed(release, change, settlement):  # noqa: F811
    """The review never ended. A change admitted on its own (here the owner-edit record of those exact bytes) stays
    installed, and the release before it is kept until the next update, as after any other; any other change is kept
    aside whole and the previous release returns. The owner's Off stays either way."""
    from ouroboros.skill_acceptance import record_owner_edit

    drive, _, _, _ = release
    previous, saved = _pending(release)
    save_enabled(drive, "demo", False, actor="owner_ui")
    skill_dir = find_skill(drive, "demo").skill_dir
    backup = json.loads((skill_state_dir(drive, "demo") / "update_backup.json").read_text(encoding="utf-8"))
    original = _tree(pathlib.Path(backup["backup_dir"]))
    edited = _edit(skill_dir, change)
    if change == "admitted-repair":
        assert record_owner_edit(drive, skill_dir, expected_digest=find_skill(drive, "demo").content_hash)
    if settlement == "startup":
        installer.settle_pending_updates_at_startup(drive)
    else:
        installer.settle_before_replacement(drive, "demo")
    assert load_enabled(drive, "demo") is False
    if change == "admitted-repair":
        record = read_install_record(drive, "demo")
        assert _tree(skill_dir) == edited and "pending_update" not in record and "update_rejected" not in record
        assert not list(skill_dir.parent.glob(".rollback/demo.changed-*"))
        assert not (skill_state_dir(drive, "demo") / "update_backup.json").exists()
        assert _tree(skill_dir.parent / ".rollback" / "demo.previous") == original
    else:
        _assert_previous_runs_and_edit_is_kept(drive, previous, saved, edited)


@pytest.mark.parametrize("stop", ["move-refused", "after-the-move", "before-the-return", "occupied-after-stop"])
def test_an_interrupted_rollback_loses_neither_version_and_finishes_later(release, monkeypatch, stop):  # noqa: F811
    """A stop after the changed files moved aside and the restore marker was written, before the previous release moved
    back, leaves both copies and an empty live folder: startup finishes that one rename. If the live folder is no longer
    empty, nothing is replaced and the evidence stays."""
    drive, _, _, _ = release
    previous, saved = _pending(release)
    skill_dir = find_skill(drive, "demo").skill_dir
    edited = _edit(skill_dir)
    backup = json.loads((skill_state_dir(drive, "demo") / "update_backup.json").read_text(encoding="utf-8"))
    original = _tree(pathlib.Path(backup["backup_dir"]))
    real = pathlib.Path.rename

    def rename(self, target):
        if stop in {"before-the-return", "occupied-after-stop"} and pathlib.Path(target).resolve() == skill_dir.resolve():
            raise KeyboardInterrupt  # the process ends before the previous release moves back
        if ".changed-" not in pathlib.Path(target).name:
            return real(self, target)
        if stop == "move-refused":
            raise PermissionError("the rollback folder refuses the move")
        real(self, target)
        if stop == "after-the-move":
            raise KeyboardInterrupt  # the process ends right after the move

    with monkeypatch.context() as scoped:
        scoped.setattr(pathlib.Path, "rename", rename)
        if stop == "move-refused":
            assert installer.settle_pending_update(drive, "demo")["status"] == "restore_failed"
            assert _tree(skill_dir) == edited
        else:
            with pytest.raises(KeyboardInterrupt):
                installer.settle_pending_update(drive, "demo")
            assert not skill_dir.exists()
    assert _tree(pathlib.Path(backup["backup_dir"])) == original
    marker = json.loads((skill_state_dir(drive, "demo") / "update_backup.json").read_text(encoding="utf-8"))
    assert bool(marker.get("restore_started")) is (stop in {"before-the-return", "occupied-after-stop"})
    if stop == "occupied-after-stop":
        skill_dir.mkdir()  # something else now holds the live path: the rename is no longer all that is left
        installer.settle_pending_updates_at_startup(drive)
        assert not any(skill_dir.iterdir()) and _tree(pathlib.Path(backup["backup_dir"])) == original
        assert (skill_state_dir(drive, "demo") / "update_backup.json").exists()
        assert _tree(drive / marker["changed_files"]) == edited
        return
    installer.settle_pending_updates_at_startup(drive)
    _assert_previous_runs_and_edit_is_kept(drive, previous, saved, edited)


@pytest.mark.parametrize("end", ["refusal", "error"])
def test_a_late_end_of_one_update_does_not_undo_the_next(release, monkeypatch, end):  # noqa: F811
    """While A's review lends the lane, the same release lands again as B. A's refusal, or its starter's fallback after
    an error, leaves B's files, record and snapshot; B's own review then settles B."""
    from ouroboros import skill_review_runner as runner

    drive, _, row, item = release
    _pending(release)
    state, later = skill_state_dir(drive, "demo"), {}

    def owned():
        return _tree(find_skill(drive, "demo").skill_dir), [(state / name).read_bytes()
                                                            for name in ("install.json", "update_backup.json")]

    def review_a(*args, **kwargs):
        def panel(ctx, name):
            assert installer.update_installed(drive, "demo", mode="replace", rows=[row])["needs_review"]
            later.update(update=read_install_record(drive, "demo")["pending_update"], owned=owned())
            save_review_state(drive, name, SkillReviewState(status="blockers", content_hash=item["digest"]))
            return SkillReviewOutcome(skill_name=name, status="blockers", content_hash=item["digest"])

        result = real(*args, review_impl=panel, **kwargs)
        if end == "error":
            raise RuntimeError("the review's answer was lost")
        return result

    first, real = read_install_record(drive, "demo")["pending_update"], runner.run_skill_review_lifecycle_blocking
    monkeypatch.setattr(runner, "run_skill_review_lifecycle_blocking", review_a)
    starter = installer.start_review(drive, "demo")
    starter.join(HANG_GUARD_SEC)
    assert not starter.is_alive()
    assert later["update"]["digest"] == first["digest"] and later["update"] != first
    assert owned() == later["owned"]
    # The refusal of these very bytes is on record; only the identity of the update keeps A from rolling B back.
    assert installer.settle_pending_update(drive, "demo", expected_update=first) == {"status": "superseded"}
    assert owned() == later["owned"]
    monkeypatch.setattr(runner, "run_skill_review_lifecycle_blocking", real)
    _review(drive, "clean")
    record = read_install_record(drive, "demo")
    assert find_skill(drive, "demo").content_hash == item["digest"]
    assert "pending_update" not in record and not record.get("update_rejected")


@pytest.mark.parametrize("first", ["update", "install"])
def test_a_handler_that_runs_after_the_next_landing_does_not_settle_it(release, monkeypatch, first):  # noqa: F811
    """A leaves the lane and the same release lands as B before A's handler runs; then A's review fails. A's handler
    carries A's own update, or none for a first install, so it neither reviews B's landing nor rolls it back."""
    from ouroboros import skill_review_runner as runner
    from ouroboros.gateway.skill_sources import _after_install

    drive, _, row, item = release
    state, reviewed, refused = skill_state_dir(drive, "demo"), [], []

    def land():
        return installer.run_in_lane(drive, "update", "demo", lambda: installer.update_installed(
            drive, "demo", mode="replace", rows=[row]))

    def review(*args, **kwargs):
        refused.append(real(*args, review_impl=lambda ctx, name: reviewed.append(name), **kwargs).get("superseded"))
        raise RuntimeError("reviewer unavailable")

    def installed():
        return _tree(find_skill(drive, "demo").skill_dir), [(state / name).read_bytes()
                                                            for name in ("install.json", "update_backup.json")]

    if first == "update":
        _pending(release)
        a = land()
    else:
        row["trust"] = "review"
        a = installer.run_in_lane(drive, "install", item["id"], lambda: installer.install_item(drive, item["id"]))
    b = land()
    assert a["needs_review"] and a["digest"] == b["digest"] and bool(a["pending_update"]) == (first == "update")
    assert b["pending_update"] == read_install_record(drive, "demo")["pending_update"] != a["pending_update"]
    before, starters, start = installed(), [], installer.start_review
    real = runner.run_skill_review_lifecycle_blocking

    def record_start(*args, **kwargs):
        thread = start(*args, **kwargs)
        starters.append(thread)
        return thread

    monkeypatch.setattr(runner, "run_skill_review_lifecycle_blocking", review)
    monkeypatch.setattr(installer, "start_review", record_start)
    _after_install(drive, drive.parent)(a)
    [starter] = starters
    starter.join(HANG_GUARD_SEC)
    assert not starter.is_alive()
    assert installed() == before and reviewed == [] and refused == [True]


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
        assert finish_review.wait(HOLD_SEC)
        return {}

    def fallback(*args, **kwargs):
        settling.set()
        assert finish_settling.wait(HOLD_SEC)

    monkeypatch.setattr(runner, "run_skill_review_lifecycle_blocking", refused)
    monkeypatch.setattr(installer, "settle_pending_update", fallback)
    starter = installer.start_review(drive, "demo")
    try:
        assert reviewing.wait(HANG_GUARD_SEC)
        during_review = local_work_settled()
        finish_review.set()
        assert settling.wait(HANG_GUARD_SEC)
        during_settlement = local_work_settled()
    finally:
        finish_review.set()
        finish_settling.set()
        starter.join(HANG_GUARD_SEC)
    assert not during_review and not during_settlement
    assert not starter.is_alive() and local_work_settled()


@pytest.mark.parametrize("extra,kept", [(".vscode/settings.json", True), (".git/HEAD", True),
                                        ("__pycache__/tool.cpython.pyc", False)])
def test_a_rollback_keeps_an_edit_the_release_digest_leaves_out(release, extra, kept):  # noqa: F811
    """An edit the release digest cannot see (an editor or VCS folder) still keeps the folder aside on rollback; only
    the host's caches are not compared."""
    drive, _, _, _ = release
    _pending(release)
    skill = find_skill(drive, "demo")
    (skill.skill_dir / extra).parent.mkdir(parents=True, exist_ok=True)
    (skill.skill_dir / extra).write_text("owner", encoding="utf-8")
    assert tree_release_digest(skill.skill_dir) == skill.content_hash == read_install_record(drive, "demo")["release"]["digest"]
    save_review_state(drive, "demo", SkillReviewState(status="blockers", content_hash=skill.content_hash))
    assert installer.settle_pending_update(drive, "demo")["status"] == "restored"
    aside = list(skill.skill_dir.parent.glob(".rollback/demo.changed-*"))
    assert bool(aside) is kept and (not kept or (aside[0] / extra).read_text(encoding="utf-8") == "owner")


def test_a_catalog_install_over_an_update_folder_without_manifest_ends_the_update_first(release):  # noqa: F811
    """Discovery no longer sees the pending update's folder (its manifest is gone). An explicit install of the name
    first returns the previous release and keeps the edited folder aside, then replaces the previous release."""
    drive, _, row, item = release
    _pending(release)
    skill_dir = find_skill(drive, "demo").skill_dir
    edited = _edit(skill_dir, "absent-manifest")
    backup = json.loads((skill_state_dir(drive, "demo") / "update_backup.json").read_text(encoding="utf-8"))
    original = _tree(pathlib.Path(backup["backup_dir"]))
    result = installer.run_in_lane(drive, "install", item["id"], lambda: installer.install_item(
        drive, item["id"], replace=True, rows=[row]))
    assert result["digest"] == item["digest"] == find_skill(drive, "demo").content_hash
    aside = list(skill_dir.parent.glob(".rollback/demo.changed-*"))
    assert len(aside) == 1 and _tree(aside[0]) == edited
    assert _tree(skill_dir.parent / ".rollback" / "demo.previous") == original
    assert not (skill_state_dir(drive, "demo") / "update_backup.json").exists()


def test_an_explicit_clawhub_overwrite_first_ends_an_edited_pending_update(registry_release):  # noqa: F811
    drive, storage, registry = registry_release
    registry["latest"] = "2.0.0"
    assert installer.update_installed(drive, "demo", mode="replace")["needs_review"]
    skill_dir = find_skill(drive, "demo").skill_dir
    edited = _edit(skill_dir)
    result = installer.run_in_lane(drive, "install", "demo", lambda: storage.install_skill(
        drive, drive.parent, slug="demo", overwrite=True, auto_review=False))
    assert result.ok and find_skill(drive, "demo").manifest.version == "2.0.0"
    aside = list(skill_dir.parent.glob(".rollback/demo.changed-*"))
    assert len(aside) == 1 and _tree(aside[0]) == edited
    assert not (skill_state_dir(drive, "demo") / "update_backup.json").exists()


@pytest.mark.parametrize("end", ["clean", "blockers", "absent-manifest"])
def test_an_ordinary_review_of_edited_update_files_settles_the_update(release, end):  # noqa: F811
    """The update's files changed before an ordinary review (no update named by its caller). Its end settles the update
    under the landed release: admitted edits stay as a repair, refused or unreadable ones are kept aside."""
    drive, _, _, _ = release
    previous, saved = _pending(release)
    edited = _edit(find_skill(drive, "demo").skill_dir)

    def panel(ctx, name):
        skill = find_skill(drive, name)
        status = "clean" if end == "clean" else "blockers"
        save_review_state(drive, name, SkillReviewState(status=status, content_hash=skill.content_hash))
        if end == "absent-manifest":
            (skill.skill_dir / "SKILL.md").unlink()
            edited.clear()
            edited.update(_tree(skill.skill_dir))
        return SkillReviewOutcome(skill_name=name, status=status, content_hash=skill.content_hash)

    run_skill_review_lifecycle_blocking(SimpleNamespace(drive_root=drive, repo_dir=drive.parent, messages=[]),
                                        "demo", review_impl=panel, repo_path="")
    if end != "clean":
        _assert_previous_runs_and_edit_is_kept(drive, previous, saved, edited)
        return
    skill, record = find_skill(drive, "demo"), read_install_record(drive, "demo")
    assert _tree(skill.skill_dir) == edited and "pending_update" not in record and not record.get("update_rejected")
    assert not (skill_state_dir(drive, "demo") / "update_backup.json").exists()
    assert not list(skill.skill_dir.parent.glob(".rollback/demo.changed-*"))


def test_cyber_review_sets_up_nothing_for_files_its_update_sets_aside(release, monkeypatch):  # noqa: F811
    """Cyber authority runs unreviewed files, but it is no evidence about files changed after an update landed: the
    review's end installs no packages, turns nothing on and loads no extension for them before they move aside."""
    from ouroboros import skill_review_runner as runner

    drive, _, _, item = release
    previous, saved = _pending(release)
    save_enabled(drive, "demo", False, actor="owner_ui")
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    setup, edited = [], {}
    monkeypatch.setattr("ouroboros.skill_dependencies.ensure_skill_dependencies",
                        lambda *a, **k: setup.append("packages") or ("installed", ""))
    monkeypatch.setattr("ouroboros.skill_lifecycle_actions.reconcile_turn_on_when_ready",
                        lambda *a, **k: setup.append("turn_on") or {"action": "none"})
    monkeypatch.setattr("ouroboros.skill_lifecycle_actions.grant_consent_on_admission",
                        lambda *a, **k: setup.append("consent"))
    monkeypatch.setattr(runner, "_reconcile_extension_payload", lambda *a, **k: setup.append("extension") or {})

    def panel(ctx, name):
        skill = find_skill(drive, name)
        save_review_state(drive, name, SkillReviewState(status="clean", content_hash=skill.content_hash))
        edited.update(_edit(skill.skill_dir))
        changed = find_skill(drive, name)
        assert changed.review.gate_for(changed.content_hash)["executable_review"]  # the hazard is real here
        return SkillReviewOutcome(skill_name=name, status="clean", content_hash=item["digest"])

    run_skill_review_lifecycle_blocking(SimpleNamespace(drive_root=drive, repo_dir=drive.parent, messages=[]),
                                        "demo", review_impl=panel, repo_path="")
    assert setup == [] and load_enabled(drive, "demo") is False
    _assert_previous_runs_and_edit_is_kept(drive, previous, saved, edited)


def test_a_landing_review_waits_out_a_job_that_settles_another_update(release, monkeypatch):  # noqa: F811
    """A first install's review A runs when the same release lands again as update B. B's own review does not join A
    (A settles no update); it waits for A to end, reviews B and settles B itself."""
    from ouroboros import skill_review_runner as runner

    drive, _, row, item = release
    row["trust"] = "review"
    a = installer.run_in_lane(drive, "install", item["id"], lambda: installer.install_item(drive, item["id"]))
    real, real_running, handlers, panels, busy = (runner.run_skill_review_lifecycle_blocking, runner._running_payload,
                                                  [], [], threading.Event())
    overlap = []

    def running_payload(*args, **kwargs):
        result = real_running(*args, **kwargs)
        if result.get("busy_content_hash"):
            busy.set()
        return result

    def panel(ctx, name):
        panels.append(name)
        if len(panels) == 1:
            b = installer.update_installed(drive, "demo", mode="replace", rows=[row])
            assert b["pending_update"] and b["digest"] == a["digest"]
            handlers.append(installer.start_review(drive, "demo", digest=b["digest"],
                                                   expected_update=b["pending_update"]))
            overlap.append(busy.wait(HANG_GUARD_SEC / 2))  # the installer catches errors raised inside the panel
        save_review_state(drive, name, SkillReviewState(status="clean", content_hash=item["digest"]))
        return SkillReviewOutcome(skill_name=name, status="clean", content_hash=item["digest"])

    monkeypatch.setattr(runner, "_running_payload", running_payload)
    monkeypatch.setattr(runner, "run_skill_review_lifecycle_blocking",
                        lambda *args, **kwargs: real(*args, review_impl=panel, **kwargs))
    starter = installer.start_review(drive, "demo", digest=a["digest"], expected_update=a["pending_update"])
    starter.join(HANG_GUARD_SEC)
    assert not starter.is_alive()
    handlers[0].join(HANG_GUARD_SEC)
    record = read_install_record(drive, "demo")
    assert len(panels) == 2 and not handlers[0].is_alive()
    assert overlap == [True], "B must see A's running review before A finishes"
    assert "pending_update" not in record and not record.get("update_rejected")
    assert not (skill_state_dir(drive, "demo") / "update_backup.json").exists()
