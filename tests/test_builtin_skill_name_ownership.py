"""A newly offered built-in may claim only a name the local inventory proves free."""

import errno
import json
import os
from pathlib import Path

import pytest

from ouroboros import (
    config, platform_file_rename, skill_builtin, skill_identity, skill_install_record,
    skill_loader, skill_source_install, skill_sources, skill_starter, skill_uninstall_state,
)
from tests._shared import _finish_reset
from tests._skill_source_fixtures import write_skill

NAME = "new_instruction"
ITEM = f"builtin/{NAME}"
BUILTIN = {"id": "builtin", "kind": "builtin", "name": "Built in", "trust": "trusted"}
DISTRIBUTION = {**BUILTIN, "id": "distribution", "name": "Distribution", "trust": "review", "managed": True}
DISTRIBUTION_ITEM = f"distribution/{NAME}"


def local(path):
    return {"id": "fixture-local", "kind": "local", "name": "Local", "trust": "review", "path": str(path)}


def sources(drive, *rows, folder=None, raw=None, starter_ids=None):
    settings = {"OUROBOROS_SKILL_SOURCES": json.dumps([BUILTIN, *rows]) if raw is None else raw}
    if folder is not None:
        settings["OUROBOROS_SKILLS_REPO_PATH"] = str(folder)
    if starter_ids is not None:
        settings["OUROBOROS_STARTER_SKILLS"] = json.dumps(starter_ids)
    (drive / "settings.json").write_text(json.dumps(settings), encoding="utf-8")


def bundle(repo, *names):
    entries = [{"name": name, "category": ["design"], "recommended": True, "default_on": True} for name in names]
    for name in names:
        write_skill(repo / "skills", name)
    (repo / "skills/builtin.json").write_text(json.dumps({"skills": entries}), encoding="utf-8")


@pytest.fixture
def profile(tmp_path, monkeypatch):
    drive, repo = tmp_path / "data", tmp_path / "repo"
    drive.mkdir()
    bundle(repo, NAME)
    monkeypatch.setattr(config, "SETTINGS_PATH", drive / "settings.json")
    monkeypatch.delenv("OUROBOROS_SKILLS_REPO_PATH", raising=False)
    monkeypatch.delenv("OUROBOROS_STARTER_SKILLS", raising=False)
    monkeypatch.setenv("OUROBOROS_SKILL_SOURCES", json.dumps([BUILTIN]))
    return drive, repo, drive / "skills/native" / NAME


def boot(drive, repo):
    return skill_builtin.ensure_builtin_skills(drive, repo_dir=repo, dependency_pass=False)


@pytest.fixture
def bundle_receipt(monkeypatch):
    # Actual Git identity and schema migration are exercised in test_builtin_skill_platforms.
    monkeypatch.setattr(skill_builtin, "_seed_identity", lambda repo: {
        "schema_version": skill_builtin.RECEIPT_SCHEMA_VERSION, "repo": str(repo),
        "seed_tree": (repo / "skills/builtin.json").read_text(encoding="utf-8"),
    })


@pytest.mark.parametrize("returning_owner", [False, True])
def test_upgrade_retries_the_same_bundle_when_the_folder_returns(profile, returning_owner, caplog, bundle_receipt):
    drive, repo, target = profile
    folder = drive.parent / "removable"
    sources(drive, folder=folder)  # saved My folder, not just a process environment mirror
    skill_starter.write_marker(drive, state="upgrade")
    if returning_owner:
        skill_loader.save_enabled(drive, NAME, True, actor="owner_ui")
    receipt = drive / "state/native_seed.json"

    assert boot(drive, repo) == 0
    assert not (target.exists() or receipt.exists())
    assert NAME not in skill_starter.read_marker(drive).get("defaults_offered", [])
    assert folder.name in caplog.text

    folder.mkdir()
    if returning_owner:
        owner = write_skill(folder, NAME, "2.0.0")
        assert boot(drive, repo) == 0
        loaded = skill_loader.find_skill(drive, NAME, repo_path=str(folder))
        assert loaded.skill_dir == owner.resolve() and loaded.enabled and not loaded.identity_collision
        assert not (target.exists() or receipt.exists())
    else:
        assert boot(drive, repo) == 0
        assert target.is_dir() and json.loads(receipt.read_text(encoding="utf-8"))["schema_version"] == 6
        assert NAME in skill_starter.read_marker(drive)["defaults_offered"]


@pytest.mark.parametrize("layout", ["direct", "mixed_direct", "group", "bucket", "standard"])
def test_upgrade_preserves_repairable_manifestless_name(profile, layout):
    drive, repo, target = profile
    source = drive.parent / "connected"
    leaf = {"direct": source / NAME, "mixed_direct": source / NAME, "group": source / "group" / NAME,
            "bucket": drive / "skills/external" / NAME, "standard": source / ".agents/skills" / NAME}[layout]
    leaf.mkdir(parents=True)
    notes = leaf / "notes.txt"
    notes.write_text("owner's ongoing edits", encoding="utf-8")
    folder = leaf if layout in {"direct", "mixed_direct"} else source
    if layout == "mixed_direct":
        write_skill(leaf / ".agents/skills", "other")
    if layout != "bucket":
        sources(drive, folder=folder)
    skill_starter.write_marker(drive, state="upgrade")
    repo_path = str(folder) if layout != "bucket" else None

    assert boot(drive, repo) == 0
    assert not target.exists() and notes.read_text(encoding="utf-8") == "owner's ongoing edits"
    if layout != "standard":
        selected = skill_loader.discover_selected_skill_candidates(drive, NAME, repo_path=repo_path)
        assert [item.skill_dir for item in selected] == [leaf.resolve()]
    write_skill(leaf.parent, NAME, "2.0.0")
    skill = skill_loader.find_skill(drive, NAME, repo_path=repo_path)
    assert skill.skill_dir == leaf.resolve() and not skill.identity_collision


def test_known_repair_leaf_wins_over_an_unrelated_offline_source(profile, monkeypatch):
    drive, repo, target = profile
    folder = drive.parent / "connected"
    leaf = folder / NAME
    leaf.mkdir(parents=True)
    sources(drive, local(drive.parent / "offline"), folder=folder)
    monkeypatch.setattr(skill_source_install, "run_in_lane", lambda _d, _kind, _item, run, **_kw: run())
    marker = skill_starter.run_starter(drive, [ITEM], origin="onboarding", repo_dir=repo)
    assert marker["results"][ITEM]["code"] == "name_taken"
    assert marker["state"] == "done" and leaf.is_dir() and not target.exists()


def test_case_variant_is_reserved_only_when_skill_state_paths_alias(profile):
    drive, repo, target = profile
    source = drive.parent / "owner"
    other = NAME.upper()
    (source / other).mkdir(parents=True)
    state = skill_loader.skill_state_dir(drive, other)
    aliases = (state.parent / NAME).exists() and state.samefile(state.parent / NAME)
    sources(drive, local(source))
    skill_starter.write_marker(drive, state="upgrade")
    boot(drive, repo)
    assert target.is_dir() is (not aliases)


@pytest.mark.parametrize("problem", ["malformed", "unlistable", "nested-gap"])
def test_new_offer_requires_a_complete_read_but_existing_reseed_continues(profile, monkeypatch, problem):
    drive, repo, target = profile
    source = drive.parent / "other-source"
    (source / "group").mkdir(parents=True)
    write_skill(repo / "skills", "established")
    assert skill_builtin.install_builtin_skill("established", drive_root=drive, seed_dir=repo / "skills")["ok"]
    skill_loader.save_enabled(drive, "established", False, actor="owner_ui")
    write_skill(repo / "skills", "established", "2.0.0")
    if problem == "malformed":
        sources(drive, raw="not a JSON list")
    else:
        sources(drive, local(source))
        missing = (source if problem == "unlistable" else source / "group").resolve()
        original = Path.iterdir

        def iterdir(path):
            if path == missing:
                raise PermissionError(13, "fixture permission failure", str(path))
            return original(path)

        monkeypatch.setattr(Path, "iterdir", iterdir)
    skill_starter.write_marker(drive, state="upgrade")
    assert boot(drive, repo) == 1 and not target.exists()
    held = skill_loader.find_skill(drive, "established")
    assert held.manifest.version == "2.0.0" and not held.enabled


@pytest.mark.parametrize("origin,selection,reset", [
    ("first_start", "default", False), ("first_start", "configured", False),
    ("onboarding", "default", False), ("onboarding", "listed", False),
    ("onboarding", "default", True), ("onboarding", "listed", True),
])
def test_new_starter_placement_waits_for_local_source(profile, monkeypatch, origin, selection, reset):
    drive, repo, target = profile
    folder = drive.parent / "owner-offline"
    ids = [ITEM] if selection == "listed" else None
    if reset:
        _finish_reset(drive)
        skill_starter.write_marker(drive, state="pending", origin=origin, requested=ids or [],
                                   resolve_default=ids is None, reset_reselect=ids is not None)
    sources(drive, local(folder), starter_ids=[ITEM] if selection == "configured" else None)
    monkeypatch.setattr(skill_source_install, "run_in_lane", lambda _d, _kind, _item, run, **_kw: run())
    accepted = []
    monkeypatch.setattr(skill_source_install, "accept_and_turn_on", lambda _d, name, **_kw: accepted.append(name) or {})
    monkeypatch.setattr(skill_source_install, "_unload", lambda *_: pytest.fail("a new starter must not unload a name"))
    marker = skill_starter.run_starter(drive, ids, origin=origin, repo_dir=repo)
    assert marker["state"] == "pending" and NAME in marker["defaults_offered"]
    assert marker["results"][ITEM]["code"] == "source_unread"
    assert not target.exists() and not accepted

    folder.mkdir()
    occupied = selection == "listed"
    if occupied:
        (folder / NAME).mkdir()  # a tick is not Replace, even for a source that the catalog cannot load
    marker = skill_starter.run_starter(drive, ids, origin=origin, repo_dir=repo)
    assert marker["state"] == "done"
    assert marker["results"][ITEM]["status"] == ("skipped" if occupied else "installed")
    assert target.exists() is (not occupied)
    assert accepted == ([] if occupied else [NAME])


def test_matching_retained_reset_copy_does_not_need_a_free_name(profile, monkeypatch):
    drive, repo, target = profile
    write_skill(target.parent, NAME)
    (target / ".seed-origin").write_text("source=builtin\n", encoding="utf-8")
    reset_id = _finish_reset(drive)
    skill_starter.write_marker(drive, state="pending", origin="onboarding", resolve_default=True)
    sources(drive, local(drive.parent / "offline"))
    inode = target.stat().st_ino
    monkeypatch.setattr(skill_source_install, "run_in_lane", lambda _d, _kind, _item, run, **_kw: run())
    monkeypatch.setattr(skill_source_install, "accept_and_turn_on", lambda *_a, **_kw: {})
    monkeypatch.setattr(platform_file_rename, "rename_exclusive", lambda *_a, **_kw: pytest.fail("must adopt in place"))
    marker = skill_starter.run_starter(drive, None, origin="onboarding", repo_dir=repo)
    assert marker["results"][ITEM]["status"] == "installed"
    assert target.stat().st_ino == inode
    assert skill_install_record.read_install_record(drive, NAME)["starter_reset_id"] == reset_id


@pytest.mark.parametrize("replace", [False, True])
def test_explicit_install_and_replace_keep_their_authority(profile, monkeypatch, replace):
    drive, repo, target = profile
    sources(drive, local(drive.parent / "offline"))
    original = write_skill(drive / "skills/external", NAME, "2.0.0") if replace else None
    monkeypatch.setattr(skill_source_install, "accept_and_turn_on", lambda *_a, **_kw: {})
    result = skill_source_install.install_item(drive, ITEM, rows=[BUILTIN], repo_dir=repo, replace=replace)
    assert result["ok"] and result["replaced"] is replace and target.is_dir()
    if replace:
        assert not original.exists()


def test_direct_package_does_not_have_its_payload_walked_to_claim_another_name(profile, monkeypatch):
    drive, repo, target = profile
    direct = write_skill(drive.parent, "unrelated")
    try:
        (direct / "dangling-data-link").symlink_to(drive.parent / "missing", target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable on this filesystem: {exc}")
    sources(drive, local(direct), {"id": "off-network", "kind": "git", "trust": "review",
                                   "url": "https://invalid.example/unreachable.git"})
    from ouroboros import skill_source_catalog

    monkeypatch.setattr(skill_source_catalog, "refresh_source", lambda *_: pytest.fail("claims are local"))
    skill_starter.write_marker(drive, state="upgrade")
    assert boot(drive, repo) == 0 and target.is_dir()


@pytest.mark.parametrize("placeholder", [".agents", ".agents/skills"])
def test_ordinary_file_is_not_an_unreadable_standard_skills_folder(profile, placeholder):
    drive, repo, target = profile
    source = drive.parent / "owner"
    file = source / placeholder
    file.parent.mkdir(parents=True)
    file.write_text("not a directory", encoding="utf-8")
    sources(drive, local(source))
    skill_starter.write_marker(drive, state="upgrade")
    assert boot(drive, repo) == 0 and target.is_dir()
    assert file.read_text(encoding="utf-8") == "not a directory"


@pytest.mark.parametrize("container", ["bucket", "group", "standard"])
def test_later_offer_rechecks_an_existing_nested_directory(profile, monkeypatch, container):
    drive, repo, target = profile
    second = "second_default"
    bundle(repo, NAME, second)
    source = drive.parent / "owner"
    holder = {"bucket": drive / "skills/external", "group": source / "group", "standard": source / ".agents/skills"}[container]
    holder.mkdir(parents=True)
    sources(drive, *([] if container == "bucket" else [local(source)]))
    skill_starter.write_marker(drive, state="upgrade")
    rename = platform_file_rename.rename_exclusive
    scans = []
    iterdir = Path.iterdir
    change_key = skill_identity._change_key
    holder = holder.resolve()
    stable_parent = (holder.parent if container == "bucket" else source).resolve()

    def listdir(path):
        if path in {holder, stable_parent}:
            scans.append(path)
        return iterdir(path)

    def key(path):  # controlled stable keys; a nested write updates the holder, not its parent
        if path not in {holder, stable_parent}:
            return change_key(path)
        info = path.stat()
        return (info.st_dev, info.st_ino), (0, int(path == holder and (holder / second).exists()), 0)

    def publish(staged, dest):
        assert dest == target
        rename(staged, dest)
        write_skill(holder, second, "2.0.0")

    monkeypatch.setattr(skill_identity, "_change_key", key)
    monkeypatch.setattr(Path, "iterdir", listdir)
    monkeypatch.setattr(platform_file_rename, "rename_exclusive", publish)
    assert boot(drive, repo) == 0 and target.exists() and not (target.parent / second).exists()
    assert scans.count(holder) >= 2  # the same offer observes the nested mutation
    if container != "bucket":
        assert scans.count(stable_parent) == 1
    assert skill_builtin._version(holder / second) == "2.0.0"


def test_starter_rechecks_other_buckets_after_preparing_the_payload(profile, monkeypatch):
    drive, repo, target = profile
    owner = drive / "skills/external"
    sources(drive)
    monkeypatch.setattr(skill_source_install, "run_in_lane", lambda _d, _kind, _item, run, **_kw: run())
    monkeypatch.setattr(skill_source_install, "accept_and_turn_on", lambda *_a, **_kw: pytest.fail("unexpected landing"))
    copytree = skill_builtin.shutil.copytree

    def appear(src, dst, *args, **kwargs):
        copied = copytree(src, dst, *args, **kwargs)
        if Path(src) == repo / "skills" / NAME:
            write_skill(owner, NAME, "2.0.0")
        return copied

    monkeypatch.setattr(skill_builtin.shutil, "copytree", appear)
    marker = skill_starter.run_starter(drive, [ITEM], origin="onboarding", repo_dir=repo)
    assert marker["results"][ITEM]["code"] == "name_taken" and not target.exists()
    assert skill_builtin._version(owner / NAME) == "2.0.0"


def test_starter_cannot_bind_trust_to_a_copy_other_than_its_selected_release(profile, monkeypatch):
    drive, repo, target = profile
    sources(drive)
    monkeypatch.setattr(skill_source_install, "run_in_lane", lambda _d, _kind, _item, run, **_kw: run())
    monkeypatch.setattr(skill_source_install, "accept_and_turn_on", lambda *_a, **_kw: pytest.fail("wrong digest"))
    monkeypatch.setattr(skill_builtin, "_write_record", lambda *_a, **_kw: pytest.fail("wrong bytes got trust"))
    copytree = skill_builtin.shutil.copytree

    def changed_copy(src, dst, *args, **kwargs):
        result = copytree(src, dst, *args, **kwargs)
        if Path(src) == repo / "skills" / NAME:
            write_skill(Path(dst).parent, NAME, "2.0.0")
        return result

    monkeypatch.setattr(skill_builtin.shutil, "copytree", changed_copy)
    marker = skill_starter.run_starter(drive, [ITEM], origin="onboarding", repo_dir=repo)
    assert marker["results"][ITEM]["code"] == "digest_mismatch"
    assert not target.exists() and skill_install_record.read_install_record(drive, NAME) is None


@pytest.mark.parametrize("consumer", ["upgrade", "starter", "reset"])
def test_exclusive_publication_does_not_undo_a_competing_directory(profile, monkeypatch, consumer):
    drive, repo, target = profile
    if consumer == "reset":
        _finish_reset(drive)
        skill_starter.write_marker(drive, state="pending", origin="onboarding", requested=[ITEM])
    elif consumer == "upgrade":
        skill_starter.write_marker(drive, state="upgrade")
    monkeypatch.setattr(skill_source_install, "run_in_lane", lambda _d, _kind, _item, run, **_kw: run())
    monkeypatch.setattr(skill_source_install, "_unload", lambda *_: pytest.fail("a new landing must not unload a name"))
    rename = platform_file_rename.rename_exclusive

    def compete(staged, dest):
        assert dest == target
        write_skill(dest.parent, dest.name, "2.0.0")
        return rename(staged, dest)

    monkeypatch.setattr(platform_file_rename, "rename_exclusive", compete)
    if consumer == "upgrade":
        assert boot(drive, repo) == 0
        assert NAME not in skill_starter.read_marker(drive).get("defaults_offered", [])
    else:
        marker = skill_starter.run_starter(drive, [ITEM], origin="onboarding", repo_dir=repo)
        assert marker["results"][ITEM]["code"] == "name_taken"
    assert skill_builtin._version(target) == "2.0.0" and not (target / ".seed-origin").exists()
    assert skill_install_record.read_install_record(drive, NAME) is None


@pytest.mark.parametrize("failure", ["load", "first_record", "grant", "second_record", "replacement"])
def test_failed_starter_landing_returns_prior_state_only_while_it_owns_the_target(profile, monkeypatch, failure):
    drive, repo, target = profile
    state = skill_loader.skill_state_dir(drive, NAME)
    install = state / "install.json"
    grants = state / "grants.json"
    prior = {"source": {"id": "previous"}, "basis": "review", "release": {"digest": "prior"}}
    skill_install_record.write_install_record(drive, NAME, prior)
    grants.write_text('{"allowed": []}', encoding="utf-8")
    before = install.read_bytes(), grants.read_bytes()
    skill_loader.save_enabled(drive, NAME, False, actor="owner_ui")
    off = (state / "enabled.json").read_bytes()
    load = skill_loader.load_skill
    accepted = []
    monkeypatch.setattr(skill_source_install, "run_in_lane", lambda _d, _kind, _item, run, **_kw: run())
    monkeypatch.setattr(skill_source_install, "_unload", lambda *_: pytest.fail("a new landing must not unload a name"))
    monkeypatch.setattr(skill_source_install, "accept_and_turn_on", lambda *_a, **_kw: accepted.append(NAME) or {})

    def abort(*_args, **_kwargs):
        assert (target / ".seed-origin").is_file(), "this failure is after publication"
        grants.write_text('{"allowed": ["new"]}', encoding="utf-8")
        if failure == "replacement":
            target.rename(target.parent / ".removed-by-other-writer")  # hold the inode; not our published name now
            write_skill(target.parent, NAME, "2.0.0")
        raise OSError("synthetic failure after publication")

    with monkeypatch.context() as patch:
        if failure == "load":
            patch.setattr(skill_loader, "load_skill", lambda path, root: None if path == target else load(path, root))
        elif failure == "first_record":
            patch.setattr(skill_install_record, "write_install_record", abort)
        elif failure == "grant":
            patch.setattr(skill_loader, "auto_grant_if_enabled", abort)
        else:
            patch.setattr(skill_source_install, "write_install_record", abort)
        marker = skill_starter.run_starter(drive, [ITEM], origin="onboarding", repo_dir=repo)
    assert marker["results"][ITEM]["status"] == ("failed" if failure == "load" else "pending") and not accepted
    assert (state / "enabled.json").read_bytes() == off
    if failure == "replacement":
        assert skill_builtin._version(target) == "2.0.0" and not (target / ".seed-origin").exists()
    else:
        assert not target.exists() and (install.read_bytes(), grants.read_bytes()) == before
        if failure != "load":
            marker = skill_starter.run_starter(drive, [ITEM], origin="onboarding", repo_dir=repo)
            assert marker["results"][ITEM]["status"] == "installed" and target.is_dir() and accepted == [NAME]


@pytest.fixture
def startup(profile, monkeypatch):
    from ouroboros import launcher_bootstrap

    drive, repo, _target = profile
    monkeypatch.setattr(launcher_bootstrap, "ensure_data_skills_seeded", lambda: boot(drive, repo))
    monkeypatch.setattr(skill_source_install, "settle_pending_updates_at_startup", lambda *_: None)
    monkeypatch.setattr(skill_starter, "schedule_starter", lambda d, ids, **kw: skill_starter.run_starter(
        d, ids, **{**kw, "repo_dir": repo}))
    monkeypatch.setattr(skill_source_install, "run_in_lane", lambda _d, _kind, _item, run, **_kw: run())
    monkeypatch.setattr(skill_source_install, "accept_and_turn_on", lambda *_a, **_kw: {})
    return lambda: skill_starter.skills_startup(drive, {}, provider_ready=True)


def test_headless_starter_cannot_overwrite_finish_during_the_settings_read(profile, monkeypatch):
    drive, repo, target = profile
    skill_starter.write_marker(drive, state="fresh")
    dispatched = []
    monkeypatch.setattr(skill_starter, "schedule_starter", lambda _d, ids, **_kw: dispatched.append(ids))
    monkeypatch.setattr(skill_starter, "_install_one", lambda *_a, **_kw: pytest.fail("the earlier list lost"))

    def read():
        assert skill_starter.after_onboarding(drive, [ITEM], repo_dir=repo) == "scheduled"
        return {"OUROBOROS_SKILL_SOURCES": [BUILTIN]}

    monkeypatch.setattr(skill_starter, "_current_settings", read)
    assert skill_starter.run_starter(drive, None, origin="first_start", repo_dir=repo)["state"] == "pending"
    saved = skill_starter.read_marker(drive)
    assert saved["origin"] == "onboarding" and saved["requested"] == [ITEM]
    assert not target.exists() and dispatched == [[ITEM]]


@pytest.mark.parametrize("interrupted", [False, True])
def test_frozen_onboarding_retry_leaves_new_bundle_offer_owed(profile, startup, bundle_receipt, monkeypatch, interrupted):
    drive, repo, target = profile
    later, unticked = "later_default", "never_ticked"
    bundle(repo, NAME, unticked)
    source = drive.parent / "offline"
    sources(drive, local(source))
    assert skill_starter.after_onboarding(drive, [ITEM], repo_dir=repo) == "scheduled"
    pending = skill_starter.read_marker(drive)
    assert pending["state"] == "pending" and pending["results"][ITEM]["code"] == "source_unread"
    if interrupted:
        skill_starter.write_marker(drive, state="running")
    bundle(repo, NAME, unticked, later)
    receipt = drive / "state/native_seed.json"
    copies = []
    copytree = skill_builtin.shutil.copytree

    def copy(src, dst, *a, **kw):
        if Path(src).parent == repo / "skills":
            copies.append(Path(src).name)
        return copytree(src, dst, *a, **kw)

    monkeypatch.setattr(skill_builtin.shutil, "copytree", copy)
    assert startup() == "retrying" and not receipt.exists() and not copies
    stalled = skill_starter.read_marker(drive)
    assert stalled["requested"] == [ITEM] and sorted(stalled["defaults_offered"]) == sorted([NAME, unticked])
    source.mkdir()
    assert startup() == "retrying"
    assert startup() == "done" and receipt.is_file()
    assert set(skill_starter.read_marker(drive)["defaults_offered"]) == {NAME, unticked, later}
    assert target.is_dir() and not (target.parent / unticked).exists() and (target.parent / later).is_dir()
    assert sorted(copies) == sorted([NAME, later])


@pytest.mark.parametrize("fault", ["unreadable_marker", "offer_write"])
def test_unproven_offer_does_not_seal_a_seed_receipt(profile, bundle_receipt, monkeypatch, fault):
    drive, repo, target = profile
    sources(drive)
    path = skill_starter.marker_path(drive)
    skill_starter.write_marker(drive, state="upgrade")
    receipt = drive / "state/native_seed.json"
    manifest = target / "SKILL.md"
    if fault == "unreadable_marker":
        path.write_text("{unreadable", encoding="utf-8")
        boot(drive, repo)
        assert not target.exists() and not receipt.exists() and path.read_text(encoding="utf-8") == "{unreadable"
    else:
        def fail(*_a, **_kw):
            raise OSError("fixture: could not write default offers")

        with monkeypatch.context() as patch:
            patch.setattr(skill_starter, "_publish_marker", fail)
            boot(drive, repo)
        assert manifest.is_file() and not receipt.exists()
        assert NAME not in skill_starter.read_marker(drive).get("defaults_offered", [])
    prior = manifest.stat().st_ino if manifest.exists() else None
    if fault == "unreadable_marker":
        path.unlink()
        skill_starter.write_marker(drive, state="upgrade")
    boot(drive, repo)
    assert receipt.is_file() and (prior is None or manifest.stat().st_ino == prior)


@pytest.mark.parametrize("withdrawal", ["interrupted_note", "legacy_tombstone", "refused_write"])
def test_ordinary_pending_builtin_obeys_owner_uninstall(profile, startup, monkeypatch, withdrawal):
    drive, repo, target = profile
    other = "another_default"
    bundle(repo, NAME, other)
    source = drive.parent / "offline"
    sources(drive, local(source))
    assert skill_starter.after_onboarding(drive, [ITEM, f"builtin/{other}"], repo_dir=repo) == "scheduled"
    path = skill_starter.marker_path(drive)
    before = path.read_bytes()
    assert skill_starter.read_marker(drive)["results"][ITEM]["code"] == "source_unread"
    assert skill_source_install.install_item(drive, ITEM, rows=[BUILTIN], repo_dir=repo)["ok"]

    def fail(*_a, **_kw):
        raise OSError("fixture: starter marker write interrupted")

    if withdrawal == "refused_write":
        with monkeypatch.context() as patch:
            patch.setattr(skill_starter, "_publish_marker", fail)
            with pytest.raises(skill_source_install.SkillInstallError, match="could not be withdrawn"):
                skill_source_install.uninstall_installed(drive, NAME)
        assert target.is_dir() and path.read_bytes() == before
    with monkeypatch.context() as patch:
        if withdrawal == "interrupted_note":
            patch.setattr(skill_starter, "update_marker", fail)  # after physical removal; pre-removal write succeeded
        assert skill_source_install.uninstall_installed(drive, NAME)["ok"]
    assert not target.exists()
    if withdrawal == "legacy_tombstone":
        path.write_bytes(before)  # equivalent to a pre-fix uninstall leaving only the durable tombstone
    source.mkdir()
    assert startup() == "retrying"
    result = skill_starter.read_marker(drive)["results"]
    assert result[ITEM]["code"] == "owner_uninstalled" and not target.exists()
    assert result[f"builtin/{other}"]["status"] == "installed" and (target.parent / other).is_dir()
    assert skill_source_install.install_item(drive, ITEM, rows=[BUILTIN], repo_dir=repo)["ok"] and target.is_dir()


@pytest.mark.parametrize("consumer", ["upgrade", "starter", "reset"])
def test_builtin_rename_unavailable_uses_only_supported_platform_fallback(profile, monkeypatch, consumer):
    drive, repo, target = profile
    sources(drive)
    monkeypatch.setattr(skill_source_install, "accept_and_turn_on", lambda *_a, **_kw: {})
    monkeypatch.setattr(skill_source_install, "run_in_lane", lambda _d, _kind, _item, run, **_kw: run())

    def unsupported(_staged, _dest):
        raise OSError(errno.EINVAL, "fixture: no native exclusive rename")

    monkeypatch.setattr(platform_file_rename, "rename_exclusive", unsupported)
    if consumer == "reset":
        _finish_reset(drive)
        skill_starter.write_marker(drive, state="pending", origin="onboarding", requested=[ITEM])
    if consumer == "upgrade":
        skill_starter.write_marker(drive, state="upgrade")
        boot(drive, repo)
    else:
        marker = skill_starter.run_starter(drive, [ITEM], origin="onboarding", repo_dir=repo)
        assert marker["results"][ITEM]["status"] == ("pending" if os.name == "nt" else "installed")
    assert target.is_dir() is (os.name != "nt")
    record = skill_install_record.read_install_record(drive, NAME)
    assert (record is not None) is (os.name != "nt")


@pytest.mark.skipif(os.name == "nt", reason="the exclusive mkdir fallback exists on POSIX only")
@pytest.mark.parametrize("fault", ["preexisting_empty", "claim_gained_payload", "claim_replaced", "rename_failed"])
def test_builtin_fallback_never_cleans_up_someone_elses_directory(profile, monkeypatch, caplog, fault):
    drive, repo, target = profile
    sources(drive)
    skill_starter.write_marker(drive, state="upgrade")
    state = skill_loader.skill_state_dir(drive, NAME)
    marker = state / "enabled.json"
    skill_loader.save_enabled(drive, NAME, False, actor="owner_ui")
    before = marker.read_bytes()
    rename = Path.rename

    def unavailable(staged, dest):
        assert staged.is_dir() and dest == target
        if fault == "preexisting_empty":
            target.mkdir()  # after the final inventory check, before the exclusive mkdir
        raise OSError(errno.EINVAL, "fixture: no native exclusive rename")

    def fail(staged, dest):
        assert dest == target and target.is_dir()
        if fault == "claim_gained_payload":
            (target / "draft.txt").write_text("private owner draft", encoding="utf-8")
        elif fault == "claim_replaced":
            rename(target, target.with_name(".old-claim"))  # keep the first inode reserved, then replace it
            target.mkdir()
        raise OSError(errno.EACCES, "fixture: publication failed")

    with monkeypatch.context() as patch:
        patch.setattr(platform_file_rename, "rename_exclusive", unavailable)
        patch.setattr(Path, "rename", fail)
        boot(drive, repo)
    assert marker.read_bytes() == before and skill_install_record.read_install_record(drive, NAME) is None
    assert NAME not in skill_starter.read_marker(drive).get("defaults_offered", [])
    assert target.is_dir() is (fault != "rename_failed")
    if fault == "claim_gained_payload":
        assert (target / "draft.txt").read_text(encoding="utf-8") == "private owner draft"
    if fault in {"preexisting_empty", "claim_replaced"}:
        boot(drive, repo)  # a hard stop can leave the very same shape, but never gives it our ownership
        assert target.is_dir() and not list(target.iterdir())
        assert NAME not in skill_starter.read_marker(drive).get("defaults_offered", [])
        assert "empty folder" in caplog.text


@pytest.mark.parametrize("fault", ["backup", "state", "trust_changed"])
def test_builtin_publication_uses_current_trust_and_leaves_unreadable_state(profile, monkeypatch, fault):
    drive, repo, target = profile
    sources(drive)
    skill_starter.write_marker(drive, state="upgrade")
    root = skill_loader.skill_state_dir(drive, NAME)
    file = root / ("update_backup.json" if fault == "backup" else "install.json")
    if fault in {"backup", "state"}:
        file.mkdir()  # a present record which cannot be read as a file
    copytree = skill_builtin.shutil.copytree

    def after_check(src, dst, *args, **kwargs):
        result = copytree(src, dst, *args, **kwargs)
        if fault == "trust_changed":
            sources(drive, raw=json.dumps([{**BUILTIN, "trust": "review"}]))
        return result

    monkeypatch.setattr(skill_builtin.shutil, "copytree", after_check)
    boot(drive, repo)
    if fault == "trust_changed":
        assert skill_install_record.read_install_record(drive, NAME)["basis"] == "review"
    else:
        assert file.is_dir() and not target.exists()


@pytest.mark.parametrize("reset", [False, True], ids=["first-setup", "after-reset"])
@pytest.mark.parametrize("trust", ["review", "trusted"])
def test_selected_builtin_source_owns_every_record_and_grant(profile, monkeypatch, reset, trust):
    from ouroboros import skill_dependencies, skill_lifecycle_actions, skill_review

    drive, repo, target = profile
    seed = write_skill(repo / "skills", NAME, extra="scripts: [run.py]\nenv_from_settings: [OPENROUTER_API_KEY]\n")
    manifest = seed / "SKILL.md"
    manifest.write_text(manifest.read_text(encoding="utf-8").replace("type: instruction", "type: script"), encoding="utf-8")
    (seed / "run.py").write_text("# not run\n", encoding="utf-8")
    chosen = {**DISTRIBUTION, "trust": trust}
    opposite = "trusted" if trust == "review" else "review"
    settings = {"OUROBOROS_SKILL_SOURCES": json.dumps([{**BUILTIN, "trust": opposite}, chosen]),
                "OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS": "true"}
    ids = [DISTRIBUTION_ITEM]
    reset_id = ""
    if reset:
        reset_id = _finish_reset(drive)
        settings[skill_starter.RESET_SELECTION_SETTING] = skill_starter.reset_selection_for_completion(
            drive, {}, ids, settings=settings, shown={DISTRIBUTION_ITEM: skill_sources.source_token(chosen)})
        settings["OUROBOROS_ONBOARDING_COMPLETED_AT"] = "fixture"
    (drive / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
    monkeypatch.setattr(skill_starter, "schedule_starter", skill_starter.run_starter)
    monkeypatch.setattr(skill_source_install, "run_in_lane", lambda _d, _kind, _item, run, **_kw: run())
    monkeypatch.setattr(skill_review, "run_acceptance_preflight", lambda *_: {"ok": True})
    monkeypatch.setattr(skill_dependencies, "ensure_skill_dependencies", lambda *_: ("not_required", ""))
    monkeypatch.setattr(skill_lifecycle_actions, "reconcile_turn_on_when_ready", lambda *_a, **_kw: {"action": "enabled"})
    reviews, writes = [], []
    write = skill_install_record.write_install_record

    def observe(root, name, record):
        written = write(root, name, record)
        writes.append((written["source"]["id"], written["basis"]))
        return written

    monkeypatch.setattr(skill_install_record, "write_install_record", observe)
    monkeypatch.setattr(skill_source_install, "write_install_record", observe)
    monkeypatch.setattr(skill_source_install, "start_review", lambda _d, name, **_kw: reviews.append(name))
    monkeypatch.setattr(skill_starter, "_review_recorded", lambda *_: True)
    assert skill_starter.after_onboarding(drive, ids, repo_dir=repo, reset_settings=settings) == "scheduled"
    marker = skill_starter.read_marker(drive)
    record = skill_install_record.read_install_record(drive, NAME)
    assert marker["results"][DISTRIBUTION_ITEM] == {"status": "installed", "name": NAME, "basis": trust}
    assert record["source"]["id"] == chosen["id"] and record["basis"] == trust
    assert record.get("starter_reset_id", "") == reset_id and target.is_dir()
    assert writes == [(chosen["id"], trust)] * (1 if reset else 2)
    assert reviews == ([NAME] if trust == "review" else [])
    assert skill_loader.load_skill_grants(drive, NAME)["granted_keys"] == (
        [] if trust == "review" else ["OPENROUTER_API_KEY"])


def test_first_setup_keeps_builtin_choice_when_source_changes_before_worker(profile, startup, monkeypatch):
    from ouroboros import skill_source_catalog

    drive, repo, target = profile
    settings = {"OUROBOROS_SKILL_SOURCES": json.dumps([BUILTIN, {**DISTRIBUTION, "trust": "trusted"}]),
                "OUROBOROS_ONBOARDING_COMPLETED_AT": "fixture"}
    (drive / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
    ids = [DISTRIBUTION_ITEM]
    with monkeypatch.context() as patch:
        patch.setattr(skill_starter, "schedule_starter", lambda *_a, **_kw: None)
        assert skill_starter.after_onboarding(drive, ids, repo_dir=repo, reset_settings=settings) == "scheduled"
    queued = skill_starter.read_marker(drive)
    assert queued["state"] == "pending" and queued["requested"] == ids and queued["results"] == {}

    other = {"id": DISTRIBUTION["id"], "kind": "git", "trust": "trusted", "url": "https://example.invalid/"}
    sources(drive, other)
    monkeypatch.setattr(skill_source_catalog, "refresh_source", lambda *_: pytest.fail("not the ticked source"))
    reviews = []
    monkeypatch.setattr(skill_source_install, "start_review", lambda _d, name, **_kw: reviews.append(name))
    assert startup() == "retrying"
    pending = skill_starter.read_marker(drive)
    assert pending["state"] == "pending" and pending["results"][DISTRIBUTION_ITEM]["code"] == "source_unread"
    assert queued["selected_sources"] == {DISTRIBUTION["id"]: {"key": "builtin", "part": ""}}
    assert not target.exists() and skill_install_record.read_install_record(drive, NAME) is None and not reviews

    sources(drive, DISTRIBUTION)  # only the identity was fixed at Finish; current review trust applies
    assert startup() == "retrying"
    installed = skill_starter.read_marker(drive)
    assert installed["state"] == "done"
    assert installed["results"][DISTRIBUTION_ITEM] == {"status": "installed", "name": NAME, "basis": "review"}
    assert skill_install_record.read_install_record(drive, NAME)["source"]["id"] == DISTRIBUTION["id"]
    assert target.is_dir() and reviews == [NAME]


@pytest.mark.parametrize("reset", [False, True], ids=["first-setup", "after-reset"])
@pytest.mark.parametrize("change", ["removed", "changed-kind"])
def test_selected_builtin_source_disappearance_defers_publication_and_retry(profile, monkeypatch, reset, change):
    from ouroboros import skill_source_catalog

    drive, repo, target = profile
    ids = [DISTRIBUTION_ITEM]
    if reset:
        _finish_reset(drive)
        skill_starter.write_marker(drive, state="pending", origin="onboarding", requested=ids,
                                   selected_sources={DISTRIBUTION["id"]: {"key": "builtin", "part": ""}})
    sources(drive, DISTRIBUTION)
    monkeypatch.setattr(skill_source_install, "run_in_lane", lambda _d, _kind, _item, run, **_kw: run())
    monkeypatch.setattr(skill_source_install, "accept_and_turn_on", lambda *_a, **_kw: pytest.fail("trusted fallback"))
    monkeypatch.setattr(skill_source_catalog, "refresh_source", lambda *_: pytest.fail("not the ticked source"))
    reviews = []
    monkeypatch.setattr(skill_source_install, "start_review", lambda _d, name, **_kw: reviews.append(name))
    monkeypatch.setattr(skill_starter, "_review_recorded", lambda *_: True)
    copytree = skill_builtin.shutil.copytree

    def change_selection_after_copy(src, dst, *args, **kwargs):
        result = copytree(src, dst, *args, **kwargs)
        if Path(src).resolve() == (repo / "skills" / NAME).resolve():
            other = {"id": DISTRIBUTION["id"], "kind": "git", "trust": "trusted", "url": "https://example.invalid/"}
            sources(drive, *([other] if change == "changed-kind" else []))
        return result

    with monkeypatch.context() as patch:
        patch.setattr(skill_builtin.shutil, "copytree", change_selection_after_copy)
        attempted = skill_starter.run_starter(drive, ids, origin="onboarding", repo_dir=repo)
    stayed = skill_starter.run_starter(drive, ids, origin="onboarding", repo_dir=repo)
    for marker in (attempted, stayed):
        assert marker["state"] == "pending" and marker["results"][DISTRIBUTION_ITEM]["code"] == "source_unread"
    assert not target.exists() and skill_install_record.read_install_record(drive, NAME) is None
    assert not reviews
    sources(drive, DISTRIBUTION)
    recovered = skill_starter.run_starter(drive, ids, origin="onboarding", repo_dir=repo)
    assert recovered["results"][DISTRIBUTION_ITEM]["basis"] == "review" and target.is_dir() and reviews == [NAME]


@pytest.mark.parametrize("fault", ["unreadable-marker", "edited", "collision"])
def test_retired_builtin_drops_its_marker_only_on_a_settled_release(profile, bundle_receipt, monkeypatch, fault):
    drive, repo, target = profile
    sources(drive)
    assert skill_builtin.install_builtin_skill(NAME, drive_root=drive, seed_dir=repo / "skills")["ok"]
    skill_starter.write_marker(drive, state="upgrade")
    starter = skill_starter.marker_path(drive)
    seed = repo / "skills" / NAME
    (seed / "SKILL.md").unlink()
    seed.rmdir()
    receipt = drive / "state/native_seed.json"
    seed_marker = target / ".seed-origin"
    read = Path.read_text

    def temporarily_unreadable(path, *args, **kwargs):
        if path == starter:
            raise PermissionError("fixture: starter read failed")
        return read(path, *args, **kwargs)

    other = drive / "skills/external" / NAME
    if fault == "edited":
        write_skill(target.parent, NAME, body="owner's text")
    if fault == "collision":
        write_skill(other.parent, NAME, "2.0.0")
    if fault == "unreadable-marker":
        before = seed_marker.read_bytes()
        with monkeypatch.context() as patch:
            patch.setattr(Path, "read_text", temporarily_unreadable)
            boot(drive, repo)
        assert seed_marker.read_bytes() == before and not receipt.exists()
        assert skill_install_record.read_install_record(drive, NAME) is not None
    boot(drive, repo)
    assert receipt.is_file() and not seed_marker.exists()
    assert target.is_dir() is (fault != "unreadable-marker")
    assert other.is_dir() is (fault == "collision")
    if fault == "edited":
        assert "owner's text" in (target / "SKILL.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("scope", ["early-default", "frozen", "tombstone-only"])
def test_pending_custom_builtin_uninstall_keeps_other_source_namesake(profile, monkeypatch, scope):
    drive, repo, target = profile
    indexes = repo / "skills/builtin.json"
    indexes.write_text(json.dumps({"skills": [{"name": NAME, "recommended": True}]}), encoding="utf-8")
    folder = drive.parent / "other"
    folder.mkdir()
    sources(drive, raw=json.dumps([DISTRIBUTION, local(folder)]))
    unrelated = f"fixture-local/{NAME}"
    ids = [DISTRIBUTION_ITEM, unrelated]
    early = scope == "early-default"
    skill_starter.write_marker(drive, state="pending", origin="onboarding", resolve_default=early,
                               requested=[] if early else ids, defaults_offered=[])
    write_skill(target.parent, NAME)  # an unrecorded copy at the physical native target
    path = skill_starter.marker_path(drive)
    before = path.read_bytes()
    mark = skill_loader.skill_state_dir_path(drive, NAME) / "uninstalled.json"

    def interrupted(*_a, **_kw):
        raise OSError("fixture: interrupted before writing the tombstone")

    with monkeypatch.context() as patch:
        if scope == "tombstone-only":
            assert skill_source_install.uninstall_installed(drive, NAME, explicit=True)["ok"]
        else:
            patch.setattr(skill_uninstall_state, "write_uninstall_tombstone", interrupted)
            with pytest.raises(OSError, match="before writing the tombstone"):
                skill_source_install.uninstall_installed(drive, NAME, explicit=True)
    assert not target.exists()
    assert set(skill_starter.read_marker(drive)["withdrawn"]) == {DISTRIBUTION_ITEM}
    if scope == "tombstone-only":
        assert json.loads(mark.read_text(encoding="utf-8"))["source"] == "native"
        path.write_bytes(before)  # keep only the independently durable removal evidence
    else:
        assert not mark.exists()
    monkeypatch.setattr(skill_source_install, "run_in_lane", lambda _d, _kind, _item, run, **_kw: run())
    # Stub only the legitimate independent namesake; the built-in must still use its real in-lane reader.
    install = skill_source_install.install_item

    def install_other(root, item, **kwargs):
        if item == unrelated:
            return {"name": NAME, "basis": "review"}
        return install(root, item, **kwargs)

    monkeypatch.setattr(skill_source_install, "install_item", install_other)
    results = skill_starter.run_starter(drive, None if early else ids, origin="onboarding", repo_dir=repo)["results"]
    assert results[DISTRIBUTION_ITEM]["code"] == "owner_uninstalled" and not target.exists()
    if not early:
        assert results[unrelated]["status"] == "installed"


@pytest.mark.parametrize("moved", [False, True], ids=["before-move", "lost-result"])
def test_reset_builtin_rename_failure_keeps_only_unsettled_publication_evidence(profile, monkeypatch, moved):
    from ouroboros.marketplace import install

    drive, repo, target = profile
    reset_id = _finish_reset(drive)
    skill_starter.write_marker(drive, state="pending", origin="onboarding", requested=[ITEM])
    sources(drive)
    monkeypatch.setattr(skill_source_install, "run_in_lane", lambda _d, _kind, _item, run, **_kw: run())
    accepted = []
    monkeypatch.setattr(skill_source_install, "accept_and_turn_on", lambda _d, name, **_kw: accepted.append(name) or {})

    def publish(staged, dest):
        if moved:
            staged.rename(dest)
        raise OSError(errno.EINVAL if not moved else errno.EIO, "fixture: rename did not report success")

    with monkeypatch.context() as patch:
        patch.setattr(install, "publish_new_builtin_directory", publish)
        marker = skill_starter.run_starter(drive, [ITEM], origin="onboarding", repo_dir=repo)
    assert marker["results"][ITEM]["code"] == "landing_pending" and not accepted
    journal, pin = skill_install_record.starter_landing_paths(drive, target)
    assert target.exists() is journal.exists() is pin.exists() is moved
    if moved:
        claim = skill_install_record.published_starter_claim(drive, target)
        assert claim["record"]["starter_reset_id"] == reset_id
        monkeypatch.setattr(install, "publish_new_builtin_directory", lambda *_: pytest.fail("retry moved twice"))
    marker = skill_starter.run_starter(drive, [ITEM], origin="onboarding", repo_dir=repo)
    assert marker["results"][ITEM]["status"] == "installed" and target.exists() and accepted == [NAME]
    assert not (journal.exists() or pin.exists())


@pytest.mark.parametrize("fault", ["read-folder", "write-record"])
def test_an_unreadable_existing_upgrade_offer_does_not_hold_other_offers(profile, bundle_receipt, monkeypatch, fault):
    drive, repo, target = profile
    later = "z_later_offer"
    bundle(repo, NAME, later)
    sources(drive)
    skill_starter.write_marker(drive, state="upgrade")
    receipt = drive / "state/native_seed.json"
    if fault == "read-folder":
        target.mkdir(parents=True)
    else:
        assert skill_builtin.install_builtin_skill(NAME, drive_root=drive, seed_dir=repo / "skills")["ok"]
    listdir, write = Path.iterdir, skill_install_record.write_install_record

    def fail_list(path):
        if path == target:
            raise PermissionError("fixture: the existing target cannot be listed")
        return listdir(path)

    def fail_write(root, name, record):
        if name == NAME:
            raise OSError("fixture: the existing record cannot be updated")
        return write(root, name, record)

    with monkeypatch.context() as patch:
        if fault == "read-folder":
            patch.setattr(Path, "iterdir", fail_list)
        else:
            patch.setattr(skill_install_record, "write_install_record", fail_write)
        boot(drive, repo)
    assert (target.parent / later).is_dir() and not receipt.exists()
    assert skill_starter.read_marker(drive)["defaults_offered"] == [later]
    if fault == "read-folder":
        target.rmdir()
    boot(drive, repo)
    assert target.is_dir() and receipt.is_file()
    assert set(skill_starter.read_marker(drive)["defaults_offered"]) == {NAME, later}
