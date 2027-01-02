"""First Update observation in the current checkout. No historical interpreter or SQLite handles."""

import json
import shutil
import sqlite3

import pytest

from ouroboros import config, launch_roots, store, store_switch as switch, usage_store
from supervisor import git_ops, update_handoff as handoff
from tests import _update_handoff as profiles
from tests._workspace_git import stub_switch_target

case = profiles.case
_save = profiles._save
_STORES = profiles._STORES
_existing = profiles._existing
_before_dialogue = profiles._before_dialogue
_dialogue_export = profiles._dialogue_export
_rollback_intent = profiles._rollback_intent


def _rescue(c):
    folder = c.root / "archive/rescue/update"
    folder.mkdir(parents=True)
    reason = "ui_update_replace" if c.tx.get("strategy") == "replace" else "managed_update_pre_stash:" + c.tx["attempt_id"]
    _save(folder / "rescue_meta.json", dict(path=str(folder), target_branch=c.tx["pre_update_branch"], reason=reason))
    return folder


@pytest.mark.parametrize("phase", ["stashing_local_work", "marker_cleanup_retry", "pending_boot_smoke"])
def test_origin_check_is_independent_of_checkout_and_phase(case, phase, monkeypatch):
    c = case
    c.marker.unlink()
    before = profiles._snapshot(c)
    attempt = {"attempt_id": c.tx["attempt_id"]}
    binding = handoff.launch_binding(c.root, c.repo, attempt)
    assert profiles._snapshot(c) == before
    c.tx.update(phase=phase)
    if phase == "stashing_local_work":
        c.tx.update(stash_rescue_path=str(_rescue(c)))
    assert profiles._bound(c) == binding
    before = profiles._snapshot(c)
    with pytest.raises(profiles.ERROR):
        handoff.launch_binding(c.root, c.repo, attempt)
    monkeypatch.setattr(git_ops, "git_capture", lambda *a, **kw: pytest.fail("checked out Git"))
    for key in ("SETTINGS_PATH", "PID_FILE"):
        path = c.root.parent / f"other-{key}"
        monkeypatch.setenv("OUROBOROS_" + key, str(path))
        monkeypatch.setattr(config, key, path)
    assert handoff.require_origin(c.root, c.repo, c.tx) is None
    assert profiles._snapshot(c) == before
    with pytest.raises(ValueError, match="record changed"):
        handoff.require_origin(c.root, c.repo, dict(c.tx, phase="other"))
    _save(c.identity, dict(root=str(c.root), id="7" * 32, created_at=profiles.REQUEST))
    with pytest.raises(ValueError, match="did not start"):
        handoff.require_origin(c.root, c.repo, c.tx)


@pytest.mark.parametrize("fault", ["missing", "pending", "mismatch", "attempt", "unknown"])
def test_launch_requires_a_confirmed_admitted_generation(case, fault):
    c = case
    c.marker.unlink()
    attempt = {"attempt_id": c.tx["attempt_id"]}
    if fault == "missing":
        c.witness.unlink()
    elif fault == "attempt":
        attempt["attempt_id"] = "bad"
    elif fault == "unknown":
        _save(c.state, dict(c.primary, _recovery={"unconfirmed": ["initialization_id"]}))
    else:
        witness = json.loads(c.witness.read_bytes())
        witness.update({"phase": "pending"} if fault == "pending" else {"initialization_id": "7" * 32})
        _save(c.witness, witness)
    before = profiles._snapshot(c)
    with pytest.raises(profiles.ERROR):
        handoff.launch_binding(c.root, c.repo, attempt)
    assert profiles._snapshot(c) == before


def _select_profile(c, other, monkeypatch):
    for name in ("identity", "state", "witness", "receipt"):
        setattr(c, name, other / getattr(c, name).relative_to(c.root))
    c.root = other
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(other))
    monkeypatch.setattr(config, "DATA_DIR", other)
    monkeypatch.setitem(vars(git_ops), "DRIVE_ROOT", other)


@pytest.mark.parametrize("bound", [False, True])
@pytest.mark.parametrize("cloned", [False, True])
def test_same_checkout_reopened_on_another_profile(case, monkeypatch, bound, cloned):
    c = case
    if bound:
        profiles._bound(c)
    original = c.root
    witness = json.loads(c.witness.read_bytes())
    other = original.with_name("other")
    (other / "state").mkdir(parents=True)
    _select_profile(c, other, monkeypatch)
    _save(c.identity, dict(id="7" * 32, root=str(other), created_at=profiles.REQUEST,
                           copied_from=[str(original)] if cloned else []))
    if not cloned:
        witness["initialization_id"] = c.primary["initialization_id"] = "8" * 32
    _save(c.witness, witness)
    link = c.primary["managed_update_attempt"]
    _existing(c)  # Same last boot SHA and all three databases.
    if cloned:
        _save(c.state, dict(c.primary, managed_update_attempt=link))
    before = profiles._snapshot(c)
    with pytest.raises(ValueError, match="launch binding|did not start|link is missing"):
        handoff.observe(other, c.repo, c.tx)
    with pytest.raises(ValueError):
        handoff.require_origin(other, c.repo, c.tx)
    assert profiles._snapshot(c) == before


@pytest.mark.parametrize("lost", ["never", "before_boot", "after_observation"])
def test_own_update_after_copy_survives_missing_progress(case, lost):
    c = case
    _save(c.identity, dict(root=str(c.root), id="7" * 32, copied_from=[str(c.root.with_name("old"))],
                           created_at="2025-12-31T23:58:00+00:00"))
    profiles._bound(c, linked=lost == "never")
    # A local commit since the last start need not be reflected in the projection.
    c.primary["current_sha"] = profiles.STASH
    if lost == "before_boot":
        _existing(c)
    else:
        _save(c.state, c.primary)
    future = profiles._observe(c)
    first = future["rollback_observation"]
    assert first["origin"] == "boot_bound_update" and first["install_id"] == "7" * 32
    assert first["operation_id"] == (None if lost == "before_boot" else "2" * 32)
    if lost == "after_observation":
        del c.primary["managed_update_attempt"]
    _save(c.state, dict(c.primary, current_sha=c.tip))
    assert handoff.observe(c.root, c.repo, c.tx) == first
    tx = profiles._finish(c, future)
    # Even replacing state and witness together does not transfer this attempt after Reset.
    _save(c.state, dict(c.primary, initialization_id="5" * 32))
    _save(c.witness, dict(json.loads(c.witness.read_bytes()), initialization_id="5" * 32))
    with pytest.raises(ValueError, match="did not start"):
        handoff.verify(c.root, c.repo, tx)


@pytest.mark.parametrize("fault", ["attempt_id", "repo", "install_id", "initialization_id", "extra", "null",
                                   "bad_sha", "branch", "progress", "concluded", "unknown",
                                   "earlier_boot", "moved_head", "diverged"])
def test_launch_facts_cannot_fall_back_to_progress_or_override_a_conflict(case, fault):
    c = case
    binding = profiles._bound(c)
    if fault == "null":
        c.tx["launch_binding"] = None
    elif fault == "bad_sha":
        c.primary["current_sha"] = "bad"
    elif fault == "branch":
        c.primary["current_branch"] = "other"
    elif fault == "progress":
        del c.primary["managed_update_attempt"]["tx_attempt_id"]
    elif fault == "concluded":
        c.primary["managed_update_attempt"]["outcome"] = "applied"
    elif fault == "unknown":
        c.primary["_recovery"] = {"unconfirmed": ["managed_update_attempt"]}
    elif fault == "earlier_boot":
        c.tx["boot_attempts"] = 1
    elif fault == "moved_head":
        c.tip = profiles.MERGE
    elif fault == "diverged":
        c.ancestor = False
    else:
        binding[fault] = "other"
    _save(c.state, c.primary)
    _save(c.marker, c.tx)
    before = profiles._snapshot(c)
    with pytest.raises(ValueError):
        handoff.observe(c.root, c.repo, c.tx)
    assert profiles._snapshot(c) == before


def test_a_progress_link_cannot_replace_a_lost_launch_binding_on_repeat(case):
    c = case
    profiles._bound(c)
    future = profiles._observe(c)
    del c.tx["launch_binding"], future["launch_binding"]
    _save(c.marker, c.tx)
    with pytest.raises(ValueError, match="launch binding"):
        handoff.observe(c.root, c.repo, c.tx)
    with pytest.raises(ValueError, match="launch binding"):
        handoff.prepare(c.root, c.repo, future)


@pytest.mark.parametrize("replace", [False, True])
@pytest.mark.parametrize("missing", ["launch_binding", "progress_linked", "requested_at", "both"])
def test_the_previous_commit_requires_its_own_protocol_before_the_first_observation(case, replace, missing):
    c = case
    if replace:
        profiles._replace(c)
    profiles._bound(c)
    # Even a perfectly linked state and a marker shaped just like the old writer's cannot substitute.
    if missing == "both":
        del c.tx["launch_binding"], c.tx["progress_linked"]
    else:
        del c.tx[missing]
    _save(c.marker, c.tx)
    before = profiles._snapshot(c)
    for read in (handoff.require_origin, handoff.observe):
        with pytest.raises(ValueError):
            read(c.root, c.repo, c.tx)
    assert {sha for _, sha, files in c.reads if profiles.CONTROL in files} == {profiles.BASE}
    assert profiles._snapshot(c) == before


@pytest.mark.parametrize("fault", ["control", "unknown", "future", "no_writer", "io", "late_binding"])
def test_unverified_writer_never_falls_back_to_the_shape_of_the_marker(case, monkeypatch, fault):
    c = case
    if fault == "control":
        c.files[profiles.CONTROL] = None
    elif fault == "unknown":
        c.files[profiles.CONTROL] = b"# UPDATE_LAUNCH_BINDING = 1\n" + c.files[profiles.CONTROL]
    elif fault == "future":
        c.files[profiles.CONTROL] = b"UPDATE_LAUNCH_BINDING = 2\n" + c.files[profiles.CONTROL]
    elif fault == "no_writer":
        del c.files[profiles.PROGRESS]
    elif fault == "io":
        def unavailable(*_):
            raise switch.TargetReadError("missing local object")
        monkeypatch.setattr(handoff, "read_target_files", unavailable)
    else:
        old = c.files.copy()
        profiles._bound(c, linked=False)
        c.files = old
    for read in (handoff.require_origin, handoff.observe):
        with pytest.raises(profiles.ERROR):
            read(c.root, c.repo, c.tx)


@pytest.mark.parametrize("linked", [None, 0, 1, "false", []])
def test_only_a_boolean_can_report_the_link_write(case, linked):
    profiles._bound(case, linked=linked)
    with pytest.raises(ValueError, match="link confirmation"):
        handoff.require_origin(case.root, case.repo, case.tx)


@pytest.mark.parametrize("bound", [False, True])
def test_empty_resolver_submission_cannot_replace_a_required_link(case, bound):
    c = case
    profiles._resolver(c)
    c.tx["resolver_submitted_id"] = ""
    if bound:
        profiles._bound(c)
    _save(c.marker, c.tx)
    del c.primary["managed_update_attempt"]
    _save(c.state, c.primary)
    with pytest.raises(ValueError, match="link is missing"):
        handoff.require_origin(c.root, c.repo, c.tx)
    with pytest.raises(ValueError, match="link is missing"):
        handoff.observe(c.root, c.repo, c.tx)


@pytest.mark.parametrize("progress", ["absent", "begin", "old"])
@pytest.mark.parametrize("confirmed", [True, False])
def test_progress_loss_depends_on_the_original_write_confirmation(case, progress, confirmed):
    c = case
    profiles._bound(c, linked=confirmed)
    link = c.primary.pop("managed_update_attempt")
    if progress == "begin":
        c.primary["managed_update_attempt"] = {k: v for k, v in link.items() if k != "tx_attempt_id"}
        c.primary["managed_update_attempt"].update(active=True, stage="preparing", result="")
    elif progress == "old":
        c.primary["managed_update_attempt"] = dict(
            link, tx_attempt_id="0" * 12, operation_id="3" * 32, started_at="2025-12-30T12:00:00Z",
            base_sha=profiles.STASH, outcome="applied", concluded_by="boot")
    _save(c.state, c.primary)
    if confirmed:
        for read in (handoff.require_origin, handoff.observe):
            with pytest.raises(ValueError, match="Update link"):
                read(c.root, c.repo, c.tx)
        return
    handoff.require_origin(c.root, c.repo, c.tx)
    future = profiles._observe(c)
    first = future["rollback_observation"]
    assert first["origin"] == "boot_bound_update" and first["operation_id"] is None
    # _finish may still save the right attempt after link returned without confirmation.
    _save(c.state, dict(c.primary, managed_update_attempt=link))
    assert handoff.observe(c.root, c.repo, c.tx) == first
    _save(c.state, c.primary)
    handoff.require_origin(c.root, c.repo, c.tx)
    tx = profiles._finish(c, future)
    _save(c.state, dict(c.primary, managed_update_attempt={**link, "target_sha": profiles.STASH}))
    with pytest.raises(ValueError, match="different commits"):
        handoff.verify(c.root, c.repo, tx)


@pytest.mark.parametrize("patch", [
    None, {}, {"operation_id": "broken"}, {"tx_attempt_id": None}, {"generation": []},
    {"started_at": profiles.EXPORTED}, {"base_sha": profiles.MERGE}, {"outcome": "applied"},
    {"tx_attempt_id": "a" * 12}, {"started_at": "invalid", "tx_attempt_id": "a" * 12},
])
def test_unconfirmed_write_cannot_excuse_damage_or_a_conflicting_link(case, patch):
    c = case
    profiles._bound(c, linked=False)
    link = c.primary["managed_update_attempt"]
    _save(c.state, dict(c.primary, managed_update_attempt={**link, **patch} if patch else patch))
    for read in (handoff.require_origin, handoff.observe):
        with pytest.raises(ValueError):
            read(c.root, c.repo, c.tx)


def test_confirmed_link_must_survive_state_recovery_cleanup_and_offline_completion(case):
    c = case
    profiles._bound(c)
    future = profiles._observe(c)
    backup = c.root / launch_roots.STATE_COPIES[1]
    assert backup.read_bytes() == c.state.read_bytes()
    c.state.write_bytes(b"{")
    with pytest.raises(ValueError):  # leave ordinary recovery to the state owner
        handoff.require_origin(c.root, c.repo, c.tx)
    recovered = dict(json.loads(backup.read_bytes()), _recovery=dict(source="backup", unconfirmed=["owner_id"]))
    _save(c.state, recovered)
    handoff.require_origin(c.root, c.repo, c.tx)
    assert handoff.observe(c.root, c.repo, c.tx) == future["rollback_observation"]
    old = {k: v for k, v in recovered.items() if k != "managed_update_attempt"}
    _save(c.state, old)  # same install, same generation, old backup restored in place
    with pytest.raises(ValueError, match="link is missing"):
        handoff.prepare(c.root, c.repo, future)
    cleanup = dict(c.tx, phase="marker_cleanup_retry", gate_blocked_reason="finalize_intent_cleanup_failed")
    _save(c.marker, cleanup)
    with pytest.raises(ValueError, match="link is missing"):
        handoff.require_origin(c.root, c.repo, cleanup)
    downgraded = dict(cleanup, progress_linked=False)
    _save(c.marker, downgraded)
    with pytest.raises(ValueError, match="origin no longer matches"):
        handoff.require_origin(c.root, c.repo, downgraded)
    _save(c.marker, cleanup)
    _save(c.state, recovered)
    handoff.require_origin(c.root, c.repo, cleanup)
    _save(c.marker, c.tx)
    tx = profiles._finish(c, future)
    _save(c.state, old)
    with pytest.raises(ValueError, match="link is missing"):
        handoff.verify(c.root, c.repo, tx)


@pytest.mark.parametrize("field", ["keep_branch", "rescue_path"])
def test_replace_records_both_addresses_even_when_no_branch_was_needed(case, field):
    c = case
    profiles._replace(c)
    profiles._bound(c)
    del c.tx[field]
    _save(c.marker, c.tx)
    with pytest.raises(ValueError):
        handoff.require_origin(c.root, c.repo, c.tx)


@pytest.mark.parametrize("replace", [False, True])
def test_saved_local_work_survives_without_progress_only_at_the_original_address(case, replace):
    c = case
    if replace:
        profiles._replace(c)
    profiles._bound(c, linked=False)
    del c.primary["managed_update_attempt"]
    _save(c.state, c.primary)
    folder = _rescue(c)
    if replace:
        c.keep = profiles.BASE
        c.tx.update(keep_branch="keep-local", rescue_path=str(folder), pre_update_dirty_count=1)
    else:
        c.tx.update(stash_sha=profiles.STASH, local_work_carrier="stash", stash_rescue_path=str(folder))
    future = profiles._observe(c)
    if replace:
        c.keep = profiles.TARGET
        with pytest.raises(ValueError, match="preserved Replace branch"):
            handoff.require_origin(c.root, c.repo, c.tx)
        c.keep = profiles.BASE
    tx = profiles._finish(c, future)
    meta = folder / "rescue_meta.json"
    original = meta.read_bytes()
    _save(meta, dict(json.loads(original), reason="different-attempt"))
    with pytest.raises(ValueError, match="rescue metadata"):
        handoff.verify(c.root, c.repo, tx)
    meta.write_bytes(original)
    folder.rename(folder.with_name("moved"))
    with pytest.raises(profiles.ERROR):
        handoff.verify(c.root, c.repo, tx)


def test_without_a_launch_binding_the_link_is_still_needed_offline(case):
    c = case
    tx = profiles._finish(c, profiles._observe(c))
    _existing(c)
    before = profiles._snapshot(c)
    with pytest.raises(ValueError, match="link is missing"):
        handoff.verify(c.root, c.repo, tx)
    assert profiles._snapshot(c) == before


def test_linked_attempt_tolerates_a_stale_projection_but_not_a_new_install(case):
    c = case
    _save(c.state, dict(c.primary, current_sha=profiles.MERGE))
    future = profiles._observe(c)
    tx = profiles._finish(c, future)
    _save(c.identity, dict(root=str(c.root), id="6" * 32, created_at=profiles.OBSERVED))
    with pytest.raises(ValueError, match="predates"):
        handoff.verify(c.root, c.repo, tx)


def test_link_cannot_substitute_for_the_original_installation(case):
    c = case
    c.identity.unlink()
    before = profiles._snapshot(c)
    for read in (handoff.observe, handoff.require_origin):
        with pytest.raises(profiles.ERROR):
            read(c.root, c.repo, c.tx)
    assert profiles._snapshot(c) == before


def test_previous_writer_can_be_observed_before_the_install_record_exists(case, monkeypatch):
    c = case
    profiles._before_link(c, initialized=True)  # initialized, no databases and no persistent progress
    before = profiles._snapshot(c)
    with pytest.raises(ValueError, match="did not record the initiating profile"):
        handoff.require_origin(c.root, c.repo, c.tx)
    assert profiles._snapshot(c) == before
    future = profiles._observe(c)
    first = future["rollback_observation"]
    assert first["install_id"] is None and first["initialization_id"] == c.primary["initialization_id"]
    assert first["origin"] == "boot_before_import"
    assert not c.identity.exists() and first["diagnostic_only"] is True
    for invalid in (dict(copied_from=["original"]), dict(root=str(c.repo)), dict(created_at=profiles.REQUEST)):
        _save(c.identity, {**dict(root=str(c.root), id="9" * 32, created_at=profiles.EXPORTED), **invalid})
        with pytest.raises(ValueError):
            handoff.require_origin(c.root, c.repo, c.tx)
        with pytest.raises(ValueError):
            handoff.observe(c.root, c.repo, c.tx)
    profiles._install(c)
    assert handoff.observe(c.root, c.repo, c.tx) == first
    profiles._exported(c, monkeypatch, future)
    profiles._reject_unlinked(c, future, c.record)


@pytest.mark.parametrize("adopted", [False, True])
def test_matching_stores_cannot_replace_the_previous_writers_link(case, monkeypatch, adopted):
    c = case
    _existing(c)
    if adopted:
        _save(c.witness, dict(schema_version=1, origin="legacy_adopted", phase="complete",
                              initialization_id=c.primary["initialization_id"], legacy_source_sha256="5" * 64,
                              created_at=profiles.REQUEST, completed_at=profiles.REQUEST))
    original = handoff.offline.read_file

    def small(path):
        assert path not in {c.root / p for p in _STORES} and path.name != "projects.json"
        return original(path)

    monkeypatch.setattr(handoff.offline, "read_file", small)
    monkeypatch.setattr(store, "_read_header", lambda *_: pytest.fail("opened a database"))
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **kw: pytest.fail("opened SQLite"))
    before = profiles._snapshot(c)
    with pytest.raises(ValueError, match="link is missing"):
        handoff.observe(c.root, c.repo, c.tx)
    assert any(sha == profiles.BASE and profiles.PROGRESS in files for _, sha, files in c.reads)
    assert profiles._snapshot(c) == before


@pytest.mark.parametrize("fault", ["missing", "no_dates", "late", "pending", "future", "foreign", "other_base",
                                    "undated_replace"])
def test_storeless_writer_with_initialization_requires_the_completed_original_generation(case, fault):
    c = case
    profiles._before_link(c, initialized=True)
    if fault == "missing":
        c.witness.unlink()
    elif fault == "no_dates":
        _save(c.witness, dict(schema_version=1, phase="complete", origin="first_boot", initialization_id="1" * 32))
    elif fault == "late":
        _save(c.witness, dict(json.loads(c.witness.read_bytes()), completed_at=profiles.OBSERVED))
    elif fault == "other_base":
        c.files["ouroboros/store.py"] = b"# reader\n"
    elif fault == "undated_replace":
        profiles._replace(c)  # No link or requested_at to date this completed initialization against.
    else:
        patch = {"pending": dict(phase="pending"), "future": dict(next_format=True),
                 "foreign": dict(initialization_id="2" * 32)}[fault]
        _save(c.witness, {**json.loads(c.witness.read_bytes()), **patch})
    before = profiles._snapshot(c)
    with pytest.raises(profiles.ERROR):
        handoff.observe(c.root, c.repo, c.tx)
    assert profiles._snapshot(c) == before


@pytest.mark.parametrize("suffix", [".import-99-abcdef12", "-wal", "-shm"])
def test_partial_import_is_not_a_storeless_first_boot(case, suffix):
    c = case
    profiles._legacy_auto(c)
    _save(c.marker, c.tx)
    (c.root / "state" / ("current.sqlite" + suffix)).write_bytes(b"partial")
    with pytest.raises(profiles.ERROR):
        handoff.observe(c.root, c.repo, c.tx)


def test_begin_persisted_but_link_did_not(case):
    c = case
    link = c.primary["managed_update_attempt"]
    del link["tx_attempt_id"]
    link.update(stage="preparing", stage_started_at=profiles.REQUEST, active=True, result="", error="",
                restart_required=False, work_stop="none", generation_facts={"before": {}, "after": None})
    _save(c.state, c.primary)
    with pytest.raises(ValueError, match="saved Update link"):
        handoff.observe(c.root, c.repo, c.tx)


def test_adoption_cannot_swap_session_after_writing_the_id(case):
    c = case
    digest = profiles._legacy_auto(c)
    profiles._observe(c)
    profiles._adoption(c, digest, written=True)
    _save(c.state, {**json.loads(c.state.read_bytes()), "session_id": "another"})
    with pytest.raises(profiles.ERROR):
        handoff.observe(c.root, c.repo, c.tx)


def test_gate_keeps_the_blocked_resolver_and_phase(case):
    c = case
    profiles._resolver(c)
    c.tx.update(phase="gate_blocked", gate_blocked_from_phase="assisted_resolution",
                gate_blocked_at=profiles.OBSERVED, gate_blocked_reason="tests_failed")
    future = profiles._observe(c)
    for patch in (dict(gate_blocked_from_phase="committing_assisted"),
                  dict(original_root_task_id=c.tx["task_id"], task_id="update_assisted_merge_12345678")):
        _save(c.marker, {**c.tx, **patch})
        with pytest.raises(profiles.ERROR):
            handoff.prepare(c.root, c.repo, {**future, **patch})
    _save(c.marker, c.tx)
    profiles._finish(c, future)


@pytest.mark.parametrize("refused", [False, True])
def test_only_the_same_unconsumed_replace_can_be_observed(case, refused):
    c = case
    profiles._replace(c)
    c.tip = profiles.BASE
    path = c.root / switch.INTENT_REL
    if refused:
        c.status = (0, " M retained.txt", "")
        path = path.with_name(f"switch_intent.refused-{c.tx['attempt_id']}.json")
    intent = _replace_intent(c)
    for patch in (dict(attempt_id="a" * 12), dict(target_ref="other"), dict(next_format=True)):
        _save(path, {**intent, **patch})
        with pytest.raises(profiles.ERROR):
            handoff.observe(c.root, c.repo, c.tx)
    _save(path, intent)
    if refused:
        _save(c.receipt, dict(intent=intent, attempts=1, steps={}, export={},
                              abandonment=dict(status="completed", at=profiles.OBSERVED)))
    future = profiles._observe(c)
    assert handoff.observe(c.root, c.repo, c.tx) == future["rollback_observation"]
    c.status = (0, "", "")
    with pytest.raises(profiles.ERROR):
        handoff.prepare(c.root, c.repo, future)
    path.unlink()
    with pytest.raises(profiles.ERROR):
        handoff.prepare(c.root, c.repo, future)
    if not refused:
        c.tip = profiles.TARGET
        _save(c.receipt, _confirmation(intent, at=profiles.EXPORTED))
        tx = profiles._finish(c, future)
        _save(path, intent)
        with pytest.raises(profiles.ERROR):
            handoff.verify(c.root, c.repo, tx)


def test_later_git_intent_blocks_preparation_and_offline_completion(case):
    c = case
    future = profiles._observe(c)
    path = c.repo / ".git" / git_ops.UPDATE_INTENT_MARKER_NAME
    path.write_bytes(b"{")
    with pytest.raises(profiles.ERROR):
        handoff.prepare(c.root, c.repo, future)
    path.unlink()
    tx = profiles._finish(c, future)
    path.write_bytes(b"{}")
    with pytest.raises(profiles.ERROR):
        handoff.verify(c.root, c.repo, tx)


@pytest.mark.parametrize("bound", [False, True])
def test_an_independent_link_or_launch_identifies_the_profile_with_two_stores(case, bound):
    c = case
    if bound:
        profiles._bound(c, linked=False)
        del c.primary["managed_update_attempt"]
        _save(c.state, c.primary)
    for name in _STORES[:2]:
        (c.root / name).write_bytes(bytes(4096))
    _save(c.root / "state/migrations.json", {store.GENERATION_KEY: store.GENERATION})
    handoff.require_origin(c.root, c.repo, c.tx)
    future = profiles._observe(c)
    first = future["rollback_observation"]
    assert first["origin"] == ("boot_bound_update" if bound else "boot_linked_update")
    assert first["operation_id"] == (None if bound else c.primary["managed_update_attempt"]["operation_id"])
    assert "diagnostic_only" not in first
    handoff.require_origin(c.root, c.repo, c.tx)
    tx = profiles._finish(c, future)
    _save(c.identity, dict(json.loads(c.identity.read_bytes()), id="8" * 32))
    with pytest.raises(ValueError, match="did not start|observation no longer matches"):
        handoff.verify(c.root, c.repo, tx)


def test_completed_adoption_allows_restart_to_rotate_the_session(case, monkeypatch):
    c = case
    digest = profiles._legacy_auto(c)
    future = profiles._observe(c)
    profiles._adoption(c, digest, written=True, complete=True)
    _save(c.state, {**json.loads(c.state.read_bytes()), "session_id": "planned-restart"})
    assert handoff.observe(c.root, c.repo, c.tx) == future["rollback_observation"]
    profiles._exported(c, monkeypatch, future)
    profiles._reject_unlinked(c, future, c.record)


def test_resolver_can_reach_the_gate_after_the_early_observation(case):
    c = case
    profiles._resolver(c)
    observation = profiles._observe(c)["rollback_observation"]
    c.tx.update(phase="gate_blocked", gate_blocked_from_phase="assisted_resolution",
                gate_blocked_at=profiles.EXPORTED, gate_blocked_reason="tests_failed")
    _save(c.marker, c.tx)
    assert handoff.observe(c.root, c.repo, c.tx) == observation
    profiles._finish(c, dict(c.tx, phase="rollback_handoff", rollback_reason="tests_failed"))


@pytest.mark.parametrize("pair", [False, True])
def test_neither_of_two_identical_pre_link_profiles_can_claim_the_update(case, monkeypatch, pair):
    c = case
    if pair:
        _before_dialogue(c)
    else:
        profiles._before_link(c, initialized=True)
    original = c.root
    other = shutil.copytree(original, original.with_name("other"))
    # Neither observation has been saved. Both folders match the same open marker.
    for root in (original, other):
        _select_profile(c, root, monkeypatch)
        before = profiles._snapshot(c)
        row = handoff.observe(root, c.repo, c.tx)
        assert row["profile"] == str(root) and row["operation_id"] is None
        assert row["origin"] == ("boot_with_existing_stores" if pair else "boot_before_import")
        assert row["diagnostic_only"] is True
        with pytest.raises(ValueError, match="did not record the initiating profile"):
            handoff.require_origin(root, c.repo, c.tx)
        assert profiles._snapshot(c) == before


@pytest.mark.parametrize("value", [False, 1, "true", None])
def test_a_saved_diagnostic_requires_boolean_true_even_with_a_matching_digest(case, value):
    c = case
    _before_dialogue(c)
    row = profiles._observe(c)["rollback_observation"]
    row["diagnostic_only"] = value
    del row["binding_sha256"]
    row["binding_sha256"] = handoff._observation_digest(c.tx, row)
    _save(c.marker, c.tx)
    before = profiles._snapshot(c)
    with pytest.raises(ValueError, match="Invalid diagnostic observation"):
        handoff.observe(c.root, c.repo, c.tx)
    assert profiles._snapshot(c) == before


@pytest.mark.parametrize("adopted", [False, True])
def test_old_update_tracks_both_original_stores_through_the_dialogue_export(case, monkeypatch, adopted):
    c = case
    _before_dialogue(c)
    if adopted:
        witness = dict(json.loads(c.witness.read_bytes()), origin="legacy_adopted", legacy_source_sha256="a" * 64)
        _save(c.witness, witness)
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **kw: pytest.fail("opened SQLite"))
    monkeypatch.setattr(store, "_read_header", lambda *_: pytest.fail("opened a database"))
    future = profiles._observe(c)
    first = future["rollback_observation"]
    assert first["origin"] == "boot_with_existing_stores" and first["dialogue_absent_at_boot"] is True
    assert first["observed_at"] == profiles.OBSERVED and first["initialization_id"] == c.primary["initialization_id"]
    assert first["operation_id"] is first["operation_started_at"] is first["legacy_source_sha256"] is None
    assert first["install_id"] is None and not c.identity.exists() and first["diagnostic_only"] is True
    profiles._install(c)
    assert handoff.observe(c.root, c.repo, c.tx) == first
    with pytest.raises(ValueError, match="did not record the initiating profile"):
        handoff.prepare(c.root, c.repo, future)

    c.tx["boot_attempts"] = future["boot_attempts"] = 1
    _save(c.marker, c.tx)
    _save(c.state, dict(c.primary, current_sha=c.tip, session_id="restarted"))
    with pytest.raises(profiles.ERROR):
        handoff.observe(c.root, c.repo, c.tx)
    (c.root / "state/dialog.sqlite").write_bytes(bytes(4096))
    _save(c.root / "state/migrations.json", {store.GENERATION_KEY: 8, "observed_state_sha": c.tip})
    assert handoff.observe(c.root, c.repo, c.tx) == first
    with pytest.raises(ValueError, match="did not record the initiating profile"):
        handoff.prepare(c.root, c.repo, future)
    path = c.root / switch.INTENT_REL
    _save(path, _rollback_intent(c, future))
    assert handoff.observe(c.root, c.repo, c.tx) == first
    record = _dialogue_export(c, future)
    path.unlink()
    _save(c.receipt, record)
    profiles._reject_unlinked(c, future, record)
    assert "managed_update_attempt" not in json.loads(c.state.read_bytes())
    assert handoff.observe(c.root, c.repo, c.tx) == first
    usage = c.root / usage_store.STORE_REL
    usage.rename(usage.with_suffix(".saved"))
    usage.write_bytes(bytes(4096))
    with pytest.raises(ValueError, match="observation no longer matches"):
        handoff.observe(c.root, c.repo, c.tx)


@pytest.mark.parametrize("fault", [
    "current", "usage", "stamp", "later_stamp", "no_dates", "late", "no_witness", "different_generation",
    "already_migrated", "dialog.sqlite.import-99-abcdef12", "dialog.sqlite-wal", "dialog.sqlite-journal",
    "usage.sqlite.import-77-ff1234aa", "current.sqlite.exported-20260101T000001Z",
    "current_reader", "thread_reader", "no_money_reader", "no_facts_reader", "wrong_sha", "truncated", "float_stamp",
])
def test_two_files_are_not_enough_for_a_first_observation(case, monkeypatch, fault):
    c = case
    _before_dialogue(c)
    witness = json.loads(c.witness.read_bytes())
    if fault in ("current", "usage"):
        (c.root / "state" / (fault + ".sqlite")).unlink()
    elif fault == "truncated":
        (c.root / store.STORE_REL).write_bytes(b"torn")
    elif fault == "float_stamp":
        _save(c.root / "state/migrations.json", {store.GENERATION_KEY: float(store.GENERATION)})
    elif fault == "stamp":
        _save(c.root / "state/migrations.json", {store.GENERATION_KEY: 7})
    elif fault == "later_stamp":
        _save(c.root / "state/migrations.json", {store.GENERATION_KEY: 8, "observed_state_sha": c.tip})
    elif fault == "no_dates":
        _save(c.witness, {k: v for k, v in witness.items() if k not in ("created_at", "completed_at")})
    elif fault == "late":
        _save(c.witness, dict(witness, completed_at=profiles.OBSERVED))
    elif fault == "no_witness":
        c.witness.unlink()
    elif fault == "different_generation":
        _save(c.witness, dict(witness, initialization_id="8" * 32))
    elif fault == "already_migrated":
        (c.root / "state/dialog.sqlite").write_bytes(bytes(4096))
    elif fault.endswith("_reader"):
        readers = {"current_reader": {}, "thread_reader": {"ouroboros/dialogue_store.py": b"# old threads"},
                   "no_money_reader": {"ouroboros/dialogue_store.py": None, "ouroboros/usage_store.py": None},
                   "no_facts_reader": {"ouroboros/dialogue_store.py": None, "ouroboros/store.py": None}}
        stub_switch_target(monkeypatch, readers[fault])
    elif fault == "wrong_sha":
        _save(c.state, dict(c.primary, current_sha=c.tip))
    else:
        (c.root / "state" / fault).write_bytes(b"partial")
    before = profiles._snapshot(c)
    with pytest.raises(profiles.ERROR):
        handoff.observe(c.root, c.repo, c.tx)
    assert profiles._snapshot(c) == before


@pytest.mark.parametrize("fault", ["empty", "no_database", "no_threads", "no_flush", "old", "changed_reader"])
def test_an_older_chat_file_cannot_replace_the_new_dialogue_export(case, monkeypatch, fault):
    c = case
    _before_dialogue(c)
    future = profiles._observe(c)
    profiles._install(c)
    database = c.root / "state/dialog.sqlite"
    if fault != "no_database":
        database.write_bytes(bytes(4096))
    record = _dialogue_export(c, future)
    if fault in ("empty", "no_database"):
        record["steps"].update(dialogue={}, threads={})
        record["steps"]["dispatch_notices"] = {"rows": 0, "from": 0, "to": 0}
        if fault == "no_database":
            del record["steps"]["dispatch_notices"]
    elif fault == "no_threads":
        del record["steps"]["threads"]
    elif fault == "no_flush":
        del record["steps"]["dispatch_notices"]
    elif fault == "old":
        record["intent"]["requested_at"] = profiles.REQUEST
    else:
        stub_switch_target(monkeypatch)
    _save(c.receipt, record)
    # Check the publication itself so the independent origin refusal cannot mask a bad export.
    with pytest.raises(profiles.ERROR), handoff._reading():
        handoff._publication(c.root, c.repo, future, receipt=record, proof=None)


def _replace_intent(c):
    return dict(door="update_replace", reason="ui_update_apply", requested_at=profiles.REQUEST,
                attempt_id=c.tx["attempt_id"], target_sha=profiles.TARGET, target_ref=c.tx["target_ref"])


def _confirmation(intent, at="2026-01-01T00:00:00.900415+00:00"):
    needs = dict(facts=False, money=False, handles=False, dialogue=False, threads=True)
    sources = dict(status="nothing_to_export", target=switch.task_source_export.CURRENT,
                   packs=0, handles=0, bytes=0)
    steps = dict(threads={}, source_containers=sources)
    completed = "2026-01-01T00:00:01.400013+00:00" if at == profiles.EXPORTED else "2026-01-01T00:00:00.400013+00:00"
    return dict(intent=intent, attempts=1, steps=steps, retired={},
                export=dict(status="completed", needs=needs, completed_at=completed),
                switched=dict(ok=True, head=profiles.TARGET, message="replaced", at=at))


def _observed_replace(c):
    profiles._replace(c)
    _save(c.state, dict(c.primary, current_sha=c.tip))
    _save(c.receipt, _confirmation(_replace_intent(c)))
    return profiles._observe(c)


def test_confirmed_replace_survives_only_its_own_deferred_return(case, monkeypatch):
    c = case
    future = _observed_replace(c)
    first = future["rollback_observation"]
    assert first["landed_sha"] == profiles.TARGET and first["replace_receipt_sha256"]
    assert handoff.observe(c.root, c.repo, c.tx) == first
    c.tx["phase"] = "pending_boot_smoke"
    _save(c.marker, c.tx)
    # The same reader set as profiles._exported, including the independent bindings export.
    stub_switch_target(monkeypatch, {f"ouroboros/{module}.py": None for module in
                                     ("store", "usage_store", "dialogue_store", "evidence_packs", "task_source_store")})
    path = c.root / switch.INTENT_REL
    intent = _rollback_intent(c, future)
    _save(path, intent)
    assert handoff.observe(c.root, c.repo, c.tx) == first  # before the first overwrite
    started = switch._receipt(c.root, intent)
    assert started == {"intent": intent, "attempts": 0, "steps": {}, "export": {}}
    started["attempts"] += 1
    _save(c.receipt, started)
    assert handoff.observe(c.root, c.repo, c.tx) == first
    with pytest.raises(profiles.ERROR):
        handoff.prepare(c.root, c.repo, future, receipt=started)
    profiles._exported(c, monkeypatch, future)
    assert c.record["intent"] == intent
    started["steps"]["source_containers"] = c.record["steps"]["source_containers"]
    _save(c.receipt, started)
    assert handoff.observe(c.root, c.repo, c.tx) == first
    _save(c.receipt, dict(started, export=c.record["export"]))
    with pytest.raises(profiles.ERROR):  # the completed report lacks most of its steps
        handoff.observe(c.root, c.repo, c.tx)
    checkpoint = {key: value for key, value in c.record.items() if key not in ("switched", "retired")}
    _save(c.receipt, checkpoint)
    assert handoff.observe(c.root, c.repo, c.tx) == first
    with pytest.raises(profiles.ERROR):
        handoff.prepare(c.root, c.repo, future, receipt=checkpoint)
    path.unlink()
    _save(c.receipt, c.record)
    tx = profiles._finish(c, future, c.record)
    assert tx["rollback_observation"] == first
    assert tx["rollback_handoff"]["mode"] == "deferred"
    result = dict(ok=True, head=profiles.BASE, at=profiles.EXPORTED, message="returned")
    _save(c.receipt, dict(c.record, switched=result))
    handoff.verify(c.root, c.repo, tx)
    _save(c.receipt, dict(c.record, switched=result, attempts=2))
    with pytest.raises(profiles.ERROR):
        handoff.verify(c.root, c.repo, tx)


@pytest.mark.parametrize("fault", ["foreign", "late", "early", "failed", "message", "needs", "step", "unconfirmed"])
def test_only_the_confirmed_replace_is_remembered(case, fault):
    c = case
    profiles._replace(c)
    record = _confirmation(_replace_intent(c))
    if fault == "foreign":
        record["intent"]["attempt_id"] = "8" * 12
    elif fault == "late":
        record["switched"]["at"] = profiles.EXPORTED
    elif fault == "early":
        record["switched"]["at"] = profiles.REQUEST
    elif fault == "failed":
        record["switched"]["ok"] = False
    elif fault == "message":
        del record["switched"]["message"]
    elif fault == "needs":
        del record["export"]["needs"]
    elif fault == "step":
        del record["steps"]["threads"]
    else:
        record["switched"] = dict(status="unconfirmed", at=profiles.OBSERVED)
    _save(c.receipt, record)
    with pytest.raises(profiles.ERROR):
        handoff.observe(c.root, c.repo, c.tx)


@pytest.mark.parametrize("fault", ["attempt", "branch", "stale", "changed", "missing", "refused", "other_receipt"])
def test_pending_return_keeps_both_attempts_distinct(case, fault):
    c = case
    future = _observed_replace(c)
    intent = _rollback_intent(c, future)
    if fault == "attempt":
        intent["attempt_id"] = c.tx["attempt_id"]
    elif fault == "branch":
        intent["target_ref"] = "other"
    elif fault == "stale":
        intent["requested_at"] = profiles.REQUEST
    elif fault == "changed":
        _save(c.receipt, _confirmation(_replace_intent(c), at=profiles.OBSERVED))
    elif fault == "missing":
        c.receipt.unlink()
    elif fault == "refused":
        _save(c.root / "state" / f"switch_intent.refused-{c.tx['attempt_id']}.json", _replace_intent(c))
    else:
        _save(c.receipt, dict(intent=dict(intent, reason="another"), attempts=1, steps={}, export={}))
    _save(c.root / switch.INTENT_REL, intent)
    with pytest.raises(profiles.ERROR):
        handoff.observe(c.root, c.repo, c.tx)


@pytest.mark.parametrize("fault", ["intent", "publication", "pending", "refused", "proof", "outcome"])
def test_another_switch_or_partial_export_cannot_displace_the_replace_confirmation(case, monkeypatch, fault):
    c = case
    future = _observed_replace(c)
    profiles._exported(c, monkeypatch, future)
    if fault == "intent":
        c.record["intent"]["attempt_id"] = handoff.rollback_switch_attempt(dict(c.tx, attempt_id="0" * 12))
    elif fault == "publication":
        del c.record["steps"]["dialogue"]
    elif fault == "pending":
        _save(c.root / switch.INTENT_REL, c.record["intent"])
    elif fault == "refused":
        _save(c.root / "state" / f"switch_intent.refused-{c.tx['attempt_id']}.json", _replace_intent(c))
    elif fault == "proof":
        c.tx["rollback_observation"]["replace_receipt_sha256"] = "0" * 64
        _save(c.marker, c.tx)
    else:
        c.record["switched"] = dict(ok=True, head=profiles.BASE, message="later", at=profiles.EXPORTED)
    _save(c.receipt, c.record)
    before = profiles._snapshot(c)
    with pytest.raises(profiles.ERROR):
        handoff.prepare(c.root, c.repo, future, receipt=c.record)
    assert profiles._snapshot(c) == before


def test_a_pending_replace_does_not_become_a_persisted_confirmation_after_the_fact(case, monkeypatch):
    c = case
    profiles._replace(c)
    c.tip = profiles.BASE
    path = c.root / switch.INTENT_REL
    intent = _replace_intent(c)
    _save(path, intent)
    future = profiles._observe(c)
    first = future["rollback_observation"]
    assert first["landed_sha"] is None and "replace_receipt_sha256" not in first
    path.unlink()
    c.tip = profiles.TARGET
    _save(c.receipt, _confirmation(intent, at=profiles.EXPORTED))
    assert handoff.observe(c.root, c.repo, c.tx) == first
    profiles._exported(c, monkeypatch, future)
    c.record["intent"]["requested_at"] = profiles.EXPORTED
    _save(c.receipt, c.record)
    with pytest.raises(ValueError, match="Replace completion"):
        handoff.prepare(c.root, c.repo, future, receipt=c.record)


def test_confirmed_replace_can_reopen_after_its_rollback_export_was_refused(case):
    c = case
    future = _observed_replace(c)
    intent = _rollback_intent(c, future)
    _save(c.receipt, dict(intent=intent, attempts=1, steps={}, export={},
                          abandonment=dict(status="completed", at=profiles.EXPORTED)))
    refused = c.root / "state" / f"switch_intent.refused-{intent['attempt_id']}.json"
    _save(refused, intent)
    assert handoff.observe(c.root, c.repo, c.tx) == future["rollback_observation"]
    with pytest.raises(profiles.ERROR):
        handoff.prepare(c.root, c.repo, future)
    refused.rename(refused.with_name("switch_intent.reported-" + "a" * 32 + ".json"))
    assert handoff.observe(c.root, c.repo, c.tx) == future["rollback_observation"]


@pytest.mark.parametrize("outcome", ["applied", "rolled_back", "unknown"])
def test_a_concluded_update_identifies_its_owner_but_cannot_move_git_again(case, outcome):
    c = case
    link = c.primary["managed_update_attempt"]
    link.update(outcome=outcome, concluded_by="boot")
    _save(c.state, c.primary)
    cleanup = dict(c.tx, phase="marker_cleanup_retry", gate_blocked_reason="finalize_intent_cleanup_failed",
                   gate_blocked_from_phase="pending_boot_smoke")
    _save(c.marker, cleanup)
    before = profiles._snapshot(c)
    handoff.require_origin(c.root, c.repo, cleanup)
    assert profiles._snapshot(c) == before
    _save(c.marker, c.tx)
    with pytest.raises(ValueError, match="settled"):
        handoff.observe(c.root, c.repo, c.tx)
    link["tx_attempt_id"] = "9" * 12
    _save(c.state, c.primary)
    with pytest.raises(ValueError):
        handoff.require_origin(c.root, c.repo, c.tx)
