"""Activating a reviewed replacement: a failure after the swap, a restart between and after the two renames, the
same reference again at no review cost, a later change at the target, the replaced installation's receipt, the
owner's switch, missing grants, a worker leaving an extension for another type, and mixed forms."""

from __future__ import annotations

import errno
import json
import os
import stat
from pathlib import Path

import pytest

from ouroboros import (
    extension_loader,
    extension_reconcile_queue,
    platform_file_rename,
    presence_authority,
    skill_dependencies,
    tool_access,
)
from ouroboros import skill_candidate_activation as activation
from ouroboros.contracts.skill_payload_policy import skill_grant_receipts_path
from ouroboros.contracts.task_constraint import TaskConstraint
from ouroboros.marketplace.install import LIFECYCLE_SNAPSHOT_FILENAMES
from ouroboros.skill_grant_follow import (
    RECEIPTS_SCHEMA_VERSION,
    consent_of,
    installation_token,
    load_receipt,
    requested_skill_permissions,
    save_skill_grants,
)
from ouroboros.skill_loader import SkillReviewState, compute_content_hash, find_skill, save_enabled, save_review_state
from ouroboros.skill_source_install import SkillInstallError, settle_pending_updates_at_startup
from tests._extension_loader_shared import (
    _clear_loader_state,  # noqa: F401 (autoload fixture)
    _write_ext_skill,
    version_plugin,
)
from tests._skill_candidate_activation_shared import (
    NAME,
    SEATS,
    _Interrupted,
    _activate,
    _journal,
    _observe,
    _package,
    _receipt,
    _review,
    _unwind_during_landing,
    _world,  # noqa: F401 (pytest fixture registration)
)
from tests.test_extension_reconcile_queue import queue_supervisor as queue_supervisor


def _identity(path):
    info = os.lstat(path)
    return [info.st_dev, info.st_ino]


def _files(root):
    return {path.relative_to(root).as_posix(): path.read_bytes()
            for path in Path(root).rglob("*") if path.is_file() and "__pycache__" not in path.parts}


def _state(world):
    """The installed files, the lifecycle state bytes and the switch."""
    state = world.drive / "state" / "skills" / NAME
    names = (*LIFECYCLE_SNAPSHOT_FILENAMES, "enabled.json")
    return _files(world.live), {name: (state / name).read_bytes() if (state / name).is_file() else None
                                for name in names}


def _refusal(result, code):
    assert result.status == "error", result
    refusal = json.loads(result.text.removeprefix("⚠️ SKILL_UPDATE_REFUSED: "))
    assert refusal["ok"] is False and refusal["code"] == code, refusal
    return refusal


@pytest.mark.parametrize("cut", ["displace", "publish"])
def test_activation_refuses_unavailable_exclusive_rename_without_leaving_a_claim(world, monkeypatch, cut):
    ref = _review(world, monkeypatch)
    before, identity = _state(world), _identity(world.live)
    attempts = []
    exclusive, ordinary = platform_file_rename.rename_exclusive, Path.rename

    def landing_move(path, target):
        if cut == "displace":
            return path == world.live
        return target == world.live and path.parent.name != ".rollback"

    def unavailable(path, target):
        if landing_move(path, target):
            assert not target.exists()
            attempts.append(target)
            raise OSError(errno.ENOTSUP, "fixture: no native exclusive directory rename")
        return exclusive(path, target)

    def stop_in_legacy_claim(path, target):
        if landing_move(path, target):
            assert target.is_dir() and not list(target.iterdir())
            raise _Interrupted(f"legacy fallback left an unjournaled empty directory at {target.name}")
        return ordinary(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(platform_file_rename, "rename_exclusive", unavailable)
        patch.setattr(Path, "rename", stop_in_legacy_claim)
        with pytest.raises(SkillInstallError) as error:
            activation.activate_candidate(world.writer._ctx, world.drive, NAME, world.candidate, ref)
    assert len(attempts) == 1 and error.value.code == "activation_failed"
    assert error.value.payload()["restored"] is True
    assert _identity(world.live) == identity and _state(world) == before and _observe(world) == "v1"
    assert not activation.journal_path(world.drive, NAME).exists()
    assert not list((world.live.parent / ".rollback").iterdir())


def test_failure_after_the_swap_returns_the_installation_and_the_same_reference_lands_again(world, monkeypatch):
    ref = _review(world, monkeypatch)
    before, identity = _state(world), _identity(world.live)
    token = installation_token(world.drive, NAME, world.live)
    receipts = skill_grant_receipts_path(world.drive)
    receipts.write_text(json.dumps({"schema_version": RECEIPTS_SCHEMA_VERSION, "skills": {NAME: {
        "installation": {"bucket": "external", "directory": identity}, "keys": ["PROBE_KEY"], "via": "fixture",
        "digest": compute_content_hash(world.live, manifest_entry="plugin.py"),
        "recorded_at": "2026-12-18T00:00:00+00:00"}}}), encoding="utf-8")
    planted = receipts.read_bytes()
    assert load_receipt(world.drive, NAME)
    swapped, ensure = [], skill_dependencies.ensure_skill_dependencies

    def fail_after_swap(drive, loaded, **_kw):
        swapped.append(compute_content_hash(world.live, manifest_entry="plugin.py") == ref["content_hash"])
        return "failed", "injected after the swap"

    monkeypatch.setattr(skill_dependencies, "ensure_skill_dependencies", fail_after_swap)
    refusal = _refusal(_activate(world, ref), "activation_failed")
    assert swapped == [True] and refusal["restored"] is True and "injected after the swap" in refusal["error"]
    assert receipts.read_bytes() == planted  # the way back never touches the receipt document
    assert _state(world) == before and _identity(world.live) == identity
    assert installation_token(world.drive, NAME, world.live) == token and _observe(world) == "v1"
    assert not activation.journal_path(world.drive, NAME).exists()
    assert not list((world.live.parent / ".rollback").glob(f"{NAME}.rejected-*"))  # the exact release is not kept

    monkeypatch.setattr(skill_dependencies, "ensure_skill_dependencies", ensure)
    receipt = _receipt(_activate(world, ref))
    assert receipt["candidate_hash"] == ref["content_hash"] and receipt["record_id"] == ref["record_id"]
    assert _files(world.live) == _files(world.source) and _observe(world) == "v2"
    assert len(world.sent) == len(SEATS)  # no review was bought again
    previous = world.live.parent / ".rollback" / f"{NAME}.previous"
    assert receipt["previous_kept"] == str(previous) and _identity(previous) == identity
    assert receipt["old_grant_ended"] is True and not activation.journal_path(world.drive, NAME).exists()
    assert load_receipt(world.drive, NAME) == {}  # only the finished activation ends the replaced one's receipt


@pytest.mark.parametrize("moment", ["between_renames", "after_landing"])
def test_restart_returns_the_installation_by_its_journal_and_the_same_reference_lands_again(world, monkeypatch,
                                                                                            moment):
    ref = _review(world, monkeypatch)
    before, identity = _state(world), _identity(world.live)
    token = installation_token(world.drive, NAME, world.live)
    if moment == "between_renames":
        journal = _unwind_during_landing(world, ref, monkeypatch)
        assert not world.live.exists()
        assert _identity(journal["staged"]) == journal["staged_identity"]
    else:
        with monkeypatch.context() as patch:
            patch.setattr(activation, "_finish", lambda *_a, **_kw: {"ok": True})
            _receipt(_activate(world, ref))
        journal = _journal(world)
        assert _identity(world.live) == journal["staged_identity"]
    assert journal["phase"] == "landing"
    staged = Path(journal["staged"])
    settle_pending_updates_at_startup(world.drive)
    assert not activation.journal_path(world.drive, NAME).exists() and not staged.parent.parent.exists()
    assert _identity(world.live) == identity and installation_token(world.drive, NAME, world.live) == token
    assert _state(world) == before and _observe(world) == "v1"
    assert not list((world.live.parent / ".rollback").glob(f"{NAME}.rejected-*"))

    receipt = _receipt(_activate(world, ref))
    assert receipt["candidate_hash"] == ref["content_hash"] and _observe(world) == "v2"
    assert len(world.sent) == len(SEATS)


@pytest.mark.parametrize("restriction", ["read_only", "selected_skill", "presence", "payload_write"])
def test_recovery_checks_task_and_payload_authority_before_rollback(world, monkeypatch, restriction):
    ref = _review(world, monkeypatch)
    journal = _unwind_during_landing(world, ref, monkeypatch, before_first=restriction != "payload_write")
    ctx = world.writer._ctx
    if restriction == "read_only":
        ctx.task_constraint = TaskConstraint(mode="local_readonly_subagent")
    elif restriction == "selected_skill":
        ctx.task_constraint = TaskConstraint(skill_name=NAME, payload_root=f"skills/external/{NAME}")
    elif restriction == "presence":
        monkeypatch.setattr(presence_authority, "presence_ceiling_from_context", lambda _ctx: object())
    else:
        decide = tool_access.decide_tool_access

        def deny_payload_write(*, profile, root, operation):
            if root == "skill_payload" and operation == "write":
                return tool_access.ToolAccessDecision(False, reason="test policy denies payload write")
            return decide(profile=profile, root=root, operation=operation)

        monkeypatch.setattr(tool_access, "decide_tool_access", deny_payload_write)
    # The authority witness is the real caller policy; no rollback is executed in this refusal test.
    monkeypatch.setattr(activation, "_restore", lambda *_a, **_kw: pytest.fail("rollback ran before admission"))
    with pytest.raises(SkillInstallError) as error:
        activation.activate_candidate(ctx, world.drive, NAME, world.candidate, ref)
    assert error.value.code == "candidate_access" and _journal(world) == journal


def test_recovery_before_the_first_rename_keeps_the_later_grant(world, monkeypatch):
    ref = _review(world, monkeypatch)
    digest = compute_content_hash(world.live, manifest_entry="plugin.py")
    (world.drive / "state" / "skills" / NAME / "grants.json").unlink()  # fixture starts awaiting a grant
    before, identity = _state(world), _identity(world.live)
    _unwind_during_landing(world, ref, monkeypatch, before_first=True)

    save_skill_grants(world.drive, NAME, [], content_hash=digest, requested_keys=[],
                      granted_permissions=["tool"], requested_permissions=["tool"])
    later = _state(world)
    assert later[1]["grants.json"] != before[1]["grants.json"]
    activation.settle_activations_at_startup(world.drive)
    assert _identity(world.live) == identity and _state(world) == later
    assert _observe(world) == "v1" and not activation.journal_path(world.drive, NAME).exists()


@pytest.mark.parametrize("landed", [False, True])
def test_failed_rollback_rename_keeps_both_copies_for_the_authorized_retry(world, monkeypatch, landed):
    ref = _review(world, monkeypatch)
    previous, token = _identity(world.live), installation_token(world.drive, NAME, world.live)
    rename = platform_file_rename.rename_exclusive

    def fail_renames(path, target):
        if target == world.live and (not landed or path.parent.name == ".rollback"):
            raise OSError(errno.ENOTSUP, "fixture: no native exclusive directory rename")
        return rename(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(platform_file_rename, "rename_exclusive", fail_renames)
        if landed:
            patch.setattr(skill_dependencies, "ensure_skill_dependencies", lambda *_a, **_kw: ("failed", "injected"))
        assert _refusal(_activate(world, ref), "restore_failed")["restored"] is False
    journal = _journal(world)
    assert not world.live.exists() and _identity(journal["aside"]) == previous
    replacement = (world.live.parent / ".rollback" / f"{NAME}.rejected-{journal['id']}"
                   if landed else Path(journal["staged"]))
    assert _identity(replacement) == journal["staged_identity"]

    recheck = activation._recheck_floor

    def observe_before_retry(ctx, prepared):
        assert _identity(world.live) == previous and installation_token(world.drive, NAME, world.live) == token
        assert _observe(world) == "v1"
        recheck(ctx, prepared)

    monkeypatch.setattr(activation, "_recheck_floor", observe_before_retry)
    receipt = _receipt(_activate(world, ref))
    assert receipt["recovered"] == "restored_previous" and _observe(world) == "v2"
    assert len(world.sent) == len(SEATS) and _identity(receipt["previous_kept"]) == previous
    assert not activation.journal_path(world.drive, NAME).exists()


def test_recovery_does_not_return_the_previous_package_over_an_installation_in_another_bucket(world, monkeypatch):
    ref = _review(world, monkeypatch)
    # A stopped process leaves the staged directory present between the two renames.
    with monkeypatch.context() as patch:
        patch.setattr(activation, "_finish", lambda *_a, **_kw: {"ok": True})
        _receipt(_activate(world, ref))
    journal = _journal(world)
    staged = Path(journal["staged"])
    staged.parent.mkdir(parents=True, exist_ok=True)
    world.live.rename(staged)
    other = _package(world.drive / "skills" / "ouroboroshub", "v3")
    other_files, other_identity = _files(other), _identity(other)
    digest = compute_content_hash(other, manifest_entry="plugin.py")
    save_review_state(world.drive, NAME, SkillReviewState(status="clean", content_hash=digest))
    state = _state(world)

    settle_pending_updates_at_startup(world.drive)
    assert not world.live.exists() and not activation.journal_path(world.drive, NAME).exists()
    assert _identity(journal["aside"]) == journal["previous_identity"]
    assert (_files(other), _identity(other)) == (other_files, other_identity) and _state(world) == state


@pytest.mark.parametrize("change", ["another_folder", "removed", "empty_folder"])
def test_restart_never_replaces_or_returns_over_a_later_change(world, monkeypatch, tmp_path, change):
    ref = _review(world, monkeypatch)
    if change == "empty_folder":
        journal = _unwind_during_landing(world, ref, monkeypatch)
        assert not world.live.exists()
        world.live.mkdir()  # a folder created by a later writer; being empty gives us no custody
    else:
        monkeypatch.setattr(activation, "_finish", lambda *_a, **_kw: {"ok": True})
        _receipt(_activate(world, ref))
        journal = _journal(world)
        os.rename(world.live, tmp_path / "landed-elsewhere")  # kept, so its identity cannot be reused here
    if change == "another_folder":
        occupant = _package(tmp_path / "later", "v3")
        os.rename(occupant, world.live)
    if change != "removed":
        expected = _identity(world.live), _files(world.live)
    extension_loader.unload_extension(NAME)

    settle_pending_updates_at_startup(world.drive)
    assert not activation.journal_path(world.drive, NAME).exists()
    if change == "removed":
        assert not world.live.exists()
    else:
        assert (_identity(world.live), _files(world.live)) == expected
    assert _identity(journal["aside"]) == journal["previous_identity"]  # the earlier copy stays in .rollback


@pytest.mark.parametrize("change", ["empty_directory", pytest.param("mode", marks=pytest.mark.skipif(
    os.name == "nt", reason="Windows does not expose the POSIX executable mode"))])
def test_rollback_keeps_landed_layout_changes_even_when_the_release_digest_matches(world, monkeypatch, change):
    ref = _review(world, monkeypatch)
    monkeypatch.setattr(activation, "_finish", lambda *_a, **_kw: {"ok": True})  # landing is not yet settled
    _receipt(_activate(world, ref))
    journal = _journal(world)
    plugin = world.live / "plugin.py"
    if change == "mode":
        plugin.chmod(stat.S_IMODE(plugin.stat().st_mode) | stat.S_IXUSR)
    else:
        (world.live / "local-empty").mkdir()
    assert compute_content_hash(world.live, manifest_entry="plugin.py") == ref["content_hash"]

    settle_pending_updates_at_startup(world.drive)
    kept = world.live.parent / ".rollback" / f"{NAME}.rejected-{journal['id']}"
    assert _observe(world) == "v1" and _identity(kept) == journal["staged_identity"]
    if change == "mode":
        assert (kept / "plugin.py").stat().st_mode & stat.S_IXUSR
    else:
        assert (kept / "local-empty").is_dir()


def test_a_finished_activation_settles_after_restart_ending_only_the_replaced_installation(world, monkeypatch):
    ref = _review(world, monkeypatch)
    previous = _identity(world.live)
    complete = activation._complete
    monkeypatch.setattr(activation, "_complete", lambda *_a, **_kw: (False, ""))  # the process ends after "done"
    receipt = _receipt(_activate(world, ref))
    assert receipt["old_grant_ended"] is False and receipt["previous_kept"] == "" and _observe(world) == "v2"
    journal = _journal(world)
    assert journal["phase"] == "done"
    later = installation_token(world.drive, NAME, world.live)
    skill_grant_receipts_path(world.drive).write_text(json.dumps({
        "schema_version": RECEIPTS_SCHEMA_VERSION,
        "skills": {NAME: {"installation": {"bucket": "external", "directory": previous}, "digest": journal["base_hash"],
                          "keys": ["PROBE_KEY"], "via": "fixture", "recorded_at": "2026-12-18T00:00:00+00:00"}},
        "consents": {NAME: {"digest": ref["content_hash"], "installation": later, "enable": False,
                            "recorded_at": "2026-12-18T00:00:01+00:00", "keys": ["PROBE_KEY"],
                            "decisions": [{"decision_id": "decision-1", "request_id": "request-1"}]}},
    }), encoding="utf-8")
    assert load_receipt(world.drive, NAME) and consent_of(world.drive, NAME)
    monkeypatch.setattr(activation, "_complete", complete)

    activation.settle_activations_at_startup(world.drive)  # the startup step alone: consent recovery runs after it
    assert not activation.journal_path(world.drive, NAME).exists()
    assert load_receipt(world.drive, NAME) == {}  # the replaced installation's receipt ended
    assert consent_of(world.drive, NAME)["installation"] == later  # the allow waiting for these files stays
    assert _identity(world.live.parent / ".rollback" / f"{NAME}.previous") == previous and _observe(world) == "v2"


def test_the_owner_off_stays_and_is_reported(world, monkeypatch):
    ref = _review(world, monkeypatch)
    save_enabled(world.drive, NAME, False, actor="owner_ui")
    extension_loader.unload_extension(NAME)
    switch = (world.drive / "state" / "skills" / NAME / "enabled.json").read_bytes()
    receipt = _receipt(_activate(world, ref))
    assert receipt["activation"] == "installed_disabled" and receipt["enabled"] is False
    assert (world.drive / "state" / "skills" / NAME / "enabled.json").read_bytes() == switch
    assert _files(world.live) == _files(world.source) and _observe(world) is None


@pytest.mark.parametrize("case", ["owned_gap", "lost_stage", "malformed", "required", "pinned", "agent"])
def test_owner_off_in_interrupted_rename_gap(world, monkeypatch, tmp_path, case):
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros.gateway.extensions import api_skill_toggle
    from ouroboros.skill_lifecycle_actions import run_skill_action

    ref = _review(world, monkeypatch)
    # An incumbent can still exist in the receiving process after another process unloaded and renamed the payload.
    with monkeypatch.context() as other_process:
        other_process.setattr(extension_loader, "unload_extension", lambda _name: True)
        journal = _unwind_during_landing(world, ref, monkeypatch)
    assert not world.live.exists() and extension_loader.get_tool(world.surface) is not None

    path = activation.journal_path(world.drive, NAME)
    switch = world.drive / "state" / "skills" / NAME / "enabled.json"
    body = {"enabled": False}
    if case == "lost_stage":
        Path(journal["staged"]).rename(tmp_path / "displaced-stage")
    elif case == "malformed":
        path.write_text("{", encoding="utf-8")
    elif case == "pinned":
        body["expected_content_hash"] = journal["base_hash"]
    before = path.read_bytes(), switch.read_bytes(), _files(journal["aside"])

    app = Starlette(routes=[Route("/api/skills/{skill}/toggle", api_skill_toggle, methods=["POST"])])
    app.state.drive_root = world.drive
    app.state.repo_dir = world.writer._ctx.repo_dir
    if case == "required":
        from ouroboros import deployment_policy

        policy = tmp_path / "policy.json"
        policy.write_text(json.dumps({"version": 1, "extensions": {"when_unmet": "hold", "required": [{
            "name": NAME, "path": str(world.live), "content_hash": journal["base_hash"],
        }]}}), encoding="utf-8")
        with monkeypatch.context() as managed:
            managed.setenv(deployment_policy.POLICY_ENV, str(policy))
            deployment_policy.reset_for_tests()
            try:
                response = TestClient(app).post(f"/api/skills/{NAME}/toggle", json=body)
            finally:
                deployment_policy.reset_for_tests()
        assert (response.status_code, response.json()["code"]) == (403, "managed_by_deployment"), response.text
    elif case == "agent":
        result = run_skill_action(world.writer._ctx, NAME, "disable", repo_path="")
        assert (result["status_code"], result["code"]) == (404, "not_found"), result
    else:
        response = TestClient(app).post(f"/api/skills/{NAME}/toggle", json=body)
        if case == "owned_gap":
            assert response.status_code == 200, response.text
            assert response.json()["enabled"] is False and response.json()["extension_action"] == "extension_unloaded"
        else:
            assert (response.status_code, response.json()["code"]) == (404, "not_found"), response.text

    assert (path.read_bytes(), _files(journal["aside"])) == (before[0], before[2])
    assert not world.live.exists()
    if case != "owned_gap":
        assert switch.read_bytes() == before[1] and extension_loader.get_tool(world.surface) is not None
        return

    assert json.loads(switch.read_bytes())["actor"] == "owner_ui" and switch.read_bytes() != before[1]
    assert extension_loader.get_tool(world.surface) is None
    settle_pending_updates_at_startup(world.drive)
    assert _identity(world.live) == journal["previous_identity"] and not path.exists()
    assert find_skill(world.drive, NAME).enabled is False and _observe(world) is None


def test_missing_grants_leave_the_new_files_installed_and_waiting(world, monkeypatch):
    _write_ext_skill(world.source.parent, NAME, plugin_body=version_plugin("v2"), permissions=["tool", "inject_chat"],
                     extra_frontmatter='plugin_api: "2.7"\n')  # a permission the replaced files never held
    monkeypatch.setenv("OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS", "false")
    ref = _review(world, monkeypatch)
    receipt = _receipt(_activate(world, ref))
    assert receipt["activation"] == "installed_awaiting_grants" and receipt["enabled"] is True
    assert _files(world.live) == _files(world.source) and _observe(world) is None
    assert not activation.journal_path(world.drive, NAME).exists()


def test_a_worker_asks_the_server_to_follow_when_an_extension_gives_way_to_another_type(world, monkeypatch):
    from ouroboros.extension_companion import is_server_process

    assert not is_server_process(), "An earlier test left pytest acting as the server"
    for path in world.source.iterdir():
        path.unlink()
    (world.source / "SKILL.md").write_text(
        f"---\nname: {NAME}\ndescription: Instructions only.\nversion: 0.2.0\ntype: instruction\n---\nRead notes.\n",
        encoding="utf-8")
    ref = _review(world, monkeypatch)
    asked, request = [], extension_reconcile_queue.request_extension_reconcile

    def record(drive_root, skill_name, **kwargs):
        asked.append(skill_name)
        return request(drive_root, skill_name, **kwargs)

    monkeypatch.setattr(extension_reconcile_queue, "request_extension_reconcile", record)
    receipt = _receipt(_activate(world, ref))
    assert NAME in asked and receipt["extension_server_reconcile"] == "requested"
    assert receipt["activation"] == "server_reconciliation_requested" and _observe(world) is None


@pytest.mark.parametrize("change", ["empty_directory", "after_preflight", pytest.param("mode", marks=pytest.mark.skipif(
    os.name == "nt", reason="Windows does not expose the POSIX executable mode"))])
def test_installed_layout_drift_refuses_before_unloading(world, monkeypatch, change):
    resources = world.live / "resources"
    resources.mkdir()
    plugin = world.live / "plugin.py"
    base = compute_content_hash(world.live, manifest_entry="plugin.py")
    token, identity = installation_token(world.drive, NAME, world.live), _identity(world.live)
    ref = _review(world, monkeypatch)

    def change_base_layout():
        if change == "mode":
            plugin.chmod(stat.S_IMODE(plugin.stat().st_mode) ^ stat.S_IXUSR)
        else:
            (resources / "empty").mkdir()
        assert compute_content_hash(world.live, manifest_entry="plugin.py") == base
        assert installation_token(world.drive, NAME, world.live) == token

    if change == "after_preflight":
        recheck = activation._recheck_floor

        def edit_after_preflight(ctx, prepared):
            recheck(ctx, prepared)
            change_base_layout()

        monkeypatch.setattr(activation, "_recheck_floor", edit_after_preflight)
    else:
        change_base_layout()

    before, unload, calls = _state(world), extension_loader.unload_extension, []

    def observe_unload(name):
        calls.append(name)
        return unload(name)

    with monkeypatch.context() as patch:
        patch.setattr(extension_loader, "unload_extension", observe_unload)
        result = _activate(world, ref)
    assert not calls, result
    _refusal(result, "candidate_installed_changed")
    assert _identity(world.live) == identity and _state(world) == before and _observe(world) == "v1"
    assert not activation.journal_path(world.drive, NAME).exists() and len(world.sent) == len(SEATS)


@pytest.mark.parametrize("change, code", [
    ("owner_edit", "candidate_installed_changed"), ("other_inode", "candidate_installed_changed"),
    ("base_layout", "candidate_installed_changed"), ("stage_layout", "candidate_changed"),
])
def test_post_unload_proof_returns_the_displaced_folder_and_keeps_edits(world, monkeypatch, tmp_path, change, code):
    from ouroboros.skill_acceptance import record_owner_edit

    ref = _review(world, monkeypatch)
    unload = extension_loader.unload_extension
    previous = _identity(world.live)
    drift = {}

    def unload_with_edit(name):
        if not drift:
            if change == "owner_edit":
                (world.live / "repair.txt").write_text("local edit", encoding="utf-8")
                digest = compute_content_hash(world.live, manifest_entry="plugin.py")
                assert record_owner_edit(world.drive, world.live, expected_digest=digest) == digest
            elif change == "other_inode":
                world.live.rename(tmp_path / "first-folder")
                _package(world.live.parent, "v1")
                assert _identity(world.live) != previous  # same bytes, another installation object
            elif change == "base_layout":
                base = compute_content_hash(world.live, manifest_entry="plugin.py")
                (world.live / "empty-edit").mkdir()
                assert compute_content_hash(world.live, manifest_entry="plugin.py") == base
                assert _identity(world.live) == previous
            else:
                stage = Path(_journal(world)["staged"])
                (stage / "empty-edit").mkdir()  # unchanged digest, different reviewed layout
                assert compute_content_hash(stage, manifest_entry="plugin.py") == ref["content_hash"]
                drift["stage"] = stage
            drift.update(identity=_identity(world.live), state=_state(world))
        return unload(name)

    monkeypatch.setattr(extension_loader, "unload_extension", unload_with_edit)
    assert _refusal(_activate(world, ref), code)["restored"] is True
    assert _identity(world.live) == drift["identity"] and _state(world) == drift["state"]
    if change == "owner_edit":
        current = find_skill(world.drive, NAME)
        assert current.review.acceptance["owner_edit_digest"] == current.content_hash
    if change == "stage_layout":
        assert (drift["stage"] / "empty-edit").is_dir()
    if change == "base_layout":
        assert (world.live / "empty-edit").is_dir() and _observe(world) == "v1"
    assert not activation.journal_path(world.drive, NAME).exists()


@pytest.mark.parametrize("own_link", [True, False], ids=["host-npm-link", "other-link"])
def test_rollback_discards_only_the_host_npm_link(world, monkeypatch, tmp_path, own_link):
    ref = _review(world, monkeypatch)
    resource = tmp_path / "other"
    resource.mkdir()
    marker = resource / "owner.txt"
    marker.write_text("keep", encoding="utf-8")
    capability = tmp_path / "link-support"
    try:
        capability.symlink_to(resource, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory symlinks unavailable on this test filesystem")

    def interrupted_after_npm(_drive, loaded, **_kw):
        packages = loaded.skill_dir / ".ouroboros_env" / "node" / "node_modules"
        packages.mkdir(parents=True)
        (loaded.skill_dir / "node_modules").symlink_to(packages if own_link else resource, target_is_directory=True)
        return "failed", "simulated package error after creating the link"

    monkeypatch.setattr(skill_dependencies, "ensure_skill_dependencies", interrupted_after_npm)
    assert _refusal(_activate(world, ref), "activation_failed")["restored"] is True
    rejected = list(world.live.parent.glob(f".rollback/{NAME}.rejected-*"))
    assert len(rejected) == (0 if own_link else 1)
    assert _observe(world) == "v1" and marker.read_text(encoding="utf-8") == "keep"


def test_clawhub_local_replacement_keeps_source_and_uninstall_without_autorepair(world, monkeypatch, tmp_path):
    from ouroboros.marketplace.provenance import read_provenance
    from ouroboros.skill_install_record import read_install_record
    from ouroboros.skill_source_install import uninstall_installed
    from tests._clawhub_install import _patch_clawhub_install_pipeline

    declaration = [{"kind": "pip", "package": "activation-probe"}]
    specs, _, _ = skill_dependencies.normalize_declared_dependency_specs(declaration)
    install = _patch_clawhub_install_pipeline(monkeypatch, tmp_path, auto_specs=specs)
    stage_archive = install._stage_archive

    def stage(*args, **kwargs):
        staged = stage_archive(*args, **kwargs)
        origin = staged.staging_dir / ".clawhub.json"
        note = json.loads(origin.read_text(encoding="utf-8"))
        note["install_specs"] = {"auto": specs}  # the original archive had a real install declaration
        origin.write_text(json.dumps(note), encoding="utf-8")
        return staged

    monkeypatch.setattr(install, "_stage_archive", stage)

    def retry(**kwargs):
        return install.install_skill(world.drive, world.writer._ctx.repo_dir, slug="demo", auto_review=False, **kwargs)

    initial = retry()
    assert initial.ok, initial.error
    # A genuine partial install of this exact offer still repairs automatically.
    manifest = initial.target_dir / "SKILL.md"
    manifest.write_text("interrupted manifest", encoding="utf-8")
    assert retry().ok and "Demo body" in manifest.read_text(encoding="utf-8")

    world.live, world.source = initial.target_dir, world.source.parent / "local-demo"
    world.source.mkdir()
    world.candidate["path"] = world.source.name
    (world.source / "SKILL.md").write_text(
        "---\nname: demo\ndescription: Demo\nversion: 1.0.0\ntype: instruction\n"
        "dependencies: [activation-probe]\n---\nLocal alternative.\n", encoding="utf-8")
    for i in range(2047):
        (world.source / f"empty-{i}").mkdir()  # with SKILL.md, exactly 2,048 reviewed entries
    original, provenance = read_install_record(world.drive, "demo"), read_provenance(world.drive, "demo")
    seen_specs = []

    def inspect_packages(drive, loaded, **_kw):
        seen_specs.append(skill_dependencies.auto_install_specs_for_skill(drive, loaded))
        return "installed", ""

    monkeypatch.setattr(skill_dependencies, "ensure_skill_dependencies", inspect_packages)
    ref = _review(world, monkeypatch)
    installed = _receipt(_activate(world, ref))
    assert installed["source"] == "clawhub" and installed["modified"] is True
    origin = json.loads((world.live / ".clawhub.json").read_text(encoding="utf-8"))
    assert origin["slug"] == "demo" and origin["local_replacement_digest"] == ref["content_hash"]
    assert "install_specs" not in origin and seen_specs == [specs]
    assert {path.name for path in world.live.iterdir()} == {path.name for path in world.source.iterdir()} | {
        ".clawhub.json"}  # the installed provenance is outside the reviewed entry count
    assert read_install_record(world.drive, "demo") == original and read_provenance(world.drive, "demo") == provenance
    before = _files(world.live)
    same_offer = retry(expected_digest=original["release"]["digest"])
    assert not same_offer.ok and "already exists" in same_offer.error and _files(world.live) == before
    assert uninstall_installed(world.drive, "demo")["source"] == "clawhub"
    assert not world.live.exists() and read_provenance(world.drive, "demo") is None


def _move_live_to_reviewed_hub(world, *, old_dependencies=False):
    from ouroboros.skill_install_record import write_install_record

    extension_loader.unload_extension(NAME)
    hub = world.drive / "skills" / "ouroboroshub" / NAME
    hub.parent.mkdir()
    world.live.rename(hub)
    world.live = hub
    note = {"source": "ouroboroshub", "slug": NAME, "catalog_url": "https://example.invalid/catalog/main/hub.json"}
    if old_dependencies:
        note["install_specs"] = {"auto": [{"kind": "pip", "package": "original-dependency"}]}
    hub.joinpath(".ouroboroshub.json").write_text(json.dumps(note), encoding="utf-8")
    digest = compute_content_hash(hub, manifest_entry="plugin.py")
    record = write_install_record(world.drive, NAME, {
        "source": {"kind": "hub", "id": "fixture", "url": "https://example.invalid/catalog"}, "basis": "review",
        "release": {"digest": digest, "version": "0.1.0"},
    })
    return note, record


@pytest.mark.parametrize("bucket", ["source", "clawhub"])
def test_uninstall_waits_for_interrupted_activation_before_first_rename(world, monkeypatch, bucket):
    from ouroboros.marketplace.install import uninstall_skill
    from ouroboros.skill_install_record import ACTIVATION_UNSETTLED, write_install_record
    from ouroboros.skill_source_install import uninstall_installed

    if bucket == "source":
        _move_live_to_reviewed_hub(world)
    else:
        target = world.drive / "skills" / "clawhub" / NAME
        target.parent.mkdir()
        world.live.rename(target)
        world.live = target
        (target / ".clawhub.json").write_text(json.dumps({
            "source": "clawhub", "slug": NAME, "sanitized_name": NAME,
        }), encoding="utf-8")
        digest = compute_content_hash(target, manifest_entry="plugin.py")
        write_install_record(world.drive, NAME, {
            "source": {"kind": "registry", "id": "clawhub"}, "basis": "review", "entry": NAME,
            "release": {"digest": digest, "version": "0.1.0"},
        })
    journal = _unwind_during_landing(world, _review(world, monkeypatch), monkeypatch, before_first=True)
    before = _state(world)

    if bucket == "source":
        with pytest.raises(SkillInstallError) as error:
            uninstall_installed(world.drive, NAME, explicit=True)
        assert (error.value.code, error.value.status, str(error.value)) == (
            "activation_unsettled", 409, ACTIVATION_UNSETTLED)
    else:
        result = uninstall_skill(world.drive, sanitized_name=NAME)
        assert (result.ok, result.code, result.error) == (False, "activation_unsettled", ACTIVATION_UNSETTLED)

    assert _state(world) == before and _identity(world.live) == journal["previous_identity"]
    assert _journal(world) == journal
    settle_pending_updates_at_startup(world.drive)
    assert not activation.journal_path(world.drive, NAME).exists()
    assert _state(world) == before and _identity(world.live) == journal["previous_identity"]


def test_hub_local_replacement_retains_catalog_identity_without_the_old_install_specs(world, monkeypatch):
    from ouroboros.skill_install_record import read_install_record

    note, record = _move_live_to_reviewed_hub(world, old_dependencies=True)
    check_deps = []

    def packages(drive, loaded):
        check_deps.extend(skill_dependencies.auto_install_specs_for_skill(drive, loaded))
        return "not_required", ""

    monkeypatch.setattr(skill_dependencies, "ensure_skill_dependencies", packages)
    receipt = _receipt(_activate(world, _review(world, monkeypatch)))
    assert receipt["source"] == "ouroboroshub" and receipt["modified"] is True
    assert read_install_record(world.drive, NAME) == record and check_deps == []
    assert json.loads(world.live.joinpath(".ouroboroshub.json").read_text(encoding="utf-8")) == {
        key: value for key, value in note.items() if key != "install_specs"}


def test_strict_hub_review_blockers_leave_the_serving_version_unchanged(world, monkeypatch):
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    _move_live_to_reviewed_hub(world)
    installed = find_skill(world.drive, NAME)
    assert installed.review.acceptance["strict_review"]
    assert extension_loader.load_extension(installed, lambda: {}, drive_root=world.drive) is None
    assert _observe(world) == "v1"
    before, identity = _state(world), _identity(world.live)
    assert before[1]["grants.json"] and before[1]["review.json"]

    blockers = json.dumps([{"item": "no_repo_mutation", "verdict": "FAIL", "severity": "critical",
                            "reason": "Synthetic blocking finding for a Hub release under review."}])
    ref = _review(world, monkeypatch, answer_text=blockers)
    with monkeypatch.context() as patch:
        patch.setattr(extension_loader, "unload_extension", lambda *_: pytest.fail("refusal must precede unload"))
        refusal = _refusal(_activate(world, ref), "blocker_findings_need_owner")
    assert refusal["review_status"] == "blockers" and refusal["record_id"] == ref["record_id"]
    assert _identity(world.live) == identity and _state(world) == before and _observe(world) == "v1"
    assert not activation.journal_path(world.drive, NAME).exists() and len(world.sent) == len(SEATS)


def test_activation_reports_the_enabled_override_without_changing_the_verdict(world, monkeypatch):
    from ouroboros import review_overrides

    kept = {}

    def keep_on_work(ctx, keep):
        kept.update(keep(kept))
        return ctx.task_id, kept

    monkeypatch.setattr(review_overrides, "_keep_on_work", keep_on_work)
    blockers = json.dumps([{"item": "no_repo_mutation", "verdict": "FAIL", "severity": "critical",
                            "reason": "Synthetic review finding for the override test."}])
    receipt = _receipt(_activate(world, _review(world, monkeypatch, answer_text=blockers)))
    assert receipt["aggregate"] == "FAIL" and receipt["review_status"] == "blockers" and receipt["enabled"]
    assert kept["skills"]["count"] == 1 and kept["skills"]["again"] == 0
    latest = kept["skills"]["latest"]
    assert (latest["skill"], latest["door"], latest["reason"]) == (NAME, "candidate_activate", "review_problems")


def test_activation_report_exposes_a_real_readiness_conflict_and_drops_self_authored_provenance(world, monkeypatch):
    other = world.live.parent / "activation_peer"
    other.mkdir()
    other.joinpath("SKILL.md").write_text(
        "---\nname: activation_peer\ndescription: Peer\ntype: instruction\n---\nNotes.\n", encoding="utf-8")
    save_enabled(world.drive, "activation_peer", True, actor="owner_ui")
    text = {"schema_version": 1, "origin": "self_authored", "task_id": "fixture", "created_at": "fixture-date"}
    world.live.joinpath(".self_authored.json").write_text(json.dumps(text), encoding="utf-8")
    (world.drive / "state" / "skills" / NAME / "self_authored.json").write_text(json.dumps(text), encoding="utf-8")
    assert find_skill(world.drive, NAME).is_self_authored
    for path in world.source.iterdir():
        path.unlink()
    world.source.joinpath("SKILL.md").write_text(
        f"---\nname: {NAME}\ndescription: Instructions\ntype: instruction\nconflicts: [activation_peer]\n---\nNotes.\n",
        encoding="utf-8")

    receipt = _receipt(_activate(world, _review(world, monkeypatch)))
    assert receipt["source"] == "external" and receipt["previous_source"] == "self_authored"
    assert not world.live.joinpath(".self_authored.json").exists()
    assert receipt["enabled"] is True and receipt["activation"] == "installed_blocked"
    assert receipt["readiness_blockers"] == ["skill_conflict:activation_peer"]


def _instruction_pair(world, old=(), new=()):
    extension_loader.unload_extension(NAME)
    for directory, conflicts in ((world.live, old), (world.source, new)):
        directory.joinpath("plugin.py").unlink()
        directory.joinpath("SKILL.md").write_text(
            f"---\nname: {NAME}\ndescription: Instructions.\ntype: instruction\n"
            f"conflicts: {json.dumps(conflicts)}\n---\nNotes.\n", encoding="utf-8")


def _conflict_extension(world, name, *, reverse=False, live=False, enabled=True, companion=False):
    frontmatter = 'plugin_api: "2.7"\n' + (f"conflicts: [{NAME}]\n" if reverse else "")
    plugin, permissions = version_plugin(name), ["tool"]
    if live:
        permissions.append("live_conversation")
        plugin = ("from ouroboros.contracts.live_conversation import LiveConfig\n" + plugin
                  + "    async def conduct(host):\n        pass\n"
                  + "    api.register_live_conversation('call', conduct, configure=LiveConfig)\n")
    if companion:
        permissions.append("companion_process")
        plugin += "    api.register_companion_process('daemon')\n"
        frontmatter += ("companion_processes:\n  - name: daemon\n    runtime: python3\n"
                        "    command: [python3, scripts/daemon.py]\n")
    path = _write_ext_skill(world.live.parent, name, plugin_body=plugin, permissions=permissions,
                            extra_frontmatter=frontmatter)
    digest = compute_content_hash(path, manifest_entry="plugin.py")
    save_review_state(world.drive, name, SkillReviewState(status="clean", content_hash=digest))
    permissions = requested_skill_permissions(permissions)
    save_skill_grants(world.drive, name, [], content_hash=digest, requested_keys=[], granted_permissions=permissions,
                      requested_permissions=permissions)
    save_enabled(world.drive, name, enabled, actor="owner_ui")
    return extension_loader.extension_surface_name(name, "version")


@pytest.mark.parametrize("scenario", ["worker_add", "server_remove", "queue_refused", "off_at_pickup", "live_add"])
def test_candidate_reconciles_only_changed_extension_peers(world, monkeypatch, scenario):
    from contextlib import ExitStack

    from ouroboros import extension_companion, live_conversation

    peer, reverse, off, unrelated = "peer_delta", "peer_reverse", "peer_off", "peer_unrelated"
    removing = scenario in {"server_remove", "off_at_pickup"}
    declared = (peer, reverse, off, "peer_absent")
    _instruction_pair(world, old=declared if removing else (), new=() if removing else declared)
    surface = _conflict_extension(world, peer, live=scenario == "live_add")
    _conflict_extension(world, reverse, reverse=True)
    _conflict_extension(world, off, enabled=False)
    untouched = _conflict_extension(world, unrelated)
    assert extension_loader.load_extension(find_skill(world.drive, unrelated), dict, drive_root=world.drive) is None
    assert extension_loader.get_tool(untouched) is not None
    if not removing:
        assert extension_loader.load_extension(find_skill(world.drive, peer), dict, drive_root=world.drive) is None
    assert (extension_loader.get_tool(surface) is None) is removing
    monkeypatch.setattr(extension_companion, "_SERVER_PROCESS_PID", os.getpid() if removing else 0)

    if scenario == "queue_refused":
        def refuse(_drive, name, **_kw):
            assert name == peer
            raise PermissionError("fixture: reconcile queue denied")
        monkeypatch.setattr(extension_reconcile_queue, "request_extension_reconcile", refuse)

    with ExitStack() as active:
        if scenario == "live_add":
            active.enter_context(live_conversation.feature_configuration(f"{peer}:call"))
        receipt = _receipt(_activate(world, _review(world, monkeypatch)))
        outcome = "request_failed" if scenario == "queue_refused" else "requested"
        assert receipt["extension_peer_reconcile"] == {peer: outcome}
        assert receipt["old_grant_ended"] and _files(world.live) == _files(world.source)
        assert not activation.journal_path(world.drive, NAME).exists()
        requests = extension_reconcile_queue.list_extension_reconcile_requests(world.drive)
        assert [row["skill"] for row in requests] == ([] if scenario == "queue_refused" else [peer])
        if scenario == "queue_refused":
            assert extension_loader.get_tool(surface) is not None  # the server received no request
            return
        if scenario == "off_at_pickup":
            save_enabled(world.drive, peer, False, actor="owner_ui")
        monkeypatch.setattr(extension_companion, "_SERVER_PROCESS_PID", os.getpid())
        if scenario == "live_add":
            pending, = extension_reconcile_queue.process_extension_reconcile_requests(world.drive, dict, repo_path="")
            assert pending["reason"] == "live_call_active" and not pending["marker_removed"]
            assert extension_loader.get_tool(surface) is not None

    settled, = extension_reconcile_queue.process_extension_reconcile_requests(world.drive, dict, repo_path="")
    assert settled["marker_removed"] and settled["skill"] == peer
    assert settled["reason"] == {"server_remove": "ready", "off_at_pickup": "disabled"}.get(scenario, "skill_conflict")
    assert (extension_loader.get_tool(surface) is not None) is (scenario == "server_remove")
    assert extension_loader.get_tool(untouched) is not None


@pytest.mark.parametrize("remove", [False, True])
def test_candidate_reconciles_peer_companions_at_server_pickup(world, monkeypatch, queue_supervisor, remove):
    from ouroboros import extension_companion

    peer = "peer_delta"
    _instruction_pair(world, old=(peer,) if remove else (), new=() if remove else (peer,))
    surface = _conflict_extension(world, peer, companion=True)
    monkeypatch.setattr(extension_companion, "_SERVER_PROCESS_PID", os.getpid())
    if not remove:
        assert extension_loader.load_extension(find_skill(world.drive, peer), dict, drive_root=world.drive) is None
    assert bool(queue_supervisor.runtimes) is not remove

    assert _receipt(_activate(world, _review(world, monkeypatch)))["extension_peer_reconcile"] == {peer: "requested"}
    assert bool(queue_supervisor.runtimes) is not remove  # activation only asks; the server owns companion effects
    processed, = extension_reconcile_queue.process_extension_reconcile_requests(world.drive, dict, repo_path="")
    assert processed["skill"] == peer and processed["marker_removed"]
    assert bool(queue_supervisor.runtimes) is remove
    assert (extension_loader.get_tool(surface) is not None) is remove


@pytest.mark.parametrize("cut", ["rollback", "landing", "done"])
def test_conflict_peer_requests_follow_activation_settlement(world, monkeypatch, cut):
    peer = "peer_delta"
    _instruction_pair(world, new=(peer,))
    surface = _conflict_extension(world, peer)
    assert extension_loader.load_extension(find_skill(world.drive, peer), dict, drive_root=world.drive) is None
    ref = _review(world, monkeypatch)
    with monkeypatch.context() as fault:
        if cut == "rollback":
            fault.setattr(skill_dependencies, "ensure_skill_dependencies", lambda *_: ("failed", "fixture"))
            assert _refusal(_activate(world, ref), "activation_failed")["restored"]
        elif cut == "landing":
            _unwind_during_landing(world, ref, fault)
        else:
            def interrupt(*_a, **_kw):
                raise _Interrupted
            fault.setattr(activation, "_complete", interrupt)
            with pytest.raises(_Interrupted):
                activation.activate_candidate(world.writer._ctx, world.drive, NAME, world.candidate, ref)
    assert not [row for row in extension_reconcile_queue.list_extension_reconcile_requests(world.drive)
                if row["skill"] == peer]
    activation.settle_activations_at_startup(world.drive)
    assert extension_loader.get_tool(surface) is not None  # restart settlement itself did not unload another skill
    found = [row["skill"] for row in extension_reconcile_queue.list_extension_reconcile_requests(world.drive)
             if row["skill"] == peer]
    assert found == ([peer] if cut == "done" else [])


_CANDIDATE = {"root": "active_workspace", "path": NAME}
_REFERENCE = {"record_id": "record-1", "content_hash": "sha256:" + "0" * 64}


@pytest.mark.parametrize("arguments", [
    {"mode": "activate", "candidate": _CANDIDATE},
    {"mode": "activate", "review_reference": _REFERENCE},
    {"mode": "activate", "candidate": _CANDIDATE, "review_reference": _REFERENCE, "check": "review"},
    {"mode": "activate", "candidate": _CANDIDATE, "review_reference": _REFERENCE, "reviewers": ["seat-0"]},
    {"mode": "replace", "candidate": _CANDIDATE},
    {"mode": "keep", "review_reference": _REFERENCE},
])
def test_mixed_forms_are_argument_errors_that_change_nothing(world, arguments):
    before = _state(world)
    result = world.writer.execute_result("skill_update", {"name": NAME, **arguments})
    assert (result.status, result.code) == ("error", "TOOL_ARG_ERROR") and "SKILL_UPDATE_ERROR" in result.text
    assert _state(world) == before and _observe(world) == "v1"
