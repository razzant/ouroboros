"""The startup, reconcile and other lifecycle consumers of a reviewed replacement journal."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import (
    extension_companion,
    extension_loader,
    extension_reconcile_queue as queue,
    launcher_bootstrap,
    platform_file_rename,
    skill_builtin,
    skill_dependencies,
    skill_lifecycle_actions as actions,
    skill_source_install as installer,
    skill_starter,
)
from ouroboros import skill_candidate_activation as activation
from ouroboros.skill_install_record import activation_blocks_setup, activation_directory_revision, activation_pending
from ouroboros.skill_loader import SkillReviewState, compute_content_hash, find_skill, save_enabled, save_review_state
from ouroboros.skill_grant_follow import save_skill_grants
from ouroboros.skill_readiness import skill_readiness_for_execution
from tests._clawhub_install import _patch_clawhub_install_pipeline
from tests._extension_dispatch_harness import _restore_server_pid  # noqa: F401 (autouse fixture)
from tests._extension_loader_shared import _clear_loader_state, _write_ext_skill, version_plugin  # noqa: F401
from tests._skill_candidate_activation_shared import (
    NAME,
    _Interrupted,
    _activate,
    _journal,
    _observe,
    _receipt,
    _review,
    _unwind_during_landing,
    _world,  # noqa: F401 (pytest fixture registration)
)


PEER = "other_startup_probe"


def _put_peer(drive, *, conflicts_with=""):
    conflict = f"conflicts: [{conflicts_with}]\n" if conflicts_with else ""
    folder = _write_ext_skill(drive / "skills" / "external", PEER, plugin_body=version_plugin("unrelated"),
                              permissions=["tool"], extra_frontmatter='plugin_api: "2.7"\n' + conflict)
    digest = compute_content_hash(folder, manifest_entry="plugin.py")
    save_review_state(drive, PEER, SkillReviewState(status="clean", content_hash=digest))
    save_skill_grants(drive, PEER, [], content_hash=digest, requested_keys=[], granted_permissions=["tool"],
                      requested_permissions=["tool"])
    save_enabled(drive, PEER, True, actor="owner_ui")
    return extension_loader.extension_surface_name(PEER, "version")


def _after_projection(world, ref, monkeypatch):
    """Interrupt the real activation after it wrote the candidate's executable verdict, before committing."""
    def interrupted(drive, loaded, **_kwargs):
        assert loaded.name == NAME and loaded.review.gate_for(loaded.content_hash)["executable_review"]
        assert _journal(world)["phase"] == "landing"
        assert not activation_blocks_setup(drive, NAME)  # the in-lane activation owns this setup
        raise _Interrupted

    with monkeypatch.context() as patch:
        patch.setattr(skill_dependencies, "ensure_skill_dependencies", interrupted)
        with pytest.raises(_Interrupted):
            activation.activate_candidate(world.writer._ctx, world.drive, NAME, world.candidate, ref)
    assert activation_blocks_setup(world.drive, NAME)
    assert _observe(world) is None


@pytest.mark.parametrize("cut", ["rename_gap", "projected", "projected_restore_failed"])
def test_seed_deps_and_initial_registry_can_run_while_one_landing_is_unsettled(world, monkeypatch, cut):
    ref = _review(world, monkeypatch)
    old_hash = compute_content_hash(world.live, manifest_entry="plugin.py")
    if cut == "rename_gap":
        _unwind_during_landing(world, ref, monkeypatch)
        assert not world.live.exists()
    else:
        _after_projection(world, ref, monkeypatch)
        loaded = find_skill(world.drive, NAME)
        assert loaded.enabled and loaded.review.gate_for(loaded.content_hash)["executable_review"]
        assert not skill_readiness_for_execution(world.drive, loaded).ready

    peer_tool = _put_peer(world.drive)
    setup, was_built, errors = [], [], []
    started, release, finished = [threading.Event() for _ in range(3)]
    settle = installer.settle_pending_updates_at_startup

    def deferred(drive):
        started.set()
        try:
            assert release.wait(10)
            settle(drive)
        except BaseException as exc:
            errors.append(exc)
        finally:
            finished.set()

    def setup_probe(drive, loaded):
        setup.append((loaded.name, loaded.content_hash))
        assert not activation_blocks_setup(drive, loaded.name)
        return "not_required", ""

    def seed():  # the built-in startup entry's own dependency consumer, no real installation or server
        was_built.extend(skill_builtin._dependency_pass(world.drive, None, skill_builtin.log))
        return 0

    publish = platform_file_rename.rename_exclusive

    def restore_failure(folder, target):
        if folder.parent.name == ".rollback" and Path(target) == world.live:
            raise OSError("injected rollback rename failure")
        return publish(folder, target)

    monkeypatch.setattr(launcher_bootstrap, "ensure_data_skills_seeded", seed)
    monkeypatch.setattr(installer, "settle_pending_updates_at_startup", deferred)
    monkeypatch.setattr(skill_dependencies, "skill_deps_not_ready", lambda *_a, **_kw: ("pending", "status"))
    monkeypatch.setattr(skill_dependencies, "ensure_skill_dependencies", setup_probe)
    monkeypatch.setattr("ouroboros.onboarding_connections.settle_later", lambda _drive: None)
    if cut.endswith("failed"):
        monkeypatch.setattr(platform_file_rename, "rename_exclusive", restore_failure)
    try:
        assert skill_starter.skills_startup(world.drive, {}, provider_ready=False) == "upgrade"
        assert started.wait(3) and not finished.is_set()
        assert was_built == [PEER]
        extension_loader.reload_all(world.drive, lambda: {}, repo_path="")  # the server's next consumer
        assert world.consumer.execute_result(peer_tool, {}).text == "unrelated"
        assert _observe(world) is None and all(name != NAME for name, _ in setup)
    finally:
        release.set()
        assert finished.wait(10)
    assert not errors
    if cut.endswith("failed"):
        assert activation_pending(world.drive, NAME)
        assert extension_loader.reconcile_extension(NAME, world.drive, lambda: {})["reason"] == "activation_unsettled"
        assert _observe(world) is None and all(name != NAME for name, _ in setup)
    else:
        assert not activation_pending(world.drive, NAME)
        assert _observe(world) == "v1"
        assert (NAME, old_hash) in setup  # the restored skill got its deferred startup package pass


def test_server_keeps_its_reconcile_request_until_the_landing_finishes(world, monkeypatch):
    ref = _review(world, monkeypatch)
    _after_projection(world, ref, monkeypatch)
    # This is the marker from the finishing worker in the window before its `done` write.
    extension_companion.init_server_process_pid()  # test the real queue without a companion service
    queue.request_extension_reconcile(world.drive, NAME, reason="loaded")
    result, = queue.process_extension_reconcile_requests(world.drive, lambda: {})
    assert result["reason"] == "activation_unsettled" and not result["marker_removed"]
    assert len(queue.list_extension_reconcile_requests(world.drive)) == 1
    assert _observe(world) is None

    # Recover, then exercise a normal activation against the same reference.
    installer.settle_pending_updates_at_startup(world.drive)
    assert _observe(world) == "v1"
    receipt = _receipt(_activate(world, ref))
    assert receipt["candidate_hash"] == ref["content_hash"] and _observe(world) == "v2"
    assert all(item["marker_removed"] for item in queue.process_extension_reconcile_requests(world.drive, lambda: {}))
    assert queue.list_extension_reconcile_requests(world.drive) == []


def test_server_pickup_refreshes_clients_per_publication_change_and_never_requeues_itself(world, monkeypatch):
    """The pickup pass that changes an actual publication refreshes open clients through the
    ``extension_lifecycle`` frame (CLIENT_CONTRACT §11), never by writing the queue a marker
    for the server itself; a pass that changes nothing refreshes nobody."""
    from ouroboros.gateway import ws

    frames = []
    monkeypatch.setattr(ws, "broadcast_ws_sync", lambda msg: frames.append(msg) or True)
    extension_companion.init_server_process_pid()

    def lifecycle():
        return [frame for frame in frames if frame["type"] == "extension_lifecycle"]

    def pickups():
        seen = []
        for _ in range(2):  # bounded: a pass removes every marker it acted on; a kept one retries once
            if not queue.list_extension_reconcile_requests(world.drive):
                break
            seen.extend(queue.process_extension_reconcile_requests(world.drive, lambda: {}, repo_path=""))
        return seen

    save_enabled(world.drive, NAME, False, actor="owner_ui")
    queue.request_extension_reconcile(world.drive, NAME, reason="desired_disabled")
    results = pickups()
    assert [(row["action"], row["marker_removed"]) for row in results] == [("extension_unloaded", True)]
    assert [(frame["skill"], frame["action"]) for frame in lifecycle()] == [
        (NAME, "extension_unloaded")], "one refresh for one publication change"
    assert all(isinstance(frame["reason"], str) for frame in lifecycle())
    assert _observe(world) is None
    # No marker for the server itself: an idle pass neither broadcasts nor leaves requests behind.
    assert pickups() == [] and len(lifecycle()) == 1

    # A new extension publication after the pickup refreshes exactly once more, still without re-asking.
    save_enabled(world.drive, NAME, True, actor="owner_ui")
    queue.request_extension_reconcile(world.drive, NAME, reason="loaded")
    results = pickups()
    assert [(row["action"], row["marker_removed"]) for row in results] == [("extension_loaded", True)]
    assert [(frame["skill"], frame["action"]) for frame in lifecycle()][-1:] == [(NAME, "extension_loaded")]
    assert len(lifecycle()) == 2 and _observe(world) == "v1"
    assert queue.list_extension_reconcile_requests(world.drive) == []
    # The steady state (already live) changes no publication and refreshes nobody.
    queue.request_extension_reconcile(world.drive, NAME, reason="loaded")
    assert pickups()[0]["action"] == "extension_already_live" and len(lifecycle()) == 2
    assert queue.list_extension_reconcile_requests(world.drive) == []


@pytest.mark.parametrize("entry", ["owner", "worker_reload", "server_queue"])
def test_off_tears_down_the_publication_during_an_interrupted_activation(world, monkeypatch, entry):
    ref = _review(world, monkeypatch)
    # A second process still has the previous bundle when the landing stops just before the first rename.
    with monkeypatch.context() as other_process:
        other_process.setattr(extension_loader, "unload_extension", lambda _name: True)
        _unwind_during_landing(world, ref, monkeypatch, before_first=True)
    assert extension_loader.get_tool(world.surface) is not None
    before = activation.journal_path(world.drive, NAME).read_bytes()

    extension_companion.init_server_process_pid(999999 if entry == "worker_reload" else None)
    if entry == "owner":
        result = actions.run_skill_action(world.writer._ctx, NAME, "disable", _owner_actor="owner_ui")
        assert result["ok"] and not result["enabled"]
        assert result["extension_action"] == "extension_unloaded", result
    else:
        save_enabled(world.drive, NAME, False, actor="owner_ui")
        if entry == "worker_reload":
            assert extension_loader.reload_all(world.drive, lambda: {}, repo_path="")[NAME] == "disabled"
            assert any(row["reason"] == "desired_disabled" for row in queue.list_extension_reconcile_requests(world.drive))
        else:
            owned = {NAME, PEER}  # supervisor-owned companions of an older publication not on this bundle
            monkeypatch.setattr(extension_loader, "get_global_supervisor", lambda: SimpleNamespace(stop_skill=owned.remove))
            queue.request_extension_reconcile(world.drive, NAME, reason="desired_disabled")
            result, = queue.process_extension_reconcile_requests(world.drive, lambda: {}, repo_path="")
            assert (result["action"], result["marker_removed"]) == ("extension_unloaded", True), result
            assert result["companions"]["action"] == "stopped_disabled" and owned == {PEER}

    assert extension_loader.get_tool(world.surface) is None
    assert activation.journal_path(world.drive, NAME).read_bytes() == before and world.live.is_dir()
    installer.settle_pending_updates_at_startup(world.drive)
    assert not find_skill(world.drive, NAME).enabled and extension_loader.get_tool(world.surface) is None


@pytest.mark.parametrize("entry", ["boot", "adopt"])
def test_worker_readopts_only_deferred_names_after_same_generation_rollback(world, monkeypatch, entry):
    from ouroboros import skill_uninstall_state

    ref = _review(world, monkeypatch)
    peer_tool = _put_peer(world.drive)
    extension_companion.init_server_process_pid()
    extension_loader.reload_all(world.drive, lambda: {}, repo_path="")
    marker = queue.extension_generation_path(world.drive)
    before = marker.read_bytes()  # the server's stable live set has v1 and the peer
    extension_companion.init_server_process_pid(999999)
    with monkeypatch.context() as interrupt:
        # _after_projection checks a dispatch miss; measure our explicit adoption without its implicit probe.
        interrupt.setattr(queue, "adopt_published_extension_generation", lambda *_a, **_kw: {})
        _after_projection(world, ref, interrupt)
    if entry == "boot":
        assert extension_loader.reload_all(world.drive, lambda: {}, repo_path="")[NAME] == "activation_unsettled"
    else:
        assert queue.adopt_published_extension_generation(world.drive, lambda: {}, repo_path="")["results"][NAME] == (
            "activation_unsettled")
    assert extension_loader.get_tool(world.surface) is None
    assert extension_loader.get_tool(peer_tool) is not None
    # Rollback normally reconciles in the recovering process, not into this worker's registry. Its server
    # fingerprint is the same one it already published, so it sends no new marker.
    with monkeypatch.context() as other_process:
        other_process.setattr(skill_uninstall_state, "reconcile_after_aborted_change", lambda *a, **kw: None)
        assert activation.settle_interrupted_activation(world.drive, NAME) == "restored_previous"

    reconciled, reconcile = [], extension_loader.reconcile_extension
    monkeypatch.setattr(extension_loader, "reload_all", lambda *_a, **_kw: pytest.fail("reloaded unrelated skills"))

    def track(name, *args, **kwargs):
        reconciled.append(name)
        return reconcile(name, *args, **kwargs)

    monkeypatch.setattr(extension_loader, "reconcile_extension", track)
    result = queue.adopt_published_extension_generation(world.drive, lambda: {}, repo_path="")
    assert extension_loader.get_tool(world.surface) is not None, result
    assert _observe(world) == "v1" and marker.read_bytes() == before
    assert queue.adopt_published_extension_generation(world.drive, lambda: {}, repo_path="")["action"] == "in_sync"
    assert reconciled == [NAME]


@pytest.mark.parametrize("cut", ["projected", "rename_gap"])
@pytest.mark.parametrize("begin", ["before_discovery", "during_discovery"])
def test_reload_reselects_name_when_the_rollback_finishes_after_discovery(world, monkeypatch, cut, begin):
    from ouroboros import skill_uninstall_state

    path = world.source / "SKILL.md"
    path.write_text(path.read_text(encoding="utf-8").replace("\n---\n", f"\nconflicts: [{PEER}]\n---\n", 1),
                    encoding="utf-8")
    ref = _review(world, monkeypatch)
    old_hash = compute_content_hash(world.live, manifest_entry="plugin.py")
    peer_tool = _put_peer(world.drive)
    discover, reconcile = extension_loader.discover_skills, extension_loader.reconcile_extension
    telemetry, discoveries = [], []

    def start_landing():
        if cut == "projected":
            _after_projection(world, ref, monkeypatch)
        else:
            _unwind_during_landing(world, ref, monkeypatch)

    if begin == "before_discovery":
        start_landing()
    else:
        activation.journal_path(world.drive, NAME).parent.mkdir(exist_ok=True)

    def discover_and_restore(*args, **kwargs):
        discoveries.append(True)
        if len(discoveries) > 1:
            return discover(*args, **kwargs)
        if begin == "during_discovery":
            assert not activation_pending(world.drive, NAME)
            start_landing()
        snapshot = discover(*args, **kwargs)
        captured = [s.content_hash for s in snapshot if s.name == NAME]
        assert captured == ([ref["content_hash"]] if cut == "projected" else [])
        # The updater is another process. Its successful disk restore does not register v1 in this worker.
        with monkeypatch.context() as other_process:
            other_process.setattr(skill_uninstall_state, "reconcile_after_aborted_change", lambda *a, **kw: None)
            assert activation.settle_interrupted_activation(world.drive, NAME) == "restored_previous"
        assert extension_loader.get_tool(world.surface) is None
        return snapshot

    def observe(name, *args, **kwargs):
        if (view := kwargs.get("skills")) is not None:
            telemetry.append((name, [s.content_hash for s in view if s.name == NAME]))
        return reconcile(name, *args, **kwargs)

    monkeypatch.setattr(extension_loader, "discover_skills", discover_and_restore)
    monkeypatch.setattr(extension_loader, "reconcile_extension", observe)
    extension_loader.reload_all(world.drive, lambda: {})
    assert len(discoveries) == 2
    assert sorted(telemetry) == [(NAME, [old_hash]), (PEER, [old_hash])]
    assert _observe(world) == "v1"
    assert world.consumer.execute_result(peer_tool, {}).text == "unrelated"


def test_reload_leaves_published_extensions_alone_when_discovery_cannot_settle(world, monkeypatch):
    from itertools import count

    from ouroboros import skill_install_record

    peer_tool = _put_peer(world.drive)
    before = extension_loader.get_tool(world.surface)
    with monkeypatch.context() as moving:
        clock = count()
        moving.setattr(skill_install_record, "activation_directory_revision", lambda _drive: (next(clock),))
        with pytest.raises(skill_install_record.SkillActivationObservationError):
            extension_loader.reload_all(world.drive, lambda: {}, repo_path="")
        assert extension_loader.get_tool(world.surface) == before
        assert extension_loader.get_tool(peer_tool) is None

    assert extension_loader.reload_all(world.drive, lambda: {}, repo_path="") == {NAME: None, PEER: None}
    assert _observe(world) == "v1"
    assert world.consumer.execute_result(peer_tool, {}).text == "unrelated"


def test_peer_conflict_declared_by_the_peer_waits_for_a_settled_counterpart(world, monkeypatch):
    from ouroboros.extension_liveness import runtime_state_for_skill_name

    ref = _review(world, monkeypatch)
    _after_projection(world, ref, monkeypatch)
    peer_tool = _put_peer(world.drive, conflicts_with=NAME)
    assert skill_readiness_for_execution(world.drive, find_skill(world.drive, PEER)).ready
    assert extension_loader.reload_all(world.drive, lambda: {}) == {NAME: "activation_unsettled", PEER: None}
    assert world.consumer.execute_result(peer_tool, {}).text == "unrelated"

    installer.settle_pending_updates_at_startup(world.drive)
    state = runtime_state_for_skill_name(PEER, world.drive)
    assert state["reason"] == "skill_conflict" and state["conflict"]["skills"] == [NAME]
    assert extension_loader.reload_all(world.drive, lambda: {})[PEER] == "skill_conflict"
    assert world.consumer.execute_result(peer_tool, {}).status != "ok"


_LABEL, _SENTINEL = "Local draft template", "SETTLED_INSTRUCTION_BODY"
_NEIGHBOR = "instruction_neighbor"


def _write_instruction(folder, *, label, sentinel):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "SKILL.md").write_text(
        f"---\nname: {folder.name}\ntype: instruction\ndescription: Example\nalways_in_context: true\n"
        "contributes:\n  - id: example\n    placement: composer.plus\n"
        f"    label: {label}\n    action: {{verb: draft.insert, text: Draft text}}\n---\n{sentinel}\n",
        encoding="utf-8")


def _review_instruction_replacement(world, monkeypatch):
    (world.source / "plugin.py").unlink()
    _write_instruction(world.source, label=_LABEL, sentinel=_SENTINEL)
    return _review(world, monkeypatch)


@pytest.mark.parametrize("finished", [False, True], ids=["interrupted", "cleanup-owed"])
def test_only_a_settled_instruction_reaches_fresh_and_delegated_context_and_composer(world, monkeypatch, tmp_path,
                                                                                    finished):
    from ouroboros import context, skill_catalogue
    from ouroboros.gateway.contributions import contribution_catalog
    from ouroboros.memory import Memory
    from tests._doc_context import _make_env_and_memory

    ref = _review_instruction_replacement(world, monkeypatch)
    if finished:
        monkeypatch.setattr(activation, "_complete", lambda *_a, **_kw: (False, ""))
        _receipt(_activate(world, ref))
        assert _journal(world)["phase"] == "done"
    else:
        _after_projection(world, ref, monkeypatch)
    candidate = find_skill(world.drive, NAME)
    assert candidate.enabled and candidate.review.gate_for(candidate.content_hash)["executable_review"]
    assert candidate.manifest.body.strip() == _SENTINEL
    assert activation_blocks_setup(world.drive, NAME) is not finished

    neighbor = world.live.with_name(_NEIGHBOR)
    _write_instruction(neighbor, label="Other draft template", sentinel="NEIGHBOR_INSTRUCTION_BODY")
    save_review_state(world.drive, _NEIGHBOR, SkillReviewState(status="clean", content_hash=compute_content_hash(neighbor)))
    save_enabled(world.drive, _NEIGHBOR, True, actor="owner_ui")
    env, _memory = _make_env_and_memory(tmp_path / "context")
    env = type(env)(repo_dir=env.repo_dir, drive_root=world.drive)
    memory = Memory(drive_root=world.drive, repo_dir=env.repo_dir)
    for fields in ({}, {"delegation_role": "subagent", "task_contract": {"input_sources": "shared"}}):
        task = {"id": "projection", "type": "task", "text": "hello", **fields}
        core = context._capture_context_core(env, memory, task, None, None)
        assert (_SENTINEL in core.semi_stable_text) is finished
        assert "NEIGHBOR_INSTRUCTION_BODY" in core.semi_stable_text

    session = SimpleNamespace(drive_root=tmp_path / "fork", budget_drive_root=world.drive)
    index = skill_catalogue.session_skill_index(session)
    assert (_SENTINEL in index) is finished and (str(world.live.resolve()) in index) is finished
    assert "NEIGHBOR_INSTRUCTION_BODY" in index
    allowed = skill_catalogue.session_skill_reference_dirs(session)
    assert (str(world.live.resolve()) in allowed) is finished and str(neighbor.resolve()) in allowed
    rows = contribution_catalog(world.drive, repo_path="")["contributions"]
    assert any(row["skill"] == NAME and row["label"] == _LABEL for row in rows) is finished
    assert any(row["skill"] == _NEIGHBOR and row["label"] == "Other draft template" for row in rows)


@pytest.mark.parametrize("consumer", ["start", "session", "composer", "prefetched_composer"])
def test_ambient_snapshot_cannot_keep_a_landing_that_starts_and_rolls_back_during_discovery(world, monkeypatch, consumer):
    from ouroboros import skill_catalogue, skill_loader
    from ouroboros.gateway.contributions import contribution_catalog

    ref = _review_instruction_replacement(world, monkeypatch)
    activation.journal_path(world.drive, NAME).parent.mkdir()  # unchanged existence before and after the race
    calls, discover = [], skill_loader.discover_skills

    def race(drive, *args, **kwargs):
        calls.append(drive)
        if len(calls) != 1:
            return discover(drive, *args, **kwargs)
        assert not activation_pending(drive, NAME)
        _after_projection(world, ref, monkeypatch)
        snapshot = discover(drive, *args, **kwargs)
        candidate = next(s for s in snapshot if s.name == NAME)
        assert _SENTINEL in candidate.manifest.body and candidate.review.gate_for(candidate.content_hash)["executable_review"]
        installer.settle_pending_updates_at_startup(drive)
        assert not activation_pending(drive, NAME) and _observe(world) == "v1"
        return snapshot

    monkeypatch.setattr(skill_loader, "discover_skills", race)
    if consumer == "start":
        assert _SENTINEL not in skill_catalogue.always_in_context_section(skill_catalogue.discover_context_skills(world.drive))
    elif consumer == "session":
        assert _SENTINEL not in skill_catalogue.session_skill_index(SimpleNamespace(drive_root=world.drive))
    else:
        kwargs = {}
        if consumer == "prefetched_composer":
            revision = activation_directory_revision(world.drive)
            kwargs = {"skills": skill_loader.discover_skills(world.drive), "activation_revision": revision}
        rows = contribution_catalog(world.drive, repo_path="", **kwargs)["contributions"]
        assert all(row["label"] != _LABEL for row in rows)
    assert calls == [world.drive, world.drive]


@pytest.mark.parametrize("pending", [False, True])
def test_composer_reuses_current_prefetch_and_withholds_only_a_held_name(world, monkeypatch, pending):
    from ouroboros import skill_catalogue, skill_loader
    from ouroboros.gateway.contributions import contribution_catalog

    if pending:
        ref = _review(world, monkeypatch)
        _after_projection(world, ref, monkeypatch)
    calls, discover = [], skill_loader.discover_skills

    def counted(drive, *args, **kwargs):
        calls.append(drive)
        return discover(drive, *args, **kwargs)

    monkeypatch.setattr(skill_loader, "discover_skills", counted)
    skill_catalogue.discover_context_skills(world.drive)
    assert calls == [world.drive]
    skills = discover(world.drive)
    live = {"contributions": [{"skill": name, "key": f"{name}:template", "order": 5} for name in (NAME, PEER)]}
    pinned = {"activation_revision": activation_directory_revision(world.drive)} if pending else {}
    projected = contribution_catalog(world.drive, repo_path="", skills=skills, live=live, **pinned)
    assert calls == [world.drive]  # the prefetched view was reused, no second package walk
    assert [row["skill"] for row in projected["contributions"]] == ([PEER] if pending else [NAME, PEER])


def test_finished_activation_with_cleanup_owed_can_register_on_restart(world, monkeypatch):
    ref = _review(world, monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(activation, "_complete", lambda *_a, **_kw: (False, ""))
        _receipt(_activate(world, ref))
    assert _journal(world)["phase"] == "done"
    assert actions.update_pending(world.drive, NAME) and not activation_blocks_setup(world.drive, NAME)
    extension_loader.unload_extension(NAME)
    extension_loader.reload_all(world.drive, lambda: {})
    assert _observe(world) == "v2"


def test_pending_bytes_do_not_receive_secret_form_grant_or_dependencies(world, monkeypatch):
    ref = _review(world, monkeypatch)
    _after_projection(world, ref, monkeypatch)
    loaded = find_skill(world.drive, NAME)
    old = activation.journal_path(world.drive, NAME).read_bytes()
    assert actions.update_pending(world.drive, NAME)
    monkeypatch.setattr(actions, "_grant", lambda *_a, **_kw: pytest.fail("a held landing got a grant"))
    facts = actions._grant_shown_files(world.drive, "", NAME, content_hash=loaded.content_hash,
                                      installation="irrelevant-until-settled", keys=["EXAMPLE"], enable=True,
                                      decision={}, progress=None)
    assert facts["state"] == "refused" and facts["reason"] == "activation_unsettled"
    assert actions.grant_consent_on_admission(world.drive, NAME, expected_skill=loaded) is None
    assert skill_dependencies.ensure_skill_dependencies(world.drive, loaded)[0] == "not_admitted"
    assert activation.journal_path(world.drive, NAME).read_bytes() == old


def test_an_empty_target_is_reserved_for_recovery_not_a_new_automatic_install(world, monkeypatch):
    ref = _review(world, monkeypatch)
    _unwind_during_landing(world, ref, monkeypatch)
    assert not world.live.exists()
    with pytest.raises(installer.SkillInstallError) as refusal:
        skill_builtin.automatic_name_check(world.drive)("", NAME)
    assert refusal.value.code == "activation_unsettled"

    def plan(*_args, **_kwargs):
        return {"name": NAME, "row": {"kind": "hub", "id": "probe", "name": "Probe"},
                "item": {"id": f"probe/{NAME}", "name": NAME, "digest": "test-release"},
                "snapshot": {}, "basis": "trusted", "already_installed": False,
                "occupant": {"skill_dir": str(world.live), "locations": ["external"]} if world.live.exists() else None}
    def would_replace(_drive, chosen, *_args, **_kwargs):
        assert chosen["occupant"] == {"skill_dir": str(world.live), "locations": ["external"]}
        assert _observe(world) == "v1" and not activation_pending(world.drive, NAME)
        return {"release": {}, "basis": "trusted"}
    monkeypatch.setattr(installer, "plan_install", plan)
    monkeypatch.setattr(installer, "_land_release", would_replace)
    monkeypatch.setattr(installer, "accept_and_turn_on", lambda *_a, **_kw: {})
    with pytest.raises(installer.SkillInstallError) as refusal:
        installer.install_item(world.drive, f"probe/{NAME}")
    assert refusal.value.code == "activation_unsettled" and not world.live.exists()
    assert installer.install_item(world.drive, f"probe/{NAME}", replace=True)["replaced"]


def test_marketplace_fresh_install_leaves_an_unsettled_name_untouched(tmp_path, monkeypatch):
    drive = tmp_path / "profile"
    path = activation.journal_path(drive, "demo")
    path.parent.mkdir(parents=True)
    path.write_text('{"phase":"landing"}', encoding="utf-8")  # an unreadable record is still reserved
    marketplace = _patch_clawhub_install_pipeline(monkeypatch, tmp_path, auto_specs=[])
    for overwrite, expected in ((False, "activation_unsettled"), (True, "restore_failed")):
        result = marketplace.install_skill(drive, tmp_path, slug="demo", auto_review=False, overwrite=overwrite)
        assert not result.ok and result.error_code == expected and result.error_status == 409
        assert not (drive / "skills" / "clawhub" / "demo").exists() and path.is_file()
