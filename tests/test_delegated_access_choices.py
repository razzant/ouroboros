"""Access choices reach the first physical run without changing task authority."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import subagent_runtime as runtime
from ouroboros.delegate_shared import delegate_payload
from ouroboros.tools import delegate
from tests._investigation_consumer import (
    SAMPLE_MARKER, _assert_unstaged_refusal, _configured_start, _consumer, _sample_inputs, _scratch_files,
    _start_handler, _task_input,
)
from tests.test_delegated_full_access import full_run as full_run
from tests._delegated_transport_shared import _owned_gateway_uses_each_test_transport  # noqa: F401


def _settings(access=None):
    row = {'subagent_id': 'coder', 'recommended_use': 'Implement assigned work.',
           'route': {'kind': 'agent_session', 'target_id': 'some-route=selected-model', 'credential_profile_id': ''}, 'effort': 'max'}
    if access is not None:
        row['access'] = access
    return {'OUROBOROS_SUBAGENTS': {'enabled': True, 'items': [row]}}


@pytest.mark.parametrize('lower,expected', [(None, 'full'), ('workspace_write', 'workspace_write'), ('readonly', 'readonly')])
def test_direct_default_and_lowering_reach_actual_post(full_run, monkeypatch, lower, expected):
    ctx, target, facts = full_run
    monkeypatch.setattr(delegate, 'prepare_delegate_start_actor', runtime.prepare_delegate_start_actor)
    monkeypatch.setenv('OUROBOROS_SUBAGENTS', json.dumps(_settings()['OUROBOROS_SUBAGENTS']))
    options = {'subagent_id': 'coder', **({'access': lower} if lower else {})}
    result = delegate_payload(runtime.exact_start(ctx, 'Inspect or implement the assigned change.', options))
    assert result['status'] == 'started', result
    request, _ = facts['requests'][0]
    assert request['access'] == expected
    assert request['mode'] == ('ask' if expected == 'readonly' else 'agent')
    assert request['instructions'].count('this line governs native process access') == 1
    assert bool(facts['trust_posts']) is (expected == 'full')
    assert ctx.task_constraint.surface == 'self_worktree'
    if expected == 'workspace_write':
        assert 'ACCESS: you may edit inside this root, and outside it write only disposable process state' in request['instructions']
        assert 'The starting folder is a location, not a read boundary' not in request['instructions']
    if expected == 'full':
        assert 'ACCESS: full native process access is requested for this assignment' in request['instructions']
        assert 'the private snapshot is not an OS sandbox' in request['instructions']
        assert 'The starting folder is a location, not a read boundary' not in request['instructions']
    if expected == 'readonly':
        assert request['scope']['root'] == target and 'execution' not in request
        assert 'The starting folder is a location, not a read boundary' in request['instructions']
        assert "within the parent's existing read authority" in request['instructions']
        assert 'nothing and widens no authority' in request['instructions']
        assert 'Make no edits or writes' in request['instructions']
        assert not result.get('snapshot_id')


def _schedule_external_writer(ctx, target, monkeypatch, settings, **options):
    from ouroboros.tools import control
    from ouroboros.tools.registry import ToolContext
    from ouroboros.contracts.task_constraint import normalize_task_constraint
    from ouroboros.task_results import write_task_result
    from supervisor.task_dispatch import build_scheduled_task_payload
    from supervisor.events_subagent_admission import _resolve_subagent_constraint

    monkeypatch.setattr(delegate, 'prepare_delegate_start_actor', runtime.prepare_delegate_start_actor)
    monkeypatch.setattr(control, 'load_settings', lambda: settings)
    monkeypatch.setenv('OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS', 'true')
    parent = ToolContext(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root, task_id='parent')
    # Scheduling runs under a persisted parent; access selection cannot invent its billing root.
    write_task_result(ctx.drive_root, 'parent', 'running', root_task_id='parent')
    parent.pending_events = []
    result = control._schedule_task(
        parent, subagent_id='coder', objective='Inspect the source and make the assigned edit.',
        expected_output='Verified result.', write_surface='external_workspace', write_root=target,
        **options)
    events = [e for e in parent.pending_events if e.get('type') == 'schedule_subagent']
    assert len(events) == 1, result
    event = events[0]
    constraint, workspace, mode, refusal = _resolve_subagent_constraint(
        SimpleNamespace(REPO_DIR=ctx.repo_dir, DRIVE_ROOT=ctx.drive_root),
        tid=event['task_id'], requested_constraint=event['task_constraint'],
        workspace_root=event.get('workspace_root', ''), workspace_mode=event.get('workspace_mode', ''),
        base_sha=event.get('base_sha', ''), parent_task_id='parent')
    assert not refusal, refusal
    task = build_scheduled_task_payload({**event, 'tid': event['task_id'],
                                        'desc': event['objective'], 'text': event['objective'],
                                        'task_constraint': constraint, 'workspace_root': workspace,
                                        'workspace_mode': mode,
                                        'parent_id': 'parent'})
    assert task['task_constraint']['surface'] == 'external_workspace'
    ctx.task_id = task['id']
    ctx.task_metadata = task['metadata']
    ctx.task_contract = task['task_contract']
    ctx.task_constraint = normalize_task_constraint(task['task_constraint'])
    ctx.workspace_mode = task['workspace_mode']
    ctx.workspace_root = task['workspace_root']
    return task


@pytest.mark.parametrize('lower,expected', [(None, 'full'), ('workspace_write', 'workspace_write'), ('readonly', 'readonly')])
def test_schedule_snapshot_reaches_actor_first_post(full_run, monkeypatch, lower, expected):
    from ouroboros.subagent_bootstrap import bootstrap_before_context

    ctx, target, facts = full_run
    settings = _settings()
    task = _schedule_external_writer(ctx, target, monkeypatch, settings, **({'access': lower} if lower else {}))
    assert task['configured_subagent']['access'] == expected
    settings['OUROBOROS_SUBAGENTS']['items'][0]['access'] = 'workspace_write'
    answer = bootstrap_before_context(ctx, task, SimpleNamespace(executor='harness', blocked=False))
    assert answer, getattr(ctx, '_configured_startup_refusal', None)
    assert json.loads(answer)['status'] == 'configured_session_started', answer
    assert len(facts['requests']) == 1
    assert facts['requests'][0][0]['access'] == expected


def test_scheduled_in_place_git_writer_can_continue_in_ask_mode(tmp_path, monkeypatch):
    from ouroboros import delegate_custody as custody
    from ouroboros.subagent_bootstrap import bootstrap_before_context
    from tests._workspace_git import git_repository

    folder = git_repository(tmp_path / "git-writer").resolve()
    ctx, engine, _ = _consumer(tmp_path, monkeypatch, "workspace_write", workspace=folder)
    settings = _settings("workspace_write")
    monkeypatch.setattr("ouroboros.settings_integrity.runtime_catalog_settings", lambda *, settings_reader=None: settings)
    task = _schedule_external_writer(ctx, str(folder), monkeypatch, settings, workspace="in_place")
    answer = bootstrap_before_context(ctx, task, SimpleNamespace(executor="harness", blocked=False))
    assert answer, getattr(ctx, "_configured_startup_refusal", None)
    initial = json.loads(answer)
    assert initial["status"] == "configured_session_started" and initial["startup"]["workspace"] == "in_place", initial
    run_id = initial["startup"]["run_id"]
    [writer] = engine.starts
    assert (writer["access"], writer["mode"]) == ("workspace_write", "agent")
    assert writer["execution"] == {"isolation": "live", "delegated": True, "workspaceRoot": str(folder)}
    marker = folder / "result.txt"
    marker.write_bytes(b"already in the writer's folder\r\n")
    assert custody.emit(ctx.drive_root, custody.SETTLED, {"run_id": run_id, "state": "succeeded"})
    custody._CUSTODY.clear()

    handler = _start_handler()
    followup = {"continue_from": run_id, "mode": "ask", "prompt": "Summarize result.txt."}
    registrations = list(engine.registered)
    refused = json.loads(handler(ctx, **followup, workspace="in_place"))
    assert (refused["status"], refused["reason"]) == ("refused", "workspace_in_place_unavailable"), refused
    assert refused["definitely_unrun"] is True and engine.starts == [writer] and engine.registered == registrations

    second = json.loads(handler(ctx, **followup))
    assert second["status"] == "started" and not second.get("snapshot_id"), second
    _, reader = engine.starts
    assert (reader["access"], reader["mode"], reader["continueFrom"]) == ("readonly", "ask", run_id)
    assert reader["execution"] == {"isolation": "envelope", "delegated": False}
    assert Path(reader["scope"]["root"]) == folder and followup["prompt"] in reader["prompt"]
    assert marker.read_bytes() == b"already in the writer's folder\r\n"


def test_lowering_and_legacy_snapshots_never_widen():
    from ouroboros.subagents import delegated_run_shape

    lower, _ = runtime.select_subagent_snapshot(_settings('workspace_write'), subagent_id='coder')
    assert runtime.validate_subagent_snapshot(lower, access='workspace_write')['access'] == 'workspace_write'
    assert runtime.validate_subagent_snapshot(lower, access='inherit') == lower
    readonly = runtime.validate_subagent_snapshot(lower, access='readonly')
    assert runtime.validate_subagent_snapshot(readonly, access='inherit') == readonly
    assert runtime.validate_subagent_snapshot(readonly, access='workspace_write')['access'] == 'readonly'
    # An explicit read-only lowering stays read-only whatever the assignment (#1609).
    assert delegated_run_shape(False, readonly['access']).access == 'readonly'
    legacy = {key: value for key, value in lower.items() if key != 'access'}
    assert runtime.validate_subagent_snapshot(legacy).get('access', 'workspace_write') == 'workspace_write'
    assert runtime.validate_subagent_snapshot(legacy, access='inherit') == legacy
    with pytest.raises(runtime.SubagentSelectionError, match='subagent_access_invalid'):
        runtime.validate_subagent_snapshot(lower, access='full')


@pytest.mark.parametrize('configured', [False, True])
def test_retry_cannot_silently_drop_a_new_access_choice(full_run, monkeypatch, configured):
    ctx, _, facts = full_run
    if configured:
        ctx._configured_actor_bootstrap = {'selected_subagent_id': 'coder'}
    out = delegate_payload(runtime.delegate_start_entry(ctx, 'Recover.', retry_of='old', access='readonly'))
    assert out['reason'] == 'retry_selector_conflict'
    assert not facts['requests'] and not facts['trust_posts']


@pytest.mark.parametrize('geometry', [
    {'directory_strategy': 'copy', 'scope_paths': ['.']},
    {'root': 'skill_payload', 'bucket': 'external', 'skill_name': 'alpha'},
])
def test_lowered_readonly_refuses_write_geometry_before_post(full_run, monkeypatch, geometry):
    ctx, _, facts = full_run
    monkeypatch.setattr(delegate, 'prepare_delegate_start_actor', runtime.prepare_delegate_start_actor)
    snapshot, _ = runtime.select_subagent_snapshot(_settings(), subagent_id='coder', access='readonly')
    result = delegate_payload(runtime.exact_start(ctx, 'Read only.', {'snapshot': snapshot, **geometry}))
    assert result['reason'] in {'directory_execution_unavailable', 'payload_delegation_forbidden'}
    assert result['definitely_unrun'] is True
    assert not facts['requests'] and not facts['trust_posts']


@pytest.mark.parametrize("geometry", [
    pytest.param({"directory_strategy": "copy", "scope_paths": ["sample-folder"]}, id="copy"),
    pytest.param({"directory_strategy": "direct", "scope_paths": ["sample-folder"]}, id="direct-footprint"),
    pytest.param({"directory_strategy": "copy", "scope_paths": []}, id="invalid-copy"),
])
def test_explicit_ask_refuses_its_own_directory_options_before_a_folderless_start(tmp_path, monkeypatch, geometry):
    monkeypatch.setattr(delegate, "prepare_delegate_start_actor", runtime.prepare_delegate_start_actor)
    scratch, metadata = _sample_inputs(tmp_path)
    originals = _scratch_files(scratch)
    _, engine, start = _consumer(tmp_path, monkeypatch, "workspace_write", metadata=metadata)

    result = start(mode="ask", input_files=[_task_input("notes.txt")], **geometry)

    _assert_unstaged_refusal(result, scratch, originals, engine, "omit directory_strategy and scope_paths",
                             detail="mode='ask' is read-only")
    assert result["host_code"] == "TOOL_ARG_ERROR", result


def _ordinary_folder_writer(tmp_path, monkeypatch, **placement):
    from ouroboros.contracts.task_constraint import TaskConstraint

    folder = (tmp_path / "ordinary-folder").resolve()
    (folder / SAMPLE_MARKER).parent.mkdir(parents=True)
    (folder / SAMPLE_MARKER).write_bytes(b"original\r\n")
    monkeypatch.setattr(delegate, "prepare_delegate_start_actor", runtime.prepare_delegate_start_actor)
    ctx, engine, _ = _consumer(tmp_path, monkeypatch, "workspace_write", workspace=folder)
    ctx.task_constraint = TaskConstraint(mode="acting_subagent", surface="external_workspace", write_root=str(folder))
    start = _configured_start(ctx, **placement)
    return ctx, engine, start, folder


@pytest.fixture
def configured_folder_writer(tmp_path, monkeypatch):
    return _ordinary_folder_writer(tmp_path, monkeypatch, directory_strategy="copy", scope_paths=["sample-folder"])


def _settle_run(ctx, result):
    from ouroboros import delegate_custody as custody

    assert result["status"] == "started", result
    assert custody.emit(ctx.drive_root, custody.SETTLED, {"run_id": result["run_id"], "state": "succeeded"})
    custody._CUSTODY.clear()
    return result["run_id"]


@pytest.mark.parametrize("placement, conflicting, fields", [
    pytest.param({"directory_strategy": "direct"}, {"directory_strategy": "copy", "scope_paths": ["."]},
                 ("directory_strategy",), id="direct"),
    pytest.param({"scope_paths": []}, {"scope_paths": ["."]}, ("scope_paths",), id="empty-footprint"),
    pytest.param({"directory_strategy": "direct", "scope_paths": []}, {"directory_strategy": "copy", "scope_paths": ["."]},
                 ("directory_strategy", "scope_paths"), id="both"),
])
def test_configured_writer_replacement_keeps_explicit_folder_defaults(tmp_path, monkeypatch, placement, conflicting, fields):
    ctx, engine, start, folder = _ordinary_folder_writer(tmp_path, monkeypatch, **placement)
    _settle_run(ctx, start())
    [first] = engine.starts
    registrations = list(engine.registered)

    refused = start(prompt="", **conflicting)
    assert (refused["status"], refused["reason"]) == ("refused", "directory_execution_unavailable"), refused
    assert refused["definitely_unrun"] is True and engine.starts == [first] and engine.registered == registrations
    assert all(field in refused["detail"] for field in fields), refused

    replaced = start(prompt="")
    assert replaced["status"] == "started", replaced
    _, second = engine.starts
    for request in (first, second):
        assert Path(request["scope"]["root"]) == folder
        assert request["execution"]["isolation"] == "live"
        assert request["execution"].get("scopePaths") == placement.get("scope_paths")


@pytest.mark.parametrize("continue_run", [False, True], ids=["replace", "continue"])
def test_configured_copy_accepts_the_equivalent_scope_spelling_only(tmp_path, monkeypatch, continue_run):
    ctx, engine, start, folder = _ordinary_folder_writer(
        tmp_path, monkeypatch, directory_strategy="copy", scope_paths=["./docs"])
    (folder / "docs").mkdir()
    run_id = _settle_run(ctx, start())
    [first] = engine.starts
    assert first["execution"]["scopePaths"] == ["docs"]
    registrations = list(engine.registered)
    followup = {"continue_from": run_id, "prompt": "Keep working."} if continue_run else {"prompt": ""}

    refused = start(**followup, scope_paths=["sample-folder"])
    assert (refused["status"], refused["reason"]) == ("refused", "directory_execution_unavailable"), refused
    assert refused["definitely_unrun"] is True and engine.starts == [first] and engine.registered == registrations

    result = start(**followup, scope_paths=["docs"])
    assert result["status"] == "started", result
    _, second = engine.starts
    assert Path(second["scope"]["root"]) == folder
    assert second["execution"]["isolation"] == "envelope" and second["execution"]["scopePaths"] == ["docs"]
    assert second.get("continueFrom") == (run_id if continue_run else None)


def test_assigned_agent_preserves_explicit_mode_on_a_readonly_row(tmp_path, monkeypatch):
    _, metadata = _sample_inputs(tmp_path)
    ctx, engine, _ = _consumer(tmp_path, monkeypatch, "readonly", metadata=metadata)
    start = _configured_start(ctx, delegated_mode="agent")
    result = start()
    assert result["status"] == "started", result
    [request] = engine.starts
    assert (request["access"], request["mode"]) == ("readonly", "agent")

    for options, mode in (({}, "agent"), ({"mode": "ask"}, "ask"), ({}, "ask")):
        run_id = _settle_run(ctx, result)
        result = start(continue_from=run_id, **options)
        assert result["status"] == "started" and not result.get("snapshot_id"), result
        request = engine.starts[-1]
        assert (request["access"], request["mode"], request["continueFrom"]) == ("readonly", mode, run_id)
        assert "execution" not in request and not engine.grants


def test_fresh_ask_leaves_the_configured_writers_copy_options_behind(configured_folder_writer):
    _, engine, start, folder = configured_folder_writer

    result = start(mode="ask")

    assert result["status"] == "started", result
    [request] = engine.starts
    assert (request["access"], request["mode"]) == ("readonly", "ask")
    assert "execution" not in request and "DIRECTORY COPY" not in request["instructions"]
    assert Path(request["scope"]["root"]) == folder


def test_configured_writer_refuses_a_conflicting_scope_instead_of_swapping_it_silently(configured_folder_writer):
    _, engine, start, folder = configured_folder_writer

    result = start(scope_paths=["another-folder"])

    assert (result["status"], result["reason"]) == ("refused", "directory_execution_unavailable"), result
    assert result["definitely_unrun"] is True and not result.get("run_id"), result
    assert "scope_paths" in result["detail"], result
    assert not engine.starts and not engine.registered
    assert (folder / SAMPLE_MARKER).read_bytes() == b"original\r\n"


@pytest.mark.parametrize("lowering", [
    pytest.param({"mode": "ask"}, id="ask"),
    pytest.param({"access": "readonly"}, id="access"),
])
def test_configured_directory_writer_can_continue_readonly_without_inheriting_copy_options(configured_folder_writer, lowering):
    from ouroboros import delegate_custody as custody

    ctx, engine, start, folder = configured_folder_writer
    first = start()
    assert first["status"] == "started", first
    [writer] = engine.starts
    assert (writer["access"], writer["mode"]) == ("workspace_write", "agent")
    assert writer["execution"] == {"isolation": "envelope", "delegated": True, "workspaceKind": "directory",
                                   "scopePaths": ["sample-folder"]}
    assert custody.replay(ctx.drive_root)[first["run_id"]].authority_source == "acting_constraint"
    assert custody.emit(ctx.drive_root, custody.SETTLED, {"run_id": first["run_id"], "state": "succeeded"})
    custody._CUSTODY.clear()

    followup = {"continue_from": first["run_id"], "prompt": "Summarize the original sample.", **lowering}
    registrations = list(engine.registered)
    for geometry in ({"directory_strategy": "copy"}, {"scope_paths": ["sample-folder"]}):
        refused = start(**followup, **geometry)
        assert refused["status"] == "refused" and refused["reason"] == "directory_execution_unavailable", refused
        assert refused["definitely_unrun"] is True and "omit directory_strategy and scope_paths" in refused["detail"]
        assert engine.starts == [writer] and engine.registered == registrations

    second = start(**followup)
    assert second["status"] == "started" and second["continuation"]["prior_access"] == "workspace_write", second
    _, reader = engine.starts
    assert (reader["access"], reader["mode"], reader["continueFrom"]) == ("readonly", "ask", first["run_id"])
    assert reader["execution"] == {"isolation": "envelope", "delegated": False}
    assert Path(reader["scope"]["root"]) == folder and followup["prompt"] in reader["prompt"]
    if "access" in lowering:
        assert custody.emit(ctx.drive_root, custody.SETTLED, {"run_id": second["run_id"], "state": "succeeded"})
        custody._CUSTODY.clear()
        third = start(continue_from=second["run_id"], prompt="Read the sample again.")
        assert third["status"] == "started" and third["continuation"]["prior_access"] == "readonly", third
        later = engine.starts[-1]
        assert (later["access"], later["mode"], later["continueFrom"]) == ("readonly", "ask", second["run_id"])
        assert "workspaceKind" not in later.get("execution", {}) and not later.get("execution", {}).get("delegated")
    assert (folder / SAMPLE_MARKER).read_bytes() == b"original\r\n"


@pytest.mark.parametrize('route', ['codex', 'cursor', 'agy'])
def test_full_route_health_requires_advertised_full(route):
    from ouroboros.subagent_route_health import route_health
    from ouroboros.subagents import delegated_run_shape

    gateway = SimpleNamespace(engine_version='3.12.1', quota_snapshots=lambda: [],
        agent_capabilities=lambda: {'harnesses': [{'id': route, 'accessProfilesSupported': ['external_sandbox_full']}]})
    assert route_health(gateway, route, delegated_run_shape(True, 'full'))[0] == 'access_profile_unsupported:full'
    assert route_health(gateway, route, delegated_run_shape(True, 'workspace_write')) == ('', '')


def test_converting_a_session_reviewer_to_api_drops_only_its_session_access():
    """A review pool seat IS its catalog row: the wait card's ``reviewer:<id>``
    changes that row's route (a session row becomes an API row without a session
    access profile) and leaves the mark and every other field as saved."""
    from ouroboros.model_slots import apply_model_role_override

    actor = {**_settings('full')['OUROBOROS_SUBAGENTS']['items'][0], 'review_eligible': True}
    original = {'OUROBOROS_SUBAGENTS': json.dumps({'enabled': True, 'items': [actor]})}
    saved = apply_model_role_override(original, role='reviewer:coder', model='openai::review',
                                      credential_profile_id='', use_local=False)
    rows = json.loads(saved['OUROBOROS_SUBAGENTS'])['items']
    assert len(rows) == 1 and 'OUROBOROS_REVIEWER_SLOTS' not in saved
    assert rows[0]['route'] == {'kind': 'api_model', 'target_id': 'openai::review'}
    assert 'access' not in rows[0]
    assert {key: rows[0][key] for key in ('subagent_id', 'recommended_use', 'effort', 'review_eligible')} == {
        'subagent_id': 'coder', 'recommended_use': actor['recommended_use'], 'effort': 'max', 'review_eligible': True}
