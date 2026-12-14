"""Owner process verbs work before onboarding without an unconsumed chat bus."""

from tests import _dialogue as dialogue_test
from ouroboros.delegate_recovery import active_restart_transaction
from types import SimpleNamespace
import threading

import pytest
from starlette.applications import Starlette
from starlette.routing import Route, WebSocketRoute
from starlette.testclient import TestClient
from tests.test_launcher_handoff_stop import native_guard  # noqa: F401



@pytest.mark.parametrize('case', ['unmanaged', 'missing', 'error'])
def test_runtime_branch_defaults_preserve_managed_choices_and_fallback(monkeypatch, case):
    import server
    from supervisor import git_ops

    calls = []

    def branches(repo):
        calls.append(repo)
        if case == 'error':
            raise RuntimeError('manifest unavailable')
        return 'custom-dev', 'custom-stable'

    monkeypatch.setattr(server, '_LAUNCHER_MANAGED', case != 'unmanaged')
    if case == 'missing':
        monkeypatch.delattr(git_ops, 'managed_branch_defaults')
    else:
        monkeypatch.setattr(git_ops, 'managed_branch_defaults', branches)
    expected = ('custom-dev', 'custom-stable') if case == 'custom' else ('ouroboros', 'ouroboros-stable')
    assert server._runtime_branch_defaults() == expected
    assert calls == ([server.REPO_DIR] if case in {'custom', 'error'} else [])


@pytest.fixture
def startup_controls(native_guard, tmp_path, monkeypatch):  # noqa: F811 - imported fixture
    import server
    from ouroboros import store
    from ouroboros.gateway.control import api_command
    from ouroboros.gateway.ws import ws_endpoint
    from supervisor import message_bus, state, workers, git_ops

    data, repo = tmp_path / 'data', tmp_path / 'repo'
    repo.mkdir(); data.mkdir()
    # Receipt creation probes the Windows drive type via WinDLL. Supply this
    # fixture's local-disk fact; keep real SQLite I/O and the native-effect fence.
    monkeypatch.setattr(store, '_windows_filesystem', lambda _path: 'fixed')
    monkeypatch.setattr(server, 'DATA_DIR', data)
    monkeypatch.setattr(server, 'REPO_DIR', repo)
    monkeypatch.setattr(server, '_supervisor_thread', None)
    monkeypatch.setattr(server, '_supervisor_ready', threading.Event())
    monkeypatch.setattr(server, '_consciousness', None)
    # Every routing test gets an inert stop, including the startup fallback
    # when a ready fake bridge has no .panic. safe_test alone cannot stop os._exit.
    execute_panic = server._execute_panic_stop
    panic_requested = threading.Event()
    monkeypatch.setattr(server, '_execute_panic_stop', lambda *a: panic_requested.set())
    monkeypatch.setattr('ouroboros.panic_source.record_source', lambda *a, **kw: None)
    monkeypatch.setattr(server, '_restart_requested', threading.Event())
    monkeypatch.setattr(server, '_owner_restart_requested', threading.Event())
    from ouroboros import server_process, server_restart
    monkeypatch.setattr(server_restart, 'DATA_DIR', data)
    monkeypatch.setattr(server_restart, '_OWNER_STOP_BEGAN', threading.Event())
    monkeypatch.setattr(server_restart, '_LAST_RETURN_TX', {'id': ''})
    monkeypatch.setattr(server_restart, '_LAST_RETURNING', set())
    monkeypatch.setattr(server_restart, '_owner_restart_requested', server._owner_restart_requested)
    monkeypatch.setattr(server_process, '_restart_requested', server._restart_requested)
    monkeypatch.setattr(server_process, '_owner_restart_requested', server._owner_restart_requested)
    monkeypatch.setattr(message_bus, '_BRIDGE', None)
    monkeypatch.setattr(message_bus, 'DATA_DIR', data)
    monkeypatch.setattr(workers, 'RUNNING', {})
    for name in ('DRIVE_ROOT', 'STATE_PATH', 'STATE_LAST_GOOD_PATH', 'STATE_LOCK_PATH'):
        monkeypatch.setattr(state, name, getattr(state, name))
    for name in ('DRIVE_ROOT', 'REPO_DIR', 'REMOTE_URL', 'BRANCH_DEV', 'BRANCH_STABLE'):
        monkeypatch.setattr(git_ops, name, getattr(git_ops, name))
    app = Starlette(routes=[Route('/api/command', api_command, methods=['POST']), WebSocketRoute('/ws', ws_endpoint)])
    app.state.startup_owner_command = server._startup_owner_command
    app.state.drive_root = data  # as server.py pins it: a door and its stop keep one data folder (#5015)
    try:
        with TestClient(app) as client:
            yield SimpleNamespace(server=server, client=client, app=app, data=data, repo=repo,
                                  panic_requested=panic_requested, execute_panic=execute_panic)
    finally:
        for thread in threading.enumerate():
            if thread.name in {'startup-owner-restart', 'panic-ingress'}:
                thread.join(timeout=5)
                assert not thread.is_alive()


@pytest.fixture(params=['absent', 'initializing_at_admission', 'initializing_after_admission', 'dead_with_stale_bridge'])
def startup_without_consumer(startup_controls, monkeypatch, request):
    """A real thread is not a consumer until it has a published bridge."""
    from supervisor import message_bus

    obj = startup_controls
    release = threading.Event()
    thread = threading.Thread(target=release.wait)
    bridge = message_bus.LocalChatBridge()
    if request.param == 'initializing_at_admission':
        thread.start()
        monkeypatch.setattr(obj.server, '_supervisor_thread', thread)

    def admit(command, **kwargs):
        action = obj.server._startup_owner_command(command, **kwargs)
        if request.param in {'initializing_after_admission', 'dead_with_stale_bridge'}:
            thread.start()
            monkeypatch.setattr(obj.server, '_supervisor_thread', thread)
            if request.param == 'dead_with_stale_bridge':
                release.set()
                thread.join(timeout=2)
                assert not thread.is_alive()
                monkeypatch.setattr(message_bus, '_BRIDGE', bridge)
        return action

    obj.app.state.startup_owner_command = admit
    try:
        yield obj
        assert bridge.get_updates(0, timeout=0) == [], 'a stale bridge must not receive the command'
    finally:
        release.set()
        if thread.ident is not None:
            thread.join(timeout=2)
        assert not thread.is_alive()


def test_onboarding_restart_uses_existing_restart_transaction_and_exit_signal(startup_without_consumer, monkeypatch):
    obj = startup_without_consumer
    calls = []
    from ouroboros import server_restart
    monkeypatch.setattr(server_restart, '_safe_restart_serialized',
                        lambda fn, **kw: calls.append(('checked', kw)) or (True, 'ok'))
    monkeypatch.setattr(server_restart, '_stop_owned_work', lambda ctx: calls.append(('stopped', ctx.RUNNING)))
    response = obj.client.post('/api/command', json={'cmd': '/restart'})
    assert response.status_code == 200 and response.json() == {'status': 'ok'}
    assert calls == [('checked', {'reason': 'owner_restart', 'unsynced_policy': 'rescue_and_reset'}), ('stopped', {})]
    assert obj.server._restart_requested.is_set() and obj.server._owner_restart_requested.is_set()
    assert obj.server.RESTART_EXIT_CODE == 42
    assert active_restart_transaction(obj.data)["door"] == "owner_restart"
    assert not (obj.data / 'state/panic_stop.flag').exists()
    assert not (obj.data / 'settings.json').exists()
    from supervisor import state, git_ops
    assert state.DRIVE_ROOT == git_ops.DRIVE_ROOT == obj.data
    assert git_ops.REPO_DIR == obj.repo


@pytest.mark.parametrize(("surface", "thread_alive"), [
    ('http', True),
    ('ws', False),
    ('ws_chat', True),
    ('ws_chat_files', False),
])
def test_restart_during_initialization_does_not_queue_to_published_bridge(
        startup_controls, monkeypatch, thread_alive, surface):
    """Publishing the bridge precedes recovery; only a ready loop can consume Restart. The composer
    sends Restart typed beside a staged file as the exact command (chat_attachments.composerText):
    the startup door still takes it, and its file stays on the one accepted row."""
    from supervisor import message_bus
    from ouroboros import chat_uploads, server_restart
    from ouroboros.gateway import ws as ws_gateway
    from tests.test_chat_attachments import PNG

    obj = startup_controls
    monkeypatch.setattr(ws_gateway, 'DATA_DIR', obj.data)
    _path, staged = chat_uploads.store_upload(PNG, 'photo.png', data_dir=obj.data, pending=True)
    release = threading.Event()
    thread = threading.Thread(target=release.wait)
    thread.start()
    monkeypatch.setattr(obj.server, '_supervisor_thread', thread)
    bridge = message_bus.LocalChatBridge()
    monkeypatch.setattr(message_bus, '_BRIDGE', bridge)
    monkeypatch.setattr(server_restart, '_safe_restart_serialized', lambda *a, **kw: (True, 'ok'))
    stopped = []
    did_stop = threading.Event()
    monkeypatch.setattr(server_restart, '_stop_owned_work', lambda ctx: (stopped.append(ctx.RUNNING), did_stop.set()))
    if not thread_alive:
        release.set()
        thread.join(timeout=2)
        assert not thread.is_alive()
    try:
        if surface == 'http':
            response = obj.client.post('/api/command', json={'cmd': '/restart'})
            assert response.status_code == 200 and response.json() == {'status': 'ok'}
        else:
            with obj.client.websocket_connect('/ws') as socket:
                socket.send_json({'type': 'command', 'cmd': '/restart'} if surface == 'ws'
                                 else {'type': 'chat', 'content': ' /ReStArT '} if surface == 'ws_chat'
                                 else {'type': 'chat', 'content': '/restart', 'client_message_id': 'with-file', 'attachments': [
                                     {'filename': staged['upload'], 'display_name': 'photo.png', 'mime': 'image/png'}]})
                # Ordered durable chat/file acceptance precedes this door. Allow its
                # disk work on a loaded host; the fake supervisor stays blocked throughout.
                assert did_stop.wait(10), 'Restart remained behind the initializing supervisor'
        assert stopped == [{}]
        if surface == 'ws_chat_files':
            from ouroboros import dialogue_retry

            dialogue_retry.drain()  # a best-effort reply that met the restart's writes lands from the retry buffer
            rows = dialogue_test.log_rows(obj.data / 'logs/chat.jsonl')
            (row,) = [item for item in rows if item['direction'] == 'in']
            assert (row['text'], row['client_message_id']) == ('/restart', 'with-file')
            assert [ref['upload'] for ref in row['attachments']] == [staged['upload']], 'the file rides the accepted row'
            assert any(item.get('type') == 'command_reply' and item['origin_message_ref']['client_message_id'] == 'with-file'
                       for item in rows), "the door's reply answers that row"
        assert obj.server._restart_requested.wait(10) and obj.server._owner_restart_requested.is_set()
        assert active_restart_transaction(obj.data)["door"] == "owner_restart"
        assert bridge.get_updates(0, timeout=0) == []
    finally:
        release.set()
        thread.join(timeout=2)
        assert not thread.is_alive()


def test_onboarding_panic_runs_real_panic_marker_and_exit_99(startup_without_consumer, monkeypatch):
    obj = startup_without_consumer
    exits, stops = [], []
    panic_finished = threading.Event()
    from ouroboros import config, delegate_recovery, install_identity, peer_ssh, peer_ssh_exec, remote_stops, server_control
    from ouroboros.startup_historical_audit import audit
    from tests.launcher_network_guard import deny_real_network

    # The door and its background owners must see the same empty installation.
    data, current = obj.data.resolve(), threading.current_thread
    monkeypatch.setenv('OUROBOROS_DATA_DIR', str(data))
    monkeypatch.setattr(install_identity, '_CANONICAL_ROOTS', {})
    monkeypatch.setenv('OUROBOROS_SETTINGS_PATH', str(data / 'settings.json'))
    monkeypatch.setenv('OUROBOROS_ENGINE_CONNECTIONS', '[]')
    monkeypatch.setattr(config, 'SETTINGS_PATH', data / 'settings.json')
    forward_closes, remote_checks, ownership_checks, remote_dispatches = [], [], [], []

    def observe_root_call(calls, fn):
        def call(root):
            observation = [current(), None]
            calls.append(observation)  # record attempts even when Panic catches a failure
            assert root.resolve() == data == install_identity.canonical_root()
            observation[1] = fn(root)
            return observation[1]
        return call

    require_owned_root = install_identity.require_owned_root

    def observe_ownership(path):
        ownership_checks.append(current())
        return require_owned_root(path)

    def deny_remote_dispatch(root):
        remote_dispatches.append((current(), root))
        raise AssertionError('An empty install has no remote work to stop')

    monkeypatch.setattr(install_identity, 'require_owned_root', observe_ownership)
    monkeypatch.setattr(remote_stops, 'close_forwards', observe_root_call(forward_closes, remote_stops.close_forwards))
    monkeypatch.setattr(delegate_recovery, 'remote_engines_named',
                        observe_root_call(remote_checks, delegate_recovery.remote_engines_named))
    monkeypatch.setattr(remote_stops, 'panic_stop_work', deny_remote_dispatch)
    # The deployment policy and in-process SSH handles are not scoped by DATA_DIR.
    monkeypatch.setattr('ouroboros.execution_domain.panic_scope', lambda: False)
    monkeypatch.setattr(peer_ssh, '_ACTIVE_HOLDERS', frozenset())
    monkeypatch.setattr(peer_ssh_exec, '_ACTIVE_SUBPROCS', frozenset())
    monkeypatch.setattr(audit, 'stop', lambda: None)
    monkeypatch.setattr('ouroboros.maintenance.child.stop', lambda: None)
    monkeypatch.setattr('ouroboros.storage.count.stop', lambda: None)
    monkeypatch.setattr('ouroboros.storage_free.free.stop', lambda: None)
    monkeypatch.setattr('ouroboros.process_scope.panic_scope_census', lambda *a: [])
    monkeypatch.setattr(server_control, 'stop_restart_successor', lambda: [])
    monkeypatch.setattr('ouroboros.tools.shell.kill_all_tracked_subprocesses', lambda **kw: [])
    monkeypatch.setattr('ouroboros.workspace_executor.kill_all_foreground', lambda *a, **kw: [])
    monkeypatch.setattr('ouroboros.tools.services.kill_all_services', lambda *a, **kw: [])
    monkeypatch.setattr('ouroboros.local_model.get_manager', lambda **kw: SimpleNamespace(
        panic_stop=lambda **kw: [], stop_server=lambda: None))
    monkeypatch.setattr('supervisor.evolution_lifecycle.complete_evolution_campaign', lambda *a, **kw: {})
    monkeypatch.setattr('ouroboros.post_task_evolution.drop_pending_request', lambda *a, **kw: None)
    monkeypatch.setattr('ouroboros.extension_companion.panic_kill_all', lambda **kw: [])
    child = SimpleNamespace(pid=4321)
    monkeypatch.setattr('multiprocessing.active_children', lambda: [child])
    monkeypatch.setattr('supervisor.worker_pool_lifecycle.kill_worker_tree',
                        lambda pid, panic_process=None: stops.append(('native_worker', current(), pid,
                                                                     panic_process is child)) or {'requested': True})
    monkeypatch.setattr('ouroboros.platform_layer.kill_process_on_port', lambda port: stops.append(('port', port)))
    monkeypatch.setattr('ouroboros.claudexor_daemon.get_owned_daemon',
                        lambda **kw: SimpleNamespace(
                            panic_stop=lambda *, request_only: stops.append(('daemon_request', current(), request_only)) or [],
                            stop_outcome=lambda: stops.append(('daemon', current()))))
    monkeypatch.setattr('supervisor.workers.kill_workers', lambda **kw: stops.append(('workers', kw)))
    monkeypatch.setattr(server_control.os, '_exit', lambda code: (exits.append((current(), code)), panic_finished.set()))
    # Panic stops the room history reader the module publishes: here this test's own inert one. A reader
    # an earlier test's server published is that test's to stop and unpublish (#4877), not this Panic's.
    from ouroboros.gateway import history_reader as room_history
    reader_stops = []
    monkeypatch.setattr(room_history, 'reader', SimpleNamespace(stop=lambda: reader_stops.append(current())))
    # Only PanicIngress.request and its descendants own these starts. The ASGI portal
    # and the fixture's dummy supervisor are not owned by the stop.
    request = server_control.PanicIngress.request
    start = threading.Thread.start
    request_scope = threading.local()
    ingress_calls, owned = [], []

    def observe_request(door, *args, **kwargs):
        assert (kwargs.get('data_dir') or door._data_dir).resolve() == data
        ingress_calls.append(current())
        request_scope.active = True
        try:
            return request(door, *args, **kwargs)
        finally:
            request_scope.active = False

    def track_start(thread, *args, **kwargs):
        parent = current()
        if getattr(request_scope, 'active', False) or parent in owned:
            owned.append(thread)
            stops.append(('dispatch', parent, thread))
        return start(thread, *args, **kwargs)

    with monkeypatch.context() as patch, deny_real_network() as network_attempts:
        patch.setattr(server_control.PanicIngress, 'request', observe_request)
        patch.setattr(threading.Thread, 'start', track_start)
        patch.setattr(obj.server, '_execute_panic_stop', obj.execute_panic)
        try:
            response = obj.client.post('/api/command', json={'cmd': '/panic'})
        finally:
            timely_exit = panic_finished.wait(5)
            # Registration precedes start. After the request returns, joining a parent
            # before its children makes it safe to drain this growing list in order.
            # An independent safe_test deadline, not an in-process timeout, contains hangs.
            for thread in owned:
                if thread.ident is not None:  # a failed start has no running thread to join
                    thread.join()
    assert timely_exit, 'Panic did not reach the inert exit boundary'
    assert not network_attempts, 'Panic tried real network I/O in a fresh install'
    assert not remote_dispatches, 'Panic dispatched remote work in a fresh install'
    assert response.status_code == 200 and response.json() == {'status': 'ok', 'persisted': True}  # saved (#5015)
    [ingress] = ingress_calls
    [(coordinator, code)] = exits
    assert code == 99 and ('dispatch', ingress, coordinator) in stops
    assert (obj.data / 'state/panic_stop.flag').read_text(encoding="utf-8") == 'panic'
    assert reader_stops == [coordinator], 'Panic requests the room history reader stop exactly once'
    [(forward_owner, outcome)] = forward_closes
    [(remote_owner, named)] = remote_checks
    assert ('dispatch', coordinator, forward_owner) in stops and forward_owner not in ownership_checks
    assert outcome == {'requested': True, 'remote_engines': 0}
    assert ('dispatch', coordinator, remote_owner) in stops and remote_owner is not forward_owner and named is False
    [(request_owner, request_only)] = [event[1:] for event in stops if event[0] == 'daemon_request']
    [settle_owner] = [event[1] for event in stops if event[0] == 'daemon']
    worker = ('native_worker', coordinator, 4321, True)
    assert [event for event in stops if event[0] == 'native_worker'] == [worker]
    assert request_only is True and request_owner is not settle_owner
    assert (stops.index(('dispatch', coordinator, request_owner)) < stops.index(worker)
            < stops.index(('dispatch', coordinator, settle_owner)))
    assert not [event for event in stops if event[0] == 'workers']
    assert not [event for event in stops if event[0] == 'port']  # the exiting server's listeners close with it
    assert not (obj.data / 'settings.json').exists()
    from supervisor import state
    # Before onboarding there is no state to write: Panic never mints one (#1307). The flag is
    # the durable gate; the first real boot writes the disabled controls, then consumes it.
    # This emergency door must not wait for supervisor.state.init to rebind
    # process-global paths merely to kill the already-owned workers.
    assert state.read_state(obj.data).quality == "uninitialized"


@pytest.mark.parametrize('command', ['ordinary chat', '/review', '/restart later'])
def test_unknown_commands_are_not_accepted_without_a_consumer(startup_controls, command):
    obj = startup_controls
    response = obj.client.post('/api/command', json={'cmd': command})
    assert response.status_code == (503 if command.startswith('/panic') else 409)
    assert ('Panic emergency owner' if command.startswith('/panic') else 'provider setup') in response.json()['error']
    assert not obj.panic_requested.is_set()
    assert not obj.server._restart_requested.is_set()
    assert not (obj.data / 'state/panic_stop.flag').exists()


@pytest.mark.parametrize('command', ['/panic', '/restart', 'ordinary chat'])
def test_configured_commands_use_emergency_owner_only_for_panic(startup_controls, monkeypatch, command):
    calls = []
    monkeypatch.setattr(startup_controls.server, '_supervisor_thread', SimpleNamespace(is_alive=lambda: True))
    startup_controls.server._supervisor_ready.set()
    monkeypatch.setattr('supervisor.message_bus._BRIDGE', SimpleNamespace(ui_send=lambda *a, **kw: calls.append((a, kw))))
    response = startup_controls.client.post('/api/command', json={'cmd': command})
    assert response.status_code == 200
    if command == '/panic':
        assert startup_controls.panic_requested.wait(3)
        assert calls == [], 'Panic must never enter ordinary admission'
    else:
        assert len(calls) == 1 and calls[0][0] == (command,)
        assert calls[0][1]['task_metadata']['client_surface'] == {'channel': 'api_command'}
        assert not startup_controls.panic_requested.is_set()
    assert not startup_controls.server._restart_requested.is_set()


@pytest.mark.parametrize('command', ['/panic', '/restart'])
def test_onboarding_finishing_before_background_dispatch_reuses_live_consumer(startup_controls, monkeypatch, command):
    from supervisor import message_bus

    obj = startup_controls
    release = threading.Event()
    thread = threading.Thread(target=release.wait)
    bridge = message_bus.LocalChatBridge()
    monkeypatch.setattr(message_bus, 'log_chat', lambda *a, **kw: None)
    panic = []
    monkeypatch.setattr(obj.server, '_execute_panic_stop',
                        lambda *a: (panic.append('requested'), obj.panic_requested.set()))
    monkeypatch.setattr(obj.server, '_perform_owner_restart', lambda *a: pytest.fail('duplicate direct Restart'))

    def admit(cmd, **kwargs):
        action = obj.server._startup_owner_command(cmd, **kwargs)
        thread.start()
        monkeypatch.setattr(obj.server, '_supervisor_thread', thread)
        monkeypatch.setattr(message_bus, '_BRIDGE', bridge)
        obj.server._supervisor_ready.set()
        return action

    obj.app.state.startup_owner_command = admit
    try:
        response = obj.client.post('/api/command', json={'cmd': command})
        saved = {'persisted': True} if command == '/panic' else {}  # Panic's stop saved for the next start (#5015)
        assert response.status_code == 200 and response.json() == {'status': 'ok', **saved}
        updates = bridge.get_updates(0, timeout=0)
        if command == '/panic':
            # The authenticated emergency door must not wait for the later
            # ordinary consumer to come online or enqueue a duplicate command.
            assert obj.panic_requested.wait(3)
            assert panic == ['requested'] and updates == []
        else:
            assert panic == [] and len(updates) == 1 and updates[0]['message']['text'] == command
            assert updates[0]['message']['task_metadata']['client_surface']['channel'] == 'api_command'
        assert bridge.get_updates(0, timeout=0) == []
        assert not obj.server._restart_requested.is_set()
    finally:
        release.set()
        if thread.ident is not None:
            thread.join(timeout=2)
        assert not thread.is_alive()
    # The Panic door saves its stop itself before it replies; a Restart saves none (#5015).
    assert (obj.data / 'state/panic_stop.flag').exists() is (command == '/panic')


def test_onboarding_restart_refusal_keeps_core_and_source(startup_controls, monkeypatch, caplog):
    obj = startup_controls
    from ouroboros import server_restart
    monkeypatch.setattr(server_restart, '_safe_restart_serialized', lambda *a, **kw: (False, 'update is still resolving'))
    monkeypatch.setattr(server_restart, '_stop_owned_work', lambda ctx: pytest.fail('stopped before gate'))
    response = obj.client.post('/api/command', json={'cmd': '/restart'})
    assert response.status_code == 200  # accepted dispatch; failure remains explicit in lifecycle log
    assert not obj.server._restart_requested.is_set()
    assert not (obj.data / 'state/owner_restart_no_resume.flag').exists()
    assert 'update is still resolving' in caplog.text


@pytest.mark.parametrize('kind', ['same', 'empty', 'unconditioned'])
def test_command_boot_precondition_is_checked_before_enqueue(startup_controls, monkeypatch, kind):
    from ouroboros import server_liveness
    from supervisor import message_bus

    boot = server_liveness.BootDocument()
    monkeypatch.setattr(server_liveness, 'BOOT', boot)
    sent = []
    monkeypatch.setattr(message_bus, '_BRIDGE', SimpleNamespace(ui_send=lambda cmd, **kw: sent.append(cmd)))
    payload = {'cmd': '/bg start'}
    values = {'same': boot.snapshot(jobs=False)['since'], 'changed': 'earlier-generation', 'empty': '', 'wrong_type': []}
    if kind != 'unconditioned':
        payload['if_boot'] = values[kind]
    response = startup_controls.client.post('/api/command', json=payload)
    if kind in {'same', 'unconditioned'}:
        assert response.status_code == 200 and sent == ['/bg start']
        assert response.json() == {'status': 'ok'}
    else:
        assert response.status_code == (409 if kind == 'changed' else 400)
        assert response.json()['accepted'] is False
        assert sent == []


def test_a_gateway_exception_after_enqueue_does_not_claim_refusal(startup_controls, monkeypatch):
    from supervisor import message_bus

    sent = []
    def send(cmd, **kwargs):
        sent.append(cmd)
        raise RuntimeError('post-enqueue diagnostic failed')
    monkeypatch.setattr(message_bus, '_BRIDGE', SimpleNamespace(ui_send=send))
    response = startup_controls.client.post('/api/command', json={'cmd': '/bg start'})
    assert sent == ['/bg start'] and response.status_code == 400
    assert 'accepted' not in response.json(), 'an exception does not undo enqueue'


def test_panic_ignores_an_ordinary_command_boot_precondition(startup_controls, monkeypatch):
    from ouroboros import server_control

    calls = []
    monkeypatch.setattr(server_control, 'request_panic', lambda *a, **kw: calls.append('panic') or True)

    async def saved(**_kw):  # the stubbed request saves nothing; its answer is tested elsewhere (#5015)
        return True

    monkeypatch.setattr(server_control, 'panic_input_confirmed', saved)
    response = startup_controls.client.post('/api/command', json={'cmd': '/panic', 'if_boot': []})
    assert response.status_code == 200 and calls == ['panic']
