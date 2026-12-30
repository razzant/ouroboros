"""The offline report measures the inputs production selects: its tools, caller kind, reserve and room folder."""
import json
import re

import pytest

from devtools.context_fit_report import Unmeasurable, main, report
from tests import _memory_scale_fixture as scale
from tests.test_context_fit_report import fingerprint, offline_fixture

WINDOW, REPLY_CEILING = 250_000, 65_536
# Low cannot start beside Main's 65,536 reply in 150K on this population, Nano can; 40K refuses even Nano's fixed input.
SMALL_WINDOW, REFUSING_WINDOW = 150_000, 40_000
CALL_WINDOW, CALL_RESERVE = 92_000, 10_000


@pytest.fixture(scope='module')
def source(tmp_path_factory):
    """One synthetic install: the scale population plus a room with a registered folder (and its folder)."""
    from ouroboros.projects_registry import create_project

    base = tmp_path_factory.mktemp('fit-source')
    root = scale.write_root(base / 'data')
    folder = base / 'room-folder'
    folder.mkdir()
    chat = create_project(root, 'fit-folder', name='Folder room', working_dir=str(folder))['chat_id']
    offline_fixture(root)
    return root, folder.resolve(), chat


def cli(capsys, root, *args, room=1, mode='low', window=WINDOW, reserve=REPLY_CEILING):
    code = main(['--data', str(root), '--room', str(room), '--window', str(window), '--reserve', str(reserve),
                 '--mode', mode, *args])
    output = capsys.readouterr()
    return code, output.out, output.err


def _current_store_world(root):
    """An admitted child with no room of its own and one real dialogue row written to Main."""
    from ouroboros import dialogue_store, usage_store
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from tests._store_shared import seed_result

    root.mkdir()
    memory = root / 'memory'
    memory.mkdir()
    (memory / 'identity.md').write_text('# Identity\n\nSynthetic offline identity.\n', encoding='utf-8')
    (memory / 'scratchpad.md').write_text('# Scratchpad\n\nSynthetic offline notes.\n', encoding='utf-8')
    project = create_project(root, 'fit-lineage', name='Fitter lineage room')
    # Only the intermediate parent is bound. The dialogue row carries no lineage hints.
    seed_result(root, 'fit-root', {'status': 'running', 'chat_id': 1})
    seed_result(root, 'fit-parent', {'status': 'running', 'chat_id': 1, 'parent_task_id': 'fit-root',
                                   'root_task_id': 'fit-root', 'delegation_role': 'subagent'})
    bind_task_to_project(root, 'fit-parent', project['id'], origin={'absent': 'system'})
    child = {'status': 'pending', 'chat_id': 1, 'parent_task_id': 'fit-parent',
             'root_task_id': 'fit-root', 'delegation_role': 'subagent'}
    seed_result(root, 'fit-child', child)
    dialogue_store.append(root, 'chat', {'chat_id': 1, 'direction': 'out', 'task_id': 'fit-child',
        'text': 'Observation carried by the stored lineage.', 'ts': '2026-10-23T01:02:03+00:00'}, emit_live=False)
    ChronicleStore(root).ensure_activated()
    usage_store.migrate_from_journal(root)
    offline_fixture(root)
    return project, child


def _assert_running_child(dump, project):
    text = dump.read_text(encoding='utf-8')
    # A row from Main maps through its lineage to the parent-bound Project. Only then does
    # running_by_room put the child there; it cannot resolve ancestry on task facts alone.
    here = text.split(f"### Project {project['name']} [chat_id={project['chat_id']}]", 1)[1]
    assert "running get_task_result(task_id='fit-child'): Focus held in the current task body." in here.split('\n### ', 1)[0]


def _running_child(root, child):
    from ouroboros.focus import normalize_focus
    from tests._store_shared import seed_result

    focus = normalize_focus('Focus held in the current task body.', {'reader': 'get_task_result', 'task_id': 'fit-child'},
                            task_id='fit-child', authored_at='2026-10-23T01:02:04+00:00')
    seed_result(root, 'fit-child', {**child, 'status': 'running', 'focus': focus})


def test_cli_reads_current_task_facts_and_parent_lineage_even_with_warm_caches(tmp_path, monkeypatch, capsys):
    from copy import deepcopy
    import os
    from pathlib import Path
    import sqlite3

    from devtools import _context_fit_readonly as readonly
    from ouroboros import config, context, memory_view_job, projects_registry, store, store_bindings, task_store
    from supervisor import message_origin

    root, dump = (tmp_path / 'data').resolve(), tmp_path / 'start.txt'
    project, child = _current_store_world(root)
    _running_child(root, child)
    offline_fixture(root)
    assert projects_registry.RoomResolver(root)('fit-child') == project['chat_id']
    cache_sites = ((projects_registry, '_TASK_LINEAGE'), (projects_registry, '_ROOM_ANSWERS'), (store_bindings, '_HELD'))
    lineage, rooms, bindings = caches = tuple(getattr(module, name) for module, name in cache_sites)
    # The same path/id can be reused for an offline restore. Make the preexisting
    # process caches disagree with the inspected store; they must not decide the measurement.
    key = (str(root), 'fit-child')
    monkeypatch.setitem(lineage, key, {**lineage[key], 'parent_task_id': ''})
    stale_bindings = {}
    monkeypatch.setitem(bindings, str(root), bindings[str(root)]._replace(rows=stale_bindings, recent={}))
    monkeypatch.setitem(rooms, str(root), (stale_bindings, {'fit-child': 0}))
    before, states = fingerprint(root), deepcopy(caches)
    consumers = store, task_store, projects_registry, message_origin
    aliases = tuple(module.open_store for module in consumers)
    environment = os.environ.copy()
    one_read = store_bindings._ONE_READ
    config_state = config.DATA_DIR, config.SETTINGS_PATH, config.load_settings, sqlite3.connect, sqlite3.dbapi2.connect
    monkeypatch.setattr(memory_view_job, 'JOBS_SINCE', 1.0)
    holds_facts = store.holds_facts

    def no_legacy_scan(data):
        if Path(data) == root:
            pytest.fail('existing store did a legacy scan')
        return holds_facts(data)

    monkeypatch.setattr(store, 'holds_facts', no_legacy_scan)
    monkeypatch.setattr(readonly, '_strict_legacy_facts',
                        lambda data: pytest.fail('existing store did a diagnostic legacy scan'))
    capture = context._capture_context_core
    current_reads, read_current = [], store_bindings._current

    def tracked_current(data, key):
        if key == str(root):
            current_reads.append(key)
        return read_current(data, key)

    monkeypatch.setattr(store_bindings, '_current', tracked_current)

    def captured_here(*args, **kwargs):
        assert memory_view_job.JOBS_SINCE is None
        assert message_origin.open_store is aliases[-1]  # its publication path is not part of the report
        return capture(*args, **kwargs)

    monkeypatch.setattr(context, '_capture_context_core', captured_here)

    with store_bindings.one_read():
        outer = one_read.get()
        outer[str(root)] = stale_bindings
        code, out, err = cli(capsys, root, '--json', '--dump', str(dump), mode='max', window=1_000_000)
        assert one_read.get() is outer and outer == {str(root): stale_bindings}
    assert code == 0, err
    assert json.loads(out)['verdict'] == 'fits'
    _assert_running_child(dump, project)
    assert current_reads == [str(root)], 'the capture shares the diagnostic strict projection'

    # Fail after the real capture used the substituted readers and allocated caches.
    def interrupted(*args, **kwargs):
        captured_here(*args, **kwargs)
        raise RuntimeError('synthetic failed capture')

    def restored():
        assert tuple(module.open_store for module in consumers) == aliases
        assert (config.DATA_DIR, config.SETTINGS_PATH, config.load_settings, sqlite3.connect,
                sqlite3.dbapi2.connect) == config_state
        assert os.environ == environment
        assert memory_view_job.JOBS_SINCE == 1.0 and root not in readonly._GUARDED
        assert store_bindings._ONE_READ is one_read and one_read.get() is None
        for (module, name), cache, state in zip(cache_sites, caches, states):
            assert getattr(module, name) is cache and cache == state
        assert fingerprint(root) == before

    restored()
    monkeypatch.setattr(context, '_capture_context_core', interrupted)
    with pytest.raises(RuntimeError, match='synthetic failed capture'):
        report(root, 1, 1_000_000, REPLY_CEILING)
    restored()


@pytest.mark.parametrize('state', ['owed', 'failed'])
def test_cli_refuses_unavailable_project_bindings_then_measures_after_recovery(tmp_path, capsys, state):
    from ouroboros import store, store_bindings

    root, dump = tmp_path / 'data', tmp_path / 'start.txt'
    project, child = _current_store_world(root)
    _running_child(root, child)
    with store.open_store(root, write=True) as txn:
        txn.set_meta(store_bindings.IMPORT, {'state': state, 'reason': 'private fixture marker'})
    offline_fixture(root)
    before = fingerprint(root)
    dump.write_text('previous report', encoding='utf-8')
    for options in ((), ('--snapshot',)):
        code, out, err = cli(capsys, root, '--json', '--dump', str(dump), *options, window=1_000_000)
        assert code == 2 and not out and 'Project bindings' in err and 'StoreMigrating' in err
        assert 'private fixture marker' not in err
        assert dump.read_text(encoding='utf-8') == 'previous report' and fingerprint(root) == before

    assert store_bindings.import_legacy(root)['state'] in {'none', 'done'}
    offline_fixture(root)
    before = fingerprint(root)
    for options in ((), ('--snapshot',)):
        code, out, err = cli(capsys, root, '--json', '--dump', str(dump), *options, mode='max', window=1_000_000)
        assert code == 0 and json.loads(out)['verdict'] == 'fits', err
        _assert_running_child(dump, project)
        assert fingerprint(root) == before


@pytest.mark.parametrize('missing, reason', [('unimported', 'StoreMigrating'), ('retired', 'StoreRetired'),
                                            ('stamped', 'StoreLost')])
def test_missing_current_store_never_disguises_saved_facts_as_empty(tmp_path, capsys, missing, reason):
    from ouroboros import store

    root, dump = tmp_path / 'data', tmp_path / 'start.txt'
    path = store.store_path(root)
    path.parent.mkdir(parents=True)
    if missing == 'unimported':
        (root / 'task_results').mkdir()
        (root / 'task_results' / 'fit-fact.json').write_text('{"status":"completed"}', encoding='utf-8')
    elif missing == 'retired':
        path.with_name(f'{path.name}.exported-20261023T010000Z').touch()
    else:
        (path.parent / 'migrations.json').write_text(json.dumps({store.GENERATION_KEY: store.GENERATION}), encoding='utf-8')
    assert not path.exists()
    before = fingerprint(root)
    for options in ((), ('--snapshot',)):
        code, out, err = cli(capsys, root, '--json', '--dump', str(dump), *options, window=1_000_000)
        assert code == 2 and not out and 'current task' in err.lower() and reason in err
        assert not dump.exists() and fingerprint(root) == before


@pytest.mark.parametrize('snapshot', [False, True])
@pytest.mark.parametrize('relative, filename, number, reason', [
    ('task_results', 'fit-fact.json', 'EACCES', 'StoreError'),
    ('state/obligations', 'nonterminal.json', 'ENFILE', 'StoreBusy'),
])
def test_cli_refuses_an_unreadable_legacy_directory_before_certifying_empty(
        tmp_path, monkeypatch, capsys, snapshot, relative, filename, number, reason):
    import errno
    import os
    from pathlib import Path

    from ouroboros import dialogue_store, store, usage_store
    from ouroboros.chronicle_store import ChronicleStore

    root, dump = (tmp_path / 'private-source').resolve(), tmp_path / 'start.txt'
    memory = root / 'memory'
    memory.mkdir(parents=True)
    (memory / 'identity.md').write_text('Synthetic offline identity.', encoding='utf-8')
    (memory / 'scratchpad.md').write_text('Synthetic offline notes.', encoding='utf-8')
    dialogue_store.ensure(root)
    ChronicleStore(root).ensure_activated()
    usage_store.migrate_from_journal(root)
    offline_fixture(root)
    directory = root / relative
    directory.mkdir(parents=True, exist_ok=True)
    (directory / filename).write_text('{"status":"completed"}' if relative == 'task_results'
                                     else '{"fit-fact":{"task_id":"fit-fact"}}', encoding='utf-8')
    assert not store.store_path(root).exists() and not store.generation_stamped(root)
    assert store.holds_facts(root), 'premise: the legacy directory holds input'
    before = fingerprint(root)
    real_scan, calls = os.scandir, []

    def scan(path='.', *args, **kwargs):
        if not isinstance(path, int) and Path(os.fsdecode(path)) == directory:
            calls.append(directory)
            raise OSError(getattr(errno, number), 'private listing error', str(directory))
        return real_scan(path, *args, **kwargs)

    options = ('--snapshot',) if snapshot else ()
    with monkeypatch.context() as fault:
        fault.setattr(os, 'scandir', scan)
        code, out, err = cli(capsys, root, '--json', '--dump', str(dump), *options, window=1_000_000)
    assert code == 2 and not out and 'current task' in err.lower() and f'({reason})' in err, err
    assert 'private listing error' not in err and str(root) not in err
    assert calls == [directory], 'one strict attempt on the original, with no fallback or retry'
    assert not dump.exists() and fingerprint(root) == before

    # A readable listing yields positive legacy evidence, not an I/O refusal or an empty store.
    code, out, err = cli(capsys, root, '--json', '--dump', str(dump), *options, window=1_000_000)
    assert code == 2 and not out and '(StoreMigrating)' in err, err
    assert not dump.exists() and fingerprint(root) == before


def test_cli_refuses_legacy_bindings_before_the_first_import_receipt(tmp_path, capsys):
    from ouroboros import store, store_bindings

    root, dump = tmp_path / 'data', tmp_path / 'start.txt'
    project, child = _current_store_world(root)
    _running_child(root, child)
    found, parent = store_bindings.task_row(root, 'fit-parent')
    assert found and parent['project_chat_id'] == project['chat_id']
    legacy = store_bindings.legacy_path(root)
    raw = json.dumps({'_schema_version': store_bindings.LEGACY_SCHEMA_VERSION,
                      'bindings': {'fit-parent': parent}})
    legacy.write_text(raw, encoding='utf-8')
    with store.open_store(root, write=True) as txn:
        txn.conn.execute(f'DELETE FROM {store_bindings.TABLE}')
        txn.conn.execute('DELETE FROM meta WHERE key=?', (store_bindings.IMPORT,))
        assert txn.meta(store_bindings.IMPORT) is None and txn.phase() == store.PUBLISHED
    store_bindings.forget(root)
    assert store_bindings.projection(root) == {}, 'premise: the normal reader accepts the pre-import interval'
    offline_fixture(root)
    before = fingerprint(root)
    dump.write_text('previous report', encoding='utf-8')
    for options in ((), ('--snapshot',)):
        code, out, err = cli(capsys, root, '--json', '--dump', str(dump), *options, window=1_000_000)
        assert code == 2 and not out and 'Project bindings' in err and '(StoreMigrating)' in err, err
        assert str(root) not in err
        assert dump.read_text(encoding='utf-8') == 'previous report' and fingerprint(root) == before

    assert store_bindings.import_legacy(root)['state'] == 'done'
    legacy.write_text(raw, encoding='utf-8')  # the receipt committed, the byte-identical move can still be owed
    offline_fixture(root)
    before = fingerprint(root)
    for options in ((), ('--snapshot',)):
        code, out, err = cli(capsys, root, '--json', '--dump', str(dump), *options,
                             mode='max', window=1_000_000)
        assert code == 0 and json.loads(out)['verdict'] == 'fits', err
        _assert_running_child(dump, project)
        assert fingerprint(root) == before


@pytest.mark.parametrize('journal_mode', ['PERSIST', 'WAL'])
@pytest.mark.parametrize('snapshot', [False, True])
def test_empty_current_facts_can_be_measured_from_inside_the_data_directory(
        tmp_path, monkeypatch, capsys, journal_mode, snapshot):
    import sqlite3
    from threading import local

    from devtools._context_fit_readonly import readonly_inputs
    from ouroboros import dialogue_store, store, store_empty, usage_store
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.dialogue_history_evidence import ProjectHistoryImportPending
    from ouroboros.project_registry_recovery import _lock_path, _MAGIC, registry_path
    from tests._store_journal_shared import use_journal

    use_journal(monkeypatch, journal_mode)
    root = (tmp_path / 'data').resolve()
    memory = root / 'memory'
    memory.mkdir(parents=True)
    (memory / 'identity.md').write_text('Synthetic offline identity.', encoding='utf-8')
    (memory / 'scratchpad.md').write_text('Synthetic offline notes.', encoding='utf-8')
    monkeypatch.setattr(dialogue_store, 'probed_tier', lambda _: store.TIER_ENFORCED)
    stored = dialogue_store.ensure(root)
    ChronicleStore(root).ensure_activated()
    dialogue_store.append(root, 'chat', {'chat_id': 1, 'direction': 'in', 'text': 'A synthetic owner row.',
                                        'ts': '2026-10-23T01:02:03+00:00'}, emit_live=False)
    usage_store.migrate_from_journal(root)
    assert not registry_path(root).exists()
    assert not store.store_path(root).exists() and not store.holds_facts(root) and not store.generation_stamped(root)
    assert dialogue_store.header_tier(root) == store.TIER_ENFORCED
    assert store.wal_file(stored) is (journal_mode == 'WAL')
    monkeypatch.chdir(root)
    monkeypatch.setattr(store_empty, '_IDLE', local())  # force a real SQLite :memory: connect, never a warm handle
    options = ('--snapshot',) if snapshot else ()
    read_bindings = (store.counted_connect, dialogue_store.transaction, sqlite3.connect, sqlite3.dbapi2.connect)

    def restored():
        assert (store.counted_connect, dialogue_store.transaction, sqlite3.connect, sqlite3.dbapi2.connect) == read_bindings

    # The missing registry is first use only after the real reader clears the dialogue import ledger.
    with dialogue_store.transaction(root, write=True) as db:
        db.execute("INSERT INTO import_ledger (stream, name, base, size, state) VALUES ('chat', 'owed', 0, 1, 'pending')")
    offline_fixture(root)
    before = fingerprint(root)
    with pytest.raises(ProjectHistoryImportPending):
        report(root, 1, 1_000_000, REPLY_CEILING, snapshot=snapshot)
    restored()
    assert fingerprint(root) == before

    with dialogue_store.transaction(root, write=True) as db:
        db.execute("DELETE FROM import_ledger WHERE stream='chat' AND name='owed'")
    offline_fixture(root)
    before = fingerprint(root)
    code, out, err = cli(capsys, root, '--json', *options, mode='max', window=1_000_000)
    assert code == 0, err
    result = json.loads(out)
    assert result['verdict'] == 'fits' and result['snapshot'] is snapshot
    restored()
    with readonly_inputs(root):
        with pytest.raises(PermissionError):
            sqlite3.connect(stored.as_uri() + '?mode=ro&readonly_shm=1', uri=True)
        with pytest.raises(PermissionError):
            store.connect(root / 'not-memory.sqlite', store.TIER_ENFORCED, create=True)
        with pytest.raises(PermissionError):
            (root / 'forbidden').write_text('not allowed', encoding='utf-8')
    restored()
    assert fingerprint(root) == before

    archive = root / 'archive'
    archive.mkdir(exist_ok=True)
    segment = archive / 'chat_20261023T111100.jsonl'
    segment.write_text(json.dumps({'chat_id': 1, 'direction': 'in', 'text': 'A synthetic owner row.',
                                   'ts': '2026-10-23T01:02:03+00:00'}) + '\n', encoding='utf-8')
    with dialogue_store.transaction(root, write=True) as db:
        dialogue_store._set_meta(db, 'archive_stamp', [])  # require the per-segment ledger lookup
    offline_fixture(root)
    before = fingerprint(root)
    code, out, err = cli(capsys, root, '--json', *options, mode='max', window=1_000_000)
    assert code == 2 and not out and 'ProjectHistoryImportPending' in err, err
    restored()
    assert fingerprint(root) == before

    # A stale directory stamp alone does not imply a pending import: the real reader knows this segment.
    with dialogue_store.transaction(root, write=True) as db:
        db.execute("INSERT INTO import_ledger (stream, name, base, size, state) VALUES ('chat', ?, 0, ?, 'done')",
                   (segment.name, segment.stat().st_size))
    lock = _lock_path(registry_path(root))
    lock.touch()
    offline_fixture(root)
    before = fingerprint(root)
    code, out, err = cli(capsys, root, '--json', *options, mode='max', window=1_000_000)
    assert code == 0 and json.loads(out)['verdict'] == 'fits', err
    restored()
    assert fingerprint(root) == before and lock.is_file()

    for exchanging in (False, True):
        if exchanging:
            lock.unlink()
            lock.mkdir()
        else:
            lock.write_bytes(_MAGIC)
        before = fingerprint(root)
        code, out, err = cli(capsys, root, '--json', *options, mode='max', window=1_000_000)
        assert code == 2 and not out and 'FileNotFoundError' in err, err
        restored()
        assert fingerprint(root) == before and lock.is_dir() is exchanging
    lock.rmdir()

    shelf = root / 'projects' / 'legacy-room'
    shelf.mkdir(parents=True)
    before = fingerprint(root)
    code, out, err = cli(capsys, root, '--json', *options, mode='max', window=1_000_000)
    assert code == 2 and not out and 'FileNotFoundError' in err, err
    assert fingerprint(root) == before and shelf.is_dir() and not any(shelf.iterdir())
    shelf.rmdir()

    # Positive Project history rules out first use even without registry files or task bindings.
    dialogue_store.append(root, 'chat', {'chat_id': 1, 'direction': 'out', 'type': 'project_started',
                                        'role': 'system', 'project_id': 'folderless',
                                        'text': 'A recorded Project.', 'ts': '2026-10-23T02:02:03+00:00'},
                          emit_live=False)
    offline_fixture(root)
    before = fingerprint(root)
    code, out, err = cli(capsys, root, '--json', *options, mode='max', window=1_000_000)
    assert code == 2 and not out and 'FileNotFoundError' in err, err
    restored()
    assert fingerprint(root) == before


@pytest.mark.parametrize('coverage', ['planned', 'ledger', 'pending'])
def test_first_use_snapshot_keeps_archive_evidence_after_source_changes(tmp_path, monkeypatch, capsys, coverage):
    from devtools import _context_fit_readonly as readonly
    from ouroboros import dialogue_history_evidence as history, dialogue_store, store, usage_store
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.dialogue_import import _archive_stamp
    from ouroboros.project_registry_recovery import registry_path
    from tests._store_journal_shared import use_journal

    use_journal(monkeypatch, 'PERSIST')
    root = (tmp_path / 'data').resolve()
    memory = root / 'memory'
    memory.mkdir(parents=True)
    (memory / 'identity.md').write_text('Synthetic offline identity.', encoding='utf-8')
    (memory / 'scratchpad.md').write_text('Synthetic offline notes.', encoding='utf-8')
    monkeypatch.setattr(dialogue_store, 'probed_tier', lambda _: store.TIER_ENFORCED)
    dialogue_store.ensure(root)
    ChronicleStore(root).ensure_activated()
    usage_store.migrate_from_journal(root)
    assert not registry_path(root).exists()

    archive = root / 'archive'
    archive.mkdir(exist_ok=True)
    segment = archive / 'chat_20261023T111100.jsonl'
    segment.write_bytes(b'{}\n')
    stamp = _archive_stamp(root)
    with dialogue_store.transaction(root, write=True) as db:
        dialogue_store._set_meta(db, 'archive_stamp', stamp if coverage == 'planned' else [])
        if coverage != 'pending':
            db.execute("INSERT INTO import_ledger (stream, name, base, size, state) VALUES ('chat', ?, 0, ?, 'done')",
                       (segment.name, segment.stat().st_size))
    if coverage == 'planned':
        # An in-place edit moves the segment's size but not the importer's directory stamp.
        # The planned-stamp branch must run before the per-file ledger comparison.
        segment.write_bytes(b'{}\n\n')
        assert _archive_stamp(root) == stamp

    offline_fixture(root)
    before = fingerprint(root)
    after_change = None
    snapshot = readonly.snapshot_root
    bindings = history._pending_dialogue_files, store.counted_connect, dialogue_store.transaction

    def copy_then_change(source, destination):
        nonlocal after_change
        pending_files = snapshot(source, destination)
        assert not (destination / 'archive').exists()
        if coverage == 'ledger':
            segment.write_bytes(b'{}\n\n')
        else:
            segment.unlink()
        after_change = fingerprint(root)
        return pending_files

    monkeypatch.setattr(readonly, 'snapshot_root', copy_then_change)
    code, out, err = cli(capsys, root, '--json', '--snapshot', mode='max', window=1_000_000)
    if coverage == 'pending':
        assert code == 2 and not out and 'ProjectHistoryImportPending' in err, err
    else:
        assert code == 0 and json.loads(out)['verdict'] == 'fits', err
    assert after_change is not None and after_change != before
    assert fingerprint(root) == after_change
    assert (history._pending_dialogue_files, store.counted_connect, dialogue_store.transaction) == bindings


def test_cli_snapshot_measures_current_facts_committed_in_wal(tmp_path, monkeypatch):
    import sqlite3
    import subprocess
    from contextlib import closing

    from devtools.context_fit_report import REPO
    from ouroboros import store
    from tests._shared import suite_python
    from tests._store_journal_shared import use_journal

    use_journal(monkeypatch, 'WAL')
    root, dump = tmp_path / 'data', tmp_path / 'start.txt'
    project, child = _current_store_world(root)
    database = store.store_path(root)
    with closing(sqlite3.connect(database)) as old:
        assert old.execute('PRAGMA journal_mode').fetchone()[0] == 'wal'
        old.execute('BEGIN')
        assert old.execute("SELECT status FROM tasks WHERE task_id='fit-child'").fetchone() == ('pending',)
        _running_child(root, child)
        assert database.with_name(database.name + '-wal').stat().st_size > 0
        with closing(sqlite3.connect(database.as_uri() + '?mode=ro&immutable=1', uri=True)) as frozen:
            assert frozen.execute("SELECT status FROM tasks WHERE task_id='fit-child'").fetchone() == ('pending',)
        before = fingerprint(root)
        # The real CLI uses a fresh interpreter; import both by-name current-store consumers
        # before it activates its adapters, rather than accidentally testing a lucky import order.
        command = [str(suite_python()), '-B', '-c',
            'import runpy; from ouroboros import task_store, projects_registry; '
            'runpy.run_path("devtools/context_fit_report.py", run_name="__main__")',
            '--data', str(root), '--room', '1', '--window', '1000000', '--reserve', str(REPLY_CEILING),
            '--json', '--dump', str(dump)]
        refused = subprocess.run(command, cwd=REPO, capture_output=True, text=True, timeout=60)
        assert refused.returncode == 2 and not dump.exists() and not refused.stdout, refused.stderr
        assert 'Context measurement unavailable' in refused.stderr
        copied = subprocess.run([*command, '--snapshot'], cwd=REPO, capture_output=True, text=True, timeout=60)
        assert copied.returncode == 0, copied.stderr
        result = json.loads(copied.stdout)
        assert result['snapshot'] and result['verdict'] == 'fits'
        _assert_running_child(dump, project)
        assert fingerprint(root) == before


def test_cli_default_is_a_direct_turn_with_the_nano_floor_and_discloses_its_tool_source(source, capsys):
    from ouroboros import context_budget
    from ouroboros.memory_view import start_room, view_role

    root, _folder, _chat = source
    before = fingerprint(root)
    code, out, _err = cli(capsys, root, '--json', mode='nano')
    result = json.loads(out)
    assert code == 0 and fingerprint(root) == before
    # Production's initial Nano reserve is the reply floor, not the route's whole ceiling.
    assert result['mode'] == 'nano' and result['reserve'] == context_budget.NANO_MIN_HEADROOM_TOKENS
    assert result['reserve'] == context_budget.context_mode_limits('nano', 'nano', REPLY_CEILING)[1] < REPLY_CEILING
    assert result['arithmetic']['room_after_reserve_tokens'] == WINDOW - result['reserve'] - result['input_tokens']
    task = {'_is_direct_chat': True}
    assert result['caller']['kind'] == 'direct' and result['caller']['role'] == view_role(task) == 'integrator'
    assert result['work_room_levels'] == start_room(task, 'integrator') == 1
    tools = result['tools']
    assert tools['selector'].startswith('ouroboros.tool_policy.initial_tool_schemas(context_mode=')
    # A standalone registry is never presented as the live catalog, and its error has no assumed direction.
    assert tools['verified_complete'] is False and len(tools['absent']) == 2
    assert sum(tools['by_surface'].values()) == tools['count'] and tools['by_surface']['builtin'] > 0
    notes = ' '.join(result['diagnostic_notes'])
    assert 'smaller' in notes and 'larger' in notes and 'never provider tokens' in notes
    assert result['estimator'].startswith('estimate_context_prompt_tokens')
    # Production hands its registry to the capture: Nano's request names every callable tool by namespace.
    connections = next(row for row in result['blocks'] if row['block'] == 'connections')
    assert connections['form'] == 'by namespace' and connections['tokens'] > 0


def test_cli_root_caller_keeps_the_two_start_work_rooms_production_gives_a_queued_root(source, capsys, monkeypatch):
    from ouroboros import context_budget, context_fit
    from ouroboros.memory_view import start_room, view_role

    root, _folder, _chat = source
    planned = []
    plan = context_fit.build_context_fit_plan
    monkeypatch.setattr(context_fit, 'build_context_fit_plan',
                        lambda env, core, task, **kw: planned.append(task) or plan(env, core, task, **kw))
    before = fingerprint(root)
    code, out, _err = cli(capsys, root, '--json', '--caller', 'root')
    result = json.loads(out)
    code_direct, out_direct, _err = cli(capsys, root, '--json')
    direct = json.loads(out_direct)
    assert code == code_direct == 0 and fingerprint(root) == before
    task = {'_is_direct_chat': False}
    levels = start_room(task, view_role(task))
    assert levels == context_budget.start_room_levels('integrator', direct_chat=False) == 2
    assert result['caller'] == {'kind': 'root', 'role': 'integrator', 'task_fields': ['_is_direct_chat']}
    assert result['work_room_levels'] == levels and direct['work_room_levels'] == 1
    assert result['start_work_room_tokens'] > direct['start_work_room_tokens']
    # The plan reads the very task the core was captured for, not a direct turn made up by the measurer.
    assert [row['_is_direct_chat'] for row in planned] == [False, True]


def test_a_live_call_is_a_direct_caller_and_unknown_caller_kinds_are_not_guessed(source, capsys):
    root, _folder, _chat = source
    for args, message in ((('--caller', 'root', '--session-provider', 'gemini_live'), 'direct caller'),
                          (('--caller', 'wake'), 'invalid choice')):
        with pytest.raises(SystemExit) as stop:
            cli(capsys, root, *args)
        assert stop.value.code == 2 and message in capsys.readouterr().err


def test_tools_are_the_production_initial_selection_not_the_registry_listing(source, monkeypatch):
    from ouroboros.tool_capabilities import CORE_TOOL_NAMES, META_TOOL_NAMES
    from ouroboros.tool_policy import initial_tool_schemas
    from ouroboros.tools import registry as registry_module

    root, _folder, _chat = source
    made = []

    class Spy(registry_module.ToolRegistry):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            made.append(self)

        def on_demand_schema_names(self):
            # What an unpinned MCP server's tools are: listed by the registry, never loaded at the start.
            names = sorted(s['function']['name'] for s in self.schemas()
                           if s['function']['name'] not in CORE_TOOL_NAMES | META_TOOL_NAMES)
            return frozenset(names[-2:])

    monkeypatch.setattr(registry_module, 'ToolRegistry', Spy)
    result = report(root, 1, WINDOW, REPLY_CEILING, 'low')
    registry = made[-1]
    selected = initial_tool_schemas(registry, context_mode='low')
    row = next(row for row in result['blocks'] if row['block'] == 'tools')
    assert row['count'] == len(selected) < len(registry.schemas())
    assert result['tools']['count'] == len(selected) and result['tools']['on_demand_withheld'] == 2


def test_tools_row_is_the_serialized_projection_on_the_physical_estimator(tmp_path):
    import json as _json

    from devtools.context_fit_report import measure_core
    from ouroboros import context_fit as cf
    from ouroboros.tool_policy import select_tool_schemas
    from ouroboros.utils import estimate_tokens

    result = measure_core(scale.core(tmp_path), scale.tools(), root=tmp_path, window=92000, reserve=10000)
    sent = list(select_tool_schemas(scale.tools(), context_mode=result['mode']).schemas)
    row = next(row for row in result['blocks'] if row['block'] == 'tools')
    compact = estimate_tokens(_json.dumps(sent, ensure_ascii=False, sort_keys=True, separators=(',', ':')))
    # The plan prices the schemas as the request serializes them: compactly, with no separator spaces; the row (two
    # rounded counts apart) and the plan differ only by the "[]" the empty member held and that rounding.
    assert cf.tool_schema_tokens(sent) == compact and abs(row['tokens'] - compact) <= 2
    assert result['estimator'].startswith('estimate_context_prompt_tokens') and row['count'] == len(sent)
    assert sum(block['tokens'] for block in result['blocks']) == result['input_tokens']


def test_project_room_carries_its_registered_folder_by_caller_kind_and_writes_nothing(source, monkeypatch, capsys):
    from ouroboros import context

    root, folder, chat = source
    captured = []
    capture = context._capture_context_core
    monkeypatch.setattr(context, '_capture_context_core', lambda env, memory, task, *a, **kw: captured.append(
        (task, a[-1])) or capture(env, memory, task, *a, **kw))
    before = fingerprint(root)
    code, out, _err = cli(capsys, root, room=chat)
    assert code == 0 and 'Caller: direct (role integrator)' in out
    assert report(root, chat, WINDOW, REPLY_CEILING, 'low', caller='root')['caller']['kind'] == 'root'
    (direct, registry), (queued, _registry) = captured
    # The capture receives the registry whose context is this very task, as production's does.
    assert registry._ctx.task_id == direct['id'] and registry._ctx.project_id == direct['project_id']
    # A direct turn uses the room lens; a queued root runs in the room's workspace. No invented note stands in for either.
    assert direct['metadata'] == {'_project_room_dir': str(folder)} and 'workspace_root' not in direct
    assert queued['workspace_root'] == str(folder) and queued['workspace_mode'] == 'external' and 'metadata' not in queued
    assert fingerprint(root) == before and not (root / 'task_drives').exists()


def test_project_room_without_a_usable_folder_is_refused_in_words_not_imitated(source, capsys):
    from ouroboros.projects_registry import list_projects

    root, _folder, _chat = source
    before = fingerprint(root)
    room = next(p['chat_id'] for p in list_projects(root) if not p.get('working_dir'))
    code, out, err = cli(capsys, root, room=room)
    assert code == 2 and not out and 'no usable registered folder' in err and 'PermissionError' not in err
    with pytest.raises(Unmeasurable, match='read-only report cannot model'):
        report(root, room, WINDOW, REPLY_CEILING, 'low', caller='root')
    assert fingerprint(root) == before and not (root / 'task_drives').exists()


def test_a_plan_that_falls_to_nano_is_summarized_by_the_selection_it_measured(source, capsys, monkeypatch):
    from ouroboros.tool_policy import initial_tool_schemas
    from ouroboros.tools import registry as registry_module

    root, _folder, _chat = source
    made = []

    class Registry(registry_module.ToolRegistry):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            made.append(self)

    monkeypatch.setattr(registry_module, 'ToolRegistry', Registry)
    result = report(root, 1, SMALL_WINDOW, REPLY_CEILING, 'low')
    resident, requested = (len(initial_tool_schemas(made[-1], context_mode=mode)) for mode in ('nano', 'low'))
    row = next(row for row in result['blocks'] if row['block'] == 'tools')
    tools = result['tools']
    # The control is real: Low was requested and the plan rendered Nano, whose request carries far fewer schemas.
    assert (result['requested_mode'], result['mode'], result['profile']) == ('low', 'nano', 'task_local_nano')
    assert resident < requested
    # One list: the summary and the table row are the Nano selection; the requested Low list is named, not mistaken for it.
    assert tools['count'] == row['count'] == resident and sum(tools['by_surface'].values()) == resident
    assert (tools['requested_mode'], tools['requested_count']) == ('low', requested)
    assert "'nano'" in tools['selector'] and 'select_tool_schemas' in tools['selector']
    # The public CLI prints the same numbers in the table and in the summary line.
    code, text, _err = cli(capsys, root, window=SMALL_WINDOW)
    table = re.search(r'^tools \| selected \| \d+ \| (\d+)$', text, re.M)
    line = re.search(r'^Caller: .*; tools: (\d+) in nano \(the requested low selection has (\d+)\)', text, re.M)
    assert code == 0 and table and line
    assert (table.group(1), line.group(1), line.group(2)) == (str(resident), str(resident), str(requested))
    # Control: a window Low fits in changes nothing, and the requested list is not repeated.
    unlowered = report(root, 1, WINDOW, REPLY_CEILING, 'low')
    assert unlowered['mode'] == 'low' and unlowered['tools']['count'] == requested
    assert 'requested_count' not in unlowered['tools']


def test_cli_refusal_prices_the_declared_total_below_the_reserve(source, capsys):
    root, _folder, _chat = source
    window, charged_reserve = 4_096, 8_192
    code, out, _err = cli(capsys, root, '--json', mode='max', window=window, reserve=REPLY_CEILING)
    result = json.loads(out)
    assert code == 1 and result['verdict'] == 'MinimumViewUnfit'
    assert (result['requested_mode'], result['mode'], result['phase']) == ('max', 'nano', 'task_preparation')
    assert result['fit'] is None and result['ladder_basis'] == 'minimum bound before ladder'

    # No memory was priced in the refusal's before-ladder frame: its entire input bound is fixed.
    # The fitter clamps usable input to zero, but the report must include the missing reply space.
    arithmetic = result['arithmetic']
    assert result['window'] == result['window_record']['total']['tokens'] == window
    assert arithmetic['requested_window_tokens'] == arithmetic['capacity_tokens'] == arithmetic['boundary_tokens'] == window
    assert result['reserve'] == arithmetic['response_reserve_tokens'] == charged_reserve
    assert result['total_tokens'] == result['input_tokens'] + charged_reserve
    margin = window - result['total_tokens']
    assert result['margin_tokens'] == arithmetic['room_after_reserve_tokens'] == result['view']['work_room_tokens'] == margin
    assert result['deficit_tokens'] == -margin
    assert result['start_work_room_tokens'] == arithmetic['start_work_room_tokens'] == 512
    assert result['work_room_deficit_tokens'] == arithmetic['start_room_shortfall_tokens'] == 512 - margin
    assert arithmetic['room_above_start_tokens'] == margin - 512
    assert arithmetic['start_input_allowance_tokens'] == 0


@pytest.fixture
def session_spy(monkeypatch):
    """What the offline call path hands its plan, its refusal bound and its call host; every spy calls through."""
    import socket
    from types import SimpleNamespace

    from devtools import context_fit_report as report_module
    from ouroboros import context_fit
    from ouroboros.live_conversation import ConversationHost
    from ouroboros.tool_capabilities import CORE_TOOL_NAMES, META_TOOL_NAMES
    from ouroboros.tools import registry as registry_module
    from skills.live_conversation.call_setup import INITIAL_TOOLS
    from tests._socket_seal import block_network_except_socketpair

    # The offline call ends its host on an event loop. Windows builds one through connect() (a TCP socketpair,
    # simulated here on every OS), so only that self-pipe may pass the guard.
    monkeypatch.setattr(socket, 'socketpair', getattr(socket, '_fallback_socketpair', socket.socketpair))
    block_network_except_socketpair(monkeypatch, lambda *a, **kw: pytest.fail('provider connection'))
    spy = SimpleNamespace(registries=[], plans=[], bounds=[], hosts=[])

    class Registry(registry_module.ToolRegistry):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            spy.registries.append(self)

        def on_demand_schema_names(self):
            # What an unpinned MCP server's tools are: listed by the registry, never loaded at the start.
            names = sorted(s['function']['name'] for s in self.schemas()
                           if s['function']['name'] not in CORE_TOOL_NAMES | META_TOOL_NAMES | set(INITIAL_TOOLS))
            return frozenset(names[-2:])

    build, measure, init = context_fit.build_context_fit_plan, report_module.measure_core, ConversationHost.__init__

    def build_spy(env, core, task, **kwargs):
        spy.plans.append(SimpleNamespace(task=task, tools=[s['function']['name'] for s in kwargs['tool_schemas']]))
        return build(env, core, task, **kwargs)

    def measure_spy(core, schemas, **kwargs):
        if kwargs.get('prepared') is None:  # a refusal bound, not the call host's measured candidate
            spy.bounds.append(SimpleNamespace(task=kwargs.get('task'), tools=[s['function']['name'] for s in schemas]))
        return measure(core, schemas, **kwargs)

    def init_spy(host, *args):
        init(host, *args)
        spy.hosts.append(host)

    monkeypatch.setattr(registry_module, 'ToolRegistry', Registry)
    monkeypatch.setattr(context_fit, 'build_context_fit_plan', build_spy)
    monkeypatch.setattr(report_module, 'measure_core', measure_spy)
    monkeypatch.setattr(ConversationHost, '__init__', init_spy)
    return spy


def test_call_path_plans_and_hosts_the_capture_task_with_the_initial_selection(source, session_spy, capsys):
    from ouroboros import live_conversation

    root, folder, chat = source
    before = fingerprint(root)
    code, out, _err = cli(capsys, root, '--json', '--session-provider', 'gemini_live', room=chat, mode='max',
                          window=CALL_WINDOW, reserve=CALL_RESERVE)
    result = json.loads(out)
    registry, plan, host = session_spy.registries[-1], session_spy.plans[0], session_spy.hosts[0]
    withheld = registry.on_demand_schema_names()
    # The plan site gets the initial selection: the registry's listing is two on-demand schemas longer.
    assert code == 0 and len(withheld) == 2 and not withheld & set(plan.tools)
    # The report ends the host it built: a live call left registered is met by the next settings write in this process.
    assert host not in live_conversation._active_hosts
    # One task, the capture's own folder-bound room, for the plan, the host and the host's tool context.
    assert plan.task['project_id'] == 'fit-folder' and plan.task['metadata'] == {'_project_room_dir': str(folder)}
    assert host.task == plan.task and host.ctx.project_id == 'fit-folder'
    assert host.ctx.task_metadata == plan.task['metadata'] and host.ctx.is_direct_chat
    assert not str(host.ctx.drive_root).startswith(str(root))  # the host writes under scratch, never the measured root
    # The call report carries the same caller and tool-source facts as the standalone report of that room.
    code_standalone, out_standalone, _err = cli(capsys, root, '--json', room=chat, mode='max', window=WINDOW)
    standalone = json.loads(out_standalone)
    assert code_standalone == 0 and result['caller'] == standalone['caller']
    assert result['caller']['task_fields'] == ['_is_direct_chat', 'metadata._project_room_dir', 'project_id']
    tools = result['tools']
    assert tools['verified_complete'] is False and tools['absent'] == standalone['tools']['absent']
    # The summary is the host's measured list, the call's own tools counted apart from the registry's.
    row = next(row for row in result['blocks'] if row['block'] == 'tools')
    assert result['phase'] == 'session_candidate' and tools['count'] == row['count'] == len(host.schemas)
    assert tools['by_surface']['call'] == len(host.call_tools) > 0 and sum(tools['by_surface'].values()) == tools['count']
    assert 'requested_count' not in tools and tools['selector'].startswith('the call host: ')
    assert fingerprint(root) == before and not (root / 'task_drives').exists()


def test_call_path_refusal_bound_measures_the_plans_selection_under_the_plans_task(source, session_spy, capsys):
    from ouroboros.tool_policy import initial_tool_schemas

    root, _folder, _chat = source
    code, text, _err = cli(capsys, root, '--session-provider', 'gemini_live', mode='max',
                           window=REFUSING_WINDOW, reserve=CALL_RESERVE)
    registry, plan = session_spy.registries[-1], session_spy.plans[0]
    withheld = registry.on_demand_schema_names()
    (bound,) = session_spy.bounds
    # Even Nano's fixed input is refused, so the call host seam is never reached and the bound is all there is.
    assert code == 1 and 'MinimumViewUnfit' in text and not session_spy.hosts
    # The bound is measured on the initial selection and the plan's task, not the registry listing and a made-up task.
    assert len(withheld) == 2 and not withheld & set(bound.tools) and bound.tools == plan.tools
    assert bound.task == plan.task and all(other.task == plan.task for other in session_spy.plans)
    # The printed summary is the resident Nano list the bound measured, with the requested list named once.
    resident = len(initial_tool_schemas(registry, context_mode='nano'))
    table = re.search(r'^tools \| selected \| \d+ \| (\d+)$', text, re.M)
    line = re.search(r'^Caller: .*; tools: (\d+) in nano \(the requested max selection has (\d+)\)', text, re.M)
    assert table and line and (table.group(1), line.group(1)) == (str(resident), str(resident))
    assert int(line.group(2)) == len(plan.tools) > resident

