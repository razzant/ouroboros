"""Read-only adapters for an offline diagnostic, never application store policy."""
from contextlib import ExitStack, contextmanager, closing
from contextvars import ContextVar
import ctypes
import json
import os
from pathlib import Path
import shutil
import sqlite3
import stat
import sys
import tempfile
from unittest.mock import patch
from urllib.parse import urlsplit
from urllib.request import url2pathname


def server_alive(root):
    """Whether a server may hold ``root``: anything short of proof that none does counts as live.

    Nothing is signalled (on Windows ``os.kill(pid, 0)`` is CTRL_C_EVENT to the pid's console group): a recorded
    pid clears only when ``pid_provably_gone``. The admission lock is tried on the existing file, read-only,
    with a shared lock against ``admit_data_root`` (same flock / LockFileEx range); none is created."""
    from ouroboros.platform_layer import file_lock_shared, file_unlock, pid_provably_gone
    for relative in ('state/server_process.json', 'server.pid', 'state/server.pid', 'ouroboros.pid'):
        path = root / relative
        if not path.exists():
            continue
        try:
            value = json.loads(path.read_text(encoding='utf-8'))
            pid = int(value.get('pid', 0) if isinstance(value, dict) else value)
            if pid > 0 and not pid_provably_gone(pid):
                return True
        except (OSError, ValueError, TypeError):
            return True  # Unreadable admission evidence is not proof of an offline root.
    lock = root / 'state/server.lock'
    if lock.exists():
        try:
            with lock.open('rb') as handle:
                file_lock_shared(handle.fileno(), blocking=False)
                file_unlock(handle.fileno())  # a Windows lock goes before its handle
        except OSError:
            return True  # held by its server, unreadable or refused: none proves the root offline
    return False


def _clone(source, destination):
    if sys.platform == 'darwin':
        clone = ctypes.CDLL(None, use_errno=True).clonefile
        if clone(os.fsencode(source), os.fsencode(destination), 0) == 0:
            return
    shutil.copyfile(source, destination)


def _strict_legacy_facts(root):
    """Only a complete listing or a confirmed missing directory can prove no legacy facts."""
    from ouroboros.installation_stop import confirm_absent
    from ouroboros.store_import import _unreadable, set_file_path
    from ouroboros.task_results import task_results_dir

    for directory, what in (
        (task_results_dir(root, create=False), 'task results'),
        (set_file_path(root, 'nonterminal').parent, 'obligation sets'),
    ):
        try:
            try:
                with os.scandir(directory) as entries:
                    if any(entry.name.endswith('.json') for entry in entries):
                        return True
            except FileNotFoundError:
                confirm_absent(directory)
        except OSError as exc:
            raise _unreadable(exc, directory, what) from exc
    return False


def _require_absent_current(root):
    from ouroboros import store
    from ouroboros.installation_stop import confirm_absent

    confirm_absent(store.store_path(root))
    # Keep the application's stamp, retirement and import precedence; replace only its
    # best-effort directory predicate in this standalone diagnostic.
    with patch.object(store, 'holds_facts', _strict_legacy_facts):
        store._absent(root, write=False, service=False, published_only=False)


def snapshot_root(source, destination):
    """Copy only context inputs; stabilize SQLite/WAL on the private copy.

    No source connection, checkpoint, lock file creation or journal change.
    Retry a changing file set; fail rather than present a torn snapshot as fact.
    For a missing registry, retain archive metadata without copying segment contents.
    Without cloning, a small install with 20 MiB of selected files plus a 5 MiB WAL
    and a 10 MiB recovered database needs roughly 35 MiB at peak in private scratch.
    """
    from ouroboros import dialogue_store, project_registry_recovery as registry, store, store_bindings
    from ouroboros.dialogue_history_evidence import _pending_dialogue_files
    from ouroboros.installation_stop import confirm_absent
    from ouroboros.launch_roots import witness_path
    from ouroboros.utils import file_identity

    primary = registry.registry_path(source)
    lock = registry._lock_path(primary)
    archive = source / 'archive'

    def observed(path, expected=None):
        try:
            info = path.lstat()
        except FileNotFoundError:
            confirm_absent(path)
            return None
        if stat.S_ISLNK(info.st_mode) or not path.resolve().is_relative_to(source):
            raise ValueError('Snapshot refuses symlinked context inputs')
        if expected is not None and not expected(info.st_mode):
            raise FileNotFoundError('First-use evidence is not a regular input')
        return info.st_mode, file_identity(info)

    def dialogue_files():
        directory = observed(archive, stat.S_ISDIR)
        observed(source / 'logs', stat.S_ISDIR)
        live = {stream: observed(source / relative, stat.S_ISREG)
                for stream, relative in dialogue_store.LIVE_REL.items()}
        prefixes = tuple(stream + '_' for stream in dialogue_store.LIVE_REL)
        segments = tuple(sorted(
            (path.name, observed(path)) for path in archive.iterdir()
            if path.name.startswith(prefixes) and path.name.endswith('.jsonl')
        )) if directory is not None else ()
        return directory, live, segments

    def first_use_files():
        confirm_absent(primary)
        observed(source / 'projects', stat.S_ISDIR)
        if registry._marked_or_named_shelves(source):
            raise FileNotFoundError('The Project registry is missing, but a claimed shelf remains')
        # A non-regular witness would be skipped by the ordinary file walk.
        for path in (registry.witness_path(source), registry._restore_receipt(primary),
                     primary.with_name('project_task_bindings.json'), witness_path(source)):
            observed(path, stat.S_ISREG)
        return observed(lock, stat.S_ISREG), dialogue_files()

    def inputs():
        paths = [source / 'settings.json', source / 'projects.json']
        for directory in ('memory', 'state', 'knowledge', 'skills', 'projects'):
            base = source / directory
            if base.exists():
                paths.extend(path for path in base.rglob('*') if path.is_file())
        paths.extend((source / 'logs').glob('*.jsonl'))
        return sorted(path for path in paths if path.is_file() and not path.name.endswith(('.lock', '.pid')))
    def stamp(paths):
        return [(str(path), path.stat().st_ino, path.stat().st_size, path.stat().st_mtime_ns) for path in paths]
    current_path = store.store_path(source)
    for _attempt in range(3):
        missing_current = store.file_identity(current_path) is None
        if missing_current:
            # task_results is not copied. Check the original before the generic walk,
            # which can also encounter an unreadable state/obligations directory.
            _require_absent_current(source)
        paths = inputs()
        if (current_path in paths) == missing_current:
            raise ValueError('Current task store changed or was not captured; retry on an offline copy')
        # The copied store may predate the first bindings import receipt. Its legacy
        # file is part of state; an omitted or unreadable input is not an empty map.
        legacy = store_bindings.legacy_path(source)
        if legacy not in paths:
            confirm_absent(legacy)
        before = stamp(paths)
        first_use = first_use_files() if primary not in paths else None
        evidence_paths = [lock] if first_use is not None and first_use[0] is not None else []
        for path in (*paths, *evidence_paths):
            if path.is_symlink() or not path.resolve().is_relative_to(source):
                raise ValueError('Snapshot refuses symlinked context inputs')
            target = destination / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.unlink(missing_ok=True)
            _clone(path, target)
        if before == stamp(inputs()) and (first_use is None or first_use == first_use_files()):
            break
        shutil.rmtree(destination)
        destination.mkdir()
    else:
        raise ValueError('Context inputs kept changing during snapshot; retry on an offline copy')
    for wal in destination.rglob('*-wal'):
        if not wal.stat().st_size:
            continue
        database = Path(str(wal)[:-4])
        frozen = database.with_name(database.name + '.frozen')
        # WAL is read only on our copy; the output is a new private database.
        with closing(sqlite3.connect(database.as_uri() + '?mode=ro', uri=True)) as src:
            with closing(sqlite3.connect(frozen)) as dst:
                src.backup(dst)
        database.unlink()
        frozen.replace(database)
        wal.unlink(missing_ok=True)
        Path(str(database) + '-shm').unlink(missing_ok=True)

    if first_use is None:
        return None
    _, (directory, live, segments) = first_use
    archive_stamp = None
    if directory is not None:
        _, (_device, inode, _size, mtime_ns, _change_ns) = directory
        archive_stamp = [inode, mtime_ns]

    def size(evidence):
        if evidence is None:
            return 0
        _, (_device, _inode, length, _mtime_ns, _change_ns) = evidence
        return length

    def pending_files(data, *, streams=dialogue_store.STREAMS, planned_archive=None, imported=None):
        if Path(data) != destination:
            return _pending_dialogue_files(data, streams=streams, planned_archive=planned_archive, imported=imported)
        # Apply dialogue_history_evidence._pending_dialogue_files to the captured metadata.
        # The caller supplies the import ledger of the copied database.
        if any(size(live[stream]) for stream in streams):
            return True
        if archive_stamp is not None and archive_stamp == planned_archive:
            return False
        for name, evidence in segments:
            stream = next((item for item in streams if name.startswith(item + '_')), None)
            if stream is None:
                continue
            if imported is None or evidence is None:
                return True
            if stat.S_ISREG(evidence[0]) and imported(stream, name) != size(evidence):
                return True
        return False

    return pending_files


_GUARDED = set()


def _check_database(database):
    database = os.fsdecode(database)
    if database == ':memory:':  # SQLite's literal in-memory database, not a relative filename
        return
    try:  # a file URI's path as the platform maps it, as SQLite opens it (Windows: file:///C:/x is C:\x)
        path = Path(url2pathname(urlsplit(database).path) if database.startswith('file:') else database).resolve()
    except (OSError, ValueError):
        path = None  # a name that cannot be placed is never taken to lie outside the guard
    inside = path is None or any(path == root or path.is_relative_to(root) for root in _GUARDED)
    if inside and 'mode=ro&immutable=1' not in database:
        raise PermissionError('Diagnostic requires immutable read-only SQLite inputs')


def _audit(event, args):
    if not _GUARDED:
        return
    paths = ()
    if event == 'sqlite3.connect':
        _check_database(args[0])
    if event == 'open':
        path, mode, flags = args
        if (mode and any(c in mode for c in 'wax+')) or flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
            paths = (path,)
    elif event in {'os.mkdir', 'os.remove', 'os.rmdir', 'os.chmod', 'os.utime', 'os.truncate'}:
        paths = args[:1]
    elif event in {'os.rename', 'os.link', 'os.symlink'}:
        paths = args[:2]
    for path in paths:
        if isinstance(path, (str, bytes, os.PathLike)):
            absolute = Path(os.fsdecode(path)).resolve()
            if any(absolute == root or absolute.is_relative_to(root) for root in _GUARDED):
                raise PermissionError('context_fit_report forbids writes under the input root')


sys.addaudithook(_audit)


@contextmanager
def readonly_inputs(root, *, source_root=None, scratch_root=None, snapshot_pending_files=None):
    """Use immutable SQLite readers in this process; restore adapters and task-room caches on exit.

    This is a standalone diagnostic scope, not a concurrent runtime reader.
    """
    from ouroboros import config, dialogue_store, store, capability_evidence, usage_store, platform_layer, context_health
    from importlib import import_module
    from ouroboros import settings_integrity, mcp_client, observability, memory_view_job, projects_registry, store_bindings
    from ouroboros import task_store
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.memory import Memory
    from ouroboros.test_environment import default_temp_parent
    from supervisor import state

    # The dialogue reader can import _owner_chat here. The module also imports open_store by name,
    # but only the outbound label writer uses that alias; preload it without replacing it.
    import_module('supervisor.message_origin')

    sqlite_connect = sqlite3.connect
    def checked_connect(database, *args, **kwargs):
        # Some packaged SQLite builds omit the native sqlite3.connect audit event.
        _check_database(database)
        return sqlite_connect(database, *args, **kwargs)

    def connect(path):
        path = Path(path).resolve()
        wal = Path(str(path) + '-wal')
        if wal.exists() and wal.stat().st_size:
            raise ValueError('WAL input requires --snapshot; immutable readers must not omit committed frames')
        journal = Path(str(path) + '-journal')
        if journal.exists():
            with journal.open('rb') as source:
                if source.read(8).strip(b'\0'):
                    raise ValueError('A hot rollback journal requires recovery on a private offline copy')
        db = sqlite3.connect(path.as_uri() + '?mode=ro&immutable=1', uri=True, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA query_only=ON')
        return db

    counted_connect = store.counted_connect
    dialogue_path = dialogue_store.path(root).absolute()
    history_uri = dialogue_path.as_uri() + '?mode=ro&readonly_shm=1'

    def history_connect(target, path, **kwargs):
        # First-use proof opens rollback dialogue directly; WAL already uses dialogue.transaction.
        if target == history_uri and kwargs.get('uri') is True and Path(path).absolute() == dialogue_path:
            return connect(dialogue_path)
        return counted_connect(target, path, **kwargs)

    @contextmanager
    def current(data, *, write=False, **kwargs):
        if write:
            raise PermissionError('Diagnostic cannot write current facts')
        path = store.store_path(data)
        if store.file_identity(path) is None:
            from ouroboros import store_empty
            _require_absent_current(Path(data))
            with store_empty.empty_store(store._SCHEMA) as db:
                yield store.Txn(db, data)
            return
        with closing(connect(path)) as db:
            yield store.Txn(db, data)

    @contextmanager
    def dialogue(data, *, write=False, **kwargs):
        if write:
            raise PermissionError('Diagnostic cannot write dialogue')
        with closing(connect(dialogue_store.path(data))) as db:
            yield db

    @contextmanager
    def usage(data, **kwargs):
        with closing(connect(Path(data) / usage_store.STORE_REL)) as db:
            yield usage_store.Txn(db, Path(data), write=False)

    @contextmanager
    def chronicle(self):
        with closing(connect(self.index_path)) as db:
            if self._state(db, 'offset', 0) != self.log_path.stat().st_size:
                raise ValueError('Chronicle index is stale; prepare an offline snapshot with the application first')
            yield db

    acquire_lock = platform_layer.acquire_exclusive_file_lock
    def no_source_lock(path, *args, **kwargs):
        if Path(path).resolve().is_relative_to(root):
            raise PermissionError('Diagnostic cannot create a source lock')
        return acquire_lock(path, *args, **kwargs)

    guarded = {root.resolve(), Path(source_root).resolve() if source_root is not None else root.resolve()}
    added = guarded - _GUARDED
    _GUARDED.update(guarded)
    try:
        with ExitStack() as stack:
            scratch = Path(scratch_root) if scratch_root is not None else Path(stack.enter_context(
                tempfile.TemporaryDirectory(prefix='context-fit-blobs-', dir=default_temp_parent())))
            if any(scratch.resolve().is_relative_to(path) for path in guarded):
                raise ValueError('Diagnostic scratch must be outside the measured root')
            write_blob = observability.write_blob
            for target, name, value in (
                (sqlite3, 'connect', checked_connect), (sqlite3.dbapi2, 'connect', checked_connect),
                # Load the consumers before replacing the provider so their by-name imports cannot
                # retain a diagnostic adapter after exit. Their actual readers still run unchanged.
                (store, 'open_store', current), (task_store, 'open_store', current),
                (projects_registry, 'open_store', current),
                # An offline root can reuse a path and task ids. Apply the usual room resolver to
                # this capture's own binding projection, lineage and derived room answers.
                (store_bindings, '_HELD', {}),
                (store_bindings, '_ONE_READ', ContextVar('offline_bindings_one_read', default=None)),
                (projects_registry, '_TASK_LINEAGE', {}),
                (projects_registry, '_ROOM_ANSWERS', {}),
                (dialogue_store, 'transaction', dialogue),
                (store, 'counted_connect', history_connect),
                (usage_store, 'read', usage),
                (ChronicleStore, '_index', chronicle),
                (ChronicleStore, 'ensure_activated', lambda self, **kw: self.activation()),
                (Memory, 'ensure_files', lambda self: None), (config, 'DATA_DIR', root),
                (config, 'SETTINGS_PATH', root / 'settings.json'),
                (config, 'load_settings', lambda: config.load_settings_lock_held(_settings_lock_held=False)),
                (platform_layer, 'acquire_exclusive_file_lock', no_source_lock),
                (state, 'DRIVE_ROOT', root),
                # Retain the same content-addressed pointer the server renders. Only the
                # destination changes; neither fallback JSON nor diagnostic notices enter P.
                (observability, 'write_blob', lambda data, payload, **kw: write_blob(scratch, payload, **kw)),
                (context_health, '_stray_server_note', lambda env: ''),
                # When report() runs inside a pool worker, its capture job would not inherit these readers.
                (memory_view_job, 'JOBS_SINCE', None),
                (capability_evidence, 'canonical_evidence_root', lambda: root),
                (mcp_client, '_manager', mcp_client.MCPManager()),
            ):
                stack.enter_context(patch.object(target, name, value))
            if snapshot_pending_files is not None:
                from ouroboros import dialogue_history_evidence

                stack.enter_context(patch.object(dialogue_history_evidence, '_pending_dialogue_files',
                                                 snapshot_pending_files))
            # Saved settings belong to the inspected root, not the invoking shell.
            with settings_integrity.settings_read_environ({}):
                settings = config.load_settings()
            from ouroboros.skill_sources import load_sources, SOURCES_SETTING
            sources = load_sources(settings)
            for row in sources:
                if row['kind'] == 'local':
                    path = Path(os.path.abspath(os.path.expanduser(row['path'])))
                    base = source_root or root
                    if not path.is_relative_to(base):
                        raise ValueError('Local skill sources outside the data root cannot be measured offline')
                    row['path'] = str(root / path.relative_to(base))
            settings[SOURCES_SETTING] = sources
            local = settings.get('OUROBOROS_SKILLS_REPO_PATH')
            if local:
                settings['OUROBOROS_SKILLS_REPO_PATH'] = str(root / Path(local).relative_to(source_root or root))
            projected = {key: value for key, value in os.environ.items() if key not in config.settings_env_keys()}
            config.apply_settings_to_env(settings, environ=projected)
            stack.enter_context(patch.dict(os.environ, projected, clear=True))
            stack.enter_context(patch.object(config, 'load_settings', lambda: dict(settings)))
            stack.enter_context(config.task_settings_scope(settings_integrity.task_settings_snapshot(settings, projected)))
            yield
    finally:
        _GUARDED.difference_update(added)
