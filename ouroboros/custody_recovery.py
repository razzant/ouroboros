"""Offline Windows recovery of the canonical local process records after power loss (§9).

A stopped server is not proof its children died. Prepare private copies, then measure
another boot on this Windows installation before retiring any lost local PID evidence.
The caller keeps the receipt outside the data root; it binds a plan, never supplies
paths or replacement bytes. No change to a task, a stop, a backend or the ownership set.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import pathlib
import re
import stat
import sys
import uuid

from ouroboros import platform_layer, process_custody as custody
from ouroboros.dialogue_unpack import _independent_file, _server_held
from ouroboros.install_identity import IDENTITY_PATH, layout_root
from ouroboros.owned_shutdown import PENDING_DIRNAME, owned_processes_path
from ouroboros.store import StoreBusy, StoreError
from ouroboros.tool_custody import consistent_executor_name
from ouroboros.utils import assert_test_data_path, jsonl_append_lock_path, write_owner_only_bytes
from ouroboros.workspace_executor import _PROCESS_STATE_DIR, _valid_process_record


def _host(root):
    return platform_layer.windows_recovery_host() if platform_layer.windows_recovery_fixed_drive(root) else ""


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _identity(path, *, folder=False):
    info = path.lstat()
    if (not info.st_ino or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or not (stat.S_ISDIR(info.st_mode) if folder else stat.S_ISREG(info.st_mode) and info.st_nlink == 1)):
        raise ValueError(f'not an independent file or directory: {path}')
    return [info.st_dev, info.st_ino] + ([] if folder else [info.st_size, info.st_mtime_ns])


def _read(path):
    before = _identity(path)
    raw = path.read_bytes()
    if before != _identity(path) or len(raw) != before[2]:
        raise ValueError(f'file changed during recovery: {path}')
    return raw, [*before, _digest(raw)]


def _unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError('duplicate key in custody evidence')
    return result


def _object(raw):
    value = json.loads(raw.decode('utf-8'), object_pairs_hook=_unique)
    if not isinstance(value, dict):
        raise ValueError('expected a custody object')
    return value


def _files(folder):
    try:
        _identity(folder, folder=True)
    except FileNotFoundError:
        return []
    return sorted(folder.iterdir())


def _registrations(root):
    """All copies, before folding. A pending removal is not positive local evidence."""
    records = {}
    path = owned_processes_path(root)
    if _independent_file(path):
        doc = _object(_read(path)[0])
        if doc.get('schema_version') != 1 or not isinstance(doc.get('records'), dict):
            raise ValueError('unrecognized ownership set')
        for key, entry in doc['records'].items():
            if not isinstance(entry, dict) or entry.get('record_id') != key:
                raise ValueError('inconsistent ownership entry')
            records[key] = [entry]
    for path in _files(root / 'state' / PENDING_DIRNAME):
        if path.suffix == '.json':
            entry = _object(_read(path)[0])
            key = path.name.split('.')[0]
            if not key or key != entry.get('record_id'):
                raise ValueError('inconsistent pending entry')
            records.setdefault(key, []).append(entry)
    # A different ID claiming the same file is conflicting evidence too.
    for key, entries in records.items():
        for entry in entries:
            if entry.get('kind') in ('foreground', 'service') and (
                    not isinstance(entry.get('record_path'), str) or pathlib.Path(entry['record_path']).stem != key):
                raise ValueError('inconsistent executor path')
    return records


def _local(path, entries):
    if not entries:
        return False
    entry = entries[0]
    # owned_shutdown._put merges these two stamps for the same birth. Bind both
    # full copies to the receipt but compare only their launch facts here.
    def launch(row):
        return _serialize({k: v for k, v in row.items() if k not in ('stop_requested_at', 'unconfirmed_since')})

    return (all(launch(other) == launch(entry) for other in entries[1:]) and entry.get('kind') == 'foreground'
            and consistent_executor_name(path, {**entry, 'record_type': entry['kind'], 'id': entry['record_id']})
            and all(isinstance(entry.get(k), str) for k in ('task_id', 'root_task_id'))
            and entry.get('executor_type') == 'local' and entry.get('record_path') == str(path)
            and entry.get('drive_root') == str(path.parents[2]) and isinstance(entry.get('birth'), str) and entry['birth']
            and type(entry.get('host_pid')) is int and entry['host_pid'] > 0
            and not any(k in entry for k in ('container_name', 'backend_pid', 'backend_pidfile', 'ledger_entry')))


def _short_object(content):
    """The decoder reached the physical end while expecting more, even after an append added LF."""
    if not content.startswith(b'{'):
        return False
    try:
        json.loads(content.decode('utf-8'))
    except json.JSONDecodeError as exc:
        return exc.pos == len(exc.doc)
    return False


def _survivors(root, raw):
    """Only a whole zeroed physical line or a short JSON object. No reserialization."""
    kept, lost = [], []
    for number, line in enumerate(raw.splitlines(keepends=True), 1):
        content = line.rstrip(b'\r\n')
        if content and (not content.strip(b'\0') or _short_object(content)):
            lost.append(number)
        else:
            kept.append(line)
    after = b''.join(kept)
    if not custody._read_ledger_records(root, strict=True, snapshot=after)[0]:
        raise ValueError('other ledger damage remains; no repair attempted')
    return after, lost


def _installation(root):
    install, witness = _read(root / IDENTITY_PATH)
    doc = _object(install)
    if (not isinstance(doc.get('id'), str) or not re.fullmatch('[a-f0-9]{32}', doc['id'])
            or doc.get('root') != str(root) or not isinstance(doc.get('copied_from', []), list)
            or not all(isinstance(item, str) and item for item in doc.get('copied_from', []))):
        raise ValueError('not the original installation root')
    return witness


def _plan(root, host):
    state = root / 'state'
    facts = {'root': str(root), 'directory': _identity(root, folder=True), 'state': _identity(state, folder=True),
             'install': _installation(root), 'host': host, 'lost_lines': [], 'held': [], 'files': {}}
    changes = {}
    ledger = custody.ledger_path(root)
    if _independent_file(ledger):
        raw, witness = _read(ledger)
        after, facts['lost_lines'] = _survivors(root, raw)
        if after != raw:
            facts['files'][ledger.name] = [witness, _digest(after)]
            changes[ledger] = (raw, after)
    registrations = None
    for path in _files(state / _PROCESS_STATE_DIR):
        if path.suffix != '.json':
            if not consistent_executor_name(path, {}):
                facts['held'].append(path.name)
            continue
        raw, witness = _read(path)
        if raw.strip(b'\0') or not re.fullmatch('foreground-[a-z0-9]{32}', path.stem):
            try:
                record = _object(raw)
                valid = consistent_executor_name(path, record) and _valid_process_record(path, record, check_identity=False)
            except (TypeError, ValueError, OverflowError):
                valid = False
            if not valid:
                facts['held'].append(path.name)
            continue
        if registrations is None:
            try:
                registrations = _registrations(root)
            except (OSError, ValueError, StoreError, RecursionError):
                # Uncertain ownership holds every damaged command, but the PID ledger is independent.
                facts['held'].append('executor ownership unreadable')
                registrations = {}
        copies = registrations.get(path.stem, [])
        if not _local(path, copies):
            facts['held'].append(path.name)
            # Keep even a legacy, unindexed receipt for independent operator investigation.
            # Another boot excludes a surviving host PID, not a surviving backend job.
            facts.setdefault('preserve', {})[path.name] = witness
            changes[path] = (raw, raw)
            continue
        facts['files'][path.name] = [witness, copies]
        changes[path] = (raw, None)
    return facts, changes


@contextlib.contextmanager
def _stopped(root):
    with _server_held(root):
        path = jsonl_append_lock_path(custody.ledger_path(root))
        _independent_file(path)
        fd = platform_layer.acquire_exclusive_file_lock(path, timeout_sec=0, owner_aware_stale=True)
        if fd is None:
            raise StoreBusy('custody writer lock unavailable')
        try:
            yield
        finally:
            platform_layer.release_exclusive_file_lock(path, fd)


def _serialize(value):
    return json.dumps(value, allow_nan=False, sort_keys=True).encode('ascii')


def _prepare(home, facts, changes, boot):
    manifest = _serialize({'version': 1, 'boot': boot, 'plan': facts, 'nonce': uuid.uuid4().hex})
    receipt = _digest(manifest)
    folder = home / receipt[:20]  # leave room for the Windows staging suffix
    home.mkdir(mode=0o700, exist_ok=True)
    _identity(home, folder=True)
    folder.mkdir(mode=0o700)
    if platform_layer.IS_WINDOWS:
        platform_layer.restrict_to_owner(str(folder))
    for path, (raw, _) in changes.items():
        write_owner_only_bytes(folder / path.name, raw)
    write_owner_only_bytes(folder / 'manifest.json', manifest)
    return receipt


def _apply(home, receipt, facts, changes, boot):
    if not re.fullmatch('[0-9a-f]{64}', receipt):
        raise ValueError('expected the exact receipt from the earlier boot')
    folder = home / receipt[:20]
    _identity(home, folder=True)
    _identity(folder, folder=True)
    manifest = _read(folder / 'manifest.json')[0]
    if _digest(manifest) != receipt:
        raise ValueError('receipt mismatch')
    prior = _object(manifest)
    if prior.get('version') != 1 or _serialize(prior.get('plan')) != _serialize(facts):
        raise ValueError('recovery plan changed; inspect and prepare again')
    if not facts['files']:
        raise ValueError('nothing eligible for repair; inspect held records')
    old = prior.get('boot')
    if type(old) is not int or old <= 0 or old == boot:
        raise ValueError('a different Windows boot is required; choose Restart')
    for path, (raw, _) in changes.items():
        if _read(folder / path.name)[0] != raw:
            raise ValueError(f'backup mismatch: {path.name}')
    for path, (_, after) in changes.items():
        if path.name in facts['held']:
            continue
        if _read(path)[1] != facts['files'][path.name][0]:
            raise ValueError(f'changed during recovery: {path.name}')
        if after is None:
            path.unlink()
        else:
            write_owner_only_bytes(path, after)
            if _read(path)[0] != after:
                raise ValueError('could not verify published ledger')
    write_owner_only_bytes(folder / 'applied.json', _serialize({'receipt': receipt, 'boot': boot}))


def recover(root: pathlib.Path, *, apply: str = '') -> dict:
    """Prepare private evidence, or apply exactly one unchanged plan after Windows Restart."""
    root = pathlib.Path(root)
    if not root.is_absolute() or '..' in root.parts or root == root.parent or layout_root(root) != root:
        raise ValueError('use the absolute physical installation data root')
    assert_test_data_path(root)
    host, boot = _host(root), platform_layer.windows_boot_id()
    if not host or type(boot) is not int or boot <= 0:
        raise ValueError('requires an identified Windows boot on a local fixed drive')
    _identity(root / 'state', folder=True)
    _installation(root)  # before even opening or clearing a server lock at the supplied path
    with _stopped(root):
        facts, changes = _plan(root, host)
        home = root / 'state' / 'custody-recovery'
        receipt = apply
        if apply:
            _apply(home, apply, facts, changes, boot)
        elif changes:
            receipt = _prepare(home, facts, changes, boot)
        return {'receipt': receipt, 'backup': str(home / receipt[:20]) if receipt else '', 'applied': bool(apply),
                'files': list(facts['files']), 'lost_lines': facts['lost_lines'], 'held': facts['held']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--data-root', required=True, type=pathlib.Path)
    parser.add_argument('--apply', metavar='RECEIPT')
    args = parser.parse_args(argv)
    if args.apply == '':
        parser.error('empty receipt')
    try:
        result = recover(args.data_root, apply=args.apply or '')
    except (OSError, ValueError, StoreError, OverflowError, RecursionError) as exc:
        print(json.dumps({'error': str(exc), 'next': 'Keep backups. Inspect before re-preparing; apply may be partial.'}),
              file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 1 if result['held'] else 0


if __name__ == '__main__':
    sys.exit(main())
