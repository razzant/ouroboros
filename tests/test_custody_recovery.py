"""Offline custody repair: fault injection on a disposable installation, never a live process."""
import json
import os
import re
import subprocess

import pytest

from ouroboros import config, custody_recovery as recovery, install_identity, owned_shutdown
from ouroboros import platform_layer, process_custody as custody, utils
from ouroboros.dialogue_unpack import _server_held
from ouroboros.store import StoreBusy, StoreError

ROW = ' {"pid": 41001, "purpose": "α\u2028β", "scope": "session"} \r\n'.encode()
BROKEN = ROW + b'\0' * 512 + b'\n' + ROW + b'{"pid":4'
REFUSED = (ValueError, StoreError, OSError)


@pytest.fixture
def root(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    monkeypatch.setenv('OUROBOROS_DATA_DIR', str(root))
    monkeypatch.setattr(config, 'DATA_DIR', root)
    assert install_identity.initialize_install()['root'] == str(root)
    monkeypatch.setattr(recovery, '_host', lambda path: 'machine-a' if path == root else '')
    monkeypatch.setattr(platform_layer, 'windows_boot_id', lambda: 71)
    custody.ledger_path(root).write_bytes(BROKEN)
    return root


def _next_boot(root, monkeypatch):
    receipt = recovery.recover(root)['receipt']
    assert re.fullmatch('[a-f0-9]{64}', receipt)
    assert custody.ledger_path(root).read_bytes() == BROKEN
    monkeypatch.setattr(platform_layer, 'windows_boot_id', lambda: 72)
    return receipt


def test_exact_physical_lines_without_signals_or_replay(root, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('must neither signal nor launch')

    monkeypatch.setattr(custody, 'signal_recorded', forbidden)
    monkeypatch.setattr(os, 'kill', forbidden)
    monkeypatch.setattr(subprocess, 'Popen', forbidden)
    panic = root / 'state/panic_stop.flag'
    panic.write_bytes(b'held')
    ledger = custody.ledger_path(root)
    assert not custody._read_ledger_strict(root)[0]
    receipt = _next_boot(root, monkeypatch)
    backup = root / 'state/custody-recovery' / receipt[:20] / ledger.name
    assert backup.read_bytes() == BROKEN
    assert recovery.recover(root, apply=receipt)['lost_lines'] == [2, 4]
    assert ledger.read_bytes() == ROW * 2 and custody._read_ledger_strict(root)[0]
    with pytest.raises(REFUSED):
        recovery.recover(root, apply=receipt)
    assert ledger.read_bytes() == ROW * 2 and backup.read_bytes() == BROKEN
    assert panic.read_bytes() == b'held'


@pytest.mark.parametrize('bad', [b'not-json\n', b'{"pid":?\n', b'{}\n', b'\0garbage\n'])
def test_other_damage_blocks_even_an_otherwise_repairable_gap(root, bad):
    ledger = custody.ledger_path(root)
    ledger.write_bytes(ROW + b'\0\n' + bad)
    with pytest.raises(ValueError):
        recovery.recover(root)
    assert ledger.read_bytes() == ROW + b'\0\n' + bad


@pytest.mark.parametrize('fault', ['same-boot', 'no-boot', 'host', 'install', 'backup', 'bytes', 'replacement'])
def test_apply_requires_original_proof_and_unchanged_files(root, monkeypatch, fault):
    ledger = custody.ledger_path(root)
    receipt = _next_boot(root, monkeypatch)
    if fault in ('same-boot', 'no-boot'):
        monkeypatch.setattr(platform_layer, 'windows_boot_id', lambda: 71 if fault == 'same-boot' else 0)
    elif fault == 'host':
        monkeypatch.setattr(recovery, '_host', lambda path: 'machine-b')
    elif fault == 'install':
        path = root / install_identity.IDENTITY_PATH
        doc = json.loads(path.read_bytes())
        path.write_text(json.dumps({**doc, 'id': '0' * 32}), encoding='utf-8')
    elif fault == 'backup':
        (root / 'state/custody-recovery' / receipt[:20] / ledger.name).write_bytes(b'\0' * len(BROKEN))
    else:
        stamp = ledger.stat().st_mtime_ns
        if fault == 'replacement':
            ledger.rename(root / 'original')  # keep inode allocated, replace with identical bytes
            ledger.write_bytes(BROKEN)
        else:
            ledger.write_bytes(BROKEN.replace(b'41001', b'41002'))
        os.utime(ledger, ns=(stamp, stamp))
    before = ledger.read_bytes()
    with pytest.raises(REFUSED):
        recovery.recover(root, apply=receipt)
    assert ledger.read_bytes() == before


def test_both_writer_locks_exclude_recovery(root, monkeypatch):
    receipt = _next_boot(root, monkeypatch)
    ledger = custody.ledger_path(root)
    with _server_held(root), pytest.raises(StoreBusy):
        recovery.recover(root, apply=receipt)
    lock = utils.jsonl_append_lock_path(ledger)
    fd = platform_layer.acquire_exclusive_file_lock(lock)
    assert fd is not None
    try:
        with pytest.raises(StoreBusy):
            recovery.recover(root, apply=receipt)
    finally:
        platform_layer.release_exclusive_file_lock(lock, fd)
    assert ledger.read_bytes() == BROKEN


def test_shared_ledger_refused(root):
    alias = root / 'other'
    alias.hardlink_to(custody.ledger_path(root))
    with pytest.raises(REFUSED):
        recovery.recover(root)
    assert alias.read_bytes() == BROKEN


def test_reboot_is_not_backend_exit_or_proof_of_locality(root, monkeypatch):
    folder = root / 'state/workspace_executor_processes'
    folder.mkdir()
    docker, unknown = [folder / f'foreground-{key * 32}.json' for key in 'ab']
    for path in (docker, unknown):
        path.write_bytes(b'\0' * 512)
    assert owned_shutdown.record_executor_process(docker, {
        'id': docker.stem, 'record_type': 'foreground', 'executor_type': 'docker_exec',
        'host_pid': 41002, 'created_at': utils.utc_now_iso(), 'container_name': 'synthetic', 'backend_pid': '41',
    })
    receipt = _next_boot(root, monkeypatch)
    assert recovery.recover(root, apply=receipt)['held'] == [docker.name, unknown.name]
    assert docker.read_bytes() == unknown.read_bytes() == b'\0' * 512
    assert custody.ledger_path(root).read_bytes() == ROW * 2


def test_interrupted_tail_then_another_spawn(root, monkeypatch):
    ledger = custody.ledger_path(root)
    row = {'pid': 41099, 'purpose': 'subsequent worker'}
    assert utils.append_jsonl(ledger, row, ensure_record_boundary=True)
    tail = ledger.read_bytes()[len(BROKEN):]
    assert tail.startswith(b'\n{')
    receipt = recovery.recover(root)['receipt']
    monkeypatch.setattr(platform_layer, 'windows_boot_id', lambda: 72)
    assert recovery.recover(root, apply=receipt)['lost_lines'] == [2, 4]
    assert ledger.read_bytes() == ROW * 2 + tail[1:]


def test_wrong_install_never_touches_lock(root):
    lock = root / 'state/server.lock'
    lock.write_bytes(b'not ours')
    (root / install_identity.IDENTITY_PATH).unlink()
    with pytest.raises(REFUSED):
        recovery.recover(root)
    assert lock.read_bytes() == b'not ours'


def test_interrupted_apply_needs_a_new_plan_for_remaining_damage(root, monkeypatch):
    folder = root / 'state/workspace_executor_processes'
    folder.mkdir()
    path = folder / f'foreground-{"d" * 32}.json'
    path.write_bytes(b'\0' * 472)
    assert owned_shutdown.record_executor_process(path, {
        'record_type': 'foreground', 'executor_type': 'local', 'host_pid': 41004, 'created_at': utils.utc_now_iso(),
    })
    receipt = _next_boot(root, monkeypatch)
    backup = root / 'state/custody-recovery' / receipt[:20]
    unlink = type(path).unlink

    def fail_one(file, *args, **kwargs):
        if file == path:
            raise PermissionError('synthetic interruption')
        return unlink(file, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(type(path), 'unlink', fail_one)
        with pytest.raises(PermissionError, match='synthetic interruption'):
            recovery.recover(root, apply=receipt)
    ledger = custody.ledger_path(root)
    assert ledger.read_bytes() == ROW * 2 and (backup / ledger.name).read_bytes() == BROKEN
    assert (backup / path.name).read_bytes() == path.read_bytes() == b'\0' * 472
    assert not (backup / 'applied.json').exists()
    with pytest.raises(ValueError, match='plan changed'):
        recovery.recover(root, apply=receipt)
    remaining = recovery.recover(root)
    assert remaining['files'] == [path.name]
    monkeypatch.setattr(platform_layer, 'windows_boot_id', lambda: 73)
    assert recovery.recover(root, apply=remaining['receipt'])['applied'] and not path.exists()


@pytest.mark.parametrize('ownership', ['pending', 'conflict', 'zeroed', 'lost'])
def test_ownership_uncertainty_is_not_a_ledger_block(root, monkeypatch, ownership):
    folder = root / 'state/workspace_executor_processes'
    folder.mkdir()
    path = folder / f'foreground-{"c" * 32}.json'
    path.write_bytes(b'\0' * 472)
    entry = owned_shutdown._executor_entry(path, {
        'record_type': 'foreground', 'executor_type': 'local', 'host_pid': 41003, 'created_at': utils.utc_now_iso(),
    })
    if ownership != 'lost':
        assert owned_shutdown._write_pending(root, entry)
    if ownership == 'conflict':
        assert owned_shutdown._write_pending(root, {**entry, 'executor_type': 'docker_exec'})
    elif ownership == 'zeroed':
        owned_shutdown.owned_processes_path(root).write_bytes(b'\0' * 512)
    receipt = _next_boot(root, monkeypatch)
    result = recovery.recover(root, apply=receipt)
    assert custody.ledger_path(root).read_bytes() == ROW * 2
    assert path.exists() == (ownership != 'pending') == (path.name in result['held'])
    assert (root / 'state/custody-recovery' / receipt[:20] / path.name).read_bytes() == b'\0' * 472
    if path.exists():
        held = recovery.recover(root)
        assert not held['files'] and held['receipt'] and held['held']
        monkeypatch.setattr(platform_layer, 'windows_boot_id', lambda: 73)
        with pytest.raises(ValueError, match='nothing eligible'):
            recovery.recover(root, apply=held['receipt'])
        assert path.read_bytes() == b'\0' * 472
