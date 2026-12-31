"""Recover the Windows installation ledger once under server admission, never during a stop.

A lost registration and an exited process are different facts. Keep the unknown
in the file itself until a later Windows boot excludes surviving local writers.
The header has no PID: compaction preserves it and an older strict reader refuses it.
"""
from __future__ import annotations

import hashlib
import json
import logging
import pathlib
import stat
import uuid

from ouroboros import platform_layer as platform, process_custody as custody
from ouroboros.install_identity import IDENTITY_PATH, canonical_root, recorded_id
from ouroboros.owned_shutdown import owned_records
from ouroboros.process_identity import observe_process
from ouroboros.utils import append_jsonl, jsonl_append_lock_path, utc_now_iso, write_owner_only_bytes

log = logging.getLogger(__name__)


def _independent(path, *, folder=False):
    info = path.lstat()
    if (getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or not (stat.S_ISDIR(info.st_mode) if folder else stat.S_ISREG(info.st_mode) and info.st_nlink == 1)):
        raise ValueError(f'not an independent file or directory: {path.name}')


def _place(root):
    _independent(root / IDENTITY_PATH)
    ident = recorded_id(root)
    host = platform.windows_recovery_host()
    if not ident or not host or not platform.windows_recovery_fixed_drive(root):
        raise ValueError('cannot identify this local Windows installation')
    return hashlib.sha256(f'{host}:{ident}:{root}'.encode('utf-8')).hexdigest()


def _split(root, raw):
    """Keep whole physical lines, including repeated keys and a valid unterminated last row."""
    kept, lost = [], []
    for number, line in enumerate(raw.splitlines(keepends=True), 1):
        content = line.rstrip(b'\r\n')
        if content and not content.strip(b'\0'):
            lost.append(number)
        else:
            kept.append(line)
    body = b''.join(kept)
    readable, rows, _ = custody._read_ledger_records(root, strict=True, snapshot=body)
    if not readable:
        raise ValueError('damage other than a zero-filled record; inspect state/process_ledger.jsonl offline')
    return body, rows, lost


def _survivors(root, rows):
    """Recover a missing Claudexor registration, not another drive's or another version of a PID.

    Launch copies already reach their consumers through launch_custody. The index
    follows the ledger write: its silence can never exclude another survivor.
    """
    versions = []
    records = owned_records(root, strict=True, pid_versions=versions)
    occupied = {custody.custody_key(row) for row in rows}
    for entry in records:
        row = entry.get('ledger_entry')
        pid = entry.get('host_pid')
        if (entry.get('kind') != 'supervised' or not isinstance(row, dict) or type(pid) is not int
                or not 0 < pid < 2**32 or ('pid', pid) in occupied or entry.get('record_id') != f'pid-{pid}'
                or entry.get('drive_root') != str(root) or entry.get('record_path') != str(custody.ledger_path(root))
                or type(row.get('pid')) is not int or row['pid'] != pid or custody.custody_key(row) != ('pid', pid)
                or row.get('scope') not in ('session', 'daemon') or row.get('purpose') != 'claudexor_daemon'
                or any(row.get(k) != entry.get(k) for k in ('purpose', 'scope', 'owner_task'))
                or any(v.get('record_id') == entry['record_id'] and v.get('ledger_entry') != row for v in versions)):
            continue
        birth, alive = observe_process(pid)
        fp = row.get('fingerprint')
        if (alive and birth and isinstance(fp, dict) and entry.get('birth') == birth
                and (fp.get('start_time_boot') or fp.get('start_time')) == birth
                and row.get('kernel_birth', birth) in ('', birth)):
            yield row  # no invented registration time; signal paths still measure again


def _plan(root, raw, place, boot, reference):
    old = custody.WINDOWS_GAP.match(raw)
    body, rows, lost = _split(root, raw[old.end():] if old else raw)
    if old and (old[1].decode() != place or not 0 < int(old[2]) < 2**32):
        raise ValueError('gap belongs to a different installation; cannot retire it here')
    if old:
        lost = [number + 1 for number in lost]  # the backup includes the previous header
    if not lost:
        if not old or not boot or boot == int(old[2]):
            return None
        return body, {'state': 'prior_local_writers_excluded', 'prior': old[3].decode()}
    restored = list(_survivors(root, rows))
    if body and not body.endswith(b'\n'):
        body += b'\n'  # a later append must start a fresh record
    if restored:
        body += b''.join(json.dumps(row).encode('ascii') + b'\n' for row in restored)
    marker = json.dumps({'windows_custody_gap': f'{place}:{boot}:{reference}'}, separators=(',', ':'))
    result = marker.encode('ascii') + b'\n' + body
    if not custody._read_ledger_records(root, strict=True, snapshot=result, known_only=True)[0]:
        raise ValueError('recovered rows failed validation')
    return result, {'state': 'prior_local_writers_unknown', 'lost_lines': lost, 'restored': len(restored)}


def _repair(root, path, raw):
    place, boot = _place(root), platform.windows_boot_id()
    if not 0 < boot < 2**32:
        raise ValueError('Windows boot cannot be measured')
    reference = uuid.uuid4().hex
    plan = _plan(root, raw, place, boot, reference)
    if plan is None:
        return None
    payload, facts = plan
    home = root / 'state' / 'custody-recovery'
    home.mkdir(mode=0o700, exist_ok=True)
    _independent(home, folder=True)
    folder = home / reference
    folder.mkdir(mode=0o700)
    platform.restrict_to_owner(str(folder))
    original = folder / path.name
    facts.update(ts=utc_now_iso(), type='process_ledger_recovery', backup=reference,
                 original_sha256=hashlib.sha256(raw).hexdigest(), proposed_sha256=hashlib.sha256(payload).hexdigest())
    write_owner_only_bytes(original, raw)
    write_owner_only_bytes(folder / 'plan.json', json.dumps(facts).encode('ascii'))
    staged = folder / 'replacement'
    write_owner_only_bytes(staged, payload)
    if (original.read_bytes() != raw or staged.read_bytes() != payload
            or json.loads((folder / 'plan.json').read_bytes()) != facts):
        raise OSError('recovery copy verification failed')
    # No flush under the common lock. The old timeout path could append without it:
    # deny write sharing over the final comparison AND atomic Windows rename.
    lock = jsonl_append_lock_path(path)
    fd = platform.acquire_exclusive_file_lock(lock, timeout_sec=0.25, stale_sec=10.0, owner_aware_stale=True)
    if fd is None:
        raise OSError('process ledger busy')
    try:
        _independent(path)
        platform.windows_replace_unchanged(staged, path, raw)
    finally:
        platform.release_exclusive_file_lock(lock, fd)
    return facts


def recover_at_start(root: pathlib.Path) -> dict | None:
    """The admitted server only, after pending Panic duties. Failure leaves strict checks in force."""
    if not platform.IS_WINDOWS:
        return None
    root = pathlib.Path(root).resolve()
    path = custody.ledger_path(root)
    try:
        if canonical_root() != root:
            raise ValueError('not the canonical installation')
        try:
            _independent(path.parent, folder=True)
            _independent(path)
        except FileNotFoundError:
            return None
        raw = custody._ledger_bytes(root, custody.LIMITED_LEDGER_CAP)
        if custody._read_ledger_records(root, strict=True, snapshot=raw)[0]:
            return None
        facts = _repair(root, path, raw)
        if facts is None:
            return None
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, OverflowError) as exc:
        log.warning('Windows process ledger recovery refused; retain the originals', exc_info=True)
        facts = {'ts': utc_now_iso(), 'type': 'process_ledger_recovery', 'state': 'unconfirmed', 'error': type(exc).__name__}
    log.warning('Windows process ledger recovery: %s', facts)
    append_jsonl(root / 'logs' / 'supervisor.jsonl', facts, lock_timeout_sec=0)
    return facts


def update_hold(root):
    """Do not interrupt work for an update already known to be unsafe. Keep the final writer check."""
    if not platform.IS_WINDOWS:
        return []
    try:
        with custody.ledger_path(root).open('rb') as stream:
            gap = custody.WINDOWS_GAP.match(stream.read(160))
    except FileNotFoundError:
        return []
    except OSError:
        return ['custody_ledger:unreadable']
    return ['custody_ledger: prior writers unknown; restart Windows and reopen Ouroboros'] if gap else []
