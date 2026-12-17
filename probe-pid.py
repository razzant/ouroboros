#!/usr/bin/env python3
"""One-shot Linux qualification for Ouroboros #4622 / #3229."""

import array
from contextlib import contextmanager
import errno
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from types import ModuleType

COMMIT = 'd28957ad312559277bf5f7e60b80f686ed6ba5f1'
BLOB = 'ecc729f2edc3eea643d55b8d7b90a20e4cbe08bc'
SOURCE_SHA256 = '1b21ebedd536d11769d624eb9eea773194b38376109ca14c2edc91ccf5e8b0b3'
SCRIPT = Path(__file__).resolve()
PYTHON = [sys.executable, '-I', '-S', '-B', str(SCRIPT)]
NS_TYPES = ('user', 'pid', 'mnt', 'net')
STALE_SEC = 3600
PASS = 0
FAIL = 1
UNSUPPORTED = 77


class Unsupported(Exception):
    pass


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def emit(event, **facts):
    print(json.dumps({'event': event, **facts}, sort_keys=True), flush=True)


def checked_source(source):
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    require(digest == SOURCE_SHA256, f'platform_layer.py SHA-256 mismatch: {digest}')
    return raw


def load_lock_module(source):
    # The file is executed whole; only unrelated facade imports are stubbed.
    # If the measured path calls a stub, the observation is invalid.
    def unused(*args, **kwargs):
        raise RuntimeError('Unexpected execution of an unrelated product facade')

    raw = checked_source(source)
    package = ModuleType('ouroboros')
    package.__path__ = []
    sys.modules['ouroboros'] = package
    for suffix, names in {
        'git_selection': ('keep_reached_git',),
        'platform_peer': ('local_connection_peer',),
        'platform_tcp_owner': (),
        'platform_process_target': ('capture_process_stop_target', 'observe_child_exit',
                                    'retained_child_group', 'job_members_running', 'release_job_members'),
    }.items():
        stub = ModuleType(f'ouroboros.{suffix}')
        for name in names:
            setattr(stub, name, unused)
        sys.modules[stub.__name__] = stub
        setattr(package, suffix, stub)
    lib = ModuleType('ouroboros.platform_layer')
    lib.__file__ = str(source)
    sys.modules[lib.__name__] = lib
    exec(compile(raw, str(source), 'exec', dont_inherit=True), lib.__dict__)
    return lib


def identity(stat):
    return (stat.st_dev, stat.st_ino)


def namespace_facts():
    return {name: os.readlink(f'/proc/self/ns/{name}') for name in NS_TYPES}


def proc_facts(*, init):
    pid = os.getpid()
    proc_link = os.readlink('/proc/self')
    fields = Path('/proc/self/stat').read_text().split(' (', 1)
    ticks = int(fields[1].rsplit(') ', 1)[1].split()[19])  # /proc stat field 22
    require(proc_link == fields[0] == str(pid), 'procfs PID disagrees with getpid()')
    require((pid == 1) == init, f'unexpected PID-role: {pid}, expected init={init}')
    return {'pid': pid, 'proc_self': proc_link, 'start_ticks': ticks, 'ns': namespace_facts()}


def pin_pid_namespace(sockfd):
    # Keep even the exited namespace's object alive until the comparison so
    # Linux cannot recycle its inode and make two different namespaces look equal.
    fd = os.open('/proc/self/ns/pid', os.O_RDONLY)
    try:
        with socket.socket(fileno=sockfd) as channel:
            channel.sendmsg([b'N'], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array('i', [fd]))])
    finally:
        os.close(fd)


def lock_record(path):
    with path.open('rb') as handle:
        st = os.fstat(handle.fileno())
        return {'identity': list(identity(st)), 'mtime_ns': st.st_mtime_ns,
                'stamp': handle.read(512).decode('ascii')}


def marker(record):
    fields = record['stamp'].split()
    return fields[:2] == [f'pid={os.getpid()}', 'ouroboros_flock=won']


def check_kernel(path, *, held):
    import fcntl

    # A separate open file description. The hold probe uses the real kernel,
    # even if the product regressively returns a plausible descriptor/outcome.
    with path.open('r+b') as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            require(held and error.errno in (errno.EAGAIN, errno.EWOULDBLOCK),
                    f'Unexpected direct flock refusal: {error}')
        else:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            require(not held, 'Kernel did not exclude a second open file description')


def acquire(lib, path, *, expected):
    outcome = {}
    fd = lib.acquire_exclusive_file_lock(path, timeout_sec=0, stale_sec=STALE_SEC,
                                         owner_aware_stale=True, outcome=outcome)
    require(outcome.get('reason') == expected, f'acquisition ({expected} expected): {outcome}')
    if expected == 'acquired':
        require(fd is not None and identity(os.fstat(fd)) == identity(path.stat()), 'No valid same-file handle')
    else:
        require(fd is None, 'Contender unexpectedly acquired')
    return fd


def replace_stale(lib, lock, event):
    before = lock_record(lock)
    require(marker(before), 'Missing marked lock with current PID')
    require(time.time_ns() - before['mtime_ns'] < STALE_SEC * 10**9,
            'Marked lock is too old to distinguish recovery from an age-based eviction')
    require(lib.pid_is_alive(os.getpid()), 'Recorded PID must be alive from the contender')
    # Observe old inode without keeping the holder's open file description alive.
    with lock.open('rb') as old:
        check_kernel(lock, held=False)
        fd = acquire(lib, lock, expected='acquired')
        after = lock_record(lock)
        require(tuple(before['identity']) == identity(os.fstat(old.fileno())), 'Wrong original file')
        require(before['identity'] != after['identity'], 'Named inode was not replaced')
        require(marker(after), 'New lock is not marked')
        check_kernel(lock, held=True)
    emit(event, before=before, after=after, same_pid_alive=True, old_flock='available', new_flock='held')
    return fd


def nested(phase, source, lock, arg=None):
    facts = proc_facts(init=phase != 'live')
    emit('phase_started', phase=phase, **facts)
    outer = json.loads(os.environ.get('PID_CHECK_OUTER', '{}'))
    require(all(name in outer and outer[name] != facts['ns'][name] for name in NS_TYPES),
            'Worker must be launched by the isolated probe')
    require(str(lock) == os.environ.get('PID_CHECK_LOCK') and lock.name == 'check.lock'
            and lock.parent.parent == Path('/tmp') and lock.parent.name.startswith('ouroboros-pid-check-')
            and lock.parent.stat().st_mode & 0o777 == 0o700,
            'Worker must use the wrapper’s private scratch lock')
    if phase in ('first', 'second'):
        pin_pid_namespace(int(arg))
    if phase == 'exec':
        require(json.loads(arg) == facts, 'PID, procfs start time or namespace changed across exec')
    lib = load_lock_module(source)
    if not lib.kernel_file_locks_enforced(lock):
        raise Unsupported('filesystem selected the name-only lock tier')
    if phase == 'first':
        fd = acquire(lib, lock, expected='acquired')
        record = lock_record(lock)
        require(marker(record), 'Fresh lock is not marked')
        check_kernel(lock, held=True)
        emit('first_owner_exiting', record=record, fd=fd, flock='held', exit='os._exit(0)')
        os._exit(0)  # Intentionally no close or release; Linux closes the owned descriptor.
    if phase == 'live':
        before = lock_record(lock)
        require(before['stamp'].split()[:2] == ['pid=1', 'ouroboros_flock=won'], 'Unexpected holder stamp')
        check_kernel(lock, held=True)
        acquire(lib, lock, expected='contention')
        require(lock_record(lock) == before, 'Live holder lost the named file or its stamp')
        emit('live_holder_retained', record=before, flock='held')
        return
    if phase == 'exec':
        fd = replace_stale(lib, lock, 'after_exec_reclaimed')
        lib.release_exclusive_file_lock(lock, fd)
        require(not lock.exists(), 'Normal release did not remove the test sidecar')
        return
    require(phase == 'second', 'unknown phase')
    fd = replace_stale(lib, lock, 'after_pid_reuse_reclaimed')
    product_record = lock_record(lock)
    subprocess.run(PYTHON + ['--phase', 'live', str(source), str(lock)],
                   stdin=subprocess.DEVNULL, timeout=5, check=True)
    require(lock_record(lock) == product_record, 'Holder changed while its contender tried')
    lib.release_exclusive_file_lock(lock, fd)
    require(not lock.exists(), 'Normal release did not remove the test sidecar')

    # Deliberately synthesize a pre-#4622 lock header with the reused PID and no
    # real hold. The old PID-based interpretation must still refuse to evict it.
    old = time.time() - 2 * STALE_SEC
    with lock.open('x', encoding='ascii') as handle:
        handle.write(f'pid={os.getpid()} ts={old}\n')
    os.utime(lock, (old, old))
    legacy = lock_record(lock)
    require(time.time_ns() - legacy['mtime_ns'] > STALE_SEC * 10**9, 'Legacy sidecar is not old')
    check_kernel(lock, held=False)
    acquire(lib, lock, expected='contention')
    require(lock_record(lock) == legacy, 'Legacy sidecar was modified or replaced')
    emit('legacy_lock_retained', record=legacy, flock='available')
    lock.unlink()  # only our synthetic sidecar, in the private temporary directory

    fd = acquire(lib, lock, expected='acquired')
    require(not os.get_inheritable(fd), 'Lock fd would survive exec')
    check_kernel(lock, held=True)
    emit('before_exec', record=lock_record(lock), fd_inheritable=False, flock='held')
    os.execv(sys.executable, PYTHON + ['--phase', 'exec', str(source), str(lock), json.dumps(facts)])


@contextmanager
def invoke(unshare, phase, source, lock, outer):
    receiver, sender = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    with receiver, sender:
        command = [unshare, '--user', '--map-current-user', '--pid', '--fork',
                   '--kill-child', '--mount-proc', '--net', '--']
        command += PYTHON + ['--phase', phase, str(source), str(lock), str(sender.fileno())]
        result = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                env={'PATH': '/usr/bin:/bin', 'LC_ALL': 'C',
                                     'PID_CHECK_OUTER': json.dumps(outer), 'PID_CHECK_LOCK': str(lock)},
                                pass_fds=(sender.fileno(),), timeout=15)
        print(result.stdout, end='', flush=True)
        if result.stderr:
            print(result.stderr, file=sys.stderr, end='', flush=True)
        if result.returncode == UNSUPPORTED or (
            result.returncode and not result.stdout and result.stderr.startswith('unshare:')
            and any(text in result.stderr for text in (
                'Operation not permitted', 'Permission denied', 'Invalid argument',
                'Function not implemented', 'No space left on device',
                'Too many users', 'unrecognized option'))
        ):
            raise Unsupported(f'{phase}: local namespace setup or enforced flock unavailable')
        require(result.returncode == 0, f'{phase}: unshare exit={result.returncode}')
        rows = [json.loads(line) for line in result.stdout.splitlines()]
        require(rows and rows[0]['event'] == 'phase_started' and rows[0]['phase'] == phase,
                f'{phase}: no exact worker start evidence')
        receiver.setblocking(False)
        data, fds, flags, _ = socket.recv_fds(receiver, 1, 1, socket.MSG_CMSG_CLOEXEC)
        try:
            require(data == b'N' and len(fds) == 1 and not (flags & socket.MSG_CTRUNC),
                    'Missing unique PID namespace handle')
            require(os.readlink(f'/proc/self/fd/{fds[0]}') == rows[0]['ns']['pid'],
                    'Received PID namespace differs from measured PID namespace')
            yield rows, identity(os.fstat(fds[0]))
        finally:
            for fd in fds:
                os.close(fd)


def run(source):
    if sys.platform != 'linux' or os.getuid() == 0 or os.geteuid() == 0:
        raise Unsupported('requires an ordinary non-root user on a Linux test guest')
    unshare = shutil.which('unshare', path='/usr/bin:/bin')
    if unshare is None:
        raise Unsupported('stock util-linux unshare not found')
    checked_source(source)
    outer = namespace_facts()
    emit('run_started', issue=3229, pr=4622, commit=COMMIT, git_blob=BLOB, sha256=SOURCE_SHA256,
         linux=platform.release(), architecture=platform.machine(), python=platform.python_version(),
         outer_ns=outer)
    with tempfile.TemporaryDirectory(prefix='ouroboros-pid-check-', dir='/tmp') as temp:
        lock = Path(temp) / 'check.lock'
        with invoke(unshare, 'first', source, lock, outer) as (a, ns_a):
            require([row['event'] for row in a] == ['phase_started', 'first_owner_exiting'],
                    'First phase did not reach exit with a held descriptor')
            require(lock_record(lock) == a[1]['record'], 'First owner did not leave the same named sidecar')
            with invoke(unshare, 'second', source, lock, outer) as (b, ns_b):
                require([row['event'] for row in b] == [
                    'phase_started', 'after_pid_reuse_reclaimed', 'phase_started',
                    'live_holder_retained', 'legacy_lock_retained', 'before_exec',
                    'phase_started', 'after_exec_reclaimed',
                ], 'Second phase did not complete all controls')
                require(ns_a != ns_b, 'First and second PID namespaces are identical')
                require(all(a[0]['ns'][name] != outer[name] and b[0]['ns'][name] != outer[name]
                            for name in NS_TYPES), 'Isolation from the outer process was not established')
                require(a[0]['pid'] == b[0]['pid'] == 1 and a[0]['proc_self'] == b[0]['proc_self'] == '1',
                        'The same PID was not observed in both procfs mounts')
                require(a[1]['record'] == b[1]['before'], 'Reclamation did not start at the first owner’s file')
                require(b[2]['phase'] == 'live' and b[2]['ns'] == b[0]['ns'] and b[2]['pid'] != b[0]['pid']
                        and b[3]['record'] == b[1]['after'], 'Wrong object or contender in live control')
                require(b[6]['phase'] == 'exec' and b[7]['before'] == b[5]['record'], 'Wrong object in exec control')
                require(not lock.exists(), 'Test sidecar still present after normal final release')
    emit('PASS', scope='marked owner-aware Linux flock; live hold, legacy and same-PID exec controls')


def main(args):
    try:
        if len(args) in (4, 5) and args[0] == '--phase':
            nested(args[1], Path(args[2]), Path(args[3]), args[4] if len(args) == 5 else None)
        elif len(args) == 1 and not args[0].startswith('-'):
            run(Path(args[0]).resolve(strict=True))
        else:
            print(f'Usage: python3 -I -S -B {SCRIPT.name} platform_layer.py', file=sys.stderr)
            return 2
    except Unsupported as error:
        emit('UNSUPPORTED', reason=str(error))
        return UNSUPPORTED
    except (OSError, ValueError, KeyError, RuntimeError, ImportError, subprocess.SubprocessError) as error:
        emit('FAIL', reason=f'{type(error).__name__}: {error}')
        return FAIL
    return PASS


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
