#!/usr/bin/env python3
"""Native GTK qualification of one real AppImage in a clean X11 CI container.

Run through safe_test, inside a network-disabled, non-root disposable container:
qualify_linux_matrix.py APPIMAGE EVIDENCE HOST, with the build's
gtk-manifest.json and repo_bundle_manifest.json beside the AppImage. A HOST named
*-without-gles has no libGLESv2: there the product must choose its browser mode.
Only an inert loopback provider is configured through the real onboarding API. It
refuses every generation request: the product's own first meeting after Setup is
counted apart, and any other request fails qualification. A recorded HTML suffix
in the disposable repo exercises the real MainApi bridge and reports real typing.
It is a local commit, because the first start resets uncommitted changes there.
The AppImage bytes are never edited. A local comment-only fixture commit then
exercises the production cold source-launcher handoff. No update feed is used.
Every case keeps its own result, and a failure never hides the cases after it.
"""
from __future__ import annotations

from collections import Counter
import contextlib
import ctypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import platform
import re
import runpy
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
import urllib.error
import uuid


DESKTOP_KEYS = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'ouroboros/desktop_media.py'))['LINUX_DESKTOP_KEYS']

HOST_GRAPHICS = ('libGL.so.1', 'libEGL.so.1', 'libGLESv2.so.2', 'libGLdispatch.so.0', 'libgbm.so.1', 'libdrm.so.2')
GLES = 'libGLESv2.so.2'  # the shipped libepoxy aborts any window without it, so such a host gets the browser mode
HOST_DRIVER = 'libEGL_mesa.so.0'  # mapped only once a window process has really started the host's Mesa
# The package's GTK stack and the host's Mesa both use these. The product's decision on #4752, written down here so
# that a package which does not follow it cannot pass: the host's newer copies, and the package's libwayland-server,
# which a new Mesa no longer brings.
CONTESTED = {'libstdc++.so.6': 'host', 'libgcc_s.so.1': 'host', 'libwayland-client.so.0': 'host',
             'libwayland-server.so.0': 'package'}
OWNERS = {**dict.fromkeys((*HOST_GRAPHICS, HOST_DRIVER), 'host'), **CONTESTED}
OBSERVED = ('libX11.so.6',)  # recorded beside them, never judged: a new Mesa warns about the package's older one
PAINTED_COLOURS = 32  # an empty window is one flat colour; drawn text alone gives dozens of shades
OTHER_PICTURE = 0.01  # mean pixel difference: a blinking caret stays far below it, a replaced page far above
DRAFT = 'Synthetic draft, never sent'
FIRST_MEETING = 'My human pressed Start at the end of setup at '  # supervisor/first_meeting.py, objective()
CASES = ('frozen', 'source-handoff', 'no-display', 'renderer-loss', 'renderer-loss-configured', 'package-rule',
         'direct-entry', 'missing-backend')
CASES_WITHOUT_GLES = ('no-gles', 'no-gles-source')
LAUNCHER_END = 90  # seconds an ordinary close may take the launcher
HELPERS_END = 15  # seconds the launcher's helpers may outlive it
RUNTIME_END = 120  # seconds the AppImage's own runtime then has to delete the package it unpacked, as in ci.yml
WATCHED = 60  # seconds a late helper is still watched: a slow one is told from one that stays
# Printed about graphics: counted in the summary and never a verdict.
GRAPHICS = re.compile(r"Xlib is not thread-safe|Disabled hardware acceleration|Could not create default EGL display|"
                      r"Couldn't open lib[\w.]+|(?:MESA|libEGL)[\w-]*:? \w+")
# Printed by glibc, libstdc++ or Python as they end a process whose memory is broken: always a failure.
BROKEN = re.compile(r'corrupted (?:size|double-linked)|double free or corruption|\*\*\* [\w ]+ detected \*\*\*|'
                    r'\b(?:[cm]alloc|realloc|free|malloc_consolidate|m(?:un|re)map_chunk)\(\): |'
                    r'terminate called|Fatal (?:glibc|Python) error|Segmentation fault')
CRASHES = {-number for number in (signal.SIGABRT, signal.SIGSEGV, signal.SIGBUS, signal.SIGILL, signal.SIGFPE)}


def setup_payload(base_url):
    """The real wizard contract, without credentials, subscriptions or installs."""
    return {'OPENAI_COMPATIBLE_BASE_URL': base_url,
            'OUROBOROS_MODEL': 'openai-compatible::native-qualification-inert',
            'OUROBOROS_RUNTIME_MODE': 'advanced',
            'subscriptionsConnected': False, 'skipSubscriptionPresets': True,
            'starter_skills': []}


def fixture_receiver(evidence, nonce):
    """One loopback listener for bridge evidence and a NON-generating provider."""
    received, unexpected = [], []

    class Receiver(BaseHTTPRequestHandler):
        def answer(self, status, body):
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def do_GET(self):
            self.answer(200 if self.path == '/v1/models' else 404,
                        {'object': 'list', 'data': [{'id': 'native-qualification-inert', 'object': 'model'}]}
                        if self.path == '/v1/models' else {'error': 'fixture route not supported'})

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get('Content-Length', 0))).decode()
            if self.path == '/bridge':
                data = json.loads(raw)
                if data.get('nonce') != nonce:
                    self.answer(403, {'error': 'wrong witness nonce'})
                    return
                received.append(data)
                self.answer(200, {'ok': True})
                return
            if FIRST_MEETING in raw:
                self.server.first_meeting.append({'path': self.path, 'bytes': len(raw), 'holds_draft': DRAFT in raw})
                self.answer(503, {'error': 'native qualification never generates'})
                return
            attempt = {'method': 'POST', 'path': self.path, 'body': raw, 'refused': True}
            unexpected.append(attempt)
            with (evidence / 'unexpected-generation.jsonl').open('a') as stream:
                stream.write(json.dumps(attempt) + '\n')
            self.answer(503, {'error': 'native qualification never generates'})

        def log_message(self, *args):
            pass

    receiver = ThreadingHTTPServer(('127.0.0.1', 0), Receiver)
    receiver.first_meeting = []
    threading.Thread(target=receiver.serve_forever, daemon=True).start()
    return receiver, received, unexpected


def complete_setup(port, base_url, evidence):
    payload = setup_payload(base_url)
    (evidence / 'setup-payload.json').write_text(json.dumps(payload, indent=2))
    request = urllib.request.Request(f'http://127.0.0.1:{port}/api/onboarding/complete',
                                     data=json.dumps(payload).encode(),
                                     headers={'Content-Type': 'application/json'})
    try:
        response = urllib.request.urlopen(request, timeout=60)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        raw = response.read().decode()
        (evidence / 'setup-response.json').write_text(json.dumps({'status': response.status, 'body': raw}, indent=2))
        assert response.status == 200, raw
        result = json.loads(raw)
        assert result.get('ok') is True and result.get('restart_required') is False, result
    with urllib.request.urlopen(f'http://127.0.0.1:{port}/api/onboarding', timeout=10) as response:
        (evidence / 'setup-readiness.json').write_text(json.dumps({'status': response.status}))
        assert response.status == 204, 'Completed fixture must be structurally configured'


def install_witness(page, receiver_port, nonce, evidence):
    original = page.read_text()
    # Keep the original UI. In particular, never dismiss its blocking overlay.
    suffix = """<script>
    (() => {
        function visible(node) {
            if (!node || !node.innerText.trim()) return false;
            const box = node.getBoundingClientRect(), style = getComputedStyle(node);
            return box.width > 0 && box.height > 0 && box.bottom > 0 && box.right > 0 &&
                box.top < innerHeight && box.left < innerWidth &&
                style.display !== 'none' && style.visibility === 'visible' && Number(style.opacity) > 0;
        }
        function ready() {
            return document.readyState === 'complete' && !document.querySelector('#onboarding-overlay') &&
                visible(document.querySelector('#primary-sidebar')) &&
                document.querySelector('#primary-sidebar').innerText.includes('Main Chat') &&
                visible(document.querySelector('#content'));
        }
        const report = data => fetch('http://127.0.0.1:PORT/bridge', {method:'POST',
            body:JSON.stringify({nonce:'NONCE', ...data})});
        // Real input only: a pointer move tells where the message field is now, typing tells what it holds.
        const field = () => document.querySelector('#chat-input');
        document.addEventListener?.('mousemove', event => {
            const box = field()?.getBoundingClientRect();
            if (event.isTrusted && box?.width)
                report({field:[box.left + box.width / 2, box.top + box.height / 2].map(Math.round)});
        }, true);
        document.addEventListener?.('input', event => {
            if (event.isTrusted && event.target === field()) report({typed:event.target.value});
        }, true);
        let busy = false;
        const witness = setInterval(async () => {
            if (busy || !window.pywebview?.api?.shell_info || !ready()) return;
            busy = true;
            try {
                await document.fonts.ready;
                await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
                const info = await window.pywebview.api.shell_info();
                if (!ready()) return;
                await report({info, title:document.title, href:location.href,
                    overlay_absent:true, main_visible:true, text:document.body.innerText.slice(0,2000)});
                clearInterval(witness);
            } finally { busy = false; }
        }, 200);
    })();
    </script>""".replace('PORT', str(receiver_port)).replace('NONCE', nonce)
    page.write_text(original + suffix)
    (evidence / 'bridge-instrumentation.html').write_text(suffix)
    return original


def assert_bridge(proof, source, revision, port):
    assert proof['info']['source_launcher'] is source, proof
    assert proof['info']['source_revision'] == revision, proof
    assert proof.get('href') == f'http://127.0.0.1:{port}/', proof
    assert proof.get('overlay_absent') is True and proof.get('main_visible') is True, proof


def refresh_fixture_endpoint(settings_path, base_url, evidence):
    """Only the ephemeral endpoint changes between cold launches; no setup replay."""
    saved = json.loads(settings_path.read_text())
    before = saved['OPENAI_COMPATIBLE_BASE_URL']
    saved['OPENAI_COMPATIBLE_BASE_URL'] = base_url
    settings_path.write_text(json.dumps(saved, indent=2))
    (evidence / 'fixture-endpoint-refresh.json').write_text(json.dumps({'before': before, 'after': base_url}))


def run(*args, **kwargs):
    return subprocess.check_output(args, text=True, **kwargs).strip()


def wait_for(read, description, timeout=180, process=None):
    deadline, refused = time.monotonic() + timeout, ''
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f'{description}: AppImage exited first with {process.returncode}')
        try:
            value, refused = read(), ''
            if value:
                return value
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            refused = f' ({type(error).__name__}: {error})'  # tried again, and named if the last try still ended so
        time.sleep(0.25)
    raise RuntimeError(f'Timed out: {description}{refused}')


def commit_fixture(repo, path, message):
    """Commit one file of the disposable repo, which the first start would otherwise reset; returns the new HEAD."""
    git = ('git', '-C', str(repo), '-c', 'core.hooksPath=/dev/null',
           '-c', 'user.name=Native qualification', '-c', 'user.email=qa@example.invalid')
    # The running product uses the same repository: its index lock may refuse a commit for a moment.
    wait_for(lambda: run(*git, 'commit', '--only', path, '-m', message), f'commit of {path}', timeout=60)
    return run(*git, 'rev-parse', 'HEAD')


def descendants(*pids):
    parents = {}
    for status in Path('/proc').glob('[0-9]*/status'):
        try:
            fields = dict(line.split(':', 1) for line in status.read_text().splitlines() if ':' in line)
            parents[int(status.parent.name)] = int(fields['PPid'])
        except (OSError, ValueError, KeyError):
            pass
    found = set(pids)
    while more := {child for child, parent in parents.items() if parent in found} - found:
        found |= more
    return found


def find_window(title, evidence, launcher_pid, wm_class='Ouroboros'):
    """Observe actual clients and their raw properties; an error is never absence."""
    reader = Path(__file__).with_name('x11_window_identity.py')
    args = [sys.executable, '-I', '-S', str(reader)]
    observed = subprocess.run(args, capture_output=True, timeout=10)
    report = {'argv': args, 'returncode': observed.returncode,
              'stdout': observed.stdout.decode('ascii', errors='backslashreplace'),
              'stderr': observed.stderr.decode('utf-8', errors='backslashreplace'),
              'requested_title': title, 'launcher_pid': launcher_pid, 'requested_class': wm_class}
    # Keep every poll, including failures, and the last observation for inspection.
    with (evidence / 'window-search.jsonl').open('a') as stream:
        stream.write(json.dumps(report) + '\n')
    (evidence / 'window-search.json').write_text(json.dumps(report, indent=2))
    if observed.returncode != 0 or observed.stderr:
        raise RuntimeError(f'X11 identity reader failed: {report}')
    try:
        observation = json.loads(observed.stdout)
    except ValueError as exc:
        raise RuntimeError(f'Invalid X11 identity response: {report}') from exc
    return runpy.run_path(str(reader))['select_window'](observation, launcher_pid, title, wm_class)


def x11_clients():
    """Every window the window manager lists. A failed reading raises, so it can never pass for "no window"."""
    reader = Path(__file__).with_name('x11_window_identity.py')
    return json.loads(run(sys.executable, '-I', '-S', str(reader), timeout=10))['windows']


CLIENT_IDS = '''import json, runpy, sys
reader = runpy.run_path(sys.argv[1])
x = reader['X11']()
listed = x.property(x.lib.XDefaultRootWindow(x.display), '_NET_CLIENT_LIST')
ids = reader['property_value'](listed, x.atom('WINDOW'), 32)
if ids is None:
    raise RuntimeError('Window manager has no _NET_CLIENT_LIST; cannot establish client absence')
print(json.dumps(ids))
'''


def client_ids():
    """The listed windows by id alone. Only the root window is asked, so one that is closing cannot fail this reading."""
    reader = Path(__file__).with_name('x11_window_identity.py')
    observed = subprocess.run([sys.executable, '-I', '-S', '-c', CLIENT_IDS, str(reader)], capture_output=True, text=True,
                              timeout=10)
    if observed.returncode != 0 or observed.stderr:  # not CalledProcessError, which wait_for would try again
        raise RuntimeError(f'X11 client list reader failed with {observed.returncode}: {observed.stdout}{observed.stderr}')
    return json.loads(observed.stdout)


def wait_closed(window, name, evidence, process):
    """Wait until the window manager no longer lists a window that was asked to close.

    find_window reads the properties of every listed window, and one destroyed in between is an X11 error to it. So the
    next window is looked for only after this one has left the list, and every X11 error stays a failure. After a lost
    page the launcher's native explanation lives in the same window, so its end looks the same.
    """
    asked = time.monotonic()
    wait_for(lambda: window not in client_ids(), f'end of the {name} window', timeout=60, process=process)
    (evidence / f'{name.lower()}-closed.json').write_text(json.dumps(
        {'id': window, 'seconds': round(time.monotonic() - asked, 1)}))


def alive(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().split(') ', 1)[1][0] != 'Z'
    except (FileNotFoundError, ProcessLookupError):  # the second when it ends between the opening and the reading
        return False


def process_evidence(pid, evidence, filename='processes.json'):
    records = []
    for child in sorted(descendants(pid)):
        proc = Path(f'/proc/{child}')
        try:
            maps = (proc / 'maps').read_text()
            env = dict(part.split('=', 1) for part in (proc / 'environ').read_bytes().decode().split('\0') if '=' in part)
            record = {'pid': child, 'exe': os.readlink(proc / 'exe'), 'cwd': os.readlink(proc / 'cwd'),
                      'mount_namespace': os.readlink(proc / 'ns/mnt'),
                      'argv': (proc / 'cmdline').read_bytes().decode().split('\0'),
                      'environment': {k: v for k, v in env.items() if k in (
                          'OUROBOROS_PRESENTATION', 'DISPLAY', 'WAYLAND_DISPLAY', *DESKTOP_KEYS,
                          'WEBKIT_DISABLE_SANDBOX_THIS_IS_DANGEROUS', 'WEBKIT_FORCE_SANDBOX')
                          or k.startswith('OUROBOROS_DESKTOP_')},
                      'maps': maps}
            records.append(record)
        except (FileNotFoundError, ProcessLookupError):
            pass
        except PermissionError as exc:
            records.append({'pid': child, 'unreadable': str(exc), 'exe': '', 'maps': '', 'environment': {}})
    (evidence / filename).write_text(json.dumps(records, indent=2))
    return records


def assert_server_environment(records, caller):
    servers = [r for r in records if any(arg.endswith('/server.py') for arg in r.get('argv', []))]
    assert servers, 'No actual server process observed'
    for server in servers:
        actual = server['environment']
        for key in DESKTOP_KEYS:
            assert (key in actual, actual.get(key)) == (key in caller, caller.get(key)), (key, actual)
        assert not any(key.startswith('OUROBOROS_DESKTOP_HOST_') or key == 'OUROBOROS_DESKTOP_ENV_SAVED'
                       for key in actual), actual


def sandbox_observation(records, launcher_namespace):
    """Record WebKit's own web-process isolation; neither outcome is required.

    WebKitGTK 4.1 sandboxes only after webkit_web_context_set_sandbox_enabled,
    which pywebview 5.4 never calls (packaging/appimage/README.md).
    """
    return {'launcher_mount_namespace': launcher_namespace,
            'web_processes': [{'pid': r['pid'], 'mount_namespace': r['mount_namespace'],
                               'separate_mount_namespace': r['mount_namespace'] != launcher_namespace}
                              for r in records if r['exe'].endswith('/WebKitWebProcess')],
            'sandbox_helpers': sorted({os.path.basename(r['exe']) for r in records} & {'bwrap', 'xdg-dbus-proxy'}),
            'webkit_sandbox_variables': sorted({k for r in records for k in r['environment'] if k.startswith('WEBKIT_')})}


def library_file(soname):
    """Its name in a process's maps: the SONAME, or the file that link leads to.

    libstdc++.so.6 is libstdc++.so.6.0.33 there, and Fedora's libgcc_s.so.1 is libgcc_s-15-20250521.so.1.
    """
    stem, _, version = soname.partition('.so.')
    return re.compile(rf'/{re.escape(stem)}(-[\d.-]+)?\.so\.{re.escape(version)}(\.[\d.]+)?$')


def foreign_libraries(records, launcher_pid, evidence):
    """The contested libraries a window process lacks, then every one from the other side than OWNERS says.

    Run 51216558304 found all of CONTESTED in every window process of 7.13.2 that had loaded, on each host. An
    absent one is therefore a finding of its own: missing-libraries.json keeps what the process mapped instead.
    """
    mapped, missing, foreign = [], [], []
    for r in records:
        if r['pid'] == launcher_pid or r['exe'].endswith(('/WebKitWebProcess', '/WebKitNetworkProcess')):
            files = sorted({line.split(None, 5)[5] for line in r['maps'].splitlines() if '/' in line})
            libraries = {name: [path for path in files if library_file(name).search(path)]
                         for name in (*OWNERS, *OBSERVED)}
            mapped.append({'pid': r['pid'], 'exe': r['exe'], 'libraries': libraries})
            absent = {name: owner for name, owner in CONTESTED.items() if not libraries[name]}
            if absent:
                families = {'/' + re.match('[a-z]+', name)[0] for name in absent}
                missing.append({'pid': r['pid'], 'exe': r['exe'], 'absent': absent, 'unreadable': r.get('unreadable'),
                                'mapped_files': len(files),  # only a few: caught while it was still loading
                                'similar': [path for path in files if any(family in path for family in families)]})
                foreign.append(f"{r['pid']} {os.path.basename(r['exe']) or r['unreadable']} maps no {', '.join(absent)}")
    (evidence / 'window-libraries.json').write_text(json.dumps({'expected': OWNERS, 'mapped': mapped}, indent=2))
    if missing:
        (evidence / 'missing-libraries.json').write_text(json.dumps(missing, indent=2))
    foreign += [f"{entry['pid']} {path} (expected: {OWNERS[name]})" for entry in mapped
                for name, paths in entry['libraries'].items() for path in paths
                if name in OWNERS and OWNERS[name] != ('package' if '/_internal/' in path else 'host')]
    if not any(entry['libraries'].get(HOST_DRIVER) for entry in mapped):
        foreign.append(f"{HOST_DRIVER} is in no window process, so this host's graphics driver was never exercised")
    return foreign


def package_rule(appimage, extracted, evidence):
    """The packager's rule and the unpacked files must follow CONTESTED themselves, whatever a host happens to load."""
    bundle = extracted / 'usr/lib/ouroboros/_internal'
    rule = re.compile(json.loads((appimage.parent / 'gtk-manifest.json').read_text())['host_library_pattern'])
    found = {name: {'expected': owner, 'rule': 'host' if rule.fullmatch(name) else 'package',
                    'shipped': [str(path.relative_to(bundle)) for folder in ('.', 'linux-gtk/lib/x86_64-linux-gnu')
                                if os.path.lexists(path := bundle / folder / name)]}  # where the loader looks first
             for name, owner in CONTESTED.items()}
    evidence.mkdir()
    (evidence / 'package-libraries.json').write_text(json.dumps(found, indent=2))
    wrong = [f"{name} belongs to the {row['expected']}, the rule says {row['rule']}, shipped: {row['shipped'] or 'no'}"
             for name, row in found.items() if not row['expected'] == row['rule'] == ('package' if row['shipped'] else 'host')]
    assert not wrong, '; '.join(wrong)


def colours(picture):
    return int(run(shutil.which('magick') or 'convert', str(picture), '-format', '%k', 'info:', timeout=30))


def difference(first, second):
    return float(run(shutil.which('magick') or 'convert', str(first), str(second), '-compose', 'difference',
                     '-composite', '-format', '%[fx:mean]', 'info:', timeout=30))


def painted(window, picture, what, process, unlike=None):
    """Keep the picture once the window shows drawn content that lasts; an empty window or ``unlike`` never passes."""
    def drawn():
        run('import', '-window', str(window), str(picture), timeout=30)
        return colours(picture) >= PAINTED_COLOURS and (unlike is None or difference(unlike, picture) > OTHER_PICTURE)
    wait_for(drawn, f'{what} is drawn', timeout=90, process=process)
    time.sleep(3)
    assert drawn(), f'{what} was drawn and then disappeared'


def web_processes(launcher_pid):
    """The live page renderers of this launcher's own windows."""
    found = []
    for pid in descendants(launcher_pid):
        try:
            if os.readlink(f'/proc/{pid}/exe').endswith('/WebKitWebProcess'):
                found.append(pid)
        except OSError:
            pass
    return found


def lose_page(window, launcher_pid, evidence, name, process):
    """End a page's renderer as a crash would; the launcher must then draw its native explanation (#5398)."""
    renderers = web_processes(launcher_pid)
    (evidence / f'{name}-lost.json').write_text(json.dumps({'killed_web_processes': renderers}))
    assert renderers, 'no page renderer to lose'
    for pid in renderers:
        os.kill(pid, signal.SIGKILL)
    wait_for(lambda: not any(alive(pid) for pid in renderers), 'end of the page renderer', timeout=15, process=process)
    painted(window, evidence / f'{name}-lost.png', 'The native explanation', process, unlike=evidence / f'{name}.png')


def type_draft(window, received, evidence, process):
    """Point, click and type as a person does. Enter is never pressed."""
    seen = len(received)
    run('xdotool', 'windowactivate', '--sync', window, 'mousemove', '--window', window, '20', '20',
        'mousemove', '--window', window, '40', '40', timeout=30)
    x, y = wait_for(lambda: next((r['field'] for r in received[seen:] if 'field' in r), None),
                    'pointer move in the page', timeout=30, process=process)
    run('xdotool', 'mousemove', '--window', window, str(x), str(y), 'click', '1', timeout=30)
    time.sleep(1)  # the click reaches the page's own process before the keys do
    run('xdotool', 'key', 'ctrl+a', 'type', '--delay', '60', DRAFT, timeout=30)
    try:
        wait_for(lambda: any(r.get('typed') == DRAFT for r in received), 'typed draft in the message field',
                 timeout=30, process=process)
    finally:
        run('import', '-window', window, str(evidence / 'typed-draft.png'), timeout=30)


def adopt_orphans(adopt):
    """While on, this script is the parent of what a launcher leaves behind, as a desktop session is: it can read exit codes."""
    subreaper = 36  # PR_SET_CHILD_SUBREAPER
    return ctypes.CDLL(None).prctl(subreaper, *map(ctypes.c_ulong, (adopt, 0, 0, 0))) == 0


def exit_code(pid):
    """The exit code of an ended process this script has adopted; None when another parent collected it."""
    with contextlib.suppress(ChildProcessError):
        ended, status = os.waitpid(pid, os.WNOHANG)
        if ended:
            return os.waitstatus_to_exitcode(status)
    return None


def mark(stages, name, evidence):
    """A new stage begins here: the messages of a launch carry no time, only their place in stderr."""
    stages.append((name, (evidence / 'stderr.log').stat().st_size))


def messages(stages, evidence):
    """The lines about graphics and about broken memory, each with the stage in which it was printed."""
    found, place = {'graphics': [], 'memory': []}, 0
    for raw in (evidence / 'stderr.log').read_bytes().splitlines(keepends=True):
        stage, line = [name for name, start in stages if start <= place][-1], raw.decode(errors='replace').strip()
        place += len(raw)
        for kind, pattern in (('graphics', GRAPHICS), ('memory', BROKEN)):
            if pattern.search(line):
                found[kind].append({'stage': stage, 'line': line})
    (evidence / 'messages.json').write_text(json.dumps(found, indent=2))
    return found


def close(process, launcher_pid, state, request, stages, evidence, beside=frozenset()):
    """Ask once for an ordinary end; record when each process of the launch ended and with what exit code.

    Two ends are measured apart. From the launcher's own, its helpers have HELPERS_END seconds, and so has whatever
    starts, detaches or loses its parent only now. The AppImage's runtime, which started the launcher, goes on to
    delete the package it unpacked. It answers with the launcher's exit code, or with 127 for one ended by a signal
    and for a package it could not delete. A launch of unpacked files has no such runtime: there both are one process.
    """
    rows, launcher_seconds, runtime_seconds, wrapped = {}, None, None, launcher_pid != process.pid

    def meet(now):
        for pid in sorted(launched(state, beside) - rows.keys()):
            rows[pid] = {**describe(pid), 'first_seen': now, 'exit_code': None, 'seconds': None}

    mark(stages, 'close requested', evidence)
    readable = adopt_orphans(True)  # not before: until here the product lives exactly as without this script
    try:
        meet(0.0)
        asked = time.monotonic()
        request()
        while True:
            now = round(time.monotonic() - asked, 1)
            meet(now)
            if launcher_seconds is None and not alive(launcher_pid):
                launcher_seconds = now
                mark(stages, 'launcher ended', evidence)
            if runtime_seconds is None and process.poll() is not None:
                runtime_seconds = now
                if wrapped:
                    mark(stages, 'AppImage runtime ended', evidence)
            for pid, row in rows.items():
                gone = runtime_seconds is not None if pid == process.pid else not alive(pid)
                if gone and row['seconds'] is None:
                    row['seconds'] = now
                if gone and row['exit_code'] is None:
                    row['exit_code'] = process.returncode if pid == process.pid else exit_code(pid)
            if None not in (launcher_seconds, runtime_seconds, *(row['seconds'] for row in rows.values())):
                break
            if now > (LAUNCHER_END if launcher_seconds is None else
                      launcher_seconds + (RUNTIME_END if runtime_seconds is None else WATCHED)):
                break
            time.sleep(0.1)
    finally:
        adopt_orphans(False)
    late = [row for pid, row in rows.items() if pid not in (launcher_pid, process.pid) and launcher_seconds is not None
            and (row['seconds'] is None or row['seconds'] > launcher_seconds + HELPERS_END)]
    ending = {'launcher_seconds': launcher_seconds, 'runtime_seconds': runtime_seconds if wrapped else None,
              'exit_code': process.returncode, 'exit_code_of': 'AppImage runtime' if wrapped else 'launcher',
              'unpacked_left': sorted(path.name for path in (state / 'tmp').glob('appimage_extracted_*')), 'late': late,
              'crashed': [row for row in rows.values() if row['exit_code'] in CRASHES],
              'helper_exit_codes_readable': readable, 'processes': list(rows.values())}
    (evidence / 'closing.json').write_text(json.dumps(ending, indent=2))
    return ending


def unclean(ending, printed, expected=(0,)):
    """Everything that is wrong with the end of a launch, in words."""
    found = []
    if ending['launcher_seconds'] is None:
        found.append(f'the launcher did not end within {LAUNCHER_END} s')
    elif ending['exit_code'] is None:
        found.append(f'the AppImage runtime was still running {RUNTIME_END} s after the launcher')
    else:
        if ending['exit_code'] not in expected:
            found.append(f"the {ending['exit_code_of']} ended with {ending['exit_code']}, expected {' or '.join(map(str, expected))}")
        found += [f'the AppImage runtime ended and left {name}' for name in ending['unpacked_left']]
    found += [f"{row['name']} {row['pid']} " + ('was still running' if row['seconds'] is None else
                                                f"ended {row['seconds'] - ending['launcher_seconds']:.0f} s after the launcher")
              for row in ending['late']]
    found += [f"{row['name']} {row['pid']} crashed with {row['exit_code']}" for row in ending['crashed']]
    return found + [f"\"{said['line'][:120]}\" (stage: {said['stage']})" for said in printed['memory']]


def facts(evidence):
    """What a summary line adds to its verdict: the end of the launch, its graphics messages and whose libX11 it used."""
    said = []
    with contextlib.suppress(OSError):
        ending = json.loads((evidence / 'closing.json').read_text())
        ends = {'AppImage runtime': ending['runtime_seconds'], 'launcher': ending['launcher_seconds']}
        said += [f'{name} ' + ('still running' if ends[name] is None else f'ended after {ends[name]} s')
                 for name in dict.fromkeys(('launcher', ending['exit_code_of']))]
        said.append(f"exit code {ending['exit_code']}")
    with contextlib.suppress(OSError):
        said.append('ended by force: ' + ', '.join(f"{row['name']} {row['pid']}{' (survived)' if row['survived'] else ''}"
                                                   for row in json.loads((evidence / 'ended-by-force.json').read_text())))
    with contextlib.suppress(OSError):
        printed = json.loads((evidence / 'messages.json').read_text())
        counted = Counter(GRAPHICS.search(row['line'])[0] for row in printed['graphics'])
        said += [f'{count} x "{line}"' for line, count in counted.items()]
        said += [f"\"{row['line'][:120]}\" (stage: {row['stage']})" for row in printed['memory']]
    with contextlib.suppress(OSError):
        paths = [path for entry in json.loads((evidence / 'window-libraries.json').read_text())['mapped']
                 for name in OBSERVED for path in entry['libraries'][name]]
        said += sorted({f"{os.path.basename(path)} of the {'package' if '/_internal/' in path else 'host'}" for path in paths})
    return f" [{'; '.join(said)}]" if said else ''


def asked_of_browser(opened):
    """The addresses given to the browser so far. With or without the last slash it is the same page."""
    return [line.rstrip('/') for line in opened.read_text().splitlines()]


def browser_proof(records, launcher_pid, address, opened, display, evidence):
    """Browser mode as a person meets it: the page opened once, alive behind its address, and no window beside it."""
    launcher = next(r for r in records if r['pid'] == launcher_pid)
    with urllib.request.urlopen(address, timeout=30) as response:
        proof = {'address': address, 'page_status': response.status,
                 'page_is_ouroboros': '<title>Ouroboros</title>' in response.read().decode(),
                 'argv': launcher['argv'], 'display': {k: launcher['environment'].get(k) for k in ('DISPLAY', 'WAYLAND_DISPLAY')},
                 'each_second': []}
    for _ in range(15):  # a second opening or a late window would show here
        with urllib.request.urlopen(f'{address}/api/health', timeout=30) as response:
            health = json.load(response)['status']
        proof['each_second'].append({'opened': asked_of_browser(opened), 'health': health, 'windows': x11_clients()})
        time.sleep(1)
    (evidence / 'browser-mode.json').write_text(json.dumps(proof, indent=2))
    assert proof['page_status'] == 200 and proof['page_is_ouroboros'], 'the opened address does not serve the Ouroboros page'
    assert '--no-ui' not in launcher['argv'] and any(proof['display'].values()) is display, proof
    for moment in proof['each_second']:
        assert moment == {'opened': [address], 'health': 'ok', 'windows': []}, moment


def one_case(appimage, state, evidence, *, source=False, display=True, native=True, command=None,
             lose_renderer=False, without_gles=False):
    evidence.mkdir(parents=True)
    # Preserve safe_test process ownership markers; replace the fixture's data roots.
    env = dict(os.environ)
    # PIP_REQUIRE_VIRTUALENV is safe_test's host guard. The product's own pip
    # installs --user into the disposable data dir and must not be refused.
    for key in ('APPDIR', 'APPIMAGE', *DESKTOP_KEYS,
                'PIP_REQUIRE_VIRTUALENV'):
        env.pop(key, None)
    for name in ('home', 'data', 'app', 'tmp', 'cache', 'config', 'xdg-data'):
        (state / name).mkdir(parents=True, exist_ok=True)
    # The browser only records what it was asked to open.
    browser, opened = evidence / 'record-url', evidence / 'opened-urls.txt'
    opened.touch()
    browser.write_text(f'#!/bin/sh\nprintf \'%s\\n\' "$1" >> \'{opened}\'\n')
    browser.chmod(0o755)
    env.update(HOME=str(state / 'home'), XDG_CACHE_HOME=str(state / 'cache'),
               XDG_CONFIG_HOME=str(state / 'config'), XDG_DATA_HOME=str(state / 'xdg-data'),
               TMPDIR=str(state / 'tmp'), OUROBOROS_DATA_DIR=str(state / 'data'),
               OUROBOROS_APP_ROOT=str(state / 'app'), OUROBOROS_REPO_DIR=str(state / 'app/repo'),
               OUROBOROS_PID_FILE=str(state / 'app/ouroboros.pid'),
               OUROBOROS_PORT_FILE=str(state / 'data/state/server_port'),
               OUROBOROS_SETTINGS_PATH=str(state / 'data/settings.json'),
               OUROBOROS_SERVER_PORT='0', BROWSER=str(browser), APPIMAGE_EXTRACT_AND_RUN='1')
    if not display:
        env.pop('DISPLAY', None)
        env.pop('WAYLAND_DISPLAY', None)
    port_file = state / 'data/state/server_port'
    pid_file = state / 'app/ouroboros.pid'
    port_file.unlink(missing_ok=True)
    pid_file.unlink(missing_ok=True)  # only a failed case that main() has already ended can leave one
    nonce = uuid.uuid4().hex
    receiver, received, unexpected = fixture_receiver(evidence, nonce)
    base_url = f'http://127.0.0.1:{receiver.server_port}/v1'
    repo = state / 'app/repo'
    page = repo / 'web/index.html'
    settings_path = state / 'data/settings.json'
    configured = settings_path.exists()
    original = None
    process = None
    addresses = []  # what the launcher may give to the browser: one address per launch
    stages = [('start', 0)]
    launcher_log = state / 'data/logs/launcher.log'
    logged = launcher_log.stat().st_size if launcher_log.exists() else 0

    def launch_log():
        """This launch's part of the file, to which every launch of one state appends."""
        text = launcher_log.read_bytes()
        return text[logged if logged <= len(text) else 0:].decode(errors='replace')  # shorter: it was rotated

    try:
        if configured:
            refresh_fixture_endpoint(settings_path, base_url, evidence)
            if native:
                # Configured launches skip Setup; Main can load before health is read.
                original = install_witness(page, receiver.server_port, nonce, evidence)
                commit_fixture(repo, 'web/index.html', 'Native qualification witness')
        with (evidence / 'stdout.log').open('w') as log, (evidence / 'stderr.log').open('w') as errors:
            process = subprocess.Popen(command or [str(appimage)], env=env, stdout=log, stderr=errors)
            launcher_pid = wait_for(lambda: int(pid_file.read_text()), 'launcher pid', process=process)
            port = wait_for(lambda: int(port_file.read_text()), 'server port', process=process)
            def health():
                with urllib.request.urlopen(f'http://127.0.0.1:{port}/api/health', timeout=2) as response:
                    return json.load(response)
            (evidence / 'health.json').write_text(json.dumps(wait_for(health, 'server health', process=process), indent=2))
            if source:
                assert 'python-standalone' in os.readlink(f'/proc/{launcher_pid}/exe')
                assert 'Loading managed source launcher through' in launch_log()
            if native:
                wm_class = 'Launcher.py' if source else 'Ouroboros.bin'
                if not configured:
                    setup = wait_for(lambda: find_window('Ouroboros — Setup', evidence, launcher_pid, wm_class),
                                     'Setup', process=process)
                    (evidence / 'setup-identity.json').write_text(json.dumps(setup, indent=2))
                    (evidence / 'setup-title.txt').write_text(setup['title'], encoding='utf-8')
                    painted(setup['id'], evidence / 'setup-window.png', 'Setup', process)
                    mark(stages, 'Setup drawn', evidence)
                    assert web_processes(launcher_pid) and not opened.read_text(), 'Setup lost its page renderer'
                    if lose_renderer:
                        lose_page(setup['id'], launcher_pid, evidence, 'setup-window', process)
                        addresses.append(f'http://127.0.0.1:{port}/onboarding')
                        wait_for(lambda: asked_of_browser(opened) == addresses, 'Setup address for the browser',
                                 timeout=30, process=process)
                    original = install_witness(page, receiver.server_port, nonce, evidence)
                    commit_fixture(repo, 'web/index.html', 'Native qualification witness')
                    complete_setup(port, base_url, evidence)
                    # Ask Openbox for an ordinary WM close; XDestroyWindow bypasses GTK cleanup.
                    mark(stages, 'Setup asked to close', evidence)
                    run('wmctrl', '-ic', hex(setup['id']))
                    wait_closed(setup['id'], 'Setup', evidence, process)
                    mark(stages, 'Setup closed', evidence)
                version = (repo / 'VERSION').read_text().strip()
                identity = wait_for(lambda: find_window(f'Ouroboros v{version}', evidence, launcher_pid, wm_class),
                                    'Main window', process=process)
                (evidence / 'main-identity.json').write_text(json.dumps(identity, indent=2))
                mark(stages, 'main window open', evidence)
                window = str(identity['id'])
                with urllib.request.urlopen(f'http://127.0.0.1:{port}/', timeout=10) as response:
                    assert nonce in response.read().decode(), 'The witness is gone from the served page: no bridge verdict'
                proof = wait_for(lambda: next((r for r in received if 'info' in r), None),
                                 'real MainApi shell_info roundtrip', process=process)
                (evidence / 'bridge.json').write_text(json.dumps(proof, indent=2))
                # The frozen launcher reports its bundle's source, a source launcher the commit it started from.
                revision = (run('git', '-C', str(repo), 'rev-parse', 'HEAD') if source else
                            json.loads((appimage.parent / 'repo_bundle_manifest.json').read_text())['source_sha'])
                assert_bridge(proof, source, revision, port)
                geometry = run('xwininfo', '-id', window)
                assert 'IsViewable' in geometry
                (evidence / 'window.txt').write_text(geometry + '\n' + run('xprop', '-id', window))
                painted(window, evidence / 'window.png', 'Main', process)
                records = process_evidence(process.pid, evidence)
                findings = foreign_libraries(records, launcher_pid, evidence)
                assert_server_environment(records, env)
                (evidence / 'webkit-sandbox.json').write_text(json.dumps(
                    sandbox_observation(records, os.readlink(f'/proc/{launcher_pid}/ns/mnt')), indent=2))
                for library in ('libgtk-3', 'libwebkit2gtk-4.1', 'libjavascriptcoregtk-4.1', 'libgirepository-1.0', 'libglib-2.0', 'libsoup-3.0'):
                    mapped = [line for r in records for line in r['maps'].splitlines() if library in line]
                    assert mapped and all('/_internal/linux-gtk/' in line for line in mapped), (library, mapped)
                for helper in ('WebKitWebProcess', 'WebKitNetworkProcess'):
                    matches = [r for r in records if r['exe'].endswith('/' + helper)]
                    assert matches and all('/_internal/linux-gtk/' in r['exe'] for r in matches), helper
                assert any(r['environment'].get('OUROBOROS_PRESENTATION') == 'desktop_window' for r in records)
                if lose_renderer:
                    lose_page(window, launcher_pid, evidence, 'window', process)
                    addresses = addresses or [f'http://127.0.0.1:{port}']
                    wait_for(lambda: asked_of_browser(opened) == addresses, 'the one address for the browser',
                             timeout=30, process=process)
                    health()  # the server outlives the lost page
                else:
                    type_draft(window, received, evidence, process)
                def request():
                    run('wmctrl', '-ic', hex(identity['id']))
            else:
                findings, addresses = [], [f'http://127.0.0.1:{port}']
                wait_for(lambda: asked_of_browser(opened), 'the address for the browser', timeout=60, process=process)
                records = process_evidence(process.pid, evidence)
                assert_server_environment(records, env)
                assert any(r['environment'].get('OUROBOROS_PRESENTATION') == 'browser_fallback' for r in records)
                warning = launch_log()
                if display:
                    assert 'no DISPLAY or WAYLAND_DISPLAY' not in warning
                # Judged at the end with the rest: other words in the log must not cost the evidence of the browser itself.
                reasons = re.findall(r'No usable pywebview GUI backend \((.*?)\); continuing in browser mode', warning, re.S)
                if {bool(re.search('GLES|OpenGL ES', reason, re.I)) for reason in reasons} != {without_gles}:
                    findings.append('the log must say why there is no window and '
                                    f"{'name' if without_gles else 'not blame'} the missing GLES library: {reasons}")
                assert not any('WebKitWebProcess' in r['exe'] for r in records)
                browser_proof(records, launcher_pid, addresses[0], opened, display, evidence)
                if without_gles and not configured:
                    complete_setup(port, base_url, evidence)  # as the opened page does; the next launch has no Setup
                    time.sleep(10)  # the chat starts now
                    (evidence / 'health-after-setup.json').write_text(json.dumps(
                        wait_for(health, 'server health after Setup', timeout=60, process=process), indent=2))
                def request():
                    os.kill(launcher_pid, signal.SIGTERM)
            ending = close(process, launcher_pid, state, request, stages, evidence)
            problems = unclean(ending, messages(stages, evidence)) + findings
            if asked_of_browser(opened) != addresses:
                problems.append(f'the browser was given {asked_of_browser(opened)}, expected {addresses}')
            assert not problems, '; '.join(problems)
            wait_for(lambda: not pid_file.exists(), 'PID lock cleanup', timeout=10)
            assert not unexpected, f'Unexpected generation requests refused: {unexpected}'
            assert not any(r['holds_draft'] for r in receiver.first_meeting), 'The typed draft left the message field'
            (evidence / 'result.json').write_text(json.dumps({'status': 'mechanical_checks_passed', 'tracked_pids': [row['pid'] for row in ending['processes']]}))
    finally:
        if process is not None and process.poll() is None:
            process_evidence(process.pid, evidence, 'failure-processes.json')
            if display:
                subprocess.run(['import', '-window', 'root', str(evidence / 'failure-desktop.png')], timeout=10)
                for name, args in (
                    ('x11-tree', ['xwininfo', '-root', '-tree']),
                    ('x11-clients', ['xprop', '-root', '_NET_CLIENT_LIST']),
                    ('x11-properties', [sys.executable, '-I', '-S', str(Path(__file__).with_name('x11_window_identity.py'))]),
                ):
                    diagnostic = subprocess.run(args, text=True, capture_output=True, timeout=10)
                    (evidence / (name + '.json')).write_text(json.dumps({
                        'argv': args, 'returncode': diagnostic.returncode,
                        'stdout': diagnostic.stdout, 'stderr': diagnostic.stderr,
                    }, indent=2))
            # Existing safe_test owns final tree cleanup if ordinary teardown fails.
            if pid_file.exists():
                try:
                    os.kill(int(pid_file.read_text()), signal.SIGTERM)
                except (OSError, ValueError):
                    pass
            try:
                process.wait(timeout=45)
            except subprocess.TimeoutExpired:
                pass
        if (evidence / 'stderr.log').exists():
            messages(stages, evidence)
        receiver.shutdown()
        receiver.server_close()
        (evidence / 'generation-summary.json').write_text(json.dumps({
            'unexpected_count': len(unexpected), 'first_meeting': receiver.first_meeting, 'all_refused': True}))
        logs = state / 'data/logs'
        if logs.exists():
            shutil.copytree(logs, evidence / 'logs', dirs_exist_ok=True)
        if not (evidence / 'result.json').exists():
            (evidence / 'result.json').write_text(json.dumps({
                'status': 'incomplete_or_failed',
                'returncode': None if process is None else process.poll()}) + '\n')
        if original is not None:
            page.write_text(original)
            # Best effort: a witness left behind reports to this closed receiver and disturbs nothing.
            with contextlib.suppress(RuntimeError):
                commit_fixture(repo, 'web/index.html', 'Remove the native qualification witness')


def own_processes(state):
    """The processes of one case: each inherited that case's private data root."""
    mark, found = f"OUROBOROS_DATA_DIR={state / 'data'}".encode(), []
    for environment in Path('/proc').glob('[0-9]*/environ'):
        try:
            if mark in environment.read_bytes().split(b'\0'):
                found.append(int(environment.parent.name))
        except OSError:
            pass
    return found


def launched(state, beside=frozenset()):
    """What lives of a launch: all below this script, except ``beside`` and its own, and all that has the case's data root."""
    mine = descendants(os.getpid(), *own_processes(state)) - descendants(*beside) - {os.getpid()}
    return {pid for pid in mine if alive(pid)}


def describe(pid):
    """What a process is, in a row of its own even when it does not say."""
    proc, row = Path(f'/proc/{pid}'), {'pid': pid, 'name': 'unnamed process', 'argv': []}
    for key, read in (('argv', lambda: (proc / 'cmdline').read_bytes().decode(errors='replace').split('\0')[:-1]),
                      ('name', lambda: (proc / 'comm').read_text(errors='replace').strip()),
                      ('name', lambda: os.path.basename(os.readlink(proc / 'exe')))):  # last: the best name it gives
        with contextlib.suppress(OSError):
            row[key] = read()
    return row


def end_by_force(state, evidence, beside=frozenset()):
    """Kill what a launch has left, but first write down what it is, and look whether it is gone; True if there was any."""
    found, deadline = {}, time.monotonic() + 15
    while left := launched(state, beside):
        found.update({pid: describe(pid) for pid in left - found.keys()})
        late = time.monotonic() > deadline
        (evidence / 'ended-by-force.json').write_text(json.dumps(
            [{**row, 'survived': late and pid in left} for pid, row in found.items()], indent=2))
        if late:
            break
        for pid in left:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        time.sleep(0.1)
    return bool(found)


def main():
    assert sys.platform == 'linux' and os.uname().machine == 'x86_64'
    assert os.getuid() != 0
    assert os.environ.get('OUROBOROS_TEST_TEMP_ROOT'), 'run through safe_test'
    appimage, evidence, host = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3]
    without_gles = host.endswith('-without-gles')
    cases = CASES_WITHOUT_GLES if without_gles else CASES
    evidence.mkdir(parents=True, exist_ok=True)
    (evidence / 'appimage.sha256').write_text(run('sha256sum', str(appimage)) + '\n')
    (evidence / 'desktop-packages.tsv').write_text(run('dpkg-query', '-W'))
    ldconfig = run('/sbin/ldconfig', '-p')
    (evidence / 'desktop-ldconfig.txt').write_text(ldconfig)
    assert not any(name in ldconfig for name in ('libwebkit', 'libjavascriptcoregtk', 'libgtk-3', 'libgirepository'))
    # The declared host ABI (bundle_linux_gtk.HOST_LIBRARIES plus the GLES
    # front-end the shipped libepoxy dlopens) must be the host's own: the
    # graphics front-ends and the libraries the package takes from its host.
    absent = [name for name in (*HOST_GRAPHICS, *(n for n, owner in CONTESTED.items() if owner == 'host'))
              if f'\t{name} (' not in ldconfig]
    assert absent == ([GLES] if without_gles else []), f'host ABI missing: {absent}'
    assert not any(key in os.environ for key in ('WEBKIT_DISABLE_SANDBOX_THIS_IS_DANGEROUS', 'WEBKIT_DISABLE_SANDBOX'))
    for package in ('libwebkit2gtk-4.1-0', 'libgtk-3-0', 'libgtk-3-0t64', 'gir1.2-webkit2-4.1', 'python3-gi'):
        assert subprocess.run(['dpkg-query', '-W', package], capture_output=True).returncode != 0, package
    # The negative control of every later picture: an empty desktop must not count as drawn.
    run('import', '-window', 'root', str(evidence / 'blank-control.png'), timeout=30)
    assert colours(evidence / 'blank-control.png') < PAINTED_COLOURS, 'An empty desktop passes for a drawn window'
    installed = [soname for soname in CONTESTED if f'\t{soname} (' in ldconfig]  # new Mesa brings no libwayland-server
    system = platform.freedesktop_os_release()['PRETTY_NAME']
    mesa = run('dpkg-query', '-W', '-f', '${Version}', 'libegl-mesa0')
    results = dict.fromkeys(cases, 'not run')

    def report():
        passed = all(result == 'passed' for result in results.values())
        (evidence / 'result.json').write_text(json.dumps({
            # Visual review is an independent required step; this script cannot approve its own screenshots.
            'status': 'mechanical_checks_passed_visual_review_pending' if passed else 'incomplete_or_failed',
            'scope': f'{system} x86_64, Mesa {mesa}; Xvfb/Openbox virtual X11; no Wayland or physical GPU claim',
            'library_owners': OWNERS, 'contested_on_host': installed, 'host_abi_missing': absent, 'cases': results}, indent=2))
        (evidence / 'summary.md').write_text('\n'.join((
            f'### {host}: {system}, Mesa {mesa}', '', *(f'- {n}: {results[n]}{facts(evidence / n)}' for n in cases), '',
            *(f"- expected from the {side}: {', '.join(n for n, owner in OWNERS.items() if owner == side)}"
              for side in ('host', 'package')),
            f"- contested libraries this host has itself: {', '.join(installed) or 'none'}", '', '')))
        return passed

    def attempt(name, state, prepare=lambda: None, launch=True, **options):
        results[name] = 'started, no result'
        report()
        try:
            prepare()
            if launch:
                one_case(appimage, state, evidence / name, **options)
            results[name] = 'passed'
        except Exception as error:
            (evidence / name).mkdir(exist_ok=True)
            (evidence / name / 'error.txt').write_text(traceback.format_exc())
            place = traceback.extract_tb(error.__traceback__)[-1]
            reason = ' '.join((str(error) or place.line or '').split())[:600]
            results[name] = f'failed: {type(error).__name__} in {place.name}: {reason}'
        # The next case must not meet this one's processes or unpacked package, and a passed one has left neither.
        if end_by_force(state, evidence / name) and results[name] == 'passed':
            results[name] = 'failed: the launch left processes that had to be ended by force'
        if results[name] != 'passed':
            shutil.rmtree(state / 'tmp', ignore_errors=True)
        report()

    def finished_setup(name):
        answer = evidence / name / 'setup-readiness.json'
        return answer.exists() and json.loads(answer.read_text())['status'] == 204

    state = Path(os.environ['OUROBOROS_TEST_TEMP_ROOT']) / 'native-state'
    repo = state / 'app/repo'

    def change_launcher():
        with (repo / 'launcher.py').open('a') as stream:
            stream.write('\n# issue688: disposable source-handoff qualification fixture\n')
        head = commit_fixture(repo, 'launcher.py', 'Disposable handoff fixture')
        (evidence / 'handoff-source.txt').write_text(head + '\n')
        (evidence / 'handoff-fixture.patch').write_text(run('git', '-C', str(repo), 'show', '--format=fuller', 'HEAD') + '\n')

    def conclude():
        if not report():
            raise SystemExit('Qualification failed: read summary.md and the error.txt of each failed case')

    if without_gles:
        # The same display as on every other host: only the missing library may lead to the browser.
        attempt('no-gles', state, native=False, without_gles=True)
        if finished_setup('no-gles'):
            attempt('no-gles-source', state, prepare=change_launcher, source=True, native=False, without_gles=True)
        return conclude()
    attempt('frozen', state)
    if finished_setup('frozen'):
        attempt('source-handoff', state, prepare=change_launcher, source=True)
        attempt('no-display', state, source=True, display=False, native=False)
    # A page lost in Setup and again in Main, then in the Main of a configured launch, which opens its own address.
    attempt('renderer-loss', state / 'renderer-loss', lose_renderer=True)
    if finished_setup('renderer-loss'):
        attempt('renderer-loss-configured', state / 'renderer-loss', lose_renderer=True)
    # Damage a separate extraction, never the measured AppImage or the cases above.
    damaged = state / 'damaged'
    damaged.mkdir()
    run(str(appimage), '--appimage-extract', cwd=damaged)
    extracted = damaged / 'squashfs-root'
    attempt('package-rule', damaged, prepare=lambda: package_rule(appimage, extracted, evidence / 'package-rule'),
            launch=False)
    # deb/rpm/tarball execute this exact public payload entry, bypassing AppRun.
    attempt('direct-entry', state / 'direct-entry', command=[str(extracted / 'usr/lib/ouroboros/Ouroboros')])
    for typelib in extracted.rglob('WebKit2-4*.typelib'):
        typelib.unlink()
    attempt('missing-backend', state / 'missing-backend', native=False, command=[str(extracted / 'AppRun')])
    conclude()


if __name__ == '__main__':
    main()
