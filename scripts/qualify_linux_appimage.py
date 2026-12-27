#!/usr/bin/env python3
"""Native GTK qualification of one real AppImage in the clean X11 CI container.

Run through safe_test, inside a network-disabled, non-root disposable container.
Only an inert loopback provider is configured through the real onboarding API;
every generation request is recorded, refused and fails qualification. The real
MainApi bridge is exercised by a recorded HTML suffix in the disposable repo.
The AppImage bytes are never edited. A local comment-only fixture commit then
exercises the production cold source-launcher handoff. No update feed is used.
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import runpy
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
import urllib.error
import uuid


DESKTOP_KEYS = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'ouroboros/desktop_media.py'))['LINUX_DESKTOP_KEYS']
HOST_LIBRARIES = runpy.run_path(str(Path(__file__).with_name('bundle_linux_gtk.py')))['HOST_LIBRARIES']

# Host graphics ABI (bundle_linux_gtk.HOST_LIBRARIES), with the runtimes its drivers share with the shipped GTK.
HOST_GRAPHICS = ('libGL.so.1', 'libEGL.so.1', 'libGLESv2.so.2', 'libGLdispatch.so.0', 'libgbm.so.1', 'libdrm.so.2',
                 'libstdc++.so.6', 'libgcc_s.so.1', 'libwayland-client.so.0')
# WebKit links the server library, which a clean X11 desktop can lack.
SHIPPED_WAYLAND = ('libwayland-server.so.0', 'libwayland-cursor.so.0', 'libwayland-egl.so.1')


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
            if self.path == '/receipt':
                self.answer(200, self.server.receipt)
                return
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
            attempt = {'method': 'POST', 'path': self.path, 'body': raw, 'refused': True}
            unexpected.append(attempt)
            with (evidence / 'unexpected-generation.jsonl').open('a') as stream:
                stream.write(json.dumps(attempt) + '\n')
            self.answer(503, {'error': 'native qualification never generates'})

        def log_message(self, *args):
            pass

    receiver = ThreadingHTTPServer(('127.0.0.1', 0), Receiver)
    receiver.receipt = {}  # the completion's own answer, once there is one: the witness hands it to the live page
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
    return result


def install_witness(page, receiver_port, nonce, evidence):
    """Setup standing over the main page, then the main page without it, each told once by the page that shows it.

    Only the setup page's own message ends setup: the frame posts the receipt to its live parent as the wizard does,
    and the parent takes its overlay down and reloads. The suffix is in the file, so the reloaded page has it too."""
    original = page.read_text()
    # Keep the original UI. In particular, never dismiss its blocking overlay.
    suffix = """<script>
    (() => {
        function visible(node, text = node?.innerText) {
            if (!node || !text?.trim()) return false;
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
        const painted = () => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        const tell = (facts) => fetch('http://127.0.0.1:PORT/bridge', {method:'POST',
            body:JSON.stringify({nonce:'NONCE', title:document.title, href:location.href, ...facts})});
        let busy = false, told = false, handed = false;
        async function setup(frame) {
            const page = frame.contentDocument;
            // The wizard's own control: the page's static heading stands also when its module never ran.
            if (handed || page?.readyState !== 'complete' || !visible(frame, 'frame') || !visible(page.querySelector('#next-btn'))) return;
            if (!told) {
                await painted();
                await tell({setup_visible:true, setup_href:frame.contentWindow.location.href,
                    parent_bridge:typeof frame.contentWindow.parent.pywebview.api.open_external_url,
                    text:page.body.innerText.slice(0,2000)});
                told = true;
                return;
            }
            const receipt = await (await fetch('http://127.0.0.1:PORT/receipt')).json();
            if (!receipt.ok) return;
            handed = true;
            new frame.contentWindow.Function('receipt', `parent.postMessage({type:'ouroboros:onboarding-complete',
                restart_required:receipt.restart_required}, location.origin)`)(receipt);
        }
        const witness = setInterval(async () => {
            const frame = document.querySelector('#onboarding-overlay iframe');
            if (busy || !window.pywebview?.api?.shell_info || !(frame || ready())) return;
            busy = true;
            try {
                if (frame) return await setup(frame);
                await document.fonts.ready;
                await painted();
                const info = await window.pywebview.api.shell_info();
                if (!ready()) return;
                await tell({info, overlay_absent:true, main_visible:true, text:document.body.innerText.slice(0,2000)});
                clearInterval(witness);
            } finally { busy = false; }
        }, 200);
    })();
    </script>""".replace('PORT', str(receiver_port)).replace('NONCE', nonce)
    page.write_text(original + suffix)
    (evidence / 'bridge-instrumentation.html').write_text(suffix)
    return original


def assert_setup(proof, port):
    """Setup stands in the main window's own page, and its frame reaches that window's bridge for sign-in links."""
    assert proof.get('setup_visible') is True and proof.get('parent_bridge') == 'function', proof
    assert proof.get('href') == f'http://127.0.0.1:{port}/', proof
    assert proof.get('setup_href') == f'http://127.0.0.1:{port}/onboarding', proof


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
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f'{description}: AppImage exited first with {process.returncode}')
        try:
            value = read()
            if value:
                return value
        except (OSError, ValueError, subprocess.CalledProcessError):
            pass
        time.sleep(0.25)
    raise RuntimeError(f'Timed out: {description}')


def descendants(pid):
    parents = {}
    for status in Path('/proc').glob('[0-9]*/status'):
        try:
            fields = dict(line.split(':', 1) for line in status.read_text().splitlines() if ':' in line)
            parents[int(status.parent.name)] = int(fields['PPid'])
        except (OSError, ValueError, KeyError):
            pass
    found = {pid}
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


def alive(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().split(') ', 1)[1][0] != 'Z'
    except FileNotFoundError:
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
                          'OUROBOROS_PRESENTATION', *DESKTOP_KEYS,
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


def assert_shipped_libraries(internal):
    """Both directories of the GUI loader path: a copy in either one hides the host's own."""
    for directory in (internal, internal / 'linux-gtk/lib/x86_64-linux-gnu'):
        names = {path.name for path in directory.iterdir()}
        forbidden = sorted(name for name in names if HOST_LIBRARIES.fullmatch(name))
        assert not forbidden, (str(directory), forbidden)
        assert names >= set(SHIPPED_WAYLAND), (str(directory), sorted(set(SHIPPED_WAYLAND) - names))


def assert_mapped_libraries(records):
    """What the live processes loaded: the toolkit from the package, the drivers' runtimes from the host."""
    maps = [line for record in records for line in record['maps'].splitlines()]
    for library in ('libgtk-3', 'libwebkit2gtk-4.1', 'libjavascriptcoregtk-4.1', 'libgirepository-1.0', 'libglib-2.0',
                    'libsoup-3.0', 'libwayland-server'):
        mapped = [line for line in maps if library in line]
        assert mapped and all('/_internal/linux-gtk/' in line for line in mapped), (library, mapped)
    for library in ('libGLESv2.so.2', 'libstdc++.so.6', 'libgcc_s.so.1', 'libwayland-client.so.0'):
        mapped = [line for line in maps if library in line]
        assert mapped and not any('/_internal/' in line for line in mapped), (library, mapped)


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


def one_case(appimage, state, evidence, *, source=False, display=True, native=True, gles=True, command=None):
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
    # Record the launcher's request instead of starting an external browser.
    browser, opened = evidence / 'record-url', evidence / 'record-url.urls'
    opened.touch()
    browser.write_text("#!/bin/sh\nprintf '%s\\n' \"$1\" >> \"$0.urls\"\n")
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
    nonce = uuid.uuid4().hex
    receiver, received, unexpected = fixture_receiver(evidence, nonce)
    base_url = f'http://127.0.0.1:{receiver.server_port}/v1'
    page = state / 'app/repo/web/index.html'
    settings_path = state / 'data/settings.json'
    configured = settings_path.exists()
    original = None
    process = None
    tracked = set()
    try:
        if configured:
            refresh_fixture_endpoint(settings_path, base_url, evidence)
            if native:
                # Main can load before health is read.
                original = install_witness(page, receiver.server_port, nonce, evidence)
        with (evidence / 'stdout.log').open('w') as log:
            process = subprocess.Popen(command or [str(appimage)], env=env, stdout=log, stderr=subprocess.STDOUT)
            launcher_pid = wait_for(lambda: int(pid_file.read_text()), 'launcher pid', process=process)
            port = wait_for(lambda: int(port_file.read_text()), 'server port', process=process)
            if native and not configured:
                # The checkout exists since this start's bootstrap; the launcher opens Main only after its own health
                # proof and setup probe, so the page it loads already carries the witness.
                original = install_witness(page, receiver.server_port, nonce, evidence)
            def health():
                with urllib.request.urlopen(f'http://127.0.0.1:{port}/api/health', timeout=2) as response:
                    return json.load(response)
            (evidence / 'health.json').write_text(json.dumps(wait_for(health, 'server health', process=process), indent=2))
            if source:
                assert 'python-standalone' in os.readlink(f'/proc/{launcher_pid}/exe')
                assert 'Loading managed source launcher through' in (state / 'data/logs/launcher.log').read_text()
            if native:
                wm_class = 'Launcher.py' if source else 'Ouroboros.bin'
                version = (state / 'app/repo/VERSION').read_text().strip()
                main_window = lambda: find_window(f'Ouroboros v{version}', evidence, launcher_pid, wm_class)
                told = lambda fact: next((data for data in received if data.get(fact)), None)
                identity = wait_for(main_window, 'Main window', process=process)
                (evidence / 'main-identity.json').write_text(json.dumps(identity, indent=2))
                window = str(identity['id'])
                if not configured:
                    setup = wait_for(lambda: told('setup_visible'), 'setup over the main page', process=process)
                    (evidence / 'setup.json').write_text(json.dumps(setup, indent=2))
                    assert_setup(setup, port)
                    assert not find_window('Ouroboros — Setup', evidence, launcher_pid, wm_class), 'a second window'
                    run('import', '-window', window, str(evidence / 'setup-window.png'))
                    receiver.receipt = complete_setup(port, base_url, evidence)
                proof = wait_for(lambda: told('overlay_absent'), 'real MainApi shell_info roundtrip', process=process)
                assert main_window()['id'] == identity['id'], 'setup ended in the window it began in'
                (evidence / 'bridge.json').write_text(json.dumps(proof, indent=2))
                assert_bridge(proof, source, run('git', '-C', str(state / 'app/repo'), 'rev-parse', 'HEAD'), port)
                geometry = run('xwininfo', '-id', window)
                assert 'IsViewable' in geometry
                (evidence / 'window.txt').write_text(geometry + '\n' + run('xprop', '-id', window))
                run('import', '-window', window, str(evidence / 'window.png'))
                records = process_evidence(process.pid, evidence)
                assert_server_environment(records, env)
                (evidence / 'webkit-sandbox.json').write_text(json.dumps(
                    sandbox_observation(records, os.readlink(f'/proc/{launcher_pid}/ns/mnt')), indent=2))
                assert_mapped_libraries(records)
                for helper in ('WebKitWebProcess', 'WebKitNetworkProcess'):
                    matches = [r for r in records if r['exe'].endswith('/' + helper)]
                    assert matches and all('/_internal/linux-gtk/' in r['exe'] for r in matches), helper
                assert any(r['environment'].get('OUROBOROS_PRESENTATION') == 'desktop_window' for r in records)
                tracked = descendants(process.pid)
                # Ask Openbox for an ordinary WM close; XDestroyWindow bypasses GTK cleanup.
                run('wmctrl', '-ic', hex(identity['id']))
            else:
                records = process_evidence(process.pid, evidence)
                assert_server_environment(records, env)
                assert any(r['environment'].get('OUROBOROS_PRESENTATION') == 'browser_fallback' for r in records)
                warning = (state / 'data/logs/launcher.log').read_text()
                assert 'continuing in browser mode' in warning
                if display:
                    assert 'no DISPLAY or WAYLAND_DISPLAY' not in warning
                # Only the check before pywebview says this, so neither damaged case can pass for the other.
                assert ("this computer's libGLESv2.so.2 does not load" in warning) is not gles
                assert not any('WebKitWebProcess' in r['exe'] for r in records)
                wait_for(opened.read_text, 'address for the browser', timeout=60, process=process)
                tracked = descendants(process.pid)
                os.kill(launcher_pid, signal.SIGTERM)
            assert process.wait(timeout=45) == 0
            wait_for(lambda: not pid_file.exists(), 'PID lock cleanup', timeout=10)
            wait_for(lambda: not any(alive(pid) for pid in tracked), 'helper/server cleanup', timeout=15)
            addresses = [line.rstrip('/') for line in opened.read_text().splitlines()]
            assert addresses == ([] if native else [f'http://127.0.0.1:{port}']), addresses
            assert not unexpected, f'Unexpected generation requests refused: {unexpected}'
            (evidence / 'result.json').write_text(json.dumps({'status': 'mechanical_checks_passed', 'tracked_pids': sorted(tracked)}))
    finally:
        if process is not None and process.poll() is None:
            process_evidence(process.pid, evidence, 'failure-processes.json')
            if native:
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
        receiver.shutdown()
        receiver.server_close()
        (evidence / 'generation-summary.json').write_text(json.dumps({'unexpected_count': len(unexpected), 'all_refused': True}))
        if original is not None:
            page.write_text(original)
        logs = state / 'data/logs'
        if logs.exists():
            shutil.copytree(logs, evidence / 'logs', dirs_exist_ok=True)
        if not (evidence / 'result.json').exists():
            (evidence / 'result.json').write_text(json.dumps({
                'status': 'incomplete_or_failed',
                'returncode': None if process is None else process.poll()}) + '\n')


def main():
    assert sys.platform == 'linux' and os.uname().machine == 'x86_64'
    assert os.getuid() != 0
    assert os.environ.get('OUROBOROS_TEST_TEMP_ROOT'), 'run through safe_test'
    appimage, evidence = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    evidence.mkdir(parents=True, exist_ok=True)
    (evidence / 'appimage.sha256').write_text(run('sha256sum', str(appimage)) + '\n')
    (evidence / 'desktop-packages.tsv').write_text(run('dpkg-query', '-W'))
    ldconfig = run('/sbin/ldconfig', '-p')
    (evidence / 'desktop-ldconfig.txt').write_text(ldconfig)
    assert not any(name in ldconfig for name in ('libwebkit', 'libjavascriptcoregtk', 'libgtk-3', 'libgirepository'))
    for soname in HOST_GRAPHICS:
        assert f'\t{soname} (' in ldconfig, f'host graphics ABI missing: {soname}'
    assert not any(key in os.environ for key in ('WEBKIT_DISABLE_SANDBOX_THIS_IS_DANGEROUS', 'WEBKIT_DISABLE_SANDBOX'))
    for package in ('libwebkit2gtk-4.1-0', 'libgtk-3-0', 'gir1.2-webkit2-4.1', 'python3-gi'):
        assert subprocess.run(['dpkg-query', '-W', package], capture_output=True).returncode != 0, package
    state = Path(os.environ['OUROBOROS_TEST_TEMP_ROOT']) / 'native-state'
    # A separate extraction, checked before any window and damaged later; never the measured AppImage.
    damaged = state / 'damaged'
    damaged.mkdir(parents=True)
    run(str(appimage), '--appimage-extract', cwd=damaged)
    extracted = damaged / 'squashfs-root'
    internal = extracted / 'usr/lib/ouroboros/_internal'
    assert_shipped_libraries(internal)
    one_case(appimage, state, evidence / 'frozen')
    repo = state / 'app/repo'
    with (repo / 'launcher.py').open('a') as stream:
        stream.write('\n# issue688: disposable source-handoff qualification fixture\n')
    run('git', '-C', str(repo), '-c', 'core.hooksPath=/dev/null',
        '-c', 'user.name=Native qualification', '-c', 'user.email=qa@example.invalid',
        'commit', '--only', 'launcher.py', '-m', 'Disposable handoff fixture')
    (evidence / 'handoff-source.txt').write_text(run('git', '-C', str(repo), 'rev-parse', 'HEAD') + '\n')
    (evidence / 'handoff-fixture.patch').write_text(run('git', '-C', str(repo), 'show', '--format=fuller', 'HEAD') + '\n')
    one_case(appimage, state, evidence / 'source-handoff', source=True)
    one_case(appimage, state, evidence / 'no-display', source=True, display=False, native=False)
    # deb/rpm/tarball execute this exact public payload entry, bypassing AppRun.
    one_case(appimage, state / 'direct-entry', evidence / 'direct-entry',
             command=[str(extracted / 'usr/lib/ouroboros/Ouroboros')])
    # An empty file first on the loader path stands for a computer whose GLES library does not load.
    unloadable = internal / 'libGLESv2.so.2'
    unloadable.touch()
    one_case(appimage, state / 'missing-gles', evidence / 'missing-gles', native=False, gles=False,
             command=[str(extracted / 'AppRun')])
    unloadable.unlink()
    for typelib in extracted.rglob('WebKit2-4*.typelib'):
        typelib.unlink()
    one_case(appimage, state / 'missing-backend', evidence / 'missing-backend', native=False,
             command=[str(extracted / 'AppRun')])
    # Visual review is an independent required step; this script cannot approve its own screenshots.
    (evidence / 'result.json').write_text(json.dumps({'status': 'mechanical_checks_passed_visual_review_pending',
        'scope': 'Ubuntu 22.04 x86_64; Xvfb/Openbox virtual X11; no Wayland or physical GPU claim'}, indent=2))


if __name__ == '__main__':
    main()
