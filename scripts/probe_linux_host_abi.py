#!/usr/bin/env python3
"""Find out why the released Linux AppImage shows an empty window on newer hosts (#4752).

A temporary experiment for a research branch: it changes no product file and qualifies nothing.
Run it through safe_test, as an ordinary user and without network, inside a container built from
packaging/appimage/host-abi-probe.Dockerfile.

Each variant is a fresh extraction of the same verified AppImage from which some shared libraries are
deleted, so that the loader takes the host's copies. For every variant the probe keeps the loader's own
account of missing versions and symbols, what MiniBrowser did with one local page and which files its web
process really mapped. For the variants that matter it also keeps the frame of the product's Setup window.

The loader's account and eglinfo are auxiliary: when one of them fails or hangs, the report says so, and
MiniBrowser and the product are still launched.

An empty window is a result here. Exit status 1 means that some measurement could not be made.
"""
from __future__ import annotations

import argparse
from collections import Counter
import contextlib
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import runpy
import select
import shutil
import signal
import struct
import subprocess
import sys
import time
import traceback
import urllib.request
import zlib


REPO = Path(__file__).resolve().parents[1]
QUALIFIER = runpy.run_path(str(REPO / 'scripts/qualify_linux_appimage.py'))
descendants, wait_for = QUALIFIER['descendants'], QUALIFIER['wait_for']
ROOT = Path(os.environ.get('OUROBOROS_TEST_TEMP_ROOT', '/nonexistent'))
BUNDLE = 'usr/lib/ouroboros/_internal'
LIBRARIES = 'linux-gtk/lib/x86_64-linux-gnu'

CXX = ('libgcc_s.so.1', 'libstdc++.so.6')
WAYLAND = ('libwayland-client.so.0', 'libwayland-server.so.0')
# From the least taken from the host to the most. cxx-client keeps the bundled libwayland-server: the shipped
# WebKit needs that library, while a host with a recent Mesa need not have it at all.
VARIANTS = ('control', 'cxx', 'wayland', 'cxx-client', 'cxx-wayland', 'newest', 'driver')
ERRORS = []  # measurements that could not be made; the report holds this same list

# The shipped file itself sets LD_LIBRARY_PATH and the directory. LD_DEBUG starts after it, so that it
# describes the tested program only.
WRAPPER = '''set -eu
. "$OUROBOROS_BUNDLE_DIR/linux-gtk/desktop-env.sh"
if [ -n "${PROBE_LOADER_LOG:-}" ]; then export LD_DEBUG=libs LD_DEBUG_OUTPUT="$PROBE_LOADER_LOG"; fi
exec "$@"'''
SEARCH_PATH = '. "$OUROBOROS_BUNDLE_DIR/linux-gtk/desktop-env.sh"; printf %s "$LD_LIBRARY_PATH"'
MINIBROWSER = './lib/x86_64-linux-gnu/webkit2gtk-4.1/MiniBrowser'

# Grey until the script has run and two frames were drawn: the four colours prove both.
PAGE_COLOURS = (0xc2185b, 0x1976d2, 0x388e3c, 0xf9a825)
PAGE = '''<!doctype html><meta charset="utf-8"><title>Host library probe</title>
<style>html,body{margin:0;height:100%}body{display:grid;grid-template:1fr 1fr/1fr 1fr;background:#777}</style>
<div></div><div></div><div></div><div></div>
<script>requestAnimationFrame(() => requestAnimationFrame(() => COLOURS.forEach((colour, i) => {
  document.querySelectorAll('div')[i].style.background = colour;
})));</script>
'''.replace('COLOURS', json.dumps([f'#{colour:06x}' for colour in PAGE_COLOURS]))

OPENBOX = '''<?xml version="1.0" encoding="UTF-8"?>
<openbox_config xmlns="http://openbox.org/3.4/rc"><applications>
<application type="normal"><decor>no</decor></application>
</applications></openbox_config>
'''


def run(*command, **options):
    return subprocess.run([str(part) for part in command], check=True, capture_output=True, encoding='utf-8',
                          errors='replace', timeout=600, **options).stdout


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        while block := stream.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


@contextlib.contextmanager
def fresh(name):
    """An empty private directory at a fixed path: two launches differ only where the product differs."""
    path = ROOT / name
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(mode=0o700)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


# --- What the loader says -------------------------------------------------------------------------

def short(line):
    """One loader message without directories."""
    return ' '.join(re.sub(r'[^\s(]*/', '', line).split())


def trace(where, files, library_path=''):
    """The loader's answer to `ldd -r`, asked directly: no shell runs on the tested libraries.

    After one hang the other files are not asked, so that the launches keep their time."""
    env = {'LD_TRACE_LOADED_OBJECTS': '1', 'LD_WARN': 'yes', 'LD_BIND_NOW': 'yes'}
    if library_path:
        env['LD_LIBRARY_PATH'] = library_path
    text, found, problems = [], {}, set()
    for file in files:
        try:
            answer = subprocess.run(['/lib64/ld-linux-x86-64.so.2', str(file)], env=env, capture_output=True,
                                    encoding='utf-8', errors='replace', timeout=30)
        except subprocess.TimeoutExpired:
            ERRORS.append({'where': f'{where}: loader trace of {Path(file).name}', 'error': traceback.format_exc()})
            text.append(f'== {file} (no answer)')
            problems.add(f'no answer for {Path(file).name}, this list is incomplete')
            break
        text += [f'== {file} (exit {answer.returncode})', answer.stdout, answer.stderr]
        for soname, path in re.findall(r'^\s+(\S+) => (/\S+) \(0x', answer.stdout, re.M):
            found.setdefault(soname, path)
        for line in answer.stderr.splitlines() + re.findall(r'^.* => not found.*$', answer.stdout, re.M):
            problems.add(short(line).replace(f'{Path(file).name}: ', '', 1))
    return {'text': '\n'.join(text), 'found': found, 'problems': problems}


def exports(path):
    """Dynamic symbols a library defines, with their versions."""
    rows = (line.split() for line in run('readelf', '-W', '--dyn-syms', path).splitlines())
    return {row[7].replace('@@', '@') for row in rows
            if len(row) >= 8 and row[4] in ('GLOBAL', 'WEAK', 'UNIQUE') and row[6] != 'UND'}


def study(copy, evidence):
    """Which bundled libraries the host's own graphics driver also loads, and which of them it cannot use."""
    listed = re.findall(r'^\s+(\S+) \(libc6,x86-64[^)]*\) => (\S+)$', run('/sbin/ldconfig', '-p'), re.M)
    host = dict(reversed(listed))  # of two files with one soname the loader takes the first listed
    bundled = {path.name: path for folder in ('', LIBRARIES) for path in (copy / BUNDLE / folder).glob('*.so*')}
    directory = Path(host['libEGL_mesa.so.0']).parent
    files = [host[name] for name in ('libEGL_mesa.so.0', 'libGLX_mesa.so.0', 'libgbm.so.1') if name in host]
    files += [str(path) for pattern in ('libgallium-*.so', 'dri/swrast_dri.so', 'gbm/dri_gbm.so')
              for path in sorted(directory.glob(pattern))]
    clean = trace('clean host', files)
    (evidence / 'loader-clean-host.txt').write_text(clean['text'], encoding='utf-8')
    shared = bundled.keys() & clean['found'].keys()
    libraries = {}
    for name in sorted({*CXX, *WAYLAND, *shared}):
        ours, theirs = bundled[name], host.get(name)
        facts = libraries[name] = {'driver_loads_it': name in shared, 'bundled_sha256': sha256(ours),
                                   'host_file': theirs and os.path.realpath(theirs), 'driver_misses': []}
        if theirs:
            mine, others = exports(ours), exports(theirs)
            facts.update(host_sha256=sha256(theirs), host_is_newer=others > mine,
                         only_host_exports=len(others - mine), only_bundled_exports=sorted(mine - others)[:20])
        if name in shared:
            with fresh('alone') as alone:
                # It may need libraries that only the bundle has. The driver never asks for those.
                for other in bundled.keys() - clean['found'].keys() | {name}:
                    (alone / other).symlink_to(bundled[other])
                facts['driver_misses'] = sorted(
                    trace(f'bundled {name} alone', files, str(alone))['problems'] - clean['problems'])
    return {
        'driver_files': {file: sha256(file) for file in files}, 'clean_host_problems': sorted(clean['problems']),
        'host_only': sorted({Path(file).name for file in files} | set(clean['found']) - shared),
        'libraries': libraries,
        'removals': {
            'control': [], 'cxx': sorted(CXX), 'wayland': sorted(WAYLAND),
            'cxx-client': sorted((*CXX, WAYLAND[0])), 'cxx-wayland': sorted((*CXX, *WAYLAND)),
            # A host copy wins when it exists and offers everything the bundled one does and more.
            'newest': [name for name, facts in libraries.items() if facts.get('host_is_newer')],
            # Everything the driver itself loads: also libffi, expat, zstd, X11 and xcb where it needs them.
            'driver': sorted(shared)}}


def remove(copy, names):
    """Delete the libraries from both directories of the bundle and say what was there."""
    present = [copy / BUNDLE / folder / name for name in names for folder in ('', LIBRARIES)
               if os.path.lexists(copy / BUNDLE / folder / name)]
    rows = [{'path': str(path.relative_to(copy / BUNDLE)), 'sha256': sha256(path),
             'link': os.readlink(path) if path.is_symlink() else None} for path in present]
    for path in present:
        path.unlink()
    return rows


# --- A private screen -----------------------------------------------------------------------------

def x11_windows(client):
    reader = subprocess.run([sys.executable, '-I', '-S', str(REPO / 'scripts/x11_window_identity.py')],
                            env={**os.environ, **client}, capture_output=True, encoding='ascii', timeout=10)
    return json.loads(reader.stdout)


@contextlib.contextmanager
def screen(session, evidence):
    """X11 with Openbox, or Wayland only: Weston draws into the same kind of X screen, which clients do not see."""
    with fresh('screen') as place, (evidence / 'screen.log').open('ab') as log:
        client, children = {'XDG_RUNTIME_DIR': str(place)}, []

        def start(*command, **options):
            children.append(subprocess.Popen(command, env={**os.environ, **client}, stdin=subprocess.DEVNULL,
                                             stdout=log, stderr=log, **options))

        try:
            answer, announce = os.pipe()
            start('Xvfb', '-displayfd', str(announce), '-screen', '0', '1280x900x24', '-fbdir', str(place),
                  '-noreset', pass_fds=(announce,))
            os.close(announce)
            ready = select.select([answer], [], [], 30)[0]
            number = os.read(answer, 16).decode().strip() if ready else ''
            os.close(answer)
            if not number:
                raise RuntimeError('Xvfb did not start')
            client['DISPLAY'] = f':{number}'
            if session == 'x11':
                (place / 'openbox.xml').write_text(OPENBOX, encoding='utf-8')
                start('openbox', '--config-file', str(place / 'openbox.xml'))
                wait_for(lambda: x11_windows(client)['status'] == 'ok', 'Openbox', timeout=30)
            else:
                start('weston', '--no-config', '--backend=x11', '--renderer=pixman', '--shell=kiosk',
                      '--width=1280', '--height=900', '--idle-time=0', '--socket=probe')
                wait_for((place / 'probe').is_socket, 'Weston', timeout=30)
                del client['DISPLAY']
                client['WAYLAND_DISPLAY'] = 'probe'
            yield client, place / 'Xvfb_screen0'
        finally:
            for child in reversed(children):
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=10)


def read_frame(path):
    """Xvfb's -fbdir file is an XWD header in big-endian words followed by the live BGRX screen."""
    data = path.read_bytes()
    header = struct.unpack('>25I', data[:100])
    width, height, order, bits, stride, colours = (header[index] for index in (4, 5, 7, 11, 12, 19))
    start = header[0] + 12 * colours
    pixels = data[start:start + stride * height]
    if (order, bits, stride) != (0, 32, 4 * width) or len(pixels) != stride * height:
        raise RuntimeError(f'Unexpected framebuffer layout: {header}')
    return width, height, pixels


def colours_of(pixels, step=1):
    counts = Counter()
    for value, count in Counter(memoryview(pixels).cast('I')[::step]).items():
        counts[value & 0xffffff] += count
    return counts


def page_painted(frame):
    """Each of the page's four colours covers at least a twentieth of the screen; every seventh pixel tells.

    MiniBrowser 2.50.4 asks for a window of 1024x768 on the 1280x900 screen. Without the toolbar a quarter of its
    page is then some 16% of the screen; in a window of 800x600 it would be less than a tenth."""
    counts = colours_of(frame[2], 7)

    def share(wanted):
        return sum(count for value, count in counts.items()
                   if all(abs((value >> shift & 255) - (wanted >> shift & 255)) <= 3 for shift in (0, 8, 16)))
    return all(share(colour) * 20 >= sum(counts.values()) for colour in PAGE_COLOURS)


def drawn(frame):
    """The middle of the screen holds more than flat fills: text alone gives many shades, an empty window one."""
    width, height, pixels = frame
    left, right = width // 10 * 4, width * 9 // 10 * 4
    middle = b''.join(pixels[row * width * 4 + left:row * width * 4 + right]
                      for row in range(height * 15 // 100, height * 85 // 100))
    return len(colours_of(middle)) >= 32


def write_png(frame, path):
    width, height, pixels = frame
    rgb = bytearray(3 * width * height)
    rgb[0::3], rgb[1::3], rgb[2::3] = pixels[2::4], pixels[1::4], pixels[0::4]
    rows = b''.join(b'\0' + rgb[at:at + 3 * width] for at in range(0, len(rgb), 3 * width))

    def chunk(kind, body):
        return struct.pack('>I', len(body)) + kind + body + struct.pack('>I', zlib.crc32(kind + body))
    path.write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>2I5B', width, height, 8, 2, 0, 0, 0))
                     + chunk(b'IDAT', zlib.compress(rows)) + chunk(b'IEND', b''))


# --- One launch -----------------------------------------------------------------------------------

def born(pid):
    """Kernel start time of a running process; together with the number it names one process for good."""
    try:
        state, *fields = Path(f'/proc/{pid}/stat').read_text(errors='replace').rsplit(') ', 1)[1].split()
    except (OSError, IndexError):
        return None
    return None if state == 'Z' else fields[18]


def send(pid, number):
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, number)


class Launch:
    """One program with its descendants: when each was seen, its environment and the files it really mapped."""

    def __init__(self, command, env, cwd, output):
        with output.open('wb') as log:
            self.process = subprocess.Popen(command, env=env, cwd=cwd, stdin=subprocess.DEVNULL,
                                            stdout=log, stderr=log)
        self.began, self.seen = time.monotonic(), {}

    def poll(self):
        now = round(time.monotonic() - self.began, 2)
        ours = {(pid, start) for pid, start, _ in self.seen}
        family = descendants(self.process.pid) if self.process.poll() is None else set()
        for pid in family | {pid for pid, _ in ours}:
            start = born(pid)
            if start is None or (pid not in family and (pid, start) not in ours):
                continue
            proc = Path(f'/proc/{pid}')
            try:
                exe, cwd = os.readlink(proc / 'exe'), os.readlink(proc / 'cwd')
                maps = (proc / 'maps').read_text(errors='replace').splitlines()
                environment = (proc / 'environ').read_bytes().decode('utf-8', 'replace').split('\0')
            except OSError:
                continue
            entry = self.seen.setdefault((pid, start, exe), {'pid': pid, 'exe': exe, 'first': now, 'mapped': set()})
            entry.update(last=now, cwd=cwd, environment={
                key: value for key, _, value in (part.partition('=') for part in environment)
                if key and os.environ.get(key) != value and not key.startswith('OUROBOROS_DESKTOP_HOST_')})
            entry['mapped'].update(line.split(None, 5)[5] for line in maps if '.so' in line)

    def look(self, picture, verdict, seconds):
        """Read processes every 50 ms and the screen twice a second until there is a verdict or time is up."""
        deadline, due = time.monotonic() + seconds, 0.0
        while True:
            self.poll()
            if time.monotonic() >= due:
                frame = read_frame(picture)
                answer = verdict(frame)
                if answer or time.monotonic() >= deadline:
                    return frame, answer
                due = time.monotonic() + 0.5
            time.sleep(0.05)

    def running(self):
        return {(pid, start): exe for pid, start, exe in self.seen if born(pid) == start}

    def finish(self, evidence, copy, grace):
        """Record what ran, ask the program to quit, then kill only recorded processes that stayed."""
        self.poll()
        running = self.running()
        web = {key: entry for key, entry in self.seen.items() if key[2].endswith('/WebKitWebProcess')}
        alive = any(key[:2] in running for key in web)
        facts = {
            'web_process': 'running' if alive else 'gone' if web else 'never seen',
            'web_process_graphics': {
                Path(path).name: 'bundle' if path.startswith(str(copy)) else 'host'
                for entry in web.values() for path in sorted(entry['mapped'])
                if re.search(r'/(lib(EGL|GL|gbm|gallium|LLVM|epoxy|drm|stdc|gcc_s|wayland|ffi|expat|zstd|X11|xcb)'
                             r'|dri_gbm|swrast_dri)[^/]*$', path)},
            'exit_before_stop': self.process.poll()}
        if self.process.poll() is None:  # under strace the program is its child
            send(next((pid for (pid, _), exe in running.items() if exe.endswith('/MiniBrowser')), self.process.pid),
                 signal.SIGTERM)
        deadline = time.monotonic() + grace
        while self.running() and time.monotonic() < deadline:
            time.sleep(0.1)
            self.poll()
        stayed = self.running()
        for pid, _ in stayed:
            send(pid, signal.SIGKILL)
        self.process.wait(timeout=20)
        facts['killed_after_stop'] = sorted(Path(exe).name for exe in stayed.values())
        (evidence / 'processes.json').write_text(json.dumps(
            [{**entry, 'mapped': sorted(entry['mapped'])} for entry in self.seen.values()], indent=1), encoding='utf-8')
        return facts


def caller_environment(state):
    """The private roots scripts/qualify_linux_appimage.py gives the product, without inherited desktop settings."""
    env = {key: value for key, value in os.environ.items()
           if key not in (*QUALIFIER['DESKTOP_KEYS'], 'PIP_REQUIRE_VIRTUALENV')}
    for name in ('home', 'data', 'app', 'tmp', 'cache', 'config', 'xdg-data'):
        (state / name).mkdir()
    env.update(HOME=str(state / 'home'), XDG_CACHE_HOME=str(state / 'cache'), XDG_CONFIG_HOME=str(state / 'config'),
               XDG_DATA_HOME=str(state / 'xdg-data'), TMPDIR=str(state / 'tmp'),
               OUROBOROS_DATA_DIR=str(state / 'data'), OUROBOROS_APP_ROOT=str(state / 'app'),
               OUROBOROS_REPO_DIR=str(state / 'app/repo'), OUROBOROS_PID_FILE=str(state / 'app/ouroboros.pid'),
               OUROBOROS_PORT_FILE=str(state / 'data/state/server_port'),
               OUROBOROS_SETTINGS_PATH=str(state / 'data/settings.json'),
               OUROBOROS_SERVER_PORT='0', BROWSER='/bin/true')
    return env


def browse(copy, session, evidence, extra=None, traced=False):
    """The shipped MiniBrowser on one local page, in the environment and directory of the official wrapper."""
    evidence.mkdir(parents=True)
    output = evidence / 'output.txt'
    with fresh('state') as state, screen(session, evidence) as (client, picture):
        page, calls = state / 'page.html', state / 'strace'
        page.write_text(PAGE, encoding='utf-8')
        env = {**caller_environment(state), **client, **(extra or {}), 'OUROBOROS_BUNDLE_DIR': str(copy / BUNDLE)}
        command = ['/bin/sh', '-c', WRAPPER, 'desktop-entry', MINIBROWSER, page.as_uri()]
        if traced:
            env['PROBE_LOADER_LOG'] = str(state / 'loader')
            command = ['strace', '-f', '-q', '--seccomp-bpf', '-e', 'trace=execve,exit_group',
                       '-o', str(calls), *command]
        launch = Launch(command, env, state, output)

        def verdict(frame):
            if b'WebProcess CRASHED' in output.read_bytes():  # the last picture may outlive its process
                return 'web_process_crashed'
            if launch.process.poll() is not None:
                return 'exited'
            return 'painted' if page_painted(frame) else None

        result = {}
        try:
            _, result['first_outcome'] = launch.look(picture, verdict, 45)
            frame, _ = launch.look(picture, lambda _: None, 2)  # a crash or a repaint may still follow
            result['outcome'] = verdict(frame) or 'not_painted'
            write_png(frame, evidence / 'frame.png')
        finally:
            # strace writes out each line as it ends: the lines there now were written before the probe's own stop.
            before = calls.read_bytes().count(b'\n') if calls.exists() else 0
            result.update(launch.finish(evidence, copy, 5))
        if traced:
            result.update(diagnosis(state, evidence, calls, before))
    result['output_tail'] = output.read_text(encoding='utf-8', errors='replace').splitlines()[-12:]
    return result


def diagnosis(state, evidence, calls, before):
    """Which traced processes a signal ended, and what glibc refused to load into the web process.

    Only the first `before` lines of the trace describe what happened by itself. The evidence keeps all of it."""
    raw = calls.read_bytes()
    (evidence / 'strace.txt.gz').write_bytes(gzip.compress(raw))
    lines = raw.decode('utf-8', 'replace').split('\n')
    program = {pid: Path(path).name for pid, path in re.findall(r'^(\d+) +execve\("([^"]+)"', '\n'.join(lines), re.M)}

    def killed(part):
        ends = (re.match(r'(\d+) +\+\+\+ killed by (SIG\w+)', line) for line in part)
        return [f'{program[end[1]]} {end[2]}' for end in ends if end and end[1] in program]
    refused = []
    for pid, name in program.items():
        log = state / f'loader.{pid}'
        if name == 'WebKitWebProcess' and log.exists():
            text = log.read_text(encoding='utf-8', errors='replace')
            (evidence / f'loader-web-process-{pid}.txt.gz').write_bytes(gzip.compress(text.encode()))
            refused += [short(line) for line in re.findall(r'^\s*\d+:\s+(.*: error: .*)$', text, re.M)]
    return {'signals': killed(lines[:before]), 'signals_after_stop': killed(lines[before:]),
            'strace_lines_before_stop': before, 'loader_errors': list(dict.fromkeys(refused))}


def setup(copy, session, evidence):
    """The product itself through AppRun, up to a Setup window that has shown its content for five seconds.

    `rendered` rests on a count of shades alone: it names a candidate, and frame.png has to be looked at."""
    evidence.mkdir(parents=True)
    with fresh('state') as state, screen(session, evidence) as (client, picture):
        env = {**caller_environment(state), **client}
        launch = Launch([str(copy / 'AppRun')], env, state, evidence / 'output.txt')
        drawn_at = []

        def healthy(_):
            if launch.process.poll() is not None:
                return 'exited'
            try:
                port = int((state / 'data/state/server_port').read_text())
                with urllib.request.urlopen(f'http://127.0.0.1:{port}/api/health', timeout=2) as answer:
                    (evidence / 'health.json').write_bytes(answer.read())
                return 'healthy'
            except (OSError, ValueError):
                return None

        def settled(frame):
            if launch.process.poll() is not None:
                return 'exited'
            if not drawn(frame):
                return drawn_at.clear()
            drawn_at.append(time.monotonic())
            return 'rendered' if drawn_at[-1] - drawn_at[0] >= 5 else None

        result = {}
        try:
            frame, result['server'] = launch.look(picture, healthy, 240)
            if result['server'] == 'healthy':
                frame, answer = launch.look(picture, settled, 45)
                result['outcome'] = answer or ('not_settled' if drawn(frame) else 'blank')
            else:
                result['outcome'] = result['server'] or 'server_not_ready'
            write_png(frame, evidence / 'frame.png')
            if session == 'x11':
                windows, ours = x11_windows(client), {pid for pid, *_ in launch.seen}
                (evidence / 'windows.json').write_text(json.dumps(windows, indent=1), encoding='utf-8')
                result['setup_window_mapped'] = any(
                    window.get('title') == 'Ouroboros — Setup' and window.get('map_state') == 2
                    and window.get('pid') in ours for window in windows.get('windows', []))
        finally:
            result.update(launch.finish(evidence, copy, 45))
            if (state / 'data/logs').exists():
                shutil.copytree(state / 'data/logs', evidence / 'logs')
    return result


def host_egl(where, evidence, library_path=''):
    """Does the host's own EGL tool reach the Mesa driver when the loader searches these directories first?

    An auxiliary measurement on an X11 screen: it says nothing about Wayland. None means that it gave no answer."""
    try:
        with screen('x11', evidence) as (client, _):
            env = {**os.environ, **client, 'EGL_LOG_LEVEL': 'debug'}
            if library_path:
                env['LD_LIBRARY_PATH'] = library_path
            answer = subprocess.run(['eglinfo', '-B'], env=env, capture_output=True, encoding='utf-8',
                                    errors='replace', timeout=60)
    except Exception:
        ERRORS.append({'where': f'{where}: eglinfo', 'error': traceback.format_exc()})
        return None
    (evidence / 'eglinfo.txt').write_text(answer.stdout + answer.stderr, encoding='utf-8')
    return 'EGL vendor string: Mesa' in answer.stdout


def environment_difference(*launches):
    """Variables that differ between the web processes of two finished launches; nothing to compare gives None."""
    found = []
    for folder in launches:
        entries = json.loads((folder / 'processes.json').read_text(encoding='utf-8'))
        found.append(next((e['environment'] for e in entries if e['exe'].endswith('/WebKitWebProcess')), None))
    one, other = found
    return None if None in found else sorted(k for k in one.keys() | other.keys() if one.get(k) != other.get(k))


# --- The report -----------------------------------------------------------------------------------

def explain(launch, host, session):
    """Tell a driver the loader refused from any other end; the raw facts stay beside it.

    A failure of eglinfo on the clean host is a hint at the environment, and for X11 only."""
    traced = launch.get('traced', {})
    signals = traced.get('signals')
    ended = 'signals not measured' if signals is None else ', '.join(signals) or 'no fatal signal before the stop'
    refused = [line for line in traced.get('loader_errors', [])
               if re.search('version|undefined symbol', line) and any(name in line for name in host['host_only'])]
    if refused:
        return f'driver ABI: {refused[0]}; {ended}'
    hint = session == 'x11' and host.get('clean_egl_works') is False
    cause = 'perhaps the environment (eglinfo fails over X11 without the AppImage too)' if hint else 'other'
    return f"{cause}: {ended}; {' '.join(launch.get('output_tail', [])[-1:])}"


def summary(report):
    host, sessions = report.get('host', {}), report['sessions']
    libraries, removals = host.get('libraries', {}), host.get('removals', {})

    def row(*cells):
        return '| ' + ' | '.join(str(cell).replace('|', '/').replace('`', "'") or '-' for cell in cells) + ' |'

    def few(problems):
        return '; '.join(problems[:3]) + (f' and {len(problems) - 3} more' if len(problems) > 3 else '')

    def taken(name):
        return ' '.join(soname if libraries[soname]['host_file'] else f'{soname} (the host has none)'
                        for soname in removals.get(name, [])) or 'nothing'

    def browsed(launch, session):
        if launch is None or launch['outcome'] == 'probe_error':
            return launch['outcome'] if launch else ''
        if launch['outcome'] == 'painted':
            driver = any(name.startswith('libEGL_mesa') for name in launch['web_process_graphics'])
            return f"painted, host driver {'loaded' if driver else 'not loaded'}"
        repeat = launch.get('traced', {}).get('outcome')
        changed = f' (traced repeat: {repeat})' if repeat and repeat != launch['outcome'] else ''
        return f"{launch['outcome']}{changed}. {explain(launch, host, session)}"

    def shown(launch):
        if launch is None:
            return ''
        window = ', no Setup window' if launch.get('setup_window_mapped') is False else ''
        return f"{launch['outcome']}{window}; web process {launch.get('web_process', 'unknown')}"

    reaches = {True: 'yes', False: 'no', None: 'not measured'}
    lines = [f"# Released AppImage on {report['name']}", '',
             'Measurements of one unchanged file. An empty window is a result here; a finished job is not a pass.', '',
             f"{report['os']}. " + '; '.join(report['key_packages']) + '.', '',
             f"eglinfo reaches Mesa on the clean host: {reaches[host.get('clean_egl_works')]}. This measurement is "
             'auxiliary: it runs on an X11 screen and says nothing about Wayland.', '',
             '## Bundled libraries the host driver cannot use', '',
             row('Library', 'What the driver misses when it gets only this bundled copy'), row('---', '---')]
    lines += [row(name, few(facts['driver_misses'])) for name, facts in libraries.items() if facts['driver_misses']] \
        or [row('none' if libraries else 'not measured', '')]
    lines += ['', '## Variants', '',
              'Setup is judged by a count of shades alone. `rendered` (five seconds of them) and `not_settled` (less) '
              'are candidates: look at frame.png.', '',
              row('Variant', 'Taken from the host', 'Loader problems left', 'eglinfo reaches Mesa (X11, auxiliary)',
                  *(f'MiniBrowser, {session}' for session in sessions), *(f'Setup, {session}' for session in sessions)),
              row(*['---'] * (4 + 2 * len(sessions)))]
    baseline = set(report['variants'].get('control', {}).get('webkit_problems', []))
    for name, facts in report['variants'].items():
        if 'same_as' in facts:
            lines.append(row(name, f"same as {facts['same_as']}", *[''] * (2 + 2 * len(sessions))))
            continue
        problems = [f'{who}: {few(left)}' for who, left in (
            ('driver', facts.get('driver_problems', [])),
            ('WebKit', [line for line in facts.get('webkit_problems', []) if line not in baseline])) if left]
        lines.append(row(name, taken(name), '. '.join(problems), reaches[facts.get('eglinfo')],
                         *(browsed(facts['minibrowser'].get(session), session) for session in sessions),
                         *(shown(facts['setup'].get(session)) for session in sessions)))
    if plain := report.get('without_compositing'):
        lines.append(row('control with WEBKIT_DISABLE_COMPOSITING_MODE=1', 'nothing', '', '',
                         *(plain.get(session, {}).get('outcome', '') for session in sessions), *[''] * len(sessions)))
    if report.get('setup_environment_differs_in'):
        lines += ['', 'Setup does not run in the wrapper environment MiniBrowser got. Its web process also differs in: '
                  + ', '.join(report['setup_environment_differs_in']) + '.']
    lines += ['', '## Measurements that could not be made', '']
    lines += [f"- {error['where']}: {error['error'].strip().splitlines()[-1]}"
              for error in report['errors']] or ['none']
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('appimage', type=Path)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('--name', required=True, help='name of the host in the report')
    parser.add_argument('--sessions', nargs='+', choices=('x11', 'wayland'), default=['x11'])
    parser.add_argument('--variants', nargs='+', choices=VARIANTS, default=list(VARIANTS))
    args = parser.parse_args()
    if sys.platform != 'linux' or platform.machine() != 'x86_64' or os.getuid() == 0 or not ROOT.is_dir():
        parser.error('run as an ordinary user on x86-64 Linux, through scripts/safe_test.py')
    if 'control' not in args.variants:
        parser.error('the control is always measured')
    evidence = args.evidence.resolve()
    evidence.mkdir(parents=True)
    packages = run('pacman', '-Q') if shutil.which('pacman') else run('dpkg-query', '-W')
    (evidence / 'packages.txt').write_text(packages, encoding='utf-8')
    (evidence / 'ldconfig.txt').write_text(run('/sbin/ldconfig', '-p'), encoding='utf-8')
    report = {
        'name': args.name, 'os': platform.freedesktop_os_release()['PRETTY_NAME'], 'kernel': platform.release(),
        'appimage_sha256': sha256(args.appimage), 'sessions': args.sessions, 'errors': ERRORS, 'variants': {},
        'key_packages': [' '.join(line.split()) for line in packages.splitlines() if re.match(
            r'(libc6|glibc|mesa|libegl-mesa0|libgl1-mesa-dri|libllvm\w+|llvm-libs|libstdc\+\+\d*|gcc-libs|'
            r'libwayland-(client|server)0|wayland|weston)[:\s]', line)]}

    def save():
        (evidence / 'result.json').write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding='utf-8')
        (evidence / 'summary.md').write_text(summary(report), encoding='utf-8')

    def attempt(where, key, measurement, copy, session, folder, **options):
        """A measurement that breaks becomes a recorded fact; the others still run."""
        try:
            where[key] = measurement(copy, session, folder, **options)
        except Exception:
            where[key] = {'outcome': 'probe_error'}
            report['errors'].append({'where': str(folder.relative_to(evidence)), 'error': traceback.format_exc()})
        save()
        return where[key]

    def measure(name, copy, folder):
        host, facts = report['host'], report['variants'][name]
        facts['removed'] = remove(copy, host['removals'][name])
        # Ask the shipped file, not a copy of its rule, where the loader searches.
        path = run('/bin/sh', '-c', SEARCH_PATH, env={**os.environ, 'OUROBOROS_BUNDLE_DIR': str(copy / BUNDLE)})
        driver = trace(name, host['driver_files'], path)
        webkit = trace(name, [copy / BUNDLE / LIBRARIES / 'webkit2gtk-4.1/WebKitWebProcess'], path)
        (folder / 'loader.txt').write_text(driver['text'] + webkit['text'], encoding='utf-8')
        facts.update(library_path=path, eglinfo=host_egl(name, folder, path),
                     webkit_problems=sorted(webkit['problems']),
                     driver_problems=sorted(driver['problems'] - set(host['clean_host_problems'])))
        save()
        for session in args.sessions:
            launch = attempt(facts['minibrowser'], session, browse, copy, session, folder / f'minibrowser-{session}')
            painted = launch['outcome'] == 'painted'
            if not painted and launch['outcome'] != 'probe_error':
                attempt(launch, 'traced', browse, copy, session, folder / f'minibrowser-{session}-traced', traced=True)
            if name == 'control':
                attempt(report.setdefault('without_compositing', {}), session, browse, copy, session,
                        folder / f'minibrowser-{session}-without-compositing',
                        extra={'WEBKIT_DISABLE_COMPOSITING_MODE': '1'})
            # Setup: the control, the smallest variant that paints where the control did not, and the candidate.
            if name in ('control', 'cxx-client') or (painted and session not in rescued):
                attempt(facts['setup'], session, setup, copy, session, folder / f'setup-{session}')
            if painted:
                rescued.add(session)
        if name == 'control':
            report['setup_environment_differs_in'] = environment_difference(
                folder / f'minibrowser-{args.sessions[0]}', folder / f'setup-{args.sessions[0]}')

    rescued = set()
    for name in [variant for variant in VARIANTS if variant in args.variants]:
        removals = report.get('host', {}).get('removals', {})
        twin = next((other for other in report['variants'] if removals[other] == removals[name]), None)
        if twin:
            report['variants'][name] = {'same_as': twin}
            continue
        print(f'== {name}', flush=True)
        report['variants'][name] = {'minibrowser': {}, 'setup': {}}
        try:
            (evidence / name).mkdir()
            with fresh('copy') as place:
                run(args.appimage.resolve(), '--appimage-extract', cwd=place)
                copy = place / 'squashfs-root'
                if name == 'control':
                    report['host'] = study(copy, evidence)
                    report['host']['clean_egl_works'] = host_egl('clean host', evidence)
                measure(name, copy, evidence / name)
        except Exception:
            report['errors'].append({'where': name, 'error': traceback.format_exc()})
        save()
        if 'removals' not in report.get('host', {}):
            break  # without the host's libraries there are no variants
    print(summary(report))
    for error in report['errors']:
        print(f"-- {error['where']}\n{error['error']}", file=sys.stderr)
    return 1 if report['errors'] else 0


if __name__ == '__main__':
    sys.exit(main())
