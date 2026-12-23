#!/usr/bin/env python3
"""Setup of a NEW AppImage on two more hosts: Arch over X11 and Ubuntu 26.04 over Wayland (#4752).

Temporary, for a research branch. Run it through safe_test, as an ordinary user and without network:
probe_linux_host_abi.py APPIMAGE EVIDENCE --name HOST --session x11|wayland --closings window|terminate ...

Each closing is one launch of the unchanged package with fresh data on a screen of its own. Setup must hold drawn
content for five seconds over a live page renderer, every window process must map the libraries the product decided
on, and the launch must end cleanly. `window` closes Setup and then the main window, as a person does. `terminate`
sends SIGTERM to the launcher, as the probe of 7.13.2 did when one launch on Arch printed "corrupted double-linked
list" at an unknown moment. The checks themselves are those of scripts/qualify_linux_matrix.py.

`drawn` rests on a count of shades alone: look at the pictures. Exit status 1 means that some launch failed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import contextlib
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
from types import SimpleNamespace
import urllib.request
import zlib


qualifier = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('qualify_linux_matrix.py'))))
run, wait_for = qualifier.run, qualifier.wait_for
ROOT = Path(os.environ.get('OUROBOROS_TEST_TEMP_ROOT', '/nonexistent'))

OPENBOX = '''<?xml version="1.0" encoding="UTF-8"?>
<openbox_config xmlns="http://openbox.org/3.4/rc"><applications>
<application type="normal"><decor>no</decor></application>
</applications></openbox_config>
'''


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


@contextlib.contextmanager
def screen(session, evidence):
    """X11 with Openbox, or Wayland only: Weston draws into the same kind of X screen, which clients do not see.

    While it lives, this process and all it starts have its display."""
    inherited, children = dict(os.environ), []
    with fresh('screen') as place, (evidence / 'screen.log').open('ab') as log:
        def start(*command, **options):
            children.append(subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=log, **options))

        try:
            os.environ['XDG_RUNTIME_DIR'] = str(place)
            answer, announce = os.pipe()
            start('Xvfb', '-displayfd', str(announce), '-screen', '0', '1280x900x24', '-fbdir', str(place),
                  '-noreset', pass_fds=(announce,))
            os.close(announce)
            ready = select.select([answer], [], [], 30)[0]
            number = os.read(answer, 16).decode().strip() if ready else ''
            os.close(answer)
            if not number:
                raise RuntimeError('Xvfb did not start')
            os.environ['DISPLAY'] = f':{number}'
            if session == 'x11':
                (place / 'openbox.xml').write_text(OPENBOX, encoding='utf-8')
                start('openbox', '--config-file', str(place / 'openbox.xml'))
                wait_for(lambda: qualifier.x11_clients() == [], 'Openbox', timeout=30)
            else:
                start('weston', '--no-config', '--backend=x11', '--renderer=pixman', '--shell=kiosk',
                      '--width=1280', '--height=900', '--idle-time=0', '--socket=probe')
                wait_for((place / 'probe').is_socket, 'Weston', timeout=30)
                del os.environ['DISPLAY']
                os.environ['WAYLAND_DISPLAY'] = 'probe'
            yield place / 'Xvfb_screen0'
        finally:
            for child in reversed(children):
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=10)
            os.environ.clear()
            os.environ.update(inherited)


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


def steady(picture, name, process, evidence):
    """Keep the picture once drawn content has held for five seconds; without that keep the last one and fail.

    The page must be alive too: in place of a lost one the launcher draws an explanation of its own (#5398)."""
    since, deadline = None, time.monotonic() + 60
    while True:
        frame, now = read_frame(picture), time.monotonic()
        since = (since or now) if drawn(frame) else None
        held = since is not None and now - since >= 5
        if held or process.poll() is not None or now > deadline:
            break
        time.sleep(0.25)
    write_png(frame, evidence / f'{name}.png')
    assert process.poll() is None, f'{name}: the launcher ended first with {process.poll()}'
    assert held, f"{name} is {'unsteady' if since else 'blank'}"
    assert qualifier.web_processes(process.pid), f'{name} has lost its page renderer'


def caller_environment(state):
    """The private roots scripts/qualify_linux_matrix.py gives the product, without inherited desktop settings."""
    env = {key: value for key, value in os.environ.items()
           if key not in (*qualifier.DESKTOP_KEYS, 'PIP_REQUIRE_VIRTUALENV')}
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


def launch(app, session, closing, evidence):
    """The product through AppRun, from its start to its recorded end; returns what was wrong, in words."""
    evidence.mkdir()
    stages, process, problems = [('start', 0)], None, []
    with fresh('state') as state, screen(session, evidence) as picture:
        beside = qualifier.descendants(os.getpid()) - {os.getpid()}  # the screen: whatever else appears is the launch's
        def health():
            port = int((state / 'data/state/server_port').read_text())
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/api/health', timeout=5) as answer:
                return json.load(answer)

        def window(title):
            return wait_for(lambda: qualifier.find_window(title, evidence, process.pid, 'Ouroboros.bin'), title, 60, process)

        try:
            with (evidence / 'stdout.log').open('wb') as output, (evidence / 'stderr.log').open('wb') as errors:
                process = subprocess.Popen([str(app / 'AppRun')], env=caller_environment(state), cwd=state,
                                           stdin=subprocess.DEVNULL, stdout=output, stderr=errors)
            (evidence / 'health.json').write_text(json.dumps(wait_for(health, 'server health', 240, process), indent=1))
            steady(picture, 'setup', process, evidence)
            qualifier.mark(stages, 'Setup drawn', evidence)
            problems += qualifier.foreign_libraries(
                qualifier.process_evidence(process.pid, evidence), process.pid, evidence)
            shown = window('Ouroboros — Setup') if session == 'x11' else None
            if closing == 'window':
                qualifier.mark(stages, 'Setup asked to close', evidence)
                run('wmctrl', '-ic', hex(shown['id']))
                qualifier.wait_closed(shown['id'], 'Setup', evidence, process)
                qualifier.mark(stages, 'Setup closed', evidence)
                # Without a saved Setup the main window opens under the same blocking questions.
                shown = window(f"Ouroboros v{(state / 'app/repo/VERSION').read_text().strip()}")
                qualifier.mark(stages, 'main window open', evidence)
                steady(picture, 'main', process, evidence)
            ending = qualifier.close(  # AppRun becomes the launcher by exec: here both are one process
                process, process.pid, state,
                process.terminate if closing == 'terminate' else lambda: run('wmctrl', '-ic', hex(shown['id'])),
                stages, evidence, beside)
            # The product handles SIGTERM only in browser mode, so with a window the signal itself ends it: -15.
            problems += qualifier.unclean(ending, qualifier.messages(stages, evidence),
                                          (0, -signal.SIGTERM.value) if closing == 'terminate' else (0,))
        finally:
            with contextlib.suppress(OSError, RuntimeError, struct.error):  # the screen itself may be gone
                write_png(read_frame(picture), evidence / 'last-frame.png')
            if process is not None:
                qualifier.messages(stages, evidence)
            if qualifier.end_by_force(state, evidence, beside):  # the summary line names them, also after an exception
                problems.append('the launch left processes that had to be ended by force')
            if (state / 'data/logs').exists():
                shutil.copytree(state / 'data/logs', evidence / 'logs')
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('appimage', type=Path)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('--name', required=True, help='name of the host in the report')
    parser.add_argument('--session', choices=('x11', 'wayland'), required=True)
    parser.add_argument('--closings', nargs='+', choices=('window', 'terminate'), required=True)
    args = parser.parse_args()
    if sys.platform != 'linux' or platform.machine() != 'x86_64' or os.getuid() == 0 or not ROOT.is_dir():
        parser.error('run as an ordinary user on x86-64 Linux, through scripts/safe_test.py')
    if args.session == 'wayland' and 'window' in args.closings:
        parser.error('Weston offers no way to close a window from outside')
    evidence, closings, notes = args.evidence.resolve(), args.closings, []
    evidence.mkdir(parents=True)
    packages = run('pacman', '-Q') if shutil.which('pacman') else run('dpkg-query', '-W')
    (evidence / 'packages.txt').write_text(packages)
    (evidence / 'ldconfig.txt').write_text(run('/sbin/ldconfig', '-p'))
    if 'window' in closings and not shutil.which('wmctrl'):
        notes.append('failed: this image has no wmctrl, so every launch was ended with SIGTERM instead')
        closings = ['terminate'] * len(closings)
    names = [f'{number}-{closing}' for number, closing in enumerate(closings, 1)]
    report = {
        'name': args.name, 'os': platform.freedesktop_os_release()['PRETTY_NAME'], 'session': args.session,
        'library_owners': qualifier.OWNERS, 'notes': notes,
        'key_packages': [' '.join(line.split()) for line in packages.splitlines() if re.match(
            r'(libc6|glibc|mesa|libegl-mesa0|libgl1-mesa-dri|libllvm\w+|llvm-libs|libstdc\+\+\d*|libgcc(-s1)?|gcc-libs|libx11(-6)?|'
            r'libwayland-(client|server)0|wayland|weston)[:\s]', line)],
        'launches': dict.fromkeys(names, 'not run')}

    def save():
        (evidence / 'result.json').write_text(json.dumps(report, indent=1, ensure_ascii=False))
        (evidence / 'summary.md').write_text('\n'.join((
            f"### {args.name}: {report['os']}, Setup over {args.session}", '', *(f'- {note}' for note in notes),
            *(f'- {name}: {result}{qualifier.facts(evidence / name)}' for name, result in report['launches'].items()), '',
            '; '.join(report['key_packages']), '', '')))

    save()
    with fresh('copy') as place:
        run(str(args.appimage.resolve()), '--appimage-extract', cwd=place)
        for name, closing in zip(names, closings):
            try:
                problems = launch(place / 'squashfs-root', args.session, closing, evidence / name)
            except Exception as error:
                (evidence / name / 'error.txt').write_text(traceback.format_exc())
                problems = [f'{type(error).__name__}: {error}'[:600]]
            report['launches'][name] = f"failed: {'; '.join(problems)}" if problems else 'passed'
            save()
    print((evidence / 'summary.md').read_text())
    return 0 if not notes and set(report['launches'].values()) == {'passed'} else 1


if __name__ == '__main__':
    sys.exit(main())
