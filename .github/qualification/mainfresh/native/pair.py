#!/usr/bin/env python3
"""Isolated Actions-only comparison of a real WKWebView on two static web trees."""
from __future__ import annotations

import hashlib
import json
import os
import plistlib
import re
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
REF = 'refs/heads/qual/main-fresh-v4'
WORKFLOW = '.github/workflows/mainfresh-native-qa.yml'
FILES = ('pair.py', 'fixture.rb', 'native.m', 'probe.js', 'README.md')
SCENES = ('settings', 'hide', 'occlusion')
# Aqua needs the logged-in user session; do not pass proxy/provider/Actions credentials to our children.
ENV = {'PATH': '/usr/bin:/bin:/usr/sbin:/sbin', 'LC_ALL': 'C', 'GIT_NO_REPLACE_OBJECTS': '1', 'GIT_CONFIG_NOSYSTEM': '1'}
PNG = b'\x89PNG\r\n\x1a\n'


def check(ok, detail):
    if not ok:
        raise RuntimeError(detail)


def json_out(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def rows(root, label):
    file = root / (label + '.jsonl')
    if not file.is_file():
        return []
    raw = file.read_bytes()
    return [json.loads(line) for line in raw[:raw.rfind(b'\n') + 1].splitlines()]


def wait(root, label, test, stage, seconds=15):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        for row in rows(root, label):
            if test(row):
                return row
        time.sleep(0.10)
    raise RuntimeError(stage)


def js(kind):
    return lambda row: row.get('js', {}).get('kind') == kind


def scene_file(root, name, text):
    tmp = root / (name + '.tmp')
    tmp.write_text(text + '\n', encoding='utf-8')
    tmp.replace(root / name)


def control(root, phase, action, who='app'):
    scene_file(root, who + '.command', phase + ' ' + action)


def env_for(run):
    loc = run / 'home'
    loc.mkdir()
    return ENV | {'HOME': str(loc), 'TMPDIR': str(loc)}


def bundle(run, exe, identity, scene, kind):
    app = run / (kind + '.app')
    contents = app / 'Contents'
    (contents / 'MacOS').mkdir(parents=True)
    shutil.copy2(exe, contents / 'MacOS/wkmainfresh')
    (contents / 'Info.plist').write_bytes(plistlib.dumps({
        'CFBundleIdentifier': f'org.ouroboros.qa.mainfresh.{identity}.{kind}',
        'CFBundleExecutable': 'wkmainfresh', 'CFBundleName': f'Mainfresh {kind}',
        'CFBundlePackageType': 'APPL', 'NSHighResolutionCapable': True, 'QAWindowScene': scene,
    }))
    subprocess.run(['/usr/bin/codesign', '--force', '--sign', '-', app], env=ENV, timeout=20, check=True)
    return app


def overlap(a, b):
    x, y, w, h = a
    u, v, p, q = b
    return max(0, min(x + w, u + p) - max(x, u)) * max(0, min(y + h, v + q) - max(y, v))


def readable(view):
    return bool(view) and all(view['markers'][k]['copies'] == 1 and view['markers'][k]['boxes'] for k in ('result', 'reply'))


def focused_render(row):
    return (row['active'] and row['key'] and not row['hidden'] and row['visible'] and row['occlusionVisible']
            and row['js']['focused'] and not row['js']['hidden'])


def wall_tick(ms):
    # JS Date.now() is whole milliseconds. Require disjoint ticks when proving
    # cross-source order, rather than ordering a quantized time against a fraction.
    return int(ms)


def outside_cover(away, cover):
    view = away['js']['view']
    x, y, w, h = away['webScreen']
    sx, sy = w / view['viewport']['w'], h / view['viewport']['h']
    return readable(view) and all(overlap((x + r['left'] * sx, y + h - r['bottom'] * sy,
                                          r['width'] * sx, r['height'] * sy), cover) == 0
                                  for m in view['markers'].values() for r in m['boxes'])


def run_scene(run, site, exe, identity, scene):
    def app_wait(kind, seconds=15):
        return wait(run, 'app', js(kind), 'Missing renderer ' + kind, seconds)

    env = env_for(run)
    shutil.copyfile(HERE / 'probe.js', run / 'probe.js')
    token = uuid.uuid4().hex
    apps = {'app': bundle(run, exe, token, scene, 'probe')}
    if scene == 'occlusion':
        apps['cover'] = bundle(run, exe, token, scene, 'cover')
    owners = {}
    error, custody = None, True
    native_return, cover_row = None, None
    with (run / 'fixture-stderr').open('xb') as log:
        fixture = subprocess.Popen(['/usr/bin/ruby', HERE / 'fixture.rb', run, site, identity['commit']],
                                   env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        try:
            wait(run, 'server', lambda r: r['kind'] == 'listening', 'Missing loopback listener')
            owners['app'] = subprocess.Popen(['/usr/bin/open', '-W', apps['app']], env=env, stdin=subprocess.DEVNULL)
            app_wait('loaded', 25)
            wait(run, 'server', lambda r: r['kind'] == 'history_release_end' and r['revision'] == 32, 'Missing boot history', 25)
            # Arming is a read-only proof and is done before looking away. Retry only a pre-hydration miss.
            for i in range(6):
                phase = f'arm-{i}'
                control(run, phase, 'arm')
                r = wait(run, 'app', lambda a: a['phase'] == phase and (js('armed')(a) or js('not-ready')(a)), 'Missing arm sample')
                if js('armed')(r):
                    check(r['active'] and r['key'], 'Arm was not in the foreground')
                    break
                time.sleep(0.25)
            else:
                raise RuntimeError('Main fixture was not hydrated, focused and following its last row')
            if scene == 'settings':
                control(run, 'away', 'settings')
            elif scene == 'hide':
                control(run, 'away', 'hide')
                wait(run, 'app', lambda a: a['phase'] == 'away' and a['kind'] == 'NSApplicationDidHideNotification' and a['hidden'], 'Missing real AppKit Hide')
            else:
                control(run, 'away', 'tag')
                wait(run, 'app', lambda a: a['phase'] == 'away' and a['kind'] == 'command', 'Away phase not armed')
                owners['cover'] = subprocess.Popen(['/usr/bin/open', '-W', apps['cover']], env=env, stdin=subprocess.DEVNULL)
                cover_row = wait(run, 'cover', lambda a: a['active'] and a['key'] and a['visible'] and a['occlusionVisible'], 'Cover did not take the foreground')
            away = app_wait('away')
            scene_file(run, 'publish', 'one synthetic arrival pair')
            publish = wait(run, 'server', lambda a: a['kind'] == 'publish', 'Fixture did not publish')
            observed = app_wait('away-pair', 20)
            if scene == 'settings':
                control(run, 'return', 'chat')
            else:
                control(run, 'return', 'tag')
                wait(run, 'app', lambda a: a['phase'] == 'return' and a['kind'] == 'command' and not a['active'], 'Return phase not armed while away')
                subprocess.run(['/usr/bin/open', apps['app']], env=env, stdin=subprocess.DEVNULL, timeout=12, check=True)
                native_return = wait(run, 'app', lambda a: a['phase'] == 'return' and a['kind'] == 'NSApplicationDidBecomeActiveNotification' and a['active'], 'Missing real AppKit activation')
            returned = app_wait('return')
            early = app_wait('early')
            settled = app_wait('settled', 30)
            for tag in ('early', 'settled'):
                wait(run, 'app', lambda a: a['kind'] == 'snapshot_end' and a['tag'] == tag and a['saved'], 'Missing WKWebView PNG ' + tag, 10)
            # A receipt's own cursor read may itself be delayed. A missing ACK
            # belongs in the comparison, not as a failure to drive the scene.
            try:
                wait(run, 'server', lambda r: r['kind'] == 'receipt' and r.get('requested') == 34 and r['seen'] == 34,
                     'No ACK for the newest revision', 15)
            except RuntimeError:
                pass
            time.sleep(1.0)  # Also count a queued read that starts after reconciliation's debounce.
            capture_end = time.time_ns() / 1_000_000
        except Exception as exc:
            error = str(exc)
        finally:
            for name in reversed(owners):
                try:
                    control(run, 'teardown', 'quit', name)
                    wait(run, name, lambda r: r['kind'] == 'owned-terminate', 'Missing exact app quit', 5)
                    check(owners[name].wait(timeout=5) == 0, 'LaunchServices exit unconfirmed')
                except (RuntimeError, subprocess.TimeoutExpired, OSError):
                    custody = False  # Never fall back to name-based process kills.
            fixture.terminate()
            try:
                fixture.wait(timeout=5)
            except subprocess.TimeoutExpired:
                fixture.kill()  # The process launched above, not a PID/name census.
                fixture.wait(timeout=5)
    if error or not custody:
        return {'status': 'inconclusive', 'problem': error, 'custody': custody}
    return classify(run, scene, identity, away, observed, publish, returned, early, settled, native_return, cover_row,
                    capture_end) | {'custody': True}


def classify(run, scene, identity, away, observed, publish, returned, early, settled, native_return, cover, end):
    app, server = rows(run, 'app'), rows(run, 'server')
    t0 = wall_tick(returned['js']['wall_ms'])
    traffic = [r for r in server if r['wall_ms'] >= publish['wall_ms']]
    opened = [r for r in server if r['kind'] == 'ws_open' and r['wall_ms'] <= end]
    closed = [r for r in traffic if r['kind'] == 'ws_close' and r['wall_ms'] <= end]
    written = {r['key']: r for r in traffic if r['kind'] == 'ws_write'}
    received = [r['js'] for r in app if js('accepted-marker')(r)]
    during = lambda kind: [r for r in traffic if r['kind'] == kind and r['wall_ms'] <= end]
    history = during('history_request')
    whole = [r for r in history if not (r['query'].get('cursor') or r['query'].get('around'))]
    arrivals = [r for r in history if r['query'].get('cursor', '').startswith('after:')]
    overflow_reads = [r for r in history if r not in whole and r not in arrivals]
    release = [r for r in during('history_release_begin') if r['revision'] == 34]
    first_bytes = min((r['wall_ms'] for r in release), default=None)
    completed = [r for r in during('history_release_end') if r['contains_edit'] and r['contains_pair']]
    first = next((r for r in app if js('readable')(r) and focused_render(r)), None)
    renderer_ms = lambda row: row['perf_ms'] - returned['js']['perf_ms']
    by_marker = {r['js']['key']: round(renderer_ms(r['js']), 1) for r in app if js('first-word')(r)}
    pictures = {r['tag']: r for r in app if r['kind'] == 'snapshot_end' and r['saved']}
    early_png = pictures.get('early', {}).get('wall_ms')
    statuses = [r['js']['status'] for r in app if js('status')(r) and first_bytes is not None
                and wall_tick(r['js']['wall_ms']) <= wall_tick(first_bytes)]
    copied = [r for r in app if r['kind'] == 'navigation-finished' or js('loaded')(r)]
    documents = [r['source'] for r in server if r['kind'] == 'document']
    writes_ok = (len(opened) == 1 and not closed and set(written) == {'result', 'reply'}
                 and all(r['socket'] == opened[0]['socket'] for r in written.values()))
    accepted_ok = (len(received) == 2 and {r['key'] for r in received} == set(written)
                   and all(r['sameSocket'] and r['unseen'] and r['scope'] == '0123456789abcdef'
                           and r['address'] == written[r['key']]['address'] and wall_tick(publish['wall_ms']) <= wall_tick(r['wall_ms']) < t0
                           for r in received))
    if scene == 'settings':
        clicks = [(r['js']['page'], r['js']['trusted']) for r in app if js('nav-click')(r)]
        stimulus = clicks == [('settings', True), ('chat', True)] and all(r['settings'] and not r['main'] and not r['hidden'] for r in received)
    elif scene == 'hide':
        stimulus = away['hidden'] and observed['hidden'] and all(r['main'] and r['hidden'] for r in received) and bool(native_return)
    else:
        area = overlap(observed['window'], cover['window']) / (observed['window'][2] * observed['window'][3])
        stimulus = (0 < area < 1 and not observed['hidden'] and observed['visible'] and observed['occlusionVisible']
                    and not observed['active'] and not observed['key'] and bool(native_return)
                    and all(r['main'] and not r['hidden'] and not r['focused'] for r in received))
    # Read only the case's own original/delivered bytes, not an arbitrary desktop PNG.
    pngs_ok = all((run / (n + '.png')).read_bytes().startswith(PNG) for n in ('early', 'settled'))
    safe = (not any(r['kind'] == 'unexpected_post' or r['kind'] == 'missing_static' and r['path'].startswith('/static/') for r in server)
            and not any(r['kind'] == 'client_operation' and r['type'] in ('chat', 'command') for r in server)
            and not any(js('page-error')(r) or r['kind'] == 'content-process-terminated' or js('pagehide')(r) for r in app))
    preserved_away = all(r['js']['proof'] == {'mutations': 0, 'sameMarkup': True, 'copies': [0, 0]}
                         for r in (observed, returned)) if scene != 'occlusion' else outside_cover(observed, cover['window'])
    armed = next(r['js']['view'] for r in app if js('armed')(r))
    correction = settled['js']['view']['oldAddress']
    edit_checked = bool(correction and correction != armed['oldAddress'] and
                        any(r['edit_address'] == correction for r in completed))
    fresh_acks = [r for r in during('receipt') if (r.get('requested') or 0) > 32]
    dispatches = [r for r in app if js('ack-dispatch')(r)]
    responses = {r['js']['seq']: r['js'] for r in app if js('covering-response')(r)}
    frames = {r['js']['seq']: (i, r) for i, r in enumerate(app) if js('covering-frame')(r)}
    boundaries = {r['js']['seq']: r for r in app if js('after-covering-frame')(r)}
    loss = {'NSApplicationDidResignActiveNotification', 'NSWindowDidResignKeyNotification', 'NSApplicationDidHideNotification'}

    def after_covering_frame(ack):
        event = ack['js']
        boundary = boundaries.get(event['afterFrameSeq'])
        found = boundary and frames.get(boundary['js']['frameSeq'])
        if not found or not event['main'] or not focused_render(boundary) or not focused_render(ack):
            return False
        index, row = found
        frame = row['js']
        response = responses.get(frame['responseSeq'])
        view = frame['view']
        # The order is in one renderer's sequence, not a comparison against
        # server arrival time or a pre-history frame from the already readable WS pair.
        return (response is not None and returned['js']['seq'] < response['seq'] < frame['seq'] < boundary['js']['seq'] < event['seq']
                and event['revision'] == frame['revision'] == response['revision'] == 34
                and edit_checked and view['oldAddress'] == response['editAddress'] == correction
                and readable(view) and focused_render(row)
                and all(view['markers'][k]['id'] == id_ and view['markers'][k]['canonical'] == 1
                        for k, id_ in (('result', 'chat:33'), ('reply', 'chat:34')))
                and not any(r['kind'] in loss for r in app[index + 1:app.index(ack)]))

    ack_without_paint = [r['js'] for r in dispatches if not after_covering_frame(r)]
    covering_releases = [r for r in release if r['contains_edit'] and r['contains_pair']]
    early_acks = [ack for ack in fresh_acks if not any(r['wall_ms'] <= ack['wall_ms'] for r in covering_releases)]
    final_ack = bool(fresh_acks) and all(r['requested'] == 34 and r['seen'] == 34 for r in fresh_acks)
    receipt_ok = final_ack and len(dispatches) >= len(fresh_acks) and not (early_acks or ack_without_paint)
    # In a return's own tick the cross-source order is unknown, not a spurious read while away.
    history_away = [r for r in history if wall_tick(r['wall_ms']) < t0]
    delay_ok = bool(completed and release and all(r['wall_ms'] - next(q['wall_ms'] for q in history if q['request'] == r['request']) >= 11_990
                    for r in release))
    early_before_release = bool(early_png is not None and first_bytes is not None and
                                t0 < wall_tick(early_png) < wall_tick(first_bytes))
    fixed = (stimulus and writes_ok and accepted_ok and len(copied) == 2 and documents == [identity['index_sha256']]
             and pngs_ok and safe and delay_ok and edit_checked and early_before_release
             and focused_render(early) and focused_render(settled)
             and early['js']['view']['viewport'] == settled['js']['view']['viewport'])
    ms = renderer_ms(first['js']) if first else None
    # Native interval uses one clock in one AppKit process, from activation to
    # receipt of the focused two-frame sample (including the WK bridge delay).
    native_ns = first['native_ns'] - native_return['native_ns'] if first and native_return else None
    fast = (ms is not None and 0 <= ms <= 1500) if scene == 'settings' else (native_ns is not None and 0 <= native_ns <= 1_000_000_000)
    first_tick = wall_tick(first['js']['wall_ms']) if first else None
    immediate = (fixed and preserved_away and receipt_ok and not history_away and readable(early['js']['view'])
                 and fast and first_tick < wall_tick(first_bytes))
    delayed = (fixed and preserved_away and receipt_ok and all(not m['copies'] for m in early['js']['view']['markers'].values())
               and first_tick is not None and first_tick > wall_tick(first_bytes))
    status = 'immediate' if immediate else 'waited-for-history' if delayed else 'contradicted' if fixed else 'inconclusive'
    return {'status': status, 'stimulus': stimulus, 'same_socket': writes_ok, 'renderer_received_before_return': accepted_ok,
            'away_feed_unchanged_or_visible_text_outside_cover': preserved_away,
            'safe_trace': safe, 'single_document': len(copied) == 2, 'delay_observed': delay_ok,
            'early_snapshot_before_release': early_before_release, 'history_edit_identity_applied': edit_checked,
            'first_readable_ms': round(ms, 1) if ms is not None else None, 'first_by_marker_ms': by_marker,
            'history_first_byte_ms': wall_tick(first_bytes) - t0 if first_bytes is not None else None,
            'native_active_to_readable_ms': round(native_ns / 1_000_000, 1) if native_ns is not None else None,
            'within_return_latency_budget': fast,
            'viewport': early['js']['view']['viewport'], 'history_queries': [r['query'] for r in history],
            'history_whole_count': len(whole), 'history_after_count': len(arrivals), 'history_other_count': len(overflow_reads),
            'after_read_receipt_count': sum(r['query'].get('reason') == 'read_receipt' for r in arrivals),
            'target_history_count': len(history), 'history_during_away': len(history_away),
            'fresh_ack_during_away': sum(not r['js']['main'] or not focused_render(r) for r in dispatches),
            'fresh_ack_dispatches': [r['js'] for r in dispatches],
            'fresh_ack_before_covering_history': early_acks, 'fresh_ack_without_focused_paint': ack_without_paint,
            'fresh_ack_confirmed': final_ack, 'read_receipt_ok': receipt_ok,
            'receipt_after_return': [r for r in during('receipt') if wall_tick(r['wall_ms']) >= t0],
            'status_before_history': statuses,
            'quiet_one_whole_read': len(whole) == 1 and whole[0]['query'].get('mode') == 'newest' and
                any(r['request'] == whole[0]['request'] for r in completed) and
                not any((s or {}).get('tone') == 'updating' or (s or {}).get('text', '').lower().startswith('updating') for s in statuses)}


def entry():
    check(sys.platform == 'darwin' and os.getenv('GITHUB_ACTIONS') == 'true' and os.getenv('RUNNER_ENVIRONMENT') == 'github-hosted'
          and os.getenv('GITHUB_REF') == REF and os.getenv('GITHUB_EVENT_NAME') == 'push' and os.getenv('GITHUB_REPOSITORY') == 'razzant/ouroboros',
          'This script is only for the reviewed temporary branch on a GitHub-hosted Mac')
    temp = Path(os.environ['RUNNER_TEMP']).resolve(strict=True)
    workspace = Path(os.environ['GITHUB_WORKSPACE']).resolve(strict=True)
    check(temp.stat().st_uid == os.getuid() and not stat.S_IMODE(temp.stat().st_mode) & 0o002, 'Unsafe runner temp')
    raw, evidence = temp / 'mainfresh-staging', temp / 'mainfresh-evidence'
    raw.mkdir(mode=0o700)
    evidence.mkdir(mode=0o700)
    check(os.stat('/dev/console').st_uid == os.getuid(), 'Hosted runner has no owned Aqua console')
    subprocess.run(['/bin/launchctl', 'print', f'gui/{os.getuid()}'], env=ENV, timeout=10,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    def git(*args):
        return subprocess.check_output(['/usr/bin/git', '-C', workspace, *args], env=ENV, timeout=30).decode('utf-8').strip()

    carrier = os.environ['GITHUB_SHA']
    check(re.fullmatch('[0-9a-f]{40}', carrier) and git('rev-parse', 'HEAD') == carrier, 'Carrier mismatch')
    _, candidate = git('rev-list', '--parents', '-n1', carrier).split()
    _, base = git('rev-list', '--parents', '-n1', candidate).split()
    check(base == '8ccde9675e2ed36ff9561047d0c69a0012d4a7aa', 'Wrong comparison base')
    proposed = {WORKFLOW, *(f'.github/qualification/mainfresh/native/{name}' for name in FILES),
                '.github/qualification/mainfresh/browser/probe.py',
                '.github/qualification/mainfresh/contention/test_reader_timing.py',
                '.github/qualification/mainfresh/linux/qualify.sh',
                '.github/qualification/mainfresh/linux/verify.py',
                '.github/qualification/mainfresh/load/observe.js',
                '.github/qualification/mainfresh/load/probe.py',
                '.github/workflows/qual-main-fresh.yml'}
    check(set(git('diff', '--name-only', candidate, carrier).splitlines()) == proposed, 'Carrier adds only the named test files')
    check(git('rev-parse', base + ':web') != git('rev-parse', candidate + ':web'), 'Both inputs resolve to one web tree')
    digests = {name: hashlib.sha256((workspace / name).read_bytes()).hexdigest() for name in sorted(proposed)}
    identities = {}
    for role, commit in [('base', base), ('candidate', candidate)]:
        site = raw / role
        site.mkdir()
        with (site / 'web.tar').open('xb') as stream:
            subprocess.run(['/usr/bin/git', '-C', workspace, 'archive', '--format=tar', commit, 'web/'],
                           stdout=stream, env=ENV, timeout=40, check=True)
        with tarfile.open(site / 'web.tar') as archive:
            check(all((m.isfile() or m.isdir()) and (m.name == 'web' or m.name.startswith('web/'))
                      and '..' not in Path(m.name).parts for m in archive.getmembers()), 'Invalid web archive member')
            archive.extractall(site, filter='data')
        identities[role] = {'commit': commit, 'tree': git('rev-parse', commit + '^{tree}'),
                            'web_tree': git('rev-parse', commit + ':web'),
                            'index_sha256': hashlib.sha256((site / 'web/index.html').read_bytes()).hexdigest()}
    json_out(evidence / 'identity.json', {'carrier': carrier, 'carrier_tree': git('rev-parse', 'HEAD^{tree}'),
                                         'inputs': identities, 'instrument_sha256': digests})
    exe = raw / 'wkmainfresh'
    subprocess.run(['/usr/bin/xcrun', 'clang', '-fobjc-arc', '-mmacosx-version-min=26.0', '-framework', 'Cocoa',
                    '-framework', 'WebKit', '-o', exe, HERE / 'native.m'], env=ENV, timeout=40, check=True)
    results = {}
    for scene in SCENES:
        for role, identity in identities.items():
            label = role + '-' + scene
            run, public = raw / label, evidence / label
            run.mkdir()
            public.mkdir()
            try:
                facts = run_scene(run, raw / role / 'web', exe, identity, scene)
            except Exception as exc:
                facts = {'status': 'inconclusive', 'problem': str(exc), 'custody': False}
            keep = {}
            for name in ('app.jsonl', 'server.jsonl', 'cover.jsonl', 'early.png', 'settled.png'):
                if (run / name).is_file():
                    shutil.copyfile(run / name, public / name)
                    keep[name] = hashlib.sha256((public / name).read_bytes()).hexdigest()
            results[label] = {'commit': identity['commit'], 'scene': scene, 'evidence_sha256': keep, **facts}
            json_out(evidence / 'comparison.json', results)
            print(label, facts['status'], 'text-ms:', facts.get('first_readable_ms'), 'http-ms:', facts.get('history_first_byte_ms'),
                  'whole/after/other:', [facts.get('history_' + k + '_count') for k in ('whole', 'after', 'other')], flush=True)
            check(facts['custody'], 'Native or fixture custody unconfirmed; do not start another scene')
    # #5282 is the historical positive control for native Hide; Settings should distinguish the treatment.
    ok = all(results[f'candidate-{s}']['status'] == 'immediate' and results[f'candidate-{s}']['quiet_one_whole_read']
             and results[f'candidate-{s}']['viewport'] == results[f'base-{s}'].get('viewport') for s in SCENES)
    ok &= all(results[f'base-{s}']['status'] == ('waited-for-history' if s == 'settings' else 'immediate') for s in SCENES)
    return 0 if ok else 1


def interrupted(number, _frame):
    raise SystemExit(128 + number)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, interrupted)
    raise SystemExit(entry())
