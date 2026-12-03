# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for Ouroboros (macOS, Linux, Windows).

Bundles launcher.py as the entry point. The app ships an embedded managed git
bootstrap artifact (``repo.bundle`` + ``repo_bundle_manifest.json``) beside copies
of the repo data trees (web assets, docs, prompts, bundled skills, etc.); the
repository's ``tests`` tree is not among them, because the managed checkout, which
carries ``tests``, comes from ``repo.bundle``. On first run the launcher materializes a
real git repo under ``~/Ouroboros/repo`` from the embedded bundle; the embedded
python-standalone interpreter then runs the agent as a subprocess.
"""

import os
import sys

# PyInstaller imports modules recursively, and the default limit (1000) holds about 115 nested imports.
# The Windows build of 7.9.0 passed that depth (RecursionError during analysis, tag run 40778443901);
# PyInstaller's documented remedy is a higher limit for the spec's own process.
sys.setrecursionlimit(sys.getrecursionlimit() * 5)

block_cipher = None

# ---------------------------------------------------------------------------
# Platform-specific settings
# ---------------------------------------------------------------------------
_is_macos = sys.platform == "darwin"
_is_windows = sys.platform == "win32"
_is_linux = sys.platform == "linux"
_bundle_linux_gtk = _is_linux and os.environ.get('OUROBOROS_BUNDLE_LINUX_GTK', '1') == '1'

if _is_windows:
    _icon = 'assets/icon.ico' if os.path.exists('assets/icon.ico') else None
    _console = False
elif _is_macos:
    _icon = 'assets/icon.icns'
    _console = False
else:
    _icon = None
    _console = False

# ---------------------------------------------------------------------------
# Strip dev-only files from python-standalone before bundling.
# python-build-standalone ships symlinks (lib/pkgconfig, etc.) that break
# PyInstaller's BUNDLE step on macOS.
# ---------------------------------------------------------------------------
import shutil as _shutil
for _sub in ('include', 'share', 'lib/pkgconfig'):
    _p = os.path.join('python-standalone', _sub)
    if os.path.islink(_p):
        os.remove(_p)
    elif os.path.isdir(_p):
        _shutil.rmtree(_p)

# ---------------------------------------------------------------------------
# On Windows, pythonnet/clr_loader ship native DLLs that PyInstaller
# does not collect automatically. Gather them before Analysis.
# ---------------------------------------------------------------------------
from PyInstaller.utils.hooks import collect_all as _collect_all

_extra_datas = []
_extra_binaries = []
_extra_hiddenimports = []

if _bundle_linux_gtk:
    _extra_hiddenimports += ['gi', 'gi.repository.Gtk', 'gi.repository.WebKit2', 'cairo']

# Bundle the official, notarized Node.js runtime (pruned to bin/node[.exe]) so
# skill payloads with runtime=node and the `node --check` preflight work out of
# the box. The build scripts run scripts/download_node_standalone.* before
# PyInstaller; the signing pass re-signs node under the hardened runtime so
# macOS does not code-signing-kill it. The build scripts guarantee its presence
# in CI/release builds; for ad-hoc dev builds we warn-and-continue (rather than
# hard-fail) so a local PyInstaller run without node still produces an app —
# where the reviewed Node pin governs the host, node-runtime skills there wait
# for the pin's Node, which the app's boot prepares (a ~53 MB download); never PATH.
if os.path.isdir('node-standalone'):
    _extra_datas.append(('node-standalone', 'node-standalone'))
else:
    print('WARNING: node-standalone/ not found — bundled node will be absent and '
          'node-runtime skills will wait for the pinned Node the app downloads at boot. Run '
          'scripts/download_node_standalone.sh (or .ps1) before PyInstaller for a release build.')

if os.path.isdir('ripgrep-standalone'):
    _extra_datas.append(('ripgrep-standalone', 'ripgrep-standalone'))
else:
    print('WARNING: ripgrep-standalone/ not found — bundled rg will be absent and '
          'search_code will rely on PATH rg or the Python fallback. Run '
          'scripts/download_ripgrep_standalone.sh (or .ps1) before PyInstaller for a release build.')

# Betterleaks is the one secret-scanning engine for outbound skill publication.
# The package-local installer stages one checksum-pinned platform binary, its
# license, and identity metadata in this normalized layout. Release build
# scripts guarantee it is present; ad-hoc PyInstaller runs remain possible but
# Publish will then report the exact explicit repair command instead of
# downloading at runtime.
if os.path.isdir('betterleaks-standalone'):
    _extra_datas.append(('betterleaks-standalone', 'betterleaks-standalone'))
else:
    print('WARNING: betterleaks-standalone/ not found — packaged skill publication '
          'will report scanner_missing. Run python -m '
          'ouroboros.betterleaks_runtime install --build-output '
          'betterleaks-standalone before PyInstaller for a release build.')

# Seed the exact reviewed Claudexor engine closure. The archive stays compressed
# inside the app and is extracted into Ouroboros's writable data plane on first
# delegated use; Node remains a separate host-owned bundled runtime.
if os.path.isdir('claudexor-runtime'):
    _extra_datas.append(('claudexor-runtime', 'claudexor-runtime'))
else:
    print('WARNING: claudexor-runtime/ not found — managed Claudexor installation '
          'will download the exact pinned archive on first use. Release builds run '
          'scripts/fetch_claudexor_runtime.py before PyInstaller and must bundle it.')

if _is_windows:
    for _pkg in ('pythonnet', 'clr_loader'):
        try:
            _d, _b, _h = _collect_all(_pkg)
            _extra_datas += _d
            _extra_binaries += _b
            _extra_hiddenimports += _h
        except Exception:
            pass

# tree-sitter-language-pack ships native grammar binaries (.so/.dylib/.pyd) +
# data that PyInstaller does not collect automatically. Bundle them on every
# platform so polyglot code intelligence (query_code / inventory symbols for
# Go/Rust/Java/Ruby/C/... and JS/TS) works out of the box (WS3, v6.33.0). For
# ad-hoc dev builds we warn-and-continue: structural extraction then degrades
# VISIBLY (structural_unavailable:<lang>) rather than silently regex-guessing.
for _pkg in ('tree_sitter', 'tree_sitter_language_pack'):
    try:
        _d, _b, _h = _collect_all(_pkg)
        _extra_datas += _d
        _extra_binaries += _b
        _extra_hiddenimports += _h
    except Exception as _exc:
        print(f'WARNING: could not collect {_pkg} for bundling ({_exc}); polyglot '
              'structural extraction will degrade visibly unless the dep is importable at runtime.')


def _analysis_on_a_deep_stack(*args, **kwargs):
    """Run PyInstaller's Analysis on a thread whose 128 MiB stack fits the recursion limit raised above.

    The analysis recurses once per nested import. On Windows the main thread's C stack ran out before that limit at
    7.11.0's import depth: the tag build ended right after hook-uvicorn with 0xC00000FD (stack overflow) and no
    Python error. On a thread with room for the raised limit a still deeper graph ends as a RecursionError again.
    CPython on Windows takes a thread stack below 256 MiB only (`THREAD_MAX_STACKSIZE` is an exclusive bound), and it
    commits the whole stack, so 128 MiB: about 26 KiB for each of the 5000 frames the limit allows.
    """
    import threading

    box = {}

    def run():
        try:
            box["analysis"] = Analysis(*args, **kwargs)
        except BaseException as exc:  # handed back to the spec's own thread below
            box["error"] = exc

    previous = threading.stack_size(128 * 1024 * 1024)
    try:
        worker = threading.Thread(target=run, name="pyinstaller-analysis")
        worker.start()
    finally:
        threading.stack_size(previous)
    worker.join()
    if "error" in box:
        raise box["error"]
    return box["analysis"]


a = (_analysis_on_a_deep_stack if _is_windows else Analysis)(
    ['launcher.py'],
    pathex=[],
    binaries=_extra_binaries,
    datas=[
        ('VERSION', '.'),
        ('repo.bundle', '.'),
        ('repo_bundle_manifest.json', '.'),
        ('.gitignore', '.'),
        ('BIBLE.md', '.'),
        ('README.md', '.'),
        ('requirements-runtime.lock', '.'),
        ('uv.lock', '.'),
        ('pyproject.toml', '.'),
        ('Makefile', '.'),
        ('server.py', '.'),
        ('ouroboros', 'ouroboros'),
        ('supervisor', 'supervisor'),
        ('prompts', 'prompts'),
        ('web', 'web'),
        ('docs', 'docs'),
        ('assets', 'assets'),
        ('skills', 'skills'),
        ('python-standalone', 'python-standalone'),
    ] + _extra_datas,
    hiddenimports=[
        'webview',
        'ouroboros.config',
    ] + _extra_hiddenimports,
    hookspath=['packaging/appimage/hooks'] if _bundle_linux_gtk else [],
    hooksconfig={'gi': {'module-versions': {'Gtk': '3.0', 'WebKit2': '4.1', 'Soup': '3.0'}}}
        if _bundle_linux_gtk else {},
    runtime_hooks=['scripts/pyi_rth_pythonnet.py'] if _is_windows else [],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

# --- Chrome for Testing payload, collected verbatim on macOS ---
# The pinned Chrome for Testing shell (ouroboros/chromium_runtime.py) ships stub dylibs
# (libEGL.dylib, libGLESv2.dylib) without Mach-O header padding, so PyInstaller's @rpath
# install-name rewrite of every collected Mach-O cannot fit ("larger updated load commands do
# not fit") and the macOS build stops. The shell is launched by path and loads its libraries
# from its own folder, so it needs no rewrite: move its entries to data, copied byte for byte.
# build.sh still signs every Mach-O in the bundle before the outer seal.
if _is_macos:
    _cft_entries = [entry for entry in a.binaries
                    if '/.local-browsers/ouroboros-cft-' in '/' + entry[0].replace(os.sep, '/')]
    if _cft_entries:
        a.binaries = [entry for entry in a.binaries if entry not in _cft_entries]
        a.datas = a.datas + [(dest, src, 'DATA') for dest, src, _typecode in _cft_entries]
# --- end Chrome for Testing payload ---

# --- Bundled Git, collected verbatim on every platform ---
# scripts/download_git_standalone.py stages the pinned MinGit/dugite-native Git as git-standalone/; the app runs it
# only where the computer has no working Git (ouroboros/git_selection.py). Added after Analysis as data, byte for
# byte: PyInstaller neither rewrites nor re-signs its programs nor gathers this builder's libraries for them (they
# use the host's own), and its relative links stay links. build.sh still signs every Mach-O in the bundle.
if os.path.isdir('git-standalone'):
    _git_paths = [os.path.join(_dir, _name) for _dir, _subdirs, _names in os.walk('git-standalone') for _name in _names]
    a.datas = a.datas + [(_path, os.readlink(_path), 'SYMLINK') if os.path.islink(_path)
                         else (_path, os.path.abspath(_path), 'DATA') for _path in _git_paths]
else:
    print('WARNING: git-standalone/ not found — where the computer has no Git, the app will only say how to '
          'install it. Run scripts/download_git_standalone.py before PyInstaller for a release build.')
# --- end bundled Git ---

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='Ouroboros',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=_console,
    disable_windowed_traceback=False,
    icon=_icon,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='Ouroboros',
)

# macOS application bundle (skipped on Linux/Windows)
if _is_macos:
    app = BUNDLE(
        coll,
        name='Ouroboros.app',
        icon='assets/icon.icns',
        bundle_identifier='com.ouroboros.agent',
        info_plist={
            'CFBundleShortVersionString': open('VERSION').read().strip(),
            'CFBundleVersion': open('VERSION').read().strip(),
            'NSHighResolutionCapable': True,
            'NSMicrophoneUsageDescription': 'Ouroboros uses your microphone for dictation and voice when you start them.',
            'NSCameraUsageDescription': 'Ouroboros uses your camera when you turn it on during a live call.',
            'NSAppleEventsUsageDescription': (
                'Ouroboros uses Automation for actions you request in other apps, such as bringing an app to the front.'
            ),
            # WebKit refuses webkitSpeechRecognition (Browser speech) in an app without this string.
            'NSSpeechRecognitionUsageDescription': 'Ouroboros uses speech recognition when you dictate with Browser speech.',
            'LSMinimumSystemVersion': '12.0',
        },
    )
