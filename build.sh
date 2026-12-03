#!/bin/bash
set -e

# Signing identity: explicit SIGN_IDENTITY, then Developer ID auto-detect, else fail later.
if [ -z "${SIGN_IDENTITY:-}" ]; then
    SIGN_IDENTITY="$(security find-identity -v -p codesigning 2>/dev/null \
        | grep -E '\"Developer ID Application' \
        | head -1 \
        | sed -E 's/^.*\"([^\"]+)\".*$/\1/')"
    if [ -n "${SIGN_IDENTITY:-}" ]; then
        echo "Auto-detected SIGN_IDENTITY from keychain: $SIGN_IDENTITY"
    fi
fi
ENTITLEMENTS="entitlements.plist"
SIGN_MODE="${OUROBOROS_SIGN:-1}"
MANAGED_SOURCE_BRANCH="${OUROBOROS_MANAGED_SOURCE_BRANCH:-ouroboros}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-${TMPDIR:-/tmp}/ouroboros-build-pycache}"
mkdir -p "$PYTHONPYCACHEPREFIX"

APP_PATH="dist/Ouroboros.app"
DMG_NAME="Ouroboros-$(cat VERSION | tr -d '[:space:]').dmg"
DMG_PATH="dist/$DMG_NAME"

echo "=== Building Ouroboros.app ==="

if ! command -v uv >/dev/null 2>&1; then
    echo "ERROR: uv is required for locked dependency installation."
    echo "Install uv 0.12.1: curl -LsSf https://astral.sh/uv/0.12.1/install.sh | sh"
    exit 1
fi

if [ ! -f "python-standalone/bin/python3" ]; then
    echo "ERROR: python-standalone/ not found."
    echo "Run first: bash scripts/download_python_standalone.sh"
    exit 1
fi
# A python-standalone left from an earlier pin would ship again: check it before installing anything.
python-standalone/bin/python3 scripts/check_python_build.py

# Bundle the official notarized Node.js runtime the Claudexor pin names, so node-runtime skills work in
# the packaged app (Homebrew node is code-signing-killed by macOS). Always re-verified: a reused tree's
# node-standalone/ is never trusted. The signing pass below re-signs it under the hardened runtime.
echo "--- Verifying and staging the pinned Node.js runtime ---"
bash scripts/download_node_standalone.sh
export PLAYWRIGHT_NODEJS_PATH="$PWD/node-standalone/bin/node"

if [ ! -f "ripgrep-standalone/bin/rg" ]; then
    echo "--- Downloading bundled ripgrep runtime ---"
    bash scripts/download_ripgrep_standalone.sh
fi

# The pinned Git the app runs only where the Mac has no working Git; always re-verified and proven here.
# The signing pass below signs its Mach-O files like every other one in the bundle.
echo "--- Verifying and staging the pinned Git ---"
python-standalone/bin/python3 scripts/download_git_standalone.py

echo "--- Verifying bundled Betterleaks runtime ---"
python-standalone/bin/python3 -m ouroboros.betterleaks_runtime install \
    --build-output betterleaks-standalone

echo "--- Exporting launcher dependencies ---"
BUILD_REQUIREMENTS="$(mktemp "${TMPDIR:-/tmp}/ouroboros-build-requirements.XXXXXX")"
DESKTOP_REQUIREMENTS="$(mktemp "${TMPDIR:-/tmp}/ouroboros-desktop-requirements.XXXXXX")"
trap 'rm -f "$BUILD_REQUIREMENTS" "$DESKTOP_REQUIREMENTS"' EXIT
uv export --locked --no-dev --extra browser --extra desktop --extra build \
    --no-emit-project --no-hashes --no-annotate --output-file "$BUILD_REQUIREMENTS"

echo "--- Installing agent dependencies into python-standalone ---"
uv pip install --python python-standalone/bin/python3 -q -r requirements-runtime.lock
# The source-launcher handoff cannot import the frozen launcher's private PYZ.
uv export --locked --no-dev --extra desktop \
    --no-emit-project --no-hashes --no-annotate --output-file "$DESKTOP_REQUIREMENTS"
uv pip install --python python-standalone/bin/python3 -q -r "$DESKTOP_REQUIREMENTS"

echo "--- Fetching exact Claudexor runtime seed ---"
python-standalone/bin/python3 scripts/fetch_claudexor_runtime.py --output-dir claudexor-runtime

echo "--- Installing the pinned Chromium for browser tools (bundled into python-standalone) ---"
# The Chrome for Testing headless shell ouroboros/chromium_runtime.py pins, verified and
# unpacked into Playwright's .local-browsers; a full Chromium app bundle would break
# nested-bundle codesign on arm64 runners.
PLAYWRIGHT_BROWSERS_PATH=0 python-standalone/bin/python3 -m ouroboros.chromium_runtime install

echo "--- Skipping bundled WebKit on macOS ---"
# Playwright WebKit contains nested .framework/.xpc bundles and .tbd stubs that
# do not survive PyInstaller's app layout plus hardened-runtime codesigning as a
# simple embedded payload. WebKit remains available through browser.py's managed
# Playwright cache on first engine=webkit use; Chromium stays bundled.

echo "--- Removing stale WebKit, Playwright Chromium, debug-symbol and test payloads from macOS package tree ---"
python3 - <<'PY'
import pathlib
import shutil

root = pathlib.Path("python-standalone")
removed = 0
for local_browsers in root.rglob(".local-browsers"):
    # Browser tools launch only the pinned headless shell; an earlier build's
    # Playwright Chromium in a reused tree is dead weight.
    for stale in (*local_browsers.glob("webkit-*"), *local_browsers.glob("chromium-*"),
                  *local_browsers.glob("chromium_headless_shell-*")):
        if stale.is_dir():
            shutil.rmtree(stale)
        else:
            stale.unlink(missing_ok=True)
        removed += 1
print(f"Removed {removed} stale WebKit/Playwright Chromium payload(s) from python-standalone")

# pyobjc's own test suite: test extensions nothing imports at runtime.
tests = list(root.glob("lib/python*/site-packages/PyObjCTest"))
# Debug symbols are not runtime code, yet their Mach-O companions get sealed
# as nested code and Apple's notary never tickets them, so Gatekeeper rejects
# the whole app (v7.7.0 shipped 142 of them from pyobjc).
dsyms = [path for path in root.rglob("*.dSYM") if path.is_dir()]
for payload in tests + dsyms:
    shutil.rmtree(payload, ignore_errors=True)
print(f"Removed {len(tests)} test package(s) and {len(dsyms)} debug-symbol bundle(s)")
PY

echo "--- Normalizing python-standalone symlinks for PyInstaller ---"
python3 - <<'PY'
import pathlib
import shutil

root = pathlib.Path("python-standalone")
replaced = 0
skipped = 0


def _should_skip_symlink(path: pathlib.Path) -> bool:
    # Preserve any nested app/framework symlinks that third-party payloads may
    # carry. Bundled macOS Playwright WebKit is intentionally excluded earlier.
    parts = path.parts
    return (
        ".local-browsers" in parts
        or any(part.endswith(".app") or part.endswith(".framework") for part in parts)
    )

for path in sorted(root.rglob("*")):
    if not path.is_symlink():
        continue
    if _should_skip_symlink(path):
        skipped += 1
        continue
    target = path.resolve()
    path.unlink()
    if target.is_dir():
        shutil.copytree(target, path)
    else:
        shutil.copy2(target, path)
    replaced += 1

print(
    f"Replaced {replaced} symlinks in python-standalone "
    f"(skipped {skipped} inside bundled browser bundles)"
)
PY

echo "--- Building embedded managed repo bundle ---"
python3 scripts/build_repo_bundle.py --source-branch "$MANAGED_SOURCE_BRANCH"

rm -rf build dist

# PyInstaller freezes the launcher with a venv of the interpreter the app ships, as build_linux.sh
# does, so the frozen launcher and the embedded server run one pinned Python.
BUILD_VENV="build/macos-pyinstaller-venv"
python-standalone/bin/python3 -m venv "$BUILD_VENV"
BUILD_PYTHON="$BUILD_VENV/bin/python"
uv pip install --python "$BUILD_PYTHON" -q -r "$BUILD_REQUIREMENTS"

# Compile before Ouroboros.spec prunes the standalone headers. Both the ABI and
# library must come from the interpreter this entry will host, not build Python.
echo "--- Compiling the macOS source-launcher entry ---"
SHELL_PY_VERSION="$(python-standalone/bin/python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
SHELL_PY_LIB="libpython${SHELL_PY_VERSION}.dylib"
if [ ! -f "python-standalone/include/python${SHELL_PY_VERSION}/Python.h" ]; then
    echo "ERROR: matching standalone Python headers are missing; fetch a fresh python-standalone before building." >&2
    exit 1
fi
mkdir -p build/macos
xcrun clang -std=c11 -Wall -Wextra -Werror -mmacosx-version-min=12.0 \
    -I "python-standalone/include/python${SHELL_PY_VERSION}" \
    packaging/macos/ouroboros_shell.c "python-standalone/lib/$SHELL_PY_LIB" \
    -Wl,-rpath,@executable_path/../Frameworks/python-standalone/lib -o build/macos/ouroboros-shell

echo "--- Running PyInstaller ---"
"$BUILD_PYTHON" -m PyInstaller Ouroboros.spec --clean --noconfirm
python-standalone/bin/python3 scripts/download_git_standalone.py --check "$APP_PATH/Contents/Frameworks/git-standalone"
# The Git source archive (GPLv2) the release publishes beside the DMG: the pinned bytes or a failed build.
GIT_SOURCES_PREVIOUS_TAG="$(git describe --tags --abbrev=0 HEAD^ 2>/dev/null || true)"
python-standalone/bin/python3 scripts/download_git_standalone.py --sources dist --previous-tag="$GIT_SOURCES_PREVIOUS_TAG"

echo "--- Installing the macOS source-launcher entry ---"
cp build/macos/ouroboros-shell "$APP_PATH/Contents/MacOS/ouroboros-shell"
# The standalone executable may be statically linked. Use its explicitly bundled
# library, matching the headers and stdlib, not an incidental top-level dependency.
test -f "$APP_PATH/Contents/Frameworks/python-standalone/lib/$SHELL_PY_LIB"

echo "--- Installing packaged CLI wrappers ---"
CLI_BIN_DIR="$APP_PATH/Contents/Resources/bin"
mkdir -p "$CLI_BIN_DIR"
cp packaging/cli/ouroboros "$CLI_BIN_DIR/ouroboros"
cp packaging/cli/install-ouroboros-cli "$CLI_BIN_DIR/install-ouroboros-cli"
chmod +x "$CLI_BIN_DIR/ouroboros" "$CLI_BIN_DIR/install-ouroboros-cli"

echo "--- Giving every bundled Playwright driver the pinned Node (before signing) ---"
python-standalone/bin/python3 scripts/download_node_standalone.py --replace-playwright "$APP_PATH"

# WA6 (macOS codesign integrity): precompile + seal .pyc instead of deleting them.
# A signed+notarized .app must not write __pycache__/*.pyc into its own bundle at
# runtime — that mutation breaks the codesign seal and triggers AppTranslocation
# ("Reconnecting"). Previously we deleted all bytecode before signing, leaving the
# runtime to regenerate it inside the sealed bundle. Instead, precompile now so the
# .pyc EXIST and get SEALED inside the signature; nothing is left for the runtime to
# write. --invalidation-mode unchecked-hash means a read-only bundle never rewrites
# them (no source-mtime check at import). The env-level PYTHONDONTWRITEBYTECODE guards
# (launcher.py / embedded_python_env) remain as defense-in-depth.
echo "--- Precompiling Python bytecode inside app bundle (sealed before signing) ---"
# Find the bundled embedded interpreter inside the .app so the .pyc magic matches the
# interpreter that runs at launch; fall back to the build-host copy (same standalone build).
APP_EMBEDDED_PY="$(find "$APP_PATH" -type f -path '*/python-standalone/bin/python3' 2>/dev/null | head -1)"
if [ -z "$APP_EMBEDDED_PY" ]; then
    APP_EMBEDDED_PY="$PWD/python-standalone/bin/python3"
fi
echo "Using embedded interpreter for compileall: $APP_EMBEDDED_PY"
# Compile both the bundled stdlib/site-packages (python-standalone) and the ouroboros
# payload trees that PyInstaller copies under Contents/Resources.
COMPILE_TARGETS=()
while IFS= read -r d; do
    [ -n "$d" ] && COMPILE_TARGETS+=("$d")
done < <(find "$APP_PATH" -type d \( -path '*/python-standalone' -o -name ouroboros \) 2>/dev/null)
if [ "${#COMPILE_TARGETS[@]}" -gt 0 ]; then
    # CRITICAL: neutralize the build-time PYTHONDONTWRITEBYTECODE=1 + PYTHONPYCACHEPREFIX
    # (set at the top of this script) for THIS command only — otherwise compileall
    # writes ZERO in-tree .pyc (dont-write-bytecode) or redirects them to the temp
    # prefix, and the seal would seal nothing.
    env -u PYTHONDONTWRITEBYTECODE -u PYTHONPYCACHEPREFIX \
        "$APP_EMBEDDED_PY" -m compileall -q -f --invalidation-mode unchecked-hash "${COMPILE_TARGETS[@]}" || true
    # Python console-script sources under python-standalone/bin are launchers,
    # not importable runtime modules. compileall still descends into that folder
    # (for example bottle.py -> bin/__pycache__/bottle.*.pyc), but macOS treats a
    # nested `bin` directory as code-bearing and codesign then refuses the data
    # bytecode as an unsigned code object. Keep sealed bytecode in stdlib and
    # site-packages, while removing only these non-imported launcher caches.
    find "$APP_PATH" -type d -path '*/python-standalone/bin/__pycache__' \
        -prune -exec rm -rf {} + 2>/dev/null || true
    # Post-condition: the seal is only meaningful if .pyc actually landed in-tree.
    if [ -z "$(find "$APP_PATH" -name '*.pyc' -type f -print -quit 2>/dev/null)" ]; then
        echo "ERROR: precompile produced no in-bundle .pyc — the codesign seal would not cover bytecode." >&2
        exit 1
    fi
else
    echo "WARNING: no compileall targets found inside $APP_PATH (python-standalone / ouroboros)."
fi

echo "--- Pruning stray detritus from app bundle (keeping freshly-built .pyc) ---"
# Only remove dotfile/resource-fork detritus; do NOT delete the sealed .pyc/__pycache__.
find "$APP_PATH" -name '._*' -type f -delete 2>/dev/null || true
find "$APP_PATH" -name '.DS_Store' -type f -delete 2>/dev/null || true
# Strip extended attributes / FinderInfo / resource forks so codesign --strict passes.
xattr -cr "$APP_PATH" 2>/dev/null || true

if [ "$SIGN_MODE" != "0" ]; then
    echo ""
    echo "=== Signing Ouroboros.app ==="

    echo "--- Finding and signing all Mach-O binaries ---"
    find "$APP_PATH" -type f | while read -r f; do
        if file "$f" | grep -q "Mach-O"; then
            codesign -s "$SIGN_IDENTITY" --timestamp --force --options runtime \
                --entitlements "$ENTITLEMENTS" "$f" 2>&1 || true
        fi
    done
    # A failed best-effort nested sign can leave an atomic-replace scratch file.
    # `--deep` treats that stale .cstemp as a missing code object and refuses the
    # bundle, so prune only codesign's own temporary artifacts before the seal.
    find "$APP_PATH" -name '*.cstemp' -type f -delete 2>/dev/null || true
    echo "Signed embedded binaries"

    echo "--- Signing the app bundle ---"
    # PyInstaller places the standalone Python tree under Contents/Frameworks.
    # macOS therefore classifies its sealed .pyc files as nested code objects;
    # outer signing without --deep refuses them as unsigned. Mach-O children
    # already carry their explicit signatures above; deep signing seals the
    # remaining bytecode objects into the final app hierarchy.
    codesign -s "$SIGN_IDENTITY" --timestamp --force --options runtime --deep \
        --entitlements "$ENTITLEMENTS" "$APP_PATH"

    # Only the two final app signatures declare Automation. The recursive
    # pass above must not give that entitlement to libraries or bundled tools.
    APP_ENTITLEMENTS="build/macos/app-entitlements.plist"
    "$BUILD_PYTHON" - "$ENTITLEMENTS" "$APP_ENTITLEMENTS" <<'PY'
import pathlib
import plistlib
import sys

base, app = map(pathlib.Path, sys.argv[1:])
with base.open("rb") as source:
    entitlements = plistlib.load(source)
entitlements["com.apple.security.automation.apple-events"] = True
with app.open("wb") as destination:
    plistlib.dump(entitlements, destination)
PY
    # --deep overwrites the source entry's identifier. Restore it before the outer seal.
    codesign -s "$SIGN_IDENTITY" --timestamp --force --options runtime \
        --identifier com.ouroboros.agent --entitlements "$APP_ENTITLEMENTS" \
        "$APP_PATH/Contents/MacOS/ouroboros-shell"
    codesign -s "$SIGN_IDENTITY" --timestamp --force --options runtime \
        --entitlements "$APP_ENTITLEMENTS" "$APP_PATH"
    SHELL_SIGN_ID="$(codesign -dv "$APP_PATH/Contents/MacOS/ouroboros-shell" 2>&1 | sed -n 's/^Identifier=//p')"
    if [ "$SHELL_SIGN_ID" != "com.ouroboros.agent" ]; then
        echo "ERROR: source entry lost its application signing identity: $SHELL_SIGN_ID" >&2
        exit 1
    fi

    echo "--- Verifying signature ---"
    codesign -dvv "$APP_PATH"
    codesign --verify --strict --deep "$APP_PATH"
    echo "Signature OK"
    echo "--- Verifying signed bundled Git ---"
    python-standalone/bin/python3 scripts/download_git_standalone.py --check "$APP_PATH/Contents/Frameworks/git-standalone"
else
    echo ""
    echo "=== Skipping signing (OUROBOROS_SIGN=0) ==="
fi

# Notarization runs only with signing and complete Apple credentials, and then it
# is fail-closed: a DMG whose app Gatekeeper rejects is not a release (v7.7.0).
NOTARIZE=0
if [ "$SIGN_MODE" != "0" ] \
        && [ -n "${APPLE_ID:-}" ] \
        && [ -n "${APPLE_TEAM_ID:-}" ] \
        && [ -n "${APPLE_APP_SPECIFIC_PASSWORD:-}" ]; then
    NOTARIZE=1
fi

# Submit one file and require Apple's "Accepted" (notarytool can exit 0 on
# "Invalid"); the developer log is printed either way because it lists issues.
notarize() {
    local target="$1" result id status
    echo "--- Notarizing $(basename "$target") (Apple ID: $APPLE_ID) ---"
    result="$(xcrun notarytool submit "$target" \
            --apple-id "$APPLE_ID" \
            --team-id "$APPLE_TEAM_ID" \
            --password "$APPLE_APP_SPECIFIC_PASSWORD" \
            --wait --output-format json)" || true
    echo "$result"
    id="$(printf '%s' "$result" | python3 -c 'import json, sys; print(json.load(sys.stdin).get("id", ""))' 2>/dev/null || true)"
    status="$(printf '%s' "$result" | python3 -c 'import json, sys; print(json.load(sys.stdin).get("status", ""))' 2>/dev/null || true)"
    if [ -n "$id" ]; then
        xcrun notarytool log "$id" \
            --apple-id "$APPLE_ID" \
            --team-id "$APPLE_TEAM_ID" \
            --password "$APPLE_APP_SPECIFIC_PASSWORD" || true
    fi
    if [ "$status" != "Accepted" ]; then
        echo "ERROR: notarization of $target ended with status '${status:-unknown}'." >&2
        exit 1
    fi
}

# A fresh ticket can take a moment to reach Apple's CDN, so retry briefly.
staple() {
    local attempt
    for attempt in 1 2 3; do
        if xcrun stapler staple "$1" && xcrun stapler validate "$1"; then
            return 0
        fi
        if [ "$attempt" -lt 3 ]; then
            echo "WARNING: stapling $1 failed (attempt $attempt/3); retrying."
            sleep 30
        fi
    done
    echo "ERROR: no validated notarization ticket could be stapled to $1." >&2
    exit 1
}

if [ "$NOTARIZE" = "1" ]; then
    echo ""
    echo "=== Notarizing Ouroboros.app ==="
    # The app carries its own ticket so a copy dragged out of the DMG opens
    # offline and on another Mac; the DMG submission below covers the image.
    APP_ZIP="dist/Ouroboros-notarize.zip"
    ditto -c -k --keepParent "$APP_PATH" "$APP_ZIP"
    notarize "$APP_ZIP"
    rm -f "$APP_ZIP"
    staple "$APP_PATH"
fi

echo ""
echo "=== Creating DMG ==="
rm -f "$DMG_PATH"
DMG_STAGE_DIR="dist/dmg-stage"
rm -rf "$DMG_STAGE_DIR"
mkdir -p "$DMG_STAGE_DIR"
ditto "$APP_PATH" "$DMG_STAGE_DIR/Ouroboros.app"
ln -s /Applications "$DMG_STAGE_DIR/Applications"
cp packaging/cli/install-ouroboros-cli-macos.command "$DMG_STAGE_DIR/Install CLI.command"
chmod +x "$DMG_STAGE_DIR/Install CLI.command"
for attempt in 1 2 3; do
    if hdiutil create -volname Ouroboros -srcfolder "$DMG_STAGE_DIR" -ov -format UDZO "$DMG_PATH"; then
        break
    fi
    if [ "$attempt" -eq 3 ]; then
        echo "ERROR: hdiutil create failed after $attempt attempts."
        exit 1
    fi
    echo "WARNING: hdiutil create failed (attempt $attempt/3); waiting for disk image helpers to settle."
    hdiutil detach "/Volumes/Ouroboros" -force >/dev/null 2>&1 || true
    pkill -f diskimages-helper >/dev/null 2>&1 || true
    rm -f "$DMG_PATH"
    sleep 5
done

if [ "$SIGN_MODE" != "0" ]; then
    codesign -s "$SIGN_IDENTITY" --timestamp "$DMG_PATH"
fi

if [ "$NOTARIZE" = "1" ]; then
    echo ""
    echo "=== Notarizing DMG ==="
    notarize "$DMG_PATH"
    staple "$DMG_PATH"
fi

echo ""
echo "=== Done ==="
if [ "$SIGN_MODE" != "0" ]; then
    echo "Signed app: $APP_PATH"
    echo "Signed DMG: $DMG_PATH"
else
    echo "Unsigned app: $APP_PATH"
    echo "Unsigned DMG: $DMG_PATH"
fi
if [ "$NOTARIZE" = "1" ]; then
    echo "(Notarized: the app and the DMG each carry a validated stapled ticket)"
elif [ "$SIGN_MODE" != "0" ]; then
    echo "(Signed but not notarized — set APPLE_ID / APPLE_TEAM_ID / APPLE_APP_SPECIFIC_PASSWORD to enable notarization; macOS 15+ users must choose Open Anyway in System Settings → Privacy & Security)"
else
    echo "(Not signed or notarized — macOS 15+ users must choose Open Anyway in System Settings → Privacy & Security)"
fi
