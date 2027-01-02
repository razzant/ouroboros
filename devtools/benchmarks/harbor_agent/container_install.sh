#!/usr/bin/env bash
# Install Ouroboros into a task image: as root, once per trial, before the agent's own phase.
#
#   container_install.sh SOURCE VENV WHEEL_CACHE
#
# Its last line is a JSON record of what the image got. Task images differ in age and C library, so each step takes
# what the image already has:
#   * the package manager is asked only for missing tools, and its failure counts only if they are still missing.
#     Debian 11 left support in August 2026 and its security mirror lost the files it still lists (seen 2026-12-29),
#     so old Debian images use the signed archives;
#   * the image's Python must have wheels, a current SQLite and Linux pidfds for safe shutdown. Otherwise uv brings
#     one outside root's home, because the server may run as another user;
#   * packages come as wheels from the lock. Alpine has none for browser control and code parsing: both are optional
#     at run time, so the install goes on without them and the record says what was left out.
# Oldest C library with wheels for the rest: glibc 2.28 (Debian 10, Ubuntu 20.04) or musl 1.2 (Alpine 3.17).
set -euo pipefail

# The image's own Python and package settings are for its task. SWE-bench Pro images keep a pip index that no longer
# answers and a PYTHONPATH into the repository.
for name in $(compgen -e); do
  case $name in PIP_* | UV_* | PYTHON* | VIRTUAL_ENV | CONDA_*) unset "$name" ;; esac
done
export PIP_CONFIG_FILE=/dev/null UV_NO_CONFIG=1

source_dir=$1 venv=$2 wheel_cache=$3
uv_version=0.13.13          # pyproject.toml, [tool.uv] required-version
uv_home=/opt/ouroboros-uv   # only for an image without a usable Python
lock=$source_dir/requirements-runtime.lock
optional='^(playwright|pyee|greenlet|tree-sitter)'
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
cd "$scratch"  # never import from the task's working directory

say() { echo "install: $*"; }
have() { command -v "$1" >/dev/null 2>&1; }

usable_python() {
  "$1" - <<'PY' 2>/dev/null
import ensurepip, os, signal, sqlite3, sys, venv
# Some builds lack pidfds even on recent Linux. Signal 0 checks access without sending a signal.
fd = os.pidfd_open(os.getpid())
signal.pidfd_send_signal(fd, 0)
os.close(fd)
raise SystemExit(not ((3, 10) <= sys.version_info[:2] <= (3, 13) and sqlite3.sqlite_version_info >= (3, 37, 2)))
PY
}

missing=()
have git || missing+=(git)
have curl || missing+=(curl)
[ -e /etc/ssl/certs/ca-certificates.crt ] || [ -e /etc/pki/tls/certs/ca-bundle.crt ] || missing+=(ca-certificates)
usable_python python3 || missing+=(python3)

if [ "${#missing[@]}" -gt 0 ]; then
  say "the image lacks: ${missing[*]}"
  if have apt-get; then
    export DEBIAN_FRONTEND=noninteractive
    tools=(git curl ca-certificates procps python3 python3-venv)
    # An image can contain newer security packages than the final main archive has (e.g. perl-base on
    # bullseye). Use both archives, without rewriting the task's sources or disabling signature verification.
    release=$(. /etc/os-release && echo "${ID:-}/${VERSION_CODENAME:-}")
    apt_options=()
    case "$release" in
      debian/buster | debian/bullseye)
        case "$release" in
          debian/buster) main=archive.debian.org; security=buster/updates ;;
          debian/bullseye) main=deb.debian.org; security=bullseye-security ;;
        esac
        echo "deb http://$main/debian ${release#*/} main" > apt.list
        echo "deb [check-valid-until=no] http://archive.debian.org/debian-security $security main" >> apt.list
        apt_options=(-o "Dir::Etc::sourcelist=$scratch/apt.list" -o Dir::Etc::sourceparts=- -o APT::Get::List-Cleanup=0)
        ;;
    esac
    apt-get "${apt_options[@]}" update || say "apt-get update failed; trying the available lists"
    apt-get "${apt_options[@]}" install -y --no-install-recommends "${tools[@]}" \
      || say "apt-get failed; going on with what the image has"
  elif have apk; then
    apk add --no-cache git curl ca-certificates procps python3 || say "apk failed; going on with what the image has"
  elif have dnf; then
    dnf install -y git curl ca-certificates procps-ng python3 || say "dnf failed; going on with what the image has"
  elif have yum; then
    yum install -y git curl ca-certificates procps python3 || say "yum failed; going on with what the image has"
  else
    say "no known package manager"
  fi
fi
have git || { say "git is required and could not be installed"; exit 1; }

export UV_PYTHON_INSTALL_DIR=$uv_home/python UV_LINK_MODE=copy UV_NO_PROGRESS=1
if [ -d "$wheel_cache" ] && [ -n "$(ls -A "$wheel_cache" 2>/dev/null)" ] || mountpoint -q "$wheel_cache" 2>/dev/null; then
  export UV_CACHE_DIR=$wheel_cache/uv PIP_CACHE_DIR=$wheel_cache   # shared by the trials of one launch
else
  export UV_NO_CACHE=1 PIP_NO_CACHE_DIR=1
fi

if usable_python python3; then
  python3 -m venv "$venv"
  "$venv/bin/python" -m pip install --quiet --disable-pip-version-check "uv==$uv_version"
  uv=$venv/bin/uv
else
  say "no Python 3.10 to 3.13 with a current SQLite and working pidfds; bringing one"
  curl -LsSf "https://astral.sh/uv/$uv_version/install.sh" | env UV_UNMANAGED_INSTALL="$uv_home" sh
  uv=$uv_home/uv
  "$uv" venv --seed --python 3.12 --managed-python "$venv"
  usable_python "$venv/bin/python" || { say "the managed Python also lacks required SQLite or pidfd support"; exit 1; }
fi
python=$venv/bin/python
say "using $("$python" --version) at $("$python" -c 'import sys; print(sys._base_executable)')"

install() { "$uv" pip install --python "$python" --no-deps --compile-bytecode "$@"; }

left_out=()
if ! install -r "$lock"; then
  say "no wheels for every optional package; installing without browser control and code parsing"
  grep -vE "$optional" "$lock" > "$scratch/core.lock"
  install -r "$scratch/core.lock"
  left_out+=(browser code-parsing)
fi
# Run the actual wheel. The server recognises an installer-owned body and never retries pip in the agent
# phase, where PyPI may be unreachable. Keep the same path for the observer and for task hooks.
install "$source_dir"
body=$("$python" -I -c 'from ouroboros.launch_roots import own_folder, packaged_body; assert packaged_body(); print(own_folder())')
mv "$source_dir" "$scratch/build"
ln -s "$body" "$source_dir"

# The server and spawned workers use -E. Ordinary subprocesses (e.g. the boot import test) also need
# isolation, without deleting PYTHONPATH from the environment the image gives to task commands.
cat > "$(dirname "$body")/00_ouroboros.pth" <<'PY'
import os, sys; [sys.path.remove(p) for p in map(os.path.abspath, os.environ.get("PYTHONPATH", "").split(os.pathsep)) if not sys.flags.ignore_environment and p in sys.path]
PY
# The wheel's binary is what media._resolve_ffmpeg finds in an image without ffmpeg.
install imageio-ffmpeg || { say "imageio-ffmpeg failed; video frames fall back to OpenCV"; left_out+=(ffmpeg); }

chmod -R a+rX "$venv" "$source_dir"
[ ! -d "$uv_home" ] || chmod -R a+rX "$uv_home"
"$python" - "${left_out[@]}" <<'PY'
import importlib.metadata, json, platform, sqlite3, sys
print(json.dumps({"ouroboros": importlib.metadata.version("ouroboros"), "python": platform.python_version(),
                  "libc": " ".join(platform.libc_ver()).strip() or "musl", "sqlite": sqlite3.sqlite_version,
                  "left_out": sys.argv[1:]}))
PY
