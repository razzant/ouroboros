#!/usr/bin/env bash
set -euo pipefail

source_sha="${1:?missing Ouroboros source commit}"
source_url="${2:?missing Ouroboros source URL}"
[[ "$source_sha" =~ ^[0-9a-f]{40}$ ]]
[[ "$source_url" =~ ^https://github\.com/[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+$ ]]

root=/opt/harness
repo="$root/ouroboros"
build_tmp="$(mktemp -d)"
trap 'rm -rf "$build_tmp"' EXIT
export GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null
export PYTHONDONTWRITEBYTECODE=1

# Fetch into disposable build space. The runtime receives only the selected
# commit's tracked files, with no remote, refs to upstream history, or entry artifacts.
git init -q "$build_tmp/source"
git -C "$build_tmp/source" fetch -q --depth 1 "$source_url" "$source_sha"
test "$(git -C "$build_tmp/source" rev-parse FETCH_HEAD)" = "$source_sha"
mkdir "$repo"
git -C "$build_tmp/source" archive FETCH_HEAD | tar -x -C "$repo"
test -f "$repo/devtools/benchmarks/ple/serve.py"
# The trial compiles its settings and reads its server back with the shared profile module.
test -f "$repo/devtools/benchmarks/common/run_profile.py"
printf '%s\n' "$source_sha" > "$root/submitted-source-sha"

# The runtime attests a Git HEAD during startup. Use a synthetic root commit
# for this immutable installation. The submitted source SHA lives separately.
git -C "$repo" init -q -b ouroboros
git -C "$repo" add -f -- .
tree="$(git -C "$repo" write-tree)"
runtime_sha="$(
    export GIT_AUTHOR_NAME='PLE build' GIT_AUTHOR_EMAIL='build@ple.invalid'
    export GIT_COMMITTER_NAME="$GIT_AUTHOR_NAME" GIT_COMMITTER_EMAIL="$GIT_AUTHOR_EMAIL"
    export GIT_AUTHOR_DATE='2000-01-01T00:00:00Z'
    export GIT_COMMITTER_DATE="$GIT_AUTHOR_DATE"
    printf 'PLE source snapshot %s\n' "$source_sha" | git -C "$repo" commit-tree "$tree"
)"
git -C "$repo" update-ref refs/heads/ouroboros "$runtime_sha"
cp "$repo/devtools/benchmarks/ple/deployment.json" "$root/deployment.json"

cd "$repo"
# The kit's uv can be older than the version required by this source snapshot.
# Bootstrap exactly that source pin at build time, not at task startup.
uv_requirement="$(python3 -c 'import tomllib; print("uv" + tomllib.load(open("pyproject.toml", "rb"))["tool"]["uv"]["required-version"])')"
UV_PROJECT_ENVIRONMENT="$root/venv" uv tool run --from "$uv_requirement" uv sync --locked --no-dev --no-install-project --extra browser --python 3.12

# Node alone, with the body's reviewed version and digest, is installed at
# build time. No engine or account setup runs during build or serve.
OUROBOROS_APP_ROOT="$root" OUROBOROS_REPO_DIR="$repo" \
    OUROBOROS_DATA_DIR="$root/node-build" OUROBOROS_SETTINGS_PATH="$root/node-build/settings.json" \
    "$root/venv/bin/python" -c '
from ouroboros.claudexor_runtime import get_runtime_manager
print(get_runtime_manager().reviewed_node(allow_install=True))
' > "$root/pinned-node-path"
test -x "$(cat "$root/pinned-node-path")"
rm -rf "$root/node-build/state/cx/cache"
