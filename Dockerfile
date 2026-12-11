# Ouroboros — Docker images for the web UI runtime
# Usage (recipes: packaging/docker/compose.yaml, explained in docs/DEPLOYMENT.md):
#   docker build -t ouroboros-web .
#   docker compose -f packaging/docker/compose.yaml --profile image up
#   docker build --target managed --build-context ouroboros-seed=<seed dir> -t ouroboros-managed .
# The RUN --mount caches and --build-context need BuildKit, Docker's default builder.

FROM ghcr.io/astral-sh/uv:0.13.13 AS uv

# CPython 3.12.15 and SQLite 3.53.1 from python-build-standalone 20261009:
# the same install_only_stripped assets as scripts/download_python_standalone.sh.
# Debian's python:*-slim images lag on SQLite. This build links only glibc
# (floor 2.17); OpenSSL and SQLite are inside it.
FROM debian:trixie-slim AS python-standalone
ARG TARGETARCH
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && case "${TARGETARCH}" in \
         amd64) PLATFORM="x86_64-unknown-linux-gnu"; SHA256="ffa8f85f1b56e88b687f08d743d817015524b86a9365fd921243132b80f1a36d" ;; \
         arm64) PLATFORM="aarch64-unknown-linux-gnu"; SHA256="2e1ba0e7f22e01c534caebf7f09e7820322bc0d055271d3434af671e8400f96f" ;; \
         *) echo "unsupported architecture: ${TARGETARCH}" >&2; exit 1 ;; \
       esac \
    && FILENAME="cpython-3.12.15+20261009-${PLATFORM}-install_only_stripped.tar.gz" \
    && curl -fsSL "https://github.com/astral-sh/python-build-standalone/releases/download/20261009/${FILENAME}" -o /tmp/python.tar.gz \
    && echo "${SHA256}  /tmp/python.tar.gz" | sha256sum -c - \
    && mkdir -p /opt/python-standalone \
    && tar -xzf /tmp/python.tar.gz -C /opt/python-standalone --strip-components=1 \
    && rm /tmp/python.tar.gz \
    && /opt/python-standalone/bin/python3 -c "import sqlite3,sys; version=sys.version.split()[0]; sqlite=tuple(int(part) for part in sqlite3.sqlite_version.split('.')); assert version=='3.12.15', version; assert sqlite>=(3, 51, 3), sqlite3.sqlite_version"

# The pinned official Node (ouroboros/claudexor_runtime_pin.json, size/SHA-256 checked) for the build's
# Playwright CLI, SDK copy and the runtime resolver's standard bundled layout.
FROM python-standalone AS node-standalone
WORKDIR /opt/node-pin
COPY ouroboros/claudexor_runtime_pin.json ./ouroboros/
COPY scripts/download_node_standalone.py ./scripts/
RUN URL="$(/opt/python-standalone/bin/python3 scripts/download_node_standalone.py --url)" \
    && curl -fsSL "$URL" -o "/tmp/${URL##*/}" \
    && /opt/python-standalone/bin/python3 scripts/download_node_standalone.py \
        --destination /opt/node-standalone --archive "/tmp/${URL##*/}" \
    && rm "/tmp/${URL##*/}"

# The browser tools' Chromium: the Chrome for Testing headless shell that
# ouroboros/chromium_runtime.py pins, fetched here and verified and unpacked by that
# module. The stage reads only the pin and its verifier, so releases reuse it.
FROM python-standalone AS chromium
WORKDIR /opt/chromium-pin
COPY ouroboros/__init__.py ouroboros/version.py ouroboros/verified_download.py ouroboros/chromium_runtime.py ./ouroboros/
RUN URL="$(/opt/python-standalone/bin/python3 -m ouroboros.chromium_runtime url)" \
    && curl -fsSL "$URL" -o /tmp/chromium.zip \
    && /opt/python-standalone/bin/python3 -m ouroboros.chromium_runtime install \
        --browsers-path /ms-playwright --archive /tmp/chromium.zip \
    && rm /tmp/chromium.zip

FROM debian:trixie-slim AS runtime

COPY --from=uv /uv /uvx /bin/
COPY --from=python-standalone /opt/python-standalone /opt/python-standalone
COPY --from=node-standalone /opt/node-standalone /opt/node-standalone

# Browsers first, dependencies second, sources last: every release rewrites
# pyproject.toml/uv.lock, so anything below the lock copy is rebuilt per
# release while the apt packages and the WebKit/Chromium layers above it
# are reused. The Playwright pin must equal the locked version so the
# downloaded WebKit revision matches the venv's driver
# (tests/test_build_scripts.py::TestDockerfile). The installer runs from an
# ephemeral uvx tool environment, so the image carries one Playwright: the
# venv's. Browsers live in a shared path the runtime honors as-is
# (ouroboros/tools/browser.py) — not inside the package tree, which the
# per-release dependency layer would rebuild. Chromium is only the pinned
# headless shell, whose sandbox cannot start for this image's root user:
# browser tools refuse Chromium until an administrator chooses a non-root,
# sandbox-capable run or OUROBOROS_CHROMIUM_SANDBOX=off (docs/DEPLOYMENT.md).
ARG PLAYWRIGHT_VERSION=1.62.0
ENV PATH="/opt/python-standalone/bin:${PATH}" \
    LANG=C.UTF-8 \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1

# System dependencies: what the python:3.10-slim base used to carry (CA
# certificates for HTTPS and git, netbase, tzdata), git for the agent's own
# history and updates, plus every Chromium/WebKit native library from
# Playwright's authoritative list.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    --mount=type=bind,from=node-standalone,source=/opt/node-standalone,target=/opt/node-standalone \
    apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl git netbase tzdata \
    && export PLAYWRIGHT_NODEJS_PATH=/opt/node-standalone/bin/node \
    && uvx --from "playwright==${PLAYWRIGHT_VERSION}" playwright install-deps chromium webkit \
    && uvx --from "playwright==${PLAYWRIGHT_VERSION}" playwright install webkit
COPY --from=chromium /ms-playwright/ /ms-playwright/

# Working directory
ENV APP_HOME=/app \
    PATH="/app/.venv/bin:$PATH"
WORKDIR ${APP_HOME}

# Resolve only from the reviewed lock; the project itself is installed after
# the source copy so source edits reuse this layer.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --python /opt/python-standalone/bin/python3 --no-dev --extra browser --no-install-project

# Copy application. The immutable venv's Playwright driver gets the pinned Node bytes and LICENSE.node; the managed
# target's runtime venv (/ouroboros/body/venv-<minor>) selects a managed copy seeded from /opt/node-standalone at boot.
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,from=node-standalone,source=/opt/node-standalone,target=/opt/node-standalone \
    uv sync --locked --python /opt/python-standalone/bin/python3 --no-dev --extra browser --no-editable \
    && python scripts/download_node_standalone.py --replace-playwright /app/.venv --node /opt/node-standalone/bin/node

# Default environment
ENV OUROBOROS_SERVER_HOST=0.0.0.0 \
    OUROBOROS_SERVER_PORT=8765 \
    OUROBOROS_FILE_BROWSER_DEFAULT=${APP_HOME}

EXPOSE 8765

ENTRYPOINT ["python", "server.py"]

# Optional persistent managed body: this image only hosts the common launcher. A
# released seed (repo.bundle + repo_bundle_manifest.json from
# scripts/build_repo_bundle.py) bootstraps the body checkout and its runtime venv
# on volumes, so Update, self-modification and dependencies survive recreation.
FROM runtime AS managed
ENV OUROBOROS_APP_ROOT=/ouroboros \
    OUROBOROS_REPO_DIR=/ouroboros/body/repo \
    OUROBOROS_DATA_DIR=/ouroboros/data \
    OUROBOROS_PID_FILE=/ouroboros/data/ouroboros.pid \
    OUROBOROS_SUBAGENT_PROJECTS_ROOT=/ouroboros/work/projects \
    OUROBOROS_SUBAGENT_WORKTREE_ROOT=/ouroboros/work/subagent_worktrees \
    OUROBOROS_DELIVERABLES_ROOT=/ouroboros/work/Deliverables \
    OUROBOROS_FILE_BROWSER_DEFAULT=/ouroboros/work \
    HOME=/ouroboros/home
COPY --from=ouroboros-seed repo.bundle repo_bundle_manifest.json /opt/ouroboros/seed/
# The seed must carry complete history (first boot clones it; Update and rollback
# walk it); its VERSION is the manifest's. Integrity is re-proved at every boot.
RUN python -c "import json, pathlib; seed = pathlib.Path('/opt/ouroboros/seed'); (seed / 'VERSION').write_text(json.loads((seed / 'repo_bundle_manifest.json').read_text())['app_version'] + '\\n')" \
    && git init -q /tmp/seed-check && git -C /tmp/seed-check bundle verify /opt/ouroboros/seed/repo.bundle \
    && rm -rf /tmp/seed-check
# The runtime venv is named for this image's Python minor: a volume prepared by an image with another
# Python keeps that venv untouched beside the new one (docs/DEPLOYMENT.md).
ENTRYPOINT ["python", "/app/launcher.py", "--no-ui", "--seed-bundle", "/opt/ouroboros/seed", "--runtime-venv", "/ouroboros/body/venv-3.12"]
CMD ["--launch-intent", "automatic"]

# The ordinary immutable image stays the default target.
FROM runtime
