# The benchmark's own image with the runtime added under /opt/ouroboros. image.py builds it.
ARG BASE
ARG TOOLCHAIN

FROM ${TOOLCHAIN} AS runtime
ARG UV_VERSION
ENV UV_CACHE_DIR=/tmp/uv \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/ouroboros/venv \
    UV_PYTHON_INSTALL_DIR=/opt/ouroboros/python
COPY source/pyproject.toml source/uv.lock /build/
RUN pip install --no-cache-dir --root-user-action=ignore "uv==${UV_VERSION}" \
    && cd /build \
    && uv python install 3.12 \
    && uv sync --locked --no-dev --no-install-project --managed-python --python 3.12 \
    && rm -rf /tmp/uv

FROM ${BASE}
ARG OWNER=root
RUN command -v git > /dev/null \
    || (apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*)
COPY --from=runtime --chown=${OWNER} /opt/ouroboros /opt/ouroboros
COPY --chown=${OWNER} launch.py /opt/ouroboros/launch.py
COPY --chown=${OWNER} source /opt/ouroboros/repo
RUN chown ${OWNER} /opt/ouroboros \
    && git config --system --add safe.directory /opt/ouroboros/repo \
    && test -z "$(git -C /opt/ouroboros/repo status --porcelain)" \
    && cd /opt/ouroboros/repo \
    && OUROBOROS_DATA_DIR=/tmp/check /opt/ouroboros/venv/bin/python -B -c "import ouroboros.gateway, supervisor.queue" \
    && rm -rf /tmp/check
