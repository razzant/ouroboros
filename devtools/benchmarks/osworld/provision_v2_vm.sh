#!/usr/bin/env bash
# Install Ouroboros into an OSWorld 2.1 VM image, as the third and last step.
#
# Boot the release's own AWS image (benchmark_releases/osworld-v2.1.json), then run in that one VM, as root:
#   1. OSWorld-V2/scripts/tools/provision_claude_code_vm.sh
#   2. OSWorld-V2/scripts/tools/provision_codex_vm.sh
#   3. this script:  sudo bash provision_v2_vm.sh <clean clone of this repository at the commit to measure>
# Stop the VM and create one AMI from it: the same image then serves Ouroboros and Codex.
# No key is needed here and none may be left in the image.
set -euo pipefail

SOURCE="${1:?usage: provision_v2_vm.sh <clean clone of the Ouroboros repository>}"
INSTALL=/opt/osworld/ouroboros
RUN_USER=user
DRIVER="/home/${RUN_USER}/.local/bin/qwen-cua-driver"

[[ "$(id -u)" -eq 0 ]] || { echo "Run this script as root in the VM." >&2; exit 1; }
[[ -e "${SOURCE}/.git" ]] || { echo "${SOURCE} is not a Git clone." >&2; exit 1; }
[[ -x "${DRIVER}" ]] || { echo "${DRIVER} is missing: run the official provisioning scripts first." >&2; exit 1; }

as_user() { runuser -u "${RUN_USER}" -- env HOME="/home/${RUN_USER}" PATH="/usr/local/bin:/usr/bin:/bin" "$@"; }
metadata() {
    local token
    token="$(curl -fsS -m 5 -X PUT -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' http://169.254.169.254/latest/api/token)"
    curl -fsS -m 5 -H "X-aws-ec2-metadata-token: ${token}" "http://169.254.169.254/latest/meta-data/$1"
}

apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y ca-certificates curl git python3 python3-venv

[[ ! -e "${INSTALL}" ]] || { echo "Use a fresh image. ${INSTALL} already exists." >&2; exit 1; }
install -d -m 0755 "${INSTALL}"
# A local copy of the input directory could bring ignored settings, keys and the operator's Git configuration.
git clone --no-local --depth 1 "${SOURCE}" "${INSTALL}/src"
git -C "${INSTALL}/src" remote remove origin
chown -R "${RUN_USER}:${RUN_USER}" "${INSTALL}"
as_user python3 -m venv "${INSTALL}/venv"
as_user "${INSTALL}/venv/bin/pip" install --no-cache-dir --upgrade pip
as_user "${INSTALL}/venv/bin/pip" install --no-cache-dir -r "${INSTALL}/src/requirements-runtime.lock"
as_user "${INSTALL}/venv/bin/pip" install --no-cache-dir --no-deps -e "${INSTALL}/src"

# The VM names the image it was booted from: the run compares it with the release's own.
BASE_AMI="$(metadata ami-id)"
printf '{"base_ami": "%s"}\n' "${BASE_AMI}" > "${INSTALL}/image.json"

cd "${INSTALL}/src"
FACTS="$(printf '{"driver": "%s", "codex": "%s"}' "${DRIVER}" "/home/${RUN_USER}/.local/bin/codex" | as_user "${INSTALL}/venv/bin/python" -m devtools.benchmarks.osworld.v2_guest facts)"
echo "${FACTS}"
grep -q '"source_clean": true' <<<"${FACTS}" || { echo "The installed source tree is not clean." >&2; exit 1; }
echo "Provisioning complete. Stop the VM and create one AMI from it."
