#!/bin/bash
# Guest image build: runs once as root inside the Ubuntu cloud image on the Linux runner, from that job's cloud-init
# seed. Everything slow happens here: packages, a clone of the pinned product commit, its locked uv environment and
# byte-compilation. The Windows job only boots the result and starts qual-side.service.
# Inputs: /etc/qual.env (QUAL_REPO_URL, QUAL_SHA), /opt/qual/{side.py,scripts.py,keyflow.py,qual-side.service}.
set -euo pipefail
. /etc/qual.env
log() { echo "[qual-build $(date -u +%H:%M:%S)] $*"; }

log "packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -q >/dev/null
apt-get install -y -q python3-venv git curl >/dev/null

log "sshd: keys only; product defaults stay (AllowStreamLocalForwarding yes, StreamLocalBindUnlink no)"
cat >/etc/ssh/sshd_config.d/50-qual.conf <<'CONF'
PasswordAuthentication no
KbdInteractiveAuthentication no
PubkeyAuthentication yes
AllowStreamLocalForwarding yes
CONF

log "clone ${QUAL_SHA}"
su - ouro -c "git clone -q '${QUAL_REPO_URL}' ~/ouroboros && cd ~/ouroboros && git checkout -q '${QUAL_SHA}' \
  && git checkout -q -B ouroboros && git config user.name QualHarness && git config user.email qual@e2e.invalid"
test "$(su - ouro -c 'git -C ~/ouroboros rev-parse HEAD')" = "${QUAL_SHA}"

log "dependencies (uv 0.13.13, locked)"
su - ouro -c "python3 -m venv ~/bootstrap && ~/bootstrap/bin/pip -q install uv==0.13.13 \
  && cd ~/ouroboros && ~/bootstrap/bin/uv sync -q --locked --group dev --no-install-project --python /usr/bin/python3"

log "byte-compile (an emulated CPU later imports instead of compiling)"
su - ouro -c "cd ~/ouroboros && .venv/bin/python -m compileall -q -j 0 . .venv/lib >/dev/null 2>&1 || true"

log "harness files and the side unit (started by the boot seed, never enabled)"
install -d -o ouro -g ouro /home/ouro/qual
install -o ouro -g ouro -m 0644 /opt/qual/side.py /opt/qual/scripts.py /opt/qual/keyflow.py /home/ouro/qual/
install -m 0644 /opt/qual/qual-side.service /etc/systemd/system/qual-side.service
systemctl daemon-reload

log "import check of the stand the side uses"
su - ouro -c "cd ~/ouroboros && OUROBOROS_E2E_DEEP=mock .venv/bin/python -c 'import tests.system_e2e.harness'"

log "shrink: apt caches, host keys (the boot seed installs its own), free blocks"
apt-get clean
rm -f /etc/ssh/ssh_host_*
fstrim -av >/dev/null 2>&1 || true
log "QUAL-BUILD-OK ${QUAL_SHA}"
