#!/bin/bash
# Runs inside the Ubuntu QEMU guest as root (cloud-init runcmd). Builds the Linux Ouroboros side of the
# qualification pair from the SAME commit the Windows side runs, then starts qual/side.py as user ouro.
# Inputs come from /etc/qual.env (written by cloud-init): QUAL_REPO_URL, QUAL_SHA, QUAL_SEED_URL.
set -euo pipefail
. /etc/qual.env
log() { echo "[provision $(date -u +%H:%M:%S)] $*" | tee -a /var/log/qual-provision.log; }

log "packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -q >/dev/null
apt-get install -y -q python3-venv git curl >/dev/null

# sshd: product defaults stay (StreamLocalBindUnlink no, AllowStreamLocalForwarding yes); keys only.
cat >/etc/ssh/sshd_config.d/50-qual.conf <<'EOF'
PasswordAuthentication no
KbdInteractiveAuthentication no
PubkeyAuthentication yes
AllowStreamLocalForwarding yes
EOF
systemctl restart ssh || systemctl restart sshd

log "checkout ${QUAL_SHA}"
su - ouro -c "git clone -q '${QUAL_REPO_URL}' ~/ouroboros && cd ~/ouroboros && git checkout -q '${QUAL_SHA}' \
  && git checkout -q -B ouroboros && git config user.name QualHarness && git config user.email qual@e2e.invalid"

log "dependencies (uv, locked)"
su - ouro -c "python3 -m venv ~/bootstrap && ~/bootstrap/bin/pip -q install uv==0.12.1 \
  && cd ~/ouroboros && ~/bootstrap/bin/uv sync -q --locked --group dev --no-install-project --python /usr/bin/python3"

log "harness files"
su - ouro -c "mkdir -p ~/qual && for f in side.py scripts.py; do curl -fsS '${QUAL_SEED_URL}qual/'\$f -o ~/qual/\$f; done"

log "start the Linux side"
su - ouro -c "cd ~/ouroboros && nohup ~/ouroboros/.venv/bin/python ~/qual/side.py --role linux --repo ~/ouroboros \
  --root ~/qroot --ctl-host 0.0.0.0 --ctl-port 8799 >~/side.log 2>&1 &"
log "done"
