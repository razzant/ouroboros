# Gate 1: provision the Linux opener inside WSL1 (shares the Windows loopback; port 22 there is the
# Windows OpenSSH Server, so no Linux sshd runs).
# probe_gate1.py sends this file on stdin to `wsl.exe -u root -e bash -s`, normalised to LF, with these
# variables prepended:
#   GATE1_WSL_TOOL_B64 GATE1_STREAM_DOOR_B64 GATE1_STREAM_CLIENT_B64 GATE1_MAKE_CERT_B64   base64 of the tools
#   GATE1_PIP_PINS   space-separated requirement pins for the P10 venv (product lock versions)
# It creates the user `opener` with its own ed25519 key (generated here, as opener) and prints only:
#   GATE1_WSL_PUB=<public key line>     GATE1_VENV=ok|failed     GATE1_VERSIONS=<json>
# A failing step exits with its own code, so the report shows where provisioning stopped.
set -u
export DEBIAN_FRONTEND=noninteractive NEEDRESTART_SUSPEND=1
step() { echo "== $(date -u +%H:%M:%S) $*"; }

step "apt-get install openssh-client python3 python3-venv curl procps"
apt-get update -q || { sleep 5; apt-get update -q; } || exit 10
apt-get install -y -q --no-install-recommends openssh-client python3 python3-venv curl procps ca-certificates \
  || { sleep 5; apt-get install -y -q --no-install-recommends openssh-client python3 python3-venv curl procps \
       ca-certificates; } || exit 11

step "no Linux sshd: 127.0.0.1:22 belongs to the Windows OpenSSH Server"
pkill -x sshd || true

step "user opener and its key (generated here; only the public half is printed)"
id opener >/dev/null 2>&1 || useradd -m -s /bin/bash opener || exit 12
install -d -m 700 -o opener -g opener /home/opener/.ssh
rm -f /home/opener/.ssh/id_gate1 /home/opener/.ssh/id_gate1.pub
su -s /bin/sh opener -c "ssh-keygen -q -t ed25519 -N '' -C gate1-opener -f /home/opener/.ssh/id_gate1" || exit 13
printf 'GATE1_WSL_PUB=%s\n' "$(cat /home/opener/.ssh/id_gate1.pub)"

step "tools in /opt/gate1 (read-only for opener), scratch /tmp/gate1 (0700, opener)"
install -d -m 755 /opt/gate1
printf '%s' "$GATE1_WSL_TOOL_B64" | base64 -d > /opt/gate1/wsl_tool.py || exit 14
printf '%s' "$GATE1_STREAM_DOOR_B64" | base64 -d > /opt/gate1/stream_door.py || exit 14
printf '%s' "$GATE1_STREAM_CLIENT_B64" | base64 -d > /opt/gate1/stream_client.py || exit 14
printf '%s' "$GATE1_MAKE_CERT_B64" | base64 -d > /opt/gate1/make_cert.py || exit 14
chmod 644 /opt/gate1/*.py
rm -rf /tmp/gate1
install -d -m 700 -o opener -g opener /tmp/gate1

step "P10 venv with the product's pinned HTTP stack (wheels only); failure is reported, not fatal"
venv_ok=failed
if python3 -m venv /opt/gate1/venv; then
  printf '%s\n' $GATE1_PIP_PINS > /opt/gate1/requirements.txt
  for attempt in 1 2 3; do
    if /opt/gate1/venv/bin/python -m pip install -q --disable-pip-version-check --only-binary=:all: \
         -r /opt/gate1/requirements.txt; then
      venv_ok=ok
      break
    fi
    sleep 5
  done
fi
chmod -R a+rX /opt/gate1
printf 'GATE1_VENV=%s\n' "$venv_ok"

step "versions"
vers=$(/opt/gate1/venv/bin/python - <<'EOF' 2>/dev/null
import json, ssl, sys
out = {"python": sys.version.split()[0], "openssl": ssl.OPENSSL_VERSION}
for name in ("uvicorn", "httpx", "httpcore", "h11", "anyio", "httptools", "uvloop", "cryptography"):
    try:
        out[name] = __import__(name).__version__
    except Exception as e:
        out[name] = "missing: " + type(e).__name__
print(json.dumps(out))
EOF
)
[ -n "$vers" ] || vers='{}'
printf 'GATE1_VERSIONS=%s\n' "$vers"
printf 'GATE1_SSH_VERSION=%s\n' "$(ssh -V 2>&1)"
printf 'GATE1_KERNEL=%s\n' "$(uname -r)"
step "done"
