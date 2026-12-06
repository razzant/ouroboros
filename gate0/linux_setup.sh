# Gate 0: provision the Linux peer inside WSL.
# probe_windows.py sends this file on stdin to `wsl.exe -u root -e bash -s`, normalised to LF,
# with two variables prepended:
#   GATE0_PUBKEY    public half of the ed25519 key generated on the Windows side
#   GATE0_DOOR_B64  base64 of linux_door.py
# A failing step exits with its own code, so the report shows where provisioning stopped.
set -u
export DEBIAN_FRONTEND=noninteractive NEEDRESTART_SUSPEND=1
step() { echo "== $(date -u +%H:%M:%S) $*"; }

step "apt-get install openssh-server python3 curl (procps for pgrep)"
# Without systemd (WSL1) the package would start sshd on port 22 through invoke-rc.d, and a failed
# start fails the install. policy-rc.d answering 101 skips that start; our sshd starts later.
printf '#!/bin/sh\nexit 101\n' > /usr/sbin/policy-rc.d
chmod 755 /usr/sbin/policy-rc.d
apt-get update -q || { sleep 5; apt-get update -q; } || exit 10
apt-get install -y -q --no-install-recommends openssh-server python3 curl procps || exit 11
rm -f /usr/sbin/policy-rc.d

step "stop any sshd the package started; only ours on 127.0.0.1:2222 may run"
systemctl disable --now ssh.socket ssh.service >/dev/null 2>&1 || true
service ssh stop >/dev/null 2>&1 || true
pkill -x sshd || true

step "user peer, key login only"
id peer >/dev/null 2>&1 || useradd -m -s /bin/bash peer || exit 12
# '*' = no password, but not a "locked" account ('!'), which sshd would refuse with UsePAM=no.
usermod -p '*' peer || exit 13
install -d -m 700 -o peer -g peer /home/peer/.ssh
printf '%s\n' "$GATE0_PUBKEY" > /home/peer/.ssh/authorized_keys
chown peer:peer /home/peer/.ssh/authorized_keys
chmod 600 /home/peer/.ssh/authorized_keys

step "sshd on 127.0.0.1:2222; AllowStreamLocalForwarding and StreamLocalBindUnlink stay at the defaults"
ssh-keygen -A || exit 14
mkdir -p -m 0755 /run/sshd
conf='Port 2222
ListenAddress 127.0.0.1
PasswordAuthentication no
LogLevel DEBUG1'
if grep -qE '^[[:space:]]*Include[[:space:]]+/etc/ssh/sshd_config\.d/\*\.conf' /etc/ssh/sshd_config; then
  printf '%s\n' "$conf" > /etc/ssh/sshd_config.d/00-gate0.conf
else
  printf '\n# gate0\n%s\n' "$conf" >> /etc/ssh/sshd_config
fi
/usr/sbin/sshd -t || exit 15

step "door script"
install -d -m 755 /opt/gate0
printf '%s' "$GATE0_DOOR_B64" | base64 -d > /opt/gate0/linux_door.py || exit 16
chmod 644 /opt/gate0/linux_door.py
rm -rf /tmp/obgate   # the door recreates it as peer, mode 0700
step "done"
