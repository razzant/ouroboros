#!/usr/bin/env python3
"""Windows runner: keys, SSH alias and the NoCloud seed for the Linux QEMU guest.

- a fresh ed25519 user key for the Windows side (no passphrase; synthetic, deleted with the runner);
- a fresh ed25519 HOST key for the guest, so the Windows known_hosts is exact before the first login
  (StrictHostKeyChecking=yes stays on, as in the product);
- ``%USERPROFILE%\\.ssh\\config`` alias ``qualpeer`` -> 127.0.0.1:2222 (QEMU user-net hostfwd);
- ``seed/`` served over HTTP to the guest as the NoCloud datasource: meta-data, user-data, harness files.
No secret of the repository or the runner is written anywhere.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess

SSH_KEYGEN = pathlib.Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "OpenSSH" / "ssh-keygen.exe"
HERE = pathlib.Path(__file__).resolve().parent


def keygen(path: pathlib.Path, comment: str) -> tuple[str, str]:
    for p in (path, path.with_suffix(".pub")):
        p.unlink(missing_ok=True)
    subprocess.run([str(SSH_KEYGEN), "-q", "-t", "ed25519", "-N", "", "-C", comment, "-f", str(path)], check=True)
    return path.read_text(encoding="utf-8"), path.with_suffix(".pub").read_text(encoding="utf-8").strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", required=True)
    ap.add_argument("--repo-url", default="https://github.com/razzant/ouroboros.git")
    ap.add_argument("--sha", required=True)
    ap.add_argument("--seed-url", default="http://10.0.2.2:8099/")
    args = ap.parse_args()

    ssh_dir = pathlib.Path(os.environ["USERPROFILE"]) / ".ssh"
    ssh_dir.mkdir(exist_ok=True)
    _priv, user_pub = keygen(ssh_dir / "qual_ed25519", "qual-windows-side")
    seed = pathlib.Path(args.seed)
    if seed.exists():
        shutil.rmtree(seed)
    (seed / "qual").mkdir(parents=True)
    host_priv, host_pub = keygen(seed / "hostkey", "qual-guest-host")
    (seed / "hostkey").unlink()
    (seed / "hostkey.pub").unlink()

    (ssh_dir / "known_hosts").write_text(f"[127.0.0.1]:2222 {' '.join(host_pub.split()[:2])}\n", encoding="utf-8")
    (ssh_dir / "config").write_text(
        "Host qualpeer\n  HostName 127.0.0.1\n  Port 2222\n  User ouro\n"
        "  IdentityFile ~/.ssh/qual_ed25519\n  IdentitiesOnly yes\n", encoding="utf-8")

    (seed / "meta-data").write_text("instance-id: qual-linux-peer\nlocal-hostname: qual-linux\n", encoding="utf-8")
    env = f"QUAL_REPO_URL={args.repo_url}\nQUAL_SHA={args.sha}\nQUAL_SEED_URL={args.seed_url}\n"
    provision = (HERE / "guest" / "provision.sh").read_text(encoding="utf-8")
    user_data = {
        "users": [{"name": "ouro", "shell": "/bin/bash", "lock_passwd": True, "ssh_authorized_keys": [user_pub]}],
        "ssh_pwauth": False,
        "ssh_deletekeys": True,
        "ssh_keys": {"ed25519_private": host_priv, "ed25519_public": host_pub},
        "write_files": [{"path": "/etc/qual.env", "content": env, "permissions": "0644"},
                        {"path": "/usr/local/sbin/qual-provision", "content": provision, "permissions": "0755"}],
        "runcmd": [["/usr/local/sbin/qual-provision"]],
    }
    (seed / "user-data").write_text("#cloud-config\n" + json.dumps(user_data, indent=1), encoding="utf-8")
    for name in ("side.py", "scripts.py"):
        shutil.copyfile(HERE / name, seed / "qual" / name)
    print(f"seed ready at {seed}; alias qualpeer -> 127.0.0.1:2222")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
