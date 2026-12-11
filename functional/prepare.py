#!/usr/bin/env python3
"""Cloud-init seeds and per-run SSH keys for the Linux guest. Runs only on a disposable GitHub Actions runner.

- ``build``   (Linux runner): the seed that turns the Ubuntu cloud image into the guest image (``guest/build.sh``:
  packages, a clone of the pinned product commit, its locked environment, and this folder's ``side.py`` and
  ``scripts.py``).
- ``windows`` (Windows runner): this run's keys under ``%USERPROFILE%\\.ssh``, the alias ``qualpeer`` ->
  127.0.0.1:2222 with an exact known_hosts entry, and the boot seed served over loopback HTTP.

The boot seed installs the keys, stops Ubuntu's own package timers from restarting services mid-run, lets the run's
user restart ``qual-side.service`` (one sudo rule, for the restart cases) and starts that unit. It downloads nothing.
Keys are made for one run and are never uploaded.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess

HERE = pathlib.Path(__file__).resolve().parent
WIN_KEYGEN = pathlib.Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "OpenSSH" / "ssh-keygen.exe"
GUEST_FILES = ("side.py", "scripts.py", "keyflow.py")  # side.py imports keyflow for its SSH login category


def keygen(path: pathlib.Path, comment: str) -> tuple[str, str]:
    for p in (path, path.with_suffix(".pub")):
        p.unlink(missing_ok=True)
    exe = str(WIN_KEYGEN) if os.name == "nt" else "ssh-keygen"
    subprocess.run([exe, "-q", "-t", "ed25519", "-N", "", "-C", comment, "-f", str(path)], check=True)
    return path.read_text(encoding="utf-8"), path.with_suffix(".pub").read_text(encoding="utf-8").strip()


def fresh(seed: pathlib.Path) -> pathlib.Path:
    if seed.exists():
        shutil.rmtree(seed)
    seed.mkdir(parents=True)
    return seed


def write_seed(seed: pathlib.Path, instance: str, user_data: dict) -> None:
    (seed / "meta-data").write_text(f"instance-id: {instance}\nlocal-hostname: qual-linux\n", encoding="utf-8")
    (seed / "user-data").write_text("#cloud-config\n" + json.dumps(user_data, indent=1), encoding="utf-8")
    (seed / "vendor-data").write_text("#cloud-config\n{}\n", encoding="utf-8")


def build_seed(seed: pathlib.Path, repo_url: str, sha: str) -> None:
    fresh(seed)
    guest = HERE / "guest"
    files = [{"path": "/etc/qual.env", "content": f"QUAL_REPO_URL={repo_url}\nQUAL_SHA={sha}\n", "permissions": "0644"},
             {"path": "/usr/local/sbin/qual-build", "content": (guest / "build.sh").read_text(encoding="utf-8"),
              "permissions": "0755"},
             {"path": "/opt/qual/qual-side.service",
              "content": (guest / "qual-side.service").read_text(encoding="utf-8"), "permissions": "0644"}]
    files += [{"path": f"/opt/qual/{name}", "content": (HERE / name).read_text(encoding="utf-8"), "permissions": "0644"}
              for name in GUEST_FILES]
    write_seed(seed, "qual-build", {
        "users": [{"name": "ouro", "shell": "/bin/bash", "lock_passwd": True}],
        "ssh_pwauth": False,
        "write_files": files,
        "runcmd": [["/usr/local/sbin/qual-build"]],
        "power_state": {"mode": "poweroff", "condition": True, "timeout": 60, "delay": "now"},
    })


def boot_seed(seed: pathlib.Path, user_pub: str, host_priv: str, host_pub: str) -> None:
    quiet_apt = ["sh", "-c", "systemctl mask --now apt-daily.timer apt-daily-upgrade.timer apt-daily.service "
                             "apt-daily-upgrade.service unattended-upgrades.service > /dev/console 2>&1; true"]
    unit_restart = ["sh", "-c", "printf 'ouro ALL=(root) NOPASSWD: /usr/bin/systemctl restart qual-side.service\\n' "
                                "> /etc/sudoers.d/90-qual-side.new && chmod 0440 /etc/sudoers.d/90-qual-side.new "
                                "&& visudo -cf /etc/sudoers.d/90-qual-side.new "
                                "&& mv /etc/sudoers.d/90-qual-side.new /etc/sudoers.d/90-qual-side; true"]
    write_seed(seed, "qual-windows", {
        "users": [{"name": "ouro", "shell": "/bin/bash", "lock_passwd": True, "ssh_authorized_keys": [user_pub]}],
        "ssh_pwauth": False,
        "ssh_deletekeys": True,
        "ssh_keys": {"ed25519_private": host_priv, "ed25519_public": host_pub},
        "runcmd": [quiet_apt, unit_restart, ["systemctl", "start", "--no-block", "qual-side.service"]],
    })


def keys_and_alias(ssh_dir: pathlib.Path, seed: pathlib.Path) -> tuple[str, str, str]:
    """The run's user key and the alias in ``ssh_dir``; the guest host key for the seed (exact known_hosts)."""
    ssh_dir.mkdir(parents=True, exist_ok=True)
    _priv, user_pub = keygen(ssh_dir / "qual_ed25519", "qual-windows-side")
    host_priv, host_pub = keygen(seed / "hostkey", "qual-guest-host")
    (seed / "hostkey").unlink()
    (seed / "hostkey.pub").unlink()
    (ssh_dir / "known_hosts").write_text(f"[127.0.0.1]:2222 {' '.join(host_pub.split()[:2])}\n", encoding="utf-8")
    (ssh_dir / "config").write_text(
        "Host qualpeer\n  HostName 127.0.0.1\n  Port 2222\n  User ouro\n"
        f"  IdentityFile {(ssh_dir / 'qual_ed25519').as_posix()}\n  IdentitiesOnly yes\n"
        f"  UserKnownHostsFile {(ssh_dir / 'known_hosts').as_posix()}\n  StrictHostKeyChecking yes\n",
        encoding="utf-8")
    return user_pub, host_priv, host_pub


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("build", "windows"))
    ap.add_argument("--seed", required=True)
    ap.add_argument("--repo-url", default="https://github.com/razzant/ouroboros.git")
    ap.add_argument("--sha", default="")
    args = ap.parse_args()
    if os.environ.get("GITHUB_ACTIONS") != "true":  # `windows` replaces ~/.ssh/config: never on a person's computer
        ap.error("this runs only on a disposable GitHub Actions runner")
    seed = pathlib.Path(args.seed)
    if args.mode == "build":
        if not args.sha:
            ap.error("build needs --sha")
        build_seed(seed, args.repo_url, args.sha)
        print(f"build seed ready for {args.sha}")
        return 0
    fresh(seed)
    user_pub, host_priv, host_pub = keys_and_alias(pathlib.Path(os.environ["USERPROFILE"]) / ".ssh", seed)
    boot_seed(seed, user_pub, host_priv, host_pub)
    print("boot seed ready; alias qualpeer -> 127.0.0.1:2222")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
