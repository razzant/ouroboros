#!/usr/bin/env python3
"""Cloud-init seeds and SSH keys for the Linux side of the qualification pair.

Three uses, one module:
- ``build``   (guest-image job, Linux runner): the seed that turns the Ubuntu cloud image into the provisioned
  guest image (``guest/build.sh``: packages, clone of the commit, locked uv environment, byte-compilation).
- ``smoke``   (guest-image job): throwaway keys and the same boot seed for one KVM boot of that image, proving
  the boot path and the side before the image leaves the Linux runner.
- ``windows`` (qual job, Windows runner): the run's keys under ``%USERPROFILE%\\.ssh``, the alias ``qualpeer``
  -> 127.0.0.1:2222 (QEMU user-net hostfwd) with an exact known_hosts entry (``StrictHostKeyChecking=yes`` as in
  the product), and the boot seed served over HTTP as the NoCloud datasource.

A boot seed only installs keys, refreshes the harness files, lets the run's user restart ``qual-side.service`` (one
sudoers rule, s8's R6) and starts that unit; nothing is installed under TCG. Keys are synthetic ed25519 keys made
for one run; no secret of the repository or the runner is written anywhere.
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
HARNESS_FILES = ("side.py", "scripts.py")


def keygen(path: pathlib.Path, comment: str) -> tuple[str, str]:
    for p in (path, path.with_suffix(".pub")):
        p.unlink(missing_ok=True)
    exe = str(WIN_KEYGEN) if os.name == "nt" else "ssh-keygen"
    subprocess.run([exe, "-q", "-t", "ed25519", "-N", "", "-C", comment, "-f", str(path)], check=True)
    return path.read_text(encoding="utf-8"), path.with_suffix(".pub").read_text(encoding="utf-8").strip()


def fresh(seed: pathlib.Path) -> pathlib.Path:
    if seed.exists():
        shutil.rmtree(seed)
    (seed / "qual").mkdir(parents=True)
    for name in HARNESS_FILES:
        shutil.copyfile(HERE / name, seed / "qual" / name)
    return seed


def write_seed(seed: pathlib.Path, instance: str, user_data: dict) -> None:
    (seed / "meta-data").write_text(f"instance-id: {instance}\nlocal-hostname: qual-linux\n", encoding="utf-8")
    (seed / "user-data").write_text("#cloud-config\n" + json.dumps(user_data, indent=1), encoding="utf-8")
    (seed / "vendor-data").write_text("#cloud-config\n{}\n", encoding="utf-8")  # served, so no 404 retries


def build_seed(seed: pathlib.Path, repo_url: str, sha: str) -> None:
    fresh(seed)
    guest = HERE / "guest"
    files = [{"path": "/etc/qual.env", "content": f"QUAL_REPO_URL={repo_url}\nQUAL_SHA={sha}\n", "permissions": "0644"},
             {"path": "/usr/local/sbin/qual-build", "content": (guest / "build.sh").read_text(encoding="utf-8"),
              "permissions": "0755"},
             {"path": "/opt/qual/qual-side.service",
              "content": (guest / "qual-side.service").read_text(encoding="utf-8"), "permissions": "0644"}]
    files += [{"path": f"/opt/qual/{name}", "content": (HERE / name).read_text(encoding="utf-8"), "permissions": "0644"}
              for name in HARNESS_FILES]
    write_seed(seed, "qual-build", {
        # adm/systemd-journal: the collection step reads the side's journal and cloud-init output over SSH
        "users": [{"name": "ouro", "shell": "/bin/bash", "lock_passwd": True, "groups": ["adm", "systemd-journal"]}],
        "ssh_pwauth": False,
        "write_files": files,
        "runcmd": [["/usr/local/sbin/qual-build"]],
        "power_state": {"mode": "poweroff", "condition": True, "timeout": 60, "delay": "now"},
    })


def boot_seed(seed: pathlib.Path, instance: str, user_pub: str, host_priv: str, host_pub: str,
              harness_url: str) -> None:
    """Keys, this run's harness files from ``harness_url`` (the image's copies stay if that fails), the side."""
    fetch = [["sh", "-c", f"for f in {' '.join(HARNESS_FILES)}; do curl -fsS --retry 5 '{harness_url}qual/'$f "
                          "-o /home/ouro/qual/$f.new && mv /home/ouro/qual/$f.new /home/ouro/qual/$f "
                          "&& chown ouro:ouro /home/ouro/qual/$f; done; true"]]
    # Run 7: systemd restarted qual-side.service at 06:22:19, 06:31:43 and 06:39:04 guest time ("Stopping ...",
    # "Started ..." in the same second; the server logged cause external_signal); run 8 five times, 06:34:17 to
    # 07:07:22, and the Windows channel was still down when n1 and n3 ran. Neither the harness nor the product stops
    # that unit; the times fall in Ubuntu's apt-daily-upgrade.timer window (06:00 plus up to 60 min), whose
    # unattended upgrade lets needrestart restart services on upgraded libraries. No package automation runs during
    # a qualification: its timers and services are masked before the side starts, and the console says so.
    quiet_apt = [["sh", "-c", "systemctl mask --now apt-daily.timer apt-daily-upgrade.timer apt-daily.service "
                              "apt-daily-upgrade.service unattended-upgrades.service > /dev/console 2>&1; "
                              "echo QUAL-APT-AUTOMATION-MASKED rc=$? > /dev/console; true"]]
    # Round 14 (R6): s8 restarts the whole Linux side once, its unit, while its server boots (what run 8's systemd did
    # to it). The run's user may run exactly that one command as root, nothing else; the rule is checked by visudo
    # before it is put in place, and the console says whether it was.
    unit_restart = [["sh", "-c", "printf 'ouro ALL=(root) NOPASSWD: /usr/bin/systemctl restart qual-side.service\\n' "
                                 "> /etc/sudoers.d/90-qual-side.new && chmod 0440 /etc/sudoers.d/90-qual-side.new "
                                 "&& visudo -cf /etc/sudoers.d/90-qual-side.new "
                                 "&& mv /etc/sudoers.d/90-qual-side.new /etc/sudoers.d/90-qual-side; "
                                 "echo QUAL-SUDO-UNIT-RESTART rc=$? > /dev/console; true"]]
    write_seed(seed, instance, {
        "users": [{"name": "ouro", "shell": "/bin/bash", "lock_passwd": True, "ssh_authorized_keys": [user_pub]}],
        "ssh_pwauth": False,
        "ssh_deletekeys": True,
        "ssh_keys": {"ed25519_private": host_priv, "ed25519_public": host_pub},
        "runcmd": [*fetch, *quiet_apt, *unit_restart, ["sh", "-c", "echo QUAL-BOOT-SEED-APPLIED > /dev/console"],
                   ["systemctl", "start", "--no-block", "qual-side.service"]],
    })


def alias_block(host: str, ssh_dir: pathlib.Path, extra: str = "") -> str:
    """One ``Host`` entry to the guest with the run's key and exact known_hosts; ``extra`` adds option lines. Every
    alias the harness writes (``qualpeer``, n2's ``qualfwd``) comes from here, so they differ only by ``extra``."""
    return (f"Host {host}\n  HostName 127.0.0.1\n  Port 2222\n  User ouro\n"
            f"  IdentityFile {(ssh_dir / 'qual_ed25519').as_posix()}\n  IdentitiesOnly yes\n"
            f"  UserKnownHostsFile {(ssh_dir / 'known_hosts').as_posix()}\n  StrictHostKeyChecking yes\n{extra}")


def keys_and_alias(ssh_dir: pathlib.Path, seed: pathlib.Path) -> tuple[str, str, str]:
    """The run's user key and the alias in ``ssh_dir``; the guest host key for the seed (exact known_hosts)."""
    ssh_dir.mkdir(parents=True, exist_ok=True)
    _priv, user_pub = keygen(ssh_dir / "qual_ed25519", "qual-windows-side")
    host_priv, host_pub = keygen(seed / "hostkey", "qual-guest-host")
    (seed / "hostkey").unlink()
    (seed / "hostkey.pub").unlink()
    (ssh_dir / "known_hosts").write_text(f"[127.0.0.1]:2222 {' '.join(host_pub.split()[:2])}\n", encoding="utf-8")
    (ssh_dir / "config").write_text(alias_block("qualpeer", ssh_dir), encoding="utf-8")
    return user_pub, host_priv, host_pub


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("build", "smoke", "windows"))
    ap.add_argument("--seed", required=True)
    ap.add_argument("--repo-url", default="https://github.com/razzant/ouroboros.git")
    ap.add_argument("--sha", default="")
    ap.add_argument("--ssh-dir", default="", help="smoke: where the throwaway keys and alias go")
    ap.add_argument("--seed-url", default="http://10.0.2.2:8099/")
    args = ap.parse_args()
    seed = pathlib.Path(args.seed)
    if args.mode == "build":
        if not args.sha:
            ap.error("build needs --sha")
        build_seed(seed, args.repo_url, args.sha)
        print(f"build seed ready at {seed} for {args.sha}")
        return 0
    if args.mode == "smoke" and not args.ssh_dir:
        ap.error("smoke needs --ssh-dir")
    fresh(seed)
    ssh_dir = pathlib.Path(args.ssh_dir) if args.mode == "smoke" else pathlib.Path(os.environ["USERPROFILE"]) / ".ssh"
    user_pub, host_priv, host_pub = keys_and_alias(ssh_dir, seed)
    # The same boot path as the Windows job (HTTP NoCloud seed, harness files fetched, side started).
    boot_seed(seed, f"qual-{args.mode}", user_pub, host_priv, host_pub, harness_url=args.seed_url)
    print(f"{args.mode} seed ready at {seed}; alias qualpeer -> 127.0.0.1:2222 ({ssh_dir / 'config'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
