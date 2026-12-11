#!/usr/bin/env python3
"""The manual personal-key check, run on the second computer (the one with the browser). Standard library and the
OpenSSH client only; nothing is installed on Windows. See personal-keys.md for the steps in the Windows UI.

  keycheck.py new DIR                            two fresh keys A and B in a new folder DIR
  keycheck.py host DIR USER@HOST SHA256:.. [-p N]  the host key read by ssh-keyscan must have the fingerprint shown on
                                                 the Windows card; only that key goes to DIR/known_hosts. Every later
                                                 SSH call checks it strictly, so this comes before any login.
  keycheck.py added DIR A USER@HOST --before N:HEX [-p N]
                                                 after adding A: A logs in; the file is the original (N:HEX, taken on
                                                 Windows before Setup) plus A once, no B
  keycheck.py added DIR B USER@HOST [-p N]       after adding B: A and B log in; the file gained exactly one line (B)
  keycheck.py final DIR USER@HOST [-p N]         after removing A: A refused and B accepted in one round; the file is
                                                 the original plus B once, with no line of A

Each login prints a category only (keyflow.CATEGORIES). Only ``auth_denied`` counts as a refused key; a timeout,
a network or host-key problem leaves the step NOT-PROVEN. The key file is read over SSH with a key that works at that
moment and kept as line hashes in DIR; its text is never printed or written.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import keyflow  # noqa: E402

MARK = "QUALKEY-OK"
READ_FILE = 'type "%USERPROFILE%\\.ssh\\authorized_keys"'  # the account's own key file, in Windows' default cmd shell


def key_ids(folder: pathlib.Path) -> dict:
    return {name: keyflow.key_id((folder / f"{name}.pub").read_text(encoding="ascii")) for name in ("A", "B")}


def ssh(folder: pathlib.Path, name: str, target: str, port: int, command: str) -> tuple:
    """``(category, stdout bytes)`` of one SSH call with key ``name`` alone and the host key from ``host`` checked
    strictly; ssh's own messages stay here."""
    argv = ["ssh", "-F", "none", "-i", str(folder / name), "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
            "-o", "PreferredAuthentications=publickey", "-o", "ConnectTimeout=20",
            "-o", f"UserKnownHostsFile={folder / 'known_hosts'}", "-o", f"GlobalKnownHostsFile={os.devnull}",
            "-o", "StrictHostKeyChecking=yes", "-p", str(port), target, command]
    try:
        done = subprocess.run(argv, capture_output=True, timeout=90)
    except subprocess.TimeoutExpired:
        return "timeout", b""
    out = done.stdout.decode("utf-8", "replace")
    marker = MARK if command.startswith("echo") else ""
    return keyflow.classify_ssh(done.returncode, out, done.stderr.decode("utf-8", "replace"), marker), done.stdout


def login(folder, name, target, port) -> str:
    category, _ = ssh(folder, name, target, port, f"echo {MARK}")
    print(f"login {name}: {category}")
    return category


def snap(folder, name, target, port, label) -> list | None:
    category, data = ssh(folder, name, target, port, READ_FILE)
    if category != "ok":
        print(f"key file read with {name}: {category}")
        return None
    rows = keyflow.snapshot(data)
    (folder / f"{label}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"key file: {len(rows)} line(s), saved as {label}.json (hashes only)")
    return rows


def load(folder: pathlib.Path, label: str):
    try:
        return json.loads((folder / f"{label}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def verdict(statuses, problems) -> int:
    for problem in problems:
        print(f"  - {problem}")
    result = keyflow.worst(statuses)
    print(result)
    return 0 if result == keyflow.PASS else 1


def cmd_new(folder: pathlib.Path) -> int:
    folder.mkdir(parents=True)  # an existing folder is refused: the two keys must be fresh
    for name in ("A", "B"):
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", f"qual-manual-{name}",
                        "-f", str(folder / name)], check=True)
        line = (folder / f"{name}.pub").read_text(encoding="ascii").strip()
        print(f"key {name} ({keyflow.key_id(line)}):\n{line}\n")
    return 0


def cmd_host(folder: pathlib.Path, target: str, port: int, fingerprint: str) -> int:
    known = folder / "known_hosts"
    if known.exists():
        print("DIR/known_hosts exists already: start again with `new` in a new folder")
        return 1
    host = target.rsplit("@", 1)[-1]
    try:
        done = subprocess.run(["ssh-keyscan", "-T", "20", "-p", str(port), host], capture_output=True, timeout=90)
        lines = done.stdout.decode("ascii", "replace").splitlines()
    except subprocess.TimeoutExpired:
        lines = []
    offered = [line for line in lines if line.strip() and not line.startswith("#") and len(line.split()) >= 3]
    if not offered:
        return verdict([keyflow.NOT_PROVEN], ["no host key was read (network or timeout): nothing written"])
    match = [line for line in offered if keyflow.key_id(" ".join(line.split()[1:3])) == fingerprint.strip()]
    if not match:
        return verdict([keyflow.FAIL], [f"none of the {len(offered)} host key(s) has the fingerprint shown on the "
                                        "Windows card: stop, nothing written"])
    known.write_text("\n".join(match) + "\n", encoding="ascii")
    print(f"host key {fingerprint.strip()} matches the Windows card; saved to known_hosts, checked strictly from now")
    return verdict([keyflow.PASS], [])


def cmd_added(folder: pathlib.Path, name: str, target: str, port: int, before: str | None) -> int:
    if not (folder / "known_hosts").exists():
        print("run `host` first: no login before the host key is checked against the Windows card")
        return 1
    ids = key_ids(folder)
    if name == "A":
        if not before or not re.fullmatch(r"\d+:[0-9a-f]{16}", before.strip()):
            print("`added A` needs --before N:HEX, the value the PowerShell command printed on Windows before Setup")
            return 1
        (folder / "before.txt").write_text(before.strip() + "\n", encoding="ascii")
    statuses, problems = [], []
    for key in (["A"] if name == "A" else ["A", "B"]):
        status, problem = keyflow.expect(login(folder, key, target, port), "ok", f"login {key}")
        statuses.append(status)
        problems += [problem] if problem else []
    rows = snap(folder, name, target, port, f"after-{name.lower()}")
    if rows is None:
        return verdict([*statuses, keyflow.NOT_PROVEN], [*problems, "the key file was not read"])
    if name == "A":
        found = keyflow.judge_digest(before.strip(), rows, ids["B"], ids["A"])
    else:
        found = keyflow.judge_added(load(folder, "after-a"), rows, ids["B"])
    return verdict([*statuses, keyflow.FAIL if found else keyflow.PASS], [*problems, *found])


def cmd_final(folder: pathlib.Path, target: str, port: int) -> int:
    if not (folder / "known_hosts").exists():
        print("run `host` first")
        return 1
    ids = key_ids(folder)
    got_a, got_b = login(folder, "A", target, port), login(folder, "B", target, port)  # one round
    (sa, pa), (sb, pb) = keyflow.expect(got_a, "auth_denied", "login A"), keyflow.expect(got_b, "ok", "login B")
    problems = [p for p in (pa, pb) if p]
    rows = snap(folder, "B", target, port, "final")
    after_b = load(folder, "after-b")
    try:
        before = (folder / "before.txt").read_text(encoding="ascii").strip()
    except OSError:
        before = None
    if rows is None or after_b is None or before is None:
        return verdict([sa, sb, keyflow.NOT_PROVEN], [*problems, "a key file snapshot is missing"])
    found = keyflow.judge_removed(after_b, rows, ids["A"]) + keyflow.judge_digest(before, rows, ids["A"], ids["B"])
    return verdict([sa, sb, keyflow.FAIL if found else keyflow.PASS], [*problems, *dict.fromkeys(found)])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    sub.add_parser("new").add_argument("dir")
    host = sub.add_parser("host")
    added = sub.add_parser("added")
    final = sub.add_parser("final")
    for p in (host, added, final):
        p.add_argument("dir")
    added.add_argument("key", choices=("A", "B"))
    for p in (host, added, final):
        p.add_argument("target", help="USER@HOST as Settings -> Host computer names it")
        p.add_argument("-p", "--port", type=int, default=22)
    host.add_argument("fingerprint", help="SHA256:... as the Windows card shows it")
    added.add_argument("--before", help="N:HEX from the PowerShell command on Windows, taken before Setup")
    args = ap.parse_args(argv)
    folder = pathlib.Path(args.dir)
    if args.mode == "new":
        return cmd_new(folder)
    if args.mode == "host":
        return cmd_host(folder, args.target, args.port, args.fingerprint)
    if args.mode == "added":
        return cmd_added(folder, args.key, args.target, args.port, args.before)
    return cmd_final(folder, args.target, args.port)


if __name__ == "__main__":
    raise SystemExit(main())
