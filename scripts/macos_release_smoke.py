#!/usr/bin/env python3
"""Check a release's macOS app the way its owner meets it, on a Mac made to be thrown away.

A release waits for one Mac (owner decision of 2026-12-24); the other macOS checks run after
publication. Besides the build, the signature and Apple's notarization, that Mac answers here
for the installed app. The app is copied out of the payload taken from the DMG into an empty
folder and started by its own executable under a HOME nobody uses. Then it has to give a chat
reply, obey Stop, install a skill, obey Panic and start again, and last update to another
commit and start again there (macos_release_checks.py). The model, the skill's source and the
update's source are on this Mac, and the app gets an environment written here: it holds
nothing of this job, and no outside service decides the result. One Stop is a race inside the
core, so the tests that hold it run on the release commit's own code.

The report exists only when every name release_proof_macos.py asks for has passed.

All of this starts and stops processes on the app's own ports. It refuses every computer
except a GitHub-hosted macOS runner or, with --isolated-guest, a virtual Mac.
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Iterable, Mapping, NamedTuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.release_proof_macos import APP_CHECKS  # noqa: E402

# The app's server, its local model and its Host service: a start takes these ports and Panic clears them.
APP_PORTS = (8765, 8766, 8767)


class Machine(NamedTuple):
    """What decides whether the checks may run on a computer; reading it changes nothing there."""

    system: str
    virtual: bool = False
    installation: str = ""
    busy_ports: tuple[int, ...] = ()

    @classmethod
    def here(cls) -> "Machine":
        if platform.system() != "Darwin":
            return cls(platform.system())
        import pwd

        home = Path(pwd.getpwuid(os.getuid()).pw_dir)  # the account's own folder; $HOME can name any other
        traces = (home / "Ouroboros/repo/.git", home / "Ouroboros/data/state/state.json")
        hypervisor = subprocess.run(["/usr/sbin/sysctl", "-n", "kern.hv_vmm_present"], capture_output=True,
                                    text=True, timeout=30).stdout.strip()
        return cls("Darwin", virtual=hypervisor == "1",
                   installation=next((str(trace) for trace in traces if trace.exists()), ""),
                   busy_ports=tuple(port for port in APP_PORTS if answers(port)))


def answers(port: int) -> bool:
    for family, address in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
        with socket.socket(family, socket.SOCK_STREAM) as probe:
            probe.settimeout(2)
            if probe.connect_ex((address, port)) == 0:
                return True
    return False


def refusal(machine: Machine, environ: Mapping[str, str], *, isolated_guest: bool) -> str:
    """Why the checks must not run here; "" only for a Mac that nobody lives on."""
    hosted = {"GITHUB_ACTIONS": "true", "RUNNER_ENVIRONMENT": "github-hosted", "RUNNER_OS": "macOS"}
    if machine.system != "Darwin":
        return f"the installed app is a macOS app, this is {machine.system}"
    if isolated_guest and not machine.virtual:
        return "--isolated-guest is for a virtual Mac, this one is a physical computer"
    if not isolated_guest and any(environ.get(name) != value for name, value in hosted.items()):
        return "only a GitHub-hosted macOS runner, or a virtual Mac with --isolated-guest, may run this"
    if machine.installation:
        return f"this account already has an Ouroboros installation: {machine.installation}"
    if machine.busy_ports:
        return f"something already answers on the app's ports {list(machine.busy_ports)}"
    return ""


def environment(home: Path, temporary: Path, *, tools: Iterable[Path] = (), offline: bool = False) -> dict[str, str]:
    """All that a started process is told: written here, never filtered out of this job's own environment."""
    told = {
        "HOME": str(home), "TMPDIR": str(temporary), "USER": getpass.getuser(), "LOGNAME": getpass.getuser(),
        "SHELL": "/bin/bash", "LANG": "en_US.UTF-8",
        "PATH": os.pathsep.join([*dict.fromkeys(map(str, tools)), "/usr/bin", "/bin", "/usr/sbin", "/sbin"]),
    }
    if offline:
        # The app brings its packages, and what these checks serve to it is on this Mac.
        told |= {"PIP_NO_INDEX": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1"}
        told |= dict.fromkeys(("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"), "http://127.0.0.1:9")
        told |= dict.fromkeys(("NO_PROXY", "no_proxy"), "127.0.0.1,localhost,::1")
    return told


def isolate(root: Path) -> dict[str, str]:
    """Leave this job's environment behind for good; the one the app starts with."""
    tools = [Path(sys.executable).parent, Path(shutil.which("git") or "/usr/bin/git").parent]
    for folder in ("home", "driver", "tmp"):
        (root / folder).mkdir()
    own = environment(root / "driver", root / "tmp", tools=tools)
    app = environment(root / "home", root / "tmp", offline=True)
    os.environ.clear()
    os.environ.update(own)
    tempfile.tempdir = None  # the next temporary file reads TMPDIR again
    return app


def prove_all(args: argparse.Namespace, root: Path, app_environment: dict[str, str]) -> list[str]:
    """Run every check; the names of those that passed. The first failure ends the run."""
    from scripts import macos_release_checks as checks  # it imports the product, so only after isolate()

    passed: list[str] = []

    def prove(name: str, check, *given) -> None:
        started = time.monotonic()
        print(f"—— {name}", flush=True)
        seen = check(*given)
        passed.append(name)
        print(f"{name} passed in {time.monotonic() - started:.0f} s: {json.dumps(seen)}", flush=True)

    with checks.TurnModel() as model:
        app = checks.InstalledApp(args.app, root, app_environment, commit=args.commit, tag=args.tag)
        try:
            app.configure(model)
            for name, check in checks.INSTALLED_APP_CHECKS.items():
                prove(name, check, app, model)
        except BaseException:
            app.show_logs()
            raise
        finally:
            app.close()
    prove("stop_review_race", checks.check_stop_review_race, args.commit, root)
    return passed


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def write_report(path: Path, *, commit: str, tag: str, sha256: str, passed: list[str]) -> None:
    """Only a complete list becomes a file."""
    required = [name for names in APP_CHECKS.values() for name in names]
    if sorted(passed) != sorted(required):
        raise RuntimeError(f"the release proof asks for {sorted(required)}, passed are {sorted(passed)}")
    report = {"sourceCommit": commit, "releaseTag": tag, "sha256": sha256,
              "checks": dict.fromkeys(passed, "passed")}
    partial = path.with_name(f"{path.name}.partial")
    partial.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    partial.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("--app", type=Path, required=True, help="Ouroboros.app as copied out of the DMG")
    parser.add_argument("--dmg", type=Path, required=True, help="the release's DMG, which must not change meanwhile")
    parser.add_argument("--commit", required=True, help="the release commit, 40 hex digits")
    parser.add_argument("--tag", required=True, help="the release tag")
    parser.add_argument("--output", type=Path, required=True, help="the report; it appears only if everything passed")
    parser.add_argument("--isolated-guest", action="store_true", help="this is a virtual Mac kept for such checks")
    args = parser.parse_args(argv)
    refused = refusal(Machine.here(), os.environ, isolated_guest=args.isolated_guest)
    if refused:
        print(f"macos_release_smoke: {refused}", file=sys.stderr)
        return 2
    args.app, args.dmg, args.output = args.app.resolve(), args.dmg.resolve(), args.output.resolve()
    args.output.unlink(missing_ok=True)
    root = Path(tempfile.mkdtemp(prefix="ouro-", dir="/private/tmp"))  # short: a socket's path has 104 bytes
    try:
        before = sha256_of(args.dmg)
        passed = prove_all(args, root, isolate(root))
        if sha256_of(args.dmg) != before:
            raise RuntimeError(f"{args.dmg.name} changed while its app was being checked")
        write_report(args.output, commit=args.commit, tag=args.tag, sha256=before, passed=passed)
    except Exception as failure:
        traceback.print_exc()
        print(f"::error::The macOS app is not proved: {' '.join(str(failure).split())[:1000]}", flush=True)
        return 1
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print(f"Every check of the macOS app passed: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
