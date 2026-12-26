"""The macOS part of the release proof: receipt, evidence, notes and promotion.

v7.7.0 shipped a DMG whose app Gatekeeper rejected while every signature
verified. Configuration selects the macOS state as it does for Windows
Authenticode (test_release_proof.py): a signed stable build must prove both
stapled tickets and Gatekeeper acceptance of the copied-out app, and an official
stable release ships no other. One Mac also checks the installed app before
publication. The macOS checks left for after it are named without a result.
"""
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scripts import promote_stable, release_proof_macos
from tests._release_proof import (MACOS_APP_CHECKS, REPO, SIGNER, _assemble_windows, _digest, _fixture_release,
                                  _run_cli, release_proof)

FORK = "fork-owner/ouroboros"  # a fork may have no Apple certificate
RECEIPT = "release-smoke-macos-arm64.json"
CHECKS = [name for names in MACOS_APP_CHECKS.values() for name in names]


def _report(dmg: Path) -> dict:
    """What scripts/macos_release_smoke.py writes about *dmg* once every check passed."""
    return {"sourceCommit": "a" * 40, "releaseTag": "v6.87.5", "sha256": _digest(dmg),
            "checks": dict.fromkeys(CHECKS, "passed")}


def _record(tmp_path: Path, dmg: Path, output: Path, report: object) -> None:
    """The workflow's record-smoke call for a notarized DMG, in this process."""
    source = tmp_path / "mac-app-checks.json"
    source.write_text(json.dumps(report), encoding="utf-8")
    checks = release_proof.REQUIRED_SMOKE_CHECKS["macos-arm64"] | release_proof_macos.NOTARIZATION_SMOKE_CHECKS
    args = release_proof.build_parser().parse_args([
        "record-smoke", "--proof-id", "macos-arm64", "--artifact", str(dmg), "--output", str(output),
        "--commit", "a" * 40, "--tag", "v6.87.5", "--macos-notarization", "notarized",
        "--macos-app-checks", str(source), *(arg for check in sorted(checks) for arg in ("--check", check))])
    args.func(args)


def _nothing_assembled(tmp_path: Path, release_dir: Path) -> bool:
    return not any(path.exists() for path in (
        release_dir / "SHA256SUMS", release_dir / "release-evidence.json", tmp_path / "notes.md"))


@pytest.mark.parametrize("notarized", [False, True])
def test_macos_notarization_state_reaches_evidence_and_notes(tmp_path: Path, notarized: bool):
    release_dir, version_file, readme = _fixture_release(tmp_path, signer=SIGNER, notarized=notarized)
    _, notes = _assemble_windows(tmp_path, release_dir, version_file, readme, signer=SIGNER,
                                 repository="razzant/ouroboros" if notarized else FORK)
    evidence = json.loads((release_dir / "release-evidence.json").read_text(encoding="utf-8"))
    macos = next(row for row in evidence["artifacts"] if row["proofId"] == "macos-arm64")

    if notarized:
        assert macos["notarization"] == {"status": "notarized"}
        assert "Apple notarized both the app and the DMG" in notes
        assert "this DMG is not notarized" not in notes
    else:
        assert macos["notarization"] == {"status": "not_notarized"}
        assert "this DMG is not notarized" in notes and "Open Anyway" in notes
        assert "Apple notarized" not in notes


@pytest.mark.parametrize("repository", ["razzant/ouroboros", "Razzant/Ouroboros"])
def test_an_official_stable_release_refuses_an_unnotarized_dmg(tmp_path: Path, repository: str):
    release_dir, version_file, readme = _fixture_release(tmp_path, signer=SIGNER, notarized=False)
    with pytest.raises(ValueError, match="stable releases require a signed DMG with both stapled Apple tickets"):
        _assemble_windows(tmp_path, release_dir, version_file, readme, signer=SIGNER, repository=repository)
    assert _nothing_assembled(tmp_path, release_dir)


@pytest.mark.parametrize(
    ("notarized", "mutate"),
    [
        # A notarized claim needs every staple and Gatekeeper proof.
        (True, "drop-gatekeeper"),
        (True, "drop-staple"),
        # An unnotarized DMG may not claim any of them.
        (False, "claim-gatekeeper"),
        (False, "drop-state"),
        (False, "unknown-state"),
    ],
)
def test_macos_notarization_state_must_be_consistent(tmp_path: Path, notarized: bool, mutate: str):
    release_dir, version_file, readme = _fixture_release(tmp_path, signer=SIGNER, notarized=notarized)
    path = release_dir / "release-smoke-macos-arm64.json"
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if mutate == "drop-gatekeeper":
        receipt["checks"].remove("gatekeeper_app")
    elif mutate == "drop-staple":
        receipt["checks"].remove("stapled_app")
    elif mutate == "claim-gatekeeper":
        receipt["checks"].append("gatekeeper_app")
    elif mutate == "drop-state":
        del receipt["notarization"]
    else:
        receipt["notarization"] = {"status": "stapled"}
    path.write_text(json.dumps(receipt), encoding="utf-8")

    with pytest.raises(ValueError, match="consistent notarization state"):
        _assemble_windows(tmp_path, release_dir, version_file, readme, signer=SIGNER)
    assert not (release_dir / "release-evidence.json").exists()


def test_macos_receipt_records_notarization_state(tmp_path: Path):
    dmg = tmp_path / "Ouroboros-6.87.5.dmg"
    dmg.write_bytes(b"dmg")
    report = tmp_path / "mac-app-checks.json"
    report.write_text(json.dumps(_report(dmg)), encoding="utf-8")
    unchecked = ["record-smoke", "--proof-id", "macos-arm64", "--artifact", str(dmg),
                 "--commit", "a" * 40, "--tag", "v6.87.5", "--check", "packaged_cli_help"]
    common = [*unchecked, "--macos-app-checks", str(report)]
    plain, notarized = tmp_path / "plain.json", tmp_path / "notarized.json"
    assert _run_cli(*common, "--output", str(plain)).returncode == 0
    assert json.loads(plain.read_text(encoding="utf-8"))["notarization"] == {"status": "not_notarized"}
    assert _run_cli(*common, "--output", str(notarized),
                    "--macos-notarization", "notarized").returncode == 0
    assert json.loads(notarized.read_text(encoding="utf-8"))["notarization"] == {"status": "notarized"}
    # An empty workflow output never becomes a state.
    assert _run_cli(*common, "--output", str(tmp_path / "empty.json"),
                    "--macos-notarization", "").returncode != 0
    # A workflow that no longer passes the installed app's results stops here, not at a user's Mac.
    refused = _run_cli(*unchecked, "--output", str(tmp_path / "unchecked.json"), "--macos-notarization", "notarized")
    assert refused.returncode != 0 and "--macos-app-checks" in refused.stderr
    assert not (tmp_path / "unchecked.json").exists()


def test_one_lost_or_failed_app_check_stops_the_receipt_and_the_release(tmp_path: Path, subtests):
    """Each of the seven alone, through the real receipt writer and the real assembler."""
    release_dir, version_file, readme = _fixture_release(tmp_path, signer=SIGNER)
    dmg, receipt_path = release_dir / "Ouroboros-6.87.5.dmg", release_dir / RECEIPT
    unwritten, complete = tmp_path / "unwritten.json", receipt_path.read_text(encoding="utf-8")
    for scope, names in MACOS_APP_CHECKS.items():
        for name in names:
            for fault in ("lost", "failed"):
                with subtests.test(name=name, fault=fault):
                    report, receipt = _report(dmg), json.loads(complete)
                    for results in (report["checks"], receipt["appChecks"][scope]):
                        if fault == "lost":
                            del results[name]
                        else:
                            results[name] = "failed"
                    only_this = rf"macOS app checks not passed \['{name}'\], unknown \[\]"
                    with pytest.raises(ValueError, match=only_this):
                        _record(tmp_path, dmg, unwritten, report)
                    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
                    with pytest.raises(ValueError, match=f"{RECEIPT}, {scope}: {only_this}"):
                        _assemble_windows(tmp_path, release_dir, version_file, readme, signer=SIGNER)
                    assert not unwritten.exists() and _nothing_assembled(tmp_path, release_dir)
    receipt_path.write_text(complete, encoding="utf-8")
    _assemble_windows(tmp_path, release_dir, version_file, readme, signer=SIGNER)  # the same files, all seven passed
    assert not _nothing_assembled(tmp_path, release_dir)


@pytest.mark.parametrize(("change", "message"), [
    ({"sourceCommit": "b" * 40}, "has sourceCommit"),
    ({"releaseTag": "v6.87.4"}, "has releaseTag"),
    ({"sha256": "0" * 64}, "has sha256"),  # the DMG is not the one the app was installed from
    ({"status": "passed"}, "has the fields"),
    ({"checks": CHECKS}, "not passed"),  # names without results
    ({"checks": {**dict.fromkeys(CHECKS, "passed"), "window": "passed"}}, r"unknown \['window'\]"),
])
def test_an_app_check_report_about_another_build_or_shape_writes_no_receipt(tmp_path: Path, change: dict, message: str):
    dmg, output = tmp_path / "Ouroboros-6.87.5.dmg", tmp_path / "receipt.json"
    dmg.write_bytes(b"dmg")
    with pytest.raises(ValueError, match=message):
        _record(tmp_path, dmg, output, {**_report(dmg), **change})
    assert not output.exists()


@pytest.mark.parametrize("report", [None, [], [["checks", "passed"]], "passed", 1], ids=repr)
def test_an_app_check_report_that_is_no_object_is_refused_like_any_other_bad_report(tmp_path: Path, report: object):
    dmg, output = tmp_path / "Ouroboros-6.87.5.dmg", tmp_path / "receipt.json"
    dmg.write_bytes(b"dmg")
    with pytest.raises(ValueError, match=r"has the fields \[\], not exactly"):
        release_proof_macos.app_checks_from_report(report, commit="a" * 40, tag="v6.87.5", sha256=_digest(dmg))
    with pytest.raises(ValueError, match="expected a JSON object"):
        _record(tmp_path, dmg, output, report)
    assert not output.exists()


def test_app_checks_belong_to_the_macos_receipt_alone(tmp_path: Path):
    archive, output = tmp_path / "Ouroboros-6.87.5-linux-x86_64.tar.gz", tmp_path / "receipt.json"
    archive.write_bytes(b"archive")
    args = release_proof.build_parser().parse_args([
        "record-smoke", "--proof-id", "linux-x86_64", "--artifact", str(archive), "--output", str(output),
        "--commit", "a" * 40, "--tag", "v6.87.5", "--check", "packaged_cli_help",
        "--macos-app-checks", str(tmp_path / "mac-app-checks.json")])
    with pytest.raises(ValueError, match="does not belong to linux-x86_64"):
        args.func(args)
    assert not output.exists()


@pytest.mark.parametrize("change", [
    pytest.param(lambda receipt: receipt.pop("appChecks"), id="no-results"),
    pytest.param(lambda receipt: receipt["appChecks"].pop("taggedCode"), id="no-tagged-code-results"),
    pytest.param(lambda receipt: receipt["appChecks"].update(window={}), id="unknown-scope"),
    # A code test is not evidence about the installed app, nor the other way round.
    pytest.param(lambda receipt: receipt["appChecks"].update(
        installedApp=dict.fromkeys(CHECKS, "passed"), taggedCode={}), id="results-under-the-wrong-scope"),
])
def test_a_fork_may_skip_notarization_but_not_the_app_checks(tmp_path: Path, change):
    release_dir, version_file, readme = _fixture_release(tmp_path, notarized=False)
    path = release_dir / RECEIPT
    receipt = json.loads(path.read_text(encoding="utf-8"))
    change(receipt)
    path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="macOS app checks"):
        _assemble_windows(tmp_path, release_dir, version_file, readme, signer="", repository=FORK)
    assert _nothing_assembled(tmp_path, release_dir)


@pytest.mark.parametrize(("event", "macos_checks", "suite", "later"), [
    ("push", {"beforePublication": ["build"],
              "afterPublication": ["macos-full-test", "macos-skill-smoke", "macos-claudexor-platform-gate"]},
     "Linux and Windows", "The remaining macOS checks, the full test suite among them,"),
    # By hand a fork can publish, after the whole macOS suite: only the engine's own check follows.
    ("workflow_dispatch", {"beforePublication": ["build", "full-test", "skill-smoke"],
                           "afterPublication": ["macos-claudexor-platform-gate"]},
     "Linux, macOS and Windows", "The macOS checks of the bundled Claudexor engine"),
])
def test_the_smoke_report_reaches_receipt_evidence_and_stable_promotion(
        tmp_path: Path, event: str, macos_checks: dict, suite: str, later: str):
    """The writers and readers of one release agree: report, receipt, assembled proof, promotion."""
    release_dir, version_file, readme = _fixture_release(tmp_path, signer=SIGNER)
    dmg = release_dir / "Ouroboros-6.87.5.dmg"
    (release_dir / RECEIPT).unlink()
    _record(tmp_path, dmg, release_dir / RECEIPT, _report(dmg))
    assert json.loads((release_dir / RECEIPT).read_text(encoding="utf-8"))["appChecks"] == MACOS_APP_CHECKS
    _, notes = _assemble_windows(tmp_path, release_dir, version_file, readme, signer=SIGNER, event=event)
    evidence = json.loads((release_dir / "release-evidence.json").read_text(encoding="utf-8"))
    macos = next(row for row in evidence["artifacts"] if row["proofId"] == "macos-arm64")
    assert macos["appChecks"] == MACOS_APP_CHECKS

    base = "https://github.com/razzant/ouroboros/releases/download/v6.87.5"
    published = {path.name: path.read_bytes() for path in release_dir.iterdir()}
    assets = [{"name": name, "size": len(data), "digest": f"sha256:{_digest(release_dir / name)}",
               "browser_download_url": f"{base}/{name}"} for name, data in published.items()]
    pages = {f"{promote_stable.API}/releases/tags/v6.87.5": json.dumps(
        {"tag_name": "v6.87.5", "assets": assets}).encode(),
        **{f"{base}/{name}": data for name, data in published.items()}}
    facts = promote_stable.release_facts("v6.87.5", "a" * 40, get=pages.__getitem__)
    assert facts["sha256"] == _digest(dmg)

    # What macOS had passed is told apart from what follows, which is named with the run to watch and without a result.
    assert evidence["workflow"]["macosChecks"] == macos_checks
    assert f"passed the full test suite and the skill smoke tests on {suite}, required provider integration" in notes
    checked, following = next(part for part in notes.split("\n\n") if part.startswith("On macOS, ")).splitlines()
    assert "installed from this DMG before publication" in checked and "on this tag's code" in checked
    assert following == (
        f"{later} were left to run after publication on the same commit. Follow them in "
        f"[this workflow run]({evidence['workflow']['runUrl']}); these notes were written before their results.")


@pytest.mark.parametrize("observed", ["notarized", "not_notarized", ""])
def test_workflow_records_the_observed_macos_notarization(tmp_path: Path, observed: str):
    """Execute the YAML receipt writer for the macOS shard with each smoke outcome."""
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("workflow shell execution requires bash")
    jobs = yaml.safe_load((REPO / ".github/workflows/ci.yml").read_text(encoding="utf-8"))["jobs"]
    step = next(step for step in jobs["build"]["steps"]
                if step.get("name") == "Record packaged artifact smoke")
    dmg = tmp_path / "Ouroboros-6.87.5.dmg"
    dmg.write_bytes(b"dmg")
    (tmp_path / "mac-app-checks.json").write_text(json.dumps(_report(dmg)), encoding="utf-8")
    (tmp_path / "dist").mkdir()
    script = (step["run"]
              .replace("python scripts/release_proof.py", " ".join(map(shlex.quote, [
                  Path(sys.executable).as_posix(), (REPO / "scripts/release_proof.py").as_posix()])))
              .replace("${{ matrix.proof_id }}", "macos-arm64")
              .replace("${{ steps.release_asset.outputs.path }}", dmg.as_posix())
              .replace("${{ steps.smoke_macos.outputs.macos_notarization }}", observed))
    result = subprocess.run([bash, "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", script],
                            cwd=tmp_path, capture_output=True, text=True,
                            env=dict(os.environ, GITHUB_SHA="a" * 40, GITHUB_REF_NAME="v6.87.5",
                                     RUNNER_TEMP=tmp_path.as_posix()))

    if not observed:
        # A smoke that reported nothing never becomes an unnotarized release.
        assert result.returncode != 0
        return
    assert result.returncode == 0, result.stderr
    receipt = json.loads((tmp_path / "dist" / "release-smoke-macos-arm64.json").read_text(encoding="utf-8"))
    assert receipt["notarization"] == {"status": observed} and receipt["appChecks"] == MACOS_APP_CHECKS
    claimed = release_proof_macos.NOTARIZATION_SMOKE_CHECKS & set(receipt["checks"])
    assert claimed == (release_proof_macos.NOTARIZATION_SMOKE_CHECKS if observed == "notarized" else set())
    assert release_proof_macos.notarization_state(receipt, receipt["checks"]) == {"status": observed}


OK = "accepted\nsource=Notarized Developer ID"


@pytest.mark.parametrize(
    ("prerelease", "signing", "dmg_rc", "app_rc", "dmg_spctl", "app_spctl", "expected"),
    [
        ("false", "true", 0, 0, OK, OK, "notarized"),
        # A service or ticket error during validation stops the release; it is
        # never relabelled as an unnotarized build (it was notarized and stapled).
        ("false", "true", 68, 0, OK, OK, None),
        # v7.7.0: the DMG passes, the app copied out of it is rejected.
        ("false", "true", 0, 0, OK, "rejected\nsource=Unnotarized Developer ID", None),
        ("false", "true", 0, 0, OK, "accepted\nsource=Developer ID", None),
        ("false", "true", 0, 65, OK, OK, None),  # the app lacks its own ticket
        # Gatekeeper switched off on the runner accepts everything, so it proves nothing.
        ("false", "true", 0, 0, "accepted\noverride=security disabled", OK, None),
        # Prereleases build unsigned by policy; forks without a certificate too.
        ("true", "true", 0, 0, "", "", "not_notarized"),
        ("false", "false", 0, 0, "", "", "not_notarized"),
    ],
)
def test_smoke_decides_notarization_from_configuration_and_proves_it(
    tmp_path: Path, prerelease: str, signing: str, dmg_rc: int, app_rc: int,
    dmg_spctl: str, app_spctl: str, expected: str | None,
):
    """Execute the final-DMG smoke's notarization block with per-target fakes."""
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("workflow shell execution requires bash")
    jobs = yaml.safe_load((REPO / ".github/workflows/ci.yml").read_text(encoding="utf-8"))["jobs"]
    run = next(step for step in jobs["build"]["steps"]
               if step.get("name") == "Smoke final macOS DMG")["run"]
    block = run[run.index('DMG="${{ steps.release_asset.outputs.path }}"'):]
    block = (block.replace("${{ steps.release_asset.outputs.path }}", (tmp_path / "x.dmg").as_posix())
             .replace("${{ needs.release-preflight.outputs.is_prerelease }}", prerelease))
    fake = tmp_path / "bin"
    fake.mkdir()
    fakes = {
        "xcrun": 'echo "xcrun $*" >> "$CALLS"\n'
                 'case "$*" in *Ouroboros.app*) exit "$APP_RC" ;; esac\nexit "$DMG_RC"\n',
        "spctl": 'echo "spctl $*" >> "$CALLS"\n'
                 'case "$*" in *"--type exec"*) out="$APP_SPCTL" ;; *) out="$DMG_SPCTL" ;; esac\n'
                 'printf \'%s\\n\' "$out"\ncase "$out" in rejected*) exit 3 ;; esac\n',
    }
    for tool, body in fakes.items():
        # LF on every OS: bash rejects CRLF scripts on the Windows shards.
        (fake / tool).write_text("#!/bin/sh\n" + body, encoding="utf-8", newline="\n")
        (fake / tool).chmod(0o755)
    output, calls = tmp_path / "output", tmp_path / "calls"
    env = dict(os.environ, PATH=f"{fake}{os.pathsep}{os.environ['PATH']}", HAS_APPLE_SIGNING=signing,
               SBOM_ROOT=str(tmp_path / "sbom"), RUNNER_TEMP=str(tmp_path), GITHUB_OUTPUT=str(output),
               CALLS=str(calls), DMG_RC=str(dmg_rc), APP_RC=str(app_rc),
               DMG_SPCTL=dmg_spctl, APP_SPCTL=app_spctl)
    result = subprocess.run([bash, "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", block],
                            cwd=tmp_path, env=env, capture_output=True, text=True)

    recorded = output.read_text(encoding="utf-8") if output.exists() else ""
    if expected is None:
        assert result.returncode != 0 and "macos_notarization" not in recorded
    else:
        assert result.returncode == 0, result.stderr
        assert recorded == f"macos_notarization={expected}\n"
    probed = calls.read_text(encoding="utf-8") if calls.exists() else ""
    if expected == "not_notarized":
        assert probed == ""
    if expected == "notarized":
        assert probed.count("stapler validate") == 2 and probed.count("spctl --assess") == 2


ENTRY = "$MOUNT/Ouroboros.app/Contents/MacOS/ouroboros-shell"
PLAIN_PYTHON = "$MOUNT/Ouroboros.app/Contents/Frameworks/python-standalone/bin/python3"


def test_final_dmg_smoke_imports_the_desktop_modules_in_the_app_entry_without_a_window(tmp_path: Path):
    """The source launcher runs in the C app entry (packaging/macos/ouroboros_shell.c), not in plain python3:
    the smoke runs that entry on an import-only ``-c``, never launcher.py or a window, and proves its base is
    the bundled plain Python. The workflow's own check runs here over stub desktop modules; only a macOS CI
    build executes the native entry itself."""
    jobs = yaml.safe_load((REPO / ".github/workflows/ci.yml").read_text(encoding="utf-8"))["jobs"]
    run = next(step for step in jobs["build"]["steps"] if step.get("name") == "Smoke final macOS DMG")["run"]
    lines = [line for line in run.replace("\\\n", " ").splitlines()
             if ENTRY in line and not line.lstrip().startswith("#")]
    assert len(lines) == 1, "one entry invocation"
    argv = shlex.split(lines[0])
    assert argv[:5] == ["HOME=$HOME_DIR", ENTRY, "-I", "-B", "-c"], "isolated, no user site, a command only"
    code, args = argv[5], argv[6:]
    assert args == [ENTRY, PLAIN_PYTHON]
    assert "import os, sys, webview, objc, AppKit, WebKit, PyObjCTools.AppHelper;" in code
    for launch in ("launcher", "webview.start", "create_window", "main("):
        assert launch not in code
    assert run.index(lines[0].split(" -I ", 1)[0]) < run.index("codesign --verify"), "before the signing proofs"

    stubs = tmp_path / "stubs"
    for module in ("webview/__init__.py", "PyObjCTools/__init__.py", "PyObjCTools/AppHelper.py",
                   "objc.py", "AppKit.py", "WebKit.py"):
        (stubs / module).parent.mkdir(parents=True, exist_ok=True)
        (stubs / module).write_text("", encoding="utf-8")
    python, base = sys.executable, getattr(sys, "_base_executable", sys.executable)

    def check(entry: str, plain: str) -> subprocess.CompletedProcess:
        return subprocess.run([python, "-B", "-c", code, entry, plain], cwd=stubs, capture_output=True, text=True,
                              env=dict(os.environ, PYTHONPATH=str(stubs)))

    assert check(python, base).returncode == 0, check(python, base).stderr
    other = str(stubs / "objc.py")
    for entry, plain in ((python, other), (other, base)):
        refused = check(entry, plain)
        assert refused.returncode != 0 and "AssertionError" in refused.stderr, (entry, plain)
