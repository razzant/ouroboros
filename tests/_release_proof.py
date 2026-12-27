"""One synthetic release, and its assembly by scripts/release_proof.py, for the suites that test the release proof:
test_release_proof.py, test_release_proof_macos.py and test_release_verdict.py."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

from scripts import release_proof_macos

REPO = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "release_proof", REPO / "scripts" / "release_proof.py"
)
assert SPEC and SPEC.loader
release_proof = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(release_proof)

SIGNER = "0123456789ABCDEF0123456789ABCDEF01234567"  # synthetic SHA-1 thumbprint
GREEN_GATES = [f"{name}=success" for name in release_proof.RELEASE_GATES]
CATALOG = release_proof.WINDOWS_SIGNING_CATALOG
# What a macOS receipt must record, spelled out apart from the code that requires it.
MACOS_APP_CHECKS = {
    "installedApp": {"install": "passed", "chat": "passed", "stop": "passed", "skill_install": "passed",
                     "panic": "passed", "update": "passed"},
    "taggedCode": {"stop_review_race": "passed"},
}
GIT_SOURCES = b"the corresponding source of the Git the desktop builds carry"
WINDOWS_GIT_SOURCE_NAME = "git-sources-windows-9.9.windows.1.tar"
WINDOWS_GIT_SOURCES = b"corresponding source packages for MinGit"


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _signed_zip(path: Path) -> list[dict]:
    """A final ZIP holding the catalogued executables, and the signing job's record of them."""
    record = []
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("Ouroboros/_internal/other.dll", b"not catalogued")
        for entry in CATALOG["files"]:
            signed = b"signed " + entry["path"].encode()
            archive.writestr(entry["path"], signed)
            record.append({"path": entry["path"], "sha256": hashlib.sha256(signed).hexdigest(),
                           "unsignedSha256": entry.get("upstreamSha256") or "e" * 64})
    return record


def _verdict(tmp_path: Path, *, flaky=(), accepted=(), failed=(), not_run=(), missing=(), earlier_attempts=()) -> Path:
    """The `test-verdict` job's table where ci.yml's release step reads it."""
    path = tmp_path / "release-verdict" / "test-verdict.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"flaky": list(flaky), "accepted": list(accepted), "failed": list(failed),
                                "not_run": list(not_run), "missing": list(missing),
                                "earlier_attempts": list(earlier_attempts)}), encoding="utf-8")
    return path


def _git_pin(tmp_path: Path) -> Path:
    """The fixture's Git pin, where the release step's default --git-pin finds it when it runs in tmp_path."""
    return tmp_path / "scripts" / "git_standalone_pin.json"


def _fixture_release(
    tmp_path: Path, version: str = "6.87.5", signer: str = "", notarized: bool = True
) -> tuple[Path, Path, Path]:
    release_dir = tmp_path / "release"
    release_dir.mkdir()
    _git_pin(tmp_path).parent.mkdir()
    _git_pin(tmp_path).write_text(json.dumps({"git_version": "9.9", "sources": {
        "dugite": {"archive": "git-sources-macos-linux-9.9.tar", "label": "macOS and Linux", "release": True,
                   "size_bytes": len(GIT_SOURCES), "sha256": hashlib.sha256(GIT_SOURCES).hexdigest()},
        "mingit": {"archive": WINDOWS_GIT_SOURCE_NAME, "label": "Windows", "release": True,
                   "size_bytes": len(WINDOWS_GIT_SOURCES),
                   "sha256": hashlib.sha256(WINDOWS_GIT_SOURCES).hexdigest()}}}), encoding="utf-8")
    (release_dir / "git-sources-macos-linux-9.9.tar").write_bytes(GIT_SOURCES)
    (release_dir / WINDOWS_GIT_SOURCE_NAME).write_bytes(WINDOWS_GIT_SOURCES)
    native = release_dir / f"native-sources-linux-{version}.tar.gz"
    native.write_bytes(gzip.compress(b"matching GTK and WebKit source packages and build inputs"))
    (release_dir / f"{native.name}.sha256").write_text(f"{_digest(native)}  {native.name}\n", encoding="utf-8")
    version_file = tmp_path / "VERSION"
    version_file.write_text(f"{version}\n", encoding="utf-8")
    readme = tmp_path / "README.md"
    readme.write_text(
        "## Version History\n\n"
        "| Version | Date | Description |\n"
        "|---|---|---|\n"
        f"| {version} | 2026-08-01 | **A clear release note.** |\n",
        encoding="utf-8",
    )
    for proof_id, name_factory in release_proof.PROOF_IDS.items():
        artifact = release_dir / name_factory(version)
        artifact.write_bytes(f"archive:{proof_id}".encode())
        receipt = {
            "schemaVersion": 1,
            "kind": "packaged_artifact_smoke",
            "status": "passed",
            "proofId": proof_id,
            "artifact": artifact.name,
            "sha256": _digest(artifact),
            "sourceCommit": "a" * 40,
            "releaseTag": f"v{version}",
            "checks": sorted(release_proof.REQUIRED_SMOKE_CHECKS[proof_id]),
        }
        if proof_id == release_proof.AUTHENTICODE_PROOF_ID:
            receipt["authenticode"] = {"status": "unsigned"}
            if signer:
                receipt["checks"] = sorted(
                    {*receipt["checks"], *release_proof.AUTHENTICODE_SMOKE_CHECKS}
                )
                receipt["authenticode"] = {
                    "status": "signed", "signerThumbprint": signer, "publisher": "Example Publisher",
                    "files": _signed_zip(tmp_path / "signed-fixture.zip"),
                    "pythonUpstream": CATALOG["pythonUpstream"],
                }
        if proof_id == release_proof.INSTALLER_AUTHENTICODE_PROOF_ID:
            receipt["authenticode"] = {"status": "unsigned"}
            if signer:
                receipt["checks"] = sorted(
                    {*receipt["checks"], *release_proof.INSTALLER_AUTHENTICODE_SMOKE_CHECKS}
                )
                receipt["authenticode"] = {
                    "status": "signed", "signerThumbprint": signer, "publisher": "Example Publisher",
                    "installer": {
                        "name": artifact.name,
                        "unsignedSha256": "d" * 64,
                        "sha256": _digest(artifact),
                    },
                }
        if proof_id == release_proof.NOTARIZATION_PROOF_ID:
            receipt["appChecks"] = MACOS_APP_CHECKS
            receipt["notarization"] = {"status": "not_notarized"}
            if notarized:
                receipt["checks"] = sorted(
                    {*receipt["checks"], *release_proof_macos.NOTARIZATION_SMOKE_CHECKS}
                )
                receipt["notarization"] = {"status": "notarized"}
        (release_dir / f"release-smoke-{proof_id}.json").write_text(
            json.dumps(receipt), encoding="utf-8"
        )
        (release_dir / f"sbom-{proof_id}.cdx.json").write_text(
            json.dumps(
                {
                    "bomFormat": "CycloneDX",
                    "specVersion": "1.6",
                    "serialNumber": f"urn:uuid:{proof_id}",
                }
            ),
            encoding="utf-8",
        )
    return release_dir, version_file, readme


def _assemble_windows(tmp_path: Path, release_dir: Path, version_file: Path, readme: Path,
                      signer: str, *, repository: str = "razzant/ouroboros", event: str = "push") -> tuple[dict, str]:
    """Run the release consumer with one Windows signing configuration."""
    notes = tmp_path / "notes.md"
    release_proof.command_assemble(argparse.Namespace(
        test_verdict=_verdict(tmp_path), directory=release_dir, version_file=version_file, readme=readme,
        git_pin=_git_pin(tmp_path),
        repository=repository, tag="v6.87.5", commit="a" * 40,
        run_url="https://example.test/run", event=event, previous_tag=None, generated_at=None,
        notes_output=notes, android_build_result="success",
        android_attestation_result="success", gate_result=GREEN_GATES, windows_signer_thumbprint=signer,
        github_output=None))
    evidence = json.loads((release_dir / "release-evidence.json").read_text(encoding="utf-8"))
    windows = next(row for row in evidence["artifacts"] if row["proofId"] == "windows-x64")
    return windows, notes.read_text(encoding="utf-8")


def _run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-S", str(REPO / "scripts" / "release_proof.py"), *args],
        cwd=REPO, capture_output=True, text=True, check=False,
    )


def _gate_env(jobs, results=None):
    """The release step's own RELEASE_GATE_RESULTS template with each job's result (default success)."""
    step = next(step for step in jobs["release"]["steps"]
                if step.get("name") == "Assemble release proof capsule and notes")
    return re.sub(r"\$\{\{ needs\.([\w-]+)\.result \}\}",
                  lambda match: (results or {}).get(match.group(1), "success"), step["env"]["RELEASE_GATE_RESULTS"])
