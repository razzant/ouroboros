from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.util
import io
import json
import os
import re
import runpy
import shlex
import shutil
import ssl
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from unittest.mock import Mock, call

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "release_proof", REPO / "scripts" / "release_proof.py"
)
assert SPEC and SPEC.loader
release_proof = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(release_proof)


def test_release_proof_remains_runnable_without_installed_package():
    result = subprocess.run(
        [sys.executable, "-S", str(REPO / "scripts" / "release_proof.py"), "--help"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


SIGNER = "0123456789ABCDEF0123456789ABCDEF01234567"  # synthetic SHA-1 thumbprint
GREEN_GATES = [f"{name}=success" for name in release_proof.RELEASE_GATES]
CATALOG = release_proof.WINDOWS_SIGNING_CATALOG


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


GIT_SOURCES = b"the corresponding source of the Git the desktop builds carry"
WINDOWS_GIT_SOURCE_NAME = "git-sources-windows-9.9.windows.1.tar"
WINDOWS_GIT_SOURCES = b"corresponding source packages for MinGit"


def _git_pin(tmp_path: Path) -> Path:
    """The fixture's Git pin, where the release step's default --git-pin finds it when it runs in tmp_path."""
    return tmp_path / "scripts" / "git_standalone_pin.json"


def _fixture_release(
    tmp_path: Path, version: str = "6.87.5", signer: str = "", notarized: bool = False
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
            receipt["notarization"] = {"status": "not_notarized"}
            if notarized:
                receipt["checks"] = sorted(
                    {*receipt["checks"], *release_proof.NOTARIZATION_SMOKE_CHECKS}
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


def test_locate_artifact_requires_exactly_one_archive(tmp_path: Path):
    one = tmp_path / "Ouroboros-1.0.0.dmg"
    one.write_bytes(b"one")
    assert release_proof.locate_artifact(tmp_path) == one
    (tmp_path / "Ouroboros-1.0.0.zip").write_bytes(b"two")
    with pytest.raises(ValueError, match="exactly one"):
        release_proof.locate_artifact(tmp_path)


def test_locate_artifact_ignores_companion_linux_and_windows_installer_assets(tmp_path: Path):
    archive = tmp_path / "Ouroboros-1.0.0-linux-x86_64.tar.gz"
    archive.write_bytes(b"archive")
    (tmp_path / "ouroboros_1.0.0_amd64.deb").write_bytes(b"deb")
    (tmp_path / "ouroboros-1.0.0-1.x86_64.rpm").write_bytes(b"rpm")
    (tmp_path / "ouroboros-1.0.0-1.red80.x86_64.rpm").write_bytes(b"rpm")
    (tmp_path / "Ouroboros-1.0.0-linux-x86_64.AppImage").write_bytes(b"appimage")
    setup = tmp_path / "Ouroboros-Setup-1.0.0-windows-x64.exe"
    setup.write_bytes(b"setup")
    assert release_proof.locate_artifact(tmp_path) == archive
    assert release_proof.locate_artifact(tmp_path, suffixes=(".exe",)) == setup


def test_assemble_binds_every_asset_smoke_and_sbom(tmp_path: Path):
    release_dir, version_file, readme = _fixture_release(tmp_path, signer=SIGNER)
    notes = tmp_path / "notes.md"
    args = argparse.Namespace(
        test_verdict=_verdict(tmp_path), directory=release_dir,
        version_file=version_file,
        readme=readme, git_pin=_git_pin(tmp_path),
        repository="razzant/ouroboros",
        tag="v6.87.5",
        commit="a" * 40,
        run_url="https://github.com/razzant/ouroboros/actions/runs/1",
        previous_tag="v6.87.4",
        generated_at="2026-08-02T00:00:00+00:00",
        android_build_result="success",
        android_attestation_result="success",
        gate_result=GREEN_GATES, windows_signer_thumbprint=SIGNER,
        github_output=tmp_path / "github-output",
        notes_output=notes,
    )
    release_proof.command_assemble(args)

    evidence = json.loads((release_dir / "release-evidence.json").read_text())
    assert evidence["source"]["commit"] == "a" * 40
    assert len(evidence["artifacts"]) == 10
    assert evidence["experimentalAndroid"]["status"] == "verified"
    upload = json.loads(args.github_output.read_text(encoding="utf-8").split("=", 1)[1]).splitlines()
    assert len(upload) == 35
    native = release_dir / "native-sources-linux-6.87.5.tar.gz"
    assert evidence["linuxNativeSource"] == {"name": native.name, "size": native.stat().st_size, "sha256": _digest(native)}
    assert native.as_posix() in upload and native.as_posix() + ".sha256" not in upload
    assert {row["name"] for row in evidence["gitSources"]} == {"git-sources-macos-linux-9.9.tar", WINDOWS_GIT_SOURCE_NAME}
    assert {(release_dir / row["name"]).as_posix() for row in evidence["gitSources"]} <= set(upload)
    assert {Path(path).name for path in upload} >= {row["name"] for row in evidence["artifacts"]}
    assert {row["proofId"] for row in evidence["artifacts"]} == set(
        release_proof.PROOF_IDS
    )
    assert {row["name"] for row in evidence["artifacts"]} >= {
        "ouroboros_6.87.5_amd64.deb",
        "ouroboros-6.87.5-1.x86_64.rpm",
        "ouroboros-6.87.5-1.red80.x86_64.rpm",
        "Ouroboros-6.87.5-linux-x86_64.AppImage",
        "Ouroboros-Setup-6.87.5-windows-x64.exe",
    }
    # Each platform has a package, smoke receipt and SBOM. Source archives are separate.
    checksum_lines = (release_dir / "SHA256SUMS").read_text().splitlines()
    assert len(checksum_lines) == 3 * len(release_proof.PROOF_IDS) + 3
    assert f"{_digest(native)}  {native.name}" in checksum_lines
    assert all(f"{row['sha256']}  {row['name']}" in checksum_lines for row in evidence["gitSources"])
    assert checksum_lines == sorted(checksum_lines, key=lambda line: line.split("  ", 1)[1])
    notes_text = notes.read_text()
    assert "A clear release note." in notes_text
    assert "## Download" in notes_text
    assert "verification evidence, not additional installers" in notes_text
    assert "the Linux native source archive and each installer, SBOM and smoke receipt." in notes_text
    assert "It also covers the bundled Git sources." in notes_text
    assert f"https://github.com/razzant/ouroboros/releases/download/v6.87.5/{native.name}" in notes_text
    assert "Each installable platform artifact has GitHub build provenance" in notes_text
    assert "/releases/latest" not in notes_text
    for proof_id in release_proof.PROOF_IDS:
        assert release_proof.release_asset_download_url(
            proof_id,
            "6.87.5",
            repository="razzant/ouroboros",
        ) in notes_text
    assert "v6.87.4...v6.87.5" in notes_text
    assert evidence["workflow"]["gates"][:len(GREEN_GATES)] == [
        {"name": name, "status": "success"} for name in release_proof.RELEASE_GATES]
    assert evidence["workflow"]["testVerdict"] == {"flaky": [], "accepted": [], "missing": [], "earlier_attempts": []}
    assert "passed the full test matrix" in notes_text and "Not every test job passed" not in notes_text
    commands = evidence["verification"]["attestationCommands"]
    assert len(commands) == 2
    assert all("--source-digest " + "a" * 40 in command for command in commands)
    assert all("--source-ref refs/tags/v6.87.5" in command for command in commands)
    assert "--predicate-type https://cyclonedx.org/bom" in commands[1]


def test_prerelease_notes_link_to_the_exact_prerelease_assets(tmp_path: Path):
    version = "6.87.5-rc.1"
    release_dir, version_file, readme = _fixture_release(tmp_path, version=version, signer=SIGNER)
    notes = tmp_path / "notes.md"
    args = argparse.Namespace(
        test_verdict=_verdict(tmp_path), directory=release_dir,
        version_file=version_file,
        readme=readme, git_pin=_git_pin(tmp_path),
        repository="razzant/ouroboros",
        tag=f"v{version}",
        commit="a" * 40,
        run_url="https://github.com/razzant/ouroboros/actions/runs/1",
        previous_tag="v6.87.4",
        generated_at="2026-08-02T00:00:00+00:00",
        android_build_result="success",
        android_attestation_result="success",
        gate_result=GREEN_GATES, windows_signer_thumbprint=SIGNER,
        github_output=None,
        notes_output=notes,
    )

    release_proof.command_assemble(args)

    text = notes.read_text(encoding="utf-8")
    assert f"/releases/download/v{version}/" in text
    assert "/releases/latest" not in text


def test_assemble_rejects_smoke_digest_drift(tmp_path: Path):
    release_dir, version_file, readme = _fixture_release(tmp_path, signer=SIGNER)
    receipt_path = release_dir / "release-smoke-macos-arm64.json"
    receipt = json.loads(receipt_path.read_text())
    receipt["sha256"] = "0" * 64
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    args = argparse.Namespace(
        test_verdict=_verdict(tmp_path), directory=release_dir,
        version_file=version_file,
        readme=readme, git_pin=_git_pin(tmp_path),
        repository="razzant/ouroboros",
        tag="v6.87.5",
        commit="a" * 40,
        run_url="https://example.test/run",
        previous_tag=None,
        generated_at="2026-08-02T00:00:00+00:00",
        android_build_result="success",
        android_attestation_result="success",
        gate_result=GREEN_GATES, windows_signer_thumbprint=SIGNER,
        github_output=None,
        notes_output=tmp_path / "notes.md",
    )
    with pytest.raises(ValueError, match="not bound"):
        release_proof.command_assemble(args)


@pytest.mark.parametrize("failure", ["failure", "cancelled", "skipped", "missing", "partial", "digest", "smoke", "sbom", "attestation"])
def test_unavailable_android_pair_keeps_verified_desktop_release(tmp_path, failure):
    release_dir, version_file, readme = _fixture_release(tmp_path, signer=SIGNER)
    build_result = failure if failure in {"failure", "cancelled", "skipped"} else "success"
    attestation_result = "failure" if failure == "attestation" else "success"
    apk = release_dir / release_proof.release_asset_name("android-apk", "6.87.5")
    if failure == "missing":
        for proof_id in release_proof.ANDROID_DOWNLOAD_IDS:
            for path in (release_dir / release_proof.release_asset_name(proof_id, "6.87.5"),
                         release_dir / f"release-smoke-{proof_id}.json", release_dir / f"sbom-{proof_id}.cdx.json"):
                path.unlink()
    elif failure == "partial":
        apk.unlink()
    elif failure == "digest":
        apk.write_bytes(b"different APK bytes")
    elif failure == "smoke":
        path = release_dir / "release-smoke-android-apk.json"
        receipt = json.loads(path.read_text(encoding="utf-8"))
        receipt["checks"] = []
        path.write_text(json.dumps(receipt), encoding="utf-8")
    elif failure == "sbom":
        (release_dir / "sbom-android-apk.cdx.json").write_text("{}", encoding="utf-8")
    output, notes = tmp_path / "github-output", tmp_path / "notes.md"
    args = argparse.Namespace(test_verdict=_verdict(tmp_path), directory=release_dir, version_file=version_file, readme=readme,
        git_pin=_git_pin(tmp_path),
        repository="razzant/ouroboros", tag="v6.87.5", commit="a" * 40,
        run_url="https://example.test/failed-run", previous_tag=None, generated_at=None,
        notes_output=notes, android_build_result=build_result,
        android_attestation_result=attestation_result,
        gate_result=GREEN_GATES, windows_signer_thumbprint=SIGNER, github_output=output)
    release_proof.command_assemble(args)
    evidence = json.loads((release_dir / "release-evidence.json").read_text(encoding="utf-8"))
    assert {row["proofId"] for row in evidence["artifacts"]} == set(release_proof.DESKTOP_DOWNLOAD_IDS)
    assert evidence["experimentalAndroid"]["status"] == "unavailable"
    assert evidence["experimentalAndroid"]["buildResult"] == build_result
    assert evidence["experimentalAndroid"]["reason"]
    assert next(row for row in evidence["workflow"]["gates"] if row["name"] == "android-build")["status"] == build_result
    assert len((release_dir / "SHA256SUMS").read_text(encoding="utf-8").splitlines()) == 27
    upload = json.loads(output.read_text(encoding="utf-8").split("=", 1)[1]).splitlines()
    assert len(upload) == 29
    assert (release_dir / "native-sources-linux-6.87.5.tar.gz").as_posix() in upload
    assert not any("android" in Path(path).name for path in upload)
    text = notes.read_text(encoding="utf-8")
    assert "Android artifacts are unavailable" in text and args.run_url in text
    assert "-android.apk]" not in text and "-android-arm64.tar.gz]" not in text
    assert "Ouroboros-6.87.5.dmg" in text
    remote = tmp_path / "remote.json"
    rows = [{"name": Path(path).name, "size": Path(path).stat().st_size,
             "digest": "sha256:" + _digest(Path(path))} for path in upload]
    remote.write_text(json.dumps({"assets": rows}), encoding="utf-8")
    release_proof.command_verify_uploaded(argparse.Namespace(test_verdict=_verdict(tmp_path), directory=release_dir, metadata=remote))
    rows.append({"name": apk.name, "size": 1, "digest": "sha256:unverified"})
    remote.write_text(json.dumps({"assets": rows}), encoding="utf-8")
    with pytest.raises(ValueError, match="uploaded asset set"):
        release_proof.command_verify_uploaded(argparse.Namespace(test_verdict=_verdict(tmp_path), directory=release_dir, metadata=remote))


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("proofId", "linux-x86_64", "identity"),
        ("sourceCommit", "b" * 40, "identity"),
        ("releaseTag", "v6.87.4", "identity"),
        ("checks", ["packaged_cli_help"], "missing required checks"),
    ],
)
def test_assemble_rejects_unbound_or_incomplete_smoke_receipt(
    tmp_path: Path, field: str, value: object, message: str
):
    release_dir, version_file, readme = _fixture_release(tmp_path, signer=SIGNER)
    receipt_path = release_dir / "release-smoke-macos-arm64.json"
    receipt = json.loads(receipt_path.read_text())
    receipt[field] = value
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    args = argparse.Namespace(
        test_verdict=_verdict(tmp_path), directory=release_dir,
        version_file=version_file,
        readme=readme, git_pin=_git_pin(tmp_path),
        repository="razzant/ouroboros",
        tag="v6.87.5",
        commit="a" * 40,
        run_url="https://example.test/run",
        previous_tag=None,
        generated_at="2026-08-02T00:00:00+00:00",
        android_build_result="success",
        android_attestation_result="success",
        gate_result=GREEN_GATES, windows_signer_thumbprint=SIGNER,
        github_output=None,
        notes_output=tmp_path / "notes.md",
    )
    with pytest.raises(ValueError, match=message):
        release_proof.command_assemble(args)


def test_assemble_rejects_tag_version_mismatch(tmp_path: Path):
    release_dir, version_file, readme = _fixture_release(tmp_path)
    args = argparse.Namespace(
        test_verdict=_verdict(tmp_path), directory=release_dir,
        version_file=version_file,
        readme=readme, git_pin=_git_pin(tmp_path),
        repository="razzant/ouboros",
        tag="v6.87.6",
        commit="a" * 40,
        run_url="https://example.test/run",
        previous_tag=None,
        generated_at=None,
        android_build_result="success",
        android_attestation_result="success",
        gate_result=GREEN_GATES, windows_signer_thumbprint="",
        github_output=None,
        notes_output=tmp_path / "notes.md",
    )
    with pytest.raises(ValueError, match="tag/version mismatch"):
        release_proof.command_assemble(args)


def test_verify_uploaded_requires_exact_names_sizes_and_digests(tmp_path: Path):
    release_dir, version_file, readme = _fixture_release(tmp_path, signer=SIGNER)
    release_proof.command_assemble(argparse.Namespace(
        test_verdict=_verdict(tmp_path), directory=release_dir, version_file=version_file, readme=readme,
        git_pin=_git_pin(tmp_path),
        repository="razzant/ouroboros", tag="v6.87.5", commit="a" * 40,
        run_url="https://example.test/run", previous_tag=None, generated_at=None,
        notes_output=tmp_path / "notes.md", android_build_result="success",
        android_attestation_result="success",
        gate_result=GREEN_GATES, windows_signer_thumbprint=SIGNER, github_output=None))
    metadata = tmp_path / "remote.json"
    native = "native-sources-linux-6.87.5.tar.gz"
    metadata.write_text(json.dumps({"assets": [
        {"name": path.name, "size": path.stat().st_size, "digest": "sha256:" + _digest(path)}
        for path in release_dir.iterdir() if path.name != native + ".sha256"
    ]}), encoding="utf-8")
    release_proof.command_verify_uploaded(argparse.Namespace(test_verdict=_verdict(tmp_path), directory=release_dir, metadata=metadata))
    original = metadata.read_text(encoding="utf-8")
    for change, message in [({"size": 1}, "size mismatch"), ({"digest": "sha256:" + "0" * 64}, "digest mismatch"),
                            (None, "asset set differs")]:
        draft = json.loads(original)
        row = next(item for item in draft["assets"] if item["name"] == native)
        if change:
            row.update(change)
        else:
            draft["assets"].remove(row)
        metadata.write_text(json.dumps(draft), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            release_proof.command_verify_uploaded(argparse.Namespace(directory=release_dir, metadata=metadata))
    metadata.write_text(original, encoding="utf-8")
    proof = release_dir / "release-evidence.json"
    original_proof = proof.read_bytes()
    for change in ({"size": 1}, {"sha256": "0" * 64}):
        evidence = json.loads(original_proof)
        evidence["linuxNativeSource"].update(change)
        proof.write_text(json.dumps(evidence), encoding="utf-8")
        draft = json.loads(original)
        row = next(item for item in draft["assets"] if item["name"] == proof.name)
        row.update(size=proof.stat().st_size, digest="sha256:" + _digest(proof))
        metadata.write_text(json.dumps(draft), encoding="utf-8")
        with pytest.raises(ValueError, match="release evidence mismatch"):
            release_proof.command_verify_uploaded(argparse.Namespace(directory=release_dir, metadata=metadata))
    proof.write_bytes(original_proof)
    metadata.write_text(original, encoding="utf-8")
    installer = release_dir / release_proof.release_asset_name("macos-arm64", "6.87.5")
    installer_bytes = installer.read_bytes()
    installer.write_bytes(installer_bytes.upper())
    with pytest.raises(ValueError, match=f"digest mismatch for {re.escape(installer.name)}"):
        release_proof.command_verify_uploaded(argparse.Namespace(test_verdict=_verdict(tmp_path), directory=release_dir, metadata=metadata))
    installer.write_bytes(installer_bytes)
    asset = release_dir / WINDOWS_GIT_SOURCE_NAME
    asset.write_bytes(asset.read_bytes().upper())
    with pytest.raises(ValueError, match=f"digest mismatch for {re.escape(WINDOWS_GIT_SOURCE_NAME)}"):
        release_proof.command_verify_uploaded(argparse.Namespace(test_verdict=_verdict(tmp_path), directory=release_dir, metadata=metadata))
    remote = json.loads(metadata.read_text(encoding="utf-8"))  # a draft without just the Windows sources is incomplete
    metadata.write_text(json.dumps({"assets": [row for row in remote["assets"]
                                               if row["name"] != WINDOWS_GIT_SOURCE_NAME]}), encoding="utf-8")
    with pytest.raises(ValueError, match="uploaded asset set differs"):
        release_proof.command_verify_uploaded(argparse.Namespace(directory=release_dir, metadata=metadata))


@pytest.mark.parametrize("fault", ["missing", "wrong_version", "no_digest", "wrong_name", "different_bytes", "empty"])
def test_linux_native_sources_must_match_the_build_before_assembly(tmp_path, fault):
    directory, version, readme = _fixture_release(tmp_path, signer=SIGNER)
    source = directory / "native-sources-linux-6.87.5.tar.gz"
    checksum = directory / f"{source.name}.sha256"
    if fault == "missing":
        source.unlink()
    elif fault == "wrong_version":
        source.rename(directory / "native-sources-linux-6.87.4.tar.gz")
    elif fault == "no_digest":
        checksum.unlink()
    elif fault == "wrong_name":
        checksum.write_text(f"{_digest(source)}  old.tar.gz\n", encoding="utf-8")
    elif fault == "different_bytes":
        source.write_bytes(b"!" + source.read_bytes()[1:])
    else:
        source.write_bytes(b"")
        checksum.write_text(f"{_digest(source)}  {source.name}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="native-sources-linux"):
        _assemble_windows(tmp_path, directory, version, readme, signer=SIGNER)
    assert not (directory / "release-evidence.json").exists()
    assert not (directory / "SHA256SUMS").exists()


def test_release_publishes_the_pinned_git_sources_and_refuses_other_bytes(tmp_path: Path):
    release_dir, version_file, readme = _fixture_release(tmp_path, signer=SIGNER)
    _, notes = _assemble_windows(tmp_path, release_dir, version_file, readme, signer=SIGNER)
    evidence = json.loads((release_dir / "release-evidence.json").read_text(encoding="utf-8"))
    assert evidence["schemaVersion"] == 6 and evidence["gitSources"] == [{
        "name": "git-sources-macos-linux-9.9.tar", "size": len(GIT_SOURCES), "layout": "dugite",
        "sha256": hashlib.sha256(GIT_SOURCES).hexdigest(), "label": "macOS and Linux", "gitVersion": "9.9"}, {
        "name": WINDOWS_GIT_SOURCE_NAME, "size": len(WINDOWS_GIT_SOURCES), "layout": "mingit",
        "sha256": hashlib.sha256(WINDOWS_GIT_SOURCES).hexdigest(), "label": "Windows", "gitVersion": "9.9"}]
    for row in evidence["gitSources"]:
        assert (f"`{row['name']}` is the corresponding source (GNU GPL version 2) of the Git 9.9 "
                f"that the {row['label']} builds carry") in notes
        archive = release_dir / row["name"]
        good = archive.read_bytes()
        archive.write_bytes(good[:-1] + b"!")
        with pytest.raises(ValueError, match=f"{re.escape(archive.name)} is not the archive .* pins"):
            _assemble_windows(tmp_path, release_dir, version_file, readme, signer=SIGNER)
        archive.unlink()
        with pytest.raises(ValueError, match=f"missing the Git source archive {re.escape(archive.name)}"):
            _assemble_windows(tmp_path, release_dir, version_file, readme, signer=SIGNER)
        archive.write_bytes(good)
    pin = json.loads(_git_pin(tmp_path).read_text(encoding="utf-8"))
    pin["sources"]["mingit"].update(size_bytes=None, sha256=None)  # no archive can satisfy an unpinned source set
    _git_pin(tmp_path).write_text(json.dumps(pin), encoding="utf-8")
    with pytest.raises(ValueError, match=f"{re.escape(WINDOWS_GIT_SOURCE_NAME)} is not the archive"):
        _assemble_windows(tmp_path, release_dir, version_file, readme, signer=SIGNER)


def test_git_sources_have_one_producer_per_archive_and_stay_out_of_windows_packaging():
    """Only one POSIX leg transfers its archive; Windows sources are produced after the ZIP is final."""
    jobs = yaml.safe_load((REPO / ".github/workflows/ci.yml").read_text(encoding="utf-8"))["jobs"]
    steps = {step.get("name"): step for step in jobs["build"]["steps"] + jobs["windows-proof"]["steps"]}
    sources = steps["Upload the Git sources"]
    assert sources["if"] == "matrix.os == 'ubuntu-latest'" and sources["with"]["name"].startswith("ouroboros-")
    assert set(sources["with"]["path"].split()) == {"dist/git-sources-*.tar", "dist/git-sources-*.tar.sha256"}
    assert "git-sources" not in steps["Upload build artifact"]["with"]["path"]  # the macOS leg's copy stays home
    assert "git-sources" not in steps["Upload Windows release asset and proof"]["with"]["path"]
    release_steps = {step.get("name"): step for step in jobs["release"]["steps"]}
    assert "windows-proof" in jobs["release"]["needs"] and jobs["release"]["runs-on"] == "ubuntu-latest"
    order = list(release_steps)
    assert (order.index("Download release artifacts (exclude unsigned build handoff)")
            < order.index("Capture the Windows Git sources") < order.index("Assemble release proof capsule and notes"))
    assembled = release_steps["Assemble release proof capsule and notes"]["run"]
    assert "--git-pin" not in assembled and (REPO / "scripts" / "git_standalone_pin.json").is_file()


def test_linux_package_smoke_pins_third_party_vendor_images_by_digest():
    script = (REPO / "scripts/smoke_linux_packages.sh").read_text(encoding="utf-8")
    assert re.search(r'^ASTRA_IMAGE="registry\.astralinux\.ru/library/astra/ubi18@sha256:[0-9a-f]{64}"$',
                     script, re.MULTILINE)
    assert (REPO / "scripts/redos-ubi8.pin").read_text(encoding="ascii").split() == [
        "registry.red-soft.ru/ubi8/ubi@sha256:7ab4f904e704cc3538f384897f91a69cf0c8980ba1c3476357d33c3799062384",
        "sha256:a3493f3c4808a1d7872ba7865bee2bee12caecd0ba5a1a0f58e7d368a24257fe",
    ]


@pytest.mark.skipif(os.name != "posix" or not shutil.which("bash"), reason="POSIX packaging script")
@pytest.mark.parametrize("lane,cache,platform,digests,deb_rc,rpm_rc,expected,rc", [
    ("vendor", "miss", "linux/amd64", "match", 0, 0, ["apt-get", "dnf"], 0),
    ("vendor", "repo", "linux/amd64", "match", 0, 0, ["apt-get", "dnf"], 0),
    ("vendor", "config", "linux/amd64", "match", 0, 0, ["apt-get", "dnf"], 0),
    ("vendor", "repo", "linux/arm64", "match", 0, 0, [], 1),
    ("vendor", "repo", "linux/amd64", "none", 0, 0, [], 1),
    ("vendor", "repo", "linux/amd64", "match", 23, 0, ["apt-get"], 23),
    ("vendor", "repo", "linux/amd64", "match", 0, 29, ["apt-get", "dnf"], 29),
    ("redos-ci", "miss", "linux/amd64", "match", 0, 0, ["dnf"], 0),
    ("redos-ci", "config", "linux/amd64", "match", 0, 0, ["dnf"], 0),
])
def test_vendor_package_command_checks_identity_and_propagates_failure(
    tmp_path, lane, cache, platform, digests, deb_rc, rpm_rc, expected, rc
):
    for name in ("dirname", "grep"):
        (tmp_path / name).symlink_to(shutil.which(name))
    red_ref, red_id = (REPO / "scripts/redos-ubi8.pin").read_text(encoding="ascii").split()
    astra_ref = re.search(r'^ASTRA_IMAGE="([^"]+)"', (REPO / "scripts/smoke_linux_packages.sh").read_text(encoding="utf-8"), re.M)[1]
    docker = tmp_path / "docker"
    docker.write_text(r'''#!/bin/sh
set -eu
case "$1:$2" in
    image:inspect)
        if [ "$#" -eq 3 ]; then
            case "$CACHE:$3" in
                repo:registry.*|config:registry.astralinux.ru/*|config:sha256:*) exit 0 ;;
                *) exit 1 ;;
            esac
        fi
        case "$4" in
            '{{range .RepoDigests}}{{println .}}{{end}}') if [ "$DIGESTS" = match ]; then echo "$5"; fi ;;
            '{{.Os}}/{{.Architecture}} {{.Id}}')
                case "$5" in
                    registry.astralinux.ru/*) id=$ASTRA_ID ;;
                    localhost/redos-smoke:*) [ -f "$TRACE/loaded" ] || exit 32; id=$LOADED_ID ;;
                    *) id=$RED_ID ;;
                esac
                echo "$PLATFORM $id" ;;
            *) exit 32 ;;
        esac ;;
    pull:*) echo "$2" >> "$TRACE/pulls" ;;
    image:load) IFS= read -r archive && [ "$archive" = fixture ] && : > "$TRACE/loaded" ;;
    run:--rm)
        [ "$3" = --pull=never ] && [ "$4" = --mount ] && [ "$6" = --volume ] && [ "$9" = sh ] || exit 33
        echo "$5" >> "$TRACE/mounts"
        echo "$8" >> "$TRACE/images"
        shift 9
        status=0
        /bin/sh "$@" || status=$?
        # A stub exits 80 after recording a successful install. Nothing later in the container runs.
        if [ "$status" -eq 80 ]; then exit 0; fi
        exit "$status" ;;
    *) exit 34 ;;
esac
''', encoding="utf-8")
    docker.chmod(0o755)
    writer = tmp_path / "python3"
    writer.write_text('#!/bin/sh\n[ "$1" = -I ] && [ "${2##*/}" = ci_redos_image.py ] && echo fixture\n')
    writer.chmod(0o755)
    install = tmp_path / "apt-get"
    install.write_text(r'''#!/bin/sh
set -eu
if [ "$1" = update ]; then exit 0; fi
name=${0##*/}
printf '%s\n' "$@" > "$TRACE/$name.args"
case "$name" in apt-get) status=$DEB_RC ;; dnf) status=$RPM_RC ;; *) exit 35 ;; esac
if [ "$status" -eq 0 ]; then exit 80; fi
exit "$status"
''', encoding="utf-8")
    install.chmod(0o755)
    (tmp_path / "dnf").symlink_to(install)
    packages = tmp_path / 'built packages, "release"'
    packages.mkdir()
    deb, rpm = packages / "example package.deb", packages / "example package.rpm"
    deb.touch()
    rpm.touch()
    astra_id = "sha256:" + "1" * 64
    loaded_id = "sha256:" + "2" * 64
    args = [str(deb), "unused.rpm", str(rpm)] if lane == "vendor" else [str(rpm)]
    result = subprocess.run([shutil.which("bash"), str(REPO / "scripts/smoke_linux_packages.sh"), lane, *args],
                            cwd=tmp_path, timeout=10,
                            capture_output=True, text=True, env={
                                "PATH": str(tmp_path), "TRACE": str(tmp_path), "PLATFORM": platform,
                                "CACHE": cache, "DIGESTS": digests, "DEB_RC": str(deb_rc), "RPM_RC": str(rpm_rc),
                                "ASTRA_ID": astra_id, "RED_ID": red_id, "LOADED_ID": loaded_id,
                            })

    def recorded(name):
        path = tmp_path / name
        return path.read_text().splitlines() if path.exists() else []

    assert result.returncode == rc, result.stderr
    imported = lane == "redos-ci" and cache == "miss"
    assert (tmp_path / "loaded").exists() == imported
    assert recorded("pulls") == ([astra_ref, red_ref] if lane == "vendor" and cache == "miss" else [])
    ids = {"apt-get": astra_id, "dnf": loaded_id if imported else red_id}
    paths = {"apt-get": deb, "dnf": rpm}
    assert recorded("images") == [ids[name] for name in expected]
    assert list(csv.reader(recorded("mounts"))) == [
        ["type=bind", f"source={paths[name].resolve()}", f"target=/tmp/{paths[name].name}", "readonly"]
        for name in expected
    ]
    assert recorded("apt-get.args") == (["install", "-y", "-qq", "/tmp/example package.deb"] if "apt-get" in expected else [])
    assert recorded("dnf.args") == (["install", "-y", "-q", "/tmp/example package.rpm"] if "dnf" in expected else [])


@pytest.mark.skipif(os.name != "posix" or not shutil.which("bash"), reason="POSIX packaging script")
@pytest.mark.parametrize("path", ["missing/package.rpm", "absent.rpm", "."])
def test_vendor_package_requires_a_real_file_before_docker(tmp_path, path):
    (tmp_path / "dirname").symlink_to(shutil.which("dirname"))
    docker = tmp_path / "docker"
    docker.write_text("#!/bin/sh\n: > docker-called\nexit 90\n")
    docker.chmod(0o755)
    result = subprocess.run([shutil.which("bash"), str(REPO / "scripts/smoke_linux_packages.sh"), "redos", path],
                            cwd=tmp_path, env={"PATH": str(tmp_path)}, capture_output=True, timeout=10)
    assert result.returncode != 0
    assert not (tmp_path / "docker-called").exists()


def test_linux_packages_declare_and_resolve_the_git_runtime_dependency():
    builder = (REPO / "scripts" / "build_linux_packages.sh").read_text(encoding="utf-8")
    smoke = (REPO / "scripts" / "smoke_linux_packages.sh").read_text(encoding="utf-8")

    assert "Depends: git" in builder
    assert "Requires:       git" in builder
    assert "normalize_linux_package_version" in builder
    assert "apt-get install -y -qq" in smoke
    assert "dnf install -y -q" in smoke
    assert "command -v git" in smoke
    assert "dpkg --install" not in smoke
    assert "rpm --install" not in smoke


def test_release_receipts_match_the_runtime_the_artifact_distributes():
    assert set(release_proof.REQUIRED_SMOKE_CHECKS) == set(release_proof.PROOF_IDS)
    for proof_id, checks in release_proof.REQUIRED_SMOKE_CHECKS.items():
        if proof_id in {"android-arm64", "android-apk"}:
            # Android installs dependencies from upstream; no embedded scanner
            # or physical-device smoke is claimed for the source/setup archive.
            assert "embedded_betterleaks_runtime" not in checks, proof_id
        else:
            assert "embedded_betterleaks_runtime" in checks, proof_id


def test_future_final_artifact_lanes_smoke_betterleaks_from_the_artifact():
    workflow = (REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    build_job = workflow[
        workflow.index("\n  build:\n") : workflow.index("\n  vendor-package-smoke:\n")
    ]
    assert build_job.count("scripts/betterleaks_platform_smoke.py") == 4
    assert '--bundle-root "$MOUNT/Ouroboros.app/Contents/Resources"' in build_job
    assert '--bundle-root "$SMOKE_ROOT/Ouroboros/_internal"' in build_job
    assert '--bundle-root "$APPDIR/usr/lib/ouroboros/_internal"' in build_job
    assert '--bundle-root "$SmokeRoot\\Ouroboros\\_internal"' in build_job
    assert "betterleaks-standalone/bin/betterleaks" in build_job
    assert "codesign --verify --strict" in build_job
    assert "--check embedded_betterleaks_runtime" in build_job

    setup_smoke = (REPO / "scripts" / "smoke_windows_setup.ps1").read_text(encoding="utf-8")
    assert "scripts\\betterleaks_platform_smoke.py" in setup_smoke
    assert "--bundle-root (Join-Path $InstallDir '_internal')" in setup_smoke

    package_smoke = (REPO / "scripts" / "smoke_linux_packages.sh").read_text(
        encoding="utf-8"
    )
    assert "betterleaks_platform_smoke.py:/tmp/betterleaks_platform_smoke.py:ro" in package_smoke
    assert "PYTHONPATH=/opt/ouroboros/_internal" in package_smoke
    assert "--bundle-root /opt/ouroboros/_internal" in package_smoke


def test_linux_rpm_stage_recreates_the_absolute_cli_symlink():
    builder = (REPO / "scripts" / "build_linux_packages.sh").read_text(encoding="utf-8")

    assert 'cp -al "$ROOT"/. %{buildroot}/' not in builder
    assert 'cp -al "$ROOT/opt/ouroboros" "%{buildroot}/opt/ouroboros"' in builder
    assert (
        'ln -s /opt/ouroboros/bin/ouroboros '
        '"%{buildroot}/usr/bin/ouroboros"'
    ) in builder


def test_linux_packages_ship_the_systemd_user_unit():
    """Both packages must carry the inert launcher unit and prove it after install.

    Without the unit a packaged install has no stable name to stop: the desktop
    launcher lands in a transient scope whose name changes every start, and
    killing only the parent leaves workers holding port 8765.  Shipping it must
    stay inert, though — enabling or starting a desktop agent from a package
    postinst would be wrong.
    """
    builder = (REPO / "scripts" / "build_linux_packages.sh").read_text(encoding="utf-8")
    smoke = (REPO / "scripts" / "smoke_linux_packages.sh").read_text(encoding="utf-8")
    unit = (REPO / "packaging" / "systemd" / "ouroboros.service.in").read_text(encoding="utf-8")

    # deb stage
    assert (
        'install -m 644 packaging/systemd/ouroboros.service.in'
    ) in builder
    assert '"$ROOT/usr/lib/systemd/user"' in builder
    # rpm stage
    assert '"%{buildroot}/usr/lib/systemd/user"' in builder
    assert '/usr/lib/systemd/user/ouroboros.service' in builder

    # A user unit, not a system one: state lives in $HOME.
    assert "WantedBy=default.target" in unit
    # The native launcher remains the only bootstrap/restart/panic owner.
    assert "ExecStart=/opt/ouroboros/Ouroboros --launch-intent automatic" in unit.splitlines()
    assert not any(line.startswith("Restart=") for line in unit.splitlines())
    # Stopping must reach the worker pool, not just the launcher.
    assert "KillMode=control-group" in unit

    # The digest-bound package smoke verifies the unit from the installed
    # .deb/.rpm, not only the source staging tree.
    assert "test -s /usr/lib/systemd/user/ouroboros.service" in smoke
    assert "grep -Fqx 'ExecStart=/opt/ouroboros/Ouroboros --launch-intent automatic'" in smoke
    assert "grep -Fqx 'KillMode=control-group'" in smoke
    assert "grep -q '^Restart=' /usr/lib/systemd/user/ouroboros.service" in smoke
    assert r'test \"\$restart_rc\" -eq 1' in smoke

    for proof_id in (
        "linux-deb-amd64",
        "linux-rpm-x86_64",
        "linux-rpm-red80-x86_64",
    ):
        assert "systemd_user_unit" in release_proof.REQUIRED_SMOKE_CHECKS[proof_id]

    # Nothing may activate it on install.
    for forbidden in (
        "systemctl enable",
        "systemctl --user enable",
        "systemctl start",
        "systemctl --user start",
    ):
        assert forbidden not in builder, (
            f"packaging must not run {forbidden!r}: enabling a desktop agent "
            "from a package is the user's decision"
        )


def test_linux_package_smoke_starts_the_desktop_launcher_on_ubuntu_22_04():
    smoke = (REPO / "scripts" / "smoke_linux_packages.sh").read_text(encoding="utf-8")

    assert "ubuntu:22.04" in smoke
    assert "test -x /opt/ouroboros/Ouroboros" in smoke
    assert "timeout --signal=TERM --kill-after=5s 5s /opt/ouroboros/Ouroboros" in smoke
    assert "desktop launcher exited before the smoke deadline" in smoke
    assert "ouroboros-smoke-data/logs/launcher.log" in smoke


def test_vendor_distro_smoke_is_informational_and_never_gates_a_release():
    workflow = (REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    jobs = yaml.safe_load(workflow)["jobs"]
    vendor = jobs["vendor-package-smoke"]
    # Each vendor OS is a leg of its own, so one registry's outage never hides the other.
    assert vendor["continue-on-error"] is True and vendor["strategy"]["fail-fast"] is False
    assert vendor["strategy"]["matrix"] == {"include": [
        {"leg": "astra", "os": "Astra Linux 1.8",
         "package": release_proof.RELEASE_ASSET_TEMPLATES["linux-deb-amd64"]},
        {"leg": "redos", "os": "RED OS 8",
         "package": release_proof.RELEASE_ASSET_TEMPLATES["linux-rpm-red80-x86_64"]},
    ]}
    smoke = next(step for step in vendor["steps"] if step.get("id") == "vendor_smoke")
    assert smoke["env"] == {"LEG": "${{ matrix.leg }}", "PACKAGE": "${{ matrix.package }}"}
    assert 'bash scripts/smoke_linux_packages.sh "$LEG" "linux-artifacts/$package"' in smoke["run"]
    report = next(step for step in vendor["steps"] if step.get("name") == "Report vendor smoke outcome")
    assert report["if"] == "always()" and "steps.vendor_smoke.outcome" in report["run"]
    [download] = [step["with"] for step in vendor["steps"] if "download-artifact@" in step.get("uses", "")]
    assert download == {"name": "ouroboros-package-${{ matrix.leg }}", "path": "linux-artifacts/"}
    uploads = {step["with"]["name"]: step["with"]["path"] for step in jobs["build"]["steps"]
               if "upload-artifact@" in step.get("uses", "")}
    assert uploads["ouroboros-package-astra"] == "${{ steps.linux_packages.outputs.deb }}"
    assert uploads["ouroboros-package-redos"] == "${{ steps.linux_packages.outputs.rpm_red80 }}"
    common = uploads["ouroboros-${{ matrix.os }}"].splitlines()
    assert "dist/ouroboros_*_amd64.deb" not in common and "dist/ouroboros-*-1.red80.x86_64.rpm" not in common
    assert "dist/ouroboros-*-1.x86_64.rpm" in common
    assert any(step.get("with", {}).get("pattern") == "ouroboros-*" and step["with"].get("merge-multiple") is True
               for step in jobs["release"]["steps"])

    # The gating lane runs every package through Docker Hub images only, so a
    # vendor registry outage cannot stop a tagged release.
    build_job = workflow[
        workflow.index("\n  build:\n") : workflow.index("\n  vendor-package-smoke:\n")
    ]
    assert re.findall(r"smoke_linux_packages\.sh (\S+)", build_job) == ["official"]

    release_needs = next(
        line
        for line in workflow[workflow.index("\n  release:\n") :].splitlines()
        if line.strip().startswith("needs:")
    )
    assert "vendor-package-smoke" not in release_needs


def test_only_hosted_red_os_ci_selects_the_registry_ca(monkeypatch):
    jobs = yaml.safe_load((REPO / ".github/workflows/ci.yml").read_text(encoding="utf-8"))["jobs"]
    [(name, smoke)] = [(name, step) for name, job in jobs.items() for step in job.get("steps", [])
                       if "redos-ci" in step.get("run", "")]
    assert name == "vendor-package-smoke" and jobs[name]["runs-on"] == "ubuntu-latest"
    assert 'if [[ "$LEG" == redos ]]; then LEG=redos-ci; fi' in smoke["run"]
    assert smoke["id"] == "vendor_smoke"
    commands = "\n".join(step.get("run", "") for job in jobs.values() for step in job.get("steps", []))
    assert "certs.d/registry.red-soft.ru" not in commands and ".github/certs/registry.red-soft.ru" not in commands

    helper = runpy.run_path(str(REPO / "scripts/ci_redos_image.py"))
    connect = Mock()
    monkeypatch.setattr(helper["http"].client, "HTTPSConnection", connect)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("RUNNER_ENVIRONMENT", "self-hosted")
    with pytest.raises(ValueError, match="GitHub-hosted"):
        helper["registry_connection"]()
    connect.assert_not_called()
    monkeypatch.setenv("RUNNER_ENVIRONMENT", "github-hosted")
    helper["registry_connection"]()
    [(args, kwargs)] = connect.call_args_list
    assert args == ("registry.red-soft.ru", 443)
    context = kwargs["context"]
    assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname
    assert context.verify_flags & ssl.VERIFY_X509_PARTIAL_CHAIN
    ca = REPO / ".github/certs/registry.red-soft.ru-2024.crt"
    assert _digest(ca) == "6f9d829c8e6712444fce3624658d8788672849c5d5b7b53fd9cf7e83eac4193e"
    assert context.get_ca_certs(binary_form=True) == [ssl.PEM_cert_to_DER_cert(ca.read_text(encoding="ascii"))]


@pytest.mark.parametrize("changed_config", [False, True], ids=["matching", "changed-bytes"])
def test_red_os_pinned_archive_retains_original_config_and_layer(tmp_path, changed_config):
    # Inert data on a request recorder. No sockets, engine, credentials or installation.
    helper = runpy.run_path(str(REPO / "scripts/ci_redos_image.py"))

    def descriptor(data):
        return {"size": len(data), "digest": "sha256:" + hashlib.sha256(data).hexdigest()}

    layer = io.BytesIO()
    with tarfile.open(fileobj=layer, mode="w"):
        pass
    content = layer.getvalue()
    compressed = gzip.compress(content)
    config = json.dumps({"os": "linux", "architecture": "amd64",
                         "rootfs": {"type": "layers", "diff_ids": [descriptor(content)["digest"]]}}).encode()
    manifest = json.dumps({"schemaVersion": 2, "mediaType": helper["MANIFEST_TYPE"],
                           "config": descriptor(config), "layers": [descriptor(compressed)]}).encode()
    served = config.replace(b'"layers"', b'"LAYERS"') if changed_config else config
    responses = [io.BytesIO(data) for data in (b'{"token":"fixture"}', manifest, served, compressed)]
    for response in responses:
        response.status = 200
    connection = Mock()
    connection.getresponse.side_effect = responses
    config_id = descriptor(config)["digest"]
    manifest_id = descriptor(manifest)["digest"]
    out = io.BytesIO()
    if changed_config:
        assert served != config and len(served) == len(config)
        with pytest.raises(ValueError, match=f"content mismatch for {config_id}"):
            helper["write_image"](connection, tmp_path, manifest_id, config_id, out)
        assert not out.getvalue()
        return
    helper["write_image"](connection, tmp_path, manifest_id, config_id, out)
    auth = {"Authorization": "Bearer fixture"}
    prefix = "/v2/ubi8/ubi"
    assert connection.request.call_args_list == [
        call("GET", "/service/token?service=harbor-registry&scope=repository:ubi8/ubi:pull", headers={}),
        call("GET", f"{prefix}/manifests/{manifest_id}", headers={**auth, "Accept": helper["MANIFEST_TYPE"]}),
        call("GET", f"{prefix}/blobs/{config_id}", headers=auth),
        call("GET", f"{prefix}/blobs/{descriptor(compressed)['digest']}", headers=auth),
    ]
    out.seek(0)
    with tarfile.open(fileobj=out) as archive:
        [item] = json.load(archive.extractfile("manifest.json"))
        [layer_path] = item["Layers"]
        assert archive.extractfile(item["Config"]).read() == config
        assert archive.extractfile(layer_path).read() == content
        assert item["RepoTags"] == ["localhost/redos-smoke:" + config_id.split(":")[1]]
        assert set(archive.getnames()) == {"manifest.json", item["Config"], layer_path}


@pytest.mark.parametrize("status", [302, 307, 401])
def test_red_os_registry_requires_a_direct_success(status):
    helper = runpy.run_path(str(REPO / "scripts/ci_redos_image.py"))
    connection = Mock()
    connection.getresponse.return_value.status = status
    with pytest.raises(ValueError, match=f"HTTP {status}"):
        helper["get"](connection, "/v2/", {})
    connection.request.assert_called_once_with("GET", "/v2/", headers={})


def test_macos_final_dmg_checks_its_own_desktop_imports_without_user_site():
    workflow = (REPO / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    smoke = workflow.split("- name: Smoke final macOS DMG", 1)[1].split("- name: Smoke final Linux archive", 1)[0]
    assert 'hdiutil attach "${{ steps.release_asset.outputs.path }}"' in smoke
    assert '"$MOUNT/Ouroboros.app/Contents/Frameworks/python-standalone/bin/python3" -I -B -c' in smoke
    assert "import webview, objc, AppKit, WebKit, PyObjCTools.AppHelper" in smoke
    assert "webview.create_window" not in smoke and "webview.start" not in smoke


def test_linux_archive_and_windows_zip_check_their_own_desktop_imports_without_user_site():
    workflow = (REPO / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    linux = workflow.split("- name: Smoke final Linux archive", 1)[1].split("- name: Smoke final Linux AppImage", 1)[0]
    assert 'tar -xzf "${{ steps.release_asset.outputs.path }}"' in linux
    assert '"$SMOKE_ROOT/Ouroboros/_internal/python-standalone/bin/python3" -I -B -c' in linux
    assert "'import webview'" in linux
    windows = workflow.split("- name: Smoke final Windows archive", 1)[1].split("- name: Record packaged artifact smoke", 1)[0]
    assert 'Expand-Archive -Path "${{ steps.release_asset.outputs.path }}"' in windows
    assert '& "$SmokeRoot\\Ouroboros\\_internal\\python-standalone\\python.exe" -I -B -c' in windows
    assert '"import clr_loader, pythonnet, webview"' in windows
    assert "packaged source-handoff desktop imports failed" in windows
    for smoke in (linux, windows):
        assert "webview.create_window" not in smoke and "webview.start" not in smoke


def test_release_workflow_orders_smoke_sbom_attestation_and_draft_verification():
    workflow = (REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    markers = [
        "- name: Locate final release archive",
        "- name: Smoke final macOS DMG",
        "- name: Record packaged artifact smoke",
        "- name: Install digest-pinned Syft",
        "- name: Generate CycloneDX SBOM from packaged payload",
        "- name: Attest build provenance",
        "- name: Attest SBOM",
        "- name: Build Linux .deb and .rpm packages",
        "- name: Smoke Linux packages in Ubuntu and Fedora containers",
        "- name: Record Linux package smoke and generate package SBOMs",
        "- name: Attest Linux package provenance",
        "- name: Upload build artifact",
        "- name: Verify artifact attestations",
        # Proof acceptance consumes the actual optional-Android verification outcome.
        "- name: Assemble release proof capsule and notes",
        "- name: Require an unpublished release slot",
        "- name: Verify remote release tag before draft",
        "- name: Create draft GitHub Release",
        "- name: Verify uploaded draft",
        "- name: Verify remote release tag before publish",
        "- name: Publish verified GitHub Release",
    ]
    positions = [workflow.index(marker) for marker in markers]
    assert positions == sorted(positions)
    assert "actions/attest@508db95dd578ae2727ebd6217d5ba78e4fbda05d" in workflow
    assert "anchore/sbom-action@" not in workflow
    assert "SYFT_VERSION: 1.50.0" in workflow
    assert "syft_1.50.0_darwin_arm64.tar.gz" in workflow
    assert "e32fdb9d47823fa633748a1efca2528fd77c37469ea93c9e40ab835da44e4cce" in workflow
    assert "if-no-files-found: error" in workflow
    assert "draft: true" in workflow
    assert "files: release-artifacts/*" not in workflow
    assert "matrix.sbom_path" not in workflow
    assert "steps.smoke_macos.outputs.sbom_path" in workflow
    assert "steps.smoke_appimage.outputs.sbom_path" in workflow
    assert "release-smoke-linux-appimage-x86_64.json" in workflow
    assert "sbom-linux-appimage-x86_64.cdx.json" in workflow
    assert 'ids = list(registry["DESKTOP_DOWNLOAD_IDS"])' in workflow
    assert 'registry["release_asset_name"](proof_id, version)' in workflow
    assert "--check appimage_extract_and_run" in workflow
    assert "--check appimage_metadata" in workflow
    assert "--check product_version" in workflow
    assert "--check browser_fallback_start" in workflow
    assert "--check gateway_readiness" in workflow
    assert "--check clean_shutdown" in workflow
    assert "--check shared_libraries" in workflow
    assert 'APP_ROOT="$HOME_DIR/Ouroboros"' in workflow
    assert 'APPIMAGE_CUSTODIAN_PID="$(ps -o ppid= -p "$LAUNCHER_PID"' in workflow
    assert 'APPIMAGE_RUNTIME_PID="$(ps -o ppid= -p "$APPIMAGE_CUSTODIAN_PID"' in workflow
    assert 'kill -0 "$APPIMAGE_RUNTIME_PID"' in workflow
    assert 'APPIMAGE_PRIVATE_BASE="${APPIMAGE_RUNTIME_ROOT%/*}"' in workflow
    assert 'if [ -e "$APPIMAGE_PRIVATE_BASE" ]; then' in workflow
    assert "runtime death orders the cleanup" in workflow
    assert 'OUROBOROS_APP_ROOT="$APP_ROOT"' not in workflow
    assert 'test -x "$MOUNT/Install CLI.command"' in workflow
    assert 'test -L "$MOUNT/Applications"' in workflow
    assert 'test "$(readlink "$MOUNT/Applications")" = "/Applications"' in workflow
    assert 'test -L "$SBOM_ROOT/Applications"' in workflow
    assert 'unlink "$SBOM_ROOT/Applications"' in workflow
    assert "--check applications_shortcut" in workflow
    # The native Linux packages are released alongside the tarball and go
    # through the same smoke → SBOM → attestation → upload chain.
    assert "bash scripts/build_linux_packages.sh" in workflow
    assert "bash scripts/smoke_linux_packages.sh" in workflow
    assert "--check package_install" in workflow
    assert "--check runtime_dependency" in workflow
    assert "--check systemd_user_unit" in workflow
    assert "--check desktop_launcher_start" in workflow
    assert "files: ${{ fromJSON(steps.release_proof.outputs.files_json) }}" in workflow
    assert "sbom-path: dist/sbom-linux-deb-amd64.cdx.json" in workflow
    assert "sbom-path: dist/sbom-linux-rpm-x86_64.cdx.json" in workflow
    assert "sbom-path: dist/sbom-linux-rpm-red80-x86_64.cdx.json" in workflow
    package_proof = workflow[
        workflow.index("- name: Record Linux package smoke and generate package SBOMs") :
        workflow.index("- name: Attest Linux package provenance")
    ]
    assert "dist/sbom-linux-x86_64.cdx.json" not in package_proof
    assert "steps.syft.outputs.path" in package_proof
    assert "lipo -archs" in workflow
    assert "Refusing to modify the published release" in workflow
    assert "group: release-${{ github.ref }}" in workflow
    publication = workflow.split("\n  release:\n", 1)[1]
    assert publication.count('git ls-remote --exit-code origin "$TAG_REF" "$PEELED_REF"') == 2
    assert publication.count('test "$(git cat-file -t "$TAG_REF")" = "tag"') == 2
    assert publication.count('[ "$PEELED_SHA" != "$GITHUB_SHA" ]') == 2
    create_release_step = workflow[
        workflow.index("- name: Create draft GitHub Release") :
        workflow.index("- name: Verify uploaded draft")
    ]
    assert "target_commitish:" not in create_release_step
    assert '--source-digest "$GITHUB_SHA"' in workflow
    assert '--source-ref "$GITHUB_REF"' in workflow
    assert '--signer-workflow "$GITHUB_REPOSITORY/.github/workflows/ci.yml"' in workflow
    assert "--predicate-type https://cyclonedx.org/bom" in workflow
    assert "$env:USERPROFILE = $HomeDir" in workflow
    assert "$env:LOCALAPPDATA = Join-Path $HomeDir" in workflow
    assert "$env:APPDATA = Join-Path $HomeDir" in workflow
    assert "$env:HOMEDRIVE = Split-Path -Qualifier $HomeDir" in workflow
    assert "$env:HOMEPATH = $HomeDir.Substring" in workflow
    build_job = workflow[
        workflow.index("\n  build:\n") : workflow.index("\n  vendor-package-smoke:\n")
    ]
    job_env = build_job[build_job.index("    env:") : build_job.index("    steps:")]
    assert "BUILD_CERTIFICATE_BASE64:" not in job_env
    assert "P12_PASSWORD:" not in job_env
    assert "KEYCHAIN_PASSWORD:" not in job_env


def test_optional_android_does_not_waive_missing_desktop_asset(tmp_path):
    release_dir, _version, _readme = _fixture_release(tmp_path)
    (release_dir / release_proof.release_asset_name("macos-arm64", "6.87.5")).unlink()
    with pytest.raises(ValueError, match="required"):
        release_proof._proof_files(release_dir, "6.87.5", commit="a" * 40, tag="v6.87.5",
                                  android_build_result="failure", android_attestation_result="not_run",
                                  windows_signer_thumbprint="")


def _assemble_windows(tmp_path: Path, release_dir: Path, version_file: Path, readme: Path,
                      signer: str, *, repository: str = "razzant/ouroboros") -> tuple[dict, str]:
    """Run the release consumer with one Windows signing configuration."""
    notes = tmp_path / "notes.md"
    release_proof.command_assemble(argparse.Namespace(
        test_verdict=_verdict(tmp_path), directory=release_dir, version_file=version_file, readme=readme,
        git_pin=_git_pin(tmp_path),
        repository=repository, tag="v6.87.5", commit="a" * 40,
        run_url="https://example.test/run", previous_tag=None, generated_at=None,
        notes_output=notes, android_build_result="success",
        android_attestation_result="success", gate_result=GREEN_GATES, windows_signer_thumbprint=signer,
        github_output=None))
    evidence = json.loads((release_dir / "release-evidence.json").read_text(encoding="utf-8"))
    windows = next(row for row in evidence["artifacts"] if row["proofId"] == "windows-x64")
    return windows, notes.read_text(encoding="utf-8")


@pytest.mark.parametrize("repository", ["razzant/ouroboros", "Razzant/Ouroboros", "RAZZANT/OUROBOROS"])
def test_official_repository_refuses_unsigned_windows_setup(tmp_path: Path, repository: str):
    release_dir, version_file, readme = _fixture_release(tmp_path)
    with pytest.raises(ValueError, match="official razzant/ouroboros releases require a signed Windows Setup installer"):
        _assemble_windows(tmp_path, release_dir, version_file, readme, signer="", repository=repository)
    assert not (release_dir / "release-evidence.json").exists()
    assert not (release_dir / "SHA256SUMS").exists()
    assert not (tmp_path / "notes.md").exists()


def test_unconfigured_signing_publishes_an_explicitly_unsigned_windows_zip_and_installer(tmp_path: Path):
    release_dir, version_file, readme = _fixture_release(tmp_path)
    windows, notes = _assemble_windows(
        tmp_path, release_dir, version_file, readme, signer="", repository="fork-owner/ouroboros",
    )
    evidence = json.loads((release_dir / "release-evidence.json").read_text(encoding="utf-8"))
    setup = next(row for row in evidence["artifacts"] if row["proofId"] == "windows-setup-x64")

    assert windows["authenticode"] == {"status": "unsigned"}
    assert setup["authenticode"] == {"status": "unsigned"}
    assert "Windows: this installer and portable ZIP are unsigned." in notes
    assert "unknown publisher" in notes
    assert "Authenticode signature" not in notes


def test_configured_signing_publishes_the_verified_signer(tmp_path: Path):
    # Configuration case and receipt case may differ; the published value is canonical.
    release_dir, version_file, readme = _fixture_release(tmp_path, signer=SIGNER)
    windows, notes = _assemble_windows(
        tmp_path, release_dir, version_file, readme, signer=SIGNER.lower()
    )
    evidence = json.loads((release_dir / "release-evidence.json").read_text(encoding="utf-8"))
    setup = next(row for row in evidence["artifacts"] if row["proofId"] == "windows-setup-x64")

    assert windows["authenticode"] == {
        "status": "signed", "signerThumbprint": SIGNER, "publisher": "Example Publisher",
        "files": _signed_zip(tmp_path / "expected.zip"), "pythonUpstream": CATALOG["pythonUpstream"],
    }
    assert setup["authenticode"] == {
        "status": "signed", "signerThumbprint": SIGNER, "publisher": "Example Publisher",
        "installer": {
            "name": "Ouroboros-Setup-6.87.5-windows-x64.exe",
            "unsignedSha256": "d" * 64,
            "sha256": setup["sha256"],
        },
    }
    assert f"from **Example Publisher** (certificate SHA-1 `{SIGNER}`)" in notes
    assert "the Setup installer (`Ouroboros-Setup-6.87.5-windows-x64.exe`), `Ouroboros.exe`, and the bundled interpreter's `python.exe` and `pythonw.exe`" in notes
    upstream = CATALOG["pythonUpstream"]
    assert f"(CPython {upstream['pythonVersion']} from python-build-standalone {upstream['release']})" in notes
    assert "timestamped Authenticode signatures" in notes and "before and after signing" in notes
    assert "The installer and portable ZIP ship the exact same payload files." in notes
    # The scope boundary: nothing else in the payload, no later environment or Git update.
    assert "signs no other file in the payload" in notes and "later created from that interpreter" in notes
    assert "later Git updates" in notes and "SmartScreen or antivirus may still warn" in notes
    assert "are unsigned" not in notes


@pytest.mark.parametrize(
    ("receipt_signer", "configured", "mutate", "message"),
    [
        # Configured signing never degrades to an unsigned release.
        ("", SIGNER, None, "configured certificate"),
        ("F" * 40, SIGNER, None, "configured certificate"),
        (SIGNER, SIGNER, "drop-timestamp", "missing signing checks"),
        (SIGNER, SIGNER, "drop-publisher", "configured certificate"),
        (SIGNER, SIGNER, "drop-state", "configured certificate"),
        # Exactly the catalogued executables, each once, with their pins.
        (SIGNER, SIGNER, "drop-files", "path, unsignedSha256 and sha256"),
        (SIGNER, SIGNER, "missing-file", "not exactly the catalogued"),
        (SIGNER, SIGNER, "duplicate-file", "not exactly the catalogued"),
        (SIGNER, SIGNER, "extra-file", "not exactly the catalogued"),
        (SIGNER, SIGNER, "venv-template", "not exactly the catalogued"),
        (SIGNER, SIGNER, "wrong-upstream", "not the catalogued upstream"),
        (SIGNER, SIGNER, "unchanged-hash", "lacks distinct SHA-256"),
        (SIGNER, SIGNER, "short-hash", "lacks distinct SHA-256"),
        (SIGNER, SIGNER, "extra-field", "path, unsignedSha256 and sha256"),
        (SIGNER, SIGNER, "other-python", "catalogued upstream Python"),
        # Without configuration, a receipt may not claim a signature.
        (SIGNER, "", None, "does not record an unsigned archive"),
        ("", "", "claim-timestamp", "does not record an unsigned archive"),
        ("", "", "claim-files", "does not record an unsigned archive"),
        ("", "", "drop-state", "does not record an unsigned archive"),
        # A set but malformed thumbprint is a broken configuration.
        ("", " ", None, "not a 40-hex"),
        ("", SIGNER[:-1], None, "not a 40-hex"),
        (SIGNER, SIGNER + "0", None, "not a 40-hex"),
    ],
)
def test_windows_signing_state_must_match_the_configuration(
    tmp_path: Path, receipt_signer: str, configured: str, mutate: str | None, message: str
):
    release_dir, version_file, readme = _fixture_release(tmp_path, signer=receipt_signer)
    # Keep the companion installer receipt valid for `configured` so these rows
    # exercise the windows-x64 archive gate regardless of RELEASE_ASSET_TEMPLATES order.
    if configured in {"", SIGNER} and receipt_signer != configured:
        setup_path = release_dir / "release-smoke-windows-setup-x64.json"
        setup_receipt = json.loads(setup_path.read_text(encoding="utf-8"))
        setup_checks = sorted(release_proof.REQUIRED_SMOKE_CHECKS["windows-setup-x64"])
        if configured:
            setup_receipt["checks"] = sorted({*setup_checks, *release_proof.INSTALLER_AUTHENTICODE_SMOKE_CHECKS})
            setup_receipt["authenticode"] = {
                "status": "signed", "signerThumbprint": configured, "publisher": "Example Publisher",
                "installer": {"name": setup_receipt["artifact"], "unsignedSha256": "d" * 64, "sha256": setup_receipt["sha256"]},
            }
        else:
            setup_receipt["checks"] = setup_checks
            setup_receipt["authenticode"] = {"status": "unsigned"}
        setup_path.write_text(json.dumps(setup_receipt), encoding="utf-8")
    path = release_dir / "release-smoke-windows-x64.json"
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if mutate == "drop-timestamp":
        receipt["checks"].remove("timestamp")
    elif mutate == "claim-timestamp":
        receipt["checks"].append("timestamp")
    elif mutate == "drop-publisher":
        receipt["authenticode"]["publisher"] = " "
    elif mutate == "drop-state":
        del receipt["authenticode"]
    elif mutate == "claim-files":
        receipt["authenticode"]["files"] = _signed_zip(tmp_path / "claimed.zip")
    elif mutate is not None:
        files = receipt["authenticode"]["files"]
        python, pythonw = files[1], files[2]
        if mutate == "drop-files":
            del receipt["authenticode"]["files"]
        elif mutate == "missing-file":
            files.remove(pythonw)
        elif mutate == "duplicate-file":
            files[2] = dict(python)
        elif mutate == "extra-file":
            files.append({**python, "path": "Ouroboros/_internal/other.dll"})
        elif mutate == "venv-template":
            files[2] = {**pythonw, "path": "Ouroboros/_internal/python-standalone/Lib/venv/scripts/nt/pythonw.exe"}
        elif mutate == "wrong-upstream":
            pythonw["unsignedSha256"] = "f" * 64
        elif mutate == "unchanged-hash":
            python["sha256"] = python["unsignedSha256"]
        elif mutate == "short-hash":
            files[0]["sha256"] = files[0]["sha256"][:-1]
        elif mutate == "extra-field":
            python["signedAt"] = "2026-10-26"
        elif mutate == "other-python":
            receipt["authenticode"]["pythonUpstream"] = {**CATALOG["pythonUpstream"], "release": "20260211"}
    path.write_text(json.dumps(receipt), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        _assemble_windows(
            tmp_path, release_dir, version_file, readme, signer=configured,
            repository="fork-owner/ouroboros" if not configured else "razzant/ouroboros",
        )
    assert not (release_dir / "release-evidence.json").exists()


@pytest.mark.parametrize(
    ("receipt_signer", "configured", "mutate", "message"),
    [
        (SIGNER, SIGNER, "drop-timestamp", "missing signing checks"),
        (SIGNER, SIGNER, "drop-installed-sigs", "missing signing checks"),
        (SIGNER, SIGNER, "wrong-thumbprint", "configured certificate"),
        (SIGNER, SIGNER, "other-publisher", "publisher mismatch"),
        (SIGNER, SIGNER, "drop-installer", "name, unsignedSha256 and sha256"),
        (SIGNER, SIGNER, "wrong-name", "names 'other.exe'"),
        (SIGNER, SIGNER, "wrong-sha", "not the signed"),
        (SIGNER, SIGNER, "unchanged-hash", "lacks distinct SHA-256"),
        ("", "", "claim-timestamp", "does not record an unsigned installer"),
        ("", "", "claim-signed", "does not record an unsigned installer"),
    ],
)
def test_windows_installer_signing_state_must_match_configuration_and_artifact(
    tmp_path: Path, receipt_signer: str, configured: str, mutate: str, message: str
):
    release_dir, version_file, readme = _fixture_release(tmp_path, signer=receipt_signer)
    path = release_dir / "release-smoke-windows-setup-x64.json"
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if mutate == "drop-timestamp":
        receipt["checks"].remove("timestamp")
    elif mutate == "drop-installed-sigs":
        receipt["checks"].remove("installed_payload_signatures")
    elif mutate == "wrong-thumbprint":
        receipt["authenticode"]["signerThumbprint"] = "F" * 40
    elif mutate == "other-publisher":
        receipt["authenticode"]["publisher"] = "Different Publisher"
    elif mutate == "drop-installer":
        del receipt["authenticode"]["installer"]
    elif mutate == "wrong-name":
        receipt["authenticode"]["installer"]["name"] = "other.exe"
    elif mutate == "wrong-sha":
        receipt["authenticode"]["installer"]["sha256"] = "0" * 64
    elif mutate == "unchanged-hash":
        receipt["authenticode"]["installer"]["unsignedSha256"] = receipt["authenticode"]["installer"]["sha256"]
    elif mutate == "claim-timestamp":
        receipt["checks"].append("timestamp")
    elif mutate == "claim-signed":
        receipt["authenticode"] = {"status": "signed"}
    path.write_text(json.dumps(receipt), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        _assemble_windows(
            tmp_path, release_dir, version_file, readme, signer=configured,
            repository="fork-owner/ouroboros" if not configured else "razzant/ouroboros",
        )
    assert not (release_dir / "release-evidence.json").exists()


def test_release_consumer_must_state_the_windows_signing_mode():
    parser = release_proof.build_parser()
    base = ["assemble", "--directory", "r", "--repository", "o/r", "--tag", "v1",
            "--commit", "a" * 40, "--run-url", "u", "--notes-output", "n", "--test-verdict", "v"]
    with pytest.raises(SystemExit):
        parser.parse_args(base)
    assert parser.parse_args([*base, "--windows-signer-thumbprint", ""]).windows_signer_thumbprint == ""


def _run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-S", str(REPO / "scripts" / "release_proof.py"), *args],
        cwd=REPO, capture_output=True, text=True, check=False,
    )


def test_handoff_archive_digest_is_checked_before_extraction(tmp_path: Path):
    archive = tmp_path / "Ouroboros-6.87.5-windows-x64.zip"
    archive.write_bytes(b"final archive bytes")
    output = tmp_path / "github-output"

    ok = _run_cli("locate", "--directory", str(tmp_path), "--expect-sha256", _digest(archive),
                  "--github-output", str(output))
    assert ok.returncode == 0, ok.stderr
    assert f"sha256={_digest(archive)}" in output.read_text(encoding="utf-8")

    # A replaced archive, or a producer job whose digest output never arrived.
    for expected in ("0" * 64, ""):
        refused = _run_cli("locate", "--directory", str(tmp_path), "--expect-sha256", expected,
                           "--github-output", str(tmp_path / "refused-output"))
        assert refused.returncode != 0
        assert "digest its producer job recorded" in refused.stderr
        assert not (tmp_path / "refused-output").exists()


    # Locate also supports --suffix .exe for the Windows Setup installer alongside the ZIP.
    setup = tmp_path / "Ouroboros-Setup-6.87.5-windows-x64.exe"
    setup.write_bytes(b"final setup bytes")
    setup_out = tmp_path / "setup-github-output"
    ok_setup = _run_cli("locate", "--directory", str(tmp_path), "--suffix", ".exe",
                        "--expect-sha256", _digest(setup), "--github-output", str(setup_out))
    assert ok_setup.returncode == 0, ok_setup.stderr
    assert f"sha256={_digest(setup)}" in setup_out.read_text(encoding="utf-8")
    # Default archive locate still ignores the companion .exe.
    ok_zip_again = _run_cli("locate", "--directory", str(tmp_path), "--expect-sha256", _digest(archive))
    assert ok_zip_again.returncode == 0, ok_zip_again.stderr


def test_windows_receipt_records_signing_state_and_android_callers_stay_compatible(tmp_path: Path):
    archive = tmp_path / "Ouroboros-6.87.5-windows-x64.zip"
    record = _signed_zip(archive)
    common = ["record-smoke", "--proof-id", "windows-x64", "--artifact", str(archive),
              "--commit", "a" * 40, "--tag", "v6.87.5", "--check", "packaged_cli_help"]
    signer = ["--authenticode-thumbprint", SIGNER.lower(), "--authenticode-publisher", "Example Publisher"]
    unsigned, signed = tmp_path / "unsigned.json", tmp_path / "signed.json"
    assert _run_cli(*common, "--output", str(unsigned)).returncode == 0
    assert json.loads(unsigned.read_text())["authenticode"] == {"status": "unsigned"}
    # The signing job reports in its own order; the receipt keeps the catalog's.
    shuffled = json.dumps(record[::-1])
    result = _run_cli(*common, "--output", str(signed), *signer, "--authenticode-files", shuffled)
    assert result.returncode == 0, result.stderr
    assert json.loads(signed.read_text())["authenticode"] == {
        "status": "signed", "signerThumbprint": SIGNER, "publisher": "Example Publisher",
        "files": record, "pythonUpstream": CATALOG["pythonUpstream"],
    }
    # Each recorded hash must be the final ZIP's bytes, and every catalogued file must be there.
    stale = [dict(row) for row in record]
    stale[1]["sha256"] = "0" * 64
    pruned = tmp_path / "pruned.zip"
    with zipfile.ZipFile(archive) as source, zipfile.ZipFile(pruned, "w") as target:
        for name in source.namelist():
            if name != record[2]["path"]:
                target.writestr(name, source.read(name))
    for args, message in (
        ([*signer, "--authenticode-files", json.dumps(stale)], "not the signed"),
        ([*signer], "path, unsignedSha256 and sha256"),
        (["--authenticode-files", json.dumps(record)], "need the verified signer"),
    ):
        refused = _run_cli(*common, "--output", str(tmp_path / "refused.json"), *args)
        assert refused.returncode != 0 and message in refused.stderr, refused.stderr
    pruned_args = [arg if arg != str(archive) else str(pruned) for arg in common]
    refused = _run_cli(*pruned_args, "--output", str(tmp_path / "refused.json"), *signer,
                       "--authenticode-files", json.dumps(record))
    assert refused.returncode != 0 and "does not hold every catalogued executable" in refused.stderr
    assert not (tmp_path / "refused.json").exists()

    # The Setup installer receipt binds signed_installer to the exact Setup .exe bytes.
    setup = tmp_path / "Ouroboros-Setup-6.87.5-windows-x64.exe"
    setup.write_bytes(b"signed setup payload")
    setup_record = {"name": setup.name, "unsignedSha256": "c" * 64, "sha256": _digest(setup)}
    setup_common = ["record-smoke", "--proof-id", "windows-setup-x64", "--artifact", str(setup),
                    "--commit", "a" * 40, "--tag", "v6.87.5", "--check", "packaged_cli_help"]
    setup_unsigned, setup_signed = tmp_path / "setup-unsigned.json", tmp_path / "setup-signed.json"
    assert _run_cli(*setup_common, "--output", str(setup_unsigned)).returncode == 0
    assert json.loads(setup_unsigned.read_text())["authenticode"] == {"status": "unsigned"}
    setup_ok = _run_cli(*setup_common, "--output", str(setup_signed), *signer,
                        "--authenticode-installer", json.dumps(setup_record))
    assert setup_ok.returncode == 0, setup_ok.stderr
    assert json.loads(setup_signed.read_text())["authenticode"] == {
        "status": "signed", "signerThumbprint": SIGNER, "publisher": "Example Publisher",
        "installer": setup_record,
    }
    for args, message in (
        ([*signer, "--authenticode-installer", json.dumps({**setup_record, "sha256": "0" * 64})], "not the signed"),
        ([*signer], "name, unsignedSha256 and sha256"),
        (["--authenticode-installer", json.dumps(setup_record)], "need the verified signer"),
    ):
        refused = _run_cli(*setup_common, "--output", str(tmp_path / "refused-setup.json"), *args)
        assert refused.returncode != 0 and message in refused.stderr, refused.stderr
    assert not (tmp_path / "refused-setup.json").exists()

    # scripts/build_android_release.py builds its own Namespace without these fields.
    apk = tmp_path / "Ouroboros-6.87.5-android.apk"
    apk.write_bytes(b"apk")
    release_proof.command_record_smoke(argparse.Namespace(
        test_verdict=_verdict(tmp_path), proof_id="android-apk", artifact=apk, output=tmp_path / "android.json",
        commit="a" * 40, tag="v6.87.5", check=["apk_signature"]))
    android = json.loads((tmp_path / "android.json").read_text())
    assert "authenticode" not in android and "notarization" not in android


@pytest.mark.parametrize(("version", "previous_tag"), [("7.6.0", "v7.5.9"), ("7.6.1-rc.2", "v7.6.1-rc.1")])
@pytest.mark.parametrize("signer", ["", SIGNER])
def test_workflow_shell_handoff_receipt_and_release_consumer(tmp_path: Path, version: str, previous_tag: str, signer: str):
    """Execute the YAML's digest selector, receipt writer, source capture and release assembler.

    Only the Windows signature observation and the other platforms' receipts
    are fixtures; no native app, attestation service or signing service runs.
    """
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("workflow shell execution requires bash")
    jobs = yaml.safe_load((REPO / ".github/workflows/ci.yml").read_text(encoding="utf-8"))["jobs"]
    release_dir, _, _ = _fixture_release(tmp_path, version=version)
    release_dir = release_dir.rename(tmp_path / "release-artifacts")
    releases = tmp_path / "releases"
    previous = releases / "download" / previous_tag
    previous.mkdir(parents=True)
    latest = releases / "latest" / "download"
    latest.mkdir(parents=True)
    (latest / "git-sources-windows-9.8.windows.1.tar").write_bytes(b"the latest stable has an older Git")
    windows_sources = release_dir / WINDOWS_GIT_SOURCE_NAME
    windows_sources.rename(previous / windows_sources.name)
    pin_path = _git_pin(tmp_path)
    pin = json.loads(pin_path.read_text(encoding="utf-8"))
    pin["sources"]["mingit"]["files"] = [{
        "name": "missing-source-fixture.tar.xz", "url": (tmp_path / "unavailable-upstream").as_uri(),
        "size_bytes": len(WINDOWS_GIT_SOURCES), "sha256": hashlib.sha256(WINDOWS_GIT_SOURCES).hexdigest(),
    }]
    pin_path.write_text(json.dumps({**pin, "releases": releases.as_uri()}), encoding="utf-8")
    stager = Path("scripts/download_git_standalone.py")
    shutil.copyfile(REPO / stager, tmp_path / stager)
    dist = tmp_path / "dist"
    dist.mkdir()
    name = release_proof.release_asset_name("windows-x64", version)
    archive = dist / name
    setup_name = release_proof.release_asset_name("windows-setup-x64", version)
    setup = dist / setup_name
    if signer:
        signed_files = _signed_zip(archive)
        setup.write_bytes(b"final signed Setup .exe")
        signed_installer = {"name": setup_name, "unsignedSha256": "d" * 64, "sha256": _digest(setup)}
    else:
        archive.write_bytes(b"final unsigned ZIP")
        setup.write_bytes(b"final unsigned Setup .exe")
    output = tmp_path / "output"
    env = dict(os.environ, GITHUB_OUTPUT=str(output), WINDOWS_SIGNER_THUMBPRINT=signer,
               SIGNED_SHA256=_digest(archive) if signer else "wrong-unused-signed-digest",
               UNSIGNED_SHA256="wrong-unused-unsigned-digest" if signer else _digest(archive),
               SIGNED_INSTALLER_SHA256=_digest(setup) if signer else "",
               INSTALLER_PATH=setup.as_posix(),
               SIGNER_THUMBPRINT=signer, SIGNER_PUBLISHER="Example Publisher" if signer else "",
               # The windows-sign job outputs; unset jobs yield empty strings.
               SIGNED_FILES=json.dumps(signed_files) if signer else "",
               SIGNED_INSTALLER=json.dumps(signed_installer) if signer else "",
               GITHUB_REF_NAME=f"v{version}", GITHUB_SHA="a" * 40, GITHUB_REPOSITORY="example/project",
               GITHUB_SERVER_URL="https://example.test", GITHUB_RUN_ID="123",
               ANDROID_BUILD_RESULT="skipped", ANDROID_ATTESTATION_RESULT="not_run",
               RELEASE_GATE_RESULTS=_gate_env(jobs))

    def run_step(job_id, name):
        step = next(step for step in jobs[job_id]["steps"] if step.get("name") == name)
        script = step["run"].replace("python scripts/release_proof.py", " ".join(map(shlex.quote, [
            Path(sys.executable).as_posix(), (REPO / "scripts/release_proof.py").as_posix()])))
        script = script.replace(f"python {stager.as_posix()}", f"{shlex.quote(sys.executable)} {stager.as_posix()}")
        script = script.replace("${{ steps.release_asset.outputs.path }}", archive.as_posix())
        # Supply a previous-tag fixture without discovering the enclosing checkout.
        return subprocess.run([bash, "--noprofile", "--norc", "-e", "-o", "pipefail", "-c",
                               f"git() {{ echo {shlex.quote(previous_tag)}; }}\n" + script], cwd=tmp_path, env=env,
                              capture_output=True, text=True)

    check_name = "Check final archive digest before extraction"
    checked = run_step("windows-proof", check_name)
    assert checked.returncode == 0, checked.stderr
    assert f"sha256={_digest(archive)}" in output.read_text()
    output.unlink()
    selected = "SIGNED_SHA256" if signer else "UNSIGNED_SHA256"
    env[selected] = ""
    refused = run_step("windows-proof", check_name)
    assert refused.returncode != 0 and "digest its producer job recorded" in refused.stderr
    assert not output.exists()
    env[selected] = _digest(archive)

    if signer:
        check_setup = run_step("windows-proof", "Check final installer digest before execution")
        assert check_setup.returncode == 0, check_setup.stderr
        assert f"sha256={_digest(setup)}" in output.read_text()
        output.unlink()
        env["SIGNED_INSTALLER_SHA256"] = "0" * 64
        refused_setup = run_step("windows-proof", "Check final installer digest before execution")
        assert refused_setup.returncode != 0 and "digest its producer job recorded" in refused_setup.stderr
        assert not output.exists()
        env["SIGNED_INSTALLER_SHA256"] = _digest(setup)

    recorded = run_step("windows-proof", "Record packaged artifact smoke")
    assert recorded.returncode == 0, recorded.stderr
    recorded_setup = run_step("windows-proof", "Record Windows installer smoke")
    assert recorded_setup.returncode == 0, recorded_setup.stderr
    _verdict(tmp_path)
    for path in (archive, setup, dist / "release-smoke-windows-x64.json",
                 dist / "release-smoke-windows-setup-x64.json"):
        shutil.copyfile(path, release_dir / path.name)
    assert not windows_sources.exists()
    captured = run_step("release", "Capture the Windows Git sources")
    assert captured.returncode == 0, captured.stderr
    assert json.loads(captured.stdout.splitlines()[-1])["from"] == f"our release {previous_tag}"
    env["PREVIOUS_TAG"] = output.read_text(encoding="utf-8").strip().removeprefix("previous_tag=")
    assert env["PREVIOUS_TAG"] == previous_tag
    assert windows_sources.read_bytes() == WINDOWS_GIT_SOURCES and not (dist / windows_sources.name).exists()
    assembled = run_step("release", "Assemble release proof capsule and notes")
    assert assembled.returncode == 0, assembled.stderr
    evidence = json.loads((release_dir / "release-evidence.json").read_text())
    assert next(row for row in evidence["gitSources"] if row["layout"] == "mingit")["sha256"] == _digest(windows_sources)
    assert {row["proofId"] for row in evidence["artifacts"]} == set(release_proof.DESKTOP_DOWNLOAD_IDS)
    windows = next(row for row in evidence["artifacts"] if row["proofId"] == "windows-x64")
    windows_setup = next(row for row in evidence["artifacts"] if row["proofId"] == "windows-setup-x64")
    assert windows["sha256"] == _digest(archive)
    assert windows_setup["sha256"] == _digest(setup)
    assert windows["authenticode"] == ({"status": "signed", "signerThumbprint": signer,
                                        "publisher": "Example Publisher", "files": signed_files,
                                        "pythonUpstream": CATALOG["pythonUpstream"]}
                                       if signer else {"status": "unsigned"})
    assert windows_setup["authenticode"] == ({"status": "signed", "signerThumbprint": signer,
                                              "publisher": "Example Publisher", "installer": signed_installer}
                                             if signer else {"status": "unsigned"})
    notes = (tmp_path / "release-notes.md").read_text()
    assert f"[Compare {previous_tag}...v{version}]" in notes
    assert ("timestamped Authenticode signature" if signer else "this installer and portable ZIP are unsigned") in notes
    # The assembly consumer also rejects bytes changed after proof generation.
    (release_dir / archive.name).write_bytes(b"replaced ZIP")
    refused = run_step("release", "Assemble release proof capsule and notes")
    assert refused.returncode != 0 and "receipt is not bound" in refused.stderr
    shutil.copyfile(archive, release_dir / archive.name)
    (release_dir / setup.name).write_bytes(b"replaced Setup .exe")
    refused_setup_drift = run_step("release", "Assemble release proof capsule and notes")
    assert refused_setup_drift.returncode != 0 and "receipt is not bound" in refused_setup_drift.stderr


def _gate_env(jobs, results=None):
    """The release step's own RELEASE_GATE_RESULTS template with each job's result (default success)."""
    step = next(step for step in jobs["release"]["steps"]
                if step.get("name") == "Assemble release proof capsule and notes")
    return re.sub(r"\$\{\{ needs\.([\w-]+)\.result \}\}",
                  lambda match: (results or {}).get(match.group(1), "success"), step["env"]["RELEASE_GATE_RESULTS"])


def test_linux_native_package_sbom_step_scans_each_package_not_portable_sbom(tmp_path: Path):
    """Execute ci.yml's Linux native-package smoke/SBOM step with in-shell stubs."""
    if os.name == "nt":
        pytest.skip("Linux package extraction step runs on ubuntu-latest")
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("workflow shell execution requires bash")
    jobs = yaml.safe_load((REPO / ".github/workflows/ci.yml").read_text(encoding="utf-8"))["jobs"]
    step = next(
        step for step in jobs["build"]["steps"]
        if step.get("name") == "Record Linux package smoke and generate package SBOMs"
    )
    dist = tmp_path / "dist"
    dist.mkdir()
    portable_sentinel = json.dumps({"bomFormat": "CycloneDX", "from": "portable-tarball"})
    (dist / "sbom-linux-x86_64.cdx.json").write_text(portable_sentinel, encoding="utf-8")
    packages = {
        "deb": ("linux-deb-amd64", dist / "ouroboros_7.6.0_amd64.deb"),
        "rpm": ("linux-rpm-x86_64", dist / "ouroboros-7.6.0-1.x86_64.rpm"),
        "rpm_red80": ("linux-rpm-red80-x86_64", dist / "ouroboros-7.6.0-1.red80.x86_64.rpm"),
    }
    for _key, (_proof_id, path) in packages.items():
        path.write_bytes(f"package:{path.name}".encode())

    script = step["run"].replace(
        "python scripts/release_proof.py",
        " ".join(map(shlex.quote, [Path(sys.executable).as_posix(), (REPO / "scripts/release_proof.py").as_posix()])),
    )
    script = script.replace('SYFT="${{ steps.syft.outputs.path }}"', 'SYFT="fake_syft"')
    script = script.replace('test -x "$SYFT"', 'declare -F "$SYFT" >/dev/null')
    for key, (_proof_id, path) in packages.items():
        script = script.replace(f"${{{{ steps.linux_packages.outputs.{key} }}}}", f"dist/{path.name}")

    stubs = """
dpkg-deb() {
  test "$1" = "-x"
  mkdir -p "$3/opt/ouroboros/bin" "$3/usr/bin"
  printf '%s\\n' "$(basename "$2")" > "$3/opt/ouroboros/pkg.txt"
  ln -s /opt/ouroboros/bin/ouroboros "$3/usr/bin/ouroboros"
}
rpm2cpio() {
  if [ "${FAIL_RPM:-0}" = "1" ]; then return 1; fi
  printf '%s\\n' "$(basename "$1")"
}
cpio() {
  IFS= read -r pkg_name
  # The rpm carries /opt/ouroboros's directories but not /usr/bin (the filesystem package owns it), and Ubuntu 22.04's
  # cpio writes a symlink as a placeholder under --no-absolute-filenames, without -d's parents (LP: #2066157).
  mkdir -p ./opt/ouroboros/bin
  printf '%s\\n' "$pkg_name" > ./opt/ouroboros/pkg.txt
  case " $* " in
    *" --no-absolute-filenames "*)
      if ! : 2>/dev/null > ./usr/bin/ouroboros; then
        echo "cpio: ./usr/bin/ouroboros: Cannot open: No such file or directory" >&2
        return 2
      fi
      rm ./usr/bin/ouroboros ;;
    *) mkdir -p ./usr/bin ;;
  esac
  ln -s /opt/ouroboros/bin/ouroboros ./usr/bin/ouroboros
}
fake_syft() {
  local root="${1#dir:}" out="${3#cyclonedx-json=}"
  test "$root" != "$1" && test "$2" = "--output" && test ! -L "$root/usr/bin/ouroboros"
  printf '{"bomFormat":"CycloneDX","scanned":"%s"}\\n' "$(cat "$root/opt/ouroboros/pkg.txt")" > "$out"
}
"""
    scratch = tmp_path / "tmp"
    scratch.mkdir()
    env = dict(os.environ, TMPDIR=str(scratch), GITHUB_SHA="a" * 40, GITHUB_REF_NAME="v7.6.0")
    run_cmd = [bash, "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", stubs + script]

    ok = subprocess.run(run_cmd, cwd=tmp_path, env=env, capture_output=True, text=True, check=False)
    assert ok.returncode == 0, ok.stderr
    assert list(scratch.iterdir()) == []
    for _key, (proof_id, path) in packages.items():
        receipt = json.loads((dist / f"release-smoke-{proof_id}.json").read_text(encoding="utf-8"))
        assert receipt["proofId"] == proof_id and receipt["artifact"] == path.name and receipt["sha256"] == _digest(path)
        sbom_text = (dist / f"sbom-{proof_id}.cdx.json").read_text(encoding="utf-8")
        assert sbom_text != portable_sentinel and json.loads(sbom_text)["scanned"] == path.name

    for _key, (proof_id, _path) in packages.items():
        (dist / f"sbom-{proof_id}.cdx.json").unlink()
    failed = subprocess.run(run_cmd, cwd=tmp_path, env={**env, "FAIL_RPM": "1"},
                            capture_output=True, text=True, check=False)
    assert failed.returncode != 0
    assert (dist / "sbom-linux-deb-amd64.cdx.json").exists()
    assert not (dist / "sbom-linux-rpm-x86_64.cdx.json").exists()
    assert list(scratch.iterdir()) == []


@pytest.mark.parametrize("script_name", ["build.sh", "build_linux.sh"])
def test_posix_build_scripts_wire_previous_tag_into_git_sources(tmp_path: Path, script_name: str):
    """Execute build.sh/build_linux.sh's Git-sources snippet and check --previous-tag wiring."""
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("build script execution requires bash")
    lines = (REPO / script_name).read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("GIT_SOURCES_PREVIOUS_TAG="))
    snippet = "\n".join(lines[start : start + 2]) + "\n"
    snippet = snippet.replace("python-standalone/bin/python3", "record_args").replace('"$PORTABLE_PYTHON"', "record_args")
    stub = 'record_args() { printf "%s\\n" "$@"; }\n'

    for git_fn, expected_tag in (
        ('git() { test "$*" = "describe --tags --abbrev=0 HEAD^" && echo "v7.6.1-rc.1"; }', "v7.6.1-rc.1"),
        ("git() { return 128; }", ""),
    ):
        done = subprocess.run(
            [bash, "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", f"{stub}{git_fn}\n{snippet}"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        assert done.returncode == 0, done.stderr
        assert done.stdout.splitlines() == [
            "scripts/download_git_standalone.py",
            "--sources",
            "dist",
            f"--previous-tag={expected_tag}",
        ]
