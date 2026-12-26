#!/usr/bin/env python3
"""Build and verify the public proof capsule for an Ouroboros release."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import runpy
import zipfile
from functools import partial
from pathlib import Path
from typing import Iterable


# This script runs in release jobs that intentionally install only Python, not
# the Ouroboros package. Load the shared release metadata by path so it remains
# standalone while still using the same naming source as the review gates.
_RELEASE_SYNC = runpy.run_path(
    Path(__file__).resolve().parents[1] / "ouroboros" / "tools" / "release_sync.py"
)
RELEASE_ASSET_TEMPLATES = _RELEASE_SYNC["RELEASE_ASSET_TEMPLATES"]
DESKTOP_DOWNLOAD_IDS = _RELEASE_SYNC["DESKTOP_DOWNLOAD_IDS"]
ANDROID_DOWNLOAD_IDS = _RELEASE_SYNC["ANDROID_DOWNLOAD_IDS"]
WINDOWS_SETUP_PROOF_ID = _RELEASE_SYNC["WINDOWS_SETUP_PROOF_ID"]
release_asset_download_url = _RELEASE_SYNC["release_asset_download_url"]
release_asset_name = _RELEASE_SYNC["release_asset_name"]
# What the macOS build must prove, shared the same way with promote_stable.py.
_MACOS = runpy.run_path(Path(__file__).resolve().parent / "release_proof_macos.py")
NOTARIZATION_PROOF_ID = _MACOS["NOTARIZATION_PROOF_ID"]


# One build job produces exactly one platform archive, so ``locate`` defaults
# to these suffixes. Companion installers (.exe, .AppImage, .deb, .rpm, .apk)
# are located explicitly via ``--suffix`` or discovered by release assembly.
ARCHIVE_SUFFIXES = (".dmg", ".tar.gz", ".zip")
RELEASE_ASSET_SUFFIXES = ARCHIVE_SUFFIXES + (".exe", ".AppImage", ".deb", ".rpm", ".apk")
PROOF_IDS = {
    proof_id: partial(release_asset_name, proof_id)
    for proof_id in RELEASE_ASSET_TEMPLATES
}
DOWNLOAD_LABELS = {
    "macos-arm64": "macOS 12+ on Apple silicon (.dmg)",
    WINDOWS_SETUP_PROOF_ID: "Windows x64 installer (.exe)",
    "windows-x64": "Windows x64 portable (.zip)",
    "linux-deb-amd64": "Debian, Ubuntu, or Astra Linux x86_64 (.deb)",
    "linux-rpm-x86_64": "Fedora or RHEL x86_64 (.rpm)",
    "linux-rpm-red80-x86_64": "RED OS 8 x86_64 (.rpm)",
    "linux-appimage-x86_64": "Other Linux x86_64 (AppImage)",
    "linux-x86_64": "Linux x86_64 archive (.tar.gz)",
    "android-arm64": "Experimental Android ARM64 USB setup (.tar.gz)",
    "android-apk": "Android publisher-signed reference APK (see setup guide)",
}
# The release job's needs apart from the optional Android build. The proof
# records each job's actual GitHub conclusion; a missing one is an error,
# never a pass. In a pushed tag's run `full-test` and `skill-smoke` answer for Linux
# and Windows: their macOS runs follow publication and are no gate.
RELEASE_GATES = (
    "full-test",
    "integration-test",
    "system-e2e-mock",
    "release-preflight",
    "build",
    "windows-proof",
    "marker-guards",
    "ui-smoke",
    "docker-ui-smoke",
    "docker-portable-test",
    "skill-smoke",
    "lint",
    "test-verdict",
    "quick-test",
)
JOB_RESULTS = ("success", "failure", "cancelled", "skipped")
# Owner decision 1A of 2026-10-21: every gate must succeed; nothing is waived by tag.
# A test that failed once and passed on its retry in the same job (FLAKY) and a
# failure the owner accepted as not a product bug (ACCEPTED) are already green
# inside their lanes; the notes disclose them from the run's `test-verdict` table,
# and what it lacks. A FAILED or never-run test in that table refuses the release.
NOTES_FLAKY_SHOWN = 30
COMMON_SMOKE_CHECKS = frozenset(
    {
        "embedded_repo_bundle",
        "embedded_claudexor_runtime",
        "embedded_betterleaks_runtime",
        "packaged_cli_help",
    }
)
# The native packages are proven by a real install in a stock distro container,
# not by unpacking an archive, so they carry their own check set. Only the
# release-gating lane counts here: the Astra Linux and RED OS runs are
# informational and cannot be required of a receipt.
PACKAGE_SMOKE_CHECKS = frozenset(
    {
        "package_install",
        "runtime_dependency",
        "embedded_betterleaks_runtime",
        "packaged_cli_help",
        "desktop_entry",
        "systemd_user_unit",
        "desktop_launcher_start",
    }
)
WINDOWS_SETUP_SMOKE_CHECKS = frozenset(
    {
        "installer_foreign_dir_refused",
        "installer_busy_upgrade_refused",
        "installer_silent_install",
        "installer_payload_match_zip",
        "start_menu_shortcut",
        "uninstall_registry_entry",
        "packaged_cli_help",
        "embedded_betterleaks_runtime",
        "uninstall_preserves_data",
    }
)
REQUIRED_SMOKE_CHECKS = {
    "macos-arm64": COMMON_SMOKE_CHECKS
    | frozenset(
        {"applications_shortcut", "install_cli_command", "arm64_main_executable"}
    ),
    "linux-x86_64": COMMON_SMOKE_CHECKS,
    "linux-appimage-x86_64": COMMON_SMOKE_CHECKS
    | frozenset(
        {
            "appimage_extract_and_run",
            "appimage_metadata",
            "browser_fallback_start",
            "clean_shutdown",
            "gateway_readiness",
            "product_version",
            "shared_libraries",
        }
    ),
    "linux-deb-amd64": PACKAGE_SMOKE_CHECKS,
    "linux-rpm-x86_64": PACKAGE_SMOKE_CHECKS,
    "linux-rpm-red80-x86_64": PACKAGE_SMOKE_CHECKS,
    "windows-x64": COMMON_SMOKE_CHECKS,
    WINDOWS_SETUP_PROOF_ID: WINDOWS_SETUP_SMOKE_CHECKS,
    "android-arm64": frozenset({
        "embedded_repo_bundle", "android_source_manifest", "usb_installer_help",
    }),
    "android-apk": frozenset({"apk_signature", "apk_package_version"}),
}
# Windows signing is selected by configuration: on forks without a signer
# thumbprint both the Setup installer and the portable ZIP ship explicitly
# unsigned (official razzant/ouroboros releases require a signer thumbprint);
# with one, both receipts must name that verified signer, carry their signing
# checks and bind the exact signed hashes before and after signing, or the
# whole release stops.
AUTHENTICODE_PROOF_ID = "windows-x64"
AUTHENTICODE_SMOKE_CHECKS = frozenset(
    {"authenticode_signer", "timestamp", "signed_payload_archive_match"}
)
INSTALLER_AUTHENTICODE_PROOF_ID = WINDOWS_SETUP_PROOF_ID
INSTALLER_AUTHENTICODE_SMOKE_CHECKS = frozenset(
    {
        "authenticode_signer",
        "timestamp",
        "signed_installer_match",
        "installed_payload_signatures",
    }
)
WINDOWS_SIGNING_CATALOG = json.loads(
    (Path(__file__).resolve().parent / "windows_signing_catalog.json").read_text(encoding="utf-8")
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _release_assets(directory: Path, suffixes: tuple[str, ...]) -> list[Path]:
    # The .deb and .rpm follow distro naming, which is lowercase.
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file()
        and path.name.lower().startswith("ouroboros")
        and path.name.endswith(suffixes)
    )


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _append_github_output(path: Path, values: dict[str, str]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        for key, value in values.items():
            if "\n" in value or "\r" in value:
                raise ValueError(f"GitHub output {key!r} contains a newline")
            handle.write(f"{key}={value}\n")


def locate_artifact(directory: Path, suffixes: tuple[str, ...] = ARCHIVE_SUFFIXES) -> Path:
    archives = _release_assets(directory, suffixes)
    if len(archives) != 1:
        names = ", ".join(path.name for path in archives) or "none"
        raise ValueError(f"expected exactly one release archive in {directory}, found: {names}")
    return archives[0]


def command_locate(args: argparse.Namespace) -> None:
    suffixes = tuple(args.suffix) if getattr(args, "suffix", None) else ARCHIVE_SUFFIXES
    artifact = locate_artifact(args.directory, suffixes=suffixes)
    values = {
        "path": artifact.as_posix(),
        "name": artifact.name,
        "sha256": sha256_file(artifact),
    }
    # A handed-over archive is checked against its producer job's output
    # before anything extracts or executes it.
    if args.expect_sha256 is not None and values["sha256"] != args.expect_sha256:
        raise ValueError(
            f"{artifact.name} has SHA-256 {values['sha256']}, not the "
            f"{args.expect_sha256 or '(missing)'} digest its producer job recorded"
        )
    if args.github_output:
        _append_github_output(args.github_output, values)
    print(json.dumps(values, sort_keys=True))


def _signed_files(records: object) -> list[dict]:
    """Each catalogued executable exactly once, with distinct hashes before and
    after signing; an upstream-pinned file must have been signed from its pin."""
    catalog = {entry["path"]: entry for entry in WINDOWS_SIGNING_CATALOG["files"]}
    if not isinstance(records, list) or not all(
        isinstance(row, dict) and set(row) == {"path", "unsignedSha256", "sha256"}
        and all(isinstance(value, str) for value in row.values())
        for row in records
    ):
        raise ValueError("Windows signing record must give path, unsignedSha256 and sha256 per file")
    paths = [row["path"] for row in records]
    if sorted(paths) != sorted(catalog):
        raise ValueError(f"Windows signing record covers {paths}, not exactly the catalogued {list(catalog)}")
    for row in records:
        pin = catalog[row["path"]].get("upstreamSha256")
        if not all(re.fullmatch(r"[0-9a-f]{64}", row[key]) for key in ("unsignedSha256", "sha256")) or (
            row["unsignedSha256"] == row["sha256"]
        ):
            raise ValueError(f"Windows signing record for {row['path']} lacks distinct SHA-256 digests")
        if pin and row["unsignedSha256"] != pin:
            raise ValueError(
                f"{row['path']} was signed from SHA-256 {row['unsignedSha256']}, not the catalogued upstream {pin}"
            )
    return sorted(records, key=lambda row: list(catalog).index(row["path"]))


def _archived_signed_files(artifact: Path, record: str) -> list[dict]:
    """The signing job's record, bound to the bytes the final ZIP holds."""
    files = _signed_files(json.loads(record or "null"))
    try:
        with zipfile.ZipFile(artifact) as archive:
            for row in files:
                digest = hashlib.sha256()
                with archive.open(row["path"]) as member:
                    for chunk in iter(lambda: member.read(1024 * 1024), b""):
                        digest.update(chunk)
                if digest.hexdigest() != row["sha256"]:
                    raise ValueError(
                        f"{row['path']} in {artifact.name} has SHA-256 {digest.hexdigest()}, "
                        f"not the signed {row['sha256']}"
                    )
    except (KeyError, zipfile.BadZipFile) as exc:
        raise ValueError(f"{artifact.name} does not hold every catalogued executable: {exc}") from exc
    return files


def _signed_installer(record: object, expected_name: str, *, actual_sha256: str | None = None) -> dict:
    """The signing job's outer Setup .exe record, bound to the final artifact."""
    if not isinstance(record, dict) or set(record) != {"name", "unsignedSha256", "sha256"} or not all(
        isinstance(value, str) for value in record.values()
    ):
        raise ValueError("Windows installer signing record must give name, unsignedSha256 and sha256")
    if record["name"] != expected_name:
        raise ValueError(f"Windows installer signing record names {record['name']!r}, not {expected_name!r}")
    if not all(re.fullmatch(r"[0-9a-f]{64}", record[key]) for key in ("unsignedSha256", "sha256")) or (
        record["unsignedSha256"] == record["sha256"]
    ):
        raise ValueError(f"Windows installer signing record for {expected_name} lacks distinct SHA-256 digests")
    if actual_sha256 is not None and record["sha256"] != actual_sha256:
        raise ValueError(f"{expected_name} has SHA-256 {actual_sha256}, not the signed {record['sha256']}")
    return {"name": record["name"], "unsignedSha256": record["unsignedSha256"], "sha256": record["sha256"]}


def command_record_smoke(args: argparse.Namespace) -> None:
    if args.proof_id not in PROOF_IDS:
        raise ValueError(f"unsupported proof id: {args.proof_id}")
    if not args.artifact.is_file():
        raise ValueError(f"artifact does not exist: {args.artifact}")
    if not args.check:
        raise ValueError("at least one completed smoke check is required")
    receipt = {
        "schemaVersion": 1,
        "kind": "packaged_artifact_smoke",
        "status": "passed",
        "proofId": args.proof_id,
        "artifact": args.artifact.name,
        "sha256": sha256_file(args.artifact),
        "sourceCommit": args.commit,
        "releaseTag": args.tag,
        "checks": sorted(set(args.check)),
    }
    if args.proof_id == AUTHENTICODE_PROOF_ID:
        receipt["authenticode"] = {"status": "unsigned"}
        if args.authenticode_thumbprint:
            receipt["authenticode"] = {
                "status": "signed",
                "signerThumbprint": args.authenticode_thumbprint.upper(),
                "publisher": args.authenticode_publisher,
                "files": _archived_signed_files(args.artifact, args.authenticode_files),
                "pythonUpstream": WINDOWS_SIGNING_CATALOG["pythonUpstream"],
            }
        elif args.authenticode_files:
            raise ValueError("signed Windows file hashes need the verified signer")
    if args.proof_id == INSTALLER_AUTHENTICODE_PROOF_ID:
        installer_arg = getattr(args, "authenticode_installer", "")
        receipt["authenticode"] = {"status": "unsigned"}
        if args.authenticode_thumbprint:
            receipt["authenticode"] = {
                "status": "signed",
                "signerThumbprint": args.authenticode_thumbprint.upper(),
                "publisher": args.authenticode_publisher,
                "installer": _signed_installer(
                    json.loads(installer_arg or "null"),
                    args.artifact.name,
                    actual_sha256=receipt["sha256"],
                ),
            }
        elif installer_arg:
            raise ValueError("signed Windows installer hashes need the verified signer")
    app_checks = getattr(args, "macos_app_checks", None)
    if args.proof_id == NOTARIZATION_PROOF_ID:
        receipt["notarization"] = {"status": args.macos_notarization or "not_notarized"}
        if app_checks is None:
            raise ValueError("the macos-arm64 receipt needs the installed app's results: --macos-app-checks")
        receipt["appChecks"] = _MACOS["app_checks_from_report"](
            _load_json(app_checks), commit=args.commit, tag=args.tag, sha256=receipt["sha256"]
        )
    elif app_checks is not None:
        raise ValueError(f"--macos-app-checks does not belong to {args.proof_id}")
    _write_json(args.output, receipt)


def _read_release_description(readme: Path, version: str) -> tuple[str, str]:
    prefix = f"| {version} |"
    for line in readme.read_text(encoding="utf-8").splitlines():
        if not line.startswith(prefix):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) != 3:
            break
        description = re.sub(r"\*\*", "", cells[2]).strip()
        return cells[1], description
    raise ValueError(f"README Version History has no exact row for {version}")


def _gate_results(pairs: list[str]) -> dict[str, str]:
    """Return every gate's actual conclusion; each must have succeeded."""
    results: dict[str, str] = {}
    for pair in pairs:
        name, _, result = pair.partition("=")
        if name not in RELEASE_GATES or name in results or result not in JOB_RESULTS:
            raise ValueError(f"invalid release gate result: {pair!r}")
        results[name] = result
    missing = [name for name in RELEASE_GATES if name not in results]
    if missing:
        raise ValueError(f"missing release gate results: {missing}")
    ordered = {name: results[name] for name in RELEASE_GATES}
    for name, result in ordered.items():
        if result != "success":
            raise ValueError(f"release gate {name} concluded {result}, not success")
    return ordered


def _test_verdict(path: Path) -> dict[str, list]:
    """Read the run's verdict; failed or never-run tests block, gaps are disclosed."""
    table, rows = _load_json(path), {}
    for key in ("flaky", "accepted", "failed", "not_run"):
        value = table.get(key)
        if not isinstance(value, list) or not all(isinstance(row, dict) and isinstance(row.get("nodeid"), str)
                                                  for row in value):
            raise ValueError(f"test verdict {path} has no valid {key!r} list")
        rows[key] = value
    if rows["failed"] or rows["not_run"]:
        raise ValueError(f"test verdict lists {len(rows['failed'])} failed and "
                         f"{len(rows['not_run'])} never-run tests; the release is refused")
    missing, earlier = table.get("missing"), table.get("earlier_attempts")
    if not isinstance(missing, list) or not all(isinstance(item, str) and item.strip() for item in missing):
        missing = ["Which planned test passes lack a verdict is unknown."]
    if not isinstance(earlier, list) or not all(isinstance(item, str) and item.strip() for item in earlier):
        missing, earlier = [*missing, "Which test reports came from earlier attempts is unknown."], []
    return {"flaky": rows["flaky"], "accepted": rows["accepted"], "missing": missing, "earlier_attempts": earlier}


def _load_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def _authenticode_header(
    proof_id: str, kind: str, smoke: dict, checks: list, required: frozenset[str], signer_thumbprint: str
) -> tuple[dict | None, dict]:
    state = smoke.get("authenticode")
    claimed = required & set(checks)
    if not signer_thumbprint:
        if state != {"status": "unsigned"} or claimed:
            raise ValueError(
                f"Windows signing is not configured, but the {proof_id} receipt does not record an unsigned {kind}"
            )
        return state, {}
    expected = signer_thumbprint.upper()
    state = state if isinstance(state, dict) else {}
    publisher = state.get("publisher")
    if (state.get("status") != "signed" or state.get("signerThumbprint") != expected
            or not isinstance(publisher, str) or not publisher.strip()):
        raise ValueError(f"{proof_id} receipt does not record a signature by the configured certificate {expected}")
    missing = required - claimed
    if missing:
        raise ValueError(f"{proof_id} receipt is missing signing checks: {sorted(missing)}")
    return None, {"status": "signed", "signerThumbprint": expected, "publisher": publisher}


def _authenticode_state(smoke: dict, checks: list, signer_thumbprint: str) -> dict:
    unsigned, header = _authenticode_header(
        AUTHENTICODE_PROOF_ID, "archive", smoke, checks, AUTHENTICODE_SMOKE_CHECKS, signer_thumbprint
    )
    if unsigned is not None:
        return unsigned
    state = smoke["authenticode"]
    if state.get("pythonUpstream") != WINDOWS_SIGNING_CATALOG["pythonUpstream"]:
        raise ValueError("windows-x64 receipt does not name the catalogued upstream Python")
    return {**header, "files": _signed_files(state.get("files")), "pythonUpstream": state["pythonUpstream"]}


def _installer_authenticode_state(
    smoke: dict, checks: list, signer_thumbprint: str, *, artifact_name: str, artifact_sha256: str
) -> dict:
    unsigned, header = _authenticode_header(
        INSTALLER_AUTHENTICODE_PROOF_ID, "installer", smoke, checks, INSTALLER_AUTHENTICODE_SMOKE_CHECKS, signer_thumbprint
    )
    if unsigned is not None:
        return unsigned
    installer = _signed_installer(smoke["authenticode"].get("installer"), artifact_name, actual_sha256=artifact_sha256)
    return {**header, "installer": installer}


def _proof_files(
    directory: Path,
    version: str,
    *,
    commit: str,
    tag: str,
    android_build_result: str,
    android_attestation_result: str,
    windows_signer_thumbprint: str,
) -> tuple[list[dict], dict]:
    archives = {
        path.name: path for path in _release_assets(directory, RELEASE_ASSET_SUFFIXES)
    }
    expected = {proof_id: factory(version) for proof_id, factory in PROOF_IDS.items()}
    required = {expected[proof_id] for proof_id in DESKTOP_DOWNLOAD_IDS}
    android_suffixes = tuple(RELEASE_ASSET_TEMPLATES[key].split("{version}", 1)[1]
                             for key in ANDROID_DOWNLOAD_IDS)
    android_names = {name for name in archives if name.endswith(android_suffixes)}
    if not required <= archives.keys() or set(archives) - required - android_names:
        raise ValueError(
            "release asset set does not match the expected platform assets: "
            f"required {sorted(required)}, found {sorted(archives)}"
        )

    android = {"status": "unavailable", "buildResult": android_build_result,
               "attestationResult": android_attestation_result, "reason": ""}
    selected = list(DESKTOP_DOWNLOAD_IDS)
    if android_build_result != "success":
        android["reason"] = f"Android build result: {android_build_result}"
    elif android_names != {expected[key] for key in ANDROID_DOWNLOAD_IDS}:
        android["reason"] = "Android source archive and reference APK are not a complete matching pair"
    elif android_attestation_result != "success":
        android["reason"] = f"Android artifact attestation result: {android_attestation_result}"
    else:
        selected.extend(ANDROID_DOWNLOAD_IDS)
    records: list[dict] = []
    for proof_id in selected:
        artifact_name = expected[proof_id]
        try:
            artifact = archives[artifact_name]
            digest = sha256_file(artifact)
            smoke_path = directory / f"release-smoke-{proof_id}.json"
            sbom_path = directory / f"sbom-{proof_id}.cdx.json"
            if not smoke_path.is_file() or not sbom_path.is_file():
                raise ValueError(f"missing smoke receipt or SBOM for {proof_id}")
            smoke = _load_json(smoke_path)
            sbom = _load_json(sbom_path)
            if smoke.get("status") != "passed":
                raise ValueError(f"smoke receipt is not passed: {smoke_path}")
            expected_identity = {
                "schemaVersion": 1,
                "kind": "packaged_artifact_smoke",
                "proofId": proof_id,
                "sourceCommit": commit,
                "releaseTag": tag,
            }
            if any(smoke.get(key) != value for key, value in expected_identity.items()):
                raise ValueError(f"smoke receipt identity does not match {proof_id}")
            if smoke.get("artifact") != artifact.name or smoke.get("sha256") != digest:
                raise ValueError(f"smoke receipt is not bound to {artifact.name}")
            checks = smoke.get("checks")
            if not isinstance(checks, list) or not all(isinstance(item, str) for item in checks):
                raise ValueError(f"smoke receipt checks are invalid: {smoke_path}")
            missing_checks = REQUIRED_SMOKE_CHECKS[proof_id] - set(checks)
            if missing_checks:
                raise ValueError(
                    f"smoke receipt is missing required checks for {proof_id}: "
                    f"{sorted(missing_checks)}"
                )
            if (
                sbom.get("bomFormat") != "CycloneDX"
                or not isinstance(sbom.get("specVersion"), str)
                or not isinstance(sbom.get("serialNumber"), str)
            ):
                raise ValueError(f"SBOM is not CycloneDX JSON: {sbom_path}")
            record = {
                "proofId": proof_id,
                "name": artifact.name,
                "size": artifact.stat().st_size,
                "sha256": digest,
                "smokeReceipt": smoke_path.name,
                "sbom": sbom_path.name,
            }
            if proof_id == AUTHENTICODE_PROOF_ID:
                record["authenticode"] = _authenticode_state(
                    smoke, checks, windows_signer_thumbprint
                )
            if proof_id == INSTALLER_AUTHENTICODE_PROOF_ID:
                record["authenticode"] = _installer_authenticode_state(
                    smoke,
                    checks,
                    windows_signer_thumbprint,
                    artifact_name=artifact.name,
                    artifact_sha256=digest,
                )
            if proof_id == NOTARIZATION_PROOF_ID:
                record["notarization"] = _MACOS["notarization_state"](smoke, checks)
                record["appChecks"] = _MACOS["app_checks_state"](smoke, smoke_path.name)
            records.append(record)
        except (OSError, ValueError) as exc:
            if proof_id not in ANDROID_DOWNLOAD_IDS:
                raise
            # Android is one optional pair: never retain just its successful half.
            records = [row for row in records if row["proofId"] not in ANDROID_DOWNLOAD_IDS]
            android["reason"] = str(exc)
            break
    by_id = {row["proofId"]: row for row in records}
    if windows_signer_thumbprint:
        zip_pub = by_id[AUTHENTICODE_PROOF_ID]["authenticode"]["publisher"]
        setup_pub = by_id[INSTALLER_AUTHENTICODE_PROOF_ID]["authenticode"]["publisher"]
        if zip_pub != setup_pub:
            raise ValueError(
                f"Windows signing publisher mismatch between ZIP ({zip_pub!r}) and installer ({setup_pub!r})"
            )
    if sum(row["proofId"] in ANDROID_DOWNLOAD_IDS for row in records) == len(ANDROID_DOWNLOAD_IDS):
        android["status"] = "verified"
    return records, android


def _git_sources(directory: Path, pin_path: Path) -> list[dict]:
    """The corresponding source of the Git the desktop builds carry (GPLv2): every source set the pin publishes,
    present with exactly the pinned bytes. Named by the Git pin, so releases with one pin share one archive."""
    pin = json.loads(pin_path.read_text(encoding="utf-8"))
    records = []
    for layout, entry in sorted(pin["sources"].items()):
        if not entry["release"]:
            continue
        path = directory / entry["archive"]
        if not path.is_file():
            raise ValueError(f"missing the Git source archive {entry['archive']} for {entry['label']}")
        digest = sha256_file(path)
        if (path.stat().st_size, digest) != (entry["size_bytes"], entry["sha256"]):
            raise ValueError(f"{entry['archive']} is not the archive {pin_path.as_posix()} pins")
        records.append({"name": path.name, "size": entry["size_bytes"], "sha256": digest, "layout": layout,
                        "label": entry["label"], "gitVersion": pin["git_version"]})
    return records


def _linux_native_source(directory: Path, version: str) -> dict:
    """Bind the Linux builder's exact source bundle to its capture_linux_sources.py checksum."""
    path = directory / f"native-sources-linux-{version}.tar.gz"
    checksum = directory / f"{path.name}.sha256"
    if not path.is_file() or not path.stat().st_size or not checksum.is_file():
        raise ValueError(f"missing or empty {path.name} or its build checksum")
    digest = sha256_file(path)
    if checksum.read_text(encoding="utf-8").splitlines() != [f"{digest}  {path.name}"]:
        raise ValueError(f"Linux build checksum mismatch for {path.name}")
    return {"name": path.name, "size": path.stat().st_size, "sha256": digest}


def _checksum_targets(directory: Path, records: Iterable[dict]) -> list[Path]:
    return [directory / record[field] for record in records for field in ("name", "smokeReceipt", "sbom")]


def _verdict_lines(verdict: dict[str, list], repository: str) -> list[str]:
    """Release notes give verdict coverage and the FLAKY and ACCEPTED tests (none: no lines)."""
    lines = ["", "The run's test verdict table is incomplete or its coverage could not be verified:",
             *(f"- {item}" for item in verdict["missing"])] if verdict["missing"] else []
    if earlier := verdict["earlier_attempts"]:
        lines.extend(["", f"The test verdict table retains {len(earlier)} report(s) from earlier attempts. Their status "
                      "on the current attempt is unverified; see `release-evidence.json` for the list."])
    flaky, accepted = verdict["flaky"], verdict["accepted"]
    if accepted:
        lines.extend(["", "Known failures the project owner accepted as not product bugs "
                      "(each issue stays open until it is fixed):"])
        lines.extend(f"- `{row['nodeid']}` — [#{row.get('issue')}](https://github.com/{repository}/issues/{row.get('issue')})"
                     for row in accepted)
    if flaky:
        lines.extend(["", f"{len(flaky)} test(s) failed once and passed on their retry in the same job (flaky):"])
        lines.extend(f"- `{row['nodeid']}`" + (f" ({row['label']})" if row.get("label") else "")
                     for row in flaky[:NOTES_FLAKY_SHOWN])
        if len(flaky) > NOTES_FLAKY_SHOWN:
            lines.append(f"- … and {len(flaky) - NOTES_FLAKY_SHOWN} more, listed in `release-evidence.json`.")
    return lines


def _release_notes(
    *,
    version: str,
    description: str,
    repository: str,
    commit: str,
    tag: str,
    previous_tag: str | None,
    records: Iterable[dict],
    android: dict,
    run_url: str,
    macos_checks: dict,
    verdict: dict[str, list],
    git_sources: list[dict],
    linux_source: str,
) -> str:
    short_commit = commit[:12]
    verify_base = (
        f"gh attestation verify <file> --repo {repository} "
        f"--signer-workflow {repository}/.github/workflows/ci.yml "
        f"--source-digest {commit} --source-ref refs/tags/{tag}"
    )
    lines = [
        f"# Ouroboros {tag}",
        "",
        "## Download",
        "",
        "Choose your platform below. Desktop installers do not require Python or uv. "
        "Experimental Android uses the USB setup guide on an already Magisk-rooted ARM64 device.",
        "",
    ]
    records_by_id = {
        str(record.get("proofId") or ""): record
        for record in records
    }
    for proof_id, label in DOWNLOAD_LABELS.items():
        record = records_by_id.get(proof_id)
        if not record:
            if proof_id in ANDROID_DOWNLOAD_IDS:
                continue
            raise ValueError(f"release notes missing verified asset: {proof_id}")
        name = str(record.get("name") or "")
        expected_name = release_asset_name(proof_id, version)
        if name != expected_name:
            raise ValueError(
                f"release notes asset mismatch for {proof_id}: {name} != {expected_name}"
            )
        url = release_asset_download_url(
            proof_id,
            version,
            repository=repository,
        )
        lines.append(f"- **{label}:** [{name}]({url})")
    authenticode = records_by_id[AUTHENTICODE_PROOF_ID]["authenticode"]
    setup_record = records_by_id[INSTALLER_AUTHENTICODE_PROOF_ID]
    if authenticode["status"] == "signed":
        python = authenticode["pythonUpstream"]
        lines.extend([
            "",
            f"Windows: the Setup installer (`{setup_record['name']}`), `Ouroboros.exe`, and the bundled "
            f"interpreter's `python.exe` and `pythonw.exe` "
            f"(CPython {python['pythonVersion']} from python-build-standalone {python['release']}) "
            "carry timestamped Authenticode signatures "
            f"from **{authenticode['publisher']}** (certificate SHA-1 "
            f"`{authenticode['signerThumbprint']}`); `release-evidence.json` lists each file's "
            "SHA-256 before and after signing. The installer and portable ZIP ship the exact same "
            "payload files. This release signs no other file in the payload, "
            "no Python environment later created from that interpreter and no code that later "
            "Git updates bring, and SmartScreen or antivirus may still warn while the "
            "publisher's reputation builds.",
        ])
    else:
        lines.extend([
            "",
            "Windows: this installer and portable ZIP are unsigned. The release was built without a configured "
            "code-signing certificate, so Windows reports an unknown publisher; check the "
            "downloads against `SHA256SUMS` and their attestations below.",
        ])
    lines.extend(["", _MACOS["download_note"](records_by_id[NOTARIZATION_PROOF_ID]["notarization"])])
    if android["status"] != "verified":
        lines.extend([
            "",
            "Experimental Android artifacts are unavailable for this release: "
            f"{android['reason']}. [CI run]({run_url}). "
            "The independently verified desktop installers remain available above.",
        ])
    lines.extend([
        "",
        f"[Android setup guide](https://github.com/{repository}/blob/{tag}/docs/ANDROID_INSTALL.md): "
        "the installer builds the installed host with a persistent personal signing key. "
        "Installing the reference APK alone does not provision the Linux runtime. "
        "CI artifact checks do not certify root, boot, hardware, or phone runtime behavior.",
        "",
        "Files named `SHA256SUMS`, `release-evidence.json`, `release-smoke-*.json`, "
        "and `sbom-*.cdx.json` are verification evidence, not additional installers.",
        f"[Linux native sources](https://github.com/{repository}/releases/download/{tag}/{linux_source}) "
        "include the GTK and WebKit sources, patches and build inputs for these Linux packages.",
        *(f"`{row['name']}` is the corresponding source (GNU GPL version 2) of the Git {row['gitVersion']} "
          f"that the {row['label']} builds carry for computers without a working Git of their own."
          for row in git_sources),
        "",
        "## What's new",
        "",
        description,
        "",
        "## Release proof",
        "",
        f"This release was built from [`{short_commit}`](https://github.com/{repository}/commit/{commit}) "
        f"by [this workflow run]({run_url}).",
        "Before publication the release workflow passed the full test suite and the skill smoke tests on "
        f"{'Linux, macOS' if 'full-test' in macos_checks['beforePublication'] else 'Linux'} and Windows, required "
        "provider integration, system E2E, UI and Docker smoke tests, and packaged artifact smoke tests.",
        "",
        *_MACOS["proof_note"](macos_checks, run_url),
        *_verdict_lines(verdict, repository),
        "",
        "- `SHA256SUMS` covers the Linux native source archive and each installer, SBOM and smoke receipt."
        + (" It also covers the bundled Git sources." if git_sources else ""),
        "- `release-evidence.json` binds the tag, commit, workflow run, each release job's actual conclusion, artifact hashes, SBOMs, and smoke receipts.",
        "- Each installable platform artifact has GitHub build provenance and a CycloneDX SBOM attestation.",
        f"- Verify build provenance with `{verify_base}`.",
        f"- Verify the CycloneDX attestation with `{verify_base} --predicate-type https://cyclonedx.org/bom`.",
    ])
    if previous_tag:
        lines.extend(
            [
                "",
                f"[Compare {previous_tag}...{tag}](https://github.com/{repository}/compare/{previous_tag}...{tag})",
            ]
        )
    lines.append("")
    return "\n".join(lines)


def command_assemble(args: argparse.Namespace) -> None:
    version = args.version_file.read_text(encoding="utf-8").strip()
    if args.tag != f"v{version}":
        raise ValueError(f"tag/version mismatch: {args.tag} != v{version}")
    release_date, description = _read_release_description(args.readme, version)
    if not re.fullmatch(r"[0-9a-f]{40}", args.commit):
        raise ValueError("commit must be a full lowercase Git SHA")
    # Set but malformed is a broken configuration, never an unsigned release.
    if args.windows_signer_thumbprint and not re.fullmatch(
        r"[0-9A-Fa-f]{40}", args.windows_signer_thumbprint
    ):
        raise ValueError("ESIGNER_CERT_SHA1 is set but is not a 40-hex SHA-1 thumbprint")
    official = args.repository.strip().lower() == "razzant/ouroboros"
    if official and not args.windows_signer_thumbprint:
        raise ValueError(
            "official razzant/ouroboros releases require a signed Windows Setup installer "
            "(ESIGNER_CERT_SHA1 must be configured; unsigned Windows Setup is allowed only on forks)"
        )
    gates = _gate_results(args.gate_result)
    verdict = _test_verdict(args.test_verdict)
    records, android = _proof_files(
        args.directory,
        version,
        commit=args.commit,
        tag=args.tag,
        android_build_result=args.android_build_result,
        android_attestation_result=args.android_attestation_result,
        windows_signer_thumbprint=args.windows_signer_thumbprint,
    )
    if official and _RELEASE_SYNC["_PLAIN_VERSION_RE"].match(version):
        _MACOS["require_notarized"](next(row for row in records if row["proofId"] == NOTARIZATION_PROOF_ID))
    git_sources = _git_sources(args.directory, args.git_pin)
    linux_source = _linux_native_source(args.directory, version)
    sources = {args.directory / row["name"]: row["sha256"] for row in [*git_sources, linux_source]}
    checksum_targets = sorted([*_checksum_targets(args.directory, records), *sources], key=lambda path: path.name)
    checksums = "".join(
        f"{sources.get(path) or sha256_file(path)}  {path.name}\n" for path in checksum_targets
    )
    (args.directory / "SHA256SUMS").write_text(checksums, encoding="utf-8")

    generated_at = args.generated_at or dt.datetime.now(dt.timezone.utc).isoformat()
    macos_checks = _MACOS["CHECKS_BY_EVENT"][args.event]
    evidence = {
        # 3: gates carry actual job conclusions; the run's FLAKY and ACCEPTED tests are recorded.
        # 4: the Git source archives the release carries.
        # 5: the native Linux source archive produced by this build.
        # 6: verdict coverage: missing passes and reports kept from earlier attempts.
        # 7: the macOS artifact's checks of the installed app and of the tagged code; the run's macOS
        #    jobs by name, those that passed before publication and those still to start after it.
        "schemaVersion": 7,
        "kind": "build_time_release_proof",
        "product": "Ouroboros",
        "version": version,
        "releaseDate": release_date,
        "source": {
            "repository": f"https://github.com/{args.repository}",
            "tag": args.tag,
            "commit": args.commit,
        },
        "workflow": {
            "runUrl": args.run_url,
            "gates": [
                *({"name": name, "status": status} for name, status in gates.items()),
                # Verified above from every selected asset's bound receipt.
                {"name": "packaged-artifact-smoke", "status": "passed"},
                {"name": "android-build", "status": args.android_build_result},
            ],
            "macosChecks": macos_checks,
            "testVerdict": verdict,
        },
        "experimentalAndroid": android,
        "generatedAt": generated_at,
        "artifacts": records,
        "gitSources": git_sources,
        "linuxNativeSource": linux_source,
        "verification": {
            "checksums": "SHA256SUMS",
            "attestationCommands": [
                (
                    f"gh attestation verify <file> --repo {args.repository} "
                    f"--signer-workflow {args.repository}/.github/workflows/ci.yml "
                    f"--source-digest {args.commit} --source-ref refs/tags/{args.tag}"
                ),
                (
                    f"gh attestation verify <file> --repo {args.repository} "
                    f"--signer-workflow {args.repository}/.github/workflows/ci.yml "
                    f"--source-digest {args.commit} --source-ref refs/tags/{args.tag} "
                    "--predicate-type https://cyclonedx.org/bom"
                ),
            ],
        },
    }
    _write_json(args.directory / "release-evidence.json", evidence)
    args.notes_output.write_text(
        _release_notes(
            version=version,
            description=description,
            repository=args.repository,
            commit=args.commit,
            tag=args.tag,
            previous_tag=args.previous_tag,
            records=records,
            android=android,
            run_url=args.run_url,
            macos_checks=macos_checks,
            verdict=verdict,
            git_sources=git_sources,
            linux_source=linux_source["name"],
        ),
        encoding="utf-8",
    )
    if args.github_output:
        files = [*checksum_targets, args.directory / "SHA256SUMS", args.directory / "release-evidence.json"]
        _append_github_output(args.github_output, {
            "files_json": json.dumps("\n".join(path.as_posix() for path in files)),
        })


def command_verify_uploaded(args: argparse.Namespace) -> None:
    metadata = _load_json(args.metadata)
    remote_rows = metadata.get("assets")
    if not isinstance(remote_rows, list):
        raise ValueError("release metadata has no assets list")
    remote = {
        row.get("name"): row
        for row in remote_rows
        if isinstance(row, dict) and isinstance(row.get("name"), str)
    }
    evidence = _load_json(args.directory / "release-evidence.json")
    records = evidence.get("artifacts")
    if not isinstance(records, list):
        raise ValueError("release evidence has no proof-accepted artifact list")
    native = evidence.get("linuxNativeSource")
    if not isinstance(native, dict) or native.get("name") != f"native-sources-linux-{evidence['version']}.tar.gz":
        raise ValueError("release evidence lacks the matching native Linux source archive")
    recorded = {row["name"]: row for row in [*records, *(evidence.get("gitSources") or []), native]}
    local_names = {path.name for path in _checksum_targets(args.directory, records)}
    local_names.update(recorded, {"SHA256SUMS", "release-evidence.json"})
    if set(remote) != local_names:
        raise ValueError(
            "uploaded asset set differs from the local allowlist: "
            f"local={sorted(local_names)}, remote={sorted(remote)}"
        )
    for name in sorted(local_names):
        path = args.directory / name
        row = remote[name]
        if row.get("size") != path.stat().st_size:
            raise ValueError(f"uploaded size mismatch for {name}")
        if row.get("digest") != f"sha256:{sha256_file(path)}":
            raise ValueError(f"uploaded digest mismatch for {name}")
        proof = recorded.get(name)
        if proof and (proof.get("size"), f"sha256:{proof.get('sha256')}") != (row["size"], row["digest"]):
            raise ValueError(f"release evidence mismatch for {name}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    locate = commands.add_parser("locate", help="locate and hash one built archive")
    locate.add_argument("--directory", type=Path, default=Path("dist"))
    locate.add_argument("--suffix", action="append", help="match only this asset suffix (repeatable)")
    locate.add_argument("--github-output", type=Path)
    locate.add_argument("--expect-sha256", help="fail unless the archive has this digest")
    locate.set_defaults(func=command_locate)

    smoke = commands.add_parser("record-smoke", help="write a passed smoke receipt")
    smoke.add_argument("--proof-id", required=True)
    smoke.add_argument("--artifact", type=Path, required=True)
    smoke.add_argument("--output", type=Path, required=True)
    smoke.add_argument("--commit", required=True)
    smoke.add_argument("--tag", required=True)
    smoke.add_argument("--check", action="append", default=[])
    smoke.add_argument("--authenticode-thumbprint", default="")
    smoke.add_argument("--authenticode-publisher", default="")
    # The windows-sign job's signed_files output: JSON rows of path, unsignedSha256, sha256.
    smoke.add_argument("--authenticode-files", default="")
    # The windows-sign job's signed_installer output: JSON object of name, unsignedSha256, sha256.
    smoke.add_argument("--authenticode-installer", default="")
    smoke.add_argument("--macos-notarization", choices=("notarized", "not_notarized"))
    # The report of scripts/macos_release_smoke.py: sourceCommit, releaseTag, sha256 and checks.
    smoke.add_argument("--macos-app-checks", type=Path, help="required for macos-arm64, refused for any other")
    smoke.set_defaults(func=command_record_smoke)

    assemble = commands.add_parser("assemble", help="assemble the release proof capsule")
    assemble.add_argument("--directory", type=Path, required=True)
    assemble.add_argument("--version-file", type=Path, default=Path("VERSION"))
    assemble.add_argument("--readme", type=Path, default=Path("README.md"))
    # Names the Git source archives a release must carry and their exact bytes.
    assemble.add_argument("--git-pin", type=Path, default=Path("scripts/git_standalone_pin.json"))
    assemble.add_argument("--repository", required=True)
    assemble.add_argument("--tag", required=True)
    assemble.add_argument("--commit", required=True)
    assemble.add_argument("--run-url", required=True)
    # What started the run decides which macOS jobs came before publication and which follow it.
    assemble.add_argument("--event", choices=tuple(_MACOS["CHECKS_BY_EVENT"]), required=True)
    assemble.add_argument("--previous-tag")
    assemble.add_argument("--generated-at")
    assemble.add_argument("--notes-output", type=Path, required=True)
    assemble.add_argument("--android-build-result", choices=("success", "failure", "cancelled", "skipped", "not_run"), default="not_run")
    assemble.add_argument("--android-attestation-result", choices=("success", "failure", "not_run"), default="not_run")
    # Required, possibly empty: the release states which Windows mode it expects.
    assemble.add_argument("--windows-signer-thumbprint", required=True)
    # One per RELEASE_GATES job, its actual result: ``--gate-result full-test=failure``.
    assemble.add_argument("--gate-result", action="append", default=[], metavar="JOB=RESULT")
    # The `test-verdict` job's table (tests/ci_evidence.py run-verdict), for the notes and the evidence.
    assemble.add_argument("--test-verdict", type=Path, required=True)
    assemble.add_argument("--github-output", type=Path)
    assemble.set_defaults(func=command_assemble)

    verify = commands.add_parser(
        "verify-uploaded", help="verify a release's uploaded files against the local allowlist"
    )
    verify.add_argument("--directory", type=Path, required=True)
    verify.add_argument("--metadata", type=Path, required=True)
    verify.set_defaults(func=command_verify_uploaded)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        args.func(args)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(f"release proof error: {exc}") from exc


if __name__ == "__main__":
    main()
