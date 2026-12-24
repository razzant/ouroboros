"""Exact, immutable Claudexor runtime delivery for packaged Ouroboros."""

from __future__ import annotations

import hashlib
import io
import json
import os
import pathlib
import shutil
import stat
import subprocess
import tarfile
import zipfile

import pytest

from ouroboros import claudexor_runtime as runtime

BUILD_SHA = "1" * 40
OLD_BUILD_SHA = "2" * 40
NODE_VERSION = "24.16.0"
NODE_PLATFORMS = (
    "darwin-arm64",
    "darwin-x64",
    "linux-arm64",
    "linux-x64",
    "win32-x64",
)


def _archive(
    path: pathlib.Path, *, entrypoint: str = "dist/claudexord.js",
    cli_entrypoint: str | None = None,
) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = b"console.log('fixture')\n"
    with tarfile.open(path, "w:gz") as bundle:
        member = tarfile.TarInfo(entrypoint)
        member.size = len(payload)
        member.mode = 0o644
        bundle.addfile(member, io.BytesIO(payload))
        if cli_entrypoint:
            cli = tarfile.TarInfo(cli_entrypoint)
            cli.size = len(payload)
            cli.mode = 0o644
            bundle.addfile(cli, io.BytesIO(payload))
    return path


def _node_artifacts(
    *, exact_key: str = "", exact_archive: pathlib.Path | None = None
) -> dict[str, runtime.NodeRuntimeArtifact]:
    artifacts = {}
    for key in NODE_PLATFORMS:
        suffix = ".zip" if key.startswith("win32-") else ".tar.gz"
        distribution = key.replace("win32-", "win-")
        name = f"node-v{NODE_VERSION}-{distribution}"
        archive = f"{name}{suffix}"
        executable = f"{name}/node.exe" if key.startswith("win32-") else f"{name}/bin/node"
        artifacts[key] = runtime.NodeRuntimeArtifact(
            archive_url=f"https://node.example.test/{archive}",
            sha256="a" * 64,
            size_bytes=1,
            executable=executable,
        )
    if exact_key and exact_archive is not None:
        current = artifacts[exact_key]
        artifacts[exact_key] = runtime.NodeRuntimeArtifact(
            archive_url=f"https://node.example.test/{exact_archive.name}",
            sha256=hashlib.sha256(exact_archive.read_bytes()).hexdigest(),
            size_bytes=exact_archive.stat().st_size,
            executable=current.executable,
        )
    return artifacts


def _pin(
    archive: pathlib.Path,
    *,
    version: str = "3.4.0",
    node_artifacts: dict[str, runtime.NodeRuntimeArtifact] | None = None,
    entrypoint: str = "dist/claudexord.js",
    cli_entrypoint: str | None = None,
) -> runtime.ClaudexorRuntimePin:
    return runtime.ClaudexorRuntimePin(
        version=version,
        build_sha=BUILD_SHA,
        protocol_major=3,
        archive_url=f"https://example.test/releases/{archive.name}",
        sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        size_bytes=archive.stat().st_size,
        node_version=NODE_VERSION,
        node_artifacts=node_artifacts or _node_artifacts(),
        entrypoint=entrypoint,
        cli_entrypoint=cli_entrypoint,
    )


def _metadata(
    root: pathlib.Path,
    *,
    version: str,
    build_sha: str,
    source: str = "cache",
) -> None:
    entrypoint = root / "dist" / "claudexord.js"
    entrypoint.parent.mkdir(parents=True, exist_ok=True)
    entrypoint.write_text("fixture\n", encoding="utf-8")
    (root / "managed-runtime.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "version": version,
                "build_sha": build_sha,
                "protocol_major": 3,
                "archive_sha256": "a" * 64,
                "archive_size": 123,
                "node_version": NODE_VERSION,
                "entrypoint": "dist/claudexord.js",
                "archive_source": source,
            }
        ),
        encoding="utf-8",
    )


def _data_plane(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> pathlib.Path:
    import ouroboros.config as config

    data = tmp_path / "data"
    monkeypatch.setattr(config, "DATA_DIR", data)
    return data


def test_pin_loader_distinguishes_unpublished_from_partial(tmp_path):
    pin_file = tmp_path / "pin.json"
    pin_file.write_text('{"schema_version":1,"release":null}\n', encoding="utf-8")
    assert runtime.load_runtime_pin(pin_file) is None

    pin_file.write_text(
        json.dumps({"schema_version": 1, "release": {"version": "3.4.0"}}),
        encoding="utf-8",
    )
    with pytest.raises(runtime.ClaudexorRuntimeError) as excinfo:
        runtime.load_runtime_pin(pin_file)
    assert excinfo.value.code == "runtime_pin_invalid"
    assert "missing fields" in str(excinfo.value)


def test_tracked_pin_names_a_cli_capable_release():
    """The reviewed pin is the ONE selector of the delivered engine/CLI: the
    tracked release must carry the CLI entrypoint or Connect's vendor-CLI
    install path is structurally unreachable (the exact finding every reviewer
    of this proposal converged on while the pin was still pre-CLI 3.6.0)."""
    pin = runtime.load_runtime_pin()
    assert pin is not None
    assert pin.version == "6.10.0"
    assert pin.build_sha == "df63fb4ed0cc400bb1b82af2881e2d21830d7cce"
    assert pin.cli_entrypoint == "claudexor.bundle.cjs"
    # The pinned engine must also be a proven pre-admission continuation producer:
    # advancing the pin without re-verifying that property would silently drop the
    # continuation_superseded custody rule for the delivered engine.
    from ouroboros.gateways.claudexor_observation import (
        PRE_ADMISSION_CONTINUATION_PRODUCERS,
    )
    assert (pin.version, pin.build_sha) in PRE_ADMISSION_CONTINUATION_PRODUCERS


def test_managed_runtime_layout_stays_inside_legacy_windows_path_budget(
    tmp_path, monkeypatch
):
    _data_plane(monkeypatch, tmp_path)
    archive = _archive(tmp_path / "runtime.tar.gz")
    pin = _pin(archive)

    assert pin.install_name == f"3.4.0-{BUILD_SHA[:12]}"
    assert runtime.managed_runtime_dir(pin).relative_to(
        runtime.managed_runtime_root()
    ) == pathlib.Path(pin.install_name)

    # The current public closure's measured longest relative member is 172
    # characters.  A conservative default Windows profile still stays below
    # legacy MAX_PATH with the shared compact layout; no platform fork needed.
    windows_data_root = pathlib.PureWindowsPath(
        r"C:\Users\twenty-character-user\Ouroboros\data"
    )
    longest_member = (
        "browser-mcp-runtime/node_modules/.pnpm/"
        "@claudexor+schema@file+packages+schema/node_modules/"
        "@claudexor/schema/generated/"
        "ControlCredentialProfilesSnapshotResponse.schema.json"
    )
    assert len(longest_member) == 172
    candidate = windows_data_root / "state" / "cx" / pin.install_name / longest_member
    assert len(str(candidate)) < 260


def test_archive_verification_binds_both_size_and_digest(tmp_path):
    archive = _archive(tmp_path / "runtime.tar.gz")
    pin = _pin(archive)
    assert runtime.verify_runtime_archive(archive, pin) == archive

    archive.write_bytes(archive.read_bytes() + b"x")
    with pytest.raises(runtime.ClaudexorRuntimeError) as excinfo:
        runtime.verify_runtime_archive(archive, pin)
    assert excinfo.value.code == "runtime_archive_size_mismatch"


def test_fetch_existing_valid_archive_wins_without_network(tmp_path, monkeypatch):
    archive = _archive(tmp_path / "runtime.tar.gz")
    pin = _pin(archive)

    class NoNetwork:
        def __init__(self, *_args, **_kwargs):
            raise AssertionError("network must not be opened for a valid durable cache")

    import httpx

    monkeypatch.setattr(httpx, "Client", NoNetwork)
    assert runtime.fetch_runtime_archive(pin, archive) == archive


def test_only_the_apps_own_misses_add_the_owners_extra_certificates(tmp_path, monkeypatch):
    """The app's Claudexor and Node downloads take the owner's file on a miss; a build's fetch keeps httpx's own trust."""
    import ouroboros.platform_layer as platform

    archive = _archive(tmp_path / "runtime.tar.gz")
    pin, trusts, misses = _pin(archive), [], []
    monkeypatch.setattr(runtime, "_fetch_exact_file", lambda **kw: trusts.append(kw["trust"]) or kw["destination"])
    runtime.fetch_runtime_archive(pin, tmp_path / "build.tar.gz")  # scripts/fetch_claudexor_runtime.py
    runtime.fetch_node_archive(next(iter(pin.node_artifacts.values())), tmp_path / "node.tar.gz")
    assert trusts == [None, runtime.downloads_trust]
    monkeypatch.setattr(platform, "bundled_resource_bases", lambda: [])
    monkeypatch.setattr(runtime, "fetch_runtime_archive", lambda _pin, cache, **kw: misses.append(kw) or cache)
    manager = runtime.ClaudexorRuntimeManager(pin)
    assert manager._obtain_archive(pin, archive) == (archive, "cache") and misses == []  # a cached archive: no fetch
    assert manager._obtain_archive(pin, tmp_path / "missing.tar.gz")[1] == "download" and misses == [{"extra_ca": True}]


@pytest.mark.parametrize("kind", ["traversal", "symlink", "device"])
def test_extraction_rejects_escape_links_and_special_files(tmp_path, kind):
    archive = tmp_path / f"{kind}.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        member = tarfile.TarInfo("../escape" if kind == "traversal" else "entry")
        if kind == "symlink":
            member.type = tarfile.SYMTYPE
            member.linkname = "outside"
        elif kind == "device":
            member.type = tarfile.CHRTYPE
        else:
            member.size = 1
        bundle.addfile(member, io.BytesIO(b"x") if member.size else None)
    destination = tmp_path / "out"
    destination.mkdir()
    with pytest.raises(runtime.ClaudexorRuntimeError) as excinfo:
        runtime.ClaudexorRuntimeManager._extract_archive(archive, destination)
    assert excinfo.value.code == "runtime_archive_unsafe"
    assert not (tmp_path / "escape").exists()


def test_extraction_accepts_a_normal_tar_root_entry(tmp_path):
    archive = tmp_path / "rooted.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        root = tarfile.TarInfo(".")
        root.type = tarfile.DIRTYPE
        root.mode = 0o755
        bundle.addfile(root)
        payload = b"ok\n"
        member = tarfile.TarInfo("dist/claudexord.js")
        member.size = len(payload)
        member.mode = 0o644
        bundle.addfile(member, io.BytesIO(payload))
    destination = tmp_path / "out"
    destination.mkdir()
    runtime.ClaudexorRuntimeManager._extract_archive(archive, destination)
    assert (destination / "dist" / "claudexord.js").read_bytes() == b"ok\n"


def test_seed_install_uses_bundled_node_and_records_real_source(tmp_path, monkeypatch):
    _data_plane(monkeypatch, tmp_path)
    seed = _archive(tmp_path / "bundle" / "claudexor-runtime" / "runtime.tar.gz")
    pin = _pin(seed)
    node = tmp_path / "bundle" / "node-standalone" / "bin" / "node"
    node.parent.mkdir(parents=True)
    node.write_text("node fixture\n", encoding="utf-8")

    import ouroboros.platform_layer as platform

    monkeypatch.setattr(platform, "bundled_resource_bases", lambda: [tmp_path / "bundle"])
    monkeypatch.setattr(
        platform,
        "embedded_node_candidates",
        lambda base: [pathlib.Path(base) / "node-standalone" / "bin" / "node"],
    )
    monkeypatch.setattr(
        platform,
        "probe_node_version",
        lambda candidate: NODE_VERSION if pathlib.Path(candidate).is_file() else "",
    )
    manager = runtime.ClaudexorRuntimeManager(pin)
    probes = []
    monkeypatch.setattr(
        manager,
        "_probe",
        lambda command, exact_pin: probes.append((list(command), exact_pin)) or NODE_VERSION,
    )

    command = manager.ensure()
    target = runtime.managed_runtime_dir(pin)
    kept = pathlib.Path(command[0])  # the bundle's Node copied in once: the daemon outlives the app
    assert command == [str(kept), str(target / pin.entrypoint)] and kept.read_bytes() == node.read_bytes()
    assert kept.parents[2].parent == runtime.managed_runtime_root() / "node"
    assert probes and all(probe_pin == pin for _, probe_pin in probes)
    metadata = json.loads((target / "managed-runtime.json").read_text(encoding="utf-8"))
    assert metadata["archive_source"] == "bundle_seed"
    assert metadata["build_sha"] == BUILD_SHA
    assert manager.status()["source"] == "bundle_seed"


def test_clean_source_install_fetches_exact_managed_node_in_the_same_ensure(
    tmp_path, monkeypatch
):
    _data_plane(monkeypatch, tmp_path)
    source_root = tmp_path / "clean-source"
    closure = _archive(source_root / "claudexor-runtime" / "runtime.tar.gz")
    node_archive = tmp_path / f"node-v{NODE_VERSION}-linux-x64.tar.gz"
    node_member = f"node-v{NODE_VERSION}-linux-x64/bin/node"
    payload = b"managed node fixture\n"
    with tarfile.open(node_archive, "w:gz") as bundle:
        member = tarfile.TarInfo(node_member)
        member.size = len(payload)
        member.mode = 0o755
        bundle.addfile(member, io.BytesIO(payload))
    pin = _pin(
        closure,
        node_artifacts=_node_artifacts(
            exact_key="linux-x64", exact_archive=node_archive
        ),
    )

    import ouroboros.platform_layer as platform

    monkeypatch.setattr(platform, "bundled_resource_bases", lambda: [source_root])
    monkeypatch.setattr(platform, "node_distribution_platform", lambda: "linux-x64")
    monkeypatch.setattr(
        platform,
        "embedded_node_candidates",
        lambda base: [pathlib.Path(base) / "node-standalone" / "bin" / "node"],
    )
    monkeypatch.setattr(
        platform,
        "probe_node_version",
        lambda candidate: NODE_VERSION if pathlib.Path(candidate).is_file() else "",
    )

    def fetch_fixture(artifact, destination):
        pathlib.Path(destination).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(node_archive, destination)
        return runtime.verify_node_archive(destination, artifact)

    monkeypatch.setattr(runtime, "fetch_node_archive", fetch_fixture)
    manager = runtime.ClaudexorRuntimeManager(pin)
    monkeypatch.setattr(manager, "_probe", lambda _command, _pin: NODE_VERSION)

    command = manager.ensure()

    assert pathlib.Path(command[0]).is_relative_to(runtime.managed_runtime_root())
    assert pathlib.Path(command[0]).parts[-3:] == ("node-standalone", "bin", "node")
    assert manager._resolve_preserved_node(NODE_VERSION) == str(
        pathlib.Path(command[0]).resolve())
    assert not (source_root / "node-standalone").exists()
    metadata = json.loads(
        (
            pathlib.Path(command[0]).parents[2]
            / "managed-node.json"
        ).read_text(encoding="utf-8")
    )
    assert metadata["archive_sha256"] == pin.node_artifacts["linux-x64"].sha256
    assert metadata["version"] == NODE_VERSION


def test_daemon_only_resolution_reuses_legacy_node_metadata_without_download(tmp_path, monkeypatch):
    """Schema-1 node metadata written by a pre-CLI install stays valid for the
    DAEMON's resolution even under a CLI-capable pin: the executable-only node
    keeps serving claudexord, while the CLI resolver separately demands the
    schema-2 npm pair (its own tests below)."""
    _data_plane(monkeypatch, tmp_path)
    pin = runtime.load_runtime_pin()
    assert pin is not None and pin.cli_entrypoint is not None
    artifact = pin.node_artifacts["linux-x64"]
    root = runtime.managed_node_dir(pin, "linux-x64")
    node = root / "node-standalone" / "bin" / "node"
    node.parent.mkdir(parents=True)
    node.write_bytes(b"legacy exact node\n")
    (root / "managed-node.json").write_text(json.dumps({
        "schema_version": 1,
        "version": pin.node_version,
        "platform": "linux-x64",
        "archive_url": artifact.archive_url,
        "archive_sha256": artifact.sha256,
        "archive_size": artifact.size_bytes,
        "archive_executable": artifact.executable,
    }), encoding="utf-8")

    import ouroboros.platform_layer as platform

    monkeypatch.setattr(platform, "bundled_resource_bases", lambda: [])
    monkeypatch.setattr(platform, "node_distribution_platform", lambda: "linux-x64")
    monkeypatch.setattr(
        platform, "embedded_node_candidates",
        lambda base: [pathlib.Path(base) / "node-standalone" / "bin" / "node"],
    )
    monkeypatch.setattr(platform, "probe_node_version", lambda candidate: (
        pin.node_version if candidate == str(node) else ""))
    monkeypatch.setattr(runtime, "fetch_node_archive", lambda *_a, **_kw: (
        pytest.fail("legacy exact Node must not be downloaded again")))

    assert runtime.ClaudexorRuntimeManager(pin)._ensure_node(pin) == str(node)


@pytest.mark.parametrize("schema", [1, 2])
def test_preserved_node_reader_accepts_exact_supported_metadata_schemas(
    tmp_path, monkeypatch, schema
):
    _data_plane(monkeypatch, tmp_path)
    root = runtime.managed_runtime_root() / "node" / f"{NODE_VERSION}-linux-x64"
    node = root / "node-standalone" / "bin" / "node"
    node.parent.mkdir(parents=True)
    node.write_bytes(b"exact node\n")
    metadata = {
        "schema_version": schema,
        "version": NODE_VERSION,
        "platform": "linux-x64",
        "archive_url": f"https://node.example.test/node-v{NODE_VERSION}-linux-x64.tar.gz",
        "archive_sha256": "a" * 64,
        "archive_size": 123,
        "archive_executable": f"node-v{NODE_VERSION}-linux-x64/bin/node",
    }
    if schema == 2:
        metadata["archive_npm_cli"] = (
            f"node-v{NODE_VERSION}-linux-x64/lib/node_modules/npm/bin/npm-cli.js"
        )
    (root / "managed-node.json").write_text(json.dumps(metadata), encoding="utf-8")

    import ouroboros.platform_layer as platform

    monkeypatch.setattr(platform, "bundled_resource_bases", lambda: [])
    monkeypatch.setattr(platform, "node_distribution_platform", lambda: "linux-x64")
    monkeypatch.setattr(
        platform, "embedded_node_candidates",
        lambda base: [pathlib.Path(base) / "node-standalone" / "bin" / "node"],
    )
    monkeypatch.setattr(
        platform, "probe_node_version",
        lambda candidate: NODE_VERSION if candidate == str(node) else "",
    )

    manager = runtime.ClaudexorRuntimeManager(None)
    assert manager._resolve_preserved_node(NODE_VERSION) == str(node.resolve())


@pytest.mark.parametrize("payload", [
    {"schema_version": 3, "version": NODE_VERSION, "platform": "linux-x64"},
    {"schema_version": 2, "version": "bad", "platform": "linux-x64"},
    [],
])
def test_preserved_node_reader_rejects_future_or_malformed_metadata_typed(
    tmp_path, monkeypatch, payload
):
    _data_plane(monkeypatch, tmp_path)
    root = runtime.managed_runtime_root() / "node" / f"{NODE_VERSION}-linux-x64"
    root.mkdir(parents=True)
    (root / "managed-node.json").write_text(json.dumps(payload), encoding="utf-8")

    import ouroboros.platform_layer as platform

    monkeypatch.setattr(platform, "bundled_resource_bases", lambda: [])
    monkeypatch.setattr(platform, "node_distribution_platform", lambda: "linux-x64")
    with pytest.raises(runtime.ClaudexorRuntimeError) as excinfo:
        runtime.ClaudexorRuntimeManager(None)._resolve_preserved_node(NODE_VERSION)
    assert excinfo.value.code == "runtime_serving_node_metadata_invalid"


def test_cli_command_installs_exact_closure_and_managed_node_npm_tree(tmp_path, monkeypatch):
    _data_plane(monkeypatch, tmp_path)
    source_root = tmp_path / "bundle"
    closure = _archive(
        source_root / "claudexor-runtime" / "runtime.tar.gz",
        entrypoint="claudexord.bundle.cjs",
        cli_entrypoint="claudexor.bundle.cjs",
    )
    distribution = f"node-v{NODE_VERSION}-linux-x64"
    node_member = f"{distribution}/bin/node"
    npm_cli = f"{distribution}/lib/node_modules/npm/bin/npm-cli.js"
    npm_package = f"{distribution}/lib/node_modules/npm/package.json"
    node_archive = tmp_path / f"{distribution}.tar.gz"
    with tarfile.open(node_archive, "w:gz") as bundle:
        for name, payload, mode in (
            (node_member, b"node\n", 0o755),
            (npm_cli, b"npm cli\n", 0o755),
            (npm_package, b"{}\n", 0o644),
        ):
            member = tarfile.TarInfo(name)
            member.size, member.mode = len(payload), mode
            bundle.addfile(member, io.BytesIO(payload))
    pin = _pin(
        closure,
        node_artifacts=_node_artifacts(exact_key="linux-x64", exact_archive=node_archive),
        entrypoint="claudexord.bundle.cjs",
        cli_entrypoint="claudexor.bundle.cjs",
    )

    import ouroboros.platform_layer as platform

    monkeypatch.setattr(platform, "bundled_resource_bases", lambda: [source_root])
    monkeypatch.setattr(platform, "node_distribution_platform", lambda: "linux-x64")
    monkeypatch.setattr(
        platform, "embedded_node_candidates",
        lambda base: [pathlib.Path(base) / "node-standalone" / "bin" / "node"],
    )
    monkeypatch.setattr(platform, "probe_node_version", lambda candidate: (
        NODE_VERSION if pathlib.Path(candidate).is_file() else ""))
    fetches = []

    def fetch_fixture(artifact, destination):
        fetches.append(artifact.archive_url)
        pathlib.Path(destination).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(node_archive, destination)
        return runtime.verify_node_archive(destination, artifact)

    monkeypatch.setattr(runtime, "fetch_node_archive", fetch_fixture)
    manager = runtime.ClaudexorRuntimeManager(pin)
    monkeypatch.setattr(manager, "_probe", lambda _command, _pin: NODE_VERSION)

    command = manager.ensure_cli_command()
    node_root = pathlib.Path(command[0]).parents[1]
    assert node_root.parent.name.startswith(runtime.managed_node_dir(pin, "linux-x64").name + ".g-")
    assert command == [str(node_root / "bin" / "node"),
                       str(runtime.managed_runtime_dir(pin) / "claudexor.bundle.cjs")]
    assert (node_root / "lib/node_modules/npm/bin/npm-cli.js").read_bytes() == b"npm cli\n"
    # The skill npm installer's seam (isolated_deps): the npm CLI it derives from this command is the delivered one.
    assert manager._managed_npm_cli(pathlib.Path(command[0])).read_bytes() == b"npm cli\n"
    assert (node_root / "lib/node_modules/npm/package.json").read_bytes() == b"{}\n"
    node_metadata = json.loads((node_root.parent / "managed-node.json").read_text())
    assert node_metadata["schema_version"] == 2
    assert node_metadata["archive_npm_cli"] == npm_cli
    assert manager.ensure_cli_command() == command
    assert len(fetches) == 1


def test_windows_cli_command_installs_exact_closure_and_managed_node_npm_tree(tmp_path, monkeypatch):
    _data_plane(monkeypatch, tmp_path)
    source_root = tmp_path / "bundle"
    closure = _archive(
        source_root / "claudexor-runtime" / "runtime.tar.gz",
        entrypoint="claudexord.bundle.cjs",
        cli_entrypoint="claudexor.bundle.cjs",
    )
    distribution = f"node-v{NODE_VERSION}-win-x64"
    node_member = f"{distribution}/node.exe"
    npm_cli = f"{distribution}/node_modules/npm/bin/npm-cli.js"
    npm_package = f"{distribution}/node_modules/npm/package.json"
    node_archive = tmp_path / f"{distribution}.zip"
    with zipfile.ZipFile(node_archive, "w") as bundle:
        bundle.writestr(node_member, b"node\n")
        bundle.writestr(npm_cli, b"npm cli\n")
        bundle.writestr(npm_package, b"{}\n")
    pin = _pin(
        closure,
        node_artifacts=_node_artifacts(exact_key="win32-x64", exact_archive=node_archive),
        entrypoint="claudexord.bundle.cjs",
        cli_entrypoint="claudexor.bundle.cjs",
    )

    import ouroboros.platform_layer as platform

    monkeypatch.setattr(platform, "bundled_resource_bases", lambda: [source_root])
    monkeypatch.setattr(platform, "node_distribution_platform", lambda: "win32-x64")
    monkeypatch.setattr(
        platform, "embedded_node_candidates",
        lambda base: [pathlib.Path(base) / "node-standalone" / "node.exe"],
    )
    monkeypatch.setattr(platform, "probe_node_version", lambda candidate: (
        NODE_VERSION if pathlib.Path(candidate).is_file() else ""))
    fetches = []

    def fetch_fixture(artifact, destination):
        fetches.append(artifact.archive_url)
        pathlib.Path(destination).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(node_archive, destination)
        return runtime.verify_node_archive(destination, artifact)

    monkeypatch.setattr(runtime, "fetch_node_archive", fetch_fixture)
    manager = runtime.ClaudexorRuntimeManager(pin)
    monkeypatch.setattr(manager, "_probe", lambda _command, _pin: NODE_VERSION)

    command = manager.ensure_cli_command()
    node_root = pathlib.Path(command[0]).parent
    assert node_root.parent.name.startswith(runtime.managed_node_dir(pin, "win32-x64").name + ".g-")
    assert command == [str(node_root / "node.exe"), str(runtime.managed_runtime_dir(pin) / "claudexor.bundle.cjs")]
    assert (node_root / "node_modules/npm/bin/npm-cli.js").read_bytes() == b"npm cli\n"
    assert (node_root / "node_modules/npm/package.json").read_bytes() == b"{}\n"
    node_metadata = json.loads((node_root.parent / "managed-node.json").read_text())
    assert node_metadata["schema_version"] == 2
    assert node_metadata["archive_npm_cli"] == npm_cli
    assert manager.ensure_cli_command() == command
    assert fetches == [pin.node_artifacts["win32-x64"].archive_url]


def test_node_archive_rejects_npm_links(tmp_path, monkeypatch):
    distribution = f"node-v{NODE_VERSION}-linux-x64"
    node_member = f"{distribution}/bin/node"
    npm_cli = f"{distribution}/lib/node_modules/npm/bin/npm-cli.js"
    archive = tmp_path / "node.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        node = tarfile.TarInfo(node_member)
        node.size = 1
        bundle.addfile(node, io.BytesIO(b"n"))
        link = tarfile.TarInfo(npm_cli)
        link.type = tarfile.SYMTYPE
        link.linkname = "/tmp/npm-cli.js"
        bundle.addfile(link)
    artifact = runtime.NodeRuntimeArtifact(
        archive_url="https://node.example.test/node.tar.gz",
        sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        size_bytes=archive.stat().st_size,
        executable=node_member,
    )
    destination = tmp_path / "out/node-standalone/bin/node"
    destination.parent.mkdir(parents=True)
    with pytest.raises(runtime.ClaudexorRuntimeError) as excinfo:
        runtime.ClaudexorRuntimeManager._extract_node_archive(
            archive, artifact, destination,
            archive_npm_cli=npm_cli,
            npm_root=tmp_path / "out/node-standalone/lib/node_modules/npm",
        )
    assert excinfo.value.code == "runtime_node_archive_invalid"

def test_windows_node_archive_extracts_reviewed_npm(tmp_path):
    distribution = f"node-v{NODE_VERSION}-win-x64"
    node_member = f"{distribution}/node.exe"
    npm_cli = f"{distribution}/node_modules/npm/bin/npm-cli.js"
    archive = tmp_path / "node.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr(node_member, b"node")
        bundle.writestr(npm_cli, b"npm")
    artifact = runtime.NodeRuntimeArtifact(
        archive_url="https://node.example.test/node.zip",
        sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        size_bytes=archive.stat().st_size,
        executable=node_member,
    )
    destination = tmp_path / "out/node-standalone/node.exe"
    destination.parent.mkdir(parents=True)
    npm_root = runtime.ClaudexorRuntimeManager._managed_npm_cli(destination).parent.parent
    runtime.ClaudexorRuntimeManager._extract_node_archive(
        archive, artifact, destination, archive_npm_cli=npm_cli, npm_root=npm_root
    )
    assert destination.read_bytes() == b"node"
    assert (npm_root / "bin" / "npm-cli.js").read_bytes() == b"npm"


@pytest.mark.parametrize("nested_name", ("D:escaped.js", "lib/stream:entry.js"))
def test_windows_node_archive_rejects_drive_relative_or_stream_in_nested_npm_path(tmp_path, nested_name):
    distribution = f"node-v{NODE_VERSION}-win-x64"
    node_member = f"{distribution}/node.exe"
    npm_cli = f"{distribution}/node_modules/npm/bin/npm-cli.js"
    archive = tmp_path / "node.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr(node_member, b"node")
        bundle.writestr(npm_cli, b"npm")
        bundle.writestr(f"{distribution}/node_modules/npm/{nested_name}", b"unsafe")
    artifact = runtime.NodeRuntimeArtifact(
        archive_url="https://node.example.test/node.zip",
        sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        size_bytes=archive.stat().st_size,
        executable=node_member,
    )
    destination = tmp_path / "out/node-standalone/node.exe"
    destination.parent.mkdir(parents=True)
    npm_root = runtime.ClaudexorRuntimeManager._managed_npm_cli(destination).parent.parent

    with pytest.raises(runtime.ClaudexorRuntimeError) as excinfo:
        runtime.ClaudexorRuntimeManager._extract_node_archive(
            archive, artifact, destination, archive_npm_cli=npm_cli, npm_root=npm_root
        )
    assert excinfo.value.code == "runtime_node_archive_invalid"


def test_official_windows_zip_shape_extracts_only_node_and_the_npm_tree(tmp_path):
    # The shape measured in the pinned node-v24.16.0-win-x64.zip: MS-DOS entries
    # (create_system 0, no Unix type bits), explicit directory entries, and shell
    # launchers beside node.exe that the managed toolchain must not materialize.
    distribution = f"node-v{NODE_VERSION}-win-x64"
    npm_cli = f"{distribution}/node_modules/npm/bin/npm-cli.js"
    archive = tmp_path / "node.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        for name in (f"{distribution}/", f"{distribution}/node_modules/",
                     f"{distribution}/node_modules/npm/", f"{distribution}/node_modules/npm/bin/",
                     f"{distribution}/node_modules/corepack/"):
            entry = zipfile.ZipInfo(name)
            entry.create_system, entry.external_attr = 0, 0x10
            bundle.writestr(entry, b"")
        for name, payload in ((f"{distribution}/node.exe", b"node"), (npm_cli, b"npm"),
                              (f"{distribution}/node_modules/npm/package.json", b"{}"),
                              (f"{distribution}/node_modules/corepack/package.json", b"{}"),
                              (f"{distribution}/npm.cmd", b"@echo off"),
                              (f"{distribution}/npm.ps1", b"#ps"), (f"{distribution}/npx.cmd", b"@echo off")):
            entry = zipfile.ZipInfo(name)
            entry.create_system, entry.external_attr = 0, 0x20
            bundle.writestr(entry, payload)
    artifact = runtime.NodeRuntimeArtifact(
        archive_url="https://node.example.test/node.zip",
        sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        size_bytes=archive.stat().st_size,
        executable=f"{distribution}/node.exe",
    )
    destination = tmp_path / "out/node-standalone/node.exe"
    destination.parent.mkdir(parents=True)
    npm_root = runtime.ClaudexorRuntimeManager._managed_npm_cli(destination).parent.parent

    runtime.ClaudexorRuntimeManager._extract_node_archive(
        archive, artifact, destination, archive_npm_cli=npm_cli, npm_root=npm_root
    )

    extracted = sorted(path.relative_to(destination.parent).as_posix()
                       for path in destination.parent.rglob("*") if path.is_file())
    assert extracted == ["node.exe", "node_modules/npm/bin/npm-cli.js", "node_modules/npm/package.json"]


@pytest.mark.parametrize(
    ("special_member", "file_type"),
    (("node", stat.S_IFCHR), ("npm", stat.S_IFIFO), ("npm", stat.S_IFLNK)),
)
def test_windows_node_archive_rejects_special_members(tmp_path, special_member, file_type):
    distribution = f"node-v{NODE_VERSION}-win-x64"
    node_member = f"{distribution}/node.exe"
    npm_cli = f"{distribution}/node_modules/npm/bin/npm-cli.js"
    archive = tmp_path / "node.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        for name, payload in ((node_member, b"node"), (npm_cli, b"npm")):
            if special_member == "node" and name == node_member or special_member == "npm" and name == npm_cli:
                entry = zipfile.ZipInfo(name)
                entry.create_system = 3
                entry.external_attr = (file_type | 0o777) << 16
                bundle.writestr(entry, payload)
            else:
                bundle.writestr(name, payload)
    artifact = runtime.NodeRuntimeArtifact(
        archive_url="https://node.example.test/node.zip",
        sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        size_bytes=archive.stat().st_size,
        executable=node_member,
    )
    destination = tmp_path / "out/node-standalone/node.exe"
    destination.parent.mkdir(parents=True)
    npm_root = runtime.ClaudexorRuntimeManager._managed_npm_cli(destination).parent.parent

    with pytest.raises(runtime.ClaudexorRuntimeError) as excinfo:
        runtime.ClaudexorRuntimeManager._extract_node_archive(
            archive, artifact, destination, archive_npm_cli=npm_cli, npm_root=npm_root
        )
    assert excinfo.value.code == "runtime_node_archive_invalid"

def test_windows_cli_toolchain_accepts_reviewed_node_artifact(tmp_path, monkeypatch):
    _data_plane(monkeypatch, tmp_path)
    closure = _archive(tmp_path / "runtime.tar.gz", cli_entrypoint="claudexor.bundle.cjs")
    pin = _pin(closure, cli_entrypoint="claudexor.bundle.cjs")
    import ouroboros.platform_layer as platform

    monkeypatch.setattr(platform, "node_distribution_platform", lambda: "win32-x64")
    key, selected = runtime.ClaudexorRuntimeManager(pin)._cli_node_artifact(pin)
    assert key == "win32-x64"
    assert selected == pin.node_artifacts["win32-x64"]


def test_managed_pin_never_falls_back_to_random_path_binary(tmp_path, monkeypatch):
    archive = _archive(tmp_path / "runtime.tar.gz")
    pin = _pin(archive)
    external = tmp_path / "claudexord"
    external.write_text("external\n", encoding="utf-8")
    monkeypatch.setattr(runtime.shutil, "which", lambda _name: str(external))
    manager = runtime.ClaudexorRuntimeManager(pin)
    assert manager.resolve_command() == []

    def fail_install(*_args, **_kwargs):
        raise runtime.ClaudexorRuntimeError("runtime_download_failed", "offline")

    monkeypatch.setattr(manager, "_install", fail_install)
    with pytest.raises(runtime.ClaudexorRuntimeError) as excinfo:
        manager.ensure()
    assert excinfo.value.code == "runtime_download_failed"
    assert manager.status()["state"] == "error"

    compatibility = runtime.ClaudexorRuntimeManager(None)
    assert compatibility.resolve_command() == [str(external)]


def test_invalid_tracked_pin_never_degrades_to_path_compatibility(tmp_path, monkeypatch):
    external = tmp_path / "claudexord"
    external.write_text("external\n", encoding="utf-8")
    monkeypatch.setattr(runtime.shutil, "which", lambda _name: str(external))

    def invalid_pin():
        raise runtime.ClaudexorRuntimeError("runtime_pin_invalid", "partial release")

    monkeypatch.setattr(runtime, "load_runtime_pin", invalid_pin)
    manager = runtime.ClaudexorRuntimeManager()
    assert manager.resolve_command() == []
    assert manager.status()["state"] == "error"
    with pytest.raises(runtime.ClaudexorRuntimeError) as excinfo:
        manager.ensure()
    assert excinfo.value.code == "runtime_pin_invalid"


def test_status_is_read_only_and_exposes_update_before_and_after_staging(
    tmp_path, monkeypatch
):
    _data_plane(monkeypatch, tmp_path)
    archive = _archive(tmp_path / "runtime.tar.gz")
    pin = _pin(archive)
    manager = runtime.ClaudexorRuntimeManager(pin)

    before = manager.status(
        running=True,
        engine_version="3.2.1",
        engine_build_sha=OLD_BUILD_SHA,
    )
    assert before == {
        "state": "update_available",
        "version": "3.2.1",
        "target_version": "3.4.0",
        "staged_version": "",
        "build_sha": OLD_BUILD_SHA,
        "source": "",
        "node_version": "",
        "last_error": None,
    }
    assert not runtime.managed_runtime_root().exists()

    old_root = runtime.managed_runtime_root() / f"3.2.1-{OLD_BUILD_SHA[:12]}"
    _metadata(old_root, version="3.2.1", build_sha=OLD_BUILD_SHA, source="cache")
    preserved = manager.status()
    assert preserved["state"] == "update_available"
    assert (preserved["version"], preserved["source"]) == ("3.2.1", "cache")

    target = runtime.managed_runtime_dir(pin)
    _metadata(target, version=pin.version, build_sha=pin.build_sha, source="download")
    # Target metadata is exact only when its archive identity also matches the pin.
    target_meta = json.loads((target / "managed-runtime.json").read_text(encoding="utf-8"))
    target_meta.update(archive_sha256=pin.sha256, archive_size=pin.size_bytes)
    (target / "managed-runtime.json").write_text(json.dumps(target_meta), encoding="utf-8")

    staged = manager.status(
        running=True,
        engine_version="3.2.1",
        engine_build_sha=OLD_BUILD_SHA,
    )
    assert staged["state"] == "update_staged"
    assert staged["staged_version"] == pin.version
    assert staged["source"] == "download"
    ready = manager.status(
        running=True,
        engine_version=pin.version,
        engine_build_sha=pin.build_sha,
    )
    assert ready["state"] == "ready"


def test_status_never_stages_a_lower_pin_under_a_newer_engine(tmp_path, monkeypatch):
    """Planned restarts keep a newer engine (server_restart), so its lower pin never 'activates'."""
    _data_plane(monkeypatch, tmp_path)
    archive = _archive(tmp_path / "runtime.tar.gz")
    pin = _pin(archive)
    manager = runtime.ClaudexorRuntimeManager(pin)

    def serving(version, *, running=True):
        return manager.status(running=running, engine_version=version, engine_build_sha=OLD_BUILD_SHA)

    assert serving("3.5.0")["state"] == "newer_serving"  # not installed yet: no update either
    target = runtime.managed_runtime_dir(pin)
    target.mkdir(parents=True)
    (target / "managed-runtime.json").write_text("{broken", encoding="utf-8")
    assert serving("3.5.0")["state"] == "error"  # a damaged target still asks for repair
    _metadata(target, version=pin.version, build_sha=pin.build_sha, source="download")
    target_meta = json.loads((target / "managed-runtime.json").read_text(encoding="utf-8"))
    target_meta.update(archive_sha256=pin.sha256, archive_size=pin.size_bytes)
    (target / "managed-runtime.json").write_text(json.dumps(target_meta), encoding="utf-8")

    for newer in ("3.4.1", "3.5.0", "10.0.0"):
        status = serving(newer)
        assert (status["state"], status["staged_version"], status["target_version"]) == (
            "newer_serving", "", pin.version), newer
    # Same release on another build, an older engine and unordered spellings keep the staged update.
    for other in (pin.version, "3.3.9", "v3.5.0", "3.5.0-rc.1", ""):
        status = serving(other)
        assert (status["state"], status["staged_version"]) == ("update_staged", pin.version), other
    assert serving("3.5.0", running=False)["state"] == "ready"  # no live handshake, no serving claim
    override = tmp_path / "claudexord-override"
    override.write_text("fixture\n", encoding="utf-8")
    monkeypatch.setenv("OUROBOROS_CLAUDEXOR_BIN", str(override))
    assert serving("3.5.0")["state"] == "ready"  # an explicit override keeps its own answer


def test_status_names_a_newer_engine_before_the_lower_pin_is_installed(tmp_path, monkeypatch):
    """A successor reads status before the ensure that installs its lower tree: no 'Update & connect'."""
    _data_plane(monkeypatch, tmp_path)
    pin = _pin(_archive(tmp_path / "runtime.tar.gz"))
    manager = runtime.ClaudexorRuntimeManager(pin)

    def serving(version, *, running=True):
        return manager.status(running=running, engine_version=version, engine_build_sha=OLD_BUILD_SHA)

    _metadata(runtime.managed_runtime_root() / f"3.5.0-{OLD_BUILD_SHA[:12]}", version="3.5.0",
              build_sha=OLD_BUILD_SHA)  # the outgoing generation's tree; the target is absent
    status = serving("3.5.0")
    assert [status[key] for key in ("state", "version", "target_version", "staged_version", "source")] == [
        "newer_serving", "3.5.0", pin.version, "", "cache"]
    assert not runtime.managed_runtime_dir(pin).exists()
    # No handshake, unordered spellings, the pin's release on another build and an older engine keep the update.
    for version, running in (("3.5.0", False), ("v3.5.0", True), ("3.5.0-rc.1", True), ("", True),
                             (pin.version, True), ("3.3.9", True)):
        assert serving(version, running=running)["state"] == "update_available", version
    lock = runtime.managed_runtime_root() / "install.lock"
    lock.write_text("", encoding="utf-8")  # another process is installing the lower tree
    assert serving("3.5.0")["state"] == "installing"
    lock.unlink()

    def offline(*_args, **_kwargs):
        raise runtime.ClaudexorRuntimeError("runtime_download_failed", "offline")

    monkeypatch.setattr(manager, "_install", offline)
    with pytest.raises(runtime.ClaudexorRuntimeError):
        manager.ensure()
    # The live newer engine outranks a failed install of the lower pin (no attach retries that install); once it is not
    # serving, the failed install asks for repair.
    assert serving("3.5.0")["state"] == "newer_serving"
    assert serving("3.5.0", running=False)["state"] == "error"
    override = tmp_path / "claudexord-override"
    override.write_text("fixture\n", encoding="utf-8")
    monkeypatch.setenv("OUROBOROS_CLAUDEXOR_BIN", str(override))
    assert serving("3.5.0")["state"] == "ready"


def test_status_distinguishes_fresh_missing_from_a_corrupt_target(tmp_path, monkeypatch):
    """Fresh absence means Install; a broken immutable target means Fix."""
    _data_plane(monkeypatch, tmp_path)
    archive = _archive(tmp_path / "runtime.tar.gz")
    pin = _pin(archive)
    manager = runtime.ClaudexorRuntimeManager(pin)

    fresh = manager.status()
    assert fresh["state"] == "missing"
    assert fresh["last_error"] is None

    target = runtime.managed_runtime_dir(pin)
    target.mkdir(parents=True)
    (target / "managed-runtime.json").write_text("{broken", encoding="utf-8")

    corrupt = manager.status()
    assert corrupt["state"] == "error"
    assert corrupt["last_error"] == "managed runtime files are incomplete or fail identity checks"


def test_probe_requires_exact_bundled_node_and_stamped_identity(tmp_path, monkeypatch):
    archive = _archive(tmp_path / "runtime.tar.gz")
    pin = _pin(archive)
    manager = runtime.ClaudexorRuntimeManager(pin)

    import ouroboros.platform_layer as platform

    monkeypatch.setattr(platform, "probe_node_version", lambda _path: "24.15.0")
    with pytest.raises(runtime.ClaudexorRuntimeError) as excinfo:
        manager._probe(["/bundle/node", "/runtime/daemon.js"], pin)
    assert excinfo.value.code == "runtime_node_version_mismatch"

    monkeypatch.setattr(platform, "probe_node_version", lambda _path: NODE_VERSION)
    monkeypatch.setenv("CLAUDEXOR_BUILD_SHA", BUILD_SHA)
    seen = {}

    def fake_run(*_args, **kwargs):
        seen["env"] = kwargs["env"]
        return subprocess.CompletedProcess(
            [], 0, stdout=json.dumps({"version": pin.version, "buildSha": OLD_BUILD_SHA}) + "\n"
        )

    monkeypatch.setattr(runtime.subprocess, "run", fake_run)
    with pytest.raises(runtime.ClaudexorRuntimeError) as excinfo:
        manager._probe(["/bundle/node", "/runtime/daemon.js"], pin)
    assert excinfo.value.code == "runtime_probe_identity_mismatch"
    assert "CLAUDEXOR_BUILD_SHA" not in seen["env"]


def test_serving_role_uses_exact_preserved_tree_not_staged_pin(tmp_path, monkeypatch):
    """A staged target cannot author a command for the still-serving daemon."""
    _data_plane(monkeypatch, tmp_path)
    archive = _archive(tmp_path / "runtime.tar.gz")
    pin = _pin(archive, version="4.0.0")
    manager = runtime.ClaudexorRuntimeManager(pin)

    serving_root = runtime.managed_runtime_root() / f"3.7.0-{OLD_BUILD_SHA[:12]}"
    _metadata(serving_root, version="3.7.0", build_sha=OLD_BUILD_SHA)
    serving_entry = (serving_root / "dist" / "claudexord.js").resolve()
    staged_entry = runtime.managed_runtime_dir(pin) / "dist" / "claudexord.js"
    _metadata(runtime.managed_runtime_dir(pin), version=pin.version, build_sha=pin.build_sha)

    monkeypatch.setattr(manager, "_resolve_preserved_node", lambda _version: "/exact/node")
    seen = {}

    def probe(command, *, expected_node_version):
        seen["command"] = command
        seen["node_version"] = expected_node_version
        return ({
            "version": "3.7.0",
            "buildSha": OLD_BUILD_SHA,
            "roles": ["future_role", "setup_attach"],
        }, NODE_VERSION)

    monkeypatch.setattr(manager, "_probe_payload", probe)
    command = manager.resolve_serving_role_command(
        engine_version="3.7.0",
        engine_build_sha=OLD_BUILD_SHA,
        engine_entry=str(serving_entry),
        role="setup_attach",
    )
    assert command == ["/exact/node", str(serving_entry)]
    assert seen == {"command": command, "node_version": NODE_VERSION}
    assert str(staged_entry) not in command


def test_old_serving_probe_without_role_is_unavailable_and_metadata_stays_bytes(
    tmp_path, monkeypatch
):
    """Schema-v1 metadata needs no repair; the live probe owns role truth."""
    _data_plane(monkeypatch, tmp_path)
    archive = _archive(tmp_path / "runtime.tar.gz")
    manager = runtime.ClaudexorRuntimeManager(_pin(archive, version="4.0.0"))
    serving_root = runtime.managed_runtime_root() / f"3.6.0-{OLD_BUILD_SHA[:12]}"
    _metadata(serving_root, version="3.6.0", build_sha=OLD_BUILD_SHA)
    metadata_path = serving_root / "managed-runtime.json"
    before = metadata_path.read_bytes()

    monkeypatch.setattr(manager, "_resolve_preserved_node", lambda _version: "/exact/node")
    monkeypatch.setattr(
        manager,
        "_probe_payload",
        lambda _command, *, expected_node_version: (
            {"version": "3.6.0", "buildSha": OLD_BUILD_SHA},
            expected_node_version,
        ),
    )
    with pytest.raises(runtime.ClaudexorRuntimeError) as excinfo:
        manager.resolve_serving_role_command(
            engine_version="3.6.0",
            engine_build_sha=OLD_BUILD_SHA,
            engine_entry=str(serving_root / "dist" / "claudexord.js"),
            role="setup_attach",
        )
    assert excinfo.value.code == "runtime_role_unavailable"
    assert metadata_path.read_bytes() == before


def test_serving_role_refuses_same_identity_from_a_different_entry(tmp_path, monkeypatch):
    _data_plane(monkeypatch, tmp_path)
    archive = _archive(tmp_path / "runtime.tar.gz")
    manager = runtime.ClaudexorRuntimeManager(_pin(archive))
    serving_root = runtime.managed_runtime_root() / f"3.6.0-{OLD_BUILD_SHA[:12]}"
    _metadata(serving_root, version="3.6.0", build_sha=OLD_BUILD_SHA)
    foreign_entry = tmp_path / "foreign" / "claudexord.js"
    foreign_entry.parent.mkdir(parents=True)
    foreign_entry.write_text("fixture\n", encoding="utf-8")
    monkeypatch.setattr(
        manager,
        "_probe_payload",
        lambda *_args, **_kwargs: pytest.fail("an unbound entry must not be probed"),
    )

    with pytest.raises(runtime.ClaudexorRuntimeError) as excinfo:
        manager.resolve_serving_role_command(
            engine_version="3.6.0",
            engine_build_sha=OLD_BUILD_SHA,
            engine_entry=str(foreign_entry),
            role="setup_attach",
        )
    assert excinfo.value.code == "runtime_serving_tree_unavailable"


def test_failed_candidate_probe_preserves_existing_target(tmp_path, monkeypatch):
    _data_plane(monkeypatch, tmp_path)
    archive = _archive(tmp_path / "runtime.tar.gz")
    pin = _pin(archive)
    manager = runtime.ClaudexorRuntimeManager(pin)
    target = runtime.managed_runtime_dir(pin)
    target.mkdir(parents=True)
    sentinel = target / "old-tree"
    sentinel.write_text("keep", encoding="utf-8")

    import ouroboros.platform_layer as platform

    monkeypatch.setattr(platform, "bundled_resource_bases", lambda: [tmp_path / "bundle"])
    monkeypatch.setattr(
        platform,
        "embedded_node_candidates",
        lambda base: [pathlib.Path(base) / "node-standalone" / "bin" / "node"],
    )
    node = tmp_path / "bundle" / "node-standalone" / "bin" / "node"
    node.parent.mkdir(parents=True)
    node.write_text("fixture\n", encoding="utf-8")
    monkeypatch.setattr(platform, "probe_node_version", lambda _candidate: NODE_VERSION)

    def fail_probe(*_args, **_kwargs):
        raise runtime.ClaudexorRuntimeError("runtime_probe_failed", "candidate is bad")

    monkeypatch.setattr(manager, "_probe", fail_probe)
    with pytest.raises(runtime.ClaudexorRuntimeError):
        manager._promote_archive(pin, archive, "cache")
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_atomic_promote_mid_failure_restores_the_displaced_target(tmp_path, monkeypatch):
    """The claimed atomic promote, at its hardest point: the old target has
    ALREADY been displaced to ``.old-<nonce>`` when ``os.replace(staging, root)``
    fails.  The transaction must put the old tree back and raise typed."""
    _data_plane(monkeypatch, tmp_path)
    archive = _archive(tmp_path / "runtime.tar.gz")
    pin = _pin(archive)
    manager = runtime.ClaudexorRuntimeManager(pin)
    target = runtime.managed_runtime_dir(pin)
    target.mkdir(parents=True)
    sentinel = target / "old-tree"
    sentinel.write_text("keep", encoding="utf-8")

    import ouroboros.platform_layer as platform

    monkeypatch.setattr(platform, "bundled_resource_bases", lambda: [tmp_path / "bundle"])
    monkeypatch.setattr(
        platform,
        "embedded_node_candidates",
        lambda base: [pathlib.Path(base) / "node-standalone" / "bin" / "node"],
    )
    node = tmp_path / "bundle" / "node-standalone" / "bin" / "node"
    node.parent.mkdir(parents=True)
    node.write_text("fixture\n", encoding="utf-8")
    monkeypatch.setattr(platform, "probe_node_version", lambda _candidate: NODE_VERSION)
    monkeypatch.setattr(manager, "_probe", lambda _command, _pin: NODE_VERSION)

    real_replace = os.replace

    def failing_promote_replace(src, dst):
        # Only the staging -> root promote fails; the preceding displacement
        # (root -> .old-<nonce>) and the recovery (.old-<nonce> -> root) work.
        if pathlib.Path(src).name.startswith(".tmp-") and pathlib.Path(dst) == target:
            raise OSError("simulated mid-promote failure")
        return real_replace(src, dst)

    monkeypatch.setattr(runtime.os, "replace", failing_promote_replace)
    with pytest.raises(runtime.ClaudexorRuntimeError) as excinfo:
        manager._promote_archive(pin, archive, "cache")
    assert excinfo.value.code == "runtime_install_failed"
    # The old target is back in place, byte-for-byte where it was.
    assert sentinel.read_text(encoding="utf-8") == "keep"
    # No transaction debris: neither staging nor a displaced orphan remains.
    leftovers = [p.name for p in target.parent.iterdir() if p.name != pin.install_name]
    assert leftovers == []


def test_old_launcher_interpreter_path_recovers_bundle_resources(tmp_path):
    from ouroboros.platform_layer import bundled_resource_ancestor_bases

    resources = tmp_path / "Ouroboros.app" / "Contents" / "Resources"
    interpreter = resources / "python-standalone" / "bin" / "python3"
    interpreter.parent.mkdir(parents=True)
    interpreter.write_text("python fixture\n", encoding="utf-8")
    assert resources in bundled_resource_ancestor_bases(interpreter)


def test_a_node_only_pin_keeps_the_installed_engine_tree_and_its_next_spawn_runs_the_new_node(tmp_path, monkeypatch):
    """R2 (Opus, Fable, Astra-reproduced): the 24.22.3 pin keeps engine 6.0.0, so the tree every installation already
    holds stays its target, stamped with the Node it was admitted with. Its metadata equality on ``node_version`` made
    a healthy serving engine read 'error' ("Fix & connect"), emptied the CLI command and made the next ensure extract
    the engine again. Node is no part of the engine's identity: status reads ready and says which Node the tree was
    admitted with, the daemon of the same engine is kept, the next spawn and a new attach role run the pin's Node, and
    nothing is extracted or rewritten."""
    import dataclasses

    import ouroboros.platform_layer as platform
    from ouroboros.engine_pin_policy import engine_pin_transition

    _data_plane(monkeypatch, tmp_path)
    archive = _archive(tmp_path / "runtime.tar.gz", cli_entrypoint="dist/claudexor.js")
    pin = dataclasses.replace(_pin(archive, cli_entrypoint="dist/claudexor.js"), node_version="24.22.3")
    target = runtime.managed_runtime_dir(pin)
    _metadata(target, version=pin.version, build_sha=pin.build_sha, source="download")  # stamped NODE_VERSION 24.16.0
    (target / "dist" / "claudexor.js").write_text("fixture\n", encoding="utf-8")
    stamp = json.loads((target / "managed-runtime.json").read_text(encoding="utf-8"))
    stamp.update(archive_sha256=pin.sha256, archive_size=pin.size_bytes, cli_entrypoint="dist/claudexor.js")
    (target / "managed-runtime.json").write_text(json.dumps(stamp), encoding="utf-8")
    stamped = (target / "managed-runtime.json").read_bytes()
    artifact = pin.node_artifacts["linux-x64"]
    generation = runtime.node_generation_root(pin, "linux-x64", artifact.sha256)
    node = generation / "node-standalone" / "bin" / "node"
    npm = runtime.ClaudexorRuntimeManager._managed_npm_cli(node)
    npm.parent.mkdir(parents=True)
    npm.write_bytes(b"npm")
    node.parent.mkdir(parents=True, exist_ok=True)
    node.write_bytes(b"node 24.22.3")
    (generation / "managed-node.json").write_text(json.dumps({
        "schema_version": 2, "version": "24.22.3", "platform": "linux-x64", "archive_url": artifact.archive_url,
        "archive_sha256": artifact.sha256, "archive_size": artifact.size_bytes,
        "archive_executable": artifact.executable,
        "archive_npm_cli": runtime.ClaudexorRuntimeManager._archive_npm_cli(artifact, "linux-x64")}), encoding="utf-8")
    monkeypatch.setattr(platform, "bundled_resource_bases", lambda: [])
    monkeypatch.setattr(platform, "node_distribution_platform", lambda: "linux-x64")
    monkeypatch.setattr(platform, "embedded_node_candidates", lambda base: [pathlib.Path(base) / "node-standalone/bin/node"])
    monkeypatch.setattr(platform, "probe_node_version", lambda path: "24.22.3" if pathlib.Path(path) == node else "")
    manager = runtime.ClaudexorRuntimeManager(pin)

    serving = manager.status(running=True, engine_version=pin.version, engine_build_sha=pin.build_sha)
    assert serving["state"] == "ready" and serving["last_error"] is None  # never "needs repair" for a healthy engine
    assert serving["node_version"] == NODE_VERSION  # the Node the tree was admitted with: no claimed switch
    assert engine_pin_transition(pin, (pin.version, pin.build_sha))["action"] == "keep"  # same engine: never stopped
    entry = str(target / "dist" / "claudexord.js")
    assert manager.resolve_command() == [str(node), entry]
    assert manager.resolve_cli_command() == [str(node), str(target / "dist" / "claudexor.js")]

    monkeypatch.setattr(manager, "_obtain_archive", lambda *_a: pytest.fail("the engine is never fetched again"))
    monkeypatch.setattr(manager, "_promote_archive", lambda *_a: pytest.fail("the engine is never extracted again"))
    probed = []
    monkeypatch.setattr(manager, "_probe", lambda command, checked: probed.append((command, checked.node_version)))
    assert manager.ensure() == [str(node), entry]  # the next spawn of this engine runs the pin's Node
    assert probed == [([str(node), entry], "24.22.3")]

    seen = {}

    def role_probe(command, *, expected_node_version):
        seen.update(command=command, node=expected_node_version)
        return {"version": pin.version, "buildSha": pin.build_sha, "roles": ["setup_attach"]}, expected_node_version

    monkeypatch.setattr(manager, "_probe_payload", role_probe)
    role = manager.resolve_serving_role_command(engine_version=pin.version, engine_build_sha=pin.build_sha,
                                                engine_entry=entry, role="setup_attach")
    assert role == [str(node), str(pathlib.Path(entry).resolve())] and seen["node"] == "24.22.3"
    assert (target / "managed-runtime.json").read_bytes() == stamped  # never rewritten under a live daemon

    # The pin's Node not yet prepared: the pin's tree waits for it (typed, retryable), never the older Node its stamp
    # or the serving daemon names. Another serving engine keeps its preserved Node, as before.
    monkeypatch.setattr(manager, "_resolve_node", lambda *_a, **_kw: "")
    monkeypatch.setattr(manager, "_resolve_preserved_node", lambda version: f"/preserved/{version}")
    with pytest.raises(runtime.ClaudexorRuntimeError) as unprepared:
        manager.resolve_serving_role_command(engine_version=pin.version, engine_build_sha=pin.build_sha,
                                             engine_entry=entry, role="setup_attach")
    assert unprepared.value.code == "runtime_node_unavailable"
    assert unprepared.value.planned_node == manager.planned_node(pin) != ""  # the generation its preparation publishes
    from ouroboros.claudexor_daemon import resolve_attach_login_argv
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    monkeypatch.setattr(runtime, "get_runtime_manager", lambda: manager)
    with pytest.raises(ClaudexorUnavailable) as surfaced:
        resolve_attach_login_argv({"version": pin.version, "sha": pin.build_sha, "entry": entry})
    assert surfaced.value.required_actions == ("retry_setup_login",)
    older = target.with_name("older-engine")
    _metadata(older, version="5.9.0", build_sha="c" * 40, source="download")
    monkeypatch.setattr(manager, "_probe_payload", lambda command, *, expected_node_version: (seen.update(
        node=expected_node_version) or {"version": "5.9.0", "buildSha": "c" * 40, "roles": ["setup_attach"]}, ""))
    assert manager.resolve_serving_role_command(
        engine_version="5.9.0", engine_build_sha="c" * 40, engine_entry=str(older / "dist" / "claudexord.js"),
        role="setup_attach") == [f"/preserved/{NODE_VERSION}", str((older / "dist" / "claudexord.js").resolve())]
    assert seen["node"] == NODE_VERSION
    # An engine archive identity that differs still fails the tree's identity, as before.
    stamp["archive_sha256"] = "b" * 64
    (target / "managed-runtime.json").write_text(json.dumps(stamp), encoding="utf-8")
    assert runtime.ClaudexorRuntimeManager(pin).status()["state"] == "error"
