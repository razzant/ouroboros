"""Focused immutable-byte tests for the skill publish snapshot."""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import os
import pathlib
import zipfile

import pytest

from ouroboros.skill_loader import (
    SkillReviewState,
    compute_content_hash,
    load_skill,
    reduce_skill_content_hash,
)
from ouroboros.skill_publish_snapshot import (
    MAX_PUBLIC_PAYLOAD_BYTES,
    SkillPublishSnapshotError,
    capture_skill_publish_candidate,
    capture_skill_publish_snapshot,
)


class _ObservedBinaryReader:
    def __init__(self, stream, record):
        self._stream = stream
        self._record = record

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return self._stream.__exit__(exc_type, exc_value, traceback)

    def read(self, size=-1):
        data = self._stream.read(size)
        self._record(size, len(data))
        return data


def _write_skill(root: pathlib.Path, *, manifest: str | None = None) -> pathlib.Path:
    root.mkdir(parents=True)
    (root / "SKILL.md").write_text(
        manifest
        or (
            "---\n"
            "name: demo\n"
            "description: Snapshot fixture.\n"
            "version: 1.2.3\n"
            "type: instruction\n"
            "when_to_use: Use for snapshot tests.\n"
            "install_specs:\n"
            "  - kind: pip\n"
            "    package: example-package\n"
            "---\n"
            "# Demo\n"
        ),
        encoding="utf-8",
    )
    return root


def _reviewed_skill(skill_dir: pathlib.Path, drive_root: pathlib.Path):
    loaded = load_skill(skill_dir, drive_root)
    assert loaded is not None and not loaded.load_error
    loaded.source = "external"
    loaded.review = SkillReviewState(
        status="clean",
        content_hash=loaded.content_hash,
    )
    return loaded


def test_snapshot_identity_is_the_release_digest_of_the_canonical_inventory(tmp_path):
    from ouroboros.skill_identity import release_declaration, release_digest_from_file_digests

    skill_dir = _write_skill(tmp_path / "skills" / "demo")
    (skill_dir / "payload.bin").write_bytes(b"payload")
    manual = []
    for path in sorted(skill_dir.rglob("*")):
        if path.is_file():
            rel = path.relative_to(skill_dir).as_posix()
            manual.append((rel, hashlib.sha256(path.read_bytes()).digest()))

    # The loader's content hash is the release digest: these files plus the manifest's declaration.
    declaration = release_declaration(skill_dir)
    assert declaration == [{"kind": "pip", "package": "example-package"}]
    assert release_digest_from_file_digests(manual, declaration) == compute_content_hash(skill_dir)
    # The version-1 reducer survives only to recognize records made before the release digest.
    historical = hashlib.sha256()
    for rel, file_digest in manual:
        historical.update(rel.encode("utf-8"))
        historical.update(b"\0")
        historical.update(file_digest)
    assert reduce_skill_content_hash(manual) == historical.hexdigest() != compute_content_hash(skill_dir)
    loaded = load_skill(skill_dir, tmp_path)
    assert capture_skill_publish_candidate(loaded).content_hash == compute_content_hash(skill_dir)


def test_snapshot_hash_parity_and_full_public_control_views(tmp_path):
    drive_root = tmp_path / "drive"
    skill_dir = _write_skill(drive_root / "skills" / "external" / "demo")
    (skill_dir / "payload.txt").write_bytes(b"public payload\n")
    (skill_dir / ".gitleaksignore").write_bytes(b"public scanner input\n")
    (skill_dir / ".ouroboroshub.json").write_bytes(b'{"slug":"origin"}\n')
    (skill_dir / ".pytest_cache" / "v" / "cache").mkdir(parents=True)
    (skill_dir / ".pytest_cache" / "v" / "cache" / "nodeids").write_bytes(b"cache churn")
    loaded = _reviewed_skill(skill_dir, drive_root)

    snapshot = capture_skill_publish_snapshot(loaded)

    assert snapshot.content_hash == compute_content_hash(
        skill_dir,
        manifest_entry=loaded.manifest.entry,
        manifest_scripts=loaded.manifest.scripts,
    )
    assert {item.path for item in snapshot.full_files} == {
        ".gitleaksignore",
        ".ouroboroshub.json",
        "SKILL.md",
        "payload.txt",
    }
    assert {item.path for item in snapshot.public_files} == {
        ".gitleaksignore",
        "SKILL.md",
        "payload.txt",
    }
    assert [item.path for item in snapshot.control_files] == [".ouroboroshub.json"]
    assert snapshot.manifest_file is snapshot.file("SKILL.md")
    assert snapshot.manifest_bytes == (skill_dir / "SKILL.md").read_bytes()
    assert snapshot.public_byte_count == sum(item.byte_count for item in snapshot.public_files)
    assert snapshot.manifest.install_specs() == [{"kind": "pip", "package": "example-package"}]
    with pytest.raises(dataclasses.FrozenInstanceError):
        snapshot.skill = "other"  # type: ignore[misc]


@pytest.mark.parametrize("name", [".env.example", "credentials.json", "id_rsa"])
def test_environment_file_roundtrips_import_list_review_and_publish(tmp_path, monkeypatch, name):
    from ouroboros.marketplace.fetcher import stage
    from ouroboros.skill_review_packs import frozen_payload_files, payload_pack
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.skill_exec import _handle_list_skills
    from ouroboros.tools.review_file_pack import build_touched_file_pack

    drive = tmp_path / "drive"
    payload = _write_skill(drive / "skills" / "external" / "demo")
    template = payload / name
    content = b"APP_NAME=example\nAPI_TOKEN=\n"
    template.write_bytes(content)
    loaded = _reviewed_skill(payload, drive)
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", "")
    ctx = ToolContext(repo_dir=tmp_path, drive_root=drive)
    assert [row["name"] for row in json.loads(_handle_list_skills(ctx))["skills"]] == ["demo"]
    row = json.loads(_handle_list_skills(ctx, name="demo"))["skills"][0]
    assert not row["load_error"] and row["content_hash"] == loaded.content_hash
    pack = payload_pack(frozen_payload_files(payload))
    assert f"### {name}\n" in pack
    assert content.decode() in pack
    if name == ".env.example":  # the generic commit-review file pack keeps its own policy
        touched, omitted = build_touched_file_pack(payload, [name])
        assert not omitted and "APP_NAME=example" in touched
    snapshot = capture_skill_publish_snapshot(loaded)
    assert snapshot.file(name).content == content
    assert name in {item.path for item in snapshot.public_files}
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as packed:
        for item in snapshot.public_files:
            packed.writestr(item.path, item.content)
    staged = stage(archive.getvalue(), slug="demo", version="1.2.3")
    try:
        assert (staged.staging_dir / name).read_bytes() == content
        assert compute_content_hash(staged.staging_dir) == snapshot.content_hash
    finally:
        staged.cleanup()
    template.write_bytes(content + b"APP_MODE=development\n")
    assert loaded.review.is_stale_for(compute_content_hash(payload))
    with pytest.raises(SkillPublishSnapshotError, match="snapshot_review_stale"):
        capture_skill_publish_snapshot(loaded)


def test_manifest_precedence_and_each_inventory_file_read_once(tmp_path, monkeypatch):
    drive_root = tmp_path / "drive"
    skill_dir = _write_skill(drive_root / "skills" / "external" / "demo")
    (skill_dir / "skill.json").write_text(
        '{"name":"wrong","version":"9.9.9","type":"instruction"}',
        encoding="utf-8",
    )
    (skill_dir / "payload.txt").write_bytes(b"once")
    loaded = _reviewed_skill(skill_dir, drive_root)
    loaded.manifest.version = "stale-loaded-projection"
    real_open = pathlib.Path.open
    opens: dict[pathlib.Path, int] = {}
    reads: dict[pathlib.Path, int] = {}

    def counted_open(path: pathlib.Path, *args, **kwargs):
        resolved = path.resolve()
        opens[resolved] = opens.get(resolved, 0) + 1

        def record(_requested: int, _returned: int) -> None:
            reads[resolved] = reads.get(resolved, 0) + 1

        return _ObservedBinaryReader(real_open(path, *args, **kwargs), record)

    monkeypatch.setattr(pathlib.Path, "open", counted_open)
    snapshot = capture_skill_publish_snapshot(loaded)

    assert snapshot.manifest.path == "SKILL.md"
    assert snapshot.manifest.version == "1.2.3"
    expected = {path.resolve() for path in skill_dir.iterdir() if path.is_file()}
    assert set(opens) == expected
    assert set(reads) == expected
    assert set(opens.values()) == {1}
    assert set(reads.values()) == {1}


def test_live_mutation_after_capture_cannot_change_snapshot(tmp_path):
    drive_root = tmp_path / "drive"
    skill_dir = _write_skill(drive_root / "skills" / "external" / "demo")
    payload = skill_dir / "payload.txt"
    payload.write_bytes(b"reviewed bytes")
    loaded = _reviewed_skill(skill_dir, drive_root)

    snapshot = capture_skill_publish_snapshot(loaded)
    captured_hash = snapshot.content_hash
    payload.write_bytes(b"later live edit")

    assert snapshot.file("payload.txt").content == b"reviewed bytes"
    assert snapshot.content_hash == captured_hash
    assert compute_content_hash(skill_dir) != captured_hash


def test_snapshot_rejects_review_mismatch_without_live_rehash(tmp_path):
    drive_root = tmp_path / "drive"
    skill_dir = _write_skill(drive_root / "skills" / "external" / "demo")
    loaded = _reviewed_skill(skill_dir, drive_root)
    loaded.review.content_hash = "0" * 64

    with pytest.raises(SkillPublishSnapshotError) as caught:
        capture_skill_publish_snapshot(loaded)
    assert caught.value.reason_code == "snapshot_review_stale"

    candidate = capture_skill_publish_candidate(loaded)
    assert candidate.content_hash == compute_content_hash(skill_dir)
    assert candidate.content_hash != loaded.review.content_hash


def test_snapshot_enforces_existing_public_limit_only(tmp_path, monkeypatch):
    assert MAX_PUBLIC_PAYLOAD_BYTES == 5 * 1024 * 1024
    drive_root = tmp_path / "drive"
    skill_dir = _write_skill(drive_root / "skills" / "external" / "demo")
    (skill_dir / ".ouroboroshub.json").write_bytes(b"x" * 512)
    (skill_dir / "payload.bin").write_bytes(b"y" * 64)
    loaded = _reviewed_skill(skill_dir, drive_root)
    exact_public_size = sum(path.stat().st_size for path in (skill_dir / "SKILL.md", skill_dir / "payload.bin"))
    monkeypatch.setattr(
        "ouroboros.skill_publish_snapshot.MAX_PUBLIC_PAYLOAD_BYTES",
        exact_public_size,
    )

    snapshot = capture_skill_publish_snapshot(loaded)
    assert snapshot.public_byte_count == exact_public_size
    assert snapshot.control_files[0].byte_count == 512

    monkeypatch.setattr(
        "ouroboros.skill_publish_snapshot.MAX_PUBLIC_PAYLOAD_BYTES",
        exact_public_size - 1,
    )

    with pytest.raises(SkillPublishSnapshotError) as caught:
        capture_skill_publish_snapshot(loaded)
    assert caught.value.reason_code == "snapshot_payload_too_large"


def test_snapshot_oversized_public_stream_reads_only_remaining_plus_one(tmp_path, monkeypatch):
    drive_root = tmp_path / "drive"
    skill_dir = _write_skill(drive_root / "skills" / "external" / "demo")
    payload = skill_dir / "payload.bin"
    payload_size = 1024 * 1024 + 1
    with payload.open("wb") as stream:
        stream.seek(payload_size - 1)
        stream.write(b"x")
    loaded = _reviewed_skill(skill_dir, drive_root)
    manifest_size = len((skill_dir / "SKILL.md").read_bytes())
    remaining = 8
    monkeypatch.setattr(
        "ouroboros.skill_publish_snapshot.MAX_PUBLIC_PAYLOAD_BYTES",
        manifest_size + remaining,
    )

    real_open = pathlib.Path.open
    opened = 0
    requested: list[int] = []
    returned: list[int] = []

    def tracked_open(path: pathlib.Path, *args, **kwargs):
        nonlocal opened
        stream = real_open(path, *args, **kwargs)
        if path.resolve() != payload.resolve():
            return stream
        opened += 1

        def record(read_size: int, byte_count: int) -> None:
            requested.append(read_size)
            returned.append(byte_count)

        return _ObservedBinaryReader(stream, record)

    monkeypatch.setattr(pathlib.Path, "open", tracked_open)
    with pytest.raises(SkillPublishSnapshotError) as caught:
        capture_skill_publish_snapshot(loaded)

    assert caught.value.reason_code == "snapshot_payload_too_large"
    assert opened == 1
    assert requested == [remaining + 1]
    assert returned == [remaining + 1]
    assert returned[0] < payload_size


def test_snapshot_captures_credential_like_names_and_fails_closed_on_unreadable_payload(tmp_path, monkeypatch):
    drive_root = tmp_path / "drive"
    named = _write_skill(drive_root / "skills" / "external" / "named")
    (named / ".env").write_bytes(b"fixture")
    loaded = _reviewed_skill(named, drive_root)
    assert not loaded.load_error
    snapshot = capture_skill_publish_snapshot(loaded)
    assert snapshot.file(".env").content == b"fixture"
    assert ".env" in {item.path for item in snapshot.public_files}

    unreadable = _write_skill(drive_root / "skills" / "external" / "unreadable")
    payload = unreadable / "payload.txt"
    payload.write_bytes(b"fixture")
    loaded = _reviewed_skill(unreadable, drive_root)
    real_open = pathlib.Path.open

    def fail_selected(path: pathlib.Path, *args, **kwargs):
        if path.resolve() == payload.resolve():
            raise OSError("fixture read failure")
        return real_open(path, *args, **kwargs)

    real_scandir = os.scandir

    def closed_folder(path):  # closed after the skill was loaded
        if pathlib.Path(path) == unreadable.resolve():
            raise PermissionError(13, "fixture folder refused")
        return real_scandir(path)

    for owner, name, fails in ((pathlib.Path, "open", fail_selected), (os, "scandir", closed_folder)):
        with monkeypatch.context() as patch:
            patch.setattr(owner, name, fails)
            with pytest.raises(SkillPublishSnapshotError) as caught:
                capture_skill_publish_snapshot(loaded)
        assert caught.value.reason_code == "snapshot_payload_unreadable"
        assert str(caught.value) == "snapshot_payload_unreadable"


@pytest.mark.skipif(os.name == "nt", reason="symlink creation is not portable on Windows")
@pytest.mark.parametrize("name", ["escape.txt", ".env.example"])
def test_snapshot_excludes_symlink_escape(tmp_path, name):
    drive_root = tmp_path / "drive"
    skill_dir = _write_skill(drive_root / "skills" / "external" / "demo")
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"outside")
    os.symlink(outside, skill_dir / name)
    loaded = _reviewed_skill(skill_dir, drive_root)

    snapshot = capture_skill_publish_snapshot(loaded)

    assert name not in {item.path for item in snapshot.full_files}
