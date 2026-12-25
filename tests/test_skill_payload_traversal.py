"""Excluded dependency trees must not enlarge review-payload discovery."""

import errno
import hashlib
import os
from pathlib import Path

import pytest

from ouroboros.delegate_capture_attempt import failure_retry
from ouroboros.skill_loader import (
    _SKILL_DIR_CACHE_NAMES,
    SkillPayloadUnreadable,
    _iter_payload_files,
    compute_content_hash,
)
from tests._cases import case_folders


def _write_files(root, files):
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def _expected_hash(files):
    from ouroboros.skill_identity import release_digest_from_file_digests

    return release_digest_from_file_digests((name, hashlib.sha256(content).digest()) for name, content in files.items())


def test_cache_directories_are_not_visited_but_declared_entries_are_hashed(subtests, tmp_path, monkeypatch):
    case_paths = case_folders(tmp_path)
    for cache_name in sorted(_SKILL_DIR_CACHE_NAMES):
        tmp_path = next(case_paths)
        with subtests.test(cache_name=cache_name), monkeypatch.context() as monkeypatch:
            root = tmp_path / ".hidden-parent" / "skill"
            payload = {
                "SKILL.md": b"# Test payload\n",
                "plugin.py": b"def register(api): pass\n",
                ".helpers/ordinary.py": b"VALUE = 1\n",
                ".env.example": b"EXAMPLE = 'placeholder'\n",
            }
            declared = {
                f"{cache_name}/entry.py": b"def register(api): pass\n",
                f"nested/{cache_name}/run.py": b"print('declared')\n",
            }
            _write_files(root, {**payload, **declared, f"{cache_name}/package/deep/ignored.py": b"ignored"})
            _write_files(root, {"metadata/.DS_Store": b"metadata"})
            visited = []
            real_scandir = os.scandir

            def checked_scandir(path):
                relative = Path(path).relative_to(root)
                assert not any(part in _SKILL_DIR_CACHE_NAMES for part in relative.parts)
                visited.append(relative.as_posix())
                return real_scandir(path)

            with monkeypatch.context() as patch:
                patch.setattr(os, "scandir", checked_scandir)
                # Python 3.10/3.11 pathlib caches scandir in its accessor.
                if accessor := getattr(root, "_accessor", None):
                    patch.setattr(accessor, "scandir", checked_scandir)
                assert compute_content_hash(root) == _expected_hash(payload)
                visits = list(visited)
                visited.clear()
                arguments = {
                    "manifest_entry": f"{cache_name}/entry.py",
                    "manifest_scripts": [{"name": f"nested/{cache_name}/run.py"}],
                }
                assert compute_content_hash(root, **arguments) == _expected_hash({**payload, **declared})
                assert sorted(visited) == sorted(visits)
                assert [p.relative_to(root).as_posix() for p in _iter_payload_files(root, **arguments)] == sorted({**payload, **declared}, key=Path)
                (root / f"{cache_name}/entry.py").write_bytes(b"changed declared entry")
                assert compute_content_hash(root, **arguments) != _expected_hash({**payload, **declared})
                assert compute_content_hash(root) == _expected_hash(payload)


def test_payload_walk_preserves_file_symlinks_without_following_directory_symlinks(tmp_path):
    root = tmp_path / "skill"
    payload = {"SKILL.md": b"# Skill\n", "nested/helper.py": b"VALUE = 1\n"}
    _write_files(root, payload)
    outside = tmp_path / "outside.py"
    outside.write_bytes(b"outside")
    try:
        (root / "alias.py").symlink_to(root / "nested/helper.py")
        (root / "directory-alias").symlink_to(root / "nested", target_is_directory=True)
        (root / "escape.py").symlink_to(outside)
        root_alias = tmp_path / "root-alias"
        root_alias.symlink_to(root, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")
    expected = _expected_hash({**payload, "alias.py": payload["nested/helper.py"]})
    assert compute_content_hash(root) == expected
    assert compute_content_hash(root_alias) == expected


def test_a_folder_nobody_could_list_makes_the_release_unreadable_and_a_vanished_one_does_not(subtests, tmp_path,
                                                                                              monkeypatch):
    """A folder that could not be listed is no empty folder: the digest, and a review's pass with it, would cover only
    what was seen. One that went away since its parent was listed has nothing to cover."""
    case_paths = case_folders(tmp_path)
    for name in ("EIO", "EMFILE", "EACCES", "ESTALE", "ENOENT", "ENOTDIR"):
        if not hasattr(errno, name):
            continue
        root = next(case_paths) / "skill"
        with subtests.test(error=name), monkeypatch.context() as patch:
            payload = {"SKILL.md": b"# Skill\n", "included/helper.py": b"VALUE = 1\n"}
            _write_files(root, payload)
            assert compute_content_hash(root) == _expected_hash(payload)
            real_scandir, number = os.scandir, getattr(errno, name)

            def failing_scandir(path):
                if Path(path) == root.resolve() / "included":
                    raise OSError(number, os.strerror(number), str(path))
                return real_scandir(path)

            patch.setattr(os, "scandir", failing_scandir)
            if name in ("ENOENT", "ENOTDIR"):
                assert [path.name for path in _iter_payload_files(root)] == ["SKILL.md"]
            else:
                for read in (_iter_payload_files, compute_content_hash):
                    with pytest.raises(SkillPayloadUnreadable) as refused:
                        read(root)
                    assert refused.value.relpath == "included" and refused.value.err.errno == number
                    assert failure_retry(refused.value) == ("changed_input" if name == "EACCES" else "transient")
        assert compute_content_hash(root) == _expected_hash(payload)


def test_a_declared_entry_nobody_can_reach_breaks_its_own_skill_and_hides_no_other(tmp_path):
    from ouroboros.skill_loader import discover_skills

    drive_root = tmp_path / "drive"
    for name in ("looped", "whole"):
        folder = drive_root / "skills" / "external" / name
        _write_files(folder, {"SKILL.md": f"---\nname: {name}\ndescription: Checks.\nversion: 0.1.0\ntype: script\n"
                              "runtime: python3\nscripts:\n  - name: run.py\n    description: Runs.\n---\n".encode()})
    _write_files(drive_root / "skills" / "external" / "whole", {"scripts/run.py": b"print(1)\n"})
    loop = drive_root / "skills" / "external" / "looped" / "run.py"
    try:
        loop.symlink_to(loop)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")
    found = {skill.name: skill for skill in discover_skills(drive_root, repo_path="")}
    assert set(found) == {"looped", "whole"}
    assert found["whole"].content_hash and not found["whole"].load_error
    assert found["looped"].content_hash == "" and "payload unreadable" in found["looped"].load_error
