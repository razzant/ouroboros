"""A work that saves the very patch or ZIP of an earlier work of its Project shares the disk with it
(``artifact_storage.share_identical``), and every result stays whole and its own.

Real clones where this disk makes them (macOS); on Linux a stand-in that copies, so that the choice of the file, the check
of its bytes and the exchange run there too. Windows makes none and is not asked.
"""
from __future__ import annotations

import shutil
import sys
import zipfile
from hashlib import sha256
from pathlib import Path

import pytest

from ouroboros import artifact_storage
from ouroboros.headless import finalize_task_artifacts, task_artifacts_dir
from ouroboros.task_results import load_task_result, write_task_result
from tests._workspace_git import git_repository

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="NTFS makes no clones")

PICTURE = b"".join(sha256(bytes([number % 256, number // 256])).digest() for number in range(4096))  # no ZIP makes it small
TEXT = "".join(f"line {number}\n" for number in range(20_000)).encode()


@pytest.fixture
def room(tmp_path, monkeypatch):
    """A Project's folder with a new text and a new picture; ``cloned`` holds every pair a clone was made of."""
    class Room:
        root, repo, cloned, inodes = tmp_path / "data", git_repository(tmp_path / "repo"), [], set()

        def work(self, name: str, **fields) -> dict:
            fields = {"project_id": "room", "workspace_root": str(self.repo), "workspace_mode": "external", **fields}
            write_task_result(self.root, name, "completed", ts=f"2026-12-29T00:00:{len(self.files):02d}+00:00",
                              artifact_status="finalizing", **fields)
            finalize_task_artifacts(self.root, {"id": name, **fields})
            result = load_task_result(self.root, name)
            assert result["artifact_status"] == "ready_with_changes"
            self.files[name] = {row["kind"]: Path(row["path"]) for row in result["artifacts"]
                                if row["kind"] in {"workspace_patch", "workspace_file_outputs"}}
            for row in result["artifacts"]:  # what the record says is what the file holds
                assert artifact_storage.stream_artifact_file(Path(row["path"])) == {key: row[key] for key in ("size", "sha256")}
            return self.files[name]

        def leftovers(self) -> list:
            return list((self.root / "task_results" / "artifacts").rglob(".*.tmp.*"))

    held = Room()
    held.files = {}
    held.root.mkdir()
    (held.repo / "shot.png").write_bytes(PICTURE)
    (held.repo / "note.txt").write_bytes(TEXT)
    real = artifact_storage.clone_file if sys.platform == "darwin" else lambda source, to: bool(shutil.copyfile(source, to))

    def clone(source, destination):
        assert destination.parent == held.root / "task_results" / "artifacts"  # unread yet: outside every result
        assert real(source, destination)
        held.cloned.append((source.parent.name, source.name))
        held.inodes.add(destination.lstat().st_ino)
        return True

    monkeypatch.setattr(artifact_storage, "clone_file", clone)
    return held


def test_a_repeated_save_takes_the_disk_once_and_each_result_stays_whole(room):
    first = room.work("first")
    assert room.cloned == []
    for path in first.values():
        path.chmod(0o600)
    second = room.work("second")
    helper = room.work("helper", parent_task_id="second", root_task_id="second", delegation_role="subagent")
    assert {name for name, _file in room.cloned} == {"first", "second"} and len(room.cloned) == 4
    assert room.inodes == {path.lstat().st_ino for files in (second, helper) for path in files.values()}  # each took its place
    assert {path.stat().st_mode & 0o777 for path in second.values()} == {(room.repo / "note.txt").stat().st_mode & 0o777}
    for kind in ("workspace_patch", "workspace_file_outputs"):
        assert len({files[kind].read_bytes() for files in (first, second, helper)}) == 1
        if sys.platform == "darwin":
            assert all(artifact_storage._clone_lives(files[kind]) for files in (first, second, helper))

    (room.repo / "note.txt").write_bytes(TEXT + b"one more\n")  # the text moved on, the picture did not
    room.cloned.clear()
    third = room.work("third")
    assert [file for _name, file in room.cloned] == [third["workspace_file_outputs"].name]

    shutil.rmtree(task_artifacts_dir(room.root, "first"))  # an earlier work goes, or its file is changed
    second["workspace_file_outputs"].write_bytes(b"spoiled")
    with zipfile.ZipFile(third["workspace_file_outputs"]) as archive:
        assert archive.read("shot.png") == PICTURE
    assert room.leftovers() == []


@pytest.mark.skipif(sys.platform != "darwin", reason="only macOS both compresses and clones")
def test_a_patch_that_is_not_compressed_yet_never_replaces_a_compressed_one(room):
    first = room.work("first")["workspace_patch"]
    first.write_bytes(first.read_bytes())  # as another work's patch lies between its writing and its compression
    second = room.work("second")["workspace_patch"]
    assert artifact_storage.is_compressed(second.lstat()) and not artifact_storage.is_compressed(first.lstat())
    assert room.work("third")["workspace_patch"].lstat().st_ino in room.inodes  # of the compressed one, past the other


def test_a_small_patch_is_not_worth_a_copy(room):
    (room.repo / "note.txt").write_bytes(b"short\n")
    (room.repo / "shot.png").unlink()
    room.work("first")
    room.work("second")
    assert room.cloned == []


def test_only_equal_bytes_of_the_same_project_are_shared(room):
    for path in room.work("first").values():  # the same names and sizes, other bytes
        path.write_bytes(path.read_bytes()[:-1] + b"?")
        artifact_storage.compress_in_place(path)  # a patch stands compressed there, where the system can
    room.work("elsewhere", project_id="other")
    second = room.work("second")
    assert {name for name, _file in room.cloned} == {"first"} and len(room.cloned) == 2  # tried by size, refused by its bytes
    assert not room.inodes & {path.lstat().st_ino for path in second.values()} and room.leftovers() == []
    assert second["workspace_patch"].read_bytes() != room.files["first"]["workspace_patch"].read_bytes()
    with zipfile.ZipFile(second["workspace_file_outputs"]) as archive:
        assert archive.read("shot.png") == PICTURE


def test_one_file_of_the_same_size_is_read_and_no_more(room):
    room.work("first")
    (room.repo / "note.txt").write_bytes(TEXT.replace(b"line", b"LINE"))
    room.work("second")
    room.cloned.clear()
    (room.repo / "note.txt").write_bytes(TEXT)
    room.work("third")  # the first has these bytes too, behind the second: a large folder is not read work by work
    assert [name for name, file in room.cloned if file == "workspace.patch"] == ["second"]


def test_a_saving_that_cannot_be_made_leaves_the_save_alone(room, monkeypatch):
    first = room.work("first")
    read = artifact_storage.stream_artifact_file

    def broken(source, *args, **kwargs):
        if ".tmp." in Path(source).name and Path(source).parent.name == "artifacts":
            raise OSError("disk")
        return read(source, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(artifact_storage, "stream_artifact_file", broken)  # the clone cannot be read
        second = room.work("second")
    assert len(room.cloned) == 2 and room.leftovers() == []
    with monkeypatch.context() as patch:
        patch.setattr(artifact_storage, "clone_file", lambda *_: False)  # a disk without clones
        third = room.work("third")
    with monkeypatch.context() as patch:
        patch.setattr("ouroboros.task_store.newest_ids", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("busy")))
        fourth = room.work("fourth")
    assert len(room.cloned) == 2
    assert len({files["workspace_patch"].read_bytes() for files in (first, second, third, fourth)}) == 1
