"""A work that saves the very patch or ZIP of an earlier work of its Project shares the disk with it
(``artifact_storage.share_identical``), and every result stays whole and its own.

Real clones where this disk makes them (macOS); elsewhere a stand-in that copies, so that the choice of the file, the
check of its bytes and the exchange run on every system.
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

PICTURE = b"".join(sha256(bytes([number % 256, number // 256])).digest() for number in range(4096))  # no ZIP makes it small
TEXT = "".join(f"line {number}\n" for number in range(20_000)).encode()


@pytest.fixture
def room(tmp_path, monkeypatch):
    """A Project's folder with a new text and a new picture; ``cloned`` holds every pair a clone was made of."""
    class Room:
        root, repo, cloned = tmp_path / "data", git_repository(tmp_path / "repo"), []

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

    held = Room()
    held.files = {}
    held.root.mkdir()
    (held.repo / "shot.png").write_bytes(PICTURE)
    (held.repo / "note.txt").write_bytes(TEXT)
    real = artifact_storage.clone_file if sys.platform == "darwin" else lambda source, to: bool(shutil.copyfile(source, to))

    def clone(source, destination):
        done = real(source, destination)
        held.cloned.append((source.parent.name, source.name)) if done else None
        return done

    monkeypatch.setattr(artifact_storage, "clone_file", clone)
    return held


def test_a_repeated_save_takes_the_disk_once_and_each_result_stays_whole(room):
    first = room.work("first")
    assert room.cloned == []
    second = room.work("second")
    helper = room.work("helper", parent_task_id="second", root_task_id="second", delegation_role="subagent")
    assert {name for name, _file in room.cloned} == {"first", "second"} and len(room.cloned) == 4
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
    assert list(task_artifacts_dir(room.root, "third").glob(".*.tmp.*")) == []


def test_only_equal_bytes_of_the_same_project_are_shared(room):
    for path in room.work("first").values():  # the same names and sizes, other bytes
        path.write_bytes(path.read_bytes()[:-1] + b"?")
    room.work("elsewhere", project_id="other")
    second = room.work("second")
    assert {name for name, _file in room.cloned} == {"first"}  # tried by size, refused by its bytes
    assert second["workspace_patch"].read_bytes() != room.files["first"]["workspace_patch"].read_bytes()
    with zipfile.ZipFile(second["workspace_file_outputs"]) as archive:
        assert archive.read("shot.png") == PICTURE


def test_a_saving_that_cannot_be_made_leaves_the_save_alone(room, monkeypatch):
    room.work("first")
    monkeypatch.setattr(artifact_storage, "clone_file", lambda *_: False)  # a disk without clones
    room.work("second")

    def broken(source, destination):
        Path(destination).write_bytes(b"half")
        raise OSError("disk")

    monkeypatch.setattr(artifact_storage, "clone_file", broken)
    room.work("third")
    monkeypatch.setattr("ouroboros.task_store.newest_ids", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("busy")))
    room.work("fourth")
