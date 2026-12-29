"""Transparent patch storage keeps every existing reader and artifact identity."""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import pathlib
import stat
import subprocess
import sys
from types import SimpleNamespace

import pytest

from ouroboros import artifact_storage as storage, artifacts, workspace_patch_capture
from tests._workspace_git import git_repository


def _identity(raw):
    return {"size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def _macos_with(monkeypatch, write):
    """The macOS path on any platform, WRITE(path, temporary, before) in its writer's place; a private file shares no block."""
    monkeypatch.setattr(storage, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(storage, "_write_compressed", write)
    monkeypatch.setattr(storage, "_clone_lives", lambda path: False)


@pytest.mark.parametrize("failure", ["unavailable", "sha256"])
def test_failed_compression_preserves_original_and_removes_temporary(tmp_path, monkeypatch, failure):
    path = tmp_path / "workspace.patch"
    raw = b"diff --git a/result.txt b/result.txt\n" * 4096
    path.write_bytes(raw)
    before, calls = path.stat(), []

    def refused(source, temporary, _before):
        calls.append(temporary)
        assert source == path and temporary.parent == path.parent and temporary != path
        temporary.write_bytes(b"X" + raw[1:])
        if failure == "unavailable":
            raise OSError("compression unavailable")
        return _identity(raw)

    _macos_with(monkeypatch, refused)
    assert storage.compress_in_place(path) is False
    assert len(calls) == 1
    assert path.read_bytes() == raw and path.stat().st_ino == before.st_ino
    assert artifacts.stream_artifact_file(path, expected=_identity(raw)) == _identity(raw)
    assert list(tmp_path.iterdir()) == [path]
    _assert_swept_after_a_hard_kill(tmp_path, calls[0].name)


def _assert_swept_after_a_hard_kill(tmp_path, temporary_name):
    """A hard kill between the sibling's write and its replace leaves it in the artifact folder: the
    maintenance child's ``temp_sweep`` reaps that name (the atomic signature), and the artifact
    listing never offers it as a deliverable; the former ``.<hex>.tmp`` name met neither."""
    import os
    import time

    from ouroboros.temp_sweep import sweep_stale_temp_files

    root = tmp_path / "data"
    folder = root / "task_results" / "artifacts" / "task-1"
    folder.mkdir(parents=True)
    leftover, former = folder / temporary_name, folder / ".0123456789abcdef0123456789abcdef.tmp"
    for path in (leftover, former):
        path.write_bytes(b"half a patch")
        os.utime(path, (time.time() - 7200, time.time() - 7200))
    assert temporary_name.startswith(".") and ".tmp." in temporary_name
    assert sweep_stale_temp_files(root, scripts=False) == 1
    assert not leftover.exists() and former.exists()


@pytest.mark.parametrize("platform", ["linux", "freebsd", "unknown"])
def test_unsupported_platform_keeps_ordinary_bytes(tmp_path, monkeypatch, platform):
    """Past the floor, only the platform keeps the file: nothing is rewritten, so nothing is replaced or synced, and
    the outcome names ``unsupported``, never a compression this host did not make."""
    path = tmp_path / "workspace.patch"
    raw = b"ordinary patch bytes\n" * 8192
    path.write_bytes(raw)
    before, touched = path.stat(), []
    monkeypatch.setattr(storage, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(storage, "_write_compressed", lambda *_a: touched.append("written"))
    monkeypatch.setattr(os, "fsync", lambda fd: touched.append("fsync"))
    monkeypatch.setattr(os, "replace", lambda *_a: touched.append("replace"))
    assert storage.compression_outcome(path) == "unsupported" and storage.compress_in_place(path) is False
    assert touched == [] and path.read_bytes() == raw and path.stat().st_ino == before.st_ino


@pytest.mark.skipif(sys.platform != "darwin", reason="native APFS compression proof")
def test_native_compression_syncs_its_verified_replacement_before_it_takes_the_name(tmp_path, monkeypatch):
    """A record may be another owner's only retained copy (a reviewer thread's archive): the compressed sibling's
    bytes are synced before it replaces the record, then its folder. On macOS they lie in the resource fork, a stream
    that a sync of the file does not promise. This shows the host's own sync requests in order; it is no power-loss
    test."""
    import fcntl

    from ouroboros import store

    path = tmp_path / "record.jsonl"
    raw = b'{"seq":1}\n' * 20000
    path.write_bytes(raw)
    before, events = path.stat(), []
    fsync, replace, folder_sync = os.fsync, os.replace, store.fsync_directory

    def synced(fd):
        info = os.fstat(fd)
        named = fcntl.fcntl(fd, 50, bytes(1024)).split(b"\0")[0]  # F_GETPATH
        events.append(("fork" if named.endswith(b"/rsrc") else "fsync", stat.S_ISDIR(info.st_mode), info.st_ino))
        return fsync(fd)

    def replaced(source, target):
        events.append(("replace", os.lstat(source).st_ino, pathlib.Path(target)))
        return replace(source, target)

    monkeypatch.setattr(os, "fsync", synced)
    monkeypatch.setattr(os, "replace", replaced)
    monkeypatch.setattr(store, "fsync_directory", lambda folder: events.append(("folder", pathlib.Path(folder)))
                        or folder_sync(folder))
    assert storage.compression_outcome(path) == "compressed"
    after = path.stat()
    assert after.st_ino != before.st_ino and after.st_flags & stat.UF_COMPRESSED and path.read_bytes() == raw
    published = events.index(("replace", after.st_ino, path))
    assert ("fsync", False, after.st_ino) in events[:published], events  # its bytes, before the name
    assert any(event[0] == "fork" for event in events[:published]), events
    assert ("folder", path.parent) in events[published:], events  # then the entry


@pytest.mark.skipif(sys.platform != "darwin", reason="native APFS compression proof")
@pytest.mark.parametrize("refused_at", [1, 2], ids=["fork", "file"])
def test_a_replacement_that_cannot_be_synced_never_replaces_the_record(tmp_path, monkeypatch, refused_at):
    import errno

    path = tmp_path / "record.jsonl"
    raw = b'{"seq":1}\n' * 20000
    path.write_bytes(raw)
    before, replaced, asked, fsync = path.stat(), [], [], os.fsync

    def refused(fd):
        asked.append(fd)
        if len(asked) == refused_at:
            raise OSError(errno.EIO, "flush refused")
        return fsync(fd)

    monkeypatch.setattr(os, "fsync", refused)
    monkeypatch.setattr(os, "replace", lambda *args: replaced.append(args))
    assert storage.compression_outcome(path) == "failed"
    assert replaced == [] and path.read_bytes() == raw and path.stat().st_ino == before.st_ino
    assert list(tmp_path.iterdir()) == [path]  # the verified, unsynced sibling went with the refusal


@pytest.mark.skipif(sys.platform != "darwin", reason="native APFS compression proof")
def test_a_result_over_half_a_gibibyte_is_compressed_like_any_other(tmp_path):
    """``ditto --hfsCompression``, the writer before this one, left every file over 512 MiB plain with exit 0, so the largest
    patches never became smaller. Past its first 12 MB the file is a hole: its size is beyond that limit, and little is
    written for the proof."""
    path = tmp_path / "workspace.patch"
    with open(path, "wb") as patch:
        patch.write(b"+a line of a very large patch\n" * 400_000)
        patch.truncate((512 << 20) + storage.FLOOR_BYTES + 1)
    before = storage.stream_artifact_file(path)
    assert storage.compression_outcome(path) == "compressed"
    assert storage.is_compressed(path.lstat()) and storage.stream_artifact_file(path) == before


@pytest.mark.skipif(sys.platform != "darwin", reason="native APFS compression proof")
@pytest.mark.parametrize("size", [storage.FLOOR_BYTES, storage.FLOOR_BYTES + 1, 5 * storage.FLOOR_BYTES - 1, (1 << 20) + 7])
def test_every_block_reads_back_whatever_its_length_and_content(tmp_path, size):
    """Blocks that shrink stand beside blocks that do not, and the last one has any length."""
    text, noise = b"+a compressible line\n" * 8192, os.urandom(2 * storage.FLOOR_BYTES + 5)
    raw = (text[:storage.FLOOR_BYTES] + noise + text * 8)[:size]
    path = tmp_path / "record.log"
    path.write_bytes(raw)
    outcome = storage.compression_outcome(path)
    assert path.read_bytes() == raw
    assert outcome == "compressed" and storage.is_compressed(path.lstat())
    with open(path, "ab") as writer:  # the system expands it before the first write
        writer.write(b"tail")
    assert path.read_bytes() == raw + b"tail"


@pytest.mark.skipif(sys.platform != "darwin", reason="native APFS compression proof")
def test_a_file_that_only_begins_with_what_shrinks_stays_as_it_is(tmp_path):
    """The floor asks its first block alone; here all the others make up for what that one saves."""
    path = tmp_path / "record.bin"
    path.write_bytes(bytes(4600) + os.urandom(101 * storage.FLOOR_BYTES - 4600))
    holes = tmp_path / "holes.bin"
    with open(holes, "wb") as sparse:
        sparse.write(b"a line\n" * 20)
        sparse.truncate(64 << 20)  # it takes one block; its compressed form would take more
    before = [storage.file_identity(file.lstat()) for file in (path, holes)]
    assert storage.compression_outcome(path) == storage.compression_outcome(holes) == "incompressible"
    assert [storage.file_identity(file.lstat()) for file in (path, holes)] == before
    assert sorted(tmp_path.iterdir()) == [holes, path]


@pytest.mark.skipif(sys.platform != "darwin", reason="native APFS compression proof")
def test_what_a_file_carries_beside_its_bytes_survives_and_its_own_resource_fork_is_never_replaced(tmp_path):
    raw = b"+a compressible line\n" * 8192
    path, forked = tmp_path / "record.log", tmp_path / "forked.log"
    for file in (path, forked):
        file.write_bytes(raw)
    subprocess.run(["/usr/bin/xattr", "-w", "user.note", "kept", str(path)], check=True)
    os.chflags(path, stat.UF_HIDDEN)
    fork = os.path.join(forked, "..namedfork", "rsrc")
    with open(fork, "wb") as stream:
        stream.write(b"the file's own")
    assert storage.compression_outcome(path) == "compressed"
    assert subprocess.run(["/usr/bin/xattr", "-p", "user.note", str(path)], check=True, capture_output=True,
                          text=True).stdout.strip() == "kept"
    assert path.stat().st_flags == stat.UF_COMPRESSED | stat.UF_HIDDEN
    assert storage.compression_outcome(forked) == "incompressible"
    with open(fork, "rb") as stream:
        assert stream.read() == b"the file's own" and forked.read_bytes() == raw


@pytest.mark.skipif(sys.platform != "darwin", reason="native APFS compression proof")
def test_a_file_whose_resource_fork_cannot_be_asked_for_stays(tmp_path, monkeypatch):
    """No answer is not "it has none": the fork would be replaced, and only the file's own bytes are compared."""
    import errno

    path = tmp_path / "record.log"
    path.write_bytes(b"+a compressible line\n" * 8192)
    before, library = storage.file_identity(path.lstat()), ctypes.CDLL

    class Refusing:
        def __init__(self, real):
            self.real, self.getxattr = real, self

        def __call__(self, *_args):
            ctypes.set_errno(errno.EIO)
            return -1

        def __getattr__(self, name):
            return getattr(self.real, name)

    monkeypatch.setattr(ctypes, "CDLL", lambda name, **kw: Refusing(library(name, **kw)) if name is None else library(name, **kw))
    monkeypatch.setattr(storage, "_clone_lives", lambda _path: False)
    assert storage.compression_outcome(path) == "failed"
    assert storage.file_identity(path.lstat()) == before and list(tmp_path.iterdir()) == [path]


def _write_patch(tmp_path, monkeypatch, writer):
    content = b"The generated result retains the complete original source bytes.\n" * 8192
    if writer == "workspace":
        root, output = tmp_path / "repo", tmp_path / "artifacts"
        git_repository(root, unborn=True)
        (root / "result.txt").write_bytes(content)
        rows, manifest = workspace_patch_capture.write_workspace_patch_artifacts(root, output, task={})
        row = next(row for row in rows if row["kind"] == "workspace_patch")
        return pathlib.Path(row["path"]), manifest, row

    from ouroboros import delegate_custody
    from tests.test_delegated_skill_payload import _captured

    try:
        _ctx, _skill, _handle, _entry, capture = _captured(
            tmp_path, monkeypatch, edit=lambda root: (root / "notes.txt").write_bytes(content))
        assert capture["status"] == "ready_with_changes", capture
        manifest = json.loads(pathlib.Path(capture["manifest_artifact"]).read_text())
        return pathlib.Path(capture["patch_artifact"]), manifest, {
            "size": manifest["patch_size"], "sha256": manifest["sha256"]}
    finally:
        delegate_custody._CUSTODY.clear()


@pytest.mark.parametrize(("mode", "writer"), [
    ("native", "workspace"),
    ("refused", "payload"),
    ("corrupt", "payload"),
    ("unsupported", "workspace"),
])
def test_both_patch_writers_publish_measured_final_bytes(tmp_path, monkeypatch, writer, mode):
    if mode == "native" and sys.platform != "darwin":
        pytest.skip("native APFS compression proof")
    if mode in {"refused", "corrupt"}:
        def refused(source, temporary, _before):
            if mode == "refused":
                raise OSError("compression unavailable")
            raw = source.read_bytes()
            temporary.write_bytes(b"X" + raw[1:])
            return _identity(raw)
        _macos_with(monkeypatch, refused)
    elif mode == "unsupported":
        monkeypatch.setattr(storage, "sys", SimpleNamespace(platform="linux"))

    events, captured = [], []
    compress, measure = storage.compress_in_place, artifacts.stream_artifact_file

    def observed_compression(path):
        raw = path.read_bytes()
        compressed = compress(path)
        captured.append((raw, compressed))
        events.append("compressed")
        return compressed

    def observed_measure(path, *args, **kwargs):
        if isinstance(path, pathlib.Path) and path.name == "workspace.patch":
            events.append("measured")
        return measure(path, *args, **kwargs)

    monkeypatch.setattr(storage, "compress_in_place", observed_compression)
    monkeypatch.setattr(workspace_patch_capture, "compress_in_place", observed_compression)
    monkeypatch.setattr(artifacts, "stream_artifact_file", observed_measure)
    path, manifest, row = _write_patch(tmp_path, monkeypatch, writer)
    assert len(captured) == 1 and events[-2:] == ["compressed", "measured"]
    raw, compressed = captured[0]
    assert compressed is (mode == "native")
    assert path.read_bytes() == raw
    assert measure(path, expected=row) == _identity(raw)
    assert (manifest["patch_size"], manifest["sha256"]) == (len(raw), _identity(raw)["sha256"])
    assert manifest["status"] == "ready_with_changes"
    # Read from a directory outside any repository: Git must actually see the patch paths.
    result = subprocess.run(["git", "apply", "--numstat", str(path)], cwd=tmp_path,
                            capture_output=True, check=True)
    assert result.stdout.strip()
    assert not list(path.parent.glob(".*.tmp"))
    if mode == "native":
        info = path.stat()
        assert info.st_flags & stat.UF_COMPRESSED
        assert info.st_blocks * 512 < info.st_size // 2


@pytest.mark.skipif(sys.platform != "darwin", reason="APFS compressed clone")
def test_compressed_patch_clone_and_streamed_fallback_keep_identity(tmp_path, monkeypatch):
    source = tmp_path / "workspace.patch"
    raw = b"+preserve the source and every byte of the patch\n" * 32768
    source.write_bytes(raw)
    assert storage.compress_in_place(source)
    expected = _identity(raw)
    cloned = tmp_path / "cloned.patch"
    assert storage.clone_file(source, cloned)
    assert cloned.stat().st_flags & stat.UF_COMPRESSED
    assert (source.stat().st_dev, source.stat().st_ino) != (cloned.stat().st_dev, cloned.stat().st_ino)
    assert artifacts.stream_artifact_file(cloned, expected=expected) == expected
    published = tmp_path / "published.patch"
    assert artifacts.copy_artifact_file(source, published, expected=expected) == expected
    assert published.stat().st_flags & stat.UF_COMPRESSED
    monkeypatch.setattr(storage, "clone_file", lambda *_: False)
    streamed = tmp_path / "streamed.patch"
    assert artifacts.copy_artifact_file(source, streamed, expected=expected) == expected
    assert streamed.read_bytes() == raw


@pytest.mark.parametrize("outcome", [True, False, "error"])
def test_ntfs_control_uses_a_live_handle_and_preserves_bytes(tmp_path, monkeypatch, outcome):
    path = tmp_path / "workspace.patch"
    raw = b"complete patch\n" * 8192  # past the 64 KiB floor
    path.write_bytes(raw)
    handles = []

    def control(handle, code, data, size, output, output_size, returned, overlapped):
        handles.append(handle)
        assert os.fstat(handle).st_size == len(raw)
        assert code == 0x9C040 and size == ctypes.sizeof(ctypes.c_ushort)
        assert ctypes.cast(data, ctypes.POINTER(ctypes.c_ushort)).contents.value == 1
        assert output is None and output_size == 0 and overlapped is None
        if outcome == "error":
            raise OSError("filesystem cannot compress")
        return outcome

    monkeypatch.setattr(storage, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setitem(sys.modules, "msvcrt", SimpleNamespace(get_osfhandle=lambda fd: fd))
    monkeypatch.setattr(ctypes, "WinDLL", lambda *a, **kw: SimpleNamespace(DeviceIoControl=control), raising=False)
    assert storage.compress_in_place(path) is (outcome is True)
    assert len(handles) == 1 and path.read_bytes() == raw
    with pytest.raises(OSError):
        os.fstat(handles[0])  # even an ioctl exception releases the handle


@pytest.mark.skipif(sys.platform != "win32", reason="native NTFS compression")
def test_native_ntfs_compression_keeps_identity(tmp_path):
    path = tmp_path / "workspace.patch"
    raw = b"+complete patch source\n" * 32768
    path.write_bytes(raw)
    assert storage.compress_in_place(path)
    assert path.stat().st_file_attributes & stat.FILE_ATTRIBUTE_COMPRESSED
    assert artifacts.stream_artifact_file(path, expected=_identity(raw)) == _identity(raw)
