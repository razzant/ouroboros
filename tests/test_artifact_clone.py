"""``artifacts.copy_artifact_file`` clones where the filesystem shares blocks (APFS here), streams a copy
elsewhere, never hard-links, and keeps its identity verification either way."""
from __future__ import annotations

import errno
import getpass
import hashlib
import json
import os
import pathlib
import shutil
import stat
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from ouroboros import artifact_storage, artifacts


def _measured(path):
    raw = path.read_bytes()
    return {"size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def test_copy_clones_on_this_filesystem_and_the_copy_is_its_own_inode(tmp_path, monkeypatch):
    source, destination = tmp_path / "result.bin", tmp_path / "artifacts" / "result.bin"
    source.write_bytes(os.urandom(1 << 20) * 24)  # 24 MiB of incompressible bytes
    seen, original = [], artifacts.clone_file

    def observed(src, dst):
        outcome = original(src, dst)
        seen.append(outcome)
        return outcome

    monkeypatch.setattr(artifacts, "clone_file", observed)  # the name the copy seam binds
    free_before = shutil.disk_usage(tmp_path).free
    measured = artifacts.copy_artifact_file(source, destination, expected=_measured(source))
    free_after = shutil.disk_usage(tmp_path).free
    print(json.dumps({"case": "clone", "cloned": seen, "free_delta_bytes": free_before - free_after,
                      "size": measured["size"]}), flush=True)
    assert measured == _measured(source) == _measured(destination)
    if sys.platform == "darwin":  # the supported macOS data volume is APFS: the clone path is taken
        assert seen == [True]
    else:
        assert seen in ([True], [False])  # Btrfs/XFS-reflink clone, or the streamed copy elsewhere
    src, dst = os.stat(source), os.stat(destination)
    assert (src.st_dev, src.st_ino) != (dst.st_dev, dst.st_ino) and dst.st_nlink == 1  # never a hard link


def test_a_later_write_to_the_source_never_changes_the_copy(tmp_path):
    source, destination = tmp_path / "result.txt", tmp_path / "out" / "result.txt"
    source.write_bytes(b"first bytes\n" * 4096)
    measured = artifacts.copy_artifact_file(source, destination)
    with source.open("r+b") as handle:  # an in-place rewrite of the source's own blocks
        handle.seek(0)
        handle.write(b"CHANGED")
    with source.open("ab") as handle:
        handle.write(b"appended\n")
    assert _measured(destination) == measured
    assert destination.read_bytes() == b"first bytes\n" * 4096


@pytest.mark.parametrize("refusal", ["false", "oserror"])
def test_an_unavailable_clone_falls_back_to_the_streamed_copy_with_the_same_identity(tmp_path, monkeypatch, refusal):
    source, destination = tmp_path / "result.bin", tmp_path / "out" / "result.bin"
    source.write_bytes(os.urandom(300_000))
    streamed, original = [], artifacts.stream_artifact_file

    def observed(path, sink=None, **kwargs):
        streamed.append(sink is not None)
        return original(path, sink, **kwargs)

    def refused(src, dst):
        if refusal == "oserror":
            raise OSError("clone unavailable")
        return False

    monkeypatch.setattr(artifact_storage, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(artifact_storage, "_clonefile", refused)
    monkeypatch.setattr(artifacts, "stream_artifact_file", observed)
    measured = artifacts.copy_artifact_file(source, destination, expected=_measured(source))
    assert streamed == [True] and measured == _measured(destination) == _measured(source)
    assert list(destination.parent.iterdir()) == [destination]


@pytest.mark.skipif(os.name != "posix", reason="native POSIX filename bytes")
@pytest.mark.parametrize("raw", [b"report-\xff.txt", b"r" * 239 + b"\xff.txt"], ids=["short", "long"])
def test_atomic_temp_name_uses_the_original_basename_bytes(tmp_path, raw):
    from ouroboros.temp_sweep import atomic_temp_path, is_atomic_temp

    # Construct the name without depending on this volume accepting it for a real file.
    sibling = atomic_temp_path(tmp_path / os.fsdecode(raw))
    encoded = os.fsencode(sibling.name)
    assert sibling.parent == tmp_path and is_atomic_temp(sibling.name) and len(encoded) <= 255
    if len(raw) < 100:
        assert encoded.startswith(b"." + raw + b".tmp.")
    else:
        assert b"~" + hashlib.sha256(raw).hexdigest()[:12].encode() + b".tmp." in encoded


def test_a_cloned_temporary_of_an_old_source_is_in_flight_for_the_temp_sweep(tmp_path, monkeypatch):
    """Both directions. A clone copies the source's times, so the temporary of a copy of an old result
    looked older than the sweep's age guard while its verification read was still running, and the
    maintenance child's ``temp_sweep`` reaped it from under the copy. The temporary now carries the
    clone's own time: the sweep run during that read keeps it and reaps the genuine orphan beside it,
    the copy completes, and the published file still carries the source's times."""
    from ouroboros.temp_sweep import atomic_temp_path, sweep_stale_temp_files

    root, aged = tmp_path / "data", time.time() - 7200
    source = root / "old_result.bin"
    source.parent.mkdir()
    source.write_bytes(os.urandom(200_000))
    os.utime(source, (aged, aged))
    destination = root / "task_results" / "artifacts" / "t1" / "result.bin"
    destination.parent.mkdir(parents=True)
    orphan = atomic_temp_path(destination.parent / "earlier.bin")  # a hard kill's leftover, genuinely old
    orphan.write_bytes(b"half a copy")
    os.utime(orphan, (aged, aged))
    swept, original = {}, artifacts.stream_artifact_file

    def sweep_while_the_temporary_is_in_flight(path, sink=None, **kwargs):
        temporary = pathlib.Path(sink.name if sink is not None else path)  # streamed into, or cloned then verified
        if temporary.parent == destination.parent and "temporary" not in swept:
            swept["temporary"] = temporary.name
            swept["removed"] = sweep_stale_temp_files(root, scripts=False)
            swept["kept"] = temporary.exists()
        return original(path, sink, **kwargs)

    monkeypatch.setattr(artifacts, "stream_artifact_file", sweep_while_the_temporary_is_in_flight)
    measured = artifacts.copy_artifact_file(source, destination, expected=_measured(source))
    assert swept["temporary"].startswith(".result.bin.tmp.") and (swept["removed"], swept["kept"]) == (1, True)
    assert not orphan.exists() and list(destination.parent.iterdir()) == [destination]
    assert measured == _measured(destination) == _measured(source)
    assert abs(destination.stat().st_mtime - aged) < 2  # the published copy keeps the source's times
    direct = atomic_temp_path(destination.parent / "direct.bin")
    if artifact_storage.clone_file(source, direct):  # the clone seam itself, where the platform copies the times
        assert time.time() - direct.stat().st_mtime < 600


@pytest.mark.parametrize("measure", [True, False], ids=["measured", "unmeasured"])
def test_a_tasks_listing_never_offers_or_opens_an_atomic_writers_temporary(tmp_path, monkeypatch, measure):
    """A copy or capture in flight, or a hard kill's leftover until the sweep reaps it, is no deliverable: a name with
    the atomic signature (``temp_sweep.is_atomic_temp``) stays out of the listing unopened, at the top and inside a
    capture folder, while a published file and ordinary dotfiles, those merely looking temporary included (a name
    ``save_as`` accepts, such as ``.report.tmp.2026``), are listed."""
    from ouroboros import confined_files
    from ouroboros.temp_sweep import atomic_temp_path

    drive, task = tmp_path / "drive", "task0123456789ab"
    store = artifacts.task_artifact_dir_path(drive, task, create=True)
    capture = store / artifacts.DELEGATED_CAPTURE_PREFIX / "run-1"
    capture.mkdir(parents=True)
    kept = [store / "report.txt", store / ".notes", store / ".config.tmp.backup", store / ".report.tmp.2026",
            capture / "before-0"]
    temporaries = [atomic_temp_path(store / "report.txt"), atomic_temp_path(capture / "before-0")]
    for path in kept + temporaries:
        path.write_bytes(path.name.encode())
    opened, original = [], confined_files.ConfinedDirectory.open_for_read

    def recording(self, name, *args, **kwargs):
        opened.append(name)
        return original(self, name, *args, **kwargs)

    monkeypatch.setattr(confined_files.ConfinedDirectory, "open_for_read", recording)
    rows = artifacts.collect_task_artifact_records(drive, task, measure=measure)
    assert sorted(row.get("relpath") or row["name"] for row in rows) == sorted(
        path.relative_to(store).as_posix() for path in kept)
    assert not {path.name for path in temporaries} & set(opened)


@pytest.mark.parametrize("damaged", ["source", "clone"])
def test_clone_identity_failure_keeps_source_provenance_and_previous_destination(tmp_path, monkeypatch, damaged):
    source, destination = tmp_path / "source", tmp_path / "destination"
    source.write_bytes(b"captured bytes")
    expected = _measured(source)
    destination.write_bytes(b"previous result")
    if damaged == "source":
        source.write_bytes(b"changed bytes")

    def cloned(src, dst):
        dst.write_bytes(b"damaged clone" if damaged == "clone" else src.read_bytes())
        return True

    monkeypatch.setattr(artifacts, "clone_file", cloned)
    with pytest.raises(artifacts.ArtifactIdentityError) as failure:
        artifacts.copy_artifact_file(source, destination, expected=expected)
    if damaged == "source":
        assert failure.value.source_path == source
        stamp = source.stat()
        assert failure.value.source_stamp == (stamp.st_dev, stamp.st_ino, stamp.st_size,
                                               stamp.st_mtime_ns, stamp.st_ctime_ns)
    else:
        assert failure.value.source_path != source  # a bad clone never condemns a valid source
    assert destination.read_bytes() == b"previous result"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["destination", "source"]


def test_identity_verification_is_unchanged_on_the_clone_path(tmp_path):
    source, destination = tmp_path / "result.bin", tmp_path / "out" / "result.bin"
    source.write_bytes(b"x" * 10_000)
    with pytest.raises(artifacts.ArtifactIdentityError, match="sha256"):
        artifacts.copy_artifact_file(source, destination, expected={"size": 10_000, "sha256": "0" * 64})
    assert not destination.exists()
    assert not destination.parent.exists() or not [p for p in destination.parent.iterdir() if p.name.startswith(".")]
    measured = artifacts.copy_artifact_file(source, destination, expected=_measured(source))
    assert measured == _measured(destination)


@pytest.mark.parametrize("kind", ["directory", "fifo"])
def test_a_source_that_is_not_a_regular_file_is_refused_before_any_clone(tmp_path, monkeypatch, kind):
    """A directory would be cloned whole (and its temporary could not be unlinked), a writerless FIFO's
    open would block: neither reaches the clone; the streamed copy's typed refusal answers, nothing is
    left in the destination folder, and a regular file beside them still clones."""
    import threading

    source, destination = tmp_path / "source", tmp_path / "out" / "result"
    if kind == "directory":
        source.mkdir()
        (source / "inner.txt").write_bytes(b"inner")
    else:
        if not hasattr(os, "mkfifo"):
            pytest.skip("no FIFOs on this platform")
        os.mkfifo(source)
    bindings = []
    for name in ("_clonefile", "_ficlone"):
        monkeypatch.setattr(artifact_storage, name, lambda *a, _n=name: bindings.append(_n) or pytest.fail(f"{_n} ran"))
    outcome = {}

    def attempt():
        try:
            artifacts.copy_artifact_file(source, destination)
        except OSError as exc:
            outcome["error"] = str(exc)

    worker = threading.Thread(target=attempt, daemon=True)
    worker.start()
    worker.join(10)
    assert not worker.is_alive(), "the copy blocked on a source that is not a regular file"
    assert "not a regular file" in outcome["error"] and bindings == []
    assert artifact_storage.clone_file(source, tmp_path / "clone") is False and not (tmp_path / "clone").exists()
    assert not destination.exists() and list(destination.parent.iterdir()) == []
    regular = tmp_path / "regular.bin"
    regular.write_bytes(b"bytes" * 1000)
    monkeypatch.undo()
    measured = artifacts.copy_artifact_file(regular, destination, expected=_measured(regular))
    assert measured == _measured(destination) and stat.S_ISREG(destination.stat().st_mode)


def test_the_copy_temporary_carries_the_signature_the_temp_sweep_reaps(tmp_path, monkeypatch):
    source, destination = tmp_path / "source.bin", tmp_path / "out" / "source.bin"
    source.write_bytes(b"x" * 4096)
    names = []
    monkeypatch.setattr(artifacts, "clone_file", lambda src, dst: names.append(dst.name) or False)
    artifacts.copy_artifact_file(source, destination, expected=_measured(source))
    [name] = names
    assert name.startswith(".source.bin.tmp.") and not set(name.rsplit(".tmp.", 1)[1]) - set("0123456789abcdef.")


def test_a_refused_linux_clone_leaves_no_empty_destination(tmp_path, monkeypatch):
    if not sys.platform.startswith("linux"):
        pytest.skip("FICLONE is a Linux ioctl")
    import fcntl

    source, destination = tmp_path / "a", tmp_path / "b"
    source.write_bytes(b"bytes")
    monkeypatch.setattr(fcntl, "ioctl", lambda *a: (_ for _ in ()).throw(OSError(95, "not supported")))
    assert artifact_storage.clone_file(source, destination) is False and not destination.exists()


# ---- clone_or_copy2: the reviewer folders' copytree function ---------------------------------------------------

darwin = pytest.mark.skipif(sys.platform != "darwin", reason="real APFS clones")
_BYTES = b"bytes the copy keeps\n" * 8192
_AGED = (1_600_000_000_123_456_789, 1_600_000_001_987_654_321)


def _aged_source(path):
    path.write_bytes(_BYTES)
    path.chmod(0o640)
    os.utime(path, ns=_AGED)
    return path


def _copy2_facts(path):
    info = os.lstat(path)
    return {"bytes": path.read_bytes(), "mode": info.st_mode, "mtime_ns": info.st_mtime_ns, "nlink": info.st_nlink}


def test_clone_or_copy2_keeps_copy2s_bytes_mode_and_times_and_shares_blocks_where_it_can(tmp_path):
    source = _aged_source(tmp_path / "source")
    shutil.copy2(source, tmp_path / "streamed")
    artifact_storage.clone_or_copy2(str(source), str(tmp_path / "cloned"))  # copytree hands its function strings
    assert _copy2_facts(tmp_path / "cloned") == _copy2_facts(tmp_path / "streamed") == _copy2_facts(source)
    assert os.stat(source).st_ino != os.stat(tmp_path / "cloned").st_ino
    if sys.platform == "darwin":
        assert artifact_storage._may_share(tmp_path / "cloned") is True
        assert artifact_storage._may_share(tmp_path / "streamed") is False


@darwin
@pytest.mark.parametrize("side", ["source", "clone"])
def test_a_write_to_either_side_of_a_real_clone_leaves_the_other_whole(tmp_path, side):
    source = _aged_source(tmp_path / "source")
    clone = tmp_path / "clone"
    artifact_storage.clone_or_copy2(source, clone)
    assert artifact_storage._may_share(clone) is True, "this proves a clone, not a copy"
    written, other = (source, clone) if side == "source" else (clone, source)
    with written.open("r+b") as handle:  # in place, through the shared blocks' own inode
        handle.seek(4096)
        handle.write(b"CHANGED")
    with written.open("ab") as handle:
        handle.write(b"appended\n")
    assert other.read_bytes() == _BYTES and os.lstat(other).st_mtime_ns == _AGED[1]
    assert written.read_bytes() != _BYTES and written.read_bytes().endswith(b"appended\n")


@pytest.mark.parametrize("refusal", ["false", "oserror"])
def test_a_refused_clone_is_copy2_with_nothing_left_behind(tmp_path, monkeypatch, refusal):
    source = _aged_source(tmp_path / "source")

    def refused(src, dst):
        if refusal == "oserror":
            raise OSError("clone unavailable")
        return False

    monkeypatch.setattr(artifact_storage, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(artifact_storage, "_clonefile", refused)
    artifact_storage.clone_or_copy2(source, tmp_path / "copied")
    assert _copy2_facts(tmp_path / "copied") == _copy2_facts(source)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["copied", "source"]


def test_an_existing_destination_is_overwritten_as_copy2_does(tmp_path):
    """``dirs_exist_ok`` merges a frozen view into a Git copy: the clone refuses an existing name, copy2 answers."""
    source = _aged_source(tmp_path / "source")
    (tmp_path / "there").write_bytes(b"older")
    artifact_storage.clone_or_copy2(source, tmp_path / "there")
    assert _copy2_facts(tmp_path / "there") == _copy2_facts(source)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no FIFOs on this platform")
def test_a_special_file_gets_copy2s_typed_refusal(tmp_path):
    os.mkfifo(tmp_path / "pipe")
    with pytest.raises(shutil.SpecialFileError):
        artifact_storage.clone_or_copy2(tmp_path / "pipe", tmp_path / "copied")
    assert not (tmp_path / "copied").exists()


@darwin
def test_an_immutable_source_is_copied_because_its_clone_would_refuse_the_source_times(tmp_path):
    """``clonefile`` carries ``uchg``, and an immutable clone takes no times: copy2 sets them in an order it can."""
    source = _aged_source(tmp_path / "source")
    os.chflags(source, stat.UF_IMMUTABLE)
    copied = tmp_path / "copied"
    try:
        artifact_storage.clone_or_copy2(source, copied)
        assert _copy2_facts(copied) == _copy2_facts(source)
        assert artifact_storage._may_share(copied) is False
    finally:
        os.chflags(source, 0)
        if copied.exists():
            os.chflags(copied, 0)


@darwin
def test_a_compressed_source_stays_readable_and_compressed_in_its_clone(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"the same line again and again\n" * 16384)
    assert artifact_storage.compression_outcome(source) == "compressed"
    original = source.read_bytes()
    clone = tmp_path / "clone"
    artifact_storage.clone_or_copy2(source, clone)
    assert clone.read_bytes() == original and os.lstat(clone).st_flags & stat.UF_COMPRESSED
    with clone.open("r+b") as handle:  # a seat's edit in place: the kernel decompresses its own copy first
        handle.seek(100)
        handle.write(b"EDIT")
    assert clone.read_bytes() == original[:100] + b"EDIT" + original[104:] and source.read_bytes() == original


@pytest.fixture
def deny():
    """Sets a deny ACE and takes it off again: a source nobody may delete would outlive its test's scratch."""
    denied = []

    def apply(path, *rights):
        denied.append(path)
        subprocess.run(["chmod", "+a", f"{getpass.getuser()} deny {','.join(rights)}", str(path)], check=True)

    yield apply
    for path in denied:
        subprocess.run(["chmod", "-N", str(path)], check=True)


def _acl(path):
    return subprocess.run(["ls", "-led", str(path)], check=True, capture_output=True, text=True).stdout.splitlines()[1:]


@darwin
@pytest.mark.parametrize("rights", [("write", "append"), ("writesecurity",), ("delete",)])
def test_a_denying_source_acl_reaches_no_copy_and_a_seat_still_edits_its_own(tmp_path, deny, rights):
    """The source stays a real clone source with its mode writable, and its ACL stays behind as ``copy2`` leaves it:
    the times are set, the seat writes, and the copy goes with its folder."""
    source = _aged_source(tmp_path / "source")
    deny(source, *rights)
    assert _acl(source), "the fixture really denies"
    (tmp_path / "seat").mkdir()
    copies = {"cloned": artifact_storage.clone_or_copy2, "streamed": shutil.copy2}
    for name, copier in copies.items():
        copier(source, tmp_path / "seat" / name)
    assert artifact_storage._may_share(tmp_path / "seat" / "cloned") is True, "this proves a clone, not a copy"
    for name in copies:
        copy = tmp_path / "seat" / name
        assert _acl(copy) == [] and os.lstat(copy).st_mtime_ns == _AGED[1] and stat.S_IMODE(os.lstat(copy).st_mode) == 0o640
        with copy.open("r+b") as handle:
            handle.write(b"EDIT")
        os.utime(copy)
        os.chmod(copy, 0o600)
        assert copy.read_bytes().startswith(b"EDIT")
    shutil.rmtree(tmp_path / "seat")


@darwin
def test_a_source_acl_that_refuses_the_clone_is_copy2(tmp_path, deny):
    """``clonefile`` must read the attributes it copies: a refusal this way is the ordinary fallback."""
    source = _aged_source(tmp_path / "source")
    deny(source, "readextattr")
    artifact_storage.clone_or_copy2(source, tmp_path / "copied")
    assert artifact_storage._may_share(tmp_path / "copied") is False
    assert _copy2_facts(tmp_path / "copied") == _copy2_facts(source)


@darwin
def test_a_destination_acl_is_inherited_by_the_clone_as_by_copy2(tmp_path, deny):
    source = _aged_source(tmp_path / "source")
    folder = tmp_path / "folder"
    folder.mkdir()
    deny(folder, "writeextattr", "file_inherit")
    artifact_storage.clone_or_copy2(source, folder / "cloned")
    shutil.copy2(source, folder / "streamed")
    assert artifact_storage._may_share(folder / "cloned") is True
    assert _acl(folder / "cloned") == _acl(folder / "streamed") != []


# ---- copy_artifact_file's clone policy and byte-only copies (#2945) ----------------------------------------------

def _mode(path):
    return stat.S_IMODE(os.lstat(path).st_mode)


@pytest.mark.parametrize("clone", [True, False], ids=["clone-where-possible", "stream-forced"])
def test_a_byte_only_copy_takes_the_given_mode_and_its_own_times_and_a_read_only_source_still_clones(
        tmp_path, monkeypatch, clone):
    """Automatic readonly inputs never took their source's mode or times. A Git pack is 0444: an ordinary
    read-only source keeps its clone (the copy's mode is set on the new inode), and ``clone=False`` never asks."""
    source = _aged_source(tmp_path / "pack-1.pack")
    source.chmod(0o444)
    aged = os.lstat(source).st_mtime_ns  # as stored: NTFS keeps the requested ns time in 100-ns ticks
    assert aged // 100 == _AGED[1] // 100, "the source holds its aged time"
    outcomes, real = [], artifacts.clone_file
    monkeypatch.setattr(artifacts, "clone_file", lambda src, dst: outcomes.append(real(src, dst)) or outcomes[-1])
    copied, started = tmp_path / "copy" / "pack-1.pack", time.time()
    measured = artifacts.copy_artifact_file(source, copied, clone=clone, mode=0o640)
    assert measured == _measured(source) == _measured(copied) and copied.read_bytes() == _BYTES
    if os.name != "nt":  # Windows keeps only a read-only bit of a POSIX mode
        assert (_mode(copied), _mode(source)) == (0o640, 0o444)
    assert os.lstat(source).st_mtime_ns == aged and os.lstat(copied).st_mtime >= started - 2, "its own times"
    if not clone:
        assert outcomes == [], "a stream is never preceded by a clone attempt"
    elif sys.platform == "darwin":
        assert outcomes == [True]
    if sys.platform == "darwin":
        assert artifact_storage._may_share(copied) is clone and artifact_storage._may_share(source) is clone
    assert sorted(path.name for path in copied.parent.iterdir()) == ["pack-1.pack"]
    default = artifacts.copy_artifact_file(source, tmp_path / "default" / "pack-1.pack")  # every other caller
    assert default == measured and os.lstat(tmp_path / "default" / "pack-1.pack").st_mtime_ns == aged
    assert _mode(tmp_path / "default" / "pack-1.pack") == _mode(source), "copystat stays the default"
    for path in (source, tmp_path / "default" / "pack-1.pack"):
        path.chmod(0o644)  # a read-only file outlives its scratch on Windows


@darwin
@pytest.mark.parametrize("flag", [stat.UF_IMMUTABLE, stat.UF_APPEND], ids=["uchg", "uappnd"])
def test_an_immutable_or_append_only_source_is_never_cloned_so_no_copy_outlives_its_folder(tmp_path, flag):
    """``clonefile`` carries the flag, and such a clone refuses its times, mode, rename and its own unlink, even
    as a temporary: the platform owner never clones it, and a byte-only copy streams to a plain removable file."""
    source = _aged_source(tmp_path / "source")
    os.chflags(source, flag)
    copied = tmp_path / "copy" / "source"
    try:
        assert artifact_storage.clone_file(source, tmp_path / "direct") is False
        assert not (tmp_path / "direct").exists()
        assert artifacts.copy_artifact_file(source, copied, mode=0o644) == _measured(copied)
        assert copied.read_bytes() == _BYTES and _mode(copied) == 0o644
        assert os.lstat(copied).st_flags & flag == 0 and artifact_storage._may_share(source) is False
        copied.unlink()
        assert list(copied.parent.iterdir()) == []
    finally:
        os.chflags(source, 0)


@pytest.mark.parametrize("clone", [True, False], ids=["clone-where-possible", "stream-forced"])
def test_a_large_copy_holds_one_bounded_chunk_never_the_whole_file(tmp_path, clone):
    import tracemalloc

    source = tmp_path / "large.bin"
    with source.open("wb") as handle:
        for _ in range(48):
            handle.write(os.urandom(1 << 20))
    tracemalloc.start()
    try:
        artifacts.copy_artifact_file(source, tmp_path / "out" / "large.bin", clone=clone, mode=0o644)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 8 << 20, f"peak {peak} bytes for a 48 MiB file"
    assert _measured(tmp_path / "out" / "large.bin") == _measured(source)


# ---- clone_bytes: a clone standing for a streamed write (#4777) ----------------------------------------------------

def _xattrs(path):
    return subprocess.run(["xattr", str(path)], check=True, capture_output=True, text=True).stdout.split()


@darwin
@pytest.mark.parametrize("compressed", [False, True], ids=["plain", "compressed"])
def test_a_byte_only_clone_shares_its_sources_blocks_and_carries_nothing_else(tmp_path, compressed):
    """``clone_bytes`` takes the given mode and none of the source's extended attributes, its resource fork
    included, or of its owner's flags (hidden here); a compressed source's own storage, which no listing shows,
    and its flag keep the data whole. The source keeps everything it had."""
    source = tmp_path / "source"
    source.write_bytes(b"the same line again and again\n" * 16384)
    if compressed:
        assert artifact_storage.compression_outcome(source) == "compressed"
    else:  # a compressed file's resource fork is its data: only a plain one can hold a fork of its own
        subprocess.run(["xattr", "-w", "com.apple.ResourceFork", "a fork of its own", str(source)], check=True)
    subprocess.run(["xattr", "-w", "org.example.private", "made-up metadata", str(source)], check=True)
    source.chmod(0o640)
    os.chflags(source, os.lstat(source).st_flags | stat.UF_HIDDEN)
    before, flags, data = _xattrs(source), os.lstat(source).st_flags, source.read_bytes()
    clone = tmp_path / "clone"
    assert artifact_storage.clone_bytes(source, clone, 0o600) is True
    assert clone.read_bytes() == data and _mode(clone) == 0o600 and set(_xattrs(clone)) <= {"com.apple.provenance"}
    assert os.lstat(clone).st_flags & artifact_storage._UF_SETTABLE == (stat.UF_COMPRESSED if compressed else 0)
    assert (_xattrs(source), os.lstat(source).st_flags) == (before, flags)
    assert artifact_storage._may_share(clone) is True


@pytest.mark.parametrize("name", ["store.sqlite", "store.sqlite-shm"])
def test_a_store_file_streams_and_is_never_opened_for_a_byte_only_copy(tmp_path, monkeypatch, name):
    """A SQLite database and its WAL index stream, and SOURCE is never opened (closing a descriptor of a store file
    drops this process's locks on it): a database is cloned by name and its clone, whose header tells, is removed; a
    WAL index's name is never cloned, since telling one reads its sibling's header."""
    (tmp_path / "store.sqlite").write_bytes(b"SQLite format 3\x00" + bytes(4080))
    (tmp_path / "store.sqlite-shm").write_bytes(bytes(4096))
    asked, opened, real_open = [], [], os.open
    monkeypatch.setattr(artifact_storage, "clone_file",  # the clone's bytes, as ``clonefile`` leaves them
                        lambda *pair: asked.append(pair) or bool(shutil.copyfile(*pair)))
    monkeypatch.setattr(os, "open", lambda path, *a, **k: opened.append(os.fsdecode(path)) or real_open(path, *a, **k))
    assert artifact_storage.clone_bytes(tmp_path / name, tmp_path / "copy", 0o600) is False
    cloned = artifact_storage.clone_supported() and name == "store.sqlite"
    assert asked == ([(tmp_path / name, tmp_path / "copy")] if cloned else []) and not (tmp_path / "copy").exists()
    assert name not in {os.path.basename(path) for path in opened}


@pytest.mark.skipif(not hasattr(os, "mkfifo") or sys.platform != "darwin",
                    reason="clonefile clones by name (macOS); Linux clones a folder's file in a helper process")
@pytest.mark.parametrize("swap", ["clone_file", "_clonefile"], ids=["before_its_stat", "after_its_stat"])
@pytest.mark.parametrize("entry", ["clone_bytes", "clone_privately"])
def test_a_fifo_renamed_over_the_source_after_its_check_is_refused_without_waiting(tmp_path, monkeypatch, entry, swap):
    """A FIFO renamed over SOURCE after its entry's regular-file check, before or after ``clone_file``'s own stat, is
    refused at once: nothing here opens SOURCE (``clonefile`` clones by name and refuses a FIFO), and a clone's own
    check opens the clone non-blocking. Were an open to wait, a writer's open would free it after 5 s and the test
    would fail."""
    import threading

    source, fifo, destination = tmp_path / "source.bin", tmp_path / "swap.fifo", tmp_path / "private" / "clone.bin"
    destination.parent.mkdir(mode=0o700)
    source.write_bytes(b"regular bytes\n" * 4096)
    os.mkfifo(fifo)
    swapped, released, original = [], [], getattr(artifact_storage, swap)

    def swap_then_clone(src, dst, *args, **kwargs):
        if not swapped:
            os.rename(fifo, source)
            swapped.append(src)
        return original(src, dst, *args, **kwargs)

    def release():  # a writer's open frees a reader parked in open(2); ENXIO when none is there
        try:
            os.close(os.open(source, os.O_WRONLY | os.O_NONBLOCK))
            released.append(True)
        except OSError:
            pass

    monkeypatch.setattr(artifact_storage, swap, swap_then_clone)
    timer = threading.Timer(5.0, release)
    timer.start()
    try:
        cloned = getattr(artifact_storage, entry)(source, destination, *((0o600,) if entry == "clone_bytes" else ()))
    finally:
        timer.cancel()
    assert (len(swapped), released, cloned, destination.exists()) == (1, [], False, False)
    assert stat.S_ISFIFO(os.lstat(source).st_mode)


def test_clones_are_offered_only_where_a_capture_never_opens_a_folders_file_itself(tmp_path, monkeypatch):
    """APFS ``clonefile`` clones a file by name, and Linux ``FICLONE`` a descriptor a capture's helper process opens
    (``_FirstClones``), since closing one here would drop this process's locks where the source is a live store file's
    other name (a hard link, a bind mount); both check a source's entry through its held folder. Windows holds no
    folder for the check: there ``private_clones`` offers nothing and ``clone_bytes`` refuses before it holds a
    folder, stats or clones, so its caller streams."""
    from ouroboros import confined_files

    assert artifact_storage.clone_supported() is (sys.platform == "darwin" or sys.platform.startswith("linux"))
    asked, held = [], confined_files.ConfinedDirectory
    monkeypatch.setattr(artifact_storage, "clone_file", lambda *pair: asked.append(pair) or True)
    source = tmp_path / "source"
    source.write_bytes(_BYTES)
    for platform, confined in (("darwin", True), ("linux", True), ("linux", False), ("darwin", False)):
        monkeypatch.setattr(artifact_storage, "sys", SimpleNamespace(platform=platform))
        monkeypatch.setattr(confined_files, "POSIX_CONFINED", confined)
        monkeypatch.setattr(confined_files, "ConfinedDirectory",
                            held if confined else lambda *a, **k: pytest.fail("a folder was held"))
        with artifact_storage.private_clones() as first:
            if not confined:
                assert first is None and artifact_storage.clone_supported() is False
                assert artifact_storage.clone_bytes(source, tmp_path / "copy", 0o600) is False
            elif platform == "darwin":
                assert first is artifact_storage.clone_privately
            else:
                assert isinstance(first, artifact_storage._FirstClones) and first.process is None  # none asked yet
    assert asked == [] and not (tmp_path / "copy").exists()


@darwin
def test_a_private_clone_ends_0600_without_an_acl_and_is_never_made_where_its_folder_passes_one_on(tmp_path):
    """Bytes not yet verified (``clone_privately``): once made, mode 0600 whatever the source's, and no ACL entry
    (until then only its folder keeps it from other users). A folder carrying an ACL would pass its inheritable
    entries to a clone made there, and a mode leaves them in force, so no clone is made there and nothing is left."""
    source = _aged_source(tmp_path / "source")
    source.chmod(0o644)
    plain, granting = tmp_path / "plain", tmp_path / "granting"
    plain.mkdir()
    granting.mkdir()
    subprocess.run(["chmod", "+a", "user:nobody allow read,file_inherit", str(granting)], check=True)
    assert artifact_storage.clone_privately(source, plain / "clone") is True
    assert (_mode(plain / "clone"), _acl(plain / "clone"), _mode(source)) == (0o600, [], 0o644)
    assert artifact_storage._may_share(plain / "clone") is True
    assert artifact_storage.clone_privately(source, granting / "clone") is False and list(granting.iterdir()) == []


def test_a_clone_whose_attributes_will_not_go_is_refused_and_removed(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.write_bytes(_BYTES)

    def refuse(path):
        raise PermissionError(1, "Operation not permitted", str(path))

    monkeypatch.setattr(artifact_storage, "clone_file", lambda src, dst, **_: bool(shutil.copyfile(src, dst)))
    monkeypatch.setattr(artifact_storage, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(artifact_storage, "_drop_extended_attributes", refuse)
    assert artifact_storage.clone_bytes(source, tmp_path / "copy", 0o600) is False
    assert not (tmp_path / "copy").exists()


# ---- a capture's first clones on Linux: one helper process opens the folder's files (#4777) ----------------------

posix = pytest.mark.skipif(os.name != "posix", reason="a capture's clone helper is a POSIX process")
_AUDIT = {"hook": False, "opened": None}


def _audit(event, args):
    if event == "open" and _AUDIT["opened"] is not None and isinstance(args[0], (str, bytes, os.PathLike)):
        _AUDIT["opened"].append(os.fsdecode(args[0]))


@pytest.fixture
def opened():
    """Every path this process opens while the test runs (the ``open`` audit event: ``open`` and ``os.open``)."""
    if not _AUDIT["hook"]:
        sys.addaudithook(_audit)  # for the process's lifetime: armed only inside this fixture
        _AUDIT["hook"] = True
    _AUDIT["opened"] = []
    try:
        yield _AUDIT["opened"]
    finally:
        _AUDIT["opened"] = None


def _linux(monkeypatch, **facts):
    """The Linux capture on this POSIX host: ``private_clones`` gives ``_FirstClones``; returns the helper processes
    it starts (the real helper unless a test names another program)."""
    started, real = [], subprocess.Popen

    def popen(*args, **kwargs):
        started.append(process := real(*args, **kwargs))
        return process

    monkeypatch.setattr(artifact_storage, "sys", SimpleNamespace(**{"platform": "linux", "executable": sys.executable,
                                                                    **facts}))
    monkeypatch.setattr(artifact_storage, "subprocess",
                        SimpleNamespace(Popen=popen, PIPE=subprocess.PIPE, DEVNULL=subprocess.DEVNULL))
    return started


def _folder(tmp_path, *names):
    work, private = tmp_path / "work", tmp_path / "private"
    work.mkdir()
    private.mkdir(mode=0o700)
    for name in names:
        (work / name).write_bytes(_BYTES)
    return work, private


@posix
def test_a_captures_first_clones_open_no_folder_file_here_and_share_one_helper_reaped_at_its_end(
        tmp_path, monkeypatch, opened):
    """Linux ``FICLONE`` reads a descriptor of its source, and closing one here would drop this process's locks on a
    live store file reached by another name, so a capture's helper process opens every source: one for the whole
    capture, started at its first request, killed and reaped at its end. This process reads only the entries'
    devices. A link is never followed and a FIFO never waited on (refused, and asked again for the next file), a
    ``-shm`` name is never asked, and a refusal that holds for the two devices asks no more."""
    started = _linux(monkeypatch)
    work, private = _folder(tmp_path, "a.bin", "b.bin", "store.sqlite-shm")
    os.symlink(work / "a.bin", work / "link")
    os.mkfifo(work / "pipe")
    answers, real = [], artifact_storage._FirstClones._ask
    monkeypatch.setattr(artifact_storage._FirstClones, "_ask",
                        lambda self, *pair: answers.append((pair[0].name, real(self, *pair))) or answers[-1][1])
    opened.clear()
    with artifact_storage.private_clones() as first:
        assert isinstance(first, artifact_storage._FirstClones) and started == []
        cloned = [first(work / name, private / name)
                  for name in ("link", "pipe", "store.sqlite-shm", "link", "a.bin", "b.bin")]
    [helper] = started
    assert helper.returncode is not None and first.process is None
    assert not [path for path in opened if path.startswith(str(work))], opened
    assert answers[:3] == [("link", errno.ELOOP), ("pipe", errno.EINVAL), ("link", errno.ELOOP)]
    assert cloned[:4] == [False] * 4 and stat.S_ISFIFO(os.lstat(work / "pipe").st_mode)
    if answers[3][1] in artifact_storage._CLONE_UNSUPPORTED:  # APFS answers ENOTTY; ext4 and tmpfs EOPNOTSUPP
        assert answers[3:] == [("a.bin", answers[3][1])] and cloned[4:] == [False, False]
        assert first.unsupported == {(os.lstat(work).st_dev, os.lstat(private).st_dev)} and not os.listdir(private)
    else:  # Btrfs, XFS with reflink: real clones, 0600 whatever this process's umask
        assert answers[3:] == [("a.bin", 0), ("b.bin", 0)] and cloned[4:] == [True, True]
        assert sorted(os.listdir(private)) == ["a.bin", "b.bin"] and (private / "b.bin").read_bytes() == _BYTES
        assert {_mode(private / "a.bin"), _mode(private / "b.bin")} == {0o600}


_COPYING = r"""
import errno, os, shutil, sys
for line in sys.stdin.buffer:
    source, clone = (bytes.fromhex(part.decode("ascii")) for part in line.split())
    code = errno.EXDEV if os.path.basename(source).startswith(b"xdev") else 0
    if not code:
        with open(source, "rb") as reader, open(os.open(clone, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644), "wb") as w:
            shutil.copyfileobj(reader, w)
    sys.stdout.buffer.write(b"%d\n" % code)
    sys.stdout.buffer.flush()
"""


@posix
def test_a_helpers_clone_is_kept_0600_unless_it_holds_a_database_and_a_refusal_for_both_devices_asks_no_more(
        tmp_path, monkeypatch):
    """What the helper made (here a byte copy standing for ``FICLONE`` on a reflink filesystem, left 0644) is checked
    here as a file of this capture's: kept at mode 0600, or removed when it holds a SQLite database
    (``_plain_clone``). A refusal that holds for every file between the two devices (EXDEV) asks no more: the rest of
    the capture streams."""
    started = _linux(monkeypatch)
    monkeypatch.setattr(artifact_storage, "_CLONE_WORKER", _COPYING)
    work, private = _folder(tmp_path, "a.bin", "xdev.bin", "c.bin")
    (work / "db.sqlite").write_bytes(b"SQLite format 3\x00" + bytes(4080))
    asked, real = [], artifact_storage._FirstClones._ask
    monkeypatch.setattr(artifact_storage._FirstClones, "_ask",
                        lambda self, *pair: asked.append(pair[0].name) or real(self, *pair))
    with artifact_storage.private_clones() as first:
        cloned = [first(work / name, private / name) for name in ("a.bin", "db.sqlite", "xdev.bin", "c.bin")]
    assert cloned == [True, False, False, False] and asked == ["a.bin", "db.sqlite", "xdev.bin"]
    assert os.listdir(private) == ["a.bin"] and (private / "a.bin").read_bytes() == _BYTES
    assert _mode(private / "a.bin") == 0o600 and len(started) == 1 and started[0].returncode is not None


_LOST = r"""
import os, sys, time
source, clone = (bytes.fromhex(part.decode("ascii")) for part in sys.stdin.buffer.readline().split())
os.write(os.open(clone, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), b"partial")
"""


@posix
@pytest.mark.parametrize("lost", ["silent", "exits", "unstartable", "frozen"])
def test_a_lost_helper_is_ended_before_its_clone_is_removed_and_the_rest_of_the_capture_streams(
        tmp_path, monkeypatch, lost):
    """No answer within the bound (a helper writing into its clone that says nothing), an exit without one, a start
    that fails, or a frozen launcher, whose executable is no Python: the helper is killed and reaped first, then the
    clone it wrote is removed, and no later file asks or starts another."""
    from ouroboros import runtime_limits

    started = _linux(monkeypatch, **({"executable": str(tmp_path / "no-python")} if lost == "unstartable" else
                                     {"frozen": True} if lost == "frozen" else {}))
    monkeypatch.setattr(artifact_storage, "_CLONE_WORKER", _LOST + ("time.sleep(3600)\n" if lost == "silent" else ""))
    monkeypatch.setattr(runtime_limits, "ARTIFACT_CLONE_REPLY_SEC", 0.5)
    work, private = _folder(tmp_path, "a.bin", "b.bin")
    removed, real_unlink = [], pathlib.Path.unlink

    def unlink(path, missing_ok=False):
        if path.parent == private:
            removed.append((path.name, path.exists(), [process.poll() for process in started]))
        return real_unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(pathlib.Path, "unlink", unlink)
    with artifact_storage.private_clones() as first:
        cloned = [first(work / name, private / name) for name in ("a.bin", "b.bin")]
    wrote = lost in {"silent", "exits"}
    assert cloned == [False, False] and first.failed and first.process is None and len(started) == wrote
    [(name, existed, ends)] = removed
    assert (name, existed, len(ends)) == ("a.bin", wrote, wrote) and None not in ends  # ended, then removed
    assert os.listdir(private) == [] and (not wrote or started[0].returncode == (-9 if lost == "silent" else ends[0]))



_DEAF = "import time\ntime.sleep(3600)\n"  # a helper that never reads its input (still starting, or stopped)


@posix
def test_the_answer_bound_covers_a_request_longer_than_a_pipe_that_its_helper_never_reads(monkeypatch):
    """A request is written within its answer's bound: a source name near PATH_MAX doubles in hex past a Linux pipe
    cut to two pages, and a helper still starting or stopped reads none of it. Here a request longer than any pipe
    holds, to a helper that never reads, gives up at ``ARTIFACT_CLONE_REPLY_SEC`` instead of blocking in its write
    before the bound starts (a write still blocked after 10 s is freed by killing the helper, and the test fails)."""
    import threading

    from ouroboros import runtime_limits

    started = _linux(monkeypatch)
    monkeypatch.setattr(artifact_storage, "_CLONE_WORKER", _DEAF)
    monkeypatch.setattr(runtime_limits, "ARTIFACT_CLONE_REPLY_SEC", 0.5)
    first, name, outcome = artifact_storage._FirstClones(), pathlib.Path("/" + "x" * (1 << 19)), []

    def ask():
        try:
            outcome.append(first._ask(name, name))
        except BaseException as exc:
            outcome.append(exc)

    asker, began = threading.Thread(target=ask, daemon=True), time.monotonic()
    asker.start()
    asker.join(10)
    if asker.is_alive():
        started[0].kill()
        asker.join(10)
    took = time.monotonic() - began
    first.end()
    assert len(outcome) == 1 and isinstance(outcome[0], TimeoutError) and took < 5, (outcome, took)
    assert len(started) == 1 and started[0].returncode == -9
