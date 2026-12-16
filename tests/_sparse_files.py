"""Physical allocation witness for sparse copies on real POSIX filesystems."""

from pathlib import Path
from tempfile import TemporaryDirectory


def native_allocation(directory, size, extents):
    """Same volume, same nonzero ranges: an all-hole probe cannot detect APFS gap allocation."""
    with TemporaryDirectory(dir=directory) as scratch:
        reference = Path(scratch) / "seek-reference"
        with reference.open("xb") as handle:
            for offset, data in extents:
                handle.seek(offset)
                handle.write(data)
            handle.truncate(size)
        return reference.stat().st_blocks * 512  # closing can change delayed allocation


def assert_sparse_like_native(path, size, extents, *, divisor=8):
    info = path.stat()
    allocated = info.st_blocks * 512
    native = native_allocation(path.parent, size, extents)
    assert info.st_size == size
    if native < size // divisor:
        assert allocated < size // divisor, (path.name, allocated, native, size)
    else:
        print(f"{path.name}: native seek/write did not meet the sparse target ({native}/{size} bytes)")
        assert allocated <= native, (path.name, allocated, native, size)
