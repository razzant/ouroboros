"""Release authorized scratch without consuming its ownership proofs with its payload.

The caller owns the custody and nonce checks. Only observed children are removed; changed entries
abort this pass. A refusal after marker removal starts can leave an unverified shell. Keep it:
neither an empty directory nor new payload earns a replacement nonce.
"""
from __future__ import annotations

import contextlib
import json
import os
import pathlib
import shutil
import stat
from typing import Callable

from ouroboros import force_remove, work_domain
from ouroboros.confined_files import native_name, open_regular_file, read_confined_json
from ouroboros.test_environment import PREFLIGHT_OWNER_MARKER, RETENTION_MARKER, SCRATCH_CONTAINER_MARKER


def _check_container(path: pathlib.Path, initial: os.stat_result) -> None:
    seen = work_domain.lstat(path)
    if (not os.path.samestat(initial, seen) or not stat.S_ISDIR(seen.st_mode)
            or getattr(seen, "st_file_attributes", 0) & 0x400):
        raise OSError(f"session scratch changed during removal: {path}")


def _check_entry(path: pathlib.Path, observed: os.stat_result) -> os.stat_result:
    current = work_domain.lstat(path)
    if (not os.path.samestat(observed, current) or current.st_mode != observed.st_mode
            or current.st_mtime_ns != observed.st_mtime_ns or current.st_size != observed.st_size):
        raise OSError(f"session scratch entry changed during removal: {path}")
    return current


def _regular_marker(path: pathlib.Path) -> os.stat_result:
    info = work_domain.lstat(path)
    if not stat.S_ISREG(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
        raise OSError(f"not an ordinary scratch marker: {path}")
    return info


def preflight_sweep_proof(path: pathlib.Path, initial: os.stat_result) -> tuple[object, Callable[[], pathlib.Path]]:
    """Bind the existing sweeper's two marks to this pass. The owner JSON supplies the liveness/Git facts;
    the nonce file must be present, but the sweep does not issue a nonce or adopt a session record."""
    marks = {path / name: _regular_marker(path / name) for name in (PREFLIGHT_OWNER_MARKER, SCRATCH_CONTAINER_MARKER)}
    stream, _seen = open_regular_file(path, PREFLIGHT_OWNER_MARKER)
    with stream:
        owner = json.loads(stream.read().decode("utf-8"))

    def verify() -> pathlib.Path:
        _check_container(path, initial)
        for mark, observed in marks.items():
            _check_entry(mark, observed)
        return path

    verify()
    return owner, verify


def preflight_keep_binding(root: pathlib.Path, task_id: str | None) -> dict:
    """Record the caller's store, including for a proven taskless run; never mint an installation ID."""
    from ouroboros.install_identity import recorded_id

    root = root.resolve()
    binding: dict[str, str | None] = {"root": str(root), "task_id": task_id}
    if identity := recorded_id(root):
        binding["install_id"] = identity
    return binding


def bind_preflight_task(path: pathlib.Path, root: pathlib.Path, task_id: str) -> None:
    """Bind the same stamp the independent sweeper reads before publishing task scratch."""
    from ouroboros.utils import atomic_write_json

    stream, _seen = open_regular_file(path, PREFLIGHT_OWNER_MARKER)
    with stream:
        record = json.load(stream)
    if not isinstance(record, dict):
        raise ValueError("preflight owner marker is not a record")
    binding = preflight_keep_binding(root, task_id)
    if "task_keep" not in record:
        atomic_write_json(path / PREFLIGHT_OWNER_MARKER, {**record, "task_keep": binding})
    elif record["task_keep"] != binding:
        raise ValueError("preflight ownership already names another task")


class PreflightKeep:
    """Gate one removal in the caller's store. An unbound legacy stamp is not evidence of no task."""

    def __init__(self, root: pathlib.Path):
        self.root = root.resolve()
        self._legacy: dict[str, list[pathlib.Path]] | None = None

    def _legacy_notes(self, name: str) -> list[pathlib.Path]:
        from ouroboros.workspace_preflight import OPEN_SCRATCH_DIR, _plain_directory

        if self._legacy is None:
            found: dict[str, list[pathlib.Path]] = {}
            index = self.root / OPEN_SCRATCH_DIR
            if _plain_directory(index):
                for folder in index.iterdir():
                    info = folder.lstat()
                    if not stat.S_ISDIR(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                        continue
                    for note in folder.iterdir():
                        if note.name.startswith("obs-preflight-") and note.suffix == ".json":
                            found.setdefault(note.stem, []).append(note)
            self._legacy = found
        return self._legacy.get(name, [])

    def _legacy_task(self, path: pathlib.Path) -> str:
        from ouroboros.session_scratch import _recorded_scratch
        from ouroboros.task_results import validate_task_id
        from ouroboros.workspace_preflight import SESSION_SCRATCH_DIRNAME

        notes = self._legacy_notes(path.name)
        if len(notes) != 1:
            raise ValueError("legacy preflight has no unique scratch note")
        note = notes[0]
        task_id = validate_task_id(note.parent.name)
        locator = read_confined_json(self.root, note.relative_to(self.root).parts, strict=True)
        folder = pathlib.Path((locator or {})["owner"])
        if (folder.name != path.name or folder.parent.name != SESSION_SCRATCH_DIRNAME
                or folder.parent.parent.name != task_id or folder.parent.parent.parent.name != "task_drives"):
            raise ValueError("legacy preflight note names a different scratch owner")
        record = folder / "scratch.json"
        row = read_confined_json(self.root, record.relative_to(self.root).parts, strict=True)
        if row is None or _recorded_scratch(record, row) != path.resolve():
            raise ValueError("legacy scratch record does not prove ownership of this preflight")
        return task_id

    @contextlib.contextmanager
    def gate(self, path: pathlib.Path, owner: dict):
        from ouroboros.install_identity import check_store_root, recorded_id
        from ouroboros.launch_roots import same_location
        from ouroboros.owner_keep import gate
        from ouroboros.task_results import validate_task_id

        if "task_keep" not in owner:
            task_id = self._legacy_task(path)
        else:
            binding = owner["task_keep"]
            if not isinstance(binding, dict) or not isinstance(binding.get("root"), str):
                raise ValueError("preflight Keep binding is unreadable")
            recorded_root = pathlib.Path(binding["root"])
            if not recorded_root.is_absolute() or not same_location(recorded_root, self.root):
                raise ValueError("preflight Keep binding names a different store")
            if "install_id" in binding and (not binding["install_id"] or binding["install_id"] != recorded_id(self.root)):
                raise ValueError("preflight Keep binding belongs to a different installation")
            task_id = binding["task_id"]
            if task_id is None:
                check_store_root(self.root, write=False)  # no task gate to check install ownership
                yield ""
                return
            if not isinstance(task_id, str) or validate_task_id(task_id) != task_id:
                raise ValueError("preflight Keep binding names no exact task")
        with gate(self.root, task_id, timeout_sec=0) as held:
            yield held


def remove_nonce_container(path: pathlib.Path, marker: str, *, verify: Callable[[], pathlib.Path],
                           first: str = "") -> None:
    """Delete observed payload, then ownership marks, then the empty shell, never rmtree the shell.

    A preflight's outside owner stamp is proof for its independent sweeper, not cargo for trash.
    Live stat comparisons detect replacements in this pass, not ownership on a later pass.
    Managed writes use the work executor; only confined reads run in the service.
    """
    managed = work_domain.is_work(path)
    initial = work_domain.lstat(path)

    def checked() -> None:
        _check_container(path, initial)
        try:
            if verify() != path:
                raise OSError(f"session scratch path changed during removal: {path}")
        except ValueError as exc:
            raise OSError(f"session scratch identity changed during removal: {path}") from exc

    def names() -> set[str]:
        if managed:
            return {name for name, _kind in work_domain.entries(path)}
        with os.scandir(path) as entries:
            return {entry.name for entry in entries}

    def remove_entry(child: pathlib.Path, observed: os.stat_result) -> None:
        current = _check_entry(child, observed)
        directory = stat.S_ISDIR(current.st_mode)
        if managed:
            (work_domain.remove_tree if directory else work_domain.remove)(child)
        else:
            remove = os.unlink
            if directory:
                remove = os.rmdir if getattr(current, "st_file_attributes", 0) & 0x400 else shutil.rmtree
            force_remove.force_remove_child(child, remove=remove)
        if work_domain.lexists(child):
            raise OSError(f"session scratch removal incomplete: {child}")

    checked()
    found = names()
    if marker not in found or not all(native_name(name) for name in found):
        raise OSError(f"cannot verify session scratch contents: {path}")
    preflight = path.name.startswith("obs-preflight-")
    proofs = (PREFLIGHT_OWNER_MARKER, marker) if preflight and PREFLIGHT_OWNER_MARKER in found else (marker,)
    marks = {name: _regular_marker(path / name) for name in proofs}
    payload = sorted(found - marks.keys(), key=lambda name: (preflight and name == RETENTION_MARKER, name != first, name))
    children = [(path / name, work_domain.lstat(path / name)) for name in payload]
    for child, observed in children:
        checked()
        for name, info in marks.items():
            _check_entry(path / name, info)
        remove_entry(child, observed)

    checked()
    # Keep the nonce last so a refused owner-stamp unlink does not strand a recorded container.
    remaining = set(marks)
    for name, observed in marks.items():
        _check_container(path, initial)
        if names() != remaining:
            raise OSError(f"session scratch contents changed during removal: {path}")
        remove_entry(path / name, observed)
        remaining.remove(name)

    _check_container(path, initial)
    if managed:
        work_domain.remove_empty_dir(path)
    else:
        try:
            path.rmdir()
        except PermissionError:
            # Retry a transient refusal only for this same empty shell. No chmod
            # of the parent, recursive fallback or recreation of the spent marker.
            _check_container(path, initial)
            if names():
                raise
            path.rmdir()
