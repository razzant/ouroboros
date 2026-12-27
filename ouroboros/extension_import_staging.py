"""Staged import trees for in-process extensions, and when older ones leave.

Completed trees are addressed by reviewed content, the physical source folder
and runtime/dependency identity. Processes share the bytes and publish them under
one cross-process lock. A running generation removes none: a process that loaded
an earlier version may still import from its copy. The next start sets those aside
(``retire_extension_import_trees``). Under a deployment's execution domain a tree
is imported only once its files hash to the trusted digest
(``deployment_extensions.staged_verifier``): a cached tree that does not is
replaced by a fresh copy, which must pass too. Such trees are their own identity,
never one a generation without that check left behind.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pathlib
import shutil
import sys
import uuid
from contextlib import contextmanager
from typing import Optional

from ouroboros.extension_isolated_deps import is_skill_cache_path
from ouroboros.extension_registry_state import _extensions, _lifecycle_lock_for, _lock
from ouroboros.skill_loader import _SKILL_DIR_CACHE_NAMES, LoadedSkill
from ouroboros.utils import atomic_write_json

log = logging.getLogger(__name__)


def _plugin_entry_path(skill: LoadedSkill) -> Optional[pathlib.Path]:
    """Resolve manifest.entry inside the skill directory."""
    entry = str(skill.manifest.entry or "").strip()
    if not entry:
        return None
    candidate = (skill.skill_dir / entry).resolve()
    try:
        candidate.relative_to(skill.skill_dir.resolve())
    except ValueError:
        return None
    return candidate if candidate.is_file() else None


def _module_key(skill_name: str) -> str:
    digest = hashlib.sha1(str(skill_name or "").encode("utf-8", errors="replace")).hexdigest()[:16]
    return f"ouroboros._extensions.m_{digest}"


def _stage_extension_import_tree(
    skill: LoadedSkill,
    *,
    state_dir: pathlib.Path,
    entry_path: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Acquire a complete immutable import tree, copying only on a cache miss; under an execution domain only a
    tree that hashes to the trusted bytes (``staged_verifier``) is handed out."""
    from ouroboros.deployment_extensions import staged_verifier

    resolved_root = skill.skill_dir.resolve()
    relative_entry = entry_path.relative_to(resolved_root)
    identity = extension_import_identity(skill)
    import_root = state_dir / "__extension_imports" / identity
    verify = staged_verifier(skill)
    with extension_cache_lock(state_dir, "imports"):
        if not skill.skill_dir.is_dir():
            raise RuntimeError(f"extension {skill.name!r} payload was removed before import acquisition")
        complete = (import_root / "complete.json").is_file()
        if complete and verify is not None and not verify(import_root / "skill"):
            log.warning("Staged import of %s does not hash to its trusted bytes; staging it again", skill.name)
            complete = False
        if not complete:
            _copy_extension_tree(skill, import_root)
            if verify is not None and not verify(import_root / "skill"):
                shutil.rmtree(import_root, ignore_errors=True)
                raise RuntimeError(f"extension {skill.name!r} changed while it was staged: its copy does not hash to "
                                   "the bytes its administrator delivered, so nothing of it was imported")
    staged_entry = (import_root / "skill" / relative_entry).resolve()
    staged_entry.relative_to((import_root / "skill").resolve())
    return import_root, staged_entry


def extension_import_identity(skill: LoadedSkill) -> str:
    """The physical folder distinguishes staged replacements with identical bytes but different layout. The
    installer's fingerprint owns dependency changes. An execution domain also names its staged-byte check."""
    from ouroboros.deployment_policy import trusted_extensions
    from ouroboros.marketplace.isolated_deps import FINGERPRINT_FILENAME

    executable = pathlib.Path(sys.executable).resolve()
    st = executable.stat()
    source = skill.skill_dir.resolve()
    folder = source.stat()
    fingerprint = source / ".ouroboros_env" / FINGERPRINT_FILENAME
    try:
        deps = fingerprint.read_bytes()
    except FileNotFoundError:
        deps = b""
    runtime = hashlib.sha256(repr((
        str(executable), st.st_size, st.st_mtime_ns, sys.version,
        sys.prefix, sys.platform, str(source), folder.st_dev, folder.st_ino,
        getattr(folder, "st_birthtime_ns", getattr(folder, "st_birthtime", None)),
        *(("trusted_bytes_checked",) if trusted_extensions() is not None else ()),
    )).encode("utf-8") + deps).hexdigest()
    # Hash both complete identities into one leaf; spelling both adds 65 path
    # characters and can make an otherwise usable Windows import cwd invalid.
    identity = hashlib.sha256(f"{skill.content_hash}\0{runtime}".encode("utf-8")).hexdigest()
    return f"sha256-{identity}"


@contextmanager
def extension_cache_lock(state_dir: pathlib.Path, purpose: str):
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock

    # Keep the cache lock beside state so deleting a skill cannot replace its inode.
    path = (state_dir.parent / f".{state_dir.name}-extension-imports.lock"
            if purpose == "imports" else state_dir / f".extension-{purpose}.lock")
    fd = acquire_exclusive_file_lock(path, timeout_sec=30, owner_aware_stale=True)
    if fd is None:
        raise RuntimeError(f"extension {purpose} cache lock unavailable")
    try:
        yield
    finally:
        release_exclusive_file_lock(path, fd)


def _copy_extension_tree(skill: LoadedSkill, import_root: pathlib.Path) -> None:
    resolved_root = skill.skill_dir.resolve()
    for path in sorted(skill.skill_dir.rglob("*")):
        if is_skill_cache_path(path, resolved_root):
            continue
        if not path.is_symlink():
            continue
        try:
            resolved = path.resolve()
            resolved.relative_to(resolved_root)
        except Exception as exc:
            raise RuntimeError(
                f"extension {skill.name!r} contains a symlink that resolves outside the skill tree: {path}"
            ) from exc
    import_root.parent.mkdir(parents=True, exist_ok=True)
    temporary = import_root.parent / f"{os.getpid()}-{uuid.uuid4().hex}"
    try:
        shutil.copytree(skill.skill_dir, temporary / "skill",
                        ignore=shutil.ignore_patterns(*_SKILL_DIR_CACHE_NAMES))
        atomic_write_json(temporary / "complete.json", {
            "identity": import_root.name, "content_hash": skill.content_hash,
            "owner_pid": os.getpid(),  # an earlier body, after a rollback, loads no skill beside a copy without it
        })
        # An incomplete named tree is never published by this writer.
        if import_root.exists():
            shutil.rmtree(import_root)
        temporary.rename(import_root)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def declared_catalog_inputs(skill: LoadedSkill) -> dict | None:
    """The settings and environment keys a skill declares its registration reads, narrowing its catalog key.

    Without the declaration the key holds every value the host hands the catalog child (``catalog_identity``).
    Catalog settings are a fixed snapshot either way (ordinary dispatch reads current settings).
    """
    declaration = skill.manifest.raw_extra.get("catalog_inputs")
    if not isinstance(declaration, dict) or set(declaration) != {"settings", "environment"}:
        return None
    if any(not isinstance(keys, list) or any(not isinstance(k, str) or not k for k in keys)
           for keys in declaration.values()):
        return None
    return declaration


def catalog_identity(skill: LoadedSkill, settings: dict, environ: dict, grants: dict) -> str | None:
    """The source identity of one catalog dry run: the payload and its runtime, the executing host code, the
    grants, and the settings and environment the child receives (all of them, or the declared ones). ``None``
    when the host code has no identity (no executing-source baseline): such a process records and reuses nothing.
    What a registration reads past these inputs (its own files, the clock, the network) is not in the key: a worker
    publishes what the last load on the server produced (``catalog_extension_surfaces``)."""
    from ouroboros.preflight_receipts import capture_executing_source_baseline

    host = capture_executing_source_baseline()
    if not host:
        return None
    declaration = declared_catalog_inputs(skill) or {"settings": list(settings), "environment": list(environ)}
    inputs = {
        "runtime": extension_import_identity(skill),
        "host": host,
        "settings": {k: settings[k] for k in declaration["settings"] if k in settings},
        "environment": {k: environ[k] for k in declaration["environment"] if k in environ},
        "grants": grants,
    }
    # Values can be credentials: only their digest is durable, never the inputs.
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode("utf-8")).hexdigest()


def retire_extension_import_trees(drive_root: pathlib.Path) -> None:
    """A start's one clean-up, after the server loaded its skills and before a worker may start: every copy this
    server did not load moves to the custody trash, which the maintenance child deletes off the serving process.
    The marker files earlier bodies kept in a copy still in use go the same way. A copy that cannot move now (a
    folder in use on Windows) stays whole until the next start. Marks of who uses a copy do not work here: they multiply
    with every process and keep a copy forever once a process id is reused; so only a start clears copies."""
    root = pathlib.Path(drive_root)
    for tree in list((root / "state" / "skills").glob("*/__extension_imports/*")):
        name = tree.parent.parent.name
        try:
            with _lifecycle_lock_for(name):  # a load under way publishes its copy first
                with _lock:  # by the copy's own name: a folder can keep another spelling of the skill's
                    loaded = {bundle.runtime_identity for bundle in _extensions.values()}
                old = tree / "owners" if tree.name in loaded else tree
                if old.exists():
                    trash = root / "state" / "custody_trash" / f"skill-copy-{uuid.uuid4().hex[:12]}"
                    trash.parent.mkdir(parents=True, exist_ok=True)
                    old.replace(trash)
        except OSError:
            log.warning("An older staged copy of %s stays until the next start", name, exc_info=True)
