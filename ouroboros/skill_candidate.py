"""Bind a staged replacement to the exact installed skill and to one private copy.

Only ordinary, explicitly selected folders are inputs. Nothing in a candidate
is installed at review time; the shared ledger records which replacement was
judged. Activation prepares new bytes and verifies that same host-owned fact.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tempfile
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from ouroboros.confined_files import confined_directory, relative_parts, same_store_object
from ouroboros.contracts.skill_manifest import SkillManifestError, canonical_skill_name, parse_skill_manifest_text
from ouroboros.contracts.skill_payload_policy import (
    SKILL_OWNER_STATE_FILENAMES, SKILL_PAYLOAD_BUCKETS, SKILL_PAYLOAD_CONTROL_DIRNAMES, SKILL_PAYLOAD_CONTROL_FILENAMES,
)
from ouroboros.skill_identity import is_per_install_note, manifest_declaration, release_digest_from_file_digests
from ouroboros.skill_install_record import SkillInstallError
from ouroboros.skill_loader import LoadedSkill, _MANIFEST_NAMES, _SKILL_DIR_CACHE_NAMES, compute_content_hash

CANDIDATE_ROOT_KIND = "skill_candidate"
CANDIDATE_CONTRACT = "skill_candidate/3"  # v2 bound the replacement's layout but not the installed base's
_SOURCE_ROOTS = ("active_workspace", "task_drive", "artifact_store", "user_files", "deliverables")
CANDIDATE_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["root", "path"],
    "properties": {"root": {"type": "string", "enum": list(_SOURCE_ROOTS)}, "path": {"type": "string"}},
    "description": "Local replacement package: explicit readable root and relative directory path.",
}
_MAX_ENTRIES = 2048
_MAX_BYTES = 32 * 1024 * 1024
_MAX_DEPTH = 32
_MAX_INSTALLED_ENTRIES = 32_768
_FORBIDDEN_NAMES = frozenset(name.casefold() for name in
                            _SKILL_DIR_CACHE_NAMES | SKILL_PAYLOAD_CONTROL_FILENAMES | SKILL_OWNER_STATE_FILENAMES)
_MANIFEST_CI_NAMES = frozenset(name.lower() for name in _MANIFEST_NAMES)


def _refuse(message, code="candidate_invalid"):
    return SkillInstallError(code, message)


def is_candidate_review(row: Any) -> bool:
    return bool(row and (row.get("subject") or {}).get("root_kind") == CANDIDATE_ROOT_KIND)


def _candidate_directory(binding):
    from ouroboros import work_domain

    base = binding.base_path
    # A managed workspace retains its work-domain spelling. Only the
    # administrator's mapping root may itself be followed, never that workspace.
    spelling = work_domain.work_spelling(base)
    anchor, prefix = work_domain._anchor(spelling) if spelling else (base, ())
    return confined_directory(anchor, (*prefix, *binding.target_path.relative_to(base).parts), search_ancestors=True)


def bind_candidate_source(ctx, candidate):
    """Ordinary file authority applies to the folder before any bytes are captured."""
    from ouroboros.contracts.task_constraint import normalize_task_constraint
    from ouroboros.presence_authority import presence_ceiling_from_context
    from ouroboros.tool_access import (
        _TOP_LEVEL_PRINCIPAL_PROFILES, active_tool_profile, build_resolved_resource_binding,
    )
    from ouroboros.tools.core_secret_paths import runtime_data_roots

    constraint = normalize_task_constraint(getattr(ctx, "task_constraint", None))
    if (active_tool_profile(ctx) not in _TOP_LEVEL_PRINCIPAL_PROFILES or presence_ceiling_from_context(ctx) is not None
            or (constraint and constraint.has_selected_skill)):
        raise _refuse("Candidate review and activation require an ordinary top-level task.", "candidate_access")
    if (not isinstance(candidate, dict) or set(candidate) != {"root", "path"}
            or not isinstance(candidate["root"], str) or candidate["root"] not in _SOURCE_ROOTS
            or not isinstance(candidate["path"], str)):
        raise _refuse("Select a candidate with an explicit ordinary root and a relative package path.")
    root, path = candidate["root"], candidate["path"]
    parts = relative_parts(path)
    if (not parts or path.startswith("~") or PureWindowsPath(path).drive or len(parts) > _MAX_DEPTH
            or any(part.casefold() in _FORBIDDEN_NAMES for part in parts)):
        raise _refuse("The staged package path must be relative, without aliases or parent traversals.")
    try:
        binding = build_resolved_resource_binding(ctx, root=root, operation="read", path=path, allow_virtual=False)
        if (binding.logical_base_path is not None and root != "user_files"
                or binding.target_path != binding.base_path.joinpath(*parts)):
            raise _refuse("The selected path must name a real package directory inside the explicit root.")
        if root not in {"task_drive", "artifact_store"} and any(
            binding.target_path.is_relative_to(data) or data.is_relative_to(binding.target_path)
            for data in runtime_data_roots(ctx)
        ):
            raise _refuse("Select staged files outside runtime data, or in this task's task_drive or artifact_store.")
        # Prove the path before an activation can recover. Preparation acquires it again for the capture.
        _source_guard(ctx, binding)(())
        with _candidate_directory(binding):
            pass
    except (ValueError, LookupError, OSError, RuntimeError) as exc:
        if isinstance(exc, SkillInstallError):
            raise
        raise _refuse(f"The selected staged folder cannot be read: {exc}", "candidate_access") from exc
    return binding


def _source_guard(ctx, binding):
    from ouroboros.protected_artifacts import block_reason_for_path
    from ouroboros.tools.core_file_tools import _runtime_data_read_check
    from ouroboros.payload_release_state import _store_position, read_release_state, require_file_available

    runtime_read = _runtime_data_read_check(ctx, root=binding.root)
    # One release read per capture (``state=``): this pass over one source shares it, and a separate
    # capture or recovery observes the releases freshly. A member outside the read's store re-reads
    # its own inside require_file_available; a failed shared read falls back to that same per-member path.
    releases = None
    if (position := _store_position(binding.target_path, anchor=binding.state_drive_root)) is not None:
        try:
            releases = read_release_state(*position[:2])
        except (OSError, ValueError):
            releases = None

    def check(relative):
        path = binding.target_path.joinpath(*relative)
        if reason := runtime_read(path):
            raise _refuse(reason, "candidate_access")
        for operation in ("read_bytes", "copy", "hash", "static_introspection"):
            if reason := block_reason_for_path(ctx, path, operation, binding):
                raise _refuse(reason, "candidate_access")
        require_file_available(path, anchor=binding.state_drive_root, state=releases)

    return check


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def _file_revision(info):
    return info.st_ino, info.st_dev, info.st_size, info.st_mode, info.st_mtime_ns, info.st_ctime_ns, info.st_nlink


def _native_kind(data):
    from ouroboros.skill_review_packs import executable_magic_kind

    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return executable_magic_kind(data, is_utf8_text=False)
    return executable_magic_kind(data, is_utf8_text=True)


def _capture(directory, target=None, *, check=None, reject_native=False, layout_only=False,
             recovery_caches=frozenset(), recovery_root_entries=frozenset()):
    """All files and directory entries, plus exact digests and executable bits.

    The same confined reader verifies a retained copy. Ordinary skill hashing
    omits caches; refuse them here so activation has no bytes outside the review.
    Layout-only verification still opens each regular file and checks its metadata;
    the activation caller separately verifies the loader's release digest.
    """
    entries, available = _MAX_ENTRIES, _MAX_BYTES
    files, layout = {}, {}

    def walk(source, parts):
        nonlocal entries, available
        before = source.revision()
        # These names were verified by the recovery caller. Keep one lookahead beyond the payload budget
        # even if every ignored name occurs, without having to enumerate an unbounded directory.
        ignored = recovery_caches if parts else recovery_caches | recovery_root_entries
        children = [(name, is_dir) for name, is_dir in source.entries(include_links=True, limit=entries + len(ignored) + 1)
                    if name not in ignored]
        if len(children) > entries or len(parts) >= _MAX_DEPTH and children:
            raise _refuse("The staged package exceeds the entry or directory-depth limit.", "candidate_too_large")
        entries -= len(children)
        # The confined raw reader can inspect a sibling's SQLite header while checking for a WAL index.
        # Admit the bounded directory's members before opening any of them.
        for name, _ in children:
            if name.casefold() in _FORBIDDEN_NAMES:
                raise _refuse(f"Staged packages may not include host, VCS or cache entries: {PurePosixPath(*parts, name).as_posix()!r}.")
            if check is not None:
                check((*parts, name))
        for name, is_dir in children:
            relative = (*parts, name)
            rel = PurePosixPath(*relative).as_posix()
            rel.encode("utf-8")  # the shared release digest must address this path exactly
            if is_dir:
                layout[rel] = "directory"
                if target is not None:
                    target.joinpath(*relative).mkdir()
                with source.child(name) as child:
                    walk(child, relative)
                continue
            handle, info = source.open_for_read(name)
            with handle:
                if info.st_nlink != 1:
                    raise _refuse(f"Staged packages may not include hard links: {rel!r}.")
                if info.st_size > available:
                    raise _refuse("The staged package exceeds 32 MiB.", "candidate_too_large")
                data = None if layout_only else handle.read(available + 1)
                if ((data is not None and len(data) != info.st_size)
                        or _file_revision(os.fstat(handle.fileno())) != _file_revision(info)):
                    raise _refuse(f"A staged file changed while being copied: {rel!r}.", "candidate_changed")
            available -= info.st_size
            layout[rel] = "executable" if os.name != "nt" and info.st_mode & stat.S_IXUSR else "file"
            if data is None:
                continue
            if reject_native and (kind := _native_kind(data)):
                raise _refuse(f"Activating {rel!r}, a loadable executable ({kind}), requires Cyber Pro.",
                              "candidate_native_executable")
            files[rel] = hashlib.sha256(data).digest()
            if target is not None:
                file = target.joinpath(*relative)
                with file.open("xb") as dst:
                    dst.write(data)
                file.chmod(0o755 if layout[rel] == "executable" else 0o644)
        if before != source.revision():
            raise _refuse("The staged directory entries changed during capture.", "candidate_changed")

    if check is not None:
        check(())
    walk(directory, ())
    return files, layout


def matches_candidate_layout(path, layout, *, recovery_caches, recovery_root_entries=frozenset()):
    """Check a returned copy's reviewed layout; the recovery caller verifies any added root entries."""
    if not layout:
        return False
    try:
        with confined_directory(path.parent, (path.name,)) as directory:
            _, entries = _capture(directory, layout_only=True, recovery_caches=recovery_caches,
                                  recovery_root_entries=recovery_root_entries)
            return _fingerprint(entries) == layout
    except (OSError, UnicodeError, ValueError, RuntimeError):
        return False  # an unreadable layout is not proven disposable


def _installed_layout(drive, path, bucket):
    """Fingerprint directories and POSIX owner-executable files alongside the existing Git-metadata check.

    The release digest covers the bytes. Never open a file here or apply staging limits to the installed
    package. Cache files and per-install notes contribute no layout, but keep the Git walk's scope.
    """
    left = _MAX_INSTALLED_ENTRIES
    layout = {}

    def walk(source, parts, include):
        nonlocal left
        children = source.entries(include_links=True, limit=left + 1)
        if len(children) > left or len(parts) >= _MAX_DEPTH and children:
            raise _refuse("Could not bound inspection for Git metadata in the installed payload.", "candidate_target_unproven")
        left -= len(children)
        for name, is_dir in children:
            if name.casefold() == ".git":
                raise _refuse("The installed package contains a Git working tree; leave its folder in place.", "candidate_target_git")
            relative = (*parts, name)
            included = include and name not in _SKILL_DIR_CACHE_NAMES and (bool(parts) or not is_per_install_note(name, bucket))
            if is_dir:
                if included:
                    layout["/".join(relative)] = "directory"
                if name not in SKILL_PAYLOAD_CONTROL_DIRNAMES:
                    with source.child(name) as child:
                        walk(child, relative, included)
            elif included and os.name != "nt":
                mode = os.stat(name, dir_fd=source.handle, follow_symlinks=False).st_mode
                if stat.S_ISREG(mode) and mode & stat.S_IXUSR:
                    layout["/".join(relative)] = "executable"

    try:
        with confined_directory(drive, path.relative_to(drive).parts) as directory:
            walk(directory, (), True)
    except (OSError, ValueError) as exc:
        raise _refuse(f"The installed package's layout could not be inspected: {exc}", "candidate_target_unproven") from exc
    return _fingerprint(layout)


@dataclass(frozen=True)
class PreparedCandidate:
    installed: LoadedSkill
    skill: LoadedSkill
    base_hash: str
    base_layout: str
    installation: str
    bucket: str
    drive: Path
    layout: str
    layout_entries: dict[str, str] = field(repr=False, compare=False)
    _stage_cleanup: ExitStack | None = field(default=None, repr=False, compare=False)

    @property
    def identity(self) -> dict:
        return {"contract": CANDIDATE_CONTRACT, "installation": self.installation,
                "base_layout": self.base_layout, "layout": self.layout}

    def handoff_stage(self) -> None:
        """The durable activation journal now owns cleanup, including when this stack unwinds."""
        if self._stage_cleanup is not None:
            self._stage_cleanup.pop_all()


def validate_candidate_target_name(name):
    from ouroboros.deployment_extensions import change_refusal

    if not isinstance(name, str) or name != canonical_skill_name(name) or name == "_unnamed":
        raise _refuse("Select the exact installed skill slug.")
    if reason := change_refusal(name, "update"):
        raise _refuse(reason, "candidate_target_unsupported")


def _require_candidate_policy(ctx, binding, *, write=False, recovery_paths=()):
    """The base hash and landing each cover a whole folder; inspect the policy's paths, not the folder's files."""
    from ouroboros.protected_artifacts import block_reason_for_path

    operations = ("read_bytes", "copy", "hash", "static_introspection")
    if write:
        operations += ("write", "delete")
    for path in (binding.target_path, *recovery_paths):
        for operation in operations:
            if reason := block_reason_for_path(ctx, path, operation, binding, subtree=True):
                raise _refuse(reason, "candidate_access")


def require_candidate_write(ctx, name, target, *, recovering_missing=False, recovery_paths=()):
    """Bind ordinary payload write authority to this path. Only a verified recovery journal can name a missing target."""
    from ouroboros.skill_payload_binding import resolve_skill_payload_base
    from ouroboros.tool_access import (
        _TOP_LEVEL_PRINCIPAL_PROFILES, ResolvedResourceBinding, active_tool_profile, canonical_data_root,
        decide_tool_access,
    )

    profile, drive = active_tool_profile(ctx), canonical_data_root(ctx)
    decision = decide_tool_access(profile=profile, root="skill_payload", operation="write")
    if not decision.allow:
        raise _refuse(decision.reason, "candidate_access")
    bucket = target.parent.name
    if bucket not in SKILL_PAYLOAD_BUCKETS or target != drive / "skills" / bucket / name:
        raise _refuse("The replacement target is outside this installation's supported payload buckets.",
                      "candidate_access")
    try:
        current, source, _ = resolve_skill_payload_base(
            ctx, drive_root=drive, profile=profile, top_level=profile in _TOP_LEVEL_PRINCIPAL_PROFILES,
            operation="write", location=bucket, skill_name=name, allow_missing=recovering_missing,
        )
    except (LookupError, OSError, ValueError, RuntimeError) as exc:
        raise _refuse(f"The replacement target cannot be written: {exc}", "candidate_access") from exc
    if current != target:
        raise _refuse("The installed skill target changed.", "candidate_changed")
    binding = ResolvedResourceBinding(profile=profile, root="skill_payload", operation="write", base_path=target,
                                      target_path=target, source=source, skill_name=name, state_drive_root=drive)
    # The landing parks the displaced folder under the bucket's ``.rollback``, and completion keeps it
    # as ``.rollback/<name>.previous``, replacing what already stands there (``keep_previous_payload``).
    # Enforce the same subtree policy on that actual backup before unloading, files inside included;
    # other names' retained folders beside it stay outside this replacement's footprint.
    _require_candidate_policy(ctx, binding, write=True,
                              recovery_paths=(*recovery_paths, target.parent / ".rollback" / f"{name}.previous"))


def _target(ctx, name, activating):
    from ouroboros.skill_grant_follow import installation_token
    from ouroboros.tool_access import build_resolved_resource_binding, load_bound_skill

    validate_candidate_target_name(name)
    binding = build_resolved_resource_binding(ctx, root="skill_payload", operation="review", path=".", skill_name=name)
    drive, target = binding.state_drive_root, binding.target_path
    bucket = target.parent.name
    canonical = drive / "skills" / bucket / name
    if bucket not in SKILL_PAYLOAD_BUCKETS or target != canonical:
        raise _refuse("Candidate replacement requires a local External, OuroborosHub or ClawHub installation.",
                      "candidate_target_unsupported")
    base_layout = ""  # activation checks it after privately capturing the replacement
    if activating:
        require_candidate_write(ctx, name, target)
    else:
        _require_candidate_policy(ctx, binding)
        base_layout = _installed_layout(drive, target, bucket)
    installed = load_bound_skill(binding)
    installation = installation_token(drive, name, target)
    if not installed or installed.load_error or not installed.content_hash or not installation:
        raise _refuse("The current installed payload and its installation identity could not be verified.",
                      "candidate_target_unproven")
    return installed, drive, bucket, installation, base_layout


def _manifest_disk_name(stage, files):
    """The one root manifest file the skill loader will read from the private stage.

    The loader probes ``SKILL.md`` first, then ``skill.json`` (``skill_loader`` and preflight
    order), and a case-insensitive stage resolves either probe to any spelling of that name.
    Exactly one manifest-shaped captured file keeps the package unambiguous, and the first
    probing hit must be that same file, so admission can never bind a manifest the runtime
    loader would not read (a ``skill.md`` beside a ``skill.json`` is ambiguous, not a
    ``skill.json`` package).
    """
    shaped = sorted(name for name in files if "/" not in name and name.lower() in _MANIFEST_CI_NAMES)
    if len(shaped) != 1:
        raise _refuse("The staged package must contain exactly one root SKILL.md or skill.json.")
    name = shaped[0]
    for probe in _MANIFEST_NAMES:  # loader order: SKILL.md wins over skill.json
        if (stage / probe).is_file():
            if probe.lower() != name.lower():
                raise _refuse("The staged copy and the skill loader do not identify the same manifest.",
                              "candidate_changed")
            return name
    raise _refuse("The staged package's manifest spelling is not one the skill loader will read.",
                  "candidate_invalid")


def _load_snapshot(stage, installed, drive, bucket, files):
    from ouroboros.skill_dependencies import auto_install_specs_for_skill, payload_declared_install_specs

    name = _manifest_disk_name(stage, files)
    manifest = parse_skill_manifest_text((stage / name).read_text(encoding="utf-8"))
    manifest.name = manifest.name or installed.name
    digest = release_digest_from_file_digests(files.items(), manifest_declaration(manifest), bucket=bucket)
    if compute_content_hash(stage, manifest_entry=manifest.entry, manifest_scripts=manifest.scripts,
                            manifest=manifest) != digest:
        raise _refuse("The staged copy and the skill loader do not identify the same bytes.", "candidate_changed")
    payload = LoadedSkill(installed.name, stage, manifest, digest, source=installed.source, location=bucket,
                          manifest_file=name)
    if bucket == "clawhub" and auto_install_specs_for_skill(drive, payload) != payload_declared_install_specs(payload):
        raise _refuse("The ClawHub install's saved auto dependencies differ from the reviewed candidate declaration.",
                      "candidate_dependencies_mismatch")
    return payload


@contextmanager
def prepare_candidate(ctx, name, candidate, *, activating=False, ordinary_only=False, _source_binding=None):
    """Privately capture fresh input; an activation owns a same-filesystem movable tree."""
    from ouroboros.tool_access import resource_root_path

    source = _source_binding or bind_candidate_source(ctx, candidate)
    reject_native = False
    if activating:
        from ouroboros.config import get_runtime_mode
        from ouroboros.consciousness_authority import effective_runtime_mode
        from ouroboros.runtime_mode_policy import mode_has_unrestricted_agency

        mode = effective_runtime_mode(get_runtime_mode(), getattr(ctx, "task_metadata", None))
        reject_native = ordinary_only or not mode_has_unrestricted_agency(mode)
    try:
        installed, drive, bucket, installation, base_layout = _target(ctx, name, activating)
        target = installed.skill_dir
        selected = source.target_path
        if (selected.is_relative_to(target) or target.is_relative_to(selected) or any(
                same_store_object(path, target) for path in (selected, *selected.parents))
                or any(same_store_object(path, selected) for path in target.parents)):
            raise _refuse("The staged package and installed payload must be separate directories.")
        home = drive / "state" if activating else resource_root_path(ctx, "task_drive")
        home.mkdir(parents=True, exist_ok=True)
        if activating and home.stat().st_dev != target.parent.stat().st_dev:
            raise _refuse("Activation requires a staging directory on the installed payload's filesystem.",
                          "candidate_stage_volume")
        folder = Path(tempfile.mkdtemp(prefix="skill-candidate-", dir=home))
    except SkillInstallError:
        raise
    except (LookupError, OSError, ValueError, RuntimeError) as exc:
        raise _refuse(f"The installed target or private stage could not be verified: {exc}",
                      "candidate_target_unproven") from exc
    with ExitStack() as cleanup:
        cleanup.callback(shutil.rmtree, folder, ignore_errors=True)
        stage = folder / bucket / name
        try:
            stage.mkdir(parents=True)
            with _candidate_directory(source) as directory:
                files, layout = _capture(directory, stage, check=_source_guard(ctx, source), reject_native=reject_native)
            payload = _load_snapshot(stage, installed, drive, bucket, files)
            if activating:  # check at handoff to the activation lane, after capturing the replacement
                base_layout = _installed_layout(drive, target, bucket)
        except SkillInstallError:
            raise
        except (OSError, UnicodeError, ValueError, RuntimeError, SkillManifestError) as exc:
            raise _refuse(f"The replacement package could not be captured: {exc}") from exc
        yield PreparedCandidate(installed, payload, installed.content_hash, base_layout, installation, bucket, drive,
                                _fingerprint(layout), layout, cleanup if activating else None)


def retain_candidate(prepared, root):
    """Keep the single checked review view in the existing review-checkout store."""
    from ouroboros.review_checking import _retained_view

    p = prepared
    name = "skill-candidate-" + _fingerprint([p.bucket, p.skill.name, p.skill.content_hash, p.layout])

    def accepts(view):
        with confined_directory(view.parent, (view.name,)) as directory:
            files, layout = _capture(directory)
        return (_fingerprint(layout) == p.layout and p.skill.content_hash == release_digest_from_file_digests(
            files.items(), manifest_declaration(p.skill.manifest), bucket=p.bucket))

    return _retained_view(p.skill.skill_dir, root, payload=True, name=name,
                          copy=shutil.copytree, accept=accepts)


def reviewed_candidate(ctx, prepared, review_reference):
    """Return exact, settled independent-review evidence; the caller still owns activation policy."""
    from ouroboros.review_ledger import ledger_root, load_record
    from ouroboros.skill_review import CANDIDATE_REVIEW_REFERENCE_SCHEMA, candidate_review_gap

    p = prepared
    ref = review_reference if isinstance(review_reference, dict) else {}
    record_id = ref.get("record_id")
    if (set(ref) - CANDIDATE_REVIEW_REFERENCE_SCHEMA["properties"].keys()
            or any(not isinstance(ref.get(key), str) or not ref[key]
                   for key in CANDIDATE_REVIEW_REFERENCE_SCHEMA["required"])
            or ("job_id" in ref and not isinstance(ref["job_id"], str))):
        raise _refuse("Use the record_id and exact content_hash returned by candidate review.", "candidate_review_mismatch")
    try:
        record = load_record(ledger_root(ctx), record_id)
    except (OSError, ValueError) as exc:
        raise _refuse("The candidate review record could not be read.", "candidate_review_unavailable") from exc
    subject = (record or {}).get("subject") or {}
    identity = subject.get("candidate")
    if (not record or record.get("surface") != "skill" or not is_candidate_review(record)
            or record.get("record_id") != record_id or subject.get("kind") != "skill"
            or subject.get("skill") != p.skill.name or subject.get("bucket") != p.bucket
            or subject.get("tree_sha") != ref["content_hash"] or subject.get("root") != str(p.installed.skill_dir)
            or not isinstance(identity, dict) or identity.get("contract") != CANDIDATE_CONTRACT):
        raise _refuse("The reference does not name a compatible candidate review for this installed target.",
                      "candidate_review_mismatch")
    if subject.get("tree_sha") != p.skill.content_hash or identity.get("layout") != p.layout:
        raise _refuse("The staged package changed after review; review the current staged files before activating.",
                      "candidate_changed")
    if (subject.get("base") != p.base_hash or identity.get("installation") != p.installation
            or identity.get("base_layout") != p.base_layout):
        raise _refuse("The installed payload or installation changed after review; review again against the current base.",
                      "candidate_installed_changed")
    code, reason = candidate_review_gap(record)
    if code:
        raise _refuse(reason, code)
    return record
