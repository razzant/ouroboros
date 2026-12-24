"""Install, update, and uninstall ClawHub skills in the data plane.

The synchronous pipeline keeps registry lookup, download, staging, adaptation,
atomic landing, review, dependency install, and provenance as separate helpers
so routes can move work across ``asyncio.to_thread`` boundaries.
"""

from __future__ import annotations

import json
import logging
import os
import pathlib
import re
import shutil
import stat
import uuid
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, Dict, List, Optional, Tuple

from ouroboros.force_remove import force_rmtree
from ouroboros.marketplace.adapter import AdapterResult, adapt_openclaw_skill
from ouroboros.marketplace.clawhub import (
    ClawHubArchive,
    ClawHubClientError,
    ClawHubSkillSummary,
    download as _registry_download,
    info as _registry_info,
    may_be_same_skill,
    skill_name,
)
from ouroboros.marketplace.fetcher import (
    FetchError,
    StagedSkill,
    land_staged_tree,
    stage as _stage_archive,
)
from ouroboros.marketplace.install_specs import install_specs_hash
from ouroboros.marketplace.isolated_deps import DEPS_STATE_FILENAME, read_deps_state
from ouroboros.marketplace.provenance import (
    delete_provenance,
    read_provenance,
    write_provenance,
)
from ouroboros.skill_review_status import skill_review_gate
from ouroboros.utils import atomic_write_json, read_json_dict

log = logging.getLogger(__name__)


def _load_clawhub_payload(skill_dir: pathlib.Path, drive_root: pathlib.Path):
    """Load this registry target, with the source tag normally supplied by discovery."""
    from ouroboros.skill_loader import load_skill
    skill = load_skill(skill_dir, drive_root)
    if skill is not None:
        skill.source = skill.location = "clawhub"
    return skill


def _registry_refusal(exc: ClawHubClientError, step: str) -> Dict[str, Any]:
    """A registry error as ``InstallResult`` fields: ``error_status`` keeps a missing slug's 404 and a rate limit's 429
    for the gateway (0: the route's own default), and a name several authors publish is a 409 that lists them."""
    from ouroboros.marketplace.clawhub import ClawHubAuthorNeeded, ClawHubNotFoundError, ClawHubRateLimitError

    if isinstance(exc, ClawHubAuthorNeeded):
        return {"error": str(exc), "error_code": "author_needed", "error_status": 409}
    status = 404 if isinstance(exc, ClawHubNotFoundError) else 429 if isinstance(exc, ClawHubRateLimitError) else 0
    return {"error": f"{step} failed: {exc}", "error_status": status}


@dataclass
class InstallResult:
    """Outcome of ``install_skill``."""

    ok: bool
    sanitized_name: str
    target_dir: Optional[pathlib.Path] = None
    summary: Optional[ClawHubSkillSummary] = None
    archive: Optional[ClawHubArchive] = None
    staged: Optional[StagedSkill] = None
    adapter: Optional[AdapterResult] = None
    review_status: str = ""
    review_findings: List[Dict[str, Any]] = field(default_factory=list)
    review_error: str = ""
    deps_status: str = ""
    deps_error: str = ""
    deps_fingerprint: Dict[str, Any] = field(default_factory=dict)
    error: str = ""
    # Upstream HTTP status to surface (404/429); 0 means the gateway uses its
    # default for a failed install (400). Preserves registry semantics end-to-end.
    error_status: int = 0
    provenance: Dict[str, Any] = field(default_factory=dict)
    error_code: str = ""
    candidate: Dict[str, str] = field(default_factory=dict)
    pending_update: Optional[Dict[str, Any]] = None  # the update a landing kept ({} for none), for its settlement


@dataclass
class UninstallResult:
    ok: bool
    sanitized_name: str
    error: str = ""
    code: str = ""  # e.g. ``still_connected`` or ``activation_unsettled``


@dataclass
class PayloadRollbackSnapshot:
    """Rollback handle for payload, its environment, and affected lifecycle state."""

    drive_root: pathlib.Path
    skill_name: str
    target_dir: pathlib.Path
    backup_dir: Optional[pathlib.Path] = None
    state_provenance: Optional[Dict[str, Any]] = None
    lifecycle_state: Dict[str, Optional[bytes]] = field(default_factory=dict)
    payload_restored: bool = False
    # The installation the secret form's own keys in that ``grants.json`` were granted for (``skill_grant_follow``).
    prior_form_installation: str = ""


# Only state that install/review/dependency reconciliation may replace. Owner
# enable/disable intent and append-only history are never rolled back.
LIFECYCLE_SNAPSHOT_FILENAMES = (
    "review.json", "review_job.json", "deps.json", "grants.json", "accepted_rebuttals.json", "install.json",
)


def owns_payload_directory(path: pathlib.Path, identity: os.stat_result) -> bool:
    current = path.lstat()
    return bool(identity.st_ino and stat.S_ISDIR(current.st_mode) and os.path.samestat(identity, current))


def publish_new_builtin_directory(staged: pathlib.Path, target: pathlib.Path) -> None:
    """Publish without displacing another folder, including POSIX volumes without exclusive rename."""
    from ouroboros.platform_file_rename import UNAVAILABLE_ERRNOS, rename_exclusive

    try:
        rename_exclusive(staged, target)
        return
    except OSError as exc:
        if os.name == "nt" or exc.errno not in UNAVAILABLE_ERRNOS:
            raise
    target.mkdir()  # an existing empty directory is not this call's claim
    claim = target.lstat()
    try:
        if not owns_payload_directory(target, claim):
            raise FileExistsError(f"The claim for {target.name} changed before publication.")
        staged.rename(target)  # the kernel also refuses a claim that gained content
    except OSError:
        try:
            if owns_payload_directory(target, claim):
                target.rmdir()  # never removes content from a claim someone began using
        except FileNotFoundError:
            pass
        except OSError:
            log.warning("Could not release the publication claim for %s; it was left in place", target, exc_info=True)
        raise


def snapshot_lifecycle_state(drive_root: pathlib.Path, skill_name: str, *, strict: bool = False) -> Dict[str, Optional[bytes]]:
    from ouroboros.skill_loader import skill_state_dir, skill_state_dir_path

    state_dir = (skill_state_dir_path if strict else skill_state_dir)(drive_root, skill_name)
    saved = {}
    for name in LIFECYCLE_SNAPSHOT_FILENAMES:
        path = state_dir / name
        if strict:
            try:
                path.lstat()
            except FileNotFoundError:
                saved[name] = None
            else:
                saved[name] = path.read_bytes()  # a present record that cannot be read cannot be rolled back
        else:
            saved[name] = path.read_bytes() if path.is_file() else None
    return saved


def restore_lifecycle_state(drive_root: pathlib.Path, skill_name: str, snapshot: Dict[str, Optional[bytes]]) -> List[str]:
    """Byte-restore affected state, reporting each failure independently."""
    from ouroboros.skill_loader import skill_state_dir

    errors: List[str] = []
    state_dir = skill_state_dir(drive_root, skill_name)
    for filename, blob in snapshot.items():
        path = state_dir / filename
        try:
            if blob is None:
                path.unlink(missing_ok=True)
            else:
                tmp = path.with_name(path.name + ".restore.tmp")
                tmp.write_bytes(blob)
                tmp.replace(path)
        except OSError as exc:
            log.error("rollback could not restore %s for %s", filename, skill_name, exc_info=True)
            errors.append(f"state:{filename}: {type(exc).__name__}: {exc}")
    return errors


def snapshot_payload_state(
    drive_root: pathlib.Path,
    skill_name: str,
    target_dir: pathlib.Path,
    *,
    include_state_provenance: bool = False,
) -> PayloadRollbackSnapshot:
    """Copy current live payload/state so a failed install/update can restore it.

    Links are copied as links, never through them: an environment's interpreter link may dangle
    after the app moved, and a link target is not payload, so it is not frozen either (an
    absolute link into the live tree reads it from this copy and from ``.previous``). The
    dependency owner re-points a restored environment (``isolated_deps``). A failed copy is
    removed before the error propagates, so an incomplete copy never becomes a rollback source.
    Native Windows is unverified: a link there needs the symlink privilege (else the copy
    fails), and CPython copies a junction as a directory."""

    drive_root = pathlib.Path(drive_root)
    target_dir = pathlib.Path(target_dir)
    lifecycle_state = snapshot_lifecycle_state(drive_root, skill_name)
    prior_form_installation = ""
    if b'"form"' in (lifecycle_state.get("grants.json") or b""):
        from ouroboros.skill_grant_follow import installation_token

        prior_form_installation = installation_token(drive_root, skill_name, target_dir)
    backup_dir: Optional[pathlib.Path] = None
    if target_dir.exists():
        rollback_root = target_dir.parent / ".rollback"
        rollback_root.mkdir(parents=True, exist_ok=True)
        backup_dir = rollback_root / f"{target_dir.name}.{uuid.uuid4().hex}"
        try:
            shutil.copytree(target_dir, backup_dir, symlinks=True)
        except BaseException:
            force_rmtree(backup_dir)
            if backup_dir.exists():
                log.error("Incomplete rollback copy of %s remains at %s", skill_name, backup_dir)
            raise
    return PayloadRollbackSnapshot(
        drive_root=drive_root,
        skill_name=skill_name,
        target_dir=target_dir,
        backup_dir=backup_dir,
        state_provenance=read_provenance(drive_root, skill_name) if include_state_provenance else None,
        lifecycle_state=lifecycle_state,
        prior_form_installation=prior_form_installation,
    )


def _deps_state_path(drive_root: pathlib.Path, skill_name: str) -> pathlib.Path:
    from ouroboros.skill_loader import skill_state_dir

    return skill_state_dir(drive_root, skill_name) / DEPS_STATE_FILENAME


def _write_deps_state(drive_root: pathlib.Path, skill_name: str, state: Dict[str, Any]) -> None:
    if not state:
        return
    atomic_write_json(_deps_state_path(drive_root, skill_name), state, trailing_newline=True)


def _same_registry(first: Any, second: Any) -> bool:
    """Two registry addresses ('' or ``None`` is the configured default) name one origin: the base URL the client
    resolves both to, or, when either cannot be resolved, the same address."""
    from ouroboros.skill_sources import effective_registry_url

    one, two = effective_registry_url(first), effective_registry_url(second)
    if one and two:
        return one == two
    return str(first or "").strip().rstrip("/") == str(second or "").strip().rstrip("/")


def _pinned_registry_origin(previous: Dict[str, Any], provenance: Optional[Dict[str, Any]]) -> Optional[str]:
    """The registry a copy's bytes came from: the one its real installer recorded in provenance, else its install
    record's source url; ``''`` when neither names one, ``None`` when they name different registries (the record's
    address is then a later setting, not where these bytes came from)."""
    recorded = str((provenance or {}).get("registry_url") or "").strip()
    hinted = str((previous.get("source") or {}).get("url") or "").strip()
    if recorded and hinted and not _same_registry(recorded, hinted):
        return None
    return recorded or hinted


def _archive_sha_disagrees(sha256: Any, *reports: Dict[str, Any]) -> bool:
    """A retained report (payload sidecar, provenance) records an archive SHA-256 other than ``sha256``; a report
    recording none is compatible."""
    return any(r.get("sha256") and str(r["sha256"]) != str(sha256 or "") for r in reports)


def _valid_existing_clawhub_provenance(
    drive_root: pathlib.Path,
    skill_name: str,
    target_dir: pathlib.Path,
    *,
    slug: str,
    route_url: Optional[str] = None,
    release: Optional[tuple] = None,
) -> Optional[Dict[str, Any]]:
    sidecar = read_json_dict(pathlib.Path(target_dir) / ".clawhub.json") or {}
    durable = read_provenance(drive_root, skill_name) or {}
    if (
        str(sidecar.get("source") or "") != "clawhub"
        or str(sidecar.get("slug") or "") != str(slug or "")
        or str(sidecar.get("sanitized_name") or "") != skill_name
    ):
        return None
    if (
        str(durable.get("source") or "") != "clawhub"
        or str(durable.get("slug") or "") != str(slug or "")
        or str(durable.get("sanitized_name") or "") != skill_name
    ):
        return None
    # The same copy is identified by its recorded origin too: a provenance naming a different registry
    # is a same-slug lookalike, not this install. An absent recorded origin (legacy) is truly unknown and
    # keeps the ordinary slug compatibility; it is never claimed to match a known source. An ordinary
    # default-registry install passes route_url=None; the effective route is the configured default then.
    recorded = str(durable.get("registry_url") or "").strip()
    if recorded and not _same_registry(recorded, route_url):
        return None
    if release is not None:
        # Claiming it as this install (``release``: the selected version, archive and digest) needs exactly that
        # release from this registry on record; a copy recording less or other is not shown to be this one.
        version, sha256, digest = release
        if not recorded or str(durable.get("version") or "") != str(version or "") or (
                _archive_sha_disagrees(sha256, sidecar, durable)):
            return None
        from ouroboros.skill_install_record import read_install_record

        if digest and ((read_install_record(drive_root, skill_name) or {}).get("release") or {}).get("digest") != digest:
            return None
    return durable


def _has_repairable_clawhub_partial(drive_root: pathlib.Path, skill_name: str, target_dir: pathlib.Path, *,
                                    slug: str = "", route_url: Optional[str] = None, version: str = "",
                                    sha256: str = "", digest: str = "") -> bool:
    """An interrupted copy a retry of this offer repairs in place: it holds a partial install's traces, and nothing
    it records names another offer — its sidecar and provenance name this slug, local name and version where they
    record one, a recorded registry is this route's, and no install record names another entry or release."""
    target = pathlib.Path(target_dir)
    if not ((_deps_state_path(drive_root, skill_name)).is_file() or (target / ".ouroboros_env").exists()
            or (target / ".clawhub.json").is_file()):
        return False
    from ouroboros.skill_install_record import read_install_record, update_backup_path
    from ouroboros.skill_identity import is_release_digest

    record = read_install_record(drive_root, skill_name) or {}
    if record.get("pending_update") or update_backup_path(drive_root, skill_name).exists():
        return False  # a kept update and its edits are its settlement's, never a partial install's to repair
    durable = read_provenance(drive_root, skill_name) or {}
    wanted = {"source": "clawhub", "slug": slug, "sanitized_name": skill_name, "version": version}
    sidecar = read_json_dict(target / ".clawhub.json") or {}
    if is_release_digest(sidecar.get("local_replacement_digest")):
        return False  # candidate activation retained the source identity; missing packages do not make it a partial download
    for marks in (sidecar, durable):
        if any(str(marks.get(key) or "") not in ("", str(value or "")) for key, value in wanted.items()):
            return False
    origin = _pinned_registry_origin(record, durable)
    if origin is None or (origin and not _same_registry(origin, route_url)):
        return False
    # Known release evidence must agree too: a recorded archive hash or payload digest that differs from the
    # selected one names other bytes; absent evidence stays compatible.
    release = record.get("release") or {}
    if (sha256 and _archive_sha_disagrees(sha256, sidecar, durable)) or (
            digest and release.get("digest") and str(release["digest"]) != str(digest)):
        return False
    return not record or (str(record.get("entry") or slug) == slug
                          and str(release.get("version") or version) == version)


def restore_payload_state(snapshot: PayloadRollbackSnapshot, *, restore_state_provenance: bool = False) -> None:
    """Restore or remove the live payload plus deps/provenance after a failed transaction."""

    target_dir = pathlib.Path(snapshot.target_dir)
    if not snapshot.payload_restored:
        if snapshot.backup_dir is not None and not snapshot.backup_dir.is_dir():
            raise OSError(f"rollback payload is missing: {snapshot.backup_dir}")
        if target_dir.exists():
            shutil.rmtree(target_dir)
        if snapshot.backup_dir is not None:
            target_dir.parent.mkdir(parents=True, exist_ok=True)
            snapshot.backup_dir.rename(target_dir)
        # A later state-write failure must never make a retry delete this tree.
        snapshot.payload_restored = True
    errors = restore_lifecycle_state(snapshot.drive_root, snapshot.skill_name, snapshot.lifecycle_state)
    if errors:
        raise OSError("; ".join(errors))
    if restore_state_provenance:
        if snapshot.state_provenance is None:
            delete_provenance(snapshot.drive_root, snapshot.skill_name)
        else:
            write_provenance(snapshot.drive_root, snapshot.skill_name, snapshot.state_provenance)
    if snapshot.prior_form_installation:  # the restored copy is a new folder: the restored form grant follows it
        from ouroboros.skill_grant_follow import rebind_restored_form_grant

        rebind_restored_form_grant(snapshot.drive_root, snapshot.skill_name, target_dir,
                                   snapshot.prior_form_installation)


def discard_payload_snapshot(snapshot: PayloadRollbackSnapshot) -> None:
    """Drop rollback copies after a successful marketplace transaction."""

    if snapshot.backup_dir is not None:
        shutil.rmtree(snapshot.backup_dir, ignore_errors=True)


def _clawhub_skills_root(drive_root: pathlib.Path) -> pathlib.Path:
    """Return the ClawHub skills bucket, creating the canonical layout."""
    try:
        from ouroboros.config import ensure_data_skills_dir
        ensure_data_skills_dir(pathlib.Path(drive_root))
    except ImportError:
        pass
    target = pathlib.Path(drive_root) / "skills" / "clawhub"
    target.mkdir(parents=True, exist_ok=True)
    return target


def _land_staged_into_data_plane(
    staged: StagedSkill,
    target_dir: pathlib.Path,
    *,
    overwrite: bool,
) -> None:
    """Atomically land staged content, preserving the old tree until success."""
    target_dir = pathlib.Path(target_dir)
    if target_dir.exists():
        if not overwrite:
            raise RuntimeError(
                f"Target {target_dir} already exists — use overwrite=True to replace"
            )
    land_staged_tree(staged.staging_dir, target_dir, replacement_suffix=f"replaced-{staged.sha256[:8]}")


class _MarketplaceReviewCtx:
    """Minimal ToolContext-compatible carrier for headless auto-review."""

    def __init__(self, drive_root: pathlib.Path, repo_dir: pathlib.Path) -> None:
        self.drive_root: pathlib.Path = pathlib.Path(drive_root)
        self.repo_dir: pathlib.Path = pathlib.Path(repo_dir)
        self.task_id: Any = "marketplace_install"
        self.task_lifecycle_bound = False
        self.current_chat_id: Any = 0
        self.pending_events: List[Any] = []
        self.emit_progress_fn = lambda _msg: None
        self.event_queue = None  # no task queue: other review events stay on pending_events
        self.server_usage_bus = True  # its llm_usage rows reach the server bus (review_helpers)
        self.messages: List[Any] = []

    def repo_path(self, rel: str) -> pathlib.Path:
        return (self.repo_dir / rel).resolve()

    def drive_path(self, rel: str) -> pathlib.Path:
        return (self.drive_root / rel).resolve()

    def drive_logs(self) -> pathlib.Path:
        target = self.drive_root / "logs"
        target.mkdir(parents=True, exist_ok=True)
        return target


def _run_skill_review(
    drive_root: pathlib.Path,
    repo_dir: pathlib.Path,
    skill_name: str,
) -> tuple[str, List[Dict[str, Any]], str]:
    """Run ``review_skill``; missing review code leaves install pending."""
    try:
        from ouroboros.skill_review import review_skill as _review_skill_impl
    except ImportError as exc:
        return "pending", [], f"review pipeline unavailable: {exc}"

    try:
        outcome = _review_skill_impl(
            _MarketplaceReviewCtx(drive_root, repo_dir), skill_name
        )
    except Exception as exc:
        log.exception("review_skill raised during marketplace install")
        return "pending", [], f"review_skill raised: {type(exc).__name__}: {exc}"
    return (
        str(outcome.status or "pending"),
        list(outcome.findings or []),
        str(outcome.error or ""),
    )


def dedupe_marketplace_skill_name(
    drive_root: pathlib.Path,
    target_root: pathlib.Path,
    base_name: str,
    *,
    slug: str,
    asked: str = "",
) -> str:
    """Return a skill identity that does not collide with another skill.

    Skill identity is the directory basename and every bucket shares
    ``data/state/skills/<name>/``; a cross-bucket basename clash (e.g. clawhub
    ``weather`` vs native ``weather``) makes BOTH skills fail to load. A copy of
    this registry skill (its record names ``slug``, ``<author>/<name>``, or the bare
    name that was ``asked`` for) keeps the folder it has; a skill of another bucket,
    another author's of this name, or one whose author was never recorded, is dodged
    by appending ``-<author>`` (then a numeric tail) until the identity is free.
    """
    from ouroboros.skill_install_record import read_install_record
    from ouroboros.skill_loader import _sanitize_skill_name, _skill_location_inventory

    try:
        bucket_root = target_root.resolve()
    except OSError:
        bucket_root = target_root
    this = {slug.lower(), asked.strip().lower()} - {""}
    taken: set[str] = set()
    for skill in _skill_location_inventory(drive_root):
        try:
            in_bucket = skill.skill_dir.resolve().parent == bucket_root
        except OSError:
            in_bucket = False
        entry = str((read_install_record(drive_root, skill.name) or {}).get("entry") or
                    (read_provenance(drive_root, skill.name) or {}).get("slug") or "") if in_bucket else ""
        if entry.lower() in this:
            return skill.name
        if entry or not in_bucket:  # an interrupted copy of our bucket records no entry: the landing judges it
            taken.add(skill.name)
    if base_name not in taken:
        return base_name
    suffix = slug.rpartition("/")[0] or "clawhub"
    candidates = [f"{base_name}-{suffix}"] + [f"{base_name}-{suffix}-{i}" for i in range(2, 50)]
    for candidate in candidates:
        sanitized = _sanitize_skill_name(candidate)
        if sanitized != base_name and sanitized not in taken:
            return sanitized
    return base_name


def _rewrite_staged_identity(staging_dir: pathlib.Path, new_name: str) -> Optional[str]:
    """After a collision/override rename, make the staged payload self-consistent:
    set the ``SKILL.md`` frontmatter ``name`` and the ``.clawhub.json`` sidecar
    ``sanitized_name`` to the final landed name so the directory, sidecar, and
    manifest all agree. Runtime identity is still the directory basename; this
    only keeps the informational sidecar/manifest from describing a stale name.

    Returns the recomputed ``translated_manifest_sha256`` of the rewritten
    ``SKILL.md`` (or ``None`` if it was not rewritten) so the caller can keep the
    durable provenance digest in sync with the landed file."""
    new_hash: Optional[str] = None
    skill_md = staging_dir / "SKILL.md"
    try:
        if skill_md.is_file():
            text = skill_md.read_text(encoding="utf-8")
            m = re.match(r"^(---\n)(.*?\n)(---\n)(.*)$", text, re.DOTALL)
            if m:
                front = re.sub(r"(?m)^name:.*$", f"name: {new_name}", m.group(2), count=1)
                new_text = m.group(1) + front + m.group(3) + m.group(4)
                skill_md.write_text(new_text, encoding="utf-8")
                import hashlib
                new_hash = hashlib.sha256(new_text.encode("utf-8", errors="replace")).hexdigest()
    except Exception:
        log.debug("Failed to rewrite staged SKILL.md name for %s", new_name, exc_info=True)
    side = staging_dir / ".clawhub.json"
    try:
        if side.is_file():
            data = json.loads(side.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data["sanitized_name"] = new_name
                if new_hash:
                    # Keep the audit digest matching the rewritten SKILL.md.
                    data["translated_manifest_sha256"] = new_hash
                side.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    except Exception:
        log.debug("Failed to rewrite staged .clawhub.json for %s", new_name, exc_info=True)
    return new_hash


def _resolve_install_target(drive_root: pathlib.Path, staged: StagedSkill, adapter: AdapterResult,
                            name_override: Optional[str], *, slug: str, asked: str) -> pathlib.Path:
    """Choose the landed name and align the staged manifest and provenance with it."""
    target_root = _clawhub_skills_root(drive_root)
    from ouroboros.skill_loader import _sanitize_skill_name
    # Decide the FINAL landed identity before landing. An update pins the existing
    # directory via name_override so a re-install never drifts to a new dir
    # when an earlier collision is gone. A fresh install dodges another skill of
    # that name (identity is the directory basename; a clash would break both).
    original_name = adapter.sanitized_name
    if name_override:
        final_name = _sanitize_skill_name(name_override) or original_name
    else:
        final_name = dedupe_marketplace_skill_name(drive_root, target_root, original_name, slug=slug, asked=asked)
    if final_name != original_name:
        adapter.sanitized_name = final_name
        adapter.target_dirname = final_name
        # Keep the landed payload self-consistent with the renamed directory.
        new_manifest_hash = _rewrite_staged_identity(staged.staging_dir, final_name)
        if isinstance(adapter.provenance, dict):
            adapter.provenance["sanitized_name"] = final_name
            if new_manifest_hash:
                adapter.provenance["translated_manifest_sha256"] = new_manifest_hash
    return target_root / adapter.target_dirname


def _landing_refusal(drive_root: pathlib.Path, name: str, target_dir: pathlib.Path, *,
                     require_empty: bool = False) -> Optional[Dict[str, Any]]:
    """Why a ClawHub landing of ``name`` at ``target_dir`` must not happen, as ``fail`` arguments: another
    location's package of that name, or a deployment's required package it would replace or shadow."""
    from ouroboros.deployment_extensions import install_refusal
    from ouroboros.skill_loader import _skill_location_conflict_error

    if require_empty and (target_dir.exists() or target_dir.is_symlink()):
        return {"error": f"The folder for {name} is already taken.", "error_code": "name_taken", "error_status": 409}
    identity_error = _skill_location_conflict_error(drive_root, name=name, location="clawhub", target_dir=target_dir)
    if identity_error:
        return {"error": identity_error}
    if managed := install_refusal(drive_root, name):
        return {"error": managed, "error_code": "managed_by_deployment", "error_status": 403}
    return None


def _report_progress(callback: Optional[Callable[[str], None]], failure_message: str, stage: str) -> None:
    """Report a stage without letting the progress observer interrupt the lifecycle."""
    if callback is not None:
        try:
            callback(stage)
        except Exception:
            log.debug(failure_message, exc_info=True)


def install_skill(
    drive_root: pathlib.Path,
    repo_dir: pathlib.Path,
    *,
    slug: str,
    version: Optional[str] = None,
    auto_review: bool = True,
    overwrite: bool = False,
    progress_callback: Optional[Callable[[str], None]] = None,
    target_name_override: str = "",
    install_record: Optional[Dict[str, Any]] = None,
    retain_update: bool = False,
    expected_digest: str = "",
    registry_url: Optional[str] = None,
) -> InstallResult:
    """Install one skill; ``overwrite=True`` is required for replacement.

    ``target_name_override`` pins the landed directory name (used by updates so a
    re-install stays in its existing directory instead of re-deriving via dedupe).
    ``install_record`` carries the source fields of the install record written after
    landing; without it the ClawHub source row of the current list supplies them.
    ``registry_url`` is the route-supplied registry origin (a source row's ``url``): every
    metadata and archive fetch below uses it, so it stays consistent with the search that
    offered the item; absent, the configured default registry is used as before.

    ``progress_callback`` receives worker-thread stage labels for the UI and
    must stay cheap/non-throwing.
    """

    _progress = partial(_report_progress, progress_callback, "install_skill progress callback raised")
    fail = lambda error, sanitized_name="", **kwargs: InstallResult(ok=False, sanitized_name=sanitized_name, error=error, **kwargs)

    _progress("Resolving registry…")

    cleaned_slug = (slug or "").strip()
    if not cleaned_slug:
        return fail("slug must be non-empty")

    route_url = str(registry_url or "").strip() or None
    if (install_record or {}).get("starter_reset_id"):
        from ouroboros.skill_sources import effective_registry_url

        route_url = effective_registry_url(route_url)
        if not route_url:
            return fail("The selected registry origin could not be resolved.")
    requested_version = (version or "").strip()

    try:
        summary = _registry_info(cleaned_slug, registry_url=route_url)
    except ClawHubClientError as exc:
        return fail(**_registry_refusal(exc, "Registry lookup"))
    if "/" in summary.slug:
        cleaned_slug = summary.slug  # with its author: what the records keep and every later request asks for

    if summary.is_plugin:
        return fail(
            "Package is an OpenClaw Node/TypeScript plugin and cannot be installed via the Ouroboros marketplace. Skills only.",
            summary=summary,
        )

    target_version = requested_version or summary.latest_version
    if not target_version:
        return fail("Registry returned no version metadata; cannot resolve install target.", summary=summary)

    _progress(f"Downloading v{target_version}…")
    try:
        archive = _registry_download(cleaned_slug, version=target_version, registry_url=route_url)
    except ClawHubClientError as exc:
        return fail(summary=summary, **_registry_refusal(exc, "Download"))

    try:
        # archive.sha256 is a local recomputation check, not a MITM anchor.
        # Stage under the target bucket so the final move is same-FS atomic.
        staging_root = _clawhub_skills_root(drive_root) / ".staging"
        staged = _stage_archive(
            archive.content,
            slug=cleaned_slug,
            version=target_version,
            expected_sha256=archive.sha256,
            staging_root=staging_root,
        )
    except FetchError as exc:
        return fail(f"Archive validation failed: {exc}", summary=summary, archive=archive)

    _progress("Adapting manifest…")
    try:
        adapter_result = adapt_openclaw_skill(
            staged.staging_dir,
            slug=cleaned_slug,
            version=target_version,
            sha256=archive.sha256,
            is_plugin=staged.has_plugin_manifest,
        )
    except Exception as exc:
        staged.cleanup()
        log.exception("adapter raised during install")
        return fail(f"Adapter raised: {type(exc).__name__}: {exc}", summary=summary, archive=archive, staged=staged)

    package = {"summary": summary, "archive": archive, "staged": staged, "adapter": adapter_result}

    def reject_package(error: str, **kwargs: Any) -> InstallResult:
        staged.cleanup()
        return fail(error, sanitized_name=adapter_result.sanitized_name, **package, **kwargs)

    if not adapter_result.ok:
        return reject_package("Adapter rejected the package: " + "; ".join(adapter_result.blockers))

    _progress("Landing into data plane…")
    target_dir = _resolve_install_target(drive_root, staged, adapter_result, target_name_override, slug=cleaned_slug, asked=slug)
    starter = bool((install_record or {}).get("starter_reset_id"))
    if refusal := _landing_refusal(drive_root, adapter_result.sanitized_name, target_dir, require_empty=starter):
        return reject_package(**refusal)
    from ouroboros.skill_install_record import (
        ACTIVATION_UNSETTLED, activation_pending, keep_previous_payload, restore_update_snapshot,
        retain_update_snapshot, update_backup_path,
    )
    from ouroboros.skill_sources import source_key
    from ouroboros.skill_uninstall_state import starter_folder_uninstall_code

    landing_source = install_record.get("source") if starter else None
    needs_activation_settlement = activation_pending(drive_root, adapter_result.sanitized_name)
    if needs_activation_settlement and (not overwrite or starter):
        return reject_package(ACTIVATION_UNSETTLED, error_code="activation_unsettled", error_status=409)
    if starter and (code := starter_folder_uninstall_code(
            drive_root, target_dir.parent.name, target_dir.name, str(install_record["starter_reset_id"]),
            source_key(landing_source) if isinstance(landing_source, dict) else None, entry=cleaned_slug)):
        reason = ("The removed copy's registry is unknown. To install this skill, use Extensions › Skills."
                  if code == "uninstall_source_unknown" else "The owner uninstalled this skill; setup will skip it.")
        return reject_package(reason, error_code=code, error_status=409)
    auto_specs = list((adapter_result.provenance.get("install_specs") or {}).get("auto") or [])
    repair_partial_existing = False
    if not starter and target_dir.exists() and not overwrite and auto_specs:
        deps_state = read_deps_state(drive_root, adapter_result.sanitized_name, target_dir)
        existing_provenance = _valid_existing_clawhub_provenance(
            drive_root, adapter_result.sanitized_name, target_dir, slug=cleaned_slug, route_url=route_url,
            release=(target_version, archive.sha256, expected_digest))
        if (
            str(deps_state.get("status") or "") == "installed"
            and str(deps_state.get("specs_hash") or "") == install_specs_hash(auto_specs)
            and existing_provenance is not None
        ):
            from ouroboros.skill_dependencies import ensure_skill_dependencies
            status, error = ensure_skill_dependencies(drive_root, _load_clawhub_payload(target_dir, drive_root), progress=_progress)
            _progress("Already installed with current packages…" if status == "installed" else "Package setup incomplete")
            staged.cleanup()
            return InstallResult(
                ok=status == "installed", error=error,
                sanitized_name=adapter_result.sanitized_name,
                target_dir=target_dir,
                **package,
                review_status="",
                deps_status=status,
                deps_fingerprint=deps_state,
                provenance=existing_provenance,
            )
        # Neither claimed nor repairable (another slug, registry or release holds it): the landing declines as
        # for any occupied folder, and the copy stays as it is.
        repair_partial_existing = _has_repairable_clawhub_partial(
            drive_root, adapter_result.sanitized_name, target_dir, slug=cleaned_slug, route_url=route_url,
            version=target_version, sha256=archive.sha256, digest=expected_digest)

    landed_record: Dict[str, Any] = {}
    rollback_snapshot = None
    # Persist provenance before review so reviewers can cross-check origin.
    provenance = _registry_install_provenance(adapter_result, summary, route_url, cleaned_slug, target_version)
    def restore() -> None:
        if landed_record.get("pending_update"):
            restore_update_snapshot(drive_root, adapter_result.sanitized_name, "landing_failed")
        elif rollback_snapshot is not None:
            restore_payload_state(rollback_snapshot, restore_state_provenance=True)

    try:
        landed_record = _registry_install_record(drive_root, adapter_result.sanitized_name, staged.staging_dir,
                                                 slug=cleaned_slug, version=target_version, record=install_record,
                                                 route_url=route_url)
        if expected_digest and landed_record["release"]["digest"] != expected_digest:
            return reject_package("ClawHub now offers different bytes; look at the release again.",
                                  error_code="candidate_changed", error_status=409, candidate=landed_record["release"])
        if needs_activation_settlement or (overwrite and not retain_update and not starter and update_backup_path(
                drive_root, adapter_result.sanitized_name).exists()):
            if refused := _replacement_refusal(drive_root, adapter_result.sanitized_name):
                staged.cleanup()
                return refused
        if needs_activation_settlement and (refusal := _landing_refusal(
                drive_root, adapter_result.sanitized_name, target_dir)):
            return reject_package(**refusal)
        if not starter and target_dir.exists() and not (overwrite or repair_partial_existing):
            # Decline an occupied folder before taking a snapshot that could touch its files or state.
            return reject_package(f"Could not land skill into data plane: Target {target_dir} already exists — use "
                                  "overwrite=True to replace")
        rollback_snapshot = snapshot_payload_state(drive_root, adapter_result.sanitized_name, target_dir,
                                                   include_state_provenance=True)
        if starter:
            try:
                _publish_starter_folder(drive_root, staged.staging_dir, target_dir, landed_record, provenance)
            except OSError as exc:
                discard_payload_snapshot(rollback_snapshot)
                rollback_snapshot = None  # exclusive publication failed; the current target belongs to someone else
                if not isinstance(exc, FileExistsError):
                    raise
                return reject_package(f"The folder for {adapter_result.sanitized_name} is already taken.",
                                      error_code="name_taken", error_status=409)
        else:
            if retain_update:
                retain_update_snapshot(rollback_snapshot, landed_record)
            _land_staged_into_data_plane(staged, target_dir, overwrite=overwrite or repair_partial_existing)
    except Exception as exc:
        restore()
        staged.cleanup()
        log.exception("Failed to land staged skill into data plane")
        return fail(
            f"Could not land skill into data plane: {exc}",
            sanitized_name=adapter_result.sanitized_name,
            **package,
        )
    # Do not repoint staged.staging_dir to target_dir: cleanup() rmtrees it.
    if failed := _record_landed(drive_root, adapter_result.sanitized_name, target_dir, provenance, landed_record,
                                starter=starter):
        staged.cleanup()
        if failed in _STARTER_HELD:  # a starter's published folder is never rolled back (its journal stays)
            return fail(_STARTER_HELD[failed], sanitized_name=adapter_result.sanitized_name, error_code=failed, **package)
        restore()
        return fail(failed, sanitized_name=adapter_result.sanitized_name, **package)

    # Seed grants.json for core settings so the owner-grant bridge has one file.
    try:
        from ouroboros.skill_loader import (
            requested_core_setting_keys,
            save_skill_grants,
        )
        # Load the payload that just landed. Global discovery would also load
        # unrelated same-name checkouts and create their lifecycle state.
        installed_skill = _load_clawhub_payload(target_dir, drive_root)
        if installed_skill is not None:
            requested = requested_core_setting_keys(
                list(installed_skill.manifest.env_from_settings or [])
            )
            if requested:
                save_skill_grants(
                    drive_root,
                    installed_skill.name,
                    granted_keys=[],
                    content_hash=installed_skill.content_hash,
                    requested_keys=requested,
                )
    except Exception:
        log.debug("requires.config -> grants.json bootstrap failed", exc_info=True)

    review_status = "pending"
    review_findings: List[Dict[str, Any]] = []
    review_error = ""
    deps_status = "not_required"
    deps_error = ""
    deps_fingerprint: Dict[str, Any] = {}
    if auto_review:
        _progress("Running security review…")
        review_status, review_findings, review_error = _run_skill_review(
            drive_root, repo_dir, adapter_result.sanitized_name
        )
    # The review lent the lane: a later landing's packages, provenance, retention and rollback are not this one's.
    own = not auto_review or _still_landed(drive_root, adapter_result.sanitized_name, landed_record)
    if auto_specs:
        # Deferred review/acceptance owns package preparation when auto_review=False.
        # After a review attempt, the dependency owner gates current bytes; its admission
        # includes qualified Advisory acceptance and Cyber authority despite review errors.
        deps_status = "pending_review"
        if auto_review and own:
            deps_status, deps_error, deps_fingerprint = _packages_after_review(
                drive_root, adapter_result.sanitized_name, target_dir, landed_record, provenance, restore, _progress)
    if deps_status != "failed" and not landed_record.get("pending_update"):
        if retain_update and own:
            keep_previous_payload(rollback_snapshot.backup_dir, adapter_result.sanitized_name)
        else:
            discard_payload_snapshot(rollback_snapshot)
    _progress("Done")

    return InstallResult(
        ok=deps_status != "failed",
        sanitized_name=adapter_result.sanitized_name,
        target_dir=target_dir,
        **package,
        review_status=review_status,
        review_findings=review_findings,
        review_error=review_error,
        deps_status=deps_status,
        deps_error=deps_error,
        deps_fingerprint=deps_fingerprint,
        error=deps_error if deps_status == "failed" else "",
        provenance=provenance,
        pending_update=landed_record.get("pending_update") or {},
    )


_STARTER_HELD = {
    "landing_pending": "The provenance and record of the landed skill will be written on the next try.",
    "name_taken": "The folder for the landed skill changed before its record; it was left unchanged.",
}


def _publish_starter_folder(drive_root: pathlib.Path, staging_dir: pathlib.Path, target_dir: pathlib.Path,
                            record: Dict[str, Any], provenance: Dict[str, Any]) -> None:
    """A starter's exclusive publication: the resolved folder, its provenance and its record are one recoverable
    publication, so a stop after the rename leaves a journal that lets only this choice's retry finish exactly
    this folder. Raises the rename's error (``FileExistsError`` for a taken folder) with no journal left."""
    from ouroboros.platform_file_rename import rename_exclusive
    from ouroboros.skill_install_record import drop_starter_publication, journal_starter_publication

    journal_starter_publication(drive_root, staging_dir, target_dir, record, provenance=provenance)
    try:
        rename_exclusive(staging_dir, target_dir)
    except OSError:
        drop_starter_publication(drive_root, target_dir)
        raise


def _record_landed(drive_root: pathlib.Path, name: str, target_dir: pathlib.Path, provenance: Dict[str, Any],
                   record: Dict[str, Any], *, starter: bool) -> str:
    """Write a landed folder's provenance, then its install record: "" when the record landed, "landing_pending"
    for a starter whose journal lets its retry write them, "name_taken" for a starter whose published folder is no
    longer its own right before either write (``own_publication``: nothing is written or rolled back), else why the
    record failed."""
    from ouroboros.skill_install_record import drop_starter_publication, own_publication, write_install_record

    if starter and not own_publication(drive_root, target_dir, record):
        return "name_taken"
    try:
        write_provenance(drive_root, name, provenance)
    except Exception:
        if starter:
            return "landing_pending"
        log.warning("Failed to persist provenance for %s", name, exc_info=True)
    if starter and not own_publication(drive_root, target_dir, record):
        return "name_taken"
    try:
        record["installed_at"] = write_install_record(drive_root, name, record)["installed_at"]  # names this landing
    except Exception as exc:
        return "landing_pending" if starter else f"Could not record the install of the landed skill: {exc}"
    if starter:
        drop_starter_publication(drive_root, target_dir)
    return ""


def _still_landed(drive_root: pathlib.Path, name: str, landed: Dict[str, Any]) -> bool:
    """Whether the record still names this landing (source, release, time) and the update it kept: equal empty
    update markers alone do not make a later landing this one's."""
    from ouroboros.skill_install_record import landing_of, read_install_record

    installed = read_install_record(drive_root, name) or {}
    return bool(installed) and landing_of(installed) == landing_of(landed) and (
        installed.get("pending_update") == landed.get("pending_update"))


def _packages_after_review(drive_root: pathlib.Path, name: str, target_dir: pathlib.Path, landed: Dict[str, Any],
                           provenance: Dict[str, Any], restore: Callable[[], None],
                           progress: Callable[[str], None]) -> Tuple[str, str, Dict[str, Any]]:
    """Packages for the files this landing's review saw, unless its kept update sets them aside; a failure ends
    that update (a separately admitted repair stays) or rolls the landing back. (status, error, fingerprint)."""
    from ouroboros.skill_dependencies import ensure_skill_dependencies
    from ouroboros.skill_install_record import pending_files_set_aside, settle_pending_update

    reviewed = _load_clawhub_payload(target_dir, drive_root)
    if reviewed is None or reviewed.load_error or pending_files_set_aside(drive_root, name, reviewed):
        return "pending_review", "", {}
    status, error = ensure_skill_dependencies(drive_root, reviewed, progress=progress)
    if status == "installed":
        provenance["dependency_fingerprint"] = fingerprint = read_deps_state(drive_root, name)
        write_provenance(drive_root, name, provenance)
        return status, error, fingerprint
    if status == "failed":
        log.error("isolated dependency install failed for %s: %s", name, error)
        if landed.get("pending_update"):  # its settlement keeps a separately admitted repair
            settle_pending_update(drive_root, name, landing_failed=True, expected_update=landed["pending_update"])
        else:
            restore()
    return ("pending_review" if status == "not_admitted" else status), error, {}


def _replacement_refusal(drive_root: pathlib.Path, name: str) -> Optional[InstallResult]:
    """Project the shared replacement door's refusal onto marketplace's result type."""
    from ouroboros.skill_install_record import SkillInstallError, settle_before_replacement

    try:
        settle_before_replacement(drive_root, name)
    except SkillInstallError as exc:
        return InstallResult(False, name, error=str(exc), error_code=exc.code, error_status=exc.status)
    return None


def _registry_install_provenance(adapter_result: AdapterResult, summary: ClawHubSkillSummary,
                                 route_url: Optional[str], cleaned_slug: str, target_version: str) -> Dict[str, Any]:
    """Combine adapted payload facts with metadata from the registry already read."""
    from ouroboros.config import get_clawhub_registry_url
    from ouroboros.skill_sources import effective_registry_url

    provenance = dict(adapter_result.provenance)
    provenance.update({
        "registry_url": effective_registry_url(route_url) or get_clawhub_registry_url(),
        "version": target_version,
        "homepage": summary.homepage,
        "license": summary.license,
        "primary_env": summary.primary_env,
    })
    # The registry's name for people from the info read above (it falls back to the slug): a search name of the
    # installed copy, never its identity or an approval; a failed landing restores the previous record whole.
    display = str(summary.display_name or "").strip()
    if display and display not in {cleaned_slug, skill_name(cleaned_slug)}:
        provenance["display_name"] = display
    return provenance


def _registry_install_record(drive_root: pathlib.Path, name: str, target_dir: pathlib.Path, *,
                             slug: str, version: str, record: Optional[Dict[str, Any]],
                             route_url: Optional[str] = None) -> Dict[str, Any]:
    """The install record of a registry install: the adapted payload is the release."""
    from ouroboros.skill_source_catalog import tree_release_digest

    fields = dict(record or {})
    if not fields:
        from ouroboros.skill_sources import effective_registry_url, load_sources

        # Only a configured registry row that names the registry actually used lends its identity and trust;
        # otherwise the record names that actual origin with the ordinary review basis.
        row = next((r for r in load_sources() if r["kind"] == "registry" and _same_registry(r.get("url"), route_url)),
                   None)
        if row is None:
            row = {"id": "clawhub", "kind": "registry", "name": "ClawHub", "trust": "review"}
        # The registry actually used is recorded by its resolved URL, also for a matching row that names none.
        used = effective_registry_url(route_url)
        fields = {"source": {key: row[key] for key in ("id", "kind", "name", "url") if row.get(key)},
                  "basis": row["trust"], "official": False, "installed_by": "owner", "turn_on_when_ready": False}
        if used:
            fields["source"]["url"] = used
    digest = tree_release_digest(target_dir, bucket="clawhub")  # its sidecar is a note of that bucket
    fields.update(entry=slug, release={"version": version, "digest": digest}, base_digest=digest)
    fields.pop("installed_at", None)
    return fields


def uninstall_skill(
    drive_root: pathlib.Path,
    *,
    sanitized_name: str,
) -> UninstallResult:
    """Remove a ClawHub skill payload/provenance while keeping durable state.

    Path traversal is blocked by sanitize round-trip, root containment, and a
    required ``.clawhub.json`` sidecar proving marketplace ownership.
    """
    from ouroboros.deployment_extensions import change_refusal
    from ouroboros.skill_install_record import ACTIVATION_UNSETTLED, activation_pending
    from ouroboros.skill_loader import _sanitize_skill_name

    if managed := change_refusal(sanitized_name, "uninstall"):  # before the unload and the removal
        return UninstallResult(False, sanitized_name, managed)
    cleaned = (sanitized_name or "").strip()
    if (
        not cleaned
        or cleaned in {".", ".."}
        or "/" in cleaned
        or "\\" in cleaned
        or "\x00" in cleaned
        or _sanitize_skill_name(cleaned) != cleaned
    ):
        return UninstallResult(
            False,
            sanitized_name,
            "invalid sanitized_name — must round-trip through _sanitize_skill_name and contain no path separators",
        )

    if activation_pending(drive_root, cleaned):
        return UninstallResult(False, sanitized_name, ACTIVATION_UNSETTLED, "activation_unsettled")
    root = _clawhub_skills_root(drive_root).resolve()
    target = (root / cleaned).resolve()
    try:
        target.relative_to(root)
    except ValueError:
        return UninstallResult(False, sanitized_name, f"target escapes clawhub root: {target}")
    if target == root:
        return UninstallResult(False, sanitized_name, "refusing to delete the clawhub bucket root")

    if not target.is_dir():
        return UninstallResult(False, sanitized_name, f"Not found: {target}")

    # Do not remove folders the marketplace pipeline did not install.
    if not (target / ".clawhub.json").is_file():
        return UninstallResult(
            False,
            sanitized_name,
            f"refusing to remove {cleaned!r}: no .clawhub.json sidecar (not a marketplace-installed skill)",
        )

    from ouroboros.skill_starter import withdraw_before_uninstall
    from ouroboros.skill_uninstall_state import (
        connected_refusal, connections_held, reconcile_after_aborted_change, removed_identity, still_connected,
        write_uninstall_tombstone,
    )

    if places := still_connected(drive_root, cleaned):  # before anything changes, as every person's removal asks
        return UninstallResult(False, sanitized_name, connected_refusal(places, "uninstall"), "still_connected")
    # A Reset's choice of this folder is withdrawn durably before any file goes; the uninstall mark below, the sweep's
    # authority, waits for the removal.
    removed = removed_identity(drive_root, cleaned, target, "clawhub")
    starter_scope = withdraw_before_uninstall(drive_root, cleaned, removed)
    if starter_scope is None:
        return UninstallResult(False, sanitized_name, f"{cleaned} was not removed: the setup's choice of it could not "
                                                      "be withdrawn first. Try again.")
    # Unload in-process extensions before deleting their source tree.
    try:
        from ouroboros.extension_loader import unload_extension
        unload_extension(cleaned)
    except Exception:  # pragma: no cover — defensive
        log.debug("extension unload pre-uninstall failed for %s", cleaned, exc_info=True)
    try:
        with connections_held(drive_root, cleaned) as places:  # the last look, after the unload and never across it
            if not places:
                shutil.rmtree(target)
    except OSError as exc:
        return UninstallResult(False, sanitized_name, f"Failed to remove {target}: {exc}")
    if places:  # a setup still running at the first look ended since: the skill stays, and is loaded again
        reconcile_after_aborted_change(drive_root, cleaned)  # only now: loading may take the lock that just went
        return UninstallResult(False, sanitized_name, connected_refusal(places, "uninstall"), "still_connected")
    try:
        from ouroboros.skill_loader import skill_state_dir
        (skill_state_dir(drive_root, cleaned) / DEPS_STATE_FILENAME).unlink(missing_ok=True)
    except Exception:
        log.debug("failed to clear deps state for %s", cleaned, exc_info=True)
    delete_provenance(drive_root, cleaned)
    from ouroboros.skill_install_record import clear_install_record, discard_update_snapshot

    discard_update_snapshot(drive_root, cleaned)
    clear_install_record(drive_root, cleaned)
    # CPL4-C11: mark payload-gone so the startup sweep clears the rest of the
    # owner state (grants preserved as owner authority).
    write_uninstall_tombstone(drive_root, cleaned, source="clawhub", removed=removed,
                              bucket="clawhub", starter_scope=starter_scope)
    return UninstallResult(True, cleaned)


def update_skill(
    drive_root: pathlib.Path,
    repo_dir: pathlib.Path,
    *,
    sanitized_name: str,
    version: Optional[str] = None,
    progress_callback: Optional[Callable[[str], None]] = None,
    auto_review: bool = True,
    acceptance_options: Optional[Dict[str, Any]] = None,
    expected_digest: str = "",
    registry_url: Optional[str] = None,
    author: str = "",
    expected_source_key: str = "",
) -> InstallResult:
    """Reinstall by resolving the original slug from persisted provenance.

    The install record keeps its source fields; the new release and the source's current trust
    replace the old ones. ``auto_review=False`` leaves the review to the caller. ``registry_url``
    (the record's source ``url``) is passed to the reinstall as its registry origin. ``author`` is
    whose skill a copy installed before authors were recorded follows from now on."""
    from ouroboros.deployment_extensions import change_refusal
    from ouroboros.skill_install_record import (
        activation_pending, install_basis_fields, read_install_record, settle_pending_update,
    )
    from ouroboros.skill_loader import _skill_location_conflict_error

    if managed := change_refusal(sanitized_name, "update"):  # before any download, snapshot or landing
        return InstallResult(False, sanitized_name, error=managed, error_code="managed_by_deployment", error_status=403)
    if activation_pending(drive_root, sanitized_name) and (refused := _replacement_refusal(drive_root, sanitized_name)):
        return refused  # only then read the installed provenance the interrupted landing may have replaced
    expected_target = _clawhub_skills_root(drive_root) / sanitized_name
    if identity_error := _skill_location_conflict_error(
        drive_root,
        name=sanitized_name,
        location="clawhub",
        target_dir=expected_target,
    ):
        return InstallResult(
            False,
            sanitized_name,
            error=identity_error,
        )
    record = read_provenance(drive_root, sanitized_name)

    _progress = partial(_report_progress, progress_callback, "update_skill progress callback raised")

    if not record:
        return InstallResult(
            False,
            sanitized_name,
            error=f"No clawhub.json provenance for {sanitized_name!r} — this skill was not installed via the marketplace.",
        )
    slug = str(record.get("slug") or "").strip()
    if not slug:
        return InstallResult(False, sanitized_name, error="provenance is missing slug")
    if author := str(author or "").strip().removeprefix("@"):  # alone, as <author>/<name>, or as the catalog's id
        wanted = "/".join(author.split("/")[-2:]) if "/" in author else f"{author}/{skill_name(slug)}"
        if not may_be_same_skill(slug, wanted):
            return InstallResult(False, sanitized_name, error_code="another_author", error_status=409, error=(
                f"{sanitized_name} was installed as {slug} and updates from there; install {wanted} beside it."))
        slug = slug if "/" in slug else wanted
    from ouroboros.extension_registry_state import _lifecycle_lock_for, realtime_load_refusal

    if refused := _replacement_refusal(drive_root, sanitized_name):
        return refused

    previous = read_install_record(drive_root, sanitized_name) or {}
    pinned = _pinned_registry_origin(previous, record)
    if pinned is None or (pinned and registry_url and not _same_registry(pinned, registry_url)):
        # A copy updates from the registry its bytes came from; records naming another one are not followed.
        return InstallResult(False, sanitized_name, error_status=409, error="This skill's records name different "
                             "registries, so it is not updated from either; reinstall it from the one you want.")
    registry_url = pinned or registry_url or None
    from ouroboros.skill_sources import source_key

    origin = source_key({"kind": "registry", "url": registry_url})
    if expected_source_key and expected_source_key != origin:
        return InstallResult(False, sanitized_name, error_code="another_registry", error_status=409, error=(
            f"{sanitized_name} came from another registry than this offer and updates from there; install the offered one beside it."))
    carried = {key: previous[key] for key in ("source", "official", "installed_by", "turn_on_when_ready",
                                               "reason", "task_id") if key in previous}
    if carried.get("source"):
        from ouroboros.skill_sources import load_sources

        # The trust is that of the registry these files come from. Its id in the settings may have passed to another one,
        # and one that is not listed any more has none: what the last release was trusted for does not carry over.
        rows = [r for r in load_sources() if origin and source_key(r) == origin]
        row = next((r for r in rows if r["id"] == carried["source"].get("id")), rows[0] if rows else None)
        carried["basis"] = row["trust"] if row else "review"
    try:
        carried.update(install_basis_fields(str(carried.get("basis") or "review"), **(acceptance_options or {})))
    except ValueError as exc:
        return InstallResult(False, sanitized_name, error=str(exc), error_code="bad_check", error_status=400)
    # Preserve live extension state across unload/swap when possible.
    from ouroboros.extension_loader import is_extension_live, unload_extension

    with _lifecycle_lock_for(sanitized_name):
        if refusal := realtime_load_refusal(sanitized_name):
            return InstallResult(False, sanitized_name,
                                 error="A live call is using this skill; retry after it ends.",
                                 error_code=refusal, error_status=409)
        was_live = bool(is_extension_live(sanitized_name, drive_root))
        unload_extension(sanitized_name)
    _progress("Unloaded existing extension")
    result = install_skill(
        drive_root,
        repo_dir,
        slug=slug,
        version=version,
        auto_review=auto_review,
        overwrite=True,
        progress_callback=progress_callback,
        target_name_override=sanitized_name,
        install_record=carried if carried.get("source") else None,
        retain_update=True,
        expected_digest=expected_digest,
        registry_url=registry_url,
    )
    if auto_review:
        settle_pending_update(drive_root, sanitized_name, expected_update=result.pending_update)
    if was_live and (
        not getattr(result, "ok", False)
        or skill_review_gate(getattr(result, "review_status", ""))["executable_review"]
    ):
        try:
            from ouroboros.extension_loader import reconcile_extension
            from ouroboros.config import load_settings
            _progress("Reloading extension…")
            reconcile_extension(sanitized_name, drive_root, load_settings)
        except Exception:  # pragma: no cover — defensive
            log.debug("post-update reconcile failed for %s", sanitized_name, exc_info=True)
    return result


__all__ = [
    "InstallResult",
    "PayloadRollbackSnapshot",
    "UninstallResult",
    "discard_payload_snapshot",
    "install_skill",
    "restore_payload_state",
    "snapshot_payload_state",
    "uninstall_skill",
    "update_skill",
]
