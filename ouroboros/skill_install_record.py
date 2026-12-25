"""Install record: where an installed skill came from and why its bytes may run.

One host-owned file per installed name in the state plane
(``data/state/skills/<name>/install.json``), never inside the payload: it is not part of
the release digest and a payload edit cannot rewrite it. The record keeps the source row
as it was at install time (a later change of that row's trust never rewrites an existing
install), the exact release, the base digest that "Modified" compares against, and the
basis the acceptance gate reads.

Installs made before sources existed carry a payload sidecar instead. ``convert_legacy_records``
reads those sidecars once (startup) and writes the equivalent record: an OuroborosHub sidecar names
every file of the original release with its SHA-256 and the declaration the installer used, so its
release digest (``skill_identity.release_digest_from_files``) and base are exact; a ClawHub one does
not, so its record says the original version is unknown (``legacy: true`` with an empty base).
Legacy installs keep the basis they ran under (``review``, marked ``converted_from``, which keeps
their earlier Advisory behaviour in the gate): an old "official" label never becomes a trusted
basis by conversion. The sidecars themselves stay where they are. Source and registry installers
settle earlier landings here before either replaces a payload.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import pathlib
import re
import shutil
import stat
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Dict, List, Optional, TypeVar

from ouroboros.contracts.skill_manifest import canonical_skill_name
from ouroboros.contracts.skill_payload_policy import skill_activation_journal_dir
from ouroboros.skill_loader import skill_state_dir, skill_state_dir_path
from ouroboros.utils import atomic_write_json, read_json_dict, utc_now_iso

log = logging.getLogger(__name__)

INSTALL_RECORD_FILENAME = "install.json"
INSTALL_RECORD_SCHEMA_VERSION = 1
# trusted: installed from a source row the owner trusts; review: a review decides;
# self_check: Ouroboros read and recorded its check of these bytes;
# owner_skip: the owner skipped review for these bytes; owner_edit: the owner (or
# Ouroboros on the owner's instruction) changed them; cyber: Cyber Pro judgment.
INSTALL_BASES = frozenset({"trusted", "review", "self_check", "owner_skip", "owner_edit", "cyber"})
LEGACY_HUB_SOURCE_ID = "ouroboroshub-legacy"
ACTIVATION_UNSETTLED = ("Finish or roll back the skill replacement, then retry. "
                        "If it was interrupted, restart Ouroboros to resume recovery.")
_activation_setup: ContextVar[pathlib.Path | None] = ContextVar("activation_setup", default=None)


class SkillInstallError(RuntimeError):
    """A typed skill installation refusal; ``payload()`` is the HTTP/tool answer."""

    def __init__(self, code: str, message: str, status: int = 409, **facts: Any) -> None:
        super().__init__(message)
        self.code = code
        self.status = status
        self.facts = facts

    def payload(self) -> Dict[str, Any]:
        return {"ok": False, "code": self.code, "error": str(self), **self.facts}


def activation_journal_path(drive_root: pathlib.Path, name: str) -> pathlib.Path:
    return skill_activation_journal_dir(pathlib.Path(drive_root)) / f"{canonical_skill_name(name)}.json"


def activation_pending(drive_root: pathlib.Path, name: str) -> bool:
    """Reserve this name, including an unreadable journal or a finished one's owed cleanup."""
    try:
        activation_journal_path(drive_root, name).lstat()
    except FileNotFoundError:
        return False
    except OSError:
        pass
    return True


@contextmanager
def activation_setup(drive_root: pathlib.Path, name: str):
    """The activation itself may validate and set up its landed bytes before committing the landing."""
    token = _activation_setup.set(activation_journal_path(drive_root, name).absolute())
    try:
        yield
    finally:
        _activation_setup.reset(token)


def activation_blocks_setup(drive_root: pathlib.Path, name: str) -> bool:
    """Ambient setup awaits the landing, not cleanup of a proved finished activation."""
    own = _activation_setup.get()
    if own is not None and own == activation_journal_path(drive_root, name).absolute():
        return False
    if not activation_pending(drive_root, name):
        return False
    from ouroboros.skill_candidate_activation import _read_journal

    journal = _read_journal(drive_root, canonical_skill_name(name))
    return journal.get("phase") != "done" if journal else activation_pending(drive_root, name)


_Projection = TypeVar("_Projection")


class SkillActivationObservationError(OSError):
    """A passive view could not establish one coherent activation observation."""


def activation_directory_revision(drive_root: pathlib.Path) -> tuple[int, ...] | None:
    """Observe the directory changed by journal creation, atomic replacement and retirement, not a payload hash."""
    try:
        info = skill_activation_journal_dir(drive_root).stat()
    except FileNotFoundError:
        return ()
    except OSError:
        return None
    return info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns


def read_skill_activation_projection(drive_root: pathlib.Path,
                                     read: Callable[[tuple[int, ...]], _Projection]) -> _Projection:
    """Read ambient authority across one stable journal observation; retry one changed observation.

    `read` also checks the selected names with `activation_blocks_setup`. Per-name checks alone can miss a landing
    rolled back entirely inside discovery; the directory changes even if both reads see no journal for that name.
    The callback is read-only. Persistently moving or unreadable state is a gap, not permission to publish it.
    """
    for _ in range(2):
        if (revision := activation_directory_revision(drive_root)) is None:
            break
        value = read(revision)
        if revision == activation_directory_revision(drive_root):
            return value
    raise SkillActivationObservationError("Skill activations could not be observed consistently")


def install_basis_fields(trust: str, *, check: str = "review", check_notes: str = "", task_id: str = "",
                         skip_review: bool = False, cyber: Optional[bool] = None) -> Dict[str, Any]:
    """Bind the source trust, the owner's Skip, the review, or (Cyber Pro only) Ouroboros's recorded check."""
    if skip_review:
        return {"basis": "owner_skip"}
    if trust == "trusted":
        return {"basis": "trusted"}  # a trusted source needs no additional check
    if check == "review":
        return {"basis": "review"}
    if check != "self":
        raise ValueError("check is review or self.")
    from ouroboros.skill_review_status import cyber_authority

    if not (cyber_authority() if cyber is None else cyber):
        raise ValueError("check self is available only in Cyber Pro; outside it a source that reviews each "
                         "skill needs its review (check review), and only the owner skips one.")
    notes = str(check_notes or "").strip()
    if not 1 <= len(notes) <= 2000:
        raise ValueError("check self needs check_notes of 1..2000 characters.")
    return {"basis": "self_check", "check": {"by": "ouroboros", "notes": notes,
                                             "task_id": task_id, "at": utc_now_iso()}}


def install_listing_fields(record: Dict[str, Any]) -> Dict[str, Any]:
    """Public check/update facts; task context and durable rollback paths stay private."""
    fields = {}
    for field, keys in (("check", ("by", "notes", "at")), ("pending_update", ("version", "digest")),
                        ("update_rejected", ("version", "digest", "reason", "at"))):
        if isinstance(record.get(field), dict):
            fields[field] = {key: record[field][key] for key in keys if key in record[field]}
            if author := str(record[field].get("entry") or "").rpartition("/")[0]:
                fields[field]["author"] = author  # whose ClawHub release it is, when that was chosen with this update
    if not record.get("base_digest") and record.get("modified") is True:
        fields["modified"] = True
    return fields


def install_record_path(drive_root: pathlib.Path, name: str) -> pathlib.Path:
    return skill_state_dir_path(drive_root, name) / INSTALL_RECORD_FILENAME


def read_install_record(drive_root: pathlib.Path, name: str) -> Optional[Dict[str, Any]]:
    """The record, or ``None`` when the skill was not installed from a source."""
    data = read_json_dict(install_record_path(drive_root, name))
    if not data or data.get("schema_version") != INSTALL_RECORD_SCHEMA_VERSION:
        return None
    if str(data.get("basis") or "") not in INSTALL_BASES:
        return None
    return data


def landing_of(record: Dict[str, Any]) -> tuple:
    """Which landing a record describes: its source, release and installation time (Keep and edits keep it)."""
    source, release = record.get("source") or {}, record.get("release") or {}
    return (source.get("kind"), source.get("id"), release.get("digest"), record.get("installed_at"))


def write_install_record(drive_root: pathlib.Path, name: str, record: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and atomically persist ``record``; returns what was written.

    ``release.digest`` is required, except on a ``legacy`` record whose original release is unknown.
    A new landing of the name (Replace, reinstall, another source) ends its grant receipt; Keep's skipped
    release and other changes of the same landing do not (``skill_grant_follow``).
    """
    basis = str(record.get("basis") or "")
    if basis not in INSTALL_BASES:
        raise ValueError(f"unknown install basis {basis!r}")
    release = record.get("release")
    if not isinstance(release, dict) or not (str(release.get("digest") or "") or record.get("legacy")):
        raise ValueError("install record needs release.digest")
    source = record.get("source")
    if not isinstance(source, dict) or not str(source.get("id") or ""):
        raise ValueError("install record needs source.id")
    payload = dict(record)
    payload["schema_version"] = INSTALL_RECORD_SCHEMA_VERSION
    payload.setdefault("entry", name)
    payload.setdefault("base_digest", str(release.get("digest") or ""))
    payload.setdefault("installed_at", utc_now_iso())
    payload["updated_at"] = utc_now_iso()
    if landing_of(read_install_record(drive_root, name) or {}) != landing_of(payload):
        from ouroboros.skill_grant_follow import end_receipt

        end_receipt(drive_root, name)
    atomic_write_json(skill_state_dir(drive_root, name) / INSTALL_RECORD_FILENAME, payload)
    return payload


def update_install_record(drive_root: pathlib.Path, name: str, **changes: Any) -> Optional[Dict[str, Any]]:
    """Merge ``changes`` into an existing record (``None`` removes a key); ``None`` when there is none."""
    current = read_install_record(drive_root, name)
    if current is None:
        return None
    for key, value in changes.items():
        if value is None:
            current.pop(key, None)
        else:
            current[key] = value
    current.pop("updated_at", None)
    return write_install_record(drive_root, name, current)


def clear_install_record(drive_root: pathlib.Path, name: str) -> None:
    try:
        install_record_path(drive_root, name).unlink()
    except FileNotFoundError:
        pass


def update_backup_path(drive_root: pathlib.Path, name: str) -> pathlib.Path:
    return skill_state_dir_path(drive_root, name) / "update_backup.json"


def retain_update_snapshot(snapshot: Any, record: Dict[str, Any]) -> None:
    """Persist the existing rollback handle BEFORE a review-basis update replaces any bytes.

    The payload copy already lives beside its bucket; only the lifecycle bytes and handle
    need durability here. This is the same snapshot/restore contract as a failed landing.
    """
    if record.get("basis") != "review":
        return
    previous = json.loads(snapshot.lifecycle_state.get(INSTALL_RECORD_FILENAME) or b"{}")
    old, new = previous.get("release") or {}, record["release"]
    pending = {"from_version": old.get("version", ""), "from_digest": old.get("digest", ""),
               "version": new.get("version", ""), "digest": new["digest"], "requested_at": utc_now_iso(),
               **({"entry": record["entry"]} if record.get("entry") != previous.get("entry") else {})}  # an author chosen now
    data = {"pending_update": pending, "target_dir": str(snapshot.target_dir),
            "backup_dir": str(snapshot.backup_dir) if snapshot.backup_dir else "",
            "state_provenance": snapshot.state_provenance,
            "lifecycle_state": {key: base64.b64encode(value).decode("ascii") if value is not None else None
                                for key, value in snapshot.lifecycle_state.items()},
            "prior_form_installation": snapshot.prior_form_installation,
            "payload_restored": False, "restore_started": False}
    atomic_write_json(update_backup_path(snapshot.drive_root, snapshot.skill_name), data)
    record["pending_update"] = pending


def read_update_snapshot(drive_root: pathlib.Path, name: str) -> tuple[Any, Dict[str, Any]]:
    from ouroboros.marketplace.install import PayloadRollbackSnapshot

    data = read_json_dict(update_backup_path(drive_root, name)) or {}
    if not data:
        return None, {}
    try:
        lifecycle = {key: base64.b64decode(value) if value is not None else None
                     for key, value in data["lifecycle_state"].items()}
        previous = json.loads(lifecycle.get(INSTALL_RECORD_FILENAME) or b"{}")
        kind = (previous.get("source") or {}).get("kind")
        if not kind and (data.get("state_provenance") or {}).get("source") == "clawhub":
            kind = "registry"  # sidecar-era registry install, before install.json
        bucket = {"builtin": "native", "hub": "ouroboroshub", "git": "ouroboroshub", "registry": "clawhub"}[kind]
        target = pathlib.Path(drive_root) / "skills" / bucket / name
        backup = None
        if data.get("backup_dir"):
            leaf = pathlib.Path(data["backup_dir"]).name
            if not re.fullmatch(re.escape(name) + r"\.[0-9a-f]{32}", leaf):
                raise ValueError("invalid backup name")
            backup = target.parent / ".rollback" / f"{name}.{leaf.rsplit('.', 1)[1]}"
        if pathlib.Path(data["target_dir"]).resolve() != target.resolve() or (
                backup is not None and pathlib.Path(data["backup_dir"]).resolve() != backup.resolve()):
            raise ValueError("mismatched stored path")
        if data.get("changed_files") and not re.fullmatch(
                re.escape(f"skills/{bucket}/.rollback/{name}.changed-") + r"[0-9a-f]{12}", str(data["changed_files"])):
            raise ValueError("invalid place of the changed files")
    except (KeyError, TypeError, ValueError, OSError):
        log.warning("Update snapshot paths do not match the bucket and name for %s; kept evidence at %s",
                    name, update_backup_path(drive_root, name), exc_info=True)
        return None, data
    snapshot = PayloadRollbackSnapshot(
        drive_root=pathlib.Path(drive_root), skill_name=name, target_dir=target, backup_dir=backup,
        state_provenance=data.get("state_provenance"),
        lifecycle_state=lifecycle,
        payload_restored=bool(data.get("payload_restored")),
        prior_form_installation=str(data.get("prior_form_installation") or ""),
    )
    return snapshot, data


def discard_update_snapshot(drive_root: pathlib.Path, name: str) -> None:
    """Uninstall cancels the retained update, so startup cannot resurrect removed bytes."""
    from ouroboros.marketplace.install import discard_payload_snapshot

    snapshot, _ = read_update_snapshot(drive_root, name)
    if snapshot is not None:
        discard_payload_snapshot(snapshot)
        update_backup_path(drive_root, name).unlink()


def changed_without_admission(loaded: Any, pending: Dict[str, Any], target: pathlib.Path) -> bool:
    """Whether the files at the update's own ``target`` are no longer the landed release and no ordinary gate
    admits them on their own. A folder discovery no longer reads (or another same-name copy) is such a change.
    Cyber Pro's authority is the mode, not evidence about these bytes."""
    if loaded is None or pathlib.Path(loaded.skill_dir).resolve() != pathlib.Path(target).resolve():
        return True
    return loaded.content_hash != pending["digest"] and not (
        not loaded.load_error and loaded.content_hash
        and loaded.review.gate_for(loaded.content_hash, ordinary_only=True)["executable_review"])


def pending_files_set_aside(drive_root: pathlib.Path, name: str, loaded: Any) -> bool:
    """Whether settling the kept update of ``name`` would set the installed files aside: an update holds them and
    they changed since it landed without an admission of their own. Setup (packages, turning on, the extension)
    never runs for such files."""
    snapshot, data = read_update_snapshot(drive_root, name)
    if snapshot is None or data.get("restore_started"):
        return snapshot is not None
    record = read_install_record(drive_root, name) or {}
    return record.get("pending_update") == data["pending_update"] and changed_without_admission(
        loaded, data["pending_update"], snapshot.target_dir)


_HOST_CACHES = frozenset({".ouroboros_env", "__pycache__", ".DS_Store"})  # written by the host or the OS, rebuilt


def _only_the_release(target: pathlib.Path, digest: str) -> bool:
    """Whether ``target`` provably holds only the landed release: its release digest matches and it has nothing
    that digest leaves out besides the host's caches (an editor, VCS or package folder, a link). File modes are
    not compared."""
    from ouroboros.skill_loader import _SKILL_DIR_CACHE_NAMES
    from ouroboros.skill_source_catalog import tree_release_digest

    try:
        for root, dirs, files in os.walk(target):
            if any(name in _SKILL_DIR_CACHE_NAMES - _HOST_CACHES or os.path.islink(os.path.join(root, name))
                   for name in dirs + files):
                return False
            dirs[:] = [name for name in dirs if name not in _HOST_CACHES]
        return tree_release_digest(target) == digest
    except Exception:
        return False  # files that no longer read as a release have changed too


def _keep_changed_files(snapshot: Any, data: Dict[str, Any], path: pathlib.Path) -> bool:
    """Before a restore replaces them, move files changed since the update landed whole to
    ``.rollback/<name>.changed-<id>``; False replaces nothing and leaves the next settlement to try again."""
    target, name = snapshot.target_dir, snapshot.skill_name
    if not data.get("changed_files"):
        landed = (read_install_record(snapshot.drive_root, name) or {}).get("pending_update") == data["pending_update"]
        if not landed or not os.path.lexists(target) or (
                snapshot.backup_dir is not None and not snapshot.backup_dir.is_dir()):
            return True  # an unfinished landing, nothing to keep, or a restore that stops before replacing anything
        if _only_the_release(target, data["pending_update"]["digest"]):
            return True
        data["changed_files"] = (target.parent / ".rollback" / f"{name}.changed-{uuid.uuid4().hex[:12]}").relative_to(
            snapshot.drive_root).as_posix()
        atomic_write_json(path, data)  # the place is recorded before the move, so a crash between them loses nothing
    aside = snapshot.drive_root / data["changed_files"]
    if not os.path.lexists(target):
        return True  # moved before an interrupted restore
    try:
        if os.path.lexists(aside):
            raise FileExistsError(f"{aside} already exists")
        aside.parent.mkdir(parents=True, exist_ok=True)
        target.rename(aside)
    except OSError:
        log.exception("The changed files of %s could not move to %s; they stay installed", name, aside)
        return False
    log.warning("The update of %s is rolled back; the files changed since it landed are kept at %s", name, aside)
    return True


def _only_rename_left(snapshot: Any, data: Dict[str, Any]) -> bool:
    """A restore interrupted after the changed files moved aside and before the previous release moved back: the
    recorded aside and the still-owned previous release both exist and the live path is empty, so renaming the
    previous release back replaces nothing. Any other interrupted state stays as evidence."""
    return bool(data.get("changed_files")) and os.path.lexists(snapshot.drive_root / data["changed_files"]) \
        and not os.path.lexists(snapshot.target_dir) and snapshot.backup_dir is not None \
        and snapshot.backup_dir.is_dir() and not snapshot.backup_dir.is_symlink()


def restore_update_snapshot(drive_root: pathlib.Path, name: str, reason: str) -> bool:
    """Restore once, retry state-only failures, and retain evidence on an ambiguous partial restore. Files changed
    since the update landed are kept aside first (``_keep_changed_files``)."""
    from ouroboros.marketplace.install import restore_payload_state

    snapshot, data = read_update_snapshot(drive_root, name)
    if snapshot is None:
        return False
    if data.get("restore_started") and not snapshot.payload_restored and not _only_rename_left(snapshot, data):
        log.error("Update restore for %s was interrupted; kept evidence at %s; payload will not be replaced again",
                  name, update_backup_path(drive_root, name))
        return False
    path = update_backup_path(drive_root, name)
    if not snapshot.payload_restored and not _keep_changed_files(snapshot, data, path):
        return False
    restored_at = data.get("restored_at") if data.get("restore_started") and snapshot.payload_restored else ""
    data.update(restore_started=True, rejection_reason=data.get("rejection_reason") or reason)
    if not restored_at:
        atomic_write_json(path, data)
    try:
        if not restored_at:
            restore_payload_state(snapshot, restore_state_provenance=True)
            restored_at = utc_now_iso()
            data.update(payload_restored=snapshot.payload_restored, restored_at=restored_at)
            atomic_write_json(path, data)
        pending = data["pending_update"]
        rejected = {"version": pending["version"], "digest": pending["digest"],
                    "reason": data["rejection_reason"], "at": restored_at,
                    **({"entry": pending["entry"]} if pending.get("entry") else {}),
                    **({"changed_files": data["changed_files"]} if data.get("changed_files") else {})}
        record = read_install_record(drive_root, name)
        if record is not None and ("pending_update" in record or record.get("update_rejected") != rejected):
            update_install_record(drive_root, name, pending_update=None, update_rejected=rejected)
    except Exception:
        data["payload_restored"] = snapshot.payload_restored
        atomic_write_json(path, data)
        log.exception("Update restore failed for %s; kept payload and state evidence at %s", name, path)
        return False
    # The restore rewrote the record before ``write_install_record`` could compare landings: the rejected landing's
    # receipt and a consent waiting for its files end here, said as a rollback (``skill_grant_follow``).
    from ouroboros.skill_grant_follow import end_receipt

    if not end_receipt(drive_root, name, reason="update_rolled_back", restored_payload=snapshot.target_dir):
        return False
    path.unlink()
    return True


def keep_previous_payload(path: Optional[pathlib.Path], name: str) -> None:
    """Retain one previous payload per name beside its bucket (``.rollback/<name>.previous``)."""
    if path is None or not path.exists():
        return
    keep = path.parent / f"{name}.previous"
    try:
        if keep.exists():
            shutil.rmtree(keep)
        path.rename(keep)
    except OSError:
        log.warning("Could not retain the previous payload of %s at %s", name, path, exc_info=True)


def settle_pending_update(drive_root: pathlib.Path, name: str, *, expected_digest: str = "",
                          force: bool = False, landing_failed: bool = False,
                          replaced_update: Optional[dict] = None,
                          expected_update: Optional[dict] = None) -> Dict[str, Any]:
    """Settle the kept update snapshot inside the existing lifecycle lane, regardless of review caller.

    Files changed since the landing stay as a repair only when admitted on their own; for any other change the
    previous release returns (``restore_update_snapshot`` keeps the changed files). ``expected_update`` is the
    exact ``pending_update`` whose review ended ({} when it kept none): its end settles no later one.
    """
    from ouroboros.config import get_skills_repo_path, load_settings
    from ouroboros.skill_loader import find_skill
    from ouroboros.skill_review_runner import _running_job_interrupt_reason, review_job_state_path
    from ouroboros.skill_review_status import preflight_failed
    from ouroboros.utils import read_json_dict

    snapshot, data = read_update_snapshot(drive_root, name)
    if snapshot is None:
        return {"status": "restore_failed" if data else "none"}
    pending = data["pending_update"]
    if expected_digest and expected_digest != pending["digest"]:
        return {"status": "superseded"}
    if expected_update is not None and expected_update != pending:
        return {"status": "superseded"}  # a later landing holds the snapshot; its own review settles it
    record = read_install_record(drive_root, name) or {}
    release = record.get("release") or {}
    matches = record.get("pending_update") == pending and release.get("digest") == pending["digest"]
    if replaced_update is not None and (pending != replaced_update or not matches or data.get("restore_started")):
        return {"status": "superseded"}  # the queued requester does not own this snapshot
    previous = json.loads(snapshot.lifecycle_state.get(INSTALL_RECORD_FILENAME) or b"{}")
    # The durable snapshot precedes both the payload swap and the new record. If
    # the old record is still present, landing was interrupted, not superseded.
    interrupted_landing = bool(record) and record == previous
    if not data.get("restore_started") and not interrupted_landing and not matches:
        discard_update_snapshot(drive_root, name)
        return {"status": "superseded"}
    repo_path = get_skills_repo_path()
    loaded = find_skill(drive_root, name, repo_path=repo_path)
    changed = changed_without_admission(loaded, pending, snapshot.target_dir)  # only the snapshot's own folder counts
    current = not interrupted_landing and loaded is not None and release.get("digest") == pending["digest"] and (
        pathlib.Path(loaded.skill_dir).resolve() == snapshot.target_dir.resolve())
    if current and not changed and not data.get("restore_started") and not loaded.load_error and loaded.content_hash \
            and loaded.content_hash != pending["digest"]:
        # The admitted repair owns the installed files. Clear the pending marker first so even a crash
        # between these writes cannot let startup restore the previous release over the repair.
        update_install_record(drive_root, name, pending_update=None)
        keep_previous_payload(snapshot.backup_dir, name)
        discard_update_snapshot(drive_root, name)
        return {"status": "superseded"}
    if replaced_update is not None and not changed:
        return {"status": "pending"}  # the pending bytes still exist or their replacement was not proved
    if not landing_failed and not data.get("restore_started") and current and not changed and not loaded.load_error \
            and loaded.review.gate_for(loaded.content_hash)["executable_review"]:
        update_install_record(drive_root, name, pending_update=None, update_rejected=None)
        keep_previous_payload(snapshot.backup_dir, name)
        update_backup_path(drive_root, name).unlink()
        from ouroboros.skill_lifecycle_actions import grant_consent_on_admission

        grant_consent_on_admission(drive_root, name, repo_path=repo_path, expected_skill=loaded)  # an allow pressed while it settled: these files landed now
        return {"status": "accepted"}
    job = read_json_dict(review_job_state_path(drive_root, name)) or {}
    if not force and not interrupted_landing and not data.get("restore_started") and job.get("status") == "running" \
            and _running_job_interrupt_reason(job) is None:
        return {"status": "review_running"}
    reason = "landing_failed" if landing_failed else "review_unfinished"
    if not landing_failed and current and not loaded.review.is_stale_for(loaded.content_hash):
        if preflight_failed(loaded.review.findings):
            reason = "preflight_failed"
        elif loaded.review.status == "blockers":
            reason = "review_blockers"
    from ouroboros.deployment_extensions import change_refusal

    if managed := change_refusal(name, "rollback"):  # before the unload and the restore: the pinned bytes stay
        log.warning("Pending update of %s was not rolled back (%s): %s", name, reason, managed)
        try:  # its review still decides whether these bytes run, as liveness decides for any package
            from ouroboros.extension_loader import reconcile_extension

            reconcile_extension(name, drive_root, load_settings)
        except Exception:
            log.warning("Kept update of %s needs extension reconciliation", name, exc_info=True)
        return {"status": "refused", "reason": reason, "code": "managed_by_deployment", "error": managed}
    try:
        from ouroboros.extension_loader import unload_extension

        unload_extension(name)
    except Exception:
        log.debug("unload before restoring %s failed", name, exc_info=True)
    restored = restore_update_snapshot(drive_root, name, reason)
    if restored:
        try:
            from ouroboros.extension_loader import reconcile_extension

            reconcile_extension(name, drive_root, load_settings)
        except Exception:
            log.warning("Restored update of %s needs extension reconciliation", name, exc_info=True)
    return {"status": "restored" if restored else "restore_failed", "reason": reason}


def settle_before_replacement(drive_root: pathlib.Path, name: str, *, activation_only: bool = False) -> None:
    """In the lifecycle lane, settle earlier landings before an already authorized replacement chooses its base."""
    from ouroboros.extension_registry_state import _lifecycle_lock_for, realtime_load_refusal

    with _lifecycle_lock_for(name):
        if refusal := realtime_load_refusal(name):
            raise SkillInstallError(refusal, "A live call is using this skill; retry after it ends.")
        if activation_pending(drive_root, name):
            from ouroboros.skill_candidate_activation import settle_interrupted_activation

            settle_interrupted_activation(drive_root, name)
            if activation_pending(drive_root, name):
                raise SkillInstallError("activation_unsettled", ACTIVATION_UNSETTLED)
        if activation_only:
            return
        result = settle_pending_update(drive_root, name, force=True)
    if result["status"] == "restore_failed":
        raise SkillInstallError("restore_failed", f"The previous update of {name} could not be restored; "
                                                 "its payload and state evidence were kept.")


def _legacy_hub_source(catalog_url: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    from ouroboros.skill_sources import repo_from_catalog_url

    repo, _ref = repo_from_catalog_url(catalog_url)
    matches = [row for row in rows if row["kind"] == "hub" and row.get("url") == repo]
    row = next((r for r in matches if r.get("part") != "official"), matches[0] if matches else None)
    if row is None:
        return {"id": LEGACY_HUB_SOURCE_ID, "kind": "hub", "name": "OuroborosHub (earlier address)", "url": repo}
    return {key: row[key] for key in ("id", "kind", "name", "url", "part") if row.get(key)}


def legacy_hub_record(sidecar: Dict[str, Any], rows: List[Dict[str, Any]],
                      payload: pathlib.Path) -> Optional[Dict[str, Any]]:
    """The install record an OuroborosHub payload sidecar stands for, or ``None`` when it is unusable."""
    from ouroboros.skill_identity import legacy_release_declaration, release_digest_from_files

    files = sidecar.get("files")
    if sidecar.get("source") != "ouroboroshub" or not isinstance(files, list) or not files:
        return None
    try:
        digest = release_digest_from_files([item for item in files if isinstance(item, dict)],
                                           legacy_release_declaration(payload, sidecar))
    except (ValueError, TypeError):
        return None
    return {
        "source": _legacy_hub_source(str(sidecar.get("catalog_url") or ""), rows),
        "entry": str(sidecar.get("slug") or ""),
        "release": {"version": str(sidecar.get("version") or ""), "digest": digest},
        "base_digest": digest, "installed_at": str(sidecar.get("installed_at") or utc_now_iso()),
        "basis": "review", "official": False, "installed_by": "owner", "turn_on_when_ready": False,
        "converted_from": ".ouroboroshub.json",
    }


def _legacy_clawhub_record(drive_root: pathlib.Path, name: str, rows: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    from ouroboros.marketplace.provenance import read_provenance

    provenance = read_provenance(drive_root, name) or {}
    if provenance.get("source") != "clawhub" or not provenance.get("slug"):
        return None
    row = next((r for r in rows if r["kind"] == "registry"), None)
    source = {key: row[key] for key in ("id", "kind", "name", "url") if row and row.get(key)} or {
        "id": "clawhub", "kind": "registry", "name": "ClawHub"}
    return {
        "source": source, "entry": str(provenance["slug"]), "legacy": True,
        "release": {"version": str(provenance.get("version") or ""), "digest": ""}, "base_digest": "",
        "installed_at": str(provenance.get("installed_at") or utc_now_iso()), "basis": "review",
        "official": False, "installed_by": "owner", "turn_on_when_ready": False, "converted_from": ".clawhub.json",
    }


def convert_legacy_records(drive_root: pathlib.Path, rows: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Write install records for sidecar-era installs that have none. Idempotent; never raises. A folder a Reset's
    starter publication still owns (``published_starter_claim``) is deferred to that publication's recovery."""
    report: Dict[str, Any] = {"converted": [], "skipped": []}
    try:
        if rows is None:
            from ouroboros.skill_sources import load_sources

            rows = load_sources()
        skills_root = pathlib.Path(drive_root) / "skills"
        for bucket, marker in (("ouroboroshub", ".ouroboroshub.json"), ("clawhub", ".clawhub.json")):
            root = skills_root / bucket
            for payload in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")) \
                    if root.is_dir() else []:
                name = payload.name
                if not (payload / marker).is_file() or install_record_path(drive_root, name).is_file():
                    continue
                if published_starter_claim(pathlib.Path(drive_root), payload) is not None:
                    # A Reset's own publication that stopped before its record: only that choice's recovery
                    # finishes it, with the exact record its journal holds; a legacy record here would hide it.
                    report.setdefault("deferred", []).append(name)
                    continue
                if activation_pending(drive_root, name):
                    report.setdefault("deferred", []).append(name)
                    continue
                if bucket == "ouroboroshub":
                    record = legacy_hub_record(read_json_dict(payload / marker) or {}, rows, payload)
                else:
                    record = _legacy_clawhub_record(pathlib.Path(drive_root), name, rows)
                if record is None:
                    report["skipped"].append(name)
                    continue
                write_install_record(pathlib.Path(drive_root), name, record)
                report["converted"].append(name)
    except Exception:
        log.warning("Legacy install record conversion failed", exc_info=True)
    return report


# A post-Reset starter's exclusive publication: the journal beside the install record binds the published folder
# (directory inode, manifest pinned by inode) to the record that completes it. The source installer and the
# registry adapter both publish this way, so it lives here, below both of them.
def starter_landing_paths(drive_root: pathlib.Path, target: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    journal = install_record_path(drive_root, target.name).with_name("starter_landing.json")
    # Pin the staged manifest's inode on its own filesystem until the install record is written.
    pin = target.parent / ".staging" / f".{target.name}.starter-manifest"
    return journal, pin


def published_starter_claim(drive_root: pathlib.Path, target: pathlib.Path) -> Optional[Dict[str, Any]]:
    """This landing's journal when ``target`` is still exactly the directory it published (same directory inode,
    manifest pinned by inode), else None: a folder someone else put there is never finished as ours."""
    journal, pin = starter_landing_paths(drive_root, target)
    claim = read_json_dict(journal) or {}
    if not isinstance(claim.get("record"), dict) or claim.get("manifest") not in ("SKILL.md", "skill.json"):
        return None
    try:
        directory = target.lstat()
        local = (target / claim["manifest"]).lstat()
        if (stat.S_ISDIR(directory.st_mode) and claim.get("directory") == [directory.st_dev, directory.st_ino]
                and stat.S_ISREG(local.st_mode) and os.path.samestat(pin.lstat(), local)):
            return claim
    except OSError:
        pass
    return None


def own_publication(drive_root: pathlib.Path, target: pathlib.Path, record: Dict[str, Any]) -> bool:
    """Whether ``target`` is still the folder this landing journaled for exactly ``record``
    (``published_starter_claim``), read again right before each write that completes it."""
    claim = published_starter_claim(drive_root, target)
    return bool(claim) and claim["record"] == json.loads(json.dumps(record))


def journal_starter_publication(drive_root: pathlib.Path, staging: pathlib.Path, target: pathlib.Path,
                                record: Dict[str, Any], *, provenance: Optional[Dict[str, Any]] = None) -> None:
    """Before a starter's exclusive publication, bind the staged directory and its manifest (pinned by inode on
    the same filesystem) to the record, and a registry landing's provenance, that complete it."""
    journal, pin = starter_landing_paths(drive_root, target)
    directory = staging.stat()
    manifest = "SKILL.md" if (staging / "SKILL.md").is_file() else "skill.json"
    pin.parent.mkdir(parents=True, exist_ok=True)
    pin.unlink(missing_ok=True)
    os.link(staging / manifest, pin)
    atomic_write_json(journal, {"record": record, "manifest": manifest,
                                "directory": [directory.st_dev, directory.st_ino],
                                **({"provenance": provenance} if provenance is not None else {})}, fsync=True)


def drop_starter_publication(drive_root: pathlib.Path, target: pathlib.Path) -> None:
    journal, pin = starter_landing_paths(drive_root, target)
    try:
        pin.unlink(missing_ok=True)
        journal.unlink(missing_ok=True)
    except OSError:
        log.warning("Could not remove the completed landing evidence for %s", target.name, exc_info=True)


__all__ = [
    "INSTALL_BASES", "INSTALL_RECORD_FILENAME", "LEGACY_HUB_SOURCE_ID", "SkillInstallError", "clear_install_record",
    "convert_legacy_records", "drop_starter_publication", "install_record_path", "journal_starter_publication",
    "landing_of", "legacy_hub_record", "own_publication", "published_starter_claim", "read_install_record",
    "settle_before_replacement", "starter_landing_paths", "update_install_record", "write_install_record",
]
